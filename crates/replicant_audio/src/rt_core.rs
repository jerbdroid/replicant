//! Real-time-safe protocol core executing inside the audio callback context.
//!
//! Implements the normative 7-step callback processing sequence from Rev 3 Section 2.3
//! with zero heap allocations, zero locks, zero panics, and explicit [`AudioWorkBudget`]
//! enforcement. Phase 1B plugs PCM mixing and resampling directly into Step 5.

use std::sync::atomic::Ordering;

use crate::resource::ResourceReader;
use crate::transport::{
    CriticalControlCmd, CriticalFeedback, PlayCmd, RtTransportEndpoints, VoiceCompletionRecord,
};
use crate::types::{
    AudioBusId, AudioEngineConfig, AudioGroupId, AudioGroupScope, AudioRequestId,
    AudioResourceHandle, AudioSceneKey, AudioWorkBudget, BusParams, ListenerState, RejectReason,
    VoiceFinishReason, VoiceId, VoiceParams,
};

/// Logical runtime state of an RT voice slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtVoiceState {
    Free,
    Playing,
    Paused,
}

#[derive(Debug, Clone, Copy)]
struct RtVoiceSlot {
    generation: u32,
    state: RtVoiceState,
    request_id: AudioRequestId,
    resource: AudioResourceHandle,
    group: AudioGroupId,
    bus: AudioBusId,
    params: VoiceParams,
    looping: bool,
    #[allow(dead_code)] // Consumed by Phase 3 voice virtualization & stealing
    priority: u8,
    cursor_frames: f64,
    total_frames: u64,
    source_sample_rate: u32,
}

impl RtVoiceSlot {
    const fn empty() -> Self {
        Self {
            generation: 0,
            state: RtVoiceState::Free,
            request_id: AudioRequestId::INVALID,
            resource: AudioResourceHandle::INVALID,
            group: AudioGroupId::application(crate::types::AudioGroupKind::Gameplay, 0),
            bus: AudioBusId::MASTER,
            params: VoiceParams {
                volume: 1.0,
                pitch: 1.0,
                pan: 0.0,
            },
            looping: false,
            priority: 0,
            cursor_frames: 0.0,
            total_frames: 0,
            source_sample_rate: 48_000,
        }
    }
}

/// Fixed-capacity ring of tombstoned groups plus per-scene monotonic session floors.
struct RtGroupTombstones {
    stopped_ring: Box<[Option<AudioGroupId>]>,
    ring_cursor: usize,
    scene_floors: Box<[Option<(AudioSceneKey, u64)>]>,
}

impl RtGroupTombstones {
    fn new(ring_cap: usize, max_scenes: usize) -> Self {
        Self {
            stopped_ring: vec![None; ring_cap.max(1)].into_boxed_slice(),
            ring_cursor: 0,
            scene_floors: vec![None; max_scenes.max(1)].into_boxed_slice(),
        }
    }

    fn record_stopped(&mut self, group: AudioGroupId) {
        self.stopped_ring[self.ring_cursor] = Some(group);
        self.ring_cursor = (self.ring_cursor + 1) % self.stopped_ring.len();

        if let AudioGroupScope::Scene {
            scene,
            session_generation,
        } = group.scope
        {
            let next_floor = session_generation.saturating_add(1);
            let mut empty_idx = None;
            for (idx, entry) in self.scene_floors.iter_mut().enumerate() {
                match entry {
                    Some((k, floor)) if *k == scene => {
                        if next_floor > *floor {
                            *floor = next_floor;
                        }
                        return;
                    }
                    None if empty_idx.is_none() => empty_idx = Some(idx),
                    _ => {}
                }
            }
            if let Some(idx) = empty_idx {
                self.scene_floors[idx] = Some((scene, next_floor));
            }
        }
    }

    fn is_stopped(&self, group: AudioGroupId) -> bool {
        if let AudioGroupScope::Scene {
            scene,
            session_generation,
        } = group.scope
        {
            for entry in &self.scene_floors {
                if let Some((k, floor)) = *entry
                    && k == scene
                    && session_generation < floor
                {
                    return true;
                }
            }
        }
        self.stopped_ring.contains(&Some(group))
    }
}

/// Fixed-capacity ring of cancelled request IDs (handles `CancelRequest` arriving before `PlayClip`).
struct RtCancelTombstones {
    ring: Box<[Option<AudioRequestId>]>,
    cursor: usize,
}

impl RtCancelTombstones {
    fn new(cap: usize) -> Self {
        Self {
            ring: vec![None; cap.max(1)].into_boxed_slice(),
            cursor: 0,
        }
    }

    fn record(&mut self, id: AudioRequestId) {
        self.ring[self.cursor] = Some(id);
        self.cursor = (self.cursor + 1) % self.ring.len();
    }

    fn take_if_cancelled(&mut self, id: AudioRequestId) -> bool {
        for slot in &mut self.ring {
            if *slot == Some(id) {
                *slot = None;
                return true;
            }
        }
        false
    }
}

/// Real-time-safe protocol processor owned exclusively by the audio callback context.
///
/// All buffers are preallocated in [`RtProtocolCore::new`]; [`RtProtocolCore::step_protocol`]
/// performs zero heap allocations, zero locks, and zero panics.
pub struct RtProtocolCore {
    work_budget: AudioWorkBudget,
    resources: ResourceReader,
    transport: RtTransportEndpoints,
    voices: Box<[RtVoiceSlot]>,
    buses: Box<[BusParams]>,
    group_tombstones: RtGroupTombstones,
    paused_groups: Box<[Option<AudioGroupId>]>,
    cancel_tombstones: RtCancelTombstones,
    pending_group_acks: Box<[Option<AudioGroupId>]>,
    pending_graph_acks: Box<[Option<u64>]>,
    master_volume: f32,
    listener: ListenerState,
    current_graph_generation: u64,
    shutting_down: bool,
    voice_scan_cursor: usize,
    last_read_sample_sum: f32,
}

impl RtProtocolCore {
    #[must_use]
    pub fn new(
        config: &AudioEngineConfig,
        resources: ResourceReader,
        transport: RtTransportEndpoints,
    ) -> Self {
        Self {
            work_budget: config.work_budget,
            resources,
            transport,
            voices: vec![RtVoiceSlot::empty(); config.max_logical_voices.max(1)].into_boxed_slice(),
            buses: vec![BusParams::default(); config.max_buses.max(1)].into_boxed_slice(),
            group_tombstones: RtGroupTombstones::new(
                config.max_group_tombstones,
                config.max_groups,
            ),
            paused_groups: vec![None; config.max_groups.max(1)].into_boxed_slice(),
            cancel_tombstones: RtCancelTombstones::new(config.max_cancel_tombstones),
            pending_group_acks: vec![None; config.max_groups.max(1)].into_boxed_slice(),
            pending_graph_acks: vec![None; 16].into_boxed_slice(),
            master_volume: 1.0,
            listener: ListenerState::default(),
            current_graph_generation: 0,
            shutting_down: false,
            voice_scan_cursor: 0,
            last_read_sample_sum: 0.0,
        }
    }

    #[inline]
    #[must_use]
    pub fn master_volume(&self) -> f32 {
        self.master_volume
    }

    #[inline]
    #[must_use]
    pub fn listener(&self) -> ListenerState {
        self.listener
    }

    #[inline]
    #[must_use]
    pub fn bus_params(&self, bus: AudioBusId) -> Option<BusParams> {
        self.buses.get(bus.0 as usize).copied()
    }

    #[inline]
    #[must_use]
    pub fn voice_params(&self, voice: VoiceId) -> Option<VoiceParams> {
        let slot = self.voices.get(voice.index as usize)?;
        if slot.state != RtVoiceState::Free && slot.generation == voice.generation {
            Some(slot.params)
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub fn active_voice_count(&self) -> usize {
        self.voices
            .iter()
            .filter(|v| v.state != RtVoiceState::Free)
            .count()
    }

    #[inline]
    #[must_use]
    pub fn last_read_sample_sum(&self) -> f32 {
        self.last_read_sample_sum
    }

    /// Executes one bounded callback tick following the normative 7-step order (Rev 3 §2.3).
    ///
    /// Performs zero heap allocations, zero locks, and zero panics.
    pub fn step_protocol(&mut self, frames: usize, mixer_sample_rate: u32, output_sample_rate: u32) {
        // Flush any deferred group/graph acks first.
        self.flush_pending_acks();

        // Step 1 & 2: Drain bounded critical control commands & update group tombstones.
        self.process_critical_commands();

        // Step 3: Read coalesced global, bus, and voice state (critical lifecycle dominates).
        self.process_coalesced_state();

        // Step 4: Drain bounded play requests (only while feedback ring has space to report
        // RequestResolved or PlayRejected without ever dropping a resource pin).
        self.process_play_commands();

        // Step 5 & 6: Advance logical voices, verify pinned PCM views, and publish completions.
        self.advance_voices(frames, mixer_sample_rate);

        // Flush any newly queued group/graph acks.
        self.flush_pending_acks();

        // Step 7: Publish observational telemetry and dual-domain AudioClock.
        self.publish_telemetry(frames, mixer_sample_rate, output_sample_rate);
    }

    fn process_critical_commands(&mut self) {
        let mut processed = 0;
        let mut graph_ops = 0;

        while processed < self.work_budget.max_critical_commands {
            let Some(cmd) = self.transport.critical_rx.try_pop() else {
                break;
            };
            processed += 1;

            match cmd {
                CriticalControlCmd::Shutdown { fade_ms: _ } => {
                    self.shutting_down = true;
                    for idx in 0..self.voices.len() {
                        if self.voices[idx].state != RtVoiceState::Free {
                            self.finish_voice_slot(idx, VoiceFinishReason::Shutdown);
                        }
                    }
                    self.transport.telemetry.shutdown_ack.store(true, Ordering::Release);
                }
                CriticalControlCmd::StopGroup(group) => {
                    self.group_tombstones.record_stopped(group);
                    self.set_group_paused_flag(group, false);
                    for idx in 0..self.voices.len() {
                        if self.voices[idx].state != RtVoiceState::Free
                            && self.voices[idx].group == group
                        {
                            self.finish_voice_slot(idx, VoiceFinishReason::GroupStopped);
                        }
                    }
                    self.queue_group_stopped_ack(group);
                }
                CriticalControlCmd::PauseGroup(group) => {
                    if !self.group_tombstones.is_stopped(group) {
                        self.set_group_paused_flag(group, true);
                    }
                }
                CriticalControlCmd::ResumeGroup(group) => {
                    self.set_group_paused_flag(group, false);
                }
                CriticalControlCmd::CancelRequest(req_id) => {
                    // Check if already active; if so, stop immediately. Otherwise tombstone it
                    // so a delayed PlayClip carrying `req_id` will be rejected.
                    let mut stopped_active = false;
                    for idx in 0..self.voices.len() {
                        if self.voices[idx].state != RtVoiceState::Free
                            && self.voices[idx].request_id == req_id
                        {
                            self.finish_voice_slot(idx, VoiceFinishReason::Stopped);
                            stopped_active = true;
                            break;
                        }
                    }
                    if !stopped_active {
                        self.cancel_tombstones.record(req_id);
                    }
                }
                CriticalControlCmd::StopVoice(voice_id) => {
                    if voice_id.is_valid()
                        && let Some(slot) = self.voices.get(voice_id.index as usize)
                        && slot.state != RtVoiceState::Free
                        && slot.generation == voice_id.generation
                    {
                        self.finish_voice_slot(voice_id.index as usize, VoiceFinishReason::Stopped);
                    }
                }
                CriticalControlCmd::PauseVoice(voice_id) => {
                    if voice_id.is_valid()
                        && let Some(slot) = self.voices.get_mut(voice_id.index as usize)
                        && slot.state == RtVoiceState::Playing
                        && slot.generation == voice_id.generation
                    {
                        slot.state = RtVoiceState::Paused;
                    }
                }
                CriticalControlCmd::ResumeVoice(voice_id) => {
                    if voice_id.is_valid()
                        && let Some(slot) = self.voices.get_mut(voice_id.index as usize)
                        && slot.state == RtVoiceState::Paused
                        && slot.generation == voice_id.generation
                    {
                        slot.state = RtVoiceState::Playing;
                    }
                }
                CriticalControlCmd::SwapBusGraph { graph_generation } => {
                    let old_gen = self.current_graph_generation;
                    self.current_graph_generation = graph_generation;
                    if old_gen != 0 {
                        self.queue_graph_retired_ack(old_gen);
                    }
                    graph_ops += 1;
                    if graph_ops >= self.work_budget.max_graph_operations {
                        break;
                    }
                }
            }
        }
    }

    fn process_coalesced_state(&mut self) {
        if let Some(vol) = self.transport.coalesced.master_volume.try_read_dirty() {
            self.master_volume = vol;
        }
        if let Some(listener) = self.transport.coalesced.listener.try_read_dirty() {
            self.listener = listener;
        }
        for (idx, bus_slot) in self.transport.coalesced.buses.iter().enumerate() {
            if let Some(params) = bus_slot.try_read_dirty()
                && let Some(dst) = self.buses.get_mut(idx)
            {
                *dst = params;
            }
        }

        // Bounded scan of voice parameter slots (critical lifecycle dominates: updates to
        // Free or generation-mismatched slots are strictly ignored).
        let n = self.voices.len().min(self.transport.coalesced.voices.len());
        let mut updates = 0;
        for _ in 0..n {
            if updates >= self.work_budget.max_state_updates {
                break;
            }
            let idx = self.voice_scan_cursor % n;
            self.voice_scan_cursor = (idx + 1) % n;

            if let Some(upd) = self.transport.coalesced.voices[idx].try_read_dirty() {
                updates += 1;
                let slot = &mut self.voices[idx];
                if slot.state != RtVoiceState::Free
                    && slot.generation == upd.generation
                    && let Some(params) = upd.params
                    && params.is_valid()
                {
                    slot.params = params;
                }
            }
        }
    }

    fn process_play_commands(&mut self) {
        let mut processed = 0;
        while processed < self.work_budget.max_play_commands {
            // Backpressure invariant: guarantee space in critical feedback ring before popping
            // so RequestResolved / PlayRejected (and resource pin return) can NEVER be dropped.
            if self.transport.feedback_tx.available_space() == 0 {
                break;
            }
            let Some(cmd) = self.transport.play_rx.try_pop() else {
                break;
            };
            processed += 1;

            match cmd {
                PlayCmd::PlayClip {
                    request_id,
                    request,
                } => {
                    if self.shutting_down {
                        let _ = self.transport.feedback_tx.try_push(
                            CriticalFeedback::PlayRejected {
                                request_id,
                                resource: request.resource,
                                reason: RejectReason::EngineShuttingDown,
                            },
                        );
                        continue;
                    }
                    if self.cancel_tombstones.take_if_cancelled(request_id) {
                        let _ = self.transport.feedback_tx.try_push(
                            CriticalFeedback::PlayRejected {
                                request_id,
                                resource: request.resource,
                                reason: RejectReason::RequestCancelled,
                            },
                        );
                        continue;
                    }
                    if self.group_tombstones.is_stopped(request.group) {
                        let _ = self.transport.feedback_tx.try_push(
                            CriticalFeedback::PlayRejected {
                                request_id,
                                resource: request.resource,
                                reason: RejectReason::GroupStopped,
                            },
                        );
                        continue;
                    }
                    let Some(pcm) = self.resources.get(request.resource) else {
                        let _ = self.transport.feedback_tx.try_push(
                            CriticalFeedback::PlayRejected {
                                request_id,
                                resource: request.resource,
                                reason: RejectReason::InvalidResource,
                            },
                        );
                        continue;
                    };

                    // Find a slot that is BOTH locally Free AND acknowledged Free by main thread.
                    let mut acquired_idx = None;
                    for idx in 0..self.voices.len() {
                        if self.voices[idx].state == RtVoiceState::Free
                            && self.transport.voice_slots.rt_try_acquire(idx)
                        {
                            acquired_idx = Some(idx);
                            break;
                        }
                    }

                    let Some(slot_idx) = acquired_idx else {
                        let _ = self.transport.feedback_tx.try_push(
                            CriticalFeedback::PlayRejected {
                                request_id,
                                resource: request.resource,
                                reason: RejectReason::VoicePoolExhausted,
                            },
                        );
                        continue;
                    };

                    let next_gen = next_nonzero_gen(self.voices[slot_idx].generation);
                    self.voices[slot_idx] = RtVoiceSlot {
                        generation: next_gen,
                        state: RtVoiceState::Playing,
                        request_id,
                        resource: request.resource,
                        group: request.group,
                        bus: request.bus,
                        params: request.params,
                        looping: request.looping,
                        priority: request.priority,
                        cursor_frames: 0.0,
                        total_frames: pcm.frame_count,
                        source_sample_rate: pcm.sample_rate,
                    };

                    let voice_id = VoiceId::new(slot_idx as u32, next_gen);
                    let _ = self
                        .transport
                        .feedback_tx
                        .try_push(CriticalFeedback::RequestResolved {
                            request_id,
                            voice_id,
                            resource: request.resource,
                        });
                }
                PlayCmd::PlayStream { request_id, .. } => {
                    let _ = self.transport.feedback_tx.try_push(
                        CriticalFeedback::PlayRejected {
                            request_id,
                            resource: AudioResourceHandle::INVALID,
                            reason: RejectReason::InvalidResource,
                        },
                    );
                }
            }
        }
    }

    fn advance_voices(&mut self, frames: usize, mixer_sample_rate: u32) {
        if frames == 0 || mixer_sample_rate == 0 {
            return;
        }
        let mut sample_sum = 0.0_f32;

        for idx in 0..self.voices.len() {
            let slot = self.voices[idx];
            if slot.state != RtVoiceState::Playing {
                continue;
            }
            if self.is_group_paused(slot.group) {
                continue;
            }
            if let Some(bus) = self.buses.get(slot.bus.0 as usize)
                && bus.paused
            {
                continue;
            }

            // Protocol 1 proof: read the pinned PCM slice on RT thread (zero alloc, zero race).
            if let Some(view) = self.resources.get(slot.resource)
                && !view.samples.is_empty()
            {
                let frame_idx = (slot.cursor_frames as usize).min(view.frame_count.saturating_sub(1) as usize);
                let sample_idx = frame_idx * (view.channels as usize);
                if let Some(&s) = view.samples.get(sample_idx) {
                    sample_sum += s * slot.params.volume;
                }
            }

            let step = (frames as f64)
                * (slot.source_sample_rate as f64 / mixer_sample_rate as f64)
                * (slot.params.pitch as f64);
            let next_cursor = slot.cursor_frames + step;

            if slot.total_frames == 0 || next_cursor >= slot.total_frames as f64 {
                if slot.looping && slot.total_frames > 0 {
                    self.voices[idx].cursor_frames = next_cursor % (slot.total_frames as f64);
                } else {
                    self.finish_voice_slot(idx, VoiceFinishReason::Completed);
                }
            } else {
                self.voices[idx].cursor_frames = next_cursor;
            }
        }

        self.last_read_sample_sum = sample_sum;
    }

    fn finish_voice_slot(&mut self, slot_idx: usize, reason: VoiceFinishReason) {
        let slot = &mut self.voices[slot_idx];
        if slot.state == RtVoiceState::Free {
            return;
        }
        let record = VoiceCompletionRecord {
            voice_id: VoiceId::new(slot_idx as u32, slot.generation),
            request_id: slot.request_id,
            resource: slot.resource,
            stream: crate::stream::StreamHandle::INVALID,
            group: slot.group,
            reason,
        };
        slot.state = RtVoiceState::Free;

        // Try pushing to critical feedback ring; if full, arm the fallback atomic bitset.
        // In BOTH cases, the slot is locked in VOICE_SLOT_FINISHED_PENDING_ACK until main
        // thread reads the completion record and transitions it back to VOICE_SLOT_FREE.
        let ring_full = self
            .transport
            .feedback_tx
            .try_push(CriticalFeedback::VoiceFinishedSlot(slot_idx as u32))
            .is_err();
        self.transport
            .voice_slots
            .rt_publish_finished(slot_idx, record, ring_full);
    }

    fn queue_group_stopped_ack(&mut self, group: AudioGroupId) {
        if self
            .transport
            .feedback_tx
            .try_push(CriticalFeedback::GroupStopped(group))
            .is_ok()
        {
            return;
        }
        for slot in &mut self.pending_group_acks {
            if *slot == Some(group) {
                return;
            }
            if slot.is_none() {
                *slot = Some(group);
                return;
            }
        }
    }

    fn queue_graph_retired_ack(&mut self, graph_generation: u64) {
        if self
            .transport
            .feedback_tx
            .try_push(CriticalFeedback::GraphRetired { graph_generation })
            .is_ok()
        {
            return;
        }
        for slot in &mut self.pending_graph_acks {
            if slot.is_none() {
                *slot = Some(graph_generation);
                return;
            }
        }
    }

    fn flush_pending_acks(&mut self) {
        for slot in &mut self.pending_group_acks {
            if let Some(group) = *slot {
                if self
                    .transport
                    .feedback_tx
                    .try_push(CriticalFeedback::GroupStopped(group))
                    .is_ok()
                {
                    *slot = None;
                } else {
                    break;
                }
            }
        }
        for slot in &mut self.pending_graph_acks {
            if let Some(graph_generation) = *slot {
                if self
                    .transport
                    .feedback_tx
                    .try_push(CriticalFeedback::GraphRetired { graph_generation })
                    .is_ok()
                {
                    *slot = None;
                } else {
                    break;
                }
            }
        }
    }

    fn set_group_paused_flag(&mut self, group: AudioGroupId, paused: bool) {
        if paused {
            let mut empty = None;
            for (idx, slot) in self.paused_groups.iter().enumerate() {
                if *slot == Some(group) {
                    return;
                }
                if slot.is_none() && empty.is_none() {
                    empty = Some(idx);
                }
            }
            if let Some(idx) = empty {
                self.paused_groups[idx] = Some(group);
            }
        } else {
            for slot in &mut self.paused_groups {
                if *slot == Some(group) {
                    *slot = None;
                }
            }
        }
    }

    fn is_group_paused(&self, group: AudioGroupId) -> bool {
        self.paused_groups.contains(&Some(group))
    }

    fn publish_telemetry(&self, frames: usize, mixer_sample_rate: u32, output_sample_rate: u32) {
        let t = &self.transport.telemetry;
        t.mixer_sample_rate
            .store(mixer_sample_rate, Ordering::Relaxed);
        t.output_sample_rate
            .store(output_sample_rate, Ordering::Relaxed);
        t.mixer_frames
            .fetch_add(frames as u64, Ordering::Release);
        t.output_frames
            .fetch_add(frames as u64, Ordering::Release);
        t.active_physical_voices
            .store(self.active_voice_count() as u32, Ordering::Relaxed);
    }
}

#[inline]
const fn next_nonzero_gen(current: u32) -> u32 {
    let next = current.wrapping_add(1);
    if next == 0 { 1 } else { next }
}
