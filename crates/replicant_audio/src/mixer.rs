//! Phase 1B Real-Time Mixer: zero-allocation stereo `f32` rendering, linear resampling,
//! equal-power stereo panning, bus gain/mute/pause, anti-click fades, `-0.5 dBFS` bounded
//! soft clipper, and arbitrary callback frame-count handling.

use std::f32::consts::FRAC_PI_4;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::bus_graph::{BusGraphConfig, CompiledBusGraph, SharedBusGraphSwap};
use crate::dsp::{AudioBuffer, DspContext};
use crate::resource::ResourceReader;
use crate::spatial::{AudioWorldSettings, SpatialSourceState, evaluate_spatial};
use crate::stream::{
    LoopRegion, NO_SEEK_REQUESTED, SharedStreamSlots, StreamHandle, UnderrunPolicy,
};
use crate::transport::{
    CriticalControlCmd, CriticalFeedback, PlayCmd, RtTransportEndpoints, VoiceCompletionRecord,
};
use crate::types::{
    AudioBusId, AudioEngineConfig, AudioGroupId, AudioGroupKind, AudioGroupScope, AudioRequestId,
    AudioResourceHandle, AudioSceneKey, AudioWorkBudget, BusParams, ListenerState, RejectReason,
    VoiceFinishReason, VoiceId, VoiceParams,
};

/// Internal fixed sub-block size (frames) used to keep stack/scratch buffers bounded
/// regardless of arbitrary OS callback lengths.
pub const MIXER_SUB_BLOCK_FRAMES: usize = 64;

/// `-0.5 dBFS` master limiter ceiling (`10^(-0.5 / 20)`).
pub const MASTER_CEILING_LINEAR: f32 = 0.944_060_86;

/// Soft-clipper knee threshold (`0.85 * ceiling`); signals below this pass linearly.
const SOFT_CLIP_KNEE: f32 = MASTER_CEILING_LINEAR * 0.85;

/// Default anti-click stop/promotion fade duration in milliseconds.
const DEFAULT_STOP_FADE_MS: f32 = 5.0;

/// Parameter smoothing time constant (~10 ms exponential ramp).
const PARAM_SMOOTH_SECS: f32 = 0.010;

/// Minimum physical residency before equal-priority demotion (100 ms).
const MIN_PHYSICAL_RESIDENCY_SECS: f32 = 0.100;

/// +3 dB promotion hysteresis ratio (`10^(3/20)`).
const VIRTUAL_PROMOTE_HYSTERESIS: f32 = 1.412_537_6;

/// Priority threshold treated as critical (eligible for reserved UI/critical physical slots).
const CRITICAL_PRIORITY_THRESHOLD: u8 = 240;

/// Logical runtime state of a mixer voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerVoiceState {
    Free,
    Playing,
    Virtualized,
    Seeking,
    Starved,
    Paused,
    FadingOut(VoiceFinishReason),
}

#[derive(Debug, Clone, Copy)]
struct MixerVoiceSlot {
    generation: u32,
    state: MixerVoiceState,
    request_id: AudioRequestId,
    resource: AudioResourceHandle,
    stream: StreamHandle,
    loop_region: Option<LoopRegion>,
    stream_prev_frame: [f32; 2],
    stream_curr_frame: [f32; 2],
    stream_frac: f64,
    stream_primed: bool,
    group: AudioGroupId,
    bus: AudioBusId,
    target_params: VoiceParams,
    spatial: SpatialSourceState,
    smoothed_volume: f32,
    smoothed_pan: f32,
    fade_gain: f32,
    fade_step_per_frame: f32,
    fading_in: bool,
    physical_residency_frames: u64,
    last_effective_gain: f32,
    last_virtualize_hint: bool,
    looping: bool,
    priority: u8,
    cursor_frames: f64,
    total_frames: u64,
    source_sample_rate: u32,
}

impl MixerVoiceSlot {
    const fn empty() -> Self {
        Self {
            generation: 0,
            state: MixerVoiceState::Free,
            request_id: AudioRequestId::INVALID,
            resource: AudioResourceHandle::INVALID,
            stream: StreamHandle::INVALID,
            loop_region: None,
            stream_prev_frame: [0.0, 0.0],
            stream_curr_frame: [0.0, 0.0],
            stream_frac: 0.0,
            stream_primed: false,
            group: AudioGroupId::application(AudioGroupKind::Gameplay, 0),
            bus: AudioBusId::MASTER,
            target_params: VoiceParams {
                volume: 1.0,
                pitch: 1.0,
                pan: 0.0,
            },
            spatial: SpatialSourceState {
                mode: crate::spatial::SpatialMode::NonSpatial,
                position: [0.0, 0.0, 0.0],
                forward: [0.0, 0.0, -1.0],
                velocity: [0.0, 0.0, 0.0],
            },
            smoothed_volume: 1.0,
            smoothed_pan: 0.0,
            fade_gain: 1.0,
            fade_step_per_frame: 0.0,
            fading_in: false,
            physical_residency_frames: 0,
            last_effective_gain: 0.0,
            last_virtualize_hint: false,
            looping: false,
            priority: 0,
            cursor_frames: 0.0,
            total_frames: 0,
            source_sample_rate: 48_000,
        }
    }

    #[inline]
    fn is_reserved_tier(&self) -> bool {
        self.group.kind == AudioGroupKind::SystemUi
            || self.bus == AudioBusId::UI
            || self.priority >= CRITICAL_PRIORITY_THRESHOLD
    }
}

/// Fixed-capacity group tombstone ring + per-scene monotonic session floors.
struct MixerGroupTombstones {
    stopped_ring: Box<[Option<AudioGroupId>]>,
    ring_cursor: usize,
    scene_floors: Box<[Option<(AudioSceneKey, u64)>]>,
}

impl MixerGroupTombstones {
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

struct MixerCancelTombstones {
    ring: Box<[Option<AudioRequestId>]>,
    cursor: usize,
}

impl MixerCancelTombstones {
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

/// Preallocated linear stereo output resampler used when `mixer_sample_rate != output_sample_rate`.
struct OutputResampler {
    prev_frame: [f32; 2],
    curr_frame: [f32; 2],
    phase: f64,
    initialized: bool,
    scratch: Box<[f32]>,
    scratch_frames: usize,
    scratch_pos: usize,
}

impl OutputResampler {
    fn new() -> Self {
        Self {
            prev_frame: [0.0, 0.0],
            curr_frame: [0.0, 0.0],
            phase: 0.0,
            initialized: false,
            scratch: vec![0.0_f32; MIXER_SUB_BLOCK_FRAMES * 2].into_boxed_slice(),
            scratch_frames: 0,
            scratch_pos: 0,
        }
    }
}

/// Bounded `-0.5 dBFS` soft clipper with linear passthrough below the knee.
/// Guarantees finite output strictly within `[-MASTER_CEILING_LINEAR, MASTER_CEILING_LINEAR]`.
#[inline]
#[must_use]
pub fn soft_clip_master(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let ax = x.abs();
    if ax <= SOFT_CLIP_KNEE {
        return x;
    }
    let headroom = MASTER_CEILING_LINEAR - SOFT_CLIP_KNEE;
    let excess = (ax - SOFT_CLIP_KNEE) / headroom;
    let shaped = SOFT_CLIP_KNEE + headroom * excess.tanh();
    shaped.copysign(x)
}

/// Real-time-safe stereo `f32` audio mixer owned exclusively by the audio backend callback.
///
/// Preallocates all buffers at construction; [`Self::render_stereo_f32`] and
/// [`Self::step_null`] perform zero heap allocations, zero locks, and zero panics.
pub struct RealTimeMixer {
    work_budget: AudioWorkBudget,
    max_physical_voices: usize,
    reserved_ui_physical_voices: usize,
    resources: ResourceReader,
    streams: Arc<SharedStreamSlots>,
    graph_swap: Arc<SharedBusGraphSwap>,
    bus_graph: Box<CompiledBusGraph>,
    transport: RtTransportEndpoints,
    voices: Box<[MixerVoiceSlot]>,
    buses: Box<[BusParams]>,
    group_tombstones: MixerGroupTombstones,
    paused_groups: Box<[Option<AudioGroupId>]>,
    cancel_tombstones: MixerCancelTombstones,
    pending_group_acks: Box<[Option<AudioGroupId>]>,
    pending_graph_acks: Box<[Option<u64>]>,
    sub_block_buf: Box<[f32]>,
    output_resampler: OutputResampler,
    mixer_sample_rate: u32,
    master_volume: f32,
    smoothed_master_volume: f32,
    listener: ListenerState,
    world_settings: AudioWorldSettings,
    current_graph_generation: u64,
    shutting_down: bool,
    shutdown_fade_remaining_frames: u32,
    shutdown_fade_total_frames: u32,
    voice_scan_cursor: usize,
}

impl RealTimeMixer {
    #[must_use]
    pub fn new(
        config: &AudioEngineConfig,
        mixer_sample_rate: u32,
        resources: ResourceReader,
        streams: Arc<SharedStreamSlots>,
        graph_swap: Arc<SharedBusGraphSwap>,
        transport: RtTransportEndpoints,
    ) -> Self {
        let max_logical = config.max_logical_voices.max(1);
        let max_physical = config.max_physical_voices.clamp(1, max_logical);
        let reserved_ui = config
            .reserved_ui_physical_voices
            .min(max_physical.saturating_sub(1));
        let sr = mixer_sample_rate.max(1);
        let initial_graph = BusGraphConfig::default_tree()
            .compile(1, sr, config.max_buses, config.max_dsp_nodes_per_bus)
            .expect("default bus tree is always valid");
        Self {
            work_budget: config.work_budget,
            max_physical_voices: max_physical,
            reserved_ui_physical_voices: reserved_ui,
            resources,
            streams,
            graph_swap,
            bus_graph: Box::new(initial_graph),
            transport,
            voices: vec![MixerVoiceSlot::empty(); max_logical].into_boxed_slice(),
            buses: vec![BusParams::default(); config.max_buses.max(1)].into_boxed_slice(),
            group_tombstones: MixerGroupTombstones::new(
                config.max_group_tombstones,
                config.max_groups,
            ),
            paused_groups: vec![None; config.max_groups.max(1)].into_boxed_slice(),
            cancel_tombstones: MixerCancelTombstones::new(config.max_cancel_tombstones),
            pending_group_acks: vec![None; config.max_groups.max(1)].into_boxed_slice(),
            pending_graph_acks: vec![None; 16].into_boxed_slice(),
            sub_block_buf: vec![0.0_f32; MIXER_SUB_BLOCK_FRAMES * 2].into_boxed_slice(),
            output_resampler: OutputResampler::new(),
            mixer_sample_rate: sr,
            master_volume: 1.0,
            smoothed_master_volume: 1.0,
            listener: ListenerState::default(),
            world_settings: AudioWorldSettings::default(),
            current_graph_generation: 1,
            shutting_down: false,
            shutdown_fade_remaining_frames: 0,
            shutdown_fade_total_frames: 0,
            voice_scan_cursor: 0,
        }
    }

    #[inline]
    #[must_use]
    pub fn mixer_sample_rate(&self) -> u32 {
        self.mixer_sample_rate
    }

    /// Updates internal mixer sample rate (used when `internal_sample_rate == None` and the
    /// OS device changes rate; existing voice cursors preserve elapsed playback time).
    #[inline]
    pub fn set_mixer_sample_rate(&mut self, sample_rate: u32) {
        self.mixer_sample_rate = sample_rate.max(1);
    }

    #[inline]
    #[must_use]
    pub fn active_voice_count(&self) -> usize {
        self.voices
            .iter()
            .filter(|v| v.state != MixerVoiceState::Free)
            .count()
    }

    #[inline]
    #[must_use]
    pub fn physical_voice_count(&self) -> usize {
        self.voices
            .iter()
            .filter(|v| {
                matches!(
                    v.state,
                    MixerVoiceState::Playing
                        | MixerVoiceState::Seeking
                        | MixerVoiceState::Starved
                        | MixerVoiceState::FadingOut(_)
                )
            })
            .count()
    }

    #[inline]
    #[must_use]
    pub fn virtual_voice_count(&self) -> usize {
        self.voices
            .iter()
            .filter(|v| v.state == MixerVoiceState::Virtualized)
            .count()
    }

    /// Advances the exact same logical voice lifecycle & `AudioClock` without producing
    /// audible output (used by [`crate::backend::NullBackend`]).
    pub fn step_null(&mut self, frames: usize, output_sample_rate: u32) {
        let out_rate = output_sample_rate.max(1);
        self.process_control_and_plays();

        let mut remaining = frames;
        while remaining > 0 {
            let chunk = remaining.min(MIXER_SUB_BLOCK_FRAMES);
            self.render_internal_sub_block_into_scratch(chunk, false);
            remaining -= chunk;
        }

        self.flush_pending_acks();
        self.publish_telemetry(frames as u64, frames as u64, out_rate);
    }

    /// Renders `out_interleaved_stereo.len() / 2` stereo frames at `output_sample_rate`.
    /// Handles arbitrary callback buffer lengths and optional output resampling with zero
    /// heap allocations.
    pub fn render_stereo_f32(&mut self, out_interleaved_stereo: &mut [f32], output_sample_rate: u32) {
        let out_frames = out_interleaved_stereo.len() / 2;
        if out_frames == 0 {
            self.process_control_and_plays();
            self.flush_pending_acks();
            return;
        }
        let out_rate = output_sample_rate.max(1);

        self.process_control_and_plays();

        let rendered_mixer_frames: u64 = if self.mixer_sample_rate == out_rate {
            let mut offset = 0;
            while offset < out_frames {
                let chunk = (out_frames - offset).min(MIXER_SUB_BLOCK_FRAMES);
                self.render_internal_sub_block_into_scratch(chunk, true);
                let dst = &mut out_interleaved_stereo[offset * 2..(offset + chunk) * 2];
                dst.copy_from_slice(&self.sub_block_buf[..chunk * 2]);
                offset += chunk;
            }
            out_frames as u64
        } else {
            self.render_resampled(out_interleaved_stereo, out_frames, out_rate)
        };

        self.flush_pending_acks();
        self.publish_telemetry(rendered_mixer_frames, out_frames as u64, out_rate);
    }

    fn render_resampled(
        &mut self,
        out_interleaved_stereo: &mut [f32],
        out_frames: usize,
        output_sample_rate: u32,
    ) -> u64 {
        let ratio = self.mixer_sample_rate as f64 / output_sample_rate as f64;
        let mut mixer_frames_rendered = 0u64;

        if !self.output_resampler.initialized {
            let f0 = self.pull_one_mixer_frame(&mut mixer_frames_rendered);
            let f1 = self.pull_one_mixer_frame(&mut mixer_frames_rendered);
            self.output_resampler.prev_frame = f0;
            self.output_resampler.curr_frame = f1;
            self.output_resampler.phase = 0.0;
            self.output_resampler.initialized = true;
        }

        for i in 0..out_frames {
            while self.output_resampler.phase >= 1.0 {
                self.output_resampler.phase -= 1.0;
                self.output_resampler.prev_frame = self.output_resampler.curr_frame;
                self.output_resampler.curr_frame =
                    self.pull_one_mixer_frame(&mut mixer_frames_rendered);
            }
            let t = self.output_resampler.phase as f32;
            let p = self.output_resampler.prev_frame;
            let c = self.output_resampler.curr_frame;
            out_interleaved_stereo[i * 2] = p[0] + (c[0] - p[0]) * t;
            out_interleaved_stereo[i * 2 + 1] = p[1] + (c[1] - p[1]) * t;
            self.output_resampler.phase += ratio;
        }

        mixer_frames_rendered
    }

    fn pull_one_mixer_frame(&mut self, rendered_counter: &mut u64) -> [f32; 2] {
        if self.output_resampler.scratch_pos >= self.output_resampler.scratch_frames {
            self.render_internal_sub_block_into_scratch(MIXER_SUB_BLOCK_FRAMES, true);
            self.output_resampler
                .scratch
                .copy_from_slice(&self.sub_block_buf);
            self.output_resampler.scratch_frames = MIXER_SUB_BLOCK_FRAMES;
            self.output_resampler.scratch_pos = 0;
            *rendered_counter += MIXER_SUB_BLOCK_FRAMES as u64;
        }
        let p = self.output_resampler.scratch_pos;
        self.output_resampler.scratch_pos += 1;
        [
            self.output_resampler.scratch[p * 2],
            self.output_resampler.scratch[p * 2 + 1],
        ]
    }

    fn process_control_and_plays(&mut self) {
        self.flush_pending_acks();
        self.process_critical_commands();
        self.process_coalesced_state();
        self.process_play_commands();
        self.rebalance_physical_and_virtual_voices();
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
                CriticalControlCmd::Shutdown { fade_ms } => {
                    self.shutting_down = true;
                    let fade_frames = ((fade_ms as f64 / 1000.0) * self.mixer_sample_rate as f64)
                        .round() as u32;
                    if fade_frames == 0 || self.active_voice_count() == 0 {
                        for idx in 0..self.voices.len() {
                            if self.voices[idx].state != MixerVoiceState::Free {
                                self.finish_voice_slot(idx, VoiceFinishReason::Shutdown);
                            }
                        }
                        self.shutdown_fade_remaining_frames = 0;
                        self.shutdown_fade_total_frames = 0;
                        self.transport
                            .telemetry
                            .shutdown_ack
                            .store(true, Ordering::Release);
                    } else {
                        self.shutdown_fade_total_frames = fade_frames;
                        self.shutdown_fade_remaining_frames = fade_frames;
                    }
                }
                CriticalControlCmd::StopGroup(group) => {
                    self.group_tombstones.record_stopped(group);
                    self.set_group_paused_flag(group, false);
                    for idx in 0..self.voices.len() {
                        if self.voices[idx].state != MixerVoiceState::Free
                            && self.voices[idx].group == group
                        {
                            self.begin_voice_fade_out(idx, VoiceFinishReason::GroupStopped);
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
                    let mut stopped = false;
                    for idx in 0..self.voices.len() {
                        if self.voices[idx].state != MixerVoiceState::Free
                            && self.voices[idx].request_id == req_id
                        {
                            self.begin_voice_fade_out(idx, VoiceFinishReason::Stopped);
                            stopped = true;
                            break;
                        }
                    }
                    if !stopped {
                        self.cancel_tombstones.record(req_id);
                    }
                }
                CriticalControlCmd::StopVoice(voice_id) => {
                    if voice_id.is_valid()
                        && let Some(slot) = self.voices.get(voice_id.index as usize)
                        && slot.state != MixerVoiceState::Free
                        && slot.generation == voice_id.generation
                    {
                        self.begin_voice_fade_out(
                            voice_id.index as usize,
                            VoiceFinishReason::Stopped,
                        );
                    }
                }
                CriticalControlCmd::PauseVoice(voice_id) => {
                    if voice_id.is_valid()
                        && let Some(slot) = self.voices.get_mut(voice_id.index as usize)
                        && matches!(
                            slot.state,
                            MixerVoiceState::Playing
                                | MixerVoiceState::Virtualized
                                | MixerVoiceState::Seeking
                                | MixerVoiceState::Starved
                        )
                        && slot.generation == voice_id.generation
                    {
                        slot.state = MixerVoiceState::Paused;
                    }
                }
                CriticalControlCmd::ResumeVoice(voice_id) => {
                    if voice_id.is_valid()
                        && let Some(slot) = self.voices.get_mut(voice_id.index as usize)
                        && slot.state == MixerVoiceState::Paused
                        && slot.generation == voice_id.generation
                    {
                        slot.state = MixerVoiceState::Playing;
                    }
                }
                CriticalControlCmd::SwapBusGraph { graph_generation } => {
                    if let Some(old_gen) = self.graph_swap.rt_try_swap(&mut self.bus_graph) {
                        self.current_graph_generation = self.bus_graph.generation;
                        // Apply initial bus params from the newly swapped graph.
                        for (idx, node_opt) in self.bus_graph.nodes.iter().enumerate() {
                            if let Some(node) = node_opt
                                && let Some(dst) = self.buses.get_mut(idx)
                            {
                                *dst = node.initial_params;
                            }
                        }
                        self.queue_graph_retired_ack(old_gen);
                    } else {
                        let old_gen = self.current_graph_generation;
                        self.current_graph_generation = graph_generation;
                        if old_gen != 0 {
                            self.queue_graph_retired_ack(old_gen);
                        }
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
        if let Some(ws) = self.transport.coalesced.world_settings.try_read_dirty() {
            self.world_settings = ws.sanitized();
        }
        for (idx, bus_slot) in self.transport.coalesced.buses.iter().enumerate() {
            if let Some(params) = bus_slot.try_read_dirty()
                && let Some(dst) = self.buses.get_mut(idx)
            {
                *dst = params;
            }
        }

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
                if matches!(
                    slot.state,
                    MixerVoiceState::Playing
                        | MixerVoiceState::Virtualized
                        | MixerVoiceState::Paused
                ) && slot.generation == upd.generation
                {
                    if let Some(params) = upd.params
                        && params.is_valid()
                    {
                        slot.target_params = params;
                    }
                    if let Some(spatial) = upd.spatial {
                        slot.spatial = spatial;
                    }
                }
            }
        }
    }

    fn process_play_commands(&mut self) {
        let mut processed = 0;
        while processed < self.work_budget.max_play_commands {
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

                    let mut acquired_idx = None;
                    for idx in 0..self.voices.len() {
                        if self.voices[idx].state == MixerVoiceState::Free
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
                    let init_eval =
                        evaluate_spatial(self.world_settings, self.listener, request.spatial);
                    let init_pan = init_eval.pan_override.unwrap_or(request.params.pan);

                    self.voices[slot_idx] = MixerVoiceSlot {
                        generation: next_gen,
                        state: MixerVoiceState::Virtualized, // Rebalance promotes to Playing if eligible
                        request_id,
                        resource: request.resource,
                        stream: StreamHandle::INVALID,
                        loop_region: None,
                        stream_prev_frame: [0.0, 0.0],
                        stream_curr_frame: [0.0, 0.0],
                        stream_frac: 0.0,
                        stream_primed: false,
                        group: request.group,
                        bus: request.bus,
                        target_params: request.params,
                        spatial: request.spatial,
                        smoothed_volume: request.params.volume,
                        smoothed_pan: init_pan,
                        fade_gain: 1.0,
                        fade_step_per_frame: 0.0,
                        fading_in: false,
                        physical_residency_frames: 0,
                        last_effective_gain: 0.0,
                        last_virtualize_hint: init_eval.virtualize_hint,
                        looping: request.looping,
                        priority: request.priority,
                        cursor_frames: 0.0,
                        total_frames: pcm.frame_count,
                        source_sample_rate: pcm.sample_rate,
                    };

                    // Immediately promote newly created voice if physical capacity allows
                    // (without fade-in since it's a fresh start at frame 0).
                    let is_reserved = self.voices[slot_idx].is_reserved_tier();
                    let phys_count = self.physical_voice_count();
                    let non_reserved_phys = self
                        .voices
                        .iter()
                        .filter(|v| {
                            matches!(v.state, MixerVoiceState::Playing | MixerVoiceState::FadingOut(_))
                                && !v.is_reserved_tier()
                        })
                        .count();
                    let non_reserved_cap = self
                        .max_physical_voices
                        .saturating_sub(self.reserved_ui_physical_voices);
                    let has_room = if is_reserved {
                        phys_count < self.max_physical_voices
                    } else {
                        phys_count < self.max_physical_voices && non_reserved_phys < non_reserved_cap
                    };
                    if !init_eval.virtualize_hint && has_room {
                        self.voices[slot_idx].state = MixerVoiceState::Playing;
                    }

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
                PlayCmd::PlayStream {
                    request_id,
                    request,
                } => {
                    if self.shutting_down {
                        let _ = self.transport.feedback_tx.try_push(
                            CriticalFeedback::PlayRejected {
                                request_id,
                                resource: AudioResourceHandle::INVALID,
                                reason: RejectReason::EngineShuttingDown,
                            },
                        );
                        continue;
                    }
                    if self.cancel_tombstones.take_if_cancelled(request_id) {
                        let _ = self.transport.feedback_tx.try_push(
                            CriticalFeedback::PlayRejected {
                                request_id,
                                resource: AudioResourceHandle::INVALID,
                                reason: RejectReason::RequestCancelled,
                            },
                        );
                        continue;
                    }
                    if self.group_tombstones.is_stopped(request.group) {
                        let _ = self.transport.feedback_tx.try_push(
                            CriticalFeedback::PlayRejected {
                                request_id,
                                resource: AudioResourceHandle::INVALID,
                                reason: RejectReason::GroupStopped,
                            },
                        );
                        continue;
                    }
                    let Some(stream_slot) = self.streams.get(request.stream) else {
                        let _ = self.transport.feedback_tx.try_push(
                            CriticalFeedback::PlayRejected {
                                request_id,
                                resource: AudioResourceHandle::INVALID,
                                reason: RejectReason::InvalidResource,
                            },
                        );
                        continue;
                    };

                    let mut acquired_idx = None;
                    for idx in 0..self.voices.len() {
                        if self.voices[idx].state == MixerVoiceState::Free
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
                                resource: AudioResourceHandle::INVALID,
                                reason: RejectReason::VoicePoolExhausted,
                            },
                        );
                        continue;
                    };

                    let next_gen = next_nonzero_gen(self.voices[slot_idx].generation);
                    let init_eval =
                        evaluate_spatial(self.world_settings, self.listener, request.spatial);
                    let init_pan = init_eval.pan_override.unwrap_or(request.params.pan);
                    let sr = stream_slot.sample_rate.load(Ordering::Acquire).max(1);
                    let total = stream_slot.total_frames.load(Ordering::Acquire);

                    self.voices[slot_idx] = MixerVoiceSlot {
                        generation: next_gen,
                        state: MixerVoiceState::Seeking,
                        request_id,
                        resource: AudioResourceHandle::INVALID,
                        stream: request.stream,
                        loop_region: request.loop_region,
                        stream_prev_frame: [0.0, 0.0],
                        stream_curr_frame: [0.0, 0.0],
                        stream_frac: 0.0,
                        stream_primed: false,
                        group: request.group,
                        bus: request.bus,
                        target_params: request.params,
                        spatial: request.spatial,
                        smoothed_volume: request.params.volume,
                        smoothed_pan: init_pan,
                        fade_gain: 1.0,
                        fade_step_per_frame: 0.0,
                        fading_in: false,
                        physical_residency_frames: 0,
                        last_effective_gain: 0.0,
                        last_virtualize_hint: init_eval.virtualize_hint,
                        looping: request.looping,
                        priority: request.priority,
                        cursor_frames: 0.0,
                        total_frames: total,
                        source_sample_rate: sr,
                    };

                    if init_eval.virtualize_hint {
                        self.voices[slot_idx].state = MixerVoiceState::Virtualized;
                        stream_slot.decode_enabled.store(false, Ordering::Release);
                    }

                    let voice_id = VoiceId::new(slot_idx as u32, next_gen);
                    let _ = self
                        .transport
                        .feedback_tx
                        .try_push(CriticalFeedback::RequestResolved {
                            request_id,
                            voice_id,
                            resource: AudioResourceHandle::INVALID,
                        });
                }
            }
        }
    }

    /// Evaluates effective audible gain for all active voices and balances physical vs.
    /// virtual voice allocation using priority, +3 dB hysteresis, 100 ms residency, and
    /// reserved UI/critical physical slots (Rev 3 §5.1).
    fn rebalance_physical_and_virtual_voices(&mut self) {
        let master_bus = self.buses.first().copied().unwrap_or_default();
        let master_gain = if master_bus.muted {
            0.0
        } else {
            self.master_volume * master_bus.gain
        };
        let min_residency_frames =
            (MIN_PHYSICAL_RESIDENCY_SECS * self.mixer_sample_rate as f32).round() as u64;
        let promote_fade_frames =
            ((DEFAULT_STOP_FADE_MS / 1000.0) * self.mixer_sample_rate as f32).max(1.0);

        // 1. Update effective_audible_gain and demote voices flagged BeyondMaxDistancePolicy::Virtualize.
        for idx in 0..self.voices.len() {
            let v = self.voices[idx];
            if !matches!(v.state, MixerVoiceState::Playing | MixerVoiceState::Virtualized) {
                continue;
            }
            let bus = self.buses.get(v.bus.0 as usize).copied().unwrap_or_default();
            let bus_gain = if bus.muted { 0.0 } else { bus.gain };
            let eval = evaluate_spatial(self.world_settings, self.listener, v.spatial);
            let eff = v.target_params.volume * bus_gain * master_gain * eval.distance_gain * eval.cone_gain;

            self.voices[idx].last_effective_gain = if eff.is_finite() { eff.max(0.0) } else { 0.0 };
            self.voices[idx].last_virtualize_hint = eval.virtualize_hint;

            if matches!(
                v.state,
                MixerVoiceState::Playing | MixerVoiceState::Seeking | MixerVoiceState::Starved
            ) && eval.virtualize_hint
            {
                self.demote_voice_slot(idx);
            }
        }

        // 2. Promote eligible Virtualized voices into open slots or by displacing lower-ranked victims.
        let non_reserved_cap = self
            .max_physical_voices
            .saturating_sub(self.reserved_ui_physical_voices);

        for _ in 0..self.voices.len() {
            // Pick highest-ranked eligible Virtualized challenger.
            let mut best_challenger: Option<usize> = None;
            for idx in 0..self.voices.len() {
                let v = self.voices[idx];
                if v.state != MixerVoiceState::Virtualized || v.last_virtualize_hint {
                    continue;
                }
                let replace = match best_challenger {
                    None => true,
                    Some(prev) => challenger_outranks(&v, idx, &self.voices[prev], prev),
                };
                if replace {
                    best_challenger = Some(idx);
                }
            }
            let Some(c_idx) = best_challenger else {
                break;
            };

            let c = self.voices[c_idx];
            let c_reserved = c.is_reserved_tier();
            let phys_count = self.physical_voice_count();
            let non_reserved_phys = self
                .voices
                .iter()
                .filter(|v| {
                    matches!(v.state, MixerVoiceState::Playing | MixerVoiceState::FadingOut(_))
                        && !v.is_reserved_tier()
                })
                .count();

            let has_open_slot = if c_reserved {
                phys_count < self.max_physical_voices
            } else {
                phys_count < self.max_physical_voices && non_reserved_phys < non_reserved_cap
            };

            if has_open_slot {
                self.promote_voice_slot(c_idx, promote_fade_frames);
                continue;
            }

            // No open slot: find lowest-ranked demotable Playing victim.
            let mut worst_victim: Option<usize> = None;
            for idx in 0..self.voices.len() {
                let v = self.voices[idx];
                if v.state != MixerVoiceState::Playing {
                    continue;
                }
                // Non-reserved challenger may never displace a reserved UI/critical voice.
                if !c_reserved && v.is_reserved_tier() {
                    continue;
                }
                let replace = match worst_victim {
                    None => true,
                    Some(prev) => challenger_outranks(&self.voices[prev], prev, &v, idx),
                };
                if replace {
                    worst_victim = Some(idx);
                }
            }

            let Some(v_idx) = worst_victim else {
                break;
            };
            let v = self.voices[v_idx];

            // Enforce priority dominance, minimum residency, and +3 dB hysteresis.
            let strictly_higher_tier = (c_reserved, c.priority) > (v.is_reserved_tier(), v.priority);
            let same_tier_hysteresis = (c_reserved, c.priority) == (v.is_reserved_tier(), v.priority)
                && v.physical_residency_frames >= min_residency_frames
                && c.last_effective_gain >= v.last_effective_gain * VIRTUAL_PROMOTE_HYSTERESIS;

            if strictly_higher_tier || same_tier_hysteresis {
                self.demote_voice_slot(v_idx);
                self.promote_voice_slot(c_idx, promote_fade_frames);
            } else {
                break;
            }
        }
    }

    fn demote_voice_slot(&mut self, idx: usize) {
        let slot = &mut self.voices[idx];
        slot.state = MixerVoiceState::Virtualized;
        slot.physical_residency_frames = 0;
        slot.stream_primed = false;
        // Stop decoding for virtualized streams (Rev 3 §4: 3-position model).
        if slot.stream.is_valid()
            && let Some(s) = self.streams.get(slot.stream)
        {
            s.decode_enabled.store(false, Ordering::Release);
        }
    }

    fn promote_voice_slot(&mut self, idx: usize, fade_frames: f32) {
        let slot = &mut self.voices[idx];
        slot.physical_residency_frames = 0;
        slot.fade_gain = 0.0;
        slot.fade_step_per_frame = 1.0 / fade_frames;
        slot.fading_in = true;

        if slot.stream.is_valid() {
            // Stream promotion: enter Seeking, request decoder seek to current logical_cursor!
            slot.state = MixerVoiceState::Seeking;
            slot.stream_primed = false;
            slot.stream_frac = 0.0;
            if let Some(s) = self.streams.get(slot.stream) {
                s.seek_requested_frame
                    .store(slot.cursor_frames as u64, Ordering::Release);
                s.decode_enabled.store(true, Ordering::Release);
            }
        } else {
            slot.state = MixerVoiceState::Playing;
        }
    }

    fn render_internal_sub_block_into_scratch(&mut self, frames: usize, produce_samples: bool) {
        if produce_samples {
            self.sub_block_buf[..frames * 2].fill(0.0);
            for node in self.bus_graph.nodes.iter_mut().flatten() {
                node.sub_block[..frames * 2].fill(0.0);
            }
        }

        let smooth_alpha = 1.0 - (-1.0 / (PARAM_SMOOTH_SECS * self.mixer_sample_rate as f32)).exp();
        let master_bus = self.buses.first().copied().unwrap_or_default();

        for idx in 0..self.voices.len() {
            let voice = self.voices[idx];
            match voice.state {
                MixerVoiceState::Free | MixerVoiceState::Paused => continue,
                MixerVoiceState::Playing
                | MixerVoiceState::Virtualized
                | MixerVoiceState::Seeking
                | MixerVoiceState::Starved
                | MixerVoiceState::FadingOut(_) => {}
            }

            if !matches!(voice.state, MixerVoiceState::FadingOut(_))
                && self.is_group_paused(voice.group)
            {
                continue;
            }

            let target_bus_idx = if (voice.bus.0 as usize) < self.bus_graph.nodes.len()
                && self.bus_graph.nodes[voice.bus.0 as usize].is_some()
            {
                voice.bus.0 as usize
            } else {
                0
            };

            let bus = self
                .buses
                .get(target_bus_idx)
                .copied()
                .unwrap_or_default();
            if !matches!(voice.state, MixerVoiceState::FadingOut(_))
                && (bus.paused || master_bus.paused)
            {
                continue;
            }

            // Evaluate 2D/3D spatialization against the latest coalesced listener!
            let spatial_eval = evaluate_spatial(self.world_settings, self.listener, voice.spatial);
            let target_pan = spatial_eval.pan_override.unwrap_or(voice.target_params.pan);
            let spatial_gain = spatial_eval.distance_gain * spatial_eval.cone_gain;

            let is_stream = voice.stream.is_valid();
            let is_virtual = voice.state == MixerVoiceState::Virtualized;
            let voice_bus_scale = if is_virtual { 0.0 } else { spatial_gain };

            let mut cursor = voice.cursor_frames;
            let mut sm_vol = voice.smoothed_volume;
            let mut sm_pan = voice.smoothed_pan;
            let mut fade_gain = voice.fade_gain;
            let mut fading_in = voice.fading_in;
            let fade_step = voice.fade_step_per_frame;
            let total_frames = voice.total_frames;
            let step = (voice.source_sample_rate as f64 / self.mixer_sample_rate as f64)
                * (voice.target_params.pitch as f64)
                * (spatial_eval.doppler_pitch as f64);

            let mut finished_reason: Option<VoiceFinishReason> = None;

            if is_virtual {
                // Virtualized voice (resident OR stream): zero PCM reads or DSP; advance logical cursor!
                if total_frames == 0 && !is_stream {
                    finished_reason = Some(VoiceFinishReason::Completed);
                } else {
                    cursor += step * (frames as f64);
                    if total_frames > 0 && cursor >= total_frames as f64 {
                        if voice.looping {
                            if let Some(region) = voice.loop_region
                                && region.end_frame > region.start_frame
                            {
                                let span = (region.end_frame - region.start_frame) as f64;
                                cursor = region.start_frame as f64
                                    + ((cursor - region.start_frame as f64) % span);
                            } else {
                                cursor %= total_frames as f64;
                            }
                        } else {
                            finished_reason = Some(VoiceFinishReason::Completed);
                        }
                    }
                }
            } else if is_stream {
                let Some(s_slot) = self.streams.get(voice.stream) else {
                    self.finish_voice_slot(idx, VoiceFinishReason::Completed);
                    continue;
                };

                // Check Seeking / Starved readiness before consuming frames.
                let mut cur_state = voice.state;
                if matches!(cur_state, MixerVoiceState::Seeking | MixerVoiceState::Starved) {
                    let seek_done =
                        s_slot.seek_requested_frame.load(Ordering::Acquire) == NO_SEEK_REQUESTED;
                    let avail = s_slot.ring.available_frames();
                    let low_wm = s_slot.low_watermark_frames.load(Ordering::Acquire);
                    let eof = s_slot.eof_reached.load(Ordering::Acquire);

                    if seek_done && (avail >= low_wm || eof) {
                        let fade_frames = ((DEFAULT_STOP_FADE_MS / 1000.0)
                            * self.mixer_sample_rate as f32)
                            .max(1.0);
                        cur_state = MixerVoiceState::Playing;
                        if voice.state == MixerVoiceState::Starved {
                            fade_gain = 0.0;
                            fading_in = true;
                            self.voices[idx].fade_step_per_frame = 1.0 / fade_frames;
                        }
                        self.voices[idx].state = MixerVoiceState::Playing;
                    } else {
                        if cur_state == MixerVoiceState::Starved {
                            self.transport
                                .telemetry
                                .stream_underruns
                                .fetch_add(1, Ordering::Relaxed);
                            if s_slot.underrun_policy() == UnderrunPolicy::AdvanceCursor {
                                cursor += step * (frames as f64);
                                if total_frames > 0 && cursor >= total_frames as f64 {
                                    if voice.looping {
                                        cursor %= total_frames as f64;
                                    } else {
                                        finished_reason = Some(VoiceFinishReason::Completed);
                                    }
                                }
                            }
                        }
                        if let Some(reason) = finished_reason {
                            self.finish_voice_slot(idx, reason);
                        } else {
                            self.voices[idx].cursor_frames = cursor;
                        }
                        continue;
                    }
                }

                let mut prev_f = voice.stream_prev_frame;
                let mut curr_f = voice.stream_curr_frame;
                let mut frac = voice.stream_frac;
                let mut primed = voice.stream_primed;
                let mut starved_now = false;
                let mut bus_buf = self.bus_graph.nodes[target_bus_idx]
                    .as_mut()
                    .map(|n| &mut n.sub_block[..frames * 2]);

                for f in 0..frames {
                    sm_vol += (voice.target_params.volume - sm_vol) * smooth_alpha;
                    sm_pan += (target_pan - sm_pan) * smooth_alpha;

                    if let MixerVoiceState::FadingOut(reason) = cur_state {
                        fade_gain = (fade_gain - fade_step).max(0.0);
                        if fade_gain <= 0.0 {
                            finished_reason = Some(reason);
                            break;
                        }
                    } else if fading_in {
                        fade_gain = (fade_gain + self.voices[idx].fade_step_per_frame).min(1.0);
                        if fade_gain >= 1.0 {
                            fading_in = false;
                        }
                    }

                    if !primed {
                        if let Some(f0) = s_slot.ring.pop_frame() {
                            let f1 = s_slot.ring.pop_frame().unwrap_or(f0);
                            prev_f = f0;
                            curr_f = f1;
                            frac = 0.0;
                            primed = true;
                        } else if s_slot.eof_reached.load(Ordering::Acquire) {
                            finished_reason = Some(VoiceFinishReason::Completed);
                            break;
                        } else {
                            starved_now = true;
                            break;
                        }
                    }

                    while frac >= 1.0 {
                        frac -= 1.0;
                        prev_f = curr_f;
                        if let Some(next_f) = s_slot.ring.pop_frame() {
                            curr_f = next_f;
                        } else if s_slot.eof_reached.load(Ordering::Acquire) {
                            finished_reason = Some(VoiceFinishReason::Completed);
                            break;
                        } else {
                            starved_now = true;
                            break;
                        }
                    }

                    if finished_reason.is_some() || starved_now {
                        break;
                    }

                    if produce_samples
                        && voice_bus_scale > 0.0
                        && let Some(ref mut dst) = bus_buf
                    {
                        let t = frac as f32;
                        let s_l = prev_f[0] + (curr_f[0] - prev_f[0]) * t;
                        let s_r = prev_f[1] + (curr_f[1] - prev_f[1]) * t;
                        let (pan_l, pan_r) = equal_power_pan(sm_pan, 2);
                        let g = sm_vol * fade_gain * voice_bus_scale;
                        dst[f * 2] += s_l * pan_l * g;
                        dst[f * 2 + 1] += s_r * pan_r * g;
                    }

                    frac += step;
                    cursor += step;
                    if total_frames > 0 && voice.looping {
                        if let Some(region) = voice.loop_region
                            && region.end_frame > region.start_frame
                            && cursor >= region.end_frame as f64
                        {
                            let span = (region.end_frame - region.start_frame) as f64;
                            cursor = region.start_frame as f64
                                + ((cursor - region.start_frame as f64) % span);
                        } else if cursor >= total_frames as f64 {
                            cursor %= total_frames as f64;
                        }
                    }
                }

                if starved_now {
                    self.transport
                        .telemetry
                        .stream_underruns
                        .fetch_add(1, Ordering::Relaxed);
                    self.voices[idx].state = MixerVoiceState::Starved;
                }
                let slot = &mut self.voices[idx];
                slot.stream_prev_frame = prev_f;
                slot.stream_curr_frame = curr_f;
                slot.stream_frac = frac;
                slot.stream_primed = primed;
            } else {
                let pcm_view = if produce_samples {
                    self.resources.get(voice.resource)
                } else {
                    None
                };
                let mut bus_buf = self.bus_graph.nodes[target_bus_idx]
                    .as_mut()
                    .map(|n| &mut n.sub_block[..frames * 2]);

                for f in 0..frames {
                    if total_frames == 0 {
                        finished_reason = Some(VoiceFinishReason::Completed);
                        break;
                    }

                    sm_vol += (voice.target_params.volume - sm_vol) * smooth_alpha;
                    sm_pan += (target_pan - sm_pan) * smooth_alpha;

                    if let MixerVoiceState::FadingOut(reason) = voice.state {
                        fade_gain = (fade_gain - fade_step).max(0.0);
                        if fade_gain <= 0.0 {
                            finished_reason = Some(reason);
                            break;
                        }
                    } else if fading_in {
                        fade_gain = (fade_gain + fade_step).min(1.0);
                        if fade_gain >= 1.0 {
                            fading_in = false;
                        }
                    }

                    if produce_samples
                        && voice_bus_scale > 0.0
                        && let Some(ref view) = pcm_view
                        && let Some(ref mut dst) = bus_buf
                    {
                        let (s_l, s_r) = sample_linear(
                            view.samples,
                            view.frame_count,
                            view.channels,
                            cursor,
                            voice.looping,
                        );
                        let (pan_l, pan_r) = equal_power_pan(sm_pan, view.channels);
                        let g = sm_vol * fade_gain * voice_bus_scale;
                        dst[f * 2] += s_l * pan_l * g;
                        dst[f * 2 + 1] += s_r * pan_r * g;
                    }

                    cursor += step;
                    if cursor >= total_frames as f64 {
                        if voice.looping {
                            cursor %= total_frames as f64;
                        } else {
                            finished_reason = Some(VoiceFinishReason::Completed);
                            break;
                        }
                    }
                }
            }

            if let Some(reason) = finished_reason {
                self.finish_voice_slot(idx, reason);
            } else {
                let slot = &mut self.voices[idx];
                slot.cursor_frames = cursor;
                slot.smoothed_volume = sm_vol;
                slot.smoothed_pan = sm_pan;
                slot.fade_gain = fade_gain;
                slot.fading_in = fading_in;
                if slot.state == MixerVoiceState::Playing {
                    slot.physical_residency_frames =
                        slot.physical_residency_frames.saturating_add(frames as u64);
                }
            }
        }

        // Traverse compiled bus graph leaf-to-root: run pre-fader DSP effects (preserving
        // reverb/delay tails independently of voice lifetimes), apply bus gain/mute, record
        // peak meters, and accumulate into parent bus.
        if produce_samples {
            let dsp_ctx = DspContext {
                sample_rate: self.mixer_sample_rate,
                channels: 2,
                frames,
            };
            let topo_len = self.bus_graph.topo_order.len();
            for t_idx in 0..topo_len {
                let bus_idx = self.bus_graph.topo_order[t_idx];
                let bus_params = self.buses.get(bus_idx).copied().unwrap_or_default();
                let bus_gain = if bus_params.muted {
                    0.0
                } else {
                    bus_params.gain
                };

                let (parent_opt, peak) = {
                    let Some(node) = self.bus_graph.nodes[bus_idx].as_mut() else {
                        continue;
                    };
                    let slice = &mut node.sub_block[..frames * 2];
                    for eff in &mut node.effects {
                        let mut buf = AudioBuffer::new_interleaved(slice, 2);
                        eff.process(&mut buf, &dsp_ctx);
                    }
                    let mut p = 0.0_f32;
                    for s in slice.iter_mut() {
                        *s *= bus_gain;
                        p = p.max(s.abs());
                    }
                    node.peak_level = p;
                    (node.parent, p)
                };
                self.transport.telemetry.set_bus_peak(bus_idx, peak);

                if let Some(parent_idx) = parent_opt {
                    // Copy into temporary stack/sub_block? `bus_idx != parent_idx` (DAG invariant),
                    // so `split_at_mut` gives disjoint mutable access with zero allocations!
                    if parent_idx != bus_idx {
                        let (src_opt, dst_opt) = if bus_idx < parent_idx {
                            let (left, right) = self.bus_graph.nodes.split_at_mut(parent_idx);
                            (left[bus_idx].as_ref(), right[0].as_mut())
                        } else {
                            let (left, right) = self.bus_graph.nodes.split_at_mut(bus_idx);
                            (right[0].as_ref(), left[parent_idx].as_mut())
                        };
                        if let (Some(src), Some(dst)) = (src_opt, dst_opt) {
                            for i in 0..frames * 2 {
                                dst.sub_block[i] += src.sub_block[i];
                            }
                        }
                    }
                }
            }

            // Copy Master (bus 0) into `sub_block_buf`, apply master volume & shutdown fade,
            // then run LookaheadLimiter (if enabled) or bounded soft clipper.
            if let Some(master_node) = self.bus_graph.nodes[0].as_ref() {
                self.sub_block_buf[..frames * 2]
                    .copy_from_slice(&master_node.sub_block[..frames * 2]);
            }

            for f in 0..frames {
                self.smoothed_master_volume +=
                    (self.master_volume - self.smoothed_master_volume) * smooth_alpha;

                let shutdown_gain = if self.shutting_down && self.shutdown_fade_total_frames > 0 {
                    let g = self.shutdown_fade_remaining_frames as f32
                        / self.shutdown_fade_total_frames as f32;
                    self.shutdown_fade_remaining_frames =
                        self.shutdown_fade_remaining_frames.saturating_sub(1);
                    g
                } else if self.shutting_down {
                    0.0
                } else {
                    1.0
                };

                let mg = self.smoothed_master_volume * shutdown_gain;
                self.sub_block_buf[f * 2] *= mg;
                self.sub_block_buf[f * 2 + 1] *= mg;
            }

            if let Some(limiter) = self.bus_graph.limiter.as_mut() {
                limiter.process_interleaved(&mut self.sub_block_buf[..frames * 2]);
            } else {
                for s in &mut self.sub_block_buf[..frames * 2] {
                    *s = soft_clip_master(*s);
                }
            }
        } else if self.shutting_down && self.shutdown_fade_remaining_frames > 0 {
            self.shutdown_fade_remaining_frames = self
                .shutdown_fade_remaining_frames
                .saturating_sub(frames as u32);
        }

        if self.shutting_down && self.shutdown_fade_remaining_frames == 0 {
            for idx in 0..self.voices.len() {
                if self.voices[idx].state != MixerVoiceState::Free {
                    self.finish_voice_slot(idx, VoiceFinishReason::Shutdown);
                }
            }
            self.transport
                .telemetry
                .shutdown_ack
                .store(true, Ordering::Release);
        }
    }

    fn begin_voice_fade_out(&mut self, slot_idx: usize, reason: VoiceFinishReason) {
        let slot = &mut self.voices[slot_idx];
        if slot.state == MixerVoiceState::Free {
            return;
        }
        // Paused or virtualized voices are already silent; retire immediately.
        if matches!(
            slot.state,
            MixerVoiceState::Paused | MixerVoiceState::Virtualized
        ) {
            self.finish_voice_slot(slot_idx, reason);
            return;
        }
        let fade_frames = ((DEFAULT_STOP_FADE_MS / 1000.0) * self.mixer_sample_rate as f32).max(1.0);
        slot.fade_step_per_frame = slot.fade_gain / fade_frames;
        slot.fading_in = false;
        slot.state = MixerVoiceState::FadingOut(reason);
    }

    fn finish_voice_slot(&mut self, slot_idx: usize, reason: VoiceFinishReason) {
        let slot = &mut self.voices[slot_idx];
        if slot.state == MixerVoiceState::Free {
            return;
        }
        if slot.stream.is_valid()
            && let Some(s) = self.streams.get(slot.stream)
        {
            s.decode_enabled.store(false, Ordering::Release);
        }
        let record = VoiceCompletionRecord {
            voice_id: VoiceId::new(slot_idx as u32, slot.generation),
            request_id: slot.request_id,
            resource: slot.resource,
            stream: slot.stream,
            group: slot.group,
            reason,
        };
        slot.state = MixerVoiceState::Free;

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

    fn publish_telemetry(&self, mixer_frames: u64, output_frames: u64, output_sample_rate: u32) {
        let t = &self.transport.telemetry;
        t.mixer_sample_rate
            .store(self.mixer_sample_rate, Ordering::Relaxed);
        t.output_sample_rate
            .store(output_sample_rate, Ordering::Relaxed);
        t.mixer_frames.fetch_add(mixer_frames, Ordering::Release);
        t.output_frames.fetch_add(output_frames, Ordering::Release);
        t.active_physical_voices
            .store(self.physical_voice_count() as u32, Ordering::Relaxed);
        t.active_virtual_voices
            .store(self.virtual_voice_count() as u32, Ordering::Relaxed);
    }
}

/// Deterministic ranking comparator: returns `true` if `a` outranks `b`.
#[inline]
fn challenger_outranks(a: &MixerVoiceSlot, a_idx: usize, b: &MixerVoiceSlot, b_idx: usize) -> bool {
    let key_a = (a.is_reserved_tier(), a.priority);
    let key_b = (b.is_reserved_tier(), b.priority);
    if key_a != key_b {
        return key_a > key_b;
    }
    if (a.last_effective_gain - b.last_effective_gain).abs() > 1e-6 {
        return a.last_effective_gain > b.last_effective_gain;
    }
    // Deterministic tie-break by (slot_index, generation)
    (a_idx, a.generation) < (b_idx, b.generation)
}

#[inline]
fn sample_linear(
    samples: &[f32],
    frame_count: u64,
    channels: u16,
    cursor: f64,
    looping: bool,
) -> (f32, f32) {
    let max_idx = (frame_count as usize).saturating_sub(1);
    let idx0 = (cursor as usize).min(max_idx);
    let idx1 = if idx0 < max_idx {
        idx0 + 1
    } else if looping {
        0
    } else {
        max_idx
    };
    let frac = (cursor - cursor.floor()) as f32;

    if channels == 1 {
        let s0 = samples.get(idx0).copied().unwrap_or(0.0);
        let s1 = samples.get(idx1).copied().unwrap_or(0.0);
        let s = s0 + (s1 - s0) * frac;
        (s, s)
    } else {
        let ch = channels as usize;
        let l0 = samples.get(idx0 * ch).copied().unwrap_or(0.0);
        let r0 = samples.get(idx0 * ch + 1).copied().unwrap_or(0.0);
        let l1 = samples.get(idx1 * ch).copied().unwrap_or(0.0);
        let r1 = samples.get(idx1 * ch + 1).copied().unwrap_or(0.0);
        (l0 + (l1 - l0) * frac, r0 + (r1 - r0) * frac)
    }
}

/// Equal-power stereo panning law (`pan in [-1.0, 1.0]`).
/// - For mono sources: `L = cos(pi/4 * (pan + 1))`, `R = sin(pi/4 * (pan + 1))` (constant power: `L^2 + R^2 = 1`).
/// - For stereo sources: at center (`pan == 0`), `(1.0, 1.0)`; panning attenuates the opposite channel smoothly.
#[inline]
#[must_use]
pub fn equal_power_pan(pan: f32, source_channels: u16) -> (f32, f32) {
    let p = pan.clamp(-1.0, 1.0);
    if source_channels <= 1 {
        let angle = FRAC_PI_4 * (p + 1.0);
        (angle.cos(), angle.sin())
    } else if p < 0.0 {
        // Pan left: keep L at 1.0, attenuate R smoothly to 0.0.
        (1.0, ((1.0 + p) * std::f32::consts::FRAC_PI_2).sin())
    } else if p > 0.0 {
        // Pan right: attenuate L smoothly to 0.0, keep R at 1.0.
        (((1.0 - p) * std::f32::consts::FRAC_PI_2).sin(), 1.0)
    } else {
        (1.0, 1.0)
    }
}

#[inline]
const fn next_nonzero_gen(current: u32) -> u32 {
    let next = current.wrapping_add(1);
    if next == 0 { 1 } else { next }
}
