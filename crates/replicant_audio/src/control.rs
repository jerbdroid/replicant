//! Main-thread audio control layer: [`RequestTable`], [`GroupTable`], [`CriticalRetryQueue`],
//! and [`AudioControl`] (single-producer command aggregator & feedback processor).

use std::collections::{HashMap, VecDeque};

use crate::bus_graph::{BusGraphConfig, SharedBusGraphSwap};
use crate::mixer::RealTimeMixer;
use crate::resource::{AudioResourceTable, PcmBuffer, ResourceReader, ResourceSlotMetadata};
use crate::rt_core::RtProtocolCore;
use crate::spatial::{AudioWorldSettings, SpatialSourceState};
use crate::stream::{
    AudioDecoder, DEFAULT_DECODE_QUANTUM_FRAMES, LoopRegion, SharedStreamSlots, StreamHandle,
    StreamScheduler, UnderrunPolicy,
};
use crate::transport::{
    CriticalControlCmd, CriticalFeedback, MainTransportEndpoints, PlayCmd, VoiceCompletionRecord,
    create_transports,
};
use crate::types::{
    AudioBusId, AudioClock, AudioEngineConfig, AudioError, AudioGroupId, AudioGroupScope,
    AudioRequestId, AudioResourceHandle, AudioSceneKey, BusParams, ListenerState, PlayRequest,
    PlayStreamRequest, RejectReason, VoiceFinishReason, VoiceId, VoiceParams,
};

/// Lifecycle events emitted by [`AudioControl::poll_feedback`] for ECS / script consumers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioControlEvent {
    VoiceStarted {
        request_id: AudioRequestId,
        voice_id: VoiceId,
    },
    PlayRejected {
        request_id: AudioRequestId,
        reason: RejectReason,
    },
    VoiceFinished {
        request_id: AudioRequestId,
        voice_id: VoiceId,
        reason: VoiceFinishReason,
    },
    GroupStopped(AudioGroupId),
    GraphRetired {
        graph_generation: u64,
    },
}

/// Main-thread lifecycle state of an audio ownership group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupLifecycleState {
    Active,
    Paused,
    Stopping,
    Stopped,
}

/// Main-thread tracking state of a submitted playback request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RequestLifecycleState {
    Pending {
        resource: AudioResourceHandle,
        stream: StreamHandle,
        group: AudioGroupId,
        pending_stop: bool,
        pending_pause: Option<bool>,
        pending_params: Option<VoiceParams>,
        pending_spatial: Option<SpatialSourceState>,
    },
    Resolved {
        voice_id: VoiceId,
        resource: AudioResourceHandle,
        stream: StreamHandle,
        group: AudioGroupId,
    },
}

struct RequestSlot {
    generation: u32,
    state: Option<RequestLifecycleState>,
}

/// Preallocated generational table mapping synchronous [`AudioRequestId`]s to RT [`VoiceId`]s.
pub struct RequestTable {
    slots: Vec<RequestSlot>,
}

impl RequestTable {
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let mut slots = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            slots.push(RequestSlot {
                generation: 0,
                state: None,
            });
        }
        Self { slots }
    }

    pub fn allocate(
        &mut self,
        resource: AudioResourceHandle,
        stream: StreamHandle,
        group: AudioGroupId,
    ) -> Result<AudioRequestId, AudioError> {
        let idx = self
            .slots
            .iter()
            .position(|s| s.state.is_none())
            .ok_or(AudioError::RequestTableFull)?;
        let next_gen = next_nonzero_gen(self.slots[idx].generation);
        self.slots[idx].generation = next_gen;
        self.slots[idx].state = Some(RequestLifecycleState::Pending {
            resource,
            stream,
            group,
            pending_stop: false,
            pending_pause: None,
            pending_params: None,
            pending_spatial: None,
        });
        Ok(AudioRequestId::new(idx as u32, next_gen))
    }

    #[inline]
    #[must_use]
    pub fn get(&self, id: AudioRequestId) -> Option<&RequestLifecycleState> {
        if !id.is_valid() {
            return None;
        }
        let slot = self.slots.get(id.index as usize)?;
        if slot.generation == id.generation {
            slot.state.as_ref()
        } else {
            None
        }
    }

    #[inline]
    pub fn get_mut(&mut self, id: AudioRequestId) -> Option<&mut RequestLifecycleState> {
        if !id.is_valid() {
            return None;
        }
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation == id.generation {
            slot.state.as_mut()
        } else {
            None
        }
    }

    pub fn release(&mut self, id: AudioRequestId) -> Option<RequestLifecycleState> {
        if !id.is_valid() {
            return None;
        }
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation == id.generation {
            slot.state.take()
        } else {
            None
        }
    }

    #[must_use]
    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.state.is_some()).count()
    }
}

/// Coalescing main-thread retry queue for critical control commands (Protocol 3).
///
/// Guarantees that redundant idempotent control commands (e.g. repeated `StopGroup`,
/// `PauseGroup`/`ResumeGroup`, `StopVoice`, `Shutdown`) coalesce by target and never
/// exhaust the retry buffer.
#[derive(Default)]
struct CriticalRetryQueue {
    shutdown: Option<u32>,
    stop_groups: Vec<AudioGroupId>,
    pause_groups: HashMap<AudioGroupId, bool>,
    cancel_requests: VecDeque<AudioRequestId>,
    stop_voices: Vec<VoiceId>,
    pause_voices: HashMap<VoiceId, bool>,
    pending_graph_swap: Option<u64>,
}

impl CriticalRetryQueue {
    fn is_empty(&self) -> bool {
        self.shutdown.is_none()
            && self.stop_groups.is_empty()
            && self.pause_groups.is_empty()
            && self.cancel_requests.is_empty()
            && self.stop_voices.is_empty()
            && self.pause_voices.is_empty()
            && self.pending_graph_swap.is_none()
    }

    fn enqueue(&mut self, cmd: CriticalControlCmd) {
        match cmd {
            CriticalControlCmd::Shutdown { fade_ms } => {
                self.shutdown = Some(fade_ms);
            }
            CriticalControlCmd::StopGroup(g) => {
                self.pause_groups.remove(&g);
                if !self.stop_groups.contains(&g) {
                    self.stop_groups.push(g);
                }
            }
            CriticalControlCmd::PauseGroup(g) => {
                if !self.stop_groups.contains(&g) {
                    self.pause_groups.insert(g, true);
                }
            }
            CriticalControlCmd::ResumeGroup(g) => {
                if !self.stop_groups.contains(&g) {
                    self.pause_groups.insert(g, false);
                }
            }
            CriticalControlCmd::CancelRequest(req) => {
                if !self.cancel_requests.contains(&req) {
                    self.cancel_requests.push_back(req);
                }
            }
            CriticalControlCmd::StopVoice(v) => {
                self.pause_voices.remove(&v);
                if !self.stop_voices.contains(&v) {
                    self.stop_voices.push(v);
                }
            }
            CriticalControlCmd::PauseVoice(v) => {
                if !self.stop_voices.contains(&v) {
                    self.pause_voices.insert(v, true);
                }
            }
            CriticalControlCmd::ResumeVoice(v) => {
                if !self.stop_voices.contains(&v) {
                    self.pause_voices.insert(v, false);
                }
            }
            CriticalControlCmd::SwapBusGraph { graph_generation } => {
                self.pending_graph_swap = Some(graph_generation);
            }
        }
    }

    /// Pops the highest-priority pending critical command.
    fn pop_next(&mut self) -> Option<CriticalControlCmd> {
        if let Some(fade_ms) = self.shutdown.take() {
            return Some(CriticalControlCmd::Shutdown { fade_ms });
        }
        if let Some(g) = self.stop_groups.pop() {
            return Some(CriticalControlCmd::StopGroup(g));
        }
        if let Some(req) = self.cancel_requests.pop_front() {
            return Some(CriticalControlCmd::CancelRequest(req));
        }
        if let Some(v) = self.stop_voices.pop() {
            return Some(CriticalControlCmd::StopVoice(v));
        }
        if let Some((&g, &paused)) = self.pause_groups.iter().next() {
            self.pause_groups.remove(&g);
            return Some(if paused {
                CriticalControlCmd::PauseGroup(g)
            } else {
                CriticalControlCmd::ResumeGroup(g)
            });
        }
        if let Some((&v, &paused)) = self.pause_voices.iter().next() {
            self.pause_voices.remove(&v);
            return Some(if paused {
                CriticalControlCmd::PauseVoice(v)
            } else {
                CriticalControlCmd::ResumeVoice(v)
            });
        }
        if let Some(graph_generation) = self.pending_graph_swap.take() {
            return Some(CriticalControlCmd::SwapBusGraph { graph_generation });
        }
        None
    }
}

/// Diagnostic counters maintained by the main-thread control layer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AudioControlStats {
    pub dropped_play_commands: u64,
    pub critical_retries_queued: u64,
    pub total_requests_submitted: u64,
    pub total_requests_resolved: u64,
    pub total_requests_rejected: u64,
    pub total_voices_finished: u64,
}

/// Single-producer main-thread audio control layer implementing Protocols 1–3.
pub struct AudioControl {
    config: AudioEngineConfig,
    mixer_sample_rate: u32,
    resources: AudioResourceTable,
    stream_scheduler: StreamScheduler,
    graph_swap: std::sync::Arc<SharedBusGraphSwap>,
    next_graph_generation: u64,
    transport: MainTransportEndpoints,
    requests: RequestTable,
    groups: HashMap<AudioGroupId, GroupLifecycleState>,
    scene_session_floors: HashMap<AudioSceneKey, u64>,
    retry_queue: CriticalRetryQueue,
    shutting_down: bool,
    stats: AudioControlStats,
}

impl AudioControl {
    /// Constructs a paired `(AudioControl, RtProtocolCore)` sharing preallocated lock-free
    /// transports and resource/voice tables.
    #[must_use]
    pub fn new_pair(config: AudioEngineConfig) -> (Self, RtProtocolCore) {
        let sample_rate = config
            .internal_sample_rate
            .or(config.preferred_sample_rate)
            .unwrap_or(48_000);

        let (resources, resource_reader): (AudioResourceTable, ResourceReader) =
            AudioResourceTable::new(config.max_resource_slots, config.pcm_memory_budget_bytes);

        let (main_tx, rt_rx) = create_transports(
            config.critical_command_capacity,
            config.play_command_capacity,
            config.critical_feedback_capacity,
            config.max_buses,
            config.max_logical_voices,
            sample_rate,
            sample_rate,
        );

        let shared_streams =
            SharedStreamSlots::new(config.max_streams.max(1), config.stream_buffer_config);
        let stream_scheduler =
            StreamScheduler::new(shared_streams, DEFAULT_DECODE_QUANTUM_FRAMES);
        let graph_swap = SharedBusGraphSwap::new();

        let rt = RtProtocolCore::new(&config, resource_reader, rt_rx);
        let control = Self {
            requests: RequestTable::new(config.max_pending_requests),
            groups: HashMap::with_capacity(config.max_groups),
            scene_session_floors: HashMap::new(),
            retry_queue: CriticalRetryQueue::default(),
            shutting_down: false,
            stats: AudioControlStats::default(),
            config,
            mixer_sample_rate: sample_rate,
            resources,
            stream_scheduler,
            graph_swap,
            next_graph_generation: 2,
            transport: main_tx,
        };
        (control, rt)
    }

    /// Constructs a paired `(AudioControl, RealTimeMixer)` for Phase 1B+ audio rendering.
    #[must_use]
    pub fn new_mixer_pair(
        config: AudioEngineConfig,
        mixer_sample_rate: u32,
        output_sample_rate: u32,
    ) -> (Self, RealTimeMixer) {
        let (resources, resource_reader): (AudioResourceTable, ResourceReader) =
            AudioResourceTable::new(config.max_resource_slots, config.pcm_memory_budget_bytes);

        let shared_streams =
            SharedStreamSlots::new(config.max_streams.max(1), config.stream_buffer_config);
        let stream_scheduler = StreamScheduler::new(
            std::sync::Arc::clone(&shared_streams),
            DEFAULT_DECODE_QUANTUM_FRAMES,
        );
        let graph_swap = SharedBusGraphSwap::new();

        let (main_tx, rt_rx) = create_transports(
            config.critical_command_capacity,
            config.play_command_capacity,
            config.critical_feedback_capacity,
            config.max_buses,
            config.max_logical_voices,
            mixer_sample_rate,
            output_sample_rate,
        );

        let mixer = RealTimeMixer::new(
            &config,
            mixer_sample_rate,
            resource_reader,
            shared_streams,
            std::sync::Arc::clone(&graph_swap),
            rt_rx,
        );
        let control = Self {
            requests: RequestTable::new(config.max_pending_requests),
            groups: HashMap::with_capacity(config.max_groups),
            scene_session_floors: HashMap::new(),
            retry_queue: CriticalRetryQueue::default(),
            shutting_down: false,
            stats: AudioControlStats::default(),
            config,
            mixer_sample_rate,
            resources,
            stream_scheduler,
            graph_swap,
            next_graph_generation: 2,
            transport: main_tx,
        };
        (control, mixer)
    }

    #[inline]
    #[must_use]
    pub fn config(&self) -> &AudioEngineConfig {
        &self.config
    }

    #[inline]
    #[must_use]
    pub fn stats(&self) -> AudioControlStats {
        self.stats
    }

    #[inline]
    #[must_use]
    pub fn clock(&self) -> AudioClock {
        self.transport.telemetry.clock()
    }

    #[inline]
    #[must_use]
    pub fn active_physical_voices(&self) -> u32 {
        self.transport
            .telemetry
            .active_physical_voices
            .load(std::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    #[must_use]
    pub fn active_virtual_voices(&self) -> u32 {
        self.transport
            .telemetry
            .active_virtual_voices
            .load(std::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    #[must_use]
    pub fn stream_underruns(&self) -> u64 {
        self.transport
            .telemetry
            .stream_underruns
            .load(std::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    #[must_use]
    pub fn stream_ring_bytes(&self) -> usize {
        self.stream_scheduler.shared_slots().total_ring_bytes()
    }

    #[inline]
    #[must_use]
    pub fn open_stream_count(&self) -> usize {
        self.stream_scheduler.open_stream_count()
    }

    /// Returns the latest RT peak level (`>= 0.0`) for `bus` (for editor mixer meters).
    #[inline]
    #[must_use]
    pub fn bus_peak(&self, bus: AudioBusId) -> f32 {
        self.transport.telemetry.bus_peak(bus)
    }

    pub fn start_stream_worker(&mut self) {
        self.stream_scheduler.start_worker();
    }

    pub fn stop_stream_worker(&mut self) {
        self.stream_scheduler.stop_worker();
    }

    /// Deterministically runs one round-robin decode quantum across all open streams.
    pub fn pump_streams(&self) -> usize {
        self.stream_scheduler.pump_once()
    }

    #[inline]
    #[must_use]
    pub fn is_shutting_down(&self) -> bool {
        self.shutting_down
    }

    #[inline]
    #[must_use]
    pub fn is_shutdown_acknowledged(&self) -> bool {
        self.transport
            .telemetry
            .shutdown_ack
            .load(std::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    #[must_use]
    pub fn has_pending_critical_retries(&self) -> bool {
        !self.retry_queue.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn resources(&self) -> &AudioResourceTable {
        &self.resources
    }

    #[inline]
    #[must_use]
    pub fn request_state(&self, id: AudioRequestId) -> Option<&RequestLifecycleState> {
        self.requests.get(id)
    }

    #[inline]
    #[must_use]
    pub fn active_request_count(&self) -> usize {
        self.requests.active_count()
    }

    #[inline]
    #[must_use]
    pub fn group_state(&self, group: AudioGroupId) -> Option<GroupLifecycleState> {
        self.groups.get(&group).copied()
    }

    /// Publishes an immutable PCM buffer into the main-thread resource table.
    pub fn publish_resource(&mut self, buffer: PcmBuffer) -> Result<AudioResourceHandle, AudioError> {
        self.resources.publish(buffer)
    }

    /// Marks a resource for deferred retirement (reclaimed automatically once all refs drop).
    pub fn retire_resource(&mut self, handle: AudioResourceHandle) -> bool {
        self.resources.retire(handle)
    }

    /// Returns metadata for a resource handle if its generation matches.
    #[inline]
    #[must_use]
    pub fn resource_metadata(&self, handle: AudioResourceHandle) -> Option<ResourceSlotMetadata> {
        self.resources.metadata(handle)
    }

    /// Registers a new active ownership group.
    pub fn register_group(&mut self, group: AudioGroupId) -> Result<(), AudioError> {
        if self.shutting_down {
            return Err(AudioError::EngineShuttingDown);
        }
        if let AudioGroupScope::Scene {
            scene,
            session_generation,
        } = group.scope
        {
            let floor = self.scene_session_floors.entry(scene).or_insert(0);
            if session_generation < *floor {
                return Err(AudioError::GroupStopped(group));
            }
        }
        if self.groups.contains_key(&group) {
            return Ok(());
        }
        if self.groups.len() >= self.config.max_groups {
            return Err(AudioError::GroupTableFull);
        }
        self.groups.insert(group, GroupLifecycleState::Active);
        Ok(())
    }

    /// Submits a playback request, pinning its resource before enqueue and rolling back
    /// atomically on failure (Protocol 1 & 2).
    pub fn play_clip(&mut self, request: PlayRequest) -> Result<AudioRequestId, AudioError> {
        if self.shutting_down {
            return Err(AudioError::EngineShuttingDown);
        }
        if !request.params.is_valid() {
            return Err(AudioError::InvalidParameters(
                "voice parameters must be finite and within valid ranges",
            ));
        }
        request.spatial.validate()?;
        if (request.bus.0 as usize) >= self.config.max_buses {
            return Err(AudioError::InvalidBus(request.bus));
        }
        match self.groups.get(&request.group).copied() {
            Some(GroupLifecycleState::Active | GroupLifecycleState::Paused) => {}
            Some(GroupLifecycleState::Stopping | GroupLifecycleState::Stopped) => {
                return Err(AudioError::GroupStopped(request.group));
            }
            None => return Err(AudioError::InvalidGroup(request.group)),
        }

        // Allocate synchronous request handle first.
        let request_id =
            self.requests
                .allocate(request.resource, StreamHandle::INVALID, request.group)?;

        // Protocol 1: Pin resource BEFORE making PlayClip visible to RT.
        if let Err(err) = self.resources.pin_for_play(request.resource) {
            self.requests.release(request_id);
            return Err(err);
        }

        // Best-effort enqueue into play ring. Roll back pin on saturation!
        if self
            .transport
            .play_tx
            .try_push(PlayCmd::PlayClip {
                request_id,
                request,
            })
            .is_err()
        {
            self.resources.unpin_pending(request.resource);
            self.requests.release(request_id);
            self.stats.dropped_play_commands += 1;
            return Err(AudioError::CommandQueueFull);
        }

        self.stats.total_requests_submitted += 1;
        Ok(request_id)
    }

    /// Opens a streaming [`AudioDecoder`] in [`StreamScheduler`], prebuffers, and submits a
    /// [`PlayStreamRequest`] to the RT mixer.
    #[allow(clippy::too_many_arguments)]
    pub fn play_stream(
        &mut self,
        decoder: Box<dyn AudioDecoder>,
        group: AudioGroupId,
        bus: AudioBusId,
        params: VoiceParams,
        spatial: SpatialSourceState,
        looping: bool,
        loop_region: Option<LoopRegion>,
        underrun_policy: UnderrunPolicy,
        priority: u8,
    ) -> Result<AudioRequestId, AudioError> {
        if self.shutting_down {
            return Err(AudioError::EngineShuttingDown);
        }
        if !params.is_valid() {
            return Err(AudioError::InvalidParameters(
                "voice parameters must be finite and within valid ranges",
            ));
        }
        spatial.validate()?;
        if (bus.0 as usize) >= self.config.max_buses {
            return Err(AudioError::InvalidBus(bus));
        }
        match self.groups.get(&group).copied() {
            Some(GroupLifecycleState::Active | GroupLifecycleState::Paused) => {}
            Some(GroupLifecycleState::Stopping | GroupLifecycleState::Stopped) => {
                return Err(AudioError::GroupStopped(group));
            }
            None => return Err(AudioError::InvalidGroup(group)),
        }

        let stream =
            self.stream_scheduler
                .open_stream(decoder, looping, loop_region, underrun_policy)?;
        let request_id = match self
            .requests
            .allocate(AudioResourceHandle::INVALID, stream, group)
        {
            Ok(id) => id,
            Err(err) => {
                self.stream_scheduler.close_stream(stream);
                return Err(err);
            }
        };

        let req = PlayStreamRequest {
            stream,
            group,
            bus,
            params,
            spatial,
            looping,
            loop_region,
            priority,
        };
        if self
            .transport
            .play_tx
            .try_push(PlayCmd::PlayStream {
                request_id,
                request: req,
            })
            .is_err()
        {
            self.stream_scheduler.close_stream(stream);
            self.requests.release(request_id);
            self.stats.dropped_play_commands += 1;
            return Err(AudioError::CommandQueueFull);
        }

        self.stats.total_requests_submitted += 1;
        Ok(request_id)
    }

    /// Stops a voice by its synchronous [`AudioRequestId`] (works both before and after RT resolution).
    pub fn stop_request(&mut self, request_id: AudioRequestId) -> Result<(), AudioError> {
        let state = self
            .requests
            .get_mut(request_id)
            .ok_or(AudioError::InvalidRequest(request_id))?;

        match state {
            RequestLifecycleState::Pending { pending_stop, .. } => {
                if !*pending_stop {
                    *pending_stop = true;
                    self.send_critical(CriticalControlCmd::CancelRequest(request_id));
                }
            }
            RequestLifecycleState::Resolved { voice_id, .. } => {
                let vid = *voice_id;
                self.send_critical(CriticalControlCmd::StopVoice(vid));
            }
        }
        Ok(())
    }

    /// Pauses or resumes a voice by its synchronous [`AudioRequestId`].
    pub fn set_request_paused(
        &mut self,
        request_id: AudioRequestId,
        paused: bool,
    ) -> Result<(), AudioError> {
        let state = self
            .requests
            .get_mut(request_id)
            .ok_or(AudioError::InvalidRequest(request_id))?;

        match state {
            RequestLifecycleState::Pending {
                pending_stop,
                pending_pause,
                ..
            } => {
                if !*pending_stop {
                    *pending_pause = Some(paused);
                }
            }
            RequestLifecycleState::Resolved { voice_id, .. } => {
                let cmd = if paused {
                    CriticalControlCmd::PauseVoice(*voice_id)
                } else {
                    CriticalControlCmd::ResumeVoice(*voice_id)
                };
                self.send_critical(cmd);
            }
        }
        Ok(())
    }

    /// Updates coalesced parameters for a voice (stores pending override if not yet resolved).
    pub fn set_request_params(
        &mut self,
        request_id: AudioRequestId,
        params: VoiceParams,
    ) -> Result<(), AudioError> {
        if !params.is_valid() {
            return Err(AudioError::InvalidParameters(
                "voice parameters must be finite and within valid ranges",
            ));
        }
        let state = self
            .requests
            .get_mut(request_id)
            .ok_or(AudioError::InvalidRequest(request_id))?;

        match state {
            RequestLifecycleState::Pending {
                pending_stop,
                pending_params,
                ..
            } => {
                if !*pending_stop {
                    *pending_params = Some(params);
                }
            }
            RequestLifecycleState::Resolved { voice_id, .. } => {
                self.transport
                    .coalesced
                    .write_voice(*voice_id, Some(params), None);
            }
        }
        Ok(())
    }

    /// Updates coalesced spatial state for a voice (stores pending override if not yet resolved).
    pub fn set_request_spatial(
        &mut self,
        request_id: AudioRequestId,
        spatial: SpatialSourceState,
    ) -> Result<(), AudioError> {
        spatial.validate()?;
        let state = self
            .requests
            .get_mut(request_id)
            .ok_or(AudioError::InvalidRequest(request_id))?;

        match state {
            RequestLifecycleState::Pending {
                pending_stop,
                pending_spatial,
                ..
            } => {
                if !*pending_stop {
                    *pending_spatial = Some(spatial);
                }
            }
            RequestLifecycleState::Resolved { voice_id, .. } => {
                self.transport
                    .coalesced
                    .write_voice(*voice_id, None, Some(spatial));
            }
        }
        Ok(())
    }

    /// Updates both coalesced voice parameters and spatial state in a single write.
    pub fn set_request_params_and_spatial(
        &mut self,
        request_id: AudioRequestId,
        params: VoiceParams,
        spatial: SpatialSourceState,
    ) -> Result<(), AudioError> {
        if !params.is_valid() {
            return Err(AudioError::InvalidParameters(
                "voice parameters must be finite and within valid ranges",
            ));
        }
        spatial.validate()?;
        let state = self
            .requests
            .get_mut(request_id)
            .ok_or(AudioError::InvalidRequest(request_id))?;

        match state {
            RequestLifecycleState::Pending {
                pending_stop,
                pending_params,
                pending_spatial,
                ..
            } => {
                if !*pending_stop {
                    *pending_params = Some(params);
                    *pending_spatial = Some(spatial);
                }
            }
            RequestLifecycleState::Resolved { voice_id, .. } => {
                self.transport
                    .coalesced
                    .write_voice(*voice_id, Some(params), Some(spatial));
            }
        }
        Ok(())
    }

    /// Idempotent group teardown (Protocol 3 & Section 7).
    pub fn stop_group(&mut self, group: AudioGroupId) {
        if let AudioGroupScope::Scene {
            scene,
            session_generation,
        } = group.scope
        {
            let floor = self.scene_session_floors.entry(scene).or_insert(0);
            let next_floor = session_generation.saturating_add(1);
            if next_floor > *floor {
                *floor = next_floor;
            }
        }
        match self.groups.get_mut(&group) {
            Some(state) => {
                if matches!(*state, GroupLifecycleState::Stopping | GroupLifecycleState::Stopped) {
                    return;
                }
                *state = GroupLifecycleState::Stopping;
            }
            None => {
                // Even if unknown, mark Stopping so no race can register/play it.
                if self.groups.len() < self.config.max_groups {
                    self.groups.insert(group, GroupLifecycleState::Stopping);
                }
            }
        }
        self.send_critical(CriticalControlCmd::StopGroup(group));
    }

    /// Pauses all voices belonging to `group`.
    pub fn pause_group(&mut self, group: AudioGroupId) -> Result<(), AudioError> {
        let state = self
            .groups
            .get_mut(&group)
            .ok_or(AudioError::InvalidGroup(group))?;
        match *state {
            GroupLifecycleState::Active => {
                *state = GroupLifecycleState::Paused;
                self.send_critical(CriticalControlCmd::PauseGroup(group));
                Ok(())
            }
            GroupLifecycleState::Paused => Ok(()),
            GroupLifecycleState::Stopping | GroupLifecycleState::Stopped => {
                Err(AudioError::GroupStopped(group))
            }
        }
    }

    /// Resumes a paused group.
    pub fn resume_group(&mut self, group: AudioGroupId) -> Result<(), AudioError> {
        let state = self
            .groups
            .get_mut(&group)
            .ok_or(AudioError::InvalidGroup(group))?;
        match *state {
            GroupLifecycleState::Paused => {
                *state = GroupLifecycleState::Active;
                self.send_critical(CriticalControlCmd::ResumeGroup(group));
                Ok(())
            }
            GroupLifecycleState::Active => Ok(()),
            GroupLifecycleState::Stopping | GroupLifecycleState::Stopped => {
                Err(AudioError::GroupStopped(group))
            }
        }
    }

    /// Writes coalesced master volume.
    pub fn set_master_volume(&mut self, volume: f32) -> Result<(), AudioError> {
        if !volume.is_finite() || volume < 0.0 {
            return Err(AudioError::InvalidParameters(
                "master volume must be finite and non-negative",
            ));
        }
        self.transport.coalesced.master_volume.write(volume);
        Ok(())
    }

    /// Writes coalesced listener state.
    pub fn set_listener(&mut self, listener: ListenerState) {
        self.transport.coalesced.listener.write(listener);
    }

    /// Writes validated coalesced acoustic world settings.
    pub fn set_world_settings(&mut self, settings: AudioWorldSettings) -> Result<(), AudioError> {
        settings.validate()?;
        self.transport.coalesced.world_settings.write(settings);
        Ok(())
    }

    /// Writes coalesced bus parameters.
    pub fn set_bus_params(&mut self, bus: AudioBusId, params: BusParams) -> Result<(), AudioError> {
        if !params.gain.is_finite() || params.gain < 0.0 {
            return Err(AudioError::InvalidParameters(
                "bus gain must be finite and non-negative",
            ));
        }
        if !self.transport.coalesced.write_bus(bus, params) {
            return Err(AudioError::InvalidBus(bus));
        }
        Ok(())
    }

    /// Enqueues an immutable bus graph swap on the critical control ring (Phase 1A protocol hook).
    pub fn swap_bus_graph(&mut self, graph_generation: u64) {
        self.send_critical(CriticalControlCmd::SwapBusGraph { graph_generation });
    }

    /// Validates, compiles, and stages a new [`BusGraphConfig`] for O(1) atomic swap on the
    /// RT mixer (Phase 5). Returns the new graph generation ID.
    pub fn apply_bus_graph_config(&mut self, graph: &BusGraphConfig) -> Result<u64, AudioError> {
        let gen_id = self.next_graph_generation;
        self.next_graph_generation = self.next_graph_generation.wrapping_add(1).max(1);
        let compiled = graph.compile(
            gen_id,
            self.mixer_sample_rate,
            self.config.max_buses,
            self.config.max_dsp_nodes_per_bus,
        )?;
        // Drop any unconsumed previously staged graph safely on main thread.
        drop(self.graph_swap.main_stage_graph(Box::new(compiled)));
        self.send_critical(CriticalControlCmd::SwapBusGraph {
            graph_generation: gen_id,
        });
        Ok(gen_id)
    }

    /// Initiates engine shutdown (idempotent; supersedes pending group transitions).
    pub fn begin_shutdown(&mut self, fade_ms: u32) {
        if self.shutting_down {
            return;
        }
        self.shutting_down = true;
        self.send_critical(CriticalControlCmd::Shutdown { fade_ms });
    }

    /// Attempts to flush coalesced critical control retries into the critical ring.
    pub fn flush_critical_retries(&mut self) {
        while let Some(cmd) = self.retry_queue.pop_next() {
            if let Err(failed) = self.transport.critical_tx.try_push(cmd) {
                self.retry_queue.enqueue(failed);
                break;
            }
        }
    }

    /// Drains all critical feedback and fallback completion bitset entries, acknowledges
    /// finished voice slots, updates resource pins/reclamation, and appends lifecycle events.
    pub fn poll_feedback(&mut self, out_events: &mut Vec<AudioControlEvent>) {
        self.flush_critical_retries();

        while let Some(fb) = self.transport.feedback_rx.try_pop() {
            match fb {
                CriticalFeedback::RequestResolved {
                    request_id,
                    voice_id,
                    resource,
                } => {
                    self.stats.total_requests_resolved += 1;
                    self.resources.promote_pin_to_active(resource);

                    let mut deferred_stop = false;
                    let mut deferred_pause = None;
                    let mut deferred_params = None;
                    let mut deferred_spatial = None;

                    if let Some(entry) = self.requests.get_mut(request_id)
                        && let RequestLifecycleState::Pending {
                            stream,
                            group,
                            pending_stop,
                            pending_pause,
                            pending_params,
                            pending_spatial,
                            ..
                        } = *entry
                    {
                        deferred_stop = pending_stop;
                        deferred_pause = pending_pause;
                        deferred_params = pending_params;
                        deferred_spatial = pending_spatial;
                        *entry = RequestLifecycleState::Resolved {
                            voice_id,
                            resource,
                            stream,
                            group,
                        };
                    }

                    out_events.push(AudioControlEvent::VoiceStarted {
                        request_id,
                        voice_id,
                    });

                    if deferred_stop {
                        self.send_critical(CriticalControlCmd::StopVoice(voice_id));
                    } else {
                        if deferred_params.is_some() || deferred_spatial.is_some() {
                            self.transport.coalesced.write_voice(
                                voice_id,
                                deferred_params,
                                deferred_spatial,
                            );
                        }
                        if let Some(paused) = deferred_pause {
                            let cmd = if paused {
                                CriticalControlCmd::PauseVoice(voice_id)
                            } else {
                                CriticalControlCmd::ResumeVoice(voice_id)
                            };
                            self.send_critical(cmd);
                        }
                    }
                }
                CriticalFeedback::PlayRejected {
                    request_id,
                    resource,
                    reason,
                } => {
                    self.stats.total_requests_rejected += 1;
                    if resource.is_valid() {
                        self.resources.unpin_pending(resource);
                    }
                    if let Some(RequestLifecycleState::Pending { stream, .. }) =
                        self.requests.release(request_id)
                        && stream.is_valid()
                    {
                        self.stream_scheduler.close_stream(stream);
                    }
                    out_events.push(AudioControlEvent::PlayRejected { request_id, reason });
                }
                CriticalFeedback::VoiceFinishedSlot(slot_idx) => {
                    if let Some(rec) = self.transport.voice_slots.main_try_ack(slot_idx as usize) {
                        self.handle_voice_retired(rec, out_events);
                    }
                }
                CriticalFeedback::GroupStopped(group) => {
                    if let Some(state) = self.groups.get_mut(&group) {
                        *state = GroupLifecycleState::Stopped;
                    }
                    self.groups.remove(&group);
                    out_events.push(AudioControlEvent::GroupStopped(group));
                }
                CriticalFeedback::GraphRetired { graph_generation } => {
                    // Drop the retired CompiledBusGraph safely on the main thread (zero RT drop!).
                    drop(self.graph_swap.main_take_retired());
                    out_events.push(AudioControlEvent::GraphRetired { graph_generation });
                }
            }
        }

        // Drain fallback atomic completion bitset (guarantees zero lost retirements even if
        // critical feedback ring saturated).
        let mut fallback_records = Vec::new();
        self.transport
            .voice_slots
            .main_drain_fallback_bitset(|rec| fallback_records.push(rec));
        for rec in fallback_records {
            self.handle_voice_retired(rec, out_events);
        }

        // Flush any retries that were queued while processing resolutions (e.g. deferred stops).
        self.flush_critical_retries();
    }

    fn handle_voice_retired(
        &mut self,
        rec: VoiceCompletionRecord,
        out_events: &mut Vec<AudioControlEvent>,
    ) {
        self.stats.total_voices_finished += 1;
        if rec.resource.is_valid() {
            self.resources.release_active(rec.resource);
        }
        if rec.stream.is_valid() {
            self.stream_scheduler.close_stream(rec.stream);
        }
        self.requests.release(rec.request_id);
        out_events.push(AudioControlEvent::VoiceFinished {
            request_id: rec.request_id,
            voice_id: rec.voice_id,
            reason: rec.reason,
        });
    }

    fn send_critical(&mut self, cmd: CriticalControlCmd) {
        // If retry queue already has entries, preserve coalescing order by routing through it.
        if !self.retry_queue.is_empty() {
            self.retry_queue.enqueue(cmd);
            self.stats.critical_retries_queued += 1;
            self.flush_critical_retries();
            return;
        }
        if let Err(failed) = self.transport.critical_tx.try_push(cmd) {
            self.retry_queue.enqueue(failed);
            self.stats.critical_retries_queued += 1;
        }
    }
}

#[inline]
const fn next_nonzero_gen(current: u32) -> u32 {
    let next = current.wrapping_add(1);
    if next == 0 { 1 } else { next }
}
