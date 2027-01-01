//! ECS [`AudioSystem`] resource bridging `replicant_audio` with Cerberus ECS, `AssetServer`,
//! Play-In-Editor `ActivePlaySession` / `SceneSimulating` isolation, and Wasm/Native scripts.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use cerberus::ecs::{Entity, World};
use replicant_assets::{AssetId, AssetServer, Handle};
use replicant_audio::{
    AudioBackend, AudioBusId, AudioClock, AudioControl, AudioControlEvent, AudioControlStats,
    AudioEngine, AudioEngineConfig, AudioError, AudioGroupId, AudioGroupKind, AudioRequestId,
    AudioResourceHandle, AudioSceneKey, AudioWorldSettings, BusGraphConfig, BusParams,
    ListenerState, LoopRegion, NegotiatedDeviceInfo, NullAudioEngine, OfflineAudioEngine,
    PlayRequest, RejectReason, Spatial3dSettings, SpatialMode, SpatialSourceState, UnderrunPolicy,
    VoiceFinishReason, VoiceId, VoiceParams,
};
use replicant_script_sdk::{
    AUDIO_EVENT_CHANNEL, ScriptAudioBus, ScriptAudioCommand, ScriptAudioEvent,
    ScriptUnloadedAssetPolicy, ScriptVoiceId, to_script_value,
};
use replicant_scripting::ScriptHost;

use crate::audio::asset::{AudioClipAsset, AudioStreamAsset};
use crate::audio::components::{AudioListener, AudioSource, AudioTimeDomain};
use crate::audio::cue::{CueSelectionMode, SoundCueAsset};
use crate::scene::{
    ActivePlaySession, GlobalTransform, LayerMask, Parent, SceneEvent, SceneId, SceneManager,
    SceneMember, SceneState,
};

/// Maximum audio commands accepted from scripts per tick (defense against runaway loops).
const MAX_SCRIPT_AUDIO_COMMANDS_PER_TICK: usize = 128;

/// Backend selection mode for [`crate::plugins::AudioPlugin`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AudioBackendMode {
    /// Attempt `CpalBackend`; fall back gracefully to `NullBackend` if no OS audio device exists.
    #[default]
    Auto,
    /// Require `CpalBackend` (returns startup error if no OS audio device exists).
    Cpal,
    /// Deterministic headless `NullBackend` (no OS audio device; advances logical voices & clock).
    Null { sample_rate: u32 },
    /// Deterministic `OfflineBackend` rendering PCM into caller-provided buffers.
    Offline { sample_rate: u32 },
}

/// Engine-level audio lifecycle event published on Cerberus `Events<AudioEvent>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioEvent {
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
}

enum EngineBackend {
    Live(Box<AudioEngine>),
    Null(Box<NullAudioEngine>),
    Offline(Box<OfflineAudioEngine>),
}

impl EngineBackend {
    fn control(&self) -> &AudioControl {
        match self {
            Self::Live(e) => e.control(),
            Self::Null(e) => &e.control,
            Self::Offline(e) => &e.control,
        }
    }

    fn control_mut(&mut self) -> &mut AudioControl {
        match self {
            Self::Live(e) => e.control_mut(),
            Self::Null(e) => &mut e.control,
            Self::Offline(e) => &mut e.control,
        }
    }

    fn device_info(&self) -> &NegotiatedDeviceInfo {
        match self {
            Self::Live(e) => e.device_info(),
            Self::Null(e) => e.backend.device_info(),
            Self::Offline(e) => e.backend.device_info(),
        }
    }

    fn poll_feedback(&mut self, out_events: &mut Vec<AudioControlEvent>) -> Result<bool, AudioError> {
        match self {
            Self::Live(e) => e.update(out_events),
            Self::Null(e) => {
                e.poll_feedback(out_events);
                Ok(false)
            }
            Self::Offline(e) => {
                e.poll_feedback(out_events);
                Ok(false)
            }
        }
    }

    fn step_null_if_headless(&mut self, dt_secs: f64) {
        match self {
            Self::Null(e) => {
                e.pump_streams();
                let sr = e.backend.device_info().sample_rate as f64;
                let frames = (dt_secs.max(0.0) * sr).round() as usize;
                e.step_frames(frames.max(1));
            }
            Self::Offline(e) => {
                e.pump_streams();
            }
            Self::Live(_) => {}
        }
    }

    fn shutdown(&mut self) {
        match self {
            Self::Live(e) => e.shutdown(),
            Self::Null(e) => {
                e.control.begin_shutdown(0);
                e.step_frames(64);
                let mut scratch = Vec::new();
                e.poll_feedback(&mut scratch);
            }
            Self::Offline(e) => {
                e.control.begin_shutdown(0);
                let mut buf = [0.0_f32; 128];
                e.render_frames(&mut buf);
                let mut scratch = Vec::new();
                e.poll_feedback(&mut scratch);
            }
        }
    }
}

/// Maximum single-frame displacement (in meters) before velocity is treated as a teleport
/// and reset to zero to prevent Doppler pitch spikes.
const DOPPLER_TELEPORT_THRESHOLD_METERS: f32 = 50.0;

#[derive(Debug, Clone, Copy)]
struct VelocityTracker {
    prev_pos: [f32; 3],
    prev_parent: Option<Entity>,
    initialized: bool,
}

impl VelocityTracker {
    fn new(pos: [f32; 3], parent: Option<Entity>) -> Self {
        Self {
            prev_pos: pos,
            prev_parent: parent,
            initialized: true,
        }
    }

    fn update(
        &mut self,
        pos: [f32; 3],
        parent: Option<Entity>,
        dt_secs: f32,
        units_per_meter: f32,
    ) -> [f32; 3] {
        if !self.initialized || self.prev_parent != parent || dt_secs <= 1e-5 || !dt_secs.is_finite()
        {
            self.prev_pos = pos;
            self.prev_parent = parent;
            self.initialized = true;
            return [0.0, 0.0, 0.0];
        }
        let dx = pos[0] - self.prev_pos[0];
        let dy = pos[1] - self.prev_pos[1];
        let dz = pos[2] - self.prev_pos[2];
        self.prev_pos = pos;
        let dist_m = (dx * dx + dy * dy + dz * dz).sqrt() / units_per_meter.max(1e-5);
        if !dist_m.is_finite() || dist_m > DOPPLER_TELEPORT_THRESHOLD_METERS {
            return [0.0, 0.0, 0.0];
        }
        [dx / dt_secs, dy / dt_secs, dz / dt_secs]
    }
}

enum EntityAssetHandle {
    Clip(Handle<AudioClipAsset>),
    Stream(Handle<AudioStreamAsset>),
    Cue(Handle<SoundCueAsset>),
}

struct EntitySourceRuntime {
    path: String,
    streaming: bool,
    asset: EntityAssetHandle,
    request_id: Option<AudioRequestId>,
    started_on_spawn: bool,
    last_params: VoiceParams,
    last_spatial: SpatialSourceState,
    velocity: VelocityTracker,
    manual_play_requested: bool,
}

struct PendingScriptPlay {
    voice: ScriptVoiceId,
    handle: Handle<AudioClipAsset>,
    group: AudioGroupId,
    bus: AudioBusId,
    params: VoiceParams,
    spatial: SpatialSourceState,
    looping: bool,
    remaining_wait_secs: f32,
}

enum PendingEditorPreviewKind {
    Clip(Handle<AudioClipAsset>),
    Cue(Handle<SoundCueAsset>),
}

struct PendingEditorPreview {
    kind: PendingEditorPreviewKind,
    params: VoiceParams,
    remaining_wait_secs: f32,
}

#[derive(Default)]
struct CueRuntimeState {
    last_index: Option<usize>,
    next_rr_index: usize,
    last_trigger_time_secs: f64,
    active_requests: Vec<AudioRequestId>,
}

/// ECS Resource owning Replicant's live audio engine, asset resource mappings, scene/session
/// ownership groups, entity emitter runtime state, and script voice handle mappings.
pub struct AudioSystem {
    backend: Mutex<EngineBackend>,
    /// Maps `AssetId<AudioClipAsset>` -> `(published_asset_generation, AudioResourceHandle)`.
    asset_resources: HashMap<AssetId<AudioClipAsset>, (u64, AudioResourceHandle)>,
    /// Per-cue runtime variation state, cooldown timestamps, and active polyphony tracking.
    cue_states: HashMap<AssetId<SoundCueAsset>, CueRuntimeState>,
    /// Monotonic elapsed audio control time in seconds (for cue cooldowns).
    elapsed_secs: f64,
    /// Deterministic xorshift64 PRNG for cue variation & pitch/volume randomization.
    cue_rng_state: u64,
    /// Application-wide `SystemUi` group (never paused by scene pause).
    ui_group: AudioGroupId,
    /// Application-wide `EditorPreview` group (isolated from gameplay mute/stop).
    editor_preview_group: AudioGroupId,
    /// Active gameplay `AudioGroupId` per `SceneId`.
    scene_groups: HashMap<SceneId, AudioGroupId>,
    /// Monotonic session generation counter for `AudioGroupScope::Scene`.
    next_session_generation: u64,
    /// Tracks `ActivePlaySession::session_tag()` to detect Play-In-Editor transitions.
    last_play_session_tag: Option<u64>,
    /// Per-entity runtime tracking for `AudioSource` components.
    entity_sources: HashMap<Entity, EntitySourceRuntime>,
    /// Script-side `ScriptVoiceId` <-> host `AudioRequestId` bidirectional mapping.
    script_to_request: HashMap<ScriptVoiceId, AudioRequestId>,
    request_to_script: HashMap<AudioRequestId, ScriptVoiceId>,
    /// Pending script plays waiting on async `AudioClipAsset` load (`QueueUntilLoaded`).
    pending_script_plays: Vec<PendingScriptPlay>,
    /// Script voice overrides received while still in `pending_script_plays`.
    pending_script_stops: HashSet<ScriptVoiceId>,
    /// Per-tick script command rate-limit counter.
    script_commands_this_tick: usize,
    /// Cached bus parameters (for CVar / script queries & dirty checks).
    bus_params: HashMap<AudioBusId, BusParams>,
    /// Active preview voice handle inside `EditorPreview` group (isolated from gameplay).
    active_preview_request: Option<AudioRequestId>,
    /// Deferred editor preview waiting on async `AssetServer` decode/load completion.
    pending_editor_preview: Option<PendingEditorPreview>,
    /// Cached gameplay mute toggle (mutes gameplay buses while keeping `EditorPreview` audible).
    gameplay_muted: bool,
    /// Cached master volume and mute state (synced with CVars).
    master_volume: f32,
    muted: bool,
    /// Active listener velocity/reparent tracker & dirty cache.
    active_listener_entity: Option<Entity>,
    listener_velocity: VelocityTracker,
    last_listener_state: ListenerState,
    last_world_settings: AudioWorldSettings,
    warned_multiple_listeners: bool,
    /// Whether `audio.debug_draw` gizmos are currently enabled.
    pub debug_draw_enabled: bool,
}

impl AudioSystem {
    /// Creates an [`AudioSystem`] using the requested [`AudioBackendMode`] and [`AudioEngineConfig`].
    pub fn new(mode: AudioBackendMode, config: AudioEngineConfig) -> Result<Self, AudioError> {
        let backend = match mode {
            AudioBackendMode::Auto => match AudioEngine::new_cpal(config.clone()) {
                Ok(engine) => EngineBackend::Live(Box::new(engine)),
                Err(err) => {
                    log::warn!(
                        "[audio] CPAL output unavailable ({err}); falling back to NullBackend"
                    );
                    let sr = config.preferred_sample_rate.unwrap_or(48_000);
                    EngineBackend::Null(Box::new(NullAudioEngine::new(config, sr)))
                }
            },
            AudioBackendMode::Cpal => EngineBackend::Live(Box::new(AudioEngine::new_cpal(config)?)),
            AudioBackendMode::Null { sample_rate } => {
                EngineBackend::Null(Box::new(NullAudioEngine::new(config, sample_rate)))
            }
            AudioBackendMode::Offline { sample_rate } => {
                EngineBackend::Offline(Box::new(OfflineAudioEngine::new(config, sample_rate)))
            }
        };

        let ui_group = AudioGroupId::application(AudioGroupKind::SystemUi, 1);
        let editor_preview_group = AudioGroupId::application(AudioGroupKind::EditorPreview, 1);

        let mut sys = Self {
            backend: Mutex::new(backend),
            asset_resources: HashMap::new(),
            cue_states: HashMap::new(),
            elapsed_secs: 0.0,
            cue_rng_state: 0x9E37_79B9_7F4A_7C15,
            ui_group,
            editor_preview_group,
            scene_groups: HashMap::new(),
            next_session_generation: 1,
            last_play_session_tag: None,
            entity_sources: HashMap::new(),
            script_to_request: HashMap::new(),
            request_to_script: HashMap::new(),
            pending_script_plays: Vec::new(),
            pending_script_stops: HashSet::new(),
            script_commands_this_tick: 0,
            bus_params: HashMap::new(),
            active_preview_request: None,
            pending_editor_preview: None,
            gameplay_muted: false,
            master_volume: 1.0,
            muted: false,
            active_listener_entity: None,
            listener_velocity: VelocityTracker {
                prev_pos: [0.0, 0.0, 0.0],
                prev_parent: None,
                initialized: false,
            },
            last_listener_state: ListenerState::default(),
            last_world_settings: AudioWorldSettings::default(),
            warned_multiple_listeners: false,
            debug_draw_enabled: false,
        };

        sys.backend.get_mut().unwrap().control_mut().register_group(ui_group)?;
        sys.backend
            .get_mut()
            .unwrap()
            .control_mut()
            .register_group(editor_preview_group)?;
        // Register persistent scene group by default.
        let _ = sys.ensure_scene_group(SceneId::PERSISTENT);
        Ok(sys)
    }

    #[inline]
    #[must_use]
    pub fn device_info(&self) -> NegotiatedDeviceInfo {
        self.backend.lock().unwrap().device_info().clone()
    }

    #[inline]
    #[must_use]
    pub fn clock(&self) -> AudioClock {
        self.backend.lock().unwrap().control().clock()
    }

    #[inline]
    #[must_use]
    pub fn stats(&self) -> AudioControlStats {
        self.backend.lock().unwrap().control().stats()
    }

    #[inline]
    #[must_use]
    pub fn active_physical_voices(&self) -> u32 {
        self.backend
            .lock()
            .unwrap()
            .control()
            .active_physical_voices()
    }

    #[inline]
    #[must_use]
    pub fn active_virtual_voices(&self) -> u32 {
        self.backend
            .lock()
            .unwrap()
            .control()
            .active_virtual_voices()
    }

    #[inline]
    #[must_use]
    pub fn stream_underruns(&self) -> u64 {
        self.backend.lock().unwrap().control().stream_underruns()
    }

    #[inline]
    #[must_use]
    pub fn open_stream_count(&self) -> usize {
        self.backend.lock().unwrap().control().open_stream_count()
    }

    /// Deterministically pumps the streaming scheduler once (useful for `Offline` tests).
    pub fn pump_streams(&mut self) -> usize {
        self.backend.get_mut().unwrap().control().pump_streams()
    }

    /// Returns the latest RT peak level (`>= 0.0`) for `bus` (for editor mixer meters).
    #[inline]
    #[must_use]
    pub fn bus_peak(&self, bus: AudioBusId) -> f32 {
        self.backend.lock().unwrap().control().bus_peak(bus)
    }

    /// Compiles and atomically swaps a new [`BusGraphConfig`] on the RT mixer.
    pub fn apply_bus_graph_config(&mut self, graph: &BusGraphConfig) -> Result<u64, AudioError> {
        self.backend
            .get_mut()
            .unwrap()
            .control_mut()
            .apply_bus_graph_config(graph)
    }

    /// Triggers a loaded [`SoundCueAsset`], enforcing variation selection, pitch/volume
    /// randomization, retrigger cooldown, and max polyphony.
    ///
    /// Returns `Ok(None)` if suppressed by cooldown or max polyphony, or `Ok(Some(req_id))`
    /// if a variation voice was started.
    pub fn play_cue_handle(
        &mut self,
        server: &AssetServer,
        handle: &Handle<SoundCueAsset>,
        group: AudioGroupId,
        spatial: SpatialSourceState,
        priority: u8,
    ) -> Result<Option<AudioRequestId>, AudioError> {
        self.play_cue_handle_with_params(
            server,
            handle,
            group,
            VoiceParams::default(),
            spatial,
            priority,
        )
    }

    /// Triggers a loaded [`SoundCueAsset`] while applying caller [`VoiceParams`] (volume and
    /// pitch scale the cue's randomized roll; `pan` applies when non-spatial).
    pub fn play_cue_handle_with_params(
        &mut self,
        server: &AssetServer,
        handle: &Handle<SoundCueAsset>,
        group: AudioGroupId,
        params: VoiceParams,
        spatial: SpatialSourceState,
        priority: u8,
    ) -> Result<Option<AudioRequestId>, AudioError> {
        let cue = server
            .get(handle.id())
            .ok_or(AudioError::InvalidResource(AudioResourceHandle::INVALID))?;
        if cue.clips.is_empty() {
            return Ok(None);
        }

        let now = self.elapsed_secs;
        let state = self.cue_states.entry(handle.id()).or_default();

        // Enforce retrigger cooldown.
        if cue.cooldown_secs > 0.0
            && state.last_trigger_time_secs > 0.0
            && (now - state.last_trigger_time_secs) < cue.cooldown_secs as f64
        {
            return Ok(None);
        }

        // Enforce max polyphony.
        if cue.max_polyphony > 0 && state.active_requests.len() >= cue.max_polyphony as usize {
            return Ok(None);
        }

        let n = cue.clips.len();
        let chosen_idx = match cue.selection {
            CueSelectionMode::Sequential | CueSelectionMode::RoundRobin => {
                let idx = state.next_rr_index % n;
                state.next_rr_index = (idx + 1) % n;
                idx
            }
            CueSelectionMode::Random => (next_u64(&mut self.cue_rng_state) as usize) % n,
            CueSelectionMode::RandomNoRepeat => {
                if n <= 1 {
                    0
                } else {
                    let mut idx = (next_u64(&mut self.cue_rng_state) as usize) % n;
                    if Some(idx) == state.last_index {
                        idx = (idx + 1) % n;
                    }
                    idx
                }
            }
        };

        let base_vol = if params.volume.is_finite() {
            params.volume.max(0.0)
        } else {
            1.0
        };
        let base_pitch = if params.pitch.is_finite() && params.pitch > 0.0 {
            params.pitch
        } else {
            1.0
        };
        let pan = if params.pan.is_finite() {
            params.pan.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let vol = lerp_rng(cue.volume_range.0, cue.volume_range.1, &mut self.cue_rng_state) * base_vol;
        let pitch = (lerp_rng(cue.pitch_range.0, cue.pitch_range.1, &mut self.cue_rng_state)
            * base_pitch)
            .clamp(0.05, 8.0);
        let clip_handle = cue.clips[chosen_idx].clone();
        let bus = cue.bus;

        let req_id = self.play_clip_handle_spatial(
            server,
            &clip_handle,
            group,
            bus,
            VoiceParams {
                volume: vol,
                pitch,
                pan,
            },
            spatial,
            false,
            priority,
        )?;

        let state = self.cue_states.entry(handle.id()).or_default();
        state.last_index = Some(chosen_idx);
        state.last_trigger_time_secs = now;
        state.active_requests.push(req_id);
        Ok(Some(req_id))
    }

    #[inline]
    #[must_use]
    pub fn ui_group(&self) -> AudioGroupId {
        self.ui_group
    }

    #[inline]
    #[must_use]
    pub fn editor_preview_group(&self) -> AudioGroupId {
        self.editor_preview_group
    }

    #[inline]
    #[must_use]
    pub fn master_volume(&self) -> f32 {
        self.master_volume
    }

    #[inline]
    #[must_use]
    pub fn is_muted(&self) -> bool {
        self.muted
    }

    /// Renders stereo `f32` frames directly when running in [`AudioBackendMode::Offline`].
    pub fn render_offline_frames(&mut self, out_interleaved_stereo: &mut [f32]) -> bool {
        if let EngineBackend::Offline(eng) = self.backend.get_mut().unwrap() {
            eng.render_frames(out_interleaved_stereo);
            true
        } else {
            false
        }
    }

    /// Sets master volume (`>= 0.0`, clamped finite) respecting current mute state.
    pub fn set_master_volume(&mut self, volume: f32) -> Result<(), AudioError> {
        if !volume.is_finite() || volume < 0.0 {
            return Err(AudioError::InvalidParameters(
                "master volume must be finite and non-negative",
            ));
        }
        self.master_volume = volume;
        let effective = if self.muted { 0.0 } else { self.master_volume };
        self.backend
            .get_mut()
            .unwrap()
            .control_mut()
            .set_master_volume(effective)
    }

    /// Mutes or unmutes master output.
    pub fn set_muted(&mut self, muted: bool) -> Result<(), AudioError> {
        self.muted = muted;
        let effective = if self.muted { 0.0 } else { self.master_volume };
        self.backend
            .get_mut()
            .unwrap()
            .control_mut()
            .set_master_volume(effective)
    }

    /// Sets gain on a mixer bus.
    pub fn set_bus_volume(&mut self, bus: AudioBusId, gain: f32) -> Result<(), AudioError> {
        if !gain.is_finite() || gain < 0.0 {
            return Err(AudioError::InvalidParameters(
                "bus gain must be finite and non-negative",
            ));
        }
        let entry = self.bus_params.entry(bus).or_default();
        entry.gain = gain;
        let params = *entry;
        self.backend
            .get_mut()
            .unwrap()
            .control_mut()
            .set_bus_params(bus, params)
    }

    /// Mutes or unmutes a mixer bus.
    pub fn set_bus_muted(&mut self, bus: AudioBusId, muted: bool) -> Result<(), AudioError> {
        let entry = self.bus_params.entry(bus).or_default();
        entry.muted = muted;
        let params = *entry;
        self.backend
            .get_mut()
            .unwrap()
            .control_mut()
            .set_bus_params(bus, params)
    }

    /// Returns cached [`BusParams`] for `bus`.
    #[inline]
    #[must_use]
    pub fn bus_params(&self, bus: AudioBusId) -> BusParams {
        self.bus_params.get(&bus).copied().unwrap_or_default()
    }

    /// Returns `true` if Play-In-Editor gameplay buses are muted (independent of `EditorPreview`).
    #[inline]
    #[must_use]
    pub fn is_gameplay_muted(&self) -> bool {
        self.gameplay_muted
    }

    /// Mutes or unmutes gameplay buses (`Music`, `Sfx`, `Ambience`, `Voice`) while leaving
    /// `Ui` and `EditorPreview` auditioning unaffected.
    pub fn set_gameplay_muted(&mut self, muted: bool) {
        self.gameplay_muted = muted;
        for bus in [
            AudioBusId::MUSIC,
            AudioBusId::SFX,
            AudioBusId::AMBIENCE,
            AudioBusId::VOICE,
        ] {
            let _ = self.set_bus_muted(bus, muted);
        }
    }

    /// Auditions an audio asset path (`.wav`/`.ogg`/`.flac`/`.mp3` or `.rcue.ron`) in the
    /// isolated `EditorPreview` group routed to `AudioBusId::UI`.
    ///
    /// Because `AssetServer::load_str` loads asynchronously, if the clip or cue (and its
    /// referenced clip dependencies) are not yet resident, playback is queued and started
    /// automatically by [`Self::sync_world`] once loading finishes.
    pub fn play_editor_preview(
        &mut self,
        server: &AssetServer,
        path: &str,
    ) -> Result<Option<AudioRequestId>, AudioError> {
        self.play_editor_preview_with_params(server, path, VoiceParams::default())
    }

    /// Auditions an audio asset (clip or `.rcue.ron` cue) with explicit [`VoiceParams`] in the
    /// isolated `EditorPreview` group routed to `AudioBusId::UI`.
    pub fn play_editor_preview_with_params(
        &mut self,
        server: &AssetServer,
        path: &str,
        params: VoiceParams,
    ) -> Result<Option<AudioRequestId>, AudioError> {
        self.stop_editor_preview();
        let lower = path.to_ascii_lowercase();
        let group = self.editor_preview_group;
        let req = if lower.ends_with(".rcue.ron") || lower.ends_with(".rcue") {
            let handle = server
                .load_str::<SoundCueAsset>(path)
                .map_err(|e| AudioError::Backend(e.to_string()))?;
            let ready = server.get(handle.id()).is_some_and(|cue| {
                cue.clips.is_empty() || cue.clips.iter().all(|c| server.get(c.id()).is_some())
            });
            if ready {
                if let Some(cue) = server.get(handle.id())
                    && cue.clips.is_empty()
                {
                    log::warn!("[audio] editor preview cue '{path}' has no clips");
                }
                let played = self.play_cue_handle_with_params(
                    server,
                    &handle,
                    group,
                    params,
                    SpatialSourceState::default(),
                    250,
                )?;
                if played.is_none() {
                    log::warn!(
                        "[audio] editor preview cue '{path}' did not start (empty clips, cooldown, or max polyphony)"
                    );
                }
                played
            } else {
                self.pending_editor_preview = Some(PendingEditorPreview {
                    kind: PendingEditorPreviewKind::Cue(handle),
                    params,
                    remaining_wait_secs: 5.0,
                });
                None
            }
        } else {
            let handle = server
                .load_str::<AudioClipAsset>(path)
                .map_err(|e| AudioError::Backend(e.to_string()))?;
            if server.get(handle.id()).is_some() {
                Some(self.play_clip_handle(
                    server,
                    &handle,
                    group,
                    AudioBusId::UI,
                    params,
                    false,
                    250,
                )?)
            } else {
                self.pending_editor_preview = Some(PendingEditorPreview {
                    kind: PendingEditorPreviewKind::Clip(handle),
                    params,
                    remaining_wait_secs: 5.0,
                });
                None
            }
        };
        self.active_preview_request = req;
        Ok(req)
    }

    /// Stops any active `EditorPreview` audition voice without affecting gameplay audio.
    pub fn stop_editor_preview(&mut self) {
        self.pending_editor_preview = None;
        if let Some(req_id) = self.active_preview_request.take() {
            self.clear_entity_request(req_id);
            let _ = self
                .backend
                .get_mut()
                .unwrap()
                .control_mut()
                .stop_request(req_id);
        }
    }

    /// Returns `true` if an `EditorPreview` audition voice is currently queued or playing.
    #[inline]
    #[must_use]
    pub fn is_editor_preview_active(&self) -> bool {
        self.active_preview_request.is_some() || self.pending_editor_preview.is_some()
    }

    /// Stops all active gameplay groups (leaving `EditorPreview` untouched).
    pub fn stop_all_gameplay(&mut self) {
        let scenes: Vec<SceneId> = self.scene_groups.keys().copied().collect();
        for scene_id in scenes {
            self.stop_scene_group(scene_id);
        }
        let _ = self
            .backend
            .get_mut()
            .unwrap()
            .control_mut()
            .stop_group(self.ui_group);
        self.pending_script_plays.clear();
        self.pending_script_stops.clear();
        self.cue_states.clear();
        for rt in self.entity_sources.values_mut() {
            rt.request_id = None;
            rt.started_on_spawn = true;
            rt.manual_play_requested = false;
        }
    }

    /// Plays a loaded [`AudioClipAsset`] directly as a non-spatial one-shot in the given group.
    #[allow(clippy::too_many_arguments)]
    pub fn play_clip_handle(
        &mut self,
        server: &AssetServer,
        handle: &Handle<AudioClipAsset>,
        group: AudioGroupId,
        bus: AudioBusId,
        params: VoiceParams,
        looping: bool,
        priority: u8,
    ) -> Result<AudioRequestId, AudioError> {
        self.play_clip_handle_spatial(
            server,
            handle,
            group,
            bus,
            params,
            SpatialSourceState::default(),
            looping,
            priority,
        )
    }

    /// Plays a loaded [`AudioClipAsset`] with explicit [`SpatialSourceState`].
    #[allow(clippy::too_many_arguments)]
    pub fn play_clip_handle_spatial(
        &mut self,
        server: &AssetServer,
        handle: &Handle<AudioClipAsset>,
        group: AudioGroupId,
        bus: AudioBusId,
        params: VoiceParams,
        spatial: SpatialSourceState,
        looping: bool,
        priority: u8,
    ) -> Result<AudioRequestId, AudioError> {
        let resource = self
            .ensure_asset_published(server, handle.id())
            .ok_or(AudioError::InvalidResource(AudioResourceHandle::INVALID))?;
        self.backend
            .get_mut()
            .unwrap()
            .control_mut()
            .play_clip(PlayRequest {
                resource,
                group,
                bus,
                params,
                spatial,
                looping,
                priority,
            })
    }

    /// Opens a decoder from a loaded [`AudioStreamAsset`] and starts streaming playback.
    #[allow(clippy::too_many_arguments)]
    pub fn play_stream_handle(
        &mut self,
        server: &AssetServer,
        handle: &Handle<AudioStreamAsset>,
        group: AudioGroupId,
        bus: AudioBusId,
        params: VoiceParams,
        spatial: SpatialSourceState,
        looping: bool,
        loop_region: Option<LoopRegion>,
        underrun_policy: UnderrunPolicy,
        priority: u8,
    ) -> Result<AudioRequestId, AudioError> {
        let stream_asset = server
            .get(handle.id())
            .ok_or(AudioError::InvalidResource(AudioResourceHandle::INVALID))?;
        let decoder = stream_asset
            .open_decoder()
            .map_err(|e| AudioError::Backend(e.to_string()))?;
        let ctrl = self.backend.get_mut().unwrap().control_mut();
        let req_id = ctrl.play_stream(
            decoder,
            group,
            bus,
            params,
            spatial,
            looping,
            loop_region,
            underrun_policy,
            priority,
        )?;
        // Prime initial frames immediately for low-latency startup and offline determinism.
        ctrl.pump_streams();
        Ok(req_id)
    }

    /// Triggers manual playback on an entity with an [`AudioSource`] component.
    pub fn play_entity(&mut self, entity: Entity) {
        if let Some(rt) = self.entity_sources.get_mut(&entity) {
            rt.manual_play_requested = true;
        }
    }

    /// Stops playback on an entity with an [`AudioSource`] component.
    pub fn stop_entity(&mut self, entity: Entity) {
        if let Some(rt) = self.entity_sources.get_mut(&entity) {
            rt.manual_play_requested = false;
            if let Some(req_id) = rt.request_id.take() {
                let _ = self
                    .backend
                    .get_mut()
                    .unwrap()
                    .control_mut()
                    .stop_request(req_id);
            }
        }
    }

    /// Ensures an active `AudioGroupId` exists for `scene_id`.
    pub fn ensure_scene_group(&mut self, scene_id: SceneId) -> Result<AudioGroupId, AudioError> {
        if let Some(&existing) = self.scene_groups.get(&scene_id) {
            return Ok(existing);
        }
        let session_gen = self.next_session_generation;
        self.next_session_generation = self.next_session_generation.wrapping_add(1).max(1);
        let group = AudioGroupId::scene(
            AudioGroupKind::Gameplay,
            AudioSceneKey::new(scene_id.index, scene_id.generation),
            session_gen,
            1,
        );
        self.backend
            .get_mut()
            .unwrap()
            .control_mut()
            .register_group(group)?;
        self.scene_groups.insert(scene_id, group);
        Ok(group)
    }

    /// Idempotently stops and removes the `AudioGroupId` for `scene_id`.
    pub fn stop_scene_group(&mut self, scene_id: SceneId) {
        if let Some(group) = self.scene_groups.remove(&scene_id) {
            self.backend.get_mut().unwrap().control_mut().stop_group(group);
            // Drop any pending script plays belonging to this stopped group.
            self.pending_script_plays.retain(|p| p.group != group);
        }
    }

    /// Pauses or resumes the `AudioGroupId` for `scene_id`.
    pub fn set_scene_group_paused(&mut self, scene_id: SceneId, paused: bool) {
        if let Some(&group) = self.scene_groups.get(&scene_id) {
            if paused {
                let _ = self
                    .backend
                    .get_mut()
                    .unwrap()
                    .control_mut()
                    .pause_group(group);
            } else {
                let _ = self
                    .backend
                    .get_mut()
                    .unwrap()
                    .control_mut()
                    .resume_group(group);
            }
        }
    }

    /// Executes bounded shutdown of the audio engine.
    pub fn shutdown(&mut self) {
        self.backend.get_mut().unwrap().shutdown();
    }

    /// Publishes or hot-reload-updates `asset_id` in `AudioResourceTable` (versioned:
    /// old handle is retired cleanly while active voices continue on the old version).
    pub fn ensure_asset_published(
        &mut self,
        server: &AssetServer,
        asset_id: AssetId<AudioClipAsset>,
    ) -> Option<AudioResourceHandle> {
        let clip = server.get(asset_id)?;
        if let Some(&(published_gen, handle)) = self.asset_resources.get(&asset_id) {
            if published_gen == clip.generation {
                return Some(handle);
            }
            // Hot-reload: retire old resource version; existing voices finish on it cleanly!
            self.backend
                .get_mut()
                .unwrap()
                .control_mut()
                .retire_resource(handle);
        }
        let pcm = clip.clone_pcm_buffer();
        match self
            .backend
            .get_mut()
            .unwrap()
            .control_mut()
            .publish_resource(pcm)
        {
            Ok(new_handle) => {
                self.asset_resources
                    .insert(asset_id, (clip.generation, new_handle));
                Some(new_handle)
            }
            Err(err) => {
                log::warn!("[audio] failed to publish AudioClipAsset {asset_id:?}: {err}");
                None
            }
        }
    }

    /// Polls RT feedback, steps `NullBackend` if headless, updates internal voice/script
    /// tables, returns engine [`AudioEvent`]s and optional [`ScriptAudioEvent`]s.
    pub fn poll_feedback(
        &mut self,
        dt_secs: f64,
        out_events: &mut Vec<AudioEvent>,
        out_script_events: &mut Vec<ScriptAudioEvent>,
    ) {
        self.script_commands_this_tick = 0;
        self.elapsed_secs += dt_secs.max(0.0);
        self.backend.get_mut().unwrap().step_null_if_headless(dt_secs);

        let mut raw = Vec::new();
        if let Err(err) = self.backend.get_mut().unwrap().poll_feedback(&mut raw) {
            log::error!("[audio] device supervisor recovery failed: {err}");
        }

        for ev in raw {
            match ev {
                AudioControlEvent::VoiceStarted {
                    request_id,
                    voice_id,
                } => {
                    out_events.push(AudioEvent::VoiceStarted {
                        request_id,
                        voice_id,
                    });
                }
                AudioControlEvent::PlayRejected { request_id, reason } => {
                    if let Some(sv) = self.request_to_script.remove(&request_id) {
                        self.script_to_request.remove(&sv);
                        out_script_events.push(ScriptAudioEvent::PlayRejected {
                            voice: sv,
                            reason: format!("{reason:?}"),
                        });
                    }
                    self.clear_entity_request(request_id);
                    if self.active_preview_request == Some(request_id) {
                        self.active_preview_request = None;
                    }
                    out_events.push(AudioEvent::PlayRejected { request_id, reason });
                }
                AudioControlEvent::VoiceFinished {
                    request_id,
                    voice_id,
                    reason,
                } => {
                    if let Some(sv) = self.request_to_script.remove(&request_id) {
                        self.script_to_request.remove(&sv);
                        out_script_events.push(ScriptAudioEvent::VoiceFinished { voice: sv });
                    }
                    self.clear_entity_request(request_id);
                    if self.active_preview_request == Some(request_id) {
                        self.active_preview_request = None;
                    }
                    out_events.push(AudioEvent::VoiceFinished {
                        request_id,
                        voice_id,
                        reason,
                    });
                }
                AudioControlEvent::GroupStopped(group) => {
                    if group == self.editor_preview_group {
                        self.active_preview_request = None;
                    }
                    out_events.push(AudioEvent::GroupStopped(group));
                }
                AudioControlEvent::GraphRetired { .. } => {}
            }
        }
    }

    fn clear_entity_request(&mut self, request_id: AudioRequestId) {
        for rt in self.entity_sources.values_mut() {
            if rt.request_id == Some(request_id) {
                rt.request_id = None;
            }
        }
        for cue_state in self.cue_states.values_mut() {
            cue_state.active_requests.retain(|&id| id != request_id);
        }
    }

    /// Synchronizes Play-In-Editor session transitions, `SceneEvent`s, asset hot-reloads,
    /// pending script plays, and ECS `AudioSource` entities.
    pub fn sync_world(&mut self, world: &World, dt_secs: f32, scene_events: &[SceneEvent]) {
        // 1. Handle Play-In-Editor ActivePlaySession transitions.
        let current_play_tag = world
            .resource::<ActivePlaySession>()
            .and_then(ActivePlaySession::session_tag);
        if current_play_tag != self.last_play_session_tag {
            if self.last_play_session_tag.is_some() {
                // Play session exited or restarted: stop all gameplay groups cleanly!
                self.stop_all_gameplay();
                let _ = self.ensure_scene_group(SceneId::PERSISTENT);
            }
            self.last_play_session_tag = current_play_tag;
        }

        // 2. Process SceneEvents (Loaded / Activated / Paused / Unloaded).
        for ev in scene_events {
            match *ev {
                SceneEvent::Loaded { id, .. } | SceneEvent::Activated { id } => {
                    let _ = self.ensure_scene_group(id);
                    self.set_scene_group_paused(id, false);
                }
                SceneEvent::Paused { id } => {
                    self.set_scene_group_paused(id, true);
                }
                SceneEvent::Unloaded { id, .. } => {
                    self.stop_scene_group(id);
                }
                _ => {}
            }
        }

        // Also reconcile against SceneManager state in case a scene was paused/resumed directly.
        if let Some(mgr) = world.resource::<SceneManager>() {
            let tracked: Vec<SceneId> = self.scene_groups.keys().copied().collect();
            for scene_id in tracked {
                if scene_id.is_persistent() {
                    continue;
                }
                match mgr.state(scene_id) {
                    Some(SceneState::Paused) => self.set_scene_group_paused(scene_id, true),
                    Some(SceneState::Active) => self.set_scene_group_paused(scene_id, false),
                    None => self.stop_scene_group(scene_id),
                    _ => {}
                }
            }
        }

        let Some(server) = world.resource::<AssetServer>() else {
            return;
        };

        // 3. Detect hot-reloads on all tracked AudioClipAssets.
        let tracked_ids: Vec<AssetId<AudioClipAsset>> =
            self.asset_resources.keys().copied().collect();
        for asset_id in tracked_ids {
            let _ = self.ensure_asset_published(server, asset_id);
        }

        // 4. Advance pending script plays and deferred editor preview waiting on async asset load.
        self.tick_pending_script_plays(server, dt_secs);
        self.tick_pending_editor_preview(server, dt_secs);

        // 5. Sync AudioWorldSettings & single active AudioListener.
        let world_settings = world
            .resource::<AudioWorldSettings>()
            .copied()
            .unwrap_or_default()
            .sanitized();
        if world_settings != self.last_world_settings {
            let _ = self
                .backend
                .get_mut()
                .unwrap()
                .control_mut()
                .set_world_settings(world_settings);
            self.last_world_settings = world_settings;
        }
        let listener_mask = self.sync_active_listener(world, dt_secs, world_settings.units_per_meter);

        // 6. Sync ECS AudioSource components (dirty-tracked params + spatial state).
        self.sync_entity_sources(
            world,
            server,
            dt_secs,
            world_settings.units_per_meter,
            listener_mask,
        );
    }

    fn sync_active_listener(
        &mut self,
        world: &World,
        dt_secs: f32,
        units_per_meter: f32,
    ) -> LayerMask {
        let mut active: Vec<(Entity, AudioListener, GlobalTransform)> = Vec::new();
        for combo in world.combos() {
            if combo.entities.is_empty() || !world.combo_has::<AudioListener>(combo.combo_id) {
                continue;
            }
            for &entity in &combo.entities {
                let Some(&listener) = world.get::<AudioListener>(entity) else {
                    continue;
                };
                if !listener.enabled {
                    continue;
                }
                let member = world.get::<SceneMember>(entity);
                if !member.is_none_or(|m| m.simulating) {
                    continue;
                }
                let tf = world
                    .get::<GlobalTransform>(entity)
                    .copied()
                    .unwrap_or(GlobalTransform::IDENTITY);
                active.push((entity, listener, tf));
            }
        }

        if active.len() > 1 && !self.warned_multiple_listeners {
            self.warned_multiple_listeners = true;
            log::warn!(
                "[audio] {} active AudioListeners detected; v1 enforces a single active listener (selecting lowest entity index deterministically)",
                active.len()
            );
        } else if active.len() <= 1 {
            self.warned_multiple_listeners = false;
        }

        active.sort_by_key(|(e, _, _)| (e.index(), e.generation()));

        let Some((entity, listener, tf)) = active.first().copied() else {
            self.active_listener_entity = None;
            return LayerMask::ALL;
        };

        let pos = tf.translation().to_array();
        let mat = tf.to_mat4();
        let right = mat.x_axis.truncate().normalize_or(glam::Vec3::X).to_array();
        let up = mat.y_axis.truncate().normalize_or(glam::Vec3::Y).to_array();
        let forward = (-mat.z_axis.truncate())
            .normalize_or(glam::Vec3::NEG_Z)
            .to_array();
        let parent = world.get::<Parent>(entity).map(|p| p.0);

        if self.active_listener_entity != Some(entity) {
            self.active_listener_entity = Some(entity);
            self.listener_velocity = VelocityTracker::new(pos, parent);
        }
        let velocity = self
            .listener_velocity
            .update(pos, parent, dt_secs, units_per_meter);

        let state = ListenerState {
            position: pos,
            forward,
            right,
            up,
            velocity,
        };
        if state != self.last_listener_state {
            self.backend
                .get_mut()
                .unwrap()
                .control_mut()
                .set_listener(state);
            self.last_listener_state = state;
        }
        listener.layer_mask
    }

    fn tick_pending_script_plays(&mut self, server: &AssetServer, dt_secs: f32) {
        let mut i = 0;
        while i < self.pending_script_plays.len() {
            let voice = self.pending_script_plays[i].voice;
            if self.pending_script_stops.remove(&voice) {
                self.pending_script_plays.swap_remove(i);
                continue;
            }
            let asset_id = self.pending_script_plays[i].handle.id();
            if server.get(asset_id).is_some() {
                let pending = self.pending_script_plays.swap_remove(i);
                if let Ok(req_id) = self.play_clip_handle_spatial(
                    server,
                    &pending.handle,
                    pending.group,
                    pending.bus,
                    pending.params,
                    pending.spatial,
                    pending.looping,
                    128,
                ) {
                    self.script_to_request.insert(pending.voice, req_id);
                    self.request_to_script.insert(req_id, pending.voice);
                }
                continue;
            }
            self.pending_script_plays[i].remaining_wait_secs -= dt_secs.max(0.0);
            if self.pending_script_plays[i].remaining_wait_secs <= 0.0 {
                self.pending_script_plays.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }

    fn tick_pending_editor_preview(&mut self, server: &AssetServer, dt_secs: f32) {
        let Some(pending) = self.pending_editor_preview.as_mut() else {
            return;
        };
        let ready = match &pending.kind {
            PendingEditorPreviewKind::Clip(handle) => server.get(handle.id()).is_some(),
            PendingEditorPreviewKind::Cue(handle) => server.get(handle.id()).is_some_and(|cue| {
                cue.clips.is_empty() || cue.clips.iter().all(|c| server.get(c.id()).is_some())
            }),
        };
        if ready {
            let pending = self.pending_editor_preview.take().unwrap();
            let group = self.editor_preview_group;
            match pending.kind {
                PendingEditorPreviewKind::Clip(handle) => {
                    match self.play_clip_handle(
                        server,
                        &handle,
                        group,
                        AudioBusId::UI,
                        pending.params,
                        false,
                        250,
                    ) {
                        Ok(req_id) => self.active_preview_request = Some(req_id),
                        Err(err) => {
                            log::warn!("[audio] failed to play editor preview clip: {err}");
                        }
                    }
                }
                PendingEditorPreviewKind::Cue(handle) => {
                    match self.play_cue_handle_with_params(
                        server,
                        &handle,
                        group,
                        pending.params,
                        SpatialSourceState::default(),
                        250,
                    ) {
                        Ok(req_id) => self.active_preview_request = req_id,
                        Err(err) => {
                            log::warn!("[audio] failed to play editor preview cue: {err}");
                        }
                    }
                }
            }
            return;
        }
        pending.remaining_wait_secs -= dt_secs.max(0.0);
        if pending.remaining_wait_secs <= 0.0 {
            log::warn!("[audio] editor preview timed out waiting for asset/dependencies to load");
            self.pending_editor_preview = None;
        }
    }

    fn sync_entity_sources(
        &mut self,
        world: &World,
        server: &AssetServer,
        dt_secs: f32,
        units_per_meter: f32,
        listener_mask: LayerMask,
    ) {
        let mut seen_entities = HashSet::new();
        let scene_mgr = world.resource::<SceneManager>();

        for combo in world.combos() {
            if combo.entities.is_empty() || !world.combo_has::<AudioSource>(combo.combo_id) {
                continue;
            }
            for &entity in &combo.entities {
                let Some(source) = world.get::<AudioSource>(entity) else {
                    continue;
                };
                seen_entities.insert(entity);
                if source.path.is_empty() {
                    continue;
                }

                let is_ui = source.time_domain == AudioTimeDomain::Ui;
                let member = world.get::<SceneMember>(entity);
                let layer_audible =
                    is_ui || member.is_none_or(|m| listener_mask.contains(m.layer));
                let simulating = (is_ui || member.is_none_or(|m| m.simulating)) && layer_audible;
                let scene_id = member.map_or(SceneId::PERSISTENT, |m| m.scene);
                let scene_time_scale = scene_mgr
                    .and_then(|m| m.context(scene_id))
                    .map_or(1.0, |ctx| ctx.time.scale() as f32);

                let tf = world
                    .get::<GlobalTransform>(entity)
                    .copied()
                    .unwrap_or(GlobalTransform::IDENTITY);
                let pos = tf.translation().to_array();
                let forward = (-tf.to_mat4().z_axis.truncate())
                    .normalize_or(glam::Vec3::NEG_Z)
                    .to_array();
                let parent = world.get::<Parent>(entity).map(|p| p.0);

                // Ensure runtime entry exists and reload handle if path or streaming mode changed.
                let needs_init = match self.entity_sources.get(&entity) {
                    Some(rt) => rt.path != source.path || rt.streaming != source.streaming,
                    None => true,
                };
                if needs_init {
                    if let Some(old) = self.entity_sources.remove(&entity)
                        && let Some(req_id) = old.request_id
                    {
                        let _ = self
                            .backend
                            .get_mut()
                            .unwrap()
                            .control_mut()
                            .stop_request(req_id);
                    }
                    let lower = source.path.to_ascii_lowercase();
                    let asset = if lower.ends_with(".rcue.ron") || lower.ends_with(".rcue") {
                        match server.load_str::<SoundCueAsset>(&source.path) {
                            Ok(h) => EntityAssetHandle::Cue(h),
                            Err(_) => continue,
                        }
                    } else if source.streaming {
                        match server.load_str::<AudioStreamAsset>(&source.path) {
                            Ok(h) => EntityAssetHandle::Stream(h),
                            Err(_) => continue,
                        }
                    } else {
                        match server.load_str::<AudioClipAsset>(&source.path) {
                            Ok(h) => EntityAssetHandle::Clip(h),
                            Err(_) => continue,
                        }
                    };
                    let init_spatial = SpatialSourceState {
                        mode: source.spatial,
                        position: pos,
                        forward,
                        velocity: [0.0, 0.0, 0.0],
                    };
                    self.entity_sources.insert(
                        entity,
                        EntitySourceRuntime {
                            path: source.path.clone(),
                            streaming: source.streaming,
                            asset,
                            request_id: None,
                            started_on_spawn: false,
                            last_params: source.effective_voice_params(scene_time_scale),
                            last_spatial: init_spatial,
                            velocity: VelocityTracker::new(pos, parent),
                            manual_play_requested: false,
                        },
                    );
                }

                let params = source.effective_voice_params(scene_time_scale);
                let vel = if let Some(rt) = self.entity_sources.get_mut(&entity) {
                    rt.velocity.update(pos, parent, dt_secs, units_per_meter)
                } else {
                    [0.0, 0.0, 0.0]
                };
                let spatial = SpatialSourceState {
                    mode: source.spatial,
                    position: pos,
                    forward,
                    velocity: vel,
                };

                if !simulating {
                    if let Some(rt) = self.entity_sources.get_mut(&entity)
                        && let Some(req_id) = rt.request_id.take()
                    {
                        let _ = self
                            .backend
                            .get_mut()
                            .unwrap()
                            .control_mut()
                            .stop_request(req_id);
                    }
                    continue;
                }

                let group = if is_ui {
                    self.ui_group
                } else {
                    match self.ensure_scene_group(scene_id) {
                        Ok(g) => g,
                        Err(_) => continue,
                    }
                };

                let (should_start, asset_clone, existing_req, last_params, last_spatial) = {
                    let rt = self.entity_sources.get(&entity).unwrap();
                    let should_start = rt.request_id.is_none()
                        && (rt.manual_play_requested
                            || (source.play_on_spawn && !rt.started_on_spawn));
                    let asset_clone = match &rt.asset {
                        EntityAssetHandle::Clip(h) => EntityAssetHandle::Clip(h.clone()),
                        EntityAssetHandle::Stream(h) => EntityAssetHandle::Stream(h.clone()),
                        EntityAssetHandle::Cue(h) => EntityAssetHandle::Cue(h.clone()),
                    };
                    (
                        should_start,
                        asset_clone,
                        rt.request_id,
                        rt.last_params,
                        rt.last_spatial,
                    )
                };

                if should_start {
                    match &asset_clone {
                        EntityAssetHandle::Clip(h) => {
                            if let Ok(req_id) = self.play_clip_handle_spatial(
                                server,
                                h,
                                group,
                                source.bus,
                                params,
                                spatial,
                                source.looping,
                                source.priority,
                            ) && let Some(rt) = self.entity_sources.get_mut(&entity)
                            {
                                rt.request_id = Some(req_id);
                                rt.started_on_spawn = true;
                                rt.manual_play_requested = false;
                                rt.last_params = params;
                                rt.last_spatial = spatial;
                            }
                        }
                        EntityAssetHandle::Stream(h) => {
                            if let Ok(req_id) = self.play_stream_handle(
                                server,
                                h,
                                group,
                                source.bus,
                                params,
                                spatial,
                                source.looping,
                                source.loop_region,
                                source.underrun_policy,
                                source.priority,
                            ) && let Some(rt) = self.entity_sources.get_mut(&entity)
                            {
                                rt.request_id = Some(req_id);
                                rt.started_on_spawn = true;
                                rt.manual_play_requested = false;
                                rt.last_params = params;
                                rt.last_spatial = spatial;
                            }
                        }
                        EntityAssetHandle::Cue(h) => {
                            let Some(cue) = server.get(h.id()) else {
                                continue;
                            };
                            if cue.clips.is_empty() {
                                if let Some(rt) = self.entity_sources.get_mut(&entity) {
                                    rt.started_on_spawn = true;
                                    rt.manual_play_requested = false;
                                }
                                continue;
                            }
                            if !cue.clips.iter().all(|c| server.get(c.id()).is_some()) {
                                continue;
                            }
                            if let Ok(Some(req_id)) = self.play_cue_handle_with_params(
                                server,
                                h,
                                group,
                                params,
                                spatial,
                                source.priority,
                            ) && let Some(rt) = self.entity_sources.get_mut(&entity)
                            {
                                rt.request_id = Some(req_id);
                                rt.started_on_spawn = !source.looping;
                                rt.manual_play_requested = false;
                                rt.last_params = params;
                                rt.last_spatial = spatial;
                            }
                        }
                    }
                } else if let Some(req_id) = existing_req {
                    let params_dirty = params != last_params;
                    let spatial_dirty = spatial != last_spatial;
                    if params_dirty && spatial_dirty {
                        if self
                            .backend
                            .get_mut()
                            .unwrap()
                            .control_mut()
                            .set_request_params_and_spatial(req_id, params, spatial)
                            .is_ok()
                            && let Some(rt) = self.entity_sources.get_mut(&entity)
                        {
                            rt.last_params = params;
                            rt.last_spatial = spatial;
                        }
                    } else if params_dirty {
                        if self
                            .backend
                            .get_mut()
                            .unwrap()
                            .control_mut()
                            .set_request_params(req_id, params)
                            .is_ok()
                            && let Some(rt) = self.entity_sources.get_mut(&entity)
                        {
                            rt.last_params = params;
                        }
                    } else if spatial_dirty
                        && self
                            .backend
                            .get_mut()
                            .unwrap()
                            .control_mut()
                            .set_request_spatial(req_id, spatial)
                            .is_ok()
                        && let Some(rt) = self.entity_sources.get_mut(&entity)
                    {
                        rt.last_spatial = spatial;
                    }
                }
            }
        }

        // Clean up despawned entities or removed AudioSource components.
        let removed: Vec<Entity> = self
            .entity_sources
            .keys()
            .copied()
            .filter(|e| !seen_entities.contains(e))
            .collect();
        for e in removed {
            if let Some(rt) = self.entity_sources.remove(&e)
                && let Some(req_id) = rt.request_id
            {
                let _ = self
                    .backend
                    .get_mut()
                    .unwrap()
                    .control_mut()
                    .stop_request(req_id);
            }
        }
    }

    /// Validates and executes a [`ScriptAudioCommand`] emitted by a Wasm or Static Native script.
    pub fn apply_script_command(
        &mut self,
        server: Option<&AssetServer>,
        cmd: &ScriptAudioCommand,
        source_scene: Option<SceneId>,
        resolved_entity: Option<Entity>,
    ) {
        if self.script_commands_this_tick >= MAX_SCRIPT_AUDIO_COMMANDS_PER_TICK {
            log::warn!("[audio] script command rate limit exceeded; dropping command");
            return;
        }
        self.script_commands_this_tick += 1;

        match cmd {
            ScriptAudioCommand::PlayOneShot {
                voice,
                path,
                bus,
                volume,
                pitch,
                pan,
                looping,
                policy,
            } => {
                if !voice.is_valid() || path.is_empty() {
                    return;
                }
                let params = VoiceParams {
                    volume: if volume.is_finite() {
                        volume.clamp(0.0, 4.0)
                    } else {
                        1.0
                    },
                    pitch: if pitch.is_finite() && *pitch > 0.0 {
                        pitch.clamp(0.05, 8.0)
                    } else {
                        1.0
                    },
                    pan: if pan.is_finite() {
                        pan.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    },
                };
                let bus_id = AudioBusId(bus.raw_id());
                let group = if *bus == ScriptAudioBus::Ui {
                    self.ui_group
                } else {
                    let scene = source_scene.unwrap_or(SceneId::PERSISTENT);
                    match self.ensure_scene_group(scene) {
                        Ok(g) => g,
                        Err(_) => return,
                    }
                };
                let Some(server) = server else {
                    return;
                };
                let Ok(handle) = server.load_str::<AudioClipAsset>(path) else {
                    return;
                };
                if server.get(handle.id()).is_some() {
                    if let Ok(req_id) = self.play_clip_handle(
                        server,
                        &handle,
                        group,
                        bus_id,
                        params,
                        *looping,
                        128,
                    ) {
                        self.script_to_request.insert(*voice, req_id);
                        self.request_to_script.insert(req_id, *voice);
                    }
                } else if let ScriptUnloadedAssetPolicy::QueueUntilLoaded { max_wait_secs } =
                    *policy
                {
                    let wait = if max_wait_secs.is_finite() {
                        max_wait_secs.clamp(0.0, 10.0)
                    } else {
                        0.25
                    };
                    self.pending_script_plays.push(PendingScriptPlay {
                        voice: *voice,
                        handle,
                        group,
                        bus: bus_id,
                        params,
                        spatial: SpatialSourceState::default(),
                        looping: *looping,
                        remaining_wait_secs: wait,
                    });
                }
            }
            ScriptAudioCommand::PlayAt {
                voice,
                path,
                position,
                bus,
                volume,
                pitch,
                ref_distance,
                max_distance,
                policy,
            } => {
                if !voice.is_valid()
                    || path.is_empty()
                    || !position[0].is_finite()
                    || !position[1].is_finite()
                    || !position[2].is_finite()
                {
                    return;
                }
                let params = VoiceParams {
                    volume: if volume.is_finite() {
                        volume.clamp(0.0, 4.0)
                    } else {
                        1.0
                    },
                    pitch: if pitch.is_finite() && *pitch > 0.0 {
                        pitch.clamp(0.05, 8.0)
                    } else {
                        1.0
                    },
                    pan: 0.0,
                };
                let d_ref = if ref_distance.is_finite() && *ref_distance > 1e-3 {
                    *ref_distance
                } else {
                    1.0
                };
                let d_max = if max_distance.is_finite() && *max_distance > d_ref {
                    *max_distance
                } else {
                    d_ref + 49.0
                };
                let spatial = SpatialSourceState {
                    mode: SpatialMode::Spatial3d(Spatial3dSettings {
                        ref_distance: d_ref,
                        max_distance: d_max,
                        ..Spatial3dSettings::default()
                    }),
                    position: *position,
                    forward: [0.0, 0.0, -1.0],
                    velocity: [0.0, 0.0, 0.0],
                };
                let bus_id = AudioBusId(bus.raw_id());
                let scene = source_scene.unwrap_or(SceneId::PERSISTENT);
                let Ok(group) = self.ensure_scene_group(scene) else {
                    return;
                };
                let Some(server) = server else {
                    return;
                };
                let Ok(handle) = server.load_str::<AudioClipAsset>(path) else {
                    return;
                };
                if server.get(handle.id()).is_some() {
                    if let Ok(req_id) = self.play_clip_handle_spatial(
                        server,
                        &handle,
                        group,
                        bus_id,
                        params,
                        spatial,
                        false,
                        128,
                    ) {
                        self.script_to_request.insert(*voice, req_id);
                        self.request_to_script.insert(req_id, *voice);
                    }
                } else if let ScriptUnloadedAssetPolicy::QueueUntilLoaded { max_wait_secs } =
                    *policy
                {
                    let wait = if max_wait_secs.is_finite() {
                        max_wait_secs.clamp(0.0, 10.0)
                    } else {
                        0.25
                    };
                    self.pending_script_plays.push(PendingScriptPlay {
                        voice: *voice,
                        handle,
                        group,
                        bus: bus_id,
                        params,
                        spatial,
                        looping: false,
                        remaining_wait_secs: wait,
                    });
                }
            }
            ScriptAudioCommand::StopVoice { voice } => {
                if let Some(&req_id) = self.script_to_request.get(voice) {
                    let _ = self
                        .backend
                        .get_mut()
                        .unwrap()
                        .control_mut()
                        .stop_request(req_id);
                } else {
                    self.pending_script_stops.insert(*voice);
                }
            }
            ScriptAudioCommand::PauseVoice { voice, paused } => {
                if let Some(&req_id) = self.script_to_request.get(voice) {
                    let _ = self
                        .backend
                        .get_mut()
                        .unwrap()
                        .control_mut()
                        .set_request_paused(req_id, *paused);
                }
            }
            ScriptAudioCommand::SetVoiceParams {
                voice,
                volume,
                pitch,
                pan,
            } => {
                if let Some(&req_id) = self.script_to_request.get(voice) {
                    let params = VoiceParams {
                        volume: if volume.is_finite() {
                            volume.clamp(0.0, 4.0)
                        } else {
                            1.0
                        },
                        pitch: if pitch.is_finite() && *pitch > 0.0 {
                            pitch.clamp(0.05, 8.0)
                        } else {
                            1.0
                        },
                        pan: if pan.is_finite() {
                            pan.clamp(-1.0, 1.0)
                        } else {
                            0.0
                        },
                    };
                    let _ = self
                        .backend
                        .get_mut()
                        .unwrap()
                        .control_mut()
                        .set_request_params(req_id, params);
                }
            }
            ScriptAudioCommand::PlayEntity { .. } => {
                if let Some(entity) = resolved_entity {
                    self.play_entity(entity);
                }
            }
            ScriptAudioCommand::StopEntity { .. } => {
                if let Some(entity) = resolved_entity {
                    self.stop_entity(entity);
                }
            }
            ScriptAudioCommand::SetBusVolume { bus, volume } => {
                if volume.is_finite() && *volume >= 0.0 {
                    let _ = self.set_bus_volume(AudioBusId(bus.raw_id()), volume.clamp(0.0, 4.0));
                }
            }
            ScriptAudioCommand::SetBusMuted { bus, muted } => {
                let _ = self.set_bus_muted(AudioBusId(bus.raw_id()), *muted);
            }
        }
    }
}

/// Host helper called by [`crate::plugins::ScriptPlugin`] when a script emits on
/// [`replicant_script_sdk::AUDIO_COMMAND_CHANNEL`].
pub fn apply_script_audio_command(
    world: &mut World,
    cmd: &ScriptAudioCommand,
    source_scene: Option<SceneId>,
    resolved_entity: Option<Entity>,
) {
    let Some(mut audio) = world.remove_resource::<AudioSystem>() else {
        return;
    };
    {
        let server = world.resource::<AssetServer>();
        audio.apply_script_command(server, cmd, source_scene, resolved_entity);
    }
    world.insert_resource(audio);
}

/// Forwards [`ScriptAudioEvent`]s back to [`ScriptHost`] on [`AUDIO_EVENT_CHANNEL`].
pub fn forward_script_audio_events(host: &mut ScriptHost, events: &[ScriptAudioEvent]) {
    for ev in events {
        if let Ok(val) = to_script_value(ev) {
            host.send_event(AUDIO_EVENT_CHANNEL, val);
        }
    }
}

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn lerp_rng(lo: f32, hi: f32, state: &mut u64) -> f32 {
    if (hi - lo).abs() < 1e-6 {
        return lo;
    }
    let unit = (next_u64(state) >> 40) as f32 / ((1u64 << 24) as f32);
    lo + (hi - lo) * unit
}
