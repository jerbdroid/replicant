//! ECS [`AudioSystem`] resource bridging `replicant_audio` with Cerberus ECS, `AssetServer`,
//! Play-In-Editor `ActivePlaySession` / `SceneSimulating` isolation, and Wasm/Native scripts.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use cerberus::ecs::{Entity, World};
use replicant_assets::{AssetId, AssetServer, Handle};
use replicant_audio::{
    AudioBackend, AudioBusId, AudioClock, AudioControl, AudioControlEvent, AudioControlStats,
    AudioEngine, AudioEngineConfig, AudioError, AudioGroupId, AudioGroupKind, AudioRequestId,
    AudioResourceHandle, AudioSceneKey, BusParams, NegotiatedDeviceInfo, NullAudioEngine,
    OfflineAudioEngine, PlayRequest, RejectReason, VoiceFinishReason, VoiceId, VoiceParams,
};
use replicant_script_sdk::{
    AUDIO_EVENT_CHANNEL, ScriptAudioBus, ScriptAudioCommand, ScriptAudioEvent,
    ScriptUnloadedAssetPolicy, ScriptVoiceId, to_script_value,
};
use replicant_scripting::ScriptHost;

use crate::audio::asset::AudioClipAsset;
use crate::audio::components::{AudioSource, AudioTimeDomain};
use crate::scene::{ActivePlaySession, SceneEvent, SceneId, SceneManager, SceneMember, SceneState};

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
        if let Self::Null(e) = self {
            let sr = e.backend.device_info().sample_rate as f64;
            let frames = (dt_secs.max(0.0) * sr).round() as usize;
            e.step_frames(frames.max(1));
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

struct EntitySourceRuntime {
    path: String,
    handle: Handle<AudioClipAsset>,
    request_id: Option<AudioRequestId>,
    started_on_spawn: bool,
    last_params: VoiceParams,
    manual_play_requested: bool,
}

struct PendingScriptPlay {
    voice: ScriptVoiceId,
    handle: Handle<AudioClipAsset>,
    group: AudioGroupId,
    bus: AudioBusId,
    params: VoiceParams,
    looping: bool,
    remaining_wait_secs: f32,
}

/// ECS Resource owning Replicant's live audio engine, asset resource mappings, scene/session
/// ownership groups, entity emitter runtime state, and script voice handle mappings.
pub struct AudioSystem {
    backend: Mutex<EngineBackend>,
    /// Maps `AssetId<AudioClipAsset>` -> `(published_asset_generation, AudioResourceHandle)`.
    asset_resources: HashMap<AssetId<AudioClipAsset>, (u64, AudioResourceHandle)>,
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
    /// Cached master volume and mute state (synced with CVars).
    master_volume: f32,
    muted: bool,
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
            master_volume: 1.0,
            muted: false,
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

    /// Stops all active gameplay groups (leaving `EditorPreview` untouched).
    pub fn stop_all_gameplay(&mut self) {
        let scenes: Vec<SceneId> = self.scene_groups.keys().copied().collect();
        for scene_id in scenes {
            self.stop_scene_group(scene_id);
        }
        self.pending_script_plays.clear();
        self.pending_script_stops.clear();
    }

    /// Plays a loaded [`AudioClipAsset`] directly as a one-shot in the given group.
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
                looping,
                priority,
            })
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
                    out_events.push(AudioEvent::VoiceFinished {
                        request_id,
                        voice_id,
                        reason,
                    });
                }
                AudioControlEvent::GroupStopped(group) => {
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

        // 4. Advance pending script plays waiting on async asset load.
        self.tick_pending_script_plays(server, dt_secs);

        // 5. Sync ECS AudioSource components (dirty-tracked updates only).
        self.sync_entity_sources(world, server);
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
                if let Ok(req_id) = self.play_clip_handle(
                    server,
                    &pending.handle,
                    pending.group,
                    pending.bus,
                    pending.params,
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

    fn sync_entity_sources(&mut self, world: &World, server: &AssetServer) {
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
                let simulating = is_ui || member.is_none_or(|m| m.simulating);
                let scene_id = member.map_or(SceneId::PERSISTENT, |m| m.scene);
                let scene_time_scale = scene_mgr
                    .and_then(|m| m.context(scene_id))
                    .map_or(1.0, |ctx| ctx.time.scale() as f32);

                // Ensure runtime entry exists and reload handle if path changed.
                let needs_init = match self.entity_sources.get(&entity) {
                    Some(rt) => rt.path != source.path,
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
                    if let Ok(handle) = server.load_str::<AudioClipAsset>(&source.path) {
                        self.entity_sources.insert(
                            entity,
                            EntitySourceRuntime {
                                path: source.path.clone(),
                                handle,
                                request_id: None,
                                started_on_spawn: false,
                                last_params: source.effective_voice_params(scene_time_scale),
                                manual_play_requested: false,
                            },
                        );
                    } else {
                        continue;
                    }
                }

                let params = source.effective_voice_params(scene_time_scale);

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

                let (should_start, handle_clone, existing_req, last_params) = {
                    let rt = self.entity_sources.get(&entity).unwrap();
                    let should_start = rt.request_id.is_none()
                        && (rt.manual_play_requested
                            || (source.play_on_spawn && !rt.started_on_spawn));
                    (should_start, rt.handle.clone(), rt.request_id, rt.last_params)
                };

                if should_start {
                    if let Ok(req_id) = self.play_clip_handle(
                        server,
                        &handle_clone,
                        group,
                        source.bus,
                        params,
                        source.looping,
                        source.priority,
                    ) && let Some(rt) = self.entity_sources.get_mut(&entity)
                    {
                        rt.request_id = Some(req_id);
                        rt.started_on_spawn = true;
                        rt.manual_play_requested = false;
                        rt.last_params = params;
                    }
                } else if let Some(req_id) = existing_req
                    && params != last_params
                {
                    // Dirty-tracked parameter sync: only send when parameters actually changed.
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
                        looping: *looping,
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
