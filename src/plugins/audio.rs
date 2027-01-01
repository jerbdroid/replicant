//! Audio engine plugin ([`AudioPlugin`]) wiring `replicant_audio` into Cerberus schedules,
//! `AssetServer`, `ConsolePlugin` CVars/commands, and bounded shutdown.

use cerberus::ecs::World;
use cerberus::events::{EventReader, Events};
use cerberus::scheduler::ResMut;
use glam::Vec3;
use replicant_app::{
    App, AppError, IntoSystemConfigs, Plugin, PostUpdateSet, PreUpdateSet, ScheduleLabel, Time,
};
use replicant_assets::AssetServer;
use replicant_audio::{AudioEngineConfig, AudioWorldSettings, SpatialMode};
use replicant_gfx::Color;
use replicant_scripting::ScriptHost;

use crate::audio::{
    AudioBackendMode, AudioClipAssetLoader, AudioEvent, AudioListener, AudioSource,
    AudioStreamAssetLoader, AudioSystem, SoundCueAssetLoader, forward_script_audio_events,
};
use crate::console::{CVarRegistry, CVarValue, CommandRegistry};
use crate::plugins::debug_draw::DebugDraw;
use crate::scene::{GlobalTransform, SceneEvent};

/// Registers [`AudioSystem`], [`AudioClipAssetLoader`], [`AudioEvent`], audio CVars/commands,
/// and `PreUpdate`/`PostUpdate` synchronization systems.
#[derive(Debug, Clone)]
pub struct AudioPlugin {
    pub mode: AudioBackendMode,
    pub config: AudioEngineConfig,
}

impl Default for AudioPlugin {
    fn default() -> Self {
        Self {
            mode: AudioBackendMode::Auto,
            config: AudioEngineConfig::default(),
        }
    }
}

impl AudioPlugin {
    /// Creates a deterministic headless [`AudioPlugin`] backed by `NullBackend` (ideal for
    /// CI, unit tests, and `replicant_player --headless-frames`).
    #[must_use]
    pub fn headless() -> Self {
        Self {
            mode: AudioBackendMode::Null {
                sample_rate: 48_000,
            },
            config: AudioEngineConfig::default(),
        }
    }

    /// Creates a deterministic offline [`AudioPlugin`] backed by `OfflineBackend`.
    #[must_use]
    pub fn offline(sample_rate: u32) -> Self {
        Self {
            mode: AudioBackendMode::Offline { sample_rate },
            config: AudioEngineConfig::default(),
        }
    }
}

impl Plugin for AudioPlugin {
    fn build(&self, app: &mut App) {
        app.add_event::<AudioEvent>()
            .init_resource::<AudioWorldSettings>();

        if !app.world().contains_resource::<AudioSystem>() {
            match AudioSystem::new(self.mode, self.config.clone()) {
                Ok(sys) => {
                    app.insert_resource(sys);
                }
                Err(err) => {
                    app.record_error(AppError::custom(format!(
                        "failed to initialize AudioSystem: {err}"
                    )));
                    return;
                }
            }
        }

        if let Some(server) = app.world_mut().resource_mut::<AssetServer>() {
            server.register_loader(AudioClipAssetLoader::default());
            server.register_loader(AudioStreamAssetLoader::default());
            server.register_loader(SoundCueAssetLoader::default());
        }

        app.add_systems(
            ScheduleLabel::PreUpdate,
            audio_poll_feedback_system.after(PreUpdateSet::IoPoll),
        )
        .add_systems(
            ScheduleLabel::PostUpdate,
            (audio_scene_events_system, audio_sync_system, audio_debug_draw_system)
                .chain()
                .after(PostUpdateSet::TransformPropagate),
        );
    }

    fn finish(&self, app: &mut App) -> Result<(), AppError> {
        // Register loader again in `finish` in case `AudioPlugin` was added before `AssetPlugin`.
        if let Some(server) = app.world_mut().resource_mut::<AssetServer>() {
            server.register_loader(AudioClipAssetLoader::default());
            server.register_loader(AudioStreamAssetLoader::default());
            server.register_loader(SoundCueAssetLoader::default());
        }

        // Register audio CVars and console commands if `ConsolePlugin` is present.
        if let Some(cvars) = app.world_mut().resource_mut::<CVarRegistry>() {
            cvars.register_with_hook(
                "audio.master_volume",
                1.0_f64,
                "Master audio output gain (>= 0.0).",
                Some(Box::new(|world: &mut World, val: &CVarValue| {
                    if let Some(v) = val.as_float()
                        && let Some(audio) = world.resource_mut::<AudioSystem>()
                    {
                        let _ = audio.set_master_volume(v.max(0.0) as f32);
                    }
                })),
            );
            cvars.register_with_hook(
                "audio.mute",
                false,
                "Mute master audio output.",
                Some(Box::new(|world: &mut World, val: &CVarValue| {
                    if let Some(m) = val.as_bool()
                        && let Some(audio) = world.resource_mut::<AudioSystem>()
                    {
                        let _ = audio.set_muted(m);
                    }
                })),
            );
            cvars.register_with_hook(
                "audio.debug_draw",
                false,
                "Draw 2D/3D spatial audio attenuation and listener gizmos.",
                Some(Box::new(|world: &mut World, val: &CVarValue| {
                    if let Some(enabled) = val.as_bool()
                        && let Some(audio) = world.resource_mut::<AudioSystem>()
                    {
                        audio.debug_draw_enabled = enabled;
                    }
                })),
            );
        }

        if let Some(cmds) = app.world_mut().resource_mut::<CommandRegistry>() {
            cmds.register(
                "audio.stats",
                "Prints audio device info, clock, and voice/resource diagnostics.",
                "audio.stats",
                |world, _args, out| {
                    let Some(audio) = world.resource::<AudioSystem>() else {
                        return Err("AudioSystem is not registered".to_string());
                    };
                    let info = audio.device_info();
                    let stats = audio.stats();
                    let clock = audio.clock();
                    out.info(format!(
                        "device='{}' rate={}Hz ch={} fmt={:?} | phys={} virt={} | mixer_frames={} out_frames={} | submitted={} resolved={} rejected={} finished={} dropped_plays={}",
                        info.device_name,
                        info.sample_rate,
                        info.channels,
                        info.sample_format,
                        audio.active_physical_voices(),
                        audio.active_virtual_voices(),
                        clock.mixer_frames,
                        clock.output_frames,
                        stats.total_requests_submitted,
                        stats.total_requests_resolved,
                        stats.total_requests_rejected,
                        stats.total_voices_finished,
                        stats.dropped_play_commands,
                    ));
                    Ok(())
                },
            );
            cmds.register(
                "audio.stop_all",
                "Stops all active gameplay audio voices.",
                "audio.stop_all",
                |world, _args, out| {
                    let Some(audio) = world.resource_mut::<AudioSystem>() else {
                        return Err("AudioSystem is not registered".to_string());
                    };
                    audio.stop_all_gameplay();
                    out.info("Stopped all gameplay audio.");
                    Ok(())
                },
            );
        }

        Ok(())
    }

    fn cleanup(&self, world: &mut World) -> Result<(), AppError> {
        if let Some(audio) = world.resource_mut::<AudioSystem>() {
            audio.shutdown();
        }
        Ok(())
    }
}

/// Exclusive `PreUpdate` system draining RT feedback, acknowledging voice slots, publishing
/// [`AudioEvent`]s, and forwarding script audio events to [`ScriptHost`].
pub fn audio_poll_feedback_system(world: &mut World) {
    let dt_secs = world.resource::<Time>().map_or(1.0 / 60.0, Time::delta_secs);

    let mut events = Vec::new();
    let mut script_events = Vec::new();

    if let Some(audio) = world.resource_mut::<AudioSystem>() {
        audio.poll_feedback(dt_secs as f64, &mut events, &mut script_events);
    } else {
        return;
    }

    if !events.is_empty()
        && let Some(bus) = world.resource_mut::<Events<AudioEvent>>()
    {
        for ev in events {
            bus.send(ev);
        }
    }

    if !script_events.is_empty()
        && let Some(host) = world.resource_mut::<ScriptHost>()
    {
        forward_script_audio_events(host, &script_events);
    }
}

/// Consumes [`SceneEvent`]s via Cerberus [`EventReader`] and updates scene audio groups.
pub fn audio_scene_events_system(
    mut reader: EventReader<SceneEvent>,
    mut audio: ResMut<AudioSystem>,
) {
    for ev in reader.read() {
        match *ev {
            SceneEvent::Loaded { id, .. } | SceneEvent::Activated { id } => {
                let _ = audio.ensure_scene_group(id);
                audio.set_scene_group_paused(id, false);
            }
            SceneEvent::Paused { id } => {
                audio.set_scene_group_paused(id, true);
            }
            SceneEvent::Unloaded { id, .. } => {
                audio.stop_scene_group(id);
            }
            _ => {}
        }
    }
}

/// Exclusive `PostUpdate` system synchronizing Play-In-Editor lifecycle, asset hot-reloads,
/// pending script plays, and dirty-tracked [`crate::audio::AudioSource`]s.
pub fn audio_sync_system(world: &mut World) {
    let dt_secs = world
        .resource::<Time>()
        .map_or(1.0 / 60.0, |t| t.delta_secs() as f32);

    let Some(mut audio) = world.remove_resource::<AudioSystem>() else {
        return;
    };
    audio.sync_world(world, dt_secs, &[]);
    world.insert_resource(audio);
}

/// Renders spatial attenuation gizmos (`ref_distance` green, `max_distance` orange) and
/// active [`AudioListener`] orientation via [`DebugDraw`] when `audio.debug_draw` is enabled.
pub fn audio_debug_draw_system(world: &mut World) {
    let enabled = world
        .resource::<AudioSystem>()
        .is_some_and(|a| a.debug_draw_enabled);
    if !enabled || !world.contains_resource::<DebugDraw>() {
        return;
    }

    let units_per_meter = world
        .resource::<AudioWorldSettings>()
        .copied()
        .unwrap_or_default()
        .sanitized()
        .units_per_meter;

    let mut circles_2d: Vec<(Vec3, f32, Color)> = Vec::new();
    let mut spheres_3d: Vec<(Vec3, f32, Color)> = Vec::new();
    let mut arrows: Vec<(Vec3, Vec3, Color)> = Vec::new();

    for combo in world.combos() {
        if combo.entities.is_empty() {
            continue;
        }
        if world.combo_has::<AudioSource>(combo.combo_id) {
            for &entity in &combo.entities {
                let Some(src) = world.get::<AudioSource>(entity) else {
                    continue;
                };
                let pos = world
                    .get::<GlobalTransform>(entity)
                    .map_or(Vec3::ZERO, GlobalTransform::translation);
                match src.spatial {
                    SpatialMode::NonSpatial => {}
                    SpatialMode::Spatial2d(s) => {
                        circles_2d.push((pos, s.ref_distance * units_per_meter, Color::GREEN));
                        circles_2d.push((
                            pos,
                            s.max_distance * units_per_meter,
                            Color::rgba(255, 153, 25, 255),
                        ));
                    }
                    SpatialMode::Spatial3d(s) => {
                        spheres_3d.push((pos, s.ref_distance * units_per_meter, Color::GREEN));
                        spheres_3d.push((
                            pos,
                            s.max_distance * units_per_meter,
                            Color::rgba(255, 153, 25, 255),
                        ));
                    }
                }
            }
        }
        if world.combo_has::<AudioListener>(combo.combo_id) {
            for &entity in &combo.entities {
                let Some(listener) = world.get::<AudioListener>(entity) else {
                    continue;
                };
                if !listener.enabled {
                    continue;
                }
                let tf = world
                    .get::<GlobalTransform>(entity)
                    .copied()
                    .unwrap_or(GlobalTransform::IDENTITY);
                let pos = tf.translation();
                let mat = tf.to_mat4();
                let fwd = (-mat.z_axis.truncate()).normalize_or(Vec3::NEG_Z);
                let right = mat.x_axis.truncate().normalize_or(Vec3::X);
                arrows.push((pos, pos + fwd * (1.5 * units_per_meter), Color::CYAN));
                arrows.push((pos, pos + right * (1.0 * units_per_meter), Color::YELLOW));
            }
        }
    }

    if let Some(dd) = world.resource_mut::<DebugDraw>() {
        for (center, radius, color) in circles_2d {
            dd.circle(center, Vec3::Z, radius, color);
        }
        for (center, radius, color) in spheres_3d {
            dd.sphere(center, radius, color);
        }
        for (start, end, color) in arrows {
            dd.arrow(start, end, color);
        }
    }
}
