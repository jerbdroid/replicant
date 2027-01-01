//! Audio engine plugin ([`AudioPlugin`]) wiring `replicant_audio` into Cerberus schedules,
//! `AssetServer`, `ConsolePlugin` CVars/commands, and bounded shutdown.

use std::collections::HashMap;

use cerberus::ecs::{Entity, World};
use cerberus::events::{EventReader, Events};
use cerberus::scheduler::ResMut;
use glam::{Vec2, Vec3};
use replicant_app::{
    App, AppError, IntoSystemConfigs, Plugin, PostUpdateSet, PreUpdateSet, ScheduleLabel, Time,
};
use replicant_assets::AssetServer;
use replicant_audio::{
    AudioBusId, AudioEngineConfig, AudioWorldSettings, SpatialMode, SpatialSourceState, VoiceParams,
};
use replicant_gfx::Color;
use replicant_scripting::ScriptHost;

use crate::audio::{
    AudioBackendMode, AudioClipAsset, AudioClipAssetLoader, AudioEvent, AudioListener, AudioSource,
    AudioStreamAssetLoader, AudioSystem, SoundCueAsset, SoundCueAssetLoader,
    forward_script_audio_events,
};
use crate::console::{CVarRegistry, CVarValue, CommandRegistry};
use crate::plugins::debug_draw::DebugDraw;
use crate::plugins::ViewportScale;
use crate::scene::scene_2d::prefer_active_camera_2d;
use crate::scene::{
    Camera2d, EditorVisibilityFilter, GlobalTransform, SceneEvent, SceneId, SceneMember,
    SvgAnimEventQueue, camera_is_visible, entity_visible_to_view,
};

/// Optional resource mapping semantic SVG animation event names (e.g. `"footstep"`) to
/// audio clip or `.rcue.ron` cue paths (e.g. `"audio/footstep.rcue.ron"`).
///
/// Events named `"audio"` (with path in `payload`) or `"audio:<path>"` / `"sfx:<path>"`
/// are also bridged automatically without needing an entry in this map.
#[derive(Debug, Default, Clone)]
pub struct AudioAnimEventMap {
    pub event_to_asset: HashMap<String, String>,
}

impl AudioAnimEventMap {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bind(&mut self, event_name: impl Into<String>, asset_path: impl Into<String>) -> &mut Self {
        self.event_to_asset
            .insert(event_name.into(), asset_path.into());
        self
    }
}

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
            .init_resource::<AudioWorldSettings>()
            .init_resource::<AudioAnimEventMap>();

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
            (
                audio_scene_events_system,
                audio_svg_anim_event_bridge_system,
                audio_sync_system,
                audio_debug_draw_system,
            )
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

/// Bridges [`SvgAnimEventQueue`] animation events to [`SoundCueAsset`] / [`AudioClipAsset`]
/// playback (Phase 6).
///
/// Triggers audio for events matching:
/// - `event.name` present in [`AudioAnimEventMap`]
/// - `event.name == "audio"` or `"sfx"` with asset path in `event.payload`
/// - `event.name` prefixed with `"audio:"` or `"sfx:"`
pub fn audio_svg_anim_event_bridge_system(world: &mut World) {
    let triggered: Vec<(cerberus::ecs::Entity, String)> = {
        let Some(queue) = world.resource::<SvgAnimEventQueue>() else {
            return;
        };
        if queue.events.is_empty() {
            return;
        }
        let map = world.resource::<AudioAnimEventMap>();
        let mut out = Vec::new();
        for dispatched in &queue.events {
            let name = dispatched.event.name.as_str();
            let resolved_path = if let Some(mapped) = map.and_then(|m| m.event_to_asset.get(name)) {
                Some(mapped.clone())
            } else if let Some(rest) = name.strip_prefix("audio:").or_else(|| name.strip_prefix("sfx:")) {
                if !rest.is_empty() {
                    Some(rest.to_string())
                } else {
                    dispatched.event.payload.clone()
                }
            } else if matches!(name, "audio" | "sfx") {
                dispatched.event.payload.clone()
            } else {
                None
            };
            if let Some(path) = resolved_path
                && !path.is_empty()
            {
                out.push((dispatched.entity, path));
            }
        }
        out
    };

    if triggered.is_empty() {
        return;
    }

    let Some(mut audio) = world.remove_resource::<AudioSystem>() else {
        return;
    };
    if let Some(server) = world.resource::<AssetServer>() {
        for (entity, path) in triggered {
            let scene_id = world
                .get::<SceneMember>(entity)
                .map_or(SceneId::PERSISTENT, |m| m.scene);
            let Ok(group) = audio.ensure_scene_group(scene_id) else {
                continue;
            };
            let lower = path.to_ascii_lowercase();
            if lower.ends_with(".rcue.ron") || lower.ends_with(".rcue") {
                if let Ok(handle) = server.load_str::<SoundCueAsset>(&path) {
                    let _ = audio.play_cue_handle(
                        server,
                        &handle,
                        group,
                        SpatialSourceState::default(),
                        128,
                    );
                }
            } else if let Ok(handle) = server.load_str::<AudioClipAsset>(&path) {
                let _ = audio.play_clip_handle(
                    server,
                    &handle,
                    group,
                    AudioBusId::SFX,
                    VoiceParams::default(),
                    false,
                    128,
                );
            }
        }
    }
    world.insert_resource(audio);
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

fn find_active_camera_2d_in_world(world: &World) -> Option<(Entity, Camera2d, GlobalTransform)> {
    let mut active_cam: Option<(Entity, Camera2d, GlobalTransform)> = None;
    for combo in world.combos() {
        if combo.entities.is_empty()
            || !world.combo_has::<Camera2d>(combo.combo_id)
            || !world.combo_has::<GlobalTransform>(combo.combo_id)
        {
            continue;
        }
        for &entity in &combo.entities {
            let Some(cam) = world.get::<Camera2d>(entity) else {
                continue;
            };
            let member = world.get::<SceneMember>(entity);
            if !cam.active || !camera_is_visible(member) {
                continue;
            }
            let Some(tf) = world.get::<GlobalTransform>(entity) else {
                continue;
            };
            let current = active_cam.as_ref().map(|(e, c, _)| (*e, c));
            if prefer_active_camera_2d(current, (entity, cam)) {
                active_cam = Some((entity, cam.clone(), *tf));
            }
        }
    }
    active_cam
}

fn draw_diamond_2d(dd: &mut DebugDraw, center: Vec2, half: f32, color: Color) {
    let top = center + Vec2::new(0.0, -half);
    let right = center + Vec2::new(half, 0.0);
    let bottom = center + Vec2::new(0.0, half);
    let left = center + Vec2::new(-half, 0.0);
    dd.line_2d(top, right, color);
    dd.line_2d(right, bottom, color);
    dd.line_2d(bottom, left, color);
    dd.line_2d(left, top, color);
}

/// Renders spatial attenuation gizmos (`ref_distance` green, `max_distance` orange),
/// non-spatial source markers, and active [`AudioListener`] orientation via [`DebugDraw`]
/// when `audio.debug_draw` is enabled.
///
/// When an active [`Camera2d`] is present (2D viewport / 2D game), gizmos are projected
/// into logical screen space (`DebugSpace::Screen`) so they render without a 3D `Camera`.
/// Otherwise, gizmos are emitted in 3D world space (`DebugSpace::World`).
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

    let active_cam_2d = find_active_camera_2d_in_world(world);
    let inv_dpi = 1.0
        / world
            .resource::<ViewportScale>()
            .map_or(1.0, |s| s.scale_factor.max(0.001));
    let vis_filter = world.resource::<EditorVisibilityFilter>().cloned();

    let max_color = Color::rgba(255, 153, 25, 255);
    let non_spatial_color = Color::rgba(255, 153, 25, 220);

    let mut markers_2d: Vec<(Vec2, f32, Color)> = Vec::new();
    let mut circles_screen: Vec<(Vec2, f32, Color)> = Vec::new();
    let mut lines_screen: Vec<(Vec2, Vec2, Color)> = Vec::new();

    let mut circles_3d_flat: Vec<(Vec3, f32, Color)> = Vec::new();
    let mut spheres_3d: Vec<(Vec3, f32, Color)> = Vec::new();
    let mut arrows_3d: Vec<(Vec3, Vec3, Color)> = Vec::new();

    for combo in world.combos() {
        if combo.entities.is_empty() {
            continue;
        }
        if world.combo_has::<AudioSource>(combo.combo_id) {
            for &entity in &combo.entities {
                let Some(src) = world.get::<AudioSource>(entity) else {
                    continue;
                };
                let member = world.get::<SceneMember>(entity);
                if let Some((_, ref cam, _)) = active_cam_2d
                    && !entity_visible_to_view(entity, member, cam.render_layers, vis_filter.as_ref())
                {
                    continue;
                }
                let pos = world
                    .get::<GlobalTransform>(entity)
                    .map_or(Vec3::ZERO, GlobalTransform::translation);

                if let Some((_, ref cam, ref cam_tf)) = active_cam_2d {
                    let logical_ppu = cam.effective_ppu() * inv_dpi;
                    let center = cam.world_to_screen(cam_tf, pos.truncate()) * inv_dpi;
                    match src.spatial {
                        SpatialMode::NonSpatial => {
                            markers_2d.push((center, 6.0, non_spatial_color));
                            circles_screen.push((center, 10.0, non_spatial_color));
                        }
                        SpatialMode::Spatial2d(s) => {
                            markers_2d.push((center, 5.0, Color::GREEN));
                            circles_screen.push((
                                center,
                                s.ref_distance * units_per_meter * logical_ppu,
                                Color::GREEN,
                            ));
                            circles_screen.push((
                                center,
                                s.max_distance * units_per_meter * logical_ppu,
                                max_color,
                            ));
                        }
                        SpatialMode::Spatial3d(s) => {
                            markers_2d.push((center, 5.0, Color::GREEN));
                            circles_screen.push((
                                center,
                                s.ref_distance * units_per_meter * logical_ppu,
                                Color::GREEN,
                            ));
                            circles_screen.push((
                                center,
                                s.max_distance * units_per_meter * logical_ppu,
                                max_color,
                            ));
                        }
                    }
                } else {
                    match src.spatial {
                        SpatialMode::NonSpatial => {
                            spheres_3d.push((pos, 0.15 * units_per_meter, non_spatial_color));
                        }
                        SpatialMode::Spatial2d(s) => {
                            circles_3d_flat.push((pos, s.ref_distance * units_per_meter, Color::GREEN));
                            circles_3d_flat.push((pos, s.max_distance * units_per_meter, max_color));
                        }
                        SpatialMode::Spatial3d(s) => {
                            spheres_3d.push((pos, s.ref_distance * units_per_meter, Color::GREEN));
                            spheres_3d.push((pos, s.max_distance * units_per_meter, max_color));
                        }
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
                let member = world.get::<SceneMember>(entity);
                if let Some((_, ref cam, _)) = active_cam_2d
                    && !entity_visible_to_view(entity, member, cam.render_layers, vis_filter.as_ref())
                {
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

                if let Some((_, ref cam, ref cam_tf)) = active_cam_2d {
                    let project = |p: Vec2| cam.world_to_screen(cam_tf, p) * inv_dpi;
                    let center = project(pos.truncate());
                    markers_2d.push((center, 6.0, Color::CYAN));
                    let fwd_end = project((pos + fwd * (1.5 * units_per_meter)).truncate());
                    if (fwd_end - center).length() > 1.0 {
                        lines_screen.push((center, fwd_end, Color::CYAN));
                    }
                    let right_end = project((pos + right * (1.0 * units_per_meter)).truncate());
                    if (right_end - center).length() > 1.0 {
                        lines_screen.push((center, right_end, Color::YELLOW));
                    }
                } else {
                    arrows_3d.push((pos, pos + fwd * (1.5 * units_per_meter), Color::CYAN));
                    arrows_3d.push((pos, pos + right * (1.0 * units_per_meter), Color::YELLOW));
                }
            }
        }
    }

    if let Some(dd) = world.resource_mut::<DebugDraw>() {
        for (center, half, color) in markers_2d {
            draw_diamond_2d(dd, center, half, color);
        }
        for (center, radius, color) in circles_screen {
            if radius > 1.0 {
                dd.circle_2d(center, radius, color);
            }
        }
        for (start, end, color) in lines_screen {
            dd.line_2d(start, end, color);
        }
        for (center, radius, color) in circles_3d_flat {
            dd.circle(center, Vec3::Z, radius, color);
        }
        for (center, radius, color) in spheres_3d {
            dd.sphere(center, radius, color);
        }
        for (start, end, color) in arrows_3d {
            dd.arrow(start, end, color);
        }
    }
}
