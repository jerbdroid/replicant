//! 2D rendering plugins:
//! - [`Sprite2dPlugin`]: registers [`TextureAtlasLoader`], `Frame2dDraw`, `Frame2dStaging`,
//!   `SpriteExtractionStats`, viewport sync, parallel sprite extraction, and GPU upload.
//! - [`Render2dPlugin`]: lightweight standalone 2D `RenderGraph` viewport submitter that
//!   replaces [`ViewportRenderPlugin`](crate::plugins::ViewportRenderPlugin) for 2D games
//!   while composing cleanly with [`DebugDrawPlugin`](crate::plugins::DebugDrawPlugin) and
//!   [`TextPlugin`](crate::plugins::TextPlugin).

use cerberus::ecs::World;
use cerberus::scheduler::{NonSendMut, Res, ResMut};
use replicant_app::{App, AppError, IntoSystemConfigs, Plugin, PreUpdateSet, RenderSet, ScheduleLabel};
use replicant_assets::AssetServer;
use replicant_gfx::{
    Frame2dDraw, FrameDebugDraw, FrameOverlay, GraphicsEngine, LoadOp, RhiError, Sprite2dRenderer,
    SurfaceFrameStatus, TextureFormat, ViewportSurface, record_2d_pass, record_debug_draw_pass,
    record_overlay_pass,
};
use replicant_platform::WindowEvent;

use crate::plugins::render::{RenderCorePlugin, ViewportScale, track_viewport_scale_system};
use crate::runtime::FrameControl;
use crate::scene::{
    Frame2dStaging, SpriteExtractionStats, TextureAtlasLoader, clear_frame_2d_system,
    extract_sprites_2d_system, sync_camera_2d_viewport_system,
};

/// Main-thread GPU state owned by [`Sprite2dPlugin`] when a [`GraphicsEngine`] is present.
pub struct Sprite2dGpuState {
    renderer: Sprite2dRenderer,
}

impl Sprite2dGpuState {
    fn new(engine: &mut GraphicsEngine, target_format: TextureFormat) -> Result<Self, RhiError> {
        Ok(Self {
            renderer: Sprite2dRenderer::new(engine, target_format)?,
        })
    }

    fn retire(self, engine: &mut GraphicsEngine) -> Result<(), RhiError> {
        self.renderer.retire(engine)
    }
}

/// Main-thread system that stamps bindless sampler indices for each extracted sprite's
/// [`replicant_gfx::SpriteFilter`], uploads the frame's sprite instances into
/// [`Sprite2dRenderer`], and emits draw packets into [`Frame2dDraw`] during `RenderSet::Upload`.
pub fn upload_sprites_2d_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut gpu: NonSendMut<Sprite2dGpuState>,
    mut staging: ResMut<Frame2dStaging>,
    mut frame_2d: ResMut<Frame2dDraw>,
) -> Result<(), RhiError> {
    if !staging.has_active_camera {
        return Ok(());
    }
    frame_2d.clear_color = staging.clear_color;
    if staging.instances.is_empty() || staging.batches.is_empty() {
        return Ok(());
    }

    let nearest = gpu.renderer.nearest_sampler_bindless().raw();
    let linear = gpu.renderer.linear_sampler_bindless().raw();
    let staging_ref = &mut *staging;
    for (inst, meta) in staging_ref
        .instances
        .iter_mut()
        .zip(staging_ref.extracted.iter())
    {
        inst.sampler_idx = match meta.filter {
            replicant_gfx::SpriteFilter::Nearest => nearest,
            replicant_gfx::SpriteFilter::Linear => linear,
        };
    }

    gpu.renderer.upload_and_emit(
        &mut engine,
        staging_ref.view_proj,
        &staging_ref.instances,
        &staging_ref.batches,
        &mut frame_2d,
    )
}

/// Main-thread standalone 2D viewport submitter that renders [`Frame2dDraw`],
/// [`FrameDebugDraw`], and [`FrameOverlay`] onto the primary [`ViewportSurface`].
pub fn render_2d_viewport_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut viewport: NonSendMut<ViewportSurface>,
    frame_2d: Res<Frame2dDraw>,
    debug_draw: Res<FrameDebugDraw>,
    overlay: Res<FrameOverlay>,
    mut frame: ResMut<FrameControl>,
) -> Result<(), RhiError> {
    if !frame.should_continue() {
        return Ok(());
    }
    let clear_color = frame_2d.clear_color;
    let status = engine.render_to_viewport(&mut viewport, |graph, backbuffer, dimensions| {
        record_2d_pass(
            graph,
            backbuffer,
            dimensions,
            &frame_2d,
            LoadOp::Clear(clear_color),
        );
        record_debug_draw_pass(graph, backbuffer, None, dimensions, &debug_draw);
        record_overlay_pass(graph, backbuffer, dimensions, &overlay);
    })?;
    frame.last_frame_status = Some(status);
    if let SurfaceFrameStatus::Presented { frame_number } = status {
        frame.frame_number = frame_number;
        frame.presented_frames += 1;
    }
    Ok(())
}

/// Core 2D sprite extraction, atlas loading, and GPU upload plugin.
///
/// Works in headless CPU tests (without `GraphicsEngine`), headless GPU tests, and
/// full windowed apps paired with [`Render2dPlugin`].
#[derive(Debug, Clone)]
pub struct Sprite2dPlugin {
    /// Target color format used when running headless with a GPU but no [`ViewportSurface`].
    pub headless_target_format: TextureFormat,
}

impl Default for Sprite2dPlugin {
    fn default() -> Self {
        Self {
            headless_target_format: TextureFormat::Rgba8Unorm,
        }
    }
}

impl Plugin for Sprite2dPlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<ViewportScale>() {
            app.init_resource::<ViewportScale>();
        }
        if !app.world().contains_resource::<Frame2dDraw>() {
            app.init_resource::<Frame2dDraw>();
        }
        if !app.world().contains_resource::<Frame2dStaging>() {
            app.init_resource::<Frame2dStaging>();
        }
        if !app.world().contains_resource::<SpriteExtractionStats>() {
            app.init_resource::<SpriteExtractionStats>();
        }
        if let Some(server) = app.world_mut().resource_mut::<AssetServer>() {
            server.register_loader(TextureAtlasLoader);
        }
    }

    fn finish(&self, app: &mut App) -> Result<(), AppError> {
        if !app.is_plugin_added::<RenderCorePlugin>()
            && app
                .world()
                .contains_resource::<cerberus::events::Events<WindowEvent>>()
        {
            app.add_systems(
                ScheduleLabel::PreUpdate,
                (track_viewport_scale_system, sync_camera_2d_viewport_system)
                    .chain()
                    .in_set(PreUpdateSet::WindowEvents),
            );
        } else {
            app.add_systems(
                ScheduleLabel::PreUpdate,
                sync_camera_2d_viewport_system.after(PreUpdateSet::WindowEvents),
            );
        }

        let surface_info = app
            .world()
            .non_send_resource::<ViewportSurface>()
            .map(|vp| (vp.format(), vp.dimensions()));

        if let Some((_, dims)) = surface_info
            && let Some(scale) = app.world_mut().resource_mut::<ViewportScale>()
            && dims.0 > 0
            && dims.1 > 0
        {
            scale.viewport_physical = dims;
        }

        app.add_systems(
            ScheduleLabel::Render,
            (
                clear_frame_2d_system.in_set(RenderSet::Clear),
                extract_sprites_2d_system.in_set(RenderSet::Extract),
            ),
        );

        let has_engine = app
            .world()
            .non_send_resource::<GraphicsEngine>()
            .is_some();

        if has_engine {
            let target_format = surface_info
                .map(|(fmt, _)| fmt)
                .unwrap_or(self.headless_target_format);

            let gpu_state = {
                let engine = app
                    .world_mut()
                    .non_send_resource_mut::<GraphicsEngine>()
                    .expect("checked above");
                Sprite2dGpuState::new(engine, target_format)
                    .map_err(|e| AppError::custom(e.to_string()))?
            };

            app.insert_non_send_resource(gpu_state).add_systems(
                ScheduleLabel::Render,
                upload_sprites_2d_system.in_set(RenderSet::Upload),
            );
        }

        Ok(())
    }

    fn cleanup(&self, world: &mut World) -> Result<(), AppError> {
        let gpu = world.remove_non_send_resource::<Sprite2dGpuState>();
        if let (Some(state), Some(engine)) =
            (gpu, world.non_send_resource_mut::<GraphicsEngine>())
        {
            let _ = state.retire(engine);
        }
        Ok(())
    }
}

/// Standalone 2D viewport submitter plugin.
///
/// Swap in for [`ViewportRenderPlugin`](crate::plugins::ViewportRenderPlugin) when building
/// a 2D game:
/// ```ignore
/// App::new().add_plugins(
///     DefaultPlugins
///         .disable::<ViewportRenderPlugin>()
///         .add(Sprite2dPlugin::default())
///         .add(Render2dPlugin::default()),
/// )
/// ```
#[derive(Debug, Clone, Default)]
pub struct Render2dPlugin;

impl Plugin for Render2dPlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<Frame2dDraw>() {
            app.init_resource::<Frame2dDraw>();
        }
        if !app.world().contains_resource::<FrameDebugDraw>() {
            app.init_resource::<FrameDebugDraw>();
        }
        if !app.world().contains_resource::<FrameOverlay>() {
            app.init_resource::<FrameOverlay>();
        }
    }

    fn finish(&self, app: &mut App) -> Result<(), AppError> {
        if app
            .world()
            .non_send_resource::<ViewportSurface>()
            .is_some()
        {
            app.add_systems(
                ScheduleLabel::Render,
                render_2d_viewport_system
                    .in_set(RenderSet::Submit)
                    .weight(500),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use glam::Vec2;
    use replicant_app::{App, PluginGroup, ScheduleLabel};
    use replicant_gfx::{Color, GraphicsConfig, GraphicsEngine};

    use super::*;
    use crate::plugins::{
        DefaultPlugins, GraphicsPlugin, TaskPoolPlugin, ViewportRenderPlugin, WindowPlugin,
    };
    use crate::scene::{Camera2d, SortOrder2d, SortingLayer, Sprite, Transform, spawn_spatial};

    #[test]
    fn sprite_2d_plugin_boots_extracts_uploads_and_retires_cleanly_on_headless_gpu() {
        if GraphicsEngine::new(GraphicsConfig {
            application_name: "probe".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        })
        .is_err()
        {
            return;
        }

        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(WindowPlugin::disabled())
                .set(GraphicsPlugin::headless(GraphicsConfig {
                    application_name: "replicant_sprite_2d_plugin_test".to_string(),
                    enable_validation: false,
                    ..GraphicsConfig::default()
                }))
                .disable::<ViewportRenderPlugin>()
                .add(Sprite2dPlugin::default())
                .add(Render2dPlugin),
        );

        app.add_systems(ScheduleLabel::Startup, |world: &mut World| {
            let cam = spawn_spatial(world, Transform::IDENTITY);
            world
                .add_component(cam, Camera2d::pixel_perfect(16.0, 2.0))
                .unwrap();

            let s = spawn_spatial(world, Transform::from_xyz(0.0, 0.0, 0.0));
            world
                .add_component(s, Sprite::solid(Vec2::new(2.0, 2.0), Color::GREEN))
                .unwrap();
            world
                .add_component(s, SortOrder2d::y_sorted(SortingLayer::ENTITIES, 0))
                .unwrap();
        });

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();
        built.update_with_delta(Duration::from_millis(16)).unwrap();

        let frame_2d = built.world().resource::<Frame2dDraw>().unwrap();
        assert_eq!(frame_2d.len(), 1);
        let stats = *built.world().resource::<SpriteExtractionStats>().unwrap();
        assert_eq!(stats.submitted_sprites, 1);
        assert_eq!(stats.batch_count, 1);

        built.update_with_delta(Duration::from_millis(16)).unwrap();
        built.shutdown().unwrap();
    }
}
