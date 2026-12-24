//! Main-thread host bridging Replicant's [`BuiltApp`] into GPUI's event loop.

pub mod viewport_sink;

use std::sync::Arc;

use cerberus::ecs::World;
use cerberus::scheduler::{NonSendMut, Res, ResMut};
use glam::Vec2;
use gpui::RenderImage;
use replicant::gfx::{
    CompiledFrameDrawLists, DEFAULT_VIEWPORT_DRAW_PHASES, Frame2dDraw, FrameDebugDraw,
    FrameOverlay, GraphicsConfig, GraphicsEngine, ResourceState, RhiError, TextureFormat, ViewId,
    ViewportDrawConfig, record_2d_pass, record_debug_draw_pass, record_overlay_pass,
    record_viewport_draw_lists_pass_with_depth,
};
use replicant::{
    App, AppError, BuiltApp, Camera2d, Color, DebugDrawPlugin, DefaultPlugins, FrameControl,
    GraphicsPlugin, IntoSystemConfigs, Name, Plugin, PluginGroup, RenderSet, ScheduleLabel,
    SortOrder2d, SortingLayer, Sprite, Sprite2dPlugin, Transform, Transient,
    ViewportRenderPlugin, ViewportScale, WindowPlugin, record_2d_viewport_graph, spawn_spatial,
};

use crate::viewport::{
    EditorCamera2d, EditorCamera2dTag, ViewportMode, draw_editor_2d_grid_system,
    sync_editor_camera_2d_system,
};
use viewport_sink::{ReadbackFrameSink, ViewportFrameSink};

/// Configuration for launching an [`EngineHost`].
#[derive(Debug, Clone)]
pub struct EditorConfig {
    pub title: String,
    pub initial_viewport_size: (u32, u32),
    pub initial_mode: ViewportMode,
    pub graphics: GraphicsConfig,
    /// When `true` (default), spawns a small demo 2D scene if the world has no `Sprite`s yet.
    pub spawn_demo_scene: bool,
}

impl Default for EditorConfig {
    fn default() -> Self {
        Self {
            title: "Replicant Editor".to_string(),
            initial_viewport_size: (960, 600),
            initial_mode: ViewportMode::Mode2D,
            graphics: GraphicsConfig::default(),
            spawn_demo_scene: true,
        }
    }
}

/// Non-send ECS resource owning the offscreen [`ReadbackFrameSink`] and desired physical size.
struct EditorViewportState {
    sink: ReadbackFrameSink,
    desired_size: (u32, u32),
    latest_image: Option<Arc<RenderImage>>,
}

/// Plugin registered by [`EngineHost`] to wire offscreen 2D/3D viewport rendering and
/// editor camera/grid systems into Replicant's schedules.
struct EditorHostPlugin {
    initial_size: (u32, u32),
    initial_mode: ViewportMode,
    target_format: TextureFormat,
}

impl Plugin for EditorHostPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(self.initial_mode)
            .init_resource::<EditorCamera2d>()
            .insert_non_send_resource(EditorViewportState {
                sink: ReadbackFrameSink::new(self.target_format),
                desired_size: self.initial_size,
                latest_image: None,
            })
            .add_systems(
                ScheduleLabel::Update,
                (sync_editor_camera_2d_system, draw_editor_2d_grid_system),
            )
            .add_systems(
                ScheduleLabel::Render,
                render_editor_offscreen_viewport_system
                    .in_set(RenderSet::Submit)
                    .weight(500),
            );
    }

    fn cleanup(&self, world: &mut World) -> Result<(), AppError> {
        let vp_state = world.remove_non_send_resource::<EditorViewportState>();
        if let (Some(mut state), Some(engine)) =
            (vp_state, world.non_send_resource_mut::<GraphicsEngine>())
        {
            let _ = state.sink.retire(engine);
        }
        Ok(())
    }
}

/// Main-thread `RenderSet::Submit` system that renders either the 2D or 3D graph into
/// the offscreen [`ReadbackFrameSink`] and polls the newest completed [`RenderImage`].
fn render_editor_offscreen_viewport_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut vp_state: NonSendMut<EditorViewportState>,
    mode: Res<ViewportMode>,
    compiled: Res<CompiledFrameDrawLists>,
    (frame_2d, debug_draw, overlay): (Res<Frame2dDraw>, Res<FrameDebugDraw>, Res<FrameOverlay>),
    mut frame: ResMut<FrameControl>,
) -> Result<(), RhiError> {
    let (w, h) = vp_state.desired_size;
    if w == 0 || h == 0 {
        return Ok(());
    }

    vp_state.sink.resize(&mut engine, w, h)?;
    let Some(target_tex) = vp_state.sink.target_texture() else {
        return Ok(());
    };
    let target_format = vp_state.sink.target_format();
    let dims = vp_state.sink.dimensions();

    let frame_num = engine.execute_frame(|graph| {
        let target = graph.import_texture(target_tex, ResourceState::Undefined);
        match *mode {
            ViewportMode::Mode2D => {
                record_2d_viewport_graph(
                    graph,
                    target,
                    target_format,
                    dims,
                    &frame_2d,
                    &debug_draw,
                    &overlay,
                );
            }
            ViewportMode::Mode3D => {
                let config = ViewportDrawConfig {
                    view: ViewId(0),
                    clear_color: [0.10, 0.11, 0.14, 1.0],
                    phases: DEFAULT_VIEWPORT_DRAW_PHASES,
                    depth_format: Some(TextureFormat::Depth32Float),
                };
                let depth = record_viewport_draw_lists_pass_with_depth(
                    graph,
                    target,
                    dims,
                    &compiled,
                    &config,
                    !debug_draw.is_empty(),
                );
                record_2d_pass(graph, target, dims, &frame_2d, replicant::rhi::LoadOp::Load);
                record_debug_draw_pass(graph, target, depth, dims, &debug_draw);
                record_overlay_pass(graph, target, dims, &overlay);
            }
        }
        vp_state.sink.record_publish_pass(graph, target);
    })?;

    vp_state.sink.on_frame_submitted(frame_num);
    vp_state.latest_image = vp_state.sink.poll_latest_image(&engine)?;
    frame.frame_number = frame_num;
    frame.presented_frames += 1;
    Ok(())
}

/// Snapshot of lightweight editor stats displayed in the GPUI toolbar.
#[derive(Debug, Clone, Copy, Default)]
pub struct EditorStats {
    pub frame_count: u64,
    pub viewport_size: (u32, u32),
    pub camera_center: Vec2,
    pub camera_zoom: f32,
    pub mode: ViewportMode,
}

/// Owns a compiled Replicant [`BuiltApp`] on GPUI's main thread.
pub struct EngineHost {
    app: Option<BuiltApp>,
}

impl EngineHost {
    /// Builds and starts a headless-GPU Replicant [`BuiltApp`] ready to be stepped by GPUI.
    pub fn new(config: EditorConfig) -> Result<Self, AppError> {
        let target_format = TextureFormat::Bgra8Unorm;

        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(WindowPlugin::disabled())
                .set(GraphicsPlugin::headless(config.graphics.clone()))
                .disable::<ViewportRenderPlugin>()
                .add(Sprite2dPlugin {
                    headless_target_format: target_format,
                })
                .add(DebugDrawPlugin::default())
                .add(EditorHostPlugin {
                    initial_size: config.initial_viewport_size,
                    initial_mode: config.initial_mode,
                    target_format,
                }),
        );

        let mut built = app.build()?;
        Self::spawn_editor_camera(&mut built);
        if config.spawn_demo_scene {
            Self::spawn_demo_2d_scene(&mut built);
        }
        built.run_startup()?;

        Ok(Self { app: Some(built) })
    }

    fn spawn_editor_camera(built: &mut BuiltApp) {
        let world = built.world_mut();
        let cam_entity = spawn_spatial(world, Transform::IDENTITY);
        let mut cam = Camera2d::default();
        cam.clear_color = [0.11, 0.12, 0.15, 1.0];
        let _ = world.add_component(cam_entity, cam);
        let _ = world.add_component(cam_entity, EditorCamera2dTag);
        let _ = world.add_component(cam_entity, Transient);
        let _ = world.add_component(cam_entity, Name::new("EditorCamera2D"));
    }

    fn spawn_demo_2d_scene(built: &mut BuiltApp) {
        let world = built.world_mut();
        let demo_sprites = [
            ("Hero", Vec2::new(0.0, 0.0), Vec2::new(1.5, 1.5), Color::rgba(82, 184, 245, 255), 1),
            ("Platform_A", Vec2::new(-3.0, -1.5), Vec2::new(3.0, 0.75), Color::rgba(92, 199, 122, 255), 0),
            ("Platform_B", Vec2::new(3.0, 1.25), Vec2::new(2.5, 0.75), Color::rgba(242, 166, 71, 255), 0),
            ("Marker", Vec2::new(2.0, -1.5), Vec2::new(1.0, 1.0), Color::rgba(235, 89, 115, 255), 2),
        ];

        for (label, pos, size, color, order) in demo_sprites {
            let e = spawn_spatial(world, Transform::from_xyz(pos.x, pos.y, 0.0));
            let _ = world.add_component(e, Name::new(label));
            let _ = world.add_component(e, Sprite::solid(size, color));
            let _ = world.add_component(e, SortOrder2d::new(SortingLayer::default(), order));
        }
    }

    /// Updates the offscreen viewport physical pixel dimensions and DPI scale factor.
    pub fn resize_viewport(&mut self, physical_width: u32, physical_height: u32, scale_factor: f32) {
        let Some(app) = self.app.as_mut() else {
            return;
        };
        let w = physical_width.max(1);
        let h = physical_height.max(1);
        let world = app.world_mut();
        if let Some(state) = world.non_send_resource_mut::<EditorViewportState>() {
            state.desired_size = (w, h);
        }
        if let Some(scale) = world.resource_mut::<ViewportScale>() {
            scale.viewport_physical = (w, h);
            scale.scale_factor = scale_factor.max(0.25);
        }
    }

    /// Advances Replicant by one frame and updates the cached viewport [`RenderImage`].
    pub fn step_frame(&mut self) -> Result<(), AppError> {
        let Some(app) = self.app.as_mut() else {
            return Ok(());
        };
        app.update()
    }

    /// Returns the newest completed GPU viewport frame as a GPUI [`RenderImage`].
    #[must_use]
    pub fn latest_image(&self) -> Option<Arc<RenderImage>> {
        self.app
            .as_ref()?
            .world()
            .non_send_resource::<EditorViewportState>()
            .and_then(|s| s.latest_image.clone())
    }

    /// Returns the active [`ViewportMode`].
    #[must_use]
    pub fn viewport_mode(&self) -> ViewportMode {
        self.app
            .as_ref()
            .and_then(|a| a.world().resource::<ViewportMode>().copied())
            .unwrap_or_default()
    }

    /// Switches the active [`ViewportMode`] (`2D` / `3D`).
    pub fn set_viewport_mode(&mut self, mode: ViewportMode) {
        if let Some(app) = self.app.as_mut()
            && let Some(res) = app.world_mut().resource_mut::<ViewportMode>()
        {
            *res = mode;
        }
    }

    /// Pans the 2D editor camera by a logical pixel delta.
    pub fn pan_2d(&mut self, delta_logical_px: Vec2) {
        if let Some(app) = self.app.as_mut()
            && let Some(cam) = app.world_mut().resource_mut::<EditorCamera2d>()
        {
            cam.pan_pixels(delta_logical_px);
        }
    }

    /// Zooms the 2D editor camera around a logical pixel cursor position.
    pub fn zoom_2d(&mut self, factor: f32, cursor_logical_px: Vec2, viewport_logical_size: Vec2) {
        if let Some(app) = self.app.as_mut()
            && let Some(cam) = app.world_mut().resource_mut::<EditorCamera2d>()
        {
            cam.zoom_at_cursor(factor, cursor_logical_px, viewport_logical_size);
        }
    }

    /// Resets the 2D editor camera to the origin and 1.0x zoom.
    pub fn reset_camera(&mut self) {
        if let Some(app) = self.app.as_mut()
            && let Some(cam) = app.world_mut().resource_mut::<EditorCamera2d>()
        {
            cam.reset();
        }
    }

    /// Toggles the 2D editor grid visibility.
    pub fn toggle_grid(&mut self) {
        if let Some(app) = self.app.as_mut()
            && let Some(cam) = app.world_mut().resource_mut::<EditorCamera2d>()
        {
            cam.show_grid = !cam.show_grid;
        }
    }

    /// Returns whether the 2D grid is currently visible.
    #[must_use]
    pub fn show_grid(&self) -> bool {
        self.app
            .as_ref()
            .and_then(|a| a.world().resource::<EditorCamera2d>())
            .is_some_and(|c| c.show_grid)
    }

    /// Returns lightweight editor telemetry for the UI chrome.
    #[must_use]
    pub fn stats(&self) -> EditorStats {
        let Some(app) = self.app.as_ref() else {
            return EditorStats::default();
        };
        let world = app.world();
        let frame_count = world
            .resource::<FrameControl>()
            .map_or(0, |f| f.presented_frames);
        let viewport_size = world
            .non_send_resource::<EditorViewportState>()
            .map_or((0, 0), |s| s.desired_size);
        let (camera_center, camera_zoom) = world
            .resource::<EditorCamera2d>()
            .map_or((Vec2::ZERO, 1.0), |c| (c.center, c.zoom));
        EditorStats {
            frame_count,
            viewport_size,
            camera_center,
            camera_zoom,
            mode: self.viewport_mode(),
        }
    }

    /// Performs clean engine & GPU teardown. Safe to call multiple times.
    pub fn shutdown(&mut self) {
        if let Some(app) = self.app.take()
            && let Err(err) = app.shutdown()
        {
            log::error!("Replicant Editor shutdown error: {err}");
        }
    }
}

impl Drop for EngineHost {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_host_steps_2d_and_3d_offscreen_and_produces_render_image() {
        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (128, 96),
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed on a Vulkan-capable host");

        // Step enough frames to drain the 3-slot readback ring.
        for _ in 0..5 {
            host.step_frame().expect("2D frame step should succeed");
        }
        let img = host
            .latest_image()
            .expect("ReadbackFrameSink should produce a RenderImage after ring fill");
        assert_eq!(img.size(0).width.0, 128);
        assert_eq!(img.size(0).height.0, 96);

        // Toggle to 3D mode and resize, then step again.
        host.set_viewport_mode(ViewportMode::Mode3D);
        assert_eq!(host.viewport_mode(), ViewportMode::Mode3D);
        host.resize_viewport(160, 120, 1.0);
        for _ in 0..4 {
            host.step_frame().expect("3D frame step should succeed");
        }
        let img3d = host
            .latest_image()
            .expect("ReadbackFrameSink should produce a resized RenderImage");
        assert_eq!(img3d.size(0).width.0, 160);
        assert_eq!(img3d.size(0).height.0, 120);

        host.shutdown();
    }
}
