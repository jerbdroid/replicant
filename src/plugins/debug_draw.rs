//! Opt-in immediate-mode 3D/2D debug line & shape drawing plugin (`DebugDrawPlugin`)
//! and [`DebugDraw`] resource.
//!
//! Layers on top of [`RenderCorePlugin`](crate::plugins::RenderCorePlugin) via
//! [`FrameDebugDraw`](replicant_gfx::FrameDebugDraw) and
//! [`FrameOverlay`](replicant_gfx::FrameOverlay). Works with both
//! [`ViewportRenderPlugin`](crate::plugins::ViewportRenderPlugin) and
//! [`HdrForwardPlugin`](crate::plugins::HdrForwardPlugin), as well as CPU-only headless
//! apps (where `DebugDraw` CPU batching still runs without creating GPU resources).

use std::f32::consts::TAU;

use cerberus::ecs::{QueryView, World};
use cerberus::scheduler::{NonSend, NonSendMut, Res, ResMut};
use glam::{Mat4, Vec3, Vec4};
use replicant_app::{App, AppError, IntoSystemConfigs, Plugin, RenderSet, ScheduleLabel};
use replicant_gfx::{
    Color, DEFAULT_DEBUG_DEPTH_BIAS, DEFAULT_XRAY_OCCLUDED_ALPHA, DebugDepthMode,
    DebugLineRenderer, DebugScreenBatch, DebugSegment, DebugWorldBatch, FrameDebugDraw,
    FrameOverlay, GraphicsEngine, HdrForwardPipeline, RhiError, TextureFormat, ViewId,
    ViewportSurface,
};

use crate::plugins::render::{HdrForwardPlugin, ViewportScale};
use crate::runtime::ViewportRenderSettings;
use crate::scene::{Camera, GlobalTransform};

/// Lifetime policy for submitted debug draw primitives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DebugLifetime {
    /// Cleared automatically after the current frame is submitted.
    Frame,
}

impl Default for DebugLifetime {
    #[inline]
    fn default() -> Self {
        Self::Frame
    }
}

/// Scoped style controlling depth mode, logical thickness, and lifetime for [`DebugDraw`] calls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DebugStyle {
    pub depth: DebugDepthMode,
    /// Line thickness in logical pixels (scaled by [`ViewportScale::scale_factor`]).
    pub thickness_px: f32,
    pub lifetime: DebugLifetime,
}

impl Default for DebugStyle {
    fn default() -> Self {
        Self {
            depth: DebugDepthMode::Test,
            thickness_px: 1.5,
            lifetime: DebugLifetime::Frame,
        }
    }
}

impl DebugStyle {
    #[inline]
    #[must_use]
    pub const fn depth(mut self, mode: DebugDepthMode) -> Self {
        self.depth = mode;
        self
    }

    #[inline]
    #[must_use]
    pub const fn test(mut self) -> Self {
        self.depth = DebugDepthMode::Test;
        self
    }

    #[inline]
    #[must_use]
    pub const fn on_top(mut self) -> Self {
        self.depth = DebugDepthMode::OnTop;
        self
    }

    #[inline]
    #[must_use]
    pub const fn xray(mut self) -> Self {
        self.depth = DebugDepthMode::XRay;
        self
    }

    #[inline]
    #[must_use]
    pub const fn thickness(mut self, thickness_px: f32) -> Self {
        self.thickness_px = thickness_px;
        self
    }

    #[inline]
    #[must_use]
    pub const fn lifetime(mut self, lifetime: DebugLifetime) -> Self {
        self.lifetime = lifetime;
        self
    }
}

/// Runtime configuration resource for [`DebugDrawPlugin`].
#[derive(Debug, Clone)]
pub struct DebugDrawConfig {
    /// Master enable switch; when `false`, all `DebugDraw` calls return early.
    pub enabled: bool,
    /// Clip-space depth bias pulling 3D lines slightly toward the camera.
    pub depth_bias: f32,
    /// Default segment count for circles and sphere great circles.
    pub circle_segments: u32,
    /// Alpha multiplier for the occluded half of [`DebugDepthMode::XRay`] draws.
    pub xray_occluded_alpha: f32,
    /// Default [`FrameOverlay`] sort key for 2D debug lines (kept below console & FPS HUD).
    pub overlay_sort_key: u32,
}

impl Default for DebugDrawConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            depth_bias: DEFAULT_DEBUG_DEPTH_BIAS,
            circle_segments: 24,
            xray_occluded_alpha: DEFAULT_XRAY_OCCLUDED_ALPHA,
            overlay_sort_key: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum DebugSpace {
    World,
    Screen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct BucketKey {
    depth: DebugDepthMode,
    thickness_bits: u32,
    space: DebugSpace,
}

#[derive(Debug, Clone)]
struct SegmentBucket {
    key: BucketKey,
    thickness_px: f32,
    segments: Vec<DebugSegment>,
}

/// Immediate-mode 3D/2D debug line & shape builder resource.
///
/// Opt-in: only present in `World` when [`DebugDrawPlugin`] is added.
/// Library/engine systems should accept `Option<ResMut<DebugDraw>>`.
pub struct DebugDraw {
    buckets: Vec<SegmentBucket>,
    style_stack: Vec<DebugStyle>,
    pub default_style: DebugStyle,
    pub enabled: bool,
    pub circle_segments: u32,
    max_segments: usize,
    total_segments: usize,
    warned_cap: bool,
    // Extracted active main-view camera state (ViewId(0)).
    view_proj: Mat4,
    camera_position: Vec3,
    has_active_view: bool,
}

impl Default for DebugDraw {
    fn default() -> Self {
        Self::new(1.5, 1 << 20)
    }
}

impl DebugDraw {
    #[must_use]
    pub fn new(default_thickness_px: f32, max_segments: usize) -> Self {
        Self {
            buckets: Vec::new(),
            style_stack: Vec::new(),
            default_style: DebugStyle {
                thickness_px: default_thickness_px.max(0.5),
                ..DebugStyle::default()
            },
            enabled: true,
            circle_segments: 24,
            max_segments: max_segments.max(1),
            total_segments: 0,
            warned_cap: false,
            view_proj: Mat4::IDENTITY,
            camera_position: Vec3::ZERO,
            has_active_view: false,
        }
    }

    /// Returns the currently active [`DebugStyle`] (top of style stack or `default_style`).
    #[inline]
    #[must_use]
    pub fn current_style(&self) -> DebugStyle {
        self.style_stack
            .last()
            .copied()
            .unwrap_or(self.default_style)
    }

    pub fn push_style(&mut self, style: DebugStyle) {
        self.style_stack.push(style);
    }

    pub fn pop_style(&mut self) {
        self.style_stack.pop();
    }

    /// Runs `f` with `style` pushed onto the style stack, restoring the previous style afterward.
    pub fn with_style(&mut self, style: DebugStyle, f: impl FnOnce(&mut Self)) {
        self.push_style(style);
        f(self);
        self.pop_style();
    }

    fn push_segment(&mut self, space: DebugSpace, seg: DebugSegment) {
        if !self.enabled {
            return;
        }
        if self.total_segments >= self.max_segments {
            if !self.warned_cap {
                self.warned_cap = true;
                log::warn!(
                    "DebugDraw hit max_segments cap ({}); additional segments this frame will be dropped.",
                    self.max_segments
                );
            }
            return;
        }

        let style = self.current_style();
        let thickness = style.thickness_px.max(0.5);
        let depth = match space {
            DebugSpace::World => style.depth,
            DebugSpace::Screen => DebugDepthMode::OnTop,
        };
        let key = BucketKey {
            depth,
            thickness_bits: thickness.to_bits(),
            space,
        };

        if let Some(bucket) = self.buckets.iter_mut().find(|b| b.key == key) {
            bucket.segments.push(seg);
        } else {
            self.buckets.push(SegmentBucket {
                key,
                thickness_px: thickness,
                segments: vec![seg],
            });
        }
        self.total_segments += 1;
    }

    /// Draws a 3D world-space line segment from `a` to `b`.
    pub fn line(&mut self, a: Vec3, b: Vec3, color: impl Into<Color>) {
        self.push_segment(
            DebugSpace::World,
            DebugSegment::new(a.to_array(), b.to_array(), color),
        );
    }

    /// Draws a 3D world-space line segment with per-endpoint gradient colors.
    pub fn line_gradient(
        &mut self,
        a: Vec3,
        color_a: impl Into<Color>,
        b: Vec3,
        color_b: impl Into<Color>,
    ) {
        self.push_segment(
            DebugSpace::World,
            DebugSegment::gradient(a.to_array(), color_a, b.to_array(), color_b),
        );
    }

    /// Draws a 3D axis-aligned bounding box (12 edges).
    pub fn aabb(&mut self, min: Vec3, max: Vec3, color: impl Into<Color>) {
        if !self.enabled {
            return;
        }
        let c = color.into();
        let corners = [
            Vec3::new(min.x, min.y, min.z),
            Vec3::new(max.x, min.y, min.z),
            Vec3::new(max.x, max.y, min.z),
            Vec3::new(min.x, max.y, min.z),
            Vec3::new(min.x, min.y, max.z),
            Vec3::new(max.x, min.y, max.z),
            Vec3::new(max.x, max.y, max.z),
            Vec3::new(min.x, max.y, max.z),
        ];
        const EDGES: [(usize, usize); 12] = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];
        for (i, j) in EDGES {
            self.line(corners[i], corners[j], c);
        }
    }

    /// Draws a 3D wireframe sphere as 3 orthogonal great circles using `self.circle_segments`.
    pub fn sphere(&mut self, center: Vec3, radius: f32, color: impl Into<Color>) {
        let segs = self.circle_segments;
        self.sphere_segments(center, radius, segs, color);
    }

    /// Draws a 3D wireframe sphere as 3 orthogonal great circles with an explicit segment count.
    pub fn sphere_segments(
        &mut self,
        center: Vec3,
        radius: f32,
        segments: u32,
        color: impl Into<Color>,
    ) {
        if !self.enabled {
            return;
        }
        let n = segments.max(3);
        let c = color.into();
        self.great_circle(center, Vec3::X, Vec3::Y, radius, n, c);
        self.great_circle(center, Vec3::Y, Vec3::Z, radius, n, c);
        self.great_circle(center, Vec3::Z, Vec3::X, radius, n, c);
    }

    fn great_circle(
        &mut self,
        center: Vec3,
        axis_u: Vec3,
        axis_v: Vec3,
        radius: f32,
        segments: u32,
        color: Color,
    ) {
        let step = TAU / (segments as f32);
        let mut prev = center + axis_u * radius;
        for i in 1..=segments {
            let angle = step * (i as f32);
            let (s, c) = angle.sin_cos();
            let next = center + (axis_u * c + axis_v * s) * radius;
            self.line(prev, next, color);
            prev = next;
        }
    }

    /// Draws RGB coordinate axes (`+X` red, `+Y` green, `+Z` blue) transformed by `transform`.
    pub fn axes(&mut self, transform: Mat4, length: f32) {
        if !self.enabled {
            return;
        }
        let origin = transform.transform_point3(Vec3::ZERO);
        let x_end = transform.transform_point3(Vec3::X * length);
        let y_end = transform.transform_point3(Vec3::Y * length);
        let z_end = transform.transform_point3(Vec3::Z * length);
        self.line(origin, x_end, Color::RED);
        self.line(origin, y_end, Color::GREEN);
        self.line(origin, z_end, Color::BLUE);
    }

    /// Draws a camera or shadow frustum by inverse-projecting the 8 `[0, 1]` NDC corners (12 edges).
    pub fn frustum(&mut self, view_proj: Mat4, color: impl Into<Color>) {
        if !self.enabled {
            return;
        }
        let inv = view_proj.inverse();
        if !inv.is_finite() {
            return;
        }
        let c = color.into();
        // Replicant uses right-handed [0, 1] NDC depth (z = 0 near, z = 1 far).
        const NDC_CORNERS: [[f32; 3]; 8] = [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ];
        let mut world = [Vec3::ZERO; 8];
        for (i, ndc) in NDC_CORNERS.iter().enumerate() {
            let p = inv * Vec4::new(ndc[0], ndc[1], ndc[2], 1.0);
            if p.w.abs() < 1e-6 {
                return;
            }
            world[i] = p.truncate() / p.w;
        }
        const EDGES: [(usize, usize); 12] = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];
        for (i, j) in EDGES {
            self.line(world[i], world[j], c);
        }
    }

    /// Clears all immediate buckets while preserving allocated `Vec` capacities.
    pub fn clear(&mut self) {
        for b in &mut self.buckets {
            b.segments.clear();
        }
        self.total_segments = 0;
        self.warned_cap = false;
    }

    #[inline]
    #[must_use]
    pub fn segment_count(&self) -> usize {
        self.total_segments
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.total_segments == 0
    }

    #[inline]
    #[must_use]
    pub fn world_bucket_count(&self) -> usize {
        self.buckets
            .iter()
            .filter(|b| b.key.space == DebugSpace::World && !b.segments.is_empty())
            .count()
    }

    #[inline]
    #[must_use]
    pub fn has_active_view(&self) -> bool {
        self.has_active_view
    }

    #[inline]
    #[must_use]
    pub fn view_proj(&self) -> Mat4 {
        self.view_proj
    }

    #[inline]
    #[must_use]
    pub fn camera_position(&self) -> Vec3 {
        self.camera_position
    }
}

/// Extracts the active main-view (`ViewId(0)`) camera's `view_proj` into [`DebugDraw`]
/// during `RenderSet::Extract`.
pub fn extract_debug_view_system(
    mut cameras: QueryView<(&GlobalTransform, &Camera)>,
    config: Res<DebugDrawConfig>,
    mut debug_draw: ResMut<DebugDraw>,
) {
    debug_draw.enabled = config.enabled;
    debug_draw.circle_segments = config.circle_segments.max(3);
    debug_draw.has_active_view = false;

    cameras.for_each_slices(|_, (transforms, cams)| {
        for (tf, cam) in transforms.iter().zip(cams.iter()) {
            if cam.active && cam.view_id == ViewId(0) {
                debug_draw.view_proj = cam.view_projection(tf);
                debug_draw.camera_position = tf.translation();
                debug_draw.has_active_view = true;
            }
        }
    });
}

fn upload_debug_draw_inner(
    engine: &mut GraphicsEngine,
    renderer: &mut DebugLineRenderer,
    debug_draw: &DebugDraw,
    config: &DebugDrawConfig,
    scale: &ViewportScale,
    depth_format: Option<TextureFormat>,
    out_world: &mut FrameDebugDraw,
    out_overlay: &mut FrameOverlay,
) -> Result<(), RhiError> {
    if !config.enabled || debug_draw.is_empty() {
        return Ok(());
    }

    let dpi = scale.scale_factor.max(0.25);
    out_world.xray_occluded_alpha = config.xray_occluded_alpha;

    let world_batches: Vec<DebugWorldBatch<'_>> = if debug_draw.has_active_view {
        debug_draw
            .buckets
            .iter()
            .filter(|b| b.key.space == DebugSpace::World && !b.segments.is_empty())
            .map(|b| DebugWorldBatch {
                segments: &b.segments,
                depth_mode: b.key.depth,
                thickness_px: (b.thickness_px * dpi).max(0.5),
            })
            .collect()
    } else {
        Vec::new()
    };

    let screen_scaled: Vec<(f32, Vec<DebugSegment>)> = debug_draw
        .buckets
        .iter()
        .filter(|b| b.key.space == DebugSpace::Screen && !b.segments.is_empty())
        .map(|b| {
            let segs = b
                .segments
                .iter()
                .map(|s| DebugSegment {
                    a: [s.a[0] * dpi, s.a[1] * dpi, s.a[2]],
                    color_a: s.color_a,
                    b: [s.b[0] * dpi, s.b[1] * dpi, s.b[2]],
                    color_b: s.color_b,
                })
                .collect();
            ((b.thickness_px * dpi).max(0.5), segs)
        })
        .collect();

    let screen_batches: Vec<DebugScreenBatch<'_>> = screen_scaled
        .iter()
        .map(|(thickness_px, segs)| DebugScreenBatch {
            segments: segs,
            thickness_px: *thickness_px,
            sort_key: config.overlay_sort_key,
        })
        .collect();

    if world_batches.is_empty() && screen_batches.is_empty() {
        return Ok(());
    }

    renderer.upload_and_emit(
        engine,
        debug_draw.view_proj,
        scale.viewport_physical,
        config.depth_bias,
        depth_format,
        &world_batches,
        &screen_batches,
        out_world,
        out_overlay,
    )
}

/// Uploads [`DebugDraw`] segments during `RenderSet::Upload` using [`HdrForwardPipeline`]'s depth format.
pub fn debug_draw_upload_hdr_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut renderer: NonSendMut<DebugLineRenderer>,
    hdr: NonSend<HdrForwardPipeline>,
    debug_draw: Res<DebugDraw>,
    config: Res<DebugDrawConfig>,
    scale: Res<ViewportScale>,
    mut out_world: ResMut<FrameDebugDraw>,
    mut out_overlay: ResMut<FrameOverlay>,
) -> Result<(), RhiError> {
    upload_debug_draw_inner(
        &mut engine,
        &mut renderer,
        &debug_draw,
        &config,
        &scale,
        Some(hdr.config().depth_format),
        &mut out_world,
        &mut out_overlay,
    )
}

/// Uploads [`DebugDraw`] segments during `RenderSet::Upload` using [`ViewportRenderSettings`]'s depth format.
pub fn debug_draw_upload_viewport_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut renderer: NonSendMut<DebugLineRenderer>,
    settings: Res<ViewportRenderSettings>,
    debug_draw: Res<DebugDraw>,
    config: Res<DebugDrawConfig>,
    scale: Res<ViewportScale>,
    mut out_world: ResMut<FrameDebugDraw>,
    mut out_overlay: ResMut<FrameOverlay>,
) -> Result<(), RhiError> {
    upload_debug_draw_inner(
        &mut engine,
        &mut renderer,
        &debug_draw,
        &config,
        &scale,
        settings.depth_format,
        &mut out_world,
        &mut out_overlay,
    )
}

/// Uploads [`DebugDraw`] segments during `RenderSet::Upload` without a depth attachment.
pub fn debug_draw_upload_no_depth_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut renderer: NonSendMut<DebugLineRenderer>,
    debug_draw: Res<DebugDraw>,
    config: Res<DebugDrawConfig>,
    scale: Res<ViewportScale>,
    mut out_world: ResMut<FrameDebugDraw>,
    mut out_overlay: ResMut<FrameOverlay>,
) -> Result<(), RhiError> {
    upload_debug_draw_inner(
        &mut engine,
        &mut renderer,
        &debug_draw,
        &config,
        &scale,
        None,
        &mut out_world,
        &mut out_overlay,
    )
}

/// Clears immediate [`DebugDraw`] buckets after submission (runs unconditionally, including headless).
pub fn clear_debug_draw_system(mut debug_draw: ResMut<DebugDraw>) {
    debug_draw.clear();
}

/// Opt-in plugin providing immediate-mode 3D/2D debug line & shape drawing.
///
/// Not included in [`crate::plugins::DefaultPlugins`]; add explicitly with
/// `.add(DebugDrawPlugin::default())`.
#[derive(Debug, Clone)]
pub struct DebugDrawPlugin {
    pub default_thickness_px: f32,
    pub initial_segment_capacity: usize,
    pub max_segments: usize,
    pub headless_target_format: TextureFormat,
}

impl Default for DebugDrawPlugin {
    fn default() -> Self {
        Self {
            default_thickness_px: 1.5,
            initial_segment_capacity: 4096,
            max_segments: 1 << 20,
            headless_target_format: TextureFormat::Rgba8Unorm,
        }
    }
}

impl Plugin for DebugDrawPlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<ViewportScale>() {
            app.init_resource::<ViewportScale>();
        }
        if !app.world().contains_resource::<FrameDebugDraw>() {
            app.init_resource::<FrameDebugDraw>();
        }
        if !app.world().contains_resource::<FrameOverlay>() {
            app.init_resource::<FrameOverlay>();
        }
        if !app.world().contains_resource::<DebugDrawConfig>() {
            app.init_resource::<DebugDrawConfig>();
        }
        if !app.world().contains_resource::<DebugDraw>() {
            app.insert_resource(DebugDraw::new(self.default_thickness_px, self.max_segments));
        }
    }

    fn finish(&self, app: &mut App) -> Result<(), AppError> {
        app.add_systems(
            ScheduleLabel::Render,
            (
                extract_debug_view_system.in_set(RenderSet::Extract),
                clear_debug_draw_system.in_set(RenderSet::Submit),
            ),
        );

        let has_engine = app
            .world()
            .non_send_resource::<GraphicsEngine>()
            .is_some();

        if has_engine {
            let target_format = app
                .world()
                .non_send_resource::<ViewportSurface>()
                .map(|vp| vp.format())
                .unwrap_or(self.headless_target_format);

            let renderer = {
                let engine = app
                    .world_mut()
                    .non_send_resource_mut::<GraphicsEngine>()
                    .expect("checked above");
                DebugLineRenderer::new(engine, target_format, self.initial_segment_capacity)
                    .map_err(|e| AppError::custom(e.to_string()))?
            };

            app.insert_non_send_resource(renderer);

            if app.is_plugin_added::<HdrForwardPlugin>() {
                app.add_systems(
                    ScheduleLabel::Render,
                    debug_draw_upload_hdr_system.in_set(RenderSet::Upload),
                );
            } else if app.world().contains_resource::<ViewportRenderSettings>() {
                app.add_systems(
                    ScheduleLabel::Render,
                    debug_draw_upload_viewport_system.in_set(RenderSet::Upload),
                );
            } else {
                app.add_systems(
                    ScheduleLabel::Render,
                    debug_draw_upload_no_depth_system.in_set(RenderSet::Upload),
                );
            }
        }

        Ok(())
    }

    fn cleanup(&self, world: &mut World) -> Result<(), AppError> {
        let renderer = world.remove_non_send_resource::<DebugLineRenderer>();
        if let (Some(r), Some(engine)) =
            (renderer, world.non_send_resource_mut::<GraphicsEngine>())
        {
            let _ = r.retire(engine);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use replicant_app::{App, PluginGroup, ScheduleLabel};
    use replicant_gfx::{GraphicsConfig, GraphicsEngine, TextureFormat};

    use super::*;
    use crate::plugins::{
        DefaultPlugins, GraphicsPlugin, MinimalPlugins, TaskPoolPlugin, ViewportRenderPlugin,
        WindowPlugin,
    };
    use crate::scene::{Transform, spawn_spatial};

    #[test]
    fn tessellation_segment_counts_and_buckets() {
        let mut dd = DebugDraw::default();
        dd.aabb(Vec3::ZERO, Vec3::ONE, Color::CYAN);
        assert_eq!(dd.segment_count(), 12);

        dd.sphere_segments(Vec3::ZERO, 1.0, 16, Color::GREEN);
        assert_eq!(dd.segment_count(), 12 + 3 * 16);

        let vp = Mat4::perspective_rh(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0)
            * Mat4::look_at_rh(Vec3::new(0.0, 2.0, 5.0), Vec3::ZERO, Vec3::Y);
        dd.frustum(vp, Color::ORANGE);
        assert_eq!(dd.segment_count(), 12 + 48 + 12);

        dd.axes(Mat4::IDENTITY, 1.0);
        assert_eq!(dd.segment_count(), 12 + 48 + 12 + 3);
        assert_eq!(dd.world_bucket_count(), 1);

        dd.with_style(DebugStyle::default().on_top().thickness(3.0), |dd| {
            dd.line(Vec3::ZERO, Vec3::Y, Color::RED);
        });
        assert_eq!(dd.world_bucket_count(), 2);
        // Style stack must restore to default after closure.
        assert_eq!(dd.current_style().depth, DebugDepthMode::Test);
    }

    #[test]
    fn opt_in_default_plugins_has_no_debug_draw_resource_and_keeps_dontcare_depth() {
        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(WindowPlugin::disabled())
                .disable::<GraphicsPlugin>(),
        );
        let built = app.build().unwrap();
        assert!(built.world().resource::<DebugDraw>().is_none());
        assert!(
            built
                .world()
                .resource::<FrameDebugDraw>()
                .unwrap()
                .is_empty()
        );
        built.shutdown().unwrap();
    }

    #[test]
    fn cpu_only_headless_minimal_plugins_batches_and_clears_each_frame() {
        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(1)))
                .add(DebugDrawPlugin::default()),
        );
        app.add_systems(ScheduleLabel::Update, |mut dd: ResMut<DebugDraw>| {
            dd.aabb(Vec3::NEG_ONE, Vec3::ONE, Color::YELLOW);
        });

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        // Cleared during RenderSet::Submit.
        assert_eq!(built.world().resource::<DebugDraw>().unwrap().segment_count(), 0);
        built.shutdown().unwrap();
    }

    #[test]
    fn debug_draw_plugin_boots_uploads_and_retires_cleanly_on_headless_gpu() {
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
                    application_name: "replicant_debug_draw_plugin_test".to_string(),
                    enable_validation: false,
                    ..GraphicsConfig::default()
                }))
                .set(ViewportRenderPlugin::with_settings(ViewportRenderSettings {
                    depth_format: Some(TextureFormat::Depth32Float),
                    ..ViewportRenderSettings::default()
                }))
                .add(DebugDrawPlugin::default()),
        );

        app.add_systems(ScheduleLabel::Startup, |world: &mut World| {
            let cam = spawn_spatial(
                world,
                Transform::from_xyz(0.0, 2.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
            );
            world
                .add_component(
                    cam,
                    Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0),
                )
                .unwrap();
        });

        app.add_systems(ScheduleLabel::Update, |mut dd: ResMut<DebugDraw>| {
            dd.aabb(Vec3::NEG_ONE, Vec3::ONE, Color::CYAN);
            dd.with_style(DebugStyle::default().on_top().thickness(2.5), |dd| {
                dd.axes(Mat4::IDENTITY, 1.0);
            });
        });

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        {
            let frame = built.world().resource::<FrameDebugDraw>().unwrap();
            assert_eq!(frame.len(), 2, "expected Test + OnTop draw buckets");
            assert!(frame.pipelines.unwrap().depth.is_some());
        }
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        built.shutdown().unwrap();
    }
}
