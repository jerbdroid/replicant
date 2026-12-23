//! Opt-in immediate-mode 3D/2D debug line & shape drawing plugin (`DebugDrawPlugin`)
//! and [`DebugDraw`] resource.
//!
//! Layers on top of [`RenderCorePlugin`](crate::plugins::RenderCorePlugin) via
//! [`FrameDebugDraw`](replicant_gfx::FrameDebugDraw) and
//! [`FrameOverlay`](replicant_gfx::FrameOverlay). Works with both
//! [`ViewportRenderPlugin`](crate::plugins::ViewportRenderPlugin) and
//! [`HdrForwardPlugin`](crate::plugins::HdrForwardPlugin), as well as CPU-only headless
//! apps (where `DebugDraw` CPU batching and `Seconds(t)` lifetimes still run without
//! creating GPU resources).

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use cerberus::ecs::{QueryView, World};
use cerberus::scheduler::{NonSend, NonSendMut, Res, ResMut};
use glam::{Mat4, Vec2, Vec3, Vec4};
use replicant_app::{
    App, AppError, FixedUpdateSet, IntoSystemConfigs, Plugin, PostUpdateSet, RenderSet,
    ScheduleLabel, Time,
};
use replicant_gfx::{
    BVH4_EMPTY_CHILD, BVH4_LEAF_FLAG, ClusteredBvh4, Color, DEFAULT_DEBUG_DEPTH_BIAS,
    DEFAULT_XRAY_OCCLUDED_ALPHA, DebugDepthMode, DebugLineRenderer, DebugScreenBatch, DebugSegment,
    DebugWorldBatch, FrameDebugDraw, FrameOverlay, GraphicsEngine, HdrForwardPipeline, RhiError,
    SHADOW_VIEW_ID, TextureFormat, ViewId, ViewportSurface,
};

use crate::console::{CVarRegistry, CommandRegistry};
use crate::plugins::render::{HdrForwardPlugin, ViewportScale};
use crate::plugins::text::DebugText;
use crate::runtime::ViewportRenderSettings;
use crate::scene::{
    Camera, DirectionalLight, GlobalTransform, MeshRenderer, PointLight, SceneSpatialIndex,
    SpotLight, WorldBounds,
};

/// Lifetime policy for submitted debug draw primitives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DebugLifetime {
    /// Cleared automatically after the current frame is submitted.
    Frame,
    /// Retained for the specified duration in seconds (ticked by `Time::delta_seconds()`).
    Seconds(f32),
    /// Kept until the next `ScheduleLabel::FixedUpdate` tick begins (prevents flicker
    /// on frames with 0 fixed ticks).
    FixedTick,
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

    #[inline]
    #[must_use]
    pub const fn seconds(mut self, secs: f32) -> Self {
        self.lifetime = DebugLifetime::Seconds(secs);
        self
    }

    #[inline]
    #[must_use]
    pub const fn fixed_tick(mut self) -> Self {
        self.lifetime = DebugLifetime::FixedTick;
        self
    }
}

/// Runtime configuration resource for [`DebugDrawPlugin`] and built-in visualizers.
///
/// Works standalone without `ConsolePlugin`; when `ConsolePlugin` is present, matching
/// `debug_draw.*` CVars automatically stay synchronized with this resource.
#[derive(Debug, Clone)]
pub struct DebugDrawConfig {
    /// Master enable switch; when `false`, all `DebugDraw` calls return early.
    pub enabled: bool,
    /// Clip-space depth bias pulling 3D lines slightly toward the camera.
    pub depth_bias: f32,
    /// Default segment count for circles, arcs, spheres, capsules, cylinders, and cones.
    pub circle_segments: u32,
    /// Alpha multiplier for the occluded half of [`DebugDepthMode::XRay`] draws.
    pub xray_occluded_alpha: f32,
    /// Default [`FrameOverlay`] sort key for 2D debug lines (kept below console & FPS HUD).
    pub overlay_sort_key: u32,
    /// Draw [`WorldBounds`] AABBs for all [`MeshRenderer`] entities.
    pub show_bounds: bool,
    /// Draw [`SceneSpatialIndex`] BVH4 node AABBs (`0` = off, `> 0` = max depth, `< 0` = all).
    pub show_bvh: i32,
    /// Draw frustums for inactive and non-main [`Camera`] entities.
    pub show_cameras: bool,
    /// Draw directional light arrows, point-light spheres, spot cones, and shadow frustums.
    pub show_lights: bool,
    /// Draw a ground reference grid at the world origin.
    pub show_grid: bool,
    /// Draw world origin RGB axes.
    pub show_axes: bool,
}

impl Default for DebugDrawConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            depth_bias: DEFAULT_DEBUG_DEPTH_BIAS,
            circle_segments: 24,
            xray_occluded_alpha: DEFAULT_XRAY_OCCLUDED_ALPHA,
            overlay_sort_key: 0,
            show_bounds: false,
            show_bvh: 0,
            show_cameras: false,
            show_lights: false,
            show_grid: false,
            show_axes: false,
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

#[derive(Debug, Clone)]
struct RetainedBucket {
    key: BucketKey,
    thickness_px: f32,
    entries: Vec<(DebugSegment, f32)>,
}

#[derive(Debug, Clone)]
struct DebugLabel {
    world_pos: Vec3,
    text: String,
    color: Color,
}

/// Projects a 3D world position into logical screen pixels for `[0, 1]` NDC depth.
///
/// Returns `None` if the point lies behind the near plane, beyond the far plane,
/// or outside the `[-1, 1]` clip viewport.
#[must_use]
pub fn project_world_to_logical(
    view_proj: Mat4,
    world_pos: Vec3,
    viewport_logical: Vec2,
) -> Option<Vec2> {
    let clip = view_proj * world_pos.extend(1.0);
    if clip.w <= 1e-5 || clip.z < 0.0 || clip.z > clip.w {
        return None;
    }
    let ndc_x = clip.x / clip.w;
    let ndc_y = clip.y / clip.w;
    if !(-1.0..=1.0).contains(&ndc_x) || !(-1.0..=1.0).contains(&ndc_y) {
        return None;
    }
    Some(Vec2::new(
        (ndc_x * 0.5 + 0.5) * viewport_logical.x,
        (ndc_y * 0.5 + 0.5) * viewport_logical.y,
    ))
}

/// Computes a right-handed orthonormal tangent basis `(u, v)` perpendicular to `normal`.
fn orthonormal_basis(normal: Vec3) -> (Vec3, Vec3) {
    let n = normal.normalize_or_zero();
    let n = if n.length_squared() < 1e-6 { Vec3::Y } else { n };
    let up = if n.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
    let u = up.cross(n).normalize();
    let v = n.cross(u);
    (u, v)
}

/// Immediate-mode 3D/2D debug line & shape builder resource.
///
/// Opt-in: only present in `World` when [`DebugDrawPlugin`] is added.
/// Library/engine systems should accept `Option<ResMut<DebugDraw>>`.
pub struct DebugDraw {
    buckets: Vec<SegmentBucket>,
    retained: Vec<RetainedBucket>,
    fixed_buckets: Vec<SegmentBucket>,
    labels: Vec<DebugLabel>,
    retained_labels: Vec<(DebugLabel, f32)>,
    fixed_labels: Vec<DebugLabel>,
    style_stack: Vec<DebugStyle>,
    pub default_style: DebugStyle,
    pub enabled: bool,
    pub circle_segments: u32,
    max_segments: usize,
    immediate_segments: usize,
    retained_segments: usize,
    fixed_segments: usize,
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
            retained: Vec::new(),
            fixed_buckets: Vec::new(),
            labels: Vec::new(),
            retained_labels: Vec::new(),
            fixed_labels: Vec::new(),
            style_stack: Vec::new(),
            default_style: DebugStyle {
                thickness_px: default_thickness_px.max(0.5),
                ..DebugStyle::default()
            },
            enabled: true,
            circle_segments: 24,
            max_segments: max_segments.max(1),
            immediate_segments: 0,
            retained_segments: 0,
            fixed_segments: 0,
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
        if self.immediate_segments + self.retained_segments + self.fixed_segments
            >= self.max_segments
        {
            if !self.warned_cap {
                self.warned_cap = true;
                log::warn!(
                    "DebugDraw hit max_segments cap ({}); additional segments will be dropped.",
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

        match style.lifetime {
            DebugLifetime::Frame => {
                if let Some(bucket) = self.buckets.iter_mut().find(|b| b.key == key) {
                    bucket.segments.push(seg);
                } else {
                    self.buckets.push(SegmentBucket {
                        key,
                        thickness_px: thickness,
                        segments: vec![seg],
                    });
                }
                self.immediate_segments += 1;
            }
            DebugLifetime::FixedTick => {
                if let Some(bucket) = self.fixed_buckets.iter_mut().find(|b| b.key == key) {
                    bucket.segments.push(seg);
                } else {
                    self.fixed_buckets.push(SegmentBucket {
                        key,
                        thickness_px: thickness,
                        segments: vec![seg],
                    });
                }
                self.fixed_segments += 1;
            }
            DebugLifetime::Seconds(secs) => {
                if secs <= 0.0 || !secs.is_finite() {
                    if let Some(bucket) = self.buckets.iter_mut().find(|b| b.key == key) {
                        bucket.segments.push(seg);
                    } else {
                        self.buckets.push(SegmentBucket {
                            key,
                            thickness_px: thickness,
                            segments: vec![seg],
                        });
                    }
                    self.immediate_segments += 1;
                } else {
                    if let Some(bucket) = self.retained.iter_mut().find(|b| b.key == key) {
                        bucket.entries.push((seg, secs));
                    } else {
                        self.retained.push(RetainedBucket {
                            key,
                            thickness_px: thickness,
                            entries: vec![(seg, secs)],
                        });
                    }
                    self.retained_segments += 1;
                }
            }
        }
    }

    /// Queues a world-space text label projected via the active main camera and forwarded
    /// to [`DebugText`] (no-op if `TextPlugin` is not registered).
    pub fn label(&mut self, world_pos: Vec3, text: impl Into<String>, color: impl Into<Color>) {
        if !self.enabled {
            return;
        }
        let label = DebugLabel {
            world_pos,
            text: text.into(),
            color: color.into(),
        };
        match self.current_style().lifetime {
            DebugLifetime::Frame => self.labels.push(label),
            DebugLifetime::FixedTick => self.fixed_labels.push(label),
            DebugLifetime::Seconds(secs) => {
                if secs <= 0.0 || !secs.is_finite() {
                    self.labels.push(label);
                } else {
                    self.retained_labels.push((label, secs));
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Primitives
    // -------------------------------------------------------------------------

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

    /// Draws an open polyline connecting consecutive points.
    pub fn polyline(&mut self, points: &[Vec3], color: impl Into<Color>) {
        if !self.enabled || points.len() < 2 {
            return;
        }
        let c = color.into();
        for pair in points.windows(2) {
            self.line(pair[0], pair[1], c);
        }
    }

    /// Draws a closed polyline loop connecting consecutive points plus last-to-first.
    pub fn line_loop(&mut self, points: &[Vec3], color: impl Into<Color>) {
        if !self.enabled || points.len() < 2 {
            return;
        }
        let c = color.into();
        self.polyline(points, c);
        if points.len() >= 3 {
            self.line(*points.last().unwrap(), points[0], c);
        }
    }

    /// Draws a ray starting at `origin` along `direction` with length `length`.
    pub fn ray(&mut self, origin: Vec3, direction: Vec3, length: f32, color: impl Into<Color>) {
        let dir = direction.normalize_or_zero();
        if dir.length_squared() < 1e-6 {
            return;
        }
        self.line(origin, origin + dir * length, color);
    }

    /// Draws an arrow from `start` to `end` with a 4-fin arrowhead.
    pub fn arrow(&mut self, start: Vec3, end: Vec3, color: impl Into<Color>) {
        if !self.enabled {
            return;
        }
        let c = color.into();
        self.line(start, end, c);
        let delta = end - start;
        let len = delta.length();
        if len < 1e-5 {
            return;
        }
        let dir = delta / len;
        let head_len = (len * 0.2).min(0.35 * len).max(len * 0.08);
        let head_radius = head_len * 0.4;
        let base = end - dir * head_len;
        let (u, v) = orthonormal_basis(dir);
        for side in [u, -u, v, -v] {
            self.line(end, base + side * head_radius, c);
        }
    }

    /// Draws a 3-axis cross centered at `pos` with half-arm length `size`.
    pub fn point(&mut self, pos: Vec3, size: f32, color: impl Into<Color>) {
        if !self.enabled {
            return;
        }
        let c = color.into();
        self.line(pos - Vec3::X * size, pos + Vec3::X * size, c);
        self.line(pos - Vec3::Y * size, pos + Vec3::Y * size, c);
        self.line(pos - Vec3::Z * size, pos + Vec3::Z * size, c);
    }

    // -------------------------------------------------------------------------
    // Boxes
    // -------------------------------------------------------------------------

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
        self.box_corners(&corners, c);
    }

    /// Draws an axis-aligned cube centered at `center` with per-axis `half_extent`.
    pub fn cube(&mut self, center: Vec3, half_extent: Vec3, color: impl Into<Color>) {
        self.aabb(center - half_extent, center + half_extent, color);
    }

    /// Draws an oriented bounding box by transforming the unit cube `[-0.5, 0.5]^3` by `transform`.
    pub fn obb(&mut self, transform: Mat4, color: impl Into<Color>) {
        if !self.enabled {
            return;
        }
        let c = color.into();
        const UNIT: [Vec3; 8] = [
            Vec3::new(-0.5, -0.5, -0.5),
            Vec3::new(0.5, -0.5, -0.5),
            Vec3::new(0.5, 0.5, -0.5),
            Vec3::new(-0.5, 0.5, -0.5),
            Vec3::new(-0.5, -0.5, 0.5),
            Vec3::new(0.5, -0.5, 0.5),
            Vec3::new(0.5, 0.5, 0.5),
            Vec3::new(-0.5, 0.5, 0.5),
        ];
        let mut corners = [Vec3::ZERO; 8];
        for (dst, src) in corners.iter_mut().zip(UNIT.iter()) {
            *dst = transform.transform_point3(*src);
        }
        self.box_corners(&corners, c);
    }

    fn box_corners(&mut self, corners: &[Vec3; 8], color: Color) {
        const EDGES: [(usize, usize); 12] = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];
        for (i, j) in EDGES {
            self.line(corners[i], corners[j], color);
        }
    }

    // -------------------------------------------------------------------------
    // Round Shapes
    // -------------------------------------------------------------------------

    /// Draws a 3D circle in the plane perpendicular to `normal`.
    pub fn circle(&mut self, center: Vec3, normal: Vec3, radius: f32, color: impl Into<Color>) {
        let segs = self.circle_segments;
        self.circle_segments_explicit(center, normal, radius, segs, color);
    }

    /// Draws a 3D circle with an explicit segment count.
    pub fn circle_segments_explicit(
        &mut self,
        center: Vec3,
        normal: Vec3,
        radius: f32,
        segments: u32,
        color: impl Into<Color>,
    ) {
        if !self.enabled {
            return;
        }
        let n = segments.max(3);
        let (u, v) = orthonormal_basis(normal);
        self.great_circle(center, u, v, radius, n, color.into());
    }

    /// Draws a circular arc in the plane perpendicular to `normal`, starting along `start_dir`
    /// and sweeping `angle_radians` around `normal`.
    pub fn arc(
        &mut self,
        center: Vec3,
        normal: Vec3,
        start_dir: Vec3,
        radius: f32,
        angle_radians: f32,
        color: impl Into<Color>,
    ) {
        if !self.enabled || angle_radians.abs() < 1e-5 {
            return;
        }
        let n = normal.normalize_or_zero();
        if n.length_squared() < 1e-6 {
            return;
        }
        let u = (start_dir - n * start_dir.dot(n)).normalize_or_zero();
        let u = if u.length_squared() < 1e-6 {
            orthonormal_basis(n).0
        } else {
            u
        };
        let v = n.cross(u);
        let segs = ((self.circle_segments as f32) * (angle_radians.abs() / TAU))
            .ceil()
            .max(2.0) as u32;
        self.arc_basis(center, u, v, radius, 0.0, angle_radians, segs, color.into());
    }

    #[allow(clippy::too_many_arguments)]
    fn arc_basis(
        &mut self,
        center: Vec3,
        axis_u: Vec3,
        axis_v: Vec3,
        radius: f32,
        start_angle: f32,
        sweep: f32,
        segments: u32,
        color: Color,
    ) {
        let step = sweep / (segments as f32);
        let (s0, c0) = start_angle.sin_cos();
        let mut prev = center + (axis_u * c0 + axis_v * s0) * radius;
        for i in 1..=segments {
            let angle = start_angle + step * (i as f32);
            let (s, c) = angle.sin_cos();
            let next = center + (axis_u * c + axis_v * s) * radius;
            self.line(prev, next, color);
            prev = next;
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

    /// Draws a wireframe cylinder between endpoints `a` and `b` with `radius`.
    pub fn cylinder(&mut self, a: Vec3, b: Vec3, radius: f32, color: impl Into<Color>) {
        if !self.enabled {
            return;
        }
        let c = color.into();
        let axis = (b - a).normalize_or_zero();
        let (u, v) = orthonormal_basis(axis);
        let segs = self.circle_segments.max(3);
        self.great_circle(a, u, v, radius, segs, c);
        self.great_circle(b, u, v, radius, segs, c);
        for side in [u, -u, v, -v] {
            self.line(a + side * radius, b + side * radius, c);
        }
    }

    /// Draws a wireframe capsule with hemisphere centers `a` and `b` and `radius`.
    pub fn capsule(&mut self, a: Vec3, b: Vec3, radius: f32, color: impl Into<Color>) {
        if !self.enabled {
            return;
        }
        let c = color.into();
        let delta = b - a;
        if delta.length_squared() < 1e-6 {
            self.sphere(a, radius, c);
            return;
        }
        let axis = delta.normalize();
        let (u, v) = orthonormal_basis(axis);
        let segs = self.circle_segments.max(4);
        let half_segs = (segs / 2).max(2);

        // Two end-cap rings + 4 connecting body struts.
        self.great_circle(a, u, v, radius, segs, c);
        self.great_circle(b, u, v, radius, segs, c);
        for side in [u, -u, v, -v] {
            self.line(a + side * radius, b + side * radius, c);
        }
        // Hemisphere meridian arcs at `a` (sweeping toward `-axis`) and `b` (toward `+axis`).
        self.arc_basis(a, u, -axis, radius, 0.0, PI, half_segs, c);
        self.arc_basis(a, v, -axis, radius, 0.0, PI, half_segs, c);
        self.arc_basis(b, u, axis, radius, 0.0, PI, half_segs, c);
        self.arc_basis(b, v, axis, radius, 0.0, PI, half_segs, c);
    }

    /// Draws a wireframe cone from `apex` to a circular base at `base_center` with `radius`.
    pub fn cone(&mut self, apex: Vec3, base_center: Vec3, radius: f32, color: impl Into<Color>) {
        if !self.enabled {
            return;
        }
        let c = color.into();
        let axis = (base_center - apex).normalize_or_zero();
        let (u, v) = orthonormal_basis(axis);
        let segs = self.circle_segments.max(3);
        self.great_circle(base_center, u, v, radius, segs, c);
        for side in [u, -u, v, -v] {
            self.line(apex, base_center + side * radius, c);
        }
    }

    // -------------------------------------------------------------------------
    // Spatial Helpers
    // -------------------------------------------------------------------------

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

    /// Draws a planar grid centered at `origin` perpendicular to `normal`, with `cell_size` spacing
    /// and `half_count` cells extending in each direction (`2 * half_count + 1` lines per axis).
    pub fn grid(
        &mut self,
        origin: Vec3,
        normal: Vec3,
        cell_size: f32,
        half_count: u32,
        color: impl Into<Color>,
    ) {
        if !self.enabled || cell_size <= 0.0 {
            return;
        }
        let c = color.into();
        let (u, v) = orthonormal_basis(normal);
        let extent = (half_count as f32) * cell_size;
        let count = half_count as i32;
        for i in -count..=count {
            let offset = (i as f32) * cell_size;
            let p0 = origin + u * offset - v * extent;
            let p1 = origin + u * offset + v * extent;
            self.line(p0, p1, c);

            let q0 = origin + v * offset - u * extent;
            let q1 = origin + v * offset + u * extent;
            self.line(q0, q1, c);
        }
    }

    /// Draws a finite plane square centered at `point` perpendicular to `normal`, plus a normal arrow.
    pub fn plane(&mut self, point: Vec3, normal: Vec3, half_size: f32, color: impl Into<Color>) {
        if !self.enabled {
            return;
        }
        let c = color.into();
        let n = normal.normalize_or_zero();
        if n.length_squared() < 1e-6 {
            return;
        }
        let (u, v) = orthonormal_basis(n);
        let corners = [
            point - u * half_size - v * half_size,
            point + u * half_size - v * half_size,
            point + u * half_size + v * half_size,
            point - u * half_size + v * half_size,
        ];
        self.line_loop(&corners, c);
        self.line(corners[0], corners[2], c);
        self.line(corners[1], corners[3], c);
        self.arrow(point, point + n * (half_size * 0.6), c);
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
        self.box_corners(&world, c);
    }

    // -------------------------------------------------------------------------
    // 2D Screen-Space Shapes (logical pixels, scaled by DPI at upload)
    // -------------------------------------------------------------------------

    /// Draws a 2D screen-space line segment in **logical pixels** (routed through [`FrameOverlay`]).
    pub fn line_2d(&mut self, a: impl Into<Vec2>, b: impl Into<Vec2>, color: impl Into<Color>) {
        let a = a.into();
        let b = b.into();
        self.push_segment(
            DebugSpace::Screen,
            DebugSegment::new([a.x, a.y, 0.0], [b.x, b.y, 0.0], color),
        );
    }

    /// Draws a 2D screen-space rectangle outline in **logical pixels** (`top_left` + `size`).
    pub fn rect_2d(
        &mut self,
        top_left: impl Into<Vec2>,
        size: impl Into<Vec2>,
        color: impl Into<Color>,
    ) {
        if !self.enabled {
            return;
        }
        let tl = top_left.into();
        let sz = size.into();
        let tr = Vec2::new(tl.x + sz.x, tl.y);
        let br = tl + sz;
        let bl = Vec2::new(tl.x, tl.y + sz.y);
        let c = color.into();
        self.line_2d(tl, tr, c);
        self.line_2d(tr, br, c);
        self.line_2d(br, bl, c);
        self.line_2d(bl, tl, c);
    }

    /// Draws a 2D screen-space circle outline in **logical pixels**.
    pub fn circle_2d(&mut self, center: impl Into<Vec2>, radius: f32, color: impl Into<Color>) {
        let segs = self.circle_segments;
        self.circle_2d_segments(center, radius, segs, color);
    }

    /// Draws a 2D screen-space circle outline in **logical pixels** with an explicit segment count.
    pub fn circle_2d_segments(
        &mut self,
        center: impl Into<Vec2>,
        radius: f32,
        segments: u32,
        color: impl Into<Color>,
    ) {
        if !self.enabled {
            return;
        }
        let center = center.into();
        let n = segments.max(3);
        let c = color.into();
        let step = TAU / (n as f32);
        let mut prev = Vec2::new(center.x + radius, center.y);
        for i in 1..=n {
            let angle = step * (i as f32);
            let (s, cs) = angle.sin_cos();
            let next = Vec2::new(center.x + cs * radius, center.y + s * radius);
            self.line_2d(prev, next, c);
            prev = next;
        }
    }

    // -------------------------------------------------------------------------
    // Lifecycle & Inspection
    // -------------------------------------------------------------------------

    /// Clears all immediate buckets and frame labels while preserving allocated capacities.
    pub fn clear(&mut self) {
        for b in &mut self.buckets {
            b.segments.clear();
        }
        self.labels.clear();
        self.immediate_segments = 0;
        self.warned_cap = false;
    }

    /// Clears all retained (`Seconds`) segments and labels while preserving allocated capacities.
    pub fn clear_retained(&mut self) {
        for b in &mut self.retained {
            b.entries.clear();
        }
        self.retained_labels.clear();
        self.retained_segments = 0;
    }

    /// Clears all `FixedTick` segments and labels (called at the start of each `FixedUpdate` tick).
    pub fn clear_fixed_tick(&mut self) {
        for b in &mut self.fixed_buckets {
            b.segments.clear();
        }
        self.fixed_labels.clear();
        self.fixed_segments = 0;
    }

    /// Clears immediate buckets and ticks/compacts retained `Seconds(t)` lifetimes by `dt_secs`.
    pub fn end_frame_tick(&mut self, dt_secs: f32) {
        self.clear();
        let dt = dt_secs.max(0.0);
        let mut remaining_total = 0usize;
        for b in &mut self.retained {
            b.entries.retain_mut(|(_, rem)| {
                *rem -= dt;
                *rem > 0.0
            });
            remaining_total += b.entries.len();
        }
        self.retained_labels.retain_mut(|(_, rem)| {
            *rem -= dt;
            *rem > 0.0
        });
        self.retained_segments = remaining_total;
    }

    #[inline]
    #[must_use]
    pub fn segment_count(&self) -> usize {
        self.immediate_segments + self.retained_segments + self.fixed_segments
    }

    #[inline]
    #[must_use]
    pub fn immediate_segment_count(&self) -> usize {
        self.immediate_segments
    }

    #[inline]
    #[must_use]
    pub fn retained_segment_count(&self) -> usize {
        self.retained_segments
    }

    #[inline]
    #[must_use]
    pub fn fixed_segment_count(&self) -> usize {
        self.fixed_segments
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.immediate_segments == 0 && self.retained_segments == 0 && self.fixed_segments == 0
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
    pub fn screen_bucket_count(&self) -> usize {
        self.buckets
            .iter()
            .filter(|b| b.key.space == DebugSpace::Screen && !b.segments.is_empty())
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

fn draw_bvh4_nodes(dd: &mut DebugDraw, bvh: &ClusteredBvh4, max_depth: i32) {
    if bvh.is_empty() || max_depth == 0 {
        return;
    }
    const PALETTE: [Color; 7] = [
        Color::RED,
        Color::ORANGE,
        Color::YELLOW,
        Color::GREEN,
        Color::CYAN,
        Color::BLUE,
        Color::MAGENTA,
    ];

    let nodes = bvh.nodes();
    if nodes.is_empty() {
        for aabb in bvh.cluster_bounds() {
            if aabb.is_valid() {
                dd.aabb(aabb.min, aabb.max, PALETTE[0]);
            }
        }
        return;
    }

    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    while let Some((node_idx, depth)) = stack.pop() {
        let Some(node) = nodes.get(node_idx) else {
            continue;
        };
        let color = PALETTE[depth % PALETTE.len()];
        for lane in 0..4 {
            let child = node.children[lane];
            if child == BVH4_EMPTY_CHILD {
                continue;
            }
            let center = Vec3::new(node.cx[lane], node.cy[lane], node.cz[lane]);
            let extents = Vec3::new(node.ex[lane], node.ey[lane], node.ez[lane]);
            dd.aabb(center - extents, center + extents, color);

            let is_leaf = (child & BVH4_LEAF_FLAG) != 0;
            let next_depth = depth + 1;
            if !is_leaf && (max_depth < 0 || (next_depth as i32) < max_depth) {
                stack.push((child as usize, next_depth));
            }
        }
    }
}

/// Built-in scene visualizers controlled by [`DebugDrawConfig`] (and matching `debug_draw.*` CVars).
///
/// Runs in `ScheduleLabel::PostUpdate` `.after(PostUpdateSet::BoundsAndSpatial)` so
/// `GlobalTransform`, `WorldBounds`, and `SceneSpatialIndex` reflect the current frame.
#[allow(clippy::type_complexity)]
pub fn debug_draw_visualizers_system(
    (config, spatial): (Res<DebugDrawConfig>, Res<SceneSpatialIndex>),
    mut dd: ResMut<DebugDraw>,
    (mut bounds_q, mut cameras_q): (
        QueryView<(&MeshRenderer, &WorldBounds)>,
        QueryView<(&GlobalTransform, &Camera)>,
    ),
    (mut dir_lights_q, mut point_lights_q, mut spot_lights_q): (
        QueryView<(&GlobalTransform, &DirectionalLight)>,
        QueryView<(&GlobalTransform, &PointLight)>,
        QueryView<(&GlobalTransform, &SpotLight)>,
    ),
) {
    if !config.enabled {
        return;
    }

    if config.show_grid {
        dd.grid(Vec3::ZERO, Vec3::Y, 1.0, 10, Color::rgba(90, 96, 110, 180));
    }

    if config.show_axes {
        dd.axes(Mat4::IDENTITY, 1.5);
    }

    if config.show_bounds {
        bounds_q.for_each_slices(|_, (renderers, bounds)| {
            for (mr, wb) in renderers.iter().zip(bounds.iter()) {
                if mr.visible
                    && wb.aabb.min.x <= wb.aabb.max.x
                    && wb.aabb.min.y <= wb.aabb.max.y
                    && wb.aabb.min.z <= wb.aabb.max.z
                {
                    dd.aabb(wb.aabb.min, wb.aabb.max, Color::CYAN);
                }
            }
        });
    }

    if config.show_bvh != 0 && spatial.is_synced() {
        draw_bvh4_nodes(&mut dd, spatial.static_bvh(), config.show_bvh);
        draw_bvh4_nodes(&mut dd, spatial.dynamic_bvh(), config.show_bvh);
    }

    if config.show_cameras {
        cameras_q.for_each_slices(|_, (transforms, cams)| {
            for (tf, cam) in transforms.iter().zip(cams.iter()) {
                if !cam.active || cam.view_id != ViewId(0) {
                    let color = if cam.view_id == SHADOW_VIEW_ID {
                        Color::ORANGE
                    } else if cam.active {
                        Color::YELLOW
                    } else {
                        Color::GRAY
                    };
                    dd.frustum(cam.view_projection(tf), color);
                }
            }
        });
    }

    if config.show_lights {
        dir_lights_q.for_each_slices(|_, (transforms, lights)| {
            for (tf, light) in transforms.iter().zip(lights.iter()) {
                if !light.enabled {
                    continue;
                }
                let origin = tf.translation();
                let dir = tf.forward();
                let color = Color::from_rgb_f32(light.color);
                dd.arrow(origin, origin + dir * 2.5, color);
                dd.point(origin, 0.15, color);
            }
        });

        point_lights_q.for_each_slices(|_, (transforms, lights)| {
            for (tf, light) in transforms.iter().zip(lights.iter()) {
                if !light.enabled {
                    continue;
                }
                let pos = tf.translation();
                let color = Color::from_rgb_f32(light.color);
                dd.point(pos, 0.15, color);
                dd.sphere(pos, light.range.max(0.05), color.with_alpha(140));
            }
        });

        spot_lights_q.for_each_slices(|_, (transforms, lights)| {
            for (tf, light) in transforms.iter().zip(lights.iter()) {
                if !light.enabled {
                    continue;
                }
                let apex = tf.translation();
                let dir = tf.forward();
                let range = light.range.max(0.1);
                let outer = light.outer_cone_angle.clamp(0.01, FRAC_PI_2 - 0.02);
                let radius = range * outer.tan();
                let color = Color::from_rgb_f32(light.color);
                dd.cone(apex, apex + dir * range, radius, color);
            }
        });

        // Also visualize the directional shadow ortho frustum if a SHADOW_VIEW_ID camera exists.
        if !config.show_cameras {
            cameras_q.for_each_slices(|_, (transforms, cams)| {
                for (tf, cam) in transforms.iter().zip(cams.iter()) {
                    if cam.active && cam.view_id == SHADOW_VIEW_ID {
                        dd.frustum(cam.view_projection(tf), Color::ORANGE);
                    }
                }
            });
        }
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

/// Projects queued world-space [`DebugDraw::label`] entries through the active main
/// camera and forwards visible labels into [`DebugText`].
///
/// Runs in `RenderSet::Extract` after [`extract_debug_view_system`] so labels are
/// batched before `text_upload_system` runs in `RenderSet::Upload`.
pub fn forward_debug_labels_system(
    debug_draw: Res<DebugDraw>,
    config: Res<DebugDrawConfig>,
    scale: Res<ViewportScale>,
    mut debug_text: ResMut<DebugText>,
) {
    if !config.enabled || !debug_draw.has_active_view {
        return;
    }
    let vp_logical = scale.viewport_logical();
    let vp = debug_draw.view_proj;

    let mut emit = |label: &DebugLabel| {
        if let Some(pos) = project_world_to_logical(vp, label.world_pos, vp_logical) {
            debug_text.print_colored(pos, &label.text, label.color.to_rgba_u8());
        }
    };

    for label in &debug_draw.labels {
        emit(label);
    }
    for (label, _) in &debug_draw.retained_labels {
        emit(label);
    }
    for label in &debug_draw.fixed_labels {
        emit(label);
    }
}

/// Clears `DebugLifetime::FixedTick` segments and labels at the start of each fixed step.
pub fn begin_fixed_tick_debug_draw_system(mut debug_draw: ResMut<DebugDraw>) {
    debug_draw.clear_fixed_tick();
}

#[allow(clippy::too_many_arguments)]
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

    // Merge immediate + live retained + fixed-tick segments per BucketKey.
    let mut merged_world: Vec<(BucketKey, f32, Vec<DebugSegment>)> = Vec::new();
    let mut merged_screen: Vec<(BucketKey, f32, Vec<DebugSegment>)> = Vec::new();

    let push_world = |merged: &mut Vec<(BucketKey, f32, Vec<DebugSegment>)>,
                      key: BucketKey,
                      thickness_px: f32,
                      segs: &[DebugSegment]| {
        if let Some((_, _, dst)) = merged.iter_mut().find(|(k, _, _)| *k == key) {
            dst.extend_from_slice(segs);
        } else {
            merged.push((key, (thickness_px * dpi).max(0.5), segs.to_vec()));
        }
    };

    if debug_draw.has_active_view {
        for b in &debug_draw.buckets {
            if b.key.space == DebugSpace::World && !b.segments.is_empty() {
                push_world(&mut merged_world, b.key, b.thickness_px, &b.segments);
            }
        }
        for fb in &debug_draw.fixed_buckets {
            if fb.key.space == DebugSpace::World && !fb.segments.is_empty() {
                push_world(&mut merged_world, fb.key, fb.thickness_px, &fb.segments);
            }
        }
        for rb in &debug_draw.retained {
            if rb.key.space == DebugSpace::World && !rb.entries.is_empty() {
                if let Some((_, _, segs)) = merged_world.iter_mut().find(|(k, _, _)| *k == rb.key) {
                    segs.extend(rb.entries.iter().map(|(s, _)| *s));
                } else {
                    merged_world.push((
                        rb.key,
                        (rb.thickness_px * dpi).max(0.5),
                        rb.entries.iter().map(|(s, _)| *s).collect(),
                    ));
                }
            }
        }
    }

    let scale_2d = |s: &DebugSegment| DebugSegment {
        a: [s.a[0] * dpi, s.a[1] * dpi, s.a[2]],
        color_a: s.color_a,
        b: [s.b[0] * dpi, s.b[1] * dpi, s.b[2]],
        color_b: s.color_b,
    };

    for b in &debug_draw.buckets {
        if b.key.space == DebugSpace::Screen && !b.segments.is_empty() {
            merged_screen.push((
                b.key,
                (b.thickness_px * dpi).max(0.5),
                b.segments.iter().map(scale_2d).collect(),
            ));
        }
    }
    for fb in &debug_draw.fixed_buckets {
        if fb.key.space == DebugSpace::Screen && !fb.segments.is_empty() {
            if let Some((_, _, segs)) = merged_screen.iter_mut().find(|(k, _, _)| *k == fb.key) {
                segs.extend(fb.segments.iter().map(scale_2d));
            } else {
                merged_screen.push((
                    fb.key,
                    (fb.thickness_px * dpi).max(0.5),
                    fb.segments.iter().map(scale_2d).collect(),
                ));
            }
        }
    }
    for rb in &debug_draw.retained {
        if rb.key.space == DebugSpace::Screen && !rb.entries.is_empty() {
            if let Some((_, _, segs)) = merged_screen.iter_mut().find(|(k, _, _)| *k == rb.key) {
                segs.extend(rb.entries.iter().map(|(s, _)| scale_2d(s)));
            } else {
                merged_screen.push((
                    rb.key,
                    (rb.thickness_px * dpi).max(0.5),
                    rb.entries.iter().map(|(s, _)| scale_2d(s)).collect(),
                ));
            }
        }
    }

    let world_batches: Vec<DebugWorldBatch<'_>> = merged_world
        .iter()
        .map(|(key, thickness_px, segs)| DebugWorldBatch {
            segments: segs,
            depth_mode: key.depth,
            thickness_px: *thickness_px,
        })
        .collect();

    let screen_batches: Vec<DebugScreenBatch<'_>> = merged_screen
        .iter()
        .map(|(_, thickness_px, segs)| DebugScreenBatch {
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

/// Clears immediate [`DebugDraw`] buckets and ticks/expires retained `Seconds(t)` entries
/// after submission (runs unconditionally, including CPU-only headless apps).
pub fn clear_debug_draw_system(time: Res<Time>, mut debug_draw: ResMut<DebugDraw>) {
    debug_draw.end_frame_tick(time.delta_secs());
}

fn register_debug_draw_console_bindings(app: &mut App) {
    let initial = app
        .world()
        .resource::<DebugDrawConfig>()
        .cloned()
        .unwrap_or_default();

    if let Some(cvars) = app.world_mut().resource_mut::<CVarRegistry>() {
        cvars.register_with_hook(
            "debug_draw.enabled",
            initial.enabled,
            "Enable or disable debug line and shape rendering",
            Some(Box::new(|world, val| {
                if let Some(v) = val.as_bool() {
                    if let Some(cfg) = world.resource_mut::<DebugDrawConfig>() {
                        cfg.enabled = v;
                    }
                    if let Some(dd) = world.resource_mut::<DebugDraw>() {
                        dd.enabled = v;
                    }
                }
            })),
        );
        cvars.register_with_hook(
            "debug_draw.depth_bias",
            initial.depth_bias,
            "Clip-space depth bias pulling 3D debug lines toward the camera",
            Some(Box::new(|world, val| {
                if let Some(v) = val.as_float()
                    && let Some(cfg) = world.resource_mut::<DebugDrawConfig>()
                {
                    cfg.depth_bias = v as f32;
                }
            })),
        );
        cvars.register_with_hook(
            "debug_draw.circle_segments",
            initial.circle_segments as i64,
            "Default segment count for debug circles, spheres, and round shapes",
            Some(Box::new(|world, val| {
                if let Some(v) = val.as_int() {
                    let segs = v.clamp(3, 256) as u32;
                    if let Some(cfg) = world.resource_mut::<DebugDrawConfig>() {
                        cfg.circle_segments = segs;
                    }
                    if let Some(dd) = world.resource_mut::<DebugDraw>() {
                        dd.circle_segments = segs;
                    }
                }
            })),
        );
        cvars.register_with_hook(
            "debug_draw.show_bounds",
            initial.show_bounds,
            "Draw WorldBounds AABBs for visible MeshRenderer entities",
            Some(Box::new(|world, val| {
                if let Some(v) = val.as_bool()
                    && let Some(cfg) = world.resource_mut::<DebugDrawConfig>()
                {
                    cfg.show_bounds = v;
                }
            })),
        );
        cvars.register_with_hook(
            "debug_draw.show_bvh",
            initial.show_bvh as i64,
            "Draw SceneSpatialIndex BVH4 nodes (0 = off, > 0 = max depth, < 0 = all depths)",
            Some(Box::new(|world, val| {
                if let Some(v) = val.as_int()
                    && let Some(cfg) = world.resource_mut::<DebugDrawConfig>()
                {
                    cfg.show_bvh = v.clamp(-1, 32) as i32;
                }
            })),
        );
        cvars.register_with_hook(
            "debug_draw.show_cameras",
            initial.show_cameras,
            "Draw frustums for inactive and non-main cameras",
            Some(Box::new(|world, val| {
                if let Some(v) = val.as_bool()
                    && let Some(cfg) = world.resource_mut::<DebugDrawConfig>()
                {
                    cfg.show_cameras = v;
                }
            })),
        );
        cvars.register_with_hook(
            "debug_draw.show_lights",
            initial.show_lights,
            "Draw directional, point, spot light gizmos and shadow frustums",
            Some(Box::new(|world, val| {
                if let Some(v) = val.as_bool()
                    && let Some(cfg) = world.resource_mut::<DebugDrawConfig>()
                {
                    cfg.show_lights = v;
                }
            })),
        );
        cvars.register_with_hook(
            "debug_draw.show_grid",
            initial.show_grid,
            "Draw a reference ground grid at the world origin",
            Some(Box::new(|world, val| {
                if let Some(v) = val.as_bool()
                    && let Some(cfg) = world.resource_mut::<DebugDrawConfig>()
                {
                    cfg.show_grid = v;
                }
            })),
        );
        cvars.register_with_hook(
            "debug_draw.show_axes",
            initial.show_axes,
            "Draw RGB world origin axes",
            Some(Box::new(|world, val| {
                if let Some(v) = val.as_bool()
                    && let Some(cfg) = world.resource_mut::<DebugDrawConfig>()
                {
                    cfg.show_axes = v;
                }
            })),
        );
    }

    if let Some(commands) = app.world_mut().resource_mut::<CommandRegistry>() {
        commands.register(
            "debug_draw.clear",
            "Clears all retained timed debug draw segments",
            "debug_draw.clear",
            |world, _args, out| {
                if let Some(dd) = world.resource_mut::<DebugDraw>() {
                    let cleared = dd.retained_segment_count();
                    dd.clear_retained();
                    out.info(format!("Cleared {cleared} retained debug draw segments."));
                }
                Ok(())
            },
        );
    }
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
        register_debug_draw_console_bindings(app);

        app.add_systems(
            ScheduleLabel::FixedUpdate,
            begin_fixed_tick_debug_draw_system.before(FixedUpdateSet::PrePhysics),
        )
        .add_systems(
            ScheduleLabel::PostUpdate,
            debug_draw_visualizers_system.after(PostUpdateSet::BoundsAndSpatial),
        )
        .add_systems(
            ScheduleLabel::Render,
            clear_debug_draw_system.in_set(RenderSet::Submit),
        );

        if app.world().contains_resource::<DebugText>() {
            app.add_systems(
                ScheduleLabel::Render,
                (extract_debug_view_system, forward_debug_labels_system)
                    .chain()
                    .in_set(RenderSet::Extract),
            );
        } else {
            app.add_systems(
                ScheduleLabel::Render,
                extract_debug_view_system.in_set(RenderSet::Extract),
            );
        }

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
    use crate::console::{execute_command_line, set_cvar_in_world};
    use crate::plugins::{
        ConsolePlugin, DefaultPlugins, GraphicsPlugin, MinimalPlugins, TaskPoolPlugin,
        ViewportRenderPlugin, WindowPlugin,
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
    fn full_shape_set_and_2d_routing() {
        let mut dd = DebugDraw::default();
        dd.polyline(&[Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z], Color::WHITE);
        assert_eq!(dd.segment_count(), 3);

        dd.clear();
        dd.line_loop(&[Vec3::ZERO, Vec3::X, Vec3::Y], Color::WHITE);
        assert_eq!(dd.segment_count(), 3);

        dd.clear();
        dd.arrow(Vec3::ZERO, Vec3::Y * 2.0, Color::YELLOW);
        assert_eq!(dd.segment_count(), 5); // shaft + 4 head fins

        dd.clear();
        dd.point(Vec3::ZERO, 0.25, Color::MAGENTA);
        assert_eq!(dd.segment_count(), 3);

        dd.clear();
        dd.obb(Mat4::IDENTITY, Color::CYAN);
        assert_eq!(dd.segment_count(), 12);

        dd.clear();
        dd.grid(Vec3::ZERO, Vec3::Y, 1.0, 2, Color::GRAY);
        assert_eq!(dd.segment_count(), 10); // 5 lines per axis

        dd.clear();
        dd.cylinder(Vec3::ZERO, Vec3::Y, 0.5, Color::GREEN);
        assert_eq!(dd.segment_count(), 24 * 2 + 4);

        dd.clear();
        dd.cone(Vec3::Y, Vec3::ZERO, 0.5, Color::ORANGE);
        assert_eq!(dd.segment_count(), 24 + 4);

        dd.clear();
        dd.capsule(Vec3::ZERO, Vec3::Y, 0.5, Color::BLUE);
        assert_eq!(dd.segment_count(), 24 * 2 + 4 + 4 * 12);

        dd.clear();
        dd.rect_2d([10.0, 20.0], [100.0, 50.0], Color::WHITE);
        dd.circle_2d_segments([50.0, 50.0], 10.0, 12, Color::RED);
        assert_eq!(dd.segment_count(), 16);
        assert_eq!(dd.world_bucket_count(), 0);
        assert_eq!(dd.screen_bucket_count(), 1);
    }

    #[test]
    fn seconds_lifetime_persists_and_expires_headlessly() {
        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(1)))
                .add(DebugDrawPlugin::default()),
        );

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();

        {
            let dd = built.world_mut().resource_mut::<DebugDraw>().unwrap();
            dd.line(Vec3::ZERO, Vec3::X, Color::RED); // Frame lifetime
            dd.with_style(DebugStyle::default().seconds(0.15), |dd| {
                dd.aabb(Vec3::ZERO, Vec3::ONE, Color::GREEN); // 12 retained segments
            });
            assert_eq!(dd.immediate_segment_count(), 1);
            assert_eq!(dd.retained_segment_count(), 12);
        }

        // Frame 1 (dt = 80ms < DEFAULT_MAX_DELTA): Frame cleared, retained survives (70ms left).
        built.update_with_delta(Duration::from_millis(80)).unwrap();
        {
            let dd = built.world().resource::<DebugDraw>().unwrap();
            assert_eq!(dd.immediate_segment_count(), 0);
            assert_eq!(dd.retained_segment_count(), 12);
        }

        // Frame 2 (dt = 80ms): total 160ms > 150ms -> retained expires cleanly.
        built.update_with_delta(Duration::from_millis(80)).unwrap();
        {
            let dd = built.world().resource::<DebugDraw>().unwrap();
            assert_eq!(dd.segment_count(), 0);
        }

        built.shutdown().unwrap();
    }

    #[test]
    fn cvar_integration_and_visualizers_work_regardless_of_plugin_order() {
        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(1)))
                .add(DebugDrawPlugin::default())
                .add(ConsolePlugin {
                    install_logger: false,
                    ..ConsolePlugin::default()
                }),
        );

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();

        // Spawn a point light so `debug_draw.show_lights` has something to draw.
        let light = spawn_spatial(built.world_mut(), Transform::from_xyz(1.0, 2.0, 3.0));
        built
            .world_mut()
            .add_component(light, PointLight::default())
            .unwrap();

        // Toggle CVars via CVarRegistry hook.
        set_cvar_in_world(built.world_mut(), "debug_draw.show_grid", "true").unwrap();
        set_cvar_in_world(built.world_mut(), "debug_draw.show_lights", "true").unwrap();
        {
            let cfg = built.world().resource::<DebugDrawConfig>().unwrap();
            assert!(cfg.show_grid);
            assert!(cfg.show_lights);
        }

        // Verify `debug_draw.clear` command clears retained segments.
        built
            .world_mut()
            .resource_mut::<DebugDraw>()
            .unwrap()
            .with_style(DebugStyle::default().seconds(5.0), |dd| {
                dd.line(Vec3::ZERO, Vec3::Y, Color::WHITE);
            });
        assert_eq!(
            built
                .world()
                .resource::<DebugDraw>()
                .unwrap()
                .retained_segment_count(),
            1
        );
        execute_command_line(built.world_mut(), "debug_draw.clear");
        assert_eq!(
            built
                .world()
                .resource::<DebugDraw>()
                .unwrap()
                .retained_segment_count(),
            0
        );

        built.update_with_delta(Duration::from_millis(16)).unwrap();
        built.shutdown().unwrap();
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
            dd.with_style(DebugStyle::default().xray().thickness(2.0), |dd| {
                dd.sphere(Vec3::ZERO, 0.5, Color::GREEN);
            });
            dd.with_style(DebugStyle::default().on_top().thickness(2.5), |dd| {
                dd.axes(Mat4::IDENTITY, 1.0);
            });
            dd.rect_2d([10.0, 10.0], [120.0, 40.0], Color::WHITE);
        });

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        {
            let frame = built.world().resource::<FrameDebugDraw>().unwrap();
            assert_eq!(frame.len(), 3, "expected Test + XRay + OnTop draw buckets");
            assert!(frame.pipelines.unwrap().depth.is_some());
            let overlay = built.world().resource::<FrameOverlay>().unwrap();
            assert_eq!(overlay.len(), 1, "expected 2D screen-space overlay packet");
        }
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        built.shutdown().unwrap();
    }

    #[test]
    fn fixed_tick_lifetime_persists_across_zero_tick_frames_and_clears_on_next_fixed_step() {
        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(1)))
                .add(DebugDrawPlugin::default()),
        );
        app.add_systems(
            ScheduleLabel::FixedUpdate,
            (|mut dd: ResMut<DebugDraw>| {
                dd.with_style(DebugStyle::default().fixed_tick(), |dd| {
                    dd.line(Vec3::ZERO, Vec3::Y, Color::GREEN);
                });
            })
            .in_set(FixedUpdateSet::Simulation),
        );

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();

        // Step 1: 20ms (> 16.67ms at 60Hz) triggers 1 fixed step -> 1 fixed segment kept after Submit.
        built.update_with_delta(Duration::from_millis(20)).unwrap();
        assert_eq!(
            built
                .world()
                .resource::<DebugDraw>()
                .unwrap()
                .fixed_segment_count(),
            1
        );

        // Step 2: 2ms (0 fixed steps) -> fixed-tick segment persists without flickering!
        built.update_with_delta(Duration::from_millis(2)).unwrap();
        assert_eq!(
            built
                .world()
                .resource::<DebugDraw>()
                .unwrap()
                .fixed_segment_count(),
            1
        );

        // Step 3: 20ms (1 fixed step) -> old cleared at PrePhysics, new emitted -> still exactly 1.
        built.update_with_delta(Duration::from_millis(20)).unwrap();
        assert_eq!(
            built
                .world()
                .resource::<DebugDraw>()
                .unwrap()
                .fixed_segment_count(),
            1
        );

        built.shutdown().unwrap();
    }

    #[test]
    fn bvh4_visualizer_emits_node_boxes_respecting_max_depth() {
        use replicant_gfx::{Aabb, Bvh4Input, DrawPhaseMask};

        let inputs: Vec<Bvh4Input> = (0..150)
            .map(|i| {
                let p = Vec3::new((i % 10) as f32 * 2.0, 0.0, (i / 10) as f32 * 2.0);
                Bvh4Input {
                    aabb: Aabb::new(p, p + Vec3::ONE),
                    phase_mask: DrawPhaseMask::OPAQUE,
                    item_index: i,
                }
            })
            .collect();
        let bvh = ClusteredBvh4::build(&inputs, None);
        assert!(!bvh.is_empty());

        let mut dd_off = DebugDraw::default();
        draw_bvh4_nodes(&mut dd_off, &bvh, 0);
        assert_eq!(dd_off.segment_count(), 0);

        let mut dd_depth1 = DebugDraw::default();
        draw_bvh4_nodes(&mut dd_depth1, &bvh, 1);
        assert!(dd_depth1.segment_count() >= 12);

        let mut dd_all = DebugDraw::default();
        draw_bvh4_nodes(&mut dd_all, &bvh, -1);
        assert!(dd_all.segment_count() >= dd_depth1.segment_count());
    }

    #[test]
    fn world_space_labels_project_and_forward_to_debug_text() {
        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(1)))
                .add(crate::plugins::TextPlugin::default())
                .add(DebugDrawPlugin::default()),
        );

        app.add_systems(ScheduleLabel::Startup, |world: &mut World| {
            let cam = spawn_spatial(
                world,
                Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
            );
            world
                .add_component(
                    cam,
                    Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0),
                )
                .unwrap();
        });

        app.add_systems(ScheduleLabel::Update, |mut dd: ResMut<DebugDraw>| {
            dd.label(Vec3::ZERO, "Origin", Color::WHITE); // In front -> visible
            dd.label(Vec3::new(0.0, 0.0, 10.0), "Behind", Color::RED); // Behind camera -> culled
        });

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();

        // Inspect projected position math directly too.
        let cam_tf = Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y);
        let cam = Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let vp = cam.view_projection(&GlobalTransform::from_mat4(cam_tf.to_mat4()));
        let center = project_world_to_logical(vp, Vec3::ZERO, Vec2::new(1280.0, 720.0))
            .expect("origin should project to screen center");
        assert!((center.x - 640.0).abs() < 1.0);
        assert!((center.y - 360.0).abs() < 1.0);
        assert!(project_world_to_logical(vp, Vec3::new(0.0, 0.0, 10.0), Vec2::new(1280.0, 720.0)).is_none());

        built.update_with_delta(Duration::from_millis(16)).unwrap();
        built.shutdown().unwrap();
    }
}
