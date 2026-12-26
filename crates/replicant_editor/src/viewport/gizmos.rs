//! 2D selection bounds, game `Camera2d` frame preview, `PointLight2d` radius rings,
//! and interactive 2D Translate / Rotate / Scale gizmos rendered via [`DebugDraw`].

use std::f32::consts::TAU;

use cerberus::ecs::{Entity, World};
use cerberus::scheduler::{Res, ResMut};
use glam::{Mat4, Quat, Vec2, Vec3};
use replicant::{
    Camera2d, Color, DebugDraw, GlobalTransform, LightOccluder2d, PointLight2d, ScalingMode2d,
    Sprite, Transform, ViewportScale,
};

use super::{EditorCamera2d, ViewportMode};
use crate::host::mode::EditorMode;
use crate::ui::color_util::light_gizmo_color;

/// Active 2D viewport manipulation tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GizmoTool {
    Select,
    #[default]
    Move,
    Rotate,
    Scale,
}

impl GizmoTool {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Select => "Select",
            Self::Move => "Move",
            Self::Rotate => "Rotate",
            Self::Scale => "Scale",
        }
    }
}

/// Coordinate space for viewport transformation gizmos.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GizmoSpace {
    #[default]
    World,
    Local,
}

impl GizmoSpace {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::World => "World",
            Self::Local => "Local",
        }
    }

    #[must_use]
    pub const fn toggle(self) -> Self {
        match self {
            Self::World => Self::Local,
            Self::Local => Self::World,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::World => "world",
            Self::Local => "local",
        }
    }

    #[must_use]
    pub fn from_str_lossy(s: &str) -> Self {
        if s.eq_ignore_ascii_case("local") {
            Self::Local
        } else {
            Self::World
        }
    }
}

/// Resolved 2D gizmo pivot and handle axis unit directions in world space.
///
/// Shared by gizmo drawing, hit-testing, and drag projection so visual handles
/// and motion directions always match 1:1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GizmoFrame2d {
    pub origin_world: Vec2,
    pub axis_x_world: Vec2,
    pub axis_y_world: Vec2,
}

impl GizmoFrame2d {
    #[must_use]
    pub fn from_global(gtf: &GlobalTransform, tool: GizmoTool, space: GizmoSpace) -> Self {
        let origin_world = gtf.translation().truncate();
        // Scale always operates along the entity's local axes because TRS cannot represent shear.
        let effective_space = match tool {
            GizmoTool::Scale => GizmoSpace::Local,
            _ => space,
        };
        let (axis_x_world, axis_y_world) = match effective_space {
            GizmoSpace::World => (Vec2::X, Vec2::Y),
            GizmoSpace::Local => (
                gtf.right().truncate().normalize_or(Vec2::X),
                gtf.up().truncate().normalize_or(Vec2::Y),
            ),
        };
        Self {
            origin_world,
            axis_x_world,
            axis_y_world,
        }
    }
}

/// Specific handle on the 2D gizmo being hovered or dragged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GizmoAxis {
    #[default]
    None,
    X,
    Y,
    XY,
    RotateRing,
}

/// ECS resource tracking active gizmo tool, coordinate space, selection mirror, and drag/hover handle.
#[derive(Debug, Clone, Default)]
pub struct EditorGizmoState {
    pub tool: GizmoTool,
    pub space: GizmoSpace,
    pub selected: Option<Entity>,
    pub active_axis: GizmoAxis,
}

/// Logical pixel length of the X/Y gizmo axes in screen space.
const GIZMO_AXIS_LEN_PX: f32 = 58.0;
/// Logical pixel radius of the rotation ring handle.
const GIZMO_ROTATE_RADIUS_PX: f32 = 52.0;
/// Logical pixel half-size of the center XY drag square.
const GIZMO_CENTER_BOX_PX: f32 = 9.0;
/// Logical pixel hit tolerance for gizmo handles.
const GIZMO_HIT_TOLERANCE_PX: f32 = 10.0;

/// Converts a unit 2D world-space direction into a unit logical-screen-space direction.
fn world_dir_to_screen(
    editor_cam: &EditorCamera2d,
    viewport_logical: Vec2,
    origin_world: Vec2,
    origin_px: Vec2,
    dir_world: Vec2,
    fallback: Vec2,
) -> Vec2 {
    let tip_px = editor_cam.world_to_screen(origin_world + dir_world, viewport_logical);
    (tip_px - origin_px).normalize_or(fallback)
}

/// Tests whether a logical pixel cursor position hits a handle on the selected entity's 2D gizmo.
#[must_use]
pub fn hit_test_gizmo_2d(
    world: &World,
    editor_cam: &EditorCamera2d,
    viewport_logical: Vec2,
    cursor_logical: Vec2,
    selected: Entity,
    tool: GizmoTool,
    space: GizmoSpace,
) -> GizmoAxis {
    if tool == GizmoTool::Select || !world.is_alive(selected) {
        return GizmoAxis::None;
    }
    let Some(gtf) = world.get::<GlobalTransform>(selected) else {
        return GizmoAxis::None;
    };
    let frame = GizmoFrame2d::from_global(gtf, tool, space);
    let origin_px = editor_cam.world_to_screen(frame.origin_world, viewport_logical);

    match tool {
        GizmoTool::Select => GizmoAxis::None,
        GizmoTool::Move | GizmoTool::Scale => {
            // Center XY handle
            if (cursor_logical.x - origin_px.x).abs() <= GIZMO_CENTER_BOX_PX
                && (cursor_logical.y - origin_px.y).abs() <= GIZMO_CENTER_BOX_PX
            {
                return GizmoAxis::XY;
            }
            let x_dir_px = world_dir_to_screen(
                editor_cam,
                viewport_logical,
                frame.origin_world,
                origin_px,
                frame.axis_x_world,
                Vec2::X,
            );
            let x_end = origin_px + x_dir_px * GIZMO_AXIS_LEN_PX;
            if point_to_segment_dist(cursor_logical, origin_px, x_end) <= GIZMO_HIT_TOLERANCE_PX {
                return GizmoAxis::X;
            }
            let y_dir_px = world_dir_to_screen(
                editor_cam,
                viewport_logical,
                frame.origin_world,
                origin_px,
                frame.axis_y_world,
                Vec2::NEG_Y,
            );
            let y_end = origin_px + y_dir_px * GIZMO_AXIS_LEN_PX;
            if point_to_segment_dist(cursor_logical, origin_px, y_end) <= GIZMO_HIT_TOLERANCE_PX {
                return GizmoAxis::Y;
            }
            GizmoAxis::None
        }
        GizmoTool::Rotate => {
            let dist = (cursor_logical - origin_px).length();
            if (dist - GIZMO_ROTATE_RADIUS_PX).abs() <= GIZMO_HIT_TOLERANCE_PX {
                GizmoAxis::RotateRing
            } else {
                GizmoAxis::None
            }
        }
    }
}

/// Computes the updated local [`Transform`] for a 2D gizmo drag from `initial_tf`,
/// converting world-space handle motion through `parent_world_mat` into parent-local space.
#[must_use]
pub fn apply_gizmo_drag_2d(
    tool: GizmoTool,
    axis: GizmoAxis,
    initial_tf: Transform,
    parent_world_mat: Mat4,
    frame: GizmoFrame2d,
    drag_start_world: Vec2,
    cursor_world: Vec2,
) -> Transform {
    let mut next = initial_tf;
    let raw_delta = cursor_world - drag_start_world;

    match tool {
        GizmoTool::Move => {
            let world_delta = match axis {
                GizmoAxis::X => frame.axis_x_world * raw_delta.dot(frame.axis_x_world),
                GizmoAxis::Y => frame.axis_y_world * raw_delta.dot(frame.axis_y_world),
                GizmoAxis::XY => raw_delta,
                _ => return initial_tf,
            };
            if parent_world_mat.determinant().abs() <= 1e-8 {
                return initial_tf;
            }
            let parent_world_inv = parent_world_mat.inverse();
            let local_delta =
                parent_world_inv.transform_vector3(Vec3::new(world_delta.x, world_delta.y, 0.0));
            if local_delta.is_finite() {
                next.translation.x = initial_tf.translation.x + local_delta.x;
                next.translation.y = initial_tf.translation.y + local_delta.y;
            }
        }
        GizmoTool::Scale => {
            let scale_sensitivity = 0.5;
            let dx = raw_delta.dot(frame.axis_x_world);
            let dy = raw_delta.dot(frame.axis_y_world);
            let (px_scale, py_scale) = if parent_world_mat.determinant().abs() > 1e-8 {
                let inv = parent_world_mat.inverse();
                let lx = inv
                    .transform_vector3(Vec3::new(frame.axis_x_world.x, frame.axis_x_world.y, 0.0))
                    .truncate()
                    .length();
                let ly = inv
                    .transform_vector3(Vec3::new(frame.axis_y_world.x, frame.axis_y_world.y, 0.0))
                    .truncate()
                    .length();
                (
                    if lx.is_finite() && lx > 1e-6 { lx } else { 1.0 },
                    if ly.is_finite() && ly > 1e-6 { ly } else { 1.0 },
                )
            } else {
                (1.0, 1.0)
            };
            match axis {
                GizmoAxis::X => {
                    next.scale.x =
                        (initial_tf.scale.x + dx * px_scale * scale_sensitivity).max(0.05);
                }
                GizmoAxis::Y => {
                    next.scale.y =
                        (initial_tf.scale.y + dy * py_scale * scale_sensitivity).max(0.05);
                }
                GizmoAxis::XY => {
                    let uniform = (dx * px_scale + dy * py_scale) * 0.5 * scale_sensitivity;
                    next.scale.x = (initial_tf.scale.x + uniform).max(0.05);
                    next.scale.y = (initial_tf.scale.y + uniform).max(0.05);
                }
                _ => {}
            }
        }
        GizmoTool::Rotate => {
            if axis == GizmoAxis::RotateRing {
                let v0 = drag_start_world - frame.origin_world;
                let v1 = cursor_world - frame.origin_world;
                if v0.length_squared() > 1e-6 && v1.length_squared() > 1e-6 {
                    let mut delta_angle = v0.angle_to(v1);
                    let parent_det_2d = parent_world_mat.x_axis.x * parent_world_mat.y_axis.y
                        - parent_world_mat.x_axis.y * parent_world_mat.y_axis.x;
                    if parent_det_2d < 0.0 {
                        delta_angle = -delta_angle;
                    }
                    next.rotation =
                        (Quat::from_rotation_z(delta_angle) * initial_tf.rotation).normalize();
                }
            }
        }
        GizmoTool::Select => {}
    }

    next
}

/// Draws 2D selection bounds, game `Camera2d` frame previews, `PointLight2d` radius rings,
/// and interactive TRS gizmos via [`DebugDraw`].
#[allow(clippy::type_complexity)]
pub fn draw_editor_2d_gizmos_system(
    (mode, editor_mode, editor_cam, gizmo, scale): (
        Res<ViewportMode>,
        Res<EditorMode>,
        Res<EditorCamera2d>,
        Res<EditorGizmoState>,
        Res<ViewportScale>,
    ),
    mut debug_draw: ResMut<DebugDraw>,
    (world_cam_query, light_query, occluder_query, mut sprite_query, mut gtf_query): (
        cerberus::ecs::QueryView<(Entity, &GlobalTransform, &Camera2d)>,
        cerberus::ecs::QueryView<(Entity, &GlobalTransform, &PointLight2d)>,
        cerberus::ecs::QueryView<(Entity, &GlobalTransform, &LightOccluder2d)>,
        cerberus::ecs::QueryView<(&GlobalTransform, &Sprite)>,
        cerberus::ecs::QueryView<&GlobalTransform>,
    ),
) {
    if *mode != ViewportMode::Mode2D || !editor_mode.is_edit() {
        return;
    }
    let logical = scale.viewport_logical();
    if logical.x <= 1.0 || logical.y <= 1.0 {
        return;
    }

    // 1. Game Camera2d viewport frame previews (skipping the active transient editor camera).
    let cam_color = Color::rgba(90, 210, 240, 200);
    for (entity, gtf, cam) in world_cam_query.iter() {
        if gizmo.selected != Some(entity) && cam.active {
            continue;
        }
        let half_world = estimate_camera_half_extents(cam, logical);
        let center = gtf.translation().truncate();
        draw_world_rect(&mut debug_draw, &editor_cam, logical, center, half_world, cam_color);
    }

    // 2. PointLight2d radius rings and spotlight cone wedges.
    for (entity, gtf, light) in light_query.iter() {
        let is_sel = gizmo.selected == Some(entity);
        let alpha = if is_sel { 230 } else { 110 };
        let color = if !light.enabled {
            Color::rgba(148, 163, 184, if is_sel { 180 } else { 80 })
        } else {
            light_gizmo_color(light.color, alpha)
        };
        let origin_world = gtf.translation().truncate();
        if light.is_spot() {
            let inner_alpha = if is_sel { 150 } else { 70 };
            let inner_color = if !light.enabled {
                Color::rgba(148, 163, 184, inner_alpha)
            } else {
                light_gizmo_color(light.color, inner_alpha)
            };
            let dir = gtf.right().truncate().normalize_or(Vec2::X);
            draw_world_spot_cone(
                &mut debug_draw,
                &editor_cam,
                logical,
                origin_world,
                dir,
                light.radius,
                light.inner_angle_rad,
                light.outer_angle_rad,
                color,
                inner_color,
            );
        } else {
            let center_px = editor_cam.world_to_screen(origin_world, logical);
            let radius_px = light.radius * editor_cam.pixels_per_unit();
            draw_screen_circle(&mut debug_draw, center_px, radius_px, 32, color);
        }
    }

    // 2b. LightOccluder2d segment wireframes.
    let mut resolved_segments = Vec::new();
    for (entity, gtf, occluder) in occluder_query.iter() {
        let sprite = sprite_query.get(entity).map(|(_, s)| s);
        occluder.resolve_segments(sprite, &mut resolved_segments);
        if resolved_segments.is_empty() {
            continue;
        }
        let is_sel = gizmo.selected == Some(entity);
        let color = if !occluder.enabled {
            Color::rgba(148, 163, 184, 90)
        } else if is_sel {
            Color::rgba(251, 146, 60, 240)
        } else {
            Color::rgba(56, 189, 248, 150)
        };
        let mat = gtf.to_mat4();
        for &[la, lb] in &resolved_segments {
            let wa = mat.transform_point3(Vec3::new(la.x, la.y, 0.0)).truncate();
            let wb = mat.transform_point3(Vec3::new(lb.x, lb.y, 0.0)).truncate();
            let pa = editor_cam.world_to_screen(wa, logical);
            let pb = editor_cam.world_to_screen(wb, logical);
            debug_draw.line_2d(pa, pb, color);
        }
    }

    // 3. Selected entity bounding box + TRS gizmo.
    let Some(selected) = gizmo.selected else {
        return;
    };
    let Some(sel_gtf) = gtf_query.get(selected) else {
        return;
    };

    let sel_color = Color::rgba(255, 196, 61, 240);
    if let Some((_, sprite)) = sprite_query.get(selected) {
        let size = sprite.custom_size.unwrap_or(Vec2::ONE);
        let min = Vec2::new(-sprite.anchor.x * size.x, -sprite.anchor.y * size.y);
        let max = Vec2::new((1.0 - sprite.anchor.x) * size.x, (1.0 - sprite.anchor.y) * size.y);
        let mat = sel_gtf.to_mat4();
        let corners_world = [
            mat.transform_point3(Vec3::new(min.x, min.y, 0.0)).truncate(),
            mat.transform_point3(Vec3::new(max.x, min.y, 0.0)).truncate(),
            mat.transform_point3(Vec3::new(max.x, max.y, 0.0)).truncate(),
            mat.transform_point3(Vec3::new(min.x, max.y, 0.0)).truncate(),
        ];
        let corners_px: [Vec2; 4] =
            corners_world.map(|w| editor_cam.world_to_screen(w, logical));
        for i in 0..4 {
            debug_draw.line_2d(corners_px[i], corners_px[(i + 1) % 4], sel_color);
        }
    } else {
        let center_px = editor_cam.world_to_screen(sel_gtf.translation().truncate(), logical);
        draw_screen_rect(&mut debug_draw, center_px, Vec2::splat(12.0), sel_color);
    }

    let frame = GizmoFrame2d::from_global(sel_gtf, gizmo.tool, gizmo.space);
    let origin_px = editor_cam.world_to_screen(frame.origin_world, logical);
    let x_dir_px = world_dir_to_screen(
        &editor_cam,
        logical,
        frame.origin_world,
        origin_px,
        frame.axis_x_world,
        Vec2::X,
    );
    let y_dir_px = world_dir_to_screen(
        &editor_cam,
        logical,
        frame.origin_world,
        origin_px,
        frame.axis_y_world,
        Vec2::NEG_Y,
    );
    draw_trs_gizmo(
        &mut debug_draw,
        origin_px,
        x_dir_px,
        y_dir_px,
        gizmo.tool,
        gizmo.active_axis,
    );
}

fn draw_trs_gizmo(
    debug_draw: &mut DebugDraw,
    origin: Vec2,
    x_dir_px: Vec2,
    y_dir_px: Vec2,
    tool: GizmoTool,
    active: GizmoAxis,
) {
    let x_color = if active == GizmoAxis::X {
        Color::rgba(255, 255, 120, 255)
    } else {
        Color::rgba(239, 68, 68, 255)
    };
    let y_color = if active == GizmoAxis::Y {
        Color::rgba(255, 255, 120, 255)
    } else {
        Color::rgba(34, 197, 94, 255)
    };
    let xy_color = if active == GizmoAxis::XY {
        Color::rgba(255, 255, 160, 255)
    } else {
        Color::rgba(250, 204, 21, 235)
    };
    let rot_color = if active == GizmoAxis::RotateRing {
        Color::rgba(255, 255, 140, 255)
    } else {
        Color::rgba(56, 189, 248, 235)
    };

    match tool {
        GizmoTool::Select => {}
        GizmoTool::Move => {
            let x_end = origin + x_dir_px * GIZMO_AXIS_LEN_PX;
            let x_perp = Vec2::new(-x_dir_px.y, x_dir_px.x);
            debug_draw.line_2d(origin, x_end, x_color);
            debug_draw.line_2d(x_end, x_end - x_dir_px * 8.0 + x_perp * 5.0, x_color);
            debug_draw.line_2d(x_end, x_end - x_dir_px * 8.0 - x_perp * 5.0, x_color);

            let y_end = origin + y_dir_px * GIZMO_AXIS_LEN_PX;
            let y_perp = Vec2::new(-y_dir_px.y, y_dir_px.x);
            debug_draw.line_2d(origin, y_end, y_color);
            debug_draw.line_2d(y_end, y_end - y_dir_px * 8.0 + y_perp * 5.0, y_color);
            debug_draw.line_2d(y_end, y_end - y_dir_px * 8.0 - y_perp * 5.0, y_color);

            draw_screen_rect(debug_draw, origin, Vec2::splat(GIZMO_CENTER_BOX_PX), xy_color);
        }
        GizmoTool::Scale => {
            let x_end = origin + x_dir_px * GIZMO_AXIS_LEN_PX;
            debug_draw.line_2d(origin, x_end, x_color);
            draw_oriented_screen_square(debug_draw, x_end, x_dir_px, 5.0, x_color);

            let y_end = origin + y_dir_px * GIZMO_AXIS_LEN_PX;
            debug_draw.line_2d(origin, y_end, y_color);
            draw_oriented_screen_square(debug_draw, y_end, y_dir_px, 5.0, y_color);

            draw_screen_rect(debug_draw, origin, Vec2::splat(GIZMO_CENTER_BOX_PX), xy_color);
        }
        GizmoTool::Rotate => {
            draw_screen_circle(debug_draw, origin, GIZMO_ROTATE_RADIUS_PX, 36, rot_color);
            debug_draw.line_2d(
                origin,
                origin + x_dir_px * GIZMO_ROTATE_RADIUS_PX,
                Color::rgba(148, 163, 184, 180),
            );
        }
    }
}

fn draw_oriented_screen_square(
    debug_draw: &mut DebugDraw,
    center: Vec2,
    dir: Vec2,
    half: f32,
    color: Color,
) {
    let perp = Vec2::new(-dir.y, dir.x);
    let a = dir * half;
    let b = perp * half;
    let pts = [
        center - a - b,
        center + a - b,
        center + a + b,
        center - a + b,
    ];
    for i in 0..4 {
        debug_draw.line_2d(pts[i], pts[(i + 1) % 4], color);
    }
}

fn estimate_camera_half_extents(cam: &Camera2d, viewport_logical: Vec2) -> Vec2 {
    let aspect = (viewport_logical.x / viewport_logical.y.max(1.0)).max(0.1);
    match cam.scaling {
        ScalingMode2d::FixedHeight(h) => Vec2::new(h * aspect * 0.5, h * 0.5),
        ScalingMode2d::FixedWidth(w) => Vec2::new(w * 0.5, (w / aspect) * 0.5),
        ScalingMode2d::PixelsPerUnit { ppu, zoom, .. } => {
            let eff = (ppu * zoom).max(0.001);
            viewport_logical * (0.5 / eff)
        }
    }
}

fn draw_world_rect(
    debug_draw: &mut DebugDraw,
    editor_cam: &EditorCamera2d,
    logical: Vec2,
    center: Vec2,
    half: Vec2,
    color: Color,
) {
    let pts = [
        editor_cam.world_to_screen(center + Vec2::new(-half.x, -half.y), logical),
        editor_cam.world_to_screen(center + Vec2::new(half.x, -half.y), logical),
        editor_cam.world_to_screen(center + Vec2::new(half.x, half.y), logical),
        editor_cam.world_to_screen(center + Vec2::new(-half.x, half.y), logical),
    ];
    for i in 0..4 {
        debug_draw.line_2d(pts[i], pts[(i + 1) % 4], color);
    }
}

fn draw_screen_rect(debug_draw: &mut DebugDraw, center: Vec2, half: Vec2, color: Color) {
    let pts = [
        center + Vec2::new(-half.x, -half.y),
        center + Vec2::new(half.x, -half.y),
        center + Vec2::new(half.x, half.y),
        center + Vec2::new(-half.x, half.y),
    ];
    for i in 0..4 {
        debug_draw.line_2d(pts[i], pts[(i + 1) % 4], color);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_world_spot_cone(
    debug_draw: &mut DebugDraw,
    editor_cam: &EditorCamera2d,
    logical: Vec2,
    origin: Vec2,
    dir: Vec2,
    radius: f32,
    inner_angle_rad: f32,
    outer_angle_rad: f32,
    outer_color: Color,
    inner_color: Color,
) {
    if radius <= 1e-4 || outer_angle_rad <= 1e-4 {
        return;
    }
    let outer = outer_angle_rad.clamp(1e-4, std::f32::consts::PI);
    let inner = inner_angle_rad.clamp(0.0, outer);
    let base_angle = dir.y.atan2(dir.x);
    let a_min = base_angle - outer;
    let a_max = base_angle + outer;

    let origin_px = editor_cam.world_to_screen(origin, logical);
    let p_min_px = editor_cam.world_to_screen(
        origin + Vec2::new(a_min.cos(), a_min.sin()) * radius,
        logical,
    );
    let p_max_px = editor_cam.world_to_screen(
        origin + Vec2::new(a_max.cos(), a_max.sin()) * radius,
        logical,
    );

    // Outer cone boundary rays.
    debug_draw.line_2d(origin_px, p_min_px, outer_color);
    debug_draw.line_2d(origin_px, p_max_px, outer_color);

    // Outer circular arc.
    let segments = ((outer / std::f32::consts::PI) * 32.0)
        .ceil()
        .clamp(6.0, 32.0) as usize;
    let mut prev = p_min_px;
    for i in 1..=segments {
        let t = i as f32 / segments as f32;
        let angle = a_min + t * (a_max - a_min);
        let next = editor_cam.world_to_screen(
            origin + Vec2::new(angle.cos(), angle.sin()) * radius,
            logical,
        );
        debug_draw.line_2d(prev, next, outer_color);
        prev = next;
    }

    // Inner cone boundary rays when distinct from outer cone.
    if inner > 1e-3 && inner < outer - 1e-3 {
        let ia_min = base_angle - inner;
        let ia_max = base_angle + inner;
        let ip_min_px = editor_cam.world_to_screen(
            origin + Vec2::new(ia_min.cos(), ia_min.sin()) * radius,
            logical,
        );
        let ip_max_px = editor_cam.world_to_screen(
            origin + Vec2::new(ia_max.cos(), ia_max.sin()) * radius,
            logical,
        );
        debug_draw.line_2d(origin_px, ip_min_px, inner_color);
        debug_draw.line_2d(origin_px, ip_max_px, inner_color);
    }

    // Center aim direction arrow along local +X.
    let tip_world = origin + dir * (radius * 0.35).min(2.0);
    let tip_px = editor_cam.world_to_screen(tip_world, logical);
    debug_draw.line_2d(origin_px, tip_px, outer_color);
    let seg = tip_px - origin_px;
    let seg_len = seg.length();
    if seg_len > 6.0 {
        let fwd = seg / seg_len;
        let perp = Vec2::new(-fwd.y, fwd.x);
        debug_draw.line_2d(tip_px, tip_px - fwd * 7.0 + perp * 4.0, outer_color);
        debug_draw.line_2d(tip_px, tip_px - fwd * 7.0 - perp * 4.0, outer_color);
    }
}

fn draw_screen_circle(
    debug_draw: &mut DebugDraw,
    center: Vec2,
    radius: f32,
    segments: usize,
    color: Color,
) {
    if radius <= 1.0 || segments < 3 {
        return;
    }
    let mut prev = center + Vec2::new(radius, 0.0);
    for i in 1..=segments {
        let angle = (i as f32 / segments as f32) * TAU;
        let next = center + Vec2::new(angle.cos() * radius, angle.sin() * radius);
        debug_draw.line_2d(prev, next, color);
        prev = next;
    }
}

fn point_to_segment_dist(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-6 {
        return (p - a).length();
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    (p - (a + ab * t)).length()
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    use replicant::{compute_world_mat4, parent_world_mat4, set_parent, spawn_spatial};

    use super::*;

    fn assert_vec2_near(actual: Vec2, expected: Vec2, eps: f32) {
        let diff = (actual - expected).length();
        assert!(
            diff <= eps,
            "expected {expected:?}, got {actual:?} (diff {diff} > {eps})"
        );
    }

    #[test]
    fn move_child_of_rotated_parent_in_world_and_local_space() {
        let mut world = World::new();
        // Parent rotated +90 deg around Z and offset to (5, 3).
        let parent_tf = Transform::from_xyz(5.0, 3.0, 0.0)
            .with_rotation(Quat::from_rotation_z(FRAC_PI_2));
        let child_tf = Transform::from_xyz(1.0, 2.0, 0.0)
            .with_rotation(Quat::from_rotation_z(FRAC_PI_4));

        let parent = spawn_spatial(&mut world, parent_tf);
        let child = spawn_spatial(&mut world, child_tf);
        set_parent(&mut world, child, parent).unwrap();

        let parent_mat = parent_world_mat4(&world, child);
        let child_global = GlobalTransform::from_mat4(compute_world_mat4(&world, child));
        let start_world = child_global.translation().truncate();

        // 1. World mode: drag +X handle by (+2.0, +0.75) -> world position must move strictly (+2.0, 0.0).
        let frame_world = GizmoFrame2d::from_global(&child_global, GizmoTool::Move, GizmoSpace::World);
        let next_world = apply_gizmo_drag_2d(
            GizmoTool::Move,
            GizmoAxis::X,
            child_tf,
            parent_mat,
            frame_world,
            start_world,
            start_world + Vec2::new(2.0, 0.75),
        );
        let new_world_pos = (parent_mat * next_world.to_mat4()).w_axis.truncate().truncate();
        assert_vec2_near(new_world_pos, start_world + Vec2::new(2.0, 0.0), 1e-4);

        // 2. World mode: drag +Y handle by (-1.5, +3.0) -> world position must move strictly (0.0, +3.0).
        let next_world_y = apply_gizmo_drag_2d(
            GizmoTool::Move,
            GizmoAxis::Y,
            child_tf,
            parent_mat,
            frame_world,
            start_world,
            start_world + Vec2::new(-1.5, 3.0),
        );
        let new_world_pos_y = (parent_mat * next_world_y.to_mat4()).w_axis.truncate().truncate();
        assert_vec2_near(new_world_pos_y, start_world + Vec2::new(0.0, 3.0), 1e-4);

        // 3. Local mode: child's local +X is rotated by 90 + 45 = 135 deg in world space.
        let frame_local = GizmoFrame2d::from_global(&child_global, GizmoTool::Move, GizmoSpace::Local);
        let expected_local_x = Vec2::new((FRAC_PI_2 + FRAC_PI_4).cos(), (FRAC_PI_2 + FRAC_PI_4).sin());
        assert_vec2_near(frame_local.axis_x_world, expected_local_x, 1e-4);

        let drag_delta = expected_local_x * 2.5 + Vec2::new(-expected_local_x.y, expected_local_x.x) * 1.2;
        let next_local = apply_gizmo_drag_2d(
            GizmoTool::Move,
            GizmoAxis::X,
            child_tf,
            parent_mat,
            frame_local,
            start_world,
            start_world + drag_delta,
        );
        let new_local_world_pos = (parent_mat * next_local.to_mat4()).w_axis.truncate().truncate();
        assert_vec2_near(new_local_world_pos, start_world + expected_local_x * 2.5, 1e-4);
    }

    #[test]
    fn move_under_non_uniform_scaled_rotated_and_mirrored_parent() {
        // Parent rotated 45 deg with non-uniform scale (2.0, 0.5).
        let parent_mat = Transform::from_xyz(-2.0, 4.0, 0.0)
            .with_rotation(Quat::from_rotation_z(FRAC_PI_4))
            .with_scale(Vec3::new(2.0, 0.5, 1.0))
            .to_mat4();
        let child_tf = Transform::from_xyz(0.5, -1.0, 2.5);
        let child_global = GlobalTransform::from_mat4(parent_mat * child_tf.to_mat4());
        let start_world = child_global.translation().truncate();

        let frame = GizmoFrame2d::from_global(&child_global, GizmoTool::Move, GizmoSpace::World);
        let delta = Vec2::new(3.0, -1.5);
        let next = apply_gizmo_drag_2d(
            GizmoTool::Move,
            GizmoAxis::XY,
            child_tf,
            parent_mat,
            frame,
            start_world,
            start_world + delta,
        );
        let new_world_pos = (parent_mat * next.to_mat4()).w_axis.truncate().truncate();
        assert_vec2_near(new_world_pos, start_world + delta, 1e-4);
        assert!((next.translation.z - child_tf.translation.z).abs() < 1e-6);

        // Mirrored parent: scale = (-1, 1), rotated 180 deg.
        let mirrored_parent = Transform::IDENTITY
            .with_rotation(Quat::from_rotation_z(PI))
            .with_scale(Vec3::new(-1.0, 1.0, 1.0))
            .to_mat4();
        let m_global = GlobalTransform::from_mat4(mirrored_parent * child_tf.to_mat4());
        let m_start = m_global.translation().truncate();
        let m_frame = GizmoFrame2d::from_global(&m_global, GizmoTool::Move, GizmoSpace::World);
        let m_next = apply_gizmo_drag_2d(
            GizmoTool::Move,
            GizmoAxis::X,
            child_tf,
            mirrored_parent,
            m_frame,
            m_start,
            m_start + Vec2::new(1.5, 0.0),
        );
        let m_world_pos = (mirrored_parent * m_next.to_mat4()).w_axis.truncate().truncate();
        assert_vec2_near(m_world_pos, m_start + Vec2::new(1.5, 0.0), 1e-4);
    }

    #[test]
    fn move_under_degenerate_zero_scale_parent_is_safe_noop() {
        let zero_parent = Transform::from_scale(Vec3::new(0.0, 0.0, 1.0)).to_mat4();
        let child_tf = Transform::from_xyz(1.0, 2.0, 0.0);
        let frame = GizmoFrame2d {
            origin_world: Vec2::ZERO,
            axis_x_world: Vec2::X,
            axis_y_world: Vec2::Y,
        };
        let next = apply_gizmo_drag_2d(
            GizmoTool::Move,
            GizmoAxis::XY,
            child_tf,
            zero_parent,
            frame,
            Vec2::ZERO,
            Vec2::new(5.0, 5.0),
        );
        assert_eq!(next, child_tf);
    }

    #[test]
    fn rotate_uses_world_pivot_and_handles_mirrored_parent() {
        // Parent translated far away so local origin != world origin.
        let parent_mat = Transform::from_xyz(10.0, -5.0, 0.0)
            .with_rotation(Quat::from_rotation_z(FRAC_PI_2))
            .to_mat4();
        let child_tf = Transform::from_xyz(2.0, 0.0, 0.0);
        let child_global = GlobalTransform::from_mat4(parent_mat * child_tf.to_mat4());
        let pivot = child_global.translation().truncate();
        let frame = GizmoFrame2d::from_global(&child_global, GizmoTool::Rotate, GizmoSpace::World);

        // Drag +90 deg CCW around world pivot.
        let next = apply_gizmo_drag_2d(
            GizmoTool::Rotate,
            GizmoAxis::RotateRing,
            child_tf,
            parent_mat,
            frame,
            pivot + Vec2::new(1.0, 0.0),
            pivot + Vec2::new(0.0, 1.0),
        );
        let new_global = GlobalTransform::from_mat4(parent_mat * next.to_mat4());
        // Initial world right was +Y (from parent +90 deg); after +90 deg CCW it must be -X.
        assert_vec2_near(new_global.right().truncate(), Vec2::NEG_X, 1e-4);

        // Mirrored parent: CCW drag in world space must still rotate child's world +X CCW.
        let mirrored_parent = Transform::from_scale(Vec3::new(-1.0, 1.0, 1.0)).to_mat4();
        let m_global = GlobalTransform::from_mat4(mirrored_parent * child_tf.to_mat4());
        let m_pivot = m_global.translation().truncate();
        let m_frame = GizmoFrame2d::from_global(&m_global, GizmoTool::Rotate, GizmoSpace::World);
        let m_next = apply_gizmo_drag_2d(
            GizmoTool::Rotate,
            GizmoAxis::RotateRing,
            child_tf,
            mirrored_parent,
            m_frame,
            m_pivot + Vec2::new(1.0, 0.0),
            m_pivot + Vec2::new(0.0, 1.0),
        );
        let m_new_global = GlobalTransform::from_mat4(mirrored_parent * m_next.to_mat4());
        // Initial world right under scale(-1, 1) was -X; rotating +90 deg CCW maps -X to -Y.
        assert_vec2_near(m_new_global.right().truncate(), Vec2::NEG_Y, 1e-4);
    }

    #[test]
    fn scale_always_uses_local_axes_and_hit_test_matches_orientation() {
        let mut world = World::new();
        let entity = spawn_spatial(
            &mut world,
            Transform::IDENTITY.with_rotation(Quat::from_rotation_z(FRAC_PI_2)),
        );
        // Propagate GlobalTransform manually for unit test.
        let gtf = GlobalTransform::from_transform(world.get::<Transform>(entity).unwrap());
        *world.get_mut::<GlobalTransform>(entity).unwrap() = gtf;

        let cam = EditorCamera2d::default();
        let viewport = Vec2::new(800.0, 600.0);
        let origin_px = cam.world_to_screen(Vec2::ZERO, viewport);

        // In Local mode with +90 deg rotation, local +X points UP on screen (0, -len)
        // and local +Y points LEFT on screen (-len, 0).
        let hit_up = hit_test_gizmo_2d(
            &world,
            &cam,
            viewport,
            origin_px + Vec2::new(0.0, -40.0),
            entity,
            GizmoTool::Move,
            GizmoSpace::Local,
        );
        assert_eq!(hit_up, GizmoAxis::X);

        let hit_left = hit_test_gizmo_2d(
            &world,
            &cam,
            viewport,
            origin_px + Vec2::new(-40.0, 0.0),
            entity,
            GizmoTool::Move,
            GizmoSpace::Local,
        );
        assert_eq!(hit_left, GizmoAxis::Y);

        // Right on screen (+40, 0) should NOT hit in Local mode, but DOES hit X in World mode.
        let miss_right_local = hit_test_gizmo_2d(
            &world,
            &cam,
            viewport,
            origin_px + Vec2::new(40.0, 0.0),
            entity,
            GizmoTool::Move,
            GizmoSpace::Local,
        );
        assert_eq!(miss_right_local, GizmoAxis::None);

        let hit_right_world = hit_test_gizmo_2d(
            &world,
            &cam,
            viewport,
            origin_px + Vec2::new(40.0, 0.0),
            entity,
            GizmoTool::Move,
            GizmoSpace::World,
        );
        assert_eq!(hit_right_world, GizmoAxis::X);

        // Scale tool uses Local axes even when GizmoSpace::World is active.
        let hit_scale_up = hit_test_gizmo_2d(
            &world,
            &cam,
            viewport,
            origin_px + Vec2::new(0.0, -40.0),
            entity,
            GizmoTool::Scale,
            GizmoSpace::World,
        );
        assert_eq!(hit_scale_up, GizmoAxis::X);
    }
}
