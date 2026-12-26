//! 2D selection bounds, game `Camera2d` frame preview, `PointLight2d` radius rings,
//! and interactive 2D Translate / Rotate / Scale gizmos rendered via [`DebugDraw`].

use std::f32::consts::TAU;

use cerberus::ecs::{Entity, World};
use cerberus::scheduler::{Res, ResMut};
use glam::{Quat, Vec2, Vec3};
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

/// ECS resource tracking active gizmo tool, selection mirror, and drag/hover handle.
#[derive(Debug, Clone, Default)]
pub struct EditorGizmoState {
    pub tool: GizmoTool,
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

/// Tests whether a logical pixel cursor position hits a handle on the selected entity's 2D gizmo.
#[must_use]
pub fn hit_test_gizmo_2d(
    world: &World,
    editor_cam: &EditorCamera2d,
    viewport_logical: Vec2,
    cursor_logical: Vec2,
    selected: Entity,
    tool: GizmoTool,
) -> GizmoAxis {
    if tool == GizmoTool::Select || !world.is_alive(selected) {
        return GizmoAxis::None;
    }
    let Some(gtf) = world.get::<GlobalTransform>(selected) else {
        return GizmoAxis::None;
    };
    let origin_world = gtf.translation().truncate();
    let origin_px = editor_cam.world_to_screen(origin_world, viewport_logical);

    match tool {
        GizmoTool::Select => GizmoAxis::None,
        GizmoTool::Move | GizmoTool::Scale => {
            // Center XY handle
            if (cursor_logical.x - origin_px.x).abs() <= GIZMO_CENTER_BOX_PX
                && (cursor_logical.y - origin_px.y).abs() <= GIZMO_CENTER_BOX_PX
            {
                return GizmoAxis::XY;
            }
            // +X axis handle (right on screen)
            let x_end = origin_px + Vec2::new(GIZMO_AXIS_LEN_PX, 0.0);
            if point_to_segment_dist(cursor_logical, origin_px, x_end) <= GIZMO_HIT_TOLERANCE_PX {
                return GizmoAxis::X;
            }
            // +Y axis handle (up on screen = -Y in logical pixels)
            let y_end = origin_px + Vec2::new(0.0, -GIZMO_AXIS_LEN_PX);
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

/// Computes the updated local [`Transform`] for a 2D gizmo drag from `initial_tf`.
#[must_use]
pub fn apply_gizmo_drag_2d(
    tool: GizmoTool,
    axis: GizmoAxis,
    initial_tf: Transform,
    drag_start_world: Vec2,
    cursor_world: Vec2,
) -> Transform {
    let mut next = initial_tf;
    let delta = cursor_world - drag_start_world;

    match tool {
        GizmoTool::Move => match axis {
            GizmoAxis::X => next.translation.x += delta.x,
            GizmoAxis::Y => next.translation.y += delta.y,
            GizmoAxis::XY => {
                next.translation.x += delta.x;
                next.translation.y += delta.y;
            }
            _ => {}
        },
        GizmoTool::Scale => {
            let scale_sensitivity = 0.5;
            match axis {
                GizmoAxis::X => {
                    next.scale.x = (initial_tf.scale.x + delta.x * scale_sensitivity).max(0.05);
                }
                GizmoAxis::Y => {
                    next.scale.y = (initial_tf.scale.y + delta.y * scale_sensitivity).max(0.05);
                }
                GizmoAxis::XY => {
                    let uniform = (delta.x + delta.y) * 0.5 * scale_sensitivity;
                    next.scale.x = (initial_tf.scale.x + uniform).max(0.05);
                    next.scale.y = (initial_tf.scale.y + uniform).max(0.05);
                }
                _ => {}
            }
        }
        GizmoTool::Rotate => {
            if axis == GizmoAxis::RotateRing {
                let origin = initial_tf.translation.truncate();
                let v0 = drag_start_world - origin;
                let v1 = cursor_world - origin;
                if v0.length_squared() > 1e-6 && v1.length_squared() > 1e-6 {
                    let a0 = v0.y.atan2(v0.x);
                    let a1 = v1.y.atan2(v1.x);
                    let (_, _, base_z) = initial_tf.rotation.to_euler(glam::EulerRot::XYZ);
                    next.rotation = Quat::from_rotation_z(base_z + (a1 - a0));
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

    let origin_px = editor_cam.world_to_screen(sel_gtf.translation().truncate(), logical);
    draw_trs_gizmo(&mut debug_draw, origin_px, gizmo.tool, gizmo.active_axis);
}

fn draw_trs_gizmo(
    debug_draw: &mut DebugDraw,
    origin: Vec2,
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
            let x_end = origin + Vec2::new(GIZMO_AXIS_LEN_PX, 0.0);
            debug_draw.line_2d(origin, x_end, x_color);
            debug_draw.line_2d(x_end, x_end + Vec2::new(-8.0, -5.0), x_color);
            debug_draw.line_2d(x_end, x_end + Vec2::new(-8.0, 5.0), x_color);

            let y_end = origin + Vec2::new(0.0, -GIZMO_AXIS_LEN_PX);
            debug_draw.line_2d(origin, y_end, y_color);
            debug_draw.line_2d(y_end, y_end + Vec2::new(-5.0, 8.0), y_color);
            debug_draw.line_2d(y_end, y_end + Vec2::new(5.0, 8.0), y_color);

            draw_screen_rect(debug_draw, origin, Vec2::splat(GIZMO_CENTER_BOX_PX), xy_color);
        }
        GizmoTool::Scale => {
            let x_end = origin + Vec2::new(GIZMO_AXIS_LEN_PX, 0.0);
            debug_draw.line_2d(origin, x_end, x_color);
            draw_screen_rect(debug_draw, x_end, Vec2::splat(5.0), x_color);

            let y_end = origin + Vec2::new(0.0, -GIZMO_AXIS_LEN_PX);
            debug_draw.line_2d(origin, y_end, y_color);
            draw_screen_rect(debug_draw, y_end, Vec2::splat(5.0), y_color);

            draw_screen_rect(debug_draw, origin, Vec2::splat(GIZMO_CENTER_BOX_PX), xy_color);
        }
        GizmoTool::Rotate => {
            draw_screen_circle(debug_draw, origin, GIZMO_ROTATE_RADIUS_PX, 36, rot_color);
            debug_draw.line_2d(
                origin,
                origin + Vec2::new(GIZMO_ROTATE_RADIUS_PX, 0.0),
                Color::rgba(148, 163, 184, 180),
            );
        }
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
