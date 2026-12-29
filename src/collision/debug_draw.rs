//! Runtime collision wireframe debug visualization layered on [`DebugDraw`] and [`CVarRegistry`].

use std::f32::consts::TAU;

use cerberus::ecs::{Entity, QueryView};
use cerberus::scheduler::{Res, ResMut};
use glam::{Mat3, Vec2, Vec3};
use replicant_assets::AssetServer;
use replicant_collision::{
    Aabb2d, ColliderMobility, ColliderRole, HalfSpace2d, HalfSpace3d, Pose2d, Pose3d, Shape2d,
    Shape3d, ShapeSource2d, ShapeSource3d,
};
use replicant_gfx::Color;

use crate::collision::bridge::{
    CollisionBridge2d, CollisionBridge3d, global_transform_scale_2d, global_transform_to_pose_2d,
    global_transform_to_pose_3d, transform_to_pose_2d, transform_to_pose_3d,
};
use crate::collision::components::{Collider2d, Collider3d};
use crate::plugins::{DebugDraw, ViewportScale};
use crate::scene::scene_2d::prefer_active_camera_2d;
use crate::scene::{
    Camera, Camera2d, EditorVisibilityFilter, GlobalTransform, LayerMask, OptRes, SceneMember,
    Sprite, Transform, camera_is_visible, entity_visible_to_view,
};

/// Runtime configuration for collision wireframe rendering (togglable via `collision.debug_draw` CVar).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollisionDebugConfig {
    pub enabled: bool,
    pub draw_2d: bool,
    pub draw_3d: bool,
    pub static_color: Color,
    pub kinematic_color: Color,
    pub sensor_color: Color,
    pub one_way_color: Color,
}

impl Default for CollisionDebugConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            draw_2d: true,
            draw_3d: true,
            static_color: Color::rgb(52, 230, 90),
            kinematic_color: Color::rgb(52, 217, 242),
            sensor_color: Color::rgb(242, 217, 52),
            one_way_color: Color::rgb(242, 90, 217),
        }
    }
}

/// Renders all enabled 2D & 3D colliders into [`DebugDraw`] when `CollisionDebugConfig::enabled` is true.
///
/// 2D colliders are projected from 2D world space into logical viewport pixels through the
/// active visible [`Camera2d`] so wireframes align with sprites in both Edit and Play modes.
pub fn draw_collision_debug_system(
    (cfg, bridge_2d, bridge_3d, scale, visibility_filter): (
        Res<CollisionDebugConfig>,
        Res<CollisionBridge2d>,
        Res<CollisionBridge3d>,
        Res<ViewportScale>,
        OptRes<EditorVisibilityFilter>,
    ),
    cameras_2d: QueryView<(&Camera2d, &GlobalTransform, Option<&SceneMember>)>,
    cameras_3d: QueryView<(&Camera, &GlobalTransform, Option<&SceneMember>)>,
    colliders_2d: QueryView<(
        &Transform,
        Option<&GlobalTransform>,
        &Collider2d,
        Option<&Sprite>,
        Option<&SceneMember>,
    )>,
    colliders_3d: QueryView<(
        &Transform,
        Option<&GlobalTransform>,
        &Collider3d,
        Option<&SceneMember>,
    )>,
    mut debug_draw: ResMut<DebugDraw>,
) {
    draw_collision_debug_impl(
        &cfg,
        &bridge_2d,
        &bridge_3d,
        &scale,
        cameras_2d,
        cameras_3d,
        colliders_2d,
        colliders_3d,
        &mut debug_draw,
        None,
        visibility_filter.get(),
    );
}

/// Asset-aware variant of [`draw_collision_debug_system`] that resolves SVG sprite bounds and
/// convex hulls via [`AssetServer`] for live Edit/Play wireframe rendering.
pub fn draw_collision_debug_with_assets_system(
    (cfg, bridge_2d, bridge_3d, scale, assets, visibility_filter): (
        Res<CollisionDebugConfig>,
        Res<CollisionBridge2d>,
        Res<CollisionBridge3d>,
        Res<ViewportScale>,
        Res<AssetServer>,
        OptRes<EditorVisibilityFilter>,
    ),
    cameras_2d: QueryView<(&Camera2d, &GlobalTransform, Option<&SceneMember>)>,
    cameras_3d: QueryView<(&Camera, &GlobalTransform, Option<&SceneMember>)>,
    colliders_2d: QueryView<(
        &Transform,
        Option<&GlobalTransform>,
        &Collider2d,
        Option<&Sprite>,
        Option<&SceneMember>,
    )>,
    colliders_3d: QueryView<(
        &Transform,
        Option<&GlobalTransform>,
        &Collider3d,
        Option<&SceneMember>,
    )>,
    mut debug_draw: ResMut<DebugDraw>,
) {
    draw_collision_debug_impl(
        &cfg,
        &bridge_2d,
        &bridge_3d,
        &scale,
        cameras_2d,
        cameras_3d,
        colliders_2d,
        colliders_3d,
        &mut debug_draw,
        Some(&assets),
        visibility_filter.get(),
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_collision_debug_impl(
    cfg: &CollisionDebugConfig,
    bridge_2d: &CollisionBridge2d,
    bridge_3d: &CollisionBridge3d,
    scale: &ViewportScale,
    mut cameras_2d: QueryView<(&Camera2d, &GlobalTransform, Option<&SceneMember>)>,
    mut cameras_3d: QueryView<(&Camera, &GlobalTransform, Option<&SceneMember>)>,
    mut colliders_2d: QueryView<(
        &Transform,
        Option<&GlobalTransform>,
        &Collider2d,
        Option<&Sprite>,
        Option<&SceneMember>,
    )>,
    mut colliders_3d: QueryView<(
        &Transform,
        Option<&GlobalTransform>,
        &Collider3d,
        Option<&SceneMember>,
    )>,
    dd: &mut DebugDraw,
    assets: Option<&AssetServer>,
    visibility_filter: Option<&EditorVisibilityFilter>,
) {
    if !cfg.enabled {
        return;
    }

    if cfg.draw_2d {
        // Select the active visible Camera2d deterministically to project 2D world shapes into
        // logical screen pixels (DebugDraw::line_2d operates in logical screen space).
        let mut active_cam: Option<(Entity, Camera2d, GlobalTransform)> = None;
        cameras_2d.for_each_slices(|entities, (cams, gts, members)| {
            for i in 0..entities.len() {
                let cam = &cams[i];
                let member = members.and_then(|ms| ms.get(i));
                if !cam.active || !camera_is_visible(member) {
                    continue;
                }
                let current = active_cam.as_ref().map(|(e, c, _)| (*e, c));
                if prefer_active_camera_2d(current, (entities[i], cam)) {
                    active_cam = Some((entities[i], cam.clone(), gts[i]));
                }
            }
        });

        let inv_dpi = 1.0 / scale.scale_factor.max(0.001);

        if let Some((_, cam, cam_tf)) = active_cam {
            let project = |world_pt: Vec2| -> Vec2 {
                cam.world_to_screen(&cam_tf, world_pt) * inv_dpi
            };
            let world_bounds = camera_2d_world_aabb(&cam, &cam_tf);
            let shapes = bridge_2d.world.shapes();
            colliders_2d.for_each_slices(|entities, (transforms, globals, cols, sprites, members)| {
                for i in 0..cols.len() {
                    let col = &cols[i];
                    if !col.enabled {
                        continue;
                    }
                    let member = members.and_then(|ms| ms.get(i));
                    if !entity_visible_to_view(
                        entities[i],
                        member,
                        cam.render_layers,
                        visibility_filter,
                    ) {
                        continue;
                    }
                    let sprite = sprites.and_then(|ss| ss.get(i));
                    let gt = globals.and_then(|gts| gts.get(i));
                    let world_pose = gt.map_or_else(
                        || transform_to_pose_2d(&transforms[i]),
                        global_transform_to_pose_2d,
                    );
                    let world_scale = gt.map_or_else(
                        || Vec2::new(transforms[i].scale.x.abs(), transforms[i].scale.y.abs()),
                        global_transform_scale_2d,
                    );
                    let (resolved_shape, local_pose) =
                        col.resolve_shape_and_pose_with_assets(sprite, assets, world_scale);
                    let shape = match &resolved_shape {
                        ShapeSource2d::Inline(s) => Some(s),
                        ShapeSource2d::Shared(id) => shapes.get(*id),
                    };
                    if let Some(shape) = shape {
                        let color = pick_color(&cfg, col.mobility, col.role, col.one_way.is_some());
                        let pose = world_pose.compose(local_pose);
                        draw_shape_2d(dd, shapes, shape, pose, color, Some(world_bounds), &project);
                    }
                }
            });
        } else {
            // Headless / no-camera fallback (e.g. unit tests inspecting DebugDraw directly).
            let identity = |world_pt: Vec2| world_pt;
            let shapes = bridge_2d.world.shapes();
            for (_, rec) in bridge_2d.world.iter_colliders() {
                if !rec.enabled {
                    continue;
                }
                let color = pick_color(&cfg, rec.mobility, rec.role, rec.one_way.is_some());
                if let Some(shape) = shapes.get(rec.shape_id) {
                    draw_shape_2d(dd, shapes, shape, rec.effective_pose(), color, None, &identity);
                }
            }
        }
    }

    if cfg.draw_3d {
        // Select the active visible 3D Camera deterministically for camera-centered HalfSpace3d grids.
        let mut active_cam_3d: Option<(Entity, u32, Vec3, LayerMask)> = None;
        cameras_3d.for_each_slices(|entities, (cams, gts, members)| {
            for i in 0..entities.len() {
                let cam = &cams[i];
                let member = members.and_then(|ms| ms.get(i));
                if !cam.active || !camera_is_visible(member) {
                    continue;
                }
                let view_idx = cam.view_id.0;
                let replace = match active_cam_3d {
                    None => true,
                    Some((cur_e, cur_v, _, _)) => {
                        view_idx < cur_v || (view_idx == cur_v && entities[i] < cur_e)
                    }
                };
                if replace {
                    active_cam_3d = Some((entities[i], view_idx, gts[i].translation(), cam.render_layers));
                }
            }
        });
        let cam_pos_3d = active_cam_3d.map(|(_, _, p, _)| p);
        let cam_layers_3d = active_cam_3d.map_or(LayerMask::ALL, |(_, _, _, l)| l);

        let shapes = bridge_3d.world.shapes();
        let mut drew_any = false;
        colliders_3d.for_each_slices(|entities, (transforms, globals, cols, members)| {
            for i in 0..cols.len() {
                let col = &cols[i];
                if !col.enabled {
                    continue;
                }
                let member = members.and_then(|ms| ms.get(i));
                if !entity_visible_to_view(
                    entities[i],
                    member,
                    cam_layers_3d,
                    visibility_filter,
                ) {
                    continue;
                }
                let shape = match &col.shape {
                    ShapeSource3d::Inline(s) => Some(s),
                    ShapeSource3d::Shared(id) => shapes.get(*id),
                };
                if let Some(shape) = shape {
                    let color = pick_color(&cfg, col.mobility, col.role, col.one_way.is_some());
                    let world_pose = globals
                        .and_then(|gts| gts.get(i))
                        .map_or_else(
                            || transform_to_pose_3d(&transforms[i]),
                            global_transform_to_pose_3d,
                        );
                    let pose = world_pose.compose(col.local_pose);
                    draw_shape_3d(dd, shapes, shape, pose, color, cam_pos_3d);
                    drew_any = true;
                }
            }
        });
        if !drew_any {
            for (_, rec) in bridge_3d.world.iter_colliders() {
                if !rec.enabled {
                    continue;
                }
                let color = pick_color(&cfg, rec.mobility, rec.role, rec.one_way.is_some());
                if let Some(shape) = shapes.get(rec.shape_id) {
                    draw_shape_3d(dd, shapes, shape, rec.effective_pose(), color, cam_pos_3d);
                }
            }
        }
    }
}

fn pick_color(
    cfg: &CollisionDebugConfig,
    mobility: ColliderMobility,
    role: ColliderRole,
    is_one_way: bool,
) -> Color {
    if role == ColliderRole::Sensor {
        cfg.sensor_color
    } else if is_one_way {
        cfg.one_way_color
    } else {
        match mobility {
            ColliderMobility::Static => cfg.static_color,
            ColliderMobility::Kinematic => cfg.kinematic_color,
        }
    }
}

fn draw_world_circle_2d(
    dd: &mut DebugDraw,
    center: Vec2,
    radius: f32,
    color: Color,
    project: &impl Fn(Vec2) -> Vec2,
) {
    const SEGMENTS: u32 = 24;
    let step = TAU / (SEGMENTS as f32);
    let mut prev = project(Vec2::new(center.x + radius, center.y));
    for i in 1..=SEGMENTS {
        let (s, c) = (step * i as f32).sin_cos();
        let next = project(Vec2::new(center.x + c * radius, center.y + s * radius));
        dd.line_2d(prev, next, color);
        prev = next;
    }
}

fn camera_2d_world_aabb(cam: &Camera2d, cam_tf: &GlobalTransform) -> Aabb2d {
    let (w, h) = (
        cam.viewport_physical.0.max(1) as f32,
        cam.viewport_physical.1.max(1) as f32,
    );
    let corners = [
        cam.screen_to_world(cam_tf, Vec2::new(0.0, 0.0)),
        cam.screen_to_world(cam_tf, Vec2::new(w, 0.0)),
        cam.screen_to_world(cam_tf, Vec2::new(w, h)),
        cam.screen_to_world(cam_tf, Vec2::new(0.0, h)),
    ];
    let mut min = corners[0];
    let mut max = corners[0];
    for &c in &corners[1..] {
        min = min.min(c);
        max = max.max(c);
    }
    Aabb2d { min, max }
}

/// Clips the infinite 2D line `origin + dir * s` to `aabb`, returning `Some((s_min, s_max))`
/// when the line intersects the box.
fn clip_infinite_line_to_aabb_2d(origin: Vec2, dir: Vec2, aabb: Aabb2d) -> Option<(f32, f32)> {
    let mut t_min = f32::NEG_INFINITY;
    let mut t_max = f32::INFINITY;

    for axis in 0..2 {
        let o = origin[axis];
        let d = dir[axis];
        let lo = aabb.min[axis];
        let hi = aabb.max[axis];
        if d.abs() < 1e-8 {
            if o < lo || o > hi {
                return None;
            }
        } else {
            let inv_d = 1.0 / d;
            let mut t1 = (lo - o) * inv_d;
            let mut t2 = (hi - o) * inv_d;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            t_min = t_min.max(t1);
            t_max = t_max.min(t2);
            if t_min > t_max {
                return None;
            }
        }
    }

    if t_min.is_finite() && t_max.is_finite() && t_max > t_min {
        Some((t_min, t_max))
    } else {
        None
    }
}

fn draw_half_space_2d(
    dd: &mut DebugDraw,
    hs: HalfSpace2d,
    pose: Pose2d,
    color: Color,
    viewport_world_aabb: Option<Aabb2d>,
    project: &impl Fn(Vec2) -> Vec2,
) {
    let Some(n) = hs.world_normal(&pose) else {
        return;
    };
    let tangent = Vec2::new(-n.y, n.x);
    let (a, b) = if let Some(aabb) = viewport_world_aabb {
        let Some((s_min, s_max)) = clip_infinite_line_to_aabb_2d(pose.translation, tangent, aabb)
        else {
            return;
        };
        (pose.translation + tangent * s_min, pose.translation + tangent * s_max)
    } else {
        (pose.translation - tangent * 10.0, pose.translation + tangent * 10.0)
    };

    let pa = project(a);
    let pb = project(b);
    if !pa.is_finite() || !pb.is_finite() {
        return;
    }
    dd.line_2d(pa, pb, color);

    let seg = pb - pa;
    let seg_len = seg.length();
    if seg_len <= 1e-3 {
        return;
    }
    let seg_dir = seg / seg_len;
    let inward_screen = (project(a - n) - pa).normalize_or(Vec2::new(seg_dir.y, -seg_dir.x));

    // Draw short inward ticks along -normal at regular screen-space intervals.
    let tick_spacing = if viewport_world_aabb.is_some() { 18.0 } else { 2.0 };
    let tick_len = if viewport_world_aabb.is_some() { 10.0 } else { 1.0 };
    let count = ((seg_len / tick_spacing).floor() as usize).clamp(1, 128);
    let step = seg_len / (count as f32 + 1.0);
    for i in 1..=count {
        let p = pa + seg_dir * (step * i as f32);
        dd.line_2d(p, p + inward_screen * tick_len, color);
    }

    // Draw outward normal indicator at segment midpoint.
    let mid = (pa + pb) * 0.5;
    let arrow_len = tick_len * 1.8;
    let tip = mid - inward_screen * arrow_len;
    dd.line_2d(mid, tip, color);
}

fn draw_half_space_3d(
    dd: &mut DebugDraw,
    hs: HalfSpace3d,
    pose: Pose3d,
    color: Color,
    camera_pos: Option<Vec3>,
) {
    let Some(n) = hs.world_normal(&pose) else {
        return;
    };
    let ref_axis = if n.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
    let u = ref_axis.cross(n).normalize();
    let v = n.cross(u).normalize();

    const HALF_CELLS: i32 = 6;
    const CELL_SIZE: f32 = 2.0;

    let center = if let Some(cam) = camera_pos {
        let rel = cam - pose.translation;
        let proj = cam - n * rel.dot(n);
        // Snap grid origin to CELL_SIZE increments along (u, v) for visual stability.
        let rel_proj = proj - pose.translation;
        let su = (rel_proj.dot(u) / CELL_SIZE).round() * CELL_SIZE;
        let sv = (rel_proj.dot(v) / CELL_SIZE).round() * CELL_SIZE;
        pose.translation + u * su + v * sv
    } else {
        pose.translation
    };

    let extent = (HALF_CELLS as f32) * CELL_SIZE;
    for i in -HALF_CELLS..=HALF_CELLS {
        let offset = (i as f32) * CELL_SIZE;
        dd.line(
            center + u * offset - v * extent,
            center + u * offset + v * extent,
            color,
        );
        dd.line(
            center + v * offset - u * extent,
            center + v * offset + u * extent,
            color,
        );
    }

    // Outward normal arrow anchored on the plane center.
    let arrow_len = CELL_SIZE * 1.5;
    let tip = center + n * arrow_len;
    dd.line(center, tip, color);
    dd.line(tip, tip - n * 0.4 + u * 0.3, color);
    dd.line(tip, tip - n * 0.4 - u * 0.3, color);

    // Short inward ticks at the 4 outer corners showing the active side (-n).
    let tick = -n * (CELL_SIZE * 0.4);
    for (su, sv) in [(-extent, -extent), (extent, -extent), (extent, extent), (-extent, extent)] {
        let corner = center + u * su + v * sv;
        dd.line(corner, corner + tick, color);
    }
}

fn draw_shape_2d(
    dd: &mut DebugDraw,
    store: &replicant_collision::ShapeStore2d,
    shape: &Shape2d,
    pose: Pose2d,
    color: Color,
    viewport_world_aabb: Option<Aabb2d>,
    project: &impl Fn(Vec2) -> Vec2,
) {
    match shape {
        Shape2d::Circle(c) => {
            draw_world_circle_2d(dd, pose.translation, c.radius, color, project);
        }
        Shape2d::Box { half_extents } => {
            let he = half_extents.abs();
            let corners = [
                project(pose.transform_point(Vec2::new(-he.x, -he.y))),
                project(pose.transform_point(Vec2::new(he.x, -he.y))),
                project(pose.transform_point(Vec2::new(he.x, he.y))),
                project(pose.transform_point(Vec2::new(-he.x, he.y))),
            ];
            for i in 0..4 {
                dd.line_2d(corners[i], corners[(i + 1) % 4], color);
            }
        }
        Shape2d::Capsule(cap) => {
            let (a, b) = cap.world_endpoints(pose);
            draw_world_circle_2d(dd, a, cap.radius, color, project);
            draw_world_circle_2d(dd, b, cap.radius, color, project);
            let right = pose.rotate_vec(Vec2::new(cap.radius, 0.0));
            dd.line_2d(project(a + right), project(b + right), color);
            dd.line_2d(project(a - right), project(b - right), color);
        }
        Shape2d::Segment(seg) => {
            let (a, b) = seg.world_endpoints(pose);
            dd.line_2d(project(a), project(b), color);
        }
        Shape2d::ConvexPolygon(poly) => {
            let verts = poly.vertices();
            for i in 0..verts.len() {
                let a = project(pose.transform_point(verts[i]));
                let b = project(pose.transform_point(verts[(i + 1) % verts.len()]));
                dd.line_2d(a, b, color);
            }
        }
        Shape2d::Compound(children) => {
            for child in children {
                if let Some(s) = store.get(child.shape_id) {
                    draw_shape_2d(
                        dd,
                        store,
                        s,
                        pose.compose(child.pose),
                        color,
                        viewport_world_aabb,
                        project,
                    );
                }
            }
        }
        Shape2d::Tilemap(tm) => {
            for edge in tm.boundary_edges() {
                let a = project(pose.transform_point(edge.a));
                let b = project(pose.transform_point(edge.b));
                dd.line_2d(a, b, color);
            }
        }
        Shape2d::HalfSpace(hs) => {
            draw_half_space_2d(dd, *hs, pose, color, viewport_world_aabb, project);
        }
    }
}

fn draw_shape_3d(
    dd: &mut DebugDraw,
    store: &replicant_collision::ShapeStore3d,
    shape: &Shape3d,
    pose: Pose3d,
    color: Color,
    camera_pos: Option<Vec3>,
) {
    match shape {
        Shape3d::Sphere(s) => {
            dd.sphere(pose.translation, s.radius, color);
        }
        Shape3d::Box { half_extents } => {
            let he = half_extents.abs();
            let rot = Mat3::from_quat(pose.rotation);
            let dx = rot.x_axis * he.x;
            let dy = rot.y_axis * he.y;
            let dz = rot.z_axis * he.z;
            let c = pose.translation;
            let pts = [
                c - dx - dy - dz,
                c + dx - dy - dz,
                c + dx + dy - dz,
                c - dx + dy - dz,
                c - dx - dy + dz,
                c + dx - dy + dz,
                c + dx + dy + dz,
                c - dx + dy + dz,
            ];
            const EDGES: [(usize, usize); 12] = [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ];
            for &(i0, i1) in &EDGES {
                dd.line(pts[i0], pts[i1], color);
            }
        }
        Shape3d::Capsule(cap) => {
            let (a, b) = cap.world_endpoints(pose);
            dd.capsule(a, b, cap.radius, color);
        }
        Shape3d::Segment(seg) => {
            let (a, b) = seg.world_endpoints(pose);
            dd.line(a, b, color);
        }
        Shape3d::Triangle(tri) => {
            let (a, b, c) = tri.world_vertices(pose);
            dd.line(a, b, color);
            dd.line(b, c, color);
            dd.line(c, a, color);
        }
        Shape3d::ConvexHull(hull) => {
            let aabb = Shape3d::ConvexHull(hull.clone()).world_aabb(pose);
            dd.aabb(aabb.min, aabb.max, color);
        }
        Shape3d::Compound(children) => {
            for child in children {
                if let Some(s) = store.get(child.shape_id) {
                    draw_shape_3d(dd, store, s, pose.compose(child.pose), color, camera_pos);
                }
            }
        }
        Shape3d::TriMesh(mesh) => {
            let aabb = mesh.world_aabb(pose);
            dd.aabb(aabb.min, aabb.max, color);
            for i in 0..mesh.triangle_count() {
                if let Some(tri) = mesh.triangle_at(i) {
                    let (a, b, c) = tri.world_vertices(pose);
                    dd.line(a, b, color);
                    dd.line(b, c, color);
                    dd.line(c, a, color);
                }
            }
        }
        Shape3d::HalfSpace(hs) => {
            draw_half_space_3d(dd, *hs, pose, color, camera_pos);
        }
    }
}
