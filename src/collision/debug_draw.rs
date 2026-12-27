//! Runtime collision wireframe debug visualization layered on [`DebugDraw`] and [`CVarRegistry`].

use std::f32::consts::TAU;

use cerberus::ecs::{Entity, QueryView};
use cerberus::scheduler::{Res, ResMut};
use glam::{Mat3, Vec2};
use replicant_collision::{
    ColliderMobility, ColliderRole, Pose2d, Pose3d, Shape2d, Shape3d, ShapeSource2d, ShapeSource3d,
};
use replicant_gfx::Color;

use crate::collision::bridge::{
    CollisionBridge2d, CollisionBridge3d, transform_to_pose_2d, transform_to_pose_3d,
};
use crate::collision::components::{Collider2d, Collider3d};
use crate::plugins::{DebugDraw, ViewportScale};
use crate::scene::scene_2d::prefer_active_camera_2d;
use crate::scene::{
    Camera2d, GlobalTransform, SceneMember, Transform, camera_is_visible, entity_visible_to_layers,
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
    (cfg, bridge_2d, bridge_3d, scale): (
        Res<CollisionDebugConfig>,
        Res<CollisionBridge2d>,
        Res<CollisionBridge3d>,
        Res<ViewportScale>,
    ),
    mut cameras_2d: QueryView<(&Camera2d, &GlobalTransform, Option<&SceneMember>)>,
    mut colliders_2d: QueryView<(&Transform, &Collider2d, Option<&SceneMember>)>,
    mut colliders_3d: QueryView<(&Transform, &Collider3d, Option<&SceneMember>)>,
    mut debug_draw: ResMut<DebugDraw>,
) {
    if !cfg.enabled {
        return;
    }
    let dd = &mut *debug_draw;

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
            let shapes = bridge_2d.world.shapes();
            colliders_2d.for_each_slices(|_, (transforms, cols, members)| {
                for i in 0..cols.len() {
                    let col = &cols[i];
                    if !col.enabled {
                        continue;
                    }
                    let member = members.and_then(|ms| ms.get(i));
                    if !entity_visible_to_layers(member, cam.render_layers) {
                        continue;
                    }
                    let shape = match &col.shape {
                        ShapeSource2d::Inline(s) => Some(s),
                        ShapeSource2d::Shared(id) => shapes.get(*id),
                    };
                    if let Some(shape) = shape {
                        let color = pick_color(&cfg, col.mobility, col.role, col.one_way.is_some());
                        let pose = transform_to_pose_2d(&transforms[i]).compose(col.local_pose);
                        draw_shape_2d(dd, shapes, shape, pose, color, &project);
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
                    draw_shape_2d(dd, shapes, shape, rec.effective_pose(), color, &identity);
                }
            }
        }
    }

    if cfg.draw_3d {
        let shapes = bridge_3d.world.shapes();
        let mut drew_any = false;
        colliders_3d.for_each_slices(|_, (transforms, cols, members)| {
            for i in 0..cols.len() {
                let col = &cols[i];
                if !col.enabled {
                    continue;
                }
                let member = members.and_then(|ms| ms.get(i));
                if member.is_some_and(|m| !m.visible) {
                    continue;
                }
                let shape = match &col.shape {
                    ShapeSource3d::Inline(s) => Some(s),
                    ShapeSource3d::Shared(id) => shapes.get(*id),
                };
                if let Some(shape) = shape {
                    let color = pick_color(&cfg, col.mobility, col.role, col.one_way.is_some());
                    let pose = transform_to_pose_3d(&transforms[i]).compose(col.local_pose);
                    draw_shape_3d(dd, shapes, shape, pose, color);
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
                    draw_shape_3d(dd, shapes, shape, rec.effective_pose(), color);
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

fn draw_shape_2d(
    dd: &mut DebugDraw,
    store: &replicant_collision::ShapeStore2d,
    shape: &Shape2d,
    pose: Pose2d,
    color: Color,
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
                    draw_shape_2d(dd, store, s, pose.compose(child.pose), color, project);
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
        Shape2d::HalfSpace(_) => {
            // Viewport-clipped 2D half-space debug visualization is implemented in Phase 4.
        }
    }
}

fn draw_shape_3d(
    dd: &mut DebugDraw,
    store: &replicant_collision::ShapeStore3d,
    shape: &Shape3d,
    pose: Pose3d,
    color: Color,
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
                    draw_shape_3d(dd, store, s, pose.compose(child.pose), color);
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
        Shape3d::HalfSpace(_) => {
            // Camera-centered 3D half-space plane grid debug visualization is implemented in Phase 4.
        }
    }
}
