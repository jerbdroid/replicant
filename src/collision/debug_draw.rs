//! Runtime collision wireframe debug visualization layered on [`DebugDraw`] and [`CVarRegistry`].

use cerberus::scheduler::{Res, ResMut};
use glam::{Mat3, Vec2};
use replicant_collision::{ColliderMobility, ColliderRole, Pose2d, Pose3d, Shape2d, Shape3d};
use replicant_gfx::Color;

use crate::collision::bridge::{CollisionBridge2d, CollisionBridge3d};
use crate::plugins::DebugDraw;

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
pub fn draw_collision_debug_system(
    cfg: Res<CollisionDebugConfig>,
    bridge_2d: Res<CollisionBridge2d>,
    bridge_3d: Res<CollisionBridge3d>,
    mut debug_draw: ResMut<DebugDraw>,
) {
    if !cfg.enabled {
        return;
    }
    let dd = &mut *debug_draw;

    if cfg.draw_2d {
        for (_, rec) in bridge_2d.world.iter_colliders() {
            if !rec.enabled {
                continue;
            }
            let color = pick_color(&cfg, rec.mobility, rec.role, rec.one_way.is_some());
            if let Some(shape) = bridge_2d.world.shapes().get(rec.shape_id) {
                draw_shape_2d(dd, bridge_2d.world.shapes(), shape, rec.effective_pose(), color);
            }
        }
    }

    if cfg.draw_3d {
        for (_, rec) in bridge_3d.world.iter_colliders() {
            if !rec.enabled {
                continue;
            }
            let color = pick_color(&cfg, rec.mobility, rec.role, rec.one_way.is_some());
            if let Some(shape) = bridge_3d.world.shapes().get(rec.shape_id) {
                draw_shape_3d(dd, bridge_3d.world.shapes(), shape, rec.effective_pose(), color);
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

fn draw_shape_2d(
    dd: &mut DebugDraw,
    store: &replicant_collision::ShapeStore2d,
    shape: &Shape2d,
    pose: Pose2d,
    color: Color,
) {
    match shape {
        Shape2d::Circle(c) => {
            dd.circle_2d(pose.translation, c.radius, color);
        }
        Shape2d::Box { half_extents } => {
            let he = half_extents.abs();
            let corners = [
                pose.transform_point(Vec2::new(-he.x, -he.y)),
                pose.transform_point(Vec2::new(he.x, -he.y)),
                pose.transform_point(Vec2::new(he.x, he.y)),
                pose.transform_point(Vec2::new(-he.x, he.y)),
            ];
            for i in 0..4 {
                dd.line_2d(corners[i], corners[(i + 1) % 4], color);
            }
        }
        Shape2d::Capsule(cap) => {
            let (a, b) = cap.world_endpoints(pose);
            dd.circle_2d(a, cap.radius, color);
            dd.circle_2d(b, cap.radius, color);
            let right = pose.rotate_vec(Vec2::new(cap.radius, 0.0));
            dd.line_2d(a + right, b + right, color);
            dd.line_2d(a - right, b - right, color);
        }
        Shape2d::Segment(seg) => {
            let (a, b) = seg.world_endpoints(pose);
            dd.line_2d(a, b, color);
        }
        Shape2d::ConvexPolygon(poly) => {
            let verts = poly.vertices();
            for i in 0..verts.len() {
                let a = pose.transform_point(verts[i]);
                let b = pose.transform_point(verts[(i + 1) % verts.len()]);
                dd.line_2d(a, b, color);
            }
        }
        Shape2d::Compound(children) => {
            for child in children {
                if let Some(s) = store.get(child.shape_id) {
                    draw_shape_2d(dd, store, s, pose.compose(child.pose), color);
                }
            }
        }
        Shape2d::Tilemap(tm) => {
            for edge in tm.boundary_edges() {
                let a = pose.transform_point(edge.a);
                let b = pose.transform_point(edge.b);
                dd.line_2d(a, b, color);
            }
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
    }
}
