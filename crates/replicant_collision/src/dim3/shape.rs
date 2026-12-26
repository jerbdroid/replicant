//! Immutable 3D collision shapes and generational `ShapeStore3d`.

use std::sync::Arc;

use glam::{Mat3, Vec3};
use serde::{Deserialize, Serialize};

use crate::dim3::pose::{Aabb3d, Pose3d};
use crate::dim3::trimesh::TriMeshCollider3d;
use crate::handle::ShapeId;

/// 3D sphere centered at local origin.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Sphere3d {
    pub radius: f32,
}

/// 3D capsule aligned along local Y axis with segment endpoints `(0, -half_height, 0)` and `(0, +half_height, 0)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Capsule3d {
    pub half_height: f32,
    pub radius: f32,
}

impl Capsule3d {
    #[inline]
    #[must_use]
    pub fn world_endpoints(self, pose: Pose3d) -> (Vec3, Vec3) {
        let up = pose.rotate_vec(Vec3::new(0.0, self.half_height, 0.0));
        (pose.translation - up, pose.translation + up)
    }
}

/// 3D line segment in local space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Segment3d {
    pub a: Vec3,
    pub b: Vec3,
}

impl Segment3d {
    #[inline]
    #[must_use]
    pub fn world_endpoints(self, pose: Pose3d) -> (Vec3, Vec3) {
        (pose.transform_point(self.a), pose.transform_point(self.b))
    }
}

/// 3D triangle with CCW front-face winding (`(b - a).cross(c - a)`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Triangle3d {
    pub a: Vec3,
    pub b: Vec3,
    pub c: Vec3,
}

impl Triangle3d {
    #[inline]
    #[must_use]
    pub const fn new(a: Vec3, b: Vec3, c: Vec3) -> Self {
        Self { a, b, c }
    }

    #[inline]
    #[must_use]
    pub fn world_vertices(self, pose: Pose3d) -> (Vec3, Vec3, Vec3) {
        (
            pose.transform_point(self.a),
            pose.transform_point(self.b),
            pose.transform_point(self.c),
        )
    }

    #[inline]
    #[must_use]
    pub fn normal(self) -> Vec3 {
        (self.b - self.a).cross(self.c - self.a).normalize_or(Vec3::Y)
    }
}

/// 3D convex point cloud / hull.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConvexHull3d {
    vertices: Vec<Vec3>,
}

impl ConvexHull3d {
    /// Creates a convex hull from a non-empty vertex list (at least 4 non-degenerate points recommended).
    #[must_use]
    pub fn from_points(vertices: Vec<Vec3>) -> Option<Self> {
        if vertices.is_empty() || vertices.iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some(Self { vertices })
    }

    #[inline]
    #[must_use]
    pub fn vertices(&self) -> &[Vec3] {
        &self.vertices
    }

    #[inline]
    #[must_use]
    pub fn support_local(&self, dir: Vec3) -> (usize, Vec3) {
        let mut best_i = 0;
        let mut best_dot = self.vertices[0].dot(dir);
        for (i, &v) in self.vertices.iter().enumerate().skip(1) {
            let d = v.dot(dir);
            if d > best_dot {
                best_dot = d;
                best_i = i;
            }
        }
        (best_i, self.vertices[best_i])
    }
}

/// Reference to a shareable shape inside a `ShapeStore3d` with a local pose.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShapeInstance3d {
    pub shape_id: ShapeId,
    pub pose: Pose3d,
}

/// Authoring source for a 3D collider's geometry: either inline or shared by `ShapeId`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ShapeSource3d {
    Inline(Shape3d),
    Shared(ShapeId),
}

/// Immutable 3D collision shape definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Shape3d {
    Sphere(Sphere3d),
    /// Axis-aligned box in local space (becomes an OBB when rotated).
    Box { half_extents: Vec3 },
    Capsule(Capsule3d),
    Segment(Segment3d),
    Triangle(Triangle3d),
    ConvexHull(ConvexHull3d),
    /// Composite shape referencing immutable child shapes in the same `ShapeStore3d`.
    Compound(Vec<ShapeInstance3d>),
    /// Static 3D triangle mesh with local BVH and edge-adjacency internal-edge mitigation.
    TriMesh(#[serde(with = "arc_trimesh_serde")] Arc<TriMeshCollider3d>),
}

mod arc_trimesh_serde {
    use super::*;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        val: &Arc<TriMeshCollider3d>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        val.as_ref().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Arc<TriMeshCollider3d>, D::Error> {
        let mut mesh = TriMeshCollider3d::deserialize(d)?;
        mesh.ensure_bvh();
        Ok(Arc::new(mesh))
    }
}

impl Shape3d {
    #[inline]
    #[must_use]
    pub const fn sphere(radius: f32) -> Self {
        Self::Sphere(Sphere3d { radius })
    }

    #[inline]
    #[must_use]
    pub const fn box_half_extents(half_extents: Vec3) -> Self {
        Self::Box { half_extents }
    }

    #[inline]
    #[must_use]
    pub const fn capsule(half_height: f32, radius: f32) -> Self {
        Self::Capsule(Capsule3d {
            half_height,
            radius,
        })
    }

    #[inline]
    #[must_use]
    pub const fn segment(a: Vec3, b: Vec3) -> Self {
        Self::Segment(Segment3d { a, b })
    }

    #[inline]
    #[must_use]
    pub const fn triangle(a: Vec3, b: Vec3, c: Vec3) -> Self {
        Self::Triangle(Triangle3d { a, b, c })
    }

    /// Computes a tight world-space AABB for primitive shapes.
    /// For `Compound`, use `ShapeStore3d::compute_world_aabb`.
    #[must_use]
    pub fn world_aabb(&self, pose: Pose3d) -> Aabb3d {
        match self {
            Self::Sphere(s) => {
                Aabb3d::from_center_half_extents(pose.translation, Vec3::splat(s.radius.max(0.0)))
            }
            Self::Box { half_extents } => {
                let he = half_extents.abs();
                let rot = Mat3::from_quat(pose.rotation);
                let abs_rot = Mat3::from_cols(rot.x_axis.abs(), rot.y_axis.abs(), rot.z_axis.abs());
                let world_he = abs_rot * he;
                Aabb3d::from_center_half_extents(pose.translation, world_he)
            }
            Self::Capsule(cap) => {
                let (a, b) = cap.world_endpoints(pose);
                let r = Vec3::splat(cap.radius.max(0.0));
                Aabb3d {
                    min: a.min(b) - r,
                    max: a.max(b) + r,
                }
            }
            Self::Segment(seg) => {
                let (a, b) = seg.world_endpoints(pose);
                Aabb3d {
                    min: a.min(b),
                    max: a.max(b),
                }
            }
            Self::Triangle(tri) => {
                let (a, b, c) = tri.world_vertices(pose);
                Aabb3d {
                    min: a.min(b).min(c),
                    max: a.max(b).max(c),
                }
            }
            Self::ConvexHull(hull) => {
                let mut min = Vec3::splat(f32::INFINITY);
                let mut max = Vec3::splat(f32::NEG_INFINITY);
                for &v in hull.vertices() {
                    let w = pose.transform_point(v);
                    min = min.min(w);
                    max = max.max(w);
                }
                Aabb3d { min, max }
            }
            Self::Compound(_) => {
                Aabb3d::from_center_half_extents(pose.translation, Vec3::ZERO)
            }
            Self::TriMesh(mesh) => mesh.world_aabb(pose),
        }
    }

    /// World-space support point furthest along unit direction `dir` (for convex primitives).
    #[must_use]
    pub fn support_world(&self, pose: Pose3d, dir: Vec3) -> Option<Vec3> {
        let local_dir = pose.inverse_rotate_vec(dir);
        let local_pt = match self {
            Self::Sphere(s) => local_dir.normalize_or(Vec3::X) * s.radius.max(0.0),
            Self::Box { half_extents } => {
                let he = half_extents.abs();
                Vec3::new(
                    if local_dir.x >= 0.0 { he.x } else { -he.x },
                    if local_dir.y >= 0.0 { he.y } else { -he.y },
                    if local_dir.z >= 0.0 { he.z } else { -he.z },
                )
            }
            Self::Capsule(cap) => {
                let end_y = if local_dir.y >= 0.0 {
                    cap.half_height
                } else {
                    -cap.half_height
                };
                Vec3::new(0.0, end_y, 0.0) + local_dir.normalize_or(Vec3::X) * cap.radius.max(0.0)
            }
            Self::Segment(seg) => {
                if seg.a.dot(local_dir) >= seg.b.dot(local_dir) {
                    seg.a
                } else {
                    seg.b
                }
            }
            Self::Triangle(tri) => {
                let da = tri.a.dot(local_dir);
                let db = tri.b.dot(local_dir);
                let dc = tri.c.dot(local_dir);
                if da >= db && da >= dc {
                    tri.a
                } else if db >= dc {
                    tri.b
                } else {
                    tri.c
                }
            }
            Self::ConvexHull(hull) => hull.support_local(local_dir).1,
            Self::Compound(_) | Self::TriMesh(_) => return None,
        };
        Some(pose.transform_point(local_pt))
    }
}

#[derive(Debug, Clone)]
struct ShapeSlot3d {
    generation: u32,
    shape: Option<Shape3d>,
}

/// Generational store of immutable, shareable 3D collision shapes.
#[derive(Debug, Default, Clone)]
pub struct ShapeStore3d {
    slots: Vec<ShapeSlot3d>,
    free_list: Vec<u32>,
    active_count: usize,
}

impl ShapeStore3d {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, shape: Shape3d) -> ShapeId {
        self.active_count += 1;
        if let Some(index) = self.free_list.pop() {
            let slot = &mut self.slots[index as usize];
            slot.shape = Some(shape);
            ShapeId::new(index, slot.generation)
        } else {
            let index = self.slots.len() as u32;
            self.slots.push(ShapeSlot3d {
                generation: 1,
                shape: Some(shape),
            });
            ShapeId::new(index, 1)
        }
    }

    #[inline]
    #[must_use]
    pub fn get(&self, id: ShapeId) -> Option<&Shape3d> {
        let slot = self.slots.get(id.index as usize)?;
        if slot.generation == id.generation {
            slot.shape.as_ref()
        } else {
            None
        }
    }

    pub fn remove(&mut self, id: ShapeId) -> Option<Shape3d> {
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation != id.generation {
            return None;
        }
        let removed = slot.shape.take()?;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free_list.push(id.index);
        self.active_count -= 1;
        Some(removed)
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.active_count
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.active_count == 0
    }

    /// Computes a world-space AABB for any shape in the store, including `Compound`.
    #[must_use]
    pub fn compute_world_aabb(&self, id: ShapeId, pose: Pose3d) -> Option<Aabb3d> {
        let shape = self.get(id)?;
        match shape {
            Shape3d::Compound(children) => {
                let mut iter = children.iter().filter_map(|child| {
                    self.compute_world_aabb(child.shape_id, pose.compose(child.pose))
                });
                let first = iter.next()?;
                Some(iter.fold(first, Aabb3d::union))
            }
            _ => Some(shape.world_aabb(pose)),
        }
    }
}
