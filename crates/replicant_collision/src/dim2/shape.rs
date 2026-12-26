//! Immutable 2D collision shapes and generational `ShapeStore2d`.

use std::sync::Arc;

use glam::Vec2;
use serde::{Deserialize, Serialize};

use crate::dim2::pose::{Aabb2d, Pose2d};
use crate::dim2::tilemap::TilemapGridCollider2d;
use crate::handle::ShapeId;

/// 2D circle centered at local origin.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Circle2d {
    pub radius: f32,
}

/// 2D capsule aligned along the local Y axis with segment endpoints `(0, -half_height)` and `(0, +half_height)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Capsule2d {
    pub half_height: f32,
    pub radius: f32,
}

impl Capsule2d {
    #[inline]
    #[must_use]
    pub fn world_endpoints(self, pose: Pose2d) -> (Vec2, Vec2) {
        let up = pose.rotate_vec(Vec2::new(0.0, self.half_height));
        (pose.translation - up, pose.translation + up)
    }
}

/// 2D line segment in local space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Segment2d {
    pub a: Vec2,
    pub b: Vec2,
}

impl Segment2d {
    #[inline]
    #[must_use]
    pub fn world_endpoints(self, pose: Pose2d) -> (Vec2, Vec2) {
        (pose.transform_point(self.a), pose.transform_point(self.b))
    }
}

/// 2D counter-clockwise convex polygon with precomputed outward unit edge normals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConvexPolygon2d {
    vertices: Vec<Vec2>,
    normals: Vec<Vec2>,
}

impl ConvexPolygon2d {
    /// Builds a CCW convex polygon from vertices, computing outward unit normals.
    /// Returns `None` if fewer than 3 vertices or degenerate.
    #[must_use]
    pub fn from_ccw_vertices(vertices: Vec<Vec2>) -> Option<Self> {
        if vertices.len() < 3 {
            return None;
        }
        // Compute signed area to enforce CCW winding.
        let mut area2 = 0.0f32;
        for i in 0..vertices.len() {
            let a = vertices[i];
            let b = vertices[(i + 1) % vertices.len()];
            area2 += a.perp_dot(b);
        }
        if area2.abs() <= 1e-8 {
            return None;
        }
        let mut verts = vertices;
        if area2 < 0.0 {
            verts.reverse();
        }

        let mut normals = Vec::with_capacity(verts.len());
        for i in 0..verts.len() {
            let a = verts[i];
            let b = verts[(i + 1) % verts.len()];
            let edge = b - a;
            let len = edge.length();
            if len <= 1e-7 {
                return None;
            }
            // Outward normal for CCW winding is right-hand perpendicular: (edge.y, -edge.x).
            normals.push(Vec2::new(edge.y / len, -edge.x / len));
        }

        // Verify convexity: every consecutive cross product >= -eps.
        for i in 0..verts.len() {
            let a = verts[i];
            let b = verts[(i + 1) % verts.len()];
            let c = verts[(i + 2) % verts.len()];
            if (b - a).perp_dot(c - b) < -1e-5 {
                return None;
            }
        }

        Some(Self {
            vertices: verts,
            normals,
        })
    }

    #[inline]
    #[must_use]
    pub fn vertices(&self) -> &[Vec2] {
        &self.vertices
    }

    #[inline]
    #[must_use]
    pub fn normals(&self) -> &[Vec2] {
        &self.normals
    }

    /// Support point in local space furthest along `dir`.
    #[inline]
    #[must_use]
    pub fn support_local(&self, dir: Vec2) -> (usize, Vec2) {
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

/// Reference to a shareable shape inside a `ShapeStore2d` with a local pose.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShapeInstance2d {
    pub shape_id: ShapeId,
    pub pose: Pose2d,
}

/// Authoring source for a 2D collider's geometry: either inline or shared by `ShapeId`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ShapeSource2d {
    Inline(Shape2d),
    Shared(ShapeId),
}

/// Immutable 2D collision shape definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Shape2d {
    Circle(Circle2d),
    /// Axis-aligned box in local space (becomes an OBB when rotated).
    Box { half_extents: Vec2 },
    Capsule(Capsule2d),
    Segment(Segment2d),
    ConvexPolygon(ConvexPolygon2d),
    /// Composite shape referencing immutable child shapes in the same `ShapeStore2d`.
    Compound(Vec<ShapeInstance2d>),
    /// Static 2D tilemap with merged exterior boundary edges and internal-edge elimination.
    Tilemap(#[serde(with = "arc_tilemap_serde")] Arc<TilemapGridCollider2d>),
}

mod arc_tilemap_serde {
    use super::*;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        val: &Arc<TilemapGridCollider2d>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        val.as_ref().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Arc<TilemapGridCollider2d>, D::Error> {
        let mut tm = TilemapGridCollider2d::deserialize(d)?;
        tm.ensure_bvh();
        Ok(Arc::new(tm))
    }
}

impl Shape2d {
    #[inline]
    #[must_use]
    pub const fn circle(radius: f32) -> Self {
        Self::Circle(Circle2d { radius })
    }

    #[inline]
    #[must_use]
    pub const fn box_half_extents(half_extents: Vec2) -> Self {
        Self::Box { half_extents }
    }

    #[inline]
    #[must_use]
    pub const fn capsule(half_height: f32, radius: f32) -> Self {
        Self::Capsule(Capsule2d {
            half_height,
            radius,
        })
    }

    #[inline]
    #[must_use]
    pub const fn segment(a: Vec2, b: Vec2) -> Self {
        Self::Segment(Segment2d { a, b })
    }

    /// Computes a tight world-space AABB for primitive shapes.
    /// For `Compound`, use `ShapeStore2d::compute_world_aabb`.
    #[must_use]
    pub fn world_aabb(&self, pose: Pose2d) -> Aabb2d {
        match self {
            Self::Circle(c) => {
                Aabb2d::from_center_half_extents(pose.translation, Vec2::splat(c.radius.max(0.0)))
            }
            Self::Box { half_extents } => {
                let he = half_extents.abs();
                if pose.rotation == 0.0 {
                    Aabb2d::from_center_half_extents(pose.translation, he)
                } else {
                    let (s, c) = pose.rotation.sin_cos();
                    let rx = c.abs() * he.x + s.abs() * he.y;
                    let ry = s.abs() * he.x + c.abs() * he.y;
                    Aabb2d::from_center_half_extents(pose.translation, Vec2::new(rx, ry))
                }
            }
            Self::Capsule(cap) => {
                let (a, b) = cap.world_endpoints(pose);
                let r = Vec2::splat(cap.radius.max(0.0));
                Aabb2d {
                    min: a.min(b) - r,
                    max: a.max(b) + r,
                }
            }
            Self::Segment(seg) => {
                let (a, b) = seg.world_endpoints(pose);
                Aabb2d {
                    min: a.min(b),
                    max: a.max(b),
                }
            }
            Self::ConvexPolygon(poly) => {
                let mut min = Vec2::splat(f32::INFINITY);
                let mut max = Vec2::splat(f32::NEG_INFINITY);
                for &v in poly.vertices() {
                    let w = pose.transform_point(v);
                    min = min.min(w);
                    max = max.max(w);
                }
                Aabb2d { min, max }
            }
            Self::Compound(_) => {
                Aabb2d::from_center_half_extents(pose.translation, Vec2::ZERO)
            }
            Self::Tilemap(tm) => tm.world_aabb(pose),
        }
    }

    /// World-space support point furthest along unit direction `dir` (for convex primitives).
    #[must_use]
    pub fn support_world(&self, pose: Pose2d, dir: Vec2) -> Option<Vec2> {
        let local_dir = pose.inverse_rotate_vec(dir);
        let local_pt = match self {
            Self::Circle(c) => local_dir.normalize_or(Vec2::X) * c.radius.max(0.0),
            Self::Box { half_extents } => {
                let he = half_extents.abs();
                Vec2::new(
                    if local_dir.x >= 0.0 { he.x } else { -he.x },
                    if local_dir.y >= 0.0 { he.y } else { -he.y },
                )
            }
            Self::Capsule(cap) => {
                let end_y = if local_dir.y >= 0.0 {
                    cap.half_height
                } else {
                    -cap.half_height
                };
                Vec2::new(0.0, end_y) + local_dir.normalize_or(Vec2::X) * cap.radius.max(0.0)
            }
            Self::Segment(seg) => {
                if seg.a.dot(local_dir) >= seg.b.dot(local_dir) {
                    seg.a
                } else {
                    seg.b
                }
            }
            Self::ConvexPolygon(poly) => poly.support_local(local_dir).1,
            Self::Compound(_) | Self::Tilemap(_) => return None,
        };
        Some(pose.transform_point(local_pt))
    }
}

#[derive(Debug, Clone)]
struct ShapeSlot2d {
    generation: u32,
    shape: Option<Shape2d>,
}

/// Generational store of immutable, shareable 2D collision shapes.
#[derive(Debug, Default, Clone)]
pub struct ShapeStore2d {
    slots: Vec<ShapeSlot2d>,
    free_list: Vec<u32>,
    active_count: usize,
}

impl ShapeStore2d {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, shape: Shape2d) -> ShapeId {
        self.active_count += 1;
        if let Some(index) = self.free_list.pop() {
            let slot = &mut self.slots[index as usize];
            slot.shape = Some(shape);
            ShapeId::new(index, slot.generation)
        } else {
            let index = self.slots.len() as u32;
            self.slots.push(ShapeSlot2d {
                generation: 1,
                shape: Some(shape),
            });
            ShapeId::new(index, 1)
        }
    }

    #[inline]
    #[must_use]
    pub fn get(&self, id: ShapeId) -> Option<&Shape2d> {
        let slot = self.slots.get(id.index as usize)?;
        if slot.generation == id.generation {
            slot.shape.as_ref()
        } else {
            None
        }
    }

    pub fn remove(&mut self, id: ShapeId) -> Option<Shape2d> {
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
    pub fn compute_world_aabb(&self, id: ShapeId, pose: Pose2d) -> Option<Aabb2d> {
        let shape = self.get(id)?;
        match shape {
            Shape2d::Compound(children) => {
                let mut iter = children.iter().filter_map(|child| {
                    self.compute_world_aabb(child.shape_id, pose.compose(child.pose))
                });
                let first = iter.next()?;
                Some(iter.fold(first, Aabb2d::union))
            }
            _ => Some(shape.world_aabb(pose)),
        }
    }
}
