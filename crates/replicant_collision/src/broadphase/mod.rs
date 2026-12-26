//! Broadphase spatial acceleration structures (Static BVH + Dynamic Fat-AABB Tree)
//! shared across both 2D (`Aabb2d`) and 3D (`Aabb3d`).

pub mod aabb_tree;
pub mod static_bvh;

pub use aabb_tree::{DynamicAabbTree, ProxyId};
pub use static_bvh::StaticBvh;

use crate::dim2::pose::{Aabb2d, Ray2d};
use crate::dim3::pose::{Aabb3d, Ray3d};

/// Dimension-agnostic axis-aligned bounding volume trait for broadphase trees.
pub trait Bound: Copy + Clone + Send + Sync + 'static {
    type Ray: Copy;

    fn union(self, other: Self) -> Self;
    fn expand(self, margin: f32) -> Self;
    fn intersects(self, other: Self) -> bool;
    fn contains_aabb(self, other: Self) -> bool;
    fn cost(self) -> f32;
    fn center_axis(self, axis: usize) -> f32;
    fn longest_axis(self) -> usize;
    fn ray_intersect(self, ray: Self::Ray, max_dist: f32) -> Option<(f32, f32)>;
}

impl Bound for Aabb2d {
    type Ray = Ray2d;

    #[inline]
    fn union(self, other: Self) -> Self {
        Aabb2d::union(self, other)
    }

    #[inline]
    fn expand(self, margin: f32) -> Self {
        Aabb2d::expand(self, margin)
    }

    #[inline]
    fn intersects(self, other: Self) -> bool {
        Aabb2d::intersects(self, other)
    }

    #[inline]
    fn contains_aabb(self, other: Self) -> bool {
        Aabb2d::contains_aabb(self, other)
    }

    #[inline]
    fn cost(self) -> f32 {
        self.perimeter()
    }

    #[inline]
    fn center_axis(self, axis: usize) -> f32 {
        0.5 * (self.min[axis] + self.max[axis])
    }

    #[inline]
    fn longest_axis(self) -> usize {
        let d = self.max - self.min;
        if d.x >= d.y { 0 } else { 1 }
    }

    #[inline]
    fn ray_intersect(self, ray: Self::Ray, max_dist: f32) -> Option<(f32, f32)> {
        Aabb2d::ray_intersect(self, ray, max_dist)
    }
}

impl Bound for Aabb3d {
    type Ray = Ray3d;

    #[inline]
    fn union(self, other: Self) -> Self {
        Aabb3d::union(self, other)
    }

    #[inline]
    fn expand(self, margin: f32) -> Self {
        Aabb3d::expand(self, margin)
    }

    #[inline]
    fn intersects(self, other: Self) -> bool {
        Aabb3d::intersects(self, other)
    }

    #[inline]
    fn contains_aabb(self, other: Self) -> bool {
        Aabb3d::contains_aabb(self, other)
    }

    #[inline]
    fn cost(self) -> f32 {
        self.surface_area()
    }

    #[inline]
    fn center_axis(self, axis: usize) -> f32 {
        0.5 * (self.min[axis] + self.max[axis])
    }

    #[inline]
    fn longest_axis(self) -> usize {
        let d = self.max - self.min;
        if d.x >= d.y && d.x >= d.z {
            0
        } else if d.y >= d.z {
            1
        } else {
            2
        }
    }

    #[inline]
    fn ray_intersect(self, ray: Self::Ray, max_dist: f32) -> Option<(f32, f32)> {
        Aabb3d::ray_intersect(self, ray, max_dist)
    }
}
