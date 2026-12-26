//! 2D rigid transforms (`Pose2d`), axis-aligned bounding boxes (`Aabb2d`), and normalized rays (`Ray2d`).

use glam::Vec2;
use serde::{Deserialize, Serialize};

/// 2D rigid transform (translation + counter-clockwise rotation in radians).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Pose2d {
    pub translation: Vec2,
    /// Rotation in radians (counter-clockwise).
    pub rotation: f32,
}

impl Pose2d {
    pub const IDENTITY: Self = Self {
        translation: Vec2::ZERO,
        rotation: 0.0,
    };

    #[inline]
    #[must_use]
    pub const fn new(translation: Vec2, rotation: f32) -> Self {
        Self {
            translation,
            rotation,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_translation(translation: Vec2) -> Self {
        Self {
            translation,
            rotation: 0.0,
        }
    }

    #[inline]
    #[must_use]
    pub fn rotate_vec(self, v: Vec2) -> Vec2 {
        if self.rotation == 0.0 {
            v
        } else {
            Vec2::from_angle(self.rotation).rotate(v)
        }
    }

    #[inline]
    #[must_use]
    pub fn inverse_rotate_vec(self, v: Vec2) -> Vec2 {
        if self.rotation == 0.0 {
            v
        } else {
            Vec2::from_angle(-self.rotation).rotate(v)
        }
    }

    #[inline]
    #[must_use]
    pub fn transform_point(self, p: Vec2) -> Vec2 {
        self.translation + self.rotate_vec(p)
    }

    #[inline]
    #[must_use]
    pub fn inverse_transform_point(self, p: Vec2) -> Vec2 {
        self.inverse_rotate_vec(p - self.translation)
    }

    /// Composes `self * child` (applies `child`, then `self`).
    #[inline]
    #[must_use]
    pub fn compose(self, child: Self) -> Self {
        Self {
            translation: self.transform_point(child.translation),
            rotation: self.rotation + child.rotation,
        }
    }

    #[inline]
    #[must_use]
    pub fn inverse(self) -> Self {
        let inv_rot = -self.rotation;
        Self {
            translation: Vec2::from_angle(inv_rot).rotate(-self.translation),
            rotation: inv_rot,
        }
    }
}

/// 2D axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Aabb2d {
    pub min: Vec2,
    pub max: Vec2,
}

impl Aabb2d {
    #[inline]
    #[must_use]
    pub fn new(min: Vec2, max: Vec2) -> Self {
        Self {
            min: min.min(max),
            max: min.max(max),
        }
    }

    #[inline]
    #[must_use]
    pub fn from_center_half_extents(center: Vec2, half_extents: Vec2) -> Self {
        let he = half_extents.abs();
        Self {
            min: center - he,
            max: center + he,
        }
    }

    #[inline]
    #[must_use]
    pub fn center(self) -> Vec2 {
        (self.min + self.max) * 0.5
    }

    #[inline]
    #[must_use]
    pub fn half_extents(self) -> Vec2 {
        (self.max - self.min) * 0.5
    }

    #[inline]
    #[must_use]
    pub fn expand(self, margin: f32) -> Self {
        let m = Vec2::splat(margin.max(0.0));
        Self {
            min: self.min - m,
            max: self.max + m,
        }
    }

    #[inline]
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[inline]
    #[must_use]
    pub fn intersects(self, other: Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
    }

    #[inline]
    #[must_use]
    pub fn contains_point(self, p: Vec2) -> bool {
        p.x >= self.min.x && p.x <= self.max.x && p.y >= self.min.y && p.y <= self.max.y
    }

    #[inline]
    #[must_use]
    pub fn contains_aabb(self, other: Self) -> bool {
        other.min.x >= self.min.x
            && other.max.x <= self.max.x
            && other.min.y >= self.min.y
            && other.max.y <= self.max.y
    }

    /// Perimeter (2D analogue of 3D surface area for SAH/BVH cost metrics).
    #[inline]
    #[must_use]
    pub fn perimeter(self) -> f32 {
        let d = self.max - self.min;
        2.0 * (d.x + d.y)
    }

    /// Slab ray-AABB intersection. Returns `(t_enter, t_exit)` in `[0, max_dist]` if hit.
    #[inline]
    #[must_use]
    pub fn ray_intersect(self, ray: Ray2d, max_dist: f32) -> Option<(f32, f32)> {
        if max_dist < 0.0 || !max_dist.is_finite() {
            return None;
        }
        let mut tmin = 0.0f32;
        let mut tmax = max_dist;

        for axis in 0..2 {
            let origin = ray.origin[axis];
            let dir = ray.dir[axis];
            let min_b = self.min[axis];
            let max_b = self.max[axis];

            if dir.abs() < 1e-12 {
                if origin < min_b || origin > max_b {
                    return None;
                }
            } else {
                let inv_d = 1.0 / dir;
                let mut t0 = (min_b - origin) * inv_d;
                let mut t1 = (max_b - origin) * inv_d;
                if t0 > t1 {
                    std::mem::swap(&mut t0, &mut t1);
                }
                tmin = tmin.max(t0);
                tmax = tmax.min(t1);
                if tmin > tmax {
                    return None;
                }
            }
        }
        Some((tmin, tmax))
    }
}

/// 2D ray with guaranteed unit-length direction.
///
/// Distance parameters (`max_dist`, `RayHit2d::distance`) are always world-space distances.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ray2d {
    pub origin: Vec2,
    dir: Vec2,
}

impl Ray2d {
    /// Constructs a normalized 2D ray. Returns `None` if `dir` is zero-length or non-finite.
    #[inline]
    #[must_use]
    pub fn new(origin: Vec2, dir: Vec2) -> Option<Self> {
        if !origin.is_finite() || !dir.is_finite() {
            return None;
        }
        let len_sq = dir.length_squared();
        if len_sq <= 1e-12 {
            return None;
        }
        Some(Self {
            origin,
            dir: dir / len_sq.sqrt(),
        })
    }

    /// Constructs a ray assuming `unit_dir` is already normalized.
    #[inline]
    #[must_use]
    pub fn new_unchecked(origin: Vec2, unit_dir: Vec2) -> Self {
        debug_assert!((unit_dir.length_squared() - 1.0).abs() < 1e-3);
        Self {
            origin,
            dir: unit_dir,
        }
    }

    #[inline]
    #[must_use]
    pub const fn dir(self) -> Vec2 {
        self.dir
    }

    #[inline]
    #[must_use]
    pub fn point_at(self, distance: f32) -> Vec2 {
        self.origin + self.dir * distance
    }
}
