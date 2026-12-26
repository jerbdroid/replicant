//! 3D rigid transforms (`Pose3d`), axis-aligned bounding boxes (`Aabb3d`), and normalized rays (`Ray3d`).

use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

/// 3D rigid transform (translation + unit quaternion rotation, right-handed Y-up).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pose3d {
    pub translation: Vec3,
    pub rotation: Quat,
}

impl Default for Pose3d {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Pose3d {
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
    };

    #[inline]
    #[must_use]
    pub fn new(translation: Vec3, rotation: Quat) -> Self {
        Self {
            translation,
            rotation: rotation.normalize(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_translation(translation: Vec3) -> Self {
        Self {
            translation,
            rotation: Quat::IDENTITY,
        }
    }

    #[inline]
    #[must_use]
    pub fn rotate_vec(self, v: Vec3) -> Vec3 {
        self.rotation * v
    }

    #[inline]
    #[must_use]
    pub fn inverse_rotate_vec(self, v: Vec3) -> Vec3 {
        self.rotation.conjugate() * v
    }

    #[inline]
    #[must_use]
    pub fn transform_point(self, p: Vec3) -> Vec3 {
        self.translation + self.rotation * p
    }

    #[inline]
    #[must_use]
    pub fn inverse_transform_point(self, p: Vec3) -> Vec3 {
        self.rotation.conjugate() * (p - self.translation)
    }

    /// Composes `self * child` (applies `child`, then `self`).
    #[inline]
    #[must_use]
    pub fn compose(self, child: Self) -> Self {
        Self {
            translation: self.transform_point(child.translation),
            rotation: (self.rotation * child.rotation).normalize(),
        }
    }

    #[inline]
    #[must_use]
    pub fn inverse(self) -> Self {
        let inv_rot = self.rotation.conjugate();
        Self {
            translation: inv_rot * (-self.translation),
            rotation: inv_rot,
        }
    }
}

/// 3D axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Aabb3d {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb3d {
    #[inline]
    #[must_use]
    pub fn new(min: Vec3, max: Vec3) -> Self {
        Self {
            min: min.min(max),
            max: min.max(max),
        }
    }

    #[inline]
    #[must_use]
    pub fn from_center_half_extents(center: Vec3, half_extents: Vec3) -> Self {
        let he = half_extents.abs();
        Self {
            min: center - he,
            max: center + he,
        }
    }

    #[inline]
    #[must_use]
    pub fn center(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    #[inline]
    #[must_use]
    pub fn half_extents(self) -> Vec3 {
        (self.max - self.min) * 0.5
    }

    #[inline]
    #[must_use]
    pub fn expand(self, margin: f32) -> Self {
        let m = Vec3::splat(margin.max(0.0));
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
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }

    #[inline]
    #[must_use]
    pub fn contains_point(self, p: Vec3) -> bool {
        p.x >= self.min.x
            && p.x <= self.max.x
            && p.y >= self.min.y
            && p.y <= self.max.y
            && p.z >= self.min.z
            && p.z <= self.max.z
    }

    #[inline]
    #[must_use]
    pub fn contains_aabb(self, other: Self) -> bool {
        other.min.x >= self.min.x
            && other.max.x <= self.max.x
            && other.min.y >= self.min.y
            && other.max.y <= self.max.y
            && other.min.z >= self.min.z
            && other.max.z <= self.max.z
    }

    /// Surface area for SAH/BVH cost metrics.
    #[inline]
    #[must_use]
    pub fn surface_area(self) -> f32 {
        let d = self.max - self.min;
        2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
    }

    /// Slab ray-AABB intersection. Returns `(t_enter, t_exit)` in `[0, max_dist]` if hit.
    #[inline]
    #[must_use]
    pub fn ray_intersect(self, ray: Ray3d, max_dist: f32) -> Option<(f32, f32)> {
        if max_dist < 0.0 || !max_dist.is_finite() {
            return None;
        }
        let mut tmin = 0.0f32;
        let mut tmax = max_dist;

        for axis in 0..3 {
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

/// 3D ray with guaranteed unit-length direction.
///
/// Distance parameters (`max_dist`, `RayHit3d::distance`) are always world-space distances.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ray3d {
    pub origin: Vec3,
    dir: Vec3,
}

impl Ray3d {
    /// Constructs a normalized 3D ray. Returns `None` if `dir` is zero-length or non-finite.
    #[inline]
    #[must_use]
    pub fn new(origin: Vec3, dir: Vec3) -> Option<Self> {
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
    pub fn new_unchecked(origin: Vec3, unit_dir: Vec3) -> Self {
        debug_assert!((unit_dir.length_squared() - 1.0).abs() < 1e-3);
        Self {
            origin,
            dir: unit_dir,
        }
    }

    #[inline]
    #[must_use]
    pub const fn dir(self) -> Vec3 {
        self.dir
    }

    #[inline]
    #[must_use]
    pub fn point_at(self, distance: f32) -> Vec3 {
        self.origin + self.dir * distance
    }
}
