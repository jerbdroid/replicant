use glam::{Mat4, Vec3, Vec4};

use super::mesh_data::Aabb;

/// Result of testing a bounding volume against a [`Frustum`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrustumIntersection {
    /// Strictly outside at least one enabled frustum plane.
    Outside,
    /// Straddles at least one enabled frustum plane (partially inside).
    Intersecting,
    /// Strictly inside all enabled frustum planes.
    Inside,
}

/// Six-plane view frustum in world space for right-handed `[0, 1]` NDC depth projections.
///
/// Each plane is stored as `Vec4(nx, ny, nz, d)` with an inward-pointing unit normal such that
/// any point `p` inside the frustum satisfies `n.dot(p) + d >= 0.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frustum {
    /// Planes ordered `[Left, Right, Bottom, Top, Near, Far]`.
    pub planes: [Vec4; 6],
}

impl Frustum {
    pub const PLANE_LEFT: u8 = 1 << 0;
    pub const PLANE_RIGHT: u8 = 1 << 1;
    pub const PLANE_BOTTOM: u8 = 1 << 2;
    pub const PLANE_TOP: u8 = 1 << 3;
    pub const PLANE_NEAR: u8 = 1 << 4;
    pub const PLANE_FAR: u8 = 1 << 5;

    /// Bitmask enabling all 6 frustum planes.
    pub const ALL_PLANES: u8 = Self::PLANE_LEFT
        | Self::PLANE_RIGHT
        | Self::PLANE_BOTTOM
        | Self::PLANE_TOP
        | Self::PLANE_NEAR
        | Self::PLANE_FAR;

    /// Bitmask enabling all planes except `Near` (useful for directional shadow frustums where
    /// occluders behind the shadow camera's near plane can still cast shadows into the view).
    pub const WITHOUT_NEAR: u8 = Self::ALL_PLANES & !Self::PLANE_NEAR;

    /// Extracts 6 normalized inward-pointing frustum planes from a `projection * view` matrix
    /// using the Gribb–Hartmann method for `[0, 1]` NDC depth (`-w <= x, y <= w`, `0 <= z <= w`).
    ///
    /// Works identically for perspective and orthographic projections, and is invariant to
    /// Vulkan's `flip_y` projection convention (negating clip Y simply swaps `Bottom`/`Top`).
    #[must_use]
    pub fn from_view_projection(view_proj: Mat4) -> Self {
        let r0 = view_proj.row(0);
        let r1 = view_proj.row(1);
        let r2 = view_proj.row(2);
        let r3 = view_proj.row(3);

        Self {
            planes: [
                normalize_plane(r3 + r0), // Left:   -w <= x
                normalize_plane(r3 - r0), // Right:   x <= w
                normalize_plane(r3 + r1), // Bottom: -w <= y
                normalize_plane(r3 - r1), // Top:     y <= w
                normalize_plane(r2),      // Near:    0 <= z
                normalize_plane(r3 - r2), // Far:     z <= w
            ],
        }
    }

    /// Returns `true` if `point` lies inside or on the boundary of all 6 frustum planes.
    #[inline]
    #[must_use]
    pub fn contains_point(&self, point: Vec3) -> bool {
        for plane in &self.planes {
            if plane.truncate().dot(point) + plane.w < 0.0 {
                return false;
            }
        }
        true
    }

    /// Returns `true` if the world-space sphere `(center, radius)` intersects or lies inside
    /// all 6 frustum planes.
    #[inline]
    #[must_use]
    pub fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        let r = radius.max(0.0);
        for plane in &self.planes {
            if plane.truncate().dot(center) + plane.w < -r {
                return false;
            }
        }
        true
    }

    /// Classifies the world-space `aabb` against the subset of planes enabled in `plane_mask`.
    ///
    /// - [`FrustumIntersection::Outside`]: strictly outside at least one enabled plane.
    /// - [`FrustumIntersection::Inside`]: strictly inside every enabled plane.
    /// - [`FrustumIntersection::Intersecting`]: straddles at least one enabled plane (candidate
    ///   for tighter [`Self::intersects_obb_masked`] refinement).
    ///
    /// Invalid/empty AABBs (`!aabb.is_valid()`) fail-safe to [`FrustumIntersection::Inside`].
    #[inline]
    #[must_use]
    pub fn classify_aabb_masked(&self, aabb: &Aabb, plane_mask: u8) -> FrustumIntersection {
        if !aabb.is_valid() {
            return FrustumIntersection::Inside;
        }
        let center = aabb.center();
        let extents = aabb.half_extents();
        let mut intersecting = false;

        for (i, plane) in self.planes.iter().enumerate() {
            if (plane_mask & (1u8 << i)) == 0 {
                continue;
            }
            let normal = plane.truncate();
            let dist = normal.dot(center) + plane.w;
            let radius = normal.abs().dot(extents);
            if dist + radius < 0.0 {
                return FrustumIntersection::Outside;
            }
            if dist - radius < 0.0 {
                intersecting = true;
            }
        }

        if intersecting {
            FrustumIntersection::Intersecting
        } else {
            FrustumIntersection::Inside
        }
    }

    /// Classifies the world-space `aabb` against all 6 frustum planes.
    #[inline]
    #[must_use]
    pub fn classify_aabb(&self, aabb: &Aabb) -> FrustumIntersection {
        self.classify_aabb_masked(aabb, Self::ALL_PLANES)
    }

    /// Returns `true` if the world-space `aabb` intersects or lies inside this frustum.
    ///
    /// Invalid/empty AABBs (`!aabb.is_valid()`) fail-safe to `true` so uninitialized or
    /// custom-displaced geometry is never silently culled.
    #[inline]
    #[must_use]
    pub fn intersects_aabb(&self, aabb: &Aabb) -> bool {
        self.intersects_aabb_masked(aabb, Self::ALL_PLANES)
    }

    /// Returns `true` if the world-space `aabb` intersects the subset of planes enabled in
    /// `plane_mask` (e.g., [`Self::ALL_PLANES`] or [`Self::WITHOUT_NEAR`]).
    #[inline]
    #[must_use]
    pub fn intersects_aabb_masked(&self, aabb: &Aabb, plane_mask: u8) -> bool {
        self.classify_aabb_masked(aabb, plane_mask) != FrustumIntersection::Outside
    }

    /// Tests a mesh-local [`Aabb`] transformed by an affine `model` matrix as an exact
    /// world-space oriented bounding box (OBB) against all 6 frustum planes.
    ///
    /// Eliminates AABB-inflation false positives for elongated rotated objects.
    #[inline]
    #[must_use]
    pub fn intersects_obb(&self, local_aabb: &Aabb, model: Mat4) -> bool {
        self.intersects_obb_masked(local_aabb, model, Self::ALL_PLANES)
    }

    /// Tests a mesh-local [`Aabb`] transformed by an affine `model` matrix as an exact
    /// world-space oriented bounding box (OBB) against the planes enabled in `plane_mask`.
    #[inline]
    #[must_use]
    pub fn intersects_obb_masked(&self, local_aabb: &Aabb, model: Mat4, plane_mask: u8) -> bool {
        if !local_aabb.is_valid() {
            return true;
        }
        let world_center = model.transform_point3(local_aabb.center());
        let extents = local_aabb.half_extents();
        let axis_x = model.x_axis.truncate() * extents.x;
        let axis_y = model.y_axis.truncate() * extents.y;
        let axis_z = model.z_axis.truncate() * extents.z;

        for (i, plane) in self.planes.iter().enumerate() {
            if (plane_mask & (1u8 << i)) == 0 {
                continue;
            }
            let normal = plane.truncate();
            let dist = normal.dot(world_center) + plane.w;
            let radius = normal.dot(axis_x).abs()
                + normal.dot(axis_y).abs()
                + normal.dot(axis_z).abs();
            if dist + radius < 0.0 {
                return false;
            }
        }
        true
    }
}

/// Result of testing 4 SoA-packed AABBs against a [`FrustumSoa`] with per-lane plane-mask
/// propagation for hierarchical BVH traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrustumSoaResult {
    /// 4-bit mask where bit `lane` (`1 << lane`) is set if that lane is strictly outside at least
    /// one enabled frustum plane.
    pub outside_mask: u32,
    /// Per-lane bitmask of enabled planes that lane straddles. When `is_outside(lane)` is `false`,
    /// `child_plane_masks[lane] == 0` means the lane is strictly inside all enabled planes and
    /// descendants need no further frustum testing.
    pub child_plane_masks: [u8; 4],
}

impl FrustumSoaResult {
    /// Returns `true` if `lane` (`0..4`) is strictly outside the frustum.
    #[inline]
    #[must_use]
    pub const fn is_outside(&self, lane: usize) -> bool {
        (self.outside_mask & (1u32 << lane)) != 0
    }

    /// Returns `true` if `lane` (`0..4`) is strictly inside all enabled frustum planes.
    #[inline]
    #[must_use]
    pub const fn is_inside(&self, lane: usize) -> bool {
        !self.is_outside(lane) && self.child_plane_masks[lane] == 0
    }

    /// Returns `true` if `lane` (`0..4`) straddles at least one enabled frustum plane.
    #[inline]
    #[must_use]
    pub const fn is_intersecting(&self, lane: usize) -> bool {
        !self.is_outside(lane) && self.child_plane_masks[lane] != 0
    }

    /// Converts `lane` (`0..4`) into a [`FrustumIntersection`] classification.
    #[inline]
    #[must_use]
    pub const fn classification(&self, lane: usize) -> FrustumIntersection {
        if self.is_outside(lane) {
            FrustumIntersection::Outside
        } else if self.child_plane_masks[lane] != 0 {
            FrustumIntersection::Intersecting
        } else {
            FrustumIntersection::Inside
        }
    }
}

/// Structure-of-Arrays (SoA) pre-splatted representation of a [`Frustum`] for 4-wide SIMD
/// AABB classification using `glam::Vec4` (`__m128` / NEON).
///
/// Build once per active view with [`Self::from_frustum`] and test 4 world-space [`Aabb`]s at a
/// time with [`Self::classify_aabb_x4_masked`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrustumSoa {
    nx: [Vec4; 6],
    ny: [Vec4; 6],
    nz: [Vec4; 6],
    d: [Vec4; 6],
    abs_nx: [Vec4; 6],
    abs_ny: [Vec4; 6],
    abs_nz: [Vec4; 6],
}

impl FrustumSoa {
    /// Pre-splats all 6 planes of `frustum` into 4-wide SIMD vectors.
    #[inline]
    #[must_use]
    pub fn from_frustum(frustum: &Frustum) -> Self {
        let mut nx = [Vec4::ZERO; 6];
        let mut ny = [Vec4::ZERO; 6];
        let mut nz = [Vec4::ZERO; 6];
        let mut d = [Vec4::ZERO; 6];
        let mut abs_nx = [Vec4::ZERO; 6];
        let mut abs_ny = [Vec4::ZERO; 6];
        let mut abs_nz = [Vec4::ZERO; 6];

        for i in 0..6 {
            let p = frustum.planes[i];
            nx[i] = Vec4::splat(p.x);
            ny[i] = Vec4::splat(p.y);
            nz[i] = Vec4::splat(p.z);
            d[i] = Vec4::splat(p.w);
            abs_nx[i] = Vec4::splat(p.x.abs());
            abs_ny[i] = Vec4::splat(p.y.abs());
            abs_nz[i] = Vec4::splat(p.z.abs());
        }

        Self {
            nx,
            ny,
            nz,
            d,
            abs_nx,
            abs_ny,
            abs_nz,
        }
    }

    /// Classifies 4 world-space [`Aabb`]s simultaneously against all 6 frustum planes.
    #[inline]
    #[must_use]
    pub fn classify_aabb_x4(&self, aabbs: &[Aabb; 4]) -> [FrustumIntersection; 4] {
        self.classify_aabb_x4_masked(aabbs, Frustum::ALL_PLANES)
    }

    /// Classifies 4 world-space [`Aabb`]s simultaneously against the planes enabled in `plane_mask`.
    ///
    /// Invalid/empty AABBs (`!aabb.is_valid()`) fail-safe to [`FrustumIntersection::Inside`].
    #[inline]
    #[must_use]
    pub fn classify_aabb_x4_masked(
        &self,
        aabbs: &[Aabb; 4],
        plane_mask: u8,
    ) -> [FrustumIntersection; 4] {
        let mut c = [Vec3::ZERO; 4];
        let mut e = [Vec3::ZERO; 4];
        let mut invalid_mask = 0u32;

        for i in 0..4 {
            if aabbs[i].is_valid() {
                c[i] = aabbs[i].center();
                e[i] = aabbs[i].half_extents();
            } else {
                invalid_mask |= 1u32 << i;
            }
        }

        let cx = Vec4::new(c[0].x, c[1].x, c[2].x, c[3].x);
        let cy = Vec4::new(c[0].y, c[1].y, c[2].y, c[3].y);
        let cz = Vec4::new(c[0].z, c[1].z, c[2].z, c[3].z);
        let ex = Vec4::new(e[0].x, e[1].x, e[2].x, e[3].x);
        let ey = Vec4::new(e[0].y, e[1].y, e[2].y, e[3].y);
        let ez = Vec4::new(e[0].z, e[1].z, e[2].z, e[3].z);

        let mut results = self.classify_soa_x4_masked(cx, cy, cz, ex, ey, ez, plane_mask);
        if invalid_mask != 0 {
            for (i, res) in results.iter_mut().enumerate() {
                if (invalid_mask & (1u32 << i)) != 0 {
                    *res = FrustumIntersection::Inside;
                }
            }
        }
        results
    }

    /// Classifies 4 valid AABBs packed in SoA form (`center`, `half_extents`) against `plane_mask`.
    #[inline]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn classify_soa_x4_masked(
        &self,
        cx: Vec4,
        cy: Vec4,
        cz: Vec4,
        ex: Vec4,
        ey: Vec4,
        ez: Vec4,
        plane_mask: u8,
    ) -> [FrustumIntersection; 4] {
        let mut outside_mask = 0u32;
        let mut intersect_mask = 0u32;

        for i in 0..6 {
            if (plane_mask & (1u8 << i)) == 0 {
                continue;
            }
            let dist = self.nx[i] * cx + self.ny[i] * cy + self.nz[i] * cz + self.d[i];
            let radius = self.abs_nx[i] * ex + self.abs_ny[i] * ey + self.abs_nz[i] * ez;

            outside_mask |= (dist + radius).cmplt(Vec4::ZERO).bitmask();
            if outside_mask == 0b1111 {
                return [FrustumIntersection::Outside; 4];
            }
            intersect_mask |= (dist - radius).cmplt(Vec4::ZERO).bitmask();
        }

        let mut out = [FrustumIntersection::Inside; 4];
        for (lane, slot) in out.iter_mut().enumerate() {
            let bit = 1u32 << lane;
            if (outside_mask & bit) != 0 {
                *slot = FrustumIntersection::Outside;
            } else if (intersect_mask & bit) != 0 {
                *slot = FrustumIntersection::Intersecting;
            }
        }
        out
    }

    /// Classifies 4 valid AABBs packed in SoA form (`center`, `half_extents`) against `plane_mask`
    /// and returns per-lane narrowed plane masks for hierarchical plane-mask propagation.
    ///
    /// For any non-outside lane, `result.child_plane_masks[lane]` contains only the subset of
    /// `plane_mask` that the box actually straddles; descendants only need to test those planes
    /// (and `0` indicates the entire subtree is strictly inside the frustum).
    #[inline]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn classify_soa_x4_propagated(
        &self,
        cx: Vec4,
        cy: Vec4,
        cz: Vec4,
        ex: Vec4,
        ey: Vec4,
        ez: Vec4,
        plane_mask: u8,
    ) -> FrustumSoaResult {
        let mut outside_mask = 0u32;
        let mut child_plane_masks = [0u8; 4];

        for i in 0..6 {
            let plane_bit = 1u8 << i;
            if (plane_mask & plane_bit) == 0 {
                continue;
            }
            let dist = self.nx[i] * cx + self.ny[i] * cy + self.nz[i] * cz + self.d[i];
            let radius = self.abs_nx[i] * ex + self.abs_ny[i] * ey + self.abs_nz[i] * ez;

            outside_mask |= (dist + radius).cmplt(Vec4::ZERO).bitmask();
            if outside_mask == 0b1111 {
                return FrustumSoaResult {
                    outside_mask: 0b1111,
                    child_plane_masks: [0; 4],
                };
            }

            let straddle = (dist - radius).cmplt(Vec4::ZERO).bitmask();
            if straddle != 0 {
                for (lane, mask) in child_plane_masks.iter_mut().enumerate() {
                    if (straddle & (1u32 << lane)) != 0 {
                        *mask |= plane_bit;
                    }
                }
            }
        }

        FrustumSoaResult {
            outside_mask,
            child_plane_masks,
        }
    }
}

#[inline]
fn normalize_plane(plane: Vec4) -> Vec4 {
    let len = plane.truncate().length();
    if len > 0.0 {
        plane / len
    } else {
        Vec4::ZERO
    }
}

#[cfg(test)]
mod tests {
    use glam::Quat;

    use super::*;

    fn perspective_vp(flip_y: bool) -> Mat4 {
        let view = Mat4::look_to_rh(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z, Vec3::Y);
        let mut proj = Mat4::perspective_rh(60.0_f32.to_radians(), 16.0 / 9.0, 1.0, 20.0);
        if flip_y {
            proj.y_axis.y = -proj.y_axis.y;
        }
        proj * view
    }

    fn ortho_vp(flip_y: bool) -> Mat4 {
        let view = Mat4::look_to_rh(Vec3::new(0.0, 0.0, 10.0), Vec3::NEG_Z, Vec3::Y);
        let mut proj = Mat4::orthographic_rh(-5.0, 5.0, -3.0, 3.0, 1.0, 20.0);
        if flip_y {
            proj.y_axis.y = -proj.y_axis.y;
        }
        proj * view
    }

    #[test]
    fn perspective_frustum_culls_outside_and_keeps_inside_for_both_flip_y_modes() {
        for flip_y in [false, true] {
            let frustum = Frustum::from_view_projection(perspective_vp(flip_y));

            // Origin (z = 0, distance 5 from camera at z = 5) is well inside [near=1, far=20].
            let origin_box = Aabb::from_center_extents(Vec3::ZERO, Vec3::splat(0.5));
            assert!(frustum.contains_point(Vec3::ZERO));
            assert!(frustum.intersects_aabb(&origin_box));

            // Behind camera / in front of near plane (camera z=5, near plane at z=4).
            let behind_cam = Aabb::from_center_extents(Vec3::new(0.0, 0.0, 10.0), Vec3::splat(0.5));
            let before_near = Aabb::from_center_extents(Vec3::new(0.0, 0.0, 4.6), Vec3::splat(0.2));
            assert!(!frustum.intersects_aabb(&behind_cam));
            assert!(!frustum.intersects_aabb(&before_near));

            // Beyond far plane (far plane at z = 5 - 20 = -15).
            let past_far = Aabb::from_center_extents(Vec3::new(0.0, 0.0, -16.0), Vec3::splat(0.5));
            assert!(!frustum.intersects_aabb(&past_far));

            // Straddling far plane -> still visible.
            let straddle_far =
                Aabb::from_center_extents(Vec3::new(0.0, 0.0, -15.2), Vec3::splat(0.5));
            assert!(frustum.intersects_aabb(&straddle_far));

            // Far left, right, top, bottom at z = 0 (half-height at d=5 is 5 * tan(30 deg) ~= 2.89).
            let far_left = Aabb::from_center_extents(Vec3::new(-10.0, 0.0, 0.0), Vec3::splat(0.5));
            let far_right = Aabb::from_center_extents(Vec3::new(10.0, 0.0, 0.0), Vec3::splat(0.5));
            let far_top = Aabb::from_center_extents(Vec3::new(0.0, 6.0, 0.0), Vec3::splat(0.5));
            let far_bottom = Aabb::from_center_extents(Vec3::new(0.0, -6.0, 0.0), Vec3::splat(0.5));
            assert!(!frustum.intersects_aabb(&far_left));
            assert!(!frustum.intersects_aabb(&far_right));
            assert!(!frustum.intersects_aabb(&far_top));
            assert!(!frustum.intersects_aabb(&far_bottom));

            // Straddling top plane (~2.89) -> visible.
            let straddle_top =
                Aabb::from_center_extents(Vec3::new(0.0, 3.0, 0.0), Vec3::splat(0.5));
            assert!(frustum.intersects_aabb(&straddle_top));
        }
    }

    #[test]
    fn orthographic_frustum_matches_exact_box_bounds_and_near_mask() {
        for flip_y in [false, true] {
            // Camera at z=10 looking -Z; box is x in [-5, 5], y in [-3, 3], z in [-10, 9].
            let frustum = Frustum::from_view_projection(ortho_vp(flip_y));

            assert!(frustum.intersects_aabb(&Aabb::from_center_extents(
                Vec3::new(4.9, 2.9, 0.0),
                Vec3::splat(0.1)
            )));
            assert!(!frustum.intersects_aabb(&Aabb::from_center_extents(
                Vec3::new(6.0, 0.0, 0.0),
                Vec3::splat(0.5)
            )));
            assert!(!frustum.intersects_aabb(&Aabb::from_center_extents(
                Vec3::new(0.0, -4.0, 0.0),
                Vec3::splat(0.5)
            )));
            assert!(!frustum.intersects_aabb(&Aabb::from_center_extents(
                Vec3::new(0.0, 0.0, -11.0),
                Vec3::splat(0.5)
            )));

            // Behind near plane (z = 12 > 9): culled with ALL_PLANES, kept with WITHOUT_NEAR.
            let behind_near = Aabb::from_center_extents(Vec3::new(0.0, 0.0, 12.0), Vec3::splat(0.5));
            assert!(!frustum.intersects_aabb(&behind_near));
            assert!(frustum.intersects_aabb_masked(&behind_near, Frustum::WITHOUT_NEAR));
        }
    }

    #[test]
    fn aabb_transformed_handles_rotation_non_uniform_and_negative_scale() {
        let local = Aabb::new(Vec3::new(-1.0, -0.5, -0.5), Vec3::new(1.0, 0.5, 0.5));

        // Rotate 90 deg around Y (swaps X and Z extents) + non-uniform/negative scale + translate.
        let model = Mat4::from_scale_rotation_translation(
            Vec3::new(-2.0, 3.0, 4.0),
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            Vec3::new(10.0, 20.0, 30.0),
        );
        let world = local.transformed(model);

        // Local X half-extent (1.0 * 2.0 = 2.0) rotates onto Z; local Z (0.5 * 4.0 = 2.0) onto X;
        // local Y (0.5 * 3.0 = 1.5) stays on Y.
        assert!((world.center() - Vec3::new(10.0, 20.0, 30.0)).length() < 1e-4);
        assert!((world.half_extents() - Vec3::new(2.0, 1.5, 2.0)).length() < 1e-4);

        // Invalid/empty AABB stays empty on transform and fail-safes to visible in frustum test.
        assert!(!Aabb::EMPTY.transformed(model).is_valid());
        let frustum = Frustum::from_view_projection(perspective_vp(true));
        assert!(frustum.intersects_aabb(&Aabb::EMPTY));
    }

    #[test]
    fn classify_aabb_and_obb_refinement_reject_inflated_rotated_aabb_false_positives() {
        // Orthographic box: x in [-5, 5], y in [-3, 3], z in [-10, 9].
        let frustum = Frustum::from_view_projection(ortho_vp(true));

        let inside = Aabb::from_center_extents(Vec3::ZERO, Vec3::splat(0.5));
        let straddling = Aabb::from_center_extents(Vec3::new(5.0, 0.0, 0.0), Vec3::splat(0.5));
        let outside = Aabb::from_center_extents(Vec3::new(8.0, 0.0, 0.0), Vec3::splat(0.5));
        assert_eq!(frustum.classify_aabb(&inside), FrustumIntersection::Inside);
        assert_eq!(
            frustum.classify_aabb(&straddling),
            FrustumIntersection::Intersecting
        );
        assert_eq!(
            frustum.classify_aabb(&outside),
            FrustumIntersection::Outside
        );

        // Long thin beam along local X (half-extents 5.0 x 0.1 x 0.1), rotated 45 deg around Z,
        // placed just outside the top-right corner of the ortho box at (7.0, 5.0, 0.0).
        // World AABB half-extents are ~3.6 x 3.6, so AABB reaches x=3.4, y=1.4 -> Intersecting!
        // Yet the rotated beam itself lies along y - x = -2 (passes through (7,5) with slope +1),
        // whose closest point to the ortho box corner (5,3) is (5,3) -- wait, shift to (7.5, 5.0)
        // or rotate -45 deg? Let's place at (7.5, 4.5, 0.0) rotated -45 deg so the beam runs
        // parallel to the top-right corner outside x + y = 12 (ortho max x + y = 5 + 3 = 8).
        // Even better: tilt against a perspective frustum side plane or place at (7.5, 5.5, 0.0)
        // with +45 deg? For ortho planes (axis-aligned normals), an OBB's projection onto X/Y/Z
        // equals its world AABB's projection! OBB refinement shines against angled planes
        // (perspective frustum side/top/bottom planes)!
        let persp = Frustum::from_view_projection(perspective_vp(true));
        // Perspective camera at (0,0,5) looking -Z, fov_y = 60 deg -> top plane has normal
        // tilted 30 deg from -Y toward -Z: n = (0, -cos(30), -sin(30)) = (0, -0.866, -0.5).
        // At z = 0 (dist 5), top frustum boundary is y = 5 * tan(30) ~= 2.887.
        // Place a thin beam (half-extents 0.1 x 0.1 x 6.0) rotated -30 deg around X so it lies
        // parallel to the top frustum plane, just outside it at (0, 3.6, 0).
        // Its world AABB inflates vertically by 6 * sin(30) = 3.0 -> min.y ~= 0.5 < 2.887 (straddles!),
        // whereas the OBB thickness perpendicular to the top plane is only 0.1 -> strictly outside!
        let beam_local = Aabb::from_center_extents(Vec3::ZERO, Vec3::new(0.1, 0.1, 6.0));
        let beam_model = Mat4::from_scale_rotation_translation(
            Vec3::ONE,
            Quat::from_rotation_x(30.0_f32.to_radians()),
            Vec3::new(0.0, 3.6, 0.0),
        );
        let beam_world_aabb = beam_local.transformed(beam_model);
        assert_eq!(
            persp.classify_aabb(&beam_world_aabb),
            FrustumIntersection::Intersecting
        );
        assert!(!persp.intersects_obb(&beam_local, beam_model));

        // Moving the same rotated beam slightly inside (y = 2.5) must pass OBB test.
        let beam_inside_model = Mat4::from_scale_rotation_translation(
            Vec3::ONE,
            Quat::from_rotation_x(30.0_f32.to_radians()),
            Vec3::new(0.0, 2.5, 0.0),
        );
        assert!(persp.intersects_obb(&beam_local, beam_inside_model));
    }

    #[test]
    fn frustum_soa_x4_matches_scalar_classify_across_all_states_and_invalid_aabbs() {
        let frustum = Frustum::from_view_projection(perspective_vp(true));
        let soa = FrustumSoa::from_frustum(&frustum);

        let batch = [
            Aabb::from_center_extents(Vec3::ZERO, Vec3::splat(0.5)), // Inside
            Aabb::from_center_extents(Vec3::new(0.0, 3.0, 0.0), Vec3::splat(0.5)), // Intersecting
            Aabb::from_center_extents(Vec3::new(20.0, 0.0, 0.0), Vec3::splat(0.5)), // Outside
            Aabb::EMPTY,                                             // Invalid -> Inside fail-safe
        ];

        let simd_res = soa.classify_aabb_x4(&batch);
        for i in 0..4 {
            assert_eq!(simd_res[i], frustum.classify_aabb(&batch[i]));
        }
        assert_eq!(
            simd_res,
            [
                FrustumIntersection::Inside,
                FrustumIntersection::Intersecting,
                FrustumIntersection::Outside,
                FrustumIntersection::Inside,
            ]
        );

        // Verify all-outside early exit.
        let all_out = [
            Aabb::from_center_extents(Vec3::new(0.0, 0.0, 15.0), Vec3::splat(0.5)),
            Aabb::from_center_extents(Vec3::new(-30.0, 0.0, 0.0), Vec3::splat(0.5)),
            Aabb::from_center_extents(Vec3::new(0.0, 30.0, 0.0), Vec3::splat(0.5)),
            Aabb::from_center_extents(Vec3::new(0.0, 0.0, -40.0), Vec3::splat(0.5)),
        ];
        assert_eq!(
            soa.classify_aabb_x4(&all_out),
            [FrustumIntersection::Outside; 4]
        );

        // Verify WITHOUT_NEAR mask parity on orthographic frustum.
        let ortho = Frustum::from_view_projection(ortho_vp(true));
        let ortho_soa = FrustumSoa::from_frustum(&ortho);
        let shadow_batch = [
            Aabb::from_center_extents(Vec3::new(0.0, 0.0, 12.0), Vec3::splat(0.5)), // Behind near
            Aabb::from_center_extents(Vec3::new(6.0, 0.0, 0.0), Vec3::splat(0.5)),  // Outside right
            Aabb::from_center_extents(Vec3::new(5.0, 0.0, 0.0), Vec3::splat(0.5)),  // Straddling
            Aabb::from_center_extents(Vec3::ZERO, Vec3::splat(0.5)),                // Inside
        ];
        let masked_res = ortho_soa.classify_aabb_x4_masked(&shadow_batch, Frustum::WITHOUT_NEAR);
        for i in 0..4 {
            assert_eq!(
                masked_res[i],
                ortho.classify_aabb_masked(&shadow_batch[i], Frustum::WITHOUT_NEAR)
            );
        }
    }
}
