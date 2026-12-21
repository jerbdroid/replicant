use glam::{Mat4, Vec3, Vec4};

use super::mesh_data::Aabb;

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
        if !aabb.is_valid() {
            return true;
        }
        let center = aabb.center();
        let extents = aabb.half_extents();

        for (i, plane) in self.planes.iter().enumerate() {
            if (plane_mask & (1u8 << i)) == 0 {
                continue;
            }
            let normal = plane.truncate();
            let dist = normal.dot(center) + plane.w;
            let radius = normal.abs().dot(extents);
            if dist + radius < 0.0 {
                return false;
            }
        }
        true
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
}
