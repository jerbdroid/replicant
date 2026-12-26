//! Directional one-way contact acceptance policies shared by overlap, sweep, and movement.

use glam::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// 2D directional contact acceptance policy (e.g., jump-through platforms or one-way gates).
///
/// Modeled orthogonally to `ColliderMobility` and `ColliderRole` so a collider may be
/// static or kinematic, solid or sensor, while enforcing a directional entry rule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OneWayPolicy2d {
    /// Unit normal in collider-local space pointing toward the permitted approach side.
    pub local_normal: Vec2,
    /// Tolerance allowing a support point slightly inside the plane at sweep start to still count.
    pub margin: f32,
}

impl OneWayPolicy2d {
    /// Standard upward-facing one-way platform (+Y normal).
    pub const UP: Self = Self {
        local_normal: Vec2::Y,
        margin: 0.02,
    };

    #[inline]
    #[must_use]
    pub fn new(local_normal: Vec2, margin: f32) -> Self {
        Self {
            local_normal: local_normal.normalize_or(Vec2::Y),
            margin: margin.max(0.0),
        }
    }

    /// Transforms the local normal into world space given the collider's world rotation (radians).
    #[inline]
    #[must_use]
    pub fn world_normal(&self, world_rotation: f32) -> Vec2 {
        Vec2::from_angle(world_rotation)
            .rotate(self.local_normal)
            .normalize_or(Vec2::Y)
    }
}

/// 3D directional contact acceptance policy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OneWayPolicy3d {
    /// Unit normal in collider-local space pointing toward the permitted approach side.
    pub local_normal: Vec3,
    /// Tolerance allowing a support point slightly inside the plane at sweep start to still count.
    pub margin: f32,
}

impl OneWayPolicy3d {
    /// Standard upward-facing one-way platform (+Y normal, right-handed Y-up).
    pub const UP: Self = Self {
        local_normal: Vec3::Y,
        margin: 0.02,
    };

    #[inline]
    #[must_use]
    pub fn new(local_normal: Vec3, margin: f32) -> Self {
        Self {
            local_normal: local_normal.normalize_or(Vec3::Y),
            margin: margin.max(0.0),
        }
    }

    /// Transforms the local normal into world space given the collider's world rotation.
    #[inline]
    #[must_use]
    pub fn world_normal(&self, world_rotation: Quat) -> Vec3 {
        (world_rotation * self.local_normal).normalize_or(Vec3::Y)
    }
}

/// Context evaluated against a 2D one-way policy during sweeps and overlaps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OneWayContext2d {
    /// Support point of the moving shape at the start of the sweep (furthest point along `-normal`).
    pub start_support_point: Vec2,
    /// Motion displacement vector for the sweep (or zero for static overlap queries).
    pub motion_delta: Vec2,
    /// Whether the mover was already penetrating/passing through this one-way collider last tick.
    pub was_penetrating: bool,
    /// Whether the mover is actively dropping through this collider.
    pub drop_through: bool,
}

/// Context evaluated against a 3D one-way policy during sweeps and overlaps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OneWayContext3d {
    /// Support point of the moving shape at the start of the sweep (furthest point along `-normal`).
    pub start_support_point: Vec3,
    /// Motion displacement vector for the sweep (or zero for static overlap queries).
    pub motion_delta: Vec3,
    /// Whether the mover was already penetrating/passing through this one-way collider last tick.
    pub was_penetrating: bool,
    /// Whether the mover is actively dropping through this collider.
    pub drop_through: bool,
}

/// Unified 2D one-way contact acceptance check.
///
/// Accepts the contact only when:
/// 1. Not dropping through and not already penetrating from the previous tick.
/// 2. If moving, approaching against the permitted normal (`dot(delta, N) <= eps`).
/// 3. The mover's start support point `C` is on the permitted side of the platform plane `(P, N)`:
///    `(C - P) · N >= -margin`.
#[inline]
#[must_use]
pub fn accept_one_way_2d(
    policy: &OneWayPolicy2d,
    platform_plane_point: Vec2,
    platform_world_rotation: f32,
    ctx: &OneWayContext2d,
) -> bool {
    if ctx.drop_through || ctx.was_penetrating {
        return false;
    }
    let n = policy.world_normal(platform_world_rotation);
    let motion_len_sq = ctx.motion_delta.length_squared();
    if motion_len_sq > 1e-12 && ctx.motion_delta.dot(n) > 1e-5 {
        return false;
    }
    let signed_dist = (ctx.start_support_point - platform_plane_point).dot(n);
    signed_dist >= -policy.margin
}

/// Unified 3D one-way contact acceptance check.
#[inline]
#[must_use]
pub fn accept_one_way_3d(
    policy: &OneWayPolicy3d,
    platform_plane_point: Vec3,
    platform_world_rotation: Quat,
    ctx: &OneWayContext3d,
) -> bool {
    if ctx.drop_through || ctx.was_penetrating {
        return false;
    }
    let n = policy.world_normal(platform_world_rotation);
    let motion_len_sq = ctx.motion_delta.length_squared();
    if motion_len_sq > 1e-12 && ctx.motion_delta.dot(n) > 1e-5 {
        return false;
    }
    let signed_dist = (ctx.start_support_point - platform_plane_point).dot(n);
    signed_dist >= -policy.margin
}
