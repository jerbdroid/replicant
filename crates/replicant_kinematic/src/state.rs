//! Explicit `GroundState`, moving `PlatformAttachment` (supporting translation + rotation),
//! and `DropThroughState` for one-way platforms.

use std::collections::HashMap;

use glam::{Quat, Vec2, Vec3};
use replicant_collision::{ColliderHandle, CollisionWorld2d, CollisionWorld3d, Pose2d, Pose3d};
use serde::{Deserialize, Serialize};

/// Explicit 2D grounding classification (distinguishes standable floors from steep sliding slopes).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum GroundState2d {
    #[default]
    Airborne,
    Grounded {
        collider: ColliderHandle,
        normal: Vec2,
        surface_tag: u16,
    },
    Sliding {
        collider: ColliderHandle,
        normal: Vec2,
        surface_tag: u16,
    },
}

impl GroundState2d {
    #[inline]
    #[must_use]
    pub const fn is_grounded(self) -> bool {
        matches!(self, Self::Grounded { .. })
    }

    #[inline]
    #[must_use]
    pub const fn ground_collider(self) -> Option<ColliderHandle> {
        match self {
            Self::Grounded { collider, .. } | Self::Sliding { collider, .. } => Some(collider),
            Self::Airborne => None,
        }
    }
}

/// Explicit 3D grounding classification.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum GroundState3d {
    #[default]
    Airborne,
    Grounded {
        collider: ColliderHandle,
        normal: Vec3,
        surface_tag: u16,
    },
    Sliding {
        collider: ColliderHandle,
        normal: Vec3,
        surface_tag: u16,
    },
}

impl GroundState3d {
    #[inline]
    #[must_use]
    pub const fn is_grounded(self) -> bool {
        matches!(self, Self::Grounded { .. })
    }

    #[inline]
    #[must_use]
    pub const fn ground_collider(self) -> Option<ColliderHandle> {
        match self {
            Self::Grounded { collider, .. } | Self::Sliding { collider, .. } => Some(collider),
            Self::Airborne => None,
        }
    }
}

/// Configurable behavior when a kinematic mover rides a moving/rotating platform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlatformPolicy {
    /// Whether rotating platforms also rotate the character's facing orientation.
    pub inherit_rotation: bool,
    /// Whether jumping off a moving platform inherits its linear carry velocity.
    pub inherit_velocity_on_jump: bool,
    /// Whether to detach from the platform if the carry motion is blocked by a wall.
    pub detach_on_blocked: bool,
}

impl Default for PlatformPolicy {
    fn default() -> Self {
        Self {
            inherit_rotation: true,
            inherit_velocity_on_jump: true,
            detach_on_blocked: false,
        }
    }
}

/// Dedicated 2D moving-platform attachment state.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct PlatformAttachment2d {
    pub platform: Option<ColliderHandle>,
    pub previous_pose: Pose2d,
    pub last_carry_delta: Vec2,
    pub last_rotation_delta: f32,
    pub policy: PlatformPolicy,
}

impl PlatformAttachment2d {
    /// Computes exact carry displacement `(delta_pos, delta_rot)` for a rider at `rider_pos`
    /// using `P_new = T_new(T_old^-1(P_old))`, handling both translation and rotation.
    ///
    /// Automatically detaches if the platform collider was destroyed.
    pub fn compute_carry(
        &mut self,
        world: &CollisionWorld2d,
        rider_pos: Vec2,
    ) -> (Vec2, f32) {
        let Some(handle) = self.platform else {
            self.last_carry_delta = Vec2::ZERO;
            self.last_rotation_delta = 0.0;
            return (Vec2::ZERO, 0.0);
        };
        let Some(rec) = world.get(handle) else {
            // Platform was destroyed: detach gracefully.
            self.detach();
            return (Vec2::ZERO, 0.0);
        };
        let new_pose = rec.effective_pose();
        let local_pt = self.previous_pose.inverse_transform_point(rider_pos);
        let carried_pt = new_pose.transform_point(local_pt);
        let delta_pos = carried_pt - rider_pos;
        let delta_rot = if self.policy.inherit_rotation {
            new_pose.rotation - self.previous_pose.rotation
        } else {
            0.0
        };
        self.previous_pose = new_pose;
        self.last_carry_delta = delta_pos;
        self.last_rotation_delta = delta_rot;
        (delta_pos, delta_rot)
    }

    pub fn attach(&mut self, world: &CollisionWorld2d, platform: ColliderHandle) {
        if let Some(rec) = world.get(platform) {
            self.platform = Some(platform);
            self.previous_pose = rec.effective_pose();
        } else {
            self.detach();
        }
    }

    pub fn detach(&mut self) {
        self.platform = None;
        self.last_carry_delta = Vec2::ZERO;
        self.last_rotation_delta = 0.0;
    }
}

/// Dedicated 3D moving-platform attachment state (handles arbitrary 3D translation & rotation).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct PlatformAttachment3d {
    pub platform: Option<ColliderHandle>,
    pub previous_pose: Pose3d,
    pub last_carry_delta: Vec3,
    pub last_rotation_delta: Quat,
    pub policy: PlatformPolicy,
}

impl PlatformAttachment3d {
    /// Computes exact carry displacement `(delta_pos, delta_rot)` for a rider at `rider_pos`
    /// using `P_new = T_new(T_old^-1(P_old))`, handling both translation and rotation.
    ///
    /// Automatically detaches if the platform collider was destroyed.
    pub fn compute_carry(
        &mut self,
        world: &CollisionWorld3d,
        rider_pos: Vec3,
    ) -> (Vec3, Quat) {
        let Some(handle) = self.platform else {
            self.last_carry_delta = Vec3::ZERO;
            self.last_rotation_delta = Quat::IDENTITY;
            return (Vec3::ZERO, Quat::IDENTITY);
        };
        let Some(rec) = world.get(handle) else {
            self.detach();
            return (Vec3::ZERO, Quat::IDENTITY);
        };
        let new_pose = rec.effective_pose();
        let local_pt = self.previous_pose.inverse_transform_point(rider_pos);
        let carried_pt = new_pose.transform_point(local_pt);
        let delta_pos = carried_pt - rider_pos;
        let delta_rot = if self.policy.inherit_rotation {
            (new_pose.rotation * self.previous_pose.rotation.conjugate()).normalize()
        } else {
            Quat::IDENTITY
        };
        self.previous_pose = new_pose;
        self.last_carry_delta = delta_pos;
        self.last_rotation_delta = delta_rot;
        (delta_pos, delta_rot)
    }

    pub fn attach(&mut self, world: &CollisionWorld3d, platform: ColliderHandle) {
        if let Some(rec) = world.get(platform) {
            self.platform = Some(platform);
            self.previous_pose = rec.effective_pose();
        } else {
            self.detach();
        }
    }

    pub fn detach(&mut self) {
        self.platform = None;
        self.last_carry_delta = Vec3::ZERO;
        self.last_rotation_delta = Quat::IDENTITY;
    }
}

/// Tracks per-collider one-way drop-through ignore timers (e.g., pressing Down + Jump).
#[derive(Debug, Default, Clone)]
pub struct DropThroughState {
    ignored: HashMap<ColliderHandle, f32>,
}

impl DropThroughState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Suppresses collisions with one-way collider `handle` for `duration_secs`.
    pub fn ignore(&mut self, handle: ColliderHandle, duration_secs: f32) {
        if duration_secs > 0.0 {
            self.ignored.insert(handle, duration_secs);
        }
    }

    /// Advances all ignore timers by `dt` seconds, expiring elapsed entries.
    pub fn tick(&mut self, dt: f32) {
        self.ignored.retain(|_, remaining| {
            *remaining -= dt;
            *remaining > 0.0
        });
    }

    #[inline]
    #[must_use]
    pub fn is_ignored(&self, handle: ColliderHandle) -> bool {
        self.ignored.contains_key(&handle)
    }

    pub fn clear(&mut self) {
        self.ignored.clear();
    }
}
