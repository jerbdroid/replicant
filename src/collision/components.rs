//! ECS components and deterministic collision events for Replicant's collision layer.

use cerberus::ecs::Entity;
use replicant_collision::{
    ColliderHandle, ColliderMobility, ColliderRole, CollisionFilter, OneWayPolicy2d,
    OneWayPolicy3d, Pose2d, Pose3d, Shape2d, Shape3d, ShapeSource2d, ShapeSource3d,
    TriggerExitReason,
};
use serde::{Deserialize, Serialize};

use crate::scene::Transform;

/// 2D collider ECS component (serializable via `SceneTypeRegistry`).
///
/// Separates immutable geometry (`ShapeSource2d`), local placement (`Pose2d`), mobility
/// (`Static` / `Kinematic`), physical role (`Solid` / `Sensor`), filtering (`CollisionFilter`),
/// and optional directional contact policy (`OneWayPolicy2d`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Collider2d {
    pub shape: ShapeSource2d,
    pub local_pose: Pose2d,
    pub mobility: ColliderMobility,
    pub role: ColliderRole,
    pub filter: CollisionFilter,
    pub one_way: Option<OneWayPolicy2d>,
    pub surface_tag: u16,
    pub enabled: bool,
}

impl Collider2d {
    #[must_use]
    pub fn new(shape: Shape2d) -> Self {
        Self {
            shape: ShapeSource2d::Inline(shape),
            local_pose: Pose2d::IDENTITY,
            mobility: ColliderMobility::Static,
            role: ColliderRole::Solid,
            filter: CollisionFilter::ALL,
            one_way: None,
            surface_tag: 0,
            enabled: true,
        }
    }

    #[must_use]
    pub fn kinematic(shape: Shape2d) -> Self {
        Self {
            mobility: ColliderMobility::Kinematic,
            ..Self::new(shape)
        }
    }

    #[must_use]
    pub fn sensor(shape: Shape2d) -> Self {
        Self {
            role: ColliderRole::Sensor,
            ..Self::new(shape)
        }
    }

    #[must_use]
    pub fn with_mobility(mut self, mobility: ColliderMobility) -> Self {
        self.mobility = mobility;
        self
    }

    #[must_use]
    pub fn with_role(mut self, role: ColliderRole) -> Self {
        self.role = role;
        self
    }

    #[must_use]
    pub fn with_filter(mut self, filter: CollisionFilter) -> Self {
        self.filter = filter;
        self
    }

    #[must_use]
    pub fn with_one_way(mut self, policy: OneWayPolicy2d) -> Self {
        self.one_way = Some(policy);
        self
    }

    #[must_use]
    pub fn with_local_pose(mut self, pose: Pose2d) -> Self {
        self.local_pose = pose;
        self
    }

    #[must_use]
    pub fn with_surface_tag(mut self, tag: u16) -> Self {
        self.surface_tag = tag;
        self
    }
}

/// 3D collider ECS component (serializable via `SceneTypeRegistry`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Collider3d {
    pub shape: ShapeSource3d,
    pub local_pose: Pose3d,
    pub mobility: ColliderMobility,
    pub role: ColliderRole,
    pub filter: CollisionFilter,
    pub one_way: Option<OneWayPolicy3d>,
    pub surface_tag: u16,
    pub enabled: bool,
}

impl Collider3d {
    #[must_use]
    pub fn new(shape: Shape3d) -> Self {
        Self {
            shape: ShapeSource3d::Inline(shape),
            local_pose: Pose3d::IDENTITY,
            mobility: ColliderMobility::Static,
            role: ColliderRole::Solid,
            filter: CollisionFilter::ALL,
            one_way: None,
            surface_tag: 0,
            enabled: true,
        }
    }

    #[must_use]
    pub fn kinematic(shape: Shape3d) -> Self {
        Self {
            mobility: ColliderMobility::Kinematic,
            ..Self::new(shape)
        }
    }

    #[must_use]
    pub fn sensor(shape: Shape3d) -> Self {
        Self {
            role: ColliderRole::Sensor,
            ..Self::new(shape)
        }
    }

    #[must_use]
    pub fn with_mobility(mut self, mobility: ColliderMobility) -> Self {
        self.mobility = mobility;
        self
    }

    #[must_use]
    pub fn with_role(mut self, role: ColliderRole) -> Self {
        self.role = role;
        self
    }

    #[must_use]
    pub fn with_filter(mut self, filter: CollisionFilter) -> Self {
        self.filter = filter;
        self
    }

    #[must_use]
    pub fn with_one_way(mut self, policy: OneWayPolicy3d) -> Self {
        self.one_way = Some(policy);
        self
    }

    #[must_use]
    pub fn with_local_pose(mut self, pose: Pose3d) -> Self {
        self.local_pose = pose;
        self
    }

    #[must_use]
    pub fn with_surface_tag(mut self, tag: u16) -> Self {
        self.surface_tag = tag;
        self
    }
}

/// Snapshot of an entity's `Transform` at the start of the current `FixedUpdate` tick.
///
/// Used both for moving-platform attachment deltas and smooth fixed-timestep render interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PreviousTransform(pub Transform);

/// Deterministic 2D sensor transition event published at the end of every `FixedUpdate` tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollisionEvent2d {
    TriggerEnter {
        sensor: Entity,
        sensor_collider: ColliderHandle,
        other: Entity,
        other_collider: ColliderHandle,
    },
    TriggerStay {
        sensor: Entity,
        sensor_collider: ColliderHandle,
        other: Entity,
        other_collider: ColliderHandle,
    },
    TriggerExit {
        sensor: Entity,
        sensor_collider: ColliderHandle,
        other: Entity,
        other_collider: ColliderHandle,
        reason: TriggerExitReason,
    },
}

/// Deterministic 3D sensor transition event published at the end of every `FixedUpdate` tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollisionEvent3d {
    TriggerEnter {
        sensor: Entity,
        sensor_collider: ColliderHandle,
        other: Entity,
        other_collider: ColliderHandle,
    },
    TriggerStay {
        sensor: Entity,
        sensor_collider: ColliderHandle,
        other: Entity,
        other_collider: ColliderHandle,
    },
    TriggerExit {
        sensor: Entity,
        sensor_collider: ColliderHandle,
        other: Entity,
        other_collider: ColliderHandle,
        reason: TriggerExitReason,
    },
}
