//! Mobility, role, collision layer bitmasks, and structured `Send + Sync` query filters.

use serde::{Deserialize, Serialize};

use crate::handle::{ColliderHandle, IsolationId};

/// Broadphase mobility classification of a collider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ColliderMobility {
    /// Immovable world geometry stored in the static BVH.
    #[default]
    Static,
    /// Movable collider stored in the dynamic fat-AABB tree.
    Kinematic,
}

/// Physical interaction role of a collider.
///
/// One-way behavior is modeled orthogonally via `OneWayPolicy2d` / `OneWayPolicy3d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ColliderRole {
    /// Blocks sweeps, contributes to depenetration and kinematic sliding.
    #[default]
    Solid,
    /// Generates `TriggerEnter` / `TriggerStay` / `TriggerExit` events without blocking motion.
    Sensor,
}

/// Bitmask and group-based collision filtering rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CollisionFilter {
    /// Bitmask of layers this collider belongs to.
    pub membership: u32,
    /// Bitmask of layers this collider can interact with.
    pub mask: u32,
    /// Group override:
    /// - `group < 0`: two colliders with the same negative group **never** collide (e.g. owner & own projectile).
    /// - `group == 0`: standard symmetric bitmask test.
    /// - `group > 0`: two colliders with the same positive group **always** pass filtering.
    pub group: i16,
}

impl Default for CollisionFilter {
    fn default() -> Self {
        Self::ALL
    }
}

impl CollisionFilter {
    /// Collides with all layers, no group override.
    pub const ALL: Self = Self {
        membership: u32::MAX,
        mask: u32::MAX,
        group: 0,
    };

    /// Collides with nothing.
    pub const NONE: Self = Self {
        membership: 0,
        mask: 0,
        group: 0,
    };

    #[inline]
    #[must_use]
    pub const fn new(membership: u32, mask: u32) -> Self {
        Self {
            membership,
            mask,
            group: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_group(mut self, group: i16) -> Self {
        self.group = group;
        self
    }

    /// Symmetric pair compatibility test between two colliders.
    #[inline]
    #[must_use]
    pub const fn interacts_with(self, other: Self) -> bool {
        if self.group != 0 && self.group == other.group {
            return self.group > 0;
        }
        (self.membership & other.mask) != 0 && (other.membership & self.mask) != 0
    }
}

/// Structured, `Send + Sync`, WASM-serializable filter for spatial queries.
///
/// Core queries use structured filtering rather than arbitrary closures so they remain
/// trivially thread-safe, optimizable, and portable across the WASM script ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct QueryFilter {
    /// Only colliders whose `membership & layer_mask != 0` pass (subject to group override).
    pub layer_mask: u32,
    /// Optional group override matching `CollisionFilter::group` semantics.
    pub group: i16,
    /// Isolation domain that the collider must belong to.
    pub isolation: IsolationId,
    /// Include `ColliderMobility::Static` colliders.
    pub include_static: bool,
    /// Include `ColliderMobility::Kinematic` colliders.
    pub include_kinematic: bool,
    /// Include `ColliderRole::Sensor` colliders.
    pub include_sensors: bool,
    /// Include `ColliderRole::Solid` colliders.
    pub include_solids: bool,
    /// Optional single collider handle to exclude (e.g., self).
    pub exclude_collider: Option<ColliderHandle>,
    /// Optional opaque owner/entity tag to exclude all colliders belonging to the same owner.
    pub exclude_owner: Option<u64>,
}

impl Default for QueryFilter {
    fn default() -> Self {
        Self::SOLID_ALL
    }
}

impl QueryFilter {
    /// Matches all solid colliders (static and kinematic) in the default isolation domain.
    pub const SOLID_ALL: Self = Self {
        layer_mask: u32::MAX,
        group: 0,
        isolation: IsolationId::DEFAULT,
        include_static: true,
        include_kinematic: true,
        include_sensors: false,
        include_solids: true,
        exclude_collider: None,
        exclude_owner: None,
    };

    /// Matches both solids and sensors in the default isolation domain.
    pub const ALL: Self = Self {
        include_sensors: true,
        ..Self::SOLID_ALL
    };

    /// Matches only static solid colliders.
    pub const STATIC_SOLIDS: Self = Self {
        include_kinematic: false,
        ..Self::SOLID_ALL
    };

    /// Matches only sensors.
    pub const SENSORS_ONLY: Self = Self {
        include_solids: false,
        include_sensors: true,
        ..Self::SOLID_ALL
    };

    #[inline]
    #[must_use]
    pub const fn with_layer_mask(mut self, layer_mask: u32) -> Self {
        self.layer_mask = layer_mask;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_group(mut self, group: i16) -> Self {
        self.group = group;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_isolation(mut self, isolation: IsolationId) -> Self {
        self.isolation = isolation;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_sensors(mut self, include_sensors: bool) -> Self {
        self.include_sensors = include_sensors;
        self
    }

    #[inline]
    #[must_use]
    pub const fn excluding_collider(mut self, handle: ColliderHandle) -> Self {
        self.exclude_collider = Some(handle);
        self
    }

    #[inline]
    #[must_use]
    pub const fn excluding_owner(mut self, owner_id: u64) -> Self {
        self.exclude_owner = Some(owner_id);
        self
    }

    /// Evaluates whether a candidate collider passes this filter.
    #[inline]
    #[must_use]
    pub const fn matches(
        self,
        handle: ColliderHandle,
        owner_id: u64,
        isolation: IsolationId,
        mobility: ColliderMobility,
        role: ColliderRole,
        filter: CollisionFilter,
    ) -> bool {
        if isolation.0 != self.isolation.0 {
            return false;
        }
        if let Some(excluded) = self.exclude_collider {
            if excluded.index == handle.index && excluded.generation == handle.generation {
                return false;
            }
        }
        if let Some(excluded_owner) = self.exclude_owner {
            if excluded_owner == owner_id {
                return false;
            }
        }
        match mobility {
            ColliderMobility::Static if !self.include_static => return false,
            ColliderMobility::Kinematic if !self.include_kinematic => return false,
            _ => {}
        }
        match role {
            ColliderRole::Solid if !self.include_solids => return false,
            ColliderRole::Sensor if !self.include_sensors => return false,
            _ => {}
        }
        if self.group != 0 && self.group == filter.group {
            return self.group > 0;
        }
        (filter.membership & self.layer_mask) != 0
    }
}
