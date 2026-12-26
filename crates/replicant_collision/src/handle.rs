//! Generational handles, shape identifiers, geometric feature IDs, and isolation IDs.

use serde::{Deserialize, Serialize};

/// Generational handle identifying a collider registered in a `CollisionWorld`.
///
/// Using a generational handle instead of an ECS `Entity` directly prevents stale
/// broadphase references on despawn/index reuse and enables multiple colliders per entity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ColliderHandle {
    pub index: u32,
    pub generation: u32,
}

impl ColliderHandle {
    /// Sentinel invalid handle.
    pub const INVALID: Self = Self {
        index: u32::MAX,
        generation: 0,
    };

    #[inline]
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.index != u32::MAX
    }
}

/// Generational identifier for an immutable, shareable shape stored in a `ShapeStore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ShapeId {
    pub index: u32,
    pub generation: u32,
}

impl ShapeId {
    /// Sentinel invalid shape identifier.
    pub const INVALID: Self = Self {
        index: u32::MAX,
        generation: 0,
    };

    #[inline]
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.index != u32::MAX
    }
}

/// Identifies the geometric sub-feature involved in a contact or hit.
///
/// Used for contact stability, internal-edge filtering, deterministic tie-breaking,
/// and debugging.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub enum FeatureId {
    Vertex(u32),
    Edge(u32),
    Face(u32),
    #[default]
    Unknown,
}

/// Lightweight isolation-domain identifier matching Replicant's scene `IsolationLayer`.
///
/// Colliders and queries in different isolation domains never interact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub struct IsolationId(pub u8);

impl IsolationId {
    pub const DEFAULT: Self = Self(0);

    #[inline]
    #[must_use]
    pub const fn new(id: u8) -> Self {
        Self(id)
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> u8 {
        self.0
    }
}
