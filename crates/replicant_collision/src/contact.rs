//! Unified contact structures, fixed-capacity contact manifolds, sweep/ray/distance results,
//! and explicit EPA failure statuses.

use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::handle::{ColliderHandle, FeatureId};

/// Maximum contacts stored in a single `ContactManifold`.
pub const MAX_MANIFOLD_CONTACTS: usize = 4;

/// Unified 2D contact point produced by narrowphase intersection/penetration tests.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Contact2d {
    /// World-space contact position.
    pub point: Vec2,
    /// Unit normal pointing from B toward A (the direction to push A to separate from B).
    pub normal: Vec2,
    /// Positive penetration depth along `normal`.
    pub penetration_depth: f32,
    /// Geometric feature on shape A.
    pub feature_a: FeatureId,
    /// Geometric feature on shape B.
    pub feature_b: FeatureId,
}

impl Default for Contact2d {
    fn default() -> Self {
        Self {
            point: Vec2::ZERO,
            normal: Vec2::Y,
            penetration_depth: 0.0,
            feature_a: FeatureId::Unknown,
            feature_b: FeatureId::Unknown,
        }
    }
}

/// Unified 3D contact point produced by narrowphase intersection/penetration tests.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Contact3d {
    /// World-space contact position.
    pub point: Vec3,
    /// Unit normal pointing from B toward A (the direction to push A to separate from B).
    pub normal: Vec3,
    /// Positive penetration depth along `normal`.
    pub penetration_depth: f32,
    /// Geometric feature on shape A.
    pub feature_a: FeatureId,
    /// Geometric feature on shape B.
    pub feature_b: FeatureId,
}

impl Default for Contact3d {
    fn default() -> Self {
        Self {
            point: Vec3::ZERO,
            normal: Vec3::Y,
            penetration_depth: 0.0,
            feature_a: FeatureId::Unknown,
            feature_b: FeatureId::Unknown,
        }
    }
}

/// Fixed-capacity stack-allocated 2D contact manifold (up to 4 contacts, zero heap allocation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactManifold2d {
    contacts: [Contact2d; MAX_MANIFOLD_CONTACTS],
    len: u8,
}

impl Default for ContactManifold2d {
    fn default() -> Self {
        Self::new()
    }
}

impl ContactManifold2d {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            contacts: [Contact2d {
                point: Vec2::ZERO,
                normal: Vec2::Y,
                penetration_depth: 0.0,
                feature_a: FeatureId::Unknown,
                feature_b: FeatureId::Unknown,
            }; MAX_MANIFOLD_CONTACTS],
            len: 0,
        }
    }

    #[inline]
    #[must_use]
    pub fn from_single(contact: Contact2d) -> Self {
        let mut m = Self::new();
        m.push(contact);
        m
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[Contact2d] {
        &self.contacts[..self.len as usize]
    }

    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [Contact2d] {
        &mut self.contacts[..self.len as usize]
    }

    /// Pushes a contact. If full, replaces the shallowest contact when the new one is deeper.
    #[inline]
    pub fn push(&mut self, contact: Contact2d) {
        if (self.len as usize) < MAX_MANIFOLD_CONTACTS {
            self.contacts[self.len as usize] = contact;
            self.len += 1;
        } else {
            let mut min_idx = 0;
            let mut min_depth = self.contacts[0].penetration_depth;
            for i in 1..MAX_MANIFOLD_CONTACTS {
                if self.contacts[i].penetration_depth < min_depth {
                    min_depth = self.contacts[i].penetration_depth;
                    min_idx = i;
                }
            }
            if contact.penetration_depth > min_depth {
                self.contacts[min_idx] = contact;
            }
        }
    }

    /// Returns the deepest contact (with deterministic tie-breaking by feature IDs).
    #[must_use]
    pub fn deepest(&self) -> Option<&Contact2d> {
        self.as_slice().iter().max_by(|a, b| {
            a.penetration_depth
                .total_cmp(&b.penetration_depth)
                .then_with(|| b.feature_a.cmp(&a.feature_a))
                .then_with(|| b.feature_b.cmp(&a.feature_b))
        })
    }

    /// Sorts contacts deterministically by descending penetration depth, then feature IDs.
    pub fn sort_deterministic(&mut self) {
        self.as_mut_slice().sort_by(|a, b| {
            b.penetration_depth
                .total_cmp(&a.penetration_depth)
                .then_with(|| a.feature_a.cmp(&b.feature_a))
                .then_with(|| a.feature_b.cmp(&b.feature_b))
        });
    }
}

/// Fixed-capacity stack-allocated 3D contact manifold (up to 4 contacts, zero heap allocation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactManifold3d {
    contacts: [Contact3d; MAX_MANIFOLD_CONTACTS],
    len: u8,
}

impl Default for ContactManifold3d {
    fn default() -> Self {
        Self::new()
    }
}

impl ContactManifold3d {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            contacts: [Contact3d {
                point: Vec3::ZERO,
                normal: Vec3::Y,
                penetration_depth: 0.0,
                feature_a: FeatureId::Unknown,
                feature_b: FeatureId::Unknown,
            }; MAX_MANIFOLD_CONTACTS],
            len: 0,
        }
    }

    #[inline]
    #[must_use]
    pub fn from_single(contact: Contact3d) -> Self {
        let mut m = Self::new();
        m.push(contact);
        m
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[Contact3d] {
        &self.contacts[..self.len as usize]
    }

    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [Contact3d] {
        &mut self.contacts[..self.len as usize]
    }

    /// Pushes a contact. If full, replaces the shallowest contact when the new one is deeper.
    #[inline]
    pub fn push(&mut self, contact: Contact3d) {
        if (self.len as usize) < MAX_MANIFOLD_CONTACTS {
            self.contacts[self.len as usize] = contact;
            self.len += 1;
        } else {
            let mut min_idx = 0;
            let mut min_depth = self.contacts[0].penetration_depth;
            for i in 1..MAX_MANIFOLD_CONTACTS {
                if self.contacts[i].penetration_depth < min_depth {
                    min_depth = self.contacts[i].penetration_depth;
                    min_idx = i;
                }
            }
            if contact.penetration_depth > min_depth {
                self.contacts[min_idx] = contact;
            }
        }
    }

    /// Returns the deepest contact (with deterministic tie-breaking by feature IDs).
    #[must_use]
    pub fn deepest(&self) -> Option<&Contact3d> {
        self.as_slice().iter().max_by(|a, b| {
            a.penetration_depth
                .total_cmp(&b.penetration_depth)
                .then_with(|| b.feature_a.cmp(&a.feature_a))
                .then_with(|| b.feature_b.cmp(&a.feature_b))
        })
    }

    /// Sorts contacts deterministically by descending penetration depth, then feature IDs.
    pub fn sort_deterministic(&mut self) {
        self.as_mut_slice().sort_by(|a, b| {
            b.penetration_depth
                .total_cmp(&a.penetration_depth)
                .then_with(|| a.feature_a.cmp(&b.feature_a))
                .then_with(|| a.feature_b.cmp(&b.feature_b))
        });
    }
}

/// Explicit failure reasons for narrowphase penetration extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EpaFailureReason {
    DegenerateSimplex,
    CoplanarOrCollinear,
    DuplicateSupportPoint,
    PolytopeCapacityExceeded,
    IterationLimitReached,
    NonFiniteNumericalError,
    /// Geometry failed validation (e.g. invalid half-space normal or unbounded shape inside compound).
    InvalidGeometry,
    /// Unsupported shape pair reached narrowphase.
    UnsupportedShapePair,
}

/// Outcome of a narrowphase penetration query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PenetrationStatus<M> {
    /// Shapes are separated.
    Separated,
    /// Shapes overlap with valid contact manifold.
    Penetrating(M),
    /// Shapes overlap, but reliable penetration depth/normal could not be extracted.
    Failed(EpaFailureReason),
}

/// Explicit status for swept time-of-impact (`shape_cast`) queries.
///
/// Sweeps use normalized time `t in [0, 1]` where `P(t) = P0 + t * delta`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SweepStatus {
    /// Clean forward collision at `toi in [0.0, 1.0]`.
    Hit,
    /// Shapes were already overlapping at `t = 0.0` (never conflated with `Hit`).
    InitialOverlap,
    /// No collision along `[0.0, 1.0]`.
    Miss,
    /// Conservative advancement hit its iteration cap without converging.
    IterationLimitReached,
    /// Numerical failure (e.g., non-finite input or degenerate geometry).
    Failed,
}

/// Result of a 2D swept shape cast.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SweepHit2d {
    pub status: SweepStatus,
    pub collider: ColliderHandle,
    /// Normalized time of impact in `[0.0, 1.0]`.
    pub toi: f32,
    pub point: Vec2,
    pub normal: Vec2,
    pub feature: FeatureId,
    pub surface_tag: u16,
}

/// Result of a 3D swept shape cast.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SweepHit3d {
    pub status: SweepStatus,
    pub collider: ColliderHandle,
    /// Normalized time of impact in `[0.0, 1.0]`.
    pub toi: f32,
    pub point: Vec3,
    pub normal: Vec3,
    pub feature: FeatureId,
    pub surface_tag: u16,
}

/// Result of a 2D raycast hit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RayHit2d {
    pub collider: ColliderHandle,
    /// World-space distance along the normalized ray direction (`>= 0.0`).
    pub distance: f32,
    pub point: Vec2,
    pub normal: Vec2,
    pub feature: FeatureId,
    pub surface_tag: u16,
}

/// Result of a 3D raycast hit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RayHit3d {
    pub collider: ColliderHandle,
    /// World-space distance along the normalized ray direction (`>= 0.0`).
    pub distance: f32,
    pub point: Vec3,
    pub normal: Vec3,
    pub feature: FeatureId,
    pub surface_tag: u16,
}

/// Result of a 2D closest-point query on a shape or collider.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClosestPoint2d {
    pub point: Vec2,
    /// Signed or unsigned distance (`0.0` when `is_inside` is true for surface-clamped queries).
    pub distance: f32,
    pub is_inside: bool,
    pub feature: FeatureId,
}

/// Result of a 3D closest-point query on a shape or collider.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClosestPoint3d {
    pub point: Vec3,
    pub distance: f32,
    pub is_inside: bool,
    pub feature: FeatureId,
}

/// Result of a 2D world closest-point query.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClosestPointHit2d {
    pub collider: ColliderHandle,
    pub point: Vec2,
    pub distance: f32,
    pub is_inside: bool,
    pub feature: FeatureId,
    pub surface_tag: u16,
}

/// Result of a 3D world closest-point query.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClosestPointHit3d {
    pub collider: ColliderHandle,
    pub point: Vec3,
    pub distance: f32,
    pub is_inside: bool,
    pub feature: FeatureId,
    pub surface_tag: u16,
}

/// Result of a 2D shape-to-shape distance query.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DistanceResult2d {
    pub distance: f32,
    pub point_a: Vec2,
    pub point_b: Vec2,
    pub normal: Vec2,
}

/// Result of a 3D shape-to-shape distance query.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DistanceResult3d {
    pub distance: f32,
    pub point_a: Vec3,
    pub point_b: Vec3,
    pub normal: Vec3,
}
