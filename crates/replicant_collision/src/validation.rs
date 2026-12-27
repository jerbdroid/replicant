//! Geometry validation errors and scale-aware vector normalization helpers.
//!
//! Supports Replicant's three-layer validation model:
//! - Layer 1: Validated insertion (`ShapeStore::try_insert`, `CollisionWorld::try_insert_collider`,
//!   `CollisionWorld::try_set_shape`).
//! - Layer 2: Editor & script pre-insertion validation with exact compound child reporting.
//! - Layer 3: Defensive traversal enforcement so invalid/unsupported geometry never enters narrowphase.

use std::fmt;

use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::handle::ShapeId;

/// Minimum maximum-component magnitude accepted for a valid half-space normal.
pub const HALF_SPACE_NORMAL_EPS: f32 = 1e-12;

/// Structured validation error for collision shapes and collider insertion.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShapeValidationError {
    /// A half-space normal was zero, near-zero, or non-finite (`NaN` / `Inf`).
    InvalidHalfSpaceNormal,
    /// A `Compound` shape contained an unbounded child (such as `HalfSpace`) at `child_index`.
    UnboundedShapeInCompound { child_index: usize },
    /// A `Compound` shape referenced a missing or stale `ShapeId` at `child_index`.
    MissingCompoundChild {
        child_index: usize,
        shape_id: ShapeId,
    },
    /// A `Compound` shape child failed validation at `child_index`.
    InvalidCompoundChild {
        child_index: usize,
        reason: Box<ShapeValidationError>,
    },
    /// A shared `ShapeId` does not exist in the `ShapeStore`.
    MissingSharedShape { shape_id: ShapeId },
    /// A collider pose contained non-finite translation or rotation values.
    NonFinitePose,
}

impl fmt::Display for ShapeValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHalfSpaceNormal => {
                write!(f, "half-space normal must be finite and non-zero")
            }
            Self::UnboundedShapeInCompound { child_index } => {
                write!(
                    f,
                    "compound child at index {child_index} is an unbounded shape (HalfSpace is not allowed inside Compound)"
                )
            }
            Self::MissingCompoundChild {
                child_index,
                shape_id,
            } => {
                write!(
                    f,
                    "compound child at index {child_index} references missing or stale shape {shape_id:?}"
                )
            }
            Self::InvalidCompoundChild {
                child_index,
                reason,
            } => {
                write!(f, "compound child at index {child_index} is invalid: {reason}")
            }
            Self::MissingSharedShape { shape_id } => {
                write!(f, "shared shape {shape_id:?} does not exist in ShapeStore")
            }
            Self::NonFinitePose => {
                write!(f, "collider pose contains non-finite translation or rotation")
            }
        }
    }
}

impl std::error::Error for ShapeValidationError {}

/// Scale-aware 2D vector normalization that avoids `f32` overflow/underflow on extreme finite inputs
/// (e.g. `1e30` where `length_squared()` would overflow to `Inf`).
#[inline]
#[must_use]
pub fn normalize_vec2_scale_aware(v: Vec2) -> Option<Vec2> {
    if !v.is_finite() {
        return None;
    }
    let max_abs = v.abs().max_element();
    if !max_abs.is_finite() || max_abs <= HALF_SPACE_NORMAL_EPS {
        return None;
    }
    let scaled = v / max_abs;
    let len = scaled.length();
    if !len.is_finite() || len <= HALF_SPACE_NORMAL_EPS {
        return None;
    }
    let unit = scaled / len;
    if unit.is_finite() { Some(unit) } else { None }
}

/// Scale-aware 3D vector normalization that avoids `f32` overflow/underflow on extreme finite inputs
/// (e.g. `1e30` where `length_squared()` would overflow to `Inf`).
#[inline]
#[must_use]
pub fn normalize_vec3_scale_aware(v: Vec3) -> Option<Vec3> {
    if !v.is_finite() {
        return None;
    }
    let max_abs = v.abs().max_element();
    if !max_abs.is_finite() || max_abs <= HALF_SPACE_NORMAL_EPS {
        return None;
    }
    let scaled = v / max_abs;
    let len = scaled.length();
    if !len.is_finite() || len <= HALF_SPACE_NORMAL_EPS {
        return None;
    }
    let unit = scaled / len;
    if unit.is_finite() { Some(unit) } else { None }
}
