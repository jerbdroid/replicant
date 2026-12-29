//! Node-local pivot-aware transform composition and document-space conjugation.
//!
//! Replicant's SVG renderer bakes vertices in SVG document space (with each node's
//! authored rest world transform `W_i = rest_world[i]` already applied) and accumulates
//! `tf[i] = tf[parent] * local_delta[i]` in pre-order.
//!
//! To keep animation pivots and translations in **node-local space** while preserving
//! authored SVG transforms and avoiding double parent multiplication:
//!
//! ```text
//! M_anim_local = T(pivot + translation) * R(rotation) * S(scale) * T(-pivot)
//! local_delta  = W_i * M_anim_local * W_i^-1
//! ```

use glam::{Affine2, Mat2, Vec2};

use crate::rig::Transform2D;

/// Minimum absolute determinant required to consider an [`Affine2`] invertible.
pub const SINGULAR_DET_EPSILON: f32 = 1e-8;

/// Safely inverts a 2D affine transform, returning `None` if singular or non-finite.
#[inline]
#[must_use]
pub fn invert_affine2_checked(affine: Affine2) -> Option<Affine2> {
    let det = affine.matrix2.determinant();
    if !det.is_finite() || det.abs() <= SINGULAR_DET_EPSILON {
        return None;
    }
    let inv = affine.inverse();
    if inv.matrix2.x_axis.is_finite()
        && inv.matrix2.y_axis.is_finite()
        && inv.translation.is_finite()
    {
        Some(inv)
    } else {
        None
    }
}

/// Composes the node-local pivot-aware animation transform (column-vector convention):
/// `T(pivot + translation) * R(rotation) * S(scale) * T(-pivot)`.
#[inline]
#[must_use]
pub fn compose_local_animation_transform(pivot: Vec2, local: Transform2D) -> Affine2 {
    let (sin, cos) = local.rotation.sin_cos();
    let rs = Mat2::from_cols(
        Vec2::new(cos * local.scale.x, sin * local.scale.x),
        Vec2::new(-sin * local.scale.y, cos * local.scale.y),
    );
    let translation = pivot + local.translation - (rs * pivot);
    Affine2::from_mat2_translation(rs, translation)
}

/// Conjugates a node-local animation transform into the document-space `local_delta`
/// expected by Replicant's `SvgNodeOverride::transform`:
/// `W_i * M_anim_local * W_i^-1`.
///
/// Falls back safely to [`Affine2::IDENTITY`] when `rest_world_inv` is `None` (singular
/// authored SVG transform).
#[inline]
#[must_use]
pub fn conjugate_to_document_delta(
    rest_world: Affine2,
    rest_world_inv: Option<Affine2>,
    local_anim: Affine2,
) -> Affine2 {
    let Some(inv) = rest_world_inv else {
        return Affine2::IDENTITY;
    };
    rest_world * local_anim * inv
}
