//! Dedicated multi-plane contact-velocity clipping utilities for 2D and 3D kinematic sliding.
//!
//! Handles 1-plane projection, 2-plane crease projection (`n1 x n2` in 3D, wedge stop in 2D),
//! 3-plane corner locking (3D), and explicit numerical guards for nearly-parallel normals.

use glam::{Vec2, Vec3};

const PARALLEL_DOT_LIMIT: f32 = 0.9995;
const CREASE_LEN_SQ_EPS: f32 = 1e-8;

/// Clips `velocity` against one or more 2D blocking plane normals.
///
/// - 0 planes: returns `velocity` unchanged.
/// - 1 plane: projects out the inward normal component `v' = v - n * (v · n)`.
/// - 2+ independent planes: if `v` still points into any plane after projection, zeros `v`
///   to prevent oscillation in sharp 2D wedges/corners.
#[must_use]
pub fn clip_velocity_2d(velocity: Vec2, planes: &[Vec2]) -> Vec2 {
    if planes.is_empty() || velocity.length_squared() <= 1e-12 {
        return velocity;
    }

    // Deduplicate nearly-parallel normals so repeated hits on the same plane don't lock motion.
    let mut unique: Vec<Vec2> = Vec::with_capacity(planes.len());
    for &n in planes {
        let len_sq = n.length_squared();
        if len_sq <= 1e-10 {
            continue;
        }
        let unit = n / len_sq.sqrt();
        if !unique.iter().any(|u| u.dot(unit) >= PARALLEL_DOT_LIMIT) {
            unique.push(unit);
        }
    }

    if unique.is_empty() {
        return velocity;
    }

    // Single plane projection.
    if unique.len() == 1 {
        let n = unique[0];
        let d = velocity.dot(n);
        return if d < 0.0 { velocity - n * d } else { velocity };
    }

    // Two or more independent planes in 2D: try projecting onto each plane and keep a result
    // that does not violate any other plane; otherwise we are wedged in a corner -> stop.
    for &n in &unique {
        let d = velocity.dot(n);
        let cand = if d < 0.0 { velocity - n * d } else { velocity };
        if unique.iter().all(|&other| cand.dot(other) >= -1e-5) {
            return cand;
        }
    }

    Vec2::ZERO
}

/// Clips `velocity` against one or more 3D blocking plane normals.
///
/// - 0 planes: returns `velocity` unchanged.
/// - 1 plane: `v' = v - n * (v · n)`.
/// - 2 independent planes: projects `v` onto the crease direction `d = n1 x n2` (with near-parallel guard).
/// - 3+ independent blocking planes: returns `Vec3::ZERO`.
#[must_use]
pub fn clip_velocity_3d(velocity: Vec3, planes: &[Vec3]) -> Vec3 {
    if planes.is_empty() || velocity.length_squared() <= 1e-12 {
        return velocity;
    }

    let mut unique: Vec<Vec3> = Vec::with_capacity(planes.len());
    for &n in planes {
        let len_sq = n.length_squared();
        if len_sq <= 1e-10 {
            continue;
        }
        let unit = n / len_sq.sqrt();
        if !unique.iter().any(|u| u.dot(unit) >= PARALLEL_DOT_LIMIT) {
            unique.push(unit);
        }
    }

    match unique.len() {
        0 => velocity,
        1 => {
            let n = unique[0];
            let d = velocity.dot(n);
            if d < 0.0 { velocity - n * d } else { velocity }
        }
        2 => {
            let n1 = unique[0];
            let n2 = unique[1];
            // First try single-plane projection if it already satisfies both planes.
            for &n in &[n1, n2] {
                let d = velocity.dot(n);
                let cand = if d < 0.0 { velocity - n * d } else { velocity };
                if cand.dot(n1) >= -1e-5 && cand.dot(n2) >= -1e-5 {
                    return cand;
                }
            }
            // Otherwise project onto the crease line d = n1 x n2.
            let crease = n1.cross(n2);
            let crease_len_sq = crease.length_squared();
            if crease_len_sq <= CREASE_LEN_SQ_EPS {
                return Vec3::ZERO;
            }
            let crease_dir = crease / crease_len_sq.sqrt();
            crease_dir * velocity.dot(crease_dir)
        }
        _ => {
            // Check if any single-plane or 2-plane crease projection satisfies all planes.
            for i in 0..unique.len() {
                let n = unique[i];
                let d = velocity.dot(n);
                let cand = if d < 0.0 { velocity - n * d } else { velocity };
                if unique.iter().all(|&other| cand.dot(other) >= -1e-5) {
                    return cand;
                }
            }
            for i in 0..unique.len() {
                for j in (i + 1)..unique.len() {
                    let crease = unique[i].cross(unique[j]);
                    let len_sq = crease.length_squared();
                    if len_sq <= CREASE_LEN_SQ_EPS {
                        continue;
                    }
                    let dir = crease / len_sq.sqrt();
                    let cand = dir * velocity.dot(dir);
                    if unique.iter().all(|&other| cand.dot(other) >= -1e-5) {
                        return cand;
                    }
                }
            }
            // 3+ mutually blocking planes -> stop completely.
            Vec3::ZERO
        }
    }
}
