//! Structured, deterministic multi-contact depenetration for 2D and 3D kinematic movers.
//!
//! Never silently teleports out of complex geometry: reports exact `remaining_penetration`,
//! iteration count, and `recovered: bool`.

use glam::{Vec2, Vec3};
use replicant_collision::{
    ColliderHandle, CollisionWorld2d, CollisionWorld3d, FeatureId, PenetrationStatus, Pose2d,
    Pose3d, QueryFilter, Shape2d, Shape3d, penetration_2d, penetration_3d,
};
use serde::{Deserialize, Serialize};

const SEPARATION_SLOP: f32 = 2e-4;
const INNER_SOLVER_ITERS: u8 = 24;

/// Configuration for iterative depenetration passes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DepenetrationConfig {
    pub max_iterations: u8,
    pub tolerance: f32,
    pub max_push_per_iter: f32,
}

impl Default for DepenetrationConfig {
    fn default() -> Self {
        Self {
            max_iterations: 4,
            tolerance: 1e-3,
            max_push_per_iter: 2.0,
        }
    }
}

/// Explicit outcome of a 2D depenetration pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepenetrationResult2d {
    pub corrected_position: Vec2,
    pub remaining_penetration: f32,
    pub iterations: u8,
    pub recovered: bool,
}

/// Explicit outcome of a 3D depenetration pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepenetrationResult3d {
    pub corrected_position: Vec3,
    pub remaining_penetration: f32,
    pub iterations: u8,
    pub recovered: bool,
}

/// Resolves initial overlaps for `shape` at `pose` against solid colliders in `world`.
#[must_use]
pub fn depenetrate_2d(
    world: &CollisionWorld2d,
    shape: &Shape2d,
    pose: Pose2d,
    filter: QueryFilter,
    config: DepenetrationConfig,
) -> DepenetrationResult2d {
    let mut pos = pose.translation;
    let mut overlap_buf: Vec<ColliderHandle> = Vec::new();
    let mut contacts: Vec<(f32, ColliderHandle, FeatureId, Vec2)> = Vec::new();
    let mut iterations = 0u8;

    for iter in 0..config.max_iterations {
        overlap_buf.clear();
        contacts.clear();
        let cur_pose = Pose2d::new(pos, pose.rotation);
        world.overlap_shape(shape, cur_pose, filter, &mut overlap_buf);

        for &handle in &overlap_buf {
            let Some(rec) = world.get(handle) else {
                continue;
            };
            // Skip one-way colliders during unconditional depenetration.
            if rec.one_way.is_some() {
                continue;
            }
            let Some(other_shape) = world.shapes().get(rec.shape_id) else {
                continue;
            };
            if let PenetrationStatus::Penetrating(m) =
                penetration_2d(shape, cur_pose, other_shape, rec.effective_pose())
            {
                for c in m.as_slice() {
                    if c.penetration_depth > 0.0 {
                        contacts.push((c.penetration_depth, handle, c.feature_b, c.normal));
                    }
                }
            }
        }

        if contacts.is_empty() {
            return DepenetrationResult2d {
                corrected_position: pos,
                remaining_penetration: 0.0,
                iterations,
                recovered: true,
            };
        }

        // Deterministic sort: deepest first, tie-broken by ColliderHandle then FeatureId.
        contacts.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        // Accumulate non-redundant push along deepest contacts (iterative projection
        // handles obtuse/narrow multi-contact wedges like two-corner saddles).
        let mut total_push = Vec2::ZERO;
        for _ in 0..INNER_SOLVER_ITERS {
            let mut pushed = false;
            for &(depth, _, _, normal) in &contacts {
                let projected = total_push.dot(normal);
                let needed = (depth + SEPARATION_SLOP - projected).max(0.0);
                if needed > 1e-7 {
                    total_push += normal * needed;
                    pushed = true;
                }
            }
            if !pushed {
                break;
            }
        }

        let push_len = total_push.length();
        if push_len > config.max_push_per_iter {
            total_push = total_push * (config.max_push_per_iter / push_len);
        }
        pos += total_push;
        iterations = iter + 1;
    }

    // Final residual penetration measurement.
    let remaining = measure_max_penetration_2d(world, shape, Pose2d::new(pos, pose.rotation), filter);
    DepenetrationResult2d {
        corrected_position: pos,
        remaining_penetration: remaining,
        iterations,
        recovered: remaining <= config.tolerance,
    }
}

fn measure_max_penetration_2d(
    world: &CollisionWorld2d,
    shape: &Shape2d,
    pose: Pose2d,
    filter: QueryFilter,
) -> f32 {
    let mut buf = Vec::new();
    world.overlap_shape(shape, pose, filter, &mut buf);
    let mut max_d = 0.0f32;
    for handle in buf {
        let Some(rec) = world.get(handle) else {
            continue;
        };
        if rec.one_way.is_some() {
            continue;
        }
        let Some(other_shape) = world.shapes().get(rec.shape_id) else {
            continue;
        };
        if let PenetrationStatus::Penetrating(m) =
            penetration_2d(shape, pose, other_shape, rec.effective_pose())
        {
            if let Some(c) = m.deepest() {
                max_d = max_d.max(c.penetration_depth);
            }
        }
    }
    max_d
}

/// Resolves initial overlaps for 3D `shape` at `pose` against solid colliders in `world`.
#[must_use]
pub fn depenetrate_3d(
    world: &CollisionWorld3d,
    shape: &Shape3d,
    pose: Pose3d,
    filter: QueryFilter,
    config: DepenetrationConfig,
) -> DepenetrationResult3d {
    let mut pos = pose.translation;
    let mut overlap_buf: Vec<ColliderHandle> = Vec::new();
    let mut contacts: Vec<(f32, ColliderHandle, FeatureId, Vec3)> = Vec::new();
    let mut iterations = 0u8;

    for iter in 0..config.max_iterations {
        overlap_buf.clear();
        contacts.clear();
        let cur_pose = Pose3d::new(pos, pose.rotation);
        world.overlap_shape(shape, cur_pose, filter, &mut overlap_buf);

        for &handle in &overlap_buf {
            let Some(rec) = world.get(handle) else {
                continue;
            };
            if rec.one_way.is_some() {
                continue;
            }
            let Some(other_shape) = world.shapes().get(rec.shape_id) else {
                continue;
            };
            if let PenetrationStatus::Penetrating(m) =
                penetration_3d(shape, cur_pose, other_shape, rec.effective_pose())
            {
                for c in m.as_slice() {
                    if c.penetration_depth > 0.0 {
                        contacts.push((c.penetration_depth, handle, c.feature_b, c.normal));
                    }
                }
            }
        }

        if contacts.is_empty() {
            return DepenetrationResult3d {
                corrected_position: pos,
                remaining_penetration: 0.0,
                iterations,
                recovered: true,
            };
        }

        contacts.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let mut total_push = Vec3::ZERO;
        for _ in 0..INNER_SOLVER_ITERS {
            let mut pushed = false;
            for &(depth, _, _, normal) in &contacts {
                let projected = total_push.dot(normal);
                let needed = (depth + SEPARATION_SLOP - projected).max(0.0);
                if needed > 1e-7 {
                    total_push += normal * needed;
                    pushed = true;
                }
            }
            if !pushed {
                break;
            }
        }

        let push_len = total_push.length();
        if push_len > config.max_push_per_iter {
            total_push = total_push * (config.max_push_per_iter / push_len);
        }
        pos += total_push;
        iterations = iter + 1;
    }

    let remaining = measure_max_penetration_3d(world, shape, Pose3d::new(pos, pose.rotation), filter);
    DepenetrationResult3d {
        corrected_position: pos,
        remaining_penetration: remaining,
        iterations,
        recovered: remaining <= config.tolerance,
    }
}

fn measure_max_penetration_3d(
    world: &CollisionWorld3d,
    shape: &Shape3d,
    pose: Pose3d,
    filter: QueryFilter,
) -> f32 {
    let mut buf = Vec::new();
    world.overlap_shape(shape, pose, filter, &mut buf);
    let mut max_d = 0.0f32;
    for handle in buf {
        let Some(rec) = world.get(handle) else {
            continue;
        };
        if rec.one_way.is_some() {
            continue;
        }
        let Some(other_shape) = world.shapes().get(rec.shape_id) else {
            continue;
        };
        if let PenetrationStatus::Penetrating(m) =
            penetration_3d(shape, pose, other_shape, rec.effective_pose())
        {
            if let Some(c) = m.deepest() {
                max_d = max_d.max(c.penetration_depth);
            }
        }
    }
    max_d
}
