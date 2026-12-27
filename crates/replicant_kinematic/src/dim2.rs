//! 2D kinematic movement controllers (`move_and_collide_2d` & `move_and_slide_2d`).

use std::f32::consts::FRAC_PI_4;

use glam::Vec2;
use replicant_collision::{
    CollisionWorld2d, OneWayContext2d, Pose2d, QueryFilter, Shape2d, SweepHit2d, SweepStatus,
};
use serde::{Deserialize, Serialize};

use crate::clip::clip_velocity_2d;
use crate::depenetrate::{DepenetrationConfig, DepenetrationResult2d, depenetrate_2d};
use crate::state::{DropThroughState, GroundState2d, PlatformAttachment2d};

/// Configuration for 2D kinematic character/mover controllers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KinematicConfig2d {
    /// Separation distance maintained from surfaces (never shrinks the collision shape).
    pub contact_tolerance: f32,
    /// Maximum standable floor slope angle in radians (default: 45 degrees).
    pub max_slope_angle_rad: f32,
    /// Maximum stair/ledge height for automatic step-up (`0.0` disables step-up).
    pub step_height: f32,
    /// Maximum downward snap distance to remain glued to downward slopes (`0.0` disables snap).
    pub floor_snap_distance: f32,
    /// Maximum collide-and-slide iterations per tick.
    pub max_slides: u8,
    /// Unit up direction (default: `+Y`).
    pub up_direction: Vec2,
    /// Depenetration solver settings.
    pub depenetration: DepenetrationConfig,
}

impl Default for KinematicConfig2d {
    fn default() -> Self {
        Self {
            contact_tolerance: 0.01,
            max_slope_angle_rad: FRAC_PI_4,
            step_height: 0.0,
            floor_snap_distance: 0.15,
            max_slides: 4,
            up_direction: Vec2::Y,
            depenetration: DepenetrationConfig::default(),
        }
    }
}

/// Result of a single 2D `move_and_collide_2d` sweep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoveResult2d {
    pub position: Vec2,
    pub hit: Option<SweepHit2d>,
}

/// Result of a 2D `move_and_slide_2d` tick.
#[derive(Debug, Clone, PartialEq)]
pub struct SlideResult2d {
    pub position: Vec2,
    pub rotation: f32,
    pub velocity: Vec2,
    pub ground_state: GroundState2d,
    pub wall_hit: bool,
    pub wall_normal: Option<Vec2>,
    pub ceiling_hit: bool,
    pub stepped_up: bool,
    pub snapped_to_floor: bool,
    pub depenetration: DepenetrationResult2d,
    pub hits: Vec<SweepHit2d>,
}

/// Performs a single swept move along `delta`, stopping at `contact_tolerance` before impact.
#[must_use]
pub fn move_and_collide_2d(
    world: &CollisionWorld2d,
    shape: &Shape2d,
    pose: Pose2d,
    delta: Vec2,
    filter: QueryFilter,
    contact_tolerance: f32,
    up_direction: Vec2,
    drop_through: Option<&DropThroughState>,
) -> MoveResult2d {
    if delta.length_squared() <= 1e-12 {
        return MoveResult2d {
            position: pose.translation,
            hit: None,
        };
    }

    let support = shape
        .support_world(pose, -up_direction)
        .unwrap_or(pose.translation);
    let ow_ctx = OneWayContext2d {
        start_support_point: support,
        motion_delta: delta,
        was_penetrating: false,
        drop_through: false,
    };

    let mut all_hits = Vec::new();
    world.shape_cast_all(shape, pose, delta, filter, Some(&ow_ctx), &mut all_hits);

    let delta_len = delta.length();
    // Filter out any one-way colliders actively suppressed by DropThroughState,
    // and ignore InitialOverlap contacts that the motion is separating from or moving tangentially along.
    let first_hit = all_hits.into_iter().find(|h| {
        if let Some(dt) = drop_through {
            if dt.is_ignored(h.collider)
                && world.get(h.collider).is_some_and(|r| r.one_way.is_some())
            {
                return false;
            }
        }
        if h.status == SweepStatus::InitialOverlap && delta.dot(h.normal) >= -1e-5 * delta_len {
            return false;
        }
        true
    });

    match first_hit {
        None => MoveResult2d {
            position: pose.translation + delta,
            hit: None,
        },
        Some(hit) if hit.status == SweepStatus::InitialOverlap => MoveResult2d {
            position: pose.translation,
            hit: Some(hit),
        },
        Some(hit) => {
            let safe_backoff = if delta_len > 1e-9 {
                (contact_tolerance / delta_len).min(hit.toi)
            } else {
                0.0
            };
            let safe_t = (hit.toi - safe_backoff).max(0.0);
            MoveResult2d {
                position: pose.translation + delta * safe_t,
                hit: Some(hit),
            }
        }
    }
}

/// Executes a full 2D kinematic collide-and-slide tick:
/// 1. Structured depenetration
/// 2. Moving/rotating platform carry (through collision)
/// 3. Iterative multi-plane collide-and-slide (with optional strict step-up)
/// 4. Floor snapping on downward slopes
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn move_and_slide_2d(
    world: &CollisionWorld2d,
    shape: &Shape2d,
    pose: Pose2d,
    velocity: Vec2,
    dt: f32,
    filter: QueryFilter,
    config: &KinematicConfig2d,
    was_grounded: bool,
    mut platform_attachment: Option<&mut PlatformAttachment2d>,
    drop_through: Option<&DropThroughState>,
) -> SlideResult2d {
    let up = config.up_direction.normalize_or(Vec2::Y);
    let min_floor_dot = config.max_slope_angle_rad.cos();

    // 1. Moving/rotating platform carry FIRST (so rising/moving platforms carry the rider
    //    out of the platform's new volume before depenetration runs).
    let mut pos = pose.translation;
    let mut rot = pose.rotation;
    if let Some(attach) = platform_attachment.as_deref_mut() {
        let plat_handle = attach.platform;
        let (carry_delta, carry_rot) = attach.compute_carry(world, pos);
        if carry_delta.length_squared() > 1e-12 {
            let carry_filter = if let Some(h) = plat_handle {
                filter.excluding_collider(h)
            } else {
                filter
            };
            let carry_move = move_and_collide_2d(
                world,
                shape,
                Pose2d::new(pos, rot),
                carry_delta,
                carry_filter,
                config.contact_tolerance,
                up,
                drop_through,
            );
            pos = carry_move.position;
            if carry_move.hit.is_some() && attach.policy.detach_on_blocked {
                attach.detach();
            }
        }
        rot += carry_rot;
    }

    // 2. Depenetration pass.
    let depen = depenetrate_2d(world, shape, Pose2d::new(pos, rot), filter, config.depenetration);
    pos = depen.corrected_position;

    // 3. Iterative collide-and-slide loop.
    let mut vel = velocity;
    let mut remaining = vel * dt;
    let mut planes: Vec<Vec2> = Vec::with_capacity(config.max_slides as usize);
    let mut hits: Vec<SweepHit2d> = Vec::new();
    let mut ground_state = GroundState2d::Airborne;
    let mut wall_hit = false;
    let mut wall_normal = None;
    let mut ceiling_hit = false;
    let mut stepped_up = false;

    for _ in 0..config.max_slides {
        if remaining.length_squared() <= 1e-10 {
            break;
        }

        let mv = move_and_collide_2d(
            world,
            shape,
            Pose2d::new(pos, rot),
            remaining,
            filter,
            config.contact_tolerance,
            up,
            drop_through,
        );
        pos = mv.position;

        let Some(hit) = mv.hit else {
            break;
        };

        let up_dot = hit.normal.dot(up);
        let is_step_candidate = up_dot < min_floor_dot && up_dot > -0.5;

        // Strict 3-stage step-up when hitting a non-walkable obstacle (wall or step edge) while grounded.
        if is_step_candidate
            && (was_grounded || ground_state.is_grounded())
            && config.step_height > 0.0
        {
            let horiz_rem = remaining * (1.0 - hit.toi);
            let horiz_only = horiz_rem - up * horiz_rem.dot(up);
            if horiz_only.length_squared() > 1e-8 {
                if let Some((step_pos, floor_hit)) = try_step_up_2d(
                    world,
                    shape,
                    Pose2d::new(pos, rot),
                    horiz_only,
                    up,
                    config.step_height,
                    min_floor_dot,
                    config.contact_tolerance,
                    filter,
                    drop_through,
                ) {
                    pos = step_pos;
                    stepped_up = true;
                    ground_state = GroundState2d::Grounded {
                        collider: floor_hit.collider,
                        normal: floor_hit.normal,
                        surface_tag: floor_hit.surface_tag,
                    };
                    hits.push(floor_hit);
                    break;
                }
            }
        }

        hits.push(hit);

        if up_dot >= min_floor_dot {
            ground_state = GroundState2d::Grounded {
                collider: hit.collider,
                normal: hit.normal,
                surface_tag: hit.surface_tag,
            };
        } else if up_dot > 0.15 {
            if !ground_state.is_grounded() {
                ground_state = GroundState2d::Sliding {
                    collider: hit.collider,
                    normal: hit.normal,
                    surface_tag: hit.surface_tag,
                };
            }
        } else if up_dot < -0.5 {
            ceiling_hit = true;
        } else {
            wall_hit = true;
            wall_normal = Some(hit.normal);
        }

        planes.push(hit.normal);
        let leftover = remaining * (1.0 - hit.toi);
        remaining = clip_velocity_2d(leftover, &planes);
        vel = clip_velocity_2d(vel, &planes);
    }

    // 4. Floor snapping on downward slopes (only when previously grounded and not jumping).
    let mut snapped_to_floor = false;
    if was_grounded
        && !ground_state.is_grounded()
        && config.floor_snap_distance > 0.0
        && vel.dot(up) <= 1e-4
    {
        let snap_delta = -up * config.floor_snap_distance;
        let snap = move_and_collide_2d(
            world,
            shape,
            Pose2d::new(pos, rot),
            snap_delta,
            filter,
            config.contact_tolerance,
            up,
            drop_through,
        );
        if let Some(hit) = snap.hit {
            if hit.status == SweepStatus::Hit && hit.normal.dot(up) >= min_floor_dot {
                pos = snap.position;
                snapped_to_floor = true;
                ground_state = GroundState2d::Grounded {
                    collider: hit.collider,
                    normal: hit.normal,
                    surface_tag: hit.surface_tag,
                };
                hits.push(hit);
            }
        }
    }

    // 5. Update platform attachment state.
    if let Some(attach) = platform_attachment {
        if let GroundState2d::Grounded { collider, .. } = ground_state {
            attach.attach(world, collider);
        } else {
            attach.detach();
        }
    }

    SlideResult2d {
        position: pos,
        rotation: rot,
        velocity: vel,
        ground_state,
        wall_hit,
        wall_normal,
        ceiling_hit,
        stepped_up,
        snapped_to_floor,
        depenetration: depen,
        hits,
    }
}

#[allow(clippy::too_many_arguments)]
fn try_step_up_2d(
    world: &CollisionWorld2d,
    shape: &Shape2d,
    start_pose: Pose2d,
    horiz_delta: Vec2,
    up: Vec2,
    step_height: f32,
    min_floor_dot: f32,
    contact_tolerance: f32,
    filter: QueryFilter,
    drop_through: Option<&DropThroughState>,
) -> Option<(Vec2, SweepHit2d)> {
    // Stage 1: Sweep upward by step_height.
    let up_move = move_and_collide_2d(
        world,
        shape,
        start_pose,
        up * step_height,
        filter,
        contact_tolerance,
        up,
        drop_through,
    );
    let raised = (up_move.position - start_pose.translation).dot(up);
    if raised <= contact_tolerance {
        return None;
    }

    // Stage 2: Sweep forward at raised height; must make meaningful horizontal progress.
    let fwd_move = move_and_collide_2d(
        world,
        shape,
        Pose2d::new(up_move.position, start_pose.rotation),
        horiz_delta,
        filter,
        contact_tolerance,
        up,
        drop_through,
    );
    let fwd_progress = (fwd_move.position - up_move.position).length();
    if fwd_progress <= contact_tolerance * 2.0 {
        return None;
    }

    // Stage 3: Sweep downward to land on a valid floor.
    let down_move = move_and_collide_2d(
        world,
        shape,
        Pose2d::new(fwd_move.position, start_pose.rotation),
        -up * (raised + contact_tolerance * 2.0),
        filter,
        contact_tolerance,
        up,
        drop_through,
    );
    let floor_hit = down_move.hit?;
    if floor_hit.status != SweepStatus::Hit || floor_hit.normal.dot(up) < min_floor_dot {
        return None;
    }

    let final_rise = (down_move.position - start_pose.translation).dot(up);
    if final_rise < 0.0 || final_rise > step_height + contact_tolerance {
        return None;
    }

    // Final non-penetration check against solid colliders.
    let mut overlaps = Vec::new();
    world.overlap_shape(
        shape,
        Pose2d::new(down_move.position, start_pose.rotation),
        filter,
        &mut overlaps,
    );
    let solid_overlap = overlaps
        .iter()
        .any(|&h| world.get(h).is_some_and(|r| r.one_way.is_none()));
    if solid_overlap {
        return None;
    }

    Some((down_move.position, floor_hit))
}
