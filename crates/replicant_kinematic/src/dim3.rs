//! 3D kinematic movement controllers (`move_and_collide_3d` & `move_and_slide_3d`).

use std::f32::consts::FRAC_PI_4;

use glam::{Quat, Vec3};
use replicant_collision::{
    CollisionWorld3d, OneWayContext3d, Pose3d, QueryFilter, Shape3d, SweepHit3d, SweepStatus,
};
use serde::{Deserialize, Serialize};

use crate::clip::clip_velocity_3d;
use crate::depenetrate::{DepenetrationConfig, DepenetrationResult3d, depenetrate_3d};
use crate::state::{DropThroughState, GroundState3d, PlatformAttachment3d};

/// Configuration for 3D kinematic character/mover controllers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KinematicConfig3d {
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
    pub up_direction: Vec3,
    /// Depenetration solver settings.
    pub depenetration: DepenetrationConfig,
}

impl Default for KinematicConfig3d {
    fn default() -> Self {
        Self {
            contact_tolerance: 0.01,
            max_slope_angle_rad: FRAC_PI_4,
            step_height: 0.35,
            floor_snap_distance: 0.2,
            max_slides: 4,
            up_direction: Vec3::Y,
            depenetration: DepenetrationConfig::default(),
        }
    }
}

/// Result of a single 3D `move_and_collide_3d` sweep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoveResult3d {
    pub position: Vec3,
    pub hit: Option<SweepHit3d>,
}

/// Result of a 3D `move_and_slide_3d` tick.
#[derive(Debug, Clone, PartialEq)]
pub struct SlideResult3d {
    pub position: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
    pub ground_state: GroundState3d,
    pub wall_hit: bool,
    pub wall_normal: Option<Vec3>,
    pub ceiling_hit: bool,
    pub stepped_up: bool,
    pub snapped_to_floor: bool,
    pub depenetration: DepenetrationResult3d,
    pub hits: Vec<SweepHit3d>,
}

/// Performs a single swept 3D move along `delta`, stopping at `contact_tolerance` before impact.
#[must_use]
pub fn move_and_collide_3d(
    world: &CollisionWorld3d,
    shape: &Shape3d,
    pose: Pose3d,
    delta: Vec3,
    filter: QueryFilter,
    contact_tolerance: f32,
    up_direction: Vec3,
    drop_through: Option<&DropThroughState>,
) -> MoveResult3d {
    if delta.length_squared() <= 1e-12 {
        return MoveResult3d {
            position: pose.translation,
            hit: None,
        };
    }

    let support = shape
        .support_world(pose, -up_direction)
        .unwrap_or(pose.translation);
    let ow_ctx = OneWayContext3d {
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
        None => MoveResult3d {
            position: pose.translation + delta,
            hit: None,
        },
        Some(hit) if hit.status == SweepStatus::InitialOverlap => MoveResult3d {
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
            MoveResult3d {
                position: pose.translation + delta * safe_t,
                hit: Some(hit),
            }
        }
    }
}

/// Executes a full 3D kinematic collide-and-slide tick:
/// 1. Structured depenetration
/// 2. Moving/rotating platform carry (through collision)
/// 3. Iterative multi-plane collide-and-slide with crease projection & optional strict step-up
/// 4. Floor snapping on downward slopes
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn move_and_slide_3d(
    world: &CollisionWorld3d,
    shape: &Shape3d,
    pose: Pose3d,
    velocity: Vec3,
    dt: f32,
    filter: QueryFilter,
    config: &KinematicConfig3d,
    was_grounded: bool,
    mut platform_attachment: Option<&mut PlatformAttachment3d>,
    drop_through: Option<&DropThroughState>,
) -> SlideResult3d {
    let up = config.up_direction.normalize_or(Vec3::Y);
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
            let carry_move = move_and_collide_3d(
                world,
                shape,
                Pose3d::new(pos, rot),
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
        rot = (carry_rot * rot).normalize();
    }

    // 2. Depenetration pass.
    let depen = depenetrate_3d(world, shape, Pose3d::new(pos, rot), filter, config.depenetration);
    pos = depen.corrected_position;

    // 3. Iterative collide-and-slide loop.
    let mut vel = velocity;
    let mut remaining = vel * dt;
    let mut planes: Vec<Vec3> = Vec::with_capacity(config.max_slides as usize);
    let mut hits: Vec<SweepHit3d> = Vec::new();
    let mut ground_state = GroundState3d::Airborne;
    let mut wall_hit = false;
    let mut wall_normal = None;
    let mut ceiling_hit = false;
    let mut stepped_up = false;

    for _ in 0..config.max_slides {
        if remaining.length_squared() <= 1e-10 {
            break;
        }

        let mv = move_and_collide_3d(
            world,
            shape,
            Pose3d::new(pos, rot),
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
                if let Some((step_pos, floor_hit)) = try_step_up_3d(
                    world,
                    shape,
                    Pose3d::new(pos, rot),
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
                    ground_state = GroundState3d::Grounded {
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
            ground_state = GroundState3d::Grounded {
                collider: hit.collider,
                normal: hit.normal,
                surface_tag: hit.surface_tag,
            };
        } else if up_dot > 0.15 {
            if !ground_state.is_grounded() {
                ground_state = GroundState3d::Sliding {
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
        remaining = clip_velocity_3d(leftover, &planes);
        vel = clip_velocity_3d(vel, &planes);
    }

    // 4. Floor snapping on downward slopes.
    let mut snapped_to_floor = false;
    if was_grounded
        && !ground_state.is_grounded()
        && config.floor_snap_distance > 0.0
        && vel.dot(up) <= 1e-4
    {
        let snap_delta = -up * config.floor_snap_distance;
        let snap = move_and_collide_3d(
            world,
            shape,
            Pose3d::new(pos, rot),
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
                ground_state = GroundState3d::Grounded {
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
        if let GroundState3d::Grounded { collider, .. } = ground_state {
            attach.attach(world, collider);
        } else {
            attach.detach();
        }
    }

    SlideResult3d {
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
fn try_step_up_3d(
    world: &CollisionWorld3d,
    shape: &Shape3d,
    start_pose: Pose3d,
    horiz_delta: Vec3,
    up: Vec3,
    step_height: f32,
    min_floor_dot: f32,
    contact_tolerance: f32,
    filter: QueryFilter,
    drop_through: Option<&DropThroughState>,
) -> Option<(Vec3, SweepHit3d)> {
    // Stage 1: Sweep upward by step_height.
    let up_move = move_and_collide_3d(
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

    // Stage 2: Sweep forward at raised height.
    let fwd_move = move_and_collide_3d(
        world,
        shape,
        Pose3d::new(up_move.position, start_pose.rotation),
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
    let down_move = move_and_collide_3d(
        world,
        shape,
        Pose3d::new(fwd_move.position, start_pose.rotation),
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

    // Final non-penetration check.
    let mut overlaps = Vec::new();
    world.overlap_shape(
        shape,
        Pose3d::new(down_move.position, start_pose.rotation),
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
