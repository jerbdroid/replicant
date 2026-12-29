//! Post-blend pose constraints: analytic 2-bone IK and Aim constraints.
//!
//! Both implement [`SvgPoseConstraint`] so they plug directly into the evaluator's
//! Constraint Resolution stage without modifying authored clips or rigs.

use glam::Vec2;

use crate::clip::lerp_angle_shortest;
use crate::ids::ComponentId;
use crate::pose::{SvgPose, SvgPoseConstraint};
use crate::rig::SvgRigAsset;

/// Solution returned by [`solve_two_bone_ik_2d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoBoneIkSolution {
    /// World/rig-space angle of the upper bone from `root` to `mid`.
    pub upper_angle: f32,
    /// Local relative bend angle of the lower bone at the joint (`mid`).
    pub lower_local_angle: f32,
    /// Solved joint (elbow/knee) position.
    pub joint_pos: Vec2,
    /// Solved end-effector position (clamped to reachable range).
    pub end_pos: Vec2,
}

/// Analytic 2D Law-of-Cosines two-bone IK solver with safe reach clamping (never returns NaN).
#[must_use]
pub fn solve_two_bone_ik_2d(
    root: Vec2,
    target: Vec2,
    upper_len: f32,
    lower_len: f32,
    bend_positive: bool,
) -> TwoBoneIkSolution {
    let l1 = upper_len.max(1e-4);
    let l2 = lower_len.max(1e-4);

    let to_target = target - root;
    let raw_dist = to_target.length();
    let base_angle = if raw_dist > 1e-6 {
        to_target.y.atan2(to_target.x)
    } else {
        0.0
    };

    let min_reach = (l1 - l2).abs() + 1e-4;
    let max_reach = (l1 + l2 - 1e-4).max(min_reach);
    let d = raw_dist.clamp(min_reach, max_reach);

    // Law of cosines for shoulder/hip angle offset `alpha` and elbow/knee interior angle `beta`.
    let cos_alpha = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
    let alpha = cos_alpha.acos();

    let cos_beta = ((l1 * l1 + l2 * l2 - d * d) / (2.0 * l1 * l2)).clamp(-1.0, 1.0);
    let interior_beta = cos_beta.acos();

    let sign = if bend_positive { 1.0 } else { -1.0 };
    let upper_angle = base_angle - sign * alpha;
    let lower_local_angle = sign * (std::f32::consts::PI - interior_beta);

    let (u_sin, u_cos) = upper_angle.sin_cos();
    let joint_pos = root + Vec2::new(u_cos, u_sin) * l1;
    let (e_sin, e_cos) = (upper_angle + lower_local_angle).sin_cos();
    let end_pos = joint_pos + Vec2::new(e_cos, e_sin) * l2;

    TwoBoneIkSolution {
        upper_angle,
        lower_local_angle,
        joint_pos,
        end_pos,
    }
}

/// Post-blend 2-bone IK constraint operating on two rig components (upper & lower limb).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoBoneIkConstraint {
    pub upper_component: ComponentId,
    pub lower_component: ComponentId,
    pub upper_length: f32,
    pub lower_length: f32,
    pub root_position: Vec2,
    pub target_position: Vec2,
    pub bend_positive: bool,
    /// Blend weight in `[0.0, 1.0]` between the evaluated FK pose and the IK solution.
    pub weight: f32,
}

impl SvgPoseConstraint for TwoBoneIkConstraint {
    fn apply(&self, rig: &SvgRigAsset, pose: &mut SvgPose) {
        let w = self.weight.clamp(0.0, 1.0);
        if w <= 0.0 {
            return;
        }
        let Some(u_idx) = rig.component_index(self.upper_component) else {
            return;
        };
        let Some(l_idx) = rig.component_index(self.lower_component) else {
            return;
        };

        let sol = solve_two_bone_ik_2d(
            self.root_position,
            self.target_position,
            self.upper_length,
            self.lower_length,
            self.bend_positive,
        );

        let u_pose = &mut pose.components[u_idx];
        u_pose.transform.rotation = lerp_angle_shortest(u_pose.transform.rotation, sol.upper_angle, w);
        u_pose.has_rotation = true;

        let l_pose = &mut pose.components[l_idx];
        l_pose.transform.rotation =
            lerp_angle_shortest(l_pose.transform.rotation, sol.lower_local_angle, w);
        l_pose.has_rotation = true;
    }
}

/// Post-blend Aim / Look-At constraint smoothly rotating a component toward a 2D target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AimConstraint {
    pub component: ComponentId,
    pub origin: Vec2,
    pub target: Vec2,
    /// Angle offset in radians aligning the component's rest forward axis with `+X`.
    pub aim_axis_offset: f32,
    pub min_angle: Option<f32>,
    pub max_angle: Option<f32>,
    pub weight: f32,
}

impl SvgPoseConstraint for AimConstraint {
    fn apply(&self, rig: &SvgRigAsset, pose: &mut SvgPose) {
        let w = self.weight.clamp(0.0, 1.0);
        if w <= 0.0 {
            return;
        }
        let Some(c_idx) = rig.component_index(self.component) else {
            return;
        };
        let delta = self.target - self.origin;
        if delta.length_squared() <= 1e-8 {
            return;
        }
        let mut desired = delta.y.atan2(delta.x) + self.aim_axis_offset;
        if let Some(min_a) = self.min_angle {
            desired = desired.max(min_a);
        }
        if let Some(max_a) = self.max_angle {
            desired = desired.min(max_a);
        }
        let cp = &mut pose.components[c_idx];
        cp.transform.rotation = lerp_angle_shortest(cp.transform.rotation, desired, w);
        cp.has_rotation = true;
    }
}
