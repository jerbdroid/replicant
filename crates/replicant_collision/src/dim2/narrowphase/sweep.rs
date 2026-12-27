//! 2D swept time-of-impact (`sweep_2d`) with analytic fast paths and Conservative Advancement.
//!
//! Convention: parametric time `t in [0.0, 1.0]` where `P(t) = P0 + t * delta`.
//! Explicitly distinguishes `InitialOverlap`, `Hit`, `Miss`, `IterationLimitReached`, and `Failed`.

use glam::Vec2;

use crate::contact::{PenetrationStatus, SweepStatus};
use crate::dim2::narrowphase::analytic::{analytic_contact_2d, raycast_shape_2d};
use crate::dim2::narrowphase::gjk_epa::{GjkResult2d, gjk_2d};
use crate::dim2::narrowphase::manifold::penetration_2d;
use crate::dim2::pose::{Pose2d, Ray2d};
use crate::dim2::shape::Shape2d;
use crate::handle::FeatureId;

const CA_MAX_ITERS: usize = 48;
const CA_TOLERANCE: f32 = 1e-4;

/// Shape-level 2D sweep result (without collider handle or surface tag).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalSweepHit2d {
    pub status: SweepStatus,
    /// Normalized time of impact in `[0.0, 1.0]`.
    pub toi: f32,
    pub point: Vec2,
    pub normal: Vec2,
    pub feature: FeatureId,
}

impl LocalSweepHit2d {
    #[inline]
    #[must_use]
    pub const fn miss() -> Self {
        Self {
            status: SweepStatus::Miss,
            toi: 1.0,
            point: Vec2::ZERO,
            normal: Vec2::Y,
            feature: FeatureId::Unknown,
        }
    }

    #[inline]
    #[must_use]
    pub const fn failed() -> Self {
        Self {
            status: SweepStatus::Failed,
            toi: 0.0,
            point: Vec2::ZERO,
            normal: Vec2::Y,
            feature: FeatureId::Unknown,
        }
    }
}

/// Sweeps `shape_a` starting at `pose_a` by translation `delta` against static `shape_b` at `pose_b`.
///
/// Always checks for initial overlap at `t = 0.0` first and returns `SweepStatus::InitialOverlap`
/// rather than silently conflating it with a forward `Hit`.
#[must_use]
pub fn sweep_2d(
    shape_a: &Shape2d,
    pose_a: Pose2d,
    delta: Vec2,
    shape_b: &Shape2d,
    pose_b: Pose2d,
) -> LocalSweepHit2d {
    if !delta.is_finite()
        || !pose_a.translation.is_finite()
        || !pose_b.translation.is_finite()
        || !pose_a.rotation.is_finite()
        || !pose_b.rotation.is_finite()
    {
        return LocalSweepHit2d::failed();
    }

    if let Shape2d::HalfSpace(hs_b) = shape_b {
        if matches!(shape_a, Shape2d::Compound(_)) {
            return LocalSweepHit2d::failed();
        }
        if matches!(shape_a, Shape2d::HalfSpace(_) | Shape2d::Tilemap(_)) {
            return LocalSweepHit2d::miss();
        }
        let Some(n) = hs_b.world_normal(&pose_b) else {
            return LocalSweepHit2d::failed();
        };
        let Some(s) = shape_a.support_world(pose_a, -n) else {
            return LocalSweepHit2d::miss();
        };
        let d0 = crate::dim2::shape::HalfSpace2d::signed_distance_world(pose_b.translation, n, s);
        if d0 <= 0.0 {
            return LocalSweepHit2d {
                status: SweepStatus::InitialOverlap,
                toi: 0.0,
                point: s,
                normal: n,
                feature: FeatureId::Face(0),
            };
        }
        let v = delta.dot(n);
        if v < -1e-12 {
            let toi = -d0 / v;
            if (0.0..=1.0).contains(&toi) {
                return LocalSweepHit2d {
                    status: SweepStatus::Hit,
                    toi,
                    point: s + delta * toi,
                    normal: n,
                    feature: FeatureId::Face(0),
                };
            }
        }
        return LocalSweepHit2d::miss();
    }
    if let Shape2d::HalfSpace(hs_a) = shape_a {
        if matches!(shape_b, Shape2d::Compound(_)) {
            return LocalSweepHit2d::failed();
        }
        if matches!(shape_b, Shape2d::HalfSpace(_) | Shape2d::Tilemap(_)) {
            return LocalSweepHit2d::miss();
        }
        let Some(n) = hs_a.world_normal(&pose_a) else {
            return LocalSweepHit2d::failed();
        };
        let Some(s_b) = shape_b.support_world(pose_b, -n) else {
            return LocalSweepHit2d::miss();
        };
        let d0 =
            crate::dim2::shape::HalfSpace2d::signed_distance_world(pose_a.translation, n, s_b);
        if d0 <= 0.0 {
            return LocalSweepHit2d {
                status: SweepStatus::InitialOverlap,
                toi: 0.0,
                point: s_b,
                normal: -n,
                feature: FeatureId::Vertex(0),
            };
        }
        let v_rel = (-delta).dot(n);
        if v_rel < -1e-12 {
            let toi = -d0 / v_rel;
            if (0.0..=1.0).contains(&toi) {
                return LocalSweepHit2d {
                    status: SweepStatus::Hit,
                    toi,
                    point: s_b,
                    normal: -n,
                    feature: FeatureId::Vertex(0),
                };
            }
        }
        return LocalSweepHit2d::miss();
    }

    if let Shape2d::Tilemap(tm) = shape_b {
        return tm.sweep(shape_a, pose_a, delta, pose_b);
    }
    if matches!(shape_a, Shape2d::Compound(_) | Shape2d::Tilemap(_))
        || matches!(shape_b, Shape2d::Compound(_))
    {
        return LocalSweepHit2d::failed();
    }

    // 1. Explicit initial overlap check at t = 0.
    match penetration_2d(shape_a, pose_a, shape_b, pose_b) {
        PenetrationStatus::Penetrating(m) => {
            let c = m.deepest().copied().unwrap_or_default();
            return LocalSweepHit2d {
                status: SweepStatus::InitialOverlap,
                toi: 0.0,
                point: c.point,
                normal: c.normal,
                feature: c.feature_b,
            };
        }
        PenetrationStatus::Failed(_) => return LocalSweepHit2d::failed(),
        PenetrationStatus::Separated => {}
    }

    let delta_len = delta.length();
    if delta_len <= 1e-9 {
        return LocalSweepHit2d::miss();
    }

    // 2. Analytic fast path: Circle vs Circle (raycast against expanded circle).
    if let (Shape2d::Circle(ca), Shape2d::Circle(cb)) = (shape_a, shape_b) {
        let expanded = Shape2d::circle(ca.radius.max(0.0) + cb.radius.max(0.0));
        let ray = Ray2d::new_unchecked(pose_a.translation, delta / delta_len);
        if let Some(hit) = raycast_shape_2d(&expanded, pose_b, ray, delta_len) {
            let toi = (hit.distance / delta_len).clamp(0.0, 1.0);
            let contact_pt = pose_b.translation + hit.normal * cb.radius.max(0.0);
            return LocalSweepHit2d {
                status: SweepStatus::Hit,
                toi,
                point: contact_pt,
                normal: hit.normal,
                feature: hit.feature,
            };
        }
        return LocalSweepHit2d::miss();
    }

    // 3. Analytic fast path: AABB vs AABB (unrotated boxes -> raycast against Minkowski sum box).
    if let (Shape2d::Box { half_extents: ha }, Shape2d::Box { half_extents: hb }) =
        (shape_a, shape_b)
    {
        if pose_a.rotation == 0.0 && pose_b.rotation == 0.0 {
            let expanded = Shape2d::box_half_extents(ha.abs() + hb.abs());
            let ray = Ray2d::new_unchecked(pose_a.translation, delta / delta_len);
            if let Some(hit) = raycast_shape_2d(&expanded, pose_b, ray, delta_len) {
                let toi = (hit.distance / delta_len).clamp(0.0, 1.0);
                let center_at_toi = pose_a.translation + delta * toi;
                let contact_pt = center_at_toi.clamp(
                    pose_b.translation - hb.abs(),
                    pose_b.translation + hb.abs(),
                );
                return LocalSweepHit2d {
                    status: SweepStatus::Hit,
                    toi,
                    point: contact_pt,
                    normal: hit.normal,
                    feature: hit.feature,
                };
            }
            return LocalSweepHit2d::miss();
        }
    }

    // 4. General convex Conservative Advancement using GJK closest-point distance.
    let mut t = 0.0f32;
    let mut last_normal = (-delta / delta_len).normalize_or(Vec2::Y);
    let mut last_point = pose_a.translation;
    let mut has_normal = false;

    for _ in 0..CA_MAX_ITERS {
        let cur_pose = Pose2d::new(pose_a.translation + delta * t, pose_a.rotation);
        match gjk_2d(shape_a, cur_pose, shape_b, pose_b) {
            GjkResult2d::Intersecting(_) => {
                if !has_normal {
                    // penetration_2d at t = 0 reported Separated, so shapes are within GJK's
                    // origin tolerance. Probe slightly forward along delta to distinguish
                    // entering contact from separating/tangential motion.
                    let dir = delta / delta_len;
                    let step = (2e-4f32).min(delta_len);
                    let probe_pose = Pose2d::new(pose_a.translation + dir * step, pose_a.rotation);
                    match penetration_2d(shape_a, probe_pose, shape_b, pose_b) {
                        PenetrationStatus::Penetrating(m) => {
                            let c = m.deepest().copied().unwrap_or_default();
                            if delta.dot(c.normal) >= -1e-5 * delta_len {
                                return LocalSweepHit2d::miss();
                            }
                            return LocalSweepHit2d {
                                status: SweepStatus::Hit,
                                toi: 0.0,
                                point: c.point,
                                normal: c.normal,
                                feature: c.feature_b,
                            };
                        }
                        PenetrationStatus::Separated => return LocalSweepHit2d::miss(),
                        PenetrationStatus::Failed(_) => return LocalSweepHit2d::failed(),
                    }
                }
                let toi = t.clamp(0.0, 1.0);
                return refine_ca_hit_2d(
                    shape_a, pose_a, delta, shape_b, pose_b, toi, last_point, last_normal,
                );
            }
            GjkResult2d::Failed => return LocalSweepHit2d::failed(),
            GjkResult2d::Separated(dist_res) => {
                // Only update normal when separation is well-conditioned to avoid
                // amplifying f32 rounding noise at near-zero distance.
                if dist_res.distance > CA_TOLERANCE || !has_normal {
                    last_normal = dist_res.normal;
                    last_point = dist_res.point_b;
                    has_normal = true;
                }

                // Closing speed along the separating axis (positive when moving toward B).
                // Checked before CA_TOLERANCE so shapes starting within CA_TOLERANCE can
                // separate or slide tangentially instead of returning a false toi = 0.0 hit.
                let closing = -delta.dot(last_normal);
                if closing <= 1e-5 * delta_len {
                    // Moving away or strictly parallel along separating plane -> guaranteed miss.
                    return LocalSweepHit2d::miss();
                }

                if dist_res.distance <= CA_TOLERANCE {
                    if t == 0.0 {
                        // Near-contact normal from GJK can carry f32 rounding noise when
                        // distance <= CA_TOLERANCE. By convexity of distance between convex
                        // shapes, if a small forward step does not decrease distance, the
                        // sweep is separating or tangential and can never collide.
                        let probe_t = (2e-4f32 / delta_len).min(1.0);
                        let probe_pose = Pose2d::new(
                            pose_a.translation + delta * probe_t,
                            pose_a.rotation,
                        );
                        match gjk_2d(shape_a, probe_pose, shape_b, pose_b) {
                            GjkResult2d::Separated(d1)
                                if d1.distance >= dist_res.distance - 1e-7 =>
                            {
                                return LocalSweepHit2d::miss();
                            }
                            GjkResult2d::Failed => return LocalSweepHit2d::failed(),
                            _ => {}
                        }
                    }
                    let toi = t.clamp(0.0, 1.0);
                    return refine_ca_hit_2d(
                        shape_a, pose_a, delta, shape_b, pose_b, toi, last_point, last_normal,
                    );
                }

                let dt = dist_res.distance / closing;
                t += dt;
                if t > 1.0 {
                    return LocalSweepHit2d::miss();
                }
            }
        }
    }

    LocalSweepHit2d {
        status: SweepStatus::IterationLimitReached,
        toi: t.clamp(0.0, 1.0),
        point: last_point,
        normal: last_normal,
        feature: FeatureId::Unknown,
    }
}

#[allow(clippy::too_many_arguments)]
fn refine_ca_hit_2d(
    shape_a: &Shape2d,
    pose_a: Pose2d,
    delta: Vec2,
    shape_b: &Shape2d,
    pose_b: Pose2d,
    toi: f32,
    fallback_point: Vec2,
    fallback_normal: Vec2,
) -> LocalSweepHit2d {
    let dir = delta.normalize_or(Vec2::ZERO);
    let probe_pose = Pose2d::new(pose_a.translation + delta * toi + dir * 2e-4, pose_a.rotation);
    if let Some(c) = analytic_contact_2d(shape_a, probe_pose, shape_b, pose_b) {
        return LocalSweepHit2d {
            status: SweepStatus::Hit,
            toi,
            point: c.point,
            normal: c.normal,
            feature: c.feature_b,
        };
    }
    LocalSweepHit2d {
        status: SweepStatus::Hit,
        toi,
        point: fallback_point,
        normal: fallback_normal,
        feature: FeatureId::Unknown,
    }
}
