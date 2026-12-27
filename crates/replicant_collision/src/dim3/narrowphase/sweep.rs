//! 3D swept time-of-impact (`sweep_3d`) with analytic fast paths and Conservative Advancement.
//!
//! Convention: parametric time `t in [0.0, 1.0]` where `P(t) = P0 + t * delta`.
//! Explicitly distinguishes `InitialOverlap`, `Hit`, `Miss`, `IterationLimitReached`, and `Failed`.

use glam::Vec3;

use crate::contact::{PenetrationStatus, SweepStatus};
use crate::dim3::narrowphase::analytic::{analytic_contact_3d, raycast_shape_3d};
use crate::dim3::narrowphase::gjk_epa::{GjkResult3d, gjk_3d};
use crate::dim3::narrowphase::manifold::penetration_3d;
use crate::dim3::pose::{Pose3d, Ray3d};
use crate::dim3::shape::Shape3d;
use crate::handle::FeatureId;

const CA_MAX_ITERS: usize = 64;
const CA_TOLERANCE: f32 = 1e-4;

/// Shape-level 3D sweep result (without collider handle or surface tag).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalSweepHit3d {
    pub status: SweepStatus,
    /// Normalized time of impact in `[0.0, 1.0]`.
    pub toi: f32,
    pub point: Vec3,
    pub normal: Vec3,
    pub feature: FeatureId,
}

impl LocalSweepHit3d {
    #[inline]
    #[must_use]
    pub const fn miss() -> Self {
        Self {
            status: SweepStatus::Miss,
            toi: 1.0,
            point: Vec3::ZERO,
            normal: Vec3::Y,
            feature: FeatureId::Unknown,
        }
    }

    #[inline]
    #[must_use]
    pub const fn failed() -> Self {
        Self {
            status: SweepStatus::Failed,
            toi: 0.0,
            point: Vec3::ZERO,
            normal: Vec3::Y,
            feature: FeatureId::Unknown,
        }
    }
}

/// Sweeps `shape_a` starting at `pose_a` by translation `delta` against static `shape_b` at `pose_b`.
///
/// Always checks for initial overlap at `t = 0.0` first and returns `SweepStatus::InitialOverlap`
/// rather than silently conflating it with a forward `Hit`.
#[must_use]
pub fn sweep_3d(
    shape_a: &Shape3d,
    pose_a: Pose3d,
    delta: Vec3,
    shape_b: &Shape3d,
    pose_b: Pose3d,
) -> LocalSweepHit3d {
    if !delta.is_finite()
        || !pose_a.translation.is_finite()
        || !pose_b.translation.is_finite()
        || !pose_a.rotation.is_finite()
        || !pose_b.rotation.is_finite()
    {
        return LocalSweepHit3d::failed();
    }

    if let Shape3d::HalfSpace(hs_b) = shape_b {
        if matches!(shape_a, Shape3d::Compound(_)) {
            return LocalSweepHit3d::failed();
        }
        if matches!(shape_a, Shape3d::HalfSpace(_) | Shape3d::TriMesh(_)) {
            return LocalSweepHit3d::miss();
        }
        let Some(n) = hs_b.world_normal(&pose_b) else {
            return LocalSweepHit3d::failed();
        };
        let Some(s) = shape_a.support_world(pose_a, -n) else {
            return LocalSweepHit3d::miss();
        };
        let d0 = crate::dim3::shape::HalfSpace3d::signed_distance_world(pose_b.translation, n, s);
        if d0 <= 0.0 {
            return LocalSweepHit3d {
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
                return LocalSweepHit3d {
                    status: SweepStatus::Hit,
                    toi,
                    point: s + delta * toi,
                    normal: n,
                    feature: FeatureId::Face(0),
                };
            }
        }
        return LocalSweepHit3d::miss();
    }
    if let Shape3d::HalfSpace(hs_a) = shape_a {
        if matches!(shape_b, Shape3d::Compound(_)) {
            return LocalSweepHit3d::failed();
        }
        if matches!(shape_b, Shape3d::HalfSpace(_) | Shape3d::TriMesh(_)) {
            return LocalSweepHit3d::miss();
        }
        let Some(n) = hs_a.world_normal(&pose_a) else {
            return LocalSweepHit3d::failed();
        };
        let Some(s_b) = shape_b.support_world(pose_b, -n) else {
            return LocalSweepHit3d::miss();
        };
        let d0 =
            crate::dim3::shape::HalfSpace3d::signed_distance_world(pose_a.translation, n, s_b);
        if d0 <= 0.0 {
            return LocalSweepHit3d {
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
                return LocalSweepHit3d {
                    status: SweepStatus::Hit,
                    toi,
                    point: s_b,
                    normal: -n,
                    feature: FeatureId::Vertex(0),
                };
            }
        }
        return LocalSweepHit3d::miss();
    }

    if let Shape3d::TriMesh(mesh) = shape_b {
        return mesh.sweep(shape_a, pose_a, delta, pose_b);
    }
    if matches!(shape_a, Shape3d::Compound(_) | Shape3d::TriMesh(_))
        || matches!(shape_b, Shape3d::Compound(_))
    {
        return LocalSweepHit3d::failed();
    }

    // 1. Explicit initial overlap check at t = 0.
    match penetration_3d(shape_a, pose_a, shape_b, pose_b) {
        PenetrationStatus::Penetrating(m) => {
            let c = m.deepest().copied().unwrap_or_default();
            return LocalSweepHit3d {
                status: SweepStatus::InitialOverlap,
                toi: 0.0,
                point: c.point,
                normal: c.normal,
                feature: c.feature_b,
            };
        }
        PenetrationStatus::Failed(_) => return LocalSweepHit3d::failed(),
        PenetrationStatus::Separated => {}
    }

    let delta_len = delta.length();
    if delta_len <= 1e-9 {
        return LocalSweepHit3d::miss();
    }

    // 2. Analytic fast path: Sphere vs Sphere.
    if let (Shape3d::Sphere(sa), Shape3d::Sphere(sb)) = (shape_a, shape_b) {
        let expanded = Shape3d::sphere(sa.radius.max(0.0) + sb.radius.max(0.0));
        let ray = Ray3d::new_unchecked(pose_a.translation, delta / delta_len);
        if let Some(hit) = raycast_shape_3d(&expanded, pose_b, ray, delta_len) {
            let toi = (hit.distance / delta_len).clamp(0.0, 1.0);
            let contact_pt = pose_b.translation + hit.normal * sb.radius.max(0.0);
            return LocalSweepHit3d {
                status: SweepStatus::Hit,
                toi,
                point: contact_pt,
                normal: hit.normal,
                feature: hit.feature,
            };
        }
        return LocalSweepHit3d::miss();
    }

    // 3. Analytic fast path: unrotated AABB vs AABB.
    if let (Shape3d::Box { half_extents: ha }, Shape3d::Box { half_extents: hb }) =
        (shape_a, shape_b)
    {
        if pose_a.rotation.is_near_identity() && pose_b.rotation.is_near_identity() {
            let expanded = Shape3d::box_half_extents(ha.abs() + hb.abs());
            let ray = Ray3d::new_unchecked(pose_a.translation, delta / delta_len);
            if let Some(hit) = raycast_shape_3d(&expanded, pose_b, ray, delta_len) {
                let toi = (hit.distance / delta_len).clamp(0.0, 1.0);
                let center_at_toi = pose_a.translation + delta * toi;
                let contact_pt = center_at_toi.clamp(
                    pose_b.translation - hb.abs(),
                    pose_b.translation + hb.abs(),
                );
                return LocalSweepHit3d {
                    status: SweepStatus::Hit,
                    toi,
                    point: contact_pt,
                    normal: hit.normal,
                    feature: hit.feature,
                };
            }
            return LocalSweepHit3d::miss();
        }
    }

    // 4. General convex Conservative Advancement using GJK closest-point distance.
    let mut t = 0.0f32;
    let mut last_normal = (-delta / delta_len).normalize_or(Vec3::Y);
    let mut last_point = pose_a.translation;
    let mut has_normal = false;

    for _ in 0..CA_MAX_ITERS {
        let cur_pose = Pose3d::new(pose_a.translation + delta * t, pose_a.rotation);
        match gjk_3d(shape_a, cur_pose, shape_b, pose_b) {
            GjkResult3d::Intersecting(_) => {
                if !has_normal {
                    // penetration_3d at t = 0 reported Separated, so shapes are within GJK's
                    // origin tolerance. Probe slightly forward along delta to distinguish
                    // entering contact from separating/tangential motion.
                    let dir = delta / delta_len;
                    let step = (2e-4f32).min(delta_len);
                    let probe_pose = Pose3d::new(pose_a.translation + dir * step, pose_a.rotation);
                    match penetration_3d(shape_a, probe_pose, shape_b, pose_b) {
                        PenetrationStatus::Penetrating(m) => {
                            let c = m.deepest().copied().unwrap_or_default();
                            if delta.dot(c.normal) >= -1e-5 * delta_len {
                                return LocalSweepHit3d::miss();
                            }
                            return LocalSweepHit3d {
                                status: SweepStatus::Hit,
                                toi: 0.0,
                                point: c.point,
                                normal: c.normal,
                                feature: c.feature_b,
                            };
                        }
                        PenetrationStatus::Separated => return LocalSweepHit3d::miss(),
                        PenetrationStatus::Failed(_) => return LocalSweepHit3d::failed(),
                    }
                }
                let toi = t.clamp(0.0, 1.0);
                return refine_ca_hit_3d(
                    shape_a, pose_a, delta, shape_b, pose_b, toi, last_point, last_normal,
                );
            }
            GjkResult3d::Failed => return LocalSweepHit3d::failed(),
            GjkResult3d::Separated(dist_res) => {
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
                    return LocalSweepHit3d::miss();
                }

                if dist_res.distance <= CA_TOLERANCE {
                    if t == 0.0 {
                        // Near-contact normal from GJK can carry f32 rounding noise when
                        // distance <= CA_TOLERANCE. By convexity of distance between convex
                        // shapes, if a small forward step does not decrease distance, the
                        // sweep is separating or tangential and can never collide.
                        let probe_t = (2e-4f32 / delta_len).min(1.0);
                        let probe_pose = Pose3d::new(
                            pose_a.translation + delta * probe_t,
                            pose_a.rotation,
                        );
                        match gjk_3d(shape_a, probe_pose, shape_b, pose_b) {
                            GjkResult3d::Separated(d1)
                                if d1.distance >= dist_res.distance - 1e-7 =>
                            {
                                return LocalSweepHit3d::miss();
                            }
                            GjkResult3d::Failed => return LocalSweepHit3d::failed(),
                            _ => {}
                        }
                    }
                    let toi = t.clamp(0.0, 1.0);
                    return refine_ca_hit_3d(
                        shape_a, pose_a, delta, shape_b, pose_b, toi, last_point, last_normal,
                    );
                }

                let dt = dist_res.distance / closing;
                t += dt;
                if t > 1.0 {
                    return LocalSweepHit3d::miss();
                }
            }
        }
    }

    LocalSweepHit3d {
        status: SweepStatus::IterationLimitReached,
        toi: t.clamp(0.0, 1.0),
        point: last_point,
        normal: last_normal,
        feature: FeatureId::Unknown,
    }
}

#[allow(clippy::too_many_arguments)]
fn refine_ca_hit_3d(
    shape_a: &Shape3d,
    pose_a: Pose3d,
    delta: Vec3,
    shape_b: &Shape3d,
    pose_b: Pose3d,
    toi: f32,
    fallback_point: Vec3,
    fallback_normal: Vec3,
) -> LocalSweepHit3d {
    let dir = delta.normalize_or(Vec3::ZERO);
    let probe_pose = Pose3d::new(pose_a.translation + delta * toi + dir * 2e-4, pose_a.rotation);
    if let Some(c) = analytic_contact_3d(shape_a, probe_pose, shape_b, pose_b) {
        return LocalSweepHit3d {
            status: SweepStatus::Hit,
            toi,
            point: c.point,
            normal: c.normal,
            feature: c.feature_b,
        };
    }
    LocalSweepHit3d {
        status: SweepStatus::Hit,
        toi,
        point: fallback_point,
        normal: fallback_normal,
        feature: FeatureId::Unknown,
    }
}
