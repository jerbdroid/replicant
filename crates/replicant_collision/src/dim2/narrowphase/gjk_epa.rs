//! 2D GJK (exact closest-point distance & intersection) and 2D EPA (penetration)
//! with explicit failure handling and analytic/SAT fallback.

use glam::Vec2;

use crate::contact::{Contact2d, DistanceResult2d, EpaFailureReason, PenetrationStatus};
use crate::dim2::narrowphase::analytic::analytic_contact_2d;
use crate::dim2::pose::Pose2d;
use crate::dim2::shape::Shape2d;
use crate::handle::FeatureId;

const GJK_MAX_ITERS: usize = 32;
const EPA_MAX_ITERS: usize = 48;
const EPA_MAX_VERTS: usize = 64;
const EPA_TOLERANCE: f32 = 1e-4;
const EPS: f32 = 1e-6;

/// Minkowski difference support point `p = a - b` retaining original witness points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SupportPoint2d {
    pub p: Vec2,
    pub a: Vec2,
    pub b: Vec2,
}

#[inline]
fn support_2d(
    shape_a: &Shape2d,
    pose_a: Pose2d,
    shape_b: &Shape2d,
    pose_b: Pose2d,
    dir: Vec2,
) -> Option<SupportPoint2d> {
    let d = if dir.length_squared() > 1e-12 {
        dir.normalize()
    } else {
        Vec2::X
    };
    let a = shape_a.support_world(pose_a, d)?;
    let b = shape_b.support_world(pose_b, -d)?;
    let p = a - b;
    if !p.is_finite() {
        return None;
    }
    Some(SupportPoint2d { p, a, b })
}

/// Outcome of 2D GJK query.
#[derive(Debug, Clone, Copy)]
pub enum GjkResult2d {
    /// Shapes overlap; carries an optional 3-vertex simplex enclosing the origin for EPA.
    Intersecting(Option<[SupportPoint2d; 3]>),
    /// Shapes are separated with exact closest witness points.
    Separated(DistanceResult2d),
    /// Non-finite or unsupported shape (e.g., Compound).
    Failed,
}

/// Runs exact 2D GJK distance & intersection.
#[must_use]
pub fn gjk_2d(
    shape_a: &Shape2d,
    pose_a: Pose2d,
    shape_b: &Shape2d,
    pose_b: Pose2d,
) -> GjkResult2d {
    let mut dir = pose_a.translation - pose_b.translation;
    if dir.length_squared() <= 1e-12 {
        dir = Vec2::X;
    }

    let Some(s0) = support_2d(shape_a, pose_a, shape_b, pose_b, dir) else {
        return GjkResult2d::Failed;
    };
    let mut simplex = [s0; 3];
    let mut count = 1usize;

    let mut closest = s0;
    if closest.p.length_squared() <= 1e-12 {
        return GjkResult2d::Intersecting(expand_to_triangle_2d(
            shape_a, pose_a, shape_b, pose_b, &simplex, count,
        ));
    }

    for _ in 0..GJK_MAX_ITERS {
        let search_dir = -closest.p;
        let search_len = search_dir.length();
        if search_len <= 1e-10 {
            return GjkResult2d::Intersecting(expand_to_triangle_2d(
                shape_a, pose_a, shape_b, pose_b, &simplex, count,
            ));
        }
        let search_unit = search_dir / search_len;

        let Some(new_pt) = support_2d(shape_a, pose_a, shape_b, pose_b, search_unit) else {
            return GjkResult2d::Failed;
        };

        // Exact GJK distance termination: new_pt did not advance closer to the origin along search_unit.
        let progress = (new_pt.p - closest.p).dot(search_unit);
        if progress <= 1e-6 {
            return GjkResult2d::Separated(make_distance_2d(closest));
        }

        // Duplicate support vertex guard.
        if simplex[..count]
            .iter()
            .any(|s| (new_pt.p - s.p).length_squared() <= 1e-10)
        {
            return GjkResult2d::Separated(make_distance_2d(closest));
        }

        simplex[count] = new_pt;
        count += 1;

        match reduce_closest_2d(&mut simplex, &mut count) {
            Reduce2d::ContainsOrigin => {
                let tri = if count == 3 {
                    Some(simplex)
                } else {
                    expand_to_triangle_2d(shape_a, pose_a, shape_b, pose_b, &simplex, count)
                };
                return GjkResult2d::Intersecting(tri);
            }
            Reduce2d::Closest(cp) => {
                closest = cp;
            }
        }
    }

    GjkResult2d::Separated(make_distance_2d(closest))
}

enum Reduce2d {
    ContainsOrigin,
    Closest(SupportPoint2d),
}

fn reduce_closest_2d(simplex: &mut [SupportPoint2d; 3], count: &mut usize) -> Reduce2d {
    match *count {
        1 => {
            if simplex[0].p.length_squared() <= 1e-12 {
                Reduce2d::ContainsOrigin
            } else {
                Reduce2d::Closest(simplex[0])
            }
        }
        2 => {
            let a = simplex[0];
            let b = simplex[1];
            let ab = b.p - a.p;
            let len_sq = ab.length_squared();
            if len_sq <= 1e-12 {
                *count = 1;
                return Reduce2d::Closest(a);
            }
            let t = (-a.p).dot(ab) / len_sq;
            if t <= 0.0 {
                *count = 1;
                Reduce2d::Closest(a)
            } else if t >= 1.0 {
                simplex[0] = b;
                *count = 1;
                Reduce2d::Closest(b)
            } else {
                let cp = SupportPoint2d {
                    p: a.p.lerp(b.p, t),
                    a: a.a.lerp(b.a, t),
                    b: a.b.lerp(b.b, t),
                };
                if cp.p.length_squared() <= 1e-12 {
                    Reduce2d::ContainsOrigin
                } else {
                    Reduce2d::Closest(cp)
                }
            }
        }
        3 => {
            let s0 = simplex[0];
            let s1 = simplex[1];
            let s2 = simplex[2];

            // Test if origin is inside triangle (s0, s1, s2) using barycentric / edge signs.
            let area2 = (s1.p - s0.p).perp_dot(s2.p - s0.p);
            let (a, b, c) = if area2 >= 0.0 {
                (s0, s1, s2)
            } else {
                (s0, s2, s1)
            };

            let e0 = (b.p - a.p).perp_dot(-a.p);
            let e1 = (c.p - b.p).perp_dot(-b.p);
            let e2 = (a.p - c.p).perp_dot(-c.p);
            if e0 >= -1e-9 && e1 >= -1e-9 && e2 >= -1e-9 && area2.abs() > 1e-10 {
                simplex[0] = a;
                simplex[1] = b;
                simplex[2] = c;
                return Reduce2d::ContainsOrigin;
            }

            // Origin is outside: find closest feature among the 3 edges.
            let edges = [(a, b), (b, c), (c, a)];
            let mut best_dist_sq = f32::INFINITY;
            let mut best_cp = a;
            let mut best_pair: (SupportPoint2d, Option<SupportPoint2d>) = (a, None);

            for &(u, v) in &edges {
                let uv = v.p - u.p;
                let len_sq = uv.length_squared();
                let t = if len_sq > 1e-12 {
                    ((-u.p).dot(uv) / len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let cp = SupportPoint2d {
                    p: u.p.lerp(v.p, t),
                    a: u.a.lerp(v.a, t),
                    b: u.b.lerp(v.b, t),
                };
                let d_sq = cp.p.length_squared();
                if d_sq < best_dist_sq {
                    best_dist_sq = d_sq;
                    best_cp = cp;
                    best_pair = if t <= 0.0 {
                        (u, None)
                    } else if t >= 1.0 {
                        (v, None)
                    } else {
                        (u, Some(v))
                    };
                }
            }

            simplex[0] = best_pair.0;
            if let Some(second) = best_pair.1 {
                simplex[1] = second;
                *count = 2;
            } else {
                *count = 1;
            }

            if best_dist_sq <= 1e-12 {
                Reduce2d::ContainsOrigin
            } else {
                Reduce2d::Closest(best_cp)
            }
        }
        _ => unreachable!(),
    }
}

fn make_distance_2d(cp: SupportPoint2d) -> DistanceResult2d {
    let dist = cp.p.length();
    let normal = if dist > 1e-12 {
        cp.p / dist
    } else {
        Vec2::Y
    };
    DistanceResult2d {
        distance: dist,
        point_a: cp.a,
        point_b: cp.b,
        normal,
    }
}

fn expand_to_triangle_2d(
    shape_a: &Shape2d,
    pose_a: Pose2d,
    shape_b: &Shape2d,
    pose_b: Pose2d,
    simplex: &[SupportPoint2d; 3],
    count: usize,
) -> Option<[SupportPoint2d; 3]> {
    let mut pts = [simplex[0]; 3];
    let mut n = count;
    let dirs = [Vec2::X, Vec2::Y, -Vec2::X, -Vec2::Y, Vec2::new(1.0, 1.0)];

    if n == 1 {
        for &d in &dirs {
            let s = support_2d(shape_a, pose_a, shape_b, pose_b, d)?;
            if (s.p - pts[0].p).length_squared() > 1e-8 {
                pts[1] = s;
                n = 2;
                break;
            }
        }
    }
    if n == 2 {
        let edge = pts[1].p - pts[0].p;
        let perp = Vec2::new(-edge.y, edge.x);
        for &d in &[perp, -perp, Vec2::Y, -Vec2::Y, Vec2::X] {
            let s = support_2d(shape_a, pose_a, shape_b, pose_b, d)?;
            if (pts[1].p - pts[0].p).perp_dot(s.p - pts[0].p).abs() > 1e-7 {
                pts[2] = s;
                n = 3;
                break;
            }
        }
    }
    if n == 3 { Some(pts) } else { None }
}

/// 2D EPA extracting penetration contact from a GJK origin-enclosing triangle simplex.
#[must_use]
pub fn epa_2d(
    shape_a: &Shape2d,
    pose_a: Pose2d,
    shape_b: &Shape2d,
    pose_b: Pose2d,
    simplex: [SupportPoint2d; 3],
) -> Result<Contact2d, EpaFailureReason> {
    let area2 = (simplex[1].p - simplex[0].p).perp_dot(simplex[2].p - simplex[0].p);
    if !area2.is_finite() {
        return Err(EpaFailureReason::NonFiniteNumericalError);
    }
    if area2.abs() <= 1e-10 {
        return Err(EpaFailureReason::DegenerateSimplex);
    }

    let mut poly = Vec::with_capacity(EPA_MAX_VERTS);
    if area2 > 0.0 {
        poly.extend_from_slice(&simplex);
    } else {
        poly.push(simplex[0]);
        poly.push(simplex[2]);
        poly.push(simplex[1]);
    }

    for _ in 0..EPA_MAX_ITERS {
        let mut best_dist = f32::INFINITY;
        let mut best_normal = Vec2::Y;
        let mut best_idx = 0usize;

        for i in 0..poly.len() {
            let a = poly[i].p;
            let b = poly[(i + 1) % poly.len()].p;
            let edge = b - a;
            let len_sq = edge.length_squared();
            if len_sq <= 1e-12 {
                return Err(EpaFailureReason::CoplanarOrCollinear);
            }
            let n = Vec2::new(edge.y, -edge.x) / len_sq.sqrt();
            let dist = n.dot(a);
            if !dist.is_finite() {
                return Err(EpaFailureReason::NonFiniteNumericalError);
            }
            if dist < best_dist {
                best_dist = dist;
                best_normal = n;
                best_idx = i;
            }
        }

        let Some(new_pt) = support_2d(shape_a, pose_a, shape_b, pose_b, best_normal) else {
            return Err(EpaFailureReason::NonFiniteNumericalError);
        };

        let support_dist = new_pt.p.dot(best_normal);
        if support_dist - best_dist < EPA_TOLERANCE {
            let s0 = poly[best_idx];
            let s1 = poly[(best_idx + 1) % poly.len()];
            let edge = s1.p - s0.p;
            let len_sq = edge.length_squared();
            let t = if len_sq > 1e-12 {
                ((-s0.p).dot(edge) / len_sq).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let pt_a = s0.a.lerp(s1.a, t);
            let pt_b = s0.b.lerp(s1.b, t);
            return Ok(Contact2d {
                point: (pt_a + pt_b) * 0.5,
                normal: -best_normal,
                penetration_depth: best_dist.max(0.0),
                feature_a: FeatureId::Unknown,
                feature_b: FeatureId::Unknown,
            });
        }

        if (new_pt.p - poly[best_idx].p).length_squared() <= EPS * EPS
            || (new_pt.p - poly[(best_idx + 1) % poly.len()].p).length_squared() <= EPS * EPS
        {
            return Err(EpaFailureReason::DuplicateSupportPoint);
        }

        if poly.len() >= EPA_MAX_VERTS {
            return Err(EpaFailureReason::PolytopeCapacityExceeded);
        }

        poly.insert(best_idx + 1, new_pt);
    }

    Err(EpaFailureReason::IterationLimitReached)
}

/// High-level 2D GJK + EPA penetration query with analytic/SAT fallback on EPA failure.
#[must_use]
pub fn gjk_epa_contact_2d(
    shape_a: &Shape2d,
    pose_a: Pose2d,
    shape_b: &Shape2d,
    pose_b: Pose2d,
) -> PenetrationStatus<Contact2d> {
    match gjk_2d(shape_a, pose_a, shape_b, pose_b) {
        GjkResult2d::Separated(_) => PenetrationStatus::Separated,
        GjkResult2d::Intersecting(Some(simplex)) => {
            match epa_2d(shape_a, pose_a, shape_b, pose_b, simplex) {
                Ok(contact) => PenetrationStatus::Penetrating(contact),
                Err(reason) => {
                    if let Some(c) = analytic_contact_2d(shape_a, pose_a, shape_b, pose_b) {
                        PenetrationStatus::Penetrating(c)
                    } else {
                        PenetrationStatus::Failed(reason)
                    }
                }
            }
        }
        GjkResult2d::Intersecting(None) => {
            if let Some(c) = analytic_contact_2d(shape_a, pose_a, shape_b, pose_b) {
                PenetrationStatus::Penetrating(c)
            } else {
                PenetrationStatus::Failed(EpaFailureReason::DegenerateSimplex)
            }
        }
        GjkResult2d::Failed => PenetrationStatus::Failed(EpaFailureReason::NonFiniteNumericalError),
    }
}

/// Exact 2D shape-to-shape separation distance query (`None` if overlapping or unsupported,
/// except for `HalfSpace` which returns `distance = 0.0` when touching/inside).
#[must_use]
pub fn distance_2d(
    shape_a: &Shape2d,
    pose_a: Pose2d,
    shape_b: &Shape2d,
    pose_b: Pose2d,
) -> Option<DistanceResult2d> {
    if let Shape2d::HalfSpace(hs_b) = shape_b {
        if matches!(
            shape_a,
            Shape2d::HalfSpace(_) | Shape2d::Tilemap(_) | Shape2d::Compound(_)
        ) {
            return None;
        }
        let n = hs_b.world_normal(&pose_b)?;
        let s = shape_a.support_world(pose_a, -n)?;
        let d = crate::dim2::shape::HalfSpace2d::signed_distance_world(pose_b.translation, n, s);
        return if d > 0.0 {
            Some(DistanceResult2d {
                distance: d,
                point_a: s,
                point_b: s - n * d,
                normal: n,
            })
        } else {
            Some(DistanceResult2d {
                distance: 0.0,
                point_a: s,
                point_b: s,
                normal: n,
            })
        };
    }
    if let Shape2d::HalfSpace(_) = shape_a {
        let mut res = distance_2d(shape_b, pose_b, shape_a, pose_a)?;
        std::mem::swap(&mut res.point_a, &mut res.point_b);
        res.normal = -res.normal;
        return Some(res);
    }
    match gjk_2d(shape_a, pose_a, shape_b, pose_b) {
        GjkResult2d::Separated(res) => Some(res),
        GjkResult2d::Intersecting(_) | GjkResult2d::Failed => None,
    }
}
