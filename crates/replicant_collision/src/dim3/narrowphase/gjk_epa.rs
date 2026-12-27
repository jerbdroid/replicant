//! 3D GJK (exact closest-point distance & intersection) and 3D EPA (penetration)
//! with explicit failure handling and analytic/SAT fallback.

use glam::Vec3;

use crate::contact::{Contact3d, DistanceResult3d, EpaFailureReason, PenetrationStatus};
use crate::dim3::narrowphase::analytic::{analytic_contact_3d, closest_point_on_triangle_3d};
use crate::dim3::pose::Pose3d;
use crate::dim3::shape::Shape3d;
use crate::handle::FeatureId;

const GJK_MAX_ITERS: usize = 48;
const EPA_MAX_ITERS: usize = 64;
const EPA_MAX_VERTS: usize = 64;
const EPA_MAX_FACES: usize = 128;
const EPA_TOLERANCE: f32 = 1e-4;
const EPS: f32 = 1e-6;

/// Minkowski difference support point `p = a - b` retaining original witness points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SupportPoint3d {
    pub p: Vec3,
    pub a: Vec3,
    pub b: Vec3,
}

#[inline]
fn support_3d(
    shape_a: &Shape3d,
    pose_a: Pose3d,
    shape_b: &Shape3d,
    pose_b: Pose3d,
    dir: Vec3,
) -> Option<SupportPoint3d> {
    let d = if dir.length_squared() > 1e-12 {
        dir.normalize()
    } else {
        Vec3::X
    };
    let a = shape_a.support_world(pose_a, d)?;
    let b = shape_b.support_world(pose_b, -d)?;
    let p = a - b;
    if !p.is_finite() {
        return None;
    }
    Some(SupportPoint3d { p, a, b })
}

/// Outcome of 3D GJK query.
#[derive(Debug, Clone, Copy)]
pub enum GjkResult3d {
    /// Shapes overlap; carries an optional 4-vertex tetrahedron enclosing the origin for EPA.
    Intersecting(Option<[SupportPoint3d; 4]>),
    /// Shapes are separated with exact closest witness points.
    Separated(DistanceResult3d),
    /// Non-finite or unsupported shape (e.g., Compound).
    Failed,
}

/// Runs exact 3D GJK distance & intersection.
#[must_use]
pub fn gjk_3d(
    shape_a: &Shape3d,
    pose_a: Pose3d,
    shape_b: &Shape3d,
    pose_b: Pose3d,
) -> GjkResult3d {
    let mut dir = pose_a.translation - pose_b.translation;
    if dir.length_squared() <= 1e-12 {
        dir = Vec3::X;
    }

    let Some(s0) = support_3d(shape_a, pose_a, shape_b, pose_b, dir) else {
        return GjkResult3d::Failed;
    };
    let mut simplex = [s0; 4];
    let mut count = 1usize;

    let mut closest = s0;
    if closest.p.length_squared() <= 1e-12 {
        return GjkResult3d::Intersecting(expand_to_tetrahedron_3d(
            shape_a, pose_a, shape_b, pose_b, &simplex, count,
        ));
    }

    for _ in 0..GJK_MAX_ITERS {
        let search_dir = -closest.p;
        let search_len = search_dir.length();
        if search_len <= 1e-10 {
            return GjkResult3d::Intersecting(expand_to_tetrahedron_3d(
                shape_a, pose_a, shape_b, pose_b, &simplex, count,
            ));
        }
        let search_unit = search_dir / search_len;

        let Some(new_pt) = support_3d(shape_a, pose_a, shape_b, pose_b, search_unit) else {
            return GjkResult3d::Failed;
        };

        // Exact GJK distance termination: new_pt did not advance closer to origin along search_unit.
        let progress = (new_pt.p - closest.p).dot(search_unit);
        if progress <= 1e-6 {
            return GjkResult3d::Separated(make_distance_3d(closest));
        }

        if simplex[..count]
            .iter()
            .any(|s| (new_pt.p - s.p).length_squared() <= 1e-10)
        {
            return GjkResult3d::Separated(make_distance_3d(closest));
        }

        simplex[count] = new_pt;
        count += 1;

        match reduce_closest_3d(&mut simplex, &mut count) {
            Reduce3d::ContainsOrigin => {
                let tet = if count == 4 {
                    Some(simplex)
                } else {
                    expand_to_tetrahedron_3d(shape_a, pose_a, shape_b, pose_b, &simplex, count)
                };
                return GjkResult3d::Intersecting(tet);
            }
            Reduce3d::Closest(cp) => {
                closest = cp;
            }
        }
    }

    GjkResult3d::Separated(make_distance_3d(closest))
}

enum Reduce3d {
    ContainsOrigin,
    Closest(SupportPoint3d),
}

fn reduce_closest_3d(simplex: &mut [SupportPoint3d; 4], count: &mut usize) -> Reduce3d {
    match *count {
        1 => {
            if simplex[0].p.length_squared() <= 1e-12 {
                Reduce3d::ContainsOrigin
            } else {
                Reduce3d::Closest(simplex[0])
            }
        }
        2 => {
            let a = simplex[0];
            let b = simplex[1];
            let ab = b.p - a.p;
            let len_sq = ab.length_squared();
            if len_sq <= 1e-12 {
                *count = 1;
                return Reduce3d::Closest(a);
            }
            let t = (-a.p).dot(ab) / len_sq;
            if t <= 0.0 {
                *count = 1;
                Reduce3d::Closest(a)
            } else if t >= 1.0 {
                simplex[0] = b;
                *count = 1;
                Reduce3d::Closest(b)
            } else {
                let cp = SupportPoint3d {
                    p: a.p.lerp(b.p, t),
                    a: a.a.lerp(b.a, t),
                    b: a.b.lerp(b.b, t),
                };
                if cp.p.length_squared() <= 1e-12 {
                    Reduce3d::ContainsOrigin
                } else {
                    Reduce3d::Closest(cp)
                }
            }
        }
        3 => {
            let s0 = simplex[0];
            let s1 = simplex[1];
            let s2 = simplex[2];
            let (cp_p, feat) = closest_point_on_triangle_3d(Vec3::ZERO, s0.p, s1.p, s2.p);
            let (u, v, w) = barycentric_3d(cp_p, s0.p, s1.p, s2.p);
            let cp = SupportPoint3d {
                p: cp_p,
                a: s0.a * u + s1.a * v + s2.a * w,
                b: s0.b * u + s1.b * v + s2.b * w,
            };
            match feat {
                FeatureId::Vertex(0) => {
                    simplex[0] = s0;
                    *count = 1;
                }
                FeatureId::Vertex(1) => {
                    simplex[0] = s1;
                    *count = 1;
                }
                FeatureId::Vertex(2) => {
                    simplex[0] = s2;
                    *count = 1;
                }
                FeatureId::Edge(0) => {
                    simplex[0] = s0;
                    simplex[1] = s1;
                    *count = 2;
                }
                FeatureId::Edge(1) => {
                    simplex[0] = s1;
                    simplex[1] = s2;
                    *count = 2;
                }
                FeatureId::Edge(2) => {
                    simplex[0] = s0;
                    simplex[1] = s2;
                    *count = 2;
                }
                _ => {}
            }
            if cp.p.length_squared() <= 1e-12 {
                Reduce3d::ContainsOrigin
            } else {
                Reduce3d::Closest(cp)
            }
        }
        4 => {
            let s0 = simplex[0];
            let s1 = simplex[1];
            let s2 = simplex[2];
            let s3 = simplex[3];

            // Test each of the 4 faces of the tetrahedron; if origin is strictly outside none,
            // it is enclosed by the tetrahedron.
            let faces: [(usize, usize, usize, usize); 4] = [
                (0, 1, 2, 3),
                (0, 2, 3, 1),
                (0, 3, 1, 2),
                (1, 3, 2, 0),
            ];
            let pts = [s0, s1, s2, s3];

            let mut any_outside = false;
            let mut best_dist_sq = f32::INFINITY;
            let mut best_face = [s0, s1, s2];
            let mut best_cp = s0;
            let mut best_feat = FeatureId::Face(0);

            for &(i0, i1, i2, opp) in &faces {
                let a = pts[i0];
                let b = pts[i1];
                let c = pts[i2];
                let d = pts[opp];
                let mut n = (b.p - a.p).cross(c.p - a.p);
                // Orient n outward (away from opposite vertex d).
                if n.dot(d.p - a.p) > 0.0 {
                    n = -n;
                }
                if n.dot(-a.p) > 1e-9 {
                    any_outside = true;
                    let (cp_p, feat) = closest_point_on_triangle_3d(Vec3::ZERO, a.p, b.p, c.p);
                    let d_sq = cp_p.length_squared();
                    if d_sq < best_dist_sq {
                        best_dist_sq = d_sq;
                        let (u, v, w) = barycentric_3d(cp_p, a.p, b.p, c.p);
                        best_cp = SupportPoint3d {
                            p: cp_p,
                            a: a.a * u + b.a * v + c.a * w,
                            b: a.b * u + b.b * v + c.b * w,
                        };
                        best_face = [a, b, c];
                        best_feat = feat;
                    }
                }
            }

            if !any_outside {
                return Reduce3d::ContainsOrigin;
            }

            // Reduce to the closest sub-feature of the closest exterior face.
            match best_feat {
                FeatureId::Vertex(0) => {
                    simplex[0] = best_face[0];
                    *count = 1;
                }
                FeatureId::Vertex(1) => {
                    simplex[0] = best_face[1];
                    *count = 1;
                }
                FeatureId::Vertex(2) => {
                    simplex[0] = best_face[2];
                    *count = 1;
                }
                FeatureId::Edge(0) => {
                    simplex[0] = best_face[0];
                    simplex[1] = best_face[1];
                    *count = 2;
                }
                FeatureId::Edge(1) => {
                    simplex[0] = best_face[1];
                    simplex[1] = best_face[2];
                    *count = 2;
                }
                FeatureId::Edge(2) => {
                    simplex[0] = best_face[0];
                    simplex[1] = best_face[2];
                    *count = 2;
                }
                _ => {
                    simplex[0] = best_face[0];
                    simplex[1] = best_face[1];
                    simplex[2] = best_face[2];
                    *count = 3;
                }
            }

            if best_dist_sq <= 1e-12 {
                Reduce3d::ContainsOrigin
            } else {
                Reduce3d::Closest(best_cp)
            }
        }
        _ => unreachable!(),
    }
}

fn barycentric_3d(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (f32, f32, f32) {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let d00 = v0.dot(v0);
    let d01 = v0.dot(v1);
    let d11 = v1.dot(v1);
    let d20 = v2.dot(v0);
    let d21 = v2.dot(v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() <= 1e-12 {
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    let u = 1.0 - v - w;
    (u, v, w)
}

fn make_distance_3d(cp: SupportPoint3d) -> DistanceResult3d {
    let dist = cp.p.length();
    let normal = if dist > 1e-12 {
        cp.p / dist
    } else {
        Vec3::Y
    };
    DistanceResult3d {
        distance: dist,
        point_a: cp.a,
        point_b: cp.b,
        normal,
    }
}

fn expand_to_tetrahedron_3d(
    shape_a: &Shape3d,
    pose_a: Pose3d,
    shape_b: &Shape3d,
    pose_b: Pose3d,
    simplex: &[SupportPoint3d; 4],
    count: usize,
) -> Option<[SupportPoint3d; 4]> {
    let mut pts = [simplex[0]; 4];
    let mut n = count;
    let basis = [
        Vec3::X,
        Vec3::Y,
        Vec3::Z,
        -Vec3::X,
        -Vec3::Y,
        -Vec3::Z,
    ];

    if n == 1 {
        for &d in &basis {
            let s = support_3d(shape_a, pose_a, shape_b, pose_b, d)?;
            if (s.p - pts[0].p).length_squared() > 1e-8 {
                pts[1] = s;
                n = 2;
                break;
            }
        }
    }
    if n == 2 {
        let ab = pts[1].p - pts[0].p;
        for &d in &basis {
            let perp = ab.cross(d);
            if perp.length_squared() <= 1e-8 {
                continue;
            }
            for &try_d in &[perp, -perp] {
                let s = support_3d(shape_a, pose_a, shape_b, pose_b, try_d)?;
                if ab.cross(s.p - pts[0].p).length_squared() > 1e-8 {
                    pts[2] = s;
                    n = 3;
                    break;
                }
            }
            if n == 3 {
                break;
            }
        }
    }
    if n == 3 {
        let normal = (pts[1].p - pts[0].p).cross(pts[2].p - pts[0].p);
        for &try_d in &[normal, -normal, Vec3::Y, -Vec3::Y, Vec3::X, Vec3::Z] {
            let s = support_3d(shape_a, pose_a, shape_b, pose_b, try_d)?;
            let vol = (pts[1].p - pts[0].p)
                .cross(pts[2].p - pts[0].p)
                .dot(s.p - pts[0].p);
            if vol.abs() > 1e-8 {
                pts[3] = s;
                n = 4;
                break;
            }
        }
    }
    if n == 4 { Some(pts) } else { None }
}

#[derive(Debug, Clone, Copy)]
struct EpaFace {
    idx: [usize; 3],
    normal: Vec3,
    dist: f32,
}

fn make_epa_face(verts: &[SupportPoint3d], i0: usize, i1: usize, i2: usize) -> Result<EpaFace, EpaFailureReason> {
    let a = verts[i0].p;
    let b = verts[i1].p;
    let c = verts[i2].p;
    let raw_n = (b - a).cross(c - a);
    let len_sq = raw_n.length_squared();
    if !len_sq.is_finite() {
        return Err(EpaFailureReason::NonFiniteNumericalError);
    }
    if len_sq <= 1e-12 {
        return Err(EpaFailureReason::CoplanarOrCollinear);
    }
    let mut normal = raw_n / len_sq.sqrt();
    let mut dist = normal.dot(a);
    let mut idx = [i0, i1, i2];
    if dist < 0.0 {
        normal = -normal;
        dist = -dist;
        idx.swap(1, 2);
    }
    Ok(EpaFace { idx, normal, dist })
}

/// 3D EPA extracting penetration contact from a GJK tetrahedron.
#[must_use]
pub fn epa_3d(
    shape_a: &Shape3d,
    pose_a: Pose3d,
    shape_b: &Shape3d,
    pose_b: Pose3d,
    simplex: [SupportPoint3d; 4],
) -> Result<Contact3d, EpaFailureReason> {
    let vol = (simplex[1].p - simplex[0].p)
        .cross(simplex[2].p - simplex[0].p)
        .dot(simplex[3].p - simplex[0].p);
    if !vol.is_finite() {
        return Err(EpaFailureReason::NonFiniteNumericalError);
    }
    if vol.abs() <= 1e-9 {
        return Err(EpaFailureReason::DegenerateSimplex);
    }

    let mut verts = Vec::with_capacity(EPA_MAX_VERTS);
    verts.extend_from_slice(&simplex);

    let mut faces = Vec::with_capacity(EPA_MAX_FACES);
    for &(i0, i1, i2) in &[(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)] {
        faces.push(make_epa_face(&verts, i0, i1, i2)?);
    }

    for _ in 0..EPA_MAX_ITERS {
        let mut best_idx = 0usize;
        let mut best_dist = f32::INFINITY;
        for (i, f) in faces.iter().enumerate() {
            if f.dist < best_dist {
                best_dist = f.dist;
                best_idx = i;
            }
        }

        let best_face = faces[best_idx];
        let Some(new_pt) = support_3d(shape_a, pose_a, shape_b, pose_b, best_face.normal) else {
            return Err(EpaFailureReason::NonFiniteNumericalError);
        };

        let support_dist = new_pt.p.dot(best_face.normal);
        if !support_dist.is_finite() {
            return Err(EpaFailureReason::NonFiniteNumericalError);
        }

        if support_dist - best_face.dist < EPA_TOLERANCE {
            let s0 = verts[best_face.idx[0]];
            let s1 = verts[best_face.idx[1]];
            let s2 = verts[best_face.idx[2]];
            let proj = best_face.normal * best_face.dist;
            let (u, v, w) = barycentric_3d(proj, s0.p, s1.p, s2.p);
            let pt_a = s0.a * u + s1.a * v + s2.a * w;
            let pt_b = s0.b * u + s1.b * v + s2.b * w;
            return Ok(Contact3d {
                point: (pt_a + pt_b) * 0.5,
                normal: -best_face.normal,
                penetration_depth: best_face.dist.max(0.0),
                feature_a: FeatureId::Unknown,
                feature_b: FeatureId::Unknown,
            });
        }

        for &vi in &best_face.idx {
            if (new_pt.p - verts[vi].p).length_squared() <= EPS * EPS {
                return Err(EpaFailureReason::DuplicateSupportPoint);
            }
        }

        if verts.len() >= EPA_MAX_VERTS {
            return Err(EpaFailureReason::PolytopeCapacityExceeded);
        }
        let new_v_idx = verts.len();
        verts.push(new_pt);

        let mut horizon: Vec<(usize, usize)> = Vec::new();
        let mut kept_faces: Vec<EpaFace> = Vec::with_capacity(faces.len());

        for f in faces {
            let v0 = verts[f.idx[0]].p;
            if f.normal.dot(new_pt.p - v0) > 1e-6 {
                let edges = [
                    (f.idx[0], f.idx[1]),
                    (f.idx[1], f.idx[2]),
                    (f.idx[2], f.idx[0]),
                ];
                for &(e0, e1) in &edges {
                    if let Some(pos) = horizon.iter().position(|&(a, b)| a == e1 && b == e0) {
                        horizon.swap_remove(pos);
                    } else {
                        horizon.push((e0, e1));
                    }
                }
            } else {
                kept_faces.push(f);
            }
        }

        if horizon.is_empty() {
            return Err(EpaFailureReason::CoplanarOrCollinear);
        }
        if kept_faces.len() + horizon.len() > EPA_MAX_FACES {
            return Err(EpaFailureReason::PolytopeCapacityExceeded);
        }

        for (e0, e1) in horizon {
            kept_faces.push(make_epa_face(&verts, e0, e1, new_v_idx)?);
        }
        faces = kept_faces;
    }

    Err(EpaFailureReason::IterationLimitReached)
}

/// High-level 3D GJK + EPA penetration query with analytic/SAT fallback on EPA failure.
#[must_use]
pub fn gjk_epa_contact_3d(
    shape_a: &Shape3d,
    pose_a: Pose3d,
    shape_b: &Shape3d,
    pose_b: Pose3d,
) -> PenetrationStatus<Contact3d> {
    match gjk_3d(shape_a, pose_a, shape_b, pose_b) {
        GjkResult3d::Separated(_) => PenetrationStatus::Separated,
        GjkResult3d::Intersecting(Some(simplex)) => {
            match epa_3d(shape_a, pose_a, shape_b, pose_b, simplex) {
                Ok(contact) => PenetrationStatus::Penetrating(contact),
                Err(reason) => {
                    if let Some(c) = analytic_contact_3d(shape_a, pose_a, shape_b, pose_b) {
                        PenetrationStatus::Penetrating(c)
                    } else {
                        PenetrationStatus::Failed(reason)
                    }
                }
            }
        }
        GjkResult3d::Intersecting(None) => {
            if let Some(c) = analytic_contact_3d(shape_a, pose_a, shape_b, pose_b) {
                PenetrationStatus::Penetrating(c)
            } else {
                PenetrationStatus::Failed(EpaFailureReason::DegenerateSimplex)
            }
        }
        GjkResult3d::Failed => PenetrationStatus::Failed(EpaFailureReason::NonFiniteNumericalError),
    }
}

/// Exact 3D shape-to-shape separation distance query (`None` if overlapping or unsupported,
/// except for `HalfSpace` which returns `distance = 0.0` when touching/inside).
#[must_use]
pub fn distance_3d(
    shape_a: &Shape3d,
    pose_a: Pose3d,
    shape_b: &Shape3d,
    pose_b: Pose3d,
) -> Option<DistanceResult3d> {
    if let Shape3d::HalfSpace(hs_b) = shape_b {
        if matches!(
            shape_a,
            Shape3d::HalfSpace(_) | Shape3d::TriMesh(_) | Shape3d::Compound(_)
        ) {
            return None;
        }
        let n = hs_b.world_normal(&pose_b)?;
        let s = shape_a.support_world(pose_a, -n)?;
        let d = crate::dim3::shape::HalfSpace3d::signed_distance_world(pose_b.translation, n, s);
        return if d > 0.0 {
            Some(DistanceResult3d {
                distance: d,
                point_a: s,
                point_b: s - n * d,
                normal: n,
            })
        } else {
            Some(DistanceResult3d {
                distance: 0.0,
                point_a: s,
                point_b: s,
                normal: n,
            })
        };
    }
    if let Shape3d::HalfSpace(_) = shape_a {
        let mut res = distance_3d(shape_b, pose_b, shape_a, pose_a)?;
        std::mem::swap(&mut res.point_a, &mut res.point_b);
        res.normal = -res.normal;
        return Some(res);
    }
    match gjk_3d(shape_a, pose_a, shape_b, pose_b) {
        GjkResult3d::Separated(res) => Some(res),
        GjkResult3d::Intersecting(_) | GjkResult3d::Failed => None,
    }
}
