//! 2D contact manifold generation (Sutherland–Hodgman edge clipping + feature IDs).

use glam::Vec2;

use crate::contact::{Contact2d, ContactManifold2d, EpaFailureReason, PenetrationStatus};
use crate::dim2::narrowphase::analytic::analytic_contact_2d;
use crate::dim2::narrowphase::gjk_epa::gjk_epa_contact_2d;
use crate::dim2::pose::Pose2d;
use crate::dim2::shape::{ConvexPolygon2d, HalfSpace2d, Shape2d};
use crate::handle::FeatureId;

/// Computes a full 2D `ContactManifold2d` (up to 4 contacts with `FeatureId`s) for any
/// primitive shape pair.
///
/// Uses analytic polygon/box edge clipping for multi-contact stability on flat faces and
/// corners, analytic fast paths for curved pairs, and GJK/EPA as general convex fallback.
#[must_use]
pub fn penetration_2d(
    shape_a: &Shape2d,
    pose_a: Pose2d,
    shape_b: &Shape2d,
    pose_b: Pose2d,
) -> PenetrationStatus<ContactManifold2d> {
    // HalfSpace analytic dispatch (explicit pair-order orientation handling).
    if let Shape2d::HalfSpace(hs_b) = shape_b {
        return penetration_vs_half_space_2d(shape_a, pose_a, *hs_b, pose_b);
    }
    if let Shape2d::HalfSpace(hs_a) = shape_a {
        return match penetration_vs_half_space_2d(shape_b, pose_b, *hs_a, pose_a) {
            PenetrationStatus::Penetrating(mut m) => {
                for c in m.as_mut_slice() {
                    c.normal = -c.normal;
                    std::mem::swap(&mut c.feature_a, &mut c.feature_b);
                }
                PenetrationStatus::Penetrating(m)
            }
            other => other,
        };
    }

    // Tilemap static world geometry dispatch.
    if let Shape2d::Tilemap(tm) = shape_b {
        return tm.penetration(shape_a, pose_a, pose_b);
    }
    if let Shape2d::Tilemap(tm) = shape_a {
        return match tm.penetration(shape_b, pose_b, pose_a) {
            PenetrationStatus::Penetrating(mut m) => {
                for c in m.as_mut_slice() {
                    c.normal = -c.normal;
                    std::mem::swap(&mut c.feature_a, &mut c.feature_b);
                }
                PenetrationStatus::Penetrating(m)
            }
            other => other,
        };
    }

    // Polygon/Box multi-contact manifold clipping path.
    match (shape_a, shape_b) {
        (Shape2d::Box { half_extents: ha }, Shape2d::Box { half_extents: hb }) => {
            let pa = box_poly(*ha);
            let pb = box_poly(*hb);
            return match clip_polygons_manifold_2d(&pa, pose_a, &pb, pose_b) {
                Some(m) => PenetrationStatus::Penetrating(m),
                None => PenetrationStatus::Separated,
            };
        }
        (Shape2d::ConvexPolygon(pa), Shape2d::ConvexPolygon(pb)) => {
            return match clip_polygons_manifold_2d(pa, pose_a, pb, pose_b) {
                Some(m) => PenetrationStatus::Penetrating(m),
                None => PenetrationStatus::Separated,
            };
        }
        (Shape2d::ConvexPolygon(pa), Shape2d::Box { half_extents: hb }) => {
            let pb = box_poly(*hb);
            return match clip_polygons_manifold_2d(pa, pose_a, &pb, pose_b) {
                Some(m) => PenetrationStatus::Penetrating(m),
                None => PenetrationStatus::Separated,
            };
        }
        (Shape2d::Box { half_extents: ha }, Shape2d::ConvexPolygon(pb)) => {
            let pa = box_poly(*ha);
            return match clip_polygons_manifold_2d(&pa, pose_a, pb, pose_b) {
                Some(m) => PenetrationStatus::Penetrating(m),
                None => PenetrationStatus::Separated,
            };
        }
        _ => {}
    }

    // Analytic fast paths for curved/segment pairs.
    if is_analytic_pair_2d(shape_a, shape_b) {
        return match analytic_contact_2d(shape_a, pose_a, shape_b, pose_b) {
            Some(c) => PenetrationStatus::Penetrating(ContactManifold2d::from_single(c)),
            None => PenetrationStatus::Separated,
        };
    }

    // General convex fallback via GJK + EPA.
    match gjk_epa_contact_2d(shape_a, pose_a, shape_b, pose_b) {
        PenetrationStatus::Separated => PenetrationStatus::Separated,
        PenetrationStatus::Penetrating(c) => {
            PenetrationStatus::Penetrating(ContactManifold2d::from_single(c))
        }
        PenetrationStatus::Failed(reason) => PenetrationStatus::Failed(reason),
    }
}

fn penetration_vs_half_space_2d(
    shape_a: &Shape2d,
    pose_a: Pose2d,
    hs_b: HalfSpace2d,
    pose_b: Pose2d,
) -> PenetrationStatus<ContactManifold2d> {
    if matches!(shape_a, Shape2d::Compound(_)) {
        return PenetrationStatus::Failed(EpaFailureReason::InvalidGeometry);
    }
    if matches!(shape_a, Shape2d::HalfSpace(_) | Shape2d::Tilemap(_)) {
        return PenetrationStatus::Separated;
    }
    let Some(n) = hs_b.world_normal(&pose_b) else {
        return PenetrationStatus::Failed(EpaFailureReason::InvalidGeometry);
    };
    let Some(s) = shape_a.support_world(pose_a, -n) else {
        return PenetrationStatus::Separated;
    };
    let d_min = HalfSpace2d::signed_distance_world(pose_b.translation, n, s);
    if d_min <= 0.0 {
        PenetrationStatus::Penetrating(ContactManifold2d::from_single(Contact2d {
            point: s,
            normal: n,
            penetration_depth: -d_min,
            feature_a: FeatureId::Vertex(0),
            feature_b: FeatureId::Face(0),
        }))
    } else {
        PenetrationStatus::Separated
    }
}

fn is_analytic_pair_2d(a: &Shape2d, b: &Shape2d) -> bool {
    !matches!(a, Shape2d::Compound(_))
        && !matches!(b, Shape2d::Compound(_))
        && !matches!(
            (a, b),
            (Shape2d::Segment(_), Shape2d::Segment(_))
                | (Shape2d::Segment(_), Shape2d::Box { .. })
                | (Shape2d::Box { .. }, Shape2d::Segment(_))
                | (Shape2d::Segment(_), Shape2d::ConvexPolygon(_))
                | (Shape2d::ConvexPolygon(_), Shape2d::Segment(_))
                | (Shape2d::Capsule(_), Shape2d::ConvexPolygon(_))
                | (Shape2d::ConvexPolygon(_), Shape2d::Capsule(_))
        )
}

fn box_poly(he: Vec2) -> ConvexPolygon2d {
    let he = he.abs();
    ConvexPolygon2d::from_ccw_vertices(vec![
        Vec2::new(-he.x, -he.y),
        Vec2::new(he.x, -he.y),
        Vec2::new(he.x, he.y),
        Vec2::new(-he.x, he.y),
    ])
    .expect("valid box")
}

/// 2D SAT + Sutherland–Hodgman edge clipping producing up to 2 contacts per edge pair.
fn clip_polygons_manifold_2d(
    a: &ConvexPolygon2d,
    pose_a: Pose2d,
    b: &ConvexPolygon2d,
    pose_b: Pose2d,
) -> Option<ContactManifold2d> {
    let (sep_a, edge_a) = find_max_separation(a, pose_a, b, pose_b);
    if sep_a > 0.0 {
        return None;
    }
    let (sep_b, edge_b) = find_max_separation(b, pose_b, a, pose_a);
    if sep_b > 0.0 {
        return None;
    }

    // Small bias for coherence/determinism.
    let ref_is_a = sep_a >= sep_b - 1e-4;
    let (ref_poly, ref_pose, ref_edge, inc_poly, inc_pose) = if ref_is_a {
        (a, pose_a, edge_a, b, pose_b)
    } else {
        (b, pose_b, edge_b, a, pose_a)
    };

    let ref_n = ref_pose.rotate_vec(ref_poly.normals()[ref_edge]);
    let ref_v1 = ref_pose.transform_point(ref_poly.vertices()[ref_edge]);
    let ref_v2 =
        ref_pose.transform_point(ref_poly.vertices()[(ref_edge + 1) % ref_poly.vertices().len()]);

    // Find incident edge on inc_poly most anti-parallel to ref_n.
    let mut best_dot = f32::INFINITY;
    let mut inc_edge = 0usize;
    for (i, &n) in inc_poly.normals().iter().enumerate() {
        let wn = inc_pose.rotate_vec(n);
        let d = wn.dot(ref_n);
        if d < best_dot {
            best_dot = d;
            inc_edge = i;
        }
    }

    let inc_n_verts = inc_poly.vertices().len();
    let inc_i1 = inc_edge;
    let inc_i2 = (inc_edge + 1) % inc_n_verts;
    let inc_v1 = inc_pose.transform_point(inc_poly.vertices()[inc_i1]);
    let inc_v2 = inc_pose.transform_point(inc_poly.vertices()[inc_i2]);

    // Clip incident segment against side planes of reference edge.
    let side_tangent = (ref_v2 - ref_v1).normalize_or(Vec2::X);
    let mut seg = [
        (inc_v1, FeatureId::Vertex(inc_i1 as u32)),
        (inc_v2, FeatureId::Vertex(inc_i2 as u32)),
    ];

    // Clip against side plane 1: (p - ref_v1) · side_tangent >= 0
    seg = clip_segment_2d(seg, side_tangent, ref_v1.dot(side_tangent), FeatureId::Edge(ref_edge as u32))?;
    // Clip against side plane 2: (p - ref_v2) · (-side_tangent) >= 0
    seg = clip_segment_2d(seg, -side_tangent, -ref_v2.dot(side_tangent), FeatureId::Edge(ref_edge as u32))?;

    let ref_offset = ref_n.dot(ref_v1);
    // Normal convention: points B -> A.
    // ref_n points outward from ref_poly toward inc_poly.
    let contact_normal = if ref_is_a { -ref_n } else { ref_n };

    let mut manifold = ContactManifold2d::new();
    for (pt, inc_feat) in seg {
        let separation = ref_n.dot(pt) - ref_offset;
        if separation <= 1e-4 {
            let depth = (-separation).max(0.0);
            let (feature_a, feature_b) = if ref_is_a {
                (FeatureId::Edge(ref_edge as u32), inc_feat)
            } else {
                (inc_feat, FeatureId::Edge(ref_edge as u32))
            };
            manifold.push(Contact2d {
                point: pt,
                normal: contact_normal,
                penetration_depth: depth,
                feature_a,
                feature_b,
            });
        }
    }

    if manifold.is_empty() {
        return None;
    }
    manifold.sort_deterministic();
    Some(manifold)
}

fn find_max_separation(
    ref_poly: &ConvexPolygon2d,
    ref_pose: Pose2d,
    inc_poly: &ConvexPolygon2d,
    inc_pose: Pose2d,
) -> (f32, usize) {
    let mut best_sep = f32::NEG_INFINITY;
    let mut best_edge = 0usize;
    for i in 0..ref_poly.vertices().len() {
        let wn = ref_pose.rotate_vec(ref_poly.normals()[i]);
        let wv = ref_pose.transform_point(ref_poly.vertices()[i]);
        let local_neg = inc_pose.inverse_rotate_vec(-wn);
        let (_, inc_v) = inc_poly.support_local(local_neg);
        let inc_w = inc_pose.transform_point(inc_v);
        let sep = (inc_w - wv).dot(wn);
        if sep > best_sep {
            best_sep = sep;
            best_edge = i;
        }
    }
    (best_sep, best_edge)
}

fn clip_segment_2d(
    seg: [(Vec2, FeatureId); 2],
    normal: Vec2,
    offset: f32,
    clip_feat: FeatureId,
) -> Option<[(Vec2, FeatureId); 2]> {
    let d0 = normal.dot(seg[0].0) - offset;
    let d1 = normal.dot(seg[1].0) - offset;
    let mut out = Vec::with_capacity(2);

    if d0 >= 0.0 {
        out.push(seg[0]);
    }
    if d1 >= 0.0 {
        out.push(seg[1]);
    }
    if d0 * d1 < 0.0 {
        let alpha = d0 / (d0 - d1);
        let pt = seg[0].0 + (seg[1].0 - seg[0].0) * alpha;
        out.push((pt, clip_feat));
    }

    if out.len() == 2 {
        Some([out[0], out[1]])
    } else if out.len() == 1 {
        Some([out[0], out[0]])
    } else {
        None
    }
}
