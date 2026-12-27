//! 3D contact manifold generation (Sutherland–Hodgman face clipping for Box–Box & Box–Triangle,
//! analytic fast paths for curved pairs, and GJK/EPA fallback for convex hulls).

use glam::{Mat3, Vec3};

use crate::contact::{Contact3d, ContactManifold3d, EpaFailureReason, PenetrationStatus};
use crate::dim3::narrowphase::analytic::{analytic_contact_3d, box_vs_box, box_vs_triangle};
use crate::dim3::narrowphase::gjk_epa::gjk_epa_contact_3d;
use crate::dim3::pose::Pose3d;
use crate::dim3::shape::{HalfSpace3d, Shape3d, Triangle3d};
use crate::handle::FeatureId;

/// Computes a full 3D `ContactManifold3d` (up to 4 contacts with `FeatureId`s) for any
/// primitive shape pair.
#[must_use]
pub fn penetration_3d(
    shape_a: &Shape3d,
    pose_a: Pose3d,
    shape_b: &Shape3d,
    pose_b: Pose3d,
) -> PenetrationStatus<ContactManifold3d> {
    // HalfSpace analytic dispatch (explicit pair-order orientation handling).
    if let Shape3d::HalfSpace(hs_b) = shape_b {
        return penetration_vs_half_space_3d(shape_a, pose_a, *hs_b, pose_b);
    }
    if let Shape3d::HalfSpace(hs_a) = shape_a {
        return match penetration_vs_half_space_3d(shape_b, pose_b, *hs_a, pose_a) {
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

    // Static TriMesh dispatch (with internal-edge mitigation).
    if let Shape3d::TriMesh(mesh) = shape_b {
        return mesh.penetration(shape_a, pose_a, pose_b);
    }
    if let Shape3d::TriMesh(mesh) = shape_a {
        return match mesh.penetration(shape_b, pose_b, pose_a) {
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

    // Multi-contact face clipping for Box–Box.
    if let (Shape3d::Box { half_extents: ha }, Shape3d::Box { half_extents: hb }) =
        (shape_a, shape_b)
    {
        return match box_vs_box_manifold(*ha, pose_a, *hb, pose_b) {
            Some(m) => PenetrationStatus::Penetrating(m),
            None => PenetrationStatus::Separated,
        };
    }

    // Multi-contact clipping for Box–Triangle (and symmetric Triangle–Box).
    if let (Shape3d::Box { half_extents }, Shape3d::Triangle(tri)) = (shape_a, shape_b) {
        return match box_vs_triangle_manifold(*half_extents, pose_a, *tri, pose_b) {
            Some(m) => PenetrationStatus::Penetrating(m),
            None => PenetrationStatus::Separated,
        };
    }
    if let (Shape3d::Triangle(tri), Shape3d::Box { half_extents }) = (shape_a, shape_b) {
        return match box_vs_triangle_manifold(*half_extents, pose_b, *tri, pose_a) {
            Some(mut m) => {
                for c in m.as_mut_slice() {
                    c.normal = -c.normal;
                    std::mem::swap(&mut c.feature_a, &mut c.feature_b);
                }
                PenetrationStatus::Penetrating(m)
            }
            None => PenetrationStatus::Separated,
        };
    }

    // Analytic fast paths for Sphere, Capsule, Segment, Triangle pairs.
    if is_analytic_pair_3d(shape_a, shape_b) {
        return match analytic_contact_3d(shape_a, pose_a, shape_b, pose_b) {
            Some(c) => PenetrationStatus::Penetrating(ContactManifold3d::from_single(c)),
            None => PenetrationStatus::Separated,
        };
    }

    // General convex fallback via GJK + EPA.
    match gjk_epa_contact_3d(shape_a, pose_a, shape_b, pose_b) {
        PenetrationStatus::Separated => PenetrationStatus::Separated,
        PenetrationStatus::Penetrating(c) => {
            PenetrationStatus::Penetrating(ContactManifold3d::from_single(c))
        }
        PenetrationStatus::Failed(reason) => PenetrationStatus::Failed(reason),
    }
}

fn penetration_vs_half_space_3d(
    shape_a: &Shape3d,
    pose_a: Pose3d,
    hs_b: HalfSpace3d,
    pose_b: Pose3d,
) -> PenetrationStatus<ContactManifold3d> {
    if matches!(shape_a, Shape3d::Compound(_)) {
        return PenetrationStatus::Failed(EpaFailureReason::InvalidGeometry);
    }
    if matches!(shape_a, Shape3d::HalfSpace(_) | Shape3d::TriMesh(_)) {
        return PenetrationStatus::Separated;
    }
    let Some(n) = hs_b.world_normal(&pose_b) else {
        return PenetrationStatus::Failed(EpaFailureReason::InvalidGeometry);
    };
    let Some(s) = shape_a.support_world(pose_a, -n) else {
        return PenetrationStatus::Separated;
    };
    let d_min = HalfSpace3d::signed_distance_world(pose_b.translation, n, s);
    if d_min <= 0.0 {
        PenetrationStatus::Penetrating(ContactManifold3d::from_single(Contact3d {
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

fn is_analytic_pair_3d(a: &Shape3d, b: &Shape3d) -> bool {
    matches!(
        (a, b),
        (Shape3d::Sphere(_), Shape3d::Sphere(_))
            | (Shape3d::Sphere(_), Shape3d::Box { .. })
            | (Shape3d::Box { .. }, Shape3d::Sphere(_))
            | (Shape3d::Sphere(_), Shape3d::Triangle(_))
            | (Shape3d::Triangle(_), Shape3d::Sphere(_))
            | (Shape3d::Capsule(_), Shape3d::Sphere(_))
            | (Shape3d::Sphere(_), Shape3d::Capsule(_))
            | (Shape3d::Capsule(_), Shape3d::Capsule(_))
            | (Shape3d::Capsule(_), Shape3d::Box { .. })
            | (Shape3d::Box { .. }, Shape3d::Capsule(_))
            | (Shape3d::Capsule(_), Shape3d::Triangle(_))
            | (Shape3d::Triangle(_), Shape3d::Capsule(_))
            | (Shape3d::Segment(_), Shape3d::Capsule(_))
            | (Shape3d::Capsule(_), Shape3d::Segment(_))
    )
}

/// Returns the 4 world-space vertices (CCW) of the face on a box whose outward normal is `face_n`.
fn box_face_quad(pose: Pose3d, he: Vec3, axis_idx: usize, sign: f32) -> ([Vec3; 4], Vec3, Vec3, Vec3) {
    let rot = Mat3::from_quat(pose.rotation);
    let axes = [rot.x_axis, rot.y_axis, rot.z_axis];
    let n = axes[axis_idx] * sign;
    let u_idx = (axis_idx + 1) % 3;
    let v_idx = (axis_idx + 2) % 3;
    let u_axis = axes[u_idx];
    let v_axis = axes[v_idx];
    let u_ext = he[u_idx];
    let v_ext = he[v_idx];

    let center = pose.translation + n * he[axis_idx];
    let verts = [
        center - u_axis * u_ext - v_axis * v_ext,
        center + u_axis * u_ext - v_axis * v_ext,
        center + u_axis * u_ext + v_axis * v_ext,
        center - u_axis * u_ext + v_axis * v_ext,
    ];
    (verts, n, u_axis, v_axis)
}

/// Clips a 3D polygon against half-space `normal · p <= offset` (keeping points inside).
fn clip_poly_plane_3d(poly: &[Vec3], normal: Vec3, offset: f32) -> Vec<Vec3> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 1);
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let da = normal.dot(a) - offset;
        let db = normal.dot(b) - offset;
        let a_in = da <= 1e-5;
        let b_in = db <= 1e-5;

        if a_in {
            out.push(a);
        }
        if a_in != b_in {
            let denom = da - db;
            if denom.abs() > 1e-12 {
                let t = (da / denom).clamp(0.0, 1.0);
                out.push(a + (b - a) * t);
            }
        }
    }
    out
}

/// Box A vs Box B multi-contact manifold via face clipping (up to 4 contacts).
fn box_vs_box_manifold(
    ha: Vec3,
    pose_a: Pose3d,
    hb: Vec3,
    pose_b: Pose3d,
) -> Option<ContactManifold3d> {
    let sat = box_vs_box(ha, pose_a, hb, pose_b)?;
    let ha = ha.abs();
    let hb = hb.abs();

    // Determine whether separating axis is a face axis of A or B.
    let (ref_is_a, ref_axis_idx) = match (sat.feature_a, sat.feature_b) {
        (FeatureId::Face(i), _) => (true, i as usize),
        (_, FeatureId::Face(j)) => (false, j as usize),
        _ => return Some(ContactManifold3d::from_single(sat)),
    };

    let (ref_pose, ref_he, inc_pose, inc_he) = if ref_is_a {
        (pose_a, ha, pose_b, hb)
    } else {
        (pose_b, hb, pose_a, ha)
    };

    let ref_rot = Mat3::from_quat(ref_pose.rotation);
    let ref_axes = [ref_rot.x_axis, ref_rot.y_axis, ref_rot.z_axis];
    // sat.normal points B -> A. Reference outward normal points ref -> inc.
    let target_ref_dir = if ref_is_a { -sat.normal } else { sat.normal };
    let ref_sign = if ref_axes[ref_axis_idx].dot(target_ref_dir) >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let (ref_quad, ref_n, u_axis, v_axis) = box_face_quad(ref_pose, ref_he, ref_axis_idx, ref_sign);

    // Find most anti-parallel face on incident box.
    let inc_rot = Mat3::from_quat(inc_pose.rotation);
    let inc_axes = [inc_rot.x_axis, inc_rot.y_axis, inc_rot.z_axis];
    let mut best_dot = f32::INFINITY;
    let mut inc_axis_idx = 0usize;
    let mut inc_sign = 1.0f32;
    for i in 0..3 {
        let d = inc_axes[i].dot(ref_n);
        if d < best_dot {
            best_dot = d;
            inc_axis_idx = i;
            inc_sign = 1.0;
        }
        if -d < best_dot {
            best_dot = -d;
            inc_axis_idx = i;
            inc_sign = -1.0;
        }
    }
    let (inc_quad, _, _, _) = box_face_quad(inc_pose, inc_he, inc_axis_idx, inc_sign);

    // Clip incident quad against the 4 side planes of the reference face.
    let u_idx = (ref_axis_idx + 1) % 3;
    let v_idx = (ref_axis_idx + 2) % 3;
    let u_ext = ref_he[u_idx];
    let v_ext = ref_he[v_idx];
    let ref_center = ref_pose.translation + ref_n * ref_he[ref_axis_idx];

    let mut poly = inc_quad.to_vec();
    poly = clip_poly_plane_3d(&poly, u_axis, ref_center.dot(u_axis) + u_ext);
    poly = clip_poly_plane_3d(&poly, -u_axis, -ref_center.dot(u_axis) + u_ext);
    poly = clip_poly_plane_3d(&poly, v_axis, ref_center.dot(v_axis) + v_ext);
    poly = clip_poly_plane_3d(&poly, -v_axis, -ref_center.dot(v_axis) + v_ext);

    let ref_plane_offset = ref_n.dot(ref_quad[0]);
    let mut manifold = ContactManifold3d::new();
    for (idx, pt) in poly.into_iter().enumerate() {
        let sep = ref_n.dot(pt) - ref_plane_offset;
        if sep <= 1e-4 {
            let depth = (-sep).max(0.0);
            let (fa, fb) = if ref_is_a {
                (FeatureId::Face(ref_axis_idx as u32), FeatureId::Vertex(idx as u32))
            } else {
                (FeatureId::Vertex(idx as u32), FeatureId::Face(ref_axis_idx as u32))
            };
            manifold.push(Contact3d {
                point: pt,
                normal: sat.normal,
                penetration_depth: depth,
                feature_a: fa,
                feature_b: fb,
            });
        }
    }

    if manifold.is_empty() {
        Some(ContactManifold3d::from_single(sat))
    } else {
        manifold.sort_deterministic();
        Some(manifold)
    }
}

/// Box A vs Triangle B multi-contact manifold via face clipping (up to 4 contacts).
fn box_vs_triangle_manifold(
    ha: Vec3,
    pose_a: Pose3d,
    tri: Triangle3d,
    pose_b: Pose3d,
) -> Option<ContactManifold3d> {
    let sat = box_vs_triangle(ha, pose_a, tri, pose_b)?;
    let ha = ha.abs();
    let (wa, wb, wc) = tri.world_vertices(pose_b);

    // If separating axis is the triangle face normal, clip the box's most anti-parallel face against triangle edges.
    if matches!(sat.feature_b, FeatureId::Face(_)) {
        let tri_n = sat.normal; // points B -> A
        let rot_a = Mat3::from_quat(pose_a.rotation);
        let axes_a = [rot_a.x_axis, rot_a.y_axis, rot_a.z_axis];
        let mut best_dot = f32::INFINITY;
        let mut box_axis = 0usize;
        let mut box_sign = 1.0f32;
        for i in 0..3 {
            let d = axes_a[i].dot(tri_n);
            if d < best_dot {
                best_dot = d;
                box_axis = i;
                box_sign = 1.0;
            }
            if -d < best_dot {
                best_dot = -d;
                box_axis = i;
                box_sign = -1.0;
            }
        }
        let (box_quad, _, _, _) = box_face_quad(pose_a, ha, box_axis, box_sign);
        let mut poly = box_quad.to_vec();

        // Clip against the 3 triangle edge planes pointing outward from the triangle.
        let tri_verts = [wa, wb, wc];
        let tri_geo_n = (wb - wa).cross(wc - wa).normalize_or(tri_n);
        for i in 0..3 {
            let e0 = tri_verts[i];
            let e1 = tri_verts[(i + 1) % 3];
            let edge_out = (e1 - e0).cross(tri_geo_n).normalize_or(Vec3::X);
            poly = clip_poly_plane_3d(&poly, edge_out, edge_out.dot(e0));
        }

        let tri_offset = tri_n.dot(wa);
        let mut manifold = ContactManifold3d::new();
        for (idx, pt) in poly.into_iter().enumerate() {
            let sep = tri_n.dot(pt) - tri_offset;
            if sep <= 1e-4 {
                manifold.push(Contact3d {
                    point: pt,
                    normal: sat.normal,
                    penetration_depth: (-sep).max(0.0),
                    feature_a: FeatureId::Vertex(idx as u32),
                    feature_b: FeatureId::Face(0),
                });
            }
        }
        if !manifold.is_empty() {
            manifold.sort_deterministic();
            return Some(manifold);
        }
    }

    Some(ContactManifold3d::from_single(sat))
}
