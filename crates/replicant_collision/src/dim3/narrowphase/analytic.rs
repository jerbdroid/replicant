//! 3D analytic fast-path narrowphase tests.
//!
//! Convention: all contact normals point **from B toward A** (the separation direction for A),
//! and `penetration_depth >= 0.0`.

use glam::{Mat3, Vec3};

use crate::contact::{ClosestPoint3d, Contact3d};
use crate::dim3::pose::{Aabb3d, Pose3d, Ray3d};
use crate::dim3::shape::{Capsule3d, HalfSpace3d, Segment3d, Shape3d, Sphere3d, Triangle3d};
use crate::handle::FeatureId;

const EPS: f32 = 1e-6;

/// Shape-level 3D raycast hit (without collider handle or surface tag).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalRayHit3d {
    /// World-space distance along the normalized ray (`>= 0.0`).
    pub distance: f32,
    pub point: Vec3,
    pub normal: Vec3,
    pub feature: FeatureId,
}

// ============================================================================
// Segment & Triangle Helpers
// ============================================================================

/// Closest point on 3D segment `[a, b]` to `p`. Returns `(closest_point, t_in_0_1)`.
#[inline]
#[must_use]
pub fn closest_point_on_segment_3d(p: Vec3, a: Vec3, b: Vec3) -> (Vec3, f32) {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-12 {
        return (a, 0.0);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    (a + ab * t, t)
}

/// Closest points between two 3D segments `[a0, a1]` and `[b0, b1]`.
/// Returns `(point_on_a, point_on_b, s, t)`.
#[must_use]
pub fn closest_points_segment_segment_3d(
    a0: Vec3,
    a1: Vec3,
    b0: Vec3,
    b1: Vec3,
) -> (Vec3, Vec3, f32, f32) {
    let d1 = a1 - a0;
    let d2 = b1 - b0;
    let r = a0 - b0;
    let a = d1.length_squared();
    let e = d2.length_squared();
    let f = d2.dot(r);

    let (s, t) = if a <= 1e-12 && e <= 1e-12 {
        (0.0, 0.0)
    } else if a <= 1e-12 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-12 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-12 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };

    (a0 + d1 * s, b0 + d2 * t, s, t)
}

/// Exact Voronoi-region closest point on triangle `(a, b, c)` to `p` (Christer Ericson).
/// Returns `(closest_point, feature_id)`.
#[must_use]
pub fn closest_point_on_triangle_3d(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, FeatureId) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, FeatureId::Vertex(0));
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, FeatureId::Vertex(1));
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, FeatureId::Edge(0));
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, FeatureId::Vertex(2));
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, FeatureId::Edge(2));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, FeatureId::Edge(1));
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (a + ab * v + ac * w, FeatureId::Face(0))
}

// ============================================================================
// Point-Shape Queries
// ============================================================================

/// Computes the closest point on a 3D primitive shape to `point`.
#[must_use]
pub fn closest_point_shape_3d(shape: &Shape3d, pose: Pose3d, point: Vec3) -> Option<ClosestPoint3d> {
    let local_p = pose.inverse_transform_point(point);
    match shape {
        Shape3d::Sphere(s) => {
            let r = s.radius.max(0.0);
            let dist_sq = local_p.length_squared();
            if dist_sq <= r * r {
                Some(ClosestPoint3d {
                    point,
                    distance: 0.0,
                    is_inside: true,
                    feature: FeatureId::Face(0),
                })
            } else {
                let dist = dist_sq.sqrt();
                let clamped = local_p * (r / dist);
                Some(ClosestPoint3d {
                    point: pose.transform_point(clamped),
                    distance: dist - r,
                    is_inside: false,
                    feature: FeatureId::Face(0),
                })
            }
        }
        Shape3d::Box { half_extents } => {
            let he = half_extents.abs();
            let clamped = local_p.clamp(-he, he);
            let is_inside =
                local_p.x.abs() <= he.x && local_p.y.abs() <= he.y && local_p.z.abs() <= he.z;
            let distance = if is_inside {
                0.0
            } else {
                (local_p - clamped).length()
            };
            Some(ClosestPoint3d {
                point: pose.transform_point(clamped),
                distance,
                is_inside,
                feature: FeatureId::Face(0),
            })
        }
        Shape3d::Capsule(cap) => {
            let a = Vec3::new(0.0, -cap.half_height, 0.0);
            let b = Vec3::new(0.0, cap.half_height, 0.0);
            let (seg_pt, t) = closest_point_on_segment_3d(local_p, a, b);
            let diff = local_p - seg_pt;
            let dist_sq = diff.length_squared();
            let r = cap.radius.max(0.0);
            let feature = if t <= 0.0 {
                FeatureId::Vertex(0)
            } else if t >= 1.0 {
                FeatureId::Vertex(1)
            } else {
                FeatureId::Edge(0)
            };
            if dist_sq <= r * r {
                Some(ClosestPoint3d {
                    point,
                    distance: 0.0,
                    is_inside: true,
                    feature,
                })
            } else {
                let dist = dist_sq.sqrt();
                let local_closest = seg_pt + diff * (r / dist);
                Some(ClosestPoint3d {
                    point: pose.transform_point(local_closest),
                    distance: dist - r,
                    is_inside: false,
                    feature,
                })
            }
        }
        Shape3d::Segment(seg) => {
            let (local_closest, t) = closest_point_on_segment_3d(local_p, seg.a, seg.b);
            let dist = (local_p - local_closest).length();
            let feature = if t <= 0.0 {
                FeatureId::Vertex(0)
            } else if t >= 1.0 {
                FeatureId::Vertex(1)
            } else {
                FeatureId::Edge(0)
            };
            Some(ClosestPoint3d {
                point: pose.transform_point(local_closest),
                distance: dist,
                is_inside: dist <= EPS,
                feature,
            })
        }
        Shape3d::Triangle(tri) => {
            let (local_closest, feature) =
                closest_point_on_triangle_3d(local_p, tri.a, tri.b, tri.c);
            let dist = (local_p - local_closest).length();
            Some(ClosestPoint3d {
                point: pose.transform_point(local_closest),
                distance: dist,
                is_inside: dist <= EPS,
                feature,
            })
        }
        Shape3d::TriMesh(mesh) => mesh.closest_point(pose, point),
        Shape3d::HalfSpace(hs) => {
            let n = hs.world_normal(&pose)?;
            let d = HalfSpace3d::signed_distance_world(pose.translation, n, point);
            if d <= 0.0 {
                Some(ClosestPoint3d {
                    point,
                    distance: 0.0,
                    is_inside: true,
                    feature: FeatureId::Face(0),
                })
            } else {
                Some(ClosestPoint3d {
                    point: point - n * d,
                    distance: d,
                    is_inside: false,
                    feature: FeatureId::Face(0),
                })
            }
        }
        Shape3d::ConvexHull(_) | Shape3d::Compound(_) => None,
    }
}

/// Returns `true` if the 3D AABB overlaps the infinite half-space at `pose`.
#[inline]
#[must_use]
pub fn half_space_overlaps_aabb_3d(hs: HalfSpace3d, pose: Pose3d, aabb: Aabb3d) -> bool {
    let Some(n) = hs.world_normal(&pose) else {
        return false;
    };
    let p_min = Vec3::new(
        if n.x >= 0.0 { aabb.min.x } else { aabb.max.x },
        if n.y >= 0.0 { aabb.min.y } else { aabb.max.y },
        if n.z >= 0.0 { aabb.min.z } else { aabb.max.z },
    );
    HalfSpace3d::signed_distance_world(pose.translation, n, p_min) <= 0.0
}

/// Returns `true` if `point` lies inside or on the boundary of `shape`.
#[inline]
#[must_use]
pub fn contains_point_shape_3d(shape: &Shape3d, pose: Pose3d, point: Vec3) -> bool {
    closest_point_shape_3d(shape, pose, point).is_some_and(|cp| cp.is_inside)
}

// ============================================================================
// Ray-Shape Analytic Tests
// ============================================================================

/// Analytic raycast against a 3D primitive shape.
#[must_use]
pub fn raycast_shape_3d(
    shape: &Shape3d,
    pose: Pose3d,
    ray: Ray3d,
    max_dist: f32,
) -> Option<LocalRayHit3d> {
    if max_dist < 0.0 || !max_dist.is_finite() {
        return None;
    }
    let local_origin = pose.inverse_transform_point(ray.origin);
    let local_dir = pose.inverse_rotate_vec(ray.dir());
    let local_ray = Ray3d::new_unchecked(local_origin, local_dir);

    let local_hit = match shape {
        Shape3d::Sphere(s) => raycast_sphere_local(s.radius.max(0.0), local_ray, max_dist)?,
        Shape3d::Box { half_extents } => {
            raycast_box_local(half_extents.abs(), local_ray, max_dist)?
        }
        Shape3d::Capsule(cap) => raycast_capsule_local(*cap, local_ray, max_dist)?,
        Shape3d::Triangle(tri) => raycast_triangle_local(*tri, local_ray, max_dist)?,
        Shape3d::TriMesh(mesh) => return mesh.raycast(pose, ray, max_dist),
        Shape3d::HalfSpace(hs) => {
            let n = hs.world_normal(&pose)?;
            let d0 = HalfSpace3d::signed_distance_world(pose.translation, n, ray.origin);
            if d0 <= 0.0 {
                return Some(LocalRayHit3d {
                    distance: 0.0,
                    point: ray.origin,
                    normal: n,
                    feature: FeatureId::Face(0),
                });
            }
            let denom = ray.dir().dot(n);
            if denom < -1e-12 {
                let t = -d0 / denom;
                if (0.0..=max_dist).contains(&t) {
                    return Some(LocalRayHit3d {
                        distance: t,
                        point: ray.point_at(t),
                        normal: n,
                        feature: FeatureId::Face(0),
                    });
                }
            }
            return None;
        }
        Shape3d::Segment(_) | Shape3d::ConvexHull(_) | Shape3d::Compound(_) => return None,
    };

    Some(LocalRayHit3d {
        distance: local_hit.distance,
        point: pose.transform_point(local_hit.point),
        normal: pose.rotate_vec(local_hit.normal).normalize_or(Vec3::Y),
        feature: local_hit.feature,
    })
}

fn raycast_sphere_local(radius: f32, ray: Ray3d, max_dist: f32) -> Option<LocalRayHit3d> {
    let m = ray.origin;
    let c = m.length_squared() - radius * radius;
    if c <= 0.0 {
        return Some(LocalRayHit3d {
            distance: 0.0,
            point: ray.origin,
            normal: -ray.dir(),
            feature: FeatureId::Face(0),
        });
    }
    let b = m.dot(ray.dir());
    if b > 0.0 {
        return None;
    }
    let discr = b * b - c;
    if discr < 0.0 {
        return None;
    }
    let t = (-b - discr.sqrt()).max(0.0);
    if t > max_dist {
        return None;
    }
    let pt = ray.point_at(t);
    let normal = pt.normalize_or(-ray.dir());
    Some(LocalRayHit3d {
        distance: t,
        point: pt,
        normal,
        feature: FeatureId::Face(0),
    })
}

fn raycast_box_local(he: Vec3, ray: Ray3d, max_dist: f32) -> Option<LocalRayHit3d> {
    let aabb = Aabb3d { min: -he, max: he };
    if aabb.contains_point(ray.origin) {
        return Some(LocalRayHit3d {
            distance: 0.0,
            point: ray.origin,
            normal: -ray.dir(),
            feature: FeatureId::Face(0),
        });
    }

    let mut tmin = 0.0f32;
    let mut tmax = max_dist;
    let mut hit_axis = 0usize;
    let mut hit_sign = -1.0f32;

    for axis in 0..3 {
        let o = ray.origin[axis];
        let d = ray.dir()[axis];
        if d.abs() < 1e-12 {
            if o < -he[axis] || o > he[axis] {
                return None;
            }
        } else {
            let inv_d = 1.0 / d;
            let mut t0 = (-he[axis] - o) * inv_d;
            let mut t1 = (he[axis] - o) * inv_d;
            let mut sign = -1.0f32;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
                sign = 1.0;
            }
            if t0 > tmin {
                tmin = t0;
                hit_axis = axis;
                hit_sign = sign;
            }
            tmax = tmax.min(t1);
            if tmin > tmax {
                return None;
            }
        }
    }

    let mut normal = Vec3::ZERO;
    normal[hit_axis] = hit_sign;
    let face_idx = (hit_axis as u32) * 2 + if hit_sign > 0.0 { 1 } else { 0 };
    Some(LocalRayHit3d {
        distance: tmin,
        point: ray.point_at(tmin),
        normal,
        feature: FeatureId::Face(face_idx),
    })
}

fn raycast_capsule_local(cap: Capsule3d, ray: Ray3d, max_dist: f32) -> Option<LocalRayHit3d> {
    let r = cap.radius.max(0.0);
    let hh = cap.half_height.max(0.0);

    // Check if origin starts inside capsule.
    let (seg_pt, _) = closest_point_on_segment_3d(
        ray.origin,
        Vec3::new(0.0, -hh, 0.0),
        Vec3::new(0.0, hh, 0.0),
    );
    if (ray.origin - seg_pt).length_squared() <= r * r {
        return Some(LocalRayHit3d {
            distance: 0.0,
            point: ray.origin,
            normal: -ray.dir(),
            feature: FeatureId::Face(0),
        });
    }

    let mut best: Option<LocalRayHit3d> = None;

    // 1. Cylinder body (XZ circle of radius r, clipped to |y| <= hh).
    let ox = ray.origin.x;
    let oz = ray.origin.z;
    let dx = ray.dir().x;
    let dz = ray.dir().z;
    let a = dx * dx + dz * dz;
    if a > 1e-12 {
        let b = ox * dx + oz * dz;
        let c = ox * ox + oz * oz - r * r;
        let discr = b * b - a * c;
        if discr >= 0.0 {
            let t = (-b - discr.sqrt()) / a;
            if t >= 0.0 && t <= max_dist {
                let pt = ray.point_at(t);
                if pt.y.abs() <= hh {
                    let normal = Vec3::new(pt.x, 0.0, pt.z).normalize_or(Vec3::X);
                    best = Some(LocalRayHit3d {
                        distance: t,
                        point: pt,
                        normal,
                        feature: FeatureId::Edge(0),
                    });
                }
            }
        }
    }

    // 2. End cap spheres at (0, -hh, 0) and (0, +hh, 0).
    for &(cy, v_idx) in &[(-hh, 0u32), (hh, 1u32)] {
        let shifted = Ray3d::new_unchecked(ray.origin - Vec3::new(0.0, cy, 0.0), ray.dir());
        if let Some(hit) = raycast_sphere_local(r, shifted, max_dist) {
            if best.is_none_or(|b| hit.distance < b.distance) {
                best = Some(LocalRayHit3d {
                    distance: hit.distance,
                    point: hit.point + Vec3::new(0.0, cy, 0.0),
                    normal: hit.normal,
                    feature: FeatureId::Vertex(v_idx),
                });
            }
        }
    }

    best
}

/// Möller–Trumbore double-sided ray-triangle intersection.
fn raycast_triangle_local(tri: Triangle3d, ray: Ray3d, max_dist: f32) -> Option<LocalRayHit3d> {
    let e1 = tri.b - tri.a;
    let e2 = tri.c - tri.a;
    let pvec = ray.dir().cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-10 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = ray.origin - tri.a;
    let u = tvec.dot(pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = ray.dir().dot(qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    if t < 0.0 || t > max_dist {
        return None;
    }
    let mut normal = e1.cross(e2).normalize_or(Vec3::Y);
    if normal.dot(ray.dir()) > 0.0 {
        normal = -normal;
    }
    Some(LocalRayHit3d {
        distance: t,
        point: ray.point_at(t),
        normal,
        feature: FeatureId::Face(0),
    })
}

// ============================================================================
// Pairwise Analytic Contact / Penetration Tests (Normal points B -> A)
// ============================================================================

/// Sphere A vs Sphere B.
#[must_use]
pub fn sphere_vs_sphere(a: Sphere3d, pose_a: Pose3d, b: Sphere3d, pose_b: Pose3d) -> Option<Contact3d> {
    let r_sum = a.radius.max(0.0) + b.radius.max(0.0);
    let diff = pose_a.translation - pose_b.translation;
    let dist_sq = diff.length_squared();
    if dist_sq > r_sum * r_sum {
        return None;
    }
    let (normal, dist) = if dist_sq > 1e-12 {
        let d = dist_sq.sqrt();
        (diff / d, d)
    } else {
        (Vec3::Y, 0.0)
    };
    let depth = r_sum - dist;
    Some(Contact3d {
        point: pose_b.translation + normal * (b.radius - depth * 0.5),
        normal,
        penetration_depth: depth,
        feature_a: FeatureId::Face(0),
        feature_b: FeatureId::Face(0),
    })
}

/// Sphere A vs Box (OBB/AABB) B.
#[must_use]
pub fn sphere_vs_box(
    sphere: Sphere3d,
    pose_a: Pose3d,
    half_extents_b: Vec3,
    pose_b: Pose3d,
) -> Option<Contact3d> {
    let he = half_extents_b.abs();
    let r = sphere.radius.max(0.0);
    let local_c = pose_b.inverse_transform_point(pose_a.translation);
    let clamped = local_c.clamp(-he, he);
    let diff = local_c - clamped;
    let dist_sq = diff.length_squared();
    if dist_sq > r * r {
        return None;
    }

    if dist_sq > 1e-12 {
        let dist = dist_sq.sqrt();
        let local_n = diff / dist;
        Some(Contact3d {
            point: pose_b.transform_point(clamped),
            normal: pose_b.rotate_vec(local_n),
            penetration_depth: r - dist,
            feature_a: FeatureId::Face(0),
            feature_b: FeatureId::Face(0),
        })
    } else {
        let dx = he.x - local_c.x.abs();
        let dy = he.y - local_c.y.abs();
        let dz = he.z - local_c.z.abs();
        let (local_n, depth, face_id) = if dx <= dy && dx <= dz {
            let s = if local_c.x >= 0.0 { 1.0 } else { -1.0 };
            (Vec3::new(s, 0.0, 0.0), dx + r, if s > 0.0 { 1 } else { 0 })
        } else if dy <= dz {
            let s = if local_c.y >= 0.0 { 1.0 } else { -1.0 };
            (Vec3::new(0.0, s, 0.0), dy + r, if s > 0.0 { 3 } else { 2 })
        } else {
            let s = if local_c.z >= 0.0 { 1.0 } else { -1.0 };
            (Vec3::new(0.0, 0.0, s), dz + r, if s > 0.0 { 5 } else { 4 })
        };
        Some(Contact3d {
            point: pose_b.transform_point(local_c),
            normal: pose_b.rotate_vec(local_n),
            penetration_depth: depth,
            feature_a: FeatureId::Face(0),
            feature_b: FeatureId::Face(face_id),
        })
    }
}

/// Sphere A vs Triangle B.
#[must_use]
pub fn sphere_vs_triangle(
    sphere: Sphere3d,
    pose_a: Pose3d,
    tri: Triangle3d,
    pose_b: Pose3d,
) -> Option<Contact3d> {
    let (a, b, c) = tri.world_vertices(pose_b);
    let center = pose_a.translation;
    let (cp, feat_b) = closest_point_on_triangle_3d(center, a, b, c);
    let diff = center - cp;
    let dist_sq = diff.length_squared();
    let r = sphere.radius.max(0.0);
    if dist_sq > r * r {
        return None;
    }
    let (normal, dist) = if dist_sq > 1e-12 {
        let d = dist_sq.sqrt();
        (diff / d, d)
    } else {
        ((b - a).cross(c - a).normalize_or(Vec3::Y), 0.0)
    };
    Some(Contact3d {
        point: cp,
        normal,
        penetration_depth: r - dist,
        feature_a: FeatureId::Face(0),
        feature_b: feat_b,
    })
}

/// Capsule A vs Sphere B.
#[must_use]
pub fn capsule_vs_sphere(
    cap: Capsule3d,
    pose_a: Pose3d,
    sphere: Sphere3d,
    pose_b: Pose3d,
) -> Option<Contact3d> {
    let (a, b) = cap.world_endpoints(pose_a);
    let (cp, t) = closest_point_on_segment_3d(pose_b.translation, a, b);
    let r_sum = cap.radius.max(0.0) + sphere.radius.max(0.0);
    let diff = cp - pose_b.translation;
    let dist_sq = diff.length_squared();
    if dist_sq > r_sum * r_sum {
        return None;
    }
    let (normal, dist) = if dist_sq > 1e-12 {
        let d = dist_sq.sqrt();
        (diff / d, d)
    } else {
        (Vec3::Y, 0.0)
    };
    let depth = r_sum - dist;
    let feat_a = if t <= 0.0 {
        FeatureId::Vertex(0)
    } else if t >= 1.0 {
        FeatureId::Vertex(1)
    } else {
        FeatureId::Edge(0)
    };
    Some(Contact3d {
        point: pose_b.translation + normal * (sphere.radius - depth * 0.5),
        normal,
        penetration_depth: depth,
        feature_a: feat_a,
        feature_b: FeatureId::Face(0),
    })
}

/// Segment A vs Capsule B.
#[must_use]
pub fn segment_vs_capsule(
    seg: Segment3d,
    pose_a: Pose3d,
    cap: Capsule3d,
    pose_b: Pose3d,
) -> Option<Contact3d> {
    let (a0, a1) = seg.world_endpoints(pose_a);
    let (b0, b1) = cap.world_endpoints(pose_b);
    let (pa, pb, s, t) = closest_points_segment_segment_3d(a0, a1, b0, b1);
    let diff = pa - pb;
    let dist_sq = diff.length_squared();
    let r = cap.radius.max(0.0);
    if dist_sq > r * r {
        return None;
    }
    let (normal, dist) = if dist_sq > 1e-12 {
        let d = dist_sq.sqrt();
        (diff / d, d)
    } else {
        let fallback = (a1 - a0).cross(b1 - b0).normalize_or(Vec3::Y);
        (fallback, 0.0)
    };
    let feat_a = if s <= 0.0 {
        FeatureId::Vertex(0)
    } else if s >= 1.0 {
        FeatureId::Vertex(1)
    } else {
        FeatureId::Edge(0)
    };
    let feat_b = if t <= 0.0 {
        FeatureId::Vertex(0)
    } else if t >= 1.0 {
        FeatureId::Vertex(1)
    } else {
        FeatureId::Edge(0)
    };
    Some(Contact3d {
        point: pa,
        normal,
        penetration_depth: r - dist,
        feature_a: feat_a,
        feature_b: feat_b,
    })
}

/// Capsule A vs Capsule B.
#[must_use]
pub fn capsule_vs_capsule(
    a: Capsule3d,
    pose_a: Pose3d,
    b: Capsule3d,
    pose_b: Pose3d,
) -> Option<Contact3d> {
    let (a0, a1) = a.world_endpoints(pose_a);
    let (b0, b1) = b.world_endpoints(pose_b);
    let (pa, pb, s, t) = closest_points_segment_segment_3d(a0, a1, b0, b1);
    let r_sum = a.radius.max(0.0) + b.radius.max(0.0);
    let diff = pa - pb;
    let dist_sq = diff.length_squared();
    if dist_sq > r_sum * r_sum {
        return None;
    }
    let (normal, dist) = if dist_sq > 1e-12 {
        let d = dist_sq.sqrt();
        (diff / d, d)
    } else {
        (Vec3::Y, 0.0)
    };
    let depth = r_sum - dist;
    let feat_a = if s <= 0.0 {
        FeatureId::Vertex(0)
    } else if s >= 1.0 {
        FeatureId::Vertex(1)
    } else {
        FeatureId::Edge(0)
    };
    let feat_b = if t <= 0.0 {
        FeatureId::Vertex(0)
    } else if t >= 1.0 {
        FeatureId::Vertex(1)
    } else {
        FeatureId::Edge(0)
    };
    Some(Contact3d {
        point: pb + normal * (b.radius - depth * 0.5),
        normal,
        penetration_depth: depth,
        feature_a: feat_a,
        feature_b: feat_b,
    })
}

/// Capsule A vs Triangle B (critical for 3D character controllers on static meshes).
#[must_use]
pub fn capsule_vs_triangle(
    cap: Capsule3d,
    pose_a: Pose3d,
    tri: Triangle3d,
    pose_b: Pose3d,
) -> Option<Contact3d> {
    let (p0, p1) = cap.world_endpoints(pose_a);
    let (a, b, c) = tri.world_vertices(pose_b);
    let r = cap.radius.max(0.0);

    let tri_n = (b - a).cross(c - a).normalize_or(Vec3::Y);
    let seg_dir = p1 - p0;

    // Gather candidate closest point pairs between segment [p0, p1] and triangle (a, b, c).
    let mut best_dist_sq = f32::INFINITY;
    let mut best_seg_pt = p0;
    let mut best_tri_pt = a;
    let mut best_feat_b = FeatureId::Face(0);

    // 1. Segment endpoints against triangle.
    for &sp in &[p0, p1] {
        let (tp, feat) = closest_point_on_triangle_3d(sp, a, b, c);
        let d_sq = (sp - tp).length_squared();
        if d_sq < best_dist_sq {
            best_dist_sq = d_sq;
            best_seg_pt = sp;
            best_tri_pt = tp;
            best_feat_b = feat;
        }
    }

    // 2. Segment intersection with triangle plane (if segment crosses the plane inside the triangle).
    let denom = seg_dir.dot(tri_n);
    if denom.abs() > 1e-10 {
        let t = (a - p0).dot(tri_n) / denom;
        if (0.0..=1.0).contains(&t) {
            let plane_pt = p0 + seg_dir * t;
            let (tp, feat) = closest_point_on_triangle_3d(plane_pt, a, b, c);
            let d_sq = (plane_pt - tp).length_squared();
            if d_sq < best_dist_sq {
                best_dist_sq = d_sq;
                best_seg_pt = plane_pt;
                best_tri_pt = tp;
                best_feat_b = feat;
            }
        }
    }

    // 3. Segment against each of the 3 triangle edges.
    for (edge_idx, &(e0, e1)) in [(a, b), (b, c), (c, a)].iter().enumerate() {
        let (ps, pe, _, t_edge) = closest_points_segment_segment_3d(p0, p1, e0, e1);
        let d_sq = (ps - pe).length_squared();
        if d_sq < best_dist_sq {
            best_dist_sq = d_sq;
            best_seg_pt = ps;
            best_tri_pt = pe;
            best_feat_b = if t_edge <= 0.0 {
                FeatureId::Vertex(edge_idx as u32)
            } else if t_edge >= 1.0 {
                FeatureId::Vertex(((edge_idx + 1) % 3) as u32)
            } else {
                FeatureId::Edge(edge_idx as u32)
            };
        }
    }

    if best_dist_sq > r * r {
        return None;
    }

    let (normal, dist) = if best_dist_sq > 1e-12 {
        let d = best_dist_sq.sqrt();
        ((best_seg_pt - best_tri_pt) / d, d)
    } else {
        // Segment penetrates triangle plane; pick triangle normal oriented toward capsule center.
        let cap_mid = (p0 + p1) * 0.5;
        let n = if (cap_mid - a).dot(tri_n) >= 0.0 {
            tri_n
        } else {
            -tri_n
        };
        (n, 0.0)
    };

    Some(Contact3d {
        point: best_tri_pt,
        normal,
        penetration_depth: r - dist,
        feature_a: FeatureId::Edge(0),
        feature_b: best_feat_b,
    })
}

/// Capsule A vs Box (OBB/AABB) B.
#[must_use]
pub fn capsule_vs_box(
    cap: Capsule3d,
    pose_a: Pose3d,
    half_extents_b: Vec3,
    pose_b: Pose3d,
) -> Option<Contact3d> {
    let (wa, wb) = cap.world_endpoints(pose_a);
    let la = pose_b.inverse_transform_point(wa);
    let lb = pose_b.inverse_transform_point(wb);
    let he = half_extents_b.abs();
    let r = cap.radius.max(0.0);

    // Closest point between segment [la, lb] and local AABB [-he, +he].
    // Minimize f(t) = ||clamp(la + t*d, -he, he) - (la + t*d)||^2 on t in [0, 1].
    // Evaluate critical points: t=0, t=1, where each coordinate crosses -he[i] or +he[i],
    // and closest-point against all 12 box edges.
    let mut best_dist_sq = f32::INFINITY;
    let mut best_seg_pt = la;
    let mut best_box_pt = la.clamp(-he, he);

    let mut eval_t = |t: f32| {
        let tc = t.clamp(0.0, 1.0);
        let sp = la.lerp(lb, tc);
        let bp = sp.clamp(-he, he);
        let d_sq = (sp - bp).length_squared();
        if d_sq < best_dist_sq {
            best_dist_sq = d_sq;
            best_seg_pt = sp;
            best_box_pt = bp;
        }
    };

    eval_t(0.0);
    eval_t(1.0);
    let d = lb - la;
    for axis in 0..3 {
        if d[axis].abs() > 1e-10 {
            eval_t((-he[axis] - la[axis]) / d[axis]);
            eval_t((he[axis] - la[axis]) / d[axis]);
        }
    }

    // Also test against the 12 edges of the local box for skew-edge minimum.
    let corners = [
        Vec3::new(-he.x, -he.y, -he.z),
        Vec3::new(he.x, -he.y, -he.z),
        Vec3::new(he.x, he.y, -he.z),
        Vec3::new(-he.x, he.y, -he.z),
        Vec3::new(-he.x, -he.y, he.z),
        Vec3::new(he.x, -he.y, he.z),
        Vec3::new(he.x, he.y, he.z),
        Vec3::new(-he.x, he.y, he.z),
    ];
    const EDGES: [(usize, usize); 12] = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    for &(i0, i1) in &EDGES {
        let (ps, pe, _, _) = closest_points_segment_segment_3d(la, lb, corners[i0], corners[i1]);
        let d_sq = (ps - pe).length_squared();
        if d_sq < best_dist_sq {
            best_dist_sq = d_sq;
            best_seg_pt = ps;
            best_box_pt = pe;
        }
    }

    if best_dist_sq > r * r {
        return None;
    }

    if best_dist_sq > 1e-12 {
        let dist = best_dist_sq.sqrt();
        let local_n = (best_seg_pt - best_box_pt) / dist;
        Some(Contact3d {
            point: pose_b.transform_point(best_box_pt),
            normal: pose_b.rotate_vec(local_n),
            penetration_depth: r - dist,
            feature_a: FeatureId::Edge(0),
            feature_b: FeatureId::Face(0),
        })
    } else {
        // Segment intersects/lies inside box; find minimum separation along box face normals.
        let mid = (la + lb) * 0.5;
        let candidates = [
            (Vec3::X, he.x - la.x.min(lb.x) + r, 1u32),
            (-Vec3::X, he.x + la.x.max(lb.x) + r, 0u32),
            (Vec3::Y, he.y - la.y.min(lb.y) + r, 3u32),
            (-Vec3::Y, he.y + la.y.max(lb.y) + r, 2u32),
            (Vec3::Z, he.z - la.z.min(lb.z) + r, 5u32),
            (-Vec3::Z, he.z + la.z.max(lb.z) + r, 4u32),
        ];
        let mut best = candidates[0];
        for c in candidates.iter().skip(1) {
            if c.1 < best.1 {
                best = *c;
            }
        }
        Some(Contact3d {
            point: pose_b.transform_point(mid.clamp(-he, he)),
            normal: pose_b.rotate_vec(best.0),
            penetration_depth: best.1,
            feature_a: FeatureId::Edge(0),
            feature_b: FeatureId::Face(best.2),
        })
    }
}

/// Box A vs Box B (covers AABB–AABB, AABB–OBB, and OBB–OBB via 15-axis 3D SAT).
#[must_use]
pub fn box_vs_box(
    half_extents_a: Vec3,
    pose_a: Pose3d,
    half_extents_b: Vec3,
    pose_b: Pose3d,
) -> Option<Contact3d> {
    let ha = half_extents_a.abs();
    let hb = half_extents_b.abs();

    let rot_a = Mat3::from_quat(pose_a.rotation);
    let rot_b = Mat3::from_quat(pose_b.rotation);
    let axes_a = [rot_a.x_axis, rot_a.y_axis, rot_a.z_axis];
    let axes_b = [rot_b.x_axis, rot_b.y_axis, rot_b.z_axis];

    let t = pose_a.translation - pose_b.translation; // B -> A

    let mut min_overlap = f32::INFINITY;
    let mut best_axis = Vec3::Y;
    let mut best_feat_a = FeatureId::Face(0);
    let mut best_feat_b = FeatureId::Face(0);

    let project_box = |axes: &[Vec3; 3], he: Vec3, axis: Vec3| -> f32 {
        he.x * axes[0].dot(axis).abs()
            + he.y * axes[1].dot(axis).abs()
            + he.z * axes[2].dot(axis).abs()
    };

    let mut test_axis = |raw_axis: Vec3, fa: FeatureId, fb: FeatureId| -> bool {
        let len_sq = raw_axis.length_squared();
        if len_sq < 1e-10 {
            return true; // Parallel edges: skip degenerate axis
        }
        let mut axis = raw_axis / len_sq.sqrt();
        // Orient axis from B toward A.
        if t.dot(axis) < 0.0 {
            axis = -axis;
        }
        let ra = project_box(&axes_a, ha, axis);
        let rb = project_box(&axes_b, hb, axis);
        let dist = t.dot(axis).abs();
        let overlap = (ra + rb) - dist;
        if overlap < 0.0 {
            return false; // Separating axis found
        }
        if overlap < min_overlap {
            min_overlap = overlap;
            best_axis = axis;
            best_feat_a = fa;
            best_feat_b = fb;
        }
        true
    };

    // 3 face axes of A.
    for i in 0..3 {
        if !test_axis(axes_a[i], FeatureId::Face(i as u32), FeatureId::Unknown) {
            return None;
        }
    }
    // 3 face axes of B.
    for j in 0..3 {
        if !test_axis(axes_b[j], FeatureId::Unknown, FeatureId::Face(j as u32)) {
            return None;
        }
    }
    // 9 edge-cross-edge axes.
    for i in 0..3 {
        for j in 0..3 {
            let cross = axes_a[i].cross(axes_b[j]);
            if !test_axis(cross, FeatureId::Edge(i as u32), FeatureId::Edge(j as u32)) {
                return None;
            }
        }
    }

    // Approximate contact point as midpoint between deepest support points along best_axis.
    let support_a = pose_a.translation
        - axes_a[0] * (if axes_a[0].dot(best_axis) >= 0.0 { ha.x } else { -ha.x })
        - axes_a[1] * (if axes_a[1].dot(best_axis) >= 0.0 { ha.y } else { -ha.y })
        - axes_a[2] * (if axes_a[2].dot(best_axis) >= 0.0 { ha.z } else { -ha.z });
    let support_b = pose_b.translation
        + axes_b[0] * (if axes_b[0].dot(best_axis) >= 0.0 { hb.x } else { -hb.x })
        + axes_b[1] * (if axes_b[1].dot(best_axis) >= 0.0 { hb.y } else { -hb.y })
        + axes_b[2] * (if axes_b[2].dot(best_axis) >= 0.0 { hb.z } else { -hb.z });

    Some(Contact3d {
        point: (support_a + support_b) * 0.5,
        normal: best_axis,
        penetration_depth: min_overlap,
        feature_a: best_feat_a,
        feature_b: best_feat_b,
    })
}

/// Box A vs Triangle B via exact 13-axis 3D SAT (critical for static mesh queries).
#[must_use]
pub fn box_vs_triangle(
    half_extents_a: Vec3,
    pose_a: Pose3d,
    tri: Triangle3d,
    pose_b: Pose3d,
) -> Option<Contact3d> {
    // Work in Box A's local space so Box A is an AABB [-he, +he] centered at origin.
    let he = half_extents_a.abs();
    let (wa, wb, wc) = tri.world_vertices(pose_b);
    let v0 = pose_a.inverse_transform_point(wa);
    let v1 = pose_a.inverse_transform_point(wb);
    let v2 = pose_a.inverse_transform_point(wc);

    let e0 = v1 - v0;
    let e1 = v2 - v1;
    let e2 = v0 - v2;
    let tri_n = e0.cross(v2 - v0);

    let mut min_overlap = f32::INFINITY;
    let mut best_local_normal = Vec3::Y; // Points from B (tri) toward A (box at origin)
    let mut best_feat_a = FeatureId::Face(0);
    let mut best_feat_b = FeatureId::Face(0);

    let mut test_axis = |raw_axis: Vec3, fa: FeatureId, fb: FeatureId| -> bool {
        let len_sq = raw_axis.length_squared();
        if len_sq < 1e-10 {
            return true;
        }
        let axis = raw_axis / len_sq.sqrt();
        let box_r = he.x * axis.x.abs() + he.y * axis.y.abs() + he.z * axis.z.abs();
        let p0 = v0.dot(axis);
        let p1 = v1.dot(axis);
        let p2 = v2.dot(axis);
        let tri_min = p0.min(p1).min(p2);
        let tri_max = p0.max(p1).max(p2);

        // Box interval is [-box_r, +box_r]; triangle interval is [tri_min, tri_max].
        let overlap_pos = tri_max - (-box_r); // push box +axis
        let overlap_neg = box_r - tri_min;    // push box -axis
        if overlap_pos < 0.0 || overlap_neg < 0.0 {
            return false;
        }
        let (overlap, oriented_axis) = if overlap_pos < overlap_neg {
            (overlap_pos, axis)
        } else {
            (overlap_neg, -axis)
        };
        if overlap < min_overlap {
            min_overlap = overlap;
            best_local_normal = oriented_axis;
            best_feat_a = fa;
            best_feat_b = fb;
        }
        true
    };

    // 1. Triangle face normal (1 axis).
    if !test_axis(tri_n, FeatureId::Unknown, FeatureId::Face(0)) {
        return None;
    }

    // 2. Box face normals (3 axes).
    let box_axes = [Vec3::X, Vec3::Y, Vec3::Z];
    for (i, &ax) in box_axes.iter().enumerate() {
        if !test_axis(ax, FeatureId::Face(i as u32), FeatureId::Unknown) {
            return None;
        }
    }

    // 3. Cross products of box axes with triangle edges (9 axes).
    let tri_edges = [e0, e1, e2];
    for (i, &ax) in box_axes.iter().enumerate() {
        for (j, &edge) in tri_edges.iter().enumerate() {
            if !test_axis(ax.cross(edge), FeatureId::Edge(i as u32), FeatureId::Edge(j as u32)) {
                return None;
            }
        }
    }

    // Contact point: closest point on triangle to box center (local origin), clamped to box.
    let (tri_cp, _) = closest_point_on_triangle_3d(Vec3::ZERO, v0, v1, v2);
    let local_pt = tri_cp.clamp(-he, he);

    Some(Contact3d {
        point: pose_a.transform_point(local_pt),
        normal: pose_a.rotate_vec(best_local_normal).normalize_or(Vec3::Y),
        penetration_depth: min_overlap,
        feature_a: best_feat_a,
        feature_b: best_feat_b,
    })
}

#[inline]
fn flip_contact_3d(mut c: Contact3d) -> Contact3d {
    c.normal = -c.normal;
    std::mem::swap(&mut c.feature_a, &mut c.feature_b);
    c
}

/// Unified analytic narrowphase dispatcher for 3D primitive shape pairs.
/// Returns `Some(Contact3d)` with normal pointing from B toward A if overlapping.
/// Returns `None` if separated or if the pair requires GJK/EPA (e.g., `ConvexHull`).
#[must_use]
pub fn analytic_contact_3d(
    a: &Shape3d,
    pose_a: Pose3d,
    b: &Shape3d,
    pose_b: Pose3d,
) -> Option<Contact3d> {
    match (a, b) {
        (Shape3d::Sphere(sa), Shape3d::Sphere(sb)) => sphere_vs_sphere(*sa, pose_a, *sb, pose_b),

        (Shape3d::Sphere(s), Shape3d::Box { half_extents }) => {
            sphere_vs_box(*s, pose_a, *half_extents, pose_b)
        }
        (Shape3d::Box { half_extents }, Shape3d::Sphere(s)) => {
            sphere_vs_box(*s, pose_b, *half_extents, pose_a).map(flip_contact_3d)
        }

        (Shape3d::Sphere(s), Shape3d::Triangle(tri)) => {
            sphere_vs_triangle(*s, pose_a, *tri, pose_b)
        }
        (Shape3d::Triangle(tri), Shape3d::Sphere(s)) => {
            sphere_vs_triangle(*s, pose_b, *tri, pose_a).map(flip_contact_3d)
        }

        (Shape3d::Capsule(cap), Shape3d::Sphere(s)) => {
            capsule_vs_sphere(*cap, pose_a, *s, pose_b)
        }
        (Shape3d::Sphere(s), Shape3d::Capsule(cap)) => {
            capsule_vs_sphere(*cap, pose_b, *s, pose_a).map(flip_contact_3d)
        }

        (Shape3d::Capsule(ca), Shape3d::Capsule(cb)) => {
            capsule_vs_capsule(*ca, pose_a, *cb, pose_b)
        }

        (Shape3d::Capsule(cap), Shape3d::Box { half_extents }) => {
            capsule_vs_box(*cap, pose_a, *half_extents, pose_b)
        }
        (Shape3d::Box { half_extents }, Shape3d::Capsule(cap)) => {
            capsule_vs_box(*cap, pose_b, *half_extents, pose_a).map(flip_contact_3d)
        }

        (Shape3d::Capsule(cap), Shape3d::Triangle(tri)) => {
            capsule_vs_triangle(*cap, pose_a, *tri, pose_b)
        }
        (Shape3d::Triangle(tri), Shape3d::Capsule(cap)) => {
            capsule_vs_triangle(*cap, pose_b, *tri, pose_a).map(flip_contact_3d)
        }

        (Shape3d::Segment(seg), Shape3d::Capsule(cap)) => {
            segment_vs_capsule(*seg, pose_a, *cap, pose_b)
        }
        (Shape3d::Capsule(cap), Shape3d::Segment(seg)) => {
            segment_vs_capsule(*seg, pose_b, *cap, pose_a).map(flip_contact_3d)
        }

        (Shape3d::Box { half_extents: ha }, Shape3d::Box { half_extents: hb }) => {
            box_vs_box(*ha, pose_a, *hb, pose_b)
        }

        (Shape3d::Box { half_extents }, Shape3d::Triangle(tri)) => {
            box_vs_triangle(*half_extents, pose_a, *tri, pose_b)
        }
        (Shape3d::Triangle(tri), Shape3d::Box { half_extents }) => {
            box_vs_triangle(*half_extents, pose_b, *tri, pose_a).map(flip_contact_3d)
        }

        _ => None,
    }
}
