//! 2D analytic fast-path narrowphase tests.
//!
//! Convention: all contact normals point **from B toward A** (the separation direction for A),
//! and `penetration_depth >= 0.0`.

use glam::Vec2;

use crate::contact::{ClosestPoint2d, Contact2d};
use crate::dim2::pose::{Aabb2d, Pose2d, Ray2d};
use crate::dim2::shape::{Capsule2d, Circle2d, ConvexPolygon2d, HalfSpace2d, Segment2d, Shape2d};
use crate::handle::FeatureId;

const EPS: f32 = 1e-6;

/// Shape-level raycast hit (without collider handle or surface tag).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalRayHit2d {
    /// World-space distance along the normalized ray (`>= 0.0`).
    pub distance: f32,
    pub point: Vec2,
    pub normal: Vec2,
    pub feature: FeatureId,
}

// ============================================================================
// Segment & Primitive Helpers
// ============================================================================

/// Closest point on segment `[a, b]` to `p`. Returns `(closest_point, t_in_0_1)`.
#[inline]
#[must_use]
pub fn closest_point_on_segment_2d(p: Vec2, a: Vec2, b: Vec2) -> (Vec2, f32) {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-12 {
        return (a, 0.0);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    (a + ab * t, t)
}

/// Closest points between two 2D segments `[a0, a1]` and `[b0, b1]`.
/// Returns `(point_on_a, point_on_b, s, t)`.
#[must_use]
pub fn closest_points_segment_segment_2d(
    a0: Vec2,
    a1: Vec2,
    b0: Vec2,
    b1: Vec2,
) -> (Vec2, Vec2, f32, f32) {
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

// ============================================================================
// Point-Shape Queries
// ============================================================================

/// Computes the closest point on a 2D shape to `point`.
#[must_use]
pub fn closest_point_shape_2d(shape: &Shape2d, pose: Pose2d, point: Vec2) -> Option<ClosestPoint2d> {
    let local_p = pose.inverse_transform_point(point);
    match shape {
        Shape2d::Circle(c) => {
            let r = c.radius.max(0.0);
            let dist_sq = local_p.length_squared();
            if dist_sq <= r * r {
                Some(ClosestPoint2d {
                    point,
                    distance: 0.0,
                    is_inside: true,
                    feature: FeatureId::Face(0),
                })
            } else {
                let dist = dist_sq.sqrt();
                let clamped = local_p * (r / dist);
                Some(ClosestPoint2d {
                    point: pose.transform_point(clamped),
                    distance: dist - r,
                    is_inside: false,
                    feature: FeatureId::Face(0),
                })
            }
        }
        Shape2d::Box { half_extents } => {
            let he = half_extents.abs();
            let clamped = local_p.clamp(-he, he);
            let is_inside = local_p.x.abs() <= he.x && local_p.y.abs() <= he.y;
            let world_pt = pose.transform_point(clamped);
            let distance = if is_inside {
                0.0
            } else {
                (local_p - clamped).length()
            };
            Some(ClosestPoint2d {
                point: world_pt,
                distance,
                is_inside,
                feature: FeatureId::Face(0),
            })
        }
        Shape2d::Capsule(cap) => {
            let a = Vec2::new(0.0, -cap.half_height);
            let b = Vec2::new(0.0, cap.half_height);
            let (seg_pt, t) = closest_point_on_segment_2d(local_p, a, b);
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
                Some(ClosestPoint2d {
                    point,
                    distance: 0.0,
                    is_inside: true,
                    feature,
                })
            } else {
                let dist = dist_sq.sqrt();
                let local_closest = seg_pt + diff * (r / dist);
                Some(ClosestPoint2d {
                    point: pose.transform_point(local_closest),
                    distance: dist - r,
                    is_inside: false,
                    feature,
                })
            }
        }
        Shape2d::Segment(seg) => {
            let (local_closest, t) = closest_point_on_segment_2d(local_p, seg.a, seg.b);
            let dist = (local_p - local_closest).length();
            let feature = if t <= 0.0 {
                FeatureId::Vertex(0)
            } else if t >= 1.0 {
                FeatureId::Vertex(1)
            } else {
                FeatureId::Edge(0)
            };
            Some(ClosestPoint2d {
                point: pose.transform_point(local_closest),
                distance: dist,
                is_inside: dist <= EPS,
                feature,
            })
        }
        Shape2d::ConvexPolygon(poly) => {
            let verts = poly.vertices();
            let norms = poly.normals();
            let mut inside = true;
            for i in 0..verts.len() {
                if (local_p - verts[i]).dot(norms[i]) > 0.0 {
                    inside = false;
                    break;
                }
            }
            if inside {
                return Some(ClosestPoint2d {
                    point,
                    distance: 0.0,
                    is_inside: true,
                    feature: FeatureId::Face(0),
                });
            }
            let mut best_dist_sq = f32::INFINITY;
            let mut best_pt = verts[0];
            let mut best_feature = FeatureId::Edge(0);
            for i in 0..verts.len() {
                let a = verts[i];
                let b = verts[(i + 1) % verts.len()];
                let (cp, t) = closest_point_on_segment_2d(local_p, a, b);
                let d_sq = (local_p - cp).length_squared();
                if d_sq < best_dist_sq {
                    best_dist_sq = d_sq;
                    best_pt = cp;
                    best_feature = if t <= 0.0 {
                        FeatureId::Vertex(i as u32)
                    } else if t >= 1.0 {
                        FeatureId::Vertex(((i + 1) % verts.len()) as u32)
                    } else {
                        FeatureId::Edge(i as u32)
                    };
                }
            }
            Some(ClosestPoint2d {
                point: pose.transform_point(best_pt),
                distance: best_dist_sq.sqrt(),
                is_inside: false,
                feature: best_feature,
            })
        }
        Shape2d::Tilemap(tm) => tm.closest_point(pose, point),
        Shape2d::HalfSpace(hs) => {
            let n = hs.world_normal(&pose)?;
            let d = HalfSpace2d::signed_distance_world(pose.translation, n, point);
            if d <= 0.0 {
                Some(ClosestPoint2d {
                    point,
                    distance: 0.0,
                    is_inside: true,
                    feature: FeatureId::Face(0),
                })
            } else {
                Some(ClosestPoint2d {
                    point: point - n * d,
                    distance: d,
                    is_inside: false,
                    feature: FeatureId::Face(0),
                })
            }
        }
        Shape2d::Compound(_) => None,
    }
}

/// Returns `true` if the 2D AABB overlaps the infinite half-space at `pose`.
#[inline]
#[must_use]
pub fn half_space_overlaps_aabb_2d(hs: HalfSpace2d, pose: Pose2d, aabb: Aabb2d) -> bool {
    let Some(n) = hs.world_normal(&pose) else {
        return false;
    };
    let p_min = Vec2::new(
        if n.x >= 0.0 { aabb.min.x } else { aabb.max.x },
        if n.y >= 0.0 { aabb.min.y } else { aabb.max.y },
    );
    HalfSpace2d::signed_distance_world(pose.translation, n, p_min) <= 0.0
}

/// Returns `true` if `point` lies inside or on the boundary of `shape`.
#[inline]
#[must_use]
pub fn contains_point_shape_2d(shape: &Shape2d, pose: Pose2d, point: Vec2) -> bool {
    closest_point_shape_2d(shape, pose, point).is_some_and(|cp| cp.is_inside)
}

// ============================================================================
// Ray-Shape Analytic Tests
// ============================================================================

/// Analytic raycast against a 2D primitive shape.
#[must_use]
pub fn raycast_shape_2d(
    shape: &Shape2d,
    pose: Pose2d,
    ray: Ray2d,
    max_dist: f32,
) -> Option<LocalRayHit2d> {
    if max_dist < 0.0 || !max_dist.is_finite() {
        return None;
    }
    let local_origin = pose.inverse_transform_point(ray.origin);
    let local_dir = pose.inverse_rotate_vec(ray.dir());
    let local_ray = Ray2d::new_unchecked(local_origin, local_dir);

    let local_hit = match shape {
        Shape2d::Circle(c) => raycast_circle_local(c.radius.max(0.0), local_ray, max_dist)?,
        Shape2d::Box { half_extents } => {
            raycast_box_local(half_extents.abs(), local_ray, max_dist)?
        }
        Shape2d::Capsule(cap) => raycast_capsule_local(*cap, local_ray, max_dist)?,
        Shape2d::Segment(seg) => raycast_segment_local(*seg, local_ray, max_dist)?,
        Shape2d::ConvexPolygon(poly) => raycast_convex_poly_local(poly, local_ray, max_dist)?,
        Shape2d::Tilemap(tm) => return tm.raycast(pose, ray, max_dist),
        Shape2d::HalfSpace(hs) => {
            let n = hs.world_normal(&pose)?;
            let d0 = HalfSpace2d::signed_distance_world(pose.translation, n, ray.origin);
            if d0 <= 0.0 {
                return Some(LocalRayHit2d {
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
                    return Some(LocalRayHit2d {
                        distance: t,
                        point: ray.point_at(t),
                        normal: n,
                        feature: FeatureId::Face(0),
                    });
                }
            }
            return None;
        }
        Shape2d::Compound(_) => return None,
    };

    Some(LocalRayHit2d {
        distance: local_hit.distance,
        point: pose.transform_point(local_hit.point),
        normal: pose.rotate_vec(local_hit.normal).normalize_or(Vec2::Y),
        feature: local_hit.feature,
    })
}

fn raycast_circle_local(radius: f32, ray: Ray2d, max_dist: f32) -> Option<LocalRayHit2d> {
    let m = ray.origin;
    let c = m.length_squared() - radius * radius;
    if c <= 0.0 {
        let normal = (-ray.dir()).normalize_or(Vec2::Y);
        return Some(LocalRayHit2d {
            distance: 0.0,
            point: ray.origin,
            normal,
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
    Some(LocalRayHit2d {
        distance: t,
        point: pt,
        normal,
        feature: FeatureId::Face(0),
    })
}

fn raycast_box_local(he: Vec2, ray: Ray2d, max_dist: f32) -> Option<LocalRayHit2d> {
    let aabb = Aabb2d { min: -he, max: he };
    if aabb.contains_point(ray.origin) {
        return Some(LocalRayHit2d {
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

    for axis in 0..2 {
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

    let mut normal = Vec2::ZERO;
    normal[hit_axis] = hit_sign;
    let feature_idx = (hit_axis as u32) * 2 + if hit_sign > 0.0 { 1 } else { 0 };
    Some(LocalRayHit2d {
        distance: tmin,
        point: ray.point_at(tmin),
        normal,
        feature: FeatureId::Edge(feature_idx),
    })
}

fn raycast_capsule_local(cap: Capsule2d, ray: Ray2d, max_dist: f32) -> Option<LocalRayHit2d> {
    let r = cap.radius.max(0.0);
    let hh = cap.half_height.max(0.0);

    // Check if origin starts inside capsule.
    let (seg_pt, _) = closest_point_on_segment_2d(ray.origin, Vec2::new(0.0, -hh), Vec2::new(0.0, hh));
    if (ray.origin - seg_pt).length_squared() <= r * r {
        return Some(LocalRayHit2d {
            distance: 0.0,
            point: ray.origin,
            normal: -ray.dir(),
            feature: FeatureId::Face(0),
        });
    }

    let mut best: Option<LocalRayHit2d> = None;

    // 1. Infinite slab sides |x| <= r clipped to |y| <= hh.
    if ray.dir().x.abs() > 1e-12 {
        for &(x_wall, sign, feat) in &[(-r, -1.0f32, 0u32), (r, 1.0f32, 1u32)] {
            let t = (x_wall - ray.origin.x) / ray.dir().x;
            if t >= 0.0 && t <= max_dist {
                let y = ray.origin.y + ray.dir().y * t;
                if y.abs() <= hh {
                    if best.is_none_or(|b| t < b.distance) {
                        best = Some(LocalRayHit2d {
                            distance: t,
                            point: Vec2::new(x_wall, y),
                            normal: Vec2::new(sign, 0.0),
                            feature: FeatureId::Edge(feat),
                        });
                    }
                }
            }
        }
    }

    // 2. End cap circles at (0, -hh) and (0, +hh).
    for &(cy, v_idx) in &[(-hh, 0u32), (hh, 1u32)] {
        let shifted_ray = Ray2d::new_unchecked(ray.origin - Vec2::new(0.0, cy), ray.dir());
        if let Some(hit) = raycast_circle_local(r, shifted_ray, max_dist) {
            if best.is_none_or(|b| hit.distance < b.distance) {
                best = Some(LocalRayHit2d {
                    distance: hit.distance,
                    point: hit.point + Vec2::new(0.0, cy),
                    normal: hit.normal,
                    feature: FeatureId::Vertex(v_idx),
                });
            }
        }
    }

    best
}

fn raycast_segment_local(seg: Segment2d, ray: Ray2d, max_dist: f32) -> Option<LocalRayHit2d> {
    let v1 = ray.origin - seg.a;
    let v2 = seg.b - seg.a;
    let v3 = Vec2::new(-ray.dir().y, ray.dir().x);

    let denom = v2.dot(v3);
    if denom.abs() < 1e-10 {
        return None;
    }

    let t = v2.perp_dot(v1) / denom;
    let u = v1.dot(v3) / denom;
    if t >= 0.0 && t <= max_dist && (0.0..=1.0).contains(&u) {
        let mut normal = Vec2::new(v2.y, -v2.x).normalize_or(Vec2::Y);
        if normal.dot(ray.dir()) > 0.0 {
            normal = -normal;
        }
        Some(LocalRayHit2d {
            distance: t,
            point: ray.point_at(t),
            normal,
            feature: FeatureId::Edge(0),
        })
    } else {
        None
    }
}

fn raycast_convex_poly_local(
    poly: &ConvexPolygon2d,
    ray: Ray2d,
    max_dist: f32,
) -> Option<LocalRayHit2d> {
    let verts = poly.vertices();
    let norms = poly.normals();

    let mut t_enter = 0.0f32;
    let mut t_exit = max_dist;
    let mut hit_edge: Option<usize> = None;

    for i in 0..verts.len() {
        let n = norms[i];
        let num = (verts[i] - ray.origin).dot(n);
        let denom = ray.dir().dot(n);

        if denom.abs() < 1e-12 {
            // Parallel to edge; if outside, miss.
            if num < 0.0 {
                return None;
            }
        } else {
            let t = num / denom;
            if denom < 0.0 {
                // Entering half-space.
                if t > t_enter {
                    t_enter = t;
                    hit_edge = Some(i);
                }
            } else {
                // Exiting half-space.
                if t < t_exit {
                    t_exit = t;
                }
            }
            if t_enter > t_exit {
                return None;
            }
        }
    }

    if let Some(edge_idx) = hit_edge {
        Some(LocalRayHit2d {
            distance: t_enter,
            point: ray.point_at(t_enter),
            normal: norms[edge_idx],
            feature: FeatureId::Edge(edge_idx as u32),
        })
    } else {
        // Started inside polygon.
        Some(LocalRayHit2d {
            distance: 0.0,
            point: ray.origin,
            normal: -ray.dir(),
            feature: FeatureId::Face(0),
        })
    }
}

// ============================================================================
// Pairwise Analytic Contact / Penetration Tests (Normal points B -> A)
// ============================================================================

/// Circle A vs Circle B.
#[must_use]
pub fn circle_vs_circle(a: Circle2d, pose_a: Pose2d, b: Circle2d, pose_b: Pose2d) -> Option<Contact2d> {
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
        (Vec2::Y, 0.0)
    };
    let depth = r_sum - dist;
    let point = pose_b.translation + normal * (b.radius - depth * 0.5);
    Some(Contact2d {
        point,
        normal,
        penetration_depth: depth,
        feature_a: FeatureId::Face(0),
        feature_b: FeatureId::Face(0),
    })
}

/// Axis-aligned AABB A vs AABB B.
#[must_use]
pub fn aabb_vs_aabb(a: Aabb2d, b: Aabb2d) -> Option<Contact2d> {
    let ca = a.center();
    let cb = b.center();
    let ha = a.half_extents();
    let hb = b.half_extents();
    let diff = ca - cb;
    let overlap_x = (ha.x + hb.x) - diff.x.abs();
    if overlap_x < 0.0 {
        return None;
    }
    let overlap_y = (ha.y + hb.y) - diff.y.abs();
    if overlap_y < 0.0 {
        return None;
    }

    if overlap_x < overlap_y {
        let sign = if diff.x >= 0.0 { 1.0 } else { -1.0 };
        let normal = Vec2::new(sign, 0.0);
        let px = cb.x + sign * hb.x;
        let py = ca.y.clamp(b.min.y, b.max.y);
        Some(Contact2d {
            point: Vec2::new(px, py),
            normal,
            penetration_depth: overlap_x,
            feature_a: FeatureId::Edge(if sign > 0.0 { 0 } else { 1 }),
            feature_b: FeatureId::Edge(if sign > 0.0 { 1 } else { 0 }),
        })
    } else {
        let sign = if diff.y >= 0.0 { 1.0 } else { -1.0 };
        let normal = Vec2::new(0.0, sign);
        let px = ca.x.clamp(b.min.x, b.max.x);
        let py = cb.y + sign * hb.y;
        Some(Contact2d {
            point: Vec2::new(px, py),
            normal,
            penetration_depth: overlap_y,
            feature_a: FeatureId::Edge(if sign > 0.0 { 2 } else { 3 }),
            feature_b: FeatureId::Edge(if sign > 0.0 { 3 } else { 2 }),
        })
    }
}

/// Circle A vs Box (OBB/AABB) B.
#[must_use]
pub fn circle_vs_box(
    circle: Circle2d,
    pose_a: Pose2d,
    half_extents_b: Vec2,
    pose_b: Pose2d,
) -> Option<Contact2d> {
    let he = half_extents_b.abs();
    let r = circle.radius.max(0.0);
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
        let world_n = pose_b.rotate_vec(local_n);
        let world_pt = pose_b.transform_point(clamped);
        Some(Contact2d {
            point: world_pt,
            normal: world_n,
            penetration_depth: r - dist,
            feature_a: FeatureId::Face(0),
            feature_b: FeatureId::Edge(0),
        })
    } else {
        // Circle center is inside the box; push out along nearest face.
        let dx = he.x - local_c.x.abs();
        let dy = he.y - local_c.y.abs();
        let (local_n, depth, edge_id) = if dx < dy {
            let s = if local_c.x >= 0.0 { 1.0 } else { -1.0 };
            (Vec2::new(s, 0.0), dx + r, if s > 0.0 { 1 } else { 0 })
        } else {
            let s = if local_c.y >= 0.0 { 1.0 } else { -1.0 };
            (Vec2::new(0.0, s), dy + r, if s > 0.0 { 3 } else { 2 })
        };
        let world_n = pose_b.rotate_vec(local_n);
        let world_pt = pose_b.transform_point(local_c);
        Some(Contact2d {
            point: world_pt,
            normal: world_n,
            penetration_depth: depth,
            feature_a: FeatureId::Face(0),
            feature_b: FeatureId::Edge(edge_id),
        })
    }
}

/// Segment A vs Circle B.
#[must_use]
pub fn segment_vs_circle(
    seg: Segment2d,
    pose_a: Pose2d,
    circle: Circle2d,
    pose_b: Pose2d,
) -> Option<Contact2d> {
    let (a, b) = seg.world_endpoints(pose_a);
    let (cp, t) = closest_point_on_segment_2d(pose_b.translation, a, b);
    let diff = cp - pose_b.translation; // B -> A
    let dist_sq = diff.length_squared();
    let r = circle.radius.max(0.0);
    if dist_sq > r * r {
        return None;
    }
    let (normal, dist) = if dist_sq > 1e-12 {
        let d = dist_sq.sqrt();
        (diff / d, d)
    } else {
        let edge = b - a;
        (Vec2::new(-edge.y, edge.x).normalize_or(Vec2::Y), 0.0)
    };
    let feat_a = if t <= 0.0 {
        FeatureId::Vertex(0)
    } else if t >= 1.0 {
        FeatureId::Vertex(1)
    } else {
        FeatureId::Edge(0)
    };
    Some(Contact2d {
        point: cp,
        normal,
        penetration_depth: r - dist,
        feature_a: feat_a,
        feature_b: FeatureId::Face(0),
    })
}

/// Capsule A vs Circle B.
#[must_use]
pub fn capsule_vs_circle(
    cap: Capsule2d,
    pose_a: Pose2d,
    circle: Circle2d,
    pose_b: Pose2d,
) -> Option<Contact2d> {
    let (a, b) = cap.world_endpoints(pose_a);
    let (cp, t) = closest_point_on_segment_2d(pose_b.translation, a, b);
    let r_sum = cap.radius.max(0.0) + circle.radius.max(0.0);
    let diff = cp - pose_b.translation;
    let dist_sq = diff.length_squared();
    if dist_sq > r_sum * r_sum {
        return None;
    }
    let (normal, dist) = if dist_sq > 1e-12 {
        let d = dist_sq.sqrt();
        (diff / d, d)
    } else {
        (Vec2::Y, 0.0)
    };
    let depth = r_sum - dist;
    let feat_a = if t <= 0.0 {
        FeatureId::Vertex(0)
    } else if t >= 1.0 {
        FeatureId::Vertex(1)
    } else {
        FeatureId::Edge(0)
    };
    Some(Contact2d {
        point: pose_b.translation + normal * (circle.radius - depth * 0.5),
        normal,
        penetration_depth: depth,
        feature_a: feat_a,
        feature_b: FeatureId::Face(0),
    })
}

/// Segment A vs Capsule B.
#[must_use]
pub fn segment_vs_capsule(
    seg: Segment2d,
    pose_a: Pose2d,
    cap: Capsule2d,
    pose_b: Pose2d,
) -> Option<Contact2d> {
    let (a0, a1) = seg.world_endpoints(pose_a);
    let (b0, b1) = cap.world_endpoints(pose_b);
    let (pa, pb, s, t) = closest_points_segment_segment_2d(a0, a1, b0, b1);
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
        let edge = a1 - a0;
        (Vec2::new(-edge.y, edge.x).normalize_or(Vec2::Y), 0.0)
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
    Some(Contact2d {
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
    a: Capsule2d,
    pose_a: Pose2d,
    b: Capsule2d,
    pose_b: Pose2d,
) -> Option<Contact2d> {
    let (a0, a1) = a.world_endpoints(pose_a);
    let (b0, b1) = b.world_endpoints(pose_b);
    let (pa, pb, s, t) = closest_points_segment_segment_2d(a0, a1, b0, b1);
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
        (Vec2::Y, 0.0)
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
    Some(Contact2d {
        point: pb + normal * (b.radius - depth * 0.5),
        normal,
        penetration_depth: depth,
        feature_a: feat_a,
        feature_b: feat_b,
    })
}

/// Capsule A vs Box (OBB/AABB) B.
#[must_use]
pub fn capsule_vs_box(
    cap: Capsule2d,
    pose_a: Pose2d,
    half_extents_b: Vec2,
    pose_b: Pose2d,
) -> Option<Contact2d> {
    // Transform capsule segment into box-local space.
    let (wa, wb) = cap.world_endpoints(pose_a);
    let la = pose_b.inverse_transform_point(wa);
    let lb = pose_b.inverse_transform_point(wb);
    let he = half_extents_b.abs();
    let r = cap.radius.max(0.0);

    // Closest point between segment [la, lb] and local AABB [-he, +he].
    // Candidate points: endpoints, box corners projected onto segment, and segment intersections with box edges.
    let box_verts = [
        Vec2::new(-he.x, -he.y),
        Vec2::new(he.x, -he.y),
        Vec2::new(he.x, he.y),
        Vec2::new(-he.x, he.y),
    ];

    let mut best_dist_sq = f32::INFINITY;
    let mut best_seg_pt = la;
    let mut best_box_pt = la.clamp(-he, he);

    // Check segment endpoints against box.
    for &p in &[la, lb] {
        let clamped = p.clamp(-he, he);
        let d_sq = (p - clamped).length_squared();
        if d_sq < best_dist_sq {
            best_dist_sq = d_sq;
            best_seg_pt = p;
            best_box_pt = clamped;
        }
    }

    // Check segment against each of the 4 box edges.
    for i in 0..4 {
        let e0 = box_verts[i];
        let e1 = box_verts[(i + 1) % 4];
        let (ps, pe, _, _) = closest_points_segment_segment_2d(la, lb, e0, e1);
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
        Some(Contact2d {
            point: pose_b.transform_point(best_box_pt),
            normal: pose_b.rotate_vec(local_n),
            penetration_depth: r - dist,
            feature_a: FeatureId::Edge(0),
            feature_b: FeatureId::Edge(0),
        })
    } else {
        // Segment intersects or lies inside box; find minimum separation along box axes or segment normal.
        let mid = (la + lb) * 0.5;
        let dx_pos = he.x - la.x.min(lb.x);
        let dx_neg = he.x + la.x.max(lb.x);
        let dy_pos = he.y - la.y.min(lb.y);
        let dy_neg = he.y + la.y.max(lb.y);

        let candidates = [
            (Vec2::X, dx_pos + r, 1u32),
            (-Vec2::X, dx_neg + r, 0u32),
            (Vec2::Y, dy_pos + r, 3u32),
            (-Vec2::Y, dy_neg + r, 2u32),
        ];
        let mut best = candidates[0];
        for c in candidates.iter().skip(1) {
            if c.1 < best.1 {
                best = *c;
            }
        }
        Some(Contact2d {
            point: pose_b.transform_point(mid.clamp(-he, he)),
            normal: pose_b.rotate_vec(best.0),
            penetration_depth: best.1,
            feature_a: FeatureId::Edge(0),
            feature_b: FeatureId::Edge(best.2),
        })
    }
}

/// ConvexPolygon A vs Circle B.
#[must_use]
pub fn convex_poly_vs_circle(
    poly: &ConvexPolygon2d,
    pose_a: Pose2d,
    circle: Circle2d,
    pose_b: Pose2d,
) -> Option<Contact2d> {
    let r = circle.radius.max(0.0);
    let local_c = pose_a.inverse_transform_point(pose_b.translation);
    let verts = poly.vertices();
    let norms = poly.normals();

    // Check if circle center is inside polygon by finding max signed edge distance.
    let mut max_sep = f32::NEG_INFINITY;
    let mut best_edge = 0usize;
    for i in 0..verts.len() {
        let sep = (local_c - verts[i]).dot(norms[i]);
        if sep > r {
            return None;
        }
        if sep > max_sep {
            max_sep = sep;
            best_edge = i;
        }
    }

    if max_sep <= 0.0 {
        // Circle center is inside polygon. Normal B -> A is -edge_normal.
        let local_n = -norms[best_edge];
        let depth = r - max_sep;
        let world_n = pose_a.rotate_vec(local_n);
        let world_pt = pose_b.translation + world_n * (r - depth * 0.5);
        return Some(Contact2d {
            point: world_pt,
            normal: world_n,
            penetration_depth: depth,
            feature_a: FeatureId::Edge(best_edge as u32),
            feature_b: FeatureId::Face(0),
        });
    }

    // Circle center is outside; find closest point on polygon boundary.
    let mut best_dist_sq = f32::INFINITY;
    let mut best_pt = verts[0];
    let mut best_feat = FeatureId::Edge(0);
    for i in 0..verts.len() {
        let a = verts[i];
        let b = verts[(i + 1) % verts.len()];
        let (cp, t) = closest_point_on_segment_2d(local_c, a, b);
        let d_sq = (local_c - cp).length_squared();
        if d_sq < best_dist_sq {
            best_dist_sq = d_sq;
            best_pt = cp;
            best_feat = if t <= 0.0 {
                FeatureId::Vertex(i as u32)
            } else if t >= 1.0 {
                FeatureId::Vertex(((i + 1) % verts.len()) as u32)
            } else {
                FeatureId::Edge(i as u32)
            };
        }
    }

    if best_dist_sq > r * r {
        return None;
    }
    let dist = best_dist_sq.sqrt();
    // Vector from circle center (B) to polygon closest point (A).
    let local_n = if dist > 1e-12 {
        (best_pt - local_c) / dist
    } else {
        -norms[best_edge]
    };
    Some(Contact2d {
        point: pose_a.transform_point(best_pt),
        normal: pose_a.rotate_vec(local_n),
        penetration_depth: r - dist,
        feature_a: best_feat,
        feature_b: FeatureId::Face(0),
    })
}

/// ConvexPolygon A vs ConvexPolygon B via 2D SAT.
#[must_use]
pub fn convex_poly_vs_convex_poly(
    a: &ConvexPolygon2d,
    pose_a: Pose2d,
    b: &ConvexPolygon2d,
    pose_b: Pose2d,
) -> Option<Contact2d> {
    let (sep_a, edge_a, v_b) = sat_max_separation_2d(a, pose_a, b, pose_b);
    if sep_a > 0.0 {
        return None;
    }
    let (sep_b, edge_b, v_a) = sat_max_separation_2d(b, pose_b, a, pose_a);
    if sep_b > 0.0 {
        return None;
    }

    if sep_a >= sep_b {
        // Separating axis is edge_a on A (outward normal points A -> B, so B -> A is -n).
        let n_a_to_b = pose_a.rotate_vec(a.normals()[edge_a]);
        let pt = pose_b.transform_point(b.vertices()[v_b]);
        Some(Contact2d {
            point: pt,
            normal: -n_a_to_b,
            penetration_depth: -sep_a,
            feature_a: FeatureId::Edge(edge_a as u32),
            feature_b: FeatureId::Vertex(v_b as u32),
        })
    } else {
        // Separating axis is edge_b on B (outward normal points B -> A).
        let n_b_to_a = pose_b.rotate_vec(b.normals()[edge_b]);
        let pt = pose_a.transform_point(a.vertices()[v_a]);
        Some(Contact2d {
            point: pt,
            normal: n_b_to_a,
            penetration_depth: -sep_b,
            feature_a: FeatureId::Vertex(v_a as u32),
            feature_b: FeatureId::Edge(edge_b as u32),
        })
    }
}

/// Helper: finds maximum separation along edges of `ref_poly` against `inc_poly`.
/// Returns `(max_separation, ref_edge_index, inc_deepest_vertex_index)`.
fn sat_max_separation_2d(
    ref_poly: &ConvexPolygon2d,
    ref_pose: Pose2d,
    inc_poly: &ConvexPolygon2d,
    inc_pose: Pose2d,
) -> (f32, usize, usize) {
    let mut best_sep = f32::NEG_INFINITY;
    let mut best_edge = 0usize;
    let mut best_inc_v = 0usize;

    for i in 0..ref_poly.vertices().len() {
        let world_n = ref_pose.rotate_vec(ref_poly.normals()[i]);
        let world_v = ref_pose.transform_point(ref_poly.vertices()[i]);

        // Deepest vertex on inc_poly along -world_n.
        let local_neg_n = inc_pose.inverse_rotate_vec(-world_n);
        let (inc_idx, inc_local_v) = inc_poly.support_local(local_neg_n);
        let inc_world_v = inc_pose.transform_point(inc_local_v);

        let sep = (inc_world_v - world_v).dot(world_n);
        if sep > best_sep {
            best_sep = sep;
            best_edge = i;
            best_inc_v = inc_idx;
        }
    }

    (best_sep, best_edge, best_inc_v)
}

#[inline]
fn flip_contact_2d(mut c: Contact2d) -> Contact2d {
    c.normal = -c.normal;
    std::mem::swap(&mut c.feature_a, &mut c.feature_b);
    c
}

fn box_as_poly_2d(he: Vec2) -> ConvexPolygon2d {
    let he = he.abs();
    ConvexPolygon2d::from_ccw_vertices(vec![
        Vec2::new(-he.x, -he.y),
        Vec2::new(he.x, -he.y),
        Vec2::new(he.x, he.y),
        Vec2::new(-he.x, he.y),
    ])
    .expect("valid box polygon")
}

/// Unified analytic narrowphase dispatcher for 2D primitive shape pairs.
/// Returns `Some(Contact2d)` with normal pointing from B toward A if overlapping.
/// Returns `None` if separated or if the pair is not covered by analytic fast paths (e.g. Compound).
#[must_use]
pub fn analytic_contact_2d(
    a: &Shape2d,
    pose_a: Pose2d,
    b: &Shape2d,
    pose_b: Pose2d,
) -> Option<Contact2d> {
    match (a, b) {
        (Shape2d::Circle(ca), Shape2d::Circle(cb)) => circle_vs_circle(*ca, pose_a, *cb, pose_b),

        (Shape2d::Box { half_extents: ha }, Shape2d::Box { half_extents: hb }) => {
            if pose_a.rotation == 0.0 && pose_b.rotation == 0.0 {
                aabb_vs_aabb(
                    Aabb2d::from_center_half_extents(pose_a.translation, *ha),
                    Aabb2d::from_center_half_extents(pose_b.translation, *hb),
                )
            } else {
                let pa = box_as_poly_2d(*ha);
                let pb = box_as_poly_2d(*hb);
                convex_poly_vs_convex_poly(&pa, pose_a, &pb, pose_b)
            }
        }

        (Shape2d::Circle(c), Shape2d::Box { half_extents }) => {
            circle_vs_box(*c, pose_a, *half_extents, pose_b)
        }
        (Shape2d::Box { half_extents }, Shape2d::Circle(c)) => {
            circle_vs_box(*c, pose_b, *half_extents, pose_a).map(flip_contact_2d)
        }

        (Shape2d::Capsule(cap), Shape2d::Circle(c)) => capsule_vs_circle(*cap, pose_a, *c, pose_b),
        (Shape2d::Circle(c), Shape2d::Capsule(cap)) => {
            capsule_vs_circle(*cap, pose_b, *c, pose_a).map(flip_contact_2d)
        }

        (Shape2d::Capsule(cap), Shape2d::Box { half_extents }) => {
            capsule_vs_box(*cap, pose_a, *half_extents, pose_b)
        }
        (Shape2d::Box { half_extents }, Shape2d::Capsule(cap)) => {
            capsule_vs_box(*cap, pose_b, *half_extents, pose_a).map(flip_contact_2d)
        }

        (Shape2d::Capsule(ca), Shape2d::Capsule(cb)) => {
            capsule_vs_capsule(*ca, pose_a, *cb, pose_b)
        }

        (Shape2d::Segment(seg), Shape2d::Circle(c)) => segment_vs_circle(*seg, pose_a, *c, pose_b),
        (Shape2d::Circle(c), Shape2d::Segment(seg)) => {
            segment_vs_circle(*seg, pose_b, *c, pose_a).map(flip_contact_2d)
        }

        (Shape2d::Segment(seg), Shape2d::Capsule(cap)) => {
            segment_vs_capsule(*seg, pose_a, *cap, pose_b)
        }
        (Shape2d::Capsule(cap), Shape2d::Segment(seg)) => {
            segment_vs_capsule(*seg, pose_b, *cap, pose_a).map(flip_contact_2d)
        }

        (Shape2d::ConvexPolygon(poly), Shape2d::Circle(c)) => {
            convex_poly_vs_circle(poly, pose_a, *c, pose_b)
        }
        (Shape2d::Circle(c), Shape2d::ConvexPolygon(poly)) => {
            convex_poly_vs_circle(poly, pose_b, *c, pose_a).map(flip_contact_2d)
        }

        (Shape2d::ConvexPolygon(pa), Shape2d::ConvexPolygon(pb)) => {
            convex_poly_vs_convex_poly(pa, pose_a, pb, pose_b)
        }
        (Shape2d::ConvexPolygon(pa), Shape2d::Box { half_extents: hb }) => {
            let pb = box_as_poly_2d(*hb);
            convex_poly_vs_convex_poly(pa, pose_a, &pb, pose_b)
        }
        (Shape2d::Box { half_extents: ha }, Shape2d::ConvexPolygon(pb)) => {
            let pa = box_as_poly_2d(*ha);
            convex_poly_vs_convex_poly(&pa, pose_a, pb, pose_b)
        }

        _ => None,
    }
}
