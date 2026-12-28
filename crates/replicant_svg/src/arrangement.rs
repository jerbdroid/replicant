//! Explicit curve intersection, splitting, planar arrangement construction,
//! and SVG `NonZero` / `EvenOdd` face-boundary classification.
//!
//! All intersection finding and winding evaluation runs in `f64` (`DVec2`) for
//! numerical stability on grazing/tangential intersections and near-coincident
//! contours, emitting strictly oriented, non-intersecting boundary edges where
//! the filled region is always on the **left** side (positive `perp_dot` side)
//! of each directed edge.

use std::collections::HashMap;

use glam::{DVec2, Vec2};

use crate::ir::{SvgContour, SvgFillRule, SvgSegment};

/// A normalized planar curve segment in `f64` (strictly X- and Y-monotone for `Quad`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlanarSeg {
    Line { p0: DVec2, p1: DVec2 },
    Quad { p0: DVec2, p1: DVec2, p2: DVec2 },
}

/// An oriented boundary edge separating a filled face (LEFT, positive `perp_dot`)
/// from an empty face (RIGHT, negative `perp_dot`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundaryEdge {
    /// True exterior straight boundary edge (eligible for straight-edge AA fringe).
    Line { p0: Vec2, p1: Vec2 },
    /// Quadratic Bézier curve boundary bulging **outward** into the empty side.
    /// Interior polygon uses chord `p0 -> p2`; Loop-Blinn triangle `(p0, p1, p2)` fills `u^2 - v <= 0`.
    CurveConvex { p0: Vec2, p1: Vec2, p2: Vec2 },
    /// Quadratic Bézier curve boundary bulging **inward** into the filled side.
    /// Interior polygon uses control legs `p0 -> p1 -> p2`; Loop-Blinn triangle `(p0, p1, p2)` fills `u^2 - v >= 0`.
    CurveConcave { p0: Vec2, p1: Vec2, p2: Vec2 },
}

/// Result of running the planar arrangement on a path's contours.
#[derive(Debug, Clone, Default)]
pub struct PlanarArrangementResult {
    /// Strictly oriented boundary edges (`filled` on left, `empty` on right).
    pub boundary_edges: Vec<BoundaryEdge>,
    /// Closed boundary loops assembled from `boundary_edges`, ready for interior triangulation.
    /// Each loop is a sequence of indices into `boundary_edges`.
    pub boundary_loops: Vec<Vec<usize>>,
}

#[derive(Debug, Clone, Copy)]
struct Aabb64 {
    min: DVec2,
    max: DVec2,
}

impl Aabb64 {
    #[inline]
    fn from_points(pts: &[DVec2]) -> Self {
        let mut min = DVec2::splat(f64::INFINITY);
        let mut max = DVec2::splat(f64::NEG_INFINITY);
        for &p in pts {
            min = min.min(p);
            max = max.max(p);
        }
        Self { min, max }
    }

    #[inline]
    fn intersects(&self, other: &Self, pad: f64) -> bool {
        self.min.x - pad <= other.max.x
            && self.max.x + pad >= other.min.x
            && self.min.y - pad <= other.max.y
            && self.max.y + pad >= other.min.y
    }
}

impl PlanarSeg {
    #[inline]
    pub fn start(&self) -> DVec2 {
        match *self {
            Self::Line { p0, .. } | Self::Quad { p0, .. } => p0,
        }
    }

    #[inline]
    pub fn end(&self) -> DVec2 {
        match *self {
            Self::Line { p1, .. } => p1,
            Self::Quad { p2, .. } => p2,
        }
    }

    #[inline]
    pub fn reversed(&self) -> Self {
        match *self {
            Self::Line { p0, p1 } => Self::Line { p0: p1, p1: p0 },
            Self::Quad { p0, p1, p2 } => Self::Quad {
                p0: p2,
                p1,
                p2: p0,
            },
        }
    }

    #[inline]
    pub fn eval(&self, t: f64) -> DVec2 {
        match *self {
            Self::Line { p0, p1 } => p0.lerp(p1, t),
            Self::Quad { p0, p1, p2 } => {
                let u = 1.0 - t;
                p0 * (u * u) + p1 * (2.0 * u * t) + p2 * (t * t)
            }
        }
    }

    #[inline]
    pub fn tangent(&self, t: f64) -> DVec2 {
        match *self {
            Self::Line { p0, p1 } => p1 - p0,
            Self::Quad { p0, p1, p2 } => (p1 - p0) * (2.0 * (1.0 - t)) + (p2 - p1) * (2.0 * t),
        }
    }

    #[inline]
    fn control_aabb(&self) -> Aabb64 {
        match *self {
            Self::Line { p0, p1 } => Aabb64::from_points(&[p0, p1]),
            Self::Quad { p0, p1, p2 } => Aabb64::from_points(&[p0, p1, p2]),
        }
    }

    #[inline]
    pub fn sub_segment(&self, t0: f64, t1: f64) -> Self {
        match *self {
            Self::Line { p0, p1 } => Self::Line {
                p0: p0.lerp(p1, t0),
                p1: p0.lerp(p1, t1),
            },
            Self::Quad { p0, p1, p2 } => {
                // Split at t0, take right half, then split at (t1 - t0) / (1 - t0).
                let (_, right) = split_quad(p0, p1, p2, t0);
                let u = if (1.0 - t0).abs() < 1e-15 {
                    1.0
                } else {
                    ((t1 - t0) / (1.0 - t0)).clamp(0.0, 1.0)
                };
                let (mid, _) = split_quad(right.0, right.1, right.2, u);
                Self::Quad {
                    p0: mid.0,
                    p1: mid.1,
                    p2: mid.2,
                }
            }
        }
    }

    fn min_distance_to_point(&self, p: DVec2) -> f64 {
        match *self {
            Self::Line { p0, p1 } => point_to_segment_dist(p, p0, p1),
            Self::Quad { p0, p1, p2 } => {
                // Sample-bracketed golden/Newton refinement (fast & exact enough for probe clearance).
                let mut best_d2 = f64::INFINITY;
                let mut best_t = 0.5;
                const SAMPLES: usize = 8;
                for i in 0..=SAMPLES {
                    let t = i as f64 / SAMPLES as f64;
                    let d2 = self.eval(t).distance_squared(p);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_t = t;
                    }
                }
                // Local binary search around best_t
                let mut lo = (best_t - 1.0 / SAMPLES as f64).max(0.0);
                let mut hi = (best_t + 1.0 / SAMPLES as f64).min(1.0);
                for _ in 0..16 {
                    let m1 = lo + (hi - lo) / 3.0;
                    let m2 = hi - (hi - lo) / 3.0;
                    if self.eval(m1).distance_squared(p) < self.eval(m2).distance_squared(p) {
                        hi = m2;
                    } else {
                        lo = m1;
                    }
                }
                let _ = (p0, p1, p2);
                self.eval(0.5 * (lo + hi)).distance(p)
            }
        }
    }
}

#[inline]
fn split_quad(p0: DVec2, p1: DVec2, p2: DVec2, t: f64) -> ((DVec2, DVec2, DVec2), (DVec2, DVec2, DVec2)) {
    let q0 = p0.lerp(p1, t);
    let q1 = p1.lerp(p2, t);
    let r = q0.lerp(q1, t);
    ((p0, q0, r), (r, q1, p2))
}

#[inline]
fn point_to_segment_dist(p: DVec2, a: DVec2, b: DVec2) -> f64 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 <= 1e-24 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

#[inline]
fn is_quad_collinear(p0: DVec2, p1: DVec2, p2: DVec2, eps: f64) -> bool {
    let chord = p2 - p0;
    let chord_len = chord.length();
    if chord_len <= eps {
        return true;
    }
    let area2 = (p1 - p0).perp_dot(chord).abs();
    let height = area2 / chord_len;
    height <= eps
}

/// Splits a quadratic at its X and Y extrema so every emitted quadratic is strictly
/// X-monotone and Y-monotone, and promotes near-collinear quadratics to `Line`.
fn push_monotone_quad(p0: DVec2, p1: DVec2, p2: DVec2, eps: f64, out: &mut Vec<PlanarSeg>) {
    if p0.distance(p2) <= eps && p0.distance(p1) <= eps {
        return;
    }
    if is_quad_collinear(p0, p1, p2, eps) {
        if p0.distance(p2) > eps {
            out.push(PlanarSeg::Line { p0, p1: p2 });
        }
        return;
    }

    let mut splits = [0.0_f64; 4];
    let mut n = 0usize;
    let dx_den = p0.x - 2.0 * p1.x + p2.x;
    if dx_den.abs() > 1e-12 {
        let tx = (p0.x - p1.x) / dx_den;
        if tx > 1e-7 && tx < 1.0 - 1e-7 {
            splits[n] = tx;
            n += 1;
        }
    }
    let dy_den = p0.y - 2.0 * p1.y + p2.y;
    if dy_den.abs() > 1e-12 {
        let ty = (p0.y - p1.y) / dy_den;
        if ty > 1e-7 && ty < 1.0 - 1e-7 {
            splits[n] = ty;
            n += 1;
        }
    }

    if n == 0 {
        out.push(PlanarSeg::Quad { p0, p1, p2 });
        return;
    }

    let ts = &mut splits[..n];
    ts.sort_by(|a, b| a.total_cmp(b));

    let full = PlanarSeg::Quad { p0, p1, p2 };
    let mut prev = 0.0;
    for &t in ts.iter() {
        if t - prev > 1e-7 {
            let sub = full.sub_segment(prev, t);
            push_if_non_degenerate(sub, eps, out);
            prev = t;
        }
    }
    if 1.0 - prev > 1e-7 {
        let sub = full.sub_segment(prev, 1.0);
        push_if_non_degenerate(sub, eps, out);
    }
}

fn push_if_non_degenerate(seg: PlanarSeg, eps: f64, out: &mut Vec<PlanarSeg>) {
    match seg {
        PlanarSeg::Line { p0, p1 } => {
            if p0.distance(p1) > eps {
                out.push(seg);
            }
        }
        PlanarSeg::Quad { p0, p1, p2 } => {
            if is_quad_collinear(p0, p1, p2, eps) {
                if p0.distance(p2) > eps {
                    out.push(PlanarSeg::Line { p0, p1: p2 });
                }
            } else {
                out.push(seg);
            }
        }
    }
}

/// Converts normalized [`SvgContour`]s into closed, X/Y-monotone [`PlanarSeg`]s,
/// approximating cubics with bounded object-space error `cubic_tolerance`.
pub fn normalize_contours_to_planar(
    contours: &[SvgContour],
    cubic_tolerance: f32,
) -> Vec<PlanarSeg> {
    let mut segs = Vec::new();
    let tol = cubic_tolerance.max(1e-6);
    let geom_eps = (tol as f64 * 1e-2).min(1e-7);

    for contour in contours {
        if contour.segments.is_empty() {
            continue;
        }
        let contour_start = contour.segments[0].start().as_dvec2();
        let mut last_end = contour_start;

        for seg in &contour.segments {
            match *seg {
                SvgSegment::Line { p0, p1 } => {
                    let a = p0.as_dvec2();
                    let b = p1.as_dvec2();
                    if a.distance(b) > geom_eps {
                        segs.push(PlanarSeg::Line { p0: a, p1: b });
                    }
                    last_end = b;
                }
                SvgSegment::Quadratic { p0, p1, p2 } => {
                    let a = p0.as_dvec2();
                    let b = p1.as_dvec2();
                    let c = p2.as_dvec2();
                    push_monotone_quad(a, b, c, geom_eps, &mut segs);
                    last_end = c;
                }
                SvgSegment::Cubic { p0, p1, p2, p3 } => {
                    let cubic = lyon_geom::CubicBezierSegment {
                        from: lyon_geom::point(p0.x as f64, p0.y as f64),
                        ctrl1: lyon_geom::point(p1.x as f64, p1.y as f64),
                        ctrl2: lyon_geom::point(p2.x as f64, p2.y as f64),
                        to: lyon_geom::point(p3.x as f64, p3.y as f64),
                    };
                    cubic.for_each_quadratic_bezier(tol as f64, &mut |q| {
                        push_monotone_quad(
                            DVec2::new(q.from.x, q.from.y),
                            DVec2::new(q.ctrl.x, q.ctrl.y),
                            DVec2::new(q.to.x, q.to.y),
                            geom_eps,
                            &mut segs,
                        );
                    });
                    last_end = p3.as_dvec2();
                }
            }
        }

        // Per SVG fill rules, open subpaths are implicitly closed by a straight line back to start.
        if last_end.distance(contour_start) > geom_eps {
            segs.push(PlanarSeg::Line {
                p0: last_end,
                p1: contour_start,
            });
        }
    }

    segs
}

// ---------------------------------------------------------------------------
// Explicit Intersection Detection (Line-Line, Line-Quad, Quad-Quad)
// ---------------------------------------------------------------------------

const PARAM_EPS: f64 = 1e-7;

fn record_split(splits: &mut Vec<f64>, t: f64) {
    if t > PARAM_EPS && t < 1.0 - PARAM_EPS {
        splits.push(t);
    }
}

fn intersect_line_line(
    a0: DVec2,
    a1: DVec2,
    b0: DVec2,
    b1: DVec2,
    eps: f64,
    out_a: &mut Vec<f64>,
    out_b: &mut Vec<f64>,
) {
    let da = a1 - a0;
    let db = b1 - b0;
    let denom = da.perp_dot(db);
    let r = b0 - a0;

    if denom.abs() > 1e-12 * da.length().max(1.0) * db.length().max(1.0) {
        let t = r.perp_dot(db) / denom;
        let u = r.perp_dot(da) / denom;
        let range = -PARAM_EPS..=1.0 + PARAM_EPS;
        if range.contains(&t) && range.contains(&u) {
            record_split(out_a, t.clamp(0.0, 1.0));
            record_split(out_b, u.clamp(0.0, 1.0));
        }
    } else {
        // Collinear check: distance from b0 to line A.
        let da_len2 = da.length_squared();
        let db_len2 = db.length_squared();
        if da_len2 <= 1e-24 || db_len2 <= 1e-24 {
            return;
        }
        let dist = r.perp_dot(da).abs() / da_len2.sqrt();
        if dist <= eps {
            // Project B's endpoints onto A and A's endpoints onto B.
            for pt in [b0, b1] {
                let t = (pt - a0).dot(da) / da_len2;
                record_split(out_a, t);
            }
            for pt in [a0, a1] {
                let u = (pt - b0).dot(db) / db_len2;
                record_split(out_b, u);
            }
        }
    }
}

fn solve_scalar_quadratic(a: f64, b: f64, c: f64) -> ([f64; 2], usize) {
    if a.abs() <= 1e-14 {
        if b.abs() <= 1e-14 {
            return ([0.0; 2], 0);
        }
        return ([-c / b, 0.0], 1);
    }
    let disc = b * b - 4.0 * a * c;
    if disc < -1e-12 * (b * b + (a * c).abs()).max(1.0) {
        return ([0.0; 2], 0);
    }
    if disc <= 0.0 {
        return ([-0.5 * b / a, 0.0], 1);
    }
    let sq = disc.sqrt();
    // Numerically stable quadratic roots
    let q = -0.5 * (b + b.signum() * sq);
    let r1 = if q.abs() > 1e-15 { q / a } else { (-b + sq) / (2.0 * a) };
    let r2 = if q.abs() > 1e-15 { c / q } else { (-b - sq) / (2.0 * a) };
    ([r1, r2], 2)
}

fn intersect_line_quad(
    l0: DVec2,
    l1: DVec2,
    q0: DVec2,
    q1: DVec2,
    q2: DVec2,
    out_l: &mut Vec<f64>,
    out_q: &mut Vec<f64>,
) {
    let dl = l1 - l0;
    let dl_len2 = dl.length_squared();
    if dl_len2 <= 1e-24 {
        return;
    }
    let n = DVec2::new(-dl.y, dl.x);

    // Substitute Q(t) = A*t^2 + B*t + C into dot(n, Q(t) - l0) = 0.
    let qa = q0 - 2.0 * q1 + q2;
    let qb = 2.0 * (q1 - q0);
    let qc = q0 - l0;

    let (roots, count) = solve_scalar_quadratic(n.dot(qa), n.dot(qb), n.dot(qc));
    let range = -PARAM_EPS..=1.0 + PARAM_EPS;
    for &t in &roots[..count] {
        if range.contains(&t) {
            let tc = t.clamp(0.0, 1.0);
            let pt = PlanarSeg::Quad {
                p0: q0,
                p1: q1,
                p2: q2,
            }
            .eval(tc);
            let u = (pt - l0).dot(dl) / dl_len2;
            if range.contains(&u) {
                record_split(out_l, u.clamp(0.0, 1.0));
                record_split(out_q, tc);
            }
        }
    }
}

/// Finds all intersections between two quadratic Bézier segments using `f64`
/// convex-hull / AABB subdivision with Newton-Raphson polishing, plus coincident-curve detection.
fn intersect_quad_quad(
    a: PlanarSeg,
    b: PlanarSeg,
    eps: f64,
    out_a: &mut Vec<f64>,
    out_b: &mut Vec<f64>,
) {
    // Coincident endpoint check: if endpoints of B lie on A (or vice versa), record their parameter.
    for pt in [b.start(), b.end()] {
        if let Some(t) = closest_param_on_quad_if_on_curve(a, pt, eps) {
            record_split(out_a, t);
        }
    }
    for pt in [a.start(), a.end()] {
        if let Some(u) = closest_param_on_quad_if_on_curve(b, pt, eps) {
            record_split(out_b, u);
        }
    }

    // Recursive subdivision stack: (t0, t1, u0, u1, depth)
    let mut stack: Vec<(f64, f64, f64, f64, u32)> = Vec::with_capacity(64);
    stack.push((0.0, 1.0, 0.0, 1.0, 0));

    let mut found: Vec<(f64, f64)> = Vec::new();
    const MAX_DEPTH: u32 = 44;
    const SUB_EPS: f64 = 1e-8;

    while let Some((t0, t1, u0, u1, depth)) = stack.pop() {
        let sa = a.sub_segment(t0, t1);
        let sb = b.sub_segment(u0, u1);
        if !sa.control_aabb().intersects(&sb.control_aabb(), eps * 0.25) {
            continue;
        }

        let dt = t1 - t0;
        let du = u1 - u0;
        let a_span = sa.start().distance(sa.end());
        let b_span = sb.start().distance(sb.end());

        if depth >= MAX_DEPTH || (dt < SUB_EPS && du < SUB_EPS) || (a_span < eps && b_span < eps) {
            // Polish with 2D Newton-Raphson from cell midpoint.
            let mut t = 0.5 * (t0 + t1);
            let mut u = 0.5 * (u0 + u1);
            for _ in 0..8 {
                let f = a.eval(t) - b.eval(u);
                if f.length_squared() < 1e-22 {
                    break;
                }
                let ta = a.tangent(t);
                let tb = b.tangent(u);
                let det = -ta.x * tb.y + ta.y * tb.x;
                if det.abs() < 1e-18 {
                    break;
                }
                let step_t = (-tb.y * f.x + tb.x * f.y) / det;
                let step_u = (-ta.y * f.x + ta.x * f.y) / det;
                let nt = (t - step_t).clamp(t0, t1);
                let nu = (u - step_u).clamp(u0, u1);
                if a.eval(nt).distance_squared(b.eval(nu)) < f.length_squared() {
                    t = nt;
                    u = nu;
                } else {
                    break;
                }
            }
            if a.eval(t).distance(b.eval(u)) <= eps * 2.0 {
                let duplicate = found
                    .iter()
                    .any(|&(ft, fu)| (ft - t).abs() < 1e-5 && (fu - u).abs() < 1e-5);
                if !duplicate {
                    found.push((t, u));
                    record_split(out_a, t);
                    record_split(out_b, u);
                }
            }
            continue;
        }

        if dt >= du {
            let tm = 0.5 * (t0 + t1);
            stack.push((t0, tm, u0, u1, depth + 1));
            stack.push((tm, t1, u0, u1, depth + 1));
        } else {
            let um = 0.5 * (u0 + u1);
            stack.push((t0, t1, u0, um, depth + 1));
            stack.push((t0, t1, um, u1, depth + 1));
        }
    }
}

fn closest_param_on_quad_if_on_curve(seg: PlanarSeg, pt: DVec2, eps: f64) -> Option<f64> {
    if !seg.control_aabb().intersects(&Aabb64 { min: pt, max: pt }, eps) {
        return None;
    }
    let mut best_t = 0.0;
    let mut best_d2 = f64::INFINITY;
    const SAMPLES: usize = 16;
    for i in 0..=SAMPLES {
        let t = i as f64 / SAMPLES as f64;
        let d2 = seg.eval(t).distance_squared(pt);
        if d2 < best_d2 {
            best_d2 = d2;
            best_t = t;
        }
    }
    let mut lo = (best_t - 1.0 / SAMPLES as f64).max(0.0);
    let mut hi = (best_t + 1.0 / SAMPLES as f64).min(1.0);
    for _ in 0..24 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if seg.eval(m1).distance_squared(pt) < seg.eval(m2).distance_squared(pt) {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    let t = 0.5 * (lo + hi);
    if seg.eval(t).distance(pt) <= eps {
        Some(t)
    } else {
        None
    }
}

/// Splits all segments at every pairwise intersection parameter.
fn split_at_intersections(segs: &[PlanarSeg], eps: f64) -> Vec<PlanarSeg> {
    let n = segs.len();
    let aabbs: Vec<Aabb64> = segs.iter().map(PlanarSeg::control_aabb).collect();
    let mut split_params: Vec<Vec<f64>> = vec![Vec::new(); n];

    for i in 0..n {
        for j in (i + 1)..n {
            if !aabbs[i].intersects(&aabbs[j], eps) {
                continue;
            }
            let (left, right) = split_params.split_at_mut(j);
            let out_i = &mut left[i];
            let out_j = &mut right[0];
            match (segs[i], segs[j]) {
                (PlanarSeg::Line { p0: a0, p1: a1 }, PlanarSeg::Line { p0: b0, p1: b1 }) => {
                    intersect_line_line(a0, a1, b0, b1, eps, out_i, out_j);
                }
                (
                    PlanarSeg::Line { p0: l0, p1: l1 },
                    PlanarSeg::Quad {
                        p0: q0,
                        p1: q1,
                        p2: q2,
                    },
                ) => {
                    intersect_line_quad(l0, l1, q0, q1, q2, out_i, out_j);
                }
                (
                    PlanarSeg::Quad {
                        p0: q0,
                        p1: q1,
                        p2: q2,
                    },
                    PlanarSeg::Line { p0: l0, p1: l1 },
                ) => {
                    intersect_line_quad(l0, l1, q0, q1, q2, out_j, out_i);
                }
                (qa @ PlanarSeg::Quad { .. }, qb @ PlanarSeg::Quad { .. }) => {
                    intersect_quad_quad(qa, qb, eps, out_i, out_j);
                }
            }
        }
    }

    let mut out = Vec::with_capacity(n);
    for (i, seg) in segs.iter().enumerate() {
        let params = &mut split_params[i];
        if params.is_empty() {
            out.push(*seg);
            continue;
        }
        params.sort_by(|a, b| a.total_cmp(b));
        let mut prev = 0.0;
        for &t in params.iter() {
            if t - prev > PARAM_EPS {
                let sub = seg.sub_segment(prev, t);
                push_if_non_degenerate(sub, eps * 0.5, &mut out);
                prev = t;
            }
        }
        if 1.0 - prev > PARAM_EPS {
            let sub = seg.sub_segment(prev, 1.0);
            push_if_non_degenerate(sub, eps * 0.5, &mut out);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Vertex Welding, Coincident Edge Merging, & Exact Winding Evaluation
// ---------------------------------------------------------------------------

struct VertexWelder {
    inv_cell: f64,
    eps: f64,
    vertices: Vec<DVec2>,
    grid: HashMap<(i64, i64), Vec<usize>>,
}

impl VertexWelder {
    fn new(eps: f64) -> Self {
        Self {
            inv_cell: 1.0 / eps.max(1e-9),
            eps,
            vertices: Vec::new(),
            grid: HashMap::new(),
        }
    }

    fn insert(&mut self, p: DVec2) -> usize {
        let cx = (p.x * self.inv_cell).floor() as i64;
        let cy = (p.y * self.inv_cell).floor() as i64;
        let eps2 = self.eps * self.eps;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(bucket) = self.grid.get(&(cx + dx, cy + dy)) {
                    for &vid in bucket {
                        if self.vertices[vid].distance_squared(p) <= eps2 {
                            return vid;
                        }
                    }
                }
            }
        }
        let id = self.vertices.len();
        self.vertices.push(p);
        self.grid.entry((cx, cy)).or_default().push(id);
        id
    }
}

#[derive(Debug, Clone, Copy)]
struct ArrangementEdge {
    seg: PlanarSeg,
    /// Net signed winding multiplicity (`+1` for `v0 -> v1`, `-1` for `v1 -> v0`).
    weight: i32,
}

/// Evaluates the exact horizontal ray-casting (+X ray) winding contribution of a
/// single strictly Y-monotone segment with signed `weight` at query point `q`.
fn ray_winding_contribution(seg: PlanarSeg, weight: i32, q: DVec2) -> i32 {
    if weight == 0 {
        return 0;
    }
    let y0 = seg.start().y;
    let y1 = seg.end().y;
    // Standard half-open Y interval rule avoids double-counting shared vertices.
    let (upward, y_min, y_max) = if y0 < y1 {
        (true, y0, y1)
    } else if y1 < y0 {
        (false, y1, y0)
    } else {
        return 0;
    };
    if q.y < y_min || q.y >= y_max {
        return 0;
    }

    let x_hit = match seg {
        PlanarSeg::Line { p0, p1 } => {
            let t = (q.y - p0.y) / (p1.y - p0.y);
            p0.x + t * (p1.x - p0.x)
        }
        PlanarSeg::Quad { p0, p1, p2 } => {
            // Strictly Y-monotone quadratic -> unique root t in [0, 1] for y(t) == q.y.
            let a = p0.y - 2.0 * p1.y + p2.y;
            let b = 2.0 * (p1.y - p0.y);
            let c = p0.y - q.y;
            let (roots, count) = solve_scalar_quadratic(a, b, c);
            let mut hit_t = None;
            for &r in &roots[..count] {
                if (-1e-7..=1.0 + 1e-7).contains(&r) {
                    hit_t = Some(r.clamp(0.0, 1.0));
                    break;
                }
            }
            let Some(t) = hit_t else {
                return 0;
            };
            seg.eval(t).x
        }
    };

    if x_hit > q.x {
        if upward { weight } else { -weight }
    } else {
        0
    }
}

fn evaluate_winding(edges: &[ArrangementEdge], q: DVec2) -> i32 {
    let mut w = 0i32;
    for e in edges {
        w += ray_winding_contribution(e.seg, e.weight, q);
    }
    w
}

#[inline]
fn is_filled(winding: i32, rule: SvgFillRule) -> bool {
    match rule {
        SvgFillRule::NonZero => winding != 0,
        SvgFillRule::EvenOdd => winding.rem_euclid(2) != 0,
    }
}

/// Checks if a quadratic's control triangle `(p0, p1, p2)` overlaps any other boundary edge.
fn quad_control_triangle_overlaps_edge(
    p0: DVec2,
    p1: DVec2,
    p2: DVec2,
    other: PlanarSeg,
    eps: f64,
) -> bool {
    let tri_aabb = Aabb64::from_points(&[p0, p1, p2]);
    if !tri_aabb.intersects(&other.control_aabb(), eps) {
        return false;
    }
    // Check if other's midpoint or endpoints (excluding shared endpoints with p0/p2) lie inside triangle,
    // or if other's chord crosses the control legs (p0->p1, p1->p2) or chord (p0->p2).
    let pts = [other.start(), other.eval(0.5), other.end()];
    for pt in pts {
        if pt.distance(p0) <= eps || pt.distance(p2) <= eps {
            continue;
        }
        if point_in_triangle_inclusive(pt, p0, p1, p2, eps) {
            return true;
        }
    }
    let tri_edges = [(p0, p1), (p1, p2), (p2, p0)];
    let other_samples = match other {
        PlanarSeg::Line { p0: a, p1: b } => vec![(a, b)],
        PlanarSeg::Quad { p0: a, p1: b, p2: c } => vec![(a, b), (b, c), (a, c)],
    };
    for (ta, tb) in tri_edges {
        for &(oa, ob) in &other_samples {
            if segments_strictly_cross(ta, tb, oa, ob, eps) {
                return true;
            }
        }
    }
    false
}

fn point_in_triangle_inclusive(p: DVec2, a: DVec2, b: DVec2, c: DVec2, eps: f64) -> bool {
    let v0 = c - a;
    let v1 = b - a;
    let v2 = p - a;
    let dot00 = v0.dot(v0);
    let dot01 = v0.dot(v1);
    let dot02 = v0.dot(v2);
    let dot11 = v1.dot(v1);
    let dot12 = v1.dot(v2);
    let denom = dot00 * dot11 - dot01 * dot01;
    if denom.abs() <= 1e-20 {
        return false;
    }
    let inv = 1.0 / denom;
    let u = (dot11 * dot02 - dot01 * dot12) * inv;
    let v = (dot00 * dot12 - dot01 * dot02) * inv;
    u >= -eps && v >= -eps && (u + v) <= 1.0 + eps
}

fn segments_strictly_cross(a0: DVec2, a1: DVec2, b0: DVec2, b1: DVec2, eps: f64) -> bool {
    // Ignore shared endpoints
    if a0.distance(b0) <= eps
        || a0.distance(b1) <= eps
        || a1.distance(b0) <= eps
        || a1.distance(b1) <= eps
    {
        return false;
    }
    let da = a1 - a0;
    let db = b1 - b0;
    let denom = da.perp_dot(db);
    if denom.abs() <= 1e-16 {
        return false;
    }
    let r = b0 - a0;
    let t = r.perp_dot(db) / denom;
    let u = r.perp_dot(da) / denom;
    t > 1e-6 && t < 1.0 - 1e-6 && u > 1e-6 && u < 1.0 - 1e-6
}

/// Runs the full planar arrangement pipeline on `contours` under `fill_rule`:
/// 1. Normalize contours (cubic → quadratic with `cubic_tolerance`, X/Y-monotone splits).
/// 2. Detect all pairwise intersections & split segments at exact intersection parameters.
/// 3. Weld vertices & merge coincident half-edges into net signed winding multiplicity.
/// 4. Classify left/right face winding per edge using exact horizontal ray-casting.
/// 5. Retain true boundary edges oriented with `filled` on LEFT, isolate boundary curve
///    control triangles, and assemble closed boundary loops.
pub fn build_planar_arrangement(
    contours: &[SvgContour],
    fill_rule: SvgFillRule,
    cubic_tolerance: f32,
) -> PlanarArrangementResult {
    let raw_segs = normalize_contours_to_planar(contours, cubic_tolerance);
    if raw_segs.is_empty() {
        return PlanarArrangementResult::default();
    }

    // Scale-aware weld epsilon.
    let mut bounds = Aabb64 {
        min: DVec2::splat(f64::INFINITY),
        max: DVec2::splat(f64::NEG_INFINITY),
    };
    for s in &raw_segs {
        let b = s.control_aabb();
        bounds.min = bounds.min.min(b.min);
        bounds.max = bounds.max.max(b.max);
    }
    let extent = (bounds.max - bounds.min).max_element().max(1.0);
    let coord_scale = bounds
        .min
        .abs()
        .max(bounds.max.abs())
        .max_element()
        .max(extent)
        .max(1.0);
    // Must stay above `f32` ULP jitter at `coord_scale` so Inkscape/SVG `Z` closing
    // vertices weld cleanly instead of spawning microscopic inverted closing stubs.
    let weld_eps = (extent * 1e-5).max(coord_scale * 2e-6).max(1e-6);

    // Stage 1 & 2: Explicit curve intersection detection & splitting at actual parameters.
    let split_segs = split_at_intersections(&raw_segs, weld_eps);

    // Stage 3: Weld vertices and merge coincident edges with signed winding multiplicity.
    let mut welder = VertexWelder::new(weld_eps);
    let mut edges: Vec<ArrangementEdge> = Vec::new();
    let mut pair_buckets: HashMap<(usize, usize), Vec<usize>> = HashMap::new();

    for seg in split_segs {
        let v0 = welder.insert(seg.start());
        let v1 = welder.insert(seg.end());
        if v0 == v1 {
            continue;
        }
        let p0 = welder.vertices[v0];
        let p1 = welder.vertices[v1];
        let snapped = match seg {
            PlanarSeg::Line { .. } => PlanarSeg::Line { p0, p1 },
            PlanarSeg::Quad { p1: ctrl, .. } => PlanarSeg::Quad { p0, p1: ctrl, p2: p1 },
        };

        let (key, dir_sign, canonical_seg) = if v0 < v1 {
            ((v0, v1), 1i32, snapped)
        } else {
            ((v1, v0), -1i32, snapped.reversed())
        };

        let mid = canonical_seg.eval(0.5);
        let mut merged = false;
        if let Some(bucket) = pair_buckets.get(&key) {
            for &eid in bucket {
                if edges[eid].seg.eval(0.5).distance(mid) <= weld_eps * 2.0 {
                    edges[eid].weight += dir_sign;
                    merged = true;
                    break;
                }
            }
        }
        if !merged {
            let eid = edges.len();
            edges.push(ArrangementEdge {
                seg: canonical_seg,
                weight: dir_sign,
            });
            pair_buckets.entry(key).or_default().push(eid);
        }
    }

    // Remove cancelled coincident edges (`weight == 0`).
    edges.retain(|e| e.weight != 0);
    if edges.is_empty() {
        return PlanarArrangementResult::default();
    }

    // Stage 4: Classify left/right faces of every arrangement edge via exact winding evaluation.
    let mut oriented_segs: Vec<PlanarSeg> = Vec::new();
    for (ei, e) in edges.iter().enumerate() {
        let mid = e.seg.eval(0.5);
        let tan = e.seg.tangent(0.5);
        let tan_len = tan.length();
        if tan_len <= 1e-12 {
            continue;
        }
        // Left normal (positive perp_dot side: perp_dot(tan, left_n) = tan.x^2 + tan.y^2 > 0)
        let left_n = DVec2::new(-tan.y / tan_len, tan.x / tan_len);

        // Find clearance to nearest OTHER edge so probe points stay strictly inside adjacent faces.
        let mut min_dist = extent * 1e-3;
        for (oj, other) in edges.iter().enumerate() {
            if oj == ei {
                continue;
            }
            let d = other.seg.min_distance_to_point(mid);
            if d < min_dist {
                min_dist = d;
            }
        }
        let probe_dist = (min_dist * 0.25).max(weld_eps * 0.25);

        let w_left = evaluate_winding(&edges, mid + left_n * probe_dist);
        let w_right = evaluate_winding(&edges, mid - left_n * probe_dist);

        let left_filled = is_filled(w_left, fill_rule);
        let right_filled = is_filled(w_right, fill_rule);

        if left_filled && !right_filled {
            oriented_segs.push(e.seg);
        } else if !left_filled && right_filled {
            oriented_segs.push(e.seg.reversed());
        }
        // If left_filled == right_filled, this edge is internal or exterior-cancelling; discard.
    }

    if oriented_segs.is_empty() {
        return PlanarArrangementResult::default();
    }

    // Stage 5: Isolate surviving boundary curve control triangles from other boundary edges.
    // Because all actual intersections were already split in Stage 2, subdivision terminates cleanly.
    const MAX_ISOLATION_PASSES: usize = 8;
    for _ in 0..MAX_ISOLATION_PASSES {
        let mut next = Vec::with_capacity(oriented_segs.len());
        let mut any_split = false;
        for (i, &seg) in oriented_segs.iter().enumerate() {
            match seg {
                PlanarSeg::Line { .. } => next.push(seg),
                PlanarSeg::Quad { p0, p1, p2 } => {
                    let overlaps = oriented_segs.iter().enumerate().any(|(j, &other)| {
                        j != i && quad_control_triangle_overlaps_edge(p0, p1, p2, other, weld_eps)
                    });
                    if overlaps && p0.distance(p2) > weld_eps * 4.0 {
                        let (l, r) = split_quad(p0, p1, p2, 0.5);
                        next.push(PlanarSeg::Quad {
                            p0: l.0,
                            p1: l.1,
                            p2: l.2,
                        });
                        next.push(PlanarSeg::Quad {
                            p0: r.0,
                            p1: r.1,
                            p2: r.2,
                        });
                        any_split = true;
                    } else {
                        next.push(seg);
                    }
                }
            }
        }
        oriented_segs = next;
        if !any_split {
            break;
        }
    }

    // Convert oriented planar segments into typed BoundaryEdges (Convex vs Concave via perp_dot).
    let mut boundary_edges = Vec::with_capacity(oriented_segs.len());
    for seg in &oriented_segs {
        match *seg {
            PlanarSeg::Line { p0, p1 } => {
                boundary_edges.push(BoundaryEdge::Line {
                    p0: p0.as_vec2(),
                    p1: p1.as_vec2(),
                });
            }
            PlanarSeg::Quad { p0, p1, p2 } => {
                if is_quad_collinear(p0, p1, p2, weld_eps) {
                    boundary_edges.push(BoundaryEdge::Line {
                        p0: p0.as_vec2(),
                        p1: p2.as_vec2(),
                    });
                } else {
                    // Filled region is ALWAYS on the LEFT (positive perp_dot) of `p0 -> p2`.
                    // If `p1` is on the LEFT (`cross > 0`), curve bulges INWARD (CurveConcave).
                    // If `p1` is on the RIGHT (`cross < 0`), curve bulges OUTWARD (CurveConvex).
                    let cross = (p2 - p0).perp_dot(p1 - p0);
                    if cross > 0.0 {
                        boundary_edges.push(BoundaryEdge::CurveConcave {
                            p0: p0.as_vec2(),
                            p1: p1.as_vec2(),
                            p2: p2.as_vec2(),
                        });
                    } else {
                        boundary_edges.push(BoundaryEdge::CurveConvex {
                            p0: p0.as_vec2(),
                            p1: p1.as_vec2(),
                            p2: p2.as_vec2(),
                        });
                    }
                }
            }
        }
    }

    // Assemble closed boundary loops for interior triangulation.
    let boundary_loops = assemble_boundary_loops(&oriented_segs, weld_eps);

    PlanarArrangementResult {
        boundary_edges,
        boundary_loops,
    }
}

/// Computes the exact planar boolean **intersection** of `contours` (under `fill_rule`) with
/// one or more nested clip paths `(clip_contours, clip_fill_rule)`, returning strictly oriented
/// Loop-Blinn boundary edges and closed loops with zero stencil buffer required.
pub fn build_clipped_planar_arrangement(
    contours: &[SvgContour],
    fill_rule: SvgFillRule,
    clips: &[(&[SvgContour], SvgFillRule)],
    cubic_tolerance: f32,
) -> PlanarArrangementResult {
    if clips.is_empty() {
        return build_planar_arrangement(contours, fill_rule, cubic_tolerance);
    }

    let path_segs = normalize_contours_to_planar(contours, cubic_tolerance);
    if path_segs.is_empty() {
        return PlanarArrangementResult::default();
    }

    let mut clip_seg_sets: Vec<(Vec<PlanarSeg>, SvgFillRule)> = Vec::with_capacity(clips.len());
    for &(c_contours, c_rule) in clips {
        let cs = normalize_contours_to_planar(c_contours, cubic_tolerance);
        if cs.is_empty() {
            return PlanarArrangementResult::default();
        }
        clip_seg_sets.push((cs, c_rule));
    }

    // Build combined segment list so all path-vs-clip and clip-vs-clip intersections are split.
    let mut combined = path_segs.clone();
    for (cs, _) in &clip_seg_sets {
        combined.extend_from_slice(cs);
    }

    let mut bounds = Aabb64 {
        min: DVec2::splat(f64::INFINITY),
        max: DVec2::splat(f64::NEG_INFINITY),
    };
    for s in &combined {
        let b = s.control_aabb();
        bounds.min = bounds.min.min(b.min);
        bounds.max = bounds.max.max(b.max);
    }
    let extent = (bounds.max - bounds.min).max_element().max(1.0);
    let coord_scale = bounds
        .min
        .abs()
        .max(bounds.max.abs())
        .max_element()
        .max(extent)
        .max(1.0);
    // Must stay above `f32` ULP jitter at `coord_scale` so Inkscape/SVG `Z` closing
    // vertices weld cleanly instead of spawning microscopic inverted closing stubs.
    let weld_eps = (extent * 1e-5).max(coord_scale * 2e-6).max(1e-6);

    let split_all = split_at_intersections(&combined, weld_eps);

    // Deduplicate all candidate boundary edges.
    let mut welder = VertexWelder::new(weld_eps);
    let mut all_edges: Vec<ArrangementEdge> = Vec::new();
    let mut pair_buckets: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for seg in split_all {
        let v0 = welder.insert(seg.start());
        let v1 = welder.insert(seg.end());
        if v0 == v1 {
            continue;
        }
        let p0 = welder.vertices[v0];
        let p1 = welder.vertices[v1];
        let snapped = match seg {
            PlanarSeg::Line { .. } => PlanarSeg::Line { p0, p1 },
            PlanarSeg::Quad { p1: ctrl, .. } => PlanarSeg::Quad { p0, p1: ctrl, p2: p1 },
        };
        let (key, canonical_seg) = if v0 < v1 {
            ((v0, v1), snapped)
        } else {
            ((v1, v0), snapped.reversed())
        };
        let mid = canonical_seg.eval(0.5);
        let exists = pair_buckets.get(&key).is_some_and(|bucket| {
            bucket
                .iter()
                .any(|&eid| all_edges[eid].seg.eval(0.5).distance(mid) <= weld_eps * 2.0)
        });
        if !exists {
            let eid = all_edges.len();
            all_edges.push(ArrangementEdge {
                seg: canonical_seg,
                weight: 1,
            });
            pair_buckets.entry(key).or_default().push(eid);
        }
    }

    // Build exact winding evaluators for path and each clip region independently.
    let path_eval: Vec<ArrangementEdge> = path_segs
        .iter()
        .map(|&seg| ArrangementEdge { seg, weight: 1 })
        .collect();
    let clip_evals: Vec<(Vec<ArrangementEdge>, SvgFillRule)> = clip_seg_sets
        .iter()
        .map(|(segs, rule)| {
            (
                segs.iter()
                    .map(|&seg| ArrangementEdge { seg, weight: 1 })
                    .collect(),
                *rule,
            )
        })
        .collect();

    let eval_clipped_fill = |q: DVec2| -> bool {
        if !is_filled(evaluate_winding(&path_eval, q), fill_rule) {
            return false;
        }
        clip_evals
            .iter()
            .all(|(ce, cr)| is_filled(evaluate_winding(ce, q), *cr))
    };

    let mut oriented_segs: Vec<PlanarSeg> = Vec::new();
    for (ei, e) in all_edges.iter().enumerate() {
        let mid = e.seg.eval(0.5);
        let tan = e.seg.tangent(0.5);
        let tan_len = tan.length();
        if tan_len <= 1e-12 {
            continue;
        }
        let left_n = DVec2::new(-tan.y / tan_len, tan.x / tan_len);
        let mut min_dist = extent * 1e-3;
        for (oj, other) in all_edges.iter().enumerate() {
            if oj == ei {
                continue;
            }
            let d = other.seg.min_distance_to_point(mid);
            if d < min_dist {
                min_dist = d;
            }
        }
        let probe_dist = (min_dist * 0.25).max(weld_eps * 0.25);

        let left_filled = eval_clipped_fill(mid + left_n * probe_dist);
        let right_filled = eval_clipped_fill(mid - left_n * probe_dist);

        if left_filled && !right_filled {
            oriented_segs.push(e.seg);
        } else if !left_filled && right_filled {
            oriented_segs.push(e.seg.reversed());
        }
    }

    if oriented_segs.is_empty() {
        return PlanarArrangementResult::default();
    }

    // Isolate surviving boundary curve control triangles.
    const MAX_ISOLATION_PASSES: usize = 8;
    for _ in 0..MAX_ISOLATION_PASSES {
        let mut next = Vec::with_capacity(oriented_segs.len());
        let mut any_split = false;
        for (i, &seg) in oriented_segs.iter().enumerate() {
            match seg {
                PlanarSeg::Line { .. } => next.push(seg),
                PlanarSeg::Quad { p0, p1, p2 } => {
                    let overlaps = oriented_segs.iter().enumerate().any(|(j, &other)| {
                        j != i && quad_control_triangle_overlaps_edge(p0, p1, p2, other, weld_eps)
                    });
                    if overlaps && p0.distance(p2) > weld_eps * 4.0 {
                        let (l, r) = split_quad(p0, p1, p2, 0.5);
                        next.push(PlanarSeg::Quad {
                            p0: l.0,
                            p1: l.1,
                            p2: l.2,
                        });
                        next.push(PlanarSeg::Quad {
                            p0: r.0,
                            p1: r.1,
                            p2: r.2,
                        });
                        any_split = true;
                    } else {
                        next.push(seg);
                    }
                }
            }
        }
        oriented_segs = next;
        if !any_split {
            break;
        }
    }

    let mut boundary_edges = Vec::with_capacity(oriented_segs.len());
    for seg in &oriented_segs {
        match *seg {
            PlanarSeg::Line { p0, p1 } => {
                boundary_edges.push(BoundaryEdge::Line {
                    p0: p0.as_vec2(),
                    p1: p1.as_vec2(),
                });
            }
            PlanarSeg::Quad { p0, p1, p2 } => {
                if is_quad_collinear(p0, p1, p2, weld_eps) {
                    boundary_edges.push(BoundaryEdge::Line {
                        p0: p0.as_vec2(),
                        p1: p2.as_vec2(),
                    });
                } else {
                    let cross = (p2 - p0).perp_dot(p1 - p0);
                    if cross > 0.0 {
                        boundary_edges.push(BoundaryEdge::CurveConcave {
                            p0: p0.as_vec2(),
                            p1: p1.as_vec2(),
                            p2: p2.as_vec2(),
                        });
                    } else {
                        boundary_edges.push(BoundaryEdge::CurveConvex {
                            p0: p0.as_vec2(),
                            p1: p1.as_vec2(),
                            p2: p2.as_vec2(),
                        });
                    }
                }
            }
        }
    }

    let boundary_loops = assemble_boundary_loops(&oriented_segs, weld_eps);
    PlanarArrangementResult {
        boundary_edges,
        boundary_loops,
    }
}

fn assemble_boundary_loops(segs: &[PlanarSeg], weld_eps: f64) -> Vec<Vec<usize>> {
    let mut welder = VertexWelder::new(weld_eps * 2.0);
    let mut edge_verts: Vec<(usize, usize)> = Vec::with_capacity(segs.len());
    let mut outgoing: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut in_degree: HashMap<usize, usize> = HashMap::new();

    for (i, seg) in segs.iter().enumerate() {
        let v0 = welder.insert(seg.start());
        let v1 = welder.insert(seg.end());
        edge_verts.push((v0, v1));
        outgoing.entry(v0).or_default().push(i);
        *in_degree.entry(v1).or_insert(0) += 1;
    }

    let mut used = vec![false; segs.len()];
    let mut loops = Vec::new();

    // Visit open-chain roots (in_degree == 0) before cycle edges so a single unclosed
    // chain can never cascade into 1-edge stubs.
    let mut start_order: Vec<usize> = (0..segs.len()).collect();
    start_order.sort_by_key(|&e| {
        let v0 = edge_verts[e].0;
        if in_degree.get(&v0).copied().unwrap_or(0) == 0 {
            0u8
        } else {
            1u8
        }
    });

    for start_edge in start_order {
        if used[start_edge] {
            continue;
        }
        let mut current_loop = Vec::new();
        let mut cur_e = start_edge;
        let start_v = edge_verts[start_edge].0;

        loop {
            used[cur_e] = true;
            current_loop.push(cur_e);
            let cur_v = edge_verts[cur_e].1;
            if cur_v == start_v {
                break;
            }
            let Some(candidates) = outgoing.get(&cur_v) else {
                break;
            };
            // Pick the unused outgoing edge (if multiple meet at a pinch vertex, choose rightmost turn
            // to keep faces simple and non-crossing).
            let incoming_dir = {
                let t = segs[cur_e].tangent(1.0);
                t.normalize_or_zero()
            };
            let next_e = candidates
                .iter()
                .copied()
                .filter(|&e| !used[e])
                .min_by(|&ea, &eb| {
                    let da = segs[ea].tangent(0.0).normalize_or_zero();
                    let db = segs[eb].tangent(0.0).normalize_or_zero();
                    let ang_a = (-incoming_dir).perp_dot(da).atan2((-incoming_dir).dot(da));
                    let ang_b = (-incoming_dir).perp_dot(db).atan2((-incoming_dir).dot(db));
                    // Map atan2 to [0, 2*PI)
                    let ka = if ang_a < 0.0 {
                        ang_a + std::f64::consts::TAU
                    } else {
                        ang_a
                    };
                    let kb = if ang_b < 0.0 {
                        ang_b + std::f64::consts::TAU
                    } else {
                        ang_b
                    };
                    ka.total_cmp(&kb)
                });

            match next_e {
                Some(ne) => cur_e = ne,
                None => break,
            }
        }

        if !current_loop.is_empty() {
            loops.push(current_loop);
        }
    }

    loops
}
