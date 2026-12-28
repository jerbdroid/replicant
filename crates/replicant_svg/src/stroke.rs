//! Vector stroke-to-Bézier-outline expansion powered by `kurbo::stroke`.
//!
//! Converts stroked open/closed SVG paths (including caps, joins, miter limits,
//! dash patterns, and dash offsets) into closed Bézier [`SvgContour`] outlines
//! that feed directly into the same planar arrangement & Loop-Blinn fill pipeline.

use glam::Vec2;
use kurbo::{BezPath, Cap, Join, PathEl, Point, Stroke, StrokeOpts};

use crate::ir::{SvgContour, SvgLineCap, SvgLineJoin, SvgSegment, SvgStrokeDef};

fn contours_to_kurbo_bezpath(contours: &[SvgContour]) -> BezPath {
    let mut path = BezPath::new();
    for contour in contours {
        if contour.segments.is_empty() {
            continue;
        }
        let start = contour.segments[0].start();
        path.move_to(Point::new(start.x as f64, start.y as f64));
        for seg in &contour.segments {
            match *seg {
                SvgSegment::Line { p1, .. } => {
                    path.line_to(Point::new(p1.x as f64, p1.y as f64));
                }
                SvgSegment::Quadratic { p1, p2, .. } => {
                    path.quad_to(
                        Point::new(p1.x as f64, p1.y as f64),
                        Point::new(p2.x as f64, p2.y as f64),
                    );
                }
                SvgSegment::Cubic { p1, p2, p3, .. } => {
                    path.curve_to(
                        Point::new(p1.x as f64, p1.y as f64),
                        Point::new(p2.x as f64, p2.y as f64),
                        Point::new(p3.x as f64, p3.y as f64),
                    );
                }
            }
        }
        if contour.closed {
            path.close_path();
        }
    }
    path
}

fn kurbo_bezpath_to_contours(path: &BezPath) -> Vec<SvgContour> {
    let mut contours = Vec::new();
    let mut cur_segs = Vec::new();
    let mut start = Vec2::ZERO;
    let mut cur = Vec2::ZERO;
    let mut has_subpath = false;

    for el in path.elements() {
        match *el {
            PathEl::MoveTo(p) => {
                if has_subpath && !cur_segs.is_empty() {
                    contours.push(SvgContour {
                        segments: std::mem::take(&mut cur_segs),
                        closed: false,
                    });
                }
                let pt = Vec2::new(p.x as f32, p.y as f32);
                start = pt;
                cur = pt;
                has_subpath = true;
            }
            PathEl::LineTo(p) => {
                if !has_subpath {
                    continue;
                }
                let p1 = Vec2::new(p.x as f32, p.y as f32);
                cur_segs.push(SvgSegment::Line { p0: cur, p1 });
                cur = p1;
            }
            PathEl::QuadTo(p1, p2) => {
                if !has_subpath {
                    continue;
                }
                let c = Vec2::new(p1.x as f32, p1.y as f32);
                let to = Vec2::new(p2.x as f32, p2.y as f32);
                cur_segs.push(SvgSegment::Quadratic {
                    p0: cur,
                    p1: c,
                    p2: to,
                });
                cur = to;
            }
            PathEl::CurveTo(p1, p2, p3) => {
                if !has_subpath {
                    continue;
                }
                let c1 = Vec2::new(p1.x as f32, p1.y as f32);
                let c2 = Vec2::new(p2.x as f32, p2.y as f32);
                let to = Vec2::new(p3.x as f32, p3.y as f32);
                cur_segs.push(SvgSegment::Cubic {
                    p0: cur,
                    p1: c1,
                    p2: c2,
                    p3: to,
                });
                cur = to;
            }
            PathEl::ClosePath => {
                if !has_subpath {
                    continue;
                }
                if cur.distance_squared(start) > 1e-12 {
                    cur_segs.push(SvgSegment::Line { p0: cur, p1: start });
                }
                if !cur_segs.is_empty() {
                    contours.push(SvgContour {
                        segments: std::mem::take(&mut cur_segs),
                        closed: true,
                    });
                }
                cur = start;
                has_subpath = false;
            }
        }
    }

    if has_subpath && !cur_segs.is_empty() {
        contours.push(SvgContour {
            segments: cur_segs,
            closed: false,
        });
    }

    contours
}

/// Expands stroked [`SvgContour`]s into closed Bézier outline contours using `kurbo::stroke`.
///
/// The returned contours preserve cubic Béziers for curved offsets, round caps, and round joins,
/// ready to enter the planar arrangement + Loop-Blinn fill pipeline under `SvgFillRule::NonZero`.
#[must_use]
pub fn expand_stroke_to_contours(
    contours: &[SvgContour],
    stroke: &SvgStrokeDef,
    tolerance: f32,
) -> Vec<SvgContour> {
    if stroke.width <= 0.0 || !stroke.width.is_finite() || contours.is_empty() {
        return Vec::new();
    }

    let bez = contours_to_kurbo_bezpath(contours);
    let cap = match stroke.line_cap {
        SvgLineCap::Butt => Cap::Butt,
        SvgLineCap::Round => Cap::Round,
        SvgLineCap::Square => Cap::Square,
    };
    let join = match stroke.line_join {
        SvgLineJoin::Miter | SvgLineJoin::MiterClip => Join::Miter,
        SvgLineJoin::Round => Join::Round,
        SvgLineJoin::Bevel => Join::Bevel,
    };

    let mut style = Stroke::new(stroke.width as f64)
        .with_caps(cap)
        .with_join(join)
        .with_miter_limit(stroke.miter_limit.max(1.0) as f64);

    if !stroke.dash_array.is_empty() {
        let dashes: Vec<f64> = stroke
            .dash_array
            .iter()
            .map(|&d| (d.max(0.0)) as f64)
            .collect();
        if dashes.iter().any(|&d| d > 0.0) {
            style = style.with_dashes(stroke.dash_offset as f64, dashes);
        }
    }

    let opts = StrokeOpts::default();
    let tol = (tolerance as f64).max(1e-5);
    let expanded = kurbo::stroke(bez.elements().iter().copied(), &style, &opts, tol);
    kurbo_bezpath_to_contours(&expanded)
}
