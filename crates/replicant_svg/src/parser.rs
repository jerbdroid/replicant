//! `usvg`-backed SVG parser and normalizer producing [`SvgDocument`] IR.

use std::collections::HashMap;

use glam::{Affine2, Mat2, Vec2};
use usvg::tiny_skia_path::PathSegment;

use crate::ir::{
    SvgClipPath, SvgContour, SvgDiagnostic, SvgDocument, SvgError, SvgFeature, SvgFillRule,
    SvgGradientStop, SvgLineCap, SvgLineJoin, SvgLoadLimits, SvgNode, SvgNodeKind, SvgPaintDef,
    SvgPaintOrder, SvgPaintRef, SvgPathGeometry, SvgRect, SvgSegment, SvgSpreadMethod,
    SvgStrokeDef,
};

#[inline]
fn usvg_transform_to_affine2(t: usvg::Transform) -> Affine2 {
    Affine2::from_mat2_translation(
        Mat2::from_cols(Vec2::new(t.sx, t.ky), Vec2::new(t.kx, t.sy)),
        Vec2::new(t.tx, t.ty),
    )
}

#[inline]
fn usvg_color_to_rgba8(color: usvg::Color, opacity: f32) -> [u8; 4] {
    let a = (opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
    [color.red, color.green, color.blue, a]
}

#[inline]
fn usvg_spread_to_ir(spread: usvg::SpreadMethod) -> SvgSpreadMethod {
    match spread {
        usvg::SpreadMethod::Pad => SvgSpreadMethod::Pad,
        usvg::SpreadMethod::Reflect => SvgSpreadMethod::Reflect,
        usvg::SpreadMethod::Repeat => SvgSpreadMethod::Repeat,
    }
}

/// Inkscape XML namespace URI used to extract `inkscape:label` attributes.
const INKSCAPE_NS: &str = "http://www.inkscape.org/namespaces/inkscape";

/// Pre-scans raw SVG XML with `roxmltree` to extract human-readable element labels
/// keyed by XML `id` (`inkscape:label` preferred, falling back to `data-name`).
fn extract_xml_labels(bytes: &[u8]) -> HashMap<String, String> {
    let mut labels = HashMap::new();
    let Ok(text) = std::str::from_utf8(bytes) else {
        return labels;
    };
    let Ok(doc) = roxmltree::Document::parse(text) else {
        return labels;
    };

    for node in doc.descendants() {
        if !node.is_element() {
            continue;
        }
        let Some(id) = node.attribute("id").map(str::trim).filter(|s| !s.is_empty()) else {
            continue;
        };
        let label = node
            .attribute((INKSCAPE_NS, "label"))
            .or_else(|| node.attribute("data-name"))
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(label) = label {
            labels.entry(id.to_string()).or_insert_with(|| label.to_string());
        }
    }
    labels
}

struct ParseBuilder<'a> {
    limits: &'a SvgLoadLimits,
    xml_labels: HashMap<String, String>,
    nodes: Vec<SvgNode>,
    node_id_map: HashMap<String, u32>,
    paints: Vec<SvgPaintDef>,
    diagnostics: Vec<SvgDiagnostic>,
    path_count: u32,
    segment_count: u32,
    gradient_stop_count: u32,
    content_bounds: SvgRect,
}

impl<'a> ParseBuilder<'a> {
    fn new(limits: &'a SvgLoadLimits, xml_labels: HashMap<String, String>) -> Self {
        Self {
            limits,
            xml_labels,
            nodes: Vec::new(),
            node_id_map: HashMap::new(),
            paints: Vec::new(),
            diagnostics: Vec::new(),
            path_count: 0,
            segment_count: 0,
            gradient_stop_count: 0,
            content_bounds: SvgRect::EMPTY,
        }
    }

    fn push_paint(
        &mut self,
        paint: &usvg::Paint,
        opacity: f32,
        node_id: Option<&str>,
    ) -> Result<Option<SvgPaintRef>, SvgError> {
        let def = match paint {
            usvg::Paint::Color(c) => SvgPaintDef::Solid {
                rgba8: usvg_color_to_rgba8(*c, 1.0),
            },
            usvg::Paint::LinearGradient(lg) => {
                let stops = self.convert_stops(lg.stops())?;
                SvgPaintDef::LinearGradient {
                    start: Vec2::new(lg.x1(), lg.y1()),
                    end: Vec2::new(lg.x2(), lg.y2()),
                    transform: usvg_transform_to_affine2(lg.transform()),
                    spread: usvg_spread_to_ir(lg.spread_method()),
                    stops,
                }
            }
            usvg::Paint::RadialGradient(rg) => {
                let stops = self.convert_stops(rg.stops())?;
                SvgPaintDef::RadialGradient {
                    center: Vec2::new(rg.cx(), rg.cy()),
                    focal: Vec2::new(rg.fx(), rg.fy()),
                    radius: rg.r().get(),
                    transform: usvg_transform_to_affine2(rg.transform()),
                    spread: usvg_spread_to_ir(rg.spread_method()),
                    stops,
                }
            }
            usvg::Paint::Pattern(_) => {
                self.diagnostics.push(SvgDiagnostic::UnsupportedFeature {
                    feature: SvgFeature::PatternPaint,
                    node_id: node_id.map(str::to_string),
                });
                return Ok(None);
            }
        };

        let next_count = self.paints.len() as u32 + 1;
        let max_paints = self.limits.max_paints.min(u16::MAX as u32);
        if next_count > max_paints {
            self.diagnostics.push(SvgDiagnostic::LimitExceeded {
                limit: "max_paints".to_string(),
                actual: next_count,
                max: max_paints,
            });
            return Err(SvgError::LimitExceeded {
                limit: "max_paints",
                actual: next_count,
                max: max_paints,
            });
        }

        let idx = self.paints.len() as u16;
        self.paints.push(def);
        Ok(Some(SvgPaintRef {
            paint_index: idx,
            opacity: opacity.clamp(0.0, 1.0),
        }))
    }

    fn convert_stops(&mut self, stops: &[usvg::Stop]) -> Result<Vec<SvgGradientStop>, SvgError> {
        let next = self.gradient_stop_count.saturating_add(stops.len() as u32);
        if next > self.limits.max_gradient_stops {
            self.diagnostics.push(SvgDiagnostic::LimitExceeded {
                limit: "max_gradient_stops".to_string(),
                actual: next,
                max: self.limits.max_gradient_stops,
            });
            return Err(SvgError::LimitExceeded {
                limit: "max_gradient_stops",
                actual: next,
                max: self.limits.max_gradient_stops,
            });
        }
        self.gradient_stop_count = next;
        Ok(stops
            .iter()
            .map(|s| SvgGradientStop {
                offset: s.offset().get(),
                rgba8: usvg_color_to_rgba8(s.color(), s.opacity().get()),
            })
            .collect())
    }

    fn alloc_node(&mut self, node: SvgNode) -> Result<u32, SvgError> {
        let next_count = self.nodes.len() as u32 + 1;
        let max_nodes = self.limits.max_nodes.min(u16::MAX as u32);
        if next_count > max_nodes {
            self.diagnostics.push(SvgDiagnostic::LimitExceeded {
                limit: "max_nodes".to_string(),
                actual: next_count,
                max: max_nodes,
            });
            return Err(SvgError::LimitExceeded {
                limit: "max_nodes",
                actual: next_count,
                max: max_nodes,
            });
        }
        let idx = self.nodes.len() as u32;
        if let Some(ref id) = node.id
            && !id.is_empty()
        {
            self.node_id_map.insert(id.clone(), idx);
        }
        self.nodes.push(node);
        Ok(idx)
    }

    fn walk_group(
        &mut self,
        group: &usvg::Group,
        parent: Option<u32>,
        parent_world: Affine2,
        depth: u32,
    ) -> Result<SvgRect, SvgError> {
        if depth > self.limits.max_nesting_depth {
            self.diagnostics.push(SvgDiagnostic::LimitExceeded {
                limit: "max_nesting_depth".to_string(),
                actual: depth,
                max: self.limits.max_nesting_depth,
            });
            return Err(SvgError::LimitExceeded {
                limit: "max_nesting_depth",
                actual: depth,
                max: self.limits.max_nesting_depth,
            });
        }

        let id_opt = if group.id().is_empty() {
            None
        } else {
            Some(group.id().to_string())
        };

        let rest_transform = usvg_transform_to_affine2(group.transform());
        let world_tf = parent_world * rest_transform;

        let clip_path = if let Some(cp) = group.clip_path() {
            let mut clip_contours = Vec::new();
            let mut clip_rule = SvgFillRule::NonZero;
            let cp_world = world_tf * usvg_transform_to_affine2(cp.transform());
            self.collect_clip_group(cp.root(), cp_world, &mut clip_contours, &mut clip_rule)?;
            if clip_contours.is_empty() {
                self.diagnostics.push(SvgDiagnostic::UnsupportedFeature {
                    feature: SvgFeature::ClipPath,
                    node_id: id_opt.clone(),
                });
                None
            } else {
                Some(SvgClipPath {
                    contours: clip_contours,
                    fill_rule: clip_rule,
                })
            }
        } else {
            None
        };
        if group.mask().is_some() {
            self.diagnostics.push(SvgDiagnostic::UnsupportedFeature {
                feature: SvgFeature::Mask,
                node_id: id_opt.clone(),
            });
        }
        if !group.filters().is_empty() {
            self.diagnostics.push(SvgDiagnostic::UnsupportedFeature {
                feature: SvgFeature::Filter,
                node_id: id_opt.clone(),
            });
        }
        if group.blend_mode() != usvg::BlendMode::Normal {
            self.diagnostics.push(SvgDiagnostic::UnsupportedFeature {
                feature: SvgFeature::BlendMode,
                node_id: id_opt.clone(),
            });
        }

        let opacity = group.opacity().get();
        let has_isolation = opacity < 1.0 && group.children().len() > 1;
        if has_isolation {
            self.diagnostics.push(SvgDiagnostic::UnsupportedFeature {
                feature: SvgFeature::GroupOpacityIsolation,
                node_id: id_opt.clone(),
            });
        }

        let label_opt = id_opt
            .as_deref()
            .and_then(|id| self.xml_labels.get(id))
            .cloned();

        let group_idx = self.alloc_node(SvgNode {
            id: id_opt,
            label: label_opt,
            parent,
            rest_transform,
            local_bounds: SvgRect::EMPTY,
            opacity,
            visible: true,
            kind: SvgNodeKind::Group {
                has_isolation,
                clip_path,
            },
        })?;

        let mut group_local_bounds = SvgRect::EMPTY;
        for child in group.children() {
            match child {
                usvg::Node::Group(sub) => {
                    let sub_bounds = self.walk_group(sub, Some(group_idx), world_tf, depth + 1)?;
                    let sub_tf = usvg_transform_to_affine2(sub.transform());
                    group_local_bounds.include_rect(sub_bounds.transform_aabb(sub_tf));
                }
                usvg::Node::Path(path) => {
                    if let Some(path_bounds) =
                        self.walk_path(path, Some(group_idx), world_tf)?
                    {
                        group_local_bounds.include_rect(path_bounds);
                    }
                }
                usvg::Node::Image(img) => {
                    let nid = if img.id().is_empty() {
                        None
                    } else {
                        Some(img.id().to_string())
                    };
                    self.diagnostics.push(SvgDiagnostic::UnsupportedFeature {
                        feature: SvgFeature::RasterImage,
                        node_id: nid,
                    });
                }
                usvg::Node::Text(text) => {
                    let nid = if text.id().is_empty() {
                        None
                    } else {
                        Some(text.id().to_string())
                    };
                    self.diagnostics.push(SvgDiagnostic::UnsupportedFeature {
                        feature: SvgFeature::Text,
                        node_id: nid,
                    });
                }
            }
        }

        self.nodes[group_idx as usize].local_bounds = group_local_bounds;
        Ok(group_local_bounds)
    }

    fn collect_clip_group(
        &mut self,
        group: &usvg::Group,
        parent_world: Affine2,
        out_contours: &mut Vec<SvgContour>,
        out_rule: &mut SvgFillRule,
    ) -> Result<(), SvgError> {
        let world = parent_world * usvg_transform_to_affine2(group.transform());
        for child in group.children() {
            match child {
                usvg::Node::Group(sub) => {
                    self.collect_clip_group(sub, world, out_contours, out_rule)?;
                }
                usvg::Node::Path(path) => {
                    if let Some(fill) = path.fill() {
                        *out_rule = match fill.rule() {
                            usvg::FillRule::NonZero => SvgFillRule::NonZero,
                            usvg::FillRule::EvenOdd => SvgFillRule::EvenOdd,
                        };
                    }
                    let local_contours = self.extract_contours(path.data(), None)?;
                    for c in local_contours {
                        let transformed_segs = c
                            .segments
                            .into_iter()
                            .map(|seg| match seg {
                                SvgSegment::Line { p0, p1 } => SvgSegment::Line {
                                    p0: world.transform_point2(p0),
                                    p1: world.transform_point2(p1),
                                },
                                SvgSegment::Quadratic { p0, p1, p2 } => SvgSegment::Quadratic {
                                    p0: world.transform_point2(p0),
                                    p1: world.transform_point2(p1),
                                    p2: world.transform_point2(p2),
                                },
                                SvgSegment::Cubic { p0, p1, p2, p3 } => SvgSegment::Cubic {
                                    p0: world.transform_point2(p0),
                                    p1: world.transform_point2(p1),
                                    p2: world.transform_point2(p2),
                                    p3: world.transform_point2(p3),
                                },
                            })
                            .collect();
                        out_contours.push(SvgContour {
                            segments: transformed_segs,
                            closed: c.closed,
                        });
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn walk_path(
        &mut self,
        path: &usvg::Path,
        parent: Option<u32>,
        parent_world: Affine2,
    ) -> Result<Option<SvgRect>, SvgError> {
        self.path_count += 1;
        if self.path_count > self.limits.max_paths {
            self.diagnostics.push(SvgDiagnostic::LimitExceeded {
                limit: "max_paths".to_string(),
                actual: self.path_count,
                max: self.limits.max_paths,
            });
            return Err(SvgError::LimitExceeded {
                limit: "max_paths",
                actual: self.path_count,
                max: self.limits.max_paths,
            });
        }

        let id_opt = if path.id().is_empty() {
            None
        } else {
            Some(path.id().to_string())
        };

        let contours = self.extract_contours(path.data(), id_opt.as_deref())?;
        if contours.is_empty() {
            return Ok(None);
        }

        let (fill_rule, fill) = if let Some(f) = path.fill() {
            let rule = match f.rule() {
                usvg::FillRule::NonZero => SvgFillRule::NonZero,
                usvg::FillRule::EvenOdd => SvgFillRule::EvenOdd,
            };
            let paint_ref = self.push_paint(f.paint(), f.opacity().get(), id_opt.as_deref())?;
            (rule, paint_ref)
        } else {
            (SvgFillRule::NonZero, None)
        };

        let stroke = if let Some(s) = path.stroke() {
            if let Some(paint_ref) =
                self.push_paint(s.paint(), s.opacity().get(), id_opt.as_deref())?
            {
                let line_cap = match s.linecap() {
                    usvg::LineCap::Butt => SvgLineCap::Butt,
                    usvg::LineCap::Round => SvgLineCap::Round,
                    usvg::LineCap::Square => SvgLineCap::Square,
                };
                let line_join = match s.linejoin() {
                    usvg::LineJoin::Miter => SvgLineJoin::Miter,
                    usvg::LineJoin::MiterClip => SvgLineJoin::MiterClip,
                    usvg::LineJoin::Round => SvgLineJoin::Round,
                    usvg::LineJoin::Bevel => SvgLineJoin::Bevel,
                };
                Some(SvgStrokeDef {
                    paint: paint_ref,
                    width: s.width().get(),
                    line_cap,
                    line_join,
                    miter_limit: s.miterlimit().get(),
                    dash_array: s.dasharray().map(|d| d.to_vec()).unwrap_or_default(),
                    dash_offset: s.dashoffset(),
                })
            } else {
                None
            }
        } else {
            None
        };

        if fill.is_none() && stroke.is_none() {
            return Ok(None);
        }

        let paint_order = match path.paint_order() {
            usvg::PaintOrder::FillAndStroke => SvgPaintOrder::FillAndStroke,
            usvg::PaintOrder::StrokeAndFill => SvgPaintOrder::StrokeAndFill,
        };

        let geom = SvgPathGeometry {
            contours,
            fill_rule,
            paint_order,
            fill,
            stroke,
        };

        let mut local_bounds = geom.tight_bounds();
        if let Some(ref s) = geom.stroke {
            let pad = s.width * 0.5 * s.miter_limit.max(1.0);
            if !local_bounds.is_empty() {
                local_bounds.min -= Vec2::splat(pad);
                local_bounds.max += Vec2::splat(pad);
            }
        }

        let path_world = usvg_transform_to_affine2(path.abs_transform());
        let rest_transform = if parent_world.matrix2.determinant().abs() > 1e-12 {
            parent_world.inverse() * path_world
        } else {
            Affine2::IDENTITY
        };

        let visible = path.is_visible();
        if visible && !local_bounds.is_empty() {
            self.content_bounds
                .include_rect(local_bounds.transform_aabb(path_world));
        }

        let parent_local_bounds = local_bounds.transform_aabb(rest_transform);

        let label_opt = id_opt
            .as_deref()
            .and_then(|id| self.xml_labels.get(id))
            .cloned();

        self.alloc_node(SvgNode {
            id: id_opt,
            label: label_opt,
            parent,
            rest_transform,
            local_bounds,
            opacity: 1.0,
            visible,
            kind: SvgNodeKind::Path(geom),
        })?;

        Ok(Some(parent_local_bounds))
    }

    fn extract_contours(
        &mut self,
        data: &usvg::tiny_skia_path::Path,
        node_id: Option<&str>,
    ) -> Result<Vec<SvgContour>, SvgError> {
        let mut contours = Vec::new();
        let mut cur_segments: Vec<SvgSegment> = Vec::new();
        let mut cur_start = Vec2::ZERO;
        let mut cur_pos = Vec2::ZERO;
        let mut has_subpath = false;

        for seg in data.segments() {
            match seg {
                PathSegment::MoveTo(p) => {
                    if has_subpath && !cur_segments.is_empty() {
                        contours.push(SvgContour {
                            segments: std::mem::take(&mut cur_segments),
                            closed: false,
                        });
                    }
                    let pt = Vec2::new(p.x, p.y);
                    if !pt.is_finite() {
                        self.diagnostics.push(SvgDiagnostic::InvalidGeometry {
                            node_id: node_id.map(str::to_string),
                            reason: "non-finite MoveTo coordinate".to_string(),
                        });
                        has_subpath = false;
                        continue;
                    }
                    cur_start = pt;
                    cur_pos = pt;
                    has_subpath = true;
                }
                PathSegment::LineTo(p) => {
                    if !has_subpath {
                        continue;
                    }
                    let p1 = Vec2::new(p.x, p.y);
                    if !p1.is_finite() {
                        self.diagnostics.push(SvgDiagnostic::InvalidGeometry {
                            node_id: node_id.map(str::to_string),
                            reason: "non-finite LineTo coordinate".to_string(),
                        });
                        continue;
                    }
                    self.push_segment(&mut cur_segments, SvgSegment::Line { p0: cur_pos, p1 })?;
                    cur_pos = p1;
                }
                PathSegment::QuadTo(p1, p2) => {
                    if !has_subpath {
                        continue;
                    }
                    let c = Vec2::new(p1.x, p1.y);
                    let to = Vec2::new(p2.x, p2.y);
                    if !c.is_finite() || !to.is_finite() {
                        self.diagnostics.push(SvgDiagnostic::InvalidGeometry {
                            node_id: node_id.map(str::to_string),
                            reason: "non-finite QuadTo coordinate".to_string(),
                        });
                        continue;
                    }
                    self.push_segment(
                        &mut cur_segments,
                        SvgSegment::Quadratic {
                            p0: cur_pos,
                            p1: c,
                            p2: to,
                        },
                    )?;
                    cur_pos = to;
                }
                PathSegment::CubicTo(p1, p2, p3) => {
                    if !has_subpath {
                        continue;
                    }
                    let c1 = Vec2::new(p1.x, p1.y);
                    let c2 = Vec2::new(p2.x, p2.y);
                    let to = Vec2::new(p3.x, p3.y);
                    if !c1.is_finite() || !c2.is_finite() || !to.is_finite() {
                        self.diagnostics.push(SvgDiagnostic::InvalidGeometry {
                            node_id: node_id.map(str::to_string),
                            reason: "non-finite CubicTo coordinate".to_string(),
                        });
                        continue;
                    }
                    self.push_segment(
                        &mut cur_segments,
                        SvgSegment::Cubic {
                            p0: cur_pos,
                            p1: c1,
                            p2: c2,
                            p3: to,
                        },
                    )?;
                    cur_pos = to;
                }
                PathSegment::Close => {
                    if !has_subpath {
                        continue;
                    }
                    if cur_pos.distance_squared(cur_start) > 1e-12 {
                        self.push_segment(
                            &mut cur_segments,
                            SvgSegment::Line {
                                p0: cur_pos,
                                p1: cur_start,
                            },
                        )?;
                    }
                    if !cur_segments.is_empty() {
                        contours.push(SvgContour {
                            segments: std::mem::take(&mut cur_segments),
                            closed: true,
                        });
                    }
                    cur_pos = cur_start;
                    has_subpath = false;
                }
            }
        }

        if has_subpath && !cur_segments.is_empty() {
            contours.push(SvgContour {
                segments: cur_segments,
                closed: false,
            });
        }

        Ok(contours)
    }

    fn push_segment(
        &mut self,
        out: &mut Vec<SvgSegment>,
        seg: SvgSegment,
    ) -> Result<(), SvgError> {
        self.segment_count += 1;
        if self.segment_count > self.limits.max_segments {
            self.diagnostics.push(SvgDiagnostic::LimitExceeded {
                limit: "max_segments".to_string(),
                actual: self.segment_count,
                max: self.limits.max_segments,
            });
            return Err(SvgError::LimitExceeded {
                limit: "max_segments",
                actual: self.segment_count,
                max: self.limits.max_segments,
            });
        }
        out.push(seg);
        Ok(())
    }
}

/// Parses raw SVG XML bytes into a normalized, backend-independent [`SvgDocument`] IR.
///
/// External resource loading (`http://`, `file://`, external `<image>`) is explicitly disabled.
pub fn parse_svg(bytes: &[u8], limits: &SvgLoadLimits) -> Result<SvgDocument, SvgError> {
    // Explicitly disable external resource resolution (VFS-only / in-document references).
    let options = usvg::Options {
        resources_dir: None,
        ..Default::default()
    };

    let resolvers = usvg::Resolvers::default();
    let tree = usvg::Tree::from_data(bytes, &options, &resolvers)
        .map_err(|err| SvgError::Parse(err.to_string()))?;

    let size = tree.size();
    let view_box = SvgRect::from_xywh(0.0, 0.0, size.width(), size.height());

    let xml_labels = extract_xml_labels(bytes);
    let mut builder = ParseBuilder::new(limits, xml_labels);
    builder.walk_group(tree.root(), None, Affine2::IDENTITY, 0)?;

    Ok(SvgDocument {
        view_box,
        content_bounds: builder.content_bounds,
        nodes: builder.nodes,
        node_id_map: builder.node_id_map,
        paints: builder.paints,
        diagnostics: builder.diagnostics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_svg_extracts_inkscape_label_and_data_name() {
        let svg = r##"
            <svg xmlns="http://www.w3.org/2000/svg"
                 xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
                 viewBox="0 0 100 100">
                <g id="layer1" inkscape:label="Character Body">
                    <rect id="rect_head" inkscape:label="Head" data-name="FallbackHead" x="10" y="10" width="20" height="20" fill="#ff0000"/>
                    <rect id="rect_arm" data-name="Left Arm" x="30" y="10" width="10" height="30" fill="#00ff00"/>
                    <rect id="rect_plain" inkscape:label="   " x="50" y="10" width="10" height="10" fill="#0000ff"/>
                </g>
            </svg>
        "##;
        let doc = parse_svg(svg.as_bytes(), &SvgLoadLimits::default()).expect("parse svg");

        let layer = &doc.nodes[doc.node_index("layer1").expect("layer1") as usize];
        assert_eq!(layer.label.as_deref(), Some("Character Body"));

        let head = &doc.nodes[doc.node_index("rect_head").expect("rect_head") as usize];
        assert_eq!(head.label.as_deref(), Some("Head"));

        let arm = &doc.nodes[doc.node_index("rect_arm").expect("rect_arm") as usize];
        assert_eq!(arm.label.as_deref(), Some("Left Arm"));

        let plain = &doc.nodes[doc.node_index("rect_plain").expect("rect_plain") as usize];
        assert_eq!(plain.label, None);
    }
}
