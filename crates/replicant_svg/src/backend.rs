//! GPU vertex/paint/instance layouts and the [`SvgGeometryBackend`] trait +
//! [`LoopBlinnQuadraticBackend`] implementation.

use glam::{Affine2, Vec2};
use lyon_tessellation::path::Path as LyonPath;
use lyon_tessellation::{
    BuffersBuilder, FillOptions, FillRule, FillTessellator, FillVertex, VertexBuffers,
};

use crate::arrangement::{
    BoundaryEdge, PlanarArrangementResult, build_clipped_planar_arrangement,
};
use crate::ir::{
    SvgClipPath, SvgContour, SvgDiagnostic, SvgDocument, SvgError, SvgFallbackPolicy, SvgFillRule,
    SvgLoadLimits, SvgNodeKind, SvgNodeOccluderContours, SvgOccluderContour, SvgOccluderData,
    SvgPaintDef, SvgPaintOrder,
    SvgPaintRef, SvgRect, SvgSegment, SvgSpreadMethod,
};
use crate::stroke::expand_stroke_to_contours;

// ---------------------------------------------------------------------------
// GPU Primitive & Vertex Flag Bit Encoding (bits 0..=1, bit 2, bit 3)
// ---------------------------------------------------------------------------

/// 2-bit mask for `PrimKind` stored in bits `0..=1` of [`GpuSvgVertex::flags`].
pub const PRIM_KIND_MASK: u32 = 0b0000_0011;
/// Flat interior triangle (full coverage = 1.0).
pub const PRIM_INTERIOR: u32 = 0;
/// Loop-Blinn quadratic curve patch bulging outward (`u^2 - v <= 0` is inside).
pub const PRIM_CURVE_CONVEX: u32 = 1;
/// Loop-Blinn quadratic curve patch bulging inward (`u^2 - v >= 0` is inside).
pub const PRIM_CURVE_CONCAVE: u32 = 2;
/// Straight-edge clip-space AA fringe triangle.
pub const PRIM_AA_FRINGE: u32 = 3;

/// Vertex flag (bit 2): marks outer vertices of an `AA_FRINGE` quad (coverage 0.0, extruded in VS).
pub const VERTEX_FLAG_FRINGE_OUTER: u32 = 1 << 2;
/// Vertex flag (bit 3): marks geometry generated from an SVG stroke outline.
pub const VERTEX_FLAG_IS_STROKE: u32 = 1 << 3;

/// Paint kind: solid sRGB RGBA8 color.
pub const SVG_PAINT_SOLID: u32 = 0;
/// Paint kind: linear gradient.
pub const SVG_PAINT_LINEAR_GRADIENT: u32 = 1;
/// Paint kind: radial gradient.
pub const SVG_PAINT_RADIAL_GRADIENT: u32 = 2;

/// Gradient spread method encoded in bits `0..=1` of [`GpuSvgPaint::flags`].
pub const SVG_SPREAD_PAD: u32 = 0;
pub const SVG_SPREAD_REFLECT: u32 = 1;
pub const SVG_SPREAD_REPEAT: u32 = 2;

/// Immutable per-asset GPU vertex (32 bytes, 16-byte aligned stride).
///
/// Layout matches `shaders/svg_2d.slang` verbatim.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSvgVertex {
    /// Local SVG-space position (interpolated).
    pub position: [f32; 2],
    /// Canonical Loop-Blinn `(u, v)` for curve patches; `[0.0, 0.0]` otherwise (interpolated).
    pub curve_uv: [f32; 2],
    /// Packed `node_index (u16) | (paint_index (u16) << 16)` (`nointerpolation` / flat).
    pub node_and_paint: u32,
    /// Bits `0..=1`: `PrimKind`; bit 2: `VERTEX_FLAG_FRINGE_OUTER`; bit 3: `VERTEX_FLAG_IS_STROKE`.
    pub flags: u32,
    /// Local oriented edge tangent for `AA_FRINGE` outer vertices; `[0.0, 0.0]` otherwise.
    pub edge_tangent: [f32; 2],
}

impl GpuSvgVertex {
    pub const STRIDE: usize = 32;

    #[inline]
    #[must_use]
    pub const fn pack_node_and_paint(node_index: u16, paint_index: u16) -> u32 {
        (node_index as u32) | ((paint_index as u32) << 16)
    }

    #[inline]
    #[must_use]
    pub const fn node_index(self) -> u16 {
        (self.node_and_paint & 0xFFFF) as u16
    }

    #[inline]
    #[must_use]
    pub const fn paint_index(self) -> u16 {
        ((self.node_and_paint >> 16) & 0xFFFF) as u16
    }

    #[inline]
    #[must_use]
    pub const fn prim_kind(self) -> u32 {
        self.flags & PRIM_KIND_MASK
    }

    #[inline]
    #[must_use]
    pub const fn is_fringe_outer(self) -> bool {
        (self.flags & VERTEX_FLAG_FRINGE_OUTER) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_stroke(self) -> bool {
        (self.flags & VERTEX_FLAG_IS_STROKE) != 0
    }
}

/// Immutable per-asset GPU paint record (48 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSvgPaint {
    pub kind: u32,
    pub flags: u32,
    pub stop_offset: u32,
    pub stop_count: u32,
    /// Packed sRGB RGBA8 (`r | (g << 8) | (b << 16) | (a << 24)`).
    pub color_rgba8: u32,
    pub transform_index: u32,
    pub _pad: [u32; 2],
    pub parameters: [f32; 4],
}

impl GpuSvgPaint {
    pub const STRIDE: usize = 48;

    #[inline]
    #[must_use]
    pub const fn pack_rgba8(rgba: [u8; 4]) -> u32 {
        (rgba[0] as u32)
            | ((rgba[1] as u32) << 8)
            | ((rgba[2] as u32) << 16)
            | ((rgba[3] as u32) << 24)
    }

    #[inline]
    #[must_use]
    pub const fn solid(rgba: [u8; 4]) -> Self {
        Self {
            kind: SVG_PAINT_SOLID,
            flags: 0,
            stop_offset: 0,
            stop_count: 0,
            color_rgba8: Self::pack_rgba8(rgba),
            transform_index: 0,
            _pad: [0, 0],
            parameters: [0.0; 4],
        }
    }
}

/// Immutable per-asset gradient stop record (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSvgGradientStop {
    pub offset: f32,
    pub color_rgba8: u32,
}

impl GpuSvgGradientStop {
    pub const STRIDE: usize = 8;
}

/// Immutable per-asset inverse gradient transform record (32 bytes, 16-byte aligned).
///
/// Maps a document-space SVG point `p_doc` into gradient coordinate space:
/// `p_grad = [basis.xy * p.x + basis.zw * p.y + trans_extra.xy]`.
/// For radial gradients, `trans_extra.zw` stores the gradient-space focal point `(fx, fy)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSvgGradientTransform {
    /// Inverse 2x2 matrix columns `[col0.x, col0.y, col1.x, col1.y]`.
    pub basis: [f32; 4],
    /// `[tx, ty, focal_x, focal_y]`.
    pub trans_extra: [f32; 4],
}

impl GpuSvgGradientTransform {
    pub const STRIDE: usize = 32;
}

/// Per-frame GPU SVG instance descriptor (64 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSvgInstance {
    pub basis_xy: [f32; 4],
    pub origin_z_aa: [f32; 4],
    pub tint_rgba8: u32,
    pub flags: u32,
    pub light_layers: u32,
    pub node_override_offset: u32,
    pub node_override_count: u32,
    pub occluder_id: u32,
    pub _pad: [u32; 2],
}

impl GpuSvgInstance {
    pub const STRIDE: usize = 64;
}

/// Per-frame CPU-resolved hierarchical node transform & color override (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSvgNodeResolved {
    pub basis: [f32; 4],
    pub trans_opacity_vis: [f32; 4],
    pub tint_rgba8: u32,
    pub _pad: [u32; 3],
}

impl GpuSvgNodeResolved {
    pub const STRIDE: usize = 48;
}

// Compile-time layout assertions matching `shaders/svg_2d.slang`.
const _: () = {
    assert!(std::mem::size_of::<GpuSvgVertex>() == 32);
    assert!(std::mem::align_of::<GpuSvgVertex>() == 4);
    assert!(std::mem::size_of::<GpuSvgPaint>() == 48);
    assert!(std::mem::align_of::<GpuSvgPaint>() == 4);
    assert!(std::mem::size_of::<GpuSvgGradientStop>() == 8);
    assert!(std::mem::size_of::<GpuSvgGradientTransform>() == 32);
    assert!(std::mem::size_of::<GpuSvgInstance>() == 64);
    assert!(std::mem::size_of::<GpuSvgNodeResolved>() == 48);
    // Bit-encoding disjointness assertions.
    assert!((PRIM_KIND_MASK & VERTEX_FLAG_FRINGE_OUTER) == 0);
    assert!((PRIM_KIND_MASK & VERTEX_FLAG_IS_STROKE) == 0);
    assert!((VERTEX_FLAG_FRINGE_OUTER & VERTEX_FLAG_IS_STROKE) == 0);
};

/// Index range of a `<g opacity < 1>` isolation group for optional offscreen compositing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SvgIsolationRange {
    pub node_index: u32,
    pub first_index: u32,
    pub index_count: u32,
    pub opacity: f32,
}

/// CPU-side decoded geometry produced by an [`SvgGeometryBackend`], ready for validation
/// and GPU upload.
#[derive(Debug, Clone)]
pub struct DecodedSvgGeometry {
    pub view_box: SvgRect,
    pub content_bounds: SvgRect,
    pub geometry_bounds: SvgRect,
    pub vertices: Vec<GpuSvgVertex>,
    pub indices: Vec<u32>,
    pub paints: Vec<GpuSvgPaint>,
    pub gradient_stops: Vec<GpuSvgGradientStop>,
    pub gradient_transforms: Vec<GpuSvgGradientTransform>,
    pub occluder_data: SvgOccluderData,
    pub isolation_groups: Vec<SvgIsolationRange>,
    pub diagnostics: Vec<SvgDiagnostic>,
    pub stats: SvgGeometryStats,
}

/// Geometry generation counters for profiling and conformance verification.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SvgGeometryStats {
    pub interior_triangles: u32,
    pub convex_curve_triangles: u32,
    pub concave_curve_triangles: u32,
    pub aa_fringe_triangles: u32,
    pub stroke_triangles: u32,
}

/// Decoupled geometry-generation backend interface operating on [`SvgDocument`] IR.
pub trait SvgGeometryBackend {
    fn build(
        &self,
        doc: &SvgDocument,
        limits: &SvgLoadLimits,
        fallback: SvgFallbackPolicy,
    ) -> Result<DecodedSvgGeometry, SvgError>;
}

/// Phase 1 Loop-Blinn quadratic geometry backend:
/// - Explicit planar arrangement + `NonZero`/`EvenOdd` face classification
/// - `lyon_tessellation::FillTessellator` for interior triangulation on clean planar faces
/// - Watertight Loop-Blinn quadratic curve patches (`CurveConvex` / `CurveConcave`)
/// - Covariant tangent-based straight-edge AA fringes
/// - Stroke-to-Bézier-outline expansion (`kurbo::stroke`) through the same pipeline
#[derive(Debug, Clone, Copy)]
pub struct LoopBlinnQuadraticBackend {
    /// Optional explicit object-space cubic-to-quadratic approximation tolerance.
    /// When `None`, defaults to `1e-4 * max(view_box.w, view_box.h).max(1.0)`.
    pub cubic_tolerance: Option<f32>,
    /// Whether to emit straight-edge clip-space AA fringes on exterior straight edges.
    pub emit_aa_fringes: bool,
}

impl Default for LoopBlinnQuadraticBackend {
    fn default() -> Self {
        Self {
            cubic_tolerance: None,
            emit_aa_fringes: true,
        }
    }
}

impl LoopBlinnQuadraticBackend {
    #[must_use]
    pub fn with_cubic_tolerance(mut self, tol: f32) -> Self {
        self.cubic_tolerance = Some(tol.max(1e-7));
        self
    }

    #[must_use]
    pub fn with_aa_fringes(mut self, enabled: bool) -> Self {
        self.emit_aa_fringes = enabled;
        self
    }
}

fn spread_to_u32(spread: SvgSpreadMethod) -> u32 {
    match spread {
        SvgSpreadMethod::Pad => SVG_SPREAD_PAD,
        SvgSpreadMethod::Reflect => SVG_SPREAD_REFLECT,
        SvgSpreadMethod::Repeat => SVG_SPREAD_REPEAT,
    }
}

fn resolve_gpu_paint(
    doc: &SvgDocument,
    paint_ref: SvgPaintRef,
    node_opacity: f32,
    world_tf: Affine2,
    _fallback: SvgFallbackPolicy,
    gradient_stops: &mut Vec<GpuSvgGradientStop>,
    gradient_transforms: &mut Vec<GpuSvgGradientTransform>,
) -> Option<GpuSvgPaint> {
    let def = doc.paints.get(paint_ref.paint_index as usize)?;
    let eff_opacity = (paint_ref.opacity * node_opacity).clamp(0.0, 1.0);
    let scale_alpha = |rgba: [u8; 4]| -> [u8; 4] {
        let a = ((rgba[3] as f32 / 255.0) * eff_opacity * 255.0).round() as u8;
        [rgba[0], rgba[1], rgba[2], a]
    };

    match def {
        SvgPaintDef::Solid { rgba8 } => Some(GpuSvgPaint::solid(scale_alpha(*rgba8))),
        SvgPaintDef::LinearGradient {
            start,
            end,
            transform,
            spread,
            stops,
        } => {
            if stops.is_empty() {
                return None;
            }
            if stops.len() == 1 {
                return Some(GpuSvgPaint::solid(scale_alpha(stops[0].rgba8)));
            }
            let stop_offset = gradient_stops.len() as u32;
            for s in stops {
                gradient_stops.push(GpuSvgGradientStop {
                    offset: s.offset.clamp(0.0, 1.0),
                    color_rgba8: GpuSvgPaint::pack_rgba8(s.rgba8),
                });
            }
            let grad_to_doc = world_tf * *transform;
            let doc_to_grad = if grad_to_doc.matrix2.determinant().abs() > 1e-12 {
                grad_to_doc.inverse()
            } else {
                Affine2::IDENTITY
            };
            let xform_idx = gradient_transforms.len() as u32;
            let m = doc_to_grad.matrix2;
            gradient_transforms.push(GpuSvgGradientTransform {
                basis: [m.x_axis.x, m.x_axis.y, m.y_axis.x, m.y_axis.y],
                trans_extra: [doc_to_grad.translation.x, doc_to_grad.translation.y, 0.0, 0.0],
            });
            let op_u8 = (eff_opacity * 255.0).round() as u8;
            Some(GpuSvgPaint {
                kind: SVG_PAINT_LINEAR_GRADIENT,
                flags: spread_to_u32(*spread),
                stop_offset,
                stop_count: stops.len() as u32,
                color_rgba8: GpuSvgPaint::pack_rgba8([255, 255, 255, op_u8]),
                transform_index: xform_idx,
                _pad: [0, 0],
                parameters: [start.x, start.y, end.x, end.y],
            })
        }
        SvgPaintDef::RadialGradient {
            center,
            focal,
            radius,
            transform,
            spread,
            stops,
        } => {
            if stops.is_empty() {
                return None;
            }
            if stops.len() == 1 || *radius <= 1e-7 {
                return Some(GpuSvgPaint::solid(scale_alpha(stops[0].rgba8)));
            }
            let stop_offset = gradient_stops.len() as u32;
            for s in stops {
                gradient_stops.push(GpuSvgGradientStop {
                    offset: s.offset.clamp(0.0, 1.0),
                    color_rgba8: GpuSvgPaint::pack_rgba8(s.rgba8),
                });
            }
            let grad_to_doc = world_tf * *transform;
            let doc_to_grad = if grad_to_doc.matrix2.determinant().abs() > 1e-12 {
                grad_to_doc.inverse()
            } else {
                Affine2::IDENTITY
            };
            let xform_idx = gradient_transforms.len() as u32;
            let m = doc_to_grad.matrix2;
            gradient_transforms.push(GpuSvgGradientTransform {
                basis: [m.x_axis.x, m.x_axis.y, m.y_axis.x, m.y_axis.y],
                trans_extra: [
                    doc_to_grad.translation.x,
                    doc_to_grad.translation.y,
                    focal.x,
                    focal.y,
                ],
            });
            let op_u8 = (eff_opacity * 255.0).round() as u8;
            Some(GpuSvgPaint {
                kind: SVG_PAINT_RADIAL_GRADIENT,
                flags: spread_to_u32(*spread),
                stop_offset,
                stop_count: stops.len() as u32,
                color_rgba8: GpuSvgPaint::pack_rgba8([255, 255, 255, op_u8]),
                transform_index: xform_idx,
                _pad: [0, 0],
                parameters: [center.x, center.y, *radius, 0.0],
            })
        }
    }
}

struct GeometryEmitter<'a> {
    limits: &'a SvgLoadLimits,
    vertices: Vec<GpuSvgVertex>,
    indices: Vec<u32>,
    paints: Vec<GpuSvgPaint>,
    gradient_stops: Vec<GpuSvgGradientStop>,
    gradient_transforms: Vec<GpuSvgGradientTransform>,
    occluder_contours: Vec<SvgOccluderContour>,
    occluder_node_contours: Vec<SvgNodeOccluderContours>,
    occluder_fill_contours: Vec<SvgContour>,
    occluder_fill_path_count: u32,
    geometry_bounds: SvgRect,
    stats: SvgGeometryStats,
    emit_aa_fringes: bool,
}

impl<'a> GeometryEmitter<'a> {
    fn push_paint(&mut self, paint: GpuSvgPaint) -> Result<u16, SvgError> {
        let max_paints = self.limits.max_paints.min(u16::MAX as u32);
        let next = self.paints.len() as u32 + 1;
        if next > max_paints {
            return Err(SvgError::LimitExceeded {
                limit: "max_paints",
                actual: next,
                max: max_paints,
            });
        }
        let idx = self.paints.len() as u16;
        self.paints.push(paint);
        Ok(idx)
    }

    fn push_vertex(&mut self, v: GpuSvgVertex) -> Result<u32, SvgError> {
        let next = self.vertices.len() as u32 + 1;
        if next > self.limits.max_vertices {
            return Err(SvgError::LimitExceeded {
                limit: "max_vertices",
                actual: next,
                max: self.limits.max_vertices,
            });
        }
        self.geometry_bounds
            .include_point(Vec2::new(v.position[0], v.position[1]));
        let idx = self.vertices.len() as u32;
        self.vertices.push(v);
        Ok(idx)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_arrangement(
        &mut self,
        contours: &[crate::ir::SvgContour],
        fill_rule: SvgFillRule,
        clips: &[(&[SvgContour], SvgFillRule)],
        cubic_tol: f32,
        node_index: u16,
        paint_index: u16,
        is_stroke: bool,
    ) -> Result<(), SvgError> {
        let arr = build_clipped_planar_arrangement(contours, fill_rule, clips, cubic_tol);
        if arr.boundary_edges.is_empty() {
            return Ok(());
        }
        if !is_stroke {
            self.occluder_fill_path_count += 1;
            arrangement_to_svg_contours(&arr, &mut self.occluder_fill_contours);
            let mut node_occluders = Vec::new();
            extract_occluder_contours(&arr, (cubic_tol * 20.0).max(0.25), &mut node_occluders);
            if self.occluder_fill_path_count == 1 {
                self.occluder_contours
                    .extend(node_occluders.iter().cloned());
            }
            if !node_occluders.is_empty() {
                if let Some(existing) = self
                    .occluder_node_contours
                    .iter_mut()
                    .find(|entry| entry.node_index == node_index as u32)
                {
                    existing.contours.extend(node_occluders);
                } else {
                    self.occluder_node_contours.push(SvgNodeOccluderContours {
                        node_index: node_index as u32,
                        contours: node_occluders,
                    });
                }
            }
        }

        let node_and_paint = GpuSvgVertex::pack_node_and_paint(node_index, paint_index);
        let stroke_flag = if is_stroke { VERTEX_FLAG_IS_STROKE } else { 0 };

        // 1. Assemble interior polygon from closed boundary loops:
        //    - Line -> line
        //    - CurveConvex -> chord (p0 -> p2)
        //    - CurveConcave -> control legs (p0 -> p1 -> p2)
        let mut path_builder = LyonPath::builder();
        let mut has_interior_edges = false;
        for loop_edges in &arr.boundary_loops {
            if loop_edges.is_empty() {
                continue;
            }
            let first_start = match arr.boundary_edges[loop_edges[0]] {
                BoundaryEdge::Line { p0, .. }
                | BoundaryEdge::CurveConvex { p0, .. }
                | BoundaryEdge::CurveConcave { p0, .. } => p0,
            };
            path_builder.begin(lyon_tessellation::math::point(first_start.x, first_start.y));
            for &ei in loop_edges {
                match arr.boundary_edges[ei] {
                    BoundaryEdge::Line { p1, .. } => {
                        path_builder.line_to(lyon_tessellation::math::point(p1.x, p1.y));
                    }
                    BoundaryEdge::CurveConvex { p2, .. } => {
                        path_builder.line_to(lyon_tessellation::math::point(p2.x, p2.y));
                    }
                    BoundaryEdge::CurveConcave { p1, p2, .. } => {
                        path_builder.line_to(lyon_tessellation::math::point(p1.x, p1.y));
                        path_builder.line_to(lyon_tessellation::math::point(p2.x, p2.y));
                    }
                }
            }
            path_builder.end(true);
            has_interior_edges = true;
        }

        if has_interior_edges {
            let lyon_path = path_builder.build();
            let mut buffers: VertexBuffers<[f32; 2], u32> = VertexBuffers::new();
            let mut tess = FillTessellator::new();
            // Faces are already classified and oriented by the planar arrangement;
            // NonZero on oriented shells/holes triangulates the exact filled interior.
            let opts = FillOptions::default().with_fill_rule(FillRule::NonZero);
            tess.tessellate_path(
                &lyon_path,
                &opts,
                &mut BuffersBuilder::new(&mut buffers, |v: FillVertex| {
                    let p = v.position();
                    [p.x, p.y]
                }),
            )
            .map_err(|e| SvgError::Geometry(format!("lyon interior tessellation failed: {e:?}")))?;

            let base_v = self.vertices.len() as u32;
            for pos in buffers.vertices {
                self.push_vertex(GpuSvgVertex {
                    position: pos,
                    curve_uv: [0.0, 0.0],
                    node_and_paint,
                    flags: PRIM_INTERIOR | stroke_flag,
                    edge_tangent: [0.0, 0.0],
                })?;
            }
            let tri_count = (buffers.indices.len() / 3) as u32;
            for idx in buffers.indices {
                self.indices.push(base_v + idx);
            }
            self.stats.interior_triangles += tri_count;
            if is_stroke {
                self.stats.stroke_triangles += tri_count;
            }
        }

        // 2. Emit Loop-Blinn curve boundary patches & straight-edge AA fringes.
        for edge in &arr.boundary_edges {
            match *edge {
                BoundaryEdge::CurveConvex { p0, p1, p2 } => {
                    let flags = PRIM_CURVE_CONVEX | stroke_flag;
                    // Vector from chord midpoint M = 0.5*(p0+p2) to control point p1.
                    // Used in `svg_2d.slang` to affinely expand sub-pixel curve triangles
                    // strictly on the exterior side while keeping `u^2 - v = 0` exact.
                    let apex_vec = p1 - 0.5 * (p0 + p2);
                    let i0 = self.push_vertex(GpuSvgVertex {
                        position: [p0.x, p0.y],
                        curve_uv: [0.0, 0.0],
                        node_and_paint,
                        flags,
                        edge_tangent: [0.0, 0.0],
                    })?;
                    let i1 = self.push_vertex(GpuSvgVertex {
                        position: [p1.x, p1.y],
                        curve_uv: [0.5, 0.0],
                        node_and_paint,
                        flags,
                        edge_tangent: [apex_vec.x, apex_vec.y],
                    })?;
                    let i2 = self.push_vertex(GpuSvgVertex {
                        position: [p2.x, p2.y],
                        curve_uv: [1.0, 1.0],
                        node_and_paint,
                        flags,
                        edge_tangent: [0.0, 0.0],
                    })?;
                    self.indices.extend_from_slice(&[i0, i1, i2]);
                    self.stats.convex_curve_triangles += 1;
                    if is_stroke {
                        self.stats.stroke_triangles += 1;
                    }
                }
                BoundaryEdge::CurveConcave { p0, p1, p2 } => {
                    let flags = PRIM_CURVE_CONCAVE | stroke_flag;
                    let i0 = self.push_vertex(GpuSvgVertex {
                        position: [p0.x, p0.y],
                        curve_uv: [0.0, 0.0],
                        node_and_paint,
                        flags,
                        edge_tangent: [0.0, 0.0],
                    })?;
                    let i1 = self.push_vertex(GpuSvgVertex {
                        position: [p1.x, p1.y],
                        curve_uv: [0.5, 0.0],
                        node_and_paint,
                        flags,
                        edge_tangent: [0.0, 0.0],
                    })?;
                    let i2 = self.push_vertex(GpuSvgVertex {
                        position: [p2.x, p2.y],
                        curve_uv: [1.0, 1.0],
                        node_and_paint,
                        flags,
                        edge_tangent: [0.0, 0.0],
                    })?;
                    self.indices.extend_from_slice(&[i0, i1, i2]);
                    self.stats.concave_curve_triangles += 1;
                    if is_stroke {
                        self.stats.stroke_triangles += 1;
                    }
                }
                BoundaryEdge::Line { p0, p1 } if self.emit_aa_fringes => {
                    let dir = p1 - p0;
                    let len = dir.length();
                    if len <= 1e-7 {
                        continue;
                    }
                    let tangent = (dir / len).to_array();
                    let inner_flags = PRIM_AA_FRINGE | stroke_flag;
                    let outer_flags = PRIM_AA_FRINGE | VERTEX_FLAG_FRINGE_OUTER | stroke_flag;

                    let v0_in = self.push_vertex(GpuSvgVertex {
                        position: [p0.x, p0.y],
                        curve_uv: [0.0, 0.0],
                        node_and_paint,
                        flags: inner_flags,
                        edge_tangent: [0.0, 0.0],
                    })?;
                    let v1_in = self.push_vertex(GpuSvgVertex {
                        position: [p1.x, p1.y],
                        curve_uv: [0.0, 0.0],
                        node_and_paint,
                        flags: inner_flags,
                        edge_tangent: [0.0, 0.0],
                    })?;
                    let v0_out = self.push_vertex(GpuSvgVertex {
                        position: [p0.x, p0.y],
                        curve_uv: [0.0, 0.0],
                        node_and_paint,
                        flags: outer_flags,
                        edge_tangent: tangent,
                    })?;
                    let v1_out = self.push_vertex(GpuSvgVertex {
                        position: [p1.x, p1.y],
                        curve_uv: [0.0, 0.0],
                        node_and_paint,
                        flags: outer_flags,
                        edge_tangent: tangent,
                    })?;

                    self.indices
                        .extend_from_slice(&[v0_in, v1_in, v1_out, v0_in, v1_out, v0_out]);
                    self.stats.aa_fringe_triangles += 2;
                    if is_stroke {
                        self.stats.stroke_triangles += 2;
                    }
                }
                BoundaryEdge::Line { .. } => {}
            }
        }

        Ok(())
    }
}

fn transform_contours(contours: &[SvgContour], affine: Affine2) -> Vec<SvgContour> {
    if affine == Affine2::IDENTITY {
        return contours.to_vec();
    }
    contours
        .iter()
        .map(|c| SvgContour {
            closed: c.closed,
            segments: c
                .segments
                .iter()
                .map(|seg| match *seg {
                    SvgSegment::Line { p0, p1 } => SvgSegment::Line {
                        p0: affine.transform_point2(p0),
                        p1: affine.transform_point2(p1),
                    },
                    SvgSegment::Quadratic { p0, p1, p2 } => SvgSegment::Quadratic {
                        p0: affine.transform_point2(p0),
                        p1: affine.transform_point2(p1),
                        p2: affine.transform_point2(p2),
                    },
                    SvgSegment::Cubic { p0, p1, p2, p3 } => SvgSegment::Cubic {
                        p0: affine.transform_point2(p0),
                        p1: affine.transform_point2(p1),
                        p2: affine.transform_point2(p2),
                        p3: affine.transform_point2(p3),
                    },
                })
                .collect(),
        })
        .collect()
}

fn arrangement_to_svg_contours(arr: &PlanarArrangementResult, out: &mut Vec<SvgContour>) {
    for loop_edges in &arr.boundary_loops {
        if loop_edges.is_empty() {
            continue;
        }
        let mut segments = Vec::with_capacity(loop_edges.len());
        for &ei in loop_edges {
            match arr.boundary_edges[ei] {
                BoundaryEdge::Line { p0, p1 } => {
                    segments.push(SvgSegment::Line { p0, p1 });
                }
                BoundaryEdge::CurveConvex { p0, p1, p2 }
                | BoundaryEdge::CurveConcave { p0, p1, p2 } => {
                    segments.push(SvgSegment::Quadratic { p0, p1, p2 });
                }
            }
        }
        if !segments.is_empty() {
            out.push(SvgContour {
                segments,
                closed: true,
            });
        }
    }
}

fn extract_occluder_contours(
    arr: &PlanarArrangementResult,
    flatness_tol: f32,
    out: &mut Vec<SvgOccluderContour>,
) {
    for loop_edges in &arr.boundary_loops {
        if loop_edges.is_empty() {
            continue;
        }
        let mut pts = Vec::with_capacity(loop_edges.len() * 2);
        for &ei in loop_edges {
            match arr.boundary_edges[ei] {
                BoundaryEdge::Line { p0, .. } => {
                    if pts.last().is_none_or(|last: &Vec2| last.distance_squared(p0) > 1e-8) {
                        pts.push(p0);
                    }
                }
                BoundaryEdge::CurveConvex { p0, p1, p2 }
                | BoundaryEdge::CurveConcave { p0, p1, p2 } => {
                    let q = lyon_geom::QuadraticBezierSegment {
                        from: lyon_geom::point(p0.x, p0.y),
                        ctrl: lyon_geom::point(p1.x, p1.y),
                        to: lyon_geom::point(p2.x, p2.y),
                    };
                    if pts.last().is_none_or(|last: &Vec2| last.distance_squared(p0) > 1e-8) {
                        pts.push(p0);
                    }
                    for seg in q.flattened(flatness_tol.max(1e-3)) {
                        let pt = Vec2::new(seg.x, seg.y);
                        if pt.distance_squared(p2) > 1e-8
                            && pts
                                .last()
                                .is_none_or(|last: &Vec2| last.distance_squared(pt) > 1e-8)
                        {
                            pts.push(pt);
                        }
                    }
                }
            }
        }
        if pts.len() >= 3 {
            out.push(SvgOccluderContour {
                points: pts,
                closed: true,
            });
        }
    }
}

fn rect_to_clip_contour(rect: SvgRect) -> SvgContour {
    let p0 = Vec2::new(rect.min.x, rect.min.y);
    let p1 = Vec2::new(rect.max.x, rect.min.y);
    let p2 = Vec2::new(rect.max.x, rect.max.y);
    let p3 = Vec2::new(rect.min.x, rect.max.y);
    SvgContour {
        segments: vec![
            SvgSegment::Line { p0, p1 },
            SvgSegment::Line { p0: p1, p1: p2 },
            SvgSegment::Line { p0: p2, p1: p3 },
            SvgSegment::Line { p0: p3, p1: p0 },
        ],
        closed: true,
    }
}

fn contours_overflow_rect(contours: &[SvgContour], rect: SvgRect) -> bool {
    const EPS: f32 = 1e-3;
    let min_x = rect.min.x - EPS;
    let min_y = rect.min.y - EPS;
    let max_x = rect.max.x + EPS;
    let max_y = rect.max.y + EPS;
    let outside = |p: Vec2| p.x < min_x || p.x > max_x || p.y < min_y || p.y > max_y;
    contours.iter().any(|c| {
        c.segments.iter().any(|seg| match *seg {
            SvgSegment::Line { p0, p1 } => outside(p0) || outside(p1),
            SvgSegment::Quadratic { p0, p1, p2 } => outside(p0) || outside(p1) || outside(p2),
            SvgSegment::Cubic { p0, p1, p2, p3 } => {
                outside(p0) || outside(p1) || outside(p2) || outside(p3)
            }
        })
    })
}

fn collect_ancestor_clips<'a>(doc: &'a SvgDocument, node_idx: usize) -> Vec<(&'a [SvgContour], SvgFillRule)> {
    let mut clips: Vec<(&'a [SvgContour], SvgFillRule)> = Vec::new();
    let mut cur = doc.nodes[node_idx].parent;
    while let Some(p) = cur {
        let pnode = &doc.nodes[p as usize];
        if let SvgNodeKind::Group {
            clip_path: Some(SvgClipPath { contours, fill_rule }),
            ..
        } = &pnode.kind
        {
            clips.push((contours.as_slice(), *fill_rule));
        }
        cur = pnode.parent;
    }
    clips
}

impl SvgGeometryBackend for LoopBlinnQuadraticBackend {
    fn build(
        &self,
        doc: &SvgDocument,
        limits: &SvgLoadLimits,
        fallback: SvgFallbackPolicy,
    ) -> Result<DecodedSvgGeometry, SvgError> {
        let scale = doc.view_box.max_extent().max(1.0);
        let cubic_tol = self.cubic_tolerance.unwrap_or(scale * 1e-4);
        // Per SVG 1.1/2 default `overflow: hidden` on the root `<svg>`, clip any geometry
        // that extends outside `view_box` to the viewport rectangle.
        let view_box_clip_contour: Option<[SvgContour; 1]> = if !doc.view_box.is_empty()
            && doc.view_box.width() > 0.0
            && doc.view_box.height() > 0.0
        {
            Some([rect_to_clip_contour(doc.view_box)])
        } else {
            None
        };

        let mut emitter = GeometryEmitter {
            limits,
            vertices: Vec::new(),
            indices: Vec::new(),
            paints: Vec::new(),
            gradient_stops: Vec::new(),
            gradient_transforms: Vec::new(),
            occluder_contours: Vec::new(),
            occluder_node_contours: Vec::new(),
            occluder_fill_contours: Vec::new(),
            occluder_fill_path_count: 0,
            geometry_bounds: SvgRect::EMPTY,
            stats: SvgGeometryStats::default(),
            emit_aa_fringes: self.emit_aa_fringes,
        };

        // Precompute accumulated rest world transforms, opacities, and visibility in pre-order.
        let rest_world = doc.compute_rest_world_transforms();
        let mut eff_opacities = Vec::with_capacity(doc.nodes.len());
        let mut eff_visible = Vec::with_capacity(doc.nodes.len());
        let mut isolation_groups: Vec<SvgIsolationRange> = Vec::new();
        let mut active_iso_stack: Vec<(u32, usize)> = Vec::new(); // (group_node_idx, iso_vec_idx)

        for node in &doc.nodes {
            let parent_op = node
                .parent
                .and_then(|p| eff_opacities.get(p as usize).copied())
                .unwrap_or(1.0);
            let parent_vis = node
                .parent
                .and_then(|p| eff_visible.get(p as usize).copied())
                .unwrap_or(true);
            eff_opacities.push((parent_op * node.opacity).clamp(0.0, 1.0));
            eff_visible.push(parent_vis && node.visible);
        }

        // Helper to test if `candidate` is a descendant of `ancestor` in pre-order tree.
        let is_descendant = |mut candidate: usize, ancestor: u32| -> bool {
            while let Some(p) = doc.nodes[candidate].parent {
                if p == ancestor {
                    return true;
                }
                candidate = p as usize;
            }
            false
        };

        // Emit paths in strict SVG document painter's order.
        for (node_idx, node) in doc.nodes.iter().enumerate() {
            // Close any finished isolation groups before processing a sibling/uncle node.
            while let Some(&(grp_idx, iso_idx)) = active_iso_stack.last() {
                if !is_descendant(node_idx, grp_idx) {
                    let end_idx = emitter.indices.len() as u32;
                    let start_idx = isolation_groups[iso_idx].first_index;
                    isolation_groups[iso_idx].index_count = end_idx.saturating_sub(start_idx);
                    active_iso_stack.pop();
                } else {
                    break;
                }
            }

            if !eff_visible[node_idx] {
                continue;
            }

            if let SvgNodeKind::Group {
                has_isolation: true,
                ..
            } = node.kind
            {
                let iso_idx = isolation_groups.len();
                isolation_groups.push(SvgIsolationRange {
                    node_index: node_idx as u32,
                    first_index: emitter.indices.len() as u32,
                    index_count: 0,
                    opacity: node.opacity,
                });
                active_iso_stack.push((node_idx as u32, iso_idx));
                continue;
            }

            let SvgNodeKind::Path(ref path) = node.kind else {
                continue;
            };
            let node_u16 = u16::try_from(node_idx).map_err(|_| SvgError::LimitExceeded {
                limit: "max_nodes",
                actual: node_idx as u32 + 1,
                max: u16::MAX as u32,
            })?;
            let node_op = eff_opacities[node_idx];
            let world_tf = rest_world[node_idx];
            let ancestor_clips = collect_ancestor_clips(doc, node_idx);
            // Scale stroke-expansion tolerance into local space so strokes remain crisp under group scaling.
            let tf_scale = world_tf
                .matrix2
                .x_axis
                .length()
                .max(world_tf.matrix2.y_axis.length())
                .max(1e-4);
            let local_stroke_tol = (cubic_tol / tf_scale).max(1e-6);

            let emit_fill = |emitter: &mut GeometryEmitter<'_>| -> Result<(), SvgError> {
                if let Some(fill_ref) = path.fill
                    && let Some(gpu_paint) = resolve_gpu_paint(
                        doc,
                        fill_ref,
                        node_op,
                        world_tf,
                        fallback,
                        &mut emitter.gradient_stops,
                        &mut emitter.gradient_transforms,
                    )
                {
                    let pid = emitter.push_paint(gpu_paint)?;
                    let world_contours = transform_contours(&path.contours, world_tf);
                    let mut effective_clips = ancestor_clips.clone();
                    if let Some(ref vb_clip) = view_box_clip_contour
                        && contours_overflow_rect(&world_contours, doc.view_box)
                    {
                        effective_clips.push((vb_clip.as_slice(), SvgFillRule::NonZero));
                    }
                    emitter.emit_arrangement(
                        &world_contours,
                        path.fill_rule,
                        &effective_clips,
                        cubic_tol,
                        node_u16,
                        pid,
                        false,
                    )?;
                }
                Ok(())
            };

            let emit_stroke = |emitter: &mut GeometryEmitter<'_>| -> Result<(), SvgError> {
                if let Some(ref stroke_def) = path.stroke
                    && let Some(gpu_paint) = resolve_gpu_paint(
                        doc,
                        stroke_def.paint,
                        node_op,
                        world_tf,
                        fallback,
                        &mut emitter.gradient_stops,
                        &mut emitter.gradient_transforms,
                    )
                {
                    // Expand stroke in local path space first (preserving stroke_width/caps/joins),
                    // then transform the resulting closed Bézier outline into document space.
                    let local_stroke_contours =
                        expand_stroke_to_contours(&path.contours, stroke_def, local_stroke_tol);
                    if !local_stroke_contours.is_empty() {
                        let world_stroke_contours =
                            transform_contours(&local_stroke_contours, world_tf);
                        let mut effective_clips = ancestor_clips.clone();
                        if let Some(ref vb_clip) = view_box_clip_contour
                            && contours_overflow_rect(&world_stroke_contours, doc.view_box)
                        {
                            effective_clips.push((vb_clip.as_slice(), SvgFillRule::NonZero));
                        }
                        let pid = emitter.push_paint(gpu_paint)?;
                        emitter.emit_arrangement(
                            &world_stroke_contours,
                            SvgFillRule::NonZero,
                            &effective_clips,
                            cubic_tol,
                            node_u16,
                            pid,
                            true,
                        )?;
                    }
                }
                Ok(())
            };

            match path.paint_order {
                SvgPaintOrder::FillAndStroke => {
                    emit_fill(&mut emitter)?;
                    emit_stroke(&mut emitter)?;
                }
                SvgPaintOrder::StrokeAndFill => {
                    emit_stroke(&mut emitter)?;
                    emit_fill(&mut emitter)?;
                }
            }
        }

        // Finalize any still-open isolation groups.
        let total_indices = emitter.indices.len() as u32;
        for &(_, iso_idx) in &active_iso_stack {
            let start_idx = isolation_groups[iso_idx].first_index;
            isolation_groups[iso_idx].index_count = total_indices.saturating_sub(start_idx);
        }
        isolation_groups.retain(|g| g.index_count > 0);

        // Union multi-path fill silhouettes into a single outer occluder boundary so nested
        // interior details (e.g. eyes/mouth inside a head) do not emit internal shadow casters.
        if emitter.occluder_fill_path_count >= 2 && !emitter.occluder_fill_contours.is_empty() {
            emitter.occluder_contours.clear();
            let union_arr = build_clipped_planar_arrangement(
                &emitter.occluder_fill_contours,
                SvgFillRule::NonZero,
                &[],
                cubic_tol,
            );
            extract_occluder_contours(
                &union_arr,
                (cubic_tol * 20.0).max(0.25),
                &mut emitter.occluder_contours,
            );
        }

        let content_bounds = if !emitter.geometry_bounds.is_empty() {
            emitter.geometry_bounds
        } else {
            doc.content_bounds
        };

        let convex_hull = compute_simplified_convex_hull(
            &emitter.occluder_contours,
            DEFAULT_SVG_COLLIDER_HULL_MAX_VERTICES,
        );

        Ok(DecodedSvgGeometry {
            view_box: doc.view_box,
            content_bounds,
            geometry_bounds: emitter.geometry_bounds,
            vertices: emitter.vertices,
            indices: emitter.indices,
            paints: emitter.paints,
            gradient_stops: emitter.gradient_stops,
            gradient_transforms: emitter.gradient_transforms,
            occluder_data: SvgOccluderData {
                contours: emitter.occluder_contours,
                fill_rule: SvgFillRule::NonZero,
                convex_hull,
                node_contours: emitter.occluder_node_contours,
            },
            isolation_groups,
            diagnostics: doc.diagnostics.clone(),
            stats: emitter.stats,
        })
    }
}

/// Default vertex budget for precomputed SVG convex hull colliders.
pub const DEFAULT_SVG_COLLIDER_HULL_MAX_VERTICES: usize = 12;

/// Computes a deterministic, strictly convex 2D hull in SVG document coordinates
/// from `contours` using Andrew's monotone chain, then simplifies it to at most
/// `max_vertices.max(3)` vertices by iteratively dropping the vertex whose removal
/// reduces hull area the least.
///
/// Returns an empty `Vec` if the input points are degenerate (fewer than 3 non-collinear points).
#[must_use]
pub fn compute_simplified_convex_hull(
    contours: &[SvgOccluderContour],
    max_vertices: usize,
) -> Vec<Vec2> {
    let mut pts: Vec<Vec2> = contours
        .iter()
        .flat_map(|c| c.points.iter().copied())
        .filter(|p| p.is_finite())
        .collect();
    if pts.len() < 3 {
        return Vec::new();
    }

    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));

    // Deduplicate coincident / near-coincident points.
    let mut unique: Vec<Vec2> = Vec::with_capacity(pts.len());
    for p in pts {
        if unique
            .last()
            .is_none_or(|prev| prev.distance_squared(p) > 1e-10)
        {
            unique.push(p);
        }
    }
    if unique.len() < 3 {
        return Vec::new();
    }

    #[inline]
    fn cross_f64(o: Vec2, a: Vec2, b: Vec2) -> f64 {
        let ax = (a.x as f64) - (o.x as f64);
        let ay = (a.y as f64) - (o.y as f64);
        let bx = (b.x as f64) - (o.x as f64);
        let by = (b.y as f64) - (o.y as f64);
        ax * by - ay * bx
    }

    let mut lower: Vec<Vec2> = Vec::with_capacity(unique.len());
    for &p in &unique {
        while lower.len() >= 2 && cross_f64(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0
        {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper: Vec<Vec2> = Vec::with_capacity(unique.len());
    for &p in unique.iter().rev() {
        while upper.len() >= 2 && cross_f64(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0
        {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    let mut hull = lower;

    if hull.len() < 3 {
        return Vec::new();
    }

    // Iteratively drop the vertex with minimum lost triangle area until within budget.
    let budget = max_vertices.max(3);
    while hull.len() > budget {
        let n = hull.len();
        let mut min_idx = 0;
        let mut min_area2 = f64::INFINITY;
        for i in 0..n {
            let prev = hull[(i + n - 1) % n];
            let curr = hull[i];
            let next = hull[(i + 1) % n];
            let area2 = cross_f64(prev, curr, next).abs();
            if area2 < min_area2 {
                min_area2 = area2;
                min_idx = i;
            }
        }
        hull.remove(min_idx);
    }

    // Verify non-degenerate positive area and edge lengths.
    let mut area2 = 0.0f64;
    for i in 0..hull.len() {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        if a.distance_squared(b) <= 1e-12 {
            return Vec::new();
        }
        area2 += (a.x as f64) * (b.y as f64) - (a.y as f64) * (b.x as f64);
    }
    if area2.abs() <= 1e-8 {
        return Vec::new();
    }

    hull
}
