//! Real-time SVG Intermediate Representation (IR), planar arrangement,
//! stroke expansion, and Loop-Blinn geometry generation for Replicant 2D.

pub mod arrangement;
pub mod backend;
pub mod ir;
pub mod parser;
pub mod stroke;
pub mod validate;

pub use arrangement::{
    BoundaryEdge, PlanarArrangementResult, PlanarSeg, build_clipped_planar_arrangement,
    build_planar_arrangement, normalize_contours_to_planar,
};
pub use backend::{
    DEFAULT_SVG_COLLIDER_HULL_MAX_VERTICES, DecodedSvgGeometry, GpuSvgGradientStop,
    GpuSvgGradientTransform, GpuSvgInstance, GpuSvgNodeResolved, GpuSvgPaint, GpuSvgVertex,
    LoopBlinnQuadraticBackend, PRIM_AA_FRINGE, PRIM_CURVE_CONCAVE, PRIM_CURVE_CONVEX,
    PRIM_INTERIOR, PRIM_KIND_MASK, SVG_PAINT_LINEAR_GRADIENT, SVG_PAINT_RADIAL_GRADIENT,
    SVG_PAINT_SOLID, SVG_SPREAD_PAD, SVG_SPREAD_REFLECT, SVG_SPREAD_REPEAT, SvgGeometryBackend,
    SvgGeometryStats, SvgIsolationRange, VERTEX_FLAG_FRINGE_OUTER, VERTEX_FLAG_IS_STROKE,
    compute_simplified_convex_hull,
};
pub use ir::{
    SvgClipPath, SvgContour, SvgDiagnostic, SvgDocument, SvgError, SvgFallbackPolicy, SvgFeature,
    SvgFillRule, SvgGradientStop, SvgLineCap, SvgLineJoin, SvgLoadLimits, SvgNode, SvgNodeKind,
    SvgNodeOccluderContours, SvgOccluderContour, SvgOccluderData, SvgPaintDef, SvgPaintOrder,
    SvgPaintRef, SvgPathGeometry, SvgRect, SvgSegment, SvgSpreadMethod, SvgStrokeDef,
};
pub use parser::parse_svg;
pub use stroke::expand_stroke_to_contours;
pub use validate::validate_decoded_geometry;
