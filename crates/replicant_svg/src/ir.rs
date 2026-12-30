//! Semantic Intermediate Representation (IR) for normalized SVG documents.
//!
//! [`SvgDocument`] is intentionally decoupled from any specific GPU geometry backend
//! (Loop-Blinn quadratic, adaptive CPU mesh, or future GPU-native vector renderers).

use std::collections::HashMap;
use std::fmt;

use glam::{Affine2, Vec2};
use serde::{Deserialize, Serialize};

/// Axis-aligned 2D rectangle in SVG coordinate space (`min <= max` when non-empty).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SvgRect {
    pub min: Vec2,
    pub max: Vec2,
}

impl SvgRect {
    pub const EMPTY: Self = Self {
        min: Vec2::new(f32::INFINITY, f32::INFINITY),
        max: Vec2::new(f32::NEG_INFINITY, f32::NEG_INFINITY),
    };

    #[inline]
    #[must_use]
    pub const fn new(min: Vec2, max: Vec2) -> Self {
        Self { min, max }
    }

    #[inline]
    #[must_use]
    pub fn from_xywh(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self {
            min: Vec2::new(x, y),
            max: Vec2::new(x + w.max(0.0), y + h.max(0.0)),
        }
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y
    }

    #[inline]
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.min.is_finite() && self.max.is_finite()
    }

    #[inline]
    #[must_use]
    pub fn size(&self) -> Vec2 {
        if self.is_empty() {
            Vec2::ZERO
        } else {
            self.max - self.min
        }
    }

    #[inline]
    #[must_use]
    pub fn width(&self) -> f32 {
        self.size().x
    }

    #[inline]
    #[must_use]
    pub fn height(&self) -> f32 {
        self.size().y
    }

    #[inline]
    #[must_use]
    pub fn max_extent(&self) -> f32 {
        let s = self.size();
        s.x.max(s.y)
    }

    #[inline]
    pub fn include_point(&mut self, p: Vec2) {
        if p.is_finite() {
            self.min = self.min.min(p);
            self.max = self.max.max(p);
        }
    }

    #[inline]
    pub fn include_rect(&mut self, other: Self) {
        if !other.is_empty() && other.is_finite() {
            self.min = self.min.min(other.min);
            self.max = self.max.max(other.max);
        }
    }

    #[inline]
    #[must_use]
    pub fn intersects(&self, other: &Self) -> bool {
        if self.is_empty() || other.is_empty() {
            return false;
        }
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
    }

    #[inline]
    #[must_use]
    pub fn contains_point(&self, p: Vec2, eps: f32) -> bool {
        if self.is_empty() {
            return false;
        }
        p.x >= self.min.x - eps
            && p.x <= self.max.x + eps
            && p.y >= self.min.y - eps
            && p.y <= self.max.y + eps
    }

    /// Transforms all four corners of this rectangle by `affine` and returns the enclosing AABB.
    #[inline]
    #[must_use]
    pub fn transform_aabb(&self, affine: Affine2) -> Self {
        if self.is_empty() {
            return Self::EMPTY;
        }
        let mut out = Self::EMPTY;
        out.include_point(affine.transform_point2(Vec2::new(self.min.x, self.min.y)));
        out.include_point(affine.transform_point2(Vec2::new(self.max.x, self.min.y)));
        out.include_point(affine.transform_point2(Vec2::new(self.min.x, self.max.y)));
        out.include_point(affine.transform_point2(Vec2::new(self.max.x, self.max.y)));
        out
    }
}

impl Default for SvgRect {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// Complexity limits enforced during SVG parsing and geometry generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SvgLoadLimits {
    /// Maximum nodes in `SvgDocument::nodes` (must fit in `u16` node index).
    pub max_nodes: u32,
    /// Maximum paints in `SvgDocument::paints` (must fit in `u16` paint index).
    pub max_paints: u32,
    /// Maximum path nodes.
    pub max_paths: u32,
    /// Maximum total curve/line segments across the document.
    pub max_segments: u32,
    /// Maximum total generated GPU vertices.
    pub max_vertices: u32,
    /// Maximum gradient stops across the document.
    pub max_gradient_stops: u32,
    /// Maximum group nesting depth.
    pub max_nesting_depth: u32,
}

impl Default for SvgLoadLimits {
    fn default() -> Self {
        Self {
            max_nodes: 4_096,
            max_paints: 4_096,
            max_paths: 4_096,
            max_segments: 65_536,
            max_vertices: 262_144,
            max_gradient_stops: 4_096,
            max_nesting_depth: 64,
        }
    }
}

/// Configurable fallback behavior when encountering an unsupported paint (e.g. gradients in Phase 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SvgFallbackPolicy {
    /// Render using the first gradient stop color (or solid white if none) and emit a diagnostic.
    #[default]
    FirstStop,
    /// Render in bright magenta (`#FF00FF`) for visual QA and emit a diagnostic.
    MagentaDebug,
    /// Skip the unsupported paint and emit a diagnostic.
    Skip,
}

/// Unsupported or restricted SVG feature categories reported via [`SvgDiagnostic`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SvgFeature {
    LinearGradient,
    RadialGradient,
    PatternPaint,
    GroupOpacityIsolation,
    ClipPath,
    Mask,
    Filter,
    BlendMode,
    RasterImage,
    Text,
    ExternalReference,
}

/// Non-fatal diagnostic emitted during SVG loading or geometry generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SvgDiagnostic {
    UnsupportedFeature {
        feature: SvgFeature,
        node_id: Option<String>,
    },
    LimitExceeded {
        limit: String,
        actual: u32,
        max: u32,
    },
    InvalidGeometry {
        node_id: Option<String>,
        reason: String,
    },
    MissingResource {
        resource: String,
    },
}

/// Fatal errors returned by SVG parsing, geometry generation, or validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SvgError {
    Parse(String),
    LimitExceeded {
        limit: &'static str,
        actual: u32,
        max: u32,
    },
    Geometry(String),
    Validation(String),
}

impl fmt::Display for SvgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(msg) => write!(f, "SVG parse error: {msg}"),
            Self::LimitExceeded { limit, actual, max } => {
                write!(f, "SVG limit exceeded for {limit}: {actual} > {max}")
            }
            Self::Geometry(msg) => write!(f, "SVG geometry error: {msg}"),
            Self::Validation(msg) => write!(f, "SVG validation error: {msg}"),
        }
    }
}

impl std::error::Error for SvgError {}

/// SVG path fill rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SvgFillRule {
    #[default]
    NonZero,
    EvenOdd,
}

/// SVG stroke line cap style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SvgLineCap {
    #[default]
    Butt,
    Round,
    Square,
}

/// SVG stroke line join style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SvgLineJoin {
    #[default]
    Miter,
    MiterClip,
    Round,
    Bevel,
}

/// Single gradient stop preserved in IR for Phase 4 gradients and Phase 1 fallbacks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SvgGradientStop {
    pub offset: f32,
    /// sRGB RGBA8 color (`[r, g, b, a]`).
    pub rgba8: [u8; 4],
}

/// Gradient spread method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SvgSpreadMethod {
    #[default]
    Pad,
    Reflect,
    Repeat,
}

/// Paint definition stored in `SvgDocument::paints`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SvgPaintDef {
    /// Solid sRGB RGBA8 color (`[r, g, b, a]`).
    Solid { rgba8: [u8; 4] },
    /// Linear gradient (preserved in IR; evaluated in Phase 4 or via [`SvgFallbackPolicy`] in Phase 1).
    LinearGradient {
        start: Vec2,
        end: Vec2,
        transform: Affine2,
        spread: SvgSpreadMethod,
        stops: Vec<SvgGradientStop>,
    },
    /// Radial gradient (preserved in IR; evaluated in Phase 4 or via [`SvgFallbackPolicy`] in Phase 1).
    RadialGradient {
        center: Vec2,
        focal: Vec2,
        radius: f32,
        transform: Affine2,
        spread: SvgSpreadMethod,
        stops: Vec<SvgGradientStop>,
    },
}

/// Reference to a paint in `SvgDocument::paints` paired with per-fill/per-stroke opacity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SvgPaintRef {
    pub paint_index: u16,
    pub opacity: f32,
}

/// Stroke definition preserved in IR.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgStrokeDef {
    pub paint: SvgPaintRef,
    pub width: f32,
    pub line_cap: SvgLineCap,
    pub line_join: SvgLineJoin,
    pub miter_limit: f32,
    pub dash_array: Vec<f32>,
    pub dash_offset: f32,
}

/// Individual curve or line segment preserved in [`SvgContour`].
///
/// Cubic Béziers are preserved intact so geometry backends can choose their own
/// approximation or native rendering strategy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SvgSegment {
    Line { p0: Vec2, p1: Vec2 },
    Quadratic { p0: Vec2, p1: Vec2, p2: Vec2 },
    Cubic { p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2 },
}

impl SvgSegment {
    /// Returns the starting point of this segment.
    #[inline]
    #[must_use]
    pub const fn start(&self) -> Vec2 {
        match *self {
            Self::Line { p0, .. }
            | Self::Quadratic { p0, .. }
            | Self::Cubic { p0, .. } => p0,
        }
    }

    /// Returns the ending point of this segment.
    #[inline]
    #[must_use]
    pub const fn end(&self) -> Vec2 {
        match *self {
            Self::Line { p1, .. } => p1,
            Self::Quadratic { p2, .. } => p2,
            Self::Cubic { p3, .. } => p3,
        }
    }

    /// Computes a tight bounding box (exact curve extrema for quadratics and cubics).
    #[must_use]
    pub fn tight_bounds(&self) -> SvgRect {
        match *self {
            Self::Line { p0, p1 } => {
                let mut r = SvgRect::EMPTY;
                r.include_point(p0);
                r.include_point(p1);
                r
            }
            Self::Quadratic { p0, p1, p2 } => {
                let q = lyon_geom::QuadraticBezierSegment {
                    from: lyon_geom::point(p0.x, p0.y),
                    ctrl: lyon_geom::point(p1.x, p1.y),
                    to: lyon_geom::point(p2.x, p2.y),
                };
                let b = q.bounding_box();
                SvgRect::new(Vec2::new(b.min.x, b.min.y), Vec2::new(b.max.x, b.max.y))
            }
            Self::Cubic { p0, p1, p2, p3 } => {
                let c = lyon_geom::CubicBezierSegment {
                    from: lyon_geom::point(p0.x, p0.y),
                    ctrl1: lyon_geom::point(p1.x, p1.y),
                    ctrl2: lyon_geom::point(p2.x, p2.y),
                    to: lyon_geom::point(p3.x, p3.y),
                };
                let b = c.bounding_box();
                SvgRect::new(Vec2::new(b.min.x, b.min.y), Vec2::new(b.max.x, b.max.y))
            }
        }
    }
}

/// A single continuous subpath (contour) in [`SvgPathGeometry`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgContour {
    pub segments: Vec<SvgSegment>,
    pub closed: bool,
}

impl SvgContour {
    #[must_use]
    pub fn tight_bounds(&self) -> SvgRect {
        let mut r = SvgRect::EMPTY;
        for seg in &self.segments {
            r.include_rect(seg.tight_bounds());
        }
        r
    }
}

/// Order in which fill and stroke are painted on a path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SvgPaintOrder {
    #[default]
    FillAndStroke,
    StrokeAndFill,
}

/// Normalized vector path geometry attached to an [`SvgNode`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgPathGeometry {
    pub contours: Vec<SvgContour>,
    pub fill_rule: SvgFillRule,
    pub paint_order: SvgPaintOrder,
    pub fill: Option<SvgPaintRef>,
    pub stroke: Option<SvgStrokeDef>,
}

impl SvgPathGeometry {
    #[must_use]
    pub fn tight_bounds(&self) -> SvgRect {
        let mut r = SvgRect::EMPTY;
        for c in &self.contours {
            r.include_rect(c.tight_bounds());
        }
        r
    }
}

/// Vector clip path normalized into document space (from SVG `<clipPath>`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgClipPath {
    pub contours: Vec<SvgContour>,
    pub fill_rule: SvgFillRule,
}

/// Decoupled shadow/collision occluder contour in SVG document space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgOccluderContour {
    pub points: Vec<Vec2>,
    pub closed: bool,
}

/// Per-node fill occluder contours in SVG document space (rest pose), used when
/// `SvgNodeOverrides` animates individual nodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgNodeOccluderContours {
    pub node_index: u32,
    pub contours: Vec<SvgOccluderContour>,
}

/// Optional decoupled vector occluder representation extracted from an SVG document
/// for 2D lighting shadow casters and 2D physics convex-hull colliders (separate from visual render triangles).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SvgOccluderData {
    pub contours: Vec<SvgOccluderContour>,
    pub fill_rule: SvgFillRule,
    /// Precomputed simplified 2D convex hull in SVG document coordinates (at most
    /// [`crate::DEFAULT_SVG_COLLIDER_HULL_MAX_VERTICES`] vertices), used for zero-cost
    /// runtime `ConvexHull` collider derivation.
    #[serde(default)]
    pub convex_hull: Vec<Vec2>,
    /// Per-node fill contours in SVG document space (rest pose) for animated light occlusion.
    #[serde(default)]
    pub node_contours: Vec<SvgNodeOccluderContours>,
}

/// Kind of node in the pre-order [`SvgDocument::nodes`] hierarchy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SvgNodeKind {
    /// Group container (`<g>`). `has_isolation` is true when `opacity < 1.0` with >1 child.
    Group {
        has_isolation: bool,
        clip_path: Option<SvgClipPath>,
    },
    /// Renderable vector path (`<path>`, `<circle>`, `<rect>`, etc. normalized by `usvg`).
    Path(SvgPathGeometry),
}

/// Node in the pre-order [`SvgDocument::nodes`] hierarchy (`parent_index < child_index`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgNode {
    pub id: Option<String>,
    /// Human-readable editor label (e.g. `inkscape:label` or `data-name`), if present.
    #[serde(default)]
    pub label: Option<String>,
    pub parent: Option<u32>,
    /// Local transform relative to `parent` (or document root if `parent` is `None`).
    pub rest_transform: Affine2,
    /// Tight local-space bounds (used to compute conservative animated bounds during extraction).
    pub local_bounds: SvgRect,
    pub opacity: f32,
    pub visible: bool,
    pub kind: SvgNodeKind,
}

/// Backend-independent semantic Intermediate Representation of a parsed SVG file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgDocument {
    /// SVG document coordinate system (`viewBox` or root width/height).
    pub view_box: SvgRect,
    /// Tight bounding box of visible content in document space.
    pub content_bounds: SvgRect,
    /// Pre-order node tree (`parent < child` always holds).
    pub nodes: Vec<SvgNode>,
    /// Lookup from SVG `id` attribute to index in `nodes` (for authoring/setup resolution).
    pub node_id_map: HashMap<String, u32>,
    /// Immutable paint table referenced by `SvgPaintRef::paint_index`.
    pub paints: Vec<SvgPaintDef>,
    /// Non-fatal diagnostics collected during parsing & normalization.
    pub diagnostics: Vec<SvgDiagnostic>,
}

impl SvgDocument {
    /// Looks up the stable node index for an SVG element `id`.
    #[inline]
    #[must_use]
    pub fn node_index(&self, id: &str) -> Option<u32> {
        self.node_id_map.get(id).copied()
    }

    /// Computes the world/document rest transform for every node in a single pre-order pass.
    #[must_use]
    pub fn compute_rest_world_transforms(&self) -> Vec<Affine2> {
        let mut world = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let parent_tf = node
                .parent
                .and_then(|p| world.get(p as usize).copied())
                .unwrap_or(Affine2::IDENTITY);
            world.push(parent_tf * node.rest_transform);
        }
        world
    }
}
