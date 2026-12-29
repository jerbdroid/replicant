//! 2D Sprite ECS component, sorting layers, and deterministic 64-bit sort keys.

use std::f32::consts::{FRAC_PI_6, PI};

use glam::Vec2;
use replicant_assets::{Handle, SvgAsset, TextureAsset};
use replicant_gfx::{
    BindlessTextureIndex, BlendMode2d, Color, GpuSpriteInstance, SpriteFilter, SpriteShapeKind,
};
use serde::{Deserialize, Serialize};

use super::atlas::{AtlasRegionId, TextureAtlas};
use super::svg::{DEFAULT_UNITS_PER_SVG_UNIT, SvgAspectMode, SvgBoundsMode};

/// Coarse 2D rendering layer (`0` renders furthest back, `255` renders furthest forward).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SortingLayer(pub u8);

impl SortingLayer {
    pub const BACKGROUND: Self = Self(0);
    pub const GROUND: Self = Self(32);
    pub const MIDGROUND: Self = Self(64);
    pub const ENTITIES: Self = Self(128);
    pub const FOREGROUND: Self = Self(192);
    pub const VFX: Self = Self(224);
}

impl Default for SortingLayer {
    #[inline]
    fn default() -> Self {
        Self::ENTITIES
    }
}

/// Explicit painter's-order sorting component for 2D sprites and tilemaps.
///
/// When `y_sort` is `true`, entities with lower world Y (`y + y_sort_offset`) render
/// **in front of** entities with higher world Y (standard top-down 2D sorting).
/// When `y_sort` is `false`, entities sort ascending by `GlobalTransform::translation().z`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SortOrder2d {
    pub layer: SortingLayer,
    pub order_in_layer: i16,
    pub y_sort: bool,
    /// Offset added to world Y when `y_sort` is enabled (e.g., feet pivot offset).
    pub y_sort_offset: f32,
}

impl Default for SortOrder2d {
    fn default() -> Self {
        Self {
            layer: SortingLayer::ENTITIES,
            order_in_layer: 0,
            y_sort: false,
            y_sort_offset: 0.0,
        }
    }
}

impl SortOrder2d {
    #[inline]
    #[must_use]
    pub const fn new(layer: SortingLayer, order_in_layer: i16) -> Self {
        Self {
            layer,
            order_in_layer,
            y_sort: false,
            y_sort_offset: 0.0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn y_sorted(layer: SortingLayer, order_in_layer: i16) -> Self {
        Self {
            layer,
            order_in_layer,
            y_sort: true,
            y_sort_offset: 0.0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_y_sort_offset(mut self, offset: f32) -> Self {
        self.y_sort_offset = offset;
        self
    }
}

/// Deterministic 64-bit back-to-front painter's order key for 2D drawables.
///
/// Bit layout (MSB → LSB):
/// - `63..56` (8 bits):  [`SortingLayer`]
/// - `55..40` (16 bits): `order_in_layer` (bias-encoded `i16` → `u16`)
/// - `39..16` (24 bits): order-preserving quantized IEEE-754 float (`z` or `-(y + offset)`)
/// - `15..12` (4 bits):  [`BlendMode2d`] (reduces pipeline switches among co-planar sprites)
/// - `11..0`  (12 bits): entity index tie-breaker (zero flickering across frames)
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SpriteSortKey(pub u64);

impl SpriteSortKey {
    /// Converts any finite `f32` into a 24-bit unsigned integer whose numeric order
    /// matches IEEE-754 ascending float order.
    #[inline]
    #[must_use]
    fn encode_sortable_f24(value: f32) -> u32 {
        let bits = if value.is_nan() { 0.0_f32.to_bits() } else { value.to_bits() };
        let mask = if (bits & 0x8000_0000) != 0 {
            0xFFFF_FFFF
        } else {
            0x8000_0000
        };
        (bits ^ mask) >> 8
    }

    #[inline]
    #[must_use]
    pub fn build(
        sort: SortOrder2d,
        world_y: f32,
        world_z: f32,
        blend: BlendMode2d,
        entity_index: u32,
    ) -> Self {
        let layer_bits = u64::from(sort.layer.0) << 56;
        let sub_order = (i32::from(sort.order_in_layer) - i32::from(i16::MIN)) as u16;
        let order_bits = u64::from(sub_order) << 40;
        let depth_val = if sort.y_sort {
            -(world_y + sort.y_sort_offset)
        } else {
            world_z
        };
        let depth_bits = u64::from(Self::encode_sortable_f24(depth_val) & 0x00FF_FFFF) << 16;
        let blend_bits = u64::from((blend as u8) & 0x0F) << 12;
        let tie_bits = u64::from(entity_index & 0x0FFF);
        Self(layer_bits | order_bits | depth_bits | blend_bits | tie_bits)
    }
}

/// Analytical 2D primitive shape evaluated per-pixel in `shaders/sprite_2d.slang`.
///
/// Works with both solid colored sprites and textured/atlas sprites (acting as an alpha mask).
/// Defaults to [`SpriteShape::Rect`] with zero SDF overhead.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum SpriteShape {
    /// Standard full-quad rectangle (fast path; zero SDF evaluation overhead).
    #[default]
    Rect,
    /// Rectangle with circular corners (`corner_radius` in world units, clamped to `min(w, h) * 0.5`).
    RoundedRect { corner_radius: f32 },
    /// Inscribed circle (`radius = min(width, height) * 0.5`).
    Circle,
    /// Axis-aligned ellipse filling `(width, height)`.
    Ellipse,
    /// Hollow circle/annulus (`thickness` in world units, clamped to outer radius).
    Ring { thickness: f32 },
    /// Stadium / capsule oriented automatically along the longer axis of `(width, height)`.
    Capsule,
    /// Isosceles/skewed triangle (`apex_offset` in `[-0.5, 0.5]` shifts top apex horizontally).
    Triangle { apex_offset: f32 },
    /// Regular convex N-gon (`sides >= 3`, e.g. 3=triangle, 5=pentagon, 6=hexagon, 8=octagon).
    ///
    /// `rotation_rad == 0.0` places vertex 0 at the top (`+Y`); e.g. `FRAC_PI_6` produces a flat-top hexagon.
    /// `corner_radius` is in world units (clamped to the polygon's apothem).
    RegularPolygon {
        sides: u8,
        #[serde(default)]
        rotation_rad: f32,
        #[serde(default)]
        corner_radius: f32,
    },
    /// Regular N-pointed star (`points >= 3`, `inner_ratio` in `[0.05, 0.99]`).
    Star {
        points: u8,
        inner_ratio: f32,
        #[serde(default)]
        rotation_rad: f32,
    },
}

impl SpriteShape {
    /// Returns the corresponding low-level GPU [`SpriteShapeKind`].
    #[inline]
    #[must_use]
    pub const fn kind(self) -> SpriteShapeKind {
        match self {
            Self::Rect => SpriteShapeKind::Rect,
            Self::Circle => SpriteShapeKind::Circle,
            Self::Ellipse => SpriteShapeKind::Ellipse,
            Self::RoundedRect { .. } => SpriteShapeKind::RoundedRect,
            Self::Ring { .. } => SpriteShapeKind::Ring,
            Self::Capsule => SpriteShapeKind::Capsule,
            Self::Triangle { .. } => SpriteShapeKind::Triangle,
            Self::RegularPolygon { .. } => SpriteShapeKind::RegularPolygon,
            Self::Star { .. } => SpriteShapeKind::Star,
        }
    }

    /// Encodes this shape and `hard_edges` onto a [`GpuSpriteInstance`].
    ///
    /// Uses `instance.basis_xy` to normalize world-space corner radii for [`Self::RegularPolygon`]
    /// so non-uniform transforms remain consistent with `shaders/sprite_2d.slang`.
    pub fn apply_to_instance(self, instance: &mut GpuSpriteInstance, hard_edges: bool) {
        match self {
            Self::Rect => {
                instance.set_shape_raw(SpriteShapeKind::Rect, 0.0, 0, hard_edges);
            }
            Self::Circle => {
                instance.set_shape_raw(SpriteShapeKind::Circle, 0.0, 0, hard_edges);
            }
            Self::Ellipse => {
                instance.set_shape_raw(SpriteShapeKind::Ellipse, 0.0, 0, hard_edges);
            }
            Self::RoundedRect { corner_radius } => {
                instance.set_shape_raw(
                    SpriteShapeKind::RoundedRect,
                    corner_radius.max(0.0),
                    0,
                    hard_edges,
                );
            }
            Self::Ring { thickness } => {
                instance.set_shape_raw(
                    SpriteShapeKind::Ring,
                    thickness.max(0.0),
                    0,
                    hard_edges,
                );
            }
            Self::Capsule => {
                instance.set_shape_raw(SpriteShapeKind::Capsule, 0.0, 0, hard_edges);
            }
            Self::Triangle { apex_offset } => {
                instance.set_shape_raw(
                    SpriteShapeKind::Triangle,
                    apex_offset.clamp(-0.5, 0.5),
                    0,
                    hard_edges,
                );
            }
            Self::RegularPolygon {
                sides,
                rotation_rad,
                corner_radius,
            } => {
                let n = sides.max(3);
                let col0_len = Vec2::new(instance.basis_xy[0], instance.basis_xy[1]).length();
                let col1_len = Vec2::new(instance.basis_xy[2], instance.basis_xy[3]).length();
                let radius = 0.5 * col0_len.min(col1_len);
                let apothem = radius * (PI / f32::from(n)).cos();
                let corner_norm = if apothem > 1e-6 {
                    (corner_radius.max(0.0) / apothem).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                instance.set_shape_raw(
                    SpriteShapeKind::RegularPolygon,
                    rotation_rad,
                    GpuSpriteInstance::pack_shape_param1(n, corner_norm),
                    hard_edges,
                );
            }
            Self::Star {
                points,
                inner_ratio,
                rotation_rad,
            } => {
                let n = points.max(3);
                instance.set_shape_raw(
                    SpriteShapeKind::Star,
                    rotation_rad,
                    GpuSpriteInstance::pack_shape_param1(n, inner_ratio.clamp(0.05, 0.99)),
                    hard_edges,
                );
            }
        }
    }
}

/// 2D Sprite ECS component paired with [`super::super::Transform`] / [`super::super::GlobalTransform`].
///
/// Supports:
/// - Solid colored quads & analytical 2D primitives (`Sprite::solid`, `Sprite::circle`, `Sprite::hexagon`, ...)
/// - Asset-backed textures (`Handle<TextureAsset>`) with hot-reload & optional shape masking
/// - Atlas sub-regions (`Handle<TextureAtlas>` + [`AtlasRegionId`])
/// - Direct bindless textures (`BindlessTextureIndex`, useful for procedural/runtime textures)
#[derive(Debug, Clone)]
pub struct Sprite {
    /// Managed texture asset handle (preferred for file-backed spritesheets & textures).
    pub texture: Option<Handle<TextureAsset>>,
    /// Managed real-time vector SVG asset handle. When `Some`, this sprite renders through
    /// the resolution-independent Loop-Blinn vector pipeline (`Svg2dRenderer`) instead of a
    /// raster quad.
    pub svg: Option<Handle<SvgAsset>>,
    /// Explicit world units per SVG coordinate unit when `svg` is `Some` and `custom_size` is `None`.
    pub svg_units_per_svg_unit: f32,
    /// Aspect-ratio fitting policy when `svg` is `Some` and `custom_size` is `Some`.
    pub svg_aspect_mode: SvgAspectMode,
    /// Source bounds (`ViewBox` or `Content`) used when `svg` is `Some`.
    pub svg_bounds_mode: SvgBoundsMode,
    /// Straight-edge AA fringe width in physical pixels when `svg` is `Some` (default `1.0`).
    pub svg_aa_fringe_px: f32,
    /// Direct bindless texture override (used when `texture` is `None`).
    pub bindless_texture: Option<BindlessTextureIndex>,
    /// Optional managed 2D normal-map texture asset for lit sprites.
    pub normal_map: Option<Handle<TextureAsset>>,
    /// Direct bindless 2D normal-map override (used when `normal_map` is `None`).
    pub bindless_normal_map: Option<BindlessTextureIndex>,
    /// Optional texture atlas handle providing sub-region UVs and pixel size.
    pub atlas: Option<Handle<TextureAtlas>>,
    /// Region inside `atlas` to sample.
    pub region: Option<AtlasRegionId>,
    /// Explicit normalized `(uv_min, uv_max)` override (takes precedence over `atlas`/`region`).
    pub uv_rect: Option<([f32; 2], [f32; 2])>,
    /// Explicit world-space `(width, height)`. When `None`, derived from atlas/texture pixel
    /// dimensions divided by `Camera2d::sprite_ppu()`, or `(1.0, 1.0)` as fallback.
    pub custom_size: Option<Vec2>,
    /// Normalized pivot point in `[0, 1]` (`[0.5, 0.5]` = center, `[0.5, 0.0]` = bottom-center).
    pub anchor: Vec2,
    /// sRGB RGBA8 tint multiplied with sampled texel color.
    pub color: Color,
    /// Analytical 2D primitive shape (defaults to [`SpriteShape::Rect`]).
    pub shape: SpriteShape,
    /// When `true`, primitive shapes use binary hard-edge cutoff (`d <= 0.0`) instead of `fwidth` AA.
    pub hard_edges: bool,
    pub flip_x: bool,
    pub flip_y: bool,
    pub filter: SpriteFilter,
    pub blend: BlendMode2d,
    pub visible: bool,
    /// Linear RGB emissive tint for 2D GI (`LightingMode2d::RayTraced`).
    pub emissive_color: [f32; 3],
    /// Emissive radiance multiplier (`0.0` = non-emissive; `> 0.0` emits into 2D GI).
    pub emissive_intensity: f32,
    /// Mirror reflectivity (`0.0` = diffuse, `1.0` = full mirror) for 2D optics pass.
    pub reflectivity: f32,
    /// Index of refraction (`0.0` = opaque/off, `1.33` = water, `1.50` = glass) for 2D optics pass.
    pub ior: f32,
    /// 32-bit 2D light layer bitmask tested against [`PointLight2d::light_mask`] and
    /// [`AmbientLight2d::light_mask`] (`0` = unaffected by lighting / unlit; default `1`).
    pub light_layers: u32,
}

impl Default for Sprite {
    fn default() -> Self {
        Self {
            texture: None,
            svg: None,
            svg_units_per_svg_unit: DEFAULT_UNITS_PER_SVG_UNIT,
            svg_aspect_mode: SvgAspectMode::Preserve,
            svg_bounds_mode: SvgBoundsMode::ViewBox,
            svg_aa_fringe_px: 1.0,
            bindless_texture: None,
            normal_map: None,
            bindless_normal_map: None,
            atlas: None,
            region: None,
            uv_rect: None,
            custom_size: None,
            anchor: Vec2::splat(0.5),
            color: Color::WHITE,
            shape: SpriteShape::Rect,
            hard_edges: false,
            flip_x: false,
            flip_y: false,
            filter: SpriteFilter::Nearest,
            blend: BlendMode2d::Alpha,
            visible: true,
            emissive_color: [1.0, 1.0, 1.0],
            emissive_intensity: 0.0,
            reflectivity: 0.0,
            ior: 0.0,
            light_layers: 1,
        }
    }
}

impl Sprite {
    /// Creates a solid-color untextured 2D rectangle sprite.
    #[must_use]
    pub fn solid(size: Vec2, color: impl Into<Color>) -> Self {
        Self {
            custom_size: Some(size),
            color: color.into(),
            ..Self::default()
        }
    }

    /// Creates a real-time vector 2D sprite backed by a managed [`SvgAsset`].
    ///
    /// Defaults to [`BlendMode2d::Premultiplied`] for artifact-free analytic anti-aliasing.
    #[must_use]
    pub fn from_svg(svg: Handle<SvgAsset>) -> Self {
        Self {
            svg: Some(svg),
            blend: BlendMode2d::Premultiplied,
            ..Self::default()
        }
    }

    /// Builds an [`Svg2d`](super::svg::Svg2d) view matching this sprite's SVG layout settings
    /// so rendering, lighting occluders, and 2D colliders share identical SVG-to-local transforms.
    #[must_use]
    pub fn to_svg_2d_view(&self) -> super::svg::Svg2d {
        super::svg::Svg2d {
            asset: self.svg.clone(),
            size: self.custom_size,
            units_per_svg_unit: self.svg_units_per_svg_unit,
            aspect_mode: self.svg_aspect_mode,
            bounds_mode: self.svg_bounds_mode,
            anchor: self.anchor,
            color: self.color,
            flip_x: self.flip_x,
            flip_y: self.flip_y,
            blend: self.blend,
            hard_edges: self.hard_edges,
            aa_fringe_px: self.svg_aa_fringe_px,
            light_layers: self.light_layers,
            unlit: self.light_layers == 0,
            visible: self.visible,
        }
    }

    /// Sets linear RGB emissive radiance for 2D GI (`LightingMode2d::RayTraced`).
    #[inline]
    #[must_use]
    pub const fn with_emissive(mut self, color: [f32; 3], intensity: f32) -> Self {
        self.emissive_color = color;
        self.emissive_intensity = intensity;
        self
    }

    /// Sets mirror reflectivity (`0.0..=1.0`) for the 2D optics pass.
    #[inline]
    #[must_use]
    pub fn with_reflectivity(mut self, reflectivity: f32) -> Self {
        self.reflectivity = reflectivity.clamp(0.0, 1.0);
        self
    }

    /// Sets index of refraction (`0.0` = disabled, `1.0..=2.5`) for the 2D optics pass.
    #[inline]
    #[must_use]
    pub fn with_ior(mut self, ior: f32) -> Self {
        self.ior = if ior <= 0.0 { 0.0 } else { ior.clamp(1.0, 2.5) };
        self
    }

    /// Sets the 32-bit 2D light layer membership mask (`0` = unlit; default `1`).
    #[inline]
    #[must_use]
    pub const fn with_light_layers(mut self, light_layers: u32) -> Self {
        self.light_layers = light_layers;
        self
    }

    /// Marks this sprite as unaffected by 2D lighting (`light_layers = 0`).
    #[inline]
    #[must_use]
    pub const fn unlit(mut self) -> Self {
        self.light_layers = 0;
        self
    }

    /// Creates a solid-color 2D rectangle primitive (alias for [`Self::solid`]).
    #[must_use]
    pub fn rect(size: Vec2, color: impl Into<Color>) -> Self {
        Self::solid(size, color)
    }

    /// Creates a solid-color 2D rounded rectangle primitive.
    #[must_use]
    pub fn rounded_rect(size: Vec2, corner_radius: f32, color: impl Into<Color>) -> Self {
        Self::solid(size, color).with_shape(SpriteShape::RoundedRect { corner_radius })
    }

    /// Creates a solid-color 2D circle primitive with world-space `radius`.
    #[must_use]
    pub fn circle(radius: f32, color: impl Into<Color>) -> Self {
        let d = (radius.max(0.0)) * 2.0;
        Self::solid(Vec2::splat(d), color).with_shape(SpriteShape::Circle)
    }

    /// Creates a solid-color 2D axis-aligned ellipse primitive filling `size`.
    #[must_use]
    pub fn ellipse(size: Vec2, color: impl Into<Color>) -> Self {
        Self::solid(size, color).with_shape(SpriteShape::Ellipse)
    }

    /// Creates a solid-color 2D hollow ring / annulus primitive.
    #[must_use]
    pub fn ring(outer_radius: f32, thickness: f32, color: impl Into<Color>) -> Self {
        let d = (outer_radius.max(0.0)) * 2.0;
        Self::solid(Vec2::splat(d), color).with_shape(SpriteShape::Ring { thickness })
    }

    /// Creates a solid-color 2D stadium / capsule primitive oriented along the longer axis of `size`.
    #[must_use]
    pub fn capsule(size: Vec2, color: impl Into<Color>) -> Self {
        Self::solid(size, color).with_shape(SpriteShape::Capsule)
    }

    /// Creates a solid-color 2D isosceles triangle primitive filling `size`.
    #[must_use]
    pub fn triangle(size: Vec2, color: impl Into<Color>) -> Self {
        Self::solid(size, color).with_shape(SpriteShape::Triangle { apex_offset: 0.0 })
    }

    /// Creates a solid-color 2D regular hexagon primitive with circumradius `radius`.
    #[must_use]
    pub fn hexagon(radius: f32, flat_top: bool, color: impl Into<Color>) -> Self {
        let d = (radius.max(0.0)) * 2.0;
        Self::solid(Vec2::splat(d), color).with_shape(SpriteShape::RegularPolygon {
            sides: 6,
            rotation_rad: if flat_top { FRAC_PI_6 } else { 0.0 },
            corner_radius: 0.0,
        })
    }

    /// Creates a solid-color 2D regular convex N-gon primitive with circumradius `radius`.
    #[must_use]
    pub fn regular_polygon(sides: u8, radius: f32, color: impl Into<Color>) -> Self {
        let d = (radius.max(0.0)) * 2.0;
        Self::solid(Vec2::splat(d), color).with_shape(SpriteShape::RegularPolygon {
            sides: sides.max(3),
            rotation_rad: 0.0,
            corner_radius: 0.0,
        })
    }

    /// Creates a solid-color 2D regular N-pointed star primitive.
    #[must_use]
    pub fn star(
        points: u8,
        outer_radius: f32,
        inner_ratio: f32,
        color: impl Into<Color>,
    ) -> Self {
        let d = (outer_radius.max(0.0)) * 2.0;
        Self::solid(Vec2::splat(d), color).with_shape(SpriteShape::Star {
            points: points.max(3),
            inner_ratio: inner_ratio.clamp(0.05, 0.99),
            rotation_rad: 0.0,
        })
    }

    /// Creates a sprite backed by a managed [`TextureAsset`] handle.
    #[must_use]
    pub fn from_texture(texture: Handle<TextureAsset>) -> Self {
        Self {
            texture: Some(texture),
            ..Self::default()
        }
    }

    /// Creates a sprite sampling `region` from `atlas` on `texture`.
    #[must_use]
    pub fn from_atlas(
        texture: Handle<TextureAsset>,
        atlas: Handle<TextureAtlas>,
        region: AtlasRegionId,
    ) -> Self {
        Self {
            texture: Some(texture),
            atlas: Some(atlas),
            region: Some(region),
            ..Self::default()
        }
    }

    /// Creates a sprite referencing a direct [`BindlessTextureIndex`] with explicit world `size`.
    #[must_use]
    pub fn from_bindless(index: BindlessTextureIndex, size: Vec2) -> Self {
        Self {
            bindless_texture: Some(index),
            custom_size: Some(size),
            ..Self::default()
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_size(mut self, size: Vec2) -> Self {
        self.custom_size = Some(size);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_anchor(mut self, anchor: Vec2) -> Self {
        self.anchor = anchor;
        self
    }

    #[inline]
    #[must_use]
    pub fn with_color(mut self, color: impl Into<Color>) -> Self {
        self.color = color.into();
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_shape(mut self, shape: SpriteShape) -> Self {
        self.shape = shape;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_hard_edges(mut self, hard_edges: bool) -> Self {
        self.hard_edges = hard_edges;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_flip_x(mut self, flip_x: bool) -> Self {
        self.flip_x = flip_x;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_flip_y(mut self, flip_y: bool) -> Self {
        self.flip_y = flip_y;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_filter(mut self, filter: SpriteFilter) -> Self {
        self.filter = filter;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_blend(mut self, blend: BlendMode2d) -> Self {
        self.blend = blend;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_uv_rect(mut self, uv_min: [f32; 2], uv_max: [f32; 2]) -> Self {
        self.uv_rect = Some((uv_min, uv_max));
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    #[inline]
    #[must_use]
    pub fn with_normal_map(mut self, normal_map: Handle<TextureAsset>) -> Self {
        self.normal_map = Some(normal_map);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_bindless_normal_map(mut self, index: BindlessTextureIndex) -> Self {
        self.bindless_normal_map = Some(index);
        self
    }
}
