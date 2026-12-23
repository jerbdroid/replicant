//! 2D Sprite ECS component, sorting layers, and deterministic 64-bit sort keys.

use glam::Vec2;
use replicant_assets::{Handle, TextureAsset};
use replicant_gfx::{BindlessTextureIndex, BlendMode2d, Color, SpriteFilter};
use serde::{Deserialize, Serialize};

use super::atlas::{AtlasRegionId, TextureAtlas};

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

/// 2D Sprite ECS component paired with [`super::super::Transform`] / [`super::super::GlobalTransform`].
///
/// Supports:
/// - Solid colored quads (`Sprite::solid(...)`)
/// - Asset-backed textures (`Handle<TextureAsset>`) with hot-reload
/// - Atlas sub-regions (`Handle<TextureAtlas>` + [`AtlasRegionId`])
/// - Direct bindless textures (`BindlessTextureIndex`, useful for procedural/runtime textures)
#[derive(Debug, Clone)]
pub struct Sprite {
    /// Managed texture asset handle (preferred for file-backed spritesheets & textures).
    pub texture: Option<Handle<TextureAsset>>,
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
    pub flip_x: bool,
    pub flip_y: bool,
    pub filter: SpriteFilter,
    pub blend: BlendMode2d,
    pub visible: bool,
}

impl Default for Sprite {
    fn default() -> Self {
        Self {
            texture: None,
            bindless_texture: None,
            normal_map: None,
            bindless_normal_map: None,
            atlas: None,
            region: None,
            uv_rect: None,
            custom_size: None,
            anchor: Vec2::splat(0.5),
            color: Color::WHITE,
            flip_x: false,
            flip_y: false,
            filter: SpriteFilter::Nearest,
            blend: BlendMode2d::Alpha,
            visible: true,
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
