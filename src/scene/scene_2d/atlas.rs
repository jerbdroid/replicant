//! Texture atlas layout, grid/named-region helpers, and `.atlas.ron` asset loader.

use std::collections::HashMap;

use glam::Vec2;
use replicant_assets::{Asset, AssetError, AssetLoader, GpuUploadContext, LoadContext, LoadedDependencies};
use serde::{Deserialize, Serialize};

/// Dense index into a [`TextureAtlas`]'s region table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct AtlasRegionId(pub u32);

/// Single rectangular sub-region inside a texture atlas (in texels, top-left origin).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtlasRegion {
    pub name: String,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl AtlasRegion {
    #[must_use]
    pub fn new(name: impl Into<String>, x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            name: name.into(),
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    #[must_use]
    pub fn pixel_size(&self) -> Vec2 {
        Vec2::new(self.width as f32, self.height as f32)
    }
}

/// Texture atlas mapping [`AtlasRegionId`] and optional region names to sub-rectangles
/// of a spritesheet or packed atlas texture.
///
/// Implements [`Asset`] so atlases can be loaded from `.atlas.ron` files via
/// [`TextureAtlasLoader`] with hot-reload support, or built procedurally in code via
/// [`TextureAtlas::from_grid`] / [`TextureAtlas::add_region`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureAtlas {
    texture_size: (u32, u32),
    regions: Vec<AtlasRegion>,
    name_to_id: HashMap<String, AtlasRegionId>,
    /// Insets UVs by `0.5` texels on each edge to prevent bilinear bleed between neighbors.
    pub half_texel_inset: bool,
}

impl TextureAtlas {
    /// Creates an empty atlas for a texture of dimensions `(width, height)`.
    #[must_use]
    pub fn new(texture_size: (u32, u32)) -> Self {
        Self {
            texture_size: (texture_size.0.max(1), texture_size.1.max(1)),
            regions: Vec::new(),
            name_to_id: HashMap::new(),
            half_texel_inset: false,
        }
    }

    /// Creates a uniform grid spritesheet atlas (row-major order: `id = row * cols + col`).
    ///
    /// - `tile_size`: `(tile_w, tile_h)` in texels.
    /// - `cols`, `rows`: number of columns and rows.
    /// - `padding`: `(pad_x, pad_y)` spacing between cells in texels.
    /// - `offset`: `(off_x, off_y)` top-left margin in texels.
    #[must_use]
    pub fn from_grid(
        texture_size: (u32, u32),
        tile_size: (u32, u32),
        cols: u32,
        rows: u32,
        padding: (u32, u32),
        offset: (u32, u32),
    ) -> Self {
        let mut atlas = Self::new(texture_size);
        let total = (cols as usize).saturating_mul(rows as usize);
        atlas.regions.reserve(total);
        atlas.name_to_id.reserve(total);
        for row in 0..rows {
            for col in 0..cols {
                let x = offset.0 + col * (tile_size.0 + padding.0);
                let y = offset.1 + row * (tile_size.1 + padding.1);
                let name = format!("cell_{col}_{row}");
                atlas.add_region(AtlasRegion::new(name, x, y, tile_size.0, tile_size.1));
            }
        }
        atlas
    }

    #[inline]
    #[must_use]
    pub const fn with_half_texel_inset(mut self, enabled: bool) -> Self {
        self.half_texel_inset = enabled;
        self
    }

    /// Appends `region` and returns its [`AtlasRegionId`].
    pub fn add_region(&mut self, region: AtlasRegion) -> AtlasRegionId {
        let id = AtlasRegionId(self.regions.len() as u32);
        if !region.name.is_empty() {
            self.name_to_id.insert(region.name.clone(), id);
        }
        self.regions.push(region);
        id
    }

    #[inline]
    #[must_use]
    pub const fn texture_size(&self) -> (u32, u32) {
        self.texture_size
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.regions.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn regions(&self) -> &[AtlasRegion] {
        &self.regions
    }

    #[inline]
    #[must_use]
    pub fn region(&self, id: AtlasRegionId) -> Option<&AtlasRegion> {
        self.regions.get(id.0 as usize)
    }

    #[inline]
    #[must_use]
    pub fn id_by_name(&self, name: &str) -> Option<AtlasRegionId> {
        self.name_to_id.get(name).copied()
    }

    #[inline]
    #[must_use]
    pub fn region_by_name(&self, name: &str) -> Option<&AtlasRegion> {
        self.id_by_name(name).and_then(|id| self.region(id))
    }

    /// Computes normalized `(uv_min, uv_max)` for `id`, applying `half_texel_inset` if enabled.
    #[must_use]
    pub fn uv_rect(&self, id: AtlasRegionId) -> Option<([f32; 2], [f32; 2])> {
        let r = self.region(id)?;
        let tw = self.texture_size.0.max(1) as f32;
        let th = self.texture_size.1.max(1) as f32;
        let inset = if self.half_texel_inset && r.width > 1 && r.height > 1 {
            0.5
        } else {
            0.0
        };
        let u0 = ((r.x as f32 + inset) / tw).clamp(0.0, 1.0);
        let v0 = ((r.y as f32 + inset) / th).clamp(0.0, 1.0);
        let u1 = (((r.x + r.width) as f32 - inset) / tw).clamp(0.0, 1.0);
        let v1 = (((r.y + r.height) as f32 - inset) / th).clamp(0.0, 1.0);
        Some(([u0, v0], [u1, v1]))
    }

    /// Returns the pixel dimensions `(width, height)` of `id`.
    #[inline]
    #[must_use]
    pub fn pixel_size(&self, id: AtlasRegionId) -> Option<Vec2> {
        self.region(id).map(AtlasRegion::pixel_size)
    }
}

impl Asset for TextureAtlas {
    type Decoded = Self;

    fn upload_gpu(
        decoded: Self::Decoded,
        _existing: Option<&mut Self>,
        _ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError> {
        Ok(decoded)
    }
}

/// RON file schema for `.atlas.ron` texture atlas descriptors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextureAtlasFile {
    pub texture_size: (u32, u32),
    #[serde(default)]
    pub half_texel_inset: bool,
    #[serde(default)]
    pub grid: Option<AtlasGridDesc>,
    #[serde(default)]
    pub regions: Vec<AtlasRegion>,
}

/// Optional uniform grid specification inside a `.atlas.ron` file.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AtlasGridDesc {
    pub tile_size: (u32, u32),
    pub cols: u32,
    pub rows: u32,
    #[serde(default)]
    pub padding: (u32, u32),
    #[serde(default)]
    pub offset: (u32, u32),
}

/// [`AssetLoader`] for `.atlas.ron` files producing [`TextureAtlas`] assets.
#[derive(Debug, Clone, Default)]
pub struct TextureAtlasLoader;

impl AssetLoader for TextureAtlasLoader {
    type Asset = TextureAtlas;

    fn extensions(&self) -> &[&str] {
        &["atlas.ron", "ron"]
    }

    fn decode(
        &self,
        bytes: &[u8],
        _deps: &LoadedDependencies,
        _ctx: &LoadContext,
    ) -> Result<TextureAtlas, AssetError> {
        let text = std::str::from_utf8(bytes).map_err(|e| AssetError::Decode(e.to_string()))?;
        let file: TextureAtlasFile =
            ron::from_str(text).map_err(|e| AssetError::Decode(e.to_string()))?;

        let mut atlas = if let Some(grid) = file.grid {
            TextureAtlas::from_grid(
                file.texture_size,
                grid.tile_size,
                grid.cols,
                grid.rows,
                grid.padding,
                grid.offset,
            )
        } else {
            TextureAtlas::new(file.texture_size)
        };
        atlas.half_texel_inset = file.half_texel_inset;
        for region in file.regions {
            atlas.add_region(region);
        }
        Ok(atlas)
    }
}
