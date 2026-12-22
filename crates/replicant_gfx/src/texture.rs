//! Texture & sampler registries and procedural RGBA8 texture generators.

use std::collections::HashMap;

use replicant_rhi::{
    AddressMode, BindlessSamplerIndex, BindlessTextureIndex, BorderColor, CompareOp, FilterMode,
    Handle, HandlePool, MipmapMode, RhiError, RhiResult, SamplerDesc, SamplerId, TextureDesc,
    TextureDimension, TextureFormat, TextureId, TextureUsage,
};

use crate::{GraphicsEngine, TextureSubresourceData};

pub enum TextureAssetTag {}

/// Generational handle to a texture managed by [`TextureRegistry`].
pub type TextureHandle = Handle<TextureAssetTag>;

struct TextureSlot {
    texture_id: TextureId,
    bindless_index: BindlessTextureIndex,
    width: u32,
    height: u32,
    format: TextureFormat,
    mip_levels: u32,
    owns_gpu_texture: bool,
}

/// Concrete, `Send + Sync` registry managing uploaded GPU textures, their global bindless
/// sampled-texture indices, and deferred GPU retirement.
///
/// Mirrors [`crate::mesh::MeshRegistry`] and [`crate::material::MaterialRegistry`] for
/// Replicant's split-thread model:
/// - **Main thread**: upload textures, ensure default 1×1 fallbacks, and retire textures.
/// - **Worker threads**: lock-free read-only queries (`bindless_index`, `dimensions`, `format`).
#[derive(Default)]
pub struct TextureRegistry {
    textures: HandlePool<TextureAssetTag, TextureSlot>,
    count: usize,
    default_white_srgb: Option<TextureHandle>,
    default_white_linear: Option<TextureHandle>,
    default_flat_normal: Option<TextureHandle>,
}

impl TextureRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Uploads RGBA8 texel bytes into a persistent sampled GPU texture on `engine`, optionally
    /// generating a full mipmap chain, and registers its bindless index.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_rgba8(
        &mut self,
        engine: &mut GraphicsEngine,
        label: Option<String>,
        width: u32,
        height: u32,
        format: TextureFormat,
        pixels: &[u8],
        generate_mipmaps: bool,
    ) -> RhiResult<TextureHandle> {
        let mip_levels = if generate_mipmaps {
            mip_level_count(width, height)
        } else {
            1
        };
        let texture_id = engine.create_texture_with_data(
            TextureDesc {
                label,
                width,
                height,
                depth_or_array_layers: 1,
                mip_levels,
                format,
                usage: TextureUsage::SAMPLED,
                dimension: TextureDimension::D2,
            },
            pixels,
            generate_mipmaps,
        )?;

        let bindless_index = match engine.texture_bindless_index(texture_id) {
            Ok(Some(idx)) => idx,
            Ok(None) => {
                let _ = engine.retire_texture(texture_id);
                return Err(RhiError::ApiError {
                    backend: engine.active_backend(),
                    message: "uploaded SAMPLED texture did not receive a bindless texture index"
                        .to_string(),
                });
            }
            Err(err) => {
                let _ = engine.retire_texture(texture_id);
                return Err(err);
            }
        };

        self.count += 1;
        Ok(self.textures.insert(TextureSlot {
            texture_id,
            bindless_index,
            width,
            height,
            format,
            mip_levels,
            owns_gpu_texture: true,
        }))
    }

    /// Uploads a multi-mip (uncompressed or BCn/ASTC block-compressed) sampled texture on `engine`
    /// and registers its global bindless index.
    pub fn upload_with_mips(
        &mut self,
        engine: &mut GraphicsEngine,
        mut desc: TextureDesc,
        subresources: &[TextureSubresourceData<'_>],
    ) -> RhiResult<TextureHandle> {
        desc.usage = desc.usage | TextureUsage::SAMPLED;
        let width = desc.width;
        let height = desc.height;
        let format = desc.format;
        let mip_levels = desc.mip_levels.max(1);

        let texture_id = engine.create_texture_with_mips(desc, subresources)?;
        let bindless_index = match engine.texture_bindless_index(texture_id) {
            Ok(Some(idx)) => idx,
            Ok(None) => {
                let _ = engine.retire_texture(texture_id);
                return Err(RhiError::ApiError {
                    backend: engine.active_backend(),
                    message: "uploaded SAMPLED texture did not receive a bindless texture index"
                        .to_string(),
                });
            }
            Err(err) => {
                let _ = engine.retire_texture(texture_id);
                return Err(err);
            }
        };

        self.count += 1;
        Ok(self.textures.insert(TextureSlot {
            texture_id,
            bindless_index,
            width,
            height,
            format,
            mip_levels,
            owns_gpu_texture: true,
        }))
    }

    /// Replaces the GPU texture backing `handle` in place (e.g. on texture hot-reload),
    /// preserving both `handle` and its global [`BindlessTextureIndex`] so existing materials
    /// and draw lists require zero updates.
    ///
    /// Synchronizes with `engine.wait_idle()` before overwriting the descriptor slot to satisfy
    /// Vulkan `UPDATE_AFTER_BIND` synchronization rules, then retires the old GPU texture.
    pub fn replace_texture(
        &mut self,
        handle: TextureHandle,
        engine: &mut GraphicsEngine,
        mut desc: TextureDesc,
        subresources: &[TextureSubresourceData<'_>],
    ) -> RhiResult<BindlessTextureIndex> {
        desc.usage = desc.usage | TextureUsage::SAMPLED;
        let width = desc.width;
        let height = desc.height;
        let format = desc.format;
        let mip_levels = desc.mip_levels.max(1);

        let new_texture_id = engine.create_texture_with_mips(desc, subresources)?;
        self.swap_slot_texture(handle, engine, new_texture_id, width, height, format, mip_levels)
    }

    /// Replaces the GPU texture backing `handle` in place with an RGBA8 image (optionally
    /// generating a GPU mipmap chain), preserving `handle` and its [`BindlessTextureIndex`].
    #[allow(clippy::too_many_arguments)]
    pub fn replace_rgba8(
        &mut self,
        handle: TextureHandle,
        engine: &mut GraphicsEngine,
        label: Option<String>,
        width: u32,
        height: u32,
        format: TextureFormat,
        pixels: &[u8],
        generate_mipmaps: bool,
    ) -> RhiResult<BindlessTextureIndex> {
        let mip_levels = if generate_mipmaps {
            mip_level_count(width, height)
        } else {
            1
        };
        let new_texture_id = engine.create_texture_with_data(
            TextureDesc {
                label,
                width,
                height,
                depth_or_array_layers: 1,
                mip_levels,
                format,
                usage: TextureUsage::SAMPLED,
                dimension: TextureDimension::D2,
            },
            pixels,
            generate_mipmaps,
        )?;
        self.swap_slot_texture(handle, engine, new_texture_id, width, height, format, mip_levels)
    }

    #[allow(clippy::too_many_arguments)]
    fn swap_slot_texture(
        &mut self,
        handle: TextureHandle,
        engine: &mut GraphicsEngine,
        new_texture_id: TextureId,
        width: u32,
        height: u32,
        format: TextureFormat,
        mip_levels: u32,
    ) -> RhiResult<BindlessTextureIndex> {
        let (old_texture_id, old_owned) = match self.textures.get(handle) {
            Some(slot) => (slot.texture_id, slot.owns_gpu_texture),
            None => {
                let _ = engine.retire_texture(new_texture_id);
                return Err(RhiError::InvalidHandle {
                    resource_kind: "texture_handle",
                });
            }
        };

        // Wait for any in-flight frames sampling `old_texture_id` before overwriting its descriptor slot.
        if let Err(err) = engine.wait_idle() {
            let _ = engine.retire_texture(new_texture_id);
            return Err(err);
        }

        let preserved_index = match engine.rebind_texture_bindless_slot(old_texture_id, new_texture_id)
        {
            Ok(idx) => idx,
            Err(err) => {
                let _ = engine.retire_texture(new_texture_id);
                return Err(err);
            }
        };

        if old_owned {
            engine.retire_texture(old_texture_id)?;
        }

        if let Some(slot) = self.textures.get_mut(handle) {
            slot.texture_id = new_texture_id;
            slot.bindless_index = preserved_index;
            slot.width = width;
            slot.height = height;
            slot.format = format;
            slot.mip_levels = mip_levels;
            slot.owns_gpu_texture = true;
        }

        Ok(preserved_index)
    }

    /// Uploads a [`ProceduralTextureData`] into `engine` and registers it in this registry.
    pub fn upload_procedural(
        &mut self,
        engine: &mut GraphicsEngine,
        data: &ProceduralTextureData,
        label: Option<String>,
        generate_mipmaps: bool,
    ) -> RhiResult<TextureHandle> {
        self.upload_rgba8(
            engine,
            label,
            data.width,
            data.height,
            data.format,
            &data.pixels,
            generate_mipmaps,
        )
    }

    /// Registers an externally owned GPU texture handle (useful for CPU-only tests or
    /// render-graph-managed textures). Not retired by [`Self::remove`] or [`Self::retire_all`].
    pub fn register_external(
        &mut self,
        texture_id: TextureId,
        bindless_index: BindlessTextureIndex,
        width: u32,
        height: u32,
        format: TextureFormat,
        mip_levels: u32,
    ) -> TextureHandle {
        self.count += 1;
        self.textures.insert(TextureSlot {
            texture_id,
            bindless_index,
            width,
            height,
            format,
            mip_levels: mip_levels.max(1),
            owns_gpu_texture: false,
        })
    }

    /// Returns (creating on first call) a 1×1 opaque white sRGB fallback texture.
    pub fn ensure_default_white_srgb(
        &mut self,
        engine: &mut GraphicsEngine,
    ) -> RhiResult<TextureHandle> {
        if let Some(handle) = self.default_white_srgb
            && self.textures.get(handle).is_some()
        {
            return Ok(handle);
        }
        let handle = self.upload_rgba8(
            engine,
            Some("default_white_srgb".to_string()),
            1,
            1,
            TextureFormat::Rgba8UnormSrgb,
            &[255, 255, 255, 255],
            false,
        )?;
        self.default_white_srgb = Some(handle);
        Ok(handle)
    }

    /// Returns (creating on first call) a 1×1 opaque white linear fallback texture.
    pub fn ensure_default_white_linear(
        &mut self,
        engine: &mut GraphicsEngine,
    ) -> RhiResult<TextureHandle> {
        if let Some(handle) = self.default_white_linear
            && self.textures.get(handle).is_some()
        {
            return Ok(handle);
        }
        let handle = self.upload_rgba8(
            engine,
            Some("default_white_linear".to_string()),
            1,
            1,
            TextureFormat::Rgba8Unorm,
            &[255, 255, 255, 255],
            false,
        )?;
        self.default_white_linear = Some(handle);
        Ok(handle)
    }

    /// Returns (creating on first call) a 1×1 flat tangent-space normal (`(0.5, 0.5, 1.0)`) texture.
    pub fn ensure_default_flat_normal(
        &mut self,
        engine: &mut GraphicsEngine,
    ) -> RhiResult<TextureHandle> {
        if let Some(handle) = self.default_flat_normal
            && self.textures.get(handle).is_some()
        {
            return Ok(handle);
        }
        let handle = self.upload_rgba8(
            engine,
            Some("default_flat_normal".to_string()),
            1,
            1,
            TextureFormat::Rgba8Unorm,
            &[128, 128, 255, 255],
            false,
        )?;
        self.default_flat_normal = Some(handle);
        Ok(handle)
    }

    #[must_use]
    pub fn bindless_index(&self, handle: TextureHandle) -> Option<BindlessTextureIndex> {
        self.textures.get(handle).map(|slot| slot.bindless_index)
    }

    #[must_use]
    pub fn texture_id(&self, handle: TextureHandle) -> Option<TextureId> {
        self.textures.get(handle).map(|slot| slot.texture_id)
    }

    #[must_use]
    pub fn dimensions(&self, handle: TextureHandle) -> Option<(u32, u32)> {
        self.textures
            .get(handle)
            .map(|slot| (slot.width, slot.height))
    }

    #[must_use]
    pub fn format(&self, handle: TextureHandle) -> Option<TextureFormat> {
        self.textures.get(handle).map(|slot| slot.format)
    }

    #[must_use]
    pub fn mip_levels(&self, handle: TextureHandle) -> Option<u32> {
        self.textures.get(handle).map(|slot| slot.mip_levels)
    }

    /// Removes `handle` and retires its owned GPU texture once in-flight frames complete.
    pub fn remove(&mut self, handle: TextureHandle, engine: &mut GraphicsEngine) -> RhiResult<bool> {
        let Some(slot) = self.textures.remove(handle) else {
            return Ok(false);
        };
        self.count = self.count.saturating_sub(1);
        if self.default_white_srgb == Some(handle) {
            self.default_white_srgb = None;
        }
        if self.default_white_linear == Some(handle) {
            self.default_white_linear = None;
        }
        if self.default_flat_normal == Some(handle) {
            self.default_flat_normal = None;
        }
        if slot.owns_gpu_texture {
            engine.retire_texture(slot.texture_id)?;
        }
        Ok(true)
    }

    /// Retires all owned GPU textures and clears the registry.
    pub fn retire_all(&mut self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        let drained: Vec<TextureSlot> = self.textures.drain_values().collect();
        self.count = 0;
        self.default_white_srgb = None;
        self.default_white_linear = None;
        self.default_flat_normal = None;
        for slot in drained {
            if slot.owns_gpu_texture {
                engine.retire_texture(slot.texture_id)?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SamplerKey {
    mag_filter: FilterMode,
    min_filter: FilterMode,
    mipmap_mode: MipmapMode,
    address_u: AddressMode,
    address_v: AddressMode,
    address_w: AddressMode,
    mip_lod_bias_bits: u32,
    min_lod_bits: u32,
    max_lod_bits: u32,
    max_anisotropy_bits: Option<u32>,
    compare: Option<CompareOp>,
    border_color: BorderColor,
}

impl SamplerKey {
    fn from_desc(desc: &SamplerDesc) -> Self {
        Self {
            mag_filter: desc.mag_filter,
            min_filter: desc.min_filter,
            mipmap_mode: desc.mipmap_mode,
            address_u: desc.address_u,
            address_v: desc.address_v,
            address_w: desc.address_w,
            mip_lod_bias_bits: normalize_f32_bits(desc.mip_lod_bias),
            min_lod_bits: normalize_f32_bits(desc.min_lod),
            max_lod_bits: normalize_f32_bits(desc.max_lod),
            max_anisotropy_bits: desc.max_anisotropy.map(normalize_f32_bits),
            compare: desc.compare,
            border_color: desc.border_color,
        }
    }
}

#[inline]
fn normalize_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

/// Cached GPU sampler paired with its global bindless sampler index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CachedSampler {
    pub id: SamplerId,
    pub bindless_index: BindlessSamplerIndex,
}

/// Deduplicating cache of persistent GPU samplers and their bindless indices.
///
/// Samplers with identical state (ignoring `SamplerDesc::label`) share a single GPU
/// sampler object and bindless slot.
#[derive(Default)]
pub struct SamplerCache {
    samplers: HashMap<SamplerKey, CachedSampler>,
}

impl SamplerCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.samplers.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samplers.is_empty()
    }

    /// Returns a cached sampler matching `desc`, or creates and registers a new one on `engine`.
    pub fn get_or_create(
        &mut self,
        engine: &mut GraphicsEngine,
        desc: &SamplerDesc,
    ) -> RhiResult<CachedSampler> {
        let key = SamplerKey::from_desc(desc);
        if let Some(&cached) = self.samplers.get(&key) {
            return Ok(cached);
        }

        let id = engine.create_sampler(desc)?;
        let bindless_index = match engine.sampler_bindless_index(id) {
            Ok(idx) => idx,
            Err(err) => {
                let _ = engine.retire_sampler(id);
                return Err(err);
            }
        };
        let cached = CachedSampler { id, bindless_index };
        self.samplers.insert(key, cached);
        Ok(cached)
    }

    /// Convenience helper returning the default trilinear repeat sampler.
    pub fn get_default_linear_repeat(
        &mut self,
        engine: &mut GraphicsEngine,
    ) -> RhiResult<CachedSampler> {
        self.get_or_create(engine, &SamplerDesc::linear_repeat())
    }

    /// Retires all cached GPU samplers and clears the cache.
    pub fn retire_all(&mut self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        for (_, cached) in self.samplers.drain() {
            engine.retire_sampler(cached.id)?;
        }
        Ok(())
    }
}

/// Computes the full mipmap chain length for a 2D texture of size `width x height`
/// (`floor(log2(max(width, height))) + 1`).
#[inline]
#[must_use]
pub const fn mip_level_count(width: u32, height: u32) -> u32 {
    let max_dim = if width > height { width } else { height };
    if max_dim <= 1 {
        1
    } else {
        32 - max_dim.leading_zeros()
    }
}

/// CPU-side RGBA8 procedural texture ready for GPU upload via [`ProceduralTextureData::upload`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProceduralTextureData {
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub pixels: Vec<u8>,
}

impl ProceduralTextureData {
    /// Uploads this procedural texture into `engine`, optionally generating a full mipmap chain.
    pub fn upload(
        &self,
        engine: &mut GraphicsEngine,
        label: Option<String>,
        generate_mipmaps: bool,
    ) -> RhiResult<TextureId> {
        let mip_levels = if generate_mipmaps {
            mip_level_count(self.width, self.height)
        } else {
            1
        };
        engine.create_texture_with_data(
            TextureDesc {
                label,
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
                mip_levels,
                format: self.format,
                usage: TextureUsage::SAMPLED,
                dimension: TextureDimension::D2,
            },
            &self.pixels,
            generate_mipmaps,
        )
    }

    /// Generates a 1×1 solid RGBA8 texture (useful as a default white/fallback texture).
    #[must_use]
    pub fn solid_color(rgba: [u8; 4]) -> Self {
        Self {
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8UnormSrgb,
            pixels: rgba.to_vec(),
        }
    }

    /// Generates an RGBA8 sRGB checkerboard texture with square tiles of `cell_size` texels.
    #[must_use]
    pub fn checkerboard(
        width: u32,
        height: u32,
        cell_size: u32,
        color_a: [u8; 4],
        color_b: [u8; 4],
    ) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let cell = cell_size.max(1);
        let mut pixels = vec![0u8; (width * height * 4) as usize];

        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 4) as usize;
                let use_a = ((x / cell) + (y / cell)).is_multiple_of(2);
                pixels[idx..idx + 4].copy_from_slice(if use_a { &color_a } else { &color_b });
            }
        }

        Self {
            width,
            height,
            format: TextureFormat::Rgba8UnormSrgb,
            pixels,
        }
    }

    /// Generates a colorful RGBA8 sRGB UV debug grid with crisp tile borders, subtle checker
    /// modulation, and red/green UV gradients so texture orientation and mipmaps are easy to see.
    #[must_use]
    pub fn uv_grid(width: u32, height: u32, grid_cells: u32) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let cells = grid_cells.max(1);
        let cell_w = (width / cells).max(1);
        let cell_h = (height / cells).max(1);
        let mut pixels = vec![0u8; (width * height * 4) as usize];

        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 4) as usize;
                let u = (x as f32 + 0.5) / (width as f32);
                let v = (y as f32 + 0.5) / (height as f32);

                let local_x = x % cell_w;
                let local_y = y % cell_h;
                let is_outer_border = x < 2 || y < 2 || x + 2 >= width || y + 2 >= height;
                let is_grid_line = local_x == 0 || local_y == 0;
                let checker = ((x / cell_w) + (y / cell_h)).is_multiple_of(2);

                let rgba = if is_outer_border {
                    [255, 240, 120, 255]
                } else if is_grid_line {
                    [235, 240, 248, 255]
                } else {
                    let shade = if checker { 1.0_f32 } else { 0.68_f32 };
                    let r = ((48.0 + 190.0 * u) * shade).clamp(0.0, 255.0) as u8;
                    let g = ((48.0 + 190.0 * v) * shade).clamp(0.0, 255.0) as u8;
                    let b = ((210.0 - 110.0 * (0.5 * (u + v))) * shade).clamp(0.0, 255.0) as u8;
                    [r, g, b, 255]
                };

                pixels[idx..idx + 4].copy_from_slice(&rgba);
            }
        }

        Self {
            width,
            height,
            format: TextureFormat::Rgba8UnormSrgb,
            pixels,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_level_count_matches_dimensions() {
        assert_eq!(mip_level_count(1, 1), 1);
        assert_eq!(mip_level_count(2, 2), 2);
        assert_eq!(mip_level_count(16, 16), 5);
        assert_eq!(mip_level_count(256, 128), 9);
    }

    #[test]
    fn procedural_generators_produce_expected_byte_sizes() {
        let solid = ProceduralTextureData::solid_color([255, 128, 64, 255]);
        assert_eq!(solid.pixels, vec![255, 128, 64, 255]);

        let checker = ProceduralTextureData::checkerboard(
            32,
            16,
            8,
            [255, 255, 255, 255],
            [20, 20, 20, 255],
        );
        assert_eq!(checker.pixels.len(), 32 * 16 * 4);
        assert_eq!(&checker.pixels[0..4], &[255, 255, 255, 255]);
        assert_eq!(&checker.pixels[8 * 4..9 * 4], &[20, 20, 20, 255]);

        let grid = ProceduralTextureData::uv_grid(64, 64, 8);
        assert_eq!(grid.pixels.len(), 64 * 64 * 4);
        // Outer border pixel at (0, 0) uses highlight color.
        assert_eq!(&grid.pixels[0..4], &[255, 240, 120, 255]);
    }

    #[test]
    fn texture_registry_and_sampler_cache_are_send_sync_and_deduplicate_keys() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TextureRegistry>();
        assert_send_sync::<SamplerCache>();

        let mut reg = TextureRegistry::new();
        assert!(reg.is_empty());
        let h = reg.register_external(
            TextureId::new(10, 1),
            BindlessTextureIndex::new(3),
            64,
            32,
            TextureFormat::Rgba8UnormSrgb,
            7,
        );
        assert_eq!(reg.len(), 1);
        assert_eq!(reg.bindless_index(h), Some(BindlessTextureIndex::new(3)));
        assert_eq!(reg.texture_id(h), Some(TextureId::new(10, 1)));
        assert_eq!(reg.dimensions(h), Some((64, 32)));
        assert_eq!(reg.format(h), Some(TextureFormat::Rgba8UnormSrgb));
        assert_eq!(reg.mip_levels(h), Some(7));

        // Labels and signed zero (-0.0 vs +0.0) should produce identical SamplerKeys.
        let mut a = SamplerDesc::linear_repeat().with_label("a");
        let mut b = SamplerDesc::linear_repeat().with_label("b");
        a.mip_lod_bias = 0.0;
        b.mip_lod_bias = -0.0;
        assert_eq!(SamplerKey::from_desc(&a), SamplerKey::from_desc(&b));
        assert_ne!(
            SamplerKey::from_desc(&a),
            SamplerKey::from_desc(&SamplerDesc::nearest_clamp())
        );
    }

    #[test]
    fn headless_texture_registry_and_sampler_cache_upload_and_retire() {
        let config = crate::GraphicsConfig {
            application_name: "replicant_texture_registry_test".to_string(),
            enable_validation: false,
            ..crate::GraphicsConfig::default()
        };
        let Ok(mut engine) = GraphicsEngine::new(config) else {
            return;
        };

        let mut textures = TextureRegistry::new();
        let mut samplers = SamplerCache::new();

        let w1 = textures.ensure_default_white_srgb(&mut engine).unwrap();
        let w2 = textures.ensure_default_white_srgb(&mut engine).unwrap();
        assert_eq!(w1, w2);
        let wl = textures.ensure_default_white_linear(&mut engine).unwrap();
        let wn = textures.ensure_default_flat_normal(&mut engine).unwrap();
        assert_ne!(w1, wl);
        assert_ne!(wl, wn);
        assert_eq!(textures.len(), 3);
        assert!(textures.bindless_index(w1).unwrap().is_valid());

        let grid = ProceduralTextureData::uv_grid(16, 16, 4);
        let grid_h = textures
            .upload_procedural(&mut engine, &grid, Some("uv_grid".to_string()), true)
            .unwrap();
        assert_eq!(textures.dimensions(grid_h), Some((16, 16)));
        assert_eq!(textures.mip_levels(grid_h), Some(5));

        let s1 = samplers
            .get_or_create(&mut engine, &SamplerDesc::linear_repeat().with_label("first"))
            .unwrap();
        let s2 = samplers
            .get_or_create(&mut engine, &SamplerDesc::linear_repeat().with_label("second"))
            .unwrap();
        assert_eq!(s1, s2);
        assert_eq!(samplers.len(), 1);

        let s3 = samplers
            .get_or_create(&mut engine, &SamplerDesc::nearest_clamp())
            .unwrap();
        assert_ne!(s1.id, s3.id);
        assert_eq!(samplers.len(), 2);

        textures.retire_all(&mut engine).unwrap();
        samplers.retire_all(&mut engine).unwrap();
        assert!(textures.is_empty());
        assert!(samplers.is_empty());
        engine.wait_idle().unwrap();
    }
}
