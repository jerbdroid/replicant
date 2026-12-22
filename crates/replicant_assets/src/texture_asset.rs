use std::io::Read;

use replicant_gfx::{
    BindlessTextureIndex, TextureDesc, TextureDimension, TextureFormat, TextureHandle,
    TextureSubresourceData, TextureUsage, mip_level_count,
};

use crate::asset::{Asset, AssetLoader, GpuUploadContext, LoadContext, LoadedDependencies};
use crate::error::AssetError;

/// Single decoded `(mip_level, array_layer)` subresource ready for GPU upload.
#[derive(Debug, Clone)]
pub struct DecodedTextureSubresource {
    pub mip_level: u32,
    pub array_layer: u32,
    pub data: Vec<u8>,
}

/// CPU-decoded texture payload produced off-thread by [`TextureAssetLoader`].
#[derive(Debug, Clone)]
pub struct DecodedTextureAsset {
    pub label: Option<String>,
    pub width: u32,
    pub height: u32,
    pub depth_or_array_layers: u32,
    pub mip_levels: u32,
    pub format: TextureFormat,
    pub dimension: TextureDimension,
    pub generate_mipmaps: bool,
    pub subresources: Vec<DecodedTextureSubresource>,
}

/// Managed GPU texture asset backed by [`replicant_gfx::TextureRegistry`].
///
/// Supports zero-churn in-place hot-reloading: reloading a `TextureAsset` replaces the
/// underlying GPU image via `TextureRegistry::replace_texture` / `replace_rgba8` while
/// keeping both [`TextureHandle`] and [`BindlessTextureIndex`] unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureAsset {
    pub handle: TextureHandle,
    pub bindless_index: BindlessTextureIndex,
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    pub format: TextureFormat,
    pub dimension: TextureDimension,
}

impl Asset for TextureAsset {
    type Decoded = DecodedTextureAsset;

    fn upload_gpu(
        decoded: Self::Decoded,
        existing: Option<&mut Self>,
        ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError> {
        let engine = ctx.engine.as_deref_mut().ok_or_else(|| {
            AssetError::GpuUpload("GraphicsEngine is required to upload TextureAsset".to_string())
        })?;
        let textures = ctx.textures.as_deref_mut().ok_or_else(|| {
            AssetError::GpuUpload("TextureRegistry is required to upload TextureAsset".to_string())
        })?;

        let caps = engine.texture_compression_caps();
        if !decoded.format.is_supported_by(caps) {
            return Err(AssetError::UnsupportedCompression(format!(
                "GPU adapter does not support {:?} (bc={}, astc_ldr={})",
                decoded.format, caps.bc, caps.astc_ldr
            )));
        }

        let use_gpu_mipgen = decoded.generate_mipmaps
            && !decoded.format.is_compressed()
            && decoded.dimension == TextureDimension::D2
            && decoded.depth_or_array_layers == 1
            && decoded.subresources.len() == 1;

        let effective_mips = if use_gpu_mipgen {
            mip_level_count(decoded.width, decoded.height)
        } else {
            decoded.mip_levels.max(1)
        };

        if let Some(old) = existing {
            let preserved_index = if use_gpu_mipgen {
                textures.replace_rgba8(
                    old.handle,
                    engine,
                    decoded.label,
                    decoded.width,
                    decoded.height,
                    decoded.format,
                    &decoded.subresources[0].data,
                    true,
                )?
            } else {
                let subs: Vec<TextureSubresourceData<'_>> = decoded
                    .subresources
                    .iter()
                    .map(|s| TextureSubresourceData {
                        mip_level: s.mip_level,
                        array_layer: s.array_layer,
                        data: &s.data,
                    })
                    .collect();
                let desc = TextureDesc {
                    label: decoded.label,
                    width: decoded.width,
                    height: decoded.height,
                    depth_or_array_layers: decoded.depth_or_array_layers,
                    mip_levels: effective_mips,
                    format: decoded.format,
                    usage: TextureUsage::SAMPLED,
                    dimension: decoded.dimension,
                };
                textures.replace_texture(old.handle, engine, desc, &subs)?
            };

            return Ok(Self {
                handle: old.handle,
                bindless_index: preserved_index,
                width: decoded.width,
                height: decoded.height,
                mip_levels: effective_mips,
                format: decoded.format,
                dimension: decoded.dimension,
            });
        }

        let handle = if use_gpu_mipgen {
            textures.upload_rgba8(
                engine,
                decoded.label,
                decoded.width,
                decoded.height,
                decoded.format,
                &decoded.subresources[0].data,
                true,
            )?
        } else {
            let subs: Vec<TextureSubresourceData<'_>> = decoded
                .subresources
                .iter()
                .map(|s| TextureSubresourceData {
                    mip_level: s.mip_level,
                    array_layer: s.array_layer,
                    data: &s.data,
                })
                .collect();
            let desc = TextureDesc {
                label: decoded.label,
                width: decoded.width,
                height: decoded.height,
                depth_or_array_layers: decoded.depth_or_array_layers,
                mip_levels: effective_mips,
                format: decoded.format,
                usage: TextureUsage::SAMPLED,
                dimension: decoded.dimension,
            };
            textures.upload_with_mips(engine, desc, &subs)?
        };

        let bindless_index = textures.bindless_index(handle).ok_or_else(|| {
            AssetError::GpuUpload("uploaded TextureHandle missing bindless index".to_string())
        })?;

        Ok(Self {
            handle,
            bindless_index,
            width: decoded.width,
            height: decoded.height,
            mip_levels: effective_mips,
            format: decoded.format,
            dimension: decoded.dimension,
        })
    }

    fn retire_gpu(self, ctx: &mut GpuUploadContext<'_>) -> Result<(), AssetError> {
        if let (Some(engine), Some(textures)) = (ctx.engine.as_deref_mut(), ctx.textures.as_deref_mut())
        {
            let _ = textures.remove(self.handle, engine)?;
        }
        Ok(())
    }
}

/// Configuration for [`TextureAssetLoader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureLoaderConfig {
    /// Whether to generate GPU mipmaps when loading uncompressed single-mip PNG/JPEG images.
    pub generate_mipmaps_for_uncompressed: bool,
    /// Default sRGB vs linear format for uncompressed PNG/JPEG images.
    pub uncompressed_srgb: bool,
}

impl Default for TextureLoaderConfig {
    fn default() -> Self {
        Self {
            generate_mipmaps_for_uncompressed: true,
            uncompressed_srgb: true,
        }
    }
}

/// Unified texture loader supporting:
/// - **KTX2** (`.ktx2`): pure-Rust container parsing, pre-baked BCn / ASTC / RGBA8 / RGBA16F
///   with all mip levels & cubemap faces, and pure-Rust Zstd supercompression (`ruzstd`).
///   Basis Universal (UASTC / ETC1S) transcoding is gated behind the `basis-transcode` feature.
/// - **PNG / JPEG** (`.png`, `.jpg`, `.jpeg`): decoded to RGBA8 off-thread.
#[derive(Debug, Clone, Default)]
pub struct TextureAssetLoader {
    config: TextureLoaderConfig,
}

impl TextureAssetLoader {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn with_config(config: TextureLoaderConfig) -> Self {
        Self { config }
    }
}

impl AssetLoader for TextureAssetLoader {
    type Asset = TextureAsset;

    fn extensions(&self) -> &[&str] {
        &["ktx2", "png", "jpg", "jpeg"]
    }

    fn decode(
        &self,
        bytes: &[u8],
        _deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<DecodedTextureAsset, AssetError> {
        let label = Some(ctx.path().to_string());
        match ctx.path().extension() {
            Some("ktx2") => decode_ktx2(bytes, label),
            Some("png" | "jpg" | "jpeg") => decode_standard_image(bytes, label, &self.config),
            other => {
                // Magic-byte fallback if loaded without an explicit extension.
                if bytes.starts_with(b"\xABKTX 20\xBB\r\n\x1A\n") {
                    decode_ktx2(bytes, label)
                } else if other.is_some() {
                    Err(AssetError::Decode(format!(
                        "unsupported texture extension: {:?}",
                        other
                    )))
                } else {
                    decode_standard_image(bytes, label, &self.config)
                }
            }
        }
    }
}

/// Decodes a KTX2 container (pre-baked BCn / ASTC / uncompressed, optionally Zstd-supercompressed).
pub fn decode_ktx2(bytes: &[u8], label: Option<String>) -> Result<DecodedTextureAsset, AssetError> {
    let reader = ktx2::Reader::new(bytes)
        .map_err(|err| AssetError::Decode(format!("invalid KTX2 container: {err:?}")))?;
    let header = reader.header();

    if header.pixel_width == 0 || header.pixel_height == 0 {
        return Err(AssetError::Decode(
            "KTX2 texture dimensions must be non-zero".to_string(),
        ));
    }

    if header.pixel_depth > 1 {
        return Err(AssetError::Decode(format!(
            "3D KTX2 textures (depth={}) are not yet supported",
            header.pixel_depth
        )));
    }

    // Check for Basis Universal (format == None or BasisLZ supercompression).
    let is_basis_supercompressed =
        header.supercompression_scheme == Some(ktx2::SupercompressionScheme::BasisLZ);
    let Some(ktx_format) = header.format else {
        return handle_basis_universal_ktx2(&reader, label);
    };
    if is_basis_supercompressed {
        return handle_basis_universal_ktx2(&reader, label);
    }

    let format = map_ktx2_format(ktx_format).ok_or_else(|| {
        AssetError::UnsupportedCompression(format!("unsupported KTX2 VkFormat: {ktx_format:?}"))
    })?;

    let is_zstd = match header.supercompression_scheme {
        None => false,
        Some(ktx2::SupercompressionScheme::Zstandard) => true,
        Some(other) => {
            return Err(AssetError::UnsupportedCompression(format!(
                "unsupported KTX2 supercompression scheme: {other:?}"
            )));
        }
    };

    let face_count = header.face_count.max(1);
    let layer_count = header.layer_count.max(1);
    let total_layers = layer_count
        .checked_mul(face_count)
        .ok_or_else(|| AssetError::Decode("KTX2 array layer * face count overflow".to_string()))?;

    let dimension = if face_count == 6 && layer_count == 1 {
        TextureDimension::Cube
    } else if face_count == 1 {
        TextureDimension::D2
    } else {
        return Err(AssetError::Decode(format!(
            "unsupported KTX2 face_count={face_count}, layer_count={layer_count}"
        )));
    };

    let levels: Vec<ktx2::Level<'_>> = reader.levels().collect();
    if levels.is_empty() {
        return Err(AssetError::Decode(
            "KTX2 container has 0 mip levels".to_string(),
        ));
    }

    let mip_levels = levels.len() as u32;
    let mut subresources = Vec::with_capacity(levels.len() * total_layers as usize);

    for (mip_idx, level) in levels.into_iter().enumerate() {
        let mip_level = mip_idx as u32;
        let (mip_w, mip_h) =
            TextureFormat::mip_dimensions(header.pixel_width, header.pixel_height, mip_level);
        let expected_slice_bytes = format
            .mip_byte_size(mip_w, mip_h)
            .ok_or_else(|| AssetError::Decode("KTX2 mip byte size overflow".to_string()))?
            as usize;

        let level_bytes: Vec<u8> = if is_zstd {
            let mut decoder = ruzstd::StreamingDecoder::new(level.data).map_err(|e| {
                AssetError::Decode(format!(
                    "failed to initialize Zstd decoder for KTX2 mip {mip_level}: {e}"
                ))
            })?;
            let mut decompressed = Vec::with_capacity(level.uncompressed_byte_length as usize);
            decoder.read_to_end(&mut decompressed).map_err(|e| {
                AssetError::Decode(format!(
                    "failed to Zstd-decompress KTX2 mip {mip_level}: {e}"
                ))
            })?;
            decompressed
        } else {
            level.data.to_vec()
        };

        let expected_level_bytes = expected_slice_bytes
            .checked_mul(total_layers as usize)
            .ok_or_else(|| AssetError::Decode("KTX2 level byte size overflow".to_string()))?;

        if level_bytes.len() < expected_level_bytes {
            return Err(AssetError::Decode(format!(
                "KTX2 mip {mip_level} ({mip_w}x{mip_h}, {total_layers} layers) truncated: expected {expected_level_bytes} bytes, got {}",
                level_bytes.len()
            )));
        }

        if total_layers == 1 && level_bytes.len() == expected_slice_bytes {
            subresources.push(DecodedTextureSubresource {
                mip_level,
                array_layer: 0,
                data: level_bytes,
            });
        } else {
            for layer in 0..total_layers {
                let start = layer as usize * expected_slice_bytes;
                let end = start + expected_slice_bytes;
                subresources.push(DecodedTextureSubresource {
                    mip_level,
                    array_layer: layer,
                    data: level_bytes[start..end].to_vec(),
                });
            }
        }
    }

    Ok(DecodedTextureAsset {
        label,
        width: header.pixel_width,
        height: header.pixel_height,
        depth_or_array_layers: total_layers,
        mip_levels,
        format,
        dimension,
        generate_mipmaps: false,
        subresources,
    })
}

fn handle_basis_universal_ktx2(
    _reader: &ktx2::Reader<&[u8]>,
    _label: Option<String>,
) -> Result<DecodedTextureAsset, AssetError> {
    #[cfg(feature = "basis-transcode")]
    {
        Err(AssetError::UnsupportedCompression(
            "Basis Universal transcoder backend is not yet wired".to_string(),
        ))
    }
    #[cfg(not(feature = "basis-transcode"))]
    {
        Err(AssetError::UnsupportedCompression(
            "KTX2 Basis Universal (UASTC/ETC1S) textures require enabling the 'basis-transcode' feature flag"
                .to_string(),
        ))
    }
}

fn map_ktx2_format(fmt: ktx2::Format) -> Option<TextureFormat> {
    match fmt {
        ktx2::Format::R8G8B8A8_UNORM => Some(TextureFormat::Rgba8Unorm),
        ktx2::Format::R8G8B8A8_SRGB => Some(TextureFormat::Rgba8UnormSrgb),
        ktx2::Format::B8G8R8A8_UNORM => Some(TextureFormat::Bgra8Unorm),
        ktx2::Format::B8G8R8A8_SRGB => Some(TextureFormat::Bgra8UnormSrgb),
        ktx2::Format::R16G16B16A16_SFLOAT => Some(TextureFormat::Rgba16Float),
        ktx2::Format::R32_SFLOAT => Some(TextureFormat::R32Float),
        ktx2::Format::BC1_RGBA_UNORM_BLOCK => Some(TextureFormat::Bc1RgbaUnorm),
        ktx2::Format::BC1_RGBA_SRGB_BLOCK => Some(TextureFormat::Bc1RgbaUnormSrgb),
        ktx2::Format::BC3_UNORM_BLOCK => Some(TextureFormat::Bc3RgbaUnorm),
        ktx2::Format::BC3_SRGB_BLOCK => Some(TextureFormat::Bc3RgbaUnormSrgb),
        ktx2::Format::BC4_UNORM_BLOCK => Some(TextureFormat::Bc4RUnorm),
        ktx2::Format::BC5_UNORM_BLOCK => Some(TextureFormat::Bc5RgUnorm),
        ktx2::Format::BC6H_UFLOAT_BLOCK => Some(TextureFormat::Bc6hRgbUfloat),
        ktx2::Format::BC7_UNORM_BLOCK => Some(TextureFormat::Bc7RgbaUnorm),
        ktx2::Format::BC7_SRGB_BLOCK => Some(TextureFormat::Bc7RgbaUnormSrgb),
        ktx2::Format::ASTC_4x4_UNORM_BLOCK => Some(TextureFormat::Astc4x4Unorm),
        ktx2::Format::ASTC_4x4_SRGB_BLOCK => Some(TextureFormat::Astc4x4UnormSrgb),
        ktx2::Format::ASTC_6x6_UNORM_BLOCK => Some(TextureFormat::Astc6x6Unorm),
        ktx2::Format::ASTC_6x6_SRGB_BLOCK => Some(TextureFormat::Astc6x6UnormSrgb),
        ktx2::Format::ASTC_8x8_UNORM_BLOCK => Some(TextureFormat::Astc8x8Unorm),
        ktx2::Format::ASTC_8x8_SRGB_BLOCK => Some(TextureFormat::Astc8x8UnormSrgb),
        _ => None,
    }
}

fn decode_standard_image(
    bytes: &[u8],
    label: Option<String>,
    config: &TextureLoaderConfig,
) -> Result<DecodedTextureAsset, AssetError> {
    let img = image::load_from_memory(bytes)
        .map_err(|err| AssetError::Decode(format!("failed to decode PNG/JPEG image: {err}")))?;
    let rgba = img.to_rgba8();
    let (width, height) = rgba.dimensions();
    let format = if config.uncompressed_srgb {
        TextureFormat::Rgba8UnormSrgb
    } else {
        TextureFormat::Rgba8Unorm
    };
    Ok(DecodedTextureAsset {
        label,
        width,
        height,
        depth_or_array_layers: 1,
        mip_levels: 1,
        format,
        dimension: TextureDimension::D2,
        generate_mipmaps: config.generate_mipmaps_for_uncompressed,
        subresources: vec![DecodedTextureSubresource {
            mip_level: 0,
            array_layer: 0,
            data: rgba.into_raw(),
        }],
    })
}
