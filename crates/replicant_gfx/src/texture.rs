//! Procedural RGBA8 texture generators for prototyping, UV debugging, and demos.

use replicant_rhi::{RhiResult, TextureDesc, TextureFormat, TextureId, TextureUsage};

use crate::GraphicsEngine;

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
}
