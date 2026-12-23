//! CPU-side shelf-packed RGBA8 glyph atlas with dirty-rectangle tracking.

use std::collections::HashMap;

use replicant_gfx::ScreenQuad;

use crate::font::{BitmapFont8x8, FontId, FontRegistry, RasterGlyph};

/// Pixel rectangle within [`GlyphAtlas`] that has been modified since the last GPU upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirtyRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Cached atlas location and native metrics for a single rasterized glyph.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlyphEntry {
    pub uv_min: [u16; 2],
    pub uv_max: [u16; 2],
    /// Native rasterized bitmap width in texels (`0` for whitespace).
    pub width: u32,
    /// Native rasterized bitmap height in texels (`0` for whitespace).
    pub height: u32,
    pub bearing_x: i32,
    pub bearing_y: i32,
    pub advance: f32,
    /// Draw scale factor (`> 1.0` when integer-scaling a fixed-size bitmap font).
    pub draw_scale: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GlyphKey {
    font: FontId,
    ch: char,
    px_bucket: u16,
}

#[derive(Debug, Clone, Copy)]
struct Shelf {
    y: u32,
    height: u32,
    cursor_x: u32,
}

#[derive(Debug, Clone, Copy)]
struct StoredPlacement {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    bearing_x: i32,
    bearing_y: i32,
    advance: f32,
}

const GLYPH_PADDING: u32 = 1;

/// Shelf-packed CPU glyph atlas backed by tightly packed RGBA8 pixels
/// (`[255, 255, 255, coverage]`) for direct upload to `TextureFormat::Rgba8Unorm`.
pub struct GlyphAtlas {
    width: u32,
    height: u32,
    max_size: u32,
    pixels: Vec<u8>,
    shelves: Vec<Shelf>,
    entries: HashMap<GlyphKey, StoredPlacement>,
    dirty_rects: Vec<DirtyRect>,
    needs_full_upload: bool,
    generation: u64,
}

impl GlyphAtlas {
    /// Creates a square glyph atlas of `initial_size x initial_size` (clamped to `64..=max_size`).
    #[must_use]
    pub fn new(initial_size: u32, max_size: u32) -> Self {
        let max_s = max_size.max(64).next_power_of_two();
        let size = initial_size.clamp(64, max_s).next_power_of_two();
        let mut atlas = Self {
            width: size,
            height: size,
            max_size: max_s,
            pixels: vec![0u8; (size * size * 4) as usize],
            shelves: Vec::new(),
            entries: HashMap::new(),
            dirty_rects: Vec::new(),
            needs_full_upload: true,
            generation: 1,
        };
        atlas.init_reserved_white_pixel();
        atlas
    }

    fn init_reserved_white_pixel(&mut self) {
        // Reserve texel (0, 0) as opaque white on the first shelf.
        self.pixels[0] = 255;
        self.pixels[1] = 255;
        self.pixels[2] = 255;
        self.pixels[3] = 255;
        self.shelves.clear();
        self.shelves.push(Shelf {
            y: 0,
            height: 2,
            cursor_x: 2,
        });
    }

    #[inline]
    #[must_use]
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Monotonically incremented whenever the atlas grows and requires a new GPU texture.
    #[inline]
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    #[must_use]
    pub fn rgba_pixels(&self) -> &[u8] {
        &self.pixels
    }

    #[inline]
    #[must_use]
    pub fn needs_full_upload(&self) -> bool {
        self.needs_full_upload
    }

    #[inline]
    #[must_use]
    pub fn dirty_rects(&self) -> &[DirtyRect] {
        &self.dirty_rects
    }

    /// Clears pending upload flags after the GPU texture has been synchronized.
    pub fn mark_clean(&mut self) {
        self.needs_full_upload = false;
        self.dirty_rects.clear();
    }

    /// Copies the tightly packed RGBA8 bytes for `rect` into `out`.
    pub fn extract_rgba_region(&self, rect: DirtyRect, out: &mut Vec<u8>) {
        out.clear();
        out.reserve((rect.width * rect.height * 4) as usize);
        let stride = (self.width * 4) as usize;
        let row_bytes = (rect.width * 4) as usize;
        for row in 0..rect.height {
            let src_y = (rect.y + row) as usize;
            let src_x = (rect.x * 4) as usize;
            let start = src_y * stride + src_x;
            out.extend_from_slice(&self.pixels[start..start + row_bytes]);
        }
    }

    /// Looks up or rasterizes + packs `(font, ch, px)` into the atlas.
    pub fn get_or_insert(
        &mut self,
        fonts: &FontRegistry,
        font_id: FontId,
        ch: char,
        px: f32,
    ) -> GlyphEntry {
        let font = fonts.get(font_id);
        let (raster_px, draw_scale) = match font.native_px() {
            Some(native) => (native, (px / native).round().max(1.0)),
            None => (px.max(1.0), 1.0),
        };
        let key = GlyphKey {
            font: font_id,
            ch,
            px_bucket: raster_px.round().clamp(1.0, u16::MAX as f32) as u16,
        };

        if let Some(&p) = self.entries.get(&key) {
            return self.placement_to_entry(p, draw_scale);
        }

        let raster = font
            .glyph(ch, raster_px)
            .or_else(|| font.glyph('?', raster_px))
            .unwrap_or_else(BitmapFont8x8::tofu_glyph);

        let placement = self.insert_raster(key, &raster);
        self.placement_to_entry(placement, draw_scale)
    }

    fn insert_raster(&mut self, key: GlyphKey, raster: &RasterGlyph) -> StoredPlacement {
        if raster.width == 0 || raster.height == 0 {
            let p = StoredPlacement {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
                bearing_x: raster.bearing_x,
                bearing_y: raster.bearing_y,
                advance: raster.advance,
            };
            self.entries.insert(key, p);
            return p;
        }

        let Some((x, y)) = self.allocate_rect(raster.width, raster.height) else {
            if self.try_grow() {
                return self.insert_raster(key, raster);
            }
            // Atlas at max_size and full: fall back to an empty glyph rather than panicking.
            return StoredPlacement {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
                bearing_x: raster.bearing_x,
                bearing_y: raster.bearing_y,
                advance: raster.advance,
            };
        };

        self.blit_coverage(x, y, raster.width, raster.height, &raster.coverage);
        if !self.needs_full_upload {
            self.dirty_rects.push(DirtyRect {
                x,
                y,
                width: raster.width,
                height: raster.height,
            });
        }

        let p = StoredPlacement {
            x,
            y,
            width: raster.width,
            height: raster.height,
            bearing_x: raster.bearing_x,
            bearing_y: raster.bearing_y,
            advance: raster.advance,
        };
        self.entries.insert(key, p);
        p
    }

    fn allocate_rect(&mut self, w: u32, h: u32) -> Option<(u32, u32)> {
        let alloc_w = w + GLYPH_PADDING;
        let alloc_h = h + GLYPH_PADDING;

        // First-fit on an existing shelf whose height matches closely.
        for shelf in &mut self.shelves {
            if shelf.height >= alloc_h
                && shelf.height <= alloc_h.saturating_mul(2)
                && shelf.cursor_x + alloc_w <= self.width
            {
                let x = shelf.cursor_x;
                let y = shelf.y;
                shelf.cursor_x += alloc_w;
                return Some((x, y));
            }
        }

        // Open a new shelf below the last one.
        let next_y = self
            .shelves
            .last()
            .map_or(0, |s| s.y.saturating_add(s.height));
        if next_y + alloc_h <= self.height && alloc_w <= self.width {
            self.shelves.push(Shelf {
                y: next_y,
                height: alloc_h,
                cursor_x: alloc_w,
            });
            return Some((0, next_y));
        }

        None
    }

    fn try_grow(&mut self) -> bool {
        if self.width >= self.max_size && self.height >= self.max_size {
            return false;
        }
        let new_w = (self.width * 2).min(self.max_size);
        let new_h = (self.height * 2).min(self.max_size);

        // Preserve existing pixel data at the top-left so previously allocated
        // placements remain valid; only their UVs shift (recomputed on lookup).
        let mut new_pixels = vec![0u8; (new_w * new_h * 4) as usize];
        let old_stride = (self.width * 4) as usize;
        let new_stride = (new_w * 4) as usize;
        for row in 0..self.height as usize {
            let src = &self.pixels[row * old_stride..(row + 1) * old_stride];
            let dst = &mut new_pixels[row * new_stride..row * new_stride + old_stride];
            dst.copy_from_slice(src);
        }

        self.width = new_w;
        self.height = new_h;
        self.pixels = new_pixels;
        self.dirty_rects.clear();
        self.needs_full_upload = true;
        self.generation += 1;
        true
    }

    fn blit_coverage(&mut self, x: u32, y: u32, w: u32, h: u32, coverage: &[u8]) {
        for row in 0..h {
            for col in 0..w {
                let cov = coverage[(row * w + col) as usize];
                let dst_idx = (((y + row) * self.width + (x + col)) * 4) as usize;
                self.pixels[dst_idx] = 255;
                self.pixels[dst_idx + 1] = 255;
                self.pixels[dst_idx + 2] = 255;
                self.pixels[dst_idx + 3] = cov;
            }
        }
    }

    fn placement_to_entry(&self, p: StoredPlacement, draw_scale: f32) -> GlyphEntry {
        let inv_w = 1.0 / (self.width as f32);
        let inv_h = 1.0 / (self.height as f32);
        GlyphEntry {
            uv_min: ScreenQuad::pack_uv([p.x as f32 * inv_w, p.y as f32 * inv_h]),
            uv_max: ScreenQuad::pack_uv([
                (p.x + p.width) as f32 * inv_w,
                (p.y + p.height) as f32 * inv_h,
            ]),
            width: p.width,
            height: p.height,
            bearing_x: p.bearing_x,
            bearing_y: p.bearing_y,
            advance: p.advance,
            draw_scale,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlas_packs_ascii_without_overlap_and_tracks_dirty_rects() {
        let fonts = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(128, 512);
        atlas.mark_clean();

        let mut rects = Vec::new();
        for ch in '!'..='~' {
            let entry = atlas.get_or_insert(&fonts, FontId(0), ch, 16.0);
            assert_eq!(entry.width, 8);
            assert_eq!(entry.height, 8);
            assert_eq!(entry.draw_scale, 2.0);
        }
        assert!(!atlas.dirty_rects().is_empty());

        for r in atlas.dirty_rects() {
            for prev in &rects {
                let (ax, ay, aw, ah) = (r.x, r.y, r.width, r.height);
                let (bx, by, bw, bh): (u32, u32, u32, u32) = *prev;
                let overlaps = ax < bx + bw && ax + aw > bx && ay < by + bh && ay + ah > by;
                assert!(!overlaps, "dirty rects overlapped: {r:?} vs {prev:?}");
            }
            rects.push((r.x, r.y, r.width, r.height));
        }

        // Re-requesting a cached glyph does not emit new dirty rects.
        let count_before = atlas.dirty_rects().len();
        let _ = atlas.get_or_insert(&fonts, FontId(0), 'A', 24.0);
        assert_eq!(atlas.dirty_rects().len(), count_before);
    }

    #[test]
    fn atlas_grows_when_full_and_preserves_existing_pixels() {
        let fonts = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(64, 256);
        let gen0 = atlas.generation();
        // Pack > 64x64 worth of glyphs (each 9x9 padded -> ~49 fit in 64x64).
        for ch in '!'..='~' {
            let _ = atlas.get_or_insert(&fonts, FontId(0), ch, 8.0);
        }
        assert!(atlas.dimensions().0 >= 128);
        assert!(atlas.generation() > gen0);
        assert!(atlas.needs_full_upload());
        // Reserved white pixel at (0, 0) preserved.
        assert_eq!(&atlas.rgba_pixels()[0..4], &[255, 255, 255, 255]);
    }
}
