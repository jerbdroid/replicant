//! Font source abstraction and embedded 8x8 bitmap font.

use crate::font8x8_data;

/// Handle identifying a registered font inside [`FontRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FontId(pub u16);

/// Vertical metrics for a font at a given pixel size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineMetrics {
    pub ascent: f32,
    pub descent: f32,
    pub line_gap: f32,
}

impl LineMetrics {
    #[inline]
    #[must_use]
    pub fn line_height(&self) -> f32 {
        self.ascent + self.descent + self.line_gap
    }
}

/// CPU-rasterized single-channel glyph coverage bitmap and placement metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct RasterGlyph {
    pub width: u32,
    pub height: u32,
    /// Horizontal offset from the pen X to the left edge of the bitmap.
    pub bearing_x: i32,
    /// Vertical offset from the line top to the top edge of the bitmap.
    pub bearing_y: i32,
    /// Horizontal pen advance in native glyph pixels.
    pub advance: f32,
    /// Row-major coverage alpha (`width * height` bytes, `0..=255`).
    pub coverage: Vec<u8>,
}

/// Pluggable CPU font rasterizer (bitmap fonts now; TTF/OTF rasterizers later).
pub trait FontSource: Send + Sync {
    /// If this is a fixed-resolution bitmap font, returns its native pixel height
    /// so the atlas caches glyphs once at native resolution and layout integer-scales them.
    fn native_px(&self) -> Option<f32> {
        None
    }

    /// Vertical line metrics at `px` physical pixels.
    fn metrics(&self, px: f32) -> LineMetrics;

    /// Rasterizes `ch` at `px` physical pixels, or returns `None` if unsupported.
    fn glyph(&self, ch: char, px: f32) -> Option<RasterGlyph>;

    /// Optional pairwise kerning adjustment at `px` physical pixels.
    fn kern(&self, _a: char, _b: char, _px: f32) -> f32 {
        0.0
    }
}

/// Built-in 8x8 monospace bitmap font covering Basic Latin (`U+0000..=U+007F`)
/// and Latin-1 Supplement (`U+00A0..=U+00FF`).
#[derive(Debug, Clone, Copy, Default)]
pub struct BitmapFont8x8;

impl BitmapFont8x8 {
    pub const NATIVE_PX: f32 = 8.0;

    /// Returns the integer pixel scale for a requested physical size `px`.
    #[inline]
    #[must_use]
    pub fn integer_scale(px: f32) -> f32 {
        (px / Self::NATIVE_PX).round().max(1.0)
    }

    fn lookup_rows(ch: char) -> Option<[u8; 8]> {
        let code = ch as u32;
        if code < 128 {
            Some(font8x8_data::BASIC[code as usize])
        } else if (0x00A0..=0x00FF).contains(&code) {
            Some(font8x8_data::LATIN1[(code - 0x00A0) as usize])
        } else {
            None
        }
    }

    /// Fallback tofu box for code points outside Basic Latin + Latin-1.
    #[must_use]
    pub fn tofu_glyph() -> RasterGlyph {
        const TOFU: [u8; 8] = [0x7E, 0x42, 0x42, 0x42, 0x42, 0x42, 0x7E, 0x00];
        Self::expand_rows(TOFU)
    }

    fn expand_rows(rows: [u8; 8]) -> RasterGlyph {
        let mut coverage = vec![0u8; 64];
        for (y, &row_bits) in rows.iter().enumerate() {
            for x in 0..8 {
                if ((row_bits >> x) & 1) != 0 {
                    coverage[y * 8 + x] = 255;
                }
            }
        }
        RasterGlyph {
            width: 8,
            height: 8,
            bearing_x: 0,
            bearing_y: 0,
            advance: 8.0,
            coverage,
        }
    }
}

impl FontSource for BitmapFont8x8 {
    fn native_px(&self) -> Option<f32> {
        Some(Self::NATIVE_PX)
    }

    fn metrics(&self, px: f32) -> LineMetrics {
        let scale = Self::integer_scale(px);
        LineMetrics {
            ascent: 7.0 * scale,
            descent: 1.0 * scale,
            line_gap: 2.0 * scale,
        }
    }

    fn glyph(&self, ch: char, _px: f32) -> Option<RasterGlyph> {
        if ch == ' ' {
            return Some(RasterGlyph {
                width: 0,
                height: 0,
                bearing_x: 0,
                bearing_y: 0,
                advance: 8.0,
                coverage: Vec::new(),
            });
        }
        Self::lookup_rows(ch).map(Self::expand_rows)
    }
}

/// Registry of loaded [`FontSource`]s. `FontId(0)` is always the built-in [`BitmapFont8x8`].
pub struct FontRegistry {
    fonts: Vec<Box<dyn FontSource>>,
}

impl Default for FontRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl FontRegistry {
    /// Creates a registry pre-populated with the built-in [`BitmapFont8x8`] at [`FontId(0)`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            fonts: vec![Box::new(BitmapFont8x8)],
        }
    }

    /// Registers a new font source and returns its [`FontId`].
    pub fn register(&mut self, font: impl FontSource + 'static) -> FontId {
        let id = FontId(self.fonts.len() as u16);
        self.fonts.push(Box::new(font));
        id
    }

    /// Returns the font for `id`, falling back to `FontId(0)` if out of bounds.
    #[must_use]
    pub fn get(&self, id: FontId) -> &dyn FontSource {
        self.fonts
            .get(usize::from(id.0))
            .unwrap_or(&self.fonts[0])
            .as_ref()
    }
}
