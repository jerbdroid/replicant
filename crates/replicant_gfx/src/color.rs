//! Compact sRGB RGBA8 color type for debug drawing, overlays, and UI.

/// Packed sRGB RGBA8 color (`[r, g, b, a]` in `0..=255`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Color(pub [u8; 4]);

impl Color {
    pub const WHITE: Self = Self([255, 255, 255, 255]);
    pub const BLACK: Self = Self([0, 0, 0, 255]);
    pub const GRAY: Self = Self([128, 128, 128, 255]);
    pub const DARK_GRAY: Self = Self([64, 64, 64, 255]);
    pub const RED: Self = Self([235, 64, 52, 255]);
    pub const GREEN: Self = Self([64, 215, 96, 255]);
    pub const BLUE: Self = Self([66, 135, 245, 255]);
    pub const YELLOW: Self = Self([245, 215, 66, 255]);
    pub const CYAN: Self = Self([66, 224, 245, 255]);
    pub const ORANGE: Self = Self([245, 148, 52, 255]);
    pub const MAGENTA: Self = Self([230, 76, 230, 255]);
    pub const TRANSPARENT: Self = Self([0, 0, 0, 0]);

    #[inline]
    #[must_use]
    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self([r, g, b, a])
    }

    #[inline]
    #[must_use]
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self([r, g, b, 255])
    }

    #[inline]
    #[must_use]
    pub fn from_rgba_f32(rgba: [f32; 4]) -> Self {
        Self([
            (rgba[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (rgba[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (rgba[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            (rgba[3].clamp(0.0, 1.0) * 255.0).round() as u8,
        ])
    }

    #[inline]
    #[must_use]
    pub fn from_rgb_f32(rgb: [f32; 3]) -> Self {
        Self::from_rgba_f32([rgb[0], rgb[1], rgb[2], 1.0])
    }

    #[inline]
    #[must_use]
    pub const fn with_alpha(self, a: u8) -> Self {
        Self([self.0[0], self.0[1], self.0[2], a])
    }

    #[inline]
    #[must_use]
    pub const fn to_rgba_u8(self) -> [u8; 4] {
        self.0
    }

    /// Packs into little-endian RGBA8 `u32` (`r | (g << 8) | (b << 16) | (a << 24)`).
    #[inline]
    #[must_use]
    pub const fn pack_rgba8(self) -> u32 {
        (self.0[0] as u32)
            | ((self.0[1] as u32) << 8)
            | ((self.0[2] as u32) << 16)
            | ((self.0[3] as u32) << 24)
    }
}

impl Default for Color {
    #[inline]
    fn default() -> Self {
        Self::WHITE
    }
}

impl From<[u8; 4]> for Color {
    #[inline]
    fn from(rgba: [u8; 4]) -> Self {
        Self(rgba)
    }
}

impl From<[u8; 3]> for Color {
    #[inline]
    fn from(rgb: [u8; 3]) -> Self {
        Self::rgb(rgb[0], rgb[1], rgb[2])
    }
}

impl From<[f32; 4]> for Color {
    #[inline]
    fn from(rgba: [f32; 4]) -> Self {
        Self::from_rgba_f32(rgba)
    }
}

impl From<[f32; 3]> for Color {
    #[inline]
    fn from(rgb: [f32; 3]) -> Self {
        Self::from_rgb_f32(rgb)
    }
}

impl From<Color> for [u8; 4] {
    #[inline]
    fn from(c: Color) -> Self {
        c.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_packing_and_conversions() {
        let c = Color::rgba(0x11, 0x22, 0x33, 0xFF);
        assert_eq!(c.pack_rgba8(), 0xFF332211);
        assert_eq!(Color::from([0x11u8, 0x22, 0x33, 0xFF]), c);
        assert_eq!(Color::from([1.0f32, 0.0, 0.5, 1.0]), Color::rgba(255, 0, 128, 255));
        assert_eq!(Color::RED.with_alpha(128).0[3], 128);
    }
}
