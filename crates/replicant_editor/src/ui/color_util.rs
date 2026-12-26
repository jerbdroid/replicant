//! Color space conversion, HSV/RGB math, hex parsing, and gizmo tinting helpers
//! shared by the editor inspector and viewport overlays.

use replicant::Color;

/// Converts a single linear RGB channel (`0.0..=1.0`) to sRGB (`0.0..=1.0`)
/// using the IEC 61966-2-1 transfer function.
#[inline]
#[must_use]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Converts a single sRGB channel (`0.0..=1.0`) to linear RGB (`0.0..=1.0`)
/// using the IEC 61966-2-1 inverse transfer function.
#[inline]
#[must_use]
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts linear RGB `[f32; 3]` (`0.0..=1.0`) to sRGB `[f32; 3]` (`0.0..=1.0`).
#[inline]
#[must_use]
pub fn linear_rgb_to_srgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        linear_to_srgb(rgb[0]),
        linear_to_srgb(rgb[1]),
        linear_to_srgb(rgb[2]),
    ]
}

/// Converts sRGB `[f32; 3]` (`0.0..=1.0`) to linear RGB `[f32; 3]` (`0.0..=1.0`).
#[inline]
#[must_use]
pub fn srgb_to_linear_rgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        srgb_to_linear(rgb[0]),
        srgb_to_linear(rgb[1]),
        srgb_to_linear(rgb[2]),
    ]
}

/// Converts sRGB `[f32; 3]` (`0.0..=1.0`) to packed `0xRRGGBB` `u32` for GPUI `rgb(...)`.
#[inline]
#[must_use]
pub fn srgb_f32_to_u32(rgb: [f32; 3]) -> u32 {
    let r = (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u32;
    (r << 16) | (g << 8) | b
}

/// Converts sRGB `[u8; 3]` to sRGB `[f32; 3]` (`0.0..=1.0`).
#[inline]
#[must_use]
pub fn srgb_u8_to_f32(rgb: [u8; 3]) -> [f32; 3] {
    [
        f32::from(rgb[0]) / 255.0,
        f32::from(rgb[1]) / 255.0,
        f32::from(rgb[2]) / 255.0,
    ]
}

/// Converts sRGB `[f32; 3]` (`0.0..=1.0`) to sRGB `[u8; 3]`.
#[inline]
#[must_use]
pub fn srgb_f32_to_u8(rgb: [f32; 3]) -> [u8; 3] {
    [
        (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

/// Formats sRGB `[f32; 3]` as `#RRGGBB` (uppercase hex).
#[must_use]
pub fn srgb_to_hex(rgb: [f32; 3]) -> String {
    let [r, g, b] = srgb_f32_to_u8(rgb);
    format!("#{r:02X}{g:02X}{b:02X}")
}

/// Parses `#RRGGBB`, `RRGGBB`, `#RGB`, or `RGB` hex strings into sRGB `[f32; 3]` (`0.0..=1.0`).
#[must_use]
pub fn parse_hex_to_srgb(text: &str) -> Option<[f32; 3]> {
    let hex = text.trim().strip_prefix('#').unwrap_or(text.trim());
    match hex.len() {
        3 => {
            let r = u8::from_str_radix(&hex[0..1], 16).ok()? * 17;
            let g = u8::from_str_radix(&hex[1..2], 16).ok()? * 17;
            let b = u8::from_str_radix(&hex[2..3], 16).ok()? * 17;
            Some(srgb_u8_to_f32([r, g, b]))
        }
        6 => {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            Some(srgb_u8_to_f32([r, g, b]))
        }
        _ => None,
    }
}

/// Converts sRGB `[f32; 3]` (`0.0..=1.0`) to HSV `[h, s, v]` where `h` is in `0.0..360.0`
/// and `s`, `v` are in `0.0..=1.0`.
#[must_use]
pub fn srgb_to_hsv(rgb: [f32; 3]) -> [f32; 3] {
    let r = rgb[0].clamp(0.0, 1.0);
    let g = rgb[1].clamp(0.0, 1.0);
    let b = rgb[2].clamp(0.0, 1.0);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;

    let h = if delta <= 1e-6 {
        0.0
    } else if (max - r).abs() <= 1e-6 {
        60.0 * (((g - b) / delta).rem_euclid(6.0))
    } else if (max - g).abs() <= 1e-6 {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    };
    let s = if max <= 1e-6 { 0.0 } else { delta / max };
    [h.rem_euclid(360.0), s.clamp(0.0, 1.0), max]
}

/// Converts HSV `[h, s, v]` (`h` in `0.0..=360.0`, `s`/`v` in `0.0..=1.0`) to sRGB `[f32; 3]`.
#[must_use]
pub fn hsv_to_srgb(hsv: [f32; 3]) -> [f32; 3] {
    let h = hsv[0].rem_euclid(360.0);
    let s = hsv[1].clamp(0.0, 1.0);
    let v = hsv[2].clamp(0.0, 1.0);

    let c = v * s;
    let x = c * (1.0 - (((h / 60.0) % 2.0) - 1.0).abs());
    let m = v - c;

    let (r1, g1, b1) = if h < 60.0 {
        (c, x, 0.0)
    } else if h < 120.0 {
        (x, c, 0.0)
    } else if h < 180.0 {
        (0.0, c, x)
    } else if h < 240.0 {
        (0.0, x, c)
    } else if h < 300.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };

    [
        (r1 + m).clamp(0.0, 1.0),
        (g1 + m).clamp(0.0, 1.0),
        (b1 + m).clamp(0.0, 1.0),
    ]
}

/// Computes a visible sRGB gizmo [`Color`] from a `PointLight2d`'s linear RGB color.
///
/// Applies a minimum brightness floor so very dark or black lights remain legible
/// against the dark editor viewport background.
#[must_use]
pub fn light_gizmo_color(linear_rgb: [f32; 3], alpha: u8) -> Color {
    let srgb = linear_rgb_to_srgb(linear_rgb);
    let max_c = srgb[0].max(srgb[1]).max(srgb[2]);
    let visible = if max_c < 0.35 {
        if max_c <= 1e-4 {
            [0.45, 0.45, 0.45]
        } else {
            let scale = 0.35 / max_c;
            [
                (srgb[0] * scale).min(1.0),
                (srgb[1] * scale).min(1.0),
                (srgb[2] * scale).min(1.0),
            ]
        }
    } else {
        srgb
    };
    let [r, g, b] = srgb_f32_to_u8(visible);
    Color::rgba(r, g, b, alpha)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_srgb_round_trip() {
        for i in 0..=100 {
            let v = i as f32 / 100.0;
            let back = srgb_to_linear(linear_to_srgb(v));
            assert!((back - v).abs() < 1e-5, "v={v}, back={back}");
        }
        // Mid-gray check: 0.5 linear is noticeably brighter in sRGB (~0.735).
        let mid_srgb = linear_to_srgb(0.5);
        assert!((mid_srgb - 0.735_356_9).abs() < 1e-4);
    }

    #[test]
    fn hex_parse_and_format() {
        let srgb = parse_hex_to_srgb("#52b8f5").unwrap();
        assert_eq!(srgb_to_hex(srgb), "#52B8F5");

        let short = parse_hex_to_srgb("#f80").unwrap();
        assert_eq!(srgb_to_hex(short), "#FF8800");

        let no_hash = parse_hex_to_srgb("00ff7f").unwrap();
        assert_eq!(srgb_to_hex(no_hash), "#00FF7F");

        assert!(parse_hex_to_srgb("").is_none());
        assert!(parse_hex_to_srgb("#12345").is_none());
        assert!(parse_hex_to_srgb("#GGGGGG").is_none());
    }

    #[test]
    fn hsv_srgb_round_trip() {
        let samples = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.92, 0.78],
            [0.32, 0.72, 0.96],
            [0.5, 0.5, 0.5],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        ];
        for rgb in samples {
            let back = hsv_to_srgb(srgb_to_hsv(rgb));
            for ch in 0..3 {
                assert!(
                    (back[ch] - rgb[ch]).abs() < 1e-4,
                    "rgb={rgb:?}, back={back:?}"
                );
            }
        }
    }

    #[test]
    fn light_gizmo_color_has_visibility_floor() {
        let black = light_gizmo_color([0.0, 0.0, 0.0], 200);
        assert_eq!(black.0[3], 200);
        assert!(black.0[0] >= 100 && black.0[1] >= 100 && black.0[2] >= 100);

        let cyan = light_gizmo_color([0.0, 1.0, 1.0], 230);
        assert_eq!(cyan, Color::rgba(0, 255, 255, 230));
    }
}
