//! Screen-space text layout, wrapping, clipping, and batching into [`ScreenQuad`]s.

use glam::Vec2;
use replicant_gfx::{QuadFilter, ScissorRect, ScreenQuad};

use crate::atlas::GlyphAtlas;
use crate::font::{FontId, FontRegistry};

/// Logical-pixel axis-aligned rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl Rect {
    #[inline]
    #[must_use]
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    #[must_use]
    pub fn right(self) -> f32 {
        self.x + self.width
    }

    #[inline]
    #[must_use]
    pub fn bottom(self) -> f32 {
        self.y + self.height
    }

    #[must_use]
    pub fn intersect(self, other: Self) -> Option<Self> {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = self.right().min(other.right());
        let y1 = self.bottom().min(other.bottom());
        if x1 <= x0 || y1 <= y0 {
            None
        } else {
            Some(Self::new(x0, y0, x1 - x0, y1 - y0))
        }
    }

    /// Converts this logical-pixel rectangle to a physical-pixel [`ScissorRect`].
    #[must_use]
    pub fn to_scissor_rect(self, scale_factor: f32) -> ScissorRect {
        let s = scale_factor.max(0.25);
        let x0 = (self.x * s).floor().max(0.0) as i32;
        let y0 = (self.y * s).floor().max(0.0) as i32;
        let x1 = (self.right() * s).ceil().max(0.0) as i32;
        let y1 = (self.bottom() * s).ceil().max(0.0) as i32;
        ScissorRect::new(x0, y0, (x1 - x0).max(0) as u32, (y1 - y0).max(0) as u32)
    }
}

/// Line wrapping mode for [`TextLayoutOptions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Wrap {
    /// Only break on explicit `\n`.
    #[default]
    None,
    /// Break on whitespace boundaries when exceeding `max_width` (falls back to char break).
    Word,
    /// Break at any character boundary when exceeding `max_width`.
    Char,
}

/// Visual style of a text run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextStyle {
    pub font: FontId,
    /// Font size in logical pixels.
    pub size_px: f32,
    /// sRGB RGBA8 text color.
    pub color: [u8; 4],
}

impl Default for TextStyle {
    fn default() -> Self {
        Self {
            font: FontId(0),
            size_px: 16.0,
            color: [240, 240, 240, 255],
        }
    }
}

/// Layout and clipping options for a text draw call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextLayoutOptions {
    /// Maximum line width in logical pixels (ignored if `wrap == Wrap::None`).
    pub max_width: Option<f32>,
    pub wrap: Wrap,
    /// Tab stop width in space characters.
    pub tab_width: u8,
    /// Optional per-call logical clip rectangle (intersected with the batch clip stack).
    pub clip: Option<Rect>,
}

impl Default for TextLayoutOptions {
    fn default() -> Self {
        Self {
            max_width: None,
            wrap: Wrap::None,
            tab_width: 4,
            clip: None,
        }
    }
}

/// A contiguous batch of [`ScreenQuad`]s emitted by [`TextBatch`].
#[derive(Debug, Clone)]
pub struct TextQuadGroup {
    pub quads: Vec<ScreenQuad>,
    pub scissor: Option<ScissorRect>,
    pub sort_key: u32,
    pub filter: QuadFilter,
    pub uses_atlas: bool,
}

/// Per-frame builder that lays out text and solid rectangles into grouped [`ScreenQuad`]s.
#[derive(Debug, Default)]
pub struct TextBatch {
    groups: Vec<TextQuadGroup>,
    layer_stack: Vec<u32>,
    clip_stack: Vec<Rect>,
}

impl TextBatch {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.groups.clear();
        self.layer_stack.clear();
        self.clip_stack.clear();
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn groups(&self) -> &[TextQuadGroup] {
        &self.groups
    }

    /// Pushes a sort-key layer (higher layers draw on top of lower layers).
    pub fn push_layer(&mut self, layer: u32) {
        self.layer_stack.push(layer);
    }

    pub fn pop_layer(&mut self) {
        self.layer_stack.pop();
    }

    #[inline]
    #[must_use]
    pub fn current_layer(&self) -> u32 {
        self.layer_stack.last().copied().unwrap_or(0)
    }

    /// Pushes a logical-pixel clip rectangle (intersected with any active parent clip).
    pub fn push_clip(&mut self, rect: Rect) {
        let effective = match self.clip_stack.last().copied() {
            Some(parent) => parent.intersect(rect).unwrap_or(Rect::new(0.0, 0.0, 0.0, 0.0)),
            None => rect,
        };
        self.clip_stack.push(effective);
    }

    pub fn pop_clip(&mut self) {
        self.clip_stack.pop();
    }

    fn effective_clip(&self, local: Option<Rect>) -> Option<Rect> {
        match (self.clip_stack.last().copied(), local) {
            (Some(a), Some(b)) => Some(a.intersect(b).unwrap_or(Rect::new(0.0, 0.0, 0.0, 0.0))),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    fn group_mut(
        &mut self,
        sort_key: u32,
        scissor: Option<ScissorRect>,
        filter: QuadFilter,
        uses_atlas: bool,
    ) -> &mut Vec<ScreenQuad> {
        // Coalesce with the trailing group if all state matches (preserves exact draw order
        // within a layer, e.g. solid background rect followed by text on top).
        let can_coalesce = self.groups.last().is_some_and(|g| {
            g.sort_key == sort_key
                && g.scissor == scissor
                && g.filter == filter
                && g.uses_atlas == uses_atlas
        });
        if !can_coalesce {
            self.groups.push(TextQuadGroup {
                quads: Vec::new(),
                scissor,
                sort_key,
                filter,
                uses_atlas,
            });
        }
        &mut self.groups.last_mut().expect("pushed above").quads
    }

    /// Emits a solid-color rectangle in logical pixels.
    pub fn rect(&mut self, rect: Rect, color: [u8; 4], scale_factor: f32) {
        if rect.width <= 0.0 || rect.height <= 0.0 || color[3] == 0 {
            return;
        }
        let s = scale_factor.max(0.25);
        let clip = self.effective_clip(None);
        if let Some(c) = clip
            && c.intersect(rect).is_none()
        {
            return;
        }
        let scissor = clip.map(|c| c.to_scissor_rect(s));
        let sort_key = self.current_layer();
        let quad = ScreenQuad::solid(
            [(rect.x * s).round(), (rect.y * s).round()],
            [(rect.width * s).round().max(1.0), (rect.height * s).round().max(1.0)],
            color,
        );
        self.group_mut(sort_key, scissor, QuadFilter::Nearest, false)
            .push(quad);
    }

    /// Measures `text` in logical pixels without mutating the atlas.
    #[must_use]
    pub fn measure(
        fonts: &FontRegistry,
        text: &str,
        style: &TextStyle,
        opts: &TextLayoutOptions,
    ) -> Vec2 {
        let font = fonts.get(style.font);
        let px = style.size_px.max(1.0);
        let metrics = font.metrics(px);
        let line_h = metrics.line_height();
        let draw_scale = font
            .native_px()
            .map_or(1.0, |native| (px / native).round().max(1.0));
        let space_adv = char_advance(font, ' ', px, draw_scale);
        let tab_adv = space_adv * f32::from(opts.tab_width.max(1));

        let lines = split_lines(font, text, px, draw_scale, space_adv, tab_adv, opts);
        let mut max_w: f32 = 0.0;
        for line in &lines {
            let w = measure_line_width(font, line, px, draw_scale, tab_adv);
            max_w = max_w.max(w);
        }
        Vec2::new(max_w, (lines.len().max(1) as f32) * line_h)
    }

    /// Lays out `text` at logical `pos`, rasterizing any missing glyphs into `atlas`,
    /// and returns the logical bounding [`Rect`].
    #[allow(clippy::too_many_arguments)]
    pub fn text(
        &mut self,
        fonts: &FontRegistry,
        atlas: &mut GlyphAtlas,
        pos: Vec2,
        text: &str,
        style: &TextStyle,
        opts: &TextLayoutOptions,
        scale_factor: f32,
    ) -> Rect {
        if text.is_empty() || style.color[3] == 0 {
            return Rect::new(pos.x, pos.y, 0.0, 0.0);
        }

        let s = scale_factor.max(0.25);
        let phys_px = (style.size_px * s).max(1.0);
        let font = fonts.get(style.font);
        let is_bitmap = font.native_px().is_some();
        let phys_metrics = font.metrics(phys_px);
        let line_h_logical = phys_metrics.line_height() / s;

        let draw_scale_phys = font
            .native_px()
            .map_or(1.0, |native| (phys_px / native).round().max(1.0));
        let space_adv_logical = char_advance(font, ' ', phys_px, draw_scale_phys) / s;
        let tab_adv_logical = space_adv_logical * f32::from(opts.tab_width.max(1));

        let lines = split_lines(
            font,
            text,
            phys_px,
            draw_scale_phys / s,
            space_adv_logical,
            tab_adv_logical,
            opts,
        );

        let clip = self.effective_clip(opts.clip);
        let scissor = clip.map(|c| c.to_scissor_rect(s));
        let sort_key = self.current_layer();
        let filter = if is_bitmap {
            QuadFilter::Nearest
        } else {
            QuadFilter::Linear
        };

        let mut max_w_logical: f32 = 0.0;
        let mut pen_y = pos.y;
        let mut emitted = Vec::new();

        for line in &lines {
            let mut pen_x = pos.x;
            let mut prev_ch: Option<char> = None;

            for ch in line.chars() {
                if ch == '\r' {
                    continue;
                }
                if ch == '\t' {
                    let rel = pen_x - pos.x;
                    let next_stop = ((rel / tab_adv_logical).floor() + 1.0) * tab_adv_logical;
                    pen_x = pos.x + next_stop;
                    prev_ch = None;
                    continue;
                }
                if let Some(prev) = prev_ch {
                    pen_x += font.kern(prev, ch, phys_px) / s;
                }

                let entry = atlas.get_or_insert(fonts, style.font, ch, phys_px);
                let adv_logical = (entry.advance * entry.draw_scale) / s;

                if entry.width > 0 && entry.height > 0 {
                    let gx_phys = (pen_x * s).round() + (entry.bearing_x as f32 * entry.draw_scale);
                    let gy_phys = (pen_y * s).round() + (entry.bearing_y as f32 * entry.draw_scale);
                    let gw_phys = entry.width as f32 * entry.draw_scale;
                    let gh_phys = entry.height as f32 * entry.draw_scale;

                    let glyph_rect_logical =
                        Rect::new(gx_phys / s, gy_phys / s, gw_phys / s, gh_phys / s);
                    let visible = clip.is_none_or(|c| c.intersect(glyph_rect_logical).is_some());
                    if visible {
                        emitted.push(ScreenQuad::textured(
                            [gx_phys, gy_phys],
                            [gw_phys, gh_phys],
                            entry.uv_min,
                            entry.uv_max,
                            style.color,
                        ));
                    }
                }

                pen_x += adv_logical;
                prev_ch = Some(ch);
            }

            max_w_logical = max_w_logical.max(pen_x - pos.x);
            pen_y += line_h_logical;
        }

        if !emitted.is_empty() {
            let dst = self.group_mut(sort_key, scissor, filter, true);
            dst.extend(emitted);
        }

        Rect::new(pos.x, pos.y, max_w_logical, pen_y - pos.y)
    }
}

fn char_advance(
    font: &dyn crate::font::FontSource,
    ch: char,
    px: f32,
    draw_scale: f32,
) -> f32 {
    font.glyph(ch, px)
        .or_else(|| font.glyph('?', px))
        .map_or(8.0 * draw_scale, |g| g.advance * draw_scale)
}

fn measure_line_width(
    font: &dyn crate::font::FontSource,
    line: &str,
    px: f32,
    draw_scale: f32,
    tab_adv: f32,
) -> f32 {
    let mut x = 0.0f32;
    let mut prev: Option<char> = None;
    for ch in line.chars() {
        if ch == '\r' {
            continue;
        }
        if ch == '\t' {
            x = ((x / tab_adv).floor() + 1.0) * tab_adv;
            prev = None;
            continue;
        }
        if let Some(p) = prev {
            x += font.kern(p, ch, px);
        }
        x += char_advance(font, ch, px, draw_scale);
        prev = Some(ch);
    }
    x
}

fn split_lines<'a>(
    font: &dyn crate::font::FontSource,
    text: &'a str,
    px: f32,
    draw_scale: f32,
    space_adv: f32,
    tab_adv: f32,
    opts: &TextLayoutOptions,
) -> Vec<&'a str> {
    let mut out = Vec::new();
    let max_w = match opts.wrap {
        Wrap::None => None,
        Wrap::Word | Wrap::Char => opts.max_width.filter(|&w| w > 0.0),
    };

    for raw_line in text.split('\n') {
        let Some(limit) = max_w else {
            out.push(raw_line);
            continue;
        };
        if raw_line.is_empty() {
            out.push("");
            continue;
        }

        let mut start = 0usize;
        let mut width = 0.0f32;
        let mut last_break: Option<(usize, usize)> = None; // (end_before_ws, start_after_ws)
        let mut iter = raw_line.char_indices().peekable();

        while let Some((byte_idx, ch)) = iter.next() {
            let adv = if ch == '\t' {
                ((width / tab_adv).floor() + 1.0) * tab_adv - width
            } else if ch == ' ' {
                space_adv
            } else {
                char_advance(font, ch, px, draw_scale)
            };

            if opts.wrap == Wrap::Word && ch.is_whitespace() {
                last_break = Some((byte_idx, byte_idx + ch.len_utf8()));
            }

            if width + adv > limit && byte_idx > start {
                if opts.wrap == Wrap::Word
                    && let Some((break_end, next_start)) = last_break
                    && break_end > start
                {
                    out.push(&raw_line[start..break_end]);
                    start = next_start;
                    // Recompute width from `start` up to and including `ch`.
                    width = measure_line_width(
                        font,
                        &raw_line[start..byte_idx + ch.len_utf8()],
                        px,
                        draw_scale,
                        tab_adv,
                    );
                    last_break = None;
                    continue;
                }
                out.push(&raw_line[start..byte_idx]);
                start = byte_idx;
                width = adv;
                last_break = None;
            } else {
                width += adv;
            }
        }

        if start <= raw_line.len() {
            out.push(&raw_line[start..]);
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measure_and_layout_monospace_lines_and_tabs() {
        let fonts = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(128, 512);
        let style = TextStyle {
            font: FontId(0),
            size_px: 16.0, // 2x integer scale of 8x8 -> 16px advance, 20px line height
            color: [255, 255, 255, 255],
        };
        let opts = TextLayoutOptions::default();

        let sz = TextBatch::measure(&fonts, "Hello\nWorld!", &style, &opts);
        assert_eq!(sz.x, 6.0 * 16.0);
        assert_eq!(sz.y, 2.0 * 20.0);

        let mut batch = TextBatch::new();
        let bounds = batch.text(
            &fonts,
            &mut atlas,
            Vec2::new(4.0, 8.0),
            "A\tB",
            &style,
            &opts,
            1.0,
        );
        // 'A' at 0..16, tab to stop 4*16=64, 'B' at 64..80
        assert_eq!(bounds.width, 80.0);
        assert_eq!(batch.groups().len(), 1);
        assert_eq!(batch.groups()[0].quads.len(), 2);
    }

    #[test]
    fn word_wrap_and_clip_rejection_work() {
        let fonts = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(128, 512);
        let style = TextStyle {
            font: FontId(0),
            size_px: 8.0, // 8px advance, 10px line height
            color: [255, 255, 255, 255],
        };
        let opts = TextLayoutOptions {
            max_width: Some(40.0), // 5 chars per line
            wrap: Wrap::Word,
            tab_width: 4,
            clip: Some(Rect::new(0.0, 0.0, 40.0, 10.0)), // only line 0 visible
        };

        let mut batch = TextBatch::new();
        let bounds = batch.text(
            &fonts,
            &mut atlas,
            Vec2::ZERO,
            "one two three",
            &style,
            &opts,
            1.0,
        );
        // Should wrap into 3 lines ("one", "two", "three") -> height = 30
        assert_eq!(bounds.height, 30.0);
        // Only "one" (3 visible glyphs) intersects the 10px-tall clip rect.
        assert_eq!(batch.groups()[0].quads.len(), 3);
    }

    #[test]
    fn utf8_non_latin_falls_back_to_tofu_without_panicking() {
        let fonts = FontRegistry::new();
        let mut atlas = GlyphAtlas::new(128, 512);
        let style = TextStyle::default();
        let mut batch = TextBatch::new();
        let bounds = batch.text(
            &fonts,
            &mut atlas,
            Vec2::ZERO,
            "ok 日本語",
            &style,
            &TextLayoutOptions::default(),
            1.0,
        );
        assert!(bounds.width > 0.0);
        assert_eq!(batch.groups()[0].quads.len(), 5); // o, k, and 3 fallback glyphs
    }
}
