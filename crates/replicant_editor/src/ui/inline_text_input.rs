//! Reusable single-line inline text input state with keyboard and mouse cursor navigation
//! and selection support, backed by GPUI `StyledText` + `TextLayout`.

use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;

use gpui::{HighlightStyle, Hsla, KeyDownEvent, Pixels, Point, StyledText, TextLayout, rgb, rgba};

/// Outcome of handling a key event in [`InlineTextInput`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InlineInputAction {
    /// Key was ignored or only moved the cursor / selection.
    None,
    /// Text buffer changed (typing, paste, backspace, delete, cut).
    Changed,
    /// User pressed Enter to confirm.
    Commit,
    /// User pressed Escape to cancel.
    Cancel,
}

/// Editable single-line text state supporting keyboard and mouse cursor placement and selection.
pub struct InlineTextInput {
    text: String,
    cursor: usize,
    anchor: usize,
    layout: Rc<RefCell<Option<TextLayout>>>,
}

impl InlineTextInput {
    /// Creates an inline text input initialized with `text`, placing the cursor at the end.
    #[must_use]
    pub fn new(text: String) -> Self {
        let end = text.chars().count();
        Self {
            text,
            cursor: end,
            anchor: end,
            layout: Rc::new(RefCell::new(None)),
        }
    }

    /// Creates an inline text input for a filename, placing the cursor right before the extension
    /// (including compound `.rscene.ron` extensions, or at the end if there is no extension).
    #[must_use]
    pub fn for_filename(text: String) -> Self {
        let lower = text.to_ascii_lowercase();
        let dot_byte = if lower.ends_with(".rscene.ron") {
            Some(text.len() - ".rscene.ron".len())
        } else {
            text.rfind('.')
        };
        let cursor = match dot_byte {
            Some(dot_byte) if dot_byte > 0 => text[..dot_byte].chars().count(),
            _ => text.chars().count(),
        };
        Self {
            text,
            cursor,
            anchor: cursor,
            layout: Rc::new(RefCell::new(None)),
        }
    }

    #[inline]
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    #[inline]
    #[must_use]
    pub const fn cursor(&self) -> usize {
        self.cursor
    }

    #[must_use]
    pub fn len_chars(&self) -> usize {
        self.text.chars().count()
    }

    #[must_use]
    pub fn selection_range(&self) -> Option<Range<usize>> {
        if self.anchor == self.cursor {
            None
        } else {
            Some(self.anchor.min(self.cursor)..self.anchor.max(self.cursor))
        }
    }

    #[must_use]
    pub fn selected_text(&self) -> Option<String> {
        let range = self.selection_range()?;
        let sb = char_to_byte(&self.text, range.start);
        let eb = char_to_byte(&self.text, range.end);
        Some(self.text[sb..eb].to_string())
    }

    /// Positions the cursor from a mouse event using the last rendered `TextLayout`.
    pub fn set_cursor_from_mouse(&mut self, position: Point<Pixels>, extend_selection: bool) {
        let Some(layout) = self.layout.borrow().clone() else {
            return;
        };
        let raw_byte = match layout.index_for_position(position) {
            Ok(ix) | Err(ix) => ix,
        };
        let clamped_byte = clamp_char_boundary(&self.text, raw_byte.min(self.text.len()));
        let col_chars = self.text[..clamped_byte].chars().count();
        self.set_cursor(col_chars, extend_selection);
    }

    pub fn set_cursor(&mut self, char_idx: usize, extend_selection: bool) {
        let clamped = char_idx.min(self.len_chars());
        self.cursor = clamped;
        if !extend_selection {
            self.anchor = clamped;
        }
    }

    pub fn select_all(&mut self) {
        self.anchor = 0;
        self.cursor = self.len_chars();
    }

    pub fn set_text(&mut self, text: String) {
        let end = text.chars().count();
        self.text = text;
        self.cursor = end;
        self.anchor = end;
    }

    /// Deletes the active selection if any, returning `true` if text was removed.
    pub fn delete_selection(&mut self) -> bool {
        let Some(range) = self.selection_range() else {
            return false;
        };
        let sb = char_to_byte(&self.text, range.start);
        let eb = char_to_byte(&self.text, range.end);
        self.text.replace_range(sb..eb, "");
        self.cursor = range.start;
        self.anchor = range.start;
        true
    }

    /// Inserts `s` (stripping control characters) at the current cursor, replacing any selection.
    pub fn insert_str(&mut self, s: &str) -> bool {
        let filtered: String = s.chars().filter(|c| !c.is_control()).collect();
        if filtered.is_empty() {
            return false;
        }
        self.delete_selection();
        let b = char_to_byte(&self.text, self.cursor);
        self.text.insert_str(b, &filtered);
        self.cursor += filtered.chars().count();
        self.anchor = self.cursor;
        true
    }

    /// Handles a key down event, returning the resulting [`InlineInputAction`] and optional text
    /// to write to the clipboard (for `Ctrl+C` / `Ctrl+X`).
    pub fn handle_key_down(
        &mut self,
        event: &KeyDownEvent,
        clipboard_read: Option<String>,
    ) -> (InlineInputAction, Option<String>) {
        let ks = &event.keystroke;
        let ctrl_or_cmd = ks.modifiers.control || ks.modifiers.platform;
        let shift = ks.modifiers.shift;

        if ctrl_or_cmd && !ks.modifiers.alt {
            match ks.key.as_str() {
                "a" => {
                    self.anchor = 0;
                    self.cursor = self.len_chars();
                    return (InlineInputAction::None, None);
                }
                "c" => {
                    return (InlineInputAction::None, self.selected_text());
                }
                "x" => {
                    let copied = self.selected_text();
                    let changed = self.delete_selection();
                    return (
                        if changed {
                            InlineInputAction::Changed
                        } else {
                            InlineInputAction::None
                        },
                        copied,
                    );
                }
                "v" => {
                    if let Some(txt) = clipboard_read
                        && self.insert_str(&txt)
                    {
                        return (InlineInputAction::Changed, None);
                    }
                    return (InlineInputAction::None, None);
                }
                "left" => {
                    let target = self.prev_word_boundary();
                    self.set_cursor(target, shift);
                    return (InlineInputAction::None, None);
                }
                "right" => {
                    let target = self.next_word_boundary();
                    self.set_cursor(target, shift);
                    return (InlineInputAction::None, None);
                }
                _ => return (InlineInputAction::None, None),
            }
        }

        if ks.modifiers.alt {
            return (InlineInputAction::None, None);
        }

        match ks.key.as_str() {
            "enter" => (InlineInputAction::Commit, None),
            "escape" => (InlineInputAction::Cancel, None),
            "left" => {
                if !shift && let Some(range) = self.selection_range() {
                    self.set_cursor(range.start, false);
                } else {
                    self.set_cursor(self.cursor.saturating_sub(1), shift);
                }
                (InlineInputAction::None, None)
            }
            "right" => {
                if !shift && let Some(range) = self.selection_range() {
                    self.set_cursor(range.end, false);
                } else {
                    self.set_cursor(self.cursor.saturating_add(1), shift);
                }
                (InlineInputAction::None, None)
            }
            "home" => {
                self.set_cursor(0, shift);
                (InlineInputAction::None, None)
            }
            "end" => {
                self.set_cursor(self.len_chars(), shift);
                (InlineInputAction::None, None)
            }
            "backspace" => {
                if self.delete_selection() {
                    return (InlineInputAction::Changed, None);
                }
                if self.cursor > 0 {
                    let end_b = char_to_byte(&self.text, self.cursor);
                    let start_b = char_to_byte(&self.text, self.cursor - 1);
                    self.text.replace_range(start_b..end_b, "");
                    self.cursor -= 1;
                    self.anchor = self.cursor;
                    return (InlineInputAction::Changed, None);
                }
                (InlineInputAction::None, None)
            }
            "delete" => {
                if self.delete_selection() {
                    return (InlineInputAction::Changed, None);
                }
                let len = self.len_chars();
                if self.cursor < len {
                    let start_b = char_to_byte(&self.text, self.cursor);
                    let end_b = char_to_byte(&self.text, self.cursor + 1);
                    self.text.replace_range(start_b..end_b, "");
                    return (InlineInputAction::Changed, None);
                }
                (InlineInputAction::None, None)
            }
            _ => {
                if let Some(ch) = &ks.key_char {
                    if self.insert_str(ch) {
                        return (InlineInputAction::Changed, None);
                    }
                } else if ks.key.len() == 1 && self.insert_str(&ks.key) {
                    return (InlineInputAction::Changed, None);
                }
                (InlineInputAction::None, None)
            }
        }
    }

    /// Builds a GPUI `StyledText` with selection and block caret highlights, caching its layout
    /// so subsequent mouse clicks can map pixel coordinates to char positions.
    pub fn styled_text(&self) -> StyledText {
        self.styled_text_focused(true)
    }

    /// Builds a GPUI `StyledText`, rendering the caret and selection only when `is_focused` is true.
    pub fn styled_text_focused(&self, is_focused: bool) -> StyledText {
        let mut display = self.text.clone();
        display.push(' ');

        if !is_focused {
            let styled = StyledText::new(display);
            *self.layout.borrow_mut() = Some(styled.layout().clone());
            return styled;
        }

        let sel_bg: Hsla = rgba(0x3b82f655).into();
        let caret_bg: Hsla = rgba(0x60a5faaa).into();
        let caret_fg: Hsla = rgb(0x0f172a).into();

        let sel_bytes = self.selection_range().map(|r| {
            let sb = char_to_byte(&self.text, r.start);
            let eb = char_to_byte(&self.text, r.end);
            sb..eb
        });

        let caret_start = char_to_byte(&self.text, self.cursor);
        let caret_end = next_char_boundary(&display, caret_start);
        let caret_bytes = caret_start..caret_end;

        let mut cuts = vec![0, display.len(), caret_bytes.start, caret_bytes.end];
        if let Some(sel) = &sel_bytes {
            cuts.push(sel.start);
            cuts.push(sel.end);
        }
        cuts.sort_unstable();
        cuts.dedup();

        let mut highlights = Vec::new();
        for pair in cuts.windows(2) {
            let s = pair[0];
            let e = pair[1];
            if s >= e {
                continue;
            }
            let in_sel = sel_bytes.as_ref().is_some_and(|r| r.start <= s && e <= r.end);
            let in_caret = caret_bytes.start <= s && e <= caret_bytes.end;
            let mut style = HighlightStyle::default();
            if in_sel {
                style.background_color = Some(sel_bg);
            }
            if in_caret {
                style.background_color = Some(caret_bg);
                style.color = Some(caret_fg);
            }
            if style != HighlightStyle::default() {
                highlights.push((s..e, style));
            }
        }

        let styled = StyledText::new(display).with_highlights(highlights);
        *self.layout.borrow_mut() = Some(styled.layout().clone());
        styled
    }

    fn prev_word_boundary(&self) -> usize {
        let chars: Vec<char> = self.text.chars().collect();
        let mut i = self.cursor.min(chars.len());
        while i > 0 && !is_word_char(chars[i - 1]) {
            i -= 1;
        }
        while i > 0 && is_word_char(chars[i - 1]) {
            i -= 1;
        }
        i
    }

    fn next_word_boundary(&self) -> usize {
        let chars: Vec<char> = self.text.chars().collect();
        let mut i = self.cursor.min(chars.len());
        while i < chars.len() && is_word_char(chars[i]) {
            i += 1;
        }
        while i < chars.len() && !is_word_char(chars[i]) {
            i += 1;
        }
        i
    }
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn char_to_byte(text: &str, char_idx: usize) -> usize {
    text.char_indices()
        .nth(char_idx)
        .map_or(text.len(), |(byte_idx, _)| byte_idx)
}

fn clamp_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn next_char_boundary(text: &str, byte_idx: usize) -> usize {
    if byte_idx >= text.len() {
        return text.len();
    }
    let mut next = byte_idx + 1;
    while next < text.len() && !text.is_char_boundary(next) {
        next += 1;
    }
    next
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn for_filename_places_cursor_before_extension() {
        let inp = InlineTextInput::for_filename("enemy.rs".to_string());
        assert_eq!(inp.cursor(), 5);
        let scene = InlineTextInput::for_filename("level_1.rscene.ron".to_string());
        assert_eq!(scene.cursor(), 7);
        let no_ext = InlineTextInput::for_filename("makefile".to_string());
        assert_eq!(no_ext.cursor(), 8);
    }

    #[test]
    fn edit_in_middle_inserts_and_deletes_at_cursor() {
        let mut inp = InlineTextInput::for_filename("enemy.rs".to_string());
        inp.set_cursor(2, false);
        assert!(inp.insert_str("X"));
        assert_eq!(inp.text(), "enXemy.rs");
        assert_eq!(inp.cursor(), 3);

        // Delete removes char at cursor ('e').
        let start_b = char_to_byte(inp.text(), inp.cursor());
        let end_b = char_to_byte(inp.text(), inp.cursor() + 1);
        inp.text.replace_range(start_b..end_b, "");
        assert_eq!(inp.text(), "enXmy.rs");

        // Selection replacement.
        inp.set_cursor(0, false);
        inp.set_cursor(3, true);
        assert_eq!(inp.selected_text().as_deref(), Some("enX"));
        assert!(inp.insert_str("bo"));
        assert_eq!(inp.text(), "bomy.rs");
        assert_eq!(inp.cursor(), 2);
    }
}
