//! Rope-backed script document with selection, UTF-16 position conversion (LSP-ready),
//! grouped undo/redo transactions, and atomic disk persistence.

use std::ops::Range;
use std::path::{Path, PathBuf};

use ropey::Rope;

/// Zero-based line and UTF-16 code unit column (matches LSP `Position`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct TextPosition {
    pub line: usize,
    pub col_utf16: usize,
}

/// Half-open UTF-16 range `[start, end)` (matches LSP `Range`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TextRange {
    pub start: TextPosition,
    pub end: TextPosition,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EditKind {
    Insert,
    Delete,
    Other,
}

#[derive(Debug, Clone)]
struct UndoEntry {
    start_char: usize,
    removed: String,
    inserted: String,
    before_anchor: usize,
    before_head: usize,
    after_anchor: usize,
    after_head: usize,
    kind: EditKind,
}

/// Editable in-memory representation of a script source file.
pub struct ScriptDocument {
    path: PathBuf,
    rope: Rope,
    version: i32,
    dirty: bool,
    anchor: usize,
    head: usize,
    preferred_col: Option<usize>,
    undo_stack: Vec<UndoEntry>,
    redo_stack: Vec<UndoEntry>,
}

impl ScriptDocument {
    /// Opens an existing file from disk into a `ScriptDocument`.
    pub fn open(path: PathBuf) -> Result<Self, String> {
        let raw = std::fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
        Ok(Self::from_str(path, &raw))
    }

    /// Creates a document from in-memory text (normalizing CRLF to LF for uniform editing).
    #[must_use]
    pub fn from_str(path: PathBuf, text: &str) -> Self {
        let normalized = if text.contains("\r\n") {
            text.replace("\r\n", "\n")
        } else {
            text.to_owned()
        };
        Self {
            path,
            rope: Rope::from_str(&normalized),
            version: 0,
            dirty: false,
            anchor: 0,
            head: 0,
            preferred_col: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
        }
    }

    /// Reloads the document from disk, resetting dirty flag and undo history.
    pub fn reload_from_disk(&mut self) -> Result<(), String> {
        let raw = std::fs::read_to_string(&self.path)
            .map_err(|e| format!("Failed to reload '{}': {e}", self.path.display()))?;
        let normalized = if raw.contains("\r\n") {
            raw.replace("\r\n", "\n")
        } else {
            raw
        };
        self.rope = Rope::from_str(&normalized);
        self.version = self.version.saturating_add(1);
        self.dirty = false;
        let clamped = self.head.min(self.rope.len_chars());
        self.anchor = clamped;
        self.head = clamped;
        self.preferred_col = None;
        self.undo_stack.clear();
        self.redo_stack.clear();
        Ok(())
    }

    /// Atomically writes the document contents to disk and clears the dirty flag.
    pub fn save(&mut self) -> Result<(), String> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create '{}': {e}", parent.display()))?;
        }
        let tmp_ext = match self.path.extension().and_then(|e| e.to_str()) {
            Some(ext) => format!("{ext}.tmp"),
            None => "tmp".to_string(),
        };
        let tmp_path = self.path.with_extension(tmp_ext);
        let content = self.text();
        std::fs::write(&tmp_path, content.as_bytes())
            .map_err(|e| format!("Failed to write '{}': {e}", tmp_path.display()))?;
        if let Err(err) = std::fs::rename(&tmp_path, &self.path) {
            // On Windows, fallback to direct overwrite if rename fails due to existing target.
            let write_res = std::fs::write(&self.path, content.as_bytes());
            let _ = std::fs::remove_file(&tmp_path);
            write_res.map_err(|e| {
                format!(
                    "Failed to save '{}' (rename: {err}, write: {e})",
                    self.path.display()
                )
            })?;
        }
        self.dirty = false;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Updates the document's backing file path (e.g. after renaming the script file on disk).
    pub fn set_path(&mut self, path: PathBuf) {
        self.path = path;
    }

    #[must_use]
    pub fn file_name(&self) -> String {
        self.path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.path.to_string_lossy().into_owned())
    }

    #[inline]
    #[must_use]
    pub const fn version(&self) -> i32 {
        self.version
    }

    #[inline]
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    #[inline]
    #[must_use]
    pub fn len_chars(&self) -> usize {
        self.rope.len_chars()
    }

    #[inline]
    #[must_use]
    pub fn len_lines(&self) -> usize {
        self.rope.len_lines().max(1)
    }

    #[must_use]
    pub fn text(&self) -> String {
        self.rope.to_string()
    }

    /// Returns the text of `line_idx` without any trailing `\n` or `\r\n`.
    #[must_use]
    pub fn line_str(&self, line_idx: usize) -> String {
        if line_idx >= self.rope.len_lines() {
            return String::new();
        }
        let mut s = self.rope.line(line_idx).to_string();
        if s.ends_with('\n') {
            s.pop();
        }
        if s.ends_with('\r') {
            s.pop();
        }
        s
    }

    /// Returns the char-index range of `line_idx` excluding any trailing newline.
    #[must_use]
    pub fn line_char_range(&self, line_idx: usize) -> Range<usize> {
        if line_idx >= self.rope.len_lines() {
            let end = self.rope.len_chars();
            return end..end;
        }
        let start = self.rope.line_to_char(line_idx);
        let slice = self.rope.line(line_idx);
        let mut len = slice.len_chars();
        if len > 0 && slice.char(len - 1) == '\n' {
            len -= 1;
        }
        if len > 0 && slice.char(len - 1) == '\r' {
            len -= 1;
        }
        start..(start + len)
    }

    #[inline]
    #[must_use]
    pub const fn cursor_char(&self) -> usize {
        self.head
    }

    #[inline]
    #[must_use]
    pub const fn anchor_char(&self) -> usize {
        self.anchor
    }

    #[must_use]
    pub fn selection_char_range(&self) -> Option<Range<usize>> {
        if self.anchor == self.head {
            None
        } else {
            Some(self.anchor.min(self.head)..self.anchor.max(self.head))
        }
    }

    #[must_use]
    pub fn selected_text(&self) -> Option<String> {
        let range = self.selection_char_range()?;
        Some(self.rope.slice(range).to_string())
    }

    /// Returns `(line_idx, char_col)` for the current cursor head (0-based).
    #[must_use]
    pub fn cursor_line_col(&self) -> (usize, usize) {
        self.char_to_line_col(self.head)
    }

    /// Converts a char index in the rope to `(line_idx, char_col)`.
    #[must_use]
    pub fn char_to_line_col(&self, char_idx: usize) -> (usize, usize) {
        let clamped = char_idx.min(self.rope.len_chars());
        let line = self.rope.char_to_line(clamped);
        let line_start = self.rope.line_to_char(line);
        (line, clamped.saturating_sub(line_start))
    }

    /// Converts `(line_idx, char_col)` to a clamped char index on that line.
    #[must_use]
    pub fn line_col_to_char(&self, line_idx: usize, col: usize) -> usize {
        let line = line_idx.min(self.len_lines().saturating_sub(1));
        let range = self.line_char_range(line);
        (range.start + col).min(range.end)
    }

    /// Converts a char index to an LSP-compatible UTF-16 `TextPosition`.
    #[must_use]
    pub fn char_to_lsp_position(&self, char_idx: usize) -> TextPosition {
        let clamped = char_idx.min(self.rope.len_chars());
        let line = self.rope.char_to_line(clamped);
        let line_start = self.rope.line_to_char(line);
        let col_utf16: usize = self
            .rope
            .slice(line_start..clamped)
            .chars()
            .map(char::len_utf16)
            .sum();
        TextPosition { line, col_utf16 }
    }

    /// Converts an LSP UTF-16 `TextPosition` to a clamped char index in the rope.
    #[must_use]
    pub fn lsp_position_to_char(&self, pos: TextPosition) -> usize {
        let line = pos.line.min(self.len_lines().saturating_sub(1));
        let range = self.line_char_range(line);
        let mut utf16 = 0usize;
        let mut offset = 0usize;
        for ch in self.rope.slice(range.clone()).chars() {
            if utf16 >= pos.col_utf16 {
                break;
            }
            utf16 += ch.len_utf16();
            offset += 1;
        }
        (range.start + offset).min(range.end)
    }

    // -------------------------------------------------------------------------
    // Cursor Movement & Selection
    // -------------------------------------------------------------------------

    pub fn set_cursor(&mut self, char_idx: usize, extend_selection: bool) {
        let clamped = char_idx.min(self.rope.len_chars());
        self.head = clamped;
        if !extend_selection {
            self.anchor = clamped;
        }
        self.preferred_col = None;
    }

    pub fn select_all(&mut self) {
        self.anchor = 0;
        self.head = self.rope.len_chars();
        self.preferred_col = None;
    }

    pub fn select_word_at(&mut self, char_idx: usize) {
        let ix = char_idx.min(self.rope.len_chars());
        let len = self.rope.len_chars();
        let is_word = |c: char| c.is_alphanumeric() || c == '_';
        let mut start = ix;
        while start > 0 && is_word(self.rope.char(start - 1)) {
            start -= 1;
        }
        let mut end = ix;
        while end < len && is_word(self.rope.char(end)) {
            end += 1;
        }
        if start == end && ix < len {
            end = (ix + 1).min(len);
        }
        self.anchor = start;
        self.head = end;
        self.preferred_col = None;
    }

    pub fn select_line_at(&mut self, char_idx: usize) {
        let (line, _) = self.char_to_line_col(char_idx);
        let range = self.line_char_range(line);
        self.anchor = range.start;
        self.head = range.end;
        self.preferred_col = None;
    }

    pub fn move_left(&mut self, by_word: bool, extend: bool) {
        if !extend && let Some(sel) = self.selection_char_range() {
            self.set_cursor(sel.start, false);
            return;
        }
        let target = if by_word {
            self.prev_word_boundary(self.head)
        } else {
            self.head.saturating_sub(1)
        };
        self.set_cursor(target, extend);
    }

    pub fn move_right(&mut self, by_word: bool, extend: bool) {
        if !extend && let Some(sel) = self.selection_char_range() {
            self.set_cursor(sel.end, false);
            return;
        }
        let len = self.rope.len_chars();
        let target = if by_word {
            self.next_word_boundary(self.head)
        } else {
            (self.head + 1).min(len)
        };
        self.set_cursor(target, extend);
    }

    pub fn move_up(&mut self, extend: bool) {
        let (line, col) = self.cursor_line_col();
        let pref = self.preferred_col.unwrap_or(col);
        if line == 0 {
            self.set_cursor(0, extend);
        } else {
            let target = self.line_col_to_char(line - 1, pref);
            self.head = target;
            if !extend {
                self.anchor = target;
            }
            self.preferred_col = Some(pref);
        }
    }

    pub fn move_down(&mut self, extend: bool) {
        let (line, col) = self.cursor_line_col();
        let pref = self.preferred_col.unwrap_or(col);
        if line + 1 >= self.len_lines() {
            self.set_cursor(self.rope.len_chars(), extend);
        } else {
            let target = self.line_col_to_char(line + 1, pref);
            self.head = target;
            if !extend {
                self.anchor = target;
            }
            self.preferred_col = Some(pref);
        }
    }

    pub fn move_page(&mut self, delta_lines: isize, extend: bool) {
        let (line, col) = self.cursor_line_col();
        let pref = self.preferred_col.unwrap_or(col);
        let max_line = self.len_lines().saturating_sub(1);
        let target_line = if delta_lines < 0 {
            line.saturating_sub(delta_lines.unsigned_abs())
        } else {
            (line + delta_lines as usize).min(max_line)
        };
        let target = self.line_col_to_char(target_line, pref);
        self.head = target;
        if !extend {
            self.anchor = target;
        }
        self.preferred_col = Some(pref);
    }

    /// Smart Home: toggles between first non-whitespace column and column 0.
    pub fn move_line_start(&mut self, extend: bool) {
        let (line, col) = self.cursor_line_col();
        let text = self.line_str(line);
        let first_non_ws = text
            .chars()
            .position(|c| !c.is_whitespace())
            .unwrap_or(0);
        let target_col = if col == first_non_ws { 0 } else { first_non_ws };
        let target = self.line_col_to_char(line, target_col);
        self.set_cursor(target, extend);
    }

    pub fn move_line_end(&mut self, extend: bool) {
        let (line, _) = self.cursor_line_col();
        let range = self.line_char_range(line);
        self.set_cursor(range.end, extend);
    }

    fn prev_word_boundary(&self, from: usize) -> usize {
        let mut ix = from;
        let is_word = |c: char| c.is_alphanumeric() || c == '_';
        while ix > 0 && self.rope.char(ix - 1).is_whitespace() {
            ix -= 1;
        }
        if ix == 0 {
            return 0;
        }
        if is_word(self.rope.char(ix - 1)) {
            while ix > 0 && is_word(self.rope.char(ix - 1)) {
                ix -= 1;
            }
        } else {
            while ix > 0
                && !is_word(self.rope.char(ix - 1))
                && !self.rope.char(ix - 1).is_whitespace()
            {
                ix -= 1;
            }
        }
        ix
    }

    fn next_word_boundary(&self, from: usize) -> usize {
        let len = self.rope.len_chars();
        let mut ix = from;
        let is_word = |c: char| c.is_alphanumeric() || c == '_';
        while ix < len && self.rope.char(ix).is_whitespace() {
            ix += 1;
        }
        if ix >= len {
            return len;
        }
        if is_word(self.rope.char(ix)) {
            while ix < len && is_word(self.rope.char(ix)) {
                ix += 1;
            }
        } else {
            while ix < len
                && !is_word(self.rope.char(ix))
                && !self.rope.char(ix).is_whitespace()
            {
                ix += 1;
            }
        }
        ix
    }

    // -------------------------------------------------------------------------
    // Editing & Undo/Redo
    // -------------------------------------------------------------------------

    pub fn insert_str(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let normalized = if text.contains("\r\n") {
            text.replace("\r\n", "\n")
        } else {
            text.to_owned()
        };
        let range = self
            .selection_char_range()
            .unwrap_or(self.head..self.head);
        let kind = if range.is_empty() && normalized.chars().count() == 1 && normalized != "\n" {
            EditKind::Insert
        } else {
            EditKind::Other
        };
        self.apply_edit(range, &normalized, kind);
    }

    /// Replaces an explicit char-index range with `replacement` as a single undoable edit.
    pub fn replace_char_range(&mut self, range: Range<usize>, replacement: &str) {
        let normalized = if replacement.contains("\r\n") {
            replacement.replace("\r\n", "\n")
        } else {
            replacement.to_owned()
        };
        self.apply_edit(range, &normalized, EditKind::Other);
    }

    /// Replaces the document with `formatted` as a single minimal undoable edit while
    /// preserving the cursor's `(line, col)` clamped to the formatted buffer.
    ///
    /// Returns `false` (without bumping `version`, marking `dirty`, or pushing an undo
    /// entry) when the normalized text is already identical to the current buffer.
    pub fn replace_full_text_preserving_cursor(&mut self, formatted: &str) -> bool {
        let normalized = if formatted.contains("\r\n") {
            formatted.replace("\r\n", "\n")
        } else {
            formatted.to_owned()
        };
        let old = self.text();
        if old == normalized {
            return false;
        }

        let (prev_line, prev_col) = self.cursor_line_col();
        let old_chars: Vec<char> = old.chars().collect();
        let new_chars: Vec<char> = normalized.chars().collect();

        let mut prefix = 0usize;
        let min_len = old_chars.len().min(new_chars.len());
        while prefix < min_len && old_chars[prefix] == new_chars[prefix] {
            prefix += 1;
        }

        let mut suffix = 0usize;
        while suffix < (old_chars.len() - prefix)
            && suffix < (new_chars.len() - prefix)
            && old_chars[old_chars.len() - 1 - suffix] == new_chars[new_chars.len() - 1 - suffix]
        {
            suffix += 1;
        }

        let replace_end = old_chars.len() - suffix;
        let inserted: String = new_chars[prefix..(new_chars.len() - suffix)]
            .iter()
            .collect();

        self.apply_edit(prefix..replace_end, &inserted, EditKind::Other);

        let restored = self.line_col_to_char(prev_line, prev_col);
        self.anchor = restored;
        self.head = restored;
        if let Some(last) = self.undo_stack.last_mut() {
            last.after_anchor = restored;
            last.after_head = restored;
        }
        true
    }

    /// Inserts a newline and preserves (or increases after `{`/`(`/``[``) indentation.
    pub fn insert_newline_auto_indent(&mut self) {
        let (line, col) = self.cursor_line_col();
        let line_text = self.line_str(line);
        let indent: String = line_text
            .chars()
            .take_while(|c| *c == ' ' || *c == '\t')
            .collect();
        let prefix: String = line_text.chars().take(col).collect();
        let trimmed = prefix.trim_end();
        let extra = if trimmed.ends_with('{') || trimmed.ends_with('(') || trimmed.ends_with('[') {
            "    "
        } else {
            ""
        };
        let insert = format!("\n{indent}{extra}");
        let range = self
            .selection_char_range()
            .unwrap_or(self.head..self.head);
        self.apply_edit(range, &insert, EditKind::Other);
    }

    /// Inserts 4 spaces at cursor, or indents all selected lines if selection spans multiple lines.
    pub fn indent_or_tab(&mut self) {
        if let Some(sel) = self.selection_char_range() {
            let (start_line, _) = self.char_to_line_col(sel.start);
            let (end_line, _) = self.char_to_line_col(sel.end);
            if start_line != end_line {
                let block_start = self.rope.line_to_char(start_line);
                let block_end = self.line_char_range(end_line).end;
                let mut replacement = String::new();
                for l in start_line..=end_line {
                    if l > start_line {
                        replacement.push('\n');
                    }
                    replacement.push_str("    ");
                    replacement.push_str(&self.line_str(l));
                }
                self.apply_edit(block_start..block_end, &replacement, EditKind::Other);
                self.anchor = block_start;
                self.head = block_start + replacement.chars().count();
                return;
            }
        }
        self.insert_str("    ");
    }

    /// Removes up to 4 leading spaces from the current line or all selected lines.
    pub fn unindent(&mut self) {
        let (start_line, end_line) = if let Some(sel) = self.selection_char_range() {
            let (sl, _) = self.char_to_line_col(sel.start);
            let (el, _) = self.char_to_line_col(sel.end);
            (sl, el)
        } else {
            let (l, _) = self.cursor_line_col();
            (l, l)
        };
        let block_start = self.rope.line_to_char(start_line);
        let block_end = self.line_char_range(end_line).end;
        let mut replacement = String::new();
        let mut changed = false;
        for l in start_line..=end_line {
            if l > start_line {
                replacement.push('\n');
            }
            let text = self.line_str(l);
            let strip = text
                .chars()
                .take(4)
                .take_while(|c| *c == ' ')
                .count();
            if strip > 0 {
                changed = true;
                replacement.push_str(&text[strip..]);
            } else if let Some(rest) = text.strip_prefix('\t') {
                changed = true;
                replacement.push_str(rest);
            } else {
                replacement.push_str(&text);
            }
        }
        if changed {
            self.apply_edit(block_start..block_end, &replacement, EditKind::Other);
        }
    }

    pub fn backspace(&mut self) {
        if let Some(sel) = self.selection_char_range() {
            self.apply_edit(sel, "", EditKind::Other);
            return;
        }
        if self.head == 0 {
            return;
        }
        let range = (self.head - 1)..self.head;
        self.apply_edit(range, "", EditKind::Delete);
    }

    pub fn delete_forward(&mut self) {
        if let Some(sel) = self.selection_char_range() {
            self.apply_edit(sel, "", EditKind::Other);
            return;
        }
        if self.head >= self.rope.len_chars() {
            return;
        }
        let range = self.head..(self.head + 1);
        self.apply_edit(range, "", EditKind::Delete);
    }

    pub fn undo(&mut self) -> bool {
        let Some(entry) = self.undo_stack.pop() else {
            return false;
        };
        let inserted_len = entry.inserted.chars().count();
        if inserted_len > 0 {
            self.rope
                .remove(entry.start_char..(entry.start_char + inserted_len));
        }
        if !entry.removed.is_empty() {
            self.rope.insert(entry.start_char, &entry.removed);
        }
        self.anchor = entry.before_anchor.min(self.rope.len_chars());
        self.head = entry.before_head.min(self.rope.len_chars());
        self.preferred_col = None;
        self.version = self.version.saturating_add(1);
        self.dirty = true;
        self.redo_stack.push(entry);
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(entry) = self.redo_stack.pop() else {
            return false;
        };
        let removed_len = entry.removed.chars().count();
        if removed_len > 0 {
            self.rope
                .remove(entry.start_char..(entry.start_char + removed_len));
        }
        if !entry.inserted.is_empty() {
            self.rope.insert(entry.start_char, &entry.inserted);
        }
        self.anchor = entry.after_anchor.min(self.rope.len_chars());
        self.head = entry.after_head.min(self.rope.len_chars());
        self.preferred_col = None;
        self.version = self.version.saturating_add(1);
        self.dirty = true;
        self.undo_stack.push(entry);
        true
    }

    fn apply_edit(&mut self, range: Range<usize>, replacement: &str, kind: EditKind) {
        let start = range.start.min(self.rope.len_chars());
        let end = range.end.min(self.rope.len_chars());
        let before_anchor = self.anchor;
        let before_head = self.head;
        let removed = self.rope.slice(start..end).to_string();

        if start < end {
            self.rope.remove(start..end);
        }
        if !replacement.is_empty() {
            self.rope.insert(start, replacement);
        }

        let after_pos = start + replacement.chars().count();
        self.anchor = after_pos;
        self.head = after_pos;
        self.preferred_col = None;
        self.version = self.version.saturating_add(1);
        self.dirty = true;
        self.redo_stack.clear();

        // Coalesce consecutive single-char inserts (non-whitespace boundaries) or backspaces.
        if let Some(last) = self.undo_stack.last_mut() {
            if kind == EditKind::Insert
                && last.kind == EditKind::Insert
                && last.removed.is_empty()
                && removed.is_empty()
                && last.after_head == start
                && !replacement.chars().all(char::is_whitespace)
            {
                last.inserted.push_str(replacement);
                last.after_anchor = after_pos;
                last.after_head = after_pos;
                return;
            }
            if kind == EditKind::Delete
                && last.kind == EditKind::Delete
                && last.inserted.is_empty()
                && replacement.is_empty()
                && end == last.start_char
                && !removed.contains('\n')
            {
                last.start_char = start;
                last.removed.insert_str(0, &removed);
                last.after_anchor = after_pos;
                last.after_head = after_pos;
                return;
            }
        }

        self.undo_stack.push(UndoEntry {
            start_char: start,
            removed,
            inserted: replacement.to_owned(),
            before_anchor,
            before_head,
            after_anchor: after_pos,
            after_head: after_pos,
            kind,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_undo_redo_roundtrip() {
        let mut doc = ScriptDocument::from_str(PathBuf::from("test.rs"), "fn main() {}");
        doc.set_cursor(11, false);
        doc.insert_str("let x = 1;");
        assert_eq!(doc.text(), "fn main() {let x = 1;}");
        assert!(doc.is_dirty());

        assert!(doc.undo());
        assert_eq!(doc.text(), "fn main() {}");
        assert!(doc.redo());
        assert_eq!(doc.text(), "fn main() {let x = 1;}");
    }

    #[test]
    fn utf16_lsp_position_conversion_handles_multibyte_chars() {
        // '🦀' is 1 char, 4 UTF-8 bytes, 2 UTF-16 code units.
        let doc = ScriptDocument::from_str(PathBuf::from("emoji.rs"), "let s = \"🦀a\";\nlet y = 2;");
        // Index of 'a' is char 10: l(0)e(1)t(2) (3)s(4) (5)=(6) (7)"(8)🦀(9)a(10)
        let pos = doc.char_to_lsp_position(10);
        assert_eq!(pos, TextPosition { line: 0, col_utf16: 11 });
        assert_eq!(doc.lsp_position_to_char(pos), 10);

        let pos2 = doc.char_to_lsp_position(14); // start of line 1 ('l')
        assert_eq!(pos2, TextPosition { line: 1, col_utf16: 0 });
        assert_eq!(doc.lsp_position_to_char(pos2), 14);
    }

    #[test]
    fn auto_indent_increases_after_open_brace() {
        let mut doc = ScriptDocument::from_str(PathBuf::from("a.rs"), "    fn foo() {");
        doc.set_cursor(doc.len_chars(), false);
        doc.insert_newline_auto_indent();
        assert_eq!(doc.text(), "    fn foo() {\n        ");
    }

    #[test]
    fn replace_full_text_is_noop_when_unchanged() {
        let mut doc = ScriptDocument::from_str(PathBuf::from("a.rs"), "fn main() {}\n");
        let v0 = doc.version();
        assert!(!doc.replace_full_text_preserving_cursor("fn main() {}\r\n"));
        assert!(!doc.is_dirty());
        assert_eq!(doc.version(), v0);
        assert!(!doc.undo());
    }

    #[test]
    fn replace_full_text_single_undo_and_preserves_cursor() {
        let mut doc = ScriptDocument::from_str(
            PathBuf::from("a.rs"),
            "fn main(){\nlet   x=1;\n}\n",
        );
        // Place cursor on line 1, col 4
        let pos = doc.line_col_to_char(1, 4);
        doc.set_cursor(pos, false);

        let formatted = "fn main() {\n    let x = 1;\n}\n";
        assert!(doc.replace_full_text_preserving_cursor(formatted));
        assert_eq!(doc.text(), formatted);
        assert!(doc.is_dirty());
        assert_eq!(doc.cursor_line_col(), (1, 4));

        // Single undo reverts the entire format and restores original cursor.
        assert!(doc.undo());
        assert_eq!(doc.text(), "fn main(){\nlet   x=1;\n}\n");
        assert_eq!(doc.cursor_line_col(), (1, 4));
        assert!(!doc.undo());

        // Redo restores formatted text and preserved cursor.
        assert!(doc.redo());
        assert_eq!(doc.text(), formatted);
        assert_eq!(doc.cursor_line_col(), (1, 4));
    }
}
