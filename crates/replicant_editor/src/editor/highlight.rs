//! Pure-Rust stateful line-by-line Rust syntax highlighter with per-line caching.
//!
//! Designed as Tier 1 highlighting (zero C dependencies, instant on every keystroke),
//! ready to be layered with `rust-analyzer` semantic tokens in Milestone 2.

use std::collections::HashMap;
use std::ops::Range;

use gpui::{FontStyle, FontWeight, HighlightStyle, Hsla, rgb};

use crate::editor::ScriptDocument;
use crate::lsp::SemanticTokenSpan;

/// Syntax token category mapped to Replicant's dark-theme palette.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    Plain,
    Keyword,
    Type,
    Macro,
    Function,
    Attribute,
    Lifetime,
    String,
    Number,
    Comment,
    DocComment,
    Punctuation,
}

/// A highlighted byte span within a single line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HighlightSpan {
    pub range: Range<usize>,
    pub kind: TokenKind,
}

/// Multi-line lexer state carried across line boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LexState {
    #[default]
    Normal,
    BlockComment {
        depth: u16,
        is_doc: bool,
    },
    RawString {
        hashes: u16,
    },
    String,
}

/// Cached per-line Rust syntax highlights for a [`ScriptDocument`].
#[derive(Debug, Default)]
pub struct RustHighlighter {
    cached_version: Option<i32>,
    line_end_states: Vec<LexState>,
    line_spans: Vec<Vec<HighlightSpan>>,
    semantic_version: Option<i32>,
    semantic_spans: HashMap<usize, Vec<HighlightSpan>>,
}

impl RustHighlighter {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Re-lexes the document if its version changed since the last sync.
    pub fn sync(&mut self, doc: &ScriptDocument) {
        if self.cached_version == Some(doc.version()) {
            return;
        }
        let line_count = doc.len_lines();
        self.line_end_states.clear();
        self.line_spans.clear();
        self.line_end_states.reserve(line_count);
        self.line_spans.reserve(line_count);

        let mut state = LexState::Normal;
        for line_idx in 0..line_count {
            let line = doc.line_str(line_idx);
            let (spans, next_state) = lex_rust_line(&line, state);
            self.line_spans.push(spans);
            self.line_end_states.push(next_state);
            state = next_state;
        }
        self.cached_version = Some(doc.version());
        if self.semantic_version != Some(doc.version()) {
            self.semantic_spans.clear();
            self.semantic_version = None;
        }
    }

    /// Overlays decoded `rust-analyzer` semantic tokens for the current document version.
    pub fn set_semantic_tokens(&mut self, doc: &ScriptDocument, tokens: &[SemanticTokenSpan]) {
        self.semantic_spans.clear();
        for tok in tokens {
            if tok.line >= doc.len_lines() || tok.len_utf16 == 0 {
                continue;
            }
            let line_str = doc.line_str(tok.line);
            let start = utf16_col_to_byte(&line_str, tok.start_utf16);
            let end = utf16_col_to_byte(&line_str, tok.start_utf16 + tok.len_utf16);
            if start < end {
                self.semantic_spans
                    .entry(tok.line)
                    .or_default()
                    .push(HighlightSpan {
                        range: start..end,
                        kind: tok.kind,
                    });
            }
        }
        for spans in self.semantic_spans.values_mut() {
            spans.sort_by_key(|s| s.range.start);
        }
        self.semantic_version = Some(doc.version());
    }

    #[must_use]
    pub fn spans_for_line(&self, line_idx: usize) -> &[HighlightSpan] {
        if self.semantic_version.is_some()
            && self.semantic_version == self.cached_version
            && let Some(sem) = self.semantic_spans.get(&line_idx)
        {
            return sem.as_slice();
        }
        self.line_spans
            .get(line_idx)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Maps a [`TokenKind`] to its GPUI [`HighlightStyle`] for Replicant's dark theme.
    #[must_use]
    pub fn style_for_kind(kind: TokenKind) -> HighlightStyle {
        let color: Hsla = match kind {
            TokenKind::Plain => rgb(0xe2e8f0).into(),
            TokenKind::Keyword => rgb(0xc084fc).into(),
            TokenKind::Type => rgb(0xfbbf24).into(),
            TokenKind::Macro => rgb(0x2dd4bf).into(),
            TokenKind::Function => rgb(0x60a5fa).into(),
            TokenKind::Attribute => rgb(0x94a3b8).into(),
            TokenKind::Lifetime => rgb(0xfb7185).into(),
            TokenKind::String => rgb(0x4ade80).into(),
            TokenKind::Number => rgb(0xfb923c).into(),
            TokenKind::Comment => rgb(0x64748b).into(),
            TokenKind::DocComment => rgb(0x7c9885).into(),
            TokenKind::Punctuation => rgb(0x94a3b8).into(),
        };
        let mut style = HighlightStyle {
            color: Some(color),
            ..Default::default()
        };
        match kind {
            TokenKind::Keyword => style.font_weight = Some(FontWeight::SEMIBOLD),
            TokenKind::Comment | TokenKind::DocComment => style.font_style = Some(FontStyle::Italic),
            _ => {}
        }
        style
    }
}

/// Lexes a single line of Rust source given the incoming [`LexState`], returning
/// non-overlapping, strictly ordered byte spans and the outgoing [`LexState`].
#[must_use]
pub fn lex_rust_line(line: &str, mut state: LexState) -> (Vec<HighlightSpan>, LexState) {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut spans = Vec::new();

    // Handle attribute line prefix (`#[` or `#![`) cleanly when in Normal state.
    if state == LexState::Normal {
        let trimmed_start = bytes.iter().take_while(|b| b.is_ascii_whitespace()).count();
        if trimmed_start < len && bytes[trimmed_start] == b'#' {
            let after = trimmed_start + 1;
            let is_attr = (after < len && bytes[after] == b'[')
                || (after + 1 < len && bytes[after] == b'!' && bytes[after + 1] == b'[');
            if is_attr {
                // Highlight the entire attribute expression on this line if closed,
                // or fall through to normal lexing for the rest.
                if let Some(close) = find_matching_bracket(bytes, trimmed_start) {
                    spans.push(HighlightSpan {
                        range: trimmed_start..(close + 1),
                        kind: TokenKind::Attribute,
                    });
                    i = close + 1;
                }
            }
        }
    }

    while i < len {
        match state {
            LexState::BlockComment { depth, is_doc } => {
                let start = i;
                let mut cur_depth = depth;
                while i < len {
                    if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                        cur_depth = cur_depth.saturating_add(1);
                        i += 2;
                    } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        cur_depth = cur_depth.saturating_sub(1);
                        i += 2;
                        if cur_depth == 0 {
                            state = LexState::Normal;
                            break;
                        }
                    } else {
                        i = next_char_boundary(line, i);
                    }
                }
                if cur_depth > 0 {
                    state = LexState::BlockComment {
                        depth: cur_depth,
                        is_doc,
                    };
                }
                spans.push(HighlightSpan {
                    range: start..i,
                    kind: if is_doc {
                        TokenKind::DocComment
                    } else {
                        TokenKind::Comment
                    },
                });
            }
            LexState::RawString { hashes } => {
                let start = i;
                let mut closed = false;
                while i < len {
                    if bytes[i] == b'"' {
                        let mut count = 0u16;
                        let mut j = i + 1;
                        while j < len && bytes[j] == b'#' && count < hashes {
                            count += 1;
                            j += 1;
                        }
                        if count == hashes {
                            i = j;
                            closed = true;
                            break;
                        }
                    }
                    i = next_char_boundary(line, i);
                }
                if closed {
                    state = LexState::Normal;
                }
                spans.push(HighlightSpan {
                    range: start..i,
                    kind: TokenKind::String,
                });
            }
            LexState::String => {
                let start = i;
                let mut closed = false;
                while i < len {
                    if bytes[i] == b'\\' {
                        i += 1;
                        if i < len {
                            i = next_char_boundary(line, i);
                        }
                    } else if bytes[i] == b'"' {
                        i += 1;
                        closed = true;
                        break;
                    } else {
                        i = next_char_boundary(line, i);
                    }
                }
                if closed {
                    state = LexState::Normal;
                }
                spans.push(HighlightSpan {
                    range: start..i,
                    kind: TokenKind::String,
                });
            }
            LexState::Normal => {
                let b = bytes[i];
                if b.is_ascii_whitespace() {
                    i += 1;
                    continue;
                }

                // Line comments: //, ///, //!
                if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
                    let is_doc = i + 2 < len
                        && ((bytes[i + 2] == b'/' && (i + 3 >= len || bytes[i + 3] != b'/'))
                            || bytes[i + 2] == b'!');
                    spans.push(HighlightSpan {
                        range: i..len,
                        kind: if is_doc {
                            TokenKind::DocComment
                        } else {
                            TokenKind::Comment
                        },
                    });
                    i = len;
                    continue;
                }

                // Block comments: /* ... */
                if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                    let is_doc = i + 2 < len
                        && ((bytes[i + 2] == b'*' && (i + 3 >= len || bytes[i + 3] != b'*' && bytes[i + 3] != b'/'))
                            || bytes[i + 2] == b'!');
                    let start = i;
                    i += 2;
                    let mut depth = 1u16;
                    while i < len && depth > 0 {
                        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                            depth = depth.saturating_add(1);
                            i += 2;
                        } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                            depth -= 1;
                            i += 2;
                        } else {
                            i = next_char_boundary(line, i);
                        }
                    }
                    if depth > 0 {
                        state = LexState::BlockComment { depth, is_doc };
                    }
                    spans.push(HighlightSpan {
                        range: start..i,
                        kind: if is_doc {
                            TokenKind::DocComment
                        } else {
                            TokenKind::Comment
                        },
                    });
                    continue;
                }

                // Raw string: r"...", r#"..."#, br#"..."#
                if let Some((prefix_end, hashes)) = match_raw_string_start(bytes, i) {
                    let start = i;
                    i = prefix_end;
                    let mut closed = false;
                    while i < len {
                        if bytes[i] == b'"' {
                            let mut count = 0u16;
                            let mut j = i + 1;
                            while j < len && bytes[j] == b'#' && count < hashes {
                                count += 1;
                                j += 1;
                            }
                            if count == hashes {
                                i = j;
                                closed = true;
                                break;
                            }
                        }
                        i = next_char_boundary(line, i);
                    }
                    if !closed {
                        state = LexState::RawString { hashes };
                    }
                    spans.push(HighlightSpan {
                        range: start..i,
                        kind: TokenKind::String,
                    });
                    continue;
                }

                // Byte string: b"..."
                if b == b'b' && i + 1 < len && bytes[i + 1] == b'"' {
                    let start = i;
                    i += 2;
                    let closed = scan_quoted_string(line, &mut i);
                    if !closed {
                        state = LexState::String;
                    }
                    spans.push(HighlightSpan {
                        range: start..i,
                        kind: TokenKind::String,
                    });
                    continue;
                }

                // Normal string: "..."
                if b == b'"' {
                    let start = i;
                    i += 1;
                    let closed = scan_quoted_string(line, &mut i);
                    if !closed {
                        state = LexState::String;
                    }
                    spans.push(HighlightSpan {
                        range: start..i,
                        kind: TokenKind::String,
                    });
                    continue;
                }

                // Char literal or lifetime: 'a, 'static, '\n', 'x'
                if b == b'\'' {
                    let start = i;
                    if let Some(end) = match_char_literal(line, i) {
                        spans.push(HighlightSpan {
                            range: start..end,
                            kind: TokenKind::String,
                        });
                        i = end;
                        continue;
                    }
                    if i + 1 < len && (bytes[i + 1].is_ascii_alphabetic() || bytes[i + 1] == b'_') {
                        i += 1;
                        while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                            i += 1;
                        }
                        spans.push(HighlightSpan {
                            range: start..i,
                            kind: TokenKind::Lifetime,
                        });
                        continue;
                    }
                    spans.push(HighlightSpan {
                        range: start..(start + 1),
                        kind: TokenKind::Punctuation,
                    });
                    i += 1;
                    continue;
                }

                // Numbers
                if b.is_ascii_digit() {
                    let start = i;
                    i = scan_number(bytes, i);
                    spans.push(HighlightSpan {
                        range: start..i,
                        kind: TokenKind::Number,
                    });
                    continue;
                }

                // Identifiers, keywords, types, macros, functions
                if b.is_ascii_alphabetic() || b == b'_' {
                    let start = i;
                    i += 1;
                    while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                        i += 1;
                    }
                    let ident = &line[start..i];
                    let kind = if is_rust_keyword(ident) {
                        TokenKind::Keyword
                    } else if is_rust_primitive_type(ident) {
                        TokenKind::Type
                    } else if i < len && bytes[i] == b'!' && (i + 1 >= len || bytes[i + 1] != b'=')
                    {
                        i += 1;
                        TokenKind::Macro
                    } else if ident.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                        TokenKind::Type
                    } else if next_non_ws_byte(bytes, i) == Some(b'(') {
                        TokenKind::Function
                    } else {
                        TokenKind::Plain
                    };
                    if kind != TokenKind::Plain {
                        spans.push(HighlightSpan {
                            range: start..i,
                            kind,
                        });
                    }
                    continue;
                }

                // Punctuation & operators
                if b.is_ascii_punctuation() {
                    let start = i;
                    i += 1;
                    spans.push(HighlightSpan {
                        range: start..i,
                        kind: TokenKind::Punctuation,
                    });
                    continue;
                }

                i = next_char_boundary(line, i);
            }
        }
    }

    (spans, state)
}

fn next_char_boundary(s: &str, idx: usize) -> usize {
    let mut next = idx + 1;
    while next < s.len() && !s.is_char_boundary(next) {
        next += 1;
    }
    next
}

/// Converts a UTF-16 code-unit column on `line` to a valid UTF-8 byte offset.
#[must_use]
pub fn utf16_col_to_byte(line: &str, col_utf16: usize) -> usize {
    let mut utf16 = 0usize;
    for (byte_idx, ch) in line.char_indices() {
        if utf16 >= col_utf16 {
            return byte_idx;
        }
        utf16 += ch.len_utf16();
    }
    line.len()
}

fn next_non_ws_byte(bytes: &[u8], mut i: usize) -> Option<u8> {
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    bytes.get(i).copied()
}

fn find_matching_bracket(bytes: &[u8], start: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_str = false;
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'[' => depth += 1,
                b']' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Some(i);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

fn match_raw_string_start(bytes: &[u8], i: usize) -> Option<(usize, u16)> {
    let mut pos = i;
    if bytes.get(pos) == Some(&b'b') {
        pos += 1;
    }
    if bytes.get(pos) != Some(&b'r') {
        return None;
    }
    pos += 1;
    let mut hashes = 0u16;
    while pos < bytes.len() && bytes[pos] == b'#' {
        hashes = hashes.saturating_add(1);
        pos += 1;
    }
    if bytes.get(pos) == Some(&b'"') {
        Some((pos + 1, hashes))
    } else {
        None
    }
}

fn scan_quoted_string(line: &str, i: &mut usize) -> bool {
    let bytes = line.as_bytes();
    let len = bytes.len();
    while *i < len {
        if bytes[*i] == b'\\' {
            *i += 1;
            if *i < len {
                *i = next_char_boundary(line, *i);
            }
        } else if bytes[*i] == b'"' {
            *i += 1;
            return true;
        } else {
            *i = next_char_boundary(line, *i);
        }
    }
    false
}

fn match_char_literal(line: &str, start: usize) -> Option<usize> {
    let bytes = line.as_bytes();
    let len = bytes.len();
    if start + 2 >= len {
        return None;
    }
    let mut i = start + 1;
    if bytes[i] == b'\\' {
        i += 1;
        while i < len && bytes[i] != b'\'' && i - start <= 10 {
            i = next_char_boundary(line, i);
        }
        if i < len && bytes[i] == b'\'' {
            return Some(i + 1);
        }
        return None;
    }
    let next = next_char_boundary(line, i);
    if next < len && bytes[next] == b'\'' {
        Some(next + 1)
    } else {
        None
    }
}

fn scan_number(bytes: &[u8], mut i: usize) -> usize {
    let len = bytes.len();
    if bytes[i] == b'0' && i + 1 < len && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O') {
        i += 2;
        while i < len && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
            i += 1;
        }
    } else {
        while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
        if i + 1 < len && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
            i += 1;
            while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
        }
        if i < len && matches!(bytes[i], b'e' | b'E') {
            i += 1;
            if i < len && matches!(bytes[i], b'+' | b'-') {
                i += 1;
            }
            while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
        }
    }
    // Optional numeric type suffix (e.g., f32, u64, usize)
    if i < len && bytes[i].is_ascii_alphabetic() {
        while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
    }
    i
}

fn is_rust_keyword(s: &str) -> bool {
    matches!(
        s,
        "as" | "async"
            | "await"
            | "break"
            | "const"
            | "continue"
            | "crate"
            | "dyn"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "pub"
            | "ref"
            | "return"
            | "self"
            | "Self"
            | "static"
            | "struct"
            | "super"
            | "trait"
            | "true"
            | "type"
            | "unsafe"
            | "use"
            | "where"
            | "while"
    )
}

fn is_rust_primitive_type(s: &str) -> bool {
    matches!(
        s,
        "bool"
            | "char"
            | "str"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "f32"
            | "f64"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexes_rust_keywords_types_macros_and_strings() {
        let line = r#"pub fn run(dt: f32) { println!("hi"); }"#;
        let (spans, state) = lex_rust_line(line, LexState::Normal);
        assert_eq!(state, LexState::Normal);
        let kinds: Vec<(&str, TokenKind)> = spans
            .iter()
            .map(|s| (&line[s.range.clone()], s.kind))
            .collect();
        assert!(kinds.contains(&("pub", TokenKind::Keyword)));
        assert!(kinds.contains(&("fn", TokenKind::Keyword)));
        assert!(kinds.contains(&("run", TokenKind::Function)));
        assert!(kinds.contains(&("f32", TokenKind::Type)));
        assert!(kinds.contains(&("println!", TokenKind::Macro)));
        assert!(kinds.contains(&("\"hi\"", TokenKind::String)));
    }

    #[test]
    fn tracks_nested_block_comments_across_lines() {
        let (_, s1) = lex_rust_line("/* outer /* inner", LexState::Normal);
        assert_eq!(
            s1,
            LexState::BlockComment {
                depth: 2,
                is_doc: false
            }
        );
        let (_, s2) = lex_rust_line("still comment */", s1);
        assert_eq!(
            s2,
            LexState::BlockComment {
                depth: 1,
                is_doc: false
            }
        );
        let (_, s3) = lex_rust_line("end */ let x = 1;", s2);
        assert_eq!(s3, LexState::Normal);
    }

    #[test]
    fn tracks_raw_strings_across_lines() {
        let (_, s1) = lex_rust_line("let s = r#\"hello", LexState::Normal);
        assert_eq!(s1, LexState::RawString { hashes: 1 });
        let (_, s2) = lex_rust_line("world\"#;", s1);
        assert_eq!(s2, LexState::Normal);
    }
}
