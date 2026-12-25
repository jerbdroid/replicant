//! Code completion filtering, LSP snippet placeholder expansion, and text-edit
//! application (including `additionalTextEdits` for `rust-analyzer` auto-imports).

use crate::editor::ScriptDocument;
use crate::lsp::LspCompletionItem;

/// Filters and ranks `items` against `prefix`, returning indices into `items`
/// ordered by match quality (exact prefix > case-insensitive prefix > subsequence)
/// and then by LSP `sort_text`.
#[must_use]
pub fn filter_completions(items: &[LspCompletionItem], prefix: &str) -> Vec<usize> {
    if prefix.is_empty() {
        let mut all: Vec<usize> = (0..items.len()).collect();
        all.sort_by(|&a, &b| items[a].sort_text.cmp(&items[b].sort_text));
        return all;
    }

    let prefix_lower = prefix.to_ascii_lowercase();
    let mut scored: Vec<(u8, usize)> = Vec::new();

    for (idx, item) in items.iter().enumerate() {
        let hay = &item.filter_text;
        let score = if hay.starts_with(prefix) {
            0
        } else {
            let hay_lower = hay.to_ascii_lowercase();
            if hay_lower.starts_with(&prefix_lower) {
                1
            } else if hay_lower.contains(&prefix_lower) {
                2
            } else if is_subsequence(&prefix_lower, &hay_lower) {
                3
            } else {
                continue;
            }
        };
        scored.push((score, idx));
    }

    scored.sort_by(|&(sa, ia), &(sb, ib)| {
        sa.cmp(&sb)
            .then_with(|| items[ia].sort_text.cmp(&items[ib].sort_text))
            .then_with(|| items[ia].label.len().cmp(&items[ib].label.len()))
    });

    scored.into_iter().map(|(_, idx)| idx).collect()
}

fn is_subsequence(needle: &str, haystack: &str) -> bool {
    let mut hay_chars = haystack.chars();
    for nc in needle.chars() {
        if !hay_chars.any(|hc| hc == nc) {
            return false;
        }
    }
    true
}

/// Expands an LSP snippet string (e.g. `foo(${1:arg}, ${2:val})$0`) into plain text
/// and a char offset where the cursor should be placed (at `$1` if present, else `$0` or end).
#[must_use]
pub fn expand_snippet(raw: &str) -> (String, usize) {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    let mut first_tabstop: Option<usize> = None;
    let mut final_tabstop: Option<usize> = None;

    while let Some(ch) = chars.next() {
        if ch == '\\' {
            if let Some(&next) = chars.peek()
                && matches!(next, '$' | '}' | '\\')
            {
                out.push(next);
                chars.next();
                continue;
            }
            out.push(ch);
            continue;
        }

        if ch == '$' {
            match chars.peek().copied() {
                Some('{') => {
                    chars.next(); // consume '{'
                    let mut num = String::new();
                    while let Some(&d) = chars.peek()
                        && d.is_ascii_digit()
                    {
                        num.push(d);
                        chars.next();
                    }
                    let tab_id: Option<u32> = num.parse().ok();
                    let start_chars = out.chars().count();
                    let mut default_val = String::new();
                    if chars.peek() == Some(&':') {
                        chars.next(); // consume ':'
                        let mut depth = 1usize;
                        while let Some(c) = chars.next() {
                            if c == '\\' {
                                if let Some(esc) = chars.next() {
                                    default_val.push(esc);
                                }
                            } else if c == '{' {
                                depth += 1;
                                default_val.push(c);
                            } else if c == '}' {
                                depth -= 1;
                                if depth == 0 {
                                    break;
                                }
                                default_val.push(c);
                            } else {
                                default_val.push(c);
                            }
                        }
                    } else {
                        // Skip until matching '}'
                        for c in chars.by_ref() {
                            if c == '}' {
                                break;
                            }
                        }
                    }
                    out.push_str(&default_val);
                    match tab_id {
                        Some(0) => final_tabstop = Some(start_chars),
                        Some(1) if first_tabstop.is_none() => first_tabstop = Some(start_chars),
                        _ => {}
                    }
                    continue;
                }
                Some(d) if d.is_ascii_digit() => {
                    let mut num = String::new();
                    while let Some(&c) = chars.peek()
                        && c.is_ascii_digit()
                    {
                        num.push(c);
                        chars.next();
                    }
                    let pos_chars = out.chars().count();
                    match num.parse::<u32>().ok() {
                        Some(0) => final_tabstop = Some(pos_chars),
                        Some(1) if first_tabstop.is_none() => first_tabstop = Some(pos_chars),
                        _ => {}
                    }
                    continue;
                }
                _ => {
                    out.push('$');
                    continue;
                }
            }
        }

        out.push(ch);
    }

    let cursor_offset = first_tabstop
        .or(final_tabstop)
        .unwrap_or_else(|| out.chars().count());
    (out, cursor_offset)
}

/// Applies `item` to `doc`, handling `text_edit` (or replacing `prefix_start_char..cursor`),
/// snippet placeholder expansion, and `additional_text_edits` (such as auto-imports).
pub fn apply_completion(
    doc: &mut ScriptDocument,
    item: &LspCompletionItem,
    prefix_start_char: usize,
) {
    let raw_insert = item
        .text_edit
        .as_ref()
        .map(|te| te.new_text.as_str())
        .unwrap_or(item.insert_text.as_str());

    let (expanded_text, cursor_rel_chars) = if item.is_snippet {
        expand_snippet(raw_insert)
    } else {
        (raw_insert.to_owned(), raw_insert.chars().count())
    };

    let cursor = doc.cursor_char();
    let (cursor_line, _) = doc.char_to_line_col(cursor);
    let primary_range = if let Some(te) = &item.text_edit {
        let start = doc.lsp_position_to_char(te.range.start);
        let mut end = doc.lsp_position_to_char(te.range.end).max(start);
        // If the user kept typing more prefix characters after `rust-analyzer` computed
        // `textEdit.range`, extend the replacement end to the current cursor on the same line
        // so trailing typed characters (e.g. `wor` -> `worldor`) aren't left behind.
        if te.range.end.line == cursor_line && cursor > end {
            end = cursor;
        }
        start..end
    } else {
        let start = prefix_start_char.min(cursor);
        start..cursor
    };

    // Convert additional edits (e.g. auto-imports) to char ranges before mutating the buffer.
    let mut additional: Vec<(std::ops::Range<usize>, String)> = item
        .additional_text_edits
        .iter()
        .map(|e| {
            let s = doc.lsp_position_to_char(e.range.start);
            let end = doc.lsp_position_to_char(e.range.end);
            (s..end.max(s), e.new_text.clone())
        })
        .collect();

    // Compute how many characters additional edits *before* the primary edit will shift the cursor.
    let mut cursor_target = primary_range.start + cursor_rel_chars;
    for (r, new_text) in &additional {
        if r.end <= primary_range.start {
            let old_len = r.end - r.start;
            let new_len = new_text.chars().count();
            cursor_target = cursor_target.saturating_add(new_len).saturating_sub(old_len);
        }
    }

    // Apply all edits in descending start order so earlier ranges remain valid.
    additional.push((primary_range, expanded_text));
    additional.sort_by(|a, b| b.0.start.cmp(&a.0.start));

    for (range, replacement) in additional {
        doc.replace_char_range(range, &replacement);
    }

    doc.set_cursor(cursor_target, false);
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use crate::editor::{TextPosition, TextRange};
    use crate::lsp::{CompletionKind, LspTextEdit};

    use super::*;

    #[test]
    fn expands_lsp_snippets_and_places_cursor_at_first_tabstop() {
        let (text, cursor) = expand_snippet("for_each(${1:entity}, ${2:tf})$0");
        assert_eq!(text, "for_each(entity, tf)");
        assert_eq!(cursor, 9); // start of "entity"

        let (text2, cursor2) = expand_snippet("foo($0)");
        assert_eq!(text2, "foo()");
        assert_eq!(cursor2, 4);
    }

    #[test]
    fn filters_and_ranks_completions_by_prefix_then_subsequence() {
        let mk = |label: &str| LspCompletionItem {
            label: label.to_string(),
            filter_text: label.to_string(),
            sort_text: label.to_string(),
            detail: None,
            documentation: None,
            kind: CompletionKind::Method,
            insert_text: label.to_string(),
            is_snippet: false,
            text_edit: None,
            additional_text_edits: Vec::new(),
        };
        let items = vec![
            mk("set_transform"),
            mk("transform"),
            mk("Transform"),
            mk("unrelated"),
        ];
        let ranked = filter_completions(&items, "tr");
        assert_eq!(ranked.len(), 3);
        assert_eq!(items[ranked[0]].label, "transform");
        assert_eq!(items[ranked[1]].label, "Transform");
        assert_eq!(items[ranked[2]].label, "set_transform");
    }

    #[test]
    fn applies_completion_with_auto_import_and_preserves_cursor() {
        let mut doc = ScriptDocument::from_str(
            PathBuf::from("test.rs"),
            "fn run() {\n    let v = Vec\n}\n",
        );
        // Cursor at end of "Vec" on line 1 (line 0 is 11 chars, line 1 has 15 chars -> 26)
        doc.set_cursor(26, false);

        let item = LspCompletionItem {
            label: "Vec3".to_string(),
            filter_text: "Vec3".to_string(),
            sort_text: "Vec3".to_string(),
            detail: Some("glam::Vec3".to_string()),
            documentation: None,
            kind: CompletionKind::Struct,
            insert_text: "Vec3".to_string(),
            is_snippet: false,
            text_edit: Some(LspTextEdit {
                range: TextRange {
                    start: TextPosition {
                        line: 1,
                        col_utf16: 12,
                    },
                    end: TextPosition {
                        line: 1,
                        col_utf16: 15,
                    },
                },
                new_text: "Vec3".to_string(),
            }),
            additional_text_edits: vec![LspTextEdit {
                range: TextRange {
                    start: TextPosition {
                        line: 0,
                        col_utf16: 0,
                    },
                    end: TextPosition {
                        line: 0,
                        col_utf16: 0,
                    },
                },
                new_text: "use glam::Vec3;\n".to_string(),
            }],
        };

        apply_completion(&mut doc, &item, 23);
        assert_eq!(
            doc.text(),
            "use glam::Vec3;\nfn run() {\n    let v = Vec3\n}\n"
        );
        assert_eq!(doc.cursor_line_col(), (2, 16));
    }

    #[test]
    fn extends_stale_text_edit_end_when_user_typed_more_prefix_chars() {
        // Simulates rust-analyzer returning a completion when only "w" was typed (0..1),
        // then the user typing "or" before pressing Enter to accept "world".
        let mut doc = ScriptDocument::from_str(PathBuf::from("test.rs"), "    wor");
        doc.set_cursor(7, false);

        let item = LspCompletionItem {
            label: "world".to_string(),
            filter_text: "world".to_string(),
            sort_text: "world".to_string(),
            detail: None,
            documentation: None,
            kind: CompletionKind::Variable,
            insert_text: "world".to_string(),
            is_snippet: false,
            text_edit: Some(LspTextEdit {
                range: TextRange {
                    start: TextPosition {
                        line: 0,
                        col_utf16: 4,
                    },
                    end: TextPosition {
                        line: 0,
                        col_utf16: 5,
                    },
                },
                new_text: "world".to_string(),
            }),
            additional_text_edits: Vec::new(),
        };

        apply_completion(&mut doc, &item, 4);
        assert_eq!(doc.text(), "    world");
        assert_eq!(doc.cursor_line_col(), (0, 9));
    }
}
