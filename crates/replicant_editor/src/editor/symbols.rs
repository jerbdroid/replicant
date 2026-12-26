//! Document symbol model, fast local fallback scanner (Rust, Markdown, TOML),
//! and flat (`@`) / category-grouped (`@:`) Quick Input filtering for Go to Symbol (`Ctrl+Shift+O`).

use std::collections::BTreeMap;
use std::path::Path;

use crate::editor::{TextPosition, TextRange};
use crate::ui::quick_input::fuzzy::fuzzy_match;
use crate::ui::quick_input::{QuickPickBadge, QuickPickItem, QuickPickRow};

/// Normalized symbol category used for badges and `@:` grouped ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DocumentSymbolCategory {
    Module,
    Struct,
    Enum,
    Trait,
    Impl,
    Function,
    Method,
    Field,
    Constant,
    TypeAlias,
    Macro,
    Heading,
    Section,
    Other,
}

impl DocumentSymbolCategory {
    #[must_use]
    pub const fn group_title(self) -> &'static str {
        match self {
            Self::Module => "Modules",
            Self::Struct => "Structs",
            Self::Enum => "Enums",
            Self::Trait => "Traits",
            Self::Impl => "Implementations",
            Self::Function => "Functions",
            Self::Method => "Methods",
            Self::Field => "Fields & Variants",
            Self::Constant => "Constants & Statics",
            Self::TypeAlias => "Type Aliases",
            Self::Macro => "Macros",
            Self::Heading => "Headings",
            Self::Section => "Sections",
            Self::Other => "Other Symbols",
        }
    }

    #[must_use]
    pub fn badge(self) -> QuickPickBadge {
        let (label, bg) = match self {
            Self::Module => ("mod", 0x475569),
            Self::Struct => ("str", 0x2563eb),
            Self::Enum => ("enm", 0x7c3aed),
            Self::Trait => ("trt", 0x9333ea),
            Self::Impl => ("imp", 0x0284c7),
            Self::Function => ("fn", 0x059669),
            Self::Method => ("mth", 0x0d9488),
            Self::Field => ("fld", 0x64748b),
            Self::Constant => ("cst", 0xd97706),
            Self::TypeAlias => ("typ", 0x4f46e5),
            Self::Macro => ("mac", 0xdb2777),
            Self::Heading => ("hdr", 0x0891b2),
            Self::Section => ("sec", 0x7c3aed),
            Self::Other => ("sym", 0x334155),
        };
        QuickPickBadge::new(label, bg, 0xffffff)
    }
}

/// A single symbol within an open document (from `rust-analyzer` LSP or local fallback scan).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentSymbolItem {
    pub name: String,
    pub detail: Option<String>,
    pub container_name: Option<String>,
    pub category: DocumentSymbolCategory,
    /// Primary jump target (usually the identifier name position, 0-based UTF-16).
    pub selection_pos: TextPosition,
    /// Full enclosing range of the symbol declaration.
    pub range: TextRange,
}

/// Extracts document symbols locally without waiting for LSP (instant fallback for `.rs`,
/// and primary outline provider for `.md` and `.toml`).
#[must_use]
pub fn extract_local_symbols(path: &Path, text: &str) -> Vec<DocumentSymbolItem> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "rs" => extract_rust_symbols(text),
        "md" | "markdown" => extract_markdown_headings(text),
        "toml" => extract_toml_sections(text),
        _ => Vec::new(),
    }
}

fn extract_markdown_headings(text: &str) -> Vec<DocumentSymbolItem> {
    let mut out = Vec::new();
    let mut in_fence = false;

    for (line_idx, raw_line) in text.lines().enumerate() {
        let trimmed = raw_line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
        if (1..=6).contains(&hashes) {
            let rest = &trimmed[hashes..];
            if rest.starts_with(' ') || rest.starts_with('\t') {
                let title = rest.trim().trim_end_matches('#').trim();
                if !title.is_empty() {
                    let pos = TextPosition {
                        line: line_idx,
                        col_utf16: 0,
                    };
                    out.push(DocumentSymbolItem {
                        name: title.to_string(),
                        detail: Some(format!("H{hashes}")),
                        container_name: None,
                        category: DocumentSymbolCategory::Heading,
                        selection_pos: pos,
                        range: TextRange {
                            start: pos,
                            end: pos,
                        },
                    });
                }
            }
        }
    }
    out
}

fn extract_toml_sections(text: &str) -> Vec<DocumentSymbolItem> {
    let mut out = Vec::new();
    for (line_idx, raw_line) in text.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with('[') && !trimmed.starts_with("#") {
            let stripped = trimmed
                .trim_start_matches('[')
                .split(']')
                .next()
                .unwrap_or("")
                .trim();
            if !stripped.is_empty() {
                let pos = TextPosition {
                    line: line_idx,
                    col_utf16: 0,
                };
                out.push(DocumentSymbolItem {
                    name: stripped.to_string(),
                    detail: None,
                    container_name: None,
                    category: DocumentSymbolCategory::Section,
                    selection_pos: pos,
                    range: TextRange {
                        start: pos,
                        end: pos,
                    },
                });
            }
        }
    }
    out
}

fn extract_rust_symbols(text: &str) -> Vec<DocumentSymbolItem> {
    let mut out = Vec::new();
    let mut brace_depth: usize = 0;
    // Stack of `(container_name, container_kind, block_open_depth)`
    let mut containers: Vec<(String, DocumentSymbolCategory, usize)> = Vec::new();
    let mut in_block_comment = false;

    for (line_idx, raw_line) in text.lines().enumerate() {
        let code = strip_rust_comments_and_strings(raw_line, &mut in_block_comment);
        let trimmed = code.trim_start();

        // Pop containers whose closing brace was passed before this line.
        while let Some(&(_, _, depth)) = containers.last() {
            if brace_depth < depth {
                containers.pop();
            } else {
                break;
            }
        }

        let current_container = containers.last().map(|(n, k, _)| (n.as_str(), *k));

        if let Some((category, name, col_utf16, opens_container)) =
            parse_rust_decl_line(raw_line, trimmed, current_container)
        {
            let container_name = current_container.map(|(n, _)| n.to_string());
            let pos = TextPosition {
                line: line_idx,
                col_utf16,
            };
            out.push(DocumentSymbolItem {
                name: name.clone(),
                detail: None,
                container_name,
                category,
                selection_pos: pos,
                range: TextRange {
                    start: pos,
                    end: pos,
                },
            });
            if opens_container && code.contains('{') {
                containers.push((name, category, brace_depth + 1));
            }
        }

        // Update brace depth from stripped code on this line.
        for ch in code.chars() {
            match ch {
                '{' => brace_depth += 1,
                '}' => {
                    brace_depth = brace_depth.saturating_sub(1);
                    while let Some(&(_, _, depth)) = containers.last() {
                        if brace_depth < depth {
                            containers.pop();
                        } else {
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    out
}

fn strip_rust_comments_and_strings(line: &str, in_block_comment: &mut bool) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    let mut in_str = false;

    while i < bytes.len() {
        if *in_block_comment {
            if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                *in_block_comment = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if in_str {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 2;
            } else if bytes[i] == b'"' {
                in_str = false;
                i += 1;
            } else {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            break;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            *in_block_comment = true;
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            in_str = true;
            i += 1;
            continue;
        }
        // Safe because we only inspect ASCII delimiters above; copy full UTF-8 char.
        if let Some(ch) = line[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn parse_rust_decl_line(
    raw_line: &str,
    trimmed: &str,
    current_container: Option<(&str, DocumentSymbolCategory)>,
) -> Option<(DocumentSymbolCategory, String, usize, bool)> {
    if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
        return None;
    }

    let mut rest = trimmed;
    // Strip visibility (`pub`, `pub(crate)`, `pub(super)`, `pub(in ...)`)
    if let Some(after_pub) = rest.strip_prefix("pub") {
        if after_pub.starts_with('(') {
            if let Some(close) = after_pub.find(')') {
                rest = after_pub[close + 1..].trim_start();
            }
        } else if after_pub.starts_with(char::is_whitespace) {
            rest = after_pub.trim_start();
        }
    }

    // Strip leading qualifiers (`default`, `const`, `async`, `unsafe`, `extern "..."`)
    loop {
        if let Some(r) = strip_keyword(rest, "default")
            .or_else(|| strip_keyword(rest, "async"))
            .or_else(|| strip_keyword(rest, "unsafe"))
        {
            rest = r;
            continue;
        }
        if let Some(r) = strip_keyword(rest, "const")
            && r.starts_with("fn")
        {
            rest = r;
            continue;
        }
        if let Some(r) = strip_keyword(rest, "extern") {
            let r = if r.starts_with('"') {
                r[1..].split_once('"').map_or(r, |(_, tail)| tail.trim_start())
            } else {
                r
            };
            rest = r;
            continue;
        }
        break;
    }

    if let Some(after) = strip_keyword(rest, "fn") {
        let name = take_ident(after)?;
        let is_method = matches!(
            current_container,
            Some((_, DocumentSymbolCategory::Impl | DocumentSymbolCategory::Trait))
        );
        let cat = if is_method {
            DocumentSymbolCategory::Method
        } else {
            DocumentSymbolCategory::Function
        };
        let col = find_utf16_col(raw_line, name);
        return Some((cat, name.to_string(), col, false));
    }

    if let Some(after) = strip_keyword(rest, "struct") {
        let name = take_ident(after)?;
        let col = find_utf16_col(raw_line, name);
        return Some((DocumentSymbolCategory::Struct, name.to_string(), col, true));
    }

    if let Some(after) = strip_keyword(rest, "enum") {
        let name = take_ident(after)?;
        let col = find_utf16_col(raw_line, name);
        return Some((DocumentSymbolCategory::Enum, name.to_string(), col, true));
    }

    if let Some(after) = strip_keyword(rest, "trait") {
        let name = take_ident(after)?;
        let col = find_utf16_col(raw_line, name);
        return Some((DocumentSymbolCategory::Trait, name.to_string(), col, true));
    }

    if let Some(after) = strip_keyword(rest, "mod") {
        let name = take_ident(after)?;
        let col = find_utf16_col(raw_line, name);
        return Some((DocumentSymbolCategory::Module, name.to_string(), col, true));
    }

    if let Some(after) = strip_keyword(rest, "impl") {
        let header = after
            .split('{')
            .next()
            .unwrap_or(after)
            .split("where")
            .next()
            .unwrap_or(after)
            .trim();
        if !header.is_empty() {
            let label = format!("impl {header}");
            let col = find_utf16_col(raw_line, "impl");
            return Some((DocumentSymbolCategory::Impl, label, col, true));
        }
    }

    if let Some(after) = strip_keyword(rest, "const").or_else(|| strip_keyword(rest, "static")) {
        let after = strip_keyword(after, "mut").unwrap_or(after);
        let name = take_ident(after)?;
        let col = find_utf16_col(raw_line, name);
        return Some((DocumentSymbolCategory::Constant, name.to_string(), col, false));
    }

    if let Some(after) = strip_keyword(rest, "type") {
        let name = take_ident(after)?;
        let col = find_utf16_col(raw_line, name);
        return Some((DocumentSymbolCategory::TypeAlias, name.to_string(), col, false));
    }

    if let Some(after) = rest.strip_prefix("macro_rules!") {
        let name = take_ident(after.trim_start())?;
        let col = find_utf16_col(raw_line, name);
        return Some((DocumentSymbolCategory::Macro, name.to_string(), col, false));
    }

    None
}

fn strip_keyword<'a>(s: &'a str, kw: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(kw)?;
    let next = rest.chars().next()?;
    if next.is_alphanumeric() || next == '_' {
        return None;
    }
    Some(rest.trim_start())
}

fn take_ident(s: &str) -> Option<&str> {
    let end = s
        .char_indices()
        .find(|&(i, c)| {
            if i == 0 {
                !(c.is_alphabetic() || c == '_')
            } else {
                !(c.is_alphanumeric() || c == '_')
            }
        })
        .map_or(s.len(), |(i, _)| i);
    if end == 0 {
        None
    } else {
        Some(&s[..end])
    }
}

fn find_utf16_col(raw_line: &str, needle: &str) -> usize {
    raw_line
        .find(needle)
        .map_or(0, |byte_idx| raw_line[..byte_idx].encode_utf16().count())
}

fn build_symbol_item(
    idx: usize,
    sym: &DocumentSymbolItem,
    match_indices: Vec<usize>,
) -> QuickPickItem {
    let line_1based = sym.selection_pos.line + 1;
    let mut item = QuickPickItem::new(format!("sym:{idx}"), sym.name.clone())
        .with_badge(sym.category.badge())
        .with_match_indices(match_indices)
        .with_shortcut(format!(":{line_1based}"));

    if let Some(container) = &sym.container_name {
        item = item.with_detail(container.clone());
    } else if let Some(detail) = &sym.detail {
        item = item.with_detail(detail.clone());
    }
    item
}

/// Filters and formats document symbols for Go to Symbol (`@` flat or `@:` grouped by category).
#[must_use]
pub fn filter_document_symbols(
    query: &str,
    group_by_category: bool,
    symbols: &[DocumentSymbolItem],
) -> Vec<QuickPickRow> {
    let mut matched: Vec<(i32, usize, Vec<usize>)> = Vec::new();

    for (idx, sym) in symbols.iter().enumerate() {
        if query.is_empty() {
            matched.push((0, idx, Vec::new()));
        } else if let Some(m) = fuzzy_match(query, &sym.name) {
            matched.push((m.score, idx, m.indices));
        } else if let Some(container) = &sym.container_name {
            let qualified = format!("{container}::{}", sym.name);
            if let Some(m) = fuzzy_match(query, &qualified) {
                let offset = container.chars().count() + 2;
                let name_indices: Vec<usize> = m
                    .indices
                    .into_iter()
                    .filter_map(|ci| ci.checked_sub(offset))
                    .collect();
                matched.push((m.score - 6, idx, name_indices));
            }
        }
    }

    if !query.is_empty() {
        matched.sort_by(|(sa, ia, _), (sb, ib, _)| sb.cmp(sa).then_with(|| ia.cmp(ib)));
    }

    if !group_by_category {
        return matched
            .into_iter()
            .map(|(_, idx, indices)| {
                QuickPickRow::Item(build_symbol_item(idx, &symbols[idx], indices))
            })
            .collect();
    }

    // Group by category in deterministic `DocumentSymbolCategory` enum order.
    let mut groups: BTreeMap<DocumentSymbolCategory, Vec<(usize, Vec<usize>)>> = BTreeMap::new();
    for (_, idx, indices) in matched {
        groups
            .entry(symbols[idx].category)
            .or_default()
            .push((idx, indices));
    }

    let mut rows = Vec::new();
    for (cat, items) in groups {
        rows.push(QuickPickRow::Header {
            title: cat.group_title().to_string(),
            count: items.len(),
        });
        for (idx, indices) in items {
            rows.push(QuickPickRow::Item(build_symbol_item(
                idx,
                &symbols[idx],
                indices,
            )));
        }
    }
    rows
}

/// Parses a `"sym:{idx}"` Quick Pick item ID back into the symbol index.
#[must_use]
pub fn parse_symbol_item_id(id: &str) -> Option<usize> {
    id.strip_prefix("sym:")?.parse::<usize>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_rust_symbols_with_impl_method_containers() {
        let src = r#"
pub const MAX_SPEED: f32 = 10.0;

pub struct Player {
    pub speed: f32,
}

impl Player {
    pub fn on_update(&mut self, dt: f32) {
        let _ = dt;
    }
}

pub fn helper_system() {}
"#;
        let syms = extract_local_symbols(Path::new("player.rs"), src);
        let summary: Vec<(&str, DocumentSymbolCategory, Option<&str>)> = syms
            .iter()
            .map(|s| (s.name.as_str(), s.category, s.container_name.as_deref()))
            .collect();

        assert_eq!(
            summary,
            vec![
                ("MAX_SPEED", DocumentSymbolCategory::Constant, None),
                ("Player", DocumentSymbolCategory::Struct, None),
                ("impl Player", DocumentSymbolCategory::Impl, None),
                (
                    "on_update",
                    DocumentSymbolCategory::Method,
                    Some("impl Player")
                ),
                ("helper_system", DocumentSymbolCategory::Function, None),
            ]
        );
    }

    #[test]
    fn extracts_markdown_headings_skipping_code_fences() {
        let md = "# Title\n```rust\n# not a heading\n```\n## Section Two\n";
        let syms = extract_local_symbols(Path::new("README.md"), md);
        assert_eq!(syms.len(), 2);
        assert_eq!(syms[0].name, "Title");
        assert_eq!(syms[0].detail.as_deref(), Some("H1"));
        assert_eq!(syms[1].name, "Section Two");
        assert_eq!(syms[1].detail.as_deref(), Some("H2"));
    }

    #[test]
    fn extracts_toml_sections() {
        let toml = "[package]\nname = \"demo\"\n\n[dependencies]\nfoo = \"1\"\n";
        let syms = extract_local_symbols(Path::new("Cargo.toml"), toml);
        assert_eq!(syms.len(), 2);
        assert_eq!(syms[0].name, "package");
        assert_eq!(syms[1].name, "dependencies");
    }

    #[test]
    fn groups_symbols_by_category_when_colon_enabled() {
        let src = "struct A {}\nfn alpha() {}\nfn beta() {}\nconst X: i32 = 1;\n";
        let syms = extract_local_symbols(Path::new("lib.rs"), src);
        let rows = filter_document_symbols("", true, &syms);

        let headers: Vec<&str> = rows
            .iter()
            .filter_map(|r| match r {
                QuickPickRow::Header { title, .. } => Some(title.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(headers, vec!["Structs", "Functions", "Constants & Statics"]);
    }
}
