//! Pure-Rust code editor model (rope buffer, undo/redo, UTF-16 LSP coordinates)
//! and incremental stateful Rust syntax highlighter.

pub mod completion;
pub mod document;
pub mod format;
pub mod highlight;
pub mod search;
pub mod symbols;

pub use completion::{apply_completion, expand_snippet, filter_completions};
pub use document::{ScriptDocument, TextPosition, TextRange};
pub use format::{apply_lsp_text_edits, format_rust_with_rustfmt};
pub use highlight::{HighlightSpan, LexState, RustHighlighter, TokenKind};
pub use search::{
    SearchMatch, SearchOptions, SearchResult, find_matches, line_match_byte_ranges,
    nearest_match_index, replace_all_in_text,
};
pub use symbols::{
    DocumentSymbolCategory, DocumentSymbolItem, extract_local_symbols, filter_document_symbols,
    parse_symbol_item_id,
};
