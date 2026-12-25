//! Asynchronous `rust-analyzer` Language Server Protocol (LSP) client over stdio.

pub mod client;
pub mod transport;

pub use client::{
    CompletionKind, DiagnosticSeverity, LspClient, LspCompletionItem, LspDiagnostic, LspEvent,
    LspLocation, LspStatus, LspTextEdit, SemanticTokenSpan,
};
