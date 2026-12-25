//! Asynchronous `rust-analyzer` Language Server Protocol (LSP) client over stdio.

pub mod client;
pub mod transport;

pub use client::{
    DiagnosticSeverity, LspClient, LspDiagnostic, LspEvent, LspStatus, SemanticTokenSpan,
};
