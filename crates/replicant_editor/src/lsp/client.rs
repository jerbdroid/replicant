//! Asynchronous `rust-analyzer` LSP client managing process lifecycle, document sync,
//! live diagnostics, and semantic token decoding over stdio JSON-RPC 2.0.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};

use lsp_types::{
    ClientCapabilities, DidChangeTextDocumentParams, DidCloseTextDocumentParams,
    DidOpenTextDocumentParams, DidSaveTextDocumentParams, InitializeParams, InitializeResult,
    PublishDiagnosticsClientCapabilities, PublishDiagnosticsParams, SemanticTokensClientCapabilities,
    SemanticTokensFullOptions, SemanticTokensLegend, SemanticTokensOptions, SemanticTokensParams,
    SemanticTokensResult, SemanticTokensServerCapabilities, TextDocumentClientCapabilities,
    TextDocumentContentChangeEvent, TextDocumentIdentifier, TextDocumentItem,
    TextDocumentSyncClientCapabilities, TokenFormat, Uri, VersionedTextDocumentIdentifier,
    WindowClientCapabilities, WorkspaceFolder,
};
use serde_json::{Value, json};
use url::Url;

use crate::editor::{TextPosition, TextRange, TokenKind};
use crate::lsp::transport::{read_message, write_message};

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Current health/activity state of the `rust-analyzer` language server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LspStatus {
    Stopped,
    Starting,
    Indexing(String),
    Ready,
    Unavailable(String),
}

/// Simplified diagnostic severity for editor display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DiagnosticSeverity {
    Error,
    Warning,
    Information,
    Hint,
}

/// A single diagnostic reported by `rust-analyzer` for a source file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LspDiagnostic {
    pub range: TextRange,
    pub severity: DiagnosticSeverity,
    pub message: String,
}

/// Decoded semantic token span in UTF-16 coordinates on a single line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemanticTokenSpan {
    pub line: usize,
    pub start_utf16: usize,
    pub len_utf16: usize,
    pub kind: TokenKind,
}

/// Events delivered asynchronously from `rust-analyzer` to the GPUI editor.
#[derive(Debug, Clone)]
pub enum LspEvent {
    StatusChanged(LspStatus),
    Diagnostics {
        path: PathBuf,
        diagnostics: Vec<LspDiagnostic>,
    },
    SemanticTokens {
        path: PathBuf,
        tokens: Vec<SemanticTokenSpan>,
    },
}

#[derive(Debug)]
enum PendingRequest {
    Initialize,
    SemanticTokens(PathBuf),
}

/// Manages a background `rust-analyzer` process and JSON-RPC 2.0 stdio session.
pub struct LspClient {
    child: Mutex<Option<Child>>,
    tx_out: Sender<Value>,
    rx_events: Mutex<Receiver<LspEvent>>,
    pending: Arc<Mutex<HashMap<u64, PendingRequest>>>,
    next_id: AtomicU64,
    initialized: Arc<std::sync::atomic::AtomicBool>,
}

impl LspClient {
    /// Attempts to locate the `rust-analyzer` executable via `rustup` or `PATH`.
    #[must_use]
    pub fn discover_rust_analyzer() -> Option<PathBuf> {
        // 1. Try `rustup which rust-analyzer`
        let mut cmd = Command::new("rustup");
        cmd.args(["which", "rust-analyzer"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        if let Ok(out) = cmd.output()
            && out.status.success()
        {
            let p = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
            if p.is_file() {
                return Some(p);
            }
        }

        // 2. Fallback to `rust-analyzer` on PATH
        let mut probe = Command::new("rust-analyzer");
        probe
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            probe.creation_flags(CREATE_NO_WINDOW);
        }
        if probe.status().is_ok_and(|s| s.success()) {
            return Some(PathBuf::from("rust-analyzer"));
        }

        None
    }

    /// Spawns `rust-analyzer` rooted at `workspace_root` (the directory containing `Cargo.toml`)
    /// and begins the LSP `initialize` handshake asynchronously.
    pub fn start(workspace_root: PathBuf) -> Result<Self, String> {
        let Some(binary) = Self::discover_rust_analyzer() else {
            return Err("rust-analyzer not found (install via `rustup component add rust-analyzer`)".to_string());
        };
        let Some(root_uri) = path_to_lsp_uri(&workspace_root) else {
            return Err(format!(
                "Failed to convert workspace root '{}' to LSP URI",
                workspace_root.display()
            ));
        };

        let mut cmd = Command::new(&binary);
        cmd.current_dir(&workspace_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd.spawn().map_err(|e| {
            format!(
                "Failed to spawn rust-analyzer ('{}'): {e}",
                binary.display()
            )
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Failed to capture rust-analyzer stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Failed to capture rust-analyzer stdout".to_string())?;
        let stderr = child.stderr.take();

        let (tx_out, rx_out) = mpsc::channel::<Value>();
        let (tx_events, rx_events) = mpsc::channel::<LspEvent>();
        let pending: Arc<Mutex<HashMap<u64, PendingRequest>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let initialized = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let token_legend: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

        // Writer thread
        std::thread::Builder::new()
            .name("replicant-lsp-writer".into())
            .spawn(move || {
                let mut writer = BufWriter::new(stdin);
                while let Ok(msg) = rx_out.recv() {
                    if let Err(err) = write_message(&mut writer, &msg) {
                        log::debug!("[lsp] writer exited: {err}");
                        break;
                    }
                }
            })
            .map_err(|e| format!("Failed to spawn LSP writer thread: {e}"))?;

        // Stderr logger thread
        if let Some(stderr) = stderr {
            let _ = std::thread::Builder::new()
                .name("replicant-lsp-stderr".into())
                .spawn(move || {
                    let reader = BufReader::new(stderr);
                    for line in reader.lines().map_while(Result::ok) {
                        log::debug!("[rust-analyzer] {line}");
                    }
                });
        }

        // Reader thread
        let tx_out_reader = tx_out.clone();
        let tx_events_reader = tx_events.clone();
        let pending_reader = Arc::clone(&pending);
        let initialized_reader = Arc::clone(&initialized);
        let legend_reader = Arc::clone(&token_legend);

        std::thread::Builder::new()
            .name("replicant-lsp-reader".into())
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                loop {
                    match read_message(&mut reader) {
                        Ok(Some(msg)) => {
                            handle_server_message(
                                msg,
                                &tx_out_reader,
                                &tx_events_reader,
                                &pending_reader,
                                &initialized_reader,
                                &legend_reader,
                            );
                        }
                        Ok(None) => {
                            let _ = tx_events_reader
                                .send(LspEvent::StatusChanged(LspStatus::Stopped));
                            break;
                        }
                        Err(err) => {
                            log::debug!("[lsp] reader stopped: {err}");
                            let _ = tx_events_reader
                                .send(LspEvent::StatusChanged(LspStatus::Stopped));
                            break;
                        }
                    }
                }
            })
            .map_err(|e| format!("Failed to spawn LSP reader thread: {e}"))?;

        let _ = tx_events.send(LspEvent::StatusChanged(LspStatus::Starting));

        let client = Self {
            child: Mutex::new(Some(child)),
            tx_out,
            rx_events: Mutex::new(rx_events),
            pending,
            next_id: AtomicU64::new(1),
            initialized,
        };

        client.send_initialize(root_uri, &workspace_root);
        Ok(client)
    }

    #[must_use]
    pub fn is_initialized(&self) -> bool {
        self.initialized.load(Ordering::Relaxed)
    }

    /// Drains all pending asynchronous LSP events without blocking.
    pub fn poll_events(&self) -> Vec<LspEvent> {
        let mut events = Vec::new();
        if let Ok(rx) = self.rx_events.lock() {
            while let Ok(ev) = rx.try_recv() {
                events.push(ev);
            }
        }
        events
    }

    pub fn did_open(&self, path: &Path, version: i32, text: String) {
        let Some(uri) = path_to_lsp_uri(path) else {
            return;
        };
        let params = DidOpenTextDocumentParams {
            text_document: TextDocumentItem {
                uri,
                language_id: "rust".to_string(),
                version,
                text,
            },
        };
        self.send_notification("textDocument/didOpen", params);
    }

    pub fn did_change(&self, path: &Path, version: i32, full_text: String) {
        let Some(uri) = path_to_lsp_uri(path) else {
            return;
        };
        let params = DidChangeTextDocumentParams {
            text_document: VersionedTextDocumentIdentifier { uri, version },
            content_changes: vec![TextDocumentContentChangeEvent {
                range: None,
                range_length: None,
                text: full_text,
            }],
        };
        self.send_notification("textDocument/didChange", params);
    }

    pub fn did_save(&self, path: &Path, text: Option<String>) {
        let Some(uri) = path_to_lsp_uri(path) else {
            return;
        };
        let params = DidSaveTextDocumentParams {
            text_document: TextDocumentIdentifier { uri },
            text,
        };
        self.send_notification("textDocument/didSave", params);
    }

    pub fn did_close(&self, path: &Path) {
        let Some(uri) = path_to_lsp_uri(path) else {
            return;
        };
        let params = DidCloseTextDocumentParams {
            text_document: TextDocumentIdentifier { uri },
        };
        self.send_notification("textDocument/didClose", params);
    }

    pub fn request_semantic_tokens(&self, path: &Path) {
        if !self.is_initialized() {
            return;
        }
        let Some(uri) = path_to_lsp_uri(path) else {
            return;
        };
        let params = SemanticTokensParams {
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
            text_document: TextDocumentIdentifier { uri },
        };
        self.send_request(
            "textDocument/semanticTokens/full",
            params,
            PendingRequest::SemanticTokens(normalize_path(path)),
        );
    }

    fn send_initialize(&self, root_uri: Uri, workspace_root: &Path) {
        let folder_name = workspace_root
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "scripts".to_string());

        let capabilities = ClientCapabilities {
            text_document: Some(TextDocumentClientCapabilities {
                synchronization: Some(TextDocumentSyncClientCapabilities {
                    did_save: Some(true),
                    ..Default::default()
                }),
                publish_diagnostics: Some(PublishDiagnosticsClientCapabilities {
                    related_information: Some(true),
                    ..Default::default()
                }),
                semantic_tokens: Some(SemanticTokensClientCapabilities {
                    dynamic_registration: Some(false),
                    requests: lsp_types::SemanticTokensClientCapabilitiesRequests {
                        range: Some(false),
                        full: Some(SemanticTokensFullOptions::Bool(true)),
                    },
                    token_types: vec![
                        lsp_types::SemanticTokenType::NAMESPACE,
                        lsp_types::SemanticTokenType::TYPE,
                        lsp_types::SemanticTokenType::CLASS,
                        lsp_types::SemanticTokenType::ENUM,
                        lsp_types::SemanticTokenType::INTERFACE,
                        lsp_types::SemanticTokenType::STRUCT,
                        lsp_types::SemanticTokenType::TYPE_PARAMETER,
                        lsp_types::SemanticTokenType::PARAMETER,
                        lsp_types::SemanticTokenType::VARIABLE,
                        lsp_types::SemanticTokenType::PROPERTY,
                        lsp_types::SemanticTokenType::ENUM_MEMBER,
                        lsp_types::SemanticTokenType::FUNCTION,
                        lsp_types::SemanticTokenType::METHOD,
                        lsp_types::SemanticTokenType::MACRO,
                        lsp_types::SemanticTokenType::KEYWORD,
                        lsp_types::SemanticTokenType::COMMENT,
                        lsp_types::SemanticTokenType::STRING,
                        lsp_types::SemanticTokenType::NUMBER,
                        lsp_types::SemanticTokenType::OPERATOR,
                    ],
                    token_modifiers: Vec::new(),
                    formats: vec![TokenFormat::RELATIVE],
                    overlapping_token_support: Some(false),
                    multiline_token_support: Some(false),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            window: Some(WindowClientCapabilities {
                work_done_progress: Some(true),
                ..Default::default()
            }),
            ..Default::default()
        };

        // Configure rust-analyzer for Replicant's standalone WASM script crate:
        // - procMacro.enable = true so #[derive(ScriptProperties/ScriptComponent)] expand
        // - cargo.targetDir = true so rust-analyzer uses its own target dir and never
        //   deadlocks on Cargo's lockfile with ScriptBuildRunner.
        let init_options = json!({
            "procMacro": { "enable": true },
            "cargo": {
                "target": "wasm32-unknown-unknown",
                "allTargets": false,
                "targetDir": true
            },
            "checkOnSave": true,
            "check": {
                "command": "check"
            }
        });

        #[allow(deprecated)]
        let params = InitializeParams {
            process_id: Some(std::process::id()),
            root_uri: Some(root_uri.clone()),
            workspace_folders: Some(vec![WorkspaceFolder {
                uri: root_uri,
                name: folder_name,
            }]),
            capabilities,
            initialization_options: Some(init_options),
            ..Default::default()
        };

        self.send_request("initialize", params, PendingRequest::Initialize);
    }

    fn send_request<P: serde::Serialize>(
        &self,
        method: &str,
        params: P,
        pending_kind: PendingRequest,
    ) {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut map) = self.pending.lock() {
            map.insert(id, pending_kind);
        }
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let _ = self.tx_out.send(msg);
    }

    fn send_notification<P: serde::Serialize>(&self, method: &str, params: P) {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        let _ = self.tx_out.send(msg);
    }
}

impl Drop for LspClient {
    fn drop(&mut self) {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let _ = self.tx_out.send(json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "shutdown",
            "params": null
        }));
        let _ = self.tx_out.send(json!({
            "jsonrpc": "2.0",
            "method": "exit",
            "params": null
        }));
        if let Ok(mut guard) = self.child.lock()
            && let Some(mut child) = guard.take()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn handle_server_message(
    msg: Value,
    tx_out: &Sender<Value>,
    tx_events: &Sender<LspEvent>,
    pending: &Arc<Mutex<HashMap<u64, PendingRequest>>>,
    initialized: &Arc<std::sync::atomic::AtomicBool>,
    token_legend: &Arc<Mutex<Vec<String>>>,
) {
    let has_id = msg.get("id").is_some();
    let method = msg.get("method").and_then(Value::as_str);

    // 1. Server-initiated request (has both id and method) -> reply with null so server won't block.
    if has_id && method.is_some() {
        let id = msg.get("id").cloned().unwrap_or(Value::Null);
        let _ = tx_out.send(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": null
        }));
        return;
    }

    // 2. Response to our request
    if let Some(id) = msg.get("id").and_then(Value::as_u64) {
        let req = pending.lock().ok().and_then(|mut m| m.remove(&id));
        let Some(req) = req else {
            return;
        };
        let Some(result) = msg.get("result").cloned() else {
            return;
        };

        match req {
            PendingRequest::Initialize => {
                if let Ok(init_res) = serde_json::from_value::<InitializeResult>(result) {
                    if let Some(legend) = extract_semantic_token_legend(&init_res)
                        && let Ok(mut guard) = token_legend.lock()
                    {
                        *guard = legend
                            .token_types
                            .into_iter()
                            .map(|t| t.as_str().to_string())
                            .collect();
                    }
                }
                initialized.store(true, Ordering::Relaxed);
                let _ = tx_out.send(json!({
                    "jsonrpc": "2.0",
                    "method": "initialized",
                    "params": {}
                }));
                let _ = tx_events.send(LspEvent::StatusChanged(LspStatus::Ready));
            }
            PendingRequest::SemanticTokens(path) => {
                if let Ok(Some(tokens_res)) =
                    serde_json::from_value::<Option<SemanticTokensResult>>(result)
                {
                    let data = match tokens_res {
                        SemanticTokensResult::Tokens(t) => t.data,
                        SemanticTokensResult::Partial(p) => p.data,
                    };
                    let legend = token_legend
                        .lock()
                        .map(|g| g.clone())
                        .unwrap_or_default();
                    let decoded = decode_semantic_tokens(&data, &legend);
                    let _ = tx_events.send(LspEvent::SemanticTokens {
                        path,
                        tokens: decoded,
                    });
                }
            }
        }
        return;
    }

    // 3. Server notifications
    if let Some(method) = method {
        let params = msg.get("params").cloned().unwrap_or(Value::Null);
        match method {
            "textDocument/publishDiagnostics" => {
                if let Ok(diag_params) =
                    serde_json::from_value::<PublishDiagnosticsParams>(params)
                    && let Some(path) = lsp_uri_to_path(&diag_params.uri)
                {
                    let diagnostics = diag_params
                        .diagnostics
                        .into_iter()
                        .map(|d| LspDiagnostic {
                            range: TextRange {
                                start: TextPosition {
                                    line: d.range.start.line as usize,
                                    col_utf16: d.range.start.character as usize,
                                },
                                end: TextPosition {
                                    line: d.range.end.line as usize,
                                    col_utf16: d.range.end.character as usize,
                                },
                            },
                            severity: match d.severity {
                                Some(lsp_types::DiagnosticSeverity::ERROR) => {
                                    DiagnosticSeverity::Error
                                }
                                Some(lsp_types::DiagnosticSeverity::WARNING) => {
                                    DiagnosticSeverity::Warning
                                }
                                Some(lsp_types::DiagnosticSeverity::HINT) => {
                                    DiagnosticSeverity::Hint
                                }
                                _ => DiagnosticSeverity::Information,
                            },
                            message: d.message,
                        })
                        .collect();
                    let _ = tx_events.send(LspEvent::Diagnostics {
                        path: normalize_path(&path),
                        diagnostics,
                    });
                }
            }
            "$/progress" => {
                if let Some(value) = params.get("value") {
                    let kind = value.get("kind").and_then(Value::as_str).unwrap_or("");
                    match kind {
                        "begin" | "report" => {
                            let label = value
                                .get("title")
                                .or_else(|| value.get("message"))
                                .and_then(Value::as_str)
                                .unwrap_or("Indexing")
                                .to_string();
                            let _ = tx_events
                                .send(LspEvent::StatusChanged(LspStatus::Indexing(label)));
                        }
                        "end" => {
                            if initialized.load(Ordering::Relaxed) {
                                let _ = tx_events
                                    .send(LspEvent::StatusChanged(LspStatus::Ready));
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
}

fn extract_semantic_token_legend(init: &InitializeResult) -> Option<SemanticTokensLegend> {
    match init.capabilities.semantic_tokens_provider.as_ref()? {
        SemanticTokensServerCapabilities::SemanticTokensOptions(SemanticTokensOptions {
            legend,
            full,
            ..
        }) => {
            if matches!(
                full,
                Some(SemanticTokensFullOptions::Bool(true))
                    | Some(SemanticTokensFullOptions::Delta { .. })
            ) {
                Some(legend.clone())
            } else {
                None
            }
        }
        SemanticTokensServerCapabilities::SemanticTokensRegistrationOptions(opts) => {
            Some(opts.semantic_tokens_options.legend.clone())
        }
    }
}

/// Decodes LSP relative delta-encoded semantic tokens into absolute line/UTF-16 spans.
#[must_use]
pub fn decode_semantic_tokens(
    raw: &[lsp_types::SemanticToken],
    legend: &[String],
) -> Vec<SemanticTokenSpan> {
    let mut out = Vec::with_capacity(raw.len());
    let mut line = 0usize;
    let mut start_utf16 = 0usize;

    for tok in raw {
        if tok.delta_line > 0 {
            line += tok.delta_line as usize;
            start_utf16 = tok.delta_start as usize;
        } else {
            start_utf16 += tok.delta_start as usize;
        }
        let token_name = legend
            .get(tok.token_type as usize)
            .map(String::as_str)
            .unwrap_or("");
        if let Some(kind) = map_semantic_token_kind(token_name) {
            out.push(SemanticTokenSpan {
                line,
                start_utf16,
                len_utf16: tok.length as usize,
                kind,
            });
        }
    }
    out
}

fn map_semantic_token_kind(name: &str) -> Option<TokenKind> {
    match name {
        "keyword" | "modifier" => Some(TokenKind::Keyword),
        "type" | "struct" | "enum" | "interface" | "class" | "typeParameter" | "builtinType"
        | "typeAlias" | "union" | "namespace" => Some(TokenKind::Type),
        "function" | "method" => Some(TokenKind::Function),
        "macro" | "derive" | "deriveHelper" | "procMacro" => Some(TokenKind::Macro),
        "attribute" | "attributeBracket" => Some(TokenKind::Attribute),
        "lifetime" | "label" => Some(TokenKind::Lifetime),
        "string" | "character" | "formatSpecifier" | "escapeSequence" => Some(TokenKind::String),
        "number" => Some(TokenKind::Number),
        "comment" => Some(TokenKind::Comment),
        "operator" | "punctuation" => Some(TokenKind::Punctuation),
        _ => None,
    }
}

/// Converts a filesystem path into a clean `file://` LSP [`Uri`].
#[must_use]
pub fn path_to_lsp_uri(path: &Path) -> Option<Uri> {
    let clean = strip_windows_verbatim(path.canonicalize().unwrap_or_else(|_| path.to_path_buf()));
    let url = Url::from_file_path(&clean).ok()?;
    Uri::from_str(url.as_str()).ok()
}

/// Converts a `file://` LSP [`Uri`] back into a filesystem [`PathBuf`].
#[must_use]
pub fn lsp_uri_to_path(uri: &Uri) -> Option<PathBuf> {
    let url = Url::parse(uri.as_str()).ok()?;
    url.to_file_path().ok().map(strip_windows_verbatim)
}

fn strip_windows_verbatim(path: PathBuf) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        let s = path.to_string_lossy();
        if let Some(stripped) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(stripped);
        }
    }
    path
}

fn normalize_path(path: &Path) -> PathBuf {
    strip_windows_verbatim(path.canonicalize().unwrap_or_else(|_| path.to_path_buf()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_relative_delta_semantic_tokens() {
        let legend = vec![
            "keyword".to_string(),
            "struct".to_string(),
            "function".to_string(),
        ];
        let raw = vec![
            lsp_types::SemanticToken {
                delta_line: 0,
                delta_start: 0,
                length: 3,
                token_type: 0,
                token_modifiers_bitset: 0,
            },
            lsp_types::SemanticToken {
                delta_line: 0,
                delta_start: 4,
                length: 4,
                token_type: 2,
                token_modifiers_bitset: 0,
            },
            lsp_types::SemanticToken {
                delta_line: 2,
                delta_start: 4,
                length: 6,
                token_type: 1,
                token_modifiers_bitset: 0,
            },
        ];
        let decoded = decode_semantic_tokens(&raw, &legend);
        assert_eq!(decoded.len(), 3);
        assert_eq!(
            decoded[0],
            SemanticTokenSpan {
                line: 0,
                start_utf16: 0,
                len_utf16: 3,
                kind: TokenKind::Keyword
            }
        );
        assert_eq!(
            decoded[1],
            SemanticTokenSpan {
                line: 0,
                start_utf16: 4,
                len_utf16: 4,
                kind: TokenKind::Function
            }
        );
        assert_eq!(
            decoded[2],
            SemanticTokenSpan {
                line: 2,
                start_utf16: 4,
                len_utf16: 6,
                kind: TokenKind::Type
            }
        );
    }

    #[test]
    fn uri_roundtrips_windows_and_unix_paths() {
        let cwd = std::env::current_dir().unwrap();
        let uri = path_to_lsp_uri(&cwd).expect("cwd should convert to URI");
        let back = lsp_uri_to_path(&uri).expect("URI should convert back to path");
        assert_eq!(normalize_path(&cwd), normalize_path(&back));
    }
}
