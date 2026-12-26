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
    ClientCapabilities, CompletionClientCapabilities, CompletionContext, CompletionItem,
    CompletionItemCapability, CompletionItemKind, CompletionParams, CompletionResponse,
    CompletionTextEdit, CompletionTriggerKind, DidChangeTextDocumentParams,
    DidCloseTextDocumentParams, DidOpenTextDocumentParams, DidSaveTextDocumentParams,
    DocumentFormattingParams, DocumentSymbol, DocumentSymbolClientCapabilities,
    DocumentSymbolParams, DocumentSymbolResponse, Documentation,
    DynamicRegistrationClientCapabilities, FormattingOptions, GotoDefinitionParams,
    GotoDefinitionResponse, Hover, HoverClientCapabilities, HoverContents, HoverParams,
    InitializeParams, InitializeResult, InsertTextFormat, MarkupKind, Position,
    PublishDiagnosticsClientCapabilities, PublishDiagnosticsParams,
    SemanticTokensClientCapabilities, SemanticTokensFullOptions, SemanticTokensLegend,
    SemanticTokensOptions, SemanticTokensParams, SemanticTokensResult,
    SemanticTokensServerCapabilities, SymbolKind, TextDocumentClientCapabilities,
    TextDocumentContentChangeEvent, TextDocumentIdentifier, TextDocumentItem,
    TextDocumentPositionParams, TextDocumentSyncClientCapabilities, TextEdit, TokenFormat, Uri,
    VersionedTextDocumentIdentifier, WindowClientCapabilities, WorkspaceFolder,
};
use serde_json::{Value, json};
use url::Url;

use crate::editor::{
    DocumentSymbolCategory, DocumentSymbolItem, TextPosition, TextRange, TokenKind,
};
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

/// Simplified completion item kind for editor badge rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionKind {
    Function,
    Method,
    Field,
    Variable,
    Struct,
    Enum,
    Trait,
    Module,
    Macro,
    Keyword,
    Constant,
    TypeParam,
    Snippet,
    Other,
}

impl CompletionKind {
    #[must_use]
    pub const fn badge(self) -> &'static str {
        match self {
            Self::Function => "fn",
            Self::Method => "mth",
            Self::Field => "fld",
            Self::Variable => "var",
            Self::Struct => "str",
            Self::Enum => "enm",
            Self::Trait => "trt",
            Self::Module => "mod",
            Self::Macro => "mac",
            Self::Keyword => "kw",
            Self::Constant => "cst",
            Self::TypeParam => "typ",
            Self::Snippet => "snp",
            Self::Other => "sym",
        }
    }
}

/// A UTF-16 text edit returned by LSP (for completion `textEdit` and `additionalTextEdits`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LspTextEdit {
    pub range: TextRange,
    pub new_text: String,
}

/// A single code completion candidate from `rust-analyzer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LspCompletionItem {
    pub label: String,
    pub filter_text: String,
    pub sort_text: String,
    pub detail: Option<String>,
    pub documentation: Option<String>,
    pub kind: CompletionKind,
    pub insert_text: String,
    pub is_snippet: bool,
    pub text_edit: Option<LspTextEdit>,
    pub additional_text_edits: Vec<LspTextEdit>,
}

/// A file path + UTF-16 range target returned by `textDocument/definition`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LspLocation {
    pub path: PathBuf,
    pub range: TextRange,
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
    Completions {
        request_id: u64,
        items: Vec<LspCompletionItem>,
    },
    Hover {
        request_id: u64,
        text: Option<String>,
    },
    Definition {
        request_id: u64,
        location: Option<LspLocation>,
    },
    Formatting {
        request_id: u64,
        edits: Result<Vec<LspTextEdit>, String>,
    },
    DocumentSymbols {
        request_id: u64,
        path: PathBuf,
        symbols: Vec<DocumentSymbolItem>,
    },
}

#[derive(Debug)]
enum PendingRequest {
    Initialize,
    SemanticTokens(PathBuf),
    Completion,
    Hover,
    Definition,
    Formatting,
    DocumentSymbols(PathBuf),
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
    /// Attempts to locate a working `rust-analyzer` executable via:
    /// 1. `REPLICANT_RUST_ANALYZER` environment variable
    /// 2. `rustup which rust-analyzer`
    /// 3. `rust-analyzer` on `PATH`
    /// 4. Standalone `rust-analyzer` installed by common IDEs (VS Code, Antigravity, Cursor, Zed)
    #[must_use]
    pub fn discover_rust_analyzer() -> Option<PathBuf> {
        // 1. Explicit override via environment variable
        if let Some(env_path) = std::env::var_os("REPLICANT_RUST_ANALYZER") {
            let p = PathBuf::from(env_path);
            if probe_rust_analyzer(&p) {
                return Some(p);
            }
        }

        // 2. Try `rustup which rust-analyzer`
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
            if p.is_file() && probe_rust_analyzer(&p) {
                return Some(p);
            }
        }

        // 3. Fallback to `rust-analyzer` on PATH
        let path_bin = PathBuf::from("rust-analyzer");
        if probe_rust_analyzer(&path_bin) {
            return Some(path_bin);
        }

        // 4. Fallback to standalone `rust-analyzer` bundled by common editors
        for candidate in discover_editor_rust_analyzers() {
            if probe_rust_analyzer(&candidate) {
                return Some(candidate);
            }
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

    /// Requests code completions at `pos` (UTF-16) and returns the JSON-RPC request ID.
    pub fn request_completion(
        &self,
        path: &Path,
        pos: TextPosition,
        trigger_character: Option<String>,
    ) -> Option<u64> {
        if !self.is_initialized() {
            return None;
        }
        let uri = path_to_lsp_uri(path)?;
        let context = Some(CompletionContext {
            trigger_kind: if trigger_character.is_some() {
                CompletionTriggerKind::TRIGGER_CHARACTER
            } else {
                CompletionTriggerKind::INVOKED
            },
            trigger_character,
        });
        let params = CompletionParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri },
                position: Position::new(pos.line as u32, pos.col_utf16 as u32),
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
            context,
        };
        Some(self.send_request("textDocument/completion", params, PendingRequest::Completion))
    }

    /// Requests hover type/documentation info at `pos` (UTF-16).
    pub fn request_hover(&self, path: &Path, pos: TextPosition) -> Option<u64> {
        if !self.is_initialized() {
            return None;
        }
        let uri = path_to_lsp_uri(path)?;
        let params = HoverParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri },
                position: Position::new(pos.line as u32, pos.col_utf16 as u32),
            },
            work_done_progress_params: Default::default(),
        };
        Some(self.send_request("textDocument/hover", params, PendingRequest::Hover))
    }

    /// Requests go-to-definition at `pos` (UTF-16).
    pub fn request_definition(&self, path: &Path, pos: TextPosition) -> Option<u64> {
        if !self.is_initialized() {
            return None;
        }
        let uri = path_to_lsp_uri(path)?;
        let params = GotoDefinitionParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri },
                position: Position::new(pos.line as u32, pos.col_utf16 as u32),
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        };
        Some(self.send_request("textDocument/definition", params, PendingRequest::Definition))
    }

    /// Requests full-document formatting via `textDocument/formatting`.
    pub fn request_formatting(
        &self,
        path: &Path,
        tab_size: u32,
        insert_spaces: bool,
    ) -> Option<u64> {
        if !self.is_initialized() {
            return None;
        }
        let uri = path_to_lsp_uri(path)?;
        let params = DocumentFormattingParams {
            text_document: TextDocumentIdentifier { uri },
            options: FormattingOptions {
                tab_size,
                insert_spaces,
                properties: HashMap::new(),
                trim_trailing_whitespace: Some(true),
                insert_final_newline: Some(true),
                trim_final_newlines: Some(true),
            },
            work_done_progress_params: Default::default(),
        };
        Some(self.send_request("textDocument/formatting", params, PendingRequest::Formatting))
    }

    /// Requests full-document symbols via `textDocument/documentSymbol`.
    pub fn request_document_symbols(&self, path: &Path) -> Option<u64> {
        if !self.is_initialized() {
            return None;
        }
        let uri = path_to_lsp_uri(path)?;
        let params = DocumentSymbolParams {
            text_document: TextDocumentIdentifier { uri },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        };
        Some(self.send_request(
            "textDocument/documentSymbol",
            params,
            PendingRequest::DocumentSymbols(normalize_path(path)),
        ))
    }

    /// Cancels an in-flight LSP request by ID.
    pub fn cancel_request(&self, id: u64) {
        if let Ok(mut map) = self.pending.lock() {
            map.remove(&id);
        }
        self.send_notification("$/cancelRequest", json!({ "id": id }));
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
                completion: Some(CompletionClientCapabilities {
                    completion_item: Some(CompletionItemCapability {
                        snippet_support: Some(true),
                        documentation_format: Some(vec![MarkupKind::PlainText, MarkupKind::Markdown]),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                hover: Some(HoverClientCapabilities {
                    content_format: Some(vec![MarkupKind::PlainText, MarkupKind::Markdown]),
                    ..Default::default()
                }),
                formatting: Some(DynamicRegistrationClientCapabilities {
                    dynamic_registration: Some(false),
                }),
                document_symbol: Some(DocumentSymbolClientCapabilities {
                    dynamic_registration: Some(false),
                    hierarchical_document_symbol_support: Some(true),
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
    ) -> u64 {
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
        id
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
        if let Some(err) = msg.get("error") {
            log::warn!("[lsp] request {id} ({req:?}) returned error: {err}");
            match req {
                PendingRequest::Completion => {
                    let _ = tx_events.send(LspEvent::Completions {
                        request_id: id,
                        items: Vec::new(),
                    });
                }
                PendingRequest::Hover => {
                    let _ = tx_events.send(LspEvent::Hover {
                        request_id: id,
                        text: None,
                    });
                }
                PendingRequest::Definition => {
                    let _ = tx_events.send(LspEvent::Definition {
                        request_id: id,
                        location: None,
                    });
                }
                PendingRequest::Formatting => {
                    let msg_str = err
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("LSP formatting error")
                        .to_string();
                    let _ = tx_events.send(LspEvent::Formatting {
                        request_id: id,
                        edits: Err(msg_str),
                    });
                }
                PendingRequest::DocumentSymbols(path) => {
                    let _ = tx_events.send(LspEvent::DocumentSymbols {
                        request_id: id,
                        path,
                        symbols: Vec::new(),
                    });
                }
                _ => {}
            }
            return;
        }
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
            PendingRequest::Completion => {
                let items = match serde_json::from_value::<Option<CompletionResponse>>(result) {
                    Ok(Some(CompletionResponse::Array(arr))) => arr,
                    Ok(Some(CompletionResponse::List(list))) => list.items,
                    _ => Vec::new(),
                };
                let converted = items.into_iter().map(convert_completion_item).collect();
                let _ = tx_events.send(LspEvent::Completions {
                    request_id: id,
                    items: converted,
                });
            }
            PendingRequest::Hover => {
                let text = serde_json::from_value::<Option<Hover>>(result)
                    .ok()
                    .flatten()
                    .and_then(|h| extract_hover_text(h.contents));
                let _ = tx_events.send(LspEvent::Hover {
                    request_id: id,
                    text,
                });
            }
            PendingRequest::Definition => {
                let location = serde_json::from_value::<Option<GotoDefinitionResponse>>(result)
                    .ok()
                    .flatten()
                    .and_then(extract_first_definition);
                let _ = tx_events.send(LspEvent::Definition {
                    request_id: id,
                    location,
                });
            }
            PendingRequest::Formatting => {
                let edits = convert_formatting_response(result);
                let _ = tx_events.send(LspEvent::Formatting {
                    request_id: id,
                    edits,
                });
            }
            PendingRequest::DocumentSymbols(path) => {
                let symbols = convert_document_symbols_response(result);
                let _ = tx_events.send(LspEvent::DocumentSymbols {
                    request_id: id,
                    path,
                    symbols,
                });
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

fn probe_rust_analyzer(binary: &Path) -> bool {
    let mut cmd = Command::new(binary);
    cmd.arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd.status().is_ok_and(|s| s.success())
}

fn discover_editor_rust_analyzers() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    let bin_name = if cfg!(target_os = "windows") {
        "rust-analyzer.exe"
    } else {
        "rust-analyzer"
    };

    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from);

    if let Some(home) = home {
        for ext_root in [
            home.join(".vscode").join("extensions"),
            home.join(".antigravity").join("extensions"),
            home.join(".cursor").join("extensions"),
        ] {
            if let Ok(entries) = std::fs::read_dir(&ext_root) {
                let mut matches: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with("rust-lang.rust-analyzer-"))
                    })
                    .map(|p| p.join("server").join(bin_name))
                    .filter(|p| p.is_file())
                    .collect();
                // Prefer newest version directory first.
                matches.sort_by(|a, b| b.cmp(a));
                candidates.extend(matches);
            }
        }
    }

    #[cfg(target_os = "windows")]
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
        let zed_ra = local_app_data
            .join("Zed")
            .join("languages")
            .join("rust-analyzer");
        if let Ok(entries) = std::fs::read_dir(&zed_ra) {
            let mut matches: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path().join(bin_name))
                .filter(|p| p.is_file())
                .collect();
            matches.sort_by(|a, b| b.cmp(a));
            candidates.extend(matches);
        }
    }

    candidates
}

fn convert_completion_item(item: CompletionItem) -> LspCompletionItem {
    let kind = match item.kind {
        Some(CompletionItemKind::FUNCTION) => CompletionKind::Function,
        Some(CompletionItemKind::METHOD) => CompletionKind::Method,
        Some(CompletionItemKind::FIELD | CompletionItemKind::PROPERTY) => CompletionKind::Field,
        Some(CompletionItemKind::VARIABLE) => CompletionKind::Variable,
        Some(CompletionItemKind::STRUCT | CompletionItemKind::CLASS) => CompletionKind::Struct,
        Some(CompletionItemKind::ENUM | CompletionItemKind::ENUM_MEMBER) => CompletionKind::Enum,
        Some(CompletionItemKind::INTERFACE) => CompletionKind::Trait,
        Some(CompletionItemKind::MODULE) => CompletionKind::Module,
        Some(CompletionItemKind::KEYWORD) => CompletionKind::Keyword,
        Some(CompletionItemKind::CONSTANT) => CompletionKind::Constant,
        Some(CompletionItemKind::TYPE_PARAMETER) => CompletionKind::TypeParam,
        Some(CompletionItemKind::SNIPPET) => CompletionKind::Snippet,
        Some(CompletionItemKind::EVENT | CompletionItemKind::OPERATOR) => CompletionKind::Macro,
        _ => {
            if item.label.ends_with('!') || item.label.contains("!(") {
                CompletionKind::Macro
            } else {
                CompletionKind::Other
            }
        }
    };

    let is_snippet = item.insert_text_format == Some(InsertTextFormat::SNIPPET);
    let insert_text = item.insert_text.unwrap_or_else(|| item.label.clone());
    let filter_text = item.filter_text.unwrap_or_else(|| item.label.clone());
    let sort_text = item.sort_text.unwrap_or_else(|| item.label.clone());

    let text_edit = item.text_edit.map(|te| match te {
        CompletionTextEdit::Edit(e) => LspTextEdit {
            range: lsp_range_to_text_range(e.range),
            new_text: e.new_text,
        },
        CompletionTextEdit::InsertAndReplace(ir) => LspTextEdit {
            range: lsp_range_to_text_range(ir.replace),
            new_text: ir.new_text,
        },
    });

    let additional_text_edits = item
        .additional_text_edits
        .unwrap_or_default()
        .into_iter()
        .map(|e| LspTextEdit {
            range: lsp_range_to_text_range(e.range),
            new_text: e.new_text,
        })
        .collect();

    let documentation = item.documentation.map(|doc| match doc {
        Documentation::String(s) => s,
        Documentation::MarkupContent(m) => m.value,
    });

    LspCompletionItem {
        label: item.label,
        filter_text,
        sort_text,
        detail: item.detail,
        documentation,
        kind,
        insert_text,
        is_snippet,
        text_edit,
        additional_text_edits,
    }
}

fn extract_hover_text(contents: HoverContents) -> Option<String> {
    let raw = match contents {
        HoverContents::Scalar(ms) => marked_string_to_text(ms),
        HoverContents::Array(arr) => arr
            .into_iter()
            .map(marked_string_to_text)
            .collect::<Vec<_>>()
            .join("\n"),
        HoverContents::Markup(m) => m.value,
    };
    let trimmed = raw.trim().to_string();
    (!trimmed.is_empty()).then_some(trimmed)
}

fn marked_string_to_text(ms: lsp_types::MarkedString) -> String {
    match ms {
        lsp_types::MarkedString::String(s) => s,
        lsp_types::MarkedString::LanguageString(ls) => ls.value,
    }
}

fn extract_first_definition(resp: GotoDefinitionResponse) -> Option<LspLocation> {
    match resp {
        GotoDefinitionResponse::Scalar(loc) => Some(LspLocation {
            path: lsp_uri_to_path(&loc.uri)?,
            range: lsp_range_to_text_range(loc.range),
        }),
        GotoDefinitionResponse::Array(locs) => {
            let loc = locs.into_iter().next()?;
            Some(LspLocation {
                path: lsp_uri_to_path(&loc.uri)?,
                range: lsp_range_to_text_range(loc.range),
            })
        }
        GotoDefinitionResponse::Link(links) => {
            let link = links.into_iter().next()?;
            Some(LspLocation {
                path: lsp_uri_to_path(&link.target_uri)?,
                range: lsp_range_to_text_range(link.target_selection_range),
            })
        }
    }
}

fn lsp_range_to_text_range(r: lsp_types::Range) -> TextRange {
    TextRange {
        start: TextPosition {
            line: r.start.line as usize,
            col_utf16: r.start.character as usize,
        },
        end: TextPosition {
            line: r.end.line as usize,
            col_utf16: r.end.character as usize,
        },
    }
}

fn convert_formatting_response(result: Value) -> Result<Vec<LspTextEdit>, String> {
    let raw = serde_json::from_value::<Option<Vec<TextEdit>>>(result)
        .map_err(|e| format!("Failed to decode LSP formatting edits: {e}"))?;
    Ok(raw
        .unwrap_or_default()
        .into_iter()
        .map(|e| LspTextEdit {
            range: lsp_range_to_text_range(e.range),
            new_text: e.new_text,
        })
        .collect())
}

fn map_lsp_symbol_kind(kind: SymbolKind) -> DocumentSymbolCategory {
    match kind {
        SymbolKind::MODULE | SymbolKind::NAMESPACE | SymbolKind::PACKAGE => {
            DocumentSymbolCategory::Module
        }
        SymbolKind::STRUCT | SymbolKind::CLASS => DocumentSymbolCategory::Struct,
        SymbolKind::ENUM => DocumentSymbolCategory::Enum,
        SymbolKind::INTERFACE => DocumentSymbolCategory::Trait,
        SymbolKind::OBJECT => DocumentSymbolCategory::Impl,
        SymbolKind::FUNCTION => DocumentSymbolCategory::Function,
        SymbolKind::METHOD | SymbolKind::CONSTRUCTOR => DocumentSymbolCategory::Method,
        SymbolKind::FIELD | SymbolKind::PROPERTY | SymbolKind::ENUM_MEMBER => {
            DocumentSymbolCategory::Field
        }
        SymbolKind::CONSTANT => DocumentSymbolCategory::Constant,
        SymbolKind::TYPE_PARAMETER => DocumentSymbolCategory::TypeAlias,
        _ => DocumentSymbolCategory::Other,
    }
}

fn flatten_document_symbols(
    symbols: Vec<DocumentSymbol>,
    container: Option<&str>,
    out: &mut Vec<DocumentSymbolItem>,
) {
    for sym in symbols {
        let range = lsp_range_to_text_range(sym.range);
        let sel = lsp_range_to_text_range(sym.selection_range).start;
        let category = map_lsp_symbol_kind(sym.kind);
        let name = sym.name;
        out.push(DocumentSymbolItem {
            name: name.clone(),
            detail: sym.detail.filter(|d| !d.is_empty()),
            container_name: container.map(str::to_string),
            category,
            selection_pos: sel,
            range,
        });
        if let Some(children) = sym.children {
            flatten_document_symbols(children, Some(&name), out);
        }
    }
}

fn convert_document_symbols_response(result: Value) -> Vec<DocumentSymbolItem> {
    let Ok(Some(resp)) = serde_json::from_value::<Option<DocumentSymbolResponse>>(result) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    match resp {
        DocumentSymbolResponse::Nested(nested) => {
            flatten_document_symbols(nested, None, &mut out);
        }
        DocumentSymbolResponse::Flat(flat) => {
            for info in flat {
                let range = lsp_range_to_text_range(info.location.range);
                out.push(DocumentSymbolItem {
                    name: info.name,
                    detail: None,
                    container_name: info.container_name.filter(|c| !c.is_empty()),
                    category: map_lsp_symbol_kind(info.kind),
                    selection_pos: range.start,
                    range,
                });
            }
        }
    }
    out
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

    #[test]
    fn decodes_formatting_text_edits_response() {
        let payload = json!([
            {
                "range": {
                    "start": { "line": 0, "character": 0 },
                    "end": { "line": 0, "character": 9 }
                },
                "newText": "fn main() {"
            }
        ]);
        let edits = convert_formatting_response(payload).expect("valid edits");
        assert_eq!(edits.len(), 1);
        assert_eq!(edits[0].new_text, "fn main() {");
        assert_eq!(edits[0].range.start, TextPosition { line: 0, col_utf16: 0 });
        assert_eq!(edits[0].range.end, TextPosition { line: 0, col_utf16: 9 });
    }

    #[test]
    fn decodes_nested_document_symbols_with_container_names() {
        let payload = json!([
            {
                "name": "Player",
                "kind": 23,
                "range": {
                    "start": { "line": 2, "character": 0 },
                    "end": { "line": 12, "character": 1 }
                },
                "selectionRange": {
                    "start": { "line": 2, "character": 11 },
                    "end": { "line": 2, "character": 17 }
                },
                "children": [
                    {
                        "name": "on_update",
                        "detail": "fn(&mut self, f32)",
                        "kind": 6,
                        "range": {
                            "start": { "line": 5, "character": 4 },
                            "end": { "line": 9, "character": 5 }
                        },
                        "selectionRange": {
                            "start": { "line": 5, "character": 11 },
                            "end": { "line": 5, "character": 20 }
                        }
                    }
                ]
            }
        ]);
        let syms = convert_document_symbols_response(payload);
        assert_eq!(syms.len(), 2);
        assert_eq!(syms[0].name, "Player");
        assert_eq!(syms[0].category, DocumentSymbolCategory::Struct);
        assert_eq!(syms[0].container_name, None);
        assert_eq!(syms[1].name, "on_update");
        assert_eq!(syms[1].category, DocumentSymbolCategory::Method);
        assert_eq!(syms[1].container_name.as_deref(), Some("Player"));
        assert_eq!(
            syms[1].selection_pos,
            TextPosition {
                line: 5,
                col_utf16: 11
            }
        );

        let empty = convert_formatting_response(Value::Null).expect("null means no edits");
        assert!(empty.is_empty());
    }

    #[test]
    #[ignore = "spawns real rust-analyzer against scripts/ workspace"]
    fn live_rust_analyzer_completes_script_world_dot() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let scripts_root = manifest_dir
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("scripts");
        let file = scripts_root.join("src").join("ecs_system.rs");
        assert!(file.is_file(), "expected {}", file.display());

        let client = LspClient::start(scripts_root).expect("rust-analyzer should start");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);

        // Wait for initialize -> Ready
        while !client.is_initialized() {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for rust-analyzer initialize"
            );
            let _ = client.poll_events();
            std::thread::sleep(std::time::Duration::from_millis(50));
        }

        let original = std::fs::read_to_string(&file).unwrap();
        client.did_open(&file, 0, original.clone());

        // Wait until rust-analyzer finishes initial indexing and returns real completions for `world.`
        let edited = original.replace(
            "let dt = world.time().fixed_delta_seconds;",
            "let dt = world.time().fixed_delta_seconds;\n    world.",
        );
        client.did_change(&file, 1, edited.clone());
        let line_idx = edited
            .lines()
            .position(|l| l.trim() == "world.")
            .expect("inserted world. line");
        let col_utf16 = edited.lines().nth(line_idx).unwrap().encode_utf16().count();

        let mut got_labels: Vec<String> = Vec::new();
        while std::time::Instant::now() < deadline {
            let req_id = client
                .request_completion(
                    &file,
                    TextPosition {
                        line: line_idx,
                        col_utf16,
                    },
                    Some(".".to_string()),
                )
                .unwrap();

            let wait_req = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while std::time::Instant::now() < wait_req {
                for ev in client.poll_events() {
                    if let LspEvent::Completions { request_id, items } = ev
                        && request_id == req_id
                    {
                        got_labels = items.into_iter().map(|i| i.label).collect();
                        break;
                    }
                }
                if !got_labels.is_empty() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            if got_labels.iter().any(|l| l.contains("time")) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(300));
        }

        eprintln!("Completions for `world.`: {:?}", &got_labels[..got_labels.len().min(15)]);
        assert!(
            got_labels.iter().any(|l| l.contains("time")),
            "expected ScriptWorld::time in completions, got: {got_labels:?}"
        );
    }
}
