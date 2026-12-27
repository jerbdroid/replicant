//! Integrated GPUI Rust Script Editor panel with multi-file tabs, Rope-backed editing,
//! pure-Rust syntax highlighting, and Ctrl+S save-and-build integration.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant};

use gpui::{
    ClipboardItem, ClipboardKind, Context, CursorStyle, EventEmitter, FocusHandle, HighlightStyle, Hsla,
    InteractiveElement, IntoElement, KeyDownEvent, ModifiersChangedEvent, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, Render, ScrollHandle,
    ScrollStrategy, StatefulInteractiveElement, Styled, StyledText, Task, TextLayout,
    UnderlineStyle, UniformListScrollHandle, Window, div, px, rgb, rgba, uniform_list,
};

use crate::editor::highlight::utf16_col_to_byte;
use crate::editor::{
    DocumentSymbolItem, RustHighlighter, ScriptDocument, SearchMatch, SearchOptions, TextPosition,
    apply_completion, apply_lsp_text_edits, extract_local_symbols, filter_completions,
    find_matches, format_rust_with_rustfmt, line_match_byte_ranges, nearest_match_index,
    replace_all_in_text,
};
use crate::host::EngineHost;
use crate::lsp::{
    CompletionKind, DiagnosticSeverity, LspClient, LspCompletionItem, LspDiagnostic, LspEvent,
    LspStatus,
};
use crate::ui::{EditorChanged, ScriptFileRenamed};
use crate::ui::cursor::CursorBlink;
use crate::ui::inline_text_input::{InlineInputAction, InlineTextInput};

#[cfg(target_os = "windows")]
const MONO_FONT: &str = "Consolas";
#[cfg(target_os = "macos")]
const MONO_FONT: &str = "Menlo";
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
const MONO_FONT: &str = "monospace";

const LINE_HEIGHT_PX: f32 = 20.0;
const MAX_VISIBLE_COMPLETIONS: usize = 8;
const HOVER_DWELL_MS: u64 = 350;
const HOVER_DISMISS_GRACE_MS: u64 = 180;
const FORMAT_ON_SAVE_LSP_TIMEOUT_SECS: u64 = 2;

struct PendingFormatRequest {
    id: u64,
    path: PathBuf,
    version: i32,
    save_after_format: bool,
    lsp_req_id: Option<u64>,
    started_at: Instant,
}

struct CompletionState {
    trigger_line: usize,
    prefix_start_char: usize,
    items: Vec<LspCompletionItem>,
    filtered: Vec<usize>,
    selected: usize,
}

struct HoverPopupState {
    line: usize,
    col: usize,
    text: String,
}

struct PendingMouseHover {
    line: usize,
    col: usize,
    moved_at: Instant,
    requested: bool,
}

struct TabRenameState {
    tab_index: usize,
    input: InlineTextInput,
}

struct BufferSearchState {
    query_input: InlineTextInput,
    replace_input: InlineTextInput,
    replace_open: bool,
    options: SearchOptions,
    matches: Vec<SearchMatch>,
    active_match: Option<usize>,
    error: Option<String>,
    anchor_char: usize,
    doc_path: PathBuf,
    doc_version: i32,
}

struct OpenScriptTab {
    doc: ScriptDocument,
    highlighter: RustHighlighter,
}

impl OpenScriptTab {
    fn new(doc: ScriptDocument) -> Self {
        let mut highlighter = RustHighlighter::new();
        highlighter.sync(&doc);
        Self { doc, highlighter }
    }
}

/// GPUI panel providing multi-tab Rust script editing with live syntax highlighting,
/// `rust-analyzer` LSP diagnostics/semantic tokens, and save-to-build integration.
pub struct ScriptEditorPanel {
    host: Rc<RefCell<EngineHost>>,
    focus_handle: FocusHandle,
    rename_focus_handle: FocusHandle,
    search_focus_handle: FocusHandle,
    replace_focus_handle: FocusHandle,
    tab_rename: Option<TabRenameState>,
    search: Option<BufferSearchState>,
    last_search_query: String,
    last_search_options: SearchOptions,
    search_selecting: bool,
    replace_selecting: bool,
    tabs: Vec<OpenScriptTab>,
    active_tab: usize,
    scroll_handle: UniformListScrollHandle,
    line_layouts: Rc<RefCell<HashMap<usize, TextLayout>>>,
    is_selecting: bool,
    cursor_blink: CursorBlink,
    last_error: Option<String>,
    lsp: Option<LspClient>,
    lsp_attempted: bool,
    lsp_synced_open_tabs: bool,
    lsp_status: LspStatus,
    diagnostics: HashMap<PathBuf, Vec<LspDiagnostic>>,
    pending_lsp_sync: Option<Instant>,
    completion: Option<CompletionState>,
    active_completion_req: Option<u64>,
    active_hover_req: Option<u64>,
    active_hover_target: Option<(usize, usize)>,
    active_def_req: Option<u64>,
    active_doc_symbols_req: Option<u64>,
    cached_lsp_symbols: Option<(PathBuf, i32, Vec<DocumentSymbolItem>)>,
    hover: Option<HoverPopupState>,
    hover_scroll_handle: ScrollHandle,
    hover_mouse_inside_popup: bool,
    hover_dismiss_at: Option<Instant>,
    pending_mouse_hover: Option<PendingMouseHover>,
    ctrl_hover_symbol: Option<(usize, Range<usize>)>,
    last_mouse_line_col: Option<(usize, usize)>,
    format_on_save: bool,
    next_format_id: u64,
    pending_format: Option<PendingFormatRequest>,
    _format_task: Option<Task<()>>,
    _lsp_poll_task: Option<Task<()>>,
}

impl EventEmitter<EditorChanged> for ScriptEditorPanel {}
impl EventEmitter<ScriptFileRenamed> for ScriptEditorPanel {}

impl ScriptEditorPanel {
    pub fn new(host: Rc<RefCell<EngineHost>>, cx: &mut Context<Self>) -> Self {
        Self {
            host,
            focus_handle: cx.focus_handle(),
            rename_focus_handle: cx.focus_handle(),
            search_focus_handle: cx.focus_handle(),
            replace_focus_handle: cx.focus_handle(),
            tab_rename: None,
            search: None,
            last_search_query: String::new(),
            last_search_options: SearchOptions::default(),
            search_selecting: false,
            replace_selecting: false,
            tabs: Vec::new(),
            active_tab: 0,
            scroll_handle: UniformListScrollHandle::new(),
            line_layouts: Rc::new(RefCell::new(HashMap::new())),
            is_selecting: false,
            cursor_blink: CursorBlink::new(),
            last_error: None,
            lsp: None,
            lsp_attempted: false,
            lsp_synced_open_tabs: false,
            lsp_status: LspStatus::Stopped,
            diagnostics: HashMap::new(),
            pending_lsp_sync: None,
            completion: None,
            active_completion_req: None,
            active_hover_req: None,
            active_hover_target: None,
            active_def_req: None,
            active_doc_symbols_req: None,
            cached_lsp_symbols: None,
            hover: None,
            hover_scroll_handle: ScrollHandle::new(),
            hover_mouse_inside_popup: false,
            hover_dismiss_at: None,
            pending_mouse_hover: None,
            ctrl_hover_symbol: None,
            last_mouse_line_col: None,
            format_on_save: true,
            next_format_id: 1,
            pending_format: None,
            _format_task: None,
            _lsp_poll_task: None,
        }
    }

    #[must_use]
    pub const fn format_on_save(&self) -> bool {
        self.format_on_save
    }

    pub fn set_format_on_save(&mut self, enabled: bool) {
        self.format_on_save = enabled;
    }

    fn ensure_lsp_started(&mut self, file_path: &Path, cx: &mut Context<Self>) {
        if self.lsp_attempted {
            return;
        }
        self.lsp_attempted = true;

        let workspace_root = find_cargo_root(file_path).or_else(|| {
            self.host
                .borrow_mut()
                .ensure_scripts_crate()
                .ok()
                .and_then(|m| m.parent().map(Path::to_path_buf))
        });

        let Some(root) = workspace_root else {
            self.lsp_status = LspStatus::Unavailable("No scripts/Cargo.toml found".to_string());
            return;
        };

        match LspClient::start(root) {
            Ok(client) => {
                self.lsp = Some(client);
                self.lsp_status = LspStatus::Starting;
                let task = cx.spawn(async move |weak, cx| {
                    loop {
                        cx.background_executor()
                            .timer(Duration::from_millis(60))
                            .await;
                        let keep_going = weak
                            .update(cx, |panel, cx| {
                                panel.poll_lsp(cx);
                            })
                            .is_ok();
                        if !keep_going {
                            break;
                        }
                    }
                });
                self._lsp_poll_task = Some(task);
            }
            Err(err) => {
                log::warn!("rust-analyzer unavailable: {err}");
                self.lsp_status = LspStatus::Unavailable(err);
            }
        }
    }

    fn poll_lsp(&mut self, cx: &mut Context<Self>) {
        let mut changed = false;

        // Flush debounced document changes to rust-analyzer.
        if let Some(since) = self.pending_lsp_sync
            && since.elapsed() >= Duration::from_millis(150)
        {
            self.pending_lsp_sync = None;
            self.flush_active_tab_to_lsp();
        }

        // Dismiss hover after grace period once mouse leaves both the token and the popup.
        if !self.hover_mouse_inside_popup
            && let Some(since) = self.hover_dismiss_at
            && since.elapsed() >= Duration::from_millis(HOVER_DISMISS_GRACE_MS)
        {
            self.hover_dismiss_at = None;
            if self.hover.take().is_some() {
                changed = true;
            }
        }

        // Auto-trigger hover after mouse dwells over a token.
        if self.completion.is_none()
            && !self.hover_mouse_inside_popup
            && self.lsp_status == LspStatus::Ready
            && let Some(pending) = self.pending_mouse_hover.as_mut()
            && !pending.requested
            && pending.moved_at.elapsed() >= Duration::from_millis(HOVER_DWELL_MS)
        {
            pending.requested = true;
            let (line, col) = (pending.line, pending.col);
            self.trigger_hover_at(line, col);
        }

        // Guard format-on-save LSP requests against hanging if rust-analyzer is busy.
        if let Some(req) = &self.pending_format
            && req.save_after_format
            && req.lsp_req_id.is_some()
            && req.started_at.elapsed() >= Duration::from_secs(FORMAT_ON_SAVE_LSP_TIMEOUT_SECS)
        {
            let req = self.pending_format.take().unwrap();
            if let Some(lsp_id) = req.lsp_req_id
                && let Some(client) = self.lsp.as_ref()
            {
                client.cancel_request(lsp_id);
            }
            log::warn!(
                "LSP formatting timed out after {}s during save; saving without formatting",
                FORMAT_ON_SAVE_LSP_TIMEOUT_SECS
            );
            self.commit_save_and_build_path(&req.path, false, cx);
            changed = true;
        }

        let events = match self.lsp.as_ref() {
            Some(client) => client.poll_events(),
            None => return,
        };

        for ev in events {
            match ev {
                LspEvent::StatusChanged(status) => {
                    self.lsp_status = status.clone();
                    if status == LspStatus::Ready
                        && !self.lsp_synced_open_tabs
                        && let Some(client) = self.lsp.as_ref()
                    {
                        self.lsp_synced_open_tabs = true;
                        for tab in &self.tabs {
                            client.did_open(tab.doc.path(), tab.doc.version(), tab.doc.text());
                            client.request_semantic_tokens(tab.doc.path());
                        }
                    }
                    changed = true;
                }
                LspEvent::Diagnostics { path, diagnostics } => {
                    self.diagnostics.insert(normalize_path(&path), diagnostics);
                    changed = true;
                }
                LspEvent::SemanticTokens { path, tokens } => {
                    let norm = normalize_path(&path);
                    for tab in &mut self.tabs {
                        if normalize_path(tab.doc.path()) == norm {
                            tab.highlighter.set_semantic_tokens(&tab.doc, &tokens);
                            changed = true;
                        }
                    }
                }
                LspEvent::Completions { request_id, items } => {
                    if self.active_completion_req == Some(request_id) {
                        self.active_completion_req = None;
                        if items.is_empty() {
                            self.completion = None;
                        } else if let Some(tab) = self.tabs.get(self.active_tab) {
                            let (line, _) = tab.doc.cursor_line_col();
                            let prefix_start = identifier_prefix_start(&tab.doc);
                            let prefix = slice_doc_chars(&tab.doc, prefix_start, tab.doc.cursor_char());
                            let filtered = filter_completions(&items, &prefix);
                            if filtered.is_empty() {
                                self.completion = None;
                            } else {
                                self.completion = Some(CompletionState {
                                    trigger_line: line,
                                    prefix_start_char: prefix_start,
                                    items,
                                    filtered,
                                    selected: 0,
                                });
                            }
                        }
                        changed = true;
                    }
                }
                LspEvent::Hover { request_id, text } => {
                    if self.active_hover_req == Some(request_id) {
                        self.active_hover_req = None;
                        let target = self.active_hover_target.take();
                        self.hover_dismiss_at = None;
                        self.hover_mouse_inside_popup = false;
                        self.hover_scroll_handle = ScrollHandle::new();
                        self.hover = match (text, target) {
                            (Some(t), Some((line, col))) => Some(HoverPopupState {
                                line,
                                col,
                                text: t,
                            }),
                            _ => None,
                        };
                        changed = true;
                    }
                }
                LspEvent::Definition {
                    request_id,
                    location,
                } => {
                    if self.active_def_req == Some(request_id) {
                        self.active_def_req = None;
                        if let Some(loc) = location
                            && self.open_file(loc.path, None, cx).is_ok()
                            && let Some(tab) = self.active_tab_mut()
                        {
                            let target = tab.doc.lsp_position_to_char(loc.range.start);
                            tab.doc.set_cursor(target, false);
                            self.ensure_cursor_visible();
                        }
                        changed = true;
                    }
                }
                LspEvent::Formatting { request_id, edits } => {
                    if self
                        .pending_format
                        .as_ref()
                        .is_some_and(|p| p.lsp_req_id == Some(request_id))
                    {
                        let req = self.pending_format.take().unwrap();
                        self.handle_lsp_formatting_result(req, edits, cx);
                        changed = true;
                    }
                }
                LspEvent::DocumentSymbols {
                    request_id,
                    path,
                    symbols,
                } => {
                    if self.active_doc_symbols_req == Some(request_id) {
                        self.active_doc_symbols_req = None;
                        if let Some(tab) = self.tabs.get(self.active_tab)
                            && normalize_path(tab.doc.path()) == path
                            && !symbols.is_empty()
                        {
                            self.cached_lsp_symbols = Some((path, tab.doc.version(), symbols));
                            cx.emit(EditorChanged);
                            changed = true;
                        }
                    }
                }
            }
        }

        if changed {
            cx.notify();
        }
    }

    fn trigger_completion(&mut self, trigger_char: Option<String>) {
        if self.pending_lsp_sync.take().is_some() {
            self.flush_active_tab_to_lsp();
        }
        let Some(client) = self.lsp.as_ref() else {
            return;
        };
        let Some(tab) = self.tabs.get(self.active_tab) else {
            return;
        };
        if let Some(prev) = self.active_completion_req.take() {
            client.cancel_request(prev);
        }
        let pos = tab.doc.char_to_lsp_position(tab.doc.cursor_char());
        self.active_completion_req = client.request_completion(tab.doc.path(), pos, trigger_char);
    }

    fn trigger_hover(&mut self) {
        let Some(tab) = self.tabs.get(self.active_tab) else {
            return;
        };
        let (line, col) = tab.doc.cursor_line_col();
        self.trigger_hover_at(line, col);
    }

    fn trigger_hover_at(&mut self, line: usize, col: usize) {
        if self.pending_lsp_sync.take().is_some() {
            self.flush_active_tab_to_lsp();
        }
        let Some(client) = self.lsp.as_ref() else {
            return;
        };
        let Some(tab) = self.tabs.get(self.active_tab) else {
            return;
        };
        if let Some(prev) = self.active_hover_req.take() {
            client.cancel_request(prev);
        }
        let char_idx = tab.doc.line_col_to_char(line, col);
        let pos = tab.doc.char_to_lsp_position(char_idx);
        self.active_hover_target = Some((line, col));
        self.active_hover_req = client.request_hover(tab.doc.path(), pos);
    }

    fn trigger_definition(&mut self) {
        if self.pending_lsp_sync.take().is_some() {
            self.flush_active_tab_to_lsp();
        }
        let Some(client) = self.lsp.as_ref() else {
            return;
        };
        let Some(tab) = self.tabs.get(self.active_tab) else {
            return;
        };
        if let Some(prev) = self.active_def_req.take() {
            client.cancel_request(prev);
        }
        let pos = tab.doc.char_to_lsp_position(tab.doc.cursor_char());
        self.active_def_req = client.request_definition(tab.doc.path(), pos);
    }

    fn cancel_pending_format(&mut self) {
        if let Some(req) = self.pending_format.take()
            && let Some(lsp_id) = req.lsp_req_id
            && let Some(client) = self.lsp.as_ref()
        {
            client.cancel_request(lsp_id);
        }
        self._format_task = None;
    }

    /// Formats the active script tab asynchronously (LSP `textDocument/formatting` when
    /// `rust-analyzer` is ready, falling back to `rustfmt` on a background thread).
    pub fn format_active(&mut self, cx: &mut Context<Self>) {
        self.trigger_format(false, cx);
    }

    fn trigger_format(&mut self, save_after_format: bool, cx: &mut Context<Self>) {
        if self.pending_lsp_sync.take().is_some() {
            self.flush_active_tab_to_lsp();
        }
        self.cancel_pending_format();

        let Some(tab) = self.tabs.get(self.active_tab) else {
            return;
        };
        let path = tab.doc.path().to_path_buf();
        let version = tab.doc.version();
        let source = tab.doc.text();
        let format_id = self.next_format_id;
        self.next_format_id = self.next_format_id.wrapping_add(1).max(1);

        if self.lsp_status == LspStatus::Ready
            && let Some(client) = self.lsp.as_ref()
            && let Some(lsp_req_id) = client.request_formatting(&path, 4, true)
        {
            self.pending_format = Some(PendingFormatRequest {
                id: format_id,
                path,
                version,
                save_after_format,
                lsp_req_id: Some(lsp_req_id),
                started_at: Instant::now(),
            });
            cx.notify();
            return;
        }

        self.start_rustfmt_fallback(format_id, path, version, source, save_after_format, cx);
    }

    fn start_rustfmt_fallback(
        &mut self,
        format_id: u64,
        path: PathBuf,
        version: i32,
        source: String,
        save_after_format: bool,
        cx: &mut Context<Self>,
    ) {
        self.pending_format = Some(PendingFormatRequest {
            id: format_id,
            path: path.clone(),
            version,
            save_after_format,
            lsp_req_id: None,
            started_at: Instant::now(),
        });

        let task = cx.spawn(async move |weak, cx| {
            let result = cx
                .background_executor()
                .spawn(async move { format_rust_with_rustfmt(&source, &path) })
                .await;
            let _ = weak.update(cx, |panel, cx| {
                panel.finish_rustfmt_format(format_id, result, cx);
            });
        });
        self._format_task = Some(task);
        cx.notify();
    }

    fn handle_lsp_formatting_result(
        &mut self,
        req: PendingFormatRequest,
        edits: Result<Vec<crate::lsp::LspTextEdit>, String>,
        cx: &mut Context<Self>,
    ) {
        let norm = normalize_path(&req.path);
        match edits {
            Ok(edits) => {
                if let Some(idx) = self
                    .tabs
                    .iter()
                    .position(|t| normalize_path(t.doc.path()) == norm)
                    && self.tabs[idx].doc.version() == req.version
                {
                    let tab = &mut self.tabs[idx];
                    let changed = apply_lsp_text_edits(&mut tab.doc, &edits);
                    if changed {
                        tab.highlighter.sync(&tab.doc);
                        if let Some(client) = self.lsp.as_ref() {
                            client.did_change(
                                tab.doc.path(),
                                tab.doc.version(),
                                tab.doc.text(),
                            );
                            client.request_semantic_tokens(tab.doc.path());
                        }
                        if idx == self.active_tab {
                            self.ensure_cursor_visible();
                        }
                    }
                    self.last_error = None;
                }
                if req.save_after_format {
                    self.commit_save_and_build_path(&req.path, false, cx);
                }
            }
            Err(err) => {
                log::debug!("LSP formatting failed ({err}); falling back to rustfmt");
                if let Some(tab) = self
                    .tabs
                    .iter()
                    .find(|t| normalize_path(t.doc.path()) == norm)
                    && tab.doc.version() == req.version
                {
                    let source = tab.doc.text();
                    self.start_rustfmt_fallback(
                        req.id,
                        req.path,
                        req.version,
                        source,
                        req.save_after_format,
                        cx,
                    );
                } else if req.save_after_format {
                    self.commit_save_and_build_path(&req.path, false, cx);
                }
            }
        }
    }

    fn finish_rustfmt_format(
        &mut self,
        format_id: u64,
        result: Result<String, String>,
        cx: &mut Context<Self>,
    ) {
        if !self
            .pending_format
            .as_ref()
            .is_some_and(|p| p.id == format_id)
        {
            return;
        }
        let req = self.pending_format.take().unwrap();
        self._format_task = None;

        let norm = normalize_path(&req.path);
        match result {
            Ok(formatted) => {
                if let Some(idx) = self
                    .tabs
                    .iter()
                    .position(|t| normalize_path(t.doc.path()) == norm)
                    && self.tabs[idx].doc.version() == req.version
                {
                    let tab = &mut self.tabs[idx];
                    let changed = tab
                        .doc
                        .replace_full_text_preserving_cursor(&formatted);
                    if changed {
                        tab.highlighter.sync(&tab.doc);
                        if let Some(client) = self.lsp.as_ref() {
                            client.did_change(
                                tab.doc.path(),
                                tab.doc.version(),
                                tab.doc.text(),
                            );
                            client.request_semantic_tokens(tab.doc.path());
                        }
                        if idx == self.active_tab {
                            self.ensure_cursor_visible();
                        }
                    }
                    self.last_error = None;
                }
                if req.save_after_format {
                    self.commit_save_and_build_path(&req.path, false, cx);
                }
            }
            Err(err) => {
                self.last_error = Some(err);
                if req.save_after_format {
                    // Format errors (e.g. syntax errors) must never block saving.
                    self.commit_save_and_build_path(&req.path, true, cx);
                }
            }
        }
        cx.notify();
    }

    fn dismiss_completion(&mut self) {
        if let Some(prev) = self.active_completion_req.take()
            && let Some(client) = self.lsp.as_ref()
        {
            client.cancel_request(prev);
        }
        self.completion = None;
    }

    fn accept_completion(&mut self, filtered_idx: usize, cx: &mut Context<Self>) -> bool {
        let Some(comp) = self.completion.take() else {
            return false;
        };
        let Some(&item_idx) = comp.filtered.get(filtered_idx) else {
            return false;
        };
        let Some(item) = comp.items.get(item_idx) else {
            return false;
        };
        let Some(tab) = self.active_tab_mut() else {
            return false;
        };
        apply_completion(&mut tab.doc, item, comp.prefix_start_char);
        tab.highlighter.sync(&tab.doc);
        self.pending_lsp_sync = Some(Instant::now());
        self.ensure_cursor_visible();
        cx.notify();
        true
    }

    fn refresh_completion_filter(&mut self) {
        let Some(tab) = self.tabs.get(self.active_tab) else {
            self.completion = None;
            return;
        };
        let (line, _) = tab.doc.cursor_line_col();
        let cursor = tab.doc.cursor_char();
        let Some(comp) = self.completion.as_mut() else {
            return;
        };
        if line != comp.trigger_line || cursor < comp.prefix_start_char {
            self.completion = None;
            return;
        }
        let prefix = slice_doc_chars(&tab.doc, comp.prefix_start_char, cursor);
        if prefix.chars().any(|c| !c.is_alphanumeric() && c != '_') {
            self.completion = None;
            return;
        }
        comp.filtered = filter_completions(&comp.items, &prefix);
        if comp.filtered.is_empty() {
            self.completion = None;
        } else {
            comp.selected = comp.selected.min(comp.filtered.len() - 1);
        }
    }

    fn flush_active_tab_to_lsp(&self) {
        if let Some(client) = self.lsp.as_ref()
            && let Some(tab) = self.tabs.get(self.active_tab)
        {
            client.did_change(tab.doc.path(), tab.doc.version(), tab.doc.text());
            client.request_semantic_tokens(tab.doc.path());
        }
    }

    #[must_use]
    pub fn focus_handle(&self) -> &FocusHandle {
        &self.focus_handle
    }

    #[must_use]
    pub fn is_text_input_focused(&self, window: &Window) -> bool {
        (!self.tabs.is_empty() && self.focus_handle.is_focused(window))
            || (self.tab_rename.is_some() && self.rename_focus_handle.is_focused(window))
            || (self.search.is_some()
                && (self.search_focus_handle.is_focused(window)
                    || self.replace_focus_handle.is_focused(window)))
    }

    #[must_use]
    pub fn has_open_tabs(&self) -> bool {
        !self.tabs.is_empty()
    }

    #[must_use]
    pub fn has_unsaved_changes(&self) -> bool {
        self.tabs.iter().any(|t| t.doc.is_dirty())
    }

    #[must_use]
    pub fn open_file_paths(&self) -> Vec<PathBuf> {
        self.tabs
            .iter()
            .map(|t| t.doc.path().to_path_buf())
            .collect()
    }

    #[must_use]
    pub fn active_tab_index(&self) -> Option<usize> {
        if self.tabs.is_empty() {
            None
        } else {
            Some(self.active_tab.min(self.tabs.len() - 1))
        }
    }

    #[must_use]
    pub fn active_line_count(&self) -> Option<usize> {
        self.tabs.get(self.active_tab).map(|t| t.doc.len_lines())
    }

    #[must_use]
    pub fn active_file_path(&self) -> Option<PathBuf> {
        self.tabs
            .get(self.active_tab)
            .map(|t| normalize_path(t.doc.path()))
    }

    #[must_use]
    pub fn active_cursor_char(&self) -> Option<usize> {
        self.tabs.get(self.active_tab).map(|t| t.doc.cursor_char())
    }

    /// Restores the active tab's cursor to a previously saved char index and scrolls it into view.
    pub fn restore_cursor_char(&mut self, char_idx: usize, cx: &mut Context<Self>) {
        if let Some(tab) = self.active_tab_mut() {
            tab.doc.set_cursor(char_idx, false);
            self.ensure_cursor_visible();
            cx.notify();
        }
    }

    /// Moves the active tab's cursor to `pos` and centers it in view without stealing focus
    /// (used for live symbol preview while navigating `Ctrl+Shift+O`).
    pub fn preview_position(&mut self, pos: TextPosition, cx: &mut Context<Self>) {
        if let Some(tab) = self.active_tab_mut() {
            let target = tab.doc.lsp_position_to_char(pos);
            tab.doc.set_cursor(target, false);
            self.ensure_cursor_visible();
            cx.notify();
        }
    }

    /// Jumps to `pos` in the active tab, optionally focusing the script editor.
    pub fn jump_to_position(
        &mut self,
        pos: TextPosition,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(tab) = self.active_tab_mut() else {
            return false;
        };
        let target = tab.doc.lsp_position_to_char(pos);
        tab.doc.set_cursor(target, false);
        self.ensure_cursor_visible();
        self.cursor_blink.reset(cx, |this| &mut this.cursor_blink);
        if let Some(win) = window {
            win.focus(&self.focus_handle, cx);
        }
        cx.notify();
        true
    }

    /// Returns the best currently available symbols for the active tab (cached LSP symbols
    /// for the current version, or an instant local fallback scan) and triggers an async
    /// `textDocument/documentSymbol` LSP request when `rust-analyzer` is ready.
    pub fn request_active_document_symbols(&mut self) -> Vec<DocumentSymbolItem> {
        let Some(tab) = self.tabs.get(self.active_tab) else {
            return Vec::new();
        };
        let norm_path = normalize_path(tab.doc.path());
        let version = tab.doc.version();

        if let Some((cached_path, cached_ver, syms)) = &self.cached_lsp_symbols
            && *cached_path == norm_path
            && *cached_ver == version
        {
            return syms.clone();
        }

        // Kick off async LSP documentSymbol request if initialized.
        if let Some(client) = self.lsp.as_ref()
            && client.is_initialized()
        {
            if let Some(prev_id) = self.active_doc_symbols_req.take() {
                client.cancel_request(prev_id);
            }
            self.active_doc_symbols_req = client.request_document_symbols(tab.doc.path());
        }

        // Return immediate local fallback symbols so Ctrl+Shift+O is never blocked.
        let text = tab.doc.text();
        extract_local_symbols(tab.doc.path(), &text)
    }

    /// Returns cached LSP symbols for the active tab if they match the current file & version.
    #[must_use]
    pub fn cached_lsp_symbols_for_active(&self) -> Option<Vec<DocumentSymbolItem>> {
        let tab = self.tabs.get(self.active_tab)?;
        let norm_path = normalize_path(tab.doc.path());
        let (cached_path, cached_ver, syms) = self.cached_lsp_symbols.as_ref()?;
        if *cached_path == norm_path && *cached_ver == tab.doc.version() {
            Some(syms.clone())
        } else {
            None
        }
    }

    /// Moves the active tab's cursor to a 1-based `(line, optional col)` and scrolls it into view.
    pub fn jump_to_line_col(
        &mut self,
        line_1based: usize,
        col_1based: Option<usize>,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(tab) = self.active_tab_mut() else {
            return false;
        };
        let max_line = tab.doc.len_lines().saturating_sub(1);
        let line_0 = line_1based.saturating_sub(1).min(max_line);
        let col_0 = col_1based.unwrap_or(1).saturating_sub(1);
        let target = tab.doc.lsp_position_to_char(TextPosition {
            line: line_0,
            col_utf16: col_0,
        });
        tab.doc.set_cursor(target, false);
        self.ensure_cursor_visible();
        self.cursor_blink.reset(cx, |this| &mut this.cursor_blink);
        if let Some(win) = window {
            win.focus(&self.focus_handle, cx);
        }
        cx.notify();
        true
    }

    /// Opens `path` in a tab (or focuses it if already open) and optionally jumps to a 1-based line/column.
    pub fn open_file_at(
        &mut self,
        path: PathBuf,
        line_col: Option<(usize, Option<usize>)>,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) -> Result<(), String> {
        self.open_file(path, None, cx)?;
        if let Some((line, col)) = line_col {
            self.jump_to_line_col(line, col, window, cx);
        } else if let Some(win) = window {
            win.focus(&self.focus_handle, cx);
        }
        Ok(())
    }

    /// Closes all open script tabs and shuts down `rust-analyzer` so the next opened
    /// script initializes LSP against the newly active project's `scripts/` workspace.
    pub fn reset_for_project(&mut self, cx: &mut Context<Self>) {
        if let Some(client) = self.lsp.as_ref() {
            for tab in &self.tabs {
                client.did_close(tab.doc.path());
            }
        }
        self.tabs.clear();
        self.tab_rename = None;
        self.search = None;
        self.search_selecting = false;
        self.replace_selecting = false;
        self.active_tab = 0;
        self.line_layouts.borrow_mut().clear();
        self.is_selecting = false;
        self.last_error = None;
        self.lsp = None;
        self.lsp_attempted = false;
        self.lsp_synced_open_tabs = false;
        self.lsp_status = LspStatus::Stopped;
        self.diagnostics.clear();
        self.pending_lsp_sync = None;
        self.completion = None;
        self.active_completion_req = None;
        self.active_hover_req = None;
        self.active_hover_target = None;
        self.active_def_req = None;
        self.active_doc_symbols_req = None;
        self.cached_lsp_symbols = None;
        self.hover = None;
        self.hover_mouse_inside_popup = false;
        self.hover_dismiss_at = None;
        self.pending_mouse_hover = None;
        self.ctrl_hover_symbol = None;
        self.last_mouse_line_col = None;
        self.cancel_pending_format();
        self._lsp_poll_task = None;
        cx.notify();
    }

    /// Opens `path` in a tab (or focuses it if already open).
    pub fn open_file(
        &mut self,
        path: PathBuf,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) -> Result<(), String> {
        let norm = normalize_path(&path);
        if let Some(idx) = self
            .tabs
            .iter()
            .position(|t| normalize_path(t.doc.path()) == norm)
        {
            self.active_tab = idx;
            self.last_error = None;
            self.ctrl_hover_symbol = None;
            self.last_mouse_line_col = None;
            if let Some(win) = window {
                win.focus(&self.focus_handle, cx);
            }
            cx.notify();
            return Ok(());
        }

        let doc = ScriptDocument::open(path.clone())?;
        self.ensure_lsp_started(&path, cx);
        if let Some(client) = self.lsp.as_ref()
            && client.is_initialized()
        {
            client.did_open(doc.path(), doc.version(), doc.text());
            client.request_semantic_tokens(doc.path());
        }
        self.tabs.push(OpenScriptTab::new(doc));
        self.active_tab = self.tabs.len() - 1;
        self.last_error = None;
        self.ctrl_hover_symbol = None;
        self.last_mouse_line_col = None;
        self.line_layouts.borrow_mut().clear();
        if let Some(win) = window {
            win.focus(&self.focus_handle, cx);
        }
        cx.notify();
        Ok(())
    }

    /// Reloads any open unmodified tabs that were updated on disk (e.g. `lib.rs` after scaffolding).
    pub fn reload_clean_tabs(&mut self, cx: &mut Context<Self>) {
        let mut changed = false;
        for tab in &mut self.tabs {
            if !tab.doc.is_dirty() && tab.doc.path().is_file() {
                if tab.doc.reload_from_disk().is_ok() {
                    tab.highlighter.sync(&tab.doc);
                    if let Some(client) = self.lsp.as_ref() {
                        client.did_change(tab.doc.path(), tab.doc.version(), tab.doc.text());
                        client.request_semantic_tokens(tab.doc.path());
                    }
                    changed = true;
                }
            }
        }
        if changed {
            cx.notify();
        }
    }

    /// Saves the active script tab to disk and triggers a background WASM script build.
    /// When `format_on_save` is enabled, formats the buffer first before saving.
    pub fn save_active_and_build(&mut self, cx: &mut Context<Self>) {
        if self.format_on_save && !self.tabs.is_empty() {
            self.trigger_format(true, cx);
            return;
        }
        let Some(path) = self
            .tabs
            .get(self.active_tab)
            .map(|t| t.doc.path().to_path_buf())
        else {
            return;
        };
        self.commit_save_and_build_path(&path, false, cx);
    }

    fn commit_save_and_build_path(
        &mut self,
        path: &Path,
        preserve_format_error: bool,
        cx: &mut Context<Self>,
    ) {
        if self.pending_lsp_sync.take().is_some() {
            self.flush_active_tab_to_lsp();
        }
        let norm = normalize_path(path);
        let Some(tab) = self
            .tabs
            .iter_mut()
            .find(|t| normalize_path(t.doc.path()) == norm)
        else {
            return;
        };
        let file_name = tab.doc.file_name();
        let saved_path = tab.doc.path().to_path_buf();
        let saved_text = tab.doc.text();
        match tab.doc.save() {
            Ok(()) => {
                if !preserve_format_error {
                    self.last_error = None;
                }
                if let Some(client) = self.lsp.as_ref() {
                    client.did_save(&saved_path, Some(saved_text));
                    client.request_semantic_tokens(&saved_path);
                }
                let build_res = self.host.borrow_mut().build_scripts();
                if let Err(err) = build_res {
                    self.last_error = Some(format!("Saved {file_name}, build failed: {err}"));
                    log::error!("Script build after save failed: {err}");
                }
                cx.emit(EditorChanged);
                cx.notify();
            }
            Err(err) => {
                self.last_error = Some(err.clone());
                log::error!("Failed to save script '{file_name}': {err}");
                cx.notify();
            }
        }
    }

    /// Closes the currently active script tab, if any.
    pub fn close_active_tab(&mut self, cx: &mut Context<Self>) {
        if !self.tabs.is_empty() {
            let idx = self.active_tab.min(self.tabs.len() - 1);
            self.close_tab(idx, cx);
        }
    }

    fn close_tab(&mut self, index: usize, cx: &mut Context<Self>) {
        if index >= self.tabs.len() {
            return;
        }
        let closing_active = index == self.active_tab;
        let removed = self.tabs.remove(index);
        if let Some(ren) = &mut self.tab_rename {
            if ren.tab_index == index {
                self.tab_rename = None;
            } else if ren.tab_index > index {
                ren.tab_index -= 1;
            }
        }
        if self
            .pending_format
            .as_ref()
            .is_some_and(|p| normalize_path(&p.path) == normalize_path(removed.doc.path()))
        {
            self.cancel_pending_format();
        }
        if let Some(client) = self.lsp.as_ref() {
            client.did_close(removed.doc.path());
        }
        self.active_tab = next_active_tab_after_close(self.active_tab, index, self.tabs.len());
        if closing_active || self.tabs.is_empty() {
            self.dismiss_completion();
            self.hover = None;
            self.hover_mouse_inside_popup = false;
            self.hover_dismiss_at = None;
            self.pending_mouse_hover = None;
            self.ctrl_hover_symbol = None;
            self.last_mouse_line_col = None;
        }
        if self.tabs.is_empty() {
            self.search = None;
            self.search_selecting = false;
            self.replace_selecting = false;
        }
        self.line_layouts.borrow_mut().clear();
        cx.notify();
    }

    /// Updates an open tab (and its diagnostics/LSP state) after its backing file is renamed
    /// on disk (e.g. from the Asset Browser panel).
    pub fn handle_file_renamed(
        &mut self,
        old_path: &Path,
        new_path: &Path,
        cx: &mut Context<Self>,
    ) {
        let old_norm = normalize_path(old_path);
        let new_norm = normalize_path(new_path);

        if let Some(diags) = self.diagnostics.remove(&old_norm) {
            self.diagnostics.insert(new_norm.clone(), diags);
        }
        if let Some((cached_path, ver, syms)) = self.cached_lsp_symbols.take() {
            if cached_path == old_norm {
                self.cached_lsp_symbols = Some((new_norm.clone(), ver, syms));
            } else {
                self.cached_lsp_symbols = Some((cached_path, ver, syms));
            }
        }
        if let Some(req) = self.pending_format.as_mut()
            && normalize_path(&req.path) == old_norm
        {
            req.path = new_path.to_path_buf();
        }

        let mut updated = false;
        for (idx, tab) in self.tabs.iter_mut().enumerate() {
            if normalize_path(tab.doc.path()) == old_norm {
                let prev_path = tab.doc.path().to_path_buf();
                tab.doc.set_path(new_path.to_path_buf());
                if let Some(client) = self.lsp.as_ref()
                    && client.is_initialized()
                {
                    client.did_close(&prev_path);
                    client.did_open(tab.doc.path(), tab.doc.version(), tab.doc.text());
                    client.request_semantic_tokens(tab.doc.path());
                }
                if self.tab_rename.as_ref().is_some_and(|r| r.tab_index == idx) {
                    self.tab_rename = None;
                }
                updated = true;
            }
        }

        if updated {
            cx.notify();
        }
    }

    fn begin_tab_rename(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(tab) = self.tabs.get(index) else {
            return;
        };
        let file_name = tab.doc.file_name();
        if matches!(file_name.as_str(), "lib.rs" | "main.rs") {
            self.last_error = Some(format!("Cannot rename crate entry point '{file_name}'"));
            cx.notify();
            return;
        }
        self.active_tab = index;
        self.tab_rename = Some(TabRenameState {
            tab_index: index,
            input: InlineTextInput::for_filename(file_name),
        });
        self.last_error = None;
        window.focus(&self.rename_focus_handle, cx);
        cx.notify();
    }

    fn cancel_tab_rename(&mut self, window: Option<&mut Window>, cx: &mut Context<Self>) {
        if self.tab_rename.take().is_some() {
            if let Some(win) = window {
                win.focus(&self.focus_handle, cx);
            }
            cx.notify();
        }
    }

    fn commit_tab_rename(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(state) = self.tab_rename.as_ref() else {
            return;
        };
        let tab_index = state.tab_index;
        let new_name = state.input.text().to_owned();
        let Some(old_path) = self.tabs.get(tab_index).map(|t| t.doc.path().to_path_buf()) else {
            self.tab_rename = None;
            cx.notify();
            return;
        };

        let result = self
            .host
            .borrow_mut()
            .rename_script_file_at(&old_path, &new_name);
        match result {
            Ok(new_path) => {
                self.tab_rename = None;
                self.last_error = None;
                if old_path != new_path {
                    self.handle_file_renamed(&old_path, &new_path, cx);
                    cx.emit(ScriptFileRenamed { old_path, new_path });
                }
                cx.emit(EditorChanged);
                window.focus(&self.focus_handle, cx);
            }
            Err(err) => {
                self.last_error = Some(err);
            }
        }
        cx.notify();
    }

    fn on_tab_rename_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.tab_rename.is_none() {
            return;
        }
        cx.stop_propagation();
        let clip_in = if (event.keystroke.modifiers.control || event.keystroke.modifiers.platform)
            && event.keystroke.key.as_str() == "v"
        {
            cx.read_clipboard(ClipboardKind::Standard).and_then(|i| i.text())
        } else {
            None
        };
        let (action, clip_out) = {
            let Some(s) = self.tab_rename.as_mut() else {
                return;
            };
            s.input.handle_key_down(event, clip_in)
        };
        if let Some(txt) = clip_out {
            cx.write_clipboard(ClipboardKind::Standard, ClipboardItem::new_string(txt));
        }
        match action {
            InlineInputAction::Commit => self.commit_tab_rename(window, cx),
            InlineInputAction::Cancel => self.cancel_tab_rename(Some(window), cx),
            InlineInputAction::Changed => {
                self.last_error = None;
                cx.notify();
            }
            InlineInputAction::None => cx.notify(),
        }
    }

    /// Opens (or focuses) the in-file buffer search bar, optionally expanding the Replace row.
    /// Pre-populates the search query with the current single-line selection, if any.
    pub fn open_search(
        &mut self,
        with_replace: bool,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        if self.tabs.is_empty() {
            return;
        }
        self.dismiss_completion();
        self.hover = None;
        self.hover_mouse_inside_popup = false;
        self.hover_dismiss_at = None;
        self.pending_mouse_hover = None;

        let Some(tab) = self.tabs.get(self.active_tab) else {
            return;
        };

        let selected_single_line = tab
            .doc
            .selected_text()
            .filter(|s| !s.is_empty() && !s.contains('\n'));
        let anchor_char = tab
            .doc
            .selection_char_range()
            .map_or(tab.doc.cursor_char(), |r| r.start);
        let doc_path = normalize_path(tab.doc.path());
        let doc_version = tab.doc.version();

        let focus_replace = if let Some(state) = self.search.as_mut() {
            let was_replace_open = state.replace_open;
            if with_replace {
                state.replace_open = true;
            }
            if let Some(sel) = selected_single_line {
                state.query_input.set_text(sel);
                state.anchor_char = anchor_char;
            }
            state.query_input.select_all();
            with_replace && !was_replace_open && !state.query_input.text().is_empty()
        } else {
            let initial_query =
                selected_single_line.unwrap_or_else(|| self.last_search_query.clone());
            let mut query_input = InlineTextInput::new(initial_query);
            query_input.select_all();
            self.search = Some(BufferSearchState {
                query_input,
                replace_input: InlineTextInput::new(String::new()),
                replace_open: with_replace,
                options: self.last_search_options,
                matches: Vec::new(),
                active_match: None,
                error: None,
                anchor_char,
                doc_path,
                doc_version,
            });
            false
        };

        self.recompute_search_matches(true);

        if let Some(win) = window {
            if focus_replace {
                win.focus(&self.replace_focus_handle, cx);
            } else {
                win.focus(&self.search_focus_handle, cx);
            }
        }
        cx.notify();
    }

    /// Closes the in-file buffer search bar and returns focus to the editor.
    pub fn close_search(&mut self, window: Option<&mut Window>, cx: &mut Context<Self>) {
        if let Some(state) = self.search.take() {
            self.last_search_query = state.query_input.text().to_owned();
            self.last_search_options = state.options;
            self.search_selecting = false;
            self.replace_selecting = false;
            if let Some(win) = window {
                win.focus(&self.focus_handle, cx);
            }
            cx.notify();
        }
    }

    #[must_use]
    pub fn search_focus_handle(&self) -> &FocusHandle {
        &self.search_focus_handle
    }

    fn sync_search_if_needed(&mut self) {
        let Some(tab) = self.tabs.get(self.active_tab) else {
            self.search = None;
            return;
        };
        let norm = normalize_path(tab.doc.path());
        let ver = tab.doc.version();
        let needs_sync = self
            .search
            .as_ref()
            .is_some_and(|s| s.doc_path != norm || s.doc_version != ver);
        if needs_sync {
            if let Some(state) = self.search.as_mut()
                && state.doc_path != norm
            {
                state.anchor_char = tab.doc.cursor_char();
            }
            self.recompute_search_matches(false);
        }
    }

    fn recompute_search_matches(&mut self, jump_to_nearest: bool) {
        let Some(tab) = self.tabs.get(self.active_tab) else {
            return;
        };
        let text = tab.doc.text();
        let norm = normalize_path(tab.doc.path());
        let ver = tab.doc.version();

        let target_char = {
            let Some(state) = self.search.as_mut() else {
                return;
            };
            let query = state.query_input.text().to_owned();
            let options = state.options;
            self.last_search_query = query.clone();
            self.last_search_options = options;

            let result = find_matches(&text, &query, options);
            state.doc_path = norm;
            state.doc_version = ver;
            state.matches = result.matches;
            state.error = result.error;
            state.active_match = nearest_match_index(&state.matches, state.anchor_char);

            if jump_to_nearest {
                state
                    .active_match
                    .and_then(|idx| state.matches.get(idx))
                    .map(|m| m.char_range.start)
            } else {
                None
            }
        };

        if let Some(char_idx) = target_char
            && let Some(tab) = self.tabs.get_mut(self.active_tab)
        {
            tab.doc.set_cursor(char_idx, false);
            self.ensure_cursor_visible();
        }
    }

    fn select_next_match(&mut self, backwards: bool, cx: &mut Context<Self>) {
        self.sync_search_if_needed();
        let target_char = {
            let Some(state) = self.search.as_mut() else {
                return;
            };
            if state.matches.is_empty() {
                return;
            }
            let len = state.matches.len();
            let next_idx = match state.active_match {
                Some(cur) if cur < len => {
                    if backwards {
                        if cur == 0 { len - 1 } else { cur - 1 }
                    } else {
                        (cur + 1) % len
                    }
                }
                _ => {
                    if backwards {
                        len - 1
                    } else {
                        0
                    }
                }
            };
            state.active_match = Some(next_idx);
            let start = state.matches[next_idx].char_range.start;
            state.anchor_char = start;
            start
        };

        if let Some(tab) = self.tabs.get_mut(self.active_tab) {
            tab.doc.set_cursor(target_char, false);
            self.ensure_cursor_visible();
        }
        cx.notify();
    }

    fn replace_active_match(&mut self, cx: &mut Context<Self>) {
        self.sync_search_if_needed();
        let (range, replacement) = {
            let Some(state) = self.search.as_ref() else {
                return;
            };
            let Some(idx) = state.active_match else {
                return;
            };
            let Some(m) = state.matches.get(idx) else {
                return;
            };
            (m.char_range.clone(), state.replace_input.text().to_owned())
        };

        let next_anchor = range.start + replacement.chars().count();
        if let Some(tab) = self.tabs.get_mut(self.active_tab) {
            tab.doc.replace_char_range(range, &replacement);
            tab.highlighter.sync(&tab.doc);
            self.pending_lsp_sync = Some(Instant::now());
        }
        if let Some(state) = self.search.as_mut() {
            state.anchor_char = next_anchor;
        }
        self.recompute_search_matches(true);
        cx.notify();
    }

    fn replace_all_matches(&mut self, cx: &mut Context<Self>) {
        self.sync_search_if_needed();
        let (matches, replacement) = {
            let Some(state) = self.search.as_ref() else {
                return;
            };
            if state.matches.is_empty() {
                return;
            }
            (state.matches.clone(), state.replace_input.text().to_owned())
        };

        if let Some(tab) = self.tabs.get_mut(self.active_tab) {
            let replaced = replace_all_in_text(&tab.doc.text(), &matches, &replacement);
            if tab.doc.replace_full_text_preserving_cursor(&replaced) {
                tab.highlighter.sync(&tab.doc);
                self.pending_lsp_sync = Some(Instant::now());
                self.ensure_cursor_visible();
            }
        }
        self.recompute_search_matches(false);
        cx.notify();
    }

    fn toggle_search_option(&mut self, toggle: fn(&mut SearchOptions), cx: &mut Context<Self>) {
        if let Some(state) = self.search.as_mut() {
            toggle(&mut state.options);
            self.recompute_search_matches(true);
            cx.notify();
        }
    }

    fn on_search_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.search.is_none() {
            return;
        }
        cx.stop_propagation();
        let ks = &event.keystroke;
        let ctrl_or_cmd = ks.modifiers.control || ks.modifiers.platform;
        let shift = ks.modifiers.shift;
        let alt = ks.modifiers.alt;

        if alt && !ctrl_or_cmd {
            match ks.key.as_str() {
                "c" => {
                    self.toggle_search_option(|o| o.case_sensitive = !o.case_sensitive, cx);
                    return;
                }
                "w" => {
                    self.toggle_search_option(|o| o.whole_word = !o.whole_word, cx);
                    return;
                }
                "r" => {
                    self.toggle_search_option(|o| o.regex = !o.regex, cx);
                    return;
                }
                _ => {}
            }
        }

        if ctrl_or_cmd && !alt {
            match ks.key.as_str() {
                "f" => {
                    if let Some(state) = self.search.as_mut() {
                        state.query_input.select_all();
                        cx.notify();
                    }
                    return;
                }
                "h" => {
                    if let Some(state) = self.search.as_mut() {
                        state.replace_open = true;
                        state.replace_input.select_all();
                        window.focus(&self.replace_focus_handle, cx);
                        cx.notify();
                    }
                    return;
                }
                "g" => {
                    self.select_next_match(shift, cx);
                    return;
                }
                _ => {}
            }
        }

        match ks.key.as_str() {
            "escape" => {
                self.close_search(Some(window), cx);
                return;
            }
            "f3" => {
                self.select_next_match(shift, cx);
                return;
            }
            "tab" => {
                if self.search.as_ref().is_some_and(|s| s.replace_open) {
                    window.focus(&self.replace_focus_handle, cx);
                    cx.notify();
                }
                return;
            }
            "enter" => {
                self.select_next_match(shift, cx);
                return;
            }
            _ => {}
        }

        let clip_in = if ctrl_or_cmd && ks.key.as_str() == "v" {
            cx.read_clipboard(ClipboardKind::Standard).and_then(|i| i.text())
        } else {
            None
        };
        let (action, clip_out) = {
            let Some(state) = self.search.as_mut() else {
                return;
            };
            state.query_input.handle_key_down(event, clip_in)
        };
        if let Some(txt) = clip_out {
            cx.write_clipboard(ClipboardKind::Standard, ClipboardItem::new_string(txt));
        }
        match action {
            InlineInputAction::Changed => {
                self.recompute_search_matches(true);
                cx.notify();
            }
            InlineInputAction::Cancel => self.close_search(Some(window), cx),
            InlineInputAction::Commit => self.select_next_match(shift, cx),
            InlineInputAction::None => cx.notify(),
        }
    }

    fn on_replace_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.search.is_none() {
            return;
        }
        cx.stop_propagation();
        let ks = &event.keystroke;
        let ctrl_or_cmd = ks.modifiers.control || ks.modifiers.platform;
        let shift = ks.modifiers.shift;
        let alt = ks.modifiers.alt;

        if ctrl_or_cmd && alt && ks.key.as_str() == "enter" {
            self.replace_all_matches(cx);
            return;
        }

        if alt && !ctrl_or_cmd {
            match ks.key.as_str() {
                "c" => {
                    self.toggle_search_option(|o| o.case_sensitive = !o.case_sensitive, cx);
                    return;
                }
                "w" => {
                    self.toggle_search_option(|o| o.whole_word = !o.whole_word, cx);
                    return;
                }
                "r" => {
                    self.toggle_search_option(|o| o.regex = !o.regex, cx);
                    return;
                }
                _ => {}
            }
        }

        if ctrl_or_cmd && !alt {
            match ks.key.as_str() {
                "f" => {
                    if let Some(state) = self.search.as_mut() {
                        state.query_input.select_all();
                        window.focus(&self.search_focus_handle, cx);
                        cx.notify();
                    }
                    return;
                }
                "g" => {
                    self.select_next_match(shift, cx);
                    return;
                }
                _ => {}
            }
        }

        match ks.key.as_str() {
            "escape" => {
                self.close_search(Some(window), cx);
                return;
            }
            "f3" => {
                self.select_next_match(shift, cx);
                return;
            }
            "tab" => {
                window.focus(&self.search_focus_handle, cx);
                cx.notify();
                return;
            }
            "enter" => {
                self.replace_active_match(cx);
                return;
            }
            _ => {}
        }

        let clip_in = if ctrl_or_cmd && ks.key.as_str() == "v" {
            cx.read_clipboard(ClipboardKind::Standard).and_then(|i| i.text())
        } else {
            None
        };
        let (action, clip_out) = {
            let Some(state) = self.search.as_mut() else {
                return;
            };
            state.replace_input.handle_key_down(event, clip_in)
        };
        if let Some(txt) = clip_out {
            cx.write_clipboard(ClipboardKind::Standard, ClipboardItem::new_string(txt));
        }
        match action {
            InlineInputAction::Cancel => self.close_search(Some(window), cx),
            InlineInputAction::Commit => self.replace_active_match(cx),
            InlineInputAction::Changed | InlineInputAction::None => cx.notify(),
        }
    }

    fn active_tab_mut(&mut self) -> Option<&mut OpenScriptTab> {
        self.tabs.get_mut(self.active_tab)
    }

    fn ensure_cursor_visible(&self) {
        if let Some(tab) = self.tabs.get(self.active_tab) {
            let (line, _) = tab.doc.cursor_line_col();
            self.scroll_handle
                .scroll_to_item(line, ScrollStrategy::Center);
        }
    }

    /// Returns `(clamped_left, anchor_y, viewport_height)` for a popup of width `popup_w`
    /// anchored at `(anchor_line, anchor_col)` inside the editor viewport container.
    fn compute_anchor_metrics(
        &self,
        tab: &OpenScriptTab,
        anchor_line: usize,
        anchor_col: usize,
        popup_w: f32,
    ) -> (f32, f32, f32) {
        let base_scroll = self.scroll_handle.0.borrow().base_handle.clone();
        let vp_bounds = base_scroll.bounds();
        let scroll_offset = base_scroll.offset();
        let vp_w: f32 = vp_bounds.size.width.into();
        let vp_h: f32 = vp_bounds.size.height.into();

        let fallback_x = 60.0 + (anchor_col as f32) * 8.4;
        let fallback_y = (anchor_line as f32) * LINE_HEIGHT_PX + f32::from(scroll_offset.y);

        let (caret_x, caret_y) = if vp_w > 0.0
            && let Some(layout) = self.line_layouts.borrow().get(&anchor_line)
        {
            let line_str = tab.doc.line_str(anchor_line);
            let cursor_byte = char_col_to_byte(&line_str, anchor_col);
            if let Some(pos) = layout.position_for_index(cursor_byte) {
                let rel_x = f32::from(pos.x) - f32::from(vp_bounds.origin.x);
                let rel_y = f32::from(pos.y) - f32::from(vp_bounds.origin.y);
                (rel_x, rel_y)
            } else {
                (fallback_x, fallback_y)
            }
        } else {
            (fallback_x, fallback_y)
        };

        let left = if vp_w > popup_w + 16.0 {
            caret_x.clamp(8.0, vp_w - popup_w - 8.0)
        } else {
            8.0
        };
        (left, caret_y, vp_h)
    }

    /// Computes `(left, top)` coordinates inside the editor viewport container anchored to
    /// `(anchor_line, anchor_col)`.
    fn compute_popup_pos(
        &self,
        tab: &OpenScriptTab,
        anchor_line: usize,
        anchor_col: usize,
        popup_w: f32,
        popup_h: f32,
        prefer_above: bool,
    ) -> (f32, f32) {
        let (left, caret_y, vp_h) = self.compute_anchor_metrics(tab, anchor_line, anchor_col, popup_w);
        let above_top = caret_y - popup_h - 4.0;
        let below_top = caret_y + LINE_HEIGHT_PX + 2.0;

        let top = if prefer_above {
            if above_top >= 4.0 {
                above_top
            } else if vp_h > popup_h + 8.0 {
                below_top.clamp(4.0, vp_h - popup_h - 4.0)
            } else {
                below_top.max(4.0)
            }
        } else if vp_h > 0.0 && below_top + popup_h > vp_h - 4.0 && above_top >= 4.0 {
            above_top
        } else if vp_h > popup_h + 8.0 {
            below_top.clamp(4.0, vp_h - popup_h - 4.0)
        } else {
            below_top.max(4.0)
        };

        (left, top)
    }

    fn char_index_for_line_mouse(
        &self,
        line_idx: usize,
        position: gpui::Point<gpui::Pixels>,
    ) -> Option<usize> {
        let tab = self.tabs.get(self.active_tab)?;
        let line_text = tab.doc.line_str(line_idx);
        let layouts = self.line_layouts.borrow();
        let layout = layouts.get(&line_idx)?;
        let raw_byte = match layout.index_for_position(position) {
            Ok(ix) | Err(ix) => ix,
        };
        let clamped_byte = clamp_char_boundary(&line_text, raw_byte.min(line_text.len()));
        let col_chars = line_text[..clamped_byte].chars().count();
        Some(tab.doc.line_col_to_char(line_idx, col_chars))
    }

    fn on_line_mouse_down(
        &mut self,
        line_idx: usize,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        window.focus(&self.focus_handle, cx);
        self.cursor_blink.reset(cx, |this| &mut this.cursor_blink);
        self.dismiss_completion();
        self.hover = None;
        self.hover_mouse_inside_popup = false;
        self.hover_dismiss_at = None;
        self.pending_mouse_hover = None;
        let Some(char_idx) = self.char_index_for_line_mouse(line_idx, event.position) else {
            return;
        };
        let ctrl_or_cmd = event.modifiers.control || event.modifiers.platform;
        if ctrl_or_cmd && !event.modifiers.alt && !event.modifiers.shift && event.click_count == 1 {
            if let Some(tab) = self.tabs.get_mut(self.active_tab) {
                tab.doc.set_cursor(char_idx, false);
            }
            self.is_selecting = false;
            self.ctrl_hover_symbol = None;
            self.trigger_definition();
            cx.stop_propagation();
            cx.notify();
            return;
        }
        let Some(tab) = self.tabs.get_mut(self.active_tab) else {
            return;
        };
        match event.click_count {
            2 => {
                tab.doc.select_word_at(char_idx);
                self.is_selecting = false;
            }
            3 => {
                tab.doc.select_line_at(char_idx);
                self.is_selecting = false;
            }
            _ => {
                tab.doc.set_cursor(char_idx, event.modifiers.shift);
                self.is_selecting = true;
            }
        }
        cx.stop_propagation();
        cx.notify();
    }

    fn on_line_mouse_move(
        &mut self,
        line_idx: usize,
        event: &MouseMoveEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(char_idx) = self.char_index_for_line_mouse(line_idx, event.position) else {
            return;
        };
        if self.is_selecting {
            if let Some(tab) = self.active_tab_mut() {
                tab.doc.set_cursor(char_idx, true);
                cx.notify();
            }
            return;
        }

        // Mouse is over a code line, not inside the hover popup.
        self.hover_mouse_inside_popup = false;

        // Track mouse hover dwell over non-whitespace characters for automatic LSP hover.
        let Some(tab) = self.tabs.get(self.active_tab) else {
            return;
        };
        let (line, col) = tab.doc.char_to_line_col(char_idx);
        let line_str = tab.doc.line_str(line);
        self.last_mouse_line_col = Some((line, col));

        let ctrl_or_cmd = (event.modifiers.control || event.modifiers.platform)
            && !event.modifiers.alt
            && !event.modifiers.shift;
        let new_ctrl_hover = if ctrl_or_cmd {
            identifier_byte_range_at(&line_str, col).map(|range| (line, range))
        } else {
            None
        };
        if self.ctrl_hover_symbol != new_ctrl_hover {
            self.ctrl_hover_symbol = new_ctrl_hover;
            cx.notify();
        }

        let on_token = line_str
            .chars()
            .nth(col)
            .is_some_and(|c| !c.is_whitespace());

        if !on_token {
            self.pending_mouse_hover = None;
            if self.hover.is_some() {
                self.hover_dismiss_at.get_or_insert_with(Instant::now);
            }
            return;
        }

        // If mouse is still over the currently hovered token, cancel any pending dismiss.
        if let Some(h) = &self.hover {
            if h.line == line && h.col.abs_diff(col) <= 4 {
                self.hover_dismiss_at = None;
            } else {
                self.hover_dismiss_at.get_or_insert_with(Instant::now);
            }
        }

        let moved_significantly = self
            .pending_mouse_hover
            .as_ref()
            .is_none_or(|p| p.line != line || p.col != col);
        if moved_significantly {
            self.pending_mouse_hover = Some(PendingMouseHover {
                line,
                col,
                moved_at: Instant::now(),
                requested: false,
            });
        }
    }

    fn on_mouse_up(
        &mut self,
        _event: &MouseUpEvent,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) {
        self.is_selecting = false;
        self.search_selecting = false;
        self.replace_selecting = false;
    }

    fn on_modifiers_changed(
        &mut self,
        event: &ModifiersChangedEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let ctrl_or_cmd = (event.modifiers.control || event.modifiers.platform)
            && !event.modifiers.alt
            && !event.modifiers.shift;
        let new_ctrl_hover = if ctrl_or_cmd
            && let Some((line, col)) = self.last_mouse_line_col
            && let Some(tab) = self.tabs.get(self.active_tab)
        {
            identifier_byte_range_at(&tab.doc.line_str(line), col).map(|range| (line, range))
        } else {
            None
        };
        if self.ctrl_hover_symbol != new_ctrl_hover {
            self.ctrl_hover_symbol = new_ctrl_hover;
            cx.notify();
        }
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        if self.tabs.is_empty() {
            return;
        }
        let ks = &event.keystroke;
        let ctrl_or_cmd = ks.modifiers.control || ks.modifiers.platform;
        let shift = ks.modifiers.shift;

        // Always consume key events while focused so EditorWorkspace gizmo/scene shortcuts don't fire.
        cx.stop_propagation();
        self.cursor_blink.reset(cx, |this| &mut this.cursor_blink);

        if ctrl_or_cmd && !ks.modifiers.alt {
            match ks.key.as_str() {
                "f" => {
                    self.open_search(false, Some(window), cx);
                    return;
                }
                "h" => {
                    self.open_search(true, Some(window), cx);
                    return;
                }
                "g" => {
                    if self.search.is_some() {
                        self.select_next_match(shift, cx);
                    }
                    return;
                }
                "space" => {
                    self.trigger_completion(None);
                    cx.notify();
                    return;
                }
                "k" => {
                    self.trigger_hover();
                    cx.notify();
                    return;
                }
                "s" => {
                    self.dismiss_completion();
                    self.save_active_and_build(cx);
                    return;
                }
                "z" if shift => {
                    if let Some(tab) = self.active_tab_mut()
                        && tab.doc.redo()
                    {
                        tab.highlighter.sync(&tab.doc);
                        self.pending_lsp_sync = Some(Instant::now());
                        self.ensure_cursor_visible();
                        cx.notify();
                    }
                    return;
                }
                "z" => {
                    if let Some(tab) = self.active_tab_mut()
                        && tab.doc.undo()
                    {
                        tab.highlighter.sync(&tab.doc);
                        self.pending_lsp_sync = Some(Instant::now());
                        self.ensure_cursor_visible();
                        cx.notify();
                    }
                    return;
                }
                "y" => {
                    if let Some(tab) = self.active_tab_mut()
                        && tab.doc.redo()
                    {
                        tab.highlighter.sync(&tab.doc);
                        self.pending_lsp_sync = Some(Instant::now());
                        self.ensure_cursor_visible();
                        cx.notify();
                    }
                    return;
                }
                "a" => {
                    if let Some(tab) = self.active_tab_mut() {
                        tab.doc.select_all();
                        cx.notify();
                    }
                    return;
                }
                "c" => {
                    if let Some(tab) = self.tabs.get(self.active_tab)
                        && let Some(sel) = tab.doc.selected_text()
                    {
                        cx.write_clipboard(
                            ClipboardKind::Standard,
                            ClipboardItem::new_string(sel),
                        );
                    }
                    return;
                }
                "x" => {
                    if let Some(tab) = self.active_tab_mut()
                        && let Some(sel) = tab.doc.selected_text()
                    {
                        cx.write_clipboard(
                            ClipboardKind::Standard,
                            ClipboardItem::new_string(sel),
                        );
                        tab.doc.backspace();
                        tab.highlighter.sync(&tab.doc);
                        self.pending_lsp_sync = Some(Instant::now());
                        self.ensure_cursor_visible();
                        cx.notify();
                    }
                    return;
                }
                "v" => {
                    if let Some(text) = cx
                        .read_clipboard(ClipboardKind::Standard)
                        .and_then(|item| item.text())
                        && let Some(tab) = self.active_tab_mut()
                    {
                        tab.doc.insert_str(&text);
                        tab.highlighter.sync(&tab.doc);
                        self.pending_lsp_sync = Some(Instant::now());
                        self.ensure_cursor_visible();
                        cx.notify();
                    }
                    return;
                }
                "w" => {
                    let idx = self.active_tab;
                    self.close_tab(idx, cx);
                    return;
                }
                "left" => {
                    if let Some(tab) = self.active_tab_mut() {
                        tab.doc.move_left(true, shift);
                        self.ensure_cursor_visible();
                        cx.notify();
                    }
                    return;
                }
                "right" => {
                    if let Some(tab) = self.active_tab_mut() {
                        tab.doc.move_right(true, shift);
                        self.ensure_cursor_visible();
                        cx.notify();
                    }
                    return;
                }
                _ => return,
            }
        }

        // Format Document (Shift+Alt+F)
        if ks.modifiers.alt && shift && !ctrl_or_cmd && ks.key.as_str() == "f" {
            self.dismiss_completion();
            self.format_active(cx);
            return;
        }

        if ks.modifiers.alt {
            return;
        }

        // Go to Definition (F12)
        if ks.key.as_str() == "f12" {
            self.dismiss_completion();
            self.trigger_definition();
            cx.notify();
            return;
        }

        // Next / Previous search match (F3 / Shift+F3)
        if ks.key.as_str() == "f3" {
            if self.search.is_some() {
                self.select_next_match(shift, cx);
            } else if !self.last_search_query.is_empty() {
                self.open_search(false, None, cx);
                self.select_next_match(shift, cx);
            }
            return;
        }

        // Rename active script tab (F2)
        if ks.key.as_str() == "f2" {
            let idx = self.active_tab;
            self.dismiss_completion();
            self.begin_tab_rename(idx, window, cx);
            return;
        }

        // Intercept navigation / accept / dismiss when completion popup is open.
        if let Some(comp) = self.completion.as_mut() {
            match ks.key.as_str() {
                "down" if !comp.filtered.is_empty() => {
                    comp.selected = (comp.selected + 1) % comp.filtered.len();
                    cx.notify();
                    return;
                }
                "up" if !comp.filtered.is_empty() => {
                    comp.selected = if comp.selected == 0 {
                        comp.filtered.len() - 1
                    } else {
                        comp.selected - 1
                    };
                    cx.notify();
                    return;
                }
                "enter" | "tab" => {
                    let sel = comp.selected;
                    self.accept_completion(sel, cx);
                    return;
                }
                "escape" => {
                    self.dismiss_completion();
                    self.hover = None;
                    self.pending_mouse_hover = None;
                    cx.notify();
                    return;
                }
                _ => {}
            }
        }

        let Some(tab) = self.tabs.get_mut(self.active_tab) else {
            return;
        };

        let mut edited = false;
        let mut moved = false;
        let mut inserted_text: Option<String> = None;

        match ks.key.as_str() {
            "left" => {
                tab.doc.move_left(false, shift);
                moved = true;
            }
            "right" => {
                tab.doc.move_right(false, shift);
                moved = true;
            }
            "up" => {
                tab.doc.move_up(shift);
                moved = true;
            }
            "down" => {
                tab.doc.move_down(shift);
                moved = true;
            }
            "home" => {
                tab.doc.move_line_start(shift);
                moved = true;
            }
            "end" => {
                tab.doc.move_line_end(shift);
                moved = true;
            }
            "pageup" => {
                tab.doc.move_page(-20, shift);
                moved = true;
            }
            "pagedown" => {
                tab.doc.move_page(20, shift);
                moved = true;
            }
            "enter" => {
                tab.doc.insert_newline_auto_indent();
                edited = true;
            }
            "tab" => {
                if shift {
                    tab.doc.unindent();
                } else {
                    tab.doc.indent_or_tab();
                }
                edited = true;
            }
            "backspace" => {
                tab.doc.backspace();
                edited = true;
            }
            "delete" => {
                tab.doc.delete_forward();
                edited = true;
            }
            "space" => {
                tab.doc.insert_str(" ");
                edited = true;
            }
            "escape" => {
                let had_sel = tab.doc.selection_char_range().is_some();
                let had_hover = self.hover.is_some();
                let pos = tab.doc.cursor_char();
                tab.doc.set_cursor(pos, false);
                self.hover = None;
                self.pending_mouse_hover = None;
                if !had_sel && !had_hover && self.search.is_some() {
                    self.close_search(Some(window), cx);
                    return;
                }
                moved = true;
            }
            _ => {
                if let Some(ch) = &ks.key_char {
                    if !ch.is_empty() && !ch.chars().all(char::is_control) {
                        tab.doc.insert_str(ch);
                        inserted_text = Some(ch.clone());
                        edited = true;
                    }
                } else if ks.key.len() == 1 {
                    tab.doc.insert_str(&ks.key);
                    inserted_text = Some(ks.key.clone());
                    edited = true;
                }
            }
        }

        if edited {
            tab.highlighter.sync(&tab.doc);
            self.hover = None;
            self.pending_mouse_hover = None;
            let cursor_after = tab.doc.cursor_char();
            let line_after = tab.doc.line_str(tab.doc.cursor_line_col().0);
            let col_after = tab.doc.cursor_line_col().1;
            self.pending_lsp_sync = Some(Instant::now());
            self.ensure_cursor_visible();

            if let Some(txt) = inserted_text {
                if txt == "." {
                    self.trigger_completion(Some(".".to_string()));
                } else if txt == ":"
                    && col_after >= 2
                    && line_after.chars().nth(col_after - 2) == Some(':')
                {
                    self.trigger_completion(Some(":".to_string()));
                } else if self.completion.is_some() {
                    self.refresh_completion_filter();
                } else if txt.chars().all(|c| c.is_alphanumeric() || c == '_')
                    && self.lsp_status == LspStatus::Ready
                    && cursor_after > 0
                {
                    self.trigger_completion(None);
                } else {
                    self.dismiss_completion();
                }
            } else if self.completion.is_some() {
                self.refresh_completion_filter();
            }
            cx.notify();
        } else if moved {
            self.dismiss_completion();
            self.ensure_cursor_visible();
            cx.notify();
        }
    }
}

impl Render for ScriptEditorPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.sync_search_if_needed();

        let is_focused = self.focus_handle.is_focused(window);
        self.cursor_blink.sync_active(
            is_focused && !self.tabs.is_empty(),
            cx,
            |this| &mut this.cursor_blink,
        );

        // Top script tab bar
        let mut tab_bar = div()
            .h(px(30.0))
            .w_full()
            .px(px(8.0))
            .bg(rgb(0x181b22))
            .border_b_1()
            .border_color(rgb(0x2e3340))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(6.0));

        let mut tabs_row = div()
            .flex()
            .items_center()
            .gap(px(4.0))
            .overflow_hidden();

        for (idx, tab) in self.tabs.iter().enumerate() {
            let active = idx == self.active_tab;
            let is_renaming = self
                .tab_rename
                .as_ref()
                .is_some_and(|r| r.tab_index == idx);
            if is_renaming {
                let styled = self.tab_rename.as_ref().map(|r| r.input.styled_text());
                tabs_row = tabs_row.child(
                    div()
                        .id(("script-tab-rename", idx))
                        .track_focus(&self.rename_focus_handle)
                        .cursor(CursorStyle::IBeam)
                        .on_key_down(cx.listener(Self::on_tab_rename_key_down))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, event: &MouseDownEvent, window, cx| {
                                cx.stop_propagation();
                                window.focus(&this.rename_focus_handle, cx);
                                if let Some(r) = this.tab_rename.as_mut() {
                                    r.input.set_cursor_from_mouse(
                                        event.position,
                                        event.modifiers.shift,
                                    );
                                    cx.notify();
                                }
                            }),
                        )
                        .on_mouse_down_out(cx.listener(|this, _, window, cx| {
                            this.cancel_tab_rename(Some(window), cx);
                        }))
                        .h(px(22.0))
                        .px(px(6.0))
                        .min_w(px(110.0))
                        .rounded(px(4.0))
                        .bg(rgb(0x14171f))
                        .border_1()
                        .border_color(rgb(0x3b82f6))
                        .flex()
                        .items_center()
                        .text_xs()
                        .text_color(rgb(0xffffff))
                        .children(styled),
                );
                continue;
            }
            let label = if tab.doc.is_dirty() {
                format!("{}*", tab.doc.file_name())
            } else {
                tab.doc.file_name()
            };
            tabs_row = tabs_row.child(
                div()
                    .id(("script-tab", idx))
                    .h(px(22.0))
                    .px(px(8.0))
                    .rounded(px(4.0))
                    .bg(if active { rgb(0x252b37) } else { rgb(0x1b1f28) })
                    .border_1()
                    .border_color(if active { rgb(0x3b82f6) } else { rgb(0x2a303d) })
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .text_xs()
                    .text_color(if active { rgb(0xffffff) } else { rgb(0x94a3b8) })
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, event: &MouseDownEvent, window, cx| {
                            if event.click_count == 2 {
                                cx.stop_propagation();
                                this.begin_tab_rename(idx, window, cx);
                            }
                        }),
                    )
                    .on_mouse_down(
                        MouseButton::Right,
                        cx.listener(move |this, _, window, cx| {
                            cx.stop_propagation();
                            this.begin_tab_rename(idx, window, cx);
                        }),
                    )
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.tab_rename = None;
                        this.active_tab = idx;
                        this.ctrl_hover_symbol = None;
                        this.last_mouse_line_col = None;
                        this.line_layouts.borrow_mut().clear();
                        window.focus(&this.focus_handle, cx);
                        cx.notify();
                    }))
                    .on_mouse_down(
                        MouseButton::Middle,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.close_tab(idx, cx);
                        }),
                    )
                    .child(label)
                    .child(
                        div()
                            .id(("script-tab-close", idx))
                            .px(px(3.0))
                            .rounded(px(2.0))
                            .text_color(rgb(0x94a3b8))
                            .hover(|s| s.bg(rgb(0x5c242b)).text_color(rgb(0xfecdd3)))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.close_tab(idx, cx);
                            }))
                            .child("×"),
                    ),
            );
        }

        let right_controls = if let Some(tab) = self.tabs.get(self.active_tab) {
            let (line, col) = tab.doc.cursor_line_col();
            let dirty = tab.doc.is_dirty();
            let is_formatting = self.pending_format.is_some();
            let format_on_save = self.format_on_save;
            let search_open = self.search.is_some();
            div()
                .flex()
                .items_center()
                .gap(px(6.0))
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x94a3b8))
                        .child(format!("Ln {}, Col {}", line + 1, col + 1)),
                )
                .child(
                    div()
                        .id("script-find-btn")
                        .px(px(5.0))
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .text_xs()
                        .bg(if search_open {
                            rgb(0x1e3a5f)
                        } else {
                            rgb(0x2b303b)
                        })
                        .text_color(if search_open {
                            rgb(0x93c5fd)
                        } else {
                            rgb(0xcbd5e1)
                        })
                        .on_click(cx.listener(|this, _, window, cx| {
                            if this.search.is_some() {
                                this.close_search(Some(window), cx);
                            } else {
                                this.open_search(false, Some(window), cx);
                            }
                        }))
                        .child("Find"),
                )
                .child(
                    div()
                        .id("script-hover-btn")
                        .px(px(5.0))
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .text_xs()
                        .bg(rgb(0x2b303b))
                        .text_color(rgb(0xcbd5e1))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.trigger_hover();
                            cx.notify();
                        }))
                        .child("Hover"),
                )
                .child(
                    div()
                        .id("script-def-btn")
                        .px(px(5.0))
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .text_xs()
                        .bg(rgb(0x2b303b))
                        .text_color(rgb(0xcbd5e1))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.trigger_definition();
                            cx.notify();
                        }))
                        .child("F12:Def"),
                )
                .child(
                    div()
                        .id("script-format-btn")
                        .px(px(5.0))
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .text_xs()
                        .bg(if is_formatting {
                            rgb(0x1e3a5f)
                        } else {
                            rgb(0x2b303b)
                        })
                        .text_color(if is_formatting {
                            rgb(0x93c5fd)
                        } else {
                            rgb(0xcbd5e1)
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.dismiss_completion();
                            this.format_active(cx);
                        }))
                        .child(if is_formatting {
                            "Formatting..."
                        } else {
                            "Format"
                        }),
                )
                .child(
                    div()
                        .id("script-format-on-save-btn")
                        .px(px(5.0))
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .text_xs()
                        .bg(if format_on_save {
                            rgb(0x1e3a34)
                        } else {
                            rgb(0x2b303b)
                        })
                        .text_color(if format_on_save {
                            rgb(0x6ee7b7)
                        } else {
                            rgb(0x94a3b8)
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.format_on_save = !this.format_on_save;
                            cx.emit(EditorChanged);
                            cx.notify();
                        }))
                        .child(if format_on_save {
                            "Fmt:On"
                        } else {
                            "Fmt:Off"
                        }),
                )
                .child(
                    div()
                        .id("script-save-btn")
                        .px(px(6.0))
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .text_xs()
                        .bg(if dirty { rgb(0x2563eb) } else { rgb(0x2b303b) })
                        .text_color(rgb(0xffffff))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.save_active_and_build(cx);
                        }))
                        .child(if dirty {
                            "Save* & Build"
                        } else {
                            "Save & Build"
                        }),
                )
        } else {
            div()
        };

        tab_bar = tab_bar.child(tabs_row).child(right_controls);

        let body = if let Some(tab) = self.tabs.get(self.active_tab) {
            let line_count = tab.doc.len_lines();
            let (cursor_line, cursor_col) = tab.doc.cursor_line_col();
            let selection = tab.doc.selection_char_range();
            let view_entity = cx.entity().clone();
            let line_layouts = Rc::clone(&self.line_layouts);

            let list = uniform_list(
                "script-editor-lines",
                line_count,
                move |range: Range<usize>, _window: &mut Window, cx: &mut gpui::App| {
                    let view = view_entity.read(cx);
                    let Some(tab) = view.tabs.get(view.active_tab) else {
                        return Vec::new();
                    };
                    let sel_bg: Hsla = rgba(0x3b82f655).into();
                    let match_bg: Hsla = rgba(0xeab30838).into();
                    let active_match_bg: Hsla = rgba(0xf59e0b88).into();
                    let caret_bg: Hsla = rgba(0x60a5faaa).into();
                    let caret_fg: Hsla = rgb(0x0f172a).into();
                    let active_path_norm = normalize_path(tab.doc.path());
                    let file_diags = view
                        .diagnostics
                        .get(&active_path_norm)
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);

                    range
                        .map(|line_idx| {
                            let raw_line = tab.doc.line_str(line_idx);
                            let line_char_range = tab.doc.line_char_range(line_idx);
                            let is_active_line = line_idx == cursor_line;

                            // Compute selection byte range on this line (if any).
                            let line_sel_bytes = selection.as_ref().and_then(|sel| {
                                let s = sel.start.max(line_char_range.start);
                                let e = sel.end.min(line_char_range.end);
                                if s < e {
                                    let sb = char_col_to_byte(&raw_line, s - line_char_range.start);
                                    let eb = char_col_to_byte(&raw_line, e - line_char_range.start);
                                    Some(sb..eb)
                                } else {
                                    None
                                }
                            });

                            // Collect diagnostic underline spans and worst gutter severity for this line.
                            let mut diag_spans: Vec<(Range<usize>, DiagnosticSeverity)> = Vec::new();
                            let mut worst_severity: Option<DiagnosticSeverity> = None;
                            for diag in file_diags {
                                if line_idx < diag.range.start.line || line_idx > diag.range.end.line {
                                    continue;
                                }
                                worst_severity = Some(match worst_severity {
                                    Some(prev) => prev.min(diag.severity),
                                    None => diag.severity,
                                });
                                let start_b = if line_idx == diag.range.start.line {
                                    utf16_col_to_byte(&raw_line, diag.range.start.col_utf16)
                                } else {
                                    0
                                };
                                let mut end_b = if line_idx == diag.range.end.line {
                                    utf16_col_to_byte(&raw_line, diag.range.end.col_utf16)
                                } else {
                                    raw_line.len()
                                };
                                if end_b <= start_b {
                                    end_b = next_char_boundary_in(&raw_line, start_b)
                                        .max((start_b + 1).min(raw_line.len() + 1));
                                }
                                diag_spans.push((start_b..end_b, diag.severity));
                            }

                            // Append a trailing space so empty lines and end-of-line carets render cleanly.
                            let mut display_text = raw_line.clone();
                            display_text.push(' ');

                            let caret_bytes = if is_active_line
                                && is_focused
                                && view.cursor_blink.is_visible()
                            {
                                let cb = char_col_to_byte(&raw_line, cursor_col);
                                let next = next_char_boundary_in(&display_text, cb);
                                Some(cb..next)
                            } else {
                                None
                            };

                            let ctrl_hover_bytes = view
                                .ctrl_hover_symbol
                                .as_ref()
                                .filter(|(hover_line, _)| *hover_line == line_idx)
                                .map(|(_, range)| range.clone());
                            let ctrl_hover_on_line = ctrl_hover_bytes.is_some();

                            let line_search_matches = view
                                .search
                                .as_ref()
                                .map(|s| {
                                    line_match_byte_ranges(
                                        &s.matches,
                                        s.active_match,
                                        line_idx,
                                        &raw_line,
                                        line_char_range.clone(),
                                    )
                                })
                                .unwrap_or_default();

                            let spans = tab.highlighter.spans_for_line(line_idx);
                            let highlights = build_line_highlights(
                                &display_text,
                                spans,
                                &diag_spans,
                                ctrl_hover_bytes,
                                &line_search_matches,
                                match_bg,
                                active_match_bg,
                                line_sel_bytes,
                                sel_bg,
                                caret_bytes,
                                caret_bg,
                                caret_fg,
                            );

                            let styled = StyledText::new(display_text).with_highlights(highlights);
                            line_layouts
                                .borrow_mut()
                                .insert(line_idx, styled.layout().clone());

                            let view_down = view_entity.clone();
                            let view_move = view_entity.clone();

                            let gutter_dot = match worst_severity {
                                Some(DiagnosticSeverity::Error) => Some(rgb(0xef4444)),
                                Some(DiagnosticSeverity::Warning) => Some(rgb(0xf59e0b)),
                                Some(DiagnosticSeverity::Information | DiagnosticSeverity::Hint) => {
                                    Some(rgb(0x38bdf8))
                                }
                                None => None,
                            };

                            div()
                                .id(("code-line", line_idx))
                                .h(px(LINE_HEIGHT_PX))
                                .w_full()
                                .flex()
                                .items_center()
                                .bg(if is_active_line {
                                    rgb(0x1f2430)
                                } else {
                                    rgb(0x14171f)
                                })
                                .child(
                                    div()
                                        .w(px(54.0))
                                        .pr(px(10.0))
                                        .pl(px(4.0))
                                        .flex_shrink_0()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .text_xs()
                                        .font_family(MONO_FONT)
                                        .text_color(if is_active_line {
                                            rgb(0x93c5fd)
                                        } else {
                                            rgb(0x475569)
                                        })
                                        .child(if let Some(dot_color) = gutter_dot {
                                            div()
                                                .w(px(6.0))
                                                .h(px(6.0))
                                                .rounded(px(3.0))
                                                .bg(dot_color)
                                        } else {
                                            div().w(px(6.0)).h(px(6.0))
                                        })
                                        .child(format!("{}", line_idx + 1)),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .h_full()
                                        .pl(px(6.0))
                                        .flex()
                                        .items_center()
                                        .cursor(if ctrl_hover_on_line {
                                            CursorStyle::PointingHand
                                        } else {
                                            CursorStyle::IBeam
                                        })
                                        .font_family(MONO_FONT)
                                        .text_sm()
                                        .text_color(rgb(0xe2e8f0))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            move |event, window, cx| {
                                                view_down.update(cx, |panel, cx| {
                                                    panel.on_line_mouse_down(
                                                        line_idx, event, window, cx,
                                                    );
                                                });
                                            },
                                        )
                                        .on_mouse_move(move |event, window, cx| {
                                            view_move.update(cx, |panel, cx| {
                                                panel.on_line_mouse_move(
                                                    line_idx, event, window, cx,
                                                );
                                            });
                                        })
                                        .child(styled),
                                )
                        })
                        .collect()
                },
            )
            .track_scroll(&self.scroll_handle)
            .flex_1()
            .size_full();

            let mut editor_container = div()
                .relative()
                .flex_1()
                .min_h_0()
                .w_full()
                .flex()
                .flex_col()
                .bg(rgb(0x14171f))
                .child(list);

            // Floating code completion popup overlay
            if let Some(comp) = &self.completion
                && !comp.filtered.is_empty()
            {
                let total = comp.filtered.len();
                let start_idx = comp
                    .selected
                    .saturating_sub(MAX_VISIBLE_COMPLETIONS / 2)
                    .min(total.saturating_sub(MAX_VISIBLE_COMPLETIONS));
                let end_idx = (start_idx + MAX_VISIBLE_COMPLETIONS).min(total);

                let mut rows = div().flex().flex_col();
                for f_idx in start_idx..end_idx {
                    let item = &comp.items[comp.filtered[f_idx]];
                    let is_sel = f_idx == comp.selected;
                    let badge_bg = completion_badge_color(item.kind);
                    let detail = item.detail.clone().unwrap_or_default();

                    rows = rows.child(
                        div()
                            .id(("comp-item", f_idx))
                            .px(px(8.0))
                            .py(px(3.0))
                            .cursor_pointer()
                            .bg(if is_sel {
                                rgb(0x2563eb)
                            } else {
                                rgb(0x1e222d)
                            })
                            .hover(|s| s.bg(rgb(0x2d3548)))
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(10.0))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.accept_completion(f_idx, cx);
                                }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .min_w_0()
                                    .child(
                                        div()
                                            .px(px(4.0))
                                            .py(px(1.0))
                                            .rounded(px(2.0))
                                            .bg(badge_bg)
                                            .text_xs()
                                            .text_color(rgb(0xffffff))
                                            .child(item.kind.badge()),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_family(MONO_FONT)
                                            .text_color(rgb(0xffffff))
                                            .child(item.label.clone()),
                                    ),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_family(MONO_FONT)
                                    .text_color(if is_sel {
                                        rgb(0xdbeafe)
                                    } else {
                                        rgb(0x94a3b8)
                                    })
                                    .overflow_hidden()
                                    .child(truncate_str(&detail, 36)),
                            ),
                    );
                }

                let selected_doc = comp
                    .filtered
                    .get(comp.selected)
                    .and_then(|&i| comp.items.get(i))
                    .and_then(|it| it.documentation.as_deref())
                    .map(|d| truncate_str(d.lines().next().unwrap_or(d), 72));

                let popup_w: f32 = 420.0;
                let visible_rows = end_idx.saturating_sub(start_idx);
                let popup_h: f32 = 24.0
                    + (visible_rows as f32) * 24.0
                    + if selected_doc.is_some() { 24.0 } else { 0.0 };

                let (popup_left, popup_top) = self.compute_popup_pos(
                    tab,
                    cursor_line,
                    cursor_col,
                    popup_w,
                    popup_h,
                    false,
                );

                let mut popup = div()
                    .absolute()
                    .left(px(popup_left))
                    .top(px(popup_top))
                    .w(px(popup_w))
                    .bg(rgb(0x1e222d))
                    .border_1()
                    .border_color(rgb(0x3b82f6))
                    .rounded(px(6.0))
                    .overflow_hidden()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .px(px(8.0))
                            .py(px(2.0))
                            .bg(rgb(0x161922))
                            .border_b_1()
                            .border_color(rgb(0x2e3340))
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child(format!("Completions ({total})"))
                            .child("Tab/Enter: accept | Esc: close"),
                    )
                    .child(rows);

                if let Some(doc_line) = selected_doc {
                    popup = popup.child(
                        div()
                            .px(px(8.0))
                            .py(px(3.0))
                            .bg(rgb(0x161922))
                            .border_t_1()
                            .border_color(rgb(0x2e3340))
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child(doc_line),
                    );
                }

                editor_container = editor_container.child(popup);
            }

            // Floating hover documentation card anchored cleanly above (or below) the hovered line.
            // Uses `bottom` when above so its bottom edge never overlaps the hovered line, and
            // supports moving the mouse into the popup to vertically scroll long documentation.
            if let Some(hover) = &self.hover {
                let cleaned = format_hover_markdown(&hover.text);
                let line_count = cleaned.lines().count().max(1);
                let hover_w: f32 = 460.0;
                let estimated_h: f32 = (40.0 + (line_count as f32) * 18.0).min(260.0);
                let (hover_left, anchor_y, vp_h) = self.compute_anchor_metrics(
                    tab,
                    hover.line,
                    hover.col,
                    hover_w,
                );
                let place_above = anchor_y >= estimated_h + 6.0
                    || (vp_h > 0.0 && anchor_y >= vp_h - anchor_y - LINE_HEIGHT_PX);

                let mut card = div()
                    .id("hover-popup-card")
                    .absolute()
                    .left(px(hover_left))
                    .w(px(hover_w))
                    .max_h(px(260.0))
                    .p(px(8.0))
                    .bg(rgb(0x1e222d))
                    .border_1()
                    .border_color(rgb(0x475569))
                    .rounded(px(6.0))
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .on_mouse_move(cx.listener(|this, _, _, cx| {
                        this.hover_mouse_inside_popup = true;
                        this.hover_dismiss_at = None;
                        this.pending_mouse_hover = None;
                        if this.ctrl_hover_symbol.take().is_some() {
                            cx.notify();
                        }
                        cx.stop_propagation();
                    }))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.hover_mouse_inside_popup = true;
                            this.hover_dismiss_at = None;
                            cx.stop_propagation();
                        }),
                    )
                    .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                        this.hover = None;
                        this.hover_mouse_inside_popup = false;
                        this.hover_dismiss_at = None;
                        this.pending_mouse_hover = None;
                        cx.notify();
                    }));

                if place_above && vp_h > 0.0 {
                    let dist_from_bottom = (vp_h - anchor_y + 2.0).max(4.0);
                    card = card.bottom(px(dist_from_bottom));
                } else {
                    let top = (anchor_y + LINE_HEIGHT_PX + 2.0).max(4.0);
                    card = card.top(px(top));
                }

                editor_container = editor_container.child(
                    card.child(
                        div()
                            .flex_shrink_0()
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_xs()
                            .text_color(rgb(0x93c5fd))
                            .child("Type / Hover (Ctrl+K)")
                            .child(
                                div()
                                    .id("hover-close-btn")
                                    .px(px(4.0))
                                    .cursor_pointer()
                                    .text_color(rgb(0x94a3b8))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.hover = None;
                                        this.hover_mouse_inside_popup = false;
                                        this.hover_dismiss_at = None;
                                        this.pending_mouse_hover = None;
                                        cx.notify();
                                    }))
                                    .child("×"),
                            ),
                    )
                    .child(
                        div()
                            .id("hover-doc-scroll")
                            .flex_1()
                            .min_h_0()
                            .overflow_y_scroll()
                            .track_scroll(&self.hover_scroll_handle)
                            .pr(px(4.0))
                            .font_family(MONO_FONT)
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .child(cleaned),
                    ),
                );
            }

            editor_container.into_any_element()
        } else {
            // Empty state when no scripts are open yet
            let host_clone = Rc::clone(&self.host);
            div()
                .flex_1()
                .size_full()
                .bg(rgb(0x14171f))
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(10.0))
                .child(
                    div()
                        .text_sm()
                        .text_color(rgb(0xcbd5e1))
                        .child("No script open"),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x64748b))
                        .child("Click any .rs file in the Assets browser, or open the scripts entry point."),
                )
                .child(
                    div()
                        .id("open-scripts-lib-btn")
                        .px(px(10.0))
                        .py(px(5.0))
                        .rounded(px(4.0))
                        .cursor_pointer()
                        .bg(rgb(0x2563eb))
                        .text_xs()
                        .text_color(rgb(0xffffff))
                        .on_click(cx.listener(move |this, _, window, cx| {
                            let res = host_clone.borrow_mut().ensure_scripts_crate();
                            match res {
                                Ok(manifest) => {
                                    if let Some(dir) = manifest.parent() {
                                        let lib_rs = dir.join("src").join("lib.rs");
                                        if let Err(err) =
                                            this.open_file(lib_rs, Some(window), cx)
                                        {
                                            this.last_error = Some(err);
                                            cx.notify();
                                        }
                                    }
                                }
                                Err(err) => {
                                    this.last_error = Some(err);
                                    cx.notify();
                                }
                            }
                        }))
                        .child("Open scripts/src/lib.rs"),
                )
                .into_any_element()
        };

        let (lsp_label, lsp_color) = match &self.lsp_status {
            LspStatus::Stopped => ("RA: Idle".to_string(), rgb(0x64748b)),
            LspStatus::Starting => ("RA: Starting...".to_string(), rgb(0x60a5fa)),
            LspStatus::Indexing(msg) => (format!("RA: {msg}"), rgb(0xfbbf24)),
            LspStatus::Ready => ("RA: Ready".to_string(), rgb(0x4ade80)),
            LspStatus::Unavailable(reason) => (
                format!("RA: Unavailable ({})", truncate_str(reason, 48)),
                rgb(0xf87171),
            ),
        };

        let (err_count, warn_count, cursor_diag_msg) = if let Some(tab) =
            self.tabs.get(self.active_tab)
        {
            let norm = normalize_path(tab.doc.path());
            let (cursor_line, _) = tab.doc.cursor_line_col();
            let diags = self
                .diagnostics
                .get(&norm)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let errs = diags
                .iter()
                .filter(|d| d.severity == DiagnosticSeverity::Error)
                .count();
            let warns = diags
                .iter()
                .filter(|d| d.severity == DiagnosticSeverity::Warning)
                .count();
            let active_msg = diags
                .iter()
                .find(|d| cursor_line >= d.range.start.line && cursor_line <= d.range.end.line)
                .map(|d| d.message.lines().next().unwrap_or(&d.message).to_string());
            (errs, warns, active_msg)
        } else {
            (0, 0, None)
        };

        let lsp_footer = div()
            .h(px(22.0))
            .w_full()
            .px(px(8.0))
            .bg(rgb(0x181b22))
            .border_t_1()
            .border_color(rgb(0x2e3340))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(10.0))
            .text_xs()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .flex_shrink_0()
                    .child(div().text_color(lsp_color).child(lsp_label))
                    .child(
                        div()
                            .text_color(if err_count > 0 {
                                rgb(0xf87171)
                            } else {
                                rgb(0x64748b)
                            })
                            .child(format!("E:{err_count}")),
                    )
                    .child(
                        div()
                            .text_color(if warn_count > 0 {
                                rgb(0xfbbf24)
                            } else {
                                rgb(0x64748b)
                            })
                            .child(format!("W:{warn_count}")),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .text_color(rgb(0xfca5a5))
                    .child(cursor_diag_msg.unwrap_or_default()),
            );

        let search_bar = if !self.tabs.is_empty()
            && let Some(search) = &self.search
        {
            let search_focused = self.search_focus_handle.is_focused(window);
            let replace_focused = self.replace_focus_handle.is_focused(window);
            let query_empty = search.query_input.text().is_empty();
            let replace_empty = search.replace_input.text().is_empty();
            let has_error = search.error.is_some();
            let no_matches = !query_empty && !has_error && search.matches.is_empty();
            let match_count_text = if let Some(err) = &search.error {
                truncate_str(err, 28)
            } else if query_empty {
                "0/0".to_string()
            } else if let Some(active) = search.active_match {
                format!("{}/{}", active + 1, search.matches.len())
            } else {
                format!("0/{}", search.matches.len())
            };
            let match_count_color = if has_error || no_matches {
                rgb(0xf87171)
            } else if query_empty {
                rgb(0x64748b)
            } else {
                rgb(0xcbd5e1)
            };

            let query_border = if has_error {
                rgb(0xef4444)
            } else if no_matches {
                rgb(0x991b1b)
            } else if search_focused {
                rgb(0x3b82f6)
            } else {
                rgb(0x2e3340)
            };
            let replace_border = if replace_focused {
                rgb(0x3b82f6)
            } else {
                rgb(0x2e3340)
            };

            let query_styled = search.query_input.styled_text_focused(search_focused);
            let replace_styled = search.replace_input.styled_text_focused(replace_focused);
            let case_sensitive = search.options.case_sensitive;
            let whole_word = search.options.whole_word;
            let regex = search.options.regex;
            let replace_open = search.replace_open;
            let has_matches = !search.matches.is_empty();

            let mut bar = div()
                .w_full()
                .px(px(8.0))
                .py(px(4.0))
                .bg(rgb(0x181b22))
                .border_b_1()
                .border_color(rgb(0x2e3340))
                .flex()
                .flex_col()
                .gap(px(4.0))
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|_, _, _, cx| {
                        cx.stop_propagation();
                    }),
                );

            let find_row = div()
                .w_full()
                .flex()
                .items_center()
                .gap(px(6.0))
                .child(
                    div()
                        .id("search-toggle-replace-btn")
                        .w(px(20.0))
                        .h(px(22.0))
                        .rounded(px(3.0))
                        .flex()
                        .items_center()
                        .justify_center()
                        .cursor_pointer()
                        .text_xs()
                        .bg(if replace_open {
                            rgb(0x252b37)
                        } else {
                            rgb(0x181b22)
                        })
                        .hover(|s| s.bg(rgb(0x2b303b)))
                        .text_color(rgb(0x94a3b8))
                        .on_click(cx.listener(|this, _, _, cx| {
                            if let Some(s) = this.search.as_mut() {
                                s.replace_open = !s.replace_open;
                                cx.notify();
                            }
                        }))
                        .child(if replace_open { "▾" } else { "▸" }),
                )
                .child(
                    div()
                        .id("script-search-input")
                        .track_focus(&self.search_focus_handle)
                        .on_key_down(cx.listener(Self::on_search_key_down))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, event: &MouseDownEvent, window, cx| {
                                cx.stop_propagation();
                                window.focus(&this.search_focus_handle, cx);
                                if let Some(s) = this.search.as_mut() {
                                    if event.click_count >= 2 {
                                        s.query_input.select_all();
                                        this.search_selecting = false;
                                    } else {
                                        s.query_input.set_cursor_from_mouse(
                                            event.position,
                                            event.modifiers.shift,
                                        );
                                        this.search_selecting = true;
                                    }
                                    cx.notify();
                                }
                            }),
                        )
                        .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                            if this.search_selecting
                                && let Some(s) = this.search.as_mut()
                            {
                                s.query_input.set_cursor_from_mouse(event.position, true);
                                cx.notify();
                            }
                        }))
                        .flex_1()
                        .min_w(px(140.0))
                        .max_w(px(360.0))
                        .h(px(24.0))
                        .px(px(6.0))
                        .rounded(px(4.0))
                        .bg(rgb(0x14171f))
                        .border_1()
                        .border_color(query_border)
                        .cursor(CursorStyle::IBeam)
                        .flex()
                        .items_center()
                        .overflow_hidden()
                        .font_family(MONO_FONT)
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .child(if query_empty && !search_focused {
                            div()
                                .text_color(rgb(0x64748b))
                                .child("Search...")
                                .into_any_element()
                        } else {
                            div().relative().flex().items_center().child(query_styled).into_any_element()
                        }),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(2.0))
                        .child(
                            div()
                                .id("search-opt-case")
                                .px(px(5.0))
                                .h(px(22.0))
                                .rounded(px(3.0))
                                .flex()
                                .items_center()
                                .cursor_pointer()
                                .font_family(MONO_FONT)
                                .text_xs()
                                .bg(if case_sensitive {
                                    rgb(0x1e3a5f)
                                } else {
                                    rgb(0x232733)
                                })
                                .border_1()
                                .border_color(if case_sensitive {
                                    rgb(0x3b82f6)
                                } else {
                                    rgb(0x2e3340)
                                })
                                .text_color(if case_sensitive {
                                    rgb(0x93c5fd)
                                } else {
                                    rgb(0x94a3b8)
                                })
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.toggle_search_option(
                                        |o| o.case_sensitive = !o.case_sensitive,
                                        cx,
                                    );
                                }))
                                .child("Aa"),
                        )
                        .child(
                            div()
                                .id("search-opt-word")
                                .px(px(5.0))
                                .h(px(22.0))
                                .rounded(px(3.0))
                                .flex()
                                .items_center()
                                .cursor_pointer()
                                .font_family(MONO_FONT)
                                .text_xs()
                                .bg(if whole_word {
                                    rgb(0x1e3a5f)
                                } else {
                                    rgb(0x232733)
                                })
                                .border_1()
                                .border_color(if whole_word {
                                    rgb(0x3b82f6)
                                } else {
                                    rgb(0x2e3340)
                                })
                                .text_color(if whole_word {
                                    rgb(0x93c5fd)
                                } else {
                                    rgb(0x94a3b8)
                                })
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.toggle_search_option(
                                        |o| o.whole_word = !o.whole_word,
                                        cx,
                                    );
                                }))
                                .child("\\b"),
                        )
                        .child(
                            div()
                                .id("search-opt-regex")
                                .px(px(5.0))
                                .h(px(22.0))
                                .rounded(px(3.0))
                                .flex()
                                .items_center()
                                .cursor_pointer()
                                .font_family(MONO_FONT)
                                .text_xs()
                                .bg(if regex {
                                    rgb(0x1e3a5f)
                                } else {
                                    rgb(0x232733)
                                })
                                .border_1()
                                .border_color(if regex {
                                    rgb(0x3b82f6)
                                } else {
                                    rgb(0x2e3340)
                                })
                                .text_color(if regex {
                                    rgb(0x93c5fd)
                                } else {
                                    rgb(0x94a3b8)
                                })
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.toggle_search_option(|o| o.regex = !o.regex, cx);
                                }))
                                .child(".*"),
                        ),
                )
                .child(
                    div()
                        .min_w(px(46.0))
                        .text_xs()
                        .font_family(MONO_FONT)
                        .text_color(match_count_color)
                        .child(match_count_text),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(2.0))
                        .child(
                            div()
                                .id("search-prev-btn")
                                .px(px(6.0))
                                .h(px(22.0))
                                .rounded(px(3.0))
                                .flex()
                                .items_center()
                                .cursor_pointer()
                                .text_xs()
                                .bg(rgb(0x232733))
                                .hover(|s| s.bg(rgb(0x2e3444)))
                                .text_color(if has_matches {
                                    rgb(0xe2e8f0)
                                } else {
                                    rgb(0x475569)
                                })
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.select_next_match(true, cx);
                                }))
                                .child("↑"),
                        )
                        .child(
                            div()
                                .id("search-next-btn")
                                .px(px(6.0))
                                .h(px(22.0))
                                .rounded(px(3.0))
                                .flex()
                                .items_center()
                                .cursor_pointer()
                                .text_xs()
                                .bg(rgb(0x232733))
                                .hover(|s| s.bg(rgb(0x2e3444)))
                                .text_color(if has_matches {
                                    rgb(0xe2e8f0)
                                } else {
                                    rgb(0x475569)
                                })
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.select_next_match(false, cx);
                                }))
                                .child("↓"),
                        ),
                )
                .child(
                    div()
                        .id("search-close-btn")
                        .px(px(5.0))
                        .h(px(22.0))
                        .rounded(px(3.0))
                        .flex()
                        .items_center()
                        .cursor_pointer()
                        .text_xs()
                        .text_color(rgb(0x94a3b8))
                        .hover(|s| s.bg(rgb(0x5c242b)).text_color(rgb(0xfecdd3)))
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.close_search(Some(window), cx);
                        }))
                        .child("×"),
                );

            bar = bar.child(find_row);

            if replace_open {
                let replace_row = div()
                    .w_full()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .child(div().w(px(20.0)).h(px(22.0)))
                    .child(
                        div()
                            .id("script-replace-input")
                            .track_focus(&self.replace_focus_handle)
                            .on_key_down(cx.listener(Self::on_replace_key_down))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, event: &MouseDownEvent, window, cx| {
                                    cx.stop_propagation();
                                    window.focus(&this.replace_focus_handle, cx);
                                    if let Some(s) = this.search.as_mut() {
                                        if event.click_count >= 2 {
                                            s.replace_input.select_all();
                                            this.replace_selecting = false;
                                        } else {
                                            s.replace_input.set_cursor_from_mouse(
                                                event.position,
                                                event.modifiers.shift,
                                            );
                                            this.replace_selecting = true;
                                        }
                                        cx.notify();
                                    }
                                }),
                            )
                            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                                if this.replace_selecting
                                    && let Some(s) = this.search.as_mut()
                                {
                                    s.replace_input.set_cursor_from_mouse(event.position, true);
                                    cx.notify();
                                }
                            }))
                            .flex_1()
                            .min_w(px(140.0))
                            .max_w(px(360.0))
                            .h(px(24.0))
                            .px(px(6.0))
                            .rounded(px(4.0))
                            .bg(rgb(0x14171f))
                            .border_1()
                            .border_color(replace_border)
                            .cursor(CursorStyle::IBeam)
                            .flex()
                            .items_center()
                            .overflow_hidden()
                            .font_family(MONO_FONT)
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .child(if replace_empty && !replace_focused {
                                div()
                                    .text_color(rgb(0x64748b))
                                    .child("Replace...")
                                    .into_any_element()
                            } else {
                                div().child(replace_styled).into_any_element()
                            }),
                    )
                    .child(
                        div()
                            .id("search-replace-one-btn")
                            .px(px(7.0))
                            .h(px(22.0))
                            .rounded(px(3.0))
                            .flex()
                            .items_center()
                            .cursor_pointer()
                            .text_xs()
                            .bg(rgb(0x232733))
                            .hover(|s| s.bg(rgb(0x2e3444)))
                            .text_color(if has_matches {
                                rgb(0xe2e8f0)
                            } else {
                                rgb(0x475569)
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.replace_active_match(cx);
                            }))
                            .child("Replace"),
                    )
                    .child(
                        div()
                            .id("search-replace-all-btn")
                            .px(px(7.0))
                            .h(px(22.0))
                            .rounded(px(3.0))
                            .flex()
                            .items_center()
                            .cursor_pointer()
                            .text_xs()
                            .bg(rgb(0x232733))
                            .hover(|s| s.bg(rgb(0x2e3444)))
                            .text_color(if has_matches {
                                rgb(0xe2e8f0)
                            } else {
                                rgb(0x475569)
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.replace_all_matches(cx);
                            }))
                            .child("Replace All"),
                    );
                bar = bar.child(replace_row);
            }

            Some(bar)
        } else {
            None
        };

        let mut root = div()
            .id("script-editor-root")
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::on_key_down))
            .on_modifiers_changed(cx.listener(Self::on_modifiers_changed))
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                // Any mouse movement inside the panel that wasn't stopped by the hover card
                // means the pointer is outside the hover popup -> arm quick dismiss.
                if this.hover_mouse_inside_popup {
                    this.hover_mouse_inside_popup = false;
                    if this.hover.is_some() {
                        this.hover_dismiss_at.get_or_insert_with(Instant::now);
                    }
                }
                let ctrl_or_cmd = (event.modifiers.control || event.modifiers.platform)
                    && !event.modifiers.alt
                    && !event.modifiers.shift;
                if !ctrl_or_cmd && this.ctrl_hover_symbol.take().is_some() {
                    cx.notify();
                }
            }))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    // Clicking anywhere outside the hover/completion popups closes them immediately.
                    let had_popup = this.hover.is_some() || this.completion.is_some();
                    this.hover = None;
                    this.hover_mouse_inside_popup = false;
                    this.hover_dismiss_at = None;
                    this.pending_mouse_hover = None;
                    this.dismiss_completion();
                    if had_popup {
                        cx.notify();
                    }
                }),
            )
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(|this, _, _, cx| {
                    let had_popup = this.hover.is_some() || this.completion.is_some();
                    this.hover = None;
                    this.hover_mouse_inside_popup = false;
                    this.hover_dismiss_at = None;
                    this.pending_mouse_hover = None;
                    this.dismiss_completion();
                    if had_popup {
                        cx.notify();
                    }
                }),
            )
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_mouse_up))
            .on_mouse_up_out(MouseButton::Left, cx.listener(Self::on_mouse_up))
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(0x14171f))
            .child(tab_bar)
            .children(search_bar)
            .child(body)
            .child(lsp_footer);

        if let Some(err) = &self.last_error {
            root = root.child(
                div()
                    .px(px(8.0))
                    .py(px(3.0))
                    .bg(rgb(0x450a0a))
                    .border_t_1()
                    .border_color(rgb(0x991b1b))
                    .text_xs()
                    .text_color(rgb(0xfecaca))
                    .child(err.clone()),
            );
        }

        root
    }
}

fn normalize_path(path: &Path) -> PathBuf {
    let p = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    #[cfg(target_os = "windows")]
    {
        let s = p.to_string_lossy();
        if let Some(stripped) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(stripped);
        }
    }
    p
}

fn find_cargo_root(file_path: &Path) -> Option<PathBuf> {
    let mut cur = file_path.parent()?;
    loop {
        if cur.join("Cargo.toml").is_file() {
            return Some(cur.to_path_buf());
        }
        cur = cur.parent()?;
    }
}

fn clamp_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn char_col_to_byte(line: &str, col_chars: usize) -> usize {
    line.char_indices()
        .nth(col_chars)
        .map_or(line.len(), |(byte_idx, _)| byte_idx)
}

fn next_char_boundary_in(text: &str, byte_idx: usize) -> usize {
    if byte_idx >= text.len() {
        return text.len();
    }
    let mut next = byte_idx + 1;
    while next < text.len() && !text.is_char_boundary(next) {
        next += 1;
    }
    next
}

/// Combines syntax highlight spans, diagnostic underlines, optional Ctrl+Hover symbol link,
/// search match highlights, optional selection range, and optional caret range into
/// non-overlapping, strictly ordered GPUI `HighlightStyle` runs.
#[allow(clippy::too_many_arguments)]
fn build_line_highlights(
    text: &str,
    syntax_spans: &[crate::editor::HighlightSpan],
    diag_spans: &[(Range<usize>, DiagnosticSeverity)],
    ctrl_hover: Option<Range<usize>>,
    search_matches: &[(Range<usize>, bool)],
    match_bg: Hsla,
    active_match_bg: Hsla,
    selection: Option<Range<usize>>,
    selection_bg: Hsla,
    caret: Option<Range<usize>>,
    caret_bg: Hsla,
    caret_fg: Hsla,
) -> Vec<(Range<usize>, HighlightStyle)> {
    let len = text.len();
    if len == 0 {
        return Vec::new();
    }

    // Collect all boundary points to partition the line cleanly without overlaps.
    let mut cuts = Vec::with_capacity(
        syntax_spans.len() * 2 + diag_spans.len() * 2 + search_matches.len() * 2 + 8,
    );
    cuts.push(0);
    cuts.push(len);
    for sp in syntax_spans {
        cuts.push(sp.range.start.min(len));
        cuts.push(sp.range.end.min(len));
    }
    for (dr, _) in diag_spans {
        cuts.push(dr.start.min(len));
        cuts.push(dr.end.min(len));
    }
    if let Some(hover) = &ctrl_hover {
        cuts.push(hover.start.min(len));
        cuts.push(hover.end.min(len));
    }
    for (mr, _) in search_matches {
        cuts.push(mr.start.min(len));
        cuts.push(mr.end.min(len));
    }
    if let Some(sel) = &selection {
        cuts.push(sel.start.min(len));
        cuts.push(sel.end.min(len));
    }
    if let Some(car) = &caret {
        cuts.push(car.start.min(len));
        cuts.push(car.end.min(len));
    }
    cuts.sort_unstable();
    cuts.dedup();

    let mut out = Vec::new();
    let mut span_cursor = 0usize;

    for pair in cuts.windows(2) {
        let start = pair[0];
        let end = pair[1];
        if start >= end {
            continue;
        }
        while span_cursor < syntax_spans.len() && syntax_spans[span_cursor].range.end <= start {
            span_cursor += 1;
        }
        let mut style = if span_cursor < syntax_spans.len()
            && syntax_spans[span_cursor].range.start <= start
            && syntax_spans[span_cursor].range.end >= end
        {
            RustHighlighter::style_for_kind(syntax_spans[span_cursor].kind)
        } else {
            HighlightStyle::default()
        };

        let worst_diag = diag_spans
            .iter()
            .filter(|(r, _)| r.start <= start && end <= r.end)
            .map(|(_, sev)| *sev)
            .min();
        if let Some(sev) = worst_diag {
            let color: Hsla = match sev {
                DiagnosticSeverity::Error => rgb(0xef4444).into(),
                DiagnosticSeverity::Warning => rgb(0xf59e0b).into(),
                DiagnosticSeverity::Information | DiagnosticSeverity::Hint => rgb(0x38bdf8).into(),
            };
            style.underline = Some(UnderlineStyle {
                thickness: px(1.5),
                color: Some(color),
                wavy: true,
            });
        }

        let in_ctrl_hover = ctrl_hover
            .as_ref()
            .is_some_and(|h| h.start <= start && end <= h.end);
        if in_ctrl_hover {
            let link_color: Hsla = rgb(0x60a5fa).into();
            style.color = Some(link_color);
            style.underline = Some(UnderlineStyle {
                thickness: px(1.0),
                color: Some(link_color),
                wavy: false,
            });
        }

        let match_state = search_matches
            .iter()
            .find(|(r, _)| r.start <= start && end <= r.end)
            .map(|(_, is_active)| *is_active);
        if let Some(is_active) = match_state {
            style.background_color = Some(if is_active { active_match_bg } else { match_bg });
            if is_active && style.underline.is_none() {
                style.underline = Some(UnderlineStyle {
                    thickness: px(1.0),
                    color: Some(rgb(0xfbbf24).into()),
                    wavy: false,
                });
            }
        }

        let in_sel = selection
            .as_ref()
            .is_some_and(|s| s.start <= start && end <= s.end);
        let in_caret = caret
            .as_ref()
            .is_some_and(|c| c.start <= start && end <= c.end);

        if in_sel {
            style.background_color = Some(selection_bg);
        }
        if in_caret {
            style.background_color = Some(caret_bg);
            style.color = Some(caret_fg);
        }

        if style != HighlightStyle::default() {
            out.push((start..end, style));
        }
    }

    out
}

fn identifier_prefix_start(doc: &ScriptDocument) -> usize {
    let (line, col) = doc.cursor_line_col();
    let line_str = doc.line_str(line);
    let chars: Vec<char> = line_str.chars().collect();
    let mut c = col.min(chars.len());
    while c > 0 && (chars[c - 1].is_alphanumeric() || chars[c - 1] == '_') {
        c -= 1;
    }
    doc.line_col_to_char(line, c)
}

fn slice_doc_chars(doc: &ScriptDocument, start_char: usize, end_char: usize) -> String {
    if start_char >= end_char {
        return String::new();
    }
    let (line, col_start) = doc.char_to_line_col(start_char);
    let (line_end, col_end) = doc.char_to_line_col(end_char);
    if line != line_end {
        return String::new();
    }
    let line_str = doc.line_str(line);
    line_str
        .chars()
        .skip(col_start)
        .take(col_end.saturating_sub(col_start))
        .collect()
}

fn completion_badge_color(kind: CompletionKind) -> gpui::Rgba {
    match kind {
        CompletionKind::Function | CompletionKind::Method => rgb(0x2563eb),
        CompletionKind::Struct | CompletionKind::Enum | CompletionKind::Trait => rgb(0xd97706),
        CompletionKind::Field | CompletionKind::Variable => rgb(0x059669),
        CompletionKind::Macro => rgb(0x0d9488),
        CompletionKind::Keyword => rgb(0x7c3aed),
        CompletionKind::Module => rgb(0x475569),
        CompletionKind::Constant | CompletionKind::TypeParam => rgb(0xdb2777),
        CompletionKind::Snippet | CompletionKind::Other => rgb(0x334155),
    }
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{prefix}…")
    } else {
        prefix
    }
}

/// Strips markdown code fences (```` ```rust ```` / ```` ``` ````) and horizontal rules
/// from `rust-analyzer` hover markdown and collapses redundant blank lines.
fn format_hover_markdown(raw: &str) -> String {
    let mut out = Vec::new();
    let mut prev_blank = true;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed == "---" {
            continue;
        }
        if trimmed.is_empty() {
            if !prev_blank {
                out.push("");
                prev_blank = true;
            }
        } else {
            out.push(line);
            prev_blank = false;
        }
    }
    while out.last().is_some_and(|l| l.is_empty()) {
        out.pop();
    }
    out.join("\n")
}

fn next_active_tab_after_close(
    active_tab: usize,
    closed_index: usize,
    remaining_len: usize,
) -> usize {
    if remaining_len == 0 {
        0
    } else if closed_index < active_tab {
        active_tab - 1
    } else if active_tab >= remaining_len {
        remaining_len - 1
    } else {
        active_tab
    }
}

fn is_ident_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Returns the byte range in `line` of the identifier covering `col_chars`, if any.
fn identifier_byte_range_at(line: &str, col_chars: usize) -> Option<Range<usize>> {
    let chars: Vec<(usize, char)> = line.char_indices().collect();
    let &(_, ch) = chars.get(col_chars)?;
    if !is_ident_char(ch) {
        return None;
    }
    let mut start = col_chars;
    while start > 0 && is_ident_char(chars[start - 1].1) {
        start -= 1;
    }
    let mut end = col_chars + 1;
    while end < chars.len() && is_ident_char(chars[end].1) {
        end += 1;
    }
    let start_byte = chars[start].0;
    let end_byte = if end < chars.len() {
        chars[end].0
    } else {
        line.len()
    };
    Some(start_byte..end_byte)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifier_byte_range_finds_symbol_bounds() {
        let line = "    let my_var_2 = foo::bar_baz(x);";
        assert_eq!(identifier_byte_range_at(line, 0), None);
        assert_eq!(identifier_byte_range_at(line, 10), Some(8..16));
        assert_eq!(&line[identifier_byte_range_at(line, 10).unwrap()], "my_var_2");
        assert_eq!(&line[identifier_byte_range_at(line, 20).unwrap()], "foo");
        assert_eq!(identifier_byte_range_at(line, 22), None); // ':'
        assert_eq!(&line[identifier_byte_range_at(line, 27).unwrap()], "bar_baz");
        assert_eq!(identifier_byte_range_at(line, 999), None);
    }

    #[test]
    fn identifier_byte_range_handles_multibyte_chars() {
        let line = "let π_val = 1;";
        let range = identifier_byte_range_at(line, 5).unwrap();
        assert_eq!(&line[range], "π_val");
    }

    #[test]
    fn ctrl_hover_highlight_applies_solid_underline() {
        let line = "foo_bar() ";
        let highlights = build_line_highlights(
            line,
            &[],
            &[],
            Some(0..7),
            &[],
            rgba(0xeab30838).into(),
            rgba(0xf59e0b88).into(),
            None,
            rgba(0x3b82f655).into(),
            None,
            rgba(0x60a5faaa).into(),
            rgb(0x0f172a).into(),
        );
        assert_eq!(highlights.len(), 1);
        assert_eq!(highlights[0].0, 0..7);
        let underline = highlights[0].1.underline.expect("expected underline");
        assert!(!underline.wavy);
        assert!(highlights[0].1.color.is_some());
    }

    #[test]
    fn search_match_highlights_distinguish_active_match() {
        let line = "foo bar foo ";
        let match_bg: Hsla = rgba(0xeab30838).into();
        let active_bg: Hsla = rgba(0xf59e0b88).into();
        let highlights = build_line_highlights(
            line,
            &[],
            &[],
            None,
            &[(0..3, false), (8..11, true)],
            match_bg,
            active_bg,
            None,
            rgba(0x3b82f655).into(),
            None,
            rgba(0x60a5faaa).into(),
            rgb(0x0f172a).into(),
        );
        assert_eq!(highlights.len(), 2);
        assert_eq!(highlights[0].0, 0..3);
        assert_eq!(highlights[0].1.background_color, Some(match_bg));
        assert!(highlights[0].1.underline.is_none());
        assert_eq!(highlights[1].0, 8..11);
        assert_eq!(highlights[1].1.background_color, Some(active_bg));
        assert!(highlights[1].1.underline.is_some());
    }

    #[test]
    fn next_active_tab_after_close_preserves_active_tab() {
        // [A, B, C], active = B (1), close A (0) -> active becomes 0 (still B)
        assert_eq!(next_active_tab_after_close(1, 0, 2), 0);
        // [A, B, C], active = C (2), close A (0) -> active becomes 1 (still C)
        assert_eq!(next_active_tab_after_close(2, 0, 2), 1);
        // [A, B, C], active = B (1), close C (2) -> active stays 1 (still B)
        assert_eq!(next_active_tab_after_close(1, 2, 2), 1);
        // [A, B, C], active = C (2), close C (2) -> active becomes 1 (B)
        assert_eq!(next_active_tab_after_close(2, 2, 2), 1);
        // [A], active = A (0), close A (0) -> 0
        assert_eq!(next_active_tab_after_close(0, 0, 0), 0);
    }
}
