//! Integrated GPUI Rust Script Editor panel with multi-file tabs, Rope-backed editing,
//! pure-Rust syntax highlighting, and Ctrl+S save-and-build integration.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use gpui::{
    ClipboardItem, Context, CursorStyle, EventEmitter, FocusHandle, HighlightStyle, Hsla,
    InteractiveElement, IntoElement, KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, ParentElement, Render, ScrollStrategy, StatefulInteractiveElement, Styled,
    StyledText, TextLayout, UniformListScrollHandle, Window, div, px, rgb, rgba, uniform_list,
};

use crate::editor::{RustHighlighter, ScriptDocument};
use crate::host::EngineHost;
use crate::ui::EditorChanged;

#[cfg(target_os = "windows")]
const MONO_FONT: &str = "Consolas";
#[cfg(target_os = "macos")]
const MONO_FONT: &str = "Menlo";
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
const MONO_FONT: &str = "monospace";

const LINE_HEIGHT_PX: f32 = 20.0;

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

/// GPUI panel providing multi-tab Rust script editing with live syntax highlighting
/// and save-to-build integration with [`EngineHost`].
pub struct ScriptEditorPanel {
    host: Rc<RefCell<EngineHost>>,
    focus_handle: FocusHandle,
    tabs: Vec<OpenScriptTab>,
    active_tab: usize,
    scroll_handle: UniformListScrollHandle,
    line_layouts: Rc<RefCell<HashMap<usize, TextLayout>>>,
    is_selecting: bool,
    last_error: Option<String>,
}

impl EventEmitter<EditorChanged> for ScriptEditorPanel {}

impl ScriptEditorPanel {
    pub fn new(host: Rc<RefCell<EngineHost>>, cx: &mut Context<Self>) -> Self {
        Self {
            host,
            focus_handle: cx.focus_handle(),
            tabs: Vec::new(),
            active_tab: 0,
            scroll_handle: UniformListScrollHandle::new(),
            line_layouts: Rc::new(RefCell::new(HashMap::new())),
            is_selecting: false,
            last_error: None,
        }
    }

    #[must_use]
    pub fn focus_handle(&self) -> &FocusHandle {
        &self.focus_handle
    }

    #[must_use]
    pub fn has_open_tabs(&self) -> bool {
        !self.tabs.is_empty()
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
            if let Some(win) = window {
                win.focus(&self.focus_handle);
            }
            cx.notify();
            return Ok(());
        }

        let doc = ScriptDocument::open(path)?;
        self.tabs.push(OpenScriptTab::new(doc));
        self.active_tab = self.tabs.len() - 1;
        self.last_error = None;
        self.line_layouts.borrow_mut().clear();
        if let Some(win) = window {
            win.focus(&self.focus_handle);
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
                    changed = true;
                }
            }
        }
        if changed {
            cx.notify();
        }
    }

    /// Saves the active script tab to disk and triggers a background WASM script build.
    pub fn save_active_and_build(&mut self, cx: &mut Context<Self>) {
        let Some(tab) = self.tabs.get_mut(self.active_tab) else {
            return;
        };
        let file_name = tab.doc.file_name();
        match tab.doc.save() {
            Ok(()) => {
                self.last_error = None;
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

    fn close_tab(&mut self, index: usize, cx: &mut Context<Self>) {
        if index >= self.tabs.len() {
            return;
        }
        self.tabs.remove(index);
        if self.tabs.is_empty() {
            self.active_tab = 0;
        } else if self.active_tab >= self.tabs.len() {
            self.active_tab = self.tabs.len() - 1;
        }
        self.line_layouts.borrow_mut().clear();
        cx.notify();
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
        window.focus(&self.focus_handle);
        let Some(char_idx) = self.char_index_for_line_mouse(line_idx, event.position) else {
            return;
        };
        let Some(tab) = self.active_tab_mut() else {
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
        if !self.is_selecting {
            return;
        }
        let Some(char_idx) = self.char_index_for_line_mouse(line_idx, event.position) else {
            return;
        };
        if let Some(tab) = self.active_tab_mut() {
            tab.doc.set_cursor(char_idx, true);
            cx.notify();
        }
    }

    fn on_mouse_up(
        &mut self,
        _event: &MouseUpEvent,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) {
        self.is_selecting = false;
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, _window: &mut Window, cx: &mut Context<Self>) {
        if self.tabs.is_empty() {
            return;
        }
        let ks = &event.keystroke;
        let ctrl_or_cmd = ks.modifiers.control || ks.modifiers.platform;
        let shift = ks.modifiers.shift;

        // Always consume key events while focused so EditorWorkspace gizmo/scene shortcuts don't fire.
        cx.stop_propagation();

        if ctrl_or_cmd && !ks.modifiers.alt {
            match ks.key.as_str() {
                "s" => {
                    self.save_active_and_build(cx);
                    return;
                }
                "z" if shift => {
                    if let Some(tab) = self.active_tab_mut()
                        && tab.doc.redo()
                    {
                        tab.highlighter.sync(&tab.doc);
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
                        cx.write_to_clipboard(ClipboardItem::new_string(sel));
                    }
                    return;
                }
                "x" => {
                    if let Some(tab) = self.active_tab_mut()
                        && let Some(sel) = tab.doc.selected_text()
                    {
                        cx.write_to_clipboard(ClipboardItem::new_string(sel));
                        tab.doc.backspace();
                        tab.highlighter.sync(&tab.doc);
                        self.ensure_cursor_visible();
                        cx.notify();
                    }
                    return;
                }
                "v" => {
                    if let Some(text) = cx.read_from_clipboard().and_then(|item| item.text())
                        && let Some(tab) = self.active_tab_mut()
                    {
                        tab.doc.insert_str(&text);
                        tab.highlighter.sync(&tab.doc);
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

        if ks.modifiers.alt {
            return;
        }

        let Some(tab) = self.active_tab_mut() else {
            return;
        };

        let mut edited = false;
        let mut moved = false;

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
                let pos = tab.doc.cursor_char();
                tab.doc.set_cursor(pos, false);
                moved = true;
            }
            _ => {
                if let Some(ch) = &ks.key_char {
                    if !ch.is_empty() && !ch.chars().all(char::is_control) {
                        tab.doc.insert_str(ch);
                        edited = true;
                    }
                } else if ks.key.len() == 1 {
                    tab.doc.insert_str(&ks.key);
                    edited = true;
                }
            }
        }

        if edited {
            tab.highlighter.sync(&tab.doc);
            self.ensure_cursor_visible();
            cx.notify();
        } else if moved {
            self.ensure_cursor_visible();
            cx.notify();
        }
    }
}

impl Render for ScriptEditorPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let is_focused = self.focus_handle.is_focused(window);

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
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.active_tab = idx;
                        this.line_layouts.borrow_mut().clear();
                        window.focus(&this.focus_handle);
                        cx.notify();
                    }))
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
                    let caret_bg: Hsla = rgba(0x60a5faaa).into();
                    let caret_fg: Hsla = rgb(0x0f172a).into();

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

                            // Append a trailing space so empty lines and end-of-line carets render cleanly.
                            let mut display_text = raw_line.clone();
                            display_text.push(' ');

                            let caret_bytes = if is_active_line && is_focused {
                                let cb = char_col_to_byte(&raw_line, cursor_col);
                                let next = next_char_boundary_in(&display_text, cb);
                                Some(cb..next)
                            } else {
                                None
                            };

                            let spans = tab.highlighter.spans_for_line(line_idx);
                            let highlights = build_line_highlights(
                                &display_text,
                                spans,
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
                                        .w(px(48.0))
                                        .pr(px(10.0))
                                        .flex_shrink_0()
                                        .flex()
                                        .justify_end()
                                        .text_xs()
                                        .font_family(MONO_FONT)
                                        .text_color(if is_active_line {
                                            rgb(0x93c5fd)
                                        } else {
                                            rgb(0x475569)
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
                                        .cursor(CursorStyle::IBeam)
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
            .track_scroll(self.scroll_handle.clone())
            .flex_1()
            .size_full();

            div()
                .flex_1()
                .min_h_0()
                .w_full()
                .flex()
                .flex_col()
                .bg(rgb(0x14171f))
                .child(list)
                .into_any_element()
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

        let mut root = div()
            .id("script-editor-root")
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::on_key_down))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_mouse_up))
            .on_mouse_up_out(MouseButton::Left, cx.listener(Self::on_mouse_up))
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(0x14171f))
            .child(tab_bar)
            .child(body);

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
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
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

/// Combines syntax highlight spans, optional selection range, and optional caret range
/// into non-overlapping, strictly ordered GPUI `HighlightStyle` runs.
fn build_line_highlights(
    text: &str,
    syntax_spans: &[crate::editor::HighlightSpan],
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
    let mut cuts = Vec::with_capacity(syntax_spans.len() * 2 + 6);
    cuts.push(0);
    cuts.push(len);
    for sp in syntax_spans {
        cuts.push(sp.range.start.min(len));
        cuts.push(sp.range.end.min(len));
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
