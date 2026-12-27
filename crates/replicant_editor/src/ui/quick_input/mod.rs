//! Unified VS Code–style Quick Input overlay supporting Quick Open (`Ctrl+P`),
//! Command Palette (`Ctrl+Shift+P`, `>`), Go to Symbol (`Ctrl+Shift+O`, `@` / `@:`),
//! and Go to Line (`:`).

pub mod command_registry;
pub mod file_index;
pub mod fuzzy;

use std::ops::Range;

use gpui::{
    ClipboardKind, Context, EventEmitter, FocusHandle, FontWeight, HighlightStyle, InteractiveElement,
    IntoElement, KeyDownEvent, MouseButton, ParentElement, Render, ScrollStrategy,
    StatefulInteractiveElement, Styled, StyledText, UniformListScrollHandle, Window, div, px, rgb,
    rgba, uniform_list,
};

use crate::ui::cursor::{CursorBlink, render_text_with_block_cursor};
use crate::ui::quick_input::fuzzy::char_indices_to_byte_ranges;
use crate::ui::window_controls::TITLE_BAR_HEIGHT;

const ROW_HEIGHT_PX: f32 = 30.0;
const MAX_LIST_HEIGHT_PX: f32 = 360.0;
const PAGE_JUMP_ROWS: usize = 8;

/// Active Quick Input mode derived from the leading input prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuickInputMode {
    /// Default (`""`): search and open workspace files.
    Files,
    /// `">"`: search and execute editor commands.
    Commands,
    /// `"@"` (flat) or `"@:"` (grouped by category): jump to symbol in active editor.
    Symbols { group_by_category: bool },
    /// `":"`: jump to line (and optional column) in active editor.
    GoToLine,
}

impl QuickInputMode {
    #[must_use]
    pub const fn badge_label(self) -> &'static str {
        match self {
            Self::Files => "FILES",
            Self::Commands => "COMMANDS",
            Self::Symbols {
                group_by_category: false,
            } => "SYMBOLS",
            Self::Symbols {
                group_by_category: true,
            } => "SYMBOLS : GROUPED",
            Self::GoToLine => "GO TO LINE",
        }
    }

    #[must_use]
    pub const fn badge_color(self) -> u32 {
        match self {
            Self::Files => 0x2563eb,
            Self::Commands => 0x7c3aed,
            Self::Symbols { .. } => 0x0f766e,
            Self::GoToLine => 0xb45309,
        }
    }

    #[must_use]
    pub const fn placeholder(self) -> &'static str {
        match self {
            Self::Files => "Search files by name (type > for commands, @ for symbols, : for line)",
            Self::Commands => "Type a command name...",
            Self::Symbols {
                group_by_category: false,
            } => "Go to symbol in editor (type : to group by category)...",
            Self::Symbols {
                group_by_category: true,
            } => "Go to symbol in editor (grouped by category)...",
            Self::GoToLine => "Type a line number (e.g. 42 or 42:10)...",
        }
    }
}

/// Parsed view of the raw Quick Input query string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedQuickInput<'a> {
    pub mode: QuickInputMode,
    pub query: &'a str,
}

/// Splits raw Quick Input text into its active [`QuickInputMode`] and trimmed query.
#[must_use]
pub fn parse_quick_input(raw: &str) -> ParsedQuickInput<'_> {
    if let Some(rest) = raw.strip_prefix('>') {
        ParsedQuickInput {
            mode: QuickInputMode::Commands,
            query: rest.trim_start(),
        }
    } else if let Some(rest) = raw.strip_prefix("@:") {
        ParsedQuickInput {
            mode: QuickInputMode::Symbols {
                group_by_category: true,
            },
            query: rest.trim_start(),
        }
    } else if let Some(rest) = raw.strip_prefix('@') {
        ParsedQuickInput {
            mode: QuickInputMode::Symbols {
                group_by_category: false,
            },
            query: rest.trim_start(),
        }
    } else if let Some(rest) = raw.strip_prefix(':') {
        ParsedQuickInput {
            mode: QuickInputMode::GoToLine,
            query: rest.trim(),
        }
    } else {
        ParsedQuickInput {
            mode: QuickInputMode::Files,
            query: raw.trim(),
        }
    }
}

/// Small colored type/kind pill rendered on the left side of a Quick Pick row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuickPickBadge {
    pub label: String,
    pub bg_hex: u32,
    pub fg_hex: u32,
}

impl QuickPickBadge {
    #[must_use]
    pub fn new(label: impl Into<String>, bg_hex: u32, fg_hex: u32) -> Self {
        Self {
            label: label.into(),
            bg_hex,
            fg_hex,
        }
    }
}

/// A single selectable entry in the Quick Input results list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuickPickItem {
    pub id: String,
    pub badge: Option<QuickPickBadge>,
    pub label: String,
    pub detail: Option<String>,
    pub shortcut: Option<String>,
    /// Sorted char indices into `label` that matched the fuzzy query.
    pub match_indices: Vec<usize>,
    pub enabled: bool,
}

impl QuickPickItem {
    #[must_use]
    pub fn new(id: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            badge: None,
            label: label.into(),
            detail: None,
            shortcut: None,
            match_indices: Vec::new(),
            enabled: true,
        }
    }

    #[must_use]
    pub fn with_badge(mut self, badge: QuickPickBadge) -> Self {
        self.badge = Some(badge);
        self
    }

    #[must_use]
    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = Some(detail.into());
        self
    }

    #[must_use]
    pub fn with_shortcut(mut self, shortcut: impl Into<String>) -> Self {
        self.shortcut = Some(shortcut.into());
        self
    }

    #[must_use]
    pub fn with_match_indices(mut self, indices: Vec<usize>) -> Self {
        self.match_indices = indices;
        self
    }

    #[must_use]
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }
}

/// A row in the Quick Input list: either a non-selectable category header or a selectable item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuickPickRow {
    Header { title: String, count: usize },
    Item(QuickPickItem),
}

impl QuickPickRow {
    #[must_use]
    pub fn is_selectable(&self) -> bool {
        matches!(self, Self::Item(item) if item.enabled)
    }

    #[must_use]
    pub fn item(&self) -> Option<&QuickPickItem> {
        match self {
            Self::Item(item) => Some(item),
            Self::Header { .. } => None,
        }
    }
}

/// Events emitted by [`QuickInputPanel`] to its parent [`EditorWorkspace`](crate::ui::EditorWorkspace).
#[derive(Debug, Clone)]
pub enum QuickInputEvent {
    QueryChanged {
        raw: String,
        mode: QuickInputMode,
        query: String,
    },
    ActiveItemChanged {
        item_id: Option<String>,
    },
    Accepted {
        mode: QuickInputMode,
        query: String,
        item_id: Option<String>,
    },
    Dismissed,
}

/// Unified GPUI Quick Input overlay view.
pub struct QuickInputPanel {
    is_open: bool,
    focus_handle: FocusHandle,
    input: String,
    cursor_byte: usize,
    cursor_blink: CursorBlink,
    rows: Vec<QuickPickRow>,
    selected_row: Option<usize>,
    empty_message: Option<String>,
    scroll_handle: UniformListScrollHandle,
}

impl EventEmitter<QuickInputEvent> for QuickInputPanel {}

impl QuickInputPanel {
    pub fn new(cx: &mut Context<Self>) -> Self {
        Self {
            is_open: false,
            focus_handle: cx.focus_handle(),
            input: String::new(),
            cursor_byte: 0,
            cursor_blink: CursorBlink::new(),
            rows: Vec::new(),
            selected_row: None,
            empty_message: None,
            scroll_handle: UniformListScrollHandle::new(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_open(&self) -> bool {
        self.is_open
    }

    #[inline]
    #[must_use]
    pub fn focus_handle(&self) -> &FocusHandle {
        &self.focus_handle
    }

    #[must_use]
    pub fn raw_input(&self) -> &str {
        &self.input
    }

    #[must_use]
    pub fn parsed(&self) -> ParsedQuickInput<'_> {
        parse_quick_input(&self.input)
    }

    /// Opens the Quick Input overlay pre-filled with `initial_text` (e.g. `""`, `">"`, `"@"`),
    /// focuses its input box, and emits [`QuickInputEvent::QueryChanged`].
    pub fn open(&mut self, initial_text: &str, window: &mut Window, cx: &mut Context<Self>) {
        self.is_open = true;
        self.input = initial_text.to_string();
        self.cursor_byte = self.input.len();
        self.rows.clear();
        self.selected_row = None;
        self.empty_message = None;
        window.focus(&self.focus_handle, cx);
        self.cursor_blink.reset(cx, |this| &mut this.cursor_blink);
        self.emit_query_changed(cx);
        cx.notify();
    }

    /// Replaces the current input text while keeping the overlay open (e.g. switching mode).
    pub fn set_input(&mut self, text: &str, cx: &mut Context<Self>) {
        self.input = text.to_string();
        self.cursor_byte = self.input.len();
        self.cursor_blink.reset(cx, |this| &mut this.cursor_blink);
        self.emit_query_changed(cx);
        cx.notify();
    }

    /// Closes the overlay without emitting `Dismissed` (for programmatic close after accept).
    pub fn close_silently(&mut self, cx: &mut Context<Self>) {
        if self.is_open {
            self.is_open = false;
            self.cursor_blink.stop();
            cx.notify();
        }
    }

    /// Closes the overlay and notifies listeners via [`QuickInputEvent::Dismissed`].
    pub fn dismiss(&mut self, cx: &mut Context<Self>) {
        if self.is_open {
            self.is_open = false;
            self.cursor_blink.stop();
            cx.emit(QuickInputEvent::Dismissed);
            cx.notify();
        }
    }

    /// Populates the visible rows and selects the first selectable item.
    pub fn set_rows(
        &mut self,
        rows: Vec<QuickPickRow>,
        empty_message: Option<String>,
        cx: &mut Context<Self>,
    ) {
        self.rows = rows;
        self.empty_message = empty_message;
        self.selected_row = self.rows.iter().position(QuickPickRow::is_selectable);
        if let Some(idx) = self.selected_row {
            self.scroll_handle.scroll_to_item(idx, ScrollStrategy::Top);
        }
        self.emit_active_item_changed(cx);
        cx.notify();
    }

    fn emit_query_changed(&self, cx: &mut Context<Self>) {
        let parsed = self.parsed();
        cx.emit(QuickInputEvent::QueryChanged {
            raw: self.input.clone(),
            mode: parsed.mode,
            query: parsed.query.to_string(),
        });
    }

    fn emit_active_item_changed(&self, cx: &mut Context<Self>) {
        let item_id = self
            .selected_row
            .and_then(|idx| self.rows.get(idx))
            .and_then(QuickPickRow::item)
            .map(|item| item.id.clone());
        cx.emit(QuickInputEvent::ActiveItemChanged { item_id });
    }

    fn accept_selected(&mut self, cx: &mut Context<Self>) {
        let parsed = self.parsed();
        let mode = parsed.mode;
        let query = parsed.query.to_string();
        let item_id = self
            .selected_row
            .and_then(|idx| self.rows.get(idx))
            .and_then(QuickPickRow::item)
            .filter(|item| item.enabled)
            .map(|item| item.id.clone());

        if item_id.is_none() && mode != QuickInputMode::GoToLine {
            return;
        }
        cx.emit(QuickInputEvent::Accepted {
            mode,
            query,
            item_id,
        });
    }

    fn accept_row_index(&mut self, row_idx: usize, cx: &mut Context<Self>) {
        let Some(QuickPickRow::Item(item)) = self.rows.get(row_idx) else {
            return;
        };
        if !item.enabled {
            return;
        }
        self.selected_row = Some(row_idx);
        self.accept_selected(cx);
    }

    fn move_selection(&mut self, delta: isize, cx: &mut Context<Self>) {
        if self.rows.is_empty() {
            return;
        }
        let selectable: Vec<usize> = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(i, r)| r.is_selectable().then_some(i))
            .collect();
        if selectable.is_empty() {
            self.selected_row = None;
            return;
        }

        let current_pos = self
            .selected_row
            .and_then(|sel| selectable.iter().position(|&idx| idx == sel));

        let next_pos = match current_pos {
            Some(pos) => {
                let len = selectable.len() as isize;
                ((pos as isize + delta).rem_euclid(len)) as usize
            }
            None => {
                if delta >= 0 {
                    0
                } else {
                    selectable.len() - 1
                }
            }
        };

        let target_row = selectable[next_pos];
        if self.selected_row != Some(target_row) {
            self.selected_row = Some(target_row);
            self.scroll_handle
                .scroll_to_item(target_row, ScrollStrategy::Center);
            self.emit_active_item_changed(cx);
            cx.notify();
        }
    }

    fn insert_str(&mut self, s: &str, cx: &mut Context<Self>) {
        if s.is_empty() {
            return;
        }
        let idx = self.cursor_byte.min(self.input.len());
        self.input.insert_str(idx, s);
        self.cursor_byte = idx + s.len();
        self.emit_query_changed(cx);
        cx.notify();
    }

    fn backspace(&mut self, cx: &mut Context<Self>) {
        if self.cursor_byte == 0 {
            return;
        }
        let prev = prev_char_boundary(&self.input, self.cursor_byte);
        self.input.drain(prev..self.cursor_byte);
        self.cursor_byte = prev;
        self.emit_query_changed(cx);
        cx.notify();
    }

    fn delete_word_backward(&mut self, cx: &mut Context<Self>) {
        if self.cursor_byte == 0 {
            return;
        }
        let mut pos = self.cursor_byte;
        // Skip trailing whitespace
        while pos > 0 {
            let prev = prev_char_boundary(&self.input, pos);
            if self.input[prev..pos].chars().all(char::is_whitespace) {
                pos = prev;
            } else {
                break;
            }
        }
        // Delete word characters
        while pos > 0 {
            let prev = prev_char_boundary(&self.input, pos);
            let ch = self.input[prev..pos].chars().next().unwrap_or(' ');
            if ch.is_alphanumeric() || ch == '_' {
                pos = prev;
            } else {
                if pos == self.cursor_byte {
                    pos = prev;
                }
                break;
            }
        }
        self.input.drain(pos..self.cursor_byte);
        self.cursor_byte = pos;
        self.emit_query_changed(cx);
        cx.notify();
    }

    fn delete_forward(&mut self, cx: &mut Context<Self>) {
        if self.cursor_byte >= self.input.len() {
            return;
        }
        let next = next_char_boundary(&self.input, self.cursor_byte);
        self.input.drain(self.cursor_byte..next);
        self.emit_query_changed(cx);
        cx.notify();
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, _window: &mut Window, cx: &mut Context<Self>) {
        if !self.is_open {
            return;
        }
        cx.stop_propagation();
        self.cursor_blink.reset(cx, |this| &mut this.cursor_blink);

        let ks = &event.keystroke;
        let ctrl_or_cmd = ks.modifiers.control || ks.modifiers.platform;

        match ks.key.as_str() {
            "escape" => {
                self.dismiss(cx);
                return;
            }
            "enter" => {
                self.accept_selected(cx);
                return;
            }
            "up" => {
                self.move_selection(-1, cx);
                return;
            }
            "down" => {
                self.move_selection(1, cx);
                return;
            }
            "pageup" => {
                self.move_selection(-(PAGE_JUMP_ROWS as isize), cx);
                return;
            }
            "pagedown" => {
                self.move_selection(PAGE_JUMP_ROWS as isize, cx);
                return;
            }
            "left" => {
                if self.cursor_byte > 0 {
                    self.cursor_byte = prev_char_boundary(&self.input, self.cursor_byte);
                    cx.notify();
                }
                return;
            }
            "right" => {
                if self.cursor_byte < self.input.len() {
                    self.cursor_byte = next_char_boundary(&self.input, self.cursor_byte);
                    cx.notify();
                }
                return;
            }
            "home" => {
                self.cursor_byte = 0;
                cx.notify();
                return;
            }
            "end" => {
                self.cursor_byte = self.input.len();
                cx.notify();
                return;
            }
            "backspace" if ctrl_or_cmd => {
                self.delete_word_backward(cx);
                return;
            }
            "backspace" => {
                self.backspace(cx);
                return;
            }
            "delete" => {
                self.delete_forward(cx);
                return;
            }
            "u" if ctrl_or_cmd => {
                if !self.input.is_empty() {
                    self.input.clear();
                    self.cursor_byte = 0;
                    self.emit_query_changed(cx);
                    cx.notify();
                }
                return;
            }
            "v" if ctrl_or_cmd => {
                if let Some(item) = cx.read_clipboard(ClipboardKind::Standard)
                    && let Some(text) = item.text()
                {
                    let single_line: String = text
                        .chars()
                        .filter(|c| !matches!(c, '\r' | '\n'))
                        .collect();
                    self.insert_str(&single_line, cx);
                }
                return;
            }
            _ => {}
        }

        if ctrl_or_cmd || ks.modifiers.alt {
            return;
        }

        if let Some(ch) = ks.key_char.as_deref() {
            if !ch.is_empty() && !ch.chars().all(char::is_control) {
                self.insert_str(ch, cx);
            }
        } else if ks.key == "space" {
            self.insert_str(" ", cx);
        }
    }
}

impl Render for QuickInputPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if !self.is_open {
            return div().id("quick-input-closed");
        }

        let parsed = self.parsed();
        let mode = parsed.mode;
        let row_count = self.rows.len();
        let list_height = (row_count as f32 * ROW_HEIGHT_PX).min(MAX_LIST_HEIGHT_PX);
        let cursor_visible = self.cursor_blink.is_visible();

        let input_content = if self.input.is_empty() {
            div()
                .flex()
                .items_center()
                .gap(px(2.0))
                .child(render_text_with_block_cursor(
                    "",
                    0,
                    cursor_visible,
                    rgb(0x60a5fa).into(),
                    rgb(0x15171c).into(),
                ))
                .child(
                    div()
                        .text_sm()
                        .text_color(rgb(0x64748b))
                        .child(mode.placeholder()),
                )
        } else {
            div()
                .text_sm()
                .text_color(rgb(0xf1f5f9))
                .child(render_text_with_block_cursor(
                    &self.input,
                    self.cursor_byte,
                    cursor_visible,
                    rgb(0x60a5fa).into(),
                    rgb(0x15171c).into(),
                ))
        };

        let results_body = if row_count == 0 {
            let empty_text = self
                .empty_message
                .clone()
                .unwrap_or_else(|| "No matching results".to_string());
            div()
                .px(px(14.0))
                .py(px(16.0))
                .text_xs()
                .text_color(rgb(0x64748b))
                .child(empty_text)
        } else {
            let list = uniform_list(
                "quick-input-results",
                row_count,
                cx.processor(|this, range: Range<usize>, _window, cx| {
                    let mut items = Vec::with_capacity(range.len());
                    for row_idx in range {
                        let Some(row) = this.rows.get(row_idx) else {
                            continue;
                        };
                        match row {
                            QuickPickRow::Header { title, count } => {
                                items.push(
                                    div()
                                        .id(("qi-hdr", row_idx))
                                        .h(px(ROW_HEIGHT_PX))
                                        .px(px(12.0))
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .bg(rgb(0x181b23))
                                        .border_t_1()
                                        .border_color(rgb(0x262b36))
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(rgb(0x94a3b8))
                                                .child(title.clone()),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(rgb(0x64748b))
                                                .child(format!("{count}")),
                                        ),
                                );
                            }
                            QuickPickRow::Item(item) => {
                                let selected = this.selected_row == Some(row_idx);
                                let enabled = item.enabled;
                                let label_ranges =
                                    char_indices_to_byte_ranges(&item.label, &item.match_indices);
                                let highlights: Vec<(Range<usize>, HighlightStyle)> = label_ranges
                                    .into_iter()
                                    .map(|r| {
                                        (
                                            r,
                                            HighlightStyle {
                                                color: Some(rgb(0x60a5fa).into()),
                                                font_weight: Some(FontWeight::BOLD),
                                                ..Default::default()
                                            },
                                        )
                                    })
                                    .collect();
                                let styled_label =
                                    StyledText::new(item.label.clone()).with_highlights(highlights);

                                let mut left = div()
                                    .flex()
                                    .items_center()
                                    .gap(px(8.0))
                                    .min_w_0()
                                    .flex_1()
                                    .overflow_hidden();

                                if let Some(badge) = &item.badge {
                                    left = left.child(
                                        div()
                                            .flex_none()
                                            .px(px(5.0))
                                            .py(px(1.0))
                                            .rounded(px(3.0))
                                            .bg(rgb(badge.bg_hex))
                                            .text_xs()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(rgb(badge.fg_hex))
                                            .child(badge.label.clone()),
                                    );
                                }

                                left = left.child(
                                    div()
                                        .text_sm()
                                        .text_color(if !enabled {
                                            rgb(0x64748b)
                                        } else if selected {
                                            rgb(0xffffff)
                                        } else {
                                            rgb(0xe2e8f0)
                                        })
                                        .child(styled_label),
                                );

                                if let Some(detail) = &item.detail {
                                    left = left.child(
                                        div()
                                            .text_xs()
                                            .text_color(if selected {
                                                rgb(0xcbd5e1)
                                            } else {
                                                rgb(0x64748b)
                                            })
                                            .child(detail.clone()),
                                    );
                                }

                                let mut row_el = div()
                                    .id(("qi-row", row_idx))
                                    .h(px(ROW_HEIGHT_PX))
                                    .px(px(12.0))
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.0))
                                    .bg(if selected {
                                        rgb(0x28354d)
                                    } else {
                                        rgb(0x1b1e26)
                                    })
                                    .child(left);

                                if let Some(shortcut) = &item.shortcut {
                                    row_el = row_el.child(
                                        div()
                                            .flex_none()
                                            .px(px(5.0))
                                            .py(px(1.0))
                                            .rounded(px(3.0))
                                            .bg(rgb(0x252a36))
                                            .border_1()
                                            .border_color(rgb(0x333b4a))
                                            .text_xs()
                                            .text_color(rgb(0x94a3b8))
                                            .child(shortcut.clone()),
                                    );
                                }

                                if enabled {
                                    row_el = row_el
                                        .cursor_pointer()
                                        .hover(|s| s.bg(rgb(0x242c3d)))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.accept_row_index(row_idx, cx);
                                        }));
                                }

                                items.push(row_el);
                            }
                        }
                    }
                    items
                }),
            )
            .track_scroll(&self.scroll_handle)
            .h(px(list_height))
            .w_full();

            div().w_full().py(px(4.0)).child(list)
        };

        div()
            .id("quick-input-backdrop")
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::on_key_down))
            .absolute()
            .inset_0()
            .bg(rgba(0x0b0d1278))
            .flex()
            .justify_center()
            .items_start()
            .pt(px(TITLE_BAR_HEIGHT + 16.0))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.dismiss(cx);
                }),
            )
            .child(
                div()
                    .id("quick-input-card")
                    .w(px(620.0))
                    .rounded(px(8.0))
                    .bg(rgb(0x1b1e26))
                    .border_1()
                    .border_color(rgb(0x3b4458))
                    .overflow_hidden()
                    .flex()
                    .flex_col()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    // Header: mode badge + single-line input
                    .child(
                        div()
                            .px(px(12.0))
                            .py(px(10.0))
                            .bg(rgb(0x20242e))
                            .border_b_1()
                            .border_color(rgb(0x2e3545))
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .flex_none()
                                    .px(px(6.0))
                                    .py(px(2.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(mode.badge_color()))
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xffffff))
                                    .child(mode.badge_label()),
                            )
                            .child(div().flex_1().min_w_0().overflow_hidden().child(input_content)),
                    )
                    // Results list
                    .child(results_body)
                    // Footer hints
                    .child(
                        div()
                            .px(px(12.0))
                            .py(px(5.0))
                            .bg(rgb(0x171a21))
                            .border_t_1()
                            .border_color(rgb(0x262b36))
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_xs()
                            .text_color(rgb(0x64748b))
                            .child("↑↓ Navigate  ·  Enter Select  ·  Esc Close")
                            .child("> Commands  ·  @ Symbols  ·  @: Grouped  ·  : Line"),
                    ),
            )
    }
}

fn prev_char_boundary(s: &str, byte_idx: usize) -> usize {
    let mut i = byte_idx.min(s.len());
    if i == 0 {
        return 0;
    }
    i -= 1;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn next_char_boundary(s: &str, byte_idx: usize) -> usize {
    let mut i = byte_idx.min(s.len());
    if i >= s.len() {
        return s.len();
    }
    i += 1;
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_quick_input_prefixes() {
        assert_eq!(
            parse_quick_input("player.rs"),
            ParsedQuickInput {
                mode: QuickInputMode::Files,
                query: "player.rs",
            }
        );
        assert_eq!(
            parse_quick_input("> build"),
            ParsedQuickInput {
                mode: QuickInputMode::Commands,
                query: "build",
            }
        );
        assert_eq!(
            parse_quick_input("@update"),
            ParsedQuickInput {
                mode: QuickInputMode::Symbols {
                    group_by_category: false,
                },
                query: "update",
            }
        );
        assert_eq!(
            parse_quick_input("@: fn"),
            ParsedQuickInput {
                mode: QuickInputMode::Symbols {
                    group_by_category: true,
                },
                query: "fn",
            }
        );
        assert_eq!(
            parse_quick_input(":42"),
            ParsedQuickInput {
                mode: QuickInputMode::GoToLine,
                query: "42",
            }
        );
    }

    #[test]
    fn utf8_char_boundary_helpers_handle_multibyte() {
        let s = "aé🚀z";
        assert_eq!(next_char_boundary(s, 0), 1);
        assert_eq!(next_char_boundary(s, 1), 3);
        assert_eq!(next_char_boundary(s, 3), 7);
        assert_eq!(prev_char_boundary(s, 7), 3);
        assert_eq!(prev_char_boundary(s, 3), 1);
        assert_eq!(prev_char_boundary(s, 1), 0);
    }
}
