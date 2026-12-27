//! Console & CVar GPUI panel wired directly to Replicant's `Console`, `CVarRegistry`,
//! and `CommandRegistry`.

use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;

use gpui::{
    ClipboardItem, ClipboardKind, Context, CursorStyle, EventEmitter, FocusHandle, HighlightStyle, Hsla,
    InteractiveElement, IntoElement, KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, ParentElement, Render, ScrollHandle, SharedString, StatefulInteractiveElement,
    Styled, StyledText, TextLayout, Window, div, px, rgb, rgba,
};
use replicant::console::ConsoleLevel;

use crate::host::EngineHost;
use crate::ui::EditorChanged;
use crate::ui::cursor::{CursorBlink, render_block_cursor};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ConsoleTab {
    #[default]
    Logs,
    CVars,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum LogFilter {
    #[default]
    All,
    WarnAndError,
    ErrorsOnly,
}

/// GPUI panel displaying console scrollback, command execution, and registered CVars.
pub struct ConsolePanel {
    host: Rc<RefCell<EngineHost>>,
    focus_handle: FocusHandle,
    tab: ConsoleTab,
    filter: LogFilter,
    input_buffer: String,
    cursor_blink: CursorBlink,
    logs_scroll_handle: ScrollHandle,
    cvars_scroll_handle: ScrollHandle,
    selection: Option<(usize, usize)>,
    is_selecting: bool,
    last_text_layout: Option<TextLayout>,
    last_text_snapshot: String,
}

impl EventEmitter<EditorChanged> for ConsolePanel {}

impl ConsolePanel {
    pub fn new(host: Rc<RefCell<EngineHost>>, cx: &mut Context<Self>) -> Self {
        Self {
            host,
            focus_handle: cx.focus_handle(),
            tab: ConsoleTab::Logs,
            filter: LogFilter::All,
            input_buffer: String::new(),
            cursor_blink: CursorBlink::new(),
            logs_scroll_handle: ScrollHandle::new(),
            cvars_scroll_handle: ScrollHandle::new(),
            selection: None,
            is_selecting: false,
            last_text_layout: None,
            last_text_snapshot: String::new(),
        }
    }

    #[must_use]
    pub fn is_text_input_focused(&self, window: &Window) -> bool {
        self.tab == ConsoleTab::Logs && self.focus_handle.is_focused(window)
    }

    fn run_command(&mut self, cmd: &str, cx: &mut Context<Self>) {
        self.host.borrow_mut().run_console_command(cmd);
        cx.emit(EditorChanged);
        cx.notify();
    }

    fn clear_selection(&mut self) {
        self.selection = None;
        self.is_selecting = false;
    }

    fn selection_range(&self) -> Option<Range<usize>> {
        let (a, b) = self.selection?;
        let len = self.last_text_snapshot.len();
        let start = clamp_char_boundary(&self.last_text_snapshot, a.min(b).min(len));
        let end = clamp_char_boundary(&self.last_text_snapshot, a.max(b).min(len));
        (start < end).then_some(start..end)
    }

    fn selected_text(&self) -> Option<&str> {
        let range = self.selection_range()?;
        self.last_text_snapshot.get(range)
    }

    fn copy_to_clipboard(&self, all_if_empty: bool, cx: &mut Context<Self>) {
        let text = if let Some(sel) = self.selected_text() {
            sel
        } else if all_if_empty && !self.last_text_snapshot.is_empty() {
            &self.last_text_snapshot
        } else {
            return;
        };
        cx.write_clipboard(
            ClipboardKind::Standard,
            ClipboardItem::new_string(text.to_string()),
        );
    }

    fn index_for_mouse_position(&self, position: gpui::Point<gpui::Pixels>) -> Option<usize> {
        let layout = self.last_text_layout.as_ref()?;
        let raw = match layout.index_for_position(position) {
            Ok(ix) | Err(ix) => ix,
        };
        Some(clamp_char_boundary(&self.last_text_snapshot, raw))
    }

    fn on_logs_mouse_down(
        &mut self,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        window.focus(&self.focus_handle, cx);
        self.cursor_blink.reset(cx, |this| &mut this.cursor_blink);
        let Some(ix) = self.index_for_mouse_position(event.position) else {
            return;
        };
        match event.click_count {
            2 => {
                let range = word_range_at(&self.last_text_snapshot, ix);
                self.selection = Some((range.start, range.end));
                self.is_selecting = false;
            }
            3 => {
                let range = line_range_at(&self.last_text_snapshot, ix);
                self.selection = Some((range.start, range.end));
                self.is_selecting = false;
            }
            _ => {
                if event.modifiers.shift
                    && let Some((anchor, _)) = self.selection
                {
                    self.selection = Some((anchor, ix));
                } else {
                    self.selection = Some((ix, ix));
                }
                self.is_selecting = true;
            }
        }
        cx.stop_propagation();
        cx.notify();
    }

    fn on_logs_mouse_move(
        &mut self,
        event: &MouseMoveEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if !self.is_selecting {
            return;
        }
        let Some(ix) = self.index_for_mouse_position(event.position) else {
            return;
        };
        if let Some((anchor, head)) = self.selection
            && head != ix
        {
            self.selection = Some((anchor, ix));
            cx.notify();
        }
    }

    fn on_logs_mouse_up(
        &mut self,
        _event: &MouseUpEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.is_selecting {
            self.is_selecting = false;
            if let Some((a, b)) = self.selection
                && a == b
            {
                self.selection = None;
            }
            cx.notify();
        }
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, _window: &mut Window, cx: &mut Context<Self>) {
        let ks = &event.keystroke;
        let ctrl_or_cmd = ks.modifiers.control || ks.modifiers.platform;
        if ctrl_or_cmd && !ks.modifiers.alt {
            match ks.key.as_str() {
                "c" if self.tab == ConsoleTab::Logs => {
                    self.copy_to_clipboard(false, cx);
                    cx.stop_propagation();
                }
                "a" if self.tab == ConsoleTab::Logs => {
                    let len = self.last_text_snapshot.len();
                    if len > 0 {
                        self.selection = Some((0, len));
                        self.is_selecting = false;
                        cx.notify();
                    }
                    cx.stop_propagation();
                }
                "backspace" | "delete" if self.tab == ConsoleTab::Logs => {
                    cx.stop_propagation();
                }
                _ => {}
            }
            return;
        }
        if ks.modifiers.alt || self.tab != ConsoleTab::Logs {
            return;
        }
        match ks.key.as_str() {
            "escape" if self.selection.is_some() => {
                self.clear_selection();
                cx.stop_propagation();
                cx.notify();
            }
            "escape" => {}
            "enter" => {
                cx.stop_propagation();
                let cmd = std::mem::take(&mut self.input_buffer);
                self.cursor_blink.reset(cx, |this| &mut this.cursor_blink);
                if !cmd.trim().is_empty() {
                    self.run_command(&cmd, cx);
                }
            }
            "backspace" => {
                cx.stop_propagation();
                self.input_buffer.pop();
                self.cursor_blink.reset(cx, |this| &mut this.cursor_blink);
                cx.notify();
            }
            "delete" => {
                cx.stop_propagation();
            }
            "space" => {
                cx.stop_propagation();
                self.input_buffer.push(' ');
                self.cursor_blink.reset(cx, |this| &mut this.cursor_blink);
                cx.notify();
            }
            _ => {
                if let Some(ch) = &ks.key_char {
                    if !ch.is_empty() && !ch.chars().all(char::is_control) {
                        self.input_buffer.push_str(ch);
                        self.cursor_blink.reset(cx, |this| &mut this.cursor_blink);
                        cx.notify();
                    }
                    cx.stop_propagation();
                } else if ks.key.len() == 1 {
                    self.input_buffer.push_str(&ks.key);
                    self.cursor_blink.reset(cx, |this| &mut this.cursor_blink);
                    cx.notify();
                    cx.stop_propagation();
                }
            }
        }
    }
}

impl Render for ConsolePanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let is_logs = self.tab == ConsoleTab::Logs;
        let is_focused = self.focus_handle.is_focused(window);
        self.cursor_blink
            .sync_active(is_logs && is_focused, cx, |this| &mut this.cursor_blink);
        let has_selection = self.selection_range().is_some();

        let header = div()
            .pb(px(4.0))
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .child(tab_chip(
                        "con-tab-logs",
                        "Logs",
                        is_logs,
                        cx.listener(|this, _, _, cx| {
                            this.tab = ConsoleTab::Logs;
                            cx.notify();
                        }),
                    ))
                    .child(tab_chip(
                        "con-tab-cvars",
                        "CVars",
                        !is_logs,
                        cx.listener(|this, _, _, cx| {
                            this.tab = ConsoleTab::CVars;
                            this.clear_selection();
                            cx.notify();
                        }),
                    ))
                    .child(div().w(px(6.0)))
                    .child(tab_chip(
                        "con-flt-all",
                        "All",
                        self.filter == LogFilter::All,
                        cx.listener(|this, _, _, cx| {
                            this.filter = LogFilter::All;
                            this.clear_selection();
                            cx.notify();
                        }),
                    ))
                    .child(tab_chip(
                        "con-flt-warn",
                        "Warn+",
                        self.filter == LogFilter::WarnAndError,
                        cx.listener(|this, _, _, cx| {
                            this.filter = LogFilter::WarnAndError;
                            this.clear_selection();
                            cx.notify();
                        }),
                    ))
                    .child(tab_chip(
                        "con-flt-err",
                        "Errors",
                        self.filter == LogFilter::ErrorsOnly,
                        cx.listener(|this, _, _, cx| {
                            this.filter = LogFilter::ErrorsOnly;
                            this.clear_selection();
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .child(tab_chip(
                        "con-cmd-copy",
                        if has_selection { "Copy Sel" } else { "Copy" },
                        has_selection,
                        cx.listener(|this, _, _, cx| this.copy_to_clipboard(true, cx)),
                    ))
                    .child(tab_chip(
                        "con-cmd-help",
                        "help",
                        false,
                        cx.listener(|this, _, _, cx| this.run_command("help", cx)),
                    ))
                    .child(tab_chip(
                        "con-cmd-cvars",
                        "cvar_list",
                        false,
                        cx.listener(|this, _, _, cx| this.run_command("cvar_list", cx)),
                    ))
                    .child(tab_chip(
                        "con-cmd-clear",
                        "Clear",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.clear_selection();
                            this.last_text_snapshot.clear();
                            this.last_text_layout = None;
                            this.host.borrow_mut().clear_console();
                            cx.notify();
                        }),
                    )),
            );

        let body = if is_logs {
            let lines = self.host.borrow().console_lines(200);
            let mut full_text = String::new();
            let mut line_spans: Vec<(Range<usize>, Hsla)> = Vec::new();
            for line in lines {
                let keep = match self.filter {
                    LogFilter::All => true,
                    LogFilter::WarnAndError => {
                        matches!(line.level, ConsoleLevel::Warn | ConsoleLevel::Error)
                    }
                    LogFilter::ErrorsOnly => line.level == ConsoleLevel::Error,
                };
                if !keep {
                    continue;
                }
                if !full_text.is_empty() {
                    full_text.push('\n');
                }
                let start = full_text.len();
                full_text.push_str(&line.text);
                let end = full_text.len();
                let color: Hsla = match line.level {
                    ConsoleLevel::Command => rgb(0x8cd2ff).into(),
                    ConsoleLevel::Trace => rgb(0x9196a5).into(),
                    ConsoleLevel::Debug => rgb(0xafb9c8).into(),
                    ConsoleLevel::Info => rgb(0xebf0f5).into(),
                    ConsoleLevel::Warn => rgb(0xffd75f).into(),
                    ConsoleLevel::Error => rgb(0xff6969).into(),
                };
                line_spans.push((start..end, color));
            }

            if full_text != self.last_text_snapshot {
                self.last_text_snapshot = full_text.clone();
                if let Some((a, b)) = self.selection {
                    let len = self.last_text_snapshot.len();
                    let na = clamp_char_boundary(&self.last_text_snapshot, a.min(len));
                    let nb = clamp_char_boundary(&self.last_text_snapshot, b.min(len));
                    self.selection = Some((na, nb));
                }
            }

            let selection = self.selection_range();
            let highlights =
                build_log_highlights(&full_text, &line_spans, selection, rgba(0x2563eb99).into());

            let styled = StyledText::new(SharedString::from(full_text)).with_highlights(highlights);
            self.last_text_layout = Some(styled.layout().clone());

            let list = div()
                .id("console-logs-scroll")
                .flex_1()
                .min_h_0()
                .pr(px(4.0))
                .overflow_y_scroll()
                .track_scroll(&self.logs_scroll_handle)
                .child(
                    div()
                        .id("console-logs-text")
                        .w_full()
                        .min_h_full()
                        .text_xs()
                        .cursor(CursorStyle::IBeam)
                        .on_mouse_down(MouseButton::Left, cx.listener(Self::on_logs_mouse_down))
                        .on_mouse_move(cx.listener(Self::on_logs_mouse_move))
                        .on_mouse_up(MouseButton::Left, cx.listener(Self::on_logs_mouse_up))
                        .on_mouse_up_out(MouseButton::Left, cx.listener(Self::on_logs_mouse_up))
                        .child(styled),
                );

            let prompt_content = if self.input_buffer.is_empty() {
                if is_focused {
                    div()
                        .flex()
                        .items_center()
                        .child(div().text_color(rgb(0xe2e8f0)).child("> "))
                        .child(render_block_cursor(
                            self.cursor_blink.is_visible(),
                            rgb(0xe2e8f0).into(),
                        ))
                        .child(
                            div()
                                .text_color(rgb(0x64748b))
                                .child("(type a command, Enter to run)"),
                        )
                } else {
                    div()
                        .flex()
                        .items_center()
                        .text_color(rgb(0x64748b))
                        .child("> (click here and type a command, Enter to run)")
                }
            } else {
                let mut row = div()
                    .flex()
                    .items_center()
                    .text_color(rgb(0xe2e8f0))
                    .child(format!("> {}", self.input_buffer));
                if is_focused {
                    row = row.child(render_block_cursor(
                        self.cursor_blink.is_visible(),
                        rgb(0xe2e8f0).into(),
                    ));
                }
                row
            };

            div()
                .flex_1()
                .min_h_0()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .overflow_hidden()
                .child(list)
                .child(
                    div()
                        .id("console-prompt-input")
                        .px(px(6.0))
                        .py(px(3.0))
                        .rounded(px(3.0))
                        .bg(rgb(0x14161b))
                        .border_1()
                        .border_color(if is_focused {
                            rgb(0x3b82f6)
                        } else {
                            rgb(0x2e3340)
                        })
                        .cursor(CursorStyle::IBeam)
                        .text_xs()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, window, cx| {
                                window.focus(&this.focus_handle, cx);
                                this.cursor_blink.reset(cx, |this| &mut this.cursor_blink);
                                cx.stop_propagation();
                                cx.notify();
                            }),
                        )
                        .child(prompt_content),
                )
                .into_any_element()
        } else {
            let cvars = self.host.borrow().cvars_snapshot();
            let mut list = div()
                .id("console-cvars-scroll")
                .flex_1()
                .min_h_0()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .pr(px(4.0))
                .overflow_y_scroll()
                .track_scroll(&self.cvars_scroll_handle);
            for cvar in cvars {
                list = list.child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.0))
                        .text_xs()
                        .child(
                            div()
                                .w(px(180.0))
                                .text_color(rgb(0x93c5fd))
                                .child(cvar.name),
                        )
                        .child(
                            div()
                                .w(px(80.0))
                                .text_color(rgb(0xfde68a))
                                .child(cvar.value),
                        )
                        .child(
                            div()
                                .flex_1()
                                .text_color(rgb(0x94a3b8))
                                .child(cvar.description),
                        ),
                );
            }
            list.into_any_element()
        };

        div()
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::on_key_down))
            .size_full()
            .p(px(8.0))
            .flex()
            .flex_col()
            .gap(px(4.0))
            .child(header)
            .child(body)
    }
}

fn tab_chip(
    id: &'static str,
    label: &'static str,
    active: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .px(px(6.0))
        .py(px(2.0))
        .rounded(px(3.0))
        .cursor_pointer()
        .text_xs()
        .bg(if active { rgb(0x2563eb) } else { rgb(0x2b303b) })
        .text_color(if active { rgb(0xffffff) } else { rgb(0xcbd5e1) })
        .on_click(on_click)
        .child(label)
}

fn clamp_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn word_range_at(text: &str, index: usize) -> Range<usize> {
    let ix = clamp_char_boundary(text, index);
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let mut start = ix;
    let mut end = ix;
    for (offset, ch) in text[..ix].char_indices().rev() {
        if is_word(ch) {
            start = offset;
        } else {
            break;
        }
    }
    for (offset, ch) in text[ix..].char_indices() {
        if is_word(ch) {
            end = ix + offset + ch.len_utf8();
        } else {
            break;
        }
    }
    if start == end && ix < text.len() {
        if let Some(ch) = text[ix..].chars().next() {
            return ix..(ix + ch.len_utf8());
        }
    }
    start..end
}

fn line_range_at(text: &str, index: usize) -> Range<usize> {
    let ix = clamp_char_boundary(text, index);
    let start = text[..ix].rfind('\n').map_or(0, |pos| pos + 1);
    let end = text[ix..].find('\n').map_or(text.len(), |pos| ix + pos);
    start..end
}

/// Builds non-overlapping, strictly ordered highlight runs covering line colors and
/// an optional selection background.
fn build_log_highlights(
    text: &str,
    line_spans: &[(Range<usize>, Hsla)],
    selection: Option<Range<usize>>,
    selection_bg: Hsla,
) -> Vec<(Range<usize>, HighlightStyle)> {
    let mut out = Vec::new();
    let sel = selection.filter(|r| r.start < r.end);
    let push_split = |out: &mut Vec<(Range<usize>, HighlightStyle)>,
                      range: Range<usize>,
                      color: Option<Hsla>| {
        if range.start >= range.end {
            return;
        }
        if let Some(sel) = &sel {
            let s = sel.start.max(range.start);
            let e = sel.end.min(range.end);
            if s < e {
                if range.start < s {
                    out.push((
                        range.start..s,
                        HighlightStyle {
                            color,
                            ..Default::default()
                        },
                    ));
                }
                out.push((
                    s..e,
                    HighlightStyle {
                        color,
                        background_color: Some(selection_bg),
                        ..Default::default()
                    },
                ));
                if e < range.end {
                    out.push((
                        e..range.end,
                        HighlightStyle {
                            color,
                            ..Default::default()
                        },
                    ));
                }
                return;
            }
        }
        if color.is_some() {
            out.push((
                range,
                HighlightStyle {
                    color,
                    ..Default::default()
                },
            ));
        }
    };

    let mut cursor = 0;
    for (range, color) in line_spans {
        if cursor < range.start {
            // Gap between lines (the '\n' separator).
            push_split(&mut out, cursor..range.start, None);
        }
        push_split(&mut out, range.clone(), Some(*color));
        cursor = range.end;
    }
    if cursor < text.len() {
        push_split(&mut out, cursor..text.len(), None);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_and_line_ranges() {
        let s = "ERROR failed_to_load: mesh.gltf\nWARN retry_count=2";
        assert_eq!(&s[word_range_at(s, 9)], "failed_to_load");
        assert_eq!(&s[line_range_at(s, 9)], "ERROR failed_to_load: mesh.gltf");
        assert_eq!(&s[line_range_at(s, 36)], "WARN retry_count=2");
    }

    #[test]
    fn highlights_split_across_selection_without_overlap() {
        let text = "line1\nline2";
        let c1: Hsla = rgb(0xebf0f5).into();
        let c2: Hsla = rgb(0xff6969).into();
        let sel_bg: Hsla = rgba(0x2563eb99).into();
        let spans = vec![(0..5, c1), (6..11, c2)];
        let hl = build_log_highlights(text, &spans, Some(3..8), sel_bg);

        assert!(!hl.is_empty());
        let mut prev_end = 0;
        for (range, style) in &hl {
            assert!(range.start >= prev_end, "ranges must not overlap");
            assert!(range.start < range.end, "ranges must be non-empty");
            assert!(text.is_char_boundary(range.start));
            assert!(text.is_char_boundary(range.end));
            prev_end = range.end;
            let expected_bg = range.start >= 3 && range.end <= 8;
            assert_eq!(style.background_color.is_some(), expected_bg);
        }
        assert_eq!(prev_end, text.len());
    }
}
