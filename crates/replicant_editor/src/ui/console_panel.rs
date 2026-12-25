//! Console & CVar GPUI panel wired directly to Replicant's `Console`, `CVarRegistry`,
//! and `CommandRegistry`.

use std::cell::RefCell;
use std::rc::Rc;

use gpui::{
    Context, EventEmitter, FocusHandle, InteractiveElement, IntoElement, KeyDownEvent,
    ParentElement, Render, ScrollHandle, StatefulInteractiveElement, Styled, Window, div, px, rgb,
};
use replicant::console::ConsoleLevel;

use crate::host::EngineHost;
use crate::ui::EditorChanged;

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
    logs_scroll_handle: ScrollHandle,
    cvars_scroll_handle: ScrollHandle,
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
            logs_scroll_handle: ScrollHandle::new(),
            cvars_scroll_handle: ScrollHandle::new(),
        }
    }

    fn run_command(&mut self, cmd: &str, cx: &mut Context<Self>) {
        self.host.borrow_mut().run_console_command(cmd);
        cx.emit(EditorChanged);
        cx.notify();
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, _window: &mut Window, cx: &mut Context<Self>) {
        let ks = &event.keystroke;
        if ks.modifiers.control || ks.modifiers.platform || ks.modifiers.alt {
            return;
        }
        match ks.key.as_str() {
            "enter" => {
                let cmd = std::mem::take(&mut self.input_buffer);
                if !cmd.trim().is_empty() {
                    self.run_command(&cmd, cx);
                }
            }
            "backspace" => {
                self.input_buffer.pop();
                cx.notify();
            }
            "space" => {
                self.input_buffer.push(' ');
                cx.notify();
            }
            _ => {
                if let Some(ch) = &ks.key_char {
                    self.input_buffer.push_str(ch);
                    cx.notify();
                } else if ks.key.len() == 1 {
                    self.input_buffer.push_str(&ks.key);
                    cx.notify();
                }
            }
        }
    }
}

impl Render for ConsolePanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let is_logs = self.tab == ConsoleTab::Logs;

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
                            cx.notify();
                        }),
                    ))
                    .child(tab_chip(
                        "con-flt-warn",
                        "Warn+",
                        self.filter == LogFilter::WarnAndError,
                        cx.listener(|this, _, _, cx| {
                            this.filter = LogFilter::WarnAndError;
                            cx.notify();
                        }),
                    ))
                    .child(tab_chip(
                        "con-flt-err",
                        "Errors",
                        self.filter == LogFilter::ErrorsOnly,
                        cx.listener(|this, _, _, cx| {
                            this.filter = LogFilter::ErrorsOnly;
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
                            this.host.borrow_mut().clear_console();
                            cx.notify();
                        }),
                    )),
            );

        let body = if is_logs {
            let lines = self.host.borrow().console_lines(200);
            let mut list = div()
                .id("console-logs-scroll")
                .flex_1()
                .min_h_0()
                .flex()
                .flex_col()
                .gap(px(1.0))
                .pr(px(4.0))
                .overflow_y_scroll()
                .track_scroll(&self.logs_scroll_handle);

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
                let color = match line.level {
                    ConsoleLevel::Command => rgb(0x8cd2ff),
                    ConsoleLevel::Trace => rgb(0x9196a5),
                    ConsoleLevel::Debug => rgb(0xafb9c8),
                    ConsoleLevel::Info => rgb(0xebf0f5),
                    ConsoleLevel::Warn => rgb(0xffd75f),
                    ConsoleLevel::Error => rgb(0xff6969),
                };
                list = list.child(div().text_xs().text_color(color).child(line.text));
            }

            let prompt_text = if self.input_buffer.is_empty() {
                "> (click here and type a command, Enter to run)".to_string()
            } else {
                format!("> {}_", self.input_buffer)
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
                        .px(px(6.0))
                        .py(px(3.0))
                        .rounded(px(3.0))
                        .bg(rgb(0x14161b))
                        .border_1()
                        .border_color(rgb(0x2e3340))
                        .text_xs()
                        .text_color(if self.input_buffer.is_empty() {
                            rgb(0x64748b)
                        } else {
                            rgb(0xe2e8f0)
                        })
                        .child(prompt_text),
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
