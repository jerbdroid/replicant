//! Zed-style custom title bar integrating window controls, app mark, active scene
//! context, and Play-In-Editor controls into a single 32px chrome row.

use std::cell::RefCell;
use std::rc::Rc;

use gpui::prelude::FluentBuilder;
use gpui::{
    Context, Decorations, EventEmitter, FontWeight, InteractiveElement, IntoElement, MouseButton,
    ParentElement, Render, StatefulInteractiveElement, Styled, Window, WindowControlArea, div, px,
    rgb,
};

use crate::host::{EditorMode, EngineHost};
use crate::ui::EditorChanged;
use crate::ui::window_controls::{TITLE_BAR_HEIGHT, window_controls};

/// Custom window title bar view modeled after Zed's title bar.
pub struct TitleBar {
    host: Rc<RefCell<EngineHost>>,
    last_os_title: String,
}

impl EventEmitter<EditorChanged> for TitleBar {}

impl TitleBar {
    pub fn new(host: Rc<RefCell<EngineHost>>) -> Self {
        Self {
            host,
            last_os_title: String::new(),
        }
    }

    fn sync_os_title(&mut self, title: &str, window: &mut Window) {
        if self.last_os_title != title {
            self.last_os_title = title.to_string();
            window.set_window_title(title);
        }
    }
}

impl Render for TitleBar {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let is_active = window.is_window_active();
        let is_maximized = window.is_maximized();
        let is_fullscreen = window.is_fullscreen();
        // On Windows, GPUI's `window_decorations()` always returns the default
        // `Decorations::Server` even when `appears_transparent: true` hides the
        // native title bar, so always render client-side window controls there.
        let show_window_controls = !is_fullscreen
            && (cfg!(target_os = "windows")
                || (cfg!(target_os = "linux")
                    && matches!(window.window_decorations(), Decorations::Client { .. })));

        let (scene_label, is_dirty, editor_mode, mode_label) = {
            let h = self.host.borrow();
            let path_label = h
                .scene_path()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "untitled.rscene.ron".to_string());
            let stats = h.stats();
            (
                path_label,
                h.is_dirty(),
                h.editor_mode(),
                stats.mode.label(),
            )
        };

        let os_title = if is_dirty {
            format!("{scene_label}* — Replicant")
        } else {
            format!("{scene_label} — Replicant")
        };
        self.sync_os_title(&os_title, window);

        let is_edit = editor_mode.is_edit();
        let is_paused = editor_mode == EditorMode::Paused;

        let bar_bg = if is_active {
            rgb(0x20232b)
        } else {
            rgb(0x1b1e25)
        };
        let fg_primary = if is_active {
            rgb(0xe5e9f0)
        } else {
            rgb(0x7a8494)
        };
        let fg_muted = if is_active {
            rgb(0x9aa4b2)
        } else {
            rgb(0x5c6675)
        };

        // macOS leaves room for the OS traffic lights when not fullscreen.
        let left_padding = if cfg!(target_os = "macos") && !is_fullscreen {
            px(76.0)
        } else {
            px(10.0)
        };

        let mode_badge = match editor_mode {
            EditorMode::Edit => None,
            EditorMode::Play => Some(("PLAYING", rgb(0x16a34a))),
            EditorMode::Paused => Some(("PAUSED", rgb(0xd97706))),
        };

        div()
            .id("custom-title-bar")
            .h(px(TITLE_BAR_HEIGHT))
            .w_full()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .bg(bar_bg)
            .border_b_1()
            .border_color(rgb(0x2e3340))
            // Left cluster + draggable spacer + center context
            .child(
                div()
                    .id("title-bar-drag-area")
                    .pl(left_padding)
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .window_control_area(WindowControlArea::Drag)
                    .when(!cfg!(target_os = "windows"), |el| {
                        el.on_mouse_down(MouseButton::Left, |event, window, _| {
                            if event.click_count == 2 {
                                window.titlebar_double_click();
                            } else {
                                window.start_window_move();
                            }
                        })
                    })
                    // Brand mark + app name
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .w(px(16.0))
                                    .h(px(16.0))
                                    .rounded(px(4.0))
                                    .bg(if is_active {
                                        rgb(0x3b82f6)
                                    } else {
                                        rgb(0x334155)
                                    })
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(0xffffff))
                                    .child("R"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(fg_primary)
                                    .child("Replicant"),
                            ),
                    )
                    // Centered scene context
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(fg_primary)
                                    .child(scene_label),
                            )
                            .when(is_dirty, |el| {
                                el.child(
                                    div()
                                        .w(px(6.0))
                                        .h(px(6.0))
                                        .rounded_full()
                                        .bg(rgb(0x3b82f6)),
                                )
                            })
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(fg_muted)
                                    .child(format!("— {mode_label}")),
                            )
                            .when_some(mode_badge, |el, (label, badge_bg)| {
                                el.child(
                                    div()
                                        .px(px(5.0))
                                        .py(px(1.0))
                                        .rounded(px(3.0))
                                        .bg(badge_bg)
                                        .text_xs()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgb(0xffffff))
                                        .child(label),
                                )
                            }),
                    )
                    // Spacer balancing left cluster
                    .child(div().w(px(8.0))),
            )
            // Right cluster: quick PIE controls + window caption controls
            .child(
                div()
                    .h_full()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(4.0))
                    .pr(if show_window_controls {
                        px(0.0)
                    } else {
                        px(10.0)
                    })
                    .child(titlebar_btn(
                        "title-pie-play",
                        if is_edit { "Play" } else { "Stop" },
                        !is_edit,
                        true,
                        cx.listener(|this, _, _, cx| {
                            let res = if this.host.borrow().editor_mode().is_edit() {
                                this.host.borrow_mut().enter_play_mode()
                            } else {
                                this.host.borrow_mut().stop_play_mode()
                            };
                            if let Err(err) = res {
                                log::error!("PIE transition failed: {err}");
                            }
                            cx.emit(EditorChanged);
                            cx.notify();
                        }),
                    ))
                    .child(titlebar_btn(
                        "title-pie-pause",
                        if is_paused { "Resume" } else { "Pause" },
                        is_paused,
                        !is_edit,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().toggle_pause_play_mode();
                            cx.emit(EditorChanged);
                            cx.notify();
                        }),
                    ))
                    .child(titlebar_btn(
                        "title-pie-step",
                        "Step",
                        false,
                        is_paused,
                        cx.listener(|this, _, _, cx| {
                            let _ = this.host.borrow_mut().step_play_frame();
                            cx.emit(EditorChanged);
                            cx.notify();
                        }),
                    ))
                    .when(show_window_controls, |el| {
                        el.child(div().w(px(6.0)))
                            .child(window_controls(is_maximized, is_active, bar_bg))
                    }),
            )
    }
}

fn titlebar_btn(
    id: &'static str,
    label: &'static str,
    active: bool,
    enabled: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let mut el = div()
        .id(id)
        .px(px(6.0))
        .py(px(2.0))
        .rounded(px(4.0))
        .text_xs()
        .bg(if !enabled {
            rgb(0x1e2129)
        } else if active {
            rgb(0x3b82f6)
        } else {
            rgb(0x2b303b)
        })
        .text_color(if !enabled {
            rgb(0x475569)
        } else if active {
            rgb(0xffffff)
        } else {
            rgb(0xd8dee9)
        });
    if enabled {
        el = el
            .cursor_pointer()
            .hover(move |s| {
                s.bg(if active {
                    rgb(0x2563eb)
                } else {
                    rgb(0x363d4a)
                })
            })
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_click(on_click);
    }
    el.child(label)
}
