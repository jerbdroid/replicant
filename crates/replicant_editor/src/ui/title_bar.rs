//! Zed-style custom title bar integrating a hamburger menu, active project name,
//! active scene context, Play-In-Editor controls, and window caption controls into a
//! single 32px chrome row.

use std::cell::RefCell;
use std::rc::Rc;

use gpui::prelude::FluentBuilder;
use gpui::{
    Context, Decorations, EventEmitter, FontWeight, InteractiveElement, IntoElement, MouseButton,
    ParentElement, Render, StatefulInteractiveElement, Styled, Window, WindowControlArea, div, px,
    rgb, svg,
};

use crate::host::{EditorMode, EngineHost};
use crate::ui::EditorChanged;
use crate::ui::assets::{
    ICON_CONTINUE, ICON_PAUSE, ICON_PLAY, ICON_SLIDERS, ICON_STEP_OVER, ICON_STOP,
};
use crate::ui::window_controls::{TITLE_BAR_HEIGHT, window_controls};

/// Events emitted by [`TitleBar`] for workspace-level menus anchored below the bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TitleBarAction {
    ToggleHamburgerMenu,
    ToggleProjectSwitcher,
    TogglePlayConfig,
}

/// Custom window title bar view modeled after Zed's title bar.
pub struct TitleBar {
    host: Rc<RefCell<EngineHost>>,
    last_os_title: String,
    menu_open: bool,
    switcher_open: bool,
    play_config_open: bool,
}

impl EventEmitter<EditorChanged> for TitleBar {}
impl EventEmitter<TitleBarAction> for TitleBar {}

impl TitleBar {
    pub fn new(host: Rc<RefCell<EngineHost>>) -> Self {
        Self {
            host,
            last_os_title: String::new(),
            menu_open: false,
            switcher_open: false,
            play_config_open: false,
        }
    }

    pub fn set_menu_states(
        &mut self,
        menu_open: bool,
        switcher_open: bool,
        play_config_open: bool,
        cx: &mut Context<Self>,
    ) {
        if self.menu_open != menu_open
            || self.switcher_open != switcher_open
            || self.play_config_open != play_config_open
        {
            self.menu_open = menu_open;
            self.switcher_open = switcher_open;
            self.play_config_open = play_config_open;
            cx.notify();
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

        let (project_name, scene_label, is_dirty, editor_mode, mode_label) = {
            let h = self.host.borrow();
            let project_name = h.active_project_name().map(str::to_owned);
            let path_label = h
                .scene_tabs()
                .into_iter()
                .find(|t| t.is_active)
                .map(|t| t.title)
                .unwrap_or_else(|| "untitled.rscene.ron".to_string());
            let stats = h.stats();
            (
                project_name,
                path_label,
                h.is_dirty(),
                h.editor_mode(),
                stats.mode.label(),
            )
        };

        let has_project = project_name.is_some();
        let os_title = match (&project_name, is_dirty) {
            (Some(proj), true) => format!("{scene_label}* — {proj} — Replicant"),
            (Some(proj), false) => format!("{scene_label} — {proj} — Replicant"),
            (None, _) => "Replicant — Project Hub".to_string(),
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
            px(8.0)
        };

        let mode_badge = match editor_mode {
            EditorMode::Edit => None,
            EditorMode::Play => Some(("PLAYING", rgb(0x16a34a))),
            EditorMode::Paused => Some(("PAUSED", rgb(0xd97706))),
        };

        let menu_open = self.menu_open;
        let switcher_open = self.switcher_open;
        let play_config_open = self.play_config_open;
        let bar_color = if menu_open {
            rgb(0xffffff)
        } else {
            fg_primary
        };

        let hamburger_btn = div()
            .id("title-hamburger-menu")
            .w(px(24.0))
            .h(px(22.0))
            .rounded(px(4.0))
            .bg(if menu_open {
                rgb(0x3b82f6)
            } else {
                rgb(0x20232b)
            })
            .hover(move |s| {
                s.bg(if menu_open {
                    rgb(0x2563eb)
                } else {
                    rgb(0x2e3440)
                })
            })
            .cursor_pointer()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap(px(2.5))
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_click(cx.listener(|_, _, _, cx| {
                cx.emit(TitleBarAction::ToggleHamburgerMenu);
            }))
            .child(div().w(px(12.0)).h(px(1.5)).rounded(px(1.0)).bg(bar_color))
            .child(div().w(px(12.0)).h(px(1.5)).rounded(px(1.0)).bg(bar_color))
            .child(div().w(px(12.0)).h(px(1.5)).rounded(px(1.0)).bg(bar_color));

        let project_chip = div()
            .id("title-project-chip")
            .px(px(7.0))
            .py(px(2.0))
            .rounded(px(4.0))
            .bg(if switcher_open {
                rgb(0x2e3440)
            } else {
                bar_bg
            })
            .hover(|s| s.bg(rgb(0x2b303b)))
            .cursor_pointer()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(5.0))
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_click(cx.listener(|_, _, _, cx| {
                cx.emit(TitleBarAction::ToggleProjectSwitcher);
            }))
            .child(
                div()
                    .text_xs()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(if has_project { fg_primary } else { fg_muted })
                    .child(project_name.unwrap_or_else(|| "No Project".to_string())),
            )
            .child(div().text_xs().text_color(fg_muted).child("▾"));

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
                    // Zed-style left cluster: hamburger menu + active project name
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(6.0))
                            .child(hamburger_btn)
                            .child(project_chip),
                    )
                    // Centered scene context
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(6.0))
                            .when(has_project, |el| {
                                el.child(
                                    div()
                                        .text_xs()
                                        .text_color(fg_primary)
                                        .child(scene_label.clone()),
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
                                })
                            })
                            .when(!has_project, |el| {
                                el.child(
                                    div()
                                        .text_xs()
                                        .text_color(fg_muted)
                                        .child("Project Hub"),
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
                    .child(titlebar_icon_btn(
                        "title-pie-play",
                        !is_edit,
                        has_project,
                        if is_edit { ICON_PLAY } else { ICON_STOP },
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
                    .child(titlebar_icon_btn(
                        "title-pie-pause",
                        is_paused,
                        has_project && !is_edit,
                        if is_paused { ICON_CONTINUE } else { ICON_PAUSE },
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().toggle_pause_play_mode();
                            cx.emit(EditorChanged);
                            cx.notify();
                        }),
                    ))
                    .child(titlebar_icon_btn(
                        "title-pie-step",
                        false,
                        has_project && is_paused,
                        ICON_STEP_OVER,
                        cx.listener(|this, _, _, cx| {
                            let _ = this.host.borrow_mut().step_play_frame();
                            cx.emit(EditorChanged);
                            cx.notify();
                        }),
                    ))
                    .child(titlebar_icon_btn(
                        "title-pie-config",
                        play_config_open,
                        true,
                        ICON_SLIDERS,
                        cx.listener(|_, _, _, cx| {
                            cx.emit(TitleBarAction::TogglePlayConfig);
                        }),
                    ))
                    .when(show_window_controls, |el| {
                        el.child(div().w(px(6.0)))
                            .child(window_controls(is_maximized, is_active, bar_bg))
                    }),
            )
    }
}

fn titlebar_icon_btn(
    id: &'static str,
    active: bool,
    enabled: bool,
    icon_path: &'static str,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let icon_color = if !enabled {
        rgb(0x475569)
    } else if active {
        rgb(0xffffff)
    } else {
        rgb(0xd8dee9)
    };
    let mut el = div()
        .id(id)
        .w(px(24.0))
        .h(px(22.0))
        .rounded(px(4.0))
        .flex()
        .items_center()
        .justify_center()
        .bg(if !enabled {
            rgb(0x1e2129)
        } else if active {
            rgb(0x3b82f6)
        } else {
            rgb(0x2b303b)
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
    el.child(svg().path(icon_path).size(px(14.0)).text_color(icon_color))
}
