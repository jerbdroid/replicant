//! Root GPUI workspace layout: top toolbar (File, Undo/Redo, Gizmo tools, PIE controls,
//! 2D/3D toggle), Hierarchy panel, central ViewportPanel, Inspector panel, and status bar.

use std::cell::RefCell;
use std::rc::Rc;

use gpui::{
    AppContext, Context, Entity, FocusHandle, InteractiveElement, IntoElement, KeyDownEvent,
    ParentElement, Render, StatefulInteractiveElement, Styled, Subscription, Window, div, px, rgb,
};

use crate::host::{EditorMode, EngineHost};
use crate::ui::{
    AssetBrowserPanel, ConsolePanel, EditorChanged, HierarchyPanel, InspectorPanel, ViewportPanel,
};
use crate::viewport::{GizmoTool, ViewportMode};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum BottomTab {
    #[default]
    Assets,
    Console,
    Hidden,
}

/// Root GPUI view for the Replicant Editor window.
pub struct EditorWorkspace {
    host: Rc<RefCell<EngineHost>>,
    focus_handle: FocusHandle,
    hierarchy: Entity<HierarchyPanel>,
    viewport: Entity<ViewportPanel>,
    inspector: Entity<InspectorPanel>,
    asset_browser: Entity<AssetBrowserPanel>,
    console: Entity<ConsolePanel>,
    bottom_tab: BottomTab,
    _subscriptions: Vec<Subscription>,
}

impl EditorWorkspace {
    pub fn new(host: Rc<RefCell<EngineHost>>, cx: &mut Context<Self>) -> Self {
        let focus_handle = cx.focus_handle();
        let hierarchy = cx.new(|_cx| HierarchyPanel::new(Rc::clone(&host)));
        let viewport = cx.new(|_cx| ViewportPanel::new(Rc::clone(&host)));
        let inspector = cx.new(|_cx| InspectorPanel::new(Rc::clone(&host)));
        let asset_browser = cx.new(|_cx| AssetBrowserPanel::new(Rc::clone(&host)));
        let console = cx.new(|cx| ConsolePanel::new(Rc::clone(&host), cx));

        let sub_h = cx.subscribe(&hierarchy, |this, _, _: &EditorChanged, cx| {
            this.notify_all(cx);
        });
        let sub_i = cx.subscribe(&inspector, |this, _, _: &EditorChanged, cx| {
            this.notify_all(cx);
        });
        let sub_v = cx.subscribe(&viewport, |this, _, _: &EditorChanged, cx| {
            this.notify_all(cx);
        });
        let sub_a = cx.subscribe(&asset_browser, |this, _, _: &EditorChanged, cx| {
            this.notify_all(cx);
        });
        let sub_c = cx.subscribe(&console, |this, _, _: &EditorChanged, cx| {
            this.notify_all(cx);
        });

        Self {
            host,
            focus_handle,
            hierarchy,
            viewport,
            inspector,
            asset_browser,
            console,
            bottom_tab: BottomTab::Assets,
            _subscriptions: vec![sub_h, sub_i, sub_v, sub_a, sub_c],
        }
    }

    fn notify_all(&self, cx: &mut Context<Self>) {
        cx.update_entity(&self.hierarchy, |_, cx| cx.notify());
        cx.update_entity(&self.inspector, |_, cx| cx.notify());
        cx.update_entity(&self.asset_browser, |_, cx| cx.notify());
        cx.update_entity(&self.console, |_, cx| cx.notify());
        cx.notify();
    }

    fn do_undo(&mut self, cx: &mut Context<Self>) {
        if let Err(err) = self.host.borrow_mut().undo() {
            log::error!("Undo failed: {err}");
        }
        self.notify_all(cx);
    }

    fn do_redo(&mut self, cx: &mut Context<Self>) {
        if let Err(err) = self.host.borrow_mut().redo() {
            log::error!("Redo failed: {err}");
        }
        self.notify_all(cx);
    }

    fn do_save(&mut self, cx: &mut Context<Self>) {
        let path = self.host.borrow().default_scene_path();
        if let Err(err) = self.host.borrow_mut().save_scene_to_path(&path) {
            log::error!("Save scene failed ({}): {err}", path.display());
        }
        self.notify_all(cx);
    }

    fn do_open(&mut self, cx: &mut Context<Self>) {
        let path = self.host.borrow().default_scene_path();
        if let Err(err) = self.host.borrow_mut().open_scene_from_path(&path) {
            log::error!("Open scene failed ({}): {err}", path.display());
        }
        self.notify_all(cx);
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, _window: &mut Window, cx: &mut Context<Self>) {
        let ks = &event.keystroke;
        let ctrl_or_cmd = ks.modifiers.control || ks.modifiers.platform;
        match ks.key.as_str() {
            "z" if ctrl_or_cmd && ks.modifiers.shift => self.do_redo(cx),
            "z" if ctrl_or_cmd => self.do_undo(cx),
            "y" if ctrl_or_cmd => self.do_redo(cx),
            "s" if ctrl_or_cmd => self.do_save(cx),
            "q" if !ctrl_or_cmd => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Select);
                cx.notify();
            }
            "w" if !ctrl_or_cmd => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Move);
                cx.notify();
            }
            "e" if !ctrl_or_cmd => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Rotate);
                cx.notify();
            }
            "r" if !ctrl_or_cmd => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Scale);
                cx.notify();
            }
            "f" if !ctrl_or_cmd => {
                self.host.borrow_mut().focus_selected();
                cx.notify();
            }
            "delete" | "backspace" => {
                let _ = self.host.borrow_mut().delete_selected();
                self.notify_all(cx);
            }
            _ => {}
        }
    }
}

impl Render for EditorWorkspace {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (
            stats,
            show_grid,
            can_undo,
            can_redo,
            is_dirty,
            scene_label,
            status_text,
            gizmo_tool,
            editor_mode,
        ) = {
            let h = self.host.borrow();
            let path_label = h
                .scene_path()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "untitled.rscene.ron".to_string());
            (
                h.stats(),
                h.show_grid(),
                h.can_undo(),
                h.can_redo(),
                h.is_dirty(),
                if h.is_dirty() {
                    format!("{path_label}*")
                } else {
                    path_label
                },
                h.last_status().map(str::to_string),
                h.gizmo_tool(),
                h.editor_mode(),
            )
        };
        let is_2d = stats.mode == ViewportMode::Mode2D;
        let is_edit = editor_mode.is_edit();
        let is_paused = editor_mode == EditorMode::Paused;

        let toolbar = div()
            .h(px(38.0))
            .w_full()
            .px(px(10.0))
            .flex()
            .items_center()
            .justify_between()
            .bg(rgb(0x20232b))
            .border_b_1()
            .border_color(rgb(0x2e3340))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .child(
                        div()
                            .pr(px(6.0))
                            .text_sm()
                            .text_color(rgb(0xe5e9f0))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .child(format!("Replicant — {scene_label}")),
                    )
                    .child(toolbar_btn(
                        "file-new",
                        "New",
                        false,
                        is_edit,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().new_scene();
                            this.notify_all(cx);
                        }),
                    ))
                    .child(toolbar_btn(
                        "file-open",
                        "Open",
                        false,
                        is_edit,
                        cx.listener(|this, _, _, cx| this.do_open(cx)),
                    ))
                    .child(toolbar_btn(
                        "file-save",
                        if is_dirty { "Save*" } else { "Save" },
                        is_dirty,
                        is_edit,
                        cx.listener(|this, _, _, cx| this.do_save(cx)),
                    ))
                    .child(div().w(px(1.0)).h(px(16.0)).bg(rgb(0x334155)))
                    .child(toolbar_btn(
                        "edit-undo",
                        "Undo",
                        false,
                        is_edit && can_undo,
                        cx.listener(|this, _, _, cx| this.do_undo(cx)),
                    ))
                    .child(toolbar_btn(
                        "edit-redo",
                        "Redo",
                        false,
                        is_edit && can_redo,
                        cx.listener(|this, _, _, cx| this.do_redo(cx)),
                    ))
                    .child(div().w(px(1.0)).h(px(16.0)).bg(rgb(0x334155)))
                    .child(toolbar_btn(
                        "tool-select",
                        "Q:Sel",
                        gizmo_tool == GizmoTool::Select,
                        is_edit,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().set_gizmo_tool(GizmoTool::Select);
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "tool-move",
                        "W:Mov",
                        gizmo_tool == GizmoTool::Move,
                        is_edit,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().set_gizmo_tool(GizmoTool::Move);
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "tool-rotate",
                        "E:Rot",
                        gizmo_tool == GizmoTool::Rotate,
                        is_edit,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().set_gizmo_tool(GizmoTool::Rotate);
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "tool-scale",
                        "R:Scl",
                        gizmo_tool == GizmoTool::Scale,
                        is_edit,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().set_gizmo_tool(GizmoTool::Scale);
                            cx.notify();
                        }),
                    ))
                    .child(div().w(px(1.0)).h(px(16.0)).bg(rgb(0x334155)))
                    .child(toolbar_btn(
                        "pie-play",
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
                            this.notify_all(cx);
                        }),
                    ))
                    .child(toolbar_btn(
                        "pie-pause",
                        if is_paused { "Resume" } else { "Pause" },
                        is_paused,
                        !is_edit,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().toggle_pause_play_mode();
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "pie-step",
                        "Step",
                        false,
                        is_paused,
                        cx.listener(|this, _, _, cx| {
                            let _ = this.host.borrow_mut().step_play_frame();
                            this.notify_all(cx);
                        }),
                    ))
                    .child(div().w(px(1.0)).h(px(16.0)).bg(rgb(0x334155)))
                    .child(toolbar_btn(
                        "mode-2d-btn",
                        "2D",
                        is_2d,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().set_viewport_mode(ViewportMode::Mode2D);
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "mode-3d-btn",
                        "3D",
                        !is_2d,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().set_viewport_mode(ViewportMode::Mode3D);
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "grid-toggle-btn",
                        if show_grid { "Grid" } else { "NoGrid" },
                        show_grid,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().toggle_grid();
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "reset-cam-btn",
                        "Reset",
                        false,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().reset_camera();
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(0x9aa4b2))
                    .child(format!(
                        "{} | {}x{} | ({:.1}, {:.1}) {:.2}x | F{}",
                        stats.mode.label(),
                        stats.viewport_size.0,
                        stats.viewport_size.1,
                        stats.camera_center.x,
                        stats.camera_center.y,
                        stats.camera_zoom,
                        stats.frame_count,
                    )),
            );

        let bottom_dock_header = div()
            .h(px(26.0))
            .w_full()
            .px(px(8.0))
            .bg(rgb(0x1e212a))
            .border_t_1()
            .border_color(rgb(0x2e3340))
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .child(toolbar_btn(
                        "dock-assets",
                        "Assets",
                        self.bottom_tab == BottomTab::Assets,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.bottom_tab = BottomTab::Assets;
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "dock-console",
                        "Console",
                        self.bottom_tab == BottomTab::Console,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.bottom_tab = BottomTab::Console;
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "dock-hide",
                        if self.bottom_tab == BottomTab::Hidden {
                            "Show"
                        } else {
                            "Hide"
                        },
                        false,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.bottom_tab = if this.bottom_tab == BottomTab::Hidden {
                                BottomTab::Assets
                            } else {
                                BottomTab::Hidden
                            };
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(0x64748b))
                    .child(format!("Sink: {}", stats.sink_name)),
            );

        let mut bottom_section = div()
            .w_full()
            .bg(rgb(0x191c23))
            .flex()
            .flex_col()
            .child(bottom_dock_header);

        match self.bottom_tab {
            BottomTab::Assets => {
                bottom_section = bottom_section.child(
                    div()
                        .h(px(190.0))
                        .w_full()
                        .overflow_hidden()
                        .child(self.asset_browser.clone()),
                );
            }
            BottomTab::Console => {
                bottom_section = bottom_section.child(
                    div()
                        .h(px(190.0))
                        .w_full()
                        .overflow_hidden()
                        .child(self.console.clone()),
                );
            }
            BottomTab::Hidden => {}
        }

        let status_bar = div()
            .h(px(24.0))
            .w_full()
            .px(px(10.0))
            .flex()
            .items_center()
            .justify_between()
            .bg(rgb(0x181a20))
            .border_t_1()
            .border_color(rgb(0x2e3340))
            .text_xs()
            .text_color(rgb(0x94a3b8))
            .child(
                "LMB: Pick/Gizmo | RMB/MMB: Pan | Scroll: Zoom | Q/W/E/R: Tools | F: Focus | Ctrl+Z/Y/S",
            )
            .child(
                div()
                    .text_color(rgb(0xcbd5e1))
                    .child(status_text.unwrap_or_default()),
            );

        div()
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::on_key_down))
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(0x15171c))
            .text_color(rgb(0xe5e9f0))
            .child(toolbar)
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .flex()
                    .flex_row()
                    .overflow_hidden()
                    .child(self.hierarchy.clone())
                    .child(self.viewport.clone())
                    .child(self.inspector.clone()),
            )
            .child(bottom_section)
            .child(status_bar)
    }
}

fn toolbar_btn(
    id: &'static str,
    label: &'static str,
    active: bool,
    enabled: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let mut el = div()
        .id(id)
        .px(px(6.0))
        .py(px(3.0))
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
        el = el.cursor_pointer().on_click(on_click);
    }
    el.child(label)
}
