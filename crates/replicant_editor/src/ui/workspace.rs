//! Root GPUI workspace layout: top toolbar, side panel placeholders, and central viewport.

use std::cell::RefCell;
use std::rc::Rc;

use gpui::{
    AppContext, Context, Entity, InteractiveElement, IntoElement, ParentElement, Render,
    StatefulInteractiveElement, Styled, Window, div, px, rgb,
};

use crate::host::EngineHost;
use crate::ui::ViewportPanel;
use crate::viewport::ViewportMode;

/// Root GPUI view for the Replicant Editor window.
pub struct EditorWorkspace {
    host: Rc<RefCell<EngineHost>>,
    viewport: Entity<ViewportPanel>,
}

impl EditorWorkspace {
    pub fn new(host: Rc<RefCell<EngineHost>>, cx: &mut Context<Self>) -> Self {
        let viewport_host = Rc::clone(&host);
        let viewport = cx.new(|_cx| ViewportPanel::new(viewport_host));
        Self { host, viewport }
    }
}

impl Render for EditorWorkspace {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let stats = self.host.borrow().stats();
        let show_grid = self.host.borrow().show_grid();
        let is_2d = stats.mode == ViewportMode::Mode2D;

        let toolbar = div()
            .h(px(36.0))
            .w_full()
            .px(px(12.0))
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
                    .gap(px(10.0))
                    .child(
                        div()
                            .text_color(rgb(0xe5e9f0))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .child("Replicant Editor"),
                    )
                    .child(
                        div()
                            .id("mode-2d-btn")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .bg(if is_2d { rgb(0x3b82f6) } else { rgb(0x2b303b) })
                            .text_color(rgb(0xffffff))
                            .on_click(cx.listener(|this, _ev, _window, cx| {
                                this.host.borrow_mut().set_viewport_mode(ViewportMode::Mode2D);
                                cx.notify();
                            }))
                            .child("2D"),
                    )
                    .child(
                        div()
                            .id("mode-3d-btn")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .bg(if !is_2d { rgb(0x3b82f6) } else { rgb(0x2b303b) })
                            .text_color(rgb(0xffffff))
                            .on_click(cx.listener(|this, _ev, _window, cx| {
                                this.host.borrow_mut().set_viewport_mode(ViewportMode::Mode3D);
                                cx.notify();
                            }))
                            .child("3D"),
                    )
                    .child(
                        div()
                            .id("grid-toggle-btn")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .bg(if show_grid { rgb(0x334155) } else { rgb(0x2b303b) })
                            .text_color(rgb(0xd8dee9))
                            .on_click(cx.listener(|this, _ev, _window, cx| {
                                this.host.borrow_mut().toggle_grid();
                                cx.notify();
                            }))
                            .child(if show_grid { "Grid: On" } else { "Grid: Off" }),
                    )
                    .child(
                        div()
                            .id("reset-cam-btn")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .bg(rgb(0x2b303b))
                            .text_color(rgb(0xd8dee9))
                            .on_click(cx.listener(|this, _ev, _window, cx| {
                                this.host.borrow_mut().reset_camera();
                                cx.notify();
                            }))
                            .child("Reset View"),
                    ),
            )
            .child(
                div()
                    .text_color(rgb(0x9aa4b2))
                    .child(format!(
                        "{} | {}x{} | Cam ({:.1}, {:.1}) {:.2}x | Frame {}",
                        stats.mode.label(),
                        stats.viewport_size.0,
                        stats.viewport_size.1,
                        stats.camera_center.x,
                        stats.camera_center.y,
                        stats.camera_zoom,
                        stats.frame_count,
                    )),
            );

        let left_panel = div()
            .w(px(220.0))
            .h_full()
            .p(px(10.0))
            .bg(rgb(0x1c1f26))
            .border_r_1()
            .border_color(rgb(0x2e3340))
            .flex()
            .flex_col()
            .gap(px(6.0))
            .child(
                div()
                    .text_color(rgb(0xcbd5e1))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .child("Hierarchy"),
            )
            .child(
                div()
                    .text_color(rgb(0x64748b))
                    .child("Scene tree (Phase 2)"),
            );

        let right_panel = div()
            .w(px(260.0))
            .h_full()
            .p(px(10.0))
            .bg(rgb(0x1c1f26))
            .border_l_1()
            .border_color(rgb(0x2e3340))
            .flex()
            .flex_col()
            .gap(px(6.0))
            .child(
                div()
                    .text_color(rgb(0xcbd5e1))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .child("Inspector"),
            )
            .child(
                div()
                    .text_color(rgb(0x64748b))
                    .child("2D + SceneValue inspector (Phase 2)"),
            );

        let status_bar = div()
            .h(px(24.0))
            .w_full()
            .px(px(10.0))
            .flex()
            .items_center()
            .bg(rgb(0x181a20))
            .border_t_1()
            .border_color(rgb(0x2e3340))
            .text_color(rgb(0x94a3b8))
            .child("RMB/MMB Drag: Pan 2D  |  Scroll: Zoom to Cursor");

        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(0x15171c))
            .text_color(rgb(0xe5e9f0))
            .child(toolbar)
            .child(
                div()
                    .flex_1()
                    .w_full()
                    .flex()
                    .flex_row()
                    .overflow_hidden()
                    .child(left_panel)
                    .child(self.viewport.clone())
                    .child(right_panel),
            )
            .child(status_bar)
    }
}
