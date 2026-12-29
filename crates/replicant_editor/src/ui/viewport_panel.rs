//! GPUI viewport panel displaying the offscreen Replicant render target and
//! forwarding pointer pan/zoom, 2D entity picking, and 2D TRS gizmo drags to `EngineHost`.

use std::cell::RefCell;
use std::rc::Rc;

use glam::Vec2;
use gpui::prelude::FluentBuilder;
use gpui::{
    AppContext, Bounds, Context, EventEmitter, FocusHandle, InteractiveElement, IntoElement,
    KeyDownEvent, KeyUpEvent, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent,
    ParentElement, Pixels, Point, Render, ScrollDelta, ScrollEvent, StatefulInteractiveElement,
    Styled, Window, canvas, div, img, px, rgb,
};
use replicant::{InputEvent, WindowId};

use crate::host::{EditorMode, EngineHost, FocusEditPolicy, ViewportFrame};
use crate::ui::EditorChanged;
use crate::ui::key_map::{gpui_keystroke_to_key_code, gpui_mouse_button_to_platform};

/// GPUI view that hosts the live Replicant offscreen viewport image.
pub struct ViewportPanel {
    host: Rc<RefCell<EngineHost>>,
    focus_handle: FocusHandle,
    last_bounds: Rc<RefCell<Option<Bounds<Pixels>>>>,
    pan_last_pos: Option<Point<Pixels>>,
    pie_last_cursor: Option<Vec2>,
    lmb_dragging: bool,
    last_error: Option<String>,
}

impl EventEmitter<EditorChanged> for ViewportPanel {}

impl ViewportPanel {
    pub fn new(host: Rc<RefCell<EngineHost>>, cx: &mut Context<Self>) -> Self {
        Self {
            host,
            focus_handle: cx.focus_handle(),
            last_bounds: Rc::new(RefCell::new(None)),
            pan_last_pos: None,
            pie_last_cursor: None,
            lmb_dragging: false,
            last_error: None,
        }
    }

    pub fn focus_handle(&self) -> FocusHandle {
        self.focus_handle.clone()
    }

    fn cursor_and_size(&self, position: Point<Pixels>) -> (Vec2, Vec2) {
        if let Some(bounds) = *self.last_bounds.borrow() {
            let cx_px: f32 = (position.x - bounds.origin.x).into();
            let cy_px: f32 = (position.y - bounds.origin.y).into();
            let w: f32 = bounds.size.width.into();
            let h: f32 = bounds.size.height.into();
            (Vec2::new(cx_px, cy_px), Vec2::new(w.max(1.0), h.max(1.0)))
        } else {
            (Vec2::ZERO, Vec2::new(1.0, 1.0))
        }
    }

    fn on_key_down(
        &mut self,
        event: &KeyDownEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.host.borrow().editor_mode() != EditorMode::Play {
            return;
        }
        if let Some(physical_key) = gpui_keystroke_to_key_code(&event.keystroke) {
            self.host.borrow_mut().apply_pie_input_event(&InputEvent::Key {
                window: WindowId::new(0, 0),
                physical_key,
                pressed: true,
                repeat: event.is_held,
            });
            cx.stop_propagation();
        }
    }

    fn on_key_up(
        &mut self,
        event: &KeyUpEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.host.borrow().editor_mode() != EditorMode::Play {
            return;
        }
        if let Some(physical_key) = gpui_keystroke_to_key_code(&event.keystroke) {
            self.host.borrow_mut().apply_pie_input_event(&InputEvent::Key {
                window: WindowId::new(0, 0),
                physical_key,
                pressed: false,
                repeat: false,
            });
            cx.stop_propagation();
        }
    }

    fn on_mouse_down(
        &mut self,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        window.focus(&self.focus_handle, cx);
        if self.host.borrow().editor_mode() == EditorMode::Play {
            self.host
                .borrow_mut()
                .apply_pie_input_event(&InputEvent::MouseButton {
                    window: WindowId::new(0, 0),
                    button: gpui_mouse_button_to_platform(event.button),
                    pressed: true,
                });
            cx.notify();
            return;
        }
        match event.button {
            MouseButton::Left => {
                let (cursor, size) = self.cursor_and_size(event.position);
                if self.host.borrow_mut().begin_viewport_lmb_2d(cursor, size) {
                    self.lmb_dragging = true;
                    cx.emit(EditorChanged);
                    cx.notify();
                }
            }
            MouseButton::Middle | MouseButton::Right => {
                self.pan_last_pos = Some(event.position);
                cx.notify();
            }
            _ => {}
        }
    }

    fn on_mouse_up(
        &mut self,
        event: &MouseUpEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.host.borrow().editor_mode() == EditorMode::Play {
            self.host
                .borrow_mut()
                .apply_pie_input_event(&InputEvent::MouseButton {
                    window: WindowId::new(0, 0),
                    button: gpui_mouse_button_to_platform(event.button),
                    pressed: false,
                });
            cx.notify();
            return;
        }
        match event.button {
            MouseButton::Left => {
                if self.lmb_dragging {
                    self.lmb_dragging = false;
                    if self.host.borrow_mut().end_viewport_lmb_drag_2d() {
                        cx.emit(EditorChanged);
                    }
                    cx.notify();
                }
            }
            MouseButton::Middle | MouseButton::Right => {
                self.pan_last_pos = None;
                cx.notify();
            }
            _ => {}
        }
    }

    fn on_mouse_move(
        &mut self,
        event: &MouseMoveEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.host.borrow().editor_mode() == EditorMode::Play {
            let (cursor, _size) = self.cursor_and_size(event.position);
            let scale = window.scale_factor();
            let mut h = self.host.borrow_mut();
            h.apply_pie_input_event(&InputEvent::CursorMoved {
                window: WindowId::new(0, 0),
                physical_position: [cursor.x * scale, cursor.y * scale],
                logical_position: [cursor.x, cursor.y],
            });
            if let Some(prev) = self.pie_last_cursor {
                let dx = cursor.x - prev.x;
                let dy = cursor.y - prev.y;
                if dx != 0.0 || dy != 0.0 {
                    h.apply_pie_input_event(&InputEvent::RawMouseMotion { delta: [dx, dy] });
                }
            }
            self.pie_last_cursor = Some(cursor);
            return;
        }
        self.pie_last_cursor = None;
        if self.lmb_dragging {
            let (cursor, size) = self.cursor_and_size(event.position);
            let mut host = self.host.borrow_mut();
            host.clear_viewport_hover_2d();
            if host.update_viewport_lmb_drag_2d(cursor, size) {
                cx.emit(EditorChanged);
                cx.notify();
            }
        } else if let Some(prev) = self.pan_last_pos {
            let dx: f32 = (event.position.x - prev.x).into();
            let dy: f32 = (event.position.y - prev.y).into();
            self.pan_last_pos = Some(event.position);
            let mut host = self.host.borrow_mut();
            host.clear_viewport_hover_2d();
            host.pan_2d(Vec2::new(dx, dy));
            cx.notify();
        } else {
            let (cursor, size) = self.cursor_and_size(event.position);
            self.host
                .borrow_mut()
                .update_viewport_hover_2d(cursor, size);
        }
    }

    fn on_scroll_wheel(
        &mut self,
        event: &ScrollEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let (delta_x, delta_y): (f32, f32) = match event.delta {
            ScrollDelta::Lines(pt) => (pt.x, pt.y),
            ScrollDelta::Pages(pt) => (pt.x * 10.0, pt.y * 10.0),
            ScrollDelta::Pixels(pt) => {
                let px_x: f32 = pt.x.into();
                let px_y: f32 = pt.y.into();
                (px_x / 32.0, px_y / 32.0)
            }
        };
        if self.host.borrow().editor_mode() == EditorMode::Play {
            if delta_x.abs() >= f32::EPSILON || delta_y.abs() >= f32::EPSILON {
                self.host
                    .borrow_mut()
                    .apply_pie_input_event(&InputEvent::MouseWheel {
                        window: WindowId::new(0, 0),
                        delta: [delta_x, delta_y],
                    });
            }
            return;
        }
        if delta_y.abs() < f32::EPSILON {
            return;
        }
        let factor = 1.12_f32.powf(delta_y);
        let (cursor_local, viewport_size) = self.cursor_and_size(event.position);

        let mut host = self.host.borrow_mut();
        host.zoom_2d(factor, cursor_local, viewport_size);
        host.update_viewport_hover_2d(cursor_local, viewport_size);
        cx.notify();
    }
}

impl Render for ViewportPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let scale_factor = window.scale_factor();

        // Sync offscreen target dimensions to the measured GPUI layout bounds.
        if let Some(bounds) = *self.last_bounds.borrow() {
            let logical_w: f32 = bounds.size.width.into();
            let logical_h: f32 = bounds.size.height.into();
            let phys_w = (logical_w * scale_factor).round().max(1.0) as u32;
            let phys_h = (logical_h * scale_factor).round().max(1.0) as u32;
            self.host
                .borrow_mut()
                .resize_viewport(phys_w, phys_h, scale_factor);
        }

        // Step one Replicant frame on the main thread and schedule the next animation frame.
        let ui_dirty = {
            let mut host = self.host.borrow_mut();
            host.set_pie_window_active(window.is_window_active());
            if let Err(err) = host.step_frame() {
                self.last_error = Some(err.to_string());
            }
            host.take_ui_dirty()
        };
        let view_entity = cx.entity().clone();
        window.on_next_frame(move |_window, cx| {
            cx.update_entity(&view_entity, |_view, cx| {
                if ui_dirty {
                    cx.emit(EditorChanged);
                }
                cx.notify();
            });
        });

        let (latest_frame, editor_mode, breadcrumbs) = {
            let h = self.host.borrow();
            (h.latest_frame(), h.editor_mode(), h.focus_breadcrumbs())
        };
        let is_focused = editor_mode.is_edit() && breadcrumbs.is_focused();
        let bounds_slot = Rc::clone(&self.last_bounds);

        let bounds_probe = canvas(
            move |bounds, _window, _cx| {
                *bounds_slot.borrow_mut() = Some(bounds);
            },
            |_bounds, _state, _window, _cx| {},
        )
        .size_full()
        .absolute()
        .top(px(0.0))
        .left(px(0.0));

        let mut root = div()
            .id("editor-viewport-panel")
            .relative()
            .flex_1()
            .size_full()
            .overflow_hidden()
            .bg(rgb(0x181a20))
            .track_focus(&self.focus_handle)
            .on_hover(cx.listener(|this, hovered: &bool, _window, _cx| {
                if !*hovered {
                    this.host.borrow_mut().clear_viewport_hover_2d();
                }
            }))
            .on_key_down(cx.listener(Self::on_key_down))
            .on_key_up(cx.listener(Self::on_key_up))
            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_mouse_down))
            .on_mouse_down(MouseButton::Middle, cx.listener(Self::on_mouse_down))
            .on_mouse_down(MouseButton::Right, cx.listener(Self::on_mouse_down))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_mouse_up))
            .on_mouse_up(MouseButton::Middle, cx.listener(Self::on_mouse_up))
            .on_mouse_up(MouseButton::Right, cx.listener(Self::on_mouse_up))
            .on_mouse_move(cx.listener(Self::on_mouse_move))
            .on_scroll(cx.listener(Self::on_scroll_wheel))
            .child(bounds_probe)
            .when_some(latest_frame, |el, frame| match frame {
                ViewportFrame::Image(render_image) => el.child(img(render_image).size_full()),
                #[cfg(target_os = "windows")]
                ViewportFrame::SharedSurface(surf) => el.child(
                    gpui::surface(surf)
                        .object_fit(gpui::ObjectFit::Fill)
                        .size_full(),
                ),
            });

        if editor_mode.is_playing_or_paused() {
            let badge_bg = if editor_mode == EditorMode::Play {
                rgb(0x15803d)
            } else {
                rgb(0xb45309)
            };
            root = root
                .border_2()
                .border_color(badge_bg)
                .child(
                    div()
                        .absolute()
                        .top(px(8.0))
                        .right(px(8.0))
                        .px(px(8.0))
                        .py(px(3.0))
                        .rounded(px(4.0))
                        .bg(badge_bg)
                        .text_xs()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(0xffffff))
                        .child(format!("PIE: {}", editor_mode.label())),
                );
        } else if is_focused {
            let mut crumb_trail = div().flex().items_center().gap(px(4.0));
            for (idx, item) in breadcrumbs.items.iter().enumerate() {
                if idx > 0 {
                    crumb_trail = crumb_trail.child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x64748b))
                            .child("›"),
                    );
                }
                let depth = item.depth;
                let item_entity = item.entity;
                let is_current = item.is_current;
                let label = item.label.clone();
                crumb_trail = crumb_trail.child(
                    div()
                        .id(("focus-crumb", depth))
                        .px(px(6.0))
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .bg(if is_current {
                            rgb(0x0f766e)
                        } else {
                            rgb(0x1e293b)
                        })
                        .text_xs()
                        .font_weight(if is_current {
                            gpui::FontWeight::SEMIBOLD
                        } else {
                            gpui::FontWeight::NORMAL
                        })
                        .text_color(if is_current {
                            rgb(0xf0fdfa)
                        } else {
                            rgb(0xcbd5e1)
                        })
                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                            cx.stop_propagation();
                        })
                        .on_click(cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            if is_current {
                                if let Some(e) = item_entity {
                                    this.host.borrow_mut().select_entity(Some(e));
                                }
                            } else {
                                this.host.borrow_mut().pop_entity_focus_to(depth);
                            }
                            cx.emit(EditorChanged);
                            cx.notify();
                        }))
                        .child(label),
                );
            }

            let mut right_controls = div().flex().items_center().gap(px(6.0));
            if let Some(ref policy) = breadcrumbs.active_policy {
                right_controls = right_controls.child(
                    div()
                        .px(px(6.0))
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .bg(rgb(0x134e4a))
                        .text_xs()
                        .text_color(rgb(0x99f6e4))
                        .child(policy.label()),
                );
                match policy {
                    FocusEditPolicy::EditPrefabInstance { prefab_root } => {
                        let prefab_root = *prefab_root;
                        right_controls = right_controls
                            .child(
                                div()
                                    .id("focus-prefab-apply")
                                    .px(px(6.0))
                                    .py(px(2.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .bg(rgb(0x1e3a5f))
                                    .text_xs()
                                    .text_color(rgb(0xbfdbfe))
                                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                        cx.stop_propagation();
                                    })
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        let _ = this
                                            .host
                                            .borrow_mut()
                                            .apply_prefab_overrides(prefab_root);
                                        cx.emit(EditorChanged);
                                        cx.notify();
                                    }))
                                    .child("Apply"),
                            )
                            .child(
                                div()
                                    .id("focus-prefab-revert")
                                    .px(px(6.0))
                                    .py(px(2.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .bg(rgb(0x334155))
                                    .text_xs()
                                    .text_color(rgb(0xe2e8f0))
                                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                        cx.stop_propagation();
                                    })
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        let _ = this
                                            .host
                                            .borrow_mut()
                                            .revert_prefab_overrides(prefab_root);
                                        cx.emit(EditorChanged);
                                        cx.notify();
                                    }))
                                    .child("Revert"),
                            )
                            .child(
                                div()
                                    .id("focus-prefab-detach")
                                    .px(px(6.0))
                                    .py(px(2.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .bg(rgb(0x3b2f4a))
                                    .text_xs()
                                    .text_color(rgb(0xe9d5ff))
                                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                        cx.stop_propagation();
                                    })
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        let _ = this
                                            .host
                                            .borrow_mut()
                                            .make_prefab_independent(prefab_root);
                                        cx.emit(EditorChanged);
                                        cx.notify();
                                    }))
                                    .child("Make Independent"),
                            );
                    }
                    FocusEditPolicy::EditPrefabSource { .. } => {
                        right_controls = right_controls.child(
                            div()
                                .id("focus-prefab-save")
                                .px(px(6.0))
                                .py(px(2.0))
                                .rounded(px(3.0))
                                .cursor_pointer()
                                .bg(rgb(0x14532d))
                                .text_xs()
                                .text_color(rgb(0xdcfce7))
                                .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                    cx.stop_propagation();
                                })
                                .on_click(cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    let _ = this.host.borrow_mut().save_focused_prefab_source();
                                    cx.emit(EditorChanged);
                                    cx.notify();
                                }))
                                .child("Save Prefab"),
                        );
                    }
                    FocusEditPolicy::EditScene | FocusEditPolicy::EditDetachedCopy => {}
                }
            }
            let studio_on = breadcrumbs.studio_lighting;
            right_controls = right_controls
                .child(
                    div()
                        .id("focus-recenter-origin-btn")
                        .px(px(6.0))
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .bg(rgb(0x1e293b))
                        .text_xs()
                        .text_color(rgb(0xcbd5e1))
                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                            cx.stop_propagation();
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            let _ = this.host.borrow_mut().recenter_focus_origin_to_bounds();
                            cx.emit(EditorChanged);
                            cx.notify();
                        }))
                        .child("Recenter"),
                )
                .child(
                    div()
                        .id("focus-play-entity-btn")
                        .px(px(6.0))
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .bg(rgb(0x14532d))
                        .text_xs()
                        .text_color(rgb(0xdcfce7))
                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                            cx.stop_propagation();
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            let _ = this.host.borrow_mut().enter_play_focused_entity();
                            cx.emit(EditorChanged);
                            cx.notify();
                        }))
                        .child("▶ Play"),
                )
                .child(
                    div()
                        .id("focus-studio-light-btn")
                        .px(px(6.0))
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .bg(if studio_on {
                            rgb(0xb45309)
                        } else {
                            rgb(0x1e293b)
                        })
                        .text_xs()
                        .text_color(if studio_on {
                            rgb(0xfef3c7)
                        } else {
                            rgb(0x94a3b8)
                        })
                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                            cx.stop_propagation();
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.host.borrow_mut().toggle_focus_studio_lighting();
                            cx.emit(EditorChanged);
                            cx.notify();
                        }))
                        .child("Studio Light"),
                )
                .child(
                    div()
                        .id("focus-exit-btn")
                    .px(px(6.0))
                    .py(px(2.0))
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .bg(rgb(0x334155))
                    .text_xs()
                    .text_color(rgb(0xf8fafc))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .on_click(cx.listener(|this, _, _, cx| {
                        cx.stop_propagation();
                        this.host.borrow_mut().exit_all_entity_focus();
                        cx.emit(EditorChanged);
                        cx.notify();
                    }))
                    .child("✕ Exit"),
            );

            root = root.border_2().border_color(rgb(0x2dd4bf)).child(
                div()
                    .absolute()
                    .top(px(6.0))
                    .left(px(8.0))
                    .right(px(8.0))
                    .px(px(8.0))
                    .py(px(4.0))
                    .rounded(px(5.0))
                    .bg(rgb(0x111827))
                    .border_1()
                    .border_color(rgb(0x0f766e))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .child(crumb_trail)
                    .child(right_controls),
            );
        }

        root.when_some(self.last_error.clone(), |el, err| {
            el.child(
                div()
                    .absolute()
                    .top(px(8.0))
                    .left(px(8.0))
                    .px(px(8.0))
                    .py(px(4.0))
                    .bg(rgb(0x6b1d24))
                    .text_color(rgb(0xffd6d9))
                    .child(format!("Viewport error: {err}")),
            )
        })
    }
}
