//! GPUI viewport panel displaying the offscreen Replicant render target and
//! forwarding pointer pan/zoom, 2D entity picking, and 2D TRS gizmo drags to `EngineHost`.

use std::cell::RefCell;
use std::rc::Rc;

use glam::Vec2;
use gpui::prelude::FluentBuilder;
use gpui::{
    AppContext, Bounds, Context, EventEmitter, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, Pixels, Point, Render,
    ScrollDelta, ScrollWheelEvent, Styled, Window, canvas, div, img, px, rgb,
};

use crate::host::{EditorMode, EngineHost};
use crate::ui::EditorChanged;

/// GPUI view that hosts the live Replicant offscreen viewport image.
pub struct ViewportPanel {
    host: Rc<RefCell<EngineHost>>,
    last_bounds: Rc<RefCell<Option<Bounds<Pixels>>>>,
    pan_last_pos: Option<Point<Pixels>>,
    lmb_dragging: bool,
    last_error: Option<String>,
}

impl EventEmitter<EditorChanged> for ViewportPanel {}

impl ViewportPanel {
    pub fn new(host: Rc<RefCell<EngineHost>>) -> Self {
        Self {
            host,
            last_bounds: Rc::new(RefCell::new(None)),
            pan_last_pos: None,
            lmb_dragging: false,
            last_error: None,
        }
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

    fn on_mouse_down(
        &mut self,
        event: &MouseDownEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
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
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.lmb_dragging {
            let (cursor, size) = self.cursor_and_size(event.position);
            if self
                .host
                .borrow_mut()
                .update_viewport_lmb_drag_2d(cursor, size)
            {
                cx.emit(EditorChanged);
                cx.notify();
            }
        }
        if let Some(prev) = self.pan_last_pos {
            let dx: f32 = (event.position.x - prev.x).into();
            let dy: f32 = (event.position.y - prev.y).into();
            self.pan_last_pos = Some(event.position);
            self.host.borrow_mut().pan_2d(Vec2::new(dx, dy));
            cx.notify();
        }
    }

    fn on_scroll_wheel(
        &mut self,
        event: &ScrollWheelEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let delta_y: f32 = match event.delta {
            ScrollDelta::Lines(pt) => pt.y,
            ScrollDelta::Pixels(pt) => {
                let py: f32 = pt.y.into();
                py / 32.0
            }
        };
        if delta_y.abs() < f32::EPSILON {
            return;
        }
        let factor = 1.12_f32.powf(delta_y);
        let (cursor_local, viewport_size) = self.cursor_and_size(event.position);

        self.host
            .borrow_mut()
            .zoom_2d(factor, cursor_local, viewport_size);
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

        let (latest_image, editor_mode) = {
            let h = self.host.borrow();
            (h.latest_image(), h.editor_mode())
        };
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
            .relative()
            .flex_1()
            .size_full()
            .overflow_hidden()
            .bg(rgb(0x181a20))
            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_mouse_down))
            .on_mouse_down(MouseButton::Middle, cx.listener(Self::on_mouse_down))
            .on_mouse_down(MouseButton::Right, cx.listener(Self::on_mouse_down))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_mouse_up))
            .on_mouse_up(MouseButton::Middle, cx.listener(Self::on_mouse_up))
            .on_mouse_up(MouseButton::Right, cx.listener(Self::on_mouse_up))
            .on_mouse_move(cx.listener(Self::on_mouse_move))
            .on_scroll_wheel(cx.listener(Self::on_scroll_wheel))
            .child(bounds_probe)
            .when_some(latest_image, |el, render_image| {
                el.child(img(render_image).size_full())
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
