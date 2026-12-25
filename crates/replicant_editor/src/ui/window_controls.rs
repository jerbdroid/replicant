//! Client-side window caption controls (Minimize, Maximize/Restore, Close)
//! styled after Windows 11 / Zed's custom title bar.

use gpui::{
    InteractiveElement, IntoElement, MouseButton, ParentElement, StatefulInteractiveElement,
    Styled, Window, WindowControlArea, div, px, rgb,
};

/// Height of the custom title bar in logical pixels.
pub const TITLE_BAR_HEIGHT: f32 = 32.0;

/// Width of each caption button on Windows / Linux.
const CONTROL_BUTTON_WIDTH: f32 = 46.0;

/// Renders platform-appropriate caption buttons (Minimize, Maximize/Restore, Close)
/// for client-side decorated windows on Windows and Linux.
///
/// On macOS, native traffic lights are provided by the OS via
/// `TitlebarOptions::traffic_light_position`.
pub fn window_controls(
    is_maximized: bool,
    is_window_active: bool,
    bar_bg: gpui::Rgba,
) -> impl IntoElement {
    let icon_color = if is_window_active {
        rgb(0xcbd5e1)
    } else {
        rgb(0x64748b)
    };
    let hover_bg = rgb(0x2e3340);
    let active_bg = rgb(0x3b4252);
    let close_hover_bg = rgb(0xe81123);
    let close_active_bg = rgb(0xc50f1f);

    div()
        .flex()
        .flex_row()
        .items_center()
        .h_full()
        // Minimize button
        .child(
            div()
                .id("win-ctrl-min")
                .w(px(CONTROL_BUTTON_WIDTH))
                .h_full()
                .flex()
                .items_center()
                .justify_center()
                .cursor_pointer()
                .window_control_area(WindowControlArea::Min)
                .hover(move |s| s.bg(hover_bg).text_color(rgb(0xffffff)))
                .active(move |s| s.bg(active_bg))
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_click(|_, window: &mut Window, _| {
                    window.minimize_window();
                })
                .child(div().w(px(10.0)).h(px(1.0)).bg(icon_color)),
        )
        // Maximize / Restore button
        .child(
            div()
                .id("win-ctrl-max")
                .w(px(CONTROL_BUTTON_WIDTH))
                .h_full()
                .flex()
                .items_center()
                .justify_center()
                .cursor_pointer()
                .window_control_area(WindowControlArea::Max)
                .hover(move |s| s.bg(hover_bg).text_color(rgb(0xffffff)))
                .active(move |s| s.bg(active_bg))
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_click(|_, window: &mut Window, _| {
                    window.zoom_window();
                })
                .child(if is_maximized {
                    restore_icon(icon_color, bar_bg).into_any_element()
                } else {
                    maximize_icon(icon_color).into_any_element()
                }),
        )
        // Close button
        .child(
            div()
                .id("win-ctrl-close")
                .w(px(CONTROL_BUTTON_WIDTH))
                .h_full()
                .flex()
                .items_center()
                .justify_center()
                .cursor_pointer()
                .text_color(icon_color)
                .text_size(px(15.0))
                .window_control_area(WindowControlArea::Close)
                .hover(move |s| s.bg(close_hover_bg).text_color(rgb(0xffffff)))
                .active(move |s| s.bg(close_active_bg).text_color(rgb(0xffffff)))
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_click(|_, window: &mut Window, _| {
                    window.remove_window();
                })
                .child("×"),
        )
}

fn maximize_icon(color: gpui::Rgba) -> impl IntoElement {
    div().w(px(10.0)).h(px(10.0)).border_1().border_color(color)
}

fn restore_icon(color: gpui::Rgba, bg: gpui::Rgba) -> impl IntoElement {
    div()
        .relative()
        .w(px(10.0))
        .h(px(10.0))
        .child(
            div()
                .absolute()
                .top(px(0.0))
                .right(px(0.0))
                .w(px(8.0))
                .h(px(8.0))
                .border_1()
                .border_color(color),
        )
        .child(
            div()
                .absolute()
                .bottom(px(0.0))
                .left(px(0.0))
                .w(px(8.0))
                .h(px(8.0))
                .bg(bg)
                .border_1()
                .border_color(color),
        )
}
