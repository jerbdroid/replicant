//! Audio Mixer & Diagnostics GPUI panel (Phase 6).
//!
//! Displays live device info, physical/virtual voice counts, stream & underrun diagnostics,
//! per-bus volume/mute controls with live peak meters, a Play-In-Editor Gameplay Mute toggle,
//! and an isolated `EditorPreview` Stop control.

use std::cell::RefCell;
use std::rc::Rc;

use gpui::{
    Context, EventEmitter, InteractiveElement, IntoElement, ParentElement, Render,
    StatefulInteractiveElement, Styled, Window, div, px, rgb,
};

use crate::host::EngineHost;
use crate::ui::EditorChanged;

/// GPUI panel displaying live audio bus strips, peak meters, and RT diagnostics.
pub struct AudioMixerPanel {
    host: Rc<RefCell<EngineHost>>,
}

impl EventEmitter<EditorChanged> for AudioMixerPanel {}

impl AudioMixerPanel {
    pub fn new(host: Rc<RefCell<EngineHost>>, _cx: &mut Context<Self>) -> Self {
        Self { host }
    }
}

impl Render for AudioMixerPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let snap = self.host.borrow().audio_mixer_snapshot();
        let gameplay_muted = snap.gameplay_muted;

        let header = div()
            .w_full()
            .h(px(28.0))
            .px(px(10.0))
            .bg(rgb(0x1f232c))
            .border_b_1()
            .border_color(rgb(0x2e3340))
            .flex()
            .items_center()
            .justify_between()
            .text_xs()
            .text_color(rgb(0xc8cdd8))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(12.0))
                    .child(format!(
                        "Device: {} ({} Hz, {} ch)",
                        if snap.device_name.is_empty() {
                            "Unavailable"
                        } else {
                            &snap.device_name
                        },
                        snap.sample_rate,
                        snap.channels
                    ))
                    .child(format!(
                        "Voices: {} phys / {} virt",
                        snap.physical_voices, snap.virtual_voices
                    ))
                    .child(format!(
                        "Streams: {} (underruns: {})",
                        snap.open_streams, snap.stream_underruns
                    ))
                    .child(format!("Dropped: {}", snap.dropped_play_commands)),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .id("audio-mixer-gameplay-mute")
                            .px(px(8.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(if gameplay_muted {
                                rgb(0x8c2f39)
                            } else {
                                rgb(0x2b303c)
                            })
                            .text_color(rgb(0xebeff7))
                            .child(if gameplay_muted {
                                "Gameplay: Muted"
                            } else {
                                "Mute Gameplay"
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.host.borrow_mut().audio_toggle_gameplay_mute();
                                cx.emit(EditorChanged);
                                cx.notify();
                            })),
                    )
                    .child(
                        div()
                            .id("audio-mixer-stop-preview")
                            .px(px(8.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x2b303c))
                            .text_color(rgb(0xebeff7))
                            .child("Stop Preview")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.host.borrow_mut().audio_preview_stop();
                                cx.emit(EditorChanged);
                                cx.notify();
                            })),
                    ),
            );

        let mut strips = div()
            .flex_1()
            .w_full()
            .p(px(10.0))
            .flex()
            .flex_row()
            .gap(px(10.0))
            .overflow_hidden();

        for bus in snap.buses {
            let bus_id = bus.id;
            let cur_gain = bus.gain;
            let cur_muted = bus.muted;
            let peak_pct = (bus.peak.clamp(0.0, 1.0) * 100.0) as f32;
            let meter_color = if bus.peak > 0.9 {
                rgb(0xe05252)
            } else if bus.peak > 0.65 {
                rgb(0xe0a938)
            } else {
                rgb(0x4cb870)
            };

            let strip = div()
                .w(px(110.0))
                .h_full()
                .p(px(8.0))
                .rounded(px(4.0))
                .bg(rgb(0x20242e))
                .border_1()
                .border_color(rgb(0x2e3340))
                .flex()
                .flex_col()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0xe5e9f0))
                        .child(bus.label),
                )
                .child(
                    // Vertical peak meter bar
                    div()
                        .w(px(14.0))
                        .flex_1()
                        .my(px(6.0))
                        .rounded(px(2.0))
                        .bg(rgb(0x13161c))
                        .flex()
                        .flex_col()
                        .justify_end()
                        .overflow_hidden()
                        .child(
                            div()
                                .w_full()
                                .h(px((peak_pct * 0.8).max(2.0)))
                                .bg(meter_color),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .text_xs()
                        .child(
                            div()
                                .id(("audio-bus-dec", bus_id.0 as usize))
                                .px(px(5.0))
                                .rounded(px(2.0))
                                .cursor_pointer()
                                .bg(rgb(0x2c323f))
                                .text_color(rgb(0xe5e9f0))
                                .child("-")
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.host
                                        .borrow_mut()
                                        .audio_set_bus_volume(bus_id, (cur_gain - 0.1).max(0.0));
                                    cx.emit(EditorChanged);
                                    cx.notify();
                                })),
                        )
                        .child(
                            div()
                                .text_color(rgb(0xb8c0d0))
                                .child(format!("{:.0}%", cur_gain * 100.0)),
                        )
                        .child(
                            div()
                                .id(("audio-bus-inc", bus_id.0 as usize))
                                .px(px(5.0))
                                .rounded(px(2.0))
                                .cursor_pointer()
                                .bg(rgb(0x2c323f))
                                .text_color(rgb(0xe5e9f0))
                                .child("+")
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.host
                                        .borrow_mut()
                                        .audio_set_bus_volume(bus_id, (cur_gain + 0.1).min(2.0));
                                    cx.emit(EditorChanged);
                                    cx.notify();
                                })),
                        ),
                )
                .child(
                    div()
                        .id(("audio-bus-mute", bus_id.0 as usize))
                        .mt(px(4.0))
                        .w_full()
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .flex()
                        .justify_center()
                        .text_xs()
                        .bg(if cur_muted {
                            rgb(0x8c2f39)
                        } else {
                            rgb(0x2c323f)
                        })
                        .text_color(rgb(0xebeff7))
                        .child(if cur_muted { "Muted" } else { "Mute" })
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.host
                                .borrow_mut()
                                .audio_set_bus_muted(bus_id, !cur_muted);
                            cx.emit(EditorChanged);
                            cx.notify();
                        })),
                );

            strips = strips.child(strip);
        }

        div()
            .size_full()
            .bg(rgb(0x191c23))
            .flex()
            .flex_col()
            .overflow_hidden()
            .child(header)
            .child(strips)
    }
}
