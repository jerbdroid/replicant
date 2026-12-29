//! GPUI 2D SVG Animation Studio panel implementing Setup/Animate modes,
//! Component & Slot Outliner, Skin switcher, Binding Health + one-click rebind,
//! Dopesheet with visual slot variant bars, Auto-Key, and Curve Editor toggle.

use gpui::prelude::FluentBuilder;
use gpui::{
    ClipboardItem, ClipboardKind, Context, FontWeight, InteractiveElement, IntoElement,
    MouseButton, ParentElement, Render, Styled, Window, div, px, rgb,
};
use replicant_svg_anim::{RigBindingDiagnostic, SvgRigAsset};

use crate::svg_anim::{
    SvgAnimEditorMode, SvgAnimEditorSession, SvgAnimTool, TimelineViewMode,
};

/// GPUI panel hosting an interactive [`SvgAnimEditorSession`].
pub struct SvgAnimStudioPanel {
    pub session: SvgAnimEditorSession,
    status_message: Option<String>,
}

impl SvgAnimStudioPanel {
    #[must_use]
    pub fn new(session: SvgAnimEditorSession) -> Self {
        Self {
            session,
            status_message: None,
        }
    }

    #[must_use]
    pub fn empty() -> Self {
        Self::new(SvgAnimEditorSession::new(
            SvgRigAsset::new("Untitled Rig", ""),
            None,
        ))
    }

    pub fn set_session(&mut self, session: SvgAnimEditorSession, cx: &mut Context<Self>) {
        self.session = session;
        self.status_message = None;
        cx.notify();
    }

    fn render_top_toolbar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let mode = self.session.mode;
        let mode_accent = match mode {
            SvgAnimEditorMode::Setup => rgb(0x2563eb),
            SvgAnimEditorMode::Animate => rgb(0xd97706),
        };
        let active_skin_name = self
            .session
            .active_skin
            .and_then(|sid| self.session.rig.skin(sid))
            .map_or("Default", |s| s.name.as_str())
            .to_string();
        let fps = self
            .session
            .active_clip
            .and_then(|cid| self.session.clips.get(&cid))
            .map_or(24, |c| c.sample_rate);
        let auto_key = self.session.auto_key;
        let playing = self.session.playing;
        let looping = self.session.looping;
        let can_undo = self.session.undo.can_undo();
        let can_redo = self.session.undo.can_redo();

        div()
            .flex()
            .items_center()
            .justify_between()
            .h(px(34.0))
            .px(px(10.0))
            .bg(rgb(0x1e1f24))
            .border_b_2()
            .border_color(mode_accent)
            .text_xs()
            .text_color(rgb(0xe5e7eb))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .id("svg_mode_setup")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .when(mode == SvgAnimEditorMode::Setup, |d| {
                                d.bg(rgb(0x2563eb)).font_weight(FontWeight::SEMIBOLD)
                            })
                            .when(mode != SvgAnimEditorMode::Setup, |d| d.bg(rgb(0x2c2e36)))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.session.set_mode(SvgAnimEditorMode::Setup);
                                    cx.notify();
                                }),
                            )
                            .child("Setup"),
                    )
                    .child(
                        div()
                            .id("svg_mode_animate")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .when(mode == SvgAnimEditorMode::Animate, |d| {
                                d.bg(rgb(0xd97706)).font_weight(FontWeight::SEMIBOLD)
                            })
                            .when(mode != SvgAnimEditorMode::Animate, |d| d.bg(rgb(0x2c2e36)))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.session.set_mode(SvgAnimEditorMode::Animate);
                                    cx.notify();
                                }),
                            )
                            .child("Animate"),
                    )
                    .child(
                        div()
                            .id("svg_cycle_skin")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .bg(rgb(0x2c2e36))
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    let skins = &this.session.rig.skins;
                                    if skins.is_empty() {
                                        this.session.active_skin = None;
                                    } else {
                                        let next = match this.session.active_skin {
                                            None => Some(skins[0].id),
                                            Some(cur) => {
                                                let pos = skins.iter().position(|s| s.id == cur);
                                                match pos {
                                                    Some(i) if i + 1 < skins.len() => {
                                                        Some(skins[i + 1].id)
                                                    }
                                                    _ => None,
                                                }
                                            }
                                        };
                                        this.session.active_skin = next;
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(format!("Skin: {active_skin_name}")),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .id("svg_play_toggle")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .bg(rgb(0x2c2e36))
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.session.playing = !this.session.playing;
                                    cx.notify();
                                }),
                            )
                            .child(if playing { "Pause" } else { "Play" }),
                    )
                    .child(
                        div()
                            .id("svg_loop_toggle")
                            .px(px(6.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .bg(if looping {
                                rgb(0x374151)
                            } else {
                                rgb(0x252730)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.session.looping = !this.session.looping;
                                    cx.notify();
                                }),
                            )
                            .child("Loop"),
                    )
                    .child(div().text_color(rgb(0x9ca3af)).child(format!("{fps}fps")))
                    .child(
                        div()
                            .id("svg_autokey_toggle")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .bg(if auto_key {
                                rgb(0x991b1b)
                            } else {
                                rgb(0x2c2e36)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.session.auto_key = !this.session.auto_key;
                                    cx.notify();
                                }),
                            )
                            .child(if auto_key { "Auto-Key ON" } else { "Auto-Key OFF" }),
                    )
                    .child(
                        div()
                            .id("svg_undo")
                            .px(px(6.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .bg(rgb(0x2c2e36))
                            .when(can_undo, |d| d.cursor_pointer())
                            .when(!can_undo, |d| d.text_color(rgb(0x6b7280)))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    if let Some(label) = this.session.undo() {
                                        this.status_message = Some(format!("Undid: {label}"));
                                        cx.notify();
                                    }
                                }),
                            )
                            .child("Undo"),
                    )
                    .child(
                        div()
                            .id("svg_redo")
                            .px(px(6.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .bg(rgb(0x2c2e36))
                            .when(can_redo, |d| d.cursor_pointer())
                            .when(!can_redo, |d| d.text_color(rgb(0x6b7280)))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    if let Some(label) = this.session.redo() {
                                        this.status_message = Some(format!("Redid: {label}"));
                                        cx.notify();
                                    }
                                }),
                            )
                            .child("Redo"),
                    )
                    .child(
                        div()
                            .id("svg_copy_ids")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .bg(rgb(0x374151))
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    let code = this.session.generate_script_constants_rust();
                                    cx.write_clipboard(
                                        ClipboardKind::Standard,
                                        ClipboardItem::new_string(code),
                                    );
                                    this.status_message =
                                        Some("Copied Rust/Wasm script IDs to clipboard".into());
                                    cx.notify();
                                }),
                            )
                            .child("Copy Script IDs"),
                    ),
            )
    }

    fn render_outliner(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let active_only = self.session.active_only_filter;
        let selected = self.session.selected_component;

        let mut list = div().flex().flex_col().gap(px(2.0)).p(px(6.0));

        // Slot rows first (collapsed inline dropdown cycling).
        for slot in &self.session.rig.slots {
            let slot_id = slot.id;
            let active_name = slot
                .default_variant
                .and_then(|vid| slot.variant(vid))
                .map_or("None", |v| v.name.as_str())
                .to_string();
            let slot_label = format!("[Slot] {}: {active_name}", slot.name);
            let variant_ids: Vec<Option<replicant_svg_anim::VariantId>> =
                std::iter::once(None)
                    .chain(slot.variants.iter().map(|v| Some(v.id)))
                    .collect();
            let cur_default = slot.default_variant;

            list = list.child(
                div()
                    .id(("svg_slot_row", slot_id.raw()))
                    .px(px(6.0))
                    .py(px(4.0))
                    .rounded(px(4.0))
                    .bg(rgb(0x282b36))
                    .text_xs()
                    .text_color(rgb(0x93c5fd))
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            let pos = variant_ids
                                .iter()
                                .position(|&v| v == cur_default)
                                .unwrap_or(0);
                            let next = variant_ids[(pos + 1) % variant_ids.len()];
                            this.session.set_slot_variant(slot_id, next);
                            cx.notify();
                        }),
                    )
                    .child(slot_label),
            );
        }

        // Labeled SVG components with Solo & Lock controls.
        for comp in &self.session.rig.components {
            if active_only && !comp.default_visible {
                continue;
            }
            let cid = comp.id;
            let is_selected = selected == Some(cid);
            let is_locked = self.session.locked_components.contains(&cid);
            let is_solo = self.session.solo_components.contains(&cid);
            let label = comp.label.clone();

            list = list.child(
                div()
                    .id(("svg_comp_row", cid.raw()))
                    .flex()
                    .items_center()
                    .justify_between()
                    .px(px(6.0))
                    .py(px(3.0))
                    .rounded(px(4.0))
                    .text_xs()
                    .cursor_pointer()
                    .bg(if is_selected {
                        rgb(0x3b4252)
                    } else {
                        rgb(0x1f2128)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.session.selected_component = Some(cid);
                            cx.notify();
                        }),
                    )
                    .child(div().text_color(rgb(0xe5e7eb)).child(label))
                    .child(
                        div()
                            .flex()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .id(("svg_comp_solo", cid.raw()))
                                    .px(px(4.0))
                                    .rounded(px(3.0))
                                    .bg(if is_solo {
                                        rgb(0xca8a04)
                                    } else {
                                        rgb(0x2c2e36)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            this.session.toggle_solo(cid);
                                            cx.notify();
                                        }),
                                    )
                                    .child("S"),
                            )
                            .child(
                                div()
                                    .id(("svg_comp_lock", cid.raw()))
                                    .px(px(4.0))
                                    .rounded(px(3.0))
                                    .bg(if is_locked {
                                        rgb(0x991b1b)
                                    } else {
                                        rgb(0x2c2e36)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            this.session.toggle_lock(cid);
                                            cx.notify();
                                        }),
                                    )
                                    .child(if is_locked { "L" } else { "U" }),
                            ),
                    ),
            );
        }

        div()
            .flex()
            .flex_col()
            .w(px(230.0))
            .h_full()
            .bg(rgb(0x18191e))
            .border_r_1()
            .border_color(rgb(0x2d3039))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .px(px(8.0))
                    .py(px(6.0))
                    .border_b_1()
                    .border_color(rgb(0x2d3039))
                    .text_xs()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("SVG Components & Slots")
                    .child(
                        div()
                            .id("svg_active_only_toggle")
                            .px(px(5.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(if active_only {
                                rgb(0x2563eb)
                            } else {
                                rgb(0x2c2e36)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.session.active_only_filter =
                                        !this.session.active_only_filter;
                                    cx.notify();
                                }),
                            )
                            .child("Active"),
                    ),
            )
            .child(list)
    }

    fn render_inspector(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let health = self.session.binding_health();
        let health_text = format!(
            "{}/{} IDs bound ({} diagnostics)",
            health.bound_components,
            health.total_components,
            health.diagnostics.len()
        );
        let available_ids = self.session.available_svg_ids();

        let mut diag_box = div().flex().flex_col().gap(px(4.0));
        for (idx, d) in health.diagnostics.iter().enumerate() {
            if let RigBindingDiagnostic::MissingSvgId { component, svg_id } = d {
                let comp_id = *component;
                let fallback_target = available_ids.first().cloned();
                diag_box = diag_box.child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .px(px(6.0))
                        .py(px(4.0))
                        .rounded(px(4.0))
                        .bg(rgb(0x3f1d1d))
                        .text_xs()
                        .child(format!("Missing: #{svg_id}"))
                        .when_some(fallback_target, |row, target_id| {
                            row.child(
                                div()
                                    .id(("svg_rebind_btn", idx))
                                    .px(px(6.0))
                                    .py(px(2.0))
                                    .rounded(px(3.0))
                                    .bg(rgb(0x2563eb))
                                    .cursor_pointer()
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            this.session.rebind_component(comp_id, target_id.clone());
                                            cx.notify();
                                        }),
                                    )
                                    .child("Rebind"),
                            )
                        }),
                );
            }
        }

        let selected_summary = self
            .session
            .selected_component
            .and_then(|cid| self.session.rig.component(cid))
            .map_or_else(
                || "No component selected".to_string(),
                |c| {
                    format!(
                        "{} (pivot: {:.1}, {:.1})",
                        c.label, c.pivot.x, c.pivot.y
                    )
                },
            );

        div()
            .flex()
            .flex_col()
            .w(px(250.0))
            .h_full()
            .p(px(8.0))
            .gap(px(8.0))
            .bg(rgb(0x18191e))
            .border_l_1()
            .border_color(rgb(0x2d3039))
            .text_xs()
            .text_color(rgb(0xe5e7eb))
            .child(
                div()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("Component Inspector"),
            )
            .child(div().text_color(rgb(0xd1d5db)).child(selected_summary))
            .child(
                div()
                    .pt(px(6.0))
                    .border_t_1()
                    .border_color(rgb(0x2d3039))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("Binding Health"),
            )
            .child(
                div()
                    .text_color(if health.is_healthy() {
                        rgb(0x4ade80)
                    } else {
                        rgb(0xf87171)
                    })
                    .child(health_text),
            )
            .child(diag_box)
    }

    fn render_timeline(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let t_mode = self.session.timeline_mode;
        let playhead = self.session.playhead;

        let mut slot_lanes = div().flex().flex_col().gap(px(4.0));
        for slot in &self.session.rig.slots {
            let spans = self.session.compute_slot_variant_bars(slot.id);
            let mut bar_row = div()
                .flex()
                .items_center()
                .gap(px(4.0))
                .child(div().w(px(90.0)).text_color(rgb(0x9ca3af)).child(slot.name.clone()));

            for span in spans {
                bar_row = bar_row.child(
                    div()
                        .px(px(8.0))
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .bg(if span.variant_id.is_some() {
                            rgb(0x1d4ed8)
                        } else {
                            rgb(0x374151)
                        })
                        .text_xs()
                        .child(format!(
                            "{} ({:.2}s-{:.2}s)",
                            span.label, span.start_time, span.end_time
                        )),
                );
            }
            slot_lanes = slot_lanes.child(bar_row);
        }

        div()
            .flex()
            .flex_col()
            .h(px(170.0))
            .w_full()
            .p(px(8.0))
            .gap(px(6.0))
            .bg(rgb(0x14151a))
            .border_t_1()
            .border_color(rgb(0x2d3039))
            .text_xs()
            .text_color(rgb(0xe5e7eb))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .id("svg_tl_dopesheet")
                                    .px(px(7.0))
                                    .py(px(2.0))
                                    .rounded(px(4.0))
                                    .cursor_pointer()
                                    .bg(if t_mode == TimelineViewMode::Dopesheet {
                                        rgb(0x2563eb)
                                    } else {
                                        rgb(0x2c2e36)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.session.timeline_mode =
                                                TimelineViewMode::Dopesheet;
                                            cx.notify();
                                        }),
                                    )
                                    .child("Dopesheet"),
                            )
                            .child(
                                div()
                                    .id("svg_tl_curves")
                                    .px(px(7.0))
                                    .py(px(2.0))
                                    .rounded(px(4.0))
                                    .cursor_pointer()
                                    .bg(if t_mode == TimelineViewMode::CurveEditor {
                                        rgb(0x2563eb)
                                    } else {
                                        rgb(0x2c2e36)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.session.timeline_mode =
                                                TimelineViewMode::CurveEditor;
                                            cx.notify();
                                        }),
                                    )
                                    .child("Curve Editor"),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(format!("Playhead: {playhead:.2}s"))
                            .child(
                                div()
                                    .id("svg_key_selected")
                                    .px(px(7.0))
                                    .py(px(2.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(0x374151))
                                    .cursor_pointer()
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.session.key_selected();
                                            cx.notify();
                                        }),
                                    )
                                    .child("+ Key (K)"),
                            ),
                    ),
            )
            .child(slot_lanes)
    }
}

impl Render for SvgAnimStudioPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let tool = self.session.tool;
        let status = self
            .status_message
            .clone()
            .unwrap_or_else(|| format!("Rig: {}", self.session.rig.name));

        div()
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(0x111217))
            .child(self.render_top_toolbar(cx))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h(px(120.0))
                    .child(self.render_outliner(cx))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .items_center()
                            .justify_between()
                            .p(px(10.0))
                            .child(
                                div()
                                    .flex()
                                    .gap(px(4.0))
                                    .text_xs()
                                    .text_color(rgb(0xe5e7eb))
                                    .children(
                                        [
                                            ("Select", SvgAnimTool::Select),
                                            ("Move", SvgAnimTool::Move),
                                            ("Rotate", SvgAnimTool::Rotate),
                                            ("Scale", SvgAnimTool::Scale),
                                            ("Pivot (P)", SvgAnimTool::Pivot),
                                        ]
                                        .into_iter()
                                        .enumerate()
                                        .map(|(idx, (name, t))| {
                                            div()
                                                .id(("svg_tool", idx))
                                                .px(px(7.0))
                                                .py(px(3.0))
                                                .rounded(px(4.0))
                                                .cursor_pointer()
                                                .bg(if tool == t {
                                                    rgb(0x2563eb)
                                                } else {
                                                    rgb(0x2c2e36)
                                                })
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(move |this, _, _, cx| {
                                                        this.session.tool = t;
                                                        cx.notify();
                                                    }),
                                                )
                                                .child(name)
                                        }),
                                    ),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x9ca3af))
                                    .child(status),
                            ),
                    )
                    .child(self.render_inspector(cx)),
            )
            .child(self.render_timeline(cx))
    }
}
