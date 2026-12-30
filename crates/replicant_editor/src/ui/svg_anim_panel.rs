//! GPUI 2D SVG Animation Studio panel implementing Setup/Animate modes,
//! Component & Slot Outliner, Skin switcher, Binding Health + one-click rebind,
//! Dopesheet with visual slot variant bars, Auto-Key, and Curve Editor toggle.

use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use glam::{Affine2, Vec2};
use gpui::prelude::FluentBuilder;
use gpui::{
    Bounds, ClipboardItem, ClipboardKind, Context, FontWeight, Hsla, InteractiveElement,
    IntoElement, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement,
    PathBuilder, PathPromptOptions, Pixels, Render, Rgba, StatefulInteractiveElement, Styled,
    Window, canvas, div, point, px, rgb, svg,
};
use replicant_svg::{
    SvgContour, SvgDocument, SvgLoadLimits, SvgNodeKind, SvgPaintDef, SvgPaintOrder, SvgRect,
    SvgSegment, parse_svg,
};
use replicant_svg_anim::{
    ClipId, ComponentId, ResolvedNodeOutput, ResolvedRigCache, RigBindingDiagnostic, SvgAnimClip,
    SvgRigAsset, Transform2D, invert_affine2_checked,
};

use crate::svg_anim::{
    SvgAnimEditorMode, SvgAnimEditorSession, SvgAnimTool, TimelineViewMode,
    compute_component_gizmo_frame, drag_pivot_in_local_space, pick_svg_components_at_doc_point,
};
use crate::ui::assets::{
    ICON_EYE, ICON_EYE_OFF, ICON_LOCK, ICON_MOVE, ICON_PIVOT, ICON_ROTATE, ICON_SCALE, ICON_SELECT,
    ICON_SOLO, ICON_UNLOCK,
};

/// Cached screen-to-SVG mapping from the most recent canvas layout pass (for click-to-pick).
#[derive(Debug, Clone, Copy)]
struct CanvasViewportTransform {
    vb_min: Vec2,
    origin_px: Vec2,
    scale: f32,
}

impl CanvasViewportTransform {
    fn from_bounds(bounds: Bounds<Pixels>, doc: &SvgDocument) -> Self {
        let vb = if !doc.view_box.is_empty() {
            doc.view_box
        } else if !doc.content_bounds.is_empty() {
            doc.content_bounds
        } else {
            replicant_svg::SvgRect::from_xywh(0.0, 0.0, 100.0, 100.0)
        };
        let vb_size = vb.size().max(Vec2::splat(1e-3));
        let pad = 24.0f32;
        let avail_w = (f32::from(bounds.size.width) - pad * 2.0).max(16.0);
        let avail_h = (f32::from(bounds.size.height) - pad * 2.0).max(16.0);
        let scale = (avail_w / vb_size.x).min(avail_h / vb_size.y);
        let drawn = vb_size * scale;
        let ox = f32::from(bounds.origin.x) + (f32::from(bounds.size.width) - drawn.x) * 0.5;
        let oy = f32::from(bounds.origin.y) + (f32::from(bounds.size.height) - drawn.y) * 0.5;
        Self {
            vb_min: vb.min,
            origin_px: Vec2::new(ox, oy),
            scale,
        }
    }

    #[inline]
    fn doc_to_screen(&self, p: Vec2) -> gpui::Point<Pixels> {
        let s = self.origin_px + (p - self.vb_min) * self.scale;
        point(px(s.x), px(s.y))
    }

    #[inline]
    fn screen_to_doc(&self, p: gpui::Point<Pixels>) -> Vec2 {
        let sp = Vec2::new(f32::from(p.x), f32::from(p.y));
        self.vb_min + (sp - self.origin_px) / self.scale.max(1e-6)
    }
}

/// Axis lock for on-canvas Move / Scale gizmo drags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DragAxis {
    Free,
    X,
    Y,
}

/// Active interactive gizmo drag state on the SVG canvas.
#[derive(Debug, Clone, Copy)]
struct CanvasGizmoDrag {
    component_id: ComponentId,
    tool: SvgAnimTool,
    axis: DragAxis,
    start_doc_pt: Vec2,
    pivot_doc: Vec2,
    start_transform: Transform2D,
    start_pivot: Vec2,
    /// Inverse of the node's parent+rest transform (`(parent_eff_tf * rest_world)^-1`) for
    /// converting document-space drag deltas into node-local coordinates.
    doc_to_local: Option<Affine2>,
    rest_world_inv: Option<Affine2>,
    current_transform: Transform2D,
    current_pivot: Vec2,
}

/// GPUI panel hosting an interactive [`SvgAnimEditorSession`].
pub struct SvgAnimStudioPanel {
    pub session: SvgAnimEditorSession,
    svg_path: Option<PathBuf>,
    rig_path: Option<PathBuf>,
    status_message: Option<String>,
    last_canvas_tf: Rc<RefCell<Option<CanvasViewportTransform>>>,
    active_drag: Option<CanvasGizmoDrag>,
}

impl SvgAnimStudioPanel {
    #[must_use]
    pub fn new(session: SvgAnimEditorSession) -> Self {
        Self {
            session,
            svg_path: None,
            rig_path: None,
            status_message: None,
            last_canvas_tf: Rc::new(RefCell::new(None)),
            active_drag: None,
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

    /// Loads an `.svg` file (auto-discovering components/slots/pivots or loading a sibling
    /// `.svgrig.ron`) or directly loads a `.svgrig.ron` file.
    pub fn open_file(&mut self, path: &Path, cx: &mut Context<Self>) -> Result<(), String> {
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("asset");

        if file_name.ends_with(".svgrig.ron") {
            let text = fs::read_to_string(path)
                .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
            let rig = SvgRigAsset::from_ron_str(&text).map_err(|e| e.to_string())?;
            let svg_candidate = path
                .parent()
                .map(|dir| dir.join(&rig.primary_svg))
                .filter(|p| p.exists());
            let doc = if let Some(ref sp) = svg_candidate {
                let bytes = fs::read(sp)
                    .map_err(|e| format!("Failed to read {}: {e}", sp.display()))?;
                Some(parse_svg(&bytes, &SvgLoadLimits::default()).map_err(|e| e.to_string())?)
            } else {
                None
            };
            let mut session = SvgAnimEditorSession::new(rig, doc);
            if session.clips.is_empty() {
                session.add_clip(SvgAnimClip::new(ClipId::new(1), "Default", 1.0, 24));
            }
            self.session = session;
            self.rig_path = Some(path.to_path_buf());
            self.svg_path = svg_candidate;
            self.status_message = Some(format!(
                "Loaded rig '{}' ({} components, {} slots)",
                self.session.rig.name,
                self.session.rig.components.len(),
                self.session.rig.slots.len()
            ));
            cx.notify();
            return Ok(());
        }

        // Otherwise treat as `.svg` artwork.
        let bytes =
            fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        let doc = parse_svg(&bytes, &SvgLoadLimits::default()).map_err(|e| e.to_string())?;
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Character");
        let sibling_rig = path.with_file_name(format!("{stem}.svgrig.ron"));

        let mut session = if sibling_rig.exists()
            && let Ok(text) = fs::read_to_string(&sibling_rig)
            && let Ok(rig) = SvgRigAsset::from_ron_str(&text)
        {
            SvgAnimEditorSession::new(rig, Some(doc))
        } else {
            SvgAnimEditorSession::from_svg_document(stem, file_name, doc)
        };
        if session.clips.is_empty() {
            session.add_clip(SvgAnimClip::new(ClipId::new(1), "Default", 1.0, 24));
        }

        self.session = session;
        self.svg_path = Some(path.to_path_buf());
        self.rig_path = Some(sibling_rig);
        self.status_message = Some(format!(
            "Loaded '{}' ({} components, {} slots)",
            file_name,
            self.session.rig.components.len(),
            self.session.rig.slots.len()
        ));
        cx.notify();
        Ok(())
    }

    fn prompt_open_svg_dialog(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Select SVG or Rig File (.svg / .svgrig.ron)".into()),
        });
        cx.spawn(async move |weak, cx| {
            if let Ok(Ok(Some(paths))) = rx.await
                && let Some(path) = paths.into_iter().next()
            {
                let _ = weak.update(cx, |this, cx| {
                    if let Err(err) = this.open_file(&path, cx) {
                        this.status_message = Some(err);
                        cx.notify();
                    }
                });
            }
        })
        .detach();
    }

    fn reload_current_svg(&mut self, cx: &mut Context<Self>) {
        let Some(ref path) = self.svg_path else {
            self.status_message = Some("No SVG file loaded yet".into());
            cx.notify();
            return;
        };
        match fs::read(path)
            .map_err(|e| e.to_string())
            .and_then(|b| parse_svg(&b, &SvgLoadLimits::default()).map_err(|e| e.to_string()))
        {
            Ok(doc) => {
                let next_gen = self.session.svg_generation.saturating_add(1);
                self.session.hot_reload_document(doc, next_gen);
                let health = self.session.binding_health();
                self.status_message = Some(format!(
                    "Reloaded SVG (gen {next_gen}): {}/{} bound",
                    health.bound_components, health.total_components
                ));
            }
            Err(err) => {
                self.status_message = Some(format!("Reload failed: {err}"));
            }
        }
        cx.notify();
    }

    fn save_rig_and_clips(&mut self, cx: &mut Context<Self>) {
        let Some(ref rig_path) = self.rig_path else {
            self.status_message = Some("Open an SVG file first before saving".into());
            cx.notify();
            return;
        };
        match self.session.rig.to_ron_string() {
            Ok(ron_text) => {
                if let Err(err) = fs::write(rig_path, ron_text) {
                    self.status_message = Some(format!("Failed to save rig: {err}"));
                    cx.notify();
                    return;
                }
                let mut saved_clips = 0usize;
                if let Some(dir) = rig_path.parent() {
                    for clip in self.session.clips.values() {
                        if let Ok(clip_ron) = clip.to_ron_string() {
                            let clip_path = dir.join(format!("{}.svganim.ron", clip.name));
                            if fs::write(&clip_path, clip_ron).is_ok() {
                                saved_clips += 1;
                            }
                        }
                    }
                }
                self.status_message = Some(format!(
                    "Saved {} (+ {} clip(s))",
                    rig_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("rig"),
                    saved_clips
                ));
            }
            Err(err) => {
                self.status_message = Some(format!("Failed to serialize rig: {err}"));
            }
        }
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
                            .id("svg_open_file")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .bg(rgb(0x1d4ed8))
                            .font_weight(FontWeight::SEMIBOLD)
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.prompt_open_svg_dialog(cx);
                                }),
                            )
                            .child("Open SVG..."),
                    )
                    .child(
                        div()
                            .id("svg_reload_file")
                            .px(px(6.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .bg(rgb(0x2c2e36))
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.reload_current_svg(cx);
                                }),
                            )
                            .child("Reload"),
                    )
                    .child(
                        div()
                            .id("svg_save_rig")
                            .px(px(6.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .bg(rgb(0x2c2e36))
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.save_rig_and_clips(cx);
                                }),
                            )
                            .child("Save"),
                    )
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

        // Labeled SVG components with hierarchy indentation and Eye / Solo / Lock icons.
        for comp in &self.session.rig.components {
            if active_only && !comp.default_visible {
                continue;
            }
            let cid = comp.id;
            let is_selected = selected == Some(cid);
            let is_visible = comp.default_visible;
            let is_locked = self.session.locked_components.contains(&cid);
            let is_solo = self.session.solo_components.contains(&cid);
            let label = comp.label.clone();

            // Compute organizational nesting depth for clean indentation.
            let mut depth = 0u32;
            let mut cur_p = comp.parent;
            while let Some(p_id) = cur_p {
                depth += 1;
                if depth >= 8 {
                    break;
                }
                cur_p = self.session.rig.component(p_id).and_then(|c| c.parent);
            }
            let indent_px = 6.0 + (depth as f32) * 10.0;

            list = list.child(
                div()
                    .id(("svg_comp_row", cid.raw()))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(4.0))
                    .pl(px(indent_px))
                    .pr(px(4.0))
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
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .text_color(if is_visible {
                                rgb(0xe5e7eb)
                            } else {
                                rgb(0x6b7280)
                            })
                            .child(label),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(3.0))
                            .flex_shrink_0()
                            .child(
                                div()
                                    .id(("svg_comp_vis", cid.raw()))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .w(px(18.0))
                                    .h(px(18.0))
                                    .rounded(px(3.0))
                                    .bg(if is_visible {
                                        rgb(0x2c2e36)
                                    } else {
                                        rgb(0x1a1c22)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            cx.stop_propagation();
                                            this.session.toggle_component_visible(cid);
                                            cx.notify();
                                        }),
                                    )
                                    .child(
                                        svg()
                                            .path(if is_visible { ICON_EYE } else { ICON_EYE_OFF })
                                            .size(px(12.0))
                                            .text_color(if is_visible {
                                                rgb(0xd1d5db)
                                            } else {
                                                rgb(0x6b7280)
                                            }),
                                    ),
                            )
                            .child(
                                div()
                                    .id(("svg_comp_solo", cid.raw()))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .w(px(18.0))
                                    .h(px(18.0))
                                    .rounded(px(3.0))
                                    .bg(if is_solo {
                                        rgb(0xca8a04)
                                    } else {
                                        rgb(0x2c2e36)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            cx.stop_propagation();
                                            this.session.toggle_solo(cid);
                                            cx.notify();
                                        }),
                                    )
                                    .child(
                                        svg()
                                            .path(ICON_SOLO)
                                            .size(px(12.0))
                                            .text_color(if is_solo {
                                                rgb(0xffffff)
                                            } else {
                                                rgb(0x9ca3af)
                                            }),
                                    ),
                            )
                            .child(
                                div()
                                    .id(("svg_comp_lock", cid.raw()))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .w(px(18.0))
                                    .h(px(18.0))
                                    .rounded(px(3.0))
                                    .bg(if is_locked {
                                        rgb(0x991b1b)
                                    } else {
                                        rgb(0x2c2e36)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            cx.stop_propagation();
                                            this.session.toggle_lock(cid);
                                            cx.notify();
                                        }),
                                    )
                                    .child(
                                        svg()
                                            .path(if is_locked { ICON_LOCK } else { ICON_UNLOCK })
                                            .size(px(12.0))
                                            .text_color(if is_locked {
                                                rgb(0xffffff)
                                            } else {
                                                rgb(0x9ca3af)
                                            }),
                                    ),
                            ),
                    ),
            );
        }

        div()
            .flex()
            .flex_col()
            .w(px(250.0))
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
            .child(
                div()
                    .id("svg_outliner_scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .child(list),
            )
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

    fn handle_canvas_mouse_down(&mut self, event: &MouseDownEvent, cx: &mut Context<Self>) {
        let Some(tf) = *self.last_canvas_tf.borrow() else {
            return;
        };
        let Some(doc) = self.session.doc.clone() else {
            return;
        };
        let Some(preview) = self.session.evaluate_preview() else {
            return;
        };
        let mut cache = ResolvedRigCache::new();
        cache.rebuild(&self.session.rig, &doc, self.session.svg_generation);

        let doc_pt = tf.screen_to_doc(event.position);
        let screen_pt = Vec2::new(f32::from(event.position.x), f32::from(event.position.y));
        let tool = self.session.tool;

        // If a transform/pivot tool is active and a component is selected, check gizmo handles first.
        if tool != SvgAnimTool::Select
            && let Some(sel_cid) = self.session.selected_component
            && !self.session.locked_components.contains(&sel_cid)
            && let Some(gizmo) =
                compute_component_gizmo_frame(&self.session.rig, &doc, &cache, &preview.outputs, sel_cid)
        {
            let pivot_screen = {
                let p = tf.doc_to_screen(gizmo.pivot_doc);
                Vec2::new(f32::from(p.x), f32::from(p.y))
            };
            let hit_axis = hit_test_gizmo_handle(tool, pivot_screen, gizmo.axis_x, gizmo.axis_y, screen_pt);

            // Start drag if user clicked on a gizmo handle OR clicked inside the selected component.
            let locked: Vec<_> = self.session.locked_components.iter().copied().collect();
            let clicked_selected = pick_svg_components_at_doc_point(
                &self.session.rig,
                &doc,
                &cache,
                &preview.outputs,
                &locked,
                doc_pt,
            )
            .iter()
            .any(|h| h.component_id == sel_cid);

            if let Some(axis) = hit_axis.or_else(|| clicked_selected.then_some(DragAxis::Free)) {
                if tool == SvgAnimTool::Pivot {
                    self.session.set_mode(SvgAnimEditorMode::Setup);
                } else {
                    self.session.set_mode(SvgAnimEditorMode::Animate);
                }
                if let Some(c_idx) = self.session.rig.component_index(sel_cid)
                    && let Some(binding) = cache.bindings.get(c_idx)
                    && let Some(node_idx) = binding.node_index
                {
                    let start_tf = preview
                        .pose
                        .components
                        .get(c_idx)
                        .map_or(Transform2D::IDENTITY, |cp| cp.transform);
                    let start_pivot = self.session.rig.components[c_idx].pivot;
                    let parent_delta =
                        eval_parent_accumulated_delta(&doc, &preview.outputs, node_idx);
                    let doc_to_local = invert_affine2_checked(parent_delta * binding.rest_world);

                    self.active_drag = Some(CanvasGizmoDrag {
                        component_id: sel_cid,
                        tool,
                        axis,
                        start_doc_pt: doc_pt,
                        pivot_doc: gizmo.pivot_doc,
                        start_transform: start_tf,
                        start_pivot,
                        doc_to_local,
                        rest_world_inv: binding.rest_world_inv,
                        current_transform: start_tf,
                        current_pivot: start_pivot,
                    });
                    cx.notify();
                    return;
                }
            }
        }

        // Otherwise perform click-to-pick selection.
        let locked: Vec<_> = self.session.locked_components.iter().copied().collect();
        let hits = pick_svg_components_at_doc_point(
            &self.session.rig,
            &doc,
            &cache,
            &preview.outputs,
            &locked,
            doc_pt,
        );
        if let Some(top) = hits.first() {
            self.session.selected_component = Some(top.component_id);
            if let Some(comp) = self.session.rig.component(top.component_id) {
                self.status_message = Some(format!("Selected '{}'", comp.label));
            }
            cx.notify();
        }
    }

    fn handle_canvas_mouse_move(&mut self, event: &MouseMoveEvent, cx: &mut Context<Self>) {
        let Some(mut drag) = self.active_drag else {
            return;
        };
        let Some(tf) = *self.last_canvas_tf.borrow() else {
            return;
        };
        let cur_doc = tf.screen_to_doc(event.position);
        let doc_delta = cur_doc - drag.start_doc_pt;

        match drag.tool {
            SvgAnimTool::Pivot => {
                let new_pivot =
                    drag_pivot_in_local_space(drag.rest_world_inv, drag.start_pivot, doc_delta);
                drag.current_pivot = new_pivot;
                if let Some(c) = self
                    .session
                    .rig
                    .components
                    .iter_mut()
                    .find(|c| c.id == drag.component_id)
                {
                    c.pivot = new_pivot;
                }
                self.status_message =
                    Some(format!("Pivot: ({:.1}, {:.1})", new_pivot.x, new_pivot.y));
            }
            SvgAnimTool::Move => {
                let local_delta = drag
                    .doc_to_local
                    .map_or(doc_delta, |inv| inv.transform_vector2(doc_delta));
                let constrained = match drag.axis {
                    DragAxis::Free => local_delta,
                    DragAxis::X => Vec2::new(local_delta.x, 0.0),
                    DragAxis::Y => Vec2::new(0.0, local_delta.y),
                };
                let mut next = drag.start_transform;
                next.translation = drag.start_transform.translation + constrained;
                drag.current_transform = next;
                self.session
                    .unkeyed_transforms
                    .insert(drag.component_id, next);
                self.status_message = Some(format!(
                    "Move: ({:.1}, {:.1})",
                    next.translation.x, next.translation.y
                ));
            }
            SvgAnimTool::Rotate => {
                let a0 = drag.start_doc_pt - drag.pivot_doc;
                let a1 = cur_doc - drag.pivot_doc;
                let delta_angle = if a0.length_squared() > 1e-6 && a1.length_squared() > 1e-6 {
                    a1.y.atan2(a1.x) - a0.y.atan2(a0.x)
                } else {
                    0.0
                };
                let mut next = drag.start_transform;
                next.rotation = drag.start_transform.rotation + delta_angle;
                drag.current_transform = next;
                self.session
                    .unkeyed_transforms
                    .insert(drag.component_id, next);
                self.status_message =
                    Some(format!("Rotate: {:.1}°", next.rotation.to_degrees()));
            }
            SvgAnimTool::Scale => {
                let start_len = (drag.start_doc_pt - drag.pivot_doc).length().max(4.0);
                let cur_len = (cur_doc - drag.pivot_doc).length().max(0.2);
                let ratio = (cur_len / start_len).clamp(0.05, 10.0);
                let mut next = drag.start_transform;
                next.scale = match drag.axis {
                    DragAxis::Free => drag.start_transform.scale * ratio,
                    DragAxis::X => Vec2::new(
                        drag.start_transform.scale.x * ratio,
                        drag.start_transform.scale.y,
                    ),
                    DragAxis::Y => Vec2::new(
                        drag.start_transform.scale.x,
                        drag.start_transform.scale.y * ratio,
                    ),
                };
                drag.current_transform = next;
                self.session
                    .unkeyed_transforms
                    .insert(drag.component_id, next);
                self.status_message =
                    Some(format!("Scale: ({:.2}, {:.2})", next.scale.x, next.scale.y));
            }
            SvgAnimTool::Select => {}
        }

        self.active_drag = Some(drag);
        cx.notify();
    }

    fn handle_canvas_mouse_up(&mut self, _event: &MouseUpEvent, cx: &mut Context<Self>) {
        let Some(drag) = self.active_drag.take() else {
            return;
        };
        match drag.tool {
            SvgAnimTool::Pivot => {
                // Restore start_pivot briefly so `set_component_pivot` records the full undo delta.
                if let Some(c) = self
                    .session
                    .rig
                    .components
                    .iter_mut()
                    .find(|c| c.id == drag.component_id)
                {
                    c.pivot = drag.start_pivot;
                }
                self.session
                    .set_component_pivot(drag.component_id, drag.current_pivot);
            }
            SvgAnimTool::Move | SvgAnimTool::Rotate | SvgAnimTool::Scale => {
                if self.session.auto_key {
                    self.session.unkeyed_transforms.remove(&drag.component_id);
                    self.session
                        .edit_component_transform(drag.component_id, drag.current_transform);
                } else {
                    self.session
                        .unkeyed_transforms
                        .insert(drag.component_id, drag.current_transform);
                }
            }
            SvgAnimTool::Select => {}
        }
        cx.notify();
    }

    fn render_svg_canvas(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let doc = self.session.doc.clone();
        let doc_for_layout = doc.clone();
        let rig = self.session.rig.clone();
        let selected = self.session.selected_component;
        let active_tool = self.session.tool;
        let svg_gen = self.session.svg_generation;
        let preview = self.session.evaluate_preview();
        let tf_slot = Rc::clone(&self.last_canvas_tf);

        div()
            .id("svg_anim_canvas_container")
            .flex_1()
            .w_full()
            .min_h(px(120.0))
            .rounded(px(6.0))
            .bg(rgb(0x16181f))
            .border_1()
            .border_color(rgb(0x2a2d38))
            .overflow_hidden()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, ev, _, cx| {
                    this.handle_canvas_mouse_down(ev, cx);
                }),
            )
            .on_mouse_move(cx.listener(|this, ev, _, cx| {
                this.handle_canvas_mouse_move(ev, cx);
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, ev, _, cx| {
                    this.handle_canvas_mouse_up(ev, cx);
                }),
            )
            .child(
                canvas(
                    move |bounds, _window, _cx| {
                        let tf = doc_for_layout
                            .as_ref()
                            .map(|d| CanvasViewportTransform::from_bounds(bounds, d));
                        *tf_slot.borrow_mut() = tf;
                        tf
                    },
                    move |_bounds, tf_opt, window, _cx| {
                        let (Some(tf), Some(doc)) = (tf_opt, doc.as_ref()) else {
                            return;
                        };
                        let outputs = preview
                            .as_ref()
                            .map_or(&[][..], |p| p.outputs.as_slice());
                        paint_svg_document_preview(
                            window,
                            tf,
                            doc,
                            &rig,
                            svg_gen,
                            outputs,
                            selected,
                            active_tool,
                        );
                    },
                )
                .size_full(),
            )
    }
}

fn eval_parent_accumulated_delta(
    doc: &SvgDocument,
    outputs: &[ResolvedNodeOutput],
    node_idx: u32,
) -> Affine2 {
    let mut chain = Vec::with_capacity(8);
    let mut cur = doc.nodes.get(node_idx as usize).and_then(|n| n.parent);
    while let Some(idx) = cur {
        chain.push(idx);
        cur = doc.nodes.get(idx as usize).and_then(|n| n.parent);
    }
    chain.reverse();
    let mut acc = Affine2::IDENTITY;
    for idx in chain {
        if let Some(out) = outputs.iter().find(|o| o.node_index == idx) {
            acc *= out.transform;
        }
    }
    acc
}

fn hit_test_gizmo_handle(
    tool: SvgAnimTool,
    pivot_px: Vec2,
    axis_x: Vec2,
    axis_y: Vec2,
    cursor_px: Vec2,
) -> Option<DragAxis> {
    let rel = cursor_px - pivot_px;
    let dist = rel.length();
    match tool {
        SvgAnimTool::Move | SvgAnimTool::Scale => {
            if dist <= 12.0 {
                return Some(DragAxis::Free);
            }
            let stem_len = 48.0f32;
            let x_end = pivot_px + axis_x * stem_len;
            let y_end = pivot_px + axis_y * stem_len;
            if dist_point_to_segment(cursor_px, pivot_px, x_end) <= 9.0 {
                return Some(DragAxis::X);
            }
            if dist_point_to_segment(cursor_px, pivot_px, y_end) <= 9.0 {
                return Some(DragAxis::Y);
            }
            None
        }
        SvgAnimTool::Rotate => {
            if (dist - 40.0).abs() <= 14.0 || dist <= 48.0 {
                Some(DragAxis::Free)
            } else {
                None
            }
        }
        SvgAnimTool::Pivot => {
            if dist <= 22.0 {
                Some(DragAxis::Free)
            } else {
                None
            }
        }
        SvgAnimTool::Select => None,
    }
}

fn dist_point_to_segment(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-6 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

fn resolve_paint_rgba(doc: &SvgDocument, paint_index: u16, opacity: f32) -> Option<[f32; 4]> {
    let def = doc.paints.get(paint_index as usize)?;
    let rgba8 = match def {
        SvgPaintDef::Solid { rgba8 } => *rgba8,
        SvgPaintDef::LinearGradient { stops, .. } | SvgPaintDef::RadialGradient { stops, .. } => {
            stops.first().map_or([255, 255, 255, 255], |s| s.rgba8)
        }
    };
    Some([
        f32::from(rgba8[0]) / 255.0,
        f32::from(rgba8[1]) / 255.0,
        f32::from(rgba8[2]) / 255.0,
        (f32::from(rgba8[3]) / 255.0) * opacity.clamp(0.0, 1.0),
    ])
}

fn rgba_to_hsla(c: [f32; 4]) -> Hsla {
    Rgba {
        r: c[0].clamp(0.0, 1.0),
        g: c[1].clamp(0.0, 1.0),
        b: c[2].clamp(0.0, 1.0),
        a: c[3].clamp(0.0, 1.0),
    }
    .into()
}

fn build_gpui_path(
    contours: &[SvgContour],
    xform: Affine2,
    tf: CanvasViewportTransform,
    mut builder: PathBuilder,
    close_contours: bool,
) -> Option<gpui::Path> {
    let mut has_segments = false;
    for contour in contours {
        if contour.segments.is_empty() {
            continue;
        }
        has_segments = true;
        let start = tf.doc_to_screen(xform.transform_point2(contour.segments[0].start()));
        builder.move_to(start);
        for seg in &contour.segments {
            match *seg {
                SvgSegment::Line { p1, .. } => {
                    builder.line_to(tf.doc_to_screen(xform.transform_point2(p1)));
                }
                SvgSegment::Quadratic { p1, p2, .. } => {
                    builder.curve_to(
                        tf.doc_to_screen(xform.transform_point2(p2)),
                        tf.doc_to_screen(xform.transform_point2(p1)),
                    );
                }
                SvgSegment::Cubic { p1, p2, p3, .. } => {
                    builder.cubic_bezier_to(
                        tf.doc_to_screen(xform.transform_point2(p3)),
                        tf.doc_to_screen(xform.transform_point2(p1)),
                        tf.doc_to_screen(xform.transform_point2(p2)),
                    );
                }
            }
        }
        if close_contours || contour.closed {
            builder.close();
        }
    }
    if !has_segments {
        return None;
    }
    builder.build().ok()
}

fn paint_svg_document_preview(
    window: &mut Window,
    tf: CanvasViewportTransform,
    doc: &SvgDocument,
    rig: &SvgRigAsset,
    svg_gen: u64,
    outputs: &[ResolvedNodeOutput],
    selected: Option<replicant_svg_anim::ComponentId>,
    active_tool: SvgAnimTool,
) {
    // 1. Paint subtle viewBox artboard backdrop & border.
    let vb = if !doc.view_box.is_empty() {
        doc.view_box
    } else {
        doc.content_bounds
    };
    if !vb.is_empty() {
        let p0 = tf.doc_to_screen(vb.min);
        let p1 = tf.doc_to_screen(vb.max);
        let mut bg = PathBuilder::fill();
        bg.move_to(p0);
        bg.line_to(point(p1.x, p0.y));
        bg.line_to(p1);
        bg.line_to(point(p0.x, p1.y));
        bg.close();
        if let Ok(path) = bg.build() {
            window.paint_path(path, rgba_to_hsla([0.14, 0.15, 0.19, 1.0]));
        }
        let mut border = PathBuilder::stroke(px(1.0));
        border.move_to(p0);
        border.line_to(point(p1.x, p0.y));
        border.line_to(p1);
        border.line_to(point(p0.x, p1.y));
        border.close();
        if let Ok(path) = border.build() {
            window.paint_path(path, rgba_to_hsla([0.28, 0.32, 0.40, 1.0]));
        }
    }

    // 2. Pre-order evaluate hierarchical overrides matching `eval_node_hierarchy_and_bounds`.
    let nodes = &doc.nodes;
    let rest_world = doc.compute_rest_world_transforms();
    let mut ov_by_node: Vec<Option<&ResolvedNodeOutput>> = vec![None; nodes.len()];
    for out in outputs {
        if let Some(slot) = ov_by_node.get_mut(out.node_index as usize) {
            *slot = Some(out);
        }
    }

    let mut eff_tf: Vec<Affine2> = Vec::with_capacity(nodes.len());
    let mut eff_op: Vec<f32> = Vec::with_capacity(nodes.len());
    let mut eff_vis: Vec<bool> = Vec::with_capacity(nodes.len());

    for (i, node) in nodes.iter().enumerate() {
        let p_tf = node
            .parent
            .and_then(|p| eff_tf.get(p as usize).copied())
            .unwrap_or(Affine2::IDENTITY);
        let p_op = node
            .parent
            .and_then(|p| eff_op.get(p as usize).copied())
            .unwrap_or(1.0);
        let p_vis = node
            .parent
            .and_then(|p| eff_vis.get(p as usize).copied())
            .unwrap_or(true);
        let ov = ov_by_node[i];

        let cur_tf = p_tf * ov.map_or(Affine2::IDENTITY, |o| o.transform);
        let cur_op = (p_op * node.opacity * ov.map_or(1.0, |o| o.opacity)).clamp(0.0, 1.0);
        let cur_vis = p_vis && node.visible && ov.map_or(true, |o| o.visible);

        eff_tf.push(cur_tf);
        eff_op.push(cur_op);
        eff_vis.push(cur_vis);

        if !cur_vis || cur_op <= 1e-4 {
            continue;
        }
        let SvgNodeKind::Path(ref geom) = node.kind else {
            continue;
        };

        let tint = ov.map_or([1.0, 1.0, 1.0, 1.0], |o| o.tint.to_array());
        let node_to_doc = cur_tf * rest_world[i];

        let paint_fill = |window: &mut Window| {
            if let Some(ref fill) = geom.fill
                && let Some(mut c) = resolve_paint_rgba(doc, fill.paint_index, fill.opacity * cur_op)
            {
                c[0] *= tint[0];
                c[1] *= tint[1];
                c[2] *= tint[2];
                c[3] *= tint[3];
                if c[3] > 1e-4
                    && let Some(path) =
                        build_gpui_path(&geom.contours, node_to_doc, tf, PathBuilder::fill(), true)
                {
                    window.paint_path(path, rgba_to_hsla(c));
                }
            }
        };

        let paint_stroke = |window: &mut Window| {
            if let Some(ref stroke) = geom.stroke
                && let Some(mut c) =
                    resolve_paint_rgba(doc, stroke.paint.paint_index, stroke.paint.opacity * cur_op)
            {
                c[0] *= tint[0];
                c[1] *= tint[1];
                c[2] *= tint[2];
                c[3] *= tint[3];
                let width_px = (stroke.width * tf.scale).max(1.0);
                if c[3] > 1e-4
                    && let Some(path) = build_gpui_path(
                        &geom.contours,
                        node_to_doc,
                        tf,
                        PathBuilder::stroke(px(width_px)),
                        false,
                    )
                {
                    window.paint_path(path, rgba_to_hsla(c));
                }
            }
        };

        match geom.paint_order {
            SvgPaintOrder::FillAndStroke => {
                paint_fill(window);
                paint_stroke(window);
            }
            SvgPaintOrder::StrokeAndFill => {
                paint_stroke(window);
                paint_fill(window);
            }
        }
    }

    // 3. Draw selected component bounding box & interactive tool gizmo.
    if let Some(sel_cid) = selected {
        let mut cache = ResolvedRigCache::new();
        cache.rebuild(rig, doc, svg_gen);

        // Selection bounding box (including descendants if a `<g>` group is selected).
        if let Some(c_idx) = rig.component_index(sel_cid)
            && let Some(sel_node_idx) = cache.node_index(c_idx)
        {
            let mut sel_bounds = SvgRect::EMPTY;
            for (i, node) in nodes.iter().enumerate() {
                let mut cur = Some(i as u32);
                let mut in_subtree = false;
                while let Some(idx) = cur {
                    if idx == sel_node_idx {
                        in_subtree = true;
                        break;
                    }
                    cur = nodes.get(idx as usize).and_then(|n| n.parent);
                }
                if in_subtree && !node.local_bounds.is_empty() {
                    let b = node
                        .local_bounds
                        .transform_aabb(eff_tf[i] * rest_world[i]);
                    sel_bounds.include_rect(b);
                }
            }
            if !sel_bounds.is_empty() {
                let p0 = tf.doc_to_screen(sel_bounds.min);
                let p1 = tf.doc_to_screen(sel_bounds.max);
                let mut rect = PathBuilder::stroke(px(1.25));
                rect.move_to(p0);
                rect.line_to(point(p1.x, p0.y));
                rect.line_to(p1);
                rect.line_to(point(p0.x, p1.y));
                rect.close();
                if let Ok(path) = rect.build() {
                    window.paint_path(path, rgba_to_hsla([0.22, 0.74, 0.97, 0.85]));
                }
            }
        }

        if let Some(gizmo) = compute_component_gizmo_frame(rig, doc, &cache, outputs, sel_cid) {
            paint_active_tool_gizmo(window, tf, gizmo.pivot_doc, gizmo.axis_x, gizmo.axis_y, active_tool);
        }
    }
}

fn paint_active_tool_gizmo(
    window: &mut Window,
    tf: CanvasViewportTransform,
    pivot_doc: Vec2,
    axis_x: Vec2,
    axis_y: Vec2,
    tool: SvgAnimTool,
) {
    let p_pt = tf.doc_to_screen(pivot_doc);
    let p = Vec2::new(f32::from(p_pt.x), f32::from(p_pt.y));

    let paint_line = |window: &mut Window, a: Vec2, b: Vec2, width: f32, color: [f32; 4]| {
        let mut pb = PathBuilder::stroke(px(width));
        pb.move_to(point(px(a.x), px(a.y)));
        pb.line_to(point(px(b.x), px(b.y)));
        if let Ok(path) = pb.build() {
            window.paint_path(path, rgba_to_hsla(color));
        }
    };

    let paint_square = |window: &mut Window, center: Vec2, half: f32, color: [f32; 4]| {
        let mut pb = PathBuilder::fill();
        pb.move_to(point(px(center.x - half), px(center.y - half)));
        pb.line_to(point(px(center.x + half), px(center.y - half)));
        pb.line_to(point(px(center.x + half), px(center.y + half)));
        pb.line_to(point(px(center.x - half), px(center.y + half)));
        pb.close();
        if let Ok(path) = pb.build() {
            window.paint_path(path, rgba_to_hsla(color));
        }
    };

    let paint_circle = |window: &mut Window, center: Vec2, radius: f32, width: f32, color: [f32; 4]| {
        const SEGS: usize = 36;
        let mut pb = PathBuilder::stroke(px(width));
        for s in 0..=SEGS {
            let a = (s as f32 / SEGS as f32) * std::f32::consts::TAU;
            let pt = center + Vec2::new(a.cos(), a.sin()) * radius;
            if s == 0 {
                pb.move_to(point(px(pt.x), px(pt.y)));
            } else {
                pb.line_to(point(px(pt.x), px(pt.y)));
            }
        }
        pb.close();
        if let Ok(path) = pb.build() {
            window.paint_path(path, rgba_to_hsla(color));
        }
    };

    let red = [0.94, 0.27, 0.27, 1.0];
    let green = [0.20, 0.83, 0.45, 1.0];
    let yellow = [0.98, 0.78, 0.16, 1.0];
    let cyan = [0.22, 0.74, 0.97, 1.0];
    let magenta = [0.92, 0.35, 0.85, 1.0];

    match tool {
        SvgAnimTool::Move => {
            let len = 48.0;
            let x_end = p + axis_x * len;
            let y_end = p + axis_y * len;
            paint_line(window, p, x_end, 2.5, red);
            paint_line(window, p, y_end, 2.5, green);
            // Arrowheads.
            let x_perp = Vec2::new(-axis_x.y, axis_x.x);
            let y_perp = Vec2::new(-axis_y.y, axis_y.x);
            paint_line(window, x_end, x_end - axis_x * 9.0 + x_perp * 4.5, 2.0, red);
            paint_line(window, x_end, x_end - axis_x * 9.0 - x_perp * 4.5, 2.0, red);
            paint_line(window, y_end, y_end - axis_y * 9.0 + y_perp * 4.5, 2.0, green);
            paint_line(window, y_end, y_end - axis_y * 9.0 - y_perp * 4.5, 2.0, green);
            paint_square(window, p, 4.5, yellow);
        }
        SvgAnimTool::Rotate => {
            let radius = 40.0;
            paint_circle(window, p, radius, 2.2, cyan);
            paint_line(window, p, p + axis_x * radius, 2.0, yellow);
            paint_square(window, p + axis_x * radius, 3.5, yellow);
            paint_square(window, p, 3.0, cyan);
        }
        SvgAnimTool::Scale => {
            let len = 44.0;
            let x_end = p + axis_x * len;
            let y_end = p + axis_y * len;
            paint_line(window, p, x_end, 2.5, red);
            paint_line(window, p, y_end, 2.5, green);
            paint_square(window, x_end, 4.5, red);
            paint_square(window, y_end, 4.5, green);
            paint_square(window, p, 4.5, yellow);
        }
        SvgAnimTool::Pivot => {
            paint_circle(window, p, 10.0, 2.0, magenta);
            paint_circle(window, p, 4.0, 1.5, yellow);
            paint_line(window, p - Vec2::new(16.0, 0.0), p + Vec2::new(16.0, 0.0), 1.5, yellow);
            paint_line(window, p - Vec2::new(0.0, 16.0), p + Vec2::new(0.0, 16.0), 1.5, yellow);
        }
        SvgAnimTool::Select => {
            paint_circle(window, p, 4.5, 1.5, yellow);
            paint_line(window, p - Vec2::new(7.0, 0.0), p + Vec2::new(7.0, 0.0), 1.2, yellow);
            paint_line(window, p - Vec2::new(0.0, 7.0), p + Vec2::new(0.0, 7.0), 1.2, yellow);
        }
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
                                            ("Select", ICON_SELECT, SvgAnimTool::Select),
                                            ("Move", ICON_MOVE, SvgAnimTool::Move),
                                            ("Rotate", ICON_ROTATE, SvgAnimTool::Rotate),
                                            ("Scale", ICON_SCALE, SvgAnimTool::Scale),
                                            ("Pivot", ICON_PIVOT, SvgAnimTool::Pivot),
                                        ]
                                        .into_iter()
                                        .enumerate()
                                        .map(|(idx, (name, icon_path, t))| {
                                            div()
                                                .id(("svg_tool", idx))
                                                .flex()
                                                .items_center()
                                                .gap(px(4.0))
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
                                                        if t == SvgAnimTool::Pivot {
                                                            this.session
                                                                .set_mode(SvgAnimEditorMode::Setup);
                                                        }
                                                        cx.notify();
                                                    }),
                                                )
                                                .child(
                                                    svg()
                                                        .path(icon_path)
                                                        .size(px(12.0))
                                                        .text_color(rgb(0xe5e7eb)),
                                                )
                                                .child(name)
                                        }),
                                    ),
                            )
                            .when(self.session.doc.is_none(), |center| {
                                center.child(
                                    div()
                                        .flex()
                                        .flex_col()
                                        .items_center()
                                        .gap(px(8.0))
                                        .child(
                                            div()
                                                .text_sm()
                                                .text_color(rgb(0xd1d5db))
                                                .child("No SVG loaded"),
                                        )
                                        .child(
                                            div()
                                                .id("svg_empty_open_cta")
                                                .px(px(14.0))
                                                .py(px(6.0))
                                                .rounded(px(6.0))
                                                .bg(rgb(0x2563eb))
                                                .text_xs()
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(rgb(0xffffff))
                                                .cursor_pointer()
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(|this, _, _, cx| {
                                                        this.prompt_open_svg_dialog(cx);
                                                    }),
                                                )
                                                .child("Open SVG or .svgrig.ron..."),
                                        ),
                                )
                            })
                            .when_some(self.session.doc.as_ref(), |center, _doc| {
                                center.child(self.render_svg_canvas(cx))
                            })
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
