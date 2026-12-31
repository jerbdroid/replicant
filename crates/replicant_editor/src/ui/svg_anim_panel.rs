//! GPUI 2D SVG Animation Studio panel implementing Setup/Animate modes,
//! Component & Slot Outliner, Skin switcher, Binding Health + one-click rebind,
//! Dopesheet with visual slot variant bars, Auto-Key, and Curve Editor toggle.

use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant};

use glam::{Affine2, Vec2};
use gpui::prelude::FluentBuilder;
use gpui::{
    AppContext, Bounds, ClipboardItem, ClipboardKind, Context, Entity, EventEmitter, FocusHandle,
    FontWeight, Hsla,
    InteractiveElement, IntoElement, KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, ParentElement, PathBuilder, PathPromptOptions, Pixels, Render, Rgba,
    ScrollHandle, StatefulInteractiveElement, Styled, Task, Window, canvas, div, point, px, rgb,
    svg,
};
use replicant_svg::{
    SvgContour, SvgDocument, SvgLoadLimits, SvgNodeKind, SvgPaintDef, SvgPaintOrder, SvgRect,
    SvgSegment, parse_svg,
};
use replicant_svg_anim::{
    ClipId, ComponentId, EventKind, Interpolation, ResolvedNodeOutput, ResolvedRigCache,
    RigBindingDiagnostic, SocketId, SvgAnimClip, SvgAnimEvent, SvgNodeBinding, SvgRigAsset,
    SvgTrackData, SvgTrackTarget, Transform2D, compose_local_animation_transform,
    invert_affine2_checked, sample_rotation, sample_vec2,
};

use crate::svg_anim::{
    SvgAnimEditorMode, SvgAnimEditorSession, SvgAnimTool, TimelineViewMode,
    compute_component_gizmo_frame, drag_pivot_in_local_space, pick_svg_components_at_doc_point,
};
use crate::ui::SvgAnimAssetsSaved;
use crate::ui::assets::{
    ICON_EYE, ICON_EYE_OFF, ICON_LOCK, ICON_MOVE, ICON_PIVOT, ICON_ROTATE, ICON_SCALE, ICON_SELECT,
    ICON_SOLO, ICON_UNLOCK,
};
use crate::ui::inline_text_input::{InlineInputAction, InlineTextInput};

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

/// Active interactive drag state for repositioning a rig socket on the SVG canvas.
#[derive(Debug, Clone)]
struct SocketCanvasDrag {
    socket_id: SocketId,
    before_rig: SvgRigAsset,
    start_doc_pt: Vec2,
    start_offset: Transform2D,
    /// Inverse of the bound bone's animated document transform (`(eff_tf * rest_world)^-1`).
    bone_doc_to_local: Option<Affine2>,
}

/// Active inline rename target in [`SvgAnimStudioPanel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InlineRenameTarget {
    Event(usize),
    Component(ComponentId),
    Socket(SocketId),
    Clip(ClipId),
    ClipFrames(ClipId),
}

/// Currently selected keyframe or event diamond in the Dopesheet.
#[derive(Debug, Clone, Copy, PartialEq)]
enum SelectedTimelineMarker {
    Key { component_id: ComponentId, time: f32 },
    Event { index: usize },
}

/// Active drag state for sliding a selected keyframe or event diamond between frames.
#[derive(Debug, Clone)]
struct TimelineMarkerDrag {
    marker: SelectedTimelineMarker,
    start_time: f32,
    current_time: f32,
    clip_id: ClipId,
    before_clip: SvgAnimClip,
}

struct ActiveInlineRename {
    target: InlineRenameTarget,
    input: InlineTextInput,
}

/// Drag payload carried when reparenting a component in the SVG outliner (Setup Mode).
#[derive(Clone)]
struct DraggedSvgComponent {
    component_id: ComponentId,
    current_parent: Option<ComponentId>,
    label: String,
}

impl Render for DraggedSvgComponent {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .px(px(8.0))
            .py(px(4.0))
            .rounded(px(4.0))
            .bg(rgb(0x2d4a7c))
            .border_1()
            .border_color(rgb(0x60a5fa))
            .text_xs()
            .text_color(rgb(0xffffff))
            .child(self.label.clone())
    }
}

/// Whether SVG canvas picking/hovering selects enclosing groups or individual elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum SvgSelectMode {
    #[default]
    Group,
    Individual,
}

/// GPUI panel hosting an interactive [`SvgAnimEditorSession`].
pub struct SvgAnimStudioPanel {
    pub session: SvgAnimEditorSession,
    svg_path: Option<PathBuf>,
    rig_path: Option<PathBuf>,
    status_message: Option<String>,
    last_canvas_tf: Rc<RefCell<Option<CanvasViewportTransform>>>,
    active_drag: Option<CanvasGizmoDrag>,
    active_socket_drag: Option<SocketCanvasDrag>,
    last_timeline_bounds: Rc<RefCell<Option<Bounds<Pixels>>>>,
    last_timeline_body_bounds: Rc<RefCell<Option<Bounds<Pixels>>>>,
    last_dopesheet_row_ids: Rc<RefCell<Vec<ComponentId>>>,
    last_dopesheet_header_rows: Rc<RefCell<usize>>,
    scrubbing_timeline: bool,
    selected_marker: Option<SelectedTimelineMarker>,
    active_marker_drag: Option<TimelineMarkerDrag>,
    active_rename: Option<ActiveInlineRename>,
    rename_focus: Option<FocusHandle>,
    panel_focus: Option<FocusHandle>,
    parent_picker_open: bool,
    socket_bone_picker_open: bool,
    select_mode: SvgSelectMode,
    hovered_list_component: Option<ComponentId>,
    hovered_canvas_component: Option<ComponentId>,
    outliner_scroll: ScrollHandle,
    embedded_docks: bool,
    _playback_task: Option<Task<()>>,
}

impl EventEmitter<SvgAnimAssetsSaved> for SvgAnimStudioPanel {}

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
            active_socket_drag: None,
            last_timeline_bounds: Rc::new(RefCell::new(None)),
            last_timeline_body_bounds: Rc::new(RefCell::new(None)),
            last_dopesheet_row_ids: Rc::new(RefCell::new(Vec::new())),
            last_dopesheet_header_rows: Rc::new(RefCell::new(1)),
            scrubbing_timeline: false,
            selected_marker: None,
            active_marker_drag: None,
            active_rename: None,
            rename_focus: None,
            panel_focus: None,
            parent_picker_open: false,
            socket_bone_picker_open: false,
            select_mode: SvgSelectMode::Group,
            hovered_list_component: None,
            hovered_canvas_component: None,
            outliner_scroll: ScrollHandle::new(),
            embedded_docks: false,
            _playback_task: None,
        }
    }

    /// Configures whether the outliner, inspector, and dopesheet panels are hosted externally
    /// in the workspace dock slots (so the center view only renders the toolbar and SVG canvas).
    pub fn set_embedded_docks(&mut self, embedded: bool) {
        self.embedded_docks = embedded;
    }

    /// Selects a component from the dopesheet, syncing SVG preview and Components & Slots list.
    fn select_component_from_dopesheet(&mut self, comp_id: ComponentId, cx: &mut Context<Self>) {
        self.session.selected_component = Some(comp_id);
        self.parent_picker_open = false;
        self.expand_ancestors(comp_id);
        self.scroll_outliner_to_component(comp_id);
        if let Some(comp) = self.session.rig.component(comp_id) {
            self.status_message = Some(format!("Selected '{}'", comp.label));
        }
        cx.notify();
    }

    /// Removes the selected component's swimlane (all tracks in the active clip) without
    /// removing the component from the rig or SVG document.
    fn remove_component_swimlane(&mut self, comp_id: ComponentId, cx: &mut Context<Self>) {
        let label = self
            .session
            .rig
            .component(comp_id)
            .map(|c| c.label.clone())
            .unwrap_or_else(|| format!("Comp {}", comp_id.raw()));
        if self.session.remove_component_tracks(comp_id) {
            self.status_message = Some(format!("Removed swimlane for '{label}' (kept in SVG)"));
            cx.notify();
        }
    }

    fn effective_hovered_component(&self) -> Option<ComponentId> {
        self.hovered_canvas_component.or(self.hovered_list_component)
    }

    fn resolve_pick_component(
        &self,
        doc: &SvgDocument,
        hit: crate::svg_anim::PickCandidate,
    ) -> ComponentId {
        if self.select_mode == SvgSelectMode::Individual {
            return hit.component_id;
        }
        // Group mode: when the hit component is a Path (leaf), promote to its unlocked parent group.
        let is_path_node = doc
            .nodes
            .get(hit.node_index as usize)
            .is_some_and(|n| matches!(n.kind, SvgNodeKind::Path(_)));
        if is_path_node
            && let Some(parent_id) = self
                .session
                .rig
                .component(hit.component_id)
                .and_then(|c| c.parent)
            && !self.session.locked_components.contains(&parent_id)
        {
            return parent_id;
        }
        hit.component_id
    }

    fn expand_ancestors(&mut self, comp_id: ComponentId) {
        let mut cur = self.session.rig.component(comp_id).and_then(|c| c.parent);
        let mut guard = 0usize;
        while let Some(pid) = cur {
            self.session.collapsed_components.remove(&pid);
            guard += 1;
            if guard > 32 {
                break;
            }
            cur = self.session.rig.component(pid).and_then(|c| c.parent);
        }
    }

    fn scroll_outliner_to_component(&self, comp_id: ComponentId) {
        let active_only = self.session.active_only_filter;
        let mut idx = self.session.rig.slots.len();
        if !self.session.rig.components.is_empty() {
            idx += 1; // back cue
        }
        for comp in &self.session.rig.components {
            if active_only && !comp.default_visible {
                continue;
            }
            if self.session.is_hidden_by_collapsed_ancestor(comp.id) {
                continue;
            }
            if comp.id == comp_id {
                self.outliner_scroll.scroll_to_item(idx);
                return;
            }
            idx += 1;
        }
    }

    /// Returns `true` when an inline rename text input inside the SVG Animator has keyboard focus.
    #[must_use]
    pub fn is_text_input_focused(&self, window: &Window) -> bool {
        self.active_rename.is_some()
            && self
                .rename_focus
                .as_ref()
                .is_some_and(|fh| fh.is_focused(window))
    }

    fn ensure_rename_focus(&mut self, cx: &mut Context<Self>) -> FocusHandle {
        self.rename_focus
            .get_or_insert_with(|| cx.focus_handle())
            .clone()
    }

    fn start_component_rename(
        &mut self,
        comp_id: ComponentId,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(current_label) = self
            .session
            .rig
            .component(comp_id)
            .map(|c| c.label.clone())
        else {
            return;
        };
        let fh = self.ensure_rename_focus(cx);
        window.focus(&fh, cx);
        let mut input = InlineTextInput::new(current_label);
        input.select_all();
        self.active_rename = Some(ActiveInlineRename {
            target: InlineRenameTarget::Component(comp_id),
            input,
        });
        cx.notify();
    }

    fn start_event_rename(
        &mut self,
        event_index: usize,
        current_name: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let fh = self.ensure_rename_focus(cx);
        window.focus(&fh, cx);
        let mut input = InlineTextInput::new(current_name.to_string());
        input.select_all();
        self.active_rename = Some(ActiveInlineRename {
            target: InlineRenameTarget::Event(event_index),
            input,
        });
        cx.notify();
    }

    fn start_clip_rename(
        &mut self,
        clip_id: ClipId,
        current_name: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let fh = self.ensure_rename_focus(cx);
        window.focus(&fh, cx);
        let mut input = InlineTextInput::new(current_name.to_string());
        input.select_all();
        self.active_rename = Some(ActiveInlineRename {
            target: InlineRenameTarget::Clip(clip_id),
            input,
        });
        cx.notify();
    }

    fn start_socket_rename(
        &mut self,
        socket_id: SocketId,
        current_name: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let fh = self.ensure_rename_focus(cx);
        window.focus(&fh, cx);
        let mut input = InlineTextInput::new(current_name.to_string());
        input.select_all();
        self.active_rename = Some(ActiveInlineRename {
            target: InlineRenameTarget::Socket(socket_id),
            input,
        });
        cx.notify();
    }

    fn start_clip_frames_edit(
        &mut self,
        clip_id: ClipId,
        current_frames: u32,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let fh = self.ensure_rename_focus(cx);
        window.focus(&fh, cx);
        let mut input = InlineTextInput::new(current_frames.to_string());
        input.select_all();
        self.active_rename = Some(ActiveInlineRename {
            target: InlineRenameTarget::ClipFrames(clip_id),
            input,
        });
        cx.notify();
    }

    fn handle_inline_rename_key(&mut self, ev: &KeyDownEvent, cx: &mut Context<Self>) {
        let clipboard_read = cx
            .read_clipboard(ClipboardKind::Standard)
            .and_then(|item| item.text());
        let Some(ref mut ren) = self.active_rename else {
            return;
        };
        let (action, copied) = ren.input.handle_key_down(ev, clipboard_read);
        if let Some(txt) = copied {
            cx.write_clipboard(ClipboardKind::Standard, ClipboardItem::new_string(txt));
        }
        match action {
            InlineInputAction::Commit => {
                let target = ren.target;
                let text = ren.input.text().to_string();
                self.active_rename = None;
                match target {
                    InlineRenameTarget::Event(idx) => {
                        self.session.rename_event(idx, text);
                    }
                    InlineRenameTarget::Component(cid) => {
                        if self.session.rename_component_label(cid, text) {
                            let updated = self
                                .session
                                .rig
                                .component(cid)
                                .map(|c| c.label.clone())
                                .unwrap_or_default();
                            self.status_message = Some(format!("Renamed component to '{updated}'"));
                        }
                    }
                    InlineRenameTarget::Socket(sid) => {
                        if self.session.rename_socket(sid, text) {
                            let updated = self
                                .session
                                .rig
                                .socket(sid)
                                .map(|s| s.name.clone())
                                .unwrap_or_default();
                            self.status_message = Some(format!("Renamed socket to '{updated}'"));
                        }
                    }
                    InlineRenameTarget::Clip(clip_id) => {
                        if self.session.rename_clip(clip_id, text) {
                            let updated = self
                                .session
                                .clips
                                .get(&clip_id)
                                .map(|c| c.name.clone())
                                .unwrap_or_default();
                            self.status_message = Some(format!("Renamed clip to '{updated}'"));
                        }
                    }
                    InlineRenameTarget::ClipFrames(clip_id) => {
                        if let Ok(frames) = text.trim().parse::<u32>() {
                            let clamped = frames.max(1);
                            if self.session.set_clip_frame_count(clip_id, clamped) {
                                self.status_message =
                                    Some(format!("Set clip length to {clamped} frames"));
                            }
                        } else {
                            self.status_message = Some("Enter a valid positive frame count".into());
                        }
                    }
                }
                cx.notify();
            }
            InlineInputAction::Cancel => {
                self.active_rename = None;
                cx.notify();
            }
            InlineInputAction::Changed | InlineInputAction::None => {
                cx.notify();
            }
        }
    }

    fn toggle_playback(&mut self, cx: &mut Context<Self>) {
        if self.session.playing {
            self.stop_playback(cx);
            return;
        }
        let duration = self
            .session
            .active_clip
            .and_then(|id| self.session.clips.get(&id))
            .map_or(0.0, |c| c.duration);
        if duration <= 0.0 {
            self.status_message = Some("Active clip has zero duration".into());
            cx.notify();
            return;
        }
        self.session.set_mode(SvgAnimEditorMode::Animate);
        if !self.session.looping && self.session.playhead >= duration - 1e-4 {
            self.session.scrub(0.0);
        }
        self.session.playing = true;
        cx.notify();

        let task = cx.spawn(async move |weak, cx| {
            let mut last_tick = Instant::now();
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(16))
                    .await;
                let now = Instant::now();
                let dt = (now - last_tick).as_secs_f32().clamp(0.0, 0.1);
                last_tick = now;

                let keep_going = weak
                    .update(cx, |this, cx| {
                        if !this.session.playing {
                            return false;
                        }
                        let dur = this
                            .session
                            .active_clip
                            .and_then(|id| this.session.clips.get(&id))
                            .map_or(0.0, |c| c.duration);
                        if dur <= 0.0 {
                            this.session.playing = false;
                            cx.notify();
                            return false;
                        }
                        let next = this.session.playhead + dt;
                        if this.session.looping {
                            this.session.playhead = next.rem_euclid(dur);
                        } else if next >= dur {
                            this.session.playhead = dur;
                            this.session.playing = false;
                            cx.notify();
                            return false;
                        } else {
                            this.session.playhead = next;
                        }
                        this.session.unkeyed_transforms.clear();
                        cx.notify();
                        true
                    })
                    .unwrap_or(false);

                if !keep_going {
                    break;
                }
            }
        });
        self._playback_task = Some(task);
    }

    fn stop_playback(&mut self, cx: &mut Context<Self>) {
        self.session.playing = false;
        self._playback_task = None;
        cx.notify();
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
            let mut rig = SvgRigAsset::from_ron_str(&text).map_err(|e| e.to_string())?;
            let svg_candidate = path
                .parent()
                .map(|dir| dir.join(&rig.primary_svg))
                .filter(|p| p.exists());
            let doc = if let Some(ref sp) = svg_candidate {
                let bytes = fs::read(sp)
                    .map_err(|e| format!("Failed to read {}: {e}", sp.display()))?;
                let parsed =
                    parse_svg(&bytes, &SvgLoadLimits::default()).map_err(|e| e.to_string())?;
                rig.sync_from_svg_document(&parsed);
                Some(parsed)
            } else {
                None
            };
            let mut session = SvgAnimEditorSession::new(rig, doc);
            let rig_stem = file_name
                .strip_suffix(".svgrig.ron")
                .unwrap_or("rig");
            if let Some(dir) = path.parent() {
                load_sibling_clips(dir, rig_stem, true, &mut session);
            }
            if session.clips.is_empty() {
                session.add_clip(SvgAnimClip::new(ClipId::new(1), "Default", 1.0, 24));
            }
            self.session = session;
            self.rig_path = Some(path.to_path_buf());
            self.svg_path = svg_candidate;
            self.status_message = Some(format!(
                "Loaded rig '{}' ({} components, {} slots, {} clip(s))",
                self.session.rig.name,
                self.session.rig.components.len(),
                self.session.rig.slots.len(),
                self.session.clips.len()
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
        let has_sibling_rig = sibling_rig.exists();

        let mut session = if has_sibling_rig
            && let Ok(text) = fs::read_to_string(&sibling_rig)
            && let Ok(mut rig) = SvgRigAsset::from_ron_str(&text)
        {
            rig.sync_from_svg_document(&doc);
            SvgAnimEditorSession::new(rig, Some(doc))
        } else {
            SvgAnimEditorSession::from_svg_document(stem, file_name, doc)
        };
        if let Some(dir) = path.parent() {
            load_sibling_clips(dir, stem, has_sibling_rig, &mut session);
        }
        if session.clips.is_empty() {
            session.add_clip(SvgAnimClip::new(ClipId::new(1), "Default", 1.0, 24));
        }

        self.session = session;
        self.svg_path = Some(path.to_path_buf());
        self.rig_path = Some(sibling_rig);
        self.status_message = Some(format!(
            "Loaded '{}' ({} components, {} slots, {} clip(s))",
            file_name,
            self.session.rig.components.len(),
            self.session.rig.slots.len(),
            self.session.clips.len()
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
                let (updated_labels, added_components) =
                    self.session.hot_reload_document(doc, next_gen);
                let health = self.session.binding_health();
                self.status_message = Some(format!(
                    "Reloaded SVG (gen {next_gen}): {}/{} bound (+{added_components} new, {updated_labels} labels synced)",
                    health.bound_components, health.total_components
                ));
            }
            Err(err) => {
                self.status_message = Some(format!("Reload failed: {err}"));
            }
        }
        cx.notify();
    }

    pub fn save_rig_and_clips(&mut self, cx: &mut Context<Self>) {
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
                let mut saved_paths = vec![rig_path.clone()];
                let mut saved_clips = 0usize;
                if let Some(dir) = rig_path.parent() {
                    let rig_stem = rig_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .and_then(|n| n.strip_suffix(".svgrig.ron"))
                        .unwrap_or("rig");
                    for clip in self.session.clips.values() {
                        if let Ok(clip_ron) = clip.to_ron_string() {
                            let safe_clip = sanitize_clip_filename(&clip.name);
                            let clip_path =
                                dir.join(format!("{rig_stem}.{safe_clip}.svganim.ron"));
                            if fs::write(&clip_path, clip_ron).is_ok() {
                                saved_clips += 1;
                                saved_paths.push(clip_path);
                            }
                        }
                    }
                }
                cx.emit(SvgAnimAssetsSaved(saved_paths));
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
                    .when(
                        mode == SvgAnimEditorMode::Setup && self.session.doc.is_some(),
                        |bar| {
                            bar.child(
                                div()
                                    .id("svg_reimport_rig")
                                    .px(px(6.0))
                                    .py(px(3.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(0x2c2e36))
                                    .cursor_pointer()
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            if this.session.reimport_rig_from_svg() {
                                                this.active_rename = None;
                                                this.parent_picker_open = false;
                                                this.status_message = Some(format!(
                                                    "Reimported rig from SVG ({} components)",
                                                    this.session.rig.components.len()
                                                ));
                                                cx.notify();
                                            }
                                        }),
                                    )
                                    .child("Reimport Rig"),
                            )
                        },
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
                                    this.stop_playback(cx);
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
                    )
                    .child(
                        div()
                            .id("svg_new_skin")
                            .px(px(6.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .bg(rgb(0x374151))
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    let id = this.session.create_skin(None);
                                    let name = this
                                        .session
                                        .rig
                                        .skin(id)
                                        .map_or("Skin", |s| s.name.as_str())
                                        .to_string();
                                    this.status_message = Some(format!("Created skin '{name}'"));
                                    cx.notify();
                                }),
                            )
                            .child("+ Skin"),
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
                                    this.toggle_playback(cx);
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
        let hovered = self.effective_hovered_component();

        let mut list = div()
            .id("svg_outliner_scroll")
            .track_scroll(&self.outliner_scroll)
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px(2.0))
            .p(px(6.0));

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

        let is_setup_mode = self.session.mode == SvgAnimEditorMode::Setup;

        // Draw-order top cue (also acts as Root drop target in Setup Mode).
        if !self.session.rig.components.is_empty() {
            let mut back_cue = div()
                .id("svg_outliner_back_cue")
                .flex()
                .items_center()
                .justify_between()
                .px(px(6.0))
                .py(px(3.0))
                .rounded(px(3.0))
                .bg(rgb(0x14151a))
                .border_1()
                .border_color(rgb(0x23252e))
                .text_xs()
                .text_color(rgb(0x6b7280))
                .child("↑ Back · drawn first")
                .when(is_setup_mode, |d| {
                    d.child(div().text_color(rgb(0x4b5563)).child("Drop: Root"))
                });

            if is_setup_mode {
                back_cue = back_cue
                    .can_drop(|any, _, _| {
                        any.downcast_ref::<DraggedSvgComponent>()
                            .is_some_and(|p| p.current_parent.is_some())
                    })
                    .drag_over::<DraggedSvgComponent>(|style, payload, _, _| {
                        if payload.current_parent.is_some() {
                            style
                                .bg(rgb(0x1f355c))
                                .border_color(rgb(0x60a5fa))
                                .text_color(rgb(0xe0f2fe))
                        } else {
                            style
                        }
                    })
                    .on_drop(cx.listener(|this, payload: &DraggedSvgComponent, _, cx| {
                        if this.session.reparent_component(payload.component_id, None) {
                            this.status_message =
                                Some(format!("Unparented '{}' to Root", payload.label));
                            cx.notify();
                        }
                    }));
            }
            list = list.child(back_cue);
        }

        // Labeled SVG components in SVG painter's order with draw-order index, inline rename,
        // drag-to-reparent (Setup Mode), and Eye / Solo / Lock icons.
        let missing_ids = self.session.missing_component_ids();
        let mut prev_visible_cid: Option<ComponentId> = None;
        for (comp_idx, comp) in self.session.rig.components.iter().enumerate() {
            if active_only && !comp.default_visible {
                continue;
            }
            let cid = comp.id;
            if self.session.is_hidden_by_collapsed_ancestor(cid) {
                continue;
            }
            let is_selected = selected == Some(cid);
            let is_hovered = hovered == Some(cid);
            let is_visible = comp.default_visible;
            let is_locked = self.session.locked_components.contains(&cid);
            let is_solo = self.session.solo_components.contains(&cid);
            let is_missing = missing_ids.contains(&cid);
            let has_children = self.session.component_has_children(cid);
            let is_collapsed = self.session.collapsed_components.contains(&cid);
            let label = comp.label.clone();
            let draw_order_badge = format!("#{}", comp_idx + 1);
            let is_renaming = self
                .active_rename
                .as_ref()
                .is_some_and(|r| r.target == InlineRenameTarget::Component(cid));

            // Collect ancestors for indentation depth and cycle-free drag-over validation.
            let mut ancestors = Vec::new();
            let mut cur_p = comp.parent;
            while let Some(p_id) = cur_p {
                if ancestors.len() >= 16 || ancestors.contains(&p_id) {
                    break;
                }
                ancestors.push(p_id);
                cur_p = self.session.rig.component(p_id).and_then(|c| c.parent);
            }
            let depth = ancestors.len().min(8) as u32;
            let indent_px = 4.0 + (depth as f32) * 10.0;

            // Show subtle parent pill when reparented across draw order (i.e., parent is not
            // the immediately preceding visible row or one of its ancestors).
            let cross_layer_parent_label = comp.parent.and_then(|pid| {
                let follows_parent_visually = prev_visible_cid.is_some_and(|prev| {
                    if prev == pid {
                        return true;
                    }
                    let mut c = self.session.rig.component(prev).and_then(|x| x.parent);
                    let mut g = 0usize;
                    while let Some(a) = c {
                        if a == pid {
                            return true;
                        }
                        g += 1;
                        if g > 16 {
                            break;
                        }
                        c = self.session.rig.component(a).and_then(|x| x.parent);
                    }
                    false
                });
                if follows_parent_visually {
                    None
                } else {
                    self.session.rig.component(pid).map(|p| p.label.clone())
                }
            });
            prev_visible_cid = Some(cid);

            let label_el = if is_renaming {
                let fh = self
                    .rename_focus
                    .clone()
                    .unwrap_or_else(|| cx.focus_handle());
                let styled = self
                    .active_rename
                    .as_ref()
                    .map(|r| r.input.styled_text());
                div()
                    .id(("svg_comp_rename_input", cid.raw()))
                    .track_focus(&fh)
                    .flex_1()
                    .min_w_0()
                    .px(px(4.0))
                    .py(px(1.0))
                    .rounded(px(2.0))
                    .bg(rgb(0x0f172a))
                    .border_1()
                    .border_color(rgb(0x3b82f6))
                    .text_color(rgb(0xffffff))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, ev: &MouseDownEvent, window, cx| {
                            cx.stop_propagation();
                            let fh = this.ensure_rename_focus(cx);
                            window.focus(&fh, cx);
                            if let Some(ref mut ren) = this.active_rename {
                                ren.input.set_cursor_from_mouse(
                                    ev.position,
                                    ev.modifiers.shift,
                                );
                                cx.notify();
                            }
                        }),
                    )
                    .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                        this.active_rename = None;
                        cx.notify();
                    }))
                    .on_key_down(cx.listener(|this, ev: &KeyDownEvent, _, cx| {
                        cx.stop_propagation();
                        this.handle_inline_rename_key(ev, cx);
                    }))
                    .when_some(styled, |d, s| d.child(s))
            } else {
                div()
                    .id(("svg_comp_label", cid.raw()))
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .child(
                        div()
                            .overflow_hidden()
                            .text_color(if is_missing {
                                rgb(0xfca5a5)
                            } else if is_visible {
                                rgb(0xe5e7eb)
                            } else {
                                rgb(0x6b7280)
                            })
                            .child(label.clone()),
                    )
                    .when(is_missing, |row| {
                        row.child(
                            div()
                                .flex_shrink_0()
                                .px(px(3.0))
                                .rounded(px(2.0))
                                .bg(rgb(0x7f1d1d))
                                .text_color(rgb(0xfecaca))
                                .child("Missing"),
                        )
                    })
                    .when_some(cross_layer_parent_label, |row, p_name| {
                        row.child(
                            div()
                                .flex_shrink_0()
                                .px(px(3.0))
                                .rounded(px(2.0))
                                .bg(rgb(0x252834))
                                .text_color(rgb(0x93c5fd))
                                .child(format!("↳ {p_name}")),
                        )
                    })
            };

            let mut row = div()
                .id(("svg_comp_row", cid.raw()))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(4.0))
                .pl(px(indent_px))
                .pr(px(4.0))
                .py(px(3.0))
                .rounded(px(4.0))
                .border_1()
                .border_color(if is_selected {
                    rgb(0x60a5fa)
                } else if is_hovered {
                    rgb(0xf59e0b)
                } else {
                    rgb(0x1f2128)
                })
                .text_xs()
                .cursor_pointer()
                .bg(if is_selected {
                    rgb(0x3b4252)
                } else if is_hovered {
                    rgb(0x2a2620)
                } else {
                    rgb(0x1f2128)
                })
                .on_hover(cx.listener(move |this, hovered: &bool, _, cx| {
                    if *hovered {
                        if this.hovered_list_component != Some(cid) {
                            this.hovered_list_component = Some(cid);
                            cx.notify();
                        }
                    } else if this.hovered_list_component == Some(cid) {
                        this.hovered_list_component = None;
                        cx.notify();
                    }
                }))
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, ev: &MouseDownEvent, window, cx| {
                        this.session.selected_component = Some(cid);
                        this.parent_picker_open = false;
                        if ev.click_count == 2 {
                            cx.stop_propagation();
                            this.start_component_rename(cid, window, cx);
                        } else {
                            if this
                                .active_rename
                                .as_ref()
                                .is_some_and(|r| r.target != InlineRenameTarget::Component(cid))
                            {
                                this.active_rename = None;
                            }
                            if let Some(ref pf) = this.panel_focus {
                                cx.stop_propagation();
                                window.focus(pf, cx);
                            }
                            cx.notify();
                        }
                    }),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(3.0))
                        .flex_1()
                        .min_w_0()
                        .child(
                            div()
                                .flex_shrink_0()
                                .text_color(rgb(0x6b7280))
                                .child(draw_order_badge),
                        )
                        .child(if has_children {
                            div()
                                .id(("svg_comp_collapse", cid.raw()))
                                .flex()
                                .items_center()
                                .justify_center()
                                .w(px(14.0))
                                .h(px(14.0))
                                .rounded(px(2.0))
                                .text_color(rgb(0x9ca3af))
                                .cursor_pointer()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.session.toggle_collapsed(cid);
                                        cx.notify();
                                    }),
                                )
                                .child(if is_collapsed { "▸" } else { "▾" })
                        } else {
                            div().id(("svg_comp_leaf", cid.raw())).w(px(14.0))
                        })
                        .child(label_el),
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
                );

            if is_setup_mode && !is_renaming {
                let ancestors_can = ancestors.clone();
                let ancestors_over = ancestors;
                let drag_label = label.clone();
                let target_label = label;
                row = row
                    .on_drag(
                        DraggedSvgComponent {
                            component_id: cid,
                            current_parent: comp.parent,
                            label: drag_label,
                        },
                        |payload, _pos, _window, cx| cx.new(|_| payload.clone()),
                    )
                    .can_drop(move |any, _, _| {
                        any.downcast_ref::<DraggedSvgComponent>().is_some_and(|p| {
                            p.component_id != cid
                                && p.current_parent != Some(cid)
                                && !ancestors_can.contains(&p.component_id)
                        })
                    })
                    .drag_over::<DraggedSvgComponent>(move |style, p, _, _| {
                        if p.component_id != cid
                            && p.current_parent != Some(cid)
                            && !ancestors_over.contains(&p.component_id)
                        {
                            style.bg(rgb(0x1f355c)).border_color(rgb(0x60a5fa))
                        } else {
                            style
                        }
                    })
                    .on_drop(cx.listener(
                        move |this, payload: &DraggedSvgComponent, _, cx| {
                            if this
                                .session
                                .reparent_component(payload.component_id, Some(cid))
                            {
                                this.session.collapsed_components.remove(&cid);
                                this.status_message = Some(format!(
                                    "Parented '{}' under '{}'",
                                    payload.label, target_label
                                ));
                                cx.notify();
                            }
                        },
                    ));
            }

            list = list.child(row);
        }

        // Draw-order bottom cue (also acts as Root drop target in Setup Mode).
        if !self.session.rig.components.is_empty() {
            let mut front_cue = div()
                .id("svg_outliner_front_cue")
                .flex()
                .items_center()
                .justify_between()
                .px(px(6.0))
                .py(px(3.0))
                .rounded(px(3.0))
                .bg(rgb(0x14151a))
                .border_1()
                .border_color(rgb(0x23252e))
                .text_xs()
                .text_color(rgb(0x9ca3af))
                .child("↓ Front · drawn last (on top)")
                .when(is_setup_mode, |d| {
                    d.child(div().text_color(rgb(0x4b5563)).child("Drop: Root"))
                });

            if is_setup_mode {
                front_cue = front_cue
                    .can_drop(|any, _, _| {
                        any.downcast_ref::<DraggedSvgComponent>()
                            .is_some_and(|p| p.current_parent.is_some())
                    })
                    .drag_over::<DraggedSvgComponent>(|style, payload, _, _| {
                        if payload.current_parent.is_some() {
                            style
                                .bg(rgb(0x1f355c))
                                .border_color(rgb(0x60a5fa))
                                .text_color(rgb(0xe0f2fe))
                        } else {
                            style
                        }
                    })
                    .on_drop(cx.listener(|this, payload: &DraggedSvgComponent, _, cx| {
                        if this.session.reparent_component(payload.component_id, None) {
                            this.status_message =
                                Some(format!("Unparented '{}' to Root", payload.label));
                            cx.notify();
                        }
                    }));
            }
            list = list.child(front_cue);
        }

        div()
            .flex()
            .flex_col()
            .when(!self.embedded_docks, |d| d.w(px(250.0)).border_r_1())
            .when(self.embedded_docks, |d| d.w_full())
            .h_full()
            .bg(rgb(0x18191e))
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

        let mut missing_diag_count = 0usize;
        let mut diag_box = div().flex().flex_col().gap(px(4.0));
        for (idx, d) in health.diagnostics.iter().enumerate() {
            if let RigBindingDiagnostic::MissingSvgId { component, svg_id } = d {
                missing_diag_count += 1;
                let comp_id = *component;
                let svg_id_label = svg_id.clone();
                let fallback_target = available_ids.first().cloned();
                diag_box = diag_box.child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(4.0))
                        .px(px(6.0))
                        .py(px(4.0))
                        .rounded(px(4.0))
                        .bg(rgb(0x3f1d1d))
                        .text_xs()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .child(format!("Missing: #{svg_id}")),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(3.0))
                                .flex_shrink_0()
                                .when_some(fallback_target, |btns, target_id| {
                                    btns.child(
                                        div()
                                            .id(("svg_rebind_btn", idx))
                                            .px(px(5.0))
                                            .py(px(2.0))
                                            .rounded(px(3.0))
                                            .bg(rgb(0x2563eb))
                                            .cursor_pointer()
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(move |this, _, _, cx| {
                                                    this.session
                                                        .rebind_component(comp_id, target_id.clone());
                                                    cx.notify();
                                                }),
                                            )
                                            .child("Rebind"),
                                    )
                                })
                                .child(
                                    div()
                                        .id(("svg_remove_missing_btn", idx))
                                        .px(px(5.0))
                                        .py(px(2.0))
                                        .rounded(px(3.0))
                                        .bg(rgb(0x7f1d1d))
                                        .text_color(rgb(0xfecaca))
                                        .cursor_pointer()
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(move |this, _, _, cx| {
                                                if this.session.remove_component(comp_id) {
                                                    this.status_message = Some(format!(
                                                        "Removed missing component #{svg_id_label}"
                                                    ));
                                                    cx.notify();
                                                }
                                            }),
                                        )
                                        .child("Remove"),
                                ),
                        ),
                );
            }
        }

        let is_setup_mode = self.session.mode == SvgAnimEditorMode::Setup;
        let selected_comp_section = if let Some(sel_cid) = self.session.selected_component
            && let Some(comp) = self.session.rig.component(sel_cid)
        {
            let comp_label = comp.label.clone();
            let SvgNodeBinding::BySvgId(ref svg_id) = comp.binding;
            let svg_id_str = svg_id.clone();
            let pivot = comp.pivot;
            let cur_parent = comp.parent;
            let parent_name = cur_parent
                .and_then(|pid| self.session.rig.component(pid))
                .map_or_else(|| "None (Root)".to_string(), |p| p.label.clone());

            let mut parent_picker = div().flex().flex_col().gap(px(2.0)).pt(px(3.0));
            if self.parent_picker_open && is_setup_mode {
                if cur_parent.is_some() {
                    parent_picker = parent_picker.child(
                        div()
                            .id("svg_insp_parent_root")
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x23252e))
                            .text_color(rgb(0xd1d5db))
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    if this.session.reparent_component(sel_cid, None) {
                                        this.parent_picker_open = false;
                                        this.status_message = Some("Unparented to Root".into());
                                        cx.notify();
                                    }
                                }),
                            )
                            .child("None (Root)"),
                    );
                }
                for cand in &self.session.rig.components {
                    let cand_id = cand.id;
                    if !self.session.can_reparent_component(sel_cid, Some(cand_id)) {
                        continue;
                    }
                    let cand_label = cand.label.clone();
                    let cand_label_status = cand_label.clone();
                    parent_picker = parent_picker.child(
                        div()
                            .id(("svg_insp_parent_cand", cand_id.raw()))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x23252e))
                            .text_color(rgb(0xe5e7eb))
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    if this.session.reparent_component(sel_cid, Some(cand_id)) {
                                        this.session.collapsed_components.remove(&cand_id);
                                        this.parent_picker_open = false;
                                        this.status_message = Some(format!(
                                            "Parented under '{cand_label_status}'"
                                        ));
                                        cx.notify();
                                    }
                                }),
                            )
                            .child(cand_label),
                    );
                }
            }

            div()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(4.0))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .text_color(rgb(0xf3f4f6))
                                .font_weight(FontWeight::MEDIUM)
                                .child(comp_label),
                        )
                        .child(
                            div()
                                .id("svg_insp_rename_comp")
                                .px(px(5.0))
                                .py(px(1.0))
                                .rounded(px(3.0))
                                .bg(rgb(0x2c2e36))
                                .text_color(rgb(0xd1d5db))
                                .cursor_pointer()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, window, cx| {
                                        cx.stop_propagation();
                                        this.start_component_rename(sel_cid, window, cx);
                                    }),
                                )
                                .child("Rename"),
                        ),
                )
                .child(
                    div()
                        .text_color(rgb(0x9ca3af))
                        .child(format!("SVG ID: #{svg_id_str}")),
                )
                .child(
                    div()
                        .text_color(rgb(0x9ca3af))
                        .child(format!("Pivot: ({:.1}, {:.1})", pivot.x, pivot.y)),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(4.0))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .text_color(rgb(0xd1d5db))
                                .child(format!("Parent: {parent_name}")),
                        )
                        .when(is_setup_mode, |row| {
                            row.child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(3.0))
                                    .when(cur_parent.is_some(), |btns| {
                                        btns.child(
                                            div()
                                                .id("svg_insp_unparent")
                                                .px(px(5.0))
                                                .py(px(1.0))
                                                .rounded(px(3.0))
                                                .bg(rgb(0x374151))
                                                .text_color(rgb(0xe5e7eb))
                                                .cursor_pointer()
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(move |this, _, _, cx| {
                                                        if this
                                                            .session
                                                            .reparent_component(sel_cid, None)
                                                        {
                                                            this.parent_picker_open = false;
                                                            this.status_message = Some(
                                                                "Unparented to Root".into(),
                                                            );
                                                            cx.notify();
                                                        }
                                                    }),
                                                )
                                                .child("Unparent"),
                                        )
                                    })
                                    .child(
                                        div()
                                            .id("svg_insp_change_parent")
                                            .px(px(5.0))
                                            .py(px(1.0))
                                            .rounded(px(3.0))
                                            .bg(if self.parent_picker_open {
                                                rgb(0x2563eb)
                                            } else {
                                                rgb(0x2c2e36)
                                            })
                                            .text_color(rgb(0xe5e7eb))
                                            .cursor_pointer()
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(|this, _, _, cx| {
                                                    this.parent_picker_open =
                                                        !this.parent_picker_open;
                                                    cx.notify();
                                                }),
                                            )
                                            .child("Set"),
                                    ),
                            )
                        }),
                )
                .when(!is_setup_mode, |d| {
                    d.child(
                        div()
                            .text_color(rgb(0x6b7280))
                            .child("Switch to Setup Mode to reparent"),
                    )
                })
                .when(self.parent_picker_open && is_setup_mode, |d| {
                    d.child(parent_picker)
                })
        } else {
            div()
                .text_color(rgb(0x9ca3af))
                .child("No component selected")
        };

        let mut skins_box = div().flex().flex_col().gap(px(3.0));
        for skin in &self.session.rig.skins {
            let sid = skin.id;
            let is_active = self.session.active_skin == Some(sid);
            let s_name = skin.name.clone();
            skins_box = skins_box.child(
                div()
                    .id(("svg_insp_skin", sid.raw()))
                    .flex()
                    .items_center()
                    .justify_between()
                    .px(px(6.0))
                    .py(px(3.0))
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .bg(if is_active {
                        rgb(0x1d4ed8)
                    } else {
                        rgb(0x23252e)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.session.active_skin = Some(sid);
                            cx.notify();
                        }),
                    )
                    .child(div().text_color(rgb(0xe5e7eb)).child(s_name))
                    .child(
                        div()
                            .id(("svg_insp_skin_del", sid.raw()))
                            .px(px(4.0))
                            .rounded(px(2.0))
                            .bg(rgb(0x7f1d1d))
                            .text_color(rgb(0xfecaca))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.session.delete_skin(sid);
                                    cx.notify();
                                }),
                            )
                            .child("×"),
                    ),
            );
        }

        // Clip Events list: jump to time, toggle Gameplay/Marker kind, inline rename, delete.
        let mut events_box = div().flex().flex_col().gap(px(3.0));
        if let Some(clip) = self
            .session
            .active_clip
            .and_then(|id| self.session.clips.get(&id))
        {
            for (ev_idx, ev) in clip.events.iter().enumerate() {
                let ev_time = ev.time;
                let ev_name = ev.name.clone();
                let ev_kind = ev.kind;
                let is_renaming = self
                    .active_rename
                    .as_ref()
                    .is_some_and(|r| r.target == InlineRenameTarget::Event(ev_idx));

                let name_el = if is_renaming {
                    let fh = self
                        .rename_focus
                        .clone()
                        .unwrap_or_else(|| cx.focus_handle());
                    let styled = self
                        .active_rename
                        .as_ref()
                        .map(|r| r.input.styled_text());
                    div()
                        .id(("svg_ev_rename_input", ev_idx))
                        .track_focus(&fh)
                        .flex_1()
                        .min_w_0()
                        .px(px(4.0))
                        .py(px(1.0))
                        .rounded(px(2.0))
                        .bg(rgb(0x0f172a))
                        .border_1()
                        .border_color(rgb(0x3b82f6))
                        .text_color(rgb(0xffffff))
                        .on_key_down(cx.listener(|this, ev: &KeyDownEvent, _, cx| {
                            cx.stop_propagation();
                            this.handle_inline_rename_key(ev, cx);
                        }))
                        .when_some(styled, |d, s| d.child(s))
                } else {
                    let name_for_ren = ev_name.clone();
                    div()
                        .id(("svg_ev_name", ev_idx))
                        .flex_1()
                        .min_w_0()
                        .overflow_hidden()
                        .cursor_pointer()
                        .text_color(rgb(0xe5e7eb))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, window, cx| {
                                cx.stop_propagation();
                                this.start_event_rename(ev_idx, name_for_ren.clone(), window, cx);
                            }),
                        )
                        .child(ev_name)
                };

                events_box = events_box.child(
                    div()
                        .id(("svg_ev_row", ev_idx))
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .px(px(5.0))
                        .py(px(3.0))
                        .rounded(px(3.0))
                        .bg(rgb(0x23252e))
                        .child(
                            div()
                                .id(("svg_ev_time", ev_idx))
                                .text_color(rgb(0x9ca3af))
                                .cursor_pointer()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        this.session.set_mode(SvgAnimEditorMode::Animate);
                                        this.session.scrub(ev_time);
                                        cx.notify();
                                    }),
                                )
                                .child(format!("{ev_time:.2}s")),
                        )
                        .child(name_el)
                        .child(
                            div()
                                .id(("svg_ev_kind", ev_idx))
                                .px(px(4.0))
                                .py(px(1.0))
                                .rounded(px(2.0))
                                .cursor_pointer()
                                .bg(match ev_kind {
                                    EventKind::Gameplay => rgb(0x1d4ed8),
                                    EventKind::EditorMarker => rgb(0xb45309),
                                })
                                .text_color(rgb(0xffffff))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.session.toggle_event_kind(ev_idx);
                                        cx.notify();
                                    }),
                                )
                                .child(match ev_kind {
                                    EventKind::Gameplay => "Game",
                                    EventKind::EditorMarker => "Mark",
                                }),
                        )
                        .child(
                            div()
                                .id(("svg_ev_del", ev_idx))
                                .px(px(4.0))
                                .py(px(1.0))
                                .rounded(px(2.0))
                                .cursor_pointer()
                                .bg(rgb(0x7f1d1d))
                                .text_color(rgb(0xfecaca))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.active_rename = None;
                                        this.session.delete_event(ev_idx);
                                        cx.notify();
                                    }),
                                )
                                .child("×"),
                        ),
                );
            }
        }

        // Sockets section (rig attachment points for modular hitboxes, occluders, weapons, VFX).
        let mut sockets_box = div().flex().flex_col().gap(px(4.0));
        if self.session.rig.sockets.is_empty() {
            sockets_box = sockets_box.child(
                div()
                    .text_color(rgb(0x6b7280))
                    .child("No sockets. Click + New to bind a socket to the selected bone."),
            );
        } else {
            for sock in &self.session.rig.sockets {
                let sid = sock.id;
                let sname = sock.name.clone();
                let is_sel = self.session.selected_socket == Some(sid);
                let bone_label = self
                    .session
                    .rig
                    .component(sock.component)
                    .map(|c| c.label.clone())
                    .unwrap_or_else(|| format!("<missing #{}>", sock.component.raw()));
                let is_renaming = self
                    .active_rename
                    .as_ref()
                    .is_some_and(|r| r.target == InlineRenameTarget::Socket(sid));

                let name_el = if is_renaming {
                    let fh = self
                        .rename_focus
                        .clone()
                        .unwrap_or_else(|| cx.focus_handle());
                    let styled = self
                        .active_rename
                        .as_ref()
                        .map(|r| r.input.styled_text());
                    div()
                        .id(("svg_sock_rename_input", sid.raw() as usize))
                        .track_focus(&fh)
                        .flex_1()
                        .min_w_0()
                        .px(px(4.0))
                        .py(px(1.0))
                        .rounded(px(2.0))
                        .bg(rgb(0x111827))
                        .border_1()
                        .border_color(rgb(0x3b82f6))
                        .text_color(rgb(0xffffff))
                        .on_key_down(cx.listener(|this, ev, _, cx| {
                            cx.stop_propagation();
                            this.handle_inline_rename_key(ev, cx);
                        }))
                        .when_some(styled, |d, s| d.child(s))
                } else {
                    let sname_click = sname.clone();
                    div()
                        .id(("svg_sock_name", sid.raw() as usize))
                        .flex_1()
                        .min_w(px(0.0))
                        .overflow_hidden()
                        .cursor_pointer()
                        .text_color(if is_sel {
                            rgb(0xfef08a)
                        } else {
                            rgb(0xe5e7eb)
                        })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, ev: &MouseDownEvent, window, cx| {
                                cx.stop_propagation();
                                if ev.click_count >= 2 {
                                    this.start_socket_rename(sid, &sname_click, window, cx);
                                } else {
                                    this.session.selected_socket = Some(sid);
                                    this.socket_bone_picker_open = false;
                                    cx.notify();
                                }
                            }),
                        )
                        .child(format!("◆ {sname}"))
                };

                sockets_box = sockets_box.child(
                    div()
                        .id(("svg_sock_row", sid.raw() as usize))
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .px(px(5.0))
                        .py(px(3.0))
                        .rounded(px(3.0))
                        .bg(if is_sel {
                            rgb(0x2a3347)
                        } else {
                            rgb(0x23252e)
                        })
                        .border_1()
                        .border_color(if is_sel {
                            rgb(0xf59e0b)
                        } else {
                            rgb(0x2d3039)
                        })
                        .child(name_el)
                        .child(
                            div()
                                .text_color(rgb(0x9ca3af))
                                .child(format!("→ {bone_label}")),
                        )
                        .child(
                            div()
                                .id(("svg_sock_ren_btn", sid.raw() as usize))
                                .px(px(3.0))
                                .py(px(1.0))
                                .rounded(px(2.0))
                                .bg(rgb(0x374151))
                                .text_color(rgb(0xe5e7eb))
                                .cursor_pointer()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, window, cx| {
                                        cx.stop_propagation();
                                        this.start_socket_rename(sid, &sname, window, cx);
                                    }),
                                )
                                .child("Ren"),
                        )
                        .child(
                            div()
                                .id(("svg_sock_del", sid.raw() as usize))
                                .px(px(4.0))
                                .py(px(1.0))
                                .rounded(px(2.0))
                                .cursor_pointer()
                                .bg(rgb(0x7f1d1d))
                                .text_color(rgb(0xfecaca))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.active_rename = None;
                                        this.socket_bone_picker_open = false;
                                        if this.session.delete_socket(sid) {
                                            this.status_message = Some("Deleted socket".into());
                                            cx.notify();
                                        }
                                    }),
                                )
                                .child("×"),
                        ),
                );
            }
        }

        // Selected socket transform & bone binding sub-inspector.
        if let Some(sel_sid) = self.session.selected_socket
            && let Some(sock) = self.session.rig.socket(sel_sid).cloned()
        {
            let bone_label = self
                .session
                .rig
                .component(sock.component)
                .map(|c| c.label.clone())
                .unwrap_or_else(|| format!("<missing #{}>", sock.component.raw()));
            let offset = sock.local_offset;
            let deg = offset.rotation.to_degrees();

            let mut detail = div()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .p(px(6.0))
                .rounded(px(4.0))
                .bg(rgb(0x1f222c))
                .border_1()
                .border_color(rgb(0x374151))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_color(rgb(0xfef08a))
                                .font_weight(FontWeight::SEMIBOLD)
                                .child(format!("{} (id:{})", sock.name, sel_sid.raw())),
                        )
                        .child(
                            div()
                                .id("svg_sock_reset_tf")
                                .px(px(4.0))
                                .py(px(1.0))
                                .rounded(px(2.0))
                                .bg(rgb(0x374151))
                                .cursor_pointer()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        let pivot = this
                                            .session
                                            .rig
                                            .socket(sel_sid)
                                            .and_then(|s| this.session.rig.component(s.component))
                                            .map_or(Vec2::ZERO, |c| c.pivot);
                                        this.session.set_socket_local_offset(
                                            sel_sid,
                                            Transform2D::from_translation(pivot),
                                        );
                                        cx.notify();
                                    }),
                                )
                                .child("Reset"),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(4.0))
                        .child(div().text_color(rgb(0x9ca3af)).child("Bone"))
                        .child(
                            div()
                                .id("svg_sock_bone_toggle")
                                .flex_1()
                                .px(px(5.0))
                                .py(px(2.0))
                                .rounded(px(3.0))
                                .bg(if self.socket_bone_picker_open {
                                    rgb(0x1d4ed8)
                                } else {
                                    rgb(0x2d3140)
                                })
                                .cursor_pointer()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, _, _, cx| {
                                        this.socket_bone_picker_open =
                                            !this.socket_bone_picker_open;
                                        cx.notify();
                                    }),
                                )
                                .child(bone_label),
                        ),
                );

            if self.socket_bone_picker_open {
                let mut picker = div()
                    .id("svg_sock_bone_picker_scroll")
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .max_h(px(110.0))
                    .overflow_y_scroll()
                    .p(px(3.0))
                    .rounded(px(3.0))
                    .bg(rgb(0x11131a))
                    .border_1()
                    .border_color(rgb(0x3b82f6));
                for comp in &self.session.rig.components {
                    let cid = comp.id;
                    let is_cur = cid == sock.component;
                    picker = picker.child(
                        div()
                            .id(("svg_sock_bone_opt", cid.raw() as usize))
                            .px(px(4.0))
                            .py(px(2.0))
                            .rounded(px(2.0))
                            .bg(if is_cur {
                                rgb(0x1e3a8a)
                            } else {
                                rgb(0x18191e)
                            })
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.session.set_socket_component(sel_sid, cid);
                                    this.socket_bone_picker_open = false;
                                    cx.notify();
                                }),
                            )
                            .child(comp.label.clone()),
                    );
                }
                detail = detail.child(picker);
            }

            let step_chip = |id: (&'static str, usize),
                             label: &'static str,
                             delta_fn: Box<dyn Fn(Transform2D) -> Transform2D + 'static>,
                             cx: &mut Context<Self>| {
                div()
                    .id(id)
                    .px(px(4.0))
                    .py(px(1.0))
                    .rounded(px(2.0))
                    .bg(rgb(0x374151))
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            let next = delta_fn(offset);
                            this.session.set_socket_local_offset(sel_sid, next);
                            cx.notify();
                        }),
                    )
                    .child(label)
            };

            detail = detail
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_color(rgb(0x9ca3af))
                                .child(format!("X: {:.1}", offset.translation.x)),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(2.0))
                                .child(step_chip(
                                    ("svg_sock_x", 0),
                                    "-10",
                                    Box::new(|mut t| {
                                        t.translation.x -= 10.0;
                                        t
                                    }),
                                    cx,
                                ))
                                .child(step_chip(
                                    ("svg_sock_x", 1),
                                    "-1",
                                    Box::new(|mut t| {
                                        t.translation.x -= 1.0;
                                        t
                                    }),
                                    cx,
                                ))
                                .child(step_chip(
                                    ("svg_sock_x", 2),
                                    "+1",
                                    Box::new(|mut t| {
                                        t.translation.x += 1.0;
                                        t
                                    }),
                                    cx,
                                ))
                                .child(step_chip(
                                    ("svg_sock_x", 3),
                                    "+10",
                                    Box::new(|mut t| {
                                        t.translation.x += 10.0;
                                        t
                                    }),
                                    cx,
                                )),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_color(rgb(0x9ca3af))
                                .child(format!("Y: {:.1}", offset.translation.y)),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(2.0))
                                .child(step_chip(
                                    ("svg_sock_y", 0),
                                    "-10",
                                    Box::new(|mut t| {
                                        t.translation.y -= 10.0;
                                        t
                                    }),
                                    cx,
                                ))
                                .child(step_chip(
                                    ("svg_sock_y", 1),
                                    "-1",
                                    Box::new(|mut t| {
                                        t.translation.y -= 1.0;
                                        t
                                    }),
                                    cx,
                                ))
                                .child(step_chip(
                                    ("svg_sock_y", 2),
                                    "+1",
                                    Box::new(|mut t| {
                                        t.translation.y += 1.0;
                                        t
                                    }),
                                    cx,
                                ))
                                .child(step_chip(
                                    ("svg_sock_y", 3),
                                    "+10",
                                    Box::new(|mut t| {
                                        t.translation.y += 10.0;
                                        t
                                    }),
                                    cx,
                                )),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_color(rgb(0x9ca3af))
                                .child(format!("Rot: {deg:.1}°")),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(2.0))
                                .child(step_chip(
                                    ("svg_sock_r", 0),
                                    "-15°",
                                    Box::new(|mut t| {
                                        t.rotation -= 15.0f32.to_radians();
                                        t
                                    }),
                                    cx,
                                ))
                                .child(step_chip(
                                    ("svg_sock_r", 1),
                                    "-5°",
                                    Box::new(|mut t| {
                                        t.rotation -= 5.0f32.to_radians();
                                        t
                                    }),
                                    cx,
                                ))
                                .child(step_chip(
                                    ("svg_sock_r", 2),
                                    "+5°",
                                    Box::new(|mut t| {
                                        t.rotation += 5.0f32.to_radians();
                                        t
                                    }),
                                    cx,
                                ))
                                .child(step_chip(
                                    ("svg_sock_r", 3),
                                    "+15°",
                                    Box::new(|mut t| {
                                        t.rotation += 15.0f32.to_radians();
                                        t
                                    }),
                                    cx,
                                )),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_color(rgb(0x9ca3af))
                                .child(format!("Scale: ({:.2}, {:.2})", offset.scale.x, offset.scale.y)),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(2.0))
                                .child(step_chip(
                                    ("svg_sock_s", 0),
                                    "-0.1",
                                    Box::new(|mut t| {
                                        t.scale = (t.scale - Vec2::splat(0.1)).max(Vec2::splat(0.05));
                                        t
                                    }),
                                    cx,
                                ))
                                .child(step_chip(
                                    ("svg_sock_s", 1),
                                    "+0.1",
                                    Box::new(|mut t| {
                                        t.scale += Vec2::splat(0.1);
                                        t
                                    }),
                                    cx,
                                )),
                        ),
                );
            sockets_box = sockets_box.child(detail);
        }

        div()
            .id("svg_inspector_scroll")
            .flex()
            .flex_col()
            .when(!self.embedded_docks, |d| d.w(px(260.0)).border_l_1())
            .when(self.embedded_docks, |d| d.w_full())
            .h_full()
            .overflow_y_scroll()
            .p(px(8.0))
            .gap(px(8.0))
            .bg(rgb(0x18191e))
            .border_color(rgb(0x2d3039))
            .text_xs()
            .text_color(rgb(0xe5e7eb))
            .child(
                div()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("Component Inspector"),
            )
            .child(selected_comp_section)
            .child(
                div()
                    .pt(px(6.0))
                    .border_t_1()
                    .border_color(rgb(0x2d3039))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(format!("Sockets ({})", self.session.rig.sockets.len())),
                    )
                    .child(
                        div()
                            .id("svg_insp_new_socket")
                            .px(px(5.0))
                            .py(px(1.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x374151))
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    let target_comp = this
                                        .session
                                        .selected_component
                                        .or_else(|| this.session.rig.components.first().map(|c| c.id));
                                    if let Some(cid) = target_comp
                                        && let Some(sid) = this.session.add_socket(cid, None)
                                    {
                                        this.socket_bone_picker_open = false;
                                        this.status_message =
                                            Some(format!("Created socket #{}", sid.raw()));
                                        cx.notify();
                                    }
                                }),
                            )
                            .child("+ New"),
                    ),
            )
            .child(sockets_box)
            .child(
                div()
                    .pt(px(6.0))
                    .border_t_1()
                    .border_color(rgb(0x2d3039))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("Skins"))
                    .child(
                        div()
                            .id("svg_insp_new_skin")
                            .px(px(5.0))
                            .py(px(1.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x374151))
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.session.create_skin(None);
                                    cx.notify();
                                }),
                            )
                            .child("+ New"),
                    ),
            )
            .child(skins_box)
            .child(
                div()
                    .pt(px(6.0))
                    .border_t_1()
                    .border_color(rgb(0x2d3039))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("Clip Events (click name to rename)"),
            )
            .child(events_box)
            .child(
                div()
                    .pt(px(6.0))
                    .border_t_1()
                    .border_color(rgb(0x2d3039))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("Binding Health"))
                    .when(missing_diag_count > 0, |hdr| {
                        hdr.child(
                            div()
                                .id("svg_prune_missing_btn")
                                .px(px(5.0))
                                .py(px(1.0))
                                .rounded(px(3.0))
                                .bg(rgb(0x7f1d1d))
                                .text_color(rgb(0xfecaca))
                                .cursor_pointer()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, _, _, cx| {
                                        let pruned = this.session.prune_missing_components();
                                        if pruned > 0 {
                                            this.status_message = Some(format!(
                                                "Pruned {pruned} missing component(s)"
                                            ));
                                            cx.notify();
                                        }
                                    }),
                                )
                                .child("Prune Missing"),
                        )
                    }),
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

    fn scrub_from_timeline_x(&mut self, x_px: Pixels, cx: &mut Context<Self>) {
        let Some(bounds) = *self.last_timeline_bounds.borrow() else {
            return;
        };
        let (duration, fps) = self
            .session
            .active_clip
            .and_then(|id| self.session.clips.get(&id))
            .map_or((1.0, 24u32), |c| (c.duration.max(0.01), c.sample_rate.max(1)));
        let width = f32::from(bounds.size.width).max(1.0);
        let rel = ((f32::from(x_px) - f32::from(bounds.origin.x)) / width).clamp(0.0, 1.0);
        // Discrete frame snapping: snap strictly from frame to frame.
        let total_frames = (duration * fps as f32).round().max(1.0);
        let frame = (rel * total_frames).round().clamp(0.0, total_frames);
        let snapped_time = (frame / fps as f32).min(duration);
        self.session.set_mode(SvgAnimEditorMode::Animate);
        self.session.scrub(snapped_time);
        cx.notify();
    }

    fn snap_timeline_x_to_frame(&self, x_px: Pixels) -> Option<(u32, f32)> {
        let bounds = (*self.last_timeline_bounds.borrow())
            .or(*self.last_timeline_body_bounds.borrow())?;
        let (duration, fps) = self
            .session
            .active_clip
            .and_then(|id| self.session.clips.get(&id))
            .map_or((1.0, 24u32), |c| (c.duration.max(0.01), c.sample_rate.max(1)));
        let width = f32::from(bounds.size.width).max(1.0);
        let rel = ((f32::from(x_px) - f32::from(bounds.origin.x)) / width).clamp(0.0, 1.0);
        let total_frames = (duration * fps as f32).round().max(1.0);
        let frame = (rel * total_frames).round().clamp(0.0, total_frames);
        let snapped_time = (frame / fps as f32).min(duration);
        Some((frame as u32, snapped_time))
    }

    fn handle_timeline_body_mouse_down(&mut self, ev: &MouseDownEvent, cx: &mut Context<Self>) {
        let body_bounds_opt = *self.last_timeline_body_bounds.borrow();
        let header_rows = *self.last_dopesheet_header_rows.borrow();
        if self.session.timeline_mode == TimelineViewMode::Dopesheet
            && let Some(body_bounds) = body_bounds_opt
            && let Some(clip_id) = self.session.active_clip
            && let Some(clip) = self.session.clips.get(&clip_id).cloned()
        {
            let x0 = f32::from(body_bounds.origin.x);
            let w = f32::from(body_bounds.size.width).max(1.0);
            let click_x = f32::from(ev.position.x);
            let rel_y = f32::from(ev.position.y) - f32::from(body_bounds.origin.y);
            let dur = clip.duration.max(1e-4);
            let hit_tol_px = 9.0f32;

            if rel_y >= 0.0 {
                let row_idx = (rel_y / 20.0).floor() as usize;

                // Row 0: Events row — check if user clicked an event dot.
                if row_idx == 0 {
                    let mut best: Option<(usize, f32, f32)> = None;
                    for (idx, ev_item) in clip.events.iter().enumerate() {
                        let ex = x0 + (ev_item.time / dur).clamp(0.0, 1.0) * w;
                        let dist = (click_x - ex).abs();
                        if dist <= hit_tol_px && best.is_none_or(|(_, _, bd)| dist < bd) {
                            best = Some((idx, ev_item.time, dist));
                        }
                    }
                    if let Some((idx, ev_time, _)) = best {
                        let marker = SelectedTimelineMarker::Event { index: idx };
                        self.selected_marker = Some(marker);
                        self.active_marker_drag = Some(TimelineMarkerDrag {
                            marker,
                            start_time: ev_time,
                            current_time: ev_time,
                            clip_id,
                            before_clip: clip,
                        });
                        self.session.set_mode(SvgAnimEditorMode::Animate);
                        self.session.scrub(ev_time);
                        self.status_message = Some("Selected event — drag to move frame".into());
                        cx.notify();
                        return;
                    }
                }

                // Component swimlane rows — select component & check if user clicked a key dot.
                if row_idx >= header_rows {
                    let comp_row_idx = row_idx - header_rows;
                    let target_cid = self
                        .last_dopesheet_row_ids
                        .borrow()
                        .get(comp_row_idx)
                        .copied();
                    if let Some(cid) = target_cid {
                        self.select_component_from_dopesheet(cid, cx);

                        let mut best: Option<(f32, f32)> = None;
                        for track in &clip.tracks {
                            if track.target != SvgTrackTarget::Component(cid) {
                                continue;
                            }
                            let times: Vec<f32> = match &track.data {
                                SvgTrackData::Translation(k) | SvgTrackData::Scale(k) => {
                                    k.iter().map(|e| e.time).collect()
                                }
                                SvgTrackData::Rotation { keys, .. }
                                | SvgTrackData::Opacity(keys) => {
                                    keys.iter().map(|e| e.time).collect()
                                }
                                SvgTrackData::Tint(k) => k.iter().map(|e| e.time).collect(),
                                SvgTrackData::Visibility(k) => k.iter().map(|e| e.time).collect(),
                                SvgTrackData::SlotVariant(_) => Vec::new(),
                            };
                            for kt in times {
                                let kx = x0 + (kt / dur).clamp(0.0, 1.0) * w;
                                let dist = (click_x - kx).abs();
                                if dist <= hit_tol_px && best.is_none_or(|(_, bd)| dist < bd) {
                                    best = Some((kt, dist));
                                }
                            }
                        }

                        if let Some((key_time, _)) = best {
                            let marker = SelectedTimelineMarker::Key {
                                component_id: cid,
                                time: key_time,
                            };
                            self.selected_marker = Some(marker);
                            self.active_marker_drag = Some(TimelineMarkerDrag {
                                marker,
                                start_time: key_time,
                                current_time: key_time,
                                clip_id,
                                before_clip: clip,
                            });
                            self.session.set_mode(SvgAnimEditorMode::Animate);
                            self.session.scrub(key_time);
                            self.status_message = Some("Selected key — drag to move frame".into());
                            cx.notify();
                            return;
                        }
                    }
                }
            }
        }

        // Empty track area: clear marker selection and scrub playhead.
        self.selected_marker = None;
        self.scrubbing_timeline = true;
        self.scrub_from_timeline_x(ev.position.x, cx);
    }

    fn handle_timeline_body_mouse_move(&mut self, ev: &MouseMoveEvent, cx: &mut Context<Self>) {
        if let Some(mut drag) = self.active_marker_drag.take() {
            if let Some((frame, target_time)) = self.snap_timeline_x_to_frame(ev.position.x)
                && (target_time - drag.current_time).abs() > 1e-5
            {
                let mut updated = drag.before_clip.clone();
                match drag.marker {
                    SelectedTimelineMarker::Key { component_id, .. } => {
                        SvgAnimEditorSession::move_component_keyframes_in_clip(
                            &mut updated,
                            component_id,
                            drag.start_time,
                            target_time,
                        );
                        self.selected_marker = Some(SelectedTimelineMarker::Key {
                            component_id,
                            time: target_time,
                        });
                        self.status_message = Some(format!("Moved key to frame {frame}"));
                    }
                    SelectedTimelineMarker::Event { index } => {
                        if let Some(ev_item) = updated.events.get_mut(index) {
                            ev_item.time = target_time;
                        }
                        self.selected_marker = Some(SelectedTimelineMarker::Event { index });
                        self.status_message = Some(format!("Moved event to frame {frame}"));
                    }
                }
                self.session.clips.insert(drag.clip_id, updated);
                drag.current_time = target_time;
                self.session.scrub(target_time);
                cx.notify();
            }
            self.active_marker_drag = Some(drag);
            return;
        }
        if self.scrubbing_timeline {
            self.scrub_from_timeline_x(ev.position.x, cx);
        }
    }

    fn handle_timeline_body_mouse_up(&mut self, cx: &mut Context<Self>) {
        if let Some(drag) = self.active_marker_drag.take() {
            if (drag.current_time - drag.start_time).abs() > 1e-4 {
                let desc = match drag.marker {
                    SelectedTimelineMarker::Key { .. } => "Move Keyframe",
                    SelectedTimelineMarker::Event { index } => {
                        // Track moved event across sort_all() so highlight stays on it.
                        if let Some(clip) = self.session.clips.get_mut(&drag.clip_id) {
                            let target_name = clip.events.get(index).map(|e| e.name.clone());
                            let target_time = drag.current_time;
                            clip.sort_all();
                            if let Some(name) = target_name
                                && let Some(new_idx) = clip.events.iter().position(|e| {
                                    e.name == name && (e.time - target_time).abs() <= 1e-4
                                })
                            {
                                self.selected_marker =
                                    Some(SelectedTimelineMarker::Event { index: new_idx });
                            }
                        }
                        "Move Event"
                    }
                };
                if matches!(drag.marker, SelectedTimelineMarker::Key { .. })
                    && let Some(clip) = self.session.clips.get_mut(&drag.clip_id)
                {
                    clip.sort_all();
                }
                self.session
                    .commit_clip_snapshot(drag.clip_id, desc, drag.before_clip);
            }
            cx.notify();
        }
        self.scrubbing_timeline = false;
    }

    fn render_timeline(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let t_mode = self.session.timeline_mode;
        let playhead = self.session.playhead;
        let active_clip = self
            .session
            .active_clip
            .and_then(|id| self.session.clips.get(&id))
            .cloned();
        let duration = active_clip.as_ref().map_or(1.0, |c| c.duration.max(0.01));
        let fps = active_clip.as_ref().map_or(24, |c| c.sample_rate.max(1));
        let cur_frame = (playhead * fps as f32).round() as u32;
        let total_frames = (duration * fps as f32).round() as u32;

        // Collect Dopesheet rows strictly for components that have tracks in the active clip.
        // Removing a component's swimlane removes its tracks without removing it from the SVG.
        let mut dopesheet_rows: Vec<(ComponentId, String, Vec<f32>, bool)> = Vec::new();
        if let Some(ref clip) = active_clip {
            let mut comp_keys: Vec<(ComponentId, Vec<f32>)> = Vec::new();
            for track in &clip.tracks {
                if let SvgTrackTarget::Component(cid) = track.target {
                    let times: Vec<f32> = match &track.data {
                        SvgTrackData::Translation(k) | SvgTrackData::Scale(k) => {
                            k.iter().map(|e| e.time).collect()
                        }
                        SvgTrackData::Rotation { keys, .. } | SvgTrackData::Opacity(keys) => {
                            keys.iter().map(|e| e.time).collect()
                        }
                        SvgTrackData::Tint(k) => k.iter().map(|e| e.time).collect(),
                        SvgTrackData::Visibility(k) => k.iter().map(|e| e.time).collect(),
                        SvgTrackData::SlotVariant(_) => Vec::new(),
                    };
                    if let Some((_, existing)) = comp_keys.iter_mut().find(|(id, _)| *id == cid) {
                        existing.extend(times);
                    } else {
                        comp_keys.push((cid, times));
                    }
                }
            }
            for (cid, mut times) in comp_keys {
                times.sort_by(f32::total_cmp);
                times.dedup_by(|a, b| (*a - *b).abs() <= 1e-4);
                let label = self
                    .session
                    .rig
                    .component(cid)
                    .map_or_else(|| format!("Comp {}", cid.raw()), |c| c.label.clone());
                let is_sel = self.session.selected_component == Some(cid);
                dopesheet_rows.push((cid, label, times, is_sel));
            }
        }

        let selected_has_lane = self
            .session
            .selected_component
            .is_some_and(|sel| dopesheet_rows.iter().any(|(cid, _, _, _)| *cid == sel));

        let event_times: Vec<f32> = active_clip
            .as_ref()
            .map(|c| c.events.iter().map(|e| e.time).collect())
            .unwrap_or_default();

        let slot_bars: Vec<(String, Vec<crate::svg_anim::VariantBarSpan>)> = self
            .session
            .rig
            .slots
            .iter()
            .map(|s| (s.name.clone(), self.session.compute_slot_variant_bars(s.id)))
            .collect();

        let header_rows = 1 + slot_bars.len();
        *self.last_dopesheet_header_rows.borrow_mut() = header_rows;
        *self.last_dopesheet_row_ids.borrow_mut() =
            dopesheet_rows.iter().map(|(cid, _, _, _)| *cid).collect();

        let dopesheet_body_rows = header_rows + dopesheet_rows.len();
        let dopesheet_body_h = (dopesheet_body_rows.max(1) as f32) * 20.0;

        // Sticky top ruler row (stays visible while dopesheet body scrolls vertically).
        let ruler_bounds_slot = Rc::clone(&self.last_timeline_bounds);
        let ruler_row = div()
            .flex()
            .w_full()
            .h(px(20.0))
            .flex_shrink_0()
            .border_b_1()
            .border_color(rgb(0x262932))
            .child(
                div()
                    .w(px(150.0))
                    .h_full()
                    .flex_shrink_0()
                    .px(px(6.0))
                    .flex()
                    .items_center()
                    .bg(rgb(0x181920))
                    .border_r_1()
                    .border_color(rgb(0x2d3039))
                    .text_color(rgb(0x9ca3af))
                    .child(format!("Frame {cur_frame}/{total_frames}")),
            )
            .child(
                div()
                    .id("svg_timeline_ruler_area")
                    .flex_1()
                    .h_full()
                    .min_w_0()
                    .bg(rgb(0x181920))
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                            this.scrubbing_timeline = true;
                            this.scrub_from_timeline_x(ev.position.x, cx);
                        }),
                    )
                    .on_mouse_move(cx.listener(|this, ev: &MouseMoveEvent, _, cx| {
                        if this.scrubbing_timeline {
                            this.scrub_from_timeline_x(ev.position.x, cx);
                        }
                    }))
                    .on_mouse_up(
                        MouseButton::Left,
                        cx.listener(|this, _, _, _| {
                            this.scrubbing_timeline = false;
                        }),
                    )
                    .child(
                        canvas(
                            move |bounds, _window, _cx| {
                                *ruler_bounds_slot.borrow_mut() = Some(bounds);
                                bounds
                            },
                            move |bounds, _state, window, _cx| {
                                paint_timeline_ruler_only(window, bounds, duration, fps, playhead);
                            },
                        )
                        .size_full(),
                    ),
            );

        // Build left row labels for Dopesheet or Curve Editor mode.
        let mut left_labels = div()
            .flex()
            .flex_col()
            .w(px(150.0))
            .flex_shrink_0()
            .border_r_1()
            .border_color(rgb(0x2d3039));

        if t_mode == TimelineViewMode::Dopesheet {
            left_labels = left_labels.child(
                div()
                    .h(px(20.0))
                    .px(px(6.0))
                    .flex()
                    .items_center()
                    .text_color(rgb(0xfbbf24))
                    .border_b_1()
                    .border_color(rgb(0x1f222a))
                    .child(format!("Events ({})", event_times.len())),
            );
            for (slot_name, _) in &slot_bars {
                left_labels = left_labels.child(
                    div()
                        .h(px(20.0))
                        .px(px(6.0))
                        .flex()
                        .items_center()
                        .text_color(rgb(0x93c5fd))
                        .border_b_1()
                        .border_color(rgb(0x1f222a))
                        .child(format!("Slot: {slot_name}")),
                );
            }
            for (cid, label, times, is_sel) in &dopesheet_rows {
                let cid = *cid;
                let is_sel = *is_sel;
                left_labels = left_labels.child(
                    div()
                        .id(("svg_lane_label", cid.raw()))
                        .h(px(20.0))
                        .px(px(6.0))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(4.0))
                        .overflow_hidden()
                        .cursor_pointer()
                        .bg(if is_sel {
                            rgb(0x282d3a)
                        } else {
                            rgb(0x14151a)
                        })
                        .hover(|s| s.bg(rgb(0x232836)))
                        .text_color(if is_sel {
                            rgb(0xffffff)
                        } else {
                            rgb(0xd1d5db)
                        })
                        .border_b_1()
                        .border_color(rgb(0x1f222a))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                this.select_component_from_dopesheet(cid, cx);
                            }),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .whitespace_nowrap()
                                .child(format!("{label} ({})", times.len())),
                        )
                        .when(is_sel, |row| {
                            row.child(
                                div()
                                    .id(("svg_lane_remove", cid.raw()))
                                    .flex_shrink_0()
                                    .px(px(4.0))
                                    .rounded(px(2.0))
                                    .bg(rgb(0x7f1d1d))
                                    .text_color(rgb(0xfecaca))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(rgb(0x991b1b)))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            cx.stop_propagation();
                                            this.remove_component_swimlane(cid, cx);
                                        }),
                                    )
                                    .child("×"),
                            )
                        }),
                );
            }
        } else {
            let sel_name = self
                .session
                .selected_component
                .and_then(|id| self.session.rig.component(id))
                .map_or("None", |c| c.label.as_str());
            left_labels = left_labels
                .child(
                    div()
                        .px(px(6.0))
                        .py(px(4.0))
                        .text_color(rgb(0xe5e7eb))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(sel_name.to_string()),
                )
                .child(div().px(px(6.0)).text_color(rgb(0xf87171)).child("— Pos X"))
                .child(div().px(px(6.0)).text_color(rgb(0x4ade80)).child("— Pos Y"))
                .child(div().px(px(6.0)).text_color(rgb(0x38bdf8)).child("— Rotation"))
                .child(div().px(px(6.0)).text_color(rgb(0xfbbf24)).child("— Scale X"));
        }

        let tl_body_bounds_slot = Rc::clone(&self.last_timeline_body_bounds);
        let selected_comp = self.session.selected_component;
        let selected_marker = self.selected_marker;
        let dopesheet_rows_paint: Vec<(ComponentId, String, Vec<f32>, bool)> = dopesheet_rows;
        let slot_bars_paint = slot_bars;
        let clip_for_curve = active_clip;

        let timeline_canvas = div()
            .id("svg_timeline_track_area")
            .flex_1()
            .h_full()
            .min_w_0()
            .bg(rgb(0x111217))
            .cursor_pointer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                    this.handle_timeline_body_mouse_down(ev, cx);
                }),
            )
            .on_mouse_move(cx.listener(|this, ev: &MouseMoveEvent, _, cx| {
                this.handle_timeline_body_mouse_move(ev, cx);
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.handle_timeline_body_mouse_up(cx);
                }),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.handle_timeline_body_mouse_up(cx);
                }),
            )
            .child(
                canvas(
                    move |bounds, _window, _cx| {
                        *tl_body_bounds_slot.borrow_mut() = Some(bounds);
                        bounds
                    },
                    move |bounds, _state, window, _cx| match t_mode {
                        TimelineViewMode::Dopesheet => paint_dopesheet_canvas(
                            window,
                            bounds,
                            duration,
                            fps,
                            playhead,
                            &event_times,
                            &slot_bars_paint,
                            &dopesheet_rows_paint,
                            selected_marker,
                        ),
                        TimelineViewMode::CurveEditor => paint_curve_editor_canvas(
                            window,
                            bounds,
                            duration,
                            fps,
                            playhead,
                            clip_for_curve.as_ref(),
                            selected_comp,
                        ),
                    },
                )
                .size_full(),
            );

        // Multi-clip switcher pills (sorted by ClipId) + double-click to rename + "+ Clip" button.
        let mut clip_ids: Vec<ClipId> = self.session.clips.keys().copied().collect();
        clip_ids.sort();
        let mut clip_bar = div().flex().items_center().gap(px(4.0));
        for cid in clip_ids {
            if let Some(c) = self.session.clips.get(&cid) {
                let is_active = self.session.active_clip == Some(cid);
                let c_name = c.name.clone();
                let is_renaming_clip = self
                    .active_rename
                    .as_ref()
                    .is_some_and(|r| r.target == InlineRenameTarget::Clip(cid));

                if is_renaming_clip {
                    let fh = self
                        .rename_focus
                        .clone()
                        .unwrap_or_else(|| cx.focus_handle());
                    let styled = self
                        .active_rename
                        .as_ref()
                        .map(|r| r.input.styled_text());
                    clip_bar = clip_bar.child(
                        div()
                            .id(("svg_clip_rename_input", cid.raw()))
                            .track_focus(&fh)
                            .min_w(px(72.0))
                            .px(px(6.0))
                            .py(px(1.0))
                            .rounded(px(4.0))
                            .bg(rgb(0x0f172a))
                            .border_1()
                            .border_color(rgb(0x3b82f6))
                            .text_color(rgb(0xffffff))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, ev: &MouseDownEvent, window, cx| {
                                    cx.stop_propagation();
                                    let fh = this.ensure_rename_focus(cx);
                                    window.focus(&fh, cx);
                                    if let Some(ref mut ren) = this.active_rename {
                                        ren.input.set_cursor_from_mouse(
                                            ev.position,
                                            ev.modifiers.shift,
                                        );
                                        cx.notify();
                                    }
                                }),
                            )
                            .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                                this.active_rename = None;
                                cx.notify();
                            }))
                            .on_key_down(cx.listener(|this, ev: &KeyDownEvent, _, cx| {
                                cx.stop_propagation();
                                this.handle_inline_rename_key(ev, cx);
                            }))
                            .when_some(styled, |d, s| d.child(s)),
                    );
                } else {
                    let rename_name = c_name.clone();
                    clip_bar = clip_bar.child(
                        div()
                            .id(("svg_clip_tab", cid.raw()))
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .bg(if is_active {
                                rgb(0x1d4ed8)
                            } else {
                                rgb(0x2c2e36)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, ev: &MouseDownEvent, window, cx| {
                                    if ev.click_count >= 2 {
                                        cx.stop_propagation();
                                        this.session.select_clip(cid);
                                        this.start_clip_rename(
                                            cid,
                                            rename_name.clone(),
                                            window,
                                            cx,
                                        );
                                    } else {
                                        this.active_rename = None;
                                        this.selected_marker = None;
                                        this.session.select_clip(cid);
                                        cx.notify();
                                    }
                                }),
                            )
                            .child(c_name)
                            .when(self.session.clips.len() > 1, |pill| {
                                pill.child(
                                    div()
                                        .id(("svg_clip_del", cid.raw()))
                                        .px(px(3.0))
                                        .rounded(px(2.0))
                                        .text_color(rgb(0xfecaca))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(move |this, _, _, cx| {
                                                cx.stop_propagation();
                                                this.active_rename = None;
                                                this.selected_marker = None;
                                                this.session.delete_clip(cid);
                                                cx.notify();
                                            }),
                                        )
                                        .child("×"),
                                )
                            }),
                    );
                }
            }
        }
        clip_bar = clip_bar.child(
            div()
                .id("svg_add_clip")
                .px(px(6.0))
                .py(px(2.0))
                .rounded(px(4.0))
                .bg(rgb(0x374151))
                .cursor_pointer()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, _, cx| {
                        this.active_rename = None;
                        this.session.create_new_clip(None, 1.0, 24);
                        cx.notify();
                    }),
                )
                .child("+ Clip"),
        );

        let key_interp_label = self
            .session
            .selected_component
            .and_then(|cid| self.session.keyframe_interpolation_at_playhead(cid))
            .map(|interp| match interp {
                Interpolation::Linear => "Interp: Linear",
                Interpolation::Bezier { .. } => "Interp: Bezier",
                Interpolation::Step => "Interp: Step",
            });

        div()
            .flex()
            .flex_col()
            .when(!self.embedded_docks, |d| d.h(px(205.0)).border_t_1())
            .when(self.embedded_docks, |d| d.h_full())
            .w_full()
            .bg(rgb(0x14151a))
            .border_color(rgb(0x2d3039))
            .text_xs()
            .text_color(rgb(0xe5e7eb))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .px(px(8.0))
                    .py(px(5.0))
                    .border_b_1()
                    .border_color(rgb(0x262932))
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
                            )
                            .child(div().w(px(1.0)).h(px(14.0)).bg(rgb(0x2d3039)))
                            .child(clip_bar),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .when_some(self.session.active_clip, |row, active_cid| {
                                let is_editing_frames = self.active_rename.as_ref().is_some_and(
                                    |r| r.target == InlineRenameTarget::ClipFrames(active_cid),
                                );
                                let frames_el = if is_editing_frames {
                                    let fh = self
                                        .rename_focus
                                        .clone()
                                        .unwrap_or_else(|| cx.focus_handle());
                                    let styled = self
                                        .active_rename
                                        .as_ref()
                                        .map(|r| r.input.styled_text());
                                    div()
                                        .id("svg_clip_frames_input")
                                        .track_focus(&fh)
                                        .min_w(px(36.0))
                                        .px(px(4.0))
                                        .py(px(1.0))
                                        .rounded(px(3.0))
                                        .bg(rgb(0x0f172a))
                                        .border_1()
                                        .border_color(rgb(0x3b82f6))
                                        .text_color(rgb(0xffffff))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(|this, ev: &MouseDownEvent, window, cx| {
                                                cx.stop_propagation();
                                                let fh = this.ensure_rename_focus(cx);
                                                window.focus(&fh, cx);
                                                if let Some(ref mut ren) = this.active_rename {
                                                    ren.input.set_cursor_from_mouse(
                                                        ev.position,
                                                        ev.modifiers.shift,
                                                    );
                                                    cx.notify();
                                                }
                                            }),
                                        )
                                        .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                                            this.active_rename = None;
                                            cx.notify();
                                        }))
                                        .on_key_down(cx.listener(
                                            |this, ev: &KeyDownEvent, _, cx| {
                                                cx.stop_propagation();
                                                this.handle_inline_rename_key(ev, cx);
                                            },
                                        ))
                                        .when_some(styled, |d, s| d.child(s))
                                } else {
                                    div()
                                        .id("svg_clip_frames_val")
                                        .px(px(5.0))
                                        .py(px(1.0))
                                        .rounded(px(3.0))
                                        .bg(rgb(0x23252e))
                                        .text_color(rgb(0xe5e7eb))
                                        .cursor_pointer()
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(move |this, _, window, cx| {
                                                cx.stop_propagation();
                                                this.start_clip_frames_edit(
                                                    active_cid,
                                                    total_frames.max(1),
                                                    window,
                                                    cx,
                                                );
                                            }),
                                        )
                                        .child(format!("{total_frames}f"))
                                };
                                row.child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(2.0))
                                        .child(
                                            div()
                                                .id("svg_clip_frames_dec")
                                                .px(px(4.0))
                                                .py(px(1.0))
                                                .rounded(px(3.0))
                                                .bg(rgb(0x2c2e36))
                                                .cursor_pointer()
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(move |this, _, _, cx| {
                                                        let next = total_frames
                                                            .saturating_sub(1)
                                                            .max(1);
                                                        if this
                                                            .session
                                                            .set_clip_frame_count(active_cid, next)
                                                        {
                                                            this.status_message = Some(format!(
                                                                "Clip length: {next} frames"
                                                            ));
                                                            cx.notify();
                                                        }
                                                    }),
                                                )
                                                .child("−"),
                                        )
                                        .child(frames_el)
                                        .child(
                                            div()
                                                .id("svg_clip_frames_inc")
                                                .px(px(4.0))
                                                .py(px(1.0))
                                                .rounded(px(3.0))
                                                .bg(rgb(0x2c2e36))
                                                .cursor_pointer()
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(move |this, _, _, cx| {
                                                        let next = total_frames.saturating_add(1);
                                                        if this
                                                            .session
                                                            .set_clip_frame_count(active_cid, next)
                                                        {
                                                            this.status_message = Some(format!(
                                                                "Clip length: {next} frames"
                                                            ));
                                                            cx.notify();
                                                        }
                                                    }),
                                                )
                                                .child("+"),
                                        ),
                                )
                            })
                            .child(
                                div()
                                    .text_color(rgb(0x9ca3af))
                                    .child(format!("{playhead:.2}s / {duration:.2}s")),
                            )
                            .when_some(key_interp_label, |row, label| {
                                row.child(
                                    div()
                                        .id("svg_key_interp_cycle")
                                        .px(px(6.0))
                                        .py(px(2.0))
                                        .rounded(px(4.0))
                                        .bg(rgb(0x374151))
                                        .cursor_pointer()
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(|this, _, _, cx| {
                                                if let Some(cid) = this.session.selected_component {
                                                    this.session
                                                        .cycle_keyframe_interpolation_at_playhead(
                                                            cid,
                                                        );
                                                    cx.notify();
                                                }
                                            }),
                                        )
                                        .child(label),
                                )
                            })
                            .child(
                                div()
                                    .id("svg_add_event")
                                    .px(px(6.0))
                                    .py(px(2.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(0x374151))
                                    .cursor_pointer()
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            let t = this.session.playhead;
                                            this.session.add_event_marker(SvgAnimEvent {
                                                time: t,
                                                name: format!("event_{:.2}", t),
                                                kind: EventKind::Gameplay,
                                                payload: None,
                                            });
                                            cx.notify();
                                        }),
                                    )
                                    .child("+ Event"),
                            )
                            .when(selected_has_lane, |row| {
                                row.child(
                                    div()
                                        .id("svg_remove_lane")
                                        .px(px(6.0))
                                        .py(px(2.0))
                                        .rounded(px(4.0))
                                        .bg(rgb(0x4b1d1d))
                                        .text_color(rgb(0xfecaca))
                                        .cursor_pointer()
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(|this, _, _, cx| {
                                                if let Some(cid) = this.session.selected_component {
                                                    this.remove_component_swimlane(cid, cx);
                                                }
                                            }),
                                        )
                                        .child("Remove Lane"),
                                )
                            })
                            .child(
                                div()
                                    .id("svg_del_key")
                                    .px(px(6.0))
                                    .py(px(2.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(0x7f1d1d))
                                    .text_color(rgb(0xfecaca))
                                    .cursor_pointer()
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            if let Some(cid) = this.session.selected_component {
                                                this.session.delete_keyframe_at_playhead(cid);
                                                cx.notify();
                                            }
                                        }),
                                    )
                                    .child("- Key"),
                            )
                            .child(
                                div()
                                    .id("svg_key_selected")
                                    .px(px(6.0))
                                    .py(px(2.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(0x2563eb))
                                    .cursor_pointer()
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.session.set_mode(SvgAnimEditorMode::Animate);
                                            this.session.key_selected();
                                            cx.notify();
                                        }),
                                    )
                                    .child("+ Key"),
                            ),
                    ),
            )
            .child(ruler_row)
            .child(
                div()
                    .id("svg_dopesheet_scroll")
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .when(t_mode == TimelineViewMode::Dopesheet, |d| {
                        d.overflow_y_scroll()
                    })
                    .when(t_mode != TimelineViewMode::Dopesheet, |d| {
                        d.overflow_hidden()
                    })
                    .child(
                        div()
                            .flex()
                            .w_full()
                            .when(t_mode == TimelineViewMode::Dopesheet, |d| {
                                d.h(px(dopesheet_body_h)).min_h_full()
                            })
                            .when(t_mode != TimelineViewMode::Dopesheet, |d| d.h_full())
                            .child(left_labels)
                            .child(timeline_canvas),
                    ),
            )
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

        // 0. Check if user clicked directly on a rig socket gizmo to select / drag it.
        if !self.session.rig.sockets.is_empty() {
            let rest_world = doc.compute_rest_world_transforms();
            let mut best_sock: Option<(SocketId, f32, Affine2)> = None;
            for sock in &self.session.rig.sockets {
                let Some(c_idx) = self.session.rig.component_index(sock.component) else {
                    continue;
                };
                let Some(node_idx) = cache.node_index(c_idx) else {
                    continue;
                };
                let bone_delta = eval_node_accumulated_delta(&doc, &preview.outputs, node_idx);
                let bone_doc_tf = bone_delta * rest_world[node_idx as usize];
                let sock_tf = bone_doc_tf
                    * compose_local_animation_transform(Vec2::ZERO, sock.local_offset);
                let origin_doc = sock_tf.transform_point2(Vec2::ZERO);
                let origin_px = {
                    let p = tf.doc_to_screen(origin_doc);
                    Vec2::new(f32::from(p.x), f32::from(p.y))
                };
                let dist = screen_pt.distance(origin_px);
                if dist <= 11.0 && best_sock.is_none_or(|(_, bd, _)| dist < bd) {
                    best_sock = Some((sock.id, dist, bone_doc_tf));
                }
            }
            if let Some((sid, _, bone_doc_tf)) = best_sock
                && let Some(sock) = self.session.rig.socket(sid).cloned()
            {
                self.session.selected_socket = Some(sid);
                self.socket_bone_picker_open = false;
                self.active_socket_drag = Some(SocketCanvasDrag {
                    socket_id: sid,
                    before_rig: self.session.rig.clone(),
                    start_doc_pt: doc_pt,
                    start_offset: sock.local_offset,
                    bone_doc_to_local: invert_affine2_checked(bone_doc_tf),
                });
                self.status_message = Some(format!("Selected socket '{}' — drag to move", sock.name));
                cx.notify();
                return;
            }
        }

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
                    && binding.node_index.is_some()
                {
                    let start_tf = preview
                        .pose
                        .components
                        .get(c_idx)
                        .map_or(Transform2D::IDENTITY, |cp| cp.transform);
                    let start_pivot = self.session.rig.components[c_idx].pivot;
                    let parent_delta = self.session.rig.components[c_idx]
                        .parent
                        .and_then(|pid| self.session.rig.component_index(pid))
                        .and_then(|p_idx| cache.node_index(p_idx))
                        .map_or(Affine2::IDENTITY, |p_node_idx| {
                            eval_node_accumulated_delta(&doc, &preview.outputs, p_node_idx)
                        });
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
            let picked = self.resolve_pick_component(&doc, *top);
            self.session.selected_component = Some(picked);
            self.parent_picker_open = false;
            self.expand_ancestors(picked);
            self.scroll_outliner_to_component(picked);
            if let Some(comp) = self.session.rig.component(picked) {
                self.status_message = Some(format!("Selected '{}'", comp.label));
            }
            cx.notify();
        }
    }

    fn handle_canvas_mouse_move(&mut self, event: &MouseMoveEvent, cx: &mut Context<Self>) {
        if let Some(ref sock_drag) = self.active_socket_drag {
            if let Some(tf) = *self.last_canvas_tf.borrow() {
                let cur_doc = tf.screen_to_doc(event.position);
                let doc_delta = cur_doc - sock_drag.start_doc_pt;
                let local_delta = sock_drag
                    .bone_doc_to_local
                    .map_or(doc_delta, |inv| inv.transform_vector2(doc_delta));
                let mut next_offset = sock_drag.start_offset;
                next_offset.translation = sock_drag.start_offset.translation + local_delta;
                if let Some(s) = self
                    .session
                    .rig
                    .sockets
                    .iter_mut()
                    .find(|s| s.id == sock_drag.socket_id)
                {
                    s.local_offset = next_offset;
                    self.status_message = Some(format!(
                        "Socket '{}': ({:.1}, {:.1})",
                        s.name, next_offset.translation.x, next_offset.translation.y
                    ));
                }
                cx.notify();
            }
            return;
        }
        let Some(mut drag) = self.active_drag else {
            // Not dragging: update hover highlight based on current cursor position & select mode.
            let next_hover = (|| {
                let tf = (*self.last_canvas_tf.borrow())?;
                let doc = self.session.doc.as_ref()?;
                let preview = self.session.evaluate_preview()?;
                let mut cache = ResolvedRigCache::new();
                cache.rebuild(&self.session.rig, doc, self.session.svg_generation);
                let doc_pt = tf.screen_to_doc(event.position);
                let locked: Vec<_> = self.session.locked_components.iter().copied().collect();
                let hits = pick_svg_components_at_doc_point(
                    &self.session.rig,
                    doc,
                    &cache,
                    &preview.outputs,
                    &locked,
                    doc_pt,
                );
                hits.first().map(|h| self.resolve_pick_component(doc, *h))
            })();
            if self.hovered_canvas_component != next_hover {
                self.hovered_canvas_component = next_hover;
                cx.notify();
            }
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
        if let Some(sock_drag) = self.active_socket_drag.take() {
            self.session
                .commit_rig_snapshot("Move Socket", sock_drag.before_rig);
            cx.notify();
            return;
        }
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
        let selected_socket = self.session.selected_socket;
        let hovered = self.effective_hovered_component();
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
            .on_hover(cx.listener(|this, is_hovered: &bool, _, cx| {
                if !*is_hovered && this.hovered_canvas_component.is_some() {
                    this.hovered_canvas_component = None;
                    cx.notify();
                }
            }))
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
                            selected_socket,
                            hovered,
                            active_tool,
                        );
                    },
                )
                .size_full(),
            )
    }
}

fn eval_node_accumulated_delta(
    doc: &SvgDocument,
    outputs: &[ResolvedNodeOutput],
    node_idx: u32,
) -> Affine2 {
    let mut chain = Vec::with_capacity(8);
    let mut cur = Some(node_idx);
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
    selected_socket: Option<SocketId>,
    hovered: Option<replicant_svg_anim::ComponentId>,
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

    // 3. Draw hover & selection highlights + interactive tool gizmo.
    if selected.is_some() || hovered.is_some() {
        let mut cache = ResolvedRigCache::new();
        cache.rebuild(rig, doc, svg_gen);

        // Hover highlight (path outline + translucent bounding box) when hovering a component
        // distinct from the current selection.
        if let Some(hov_cid) = hovered
            && Some(hov_cid) != selected
            && let Some(c_idx) = rig.component_index(hov_cid)
            && let Some(hov_node_idx) = cache.node_index(c_idx)
        {
            let mut hov_bounds = SvgRect::EMPTY;
            for (i, node) in nodes.iter().enumerate() {
                if !eff_vis[i] {
                    continue;
                }
                let mut cur = Some(i as u32);
                let mut in_subtree = false;
                while let Some(idx) = cur {
                    if idx == hov_node_idx {
                        in_subtree = true;
                        break;
                    }
                    cur = nodes.get(idx as usize).and_then(|n| n.parent);
                }
                if !in_subtree {
                    continue;
                }
                let node_to_doc = eff_tf[i] * rest_world[i];
                if !node.local_bounds.is_empty() {
                    hov_bounds.include_rect(node.local_bounds.transform_aabb(node_to_doc));
                }
                if let SvgNodeKind::Path(ref geom) = node.kind
                    && let Some(path) = build_gpui_path(
                        &geom.contours,
                        node_to_doc,
                        tf,
                        PathBuilder::stroke(px(2.0)),
                        false,
                    )
                {
                    window.paint_path(path, rgba_to_hsla([0.98, 0.78, 0.22, 0.90]));
                }
            }
            if !hov_bounds.is_empty() {
                let p0 = tf.doc_to_screen(hov_bounds.min);
                let p1 = tf.doc_to_screen(hov_bounds.max);
                let mut fill_rect = PathBuilder::fill();
                fill_rect.move_to(p0);
                fill_rect.line_to(point(p1.x, p0.y));
                fill_rect.line_to(p1);
                fill_rect.line_to(point(p0.x, p1.y));
                fill_rect.close();
                if let Ok(path) = fill_rect.build() {
                    window.paint_path(path, rgba_to_hsla([0.98, 0.78, 0.22, 0.08]));
                }
                let mut rect = PathBuilder::stroke(px(1.25));
                rect.move_to(p0);
                rect.line_to(point(p1.x, p0.y));
                rect.line_to(p1);
                rect.line_to(point(p0.x, p1.y));
                rect.close();
                if let Ok(path) = rect.build() {
                    window.paint_path(path, rgba_to_hsla([0.98, 0.78, 0.22, 0.75]));
                }
            }
        }

        if let Some(sel_cid) = selected {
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
                paint_active_tool_gizmo(
                    window,
                    tf,
                    gizmo.pivot_doc,
                    gizmo.axis_x,
                    gizmo.axis_y,
                    active_tool,
                );
            }
        }
    }

    // 4. Draw rig sockets (diamond origin + oriented X/Y axes) on the animated preview.
    if !rig.sockets.is_empty() {
        let mut cache = ResolvedRigCache::new();
        cache.rebuild(rig, doc, svg_gen);
        for sock in &rig.sockets {
            let Some(c_idx) = rig.component_index(sock.component) else {
                continue;
            };
            let Some(node_idx) = cache.node_index(c_idx) else {
                continue;
            };
            let ni = node_idx as usize;
            let bone_visible = eff_vis.get(ni).copied().unwrap_or(true);
            let bone_doc_tf = eff_tf.get(ni).copied().unwrap_or(Affine2::IDENTITY)
                * rest_world.get(ni).copied().unwrap_or(Affine2::IDENTITY);
            let sock_tf = bone_doc_tf
                * compose_local_animation_transform(Vec2::ZERO, sock.local_offset);
            let origin_doc = sock_tf.transform_point2(Vec2::ZERO);
            let axis_x = sock_tf.transform_vector2(Vec2::X).normalize_or(Vec2::X);
            let axis_y = sock_tf.transform_vector2(Vec2::Y).normalize_or(Vec2::Y);
            let is_sel = selected_socket == Some(sock.id);
            paint_socket_gizmo(window, tf, origin_doc, axis_x, axis_y, is_sel, bone_visible);
        }
    }
}

fn paint_socket_gizmo(
    window: &mut Window,
    tf: CanvasViewportTransform,
    origin_doc: Vec2,
    axis_x: Vec2,
    axis_y: Vec2,
    is_selected: bool,
    bone_visible: bool,
) {
    let p_pt = tf.doc_to_screen(origin_doc);
    let p = Vec2::new(f32::from(p_pt.x), f32::from(p_pt.y));
    let alpha = if bone_visible { 1.0 } else { 0.35 };
    let axis_len = if is_selected { 28.0 } else { 18.0 };
    let r = if is_selected { 7.0 } else { 5.0 };

    // Orientation axes (X = warm red/orange, Y = emerald green).
    let x_end = p + axis_x * axis_len;
    let y_end = p + axis_y * axis_len;
    let mut x_pb = PathBuilder::stroke(px(if is_selected { 2.2 } else { 1.5 }));
    x_pb.move_to(point(px(p.x), px(p.y)));
    x_pb.line_to(point(px(x_end.x), px(x_end.y)));
    if let Ok(path) = x_pb.build() {
        window.paint_path(path, rgba_to_hsla([0.96, 0.38, 0.25, alpha]));
    }
    let mut y_pb = PathBuilder::stroke(px(if is_selected { 2.2 } else { 1.5 }));
    y_pb.move_to(point(px(p.x), px(p.y)));
    y_pb.line_to(point(px(y_end.x), px(y_end.y)));
    if let Ok(path) = y_pb.build() {
        window.paint_path(path, rgba_to_hsla([0.22, 0.85, 0.50, alpha]));
    }

    // Diamond socket marker at origin.
    let fill_color = if is_selected {
        [0.98, 0.78, 0.16, 0.85 * alpha]
    } else {
        [0.18, 0.82, 0.85, 0.65 * alpha]
    };
    let stroke_color = if is_selected {
        [1.0, 0.96, 0.72, alpha]
    } else {
        [0.55, 0.95, 0.98, alpha]
    };
    let mut fill_pb = PathBuilder::fill();
    fill_pb.move_to(point(px(p.x), px(p.y - r)));
    fill_pb.line_to(point(px(p.x + r), px(p.y)));
    fill_pb.line_to(point(px(p.x), px(p.y + r)));
    fill_pb.line_to(point(px(p.x - r), px(p.y)));
    fill_pb.close();
    if let Ok(path) = fill_pb.build() {
        window.paint_path(path, rgba_to_hsla(fill_color));
    }
    let mut stroke_pb = PathBuilder::stroke(px(if is_selected { 2.0 } else { 1.3 }));
    stroke_pb.move_to(point(px(p.x), px(p.y - r)));
    stroke_pb.line_to(point(px(p.x + r), px(p.y)));
    stroke_pb.line_to(point(px(p.x), px(p.y + r)));
    stroke_pb.line_to(point(px(p.x - r), px(p.y)));
    stroke_pb.close();
    if let Ok(path) = stroke_pb.build() {
        window.paint_path(path, rgba_to_hsla(stroke_color));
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

fn paint_timeline_ruler_only(
    window: &mut Window,
    bounds: Bounds<Pixels>,
    duration: f32,
    fps: u32,
    playhead: f32,
) {
    let x0 = f32::from(bounds.origin.x);
    let y0 = f32::from(bounds.origin.y);
    let w = f32::from(bounds.size.width).max(1.0);
    let h = f32::from(bounds.size.height).max(1.0);

    // Ruler header bar background.
    let mut rbg = PathBuilder::fill();
    rbg.move_to(point(px(x0), px(y0)));
    rbg.line_to(point(px(x0 + w), px(y0)));
    rbg.line_to(point(px(x0 + w), px(y0 + h)));
    rbg.line_to(point(px(x0), px(y0 + h)));
    rbg.close();
    if let Ok(path) = rbg.build() {
        window.paint_path(path, rgba_to_hsla([0.11, 0.12, 0.15, 1.0]));
    }

    // Frame ticks on ruler.
    let total_frames = ((duration * fps as f32).round() as u32).max(1);
    let step = (total_frames / 12).max(1);
    for f in (0..=total_frames).step_by(step as usize) {
        let t = (f as f32 / total_frames as f32).clamp(0.0, 1.0);
        let x = x0 + t * w;
        let is_major = f % (step * 2) == 0;
        let mut line = PathBuilder::stroke(px(1.0));
        line.move_to(point(px(x), px(y0 + if is_major { 4.0 } else { 10.0 })));
        line.line_to(point(px(x), px(y0 + h)));
        if let Ok(path) = line.build() {
            let alpha = if is_major { 0.32 } else { 0.16 };
            window.paint_path(path, rgba_to_hsla([0.75, 0.80, 0.90, alpha]));
        }
    }

    // Playhead triangle handle on ruler.
    let ph_x = x0 + (playhead / duration.max(1e-4)).clamp(0.0, 1.0) * w;
    let mut ph_line = PathBuilder::stroke(px(1.5));
    ph_line.move_to(point(px(ph_x), px(y0 + 10.0)));
    ph_line.line_to(point(px(ph_x), px(y0 + h)));
    if let Ok(path) = ph_line.build() {
        window.paint_path(path, rgba_to_hsla([0.96, 0.36, 0.26, 0.95]));
    }
    let mut tri = PathBuilder::fill();
    tri.move_to(point(px(ph_x - 5.0), px(y0 + 2.0)));
    tri.line_to(point(px(ph_x + 5.0), px(y0 + 2.0)));
    tri.line_to(point(px(ph_x), px(y0 + 11.0)));
    tri.close();
    if let Ok(path) = tri.build() {
        window.paint_path(path, rgba_to_hsla([0.96, 0.36, 0.26, 1.0]));
    }
}

fn paint_timeline_body_grid_and_playhead(
    window: &mut Window,
    bounds: Bounds<Pixels>,
    duration: f32,
    fps: u32,
    playhead: f32,
) {
    let x0 = f32::from(bounds.origin.x);
    let y0 = f32::from(bounds.origin.y);
    let w = f32::from(bounds.size.width).max(1.0);
    let h = f32::from(bounds.size.height).max(1.0);

    // Frame grid vertical lines.
    let total_frames = ((duration * fps as f32).round() as u32).max(1);
    let step = (total_frames / 12).max(1);
    for f in (0..=total_frames).step_by(step as usize) {
        let t = (f as f32 / total_frames as f32).clamp(0.0, 1.0);
        let x = x0 + t * w;
        let is_major = f % (step * 2) == 0;
        let mut line = PathBuilder::stroke(px(1.0));
        line.move_to(point(px(x), px(y0)));
        line.line_to(point(px(x), px(y0 + h)));
        if let Ok(path) = line.build() {
            let alpha = if is_major { 0.14 } else { 0.06 };
            window.paint_path(path, rgba_to_hsla([0.75, 0.80, 0.90, alpha]));
        }
    }

    // Playhead vertical line spanning full scrollable body height.
    let ph_x = x0 + (playhead / duration.max(1e-4)).clamp(0.0, 1.0) * w;
    let mut ph_line = PathBuilder::stroke(px(1.5));
    ph_line.move_to(point(px(ph_x), px(y0)));
    ph_line.line_to(point(px(ph_x), px(y0 + h)));
    if let Ok(path) = ph_line.build() {
        window.paint_path(path, rgba_to_hsla([0.96, 0.36, 0.26, 0.95]));
    }
}

fn paint_diamond(window: &mut Window, cx: f32, cy: f32, r: f32, color: [f32; 4]) {
    let mut d = PathBuilder::fill();
    d.move_to(point(px(cx), px(cy - r)));
    d.line_to(point(px(cx + r), px(cy)));
    d.line_to(point(px(cx), px(cy + r)));
    d.line_to(point(px(cx - r), px(cy)));
    d.close();
    if let Ok(path) = d.build() {
        window.paint_path(path, rgba_to_hsla(color));
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_dopesheet_canvas(
    window: &mut Window,
    bounds: Bounds<Pixels>,
    duration: f32,
    fps: u32,
    playhead: f32,
    event_times: &[f32],
    slot_bars: &[(String, Vec<crate::svg_anim::VariantBarSpan>)],
    rows: &[(ComponentId, String, Vec<f32>, bool)],
    selected_marker: Option<SelectedTimelineMarker>,
) {
    let x0 = f32::from(bounds.origin.x);
    let y0 = f32::from(bounds.origin.y);
    let w = f32::from(bounds.size.width).max(1.0);
    let row_h = 20.0f32;
    let inv_dur = 1.0 / duration.max(1e-4);

    // Row separator lines + events + slot bars + component keyframe diamonds.
    let mut cur_y = y0;

    // 1. Events row.
    for (idx, &t) in event_times.iter().enumerate() {
        let kx = x0 + (t * inv_dur).clamp(0.0, 1.0) * w;
        let is_marker_sel = selected_marker == Some(SelectedTimelineMarker::Event { index: idx });
        if is_marker_sel {
            paint_diamond(window, kx, cur_y + row_h * 0.5, 7.0, [1.0, 1.0, 1.0, 0.95]);
        }
        paint_diamond(window, kx, cur_y + row_h * 0.5, 4.5, [0.98, 0.75, 0.14, 1.0]);
    }
    cur_y += row_h;

    // 2. Slot variant bar rows.
    for (_, spans) in slot_bars {
        for span in spans {
            let sx = x0 + (span.start_time * inv_dur).clamp(0.0, 1.0) * w;
            let ex = x0 + (span.end_time * inv_dur).clamp(0.0, 1.0) * w;
            if ex - sx >= 2.0 {
                let mut bar = PathBuilder::fill();
                bar.move_to(point(px(sx + 1.0), px(cur_y + 3.0)));
                bar.line_to(point(px(ex - 1.0), px(cur_y + 3.0)));
                bar.line_to(point(px(ex - 1.0), px(cur_y + row_h - 3.0)));
                bar.line_to(point(px(sx + 1.0), px(cur_y + row_h - 3.0)));
                bar.close();
                if let Ok(path) = bar.build() {
                    let col = if span.variant_id.is_some() {
                        [0.18, 0.42, 0.85, 0.85]
                    } else {
                        [0.24, 0.27, 0.34, 0.7]
                    };
                    window.paint_path(path, rgba_to_hsla(col));
                }
            }
        }
        cur_y += row_h;
    }

    // 3. Component keyframe rows.
    for (cid, _, times, is_sel) in rows {
        if *is_sel {
            let mut hi = PathBuilder::fill();
            hi.move_to(point(px(x0), px(cur_y)));
            hi.line_to(point(px(x0 + w), px(cur_y)));
            hi.line_to(point(px(x0 + w), px(cur_y + row_h)));
            hi.line_to(point(px(x0), px(cur_y + row_h)));
            hi.close();
            if let Ok(path) = hi.build() {
                window.paint_path(path, rgba_to_hsla([0.22, 0.32, 0.50, 0.22]));
            }
        }
        let mut sep = PathBuilder::stroke(px(1.0));
        sep.move_to(point(px(x0), px(cur_y + row_h)));
        sep.line_to(point(px(x0 + w), px(cur_y + row_h)));
        if let Ok(path) = sep.build() {
            window.paint_path(path, rgba_to_hsla([0.16, 0.18, 0.22, 1.0]));
        }
        for &t in times {
            let kx = x0 + (t * inv_dur).clamp(0.0, 1.0) * w;
            let is_marker_sel = matches!(
                selected_marker,
                Some(SelectedTimelineMarker::Key {
                    component_id,
                    time,
                }) if component_id == *cid && (time - t).abs() <= 1e-3
            );
            if is_marker_sel {
                paint_diamond(window, kx, cur_y + row_h * 0.5, 7.0, [1.0, 1.0, 1.0, 0.95]);
            }
            let col = if *is_sel {
                [0.35, 0.78, 0.98, 1.0]
            } else {
                [0.95, 0.68, 0.20, 1.0]
            };
            paint_diamond(window, kx, cur_y + row_h * 0.5, 4.5, col);
        }
        cur_y += row_h;
    }

    paint_timeline_body_grid_and_playhead(window, bounds, duration, fps, playhead);
}

fn paint_curve_editor_canvas(
    window: &mut Window,
    bounds: Bounds<Pixels>,
    duration: f32,
    fps: u32,
    playhead: f32,
    clip: Option<&SvgAnimClip>,
    selected_comp: Option<ComponentId>,
) {
    let x0 = f32::from(bounds.origin.x);
    let y0 = f32::from(bounds.origin.y) + 4.0;
    let w = f32::from(bounds.size.width).max(1.0);
    let h = (f32::from(bounds.size.height) - 8.0).max(20.0);

    // Horizontal reference grid lines (top, mid/zero, bottom).
    for frac in [0.2, 0.5, 0.8] {
        let y = y0 + frac * h;
        let mut line = PathBuilder::stroke(px(1.0));
        line.move_to(point(px(x0), px(y)));
        line.line_to(point(px(x0 + w), px(y)));
        if let Ok(path) = line.build() {
            let alpha = if (frac - 0.5).abs() < 0.01 { 0.25 } else { 0.10 };
            window.paint_path(path, rgba_to_hsla([0.75, 0.80, 0.90, alpha]));
        }
    }

    if let (Some(clip), Some(cid)) = (clip, selected_comp) {
        // Collect curves to plot for the selected component: (samples_y, key_points, color)
        let mut curves: Vec<(Vec<(f32, f32)>, Vec<(f32, f32)>, [f32; 4])> = Vec::new();
        const SAMPLES: usize = 48;

        for track in &clip.tracks {
            if track.target != SvgTrackTarget::Component(cid) {
                continue;
            }
            match &track.data {
                SvgTrackData::Translation(keys) if !keys.is_empty() => {
                    let mut sx = Vec::with_capacity(SAMPLES + 1);
                    let mut sy = Vec::with_capacity(SAMPLES + 1);
                    for s in 0..=SAMPLES {
                        let t = (s as f32 / SAMPLES as f32) * duration;
                        if let Some(v) = sample_vec2(keys, t) {
                            sx.push((t, v.x));
                            sy.push((t, v.y));
                        }
                    }
                    let kx: Vec<(f32, f32)> = keys.iter().map(|k| (k.time, k.value.x)).collect();
                    let ky: Vec<(f32, f32)> = keys.iter().map(|k| (k.time, k.value.y)).collect();
                    curves.push((sx, kx, [0.97, 0.44, 0.44, 1.0]));
                    curves.push((sy, ky, [0.29, 0.87, 0.50, 1.0]));
                }
                SvgTrackData::Rotation { mode, keys } if !keys.is_empty() => {
                    let mut sr = Vec::with_capacity(SAMPLES + 1);
                    for s in 0..=SAMPLES {
                        let t = (s as f32 / SAMPLES as f32) * duration;
                        if let Some(r) = sample_rotation(keys, *mode, t) {
                            sr.push((t, r));
                        }
                    }
                    let kr: Vec<(f32, f32)> = keys.iter().map(|k| (k.time, k.value)).collect();
                    curves.push((sr, kr, [0.22, 0.74, 0.97, 1.0]));
                }
                SvgTrackData::Scale(keys) if !keys.is_empty() => {
                    let mut ss = Vec::with_capacity(SAMPLES + 1);
                    for s in 0..=SAMPLES {
                        let t = (s as f32 / SAMPLES as f32) * duration;
                        if let Some(v) = sample_vec2(keys, t) {
                            ss.push((t, v.x));
                        }
                    }
                    let ks: Vec<(f32, f32)> = keys.iter().map(|k| (k.time, k.value.x)).collect();
                    curves.push((ss, ks, [0.98, 0.75, 0.14, 1.0]));
                }
                _ => {}
            }
        }

        // Auto-fit vertical value range across all curves on this component.
        let mut min_v = -1.0f32;
        let mut max_v = 1.0f32;
        for (pts, _, _) in &curves {
            for &(_, v) in pts {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
        }
        let pad_v = ((max_v - min_v) * 0.15).max(0.25);
        min_v -= pad_v;
        max_v += pad_v;
        let inv_span = 1.0 / (max_v - min_v).max(1e-4);
        let inv_dur = 1.0 / duration.max(1e-4);

        let map_pt = |t: f32, v: f32| -> (f32, f32) {
            let px_x = x0 + (t * inv_dur).clamp(0.0, 1.0) * w;
            let norm_y = ((v - min_v) * inv_span).clamp(0.0, 1.0);
            let px_y = y0 + (1.0 - norm_y) * h;
            (px_x, px_y)
        };

        for (samples, keys, color) in &curves {
            if samples.len() >= 2 {
                let mut pb = PathBuilder::stroke(px(1.8));
                let (sx0, sy0) = map_pt(samples[0].0, samples[0].1);
                pb.move_to(point(px(sx0), px(sy0)));
                for &(t, v) in &samples[1..] {
                    let (sx, sy) = map_pt(t, v);
                    pb.line_to(point(px(sx), px(sy)));
                }
                if let Ok(path) = pb.build() {
                    window.paint_path(path, rgba_to_hsla(*color));
                }
            }
            for &(kt, kv) in keys {
                let (kx, ky) = map_pt(kt, kv);
                paint_diamond(window, kx, ky, 4.0, *color);
            }
        }
    }

    paint_timeline_body_grid_and_playhead(window, bounds, duration, fps, playhead);
}

fn sanitize_clip_filename(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() { "clip".into() } else { s }
}

/// Loads sibling `.svganim.ron` clips for `rig_stem` from `dir`.
///
/// Prefers namespaced `<rig_stem>.<clip>.svganim.ron` files. When `allow_legacy_fallback`
/// is `true` and no namespaced files exist, falls back to un-namespaced `<clip>.svganim.ron`
/// files, excluding namespaced clips belonging to other rigs (`<other_stem>.<clip>.svganim.ron`).
fn load_sibling_clips(
    dir: &Path,
    rig_stem: &str,
    allow_legacy_fallback: bool,
    session: &mut SvgAnimEditorSession,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let prefix = format!("{rig_stem}.");
    let mut namespaced: Vec<PathBuf> = Vec::new();
    let mut unnamespaced: Vec<PathBuf> = Vec::new();

    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some(base) = name.strip_suffix(".svganim.ron") else {
            continue;
        };
        if name.starts_with(&prefix) {
            namespaced.push(p);
        } else if allow_legacy_fallback && !base.contains('.') {
            unnamespaced.push(p);
        }
    }

    let mut chosen = if !namespaced.is_empty() {
        namespaced
    } else {
        unnamespaced
    };
    chosen.sort();

    let mut loaded: Vec<SvgAnimClip> = Vec::new();
    for clip_path in chosen {
        if let Ok(text) = fs::read_to_string(&clip_path)
            && let Ok(clip) = SvgAnimClip::from_ron_str(&text)
        {
            loaded.push(clip);
        }
    }
    loaded.sort_by_key(|c| c.id);
    for clip in loaded {
        session.add_clip(clip);
    }
}

impl Render for SvgAnimStudioPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let panel_focus = self
            .panel_focus
            .get_or_insert_with(|| cx.focus_handle())
            .clone();
        let tool = self.session.tool;
        let status = self
            .status_message
            .clone()
            .unwrap_or_else(|| format!("Rig: {}", self.session.rig.name));

        div()
            .track_focus(&panel_focus)
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(0x111217))
            .on_key_down(cx.listener(|this, ev: &KeyDownEvent, window, cx| {
                let mods = &ev.keystroke.modifiers;
                if this.active_rename.is_some() {
                    cx.stop_propagation();
                    this.handle_inline_rename_key(ev, cx);
                } else if (mods.control || mods.platform)
                    && !mods.alt
                    && ev.keystroke.key.eq_ignore_ascii_case("s")
                {
                    cx.stop_propagation();
                    this.save_rig_and_clips(cx);
                } else if ev.keystroke.key.as_str() == "f2"
                    && let Some(cid) = this.session.selected_component
                {
                    cx.stop_propagation();
                    this.start_component_rename(cid, window, cx);
                }
            }))
            .child(self.render_top_toolbar(cx))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h(px(120.0))
                    .when(!self.embedded_docks, |row| row.child(self.render_outliner(cx)))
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
                                    )
                                    .child(div().w(px(1.0)).h(px(16.0)).mx(px(4.0)).bg(rgb(0x3a3f4b)))
                                    .child(
                                        div()
                                            .id("svg_select_mode_group")
                                            .px(px(7.0))
                                            .py(px(3.0))
                                            .rounded(px(4.0))
                                            .cursor_pointer()
                                            .bg(if self.select_mode == SvgSelectMode::Group {
                                                rgb(0x2563eb)
                                            } else {
                                                rgb(0x2c2e36)
                                            })
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(|this, _, _, cx| {
                                                    this.select_mode = SvgSelectMode::Group;
                                                    this.status_message =
                                                        Some("Selector mode: Group".into());
                                                    cx.notify();
                                                }),
                                            )
                                            .child("Group"),
                                    )
                                    .child(
                                        div()
                                            .id("svg_select_mode_individual")
                                            .px(px(7.0))
                                            .py(px(3.0))
                                            .rounded(px(4.0))
                                            .cursor_pointer()
                                            .bg(
                                                if self.select_mode == SvgSelectMode::Individual {
                                                    rgb(0x2563eb)
                                                } else {
                                                    rgb(0x2c2e36)
                                                },
                                            )
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(|this, _, _, cx| {
                                                    this.select_mode = SvgSelectMode::Individual;
                                                    this.status_message =
                                                        Some("Selector mode: Individual".into());
                                                    cx.notify();
                                                }),
                                            )
                                            .child("Individual"),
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
                    .when(!self.embedded_docks, |row| row.child(self.render_inspector(cx))),
            )
            .when(!self.embedded_docks, |root| root.child(self.render_timeline(cx)))
    }
}

/// Dockable Left panel hosting the SVG Components & Slots outliner for [`SvgAnimStudioPanel`].
pub struct SvgComponentsPanel {
    studio: Entity<SvgAnimStudioPanel>,
}

impl SvgComponentsPanel {
    pub fn new(studio: Entity<SvgAnimStudioPanel>, cx: &mut Context<Self>) -> Self {
        cx.observe(&studio, |_, _, cx| cx.notify()).detach();
        Self { studio }
    }
}

impl Render for SvgComponentsPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.studio
            .update(cx, |studio, studio_cx| studio.render_outliner(studio_cx).into_any_element())
    }
}

/// Dockable Right panel hosting the Component Inspector for [`SvgAnimStudioPanel`].
pub struct SvgComponentInspectorPanel {
    studio: Entity<SvgAnimStudioPanel>,
}

impl SvgComponentInspectorPanel {
    pub fn new(studio: Entity<SvgAnimStudioPanel>, cx: &mut Context<Self>) -> Self {
        cx.observe(&studio, |_, _, cx| cx.notify()).detach();
        Self { studio }
    }
}

impl Render for SvgComponentInspectorPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.studio
            .update(cx, |studio, studio_cx| studio.render_inspector(studio_cx).into_any_element())
    }
}

/// Dockable Bottom panel hosting the Dopesheet / Curve Editor timeline for [`SvgAnimStudioPanel`].
pub struct SvgDopesheetPanel {
    studio: Entity<SvgAnimStudioPanel>,
}

impl SvgDopesheetPanel {
    pub fn new(studio: Entity<SvgAnimStudioPanel>, cx: &mut Context<Self>) -> Self {
        cx.observe(&studio, |_, _, cx| cx.notify()).detach();
        Self { studio }
    }
}

impl Render for SvgDopesheetPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.studio
            .update(cx, |studio, studio_cx| studio.render_timeline(studio_cx).into_any_element())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("replicant_svg_anim_{label}_{nonce}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_clip(dir: &Path, file_name: &str, id: u32, name: &str) {
        let clip = SvgAnimClip::new(ClipId::new(id), name, 1.0, 24);
        fs::write(dir.join(file_name), clip.to_ron_string().unwrap()).unwrap();
    }

    #[test]
    fn load_sibling_clips_ignores_other_rigs_namespaced_clips() {
        let dir = make_temp_dir("ignore_other_rig");
        write_clip(&dir, "svg_a.idle.svganim.ron", 1, "Idle");

        let mut session_no_legacy = SvgAnimEditorSession::new(SvgRigAsset::new("svg_b", ""), None);
        load_sibling_clips(&dir, "svg_b", false, &mut session_no_legacy);
        assert!(session_no_legacy.clips.is_empty());

        let mut session_with_legacy =
            SvgAnimEditorSession::new(SvgRigAsset::new("svg_b", ""), None);
        load_sibling_clips(&dir, "svg_b", true, &mut session_with_legacy);
        assert!(session_with_legacy.clips.is_empty());

        let mut session_owner = SvgAnimEditorSession::new(SvgRigAsset::new("svg_a", ""), None);
        load_sibling_clips(&dir, "svg_a", false, &mut session_owner);
        assert_eq!(session_owner.clips.len(), 1);
        assert_eq!(session_owner.clips.values().next().unwrap().name, "Idle");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_sibling_clips_legacy_fallback_respects_flag_and_preference() {
        let dir = make_temp_dir("legacy_fallback");
        write_clip(&dir, "walk.svganim.ron", 1, "Walk");
        write_clip(&dir, "svg_a.idle.svganim.ron", 2, "Idle");

        // Without legacy fallback (e.g., SVG with no .svgrig.ron), ignore legacy clip too.
        let mut session_unrigged = SvgAnimEditorSession::new(SvgRigAsset::new("svg_b", ""), None);
        load_sibling_clips(&dir, "svg_b", false, &mut session_unrigged);
        assert!(session_unrigged.clips.is_empty());

        // With legacy fallback and no namespaced clips for svg_b, load only un-namespaced legacy clip.
        let mut session_rigged = SvgAnimEditorSession::new(SvgRigAsset::new("svg_b", ""), None);
        load_sibling_clips(&dir, "svg_b", true, &mut session_rigged);
        assert_eq!(session_rigged.clips.len(), 1);
        assert_eq!(session_rigged.clips.values().next().unwrap().name, "Walk");

        // When namespaced clips exist for svg_a, prefer them over legacy clip.
        let mut session_owner = SvgAnimEditorSession::new(SvgRigAsset::new("svg_a", ""), None);
        load_sibling_clips(&dir, "svg_a", true, &mut session_owner);
        assert_eq!(session_owner.clips.len(), 1);
        assert_eq!(session_owner.clips.values().next().unwrap().name, "Idle");

        let _ = fs::remove_dir_all(&dir);
    }
}
