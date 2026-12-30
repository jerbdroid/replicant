//! Authoring session state, Setup vs. Animate isolation, Auto-Key, visual
//! timeline variant bars, Binding Health, and Undo/Redo commands for 2D SVG animation.

use std::collections::{HashMap, HashSet};

use glam::Vec2;
use replicant_svg::SvgDocument;
use replicant_svg_anim::{
    ClipId, ComponentId, Interpolation, LayerBlendMode, PreviewOutput, RigBindingDiagnostic,
    RotationMode, SkinId, SlotId, SvgAnimClip, SvgAnimEvent, SvgAnimLayer, SvgAnimTrack,
    SvgKeyframe, SvgNodeBinding, SvgPoseEvaluator, SvgRigAsset, SvgRigRuntimeState, SvgTrackData,
    SvgTrackTarget, Transform2D, VariantId, apply_pose_to_runtime_state,
};

/// Active authoring mode (Setup edits rig only; Animate edits clips only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SvgAnimEditorMode {
    #[default]
    Setup,
    Animate,
}

/// Active viewport manipulation tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SvgAnimTool {
    #[default]
    Select,
    Move,
    Rotate,
    Scale,
    /// Reposition node-local pivot without moving artwork (Setup Mode).
    Pivot,
}

/// Timeline display mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TimelineViewMode {
    #[default]
    Dopesheet,
    CurveEditor,
}

/// Visual span rendered for a slot's active variant across the timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct VariantBarSpan {
    pub start_time: f32,
    pub end_time: f32,
    pub variant_id: Option<VariantId>,
    pub label: String,
}

/// Summary of SVG ID binding health displayed in the Inspector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingHealthSummary {
    pub total_components: usize,
    pub bound_components: usize,
    pub diagnostics: Vec<RigBindingDiagnostic>,
}

impl BindingHealthSummary {
    #[inline]
    #[must_use]
    pub fn is_healthy(&self) -> bool {
        self.total_components == self.bound_components && self.diagnostics.is_empty()
    }
}

/// Reversible authoring command for `.svgrig.ron` and `.svganim.ron` state.
#[derive(Debug, Clone)]
pub enum SvgAnimCommand {
    /// Setup Mode: move a component's node-local pivot.
    SetComponentPivot {
        component: ComponentId,
        old_pivot: Vec2,
        new_pivot: Vec2,
    },
    /// Binding Health one-click rebind: modifies ONLY `SvgRigComponent::binding`,
    /// preserving all `ComponentId`-keyed animation tracks.
    RebindComponent {
        component: ComponentId,
        old_binding: SvgNodeBinding,
        new_binding: SvgNodeBinding,
    },
    /// Presentation-only label rename.
    RenameComponentLabel {
        component: ComponentId,
        old_label: String,
        new_label: String,
    },
    /// Setup Mode: toggle a component's default visibility.
    SetComponentDefaultVisible {
        component: ComponentId,
        old_visible: bool,
        new_visible: bool,
    },
    /// Animate Mode: snapshot-based reversible clip edit (keyframes, Bezier handles, events).
    ModifyClip {
        clip_id: ClipId,
        description: String,
        before: SvgAnimClip,
        after: SvgAnimClip,
    },
}

impl SvgAnimCommand {
    #[must_use]
    pub fn description(&self) -> &str {
        match self {
            Self::SetComponentPivot { .. } => "Move Component Pivot",
            Self::RebindComponent { .. } => "Rebind SVG Component",
            Self::RenameComponentLabel { .. } => "Rename Component Label",
            Self::SetComponentDefaultVisible { .. } => "Toggle Default Visibility",
            Self::ModifyClip { description, .. } => description.as_str(),
        }
    }

    fn apply(&self, rig: &mut SvgRigAsset, clips: &mut HashMap<ClipId, SvgAnimClip>) {
        match self {
            Self::SetComponentPivot {
                component,
                new_pivot,
                ..
            } => {
                if let Some(c) = rig.components.iter_mut().find(|c| c.id == *component) {
                    c.pivot = *new_pivot;
                }
            }
            Self::RebindComponent {
                component,
                new_binding,
                ..
            } => {
                if let Some(c) = rig.components.iter_mut().find(|c| c.id == *component) {
                    c.binding = new_binding.clone();
                }
            }
            Self::RenameComponentLabel {
                component,
                new_label,
                ..
            } => {
                if let Some(c) = rig.components.iter_mut().find(|c| c.id == *component) {
                    c.label = new_label.clone();
                }
            }
            Self::SetComponentDefaultVisible {
                component,
                new_visible,
                ..
            } => {
                if let Some(c) = rig.components.iter_mut().find(|c| c.id == *component) {
                    c.default_visible = *new_visible;
                }
            }
            Self::ModifyClip { clip_id, after, .. } => {
                clips.insert(*clip_id, after.clone());
            }
        }
    }

    fn undo(&self, rig: &mut SvgRigAsset, clips: &mut HashMap<ClipId, SvgAnimClip>) {
        match self {
            Self::SetComponentPivot {
                component,
                old_pivot,
                ..
            } => {
                if let Some(c) = rig.components.iter_mut().find(|c| c.id == *component) {
                    c.pivot = *old_pivot;
                }
            }
            Self::RebindComponent {
                component,
                old_binding,
                ..
            } => {
                if let Some(c) = rig.components.iter_mut().find(|c| c.id == *component) {
                    c.binding = old_binding.clone();
                }
            }
            Self::RenameComponentLabel {
                component,
                old_label,
                ..
            } => {
                if let Some(c) = rig.components.iter_mut().find(|c| c.id == *component) {
                    c.label = old_label.clone();
                }
            }
            Self::SetComponentDefaultVisible {
                component,
                old_visible,
                ..
            } => {
                if let Some(c) = rig.components.iter_mut().find(|c| c.id == *component) {
                    c.default_visible = *old_visible;
                }
            }
            Self::ModifyClip {
                clip_id, before, ..
            } => {
                clips.insert(*clip_id, before.clone());
            }
        }
    }
}

/// Bounded Undo/Redo stack for SVG rigging and animation edits.
#[derive(Debug, Clone)]
pub struct SvgAnimUndoStack {
    undo: Vec<SvgAnimCommand>,
    redo: Vec<SvgAnimCommand>,
    max_depth: usize,
    dirty: bool,
}

impl Default for SvgAnimUndoStack {
    fn default() -> Self {
        Self::new(200)
    }
}

impl SvgAnimUndoStack {
    #[must_use]
    pub fn new(max_depth: usize) -> Self {
        Self {
            undo: Vec::new(),
            redo: Vec::new(),
            max_depth: max_depth.max(1),
            dirty: false,
        }
    }

    #[inline]
    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    #[inline]
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn execute(
        &mut self,
        cmd: SvgAnimCommand,
        rig: &mut SvgRigAsset,
        clips: &mut HashMap<ClipId, SvgAnimClip>,
    ) {
        cmd.apply(rig, clips);
        self.redo.clear();
        if self.undo.len() >= self.max_depth {
            self.undo.remove(0);
        }
        self.undo.push(cmd);
        self.dirty = true;
    }

    pub fn undo(
        &mut self,
        rig: &mut SvgRigAsset,
        clips: &mut HashMap<ClipId, SvgAnimClip>,
    ) -> Option<String> {
        let cmd = self.undo.pop()?;
        let desc = cmd.description().to_string();
        cmd.undo(rig, clips);
        self.redo.push(cmd);
        self.dirty = true;
        Some(desc)
    }

    pub fn redo(
        &mut self,
        rig: &mut SvgRigAsset,
        clips: &mut HashMap<ClipId, SvgAnimClip>,
    ) -> Option<String> {
        let cmd = self.redo.pop()?;
        let desc = cmd.description().to_string();
        cmd.apply(rig, clips);
        self.undo.push(cmd);
        self.dirty = true;
        Some(desc)
    }
}

/// Complete authoring session state for the 2D SVG Animation Studio.
#[derive(Debug, Clone)]
pub struct SvgAnimEditorSession {
    pub rig: SvgRigAsset,
    pub doc: Option<SvgDocument>,
    pub svg_generation: u64,
    pub clips: HashMap<ClipId, SvgAnimClip>,
    pub active_clip: Option<ClipId>,
    pub mode: SvgAnimEditorMode,
    pub tool: SvgAnimTool,
    pub timeline_mode: TimelineViewMode,
    pub auto_key: bool,
    pub playhead: f32,
    pub playing: bool,
    pub looping: bool,
    pub active_skin: Option<SkinId>,
    pub selected_component: Option<ComponentId>,
    pub locked_components: HashSet<ComponentId>,
    pub solo_components: Vec<ComponentId>,
    pub active_only_filter: bool,
    pub search_query: String,
    /// Transient unkeyed transform previews when `AnimateMode` has `auto_key == false`.
    pub unkeyed_transforms: HashMap<ComponentId, Transform2D>,
    pub undo: SvgAnimUndoStack,
}

impl SvgAnimEditorSession {
    #[must_use]
    pub fn new(rig: SvgRigAsset, doc: Option<SvgDocument>) -> Self {
        let selected_component = rig.components.first().map(|c| c.id);
        let active_skin = rig.skins.first().map(|s| s.id);
        Self {
            rig,
            doc,
            svg_generation: 1,
            clips: HashMap::new(),
            active_clip: None,
            mode: SvgAnimEditorMode::Setup,
            tool: SvgAnimTool::Select,
            timeline_mode: TimelineViewMode::Dopesheet,
            auto_key: true,
            playhead: 0.0,
            playing: false,
            looping: true,
            active_skin,
            selected_component,
            locked_components: HashSet::new(),
            solo_components: Vec::new(),
            active_only_filter: false,
            search_query: String::new(),
            unkeyed_transforms: HashMap::new(),
            undo: SvgAnimUndoStack::default(),
        }
    }

    /// Creates a new session directly from a parsed [`SvgDocument`] via auto-discovery.
    #[must_use]
    pub fn from_svg_document(
        name: impl Into<String>,
        primary_svg: impl Into<String>,
        doc: SvgDocument,
    ) -> Self {
        let rig = SvgRigAsset::from_svg_document(name, primary_svg, &doc);
        Self::new(rig, Some(doc))
    }

    /// Registers an animation clip and selects it if none is active.
    pub fn add_clip(&mut self, clip: SvgAnimClip) {
        let id = clip.id;
        self.clips.insert(id, clip);
        if self.active_clip.is_none() {
            self.active_clip = Some(id);
        }
    }

    /// Hot-reloads the underlying [`SvgDocument`] at `new_generation` while preserving
    /// playhead, active clip, skin, selection, and undo history.
    pub fn hot_reload_document(&mut self, doc: SvgDocument, new_generation: u64) {
        self.doc = Some(doc);
        self.svg_generation = new_generation.max(self.svg_generation.saturating_add(1));
    }

    /// Switches between Setup Mode and Animate Mode (clears transient unkeyed edits).
    pub fn set_mode(&mut self, mode: SvgAnimEditorMode) {
        if self.mode != mode {
            self.mode = mode;
            self.unkeyed_transforms.clear();
            if mode == SvgAnimEditorMode::Animate && self.tool == SvgAnimTool::Pivot {
                self.tool = SvgAnimTool::Select;
            }
        }
    }

    /// Scrubs the playhead to `time` seconds and clears transient unkeyed preview overrides.
    pub fn scrub(&mut self, time: f32) {
        let max_t = self
            .active_clip
            .and_then(|id| self.clips.get(&id))
            .map_or(0.0, |c| c.duration);
        self.playhead = if max_t > 0.0 {
            time.clamp(0.0, max_t)
        } else {
            0.0
        };
        self.unkeyed_transforms.clear();
    }

    /// Setup Mode: repositions a component's node-local pivot (undoable, rejected in Animate Mode).
    pub fn set_component_pivot(&mut self, comp_id: ComponentId, new_pivot: Vec2) -> bool {
        if self.mode != SvgAnimEditorMode::Setup {
            return false;
        }
        let Some(old_pivot) = self.rig.component(comp_id).map(|c| c.pivot) else {
            return false;
        };
        self.undo.execute(
            SvgAnimCommand::SetComponentPivot {
                component: comp_id,
                old_pivot,
                new_pivot,
            },
            &mut self.rig,
            &mut self.clips,
        );
        true
    }

    /// Binding Health one-click rebind: updates ONLY `SvgRigComponent::binding`,
    /// preserving all `ComponentId`-keyed animation clips and tracks.
    pub fn rebind_component(&mut self, comp_id: ComponentId, new_svg_id: impl Into<String>) -> bool {
        let Some(old_binding) = self.rig.component(comp_id).map(|c| c.binding.clone()) else {
            return false;
        };
        let new_binding = SvgNodeBinding::BySvgId(new_svg_id.into());
        self.undo.execute(
            SvgAnimCommand::RebindComponent {
                component: comp_id,
                old_binding,
                new_binding,
            },
            &mut self.rig,
            &mut self.clips,
        );
        true
    }

    /// Animate Mode: edits a component's transform.
    /// - With `auto_key == true`: records an undoable keyframe at `self.playhead`.
    /// - With `auto_key == false`: stores in `unkeyed_transforms` (commit via [`Self::key_selected`]).
    /// - In `SetupMode`: ignored so Setup Mode never mutates clip data.
    pub fn edit_component_transform(&mut self, comp_id: ComponentId, tf: Transform2D) -> bool {
        if self.mode != SvgAnimEditorMode::Animate {
            return false;
        }
        if self.auto_key {
            self.upsert_transform_keyframe(comp_id, self.playhead, tf)
        } else {
            self.unkeyed_transforms.insert(comp_id, tf);
            true
        }
    }

    /// Commits any pending unkeyed transform on `selected_component` as a keyframe (`K` shortcut).
    pub fn key_selected(&mut self) -> bool {
        if self.mode != SvgAnimEditorMode::Animate {
            return false;
        }
        let Some(comp_id) = self.selected_component else {
            return false;
        };
        let tf = self
            .unkeyed_transforms
            .remove(&comp_id)
            .unwrap_or(Transform2D::IDENTITY);
        self.upsert_transform_keyframe(comp_id, self.playhead, tf)
    }

    /// Inserts or updates Translation/Rotation/Scale keyframes at `time` in the active clip.
    pub fn upsert_transform_keyframe(
        &mut self,
        comp_id: ComponentId,
        time: f32,
        tf: Transform2D,
    ) -> bool {
        let Some(clip_id) = self.active_clip else {
            return false;
        };
        let Some(before) = self.clips.get(&clip_id).cloned() else {
            return false;
        };
        let mut after = before.clone();
        upsert_vec2_key(
            &mut after,
            SvgTrackTarget::Component(comp_id),
            true,
            time,
            tf.translation,
        );
        upsert_rotation_key(&mut after, comp_id, time, tf.rotation);
        upsert_vec2_key(
            &mut after,
            SvgTrackTarget::Component(comp_id),
            false,
            time,
            tf.scale,
        );
        after.sort_all();

        self.undo.execute(
            SvgAnimCommand::ModifyClip {
                clip_id,
                description: "Key Component Transform".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        true
    }

    /// Sets a stepped `SlotVariant` keyframe at `self.playhead` (Animate Mode) or updates
    /// the slot's default variant (Setup Mode).
    pub fn set_slot_variant(&mut self, slot_id: SlotId, variant: Option<VariantId>) -> bool {
        match self.mode {
            SvgAnimEditorMode::Setup => {
                if let Some(slot) = self.rig.slots.iter_mut().find(|s| s.id == slot_id) {
                    slot.default_variant = variant;
                    true
                } else {
                    false
                }
            }
            SvgAnimEditorMode::Animate => {
                let Some(clip_id) = self.active_clip else {
                    return false;
                };
                let Some(before) = self.clips.get(&clip_id).cloned() else {
                    return false;
                };
                let mut after = before.clone();
                upsert_slot_key(&mut after, slot_id, self.playhead, variant);
                after.sort_all();

                self.undo.execute(
                    SvgAnimCommand::ModifyClip {
                        clip_id,
                        description: "Key Slot Variant".into(),
                        before,
                        after,
                    },
                    &mut self.rig,
                    &mut self.clips,
                );
                true
            }
        }
    }

    /// Adds an event marker at `self.playhead` in the active clip.
    pub fn add_event_marker(&mut self, event: SvgAnimEvent) -> bool {
        let Some(clip_id) = self.active_clip else {
            return false;
        };
        let Some(before) = self.clips.get(&clip_id).cloned() else {
            return false;
        };
        let mut after = before.clone();
        after.events.push(event);
        after.sort_all();
        self.undo.execute(
            SvgAnimCommand::ModifyClip {
                clip_id,
                description: "Add Event Marker".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        true
    }

    /// Toggles a component's default visibility (undoable in Setup Mode; keys visibility in Animate Mode).
    pub fn toggle_component_visible(&mut self, comp_id: ComponentId) -> bool {
        let Some(cur_vis) = self.rig.component(comp_id).map(|c| c.default_visible) else {
            return false;
        };
        let next_vis = !cur_vis;
        self.undo.execute(
            SvgAnimCommand::SetComponentDefaultVisible {
                component: comp_id,
                old_visible: cur_vis,
                new_visible: next_vis,
            },
            &mut self.rig,
            &mut self.clips,
        );
        true
    }

    /// Toggles non-destructive Solo isolation for `comp_id`.
    pub fn toggle_solo(&mut self, comp_id: ComponentId) {
        if let Some(pos) = self.solo_components.iter().position(|&c| c == comp_id) {
            self.solo_components.remove(pos);
        } else {
            self.solo_components.push(comp_id);
        }
    }

    /// Toggles lock state for `comp_id` (locked components cannot be picked in viewport).
    pub fn toggle_lock(&mut self, comp_id: ComponentId) {
        if !self.locked_components.remove(&comp_id) {
            self.locked_components.insert(comp_id);
        }
    }

    /// Undoes the last rig or clip command.
    pub fn undo(&mut self) -> Option<String> {
        self.undo.undo(&mut self.rig, &mut self.clips)
    }

    /// Redoes the last undone rig or clip command.
    pub fn redo(&mut self) -> Option<String> {
        self.undo.redo(&mut self.rig, &mut self.clips)
    }

    /// Evaluates the current editor state through the unified headless runtime preview pipeline.
    #[must_use]
    pub fn evaluate_preview(&self) -> Option<PreviewOutput> {
        let doc = self.doc.as_ref()?;
        let mut layers = Vec::new();
        if self.mode == SvgAnimEditorMode::Animate
            && let Some(clip_id) = self.active_clip
        {
            let mut base = SvgAnimLayer::new("Base", LayerBlendMode::Override);
            base.play(clip_id, self.looping);
            if let Some(ref mut pb) = base.playback {
                pb.time = self.playhead;
                pb.prev_time = self.playhead;
                pb.playing = false;
            }
            layers.push(base);
        }

        let mut evaluator = SvgPoseEvaluator::new(&self.rig);
        let mut pose = evaluator
            .evaluate(
                &self.rig,
                &mut layers,
                |id| self.clips.get(&id),
                0.0,
                false,
                &[],
            )
            .clone();

        // Overlay transient unkeyed preview transforms BEFORE resolving outputs so
        // live canvas dragging works smoothly even when Auto-Key is OFF.
        for (&cid, &tf) in &self.unkeyed_transforms {
            if let Some(c_idx) = self.rig.component_index(cid)
                && let Some(cp) = pose.components.get_mut(c_idx)
            {
                cp.transform = tf;
            }
        }

        let mut state = SvgRigRuntimeState::new(&self.rig);
        state.sync_svg_generation(&self.rig, doc, self.svg_generation);
        state.apply_skin(&self.rig, self.active_skin);
        if !self.solo_components.is_empty() {
            state.set_editor_solo(&self.rig, &self.solo_components);
        }
        apply_pose_to_runtime_state(&self.rig, &pose, &mut state);

        let outputs = state.resolve_to_outputs(&self.rig).to_vec();
        let diagnostics = state.binding_diagnostics().to_vec();

        Some(PreviewOutput {
            pose,
            outputs,
            diagnostics,
            events: evaluator.fired_events().to_vec(),
        })
    }

    /// Computes binding health summary against the loaded [`SvgDocument`].
    #[must_use]
    pub fn binding_health(&self) -> BindingHealthSummary {
        let total_components = self.rig.components.len();
        let Some(preview) = self.evaluate_preview() else {
            return BindingHealthSummary {
                total_components,
                bound_components: 0,
                diagnostics: Vec::new(),
            };
        };
        let bound_components = preview.outputs.len();
        BindingHealthSummary {
            total_components,
            bound_components,
            diagnostics: preview.diagnostics,
        }
    }

    /// Returns all unique non-empty SVG element IDs in the loaded document (for one-click rebind).
    #[must_use]
    pub fn available_svg_ids(&self) -> Vec<String> {
        let Some(ref doc) = self.doc else {
            return Vec::new();
        };
        let mut ids: Vec<String> = doc
            .nodes
            .iter()
            .filter_map(|n| n.id.as_ref().filter(|s| !s.is_empty()).cloned())
            .collect();
        ids.sort();
        ids.dedup();
        ids
    }

    /// Computes visual colored variant bar spans for `slot_id` in the active clip.
    #[must_use]
    pub fn compute_slot_variant_bars(&self, slot_id: SlotId) -> Vec<VariantBarSpan> {
        let Some(slot) = self.rig.slot(slot_id) else {
            return Vec::new();
        };
        let Some(clip) = self.active_clip.and_then(|id| self.clips.get(&id)) else {
            return Vec::new();
        };
        let duration = clip.duration.max(0.0);

        let keys = clip.tracks.iter().find_map(|t| {
            if t.target == SvgTrackTarget::Slot(slot_id)
                && let SvgTrackData::SlotVariant(ref k) = t.data
            {
                Some(k.as_slice())
            } else {
                None
            }
        });

        let Some(keys) = keys else {
            let label = slot
                .default_variant
                .and_then(|vid| slot.variant(vid))
                .map_or_else(|| "None".to_string(), |v| v.name.clone());
            return vec![VariantBarSpan {
                start_time: 0.0,
                end_time: duration,
                variant_id: slot.default_variant,
                label,
            }];
        };

        let mut spans = Vec::with_capacity(keys.len());
        for (i, k) in keys.iter().enumerate() {
            let start = k.time.clamp(0.0, duration);
            let end = keys
                .get(i + 1)
                .map_or(duration, |next| next.time.clamp(start, duration));
            let label = k
                .value
                .and_then(|vid| slot.variant(vid))
                .map_or_else(|| "None".to_string(), |v| v.name.clone());
            spans.push(VariantBarSpan {
                start_time: start,
                end_time: end,
                variant_id: k.value,
                label,
            });
        }
        spans
    }

    /// Generates strongly-typed Rust/Wasm constants for `replicant_script_sdk` ("Copy Script IDs").
    #[must_use]
    pub fn generate_script_constants_rust(&self) -> String {
        let mut out = String::new();
        out.push_str("// Generated by Replicant 2D SVG Animation Studio\n");
        for comp in &self.rig.components {
            out.push_str(&format!(
                "pub const COMP_{}: u32 = {};\n",
                sanitize_const_ident(&comp.label),
                comp.id.raw()
            ));
        }
        for slot in &self.rig.slots {
            out.push_str(&format!(
                "pub const SLOT_{}: u32 = {};\n",
                sanitize_const_ident(&slot.name),
                slot.id.raw()
            ));
            for var in &slot.variants {
                out.push_str(&format!(
                    "pub const VARIANT_{}_{}: u32 = {};\n",
                    sanitize_const_ident(&slot.name),
                    sanitize_const_ident(&var.name),
                    var.id.raw()
                ));
            }
        }
        for skin in &self.rig.skins {
            out.push_str(&format!(
                "pub const SKIN_{}: u32 = {};\n",
                sanitize_const_ident(&skin.name),
                skin.id.raw()
            ));
        }
        let mut clip_ids: Vec<ClipId> = self.clips.keys().copied().collect();
        clip_ids.sort();
        for cid in clip_ids {
            if let Some(clip) = self.clips.get(&cid) {
                out.push_str(&format!(
                    "pub const CLIP_{}: u32 = {};\n",
                    sanitize_const_ident(&clip.name),
                    clip.id.raw()
                ));
            }
        }
        out
    }
}

fn sanitize_const_ident(raw: &str) -> String {
    let mut s = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            s.push(ch.to_ascii_uppercase());
        } else {
            s.push('_');
        }
    }
    if s.is_empty() || s.as_bytes()[0].is_ascii_digit() {
        s.insert(0, '_');
    }
    s
}

fn upsert_vec2_key(
    clip: &mut SvgAnimClip,
    target: SvgTrackTarget,
    is_translation: bool,
    time: f32,
    val: Vec2,
) {
    let existing = clip.tracks.iter_mut().find(|t| {
        t.target == target
            && matches!(
                (&t.data, is_translation),
                (SvgTrackData::Translation(_), true) | (SvgTrackData::Scale(_), false)
            )
    });
    let keys = if let Some(track) = existing {
        match &mut track.data {
            SvgTrackData::Translation(k) | SvgTrackData::Scale(k) => k,
            _ => unreachable!(),
        }
    } else {
        let data = if is_translation {
            SvgTrackData::Translation(Vec::new())
        } else {
            SvgTrackData::Scale(Vec::new())
        };
        clip.tracks.push(SvgAnimTrack { target, data });
        match &mut clip.tracks.last_mut().expect("pushed").data {
            SvgTrackData::Translation(k) | SvgTrackData::Scale(k) => k,
            _ => unreachable!(),
        }
    };

    if let Some(k) = keys.iter_mut().find(|k| (k.time - time).abs() <= 1e-4) {
        k.value = val;
    } else {
        keys.push(SvgKeyframe::new(time, val, Interpolation::Linear));
    }
}

fn upsert_rotation_key(clip: &mut SvgAnimClip, comp_id: ComponentId, time: f32, angle: f32) {
    let target = SvgTrackTarget::Component(comp_id);
    let existing = clip
        .tracks
        .iter_mut()
        .find(|t| t.target == target && matches!(t.data, SvgTrackData::Rotation { .. }));
    let keys = if let Some(track) = existing {
        match &mut track.data {
            SvgTrackData::Rotation { keys, .. } => keys,
            _ => unreachable!(),
        }
    } else {
        clip.tracks.push(SvgAnimTrack {
            target,
            data: SvgTrackData::Rotation {
                mode: RotationMode::ShortestArc,
                keys: Vec::new(),
            },
        });
        match &mut clip.tracks.last_mut().expect("pushed").data {
            SvgTrackData::Rotation { keys, .. } => keys,
            _ => unreachable!(),
        }
    };

    if let Some(k) = keys.iter_mut().find(|k| (k.time - time).abs() <= 1e-4) {
        k.value = angle;
    } else {
        keys.push(SvgKeyframe::new(time, angle, Interpolation::Linear));
    }
}

fn upsert_slot_key(
    clip: &mut SvgAnimClip,
    slot_id: SlotId,
    time: f32,
    variant: Option<VariantId>,
) {
    let target = SvgTrackTarget::Slot(slot_id);
    let existing = clip
        .tracks
        .iter_mut()
        .find(|t| t.target == target && matches!(t.data, SvgTrackData::SlotVariant(_)));
    let keys = if let Some(track) = existing {
        match &mut track.data {
            SvgTrackData::SlotVariant(k) => k,
            _ => unreachable!(),
        }
    } else {
        clip.tracks.push(SvgAnimTrack {
            target,
            data: SvgTrackData::SlotVariant(Vec::new()),
        });
        match &mut clip.tracks.last_mut().expect("pushed").data {
            SvgTrackData::SlotVariant(k) => k,
            _ => unreachable!(),
        }
    };

    if let Some(k) = keys.iter_mut().find(|k| (k.time - time).abs() <= 1e-4) {
        k.value = variant;
    } else {
        keys.push(SvgKeyframe::stepped(time, variant));
    }
}
