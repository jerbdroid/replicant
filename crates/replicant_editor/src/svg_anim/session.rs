//! Authoring session state, Setup vs. Animate isolation, Auto-Key, visual
//! timeline variant bars, Binding Health, and Undo/Redo commands for 2D SVG animation.

use std::collections::{HashMap, HashSet};

use glam::Vec2;
use replicant_svg::SvgDocument;
use replicant_svg_anim::{
    ClipId, ComponentId, EventKind, Interpolation, LayerBlendMode, PreviewOutput,
    RigBindingDiagnostic, RotationMode, SkinId, SlotId, SocketId, SvgAnimClip, SvgAnimEvent,
    SvgAnimLayer, SvgAnimTrack, SvgKeyframe, SvgNodeBinding, SvgPoseEvaluator, SvgRigAsset,
    SvgRigRuntimeState, SvgSkin, SvgSocket, SvgTrackData, SvgTrackTarget, Transform2D, VariantId,
    apply_pose_to_runtime_state,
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
        self.total_components == self.bound_components
            && !self.diagnostics.iter().any(RigBindingDiagnostic::is_error)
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
    /// Setup Mode: change a component's rig hierarchy parent.
    ReparentComponent {
        component: ComponentId,
        old_parent: Option<ComponentId>,
        new_parent: Option<ComponentId>,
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
    /// Add a new clip to the session.
    AddClip { clip: SvgAnimClip },
    /// Remove a clip from the session.
    RemoveClip { clip: SvgAnimClip },
    /// Snapshot-based reversible skin list edit (create, rename, delete).
    ModifySkins {
        description: String,
        before: Vec<SvgSkin>,
        after: Vec<SvgSkin>,
    },
    /// Snapshot-based reversible whole-rig edit (remove/prune missing components, reimport from SVG).
    ModifyRig {
        description: String,
        before: SvgRigAsset,
        after: SvgRigAsset,
    },
}

impl SvgAnimCommand {
    #[must_use]
    pub fn description(&self) -> &str {
        match self {
            Self::SetComponentPivot { .. } => "Move Component Pivot",
            Self::RebindComponent { .. } => "Rebind SVG Component",
            Self::RenameComponentLabel { .. } => "Rename Component Label",
            Self::ReparentComponent { .. } => "Reparent Component",
            Self::SetComponentDefaultVisible { .. } => "Toggle Default Visibility",
            Self::ModifyClip { description, .. }
            | Self::ModifySkins { description, .. }
            | Self::ModifyRig { description, .. } => description.as_str(),
            Self::AddClip { .. } => "Create Animation Clip",
            Self::RemoveClip { .. } => "Delete Animation Clip",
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
            Self::ReparentComponent {
                component,
                new_parent,
                ..
            } => {
                if let Some(c) = rig.components.iter_mut().find(|c| c.id == *component) {
                    c.parent = *new_parent;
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
            Self::AddClip { clip } => {
                clips.insert(clip.id, clip.clone());
            }
            Self::RemoveClip { clip } => {
                clips.remove(&clip.id);
            }
            Self::ModifySkins { after, .. } => {
                rig.skins = after.clone();
            }
            Self::ModifyRig { after, .. } => {
                *rig = after.clone();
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
            Self::ReparentComponent {
                component,
                old_parent,
                ..
            } => {
                if let Some(c) = rig.components.iter_mut().find(|c| c.id == *component) {
                    c.parent = *old_parent;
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
            Self::AddClip { clip } => {
                clips.remove(&clip.id);
            }
            Self::RemoveClip { clip } => {
                clips.insert(clip.id, clip.clone());
            }
            Self::ModifySkins { before, .. } => {
                rig.skins = before.clone();
            }
            Self::ModifyRig { before, .. } => {
                *rig = before.clone();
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
    pub selected_socket: Option<SocketId>,
    pub locked_components: HashSet<ComponentId>,
    pub collapsed_components: HashSet<ComponentId>,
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
            selected_socket: None,
            locked_components: HashSet::new(),
            collapsed_components: HashSet::new(),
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
    /// playhead, active clip, skin, selection, user-renamed labels, and undo history,
    /// and syncing any newly added SVG nodes or newly populated SVG labels.
    ///
    /// Returns `(updated_labels, added_components)`.
    pub fn hot_reload_document(&mut self, doc: SvgDocument, new_generation: u64) -> (usize, usize) {
        let sync = self.rig.sync_from_svg_document(&doc);
        self.doc = Some(doc);
        self.svg_generation = new_generation.max(self.svg_generation.saturating_add(1));
        sync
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

    /// Renames a component's presentation-only display label (undoable, preserves
    /// `ComponentId` animation tracks and `SvgNodeBinding`).
    pub fn rename_component_label(
        &mut self,
        comp_id: ComponentId,
        new_label: impl Into<String>,
    ) -> bool {
        let trimmed = new_label.into().trim().to_string();
        if trimmed.is_empty() {
            return false;
        }
        let Some(old_label) = self.rig.component(comp_id).map(|c| c.label.clone()) else {
            return false;
        };
        if old_label == trimmed {
            return false;
        }
        self.undo.execute(
            SvgAnimCommand::RenameComponentLabel {
                component: comp_id,
                old_label,
                new_label: trimmed,
            },
            &mut self.rig,
            &mut self.clips,
        );
        true
    }

    /// Returns `true` if `child` can be reparented under `new_parent` (Setup Mode only,
    /// prevents self-parenting, cycles, and no-ops).
    #[must_use]
    pub fn can_reparent_component(
        &self,
        child: ComponentId,
        new_parent: Option<ComponentId>,
    ) -> bool {
        if self.mode != SvgAnimEditorMode::Setup {
            return false;
        }
        let Some(comp) = self.rig.component(child) else {
            return false;
        };
        if comp.parent == new_parent {
            return false;
        }
        if let Some(parent_id) = new_parent {
            if parent_id == child || self.rig.component(parent_id).is_none() {
                return false;
            }
            // Walk ancestor chain of `parent_id` to prevent cycles.
            let mut cur = Some(parent_id);
            let mut guard = 0usize;
            while let Some(anc) = cur {
                if anc == child {
                    return false;
                }
                guard += 1;
                if guard > self.rig.components.len() {
                    return false;
                }
                cur = self.rig.component(anc).and_then(|c| c.parent);
            }
        }
        true
    }

    /// Setup Mode: reparents `child` under `new_parent` (or `None` to unparent to root),
    /// rejecting invalid hierarchies and recording an undoable command.
    pub fn reparent_component(
        &mut self,
        child: ComponentId,
        new_parent: Option<ComponentId>,
    ) -> bool {
        if !self.can_reparent_component(child, new_parent) {
            return false;
        }
        let Some(old_parent) = self.rig.component(child).map(|c| c.parent) else {
            return false;
        };
        self.undo.execute(
            SvgAnimCommand::ReparentComponent {
                component: child,
                old_parent,
                new_parent,
            },
            &mut self.rig,
            &mut self.clips,
        );
        true
    }

    /// Removes a component from the rig (undoable), reparenting any surviving children
    /// to its parent and cleaning up slot/skin/socket references.
    pub fn remove_component(&mut self, comp_id: ComponentId) -> bool {
        let before = self.rig.clone();
        let mut after = before.clone();
        if !after.remove_component(comp_id) {
            return false;
        }
        self.undo.execute(
            SvgAnimCommand::ModifyRig {
                description: "Remove Component".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        if self.selected_component == Some(comp_id) {
            self.selected_component = self.rig.components.first().map(|c| c.id);
        }
        if let Some(sel_sock) = self.selected_socket
            && self.rig.socket(sel_sock).is_none()
        {
            self.selected_socket = self.rig.sockets.first().map(|s| s.id);
        }
        self.locked_components.remove(&comp_id);
        self.collapsed_components.remove(&comp_id);
        self.solo_components.retain(|&c| c != comp_id);
        self.unkeyed_transforms.remove(&comp_id);
        true
    }

    /// Removes all components whose `BySvgId` binding is missing from the loaded [`SvgDocument`]
    /// in a single undoable command. Returns the number of pruned components.
    pub fn prune_missing_components(&mut self) -> usize {
        let missing = self.missing_component_ids();
        if missing.is_empty() {
            return 0;
        }
        let before = self.rig.clone();
        let mut after = before.clone();
        let mut removed = 0usize;
        for cid in &missing {
            if after.remove_component(*cid) {
                removed += 1;
            }
        }
        if removed == 0 {
            return 0;
        }
        self.undo.execute(
            SvgAnimCommand::ModifyRig {
                description: format!("Prune {removed} Missing Component(s)"),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        if self
            .selected_component
            .is_some_and(|sel| missing.contains(&sel))
        {
            self.selected_component = self.rig.components.first().map(|c| c.id);
        }
        if let Some(sel_sock) = self.selected_socket
            && self.rig.socket(sel_sock).is_none()
        {
            self.selected_socket = self.rig.sockets.first().map(|s| s.id);
        }
        for cid in &missing {
            self.locked_components.remove(cid);
            self.collapsed_components.remove(cid);
            self.unkeyed_transforms.remove(cid);
        }
        self.solo_components.retain(|c| !missing.contains(c));
        removed
    }

    /// Setup Mode: rebuilds the rig from the currently loaded [`SvgDocument`] (undoable),
    /// resetting labels, components, slots, and hierarchy to match the SVG file cleanly.
    pub fn reimport_rig_from_svg(&mut self) -> bool {
        if self.mode != SvgAnimEditorMode::Setup {
            return false;
        }
        let Some(ref doc) = self.doc else {
            return false;
        };
        let before = self.rig.clone();
        let mut after = SvgRigAsset::from_svg_document(
            self.rig.name.clone(),
            self.rig.primary_svg.clone(),
            doc,
        );
        after.skins = self.rig.skins.clone();
        self.undo.execute(
            SvgAnimCommand::ModifyRig {
                description: "Reimport Rig from SVG".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        self.selected_component = self.rig.components.first().map(|c| c.id);
        self.locked_components.clear();
        self.collapsed_components.clear();
        self.solo_components.clear();
        self.unkeyed_transforms.clear();
        true
    }

    /// Returns the set of `ComponentId`s whose `BySvgId` binding is missing in the loaded SVG.
    #[must_use]
    pub fn missing_component_ids(&self) -> HashSet<ComponentId> {
        let Some(ref doc) = self.doc else {
            return HashSet::new();
        };
        self.rig
            .components
            .iter()
            .filter_map(|comp| {
                let SvgNodeBinding::BySvgId(ref svg_id) = comp.binding;
                doc.node_index(svg_id).is_none().then_some(comp.id)
            })
            .collect()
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

    /// Toggles collapsed state for a parent component in the outliner.
    pub fn toggle_collapsed(&mut self, comp_id: ComponentId) {
        if !self.collapsed_components.remove(&comp_id) {
            self.collapsed_components.insert(comp_id);
        }
    }

    /// Returns `true` if any component lists `comp_id` as its organizational parent.
    #[must_use]
    pub fn component_has_children(&self, comp_id: ComponentId) -> bool {
        self.rig.components.iter().any(|c| c.parent == Some(comp_id))
    }

    /// Returns `true` if any ancestor of `comp_id` is currently collapsed in the outliner.
    #[must_use]
    pub fn is_hidden_by_collapsed_ancestor(&self, comp_id: ComponentId) -> bool {
        let mut cur = self.rig.component(comp_id).and_then(|c| c.parent);
        let mut guard = 0usize;
        while let Some(p_id) = cur {
            guard += 1;
            if guard > self.rig.components.len() {
                break;
            }
            if self.collapsed_components.contains(&p_id) {
                return true;
            }
            cur = self.rig.component(p_id).and_then(|c| c.parent);
        }
        false
    }

    /// Creates a new deterministic [`SvgSkin`] snapshotting current slot defaults and
    /// component visibilities, activates it, and records an undo entry.
    pub fn create_skin(&mut self, name: Option<String>) -> SkinId {
        let next_raw = self
            .rig
            .skins
            .iter()
            .map(|s| s.id.raw())
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let skin_id = SkinId::new(next_raw);
        let skin_name = name.unwrap_or_else(|| format!("Skin_{next_raw}"));

        let before = self.rig.skins.clone();
        let mut after = before.clone();
        after.push(SvgSkin {
            id: skin_id,
            name: skin_name,
            slot_selections: self
                .rig
                .slots
                .iter()
                .map(|s| (s.id, s.default_variant))
                .collect(),
            component_visibility: self
                .rig
                .components
                .iter()
                .map(|c| (c.id, c.default_visible))
                .collect(),
            component_tints: Vec::new(),
        });
        self.undo.execute(
            SvgAnimCommand::ModifySkins {
                description: "Create Skin".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        self.active_skin = Some(skin_id);
        skin_id
    }

    /// Deletes a skin by `skin_id` (undoable).
    pub fn delete_skin(&mut self, skin_id: SkinId) -> bool {
        if !self.rig.skins.iter().any(|s| s.id == skin_id) {
            return false;
        }
        let before = self.rig.skins.clone();
        let after: Vec<SvgSkin> = before.iter().filter(|s| s.id != skin_id).cloned().collect();
        self.undo.execute(
            SvgAnimCommand::ModifySkins {
                description: "Delete Skin".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        if self.active_skin == Some(skin_id) {
            self.active_skin = self.rig.skins.first().map(|s| s.id);
        }
        true
    }

    /// Creates a new attachment [`SvgSocket`] bound to `component` (undoable),
    /// initialized at the bound component's node-local `pivot` so it sits on the
    /// bone's artwork rather than at SVG viewBox origin `(0, 0)`.
    pub fn add_socket(
        &mut self,
        component: ComponentId,
        name: Option<String>,
    ) -> Option<SocketId> {
        let initial_pivot = self.rig.component(component)?.pivot;
        let next_raw = self
            .rig
            .sockets
            .iter()
            .map(|s| s.id.raw())
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let id = SocketId::new(next_raw);
        let socket_name = name
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("socket_{next_raw}"));
        let before = self.rig.clone();
        let mut after = before.clone();
        after.sockets.push(SvgSocket {
            id,
            name: socket_name,
            component,
            local_offset: Transform2D::from_translation(initial_pivot),
        });
        self.undo.execute(
            SvgAnimCommand::ModifyRig {
                description: "Add Socket".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        self.selected_socket = Some(id);
        Some(id)
    }

    /// Renames an existing [`SvgSocket`] (undoable).
    pub fn rename_socket(&mut self, socket_id: SocketId, new_name: impl Into<String>) -> bool {
        let trimmed = new_name.into().trim().to_string();
        if trimmed.is_empty() {
            return false;
        }
        let Some(existing) = self.rig.socket(socket_id) else {
            return false;
        };
        if existing.name == trimmed {
            return false;
        }
        let before = self.rig.clone();
        let mut after = before.clone();
        if let Some(s) = after.sockets.iter_mut().find(|s| s.id == socket_id) {
            s.name = trimmed;
        }
        self.undo.execute(
            SvgAnimCommand::ModifyRig {
                description: "Rename Socket".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        true
    }

    /// Deletes an [`SvgSocket`] by `socket_id` (undoable).
    pub fn delete_socket(&mut self, socket_id: SocketId) -> bool {
        if self.rig.socket(socket_id).is_none() {
            return false;
        }
        let before = self.rig.clone();
        let mut after = before.clone();
        after.sockets.retain(|s| s.id != socket_id);
        self.undo.execute(
            SvgAnimCommand::ModifyRig {
                description: "Delete Socket".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        if self.selected_socket == Some(socket_id) {
            self.selected_socket = self.rig.sockets.first().map(|s| s.id);
        }
        true
    }

    /// Rebinds an [`SvgSocket`] to a different rig bone/component (undoable),
    /// shifting `local_offset.translation` by `(new_pivot - old_pivot)` so the socket
    /// moves onto the newly bound bone while preserving any relative offset.
    pub fn set_socket_component(&mut self, socket_id: SocketId, component: ComponentId) -> bool {
        let Some(new_pivot) = self.rig.component(component).map(|c| c.pivot) else {
            return false;
        };
        let Some(existing) = self.rig.socket(socket_id) else {
            return false;
        };
        if existing.component == component {
            return false;
        }
        let old_pivot = self
            .rig
            .component(existing.component)
            .map_or(Vec2::ZERO, |c| c.pivot);
        let before = self.rig.clone();
        let mut after = before.clone();
        if let Some(s) = after.sockets.iter_mut().find(|s| s.id == socket_id) {
            s.component = component;
            s.local_offset.translation += new_pivot - old_pivot;
        }
        self.undo.execute(
            SvgAnimCommand::ModifyRig {
                description: "Rebind Socket Bone".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        true
    }

    /// Updates an [`SvgSocket`]'s local offset transform (undoable).
    pub fn set_socket_local_offset(&mut self, socket_id: SocketId, offset: Transform2D) -> bool {
        let Some(existing) = self.rig.socket(socket_id) else {
            return false;
        };
        if existing.local_offset == offset {
            return false;
        }
        let before = self.rig.clone();
        let mut after = before.clone();
        if let Some(s) = after.sockets.iter_mut().find(|s| s.id == socket_id) {
            s.local_offset = offset;
        }
        self.undo.execute(
            SvgAnimCommand::ModifyRig {
                description: "Edit Socket Offset".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        true
    }

    /// Commits an interactive rig edit (such as dragging a socket on the canvas) as a single
    /// undoable [`SvgAnimCommand::ModifyRig`] entry.
    pub fn commit_rig_snapshot(&mut self, description: impl Into<String>, before: SvgRigAsset) {
        if self.rig == before {
            return;
        }
        let after = self.rig.clone();
        self.undo.execute(
            SvgAnimCommand::ModifyRig {
                description: description.into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
    }

    /// Creates a new animation clip, activates it, and records an undo entry.
    pub fn create_new_clip(
        &mut self,
        name: Option<String>,
        duration: f32,
        sample_rate: u32,
    ) -> ClipId {
        let next_raw = self
            .clips
            .keys()
            .map(|id| id.raw())
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let clip_id = ClipId::new(next_raw);
        let clip_name = name.unwrap_or_else(|| format!("Clip_{next_raw}"));
        let clip = SvgAnimClip::new(clip_id, clip_name, duration, sample_rate);
        self.undo.execute(
            SvgAnimCommand::AddClip { clip },
            &mut self.rig,
            &mut self.clips,
        );
        self.active_clip = Some(clip_id);
        self.scrub(0.0);
        clip_id
    }

    /// Selects an existing clip by `clip_id` and clamps the playhead.
    pub fn select_clip(&mut self, clip_id: ClipId) -> bool {
        if !self.clips.contains_key(&clip_id) {
            return false;
        }
        self.active_clip = Some(clip_id);
        self.scrub(self.playhead);
        true
    }

    /// Deletes a clip by `clip_id` (undoable).
    pub fn delete_clip(&mut self, clip_id: ClipId) -> bool {
        let Some(clip) = self.clips.get(&clip_id).cloned() else {
            return false;
        };
        self.undo.execute(
            SvgAnimCommand::RemoveClip { clip },
            &mut self.rig,
            &mut self.clips,
        );
        if self.active_clip == Some(clip_id) {
            let mut ids: Vec<ClipId> = self.clips.keys().copied().collect();
            ids.sort();
            self.active_clip = ids.first().copied();
            self.scrub(0.0);
        }
        true
    }

    /// Renames a clip by `clip_id` (undoable).
    pub fn rename_clip(&mut self, clip_id: ClipId, new_name: impl Into<String>) -> bool {
        let trimmed = new_name.into().trim().to_string();
        if trimmed.is_empty() {
            return false;
        }
        let Some(before) = self.clips.get(&clip_id).cloned() else {
            return false;
        };
        if before.name == trimmed {
            return false;
        }
        let mut after = before.clone();
        after.name = trimmed;
        self.undo.execute(
            SvgAnimCommand::ModifyClip {
                clip_id,
                description: "Rename Clip".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        true
    }

    /// Sets the length of `clip_id` in discrete frames at its `sample_rate` (undoable).
    /// Clamps `frame_count` to at least `1` frame and clamps the playhead if active.
    pub fn set_clip_frame_count(&mut self, clip_id: ClipId, frame_count: u32) -> bool {
        let clamped_frames = frame_count.max(1);
        let Some(before) = self.clips.get(&clip_id).cloned() else {
            return false;
        };
        let fps = before.sample_rate.max(1) as f32;
        let new_duration = clamped_frames as f32 / fps;
        if (before.duration - new_duration).abs() <= 1e-5 {
            return false;
        }
        let mut after = before.clone();
        after.duration = new_duration;
        self.undo.execute(
            SvgAnimCommand::ModifyClip {
                clip_id,
                description: "Resize Clip Frames".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        if self.active_clip == Some(clip_id) && self.playhead > new_duration {
            self.scrub(new_duration);
        }
        true
    }

    /// Moves all keyframes on `comp_id` at `from_time` (within `1e-3`s) to `to_time` inside `clip`.
    /// If another key already exists at `to_time`, it is replaced by the moved key.
    /// Returns `true` if any keyframe was moved.
    pub fn move_component_keyframes_in_clip(
        clip: &mut SvgAnimClip,
        comp_id: ComponentId,
        from_time: f32,
        to_time: f32,
    ) -> bool {
        let mut moved = false;
        for track in &mut clip.tracks {
            if track.target != SvgTrackTarget::Component(comp_id) {
                continue;
            }
            match &mut track.data {
                SvgTrackData::Translation(keys) | SvgTrackData::Scale(keys) => {
                    moved |= move_key_vec(keys, from_time, to_time);
                }
                SvgTrackData::Rotation { keys, .. } | SvgTrackData::Opacity(keys) => {
                    moved |= move_key_vec(keys, from_time, to_time);
                }
                SvgTrackData::Tint(keys) => {
                    moved |= move_key_vec(keys, from_time, to_time);
                }
                SvgTrackData::Visibility(keys) => {
                    moved |= move_key_vec(keys, from_time, to_time);
                }
                SvgTrackData::SlotVariant(_) => {}
            }
        }
        moved
    }

    /// Commits a pre-captured `before` snapshot against the current state of `clip_id`
    /// as a single undoable command (used at the end of interactive marker drags).
    pub fn commit_clip_snapshot(
        &mut self,
        clip_id: ClipId,
        description: impl Into<String>,
        before: SvgAnimClip,
    ) -> bool {
        let Some(after) = self.clips.get(&clip_id).cloned() else {
            return false;
        };
        self.undo.execute(
            SvgAnimCommand::ModifyClip {
                clip_id,
                description: description.into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        true
    }

    /// Removes all animation tracks targeting `comp_id` from the active clip (undoable),
    /// without removing the component from the rig or SVG document.
    pub fn remove_component_tracks(&mut self, comp_id: ComponentId) -> bool {
        let Some(clip_id) = self.active_clip else {
            return false;
        };
        let Some(before) = self.clips.get(&clip_id).cloned() else {
            return false;
        };
        let mut after = before.clone();
        let prev_len = after.tracks.len();
        after
            .tracks
            .retain(|tr| tr.target != SvgTrackTarget::Component(comp_id));
        if after.tracks.len() == prev_len {
            return false;
        }
        self.undo.execute(
            SvgAnimCommand::ModifyClip {
                clip_id,
                description: "Remove Component Swimlane".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        self.unkeyed_transforms.remove(&comp_id);
        true
    }

    /// Removes all keyframes on `comp_id` at `self.playhead` (within `1e-3`s) in the active clip.
    pub fn delete_keyframe_at_playhead(&mut self, comp_id: ComponentId) -> bool {
        let Some(clip_id) = self.active_clip else {
            return false;
        };
        let Some(before) = self.clips.get(&clip_id).cloned() else {
            return false;
        };
        let t = self.playhead;
        let mut after = before.clone();
        let mut removed_any = false;
        for track in &mut after.tracks {
            if track.target != SvgTrackTarget::Component(comp_id) {
                continue;
            }
            match &mut track.data {
                SvgTrackData::Translation(k) | SvgTrackData::Scale(k) => {
                    let prev = k.len();
                    k.retain(|e| (e.time - t).abs() > 1e-3);
                    removed_any |= k.len() != prev;
                }
                SvgTrackData::Rotation { keys, .. } | SvgTrackData::Opacity(keys) => {
                    let prev = keys.len();
                    keys.retain(|e| (e.time - t).abs() > 1e-3);
                    removed_any |= keys.len() != prev;
                }
                SvgTrackData::Tint(k) => {
                    let prev = k.len();
                    k.retain(|e| (e.time - t).abs() > 1e-3);
                    removed_any |= k.len() != prev;
                }
                SvgTrackData::Visibility(k) => {
                    let prev = k.len();
                    k.retain(|e| (e.time - t).abs() > 1e-3);
                    removed_any |= k.len() != prev;
                }
                SvgTrackData::SlotVariant(_) => {}
            }
        }
        if !removed_any {
            return false;
        }
        // Drop empty tracks cleanly.
        after.tracks.retain(|tr| match &tr.data {
            SvgTrackData::Translation(k) | SvgTrackData::Scale(k) => !k.is_empty(),
            SvgTrackData::Rotation { keys, .. } | SvgTrackData::Opacity(keys) => !keys.is_empty(),
            SvgTrackData::Tint(k) => !k.is_empty(),
            SvgTrackData::Visibility(k) => !k.is_empty(),
            SvgTrackData::SlotVariant(k) => !k.is_empty(),
        });
        self.undo.execute(
            SvgAnimCommand::ModifyClip {
                clip_id,
                description: "Delete Keyframe".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        true
    }

    /// Returns the interpolation mode of the keyframe on `comp_id` at `self.playhead`, if any.
    #[must_use]
    pub fn keyframe_interpolation_at_playhead(&self, comp_id: ComponentId) -> Option<Interpolation> {
        let clip = self.active_clip.and_then(|id| self.clips.get(&id))?;
        let t = self.playhead;
        for track in &clip.tracks {
            if track.target != SvgTrackTarget::Component(comp_id) {
                continue;
            }
            let found = match &track.data {
                SvgTrackData::Translation(k) | SvgTrackData::Scale(k) => {
                    k.iter().find(|e| (e.time - t).abs() <= 1e-3).map(|e| e.interpolation)
                }
                SvgTrackData::Rotation { keys, .. } | SvgTrackData::Opacity(keys) => {
                    keys.iter().find(|e| (e.time - t).abs() <= 1e-3).map(|e| e.interpolation)
                }
                SvgTrackData::Tint(k) => {
                    k.iter().find(|e| (e.time - t).abs() <= 1e-3).map(|e| e.interpolation)
                }
                _ => None,
            };
            if found.is_some() {
                return found;
            }
        }
        None
    }

    /// Cycles the interpolation kind (`Linear` -> `Bezier` -> `Step` -> `Linear`) for all
    /// keyframes on `comp_id` at `self.playhead` (undoable).
    pub fn cycle_keyframe_interpolation_at_playhead(
        &mut self,
        comp_id: ComponentId,
    ) -> Option<Interpolation> {
        let cur = self.keyframe_interpolation_at_playhead(comp_id)?;
        let next = match cur {
            Interpolation::Linear => Interpolation::Bezier {
                out_tangent: Vec2::new(0.42, 0.0),
                in_tangent: Vec2::new(0.58, 1.0),
            },
            Interpolation::Bezier { .. } => Interpolation::Step,
            Interpolation::Step => Interpolation::Linear,
        };
        let clip_id = self.active_clip?;
        let before = self.clips.get(&clip_id)?.clone();
        let mut after = before.clone();
        let t = self.playhead;
        for track in &mut after.tracks {
            if track.target != SvgTrackTarget::Component(comp_id) {
                continue;
            }
            match &mut track.data {
                SvgTrackData::Translation(k) | SvgTrackData::Scale(k) => {
                    for e in k.iter_mut().filter(|e| (e.time - t).abs() <= 1e-3) {
                        e.interpolation = next;
                    }
                }
                SvgTrackData::Rotation { keys, .. } | SvgTrackData::Opacity(keys) => {
                    for e in keys.iter_mut().filter(|e| (e.time - t).abs() <= 1e-3) {
                        e.interpolation = next;
                    }
                }
                SvgTrackData::Tint(k) => {
                    for e in k.iter_mut().filter(|e| (e.time - t).abs() <= 1e-3) {
                        e.interpolation = next;
                    }
                }
                _ => {}
            }
        }
        self.undo.execute(
            SvgAnimCommand::ModifyClip {
                clip_id,
                description: "Change Keyframe Interpolation".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        Some(next)
    }

    /// Removes the event at `event_index` in the active clip (undoable).
    pub fn delete_event(&mut self, event_index: usize) -> bool {
        let Some(clip_id) = self.active_clip else {
            return false;
        };
        let Some(before) = self.clips.get(&clip_id).cloned() else {
            return false;
        };
        if event_index >= before.events.len() {
            return false;
        }
        let mut after = before.clone();
        after.events.remove(event_index);
        self.undo.execute(
            SvgAnimCommand::ModifyClip {
                clip_id,
                description: "Delete Event".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        true
    }

    /// Renames the event at `event_index` in the active clip (undoable).
    pub fn rename_event(&mut self, event_index: usize, new_name: impl Into<String>) -> bool {
        let Some(clip_id) = self.active_clip else {
            return false;
        };
        let Some(before) = self.clips.get(&clip_id).cloned() else {
            return false;
        };
        if event_index >= before.events.len() {
            return false;
        }
        let new_name = new_name.into();
        if new_name.trim().is_empty() {
            return false;
        }
        let mut after = before.clone();
        after.events[event_index].name = new_name;
        self.undo.execute(
            SvgAnimCommand::ModifyClip {
                clip_id,
                description: "Rename Event".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        true
    }

    /// Toggles `EventKind::Gameplay` <-> `EventKind::EditorMarker` on `event_index` (undoable).
    pub fn toggle_event_kind(&mut self, event_index: usize) -> bool {
        let Some(clip_id) = self.active_clip else {
            return false;
        };
        let Some(before) = self.clips.get(&clip_id).cloned() else {
            return false;
        };
        if event_index >= before.events.len() {
            return false;
        }
        let mut after = before.clone();
        after.events[event_index].kind = match after.events[event_index].kind {
            EventKind::Gameplay => EventKind::EditorMarker,
            EventKind::EditorMarker => EventKind::Gameplay,
        };
        self.undo.execute(
            SvgAnimCommand::ModifyClip {
                clip_id,
                description: "Change Event Kind".into(),
                before,
                after,
            },
            &mut self.rig,
            &mut self.clips,
        );
        true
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

fn move_key_vec<T: Clone>(keys: &mut Vec<SvgKeyframe<T>>, from_time: f32, to_time: f32) -> bool {
    let Some(idx) = keys.iter().position(|k| (k.time - from_time).abs() <= 1e-3) else {
        return false;
    };
    let mut moved_key = keys.remove(idx);
    moved_key.time = to_time;
    // Replace any existing key at the destination frame to avoid duplicates.
    keys.retain(|k| (k.time - to_time).abs() > 1e-3);
    keys.push(moved_key);
    keys.sort_by(|a, b| a.time.total_cmp(&b.time));
    true
}

#[cfg(test)]
mod socket_authoring_tests {
    use super::*;
    use replicant_svg_anim::SvgRigComponent;

    #[test]
    fn socket_crud_rebind_offset_and_undo_redo() {
        let mut rig = SvgRigAsset::new("Hero", "hero.svg");
        let c1 = ComponentId::new(1);
        let c2 = ComponentId::new(2);
        rig.components.push(SvgRigComponent {
            id: c1,
            label: "torso".into(),
            binding: SvgNodeBinding::BySvgId("torso".into()),
            parent: None,
            pivot: Vec2::new(100.0, 200.0),
            default_visible: true,
            tags: Vec::new(),
        });
        rig.components.push(SvgRigComponent {
            id: c2,
            label: "hand".into(),
            binding: SvgNodeBinding::BySvgId("hand".into()),
            parent: None,
            pivot: Vec2::new(160.0, 240.0),
            default_visible: true,
            tags: Vec::new(),
        });

        let mut session = SvgAnimEditorSession::new(rig, None);
        let sid = session.add_socket(c1, Some("sword_mount".into())).unwrap();
        assert_eq!(session.selected_socket, Some(sid));
        assert_eq!(session.rig.sockets.len(), 1);
        assert_eq!(session.rig.socket(sid).unwrap().name, "sword_mount");
        assert_eq!(
            session.rig.socket(sid).unwrap().local_offset,
            Transform2D::from_translation(Vec2::new(100.0, 200.0))
        );

        assert!(session.rename_socket(sid, "blade_tip"));
        assert_eq!(session.rig.socket(sid).unwrap().name, "blade_tip");

        assert!(session.set_socket_component(sid, c2));
        assert_eq!(session.rig.socket(sid).unwrap().component, c2);
        assert_eq!(
            session.rig.socket(sid).unwrap().local_offset,
            Transform2D::from_translation(Vec2::new(160.0, 240.0))
        );

        let offset = Transform2D {
            translation: Vec2::new(12.5, -4.0),
            rotation: 0.5,
            scale: Vec2::new(1.2, 0.8),
        };
        assert!(session.set_socket_local_offset(sid, offset));
        assert_eq!(session.rig.socket(sid).unwrap().local_offset, offset);

        // Undo offset -> back to rebind pivot, then redo.
        assert!(session.undo().is_some());
        assert_eq!(
            session.rig.socket(sid).unwrap().local_offset,
            Transform2D::from_translation(Vec2::new(160.0, 240.0))
        );
        assert!(session.redo().is_some());
        assert_eq!(session.rig.socket(sid).unwrap().local_offset, offset);

        // Delete socket and verify selection cleared.
        assert!(session.delete_socket(sid));
        assert!(session.rig.sockets.is_empty());
        assert_eq!(session.selected_socket, None);
    }
}
