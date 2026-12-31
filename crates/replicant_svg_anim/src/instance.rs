//! Per-entity runtime rig state, deterministic skin/slot resolution, and
//! steady-state zero-allocation renderer override synchronization.

use glam::Affine2;
use replicant_svg::SvgDocument;

use crate::binding::{RigBindingDiagnostic, ResolvedRigCache};
use crate::ids::{ComponentId, SkinId, SlotId, VariantId};
use crate::rig::{RgbaColor, SvgRigAsset, Transform2D};
use crate::transform::{
    compose_local_animation_transform, conjugate_to_document_delta, invert_affine2_checked,
};
use crate::visibility::{SvgComponentTint, SvgComponentVisibility, SvgSlotSelection};

/// Renderer-agnostic resolved node override ready to sync 1:1 into Replicant's
/// `SvgNodeOverride`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedNodeOutput {
    pub node_index: u32,
    pub transform: Affine2,
    pub tint: RgbaColor,
    pub opacity: f32,
    pub visible: bool,
}

/// Per-component dirty tracking flags (strictly a sync optimization, never source of truth).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ComponentDirtyFlags(u8);

impl ComponentDirtyFlags {
    pub const NONE: Self = Self(0);
    pub const TRANSFORM: Self = Self(1 << 0);
    pub const VISIBILITY: Self = Self(1 << 1);
    pub const TINT: Self = Self(1 << 2);
    pub const OPACITY: Self = Self(1 << 3);
    pub const ALL: Self = Self(0b1111);

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    #[inline]
    pub const fn clear(&mut self) {
        self.0 = 0;
    }
}

/// Per-entity runtime state for an [`SvgRigAsset`].
///
/// Pre-allocates dense per-component and per-slot storage on initialization so
/// steady-state visibility/slot/transform updates and resolution perform zero
/// heap allocations.
#[derive(Debug, Clone)]
pub struct SvgRigRuntimeState {
    active_skin: Option<SkinId>,
    local_transforms: Vec<Transform2D>,
    runtime_transform_overrides: Vec<Option<Transform2D>>,
    opacities: Vec<f32>,
    visibility: Vec<SvgComponentVisibility>,
    tints: Vec<SvgComponentTint>,
    dirty: Vec<ComponentDirtyFlags>,
    slots: Vec<SvgSlotSelection>,
    binding_cache: ResolvedRigCache,
    /// Pre-allocated scratch buffer marking slot-owned component visibility during resolution.
    slot_active_scratch: Vec<Option<bool>>,
    /// Pre-allocated scratch buffer holding per-component conjugated local deltas `D_local(c)`.
    local_delta_scratch: Vec<Affine2>,
    /// Pre-allocated scratch buffer holding rig-hierarchy accumulated deltas `E_rig(c)`.
    rig_world_delta_scratch: Vec<Affine2>,
    /// Pre-allocated scratch buffer holding rig-hierarchy accumulated visibility.
    rig_vis_scratch: Vec<bool>,
    /// Pre-allocated reusable output buffer for renderer synchronization.
    resolved_outputs: Vec<ResolvedNodeOutput>,
    outputs_dirty: bool,
}

impl SvgRigRuntimeState {
    /// Initializes runtime state from `rig` defaults with pre-allocated storage.
    #[must_use]
    pub fn new(rig: &SvgRigAsset) -> Self {
        let comp_len = rig.components.len();
        let slot_len = rig.slots.len();

        let mut visibility = Vec::with_capacity(comp_len);
        for comp in &rig.components {
            visibility.push(SvgComponentVisibility::new(comp.default_visible));
        }

        let mut slots = Vec::with_capacity(slot_len);
        for slot in &rig.slots {
            slots.push(SvgSlotSelection::new(slot.default_variant));
        }

        Self {
            active_skin: None,
            local_transforms: vec![Transform2D::IDENTITY; comp_len],
            runtime_transform_overrides: vec![None; comp_len],
            opacities: vec![1.0; comp_len],
            visibility,
            tints: vec![SvgComponentTint::default(); comp_len],
            dirty: vec![ComponentDirtyFlags::ALL; comp_len],
            slots,
            binding_cache: ResolvedRigCache::new(),
            slot_active_scratch: vec![None; comp_len],
            local_delta_scratch: vec![Affine2::IDENTITY; comp_len],
            rig_world_delta_scratch: vec![Affine2::IDENTITY; comp_len],
            rig_vis_scratch: vec![true; comp_len],
            resolved_outputs: Vec::with_capacity(comp_len),
            outputs_dirty: true,
        }
    }

    /// Returns the currently active skin, if any.
    #[inline]
    #[must_use]
    pub const fn active_skin(&self) -> Option<SkinId> {
        self.active_skin
    }

    /// Returns the current generation-tracked binding cache.
    #[inline]
    #[must_use]
    pub const fn binding_cache(&self) -> &ResolvedRigCache {
        &self.binding_cache
    }

    /// Returns binding diagnostics from the most recent SVG generation sync.
    #[inline]
    #[must_use]
    pub fn binding_diagnostics(&self) -> &[RigBindingDiagnostic] {
        &self.binding_cache.diagnostics
    }

    /// Invalidates the binding cache (e.g. when the entity's `Handle<SvgAsset>` changes).
    /// Preserves all logical runtime state (active skin, overrides, transforms).
    pub fn invalidate_bindings(&mut self) {
        self.binding_cache.invalidate();
        self.mark_all_dirty();
    }

    /// Synchronizes the binding cache against `doc` at `svg_generation`.
    ///
    /// Returns `true` if a rebuild occurred. Preserves active skin, slot overrides,
    /// visibility overrides, tints, and local transforms across hot-reloads.
    pub fn sync_svg_generation(
        &mut self,
        rig: &SvgRigAsset,
        doc: &SvgDocument,
        svg_generation: u64,
    ) -> bool {
        if self.binding_cache.is_valid_for(svg_generation) {
            return false;
        }
        self.binding_cache.rebuild(rig, doc, svg_generation);
        self.mark_all_dirty();
        true
    }

    /// Deterministically applies `skin` (or clears the skin layer if `None`).
    ///
    /// Resets all skin-layer values first so unspecified slots/components always
    /// fall back to rig defaults rather than inheriting state from a previous skin.
    /// Runtime overrides (from gameplay scripts) are preserved.
    pub fn apply_skin(&mut self, rig: &SvgRigAsset, skin: Option<SkinId>) {
        self.active_skin = skin;

        // Clear all skin-layer values deterministically.
        for slot in &mut self.slots {
            slot.skin_variant = None;
        }
        for vis in &mut self.visibility {
            vis.skin_visible = None;
        }
        for tint in &mut self.tints {
            tint.skin_tint = None;
        }

        if let Some(skin_id) = skin
            && let Some(skin_def) = rig.skin(skin_id)
        {
            for &(slot_id, variant) in &skin_def.slot_selections {
                if let Some(s_idx) = rig.slot_index(slot_id) {
                    self.slots[s_idx].skin_variant = Some(variant);
                }
            }
            for &(comp_id, vis) in &skin_def.component_visibility {
                if let Some(c_idx) = rig.component_index(comp_id) {
                    self.visibility[c_idx].skin_visible = Some(vis);
                }
            }
            for &(comp_id, tint) in &skin_def.component_tints {
                if let Some(c_idx) = rig.component_index(comp_id) {
                    self.tints[c_idx].skin_tint = Some(tint);
                }
            }
        }

        self.mark_all_dirty();
    }

    /// Applies `skin` and clears all gameplay runtime overrides.
    pub fn apply_skin_and_clear_overrides(&mut self, rig: &SvgRigAsset, skin: Option<SkinId>) {
        for slot in &mut self.slots {
            slot.runtime_override = None;
        }
        for vis in &mut self.visibility {
            vis.runtime_override = None;
        }
        for tint in &mut self.tints {
            tint.runtime_override = None;
        }
        self.apply_skin(rig, skin);
    }

    /// Sets or clears a gameplay runtime override for a mutually exclusive [`crate::SvgSlot`].
    ///
    /// - `None` clears the runtime override (falling back to skin/default).
    /// - `Some(None)` explicitly hides the entire slot.
    /// - `Some(Some(vid))` activates variant `vid`.
    pub fn set_slot_runtime_override(
        &mut self,
        rig: &SvgRigAsset,
        slot_id: SlotId,
        selection: Option<Option<VariantId>>,
    ) -> bool {
        let Some(s_idx) = rig.slot_index(slot_id) else {
            return false;
        };
        if self.slots[s_idx].runtime_override != selection {
            self.slots[s_idx].runtime_override = selection;
            self.mark_slot_components_dirty(rig, s_idx);
        }
        true
    }

    /// Sets or clears an animation-layer override for a mutually exclusive [`crate::SvgSlot`].
    pub fn set_slot_animation_override(
        &mut self,
        rig: &SvgRigAsset,
        slot_id: SlotId,
        selection: Option<Option<VariantId>>,
    ) -> bool {
        let Some(s_idx) = rig.slot_index(slot_id) else {
            return false;
        };
        if self.slots[s_idx].animation_override != selection {
            self.slots[s_idx].animation_override = selection;
            self.mark_slot_components_dirty(rig, s_idx);
        }
        true
    }

    /// Resolves the currently active variant for `slot_id`.
    #[must_use]
    pub fn resolved_slot_variant(&self, rig: &SvgRigAsset, slot_id: SlotId) -> Option<VariantId> {
        let s_idx = rig.slot_index(slot_id)?;
        self.slots[s_idx].resolve()
    }

    /// Sets or clears a gameplay runtime visibility override for `comp_id`.
    pub fn set_component_visible_runtime(
        &mut self,
        rig: &SvgRigAsset,
        comp_id: ComponentId,
        visible: Option<bool>,
    ) -> bool {
        let Some(c_idx) = rig.component_index(comp_id) else {
            return false;
        };
        if self.visibility[c_idx].runtime_override != visible {
            self.visibility[c_idx].runtime_override = visible;
            self.dirty[c_idx].insert(ComponentDirtyFlags::VISIBILITY);
            self.outputs_dirty = true;
        }
        true
    }

    /// Sets or clears an animation-layer visibility override for `comp_id`.
    pub fn set_component_visible_animation(
        &mut self,
        rig: &SvgRigAsset,
        comp_id: ComponentId,
        visible: Option<bool>,
    ) -> bool {
        let Some(c_idx) = rig.component_index(comp_id) else {
            return false;
        };
        if self.visibility[c_idx].animation_override != visible {
            self.visibility[c_idx].animation_override = visible;
            self.dirty[c_idx].insert(ComponentDirtyFlags::VISIBILITY);
            self.outputs_dirty = true;
        }
        true
    }

    /// Sets or clears a presentation-only editor visibility override for `comp_id`.
    pub fn set_component_visible_editor(
        &mut self,
        rig: &SvgRigAsset,
        comp_id: ComponentId,
        visible: Option<bool>,
    ) -> bool {
        let Some(c_idx) = rig.component_index(comp_id) else {
            return false;
        };
        if self.visibility[c_idx].editor_override != visible {
            self.visibility[c_idx].editor_override = visible;
            self.dirty[c_idx].insert(ComponentDirtyFlags::VISIBILITY);
            self.outputs_dirty = true;
        }
        true
    }

    /// Activates non-destructive editor Solo mode: keeps every soloed component,
    /// its ancestors (so SVG hierarchy propagation does not clip a soloed child),
    /// and its descendants (so soloing a `<g>` group displays its contents) visible,
    /// while hiding all other components via `editor_override = Some(false)`.
    pub fn set_editor_solo(&mut self, rig: &SvgRigAsset, solo_components: &[ComponentId]) {
        let mut keep_visible = vec![false; rig.components.len()];

        // 1. Mark soloed components and their ancestors.
        for &solo_id in solo_components {
            let mut cur = Some(solo_id);
            let mut guard = 0usize;
            while let Some(cid) = cur {
                guard += 1;
                if guard > rig.components.len() {
                    break;
                }
                let Some(idx) = rig.component_index(cid) else {
                    break;
                };
                keep_visible[idx] = true;
                cur = rig.components[idx].parent;
            }
        }

        // 2. Mark descendants of any soloed component.
        for (idx, comp) in rig.components.iter().enumerate() {
            if keep_visible[idx] {
                continue;
            }
            let mut cur = comp.parent;
            let mut guard = 0usize;
            while let Some(p_id) = cur {
                guard += 1;
                if guard > rig.components.len() {
                    break;
                }
                if solo_components.contains(&p_id) {
                    keep_visible[idx] = true;
                    break;
                }
                cur = rig.component(p_id).and_then(|c| c.parent);
            }
        }

        for (c_idx, keep) in keep_visible.into_iter().enumerate() {
            let target = Some(keep);
            if self.visibility[c_idx].editor_override != target {
                self.visibility[c_idx].editor_override = target;
                self.dirty[c_idx].insert(ComponentDirtyFlags::VISIBILITY);
                self.outputs_dirty = true;
            }
        }
    }

    /// Clears all presentation-only editor visibility overrides without touching runtime state.
    pub fn clear_editor_overrides(&mut self) {
        for (c_idx, vis) in self.visibility.iter_mut().enumerate() {
            if vis.editor_override.is_some() {
                vis.editor_override = None;
                self.dirty[c_idx].insert(ComponentDirtyFlags::VISIBILITY);
                self.outputs_dirty = true;
            }
        }
    }

    /// Sets the node-local TRS transform for `comp_id`.
    pub fn set_component_transform(
        &mut self,
        rig: &SvgRigAsset,
        comp_id: ComponentId,
        transform: Transform2D,
    ) -> bool {
        let Some(c_idx) = rig.component_index(comp_id) else {
            return false;
        };
        if self.local_transforms[c_idx] != transform {
            self.local_transforms[c_idx] = transform;
            self.dirty[c_idx].insert(ComponentDirtyFlags::TRANSFORM);
            self.outputs_dirty = true;
        }
        true
    }

    /// Sets or clears a gameplay runtime transform override for `comp_id`.
    ///
    /// When `Some(transform)`, this override takes precedence over the animation-evaluated
    /// local transform until cleared with `None`.
    pub fn set_component_transform_runtime(
        &mut self,
        rig: &SvgRigAsset,
        comp_id: ComponentId,
        transform: Option<Transform2D>,
    ) -> bool {
        let Some(c_idx) = rig.component_index(comp_id) else {
            return false;
        };
        if self.runtime_transform_overrides[c_idx] != transform {
            self.runtime_transform_overrides[c_idx] = transform;
            self.dirty[c_idx].insert(ComponentDirtyFlags::TRANSFORM);
            self.outputs_dirty = true;
        }
        true
    }

    /// Returns the resolved node-local transform for `comp_id`
    /// (`runtime_override ?? local_transform`).
    #[must_use]
    pub fn resolved_component_transform(
        &self,
        rig: &SvgRigAsset,
        comp_id: ComponentId,
    ) -> Option<Transform2D> {
        let c_idx = rig.component_index(comp_id)?;
        Some(
            self.runtime_transform_overrides[c_idx]
                .unwrap_or(self.local_transforms[c_idx]),
        )
    }

    /// Sets or clears a gameplay runtime tint override for `comp_id`.
    pub fn set_component_tint_runtime(
        &mut self,
        rig: &SvgRigAsset,
        comp_id: ComponentId,
        tint: Option<RgbaColor>,
    ) -> bool {
        let Some(c_idx) = rig.component_index(comp_id) else {
            return false;
        };
        if self.tints[c_idx].runtime_override != tint {
            self.tints[c_idx].runtime_override = tint;
            self.dirty[c_idx].insert(ComponentDirtyFlags::TINT);
            self.outputs_dirty = true;
        }
        true
    }

    /// Sets or clears an animation-layer tint override for `comp_id`.
    pub fn set_component_tint_animation(
        &mut self,
        rig: &SvgRigAsset,
        comp_id: ComponentId,
        tint: Option<RgbaColor>,
    ) -> bool {
        let Some(c_idx) = rig.component_index(comp_id) else {
            return false;
        };
        if self.tints[c_idx].animation_override != tint {
            self.tints[c_idx].animation_override = tint;
            self.dirty[c_idx].insert(ComponentDirtyFlags::TINT);
            self.outputs_dirty = true;
        }
        true
    }

    /// Sets the opacity multiplier (`[0.0, 1.0]`) for `comp_id`.
    pub fn set_component_opacity(
        &mut self,
        rig: &SvgRigAsset,
        comp_id: ComponentId,
        opacity: f32,
    ) -> bool {
        let Some(c_idx) = rig.component_index(comp_id) else {
            return false;
        };
        let clamped = opacity.clamp(0.0, 1.0);
        if (self.opacities[c_idx] - clamped).abs() > f32::EPSILON {
            self.opacities[c_idx] = clamped;
            self.dirty[c_idx].insert(ComponentDirtyFlags::OPACITY);
            self.outputs_dirty = true;
        }
        true
    }

    /// Returns whether any component state has changed since the last [`Self::resolve_to_outputs`].
    #[inline]
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.outputs_dirty
    }

    /// Returns the most recently resolved renderer outputs without recomputing.
    #[inline]
    #[must_use]
    pub fn cached_outputs(&self) -> &[ResolvedNodeOutput] {
        &self.resolved_outputs
    }

    /// Resolves all slot selections, multi-source visibility, tints, and pivot-aware
    /// conjugated transforms into the pre-allocated [`Self::cached_outputs`] buffer.
    ///
    /// Performs zero heap allocations in steady state. If nothing is dirty, returns
    /// the cached slice immediately.
    pub fn resolve_to_outputs(&mut self, rig: &SvgRigAsset) -> &[ResolvedNodeOutput] {
        if !self.outputs_dirty {
            return &self.resolved_outputs;
        }

        // 1. Compute slot-owned component active flags into pre-allocated scratch buffer.
        self.slot_active_scratch.fill(None);
        for (s_idx, slot) in rig.slots.iter().enumerate() {
            let active_vid = self.slots[s_idx].resolve();
            for variant in &slot.variants {
                let is_active_variant = active_vid == Some(variant.id);
                for &cid in &variant.components {
                    if let Some(c_idx) = rig.component_index(cid) {
                        // If a component appears in multiple variants of the same slot,
                        // keep it visible if ANY active variant includes it.
                        let prev = self.slot_active_scratch[c_idx].unwrap_or(false);
                        self.slot_active_scratch[c_idx] = Some(prev || is_active_variant);
                    }
                }
            }
        }

        // 2. Evaluate rig-hierarchy transforms & visibility in topological order (parent before child).
        let comp_count = rig.components.len();
        self.local_delta_scratch.resize(comp_count, Affine2::IDENTITY);
        self.rig_world_delta_scratch
            .resize(comp_count, Affine2::IDENTITY);
        self.rig_vis_scratch.resize(comp_count, true);

        let use_topo = self.binding_cache.rig_topo_order.len() == comp_count;
        for step in 0..comp_count {
            let c_idx = if use_topo {
                self.binding_cache.rig_topo_order[step]
            } else {
                step
            };
            let comp = &rig.components[c_idx];
            let rig_parent_idx = comp.parent.and_then(|pid| rig.component_index(pid));

            let vis_state = self.visibility[c_idx];
            let local_visible = if let Some(slot_active) = self.slot_active_scratch[c_idx] {
                let editor_vis = vis_state.editor_override.unwrap_or(true);
                let resolved = vis_state
                    .animation_override
                    .or(vis_state.runtime_override)
                    .unwrap_or(slot_active);
                editor_vis && resolved
            } else {
                vis_state.resolve()
            };
            let parent_visible = rig_parent_idx.map_or(true, |p| self.rig_vis_scratch[p]);
            self.rig_vis_scratch[c_idx] = parent_visible && local_visible;

            let d_local = if let Some(binding) = self.binding_cache.bindings.get(c_idx)
                && binding.node_index.is_some()
            {
                let resolved_tf = self
                    .runtime_transform_overrides
                    .get(c_idx)
                    .copied()
                    .flatten()
                    .unwrap_or(self.local_transforms[c_idx]);
                let local_anim =
                    compose_local_animation_transform(comp.pivot, resolved_tf);
                conjugate_to_document_delta(binding.rest_world, binding.rest_world_inv, local_anim)
            } else {
                Affine2::IDENTITY
            };
            self.local_delta_scratch[c_idx] = d_local;

            let parent_delta = rig_parent_idx
                .map_or(Affine2::IDENTITY, |p| self.rig_world_delta_scratch[p]);
            self.rig_world_delta_scratch[c_idx] = parent_delta * d_local;
        }

        // 3. Materialize resolved outputs for all bound components, compensating when
        //    rig parent differs from the nearest bound SVG XML ancestor.
        self.resolved_outputs.clear();
        for (c_idx, comp) in rig.components.iter().enumerate() {
            let Some(binding) = self.binding_cache.bindings.get(c_idx) else {
                continue;
            };
            let Some(node_index) = binding.node_index else {
                continue;
            };

            let rig_parent_idx = comp.parent.and_then(|pid| rig.component_index(pid));
            let svg_parent_idx = self
                .binding_cache
                .svg_parent_comp
                .get(c_idx)
                .copied()
                .flatten();

            let doc_delta = if svg_parent_idx == rig_parent_idx {
                self.local_delta_scratch[c_idx]
            } else {
                let svg_anc_delta = svg_parent_idx
                    .map_or(Affine2::IDENTITY, |a| self.rig_world_delta_scratch[a]);
                invert_affine2_checked(svg_anc_delta).map_or(Affine2::IDENTITY, |inv| {
                    inv * self.rig_world_delta_scratch[c_idx]
                })
            };

            self.resolved_outputs.push(ResolvedNodeOutput {
                node_index,
                transform: doc_delta,
                tint: self.tints[c_idx].resolve(),
                opacity: self.opacities[c_idx],
                visible: self.rig_vis_scratch[c_idx],
            });
            self.dirty[c_idx].clear();
        }

        self.outputs_dirty = false;
        &self.resolved_outputs
    }

    fn mark_all_dirty(&mut self) {
        for flag in &mut self.dirty {
            flag.insert(ComponentDirtyFlags::ALL);
        }
        self.outputs_dirty = true;
    }

    fn mark_slot_components_dirty(&mut self, rig: &SvgRigAsset, slot_idx: usize) {
        if let Some(slot) = rig.slots.get(slot_idx) {
            for variant in &slot.variants {
                for &cid in &variant.components {
                    if let Some(c_idx) = rig.component_index(cid) {
                        self.dirty[c_idx].insert(ComponentDirtyFlags::VISIBILITY);
                    }
                }
            }
        }
        self.outputs_dirty = true;
    }
}
