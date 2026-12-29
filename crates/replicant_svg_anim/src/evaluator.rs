//! Multi-layer pose evaluator, cross-fade & interrupted transition handling,
//! `SvgRigRuntimeState` bridge, and unified headless editor preview API.

use std::collections::HashMap;

use replicant_svg::SvgDocument;
use serde::{Deserialize, Serialize};

use crate::binding::RigBindingDiagnostic;
use crate::clip::SvgAnimClip;
use crate::ids::{ClipId, ComponentId, SkinId};
use crate::instance::{ResolvedNodeOutput, SvgRigRuntimeState};
use crate::playback::{
    DiscreteSwitchPolicy, EventFilter, FiredAnimEvent, SvgPlaybackState, advance_playback,
};
use crate::pose::{
    SvgPose, SvgPoseConstraint, blend_additive_pose, blend_override_pose, sample_clip_into_pose,
};
use crate::rig::SvgRigAsset;

/// Blend mode of an [`SvgAnimLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum LayerBlendMode {
    #[default]
    Override,
    Additive,
}

/// Active cross-fade transition on a single [`SvgAnimLayer`].
///
/// Snapshots the outgoing pose on transition start so interrupting an in-progress
/// transition blends smoothly without visual pops.
#[derive(Debug, Clone)]
pub struct SvgLayerTransition {
    pub outgoing_pose: SvgPose,
    pub elapsed: f32,
    pub duration: f32,
    pub discrete_policy: DiscreteSwitchPolicy,
    pub event_filter: EventFilter,
}

impl SvgLayerTransition {
    #[inline]
    #[must_use]
    pub fn progress(&self) -> f32 {
        if self.duration <= 0.0 {
            1.0
        } else {
            (self.elapsed / self.duration).clamp(0.0, 1.0)
        }
    }

    #[inline]
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.duration <= 0.0 || self.elapsed >= self.duration
    }
}

/// Single animation layer (evaluated in ascending order; higher index = higher priority).
#[derive(Debug, Clone)]
pub struct SvgAnimLayer {
    pub name: String,
    pub blend_mode: LayerBlendMode,
    pub weight: f32,
    /// Optional tag filter (`empty` = affects all components and slots).
    pub mask_tags: Vec<String>,
    pub playback: Option<SvgPlaybackState>,
    pub transition: Option<SvgLayerTransition>,
    /// Optional reference clip for [`LayerBlendMode::Additive`] (sampled at `t = 0.0`).
    /// When `None`, additive deltas are computed relative to `SvgComponentPose::REST`.
    pub reference_clip: Option<ClipId>,
    /// Cached dense component mask built from `mask_tags`.
    component_mask: Vec<bool>,
    /// Cached dense slot mask built from `mask_tags`.
    slot_mask: Vec<bool>,
    mask_built: bool,
}

impl SvgAnimLayer {
    #[must_use]
    pub fn new(name: impl Into<String>, blend_mode: LayerBlendMode) -> Self {
        Self {
            name: name.into(),
            blend_mode,
            weight: 1.0,
            mask_tags: Vec::new(),
            playback: None,
            transition: None,
            reference_clip: None,
            component_mask: Vec::new(),
            slot_mask: Vec::new(),
            mask_built: false,
        }
    }

    #[must_use]
    pub fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight.clamp(0.0, 1.0);
        self
    }

    #[must_use]
    pub fn with_mask_tags(mut self, tags: Vec<String>) -> Self {
        self.mask_tags = tags;
        self.mask_built = false;
        self
    }

    /// Starts playing `clip` immediately (clearing any active transition).
    pub fn play(&mut self, clip: ClipId, looping: bool) {
        self.playback = Some(SvgPlaybackState::new(clip, looping));
        self.transition = None;
    }

    /// Cross-fades smoothly from `current_layer_pose` into `clip` over `duration` seconds.
    ///
    /// If a transition is already active, snapshotting the current blended pose prevents
    /// any discontinuity on interrupted transitions.
    pub fn cross_fade_from_pose(
        &mut self,
        current_layer_pose: &SvgPose,
        clip: ClipId,
        looping: bool,
        duration: f32,
        discrete_policy: DiscreteSwitchPolicy,
        event_filter: EventFilter,
    ) {
        if duration <= 0.0 {
            self.play(clip, looping);
            return;
        }
        let mut outgoing = SvgPose::default();
        outgoing.copy_from(current_layer_pose);
        self.transition = Some(SvgLayerTransition {
            outgoing_pose: outgoing,
            elapsed: 0.0,
            duration,
            discrete_policy,
            event_filter,
        });
        self.playback = Some(SvgPlaybackState::new(clip, looping));
    }

    /// Rebuilds dense tag masks against `rig`.
    pub fn rebuild_mask(&mut self, rig: &SvgRigAsset) {
        self.component_mask.clear();
        self.slot_mask.clear();

        if self.mask_tags.is_empty() {
            self.mask_built = true;
            return;
        }

        self.component_mask.reserve(rig.components.len());
        for comp in &rig.components {
            let matches = comp
                .tags
                .iter()
                .any(|t| self.mask_tags.iter().any(|m| m == t));
            self.component_mask.push(matches);
        }

        self.slot_mask.reserve(rig.slots.len());
        for slot in &rig.slots {
            let matches = slot.variants.iter().any(|v| {
                v.components.iter().any(|&cid| {
                    rig.component_index(cid)
                        .and_then(|idx| self.component_mask.get(idx).copied())
                        .unwrap_or(false)
                })
            });
            self.slot_mask.push(matches);
        }

        self.mask_built = true;
    }

    fn masks(&self) -> (Option<&[bool]>, Option<&[bool]>) {
        if self.mask_tags.is_empty() {
            (None, None)
        } else {
            (Some(&self.component_mask), Some(&self.slot_mask))
        }
    }
}

/// Pre-allocated deterministic multi-layer pose evaluator (zero heap allocations in steady state).
#[derive(Debug, Clone, Default)]
pub struct SvgPoseEvaluator {
    sampled_scratch: SvgPose,
    layer_scratch: SvgPose,
    ref_scratch: SvgPose,
    final_pose: SvgPose,
    fired_events: Vec<FiredAnimEvent>,
}

impl SvgPoseEvaluator {
    #[must_use]
    pub fn new(rig: &SvgRigAsset) -> Self {
        Self {
            sampled_scratch: SvgPose::new(rig),
            layer_scratch: SvgPose::new(rig),
            ref_scratch: SvgPose::new(rig),
            final_pose: SvgPose::new(rig),
            fired_events: Vec::with_capacity(16),
        }
    }

    #[inline]
    #[must_use]
    pub const fn final_pose(&self) -> &SvgPose {
        &self.final_pose
    }

    #[inline]
    #[must_use]
    pub fn fired_events(&self) -> &[FiredAnimEvent] {
        &self.fired_events
    }

    /// Advances all layer clocks by `dt`, evaluates clips & cross-fades, blends layers
    /// in priority order, and runs post-blend `constraints` into `self.final_pose()`.
    ///
    /// Set `emit_gameplay_events = false` for editor scrubbing / headless preview.
    pub fn evaluate<'a, F>(
        &mut self,
        rig: &SvgRigAsset,
        layers: &mut [SvgAnimLayer],
        resolve_clip: F,
        dt: f32,
        emit_gameplay_events: bool,
        constraints: &[&dyn SvgPoseConstraint],
    ) -> &SvgPose
    where
        F: Fn(ClipId) -> Option<&'a SvgAnimClip>,
    {
        self.fired_events.clear();
        self.final_pose.reset_for_rig(rig);

        for (layer_idx, layer) in layers.iter_mut().enumerate() {
            if !layer.mask_built {
                layer.rebuild_mask(rig);
            }
            if layer.weight <= 0.0 {
                continue;
            }
            let Some(ref mut playback) = layer.playback else {
                continue;
            };
            let Some(clip) = resolve_clip(playback.clip) else {
                continue;
            };

            // Advance active cross-fade transition timer.
            let (in_transition, trans_progress, discrete_incoming, allow_incoming_events) =
                if let Some(ref mut trans) = layer.transition {
                    if dt > 0.0 && dt.is_finite() {
                        trans.elapsed += dt;
                    }
                    let p = trans.progress();
                    let disc_in = trans.discrete_policy.should_use_incoming(p);
                    let emit_in = match trans.event_filter {
                        EventFilter::AllActive | EventFilter::TargetOnly => true,
                        EventFilter::DominantOnly => p >= 0.5,
                    };
                    (true, p, disc_in, emit_in)
                } else {
                    (false, 1.0, true, true)
                };

            advance_playback(
                playback,
                clip,
                dt,
                layer_idx as u16,
                emit_gameplay_events && allow_incoming_events,
                &mut self.fired_events,
            );

            // Sample incoming clip into `sampled_scratch`.
            sample_clip_into_pose(rig, clip, playback.time, &mut self.sampled_scratch);

            // Resolve layer's own pose (with cross-fade if transitioning).
            if in_transition {
                if let Some(ref trans) = layer.transition {
                    self.layer_scratch.copy_from(&trans.outgoing_pose);
                    blend_override_pose(
                        &mut self.layer_scratch,
                        &self.sampled_scratch,
                        trans_progress,
                        None,
                        None,
                        discrete_incoming,
                    );
                }
                if layer.transition.as_ref().is_some_and(SvgLayerTransition::is_finished) {
                    layer.transition = None;
                }
            } else {
                self.layer_scratch.copy_from(&self.sampled_scratch);
            }

            // Blend layer into `final_pose`.
            let (comp_mask, slot_mask) = layer.masks();
            match layer.blend_mode {
                LayerBlendMode::Override => {
                    blend_override_pose(
                        &mut self.final_pose,
                        &self.layer_scratch,
                        layer.weight,
                        comp_mask,
                        slot_mask,
                        true,
                    );
                }
                LayerBlendMode::Additive => {
                    if let Some(ref_clip_id) = layer.reference_clip
                        && let Some(ref_clip) = resolve_clip(ref_clip_id)
                    {
                        sample_clip_into_pose(rig, ref_clip, 0.0, &mut self.ref_scratch);
                    } else {
                        self.ref_scratch.reset_for_rig(rig);
                    }
                    blend_additive_pose(
                        &mut self.final_pose,
                        &self.layer_scratch,
                        &self.ref_scratch,
                        layer.weight,
                        comp_mask,
                    );
                }
            }
        }

        // Post-blend Constraint Resolution stage (future 2-bone IK / aim / look-at).
        for constraint in constraints {
            constraint.apply(rig, &mut self.final_pose);
        }

        &self.final_pose
    }
}

/// Applies an evaluated [`SvgPose`] onto an [`SvgRigRuntimeState`], updating
/// animation-layer overrides without clobbering skins, runtime overrides, or editor Solo.
pub fn apply_pose_to_runtime_state(
    rig: &SvgRigAsset,
    pose: &SvgPose,
    state: &mut SvgRigRuntimeState,
) {
    for (c_idx, comp) in rig.components.iter().enumerate() {
        let Some(cp) = pose.components.get(c_idx) else {
            continue;
        };
        state.set_component_transform(rig, comp.id, cp.transform);
        state.set_component_opacity(rig, comp.id, cp.opacity);
        state.set_component_visible_animation(rig, comp.id, cp.visibility);
        state.set_component_tint_animation(
            rig,
            comp.id,
            if cp.has_tint { Some(cp.tint) } else { None },
        );
    }

    for (s_idx, slot) in rig.slots.iter().enumerate() {
        let anim_slot = pose.slots.get(s_idx).copied().flatten();
        state.set_slot_animation_override(rig, slot.id, anim_slot);
    }
}

/// Output of the unified headless preview evaluator shared by the editor and tests.
#[derive(Debug, Clone)]
pub struct PreviewOutput {
    pub pose: SvgPose,
    pub outputs: Vec<ResolvedNodeOutput>,
    pub diagnostics: Vec<RigBindingDiagnostic>,
    pub events: Vec<FiredAnimEvent>,
}

/// Unified headless preview evaluator sharing 100% of the runtime evaluation pipeline.
///
/// Guarantees identical results between editor scrubbing/preview and game runtime.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_preview(
    rig: &SvgRigAsset,
    doc: &SvgDocument,
    svg_generation: u64,
    clips: &HashMap<ClipId, SvgAnimClip>,
    layers: &mut [SvgAnimLayer],
    dt: f32,
    active_skin: Option<SkinId>,
    editor_solo: Option<&[ComponentId]>,
    constraints: &[&dyn SvgPoseConstraint],
) -> PreviewOutput {
    let mut evaluator = SvgPoseEvaluator::new(rig);
    let pose = evaluator
        .evaluate(rig, layers, |id| clips.get(&id), dt, false, constraints)
        .clone();

    let mut state = SvgRigRuntimeState::new(rig);
    state.sync_svg_generation(rig, doc, svg_generation);
    state.apply_skin(rig, active_skin);
    if let Some(solo) = editor_solo {
        state.set_editor_solo(rig, solo);
    }
    apply_pose_to_runtime_state(rig, &pose, &mut state);

    let outputs = state.resolve_to_outputs(rig).to_vec();
    let diagnostics = state.binding_diagnostics().to_vec();

    PreviewOutput {
        pose,
        outputs,
        diagnostics,
        events: evaluator.fired_events().to_vec(),
    }
}
