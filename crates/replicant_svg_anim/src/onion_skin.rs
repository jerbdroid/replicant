//! Non-mutating onion skinning evaluator using reusable preview buffers.
//!
//! Evaluates historical (`prev_frames`) and future (`next_frames`) timestamps
//! without spawning temporary ECS entities or mutating the live animation instance.

use replicant_svg::SvgDocument;
use serde::{Deserialize, Serialize};

use crate::clip::SvgAnimClip;
use crate::evaluator::apply_pose_to_runtime_state;
use crate::ids::SkinId;
use crate::instance::{ResolvedNodeOutput, SvgRigRuntimeState};
use crate::pose::{SvgPose, SvgPoseConstraint, sample_clip_into_pose};
use crate::rig::{RgbaColor, SvgRigAsset};

/// Configuration for translucent previous/next-frame onion skinning passes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OnionSkinConfig {
    pub enabled: bool,
    pub prev_frames: u32,
    pub next_frames: u32,
    /// Frame step between consecutive ghost passes (`>= 1`).
    pub frame_step: u32,
    /// Tint applied to past frames (cool blue by default).
    pub prev_tint: RgbaColor,
    /// Tint applied to future frames (warm green by default).
    pub next_tint: RgbaColor,
    /// Opacity of the nearest ghost frame (`[0.0, 1.0]`).
    pub base_opacity: f32,
    /// Multiplicative opacity falloff per step away from the playhead (`(0.0, 1.0]`).
    pub opacity_falloff: f32,
}

impl Default for OnionSkinConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            prev_frames: 2,
            next_frames: 2,
            frame_step: 1,
            prev_tint: RgbaColor::new(0.35, 0.65, 1.0, 1.0),
            next_tint: RgbaColor::new(0.35, 0.95, 0.55, 1.0),
            base_opacity: 0.45,
            opacity_falloff: 0.6,
        }
    }
}

/// Single evaluated onion-skin ghost pass ready for renderer submission.
#[derive(Debug, Clone, PartialEq)]
pub struct OnionSkinPass {
    /// Negative for past frames, positive for future frames.
    pub frame_offset: i32,
    /// Clamped/wrapped timestamp in seconds that was sampled.
    pub sample_time: f32,
    pub tint: RgbaColor,
    pub opacity: f32,
    pub outputs: Vec<ResolvedNodeOutput>,
}

/// Reusable non-mutating onion-skin evaluator owning scratch pose and rig state buffers.
#[derive(Debug, Clone, Default)]
pub struct OnionSkinEvaluator {
    pose_scratch: SvgPose,
    passes: Vec<OnionSkinPass>,
}

impl OnionSkinEvaluator {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub fn passes(&self) -> &[OnionSkinPass] {
        &self.passes
    }

    /// Evaluates past and future onion-skin passes around `current_time` without mutating
    /// any live animator or spawning temporary entities.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        rig: &SvgRigAsset,
        doc: &SvgDocument,
        svg_generation: u64,
        clip: &SvgAnimClip,
        current_time: f32,
        looping: bool,
        active_skin: Option<SkinId>,
        config: &OnionSkinConfig,
        constraints: &[&dyn SvgPoseConstraint],
    ) -> &[OnionSkinPass] {
        self.passes.clear();
        if !config.enabled || (config.prev_frames == 0 && config.next_frames == 0) {
            return &self.passes;
        }

        let fps = clip.sample_rate.max(1) as f32;
        let step_frames = config.frame_step.max(1) as i32;
        let frame_dt = 1.0 / fps;

        let mut runtime_scratch = SvgRigRuntimeState::new(rig);
        runtime_scratch.sync_svg_generation(rig, doc, svg_generation);
        runtime_scratch.apply_skin(rig, active_skin);

        // Emit past passes (furthest first) then future passes (nearest first).
        for step in (1..=config.prev_frames).rev() {
            let offset_frames = -(step as i32) * step_frames;
            let raw_t = current_time + (offset_frames as f32) * frame_dt;
            if let Some(sample_t) = resolve_onion_time(raw_t, clip.duration, looping) {
                let opacity =
                    (config.base_opacity * config.opacity_falloff.powi((step - 1) as i32))
                        .clamp(0.0, 1.0);
                self.push_pass(
                    rig,
                    clip,
                    &mut runtime_scratch,
                    offset_frames,
                    sample_t,
                    config.prev_tint,
                    opacity,
                    constraints,
                );
            }
        }

        for step in 1..=config.next_frames {
            let offset_frames = (step as i32) * step_frames;
            let raw_t = current_time + (offset_frames as f32) * frame_dt;
            if let Some(sample_t) = resolve_onion_time(raw_t, clip.duration, looping) {
                let opacity =
                    (config.base_opacity * config.opacity_falloff.powi((step - 1) as i32))
                        .clamp(0.0, 1.0);
                self.push_pass(
                    rig,
                    clip,
                    &mut runtime_scratch,
                    offset_frames,
                    sample_t,
                    config.next_tint,
                    opacity,
                    constraints,
                );
            }
        }

        &self.passes
    }

    #[allow(clippy::too_many_arguments)]
    fn push_pass(
        &mut self,
        rig: &SvgRigAsset,
        clip: &SvgAnimClip,
        runtime_scratch: &mut SvgRigRuntimeState,
        frame_offset: i32,
        sample_time: f32,
        tint: RgbaColor,
        opacity: f32,
        constraints: &[&dyn SvgPoseConstraint],
    ) {
        sample_clip_into_pose(rig, clip, sample_time, &mut self.pose_scratch);
        for c in constraints {
            c.apply(rig, &mut self.pose_scratch);
        }
        apply_pose_to_runtime_state(rig, &self.pose_scratch, runtime_scratch);

        let raw_outputs = runtime_scratch.resolve_to_outputs(rig);
        let mut tinted = Vec::with_capacity(raw_outputs.len());
        for out in raw_outputs {
            tinted.push(ResolvedNodeOutput {
                node_index: out.node_index,
                transform: out.transform,
                tint: RgbaColor::new(
                    out.tint.r * tint.r,
                    out.tint.g * tint.g,
                    out.tint.b * tint.b,
                    out.tint.a * tint.a,
                ),
                opacity: (out.opacity * opacity).clamp(0.0, 1.0),
                visible: out.visible,
            });
        }

        self.passes.push(OnionSkinPass {
            frame_offset,
            sample_time,
            tint,
            opacity,
            outputs: tinted,
        });
    }
}

fn resolve_onion_time(raw_t: f32, duration: f32, looping: bool) -> Option<f32> {
    if duration <= 0.0 {
        return Some(0.0);
    }
    if looping {
        Some(raw_t.rem_euclid(duration))
    } else if raw_t < 0.0 || raw_t > duration {
        None
    } else {
        Some(raw_t)
    }
}
