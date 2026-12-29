//! Evaluated animation pose (`SvgPose`), deterministic property-level blending
//! (Override, Additive, and discrete priority), and post-blend Constraint hooks.

use glam::Vec2;

use crate::clip::{
    SvgAnimClip, SvgTrackData, SvgTrackTarget, lerp_angle_shortest, lerp_rgba_linear, sample_color,
    sample_f32, sample_rotation, sample_stepped, sample_vec2,
};
use crate::ids::VariantId;
use crate::rig::{RgbaColor, SvgRigAsset, Transform2D};

/// Evaluated per-component animation properties before renderer synchronization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SvgComponentPose {
    pub transform: Transform2D,
    pub opacity: f32,
    pub tint: RgbaColor,
    /// Authored discrete visibility override (`None` = unauthored by animation).
    pub visibility: Option<bool>,
    /// Tracks whether any active layer authored transform/opacity/tint so unauthored
    /// properties fall back cleanly rather than overwriting lower layers or defaults.
    pub has_translation: bool,
    pub has_rotation: bool,
    pub has_scale: bool,
    pub has_opacity: bool,
    pub has_tint: bool,
}

impl SvgComponentPose {
    pub const REST: Self = Self {
        transform: Transform2D::IDENTITY,
        opacity: 1.0,
        tint: RgbaColor::WHITE,
        visibility: None,
        has_translation: false,
        has_rotation: false,
        has_scale: false,
        has_opacity: false,
        has_tint: false,
    };
}

impl Default for SvgComponentPose {
    fn default() -> Self {
        Self::REST
    }
}

/// Authoritative evaluated animation pose for an [`SvgRigAsset`].
///
/// Decoupled from `SvgNodeOverrides` so the same evaluated pose feeds runtime
/// rendering, editor preview, socket resolution, constraints, and golden-pose tests.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SvgPose {
    /// Dense-indexed parallel to `SvgRigAsset::components`.
    pub components: Vec<SvgComponentPose>,
    /// Dense-indexed parallel to `SvgRigAsset::slots`.
    /// - `None` = unauthored by animation (falls back to runtime/skin/default).
    /// - `Some(None)` = animation explicitly hides the entire slot.
    /// - `Some(Some(vid))` = animation selects variant `vid`.
    pub slots: Vec<Option<Option<VariantId>>>,
}

impl SvgPose {
    /// Allocates a rest pose sized to `rig`.
    #[must_use]
    pub fn new(rig: &SvgRigAsset) -> Self {
        Self {
            components: vec![SvgComponentPose::REST; rig.components.len()],
            slots: vec![None; rig.slots.len()],
        }
    }

    /// Resizes only if needed and resets every entry to rest (zero allocations in steady state).
    pub fn reset_for_rig(&mut self, rig: &SvgRigAsset) {
        self.components.resize(rig.components.len(), SvgComponentPose::REST);
        self.components.fill(SvgComponentPose::REST);
        self.slots.resize(rig.slots.len(), None);
        self.slots.fill(None);
    }

    /// Copies `src` into `self` without reallocating when capacities already match.
    pub fn copy_from(&mut self, src: &Self) {
        self.components.clear();
        self.components.extend_from_slice(&src.components);
        self.slots.clear();
        self.slots.extend_from_slice(&src.slots);
    }
}

/// Post-blend constraint extension point (v1 pass-through; future 2-bone IK, aim, look-at).
///
/// Constraints mutate the evaluated [`SvgPose`] without mutating authored clips or rigs.
pub trait SvgPoseConstraint: Send + Sync {
    fn apply(&self, rig: &SvgRigAsset, pose: &mut SvgPose);
}

/// Default no-op constraint for v1.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoOpConstraint;

impl SvgPoseConstraint for NoOpConstraint {
    fn apply(&self, _rig: &SvgRigAsset, _pose: &mut SvgPose) {}
}

/// Samples `clip` at `time` into `out_pose` (resetting `out_pose` first, zero allocations).
pub fn sample_clip_into_pose(
    rig: &SvgRigAsset,
    clip: &SvgAnimClip,
    time: f32,
    out_pose: &mut SvgPose,
) {
    out_pose.reset_for_rig(rig);

    for track in &clip.tracks {
        match track.target {
            SvgTrackTarget::Component(comp_id) => {
                let Some(c_idx) = rig.component_index(comp_id) else {
                    continue;
                };
                let dst = &mut out_pose.components[c_idx];
                match &track.data {
                    SvgTrackData::Translation(keys) => {
                        if let Some(v) = sample_vec2(keys, time) {
                            dst.transform.translation = v;
                            dst.has_translation = true;
                        }
                    }
                    SvgTrackData::Rotation { mode, keys } => {
                        if let Some(r) = sample_rotation(keys, *mode, time) {
                            dst.transform.rotation = r;
                            dst.has_rotation = true;
                        }
                    }
                    SvgTrackData::Scale(keys) => {
                        if let Some(s) = sample_vec2(keys, time) {
                            dst.transform.scale = s;
                            dst.has_scale = true;
                        }
                    }
                    SvgTrackData::Opacity(keys) => {
                        if let Some(o) = sample_f32(keys, time) {
                            dst.opacity = o.clamp(0.0, 1.0);
                            dst.has_opacity = true;
                        }
                    }
                    SvgTrackData::Tint(keys) => {
                        if let Some(c) = sample_color(keys, time) {
                            dst.tint = c;
                            dst.has_tint = true;
                        }
                    }
                    SvgTrackData::Visibility(keys) => {
                        if let Some(vis) = sample_stepped(keys, time) {
                            dst.visibility = Some(vis);
                        }
                    }
                    SvgTrackData::SlotVariant(_) => {}
                }
            }
            SvgTrackTarget::Slot(slot_id) => {
                let Some(s_idx) = rig.slot_index(slot_id) else {
                    continue;
                };
                if let SvgTrackData::SlotVariant(keys) = &track.data
                    && let Some(variant) = sample_stepped(keys, time)
                {
                    out_pose.slots[s_idx] = Some(variant);
                }
            }
        }
    }
}

/// Blends `src` into `dst` using Override semantics with weight `w in [0, 1]`.
///
/// - Continuous properties blend toward `src` by `w` when authored in `src`.
/// - Discrete properties (`visibility`, `slots`) are owned by `src` (higher-priority layer)
///   when `discrete_takes_ownership` is `true` and `src` authors a value.
pub fn blend_override_pose(
    dst: &mut SvgPose,
    src: &SvgPose,
    weight: f32,
    component_mask: Option<&[bool]>,
    slot_mask: Option<&[bool]>,
    discrete_takes_ownership: bool,
) {
    let w = weight.clamp(0.0, 1.0);
    if w <= 0.0 {
        return;
    }

    let comp_count = dst.components.len().min(src.components.len());
    for i in 0..comp_count {
        if let Some(mask) = component_mask
            && !mask.get(i).copied().unwrap_or(false)
        {
            continue;
        }
        let s = &src.components[i];
        let d = &mut dst.components[i];

        if s.has_translation {
            d.transform.translation = d.transform.translation.lerp(s.transform.translation, w);
            d.has_translation = true;
        }
        if s.has_rotation {
            d.transform.rotation = lerp_angle_shortest(d.transform.rotation, s.transform.rotation, w);
            d.has_rotation = true;
        }
        if s.has_scale {
            d.transform.scale = d.transform.scale.lerp(s.transform.scale, w);
            d.has_scale = true;
        }
        if s.has_opacity {
            d.opacity = (d.opacity + (s.opacity - d.opacity) * w).clamp(0.0, 1.0);
            d.has_opacity = true;
        }
        if s.has_tint {
            d.tint = lerp_rgba_linear(d.tint, s.tint, w);
            d.has_tint = true;
        }
        if discrete_takes_ownership && s.visibility.is_some() {
            d.visibility = s.visibility;
        }
    }

    if discrete_takes_ownership {
        let slot_count = dst.slots.len().min(src.slots.len());
        for i in 0..slot_count {
            if let Some(mask) = slot_mask
                && !mask.get(i).copied().unwrap_or(false)
            {
                continue;
            }
            if src.slots[i].is_some() {
                dst.slots[i] = src.slots[i];
            }
        }
    }
}

/// Blends `src` additively onto `dst` relative to `ref_pose` with weight `w in [0, 1]`.
///
/// - Translation: `P_cur + w * (P_src - P_ref)`
/// - Rotation: `R_cur + w * (R_src - R_ref)`
/// - Scale: multiplicative `S_cur * (S_src / S_ref)^w` (safe-guarded for `|S_ref| <= 1e-6`)
/// - Opacity: `(O_cur + w * (O_src - O_ref)).clamp(0, 1)`
/// - Tint: linear RGBA additive delta clamped `>= 0.0`
/// - Discrete properties (`visibility`, `slots`) are NOT additively blended.
pub fn blend_additive_pose(
    dst: &mut SvgPose,
    src: &SvgPose,
    ref_pose: &SvgPose,
    weight: f32,
    component_mask: Option<&[bool]>,
) {
    let w = weight.clamp(0.0, 1.0);
    if w <= 0.0 {
        return;
    }

    let comp_count = dst
        .components
        .len()
        .min(src.components.len())
        .min(ref_pose.components.len());
    for i in 0..comp_count {
        if let Some(mask) = component_mask
            && !mask.get(i).copied().unwrap_or(false)
        {
            continue;
        }
        let s = &src.components[i];
        let r = &ref_pose.components[i];
        let d = &mut dst.components[i];

        if s.has_translation {
            d.transform.translation += (s.transform.translation - r.transform.translation) * w;
            d.has_translation = true;
        }
        if s.has_rotation {
            d.transform.rotation += (s.transform.rotation - r.transform.rotation) * w;
            d.has_rotation = true;
        }
        if s.has_scale {
            d.transform.scale = Vec2::new(
                additive_scale_axis(d.transform.scale.x, s.transform.scale.x, r.transform.scale.x, w),
                additive_scale_axis(d.transform.scale.y, s.transform.scale.y, r.transform.scale.y, w),
            );
            d.has_scale = true;
        }
        if s.has_opacity {
            d.opacity = (d.opacity + (s.opacity - r.opacity) * w).clamp(0.0, 1.0);
            d.has_opacity = true;
        }
        if s.has_tint {
            d.tint = RgbaColor::new(
                (d.tint.r + (s.tint.r - r.tint.r) * w).max(0.0),
                (d.tint.g + (s.tint.g - r.tint.g) * w).max(0.0),
                (d.tint.b + (s.tint.b - r.tint.b) * w).max(0.0),
                (d.tint.a + (s.tint.a - r.tint.a) * w).clamp(0.0, 1.0),
            );
            d.has_tint = true;
        }
    }
}

#[inline]
fn additive_scale_axis(cur: f32, src: f32, ref_val: f32, w: f32) -> f32 {
    if ref_val.abs() <= 1e-6 {
        return cur;
    }
    let ratio = src / ref_val;
    if ratio > 0.0 {
        cur * ratio.powf(w)
    } else {
        // Fallback linear blend for sign-flipping additive scale.
        cur * (1.0 + (ratio - 1.0) * w)
    }
}
