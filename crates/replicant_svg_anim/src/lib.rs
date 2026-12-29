//! Pure-Rust 2D SVG animation rig and pose evaluation engine for Replicant.
//!
//! - **Phase 1 (Rig Foundation):** Stable IDs, `SvgRigAsset` (`.svgrig.ron`), SVG convention
//!   auto-discovery, structural validation, generation-keyed `ResolvedRigCache`, node-local
//!   pivot math (`W_i * M * W_i^-1`), multi-source visibility, validated slots, deterministic skins.
//! - **Phase 2 (Pose & Playback Core):** `SvgAnimClip` (`.svganim.ron`), per-segment
//!   `Step`/`Linear`/`Bezier` sampling, shortest-arc/continuous rotation, canonical seconds
//!   playback & multi-loop event generation, `SvgPose`, Override/Additive/discrete-priority
//!   layer blending, post-blend `SvgPoseConstraint` hook, and unified headless preview API.

pub mod binding;
pub mod clip;
pub mod evaluator;
pub mod ids;
pub mod instance;
pub mod playback;
pub mod pose;
pub mod rig;
pub mod transform;
pub mod validation;
pub mod visibility;

pub use binding::{ResolvedComponentBinding, ResolvedRigCache, RigBindingDiagnostic};
pub use clip::{
    CLIP_SCHEMA_VERSION, ClipIoError, EventKind, Interpolation, RotationMode, SvgAnimClip,
    SvgAnimEvent, SvgAnimTrack, SvgKeyframe, SvgTrackData, SvgTrackTarget,
    evaluate_cubic_bezier_easing, lerp_angle_shortest, lerp_rgba_linear, sample_color, sample_f32,
    sample_rotation, sample_stepped, sample_vec2, shortest_angle_delta,
};
pub use evaluator::{
    LayerBlendMode, PreviewOutput, SvgAnimLayer, SvgLayerTransition, SvgPoseEvaluator,
    apply_pose_to_runtime_state, evaluate_preview,
};
pub use ids::{AttachmentId, ClipId, ComponentId, SkinId, SlotId, SocketId, VariantId};
pub use instance::{ComponentDirtyFlags, ResolvedNodeOutput, SvgRigRuntimeState};
pub use playback::{
    DiscreteSwitchPolicy, EventFilter, FiredAnimEvent, SeekMode, SvgPlaybackState,
    advance_playback, seek_playback,
};
pub use pose::{
    NoOpConstraint, SvgComponentPose, SvgPose, SvgPoseConstraint, blend_additive_pose,
    blend_override_pose, sample_clip_into_pose,
};
pub use rig::{
    AttachmentVisibilityPolicy, RIG_SCHEMA_VERSION, RgbaColor, RigIoError, SvgNodeBinding,
    SvgRigAsset, SvgRigComponent, SvgSkin, SvgSlot, SvgSlotVariant, SvgSocket, Transform2D,
};
pub use transform::{
    SINGULAR_DET_EPSILON, compose_local_animation_transform, conjugate_to_document_delta,
    invert_affine2_checked,
};
pub use validation::{
    RigDiagnosticSeverity, RigValidationDiagnostic, validate_rig, validate_rig_with_document,
};
pub use visibility::{SvgComponentTint, SvgComponentVisibility, SvgSlotSelection};
