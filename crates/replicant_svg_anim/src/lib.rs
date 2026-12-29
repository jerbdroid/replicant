//! Pure-Rust 2D SVG animation rig, pose evaluation, state machine, IK/constraints,
//! onion skinning, and compiled `.postcard` asset pipeline for Replicant.

pub mod binding;
pub mod clip;
pub mod compiled;
pub mod constraints;
pub mod evaluator;
pub mod graph;
pub mod ids;
pub mod instance;
pub mod onion_skin;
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
pub use compiled::{
    COMPILED_FORMAT_VERSION, COMPILED_MAGIC, CompiledAssetError, CompiledSvgClip, CompiledSvgGraph,
    CompiledSvgRig, compile_clip_to_postcard, compile_graph_to_postcard, compile_rig_to_postcard,
    decode_compiled_clip, decode_compiled_graph, decode_compiled_rig, fnv1a_64,
};
pub use constraints::{
    AimConstraint, TwoBoneIkConstraint, TwoBoneIkSolution, solve_two_bone_ik_2d,
};
pub use evaluator::{
    LayerBlendMode, PreviewOutput, SvgAnimLayer, SvgLayerTransition, SvgPoseEvaluator,
    apply_pose_to_runtime_state, evaluate_preview,
};
pub use graph::{
    AnimCondition, AnimParamValue, GRAPH_SCHEMA_VERSION, GraphIoError, SvgAnimGraph,
    SvgGraphController, SvgGraphLayer, SvgGraphState, SvgGraphTransition,
};
pub use ids::{
    AttachmentId, ClipId, ComponentId, GraphStateId, SkinId, SlotId, SocketId, VariantId,
};
pub use instance::{ComponentDirtyFlags, ResolvedNodeOutput, SvgRigRuntimeState};
pub use onion_skin::{OnionSkinConfig, OnionSkinEvaluator, OnionSkinPass};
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
