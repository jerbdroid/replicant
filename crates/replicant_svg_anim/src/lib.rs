//! Pure-Rust 2D SVG animation rig foundation for Replicant.
//!
//! Phase 1 provides:
//! - Stable rig-level identifiers (`ComponentId`, `SlotId`, `VariantId`, `SkinId`, `SocketId`, `AttachmentId`, `ClipId`).
//! - Immutable authored rig configuration (`SvgRigAsset`, `.svgrig.ron`) with convention-based
//!   SVG auto-discovery (`slot:<slot>/<variant>`, `pivot:<target>`).
//! - Structural rig & slot validation (`validate_rig`, `validate_rig_with_document`).
//! - Generation-keyed SVG binding cache (`ResolvedRigCache`) with fail-closed hot-reload diagnostics.
//! - Node-local pivot transform composition and document-space conjugation (`W_i * M * W_i^-1`).
//! - Multi-source visibility, mutually exclusive slot sets, and deterministic skin presets
//!   (`SvgRigRuntimeState`).

pub mod binding;
pub mod ids;
pub mod instance;
pub mod rig;
pub mod transform;
pub mod validation;
pub mod visibility;

pub use binding::{ResolvedComponentBinding, ResolvedRigCache, RigBindingDiagnostic};
pub use ids::{AttachmentId, ClipId, ComponentId, SkinId, SlotId, SocketId, VariantId};
pub use instance::{ComponentDirtyFlags, ResolvedNodeOutput, SvgRigRuntimeState};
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
