//! Host-side Rust scripting runtime abstraction, ECS [`ScriptData`] component,
//! [`ScriptHost`] resource, [`StaticRuntime`], [`WasmRuntime`], and [`ScriptModuleAsset`].

pub mod asset;
pub mod builder;
pub mod component;
pub mod host;
pub mod runtime;
#[cfg(feature = "wasm")]
pub mod wasm_runtime;

pub use asset::{ScriptModuleAsset, ScriptModuleAssetLoader};
pub use builder::{
    ScriptBuildConfig, ScriptBuildDiagnostic, ScriptBuildHandle, ScriptBuildResult,
    ScriptBuildRunner,
};
pub use component::{ScriptAttachment, ScriptData};
pub use host::{ScriptEvent, ScriptHost, ScriptReloadEvent};
pub use runtime::{ScriptRuntime, StaticRuntime};
#[cfg(feature = "wasm")]
pub use wasm_runtime::WasmRuntime;

pub use replicant_script_sdk::{
    HasPropertySchema, Mut, PropertyFieldDesc, PropertyKind, PropertySchema, QueryIter,
    ReadOnlyWorldQuery, ScriptApp, ScriptBehavior, ScriptBehaviorSync, ScriptCommand,
    ScriptComponent, ScriptComponentDomain, ScriptContext, ScriptEntity, ScriptEntityHydrate,
    ScriptEntitySnapshot, ScriptEntitySyncIn, ScriptError, ScriptEventEnvelope, ScriptFrameInput,
    ScriptFrameOutput, ScriptInputSnapshot, ScriptLogLevel, ScriptModuleInstance,
    ScriptModuleManifest, ScriptStage, ScriptTime, ScriptTransform, ScriptTypeKind,
    ScriptTypeManifest, ScriptValue, ScriptWorld, With, Without, WorldQuery, from_script_value,
    to_script_value,
};
