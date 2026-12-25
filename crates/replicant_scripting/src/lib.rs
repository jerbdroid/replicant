//! Host-side Rust scripting runtime abstraction, ECS [`ScriptData`] component,
//! [`ScriptHost`] resource, and [`StaticRuntime`] backend for Replicant.

pub mod component;
pub mod host;
pub mod runtime;

pub use component::{ScriptAttachment, ScriptData};
pub use host::{ScriptEvent, ScriptHost};
pub use runtime::{ScriptRuntime, StaticRuntime};

pub use replicant_script_sdk::{
    HasPropertySchema, PropertyFieldDesc, PropertyKind, PropertySchema, ScriptApp, ScriptBehavior,
    ScriptBehaviorSync, ScriptCommand, ScriptComponent, ScriptContext, ScriptEntity,
    ScriptEntitySnapshot, ScriptEntitySyncIn, ScriptError, ScriptEventEnvelope, ScriptFrameInput,
    ScriptFrameOutput, ScriptInputSnapshot, ScriptLogLevel, ScriptModuleInstance,
    ScriptModuleManifest, ScriptStage, ScriptTime, ScriptTransform, ScriptTypeKind,
    ScriptTypeManifest, ScriptValue, ScriptWorld, from_script_value, to_script_value,
};
