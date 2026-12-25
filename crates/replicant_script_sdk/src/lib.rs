//! Guest-facing Rust Scripting SDK for Replicant.
//!
//! Designed to compile cleanly for both `wasm32-unknown-unknown` (Editor / hot-reload)
//! and native targets (Static Native AOT shipping builds) with a unified hybrid API:
//! - **ECS-style**: user-defined [`ScriptComponent`]s + systems over [`ScriptWorld`].
//! - **Entity-attached behaviors**: [`ScriptBehavior`]s with [`ScriptContext`].

pub mod app;
pub mod behavior;
pub mod schema;
pub mod types;
pub mod value;
pub mod world;

pub use app::{ScriptApp, ScriptModuleInstance, ScriptStage};
pub use behavior::{ScriptBehavior, ScriptContext};
pub use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
pub use replicant_script_macros::{ScriptComponent as DeriveScriptComponent, ScriptProperties};
pub use schema::{
    HasPropertySchema, PropertyFieldDesc, PropertyKind, PropertySchema, ScriptComponent,
    ScriptModuleManifest, ScriptTypeKind, ScriptTypeManifest,
};
pub use types::{
    ScriptBehaviorSync, ScriptCommand, ScriptEntity, ScriptEntitySnapshot, ScriptEntitySyncIn,
    ScriptError, ScriptEventEnvelope, ScriptFrameInput, ScriptFrameOutput, ScriptInputSnapshot,
    ScriptLogLevel, ScriptTime, ScriptTransform,
};
pub use value::{ScriptValue, from_script_value, to_script_value};
pub use world::ScriptWorld;

/// Convenient prelude for user script crates.
pub mod prelude {
    pub use crate::app::{ScriptApp, ScriptStage};
    pub use crate::behavior::{ScriptBehavior, ScriptContext};
    pub use crate::schema::{HasPropertySchema, ScriptComponent};
    pub use crate::types::{
        ScriptEntity, ScriptEventEnvelope, ScriptInputSnapshot, ScriptLogLevel, ScriptTime,
        ScriptTransform,
    };
    pub use crate::value::{ScriptValue, from_script_value, to_script_value};
    pub use crate::world::ScriptWorld;
    pub use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
    pub use replicant_script_macros::{ScriptComponent, ScriptProperties};
    pub use serde::{Deserialize, Serialize};
}

/// Exports a script module registration function for both Static Native and WASM targets.
///
/// ```ignore
/// fn register(app: &mut ScriptApp) {
///     app.register_component::<Velocity>("game::Velocity");
/// }
/// replicant_script_sdk::export_script_module!(register);
/// ```
#[macro_export]
macro_rules! export_script_module {
    ($register_fn:path) => {
        /// Registers this script module statically into a native host [`ScriptApp`].
        pub fn register_static(app: &mut $crate::ScriptApp) {
            $register_fn(app);
        }
    };
}
