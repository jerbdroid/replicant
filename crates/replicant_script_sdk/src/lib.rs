//! Guest-facing Rust Scripting SDK for Replicant.
//!
//! Designed to compile cleanly for both `wasm32-unknown-unknown` (Editor / hot-reload)
//! and native targets (Static Native AOT shipping builds) with a unified hybrid API:
//! - **ECS-style**: user-defined [`ScriptComponent`]s + systems over [`ScriptWorld`].
//! - **Entity-attached behaviors**: [`ScriptBehavior`]s with [`ScriptContext`].

#[cfg(test)]
extern crate self as replicant_script_sdk;

pub mod app;
pub mod audio;
pub mod behavior;
pub mod collision;
pub mod query;
pub mod schema;
pub(crate) mod storage;
pub mod svg_anim;
pub mod types;
pub mod value;
pub mod wasm_abi;
pub mod world;

pub use app::{ScriptApp, ScriptModuleInstance, ScriptStage};
pub use audio::{
    AUDIO_COMMAND_CHANNEL, AUDIO_EVENT_CHANNEL, ScriptAudioBus, ScriptAudioCommand,
    ScriptAudioEvent, ScriptUnloadedAssetPolicy, ScriptVoiceId,
};
pub use behavior::{ScriptBehavior, ScriptContext};
pub use collision::{
    COLLISION_EVENT_2D_ENTER, COLLISION_EVENT_2D_EXIT, COLLISION_EVENT_2D_STAY,
    COLLISION_EVENT_3D_ENTER, COLLISION_EVENT_3D_EXIT, COLLISION_EVENT_3D_STAY, ScriptCollider2d,
    ScriptCollider3d, ScriptCollisionError, ScriptCollisionHost, ScriptCollisionRequest,
    ScriptCollisionResponse, ScriptEntityMoveAndSlide2d, ScriptEntityMoveAndSlide3d,
    ScriptGroundState2d, ScriptGroundState3d, ScriptMoveAndSlide2d, ScriptMoveAndSlide3d,
    ScriptQueryFilter, ScriptRayHit2d, ScriptRayHit3d, ScriptShape2d, ScriptShape3d,
    ScriptSlideResult2d, ScriptSlideResult3d, ScriptSweepHit2d, ScriptSweepHit3d,
    ScriptSweepStatus, ScriptTriggerEvent, ScriptTriggerExitReason,
};
pub use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
pub use query::{Mut, QueryIter, ReadOnlyWorldQuery, With, Without, WorldQuery};
pub use replicant_script_macros::{
    ScriptComponent as DeriveScriptComponent, ScriptProperties, script_system,
};
pub use schema::{
    HasPropertySchema, PropertyFieldDesc, PropertyKind, PropertySchema, ScriptComponent,
    ScriptComponentDomain, ScriptModuleManifest, ScriptTypeKind, ScriptTypeManifest,
};
pub use svg_anim::{
    SVG_ANIM_COMMAND_CHANNEL, SVG_ANIM_EVENT_CHANNEL, ScriptSvgAnimCommand, ScriptSvgAnimEvent,
};
pub use types::{
    SCENE_EVENT_TRANSITION_CANCELLED, SCENE_EVENT_TRANSITION_COMPLETED,
    SCENE_EVENT_TRANSITION_FAILED, SCENE_EVENT_TRANSITION_STARTED, SCRIPT_PROTOCOL_VERSION,
    ScriptBehaviorSync, ScriptCommand, ScriptEntity, ScriptEntityHydrate, ScriptEntitySnapshot,
    ScriptEntitySyncIn, ScriptError, ScriptEventEnvelope, ScriptFrameInput, ScriptFrameOutput,
    ScriptInputSnapshot, ScriptLogLevel, ScriptSceneState, ScriptSceneTransition,
    ScriptSceneTransitionEvent, ScriptSceneTransitionStatus, ScriptTime, ScriptTransform,
};
pub use value::{ScriptValue, from_script_value, to_script_value};
pub use world::ScriptWorld;

/// Convenient prelude for user script crates.
pub mod prelude {
    pub use crate::app::{ScriptApp, ScriptStage};
    pub use crate::audio::{
        AUDIO_COMMAND_CHANNEL, AUDIO_EVENT_CHANNEL, ScriptAudioBus, ScriptAudioCommand,
        ScriptAudioEvent, ScriptUnloadedAssetPolicy, ScriptVoiceId,
    };
    pub use crate::behavior::{ScriptBehavior, ScriptContext};
    pub use crate::collision::{
        COLLISION_EVENT_2D_ENTER, COLLISION_EVENT_2D_EXIT, COLLISION_EVENT_2D_STAY,
        COLLISION_EVENT_3D_ENTER, COLLISION_EVENT_3D_EXIT, COLLISION_EVENT_3D_STAY,
        ScriptCollider2d, ScriptCollider3d, ScriptCollisionError, ScriptEntityMoveAndSlide2d,
        ScriptEntityMoveAndSlide3d, ScriptGroundState2d, ScriptGroundState3d,
        ScriptMoveAndSlide2d, ScriptMoveAndSlide3d, ScriptQueryFilter, ScriptRayHit2d,
        ScriptRayHit3d, ScriptShape2d, ScriptShape3d, ScriptSlideResult2d, ScriptSlideResult3d,
        ScriptSweepHit2d, ScriptSweepHit3d, ScriptSweepStatus, ScriptTriggerEvent,
        ScriptTriggerExitReason,
    };
    pub use crate::query::{Mut, With, Without};
    pub use crate::schema::{HasPropertySchema, ScriptComponent, ScriptComponentDomain};
    pub use crate::svg_anim::{
        SVG_ANIM_COMMAND_CHANNEL, SVG_ANIM_EVENT_CHANNEL, ScriptSvgAnimCommand, ScriptSvgAnimEvent,
    };
    pub use crate::types::{
        SCENE_EVENT_TRANSITION_CANCELLED, SCENE_EVENT_TRANSITION_COMPLETED,
        SCENE_EVENT_TRANSITION_FAILED, SCENE_EVENT_TRANSITION_STARTED, ScriptEntity,
        ScriptEventEnvelope, ScriptInputSnapshot, ScriptLogLevel, ScriptSceneState,
        ScriptSceneTransition, ScriptSceneTransitionEvent, ScriptSceneTransitionStatus, ScriptTime,
        ScriptTransform,
    };
    pub use crate::value::{ScriptValue, from_script_value, to_script_value};
    pub use crate::world::ScriptWorld;
    pub use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
    pub use replicant_script_macros::{ScriptComponent, ScriptProperties, script_system};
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

        #[cfg(target_arch = "wasm32")]
        #[unsafe(no_mangle)]
        pub extern "C" fn replicant_alloc(len: u32) -> u32 {
            $crate::wasm_abi::guest_alloc(len)
        }

        #[cfg(target_arch = "wasm32")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn replicant_dealloc(ptr: u32, len: u32) {
            unsafe { $crate::wasm_abi::guest_dealloc(ptr, len) }
        }

        #[cfg(target_arch = "wasm32")]
        #[unsafe(no_mangle)]
        pub extern "C" fn replicant_protocol_version() -> u32 {
            $crate::wasm_abi::guest_protocol_version()
        }

        #[cfg(target_arch = "wasm32")]
        #[unsafe(no_mangle)]
        pub extern "C" fn replicant_init() -> i32 {
            $crate::wasm_abi::guest_init($register_fn)
        }

        #[cfg(target_arch = "wasm32")]
        #[unsafe(no_mangle)]
        pub extern "C" fn replicant_manifest() -> u64 {
            $crate::wasm_abi::guest_manifest()
        }

        #[cfg(target_arch = "wasm32")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn replicant_sync_in(ptr: u32, len: u32) -> i32 {
            unsafe { $crate::wasm_abi::guest_sync_in(ptr, len) }
        }

        #[cfg(target_arch = "wasm32")]
        #[unsafe(no_mangle)]
        pub extern "C" fn replicant_step_fixed(dt: f32) -> i32 {
            $crate::wasm_abi::guest_step_fixed(dt)
        }

        #[cfg(target_arch = "wasm32")]
        #[unsafe(no_mangle)]
        pub extern "C" fn replicant_step_update(dt: f32) -> i32 {
            $crate::wasm_abi::guest_step_update(dt)
        }

        #[cfg(target_arch = "wasm32")]
        #[unsafe(no_mangle)]
        pub extern "C" fn replicant_sync_out() -> u64 {
            $crate::wasm_abi::guest_sync_out()
        }

        #[cfg(target_arch = "wasm32")]
        #[unsafe(no_mangle)]
        pub extern "C" fn replicant_snapshot_state() -> u64 {
            $crate::wasm_abi::guest_snapshot_state()
        }

        #[cfg(target_arch = "wasm32")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn replicant_restore_state(ptr: u32, len: u32) -> i32 {
            unsafe { $crate::wasm_abi::guest_restore_state(ptr, len) }
        }

        #[cfg(target_arch = "wasm32")]
        #[unsafe(no_mangle)]
        pub extern "C" fn replicant_last_error() -> u64 {
            $crate::wasm_abi::guest_last_error()
        }
    };
}

/// Includes the `replicant_script_build`-generated module declarations and registration
/// function, then exports the script module for both Static Native and WASM targets.
///
/// With this macro in `scripts/src/lib.rs` and `replicant_script_build::generate()` in
/// `scripts/build.rs`, adding, removing, or renaming script files, `ScriptComponent`s,
/// `ScriptBehavior`s, and `#[script_system]` functions requires no manual edits to `lib.rs`.
///
/// ```ignore
/// // scripts/src/lib.rs
/// replicant_script_sdk::auto_script_module!();
/// ```
///
/// You can also pass an optional extra registration function to run after auto-registration:
///
/// ```ignore
/// fn extra_register(app: &mut replicant_script_sdk::ScriptApp) {
///     // custom manual registration
/// }
/// replicant_script_sdk::auto_script_module!(extra_register);
/// ```
#[macro_export]
macro_rules! auto_script_module {
    () => {
        include!(concat!(env!("OUT_DIR"), "/replicant_auto_registry.rs"));
        $crate::export_script_module!(__replicant_auto_register);
    };
    ($extra_register:path) => {
        include!(concat!(env!("OUT_DIR"), "/replicant_auto_registry.rs"));
        fn __replicant_combined_register(app: &mut $crate::ScriptApp) {
            __replicant_auto_register(app);
            $extra_register(app);
        }
        $crate::export_script_module!(__replicant_combined_register);
    };
}
