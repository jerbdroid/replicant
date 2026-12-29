//! ECS integration for Replicant's 2D & 3D Collision & Spatial Query Engine.
//!
//! Provides:
//! - [`Collider2d`] / [`Collider3d`] serializable ECS components
//! - [`CollisionBridge2d`] / [`CollisionBridge3d`] resources (`Entity <-> ColliderHandle` + `CollisionWorld` + `SensorState`)
//! - [`CollisionEvent2d`] / [`CollisionEvent3d`] deterministically sorted sensor events
//! - [`CollisionPlugin`] wired into `FixedUpdateSet::PrePhysics` and `FixedUpdateSet::PostSimulation`
//! - [`CollisionDebugPlugin`] wireframe visualization via `DebugDraw` and `collision.debug_draw` CVar

pub mod bridge;
pub mod components;
pub mod debug_draw;
pub mod plugin;
pub mod script_host;
pub mod systems;

pub use bridge::{
    CollisionBridge2d, CollisionBridge3d, entity_owner_id, global_transform_to_pose_2d,
    global_transform_to_pose_3d, isolation_from_layer, transform_to_pose_2d, transform_to_pose_3d,
};
pub use components::{
    Collider2d, Collider3d, CollisionEvent2d, CollisionEvent3d, PreviousTransform,
    SpriteColliderFit,
};
pub use debug_draw::{
    CollisionDebugConfig, draw_collision_debug_system, draw_collision_debug_with_assets_system,
};
pub use plugin::{
    CollisionDebugPlugin, CollisionPlugin, TYPE_NAME_COLLIDER_2D, TYPE_NAME_COLLIDER_3D,
};
pub use script_host::{EngineCollisionScriptHost, forward_collision_events_to_scripts_system};
pub use systems::{
    finalize_sync_and_sensors_2d_system, finalize_sync_and_sensors_2d_with_assets_system,
    finalize_sync_and_sensors_3d_system, snapshot_previous_transforms_system,
    sync_colliders_2d_system, sync_colliders_2d_with_assets_system, sync_colliders_3d_system,
};
