//! `CollisionPlugin` and `CollisionDebugPlugin` wiring into `replicant_app`.

use replicant_app::{App, FixedUpdateSet, IntoSystemConfigs, Plugin, PostUpdateSet, ScheduleLabel};
use replicant_assets::AssetServer;

use crate::collision::bridge::{CollisionBridge2d, CollisionBridge3d};
use crate::collision::components::{Collider2d, Collider3d, CollisionEvent2d, CollisionEvent3d};
use crate::collision::debug_draw::{
    CollisionDebugConfig, draw_collision_debug_system, draw_collision_debug_with_assets_system,
};
use crate::collision::script_host::forward_collision_events_to_scripts_system;
use crate::collision::systems::{
    finalize_sync_and_sensors_2d_system, finalize_sync_and_sensors_2d_with_assets_system,
    finalize_sync_and_sensors_3d_system, snapshot_previous_transforms_system,
    sync_colliders_2d_system, sync_colliders_2d_with_assets_system, sync_colliders_3d_system,
};
use crate::console::CVarRegistry;
use crate::scene::{SceneTypeRegistry, propagate_transforms_system};

pub const TYPE_NAME_COLLIDER_2D: &str = "replicant::Collider2d";
pub const TYPE_NAME_COLLIDER_3D: &str = "replicant::Collider3d";

/// Registers 2D & 3D collision bridges, deterministic sensor events, `FixedUpdate` sync systems,
/// and RON scene serialization for `Collider2d` / `Collider3d`.
#[derive(Debug, Default, Clone, Copy)]
pub struct CollisionPlugin;

impl Plugin for CollisionPlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<CollisionBridge2d>() {
            app.insert_resource(CollisionBridge2d::new());
        }
        if !app.world().contains_resource::<CollisionBridge3d>() {
            app.insert_resource(CollisionBridge3d::new());
        }

        app.add_event::<CollisionEvent2d>()
            .add_event::<CollisionEvent3d>();

        // Register Collider2d & Collider3d in SceneTypeRegistry if present (idempotent).
        if let Some(reg) = app.world_mut().resource_mut::<SceneTypeRegistry>() {
            let _ = reg.register::<Collider2d>(TYPE_NAME_COLLIDER_2D);
            let _ = reg.register::<Collider3d>(TYPE_NAME_COLLIDER_3D);
        }

        let has_assets = app.world().contains_resource::<AssetServer>();

        // Strict FixedUpdate synchronization contract: runs on every fixed tick.
        // Propagate parent/child transforms before syncing colliders so child colliders
        // follow parent movement and reparenting on the very first fixed tick.
        if has_assets {
            app.add_systems(
                ScheduleLabel::FixedUpdate,
                (
                    snapshot_previous_transforms_system,
                    propagate_transforms_system,
                    sync_colliders_2d_with_assets_system,
                    sync_colliders_3d_system,
                )
                    .chain()
                    .in_set(FixedUpdateSet::PrePhysics),
            );

            app.add_systems(
                ScheduleLabel::FixedUpdate,
                (
                    propagate_transforms_system,
                    finalize_sync_and_sensors_2d_with_assets_system,
                    finalize_sync_and_sensors_3d_system,
                    forward_collision_events_to_scripts_system,
                )
                    .chain()
                    .in_set(FixedUpdateSet::PostSimulation),
            );
        } else {
            app.add_systems(
                ScheduleLabel::FixedUpdate,
                (
                    snapshot_previous_transforms_system,
                    propagate_transforms_system,
                    sync_colliders_2d_system,
                    sync_colliders_3d_system,
                )
                    .chain()
                    .in_set(FixedUpdateSet::PrePhysics),
            );

            app.add_systems(
                ScheduleLabel::FixedUpdate,
                (
                    propagate_transforms_system,
                    finalize_sync_and_sensors_2d_system,
                    finalize_sync_and_sensors_3d_system,
                    forward_collision_events_to_scripts_system,
                )
                    .chain()
                    .in_set(FixedUpdateSet::PostSimulation),
            );
        }
    }
}

/// Optional debug wireframe plugin for `CollisionBridge2d` & `CollisionBridge3d` layered on `DebugDraw`.
#[derive(Debug, Default, Clone, Copy)]
pub struct CollisionDebugPlugin {
    pub initial_config: CollisionDebugConfig,
}

impl CollisionDebugPlugin {
    #[must_use]
    pub fn enabled() -> Self {
        Self {
            initial_config: CollisionDebugConfig {
                enabled: true,
                ..Default::default()
            },
        }
    }
}

impl Plugin for CollisionDebugPlugin {
    fn build(&self, app: &mut App) {
        let initial = self.initial_config;
        if !app.world().contains_resource::<CollisionDebugConfig>() {
            app.insert_resource(initial);
        }

        if let Some(cvars) = app.world_mut().resource_mut::<CVarRegistry>() {
            cvars.register_with_hook(
                "collision.debug_draw",
                initial.enabled,
                "Enable or disable collision wireframe debug rendering",
                Some(Box::new(|world, val| {
                    if let Some(v) = val.as_bool() {
                        if let Some(cfg) = world.resource_mut::<CollisionDebugConfig>() {
                            cfg.enabled = v;
                        }
                    }
                })),
            );
        }

        if app.world().contains_resource::<AssetServer>() {
            app.add_systems(
                ScheduleLabel::PostUpdate,
                draw_collision_debug_with_assets_system.in_set(PostUpdateSet::BoundsAndSpatial),
            );
        } else {
            app.add_systems(
                ScheduleLabel::PostUpdate,
                draw_collision_debug_system.in_set(PostUpdateSet::BoundsAndSpatial),
            );
        }
    }
}
