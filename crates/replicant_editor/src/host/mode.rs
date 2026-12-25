//! Play-In-Editor (PIE) execution mode and world snapshot/restore support.

use cerberus::ecs::{Entity, World};
use replicant::{
    AssetServer, SaveOptions, SceneDocument, SceneTypeRegistry, SpawnOptions, UnknownTypePolicy,
    save_world, spawn_scene, spawn_scene_with_assets,
};

/// Active editor simulation mode stored as an ECS resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EditorMode {
    /// Authoring mode: editor camera active, gizmos visible, simulation paused.
    #[default]
    Edit,
    /// Live Play-In-Editor simulation running.
    Play,
    /// Play-In-Editor simulation paused (supports single-frame stepping).
    Paused,
}

impl EditorMode {
    #[inline]
    #[must_use]
    pub const fn is_edit(self) -> bool {
        matches!(self, Self::Edit)
    }

    #[inline]
    #[must_use]
    pub const fn is_playing_or_paused(self) -> bool {
        matches!(self, Self::Play | Self::Paused)
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Edit => "Edit",
            Self::Play => "Playing",
            Self::Paused => "Paused",
        }
    }
}

/// In-memory snapshot of the edit-mode scene captured on Play start and restored on Stop.
pub struct PlaySessionSnapshot {
    pub document: SceneDocument,
}

impl PlaySessionSnapshot {
    /// Captures all non-[`Transient`] entities and registered resources from `world`.
    pub fn capture(world: &World) -> Result<Self, String> {
        let reg = world
            .resource::<SceneTypeRegistry>()
            .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
        let document =
            save_world(world, reg, &SaveOptions::default()).map_err(|e| e.to_string())?;

        Ok(Self { document })
    }

    /// Restores the snapshot into `world`, replacing all non-[`Transient`] entities.
    pub fn restore(&self, world: &mut World) -> Result<Vec<Entity>, String> {
        let reg = world
            .resource::<SceneTypeRegistry>()
            .cloned()
            .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
        let opts = SpawnOptions::replace().with_unknown_policy(UnknownTypePolicy::Ignore);
        let spawned = if let Some(asset_server) = world.remove_resource::<AssetServer>() {
            let res = spawn_scene_with_assets(
                world,
                &reg,
                &self.document,
                &opts,
                &asset_server,
                None,
                None,
            );
            world.insert_resource(asset_server);
            res.map_err(|e| e.to_string())?
        } else {
            spawn_scene(world, &reg, &self.document, &opts).map_err(|e| e.to_string())?
        };

        Ok(spawned.roots)
    }
}
