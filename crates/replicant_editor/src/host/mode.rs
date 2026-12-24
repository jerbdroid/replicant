//! Play-In-Editor (PIE) execution mode and world snapshot/restore support.

use std::collections::HashMap;

use cerberus::ecs::{Entity, World};
use replicant::{
    SaveOptions, SceneDocument, SceneTypeRegistry, SpawnOptions, Sprite, Transient,
    UnknownTypePolicy, save_world, spawn_scene,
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
    /// Runtime `Sprite` components keyed by entity index order in `document.entities`,
    /// preserved across PIE since `Sprite` holds runtime handles outside `SceneTypeRegistry`.
    pub sprites_by_order: HashMap<usize, Sprite>,
}

impl PlaySessionSnapshot {
    /// Captures all non-[`Transient`] entities and registered resources from `world`.
    pub fn capture(world: &World) -> Result<Self, String> {
        let reg = world
            .resource::<SceneTypeRegistry>()
            .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
        let document =
            save_world(world, reg, &SaveOptions::default()).map_err(|e| e.to_string())?;

        // Match `save_world`'s entity ordering (alive non-Transient entities in record order).
        let mut sprites_by_order = HashMap::new();
        let mut order_idx = 0usize;
        for (idx, rec) in world.entity_records().iter().enumerate() {
            if !rec.alive {
                continue;
            }
            let e = Entity::new(idx as u32, rec.generation);
            if world.has::<Transient>(e) {
                continue;
            }
            if let Some(sprite) = world.get::<Sprite>(e) {
                sprites_by_order.insert(order_idx, sprite.clone());
            }
            order_idx += 1;
        }

        Ok(Self {
            document,
            sprites_by_order,
        })
    }

    /// Restores the snapshot into `world`, replacing all non-[`Transient`] entities.
    pub fn restore(&self, world: &mut World) -> Result<Vec<Entity>, String> {
        let reg = world
            .resource::<SceneTypeRegistry>()
            .cloned()
            .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
        let opts = SpawnOptions::replace().with_unknown_policy(UnknownTypePolicy::Ignore);
        let spawned = spawn_scene(world, &reg, &self.document, &opts).map_err(|e| e.to_string())?;

        for (order_idx, serialized) in self.document.entities.iter().enumerate() {
            if let Some(sprite) = self.sprites_by_order.get(&order_idx)
                && let Some(entity) = spawned.entity_map.get_entity(serialized.id)
                && !world.has::<Sprite>(entity)
            {
                let _ = world.add_component(entity, sprite.clone());
            }
        }

        Ok(spawned.roots)
    }
}
