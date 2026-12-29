//! Play-In-Editor (PIE) execution mode and world snapshot/restore support.

use cerberus::ecs::{Entity, World};
use replicant::{
    AssetPath, AssetServer, IsolationPolicy, SaveOptions, SceneAssignment, SceneDocument, SceneId,
    SceneManager, SceneTypeRegistry, SpawnOptions, UnknownTypePolicy, save_world,
    scene_manager_lifecycle_system, spawn_scene, spawn_scene_with_assets,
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

/// In-memory snapshot of the edit-mode scene captured on Play start.
///
/// Used both for standalone snapshot/restore and to seed a dedicated Play-In-Editor (PIE)
/// [`SceneId`] isolation layer without disturbing the authored Edit scene.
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

    /// Captures only the entities and scene-scoped resources belonging to `scene_id`.
    pub fn capture_scene(world: &World, scene_id: SceneId) -> Result<Self, String> {
        let reg = world
            .resource::<SceneTypeRegistry>()
            .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
        let document =
            save_world(world, reg, &SaveOptions::scene(scene_id)).map_err(|e| e.to_string())?;
        Ok(Self { document })
    }

    /// Captures only `root` and its descendant subtree (for Play Focused Entity).
    pub fn capture_subtree(world: &World, root: Entity) -> Result<Self, String> {
        let reg = world
            .resource::<SceneTypeRegistry>()
            .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
        let mut opts = SaveOptions::subtree(root);
        opts.include_resources = false;
        let document = save_world(world, reg, &opts).map_err(|e| e.to_string())?;
        Ok(Self { document })
    }

    /// Spawns this snapshot into a brand-new dedicated [`SceneId`] isolation layer for
    /// non-destructive Play-In-Editor execution, returning `(pie_scene_id, roots)`.
    pub fn spawn_isolated_pie(
        &self,
        world: &mut World,
        source_scene: SceneId,
        source_path: Option<AssetPath>,
    ) -> Result<(SceneId, Vec<Entity>), String> {
        let reg = world
            .resource::<SceneTypeRegistry>()
            .cloned()
            .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;

        let (pie_scene, pie_layer, src_layer) = {
            let mgr = world
                .resource_mut::<SceneManager>()
                .ok_or_else(|| "SceneManager missing".to_string())?;
            let src_env = mgr.context(source_scene).map(|c| c.environment_3d);
            let src_amb = mgr.context(source_scene).map(|c| c.ambient_2d);
            let src_layer = mgr.layer_of(source_scene);
            let pie = mgr
                .create_empty("PIE", IsolationPolicy::Dedicated)
                .map_err(|e| e.to_string())?;
            if let Some(ctx) = mgr.context_mut(pie) {
                ctx.source_path = source_path;
                if let Some(env) = src_env {
                    ctx.environment_3d = env;
                }
                if let Some(amb) = src_amb {
                    ctx.ambient_2d = amb;
                }
            }
            let layer = mgr
                .layer_of(pie)
                .ok_or_else(|| "PIE layer missing".to_string())?;
            (pie, layer, src_layer)
        };

        let mut opts = SpawnOptions::default()
            .with_unknown_policy(UnknownTypePolicy::Ignore)
            .with_scene_assignment(SceneAssignment::new(pie_scene, pie_layer, true, true));
        opts.load_resources = false;

        let spawned = if let Some(mut asset_server) = world.remove_resource::<AssetServer>() {
            let fs = world.resource::<replicant::FileSystem>();
            let deps = super::preload_scene_prefabs_sync(
                &self.document.entities,
                &mut asset_server,
                fs,
                None,
            );
            let res = match deps {
                Ok(ref d) => spawn_scene_with_assets(
                    world,
                    &reg,
                    &self.document,
                    &opts,
                    &asset_server,
                    Some(d),
                    None,
                )
                .map_err(|e| e.to_string()),
                Err(e) => Err(e),
            };
            world.insert_resource(asset_server);
            res?
        } else {
            spawn_scene(world, &reg, &self.document, &opts).map_err(|e| e.to_string())?
        };

        // Remap cameras targeting the source Edit layer (including descendants expanded from
        // `PrefabRef`s) so they render the isolated PIE layer.
        if let Some(src_layer) = src_layer
            && src_layer != pie_layer
        {
            let mut seen = std::collections::HashSet::new();
            let mut stack: Vec<Entity> = spawned.entity_map.iter().map(|(_, e)| e).collect();
            while let Some(entity) = stack.pop() {
                if !world.is_alive(entity) || !seen.insert(entity) {
                    continue;
                }
                if let Some(children) = world.get::<replicant::Children>(entity) {
                    stack.extend(children.as_slice().iter().copied());
                }
                if let Some(cam) = world.get_mut::<replicant::Camera>(entity)
                    && cam.render_layers.contains(src_layer)
                {
                    cam.render_layers = cam.render_layers.without(src_layer).with(pie_layer);
                }
                if let Some(cam2d) = world.get_mut::<replicant::Camera2d>(entity)
                    && cam2d.render_layers.contains(src_layer)
                {
                    cam2d.render_layers = cam2d.render_layers.without(src_layer).with(pie_layer);
                }
            }
        }

        if let Some(mgr) = world.resource_mut::<SceneManager>()
            && let Some(ctx) = mgr.context_mut(pie_scene)
        {
            ctx.roots = spawned.roots.clone();
            ctx.entity_map = spawned.entity_map;
        }

        // Flush any pending lifecycle state immediately.
        scene_manager_lifecycle_system(world);
        Ok((pie_scene, spawned.roots))
    }

    /// Restores the snapshot into `world`, replacing all non-[`Transient`] entities.
    pub fn restore(&self, world: &mut World) -> Result<Vec<Entity>, String> {
        let reg = world
            .resource::<SceneTypeRegistry>()
            .cloned()
            .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
        let opts = SpawnOptions::replace().with_unknown_policy(UnknownTypePolicy::Ignore);
        let spawned = if let Some(mut asset_server) = world.remove_resource::<AssetServer>() {
            let fs = world.resource::<replicant::FileSystem>();
            let deps = super::preload_scene_prefabs_sync(
                &self.document.entities,
                &mut asset_server,
                fs,
                None,
            );
            let res = match deps {
                Ok(ref d) => spawn_scene_with_assets(
                    world,
                    &reg,
                    &self.document,
                    &opts,
                    &asset_server,
                    Some(d),
                    None,
                )
                .map_err(|e| e.to_string()),
                Err(e) => Err(e),
            };
            world.insert_resource(asset_server);
            res?
        } else {
            spawn_scene(world, &reg, &self.document, &opts).map_err(|e| e.to_string())?
        };

        Ok(spawned.roots)
    }
}
