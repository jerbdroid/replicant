//! Managed [`SceneAsset`], [`SceneAssetLoader`] for `replicant_assets::AssetServer`, and
//! [`PendingSceneInstance`] / [`pending_scene_spawn_system`] for async ECS scene instantiation.

use std::collections::{HashMap, HashSet};

use cerberus::ecs::{Entity, World};
use replicant_assets::{
    Asset, AssetDependency, AssetError, AssetLoader, AssetPath, AssetServer, GpuUploadContext,
    Handle, LoadContext, LoadState, LoadedDependencies, TextureAsset, UntypedHandle,
};

use super::asset_refs::{
    GltfSceneRef, RenderAssetBinding, TYPE_NAME_GLTF_SCENE_REF, TYPE_NAME_RENDER_ASSET_BINDING,
};
use super::builtins::{TYPE_NAME_SPRITE, TYPE_NAME_TILEMAP};
use super::entity_map::{EntityMap, Transient};
use super::error::SceneError;
use super::format::{SceneDocument, SerializedEntity};
use super::prefab::PrefabAsset;
use super::registry::SceneTypeRegistry;
use super::value::{SceneValue, from_scene_value};
use super::world_io::{SpawnMode, SpawnOptions, SpawnedScene, spawn_scene_with_assets};
use crate::audio::{
    AudioClipAsset, AudioSource, AudioStreamAsset, SoundCueAsset, TYPE_NAME_AUDIO_SOURCE,
};
use crate::scene::{TextureAtlas, Transform};

/// Managed ECS scene asset loaded asynchronously via [`AssetServer`].
///
/// Pure CPU asset (`upload_gpu` is a no-op) that retains strong [`UntypedHandle`]s to all
/// transitive dependencies (`GltfAsset`, etc.) declared in [`SceneAssetLoader::discover_dependencies`].
#[derive(Debug, Clone)]
pub struct SceneAsset {
    pub path: AssetPath,
    pub document: SceneDocument,
    pub dependencies: HashMap<AssetPath, UntypedHandle>,
}

impl Asset for SceneAsset {
    type Decoded = Self;

    fn upload_gpu(
        decoded: Self::Decoded,
        _existing: Option<&mut Self>,
        _ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError> {
        Ok(decoded)
    }
}

/// [`AssetLoader`] for `.rscene` and `.ron` scene documents on [`AssetServer`].
///
/// Automatically scans entities for [`RenderAssetBinding`] and [`GltfSceneRef`] components in
/// [`AssetLoader::discover_dependencies`] so `AssetServer` fetches and uploads all referenced
/// glTF scenes before the [`SceneAsset`] transitions to [`LoadState::Loaded`].
#[derive(Debug, Default, Clone, Copy)]
pub struct SceneAssetLoader;

impl SceneAssetLoader {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

pub(crate) fn collect_entities_dependencies(
    entities: &[SerializedEntity],
    ctx: &LoadContext,
) -> Result<Vec<AssetDependency>, AssetError> {
    let mut deps = Vec::new();
    let mut seen = HashSet::new();

    for entity in entities {
        if let Some(prefab_ref) = &entity.prefab {
            let uri = ctx.resolve_relative(&prefab_ref.path)?;
            let dep = AssetDependency::asset::<PrefabAsset>(AssetPath::from_uri(uri));
            if seen.insert(dep.clone()) {
                deps.push(dep);
            }
        }
        if let Some(val) = entity.components.get(TYPE_NAME_GLTF_SCENE_REF) {
            let gltf_ref: GltfSceneRef =
                from_scene_value(val).map_err(|e| AssetError::Decode(e.to_string()))?;
            let mut tmp = Vec::new();
            gltf_ref.collect_dependencies(ctx, &mut tmp)?;
            for dep in tmp {
                if seen.insert(dep.clone()) {
                    deps.push(dep);
                }
            }
        }
        if let Some(val) = entity.components.get(TYPE_NAME_RENDER_ASSET_BINDING) {
            let binding: RenderAssetBinding =
                from_scene_value(val).map_err(|e| AssetError::Decode(e.to_string()))?;
            let mut tmp = Vec::new();
            binding.collect_dependencies(ctx, &mut tmp)?;
            for dep in tmp {
                if seen.insert(dep.clone()) {
                    deps.push(dep);
                }
            }
        }
        if let Some(SceneValue::Map(map)) = entity.components.get(TYPE_NAME_SPRITE) {
            for field in ["texture", "normal_map"] {
                if let Some(SceneValue::String(path)) = map.get(field) {
                    let uri = ctx.resolve_relative(path)?;
                    let dep = AssetDependency::asset::<TextureAsset>(AssetPath::from_uri(uri));
                    if seen.insert(dep.clone()) {
                        deps.push(dep);
                    }
                }
            }
            if let Some(SceneValue::String(path)) = map.get("atlas") {
                let uri = ctx.resolve_relative(path)?;
                let dep = AssetDependency::asset::<TextureAtlas>(AssetPath::from_uri(uri));
                if seen.insert(dep.clone()) {
                    deps.push(dep);
                }
            }
        }
        if let Some(SceneValue::Map(map)) = entity.components.get(TYPE_NAME_TILEMAP)
            && let Some(SceneValue::Map(tileset)) = map.get("tileset")
            && let Some(SceneValue::String(path)) = tileset.get("texture")
        {
            let uri = ctx.resolve_relative(path)?;
            let dep = AssetDependency::asset::<TextureAsset>(AssetPath::from_uri(uri));
            if seen.insert(dep.clone()) {
                deps.push(dep);
            }
        }
        if let Some(val) = entity.components.get(TYPE_NAME_AUDIO_SOURCE) {
            let source: AudioSource =
                from_scene_value(val).map_err(|e| AssetError::Decode(e.to_string()))?;
            if !source.path.is_empty() {
                let uri = ctx.resolve_relative(&source.path)?;
                let asset_path = AssetPath::from_uri(uri);
                let lower = source.path.to_ascii_lowercase();
                let dep = if lower.ends_with(".rcue.ron") || lower.ends_with(".rcue") {
                    AssetDependency::asset::<SoundCueAsset>(asset_path)
                } else if source.streaming {
                    AssetDependency::asset::<AudioStreamAsset>(asset_path)
                } else {
                    AssetDependency::asset::<AudioClipAsset>(asset_path)
                };
                if seen.insert(dep.clone()) {
                    deps.push(dep);
                }
            }
        }
    }

    Ok(deps)
}

pub(crate) fn collect_document_dependencies(
    doc: &SceneDocument,
    ctx: &LoadContext,
) -> Result<Vec<AssetDependency>, AssetError> {
    collect_entities_dependencies(&doc.entities, ctx)
}

impl AssetLoader for SceneAssetLoader {
    type Asset = SceneAsset;

    fn extensions(&self) -> &[&str] {
        &["rscene", "ron"]
    }

    fn discover_dependencies(
        &self,
        bytes: &[u8],
        ctx: &LoadContext,
    ) -> Result<Vec<AssetDependency>, AssetError> {
        let text = std::str::from_utf8(bytes).map_err(|e| AssetError::Decode(e.to_string()))?;
        let doc = SceneDocument::from_ron(text).map_err(|e| AssetError::Decode(e.to_string()))?;
        collect_document_dependencies(&doc, ctx)
    }

    fn decode(
        &self,
        bytes: &[u8],
        deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<SceneAsset, AssetError> {
        let text = std::str::from_utf8(bytes).map_err(|e| AssetError::Decode(e.to_string()))?;
        let doc = SceneDocument::from_ron(text).map_err(|e| AssetError::Decode(e.to_string()))?;
        let declared = collect_document_dependencies(&doc, ctx)?;

        let mut dependencies = HashMap::with_capacity(declared.len());
        for dep in declared {
            if let AssetDependency::TypedAsset { path, .. } = dep {
                let handle = deps.untyped_handle(&path).cloned().ok_or_else(|| {
                    AssetError::Decode(format!("missing resolved scene dependency '{path}'"))
                })?;
                dependencies.insert(path, handle);
            }
        }

        Ok(SceneAsset {
            path: ctx.path().clone(),
            document: doc,
            dependencies,
        })
    }
}

/// Spawns a loaded [`SceneAsset`] into `world`, resolving all asset-backed components
/// (`RenderAssetBinding`, `GltfSceneRef`) against `asset_server`.
pub fn spawn_scene_asset(
    world: &mut World,
    registry: &SceneTypeRegistry,
    asset_server: &AssetServer,
    handle: &Handle<SceneAsset>,
    options: &SpawnOptions,
) -> Result<SpawnedScene, SceneError> {
    let asset = asset_server.get(handle.id()).ok_or_else(|| {
        SceneError::AssetResolution(format!(
            "SceneAsset {:?} is not loaded (state: {:?})",
            handle.id(),
            asset_server.state(handle.id())
        ))
    })?;
    spawn_scene_with_assets(
        world,
        registry,
        &asset.document,
        options,
        asset_server,
        Some(&asset.dependencies),
        Some(&asset.path),
    )
}

/// Component attached to an entity to asynchronously spawn a [`SceneAsset`] once it and all of
/// its transitive dependencies finish loading in [`AssetServer`].
///
/// Consumed by [`pending_scene_spawn_system`], which replaces it with [`SceneInstance`] (or
/// [`SceneLoadError`] on failure).
#[derive(Debug, Clone)]
pub struct PendingSceneInstance {
    pub handle: Handle<SceneAsset>,
    pub options: SpawnOptions,
}

impl PendingSceneInstance {
    #[must_use]
    pub fn new(handle: Handle<SceneAsset>) -> Self {
        Self {
            handle,
            options: SpawnOptions::default(),
        }
    }

    #[must_use]
    pub fn with_options(handle: Handle<SceneAsset>, options: SpawnOptions) -> Self {
        Self { handle, options }
    }
}

/// Runtime component attached to a spawned scene anchor entity by [`pending_scene_spawn_system`],
/// keeping the [`Handle<SceneAsset>`] alive for the lifetime of the scene.
#[derive(Debug, Clone)]
pub struct SceneInstance {
    pub handle: Handle<SceneAsset>,
    pub roots: Vec<Entity>,
    pub entity_map: EntityMap,
}

/// Component attached to a [`PendingSceneInstance`] entity if the [`SceneAsset`] failed to load
/// or failed to instantiate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneLoadError(pub String);

/// Exclusive Cerberus system (`&mut World`) that polls all [`PendingSceneInstance`] entities and
/// spawns any whose [`SceneAsset`] (and transitive dependencies) have finished loading.
///
/// Schedule after `asset_gpu_commit_system` / `asset_cpu_commit_system` and before
/// `propagate_transforms_system`.
pub fn pending_scene_spawn_system(world: &mut World) {
    // Collect pending entities first so we don't hold borrows across world mutations.
    let pending: Vec<(Entity, PendingSceneInstance)> = world
        .entity_records()
        .iter()
        .enumerate()
        .filter_map(|(idx, rec)| {
            if !rec.alive {
                return None;
            }
            let entity = Entity::new(idx as u32, rec.generation);
            world
                .get::<PendingSceneInstance>(entity)
                .cloned()
                .map(|p| (entity, p))
        })
        .collect();

    if pending.is_empty() {
        return;
    }

    let Some(asset_server) = world.remove_resource::<AssetServer>() else {
        return;
    };
    let Some(registry) = world.remove_resource::<SceneTypeRegistry>() else {
        world.insert_resource(asset_server);
        return;
    };

    for (entity, req) in pending {
        if !world.is_alive(entity) {
            continue;
        }

        if let Some(LoadState::Failed(err)) = asset_server.state(req.handle.id()) {
            let _ = world.remove_component::<PendingSceneInstance>(entity);
            let _ = world.add_component(entity, SceneLoadError(err.to_string()));
            continue;
        }

        if !asset_server.is_loaded_with_deps(req.handle.id()) {
            continue;
        }

        let mut opts = req.options;
        // For additive spawns, anchor roots under the requesting entity when it is a spatial
        // transform node (unless a custom parent was explicitly provided).
        if opts.mode == SpawnMode::Additive
            && opts.attach_to_parent.is_none()
            && world.has::<Transform>(entity)
        {
            opts.attach_to_parent = Some(entity);
        }

        // Remove PendingSceneInstance before spawning so Replace mode doesn't re-trigger.
        let _ = world.remove_component::<PendingSceneInstance>(entity);

        match spawn_scene_asset(world, &registry, &asset_server, &req.handle, &opts) {
            Ok(spawned) => {
                if world.is_alive(entity) {
                    let _ = world.add_component(
                        entity,
                        SceneInstance {
                            handle: req.handle,
                            roots: spawned.roots,
                            entity_map: spawned.entity_map,
                        },
                    );
                } else if opts.mode == SpawnMode::Replace {
                    // Anchor entity was cleared by Replace mode; spawn a Transient holder so
                    // the Handle<SceneAsset> remains alive.
                    world.register_tag::<Transient>();
                    let holder = world.spawn();
                    let _ = world.add_component(holder, Transient);
                    let _ = world.add_component(
                        holder,
                        SceneInstance {
                            handle: req.handle,
                            roots: spawned.roots,
                            entity_map: spawned.entity_map,
                        },
                    );
                }
            }
            Err(err) => {
                if world.is_alive(entity) {
                    let _ = world.add_component(entity, SceneLoadError(err.to_string()));
                }
            }
        }
    }

    world.insert_resource(registry);
    world.insert_resource(asset_server);
}
