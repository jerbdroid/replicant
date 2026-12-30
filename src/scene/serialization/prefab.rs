//! Reusable entity prefabs: [`PrefabAsset`], [`PrefabAssetLoader`], nested prefab expansion
//! with field-level overrides, cycle detection, [`PrefabInstance`], and live hot-reload.

use std::collections::{BTreeMap, HashMap, HashSet};

use cerberus::ecs::{Entity, World};
use replicant_assets::{
    Asset, AssetDependency, AssetError, AssetEvent, AssetId, AssetLoader, AssetPath, AssetServer,
    GpuUploadContext, Handle, LoadContext, LoadState, LoadedDependencies, UntypedHandle,
};

use super::entity_map::{DeserializeContext, EntityMap, SceneEntityId};
use super::error::SceneError;
use super::format::{PrefabDocument, PrefabNodeOverride, SerializedEntity};
use super::registry::{SceneTypeRegistry, UnknownTypePolicy};
use super::scene_asset::{SceneLoadError, collect_entities_dependencies};
use super::value::SceneValue;
use super::world_io::{SaveOptions, save_world};
use crate::scene::set_parent;

/// Managed reusable prefab asset loaded asynchronously via [`AssetServer`].
///
/// Pure CPU asset (`upload_gpu` is a no-op) retaining strong [`UntypedHandle`]s to all
/// transitive dependencies (nested [`PrefabAsset`]s and `GltfAsset`s).
#[derive(Debug, Clone)]
pub struct PrefabAsset {
    pub path: AssetPath,
    pub document: PrefabDocument,
    pub dependencies: HashMap<AssetPath, UntypedHandle>,
}

impl Asset for PrefabAsset {
    type Decoded = Self;

    fn upload_gpu(
        decoded: Self::Decoded,
        _existing: Option<&mut Self>,
        _ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError> {
        Ok(decoded)
    }
}

/// [`AssetLoader`] for `.rprefab` and `.ron` prefab documents on [`AssetServer`].
///
/// Discovers nested [`PrefabAsset`]s, `GltfSceneRef`s, and `RenderAssetBinding`s so `AssetGraph`
/// resolves transitive dependencies and rejects prefab cycles at load time.
#[derive(Debug, Default, Clone, Copy)]
pub struct PrefabAssetLoader;

impl PrefabAssetLoader {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl AssetLoader for PrefabAssetLoader {
    type Asset = PrefabAsset;

    fn extensions(&self) -> &[&str] {
        &["rprefab", "ron"]
    }

    fn discover_dependencies(
        &self,
        bytes: &[u8],
        ctx: &LoadContext,
    ) -> Result<Vec<AssetDependency>, AssetError> {
        let text = std::str::from_utf8(bytes).map_err(|e| AssetError::Decode(e.to_string()))?;
        let doc = PrefabDocument::from_ron(text).map_err(|e| AssetError::Decode(e.to_string()))?;
        collect_entities_dependencies(&doc.entities, ctx)
    }

    fn decode(
        &self,
        bytes: &[u8],
        deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<PrefabAsset, AssetError> {
        let text = std::str::from_utf8(bytes).map_err(|e| AssetError::Decode(e.to_string()))?;
        let doc = PrefabDocument::from_ron(text).map_err(|e| AssetError::Decode(e.to_string()))?;
        let declared = collect_entities_dependencies(&doc.entities, ctx)?;

        let mut dependencies = HashMap::with_capacity(declared.len());
        for dep in declared {
            if let AssetDependency::TypedAsset { path, .. } = dep {
                let handle = deps.untyped_handle(&path).cloned().ok_or_else(|| {
                    AssetError::Decode(format!("missing resolved prefab dependency '{path}'"))
                })?;
                dependencies.insert(path, handle);
            }
        }

        Ok(PrefabAsset {
            path: ctx.path().clone(),
            document: doc,
            dependencies,
        })
    }
}

/// Runtime component attached to the root entity of an instantiated prefab.
///
/// Keeps the [`Handle<PrefabAsset>`] alive, tracks the `node_path -> Entity` mapping for live
/// hot-reload, and preserves `root_overrides` / `overrides` so re-saving a scene emits a compact
/// [`super::PrefabRef`] diff rather than flattening the prefab hierarchy.
#[derive(Debug, Clone)]
pub struct PrefabInstance {
    pub handle: Handle<PrefabAsset>,
    pub source_path: AssetPath,
    /// Maps prefab-local node path (`[id]` or `[nested_id, child_id, ...]`) -> live ECS [`Entity`].
    pub node_map: HashMap<Vec<SceneEntityId>, Entity>,
    /// Root-level component patches applied to the prefab root.
    pub root_overrides: BTreeMap<String, SceneValue>,
    /// Per-node component patches and removals applied to entities inside this prefab.
    pub overrides: Vec<PrefabNodeOverride>,
    /// Snapshot of component type names last applied per node path (used during hot-reload to
    /// remove components dropped from an updated base prefab).
    pub applied_components: HashMap<Vec<SceneEntityId>, HashSet<String>>,
}

impl PrefabInstance {
    /// Looks up a live descendant entity by its prefab-local [`SceneEntityId`] path.
    #[inline]
    #[must_use]
    pub fn entity_at(&self, path: &[SceneEntityId]) -> Option<Entity> {
        self.node_map.get(path).copied()
    }
}

/// Summary returned when instantiating a [`PrefabAsset`].
#[derive(Debug, Clone)]
pub struct SpawnedPrefab {
    pub root: Entity,
    pub node_map: HashMap<Vec<SceneEntityId>, Entity>,
}

/// Saves a single entity subtree from `world` into a [`PrefabDocument`].
pub fn save_prefab(
    world: &World,
    registry: &SceneTypeRegistry,
    root: Entity,
) -> Result<PrefabDocument, SceneError> {
    let scene_doc = save_world(world, registry, &SaveOptions::subtree(root))?;
    let root_id = scene_doc
        .entities
        .first()
        .map(|e| e.id)
        .ok_or(SceneError::StaleEntity(root))?;
    PrefabDocument::from_scene_document(scene_doc, root_id)
}

/// Convenience helper: saves a single entity subtree directly into a pretty-printed RON prefab.
pub fn save_prefab_to_ron(
    world: &World,
    registry: &SceneTypeRegistry,
    root: Entity,
) -> Result<String, SceneError> {
    save_prefab(world, registry, root)?.to_ron_pretty()
}

/// Instantiates a loaded [`PrefabAsset`] into `world`, applying `root_overrides` and `overrides`,
/// recursively expanding nested prefabs, detecting cycles, and attaching [`PrefabInstance`] on
/// the spawned root entity.
#[allow(clippy::too_many_arguments)]
pub fn spawn_prefab_asset(
    world: &mut World,
    registry: &SceneTypeRegistry,
    asset_server: &AssetServer,
    handle: &Handle<PrefabAsset>,
    root_overrides: &BTreeMap<String, SceneValue>,
    overrides: &[PrefabNodeOverride],
    unknown_policy: UnknownTypePolicy,
) -> Result<SpawnedPrefab, SceneError> {
    let asset = asset_server.get(handle.id()).ok_or_else(|| {
        SceneError::AssetResolution(format!(
            "PrefabAsset {:?} is not loaded (state: {:?})",
            handle.id(),
            asset_server.state(handle.id())
        ))
    })?;

    let mut cycle_stack = HashSet::new();
    let expanded = instantiate_prefab_recursive(
        world,
        registry,
        asset_server,
        asset,
        handle.clone(),
        root_overrides,
        overrides,
        unknown_policy,
        &mut cycle_stack,
    )?;

    Ok(SpawnedPrefab {
        root: expanded.root,
        node_map: expanded.node_map,
    })
}

pub(crate) struct ExpandedPrefab {
    pub root: Entity,
    pub node_map: HashMap<Vec<SceneEntityId>, Entity>,
    pub applied_components: HashMap<Vec<SceneEntityId>, HashSet<String>>,
}

/// Recursively expands `asset` into `world`, returning its root entity, full `node_map`, and
/// applied component set per node path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn instantiate_prefab_recursive(
    world: &mut World,
    registry: &SceneTypeRegistry,
    asset_server: &AssetServer,
    asset: &PrefabAsset,
    handle: Handle<PrefabAsset>,
    root_overrides: &BTreeMap<String, SceneValue>,
    overrides: &[PrefabNodeOverride],
    unknown_policy: UnknownTypePolicy,
    cycle_stack: &mut HashSet<AssetPath>,
) -> Result<ExpandedPrefab, SceneError> {
    asset.document.validate()?;

    if !cycle_stack.insert(asset.path.clone()) {
        return Err(SceneError::PrefabCycle(asset.path.to_string()));
    }

    let result = instantiate_prefab_inner(
        world,
        registry,
        asset_server,
        asset,
        handle,
        root_overrides,
        overrides,
        unknown_policy,
        cycle_stack,
    );

    cycle_stack.remove(&asset.path);
    result
}

#[allow(clippy::too_many_arguments)]
fn instantiate_prefab_inner(
    world: &mut World,
    registry: &SceneTypeRegistry,
    asset_server: &AssetServer,
    asset: &PrefabAsset,
    handle: Handle<PrefabAsset>,
    root_overrides: &BTreeMap<String, SceneValue>,
    overrides: &[PrefabNodeOverride],
    unknown_policy: UnknownTypePolicy,
    cycle_stack: &mut HashSet<AssetPath>,
) -> Result<ExpandedPrefab, SceneError> {
    // Index direct overrides (target.len() == 1) and forwarded nested overrides (target.len() > 1).
    let mut direct_sets: HashMap<SceneEntityId, Vec<&BTreeMap<String, SceneValue>>> = HashMap::new();
    let mut direct_removes: HashMap<SceneEntityId, HashSet<&str>> = HashMap::new();
    let mut forwarded: HashMap<SceneEntityId, Vec<PrefabNodeOverride>> = HashMap::new();

    if !root_overrides.is_empty() {
        direct_sets
            .entry(asset.document.root)
            .or_default()
            .push(root_overrides);
    }

    for ov in overrides {
        match ov.target.as_slice() {
            [] => {}
            [single] => {
                if !ov.set.is_empty() {
                    direct_sets.entry(*single).or_default().push(&ov.set);
                }
                if !ov.remove.is_empty() {
                    let rem = direct_removes.entry(*single).or_default();
                    for name in &ov.remove {
                        rem.insert(name.as_str());
                    }
                }
            }
            [head, rest @ ..] => {
                forwarded.entry(*head).or_default().push(PrefabNodeOverride {
                    target: rest.to_vec(),
                    set: ov.set.clone(),
                    remove: ov.remove.clone(),
                });
            }
        }
    }

    let mut entity_map = EntityMap::with_capacity(asset.document.entities.len());
    let mut node_map: HashMap<Vec<SceneEntityId>, Entity> = HashMap::new();
    let mut applied_components: HashMap<Vec<SceneEntityId>, HashSet<String>> = HashMap::new();
    let mut regular_entities: Vec<(&SerializedEntity, Entity, BTreeMap<String, SceneValue>)> =
        Vec::new();
    let mut all_entities: Vec<(&SerializedEntity, Entity)> =
        Vec::with_capacity(asset.document.entities.len());

    // Pass 1: allocate regular entities and recursively expand nested prefabs.
    for se in &asset.document.entities {
        if entity_map.get_entity(se.id).is_some() {
            return Err(SceneError::DuplicateSceneEntityId(se.id));
        }

        // Compute effective components for `se` after applying direct overrides targeting `[se.id]`.
        let mut effective_components = se.components.clone();
        if let Some(patches) = direct_sets.get(&se.id) {
            for patch_map in patches {
                for (type_name, patch_val) in *patch_map {
                    match effective_components.get_mut(type_name) {
                        Some(existing) => existing.merge_patch(patch_val),
                        None => {
                            effective_components.insert(type_name.clone(), patch_val.clone());
                        }
                    }
                }
            }
        }
        if let Some(removes) = direct_removes.get(&se.id) {
            for &name in removes {
                effective_components.remove(name);
            }
        }

        if let Some(nested_ref) = &se.prefab {
            // Resolve nested prefab against this prefab's base path & dependencies.
            let tmp_ctx = DeserializeContext::with_assets(
                &entity_map,
                asset_server,
                Some(&asset.dependencies),
                Some(&asset.path),
            );
            let (nested_asset, nested_handle, _) = tmp_ctx.resolve_prefab(&nested_ref.path)?;

            // Combine nested_ref's own overrides with any forwarded overrides from our caller,
            // plus any direct component removals targeting `[se.id]` as removals on the nested root.
            let mut combined_overrides = nested_ref.overrides.clone();
            if let Some(removes) = direct_removes.get(&se.id) {
                let mut root_rem = PrefabNodeOverride::new(vec![nested_asset.document.root]);
                for &name in removes {
                    root_rem.remove.push(name.to_string());
                }
                combined_overrides.push(root_rem);
            }
            if let Some(fwd) = forwarded.remove(&se.id) {
                combined_overrides.extend(fwd);
            }

            let nested_expanded = instantiate_prefab_recursive(
                world,
                registry,
                asset_server,
                nested_asset,
                nested_handle,
                &effective_components,
                &combined_overrides,
                unknown_policy,
                cycle_stack,
            )?;

            entity_map.insert(se.id, nested_expanded.root);
            node_map.insert(vec![se.id], nested_expanded.root);
            for (sub_path, sub_entity) in nested_expanded.node_map {
                let mut full_path = Vec::with_capacity(1 + sub_path.len());
                full_path.push(se.id);
                full_path.extend(sub_path);
                node_map.insert(full_path, sub_entity);
            }
            for (sub_path, comps) in nested_expanded.applied_components {
                let mut full_path = Vec::with_capacity(1 + sub_path.len());
                full_path.push(se.id);
                full_path.extend(sub_path);
                applied_components.insert(full_path, comps);
            }
            all_entities.push((se, nested_expanded.root));
        } else {
            let entity = world.spawn();
            entity_map.insert(se.id, entity);
            node_map.insert(vec![se.id], entity);
            applied_components.insert(
                vec![se.id],
                effective_components.keys().cloned().collect(),
            );
            regular_entities.push((se, entity, effective_components));
            all_entities.push((se, entity));
        }
    }

    // Pass 2: deserialize regular entities with the completed EntityMap.
    let de_ctx = DeserializeContext::with_assets(
        &entity_map,
        asset_server,
        Some(&asset.dependencies),
        Some(&asset.path),
    );
    for (_, entity, comps) in &regular_entities {
        registry.deserialize_entity(world, *entity, comps, &de_ctx, unknown_policy)?;
    }

    // Pass 3: wire hierarchy and run explicit entity remappers.
    for &(se, entity) in &all_entities {
        if let Some(parent_id) = se.parent {
            let parent_entity = entity_map.resolve_entity(parent_id)?;
            set_parent(world, entity, parent_entity)?;
        }
    }
    for &(_, entity) in &all_entities {
        registry.remap_entity_components(world, entity, &entity_map)?;
    }

    let root = entity_map.resolve_entity(asset.document.root)?;

    // Attach PrefabInstance on the root entity so it tracks its source, node_map, and overrides.
    world.add_component(
        root,
        PrefabInstance {
            handle,
            source_path: asset.path.clone(),
            node_map: node_map.clone(),
            root_overrides: root_overrides.clone(),
            overrides: overrides.to_vec(),
            applied_components: applied_components.clone(),
        },
    )?;

    Ok(ExpandedPrefab {
        root,
        node_map,
        applied_components,
    })
}

/// Computes the flattened effective component map (`node_path -> (type_name -> SceneValue)`) for
/// a [`PrefabAsset`] with `root_overrides` and `overrides`, used by [`prefab_hot_reload_system`]
/// to update live instances in place.
pub(crate) fn evaluate_prefab_components_recursive(
    asset_server: &AssetServer,
    asset: &PrefabAsset,
    root_overrides: &BTreeMap<String, SceneValue>,
    overrides: &[PrefabNodeOverride],
    cycle_stack: &mut HashSet<AssetPath>,
    prefix: &[SceneEntityId],
    out: &mut HashMap<Vec<SceneEntityId>, BTreeMap<String, SceneValue>>,
) -> Result<(), SceneError> {
    asset.document.validate()?;
    if !cycle_stack.insert(asset.path.clone()) {
        return Err(SceneError::PrefabCycle(asset.path.to_string()));
    }

    let mut direct_sets: HashMap<SceneEntityId, Vec<&BTreeMap<String, SceneValue>>> = HashMap::new();
    let mut direct_removes: HashMap<SceneEntityId, HashSet<&str>> = HashMap::new();
    let mut forwarded: HashMap<SceneEntityId, Vec<PrefabNodeOverride>> = HashMap::new();

    if !root_overrides.is_empty() {
        direct_sets
            .entry(asset.document.root)
            .or_default()
            .push(root_overrides);
    }

    for ov in overrides {
        match ov.target.as_slice() {
            [] => {}
            [single] => {
                if !ov.set.is_empty() {
                    direct_sets.entry(*single).or_default().push(&ov.set);
                }
                if !ov.remove.is_empty() {
                    let rem = direct_removes.entry(*single).or_default();
                    for name in &ov.remove {
                        rem.insert(name.as_str());
                    }
                }
            }
            [head, rest @ ..] => {
                forwarded.entry(*head).or_default().push(PrefabNodeOverride {
                    target: rest.to_vec(),
                    set: ov.set.clone(),
                    remove: ov.remove.clone(),
                });
            }
        }
    }

    let empty_map = EntityMap::new();
    let lookup_ctx = DeserializeContext::with_assets(
        &empty_map,
        asset_server,
        Some(&asset.dependencies),
        Some(&asset.path),
    );

    let res = (|| -> Result<(), SceneError> {
        for se in &asset.document.entities {
            let mut effective = se.components.clone();
            if let Some(patches) = direct_sets.get(&se.id) {
                for patch_map in patches {
                    for (k, v) in *patch_map {
                        match effective.get_mut(k) {
                            Some(existing) => existing.merge_patch(v),
                            None => {
                                effective.insert(k.clone(), v.clone());
                            }
                        }
                    }
                }
            }
            if let Some(removes) = direct_removes.get(&se.id) {
                for &name in removes {
                    effective.remove(name);
                }
            }

            let mut node_path = prefix.to_vec();
            node_path.push(se.id);

            if let Some(nested_ref) = &se.prefab {
                let (nested_asset, _, _) = lookup_ctx.resolve_prefab(&nested_ref.path)?;
                let mut combined = nested_ref.overrides.clone();
                if let Some(removes) = direct_removes.get(&se.id) {
                    let mut root_rem = PrefabNodeOverride::new(vec![nested_asset.document.root]);
                    for &name in removes {
                        root_rem.remove.push(name.to_string());
                    }
                    combined.push(root_rem);
                }
                if let Some(fwd) = forwarded.remove(&se.id) {
                    combined.extend(fwd);
                }
                evaluate_prefab_components_recursive(
                    asset_server,
                    nested_asset,
                    &effective,
                    &combined,
                    cycle_stack,
                    &node_path,
                    out,
                )?;
            } else {
                out.insert(node_path, effective);
            }
        }
        Ok(())
    })();

    cycle_stack.remove(&asset.path);
    res
}

/// Component attached to an entity to asynchronously spawn a [`PrefabAsset`] once it and all of
/// its transitive dependencies finish loading in [`AssetServer`].
#[derive(Debug, Clone)]
pub struct PendingPrefabInstance {
    pub handle: Handle<PrefabAsset>,
    pub root_overrides: BTreeMap<String, SceneValue>,
    pub overrides: Vec<PrefabNodeOverride>,
    pub unknown_policy: UnknownTypePolicy,
}

impl PendingPrefabInstance {
    #[must_use]
    pub fn new(handle: Handle<PrefabAsset>) -> Self {
        Self {
            handle,
            root_overrides: BTreeMap::new(),
            overrides: Vec::new(),
            unknown_policy: UnknownTypePolicy::Error,
        }
    }

    #[must_use]
    pub fn with_override(mut self, ov: PrefabNodeOverride) -> Self {
        self.overrides.push(ov);
        self
    }

    #[must_use]
    pub fn with_root_override(mut self, type_name: impl Into<String>, patch: SceneValue) -> Self {
        self.root_overrides.insert(type_name.into(), patch);
        self
    }
}

/// Exclusive Cerberus system (`&mut World`) that spawns any [`PendingPrefabInstance`] entities
/// whose [`PrefabAsset`] and transitive dependencies have finished loading, parenting the spawned
/// prefab root under the requesting anchor entity.
pub fn pending_prefab_spawn_system(world: &mut World) {
    let pending: Vec<(Entity, PendingPrefabInstance)> = world
        .entity_records()
        .iter()
        .enumerate()
        .filter_map(|(idx, rec)| {
            if !rec.alive {
                return None;
            }
            let entity = Entity::new(idx as u32, rec.generation);
            world
                .get::<PendingPrefabInstance>(entity)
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

    for (anchor, req) in pending {
        if !world.is_alive(anchor) {
            continue;
        }
        if let Some(LoadState::Failed(err)) = asset_server.state(req.handle.id()) {
            let _ = world.remove_component::<PendingPrefabInstance>(anchor);
            let _ = world.add_component(anchor, SceneLoadError(err.to_string()));
            continue;
        }
        if !asset_server.is_loaded_with_deps(req.handle.id()) {
            continue;
        }

        let _ = world.remove_component::<PendingPrefabInstance>(anchor);
        match spawn_prefab_asset(
            world,
            &registry,
            &asset_server,
            &req.handle,
            &req.root_overrides,
            &req.overrides,
            req.unknown_policy,
        ) {
            Ok(spawned) => {
                let _ = set_parent(world, spawned.root, anchor);
            }
            Err(err) => {
                let _ = world.add_component(anchor, SceneLoadError(err.to_string()));
            }
        }
    }

    world.insert_resource(registry);
    world.insert_resource(asset_server);
}

/// Exclusive Cerberus system (`&mut World`) that reacts to [`AssetEvent::Modified`] on
/// [`PrefabAsset`] and updates all matching live [`PrefabInstance`]s in-place while preserving
/// their [`Entity`] handles and instance-specific overrides.
pub fn prefab_hot_reload_system(world: &mut World) {
    let Some(mut asset_server) = world.remove_resource::<AssetServer>() else {
        return;
    };

    let modified_ids: HashSet<AssetId<PrefabAsset>> = asset_server
        .drain_events::<PrefabAsset>()
        .into_iter()
        .filter_map(|ev| match ev {
            AssetEvent::Modified { id, .. } => Some(id),
            _ => None,
        })
        .collect();

    if modified_ids.is_empty() {
        world.insert_resource(asset_server);
        return;
    }

    let Some(registry) = world.remove_resource::<SceneTypeRegistry>() else {
        world.insert_resource(asset_server);
        return;
    };

    let instances: Vec<(Entity, PrefabInstance)> = world
        .entity_records()
        .iter()
        .enumerate()
        .filter_map(|(idx, rec)| {
            if !rec.alive {
                return None;
            }
            let entity = Entity::new(idx as u32, rec.generation);
            let inst = world.get::<PrefabInstance>(entity)?;
            modified_ids
                .contains(&inst.handle.id())
                .then(|| (entity, inst.clone()))
        })
        .collect();

    for (root_entity, mut inst) in instances {
        let Some(asset) = asset_server.get(inst.handle.id()) else {
            continue;
        };

        let mut evaluated = HashMap::new();
        let mut cycle_stack = HashSet::new();
        if evaluate_prefab_components_recursive(
            &asset_server,
            asset,
            &inst.root_overrides,
            &inst.overrides,
            &mut cycle_stack,
            &[],
            &mut evaluated,
        )
        .is_err()
        {
            continue;
        }

        // Build EntityMap for single-level entity_serde references inside this prefab.
        let mut entity_map = EntityMap::with_capacity(inst.node_map.len());
        for (path, &entity) in &inst.node_map {
            if let [single] = path.as_slice() {
                entity_map.insert(*single, entity);
            }
        }
        let de_ctx = DeserializeContext::with_assets(
            &entity_map,
            &asset_server,
            Some(&asset.dependencies),
            Some(&asset.path),
        );

        for (node_path, new_comps) in &evaluated {
            let Some(&live_entity) = inst.node_map.get(node_path) else {
                continue;
            };
            if !world.is_alive(live_entity) {
                continue;
            }

            // Remove components that were previously applied by this prefab but are no longer present.
            if let Some(prev_comps) = inst.applied_components.get(node_path) {
                for old_name in prev_comps {
                    if !new_comps.contains_key(old_name) {
                        let _ = registry.remove_component_by_name(
                            world,
                            live_entity,
                            old_name,
                            UnknownTypePolicy::Ignore,
                        );
                    }
                }
            }

            // Apply updated base + override components in-place.
            let _ = registry.deserialize_entity(
                world,
                live_entity,
                new_comps,
                &de_ctx,
                UnknownTypePolicy::Ignore,
            );

            inst.applied_components.insert(
                node_path.clone(),
                new_comps.keys().cloned().collect(),
            );
        }

        if world.is_alive(root_entity) {
            let _ = world.add_component(root_entity, inst);
        }
    }

    world.insert_resource(registry);
    world.insert_resource(asset_server);
}
