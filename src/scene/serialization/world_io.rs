//! High-level ECS world save ([`save_world`]) and load ([`spawn_scene`]) operations.

use std::collections::{BTreeMap, HashMap, HashSet};

use cerberus::ecs::{Entity, World};
use replicant_assets::{AssetPath, AssetServer, UntypedHandle};

use super::builtins::{
    TYPE_NAME_AMBIENT_LIGHT_2D, TYPE_NAME_CAMERA, TYPE_NAME_CAMERA_2D, TYPE_NAME_SCENE_ENVIRONMENT,
    scene_environment_to_value,
};
use super::entity_map::{
    DeserializeContext, EntityMap, PersistentId, SceneEntityId, SerializeContext, Transient,
};
use super::error::SceneError;
use super::format::{
    PrefabNodeOverride, PrefabRef, SCENE_FORMAT_VERSION, SceneDocument, SerializedEntity,
};
use super::prefab::{
    PrefabInstance, evaluate_prefab_components_recursive, instantiate_prefab_recursive,
};
use super::registry::{SceneTypeRegistry, UnknownTypePolicy};
use super::value::{SceneValue, to_scene_value};
use crate::scene::manager::{
    IsolationLayer, LayerMask, SceneAssignment, SceneId, SceneManager, SceneMember,
    SceneSimulating, SceneVisible,
};
use crate::scene::{Camera, Camera2d, Children, Parent, set_parent};

/// Controls which entities are captured by [`save_world`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SaveScope {
    /// Save all alive entities in the world.
    #[default]
    WholeWorld,
    /// Save only the specified root entity and its `Children` subtree.
    Subtree(Entity),
    /// Save only entities belonging to the specified managed [`SceneId`] (plus its scene-scoped
    /// resources from [`SceneManager`] when `include_resources` is `true`).
    Scene(SceneId),
}

/// Configuration for [`save_world`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SaveOptions {
    pub scope: SaveScope,
    /// When `true` (default), entities tagged with [`Transient`] (and their descendants) are skipped.
    pub skip_transient: bool,
    /// When `true`, registered singleton resources are serialized into [`SceneDocument::resources`].
    pub include_resources: bool,
}

impl Default for SaveOptions {
    fn default() -> Self {
        Self {
            scope: SaveScope::WholeWorld,
            skip_transient: true,
            include_resources: true,
        }
    }
}

impl SaveOptions {
    /// Convenience preset for saving a single entity subtree (e.g., for prefab authoring)
    /// without world-level resources.
    #[must_use]
    pub const fn subtree(root: Entity) -> Self {
        Self {
            scope: SaveScope::Subtree(root),
            skip_transient: true,
            include_resources: false,
        }
    }

    /// Convenience preset for saving a single managed scene and its scene-scoped resources.
    #[must_use]
    pub const fn scene(scene_id: SceneId) -> Self {
        Self {
            scope: SaveScope::Scene(scene_id),
            skip_transient: true,
            include_resources: true,
        }
    }
}

/// Controls whether [`spawn_scene`] appends to or replaces existing world entities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpawnMode {
    /// Spawn scene entities alongside existing entities in the world.
    #[default]
    Additive,
    /// Destroy all existing non-[`Transient`] entities in the world before spawning.
    Replace,
}

/// Configuration for [`spawn_scene`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpawnOptions {
    pub mode: SpawnMode,
    /// When `true` (default), deserialize and insert `document.resources` into `world`.
    pub load_resources: bool,
    /// Optional parent entity to attach all top-level scene roots under.
    pub attach_to_parent: Option<Entity>,
    /// Policy for component/resource type names not found in [`SceneTypeRegistry`].
    pub unknown_policy: UnknownTypePolicy,
    /// Optional managed scene assignment stamped onto every spawned entity (and its descendants).
    pub scene_assignment: Option<SceneAssignment>,
}

impl Default for SpawnOptions {
    fn default() -> Self {
        Self {
            mode: SpawnMode::Additive,
            load_resources: true,
            attach_to_parent: None,
            unknown_policy: UnknownTypePolicy::Error,
            scene_assignment: None,
        }
    }
}

impl SpawnOptions {
    #[must_use]
    pub const fn replace() -> Self {
        Self {
            mode: SpawnMode::Replace,
            load_resources: true,
            attach_to_parent: None,
            unknown_policy: UnknownTypePolicy::Error,
            scene_assignment: None,
        }
    }

    #[must_use]
    pub const fn with_parent(mut self, parent: Entity) -> Self {
        self.attach_to_parent = Some(parent);
        self
    }

    #[must_use]
    pub const fn with_unknown_policy(mut self, policy: UnknownTypePolicy) -> Self {
        self.unknown_policy = policy;
        self
    }

    #[must_use]
    pub const fn with_scene_assignment(mut self, assignment: SceneAssignment) -> Self {
        self.scene_assignment = Some(assignment);
        self
    }
}

/// Summary of entities created by [`spawn_scene`].
#[derive(Debug, Clone)]
pub struct SpawnedScene {
    /// Top-level root entities (those with `parent == None` in the [`SceneDocument`]).
    pub roots: Vec<Entity>,
    /// Bidirectional mapping between document [`SceneEntityId`]s and newly spawned [`Entity`] handles.
    pub entity_map: EntityMap,
}

/// Serializes entities (and optionally resources) from `world` into a deterministic [`SceneDocument`].
pub fn save_world(
    world: &World,
    registry: &SceneTypeRegistry,
    options: &SaveOptions,
) -> Result<SceneDocument, SceneError> {
    let ordered_entities = collect_ordered_entities(world, options)?;
    let included_set: HashSet<Entity> = ordered_entities.iter().copied().collect();

    // Assign deterministic, collision-free SceneEntityIds (preferring PersistentId when unique).
    let mut used_ids = HashSet::with_capacity(ordered_entities.len());
    let mut assigned_ids: Vec<(Entity, Option<SceneEntityId>)> =
        Vec::with_capacity(ordered_entities.len());
    for &entity in &ordered_entities {
        let persistent = world
            .get::<PersistentId>(entity)
            .filter(|pid| used_ids.insert(pid.0))
            .map(|pid| pid.as_scene_id());
        assigned_ids.push((entity, persistent));
    }

    let mut next_id: u64 = 1;
    let mut entity_map = EntityMap::with_capacity(ordered_entities.len());
    let mut final_order: Vec<(SceneEntityId, Entity)> = Vec::with_capacity(ordered_entities.len());
    for (entity, maybe_id) in assigned_ids {
        let scene_id = match maybe_id {
            Some(id) => id,
            None => {
                while used_ids.contains(&next_id) {
                    next_id += 1;
                }
                let id = SceneEntityId(next_id);
                used_ids.insert(next_id);
                next_id += 1;
                id
            }
        };
        entity_map.insert(scene_id, entity);
        final_order.push((scene_id, entity));
    }

    let ser_ctx = SerializeContext::new(&entity_map);

    // When saving a managed scene or a subtree from a managed scene, normalize its transient
    // IsolationLayer bit back to LayerMask::DEFAULT on cameras so serialized `.rscene.ron` and
    // `.rprefab.ron` files are layer-agnostic while preserving any explicitly authored custom
    // or shared render-layer bits.
    let saved_scene_layer = match options.scope {
        SaveScope::Scene(scene_id) => world
            .resource::<SceneManager>()
            .and_then(|m| m.layer_of(scene_id))
            .filter(|&layer| layer != IsolationLayer::DEFAULT),
        SaveScope::Subtree(root) => world
            .get::<SceneMember>(root)
            .map(|m| m.layer)
            .filter(|&layer| layer != IsolationLayer::DEFAULT),
        SaveScope::WholeWorld => None,
    };

    let mut entities = Vec::with_capacity(final_order.len());
    for &(scene_id, entity) in &final_order {
        let parent = world
            .get::<Parent>(entity)
            .map(|p| p.entity())
            .filter(|p| included_set.contains(p))
            .and_then(|p| entity_map.get_scene_id(p));

        if let Some(prefab_inst) = world.get::<PrefabInstance>(entity) {
            let (root_overrides, overrides) = compute_prefab_instance_overrides(
                world,
                registry,
                prefab_inst,
                entity,
                saved_scene_layer,
                &ser_ctx,
            )?;
            entities.push(SerializedEntity {
                id: scene_id,
                parent,
                prefab: Some(PrefabRef {
                    path: prefab_inst.source_path.to_string(),
                    overrides,
                }),
                components: root_overrides,
            });
        } else {
            let mut components = registry.serialize_entity(world, entity, &ser_ctx)?;
            if let Some(scene_layer) = saved_scene_layer {
                normalize_serialized_camera_layers(&mut components, scene_layer);
            }
            entities.push(SerializedEntity {
                id: scene_id,
                parent,
                prefab: None,
                components,
            });
        }
    }

    let resources = if options.include_resources {
        match options.scope {
            SaveScope::Scene(scene_id) => {
                let mut map = BTreeMap::new();
                if let Some(manager) = world.resource::<SceneManager>()
                    && let Some(ctx) = manager.context(scene_id)
                {
                    map.insert(
                        TYPE_NAME_SCENE_ENVIRONMENT.to_string(),
                        scene_environment_to_value(&ctx.environment_3d)?,
                    );
                    map.insert(
                        TYPE_NAME_AMBIENT_LIGHT_2D.to_string(),
                        to_scene_value(&ctx.ambient_2d)?,
                    );
                }
                map
            }
            SaveScope::WholeWorld | SaveScope::Subtree(_) => {
                registry.serialize_resources(world, &ser_ctx)?
            }
        }
    } else {
        BTreeMap::new()
    };

    Ok(SceneDocument {
        version: SCENE_FORMAT_VERSION,
        resources,
        entities,
    })
}

/// Instantiates a [`SceneDocument`] into `world` using a 3-pass spawn pipeline:
///
/// 1. Allocate fresh [`Entity`] handles and populate [`EntityMap`].
/// 2. Deserialize components and resources with active [`EntityMap`] lookup.
/// 3. Reconstruct `Parent`/`Children` hierarchy via [`set_parent`] and run `remap_entities`.
pub fn spawn_scene(
    world: &mut World,
    registry: &SceneTypeRegistry,
    document: &SceneDocument,
    options: &SpawnOptions,
) -> Result<SpawnedScene, SceneError> {
    spawn_scene_inner(world, registry, document, options, None, None, None)
}

/// Instantiates a [`SceneDocument`] into `world` with access to a live [`AssetServer`] and
/// pre-resolved dependency handles so asset-backed components (`RenderAssetBinding`, `GltfSceneRef`)
/// resolve immediately into live GPU handles (`MeshRenderer`, `WorldBounds`, glTF sub-hierarchies).
pub fn spawn_scene_with_assets(
    world: &mut World,
    registry: &SceneTypeRegistry,
    document: &SceneDocument,
    options: &SpawnOptions,
    asset_server: &AssetServer,
    dependencies: Option<&HashMap<AssetPath, UntypedHandle>>,
    base_path: Option<&AssetPath>,
) -> Result<SpawnedScene, SceneError> {
    spawn_scene_inner(
        world,
        registry,
        document,
        options,
        Some(asset_server),
        dependencies,
        base_path,
    )
}

fn spawn_scene_inner(
    world: &mut World,
    registry: &SceneTypeRegistry,
    document: &SceneDocument,
    options: &SpawnOptions,
    asset_server: Option<&AssetServer>,
    dependencies: Option<&HashMap<AssetPath, UntypedHandle>>,
    base_path: Option<&AssetPath>,
) -> Result<SpawnedScene, SceneError> {
    document.validate_version()?;

    if let Some(attach_parent) = options.attach_to_parent
        && !world.is_alive(attach_parent)
    {
        return Err(SceneError::StaleEntity(attach_parent));
    }

    if options.mode == SpawnMode::Replace {
        let to_destroy: Vec<Entity> = world
            .entity_records()
            .iter()
            .enumerate()
            .filter_map(|(idx, rec)| {
                if !rec.alive {
                    return None;
                }
                let entity = Entity::new(idx as u32, rec.generation);
                if world.has::<Transient>(entity) {
                    None
                } else {
                    Some(entity)
                }
            })
            .collect();
        for entity in to_destroy {
            world.destroy(entity);
        }
    }

    // Pass 1: allocate fresh entities (or expand PrefabRefs) and check for duplicate SceneEntityIds.
    let mut entity_map = EntityMap::with_capacity(document.entities.len());
    let mut spawned_pairs: Vec<(&SerializedEntity, Entity, bool)> =
        Vec::with_capacity(document.entities.len());
    for se in &document.entities {
        if entity_map.get_entity(se.id).is_some() {
            return Err(SceneError::DuplicateSceneEntityId(se.id));
        }
        if let Some(prefab_ref) = &se.prefab {
            let server = asset_server.ok_or_else(|| {
                SceneError::AssetResolution(format!(
                    "cannot instantiate PrefabRef '{}' without an AssetServer (use spawn_scene_with_assets)",
                    prefab_ref.path
                ))
            })?;
            let lookup_ctx =
                DeserializeContext::with_assets(&entity_map, server, dependencies, base_path);
            let (prefab_asset, prefab_handle, _) = lookup_ctx.resolve_prefab(&prefab_ref.path)?;
            let mut cycle_stack = HashSet::new();
            let expanded = instantiate_prefab_recursive(
                world,
                registry,
                server,
                prefab_asset,
                prefab_handle,
                &se.components,
                &prefab_ref.overrides,
                options.unknown_policy,
                &mut cycle_stack,
            )?;
            entity_map.insert(se.id, expanded.root);
            spawned_pairs.push((se, expanded.root, true));
        } else {
            let entity = world.spawn();
            entity_map.insert(se.id, entity);
            spawned_pairs.push((se, entity, false));
        }
    }

    let de_ctx = match asset_server {
        Some(server) => DeserializeContext::with_assets(&entity_map, server, dependencies, base_path),
        None => DeserializeContext::new(&entity_map),
    };

    // Pass 2: deserialize non-prefab components and resources.
    for &(se, entity, is_prefab) in &spawned_pairs {
        if !is_prefab {
            registry.deserialize_entity(
                world,
                entity,
                &se.components,
                &de_ctx,
                options.unknown_policy,
            )?;
        }
    }
    if options.load_resources {
        registry.deserialize_resources(world, &document.resources, &de_ctx, options.unknown_policy)?;
    }

    // Pass 3: reconstruct Parent/Children hierarchy and run explicit entity remappers.
    let mut roots = Vec::new();
    for &(se, entity, _) in &spawned_pairs {
        if let Some(parent_id) = se.parent {
            let parent_entity = entity_map.resolve_entity(parent_id)?;
            set_parent(world, entity, parent_entity)?;
        } else {
            roots.push(entity);
            if let Some(attach_parent) = options.attach_to_parent {
                set_parent(world, entity, attach_parent)?;
            }
        }
    }
    for &(_, entity, _) in &spawned_pairs {
        registry.remap_entity_components(world, entity, &entity_map)?;
    }

    if let Some(assign) = options.scene_assignment {
        world.register_tag::<SceneSimulating>();
        world.register_tag::<SceneVisible>();
        let mut to_stamp = Vec::with_capacity(spawned_pairs.len());
        let mut seen = HashSet::with_capacity(spawned_pairs.len());
        let mut stack: Vec<Entity> = spawned_pairs.iter().map(|&(_, e, _)| e).collect();
        while let Some(e) = stack.pop() {
            if !world.is_alive(e) || !seen.insert(e) {
                continue;
            }
            to_stamp.push(e);
            if let Some(children) = world.get::<Children>(e) {
                for &child in children.as_slice() {
                    stack.push(child);
                }
            }
        }
        for e in to_stamp {
            let _ = world.add_component(
                e,
                SceneMember::with_flags(assign.scene, assign.layer, assign.simulating, assign.visible),
            );
            if assign.simulating {
                let _ = world.add_component(e, SceneSimulating);
            }
            if assign.visible {
                let _ = world.add_component(e, SceneVisible);
            }
            if assign.layer != IsolationLayer::DEFAULT {
                // Remap ONLY the scene-default bit to the scene's allocated IsolationLayer,
                // preserving any explicitly authored custom/shared render-layer bits.
                if let Some(cam) = world.get_mut::<Camera>(e)
                    && cam.render_layers.contains(IsolationLayer::DEFAULT)
                {
                    cam.render_layers = cam
                        .render_layers
                        .without(IsolationLayer::DEFAULT)
                        .with(assign.layer);
                }
                if let Some(cam2d) = world.get_mut::<Camera2d>(e)
                    && cam2d.render_layers.contains(IsolationLayer::DEFAULT)
                {
                    cam2d.render_layers = cam2d
                        .render_layers
                        .without(IsolationLayer::DEFAULT)
                        .with(assign.layer);
                }
            }
        }
    }

    Ok(SpawnedScene { roots, entity_map })
}

/// Computes live root and per-node overrides for a [`PrefabInstance`] by diffing its live ECS
/// components against the loaded base [`super::PrefabAsset`].
///
/// Falls back to the stored `prefab_inst.root_overrides` / `prefab_inst.overrides` when no
/// [`AssetServer`] is present, the base prefab asset is not currently loaded, or evaluation fails.
/// Any previously stored overrides for component types not registered in `registry` are preserved
/// verbatim.
fn compute_prefab_instance_overrides(
    world: &World,
    registry: &SceneTypeRegistry,
    prefab_inst: &PrefabInstance,
    root_entity: Entity,
    saved_scene_layer: Option<IsolationLayer>,
    ser_ctx: &SerializeContext<'_>,
) -> Result<(BTreeMap<String, SceneValue>, Vec<PrefabNodeOverride>), SceneError> {
    let Some(asset_server) = world.resource::<AssetServer>() else {
        return Ok((
            prefab_inst.root_overrides.clone(),
            prefab_inst.overrides.clone(),
        ));
    };
    let Some(base_asset) = asset_server.get(prefab_inst.handle.id()) else {
        return Ok((
            prefab_inst.root_overrides.clone(),
            prefab_inst.overrides.clone(),
        ));
    };

    let empty_root = BTreeMap::new();
    let mut base_components = HashMap::new();
    let mut cycle_stack = HashSet::new();
    if evaluate_prefab_components_recursive(
        asset_server,
        base_asset,
        &empty_root,
        &[],
        &mut cycle_stack,
        &[],
        &mut base_components,
    )
    .is_err()
    {
        return Ok((
            prefab_inst.root_overrides.clone(),
            prefab_inst.overrides.clone(),
        ));
    }

    let root_path = vec![base_asset.document.root];
    let mut root_overrides = BTreeMap::new();
    // Preserve any stored root overrides for component types unknown to this registry.
    for (type_name, val) in &prefab_inst.root_overrides {
        if registry.component_by_name(type_name).is_none() {
            root_overrides.insert(type_name.clone(), val.clone());
        }
    }

    let mut overrides_by_path: BTreeMap<Vec<SceneEntityId>, PrefabNodeOverride> = BTreeMap::new();
    // Preserve any stored per-node overrides for component types unknown to this registry.
    for ov in &prefab_inst.overrides {
        let mut entry = PrefabNodeOverride::new(ov.target.clone());
        for (type_name, val) in &ov.set {
            if registry.component_by_name(type_name).is_none() {
                entry.set.insert(type_name.clone(), val.clone());
            }
        }
        for type_name in &ov.remove {
            if registry.component_by_name(type_name).is_none() {
                entry.remove.push(type_name.clone());
            }
        }
        if !entry.set.is_empty() || !entry.remove.is_empty() {
            overrides_by_path
                .entry(ov.target.clone())
                .and_modify(|existing| {
                    existing.set.extend(entry.set.clone());
                    for r in &entry.remove {
                        if !existing.remove.contains(r) {
                            existing.remove.push(r.clone());
                        }
                    }
                })
                .or_insert(entry);
        }
    }

    let mut node_paths: Vec<Vec<SceneEntityId>> = base_components.keys().cloned().collect();
    node_paths.sort();

    for node_path in node_paths {
        let base_comps = &base_components[&node_path];
        let live_entity = if node_path == root_path {
            root_entity
        } else if let Some(&e) = prefab_inst.node_map.get(&node_path) {
            e
        } else {
            continue;
        };
        if !world.is_alive(live_entity) {
            continue;
        }

        let mut live_comps = registry.serialize_entity(world, live_entity, ser_ctx)?;
        if let Some(scene_layer) = saved_scene_layer {
            normalize_serialized_camera_layers(&mut live_comps, scene_layer);
        }

        let mut set_patches = BTreeMap::new();
        for (type_name, live_val) in &live_comps {
            match base_comps.get(type_name) {
                Some(base_val) => {
                    if let Some(diff) = base_val.diff(live_val) {
                        set_patches.insert(type_name.clone(), diff);
                    }
                }
                None => {
                    set_patches.insert(type_name.clone(), live_val.clone());
                }
            }
        }

        let mut removes = Vec::new();
        for type_name in base_comps.keys() {
            if !live_comps.contains_key(type_name) && registry.component_by_name(type_name).is_some()
            {
                removes.push(type_name.clone());
            }
        }

        if node_path == root_path {
            root_overrides.extend(set_patches);
            if !removes.is_empty() {
                let entry = overrides_by_path
                    .entry(node_path)
                    .or_insert_with_key(|k| PrefabNodeOverride::new(k.clone()));
                for r in removes {
                    if !entry.remove.contains(&r) {
                        entry.remove.push(r);
                    }
                }
            }
        } else if !set_patches.is_empty() || !removes.is_empty() {
            let entry = overrides_by_path
                .entry(node_path)
                .or_insert_with_key(|k| PrefabNodeOverride::new(k.clone()));
            entry.set.extend(set_patches);
            for r in removes {
                if !entry.remove.contains(&r) {
                    entry.remove.push(r);
                }
            }
        }
    }

    let overrides: Vec<PrefabNodeOverride> = overrides_by_path.into_values().collect();
    Ok((root_overrides, overrides))
}

/// Replaces only the scene's transient `scene_layer` bit with `IsolationLayer::DEFAULT`
/// inside serialized `Camera` / `Camera2d` `render_layers` fields, preserving any other
/// explicitly configured render-layer bits.
fn normalize_serialized_camera_layers(
    components: &mut BTreeMap<String, SceneValue>,
    scene_layer: IsolationLayer,
) {
    for key in [TYPE_NAME_CAMERA, TYPE_NAME_CAMERA_2D] {
        if let Some(SceneValue::Map(fields)) = components.get_mut(key)
            && let Some(val) = fields.get_mut("render_layers")
        {
            let maybe_bits = match *val {
                SceneValue::U64(b) => Some(b),
                SceneValue::I64(b) if b >= 0 => Some(b as u64),
                _ => None,
            };
            if let Some(bits) = maybe_bits {
                let mask = LayerMask(bits);
                if mask.contains(scene_layer) {
                    let normalized = mask.without(scene_layer).with(IsolationLayer::DEFAULT);
                    *val = SceneValue::U64(normalized.0);
                }
            }
        }
    }
}

/// Convenience helper: saves `world` directly into a pretty-printed RON string.
pub fn save_world_to_ron(
    world: &World,
    registry: &SceneTypeRegistry,
    options: &SaveOptions,
) -> Result<String, SceneError> {
    save_world(world, registry, options)?.to_ron_pretty()
}

/// Convenience helper: parses a RON scene string and spawns it into `world`.
pub fn spawn_scene_from_ron(
    world: &mut World,
    registry: &SceneTypeRegistry,
    ron_str: &str,
    options: &SpawnOptions,
) -> Result<SpawnedScene, SceneError> {
    let doc = SceneDocument::from_ron(ron_str)?;
    spawn_scene(world, registry, &doc, options)
}

fn collect_prefab_owned_descendants(world: &World) -> HashSet<Entity> {
    let mut owned = HashSet::new();
    for (idx, rec) in world.entity_records().iter().enumerate() {
        if !rec.alive {
            continue;
        }
        let root = Entity::new(idx as u32, rec.generation);
        if let Some(inst) = world.get::<PrefabInstance>(root) {
            for &member in inst.node_map.values() {
                if member != root {
                    owned.insert(member);
                }
            }
        }
    }
    owned
}

/// Collects descendants owned by any [`PrefabInstance`] residing *within* `subtree_root`
/// (ignoring enclosing `PrefabInstance` ancestors above `subtree_root` so saving a child
/// subtree inside an existing prefab instance succeeds cleanly).
fn collect_prefab_owned_descendants_within(world: &World, subtree_root: Entity) -> HashSet<Entity> {
    let mut owned = HashSet::new();
    for (idx, rec) in world.entity_records().iter().enumerate() {
        if !rec.alive {
            continue;
        }
        let root = Entity::new(idx as u32, rec.generation);
        if let Some(inst) = world.get::<PrefabInstance>(root)
            && crate::scene::hierarchy::is_descendant_or_self(world, subtree_root, root)
        {
            for &member in inst.node_map.values() {
                if member != root {
                    owned.insert(member);
                }
            }
        }
    }
    owned
}

fn collect_ordered_entities(
    world: &World,
    options: &SaveOptions,
) -> Result<Vec<Entity>, SceneError> {
    let mut ordered = Vec::new();
    let mut visited = HashSet::new();

    match options.scope {
        SaveScope::Subtree(root) => {
            if !world.is_alive(root) {
                return Err(SceneError::StaleEntity(root));
            }
            let prefab_owned = collect_prefab_owned_descendants_within(world, root);
            dfs_collect(
                world,
                root,
                options.skip_transient,
                None,
                &prefab_owned,
                &mut visited,
                &mut ordered,
            );
        }
        SaveScope::Scene(scene_id) => {
            let prefab_owned = collect_prefab_owned_descendants(world);
            let mut alive = Vec::new();
            for (idx, rec) in world.entity_records().iter().enumerate() {
                if !rec.alive {
                    continue;
                }
                let entity = Entity::new(idx as u32, rec.generation);
                if world
                    .get::<SceneMember>(entity)
                    .is_none_or(|m| m.scene != scene_id)
                {
                    continue;
                }
                if prefab_owned.contains(&entity) {
                    continue;
                }
                if options.skip_transient && is_transient_or_descendant(world, entity) {
                    continue;
                }
                alive.push(entity);
            }
            let allowed: HashSet<Entity> = alive.iter().copied().collect();

            let mut roots: Vec<Entity> = alive
                .iter()
                .copied()
                .filter(|&e| {
                    world
                        .get::<Parent>(e)
                        .is_none_or(|p| !allowed.contains(&p.entity()))
                })
                .collect();
            sort_entities_deterministically(world, &mut roots);

            for root in roots {
                dfs_collect(
                    world,
                    root,
                    options.skip_transient,
                    Some(&allowed),
                    &prefab_owned,
                    &mut visited,
                    &mut ordered,
                );
            }

            if ordered.len() < alive.len() {
                let mut remaining: Vec<Entity> = alive
                    .into_iter()
                    .filter(|e| !visited.contains(e))
                    .collect();
                sort_entities_deterministically(world, &mut remaining);
                for entity in remaining {
                    dfs_collect(
                        world,
                        entity,
                        options.skip_transient,
                        Some(&allowed),
                        &prefab_owned,
                        &mut visited,
                        &mut ordered,
                    );
                }
            }
        }
        SaveScope::WholeWorld => {
            let prefab_owned = collect_prefab_owned_descendants(world);
            let mut alive = Vec::new();
            for (idx, rec) in world.entity_records().iter().enumerate() {
                if !rec.alive {
                    continue;
                }
                let entity = Entity::new(idx as u32, rec.generation);
                if prefab_owned.contains(&entity) {
                    continue;
                }
                if options.skip_transient && is_transient_or_descendant(world, entity) {
                    continue;
                }
                alive.push(entity);
            }
            let allowed: HashSet<Entity> = alive.iter().copied().collect();

            // Roots are entities with no Parent (or whose Parent is excluded).
            let mut roots: Vec<Entity> = alive
                .iter()
                .copied()
                .filter(|&e| {
                    world
                        .get::<Parent>(e)
                        .is_none_or(|p| !allowed.contains(&p.entity()))
                })
                .collect();
            sort_entities_deterministically(world, &mut roots);

            for root in roots {
                dfs_collect(
                    world,
                    root,
                    options.skip_transient,
                    Some(&allowed),
                    &prefab_owned,
                    &mut visited,
                    &mut ordered,
                );
            }

            // Guard against accidental pure parent-cycles with no root.
            if ordered.len() < alive.len() {
                let mut remaining: Vec<Entity> = alive
                    .into_iter()
                    .filter(|e| !visited.contains(e))
                    .collect();
                sort_entities_deterministically(world, &mut remaining);
                for entity in remaining {
                    dfs_collect(
                        world,
                        entity,
                        options.skip_transient,
                        Some(&allowed),
                        &prefab_owned,
                        &mut visited,
                        &mut ordered,
                    );
                }
            }
        }
    }

    Ok(ordered)
}

fn is_transient_or_descendant(world: &World, mut entity: Entity) -> bool {
    let mut seen = HashSet::new();
    while seen.insert(entity) {
        if world.has::<Transient>(entity) {
            return true;
        }
        let Some(parent) = world.get::<Parent>(entity) else {
            break;
        };
        entity = parent.entity();
    }
    false
}

fn sort_entities_deterministically(world: &World, entities: &mut [Entity]) {
    entities.sort_by_key(|&e| {
        let pid = world.get::<PersistentId>(e).map(|p| p.0);
        // Entities with PersistentId sort first in ascending PersistentId order, then by Entity.
        (pid.is_none(), pid.unwrap_or(u64::MAX), e)
    });
}

fn dfs_collect(
    world: &World,
    entity: Entity,
    skip_transient: bool,
    allowed: Option<&HashSet<Entity>>,
    prefab_owned: &HashSet<Entity>,
    visited: &mut HashSet<Entity>,
    out: &mut Vec<Entity>,
) {
    if !world.is_alive(entity) || !visited.insert(entity) {
        return;
    }
    if prefab_owned.contains(&entity) {
        return;
    }
    if skip_transient && world.has::<Transient>(entity) {
        return;
    }
    if let Some(set) = allowed
        && !set.contains(&entity)
    {
        return;
    }
    out.push(entity);
    if let Some(children) = world.get::<Children>(entity) {
        for &child in children.as_slice() {
            dfs_collect(
                world,
                child,
                skip_transient,
                allowed,
                prefab_owned,
                visited,
                out,
            );
        }
    }
}
