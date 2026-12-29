//! First-class, reusable subtree duplication command ([`DuplicateSubtreeCommand`]) with
//! explicit internal/external entity-reference remapping and prefab duplication policies.
//!
//! Designed as a general scene-graph operation independent of Entity Focus Mode (reusable
//! for hierarchy duplication, copy/paste, and prefab workflows).

use std::any::Any;
use std::collections::{BTreeMap, HashMap, HashSet};

use cerberus::ecs::{Entity, World};
use replicant::scene::TYPE_NAME_PERSISTENT_ID;
use replicant::{
    AssetServer, Children, DeserializeContext, EntityMap, Name, Parent, PrefabInstance,
    SceneEntityId, SceneId, SceneManager, SceneMember, SceneTypeRegistry, SceneValue,
    SerializeContext, Transform, TransformCache, Transient, invalidate_subtree_transform_caches,
    remove_parent, set_parent,
};

use super::EditorCommand;

/// High-bit base for external [`SceneEntityId`]s during duplication so external entity IDs
/// cannot collide with ordinary `u64` numeric component fields when scrubbing under
/// [`ExternalEntityRefPolicy::Clear`].
const EXTERNAL_SCENE_ID_BASE: u64 = 1u64 << 60;

/// Policy governing how entity references pointing *outside* the duplicated subtree are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExternalEntityRefPolicy {
    /// Keep references to live entities outside the duplicated subtree pointing at the original
    /// external entities (while remapping all internal references to the duplicated entities).
    #[default]
    Preserve,
    /// Clear optional/list external references (`Option<Entity>` -> `None`, `Vec<Entity>` drops
    /// external entries). Required non-optional external references fail validation explicitly.
    Clear,
}

/// Policy governing how [`PrefabInstance`] metadata on entities inside the duplicated subtree
/// is handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrefabDuplicatePolicy {
    /// Strip [`PrefabInstance`] so the duplicated subtree is a completely independent hierarchy.
    #[default]
    DuplicateAsIndependent,
    /// Preserve [`PrefabInstance`] on duplicated prefab roots, remapping `node_map` to the new
    /// duplicated entities so the copy remains a live prefab instance.
    DuplicateAsInstance,
}

/// Configuration options for [`DuplicateSubtreeCommand`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuplicateOptions {
    pub external_refs: ExternalEntityRefPolicy,
    pub prefab_policy: PrefabDuplicatePolicy,
    /// Optional parent override for the duplicated root.
    /// - `None`: attach under the source root's current parent (sibling copy).
    /// - `Some(parent)`: attach under `parent` (`Some(None)` detaches to scene root).
    pub target_parent: Option<Option<Entity>>,
    /// Optional suffix appended to the duplicated root's [`Name`] (default: `Some(" (Copy)")`).
    pub name_suffix: Option<String>,
    /// Optional managed [`SceneId`] to register duplicated entities into (defaults to source's scene).
    pub scene: Option<SceneId>,
}

impl Default for DuplicateOptions {
    fn default() -> Self {
        Self {
            external_refs: ExternalEntityRefPolicy::Preserve,
            prefab_policy: PrefabDuplicatePolicy::DuplicateAsIndependent,
            target_parent: None,
            name_suffix: Some(" (Copy)".to_string()),
            scene: None,
        }
    }
}

/// Undoable command that duplicates `source_root` and its complete [`Children`] subtree,
/// remapping internal entity references, applying explicit external-reference and prefab
/// policies, reconstructing parent-child hierarchy, and invalidating transform caches.
pub struct DuplicateSubtreeCommand {
    source_root: Entity,
    options: DuplicateOptions,
    duplicated_root: Option<Entity>,
    old_to_new: HashMap<Entity, Entity>,
}

impl DuplicateSubtreeCommand {
    #[must_use]
    pub fn new(source_root: Entity, options: DuplicateOptions) -> Self {
        Self {
            source_root,
            options,
            duplicated_root: None,
            old_to_new: HashMap::new(),
        }
    }

    #[inline]
    #[must_use]
    pub fn duplicated_root(&self) -> Option<Entity> {
        self.duplicated_root
    }

    #[inline]
    #[must_use]
    pub fn old_to_new(&self) -> &HashMap<Entity, Entity> {
        &self.old_to_new
    }
}

impl EditorCommand for DuplicateSubtreeCommand {
    fn description(&self) -> &str {
        "Duplicate Subtree"
    }

    fn apply(&mut self, world: &mut World) -> Result<(), String> {
        if !world.is_alive(self.source_root) || world.has::<Transient>(self.source_root) {
            return Err("Source entity is stale or transient".to_string());
        }

        let reg = world
            .resource::<SceneTypeRegistry>()
            .cloned()
            .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;

        // 1. Traverse the complete source subtree in deterministic top-down pre-order DFS.
        let source_entities = collect_subtree_preorder(world, self.source_root);
        let source_set: HashSet<Entity> = source_entities.iter().copied().collect();

        let target_scene = self
            .options
            .scene
            .or_else(|| world.get::<SceneMember>(self.source_root).map(|m| m.scene));
        let target_parent = self
            .options
            .target_parent
            .unwrap_or_else(|| world.get::<Parent>(self.source_root).map(|p| p.entity()));

        // 2. Build serialization EntityMap covering internal (1..=N) and external live entities.
        let mut ser_map = EntityMap::with_capacity(world.entity_records().len());
        let mut internal_ids: Vec<(SceneEntityId, Entity)> =
            Vec::with_capacity(source_entities.len());
        for (idx, &entity) in source_entities.iter().enumerate() {
            let sid = SceneEntityId::new((idx as u64) + 1);
            ser_map.insert(sid, entity);
            internal_ids.push((sid, entity));
        }

        let mut external_id_set = HashSet::new();
        let mut external_entries: Vec<(SceneEntityId, Entity)> = Vec::new();
        let mut next_ext = EXTERNAL_SCENE_ID_BASE;
        for (idx, rec) in world.entity_records().iter().enumerate() {
            if !rec.alive {
                continue;
            }
            let e = Entity::new(idx as u32, rec.generation);
            if source_set.contains(&e) {
                continue;
            }
            let sid = SceneEntityId::new(next_ext);
            next_ext += 1;
            ser_map.insert(sid, e);
            external_id_set.insert(sid.get());
            external_entries.push((sid, e));
        }

        // 3. Serialize all registered components for every entity in the subtree, plus record
        //    parent links and optional PrefabInstance snapshots before mutating the world.
        let ser_ctx = SerializeContext::new(&ser_map);
        let mut serialized_nodes: Vec<(
            SceneEntityId,
            Entity,
            Option<Entity>,
            BTreeMap<String, SceneValue>,
            Option<PrefabInstance>,
        )> = Vec::with_capacity(internal_ids.len());

        for &(sid, src_entity) in &internal_ids {
            let mut components = reg
                .serialize_entity(world, src_entity, &ser_ctx)
                .map_err(|e| format!("Failed to serialize entity {src_entity:?}: {e}"))?;
            // Never duplicate PersistentId so copies do not collide with originals.
            components.remove(TYPE_NAME_PERSISTENT_ID);

            if self.options.external_refs == ExternalEntityRefPolicy::Clear {
                for val in components.values_mut() {
                    clear_optional_external_refs(val, &external_id_set);
                }
            }

            let internal_parent = world
                .get::<Parent>(src_entity)
                .map(|p| p.entity())
                .filter(|p| source_set.contains(p));
            let prefab_inst = match self.options.prefab_policy {
                PrefabDuplicatePolicy::DuplicateAsInstance => {
                    world.get::<PrefabInstance>(src_entity).cloned()
                }
                PrefabDuplicatePolicy::DuplicateAsIndependent => None,
            };

            serialized_nodes.push((sid, src_entity, internal_parent, components, prefab_inst));
        }

        // 4. Allocate new ECS entities and construct old->new and deserialization EntityMaps.
        let mut old_to_new: HashMap<Entity, Entity> = HashMap::with_capacity(source_entities.len());
        let mut deser_map = EntityMap::with_capacity(
            source_entities.len()
                + if self.options.external_refs == ExternalEntityRefPolicy::Preserve {
                    external_entries.len()
                } else {
                    0
                },
        );
        let mut spawned_entities: Vec<Entity> = Vec::with_capacity(source_entities.len());

        for &(sid, src_entity, _, _, _) in &serialized_nodes {
            let new_entity = world.spawn();
            old_to_new.insert(src_entity, new_entity);
            deser_map.insert(sid, new_entity);
            spawned_entities.push(new_entity);
        }

        if self.options.external_refs == ExternalEntityRefPolicy::Preserve {
            for &(sid, ext_entity) in &external_entries {
                deser_map.insert(sid, ext_entity);
            }
        }

        // 5. Deserialize components onto new entities (remapping internal refs and validating
        //    required refs). Roll back all spawned entities on any deserialization failure.
        let asset_server = world.remove_resource::<AssetServer>();
        let deser_result: Result<(), String> = (|| {
            let deser_ctx = match asset_server.as_ref() {
                Some(server) => DeserializeContext::with_assets(&deser_map, server, None, None),
                None => DeserializeContext::new(&deser_map),
            };

            for ((_, src_entity, _, components, prefab_inst), &new_entity) in
                serialized_nodes.iter().zip(spawned_entities.iter())
            {
                for (type_name, value) in components {
                    let Some(comp_reg) = reg.component_by_name(type_name) else {
                        continue;
                    };
                    (comp_reg.deserialize)(world, new_entity, value, &deser_ctx).map_err(|e| {
                        format!(
                            "Failed to deserialize component '{type_name}' for duplicate of {src_entity:?}: {e}"
                        )
                    })?;
                }

                // Ensure spatial entities have GlobalTransform + TransformCache initialized.
                if let Some(tf) = world.get::<Transform>(new_entity).copied() {
                    if !world.has::<replicant::GlobalTransform>(new_entity) {
                        let _ = world.add_component(new_entity, replicant::GlobalTransform::from(tf));
                    }
                    if !world.has::<TransformCache>(new_entity) {
                        let _ = world.add_component(new_entity, TransformCache::new());
                    }
                }

                // Rebuild PrefabInstance node_map with duplicated entities when requested.
                if let Some(mut inst) = prefab_inst.clone() {
                    inst.node_map = inst
                        .node_map
                        .into_iter()
                        .filter_map(|(path, old_e)| old_to_new.get(&old_e).copied().map(|ne| (path, ne)))
                        .collect();
                    let _ = world.add_component(new_entity, inst);
                }
            }

            // Run custom post-spawn entity-reference remappers registered in SceneTypeRegistry.
            for &new_entity in &spawned_entities {
                reg.remap_entity_components(world, new_entity, &deser_map)
                    .map_err(|e| format!("Failed to remap entity references: {e}"))?;
            }

            Ok(())
        })();

        if let Some(server) = asset_server {
            world.insert_resource(server);
        }

        if let Err(err) = deser_result {
            for e in spawned_entities {
                if world.is_alive(e) {
                    let _ = world.destroy(e);
                }
            }
            return Err(err);
        }

        // 6. Register duplicated entities into the target managed SceneId (if any).
        if let Some(scene_id) = target_scene
            && let Some(mut mgr) = world.remove_resource::<SceneManager>()
        {
            let mut reg_err = None;
            for &new_entity in &spawned_entities {
                if let Err(e) = mgr.register_entity(world, new_entity, scene_id) {
                    reg_err = Some(e.to_string());
                    break;
                }
            }
            world.insert_resource(mgr);
            if let Some(err) = reg_err {
                for e in spawned_entities {
                    if world.is_alive(e) {
                        let _ = world.destroy(e);
                    }
                }
                return Err(err);
            }
        }

        // 7. Reconstruct internal Parent/Children hierarchy preserving sibling order,
        //    and attach duplicated root under `target_parent`.
        let new_root = old_to_new[&self.source_root];
        if let Some(parent) = target_parent
            && world.is_alive(parent)
        {
            set_parent(world, new_root, parent).map_err(|e| format!("{e:?}"))?;
        }
        for (_, src_entity, internal_parent, _, _) in &serialized_nodes {
            if let Some(old_parent) = internal_parent
                && let (Some(&new_child), Some(&new_parent)) =
                    (old_to_new.get(src_entity), old_to_new.get(old_parent))
            {
                set_parent(world, new_child, new_parent).map_err(|e| format!("{e:?}"))?;
            }
        }

        // 8. Append optional name suffix on the duplicated root.
        if let Some(ref suffix) = self.options.name_suffix
            && !suffix.is_empty()
        {
            let next_name = world
                .get::<Name>(new_root)
                .map(|n| format!("{}{suffix}", n.as_str()))
                .unwrap_or_else(|| format!("Entity{suffix}"));
            let _ = world.add_component(new_root, Name::new(next_name));
        }

        // 9. Invalidate transform caches across the duplicated subtree so propagation runs cleanly.
        invalidate_subtree_transform_caches(world, new_root);

        self.duplicated_root = Some(new_root);
        self.old_to_new = old_to_new;
        Ok(())
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if let Some(root) = self.duplicated_root.take()
            && world.is_alive(root)
        {
            destroy_subtree_local(world, root);
        }
        self.old_to_new.clear();
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Collects `root` and all live non-[`Transient`] [`Children`] descendants in pre-order DFS
/// (cycle-safe, preserving sibling order).
fn collect_subtree_preorder(world: &World, root: Entity) -> Vec<Entity> {
    let mut out = Vec::new();
    let mut visited = HashSet::new();
    let mut stack = vec![root];
    while let Some(entity) = stack.pop() {
        if !visited.insert(entity) || !world.is_alive(entity) || world.has::<Transient>(entity) {
            continue;
        }
        out.push(entity);
        if let Some(children) = world.get::<Children>(entity) {
            for &child in children.as_slice().iter().rev() {
                if world.is_alive(child) && !world.has::<Transient>(child) {
                    stack.push(child);
                }
            }
        }
    }
    out
}

/// Recursively clears optional/list external [`SceneEntityId`] references from `value` while
/// leaving required bare external IDs intact so deserialization fails validation explicitly.
fn clear_optional_external_refs(value: &mut SceneValue, external_ids: &HashSet<u64>) {
    match value {
        SceneValue::Option(opt) => {
            if let Some(inner) = opt.as_deref()
                && matches!(inner, SceneValue::U64(id) if external_ids.contains(id))
            {
                *opt = None;
                return;
            }
            if let Some(inner) = opt.as_deref_mut() {
                clear_optional_external_refs(inner, external_ids);
            }
        }
        SceneValue::Seq(items) => {
            items.retain(|item| !matches!(item, SceneValue::U64(id) if external_ids.contains(id)));
            for item in items.iter_mut() {
                clear_optional_external_refs(item, external_ids);
            }
        }
        SceneValue::Map(map) => {
            for v in map.values_mut() {
                clear_optional_external_refs(v, external_ids);
            }
        }
        SceneValue::Enum { value: inner, .. } => {
            clear_optional_external_refs(inner, external_ids);
        }
        _ => {}
    }
}

fn destroy_subtree_local(world: &mut World, root: Entity) {
    remove_parent(world, root);
    let mut stack = vec![root];
    let mut to_destroy = Vec::new();
    while let Some(entity) = stack.pop() {
        if !world.is_alive(entity) {
            continue;
        }
        if let Some(children) = world.get::<Children>(entity) {
            stack.extend(children.as_slice().iter().copied());
        }
        to_destroy.push(entity);
    }
    for entity in to_destroy.into_iter().rev() {
        let _ = world.destroy(entity);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use replicant::scene::serialization::{entity_serde, option_entity_serde, vec_entity_serde};
    use replicant::{
        AssetPath, PrefabAsset, PrefabDocument, register_builtin_scene_types, spawn_spatial,
    };
    use serde::{Deserialize, Serialize};

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct RequiredRef {
        #[serde(with = "entity_serde")]
        target: Entity,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct MixedRefs {
        #[serde(with = "option_entity_serde")]
        opt_target: Option<Entity>,
        #[serde(with = "vec_entity_serde")]
        targets: Vec<Entity>,
    }

    fn setup_world() -> World {
        let mut world = World::new();
        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();
        reg.register::<RequiredRef>("test::RequiredRef").unwrap();
        reg.register::<MixedRefs>("test::MixedRefs").unwrap();
        world.insert_resource(reg);
        world
    }

    #[test]
    fn duplicate_subtree_remaps_internal_refs_and_respects_external_ref_policies() {
        let mut world = setup_world();
        let external = spawn_spatial(&mut world, Transform::from_xyz(99.0, 0.0, 0.0));
        let character = spawn_spatial(&mut world, Transform::from_xyz(1.0, 2.0, 0.0));
        let weapon = spawn_spatial(&mut world, Transform::from_xyz(0.5, 0.0, 0.0));
        let cam = spawn_spatial(&mut world, Transform::from_xyz(0.0, 1.0, 0.0));

        world
            .add_component(character, Name::new("Character"))
            .unwrap();
        world.add_component(weapon, Name::new("Weapon")).unwrap();
        world.add_component(cam, Name::new("Cam")).unwrap();
        set_parent(&mut world, weapon, character).unwrap();
        set_parent(&mut world, cam, character).unwrap();

        world
            .add_component(
                character,
                MixedRefs {
                    opt_target: Some(external),
                    targets: vec![weapon, external],
                },
            )
            .unwrap();
        world
            .add_component(cam, RequiredRef { target: character })
            .unwrap();

        // 1. Preserve external refs while remapping internal refs.
        let mut cmd_preserve = DuplicateSubtreeCommand::new(
            character,
            DuplicateOptions {
                external_refs: ExternalEntityRefPolicy::Preserve,
                ..DuplicateOptions::default()
            },
        );
        cmd_preserve.apply(&mut world).unwrap();
        let dup_char = cmd_preserve.duplicated_root().unwrap();
        let dup_weapon = cmd_preserve.old_to_new()[&weapon];
        let dup_cam = cmd_preserve.old_to_new()[&cam];

        assert_ne!(dup_char, character);
        assert_eq!(world.get::<Name>(dup_char).unwrap().as_str(), "Character (Copy)");
        assert_eq!(world.get::<Parent>(dup_weapon), Some(&Parent(dup_char)));
        assert_eq!(world.get::<Parent>(dup_cam), Some(&Parent(dup_char)));
        assert_eq!(
            world.get::<RequiredRef>(dup_cam).unwrap().target,
            dup_char,
            "internal required ref must point to duplicated character"
        );
        let dup_mixed = world.get::<MixedRefs>(dup_char).unwrap();
        assert_eq!(dup_mixed.opt_target, Some(external));
        assert_eq!(dup_mixed.targets, vec![dup_weapon, external]);

        // Undo removes duplicated subtree cleanly.
        cmd_preserve.undo(&mut world).unwrap();
        assert!(!world.is_alive(dup_char));
        assert!(!world.is_alive(dup_weapon));
        assert!(!world.is_alive(dup_cam));

        // 2. Clear external refs while still remapping internal refs.
        let mut cmd_clear = DuplicateSubtreeCommand::new(
            character,
            DuplicateOptions {
                external_refs: ExternalEntityRefPolicy::Clear,
                ..DuplicateOptions::default()
            },
        );
        cmd_clear.apply(&mut world).unwrap();
        let dup_char2 = cmd_clear.duplicated_root().unwrap();
        let dup_weapon2 = cmd_clear.old_to_new()[&weapon];
        let dup_cam2 = cmd_clear.old_to_new()[&cam];

        assert_eq!(world.get::<RequiredRef>(dup_cam2).unwrap().target, dup_char2);
        let dup_mixed2 = world.get::<MixedRefs>(dup_char2).unwrap();
        assert_eq!(dup_mixed2.opt_target, None);
        assert_eq!(dup_mixed2.targets, vec![dup_weapon2]);

        // 3. Required external reference under Clear policy must fail validation and roll back.
        world
            .add_component(weapon, RequiredRef { target: external })
            .unwrap();
        let alive_before = world
            .entity_records()
            .iter()
            .filter(|r| r.alive)
            .count();
        let mut cmd_fail = DuplicateSubtreeCommand::new(
            character,
            DuplicateOptions {
                external_refs: ExternalEntityRefPolicy::Clear,
                ..DuplicateOptions::default()
            },
        );
        assert!(cmd_fail.apply(&mut world).is_err());
        let alive_after = world
            .entity_records()
            .iter()
            .filter(|r| r.alive)
            .count();
        assert_eq!(
            alive_before, alive_after,
            "failed duplication must roll back all allocated entities"
        );
    }

    #[test]
    fn duplicate_subtree_honors_prefab_duplication_policies() {
        let mut world = setup_world();
        let root = spawn_spatial(&mut world, Transform::IDENTITY);
        let child = spawn_spatial(&mut world, Transform::from_xyz(1.0, 0.0, 0.0));
        set_parent(&mut world, child, root).unwrap();

        let source_path = AssetPath::assets("prefabs/turret.rprefab.ron").unwrap();
        let mut assets = AssetServer::new();
        assets.register_asset::<PrefabAsset>();
        let handle = assets.add(PrefabAsset {
            path: source_path.clone(),
            document: PrefabDocument {
                version: 1,
                root: SceneEntityId::new(1),
                entities: Vec::new(),
            },
            dependencies: Default::default(),
        });
        let mut node_map = HashMap::new();
        node_map.insert(vec![SceneEntityId::new(1)], root);
        node_map.insert(vec![SceneEntityId::new(2)], child);
        world
            .add_component(
                root,
                PrefabInstance {
                    handle,
                    source_path,
                    node_map,
                    root_overrides: BTreeMap::new(),
                    overrides: Vec::new(),
                    applied_components: HashMap::new(),
                },
            )
            .unwrap();

        // Independent copy strips PrefabInstance.
        let mut cmd_indep = DuplicateSubtreeCommand::new(
            root,
            DuplicateOptions {
                prefab_policy: PrefabDuplicatePolicy::DuplicateAsIndependent,
                ..DuplicateOptions::default()
            },
        );
        cmd_indep.apply(&mut world).unwrap();
        let indep_root = cmd_indep.duplicated_root().unwrap();
        assert!(!world.has::<PrefabInstance>(indep_root));

        // Instance copy preserves PrefabInstance and remaps node_map to duplicated entities.
        let mut cmd_inst = DuplicateSubtreeCommand::new(
            root,
            DuplicateOptions {
                prefab_policy: PrefabDuplicatePolicy::DuplicateAsInstance,
                ..DuplicateOptions::default()
            },
        );
        cmd_inst.apply(&mut world).unwrap();
        let inst_root = cmd_inst.duplicated_root().unwrap();
        let inst_child = cmd_inst.old_to_new()[&child];
        let dup_prefab = world
            .get::<PrefabInstance>(inst_root)
            .expect("DuplicateAsInstance must retain PrefabInstance");
        assert_eq!(dup_prefab.entity_at(&[SceneEntityId::new(1)]), Some(inst_root));
        assert_eq!(dup_prefab.entity_at(&[SceneEntityId::new(2)]), Some(inst_child));
    }
}
