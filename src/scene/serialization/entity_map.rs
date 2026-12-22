//! Stable scene entity identities, [`EntityMap`] bidirectional lookup, [`Transient`] tag,
//! and scoped `serde` helpers for cross-entity [`Entity`] references.

use std::cell::Cell;
use std::collections::HashMap;
use std::fmt;

use cerberus::ecs::Entity;
use replicant_assets::{AssetPath, AssetServer, Handle, LoadContext, UntypedHandle};
use replicant_gltf::GltfAsset;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de, ser};

use super::error::SceneError;
use super::prefab::PrefabAsset;

/// Stable entity identifier within a single serialized scene or prefab document.
///
/// Unlike `cerberus::ecs::Entity`, which carries session-local `(index, generation)` values,
/// `SceneEntityId` persists across runs and is remapped to/from live `Entity` handles via
/// [`EntityMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SceneEntityId(pub u64);

impl SceneEntityId {
    #[inline]
    #[must_use]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for SceneEntityId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SceneEntityId({})", self.0)
    }
}

/// Optional component that pins an entity to a stable [`SceneEntityId`] across saves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PersistentId(pub u64);

impl PersistentId {
    #[inline]
    #[must_use]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    #[inline]
    #[must_use]
    pub const fn as_scene_id(self) -> SceneEntityId {
        SceneEntityId(self.0)
    }
}

/// Zero-sized ECS tag marking an entity as transient (excluded from world serialization).
///
/// Register with `world.register_tag::<Transient>()` (done automatically by `EngineRuntime`)
/// so tagging/untagging entities never copies dense component buckets.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Transient;

/// Bidirectional mapping between persistent [`SceneEntityId`]s and live [`Entity`] handles.
#[derive(Debug, Default, Clone)]
pub struct EntityMap {
    scene_to_entity: HashMap<SceneEntityId, Entity>,
    entity_to_scene: HashMap<Entity, SceneEntityId>,
}

impl EntityMap {
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            scene_to_entity: HashMap::with_capacity(capacity),
            entity_to_scene: HashMap::with_capacity(capacity),
        }
    }

    /// Inserts a bidirectional mapping between `scene_id` and `entity`.
    ///
    /// Replaces any prior mapping associated with either `scene_id` or `entity`.
    pub fn insert(&mut self, scene_id: SceneEntityId, entity: Entity) {
        if let Some(prev_entity) = self.scene_to_entity.insert(scene_id, entity) {
            self.entity_to_scene.remove(&prev_entity);
        }
        if let Some(prev_scene_id) = self.entity_to_scene.insert(entity, scene_id) {
            self.scene_to_entity.remove(&prev_scene_id);
        }
    }

    /// Looks up the live [`Entity`] for `scene_id`.
    #[inline]
    #[must_use]
    pub fn get_entity(&self, scene_id: SceneEntityId) -> Option<Entity> {
        self.scene_to_entity.get(&scene_id).copied()
    }

    /// Looks up the [`SceneEntityId`] for a live `entity`.
    #[inline]
    #[must_use]
    pub fn get_scene_id(&self, entity: Entity) -> Option<SceneEntityId> {
        self.entity_to_scene.get(&entity).copied()
    }

    /// Resolves `scene_id` to a live [`Entity`], returning [`SceneError::MissingSceneEntity`]
    /// if absent.
    #[inline]
    pub fn resolve_entity(&self, scene_id: SceneEntityId) -> Result<Entity, SceneError> {
        self.get_entity(scene_id)
            .ok_or(SceneError::MissingSceneEntity(scene_id))
    }

    /// Resolves a live `entity` to its [`SceneEntityId`], returning [`SceneError::UnmappedEntity`]
    /// if absent.
    #[inline]
    pub fn resolve_scene_id(&self, entity: Entity) -> Result<SceneEntityId, SceneError> {
        self.get_scene_id(entity)
            .ok_or(SceneError::UnmappedEntity(entity))
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.scene_to_entity.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.scene_to_entity.is_empty()
    }

    /// Iterates over all `(SceneEntityId, Entity)` pairs in the map.
    pub fn iter(&self) -> impl Iterator<Item = (SceneEntityId, Entity)> + '_ {
        self.scene_to_entity.iter().map(|(&id, &e)| (id, e))
    }
}

/// Context passed into component and resource serializers.
#[derive(Debug, Clone, Copy)]
pub struct SerializeContext<'a> {
    pub entity_map: &'a EntityMap,
}

impl<'a> SerializeContext<'a> {
    #[inline]
    #[must_use]
    pub const fn new(entity_map: &'a EntityMap) -> Self {
        Self { entity_map }
    }

    #[inline]
    pub fn entity_to_scene_id(&self, entity: Entity) -> Result<SceneEntityId, SceneError> {
        self.entity_map.resolve_scene_id(entity)
    }
}

/// Context passed into component and resource deserializers.
#[derive(Clone, Copy)]
pub struct DeserializeContext<'a> {
    pub entity_map: &'a EntityMap,
    pub asset_server: Option<&'a AssetServer>,
    pub dependencies: Option<&'a HashMap<AssetPath, UntypedHandle>>,
    pub base_path: Option<&'a AssetPath>,
}

impl std::fmt::Debug for DeserializeContext<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeserializeContext")
            .field("entity_map_len", &self.entity_map.len())
            .field("has_asset_server", &self.asset_server.is_some())
            .field(
                "dependencies_len",
                &self.dependencies.map(HashMap::len).unwrap_or(0),
            )
            .field("base_path", &self.base_path)
            .finish()
    }
}

impl<'a> DeserializeContext<'a> {
    #[inline]
    #[must_use]
    pub const fn new(entity_map: &'a EntityMap) -> Self {
        Self {
            entity_map,
            asset_server: None,
            dependencies: None,
            base_path: None,
        }
    }

    /// Creates a [`DeserializeContext`] wired to a live [`AssetServer`] and resolved scene
    /// dependencies for instantiating asset-backed components (`GltfSceneRef`, `RenderAssetBinding`).
    #[inline]
    #[must_use]
    pub const fn with_assets(
        entity_map: &'a EntityMap,
        asset_server: &'a AssetServer,
        dependencies: Option<&'a HashMap<AssetPath, UntypedHandle>>,
        base_path: Option<&'a AssetPath>,
    ) -> Self {
        Self {
            entity_map,
            asset_server: Some(asset_server),
            dependencies,
            base_path,
        }
    }

    #[inline]
    pub fn scene_id_to_entity(&self, scene_id: SceneEntityId) -> Result<Entity, SceneError> {
        self.entity_map.resolve_entity(scene_id)
    }

    /// Resolves a logical or relative asset path string against [`Self::base_path`] (if set),
    /// falling back to [`AssetPath::parse`].
    pub fn resolve_asset_path(&self, raw: &str) -> Result<AssetPath, SceneError> {
        if let Some(base) = self.base_path {
            let load_ctx = LoadContext::new(base.clone());
            let uri = load_ctx
                .resolve_relative(raw)
                .map_err(|e| SceneError::AssetResolution(e.to_string()))?;
            Ok(AssetPath::from_uri(uri))
        } else {
            AssetPath::parse(raw).map_err(|e| SceneError::AssetResolution(e.to_string()))
        }
    }

    /// Resolves a loaded [`GltfAsset`] and strong [`Handle<GltfAsset>`] from the active
    /// [`AssetServer`] and dependency map.
    pub fn resolve_gltf(&self, raw_path: &str) -> Result<(&'a GltfAsset, Handle<GltfAsset>), SceneError> {
        let server = self.asset_server.ok_or_else(|| {
            SceneError::AssetResolution(format!(
                "cannot resolve glTF asset '{raw_path}' without an AssetServer in DeserializeContext"
            ))
        })?;
        let asset_path = self.resolve_asset_path(raw_path)?;

        let handle = self
            .dependencies
            .and_then(|deps| deps.get(&asset_path))
            .and_then(UntypedHandle::clone_typed::<GltfAsset>)
            .unwrap_or_else(|| server.load::<GltfAsset>(asset_path.clone()));

        let gltf = server.get(handle.id()).ok_or_else(|| {
            SceneError::AssetResolution(format!(
                "glTF asset '{asset_path}' is not loaded in AssetServer (state: {:?})",
                server.state(handle.id())
            ))
        })?;
        Ok((gltf, handle))
    }

    /// Resolves a loaded [`PrefabAsset`], its strong [`Handle<PrefabAsset>`], and canonical
    /// [`AssetPath`] from the active [`AssetServer`] and dependency map.
    pub fn resolve_prefab(
        &self,
        raw_path: &str,
    ) -> Result<(&'a PrefabAsset, Handle<PrefabAsset>, AssetPath), SceneError> {
        let server = self.asset_server.ok_or_else(|| {
            SceneError::AssetResolution(format!(
                "cannot resolve PrefabAsset '{raw_path}' without an AssetServer in DeserializeContext"
            ))
        })?;
        let asset_path = self.resolve_asset_path(raw_path)?;

        let handle = self
            .dependencies
            .and_then(|deps| deps.get(&asset_path))
            .and_then(UntypedHandle::clone_typed::<PrefabAsset>)
            .unwrap_or_else(|| server.load::<PrefabAsset>(asset_path.clone()));

        let prefab = server.get(handle.id()).ok_or_else(|| {
            SceneError::AssetResolution(format!(
                "PrefabAsset '{asset_path}' is not loaded in AssetServer (state: {:?})",
                server.state(handle.id())
            ))
        })?;
        Ok((prefab, handle, asset_path))
    }
}

// ---------------------------------------------------------------------------
// Thread-local scoped EntityMap for zero-boilerplate `#[serde(with = ...)]`
// ---------------------------------------------------------------------------

thread_local! {
    static ACTIVE_ENTITY_MAP: Cell<*const EntityMap> = const { Cell::new(std::ptr::null()) };
}

struct ActiveEntityMapGuard {
    previous: *const EntityMap,
}

impl Drop for ActiveEntityMapGuard {
    fn drop(&mut self) {
        ACTIVE_ENTITY_MAP.with(|slot| slot.set(self.previous));
    }
}

/// Executes `f` with `entity_map` installed as the thread-local active map for
/// [`entity_serde`], [`option_entity_serde`], and [`vec_entity_serde`].
pub fn with_active_entity_map<R>(entity_map: &EntityMap, f: impl FnOnce() -> R) -> R {
    let ptr: *const EntityMap = entity_map;
    let previous = ACTIVE_ENTITY_MAP.with(|slot| slot.replace(ptr));
    let _guard = ActiveEntityMapGuard { previous };
    f()
}

fn with_current_entity_map<R, E>(
    missing_msg: &'static str,
    on_missing: impl FnOnce(&'static str) -> E,
    f: impl FnOnce(&EntityMap) -> Result<R, E>,
) -> Result<R, E> {
    let ptr = ACTIVE_ENTITY_MAP.with(Cell::get);
    if ptr.is_null() {
        return Err(on_missing(missing_msg));
    }
    // SAFETY: `ptr` is set exclusively by `with_active_entity_map` for the duration of its
    // stack frame and restored by `ActiveEntityMapGuard::drop` even on unwind.
    let map = unsafe { &*ptr };
    f(map)
}

/// `#[serde(with = "entity_serde")]` helper that serializes a `cerberus::ecs::Entity` as its
/// stable [`SceneEntityId`] and resolves it back to a live `Entity` via the active [`EntityMap`].
pub mod entity_serde {
    use super::*;

    pub fn serialize<S: Serializer>(entity: &Entity, serializer: S) -> Result<S::Ok, S::Error> {
        let scene_id = with_current_entity_map(
            "entity_serde::serialize requires an active EntityMap (via SceneTypeRegistry or with_active_entity_map)",
            ser::Error::custom,
            |map| {
                map.resolve_scene_id(*entity)
                    .map_err(ser::Error::custom)
            },
        )?;
        scene_id.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Entity, D::Error> {
        let scene_id = SceneEntityId::deserialize(deserializer)?;
        with_current_entity_map(
            "entity_serde::deserialize requires an active EntityMap (via SceneTypeRegistry or with_active_entity_map)",
            de::Error::custom,
            |map| {
                map.resolve_entity(scene_id)
                    .map_err(de::Error::custom)
            },
        )
    }
}

/// `#[serde(with = "option_entity_serde")]` helper for `Option<Entity>` fields.
pub mod option_entity_serde {
    use super::*;

    pub fn serialize<S: Serializer>(
        entity: &Option<Entity>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match entity {
            None => serializer.serialize_none(),
            Some(e) => {
                let scene_id = with_current_entity_map(
                    "option_entity_serde::serialize requires an active EntityMap",
                    ser::Error::custom,
                    |map| map.resolve_scene_id(*e).map_err(ser::Error::custom),
                )?;
                serializer.serialize_some(&scene_id)
            }
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Entity>, D::Error> {
        let opt = Option::<SceneEntityId>::deserialize(deserializer)?;
        match opt {
            None => Ok(None),
            Some(scene_id) => with_current_entity_map(
                "option_entity_serde::deserialize requires an active EntityMap",
                de::Error::custom,
                |map| map.resolve_entity(scene_id).map_err(de::Error::custom),
            )
            .map(Some),
        }
    }
}

/// `#[serde(with = "vec_entity_serde")]` helper for `Vec<Entity>` fields.
pub mod vec_entity_serde {
    use super::*;

    pub fn serialize<S: Serializer>(entities: &[Entity], serializer: S) -> Result<S::Ok, S::Error> {
        let scene_ids = with_current_entity_map(
            "vec_entity_serde::serialize requires an active EntityMap",
            ser::Error::custom,
            |map| {
                entities
                    .iter()
                    .map(|&e| map.resolve_scene_id(e).map_err(ser::Error::custom))
                    .collect::<Result<Vec<_>, _>>()
            },
        )?;
        scene_ids.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Entity>, D::Error> {
        let scene_ids = Vec::<SceneEntityId>::deserialize(deserializer)?;
        with_current_entity_map(
            "vec_entity_serde::deserialize requires an active EntityMap",
            de::Error::custom,
            |map| {
                scene_ids
                    .into_iter()
                    .map(|id| map.resolve_entity(id).map_err(de::Error::custom))
                    .collect::<Result<Vec<_>, _>>()
            },
        )
    }
}
