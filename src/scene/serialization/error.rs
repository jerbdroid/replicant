//! Error types for ECS scene serialization, deserialization, and prefab instantiation.

use std::any::TypeId;
use std::fmt;

use cerberus::ecs::{Entity, StaleEntityError};

use super::entity_map::SceneEntityId;
use crate::scene::manager::SceneId;

/// Errors returned by scene serialization, deserialization, type registration, and entity remapping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SceneError {
    /// Error raised while serializing a component, resource, or value into [`super::SceneValue`].
    Serialization(String),
    /// Error raised while deserializing a component, resource, or value from [`super::SceneValue`].
    Deserialization(String),
    /// Error raised while encoding or decoding an external wire format (e.g., RON or binary).
    Format(String),
    /// Document `version` is newer than the highest format version supported by this engine build.
    UnsupportedVersion { found: u32, max_supported: u32 },
    /// Two entities in the same document share the same [`SceneEntityId`].
    DuplicateSceneEntityId(SceneEntityId),
    /// Attempted to deserialize a component whose canonical type name is not registered.
    UnknownComponentType(String),
    /// Attempted to deserialize a resource whose canonical type name is not registered.
    UnknownResourceType(String),
    /// Attempted to register two different Rust types under the same canonical type name.
    DuplicateTypeName {
        type_name: &'static str,
        existing: TypeId,
        attempted: TypeId,
    },
    /// Attempted to register the same Rust type under two different canonical type names.
    DuplicateTypeId {
        type_id: TypeId,
        existing: &'static str,
        attempted: &'static str,
    },
    /// Attempted to register a non-zero-sized type as a virtual-combo tag.
    InvalidTagSize {
        type_name: &'static str,
        size: usize,
    },
    /// Referenced [`SceneEntityId`] does not exist in the active [`super::EntityMap`].
    MissingSceneEntity(SceneEntityId),
    /// Referenced live [`Entity`] does not exist in the active [`super::EntityMap`].
    UnmappedEntity(Entity),
    /// Attempted to operate on a destroyed or stale [`Entity`].
    StaleEntity(Entity),
    /// Failed to resolve a referenced asset (e.g., glTF mesh/material or scene dependency).
    AssetResolution(String),
    /// Circular prefab reference detected (e.g. Prefab A -> Prefab B -> Prefab A).
    PrefabCycle(String),
    /// Prefab document's designated `root` entity does not exist in `entities`.
    MissingPrefabRoot(SceneEntityId),
    /// All 63 dedicated [`crate::scene::IsolationLayer`] slots are currently in use.
    IsolationLayerExhausted,
    /// Referenced [`SceneId`] does not exist or has already been unloaded.
    InvalidScene(SceneId),
    /// Attempted to parent an entity under a parent belonging to a different managed scene.
    CrossSceneParenting {
        child: Entity,
        child_scene: SceneId,
        parent: Entity,
        parent_scene: SceneId,
    },
    /// A scene transition is already in flight and the active [`crate::scene::SceneTransitionPolicy`]
    /// rejected the new request.
    TransitionInProgress {
        active_request_id: u64,
        active_target: String,
    },
    /// A scene asset path failed validation (empty, non-assets domain, invalid segments, or wrong extension).
    InvalidScenePath(String),
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Serialization(msg) => write!(f, "scene serialization error: {msg}"),
            Self::Deserialization(msg) => write!(f, "scene deserialization error: {msg}"),
            Self::Format(msg) => write!(f, "scene format error: {msg}"),
            Self::UnsupportedVersion {
                found,
                max_supported,
            } => write!(
                f,
                "unsupported scene format version {found} (max supported: {max_supported})"
            ),
            Self::DuplicateSceneEntityId(id) => {
                write!(f, "duplicate scene entity id {} in document", id.0)
            }
            Self::UnknownComponentType(name) => {
                write!(f, "unknown serialized component type '{name}'")
            }
            Self::UnknownResourceType(name) => {
                write!(f, "unknown serialized resource type '{name}'")
            }
            Self::DuplicateTypeName { type_name, .. } => {
                write!(f, "duplicate scene type name '{type_name}'")
            }
            Self::DuplicateTypeId {
                existing,
                attempted,
                ..
            } => write!(
                f,
                "Rust type already registered as '{existing}', cannot re-register as '{attempted}'"
            ),
            Self::InvalidTagSize { type_name, size } => write!(
                f,
                "tag type '{type_name}' must be zero-sized, but has size {size}"
            ),
            Self::MissingSceneEntity(id) => {
                write!(f, "missing scene entity id {} in EntityMap", id.0)
            }
            Self::UnmappedEntity(entity) => {
                write!(f, "entity {entity:?} is not mapped in EntityMap")
            }
            Self::StaleEntity(entity) => {
                write!(f, "entity {entity:?} is not alive or has a stale generation")
            }
            Self::AssetResolution(msg) => write!(f, "scene asset resolution error: {msg}"),
            Self::PrefabCycle(path) => write!(f, "circular prefab reference detected at '{path}'"),
            Self::MissingPrefabRoot(id) => {
                write!(f, "prefab root entity id {} not found in prefab document", id.0)
            }
            Self::IsolationLayerExhausted => {
                write!(f, "all dedicated scene isolation layers (1..64) are exhausted")
            }
            Self::InvalidScene(id) => {
                write!(f, "scene {id} is not loaded or has a stale generation")
            }
            Self::CrossSceneParenting {
                child,
                child_scene,
                parent,
                parent_scene,
            } => write!(
                f,
                "cannot parent {child:?} (in {child_scene}) under {parent:?} (in {parent_scene})"
            ),
            Self::TransitionInProgress {
                active_request_id,
                active_target,
            } => write!(
                f,
                "scene transition #{active_request_id} to '{active_target}' is already in progress"
            ),
            Self::InvalidScenePath(msg) => write!(f, "invalid scene asset path: {msg}"),
        }
    }
}

impl std::error::Error for SceneError {}

impl From<StaleEntityError> for SceneError {
    fn from(err: StaleEntityError) -> Self {
        Self::StaleEntity(err.0)
    }
}

impl serde::ser::Error for SceneError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self::Serialization(msg.to_string())
    }
}

impl serde::de::Error for SceneError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self::Deserialization(msg.to_string())
    }
}
