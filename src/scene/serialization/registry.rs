//! Type-erased component and resource serialization registry ([`SceneTypeRegistry`]).

use std::any::TypeId;
use std::collections::{BTreeMap, HashMap};

use cerberus::ecs::{Component, Entity, Resource, World};
use serde::Serialize;
use serde::de::DeserializeOwned;

use super::entity_map::{
    DeserializeContext, EntityMap, SerializeContext, with_active_entity_map,
};
use super::error::SceneError;
use super::value::{SceneValue, from_scene_value, to_scene_value};

/// Type-erased serialize callback for a registered ECS component.
pub type SerializeComponentFn =
    fn(&World, Entity, &SerializeContext<'_>) -> Option<Result<SceneValue, SceneError>>;

/// Type-erased deserialize callback for a registered ECS component.
pub type DeserializeComponentFn =
    fn(&mut World, Entity, &SceneValue, &DeserializeContext<'_>) -> Result<(), SceneError>;

/// Type-erased removal callback for a registered ECS component (used for prefab overrides).
pub type RemoveComponentFn = fn(&mut World, Entity) -> Result<bool, SceneError>;

/// Optional post-spawn entity-reference remapping callback for a registered ECS component.
pub type RemapComponentEntitiesFn =
    fn(&mut World, Entity, &EntityMap) -> Result<(), SceneError>;

/// Type-erased serialize callback for a registered ECS [`Resource`].
pub type SerializeResourceFn =
    fn(&World, &SerializeContext<'_>) -> Option<Result<SceneValue, SceneError>>;

/// Type-erased deserialize callback for a registered ECS [`Resource`].
pub type DeserializeResourceFn =
    fn(&mut World, &SceneValue, &DeserializeContext<'_>) -> Result<(), SceneError>;

/// Type-erased registration entry for a single ECS component type.
#[derive(Clone, Copy)]
pub struct ComponentRegistration {
    /// Stable, human-readable canonical type name written to scene/prefab files
    /// (e.g., `"replicant::Transform"` or `"game::Health"`).
    pub type_name: &'static str,
    pub type_id: TypeId,
    /// `true` for zero-sized virtual-combo tags registered via [`SceneTypeRegistry::register_tag`].
    pub is_tag: bool,
    pub serialize: SerializeComponentFn,
    pub deserialize: DeserializeComponentFn,
    pub remove: RemoveComponentFn,
    pub remap_entities: Option<RemapComponentEntitiesFn>,
}

impl std::fmt::Debug for ComponentRegistration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComponentRegistration")
            .field("type_name", &self.type_name)
            .field("type_id", &self.type_id)
            .field("is_tag", &self.is_tag)
            .field("has_entity_remap", &self.remap_entities.is_some())
            .finish()
    }
}

/// Type-erased registration entry for a single ECS [`Resource`] type.
#[derive(Clone, Copy)]
pub struct ResourceRegistration {
    pub type_name: &'static str,
    pub type_id: TypeId,
    pub serialize: SerializeResourceFn,
    pub deserialize: DeserializeResourceFn,
}

impl std::fmt::Debug for ResourceRegistration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResourceRegistration")
            .field("type_name", &self.type_name)
            .field("type_id", &self.type_id)
            .finish()
    }
}

/// Policy controlling how [`SceneTypeRegistry::deserialize_entity`] handles component type names
/// that are not present in the registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnknownTypePolicy {
    /// Return [`SceneError::UnknownComponentType`] / [`SceneError::UnknownResourceType`].
    #[default]
    Error,
    /// Log a warning for each unregistered component/resource entry and continue deserializing.
    Warn,
    /// Silently ignore unregistered component/resource entries during deserialization.
    Ignore,
}

/// Registry mapping stable canonical type names to type-erased component and resource
/// serializers/deserializers for a `cerberus::ecs::World`.
///
/// Stored as a singleton resource in [`World`] (pre-inserted by `EngineRuntime`).
#[derive(Debug, Default, Clone)]
pub struct SceneTypeRegistry {
    components: Vec<ComponentRegistration>,
    component_by_name: HashMap<&'static str, usize>,
    component_by_type: HashMap<TypeId, usize>,
    resources: Vec<ResourceRegistration>,
    resource_by_name: HashMap<&'static str, usize>,
    resource_by_type: HashMap<TypeId, usize>,
}

impl SceneTypeRegistry {
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a standard `Serialize + DeserializeOwned` ECS component under `type_name`.
    ///
    /// During serialization and deserialization, the active [`EntityMap`] is installed on the
    /// current thread so fields annotated with `#[serde(with = "entity_serde")]` (or
    /// `option_entity_serde` / `vec_entity_serde`) automatically translate between `Entity` and
    /// [`super::SceneEntityId`].
    pub fn register<T>(&mut self, type_name: &'static str) -> Result<&mut Self, SceneError>
    where
        T: Component + Serialize + DeserializeOwned,
    {
        self.register_custom(ComponentRegistration {
            type_name,
            type_id: TypeId::of::<T>(),
            is_tag: false,
            serialize: serialize_default::<T>,
            deserialize: deserialize_default::<T>,
            remove: remove_default::<T>,
            remap_entities: None,
        })
    }

    /// Registers a zero-sized [`Component`] as a `cerberus` virtual-combo tag under `type_name`.
    ///
    /// Serializes as [`SceneValue::Unit`] and automatically calls `world.register_tag::<T>()`
    /// before attaching the tag on deserialization.
    pub fn register_tag<T>(&mut self, type_name: &'static str) -> Result<&mut Self, SceneError>
    where
        T: Component + Default,
    {
        let size = std::mem::size_of::<T>();
        if size != 0 {
            return Err(SceneError::InvalidTagSize { type_name, size });
        }
        self.register_custom(ComponentRegistration {
            type_name,
            type_id: TypeId::of::<T>(),
            is_tag: true,
            serialize: serialize_tag::<T>,
            deserialize: deserialize_tag::<T>,
            remove: remove_default::<T>,
            remap_entities: None,
        })
    }

    /// Registers a `Serialize + DeserializeOwned` ECS component along with an explicit post-spawn
    /// `remap_entities` callback invoked after all entities are spawned in [`EntityMap`].
    pub fn register_with_entity_remap<T>(
        &mut self,
        type_name: &'static str,
        remap_entities: RemapComponentEntitiesFn,
    ) -> Result<&mut Self, SceneError>
    where
        T: Component + Serialize + DeserializeOwned,
    {
        self.register_custom(ComponentRegistration {
            type_name,
            type_id: TypeId::of::<T>(),
            is_tag: false,
            serialize: serialize_default::<T>,
            deserialize: deserialize_default::<T>,
            remove: remove_default::<T>,
            remap_entities: Some(remap_entities),
        })
    }

    /// Registers a fully custom [`ComponentRegistration`] (e.g., proxy serialization for
    /// components containing runtime GPU handles or derived caches).
    pub fn register_custom(
        &mut self,
        registration: ComponentRegistration,
    ) -> Result<&mut Self, SceneError> {
        if let Some(&idx) = self.component_by_name.get(registration.type_name) {
            let existing = self.components[idx].type_id;
            if existing == registration.type_id {
                // Idempotent re-registration with the same type_name + TypeId updates callbacks.
                self.components[idx] = registration;
                return Ok(self);
            }
            return Err(SceneError::DuplicateTypeName {
                type_name: registration.type_name,
                existing,
                attempted: registration.type_id,
            });
        }
        if let Some(&idx) = self.component_by_type.get(&registration.type_id) {
            return Err(SceneError::DuplicateTypeId {
                type_id: registration.type_id,
                existing: self.components[idx].type_name,
                attempted: registration.type_name,
            });
        }

        let idx = self.components.len();
        self.components.push(registration);
        self.component_by_name.insert(registration.type_name, idx);
        self.component_by_type.insert(registration.type_id, idx);
        Ok(self)
    }

    /// Registers a `Serialize + DeserializeOwned` ECS [`Resource`] under `type_name`.
    pub fn register_resource<R>(&mut self, type_name: &'static str) -> Result<&mut Self, SceneError>
    where
        R: Resource + Serialize + DeserializeOwned,
    {
        self.register_resource_custom(ResourceRegistration {
            type_name,
            type_id: TypeId::of::<R>(),
            serialize: serialize_resource_default::<R>,
            deserialize: deserialize_resource_default::<R>,
        })
    }

    /// Registers a custom [`ResourceRegistration`].
    pub fn register_resource_custom(
        &mut self,
        registration: ResourceRegistration,
    ) -> Result<&mut Self, SceneError> {
        if let Some(&idx) = self.resource_by_name.get(registration.type_name) {
            let existing = self.resources[idx].type_id;
            if existing == registration.type_id {
                self.resources[idx] = registration;
                return Ok(self);
            }
            return Err(SceneError::DuplicateTypeName {
                type_name: registration.type_name,
                existing,
                attempted: registration.type_id,
            });
        }
        if let Some(&idx) = self.resource_by_type.get(&registration.type_id) {
            return Err(SceneError::DuplicateTypeId {
                type_id: registration.type_id,
                existing: self.resources[idx].type_name,
                attempted: registration.type_name,
            });
        }

        let idx = self.resources.len();
        self.resources.push(registration);
        self.resource_by_name.insert(registration.type_name, idx);
        self.resource_by_type.insert(registration.type_id, idx);
        Ok(self)
    }

    #[inline]
    #[must_use]
    pub fn component_by_name(&self, type_name: &str) -> Option<&ComponentRegistration> {
        self.component_by_name
            .get(type_name)
            .map(|&idx| &self.components[idx])
    }

    #[inline]
    #[must_use]
    pub fn component_by_type(&self, type_id: TypeId) -> Option<&ComponentRegistration> {
        self.component_by_type
            .get(&type_id)
            .map(|&idx| &self.components[idx])
    }

    #[inline]
    #[must_use]
    pub fn is_component_registered<T: Component>(&self) -> bool {
        self.component_by_type.contains_key(&TypeId::of::<T>())
    }

    #[inline]
    #[must_use]
    pub fn type_name_of<T: Component>(&self) -> Option<&'static str> {
        self.component_by_type(TypeId::of::<T>())
            .map(|reg| reg.type_name)
    }

    #[inline]
    #[must_use]
    pub fn components(&self) -> &[ComponentRegistration] {
        &self.components
    }

    #[inline]
    #[must_use]
    pub fn resource_by_name(&self, type_name: &str) -> Option<&ResourceRegistration> {
        self.resource_by_name
            .get(type_name)
            .map(|&idx| &self.resources[idx])
    }

    #[inline]
    #[must_use]
    pub fn resources(&self) -> &[ResourceRegistration] {
        &self.resources
    }

    /// Serializes all registered components present on `entity` into a deterministic
    /// `BTreeMap<type_name, SceneValue>`.
    pub fn serialize_entity(
        &self,
        world: &World,
        entity: Entity,
        ctx: &SerializeContext<'_>,
    ) -> Result<BTreeMap<String, SceneValue>, SceneError> {
        if !world.is_alive(entity) {
            return Err(SceneError::StaleEntity(entity));
        }
        let mut out = BTreeMap::new();
        for reg in &self.components {
            if let Some(res) = (reg.serialize)(world, entity, ctx) {
                out.insert(reg.type_name.to_string(), res?);
            }
        }
        Ok(out)
    }

    /// Deserializes and attaches all component entries in `components` onto `entity`.
    pub fn deserialize_entity(
        &self,
        world: &mut World,
        entity: Entity,
        components: &BTreeMap<String, SceneValue>,
        ctx: &DeserializeContext<'_>,
        unknown_policy: UnknownTypePolicy,
    ) -> Result<(), SceneError> {
        if !world.is_alive(entity) {
            return Err(SceneError::StaleEntity(entity));
        }
        for (type_name, value) in components {
            let Some(reg) = self.component_by_name(type_name) else {
                match unknown_policy {
                    UnknownTypePolicy::Error => {
                        return Err(SceneError::UnknownComponentType(type_name.clone()));
                    }
                    UnknownTypePolicy::Warn => {
                        log::warn!(
                            "[scene] skipping unknown component type '{type_name}' on {entity:?}"
                        );
                        continue;
                    }
                    UnknownTypePolicy::Ignore => continue,
                }
            };
            (reg.deserialize)(world, entity, value, ctx)?;
        }
        Ok(())
    }

    /// Removes a component identified by its canonical `type_name` from `entity`.
    pub fn remove_component_by_name(
        &self,
        world: &mut World,
        entity: Entity,
        type_name: &str,
        unknown_policy: UnknownTypePolicy,
    ) -> Result<bool, SceneError> {
        let Some(reg) = self.component_by_name(type_name) else {
            return match unknown_policy {
                UnknownTypePolicy::Error => {
                    Err(SceneError::UnknownComponentType(type_name.to_string()))
                }
                UnknownTypePolicy::Warn => {
                    log::warn!(
                        "[scene] skipping removal of unknown component type '{type_name}' on {entity:?}"
                    );
                    Ok(false)
                }
                UnknownTypePolicy::Ignore => Ok(false),
            };
        };
        (reg.remove)(world, entity)
    }

    /// Invokes all registered `remap_entities` callbacks on `entity`.
    pub fn remap_entity_components(
        &self,
        world: &mut World,
        entity: Entity,
        entity_map: &EntityMap,
    ) -> Result<(), SceneError> {
        if !world.is_alive(entity) {
            return Err(SceneError::StaleEntity(entity));
        }
        for reg in &self.components {
            if let Some(remap) = reg.remap_entities {
                remap(world, entity, entity_map)?;
            }
        }
        Ok(())
    }

    /// Serializes all registered [`Resource`]s currently present in `world`.
    pub fn serialize_resources(
        &self,
        world: &World,
        ctx: &SerializeContext<'_>,
    ) -> Result<BTreeMap<String, SceneValue>, SceneError> {
        let mut out = BTreeMap::new();
        for reg in &self.resources {
            if let Some(res) = (reg.serialize)(world, ctx) {
                out.insert(reg.type_name.to_string(), res?);
            }
        }
        Ok(out)
    }

    /// Deserializes and inserts all resources in `resources` into `world`.
    pub fn deserialize_resources(
        &self,
        world: &mut World,
        resources: &BTreeMap<String, SceneValue>,
        ctx: &DeserializeContext<'_>,
        unknown_policy: UnknownTypePolicy,
    ) -> Result<(), SceneError> {
        for (type_name, value) in resources {
            let Some(reg) = self.resource_by_name(type_name) else {
                match unknown_policy {
                    UnknownTypePolicy::Error => {
                        return Err(SceneError::UnknownResourceType(type_name.clone()));
                    }
                    UnknownTypePolicy::Warn => {
                        log::warn!("[scene] skipping unknown resource type '{type_name}'");
                        continue;
                    }
                    UnknownTypePolicy::Ignore => continue,
                }
            };
            (reg.deserialize)(world, value, ctx)?;
        }
        Ok(())
    }
}

fn serialize_default<T: Component + Serialize>(
    world: &World,
    entity: Entity,
    ctx: &SerializeContext<'_>,
) -> Option<Result<SceneValue, SceneError>> {
    let component = world.get::<T>(entity)?;
    Some(with_active_entity_map(ctx.entity_map, || {
        to_scene_value(component)
    }))
}

fn deserialize_default<T: Component + DeserializeOwned>(
    world: &mut World,
    entity: Entity,
    value: &SceneValue,
    ctx: &DeserializeContext<'_>,
) -> Result<(), SceneError> {
    let component: T = with_active_entity_map(ctx.entity_map, || from_scene_value(value))?;
    world.add_component(entity, component)?;
    Ok(())
}

fn serialize_tag<T: Component>(
    world: &World,
    entity: Entity,
    _ctx: &SerializeContext<'_>,
) -> Option<Result<SceneValue, SceneError>> {
    world.has::<T>(entity).then_some(Ok(SceneValue::Unit))
}

fn deserialize_tag<T: Component + Default>(
    world: &mut World,
    entity: Entity,
    value: &SceneValue,
    _ctx: &DeserializeContext<'_>,
) -> Result<(), SceneError> {
    if !value.is_unit() {
        return Err(SceneError::Deserialization(format!(
            "expected unit value for tag component, got {value:?}"
        )));
    }
    world.register_tag::<T>();
    world.add_component(entity, T::default())?;
    Ok(())
}

fn remove_default<T: Component>(world: &mut World, entity: Entity) -> Result<bool, SceneError> {
    Ok(world.remove_component::<T>(entity)?.is_some())
}

fn serialize_resource_default<R: Resource + Serialize>(
    world: &World,
    ctx: &SerializeContext<'_>,
) -> Option<Result<SceneValue, SceneError>> {
    let resource = world.resource::<R>()?;
    Some(with_active_entity_map(ctx.entity_map, || {
        to_scene_value(resource)
    }))
}

fn deserialize_resource_default<R: Resource + DeserializeOwned>(
    world: &mut World,
    value: &SceneValue,
    ctx: &DeserializeContext<'_>,
) -> Result<(), SceneError> {
    let resource: R = with_active_entity_map(ctx.entity_map, || from_scene_value(value))?;
    world.insert_resource(resource);
    Ok(())
}
