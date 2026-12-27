//! ECS-to-`CollisionWorld` bridge resources maintaining bidirectional `Entity <-> ColliderHandle`
//! mappings and persistent `SensorState`.

use std::collections::HashMap;

use cerberus::ecs::Entity;
use glam::{Vec2, Vec3};
use replicant_collision::{
    ColliderHandle, CollisionWorld2d, CollisionWorld3d, IsolationId, Pose2d, Pose3d, SensorState,
};

use crate::scene::{IsolationLayer, Transform};

/// Encodes an ECS `Entity` into a deterministic 64-bit `owner_id` for `QueryFilter::exclude_owner`.
#[inline]
#[must_use]
pub fn entity_owner_id(entity: Entity) -> u64 {
    (u64::from(entity.generation()) << 32) | u64::from(entity.index())
}

/// Maps Replicant's scene `IsolationLayer` to `replicant_collision::IsolationId`.
#[inline]
#[must_use]
pub const fn isolation_from_layer(layer: IsolationLayer) -> IsolationId {
    IsolationId::new(layer.slot())
}

/// Extracts a 2D `Pose2d` from a 3D ECS `Transform` (XY translation + Z rotation).
#[inline]
#[must_use]
pub fn transform_to_pose_2d(tf: &Transform) -> Pose2d {
    let x_axis = tf.rotation * Vec3::X;
    let rotation = x_axis.y.atan2(x_axis.x);
    Pose2d::new(Vec2::new(tf.translation.x, tf.translation.y), rotation)
}

/// Extracts a 3D `Pose3d` from an ECS `Transform`.
#[inline]
#[must_use]
pub fn transform_to_pose_3d(tf: &Transform) -> Pose3d {
    Pose3d::new(tf.translation, tf.rotation)
}

/// ECS resource bridging `Collider2d` entities with [`CollisionWorld2d`] and [`SensorState`].
#[derive(Debug, Default)]
pub struct CollisionBridge2d {
    pub world: CollisionWorld2d,
    pub sensor_state: SensorState,
    handle_to_entity: HashMap<ColliderHandle, Entity>,
    entity_to_handles: HashMap<Entity, Vec<ColliderHandle>>,
    /// Retains the last known `Entity` for handles destroyed during the current tick so
    /// `TriggerExit { reason: Destroyed }` still reports valid entity IDs.
    pub(crate) destroyed_this_tick: HashMap<ColliderHandle, Entity>,
}

impl CollisionBridge2d {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub fn entity_for_handle(&self, handle: ColliderHandle) -> Option<Entity> {
        self.handle_to_entity
            .get(&handle)
            .copied()
            .or_else(|| self.destroyed_this_tick.get(&handle).copied())
    }

    #[inline]
    #[must_use]
    pub fn handles_for_entity(&self, entity: Entity) -> &[ColliderHandle] {
        self.entity_to_handles
            .get(&entity)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    #[inline]
    #[must_use]
    pub fn primary_handle(&self, entity: Entity) -> Option<ColliderHandle> {
        self.handles_for_entity(entity).first().copied()
    }

    pub(crate) fn register_handle(&mut self, entity: Entity, handle: ColliderHandle) {
        self.handle_to_entity.insert(handle, entity);
        self.entity_to_handles
            .entry(entity)
            .or_default()
            .push(handle);
    }

    pub(crate) fn unregister_entity(&mut self, entity: Entity) {
        if let Some(handles) = self.entity_to_handles.remove(&entity) {
            for h in handles {
                self.handle_to_entity.remove(&h);
                self.destroyed_this_tick.insert(h, entity);
                self.world.remove_collider(h);
            }
        }
    }

    pub(crate) fn tracked_entities(&self) -> Vec<Entity> {
        self.entity_to_handles.keys().copied().collect()
    }

    pub(crate) fn clear_destroyed_this_tick(&mut self) {
        self.destroyed_this_tick.clear();
    }

    /// Resets the collision world, sensor state, and all entity/handle mappings.
    pub fn clear(&mut self) {
        *self = Self::new();
    }
}

/// ECS resource bridging `Collider3d` entities with [`CollisionWorld3d`] and [`SensorState`].
#[derive(Debug, Default)]
pub struct CollisionBridge3d {
    pub world: CollisionWorld3d,
    pub sensor_state: SensorState,
    handle_to_entity: HashMap<ColliderHandle, Entity>,
    entity_to_handles: HashMap<Entity, Vec<ColliderHandle>>,
    pub(crate) destroyed_this_tick: HashMap<ColliderHandle, Entity>,
}

impl CollisionBridge3d {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub fn entity_for_handle(&self, handle: ColliderHandle) -> Option<Entity> {
        self.handle_to_entity
            .get(&handle)
            .copied()
            .or_else(|| self.destroyed_this_tick.get(&handle).copied())
    }

    #[inline]
    #[must_use]
    pub fn handles_for_entity(&self, entity: Entity) -> &[ColliderHandle] {
        self.entity_to_handles
            .get(&entity)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    #[inline]
    #[must_use]
    pub fn primary_handle(&self, entity: Entity) -> Option<ColliderHandle> {
        self.handles_for_entity(entity).first().copied()
    }

    pub(crate) fn register_handle(&mut self, entity: Entity, handle: ColliderHandle) {
        self.handle_to_entity.insert(handle, entity);
        self.entity_to_handles
            .entry(entity)
            .or_default()
            .push(handle);
    }

    pub(crate) fn unregister_entity(&mut self, entity: Entity) {
        if let Some(handles) = self.entity_to_handles.remove(&entity) {
            for h in handles {
                self.handle_to_entity.remove(&h);
                self.destroyed_this_tick.insert(h, entity);
                self.world.remove_collider(h);
            }
        }
    }

    pub(crate) fn tracked_entities(&self) -> Vec<Entity> {
        self.entity_to_handles.keys().copied().collect()
    }

    pub(crate) fn clear_destroyed_this_tick(&mut self) {
        self.destroyed_this_tick.clear();
    }

    /// Resets the collision world, sensor state, and all entity/handle mappings.
    pub fn clear(&mut self) {
        *self = Self::new();
    }
}
