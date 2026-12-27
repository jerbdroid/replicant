//! ECS-to-`CollisionWorld` bridge resources maintaining bidirectional `Entity <-> ColliderHandle`
//! mappings and persistent `SensorState`.

use std::collections::HashMap;

use cerberus::ecs::Entity;
use glam::{Mat3, Quat, Vec2, Vec3};
use replicant_collision::{
    ColliderHandle, CollisionWorld2d, CollisionWorld3d, IsolationId, Pose2d, Pose3d, SensorState,
};

use crate::scene::{GlobalTransform, IsolationLayer, Transform};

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

/// Extracts a 2D `Pose2d` from a world-space `GlobalTransform` (XY translation + Z rotation).
#[inline]
#[must_use]
pub fn global_transform_to_pose_2d(gt: &GlobalTransform) -> Pose2d {
    let mat = gt.to_mat4();
    let t = mat.w_axis;
    let mut x = Vec2::new(mat.x_axis.x, mat.x_axis.y);
    let y = Vec2::new(mat.y_axis.x, mat.y_axis.y);
    // Guard against reflection (negative 2D determinant) so mirroring along X doesn't flip rotation by PI.
    if x.perp_dot(y) < 0.0 {
        x = -x;
    }
    let rotation = if x.length_squared() > 1e-12 {
        x.y.atan2(x.x)
    } else {
        0.0
    };
    Pose2d::new(Vec2::new(t.x, t.y), rotation)
}

/// Extracts the unsigned XY scale from a world-space `GlobalTransform`.
#[inline]
#[must_use]
pub fn global_transform_scale_2d(gt: &GlobalTransform) -> Vec2 {
    let mat = gt.to_mat4();
    let sx = Vec2::new(mat.x_axis.x, mat.x_axis.y).length();
    let sy = Vec2::new(mat.y_axis.x, mat.y_axis.y).length();
    Vec2::new(
        if sx.is_finite() { sx } else { 1.0 },
        if sy.is_finite() { sy } else { 1.0 },
    )
}

/// Extracts a 3D `Pose3d` from a world-space `GlobalTransform`.
#[inline]
#[must_use]
pub fn global_transform_to_pose_3d(gt: &GlobalTransform) -> Pose3d {
    let mat = gt.to_mat4();
    let translation = mat.w_axis.truncate();
    let mut x = mat.x_axis.truncate();
    let mut y = mat.y_axis.truncate();
    let mut z = mat.z_axis.truncate();
    let lx = x.length();
    let ly = y.length();
    let lz = z.length();
    let rotation = if lx > 1e-6 && ly > 1e-6 && lz > 1e-6 {
        x /= lx;
        y /= ly;
        z /= lz;
        // Handle reflection (negative determinant) so Mat3 is a proper right-handed rotation.
        if x.cross(y).dot(z) < 0.0 {
            x = -x;
        }
        Quat::from_mat3(&Mat3::from_cols(x, y, z)).normalize()
    } else {
        Quat::IDENTITY
    };
    Pose3d::new(translation, rotation)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn global_transform_to_pose_2d_and_3d_handle_hierarchy_and_reflection() {
        let parent = Transform::from_xyz(10.0, 5.0, 2.0)
            .with_rotation(Quat::from_rotation_z(FRAC_PI_2));
        let child = Transform::from_xyz(3.0, 0.0, 0.0);
        let gt = GlobalTransform::from_mat4(parent.to_mat4() * child.to_mat4());

        let p2 = global_transform_to_pose_2d(&gt);
        assert!((p2.translation - Vec2::new(10.0, 8.0)).length() < 1e-4);
        assert!((p2.rotation - FRAC_PI_2).abs() < 1e-4);

        let p3 = global_transform_to_pose_3d(&gt);
        assert!((p3.translation - Vec3::new(10.0, 8.0, 2.0)).length() < 1e-4);
        assert!(p3.rotation.angle_between(Quat::from_rotation_z(FRAC_PI_2)) < 1e-4);

        // Mirrored X scale should not flip 2D/3D rotation by PI.
        let mirrored = GlobalTransform::from_transform(
            &Transform::from_xyz(4.0, -2.0, 0.0).with_scale(Vec3::new(-1.0, 1.0, 1.0)),
        );
        let pm2 = global_transform_to_pose_2d(&mirrored);
        assert!((pm2.translation - Vec2::new(4.0, -2.0)).length() < 1e-4);
        assert!(pm2.rotation.abs() < 1e-4);

        let pm3 = global_transform_to_pose_3d(&mirrored);
        assert!((pm3.translation - Vec3::new(4.0, -2.0, 0.0)).length() < 1e-4);
        assert!(pm3.rotation.angle_between(Quat::IDENTITY) < 1e-4);

        // Degenerate zero scale falls back safely to identity rotation without NaN.
        let zero = GlobalTransform::from_transform(
            &Transform::from_xyz(1.0, 2.0, 3.0).with_scale(Vec3::ZERO),
        );
        let pz2 = global_transform_to_pose_2d(&zero);
        assert_eq!(pz2.translation, Vec2::new(1.0, 2.0));
        assert_eq!(pz2.rotation, 0.0);
        let pz3 = global_transform_to_pose_3d(&zero);
        assert_eq!(pz3.translation, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(pz3.rotation, Quat::IDENTITY);
    }
}
