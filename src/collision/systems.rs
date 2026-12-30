//! Strict `FixedUpdate` synchronization and deterministic sensor event dispatch systems.

use std::collections::HashSet;

use cerberus::ecs::{Entity, QueryView};
use cerberus::events::EventWriter;
use cerberus::scheduler::{Res, ResMut};
use glam::Vec2;
use replicant_assets::AssetServer;
use replicant_collision::{
    ColliderDesc2d, ColliderDesc3d, ColliderHandle, ColliderRole, QueryFilter, RawSensorEvent,
    TriggerExitReason,
};

use crate::collision::bridge::{
    CollisionBridge2d, CollisionBridge3d, entity_owner_id, global_transform_scale_2d,
    global_transform_to_pose_2d, global_transform_to_pose_3d, isolation_from_layer,
    transform_to_pose_2d, transform_to_pose_3d,
};
use crate::collision::components::{
    Collider2d, Collider3d, CollisionEvent2d, CollisionEvent3d, PreviousTransform,
};
use crate::scene::{
    GlobalTransform, IsolationLayer, Parent, SceneMember, Sprite, SvgSocketAttachment, Transform,
    entity_is_simulating,
};

/// Snapshots `Transform` into `PreviousTransform` at the start of each `FixedUpdate` tick.
pub fn snapshot_previous_transforms_system(
    mut query: QueryView<(&Transform, &mut PreviousTransform)>,
) {
    query.for_each_slices(|_, (transforms, prevs)| {
        for i in 0..transforms.len() {
            prevs[i].0 = transforms[i];
        }
    });
}

/// Synchronizes ECS `Collider2d` components into `CollisionBridge2d::world` (`FixedUpdateSet::PrePhysics`).
pub fn sync_colliders_2d_system(
    query: QueryView<(
        &Transform,
        Option<&GlobalTransform>,
        &Collider2d,
        Option<&Sprite>,
        Option<&SceneMember>,
    )>,
    socket_parents: QueryView<(&Parent, &SvgSocketAttachment)>,
    mut bridge: ResMut<CollisionBridge2d>,
) {
    sync_colliders_2d_impl(query, socket_parents, &mut bridge, None);
}

/// Asset-aware variant of [`sync_colliders_2d_system`] that resolves SVG sprite bounds and
/// convex hulls via [`AssetServer`] when [`Collider2d::match_sprite`] is enabled.
pub fn sync_colliders_2d_with_assets_system(
    query: QueryView<(
        &Transform,
        Option<&GlobalTransform>,
        &Collider2d,
        Option<&Sprite>,
        Option<&SceneMember>,
    )>,
    socket_parents: QueryView<(&Parent, &SvgSocketAttachment)>,
    mut bridge: ResMut<CollisionBridge2d>,
    assets: Res<AssetServer>,
) {
    sync_colliders_2d_impl(query, socket_parents, &mut bridge, Some(&assets));
}

fn sync_colliders_2d_impl(
    mut query: QueryView<(
        &Transform,
        Option<&GlobalTransform>,
        &Collider2d,
        Option<&Sprite>,
        Option<&SceneMember>,
    )>,
    mut socket_parents: QueryView<(&Parent, &SvgSocketAttachment)>,
    bridge: &mut CollisionBridge2d,
    assets: Option<&AssetServer>,
) {
    let mut seen: HashSet<Entity> = HashSet::new();

    query.for_each_slices(|entities, (transforms, globals, colliders, sprites, members)| {
        for i in 0..entities.len() {
            let member = members.and_then(|ms| ms.get(i));
            if !entity_is_simulating(member) {
                continue;
            }
            let entity = entities[i];
            seen.insert(entity);

            let tf = &transforms[i];
            let col = &colliders[i];
            let sprite = sprites.and_then(|ss| ss.get(i));
            let layer = member.map_or(IsolationLayer::DEFAULT, |m| m.layer);
            let isolation = isolation_from_layer(layer);
            let gt = globals.and_then(|gts| gts.get(i));
            let world_pose =
                gt.map_or_else(|| transform_to_pose_2d(tf), global_transform_to_pose_2d);
            let world_scale = gt.map_or_else(
                || Vec2::new(tf.scale.x.abs(), tf.scale.y.abs()),
                global_transform_scale_2d,
            );
            let (shape, local_pose) =
                col.resolve_shape_and_pose_with_assets(sprite, assets, world_scale);

            // Socket-attached child colliders inherit their parent entity's `owner_id` so
            // sibling socket colliders and the parent rig entity automatically exclude each
            // other from self-collisions while still colliding with other characters.
            let owner_entity = socket_parents
                .get(entity)
                .map_or(entity, |(parent, _)| parent.entity());
            let owner_id = entity_owner_id(owner_entity);

            if let Some(handle) = bridge.primary_handle(entity) {
                bridge.world.set_pose(handle, world_pose);
                bridge.world.set_local_pose(handle, local_pose);
                bridge.world.set_shape(handle, shape);
                bridge.world.set_enabled(handle, col.enabled);
                bridge.world.set_filter(handle, col.filter);
                bridge.world.set_isolation(handle, isolation);
                bridge.world.set_one_way(handle, col.one_way);
                bridge.world.set_owner_id(handle, owner_id);
            } else {
                let desc = ColliderDesc2d {
                    shape,
                    local_pose,
                    world_pose,
                    mobility: col.mobility,
                    role: col.role,
                    filter: col.filter,
                    isolation,
                    one_way: col.one_way,
                    surface_tag: col.surface_tag,
                    owner_id,
                    enabled: col.enabled,
                };
                let handle = bridge.world.insert_collider(desc);
                bridge.register_handle(entity, handle);
            }
        }
    });

    // Unregister despawned entities or entities whose Collider2d component was removed.
    let tracked = bridge.tracked_entities();
    for entity in tracked {
        if !seen.contains(&entity) {
            bridge.unregister_entity(entity);
        }
    }

    bridge.world.flush_static_bvh();
}

/// Synchronizes ECS `Collider3d` components into `CollisionBridge3d::world` (`FixedUpdateSet::PrePhysics`).
pub fn sync_colliders_3d_system(
    mut query: QueryView<(
        &Transform,
        Option<&GlobalTransform>,
        &Collider3d,
        Option<&SceneMember>,
    )>,
    mut bridge: ResMut<CollisionBridge3d>,
) {
    let mut seen: HashSet<Entity> = HashSet::new();

    query.for_each_slices(|entities, (transforms, globals, colliders, members)| {
        for i in 0..entities.len() {
            let member = members.and_then(|ms| ms.get(i));
            if !entity_is_simulating(member) {
                continue;
            }
            let entity = entities[i];
            seen.insert(entity);

            let tf = &transforms[i];
            let col = &colliders[i];
            let layer = member.map_or(IsolationLayer::DEFAULT, |m| m.layer);
            let isolation = isolation_from_layer(layer);
            let world_pose = globals
                .and_then(|gts| gts.get(i))
                .map_or_else(|| transform_to_pose_3d(tf), global_transform_to_pose_3d);

            if let Some(handle) = bridge.primary_handle(entity) {
                bridge.world.set_pose(handle, world_pose);
                bridge.world.set_local_pose(handle, col.local_pose);
                bridge.world.set_shape(handle, col.shape.clone());
                bridge.world.set_enabled(handle, col.enabled);
                bridge.world.set_filter(handle, col.filter);
                bridge.world.set_isolation(handle, isolation);
                bridge.world.set_one_way(handle, col.one_way);
            } else {
                let desc = ColliderDesc3d {
                    shape: col.shape.clone(),
                    local_pose: col.local_pose,
                    world_pose,
                    mobility: col.mobility,
                    role: col.role,
                    filter: col.filter,
                    isolation,
                    one_way: col.one_way,
                    surface_tag: col.surface_tag,
                    owner_id: entity_owner_id(entity),
                    enabled: col.enabled,
                };
                let handle = bridge.world.insert_collider(desc);
                bridge.register_handle(entity, handle);
            }
        }
    });

    let tracked = bridge.tracked_entities();
    for entity in tracked {
        if !seen.contains(&entity) {
            bridge.unregister_entity(entity);
        }
    }

    bridge.world.flush_static_bvh();
}

/// Finalizes 2D collider sync after `Simulation`, updates sensor overlaps, and publishes
/// deterministically sorted `CollisionEvent2d` transitions (`FixedUpdateSet::PostSimulation`).
pub fn finalize_sync_and_sensors_2d_system(
    query: QueryView<(
        &Transform,
        Option<&GlobalTransform>,
        &Collider2d,
        Option<&Sprite>,
        Option<&SceneMember>,
    )>,
    mut bridge: ResMut<CollisionBridge2d>,
    mut events: EventWriter<CollisionEvent2d>,
) {
    finalize_sync_and_sensors_2d_impl(query, &mut bridge, &mut events, None);
}

/// Asset-aware variant of [`finalize_sync_and_sensors_2d_system`] that resolves SVG sprite
/// bounds and convex hulls via [`AssetServer`].
pub fn finalize_sync_and_sensors_2d_with_assets_system(
    query: QueryView<(
        &Transform,
        Option<&GlobalTransform>,
        &Collider2d,
        Option<&Sprite>,
        Option<&SceneMember>,
    )>,
    mut bridge: ResMut<CollisionBridge2d>,
    mut events: EventWriter<CollisionEvent2d>,
    assets: Res<AssetServer>,
) {
    finalize_sync_and_sensors_2d_impl(query, &mut bridge, &mut events, Some(&assets));
}

fn finalize_sync_and_sensors_2d_impl(
    mut query: QueryView<(
        &Transform,
        Option<&GlobalTransform>,
        &Collider2d,
        Option<&Sprite>,
        Option<&SceneMember>,
    )>,
    bridge: &mut CollisionBridge2d,
    events: &mut EventWriter<CollisionEvent2d>,
    assets: Option<&AssetServer>,
) {
    // Re-sync any transforms modified during Simulation.
    let mut seen: HashSet<Entity> = HashSet::new();
    query.for_each_slices(|entities, (transforms, globals, colliders, sprites, members)| {
        for i in 0..entities.len() {
            let member = members.and_then(|ms| ms.get(i));
            if !entity_is_simulating(member) {
                continue;
            }
            let entity = entities[i];
            seen.insert(entity);
            if let Some(handle) = bridge.primary_handle(entity) {
                let layer = member.map_or(IsolationLayer::DEFAULT, |m| m.layer);
                let gt = globals.and_then(|gts| gts.get(i));
                let world_pose = gt.map_or_else(
                    || transform_to_pose_2d(&transforms[i]),
                    global_transform_to_pose_2d,
                );
                let world_scale = gt.map_or_else(
                    || Vec2::new(transforms[i].scale.x.abs(), transforms[i].scale.y.abs()),
                    global_transform_scale_2d,
                );
                let sprite = sprites.and_then(|ss| ss.get(i));
                let (shape, local_pose) =
                    colliders[i].resolve_shape_and_pose_with_assets(sprite, assets, world_scale);
                bridge.world.set_pose(handle, world_pose);
                bridge.world.set_local_pose(handle, local_pose);
                bridge.world.set_shape(handle, shape);
                bridge.world.set_enabled(handle, colliders[i].enabled);
                bridge.world.set_filter(handle, colliders[i].filter);
                bridge
                    .world
                    .set_isolation(handle, isolation_from_layer(layer));
                bridge.world.set_one_way(handle, colliders[i].one_way);
            }
        }
    });
    let tracked = bridge.tracked_entities();
    for entity in tracked {
        if !seen.contains(&entity) {
            bridge.unregister_entity(entity);
        }
    }
    bridge.world.flush_static_bvh();

    // Collect enabled sensors and evaluate overlaps.
    let sensors: Vec<(ColliderHandle, replicant_collision::ShapeId, replicant_collision::Pose2d, replicant_collision::CollisionFilter, replicant_collision::IsolationId, u64)> = bridge
        .world
        .iter_colliders()
        .filter(|(_, rec)| rec.enabled && rec.role == ColliderRole::Sensor)
        .map(|(h, rec)| {
            (
                h,
                rec.shape_id,
                rec.effective_pose(),
                rec.filter,
                rec.isolation,
                rec.owner_id,
            )
        })
        .collect();

    let mut overlap_buf: Vec<ColliderHandle> = Vec::new();
    bridge.sensor_state.begin_tick();

    for (sensor_h, shape_id, eff_pose, s_filter, s_iso, s_owner) in sensors {
        let Some(shape) = bridge.world.shapes().get(shape_id).cloned() else {
            continue;
        };
        let q_filter = QueryFilter::ALL
            .with_layer_mask(s_filter.mask)
            .with_group(s_filter.group)
            .with_isolation(s_iso)
            .excluding_collider(sensor_h)
            .excluding_owner(s_owner);

        overlap_buf.clear();
        bridge
            .world
            .overlap_shape(&shape, eff_pose, q_filter, &mut overlap_buf);

        for &other_h in &overlap_buf {
            if let Some(other_rec) = bridge.world.get(other_h) {
                if s_filter.interacts_with(other_rec.filter) {
                    bridge.sensor_state.record_overlap(sensor_h, other_h);
                }
            }
        }
    }

    let mut raw_events = Vec::new();
    let bridge_ref = &mut *bridge;
    let world_ref = &bridge_ref.world;
    let destroyed_ref = &bridge_ref.destroyed_this_tick;

    bridge_ref.sensor_state.finish_tick_into(
        |pair| classify_exit_reason_2d(world_ref, destroyed_ref, pair.sensor, pair.other),
        &mut raw_events,
    );

    for ev in raw_events {
        match ev {
            RawSensorEvent::Enter(pair) => {
                if let (Some(sensor), Some(other)) = (
                    bridge_ref.entity_for_handle(pair.sensor),
                    bridge_ref.entity_for_handle(pair.other),
                ) {
                    events.send(CollisionEvent2d::TriggerEnter {
                        sensor,
                        sensor_collider: pair.sensor,
                        other,
                        other_collider: pair.other,
                    });
                }
            }
            RawSensorEvent::Stay(pair) => {
                if let (Some(sensor), Some(other)) = (
                    bridge_ref.entity_for_handle(pair.sensor),
                    bridge_ref.entity_for_handle(pair.other),
                ) {
                    events.send(CollisionEvent2d::TriggerStay {
                        sensor,
                        sensor_collider: pair.sensor,
                        other,
                        other_collider: pair.other,
                    });
                }
            }
            RawSensorEvent::Exit { pair, reason } => {
                if let (Some(sensor), Some(other)) = (
                    bridge_ref.entity_for_handle(pair.sensor),
                    bridge_ref.entity_for_handle(pair.other),
                ) {
                    events.send(CollisionEvent2d::TriggerExit {
                        sensor,
                        sensor_collider: pair.sensor,
                        other,
                        other_collider: pair.other,
                        reason,
                    });
                }
            }
        }
    }

    bridge_ref.clear_destroyed_this_tick();
}

/// Finalizes 3D collider sync after `Simulation`, updates sensor overlaps, and publishes
/// deterministically sorted `CollisionEvent3d` transitions (`FixedUpdateSet::PostSimulation`).
pub fn finalize_sync_and_sensors_3d_system(
    mut query: QueryView<(
        &Transform,
        Option<&GlobalTransform>,
        &Collider3d,
        Option<&SceneMember>,
    )>,
    mut bridge: ResMut<CollisionBridge3d>,
    mut events: EventWriter<CollisionEvent3d>,
) {
    let mut seen: HashSet<Entity> = HashSet::new();
    query.for_each_slices(|entities, (transforms, globals, colliders, members)| {
        for i in 0..entities.len() {
            let member = members.and_then(|ms| ms.get(i));
            if !entity_is_simulating(member) {
                continue;
            }
            let entity = entities[i];
            seen.insert(entity);
            if let Some(handle) = bridge.primary_handle(entity) {
                let layer = member.map_or(IsolationLayer::DEFAULT, |m| m.layer);
                let world_pose = globals.and_then(|gts| gts.get(i)).map_or_else(
                    || transform_to_pose_3d(&transforms[i]),
                    global_transform_to_pose_3d,
                );
                bridge.world.set_pose(handle, world_pose);
                bridge.world.set_local_pose(handle, colliders[i].local_pose);
                bridge.world.set_shape(handle, colliders[i].shape.clone());
                bridge.world.set_enabled(handle, colliders[i].enabled);
                bridge.world.set_filter(handle, colliders[i].filter);
                bridge
                    .world
                    .set_isolation(handle, isolation_from_layer(layer));
                bridge.world.set_one_way(handle, colliders[i].one_way);
            }
        }
    });
    let tracked = bridge.tracked_entities();
    for entity in tracked {
        if !seen.contains(&entity) {
            bridge.unregister_entity(entity);
        }
    }
    bridge.world.flush_static_bvh();

    let sensors: Vec<(ColliderHandle, replicant_collision::ShapeId, replicant_collision::Pose3d, replicant_collision::CollisionFilter, replicant_collision::IsolationId, u64)> = bridge
        .world
        .iter_colliders()
        .filter(|(_, rec)| rec.enabled && rec.role == ColliderRole::Sensor)
        .map(|(h, rec)| {
            (
                h,
                rec.shape_id,
                rec.effective_pose(),
                rec.filter,
                rec.isolation,
                rec.owner_id,
            )
        })
        .collect();

    let mut overlap_buf: Vec<ColliderHandle> = Vec::new();
    bridge.sensor_state.begin_tick();

    for (sensor_h, shape_id, eff_pose, s_filter, s_iso, s_owner) in sensors {
        let Some(shape) = bridge.world.shapes().get(shape_id).cloned() else {
            continue;
        };
        let q_filter = QueryFilter::ALL
            .with_layer_mask(s_filter.mask)
            .with_group(s_filter.group)
            .with_isolation(s_iso)
            .excluding_collider(sensor_h)
            .excluding_owner(s_owner);

        overlap_buf.clear();
        bridge
            .world
            .overlap_shape(&shape, eff_pose, q_filter, &mut overlap_buf);

        for &other_h in &overlap_buf {
            if let Some(other_rec) = bridge.world.get(other_h) {
                if s_filter.interacts_with(other_rec.filter) {
                    bridge.sensor_state.record_overlap(sensor_h, other_h);
                }
            }
        }
    }

    let mut raw_events = Vec::new();
    let bridge_ref = &mut *bridge;
    let world_ref = &bridge_ref.world;
    let destroyed_ref = &bridge_ref.destroyed_this_tick;

    bridge_ref.sensor_state.finish_tick_into(
        |pair| classify_exit_reason_3d(world_ref, destroyed_ref, pair.sensor, pair.other),
        &mut raw_events,
    );

    for ev in raw_events {
        match ev {
            RawSensorEvent::Enter(pair) => {
                if let (Some(sensor), Some(other)) = (
                    bridge_ref.entity_for_handle(pair.sensor),
                    bridge_ref.entity_for_handle(pair.other),
                ) {
                    events.send(CollisionEvent3d::TriggerEnter {
                        sensor,
                        sensor_collider: pair.sensor,
                        other,
                        other_collider: pair.other,
                    });
                }
            }
            RawSensorEvent::Stay(pair) => {
                if let (Some(sensor), Some(other)) = (
                    bridge_ref.entity_for_handle(pair.sensor),
                    bridge_ref.entity_for_handle(pair.other),
                ) {
                    events.send(CollisionEvent3d::TriggerStay {
                        sensor,
                        sensor_collider: pair.sensor,
                        other,
                        other_collider: pair.other,
                    });
                }
            }
            RawSensorEvent::Exit { pair, reason } => {
                if let (Some(sensor), Some(other)) = (
                    bridge_ref.entity_for_handle(pair.sensor),
                    bridge_ref.entity_for_handle(pair.other),
                ) {
                    events.send(CollisionEvent3d::TriggerExit {
                        sensor,
                        sensor_collider: pair.sensor,
                        other,
                        other_collider: pair.other,
                        reason,
                    });
                }
            }
        }
    }

    bridge_ref.clear_destroyed_this_tick();
}

fn classify_exit_reason_2d(
    world: &replicant_collision::CollisionWorld2d,
    destroyed: &std::collections::HashMap<ColliderHandle, Entity>,
    sensor: ColliderHandle,
    other: ColliderHandle,
) -> TriggerExitReason {
    if destroyed.contains_key(&sensor) || destroyed.contains_key(&other) {
        return TriggerExitReason::Destroyed;
    }
    let (Some(s_rec), Some(o_rec)) = (world.get(sensor), world.get(other)) else {
        return TriggerExitReason::Destroyed;
    };
    if !s_rec.enabled
        || !o_rec.enabled
        || world.validate_collider(sensor).is_err()
        || world.validate_collider(other).is_err()
    {
        return TriggerExitReason::Disabled;
    }
    if s_rec.isolation != o_rec.isolation {
        return TriggerExitReason::IsolationChanged;
    }
    if !s_rec.filter.interacts_with(o_rec.filter) {
        return TriggerExitReason::FilterChanged;
    }
    TriggerExitReason::Separated
}

fn classify_exit_reason_3d(
    world: &replicant_collision::CollisionWorld3d,
    destroyed: &std::collections::HashMap<ColliderHandle, Entity>,
    sensor: ColliderHandle,
    other: ColliderHandle,
) -> TriggerExitReason {
    if destroyed.contains_key(&sensor) || destroyed.contains_key(&other) {
        return TriggerExitReason::Destroyed;
    }
    let (Some(s_rec), Some(o_rec)) = (world.get(sensor), world.get(other)) else {
        return TriggerExitReason::Destroyed;
    };
    if !s_rec.enabled
        || !o_rec.enabled
        || world.validate_collider(sensor).is_err()
        || world.validate_collider(other).is_err()
    {
        return TriggerExitReason::Disabled;
    }
    if s_rec.isolation != o_rec.isolation {
        return TriggerExitReason::IsolationChanged;
    }
    if !s_rec.filter.interacts_with(o_rec.filter) {
        return TriggerExitReason::FilterChanged;
    }
    TriggerExitReason::Separated
}
