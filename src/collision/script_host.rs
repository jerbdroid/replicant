//! Host-side [`ScriptCollisionHost`] implementation bridging `replicant_script_sdk`
//! requests (both Static Native AOT and WASM) directly to [`CollisionBridge2d`],
//! [`CollisionBridge3d`], and `replicant_kinematic`, plus sensor event forwarding.

use std::collections::HashMap;

use cerberus::ecs::{Entity, World};
use cerberus::events::{EventCursor, Events};
use replicant_collision::{
    Aabb2d, Aabb3d, ColliderHandle, ColliderMobility, ColliderRole, CollisionFilter, IsolationId,
    Pose2d, Pose3d, QueryFilter, Ray2d, Ray3d, Shape2d, Shape3d, SweepStatus, TriggerExitReason,
};
use replicant_kinematic::{
    GroundState2d, GroundState3d, KinematicConfig2d, KinematicConfig3d, move_and_slide_2d,
    move_and_slide_3d,
};
use replicant_script_sdk::{
    COLLISION_EVENT_2D_ENTER, COLLISION_EVENT_2D_EXIT, COLLISION_EVENT_2D_STAY,
    COLLISION_EVENT_3D_ENTER, COLLISION_EVENT_3D_EXIT, COLLISION_EVENT_3D_STAY, ScriptCollider2d,
    ScriptCollider3d, ScriptCollisionError, ScriptCollisionHost, ScriptCollisionRequest,
    ScriptCollisionResponse, ScriptEntity, ScriptGroundState2d, ScriptGroundState3d,
    ScriptQueryFilter, ScriptRayHit2d, ScriptRayHit3d, ScriptShape2d, ScriptShape3d,
    ScriptSlideResult2d, ScriptSlideResult3d, ScriptSweepHit2d, ScriptSweepHit3d,
    ScriptSweepStatus, ScriptTriggerEvent, ScriptTriggerExitReason, to_script_value,
};
use replicant_scripting::ScriptHost;

use crate::collision::bridge::{CollisionBridge2d, CollisionBridge3d, entity_owner_id};
use crate::collision::components::{CollisionEvent2d, CollisionEvent3d};

/// Zero-clone host collision backend temporarily borrowing `CollisionBridge2d` and
/// `CollisionBridge3d` while stepping script runtimes.
pub struct EngineCollisionScriptHost {
    bridge_2d: Option<CollisionBridge2d>,
    bridge_3d: Option<CollisionBridge3d>,
    entity_to_script: HashMap<Entity, ScriptEntity>,
    script_to_entity: HashMap<ScriptEntity, Entity>,
    script_to_owner: HashMap<ScriptEntity, u64>,
    script_to_isolation: HashMap<ScriptEntity, IsolationId>,
    default_isolation: IsolationId,
}

impl EngineCollisionScriptHost {
    #[must_use]
    pub fn new(
        bridge_2d: Option<CollisionBridge2d>,
        bridge_3d: Option<CollisionBridge3d>,
        host: &mut ScriptHost,
        default_isolation: IsolationId,
    ) -> Self {
        let mut entity_to_script = HashMap::new();
        let mut script_to_entity = HashMap::new();
        let mut script_to_owner = HashMap::new();
        let mut script_to_isolation = HashMap::new();

        if let Some(b2) = &bridge_2d {
            for (h, rec) in b2.world.iter_colliders() {
                if let Some(e) = b2.entity_for_handle(h) {
                    let se = host.get_or_assign_entity(e);
                    entity_to_script.insert(e, se);
                    script_to_entity.insert(se, e);
                    script_to_owner.insert(se, entity_owner_id(e));
                    script_to_isolation.insert(se, rec.isolation);
                }
            }
        }
        if let Some(b3) = &bridge_3d {
            for (h, rec) in b3.world.iter_colliders() {
                if let Some(e) = b3.entity_for_handle(h) {
                    let se = host.get_or_assign_entity(e);
                    entity_to_script.insert(e, se);
                    script_to_entity.insert(se, e);
                    script_to_owner.insert(se, entity_owner_id(e));
                    script_to_isolation.insert(se, rec.isolation);
                }
            }
        }

        Self {
            bridge_2d,
            bridge_3d,
            entity_to_script,
            script_to_entity,
            script_to_owner,
            script_to_isolation,
            default_isolation,
        }
    }

    #[must_use]
    pub fn into_bridges(self) -> (Option<CollisionBridge2d>, Option<CollisionBridge3d>) {
        (self.bridge_2d, self.bridge_3d)
    }

    fn map_filter(&self, f: ScriptQueryFilter) -> QueryFilter {
        let isolation = if f.isolation != 0 {
            IsolationId::new(f.isolation)
        } else if let Some(se) = f.exclude_entity
            && let Some(&iso) = self.script_to_isolation.get(&se)
        {
            iso
        } else {
            self.default_isolation
        };

        let mut q = QueryFilter {
            layer_mask: f.layer_mask,
            group: f.group,
            isolation,
            include_static: f.include_static,
            include_kinematic: f.include_kinematic,
            include_sensors: f.include_sensors,
            include_solids: f.include_solids,
            exclude_collider: None,
            exclude_owner: None,
        };
        if let Some(se) = f.exclude_entity {
            if let Some(&owner) = self.script_to_owner.get(&se) {
                q.exclude_owner = Some(owner);
            }
        }
        q
    }

    fn map_entity_filter(
        &self,
        entity: ScriptEntity,
        handle: ColliderHandle,
        col_filter: CollisionFilter,
        col_isolation: IsolationId,
        col_owner: u64,
        override_filter: Option<ScriptQueryFilter>,
    ) -> QueryFilter {
        match override_filter {
            Some(mut f) => {
                if f.exclude_entity.is_none() {
                    f.exclude_entity = Some(entity);
                }
                let mut q = self.map_filter(f);
                if f.exclude_entity == Some(entity) {
                    q.exclude_collider = Some(handle);
                    if q.exclude_owner.is_none() {
                        q.exclude_owner = Some(col_owner);
                    }
                }
                q
            }
            None => QueryFilter {
                layer_mask: col_filter.mask,
                group: col_filter.group,
                isolation: col_isolation,
                include_static: true,
                include_kinematic: true,
                include_sensors: false,
                include_solids: true,
                exclude_collider: Some(handle),
                exclude_owner: Some(col_owner),
            },
        }
    }

    fn resolve_2d_entity(&self, h: ColliderHandle) -> ScriptEntity {
        self.bridge_2d
            .as_ref()
            .and_then(|b| b.entity_for_handle(h))
            .and_then(|e| self.entity_to_script.get(&e).copied())
            .unwrap_or(ScriptEntity::INVALID)
    }

    fn resolve_3d_entity(&self, h: ColliderHandle) -> ScriptEntity {
        self.bridge_3d
            .as_ref()
            .and_then(|b| b.entity_for_handle(h))
            .and_then(|e| self.entity_to_script.get(&e).copied())
            .unwrap_or(ScriptEntity::INVALID)
    }
}

fn to_shape_2d(s: ScriptShape2d) -> Result<Shape2d, ScriptCollisionError> {
    match s {
        ScriptShape2d::Circle { radius } => Ok(Shape2d::circle(radius)),
        ScriptShape2d::Box { half_extents } => Ok(Shape2d::box_half_extents(half_extents)),
        ScriptShape2d::Capsule {
            half_height,
            radius,
        } => Ok(Shape2d::capsule(half_height, radius)),
        ScriptShape2d::HalfSpace { normal } => {
            Shape2d::half_space(normal).ok_or(ScriptCollisionError::InvalidHalfSpaceNormal)
        }
    }
}

fn to_shape_3d(s: ScriptShape3d) -> Result<Shape3d, ScriptCollisionError> {
    match s {
        ScriptShape3d::Sphere { radius } => Ok(Shape3d::sphere(radius)),
        ScriptShape3d::Box { half_extents } => Ok(Shape3d::box_half_extents(half_extents)),
        ScriptShape3d::Capsule {
            half_height,
            radius,
        } => Ok(Shape3d::capsule(half_height, radius)),
        ScriptShape3d::HalfSpace { normal } => {
            Shape3d::half_space(normal).ok_or(ScriptCollisionError::InvalidHalfSpaceNormal)
        }
    }
}

fn from_shape_2d(s: &Shape2d) -> Option<ScriptShape2d> {
    match *s {
        Shape2d::Circle(c) => Some(ScriptShape2d::Circle { radius: c.radius }),
        Shape2d::Box { half_extents } => Some(ScriptShape2d::Box { half_extents }),
        Shape2d::Capsule(c) => Some(ScriptShape2d::Capsule {
            half_height: c.half_height,
            radius: c.radius,
        }),
        Shape2d::HalfSpace(hs) => Some(ScriptShape2d::HalfSpace { normal: hs.normal }),
        _ => None,
    }
}

fn from_shape_3d(s: &Shape3d) -> Option<ScriptShape3d> {
    match *s {
        Shape3d::Sphere(sp) => Some(ScriptShape3d::Sphere { radius: sp.radius }),
        Shape3d::Box { half_extents } => Some(ScriptShape3d::Box { half_extents }),
        Shape3d::Capsule(c) => Some(ScriptShape3d::Capsule {
            half_height: c.half_height,
            radius: c.radius,
        }),
        Shape3d::HalfSpace(hs) => Some(ScriptShape3d::HalfSpace { normal: hs.normal }),
        _ => None,
    }
}

fn map_sweep_status(s: SweepStatus) -> ScriptSweepStatus {
    match s {
        SweepStatus::Hit => ScriptSweepStatus::Hit,
        SweepStatus::InitialOverlap => ScriptSweepStatus::InitialOverlap,
        SweepStatus::Miss => ScriptSweepStatus::Miss,
        SweepStatus::IterationLimitReached => ScriptSweepStatus::IterationLimitReached,
        SweepStatus::Failed => ScriptSweepStatus::Failed,
    }
}

impl ScriptCollisionHost for EngineCollisionScriptHost {
    fn handle_request(&self, request: ScriptCollisionRequest) -> ScriptCollisionResponse {
        match request {
            ScriptCollisionRequest::Raycast2d {
                origin,
                dir,
                max_dist,
                filter,
            } => {
                let Some(b2) = &self.bridge_2d else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let Some(ray) = Ray2d::new(origin, dir) else {
                    return ScriptCollisionResponse::Raycast2d(None);
                };
                let hit = b2
                    .world
                    .raycast(ray, max_dist, self.map_filter(filter))
                    .map(|h| ScriptRayHit2d {
                        entity: self.resolve_2d_entity(h.collider),
                        distance: h.distance,
                        point: h.point,
                        normal: h.normal,
                        surface_tag: h.surface_tag,
                    });
                ScriptCollisionResponse::Raycast2d(hit)
            }
            ScriptCollisionRequest::Raycast3d {
                origin,
                dir,
                max_dist,
                filter,
            } => {
                let Some(b3) = &self.bridge_3d else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let Some(ray) = Ray3d::new(origin, dir) else {
                    return ScriptCollisionResponse::Raycast3d(None);
                };
                let hit = b3
                    .world
                    .raycast(ray, max_dist, self.map_filter(filter))
                    .map(|h| ScriptRayHit3d {
                        entity: self.resolve_3d_entity(h.collider),
                        distance: h.distance,
                        point: h.point,
                        normal: h.normal,
                        surface_tag: h.surface_tag,
                    });
                ScriptCollisionResponse::Raycast3d(hit)
            }
            ScriptCollisionRequest::ShapeCast2d {
                shape,
                position,
                rotation,
                delta,
                filter,
            } => {
                let Some(b2) = &self.bridge_2d else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let shape = match to_shape_2d(shape) {
                    Ok(s) => s,
                    Err(e) => return ScriptCollisionResponse::Error(e),
                };
                let hit = b2
                    .world
                    .shape_cast(
                        &shape,
                        Pose2d::new(position, rotation),
                        delta,
                        self.map_filter(filter),
                        None,
                    )
                    .map(|h| ScriptSweepHit2d {
                        status: map_sweep_status(h.status),
                        entity: self.resolve_2d_entity(h.collider),
                        toi: h.toi,
                        point: h.point,
                        normal: h.normal,
                        surface_tag: h.surface_tag,
                    });
                ScriptCollisionResponse::ShapeCast2d(hit)
            }
            ScriptCollisionRequest::ShapeCast3d {
                shape,
                position,
                rotation,
                delta,
                filter,
            } => {
                let Some(b3) = &self.bridge_3d else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let shape = match to_shape_3d(shape) {
                    Ok(s) => s,
                    Err(e) => return ScriptCollisionResponse::Error(e),
                };
                let hit = b3
                    .world
                    .shape_cast(
                        &shape,
                        Pose3d::new(position, rotation),
                        delta,
                        self.map_filter(filter),
                        None,
                    )
                    .map(|h| ScriptSweepHit3d {
                        status: map_sweep_status(h.status),
                        entity: self.resolve_3d_entity(h.collider),
                        toi: h.toi,
                        point: h.point,
                        normal: h.normal,
                        surface_tag: h.surface_tag,
                    });
                ScriptCollisionResponse::ShapeCast3d(hit)
            }
            ScriptCollisionRequest::OverlapAabb2d { min, max, filter } => {
                let Some(b2) = &self.bridge_2d else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let mut handles = Vec::new();
                b2.world
                    .overlap_aabb(Aabb2d::new(min, max), self.map_filter(filter), &mut handles);
                let mut entities: Vec<ScriptEntity> = handles
                    .into_iter()
                    .map(|h| self.resolve_2d_entity(h))
                    .filter(|e| e.is_valid())
                    .collect();
                entities.sort();
                entities.dedup();
                ScriptCollisionResponse::OverlapEntities(entities)
            }
            ScriptCollisionRequest::OverlapAabb3d { min, max, filter } => {
                let Some(b3) = &self.bridge_3d else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let mut handles = Vec::new();
                b3.world
                    .overlap_aabb(Aabb3d::new(min, max), self.map_filter(filter), &mut handles);
                let mut entities: Vec<ScriptEntity> = handles
                    .into_iter()
                    .map(|h| self.resolve_3d_entity(h))
                    .filter(|e| e.is_valid())
                    .collect();
                entities.sort();
                entities.dedup();
                ScriptCollisionResponse::OverlapEntities(entities)
            }
            ScriptCollisionRequest::MoveAndSlide2d(req) => {
                let Some(b2) = &self.bridge_2d else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let shape = match to_shape_2d(req.shape) {
                    Ok(s) => s,
                    Err(e) => return ScriptCollisionResponse::Error(e),
                };
                if shape.is_unbounded() {
                    return ScriptCollisionResponse::Error(
                        ScriptCollisionError::UnsupportedUnboundedShape,
                    );
                }
                let cfg = KinematicConfig2d {
                    step_height: req.step_height,
                    floor_snap_distance: req.floor_snap_distance,
                    max_slope_angle_rad: req.max_slope_angle_rad,
                    ..Default::default()
                };
                let res = move_and_slide_2d(
                    &b2.world,
                    &shape,
                    Pose2d::new(req.position, req.rotation),
                    req.velocity,
                    req.dt,
                    self.map_filter(req.filter),
                    &cfg,
                    req.was_grounded,
                    None,
                    None,
                );
                let ground_state = match res.ground_state {
                    GroundState2d::Airborne => ScriptGroundState2d::Airborne,
                    GroundState2d::Grounded {
                        collider,
                        normal,
                        surface_tag,
                    } => ScriptGroundState2d::Grounded {
                        entity: self.resolve_2d_entity(collider),
                        normal,
                        surface_tag,
                    },
                    GroundState2d::Sliding {
                        collider,
                        normal,
                        surface_tag,
                    } => ScriptGroundState2d::Sliding {
                        entity: self.resolve_2d_entity(collider),
                        normal,
                        surface_tag,
                    },
                };
                ScriptCollisionResponse::MoveAndSlide2d(ScriptSlideResult2d {
                    position: res.position,
                    velocity: res.velocity,
                    ground_state,
                    wall_hit: res.wall_hit,
                    ceiling_hit: res.ceiling_hit,
                    stepped_up: res.stepped_up,
                    snapped_to_floor: res.snapped_to_floor,
                })
            }
            ScriptCollisionRequest::MoveAndSlide3d(req) => {
                let Some(b3) = &self.bridge_3d else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let shape = match to_shape_3d(req.shape) {
                    Ok(s) => s,
                    Err(e) => return ScriptCollisionResponse::Error(e),
                };
                if shape.is_unbounded() {
                    return ScriptCollisionResponse::Error(
                        ScriptCollisionError::UnsupportedUnboundedShape,
                    );
                }
                let cfg = KinematicConfig3d {
                    step_height: req.step_height,
                    floor_snap_distance: req.floor_snap_distance,
                    max_slope_angle_rad: req.max_slope_angle_rad,
                    ..Default::default()
                };
                let res = move_and_slide_3d(
                    &b3.world,
                    &shape,
                    Pose3d::new(req.position, req.rotation),
                    req.velocity,
                    req.dt,
                    self.map_filter(req.filter),
                    &cfg,
                    req.was_grounded,
                    None,
                    None,
                );
                let ground_state = match res.ground_state {
                    GroundState3d::Airborne => ScriptGroundState3d::Airborne,
                    GroundState3d::Grounded {
                        collider,
                        normal,
                        surface_tag,
                    } => ScriptGroundState3d::Grounded {
                        entity: self.resolve_3d_entity(collider),
                        normal,
                        surface_tag,
                    },
                    GroundState3d::Sliding {
                        collider,
                        normal,
                        surface_tag,
                    } => ScriptGroundState3d::Sliding {
                        entity: self.resolve_3d_entity(collider),
                        normal,
                        surface_tag,
                    },
                };
                ScriptCollisionResponse::MoveAndSlide3d(ScriptSlideResult3d {
                    position: res.position,
                    velocity: res.velocity,
                    ground_state,
                    wall_hit: res.wall_hit,
                    ceiling_hit: res.ceiling_hit,
                    stepped_up: res.stepped_up,
                    snapped_to_floor: res.snapped_to_floor,
                })
            }
            ScriptCollisionRequest::GetCollider2d { entity } => {
                let Some(b2) = &self.bridge_2d else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let col = self
                    .script_to_entity
                    .get(&entity)
                    .copied()
                    .and_then(|e| b2.primary_handle(e))
                    .and_then(|h| b2.world.get(h))
                    .map(|rec| ScriptCollider2d {
                        shape: b2.world.shapes().get(rec.shape_id).and_then(from_shape_2d),
                        local_translation: rec.local_pose.translation,
                        local_rotation: rec.local_pose.rotation,
                        membership: rec.filter.membership,
                        mask: rec.filter.mask,
                        group: rec.filter.group,
                        is_sensor: rec.role == ColliderRole::Sensor,
                        is_kinematic: rec.mobility == ColliderMobility::Kinematic,
                        surface_tag: rec.surface_tag,
                        enabled: rec.enabled,
                    });
                ScriptCollisionResponse::Collider2d(col)
            }
            ScriptCollisionRequest::GetCollider3d { entity } => {
                let Some(b3) = &self.bridge_3d else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let col = self
                    .script_to_entity
                    .get(&entity)
                    .copied()
                    .and_then(|e| b3.primary_handle(e))
                    .and_then(|h| b3.world.get(h))
                    .map(|rec| ScriptCollider3d {
                        shape: b3.world.shapes().get(rec.shape_id).and_then(from_shape_3d),
                        local_translation: rec.local_pose.translation,
                        local_rotation: rec.local_pose.rotation,
                        membership: rec.filter.membership,
                        mask: rec.filter.mask,
                        group: rec.filter.group,
                        is_sensor: rec.role == ColliderRole::Sensor,
                        is_kinematic: rec.mobility == ColliderMobility::Kinematic,
                        surface_tag: rec.surface_tag,
                        enabled: rec.enabled,
                    });
                ScriptCollisionResponse::Collider3d(col)
            }
            ScriptCollisionRequest::ShapeCastEntity2d {
                entity,
                position,
                rotation,
                delta,
                filter,
            } => {
                let Some(b2) = &self.bridge_2d else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let Some(ecs_entity) = self.script_to_entity.get(&entity).copied() else {
                    return ScriptCollisionResponse::ShapeCast2d(None);
                };
                let Some(handle) = b2.primary_handle(ecs_entity) else {
                    return ScriptCollisionResponse::ShapeCast2d(None);
                };
                let Some(rec) = b2.world.get(handle) else {
                    return ScriptCollisionResponse::ShapeCast2d(None);
                };
                let Some(shape) = b2.world.shapes().get(rec.shape_id) else {
                    return ScriptCollisionResponse::Error(ScriptCollisionError::MissingCollider);
                };
                if b2.world.validate_collider(handle).is_err() {
                    return ScriptCollisionResponse::Error(
                        ScriptCollisionError::InvalidHalfSpaceNormal,
                    );
                }
                let eff_pose = Pose2d::new(position, rotation).compose(rec.local_pose);
                let q_filter = self.map_entity_filter(
                    entity,
                    handle,
                    rec.filter,
                    rec.isolation,
                    rec.owner_id,
                    filter,
                );
                let hit = b2
                    .world
                    .shape_cast(shape, eff_pose, delta, q_filter, None)
                    .map(|h| ScriptSweepHit2d {
                        status: map_sweep_status(h.status),
                        entity: self.resolve_2d_entity(h.collider),
                        toi: h.toi,
                        point: h.point,
                        normal: h.normal,
                        surface_tag: h.surface_tag,
                    });
                ScriptCollisionResponse::ShapeCast2d(hit)
            }
            ScriptCollisionRequest::ShapeCastEntity3d {
                entity,
                position,
                rotation,
                delta,
                filter,
            } => {
                let Some(b3) = &self.bridge_3d else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let Some(ecs_entity) = self.script_to_entity.get(&entity).copied() else {
                    return ScriptCollisionResponse::ShapeCast3d(None);
                };
                let Some(handle) = b3.primary_handle(ecs_entity) else {
                    return ScriptCollisionResponse::ShapeCast3d(None);
                };
                let Some(rec) = b3.world.get(handle) else {
                    return ScriptCollisionResponse::ShapeCast3d(None);
                };
                let Some(shape) = b3.world.shapes().get(rec.shape_id) else {
                    return ScriptCollisionResponse::Error(ScriptCollisionError::MissingCollider);
                };
                if b3.world.validate_collider(handle).is_err() {
                    return ScriptCollisionResponse::Error(
                        ScriptCollisionError::InvalidHalfSpaceNormal,
                    );
                }
                let eff_pose = Pose3d::new(position, rotation).compose(rec.local_pose);
                let q_filter = self.map_entity_filter(
                    entity,
                    handle,
                    rec.filter,
                    rec.isolation,
                    rec.owner_id,
                    filter,
                );
                let hit = b3
                    .world
                    .shape_cast(shape, eff_pose, delta, q_filter, None)
                    .map(|h| ScriptSweepHit3d {
                        status: map_sweep_status(h.status),
                        entity: self.resolve_3d_entity(h.collider),
                        toi: h.toi,
                        point: h.point,
                        normal: h.normal,
                        surface_tag: h.surface_tag,
                    });
                ScriptCollisionResponse::ShapeCast3d(hit)
            }
            ScriptCollisionRequest::MoveAndSlideEntity2d(req) => {
                let Some(b2) = &self.bridge_2d else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let Some(ecs_entity) = self.script_to_entity.get(&req.entity).copied() else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let Some(handle) = b2.primary_handle(ecs_entity) else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let Some(rec) = b2.world.get(handle) else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let Some(shape) = b2.world.shapes().get(rec.shape_id) else {
                    return ScriptCollisionResponse::Error(ScriptCollisionError::MissingCollider);
                };
                if shape.is_unbounded() {
                    return ScriptCollisionResponse::Error(
                        ScriptCollisionError::UnsupportedUnboundedShape,
                    );
                }
                let world_pose = Pose2d::new(req.position, req.rotation);
                let eff_pose = world_pose.compose(rec.local_pose);
                let local_offset_world = world_pose.rotate_vec(rec.local_pose.translation);
                let q_filter = self.map_entity_filter(
                    req.entity,
                    handle,
                    rec.filter,
                    rec.isolation,
                    rec.owner_id,
                    req.filter,
                );
                let cfg = KinematicConfig2d {
                    step_height: req.step_height,
                    floor_snap_distance: req.floor_snap_distance,
                    max_slope_angle_rad: req.max_slope_angle_rad,
                    ..Default::default()
                };
                let res = move_and_slide_2d(
                    &b2.world,
                    shape,
                    eff_pose,
                    req.velocity,
                    req.dt,
                    q_filter,
                    &cfg,
                    req.was_grounded,
                    None,
                    None,
                );
                let ground_state = match res.ground_state {
                    GroundState2d::Airborne => ScriptGroundState2d::Airborne,
                    GroundState2d::Grounded {
                        collider,
                        normal,
                        surface_tag,
                    } => ScriptGroundState2d::Grounded {
                        entity: self.resolve_2d_entity(collider),
                        normal,
                        surface_tag,
                    },
                    GroundState2d::Sliding {
                        collider,
                        normal,
                        surface_tag,
                    } => ScriptGroundState2d::Sliding {
                        entity: self.resolve_2d_entity(collider),
                        normal,
                        surface_tag,
                    },
                };
                ScriptCollisionResponse::MoveAndSlide2d(ScriptSlideResult2d {
                    position: res.position - local_offset_world,
                    velocity: res.velocity,
                    ground_state,
                    wall_hit: res.wall_hit,
                    ceiling_hit: res.ceiling_hit,
                    stepped_up: res.stepped_up,
                    snapped_to_floor: res.snapped_to_floor,
                })
            }
            ScriptCollisionRequest::MoveAndSlideEntity3d(req) => {
                let Some(b3) = &self.bridge_3d else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let Some(ecs_entity) = self.script_to_entity.get(&req.entity).copied() else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let Some(handle) = b3.primary_handle(ecs_entity) else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let Some(rec) = b3.world.get(handle) else {
                    return ScriptCollisionResponse::Unavailable;
                };
                let Some(shape) = b3.world.shapes().get(rec.shape_id) else {
                    return ScriptCollisionResponse::Error(ScriptCollisionError::MissingCollider);
                };
                if shape.is_unbounded() {
                    return ScriptCollisionResponse::Error(
                        ScriptCollisionError::UnsupportedUnboundedShape,
                    );
                }
                let world_pose = Pose3d::new(req.position, req.rotation);
                let eff_pose = world_pose.compose(rec.local_pose);
                let local_offset_world = world_pose.rotate_vec(rec.local_pose.translation);
                let q_filter = self.map_entity_filter(
                    req.entity,
                    handle,
                    rec.filter,
                    rec.isolation,
                    rec.owner_id,
                    req.filter,
                );
                let cfg = KinematicConfig3d {
                    step_height: req.step_height,
                    floor_snap_distance: req.floor_snap_distance,
                    max_slope_angle_rad: req.max_slope_angle_rad,
                    ..Default::default()
                };
                let res = move_and_slide_3d(
                    &b3.world,
                    shape,
                    eff_pose,
                    req.velocity,
                    req.dt,
                    q_filter,
                    &cfg,
                    req.was_grounded,
                    None,
                    None,
                );
                let ground_state = match res.ground_state {
                    GroundState3d::Airborne => ScriptGroundState3d::Airborne,
                    GroundState3d::Grounded {
                        collider,
                        normal,
                        surface_tag,
                    } => ScriptGroundState3d::Grounded {
                        entity: self.resolve_3d_entity(collider),
                        normal,
                        surface_tag,
                    },
                    GroundState3d::Sliding {
                        collider,
                        normal,
                        surface_tag,
                    } => ScriptGroundState3d::Sliding {
                        entity: self.resolve_3d_entity(collider),
                        normal,
                        surface_tag,
                    },
                };
                ScriptCollisionResponse::MoveAndSlide3d(ScriptSlideResult3d {
                    position: res.position - local_offset_world,
                    velocity: res.velocity,
                    ground_state,
                    wall_hit: res.wall_hit,
                    ceiling_hit: res.ceiling_hit,
                    stepped_up: res.stepped_up,
                    snapped_to_floor: res.snapped_to_floor,
                })
            }
        }
    }
}

fn map_exit_reason(r: TriggerExitReason) -> ScriptTriggerExitReason {
    match r {
        TriggerExitReason::Separated => ScriptTriggerExitReason::Separated,
        TriggerExitReason::Destroyed => ScriptTriggerExitReason::Destroyed,
        TriggerExitReason::Disabled => ScriptTriggerExitReason::Disabled,
        TriggerExitReason::FilterChanged => ScriptTriggerExitReason::FilterChanged,
        TriggerExitReason::IsolationChanged => ScriptTriggerExitReason::IsolationChanged,
    }
}

/// Persistent [`EventCursor`] state for [`forward_collision_events_to_scripts_system`]
/// so each `CollisionEvent2d` / `CollisionEvent3d` is forwarded to [`ScriptHost`]
/// exactly once even when multiple `FixedUpdate` ticks execute before `Events::update`.
#[derive(Default, Clone)]
struct CollisionScriptEventCursors {
    events_2d: EventCursor<CollisionEvent2d>,
    events_3d: EventCursor<CollisionEvent3d>,
}

/// Exclusive system forwarding `CollisionEvent2d` and `CollisionEvent3d` transitions
/// into `ScriptHost` as `ScriptTriggerEvent` envelopes (no-op if `ScriptHost` is not registered).
pub fn forward_collision_events_to_scripts_system(world: &mut World) {
    if !world.contains_resource::<ScriptHost>() {
        return;
    }

    let mut cursors = world
        .resource::<CollisionScriptEventCursors>()
        .cloned()
        .unwrap_or_default();

    let events_2d: Vec<CollisionEvent2d> = world
        .resource::<Events<CollisionEvent2d>>()
        .map(|ev| cursors.events_2d.read(ev).copied().collect())
        .unwrap_or_default();

    let events_3d: Vec<CollisionEvent3d> = world
        .resource::<Events<CollisionEvent3d>>()
        .map(|ev| cursors.events_3d.read(ev).copied().collect())
        .unwrap_or_default();

    if let Some(res) = world.resource_mut::<CollisionScriptEventCursors>() {
        *res = cursors;
    } else {
        world.insert_resource(cursors);
    }

    if events_2d.is_empty() && events_3d.is_empty() {
        return;
    }

    let Some(host) = world.resource_mut::<ScriptHost>() else {
        return;
    };

    for ev in events_2d {
        let (channel, sensor_e, other_e, reason) = match ev {
            CollisionEvent2d::TriggerEnter { sensor, other, .. } => {
                (COLLISION_EVENT_2D_ENTER, sensor, other, None)
            }
            CollisionEvent2d::TriggerStay { sensor, other, .. } => {
                (COLLISION_EVENT_2D_STAY, sensor, other, None)
            }
            CollisionEvent2d::TriggerExit {
                sensor,
                other,
                reason,
                ..
            } => (
                COLLISION_EVENT_2D_EXIT,
                sensor,
                other,
                Some(map_exit_reason(reason)),
            ),
        };
        let (sensor, other) = if reason.is_some() {
            (
                host.script_entity_for(sensor_e)
                    .unwrap_or(ScriptEntity::INVALID),
                host.script_entity_for(other_e)
                    .unwrap_or(ScriptEntity::INVALID),
            )
        } else {
            (
                host.get_or_assign_entity(sensor_e),
                host.get_or_assign_entity(other_e),
            )
        };
        let payload = ScriptTriggerEvent {
            sensor,
            other,
            reason,
        };
        if let Ok(val) = to_script_value(&payload) {
            host.send_event(channel, val);
        }
    }

    for ev in events_3d {
        let (channel, sensor_e, other_e, reason) = match ev {
            CollisionEvent3d::TriggerEnter { sensor, other, .. } => {
                (COLLISION_EVENT_3D_ENTER, sensor, other, None)
            }
            CollisionEvent3d::TriggerStay { sensor, other, .. } => {
                (COLLISION_EVENT_3D_STAY, sensor, other, None)
            }
            CollisionEvent3d::TriggerExit {
                sensor,
                other,
                reason,
                ..
            } => (
                COLLISION_EVENT_3D_EXIT,
                sensor,
                other,
                Some(map_exit_reason(reason)),
            ),
        };
        let (sensor, other) = if reason.is_some() {
            (
                host.script_entity_for(sensor_e)
                    .unwrap_or(ScriptEntity::INVALID),
                host.script_entity_for(other_e)
                    .unwrap_or(ScriptEntity::INVALID),
            )
        } else {
            (
                host.get_or_assign_entity(sensor_e),
                host.get_or_assign_entity(other_e),
            )
        };
        let payload = ScriptTriggerEvent {
            sensor,
            other,
            reason,
        };
        if let Ok(val) = to_script_value(&payload) {
            host.send_event(channel, val);
        }
    }
}
