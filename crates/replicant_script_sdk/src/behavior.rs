//! Entity-attached [`ScriptBehavior`] trait and per-entity [`ScriptContext`].

use serde::Serialize;

use crate::schema::ScriptComponent;
use crate::types::{
    ScriptEntity, ScriptInputSnapshot, ScriptLogLevel, ScriptSceneState, ScriptTime,
    ScriptTransform,
};
use crate::value::ScriptValue;
use crate::world::ScriptWorld;

/// Execution context passed to [`ScriptBehavior`] lifecycle and tick callbacks.
///
/// Provides ergonomic access to the owning entity's mirrored engine components
/// (`Transform`, `Name`), sibling user ECS [`ScriptComponent`]s, input, time,
/// events, and deferred world commands.
pub struct ScriptContext<'a> {
    entity: ScriptEntity,
    world: &'a mut ScriptWorld,
}

impl<'a> ScriptContext<'a> {
    #[inline]
    pub fn new(entity: ScriptEntity, world: &'a mut ScriptWorld) -> Self {
        Self { entity, world }
    }

    /// Returns the owning [`ScriptEntity`].
    #[inline]
    #[must_use]
    pub const fn entity(&self) -> ScriptEntity {
        self.entity
    }

    /// Returns a shared reference to the guest [`ScriptWorld`].
    #[inline]
    #[must_use]
    pub fn world(&self) -> &ScriptWorld {
        self.world
    }

    /// Returns an exclusive reference to the guest [`ScriptWorld`].
    #[inline]
    #[must_use]
    pub fn world_mut(&mut self) -> &mut ScriptWorld {
        self.world
    }

    #[inline]
    #[must_use]
    pub fn time(&self) -> &ScriptTime {
        self.world.time()
    }

    #[inline]
    #[must_use]
    pub fn input(&self) -> &ScriptInputSnapshot {
        self.world.input()
    }

    /// Returns the frame-synced snapshot of the active scene and transition state.
    #[inline]
    #[must_use]
    pub fn scene(&self) -> &ScriptSceneState {
        self.world.scene()
    }

    /// Returns `true` if a scene transition is currently in flight (`Loading` or `TearingDown`).
    #[inline]
    #[must_use]
    pub fn is_scene_transitioning(&self) -> bool {
        self.world.is_scene_transitioning()
    }

    #[inline]
    #[must_use]
    pub fn is_action_down(&self, action: &str) -> bool {
        self.world.input().is_action_down(action)
    }

    #[inline]
    #[must_use]
    pub fn is_action_just_pressed(&self, action: &str) -> bool {
        self.world.input().is_action_just_pressed(action)
    }

    #[inline]
    #[must_use]
    pub fn is_action_just_released(&self, action: &str) -> bool {
        self.world.input().is_action_just_released(action)
    }

    #[inline]
    #[must_use]
    pub fn input_axis_1d(&self, axis: &str) -> f32 {
        self.world.input().axis_1d(axis)
    }

    #[inline]
    #[must_use]
    pub fn input_axis_2d(&self, axis: &str) -> glam::Vec2 {
        self.world.input().axis_2d(axis)
    }

    /// Returns the owning entity's current [`ScriptTransform`], or [`ScriptTransform::IDENTITY`].
    #[inline]
    #[must_use]
    pub fn transform(&self) -> ScriptTransform {
        self.world.transform(self.entity).unwrap_or_default()
    }

    /// Updates the owning entity's [`ScriptTransform`] (synced back to Cerberus on Sync-Out).
    #[inline]
    pub fn set_transform(&mut self, transform: ScriptTransform) {
        self.world.set_transform(self.entity, transform);
    }

    #[inline]
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.world.name(self.entity)
    }

    /// Reads a sibling user [`ScriptComponent`] on the owning entity.
    #[inline]
    #[must_use]
    pub fn get<C: ScriptComponent>(&self) -> Option<&C> {
        self.world.get::<C>(self.entity)
    }

    /// Mutably accesses a sibling user [`ScriptComponent`] on the owning entity.
    #[inline]
    #[must_use]
    pub fn get_mut<C: ScriptComponent>(&mut self) -> Option<&mut C> {
        self.world.get_mut::<C>(self.entity)
    }

    /// Inserts or replaces a user [`ScriptComponent`] on the owning entity.
    #[inline]
    pub fn insert_component<C: ScriptComponent>(&mut self, component: C) {
        self.world.insert(self.entity, component);
    }

    /// Removes a user [`ScriptComponent`] from the owning entity.
    #[inline]
    pub fn remove_component<C: ScriptComponent>(&mut self) -> Option<C> {
        self.world.remove::<C>(self.entity)
    }

    /// Iterates over incoming events matching `channel`.
    pub fn events<'b>(&'b self, channel: &'b str) -> impl Iterator<Item = &'b ScriptValue> + 'b {
        self.world.events(channel)
    }

    /// Emits a named event to the host and other scripts.
    #[inline]
    pub fn emit_event<T: Serialize>(&mut self, channel: impl Into<String>, payload: &T) {
        self.world.emit_event(channel, payload);
    }

    /// Queues spawning an empty spatial entity on the host attributed to this behavior's entity.
    #[inline]
    pub fn spawn_empty(
        &mut self,
        name: Option<String>,
        transform: ScriptTransform,
    ) -> ScriptEntity {
        self.world
            .spawn_empty_from(Some(self.entity), name, transform)
    }

    /// Queues despawning `entity` on the host.
    #[inline]
    pub fn despawn(&mut self, entity: ScriptEntity) {
        self.world.despawn(entity);
    }

    #[inline]
    pub fn log(&mut self, level: ScriptLogLevel, message: impl Into<String>) {
        self.world.log(level, message);
    }

    #[inline]
    pub fn log_info(&mut self, message: impl Into<String>) {
        self.world.log_info(message);
    }

    #[inline]
    pub fn log_warn(&mut self, message: impl Into<String>) {
        self.world.log_warn(message);
    }

    #[inline]
    pub fn log_error(&mut self, message: impl Into<String>) {
        self.world.log_error(message);
    }

    /// Queues an atomic scene transition from this entity's owning scene to `path`.
    #[inline]
    pub fn change_scene(&mut self, path: impl Into<String>) {
        self.world.change_scene_from(Some(self.entity), path);
    }

    /// Queues reloading this entity's owning scene from its original asset source.
    #[inline]
    pub fn reload_scene(&mut self) {
        self.world.reload_scene_from(Some(self.entity));
    }
}

/// Entity-attached script behavior trait (Unity/Godot-style lifecycle callbacks).
///
/// Implement this on a `#[derive(Serialize, Deserialize, ScriptProperties)]` struct and
/// register it via [`crate::ScriptApp::register_behavior`].
pub trait ScriptBehavior: Send + Sync + 'static {
    /// Whether multiple instances of this behavior may be attached to the same entity.
    /// Defaults to `false`.
    const ALLOW_MULTIPLE: bool = false;

    /// Invoked once when the entity enters active simulation (`SceneSimulating`).
    fn on_spawn(&mut self, _ctx: &mut ScriptContext<'_>) {}

    /// Invoked on each `FixedUpdateSet::Simulation` tick while enabled.
    fn on_fixed_update(&mut self, _ctx: &mut ScriptContext<'_>, _dt: f32) {}

    /// Invoked once per frame during `UpdateSet::Gameplay` while enabled.
    fn on_update(&mut self, _ctx: &mut ScriptContext<'_>, _dt: f32) {}

    /// Invoked once when the entity is despawned or its scene is unloaded.
    fn on_destroy(&mut self, _ctx: &mut ScriptContext<'_>) {}
}

impl<'a> ScriptContext<'a> {
    #[inline]
    #[must_use]
    pub fn raycast_2d(
        &self,
        origin: glam::Vec2,
        dir: glam::Vec2,
        max_dist: f32,
        filter: crate::collision::ScriptQueryFilter,
    ) -> Option<crate::collision::ScriptRayHit2d> {
        self.world.raycast_2d(origin, dir, max_dist, filter)
    }

    #[inline]
    #[must_use]
    pub fn raycast_3d(
        &self,
        origin: glam::Vec3,
        dir: glam::Vec3,
        max_dist: f32,
        filter: crate::collision::ScriptQueryFilter,
    ) -> Option<crate::collision::ScriptRayHit3d> {
        self.world.raycast_3d(origin, dir, max_dist, filter)
    }

    #[inline]
    #[must_use]
    pub fn shape_cast_2d(
        &self,
        shape: crate::collision::ScriptShape2d,
        position: glam::Vec2,
        rotation: f32,
        delta: glam::Vec2,
        filter: crate::collision::ScriptQueryFilter,
    ) -> Option<crate::collision::ScriptSweepHit2d> {
        self.world
            .shape_cast_2d(shape, position, rotation, delta, filter)
    }

    #[inline]
    #[must_use]
    pub fn shape_cast_3d(
        &self,
        shape: crate::collision::ScriptShape3d,
        position: glam::Vec3,
        rotation: glam::Quat,
        delta: glam::Vec3,
        filter: crate::collision::ScriptQueryFilter,
    ) -> Option<crate::collision::ScriptSweepHit3d> {
        self.world
            .shape_cast_3d(shape, position, rotation, delta, filter)
    }

    #[inline]
    #[must_use]
    pub fn overlap_aabb_2d(
        &self,
        min: glam::Vec2,
        max: glam::Vec2,
        filter: crate::collision::ScriptQueryFilter,
    ) -> Vec<ScriptEntity> {
        self.world.overlap_aabb_2d(min, max, filter)
    }

    #[inline]
    #[must_use]
    pub fn overlap_aabb_3d(
        &self,
        min: glam::Vec3,
        max: glam::Vec3,
        filter: crate::collision::ScriptQueryFilter,
    ) -> Vec<ScriptEntity> {
        self.world.overlap_aabb_3d(min, max, filter)
    }

    #[inline]
    #[must_use]
    pub fn move_and_slide_2d(
        &self,
        req: crate::collision::ScriptMoveAndSlide2d,
    ) -> Option<crate::collision::ScriptSlideResult2d> {
        self.world.move_and_slide_2d(req)
    }

    #[inline]
    #[must_use]
    pub fn move_and_slide_3d(
        &self,
        req: crate::collision::ScriptMoveAndSlide3d,
    ) -> Option<crate::collision::ScriptSlideResult3d> {
        self.world.move_and_slide_3d(req)
    }

    /// Reads a snapshot of the owning entity's attached `Collider2d`.
    #[inline]
    #[must_use]
    pub fn collider_2d(&self) -> Option<crate::collision::ScriptCollider2d> {
        self.world.collider_2d(self.entity)
    }

    /// Reads a snapshot of the owning entity's attached `Collider3d`.
    #[inline]
    #[must_use]
    pub fn collider_3d(&self) -> Option<crate::collision::ScriptCollider3d> {
        self.world.collider_3d(self.entity)
    }

    /// 2D swept shape cast using the owning entity's attached `Collider2d`.
    #[inline]
    #[must_use]
    pub fn shape_cast_entity_2d(
        &self,
        position: glam::Vec2,
        rotation: f32,
        delta: glam::Vec2,
        filter: Option<crate::collision::ScriptQueryFilter>,
    ) -> Option<crate::collision::ScriptSweepHit2d> {
        self.world
            .shape_cast_entity_2d(self.entity, position, rotation, delta, filter)
    }

    /// 3D swept shape cast using the owning entity's attached `Collider3d`.
    #[inline]
    #[must_use]
    pub fn shape_cast_entity_3d(
        &self,
        position: glam::Vec3,
        rotation: glam::Quat,
        delta: glam::Vec3,
        filter: Option<crate::collision::ScriptQueryFilter>,
    ) -> Option<crate::collision::ScriptSweepHit3d> {
        self.world
            .shape_cast_entity_3d(self.entity, position, rotation, delta, filter)
    }

    /// 2D kinematic `move_and_slide` using an entity's attached `Collider2d`.
    #[inline]
    #[must_use]
    pub fn move_and_slide_entity_2d(
        &self,
        req: crate::collision::ScriptEntityMoveAndSlide2d,
    ) -> Option<crate::collision::ScriptSlideResult2d> {
        self.world.move_and_slide_entity_2d(req)
    }

    /// 3D kinematic `move_and_slide` using an entity's attached `Collider3d`.
    #[inline]
    #[must_use]
    pub fn move_and_slide_entity_3d(
        &self,
        req: crate::collision::ScriptEntityMoveAndSlide3d,
    ) -> Option<crate::collision::ScriptSlideResult3d> {
        self.world.move_and_slide_entity_3d(req)
    }
}
