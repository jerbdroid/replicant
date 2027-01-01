//! Guest-side [`ScriptWorld`] providing typed dense sparse-set storage for user
//! [`ScriptComponent`]s, mirrored engine components (`Transform`, `Name`), ECS query iterators,
//! and deferred commands.

use std::any::{Any, TypeId};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use glam::{Quat, Vec2, Vec3};
use serde::Serialize;

use crate::collision::{
    ScriptCollider2d, ScriptCollider3d, ScriptCollisionHost, ScriptCollisionRequest,
    ScriptCollisionResponse, ScriptEntityMoveAndSlide2d, ScriptEntityMoveAndSlide3d,
    ScriptMoveAndSlide2d, ScriptMoveAndSlide3d, ScriptQueryFilter, ScriptRayHit2d, ScriptRayHit3d,
    ScriptShape2d, ScriptShape3d, ScriptSlideResult2d, ScriptSlideResult3d, ScriptSweepHit2d,
    ScriptSweepHit3d,
};

use crate::query::{QueryIter, QueryWorldPtr, ReadOnlyWorldQuery, WorldQuery, validate_access};
use crate::schema::ScriptComponent;
use crate::storage::{EntitySlot, EntityTable, SparseSet, TransformStorage};
use crate::types::{
    ScriptCommand, ScriptEntity, ScriptError, ScriptEventEnvelope, ScriptInputSnapshot,
    ScriptLogLevel, ScriptSceneState, ScriptTime, ScriptTransform,
};
use crate::value::{ScriptValue, from_script_value, to_script_value};

/// Type-erased column storing one user-defined [`ScriptComponent`] type per [`ScriptEntity`].
pub(crate) trait DynComponentColumn: Send + Sync {
    fn type_name(&self) -> &'static str;
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn insert_from_value(
        &mut self,
        slot: EntitySlot,
        entity: ScriptEntity,
        value: &ScriptValue,
    ) -> Result<(), ScriptError>;
    fn serialize_all(&self) -> Vec<(ScriptEntity, ScriptValue)>;
    fn remove_slot(&mut self, slot: EntitySlot);
}

pub(crate) struct ComponentColumn<C: ScriptComponent> {
    type_name: &'static str,
    values: SparseSet<C>,
}

impl<C: ScriptComponent> ComponentColumn<C> {
    pub(crate) fn new(type_name: &'static str) -> Self {
        Self {
            type_name,
            values: SparseSet::new(),
        }
    }

    #[inline]
    pub(crate) fn values(&self) -> &SparseSet<C> {
        &self.values
    }

    #[inline]
    pub(crate) fn values_mut(&mut self) -> &mut SparseSet<C> {
        &mut self.values
    }
}

impl<C: ScriptComponent> DynComponentColumn for ComponentColumn<C> {
    fn type_name(&self) -> &'static str {
        self.type_name
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn insert_from_value(
        &mut self,
        slot: EntitySlot,
        entity: ScriptEntity,
        value: &ScriptValue,
    ) -> Result<(), ScriptError> {
        let mut merged = to_script_value(&C::default())?;
        merged.reconcile_schema(value);
        let parsed: C = from_script_value(&merged)?;
        self.values.insert(slot, entity, parsed);
        Ok(())
    }

    fn serialize_all(&self) -> Vec<(ScriptEntity, ScriptValue)> {
        self.values
            .iter()
            .filter_map(|(entity, comp)| to_script_value(comp).ok().map(|val| (entity, val)))
            .collect()
    }

    fn remove_slot(&mut self, slot: EntitySlot) {
        self.values.remove(slot);
    }
}

/// Guest-side ECS world shared by ECS script systems and [`crate::ScriptBehavior`] contexts.
pub struct ScriptWorld {
    time: ScriptTime,
    input: ScriptInputSnapshot,
    scene: ScriptSceneState,
    entities: EntityTable,
    transforms: TransformStorage,
    names: SparseSet<String>,
    columns: Vec<Box<dyn DynComponentColumn>>,
    type_id_to_col: HashMap<TypeId, usize>,
    type_name_to_col: HashMap<&'static str, usize>,
    incoming_events: Vec<ScriptEventEnvelope>,
    commands: Vec<ScriptCommand>,
    next_temp_entity: u64,
    next_script_voice_id: u64,
    collision_host: Option<Arc<dyn ScriptCollisionHost>>,
}

impl Default for ScriptWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl ScriptWorld {
    #[must_use]
    pub fn new() -> Self {
        Self {
            time: ScriptTime::default(),
            input: ScriptInputSnapshot::default(),
            scene: ScriptSceneState::default(),
            entities: EntityTable::new(),
            transforms: TransformStorage::new(),
            names: SparseSet::new(),
            columns: Vec::new(),
            type_id_to_col: HashMap::new(),
            type_name_to_col: HashMap::new(),
            incoming_events: Vec::new(),
            commands: Vec::new(),
            // High bit distinguishes temporary guest-spawned handles from host entities.
            next_temp_entity: (1u64 << 63) | 1,
            next_script_voice_id: 1,
            collision_host: None,
        }
    }

    // -------------------------------------------------------------------------
    // Audio Helpers
    // -------------------------------------------------------------------------

    /// Allocates a monotonic, opaque [`crate::ScriptVoiceId`] and queues a one-shot sound.
    pub fn play_sound(&mut self, path: impl Into<String>) -> crate::ScriptVoiceId {
        self.play_sound_ex(
            path,
            crate::ScriptAudioBus::Sfx,
            1.0,
            1.0,
            0.0,
            false,
            crate::ScriptUnloadedAssetPolicy::default(),
        )
    }

    /// Allocates a [`crate::ScriptVoiceId`] and queues a 3D spatialized one-shot at `position`.
    pub fn play_sound_at(
        &mut self,
        path: impl Into<String>,
        position: Vec3,
        volume: f32,
    ) -> crate::ScriptVoiceId {
        let id = self.next_script_voice_id;
        self.next_script_voice_id = self.next_script_voice_id.wrapping_add(1).max(1);
        let voice = crate::ScriptVoiceId(id);
        crate::ScriptAudioCommand::PlayAt {
            voice,
            path: path.into(),
            position: position.to_array(),
            bus: crate::ScriptAudioBus::Sfx,
            volume,
            pitch: 1.0,
            ref_distance: 1.0,
            max_distance: 50.0,
            policy: crate::ScriptUnloadedAssetPolicy::default(),
        }
        .emit(self);
        voice
    }

    /// Allocates a [`crate::ScriptVoiceId`] and queues playback with explicit bus/params/policy.
    #[allow(clippy::too_many_arguments)]
    pub fn play_sound_ex(
        &mut self,
        path: impl Into<String>,
        bus: crate::ScriptAudioBus,
        volume: f32,
        pitch: f32,
        pan: f32,
        looping: bool,
        policy: crate::ScriptUnloadedAssetPolicy,
    ) -> crate::ScriptVoiceId {
        let id = self.next_script_voice_id;
        self.next_script_voice_id = self.next_script_voice_id.wrapping_add(1).max(1);
        let voice = crate::ScriptVoiceId(id);
        crate::ScriptAudioCommand::PlayOneShot {
            voice,
            path: path.into(),
            bus,
            volume,
            pitch,
            pan,
            looping,
            policy,
        }
        .emit(self);
        voice
    }

    /// Stops a voice previously started by [`Self::play_sound`] or [`Self::play_sound_ex`].
    pub fn stop_sound(&mut self, voice: crate::ScriptVoiceId) {
        if voice.is_valid() {
            crate::ScriptAudioCommand::StopVoice { voice }.emit(self);
        }
    }

    /// Pauses or resumes a voice previously started by this script.
    pub fn pause_sound(&mut self, voice: crate::ScriptVoiceId, paused: bool) {
        if voice.is_valid() {
            crate::ScriptAudioCommand::PauseVoice { voice, paused }.emit(self);
        }
    }

    /// Updates volume (with default pitch 1.0, pan 0.0) on a playing or pending voice.
    pub fn set_sound_volume(&mut self, voice: crate::ScriptVoiceId, volume: f32) {
        self.set_sound_params(voice, volume, 1.0, 0.0);
    }

    /// Updates volume, pitch, and pan on a playing or pending voice.
    pub fn set_sound_params(
        &mut self,
        voice: crate::ScriptVoiceId,
        volume: f32,
        pitch: f32,
        pan: f32,
    ) {
        if voice.is_valid() {
            crate::ScriptAudioCommand::SetVoiceParams {
                voice,
                volume,
                pitch,
                pan,
            }
            .emit(self);
        }
    }

    /// Sets a mixer bus gain (`>= 0.0`).
    pub fn set_bus_volume(&mut self, bus: crate::ScriptAudioBus, volume: f32) {
        crate::ScriptAudioCommand::SetBusVolume { bus, volume }.emit(self);
    }

    /// Mutes or unmutes a mixer bus.
    pub fn set_bus_muted(&mut self, bus: crate::ScriptAudioBus, muted: bool) {
        crate::ScriptAudioCommand::SetBusMuted { bus, muted }.emit(self);
    }

    /// Registers a typed column for user component `C`.
    pub fn register_component<C: ScriptComponent>(&mut self, type_name: &'static str) {
        let tid = TypeId::of::<C>();
        let col_idx = if let Some(&existing) = self.type_id_to_col.get(&tid) {
            existing
        } else {
            let idx = self.columns.len();
            self.columns
                .push(Box::new(ComponentColumn::<C>::new(type_name)));
            self.type_id_to_col.insert(tid, idx);
            idx
        };
        self.type_name_to_col.insert(type_name, col_idx);
    }

    // -------------------------------------------------------------------------
    // Time, Input & Events
    // -------------------------------------------------------------------------

    #[inline]
    #[must_use]
    pub const fn time(&self) -> &ScriptTime {
        &self.time
    }

    #[inline]
    #[must_use]
    pub const fn input(&self) -> &ScriptInputSnapshot {
        &self.input
    }

    /// Returns the frame-synced snapshot of the active scene and transition state.
    #[inline]
    #[must_use]
    pub const fn scene(&self) -> &ScriptSceneState {
        &self.scene
    }

    /// Returns `true` if a scene transition is currently in flight (`Loading` or `TearingDown`).
    #[inline]
    #[must_use]
    pub const fn is_scene_transitioning(&self) -> bool {
        self.scene.transition.is_some()
    }

    /// Iterates over incoming events matching `channel` for the current frame.
    pub fn events<'a>(&'a self, channel: &'a str) -> impl Iterator<Item = &'a ScriptValue> + 'a {
        self.incoming_events
            .iter()
            .filter(move |e| e.channel == channel)
            .map(|e| &e.payload)
    }

    /// Emits a named event to the host and other scripts.
    pub fn emit_event<T: Serialize>(&mut self, channel: impl Into<String>, payload: &T) {
        if let Ok(val) = to_script_value(payload) {
            self.commands.push(ScriptCommand::EmitEvent {
                channel: channel.into(),
                payload: val,
            });
        }
    }

    // -------------------------------------------------------------------------
    // Mirrored Engine Components (Transform, Name)
    // -------------------------------------------------------------------------

    #[inline]
    #[must_use]
    pub fn transform(&self, entity: ScriptEntity) -> Option<ScriptTransform> {
        let slot = self.entities.slot_of(entity)?;
        self.transforms.get(slot).copied()
    }

    /// Updates the entity's mirrored transform and marks it dirty for host Sync-Out.
    #[inline]
    pub fn set_transform(&mut self, entity: ScriptEntity, transform: ScriptTransform) {
        let slot = self.entities.get_or_alloc(entity);
        self.transforms.insert_dirty(slot, entity, transform);
    }

    #[inline]
    #[must_use]
    pub fn name(&self, entity: ScriptEntity) -> Option<&str> {
        let slot = self.entities.slot_of(entity)?;
        self.names.get(slot).map(String::as_str)
    }

    // -------------------------------------------------------------------------
    // Typed User ScriptComponents
    // -------------------------------------------------------------------------

    #[must_use]
    pub fn get<C: ScriptComponent>(&self, entity: ScriptEntity) -> Option<&C> {
        let slot = self.entities.slot_of(entity)?;
        self.column::<C>()?.values.get(slot)
    }

    #[must_use]
    pub fn get_mut<C: ScriptComponent>(&mut self, entity: ScriptEntity) -> Option<&mut C> {
        let slot = self.entities.slot_of(entity)?;
        self.column_mut::<C>()?.values.get_mut(slot)
    }

    pub fn insert<C: ScriptComponent>(&mut self, entity: ScriptEntity, component: C) {
        let slot = self.entities.get_or_alloc(entity);
        let col_idx = self.get_or_create_column_index::<C>();
        if let Some(col) = self.columns[col_idx]
            .as_any_mut()
            .downcast_mut::<ComponentColumn<C>>()
        {
            col.values.insert(slot, entity, component);
        }
    }

    pub fn remove<C: ScriptComponent>(&mut self, entity: ScriptEntity) -> Option<C> {
        let slot = self.entities.slot_of(entity)?;
        self.column_mut::<C>()?
            .values
            .remove(slot)
            .map(|(_, val)| val)
    }

    // -------------------------------------------------------------------------
    // ECS-Style Queries
    // -------------------------------------------------------------------------

    /// Runs a read-only typed ECS query over [`ScriptWorld`].
    ///
    /// Automatically drives iteration from the smallest required dense column and joins
    /// remaining components in O(1).
    ///
    /// ```ignore
    /// for (entity, tf, vel) in world.query::<(ScriptEntity, &ScriptTransform, &Velocity)>() {
    ///     ...
    /// }
    /// ```
    #[must_use]
    pub fn query<Q: ReadOnlyWorldQuery>(&self) -> QueryIter<'_, Q> {
        // SAFETY: `ReadOnlyWorldQuery` performs only shared reads.
        unsafe { QueryIter::new(QueryWorldPtr::from_world_ref(self)) }
    }

    /// Runs a read-only typed ECS query filtered by `F` (e.g. `With<C>`, `Without<C>`).
    pub fn query_filtered<Q: ReadOnlyWorldQuery, F: ReadOnlyWorldQuery>(
        &self,
    ) -> impl Iterator<Item = Q::Item<'_>> {
        self.query::<(Q, F)>().map(|(item, _)| item)
    }

    /// Runs a mutable typed ECS query over [`ScriptWorld`].
    ///
    /// Mutable [`ScriptTransform`] terms yield [`crate::Mut<ScriptTransform>`], which
    /// automatically marks the transform dirty on `DerefMut`.
    ///
    /// # Panics
    /// Panics if multiple terms alias the same storage with at least one mutable access
    /// (e.g. `(&mut Velocity, &Velocity)` or `(&mut ScriptTransform, &mut ScriptTransform)`).
    ///
    /// ```ignore
    /// for (mut tf, vel) in world.query_mut::<(&mut ScriptTransform, &Velocity)>() {
    ///     tf.translation.x += vel.x * dt;
    /// }
    /// ```
    #[must_use]
    pub fn query_mut<Q: WorldQuery>(&mut self) -> QueryIter<'_, Q> {
        validate_access::<Q>();
        // SAFETY: `validate_access` verified no aliasing mutable borrows across terms,
        // and `QueryIter` yields each `EntitySlot` at most once.
        unsafe { QueryIter::new(QueryWorldPtr::from_world_mut(self)) }
    }

    /// Runs a mutable typed ECS query filtered by `F` (e.g. `With<C>`, `Without<C>`).
    ///
    /// # Panics
    /// Panics if `Q` and `F` conflict on mutable component access.
    pub fn query_filtered_mut<Q: WorldQuery, F: ReadOnlyWorldQuery>(
        &mut self,
    ) -> impl Iterator<Item = Q::Item<'_>> {
        self.query_mut::<(Q, F)>().map(|(item, _)| item)
    }

    /// Iterates over all `(ScriptEntity, &C)` pairs.
    pub fn iter<C: ScriptComponent>(&self) -> impl Iterator<Item = (ScriptEntity, &C)> {
        self.column::<C>()
            .into_iter()
            .flat_map(|col| col.values.iter())
    }

    /// Iterates over all `(ScriptEntity, &mut C)` pairs.
    pub fn iter_mut<C: ScriptComponent>(&mut self) -> impl Iterator<Item = (ScriptEntity, &mut C)> {
        self.column_mut::<C>()
            .into_iter()
            .flat_map(|col| col.values.iter_mut())
    }

    /// Queries `(ScriptEntity, &A, &B)` across two user [`ScriptComponent`] types.
    pub fn query_2<A: ScriptComponent, B: ScriptComponent>(
        &self,
    ) -> Vec<(ScriptEntity, &A, &B)> {
        self.query::<(ScriptEntity, &A, &B)>().collect()
    }

    /// Runs `f(entity, &mut ScriptTransform, &C)` for every entity that has both a
    /// mirrored [`ScriptTransform`] and user component `C`, automatically marking
    /// modified transforms dirty for Sync-Out.
    pub fn for_each_transform_mut_and<C: ScriptComponent>(
        &mut self,
        mut f: impl FnMut(ScriptEntity, &mut ScriptTransform, &C),
    ) {
        for (entity, mut tf, comp) in self.query_mut::<(ScriptEntity, &mut ScriptTransform, &C)>() {
            let before = *tf;
            f(entity, tf.bypass_change_detection(), comp);
            if *tf != before {
                let _ = &mut *tf;
            }
        }
    }

    /// Runs `f(entity, &mut ScriptTransform, &mut C)` for every entity that has both a
    /// mirrored [`ScriptTransform`] and user component `C`, automatically marking
    /// modified transforms dirty for Sync-Out.
    pub fn for_each_transform_mut_and_mut<C: ScriptComponent>(
        &mut self,
        mut f: impl FnMut(ScriptEntity, &mut ScriptTransform, &mut C),
    ) {
        for (entity, mut tf, comp) in
            self.query_mut::<(ScriptEntity, &mut ScriptTransform, &mut C)>()
        {
            let before = *tf;
            f(entity, tf.bypass_change_detection(), comp);
            if *tf != before {
                let _ = &mut *tf;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Deferred Host Commands & Logging
    // -------------------------------------------------------------------------

    /// Queues spawning a new spatial entity on the host and returns a temporary handle.
    pub fn spawn_empty(
        &mut self,
        name: Option<String>,
        transform: ScriptTransform,
    ) -> ScriptEntity {
        self.spawn_empty_from(None, name, transform)
    }

    /// Queues spawning a new spatial entity attributed to `source_entity` so the host
    /// registers it in the originating scene's isolation layer.
    pub(crate) fn spawn_empty_from(
        &mut self,
        source_entity: Option<ScriptEntity>,
        name: Option<String>,
        transform: ScriptTransform,
    ) -> ScriptEntity {
        let temp_id = ScriptEntity(self.next_temp_entity);
        self.next_temp_entity = self.next_temp_entity.wrapping_add(1);
        let slot = self.entities.get_or_alloc(temp_id);
        self.transforms.insert_clean(slot, temp_id, transform);
        if let Some(ref n) = name {
            self.names.insert(slot, temp_id, n.clone());
        }
        self.commands.push(ScriptCommand::SpawnEmpty {
            temp_id,
            source_entity,
            name,
            transform,
        });
        temp_id
    }

    /// Queues despawning `entity` on the host.
    pub fn despawn(&mut self, entity: ScriptEntity) {
        self.commands.push(ScriptCommand::Despawn { entity });
    }

    pub fn log(&mut self, level: ScriptLogLevel, message: impl Into<String>) {
        self.commands.push(ScriptCommand::Log {
            level,
            message: message.into(),
        });
    }

    pub fn log_info(&mut self, message: impl Into<String>) {
        self.log(ScriptLogLevel::Info, message);
    }

    pub fn log_warn(&mut self, message: impl Into<String>) {
        self.log(ScriptLogLevel::Warn, message);
    }

    pub fn log_error(&mut self, message: impl Into<String>) {
        self.log(ScriptLogLevel::Error, message);
    }

    /// Queues an atomic scene transition to `path` (e.g. `"scenes/level_2.rscene.ron"`).
    ///
    /// Executed by `SceneManager` according to its active transition policy (`FirstWins`).
    pub fn change_scene(&mut self, path: impl Into<String>) {
        self.change_scene_from(None, path);
    }

    pub(crate) fn change_scene_from(
        &mut self,
        source_entity: Option<ScriptEntity>,
        path: impl Into<String>,
    ) {
        self.commands.push(ScriptCommand::ChangeScene {
            source_entity,
            path: path.into(),
        });
    }

    /// Queues reloading the current active scene from its original asset source.
    pub fn reload_scene(&mut self) {
        self.reload_scene_from(None);
    }

    pub(crate) fn reload_scene_from(&mut self, source_entity: Option<ScriptEntity>) {
        self.commands.push(ScriptCommand::ReloadScene { source_entity });
    }

    // -------------------------------------------------------------------------
    // Internal Sync / Snapshot helpers used by ScriptModuleInstance
    // -------------------------------------------------------------------------

    pub(crate) fn set_frame_header(
        &mut self,
        time: ScriptTime,
        input: ScriptInputSnapshot,
        incoming_events: Vec<ScriptEventEnvelope>,
        scene: ScriptSceneState,
    ) {
        self.time = time;
        self.input = input;
        self.incoming_events = incoming_events;
        self.scene = scene;
    }

    pub(crate) fn sync_entity_header(
        &mut self,
        entity: ScriptEntity,
        name: Option<String>,
        transform: Option<ScriptTransform>,
    ) {
        if name.is_none() && transform.is_none() {
            return;
        }
        let slot = self.entities.get_or_alloc(entity);
        if let Some(n) = name {
            self.names.insert(slot, entity, n);
        }
        if let Some(tf) = transform {
            self.transforms.insert_clean(slot, entity, tf);
        }
    }

    pub(crate) fn sync_transform(&mut self, entity: ScriptEntity, transform: ScriptTransform) {
        let slot = self.entities.get_or_alloc(entity);
        self.transforms.insert_clean(slot, entity, transform);
    }

    pub(crate) fn sync_name(&mut self, entity: ScriptEntity, name: String) {
        let slot = self.entities.get_or_alloc(entity);
        self.names.insert(slot, entity, name);
    }

    pub(crate) fn insert_component_from_value(
        &mut self,
        entity: ScriptEntity,
        type_name: &str,
        value: &ScriptValue,
    ) -> Result<bool, ScriptError> {
        let Some(&col_idx) = self.type_name_to_col.get(type_name) else {
            return Ok(false);
        };
        let slot = self.entities.get_or_alloc(entity);
        self.columns[col_idx].insert_from_value(slot, entity, value)?;
        Ok(true)
    }

    pub(crate) fn remove_entity(&mut self, entity: ScriptEntity) {
        let Some(slot) = self.entities.free(entity) else {
            return;
        };
        self.transforms.remove(slot);
        self.names.remove(slot);
        for col in &mut self.columns {
            col.remove_slot(slot);
        }
    }

    pub(crate) fn drain_dirty_transforms(&mut self) -> Vec<(ScriptEntity, ScriptTransform)> {
        self.transforms.drain_dirty()
    }

    pub(crate) fn drain_commands(&mut self) -> Vec<ScriptCommand> {
        std::mem::take(&mut self.commands)
    }

    pub(crate) fn snapshot_components(
        &self,
    ) -> BTreeMap<ScriptEntity, BTreeMap<String, ScriptValue>> {
        let mut out: BTreeMap<ScriptEntity, BTreeMap<String, ScriptValue>> = BTreeMap::new();
        for col in &self.columns {
            let type_name = col.type_name();
            for (entity, val) in col.serialize_all() {
                out.entry(entity)
                    .or_default()
                    .insert(type_name.to_owned(), val);
            }
        }
        out
    }

    pub(crate) fn as_query_world_ptr(&mut self) -> QueryWorldPtr<'_> {
        QueryWorldPtr {
            slot_to_entity: self.entities.slot_to_entity(),
            transforms: &raw mut self.transforms,
            names: &raw const self.names,
            columns_ptr: self.columns.as_mut_ptr(),
            type_id_to_col: &self.type_id_to_col,
        }
    }

    pub(crate) fn as_query_world_ptr_ref(&self) -> QueryWorldPtr<'_> {
        QueryWorldPtr {
            slot_to_entity: self.entities.slot_to_entity(),
            transforms: (&raw const self.transforms).cast_mut(),
            names: &raw const self.names,
            columns_ptr: self.columns.as_ptr().cast_mut(),
            type_id_to_col: &self.type_id_to_col,
        }
    }

    fn get_or_create_column_index<C: ScriptComponent>(&mut self) -> usize {
        let tid = TypeId::of::<C>();
        if let Some(&idx) = self.type_id_to_col.get(&tid) {
            idx
        } else {
            let idx = self.columns.len();
            self.columns
                .push(Box::new(ComponentColumn::<C>::new(std::any::type_name::<C>())));
            self.type_id_to_col.insert(tid, idx);
            idx
        }
    }

    fn column<C: ScriptComponent>(&self) -> Option<&ComponentColumn<C>> {
        let &col_idx = self.type_id_to_col.get(&TypeId::of::<C>())?;
        self.columns[col_idx]
            .as_any()
            .downcast_ref::<ComponentColumn<C>>()
    }

    fn column_mut<C: ScriptComponent>(&mut self) -> Option<&mut ComponentColumn<C>> {
        let &col_idx = self.type_id_to_col.get(&TypeId::of::<C>())?;
        self.columns[col_idx]
            .as_any_mut()
            .downcast_mut::<ComponentColumn<C>>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HasPropertySchema, PropertySchema};

    #[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
    struct Velocity {
        dx: f32,
        dy: f32,
    }

    impl HasPropertySchema for Velocity {
        fn property_schema() -> PropertySchema {
            PropertySchema::default()
        }
    }

    impl ScriptComponent for Velocity {}

    #[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
    struct Health(i32);

    impl HasPropertySchema for Health {
        fn property_schema() -> PropertySchema {
            PropertySchema::default()
        }
    }

    impl ScriptComponent for Health {}

    #[test]
    fn sparse_world_for_each_transform_tracks_only_modified_entities() {
        let mut world = ScriptWorld::new();
        world.register_component::<Velocity>("test::Velocity");

        let e1 = ScriptEntity(1);
        let e2 = ScriptEntity(2);
        let e3 = ScriptEntity(3);

        world.sync_entity_header(e1, Some("mover".into()), Some(ScriptTransform::IDENTITY));
        world.sync_entity_header(e2, Some("still".into()), Some(ScriptTransform::IDENTITY));
        world.sync_entity_header(e3, Some("no_vel".into()), Some(ScriptTransform::IDENTITY));

        world.insert(e1, Velocity { dx: 5.0, dy: 0.0 });
        world.insert(e2, Velocity { dx: 0.0, dy: 0.0 });

        world.for_each_transform_mut_and::<Velocity>(|_entity, tf, vel| {
            tf.translation.x += vel.dx;
            tf.translation.y += vel.dy;
        });

        let dirty = world.drain_dirty_transforms();
        assert_eq!(dirty.len(), 1);
        assert_eq!(dirty[0].0, e1);
        assert_eq!(dirty[0].1.translation.x, 5.0);
        assert!(world.drain_dirty_transforms().is_empty());
    }

    #[test]
    fn sparse_world_remove_entity_and_slot_reuse_stay_isolated() {
        let mut world = ScriptWorld::new();
        world.register_component::<Velocity>("test::Velocity");
        world.register_component::<Health>("test::Health");

        let e1 = ScriptEntity(1);
        let e2 = ScriptEntity(2);

        world.sync_entity_header(e1, Some("first".into()), Some(ScriptTransform::from_xyz(1.0, 0.0, 0.0)));
        world.insert(e1, Velocity { dx: 10.0, dy: 0.0 });
        world.insert(e1, Health(100));

        world.remove_entity(e1);
        assert!(world.transform(e1).is_none());
        assert!(world.name(e1).is_none());
        assert!(world.get::<Velocity>(e1).is_none());
        assert!(world.get::<Health>(e1).is_none());

        // e2 reuses e1's freed slot and must not inherit any stale data.
        world.sync_entity_header(e2, Some("second".into()), Some(ScriptTransform::from_xyz(9.0, 0.0, 0.0)));
        assert_eq!(world.name(e2), Some("second"));
        assert_eq!(world.transform(e2), Some(ScriptTransform::from_xyz(9.0, 0.0, 0.0)));
        assert!(world.get::<Velocity>(e2).is_none());
        assert!(world.get::<Health>(e2).is_none());
    }

    #[test]
    fn sparse_world_query_2_joins_smallest_column_and_handles_temp_entities() {
        let mut world = ScriptWorld::new();
        let temp = world.spawn_empty(Some("temp".into()), ScriptTransform::from_xyz(3.0, 4.0, 0.0));
        world.insert(temp, Velocity { dx: 1.0, dy: 2.0 });
        world.insert(temp, Health(50));

        for i in 10..20 {
            world.insert(ScriptEntity(i), Velocity { dx: i as f32, dy: 0.0 });
        }

        let joined = world.query_2::<Velocity, Health>();
        assert_eq!(joined.len(), 1);
        assert_eq!(joined[0].0, temp);
        assert_eq!(joined[0].1, &Velocity { dx: 1.0, dy: 2.0 });
        assert_eq!(joined[0].2, &Health(50));
        assert_eq!(world.name(temp), Some("temp"));
    }
}

impl ScriptWorld {
    /// Installs (or clears) the native host collision backend for this `ScriptWorld`.
    pub fn set_collision_host(&mut self, host: Option<Arc<dyn ScriptCollisionHost>>) {
        self.collision_host = host;
    }

    fn dispatch_collision(&self, request: ScriptCollisionRequest) -> ScriptCollisionResponse {
        #[cfg(target_arch = "wasm32")]
        {
            crate::collision::wasm_dispatch_collision(request)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(host) = &self.collision_host {
                host.handle_request(request)
            } else {
                ScriptCollisionResponse::Unavailable
            }
        }
    }

    /// Host-backed 2D raycast query.
    #[must_use]
    pub fn raycast_2d(
        &self,
        origin: Vec2,
        dir: Vec2,
        max_dist: f32,
        filter: ScriptQueryFilter,
    ) -> Option<ScriptRayHit2d> {
        match self.dispatch_collision(ScriptCollisionRequest::Raycast2d {
            origin,
            dir,
            max_dist,
            filter,
        }) {
            ScriptCollisionResponse::Raycast2d(hit) => hit,
            _ => None,
        }
    }

    /// Host-backed 3D raycast query.
    #[must_use]
    pub fn raycast_3d(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        filter: ScriptQueryFilter,
    ) -> Option<ScriptRayHit3d> {
        match self.dispatch_collision(ScriptCollisionRequest::Raycast3d {
            origin,
            dir,
            max_dist,
            filter,
        }) {
            ScriptCollisionResponse::Raycast3d(hit) => hit,
            _ => None,
        }
    }

    /// Host-backed 2D swept shape cast query.
    #[must_use]
    pub fn shape_cast_2d(
        &self,
        shape: ScriptShape2d,
        position: Vec2,
        rotation: f32,
        delta: Vec2,
        filter: ScriptQueryFilter,
    ) -> Option<ScriptSweepHit2d> {
        match self.dispatch_collision(ScriptCollisionRequest::ShapeCast2d {
            shape,
            position,
            rotation,
            delta,
            filter,
        }) {
            ScriptCollisionResponse::ShapeCast2d(hit) => hit,
            _ => None,
        }
    }

    /// Host-backed 3D swept shape cast query.
    #[must_use]
    pub fn shape_cast_3d(
        &self,
        shape: ScriptShape3d,
        position: Vec3,
        rotation: Quat,
        delta: Vec3,
        filter: ScriptQueryFilter,
    ) -> Option<ScriptSweepHit3d> {
        match self.dispatch_collision(ScriptCollisionRequest::ShapeCast3d {
            shape,
            position,
            rotation,
            delta,
            filter,
        }) {
            ScriptCollisionResponse::ShapeCast3d(hit) => hit,
            _ => None,
        }
    }

    /// Host-backed 2D AABB overlap query (deterministically sorted by entity).
    #[must_use]
    pub fn overlap_aabb_2d(
        &self,
        min: Vec2,
        max: Vec2,
        filter: ScriptQueryFilter,
    ) -> Vec<ScriptEntity> {
        match self.dispatch_collision(ScriptCollisionRequest::OverlapAabb2d { min, max, filter }) {
            ScriptCollisionResponse::OverlapEntities(list) => list,
            _ => Vec::new(),
        }
    }

    /// Host-backed 3D AABB overlap query (deterministically sorted by entity).
    #[must_use]
    pub fn overlap_aabb_3d(
        &self,
        min: Vec3,
        max: Vec3,
        filter: ScriptQueryFilter,
    ) -> Vec<ScriptEntity> {
        match self.dispatch_collision(ScriptCollisionRequest::OverlapAabb3d { min, max, filter }) {
            ScriptCollisionResponse::OverlapEntities(list) => list,
            _ => Vec::new(),
        }
    }

    /// Host-backed 2D kinematic `move_and_slide`.
    #[must_use]
    pub fn move_and_slide_2d(&self, req: ScriptMoveAndSlide2d) -> Option<ScriptSlideResult2d> {
        match self.dispatch_collision(ScriptCollisionRequest::MoveAndSlide2d(req)) {
            ScriptCollisionResponse::MoveAndSlide2d(res) => Some(res),
            _ => None,
        }
    }

    /// Host-backed 3D kinematic `move_and_slide`.
    #[must_use]
    pub fn move_and_slide_3d(&self, req: ScriptMoveAndSlide3d) -> Option<ScriptSlideResult3d> {
        match self.dispatch_collision(ScriptCollisionRequest::MoveAndSlide3d(req)) {
            ScriptCollisionResponse::MoveAndSlide3d(res) => Some(res),
            _ => None,
        }
    }

    /// Reads a snapshot of `entity`'s attached `Collider2d` from the host collision world.
    #[must_use]
    pub fn collider_2d(&self, entity: ScriptEntity) -> Option<ScriptCollider2d> {
        match self.dispatch_collision(ScriptCollisionRequest::GetCollider2d { entity }) {
            ScriptCollisionResponse::Collider2d(col) => col,
            _ => None,
        }
    }

    /// Reads a snapshot of `entity`'s attached `Collider3d` from the host collision world.
    #[must_use]
    pub fn collider_3d(&self, entity: ScriptEntity) -> Option<ScriptCollider3d> {
        match self.dispatch_collision(ScriptCollisionRequest::GetCollider3d { entity }) {
            ScriptCollisionResponse::Collider3d(col) => col,
            _ => None,
        }
    }

    /// Host-backed 2D swept shape cast using `entity`'s attached `Collider2d` shape and `local_pose`.
    #[must_use]
    pub fn shape_cast_entity_2d(
        &self,
        entity: ScriptEntity,
        position: Vec2,
        rotation: f32,
        delta: Vec2,
        filter: Option<ScriptQueryFilter>,
    ) -> Option<ScriptSweepHit2d> {
        match self.dispatch_collision(ScriptCollisionRequest::ShapeCastEntity2d {
            entity,
            position,
            rotation,
            delta,
            filter,
        }) {
            ScriptCollisionResponse::ShapeCast2d(hit) => hit,
            _ => None,
        }
    }

    /// Host-backed 3D swept shape cast using `entity`'s attached `Collider3d` shape and `local_pose`.
    #[must_use]
    pub fn shape_cast_entity_3d(
        &self,
        entity: ScriptEntity,
        position: Vec3,
        rotation: Quat,
        delta: Vec3,
        filter: Option<ScriptQueryFilter>,
    ) -> Option<ScriptSweepHit3d> {
        match self.dispatch_collision(ScriptCollisionRequest::ShapeCastEntity3d {
            entity,
            position,
            rotation,
            delta,
            filter,
        }) {
            ScriptCollisionResponse::ShapeCast3d(hit) => hit,
            _ => None,
        }
    }

    /// Host-backed 2D swept shape cast query returning explicit validation/host errors.
    pub fn try_shape_cast_2d(
        &self,
        shape: ScriptShape2d,
        position: Vec2,
        rotation: f32,
        delta: Vec2,
        filter: ScriptQueryFilter,
    ) -> Result<Option<ScriptSweepHit2d>, crate::collision::ScriptCollisionError> {
        match self.dispatch_collision(ScriptCollisionRequest::ShapeCast2d {
            shape,
            position,
            rotation,
            delta,
            filter,
        }) {
            ScriptCollisionResponse::ShapeCast2d(hit) => Ok(hit),
            ScriptCollisionResponse::Error(err) => Err(err),
            _ => Err(crate::collision::ScriptCollisionError::Unavailable),
        }
    }

    /// Host-backed 3D swept shape cast query returning explicit validation/host errors.
    pub fn try_shape_cast_3d(
        &self,
        shape: ScriptShape3d,
        position: Vec3,
        rotation: Quat,
        delta: Vec3,
        filter: ScriptQueryFilter,
    ) -> Result<Option<ScriptSweepHit3d>, crate::collision::ScriptCollisionError> {
        match self.dispatch_collision(ScriptCollisionRequest::ShapeCast3d {
            shape,
            position,
            rotation,
            delta,
            filter,
        }) {
            ScriptCollisionResponse::ShapeCast3d(hit) => Ok(hit),
            ScriptCollisionResponse::Error(err) => Err(err),
            _ => Err(crate::collision::ScriptCollisionError::Unavailable),
        }
    }

    /// Host-backed 2D kinematic `move_and_slide` returning explicit validation/host errors.
    pub fn try_move_and_slide_2d(
        &self,
        req: ScriptMoveAndSlide2d,
    ) -> Result<ScriptSlideResult2d, crate::collision::ScriptCollisionError> {
        match self.dispatch_collision(ScriptCollisionRequest::MoveAndSlide2d(req)) {
            ScriptCollisionResponse::MoveAndSlide2d(res) => Ok(res),
            ScriptCollisionResponse::Error(err) => Err(err),
            _ => Err(crate::collision::ScriptCollisionError::Unavailable),
        }
    }

    /// Host-backed 3D kinematic `move_and_slide` returning explicit validation/host errors.
    pub fn try_move_and_slide_3d(
        &self,
        req: ScriptMoveAndSlide3d,
    ) -> Result<ScriptSlideResult3d, crate::collision::ScriptCollisionError> {
        match self.dispatch_collision(ScriptCollisionRequest::MoveAndSlide3d(req)) {
            ScriptCollisionResponse::MoveAndSlide3d(res) => Ok(res),
            ScriptCollisionResponse::Error(err) => Err(err),
            _ => Err(crate::collision::ScriptCollisionError::Unavailable),
        }
    }

    /// Host-backed 2D swept shape cast using `entity`'s attached `Collider2d`, returning explicit errors.
    pub fn try_shape_cast_entity_2d(
        &self,
        entity: ScriptEntity,
        position: Vec2,
        rotation: f32,
        delta: Vec2,
        filter: Option<ScriptQueryFilter>,
    ) -> Result<Option<ScriptSweepHit2d>, crate::collision::ScriptCollisionError> {
        match self.dispatch_collision(ScriptCollisionRequest::ShapeCastEntity2d {
            entity,
            position,
            rotation,
            delta,
            filter,
        }) {
            ScriptCollisionResponse::ShapeCast2d(hit) => Ok(hit),
            ScriptCollisionResponse::Error(err) => Err(err),
            _ => Err(crate::collision::ScriptCollisionError::Unavailable),
        }
    }

    /// Host-backed 3D swept shape cast using `entity`'s attached `Collider3d`, returning explicit errors.
    pub fn try_shape_cast_entity_3d(
        &self,
        entity: ScriptEntity,
        position: Vec3,
        rotation: Quat,
        delta: Vec3,
        filter: Option<ScriptQueryFilter>,
    ) -> Result<Option<ScriptSweepHit3d>, crate::collision::ScriptCollisionError> {
        match self.dispatch_collision(ScriptCollisionRequest::ShapeCastEntity3d {
            entity,
            position,
            rotation,
            delta,
            filter,
        }) {
            ScriptCollisionResponse::ShapeCast3d(hit) => Ok(hit),
            ScriptCollisionResponse::Error(err) => Err(err),
            _ => Err(crate::collision::ScriptCollisionError::Unavailable),
        }
    }

    /// Host-backed 2D kinematic `move_and_slide` using `req.entity`'s attached `Collider2d`,
    /// returning explicit validation/host errors.
    pub fn try_move_and_slide_entity_2d(
        &self,
        req: ScriptEntityMoveAndSlide2d,
    ) -> Result<ScriptSlideResult2d, crate::collision::ScriptCollisionError> {
        match self.dispatch_collision(ScriptCollisionRequest::MoveAndSlideEntity2d(req)) {
            ScriptCollisionResponse::MoveAndSlide2d(res) => Ok(res),
            ScriptCollisionResponse::Error(err) => Err(err),
            _ => Err(crate::collision::ScriptCollisionError::Unavailable),
        }
    }

    /// Host-backed 3D kinematic `move_and_slide` using `req.entity`'s attached `Collider3d`,
    /// returning explicit validation/host errors.
    pub fn try_move_and_slide_entity_3d(
        &self,
        req: ScriptEntityMoveAndSlide3d,
    ) -> Result<ScriptSlideResult3d, crate::collision::ScriptCollisionError> {
        match self.dispatch_collision(ScriptCollisionRequest::MoveAndSlideEntity3d(req)) {
            ScriptCollisionResponse::MoveAndSlide3d(res) => Ok(res),
            ScriptCollisionResponse::Error(err) => Err(err),
            _ => Err(crate::collision::ScriptCollisionError::Unavailable),
        }
    }

    /// Host-backed 2D kinematic `move_and_slide` using `req.entity`'s attached `Collider2d`
    /// shape, `local_pose`, and (when `req.filter` is `None`) collision filter.
    #[must_use]
    pub fn move_and_slide_entity_2d(
        &self,
        req: ScriptEntityMoveAndSlide2d,
    ) -> Option<ScriptSlideResult2d> {
        match self.dispatch_collision(ScriptCollisionRequest::MoveAndSlideEntity2d(req)) {
            ScriptCollisionResponse::MoveAndSlide2d(res) => Some(res),
            _ => None,
        }
    }

    /// Host-backed 3D kinematic `move_and_slide` using `req.entity`'s attached `Collider3d`
    /// shape, `local_pose`, and (when `req.filter` is `None`) collision filter.
    #[must_use]
    pub fn move_and_slide_entity_3d(
        &self,
        req: ScriptEntityMoveAndSlide3d,
    ) -> Option<ScriptSlideResult3d> {
        match self.dispatch_collision(ScriptCollisionRequest::MoveAndSlideEntity3d(req)) {
            ScriptCollisionResponse::MoveAndSlide3d(res) => Some(res),
            _ => None,
        }
    }
}
