//! Guest-side [`ScriptWorld`] providing typed dense storage for user [`ScriptComponent`]s,
//! mirrored engine components (`Transform`, `Name`), ECS query iterators, and deferred commands.

use std::any::{Any, TypeId};
use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::Serialize;

use crate::schema::ScriptComponent;
use crate::types::{
    ScriptCommand, ScriptEntity, ScriptError, ScriptEventEnvelope, ScriptInputSnapshot,
    ScriptLogLevel, ScriptTime, ScriptTransform,
};
use crate::value::{ScriptValue, from_script_value, to_script_value};

/// Type-erased column storing one user-defined [`ScriptComponent`] type per [`ScriptEntity`].
pub(crate) trait DynComponentColumn: Send + Sync {
    fn type_name(&self) -> &'static str;
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn insert_from_value(
        &mut self,
        entity: ScriptEntity,
        value: &ScriptValue,
    ) -> Result<(), ScriptError>;
    fn serialize_entity(&self, entity: ScriptEntity) -> Option<Result<ScriptValue, ScriptError>>;
    fn remove_entity(&mut self, entity: ScriptEntity);
    fn entities(&self) -> Vec<ScriptEntity>;
}

pub(crate) struct ComponentColumn<C: ScriptComponent> {
    type_name: &'static str,
    values: BTreeMap<ScriptEntity, C>,
}

impl<C: ScriptComponent> ComponentColumn<C> {
    pub(crate) fn new(type_name: &'static str) -> Self {
        Self {
            type_name,
            values: BTreeMap::new(),
        }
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
        entity: ScriptEntity,
        value: &ScriptValue,
    ) -> Result<(), ScriptError> {
        let mut merged = to_script_value(&C::default())?;
        if !matches!(value, ScriptValue::Unit) {
            merged.merge_patch(value);
        }
        let parsed: C = from_script_value(&merged)?;
        self.values.insert(entity, parsed);
        Ok(())
    }

    fn serialize_entity(&self, entity: ScriptEntity) -> Option<Result<ScriptValue, ScriptError>> {
        self.values.get(&entity).map(to_script_value)
    }

    fn remove_entity(&mut self, entity: ScriptEntity) {
        self.values.remove(&entity);
    }

    fn entities(&self) -> Vec<ScriptEntity> {
        self.values.keys().copied().collect()
    }
}

/// Guest-side ECS world shared by ECS script systems and [`crate::ScriptBehavior`] contexts.
pub struct ScriptWorld {
    time: ScriptTime,
    input: ScriptInputSnapshot,
    transforms: BTreeMap<ScriptEntity, ScriptTransform>,
    dirty_transforms: BTreeSet<ScriptEntity>,
    names: BTreeMap<ScriptEntity, String>,
    columns: HashMap<TypeId, Box<dyn DynComponentColumn>>,
    type_name_to_id: HashMap<&'static str, TypeId>,
    incoming_events: Vec<ScriptEventEnvelope>,
    commands: Vec<ScriptCommand>,
    next_temp_entity: u64,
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
            transforms: BTreeMap::new(),
            dirty_transforms: BTreeSet::new(),
            names: BTreeMap::new(),
            columns: HashMap::new(),
            type_name_to_id: HashMap::new(),
            incoming_events: Vec::new(),
            commands: Vec::new(),
            // High bit distinguishes temporary guest-spawned handles from host entities.
            next_temp_entity: (1u64 << 63) | 1,
        }
    }

    /// Registers a typed column for user component `C`.
    pub fn register_component<C: ScriptComponent>(&mut self, type_name: &'static str) {
        let tid = TypeId::of::<C>();
        self.columns
            .entry(tid)
            .or_insert_with(|| Box::new(ComponentColumn::<C>::new(type_name)));
        self.type_name_to_id.insert(type_name, tid);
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
        self.transforms.get(&entity).copied()
    }

    /// Updates the entity's mirrored transform and marks it dirty for host Sync-Out.
    #[inline]
    pub fn set_transform(&mut self, entity: ScriptEntity, transform: ScriptTransform) {
        self.transforms.insert(entity, transform);
        self.dirty_transforms.insert(entity);
    }

    #[inline]
    #[must_use]
    pub fn name(&self, entity: ScriptEntity) -> Option<&str> {
        self.names.get(&entity).map(String::as_str)
    }

    // -------------------------------------------------------------------------
    // Typed User ScriptComponents
    // -------------------------------------------------------------------------

    #[must_use]
    pub fn get<C: ScriptComponent>(&self, entity: ScriptEntity) -> Option<&C> {
        self.column::<C>()?.values.get(&entity)
    }

    #[must_use]
    pub fn get_mut<C: ScriptComponent>(&mut self, entity: ScriptEntity) -> Option<&mut C> {
        self.column_mut::<C>()?.values.get_mut(&entity)
    }

    pub fn insert<C: ScriptComponent>(&mut self, entity: ScriptEntity, component: C) {
        if let Some(col) = self.column_mut::<C>() {
            col.values.insert(entity, component);
        } else {
            let tid = TypeId::of::<C>();
            let mut col = ComponentColumn::<C>::new(std::any::type_name::<C>());
            col.values.insert(entity, component);
            self.columns.insert(tid, Box::new(col));
        }
    }

    pub fn remove<C: ScriptComponent>(&mut self, entity: ScriptEntity) -> Option<C> {
        self.column_mut::<C>()?.values.remove(&entity)
    }

    // -------------------------------------------------------------------------
    // ECS-Style Queries
    // -------------------------------------------------------------------------

    /// Iterates over all `(ScriptEntity, &C)` pairs.
    pub fn iter<C: ScriptComponent>(&self) -> impl Iterator<Item = (ScriptEntity, &C)> {
        self.column::<C>()
            .into_iter()
            .flat_map(|col| col.values.iter().map(|(&e, c)| (e, c)))
    }

    /// Iterates over all `(ScriptEntity, &mut C)` pairs.
    pub fn iter_mut<C: ScriptComponent>(&mut self) -> impl Iterator<Item = (ScriptEntity, &mut C)> {
        self.column_mut::<C>()
            .into_iter()
            .flat_map(|col| col.values.iter_mut().map(|(&e, c)| (e, c)))
    }

    /// Queries `(ScriptEntity, &A, &B)` across two user [`ScriptComponent`] types.
    pub fn query_2<A: ScriptComponent, B: ScriptComponent>(
        &self,
    ) -> Vec<(ScriptEntity, &A, &B)> {
        let (Some(col_a), Some(col_b)) = (self.column::<A>(), self.column::<B>()) else {
            return Vec::new();
        };
        col_a
            .values
            .iter()
            .filter_map(|(&e, a)| col_b.values.get(&e).map(|b| (e, a, b)))
            .collect()
    }

    /// Runs `f(entity, &mut ScriptTransform, &C)` for every entity that has both a
    /// mirrored [`ScriptTransform`] and user component `C`, automatically marking
    /// modified transforms dirty for Sync-Out.
    pub fn for_each_transform_mut_and<C: ScriptComponent>(
        &mut self,
        mut f: impl FnMut(ScriptEntity, &mut ScriptTransform, &C),
    ) {
        let Some(col_box) = self.columns.get(&TypeId::of::<C>()) else {
            return;
        };
        let Some(col) = col_box.as_any().downcast_ref::<ComponentColumn<C>>() else {
            return;
        };
        for (&entity, comp) in &col.values {
            if let Some(tf) = self.transforms.get_mut(&entity) {
                let before = *tf;
                f(entity, tf, comp);
                if *tf != before {
                    self.dirty_transforms.insert(entity);
                }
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
        let Some(col_box) = self.columns.get_mut(&TypeId::of::<C>()) else {
            return;
        };
        let Some(col) = col_box.as_any_mut().downcast_mut::<ComponentColumn<C>>() else {
            return;
        };
        for (&entity, comp) in &mut col.values {
            if let Some(tf) = self.transforms.get_mut(&entity) {
                let before = *tf;
                f(entity, tf, comp);
                if *tf != before {
                    self.dirty_transforms.insert(entity);
                }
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
        let temp_id = ScriptEntity(self.next_temp_entity);
        self.next_temp_entity = self.next_temp_entity.wrapping_add(1);
        self.transforms.insert(temp_id, transform);
        if let Some(ref n) = name {
            self.names.insert(temp_id, n.clone());
        }
        self.commands.push(ScriptCommand::SpawnEmpty {
            temp_id,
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

    // -------------------------------------------------------------------------
    // Internal Sync / Snapshot helpers used by ScriptModuleInstance
    // -------------------------------------------------------------------------

    pub(crate) fn set_frame_header(
        &mut self,
        time: ScriptTime,
        input: ScriptInputSnapshot,
        incoming_events: Vec<ScriptEventEnvelope>,
    ) {
        self.time = time;
        self.input = input;
        self.incoming_events = incoming_events;
    }

    pub(crate) fn sync_entity_header(
        &mut self,
        entity: ScriptEntity,
        name: Option<String>,
        transform: Option<ScriptTransform>,
    ) {
        if let Some(n) = name {
            self.names.insert(entity, n);
        }
        if let Some(tf) = transform {
            self.transforms.insert(entity, tf);
        }
    }

    pub(crate) fn insert_component_from_value(
        &mut self,
        entity: ScriptEntity,
        type_name: &str,
        value: &ScriptValue,
    ) -> Result<bool, ScriptError> {
        let Some(&tid) = self.type_name_to_id.get(type_name) else {
            return Ok(false);
        };
        if let Some(col) = self.columns.get_mut(&tid) {
            col.insert_from_value(entity, value)?;
            return Ok(true);
        }
        Ok(false)
    }

    pub(crate) fn remove_entity(&mut self, entity: ScriptEntity) {
        self.transforms.remove(&entity);
        self.dirty_transforms.remove(&entity);
        self.names.remove(&entity);
        for col in self.columns.values_mut() {
            col.remove_entity(entity);
        }
    }

    pub(crate) fn drain_dirty_transforms(&mut self) -> Vec<(ScriptEntity, ScriptTransform)> {
        let dirty = std::mem::take(&mut self.dirty_transforms);
        dirty
            .into_iter()
            .filter_map(|e| self.transforms.get(&e).map(|&tf| (e, tf)))
            .collect()
    }

    pub(crate) fn drain_commands(&mut self) -> Vec<ScriptCommand> {
        std::mem::take(&mut self.commands)
    }

    pub(crate) fn snapshot_components(
        &self,
    ) -> BTreeMap<ScriptEntity, BTreeMap<String, ScriptValue>> {
        let mut out: BTreeMap<ScriptEntity, BTreeMap<String, ScriptValue>> = BTreeMap::new();
        for col in self.columns.values() {
            let type_name = col.type_name();
            for entity in col.entities() {
                if let Some(Ok(val)) = col.serialize_entity(entity) {
                    out.entry(entity)
                        .or_default()
                        .insert(type_name.to_owned(), val);
                }
            }
        }
        out
    }

    fn column<C: ScriptComponent>(&self) -> Option<&ComponentColumn<C>> {
        self.columns
            .get(&TypeId::of::<C>())?
            .as_any()
            .downcast_ref::<ComponentColumn<C>>()
    }

    fn column_mut<C: ScriptComponent>(&mut self) -> Option<&mut ComponentColumn<C>> {
        self.columns
            .get_mut(&TypeId::of::<C>())?
            .as_any_mut()
            .downcast_mut::<ComponentColumn<C>>()
    }
}
