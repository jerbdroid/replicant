//! Host-side [`ScriptHost`] ECS resource managing loaded [`ScriptRuntime`] modules,
//! `Entity <-> ScriptEntity` identity mapping, hydration tracking, and script events.

use std::collections::{HashMap, HashSet};

use cerberus::ecs::Entity;
use replicant_script_sdk::{
    ScriptApp, ScriptEntity, ScriptEventEnvelope, ScriptModuleManifest, ScriptValue,
};

use crate::runtime::{ScriptRuntime, StaticRuntime};

/// Cerberus event emitted by scripts via `ctx.emit_event(...)` (or sent from host to scripts).
#[derive(Debug, Clone, PartialEq)]
pub struct ScriptEvent {
    pub channel: String,
    pub payload: ScriptValue,
}

impl From<ScriptEventEnvelope> for ScriptEvent {
    fn from(env: ScriptEventEnvelope) -> Self {
        Self {
            channel: env.channel,
            payload: env.payload,
        }
    }
}

/// ECS resource owning all loaded [`ScriptRuntime`] modules and host-guest entity mappings.
#[derive(Default)]
pub struct ScriptHost {
    runtimes: Vec<Box<dyn ScriptRuntime>>,
    entity_to_script: HashMap<Entity, ScriptEntity>,
    script_to_entity: HashMap<ScriptEntity, Entity>,
    hydrated_entities: HashSet<Entity>,
    next_script_entity: u64,
    /// Events queued for delivery to scripts on the next tick.
    incoming_events: Vec<ScriptEventEnvelope>,
}

impl ScriptHost {
    #[must_use]
    pub fn new() -> Self {
        Self {
            runtimes: Vec::new(),
            entity_to_script: HashMap::new(),
            script_to_entity: HashMap::new(),
            hydrated_entities: HashSet::new(),
            next_script_entity: 1,
            incoming_events: Vec::new(),
        }
    }

    /// Registers an arbitrary [`ScriptRuntime`] backend (e.g. `StaticRuntime` or `WasmRuntime`).
    pub fn add_runtime(&mut self, runtime: Box<dyn ScriptRuntime>) -> &mut Self {
        if let Some(existing) = self
            .runtimes
            .iter_mut()
            .find(|r| r.name() == runtime.name())
        {
            *existing = runtime;
        } else {
            self.runtimes.push(runtime);
        }
        self
    }

    /// Convenience helper to register a Static Native module from its `register` function.
    pub fn add_static_module(
        &mut self,
        name: impl Into<String>,
        register: impl FnOnce(&mut ScriptApp),
    ) -> &mut Self {
        self.add_runtime(Box::new(StaticRuntime::new(name, register)))
    }

    /// Returns `true` if no script runtimes are loaded.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.runtimes.is_empty()
    }

    /// Iterates over all loaded runtimes.
    pub fn runtimes(&self) -> &[Box<dyn ScriptRuntime>] {
        &self.runtimes
    }

    /// Mutable access to all loaded runtimes.
    pub fn runtimes_mut(&mut self) -> &mut [Box<dyn ScriptRuntime>] {
        &mut self.runtimes
    }

    /// Returns manifests of all loaded script modules (used by `replicant_editor`).
    #[must_use]
    pub fn manifests(&self) -> Vec<(&str, &ScriptModuleManifest)> {
        self.runtimes
            .iter()
            .map(|r| (r.name(), r.manifest()))
            .collect()
    }

    /// Queues an event from host code to be delivered to scripts on the next tick.
    pub fn send_event(&mut self, channel: impl Into<String>, payload: ScriptValue) {
        self.incoming_events.push(ScriptEventEnvelope {
            channel: channel.into(),
            payload,
        });
    }

    /// Drains queued incoming events for delivery during Sync-In.
    pub fn take_incoming_events(&mut self) -> Vec<ScriptEventEnvelope> {
        std::mem::take(&mut self.incoming_events)
    }

    /// Gets or allocates a stable [`ScriptEntity`] handle for a live Cerberus [`Entity`].
    pub fn get_or_assign_entity(&mut self, entity: Entity) -> ScriptEntity {
        if let Some(&se) = self.entity_to_script.get(&entity) {
            return se;
        }
        let se = ScriptEntity(self.next_script_entity);
        self.next_script_entity = self.next_script_entity.wrapping_add(1).max(1);
        self.entity_to_script.insert(entity, se);
        self.script_to_entity.insert(se, entity);
        se
    }

    #[inline]
    #[must_use]
    pub fn resolve_entity(&self, script_entity: ScriptEntity) -> Option<Entity> {
        self.script_to_entity.get(&script_entity).copied()
    }

    #[inline]
    #[must_use]
    pub fn is_hydrated(&self, entity: Entity) -> bool {
        self.hydrated_entities.contains(&entity)
    }

    #[inline]
    pub fn mark_hydrated(&mut self, entity: Entity) {
        self.hydrated_entities.insert(entity);
    }

    /// Marks an entity as needing re-hydration on the next tick (e.g. after Inspector edit).
    #[inline]
    pub fn mark_dirty_hydration(&mut self, entity: Entity) {
        self.hydrated_entities.remove(&entity);
    }

    /// Finds all previously hydrated entities that are no longer present in `active_entities`,
    /// removes them from host tracking, and returns their [`ScriptEntity`] handles so runtimes
    /// can invoke `on_destroy`.
    pub fn prune_inactive(&mut self, active_entities: &HashSet<Entity>) -> Vec<ScriptEntity> {
        let removed: Vec<Entity> = self
            .hydrated_entities
            .iter()
            .copied()
            .filter(|e| !active_entities.contains(e))
            .collect();

        let mut despawned = Vec::with_capacity(removed.len());
        for entity in removed {
            self.hydrated_entities.remove(&entity);
            if let Some(se) = self.entity_to_script.remove(&entity) {
                self.script_to_entity.remove(&se);
                despawned.push(se);
            }
        }
        despawned
    }
}
