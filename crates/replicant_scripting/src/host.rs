//! Host-side [`ScriptHost`] ECS resource managing loaded [`ScriptRuntime`] modules,
//! `Entity <-> ScriptEntity` identity mapping, hydration tracking, and script events.

use std::collections::{HashMap, HashSet};

use cerberus::ecs::Entity;
use replicant_assets::{AssetId, AssetServer, Handle, LoadState};
use replicant_script_sdk::{
    ScriptApp, ScriptEntity, ScriptError, ScriptEventEnvelope, ScriptModuleManifest,
    ScriptTransform, ScriptValue,
};

use crate::asset::ScriptModuleAsset;
use crate::runtime::{ScriptRuntime, StaticRuntime};
#[cfg(feature = "wasm")]
use crate::wasm_runtime::WasmRuntime;

/// Cerberus event emitted by scripts via `ctx.emit_event(...)` (or sent from host to scripts).
#[derive(Debug, Clone, PartialEq)]
pub struct ScriptEvent {
    pub channel: String,
    pub payload: ScriptValue,
}

/// Cerberus event emitted when a script module is hot-reloaded with migrated entity state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptReloadEvent {
    pub module: String,
    pub restored_entities: usize,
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
pub struct ScriptHost {
    runtimes: Vec<Box<dyn ScriptRuntime>>,
    entity_to_script: HashMap<Entity, ScriptEntity>,
    script_to_entity: HashMap<ScriptEntity, Entity>,
    hydrated_entities: HashSet<Entity>,
    last_synced_transforms: HashMap<Entity, ScriptTransform>,
    last_synced_names: HashMap<Entity, String>,
    next_script_entity: u64,
    /// Events queued for delivery to scripts on the next FixedUpdate tick.
    incoming_events_fixed: Vec<ScriptEventEnvelope>,
    /// Events queued for delivery to scripts on the next Update tick.
    incoming_events_update: Vec<ScriptEventEnvelope>,
    /// Managed `.wasm` module assets queued for instantiation once loaded by `AssetServer`.
    pending_wasm_assets: Vec<Handle<ScriptModuleAsset>>,
    /// Instantiated `.wasm` asset handles keyed by module name (for Phase 3 hot-reload tracking).
    loaded_wasm_assets: HashMap<String, Handle<ScriptModuleAsset>>,
    /// Monotonic counter incremented whenever loaded script runtimes or manifests change.
    revision: u64,
}

impl Default for ScriptHost {
    fn default() -> Self {
        Self::new()
    }
}

impl ScriptHost {
    #[must_use]
    pub fn new() -> Self {
        Self {
            runtimes: Vec::new(),
            entity_to_script: HashMap::new(),
            script_to_entity: HashMap::new(),
            hydrated_entities: HashSet::new(),
            last_synced_transforms: HashMap::new(),
            last_synced_names: HashMap::new(),
            next_script_entity: 1,
            incoming_events_fixed: Vec::new(),
            incoming_events_update: Vec::new(),
            pending_wasm_assets: Vec::new(),
            loaded_wasm_assets: HashMap::new(),
            revision: 0,
        }
    }

    /// Monotonic revision bumped whenever a runtime is added, reloaded, or removed.
    #[inline]
    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Returns `true` if any tracked `.wasm` script module is currently queued, loading,
    /// or decoding on [`AssetServer`].
    #[must_use]
    pub fn has_in_flight_wasm(&self, server: &AssetServer) -> bool {
        if !self.pending_wasm_assets.is_empty() {
            return true;
        }
        self.loaded_wasm_assets.values().any(|handle| {
            matches!(
                server.state(handle.id()),
                Some(LoadState::Queued | LoadState::LoadingIo | LoadState::Decoding)
            )
        })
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
        // Ensure the newly added runtime receives mirrored transforms/names on the next tick.
        self.last_synced_transforms.clear();
        self.last_synced_names.clear();
        self.revision = self.revision.wrapping_add(1);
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

    /// Compiles and registers a WebAssembly `.wasm` (or `.wat`) script module directly from bytes.
    #[cfg(feature = "wasm")]
    pub fn add_wasm_bytes(
        &mut self,
        name: impl Into<String>,
        wasm_bytes: &[u8],
    ) -> Result<&mut Self, ScriptError> {
        let rt = WasmRuntime::from_bytes(name, wasm_bytes)?;
        self.add_runtime(Box::new(rt));
        Ok(self)
    }

    /// Queues a [`Handle<ScriptModuleAsset>`] to be instantiated automatically once `AssetServer`
    /// finishes loading it.
    pub fn track_wasm_asset(&mut self, handle: Handle<ScriptModuleAsset>) -> &mut Self {
        self.pending_wasm_assets.push(handle);
        self
    }

    #[inline]
    pub fn pending_wasm_assets_mut(&mut self) -> &mut Vec<Handle<ScriptModuleAsset>> {
        &mut self.pending_wasm_assets
    }

    pub fn record_loaded_wasm_asset(
        &mut self,
        name: String,
        handle: Handle<ScriptModuleAsset>,
    ) {
        self.loaded_wasm_assets.insert(name, handle);
    }

    /// Returns the registered module name for a loaded [`AssetId<ScriptModuleAsset>`], if tracked.
    #[must_use]
    pub fn loaded_wasm_asset_name(&self, id: AssetId<ScriptModuleAsset>) -> Option<String> {
        self.loaded_wasm_assets
            .iter()
            .find(|(_, handle)| handle.id() == id)
            .map(|(name, _)| name.clone())
    }

    /// Removes and drops all loaded script runtimes, tracked `.wasm` asset handles, and
    /// entity hydration state (e.g. when switching projects in the editor).
    pub fn clear(&mut self) {
        let had_any = !self.runtimes.is_empty()
            || !self.loaded_wasm_assets.is_empty()
            || !self.pending_wasm_assets.is_empty()
            || !self.hydrated_entities.is_empty();
        self.runtimes.clear();
        self.entity_to_script.clear();
        self.script_to_entity.clear();
        self.hydrated_entities.clear();
        self.last_synced_transforms.clear();
        self.last_synced_names.clear();
        self.incoming_events_fixed.clear();
        self.incoming_events_update.clear();
        self.pending_wasm_assets.clear();
        self.loaded_wasm_assets.clear();
        if had_any {
            self.revision = self.revision.wrapping_add(1);
        }
    }

    /// Removes and drops the runtime with exact name `name`, clearing its tracked asset handle
    /// and resetting entity hydration tracking so remaining runtimes stay consistent.
    pub fn remove_runtime(&mut self, name: &str) -> bool {
        let before = self.runtimes.len();
        self.runtimes.retain(|r| r.name() != name);
        let removed_asset = self.loaded_wasm_assets.remove(name).is_some();
        let removed = self.runtimes.len() < before || removed_asset;
        if removed {
            self.hydrated_entities.clear();
            self.last_synced_transforms.clear();
            self.last_synced_names.clear();
            self.revision = self.revision.wrapping_add(1);
        }
        removed
    }

    /// Removes any runtime whose name matches or ends with the normalized asset path `rel_path`
    /// (e.g. `"scripts/game.wasm"` matches `"assets://scripts/game.wasm"`).
    pub fn remove_runtime_by_path(&mut self, rel_path: &str) -> usize {
        let norm = rel_path.replace('\\', "/");
        let suffix = if norm.starts_with('/') {
            norm.clone()
        } else {
            format!("/{norm}")
        };
        let to_remove: Vec<String> = self
            .runtimes
            .iter()
            .map(|r| r.name().to_owned())
            .chain(self.loaded_wasm_assets.keys().cloned())
            .filter(|name| *name == norm || name.ends_with(&suffix))
            .collect();
        let mut count = 0;
        for name in to_remove {
            if self.remove_runtime(&name) {
                count += 1;
            }
        }
        count
    }

    /// Hot-reloads an existing runtime named `name` with `new_runtime`, migrating live entity
    /// component and behavior state from the old runtime into the new one.
    ///
    /// If state snapshotting or restoration fails, the previous runtime remains intact.
    pub fn reload_runtime(
        &mut self,
        name: &str,
        mut new_runtime: Box<dyn ScriptRuntime>,
    ) -> Result<usize, ScriptError> {
        let Some(idx) = self.runtimes.iter().position(|r| r.name() == name) else {
            self.runtimes.push(new_runtime);
            self.revision = self.revision.wrapping_add(1);
            return Ok(0);
        };

        let snapshot = self.runtimes[idx].snapshot_state()?;
        let count = snapshot.len();
        if !snapshot.is_empty() {
            new_runtime.restore_state(&snapshot)?;
        }
        // Swap replaces and drops the old runtime (freeing the old wasmtime::Store completely).
        self.runtimes[idx] = new_runtime;
        // Re-sync mirrored Transform & Name into the freshly instantiated runtime on the next tick.
        self.last_synced_transforms.clear();
        self.last_synced_names.clear();
        self.revision = self.revision.wrapping_add(1);
        Ok(count)
    }

    /// Compiles `wasm_bytes` into a fresh [`WasmRuntime`] and hot-reloads module `name`,
    /// migrating all live guest entity state.
    #[cfg(feature = "wasm")]
    pub fn reload_wasm_bytes(
        &mut self,
        name: &str,
        wasm_bytes: &[u8],
    ) -> Result<usize, ScriptError> {
        let new_rt = WasmRuntime::from_bytes(name, wasm_bytes)?;
        self.reload_runtime(name, Box::new(new_rt))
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

    /// Queues an event from host code to be delivered to scripts on the next FixedUpdate and
    /// Update ticks.
    pub fn send_event(&mut self, channel: impl Into<String>, payload: ScriptValue) {
        let env = ScriptEventEnvelope {
            channel: channel.into(),
            payload,
        };
        self.incoming_events_fixed.push(env.clone());
        self.incoming_events_update.push(env);
    }

    /// Drains queued incoming events for delivery during Sync-In (`is_fixed == true` drains
    /// the FixedUpdate queue; `is_fixed == false` drains the Update queue).
    pub fn take_incoming_events_for(&mut self, is_fixed: bool) -> Vec<ScriptEventEnvelope> {
        if is_fixed {
            std::mem::take(&mut self.incoming_events_fixed)
        } else {
            std::mem::take(&mut self.incoming_events_update)
        }
    }

    /// Drains queued incoming events for Update delivery (backwards-compatible helper).
    pub fn take_incoming_events(&mut self) -> Vec<ScriptEventEnvelope> {
        self.take_incoming_events_for(false)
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
        self.last_synced_transforms.remove(&entity);
        self.last_synced_names.remove(&entity);
    }

    /// Returns `true` if `transform` differs from the last transform synced for `entity`.
    #[inline]
    #[must_use]
    pub fn needs_transform_sync(&self, entity: Entity, transform: ScriptTransform) -> bool {
        self.last_synced_transforms
            .get(&entity)
            .is_none_or(|&prev| prev != transform)
    }

    /// Records `transform` as the latest transform synchronized between host and guest for `entity`.
    #[inline]
    pub fn record_synced_transform(&mut self, entity: Entity, transform: ScriptTransform) {
        self.last_synced_transforms.insert(entity, transform);
    }

    /// Returns `true` if `name` differs from the last name synced for `entity`.
    #[inline]
    #[must_use]
    pub fn needs_name_sync(&self, entity: Entity, name: &str) -> bool {
        self.last_synced_names
            .get(&entity)
            .is_none_or(|prev| prev != name)
    }

    /// Records `name` as the latest name synchronized between host and guest for `entity`.
    #[inline]
    pub fn record_synced_name(&mut self, entity: Entity, name: String) {
        self.last_synced_names.insert(entity, name);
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
            self.last_synced_transforms.remove(&entity);
            self.last_synced_names.remove(&entity);
            if let Some(se) = self.entity_to_script.remove(&entity) {
                self.script_to_entity.remove(&se);
                despawned.push(se);
            }
        }
        despawned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_script_host_assigns_valid_nonzero_script_entities() {
        let mut host = ScriptHost::default();
        let e = Entity::new(0, 0);
        let se = host.get_or_assign_entity(e);
        assert!(se.is_valid(), "first ScriptEntity must not be INVALID (0)");
        assert_eq!(se, ScriptEntity(1));
    }
}

impl ScriptHost {
    /// Looks up the `ScriptEntity` assigned to a host ECS `Entity`, if tracked.
    #[inline]
    #[must_use]
    pub fn script_entity_for(&self, entity: Entity) -> Option<ScriptEntity> {
        self.entity_to_script.get(&entity).copied()
    }

    /// Installs (or clears) the host-backed collision/kinematic backend on all loaded runtimes.
    pub fn set_collision_host(
        &mut self,
        host: Option<std::sync::Arc<dyn replicant_script_sdk::ScriptCollisionHost>>,
    ) {
        for rt in &mut self.runtimes {
            rt.set_collision_host(host.clone());
        }
    }
}
