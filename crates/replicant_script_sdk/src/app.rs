//! Script module registration ([`ScriptApp`]) and executable [`ScriptModuleInstance`].
//!
//! `ScriptModuleInstance` is shared by both Static Native (`StaticRuntime`) and
//! WASM (`WasmRuntime` in Phase 2), guaranteeing identical execution semantics.

use std::collections::{BTreeMap, HashMap};

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::behavior::{ScriptBehavior, ScriptContext};
use crate::schema::{
    HasPropertySchema, ScriptComponent, ScriptComponentDomain, ScriptModuleManifest,
    ScriptTypeKind, ScriptTypeManifest,
};
use crate::types::{
    ScriptBehaviorSync, ScriptEntity, ScriptEntitySnapshot, ScriptError, ScriptFrameInput,
    ScriptFrameOutput,
};
use crate::value::{ScriptValue, from_script_value, to_script_value};
use crate::world::ScriptWorld;

/// Execution stage for ECS-style script systems relative to entity-attached behaviors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScriptStage {
    /// Runs before entity-attached [`ScriptBehavior`] callbacks.
    PreBehavior,
    /// Runs after entity-attached [`ScriptBehavior`] callbacks (default).
    #[default]
    PostBehavior,
}

type ScriptSystemFn = Box<dyn FnMut(&mut ScriptWorld) + Send + Sync>;

trait DynBehaviorInstance: Send + Sync {
    fn on_spawn(&mut self, ctx: &mut ScriptContext<'_>);
    fn on_fixed_update(&mut self, ctx: &mut ScriptContext<'_>, dt: f32);
    fn on_update(&mut self, ctx: &mut ScriptContext<'_>, dt: f32);
    fn on_destroy(&mut self, ctx: &mut ScriptContext<'_>);
    fn serialize_state(&self) -> Result<ScriptValue, ScriptError>;
}

struct TypedBehaviorInstance<B: ScriptBehavior + Serialize> {
    inner: B,
}

impl<B: ScriptBehavior + Serialize> DynBehaviorInstance for TypedBehaviorInstance<B> {
    fn on_spawn(&mut self, ctx: &mut ScriptContext<'_>) {
        self.inner.on_spawn(ctx);
    }

    fn on_fixed_update(&mut self, ctx: &mut ScriptContext<'_>, dt: f32) {
        self.inner.on_fixed_update(ctx, dt);
    }

    fn on_update(&mut self, ctx: &mut ScriptContext<'_>, dt: f32) {
        self.inner.on_update(ctx, dt);
    }

    fn on_destroy(&mut self, ctx: &mut ScriptContext<'_>) {
        self.inner.on_destroy(ctx);
    }

    fn serialize_state(&self) -> Result<ScriptValue, ScriptError> {
        to_script_value(&self.inner)
    }
}

type BehaviorFactoryFn =
    fn(&ScriptValue) -> Result<Box<dyn DynBehaviorInstance>, ScriptError>;

struct LiveBehavior {
    enabled: bool,
    spawned: bool,
    instance: Box<dyn DynBehaviorInstance>,
}

struct BehaviorSlot {
    entity: ScriptEntity,
    entries: Option<Vec<(String, LiveBehavior)>>,
}

/// Builder passed to a script module's `register(app: &mut ScriptApp)` entry point.
#[derive(Default)]
pub struct ScriptApp {
    world: ScriptWorld,
    manifest: ScriptModuleManifest,
    behavior_factories: HashMap<&'static str, BehaviorFactoryFn>,
    fixed_pre_systems: Vec<ScriptSystemFn>,
    fixed_post_systems: Vec<ScriptSystemFn>,
    update_pre_systems: Vec<ScriptSystemFn>,
    update_post_systems: Vec<ScriptSystemFn>,
}

impl ScriptApp {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a user-defined ECS [`ScriptComponent`] under a canonical `type_name`.
    pub fn register_component<C: ScriptComponent>(
        &mut self,
        type_name: &'static str,
    ) -> &mut Self {
        self.world.register_component::<C>(type_name);
        let default_value = to_script_value(&C::default()).unwrap_or(ScriptValue::Unit);
        self.manifest.types.push(ScriptTypeManifest {
            type_name: type_name.to_owned(),
            kind: ScriptTypeKind::Component,
            schema: C::property_schema(),
            default_value,
            allow_multiple: false,
            domain: C::DOMAIN,
        });
        self
    }

    /// Registers an entity-attached [`ScriptBehavior`] under a canonical `type_name`.
    pub fn register_behavior<B>(&mut self, type_name: &'static str) -> &mut Self
    where
        B: ScriptBehavior + HasPropertySchema + Default + Serialize + DeserializeOwned,
    {
        fn factory<B>(value: &ScriptValue) -> Result<Box<dyn DynBehaviorInstance>, ScriptError>
        where
            B: ScriptBehavior + Default + Serialize + DeserializeOwned,
        {
            let mut merged = to_script_value(&B::default())?;
            merged.reconcile_schema(value);
            let inner: B = from_script_value(&merged)?;
            Ok(Box::new(TypedBehaviorInstance { inner }))
        }

        // Wrapper that preserves the canonical registered `type_name` on the instance.
        self.behavior_factories.insert(type_name, factory::<B>);
        let default_value = to_script_value(&B::default()).unwrap_or(ScriptValue::Unit);
        self.manifest.types.push(ScriptTypeManifest {
            type_name: type_name.to_owned(),
            kind: ScriptTypeKind::Behavior,
            schema: B::property_schema(),
            default_value,
            allow_multiple: B::ALLOW_MULTIPLE,
            domain: ScriptComponentDomain::Shared,
        });
        self
    }

    /// Registers an ECS-style fixed-timestep system running in [`ScriptStage::PostBehavior`].
    pub fn add_fixed_system(
        &mut self,
        system: impl FnMut(&mut ScriptWorld) + Send + Sync + 'static,
    ) -> &mut Self {
        self.add_fixed_system_in(ScriptStage::PostBehavior, system)
    }

    /// Registers an ECS-style fixed-timestep system in the specified [`ScriptStage`].
    pub fn add_fixed_system_in(
        &mut self,
        stage: ScriptStage,
        system: impl FnMut(&mut ScriptWorld) + Send + Sync + 'static,
    ) -> &mut Self {
        match stage {
            ScriptStage::PreBehavior => self.fixed_pre_systems.push(Box::new(system)),
            ScriptStage::PostBehavior => self.fixed_post_systems.push(Box::new(system)),
        }
        self
    }

    /// Registers an ECS-style variable-timestep update system running in [`ScriptStage::PostBehavior`].
    pub fn add_update_system(
        &mut self,
        system: impl FnMut(&mut ScriptWorld) + Send + Sync + 'static,
    ) -> &mut Self {
        self.add_update_system_in(ScriptStage::PostBehavior, system)
    }

    /// Registers an ECS-style variable-timestep update system in the specified [`ScriptStage`].
    pub fn add_update_system_in(
        &mut self,
        stage: ScriptStage,
        system: impl FnMut(&mut ScriptWorld) + Send + Sync + 'static,
    ) -> &mut Self {
        match stage {
            ScriptStage::PreBehavior => self.update_pre_systems.push(Box::new(system)),
            ScriptStage::PostBehavior => self.update_post_systems.push(Box::new(system)),
        }
        self
    }

    /// Finalizes this builder into an executable [`ScriptModuleInstance`].
    #[must_use]
    pub fn build(self) -> ScriptModuleInstance {
        ScriptModuleInstance {
            world: self.world,
            manifest: self.manifest,
            behavior_factories: self.behavior_factories,
            behaviors: Vec::new(),
            behavior_index: HashMap::new(),
            has_pending_spawns: false,
            fixed_pre_systems: self.fixed_pre_systems,
            fixed_post_systems: self.fixed_post_systems,
            update_pre_systems: self.update_pre_systems,
            update_post_systems: self.update_post_systems,
        }
    }
}

/// Live executable instance of a registered script module.
pub struct ScriptModuleInstance {
    world: ScriptWorld,
    manifest: ScriptModuleManifest,
    behavior_factories: HashMap<&'static str, BehaviorFactoryFn>,
    behaviors: Vec<BehaviorSlot>,
    behavior_index: HashMap<ScriptEntity, usize>,
    has_pending_spawns: bool,
    fixed_pre_systems: Vec<ScriptSystemFn>,
    fixed_post_systems: Vec<ScriptSystemFn>,
    update_pre_systems: Vec<ScriptSystemFn>,
    update_post_systems: Vec<ScriptSystemFn>,
}

impl ScriptModuleInstance {
    #[inline]
    #[must_use]
    pub fn manifest(&self) -> &ScriptModuleManifest {
        &self.manifest
    }

    #[inline]
    #[must_use]
    pub fn world(&self) -> &ScriptWorld {
        &self.world
    }

    /// Applies batched delta host Sync-In: updates time/input/events, despawns removed entities,
    /// hydrates new/edited entities, and applies changed mirrored transforms/names.
    pub fn sync_in(&mut self, frame: &ScriptFrameInput) -> Result<(), ScriptError> {
        self.world.set_frame_header(
            frame.time,
            frame.input.clone(),
            frame.incoming_events.clone(),
            frame.scene.clone(),
        );

        // 1. Destroy despawned entities (running on_destroy hooks first).
        for &entity in &frame.despawned_entities {
            self.despawn_entity(entity);
        }

        // 2. Hydrate newly simulating or Inspector-edited entities.
        for ent in &frame.hydrated_entities {
            self.world
                .sync_entity_header(ent.entity, ent.name.clone(), ent.transform);

            if let Some(ref comps) = ent.initial_components {
                for (type_name, value) in comps {
                    let _ = self
                        .world
                        .insert_component_from_value(ent.entity, type_name, value)?;
                }
            }

            if let Some(ref behavior_specs) = ent.initial_behaviors {
                let mut live_list = Vec::with_capacity(behavior_specs.len());
                for spec in behavior_specs {
                    if let Some(&factory) = self.behavior_factories.get(spec.type_name.as_str()) {
                        let instance = factory(&spec.properties)?;
                        if spec.enabled {
                            self.has_pending_spawns = true;
                        }
                        live_list.push((
                            spec.type_name.clone(),
                            LiveBehavior {
                                enabled: spec.enabled,
                                spawned: false,
                                instance,
                            },
                        ));
                    }
                }
                if !live_list.is_empty() {
                    self.insert_behaviors(ent.entity, live_list);
                }
            }
        }

        // 3. Apply delta mirrored Transform and Name updates.
        for &(entity, transform) in &frame.transform_updates {
            self.world.sync_transform(entity, transform);
        }
        for (entity, name) in &frame.name_updates {
            self.world.sync_name(*entity, name.clone());
        }

        // 4. Fire `on_spawn` for any newly hydrated behaviors.
        if self.has_pending_spawns {
            self.fire_pending_spawns();
        }
        Ok(())
    }

    fn insert_behaviors(
        &mut self,
        entity: ScriptEntity,
        list: Vec<(String, LiveBehavior)>,
    ) {
        if let Some(&idx) = self.behavior_index.get(&entity) {
            self.behaviors[idx].entries = Some(list);
        } else {
            let idx = self.behaviors.len();
            self.behaviors.push(BehaviorSlot {
                entity,
                entries: Some(list),
            });
            self.behavior_index.insert(entity, idx);
        }
    }

    fn remove_behaviors(&mut self, entity: ScriptEntity) -> Option<Vec<(String, LiveBehavior)>> {
        let idx = self.behavior_index.remove(&entity)?;
        let last_idx = self.behaviors.len() - 1;
        let removed = self.behaviors.swap_remove(idx);
        if idx < last_idx {
            let moved_entity = self.behaviors[idx].entity;
            self.behavior_index.insert(moved_entity, idx);
        }
        removed.entries
    }

    fn fire_pending_spawns(&mut self) {
        self.has_pending_spawns = false;
        let len = self.behaviors.len();
        for i in 0..len {
            let entity = self.behaviors[i].entity;
            let Some(mut list) = self.behaviors[i].entries.take() else {
                continue;
            };
            for (_, entry) in &mut list {
                if entry.enabled && !entry.spawned {
                    entry.spawned = true;
                    let mut ctx = ScriptContext::new(entity, &mut self.world);
                    entry.instance.on_spawn(&mut ctx);
                }
            }
            self.behaviors[i].entries = Some(list);
        }
    }

    fn despawn_entity(&mut self, entity: ScriptEntity) {
        if let Some(mut list) = self.remove_behaviors(entity) {
            for (_, entry) in &mut list {
                if entry.spawned {
                    let mut ctx = ScriptContext::new(entity, &mut self.world);
                    entry.instance.on_destroy(&mut ctx);
                }
            }
        }
        self.world.remove_entity(entity);
    }

    /// Executes one fixed-timestep tick: `PreBehavior` systems -> `on_fixed_update` -> `PostBehavior` systems.
    pub fn step_fixed(&mut self, dt: f32) {
        for sys in &mut self.fixed_pre_systems {
            sys(&mut self.world);
        }

        let len = self.behaviors.len();
        for i in 0..len {
            let entity = self.behaviors[i].entity;
            let Some(mut list) = self.behaviors[i].entries.take() else {
                continue;
            };
            for (_, entry) in &mut list {
                if entry.enabled {
                    if !entry.spawned {
                        entry.spawned = true;
                        let mut ctx = ScriptContext::new(entity, &mut self.world);
                        entry.instance.on_spawn(&mut ctx);
                    }
                    let mut ctx = ScriptContext::new(entity, &mut self.world);
                    entry.instance.on_fixed_update(&mut ctx, dt);
                }
            }
            self.behaviors[i].entries = Some(list);
        }

        for sys in &mut self.fixed_post_systems {
            sys(&mut self.world);
        }
    }

    /// Executes one variable-timestep tick: `PreBehavior` systems -> `on_update` -> `PostBehavior` systems.
    pub fn step_update(&mut self, dt: f32) {
        for sys in &mut self.update_pre_systems {
            sys(&mut self.world);
        }

        let len = self.behaviors.len();
        for i in 0..len {
            let entity = self.behaviors[i].entity;
            let Some(mut list) = self.behaviors[i].entries.take() else {
                continue;
            };
            for (_, entry) in &mut list {
                if entry.enabled {
                    if !entry.spawned {
                        entry.spawned = true;
                        let mut ctx = ScriptContext::new(entity, &mut self.world);
                        entry.instance.on_spawn(&mut ctx);
                    }
                    let mut ctx = ScriptContext::new(entity, &mut self.world);
                    entry.instance.on_update(&mut ctx, dt);
                }
            }
            self.behaviors[i].entries = Some(list);
        }

        for sys in &mut self.update_post_systems {
            sys(&mut self.world);
        }
    }

    /// Drains mutated transforms and deferred commands for host Sync-Out.
    pub fn sync_out(&mut self) -> ScriptFrameOutput {
        ScriptFrameOutput {
            dirty_transforms: self.world.drain_dirty_transforms(),
            commands: self.world.drain_commands(),
        }
    }

    /// Captures all live user ECS components and behavior states for hot-reload migration.
    #[must_use]
    pub fn snapshot_state(&self) -> BTreeMap<ScriptEntity, ScriptEntitySnapshot> {
        let mut out: BTreeMap<ScriptEntity, ScriptEntitySnapshot> = BTreeMap::new();

        for (entity, comps) in self.world.snapshot_components() {
            out.entry(entity).or_default().components = comps;
        }

        for slot in &self.behaviors {
            let Some(ref list) = slot.entries else {
                continue;
            };
            let entry = out.entry(slot.entity).or_default();
            for (type_name, live) in list {
                if let Ok(props) = live.instance.serialize_state() {
                    entry.behaviors.push(ScriptBehaviorSync {
                        type_name: type_name.clone(),
                        enabled: live.enabled,
                        properties: props,
                    });
                }
            }
        }

        out
    }

    /// Restores serialized component and behavior state into this instance (merging defaults).
    pub fn restore_state(
        &mut self,
        snapshot: &BTreeMap<ScriptEntity, ScriptEntitySnapshot>,
    ) -> Result<(), ScriptError> {
        for (&entity, snap) in snapshot {
            for (type_name, val) in &snap.components {
                let _ = self
                    .world
                    .insert_component_from_value(entity, type_name, val)?;
            }
            let mut live_list = Vec::new();
            for spec in &snap.behaviors {
                if let Some(&factory) = self.behavior_factories.get(spec.type_name.as_str()) {
                    let instance = factory(&spec.properties)?;
                    live_list.push((
                        spec.type_name.clone(),
                        LiveBehavior {
                            enabled: spec.enabled,
                            // Preserve spawned state across hot-reload so on_spawn does not re-fire.
                            spawned: true,
                            instance,
                        },
                    ));
                }
            }
            if !live_list.is_empty() {
                self.insert_behaviors(entity, live_list);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PropertySchema, ScriptBehaviorSync, ScriptComponent, ScriptEntitySyncIn};

    #[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
    struct TestBehavior {
        speed: f32,
    }

    impl HasPropertySchema for TestBehavior {
        fn property_schema() -> PropertySchema {
            PropertySchema::default()
        }
    }

    impl ScriptBehavior for TestBehavior {}

    #[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
    struct TestComp {
        hp: i32,
    }

    impl HasPropertySchema for TestComp {
        fn property_schema() -> PropertySchema {
            PropertySchema::default()
        }
    }

    impl ScriptComponent for TestComp {}

    #[test]
    fn unit_value_hydrates_behavior_and_component_with_defaults() {
        let mut app = ScriptApp::new();
        app.register_behavior::<TestBehavior>("game::TestBehavior");
        app.register_component::<TestComp>("game::TestComp");
        let mut instance = app.build();

        let entity = ScriptEntity(1);
        let mut components = BTreeMap::new();
        components.insert("game::TestComp".into(), ScriptValue::Unit);
        let frame = ScriptFrameInput {
            hydrated_entities: vec![ScriptEntitySyncIn {
                entity,
                name: Some("hero".into()),
                transform: None,
                initial_components: Some(components),
                initial_behaviors: Some(vec![ScriptBehaviorSync {
                    type_name: "game::TestBehavior".into(),
                    enabled: true,
                    properties: ScriptValue::Unit,
                }]),
            }],
            ..Default::default()
        };

        instance
            .sync_in(&frame)
            .expect("unit values should hydrate using defaults");
        assert!(instance.behavior_index.contains_key(&entity));
        assert!(instance.world.get::<TestComp>(entity).is_some());
    }

    #[test]
    fn derive_script_component_domain_attribute_propagates_to_manifest() {
        #[derive(Debug, Default, serde::Serialize, serde::Deserialize, crate::DeriveScriptComponent)]
        struct DefaultSharedComp {
            value: f32,
        }

        #[derive(Debug, Default, serde::Serialize, serde::Deserialize, crate::DeriveScriptComponent)]
        #[script(domain = "2d")]
        struct Only2dComp {
            layer: i32,
        }

        #[derive(Debug, Default, serde::Serialize, serde::Deserialize, crate::DeriveScriptComponent)]
        #[script(domain = "3d")]
        struct Only3dComp {
            lod: u32,
        }

        let mut app = ScriptApp::new();
        app.register_component::<DefaultSharedComp>("game::DefaultSharedComp");
        app.register_component::<Only2dComp>("game::Only2dComp");
        app.register_component::<Only3dComp>("game::Only3dComp");
        let instance = app.build();

        assert_eq!(
            instance
                .manifest()
                .find("game::DefaultSharedComp")
                .unwrap()
                .domain,
            ScriptComponentDomain::Shared
        );
        assert_eq!(
            instance.manifest().find("game::Only2dComp").unwrap().domain,
            ScriptComponentDomain::Only2D
        );
        assert_eq!(
            instance.manifest().find("game::Only3dComp").unwrap().domain,
            ScriptComponentDomain::Only3D
        );
    }
}

impl ScriptModuleInstance {
    /// Installs (or clears) the host collision backend on the underlying `ScriptWorld`.
    pub fn set_collision_host(
        &mut self,
        host: Option<std::sync::Arc<dyn crate::collision::ScriptCollisionHost>>,
    ) {
        self.world.set_collision_host(host);
    }
}
