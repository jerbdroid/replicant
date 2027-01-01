//! Engine bridge plugin ([`ScriptPlugin`]) connecting [`ScriptHost`] to Replicant's
//! Cerberus ECS, `SceneSimulating` isolation, `ActionMap`/`InputState`, `Time`/`FixedTime`,
//! `Console`, and `ScheduleLabel::{FixedUpdate, Update}`.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Mutex;

use cerberus::ecs::{Entity, World};
use cerberus::events::{EventReader, Events};
use cerberus::scheduler::{Res, ResMut};
use replicant_app::{
    App, FixedTime, FixedUpdateSet, IntoSystemConfigs, Plugin, PostUpdateSet, PreUpdateSet,
    ScheduleLabel, Time, UpdateSet,
};
#[cfg(feature = "wasm-scripting")]
use replicant_assets::{AssetEvent, AssetId, AssetPath, AssetServer, LoadState};
use replicant_platform::{ActionMap, InputState};
use replicant_script_sdk::{
    AUDIO_COMMAND_CHANNEL, SCENE_EVENT_TRANSITION_CANCELLED, SCENE_EVENT_TRANSITION_COMPLETED,
    SCENE_EVENT_TRANSITION_FAILED, SCENE_EVENT_TRANSITION_STARTED, SVG_ANIM_COMMAND_CHANNEL,
    ScriptAudioCommand, ScriptSceneState, ScriptSceneTransition, ScriptSceneTransitionEvent,
    ScriptSceneTransitionStatus, ScriptSvgAnimCommand, from_script_value, to_script_value,
};
use replicant_scripting::{
    ScriptApp, ScriptBehaviorSync, ScriptCommand, ScriptData, ScriptEntity, ScriptEntityHydrate,
    ScriptEvent, ScriptFrameInput, ScriptFrameOutput, ScriptHost, ScriptInputSnapshot,
    ScriptLogLevel, ScriptReloadEvent, ScriptRuntime, ScriptTime, ScriptTransform, StaticRuntime,
};
#[cfg(any(feature = "wasm-scripting", test))]
use replicant_scripting::ScriptValue;
#[cfg(feature = "wasm-scripting")]
use replicant_scripting::{ScriptModuleAsset, ScriptModuleAssetLoader, WasmRuntime};

use crate::audio::apply_script_audio_command;
use crate::console::{Console, ConsoleLevel};
use crate::scene::{
    ActivePlaySession, Name, SceneError, SceneEvent, SceneId, SceneLoadOptions, SceneManager,
    SceneMember, SceneSimulating, SceneTransitionState, SceneVisible, Transform, UnknownTypePolicy,
    apply_script_svg_anim_command, entity_is_simulating, spawn_spatial,
};

/// Provenance context resolved on the host when executing a deferred [`ScriptCommand`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptCommandContext {
    pub runtime_name: String,
    pub source_scene: Option<SceneId>,
    pub session_tag: Option<u64>,
}

type PendingModuleFactory = Box<dyn FnOnce(&mut ScriptHost) + Send>;

/// Registers [`ScriptHost`], [`ScriptEvent`], and the fixed/update script dispatch systems
/// into Replicant's schedules.
#[derive(Default)]
pub struct ScriptPlugin {
    pending_modules: Mutex<Vec<PendingModuleFactory>>,
}

impl ScriptPlugin {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a Static Native script module to be installed when the plugin builds.
    #[must_use]
    pub fn with_static_module(
        self,
        name: impl Into<String>,
        register: impl FnOnce(&mut ScriptApp) + Send + 'static,
    ) -> Self {
        let name = name.into();
        if let Ok(mut list) = self.pending_modules.lock() {
            list.push(Box::new(move |host| {
                host.add_runtime(Box::new(StaticRuntime::new(name, register)));
            }));
        }
        self
    }

    /// Registers a pre-built [`ScriptRuntime`] (e.g. `StaticRuntime` or `WasmRuntime`).
    #[must_use]
    pub fn with_runtime(self, runtime: Box<dyn ScriptRuntime>) -> Self {
        if let Ok(mut list) = self.pending_modules.lock() {
            list.push(Box::new(move |host| {
                host.add_runtime(runtime);
            }));
        }
        self
    }

    /// Registers a `.wasm` (or `.wat`) script module directly from raw bytes.
    #[cfg(feature = "wasm-scripting")]
    #[must_use]
    pub fn with_wasm_bytes(
        self,
        name: impl Into<String>,
        wasm_bytes: impl Into<Vec<u8>>,
    ) -> Self {
        let name = name.into();
        let bytes = wasm_bytes.into();
        if let Ok(mut list) = self.pending_modules.lock() {
            list.push(Box::new(move |host| {
                if let Err(err) = host.add_wasm_bytes(&name, &bytes) {
                    log::error!("[script] failed to load wasm module '{name}': {err}");
                }
            }));
        }
        self
    }
}

impl Plugin for ScriptPlugin {
    fn build(&self, app: &mut App) {
        app.add_event::<ScriptEvent>()
            .add_event::<ScriptReloadEvent>()
            .init_resource::<ScriptHost>()
            .init_resource::<ActivePlaySession>()
            .init_resource::<FixedScriptInputBuffer>();

        #[cfg(feature = "wasm-scripting")]
        if let Some(server) = app.world_mut().resource_mut::<AssetServer>() {
            server.register_loader(ScriptModuleAssetLoader::new());
        }

        if let Ok(mut pending) = self.pending_modules.lock()
            && let Some(host) = app.world_mut().resource_mut::<ScriptHost>()
        {
            for install in pending.drain(..) {
                install(host);
            }
        }

        app.add_systems(
            ScheduleLabel::PreUpdate,
            latch_script_fixed_input_system.after(PreUpdateSet::Input),
        )
        .add_systems(
            ScheduleLabel::FixedUpdate,
            script_fixed_update_system.in_set(FixedUpdateSet::Simulation),
        )
        .add_systems(
            ScheduleLabel::Update,
            script_update_system.in_set(UpdateSet::Gameplay),
        )
        .add_systems(
            ScheduleLabel::PostUpdate,
            script_bridge_scene_events_system.after(PostUpdateSet::SceneSpawn),
        );

        #[cfg(feature = "wasm-scripting")]
        app.add_systems(
            ScheduleLabel::PostUpdate,
            (script_asset_instantiate_system, script_hot_reload_system)
                .chain()
                .after(PostUpdateSet::AssetCommit),
        );
    }

    fn finish(&self, app: &mut App) -> Result<(), replicant_app::AppError> {
        if let Some(manager) = app.world_mut().resource_mut::<SceneManager>() {
            manager.set_teardown_barrier_enabled(true);
        }
        Ok(())
    }
}

/// Polls [`ScriptHost::pending_wasm_assets_mut`] after [`PostUpdateSet::AssetCommit`] and
/// instantiates any newly loaded [`ScriptModuleAsset`] into a [`WasmRuntime`].
#[cfg(feature = "wasm-scripting")]
pub fn script_asset_instantiate_system(world: &mut World) {
    let Some(mut host) = world.remove_resource::<ScriptHost>() else {
        return;
    };
    if host.pending_wasm_assets_mut().is_empty() {
        world.insert_resource(host);
        return;
    }

    let pending = std::mem::take(host.pending_wasm_assets_mut());
    let mut still_pending = Vec::new();
    let mut errors: Vec<String> = Vec::new();

    let mut instantiated = false;
    for handle in pending {
        let maybe_asset = world
            .resource::<AssetServer>()
            .and_then(|server| server.get(handle.id()).cloned());

        match maybe_asset {
            Some(asset) => {
                let name = asset.path.to_string();
                match WasmRuntime::from_module(&name, &asset.engine, &asset.compiled_module) {
                    Ok(rt) => {
                        host.add_runtime(Box::new(rt));
                        host.record_loaded_wasm_asset(name, handle);
                        instantiated = true;
                    }
                    Err(err) => {
                        errors.push(format!("failed to instantiate '{name}': {err}"));
                    }
                }
            }
            None => {
                still_pending.push(handle);
            }
        }
    }

    *host.pending_wasm_assets_mut() = still_pending;
    if instantiated {
        sync_script_data_defaults(world, &host);
    }
    world.insert_resource(host);

    for msg in errors {
        log_script_message(world, ScriptLogLevel::Error, msg);
    }
}

/// Polls [`AssetEvent::Modified`] for [`ScriptModuleAsset`] after [`PostUpdateSet::AssetCommit`],
/// hot-reloading matching [`WasmRuntime`] modules in [`ScriptHost`] while preserving live guest
/// entity state and emitting [`ScriptReloadEvent`].
#[cfg(feature = "wasm-scripting")]
pub fn script_hot_reload_system(world: &mut World) {
    let Some(mut server) = world.remove_resource::<AssetServer>() else {
        return;
    };

    let modified_ids: HashSet<AssetId<ScriptModuleAsset>> = server
        .drain_events::<ScriptModuleAsset>()
        .into_iter()
        .filter_map(|ev| match ev {
            AssetEvent::Modified { id, .. } => Some(id),
            _ => None,
        })
        .collect();

    if modified_ids.is_empty() {
        world.insert_resource(server);
        return;
    }

    let Some(mut host) = world.remove_resource::<ScriptHost>() else {
        world.insert_resource(server);
        return;
    };

    let mut reloaded: Vec<ScriptReloadEvent> = Vec::new();
    let mut errors: Vec<String> = Vec::new();

    for id in modified_ids {
        let Some(name) = host.loaded_wasm_asset_name(id) else {
            continue;
        };
        let Some(asset) = server.get(id) else {
            continue;
        };
        let reload_res = WasmRuntime::from_module(&name, &asset.engine, &asset.compiled_module)
            .and_then(|rt| host.reload_runtime(&name, Box::new(rt)));
        match reload_res {
            Ok(restored_entities) => {
                reloaded.push(ScriptReloadEvent {
                    module: name,
                    restored_entities,
                });
            }
            Err(err) => {
                errors.push(format!("hot-reload failed for '{name}': {err}"));
            }
        }
    }

    if !reloaded.is_empty() {
        sync_script_data_defaults(world, &host);
    }
    world.insert_resource(host);
    world.insert_resource(server);

    for ev in reloaded {
        log_script_message(
            world,
            ScriptLogLevel::Info,
            format!(
                "hot-reloaded '{}' (migrated {} entities)",
                ev.module, ev.restored_entities
            ),
        );
        if let Some(events) = world.resource_mut::<Events<ScriptReloadEvent>>() {
            events.send(ev);
        }
    }

    for msg in errors {
        log_script_message(world, ScriptLogLevel::Error, msg);
    }
}

/// Reconciles existing [`ScriptData`] components and behaviors against the latest manifest
/// defaults (adding newly introduced fields, removing deleted fields, and preserving
/// already-edited field values with compatible types).
#[cfg(any(feature = "wasm-scripting", test))]
fn sync_script_data_defaults(world: &mut World, host: &ScriptHost) {
    let mut defaults: HashMap<String, ScriptValue> = HashMap::new();
    for (_, manifest) in host.manifests() {
        for entry in &manifest.types {
            defaults.insert(entry.type_name.clone(), entry.default_value.clone());
        }
    }
    if defaults.is_empty() {
        return;
    }

    let entities: Vec<Entity> = world
        .combos()
        .iter()
        .filter(|combo| !combo.entities.is_empty() && world.combo_has::<ScriptData>(combo.combo_id))
        .flat_map(|combo| combo.entities.iter().copied())
        .collect();

    for entity in entities {
        let Some(data) = world.get_mut::<ScriptData>(entity) else {
            continue;
        };
        for beh in &mut data.behaviors {
            if let Some(default_val) = defaults.get(&beh.type_name) {
                let mut reconciled = default_val.clone();
                reconciled.reconcile_schema(&beh.properties);
                if reconciled != beh.properties {
                    beh.properties = reconciled;
                }
            }
        }
        for (type_name, val) in &mut data.components {
            if let Some(default_val) = defaults.get(type_name) {
                let mut reconciled = default_val.clone();
                reconciled.reconcile_schema(val);
                if reconciled != *val {
                    *val = reconciled;
                }
            }
        }
    }
}

/// Helper to load (or force-reload if already cached) a `.wasm` script module via [`AssetServer`]
/// and queue it on [`ScriptHost`].
#[cfg(feature = "wasm-scripting")]
pub fn load_wasm_script_asset(world: &mut World, path: impl Into<AssetPath>) -> Option<()> {
    let asset_path = path.into();
    let (handle, is_cached) = {
        let server = world.resource_mut::<AssetServer>()?;
        let handle = server.load::<ScriptModuleAsset>(asset_path);
        let is_cached = server.get(handle.id()).is_some();
        let is_failed = matches!(server.state(handle.id()), Some(LoadState::Failed(_)));
        if is_cached || is_failed {
            server.reload(handle.id());
        }
        (handle, is_cached)
    };
    let host = world.resource_mut::<ScriptHost>()?;
    if !is_cached || host.loaded_wasm_asset_name(handle.id()).is_none() {
        host.track_wasm_asset(handle);
    }
    Some(())
}

#[inline]
fn to_script_transform(tf: Transform) -> ScriptTransform {
    ScriptTransform {
        translation: tf.translation,
        rotation: tf.rotation,
        scale: tf.scale,
    }
}

#[inline]
fn from_script_transform(tf: ScriptTransform) -> Transform {
    Transform {
        translation: tf.translation,
        rotation: tf.rotation,
        scale: tf.scale,
    }
}

fn snapshot_time(world: &World) -> ScriptTime {
    let time = world.resource::<Time>();
    let fixed = world.resource::<FixedTime>();
    ScriptTime {
        delta_seconds: time.map_or(0.0, Time::delta_secs),
        elapsed_seconds: time.map_or(0.0, Time::elapsed_secs_f64),
        fixed_delta_seconds: fixed.map_or(1.0 / 60.0, |f| f.timestep().as_secs_f32()),
        frame_count: time.map_or(0, Time::frame_count),
        paused: time.is_some_and(Time::is_paused),
    }
}

/// Accumulates edge-triggered action inputs (`just_pressed` / `just_released`) across render
/// frames so `FixedUpdate` scripts never miss button presses when rendering faster than the
/// fixed timestep (e.g., high-FPS / uncapped games vs 60 Hz `FixedUpdate`), and never double-fire
/// when multiple `FixedUpdate` steps run in a single render frame.
#[derive(Debug, Default)]
struct FixedScriptInputBuffer {
    just_pressed: BTreeSet<String>,
    just_released: BTreeSet<String>,
    last_latched_frame: Option<u64>,
}

fn latch_fixed_edges_from_world(world: &mut World) {
    let frame_count = world.resource::<Time>().map_or(0, Time::frame_count);
    let paused = world.resource::<Time>().is_some_and(Time::is_paused);

    if paused {
        if let Some(buf) = world.resource_mut::<FixedScriptInputBuffer>() {
            buf.just_pressed.clear();
            buf.just_released.clear();
            buf.last_latched_frame = Some(frame_count);
        }
        return;
    }

    let mut pressed = Vec::new();
    let mut released = Vec::new();
    if let (Some(input), Some(actions)) = (
        world.resource::<InputState>(),
        world.resource::<ActionMap>(),
    ) {
        for name in actions.action_names() {
            if actions.is_action_just_pressed(name, input) {
                pressed.push(name.to_owned());
            }
            if actions.is_action_just_released(name, input) {
                released.push(name.to_owned());
            }
        }
    }

    if let Some(buf) = world.resource_mut::<FixedScriptInputBuffer>() {
        buf.just_pressed.extend(pressed);
        buf.just_released.extend(released);
        buf.last_latched_frame = Some(frame_count);
    }
}

/// Exclusive system registered in `PreUpdate` (after `PreUpdateSet::Input`) that latches
/// per-frame `just_pressed` / `just_released` action edges for the next `FixedUpdate` tick.
pub fn latch_script_fixed_input_system(world: &mut World) {
    latch_fixed_edges_from_world(world);
}

fn take_fixed_edges(world: &mut World) -> Option<(BTreeSet<String>, BTreeSet<String>)> {
    if !world.contains_resource::<FixedScriptInputBuffer>() {
        return None;
    }
    let frame_count = world.resource::<Time>().map_or(0, Time::frame_count);
    let already_latched = world
        .resource::<FixedScriptInputBuffer>()
        .is_some_and(|b| b.last_latched_frame == Some(frame_count));
    if !already_latched {
        latch_fixed_edges_from_world(world);
    }
    world.resource_mut::<FixedScriptInputBuffer>().map(|buf| {
        (
            std::mem::take(&mut buf.just_pressed),
            std::mem::take(&mut buf.just_released),
        )
    })
}

fn snapshot_input(
    world: &World,
    fixed_edges: Option<(BTreeSet<String>, BTreeSet<String>)>,
) -> ScriptInputSnapshot {
    let mut snap = ScriptInputSnapshot::default();
    let Some(input) = world.resource::<InputState>() else {
        return snap;
    };
    snap.cursor_logical = input.cursor_logical();
    if let Some(actions) = world.resource::<ActionMap>() {
        for name in actions.action_names() {
            if actions.is_action_down(name, input) {
                snap.actions_down.insert(name.to_owned());
            }
            if fixed_edges.is_none() {
                if actions.is_action_just_pressed(name, input) {
                    snap.actions_just_pressed.insert(name.to_owned());
                }
                if actions.is_action_just_released(name, input) {
                    snap.actions_just_released.insert(name.to_owned());
                }
            }
        }
        for axis in actions.axis_1d_names() {
            let v = actions.axis_1d(axis, input);
            if v != 0.0 {
                snap.axes_1d.insert(axis.to_owned(), v);
            }
        }
        for axis in actions.axis_2d_names() {
            let v = actions.axis_2d(axis, input);
            if v != [0.0, 0.0] {
                snap.axes_2d.insert(axis.to_owned(), v);
            }
        }
    }
    if let Some((just_pressed, just_released)) = fixed_edges {
        snap.actions_just_pressed = just_pressed;
        snap.actions_just_released = just_released;
    }
    snap
}

fn snapshot_scene_state(world: &World) -> ScriptSceneState {
    let Some(manager) = world.resource::<SceneManager>() else {
        return ScriptSceneState::default();
    };
    let (active_name, active_path) = manager
        .active_scene()
        .and_then(|id| manager.context(id))
        .map_or((None, None), |ctx| {
            (
                Some(ctx.name.clone()),
                ctx.source_path.as_ref().map(ToString::to_string),
            )
        });
    let transition = match manager.transition_state() {
        SceneTransitionState::Idle => None,
        SceneTransitionState::Loading {
            request_id,
            target_path,
            ..
        } => Some(ScriptSceneTransition {
            request_id: request_id.0,
            target_path: target_path.to_string(),
            status: ScriptSceneTransitionStatus::Loading,
        }),
        SceneTransitionState::TearingDown {
            request_id,
            target_path,
            ..
        } => Some(ScriptSceneTransition {
            request_id: request_id.0,
            target_path: target_path.to_string(),
            status: ScriptSceneTransitionStatus::TearingDown,
        }),
    };
    ScriptSceneState {
        active_name,
        active_path,
        transition,
    }
}

#[cfg(test)]
fn build_frame_input(world: &World, host: &mut ScriptHost, is_fixed: bool) -> ScriptFrameInput {
    build_frame_input_with_edges(world, host, is_fixed, None)
}

fn build_frame_input_with_edges(
    world: &World,
    host: &mut ScriptHost,
    is_fixed: bool,
    fixed_edges: Option<(BTreeSet<String>, BTreeSet<String>)>,
) -> ScriptFrameInput {
    let time = snapshot_time(world);
    let input = snapshot_input(world, fixed_edges);
    let scene = snapshot_scene_state(world);
    let incoming_events = host.take_incoming_events_for(is_fixed);

    // Collect only simulating entities in archetypes that contain `ScriptData`.
    let mut active_entities = HashSet::new();
    let mut hydrated_entities = Vec::new();
    let mut transform_updates = Vec::new();
    let mut name_updates = Vec::new();

    for combo in world.combos() {
        if combo.entities.is_empty() || !world.combo_has::<ScriptData>(combo.combo_id) {
            continue;
        }

        for &entity in &combo.entities {
            if !entity_is_simulating(world.get::<SceneMember>(entity)) {
                continue;
            }
            let Some(script_data) = world.get::<ScriptData>(entity) else {
                continue;
            };
            active_entities.insert(entity);

            let script_entity = host.get_or_assign_entity(entity);
            let needs_hydration = !host.is_hydrated(entity);
            let host_tf = world.get::<Transform>(entity).copied().map(to_script_transform);
            let host_name = world.get::<Name>(entity).map(Name::as_str);

            if needs_hydration {
                host.mark_hydrated(entity);
                if let Some(tf) = host_tf {
                    host.record_synced_transform(entity, tf);
                }
                let owned_name = host_name.map(|n| {
                    let s = n.to_owned();
                    host.record_synced_name(entity, s.clone());
                    s
                });

                let initial_components = if script_data.components.is_empty() {
                    None
                } else {
                    Some(script_data.components.clone())
                };
                let initial_behaviors = if script_data.behaviors.is_empty() {
                    None
                } else {
                    Some(
                        script_data
                            .behaviors
                            .iter()
                            .map(|b| ScriptBehaviorSync {
                                type_name: b.type_name.clone(),
                                enabled: b.enabled,
                                properties: b.properties.clone(),
                            })
                            .collect(),
                    )
                };

                hydrated_entities.push(ScriptEntityHydrate {
                    entity: script_entity,
                    name: owned_name,
                    transform: host_tf,
                    initial_components,
                    initial_behaviors,
                });
            } else {
                if let Some(tf) = host_tf
                    && host.needs_transform_sync(entity, tf)
                {
                    host.record_synced_transform(entity, tf);
                    transform_updates.push((script_entity, tf));
                }
                if let Some(n) = host_name
                    && host.needs_name_sync(entity, n)
                {
                    let owned = n.to_owned();
                    host.record_synced_name(entity, owned.clone());
                    name_updates.push((script_entity, owned));
                }
            }
        }
    }

    let despawned_entities = host.prune_inactive(&active_entities);

    ScriptFrameInput {
        time,
        input,
        incoming_events,
        hydrated_entities,
        transform_updates,
        name_updates,
        despawned_entities,
        scene,
    }
}

fn log_script_message(world: &mut World, level: ScriptLogLevel, message: String) {
    let log_lvl = match level {
        ScriptLogLevel::Trace => log::Level::Trace,
        ScriptLogLevel::Debug => log::Level::Debug,
        ScriptLogLevel::Info => log::Level::Info,
        ScriptLogLevel::Warn => log::Level::Warn,
        ScriptLogLevel::Error => log::Level::Error,
    };
    log::log!(log_lvl, "[script] {message}");

    if let Some(console) = world.resource_mut::<Console>() {
        let console_lvl = match level {
            ScriptLogLevel::Trace => ConsoleLevel::Trace,
            ScriptLogLevel::Debug => ConsoleLevel::Debug,
            ScriptLogLevel::Info => ConsoleLevel::Info,
            ScriptLogLevel::Warn => ConsoleLevel::Warn,
            ScriptLogLevel::Error => ConsoleLevel::Error,
        };
        console.push_line(console_lvl, format!("[script] {message}"));
    }
}

/// Resolves the provenance of a deferred script command from its originating entity
/// (when issued from a `ScriptBehavior`'s `ScriptContext`) or active runtime scene.
pub(crate) fn resolve_command_context(
    world: &World,
    host: &ScriptHost,
    runtime_name: &str,
    source_entity: Option<ScriptEntity>,
) -> ScriptCommandContext {
    let entity_scene = source_entity
        .and_then(|se| host.resolve_entity(se))
        .and_then(|entity| world.get::<SceneMember>(entity))
        .map(|member| member.scene)
        .filter(|scene| !scene.is_persistent());

    let source_scene = entity_scene.or_else(|| {
        world
            .resource::<SceneManager>()
            .and_then(SceneManager::active_scene)
    });

    let session_tag = world
        .resource::<ActivePlaySession>()
        .and_then(ActivePlaySession::session_tag);

    ScriptCommandContext {
        runtime_name: runtime_name.to_owned(),
        source_scene,
        session_tag,
    }
}

fn spawn_script_entity(
    world: &mut World,
    cmd_ctx: &ScriptCommandContext,
    name: Option<String>,
    transform: Transform,
) -> Entity {
    let entity = if let Some(scene_id) = cmd_ctx.source_scene
        && let Some(mut manager) = world.remove_resource::<SceneManager>()
    {
        let spawned = manager
            .spawn_spatial_in_scene(world, scene_id, transform)
            .unwrap_or_else(|_| {
                let e = spawn_spatial(world, transform);
                let _ = world.add_component(e, SceneSimulating);
                let _ = world.add_component(e, SceneVisible);
                e
            });
        world.insert_resource(manager);
        spawned
    } else {
        let e = spawn_spatial(world, transform);
        let _ = world.add_component(e, SceneSimulating);
        let _ = world.add_component(e, SceneVisible);
        e
    };

    if let Some(n) = name {
        let _ = world.add_component(entity, Name::new(n));
    }
    entity
}

fn apply_frame_output(
    world: &mut World,
    host: &mut ScriptHost,
    runtime_name: &str,
    output: ScriptFrameOutput,
) {
    let mut temp_to_real: HashMap<ScriptEntity, Entity> = HashMap::new();

    // 1. Apply dirty transforms first and record them so we don't echo them back on next Sync-In.
    for (script_entity, script_tf) in output.dirty_transforms {
        if let Some(entity) = host.resolve_entity(script_entity)
            && let Some(tf) = world.get_mut::<Transform>(entity)
        {
            *tf = from_script_transform(script_tf);
            host.record_synced_transform(entity, script_tf);
        }
    }

    // 2. Flush deferred commands.
    for cmd in output.commands {
        match cmd {
            ScriptCommand::SetTransform { entity, transform } => {
                let target = host
                    .resolve_entity(entity)
                    .or_else(|| temp_to_real.get(&entity).copied());
                if let Some(e) = target
                    && let Some(tf) = world.get_mut::<Transform>(e)
                {
                    *tf = from_script_transform(transform);
                    host.record_synced_transform(e, transform);
                }
            }
            ScriptCommand::SpawnEmpty {
                temp_id,
                source_entity,
                name,
                transform,
            } => {
                let cmd_ctx = resolve_command_context(world, host, runtime_name, source_entity);
                let e = spawn_script_entity(world, &cmd_ctx, name, from_script_transform(transform));
                temp_to_real.insert(temp_id, e);
            }
            ScriptCommand::Despawn { entity } => {
                let target = host
                    .resolve_entity(entity)
                    .or_else(|| temp_to_real.get(&entity).copied());
                if let Some(e) = target {
                    world.destroy(e);
                }
            }
            ScriptCommand::EmitEvent { channel, payload } => {
                if channel == SVG_ANIM_COMMAND_CHANNEL {
                    match from_script_value::<ScriptSvgAnimCommand>(&payload) {
                        Ok(svg_cmd) => {
                            let script_entity = script_svg_anim_command_entity(&svg_cmd);
                            let target = host
                                .resolve_entity(script_entity)
                                .or_else(|| temp_to_real.get(&script_entity).copied())
                                .or_else(|| unpack_raw_script_entity(world, script_entity));
                            if let Some(target_entity) = target {
                                apply_script_svg_anim_command(world, target_entity, &svg_cmd);
                            } else {
                                log::warn!(
                                    "[script] ignoring SVG anim command on unknown entity {:?}",
                                    script_entity
                                );
                            }
                        }
                        Err(err) => {
                            log::warn!(
                                "[script] failed to decode {SVG_ANIM_COMMAND_CHANNEL} payload: {err}"
                            );
                        }
                    }
                } else if channel == AUDIO_COMMAND_CHANNEL {
                    match from_script_value::<ScriptAudioCommand>(&payload) {
                        Ok(audio_cmd) => {
                            let resolved_entity = match &audio_cmd {
                                ScriptAudioCommand::PlayEntity { entity }
                                | ScriptAudioCommand::StopEntity { entity } => host
                                    .resolve_entity(*entity)
                                    .or_else(|| temp_to_real.get(entity).copied())
                                    .or_else(|| unpack_raw_script_entity(world, *entity)),
                                _ => None,
                            };
                            let source_scene = resolved_entity
                                .and_then(|e| world.get::<SceneMember>(e).map(|m| m.scene));
                            apply_script_audio_command(
                                world,
                                &audio_cmd,
                                source_scene,
                                resolved_entity,
                            );
                        }
                        Err(err) => {
                            log::warn!(
                                "[script] failed to decode {AUDIO_COMMAND_CHANNEL} payload: {err}"
                            );
                        }
                    }
                }
                host.send_event(channel.clone(), payload.clone());
                if let Some(events) = world.resource_mut::<Events<ScriptEvent>>() {
                    events.send(ScriptEvent { channel, payload });
                }
            }
            ScriptCommand::Log { level, message } => {
                log_script_message(world, level, message);
            }
            ScriptCommand::ChangeScene {
                source_entity,
                path,
            } => {
                let cmd_ctx = resolve_command_context(world, host, runtime_name, source_entity);
                handle_script_change_scene(world, host, &cmd_ctx, &path);
            }
            ScriptCommand::ReloadScene { source_entity } => {
                let cmd_ctx = resolve_command_context(world, host, runtime_name, source_entity);
                handle_script_reload_scene(world, host, &cmd_ctx);
            }
        }
    }
}

fn script_svg_anim_command_entity(cmd: &ScriptSvgAnimCommand) -> ScriptEntity {
    match *cmd {
        ScriptSvgAnimCommand::Play { entity, .. }
        | ScriptSvgAnimCommand::CrossFade { entity, .. }
        | ScriptSvgAnimCommand::ApplySkin { entity, .. }
        | ScriptSvgAnimCommand::SetSlot { entity, .. }
        | ScriptSvgAnimCommand::SetComponentVisible { entity, .. }
        | ScriptSvgAnimCommand::SetComponentTransform { entity, .. }
        | ScriptSvgAnimCommand::ClearComponentTransform { entity, .. }
        | ScriptSvgAnimCommand::SetPaused { entity, .. }
        | ScriptSvgAnimCommand::SetSpeed { entity, .. } => entity,
    }
}

fn unpack_raw_script_entity(world: &World, script_entity: ScriptEntity) -> Option<Entity> {
    let raw = script_entity.0;
    let index = (raw & 0xFFFF_FFFF) as u32;
    let generation = (raw >> 32) as u32;
    let candidate = Entity::new(index, generation);
    world.is_alive(candidate).then_some(candidate)
}

fn emit_transition_failure_event(
    world: &mut World,
    host: &mut ScriptHost,
    from: Option<String>,
    to: String,
    error: String,
) {
    let payload = ScriptSceneTransitionEvent {
        request_id: 0,
        from,
        to,
        error: Some(error),
    };
    if let Ok(val) = to_script_value(&payload) {
        host.send_event(SCENE_EVENT_TRANSITION_FAILED, val.clone());
        if let Some(events) = world.resource_mut::<Events<ScriptEvent>>() {
            events.send(ScriptEvent {
                channel: SCENE_EVENT_TRANSITION_FAILED.to_owned(),
                payload: val,
            });
        }
    }
}

fn handle_script_change_scene(
    world: &mut World,
    host: &mut ScriptHost,
    cmd_ctx: &ScriptCommandContext,
    raw_path: &str,
) {
    let from_label = cmd_ctx.source_scene.and_then(|id| {
        world
            .resource::<SceneManager>()
            .and_then(|m| m.context(id))
            .and_then(|c| c.source_path.as_ref().map(ToString::to_string).or_else(|| Some(c.name.clone())))
    });

    let options = SceneLoadOptions::default().with_unknown_policy(UnknownTypePolicy::Warn);
    let result = match world.resource_mut::<SceneManager>() {
        Some(manager) => {
            manager.request_transition_str(cmd_ctx.source_scene, raw_path, options, cmd_ctx.session_tag)
        }
        None => {
            let err = "SceneManager resource missing".to_string();
            log_script_message(world, ScriptLogLevel::Error, err.clone());
            emit_transition_failure_event(world, host, from_label, raw_path.to_owned(), err);
            return;
        }
    };

    match result {
        Ok((_req_id, _to_id)) => {}
        Err(SceneError::TransitionInProgress {
            active_request_id,
            active_target,
        }) => {
            log::debug!(
                "[script] ignoring ChangeScene('{raw_path}') from module '{}': transition #{active_request_id} to '{active_target}' already in progress",
                cmd_ctx.runtime_name
            );
        }
        Err(err) => {
            let msg = format!(
                "ChangeScene('{raw_path}') failed (module '{}'): {err}",
                cmd_ctx.runtime_name
            );
            log_script_message(world, ScriptLogLevel::Error, msg.clone());
            emit_transition_failure_event(world, host, from_label, raw_path.to_owned(), msg);
        }
    }
}

fn handle_script_reload_scene(
    world: &mut World,
    host: &mut ScriptHost,
    cmd_ctx: &ScriptCommandContext,
) {
    let source_path = cmd_ctx.source_scene.and_then(|id| {
        world
            .resource::<SceneManager>()
            .and_then(|m| m.context(id))
            .and_then(|c| c.source_path.clone())
    });

    let Some(path) = source_path else {
        let msg = format!(
            "ReloadScene() ignored (module '{}'): current scene has no backing asset path",
            cmd_ctx.runtime_name
        );
        log_script_message(world, ScriptLogLevel::Warn, msg.clone());
        emit_transition_failure_event(world, host, None, String::new(), msg);
        return;
    };

    let path_str = path.to_string();
    let options = SceneLoadOptions::default().with_unknown_policy(UnknownTypePolicy::Warn);
    let result = match world.resource_mut::<SceneManager>() {
        Some(manager) => {
            manager.request_transition(cmd_ctx.source_scene, path, options, cmd_ctx.session_tag)
        }
        None => return,
    };

    match result {
        Ok(_) => {}
        Err(SceneError::TransitionInProgress {
            active_request_id,
            active_target,
        }) => {
            log::debug!(
                "[script] ignoring ReloadScene() from module '{}': transition #{active_request_id} to '{active_target}' already in progress",
                cmd_ctx.runtime_name
            );
        }
        Err(err) => {
            let msg = format!(
                "ReloadScene('{path_str}') failed (module '{}'): {err}",
                cmd_ctx.runtime_name
            );
            log_script_message(world, ScriptLogLevel::Error, msg.clone());
            emit_transition_failure_event(
                world,
                host,
                Some(path_str.clone()),
                path_str,
                msg,
            );
        }
    }
}

/// Bridges `SceneManager` transition lifecycle [`SceneEvent`]s into [`ScriptHost`] incoming
/// events and [`Events<ScriptEvent>`] on well-known `replicant::scene::transition_*` channels.
pub fn script_bridge_scene_events_system(
    mut reader: EventReader<SceneEvent>,
    manager: Res<SceneManager>,
    mut host: ResMut<ScriptHost>,
    mut script_events: ResMut<Events<ScriptEvent>>,
) {
    let label_for = |id: Option<SceneId>| -> Option<String> {
        id.and_then(|sid| {
            manager.context(sid).map(|ctx| {
                ctx.source_path
                    .as_ref()
                    .map_or_else(|| ctx.name.clone(), ToString::to_string)
            })
        })
    };

    for ev in reader.read() {
        let (channel, payload) = match ev {
            SceneEvent::TransitionStarted {
                request_id,
                from,
                target_path,
                ..
            } => (
                SCENE_EVENT_TRANSITION_STARTED,
                ScriptSceneTransitionEvent {
                    request_id: request_id.0,
                    from: label_for(*from),
                    to: target_path.to_string(),
                    error: None,
                },
            ),
            SceneEvent::TransitionCompleted {
                request_id,
                from,
                target_path,
                ..
            } => (
                SCENE_EVENT_TRANSITION_COMPLETED,
                ScriptSceneTransitionEvent {
                    request_id: request_id.0,
                    from: label_for(*from),
                    to: target_path.to_string(),
                    error: None,
                },
            ),
            SceneEvent::TransitionFailed {
                request_id,
                from,
                target_path,
                error,
                ..
            } => (
                SCENE_EVENT_TRANSITION_FAILED,
                ScriptSceneTransitionEvent {
                    request_id: request_id.0,
                    from: label_for(*from),
                    to: target_path.to_string(),
                    error: Some(error.clone()),
                },
            ),
            SceneEvent::TransitionCancelled {
                request_id,
                from,
                target_path,
                ..
            } => (
                SCENE_EVENT_TRANSITION_CANCELLED,
                ScriptSceneTransitionEvent {
                    request_id: request_id.0,
                    from: label_for(*from),
                    to: target_path.to_string(),
                    error: None,
                },
            ),
            _ => continue,
        };

        if let Ok(val) = to_script_value(&payload) {
            host.send_event(channel, val.clone());
            script_events.send(ScriptEvent {
                channel: channel.to_owned(),
                payload: val,
            });
        }
    }
}

fn ack_pending_scene_teardown(world: &mut World) {
    if let Some(manager) = world.resource_mut::<SceneManager>()
        && let Some((request_id, _)) = manager.pending_teardown()
    {
        manager.ack_teardown_complete(request_id);
    }
}

fn step_all_runtimes(world: &mut World, is_fixed: bool) {
    if world.resource::<Time>().is_some_and(Time::is_paused) {
        ack_pending_scene_teardown(world);
        return;
    }
    let Some(mut host) = world.remove_resource::<ScriptHost>() else {
        ack_pending_scene_teardown(world);
        return;
    };
    if host.is_empty() {
        world.insert_resource(host);
        ack_pending_scene_teardown(world);
        return;
    }

    let fixed_edges = if is_fixed {
        take_fixed_edges(world)
    } else {
        None
    };
    let frame = build_frame_input_with_edges(world, &mut host, is_fixed, fixed_edges);
    let dt = if is_fixed {
        frame.time.fixed_delta_seconds
    } else {
        frame.time.delta_seconds
    };

    let mut outputs: Vec<(String, ScriptFrameOutput)> = Vec::with_capacity(host.runtimes().len());
    let mut errors: Vec<(String, String)> = Vec::new();

    // Temporarily move CollisionBridge2d/3d into a zero-clone ScriptCollisionHost so guest
    // scripts (both Static Native AOT and WASM) can issue spatial queries & move_and_slide.
    let b2 = world.remove_resource::<crate::collision::CollisionBridge2d>();
    let b3 = world.remove_resource::<crate::collision::CollisionBridge3d>();
    let default_isolation = world
        .resource::<SceneManager>()
        .and_then(|mgr| {
            mgr.active_scene()
                .filter(|&id| mgr.state(id) == Some(crate::scene::SceneState::Active))
                .and_then(|id| mgr.layer_of(id))
        })
        .map(crate::collision::isolation_from_layer)
        .or_else(|| {
            b2.as_ref()
                .and_then(|b| b.world.iter_colliders().next().map(|(_, r)| r.isolation))
        })
        .or_else(|| {
            b3.as_ref()
                .and_then(|b| b.world.iter_colliders().next().map(|(_, r)| r.isolation))
        })
        .unwrap_or(replicant_collision::IsolationId::DEFAULT);
    let collision_host_arc = if b2.is_some() || b3.is_some() {
        let arc = std::sync::Arc::new(crate::collision::EngineCollisionScriptHost::new(
            b2,
            b3,
            &mut host,
            default_isolation,
        ));
        host.set_collision_host(Some(arc.clone()));
        Some(arc)
    } else {
        None
    };

    for runtime in host.runtimes_mut() {
        let mod_name = runtime.name().to_owned();
        if let Err(err) = runtime.sync_in(&frame) {
            errors.push((mod_name, err.to_string()));
            continue;
        }
        let step_res = if is_fixed {
            runtime.step_fixed(dt)
        } else {
            runtime.step_update(dt)
        };
        if let Err(err) = step_res {
            errors.push((mod_name, err.to_string()));
            continue;
        }
        outputs.push((mod_name, runtime.sync_out()));
    }

    // Release and restore CollisionBridge2d/3d back to World before applying frame outputs.
    host.set_collision_host(None);
    if let Some(arc) = collision_host_arc {
        match std::sync::Arc::try_unwrap(arc) {
            Ok(engine_host) => {
                let (b2_back, b3_back) = engine_host.into_bridges();
                if let Some(b2) = b2_back {
                    world.insert_resource(b2);
                }
                if let Some(b3) = b3_back {
                    world.insert_resource(b3);
                }
            }
            Err(_) => {
                log::error!(
                    "[script] failed to unwrap EngineCollisionScriptHost Arc; CollisionBridge2d/3d could not be restored"
                );
            }
        }
    }

    for (mod_name, msg) in errors {
        log_script_message(
            world,
            ScriptLogLevel::Error,
            format!("module '{mod_name}' failed: {msg}"),
        );
    }

    for (mod_name, output) in outputs {
        apply_frame_output(world, &mut host, &mod_name, output);
    }

    world.insert_resource(host);
    // All runtimes have processed `despawned_entities` (`on_destroy`), so any pending
    // `SceneTransitionState::TearingDown` barrier can now proceed to unload + activate.
    ack_pending_scene_teardown(world);
}

/// Exclusive system registered in [`FixedUpdateSet::Simulation`] that steps all loaded
/// script runtimes on each fixed simulation tick.
pub fn script_fixed_update_system(world: &mut World) {
    step_all_runtimes(world, true);
}

/// Exclusive system registered in [`UpdateSet::Gameplay`] that steps all loaded
/// script runtimes once per frame.
pub fn script_update_system(world: &mut World) {
    step_all_runtimes(world, false);
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use cerberus::events::EventReader;
    use cerberus::scheduler::ResMut;
    use replicant_app::App;
    use replicant_platform::{ActionMap, Axis2DSource, InputEvent, InputState, KeyCode, WindowId};
    use replicant_script_sdk::prelude::*;
    use replicant_scripting::{ScriptData, ScriptEvent, ScriptHost};

    use super::*;
    use crate::plugins::MinimalPlugins;
    use crate::scene::{
        GlobalTransform, IsolationPolicy, SceneManager, SceneTypeRegistry, SaveOptions,
        SpawnOptions, save_world_to_ron, spawn_scene_from_ron,
    };

    #[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptComponent)]
    struct Velocity {
        #[prop(min = -100.0, max = 100.0)]
        x: f32,
        #[prop(min = -100.0, max = 100.0)]
        y: f32,
    }

    #[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptProperties)]
    struct MoverBehavior {
        #[prop(min = 0.0, max = 50.0, display = "Move Speed")]
        speed: f32,
        #[serde(skip)]
        spawn_count: u32,
    }

    impl ScriptBehavior for MoverBehavior {
        fn on_spawn(&mut self, ctx: &mut ScriptContext<'_>) {
            self.spawn_count += 1;
            ctx.log_info(format!("spawned {}", ctx.name().unwrap_or("unnamed")));
            ctx.emit_event("mover::spawned", &self.spawn_count);
        }

        fn on_fixed_update(&mut self, ctx: &mut ScriptContext<'_>, _dt: f32) {
            let axis = ctx.input_axis_2d("move");
            if let Some(vel) = ctx.get_mut::<Velocity>() {
                vel.x = axis.x * self.speed;
                vel.y = axis.y * self.speed;
            }
        }
    }

    fn integrate_velocity_system(world: &mut ScriptWorld) {
        let dt = world.time().fixed_delta_seconds;
        for (mut tf, vel) in world.query_mut::<(&mut ScriptTransform, &Velocity)>() {
            if vel.x != 0.0 || vel.y != 0.0 {
                tf.translation.x += vel.x * dt;
                tf.translation.y += vel.y * dt;
            }
        }
    }

    fn register_test_module(app: &mut ScriptApp) {
        app.register_component::<Velocity>("test::Velocity")
            .register_behavior::<MoverBehavior>("test::MoverBehavior")
            .add_fixed_system_in(ScriptStage::PostBehavior, integrate_velocity_system);
    }

    #[test]
    fn hybrid_behavior_and_ecs_system_integrate_velocity_and_propagate_transforms() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_plugins(ScriptPlugin::new().with_static_module("test", register_test_module));

        let mut input = InputState::new();
        input.apply_event(&InputEvent::Key {
            window: WindowId::new(0, 0),
            physical_key: KeyCode::KeyD,
            pressed: true,
            repeat: false,
        });
        let mut actions = ActionMap::new();
        actions.bind_axis_2d(
            "move",
            Axis2DSource::WasdKeys {
                up: KeyCode::KeyW,
                down: KeyCode::KeyS,
                left: KeyCode::KeyA,
                right: KeyCode::KeyD,
            },
        );
        app.insert_resource(input).insert_resource(actions);

        let mut built = app.build().expect("app build");
        built.run_startup().expect("startup");

        // Spawn a simulating entity with both a custom ECS component and a behavior.
        let hero = {
            let world = built.world_mut();
            let e = spawn_spatial(world, Transform::from_xyz(0.0, 0.0, 0.0));
            world.add_component(e, Name::new("Hero")).unwrap();
            world.add_component(e, SceneSimulating).unwrap();
            let data = ScriptData::new()
                .with_component("test::Velocity", &Velocity { x: 0.0, y: 0.0 })
                .unwrap()
                .with_behavior(
                    "test::MoverBehavior",
                    &MoverBehavior {
                        speed: 10.0,
                        spawn_count: 0,
                    },
                )
                .unwrap();
            world.add_component(e, data).unwrap();
            e
        };

        // Step 3 fixed frames (3 * 1/60s = 0.05s at speed 10.0 -> x = 0.5).
        for _ in 0..3 {
            built
                .update_with_delta(Duration::from_secs_f64(1.0 / 60.0))
                .expect("update");
        }

        let tf = built.world().get::<Transform>(hero).unwrap();
        assert!(
            (tf.translation.x - 0.5).abs() < 1e-3,
            "expected x ~= 0.5, got {}",
            tf.translation.x
        );
        let gtf = built.world().get::<GlobalTransform>(hero).unwrap();
        assert!((gtf.translation().x - 0.5).abs() < 1e-3);

        // Verify manifest schema reflection was generated by proc-macros.
        let host = built.world().resource::<ScriptHost>().unwrap();
        let manifests = host.manifests();
        assert_eq!(manifests.len(), 1);
        let mover_manifest = manifests[0].1.find("test::MoverBehavior").unwrap();
        assert_eq!(mover_manifest.schema.fields.len(), 1);
        assert_eq!(mover_manifest.schema.fields[0].name, "speed");
        assert_eq!(mover_manifest.schema.fields[0].display_name, "Move Speed");
    }

    #[test]
    fn non_simulating_entities_are_frozen_for_pie_isolation() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_plugins(ScriptPlugin::new().with_static_module("test", register_test_module));

        let mut built = app.build().expect("app build");
        built.run_startup().expect("startup");

        // Create a paused Edit scene (no SceneSimulating tag on its entities).
        let frozen_entity = {
            let world = built.world_mut();
            let scene_id = world
                .resource_mut::<SceneManager>()
                .unwrap()
                .create_empty("EditScene", IsolationPolicy::Dedicated)
                .unwrap();
            world.resource_mut::<SceneManager>().unwrap().deactivate(scene_id);
            let e = spawn_spatial(world, Transform::from_xyz(1.0, 2.0, 0.0));
            let data = ScriptData::new()
                .with_component("test::Velocity", &Velocity { x: 50.0, y: 0.0 })
                .unwrap();
            world.add_component(e, data).unwrap();
            // Register into deactivated scene and flush SceneManager lifecycle immediately
            // (matching EngineHost::enter_play_mode).
            let mut mgr = world.remove_resource::<SceneManager>().unwrap();
            mgr.register_entity(world, e, scene_id).unwrap();
            world.insert_resource(mgr);
            crate::scene::scene_manager_lifecycle_system(world);
            e
        };

        for _ in 0..5 {
            built
                .update_with_delta(Duration::from_secs_f64(1.0 / 60.0))
                .expect("update");
        }

        let tf = built.world().get::<Transform>(frozen_entity).unwrap();
        assert_eq!(tf.translation.x, 1.0, "non-simulating entity must not move");
    }

    #[test]
    fn script_data_round_trips_through_scene_ron_serialization() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        let mut built = app.build().expect("app build");

        let world = built.world_mut();
        let e = spawn_spatial(world, Transform::from_xyz(3.0, 4.0, 0.0));
        world.add_component(e, Name::new("ScriptedHero")).unwrap();
        let data = ScriptData::new()
            .with_component("test::Velocity", &Velocity { x: 2.5, y: -1.0 })
            .unwrap()
            .with_behavior(
                "test::MoverBehavior",
                &MoverBehavior {
                    speed: 12.5,
                    spawn_count: 99, // #[serde(skip)] -> not persisted
                },
            )
            .unwrap();
        world.add_component(e, data.clone()).unwrap();

        let reg = world.resource::<SceneTypeRegistry>().cloned().unwrap();
        let ron = save_world_to_ron(world, &reg, &SaveOptions::default()).expect("save ron");

        let mut world2 = World::new();
        let spawned = spawn_scene_from_ron(&mut world2, &reg, &ron, &SpawnOptions::default())
            .expect("spawn ron");
        assert_eq!(spawned.roots.len(), 1);
        let restored = world2
            .get::<ScriptData>(spawned.roots[0])
            .expect("ScriptData restored");
        assert_eq!(restored, &data);
    }

    #[test]
    fn script_panic_is_isolated_and_logged_without_crashing_app() {
        #[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptProperties)]
        struct PanickyBehavior;

        impl ScriptBehavior for PanickyBehavior {
            fn on_update(&mut self, _ctx: &mut ScriptContext<'_>, _dt: f32) {
                panic!("boom inside script");
            }
        }

        fn register_panicky(app: &mut ScriptApp) {
            app.register_behavior::<PanickyBehavior>("test::Panicky");
        }

        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_plugins(ScriptPlugin::new().with_static_module("panicky", register_panicky));
        let mut built = app.build().expect("app build");
        built.run_startup().expect("startup");

        let world = built.world_mut();
        let e = spawn_spatial(world, Transform::IDENTITY);
        world.add_component(e, SceneSimulating).unwrap();
        let data = ScriptData::new()
            .with_behavior("test::Panicky", &PanickyBehavior)
            .unwrap();
        world.add_component(e, data).unwrap();

        // Must NOT panic the host frame loop!
        built
            .update_with_delta(Duration::from_millis(16))
            .expect("frame succeeds despite script panic");
    }

    #[test]
    fn script_events_propagate_to_cerberus_event_channel() {
        #[derive(Default)]
        struct RecordedScriptEvents(Vec<ScriptEvent>);

        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_plugins(ScriptPlugin::new().with_static_module("test", register_test_module))
            .init_resource::<RecordedScriptEvents>()
            .add_systems(
                ScheduleLabel::PostUpdate,
                |mut reader: EventReader<ScriptEvent>, mut log: ResMut<RecordedScriptEvents>| {
                    for ev in reader.read() {
                        log.0.push(ev.clone());
                    }
                },
            );
        let mut built = app.build().expect("app build");
        built.run_startup().expect("startup");

        let world = built.world_mut();
        let e = spawn_spatial(world, Transform::IDENTITY);
        world.add_component(e, SceneSimulating).unwrap();
        let data = ScriptData::new()
            .with_behavior("test::MoverBehavior", &MoverBehavior::default())
            .unwrap();
        world.add_component(e, data).unwrap();

        built
            .update_with_delta(Duration::from_secs_f64(1.0 / 60.0))
            .expect("update");

        let recorded = built.world().resource::<RecordedScriptEvents>().unwrap();
        assert_eq!(recorded.0.len(), 1);
        assert_eq!(recorded.0[0].channel, "mover::spawned");
    }

    #[cfg(feature = "wasm-scripting")]
    #[test]
    fn script_module_asset_loader_rejects_invalid_bytes_and_loads_valid_wasm() {
        use std::sync::Arc;
        use replicant_app::PluginGroup;
        use replicant_assets::{AssetServer, LoadState};
        use replicant_io::{FileSystem, MemoryBackend, StorageDomain, VfsPath};
        use replicant_scripting::ScriptModuleAsset;

        use crate::plugins::AssetPlugin;

        // Minimal valid WASM binary compiled from WAT (exports the Replicant ABI with empty manifest).
        let wat = r#"
            (module
                (memory (export "memory") 1)
                (data (i32.const 16) "\00")
                (func (export "replicant_alloc") (param i32) (result i32) (i32.const 64))
                (func (export "replicant_dealloc") (param i32 i32))
                (func (export "replicant_protocol_version") (result i32) (i32.const 2))
                (func (export "replicant_init") (result i32) (i32.const 0))
                (func (export "replicant_manifest") (result i64) (i64.const 68719476737))
                (func (export "replicant_sync_in") (param i32 i32) (result i32) (i32.const 0))
                (func (export "replicant_step_fixed") (param f32) (result i32) (i32.const 0))
                (func (export "replicant_step_update") (param f32) (result i32) (i32.const 0))
                (func (export "replicant_sync_out") (result i64) (i64.const 0))
                (func (export "replicant_snapshot_state") (result i64) (i64.const 0))
                (func (export "replicant_restore_state") (param i32 i32) (result i32) (i32.const 0))
                (func (export "replicant_last_error") (result i64) (i64.const 0))
            )
        "#;
        let valid_wasm = WasmRuntime::parse_wat(wat).expect("parse wat");

        let backend = Arc::new(MemoryBackend::new());
        backend.insert_file(VfsPath::new("scripts/demo.wasm").unwrap(), valid_wasm);
        backend.insert_file(
            VfsPath::new("scripts/bad.wasm").unwrap(),
            b"not-wasm".to_vec(),
        );

        let mut app = App::new();
        app.add_plugins(MinimalPlugins.set(AssetPlugin::inline()))
            .add_plugins(ScriptPlugin::new());
        app.world()
            .resource::<FileSystem>()
            .unwrap()
            .mount(StorageDomain::Assets, 0, backend);

        let mut built = app.build().expect("app build");
        built.run_startup().expect("startup");

        let bad_handle = built
            .world_mut()
            .resource_mut::<AssetServer>()
            .unwrap()
            .load::<ScriptModuleAsset>(AssetPath::assets("scripts/bad.wasm").unwrap());
        load_wasm_script_asset(
            built.world_mut(),
            AssetPath::assets("scripts/demo.wasm").unwrap(),
        )
        .unwrap();

        for _ in 0..3 {
            built
                .update_with_delta(Duration::from_millis(16))
                .expect("update");
        }

        let server = built.world().resource::<AssetServer>().unwrap();
        assert!(matches!(
            server.state(bad_handle.id()),
            Some(LoadState::Failed(_))
        ));

        let host = built.world().resource::<ScriptHost>().unwrap();
        assert_eq!(host.runtimes().len(), 1);
        assert!(host.runtimes()[0].name().contains("demo.wasm"));
    }

    #[cfg(feature = "wasm-scripting")]
    #[test]
    fn wasm_hot_reload_swaps_module_and_emits_reload_event() {
        use std::sync::Arc;
        use replicant_app::PluginGroup;
        use replicant_io::{FileSystem, MemoryBackend, StorageDomain, VfsPath};
        use replicant_scripting::ScriptReloadEvent;

        use crate::plugins::AssetPlugin;

        #[derive(Default)]
        struct RecordedReloads(Vec<ScriptReloadEvent>);

        let wat_v1 = r#"
            (module
                (memory (export "memory") 1)
                (data (i32.const 16) "\00")
                (func (export "replicant_alloc") (param i32) (result i32) (i32.const 64))
                (func (export "replicant_dealloc") (param i32 i32))
                (func (export "replicant_protocol_version") (result i32) (i32.const 2))
                (func (export "replicant_init") (result i32) (i32.const 0))
                (func (export "replicant_manifest") (result i64) (i64.const 68719476737))
                (func (export "replicant_sync_in") (param i32 i32) (result i32) (i32.const 0))
                (func (export "replicant_step_fixed") (param f32) (result i32) (i32.const 0))
                (func (export "replicant_step_update") (param f32) (result i32) (i32.const 0))
                (func (export "replicant_sync_out") (result i64) (i64.const 0))
                (func (export "replicant_snapshot_state") (result i64) (i64.const 0))
                (func (export "replicant_restore_state") (param i32 i32) (result i32) (i32.const 0))
                (func (export "replicant_last_error") (result i64) (i64.const 0))
            )
        "#;
        let wat_v2 = r#"
            (module
                (memory (export "memory") 1)
                (data (i32.const 16) "\00")
                (global (export "version") i32 (i32.const 2))
                (func (export "replicant_alloc") (param i32) (result i32) (i32.const 64))
                (func (export "replicant_dealloc") (param i32 i32))
                (func (export "replicant_protocol_version") (result i32) (i32.const 2))
                (func (export "replicant_init") (result i32) (i32.const 0))
                (func (export "replicant_manifest") (result i64) (i64.const 68719476737))
                (func (export "replicant_sync_in") (param i32 i32) (result i32) (i32.const 0))
                (func (export "replicant_step_fixed") (param f32) (result i32) (i32.const 0))
                (func (export "replicant_step_update") (param f32) (result i32) (i32.const 0))
                (func (export "replicant_sync_out") (result i64) (i64.const 0))
                (func (export "replicant_snapshot_state") (result i64) (i64.const 0))
                (func (export "replicant_restore_state") (param i32 i32) (result i32) (i32.const 0))
                (func (export "replicant_last_error") (result i64) (i64.const 0))
            )
        "#;
        let wasm_v1 = WasmRuntime::parse_wat(wat_v1).expect("parse wat v1");
        let wasm_v2 = WasmRuntime::parse_wat(wat_v2).expect("parse wat v2");

        let backend = Arc::new(MemoryBackend::new());
        backend.insert_file(VfsPath::new("scripts/live.wasm").unwrap(), wasm_v1);

        let mut app = App::new();
        app.add_plugins(MinimalPlugins.set(AssetPlugin::inline()))
            .add_plugins(ScriptPlugin::new())
            .init_resource::<RecordedReloads>()
            .add_systems(
                ScheduleLabel::Update,
                |mut reader: EventReader<ScriptReloadEvent>,
                 mut log: ResMut<RecordedReloads>| {
                    for ev in reader.read() {
                        log.0.push(ev.clone());
                    }
                },
            );
        app.world()
            .resource::<FileSystem>()
            .unwrap()
            .mount(StorageDomain::Assets, 0, backend.clone());

        let mut built = app.build().expect("app build");
        built.run_startup().expect("startup");

        load_wasm_script_asset(
            built.world_mut(),
            AssetPath::assets("scripts/live.wasm").unwrap(),
        )
        .unwrap();

        for _ in 0..4 {
            built
                .update_with_delta(Duration::from_millis(16))
                .expect("initial load update");
        }
        assert_eq!(
            built.world().resource::<ScriptHost>().unwrap().runtimes().len(),
            1
        );

        // Overwrite the .wasm file in the VFS and emit a FileChangeEvent -> full hot-reload pipeline.
        backend
            .write_and_notify("scripts/live.wasm", wasm_v2)
            .unwrap();

        for _ in 0..5 {
            built
                .update_with_delta(Duration::from_millis(16))
                .expect("hot-reload update");
        }

        let reloads = built.world().resource::<RecordedReloads>().unwrap();
        assert_eq!(reloads.0.len(), 1);
        assert!(reloads.0[0].module.contains("live.wasm"));
    }

    #[test]
    fn sync_script_data_defaults_adds_and_removes_fields_on_reload() {
        use std::collections::BTreeMap;
        use replicant_scripting::{
            ScriptAttachment, ScriptComponentDomain, ScriptModuleManifest, ScriptTypeKind,
            ScriptTypeManifest,
        };

        struct SchemaRuntime {
            manifest: ScriptModuleManifest,
        }

        impl ScriptRuntime for SchemaRuntime {
            fn name(&self) -> &str {
                "game"
            }
            fn manifest(&self) -> &ScriptModuleManifest {
                &self.manifest
            }
            fn sync_in(&mut self, _: &ScriptFrameInput) -> Result<(), replicant_scripting::ScriptError> {
                Ok(())
            }
            fn step_fixed(&mut self, _: f32) -> Result<(), replicant_scripting::ScriptError> {
                Ok(())
            }
            fn step_update(&mut self, _: f32) -> Result<(), replicant_scripting::ScriptError> {
                Ok(())
            }
            fn sync_out(&mut self) -> ScriptFrameOutput {
                ScriptFrameOutput::default()
            }
            fn snapshot_state(
                &mut self,
            ) -> Result<
                BTreeMap<ScriptEntity, replicant_scripting::ScriptEntitySnapshot>,
                replicant_scripting::ScriptError,
            > {
                Ok(BTreeMap::new())
            }
            fn restore_state(
                &mut self,
                _: &BTreeMap<ScriptEntity, replicant_scripting::ScriptEntitySnapshot>,
            ) -> Result<(), replicant_scripting::ScriptError> {
                Ok(())
            }
        }

        let mut world = World::new();
        let entity = world.spawn();

        let mut initial_comp = BTreeMap::new();
        initial_comp.insert("speed".to_string(), ScriptValue::F64(9.0));
        initial_comp.insert("old_flag".to_string(), ScriptValue::Bool(true));

        let mut initial_beh = BTreeMap::new();
        initial_beh.insert("speed".to_string(), ScriptValue::F64(4.5));
        initial_beh.insert("legacy".to_string(), ScriptValue::I64(7));

        let mut sd = ScriptData::new();
        sd.components
            .insert("game::Stats".to_string(), ScriptValue::Map(initial_comp));
        sd.behaviors.push(ScriptAttachment {
            module: String::new(),
            type_name: "game::HeroBehavior".to_string(),
            enabled: true,
            properties: ScriptValue::Map(initial_beh),
        });
        let _ = world.add_component(entity, sd);

        // Updated schema: `old_flag` & `legacy` removed, `weight` & `armor` added, `speed` kept.
        let mut new_comp_default = BTreeMap::new();
        new_comp_default.insert("speed".to_string(), ScriptValue::F64(1.0));
        new_comp_default.insert("armor".to_string(), ScriptValue::I64(10));

        let mut new_beh_default = BTreeMap::new();
        new_beh_default.insert("speed".to_string(), ScriptValue::F64(2.0));
        new_beh_default.insert("weight".to_string(), ScriptValue::F64(0.5));

        let manifest = ScriptModuleManifest {
            types: vec![
                ScriptTypeManifest {
                    type_name: "game::Stats".to_string(),
                    kind: ScriptTypeKind::Component,
                    schema: Default::default(),
                    default_value: ScriptValue::Map(new_comp_default),
                    allow_multiple: false,
                    domain: ScriptComponentDomain::Shared,
                },
                ScriptTypeManifest {
                    type_name: "game::HeroBehavior".to_string(),
                    kind: ScriptTypeKind::Behavior,
                    schema: Default::default(),
                    default_value: ScriptValue::Map(new_beh_default),
                    allow_multiple: false,
                    domain: ScriptComponentDomain::Shared,
                },
            ],
        };

        let mut host = ScriptHost::new();
        assert_eq!(host.revision(), 0);
        host.add_runtime(Box::new(SchemaRuntime { manifest }));
        assert_eq!(host.revision(), 1);

        sync_script_data_defaults(&mut world, &host);

        let updated = world.get::<ScriptData>(entity).expect("ScriptData");
        let comp_map = updated.components["game::Stats"].as_map().unwrap();
        assert_eq!(comp_map.get("speed"), Some(&ScriptValue::F64(9.0)));
        assert_eq!(comp_map.get("armor"), Some(&ScriptValue::I64(10)));
        assert!(!comp_map.contains_key("old_flag"));

        let beh_map = updated.behaviors[0].properties.as_map().unwrap();
        assert_eq!(beh_map.get("speed"), Some(&ScriptValue::F64(4.5)));
        assert_eq!(beh_map.get("weight"), Some(&ScriptValue::F64(0.5)));
        assert!(!beh_map.contains_key("legacy"));
    }

    #[test]
    fn delta_sync_suppresses_unchanged_and_script_echoed_transforms() {
        let mut world = World::new();
        let mut host = ScriptHost::new();

        // Spawn non-scripted entities (should be skipped completely by combo scan).
        for i in 0..10 {
            let e = spawn_spatial(&mut world, Transform::from_xyz(i as f32, 0.0, 0.0));
            world.add_component(e, Name::new("Decoy")).unwrap();
        }

        // Spawn a simulating scripted entity.
        let hero = spawn_spatial(&mut world, Transform::from_xyz(1.0, 2.0, 3.0));
        world.add_component(hero, Name::new("Hero")).unwrap();
        world.add_component(hero, SceneSimulating).unwrap();
        world.add_component(hero, ScriptData::new()).unwrap();

        // 1. First tick hydrates the entity once.
        let frame1 = build_frame_input(&world, &mut host, false);
        assert_eq!(frame1.hydrated_entities.len(), 1);
        assert!(frame1.transform_updates.is_empty());
        assert!(frame1.name_updates.is_empty());
        let se = frame1.hydrated_entities[0].entity;

        // 2. Second tick with no host changes sends empty delta channels.
        let frame2 = build_frame_input(&world, &mut host, false);
        assert!(frame2.hydrated_entities.is_empty());
        assert!(frame2.transform_updates.is_empty());
        assert!(frame2.name_updates.is_empty());

        // 3. Script writes a dirty transform back on Sync-Out -> host must NOT echo it back.
        let script_tf = ScriptTransform::from_xyz(10.0, 2.0, 3.0);
        apply_frame_output(
            &mut world,
            &mut host,
            "test",
            ScriptFrameOutput {
                dirty_transforms: vec![(se, script_tf)],
                commands: Vec::new(),
            },
        );
        assert_eq!(world.get::<Transform>(hero).unwrap().translation.x, 10.0);

        let frame3 = build_frame_input(&world, &mut host, false);
        assert!(frame3.hydrated_entities.is_empty());
        assert!(
            frame3.transform_updates.is_empty(),
            "script-originated transform should not be echoed back"
        );
        assert!(frame3.name_updates.is_empty());

        // 4. External host edit (e.g. physics/gizmo) + Name change triggers delta updates.
        world.get_mut::<Transform>(hero).unwrap().translation.y = 42.0;
        *world.get_mut::<Name>(hero).unwrap() = Name::new("RenamedHero");

        let frame4 = build_frame_input(&world, &mut host, false);
        assert!(frame4.hydrated_entities.is_empty());
        assert_eq!(frame4.transform_updates.len(), 1);
        assert_eq!(frame4.transform_updates[0].1.translation.y, 42.0);
        assert_eq!(
            frame4.name_updates,
            vec![(se, "RenamedHero".to_owned())]
        );

        // 5. Following tick is clean again.
        let frame5 = build_frame_input(&world, &mut host, false);
        assert!(frame5.transform_updates.is_empty());
        assert!(frame5.name_updates.is_empty());
    }

    #[test]
    fn p0_spawn_empty_uses_command_provenance_and_unloads_with_originating_scene() {
        #[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptProperties)]
        struct SpawnerBehavior {
            #[serde(skip)]
            spawned: bool,
        }

        impl ScriptBehavior for SpawnerBehavior {
            fn on_update(&mut self, ctx: &mut ScriptContext<'_>, _dt: f32) {
                if !self.spawned {
                    self.spawned = true;
                    ctx.spawn_empty(
                        Some("SpawnedBullet".into()),
                        ScriptTransform::from_xyz(7.0, 8.0, 0.0),
                    );
                }
            }
        }

        let mut app = App::new();
        app.add_plugins(MinimalPlugins).add_plugins(
            ScriptPlugin::new().with_static_module("spawner_test", |sapp| {
                sapp.register_behavior::<SpawnerBehavior>("test::SpawnerBehavior");
            }),
        );

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();

        // Create two active scenes: Scene A (contains the spawner) and Scene B (set as active_scene!).
        let (scene_a, scene_b, layer_a) = {
            let world = built.world_mut();
            let mut mgr = world.remove_resource::<SceneManager>().unwrap();
            let a = mgr
                .create_empty("SceneA", IsolationPolicy::Dedicated)
                .unwrap();
            let b = mgr
                .create_empty("SceneB", IsolationPolicy::Dedicated)
                .unwrap();
            let layer_a = mgr.layer_of(a).unwrap();

            let spawner = mgr
                .spawn_spatial_in_scene(world, a, Transform::IDENTITY)
                .unwrap();
            world.add_component(spawner, Name::new("Spawner")).unwrap();
            let data = ScriptData::new()
                .with_behavior("test::SpawnerBehavior", &SpawnerBehavior::default())
                .unwrap();
            world.add_component(spawner, data).unwrap();

            // Explicitly make Scene B the active_scene to prove provenance uses Scene A, not active_scene.
            mgr.set_active_scene(Some(b));
            world.insert_resource(mgr);
            (a, b, layer_a)
        };

        built.update_with_delta(Duration::from_millis(16)).unwrap();

        // Locate the spawned bullet and verify it belongs to Scene A (not Scene B).
        let bullet = built
            .world()
            .entity_records()
            .iter()
            .enumerate()
            .find_map(|(idx, rec)| {
                if !rec.alive {
                    return None;
                }
                let e = Entity::new(idx as u32, rec.generation);
                built
                    .world()
                    .get::<Name>(e)
                    .filter(|n| n.as_str() == "SpawnedBullet")
                    .map(|_| e)
            })
            .expect("SpawnedBullet should exist");

        let member = built
            .world()
            .get::<SceneMember>(bullet)
            .expect("SpawnedBullet must have SceneMember");
        assert_eq!(member.scene, scene_a);
        assert_eq!(member.layer, layer_a);
        assert_ne!(member.scene, scene_b);

        // Unloading Scene A must cleanly destroy SpawnedBullet.
        built
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .unload(scene_a);
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        assert!(!built.world().is_alive(bullet));

        built.shutdown().unwrap();
    }

    #[test]
    fn p0_teardown_barrier_orders_all_old_on_destroy_before_any_new_on_spawn() {
        use std::sync::{Arc, Mutex};
        use replicant_app::PluginGroup;
        use replicant_io::{FileSystem, MemoryBackend, StorageDomain};
        use crate::plugins::{AssetPlugin, TaskPoolPlugin};
        use crate::scene::{SceneLoadOptions, register_builtin_scene_types};

        static LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());
        if let Ok(mut g) = LOG.lock() {
            g.clear();
        }

        #[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptProperties)]
        struct LifecycleProbe {
            label: String,
        }

        impl ScriptBehavior for LifecycleProbe {
            fn on_spawn(&mut self, _ctx: &mut ScriptContext<'_>) {
                if let Ok(mut g) = LOG.lock() {
                    g.push(format!("on_spawn:{}", self.label));
                }
            }

            fn on_destroy(&mut self, _ctx: &mut ScriptContext<'_>) {
                if let Ok(mut g) = LOG.lock() {
                    g.push(format!("on_destroy:{}", self.label));
                }
            }
        }

        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();

        let make_scene_ron = |labels: &[&str]| {
            let mut w = World::new();
            for &lbl in labels {
                let e = spawn_spatial(&mut w, Transform::IDENTITY);
                w.add_component(e, Name::new(lbl)).unwrap();
                let data = ScriptData::new()
                    .with_behavior(
                        "test::LifecycleProbe",
                        &LifecycleProbe {
                            label: lbl.to_string(),
                        },
                    )
                    .unwrap();
                w.add_component(e, data).unwrap();
            }
            save_world_to_ron(&w, &reg, &SaveOptions::default())
                .unwrap()
                .into_bytes()
        };

        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("levels/old.rscene.ron", make_scene_ron(&["OldA", "OldB"]))
                .unwrap()
                .with_file("levels/new.rscene.ron", make_scene_ron(&["NewC", "NewD"]))
                .unwrap(),
        );

        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(AssetPlugin::inline()),
        )
        .add_plugins(ScriptPlugin::new().with_static_module("probe", |sapp| {
            sapp.register_behavior::<LifecycleProbe>("test::LifecycleProbe");
        }));

        let mut built = app.build().unwrap();
        built
            .world()
            .resource::<FileSystem>()
            .unwrap()
            .mount(StorageDomain::Assets, 0, mem);
        built.run_startup().unwrap();

        // 1. Load Old scene and let OldA/OldB spawn.
        let old_scene = built
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .load_async_str("levels/old.rscene.ron", SceneLoadOptions::default())
            .unwrap();
        for _ in 0..4 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
        }

        // Clear initial spawn log so we inspect only the transition callbacks.
        if let Ok(mut g) = LOG.lock() {
            assert_eq!(g.len(), 2);
            g.clear();
        }

        // 2. Transition Old -> New with ScriptPlugin's teardown barrier active.
        let (_req, new_scene) = built
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .request_transition_str(
                Some(old_scene),
                "levels/new.rscene.ron",
                SceneLoadOptions::default(),
                None,
            )
            .unwrap();

        for _ in 0..8 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
        }

        assert_eq!(
            built.world().resource::<SceneManager>().unwrap().active_scene(),
            Some(new_scene)
        );
        assert!(
            !built
                .world()
                .resource::<SceneManager>()
                .unwrap()
                .is_alive(old_scene)
        );

        let events = LOG.lock().unwrap().clone();
        assert_eq!(
            events.len(),
            4,
            "expected 2 on_destroy + 2 on_spawn callbacks, got {events:?}"
        );
        // Strictly all on_destroy callbacks must precede all on_spawn callbacks.
        assert!(events[0].starts_with("on_destroy:"), "got {events:?}");
        assert!(events[1].starts_with("on_destroy:"), "got {events:?}");
        assert!(events[2].starts_with("on_spawn:"), "got {events:?}");
        assert!(events[3].starts_with("on_spawn:"), "got {events:?}");

        built.shutdown().unwrap();
    }

    #[test]
    fn p2_script_change_scene_first_wins_conflict_state_snapshot_and_structured_events() {
        use std::sync::{Arc, Mutex};
        use replicant_app::PluginGroup;
        use replicant_io::{FileSystem, MemoryBackend, StorageDomain};
        use crate::plugins::{AssetPlugin, TaskPoolPlugin};
        use crate::scene::{SceneLoadOptions, register_builtin_scene_types};

        static OBSERVED_SCENES: Mutex<Vec<String>> = Mutex::new(Vec::new());
        if let Ok(mut g) = OBSERVED_SCENES.lock() {
            g.clear();
        }

        #[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptProperties)]
        struct TriggerChange {
            target: String,
            on_spawn_fire: bool,
            #[serde(skip)]
            fired: bool,
        }

        impl ScriptBehavior for TriggerChange {
            fn on_spawn(&mut self, ctx: &mut ScriptContext<'_>) {
                if let Some(path) = ctx.scene().active_path.clone()
                    && let Ok(mut g) = OBSERVED_SCENES.lock()
                {
                    g.push(path);
                }
                if self.on_spawn_fire && !self.fired && !self.target.is_empty() {
                    self.fired = true;
                    ctx.change_scene(&self.target);
                }
            }

            fn on_update(&mut self, ctx: &mut ScriptContext<'_>, _dt: f32) {
                if !self.on_spawn_fire && !self.fired && !self.target.is_empty() {
                    self.fired = true;
                    ctx.change_scene(&self.target);
                }
            }
        }

        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();

        let make_ron_with_triggers = |targets: &[(&str, bool)]| {
            let mut w = World::new();
            for (i, &(target, on_spawn_fire)) in targets.iter().enumerate() {
                let e = spawn_spatial(&mut w, Transform::IDENTITY);
                w.add_component(e, Name::new(format!("Trigger_{i}"))).unwrap();
                let data = ScriptData::new()
                    .with_behavior(
                        "test::TriggerChange",
                        &TriggerChange {
                            target: target.to_string(),
                            on_spawn_fire,
                            fired: false,
                        },
                    )
                    .unwrap();
                w.add_component(e, data).unwrap();
            }
            save_world_to_ron(&w, &reg, &SaveOptions::default())
                .unwrap()
                .into_bytes()
        };

        // Scene A has TWO scripts: Trigger_0 requests B during on_spawn (strictly first),
        // and Trigger_1 requests C during on_update (strictly second). FirstWins must pick B.
        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file(
                    "levels/a.rscene.ron",
                    make_ron_with_triggers(&[
                        ("levels/b.rscene.ron", true),
                        ("levels/c.rscene.ron", false),
                    ]),
                )
                .unwrap()
                .with_file("levels/b.rscene.ron", make_ron_with_triggers(&[("", false)]))
                .unwrap()
                .with_file("levels/c.rscene.ron", make_ron_with_triggers(&[("", false)]))
                .unwrap(),
        );

        #[derive(Default)]
        struct RecordedScriptEvents(Vec<ScriptEvent>);

        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(AssetPlugin::inline()),
        )
        .add_plugins(ScriptPlugin::new().with_static_module("conflict_test", |sapp| {
            sapp.register_behavior::<TriggerChange>("test::TriggerChange");
        }))
        .init_resource::<RecordedScriptEvents>()
        .add_systems(
            ScheduleLabel::PostUpdate,
            (|mut reader: EventReader<ScriptEvent>, mut log: ResMut<RecordedScriptEvents>| {
                for ev in reader.read() {
                    log.0.push(ev.clone());
                }
            })
            .after(PostUpdateSet::SceneSpawn),
        );

        let mut built = app.build().unwrap();
        built
            .world()
            .resource::<FileSystem>()
            .unwrap()
            .mount(StorageDomain::Assets, 0, mem);
        built.run_startup().unwrap();

        let _scene_a = built
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .load_async_str("levels/a.rscene.ron", SceneLoadOptions::default())
            .unwrap();

        for _ in 0..10 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
        }

        // Verify Scene B won and is the sole active scene.
        {
            let mgr = built.world().resource::<SceneManager>().unwrap();
            let active = mgr.active_scene().expect("scene B should be active");
            let active_path = mgr
                .context(active)
                .and_then(|c| c.source_path.as_ref())
                .map(ToString::to_string);
            assert_eq!(active_path.as_deref(), Some("assets://levels/b.rscene.ron"));
            assert_eq!(mgr.scene_count(), 1);
        }

        // Verify scripts observed both A and B active_path snapshots.
        let observed = OBSERVED_SCENES.lock().unwrap().clone();
        assert!(observed.iter().any(|p| p == "assets://levels/a.rscene.ron"));
        assert!(observed.iter().any(|p| p == "assets://levels/b.rscene.ron"));
        assert!(!observed.iter().any(|p| p == "assets://levels/c.rscene.ron"));

        // Verify structured TransitionStarted and TransitionCompleted ScriptEvents were bridged.
        let recorded = &built.world().resource::<RecordedScriptEvents>().unwrap().0;
        let completed: Vec<ScriptSceneTransitionEvent> = recorded
            .iter()
            .filter(|e| e.channel == SCENE_EVENT_TRANSITION_COMPLETED)
            .filter_map(|e| from_script_value(&e.payload).ok())
            .collect();
        assert_eq!(completed.len(), 1);
        assert!(completed[0].request_id > 0);
        assert_eq!(completed[0].to, "assets://levels/b.rscene.ron");
        assert!(completed[0].error.is_none());

        built.shutdown().unwrap();
    }

    #[test]
    fn p2_script_change_scene_missing_asset_emits_failure_and_keeps_current_scene() {
        use std::sync::{Arc, Mutex};
        use replicant_app::PluginGroup;
        use replicant_io::{FileSystem, MemoryBackend, StorageDomain};
        use crate::plugins::{AssetPlugin, TaskPoolPlugin};
        use crate::scene::{SceneLoadOptions, register_builtin_scene_types};

        static FAILED_EVENTS: Mutex<Vec<ScriptSceneTransitionEvent>> = Mutex::new(Vec::new());
        if let Ok(mut g) = FAILED_EVENTS.lock() {
            g.clear();
        }

        #[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptProperties)]
        struct MissingTargetBehavior {
            #[serde(skip)]
            requested: bool,
        }

        impl ScriptBehavior for MissingTargetBehavior {
            fn on_update(&mut self, ctx: &mut ScriptContext<'_>, _dt: f32) {
                for raw in ctx.events(SCENE_EVENT_TRANSITION_FAILED) {
                    if let Ok(ev) = from_script_value::<ScriptSceneTransitionEvent>(raw)
                        && let Ok(mut g) = FAILED_EVENTS.lock()
                    {
                        g.push(ev);
                    }
                }
                if !self.requested {
                    self.requested = true;
                    ctx.change_scene("levels/does_not_exist.rscene.ron");
                }
            }
        }

        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();
        let ron_a = {
            let mut w = World::new();
            let e = spawn_spatial(&mut w, Transform::IDENTITY);
            w.add_component(e, Name::new("Survivor")).unwrap();
            let data = ScriptData::new()
                .with_behavior(
                    "test::MissingTargetBehavior",
                    &MissingTargetBehavior::default(),
                )
                .unwrap();
            w.add_component(e, data).unwrap();
            save_world_to_ron(&w, &reg, &SaveOptions::default())
                .unwrap()
                .into_bytes()
        };

        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("levels/a.rscene.ron", ron_a)
                .unwrap(),
        );

        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(AssetPlugin::inline()),
        )
        .add_plugins(ScriptPlugin::new().with_static_module("missing_test", |sapp| {
            sapp.register_behavior::<MissingTargetBehavior>("test::MissingTargetBehavior");
        }));

        let mut built = app.build().unwrap();
        built
            .world()
            .resource::<FileSystem>()
            .unwrap()
            .mount(StorageDomain::Assets, 0, mem);
        built.run_startup().unwrap();

        let scene_a = built
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .load_async_str("levels/a.rscene.ron", SceneLoadOptions::default())
            .unwrap();

        for _ in 0..8 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
        }

        // Scene A remains active and transition state returned to Idle.
        {
            let mgr = built.world().resource::<SceneManager>().unwrap();
            assert_eq!(mgr.active_scene(), Some(scene_a));
            assert!(mgr.transition_state().is_idle());
        }

        // Surviving script received the structured TransitionFailed event.
        let failures = FAILED_EVENTS.lock().unwrap().clone();
        assert_eq!(failures.len(), 1);
        assert!(failures[0].request_id > 0);
        assert_eq!(failures[0].to, "assets://levels/does_not_exist.rscene.ron");
        assert!(failures[0].error.is_some());

        built.shutdown().unwrap();
    }

    #[test]
    fn p2_transition_requested_during_on_destroy_is_rejected_and_does_not_hijack() {
        use std::sync::Arc;
        use replicant_app::PluginGroup;
        use replicant_io::{FileSystem, MemoryBackend, StorageDomain};
        use crate::plugins::{AssetPlugin, TaskPoolPlugin};
        use crate::scene::{SceneLoadOptions, register_builtin_scene_types};

        #[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptProperties)]
        struct HijackOnDestroy {
            #[serde(skip)]
            started: bool,
        }

        impl ScriptBehavior for HijackOnDestroy {
            fn on_update(&mut self, ctx: &mut ScriptContext<'_>, _dt: f32) {
                if !self.started {
                    self.started = true;
                    ctx.change_scene("levels/b.rscene.ron");
                }
            }

            fn on_destroy(&mut self, ctx: &mut ScriptContext<'_>) {
                // Attempt to hijack the active A -> B transition during TearingDown.
                ctx.change_scene("levels/hijack.rscene.ron");
            }
        }

        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();

        let make_plain_ron = |name: &str| {
            let mut w = World::new();
            let e = spawn_spatial(&mut w, Transform::IDENTITY);
            w.add_component(e, Name::new(name)).unwrap();
            save_world_to_ron(&w, &reg, &SaveOptions::default())
                .unwrap()
                .into_bytes()
        };

        let ron_a = {
            let mut w = World::new();
            let e = spawn_spatial(&mut w, Transform::IDENTITY);
            w.add_component(e, Name::new("Hijacker")).unwrap();
            let data = ScriptData::new()
                .with_behavior("test::HijackOnDestroy", &HijackOnDestroy::default())
                .unwrap();
            w.add_component(e, data).unwrap();
            save_world_to_ron(&w, &reg, &SaveOptions::default())
                .unwrap()
                .into_bytes()
        };

        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("levels/a.rscene.ron", ron_a)
                .unwrap()
                .with_file("levels/b.rscene.ron", make_plain_ron("SceneBNode"))
                .unwrap()
                .with_file("levels/hijack.rscene.ron", make_plain_ron("HijackNode"))
                .unwrap(),
        );

        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(AssetPlugin::inline()),
        )
        .add_plugins(ScriptPlugin::new().with_static_module("hijack_test", |sapp| {
            sapp.register_behavior::<HijackOnDestroy>("test::HijackOnDestroy");
        }));

        let mut built = app.build().unwrap();
        built
            .world()
            .resource::<FileSystem>()
            .unwrap()
            .mount(StorageDomain::Assets, 0, mem);
        built.run_startup().unwrap();

        let _scene_a = built
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .load_async_str("levels/a.rscene.ron", SceneLoadOptions::default())
            .unwrap();

        for _ in 0..10 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
        }

        // Scene B must be active — hijack.rscene.ron must NOT have been loaded.
        let mgr = built.world().resource::<SceneManager>().unwrap();
        let active = mgr.active_scene().expect("scene B should be active");
        let path = mgr
            .context(active)
            .and_then(|c| c.source_path.as_ref())
            .map(ToString::to_string);
        assert_eq!(path.as_deref(), Some("assets://levels/b.rscene.ron"));
        assert!(mgr.transition_state().is_idle());

        built.shutdown().unwrap();
    }

    #[test]
    fn p2_script_reload_scene_reloads_from_source_path() {
        use std::sync::{Arc, atomic::{AtomicU32, Ordering}};
        use replicant_app::PluginGroup;
        use replicant_io::{FileSystem, MemoryBackend, StorageDomain};
        use crate::plugins::{AssetPlugin, TaskPoolPlugin};
        use crate::scene::{SceneLoadOptions, register_builtin_scene_types};

        static SPAWN_COUNT: AtomicU32 = AtomicU32::new(0);
        static DESTROY_COUNT: AtomicU32 = AtomicU32::new(0);
        SPAWN_COUNT.store(0, Ordering::SeqCst);
        DESTROY_COUNT.store(0, Ordering::SeqCst);

        #[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptProperties)]
        struct ReloadOnce;

        impl ScriptBehavior for ReloadOnce {
            fn on_spawn(&mut self, _ctx: &mut ScriptContext<'_>) {
                SPAWN_COUNT.fetch_add(1, Ordering::SeqCst);
            }

            fn on_update(&mut self, ctx: &mut ScriptContext<'_>, _dt: f32) {
                if SPAWN_COUNT.load(Ordering::SeqCst) == 1 && !ctx.is_scene_transitioning() {
                    ctx.reload_scene();
                }
            }

            fn on_destroy(&mut self, _ctx: &mut ScriptContext<'_>) {
                DESTROY_COUNT.fetch_add(1, Ordering::SeqCst);
            }
        }

        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();
        let ron = {
            let mut w = World::new();
            let e = spawn_spatial(&mut w, Transform::IDENTITY);
            w.add_component(e, Name::new("Reloader")).unwrap();
            let data = ScriptData::new()
                .with_behavior("test::ReloadOnce", &ReloadOnce)
                .unwrap();
            w.add_component(e, data).unwrap();
            save_world_to_ron(&w, &reg, &SaveOptions::default())
                .unwrap()
                .into_bytes()
        };

        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("levels/stage.rscene.ron", ron)
                .unwrap(),
        );

        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(AssetPlugin::inline()),
        )
        .add_plugins(ScriptPlugin::new().with_static_module("reload_test", |sapp| {
            sapp.register_behavior::<ReloadOnce>("test::ReloadOnce");
        }));

        let mut built = app.build().unwrap();
        built
            .world()
            .resource::<FileSystem>()
            .unwrap()
            .mount(StorageDomain::Assets, 0, mem);
        built.run_startup().unwrap();

        let _initial = built
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .load_async_str("levels/stage.rscene.ron", SceneLoadOptions::default())
            .unwrap();

        for _ in 0..10 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
        }

        assert_eq!(SPAWN_COUNT.load(Ordering::SeqCst), 2);
        assert_eq!(DESTROY_COUNT.load(Ordering::SeqCst), 1);

        built.shutdown().unwrap();
    }

    #[test]
    fn fixed_update_latches_just_pressed_across_high_fps_frames_without_double_firing() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use replicant_app::PluginGroup;
        use replicant_platform::InputBinding;
        use crate::plugins::{AssetPlugin, MinimalPlugins};

        static FIXED_PRESS_COUNT: AtomicUsize = AtomicUsize::new(0);
        FIXED_PRESS_COUNT.store(0, Ordering::SeqCst);

        #[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptProperties)]
        struct JumpCounter;

        impl ScriptBehavior for JumpCounter {
            fn on_fixed_update(&mut self, ctx: &mut ScriptContext<'_>, _dt: f32) {
                if ctx.is_action_just_pressed("jump") {
                    FIXED_PRESS_COUNT.fetch_add(1, Ordering::SeqCst);
                }
            }
        }

        let mut app = App::new();
        app.add_plugins(MinimalPlugins.set(AssetPlugin::inline()))
            .add_plugins(ScriptPlugin::new().with_static_module("fixed_input_test", |sapp| {
                sapp.register_behavior::<JumpCounter>("test::JumpCounter");
            }));

        let mut actions = ActionMap::new();
        actions.bind_action("jump", InputBinding::Key(KeyCode::ControlLeft));
        app.insert_resource(actions);
        app.insert_resource(InputState::new());

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();

        let e = spawn_spatial(built.world_mut(), Transform::IDENTITY);
        built
            .world_mut()
            .add_component(
                e,
                ScriptData::new()
                    .with_behavior("test::JumpCounter", &JumpCounter)
                    .unwrap(),
            )
            .unwrap();

        let win = WindowId::new(1, 0);

        // High-FPS frame 1 (4ms < 16.67ms): press Ctrl -> FixedUpdate does NOT run this frame.
        if let Some(input) = built.world_mut().resource_mut::<InputState>() {
            input.begin_frame();
            input.apply_event(&InputEvent::Key {
                window: win,
                physical_key: KeyCode::ControlLeft,
                pressed: true,
                repeat: false,
            });
        }
        built.update_with_delta(Duration::from_millis(4)).unwrap();
        assert_eq!(FIXED_PRESS_COUNT.load(Ordering::SeqCst), 0);

        // High-FPS frames 2..5 (4ms each): InputState::begin_frame() clears per-frame edge state,
        // yet FixedUpdate still receives the latched press exactly once when it finally ticks.
        for _ in 0..4 {
            if let Some(input) = built.world_mut().resource_mut::<InputState>() {
                input.begin_frame();
            }
            built.update_with_delta(Duration::from_millis(4)).unwrap();
        }
        assert_eq!(
            FIXED_PRESS_COUNT.load(Ordering::SeqCst),
            1,
            "latched just_pressed must survive high-FPS frames until the next FixedUpdate tick"
        );

        // Lag-spike frame (40ms = 2 FixedUpdate ticks): a fresh press must fire ONCE, not twice.
        if let Some(input) = built.world_mut().resource_mut::<InputState>() {
            input.begin_frame();
            input.apply_event(&InputEvent::Key {
                window: win,
                physical_key: KeyCode::ControlLeft,
                pressed: false,
                repeat: false,
            });
            input.apply_event(&InputEvent::Key {
                window: win,
                physical_key: KeyCode::ControlLeft,
                pressed: true,
                repeat: false,
            });
        }
        built.update_with_delta(Duration::from_millis(40)).unwrap();
        assert_eq!(
            FIXED_PRESS_COUNT.load(Ordering::SeqCst),
            2,
            "multi-step FixedUpdate frame must consume just_pressed only once"
        );

        built.shutdown().unwrap();
    }
}
