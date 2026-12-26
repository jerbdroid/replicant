//! Scene lifecycle execution systems: per-scene clock ticking, async scene loading,
//! state/visibility tag synchronization, entity transfer, and clean teardown.

use std::collections::HashSet;

use cerberus::ecs::{Entity, World};
use cerberus::events::Events;
use cerberus::scheduler::{Res, ResMut};
use replicant_assets::{AssetServer, LoadState};
use replicant_app::Time;

use super::context::SceneState;
use super::isolation::{
    IsolationLayer, SceneAssignment, SceneId, SceneMember, SceneSimulating, SceneVisible,
};
use super::{SceneCommand, SceneEvent, SceneManager, SceneTransitionState};
use crate::scene::hierarchy::{Children, Parent, remove_parent};
use crate::scene::scene_2d::AmbientLight2d;
use crate::scene::serialization::{
    SceneAsset, SceneDocument, SceneTypeRegistry, SpawnMode, SpawnOptions,
    TYPE_NAME_AMBIENT_LIGHT_2D, TYPE_NAME_SCENE_ENVIRONMENT, from_scene_value,
    spawn_scene_with_assets,
};
use crate::scene::serialization::builtins::scene_environment_from_value;

/// Advances [`super::SceneTime`] for every loaded scene in [`SceneState::Active`].
///
/// Scheduled in `PostUpdateSet::SceneSpawn` before [`scene_manager_lifecycle_system`].
pub fn scene_manager_tick_time_system(time: Res<Time>, mut manager: ResMut<SceneManager>) {
    let dt = time.delta();
    let global_paused = time.is_paused();
    for ctx in manager.scenes_mut() {
        if ctx.should_simulate() && !global_paused {
            ctx.time.advance(dt);
        } else {
            // Keep delta zeroed while inactive or paused without clearing elapsed time.
            let was_paused = ctx.time.is_paused();
            ctx.time.set_paused(true);
            ctx.time.advance(dt);
            ctx.time.set_paused(was_paused);
        }
    }
}

/// Exclusive Cerberus system (`&mut World`) that drives [`SceneManager`] lifecycle transitions:
///
/// 1. Starts queued async [`SceneAsset`] loads via [`AssetServer`].
/// 2. Polls in-flight loads and instantiates completed scenes into their isolated [`SceneMember`]
///    layer with per-scene [`SceneEnvironment`] / [`AmbientLight2d`] resources.
/// 3. Applies queued `activate`, `pause`, `deactivate`, `set_visible`, `transfer_entity`, and
///    `unload` commands.
/// 4. Synchronizes [`SceneSimulating`] and [`SceneVisible`] virtual-combo tags and emits
///    [`SceneEvent`] notifications.
pub fn scene_manager_lifecycle_system(world: &mut World) {
    world.register_tag::<SceneSimulating>();
    world.register_tag::<SceneVisible>();

    let Some(mut manager) = world.remove_resource::<SceneManager>() else {
        return;
    };

    let mut emitted_events: Vec<SceneEvent> = std::mem::take(&mut manager.pending_events);

    // 0. If a transition is waiting in `TearingDown` and has been acknowledged (or barrier is disabled),
    //    complete teardown now: unload old scene(s), activate target scene, and emit TransitionCompleted.
    if let SceneTransitionState::TearingDown {
        request_id,
        from,
        to,
        ref target_path,
        session_tag,
    } = manager.transition_state
        && (!manager.teardown_barrier_enabled
            || manager.teardown_acked_request == Some(request_id))
    {
        let target_path = target_path.clone();
        manager.transition_state = SceneTransitionState::Idle;
        manager.teardown_acked_request = None;
        finish_transition_activation(
            world,
            &mut manager,
            request_id,
            from,
            to,
            target_path,
            session_tag,
            &mut emitted_events,
        );
    }

    // 1. Drain commands that start async loads first so inline AssetServer can resolve them.
    let commands: Vec<SceneCommand> = manager.pending_commands.drain(..).collect();
    let mut deferred_commands = Vec::new();

    for cmd in commands {
        match cmd {
            SceneCommand::StartAsyncLoad { id, path, options } => {
                if !manager.is_alive(id) {
                    continue;
                }
                let load_result = world
                    .resource_mut::<AssetServer>()
                    .ok_or_else(|| "AssetServer resource missing".to_string())
                    .map(|server| server.load::<SceneAsset>(path.clone()));

                match load_result {
                    Ok(handle) => {
                        if let Some(ctx) = manager.context_mut(id) {
                            ctx.source_path = Some(path);
                            ctx.asset_handle = Some(handle.clone());
                            ctx.state = SceneState::Loading;
                        }
                        manager.pending_loads.insert(
                            id,
                            super::PendingSceneLoad {
                                handle,
                                options,
                            },
                        );
                    }
                    Err(err) => {
                        if let Some(ctx) = manager.context_mut(id) {
                            ctx.state = SceneState::Failed;
                            ctx.load_error = Some(err.clone());
                        }
                        emitted_events.push(SceneEvent::LoadFailed {
                            id,
                            error: err.clone(),
                        });
                        fail_active_transition_if_matches(
                            &mut manager,
                            id,
                            err,
                            &mut emitted_events,
                        );
                    }
                }
            }
            other => deferred_commands.push(other),
        }
    }

    // 2. Poll in-flight async loads against AssetServer + SceneTypeRegistry.
    if !manager.pending_loads.is_empty()
        && let Some(asset_server) = world.remove_resource::<AssetServer>()
    {
        if let Some(registry) = world.remove_resource::<SceneTypeRegistry>() {
            let ids: Vec<SceneId> = manager.pending_loads.keys().copied().collect();
            for id in ids {
                if !manager.is_alive(id) {
                    manager.pending_loads.remove(&id);
                    continue;
                }
                let Some(pending) = manager.pending_loads.get(&id) else {
                    continue;
                };

                if let Some(LoadState::Failed(err)) = asset_server.state(pending.handle.id()) {
                    let err_msg = err.to_string();
                    manager.pending_loads.remove(&id);
                    if let Some(ctx) = manager.context_mut(id) {
                        ctx.state = SceneState::Failed;
                        ctx.load_error = Some(err_msg.clone());
                    }
                    emitted_events.push(SceneEvent::LoadFailed {
                        id,
                        error: err_msg.clone(),
                    });
                    fail_active_transition_if_matches(
                        &mut manager,
                        id,
                        err_msg,
                        &mut emitted_events,
                    );
                    continue;
                }

                if !asset_server.is_loaded_with_deps(pending.handle.id()) {
                    continue;
                }

                let pending = manager.pending_loads.remove(&id).expect("checked above");
                let Some(asset) = asset_server.get(pending.handle.id()) else {
                    continue;
                };
                let Some(layer) = manager.layer_of(id) else {
                    continue;
                };

                let is_active_transition_target = matches!(
                    manager.transition_state,
                    SceneTransitionState::Loading { to, .. } if to == id
                );

                // Transitions always spawn into Inactive first so teardown barrier can run cleanly.
                let activate_now =
                    !is_active_transition_target && pending.options.activate_on_load;
                let target_state = if activate_now {
                    SceneState::Active
                } else {
                    SceneState::Inactive
                };
                let target_visible =
                    !is_active_transition_target && pending.options.visible_on_load && pending.options.activate_on_load;
                let assignment = SceneAssignment::new(
                    id,
                    layer,
                    target_state.is_simulating(),
                    target_visible,
                );
                let spawn_opts = SpawnOptions {
                    mode: SpawnMode::Additive,
                    // Scene-scoped resources go into SceneContext instead of clobbering global World.
                    load_resources: false,
                    attach_to_parent: None,
                    unknown_policy: pending.options.unknown_policy,
                    scene_assignment: Some(assignment),
                };

                match spawn_scene_with_assets(
                    world,
                    &registry,
                    &asset.document,
                    &spawn_opts,
                    &asset_server,
                    Some(&asset.dependencies),
                    Some(&asset.path),
                ) {
                    Ok(spawned) => {
                        if let Some(ctx) = manager.context_mut(id) {
                            ctx.roots = spawned.roots;
                            ctx.entity_map = spawned.entity_map;
                            ctx.state = target_state;
                            ctx.visible = target_visible;
                            ctx.load_error = None;
                            if pending.options.load_resources {
                                apply_document_scene_resources(&asset.document, ctx);
                            }
                        }
                        if target_state == SceneState::Active {
                            manager.active_scene = Some(id);
                        }
                        emitted_events.push(SceneEvent::Loaded { id, layer });
                        if target_state == SceneState::Active {
                            emitted_events.push(SceneEvent::Activated { id });
                        }
                        if is_active_transition_target {
                            begin_or_finish_transition_teardown(
                                world,
                                &mut manager,
                                &mut emitted_events,
                            );
                        }
                    }
                    Err(err) => {
                        let err_msg = err.to_string();
                        if let Some(ctx) = manager.context_mut(id) {
                            ctx.state = SceneState::Failed;
                            ctx.load_error = Some(err_msg.clone());
                        }
                        emitted_events.push(SceneEvent::LoadFailed {
                            id,
                            error: err_msg.clone(),
                        });
                        fail_active_transition_if_matches(
                            &mut manager,
                            id,
                            err_msg,
                            &mut emitted_events,
                        );
                    }
                }
            }
            world.insert_resource(registry);
        }
        world.insert_resource(asset_server);
    }

    // 3. Apply remaining lifecycle commands in FIFO order.
    for cmd in deferred_commands {
        match cmd {
            SceneCommand::StartAsyncLoad { .. } => unreachable!(),
            SceneCommand::SetState { id, state } => {
                apply_set_state(world, &mut manager, id, state, &mut emitted_events);
            }
            SceneCommand::SetVisible { id, visible } => {
                apply_set_visible(world, &mut manager, id, visible, &mut emitted_events);
            }
            SceneCommand::TransferEntity { entity, target } => {
                let _ = apply_transfer_entity(world, &mut manager, entity, target);
            }
            SceneCommand::Unload { id } => {
                apply_unload(world, &mut manager, id, &mut emitted_events);
            }
        }
    }

    world.insert_resource(manager);

    if !emitted_events.is_empty()
        && let Some(events) = world.resource_mut::<Events<SceneEvent>>()
    {
        for ev in emitted_events {
            events.send(ev);
        }
    }
}

fn fail_active_transition_if_matches(
    manager: &mut SceneManager,
    failed_to: SceneId,
    error: String,
    events: &mut Vec<SceneEvent>,
) {
    let matches_target = matches!(
        manager.transition_state,
        SceneTransitionState::Loading { to, .. } | SceneTransitionState::TearingDown { to, .. }
            if to == failed_to
    );
    if !matches_target {
        return;
    }
    let prev = std::mem::replace(&mut manager.transition_state, SceneTransitionState::Idle);
    manager.teardown_acked_request = None;
    if let SceneTransitionState::Loading {
        request_id,
        from,
        to,
        target_path,
        session_tag,
    }
    | SceneTransitionState::TearingDown {
        request_id,
        from,
        to,
        target_path,
        session_tag,
    } = prev
    {
        events.push(SceneEvent::TransitionFailed {
            request_id,
            from,
            to,
            target_path,
            error,
            session_tag,
        });
    }
}

fn begin_or_finish_transition_teardown(
    world: &mut World,
    manager: &mut SceneManager,
    events: &mut Vec<SceneEvent>,
) {
    let prev = std::mem::replace(&mut manager.transition_state, SceneTransitionState::Idle);
    let SceneTransitionState::Loading {
        request_id,
        from,
        to,
        target_path,
        session_tag,
    } = prev
    else {
        manager.transition_state = prev;
        return;
    };

    // Determine which scenes need to be deactivated/unloaded (explicit `from`, or all other
    // loaded non-persistent scenes when `from` is `None` for strict replacement semantics).
    let scenes_to_replace: Vec<SceneId> = match from {
        Some(from_id) if manager.is_alive(from_id) && from_id != to => vec![from_id],
        Some(_) => Vec::new(),
        None => manager
            .scenes()
            .filter(|c| c.id != to && c.state.is_loaded())
            .map(|c| c.id)
            .collect(),
    };

    if manager.teardown_barrier_enabled && !scenes_to_replace.is_empty() {
        // Barrier step 1: deactivate old scene(s) while keeping `to` Inactive so script runtimes
        // observe the removal and run all `on_destroy` callbacks before `to` activates.
        for old_id in scenes_to_replace {
            apply_set_state(world, manager, old_id, SceneState::Inactive, events);
        }
        manager.teardown_acked_request = None;
        manager.transition_state = SceneTransitionState::TearingDown {
            request_id,
            from,
            to,
            target_path,
            session_tag,
        };
    } else {
        finish_transition_activation(
            world,
            manager,
            request_id,
            from,
            to,
            target_path,
            session_tag,
            events,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_transition_activation(
    world: &mut World,
    manager: &mut SceneManager,
    request_id: super::SceneTransitionId,
    from: Option<SceneId>,
    to: SceneId,
    target_path: replicant_assets::AssetPath,
    session_tag: Option<u64>,
    events: &mut Vec<SceneEvent>,
) {
    let scenes_to_unload: Vec<SceneId> = match from {
        Some(from_id) if from_id != to => vec![from_id],
        Some(_) => Vec::new(),
        None => manager
            .scenes()
            .filter(|c| c.id != to && c.id != SceneId::PERSISTENT)
            .map(|c| c.id)
            .collect(),
    };

    for old_id in scenes_to_unload {
        apply_unload(world, manager, old_id, events);
    }

    apply_set_state(world, manager, to, SceneState::Active, events);
    manager.active_scene = Some(to);
    events.push(SceneEvent::TransitionCompleted {
        request_id,
        from,
        to,
        target_path,
        session_tag,
    });
}

/// Applies built-in scene-scoped resources from `document.resources` into `ctx` without
/// mutating global `World` singletons.
pub(crate) fn apply_document_scene_resources(
    document: &SceneDocument,
    ctx: &mut super::context::SceneContext,
) {
    if let Some(val) = document.resources.get(TYPE_NAME_SCENE_ENVIRONMENT)
        && let Ok(env) = scene_environment_from_value(val)
    {
        ctx.environment_3d = env;
    }
    if let Some(val) = document.resources.get(TYPE_NAME_AMBIENT_LIGHT_2D)
        && let Ok(amb) = from_scene_value::<AmbientLight2d>(val)
    {
        ctx.ambient_2d = amb;
    }
}

fn apply_set_state(
    world: &mut World,
    manager: &mut SceneManager,
    id: SceneId,
    next_state: SceneState,
    events: &mut Vec<SceneEvent>,
) {
    let Some(ctx) = manager.context_mut(id) else {
        return;
    };
    if !ctx.state.is_loaded() {
        return;
    }

    let prev_state = ctx.state;
    ctx.state = next_state;
    match next_state {
        SceneState::Active => {
            ctx.visible = true;
            ctx.time.set_paused(false);
        }
        SceneState::Paused => {
            ctx.time.set_paused(true);
        }
        SceneState::Inactive => {
            ctx.visible = false;
            ctx.time.set_paused(true);
        }
        _ => {}
    }

    let simulating = ctx.should_simulate();
    let visible = ctx.should_render();

    if next_state == SceneState::Active {
        manager.active_scene = Some(id);
    } else if manager.active_scene == Some(id) {
        manager.active_scene = manager.first_active_scene();
    }

    sync_scene_entity_tags(world, id, simulating, visible);

    if prev_state != next_state {
        match next_state {
            SceneState::Active => events.push(SceneEvent::Activated { id }),
            SceneState::Paused => events.push(SceneEvent::Paused { id }),
            _ => {}
        }
    }
}

fn apply_set_visible(
    world: &mut World,
    manager: &mut SceneManager,
    id: SceneId,
    visible: bool,
    events: &mut Vec<SceneEvent>,
) {
    let Some(ctx) = manager.context_mut(id) else {
        return;
    };
    if ctx.visible == visible {
        return;
    }
    ctx.visible = visible;
    let simulating = ctx.should_simulate();
    let effective_visible = ctx.should_render();
    sync_scene_entity_tags(world, id, simulating, effective_visible);
    events.push(SceneEvent::VisibilityChanged { id, visible });
}

fn apply_unload(
    world: &mut World,
    manager: &mut SceneManager,
    id: SceneId,
    events: &mut Vec<SceneEvent>,
) {
    if id.is_persistent() || !manager.is_alive(id) {
        return;
    }

    manager.pending_loads.remove(&id);

    // Collect all alive entities owned by `id`.
    let owned: Vec<Entity> = world
        .entity_records()
        .iter()
        .enumerate()
        .filter_map(|(idx, rec)| {
            if !rec.alive {
                return None;
            }
            let entity = Entity::new(idx as u32, rec.generation);
            world
                .get::<SceneMember>(entity)
                .filter(|m| m.scene == id)
                .map(|_| entity)
        })
        .collect();
    let owned_set: HashSet<Entity> = owned.iter().copied().collect();

    // Detach any cross-scene Parent/Children links before destroying entities.
    for &entity in &owned {
        if let Some(parent) = world.get::<Parent>(entity).copied()
            && !owned_set.contains(&parent.entity())
        {
            remove_parent(world, entity);
        }
        if let Some(children) = world.get::<Children>(entity).cloned() {
            for child in children.as_slice().iter().copied() {
                if !owned_set.contains(&child) {
                    remove_parent(world, child);
                }
            }
        }
    }

    for entity in owned {
        world.destroy(entity);
    }

    if let Some(layer) = manager.remove_slot(id) {
        if manager.active_scene == Some(id) {
            manager.active_scene = manager.first_active_scene();
        }
        events.push(SceneEvent::Unloaded { id, layer });
    }
}

pub(crate) fn apply_transfer_entity(
    world: &mut World,
    manager: &mut SceneManager,
    root: Entity,
    target: SceneId,
) -> Result<(), crate::scene::SceneError> {
    if !world.is_alive(root) {
        return Err(crate::scene::SceneError::StaleEntity(root));
    }
    let (target_layer, target_sim, target_vis) = if target.is_persistent() {
        (IsolationLayer::DEFAULT, true, true)
    } else {
        let ctx = manager
            .context(target)
            .ok_or(crate::scene::SceneError::InvalidScene(target))?;
        (ctx.layer, ctx.should_simulate(), ctx.should_render())
    };

    let old_scene = world.get::<SceneMember>(root).map(|m| m.scene);
    if old_scene == Some(target) {
        return Ok(());
    }

    // Collect `root` and its entire `Children` subtree.
    let mut subtree = Vec::new();
    let mut visited = HashSet::new();
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        if !world.is_alive(e) || !visited.insert(e) {
            continue;
        }
        subtree.push(e);
        if let Some(children) = world.get::<Children>(e) {
            for &c in children.as_slice() {
                stack.push(c);
            }
        }
    }

    // If `root` had a parent in the old scene, detach it so hierarchies do not straddle scenes.
    if let Some(parent) = world.get::<Parent>(root).copied() {
        let parent_scene = world
            .get::<SceneMember>(parent.entity())
            .map(|m| m.scene)
            .unwrap_or(SceneId::PERSISTENT);
        if parent_scene != target {
            remove_parent(world, root);
        }
    }

    world.register_tag::<SceneSimulating>();
    world.register_tag::<SceneVisible>();

    for &entity in &subtree {
        let _ = world.add_component(
            entity,
            SceneMember::with_flags(target, target_layer, target_sim, target_vis),
        );
        set_entity_tag::<SceneSimulating>(world, entity, target_sim);
        set_entity_tag::<SceneVisible>(world, entity, target_vis);
    }

    // Update `roots` tracking in old & target contexts.
    if let Some(old_id) = old_scene
        && let Some(old_ctx) = manager.context_mut(old_id)
    {
        old_ctx.roots.retain(|e| !visited.contains(e));
    }
    if let Some(target_ctx) = manager.context_mut(target)
        && !target_ctx.roots.contains(&root)
    {
        target_ctx.roots.push(root);
    }

    Ok(())
}

pub(crate) fn sync_scene_entity_tags(
    world: &mut World,
    scene_id: SceneId,
    simulating: bool,
    visible: bool,
) {
    let entities: Vec<Entity> = world
        .entity_records()
        .iter()
        .enumerate()
        .filter_map(|(idx, rec)| {
            if !rec.alive {
                return None;
            }
            let entity = Entity::new(idx as u32, rec.generation);
            world
                .get::<SceneMember>(entity)
                .filter(|m| m.scene == scene_id)
                .map(|_| entity)
        })
        .collect();

    for entity in entities {
        if let Some(member) = world.get_mut::<SceneMember>(entity) {
            member.simulating = simulating;
            member.visible = visible;
        }
        set_entity_tag::<SceneSimulating>(world, entity, simulating);
        set_entity_tag::<SceneVisible>(world, entity, visible);
    }
}

pub(crate) fn set_entity_tag<T: cerberus::ecs::Component + Default>(
    world: &mut World,
    entity: Entity,
    enabled: bool,
) {
    let has = world.has::<T>(entity);
    if enabled && !has {
        let _ = world.add_component(entity, T::default());
    } else if !enabled && has {
        let _ = world.remove_component::<T>(entity);
    }
}
