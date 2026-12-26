use std::collections::HashSet;
use std::sync::Mutex;

use cerberus::ecs::{Entity, Has, QueryView, StaleEntityError, World};
use cerberus::scheduler::Local;
use glam::Mat4;

use super::manager::{SceneId, SceneMember, entity_is_simulating};
use super::serialization::SceneError;
use super::transform::{GlobalTransform, Transform, TransformCache};

/// Entity slice chunk size used when fanning out Pass 1 of [`propagate_transforms_system`]
/// across the active Cerberus `TaskPool`.
pub const PARALLEL_TRANSFORM_CHUNK_SIZE: usize = 1024;

/// Points a child entity to its parent in the scene transform hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Parent(pub Entity);

impl Parent {
    #[inline]
    #[must_use]
    pub const fn entity(self) -> Entity {
        self.0
    }
}

/// Ordered list of direct child entities owned by a parent in the scene transform hierarchy.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Children(pub Vec<Entity>);

impl Children {
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[Entity] {
        &self.0
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, Entity> {
        self.0.iter()
    }
}

/// Spawns an entity with paired local [`Transform`], initialized [`GlobalTransform`],
/// and clean root [`TransformCache`].
pub fn spawn_spatial(world: &mut World, transform: Transform) -> Entity {
    let entity = world.spawn();
    world
        .add_component(entity, transform)
        .expect("freshly spawned entity must be alive");
    world
        .add_component(entity, GlobalTransform::from(transform))
        .expect("freshly spawned entity must be alive");
    world
        .add_component(entity, TransformCache::from_root(transform))
        .expect("freshly spawned entity must be alive");
    entity
}

/// Returns `true` if `candidate` is `ancestor` or a descendant of `ancestor` in the
/// [`Parent`] chain.
///
/// Includes a bounded step count so a pre-existing corrupted cycle cannot loop indefinitely.
#[must_use]
pub fn is_descendant_or_self(world: &World, ancestor: Entity, candidate: Entity) -> bool {
    let max_steps = world.entity_records().len();
    let mut current = Some(candidate);
    let mut steps = 0usize;
    while let Some(entity) = current {
        if entity == ancestor {
            return true;
        }
        steps += 1;
        if steps > max_steps {
            return false;
        }
        current = world.get::<Parent>(entity).map(|p| p.entity());
    }
    false
}

/// Attaches `child` under `parent`, keeping [`Parent`] and [`Children`] components synchronized.
///
/// Detaches `child` from any previous parent first. Setting an entity as its own parent or
/// under one of its own descendants (which would introduce a cycle) is a no-op that returns
/// `Ok(())`.
///
/// If `child` and `parent` belong to different non-persistent managed scenes, this is also
/// rejected as a no-op to preserve per-scene isolation (use [`try_set_parent`] for an explicit
/// [`SceneError::CrossSceneParenting`] error, or [`set_parent_cross_scene`] to opt in).
pub fn set_parent(world: &mut World, child: Entity, parent: Entity) -> Result<(), StaleEntityError> {
    if has_cross_scene_conflict(world, child, parent).is_some() {
        return Ok(());
    }
    set_parent_cross_scene(world, child, parent)
}

/// Like [`set_parent`], but returns [`SceneError::CrossSceneParenting`] if `child` and `parent`
/// belong to different non-persistent managed scenes.
pub fn try_set_parent(world: &mut World, child: Entity, parent: Entity) -> Result<(), SceneError> {
    if let Some((child_scene, parent_scene)) = has_cross_scene_conflict(world, child, parent) {
        return Err(SceneError::CrossSceneParenting {
            child,
            child_scene,
            parent,
            parent_scene,
        });
    }
    set_parent_cross_scene(world, child, parent)?;
    Ok(())
}

/// Attaches `child` under `parent` without enforcing per-scene [`SceneMember`] boundaries.
pub fn set_parent_cross_scene(
    world: &mut World,
    child: Entity,
    parent: Entity,
) -> Result<(), StaleEntityError> {
    if is_descendant_or_self(world, child, parent) {
        return Ok(());
    }

    let old_parent = world.get::<Parent>(child).copied();
    if old_parent == Some(Parent(parent)) {
        return Ok(());
    }

    // Validate `parent` is alive and ensure it owns a `Children` component before mutating `child`.
    if world.get::<Children>(parent).is_none() {
        world.add_component(parent, Children::new())?;
    }

    // Validate `child` is alive and set its `Parent`.
    world.add_component(child, Parent(parent))?;

    if let Some(old) = old_parent {
        remove_child_entry(world, old.0, child);
    }

    if let Some(children) = world.get_mut::<Children>(parent)
        && !children.0.contains(&child)
    {
        children.0.push(child);
    }

    Ok(())
}

fn has_cross_scene_conflict(
    world: &World,
    child: Entity,
    parent: Entity,
) -> Option<(SceneId, SceneId)> {
    let child_scene = world.get::<SceneMember>(child)?.scene;
    let parent_scene = world.get::<SceneMember>(parent)?.scene;
    if !child_scene.is_persistent()
        && !parent_scene.is_persistent()
        && child_scene != parent_scene
    {
        Some((child_scene, parent_scene))
    } else {
        None
    }
}

/// Detaches `child` from its current [`Parent`] (if any) and removes it from that parent's
/// [`Children`] list. Returns `true` if `child` had a parent.
pub fn remove_parent(world: &mut World, child: Entity) -> bool {
    let Ok(Some(old_parent)) = world.remove_component::<Parent>(child) else {
        return false;
    };
    remove_child_entry(world, old_parent.0, child);
    true
}

fn remove_child_entry(world: &mut World, parent: Entity, child: Entity) {
    if let Some(children) = world.get_mut::<Children>(parent)
        && let Some(pos) = children.0.iter().position(|&c| c == child)
    {
        children.0.remove(pos);
    }
}

/// Computes `entity`'s world-space 4×4 matrix by walking its [`Parent`] chain and composing
/// local [`Transform`]s (falling back to [`GlobalTransform`] when an ancestor has no `Transform`).
///
/// Cycle-safe via a bounded ancestor walk. Useful when local [`Transform`] edits have not yet
/// been propagated to [`GlobalTransform`] by [`propagate_transforms_system`].
#[must_use]
pub fn compute_world_mat4(world: &World, entity: Entity) -> Mat4 {
    let max_steps = world.entity_records().len();
    let mut chain = Vec::new();
    let mut current = Some(entity);
    let mut steps = 0usize;
    while let Some(e) = current {
        chain.push(e);
        steps += 1;
        if steps > max_steps {
            break;
        }
        current = world.get::<Parent>(e).map(|p| p.entity());
    }
    let mut mat = Mat4::IDENTITY;
    for e in chain.into_iter().rev() {
        if let Some(tf) = world.get::<Transform>(e) {
            mat *= tf.to_mat4();
        } else if let Some(gt) = world.get::<GlobalTransform>(e) {
            mat = gt.to_mat4();
        }
    }
    mat
}

/// Returns the world-space 4×4 matrix of `entity`'s [`Parent`], or [`Mat4::IDENTITY`] if
/// `entity` is a root node.
#[must_use]
pub fn parent_world_mat4(world: &World, entity: Entity) -> Mat4 {
    world
        .get::<Parent>(entity)
        .map(|p| compute_world_mat4(world, p.entity()))
        .unwrap_or(Mat4::IDENTITY)
}

/// Worker-eligible system that propagates local [`Transform`]s through [`Parent`]/[`Children`]
/// hierarchies into world-space [`GlobalTransform`]s.
///
/// Uses archetype-level `Has<Parent>` / `Has<Children>` checks, parallel chunked root updates
/// (`QueryView::par_for_each_slices`), and [`TransformCache`] dirty tracking to skip redundant
/// matrix math and [`GlobalTransform`] writes for unchanged entities.
///
/// Must run before [`super::extract_scene_system`] whenever transforms change.
pub fn propagate_transforms_system(
    mut transforms: QueryView<(
        &Transform,
        &mut GlobalTransform,
        Option<&mut TransformCache>,
        Option<&SceneMember>,
        Has<Parent>,
        Has<Children>,
    )>,
    children: QueryView<&Children>,
    mut stack: Local<Vec<(Entity, Mat4, bool)>>,
    mut visited: Local<HashSet<Entity>>,
    mut last_run_tick: Local<u64>,
) {
    stack.clear();
    visited.clear();

    let prev_tick = *last_run_tick;

    // Pass 1: update all roots (archetypes without `Parent`) in parallel chunks.
    // - Non-root archetypes (`has::<Parent>()`) are filtered out in O(1) before chunk splitting.
    // - Flat leaf-root archetypes (`!has::<Parent>() && !has::<Children>()`) are skipped in O(1)
    //   when neither their `Transform`, `TransformCache`, nor `SceneMember` bucket was touched
    //   since `prev_tick`, avoiding both parallel chunk dispatch and any slice reads/writes on
    //   untouched static archetypes.
    // - Entities belonging to paused/inactive managed scenes (`!member.simulating`) are skipped.
    // - Hierarchy roots (`!has::<Parent>() && has::<Children>()`) buffer `(entity, world_mat, dirty)`
    //   per chunk and flush once per chunk to seed Pass 2.
    {
        let root_stack = Mutex::new(&mut *stack);
        transforms.par_for_each_slices_where(
            PARALLEL_TRANSFORM_CHUNK_SIZE,
            |combo| {
                if combo.has::<Parent>() {
                    return false;
                }
                if combo.has::<Children>() {
                    return true;
                }
                combo
                    .change_tick::<Transform>()
                    .is_some_and(|t| t > prev_tick)
                    || combo
                        .change_tick::<TransformCache>()
                        .is_some_and(|t| t > prev_tick)
                    || combo
                        .change_tick::<SceneMember>()
                        .is_some_and(|t| t > prev_tick)
            },
            |entities, (locals, globals, caches, members, _has_parent, has_children)| {
                if !has_children {
                    match caches {
                        Some(caches) => {
                            for (idx, ((local, global), cache)) in locals
                                .iter()
                                .zip(globals.iter_mut())
                                .zip(caches.iter_mut())
                                .enumerate()
                            {
                                if !entity_is_simulating(members.map(|m| &m[idx])) {
                                    continue;
                                }
                                if cache.is_fresh_root(local) {
                                    continue;
                                }
                                *global = GlobalTransform::from_mat4(local.to_mat4());
                                cache.update_root(*local);
                            }
                        }
                        None => {
                            for (idx, (local, global)) in
                                locals.iter().zip(globals.iter_mut()).enumerate()
                            {
                                if !entity_is_simulating(members.map(|m| &m[idx])) {
                                    continue;
                                }
                                *global = GlobalTransform::from_mat4(local.to_mat4());
                            }
                        }
                    }
                    return;
                }

                let mut local_roots = Vec::with_capacity(entities.len());
                match caches {
                    Some(caches) => {
                        for (idx, (((&entity, local), global), cache)) in entities
                            .iter()
                            .zip(locals.iter())
                            .zip(globals.iter_mut())
                            .zip(caches.iter_mut())
                            .enumerate()
                        {
                            if !entity_is_simulating(members.map(|m| &m[idx])) {
                                continue;
                            }
                            if cache.is_fresh_root(local) {
                                local_roots.push((entity, global.to_mat4(), false));
                            } else {
                                let world_mat = local.to_mat4();
                                *global = GlobalTransform::from_mat4(world_mat);
                                cache.update_root(*local);
                                local_roots.push((entity, world_mat, true));
                            }
                        }
                    }
                    None => {
                        for (idx, ((&entity, local), global)) in entities
                            .iter()
                            .zip(locals.iter())
                            .zip(globals.iter_mut())
                            .enumerate()
                        {
                            if !entity_is_simulating(members.map(|m| &m[idx])) {
                                continue;
                            }
                            let world_mat = local.to_mat4();
                            *global = GlobalTransform::from_mat4(world_mat);
                            local_roots.push((entity, world_mat, true));
                        }
                    }
                }

                if !local_roots.is_empty() {
                    root_stack
                        .lock()
                        .expect("transform root stack mutex poisoned")
                        .extend_from_slice(&local_roots);
                }
            },
        );
    }

    // Pass 2: iterative top-down DFS through `Children`, skipping matrix math and
    // `GlobalTransform` writes for clean subtrees while guarding against accidental cycles
    // and stale entity handles.
    while let Some((parent_entity, parent_mat, parent_dirty)) = stack.pop() {
        if !visited.insert(parent_entity) {
            continue;
        }
        let Some(child_list) = children.get_ref(parent_entity) else {
            continue;
        };
        for &child in child_list.as_slice() {
            if let Some((local, global, cache, member, _, child_has_children)) =
                transforms.get(child)
            {
                if !entity_is_simulating(member) {
                    continue;
                }
                let dirty = parent_dirty
                    || cache
                        .as_deref()
                        .is_none_or(|c| !c.is_fresh_child(local, parent_entity));
                if dirty {
                    let world_mat = parent_mat * local.to_mat4();
                    *global = GlobalTransform::from_mat4(world_mat);
                    if let Some(c) = cache {
                        c.update_child(*local, parent_entity);
                    }
                    if child_has_children {
                        stack.push((child, world_mat, true));
                    }
                } else if child_has_children {
                    stack.push((child, global.to_mat4(), false));
                }
            } else if children.get_ref(child).is_some() {
                // Non-spatial intermediate node: pass parent transform through and mark
                // dirty=true so reparenting a non-spatial group always updates descendants.
                stack.push((child, parent_mat, true));
            }
        }
    }

    // Safe to record after Pass 1 & Pass 2 because this system held `&Transform` and
    // `Option<&mut TransformCache>` for its entire duration—no concurrent writer could
    // have mutated either component in between.
    *last_run_tick = transforms.change_tick();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_parent_rejects_cycles_and_is_descendant_or_self_works() {
        let mut world = World::new();
        let root = spawn_spatial(&mut world, Transform::IDENTITY);
        let child = spawn_spatial(&mut world, Transform::IDENTITY);
        let grandchild = spawn_spatial(&mut world, Transform::IDENTITY);
        let unrelated = spawn_spatial(&mut world, Transform::IDENTITY);

        set_parent(&mut world, child, root).unwrap();
        set_parent(&mut world, grandchild, child).unwrap();

        assert!(is_descendant_or_self(&world, root, root));
        assert!(is_descendant_or_self(&world, root, child));
        assert!(is_descendant_or_self(&world, root, grandchild));
        assert!(!is_descendant_or_self(&world, root, unrelated));
        assert!(!is_descendant_or_self(&world, grandchild, root));

        // Attempt to create a cycle: root -> grandchild -> child -> root.
        set_parent(&mut world, root, grandchild).unwrap();
        assert_eq!(world.get::<Parent>(root), None);
        assert_eq!(world.get::<Parent>(child), Some(&Parent(root)));
        assert_eq!(world.get::<Parent>(grandchild), Some(&Parent(child)));
        assert!(
            world
                .get::<Children>(grandchild)
                .is_none_or(|c| !c.as_slice().contains(&root))
        );
    }
}
