use std::collections::HashSet;
use std::fmt;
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

/// Errors returned by origin-relative hierarchy transform queries ([`compute_relative_mat4`] and
/// [`parent_relative_mat4`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HierarchyTransformError {
    /// The requested `origin_root` is not alive in the world.
    OriginRootNotAlive(Entity),
    /// The target `entity` is not alive in the world.
    EntityNotAlive(Entity),
    /// `entity` is neither `origin_root` nor a descendant of `origin_root`.
    EntityOutsideOriginSubtree { entity: Entity, origin_root: Entity },
    /// `entity`'s [`Parent`] component points to a dead/stale entity.
    BrokenParentLink { entity: Entity, parent: Entity },
    /// A cycle was encountered while walking [`Parent`] links.
    ParentCycle(Entity),
    /// A parent matrix inversion was requested, but the matrix is singular/non-invertible.
    NonInvertibleParentTransform(Entity),
}

impl fmt::Display for HierarchyTransformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OriginRootNotAlive(root) => write!(f, "origin root {root:?} is not alive"),
            Self::EntityNotAlive(entity) => write!(f, "entity {entity:?} is not alive"),
            Self::EntityOutsideOriginSubtree {
                entity,
                origin_root,
            } => write!(
                f,
                "entity {entity:?} is outside origin root {origin_root:?}'s subtree"
            ),
            Self::BrokenParentLink { entity, parent } => {
                write!(f, "entity {entity:?} has dead parent {parent:?}")
            }
            Self::ParentCycle(entity) => {
                write!(f, "parent cycle detected while walking from {entity:?}")
            }
            Self::NonInvertibleParentTransform(entity) => {
                write!(f, "parent transform for {entity:?} is non-invertible")
            }
        }
    }
}

impl std::error::Error for HierarchyTransformError {}

/// Shared top-down DFS traversal contract for origin-relative subtree projection.
///
/// Pins `root` to [`Mat4::IDENTITY`] and composes each descendant's local [`Transform`]
/// top-down (`parent_mat * local.to_mat4()`), avoiding matrix inversion entirely.
///
/// Non-conventional spatial configurations follow one deterministic contract:
/// - **Non-spatial `root`** (has `Children`, no `Transform`): treated as `Mat4::IDENTITY`.
/// - **Non-spatial intermediate descendant** (has `Children`, no `Transform`): passes
///   `parent_mat` through unchanged to its children.
/// - **Descendant without `Transform`** (including one with only `GlobalTransform`): visited
///   with `parent_mat`.
/// - **Entity with `Transform` and no `GlobalTransform`**: composes `Transform` for children;
///   callers decide whether to write `GlobalTransform`.
/// - **Cycles**: guarded by `visited`.
pub fn walk_subtree_relative_with<FGetTf, FGetChildren, FVisit>(
    root: Entity,
    mut get_transform: FGetTf,
    mut get_children: FGetChildren,
    mut visit: FVisit,
    stack: &mut Vec<(Entity, Mat4)>,
    visited: &mut HashSet<Entity>,
) where
    FGetTf: FnMut(Entity) -> Option<Transform>,
    FGetChildren: FnMut(Entity, &mut Vec<Entity>),
    FVisit: FnMut(Entity, Mat4),
{
    stack.clear();
    visited.clear();

    if !visited.insert(root) {
        return;
    }

    // Focus root is always pinned to identity in origin-relative space.
    visit(root, Mat4::IDENTITY);

    let mut child_buf = Vec::new();
    get_children(root, &mut child_buf);
    for &child in child_buf.iter().rev() {
        stack.push((child, Mat4::IDENTITY));
    }

    while let Some((entity, parent_mat)) = stack.pop() {
        if !visited.insert(entity) {
            continue;
        }
        let mat = match get_transform(entity) {
            Some(tf) => parent_mat * tf.to_mat4(),
            None => parent_mat,
        };
        visit(entity, mat);

        child_buf.clear();
        get_children(entity, &mut child_buf);
        for &child in child_buf.iter().rev() {
            stack.push((child, mat));
        }
    }
}

/// Traverses `root` and all live [`Children`] descendants in `world`, invoking `visit(entity, mat)`
/// with each entity's 4×4 matrix relative to `root` (`root` pinned to [`Mat4::IDENTITY`]).
pub fn walk_subtree_relative<F>(world: &World, root: Entity, visit: F)
where
    F: FnMut(Entity, Mat4),
{
    if !world.is_alive(root) {
        return;
    }
    let mut stack = Vec::new();
    let mut visited = HashSet::new();
    walk_subtree_relative_with(
        root,
        |e| world.get::<Transform>(e).copied(),
        |e, out| {
            if let Some(children) = world.get::<Children>(e) {
                for &child in children.as_slice() {
                    if world.is_alive(child) {
                        out.push(child);
                    }
                }
            }
        },
        visit,
        &mut stack,
        &mut visited,
    );
}

/// Computes `entity`'s 4×4 matrix relative to `origin_root` (treating `origin_root` itself as
/// [`Mat4::IDENTITY`]). When `origin_root` is `None`, computes the scene-space world matrix.
///
/// Unlike [`compute_world_mat4`], returns a typed [`HierarchyTransformError`] when `entity` or
/// `origin_root` is dead, when `entity` does not belong to `origin_root`'s subtree, or when a
/// broken parent link or cycle is detected.
pub fn compute_relative_mat4(
    world: &World,
    entity: Entity,
    origin_root: Option<Entity>,
) -> Result<Mat4, HierarchyTransformError> {
    if let Some(root) = origin_root
        && !world.is_alive(root)
    {
        return Err(HierarchyTransformError::OriginRootNotAlive(root));
    }
    if !world.is_alive(entity) {
        return Err(HierarchyTransformError::EntityNotAlive(entity));
    }
    if origin_root == Some(entity) {
        return Ok(Mat4::IDENTITY);
    }

    let mut chain = Vec::new();
    let mut visited = HashSet::new();
    let mut current = entity;
    let mut reached_origin = origin_root.is_none();

    loop {
        if !visited.insert(current) {
            return Err(HierarchyTransformError::ParentCycle(current));
        }
        chain.push(current);

        match world.get::<Parent>(current) {
            Some(p) => {
                let parent = p.entity();
                if !world.is_alive(parent) {
                    return Err(HierarchyTransformError::BrokenParentLink {
                        entity: current,
                        parent,
                    });
                }
                if origin_root == Some(parent) {
                    reached_origin = true;
                    break;
                }
                current = parent;
            }
            None => break,
        }
    }

    if !reached_origin {
        return Err(HierarchyTransformError::EntityOutsideOriginSubtree {
            entity,
            origin_root: origin_root.expect("origin_root must be Some when !reached_origin"),
        });
    }

    let mut mat = Mat4::IDENTITY;
    for e in chain.into_iter().rev() {
        if let Some(tf) = world.get::<Transform>(e) {
            mat *= tf.to_mat4();
        } else if origin_root.is_none()
            && let Some(gt) = world.get::<GlobalTransform>(e)
        {
            mat = gt.to_mat4();
        }
    }
    Ok(mat)
}

/// Returns `entity`'s parent 4×4 matrix relative to `origin_root` (or [`Mat4::IDENTITY`] when
/// `entity == origin_root`, or when `origin_root` is `None` and `entity` has no [`Parent`]).
pub fn parent_relative_mat4(
    world: &World,
    entity: Entity,
    origin_root: Option<Entity>,
) -> Result<Mat4, HierarchyTransformError> {
    if let Some(root) = origin_root
        && !world.is_alive(root)
    {
        return Err(HierarchyTransformError::OriginRootNotAlive(root));
    }
    if !world.is_alive(entity) {
        return Err(HierarchyTransformError::EntityNotAlive(entity));
    }
    if origin_root == Some(entity) {
        return Ok(Mat4::IDENTITY);
    }

    match world.get::<Parent>(entity) {
        Some(p) => {
            let parent = p.entity();
            if !world.is_alive(parent) {
                return Err(HierarchyTransformError::BrokenParentLink { entity, parent });
            }
            compute_relative_mat4(world, parent, origin_root)
        }
        None => match origin_root {
            Some(root) => Err(HierarchyTransformError::EntityOutsideOriginSubtree {
                entity,
                origin_root: root,
            }),
            None => Ok(Mat4::IDENTITY),
        },
    }
}

/// Invalidates [`TransformCache`] across `root` and all of its live [`Children`] descendants so
/// the next [`propagate_transforms_system`] pass recomputes authoritative scene-space
/// [`GlobalTransform`]s (and bumps change ticks for downstream bounds/spatial systems).
pub fn invalidate_subtree_transform_caches(world: &mut World, root: Entity) {
    if !world.is_alive(root) {
        return;
    }
    let mut stack = vec![root];
    let mut visited = HashSet::new();
    while let Some(entity) = stack.pop() {
        if !visited.insert(entity) || !world.is_alive(entity) {
            continue;
        }
        if let Some(cache) = world.get_mut::<TransformCache>(entity) {
            cache.invalidate();
        }
        if let Some(children) = world.get::<Children>(entity) {
            for &child in children.as_slice() {
                if world.is_alive(child) {
                    stack.push(child);
                }
            }
        }
    }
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

    #[test]
    fn compute_relative_mat4_handles_rotated_non_uniform_and_singular_roots() {
        use glam::{Quat, Vec3};

        let mut world = World::new();
        let outer = spawn_spatial(
            &mut world,
            Transform {
                translation: Vec3::new(100.0, -50.0, 0.0),
                rotation: Quat::from_rotation_z(0.7),
                scale: Vec3::new(2.0, 0.5, 1.0),
            },
        );
        let focus_root = spawn_spatial(
            &mut world,
            Transform {
                translation: Vec3::new(10.0, 5.0, 0.0),
                rotation: Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
                scale: Vec3::new(3.0, 0.25, 1.0),
            },
        );
        let child_tf = Transform {
            translation: Vec3::new(2.0, 3.0, 0.0),
            rotation: Quat::from_rotation_z(0.3),
            scale: Vec3::new(1.5, 2.0, 1.0),
        };
        let child = spawn_spatial(&mut world, child_tf);
        let grandchild_tf = Transform::from_xyz(-1.0, 4.0, 0.0);
        let grandchild = spawn_spatial(&mut world, grandchild_tf);

        set_parent(&mut world, focus_root, outer).unwrap();
        set_parent(&mut world, child, focus_root).unwrap();
        set_parent(&mut world, grandchild, child).unwrap();

        // Focus root itself is identity in its own origin space.
        assert_eq!(
            compute_relative_mat4(&world, focus_root, Some(focus_root)).unwrap(),
            Mat4::IDENTITY
        );
        assert_eq!(
            parent_relative_mat4(&world, child, Some(focus_root)).unwrap(),
            Mat4::IDENTITY
        );

        let expected_child = child_tf.to_mat4();
        let actual_child = compute_relative_mat4(&world, child, Some(focus_root)).unwrap();
        assert!(actual_child.abs_diff_eq(expected_child, 1e-5));

        let expected_grandchild = child_tf.to_mat4() * grandchild_tf.to_mat4();
        let actual_grandchild =
            compute_relative_mat4(&world, grandchild, Some(focus_root)).unwrap();
        assert!(actual_grandchild.abs_diff_eq(expected_grandchild, 1e-5));
        assert!(
            parent_relative_mat4(&world, grandchild, Some(focus_root))
                .unwrap()
                .abs_diff_eq(expected_child, 1e-5)
        );

        // Singular scale (0.0) on focus_root still produces exact finite child matrices.
        world.get_mut::<Transform>(focus_root).unwrap().scale = Vec3::ZERO;
        let singular_child = compute_relative_mat4(&world, child, Some(focus_root)).unwrap();
        assert!(singular_child.is_finite());
        assert!(singular_child.abs_diff_eq(expected_child, 1e-5));
    }

    #[test]
    fn compute_relative_mat4_returns_typed_errors_for_invalid_relationships() {
        let mut world = World::new();
        let root = spawn_spatial(&mut world, Transform::IDENTITY);
        let outside = spawn_spatial(&mut world, Transform::IDENTITY);
        let dead = spawn_spatial(&mut world, Transform::IDENTITY);
        assert!(world.destroy(dead));

        assert_eq!(
            compute_relative_mat4(&world, outside, Some(root)),
            Err(HierarchyTransformError::EntityOutsideOriginSubtree {
                entity: outside,
                origin_root: root,
            })
        );
        assert_eq!(
            parent_relative_mat4(&world, outside, Some(root)),
            Err(HierarchyTransformError::EntityOutsideOriginSubtree {
                entity: outside,
                origin_root: root,
            })
        );
        assert_eq!(
            compute_relative_mat4(&world, dead, Some(root)),
            Err(HierarchyTransformError::EntityNotAlive(dead))
        );
        assert_eq!(
            compute_relative_mat4(&world, root, Some(dead)),
            Err(HierarchyTransformError::OriginRootNotAlive(dead))
        );

        // Broken parent link: child points to a despawned parent.
        let orphan_parent = spawn_spatial(&mut world, Transform::IDENTITY);
        let broken_child = spawn_spatial(&mut world, Transform::IDENTITY);
        set_parent(&mut world, broken_child, orphan_parent).unwrap();
        assert!(world.destroy(orphan_parent));
        assert_eq!(
            compute_relative_mat4(&world, broken_child, None),
            Err(HierarchyTransformError::BrokenParentLink {
                entity: broken_child,
                parent: orphan_parent,
            })
        );
    }

    #[test]
    fn walk_subtree_relative_handles_non_spatial_nodes_and_transform_only_entities() {
        use glam::Vec3;

        let mut world = World::new();
        // Non-spatial focus root (no Transform / GlobalTransform).
        let group_root = world.spawn();
        // Entity with Transform only (no GlobalTransform).
        let tf_only = world.spawn();
        world
            .add_component(tf_only, Transform::from_xyz(3.0, 4.0, 0.0))
            .unwrap();
        // Non-spatial intermediate node.
        let mid_group = world.spawn();
        // Spatial leaf under mid_group.
        let leaf = spawn_spatial(&mut world, Transform::from_xyz(1.0, -2.0, 0.0));
        // GlobalTransform-only leaf (no Transform).
        let gtf_only = world.spawn();
        world
            .add_component(gtf_only, GlobalTransform::IDENTITY)
            .unwrap();

        set_parent(&mut world, tf_only, group_root).unwrap();
        set_parent(&mut world, mid_group, tf_only).unwrap();
        set_parent(&mut world, leaf, mid_group).unwrap();
        set_parent(&mut world, gtf_only, mid_group).unwrap();

        let mut visited = std::collections::HashMap::new();
        walk_subtree_relative(&world, group_root, |e, mat| {
            visited.insert(e, mat);
        });

        assert_eq!(visited.get(&group_root), Some(&Mat4::IDENTITY));
        assert!(
            visited
                .get(&tf_only)
                .unwrap()
                .w_axis
                .truncate()
                .abs_diff_eq(Vec3::new(3.0, 4.0, 0.0), 1e-5)
        );
        assert!(
            visited
                .get(&mid_group)
                .unwrap()
                .w_axis
                .truncate()
                .abs_diff_eq(Vec3::new(3.0, 4.0, 0.0), 1e-5)
        );
        assert!(
            visited
                .get(&leaf)
                .unwrap()
                .w_axis
                .truncate()
                .abs_diff_eq(Vec3::new(4.0, 2.0, 0.0), 1e-5)
        );
        assert!(
            visited
                .get(&gtf_only)
                .unwrap()
                .w_axis
                .truncate()
                .abs_diff_eq(Vec3::new(3.0, 4.0, 0.0), 1e-5)
        );
    }

    #[test]
    fn invalidate_subtree_transform_caches_marks_root_and_descendants_dirty() {
        let mut world = World::new();
        let root = spawn_spatial(&mut world, Transform::from_xyz(1.0, 0.0, 0.0));
        let child = spawn_spatial(&mut world, Transform::from_xyz(2.0, 0.0, 0.0));
        set_parent(&mut world, child, root).unwrap();

        assert!(world.get::<TransformCache>(root).unwrap().is_valid());
        assert!(world.get::<TransformCache>(child).unwrap().is_valid());

        invalidate_subtree_transform_caches(&mut world, root);

        assert!(!world.get::<TransformCache>(root).unwrap().is_valid());
        assert!(!world.get::<TransformCache>(child).unwrap().is_valid());
    }
}
