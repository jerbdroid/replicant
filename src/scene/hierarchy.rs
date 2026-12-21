use std::collections::HashSet;

use cerberus::ecs::{Entity, QueryView, StaleEntityError, World};
use cerberus::scheduler::Local;
use glam::Mat4;

use super::transform::{GlobalTransform, Transform};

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

/// Spawns an entity with paired local [`Transform`] and initialized [`GlobalTransform`].
pub fn spawn_spatial(world: &mut World, transform: Transform) -> Entity {
    let entity = world.spawn();
    world
        .add_component(entity, transform)
        .expect("freshly spawned entity must be alive");
    world
        .add_component(entity, GlobalTransform::from(transform))
        .expect("freshly spawned entity must be alive");
    entity
}

/// Attaches `child` under `parent`, keeping [`Parent`] and [`Children`] components synchronized.
///
/// Detaches `child` from any previous parent first. Setting an entity as its own parent is a
/// no-op that returns `Ok(())`.
pub fn set_parent(world: &mut World, child: Entity, parent: Entity) -> Result<(), StaleEntityError> {
    if child == parent {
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

/// Worker-eligible system that propagates local [`Transform`]s through [`Parent`]/[`Children`]
/// hierarchies into world-space [`GlobalTransform`]s.
///
/// Must run before [`super::extract_scene_system`] whenever transforms change.
pub fn propagate_transforms_system(
    mut transforms: QueryView<(&Transform, &mut GlobalTransform)>,
    parents: QueryView<&Parent>,
    children: QueryView<&Children>,
    mut stack: Local<Vec<(Entity, Mat4)>>,
    mut visited: Local<HashSet<Entity>>,
) {
    stack.clear();
    visited.clear();

    // Pass 1: update all roots (entities without a `Parent`) in tight slice order and seed
    // the top-down traversal stack for any root that has `Children`.
    transforms.for_each_slices(|entities, (locals, globals)| {
        for ((&entity, local), global) in entities
            .iter()
            .zip(locals.iter())
            .zip(globals.iter_mut())
        {
            if parents.get_ref(entity).is_none() {
                let world_mat = local.to_mat4();
                *global = GlobalTransform::from_mat4(world_mat);
                if children.get_ref(entity).is_some() {
                    stack.push((entity, world_mat));
                }
            }
        }
    });

    // Pass 2: iterative top-down DFS through `Children`, guarding against accidental cycles
    // and stale entity handles.
    while let Some((parent_entity, parent_mat)) = stack.pop() {
        if !visited.insert(parent_entity) {
            continue;
        }
        let Some(child_list) = children.get_ref(parent_entity) else {
            continue;
        };
        for &child in child_list.as_slice() {
            let child_mat = if let Some((local, global)) = transforms.get(child) {
                let world_mat = parent_mat * local.to_mat4();
                *global = GlobalTransform::from_mat4(world_mat);
                world_mat
            } else {
                // Non-spatial intermediate node: pass parent transform through unchanged.
                parent_mat
            };
            if children.get_ref(child).is_some() {
                stack.push((child, child_mat));
            }
        }
    }
}
