//! Concrete reversible scene editing commands (spawn, delete, reparent, component edits).

use std::any::Any;

use cerberus::ecs::{Entity, World};
use glam::{Mat4, Vec2};
use replicant::{
    Camera2d, Children, Color, DeserializeContext, EntityMap, GlobalTransform, Name, Parent,
    PointLight2d, SaveOptions, SceneDocument, SceneTypeRegistry, SceneValue, SortOrder2d,
    SortingLayer, SpawnOptions, Sprite, Transform, UnknownTypePolicy, remove_parent, save_world,
    set_parent, spawn_scene, spawn_spatial,
};

use super::EditorCommand;

/// Built-in 2D/spatial entity creation presets for the Hierarchy toolbar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntityPreset {
    Empty,
    Sprite2d,
    Camera2d,
    PointLight2d,
}

impl EntityPreset {
    #[must_use]
    pub const fn default_name(self) -> &'static str {
        match self {
            Self::Empty => "Entity",
            Self::Sprite2d => "Sprite",
            Self::Camera2d => "Camera2D",
            Self::PointLight2d => "PointLight2D",
        }
    }
}

/// Spawns a new entity from an [`EntityPreset`], optionally parented under `parent`.
pub struct SpawnEntityCommand {
    preset: EntityPreset,
    name: String,
    parent: Option<Entity>,
    spawned: Option<Entity>,
}

impl SpawnEntityCommand {
    #[must_use]
    pub fn new(preset: EntityPreset, name: impl Into<String>, parent: Option<Entity>) -> Self {
        Self {
            preset,
            name: name.into(),
            parent,
            spawned: None,
        }
    }

    #[must_use]
    pub fn spawned_entity(&self) -> Option<Entity> {
        self.spawned
    }
}

impl EditorCommand for SpawnEntityCommand {
    fn description(&self) -> &str {
        "Spawn Entity"
    }

    fn apply(&mut self, world: &mut World) -> Result<(), String> {
        let entity = spawn_spatial(world, Transform::IDENTITY);
        world
            .add_component(entity, Name::new(self.name.clone()))
            .map_err(|e| format!("{e:?}"))?;

        match self.preset {
            EntityPreset::Empty => {}
            EntityPreset::Sprite2d => {
                world
                    .add_component(
                        entity,
                        Sprite::solid(Vec2::splat(1.0), Color::rgba(120, 190, 250, 255)),
                    )
                    .map_err(|e| format!("{e:?}"))?;
                world
                    .add_component(entity, SortOrder2d::new(SortingLayer::default(), 0))
                    .map_err(|e| format!("{e:?}"))?;
            }
            EntityPreset::Camera2d => {
                let mut cam = Camera2d::default();
                cam.active = false;
                world
                    .add_component(entity, cam)
                    .map_err(|e| format!("{e:?}"))?;
            }
            EntityPreset::PointLight2d => {
                world
                    .add_component(entity, PointLight2d::default())
                    .map_err(|e| format!("{e:?}"))?;
            }
        }

        if let Some(parent) = self.parent
            && world.is_alive(parent)
        {
            set_parent(world, entity, parent).map_err(|e| format!("{e:?}"))?;
        }

        self.spawned = Some(entity);
        Ok(())
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if let Some(entity) = self.spawned.take()
            && world.is_alive(entity)
        {
            destroy_subtree(world, entity);
        }
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Deletes an entity and its `Children` subtree, snapshotting it via [`SceneDocument`] for undo.
pub struct DeleteEntityCommand {
    target: Entity,
    parent: Option<Entity>,
    snapshot: Option<SceneDocument>,
    sprite_snapshot: Option<Sprite>,
}

impl DeleteEntityCommand {
    #[must_use]
    pub fn new(target: Entity) -> Self {
        Self {
            target,
            parent: None,
            snapshot: None,
            sprite_snapshot: None,
        }
    }
}

impl EditorCommand for DeleteEntityCommand {
    fn description(&self) -> &str {
        "Delete Entity"
    }

    fn apply(&mut self, world: &mut World) -> Result<(), String> {
        if !world.is_alive(self.target) {
            return Err("Target entity is no longer alive".to_string());
        }
        self.parent = world.get::<Parent>(self.target).map(|p| p.entity());
        self.sprite_snapshot = world.get::<Sprite>(self.target).cloned();

        let reg = world
            .resource::<SceneTypeRegistry>()
            .cloned()
            .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
        let doc = save_world(world, &reg, &SaveOptions::subtree(self.target))
            .map_err(|e| e.to_string())?;
        self.snapshot = Some(doc);

        destroy_subtree(world, self.target);
        Ok(())
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        let Some(doc) = self.snapshot.as_ref() else {
            return Ok(());
        };
        let reg = world
            .resource::<SceneTypeRegistry>()
            .cloned()
            .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
        let mut opts = SpawnOptions::default().with_unknown_policy(UnknownTypePolicy::Ignore);
        opts.load_resources = false;
        if let Some(parent) = self.parent
            && world.is_alive(parent)
        {
            opts = opts.with_parent(parent);
        }
        let spawned = spawn_scene(world, &reg, doc, &opts).map_err(|e| e.to_string())?;
        if let Some(&root) = spawned.roots.first() {
            self.target = root;
            if let Some(sprite) = self.sprite_snapshot.clone()
                && !world.has::<Sprite>(root)
            {
                let _ = world.add_component(root, sprite);
            }
        }
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Reparents an entity to a new parent (or detaches it to root when `new_parent` is `None`),
/// optionally adjusting its local [`Transform`] so its world-space transform is preserved.
pub struct ReparentEntityCommand {
    entity: Entity,
    old_parent: Option<Entity>,
    new_parent: Option<Entity>,
    old_transform: Option<Transform>,
    new_transform: Option<Transform>,
}

impl ReparentEntityCommand {
    #[must_use]
    pub fn new(entity: Entity, old_parent: Option<Entity>, new_parent: Option<Entity>) -> Self {
        Self {
            entity,
            old_parent,
            new_parent,
            old_transform: None,
            new_transform: None,
        }
    }

    #[must_use]
    pub fn with_preserved_world_transform(
        mut self,
        old_transform: Transform,
        new_transform: Transform,
    ) -> Self {
        self.old_transform = Some(old_transform);
        self.new_transform = Some(new_transform);
        self
    }

    /// Computes a `ReparentEntityCommand` that preserves `entity`'s current world-space
    /// [`Transform`] when reparented under `new_parent` (falling back to local-preserving if the
    /// parent matrix is non-invertible or the entity has no `Transform`).
    #[must_use]
    pub fn preserving_world_transform(
        world: &World,
        entity: Entity,
        new_parent: Option<Entity>,
    ) -> Self {
        let old_parent = world.get::<Parent>(entity).map(|p| p.entity());
        let mut cmd = Self::new(entity, old_parent, new_parent);
        let Some(old_tf) = world.get::<Transform>(entity).copied() else {
            return cmd;
        };

        let child_world = compute_world_mat4(world, entity);
        let parent_world = new_parent
            .map(|p| compute_world_mat4(world, p))
            .unwrap_or(Mat4::IDENTITY);
        if parent_world.determinant().abs() <= 1e-8 {
            return cmd;
        }
        let local_mat = parent_world.inverse() * child_world;
        let (scale, rotation, translation) = local_mat.to_scale_rotation_translation();
        if !scale.is_finite() || !rotation.is_finite() || !translation.is_finite() {
            return cmd;
        }
        cmd.old_transform = Some(old_tf);
        cmd.new_transform = Some(Transform {
            translation,
            rotation,
            scale,
        });
        cmd
    }
}

fn compute_world_mat4(world: &World, entity: Entity) -> Mat4 {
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

impl EditorCommand for ReparentEntityCommand {
    fn description(&self) -> &str {
        "Reparent Entity"
    }

    fn apply(&mut self, world: &mut World) -> Result<(), String> {
        match self.new_parent {
            Some(parent) => set_parent(world, self.entity, parent).map_err(|e| format!("{e:?}"))?,
            None => {
                remove_parent(world, self.entity);
            }
        }
        if let Some(new_tf) = self.new_transform
            && let Some(tf) = world.get_mut::<Transform>(self.entity)
        {
            *tf = new_tf;
        }
        Ok(())
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        match self.old_parent {
            Some(parent) => set_parent(world, self.entity, parent).map_err(|e| format!("{e:?}"))?,
            None => {
                remove_parent(world, self.entity);
            }
        }
        if let Some(old_tf) = self.old_transform
            && let Some(tf) = world.get_mut::<Transform>(self.entity)
        {
            *tf = old_tf;
        }
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Updates an entity's [`Transform`], coalescing consecutive edits on the same entity.
pub struct SetTransformCommand {
    entity: Entity,
    before: Transform,
    after: Transform,
}

impl SetTransformCommand {
    #[must_use]
    pub fn new(entity: Entity, before: Transform, after: Transform) -> Self {
        Self {
            entity,
            before,
            after,
        }
    }
}

impl EditorCommand for SetTransformCommand {
    fn description(&self) -> &str {
        "Edit Transform"
    }

    fn apply(&mut self, world: &mut World) -> Result<(), String> {
        if let Some(tf) = world.get_mut::<Transform>(self.entity) {
            *tf = self.after;
            Ok(())
        } else {
            Err("Entity has no Transform component".to_string())
        }
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if let Some(tf) = world.get_mut::<Transform>(self.entity) {
            *tf = self.before;
            Ok(())
        } else {
            Err("Entity has no Transform component".to_string())
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn try_merge(&mut self, newer: &mut dyn EditorCommand) -> bool {
        if let Some(other) = newer.as_any_mut().downcast_mut::<Self>()
            && other.entity == self.entity
        {
            self.after = other.after;
            return true;
        }
        false
    }
}

/// Updates an entity's [`Sprite`] component, coalescing consecutive edits on the same entity.
pub struct SetSpriteCommand {
    entity: Entity,
    before: Option<Sprite>,
    after: Option<Sprite>,
}

impl SetSpriteCommand {
    #[must_use]
    pub fn new(entity: Entity, before: Option<Sprite>, after: Option<Sprite>) -> Self {
        Self {
            entity,
            before,
            after,
        }
    }
}

impl EditorCommand for SetSpriteCommand {
    fn description(&self) -> &str {
        "Edit Sprite"
    }

    fn apply(&mut self, world: &mut World) -> Result<(), String> {
        apply_optional_component(world, self.entity, self.after.clone())
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        apply_optional_component(world, self.entity, self.before.clone())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn try_merge(&mut self, newer: &mut dyn EditorCommand) -> bool {
        if let Some(other) = newer.as_any_mut().downcast_mut::<Self>()
            && other.entity == self.entity
            && self.after.is_some()
            && other.after.is_some()
        {
            self.after = other.after.clone();
            return true;
        }
        false
    }
}

/// Updates an entity's [`SortOrder2d`] component.
pub struct SetSortOrder2dCommand {
    entity: Entity,
    before: Option<SortOrder2d>,
    after: Option<SortOrder2d>,
}

impl SetSortOrder2dCommand {
    #[must_use]
    pub fn new(entity: Entity, before: Option<SortOrder2d>, after: Option<SortOrder2d>) -> Self {
        Self {
            entity,
            before,
            after,
        }
    }
}

impl EditorCommand for SetSortOrder2dCommand {
    fn description(&self) -> &str {
        "Edit SortOrder2d"
    }

    fn apply(&mut self, world: &mut World) -> Result<(), String> {
        apply_optional_component(world, self.entity, self.after)
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        apply_optional_component(world, self.entity, self.before)
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn try_merge(&mut self, newer: &mut dyn EditorCommand) -> bool {
        if let Some(other) = newer.as_any_mut().downcast_mut::<Self>()
            && other.entity == self.entity
            && self.after.is_some()
            && other.after.is_some()
        {
            self.after = other.after;
            return true;
        }
        false
    }
}

/// Updates an entity's [`PointLight2d`] component.
pub struct SetPointLight2dCommand {
    entity: Entity,
    before: Option<PointLight2d>,
    after: Option<PointLight2d>,
}

impl SetPointLight2dCommand {
    #[must_use]
    pub fn new(entity: Entity, before: Option<PointLight2d>, after: Option<PointLight2d>) -> Self {
        Self {
            entity,
            before,
            after,
        }
    }
}

impl EditorCommand for SetPointLight2dCommand {
    fn description(&self) -> &str {
        "Edit PointLight2d"
    }

    fn apply(&mut self, world: &mut World) -> Result<(), String> {
        apply_optional_component(world, self.entity, self.after)
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        apply_optional_component(world, self.entity, self.before)
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn try_merge(&mut self, newer: &mut dyn EditorCommand) -> bool {
        if let Some(other) = newer.as_any_mut().downcast_mut::<Self>()
            && other.entity == self.entity
            && self.after.is_some()
            && other.after.is_some()
        {
            self.after = other.after;
            return true;
        }
        false
    }
}

/// Updates an entity's [`Camera2d`] component.
pub struct SetCamera2dCommand {
    entity: Entity,
    before: Option<Camera2d>,
    after: Option<Camera2d>,
}

impl SetCamera2dCommand {
    #[must_use]
    pub fn new(entity: Entity, before: Option<Camera2d>, after: Option<Camera2d>) -> Self {
        Self {
            entity,
            before,
            after,
        }
    }
}

impl EditorCommand for SetCamera2dCommand {
    fn description(&self) -> &str {
        "Edit Camera2d"
    }

    fn apply(&mut self, world: &mut World) -> Result<(), String> {
        apply_optional_component(world, self.entity, self.after.clone())
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        apply_optional_component(world, self.entity, self.before.clone())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn try_merge(&mut self, newer: &mut dyn EditorCommand) -> bool {
        if let Some(other) = newer.as_any_mut().downcast_mut::<Self>()
            && other.entity == self.entity
            && self.after.is_some()
            && other.after.is_some()
        {
            self.after = other.after.clone();
            return true;
        }
        false
    }
}

/// Generic [`SceneValue`]-backed component mutation using [`SceneTypeRegistry`].
///
/// Supports editing, adding (`before = None`), or removing (`after = None`) any component
/// registered in `SceneTypeRegistry`.
pub struct SetComponentValueCommand {
    entity: Entity,
    type_name: String,
    before: Option<SceneValue>,
    after: Option<SceneValue>,
}

impl SetComponentValueCommand {
    #[must_use]
    pub fn new(
        entity: Entity,
        type_name: impl Into<String>,
        before: Option<SceneValue>,
        after: Option<SceneValue>,
    ) -> Self {
        Self {
            entity,
            type_name: type_name.into(),
            before,
            after,
        }
    }

    fn write_value(
        world: &mut World,
        entity: Entity,
        type_name: &str,
        value: Option<&SceneValue>,
    ) -> Result<(), String> {
        let reg = world
            .resource::<SceneTypeRegistry>()
            .and_then(|r| r.component_by_name(type_name).copied())
            .ok_or_else(|| format!("Component `{type_name}` is not registered"))?;

        match value {
            Some(val) => {
                let entity_map = EntityMap::new();
                let ctx = DeserializeContext::new(&entity_map);
                (reg.deserialize)(world, entity, val, &ctx).map_err(|e| e.to_string())
            }
            None => {
                (reg.remove)(world, entity).map_err(|e| e.to_string())?;
                Ok(())
            }
        }
    }
}

impl EditorCommand for SetComponentValueCommand {
    fn description(&self) -> &str {
        "Edit Component"
    }

    fn apply(&mut self, world: &mut World) -> Result<(), String> {
        Self::write_value(world, self.entity, &self.type_name, self.after.as_ref())
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        Self::write_value(world, self.entity, &self.type_name, self.before.as_ref())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn try_merge(&mut self, newer: &mut dyn EditorCommand) -> bool {
        if let Some(other) = newer.as_any_mut().downcast_mut::<Self>()
            && other.entity == self.entity
            && other.type_name == self.type_name
            && self.after.is_some()
            && other.after.is_some()
        {
            self.after = other.after.clone();
            return true;
        }
        false
    }
}

fn apply_optional_component<T: cerberus::ecs::Component>(
    world: &mut World,
    entity: Entity,
    value: Option<T>,
) -> Result<(), String> {
    if !world.is_alive(entity) {
        return Err("Entity is no longer alive".to_string());
    }
    match value {
        Some(v) => {
            if let Some(existing) = world.get_mut::<T>(entity) {
                *existing = v;
            } else {
                world
                    .add_component(entity, v)
                    .map_err(|e| format!("{e:?}"))?;
            }
        }
        None => {
            let _ = world.remove_component::<T>(entity);
        }
    }
    Ok(())
}

fn destroy_subtree(world: &mut World, root: Entity) {
    remove_parent(world, root);
    let mut stack = vec![root];
    let mut order = Vec::new();
    while let Some(e) = stack.pop() {
        if !world.is_alive(e) {
            continue;
        }
        order.push(e);
        if let Some(children) = world.get::<Children>(e) {
            for &child in &children.0 {
                stack.push(child);
            }
        }
    }
    for e in order.into_iter().rev() {
        if world.is_alive(e) {
            world.destroy(e);
        }
    }
}
