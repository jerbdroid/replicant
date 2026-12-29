//! Concrete reversible scene editing commands (spawn, delete, reparent, component edits).

use std::any::Any;

use cerberus::ecs::{Entity, World};
use glam::{Mat4, Vec2, Vec3};
use replicant::scene::{Camera, DirectionalLight, PointLight, SpotLight};
use replicant::{
    AmbientLight2d, AssetServer, Camera2d, Children, Color, DeserializeContext, EntityMap, Name,
    Parent, PointLight2d, SaveOptions, SceneAssignment, SceneDocument, SceneId, SceneManager,
    SceneMember, SceneTypeRegistry, SceneValue, SortOrder2d, SortingLayer, SpawnOptions, Sprite,
    Transform, UnknownTypePolicy, compute_relative_mat4, remove_parent, save_world, set_parent,
    spawn_scene, spawn_scene_with_assets, spawn_spatial,
};

use super::EditorCommand;
use crate::registry::ComponentDomain;

/// Built-in 2D, 3D, and shared entity creation presets for the Hierarchy toolbar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntityPreset {
    Empty,
    Sprite2d,
    Circle2d,
    Triangle2d,
    Hexagon2d,
    Camera2d,
    PointLight2d,
    SpotLight2d,
    FrustumLight2d,
    Camera3d,
    DirectionalLight,
    PointLight3d,
    SpotLight3d,
}

impl EntityPreset {
    #[must_use]
    pub const fn default_name(self) -> &'static str {
        match self {
            Self::Empty => "Entity",
            Self::Sprite2d => "Sprite",
            Self::Circle2d => "Circle",
            Self::Triangle2d => "Triangle",
            Self::Hexagon2d => "Hexagon",
            Self::Camera2d => "Camera2D",
            Self::PointLight2d => "PointLight2D",
            Self::SpotLight2d => "SpotLight2D",
            Self::FrustumLight2d => "FrustumLight2D",
            Self::Camera3d => "Camera3D",
            Self::DirectionalLight => "DirectionalLight",
            Self::PointLight3d => "PointLight",
            Self::SpotLight3d => "SpotLight",
        }
    }

    #[must_use]
    pub const fn domain(self) -> ComponentDomain {
        match self {
            Self::Empty => ComponentDomain::Shared,
            Self::Sprite2d
            | Self::Circle2d
            | Self::Triangle2d
            | Self::Hexagon2d
            | Self::Camera2d
            | Self::PointLight2d
            | Self::SpotLight2d
            | Self::FrustumLight2d => ComponentDomain::Only2D,
            Self::Camera3d
            | Self::DirectionalLight
            | Self::PointLight3d
            | Self::SpotLight3d => ComponentDomain::Only3D,
        }
    }
}

/// Spawns a new entity from an [`EntityPreset`], optionally parented under `parent` and
/// registered into `scene`.
pub struct SpawnEntityCommand {
    preset: EntityPreset,
    name: String,
    parent: Option<Entity>,
    scene: Option<SceneId>,
    spawned: Option<Entity>,
}

impl SpawnEntityCommand {
    #[must_use]
    pub fn new(preset: EntityPreset, name: impl Into<String>, parent: Option<Entity>) -> Self {
        Self {
            preset,
            name: name.into(),
            parent,
            scene: None,
            spawned: None,
        }
    }

    #[must_use]
    pub const fn with_scene(mut self, scene: SceneId) -> Self {
        self.scene = Some(scene);
        self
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
            EntityPreset::Circle2d => {
                world
                    .add_component(
                        entity,
                        Sprite::circle(0.5, Color::rgba(235, 89, 115, 255)),
                    )
                    .map_err(|e| format!("{e:?}"))?;
                world
                    .add_component(entity, SortOrder2d::new(SortingLayer::default(), 0))
                    .map_err(|e| format!("{e:?}"))?;
            }
            EntityPreset::Triangle2d => {
                world
                    .add_component(
                        entity,
                        Sprite::triangle(Vec2::splat(1.0), Color::rgba(92, 199, 122, 255)),
                    )
                    .map_err(|e| format!("{e:?}"))?;
                world
                    .add_component(entity, SortOrder2d::new(SortingLayer::default(), 0))
                    .map_err(|e| format!("{e:?}"))?;
            }
            EntityPreset::Hexagon2d => {
                world
                    .add_component(
                        entity,
                        Sprite::hexagon(0.5, true, Color::rgba(167, 139, 250, 255)),
                    )
                    .map_err(|e| format!("{e:?}"))?;
                world
                    .add_component(entity, SortOrder2d::new(SortingLayer::default(), 0))
                    .map_err(|e| format!("{e:?}"))?;
            }
            EntityPreset::Camera2d => {
                let mut cam = Camera2d::pixels_per_unit(32.0, 1.0);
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
            EntityPreset::SpotLight2d => {
                world
                    .add_component(entity, PointLight2d::flashlight())
                    .map_err(|e| format!("{e:?}"))?;
            }
            EntityPreset::FrustumLight2d => {
                world
                    .add_component(entity, PointLight2d::headlight())
                    .map_err(|e| format!("{e:?}"))?;
            }
            EntityPreset::Camera3d => {
                let mut cam = Camera::default();
                cam.active = false;
                world
                    .add_component(entity, cam)
                    .map_err(|e| format!("{e:?}"))?;
            }
            EntityPreset::DirectionalLight => {
                world
                    .add_component(entity, DirectionalLight::default())
                    .map_err(|e| format!("{e:?}"))?;
            }
            EntityPreset::PointLight3d => {
                world
                    .add_component(entity, PointLight::default())
                    .map_err(|e| format!("{e:?}"))?;
            }
            EntityPreset::SpotLight3d => {
                world
                    .add_component(entity, SpotLight::default())
                    .map_err(|e| format!("{e:?}"))?;
            }
        }

        if let Some(scene_id) = self.scene
            && let Some(mut mgr) = world.remove_resource::<SceneManager>()
        {
            let res = mgr.register_entity(world, entity, scene_id);
            world.insert_resource(mgr);
            res.map_err(|e| e.to_string())?;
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

/// Spawns a [`replicant::PrefabInstance`] from a `.rprefab.ron` asset path into `scene`
/// (optionally parented under `parent`) as a single undoable command.
pub struct SpawnPrefabCommand {
    prefab_path: String,
    parent: Option<Entity>,
    scene: SceneId,
    reset_root_to_identity: bool,
    spawned: Option<Entity>,
}

impl SpawnPrefabCommand {
    #[must_use]
    pub fn new(
        prefab_path: impl Into<String>,
        parent: Option<Entity>,
        scene: SceneId,
        reset_root_to_identity: bool,
    ) -> Self {
        Self {
            prefab_path: prefab_path.into(),
            parent,
            scene,
            reset_root_to_identity,
            spawned: None,
        }
    }

    #[must_use]
    pub fn spawned_entity(&self) -> Option<Entity> {
        self.spawned
    }
}

impl EditorCommand for SpawnPrefabCommand {
    fn description(&self) -> &str {
        "Spawn Prefab"
    }

    fn apply(&mut self, world: &mut World) -> Result<(), String> {
        let reg = world
            .resource::<SceneTypeRegistry>()
            .cloned()
            .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
        let doc = SceneDocument {
            version: replicant::SCENE_FORMAT_VERSION,
            resources: std::collections::BTreeMap::new(),
            entities: vec![replicant::SerializedEntity {
                id: replicant::SceneEntityId::new(1),
                parent: None,
                prefab: Some(replicant::PrefabRef {
                    path: self.prefab_path.clone(),
                    overrides: Vec::new(),
                }),
                components: std::collections::BTreeMap::new(),
            }],
        };

        let mut opts = SpawnOptions::default().with_unknown_policy(UnknownTypePolicy::Ignore);
        opts.load_resources = false;
        if let Some(mgr) = world.resource::<SceneManager>()
            && let Some(ctx) = mgr.context(self.scene)
        {
            opts = opts.with_scene_assignment(SceneAssignment::new(
                self.scene,
                ctx.layer,
                ctx.should_simulate(),
                ctx.should_render(),
            ));
        }
        if let Some(parent) = self.parent
            && world.is_alive(parent)
        {
            opts = opts.with_parent(parent);
        }

        let spawned = if let Some(mut asset_server) = world.remove_resource::<AssetServer>() {
            let fs = world.resource::<replicant::FileSystem>();
            let deps = crate::host::preload_scene_prefabs_sync(
                &doc.entities,
                &mut asset_server,
                fs,
                None,
            );
            let res = match deps {
                Ok(ref d) => spawn_scene_with_assets(
                    world,
                    &reg,
                    &doc,
                    &opts,
                    &asset_server,
                    Some(d),
                    None,
                )
                .map_err(|e| e.to_string()),
                Err(e) => Err(e),
            };
            world.insert_resource(asset_server);
            res?
        } else {
            return Err("AssetServer missing".to_string());
        };

        let root = *spawned
            .roots
            .first()
            .ok_or_else(|| "Prefab did not spawn a root entity".to_string())?;
        if self.reset_root_to_identity
            && let Some(tf) = world.get_mut::<Transform>(root)
        {
            *tf = Transform::IDENTITY;
        }
        replicant::invalidate_subtree_transform_caches(world, root);
        self.spawned = Some(root);
        Ok(())
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if let Some(root) = self.spawned.take()
            && world.is_alive(root)
        {
            destroy_subtree(world, root);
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
    scene: Option<SceneId>,
    snapshot: Option<SceneDocument>,
}

impl DeleteEntityCommand {
    #[must_use]
    pub fn new(target: Entity) -> Self {
        Self {
            target,
            parent: None,
            scene: None,
            snapshot: None,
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
        self.scene = world.get::<SceneMember>(self.target).map(|m| m.scene);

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
        if let Some(scene_id) = self.scene
            && let Some(mgr) = world.resource::<SceneManager>()
            && let Some(ctx) = mgr.context(scene_id)
        {
            opts = opts.with_scene_assignment(SceneAssignment::new(
                scene_id,
                ctx.layer,
                ctx.should_simulate(),
                ctx.should_render(),
            ));
        }
        if let Some(parent) = self.parent
            && world.is_alive(parent)
        {
            opts = opts.with_parent(parent);
        }
        let spawned = if let Some(mut asset_server) = world.remove_resource::<AssetServer>() {
            let fs = world.resource::<replicant::FileSystem>();
            let deps = crate::host::preload_scene_prefabs_sync(
                &doc.entities,
                &mut asset_server,
                fs,
                None,
            );
            let res = match deps {
                Ok(ref d) => spawn_scene_with_assets(
                    world,
                    &reg,
                    doc,
                    &opts,
                    &asset_server,
                    Some(d),
                    None,
                )
                .map_err(|e| e.to_string()),
                Err(e) => Err(e),
            };
            world.insert_resource(asset_server);
            res?
        } else {
            spawn_scene(world, &reg, doc, &opts).map_err(|e| e.to_string())?
        };
        if let Some(&root) = spawned.roots.first() {
            self.target = root;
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
        Self::preserving_relative_transform(world, entity, new_parent, None).0
    }

    /// Computes a `ReparentEntityCommand` preserving `entity`'s transform relative to
    /// `origin_root` (`None` = scene space, `Some(root)` = Entity Focus Mode origin space).
    ///
    /// Returns `(command, warning)`:
    /// - If the target parent has a singular (non-invertible) transform, falls back to keeping
    ///   `entity`'s existing local [`Transform`] and returns a non-fatal warning.
    /// - If reparenting across non-uniformly scaled rotated parents introduces shear (which TRS
    ///   cannot represent exactly), decomposes via TRS approximation and returns a non-fatal note.
    #[must_use]
    pub fn preserving_relative_transform(
        world: &World,
        entity: Entity,
        new_parent: Option<Entity>,
        origin_root: Option<Entity>,
    ) -> (Self, Option<String>) {
        let old_parent = world.get::<Parent>(entity).map(|p| p.entity());
        let mut cmd = Self::new(entity, old_parent, new_parent);
        let Some(old_tf) = world.get::<Transform>(entity).copied() else {
            return (cmd, None);
        };

        let Ok(child_mat) = compute_relative_mat4(world, entity, origin_root) else {
            return (cmd, None);
        };
        let parent_mat = match new_parent {
            Some(p) => match compute_relative_mat4(world, p, origin_root) {
                Ok(m) => m,
                Err(_) => return (cmd, None),
            },
            None => Mat4::IDENTITY,
        };
        if parent_mat.determinant().abs() <= 1e-8 {
            return (
                cmd,
                Some("Target parent has singular scale; kept local transform".to_string()),
            );
        }
        let local_mat = parent_mat.inverse() * child_mat;
        let (scale, rotation, translation) = local_mat.to_scale_rotation_translation();
        if !scale.is_finite() || !rotation.is_finite() || !translation.is_finite() {
            return (
                cmd,
                Some("Reparent transform could not be decomposed; kept local transform".to_string()),
            );
        }
        let reconstructed = Mat4::from_scale_rotation_translation(scale, rotation, translation);
        let warning = if !local_mat.abs_diff_eq(reconstructed, 1e-3) {
            Some("Reparenting introduced shear; approximated as TRS transform".to_string())
        } else {
            None
        };
        cmd.old_transform = Some(old_tf);
        cmd.new_transform = Some(Transform {
            translation,
            rotation,
            scale,
        });
        (cmd, warning)
    }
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

/// Atomically shifts `root`'s origin (pivot) by `local_delta` in `root`'s local coordinate
/// space while counter-shifting all direct spatial [`Children`] by `-local_delta` so every
/// child preserves its exact scene-space world transform.
pub struct RecenterOriginCommand {
    root: Entity,
    before_root: Transform,
    after_root: Transform,
    children_before_after: Vec<(Entity, Transform, Transform)>,
}

impl RecenterOriginCommand {
    /// Constructs a [`RecenterOriginCommand`] shifting `root`'s local origin by `local_delta`.
    pub fn from_local_delta(
        world: &World,
        root: Entity,
        local_delta: Vec3,
    ) -> Result<Self, String> {
        if !world.is_alive(root) {
            return Err("Target entity is not alive".to_string());
        }
        let before_root = *world
            .get::<Transform>(root)
            .ok_or_else(|| "Target entity has no Transform component".to_string())?;
        let parent_space_shift = before_root.rotation * (before_root.scale * local_delta);
        let after_root = Transform {
            translation: before_root.translation + parent_space_shift,
            ..before_root
        };

        let mut children_before_after = Vec::new();
        if let Some(children) = world.get::<Children>(root) {
            for &child in children.as_slice() {
                if world.is_alive(child)
                    && let Some(&before_child) = world.get::<Transform>(child)
                {
                    let after_child = Transform {
                        translation: before_child.translation - local_delta,
                        ..before_child
                    };
                    children_before_after.push((child, before_child, after_child));
                }
            }
        }

        Ok(Self {
            root,
            before_root,
            after_root,
            children_before_after,
        })
    }
}

impl EditorCommand for RecenterOriginCommand {
    fn description(&self) -> &str {
        "Recenter Origin"
    }

    fn apply(&mut self, world: &mut World) -> Result<(), String> {
        if let Some(tf) = world.get_mut::<Transform>(self.root) {
            *tf = self.after_root;
        } else {
            return Err("Root entity has no Transform component".to_string());
        }
        for &(child, _, after_tf) in &self.children_before_after {
            if let Some(tf) = world.get_mut::<Transform>(child) {
                *tf = after_tf;
            }
        }
        Ok(())
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        if let Some(tf) = world.get_mut::<Transform>(self.root) {
            *tf = self.before_root;
        } else {
            return Err("Root entity has no Transform component".to_string());
        }
        for &(child, before_tf, _) in &self.children_before_after {
            if let Some(tf) = world.get_mut::<Transform>(child) {
                *tf = before_tf;
            }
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

/// Generic undoable command that sets, adds, or removes any ECS component `T`.
///
/// Consecutive edits on the same entity (when both `after` values are `Some`) coalesce into
/// a single undo entry.
pub struct SetComponentCommand<T: cerberus::ecs::Component + Clone + Send + 'static> {
    entity: Entity,
    label: &'static str,
    before: Option<T>,
    after: Option<T>,
}

impl<T: cerberus::ecs::Component + Clone + Send + 'static> SetComponentCommand<T> {
    #[must_use]
    pub fn new(entity: Entity, before: Option<T>, after: Option<T>) -> Self {
        Self {
            entity,
            label: "Edit Component",
            before,
            after,
        }
    }

    #[must_use]
    pub const fn with_label(mut self, label: &'static str) -> Self {
        self.label = label;
        self
    }
}

impl<T: cerberus::ecs::Component + Clone + Send + 'static> EditorCommand for SetComponentCommand<T> {
    fn description(&self) -> &str {
        self.label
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

/// Updates an entity's [`Name`] component, coalescing consecutive edits on the same entity.
pub type SetNameCommand = SetComponentCommand<Name>;

/// Updates an entity's [`Sprite`] component, coalescing consecutive edits on the same entity.
pub type SetSpriteCommand = SetComponentCommand<Sprite>;

/// Atomically updates an entity's [`Transform`] and [`Sprite::custom_size`] as a single undoable
/// operation (used by opposite-edge-pinned 2D sprite resize gizmos).
pub struct ResizeSpriteCommand {
    entity: Entity,
    before_tf: Transform,
    after_tf: Transform,
    before_size: Option<Vec2>,
    after_size: Option<Vec2>,
}

impl ResizeSpriteCommand {
    #[must_use]
    pub fn new(
        entity: Entity,
        before_tf: Transform,
        after_tf: Transform,
        before_size: Option<Vec2>,
        after_size: Option<Vec2>,
    ) -> Self {
        Self {
            entity,
            before_tf,
            after_tf,
            before_size,
            after_size,
        }
    }

    fn apply_state(
        world: &mut World,
        entity: Entity,
        tf_val: Transform,
        size_val: Option<Vec2>,
    ) -> Result<(), String> {
        if !world.is_alive(entity) {
            return Err("Entity is no longer alive".to_string());
        }
        let mut updated = false;
        if let Some(tf) = world.get_mut::<Transform>(entity) {
            *tf = tf_val;
            updated = true;
        }
        if let Some(sprite) = world.get_mut::<Sprite>(entity) {
            sprite.custom_size = size_val;
            updated = true;
        }
        if updated {
            Ok(())
        } else {
            Err("Entity has neither Transform nor Sprite component".to_string())
        }
    }
}

impl EditorCommand for ResizeSpriteCommand {
    fn description(&self) -> &str {
        "Resize Sprite"
    }

    fn apply(&mut self, world: &mut World) -> Result<(), String> {
        Self::apply_state(world, self.entity, self.after_tf, self.after_size)
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        Self::apply_state(world, self.entity, self.before_tf, self.before_size)
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn try_merge(&mut self, newer: &mut dyn EditorCommand) -> bool {
        if let Some(other) = newer.as_any_mut().downcast_mut::<Self>()
            && other.entity == self.entity
        {
            self.after_tf = other.after_tf;
            self.after_size = other.after_size;
            return true;
        }
        false
    }
}

/// Updates an entity's [`SortOrder2d`] component.
pub type SetSortOrder2dCommand = SetComponentCommand<SortOrder2d>;

/// Updates an entity's [`PointLight2d`] component.
pub type SetPointLight2dCommand = SetComponentCommand<PointLight2d>;

/// Updates an entity's [`Camera2d`] component.
pub type SetCamera2dCommand = SetComponentCommand<Camera2d>;

/// Updates a scene's [`AmbientLight2d`] resource stored on [`SceneManager`].
pub struct SetAmbientLight2dCommand {
    scene: SceneId,
    before: AmbientLight2d,
    after: AmbientLight2d,
}

impl SetAmbientLight2dCommand {
    #[must_use]
    pub const fn new(scene: SceneId, before: AmbientLight2d, after: AmbientLight2d) -> Self {
        Self {
            scene,
            before,
            after,
        }
    }

    fn apply_state(world: &mut World, scene: SceneId, value: AmbientLight2d) -> Result<(), String> {
        let mgr = world
            .resource_mut::<SceneManager>()
            .ok_or_else(|| "SceneManager missing".to_string())?;
        let ctx = mgr
            .context_mut(scene)
            .ok_or_else(|| format!("Scene {scene:?} not found"))?;
        ctx.ambient_2d = value;
        Ok(())
    }
}

impl EditorCommand for SetAmbientLight2dCommand {
    fn description(&self) -> &str {
        "Edit AmbientLight2d"
    }

    fn apply(&mut self, world: &mut World) -> Result<(), String> {
        Self::apply_state(world, self.scene, self.after)
    }

    fn undo(&mut self, world: &mut World) -> Result<(), String> {
        Self::apply_state(world, self.scene, self.before)
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn try_merge(&mut self, newer: &mut dyn EditorCommand) -> bool {
        if let Some(other) = newer.as_any_mut().downcast_mut::<Self>()
            && other.scene == self.scene
        {
            self.after = other.after;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frustum_light_2d_preset_spawns_headlight_frustum_in_2d_domain() {
        assert_eq!(EntityPreset::FrustumLight2d.default_name(), "FrustumLight2D");
        assert_eq!(EntityPreset::FrustumLight2d.domain(), ComponentDomain::Only2D);

        let mut world = World::new();
        let mut cmd = SpawnEntityCommand::new(EntityPreset::FrustumLight2d, "Headlight", None);
        cmd.apply(&mut world).unwrap();
        let entity = cmd.spawned_entity().expect("spawned entity");
        let light = world
            .get::<PointLight2d>(entity)
            .expect("PointLight2d component");
        assert!(light.is_spot());
        assert!(light.is_frustum());
        assert!(light.aperture_width > 0.0);

        cmd.undo(&mut world).unwrap();
        assert!(!world.is_alive(entity));
    }

    #[test]
    fn set_ambient_light_2d_command_applies_undoes_and_merges() {
        let mut world = World::new();
        let mut mgr = SceneManager::new();
        let scene_id = mgr
            .create_empty("Main", replicant::IsolationPolicy::Dedicated)
            .unwrap();
        world.insert_resource(mgr);

        let before = AmbientLight2d::default();
        let mid = AmbientLight2d::new([0.2, 0.3, 0.4], 0.5).with_exposure(1.2);
        let after = AmbientLight2d::new([0.6, 0.7, 0.8], 0.9).with_exposure(1.5);

        let mut cmd1 = SetAmbientLight2dCommand::new(scene_id, before, mid);
        cmd1.apply(&mut world).unwrap();
        assert_eq!(
            world
                .resource::<SceneManager>()
                .unwrap()
                .context(scene_id)
                .unwrap()
                .ambient_2d,
            mid
        );

        let mut cmd2 = SetAmbientLight2dCommand::new(scene_id, mid, after);
        assert!(cmd1.try_merge(&mut cmd2));
        cmd1.apply(&mut world).unwrap();
        assert_eq!(
            world
                .resource::<SceneManager>()
                .unwrap()
                .context(scene_id)
                .unwrap()
                .ambient_2d,
            after
        );

        cmd1.undo(&mut world).unwrap();
        assert_eq!(
            world
                .resource::<SceneManager>()
                .unwrap()
                .context(scene_id)
                .unwrap()
                .ambient_2d,
            before
        );
    }
}
