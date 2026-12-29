//! Entity Focus Mode context: tab-owned focus stack, authoring policies,
//! 2D/3D camera & selection snapshots, breadcrumb view model, and synchronized ECS mirrors.
//!
//! Focus Mode is an **editor presentation layer**, not a modification of the scene graph:
//! entering or exiting focus never alters entity identity, ownership, parent links,
//! `SceneMember` state, or authored `Transform` components.

use std::collections::HashSet;

use cerberus::ecs::{Entity, QueryView, World};
use cerberus::scheduler::{Local, Res};
use glam::{Mat4, Quat, Vec2, Vec3};
use replicant::scene::{Svg2d, compute_svg_to_world_affine};
use replicant::{
    AmbientLight2d, AssetPath, AssetServer, Children, GlobalTransform, Name, Parent,
    PrefabInstance, SceneId, SceneManager, Sprite, SystemSet, Transform, walk_subtree_relative,
    walk_subtree_relative_with,
};

use crate::host::mode::EditorMode;
use crate::viewport::{EditorCamera2d, resolve_sprite_world_size};

/// Authoring and persistence policy active for a [`FocusFrame`].
///
/// Focus Mode defines the editing scope; this policy makes persistence and reuse semantics
/// explicit (e.g., editing a prefab instance vs. editing its reusable source asset).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FocusEditPolicy {
    /// Editing an entity and its descendants directly inside the active scene.
    EditScene,
    /// Editing a [`PrefabInstance`] in place (changes become instance overrides; never
    /// implicitly mutates the prefab source asset).
    EditPrefabInstance { prefab_root: Entity },
    /// Editing a reusable `PrefabAsset` source directly.
    EditPrefabSource { source_path: AssetPath },
    /// Editing an independent detached copy.
    EditDetachedCopy,
}

impl FocusEditPolicy {
    /// Short human-readable badge label for the focus breadcrumb bar.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::EditScene => "Focus",
            Self::EditPrefabInstance { .. } => "Instance Editing",
            Self::EditPrefabSource { .. } => "Source Editing",
            Self::EditDetachedCopy => "Detached Copy",
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_prefab_instance(&self) -> bool {
        matches!(self, Self::EditPrefabInstance { .. })
    }

    #[inline]
    #[must_use]
    pub const fn is_prefab_source(&self) -> bool {
        matches!(self, Self::EditPrefabSource { .. })
    }
}

/// Resolves the default [`FocusEditPolicy`] when focusing `entity` in `world`.
///
/// Walks `entity` up its [`Parent`] chain to detect the nearest enclosing [`PrefabInstance`].
/// Bounded by `world.entity_records().len()` so corrupted parent cycles cannot loop forever.
#[must_use]
pub fn resolve_focus_edit_policy(world: &World, entity: Entity) -> FocusEditPolicy {
    let max_steps = world.entity_records().len();
    let mut current = Some(entity);
    let mut steps = 0usize;
    while let Some(e) = current {
        if world.has::<PrefabInstance>(e) {
            return FocusEditPolicy::EditPrefabInstance { prefab_root: e };
        }
        steps += 1;
        if steps > max_steps {
            break;
        }
        current = world.get::<Parent>(e).map(|p| p.entity());
    }
    FocusEditPolicy::EditScene
}

/// Multi-selection-ready selection snapshot preserved across focus transitions.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FocusSelectionSnapshot {
    pub primary: Option<Entity>,
    pub selected: Vec<Entity>,
}

impl FocusSelectionSnapshot {
    /// Captures a single-entity selection as a [`FocusSelectionSnapshot`].
    #[must_use]
    pub fn from_single(primary: Option<Entity>) -> Self {
        let selected = primary.into_iter().collect();
        Self { primary, selected }
    }

    /// Captures a multi-entity selection with an explicit primary entity.
    #[must_use]
    pub fn from_entities(primary: Option<Entity>, selected: Vec<Entity>) -> Self {
        Self { primary, selected }
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.primary.is_none() && self.selected.is_empty()
    }
}

/// Saved 2D editor camera state restored verbatim when popping a [`FocusFrame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FocusCameraSnapshot2d {
    pub center: Vec2,
    pub zoom: f32,
}

impl FocusCameraSnapshot2d {
    #[must_use]
    pub const fn from_editor_camera(cam: &EditorCamera2d) -> Self {
        Self {
            center: cam.center,
            zoom: cam.zoom,
        }
    }

    pub fn apply_to_editor_camera(&self, cam: &mut EditorCamera2d) {
        cam.center = self.center;
        cam.zoom = self.zoom.clamp(cam.min_zoom, cam.max_zoom);
    }
}

/// Saved 3D editor camera state restored verbatim when popping a [`FocusFrame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FocusCameraSnapshot3d {
    pub position: Vec3,
    pub rotation: Quat,
    pub pivot: Vec3,
    pub distance: f32,
    pub fov_y_radians: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for FocusCameraSnapshot3d {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 2.0, 6.0),
            rotation: Quat::IDENTITY,
            pivot: Vec3::ZERO,
            distance: 6.0,
            fov_y_radians: std::f32::consts::FRAC_PI_4,
            near: 0.1,
            far: 1000.0,
        }
    }
}

/// Dimension-agnostic camera snapshot stored per [`FocusFrame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FocusCameraSnapshot {
    TwoD(FocusCameraSnapshot2d),
    ThreeD(FocusCameraSnapshot3d),
}

/// One level in a scene tab's nested focus navigation stack.
#[derive(Debug, Clone, PartialEq)]
pub struct FocusFrame {
    /// Entity acting as the virtual scene root at this focus depth.
    pub root: Entity,
    /// Authoring/persistence policy active at this focus level.
    pub policy: FocusEditPolicy,
    /// Camera state of the parent view before entering this frame (restored on pop).
    pub saved_camera: FocusCameraSnapshot,
    /// Selection state of the parent view before entering this frame (restored on pop).
    pub saved_selection: FocusSelectionSnapshot,
}

/// Tab-owned authoritative stack of nested [`FocusFrame`]s.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FocusStack {
    frames: Vec<FocusFrame>,
}

impl FocusStack {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { frames: Vec::new() }
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn depth(&self) -> usize {
        self.frames.len()
    }

    #[inline]
    #[must_use]
    pub fn frames(&self) -> &[FocusFrame] {
        &self.frames
    }

    #[inline]
    #[must_use]
    pub fn active(&self) -> Option<&FocusFrame> {
        self.frames.last()
    }

    #[inline]
    #[must_use]
    pub fn active_root(&self) -> Option<Entity> {
        self.frames.last().map(|f| f.root)
    }

    #[inline]
    #[must_use]
    pub fn active_policy(&self) -> Option<&FocusEditPolicy> {
        self.frames.last().map(|f| &f.policy)
    }

    #[inline]
    #[must_use]
    pub fn contains_root(&self, entity: Entity) -> bool {
        self.frames.iter().any(|f| f.root == entity)
    }

    pub fn push(&mut self, frame: FocusFrame) {
        self.frames.push(frame);
    }

    pub fn pop(&mut self) -> Option<FocusFrame> {
        self.frames.pop()
    }

    /// Pops frames until the stack has `target_depth` entries.
    ///
    /// Returns the lowest popped frame (the entry at index `target_depth`), whose
    /// `saved_camera` and `saved_selection` capture the parent view at `target_depth`.
    /// Returns `None` if `target_depth >= self.depth()`.
    pub fn pop_to_depth(&mut self, target_depth: usize) -> Option<FocusFrame> {
        if target_depth >= self.frames.len() {
            return None;
        }
        let mut drained = self.frames.drain(target_depth..);
        drained.next()
    }

    /// Clears all focus frames and returns the outermost popped frame (if any).
    pub fn clear(&mut self) -> Option<FocusFrame> {
        self.pop_to_depth(0)
    }
}

/// Single clickable segment in the focus breadcrumb bar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FocusBreadcrumbItem {
    /// Target focus depth when clicked (`0` = full scene, `1..=N` = focus stack level).
    pub depth: usize,
    /// Display label (scene tab name for depth `0`, entity name for depth `>= 1`).
    pub label: String,
    /// Focused entity for depth `>= 1`, or `None` for the depth `0` scene root.
    pub entity: Option<Entity>,
    /// Authoring policy at this depth (`None` for depth `0`).
    pub policy: Option<FocusEditPolicy>,
    /// `true` for the rightmost (currently active) breadcrumb.
    pub is_current: bool,
}

/// UI-ready snapshot of the active tab's focus breadcrumb trail and presentation flags.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FocusBreadcrumbSnapshot {
    pub items: Vec<FocusBreadcrumbItem>,
    pub active_policy: Option<FocusEditPolicy>,
    pub studio_lighting: bool,
}

impl FocusBreadcrumbSnapshot {
    #[inline]
    #[must_use]
    pub fn is_focused(&self) -> bool {
        self.items.len() > 1
    }

    /// Builds a breadcrumb snapshot from a scene tab name, its [`FocusStack`], the ECS [`World`],
    /// and current presentation flags.
    #[must_use]
    pub fn build(
        scene_name: &str,
        stack: &FocusStack,
        world: &World,
        studio_lighting: bool,
    ) -> Self {
        let total = stack.depth();
        let mut items = Vec::with_capacity(total + 1);
        items.push(FocusBreadcrumbItem {
            depth: 0,
            label: scene_name.to_string(),
            entity: None,
            policy: None,
            is_current: total == 0,
        });

        for (idx, frame) in stack.frames().iter().enumerate() {
            let depth = idx + 1;
            let label = world
                .get::<Name>(frame.root)
                .map(|n| n.as_str().to_string())
                .unwrap_or_else(|| format!("Entity {}", frame.root.index()));
            items.push(FocusBreadcrumbItem {
                depth,
                label,
                entity: Some(frame.root),
                policy: Some(frame.policy.clone()),
                is_current: depth == total,
            });
        }

        Self {
            items,
            active_policy: stack.active_policy().cloned(),
            studio_lighting,
        }
    }
}

/// ECS resource mirroring the active tab's top focus state for editor systems.
///
/// Always synchronized from the active [`crate::host::EngineHost`] tab—never the source of truth.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct EditorFocusState {
    pub root: Option<Entity>,
    pub policy: Option<FocusEditPolicy>,
}

impl EditorFocusState {
    #[inline]
    #[must_use]
    pub const fn is_focused(&self) -> bool {
        self.root.is_some()
    }

    pub fn sync_from_stack(&mut self, stack: &FocusStack) {
        match stack.active() {
            Some(frame) => {
                self.root = Some(frame.root);
                self.policy = Some(frame.policy.clone());
            }
            None => {
                self.root = None;
                self.policy = None;
            }
        }
    }

    pub fn clear(&mut self) {
        self.root = None;
        self.policy = None;
    }
}

/// Temporary editor-only viewport presentation overrides active during Focus Mode.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct EditorFocusPresentation {
    /// When `true`, temporarily overrides dark scene ambient lighting for readability.
    pub studio_lighting: bool,
    /// Scene whose `AmbientLight2d` is currently overridden by Studio Lighting.
    pub overridden_scene: Option<SceneId>,
    /// Original scene `AmbientLight2d` saved before applying the studio-lighting override.
    pub saved_ambient_2d: Option<AmbientLight2d>,
    /// Original global `Res<AmbientLight2d>` saved before applying the studio-lighting override
    /// (used by the transient `EditorCamera2D`, which has no `SceneMember`).
    pub saved_global_ambient_2d: Option<AmbientLight2d>,
}

impl EditorFocusPresentation {
    /// Temporarily applies bright neutral studio ambient lighting to `scene_id` and the global
    /// `AmbientLight2d` resource without mutating the saved scene baseline (the originals are
    /// preserved for guaranteed restoration on exit, save, tab switch, or PIE).
    pub fn apply_studio_ambient(&mut self, world: &mut World, scene_id: SceneId) {
        if self.overridden_scene == Some(scene_id) && self.saved_ambient_2d.is_some() {
            return;
        }
        // Restore any previously overridden scene first.
        self.restore_ambient(world);

        let base_orig = world
            .resource::<SceneManager>()
            .and_then(|mgr| mgr.context(scene_id))
            .map(|ctx| ctx.ambient_2d);
        let global_orig = world.resource::<AmbientLight2d>().copied();

        let studio = AmbientLight2d {
            enabled: true,
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            exposure: 1.0,
            light_mask: u32::MAX,
            ..base_orig.or(global_orig).unwrap_or_default()
        };

        if let Some(orig) = base_orig
            && let Some(mgr) = world.resource_mut::<SceneManager>()
            && let Some(ctx) = mgr.context_mut(scene_id)
        {
            self.saved_ambient_2d = Some(orig);
            self.overridden_scene = Some(scene_id);
            ctx.ambient_2d = studio;
        }
        if let Some(orig_global) = global_orig
            && let Some(global_res) = world.resource_mut::<AmbientLight2d>()
        {
            self.saved_global_ambient_2d = Some(orig_global);
            *global_res = studio;
        }
    }

    /// Idempotently restores the saved scene and global `AmbientLight2d`, if currently overridden.
    pub fn restore_ambient(&mut self, world: &mut World) {
        if let (Some(scene_id), Some(orig)) =
            (self.overridden_scene.take(), self.saved_ambient_2d.take())
            && let Some(mgr) = world.resource_mut::<SceneManager>()
            && let Some(ctx) = mgr.context_mut(scene_id)
        {
            ctx.ambient_2d = orig;
        }
        if let Some(orig_global) = self.saved_global_ambient_2d.take()
            && let Some(global_res) = world.resource_mut::<AmbientLight2d>()
        {
            *global_res = orig_global;
        }
    }
}

/// Computes the 2D union AABB `(min, max)` of all visible renderable entities in `root`'s
/// focus-space subtree (with `root` pinned at `Mat4::IDENTITY`).
///
/// Accounts for sprite anchor, rotation, and non-uniform scale, ignores hidden renderers,
/// and returns `None` for empty or non-spatial subtrees.
#[must_use]
pub fn compute_focus_subtree_bounds_2d(
    world: &World,
    root: Entity,
    sprite_ppu: f32,
) -> Option<(Vec2, Vec2)> {
    let assets = world.resource::<AssetServer>();
    let mut min = Vec2::splat(f32::INFINITY);
    let mut max = Vec2::splat(f32::NEG_INFINITY);
    let mut any = false;

    let mut include_point = |pt: Vec2| {
        if pt.is_finite() {
            min = min.min(pt);
            max = max.max(pt);
            any = true;
        }
    };

    walk_subtree_relative(world, root, |entity, mat| {
        if let Some(sprite) = world.get::<Sprite>(entity)
            && sprite.visible
        {
            let size = resolve_sprite_world_size(sprite, assets, sprite_ppu);
            let min_l = Vec2::new(-sprite.anchor.x * size.x, -sprite.anchor.y * size.y);
            let max_l = Vec2::new(
                (1.0 - sprite.anchor.x) * size.x,
                (1.0 - sprite.anchor.y) * size.y,
            );
            for corner in [
                Vec3::new(min_l.x, min_l.y, 0.0),
                Vec3::new(max_l.x, min_l.y, 0.0),
                Vec3::new(max_l.x, max_l.y, 0.0),
                Vec3::new(min_l.x, max_l.y, 0.0),
            ] {
                include_point(mat.transform_point3(corner).truncate());
            }
        } else if let Some(svg) = world.get::<Svg2d>(entity)
            && svg.visible
            && let Some(asset) = svg
                .asset
                .as_ref()
                .and_then(|h| assets.and_then(|s| s.get::<replicant::assets::SvgAsset>(h.id())))
        {
            let (svg_to_world, src_rect) = compute_svg_to_world_affine(svg, asset, mat);
            let bounds = if !asset.geometry_bounds.is_empty() {
                asset.geometry_bounds
            } else {
                src_rect
            };
            let aabb = bounds.transform_aabb(svg_to_world);
            include_point(aabb.min);
            include_point(aabb.max);
        }
    });

    if any { Some((min, max)) } else { None }
}

/// Frames `cam` onto `root`'s focus-space subtree bounds centered around the focus origin.
///
/// Falls back cleanly to `(center = Vec2::ZERO, zoom = 1.0)` when the subtree has no visible
/// renderable bounds (e.g., empty or non-spatial hierarchies).
pub fn frame_editor_camera_2d_for_focus(
    world: &World,
    root: Entity,
    cam: &mut EditorCamera2d,
    viewport_logical: Vec2,
) {
    let Some((min, max)) = compute_focus_subtree_bounds_2d(world, root, cam.sprite_ppu()) else {
        cam.center = Vec2::ZERO;
        cam.zoom = 1.0;
        return;
    };

    cam.center = (min + max) * 0.5;
    let extent = (max - min).max(Vec2::splat(1.0));
    let usable_px = (viewport_logical * 0.72).max(Vec2::splat(64.0));
    let desired_ppu = (usable_px.x / extent.x).min(usable_px.y / extent.y);
    let desired_zoom = desired_ppu / cam.ppu.max(1e-4);
    cam.zoom = desired_zoom.clamp(cam.min_zoom, cam.max_zoom);
}

/// Editor-only [`replicant::ScheduleLabel::PostUpdate`] system set for Entity Focus Mode
/// transform projection.
///
/// Ordered strictly `.after(PostUpdateSet::TransformPropagate)` and
/// `.before(PostUpdateSet::BoundsAndSpatial)` so downstream world bounds, spatial indexing,
/// collision debug wireframes, gizmos, and render extraction consume consistent focus-space
/// [`GlobalTransform`]s with no second propagation pass overwriting them before extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EditorPostUpdateSet {
    FocusProject,
}

impl SystemSet for EditorPostUpdateSet {}

/// Projects the focused entity's subtree into origin-relative Focus Space (`G'_E = I`,
/// `G'_D = G'_P * T_D`) during Edit mode without mutating any entity's authored [`Transform`].
///
/// Uses the shared [`walk_subtree_relative_with`] traversal contract so non-spatial roots,
/// non-spatial intermediate nodes, `GlobalTransform`-only leaves, `Transform`-only nodes,
/// singular ancestor scales, and parent cycles are handled identically to
/// [`replicant::compute_relative_mat4`].
pub fn apply_entity_focus_space_system(
    editor_mode: Res<EditorMode>,
    focus_state: Res<EditorFocusState>,
    locals: QueryView<&Transform>,
    mut globals: QueryView<&mut GlobalTransform>,
    children: QueryView<&Children>,
    mut stack: Local<Vec<(Entity, Mat4)>>,
    mut visited: Local<HashSet<Entity>>,
) {
    if !editor_mode.is_edit() {
        return;
    }
    let Some(root) = focus_state.root else {
        return;
    };

    walk_subtree_relative_with(
        root,
        |e| locals.get_ref(e).copied(),
        |e, out| {
            if let Some(child_list) = children.get_ref(e) {
                out.extend_from_slice(child_list.as_slice());
            }
        },
        |e, mat| {
            if let Some(gtf) = globals.get(e) {
                *gtf = GlobalTransform::from_mat4(mat);
            }
        },
        &mut stack,
        &mut visited,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_frame(entity_idx: u32, cam_x: f32) -> FocusFrame {
        FocusFrame {
            root: Entity::new(entity_idx, 1),
            policy: FocusEditPolicy::EditScene,
            saved_camera: FocusCameraSnapshot::TwoD(FocusCameraSnapshot2d {
                center: Vec2::new(cam_x, 0.0),
                zoom: 1.0 + cam_x,
            }),
            saved_selection: FocusSelectionSnapshot::from_single(Some(Entity::new(entity_idx, 1))),
        }
    }

    #[test]
    fn focus_stack_push_pop_and_pop_to_depth_restore_exact_destination_frame() {
        let mut stack = FocusStack::new();
        assert!(stack.is_empty());
        assert_eq!(stack.depth(), 0);
        assert_eq!(stack.pop_to_depth(0), None);

        // Depth 1 (Player, saved scene camera at x=10)
        // Depth 2 (Weapons, saved player camera at x=20)
        // Depth 3 (Primary, saved weapons camera at x=30)
        stack.push(dummy_frame(1, 10.0));
        stack.push(dummy_frame(2, 20.0));
        stack.push(dummy_frame(3, 30.0));
        assert_eq!(stack.depth(), 3);
        assert_eq!(stack.active_root(), Some(Entity::new(3, 1)));
        assert!(stack.contains_root(Entity::new(2, 1)));

        // Pop directly to depth 1 (Player): must return frame at index 1 (saved player camera x=20).
        let restored = stack.pop_to_depth(1).expect("should pop depths 2 and 3");
        assert_eq!(stack.depth(), 1);
        assert_eq!(stack.active_root(), Some(Entity::new(1, 1)));
        assert_eq!(
            restored.saved_camera,
            FocusCameraSnapshot::TwoD(FocusCameraSnapshot2d {
                center: Vec2::new(20.0, 0.0),
                zoom: 21.0,
            })
        );

        // Pop to depth 0 (Scene): must return frame at index 0 (saved scene camera x=10).
        let restored_root = stack.clear().expect("should pop depth 1");
        assert!(stack.is_empty());
        assert_eq!(
            restored_root.saved_camera,
            FocusCameraSnapshot::TwoD(FocusCameraSnapshot2d {
                center: Vec2::new(10.0, 0.0),
                zoom: 11.0,
            })
        );
    }

    #[test]
    fn resolve_focus_edit_policy_detects_enclosing_prefab_instance() {
        let mut world = World::new();
        let regular = world.spawn();
        let prefab_root = world.spawn();
        let child = world.spawn();

        let source_path = AssetPath::assets("prefabs/house.rprefab.ron").unwrap();
        let mut assets = replicant::AssetServer::new();
        assets.register_asset::<replicant::PrefabAsset>();
        let prefab_handle = assets.add(replicant::PrefabAsset {
            path: source_path.clone(),
            document: replicant::PrefabDocument {
                version: 1,
                root: replicant::SceneEntityId::new(1),
                entities: Vec::new(),
            },
            dependencies: Default::default(),
        });
        world
            .add_component(
                prefab_root,
                PrefabInstance {
                    handle: prefab_handle,
                    source_path,
                    node_map: Default::default(),
                    root_overrides: Default::default(),
                    overrides: Vec::new(),
                    applied_components: Default::default(),
                },
            )
            .unwrap();
        replicant::set_parent(&mut world, child, prefab_root).unwrap();

        assert_eq!(
            resolve_focus_edit_policy(&world, regular),
            FocusEditPolicy::EditScene
        );
        assert_eq!(
            resolve_focus_edit_policy(&world, prefab_root),
            FocusEditPolicy::EditPrefabInstance { prefab_root }
        );
        assert_eq!(
            resolve_focus_edit_policy(&world, child),
            FocusEditPolicy::EditPrefabInstance { prefab_root }
        );
    }
}
