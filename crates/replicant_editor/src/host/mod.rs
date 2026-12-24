//! Main-thread host bridging Replicant's [`BuiltApp`] into GPUI's event loop,
//! plus Undo/Redo command dispatch, selection, hierarchy/inspector snapshots,
//! and `.rscene.ron` scene save/load.

pub mod viewport_sink;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cerberus::ecs::{Entity, World};
use cerberus::scheduler::{NonSendMut, Res, ResMut};
use glam::Vec2;
use gpui::RenderImage;
use replicant::gfx::{
    CompiledFrameDrawLists, DEFAULT_VIEWPORT_DRAW_PHASES, Frame2dDraw, FrameDebugDraw,
    FrameOverlay, GraphicsConfig, GraphicsEngine, ResourceState, RhiError, TextureFormat, ViewId,
    ViewportDrawConfig, record_2d_pass, record_debug_draw_pass, record_overlay_pass,
    record_viewport_draw_lists_pass_with_depth,
};
use replicant::scene::{
    TYPE_NAME_CAMERA_2D, TYPE_NAME_NAME, TYPE_NAME_POINT_LIGHT_2D, TYPE_NAME_SORT_ORDER_2D,
    TYPE_NAME_TRANSFORM,
};
use replicant::{
    App, AppError, BuiltApp, Camera2d, Children, Color, DebugDrawPlugin, DefaultPlugins,
    EntityMap, FrameControl, GraphicsPlugin, IntoSystemConfigs, Name, Parent, Plugin, PluginGroup,
    PointLight2d, RenderSet, SaveOptions, SceneTypeRegistry, SceneValue, ScheduleLabel,
    SerializeContext, SortOrder2d, SortingLayer, SpawnOptions, Sprite, Sprite2dPlugin, Transform,
    Transient, UnknownTypePolicy, ViewportRenderPlugin, ViewportScale, WindowPlugin,
    record_2d_viewport_graph, save_world_to_ron, spawn_scene_from_ron, spawn_spatial,
};

use crate::commands::{
    DeleteEntityCommand, EditorCommand, EntityPreset, ReparentEntityCommand, SpawnEntityCommand,
    UndoStack,
};
use crate::viewport::{
    EditorCamera2d, EditorCamera2dTag, ViewportMode, draw_editor_2d_grid_system,
    sync_editor_camera_2d_system,
};
use viewport_sink::{ReadbackFrameSink, ViewportFrameSink};

/// Configuration for launching an [`EngineHost`].
#[derive(Debug, Clone)]
pub struct EditorConfig {
    pub title: String,
    pub initial_viewport_size: (u32, u32),
    pub initial_mode: ViewportMode,
    pub graphics: GraphicsConfig,
    /// When `true` (default), spawns a small demo 2D scene if the world has no `Sprite`s yet.
    pub spawn_demo_scene: bool,
}

impl Default for EditorConfig {
    fn default() -> Self {
        Self {
            title: "Replicant Editor".to_string(),
            initial_viewport_size: (960, 600),
            initial_mode: ViewportMode::Mode2D,
            graphics: GraphicsConfig::default(),
            spawn_demo_scene: true,
        }
    }
}

/// Coarse visual badge kind for an entity row in the Hierarchy panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntityKind {
    Sprite,
    Camera2d,
    Light2d,
    Node,
}

impl EntityKind {
    #[must_use]
    pub const fn badge(self) -> &'static str {
        match self {
            Self::Sprite => "SPR",
            Self::Camera2d => "CAM",
            Self::Light2d => "LGT",
            Self::Node => "ENT",
        }
    }
}

/// Single flattened row in the Scene Hierarchy tree view.
#[derive(Debug, Clone)]
pub struct HierarchyEntry {
    pub entity: Entity,
    pub name: String,
    pub depth: usize,
    pub has_children: bool,
    pub parent: Option<Entity>,
    pub kind: EntityKind,
}

/// Snapshot of the currently selected entity for the Inspector panel.
#[derive(Debug, Clone)]
pub struct InspectedEntity {
    pub entity: Entity,
    pub name: String,
    pub parent: Option<Entity>,
    pub transform: Option<Transform>,
    pub sprite: Option<Sprite>,
    pub sort_order: Option<SortOrder2d>,
    pub camera_2d: Option<Camera2d>,
    pub point_light_2d: Option<PointLight2d>,
    /// All other registered components on this entity serialized via [`SceneTypeRegistry`].
    pub generic_components: Vec<(String, SceneValue)>,
}

/// Non-send ECS resource owning the offscreen [`ReadbackFrameSink`] and desired physical size.
struct EditorViewportState {
    sink: ReadbackFrameSink,
    desired_size: (u32, u32),
    latest_image: Option<Arc<RenderImage>>,
}

/// Plugin registered by [`EngineHost`] to wire offscreen 2D/3D viewport rendering and
/// editor camera/grid systems into Replicant's schedules.
struct EditorHostPlugin {
    initial_size: (u32, u32),
    initial_mode: ViewportMode,
    target_format: TextureFormat,
}

impl Plugin for EditorHostPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(self.initial_mode)
            .init_resource::<EditorCamera2d>()
            .insert_non_send_resource(EditorViewportState {
                sink: ReadbackFrameSink::new(self.target_format),
                desired_size: self.initial_size,
                latest_image: None,
            })
            .add_systems(
                ScheduleLabel::Update,
                (sync_editor_camera_2d_system, draw_editor_2d_grid_system),
            )
            .add_systems(
                ScheduleLabel::Render,
                render_editor_offscreen_viewport_system
                    .in_set(RenderSet::Submit)
                    .weight(500),
            );
    }

    fn cleanup(&self, world: &mut World) -> Result<(), AppError> {
        let vp_state = world.remove_non_send_resource::<EditorViewportState>();
        if let (Some(mut state), Some(engine)) =
            (vp_state, world.non_send_resource_mut::<GraphicsEngine>())
        {
            let _ = state.sink.retire(engine);
        }
        Ok(())
    }
}

/// Main-thread `RenderSet::Submit` system that renders either the 2D or 3D graph into
/// the offscreen [`ReadbackFrameSink`] and polls the newest completed [`RenderImage`].
fn render_editor_offscreen_viewport_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut vp_state: NonSendMut<EditorViewportState>,
    mode: Res<ViewportMode>,
    compiled: Res<CompiledFrameDrawLists>,
    (frame_2d, debug_draw, overlay): (Res<Frame2dDraw>, Res<FrameDebugDraw>, Res<FrameOverlay>),
    mut frame: ResMut<FrameControl>,
) -> Result<(), RhiError> {
    let (w, h) = vp_state.desired_size;
    if w == 0 || h == 0 {
        return Ok(());
    }

    vp_state.sink.resize(&mut engine, w, h)?;
    let Some(target_tex) = vp_state.sink.target_texture() else {
        return Ok(());
    };
    let target_format = vp_state.sink.target_format();
    let dims = vp_state.sink.dimensions();

    let frame_num = engine.execute_frame(|graph| {
        let target = graph.import_texture(target_tex, ResourceState::Undefined);
        match *mode {
            ViewportMode::Mode2D => {
                record_2d_viewport_graph(
                    graph,
                    target,
                    target_format,
                    dims,
                    &frame_2d,
                    &debug_draw,
                    &overlay,
                );
            }
            ViewportMode::Mode3D => {
                let config = ViewportDrawConfig {
                    view: ViewId(0),
                    clear_color: [0.10, 0.11, 0.14, 1.0],
                    phases: DEFAULT_VIEWPORT_DRAW_PHASES,
                    depth_format: Some(TextureFormat::Depth32Float),
                };
                let depth = record_viewport_draw_lists_pass_with_depth(
                    graph,
                    target,
                    dims,
                    &compiled,
                    &config,
                    !debug_draw.is_empty(),
                );
                record_2d_pass(graph, target, dims, &frame_2d, replicant::rhi::LoadOp::Load);
                record_debug_draw_pass(graph, target, depth, dims, &debug_draw);
                record_overlay_pass(graph, target, dims, &overlay);
            }
        }
        vp_state.sink.record_publish_pass(graph, target);
    })?;

    vp_state.sink.on_frame_submitted(frame_num);
    vp_state.latest_image = vp_state.sink.poll_latest_image(&engine)?;
    frame.frame_number = frame_num;
    frame.presented_frames += 1;
    Ok(())
}

/// Snapshot of lightweight editor stats displayed in the GPUI toolbar.
#[derive(Debug, Clone, Copy, Default)]
pub struct EditorStats {
    pub frame_count: u64,
    pub viewport_size: (u32, u32),
    pub camera_center: Vec2,
    pub camera_zoom: f32,
    pub mode: ViewportMode,
}

/// Owns a compiled Replicant [`BuiltApp`], [`UndoStack`], selection, and active scene path
/// on GPUI's main thread.
pub struct EngineHost {
    app: Option<BuiltApp>,
    undo: UndoStack,
    selected: Option<Entity>,
    scene_path: Option<PathBuf>,
    last_status: Option<String>,
}

impl EngineHost {
    /// Builds and starts a headless-GPU Replicant [`BuiltApp`] ready to be stepped by GPUI.
    pub fn new(config: EditorConfig) -> Result<Self, AppError> {
        let target_format = TextureFormat::Bgra8Unorm;

        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(WindowPlugin::disabled())
                .set(GraphicsPlugin::headless(config.graphics.clone()))
                .disable::<ViewportRenderPlugin>()
                .add(Sprite2dPlugin {
                    headless_target_format: target_format,
                })
                .add(DebugDrawPlugin::default())
                .add(EditorHostPlugin {
                    initial_size: config.initial_viewport_size,
                    initial_mode: config.initial_mode,
                    target_format,
                }),
        );

        let mut built = app.build()?;
        Self::spawn_editor_camera(&mut built);
        let initial_selected = if config.spawn_demo_scene {
            Self::spawn_demo_2d_scene(&mut built)
        } else {
            None
        };
        built.run_startup()?;

        Ok(Self {
            app: Some(built),
            undo: UndoStack::default(),
            selected: initial_selected,
            scene_path: None,
            last_status: None,
        })
    }

    fn spawn_editor_camera(built: &mut BuiltApp) {
        let world = built.world_mut();
        let cam_entity = spawn_spatial(world, Transform::IDENTITY);
        let mut cam = Camera2d::default();
        cam.clear_color = [0.11, 0.12, 0.15, 1.0];
        let _ = world.add_component(cam_entity, cam);
        let _ = world.add_component(cam_entity, EditorCamera2dTag);
        let _ = world.add_component(cam_entity, Transient);
        let _ = world.add_component(cam_entity, Name::new("EditorCamera2D"));
    }

    fn spawn_demo_2d_scene(built: &mut BuiltApp) -> Option<Entity> {
        let world = built.world_mut();
        let demo_sprites = [
            (
                "Hero",
                Vec2::new(0.0, 0.0),
                Vec2::new(1.5, 1.5),
                Color::rgba(82, 184, 245, 255),
                1,
            ),
            (
                "Platform_A",
                Vec2::new(-3.0, -1.5),
                Vec2::new(3.0, 0.75),
                Color::rgba(92, 199, 122, 255),
                0,
            ),
            (
                "Platform_B",
                Vec2::new(3.0, 1.25),
                Vec2::new(2.5, 0.75),
                Color::rgba(242, 166, 71, 255),
                0,
            ),
            (
                "Marker",
                Vec2::new(2.0, -1.5),
                Vec2::new(1.0, 1.0),
                Color::rgba(235, 89, 115, 255),
                2,
            ),
        ];

        let mut first = None;
        for (label, pos, size, color, order) in demo_sprites {
            let e = spawn_spatial(world, Transform::from_xyz(pos.x, pos.y, 0.0));
            let _ = world.add_component(e, Name::new(label));
            let _ = world.add_component(e, Sprite::solid(size, color));
            let _ = world.add_component(e, SortOrder2d::new(SortingLayer::default(), order));
            if first.is_none() {
                first = Some(e);
            }
        }
        first
    }

    // -------------------------------------------------------------------------
    // Frame lifecycle & viewport controls
    // -------------------------------------------------------------------------

    /// Updates the offscreen viewport physical pixel dimensions and DPI scale factor.
    pub fn resize_viewport(&mut self, physical_width: u32, physical_height: u32, scale_factor: f32) {
        let Some(app) = self.app.as_mut() else {
            return;
        };
        let w = physical_width.max(1);
        let h = physical_height.max(1);
        let world = app.world_mut();
        if let Some(state) = world.non_send_resource_mut::<EditorViewportState>() {
            state.desired_size = (w, h);
        }
        if let Some(scale) = world.resource_mut::<ViewportScale>() {
            scale.viewport_physical = (w, h);
            scale.scale_factor = scale_factor.max(0.25);
        }
    }

    /// Advances Replicant by one frame and updates the cached viewport [`RenderImage`].
    pub fn step_frame(&mut self) -> Result<(), AppError> {
        let Some(app) = self.app.as_mut() else {
            return Ok(());
        };
        app.update()
    }

    /// Returns the newest completed GPU viewport frame as a GPUI [`RenderImage`].
    #[must_use]
    pub fn latest_image(&self) -> Option<Arc<RenderImage>> {
        self.app
            .as_ref()?
            .world()
            .non_send_resource::<EditorViewportState>()
            .and_then(|s| s.latest_image.clone())
    }

    #[must_use]
    pub fn viewport_mode(&self) -> ViewportMode {
        self.app
            .as_ref()
            .and_then(|a| a.world().resource::<ViewportMode>().copied())
            .unwrap_or_default()
    }

    pub fn set_viewport_mode(&mut self, mode: ViewportMode) {
        if let Some(app) = self.app.as_mut()
            && let Some(res) = app.world_mut().resource_mut::<ViewportMode>()
        {
            *res = mode;
        }
    }

    pub fn pan_2d(&mut self, delta_logical_px: Vec2) {
        if let Some(app) = self.app.as_mut()
            && let Some(cam) = app.world_mut().resource_mut::<EditorCamera2d>()
        {
            cam.pan_pixels(delta_logical_px);
        }
    }

    pub fn zoom_2d(&mut self, factor: f32, cursor_logical_px: Vec2, viewport_logical_size: Vec2) {
        if let Some(app) = self.app.as_mut()
            && let Some(cam) = app.world_mut().resource_mut::<EditorCamera2d>()
        {
            cam.zoom_at_cursor(factor, cursor_logical_px, viewport_logical_size);
        }
    }

    pub fn reset_camera(&mut self) {
        if let Some(app) = self.app.as_mut()
            && let Some(cam) = app.world_mut().resource_mut::<EditorCamera2d>()
        {
            cam.reset();
        }
    }

    pub fn toggle_grid(&mut self) {
        if let Some(app) = self.app.as_mut()
            && let Some(cam) = app.world_mut().resource_mut::<EditorCamera2d>()
        {
            cam.show_grid = !cam.show_grid;
        }
    }

    #[must_use]
    pub fn show_grid(&self) -> bool {
        self.app
            .as_ref()
            .and_then(|a| a.world().resource::<EditorCamera2d>())
            .is_some_and(|c| c.show_grid)
    }

    #[must_use]
    pub fn stats(&self) -> EditorStats {
        let Some(app) = self.app.as_ref() else {
            return EditorStats::default();
        };
        let world = app.world();
        let frame_count = world
            .resource::<FrameControl>()
            .map_or(0, |f| f.presented_frames);
        let viewport_size = world
            .non_send_resource::<EditorViewportState>()
            .map_or((0, 0), |s| s.desired_size);
        let (camera_center, camera_zoom) = world
            .resource::<EditorCamera2d>()
            .map_or((Vec2::ZERO, 1.0), |c| (c.center, c.zoom));
        EditorStats {
            frame_count,
            viewport_size,
            camera_center,
            camera_zoom,
            mode: self.viewport_mode(),
        }
    }

    // -------------------------------------------------------------------------
    // Selection, Undo/Redo & Scene Commands
    // -------------------------------------------------------------------------

    #[must_use]
    pub fn selected_entity(&self) -> Option<Entity> {
        let entity = self.selected?;
        let world = self.app.as_ref()?.world();
        if world.is_alive(entity) && !world.has::<Transient>(entity) {
            Some(entity)
        } else {
            None
        }
    }

    pub fn select_entity(&mut self, entity: Option<Entity>) {
        self.selected = entity;
        self.undo.break_merge();
    }

    pub fn execute_command(&mut self, cmd: Box<dyn EditorCommand>) -> Result<(), String> {
        let Some(app) = self.app.as_mut() else {
            return Err("EngineHost is shut down".to_string());
        };
        let desc = cmd.description().to_string();
        self.undo.execute(cmd, app.world_mut())?;
        self.last_status = Some(desc);
        Ok(())
    }

    pub fn spawn_preset(
        &mut self,
        preset: EntityPreset,
        parent: Option<Entity>,
    ) -> Result<Option<Entity>, String> {
        let Some(app) = self.app.as_mut() else {
            return Err("EngineHost is shut down".to_string());
        };
        let cmd = Box::new(SpawnEntityCommand::new(preset, preset.default_name(), parent));
        self.undo.execute(cmd, app.world_mut())?;
        let newest = self.find_newest_non_transient_entity();
        self.selected = newest;
        self.last_status = Some(format!("Spawned {}", preset.default_name()));
        Ok(newest)
    }

    fn find_newest_non_transient_entity(&self) -> Option<Entity> {
        let world = self.app.as_ref()?.world();
        world
            .entity_records()
            .iter()
            .enumerate()
            .rev()
            .find_map(|(idx, rec)| {
                if !rec.alive {
                    return None;
                }
                let e = Entity::new(idx as u32, rec.generation);
                if world.has::<Transient>(e) {
                    None
                } else {
                    Some(e)
                }
            })
    }

    pub fn delete_selected(&mut self) -> Result<(), String> {
        let Some(entity) = self.selected_entity() else {
            return Ok(());
        };
        self.execute_command(Box::new(DeleteEntityCommand::new(entity)))?;
        self.selected = None;
        self.last_status = Some("Deleted entity".to_string());
        Ok(())
    }

    pub fn unparent_selected(&mut self) -> Result<(), String> {
        let Some(entity) = self.selected_entity() else {
            return Ok(());
        };
        let old_parent = self
            .app
            .as_ref()
            .and_then(|a| a.world().get::<Parent>(entity).map(|p| p.entity()));
        if old_parent.is_none() {
            return Ok(());
        }
        self.execute_command(Box::new(ReparentEntityCommand::new(
            entity, old_parent, None,
        )))
    }

    pub fn undo(&mut self) -> Result<Option<String>, String> {
        let Some(app) = self.app.as_mut() else {
            return Ok(None);
        };
        let label = self.undo.undo(app.world_mut())?;
        if let Some(ref l) = label {
            self.last_status = Some(format!("Undo: {l}"));
        }
        Ok(label)
    }

    pub fn redo(&mut self) -> Result<Option<String>, String> {
        let Some(app) = self.app.as_mut() else {
            return Ok(None);
        };
        let label = self.undo.redo(app.world_mut())?;
        if let Some(ref l) = label {
            self.last_status = Some(format!("Redo: {l}"));
        }
        Ok(label)
    }

    #[must_use]
    pub fn can_undo(&self) -> bool {
        self.undo.can_undo()
    }

    #[must_use]
    pub fn can_redo(&self) -> bool {
        self.undo.can_redo()
    }

    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.undo.is_dirty()
    }

    #[must_use]
    pub fn scene_path(&self) -> Option<&Path> {
        self.scene_path.as_deref()
    }

    #[must_use]
    pub fn default_scene_path(&self) -> PathBuf {
        self.scene_path
            .clone()
            .unwrap_or_else(|| PathBuf::from("scene.rscene.ron"))
    }

    #[must_use]
    pub fn last_status(&self) -> Option<&str> {
        self.last_status.as_deref()
    }

    // -------------------------------------------------------------------------
    // Scene Save / Load (.rscene.ron)
    // -------------------------------------------------------------------------

    /// Clears all non-[`Transient`] entities and resets undo history & active scene path.
    pub fn new_scene(&mut self) {
        if let Some(app) = self.app.as_mut() {
            let world = app.world_mut();
            let to_destroy: Vec<Entity> = world
                .entity_records()
                .iter()
                .enumerate()
                .filter_map(|(idx, rec)| {
                    if !rec.alive {
                        return None;
                    }
                    let e = Entity::new(idx as u32, rec.generation);
                    if world.has::<Transient>(e) {
                        None
                    } else {
                        Some(e)
                    }
                })
                .collect();
            for e in to_destroy {
                world.destroy(e);
            }
        }
        self.selected = None;
        self.scene_path = None;
        self.undo.clear();
        self.last_status = Some("New scene created".to_string());
    }

    /// Saves all non-[`Transient`] entities and resources to a `.rscene.ron` file.
    pub fn save_scene_to_path(&mut self, path: &Path) -> Result<(), String> {
        let Some(app) = self.app.as_ref() else {
            return Err("EngineHost is shut down".to_string());
        };
        let world = app.world();
        let reg = world
            .resource::<SceneTypeRegistry>()
            .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
        let ron = save_world_to_ron(world, reg, &SaveOptions::default())
            .map_err(|e| e.to_string())?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(path, ron).map_err(|e| e.to_string())?;
        self.scene_path = Some(path.to_path_buf());
        self.undo.mark_saved();
        self.last_status = Some(format!("Saved {}", path.display()));
        Ok(())
    }

    /// Loads a `.rscene.ron` file, replacing all non-[`Transient`] entities.
    pub fn open_scene_from_path(&mut self, path: &Path) -> Result<(), String> {
        let ron = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let Some(app) = self.app.as_mut() else {
            return Err("EngineHost is shut down".to_string());
        };
        let world = app.world_mut();
        let reg = world
            .resource::<SceneTypeRegistry>()
            .cloned()
            .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
        let opts = SpawnOptions::replace().with_unknown_policy(UnknownTypePolicy::Ignore);
        let spawned = spawn_scene_from_ron(world, &reg, &ron, &opts).map_err(|e| e.to_string())?;
        self.selected = spawned.roots.first().copied();
        self.scene_path = Some(path.to_path_buf());
        self.undo.clear();
        self.last_status = Some(format!(
            "Opened {} ({} entities)",
            path.display(),
            spawned.entity_map.len()
        ));
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Hierarchy & Inspector Snapshots
    // -------------------------------------------------------------------------

    /// Builds a flattened tree snapshot of all non-[`Transient`] entities for the Hierarchy panel.
    #[must_use]
    pub fn hierarchy_snapshot(&self, collapsed: &HashSet<Entity>) -> Vec<HierarchyEntry> {
        let Some(app) = self.app.as_ref() else {
            return Vec::new();
        };
        let world = app.world();

        let mut roots = Vec::new();
        for (idx, rec) in world.entity_records().iter().enumerate() {
            if !rec.alive {
                continue;
            }
            let entity = Entity::new(idx as u32, rec.generation);
            if world.has::<Transient>(entity) {
                continue;
            }
            let has_valid_parent = world
                .get::<Parent>(entity)
                .is_some_and(|p| world.is_alive(p.entity()) && !world.has::<Transient>(p.entity()));
            if !has_valid_parent {
                roots.push(entity);
            }
        }

        let mut out = Vec::new();
        let mut visited = HashSet::new();
        for root in roots {
            Self::push_hierarchy_dfs(world, root, 0, None, collapsed, &mut visited, &mut out);
        }
        out
    }

    fn push_hierarchy_dfs(
        world: &World,
        entity: Entity,
        depth: usize,
        parent: Option<Entity>,
        collapsed: &HashSet<Entity>,
        visited: &mut HashSet<Entity>,
        out: &mut Vec<HierarchyEntry>,
    ) {
        if !visited.insert(entity) || !world.is_alive(entity) || world.has::<Transient>(entity) {
            return;
        }
        let name = world
            .get::<Name>(entity)
            .map(|n| n.as_str().to_string())
            .unwrap_or_else(|| format!("Entity {}", entity.index()));
        let children: Vec<Entity> = world
            .get::<Children>(entity)
            .map(|c| {
                c.0.iter()
                    .copied()
                    .filter(|&ch| world.is_alive(ch) && !world.has::<Transient>(ch))
                    .collect()
            })
            .unwrap_or_default();
        let kind = if world.has::<Sprite>(entity) {
            EntityKind::Sprite
        } else if world.has::<Camera2d>(entity) {
            EntityKind::Camera2d
        } else if world.has::<PointLight2d>(entity) {
            EntityKind::Light2d
        } else {
            EntityKind::Node
        };

        out.push(HierarchyEntry {
            entity,
            name,
            depth,
            has_children: !children.is_empty(),
            parent,
            kind,
        });

        if !collapsed.contains(&entity) {
            for child in children {
                Self::push_hierarchy_dfs(
                    world,
                    child,
                    depth + 1,
                    Some(entity),
                    collapsed,
                    visited,
                    out,
                );
            }
        }
    }

    /// Snapshots all dedicated 2D components and generic [`SceneValue`] components for the
    /// currently selected entity.
    #[must_use]
    pub fn inspect_selected(&self) -> Option<InspectedEntity> {
        let entity = self.selected_entity()?;
        let world = self.app.as_ref()?.world();

        let name = world
            .get::<Name>(entity)
            .map(|n| n.as_str().to_string())
            .unwrap_or_else(|| format!("Entity {}", entity.index()));
        let parent = world.get::<Parent>(entity).map(|p| p.entity());
        let transform = world.get::<Transform>(entity).copied();
        let sprite = world.get::<Sprite>(entity).cloned();
        let sort_order = world.get::<SortOrder2d>(entity).copied();
        let camera_2d = world.get::<Camera2d>(entity).cloned();
        let point_light_2d = world.get::<PointLight2d>(entity).copied();

        let mut generic_components = Vec::new();
        if let Some(reg) = world.resource::<SceneTypeRegistry>() {
            let entity_map = EntityMap::new();
            let ctx = SerializeContext::new(&entity_map);
            if let Ok(map) = reg.serialize_entity(world, entity, &ctx) {
                for (type_name, value) in map {
                    if matches!(
                        type_name.as_str(),
                        TYPE_NAME_NAME
                            | TYPE_NAME_TRANSFORM
                            | TYPE_NAME_CAMERA_2D
                            | TYPE_NAME_SORT_ORDER_2D
                            | TYPE_NAME_POINT_LIGHT_2D
                    ) {
                        continue;
                    }
                    generic_components.push((type_name, value));
                }
            }
        }

        Some(InspectedEntity {
            entity,
            name,
            parent,
            transform,
            sprite,
            sort_order,
            camera_2d,
            point_light_2d,
            generic_components,
        })
    }

    /// Performs clean engine & GPU teardown. Safe to call multiple times.
    pub fn shutdown(&mut self) {
        if let Some(app) = self.app.take()
            && let Err(err) = app.shutdown()
        {
            log::error!("Replicant Editor shutdown error: {err}");
        }
    }
}

impl Drop for EngineHost {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::SetTransformCommand;

    #[test]
    fn engine_host_steps_2d_and_3d_offscreen_and_produces_render_image() {
        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (128, 96),
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed on a Vulkan-capable host");

        // Step enough frames to drain the 3-slot readback ring.
        for _ in 0..5 {
            host.step_frame().expect("2D frame step should succeed");
        }
        let img = host
            .latest_image()
            .expect("ReadbackFrameSink should produce a RenderImage after ring fill");
        assert_eq!(img.size(0).width.0, 128);
        assert_eq!(img.size(0).height.0, 96);

        // Toggle to 3D mode and resize, then step again.
        host.set_viewport_mode(ViewportMode::Mode3D);
        assert_eq!(host.viewport_mode(), ViewportMode::Mode3D);
        host.resize_viewport(160, 120, 1.0);
        for _ in 0..4 {
            host.step_frame().expect("3D frame step should succeed");
        }
        let img3d = host
            .latest_image()
            .expect("ReadbackFrameSink should produce a resized RenderImage");
        assert_eq!(img3d.size(0).width.0, 160);
        assert_eq!(img3d.size(0).height.0, 120);

        host.shutdown();
    }

    #[test]
    fn undo_redo_hierarchy_and_scene_roundtrip_work() {
        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (64, 64),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        assert!(host.hierarchy_snapshot(&HashSet::new()).is_empty());

        let spawned = host
            .spawn_preset(EntityPreset::Sprite2d, None)
            .expect("spawn_preset should succeed")
            .expect("spawned entity should be returned");
        assert_eq!(host.hierarchy_snapshot(&HashSet::new()).len(), 1);
        assert!(host.can_undo());

        // Edit transform twice and verify command merging collapses them into one undo step.
        let tf0 = host.inspect_selected().unwrap().transform.unwrap();
        let tf1 = Transform::from_xyz(1.0, 2.0, 0.0);
        let tf2 = Transform::from_xyz(3.0, 4.0, 0.0);
        host.execute_command(Box::new(SetTransformCommand::new(spawned, tf0, tf1)))
            .unwrap();
        host.execute_command(Box::new(SetTransformCommand::new(spawned, tf1, tf2)))
            .unwrap();
        assert_eq!(
            host.inspect_selected().unwrap().transform.unwrap().translation,
            tf2.translation
        );

        // Single undo reverts both merged transform edits back to tf0.
        host.undo().unwrap();
        assert_eq!(
            host.inspect_selected().unwrap().transform.unwrap().translation,
            tf0.translation
        );
        host.redo().unwrap();
        assert_eq!(
            host.inspect_selected().unwrap().transform.unwrap().translation,
            tf2.translation
        );

        // Save to temp .rscene.ron, clear scene, and re-open.
        let tmp_path = std::env::temp_dir().join("replicant_editor_phase2_test.rscene.ron");
        host.save_scene_to_path(&tmp_path).unwrap();
        assert!(!host.is_dirty());

        host.new_scene();
        assert!(host.hierarchy_snapshot(&HashSet::new()).is_empty());

        host.open_scene_from_path(&tmp_path).unwrap();
        let rows = host.hierarchy_snapshot(&HashSet::new());
        assert_eq!(rows.len(), 1);
        assert_eq!(
            host.inspect_selected().unwrap().transform.unwrap().translation,
            tf2.translation
        );

        let _ = std::fs::remove_file(&tmp_path);
        host.shutdown();
    }
}
