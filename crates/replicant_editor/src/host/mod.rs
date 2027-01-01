//! Main-thread host bridging Replicant's [`BuiltApp`] into GPUI's event loop,
//! plus Undo/Redo command dispatch, selection, hierarchy/inspector snapshots,
//! and `.rscene.ron` scene save/load.

pub mod focus;
pub mod mode;
pub mod viewport_sink;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use cerberus::ecs::{Entity, World};
use cerberus::events::EventReader;
use cerberus::scheduler::{NonSendMut, Res, ResMut};
use glam::{Mat4, Vec2};
use gpui::RenderImage;
use replicant::gfx::{
    CompiledFrameDrawLists, DEFAULT_VIEWPORT_DRAW_PHASES, Frame2dDraw, FrameDebugDraw,
    FrameOverlay, GraphicsConfig, GraphicsEngine, ResourceState, RhiError, TextureFormat, ViewId,
    ViewportDrawConfig, record_2d_pass, record_debug_draw_pass, record_overlay_pass,
    record_viewport_draw_lists_pass_with_depth,
};
use replicant::audio::{TYPE_NAME_AUDIO_LISTENER, TYPE_NAME_AUDIO_SOURCE};
use replicant::audio_core::AudioBusId;
use replicant::console::{
    CVarRegistry, Console, ConsoleLevel, ConsoleLine, execute_command_line, set_cvar_in_world,
};
use replicant::scene::{
    TYPE_NAME_AMBIENT_LIGHT_2D, TYPE_NAME_CAMERA_2D, TYPE_NAME_LIGHT_OCCLUDER_2D, TYPE_NAME_NAME,
    TYPE_NAME_POINT_LIGHT_2D, TYPE_NAME_SCRIPT_DATA, TYPE_NAME_SORT_ORDER_2D, TYPE_NAME_SPRITE,
    TYPE_NAME_SVG_2D, TYPE_NAME_SVG_ANIMATOR, TYPE_NAME_SVG_NODE_OVERRIDES,
    TYPE_NAME_SVG_RIG_INSTANCE, TYPE_NAME_SVG_SOCKET_ATTACHMENT, TYPE_NAME_TRANSFORM,
};
use replicant::script_sdk::{PropertyKind, PropertySchema, ScriptLogLevel, ScriptTypeKind, ScriptValue};
use replicant::{
    ActionMap, ActionMapDocument, ActiveActionMap, ActivePlaySession, AmbientLight2d, App,
    AppError, AssetLoadProgress, AssetPath, AssetServer, AudioListener, AudioSource, AudioSystem, BuiltApp, Camera2d, Children, Collider2d, Collider3d, CollisionBridge2d,
    SpriteColliderFit,
    CollisionBridge3d, CollisionDebugConfig, CollisionDebugPlugin,
    CollisionPlugin, Color, ConsolePlugin, DebugDrawPlugin, TYPE_NAME_COLLIDER_2D,
    TYPE_NAME_COLLIDER_3D,
    DefaultPlugins, EditorVisibilityFilter, EntityMap, FileSystem, FrameControl, GamepadPoller,
    GraphicsPlugin, InputEvent,
    InputState,
    IntoSystemConfigs, IntoSystemSetConfigs, IsolationPolicy, LayerMask, Light2dExtractionStats,
    LightOccluder2d, LightOccluderDebugConfig, Lighting2dDebugDrawPlugin, Lighting2dDebugState,
    LightingDebugView2d, MountId, Name, NativeFsBackend,
    Parent, PlaySessionId, Plugin, PluginGroup, PointLight2d, PointLightDebugConfig, PostUpdateSet,
    PrefabAsset,
    PrefabDocument, PrefabInstance, RenderSet,
    SaveOptions, SceneAssignment, SceneDocument, SceneEntityId, SceneEvent, SceneId, SceneManager,
    SceneMember, SceneTypeRegistry, SceneValue, ScheduleLabel, ScriptAttachment, ScriptBuildConfig,
    ScriptBuildHandle, ScriptBuildRunner, ScriptData, ScriptHost, ScriptPlugin, SerializeContext,
    SortOrder2d, SortingLayer, SpawnOptions, Sprite, Sprite2dPlugin, StorageDomain, Svg2d,
    SvgAnim2dPlugin, SvgAnimator, SvgClip, SvgGraph, SvgNodeOverrides, SvgRig, SvgRigInstance,
    SvgSocketAttachment, TextureAsset, Transform, Transient, UnknownTypePolicy, UntypedHandle,
    VfsPath, VfsUri, ViewportRenderPlugin, ViewportScale, WindowPlugin, from_scene_value,
    invalidate_subtree_transform_caches, is_descendant_or_self, load_wasm_script_asset,
    parent_relative_mat4, record_2d_viewport_graph, save_prefab, save_world_to_ron,
    scene_manager_lifecycle_system, set_parent, spawn_scene, spawn_scene_with_assets,
    spawn_spatial, spawn_svg_socket_collider,
};
use replicant_svg_anim::{ClipId, SkinId, SlotId, SocketId, VariantId};

use replicant_publish::{
    PublishDiagnosticLevel, PublishError, PublishHandle, PublishOptions, PublishProgress,
    PublishResult, PublishRunner,
};

use crate::commands::{
    DeleteEntityCommand, DuplicateOptions, DuplicateSubtreeCommand, EditorCommand, EntityPreset,
    RecenterOriginCommand, ReparentEntityCommand, ResizeSpriteCommand, SetComponentCommand,
    SetTransformCommand, SpawnEntityCommand, SpawnPrefabCommand, UndoStack,
};
use crate::project::{
    DebugGizmoCategory, DebugGizmoMode, DebugGizmoPrefs, LoadedProject, ProjectSession,
    ProjectTemplate, ResolvedDebugGizmos,
};
use crate::registry::{AddableComponentEntry, ComponentDomain, EditorComponentRegistry};
use crate::viewport::{
    EditorCamera2d, EditorCamera2dTag, EditorGizmoState, GizmoAxis, GizmoFrame2d, GizmoSpace,
    GizmoTool, ViewportMode, apply_gizmo_drag_2d, apply_sprite_size_drag_2d,
    draw_editor_2d_gizmos_system, draw_editor_2d_grid_system, hit_test_gizmo_2d,
    is_primitive_sprite, pick_entity_2d_in_layers, resolve_sprite_world_size,
    sync_editor_camera_2d_system, upload_editor_hover_highlight_2d_system,
};
pub use focus::{
    EditorFocusPresentation, EditorFocusState, EditorPostUpdateSet, FocusBreadcrumbItem,
    FocusBreadcrumbSnapshot, FocusCameraSnapshot, FocusCameraSnapshot2d, FocusCameraSnapshot3d,
    FocusEditPolicy, FocusFrame, FocusSelectionSnapshot, FocusStack,
    apply_entity_focus_space_system, compute_focus_subtree_bounds_2d,
    frame_editor_camera_2d_for_focus, resolve_focus_edit_policy,
};
pub use mode::{EditorMode, PlaySessionSnapshot};
pub use viewport_sink::{
    ActiveViewportSink, ReadbackFrameSink, SharedSurfaceCapabilities, SharedSurfaceFrameSink,
    ViewportFrame, ViewportFrameSink, ViewportSinkKind,
};

/// Live mixer bus snapshot displayed in the Audio Mixer panel.
#[derive(Debug, Clone)]
pub struct AudioBusSnapshot {
    pub id: AudioBusId,
    pub label: &'static str,
    pub gain: f32,
    pub muted: bool,
    pub peak: f32,
}

/// Live audio engine & bus diagnostics snapshot for the Audio Mixer panel.
#[derive(Debug, Clone, Default)]
pub struct AudioMixerSnapshot {
    pub device_name: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub physical_voices: u32,
    pub virtual_voices: u32,
    pub open_streams: usize,
    pub stream_underruns: u64,
    pub dropped_play_commands: u64,
    pub mixer_frames: u64,
    pub output_frames: u64,
    pub gameplay_muted: bool,
    pub buses: Vec<AudioBusSnapshot>,
}

/// File category displayed in the Asset Browser panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetKind {
    Directory,
    Scene,
    Prefab,
    InputMap,
    Texture,
    Svg,
    Gltf,
    Shader,
    Script,
    Audio,
    SoundCue,
    Other,
}

impl AssetKind {
    #[must_use]
    pub const fn badge(self) -> &'static str {
        match self {
            Self::Directory => "DIR",
            Self::Scene => "SCN",
            Self::Prefab => "PFB",
            Self::InputMap => "INP",
            Self::Texture => "TEX",
            Self::Svg => "SVG",
            Self::Gltf => "GLTF",
            Self::Shader => "SLG",
            Self::Script => "SCR",
            Self::Audio => "AUD",
            Self::SoundCue => "CUE",
            Self::Other => "FILE",
        }
    }

    #[must_use]
    pub fn from_path(path: &Path, is_dir: bool) -> Self {
        if is_dir {
            return Self::Directory;
        }
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if name.ends_with(".rscene.ron") {
            Self::Scene
        } else if name.ends_with(".rprefab.ron") {
            Self::Prefab
        } else if name.ends_with(".rinput.ron") {
            Self::InputMap
        } else if name.ends_with(".rcue.ron") || name.ends_with(".rcue") {
            Self::SoundCue
        } else if name.ends_with(".wav")
            || name.ends_with(".ogg")
            || name.ends_with(".flac")
            || name.ends_with(".mp3")
        {
            Self::Audio
        } else if name.ends_with(".png")
            || name.ends_with(".jpg")
            || name.ends_with(".jpeg")
            || name.ends_with(".ktx2")
        {
            Self::Texture
        } else if name.ends_with(".svg") {
            Self::Svg
        } else if name.ends_with(".glb") || name.ends_with(".gltf") {
            Self::Gltf
        } else if name.ends_with(".slang") {
            Self::Shader
        } else if name.ends_with(".wasm") || name.ends_with(".rs") {
            Self::Script
        } else {
            Self::Other
        }
    }
}

/// Entry displayed in the Asset Browser panel.
#[derive(Debug, Clone)]
pub struct AssetEntry {
    pub name: String,
    pub rel_path: PathBuf,
    pub is_dir: bool,
    pub kind: AssetKind,
}

/// Snapshot of a registered CVar for the Console/CVar panel.
#[derive(Debug, Clone)]
pub struct CVarSnapshot {
    pub name: String,
    pub value: String,
    pub description: String,
}

/// Configuration for launching an [`EngineHost`].
#[derive(Debug, Clone)]
pub struct EditorConfig {
    pub title: String,
    pub initial_viewport_size: (u32, u32),
    pub initial_mode: ViewportMode,
    pub graphics: GraphicsConfig,
    pub sink_kind: ViewportSinkKind,
    /// Optional root directory mounted at `StorageDomain::Assets` for the Asset Browser
    /// (used by tests/headless harnesses when no [`LoadedProject`] is supplied).
    pub assets_root: Option<PathBuf>,
    /// Optional dedicated Replicant project to load immediately on startup.
    pub initial_project: Option<LoadedProject>,
    /// When `true` (default), spawns a small demo 2D scene if the world has no `Sprite`s yet
    /// and no `initial_project` was provided.
    pub spawn_demo_scene: bool,
}

impl Default for EditorConfig {
    fn default() -> Self {
        Self {
            title: "Replicant Editor".to_string(),
            initial_viewport_size: (960, 600),
            initial_mode: ViewportMode::Mode2D,
            graphics: GraphicsConfig::default(),
            sink_kind: ViewportSinkKind::Readback,
            assets_root: None,
            initial_project: None,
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
    Camera3d,
    Light3d,
    Node,
}

impl EntityKind {
    #[must_use]
    pub const fn badge(self) -> &'static str {
        match self {
            Self::Sprite => "SPR",
            Self::Camera2d | Self::Camera3d => "CAM",
            Self::Light2d | Self::Light3d => "LGT",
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
    /// `true` when this entity is the active Entity Focus Mode root.
    pub is_focus_root: bool,
    /// `true` when this entity owns a [`PrefabInstance`] component.
    pub is_prefab_instance: bool,
}

/// Kind of convenience child entity to spawn attached to a rig socket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SocketAttachmentSpawnKind {
    /// Child with `SvgSocketAttachment` + `Collider2d` (via `spawn_svg_socket_collider`).
    Collider,
    /// Child with `SvgSocketAttachment` + `LightOccluder2d`.
    Occluder,
}

/// Resolved metadata for an entity's [`SvgRigInstance`] component in the Inspector.
#[derive(Debug, Clone)]
pub struct InspectedSvgRig {
    pub instance: SvgRigInstance,
    pub rig_path: Option<String>,
    pub rig_name: Option<String>,
    /// Available skins `(SkinId, name)` from the loaded/inline rig.
    pub available_skins: Vec<(SkinId, String)>,
    /// Available slots `(SlotId, slot_name, default_variant, Vec<(VariantId, variant_name)>)`.
    pub available_slots: Vec<(SlotId, String, Option<VariantId>, Vec<(VariantId, String)>)>,
    /// Available sockets `(SocketId, name)` from the loaded/inline rig.
    pub available_sockets: Vec<(SocketId, String)>,
    pub component_count: usize,
    pub binding_diagnostics: Vec<String>,
}

/// Candidate `.svgrig.ron` / `.svgrig.postcard` entry annotated with compatibility for an entity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SvgRigCandidate {
    pub path: String,
    pub primary_svg: Option<String>,
    pub compatible: bool,
}

/// Single clip registration entry inside [`InspectedSvgAnimator`].
#[derive(Debug, Clone)]
pub struct InspectedSvgClipEntry {
    pub clip_id: ClipId,
    pub asset_path: Option<String>,
    pub name: String,
    pub duration: f32,
    pub is_inline: bool,
}

/// Resolved metadata for an entity's [`SvgAnimator`] component in the Inspector.
#[derive(Debug, Clone)]
pub struct InspectedSvgAnimator {
    pub animator: SvgAnimator,
    pub clips: Vec<InspectedSvgClipEntry>,
    pub graph_path: Option<String>,
    pub graph_name: Option<String>,
    pub graph_state_names: Vec<String>,
    pub current_time: f32,
    pub current_duration: f32,
}

/// Snapshot of the currently selected entity for the Inspector panel.
#[derive(Debug, Clone)]
pub struct InspectedEntity {
    pub entity: Entity,
    pub name: String,
    pub parent: Option<Entity>,
    pub transform: Option<Transform>,
    pub sprite: Option<Sprite>,
    /// Relative VFS asset path of `sprite.texture` when assigned (e.g. `"knight.png"`).
    pub sprite_texture_path: Option<String>,
    /// Resolved world-space `(width, height)` of `sprite` (explicit `custom_size` or
    /// auto-sized texture/atlas dimensions divided by the active `sprite_ppu`).
    pub sprite_resolved_size: Option<Vec2>,
    /// Non-fatal SVG loader diagnostics (unsupported features, fallbacks, limits) when `sprite.svg` is set.
    pub svg_diagnostics: Vec<String>,
    /// Resolved local-space occluder segments matching `sprite` (including exact SVG vector contours
    /// when `sprite.svg` is set), used by the Inspector's `LightOccluder2d` card for segment count
    /// readout and "Bake to Custom" / "Match Sprite" presets.
    pub sprite_occluder_segments: Option<Vec<[Vec2; 2]>>,
    /// Resolved `(Shape2d, Pose2d)` matching `sprite` (including SVG-aware bounds and convex hull
    /// when `sprite.svg` is set), used by the Inspector's `Collider2d` card for readout,
    /// "Bake to Custom", and "Match Sprite".
    pub sprite_collider_resolved: Option<(
        replicant::collision_core::Shape2d,
        replicant::collision_core::Pose2d,
    )>,
    pub sort_order: Option<SortOrder2d>,
    pub camera_2d: Option<Camera2d>,
    pub point_light_2d: Option<PointLight2d>,
    pub light_occluder_2d: Option<LightOccluder2d>,
    pub collider_2d: Option<Collider2d>,
    pub collider_3d: Option<Collider3d>,
    pub audio_source: Option<AudioSource>,
    pub audio_listener: Option<AudioListener>,
    pub svg_rig_instance: Option<InspectedSvgRig>,
    pub svg_animator: Option<InspectedSvgAnimator>,
    pub svg_node_overrides: Option<SvgNodeOverrides>,
    pub svg_2d: Option<Svg2d>,
    /// Relative VFS asset path of `svg_2d.asset` when assigned (e.g. `"hero.svg"`).
    pub svg_2d_asset_path: Option<String>,
    pub svg_socket_attachment: Option<SvgSocketAttachment>,
    /// Sockets `(SocketId, name)` defined on this entity's parent `SvgRigInstance` (if any).
    pub parent_rig_sockets: Vec<(SocketId, String)>,
    pub script_data: Option<ScriptData>,
    /// Exported script types (`(type_name, ScriptTypeKind, allow_multiple)`) from currently loaded script modules.
    pub available_script_types: Vec<(String, ScriptTypeKind, bool)>,
    /// Property schemas keyed by script type name from currently loaded script modules.
    pub script_schemas: HashMap<String, PropertySchema>,
    /// All other registered components on this entity serialized via [`SceneTypeRegistry`].
    pub generic_components: Vec<(String, SceneValue)>,
    /// Components from [`EditorComponentRegistry`] not yet attached to this entity.
    pub addable_components: Vec<AddableComponentEntry>,
    /// Active editor viewport mode (2D or 3D) when this snapshot was taken.
    pub viewport_mode: ViewportMode,
    /// `true` when this entity is pinned as the active Entity Focus Mode root.
    pub is_focus_root: bool,
}

/// Non-send ECS resource owning the offscreen [`ActiveViewportSink`] and desired physical size.
struct EditorViewportState {
    sink: ActiveViewportSink,
    desired_size: (u32, u32),
    latest_frame: Option<ViewportFrame>,
}

/// ECS resource synchronized by [`pie_scene_transition_sync_system`] when a script transitions
/// scenes during an active Play-In-Editor session.
#[derive(Debug, Default)]
struct PieTransitionState {
    pie_scene: Option<SceneId>,
    transitioned: bool,
}

/// Centralized `PostUpdate` system (after `PostUpdateSet::SceneSpawn`) that tracks
/// [`SceneEvent::TransitionCompleted`] for the active [`PlaySessionId`] regardless of which
/// frame-stepping path (`step_frame` vs `step_play_frame`) is executing.
fn pie_scene_transition_sync_system(
    mut reader: EventReader<SceneEvent>,
    mode: Res<EditorMode>,
    active_session: Res<ActivePlaySession>,
    manager: Res<SceneManager>,
    mut pie_state: ResMut<PieTransitionState>,
    mut editor_cam: ResMut<EditorCamera2d>,
) {
    let expected_tag = active_session.session_tag();
    for ev in reader.read() {
        let SceneEvent::TransitionCompleted {
            from,
            to,
            session_tag,
            ..
        } = ev
        else {
            continue;
        };

        if !mode.is_playing_or_paused() || expected_tag.is_none() || *session_tag != expected_tag {
            continue;
        }

        if *from == pie_state.pie_scene || from.is_none() {
            pie_state.pie_scene = Some(*to);
            pie_state.transitioned = true;
            if let Some(layer) = manager.layer_of(*to) {
                editor_cam.render_layers = layer.mask();
            }
        }
    }
}

/// Plugin registered by [`EngineHost`] to wire offscreen 2D/3D viewport rendering and
/// editor camera/grid systems into Replicant's schedules.
struct EditorHostPlugin {
    initial_size: (u32, u32),
    initial_mode: ViewportMode,
    target_format: TextureFormat,
    sink_kind: ViewportSinkKind,
}

impl Plugin for EditorHostPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(self.initial_mode)
            .init_resource::<EditorMode>()
            .init_resource::<ActivePlaySession>()
            .init_resource::<PieTransitionState>()
            .init_resource::<EditorCamera2d>()
            .init_resource::<EditorGizmoState>()
            .init_resource::<EditorFocusState>()
            .init_resource::<EditorFocusPresentation>()
            .init_resource::<EditorVisibilityFilter>()
            .add_systems(ScheduleLabel::Update, sync_editor_camera_2d_system)
            .configure_sets(
                ScheduleLabel::PostUpdate,
                EditorPostUpdateSet::FocusProject
                    .after(PostUpdateSet::TransformPropagate)
                    .before(PostUpdateSet::BoundsAndSpatial),
            )
            .add_systems(
                ScheduleLabel::PostUpdate,
                (
                    pie_scene_transition_sync_system.after(PostUpdateSet::SceneSpawn),
                    apply_entity_focus_space_system.in_set(EditorPostUpdateSet::FocusProject),
                    draw_editor_2d_grid_system.after(PostUpdateSet::BoundsAndSpatial),
                    draw_editor_2d_gizmos_system.after(PostUpdateSet::BoundsAndSpatial),
                ),
            )
            .add_systems(
                ScheduleLabel::Render,
                (
                    upload_editor_hover_highlight_2d_system.in_set(RenderSet::Upload),
                    render_editor_offscreen_viewport_system
                        .in_set(RenderSet::Submit)
                        .weight(500),
                ),
            );
    }

    fn finish(&self, app: &mut App) -> Result<(), AppError> {
        let sink = match app.world().non_send_resource::<GraphicsEngine>() {
            Some(engine) => {
                ActiveViewportSink::new_for_engine(self.sink_kind, self.target_format, engine)
            }
            None => ActiveViewportSink::new(
                self.sink_kind,
                self.target_format,
                replicant::rhi::Backend::Vulkan,
            ),
        };
        app.insert_non_send_resource(EditorViewportState {
            sink,
            desired_size: self.initial_size,
            latest_frame: None,
        });
        Ok(())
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

    vp_state.sink.prepare_frame_sync(&mut engine);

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
    vp_state.latest_frame = vp_state.sink.poll_latest_frame(&engine)?;
    frame.frame_number = frame_num;
    frame.presented_frames += 1;
    Ok(())
}

/// Snapshot of lightweight editor stats displayed in the GPUI toolbar.
#[derive(Debug, Clone, Copy)]
pub struct EditorStats {
    pub frame_count: u64,
    pub viewport_size: (u32, u32),
    pub camera_center: Vec2,
    pub camera_zoom: f32,
    pub grid_step: f32,
    pub grid_px: f32,
    pub grid_game_px: f32,
    pub active_cam_ppu: f32,
    pub has_active_cam: bool,
    pub adaptive_grid: bool,
    pub mode: ViewportMode,
    pub sink_name: &'static str,
    pub asset_progress: AssetLoadProgress,
    pub publish_progress: Option<PublishProgress>,
}

impl Default for EditorStats {
    fn default() -> Self {
        Self {
            frame_count: 0,
            viewport_size: (0, 0),
            camera_center: Vec2::ZERO,
            camera_zoom: 1.0,
            grid_step: 1.0,
            grid_px: 32.0,
            grid_game_px: 32.0,
            active_cam_ppu: 32.0,
            has_active_cam: false,
            adaptive_grid: false,
            mode: ViewportMode::Mode2D,
            sink_name: "Readback",
            asset_progress: AssetLoadProgress::default(),
            publish_progress: None,
        }
    }
}

/// Active 2D gizmo drag state committed as a single undoable command on release.
enum GizmoDragSession {
    Transform {
        entity: Entity,
        tool: GizmoTool,
        axis: GizmoAxis,
        initial_tf: Transform,
        parent_world_mat: Mat4,
        frame: GizmoFrame2d,
        drag_start_world: Vec2,
        latest_tf: Transform,
    },
    SpriteSize {
        entity: Entity,
        axis: GizmoAxis,
        initial_tf: Transform,
        parent_world_mat: Mat4,
        initial_custom_size: Option<Vec2>,
        initial_size: Vec2,
        anchor: Vec2,
        drag_start_world: Vec2,
        latest_tf: Transform,
        latest_size: Vec2,
    },
}

/// Snapshot of an open editor scene tab for rendering the scene tab bar.
#[derive(Debug, Clone)]
pub struct SceneTabSnapshot {
    pub scene_id: SceneId,
    pub title: String,
    pub path: Option<PathBuf>,
    pub is_active: bool,
    pub is_dirty: bool,
    pub layer_slot: u8,
}

struct EditorSceneTab {
    scene_id: SceneId,
    name: String,
    path: Option<PathBuf>,
    undo: UndoStack,
    selected: Option<Entity>,
    focus_stack: FocusStack,
}

/// Owns a compiled Replicant [`BuiltApp`], per-scene [`EditorSceneTab`]s (each with its own
/// [`SceneId`], [`UndoStack`], selection, and path), isolated Play-In-Editor session,
/// mounted assets root, and active gizmo drag on GPUI's main thread.
pub struct EngineHost {
    app: Option<BuiltApp>,
    component_registry: EditorComponentRegistry,
    tabs: Vec<EditorSceneTab>,
    active_tab: usize,
    next_untitled_index: usize,
    pie_scene: Option<SceneId>,
    pie_selected: Option<Entity>,
    next_play_session_id: u64,
    active_project: Option<LoadedProject>,
    assets_root: Option<PathBuf>,
    assets_mount_id: Option<MountId>,
    project_epoch: u64,
    last_status: Option<String>,
    gizmo_drag: Option<GizmoDragSession>,
    viewport_hovered: Option<Entity>,
    hierarchy_hovered: Option<Entity>,
    script_build_handle: Option<ScriptBuildHandle>,
    script_build_epoch: u64,
    publish_handle: Option<PublishHandle>,
    publish_epoch: u64,
    last_publish_result: Option<Result<PublishResult, String>>,
    script_manifest_path: Option<PathBuf>,
    last_created_script_path: Option<PathBuf>,
    next_script_index: usize,
    last_script_revision: u64,
    pending_script_reload: bool,
    ui_dirty: bool,
    gamepad_poller: GamepadPoller,
    gamepad_event_scratch: Vec<InputEvent>,
    pie_window_active: bool,
    debug_gizmos: DebugGizmoPrefs,
}

impl EngineHost {
    /// Builds and starts a headless-GPU Replicant [`BuiltApp`] ready to be stepped by GPUI.
    pub fn new(config: EditorConfig) -> Result<Self, AppError> {
        let target_format = TextureFormat::Bgra8Unorm;
        let initial_assets_root = config
            .initial_project
            .as_ref()
            .map(LoadedProject::assets_dir)
            .or_else(|| config.assets_root.clone());

        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(WindowPlugin::disabled())
                .set(GraphicsPlugin::headless(config.graphics.clone()))
                .disable::<ViewportRenderPlugin>()
                .add(Sprite2dPlugin {
                    headless_target_format: target_format,
                })
                .add(DebugDrawPlugin {
                    headless_target_format: target_format,
                    ..DebugDrawPlugin::default()
                })
                .add(CollisionPlugin)
                .add(CollisionDebugPlugin::enabled())
                .add(Lighting2dDebugDrawPlugin::enabled())
                .add(ConsolePlugin {
                    install_logger: false,
                    ..ConsolePlugin::default()
                })
                .add(ScriptPlugin::new())
                .add(EditorHostPlugin {
                    initial_size: config.initial_viewport_size,
                    initial_mode: config.initial_mode,
                    target_format,
                    sink_kind: config.sink_kind,
                }),
        );

        if !app.is_plugin_added::<SvgAnim2dPlugin>() {
            app.add_plugins(SvgAnim2dPlugin);
        }

        let mut built = app.build()?;
        let mut assets_mount_id = None;
        if let Some(ref root) = initial_assets_root
            && let Some(fs) = built.world().resource::<FileSystem>()
            && let Ok(backend) = NativeFsBackend::new_read_only(root)
                .and_then(|b| b.with_watch(Duration::from_millis(250)))
        {
            assets_mount_id = Some(fs.mount(StorageDomain::Assets, 0, Arc::new(backend)));
        }

        let edit_scene = built
            .world_mut()
            .resource_mut::<SceneManager>()
            .ok_or_else(|| AppError::custom("SceneManager missing"))?
            .create_empty("Scene 1", IsolationPolicy::Dedicated)
            .map_err(|e| AppError::custom(e.to_string()))?;
        let edit_layer = built
            .world()
            .resource::<SceneManager>()
            .and_then(|m| m.layer_of(edit_scene))
            .unwrap_or_default();

        Self::spawn_editor_camera(&mut built, edit_layer.mask());
        let initial_selected = if config.initial_project.is_none() && config.spawn_demo_scene {
            Self::spawn_demo_2d_scene(&mut built, edit_scene)
        } else {
            None
        };
        built.run_startup()?;
        // Start with simulation Time paused in Edit mode.
        if let Some(time) = built.world_mut().resource_mut::<replicant::Time>() {
            time.pause();
        }
        if let Some(cam) = built.world_mut().resource_mut::<EditorCamera2d>() {
            cam.render_layers = edit_layer.mask();
        }
        if let Some(gizmo) = built.world_mut().resource_mut::<EditorGizmoState>() {
            gizmo.selected = initial_selected;
        }

        let initial_tab = EditorSceneTab {
            scene_id: edit_scene,
            name: "Scene 1".to_string(),
            path: None,
            undo: UndoStack::default(),
            selected: initial_selected,
            focus_stack: FocusStack::new(),
        };

        let mut host = Self {
            app: Some(built),
            component_registry: EditorComponentRegistry::with_builtins(),
            tabs: vec![initial_tab],
            active_tab: 0,
            next_untitled_index: 2,
            pie_scene: None,
            pie_selected: None,
            next_play_session_id: 1,
            active_project: None,
            assets_root: initial_assets_root,
            assets_mount_id,
            project_epoch: 0,
            last_status: None,
            gizmo_drag: None,
            viewport_hovered: None,
            hierarchy_hovered: None,
            script_build_handle: None,
            script_build_epoch: 0,
            publish_handle: None,
            publish_epoch: 0,
            last_publish_result: None,
            script_manifest_path: None,
            last_created_script_path: None,
            next_script_index: 1,
            last_script_revision: 0,
            pending_script_reload: false,
            ui_dirty: false,
            gamepad_poller: GamepadPoller::new(),
            gamepad_event_scratch: Vec::new(),
            pie_window_active: true,
            debug_gizmos: DebugGizmoPrefs::default(),
        };

        host.apply_debug_gizmos_for_mode();
        if let Some(project) = config.initial_project {
            if let Err(err) = host.open_project(project) {
                log::error!("Failed to open initial project: {err}");
            }
        } else if host.assets_root.is_some() {
            let preloaded = host.preload_script_assets();
            if preloaded > 0 {
                host.last_status = Some(format!("Preloaded {preloaded} script module(s)"));
            }
        }
        Ok(host)
    }

    // -------------------------------------------------------------------------
    // Project Lifecycle (Isolated Assets, Scripts & Session Support)
    // -------------------------------------------------------------------------

    #[inline]
    #[must_use]
    pub fn active_project(&self) -> Option<&LoadedProject> {
        self.active_project.as_ref()
    }

    #[inline]
    #[must_use]
    pub const fn has_active_project(&self) -> bool {
        self.active_project.is_some()
    }

    #[must_use]
    pub fn active_project_name(&self) -> Option<&str> {
        self.active_project.as_ref().map(LoadedProject::name)
    }

    #[must_use]
    pub fn scripts_root(&self) -> Option<PathBuf> {
        if let Some(ref project) = self.active_project {
            return Some(project.scripts_dir());
        }
        self.assets_root.as_ref().map(|r| r.join("scripts"))
    }

    #[must_use]
    pub fn has_unsaved_scene_changes(&self) -> bool {
        self.tabs.iter().any(|t| t.undo.is_dirty())
    }

    /// Opens `project`, unmounting any previous project's assets/scripts/scenes, mounting
    /// `project.assets_dir()` at `StorageDomain::Assets`, preloading `.wasm` scripts, and
    /// restoring any saved [`ProjectSession`] scenes (or `manifest.default_scene`).
    pub fn open_project(
        &mut self,
        project: LoadedProject,
    ) -> Result<Option<ProjectSession>, String> {
        if self.editor_mode().is_playing_or_paused() {
            self.stop_play_mode()?;
        }

        // 1. Bump epoch so any in-flight background script build from the previous project is ignored.
        self.project_epoch = self.project_epoch.wrapping_add(1);
        self.script_build_handle = None;
        self.publish_handle = None;
        self.last_publish_result = None;
        self.last_created_script_path = None;
        self.pending_script_reload = false;
        self.gizmo_drag = None;

        // 2. Unload all open scenes, clear ScriptHost & AssetServer, and remount Assets VFS.
        let assets_dir = project.assets_dir();
        if let Some(app) = self.app.as_mut() {
            let world = app.world_mut();
            let old_ids: Vec<SceneId> = self.tabs.iter().map(|t| t.scene_id).collect();
            if let Some(mgr) = world.resource_mut::<SceneManager>() {
                for id in old_ids {
                    mgr.unload(id);
                }
            }
            scene_manager_lifecycle_system(world);

            if let Some(script_host) = world.resource_mut::<ScriptHost>() {
                script_host.clear();
            }

            // Remount StorageDomain::Assets and clear AssetServer path cache.
            if let Some(fs) = world.remove_resource::<FileSystem>() {
                if let Some(old_mount) = self.assets_mount_id.take() {
                    fs.unmount(old_mount);
                }
                if let Some(server) = world.resource_mut::<AssetServer>() {
                    server.clear_for_remount(&fs);
                }
                let backend = NativeFsBackend::new_read_only(&assets_dir)
                    .and_then(|b| b.with_watch(Duration::from_millis(250)))
                    .map_err(|e| {
                        format!(
                            "Failed to mount project assets '{}': {e}",
                            assets_dir.display()
                        )
                    })?;
                self.assets_mount_id = Some(fs.mount(StorageDomain::Assets, 0, Arc::new(backend)));
                world.insert_resource(fs);
            }

            let fresh_scene = world
                .resource_mut::<SceneManager>()
                .ok_or_else(|| "SceneManager missing".to_string())?
                .create_empty("Scene 1", IsolationPolicy::Dedicated)
                .map_err(|e| e.to_string())?;
            self.tabs = vec![EditorSceneTab {
                scene_id: fresh_scene,
                name: "Scene 1".to_string(),
                path: None,
                undo: UndoStack::default(),
                selected: None,
                focus_stack: FocusStack::new(),
            }];
            self.active_tab = 0;
            self.next_untitled_index = 2;
        }

        self.assets_root = Some(assets_dir);
        self.script_manifest_path = Some(project.scripts_manifest_path());
        self.active_project = Some(project.clone());
        self.next_script_index = 1;
        self.sync_editor_camera_layers();
        self.sync_gizmo_selection();
        self.sync_editor_focus_state();

        // 3. Preload any compiled .wasm modules in <project>/assets/scripts/ and default input map.
        let preloaded = self.preload_script_assets();
        self.load_project_default_input_map();

        // 4. Restore per-project session scenes or default scene.
        let session = ProjectSession::load(&project);
        let mut restored_any_scene = false;
        if let Some(ref s) = session {
            let mut opened_ids = Vec::new();
            for rel in &s.open_scenes {
                let abs = project.assets_dir().join(rel);
                if abs.is_file() {
                    match self.open_scene_in_tab(&abs) {
                        Ok(id) => {
                            opened_ids.push(id);
                            restored_any_scene = true;
                        }
                        Err(err) => {
                            log::warn!("Skipping scene '{}': {err}", abs.display());
                        }
                    }
                }
            }
            if !opened_ids.is_empty() {
                let target_idx = s.active_scene_index.min(opened_ids.len() - 1);
                let _ = self.switch_to_scene(opened_ids[target_idx]);
            }
            let vp_mode = if s.viewport_mode.eq_ignore_ascii_case("3d") {
                ViewportMode::Mode3D
            } else {
                ViewportMode::Mode2D
            };
            self.set_viewport_mode(vp_mode);
            self.set_gizmo_space(GizmoSpace::from_str_lossy(&s.gizmo_space));
            self.set_camera_2d(
                Vec2::new(s.camera_2d_center[0], s.camera_2d_center[1]),
                s.camera_2d_zoom,
            );
        }

        if !restored_any_scene
            && let Some(default_scene) = project.default_scene_abs_path()
            && default_scene.is_file()
        {
            let _ = self.open_scene_in_tab(&default_scene);
        }

        let msg = if preloaded > 0 {
            format!(
                "Opened project '{}' ({preloaded} script module(s))",
                project.name()
            )
        } else {
            format!("Opened project '{}'", project.name())
        };
        if let Some(app) = self.app.as_mut()
            && let Some(console) = app.world_mut().resource_mut::<Console>()
        {
            console.push_line(
                ConsoleLevel::Info,
                format!(
                    "[project] Opened '{}' at {}",
                    project.name(),
                    project.root().display()
                ),
            );
        }
        self.last_status = Some(msg);
        self.ui_dirty = true;
        Ok(session)
    }

    /// Creates a new isolated Replicant project on disk, opens it, and initializes its starter
    /// scene (`assets/scenes/main.rscene.ron`).
    pub fn create_project(
        &mut self,
        parent_dir: &Path,
        name: &str,
        template: ProjectTemplate,
    ) -> Result<LoadedProject, String> {
        let project = LoadedProject::create(parent_dir, name, template)?;
        let _ = self.open_project(project.clone())?;

        if template == ProjectTemplate::Starter2d {
            let edit_scene = self.edit_scene_id();
            if let Some(app) = self.app.as_mut() {
                let first = Self::spawn_demo_2d_scene(app, edit_scene);
                self.active_tab_mut().selected = first;
                self.sync_gizmo_selection();
            }
        }

        if let Some(default_scene) = project.default_scene_abs_path() {
            self.save_scene_to_path(&default_scene)?;
        }

        self.last_status = Some(format!("Created project '{}'", project.name()));
        self.ui_dirty = true;
        Ok(project)
    }

    /// Closes the active project, unloading all scenes, scripts, and VFS mounts, and returns
    /// the host to the no-project state.
    pub fn close_project(&mut self) -> Result<(), String> {
        if self.editor_mode().is_playing_or_paused() {
            self.stop_play_mode()?;
        }
        self.project_epoch = self.project_epoch.wrapping_add(1);
        self.script_build_handle = None;
        self.publish_handle = None;
        self.last_publish_result = None;
        self.last_created_script_path = None;
        self.pending_script_reload = false;
        self.gizmo_drag = None;

        if let Some(app) = self.app.as_mut() {
            let world = app.world_mut();
            let old_ids: Vec<SceneId> = self.tabs.iter().map(|t| t.scene_id).collect();
            if let Some(mgr) = world.resource_mut::<SceneManager>() {
                for id in old_ids {
                    mgr.unload(id);
                }
            }
            scene_manager_lifecycle_system(world);

            if let Some(script_host) = world.resource_mut::<ScriptHost>() {
                script_host.clear();
            }
            if let Some(fs) = world.remove_resource::<FileSystem>() {
                if let Some(old_mount) = self.assets_mount_id.take() {
                    fs.unmount(old_mount);
                }
                if let Some(server) = world.resource_mut::<AssetServer>() {
                    server.clear_for_remount(&fs);
                }
                world.insert_resource(fs);
            }

            let fresh_scene = world
                .resource_mut::<SceneManager>()
                .ok_or_else(|| "SceneManager missing".to_string())?
                .create_empty("Scene 1", IsolationPolicy::Dedicated)
                .map_err(|e| e.to_string())?;
            self.tabs = vec![EditorSceneTab {
                scene_id: fresh_scene,
                name: "Scene 1".to_string(),
                path: None,
                undo: UndoStack::default(),
                selected: None,
                focus_stack: FocusStack::new(),
            }];
            self.active_tab = 0;
            self.next_untitled_index = 2;
        }

        self.active_project = None;
        self.assets_root = None;
        self.script_manifest_path = None;
        self.sync_editor_camera_layers();
        self.sync_gizmo_selection();
        self.sync_editor_focus_state();
        self.last_status = Some("Closed project".to_string());
        self.ui_dirty = true;
        Ok(())
    }

    /// Captures a [`ProjectSession`] snapshot for the active project (if any).
    #[must_use]
    pub fn capture_project_session(
        &self,
        open_scripts_abs: &[PathBuf],
        active_script_index: Option<usize>,
        center_mode: &str,
        bottom_tab: &str,
    ) -> Option<ProjectSession> {
        let project = self.active_project.as_ref()?;
        let assets_dir = project.assets_dir();
        let proj_root = project.root();

        let mut open_scenes = Vec::new();
        let mut active_scene_index = 0usize;
        for (idx, tab) in self.tabs.iter().enumerate() {
            if let Some(ref p) = tab.path {
                let rel = p
                    .strip_prefix(&assets_dir)
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|_| p.clone());
                if idx == self.active_tab {
                    active_scene_index = open_scenes.len();
                }
                open_scenes.push(rel);
            }
        }

        let open_scripts: Vec<PathBuf> = open_scripts_abs
            .iter()
            .filter_map(|p| p.strip_prefix(proj_root).ok().map(Path::to_path_buf))
            .collect();

        let stats = self.stats();
        let viewport_mode = match stats.mode {
            ViewportMode::Mode2D => "2d",
            ViewportMode::Mode3D => "3d",
        };

        Some(ProjectSession {
            open_scenes,
            active_scene_index,
            open_scripts,
            active_script_index,
            center_mode: center_mode.to_string(),
            bottom_tab: bottom_tab.to_string(),
            viewport_mode: viewport_mode.to_string(),
            gizmo_space: self.gizmo_space().as_str().to_string(),
            camera_2d_center: [stats.camera_center.x, stats.camera_center.y],
            camera_2d_zoom: stats.camera_zoom,
            ..ProjectSession::default()
        })
    }

    pub fn set_camera_2d(&mut self, center: Vec2, zoom: f32) {
        if let Some(app) = self.app.as_mut()
            && let Some(cam) = app.world_mut().resource_mut::<EditorCamera2d>()
        {
            if center.x.is_finite() && center.y.is_finite() {
                cam.center = center;
            }
            if zoom.is_finite() && zoom > 0.05 {
                cam.zoom = zoom.clamp(0.1, 20.0);
            }
        }
    }

    fn spawn_editor_camera(built: &mut BuiltApp, render_layers: LayerMask) {
        let world = built.world_mut();
        let cam_entity = spawn_spatial(world, Transform::IDENTITY);
        let mut cam = Camera2d::default().with_render_layers(render_layers);
        cam.clear_color = [0.11, 0.12, 0.15, 1.0];
        let _ = world.add_component(cam_entity, cam);
        let _ = world.add_component(cam_entity, EditorCamera2dTag);
        let _ = world.add_component(cam_entity, Transient);
        let _ = world.add_component(cam_entity, Name::new("EditorCamera2D"));
    }

    fn spawn_demo_2d_scene(built: &mut BuiltApp, edit_scene: SceneId) -> Option<Entity> {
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

        let mut mgr = world.remove_resource::<SceneManager>();
        let mut first = None;
        for (label, pos, size, color, order) in demo_sprites {
            let e = spawn_spatial(world, Transform::from_xyz(pos.x, pos.y, 0.0));
            let _ = world.add_component(e, Name::new(label));
            let _ = world.add_component(e, Sprite::solid(size, color));
            let _ = world.add_component(e, SortOrder2d::new(SortingLayer::default(), order));
            if let Some(ref mut m) = mgr {
                let _ = m.register_entity(world, e, edit_scene);
            }
            if first.is_none() {
                first = Some(e);
            }
        }
        if let Some(m) = mgr {
            world.insert_resource(m);
        }
        first
    }

    fn active_tab(&self) -> &EditorSceneTab {
        &self.tabs[self.active_tab]
    }

    fn active_tab_mut(&mut self) -> &mut EditorSceneTab {
        &mut self.tabs[self.active_tab]
    }

    /// Returns the managed [`SceneId`] currently authored in the active Edit tab.
    #[inline]
    #[must_use]
    pub fn edit_scene_id(&self) -> SceneId {
        self.active_tab().scene_id
    }

    /// Returns the active isolated PIE [`SceneId`] while in Play / Paused mode, if any.
    #[inline]
    #[must_use]
    pub const fn pie_scene_id(&self) -> Option<SceneId> {
        self.pie_scene
    }

    /// Returns the currently viewed [`SceneId`] (`pie_scene` in Play/Paused mode, else `edit_scene`).
    #[inline]
    #[must_use]
    pub fn viewed_scene_id(&self) -> SceneId {
        self.pie_scene.unwrap_or_else(|| self.edit_scene_id())
    }

    /// Returns snapshots of all open editor scene tabs in display order.
    #[must_use]
    pub fn scene_tabs(&self) -> Vec<SceneTabSnapshot> {
        let mgr = self
            .app
            .as_ref()
            .and_then(|a| a.world().resource::<SceneManager>());
        self.tabs
            .iter()
            .enumerate()
            .map(|(idx, tab)| {
                let title = tab
                    .path
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .map(|n| scene_display_name(&n.to_string_lossy()))
                    .unwrap_or_else(|| scene_display_name(&tab.name));
                let layer_slot = mgr
                    .and_then(|m| m.layer_of(tab.scene_id))
                    .map_or(0, |l| l.slot());
                SceneTabSnapshot {
                    scene_id: tab.scene_id,
                    title,
                    path: tab.path.clone(),
                    is_active: idx == self.active_tab,
                    is_dirty: tab.undo.is_dirty(),
                    layer_slot,
                }
            })
            .collect()
    }

    /// Adds a brand-new empty scene in its own dedicated [`IsolationLayer`] and switches to it.
    pub fn add_new_scene(&mut self) -> Result<SceneId, String> {
        self.add_new_scene_named(None)
    }

    /// Adds a brand-new empty scene with an optional initial label in its own dedicated
    /// [`IsolationLayer`] and switches to it.
    pub fn add_new_scene_named(&mut self, custom_name: Option<&str>) -> Result<SceneId, String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot add a scene while in Play mode".to_string());
        }
        let prev_scene = self.edit_scene_id();
        let name = match custom_name.map(str::trim).filter(|s| !s.is_empty()) {
            Some(n) => n.to_string(),
            None => {
                let n = format!("Scene {}", self.next_untitled_index);
                self.next_untitled_index += 1;
                n
            }
        };

        let new_scene = {
            let Some(app) = self.app.as_mut() else {
                return Err("EngineHost is shut down".to_string());
            };
            let world = app.world_mut();
            if let Some(mgr) = world.resource_mut::<SceneManager>() {
                mgr.deactivate(prev_scene);
            }
            let id = world
                .resource_mut::<SceneManager>()
                .ok_or_else(|| "SceneManager missing".to_string())?
                .create_empty(name.clone(), IsolationPolicy::Dedicated)
                .map_err(|e| e.to_string())?;
            scene_manager_lifecycle_system(world);
            id
        };

        self.tabs.push(EditorSceneTab {
            scene_id: new_scene,
            name: name.clone(),
            path: None,
            undo: UndoStack::default(),
            selected: None,
            focus_stack: FocusStack::new(),
        });
        self.active_tab = self.tabs.len() - 1;
        self.gizmo_drag = None;
        self.sync_editor_camera_layers();
        self.sync_gizmo_selection();
        self.sync_editor_focus_state();
        self.last_status = Some(format!("Added {name}"));
        Ok(new_scene)
    }

    /// Renames an open scene tab (`scene_id`) to `new_name`.
    ///
    /// - Unsaved scenes update their in-memory tab label and [`SceneManager`] context name.
    /// - Saved scenes rename their `.rscene.ron` file on disk (preserving dirty state and
    ///   updating `manifest.default_scene` if it pointed to the old path).
    pub fn rename_scene(
        &mut self,
        scene_id: SceneId,
        new_name: &str,
    ) -> Result<Option<PathBuf>, String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot rename scenes while in Play mode".to_string());
        }
        let Some(idx) = self.tabs.iter().position(|t| t.scene_id == scene_id) else {
            return Err(format!("Scene {scene_id} is not open in editor tabs"));
        };
        if let Some(existing_path) = self.tabs[idx].path.clone() {
            let new_path = self.rename_scene_file_at(&existing_path, new_name)?;
            return Ok(Some(new_path));
        }

        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Err("Scene name cannot be empty".to_string());
        }
        if trimmed
            .chars()
            .any(|c| c.is_control() || matches!(c, '/' | '\\' | '<' | '>' | ':' | '"' | '|' | '?' | '*'))
        {
            return Err("Scene name contains invalid characters".to_string());
        }

        let old_name = self.tabs[idx].name.clone();
        if old_name == trimmed {
            return Ok(None);
        }
        self.tabs[idx].name = trimmed.to_string();
        if let Some(app) = self.app.as_mut()
            && let Some(mgr) = app.world_mut().resource_mut::<SceneManager>()
            && let Some(ctx) = mgr.context_mut(scene_id)
        {
            ctx.name = trimmed.to_string();
        }
        self.last_status = Some(format!("Renamed scene '{old_name}' to '{trimmed}'"));
        self.ui_dirty = true;
        Ok(None)
    }

    /// Renames a `.rscene.ron` scene file relative to the project's `assets/` directory,
    /// returning the new full path on disk and updating any open tab referencing it.
    pub fn rename_scene_file(&mut self, rel_path: &Path, new_name: &str) -> Result<PathBuf, String> {
        if rel_path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir | std::path::Component::RootDir))
        {
            return Err("Refusing to rename path outside project root".to_string());
        }
        let assets_root = self
            .assets_root
            .clone()
            .ok_or_else(|| "No active project assets root".to_string())?;
        let full_path = assets_root.join(rel_path);
        self.rename_scene_file_at(&full_path, new_name)
    }

    /// Renames a `.rscene.ron` scene file in place given its full path on disk, updating any
    /// matching open [`EditorSceneTab`], [`SceneManager`] context name, and
    /// `manifest.default_scene` if applicable.
    pub fn rename_scene_file_at(
        &mut self,
        full_path: &Path,
        new_name: &str,
    ) -> Result<PathBuf, String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot rename scenes while in Play mode".to_string());
        }
        let old_file_name = full_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_owned();
        if !old_file_name.to_ascii_lowercase().ends_with(".rscene.ron") {
            return Err(format!(
                "'{}' is not a .rscene.ron scene file",
                full_path.display()
            ));
        }
        if !full_path.is_file() {
            return Err(format!(
                "Scene file '{}' does not exist",
                full_path.display()
            ));
        }
        let parent = full_path
            .parent()
            .ok_or_else(|| "Scene file has no parent directory".to_string())?;

        let in_assets = self
            .assets_root
            .as_ref()
            .is_some_and(|root| full_path.starts_with(root));
        if !in_assets {
            return Err("Refusing to rename scene outside active project assets".to_string());
        }

        let new_file_name = validate_scene_rename_target(new_name)?;
        if new_file_name == old_file_name {
            return Ok(full_path.to_path_buf());
        }

        let new_path = parent.join(&new_file_name);
        let is_case_only = new_file_name.eq_ignore_ascii_case(&old_file_name);
        if !is_case_only && new_path.exists() {
            return Err(format!("A file named '{new_file_name}' already exists"));
        }

        let old_canon = canonical_or_owned(full_path);
        let matching_tab_indices: Vec<usize> = self
            .tabs
            .iter()
            .enumerate()
            .filter_map(|(idx, tab)| {
                tab.path
                    .as_deref()
                    .is_some_and(|p| canonical_or_owned(p) == old_canon)
                    .then_some(idx)
            })
            .collect();
        let is_default_scene = self
            .active_project
            .as_ref()
            .and_then(LoadedProject::default_scene_abs_path)
            .is_some_and(|p| canonical_or_owned(&p) == old_canon);
        rename_file_case_safe(full_path, &new_path, is_case_only, &new_file_name)?;

        // Update any open tab(s) pointing at the renamed file while preserving dirty/undo state.
        let mut updated_scene_ids = Vec::with_capacity(matching_tab_indices.len());
        for idx in matching_tab_indices {
            let tab = &mut self.tabs[idx];
            tab.path = Some(new_path.clone());
            tab.name = new_file_name.clone();
            updated_scene_ids.push(tab.scene_id);
        }
        if !updated_scene_ids.is_empty()
            && let Some(app) = self.app.as_mut()
            && let Some(mgr) = app.world_mut().resource_mut::<SceneManager>()
        {
            for id in updated_scene_ids {
                if let Some(ctx) = mgr.context_mut(id) {
                    ctx.name = new_file_name.clone();
                }
            }
        }

        // Update `manifest.default_scene` if it pointed to the renamed scene.
        if is_default_scene
            && let Some(assets_root) = self.assets_root.clone()
            && let Ok(new_rel) = new_path.strip_prefix(&assets_root)
            && let Some(project) = self.active_project.as_mut()
            && let Err(err) = project.set_default_scene(Some(new_rel.to_path_buf()))
        {
            log::warn!("Failed to update default_scene in project manifest: {err}");
        }

        let msg = format!("Renamed scene '{old_file_name}' to '{new_file_name}'");
        if let Some(app) = self.app.as_mut()
            && let Some(console) = app.world_mut().resource_mut::<Console>()
        {
            console.push_line(ConsoleLevel::Info, format!("[scene] {msg}"));
        }
        self.last_status = Some(msg);
        self.ui_dirty = true;
        Ok(new_path)
    }

    /// Deletes a `.rscene.ron` scene file relative to the project's `assets/` directory,
    /// closing any open tab referencing it and clearing `manifest.default_scene` if applicable.
    pub fn delete_scene_file(&mut self, rel_path: &Path) -> Result<(), String> {
        if rel_path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir | std::path::Component::RootDir))
        {
            return Err("Refusing to delete path outside project root".to_string());
        }
        let assets_root = self
            .assets_root
            .clone()
            .ok_or_else(|| "No active project assets root".to_string())?;
        let full_path = assets_root.join(rel_path);
        self.delete_scene_file_at(&full_path)
    }

    /// Deletes a `.rscene.ron` scene file on disk given its full path, closing any open
    /// [`EditorSceneTab`] referencing it and clearing `manifest.default_scene` if applicable.
    pub fn delete_scene_file_at(&mut self, full_path: &Path) -> Result<(), String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot delete scenes while in Play mode".to_string());
        }
        let file_name = full_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_owned();
        if !file_name.to_ascii_lowercase().ends_with(".rscene.ron") {
            return Err(format!(
                "'{}' is not a .rscene.ron scene file",
                full_path.display()
            ));
        }
        if !full_path.is_file() {
            return Err(format!(
                "Scene file '{}' does not exist",
                full_path.display()
            ));
        }
        let in_assets = self
            .assets_root
            .as_ref()
            .is_some_and(|root| full_path.starts_with(root));
        if !in_assets {
            return Err("Refusing to delete scene outside active project assets".to_string());
        }

        let target_canon = canonical_or_owned(full_path);
        let matching_scene_ids: Vec<SceneId> = self
            .tabs
            .iter()
            .filter_map(|tab| {
                tab.path
                    .as_deref()
                    .is_some_and(|p| canonical_or_owned(p) == target_canon)
                    .then_some(tab.scene_id)
            })
            .collect();
        let is_default_scene = self
            .active_project
            .as_ref()
            .and_then(LoadedProject::default_scene_abs_path)
            .is_some_and(|p| canonical_or_owned(&p) == target_canon);

        std::fs::remove_file(full_path)
            .map_err(|e| format!("Failed to delete '{}': {e}", full_path.display()))?;

        for scene_id in matching_scene_ids {
            let _ = self.close_scene(scene_id);
        }

        if is_default_scene
            && let Some(project) = self.active_project.as_mut()
            && let Err(err) = project.set_default_scene(None)
        {
            log::warn!("Failed to clear default_scene in project manifest: {err}");
        }

        let msg = format!("Removed scene '{file_name}'");
        if let Some(app) = self.app.as_mut()
            && let Some(console) = app.world_mut().resource_mut::<Console>()
        {
            console.push_line(ConsoleLevel::Info, format!("[scene] {msg}"));
        }
        self.last_status = Some(msg);
        self.ui_dirty = true;
        Ok(())
    }

    /// Switches the active Edit tab to `scene_id`, deactivating the previous scene and
    /// activating the target scene's [`IsolationLayer`].
    pub fn switch_to_scene(&mut self, scene_id: SceneId) -> Result<(), String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot switch scenes while in Play mode".to_string());
        }
        let Some(target_idx) = self.tabs.iter().position(|t| t.scene_id == scene_id) else {
            return Err(format!("Scene {scene_id} is not open in editor tabs"));
        };
        if target_idx == self.active_tab {
            return Ok(());
        }
        let prev_scene = self.edit_scene_id();
        if let Some(app) = self.app.as_mut() {
            let world = app.world_mut();
            if let Some(mgr) = world.resource_mut::<SceneManager>() {
                mgr.deactivate(prev_scene);
                mgr.activate(scene_id);
            }
            scene_manager_lifecycle_system(world);
        }
        self.active_tab = target_idx;
        self.gizmo_drag = None;
        self.sync_editor_camera_layers();
        self.sync_gizmo_selection();
        self.sync_editor_focus_state();
        let label = self.tabs[target_idx].name.clone();
        self.last_status = Some(format!("Switched to {label}"));
        Ok(())
    }

    /// Closes and unloads the tab for `scene_id`. If it is the last open tab, resets it to a
    /// fresh empty scene instead.
    pub fn close_scene(&mut self, scene_id: SceneId) -> Result<(), String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot close scenes while in Play mode".to_string());
        }
        let Some(idx) = self.tabs.iter().position(|t| t.scene_id == scene_id) else {
            return Ok(());
        };
        if self.tabs.len() == 1 {
            self.new_scene();
            return Ok(());
        }

        let closing_active = idx == self.active_tab;
        if let Some(app) = self.app.as_mut() {
            let world = app.world_mut();
            if let Some(mgr) = world.resource_mut::<SceneManager>() {
                mgr.unload(scene_id);
            }
            scene_manager_lifecycle_system(world);
        }

        let removed = self.tabs.remove(idx);
        if closing_active {
            self.active_tab = idx.min(self.tabs.len() - 1);
            let next_scene = self.edit_scene_id();
            if let Some(app) = self.app.as_mut() {
                let world = app.world_mut();
                if let Some(mgr) = world.resource_mut::<SceneManager>() {
                    mgr.activate(next_scene);
                }
                scene_manager_lifecycle_system(world);
            }
        } else if idx < self.active_tab {
            self.active_tab -= 1;
        }

        self.gizmo_drag = None;
        self.sync_editor_camera_layers();
        self.sync_gizmo_selection();
        self.sync_editor_focus_state();
        self.last_status = Some(format!("Closed {}", removed.name));
        Ok(())
    }

    fn sync_editor_camera_layers(&mut self) {
        let target = self.viewed_scene_id();
        let Some(app) = self.app.as_mut() else {
            return;
        };
        let mask = app
            .world()
            .resource::<SceneManager>()
            .and_then(|m| m.layer_of(target))
            .map_or(LayerMask::DEFAULT, |l| l.mask());
        if let Some(cam) = app.world_mut().resource_mut::<EditorCamera2d>() {
            cam.render_layers = mask;
        }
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
        self.poll_script_build();
        self.poll_publish_job();
        if self.editor_mode() == EditorMode::Play {
            self.poll_pie_gamepads();
        }
        let Some(app) = self.app.as_mut() else {
            return Ok(());
        };
        app.update()?;
        if let Some(input) = app.world_mut().resource_mut::<InputState>() {
            input.begin_frame();
        }
        self.sync_pie_transition_state();
        let Some(app) = self.app.as_ref() else {
            return Ok(());
        };
        let world = app.world();
        if let Some(selected) = self.selected_entity()
            && world
                .get::<SvgAnimator>(selected)
                .is_some_and(|anim| anim.preview_playing)
        {
            self.ui_dirty = true;
        }
        if let Some(script_host) = world.resource::<ScriptHost>() {
            let rev = script_host.revision();
            if rev != self.last_script_revision {
                self.last_script_revision = rev;
                self.ui_dirty = true;
            }
            self.pending_script_reload = world
                .resource::<AssetServer>()
                .is_some_and(|server| script_host.has_in_flight_wasm(server));
        } else {
            self.pending_script_reload = false;
        }
        Ok(())
    }

    /// Returns `true` if background work (such as a script build or async `.wasm` hot-reload)
    /// updated engine state and editor panels should refresh, clearing the flag.
    pub fn take_ui_dirty(&mut self) -> bool {
        std::mem::replace(&mut self.ui_dirty, false)
    }

    /// Returns `true` while a `.wasm` script module load or hot-reload is still in flight on
    /// [`AssetServer`] (used to pump `step_frame` in Code-only view).
    #[inline]
    #[must_use]
    pub const fn has_pending_script_reload(&self) -> bool {
        self.pending_script_reload
    }

    // -------------------------------------------------------------------------
    // Scripting: Build Runner, WASM Loading, and Undoable Script Attachment
    // -------------------------------------------------------------------------

    /// Configures an explicit `Cargo.toml` path for user script builds.
    pub fn set_script_manifest_path(&mut self, path: Option<PathBuf>) {
        self.script_manifest_path = path;
    }

    /// Resolves a path relative to `assets_root` into an absolute filesystem path.
    #[must_use]
    pub fn resolve_asset_path(&self, rel_path: &Path) -> Option<PathBuf> {
        self.assets_root.as_ref().map(|root| root.join(rel_path))
    }

    /// Notifies [`AssetServer`] that one or more files under `assets_root` changed on disk
    /// (for example after saving `.svgrig.ron` / `.svganim.ron` in the Animation Studio),
    /// queuing immediate in-place reloads for any loaded assets referencing them.
    ///
    /// Returns the total number of loaded asset reload jobs queued.
    pub fn notify_asset_files_changed(&mut self, paths: &[PathBuf]) -> usize {
        let Some(ref assets_root) = self.assets_root else {
            return 0;
        };
        let Some(app) = self.app.as_ref() else {
            return 0;
        };
        let Some(server) = app.world().resource::<AssetServer>() else {
            return 0;
        };

        let canonical_root = std::fs::canonicalize(assets_root).ok();
        let mut total_reloaded = 0usize;

        for path in paths {
            let rel = path.strip_prefix(assets_root).ok().map(Path::to_path_buf).or_else(|| {
                let canon_root = canonical_root.as_ref()?;
                let canon_path = std::fs::canonicalize(path).ok()?;
                canon_path.strip_prefix(canon_root).ok().map(Path::to_path_buf)
            });
            let Some(rel) = rel else {
                continue;
            };
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            if let Ok(vfs_path) = VfsPath::new(rel_str) {
                let uri = VfsUri::new(StorageDomain::Assets, vfs_path);
                let affected = server.notify_file_changed(&uri);
                total_reloaded += affected.len();
            }
        }

        if total_reloaded > 0 {
            self.ui_dirty = true;
        }
        total_reloaded
    }

    /// Resolves a path relative to the active project's `scripts/` directory into an absolute path.
    #[must_use]
    pub fn resolve_script_path(&self, rel_path: &Path) -> Option<PathBuf> {
        self.scripts_root().map(|root| root.join(rel_path))
    }

    /// Returns and clears the path of the most recently scaffolded `.rs` script file.
    pub fn take_last_created_script_path(&mut self) -> Option<PathBuf> {
        self.last_created_script_path.take()
    }

    #[inline]
    #[must_use]
    pub fn is_building_scripts(&self) -> bool {
        self.script_build_handle
            .as_ref()
            .is_some_and(|h| !h.is_finished())
    }

    /// Finds an existing `scripts/Cargo.toml` or scaffolds a ready-to-build standalone
    /// Cargo `wasm32-unknown-unknown` script project inside the active project's `scripts/` folder.
    pub fn ensure_scripts_crate(&mut self) -> Result<PathBuf, String> {
        if let Some(ref project) = self.active_project {
            let manifest = project.ensure_scripts_crate()?;
            self.script_manifest_path = Some(manifest.clone());
            return Ok(manifest);
        }
        if let Some(ref configured) = self.script_manifest_path
            && configured.is_file()
        {
            return Ok(configured.clone());
        }
        let Some(ref assets_root) = self.assets_root else {
            return Err("No project is open. Create or open a project first.".to_string());
        };
        let existing = assets_root.join("scripts/Cargo.toml");
        if existing.is_file() {
            self.script_manifest_path = Some(existing.clone());
            return Ok(existing);
        }
        Err("No active project is open to scaffold a scripts crate.".to_string())
    }

    /// Scaffolds a new entity-attached [`ScriptBehavior`] script in `scripts/src/`, wires it
    /// into `scripts/src/lib.rs`, attaches it to the selected entity (undoable), and starts
    /// a background `wasm32` build.
    pub fn create_entity_behavior_script(&mut self) -> Result<String, String> {
        let entity = self
            .selected_entity()
            .ok_or_else(|| "Select an entity first to create an entity script".to_string())?;
        let base_label = self
            .app
            .as_ref()
            .and_then(|a| a.world().get::<Name>(entity))
            .map(|n| n.as_str().to_owned())
            .unwrap_or_else(|| format!("Entity{}", self.next_script_index));

        let manifest = self.ensure_scripts_crate()?;
        let scripts_dir = manifest
            .parent()
            .ok_or_else(|| "Invalid script manifest path".to_string())?;
        let src_dir = scripts_dir.join("src");

        let (pascal, snake) = allocate_unique_script_names(
            &src_dir,
            &format!("{base_label}Behavior"),
            &mut self.next_script_index,
        );
        let type_name = format!("game::{pascal}");
        let file_path = src_dir.join(format!("{snake}.rs"));

        let source = format!(
            "use replicant_script_sdk::prelude::*;\n\
\n\
#[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptProperties)]\n\
pub struct {pascal} {{\n\
    #[prop(min = 0.0, max = 50.0, display = \"Speed\")]\n\
    pub speed: f32,\n\
}}\n\
\n\
impl ScriptBehavior for {pascal} {{\n\
    fn on_spawn(&mut self, ctx: &mut ScriptContext<'_>) {{\n\
        ctx.log_info(format!(\"{pascal} spawned on {{}}\", ctx.name().unwrap_or(\"entity\")));\n\
    }}\n\
\n\
    fn on_fixed_update(&mut self, ctx: &mut ScriptContext<'_>, dt: f32) {{\n\
        let mut tf = ctx.transform();\n\
        tf.translation.x += self.speed * dt;\n\
        ctx.set_transform(tf);\n\
    }}\n\
}}\n"
        );
        std::fs::write(&file_path, source)
            .map_err(|e| format!("Failed to write '{}': {e}", file_path.display()))?;

        let lib_path = src_dir.join("lib.rs");
        if !uses_auto_script_module(&lib_path) {
            register_in_scripts_lib(
                &lib_path,
                &format!("mod {snake};"),
                &format!("    app.register_behavior::<{snake}::{pascal}>(\"{type_name}\");"),
            )?;
        }

        self.attach_script_behavior_to_selected(&type_name)?;
        self.last_created_script_path = Some(file_path.clone());
        let _ = self.build_scripts();
        let msg = format!(
            "Created behavior '{type_name}' ({})",
            file_path.file_name().unwrap_or_default().to_string_lossy()
        );
        if let Some(app) = self.app.as_mut()
            && let Some(console) = app.world_mut().resource_mut::<Console>()
        {
            console.push_line(ConsoleLevel::Info, format!("[script] {msg}"));
        }
        self.last_status = Some(msg);
        Ok(type_name)
    }

    /// Scaffolds a new global ECS-style script (`ScriptComponent` + fixed-update system) in
    /// `scripts/src/`, wires it into `scripts/src/lib.rs`, and starts a background `wasm32` build.
    pub fn create_ecs_system_script(&mut self) -> Result<String, String> {
        let manifest = self.ensure_scripts_crate()?;
        let scripts_dir = manifest
            .parent()
            .ok_or_else(|| "Invalid script manifest path".to_string())?;
        let src_dir = scripts_dir.join("src");

        let (pascal, snake) = allocate_unique_script_names(
            &src_dir,
            "EcsSystem",
            &mut self.next_script_index,
        );
        let comp_name = format!("{pascal}Data");
        let type_name = format!("game::{comp_name}");
        let file_path = src_dir.join(format!("{snake}.rs"));

        let source = format!(
            "use replicant_script_sdk::prelude::*;\n\
\n\
#[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptComponent)]\n\
pub struct {comp_name} {{\n\
    pub speed: f32,\n\
}}\n\
\n\
#[script_system(fixed)]\n\
pub fn {snake}_system(world: &mut ScriptWorld) {{\n\
    let dt = world.time().fixed_delta_seconds;\n\
    world.for_each_transform_mut_and::<{comp_name}>(|_entity, tf, data| {{\n\
        tf.translation.x += data.speed * dt;\n\
    }});\n\
}}\n"
        );
        std::fs::write(&file_path, source)
            .map_err(|e| format!("Failed to write '{}': {e}", file_path.display()))?;

        let lib_path = src_dir.join("lib.rs");
        if !uses_auto_script_module(&lib_path) {
            register_in_scripts_lib(
                &lib_path,
                &format!("mod {snake};"),
                &format!(
                    "    app.register_component::<{snake}::{comp_name}>(\"{type_name}\")\n\
        .add_fixed_system({snake}::{snake}_system);"
                ),
            )?;
        }

        self.last_created_script_path = Some(file_path.clone());
        let _ = self.build_scripts();
        let msg = format!(
            "Created global ECS script '{snake}_system' + component '{type_name}'"
        );
        if let Some(app) = self.app.as_mut()
            && let Some(console) = app.world_mut().resource_mut::<Console>()
        {
            console.push_line(ConsoleLevel::Info, format!("[script] {msg}"));
        }
        self.last_status = Some(msg);
        Ok(type_name)
    }

    /// Locates (or scaffolds) `scripts/Cargo.toml` and starts a non-blocking `wasm32-unknown-unknown`
    /// Cargo build, copying output `.wasm` modules into `<project>/assets/scripts/` and placing
    /// Cargo build artifacts under `<project>/.replicant/target/`.
    pub fn build_scripts(&mut self) -> Result<(), String> {
        if self.is_building_scripts() {
            return Ok(());
        }
        let manifest = self.ensure_scripts_crate()?;
        let (output_dir, target_dir) = if let Some(ref project) = self.active_project {
            (
                project.scripts_wasm_output_dir(),
                Some(project.cargo_target_dir()),
            )
        } else if let Some(ref assets_root) = self.assets_root {
            (assets_root.join("scripts"), None)
        } else {
            return Err("No project is open".to_string());
        };
        let mut cfg = ScriptBuildConfig::new(manifest, output_dir);
        if let Some(td) = target_dir {
            cfg = cfg.with_target_dir(td);
        }
        self.script_build_epoch = self.project_epoch;
        self.script_build_handle = Some(ScriptBuildRunner::start_background_build(cfg));
        self.last_status = Some("Building scripts (wasm32)...".to_string());
        Ok(())
    }

    /// Starts a non-blocking background standalone game publish for the active project.
    pub fn start_publish_game(&mut self, options: PublishOptions) -> Result<(), String> {
        if self.is_publishing() {
            return Err("A publish build is already in progress".to_string());
        }
        let project = self
            .active_project
            .clone()
            .ok_or_else(|| "Open a project before publishing".to_string())?;
        self.publish_epoch = self.project_epoch;
        self.last_publish_result = None;
        self.publish_handle = Some(PublishRunner::start_background_publish(project, options));
        self.last_status = Some("Publishing standalone game...".to_string());
        if let Some(app) = self.app.as_mut()
            && let Some(console) = app.world_mut().resource_mut::<Console>()
        {
            console.push_line(ConsoleLevel::Info, "[publish] Starting standalone game build...");
        }
        Ok(())
    }

    #[must_use]
    pub fn is_publishing(&self) -> bool {
        self.publish_handle
            .as_ref()
            .is_some_and(|h| !h.is_finished())
    }

    /// Returns the live progress snapshot of any in-flight background publish job.
    #[must_use]
    pub fn publish_progress(&self) -> Option<PublishProgress> {
        self.publish_handle
            .as_ref()
            .filter(|h| !h.is_finished())
            .map(PublishHandle::progress)
    }

    #[must_use]
    pub fn last_publish_result(&self) -> Option<&Result<PublishResult, String>> {
        self.last_publish_result.as_ref()
    }

    /// Polls any in-flight background standalone publish job, streaming diagnostics and warnings
    /// into the editor Console. Returns `true` when a publish job just finished.
    pub fn poll_publish_job(&mut self) -> bool {
        let Some(handle) = self.publish_handle.as_mut() else {
            return false;
        };
        let Some(result) = handle.try_recv() else {
            return false;
        };
        self.publish_handle = None;

        if self.publish_epoch != self.project_epoch {
            return false;
        }

        match result {
            Ok(pub_res) => {
                if let Some(app) = self.app.as_mut()
                    && let Some(console) = app.world_mut().resource_mut::<Console>()
                {
                    for warn in &pub_res.warnings {
                        console.push_line(ConsoleLevel::Warn, format!("[publish] {warn}"));
                    }
                    for diag in &pub_res.diagnostics {
                        let lvl = match diag.level {
                            PublishDiagnosticLevel::Error => ConsoleLevel::Error,
                            PublishDiagnosticLevel::Warning => ConsoleLevel::Warn,
                            PublishDiagnosticLevel::Info => ConsoleLevel::Info,
                        };
                        let loc = match (&diag.file, diag.line) {
                            (Some(f), Some(l)) => format!("{f}:{l}: "),
                            (Some(f), None) => format!("{f}: "),
                            _ => String::new(),
                        };
                        console.push_line(lvl, format!("[publish] {loc}{}", diag.message));
                    }
                    console.push_line(
                        ConsoleLevel::Info,
                        format!(
                            "[publish] Published '{}' ({:?}, {} assets, {:.2}s)",
                            pub_res.executable_path.display(),
                            pub_res.effective_bundle_mode,
                            pub_res.pak_stats.file_count,
                            pub_res.duration.as_secs_f32()
                        ),
                    );
                }
                self.last_status = Some(format!(
                    "Published '{}' ({:.2}s)",
                    pub_res
                        .executable_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("game"),
                    pub_res.duration.as_secs_f32()
                ));
                self.last_publish_result = Some(Ok(pub_res));
            }
            Err(PublishError::BuildFailed {
                message,
                diagnostics,
            }) => {
                if let Some(app) = self.app.as_mut()
                    && let Some(console) = app.world_mut().resource_mut::<Console>()
                {
                    for diag in &diagnostics {
                        let lvl = match diag.level {
                            PublishDiagnosticLevel::Error => ConsoleLevel::Error,
                            PublishDiagnosticLevel::Warning => ConsoleLevel::Warn,
                            PublishDiagnosticLevel::Info => ConsoleLevel::Info,
                        };
                        let loc = match (&diag.file, diag.line) {
                            (Some(f), Some(l)) => format!("{f}:{l}: "),
                            (Some(f), None) => format!("{f}: "),
                            _ => String::new(),
                        };
                        console.push_line(lvl, format!("[publish] {loc}{}", diag.message));
                    }
                    console.push_line(ConsoleLevel::Error, format!("[publish] {message}"));
                }
                self.last_status = Some(format!("Publish failed: {message}"));
                self.last_publish_result = Some(Err(message));
            }
            Err(err) => {
                let msg = err.to_string();
                if let Some(app) = self.app.as_mut()
                    && let Some(console) = app.world_mut().resource_mut::<Console>()
                {
                    console.push_line(ConsoleLevel::Error, format!("[publish] {msg}"));
                }
                self.last_status = Some(format!("Publish failed: {msg}"));
                self.last_publish_result = Some(Err(msg));
            }
        }
        true
    }

    /// Polls any in-flight background Cargo script build and applies its diagnostics and
    /// compiled `.wasm` outputs upon completion. Returns `true` when a build just finished.
    pub fn poll_script_build(&mut self) -> bool {
        let Some(handle) = self.script_build_handle.as_mut() else {
            return false;
        };
        let Some(result) = handle.try_recv() else {
            return false;
        };
        self.script_build_handle = None;

        // Ignore stale builds that belonged to a previously closed/switched project.
        if self.script_build_epoch != self.project_epoch {
            return false;
        }

        match result {
            Ok(build) => {
                if let Some(app) = self.app.as_mut()
                    && let Some(console) = app.world_mut().resource_mut::<Console>()
                {
                    for diag in &build.diagnostics {
                        let lvl = match diag.level {
                            ScriptLogLevel::Error => ConsoleLevel::Error,
                            ScriptLogLevel::Warn => ConsoleLevel::Warn,
                            ScriptLogLevel::Info => ConsoleLevel::Info,
                            ScriptLogLevel::Debug => ConsoleLevel::Debug,
                            ScriptLogLevel::Trace => ConsoleLevel::Trace,
                        };
                        let loc = match (&diag.file, diag.line) {
                            (Some(f), Some(l)) => format!("{f}:{l}: "),
                            (Some(f), None) => format!("{f}: "),
                            _ => String::new(),
                        };
                        console.push_line(lvl, format!("[script build] {loc}{}", diag.message));
                    }
                }

                if build.success {
                    if let Some(assets_root) = self.assets_root.clone() {
                        for wasm_path in &build.wasm_outputs {
                            if let Ok(rel) = wasm_path.strip_prefix(&assets_root) {
                                let _ = self.load_script_asset(rel);
                            }
                        }
                    }
                    self.last_status = Some(format!(
                        "Scripts built ({} module(s), {:.2}s)",
                        build.wasm_outputs.len(),
                        build.duration.as_secs_f32()
                    ));
                } else {
                    self.last_status = Some(format!(
                        "Script build failed ({} diagnostic(s))",
                        build.diagnostics.len()
                    ));
                }
            }
            Err(err) => {
                let msg = format!("Script build error: {err}");
                if let Some(app) = self.app.as_mut()
                    && let Some(console) = app.world_mut().resource_mut::<Console>()
                {
                    console.push_line(ConsoleLevel::Error, format!("[script] {msg}"));
                }
                self.last_status = Some(msg);
            }
        }
        self.ui_dirty = true;
        true
    }

    /// Discovers and queues any pre-built `.wasm` script modules under `<assets_root>/scripts/`.
    pub fn preload_script_assets(&mut self) -> usize {
        let Some(assets_root) = self.assets_root.clone() else {
            return 0;
        };
        let scripts_dir = assets_root.join("scripts");
        let Ok(entries) = std::fs::read_dir(&scripts_dir) else {
            return 0;
        };
        let mut wasm_rels = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file()
                && path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("wasm"))
                && let Ok(rel) = path.strip_prefix(&assets_root)
            {
                wasm_rels.push(rel.to_path_buf());
            }
        }
        wasm_rels.sort();
        let mut loaded = 0usize;
        for rel in &wasm_rels {
            if self.load_script_asset(rel).is_ok() {
                loaded += 1;
            }
        }
        loaded
    }

    /// Loads a `.wasm` script module from `StorageDomain::Assets` into [`ScriptHost`].
    pub fn load_script_asset(&mut self, rel_path: &Path) -> Result<(), String> {
        let rel_str = rel_path.to_string_lossy().replace('\\', "/");
        if !rel_str.to_ascii_lowercase().ends_with(".wasm") {
            return Err(format!("'{rel_str}' is not a compiled .wasm script module"));
        }
        let asset_path = AssetPath::assets(&rel_str).map_err(|e| e.to_string())?;
        let app = self
            .app
            .as_mut()
            .ok_or_else(|| "EngineHost is shut down".to_string())?;
        load_wasm_script_asset(app.world_mut(), asset_path)
            .ok_or_else(|| "AssetServer or ScriptHost missing".to_string())?;
        self.pending_script_reload = true;
        self.last_status = Some(format!("Loaded script '{rel_str}'"));
        Ok(())
    }

    /// Removes a script file (`.rs` or `.wasm`) from either the project's `assets/` or `scripts/`
    /// directory. When `in_scripts_root` is `true`, `rel_path` is resolved relative to
    /// `<project>/scripts/`; otherwise it is resolved relative to `<project>/assets/`.
    ///
    /// For `.rs` source files under `scripts/src/`, this also unregisters the `mod` declaration
    /// and any `app.register_*` / `.add_*_system` statements referencing it from `lib.rs`, then
    /// triggers a background script rebuild if the scripts crate exists.
    pub fn delete_script_file(
        &mut self,
        rel_path: &Path,
        in_scripts_root: bool,
    ) -> Result<(), String> {
        if rel_path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir | std::path::Component::RootDir))
        {
            return Err("Refusing to delete path outside project root".to_string());
        }
        let base_dir = if in_scripts_root {
            self.scripts_root()
                .ok_or_else(|| "No active project scripts root".to_string())?
        } else {
            self.assets_root
                .clone()
                .ok_or_else(|| "No active project assets root".to_string())?
        };
        let full_path = base_dir.join(rel_path);
        let ext = full_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        if ext != "rs" && ext != "wasm" {
            return Err(format!(
                "'{}' is not a .rs or .wasm script file",
                rel_path.display()
            ));
        }
        let file_name = full_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_owned();
        if ext == "rs" && (file_name == "lib.rs" || file_name == "main.rs") {
            return Err(format!("Cannot delete crate entry point '{file_name}'"));
        }
        if !full_path.is_file() {
            return Err(format!("Script file '{}' does not exist", rel_path.display()));
        }

        std::fs::remove_file(&full_path)
            .map_err(|e| format!("Failed to delete '{}': {e}", full_path.display()))?;

        let mut rebuilt = false;
        let mut unloaded = 0usize;
        if ext == "wasm" {
            let rel_str = rel_path.to_string_lossy().replace('\\', "/");
            if let Some(app) = self.app.as_mut()
                && let Some(script_host) = app.world_mut().resource_mut::<ScriptHost>()
            {
                unloaded = script_host.remove_runtime_by_path(&rel_str);
            }
        } else if ext == "rs"
            && let Some(stem) = full_path.file_stem().and_then(|s| s.to_str())
            && let Some(parent) = full_path.parent()
        {
            let lib_path = parent.join("lib.rs");
            if lib_path.is_file() {
                if !uses_auto_script_module(&lib_path) {
                    unregister_from_scripts_lib(&lib_path, stem)?;
                }
                if parent.parent().is_some_and(|p| p.join("Cargo.toml").is_file()) {
                    let _ = self.build_scripts();
                    rebuilt = true;
                }
            }
        }

        let msg = if rebuilt {
            format!("Removed script '{}' and queued rebuild", rel_path.display())
        } else if unloaded > 0 {
            format!(
                "Removed script '{}' and unloaded {unloaded} runtime(s)",
                rel_path.display()
            )
        } else {
            format!("Removed script '{}'", rel_path.display())
        };
        if let Some(app) = self.app.as_mut()
            && let Some(console) = app.world_mut().resource_mut::<Console>()
        {
            console.push_line(ConsoleLevel::Info, format!("[script] {msg}"));
        }
        self.last_status = Some(msg);
        Ok(())
    }

    /// Renames a script file (`.rs` or `.wasm`) relative to either the project's `assets/` or
    /// `scripts/` directory, returning the new full path on disk.
    pub fn rename_script_file(
        &mut self,
        rel_path: &Path,
        in_scripts_root: bool,
        new_name: &str,
    ) -> Result<PathBuf, String> {
        if rel_path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir | std::path::Component::RootDir))
        {
            return Err("Refusing to rename path outside project root".to_string());
        }
        let base_dir = if in_scripts_root {
            self.scripts_root()
                .ok_or_else(|| "No active project scripts root".to_string())?
        } else {
            self.assets_root
                .clone()
                .ok_or_else(|| "No active project assets root".to_string())?
        };
        let full_path = base_dir.join(rel_path);
        self.rename_script_file_at(&full_path, new_name)
    }

    /// Renames a script file (`.rs` or `.wasm`) in place given its full path on disk.
    ///
    /// For `.rs` source files under `scripts/src/`, this also updates `mod` declarations and
    /// `<old_mod>::` references in `lib.rs` (when not using `auto_script_module!`), then triggers
    /// a background script rebuild if the scripts crate exists.
    pub fn rename_script_file_at(
        &mut self,
        full_path: &Path,
        new_name: &str,
    ) -> Result<PathBuf, String> {
        let ext = full_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        if ext != "rs" && ext != "wasm" {
            return Err(format!(
                "'{}' is not a .rs or .wasm script file",
                full_path.display()
            ));
        }
        let old_file_name = full_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_owned();
        if ext == "rs" && (old_file_name == "lib.rs" || old_file_name == "main.rs") {
            return Err(format!("Cannot rename crate entry point '{old_file_name}'"));
        }
        if !full_path.is_file() {
            return Err(format!(
                "Script file '{}' does not exist",
                full_path.display()
            ));
        }
        let parent = full_path
            .parent()
            .ok_or_else(|| "Script file has no parent directory".to_string())?;

        // Ensure target stays inside the active project's assets/ or scripts/ root.
        let in_assets = self
            .assets_root
            .as_ref()
            .is_some_and(|root| full_path.starts_with(root));
        let in_scripts = self
            .scripts_root()
            .as_ref()
            .is_some_and(|root| full_path.starts_with(root));
        if !in_assets && !in_scripts {
            return Err("Refusing to rename script outside active project".to_string());
        }

        let new_file_name = validate_script_rename_target(&ext, new_name)?;
        if new_file_name == old_file_name {
            return Ok(full_path.to_path_buf());
        }

        let new_path = parent.join(&new_file_name);
        let is_case_only = new_file_name.eq_ignore_ascii_case(&old_file_name);
        if !is_case_only && new_path.exists() {
            return Err(format!("A file named '{new_file_name}' already exists"));
        }

        // Perform the rename on disk (handle case-only rename safely on case-insensitive FS).
        rename_file_case_safe(full_path, &new_path, is_case_only, &new_file_name)?;

        let mut rebuilt = false;
        let mut unloaded = 0usize;
        if ext == "wasm" {
            if let Some(assets_root) = self.assets_root.as_ref()
                && let Ok(rel) = full_path.strip_prefix(assets_root)
            {
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                if let Some(app) = self.app.as_mut()
                    && let Some(script_host) = app.world_mut().resource_mut::<ScriptHost>()
                {
                    unloaded = script_host.remove_runtime_by_path(&rel_str);
                }
            }
        } else if ext == "rs"
            && let Some(old_stem) = full_path.file_stem().and_then(|s| s.to_str())
            && let Some(new_stem) = new_path.file_stem().and_then(|s| s.to_str())
        {
            let lib_path = parent.join("lib.rs");
            if lib_path.is_file() {
                if !uses_auto_script_module(&lib_path) {
                    rename_in_scripts_lib(&lib_path, old_stem, new_stem)?;
                }
                if parent.parent().is_some_and(|p| p.join("Cargo.toml").is_file()) {
                    let _ = self.build_scripts();
                    rebuilt = true;
                }
            }
        }

        let msg = if rebuilt {
            format!("Renamed script '{old_file_name}' to '{new_file_name}' and queued rebuild")
        } else if unloaded > 0 {
            format!(
                "Renamed script '{old_file_name}' to '{new_file_name}' and unloaded {unloaded} runtime(s)"
            )
        } else {
            format!("Renamed script '{old_file_name}' to '{new_file_name}'")
        };
        if let Some(app) = self.app.as_mut()
            && let Some(console) = app.world_mut().resource_mut::<Console>()
        {
            console.push_line(ConsoleLevel::Info, format!("[script] {msg}"));
        }
        self.last_status = Some(msg);
        Ok(new_path)
    }

    /// Attaches a registered script behavior (with its manifest default properties) to the
    /// currently selected entity via an undoable command.
    pub fn attach_script_behavior_to_selected(&mut self, type_name: &str) -> Result<(), String> {
        let entity = self
            .selected_entity()
            .ok_or_else(|| "No entity selected".to_string())?;
        let (prev, next) = {
            let world = self
                .app
                .as_ref()
                .ok_or_else(|| "EngineHost not initialized".to_string())?
                .world();
            let (mut default_props, schema, allow_multiple) = world
                .resource::<ScriptHost>()
                .and_then(|h| {
                    h.manifests().into_iter().find_map(|(_, m)| {
                        m.find(type_name).map(|t| {
                            (
                                t.default_value.clone(),
                                Some(t.schema.clone()),
                                t.allow_multiple,
                            )
                        })
                    })
                })
                .unwrap_or_default();
            if let Some(ref schema) = schema {
                clamp_script_value_to_schema(&mut default_props, schema);
            }
            let prev = world.get::<ScriptData>(entity).cloned();
            if !allow_multiple
                && prev
                    .as_ref()
                    .is_some_and(|sd| sd.behaviors.iter().any(|b| b.type_name == type_name))
            {
                return Err(format!(
                    "Behavior '{type_name}' does not allow multiple instances on the same entity"
                ));
            }
            let mut next = prev.clone().unwrap_or_default();
            next.behaviors.push(ScriptAttachment {
                module: String::new(),
                type_name: type_name.to_owned(),
                enabled: true,
                properties: default_props,
            });
            (prev, next)
        };
        self.execute_command(Box::new(
            SetComponentCommand::new(entity, prev, Some(next))
                .with_label("Attach Script Behavior"),
        ))
    }

    /// Attaches a registered user ECS script component (with its manifest default value) to
    /// the currently selected entity via an undoable command.
    pub fn attach_script_component_to_selected(&mut self, type_name: &str) -> Result<(), String> {
        let entity = self
            .selected_entity()
            .ok_or_else(|| "No entity selected".to_string())?;
        let (prev, next) = {
            let world = self
                .app
                .as_ref()
                .ok_or_else(|| "EngineHost not initialized".to_string())?
                .world();
            let (mut default_val, schema) = world
                .resource::<ScriptHost>()
                .and_then(|h| {
                    h.manifests().into_iter().find_map(|(_, m)| {
                        m.find(type_name)
                            .map(|t| (t.default_value.clone(), Some(t.schema.clone())))
                    })
                })
                .unwrap_or_default();
            if let Some(ref schema) = schema {
                clamp_script_value_to_schema(&mut default_val, schema);
            }
            let prev = world.get::<ScriptData>(entity).cloned();
            let mut next = prev.clone().unwrap_or_default();
            next.components.insert(type_name.to_owned(), default_val);
            (prev, next)
        };
        self.execute_command(Box::new(
            SetComponentCommand::new(entity, prev, Some(next))
                .with_label("Attach Script Component"),
        ))
    }

    /// Returns the newest completed GPU viewport frame (either zero-copy shared surface or
    /// CPU-backed [`RenderImage`]).
    #[must_use]
    pub fn latest_frame(&self) -> Option<ViewportFrame> {
        self.app
            .as_ref()?
            .world()
            .non_send_resource::<EditorViewportState>()
            .and_then(|s| s.latest_frame.clone())
    }

    /// Returns the newest completed GPU viewport frame as a GPUI [`RenderImage`], if using
    /// CPU readback.
    #[must_use]
    pub fn latest_image(&self) -> Option<Arc<RenderImage>> {
        self.latest_frame().and_then(|f| f.as_image())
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

    pub fn toggle_adaptive_grid(&mut self) {
        if let Some(app) = self.app.as_mut()
            && let Some(cam) = app.world_mut().resource_mut::<EditorCamera2d>()
        {
            cam.adaptive_grid = !cam.adaptive_grid;
        }
    }

    #[must_use]
    pub fn adaptive_grid(&self) -> bool {
        self.app
            .as_ref()
            .and_then(|a| a.world().resource::<EditorCamera2d>())
            .is_some_and(|c| c.adaptive_grid)
    }

    #[must_use]
    pub fn grid_spacing(&self) -> f32 {
        self.app
            .as_ref()
            .and_then(|a| a.world().resource::<EditorCamera2d>())
            .map_or(1.0, |c| c.grid_spacing)
    }

    pub fn set_grid_spacing(&mut self, spacing: f32) {
        if let Some(app) = self.app.as_mut()
            && let Some(cam) = app.world_mut().resource_mut::<EditorCamera2d>()
        {
            cam.grid_spacing = spacing.max(0.0625);
        }
    }

    #[must_use]
    pub fn active_camera_ppu(&self) -> (f32, bool) {
        self.app
            .as_ref()
            .and_then(|a| a.world().resource::<EditorCamera2d>())
            .map_or((32.0, false), |c| {
                (c.sprite_ppu(), c.scene_sprite_ppu.is_some())
            })
    }

    pub fn set_grid_spacing_pixels(&mut self, pixels: f32) {
        if let Some(app) = self.app.as_mut()
            && let Some(cam) = app.world_mut().resource_mut::<EditorCamera2d>()
        {
            let ppu = cam.sprite_ppu();
            cam.grid_spacing = (pixels / ppu).max(0.0625);
        }
    }

    fn apply_bool_cvar(world: &mut World, name: &str, enabled: bool) {
        let raw = if enabled { "true" } else { "false" };
        let _ = set_cvar_in_world(world, name, raw);
    }

    fn apply_debug_gizmos_to_world(world: &mut World, resolved: ResolvedDebugGizmos) {
        Self::apply_bool_cvar(world, "collision.debug_draw", resolved.colliders);
        if let Some(cfg) = world.resource_mut::<CollisionDebugConfig>() {
            cfg.enabled = resolved.colliders;
        }
        Self::apply_bool_cvar(world, "lighting.occluder_debug_draw", resolved.light_occluders);
        if let Some(cfg) = world.resource_mut::<LightOccluderDebugConfig>() {
            cfg.enabled = resolved.light_occluders;
        }
        Self::apply_bool_cvar(world, "lighting.light_debug_draw", resolved.lights);
        if let Some(cfg) = world.resource_mut::<PointLightDebugConfig>() {
            cfg.enabled = resolved.lights;
        }
        Self::apply_bool_cvar(world, "audio.debug_draw", resolved.audio);
        if let Some(audio) = world.resource_mut::<AudioSystem>() {
            audio.debug_draw_enabled = resolved.audio;
        }
        if let Some(gizmo) = world.resource_mut::<EditorGizmoState>() {
            gizmo.show_camera_gizmos = resolved.cameras;
            gizmo.show_selected_occluder_highlight = resolved.light_occluders;
            gizmo.show_selected_light_highlight = resolved.lights;
        }
    }

    fn active_debug_gizmo_mode(&self) -> DebugGizmoMode {
        if self.editor_mode().is_playing_or_paused() {
            DebugGizmoMode::Play
        } else {
            DebugGizmoMode::Edit
        }
    }

    pub fn apply_debug_gizmos_for_mode(&mut self) {
        let resolved = self.debug_gizmos.resolve(self.active_debug_gizmo_mode());
        if let Some(app) = self.app.as_mut() {
            Self::apply_debug_gizmos_to_world(app.world_mut(), resolved);
        }
    }

    #[must_use]
    pub const fn debug_gizmo_prefs(&self) -> DebugGizmoPrefs {
        self.debug_gizmos
    }

    #[must_use]
    pub const fn effective_debug_gizmos(&self, mode: DebugGizmoMode) -> ResolvedDebugGizmos {
        self.debug_gizmos.resolve(mode)
    }

    pub fn set_debug_gizmo_prefs(&mut self, prefs: DebugGizmoPrefs) {
        self.debug_gizmos = prefs;
        self.apply_debug_gizmos_for_mode();
    }

    pub fn set_debug_gizmo_shared(&mut self, category: DebugGizmoCategory, enabled: bool) {
        self.debug_gizmos.set_shared(category, enabled);
        self.apply_debug_gizmos_for_mode();
    }

    pub fn set_debug_gizmo_override(
        &mut self,
        mode: DebugGizmoMode,
        category: DebugGizmoCategory,
        value: Option<bool>,
    ) {
        self.debug_gizmos.overrides_mut(mode).set(category, value);
        self.apply_debug_gizmos_for_mode();
    }

    pub fn clear_debug_gizmo_overrides(&mut self, mode: DebugGizmoMode) {
        *self.debug_gizmos.overrides_mut(mode) = Default::default();
        self.apply_debug_gizmos_for_mode();
    }

    #[must_use]
    pub const fn show_colliders_in_play(&self) -> bool {
        self.debug_gizmos.resolve(DebugGizmoMode::Play).colliders
    }

    pub fn set_show_colliders_in_play(&mut self, enabled: bool) {
        self.debug_gizmos.play_overrides.colliders = Some(enabled);
        self.apply_debug_gizmos_for_mode();
        self.last_status = Some(if enabled {
            "Collision boxes in Play mode: shown".to_string()
        } else {
            "Collision boxes in Play mode: hidden".to_string()
        });
    }

    pub fn toggle_show_colliders_in_play(&mut self) {
        self.set_show_colliders_in_play(!self.show_colliders_in_play());
    }

    /// Returns `true` if any managed asset is currently queued, reading I/O,
    /// waiting on dependencies, decoding, or awaiting GPU upload commit.
    #[must_use]
    pub fn is_assets_loading(&self) -> bool {
        self.app
            .as_ref()
            .and_then(|app| app.world().resource::<AssetServer>())
            .is_some_and(|server| server.load_progress().is_loading())
    }

    #[must_use]
    pub fn stats(&self) -> EditorStats {
        let publish_progress = self.publish_progress();
        let Some(app) = self.app.as_ref() else {
            return EditorStats {
                publish_progress,
                ..EditorStats::default()
            };
        };
        let world = app.world();
        let frame_count = world
            .resource::<FrameControl>()
            .map_or(0, |f| f.presented_frames);
        let (viewport_size, sink_name) = world
            .non_send_resource::<EditorViewportState>()
            .map_or(((0, 0), "Readback"), |s| (s.desired_size, s.sink.sink_name()));
        let (
            camera_center,
            camera_zoom,
            grid_step,
            grid_px,
            grid_game_px,
            active_cam_ppu,
            has_active_cam,
            adaptive_grid,
        ) = world.resource::<EditorCamera2d>().map_or(
            (Vec2::ZERO, 1.0, 1.0, 32.0, 32.0, 32.0, false, false),
            |c| {
                (
                    c.center,
                    c.zoom,
                    c.effective_grid_step(),
                    c.grid_pixels_per_step(),
                    c.grid_game_pixels_per_step(),
                    c.sprite_ppu(),
                    c.scene_sprite_ppu.is_some(),
                    c.adaptive_grid,
                )
            },
        );
        let asset_progress = world
            .resource::<AssetServer>()
            .map_or_else(AssetLoadProgress::default, AssetServer::load_progress);
        EditorStats {
            frame_count,
            viewport_size,
            camera_center,
            camera_zoom,
            grid_step,
            grid_px,
            grid_game_px,
            active_cam_ppu,
            has_active_cam,
            adaptive_grid,
            mode: self.viewport_mode(),
            sink_name,
            asset_progress,
            publish_progress,
        }
    }

    // -------------------------------------------------------------------------
    // Selection, Undo/Redo & Scene Commands
    // -------------------------------------------------------------------------

    #[must_use]
    pub fn selected_entity(&self) -> Option<Entity> {
        let entity = if self.pie_scene.is_some() {
            self.pie_selected?
        } else {
            self.active_tab().selected?
        };
        let world = self.app.as_ref()?.world();
        if world.is_alive(entity) && !world.has::<Transient>(entity) {
            Some(entity)
        } else {
            None
        }
    }

    pub fn select_entity(&mut self, entity: Option<Entity>) {
        if self.pie_scene.is_some() {
            self.pie_selected = entity;
        } else {
            self.active_tab_mut().selected = entity;
            self.active_tab_mut().undo.break_merge();
        }
        self.sync_gizmo_selection();
    }

    fn sync_gizmo_hover(&mut self) {
        let sel = self.selected_entity();
        let hovered = if self.editor_mode().is_edit() {
            self.hierarchy_hovered
                .or(self.viewport_hovered)
                .filter(|&e| Some(e) != sel)
        } else {
            None
        };
        if let Some(app) = self.app.as_mut()
            && let Some(gizmo) = app.world_mut().resource_mut::<EditorGizmoState>()
        {
            gizmo.hovered = hovered;
        }
    }

    fn sync_gizmo_selection(&mut self) {
        let sel = self.selected_entity();
        if self.viewport_hovered == sel {
            self.viewport_hovered = None;
        }
        if self.hierarchy_hovered == sel {
            self.hierarchy_hovered = None;
        }
        if !self.editor_mode().is_edit() {
            self.viewport_hovered = None;
            self.hierarchy_hovered = None;
        }
        if let Some(app) = self.app.as_mut()
            && let Some(gizmo) = app.world_mut().resource_mut::<EditorGizmoState>()
        {
            gizmo.selected = sel;
        }
        self.sync_gizmo_hover();
    }

    /// Returns the entity currently hovered in the editor (hierarchy or 2D viewport), if any.
    #[must_use]
    pub fn hovered_entity(&self) -> Option<Entity> {
        self.app
            .as_ref()
            .and_then(|a| a.world().resource::<EditorGizmoState>())
            .and_then(|g| g.hovered)
    }

    /// Sets the entity currently hovered in the Hierarchy view for viewport highlighting.
    pub fn set_hierarchy_hover(&mut self, entity: Option<Entity>) {
        let target = if self.editor_mode().is_edit() {
            entity.filter(|&e| Some(e) != self.selected_entity())
        } else {
            None
        };
        self.hierarchy_hovered = target;
        self.sync_gizmo_hover();
    }

    /// Clears the Hierarchy hover entity only if it still matches `entity`, preventing stale
    /// GPUI leave events from clobbering a newly hovered row.
    pub fn clear_hierarchy_hover_if_eq(&mut self, entity: Entity) {
        if self.hierarchy_hovered == Some(entity) {
            self.hierarchy_hovered = None;
            self.sync_gizmo_hover();
        }
    }

    /// Clears the current 2D viewport hover entity without disturbing an active hierarchy hover.
    pub fn clear_viewport_hover_2d(&mut self) {
        self.viewport_hovered = None;
        self.sync_gizmo_hover();
    }

    /// Updates the hovered 2D entity under `cursor_logical` for smart selection highlighting.
    ///
    /// Suppresses hover while not in 2D Edit mode, while dragging a gizmo, when the cursor is
    /// over a handle of the currently selected entity's gizmo, or when the topmost entity under
    /// the cursor is already the selected entity.
    pub fn update_viewport_hover_2d(
        &mut self,
        cursor_logical: Vec2,
        viewport_logical: Vec2,
    ) -> Option<Entity> {
        if self.viewport_mode() != ViewportMode::Mode2D
            || !self.editor_mode().is_edit()
            || self.gizmo_drag.is_some()
        {
            self.clear_viewport_hover_2d();
            return None;
        }
        let tool = self.gizmo_tool();
        let space = self.gizmo_space();
        let selected = self.selected_entity();
        let focus_root = self.focus_root();
        let edit_scene = self.edit_scene_id();
        let Some(app) = self.app.as_ref() else {
            return None;
        };
        let Some(editor_cam) = app.world().resource::<EditorCamera2d>().cloned() else {
            return None;
        };

        // Do not highlight a background sprite when the cursor is over a gizmo handle.
        if let Some(sel) = selected
            && focus_root != Some(sel)
            && hit_test_gizmo_2d(
                app.world(),
                &editor_cam,
                viewport_logical,
                cursor_logical,
                sel,
                tool,
                space,
            ) != GizmoAxis::None
        {
            self.viewport_hovered = None;
            self.hierarchy_hovered = None;
            self.sync_gizmo_hover();
            return None;
        }

        let world_pos = editor_cam.screen_to_world(cursor_logical, viewport_logical);
        let icon_radius = (14.0 / editor_cam.pixels_per_unit()).clamp(0.15, 2.0);
        let edit_layers = app
            .world()
            .resource::<SceneManager>()
            .and_then(|m| m.layer_of(edit_scene))
            .map_or(LayerMask::ALL, |l| l.mask());
        let picked = pick_entity_2d_in_layers(app.world(), world_pos, icon_radius, edit_layers);
        let hovered = picked.filter(|&e| Some(e) != selected);
        self.viewport_hovered = hovered;
        // Pointer activity inside the viewport supersedes any lingering hierarchy hover.
        self.hierarchy_hovered = None;
        self.sync_gizmo_hover();
        hovered
    }

    #[must_use]
    pub fn gizmo_tool(&self) -> GizmoTool {
        self.app
            .as_ref()
            .and_then(|a| a.world().resource::<EditorGizmoState>())
            .map_or(GizmoTool::Move, |g| g.tool)
    }

    pub fn set_gizmo_tool(&mut self, tool: GizmoTool) {
        if let Some(app) = self.app.as_mut()
            && let Some(gizmo) = app.world_mut().resource_mut::<EditorGizmoState>()
        {
            gizmo.tool = tool;
        }
    }

    #[must_use]
    pub fn gizmo_space(&self) -> GizmoSpace {
        self.app
            .as_ref()
            .and_then(|a| a.world().resource::<EditorGizmoState>())
            .map_or(GizmoSpace::World, |g| g.space)
    }

    pub fn set_gizmo_space(&mut self, space: GizmoSpace) {
        if let Some(app) = self.app.as_mut()
            && let Some(gizmo) = app.world_mut().resource_mut::<EditorGizmoState>()
        {
            gizmo.space = space;
        }
    }

    pub fn toggle_gizmo_space(&mut self) -> GizmoSpace {
        let next = self.gizmo_space().toggle();
        self.set_gizmo_space(next);
        next
    }

    /// Centers the 2D editor camera on the currently selected entity.
    pub fn focus_selected(&mut self) {
        let Some(entity) = self.selected_entity() else {
            return;
        };
        let Some(app) = self.app.as_mut() else {
            return;
        };
        let pos = app
            .world()
            .get::<replicant::GlobalTransform>(entity)
            .map(|g| g.translation().truncate())
            .or_else(|| {
                app.world()
                    .get::<Transform>(entity)
                    .map(|t| t.translation.truncate())
            });
        if let Some(target) = pos
            && let Some(cam) = app.world_mut().resource_mut::<EditorCamera2d>()
        {
            cam.center = target;
        }
    }

    // -------------------------------------------------------------------------
    // Entity Focus Mode (Phase 1: Focus Context, Stack & Navigation)
    // -------------------------------------------------------------------------

    /// Returns the active tab's focused entity root in Edit mode, or `None` when in full-scene
    /// mode or during Play-In-Editor.
    #[must_use]
    pub fn focus_root(&self) -> Option<Entity> {
        if !self.editor_mode().is_edit() {
            return None;
        }
        self.active_tab().focus_stack.active_root()
    }

    /// Returns `true` if the active tab is currently in Entity Focus Mode (in Edit mode).
    #[inline]
    #[must_use]
    pub fn is_in_focus_mode(&self) -> bool {
        self.focus_root().is_some()
    }

    /// Returns the nesting depth of the active tab's focus stack (`0` = full scene).
    #[inline]
    #[must_use]
    pub fn focus_depth(&self) -> usize {
        if !self.editor_mode().is_edit() {
            return 0;
        }
        self.active_tab().focus_stack.depth()
    }

    /// Returns the authoring policy of the active focus frame, if focused.
    #[must_use]
    pub fn focus_policy(&self) -> Option<&FocusEditPolicy> {
        if !self.editor_mode().is_edit() {
            return None;
        }
        self.active_tab().focus_stack.active_policy()
    }

    /// Builds a UI-ready breadcrumb trail for the active tab's focus stack.
    #[must_use]
    pub fn focus_breadcrumbs(&self) -> FocusBreadcrumbSnapshot {
        let Some(app) = self.app.as_ref() else {
            return FocusBreadcrumbSnapshot::default();
        };
        let studio_lighting = app
            .world()
            .resource::<EditorFocusPresentation>()
            .is_some_and(|p| p.studio_lighting);
        let tab = self.active_tab();
        FocusBreadcrumbSnapshot::build(&tab.name, &tab.focus_stack, app.world(), studio_lighting)
    }

    fn capture_focus_camera_snapshot(&self) -> FocusCameraSnapshot {
        match self.viewport_mode() {
            ViewportMode::Mode2D => {
                let snap = self
                    .app
                    .as_ref()
                    .and_then(|a| a.world().resource::<EditorCamera2d>())
                    .map_or(
                        FocusCameraSnapshot2d {
                            center: Vec2::ZERO,
                            zoom: 1.0,
                        },
                        FocusCameraSnapshot2d::from_editor_camera,
                    );
                FocusCameraSnapshot::TwoD(snap)
            }
            ViewportMode::Mode3D => FocusCameraSnapshot::ThreeD(FocusCameraSnapshot3d::default()),
        }
    }

    fn restore_focus_camera_snapshot(&mut self, snapshot: FocusCameraSnapshot) {
        match snapshot {
            FocusCameraSnapshot::TwoD(snap) => {
                if let Some(app) = self.app.as_mut()
                    && let Some(cam) = app.world_mut().resource_mut::<EditorCamera2d>()
                {
                    snap.apply_to_editor_camera(cam);
                }
            }
            FocusCameraSnapshot::ThreeD(_snap) => {
                // 3D editor camera resource integration is wired in Phase 5.
            }
        }
    }

    /// Synchronizes the ECS [`EditorFocusState`] mirror resource, non-mutating
    /// [`EditorVisibilityFilter`], and [`EditorFocusPresentation`] (Studio Lighting override)
    /// from the active tab's authoritative [`FocusStack`], invalidating `TransformCache` on
    /// any previously projected subtree whenever the active focus root changes so
    /// `propagate_transforms_system` restores authoritative scene-space `GlobalTransform`s
    /// on the next tick.
    fn sync_editor_focus_state(&mut self) {
        let is_edit = self.editor_mode().is_edit();
        let edit_scene = self.edit_scene_id();
        let stack_clone = if is_edit {
            Some(self.active_tab().focus_stack.clone())
        } else {
            None
        };
        let next_root = stack_clone.as_ref().and_then(FocusStack::active_root);
        let Some(app) = self.app.as_mut() else {
            return;
        };
        let world = app.world_mut();
        let prev_root = world.resource::<EditorFocusState>().and_then(|s| s.root);

        if let Some(focus_state) = world.resource_mut::<EditorFocusState>() {
            match stack_clone {
                Some(ref stack) => focus_state.sync_from_stack(stack),
                None => focus_state.clear(),
            }
        }

        if prev_root != next_root {
            if let Some(old_root) = prev_root {
                invalidate_subtree_transform_caches(world, old_root);
            }
            if let Some(new_root) = next_root {
                invalidate_subtree_transform_caches(world, new_root);
            }
        }

        if let Some(mut pres) = world.remove_resource::<EditorFocusPresentation>() {
            if is_edit && next_root.is_some() && pres.studio_lighting {
                pres.apply_studio_ambient(world, edit_scene);
            } else {
                pres.restore_ambient(world);
            }
            world.insert_resource(pres);
        }

        self.reconcile_visibility();
    }

    /// Restores any temporary Studio Lighting ambient override back to the authoritative scene
    /// (called before `save_world_to_ron` and `PlaySessionSnapshot::capture_scene`).
    fn restore_focus_presentation_ambient(&mut self) {
        let Some(app) = self.app.as_mut() else {
            return;
        };
        let world = app.world_mut();
        if let Some(mut pres) = world.remove_resource::<EditorFocusPresentation>() {
            pres.restore_ambient(world);
            world.insert_resource(pres);
        }
    }

    /// Toggles temporary Studio Lighting while in Entity Focus Mode (never mutates saved scene).
    pub fn toggle_focus_studio_lighting(&mut self) -> bool {
        let next = self
            .app
            .as_ref()
            .and_then(|a| a.world().resource::<EditorFocusPresentation>())
            .map_or(true, |p| !p.studio_lighting);
        self.set_focus_studio_lighting(next);
        next
    }

    /// Enables or disables temporary Studio Lighting for Entity Focus Mode.
    pub fn set_focus_studio_lighting(&mut self, enabled: bool) {
        if let Some(app) = self.app.as_mut()
            && let Some(pres) = app.world_mut().resource_mut::<EditorFocusPresentation>()
        {
            pres.studio_lighting = enabled;
        }
        self.sync_editor_focus_state();
        self.invalidate_lighting_2d_history();
    }

    /// Centralized post-command reconciliation pipeline run uniformly after Execute, Undo, and
    /// Redo:
    /// 1. Validates every frame in the active tab's `focus_stack` (alive, in `edit_scene`,
    ///    nested containment preserved), popping to the deepest valid depth if broken.
    /// 2. Re-resolves `EditPrefabInstance` policies if a prefab was detached.
    /// 3. Reconciles `EditorVisibilityFilter`, `TransformCache` invalidation, and gizmo selection.
    pub fn reconcile_focus_state(&mut self) {
        if !self.editor_mode().is_edit() {
            return;
        }
        let edit_scene = self.edit_scene_id();
        let invalid_depth = {
            let Some(app) = self.app.as_ref() else {
                return;
            };
            let world = app.world();
            let frames = self.active_tab().focus_stack.frames();
            let mut first_invalid = None;
            for (idx, frame) in frames.iter().enumerate() {
                let alive = world.is_alive(frame.root) && !world.has::<Transient>(frame.root);
                let in_scene = alive
                    && world
                        .get::<SceneMember>(frame.root)
                        .is_some_and(|m| m.scene == edit_scene);
                let nested_ok = idx == 0
                    || (alive && is_descendant_or_self(world, frames[idx - 1].root, frame.root));
                if !alive || !in_scene || !nested_ok {
                    first_invalid = Some(idx);
                    break;
                }
            }
            first_invalid
        };

        if let Some(target_depth) = invalid_depth {
            let _ = self.pop_entity_focus_to(target_depth);
        }

        // Re-resolve scene/instance policies in case `PrefabInstance` was attached, detached,
        // or restored via Undo/Redo.
        if let Some(app) = self.app.as_ref() {
            let world = app.world();
            let tab = &mut self.tabs[self.active_tab];
            let mut updated_policies = Vec::new();
            for (idx, frame) in tab.focus_stack.frames().iter().enumerate() {
                if matches!(
                    frame.policy,
                    FocusEditPolicy::EditScene | FocusEditPolicy::EditPrefabInstance { .. }
                ) {
                    let resolved = resolve_focus_edit_policy(world, frame.root);
                    if resolved != frame.policy {
                        updated_policies.push((idx, resolved));
                    }
                }
            }
            if !updated_policies.is_empty() {
                let mut frames = tab.focus_stack.frames().to_vec();
                for (idx, pol) in updated_policies {
                    frames[idx].policy = pol;
                }
                tab.focus_stack.clear();
                for f in frames {
                    tab.focus_stack.push(f);
                }
            }
        }

        self.sync_gizmo_selection();
        self.sync_editor_focus_state();
    }

    /// Idempotently reconciles [`EditorVisibilityFilter`] against the active focus root's live
    /// subtree without mutating any entity's [`SceneMember`] component.
    pub fn reconcile_visibility(&mut self) {
        let focus_root = self.focus_root();
        let Some(app) = self.app.as_mut() else {
            return;
        };
        let world = app.world_mut();
        let Some(mut filter) = world.remove_resource::<EditorVisibilityFilter>() else {
            return;
        };
        match focus_root {
            Some(root) if world.is_alive(root) => filter.set_from_subtree(world, root),
            _ => filter.clear(),
        }
        world.insert_resource(filter);
    }

    /// Enters Entity Focus Mode on `entity` using the automatically resolved [`FocusEditPolicy`]
    /// (`EditPrefabInstance` when inside a `PrefabInstance`, otherwise `EditScene`).
    ///
    /// Navigation is not a scene mutation and does not push onto [`UndoStack`].
    pub fn enter_entity_focus(&mut self, entity: Entity) -> Result<(), String> {
        let policy = {
            let app = self
                .app
                .as_ref()
                .ok_or_else(|| "EngineHost is shut down".to_string())?;
            resolve_focus_edit_policy(app.world(), entity)
        };
        self.enter_entity_focus_with_policy(entity, policy)
    }

    /// Enters Entity Focus Mode on `entity` with an explicit [`FocusEditPolicy`].
    pub fn enter_entity_focus_with_policy(
        &mut self,
        entity: Entity,
        policy: FocusEditPolicy,
    ) -> Result<(), String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot enter Entity Focus Mode while in Play mode".to_string());
        }
        let edit_scene = self.edit_scene_id();
        let current_root = self.active_tab().focus_stack.active_root();
        if current_root == Some(entity) {
            return Ok(());
        }

        let label = {
            let app = self
                .app
                .as_ref()
                .ok_or_else(|| "EngineHost is shut down".to_string())?;
            let world = app.world();
            if !world.is_alive(entity) || world.has::<Transient>(entity) {
                return Err("Cannot focus a stale or transient entity".to_string());
            }
            if world
                .get::<SceneMember>(entity)
                .is_none_or(|m| m.scene != edit_scene)
            {
                return Err("Entity does not belong to the active Edit scene".to_string());
            }
            if let Some(parent_focus_root) = current_root
                && !is_descendant_or_self(world, parent_focus_root, entity)
            {
                return Err(
                    "Nested focus target must be a descendant of the current focus root"
                        .to_string(),
                );
            }
            world
                .get::<Name>(entity)
                .map(|n| n.as_str().to_string())
                .unwrap_or_else(|| format!("Entity {}", entity.index()))
        };

        let saved_camera = self.capture_focus_camera_snapshot();
        let saved_selection = FocusSelectionSnapshot::from_single(self.selected_entity());

        self.gizmo_drag = None;
        {
            let tab = self.active_tab_mut();
            tab.focus_stack.push(FocusFrame {
                root: entity,
                policy,
                saved_camera,
                saved_selection,
            });
            tab.selected = Some(entity);
        }
        self.sync_gizmo_selection();
        self.sync_editor_focus_state();
        if self.viewport_mode() == ViewportMode::Mode2D
            && let Some(app) = self.app.as_mut()
        {
            let world = app.world_mut();
            let viewport_logical = world
                .resource::<ViewportScale>()
                .map_or(Vec2::new(960.0, 600.0), ViewportScale::viewport_logical);
            if let Some(mut cam) = world.remove_resource::<EditorCamera2d>() {
                frame_editor_camera_2d_for_focus(world, entity, &mut cam, viewport_logical);
                world.insert_resource(cam);
            }
        }
        self.last_status = Some(format!("Focused on {label}"));
        Ok(())
    }

    /// Enters Entity Focus Mode on the currently selected entity.
    pub fn focus_selected_entity(&mut self) -> Result<(), String> {
        let Some(entity) = self.selected_entity() else {
            return Err("No entity selected to focus".to_string());
        };
        self.enter_entity_focus(entity)
    }

    /// Pops one level off the active tab's focus stack, restoring the saved camera and selection.
    ///
    /// Returns `true` if a focus level was popped, or `false` if already at full-scene depth.
    pub fn exit_entity_focus(&mut self) -> bool {
        let depth = self.focus_depth();
        if depth == 0 {
            return false;
        }
        self.pop_entity_focus_to(depth - 1)
    }

    /// Navigates the active tab's focus stack directly to `target_depth` (`0` = full scene),
    /// restoring the camera and selection snapshot saved when entering `target_depth + 1`.
    pub fn pop_entity_focus_to(&mut self, target_depth: usize) -> bool {
        if !self.editor_mode().is_edit() {
            return false;
        }
        let Some(restored) = self.active_tab_mut().focus_stack.pop_to_depth(target_depth) else {
            return false;
        };
        self.gizmo_drag = None;
        self.restore_focus_camera_snapshot(restored.saved_camera);

        let restored_primary = restored.saved_selection.primary.filter(|&e| {
            self.app
                .as_ref()
                .is_some_and(|a| a.world().is_alive(e) && !a.world().has::<Transient>(e))
        });
        self.active_tab_mut().selected = restored_primary;
        self.sync_gizmo_selection();
        self.sync_editor_focus_state();
        self.last_status = Some(if target_depth == 0 {
            "Exited Entity Focus Mode".to_string()
        } else {
            format!("Returned to focus depth {target_depth}")
        });
        true
    }

    /// Exits all nested focus levels and returns to the full scene view.
    pub fn exit_all_entity_focus(&mut self) -> bool {
        self.pop_entity_focus_to(0)
    }

    // -------------------------------------------------------------------------
    // Prefab Authoring Integration (Phase 7: Source vs. Instance Policies)
    // -------------------------------------------------------------------------

    fn resolve_asset_disk_path(&self, asset_path: &AssetPath) -> Result<PathBuf, String> {
        let root = self
            .assets_root
            .as_ref()
            .ok_or_else(|| "No assets directory is mounted for prefab authoring".to_string())?;
        Ok(root.join(asset_path.path().as_str()))
    }

    fn collect_subtree_node_map(
        world: &World,
        root: Entity,
        doc: &PrefabDocument,
    ) -> HashMap<Vec<SceneEntityId>, Entity> {
        let mut live_order = Vec::new();
        let mut visited = HashSet::new();
        let mut stack = vec![root];
        while let Some(e) = stack.pop() {
            if !visited.insert(e) || !world.is_alive(e) || world.has::<Transient>(e) {
                continue;
            }
            live_order.push(e);
            if let Some(children) = world.get::<Children>(e) {
                for &ch in children.as_slice().iter().rev() {
                    if world.is_alive(ch) && !world.has::<Transient>(ch) {
                        stack.push(ch);
                    }
                }
            }
        }
        let mut node_map = HashMap::new();
        for (ser, &live) in doc.entities.iter().zip(live_order.iter()) {
            node_map.insert(vec![ser.id], live);
        }
        node_map
    }

    /// Extracts `entity`'s subtree into a reusable `.rprefab.ron` asset at `rel_asset_path`
    /// (relative to `assets_root`) and binds `entity` as a live [`PrefabInstance`] via an
    /// undoable command.
    pub fn create_prefab_from_entity(
        &mut self,
        entity: Entity,
        rel_asset_path: &str,
    ) -> Result<AssetPath, String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot create prefabs while in Play mode".to_string());
        }
        let mut rel = rel_asset_path.trim().replace('\\', "/");
        if rel.is_empty() {
            return Err("Prefab asset path cannot be empty".to_string());
        }
        if !rel.to_ascii_lowercase().ends_with(".rprefab.ron") {
            rel.push_str(".rprefab.ron");
        }
        let asset_path = AssetPath::assets(&rel).map_err(|e| e.to_string())?;
        let disk_path = self.resolve_asset_disk_path(&asset_path)?;

        let (doc, ron, node_map, handle, prev_inst) = {
            let app = self
                .app
                .as_mut()
                .ok_or_else(|| "EngineHost is shut down".to_string())?;
            let world = app.world_mut();
            if !world.is_alive(entity) || world.has::<Transient>(entity) {
                return Err("Cannot create prefab from stale or transient entity".to_string());
            }
            let reg = world
                .resource::<SceneTypeRegistry>()
                .cloned()
                .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
            let prev_inst = world
                .remove_component::<PrefabInstance>(entity)
                .ok()
                .flatten();
            let doc = save_prefab(world, &reg, entity).map_err(|e| e.to_string());
            if let Some(ref prev) = prev_inst {
                let _ = world.add_component(entity, prev.clone());
            }
            let doc = doc?;
            let ron = doc.to_ron_pretty().map_err(|e| e.to_string())?;
            let node_map = Self::collect_subtree_node_map(world, entity, &doc);
            let assets = world
                .resource_mut::<AssetServer>()
                .ok_or_else(|| "AssetServer missing".to_string())?;
            assets.register_asset::<PrefabAsset>();
            let handle = assets.add(PrefabAsset {
                path: asset_path.clone(),
                document: doc.clone(),
                dependencies: HashMap::new(),
            });
            (doc, ron, node_map, handle, prev_inst)
        };

        if let Some(parent) = disk_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&disk_path, ron).map_err(|e| e.to_string())?;

        let new_inst = PrefabInstance {
            handle,
            source_path: asset_path.clone(),
            node_map,
            root_overrides: std::collections::BTreeMap::new(),
            overrides: Vec::new(),
            applied_components: HashMap::new(),
        };
        let _ = doc;
        self.execute_command(Box::new(
            SetComponentCommand::new(entity, prev_inst, Some(new_inst))
                .with_label("Create Prefab"),
        ))?;
        self.last_status = Some(format!("Created prefab {}", asset_path));
        Ok(asset_path)
    }

    /// Detaches `prefab_root` from its [`PrefabAsset`] source as an undoable operation so it
    /// becomes a normal independent scene hierarchy.
    pub fn make_prefab_independent(&mut self, prefab_root: Entity) -> Result<(), String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot detach prefabs while in Play mode".to_string());
        }
        let existing = {
            let app = self
                .app
                .as_ref()
                .ok_or_else(|| "EngineHost is shut down".to_string())?;
            app.world()
                .get::<PrefabInstance>(prefab_root)
                .cloned()
                .ok_or_else(|| "Entity is not a PrefabInstance".to_string())?
        };
        self.execute_command(Box::new(
            SetComponentCommand::new(prefab_root, Some(existing), None)
                .with_label("Make Prefab Independent"),
        ))?;
        self.last_status = Some("Detached prefab instance".to_string());
        Ok(())
    }

    /// Explicitly applies the live subtree state of `prefab_root` back to its `.rprefab.ron`
    /// source file and clears instance overrides.
    pub fn apply_prefab_overrides(&mut self, prefab_root: Entity) -> Result<AssetPath, String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot apply prefab overrides while in Play mode".to_string());
        }
        let existing = {
            let app = self
                .app
                .as_ref()
                .ok_or_else(|| "EngineHost is shut down".to_string())?;
            app.world()
                .get::<PrefabInstance>(prefab_root)
                .cloned()
                .ok_or_else(|| "Entity is not a PrefabInstance".to_string())?
        };
        let source_path = existing.source_path.clone();
        let disk_path = self.resolve_asset_disk_path(&source_path)?;

        let (doc, ron, node_map, handle) = {
            let app = self
                .app
                .as_mut()
                .ok_or_else(|| "EngineHost is shut down".to_string())?;
            let world = app.world_mut();
            let reg = world
                .resource::<SceneTypeRegistry>()
                .cloned()
                .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
            // Temporarily remove outer `PrefabInstance` so `save_prefab` serializes live
            // components while preserving any nested `PrefabInstance` boundaries intact.
            let removed = world
                .remove_component::<PrefabInstance>(prefab_root)
                .ok()
                .flatten();
            let doc_res = save_prefab(world, &reg, prefab_root).map_err(|e| e.to_string());
            if let Some(prev) = removed {
                let _ = world.add_component(prefab_root, prev);
            }
            let doc = doc_res?;
            let ron = doc.to_ron_pretty().map_err(|e| e.to_string())?;
            let node_map = Self::collect_subtree_node_map(world, prefab_root, &doc);
            let assets = world
                .resource_mut::<AssetServer>()
                .ok_or_else(|| "AssetServer missing".to_string())?;
            assets.register_asset::<PrefabAsset>();
            let handle = assets.add(PrefabAsset {
                path: source_path.clone(),
                document: doc.clone(),
                dependencies: HashMap::new(),
            });
            (doc, ron, node_map, handle)
        };

        if let Some(parent) = disk_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&disk_path, ron).map_err(|e| e.to_string())?;

        let updated_inst = PrefabInstance {
            handle,
            source_path: source_path.clone(),
            node_map,
            root_overrides: std::collections::BTreeMap::new(),
            overrides: Vec::new(),
            applied_components: HashMap::new(),
        };
        let _ = doc;
        if let Some(app) = self.app.as_mut() {
            let _ = app
                .world_mut()
                .add_component(prefab_root, updated_inst);
        }
        self.last_status = Some(format!("Applied overrides to {source_path}"));
        Ok(source_path)
    }

    /// Reverts component values on `prefab_root`'s subtree back to its authoritative
    /// `.rprefab.ron` source asset while preserving `prefab_root`'s outer-scene `Transform`.
    pub fn revert_prefab_overrides(&mut self, prefab_root: Entity) -> Result<(), String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot revert prefab overrides while in Play mode".to_string());
        }
        let existing = {
            let app = self
                .app
                .as_ref()
                .ok_or_else(|| "EngineHost is shut down".to_string())?;
            app.world()
                .get::<PrefabInstance>(prefab_root)
                .cloned()
                .ok_or_else(|| "Entity is not a PrefabInstance".to_string())?
        };
        let disk_path = self.resolve_asset_disk_path(&existing.source_path)?;
        let ron = std::fs::read_to_string(&disk_path).map_err(|e| e.to_string())?;
        let doc = PrefabDocument::from_ron(&ron).map_err(|e| e.to_string())?;

        let Some(app) = self.app.as_mut() else {
            return Err("EngineHost is shut down".to_string());
        };
        let world = app.world_mut();
        let reg = world
            .resource::<SceneTypeRegistry>()
            .cloned()
            .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;

        let preserved_root_tf = world.get::<Transform>(prefab_root).copied();

        let mut entity_map = EntityMap::new();
        for ser in &doc.entities {
            if let Some(&live) = existing.node_map.get(&vec![ser.id])
                && world.is_alive(live)
            {
                entity_map.insert(ser.id, live);
            }
        }

        let asset_server = world.remove_resource::<AssetServer>();
        let ctx = match asset_server.as_ref() {
            Some(server) => replicant::DeserializeContext::with_assets(&entity_map, server, None, None),
            None => replicant::DeserializeContext::new(&entity_map),
        };
        for ser in &doc.entities {
            let Some(live) = entity_map.get_entity(ser.id) else {
                continue;
            };
            for (type_name, val) in &ser.components {
                if live == prefab_root && type_name == TYPE_NAME_TRANSFORM {
                    continue;
                }
                if let Some(comp_reg) = reg.component_by_name(type_name) {
                    let _ = (comp_reg.deserialize)(world, live, val, &ctx);
                }
            }
        }
        if let Some(server) = asset_server {
            world.insert_resource(server);
        }
        if let Some(tf) = preserved_root_tf
            && let Some(cur) = world.get_mut::<Transform>(prefab_root)
        {
            *cur = tf;
        }
        if let Some(inst) = world.get_mut::<PrefabInstance>(prefab_root) {
            inst.root_overrides.clear();
            inst.overrides.clear();
        }
        invalidate_subtree_transform_caches(world, prefab_root);
        self.reconcile_focus_state();
        self.last_status = Some(format!("Reverted overrides from {}", existing.source_path));
        Ok(())
    }

    /// Opens a reusable `.rprefab.ron` source asset in a dedicated isolated tab and enters
    /// Focus Mode with [`FocusEditPolicy::EditPrefabSource`].
    pub fn open_prefab_source(&mut self, source_path: &AssetPath) -> Result<SceneId, String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot open prefab source while in Play mode".to_string());
        }
        let disk_path = self.resolve_asset_disk_path(source_path)?;
        let ron = std::fs::read_to_string(&disk_path).map_err(|e| e.to_string())?;
        let prefab_doc = PrefabDocument::from_ron(&ron).map_err(|e| e.to_string())?;
        let scene_doc = SceneDocument {
            version: prefab_doc.version,
            resources: std::collections::BTreeMap::new(),
            entities: prefab_doc.entities,
        };

        let tab_scene = self.add_new_scene()?;
        let root_entity = {
            let app = self
                .app
                .as_mut()
                .ok_or_else(|| "EngineHost is shut down".to_string())?;
            let world = app.world_mut();
            let reg = world
                .resource::<SceneTypeRegistry>()
                .cloned()
                .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
            let layer = world
                .resource::<SceneManager>()
                .and_then(|m| m.layer_of(tab_scene))
                .unwrap_or_default();
            let mut opts = SpawnOptions::default()
                .with_unknown_policy(UnknownTypePolicy::Ignore)
                .with_scene_assignment(SceneAssignment::new(tab_scene, layer, true, true));
            opts.load_resources = false;
            let spawned = if let Some(mut asset_server) = world.remove_resource::<AssetServer>() {
                let fs = world.resource::<FileSystem>();
                let prefab_deps = preload_scene_prefabs_sync(
                    &scene_doc.entities,
                    &mut asset_server,
                    fs,
                    self.assets_root.as_deref(),
                );
                let res = match prefab_deps {
                    Ok(ref deps) => spawn_scene_with_assets(
                        world,
                        &reg,
                        &scene_doc,
                        &opts,
                        &asset_server,
                        Some(deps),
                        None,
                    )
                    .map_err(|e| e.to_string()),
                    Err(err) => Err(err),
                };
                world.insert_resource(asset_server);
                res?
            } else {
                spawn_scene(world, &reg, &scene_doc, &opts).map_err(|e| e.to_string())?
            };
            *spawned
                .roots
                .first()
                .ok_or_else(|| "Prefab document contains no root entity".to_string())?
        };

        let label = disk_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| source_path.to_string());
        self.active_tab_mut().name = format!("Prefab: {label}");
        self.enter_entity_focus_with_policy(
            root_entity,
            FocusEditPolicy::EditPrefabSource {
                source_path: source_path.clone(),
            },
        )?;
        self.last_status = Some(format!("Opened prefab source {source_path}"));
        Ok(tab_scene)
    }

    /// Opens the `.rprefab.ron` source asset for `entity` (must have [`PrefabInstance`]).
    pub fn open_prefab_source_for_entity(&mut self, entity: Entity) -> Result<SceneId, String> {
        let source_path = {
            let app = self
                .app
                .as_ref()
                .ok_or_else(|| "EngineHost is shut down".to_string())?;
            app.world()
                .get::<PrefabInstance>(entity)
                .map(|p| p.source_path.clone())
                .ok_or_else(|| "Entity is not a PrefabInstance".to_string())?
        };
        self.open_prefab_source(&source_path)
    }

    /// Opens a `.rprefab.ron` asset from the Asset Browser (`rel_path` relative to `assets/`)
    /// in a dedicated isolated tab under [`FocusEditPolicy::EditPrefabSource`].
    pub fn open_asset_prefab(&mut self, rel_path: &Path) -> Result<SceneId, String> {
        let rel_str = rel_path.to_string_lossy().replace('\\', "/");
        let asset_path = AssetPath::assets(&rel_str).map_err(|e| e.to_string())?;
        self.open_prefab_source(&asset_path)
    }

    /// Instantiates a `.rprefab.ron` asset (`rel_path` relative to `assets/`) into the active
    /// Edit scene as an undoable [`SpawnPrefabCommand`]. When in Entity Focus Mode, attaches the
    /// instance under the active `focus_root` at `Transform::IDENTITY`.
    pub fn spawn_prefab_from_asset(&mut self, rel_path: &Path) -> Result<Entity, String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot spawn prefabs while in Play mode".to_string());
        }
        let rel_str = rel_path.to_string_lossy().replace('\\', "/");
        let asset_path = AssetPath::assets(&rel_str).map_err(|e| e.to_string())?;
        let edit_scene = self.edit_scene_id();
        let focus_root = self.focus_root();
        let mut cmd = SpawnPrefabCommand::new(
            asset_path.to_string(),
            focus_root,
            edit_scene,
            focus_root.is_some(),
        );
        {
            let Some(app) = self.app.as_mut() else {
                return Err("EngineHost is shut down".to_string());
            };
            cmd.apply(app.world_mut())?;
        }
        let root = cmd
            .spawned_entity()
            .ok_or_else(|| "SpawnPrefabCommand did not produce a root entity".to_string())?;
        self.tabs[self.active_tab].undo.push_applied(Box::new(cmd));
        self.active_tab_mut().selected = Some(root);
        self.reconcile_focus_state();
        self.last_status = Some(format!("Spawned prefab {asset_path}"));
        Ok(root)
    }

    /// Saves the currently focused [`FocusEditPolicy::EditPrefabSource`] root back to its
    /// `.rprefab.ron` file on disk.
    pub fn save_focused_prefab_source(&mut self) -> Result<AssetPath, String> {
        let (root, source_path) = match (self.focus_root(), self.focus_policy().cloned()) {
            (Some(r), Some(FocusEditPolicy::EditPrefabSource { source_path })) => (r, source_path),
            _ => {
                return Err(
                    "Active focus mode is not editing a prefab source".to_string(),
                );
            }
        };
        let disk_path = self.resolve_asset_disk_path(&source_path)?;
        let ron = {
            let app = self
                .app
                .as_ref()
                .ok_or_else(|| "EngineHost is shut down".to_string())?;
            let world = app.world();
            let reg = world
                .resource::<SceneTypeRegistry>()
                .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
            save_prefab(world, reg, root)
                .and_then(|d| d.to_ron_pretty())
                .map_err(|e| e.to_string())?
        };
        if let Some(parent) = disk_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&disk_path, ron).map_err(|e| e.to_string())?;
        self.active_tab_mut().undo.mark_saved();
        self.last_status = Some(format!("Saved prefab {source_path}"));
        Ok(source_path)
    }

    /// Handles a left-mouse-button press inside the 2D viewport:
    /// starts a gizmo drag if a handle on the selected entity is hit, otherwise picks an entity.
    pub fn begin_viewport_lmb_2d(&mut self, cursor_logical: Vec2, viewport_logical: Vec2) -> bool {
        if self.viewport_mode() != ViewportMode::Mode2D || !self.editor_mode().is_edit() {
            return false;
        }
        let tool = self.gizmo_tool();
        let space = self.gizmo_space();
        let selected = self.selected_entity();
        let focus_root = self.focus_root();
        let edit_scene = self.edit_scene_id();
        let Some(app) = self.app.as_mut() else {
            return false;
        };
        let Some(editor_cam) = app.world().resource::<EditorCamera2d>().cloned() else {
            return false;
        };

        // 1. Check gizmo handles on currently selected entity first (disabled on active focus root).
        if let Some(sel) = selected
            && focus_root != Some(sel)
        {
            let axis = hit_test_gizmo_2d(
                app.world(),
                &editor_cam,
                viewport_logical,
                cursor_logical,
                sel,
                tool,
                space,
            );
            if axis != GizmoAxis::None
                && let Some(initial_tf) = app.world().get::<Transform>(sel).copied()
            {
                let parent_world_mat =
                    parent_relative_mat4(app.world(), sel, focus_root).unwrap_or(Mat4::IDENTITY);
                let drag_start_world = editor_cam.screen_to_world(cursor_logical, viewport_logical);
                if tool == GizmoTool::Size {
                    if let Some(sprite) = app.world().get::<Sprite>(sel)
                        && is_primitive_sprite(sprite)
                    {
                        let initial_custom_size = sprite.custom_size;
                        let initial_size = initial_custom_size.unwrap_or(Vec2::ONE);
                        let anchor = sprite.anchor;
                        if let Some(gizmo) = app.world_mut().resource_mut::<EditorGizmoState>() {
                            gizmo.active_axis = axis;
                        }
                        self.gizmo_drag = Some(GizmoDragSession::SpriteSize {
                            entity: sel,
                            axis,
                            initial_tf,
                            parent_world_mat,
                            initial_custom_size,
                            initial_size,
                            anchor,
                            drag_start_world,
                            latest_tf: initial_tf,
                            latest_size: initial_size,
                        });
                        return true;
                    }
                } else {
                    let entity_global = replicant::GlobalTransform::from_mat4(
                        parent_world_mat * initial_tf.to_mat4(),
                    );
                    let frame = GizmoFrame2d::from_global(&entity_global, tool, space);
                    if let Some(gizmo) = app.world_mut().resource_mut::<EditorGizmoState>() {
                        gizmo.active_axis = axis;
                    }
                    self.gizmo_drag = Some(GizmoDragSession::Transform {
                        entity: sel,
                        tool,
                        axis,
                        initial_tf,
                        parent_world_mat,
                        frame,
                        drag_start_world,
                        latest_tf: initial_tf,
                    });
                    return true;
                }
            }
        }

        // 2. Otherwise, pick topmost 2D entity under cursor in the active Edit scene's layer.
        let world_pos = editor_cam.screen_to_world(cursor_logical, viewport_logical);
        let icon_radius = (14.0 / editor_cam.pixels_per_unit()).clamp(0.15, 2.0);
        let edit_layers = app
            .world()
            .resource::<SceneManager>()
            .and_then(|m| m.layer_of(edit_scene))
            .map_or(LayerMask::ALL, |l| l.mask());
        let picked = pick_entity_2d_in_layers(app.world(), world_pos, icon_radius, edit_layers);
        self.select_entity(picked);
        true
    }

    /// Updates the active 2D gizmo drag in real time while the user moves the pointer.
    pub fn update_viewport_lmb_drag_2d(
        &mut self,
        cursor_logical: Vec2,
        viewport_logical: Vec2,
    ) -> bool {
        let Some(drag) = self.gizmo_drag.as_mut() else {
            return false;
        };
        let Some(app) = self.app.as_mut() else {
            return false;
        };
        let Some(editor_cam) = app.world().resource::<EditorCamera2d>().cloned() else {
            return false;
        };
        let cursor_world = editor_cam.screen_to_world(cursor_logical, viewport_logical);
        match drag {
            GizmoDragSession::Transform {
                entity,
                tool,
                axis,
                initial_tf,
                parent_world_mat,
                frame,
                drag_start_world,
                latest_tf,
            } => {
                let next_tf = apply_gizmo_drag_2d(
                    *tool,
                    *axis,
                    *initial_tf,
                    *parent_world_mat,
                    *frame,
                    *drag_start_world,
                    cursor_world,
                );
                *latest_tf = next_tf;
                if let Some(tf) = app.world_mut().get_mut::<Transform>(*entity) {
                    *tf = next_tf;
                }
            }
            GizmoDragSession::SpriteSize {
                entity,
                axis,
                initial_tf,
                parent_world_mat,
                initial_size,
                anchor,
                drag_start_world,
                latest_tf,
                latest_size,
                ..
            } => {
                let (next_size, next_tf) = apply_sprite_size_drag_2d(
                    *axis,
                    *initial_tf,
                    *parent_world_mat,
                    *initial_size,
                    *anchor,
                    *drag_start_world,
                    cursor_world,
                );
                *latest_size = next_size;
                *latest_tf = next_tf;
                if let Some(tf) = app.world_mut().get_mut::<Transform>(*entity) {
                    *tf = next_tf;
                }
                if let Some(sprite) = app.world_mut().get_mut::<Sprite>(*entity) {
                    sprite.custom_size = Some(next_size);
                }
            }
        }
        true
    }

    /// Completes the active 2D gizmo drag, committing a single undoable command.
    pub fn end_viewport_lmb_drag_2d(&mut self) -> bool {
        let Some(drag) = self.gizmo_drag.take() else {
            return false;
        };
        if let Some(app) = self.app.as_mut()
            && let Some(gizmo) = app.world_mut().resource_mut::<EditorGizmoState>()
        {
            gizmo.active_axis = GizmoAxis::None;
        }
        match drag {
            GizmoDragSession::Transform {
                entity,
                initial_tf,
                latest_tf,
                ..
            } => {
                if latest_tf != initial_tf {
                    let _ = self.execute_command(Box::new(SetTransformCommand::new(
                        entity, initial_tf, latest_tf,
                    )));
                    self.active_tab_mut().undo.break_merge();
                }
            }
            GizmoDragSession::SpriteSize {
                entity,
                initial_tf,
                initial_custom_size,
                initial_size,
                latest_tf,
                latest_size,
                ..
            } => {
                if latest_tf != initial_tf || latest_size != initial_size {
                    let _ = self.execute_command(Box::new(ResizeSpriteCommand::new(
                        entity,
                        initial_tf,
                        latest_tf,
                        initial_custom_size,
                        Some(latest_size),
                    )));
                    self.active_tab_mut().undo.break_merge();
                }
            }
        }
        true
    }

    // -------------------------------------------------------------------------
    // Play-In-Editor (PIE) Snapshot & Restore
    // -------------------------------------------------------------------------

    #[must_use]
    pub fn editor_mode(&self) -> EditorMode {
        self.app
            .as_ref()
            .and_then(|a| a.world().resource::<EditorMode>().copied())
            .unwrap_or(EditorMode::Edit)
    }

    /// Synchronizes `self.pie_scene` and editor selection if a script completed a scene
    /// transition during Play-In-Editor mode.
    fn sync_pie_transition_state(&mut self) {
        let Some(app) = self.app.as_mut() else {
            return;
        };
        let transitioned_to = app
            .world_mut()
            .resource_mut::<PieTransitionState>()
            .and_then(|state| {
                if state.transitioned {
                    state.transitioned = false;
                    state.pie_scene
                } else {
                    None
                }
            });

        if let Some(new_pie_scene) = transitioned_to {
            self.pie_scene = Some(new_pie_scene);
            self.pie_selected = app
                .world()
                .resource::<SceneManager>()
                .and_then(|m| m.context(new_pie_scene))
                .and_then(|ctx| ctx.roots.first().copied());
            self.sync_editor_camera_layers();
            self.sync_gizmo_selection();
            self.ui_dirty = true;
        }
    }

    /// Shifts `root`'s origin (pivot) by `local_delta` in `root`'s local space while
    /// counter-shifting direct children by `-local_delta` so every child keeps its exact
    /// world-space placement. Undoable as a single compound command.
    pub fn recenter_entity_origin(
        &mut self,
        root: Entity,
        local_delta: glam::Vec3,
    ) -> Result<(), String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot recenter origin while in Play mode".to_string());
        }
        if local_delta.length_squared() <= 1e-10 {
            self.last_status = Some("Origin already centered".to_string());
            return Ok(());
        }
        let cmd = {
            let Some(app) = self.app.as_ref() else {
                return Err("EngineHost is shut down".to_string());
            };
            RecenterOriginCommand::from_local_delta(app.world(), root, local_delta)?
        };
        self.execute_command(Box::new(cmd))?;
        if let Some(app) = self.app.as_mut() {
            invalidate_subtree_transform_caches(app.world_mut(), root);
        }
        self.last_status = Some("Recentered entity origin".to_string());
        Ok(())
    }

    /// Recenters the active focus root's origin onto the geometric center of its focus-space
    /// renderable bounds (falling back to the centroid of its direct children if no renderable
    /// bounds exist).
    pub fn recenter_focus_origin_to_bounds(&mut self) -> Result<(), String> {
        let Some(root) = self.focus_root() else {
            return Err("Not in Entity Focus Mode".to_string());
        };
        let delta = {
            let Some(app) = self.app.as_ref() else {
                return Err("EngineHost is shut down".to_string());
            };
            let world = app.world();
            let sprite_ppu = world
                .resource::<EditorCamera2d>()
                .map_or(32.0, EditorCamera2d::sprite_ppu);
            if let Some((min, max)) = compute_focus_subtree_bounds_2d(world, root, sprite_ppu) {
                let center = (min + max) * 0.5;
                glam::Vec3::new(center.x, center.y, 0.0)
            } else if let Some(children) = world.get::<Children>(root) {
                let mut sum = glam::Vec3::ZERO;
                let mut count = 0u32;
                for &ch in children.as_slice() {
                    if let Some(tf) = world.get::<Transform>(ch) {
                        sum += tf.translation;
                        count += 1;
                    }
                }
                if count > 0 {
                    sum / (count as f32)
                } else {
                    glam::Vec3::ZERO
                }
            } else {
                glam::Vec3::ZERO
            }
        };
        self.recenter_entity_origin(root, delta)?;
        if self.viewport_mode() == ViewportMode::Mode2D
            && let Some(app) = self.app.as_mut()
        {
            let world = app.world_mut();
            let viewport_logical = world
                .resource::<ViewportScale>()
                .map_or(Vec2::new(960.0, 600.0), ViewportScale::viewport_logical);
            if let Some(mut cam) = world.remove_resource::<EditorCamera2d>() {
                frame_editor_camera_2d_for_focus(world, root, &mut cam, viewport_logical);
                world.insert_resource(cam);
            }
        }
        Ok(())
    }

    /// Captures the edit-mode scene and enters live Play-In-Editor simulation inside a
    /// dedicated [`SceneId`] isolation layer, leaving the Edit scene intact and frozen in memory.
    pub fn enter_play_mode(&mut self) -> Result<(), String> {
        if self.editor_mode().is_playing_or_paused() {
            return Ok(());
        }
        let edit_scene = self.edit_scene_id();
        // Suspend any temporary Studio Lighting ambient override before snapshotting the scene.
        self.restore_focus_presentation_ambient();
        let snapshot = {
            let Some(app) = self.app.as_ref() else {
                return Err("EngineHost is shut down".to_string());
            };
            PlaySessionSnapshot::capture_scene(app.world(), edit_scene)?
        };
        self.enter_play_with_snapshot(snapshot, false, "Entered Play mode (isolated PIE layer)")
    }

    /// Launches an isolated Play-In-Editor session containing **only** the currently focused
    /// entity's subtree centered at `Transform::IDENTITY`, leaving the outer scene untouched.
    pub fn enter_play_focused_entity(&mut self) -> Result<(), String> {
        if self.editor_mode().is_playing_or_paused() {
            return Ok(());
        }
        let Some(root) = self.focus_root() else {
            return Err("Enter Entity Focus Mode to play a focused entity".to_string());
        };
        self.restore_focus_presentation_ambient();
        let snapshot = {
            let Some(app) = self.app.as_ref() else {
                return Err("EngineHost is shut down".to_string());
            };
            PlaySessionSnapshot::capture_subtree(app.world(), root)?
        };
        self.enter_play_with_snapshot(
            snapshot,
            true,
            "Entered Play Focused Entity (isolated subtree PIE)",
        )
    }

    fn enter_play_with_snapshot(
        &mut self,
        snapshot: PlaySessionSnapshot,
        reset_roots_to_identity: bool,
        status_msg: &str,
    ) -> Result<(), String> {
        let edit_scene = self.edit_scene_id();
        let tab_source_path = self.active_tab().path.as_ref().and_then(|abs| {
            let root = self.assets_root.as_ref()?;
            let rel = abs.strip_prefix(root).ok()?;
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            AssetPath::parse(&rel_str).ok()
        });
        let Some(app) = self.app.as_mut() else {
            return Err("EngineHost is shut down".to_string());
        };

        // Deactivate (pause + hide) the Edit scene non-destructively.
        if let Some(mgr) = app.world_mut().resource_mut::<SceneManager>() {
            mgr.deactivate(edit_scene);
        }
        scene_manager_lifecycle_system(app.world_mut());

        // Reset collision bridges so the new PIE session starts with clean sensor state.
        if let Some(b2) = app.world_mut().resource_mut::<CollisionBridge2d>() {
            b2.clear();
        }
        if let Some(b3) = app.world_mut().resource_mut::<CollisionBridge3d>() {
            b3.clear();
        }

        // Spawn the live PIE session into its own dedicated IsolationLayer.
        let (pie_scene, pie_roots) =
            snapshot.spawn_isolated_pie(app.world_mut(), edit_scene, tab_source_path)?;
        if reset_roots_to_identity {
            for &r in &pie_roots {
                if let Some(tf) = app.world_mut().get_mut::<Transform>(r) {
                    *tf = Transform::IDENTITY;
                }
                invalidate_subtree_transform_caches(app.world_mut(), r);
            }
        }
        let session_id = PlaySessionId(self.next_play_session_id);
        self.next_play_session_id = self.next_play_session_id.wrapping_add(1).max(1);
        self.pie_scene = Some(pie_scene);
        self.pie_selected = pie_roots.first().copied();
        self.gizmo_drag = None;

        if let Some(active) = app.world_mut().resource_mut::<ActivePlaySession>() {
            active.0 = Some(session_id);
        }
        if let Some(pie_state) = app.world_mut().resource_mut::<PieTransitionState>() {
            pie_state.pie_scene = Some(pie_scene);
            pie_state.transitioned = false;
        }
        if let Some(mode) = app.world_mut().resource_mut::<EditorMode>() {
            *mode = EditorMode::Play;
        }
        if let Some(input) = app.world_mut().resource_mut::<InputState>() {
            input.release_all_held();
            input.begin_frame();
        }
        if let Some(time) = app.world_mut().resource_mut::<replicant::Time>() {
            time.unpause();
            time.reset_clock();
        }
        self.apply_debug_gizmos_for_mode();
        self.gamepad_poller.on_focus_changed(false);
        self.gamepad_poller.on_focus_changed(self.pie_window_active);
        self.gamepad_poller.request_rescan();
        self.sync_editor_camera_layers();
        self.sync_gizmo_selection();
        self.sync_editor_focus_state();
        self.invalidate_lighting_2d_history();
        self.last_status = Some(status_msg.to_string());
        Ok(())
    }

    /// Toggles between `EditorMode::Play` and `EditorMode::Paused`.
    pub fn toggle_pause_play_mode(&mut self) {
        let current = self.editor_mode();
        let next = match current {
            EditorMode::Play => EditorMode::Paused,
            EditorMode::Paused => EditorMode::Play,
            EditorMode::Edit => return,
        };
        if let Some(app) = self.app.as_mut() {
            if let Some(mode) = app.world_mut().resource_mut::<EditorMode>() {
                *mode = next;
            }
            if let Some(time) = app.world_mut().resource_mut::<replicant::Time>() {
                if next == EditorMode::Paused {
                    time.pause();
                } else {
                    time.unpause();
                    time.reset_clock();
                }
            }
        }
        self.last_status = Some(format!("PIE: {}", next.label()));
    }

    /// Advances simulation by a single fixed 16ms frame while paused in Play-In-Editor mode.
    pub fn step_play_frame(&mut self) -> Result<(), String> {
        if self.editor_mode() != EditorMode::Paused {
            return Ok(());
        }
        self.poll_pie_gamepads();
        let Some(app) = self.app.as_mut() else {
            return Ok(());
        };
        if let Some(time) = app.world_mut().resource_mut::<replicant::Time>() {
            time.unpause();
        }
        let res = app.update_with_delta(Duration::from_millis(16));
        if let Some(time) = app.world_mut().resource_mut::<replicant::Time>() {
            time.pause();
        }
        if let Some(input) = app.world_mut().resource_mut::<InputState>() {
            input.begin_frame();
        }
        res.map_err(|e| e.to_string())?;
        self.sync_pie_transition_state();
        self.last_status = Some("Stepped 1 frame (16ms)".to_string());
        Ok(())
    }

    /// Exits Play-In-Editor mode, cancelling any in-flight transitions belonging to the PIE
    /// session, unloading the isolated PIE scene, and re-activating the untouched Edit scene.
    pub fn stop_play_mode(&mut self) -> Result<(), String> {
        if self.editor_mode().is_edit() {
            return Ok(());
        }
        self.sync_pie_transition_state();
        let edit_scene = self.edit_scene_id();
        let Some(app) = self.app.as_mut() else {
            return Ok(());
        };

        // 1. Invalidate the active PlaySessionId so late events are ignored.
        let stopped_session = app
            .world_mut()
            .resource_mut::<ActivePlaySession>()
            .and_then(|active| active.0.take());

        // 2. Cancel any in-flight scene transitions owned by the stopping PIE session.
        if let Some(session_id) = stopped_session
            && let Some(mgr) = app.world_mut().resource_mut::<SceneManager>()
        {
            mgr.cancel_transitions_for_session(session_id.0);
        }

        // 3. Unload the active PIE scene (preferring the latest tracked PieTransitionState).
        let pie_from_state = app
            .world_mut()
            .resource_mut::<PieTransitionState>()
            .and_then(|state| {
                state.transitioned = false;
                state.pie_scene.take()
            });
        let pie_id = pie_from_state.or(self.pie_scene);
        self.pie_scene = None;

        if let Some(pie_id) = pie_id
            && let Some(mgr) = app.world_mut().resource_mut::<SceneManager>()
        {
            mgr.unload(pie_id);
        }
        if let Some(mgr) = app.world_mut().resource_mut::<SceneManager>() {
            mgr.activate(edit_scene);
        }
        if let Some(audio) = app.world_mut().resource_mut::<AudioSystem>() {
            audio.stop_all_gameplay();
        }
        scene_manager_lifecycle_system(app.world_mut());

        if let Some(b2) = app.world_mut().resource_mut::<CollisionBridge2d>() {
            b2.clear();
        }
        if let Some(b3) = app.world_mut().resource_mut::<CollisionBridge3d>() {
            b3.clear();
        }

        self.pie_selected = None;
        if let Some(mode) = app.world_mut().resource_mut::<EditorMode>() {
            *mode = EditorMode::Edit;
        }
        if let Some(dbg) = app.world_mut().resource_mut::<Lighting2dDebugState>() {
            dbg.invalidate_history();
        }
        if let Some(input) = app.world_mut().resource_mut::<InputState>() {
            input.release_all_held();
            input.begin_frame();
        }
        if let Some(time) = app.world_mut().resource_mut::<replicant::Time>() {
            time.pause();
        }
        self.apply_debug_gizmos_for_mode();
        self.gamepad_poller.on_focus_changed(false);
        self.sync_editor_camera_layers();
        self.sync_gizmo_selection();
        self.sync_editor_focus_state();
        self.last_status = Some("Stopped Play mode (Edit scene restored)".to_string());
        Ok(())
    }

    // -------------------------------------------------------------------------
    // ActionMap (Input Map) & PIE Input Forwarding
    // -------------------------------------------------------------------------

    /// Polls connected gamepads and forwards any new [`InputEvent`]s into the world's
    /// [`InputState`] for Play-In-Editor simulation.
    fn poll_pie_gamepads(&mut self) {
        self.gamepad_event_scratch.clear();
        self.gamepad_poller.poll(&mut self.gamepad_event_scratch);
        if self.gamepad_event_scratch.is_empty() {
            return;
        }
        if let Some(app) = self.app.as_mut()
            && let Some(input) = app.world_mut().resource_mut::<InputState>()
        {
            for event in self.gamepad_event_scratch.drain(..) {
                input.apply_event(&event);
            }
        } else {
            self.gamepad_event_scratch.clear();
        }
    }

    /// Updates whether the host editor window is active for PIE input & gamepad polling.
    pub fn set_pie_window_active(&mut self, active: bool) {
        if self.pie_window_active == active {
            return;
        }
        self.pie_window_active = active;
        if active {
            if self.editor_mode().is_playing_or_paused() {
                self.gamepad_poller.on_focus_changed(true);
                self.gamepad_poller.request_rescan();
            }
        } else {
            self.gamepad_poller.on_focus_changed(false);
            if self.editor_mode().is_playing_or_paused() {
                self.release_all_pie_input();
            }
        }
    }

    /// Injects a single platform [`InputEvent`] into the world's [`InputState`] for PIE.
    pub fn apply_pie_input_event(&mut self, event: &InputEvent) {
        if let Some(app) = self.app.as_mut()
            && let Some(input) = app.world_mut().resource_mut::<InputState>()
        {
            input.apply_event(event);
        }
    }

    /// Releases all held keys/mouse buttons/gamepad controls in the world's [`InputState`]
    /// (e.g. on focus loss).
    pub fn release_all_pie_input(&mut self) {
        if let Some(app) = self.app.as_mut()
            && let Some(input) = app.world_mut().resource_mut::<InputState>()
        {
            input.release_all_held();
        }
        self.gamepad_poller.on_focus_changed(false);
        if self.pie_window_active && self.editor_mode().is_playing_or_paused() {
            self.gamepad_poller.on_focus_changed(true);
        }
    }

    /// Returns the absolute path to the active project's configured `default_input_map`, if any.
    #[must_use]
    pub fn default_input_map_abs_path(&self) -> Option<PathBuf> {
        self.active_project
            .as_ref()
            .and_then(LoadedProject::default_input_map_abs_path)
    }

    /// Returns the relative path (under `assets/`) of the active project's `default_input_map`.
    #[must_use]
    pub fn default_input_map_rel_path(&self) -> Option<PathBuf> {
        self.active_project
            .as_ref()
            .and_then(|p| p.manifest().default_input_map.clone())
    }

    /// Loads the active project's `default_input_map` `.rinput.ron` file from disk and applies
    /// it to the live ECS [`ActionMap`] (preserving engine-managed defaults unless overridden).
    pub fn load_project_default_input_map(&mut self) {
        let Some(path) = self.default_input_map_abs_path() else {
            return;
        };
        if !path.is_file() {
            return;
        }
        match std::fs::read_to_string(&path).and_then(|s| {
            ActionMapDocument::from_ron(&s).map_err(std::io::Error::other)
        }) {
            Ok(doc) => {
                self.apply_action_map_document(&doc);
            }
            Err(err) => {
                log::warn!(
                    "Failed to load project default input map '{}': {err}",
                    path.display()
                );
            }
        }
    }

    /// Immediately applies `doc` into the live ECS [`ActionMap`] resource, preserving
    /// engine-managed defaults from [`ActiveActionMap`] unless explicitly overridden.
    pub fn apply_action_map_document(&mut self, doc: &ActionMapDocument) {
        let Some(app) = self.app.as_mut() else {
            return;
        };
        let world = app.world_mut();
        let game_map = doc.to_action_map();
        let combined = world
            .resource::<ActiveActionMap>()
            .map_or_else(|| game_map.clone(), |active| active.compose(&game_map));
        if let Some(actions) = world.resource_mut::<ActionMap>() {
            *actions = combined;
        } else {
            world.insert_resource(combined);
        }
    }

    /// Sets `abs_path` (must reside under `assets/`) as the project's `default_input_map` in
    /// `replicant.project.ron` and loads it into the live [`ActionMap`].
    pub fn set_default_input_map_path(&mut self, abs_path: &Path) -> Result<(), String> {
        let Some(project) = self.active_project.as_mut() else {
            return Err("No active project open".to_string());
        };
        let assets_dir = project.assets_dir();
        let rel = abs_path
            .strip_prefix(&assets_dir)
            .map_err(|_| {
                format!(
                    "Input map '{}' must be inside the project's assets directory '{}'",
                    abs_path.display(),
                    assets_dir.display()
                )
            })?
            .to_path_buf();
        project.set_default_input_map(Some(rel))?;
        self.load_project_default_input_map();
        self.last_status = Some(format!(
            "Set default input map to '{}'",
            abs_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("input map")
        ));
        Ok(())
    }

    /// Creates a new `.rinput.ron` file under `<project>/assets/input/` and returns its path.
    pub fn create_input_map_file(&mut self, base_name: &str) -> Result<PathBuf, String> {
        let Some(project) = self.active_project.as_ref() else {
            return Err("No active project open".to_string());
        };
        let input_dir = project.input_dir();
        std::fs::create_dir_all(&input_dir)
            .map_err(|e| format!("Failed to create '{}': {e}", input_dir.display()))?;

        let stem = base_name
            .trim()
            .trim_end_matches(".rinput.ron")
            .trim_end_matches(".ron");
        let stem = if stem.is_empty() { "input_map" } else { stem };

        let mut candidate = input_dir.join(format!("{stem}.rinput.ron"));
        let mut idx = 2u32;
        while candidate.exists() {
            candidate = input_dir.join(format!("{stem}_{idx}.rinput.ron"));
            idx += 1;
        }

        let doc = ActionMapDocument::starter_2d_default();
        let ron = doc.to_ron_pretty()?;
        std::fs::write(&candidate, format!("{ron}\n"))
            .map_err(|e| format!("Failed to write '{}': {e}", candidate.display()))?;
        self.last_status = Some(format!(
            "Created input map '{}'",
            candidate
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("input.rinput.ron")
        ));
        Ok(candidate)
    }

    pub fn execute_command(&mut self, cmd: Box<dyn EditorCommand>) -> Result<(), String> {
        let desc = cmd.description().to_string();
        let Some(app) = self.app.as_mut() else {
            return Err("EngineHost is shut down".to_string());
        };
        self.tabs[self.active_tab]
            .undo
            .execute(cmd, app.world_mut())?;
        self.reconcile_focus_state();
        self.last_status = Some(desc);
        Ok(())
    }

    pub fn spawn_preset(
        &mut self,
        preset: EntityPreset,
        parent: Option<Entity>,
    ) -> Result<Option<Entity>, String> {
        let edit_scene = self.edit_scene_id();
        let effective_parent = parent.or_else(|| self.focus_root());
        let Some(app) = self.app.as_mut() else {
            return Err("EngineHost is shut down".to_string());
        };
        let cmd = Box::new(
            SpawnEntityCommand::new(preset, preset.default_name(), effective_parent)
                .with_scene(edit_scene),
        );
        self.tabs[self.active_tab]
            .undo
            .execute(cmd, app.world_mut())?;
        let newest = self.find_newest_scene_entity(edit_scene);
        self.active_tab_mut().selected = newest;
        self.reconcile_focus_state();
        self.last_status = Some(format!("Spawned {}", preset.default_name()));
        Ok(newest)
    }

    fn find_newest_scene_entity(&self, scene_id: SceneId) -> Option<Entity> {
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
                    return None;
                }
                world
                    .get::<SceneMember>(e)
                    .filter(|m| m.scene == scene_id)
                    .map(|_| e)
            })
    }

    pub fn delete_selected(&mut self) -> Result<(), String> {
        let Some(entity) = self.selected_entity() else {
            return Ok(());
        };
        if self.focus_root() == Some(entity) {
            let msg = "Exit Entity Focus Mode to delete the focused entity".to_string();
            self.last_status = Some(msg.clone());
            return Err(msg);
        }
        self.execute_command(Box::new(DeleteEntityCommand::new(entity)))?;
        self.active_tab_mut().selected = self.focus_root();
        self.sync_gizmo_selection();
        self.last_status = Some("Deleted entity".to_string());
        Ok(())
    }

    /// Duplicates `entity` and its complete `Children` subtree as a single undoable
    /// [`DuplicateSubtreeCommand`], remapping internal entity references and honoring `options`.
    pub fn duplicate_entity(
        &mut self,
        entity: Entity,
        mut options: DuplicateOptions,
    ) -> Result<Entity, String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot duplicate entities while in Play mode".to_string());
        }
        if self.focus_root() == Some(entity) {
            let msg = "Exit Entity Focus Mode to duplicate the focused root entity".to_string();
            self.last_status = Some(msg.clone());
            return Err(msg);
        }
        if options.scene.is_none() {
            options.scene = Some(self.edit_scene_id());
        }
        let mut cmd = DuplicateSubtreeCommand::new(entity, options);
        {
            let Some(app) = self.app.as_mut() else {
                return Err("EngineHost is shut down".to_string());
            };
            cmd.apply(app.world_mut())?;
        }
        let dup_root = cmd
            .duplicated_root()
            .ok_or_else(|| "DuplicateSubtreeCommand did not produce a root entity".to_string())?;
        // Push already-applied command onto undo stack without double-applying:
        // undo/redo works cleanly because `cmd` tracks `duplicated_root` and `source_root`.
        let cmd_box: Box<dyn EditorCommand> = Box::new(cmd);
        self.tabs[self.active_tab].undo.push_applied(cmd_box);
        self.active_tab_mut().selected = Some(dup_root);
        self.reconcile_focus_state();
        self.last_status = Some("Duplicated subtree".to_string());
        Ok(dup_root)
    }

    /// Duplicates the currently selected entity and its subtree as an independent sibling copy.
    pub fn duplicate_selected(&mut self) -> Result<Option<Entity>, String> {
        let Some(entity) = self.selected_entity() else {
            return Ok(None);
        };
        let dup = self.duplicate_entity(entity, DuplicateOptions::default())?;
        Ok(Some(dup))
    }

    /// Returns `true` if `child` can legally be reparented under `new_parent`
    /// (`None` means unparent to root, or to the active `focus_root` while in Focus Mode).
    #[must_use]
    pub fn can_reparent(&self, child: Entity, new_parent: Option<Entity>) -> bool {
        if !self.editor_mode().is_edit() {
            return false;
        }
        let focus_root = self.focus_root();
        if focus_root == Some(child) {
            return false;
        }
        let effective_parent = new_parent.or(focus_root);
        let Some(app) = self.app.as_ref() else {
            return false;
        };
        let world = app.world();
        if !world.is_alive(child) || world.has::<Transient>(child) {
            return false;
        }
        let current_parent = world.get::<Parent>(child).map(|p| p.entity());
        if current_parent == effective_parent {
            return false;
        }
        if let Some(parent) = effective_parent {
            if !world.is_alive(parent) || world.has::<Transient>(parent) {
                return false;
            }
            if let Some(root) = focus_root
                && !is_descendant_or_self(world, root, parent)
            {
                return false;
            }
            if is_descendant_or_self(world, child, parent) {
                return false;
            }
        }
        true
    }

    /// Reparents `child` under `new_parent` (or detaches it to root—or `focus_root` while in
    /// Focus Mode—when `None`) as a single undoable command, preserving `child`'s transform
    /// relative to the active coordinate origin when possible.
    pub fn reparent_entity(
        &mut self,
        child: Entity,
        new_parent: Option<Entity>,
    ) -> Result<(), String> {
        if !self.can_reparent(child, new_parent) {
            return Ok(());
        }
        let focus_root = self.focus_root();
        let effective_parent = new_parent.or(focus_root);
        let (cmd, warning) = {
            let Some(app) = self.app.as_ref() else {
                return Err("EngineHost is shut down".to_string());
            };
            ReparentEntityCommand::preserving_relative_transform(
                app.world(),
                child,
                effective_parent,
                focus_root,
            )
        };
        self.execute_command(Box::new(cmd))?;
        if let Some(warn) = warning {
            self.last_status = Some(warn);
        }
        Ok(())
    }

    pub fn unparent_selected(&mut self) -> Result<(), String> {
        let Some(entity) = self.selected_entity() else {
            return Ok(());
        };
        self.reparent_entity(entity, None)
    }

    pub fn undo(&mut self) -> Result<Option<String>, String> {
        let Some(app) = self.app.as_mut() else {
            return Ok(None);
        };
        let label = self.tabs[self.active_tab].undo.undo(app.world_mut())?;
        if let Some(ref l) = label {
            self.last_status = Some(format!("Undo: {l}"));
        }
        self.reconcile_focus_state();
        Ok(label)
    }

    pub fn redo(&mut self) -> Result<Option<String>, String> {
        let Some(app) = self.app.as_mut() else {
            return Ok(None);
        };
        let label = self.tabs[self.active_tab].undo.redo(app.world_mut())?;
        if let Some(ref l) = label {
            self.last_status = Some(format!("Redo: {l}"));
        }
        self.reconcile_focus_state();
        Ok(label)
    }

    #[must_use]
    pub fn can_undo(&self) -> bool {
        self.active_tab().undo.can_undo()
    }

    #[must_use]
    pub fn can_redo(&self) -> bool {
        self.active_tab().undo.can_redo()
    }

    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.active_tab().undo.is_dirty()
    }

    #[must_use]
    pub fn scene_path(&self) -> Option<&Path> {
        self.active_tab().path.as_deref()
    }

    #[must_use]
    pub fn default_scene_path(&self) -> Option<PathBuf> {
        if let Some(path) = &self.active_tab().path {
            return Some(path.clone());
        }
        let scenes_base = if let Some(ref project) = self.active_project {
            project.scenes_dir()
        } else {
            self.assets_root.clone()?
        };
        let slug: String = self
            .active_tab()
            .name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect();
        let filename = if slug.ends_with(".rscene.ron") {
            slug
        } else {
            format!("{slug}.rscene.ron")
        };
        Some(scenes_base.join(filename))
    }

    #[must_use]
    pub fn last_status(&self) -> Option<&str> {
        self.last_status.as_deref()
    }

    // -------------------------------------------------------------------------
    // Scene Save / Load (.rscene.ron)
    // -------------------------------------------------------------------------

    /// Clears the active Edit tab's scene, creates a fresh isolated scene for it, and resets
    /// its undo history & path.
    pub fn new_scene(&mut self) {
        let old_scene = self.edit_scene_id();
        let tab_name = self.active_tab().name.clone();
        if let Some(app) = self.app.as_mut() {
            let world = app.world_mut();
            if let Some(mgr) = world.resource_mut::<SceneManager>() {
                mgr.unload(old_scene);
            }
            scene_manager_lifecycle_system(world);

            if let Some(mgr) = world.resource_mut::<SceneManager>()
                && let Ok(fresh) = mgr.create_empty(tab_name, IsolationPolicy::Dedicated)
            {
                self.tabs[self.active_tab].scene_id = fresh;
            }
        }
        {
            let tab = self.active_tab_mut();
            tab.selected = None;
            tab.path = None;
            tab.undo.clear();
            tab.focus_stack.clear();
        }
        self.sync_editor_camera_layers();
        self.sync_gizmo_selection();
        self.sync_editor_focus_state();
        self.last_status = Some("New scene created".to_string());
    }

    /// Saves all entities and scene-scoped resources in the active Edit scene to a `.rscene.ron` file.
    pub fn save_scene_to_path(&mut self, path: &Path) -> Result<(), String> {
        let edit_scene = self.edit_scene_id();
        // Temporarily restore any editor-only Studio Lighting override so serialized scene data
        // is byte-identical whether saved inside or outside Entity Focus Mode.
        self.restore_focus_presentation_ambient();
        let ron_result = {
            let Some(app) = self.app.as_ref() else {
                return Err("EngineHost is shut down".to_string());
            };
            let world = app.world();
            let reg = world
                .resource::<SceneTypeRegistry>()
                .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
            save_world_to_ron(world, reg, &SaveOptions::scene(edit_scene))
                .map_err(|e| e.to_string())
        };
        self.sync_editor_focus_state();
        let ron = ron_result?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(path, ron).map_err(|e| e.to_string())?;
        {
            let tab = self.active_tab_mut();
            tab.path = Some(path.to_path_buf());
            if let Some(name) = path.file_name() {
                tab.name = name.to_string_lossy().into_owned();
            }
            tab.undo.mark_saved();
        }
        self.last_status = Some(format!("Saved {}", path.display()));
        Ok(())
    }

    /// Loads a `.rscene.ron` file into the active Edit tab (replacing its previous scene).
    pub fn open_scene_from_path(&mut self, path: &Path) -> Result<(), String> {
        let ron = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let doc = SceneDocument::from_ron(&ron).map_err(|e| e.to_string())?;
        let old_scene = self.edit_scene_id();
        let assets_root = self.assets_root.clone();
        let Some(app) = self.app.as_mut() else {
            return Err("EngineHost is shut down".to_string());
        };
        let world = app.world_mut();

        // Preload any `PrefabRef` dependencies synchronously BEFORE unloading `old_scene`,
        // so a missing or malformed prefab never destroys the currently open scene.
        let prefab_deps = if let Some(mut asset_server) = world.remove_resource::<AssetServer>() {
            let fs = world.resource::<FileSystem>();
            let res = preload_scene_prefabs_sync(
                &doc.entities,
                &mut asset_server,
                fs,
                assets_root.as_deref(),
            );
            world.insert_resource(asset_server);
            Some(res?)
        } else {
            None
        };

        if let Some(mgr) = world.resource_mut::<SceneManager>() {
            mgr.unload(old_scene);
        }
        scene_manager_lifecycle_system(world);

        let scene_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "EditScene".to_string());
        let (new_scene, new_layer) = {
            let mgr = world
                .resource_mut::<SceneManager>()
                .ok_or_else(|| "SceneManager missing".to_string())?;
            let id = mgr
                .create_empty(scene_name.clone(), IsolationPolicy::Dedicated)
                .map_err(|e| e.to_string())?;
            let layer = mgr
                .layer_of(id)
                .ok_or_else(|| "IsolationLayer missing".to_string())?;
            (id, layer)
        };

        let reg = world
            .resource::<SceneTypeRegistry>()
            .cloned()
            .ok_or_else(|| "SceneTypeRegistry missing".to_string())?;
        let mut opts = SpawnOptions::default()
            .with_unknown_policy(UnknownTypePolicy::Ignore)
            .with_scene_assignment(SceneAssignment::new(new_scene, new_layer, true, true));
        opts.load_resources = false;
        let spawned = if let Some(asset_server) = world.remove_resource::<AssetServer>() {
            let res = spawn_scene_with_assets(
                world,
                &reg,
                &doc,
                &opts,
                &asset_server,
                prefab_deps.as_ref(),
                None,
            );
            world.insert_resource(asset_server);
            res.map_err(|e| e.to_string())?
        } else {
            spawn_scene(world, &reg, &doc, &opts).map_err(|e| e.to_string())?
        };
        if let Some(mgr) = world.resource_mut::<SceneManager>()
            && let Some(ctx) = mgr.context_mut(new_scene)
        {
            ctx.roots = spawned.roots.clone();
            ctx.entity_map = spawned.entity_map.clone();
            if let Some(val) = doc.resources.get(TYPE_NAME_AMBIENT_LIGHT_2D)
                && let Ok(amb) = from_scene_value::<AmbientLight2d>(val)
            {
                ctx.ambient_2d = amb;
            }
        }

        {
            let tab = self.active_tab_mut();
            tab.scene_id = new_scene;
            tab.name = scene_name;
            tab.path = Some(path.to_path_buf());
            tab.selected = spawned.roots.first().copied();
            tab.undo.clear();
            tab.focus_stack.clear();
        }
        self.sync_editor_camera_layers();
        self.sync_gizmo_selection();
        self.sync_editor_focus_state();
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

    /// Builds a flattened tree snapshot of all non-[`Transient`] entities belonging to the
    /// currently viewed scene (`edit_scene` in Edit mode, `pie_scene` in Play/Paused mode).
    #[must_use]
    pub fn hierarchy_snapshot(&self, collapsed: &HashSet<Entity>) -> Vec<HierarchyEntry> {
        let Some(app) = self.app.as_ref() else {
            return Vec::new();
        };
        let world = app.world();
        let viewed_scene = self.viewed_scene_id();
        let focus_root = self.focus_root();

        if let Some(root) = focus_root {
            if !world.is_alive(root) || world.has::<Transient>(root) {
                return Vec::new();
            }
            let mut out = Vec::new();
            let mut visited = HashSet::new();
            Self::push_hierarchy_dfs(
                world,
                root,
                0,
                None,
                Some(root),
                collapsed,
                &mut visited,
                &mut out,
            );
            return out;
        }

        let mut roots = Vec::new();
        for (idx, rec) in world.entity_records().iter().enumerate() {
            if !rec.alive {
                continue;
            }
            let entity = Entity::new(idx as u32, rec.generation);
            if world.has::<Transient>(entity) {
                continue;
            }
            if world
                .get::<SceneMember>(entity)
                .is_none_or(|m| m.scene != viewed_scene)
            {
                continue;
            }
            let has_valid_parent = world.get::<Parent>(entity).is_some_and(|p| {
                world.is_alive(p.entity())
                    && !world.has::<Transient>(p.entity())
                    && world
                        .get::<SceneMember>(p.entity())
                        .is_some_and(|m| m.scene == viewed_scene)
            });
            if !has_valid_parent {
                roots.push(entity);
            }
        }

        let mut out = Vec::new();
        let mut visited = HashSet::new();
        for root in roots {
            Self::push_hierarchy_dfs(world, root, 0, None, None, collapsed, &mut visited, &mut out);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn push_hierarchy_dfs(
        world: &World,
        entity: Entity,
        depth: usize,
        parent: Option<Entity>,
        focus_root: Option<Entity>,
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
        } else if world.has::<replicant::scene::Camera>(entity) {
            EntityKind::Camera3d
        } else if world.has::<replicant::scene::DirectionalLight>(entity)
            || world.has::<replicant::scene::PointLight>(entity)
            || world.has::<replicant::scene::SpotLight>(entity)
        {
            EntityKind::Light3d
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
            is_focus_root: focus_root == Some(entity),
            is_prefab_instance: world.has::<PrefabInstance>(entity),
        });

        if !collapsed.contains(&entity) {
            for child in children {
                Self::push_hierarchy_dfs(
                    world,
                    child,
                    depth + 1,
                    Some(entity),
                    focus_root,
                    collapsed,
                    visited,
                    out,
                );
            }
        }
    }

    /// Returns the entity's raw [`Name`] component, if present.
    #[must_use]
    pub fn entity_name_component(&self, entity: Entity) -> Option<Name> {
        self.app.as_ref()?.world().get::<Name>(entity).cloned()
    }

    /// Snapshots all dedicated 2D components and generic [`SceneValue`] components for the
    /// currently selected entity.
    /// Returns the [`AmbientLight2d`] configuration for the currently viewed scene,
    /// falling back to the global world resource or [`AmbientLight2d::default`].
    #[must_use]
    pub fn ambient_light_2d(&self) -> AmbientLight2d {
        let Some(app) = self.app.as_ref() else {
            return AmbientLight2d::default();
        };
        let world = app.world();
        let scene_id = self.viewed_scene_id();
        world
            .resource::<SceneManager>()
            .and_then(|mgr| mgr.context(scene_id))
            .map(|ctx| ctx.ambient_2d)
            .or_else(|| world.resource::<AmbientLight2d>().copied())
            .unwrap_or_default()
    }

    /// Returns the most recent per-frame 2D lighting extraction stats, if available.
    #[must_use]
    pub fn light_2d_extraction_stats(&self) -> Light2dExtractionStats {
        self.app
            .as_ref()
            .and_then(|app| app.world().resource::<Light2dExtractionStats>().copied())
            .unwrap_or_default()
    }

    /// Returns the active 2D lighting/GI debug visualization mode.
    #[must_use]
    pub fn lighting_2d_debug_view(&self) -> LightingDebugView2d {
        self.app
            .as_ref()
            .and_then(|app| app.world().resource::<Lighting2dDebugState>())
            .map_or(LightingDebugView2d::Final, |s| s.view)
    }

    /// Sets the active 2D lighting/GI debug visualization mode on the live ECS world.
    pub fn set_lighting_2d_debug_view(&mut self, view: LightingDebugView2d) {
        if let Some(app) = self.app.as_mut() {
            if let Some(dbg) = app.world_mut().resource_mut::<Lighting2dDebugState>() {
                dbg.view = view;
            } else {
                app.world_mut()
                    .insert_resource(Lighting2dDebugState { view, history_epoch: 0 });
            }
        }
    }

    /// Invalidates persistent 2D GI radiance history (called on scene switches, PIE transitions,
    /// and lighting resets so stale bounce radiance never carries across contexts).
    pub fn invalidate_lighting_2d_history(&mut self) {
        if let Some(app) = self.app.as_mut() {
            if let Some(dbg) = app.world_mut().resource_mut::<Lighting2dDebugState>() {
                dbg.invalidate_history();
            } else {
                app.world_mut().insert_resource(Lighting2dDebugState {
                    view: LightingDebugView2d::Final,
                    history_epoch: 1,
                });
            }
        }
    }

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
        let sprite_texture_path = sprite
            .as_ref()
            .and_then(|s| {
                let srv = world.resource::<AssetServer>()?;
                if let Some(ref h) = s.texture {
                    srv.path(h.id())
                } else if let Some(ref h) = s.svg {
                    srv.path(h.id())
                } else {
                    None
                }
            })
            .map(|p| p.path().as_str().to_string());
        let sprite_ppu = world
            .resource::<EditorCamera2d>()
            .map_or(32.0, EditorCamera2d::sprite_ppu);
        let sprite_resolved_size = sprite.as_ref().map(|s| {
            resolve_sprite_world_size(s, world.resource::<AssetServer>(), sprite_ppu)
        });
        let svg_2d_ref = world.get::<Svg2d>(entity);
        let svg_2d = svg_2d_ref.cloned();
        let svg_2d_asset_path = svg_2d_ref
            .and_then(|s| s.asset.as_ref())
            .and_then(|h| world.resource::<AssetServer>().and_then(|srv| srv.path(h.id())))
            .map(|p| p.path().as_str().to_string());
        let svg_diagnostics: Vec<String> = sprite
            .as_ref()
            .and_then(|s| s.svg.as_ref())
            .or_else(|| svg_2d_ref.and_then(|s| s.asset.as_ref()))
            .and_then(|h| {
                world
                    .resource::<AssetServer>()
                    .and_then(|srv| srv.get::<replicant::assets::SvgAsset>(h.id()))
            })
            .map(|asset| asset.diagnostics.iter().map(|d| format!("{d:?}")).collect())
            .unwrap_or_default();
        let svg_overrides_ref = world.get::<SvgNodeOverrides>(entity);
        let sprite_occluder_segments: Option<Vec<[Vec2; 2]>> =
            if sprite.is_some() || svg_2d_ref.is_some() {
                let mut segs = Vec::new();
                LightOccluder2d::default()
                    .with_match_sprite(true)
                    .resolve_segments_with_assets_and_overrides(
                        sprite.as_ref(),
                        svg_2d_ref,
                        svg_overrides_ref,
                        world.resource::<AssetServer>(),
                        &mut segs,
                    );
                Some(segs)
            } else {
                None
            };
        let sort_order = world.get::<SortOrder2d>(entity).copied();
        let camera_2d = world.get::<Camera2d>(entity).cloned();
        let point_light_2d = world.get::<PointLight2d>(entity).copied();
        let light_occluder_2d = world.get::<LightOccluder2d>(entity).cloned();
        let collider_2d = world.get::<Collider2d>(entity).cloned();
        let sprite_collider_resolved: Option<(
            replicant::collision_core::Shape2d,
            replicant::collision_core::Pose2d,
        )> = sprite.as_ref().map(|s| {
            let scale_xy = world
                .get::<replicant::GlobalTransform>(entity)
                .map(|gt| {
                    let m = gt.to_mat4();
                    Vec2::new(
                        m.x_axis.truncate().length().abs(),
                        m.y_axis.truncate().length().abs(),
                    )
                })
                .or_else(|| transform.map(|tf| Vec2::new(tf.scale.x.abs(), tf.scale.y.abs())))
                .unwrap_or(Vec2::ONE);
            let fit = collider_2d
                .as_ref()
                .map_or(SpriteColliderFit::Auto, |c| c.match_sprite_fit);
            Collider2d::shape_from_sprite_with_assets(
                s,
                world.resource::<AssetServer>(),
                scale_xy,
                fit,
            )
        });
        let collider_3d = world.get::<Collider3d>(entity).cloned();
        let audio_source = world.get::<AudioSource>(entity).cloned();
        let audio_listener = world.get::<AudioListener>(entity).copied();
        let svg_rig_instance = world.get::<SvgRigInstance>(entity).cloned().map(|instance| {
            let srv = world.resource::<AssetServer>();
            let rig_path = instance
                .rig
                .as_ref()
                .and_then(|h| srv.and_then(|s| s.path(h.id())))
                .map(|p| p.path().as_str().to_string());
            let rig_asset: Option<&replicant_svg_anim::SvgRigAsset> =
                if let Some(ref inline) = instance.inline_rig {
                    Some(inline)
                } else if let Some(ref h) = instance.rig {
                    srv.and_then(|s| s.get::<SvgRig>(h.id()).map(|r| &r.0))
                } else {
                    None
                };
            let rig_name = rig_asset.map(|r| r.name.clone());
            let available_skins = rig_asset
                .map(|r| r.skins.iter().map(|s| (s.id, s.name.clone())).collect())
                .unwrap_or_default();
            let available_slots = rig_asset
                .map(|r| {
                    r.slots
                        .iter()
                        .map(|sl| {
                            let variants = sl
                                .variants
                                .iter()
                                .map(|v| (v.id, v.name.clone()))
                                .collect();
                            (sl.id, sl.name.clone(), sl.default_variant, variants)
                        })
                        .collect()
                })
                .unwrap_or_default();
            let available_sockets = rig_asset
                .map(|r| r.sockets.iter().map(|s| (s.id, s.name.clone())).collect())
                .unwrap_or_default();
            let component_count = rig_asset.map_or(0, |r| r.components.len());
            let binding_diagnostics = instance
                .state
                .binding_diagnostics()
                .iter()
                .map(|d| format!("{d:?}"))
                .collect();
            InspectedSvgRig {
                instance,
                rig_path,
                rig_name,
                available_skins,
                available_slots,
                available_sockets,
                component_count,
                binding_diagnostics,
            }
        });
        let svg_animator = world.get::<SvgAnimator>(entity).cloned().map(|animator| {
            let srv = world.resource::<AssetServer>();
            let mut clips: Vec<InspectedSvgClipEntry> = Vec::new();
            for (&clip_id, handle) in &animator.clip_handles {
                let asset_path = srv
                    .and_then(|s| s.path(handle.id()))
                    .map(|p| p.path().as_str().to_string());
                let loaded = srv.and_then(|s| s.get::<SvgClip>(handle.id()).map(|c| &c.0));
                let name = loaded
                    .map(|c| c.name.clone())
                    .or_else(|| {
                        asset_path
                            .as_deref()
                            .and_then(|p| p.rsplit('/').next())
                            .map(ToString::to_string)
                    })
                    .unwrap_or_else(|| format!("Clip {}", clip_id.raw()));
                let duration = loaded.map_or(0.0, |c| c.duration);
                clips.push(InspectedSvgClipEntry {
                    clip_id,
                    asset_path,
                    name,
                    duration,
                    is_inline: false,
                });
            }
            for (&clip_id, clip) in &animator.inline_clips {
                clips.push(InspectedSvgClipEntry {
                    clip_id,
                    asset_path: None,
                    name: clip.name.clone(),
                    duration: clip.duration,
                    is_inline: true,
                });
            }
            clips.sort_by_key(|c| c.clip_id.raw());

            let graph_path = animator
                .graph
                .as_ref()
                .and_then(|h| srv.and_then(|s| s.path(h.id())))
                .map(|p| p.path().as_str().to_string());
            let graph_asset: Option<&replicant_svg_anim::SvgAnimGraph> =
                if let Some(ref g) = animator.inline_graph {
                    Some(g)
                } else if let Some(ref h) = animator.graph {
                    srv.and_then(|s| s.get::<SvgGraph>(h.id()).map(|g| &g.0))
                } else {
                    None
                };
            let graph_name = graph_asset.map(|g| g.name.clone());
            let graph_state_names = graph_asset
                .map(|g| {
                    g.layers
                        .iter()
                        .flat_map(|l| l.states.iter().map(|st| st.name.clone()))
                        .collect()
                })
                .unwrap_or_default();

            let active_pb = animator
                .graph_controller
                .as_ref()
                .and_then(|c| c.layers.first())
                .and_then(|l| l.playback)
                .or_else(|| animator.layers.first().and_then(|l| l.playback));
            let current_time = active_pb.map_or(0.0, |pb| pb.time);
            let current_duration = active_pb
                .and_then(|pb| clips.iter().find(|c| c.clip_id == pb.clip))
                .map_or(0.0, |c| c.duration);

            InspectedSvgAnimator {
                animator,
                clips,
                graph_path,
                graph_name,
                graph_state_names,
                current_time,
                current_duration,
            }
        });
        let svg_node_overrides = world.get::<SvgNodeOverrides>(entity).cloned();
        let svg_socket_attachment = world.get::<SvgSocketAttachment>(entity).copied();
        let parent_rig_sockets: Vec<(SocketId, String)> = parent
            .and_then(|p| world.get::<SvgRigInstance>(p))
            .and_then(|inst| {
                let rig_asset: Option<&replicant_svg_anim::SvgRigAsset> =
                    if let Some(ref inline) = inst.inline_rig {
                        Some(inline)
                    } else if let Some(ref h) = inst.rig {
                        world
                            .resource::<AssetServer>()
                            .and_then(|srv| srv.get::<SvgRig>(h.id()).map(|r| &r.0))
                    } else {
                        None
                    };
                rig_asset.map(|r| r.sockets.iter().map(|s| (s.id, s.name.clone())).collect())
            })
            .unwrap_or_default();
        let script_data = world.get::<ScriptData>(entity).cloned();

        let mut available_script_types = Vec::new();
        let mut script_schemas = HashMap::new();
        let mut script_component_domains = std::collections::HashMap::new();
        if let Some(script_host) = world.resource::<ScriptHost>() {
            for (_, manifest) in script_host.manifests() {
                for entry in &manifest.types {
                    available_script_types.push((
                        entry.type_name.clone(),
                        entry.kind,
                        entry.allow_multiple,
                    ));
                    script_schemas.insert(entry.type_name.clone(), entry.schema.clone());
                    if entry.kind == ScriptTypeKind::Component {
                        script_component_domains.insert(
                            entry.type_name.clone(),
                            ComponentDomain::from(entry.domain),
                        );
                    }
                }
            }
        }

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
                            | TYPE_NAME_SPRITE
                            | TYPE_NAME_CAMERA_2D
                            | TYPE_NAME_SORT_ORDER_2D
                            | TYPE_NAME_POINT_LIGHT_2D
                            | TYPE_NAME_LIGHT_OCCLUDER_2D
                            | TYPE_NAME_COLLIDER_2D
                            | TYPE_NAME_COLLIDER_3D
                            | TYPE_NAME_AUDIO_SOURCE
                            | TYPE_NAME_AUDIO_LISTENER
                            | TYPE_NAME_SVG_2D
                            | TYPE_NAME_SVG_RIG_INSTANCE
                            | TYPE_NAME_SVG_ANIMATOR
                            | TYPE_NAME_SVG_NODE_OVERRIDES
                            | TYPE_NAME_SVG_SOCKET_ATTACHMENT
                            | TYPE_NAME_SCRIPT_DATA
                    ) {
                        continue;
                    }
                    generic_components.push((type_name, value));
                }
            }
        }

        let mut addable_components = self.component_registry.available_for(world, entity);
        for (type_name, kind, _) in &available_script_types {
            if *kind != ScriptTypeKind::Component {
                continue;
            }
            if script_data
                .as_ref()
                .is_some_and(|sd| sd.components.contains_key(type_name))
            {
                continue;
            }
            if addable_components
                .iter()
                .any(|entry| entry.type_name.as_ref() == type_name.as_str())
            {
                continue;
            }
            let display_name = type_name
                .rsplit("::")
                .next()
                .unwrap_or(type_name.as_str())
                .to_owned();
            let domain = script_component_domains
                .get(type_name)
                .copied()
                .unwrap_or(ComponentDomain::Shared);
            addable_components.push(AddableComponentEntry {
                type_name: std::borrow::Cow::Owned(type_name.clone()),
                display_name: std::borrow::Cow::Owned(display_name),
                category: std::borrow::Cow::Borrowed("Script"),
                domain,
            });
        }

        let viewport_mode = self.viewport_mode();
        let is_focus_root = self.focus_root() == Some(entity);

        Some(InspectedEntity {
            entity,
            name,
            parent,
            transform,
            sprite,
            sprite_texture_path,
            sprite_resolved_size,
            svg_diagnostics,
            sprite_occluder_segments,
            sprite_collider_resolved,
            sort_order,
            camera_2d,
            point_light_2d,
            light_occluder_2d,
            collider_2d,
            collider_3d,
            audio_source,
            audio_listener,
            svg_rig_instance,
            svg_animator,
            svg_node_overrides,
            svg_2d,
            svg_2d_asset_path,
            svg_socket_attachment,
            parent_rig_sockets,
            script_data,
            available_script_types,
            script_schemas,
            generic_components,
            addable_components,
            viewport_mode,
            is_focus_root,
        })
    }

    /// Returns a reference to the editor-local [`EditorComponentRegistry`].
    #[must_use]
    pub fn component_registry(&self) -> &EditorComponentRegistry {
        &self.component_registry
    }

    /// Returns a mutable reference to the editor-local [`EditorComponentRegistry`].
    pub fn component_registry_mut(&mut self) -> &mut EditorComponentRegistry {
        &mut self.component_registry
    }

    /// Adds a registered built-in or ECS script component (by canonical `type_name`) to the
    /// currently selected entity via an undoable command.
    pub fn add_component_to_selected(&mut self, type_name: &str) -> Result<(), String> {
        let entity = self
            .selected_entity()
            .ok_or_else(|| "No entity selected".to_string())?;
        if let Some(desc) = self.component_registry.get(type_name).copied() {
            let cmd = {
                let world = self
                    .app
                    .as_ref()
                    .ok_or_else(|| "EngineHost not initialized".to_string())?
                    .world();
                if (desc.is_present)(world, entity) {
                    return Ok(());
                }
                (desc.add_default_cmd)(entity, world)
            };
            return self.execute_command(cmd);
        }

        let (is_script_component, already_present) = {
            let world = self
                .app
                .as_ref()
                .ok_or_else(|| "EngineHost not initialized".to_string())?
                .world();
            let is_comp = world.resource::<ScriptHost>().is_some_and(|host| {
                host.manifests().into_iter().any(|(_, m)| {
                    m.find(type_name)
                        .is_some_and(|entry| entry.kind == ScriptTypeKind::Component)
                })
            });
            let present = world
                .get::<ScriptData>(entity)
                .is_some_and(|sd| sd.components.contains_key(type_name));
            (is_comp, present)
        };
        if is_script_component {
            if already_present {
                return Ok(());
            }
            return self.attach_script_component_to_selected(type_name);
        }

        Err(format!("Unknown editor component `{type_name}`"))
    }

    // -------------------------------------------------------------------------
    // Asset Browser & Console / CVar Accessors
    // -------------------------------------------------------------------------

    #[must_use]
    pub fn assets_root(&self) -> Option<&Path> {
        self.assets_root.as_deref()
    }

    /// Lists all audio clip assets (`.wav`, `.ogg`, `.flac`, `.mp3`) under `assets_root`
    /// as sorted forward-slash-normalized relative paths.
    #[must_use]
    pub fn list_audio_clip_assets(&self) -> Vec<String> {
        let Some(ref root) = self.assets_root else {
            return Vec::new();
        };
        let mut out = Vec::new();
        collect_audio_clip_files(root, root, &mut out);
        out.sort();
        out
    }

    /// Converts an absolute path inside `assets_root` into a forward-slash-normalized
    /// relative VFS path string.
    #[must_use]
    pub fn asset_vfs_rel_path(&self, abs_path: &Path) -> Option<String> {
        let assets_root = self.assets_root.as_ref()?;
        let rel = abs_path
            .strip_prefix(assets_root)
            .ok()
            .map(Path::to_path_buf)
            .or_else(|| {
                let canon_root = std::fs::canonicalize(assets_root).ok()?;
                let canon_path = std::fs::canonicalize(abs_path).ok()?;
                canon_path.strip_prefix(&canon_root).ok().map(Path::to_path_buf)
            })?;
        Some(rel.to_string_lossy().replace('\\', "/"))
    }

    /// Creates a new default `.rcue.ron` sound cue file inside `assets_root / rel_dir`.
    ///
    /// Automatically appends `.rcue.ron` if missing and picks a unique numbered filename
    /// (e.g. `new_cue_2.rcue.ron`) if a file with the requested name already exists.
    pub fn create_sound_cue_file(&self, rel_dir: &Path, stem: &str) -> Result<PathBuf, String> {
        let Some(ref assets_root) = self.assets_root else {
            return Err("No project is open".to_string());
        };
        let target_dir = if rel_dir.as_os_str().is_empty() {
            assets_root.clone()
        } else {
            assets_root.join(rel_dir)
        };
        std::fs::create_dir_all(&target_dir)
            .map_err(|e| format!("Failed to create directory '{}': {e}", target_dir.display()))?;

        let raw_stem = stem.trim();
        let clean_stem = raw_stem
            .strip_suffix(".rcue.ron")
            .or_else(|| raw_stem.strip_suffix(".rcue"))
            .unwrap_or(raw_stem)
            .trim();
        let base_stem = if clean_stem.is_empty() {
            "new_cue"
        } else {
            clean_stem
        };

        let mut candidate = target_dir.join(format!("{base_stem}.rcue.ron"));
        let mut suffix = 2usize;
        while candidate.exists() {
            candidate = target_dir.join(format!("{base_stem}_{suffix}.rcue.ron"));
            suffix += 1;
        }

        let default_cue = replicant::SoundCueFile {
            clips: Vec::new(),
            selection: replicant::CueSelectionMode::RandomNoRepeat,
            volume_range: (1.0, 1.0),
            pitch_range: (1.0, 1.0),
            bus: AudioBusId::SFX,
            cooldown_secs: 0.0,
            max_polyphony: 0,
        };
        let ron_text = ron::ser::to_string_pretty(&default_cue, ron::ser::PrettyConfig::default())
            .map_err(|e| format!("Failed to serialize default SoundCue RON: {e}"))?;
        std::fs::write(&candidate, ron_text)
            .map_err(|e| format!("Failed to write '{}': {e}", candidate.display()))?;
        Ok(candidate)
    }

    /// Lists entries inside `assets_root / rel_dir`, sorted with directories first.
    #[must_use]
    pub fn list_assets_dir(&self, rel_dir: &Path) -> Vec<AssetEntry> {
        let Some(ref root) = self.assets_root else {
            return Vec::new();
        };
        list_dir_entries(root, rel_dir)
    }

    /// Lists entries inside `<project>/scripts / rel_dir`, sorted with directories first.
    #[must_use]
    pub fn list_scripts_dir(&self, rel_dir: &Path) -> Vec<AssetEntry> {
        let Some(root) = self.scripts_root() else {
            return Vec::new();
        };
        list_dir_entries(&root, rel_dir)
    }

    /// Opens a `.rscene.ron` file non-destructively:
    /// - If already open in an editor tab, switches to that tab without discarding edits.
    /// - Otherwise reuses the active tab only if it is untitled, clean, and empty, or opens a
    ///   new dedicated [`IsolationLayer`] tab.
    pub fn open_scene_in_tab(&mut self, path: &Path) -> Result<SceneId, String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot open scenes while in Play mode".to_string());
        }
        let target_canon = canonical_or_owned(path);
        if let Some(existing) = self
            .tabs
            .iter()
            .find(|t| {
                t.path
                    .as_deref()
                    .is_some_and(|p| canonical_or_owned(p) == target_canon)
            })
            .map(|t| t.scene_id)
        {
            self.switch_to_scene(existing)?;
            return Ok(existing);
        }

        let reuse_current = self.active_tab().path.is_none()
            && !self.active_tab().undo.is_dirty()
            && self.hierarchy_snapshot(&HashSet::new()).is_empty();
        if !reuse_current {
            self.add_new_scene()?;
        }
        self.open_scene_from_path(path)?;
        Ok(self.edit_scene_id())
    }

    /// Discovers all `.rscene.ron` scene files under `assets_root` and loads every scene not
    /// already open into its own dedicated [`IsolationLayer`] tab, preserving all currently
    /// open scenes. Returns the number of newly opened scenes.
    pub fn open_all_scenes(&mut self) -> Result<usize, String> {
        if !self.editor_mode().is_edit() {
            return Err("Cannot open scenes while in Play mode".to_string());
        }
        let Some(assets_root) = self.assets_root.clone() else {
            return Err("No project is open".to_string());
        };
        let mut scene_files = Vec::new();
        collect_scene_files(&assets_root, &mut scene_files);
        scene_files.sort();

        if scene_files.is_empty() {
            self.last_status = Some(format!(
                "No .rscene.ron scenes found in {}",
                assets_root.display()
            ));
            return Ok(0);
        }

        let mut opened = 0usize;
        let mut first_err: Option<String> = None;
        for file in scene_files {
            let canon = canonical_or_owned(&file);
            let already_open = self.tabs.iter().any(|t| {
                t.path
                    .as_deref()
                    .is_some_and(|p| canonical_or_owned(p) == canon)
            });
            if already_open {
                continue;
            }
            match self.open_scene_in_tab(&file) {
                Ok(_) => opened += 1,
                Err(err) => {
                    log::error!("Failed to open scene {}: {err}", file.display());
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }

        if opened > 0 {
            self.last_status = Some(format!(
                "Loaded {opened} scene(s) ({} total open)",
                self.tabs.len()
            ));
            Ok(opened)
        } else if let Some(err) = first_err {
            Err(err)
        } else {
            self.last_status = Some(format!(
                "All {} scene(s) already open",
                self.tabs.len()
            ));
            Ok(0)
        }
    }

    /// Opens a `.rscene.ron` file located under `assets_root`.
    ///
    /// If already open in an editor tab, focuses that tab; otherwise opens it in a new
    /// isolated scene tab (or reuses the active tab if it is untitled, clean, and empty).
    pub fn open_asset_scene(&mut self, rel_path: &Path) -> Result<(), String> {
        let assets_root = self
            .assets_root
            .as_ref()
            .ok_or_else(|| "No project is open".to_string())?;
        let abs = assets_root.join(rel_path);
        self.open_scene_in_tab(&abs).map(|_| ())
    }

    /// Spawns a textured 2D [`Sprite`] entity backed by `AssetServer::load_str::<TextureAsset>`.
    pub fn spawn_sprite_from_asset(&mut self, rel_path: &Path) -> Result<Option<Entity>, String> {
        let edit_scene = self.edit_scene_id();
        let Some(app) = self.app.as_mut() else {
            return Err("EngineHost is shut down".to_string());
        };
        let vfs_str = rel_path.to_string_lossy().replace('\\', "/");
        let handle = app
            .world_mut()
            .resource_mut::<AssetServer>()
            .ok_or_else(|| "AssetServer missing".to_string())?
            .load_str::<TextureAsset>(&vfs_str)
            .map_err(|e| e.to_string())?;

        let label = rel_path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "TextureSprite".to_string());

        let world = app.world_mut();
        let entity = spawn_spatial(world, Transform::IDENTITY);
        let _ = world.add_component(entity, Name::new(label));
        let _ = world.add_component(entity, Sprite::from_texture(handle));
        let _ = world.add_component(entity, SortOrder2d::new(SortingLayer::default(), 0));
        if let Some(mut mgr) = world.remove_resource::<SceneManager>() {
            let _ = mgr.register_entity(world, entity, edit_scene);
            world.insert_resource(mgr);
        }

        self.active_tab_mut().selected = Some(entity);
        self.sync_gizmo_selection();
        self.last_status = Some(format!("Spawned sprite from {vfs_str}"));
        Ok(Some(entity))
    }

    /// Spawns a real-time vector 2D [`Sprite`] entity backed by
    /// `AssetServer::load_str::<replicant::assets::SvgAsset>`.
    pub fn spawn_svg_from_asset(&mut self, rel_path: &Path) -> Result<Option<Entity>, String> {
        let edit_scene = self.edit_scene_id();
        let Some(app) = self.app.as_mut() else {
            return Err("EngineHost is shut down".to_string());
        };
        let vfs_str = rel_path.to_string_lossy().replace('\\', "/");
        let handle = app
            .world_mut()
            .resource_mut::<AssetServer>()
            .ok_or_else(|| "AssetServer missing".to_string())?
            .load_str::<replicant::assets::SvgAsset>(&vfs_str)
            .map_err(|e| e.to_string())?;

        let label = rel_path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "SvgSprite".to_string());

        let world = app.world_mut();
        let entity = spawn_spatial(world, Transform::IDENTITY);
        let _ = world.add_component(entity, Name::new(label));
        let _ = world.add_component(entity, Sprite::from_svg(handle));
        let _ = world.add_component(entity, SortOrder2d::new(SortingLayer::default(), 0));
        if let Some(mut mgr) = world.remove_resource::<SceneManager>() {
            let _ = mgr.register_entity(world, entity, edit_scene);
            world.insert_resource(mgr);
        }

        self.active_tab_mut().selected = Some(entity);
        self.sync_gizmo_selection();
        self.last_status = Some(format!("Spawned SVG sprite from {vfs_str}"));
        Ok(Some(entity))
    }

    /// Spawns a spatial entity with an [`AudioSource`] bound to the given VFS-relative
    /// audio clip (`.wav`, `.ogg`, `.flac`, `.mp3`) or sound cue (`.rcue.ron`, `.rcue`).
    pub fn spawn_audio_source_from_asset(
        &mut self,
        rel_path: &Path,
    ) -> Result<Option<Entity>, String> {
        let edit_scene = self.edit_scene_id();
        let Some(app) = self.app.as_mut() else {
            return Err("EngineHost is shut down".to_string());
        };
        let vfs_str = rel_path.to_string_lossy().replace('\\', "/");
        let label = rel_path
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|n| {
                let lower = n.to_ascii_lowercase();
                if lower.ends_with(".rcue.ron") {
                    Some(n[..n.len() - ".rcue.ron".len()].to_string())
                } else if lower.ends_with(".rcue") {
                    Some(n[..n.len() - ".rcue".len()].to_string())
                } else {
                    None
                }
            })
            .filter(|s| !s.is_empty())
            .or_else(|| {
                rel_path
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
            })
            .unwrap_or_else(|| "AudioSource".to_string());

        let world = app.world_mut();
        let entity = spawn_spatial(world, Transform::IDENTITY);
        let _ = world.add_component(entity, Name::new(label));
        let _ = world.add_component(entity, AudioSource::new(vfs_str.clone()));
        if let Some(mut mgr) = world.remove_resource::<SceneManager>() {
            let _ = mgr.register_entity(world, entity, edit_scene);
            world.insert_resource(mgr);
        }

        self.active_tab_mut().selected = Some(entity);
        self.sync_gizmo_selection();
        self.last_status = Some(format!("Spawned AudioSource from {vfs_str}"));
        Ok(Some(entity))
    }

    /// Assigns an audio asset path to the currently selected entity's [`AudioSource`]
    /// component (adding the component if not yet present) via Undo/Redo.
    pub fn assign_audio_source_to_selected(&mut self, rel_path: &Path) -> Result<Entity, String> {
        let Some(entity) = self.active_tab().selected else {
            return Err("No entity selected".to_string());
        };
        let vfs_str = rel_path.to_string_lossy().replace('\\', "/");
        let prev = {
            let Some(app) = self.app.as_ref() else {
                return Err("EngineHost is shut down".to_string());
            };
            app.world().get::<AudioSource>(entity).cloned()
        };
        let mut next = prev.clone().unwrap_or_default();
        next.path = vfs_str.clone();
        self.execute_command(Box::new(
            SetComponentCommand::<AudioSource>::new(entity, prev, Some(next))
                .with_label("Assign AudioSource Path"),
        ))?;
        self.last_status = Some(format!("Assigned audio '{vfs_str}' to selected entity"));
        Ok(entity)
    }

    /// Lists all SVG assets (`.svg`) under the active `assets_root` as sorted VFS-relative
    /// paths using forward slashes (e.g. `"icons/hero.svg"`).
    #[must_use]
    pub fn list_svg_assets(&self) -> Vec<String> {
        let Some(root) = self.assets_root.as_deref() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        collect_svg_files(root, root, &mut out);
        out.sort();
        out
    }

    /// Lists all SVG rig assets (`.svgrig.ron`, `.svgrig.postcard`) under `assets_root`.
    #[must_use]
    pub fn list_svg_rig_assets(&self) -> Vec<String> {
        self.list_assets_with_suffixes(&[".svgrig.ron", ".svgrig.postcard"])
    }

    /// Monotonically increasing epoch bumped whenever the active project changes.
    #[must_use]
    pub fn project_epoch(&self) -> u64 {
        self.project_epoch
    }

    /// Returns the VFS-relative `.svg` asset path bound to `entity` (via `Svg2d` or `Sprite`),
    /// if any.
    #[must_use]
    pub fn entity_svg_path(&self, entity: Entity) -> Option<String> {
        let app = self.app.as_ref()?;
        let world = app.world();
        let srv = world.resource::<AssetServer>()?;
        let svg_handle = world
            .get::<Svg2d>(entity)
            .and_then(|s| s.asset.as_ref())
            .or_else(|| world.get::<Sprite>(entity).and_then(|sp| sp.svg.as_ref()))?;
        srv.path(svg_handle.id())
            .and_then(|p| normalize_vfs_rel_path(p.path().as_str()))
    }

    /// Reads the `primary_svg` field from a `.svgrig.ron` or `.svgrig.postcard` file on disk.
    /// Returns `None` if the file cannot be read/parsed or `primary_svg` is empty.
    fn read_rig_primary_svg(&self, rel_path: &str) -> Option<String> {
        let root = self.assets_root.as_deref()?;
        let full_path = root.join(rel_path);
        if rel_path.to_ascii_lowercase().ends_with(".svgrig.postcard") {
            let bytes = std::fs::read(&full_path).ok()?;
            replicant_svg_anim::decode_compiled_rig(&bytes)
                .ok()
                .and_then(|r| normalize_vfs_rel_path(&r.rig.primary_svg))
        } else {
            let text = std::fs::read_to_string(&full_path).ok()?;
            replicant_svg_anim::SvgRigAsset::from_ron_str(&text)
                .ok()
                .and_then(|r| normalize_vfs_rel_path(&r.primary_svg))
        }
    }

    /// Lists all SVG rig assets annotated with compatibility against `entity`'s SVG artwork.
    /// Exact `primary_svg` path matches are sorted first, followed by bare-filename / stem
    /// compatible matches, then incompatible rigs.
    #[must_use]
    pub fn list_svg_rig_candidates(&self, entity: Entity) -> Vec<SvgRigCandidate> {
        let entity_svg = self.entity_svg_path(entity);
        let entity_lower = entity_svg.as_deref().map(str::to_ascii_lowercase);
        let entity_svg_name = entity_svg
            .as_deref()
            .and_then(|p| std::path::Path::new(p).file_name())
            .map(|s| s.to_string_lossy().to_ascii_lowercase());
        let entity_stem = entity_svg
            .as_deref()
            .and_then(|p| std::path::Path::new(p).file_stem())
            .map(|s| s.to_string_lossy().to_ascii_lowercase());

        // Rank: 0 = exact primary_svg match, 1 = compatible (bare filename, stem, or no entity SVG),
        // 2 = incompatible.
        let mut ranked: Vec<(u8, SvgRigCandidate)> = self
            .list_svg_rig_assets()
            .into_iter()
            .map(|path| {
                let primary_svg = self.read_rig_primary_svg(&path);
                let rank: u8 = match entity_lower.as_deref() {
                    None => 1,
                    Some(ent_lower) => {
                        if let Some(ref rig_svg) = primary_svg {
                            let rig_lower = rig_svg.to_ascii_lowercase();
                            if rig_lower == ent_lower {
                                0
                            } else if !rig_lower.contains('/') || !ent_lower.contains('/') {
                                let rig_name = std::path::Path::new(&rig_lower)
                                    .file_name()
                                    .map(|s| s.to_string_lossy().into_owned());
                                if rig_name.is_some() && rig_name == entity_svg_name {
                                    1
                                } else {
                                    2
                                }
                            } else {
                                2
                            }
                        } else {
                            let rig_stem = strip_svg_rig_suffix(&path)
                                .and_then(|p| std::path::Path::new(p).file_stem())
                                .map(|s| s.to_string_lossy().to_ascii_lowercase());
                            if rig_stem.is_some() && rig_stem == entity_stem {
                                1
                            } else {
                                2
                            }
                        }
                    }
                };
                (
                    rank,
                    SvgRigCandidate {
                        path,
                        primary_svg,
                        compatible: rank < 2,
                    },
                )
            })
            .collect();

        ranked.sort_by(|(ra, a), (rb, b)| ra.cmp(rb).then_with(|| a.path.cmp(&b.path)));
        ranked.into_iter().map(|(_, c)| c).collect()
    }

    /// Finds the best matching `.svgrig.ron` / `.svgrig.postcard` path for `entity`'s SVG artwork.
    #[must_use]
    pub fn find_matching_svg_rig(&self, entity: Entity) -> Option<String> {
        let _entity_svg = self.entity_svg_path(entity)?;
        self.list_svg_rig_candidates(entity)
            .into_iter()
            .find(|c| c.compatible)
            .map(|c| c.path)
    }

    /// Automatically assigns a matching SVG rig to `entity` if one is found.
    pub fn auto_assign_svg_rig(&mut self, entity: Entity) -> Result<Option<String>, String> {
        let Some(path) = self.find_matching_svg_rig(entity) else {
            return Ok(None);
        };
        self.set_svg_rig_asset(entity, Some(&path))?;
        Ok(Some(path))
    }

    /// Lists all SVG animation clip assets (`.svganim.ron`, `.svganim.postcard`) under `assets_root`.
    #[must_use]
    pub fn list_svg_clip_assets(&self) -> Vec<String> {
        self.list_assets_with_suffixes(&[".svganim.ron", ".svganim.postcard"])
    }

    /// Lists all SVG animation graph assets (`.svggraph.ron`, `.svggraph.postcard`) under `assets_root`.
    #[must_use]
    pub fn list_svg_graph_assets(&self) -> Vec<String> {
        self.list_assets_with_suffixes(&[".svggraph.ron", ".svggraph.postcard"])
    }

    fn list_assets_with_suffixes(&self, suffixes: &[&str]) -> Vec<String> {
        let Some(root) = self.assets_root.as_deref() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        collect_files_with_suffixes(root, root, suffixes, &mut out);
        out.sort();
        out
    }

    /// Copies external asset files (e.g., `.svg`, `.png`, `.jpg`) into the project's
    /// `assets/<target_rel_dir>` directory and returns the list of imported VFS-relative paths.
    pub fn import_asset_files(
        &mut self,
        src_paths: &[PathBuf],
        target_rel_dir: &Path,
    ) -> Result<Vec<PathBuf>, String> {
        let assets_root = self
            .assets_root
            .as_ref()
            .ok_or_else(|| "No project is open".to_string())?;
        let dst_dir = if target_rel_dir.as_os_str().is_empty() {
            assets_root.clone()
        } else {
            assets_root.join(target_rel_dir)
        };
        std::fs::create_dir_all(&dst_dir)
            .map_err(|e| format!("failed to create destination dir: {e}"))?;

        let mut imported = Vec::new();
        for src in src_paths {
            if !src.is_file() {
                continue;
            }
            let Some(file_name) = src.file_name() else {
                continue;
            };
            let dst = dst_dir.join(file_name);
            if canonical_or_owned(src) != canonical_or_owned(&dst) {
                std::fs::copy(src, &dst).map_err(|e| {
                    format!("failed to import '{}' -> '{}': {e}", src.display(), dst.display())
                })?;
            }
            let rel = if target_rel_dir.as_os_str().is_empty() {
                PathBuf::from(file_name)
            } else {
                target_rel_dir.join(file_name)
            };
            imported.push(rel);
        }

        if !imported.is_empty() {
            self.last_status = Some(format!("Imported {} asset file(s)", imported.len()));
        }
        Ok(imported)
    }

    /// Lists all texture assets (`.png`, `.jpg`, `.jpeg`, `.ktx2`) under the active `assets_root`
    /// as sorted VFS-relative paths using forward slashes (e.g. `"sprites/knight.png"`).
    #[must_use]
    pub fn list_texture_assets(&self) -> Vec<String> {
        let Some(root) = self.assets_root.as_deref() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        collect_texture_files(root, root, &mut out);
        out.sort();
        out
    }

    /// Lists all sprite-assignable assets (both raster textures and `.svg` vector files) under
    /// the active `assets_root` as sorted VFS-relative paths.
    #[must_use]
    pub fn list_sprite_assets(&self) -> Vec<String> {
        let mut out = self.list_texture_assets();
        out.extend(self.list_svg_assets());
        out.sort();
        out
    }

    /// Lists all audio assets (`.wav`, `.ogg`, `.flac`, `.mp3`, etc.) under the active
    /// `assets_root` as sorted VFS-relative paths using forward slashes.
    #[must_use]
    pub fn list_audio_assets(&self) -> Vec<String> {
        let Some(root) = self.assets_root.as_deref() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        collect_audio_files(root, root, &mut out);
        out.sort();
        out
    }

    /// Assigns or clears the [`TextureAsset`] or [`replicant::assets::SvgAsset`] on an existing
    /// 2D [`Sprite`] entity via an undoable command. Passing `None` reverts the sprite to a
    /// solid-color quad/shape.
    pub fn set_sprite_texture(
        &mut self,
        entity: Entity,
        rel_path: Option<&str>,
    ) -> Result<(), String> {
        let (old_sprite, next_sprite, status) = {
            let Some(app) = self.app.as_mut() else {
                return Err("EngineHost is shut down".to_string());
            };
            let old_sprite = app
                .world()
                .get::<Sprite>(entity)
                .cloned()
                .ok_or_else(|| "Entity does not have a Sprite component".to_string())?;
            let mut next_sprite = old_sprite.clone();
            let status = if let Some(raw_path) = rel_path {
                let vfs_str = raw_path.replace('\\', "/");
                if vfs_str.to_ascii_lowercase().ends_with(".svg") {
                    let handle = app
                        .world_mut()
                        .resource_mut::<AssetServer>()
                        .ok_or_else(|| "AssetServer missing".to_string())?
                        .load_str::<replicant::assets::SvgAsset>(&vfs_str)
                        .map_err(|e| e.to_string())?;
                    next_sprite.svg = Some(handle);
                    next_sprite.texture = None;
                    next_sprite.bindless_texture = None;
                    next_sprite.atlas = None;
                    next_sprite.region = None;
                    next_sprite.uv_rect = None;
                    next_sprite.custom_size = None;
                    if next_sprite.blend == replicant::BlendMode2d::Alpha {
                        next_sprite.blend = replicant::BlendMode2d::Premultiplied;
                    }
                    format!("Assigned SVG {vfs_str}")
                } else {
                    let handle = app
                        .world_mut()
                        .resource_mut::<AssetServer>()
                        .ok_or_else(|| "AssetServer missing".to_string())?
                        .load_str::<TextureAsset>(&vfs_str)
                        .map_err(|e| e.to_string())?;
                    next_sprite.texture = Some(handle);
                    next_sprite.svg = None;
                    next_sprite.bindless_texture = None;
                    next_sprite.atlas = None;
                    next_sprite.region = None;
                    next_sprite.uv_rect = None;
                    format!("Assigned texture {vfs_str}")
                }
            } else {
                next_sprite.texture = None;
                next_sprite.svg = None;
                next_sprite.bindless_texture = None;
                "Cleared sprite asset".to_string()
            };
            (old_sprite, next_sprite, status)
        };

        self.execute_command(Box::new(SetComponentCommand::<Sprite>::new(
            entity,
            Some(old_sprite),
            Some(next_sprite),
        )))?;
        self.last_status = Some(status);
        Ok(())
    }

    /// Assigns (or clears) a `.svgrig.ron` / `.svgrig.postcard` rig asset on `entity`'s
    /// [`SvgRigInstance`] component via an undoable command.
    pub fn set_svg_rig_asset(&mut self, entity: Entity, rel_path: Option<&str>) -> Result<(), String> {
        let (old_inst, next_inst, status) = {
            let app = self
                .app
                .as_mut()
                .ok_or_else(|| "EngineHost not initialized".to_string())?;
            let old_inst = app
                .world()
                .get::<SvgRigInstance>(entity)
                .cloned()
                .ok_or_else(|| "Entity does not have an SvgRigInstance component".to_string())?;
            let mut next_inst = old_inst.clone();
            let status = if let Some(raw_path) = rel_path {
                let vfs_str = raw_path.replace('\\', "/");
                let handle = app
                    .world_mut()
                    .resource_mut::<AssetServer>()
                    .ok_or_else(|| "AssetServer missing".to_string())?
                    .load_str::<SvgRig>(&vfs_str)
                    .map_err(|e| e.to_string())?;
                next_inst.rig = Some(handle);
                next_inst.inline_rig = None;
                next_inst.reset_initialization();
                format!("Assigned SVG rig {vfs_str}")
            } else {
                next_inst.rig = None;
                next_inst.inline_rig = None;
                next_inst.reset_initialization();
                "Cleared SVG rig asset".to_string()
            };
            (old_inst, next_inst, status)
        };
        self.execute_command(Box::new(
            SetComponentCommand::<SvgRigInstance>::new(entity, Some(old_inst), Some(next_inst))
                .with_label("Set SVG Rig Asset"),
        ))?;
        self.last_status = Some(status);
        Ok(())
    }

    /// Sets the default skin on `entity`'s [`SvgRigInstance`] via an undoable command.
    pub fn set_svg_rig_default_skin(
        &mut self,
        entity: Entity,
        skin: Option<SkinId>,
    ) -> Result<(), String> {
        let (old_inst, mut next_inst) = {
            let app = self
                .app
                .as_ref()
                .ok_or_else(|| "EngineHost not initialized".to_string())?;
            let old_inst = app
                .world()
                .get::<SvgRigInstance>(entity)
                .cloned()
                .ok_or_else(|| "Entity does not have an SvgRigInstance component".to_string())?;
            let next_inst = old_inst.clone();
            (old_inst, next_inst)
        };
        next_inst.default_skin = skin;
        next_inst.reset_initialization();
        self.execute_command(Box::new(
            SetComponentCommand::<SvgRigInstance>::new(entity, Some(old_inst), Some(next_inst))
                .with_label("Set SVG Default Skin"),
        ))?;
        Ok(())
    }

    /// Sets or clears a default slot variant override on `entity`'s [`SvgRigInstance`].
    ///
    /// - `None` clears the override (falls back to skin/rig default).
    /// - `Some(None)` hides the slot by default.
    /// - `Some(Some(vid))` activates variant `vid` by default.
    pub fn set_svg_rig_default_slot(
        &mut self,
        entity: Entity,
        slot_id: SlotId,
        selection: Option<Option<VariantId>>,
    ) -> Result<(), String> {
        let (old_inst, mut next_inst) = {
            let app = self
                .app
                .as_ref()
                .ok_or_else(|| "EngineHost not initialized".to_string())?;
            let old_inst = app
                .world()
                .get::<SvgRigInstance>(entity)
                .cloned()
                .ok_or_else(|| "Entity does not have an SvgRigInstance component".to_string())?;
            let next_inst = old_inst.clone();
            (old_inst, next_inst)
        };
        next_inst
            .default_slot_overrides
            .retain(|(sid, _)| *sid != slot_id);
        if let Some(variant) = selection {
            next_inst.default_slot_overrides.push((slot_id, variant));
        }
        next_inst.reset_initialization();
        self.execute_command(Box::new(
            SetComponentCommand::<SvgRigInstance>::new(entity, Some(old_inst), Some(next_inst))
                .with_label("Set SVG Default Slot"),
        ))?;
        Ok(())
    }

    /// Registers a `.svganim.ron` / `.svganim.postcard` clip on `entity`'s [`SvgAnimator`].
    pub fn add_svg_animator_clip(&mut self, entity: Entity, rel_path: &str) -> Result<(), String> {
        let (old_anim, next_anim, status) = {
            let app = self
                .app
                .as_mut()
                .ok_or_else(|| "EngineHost not initialized".to_string())?;
            let old_anim = app
                .world()
                .get::<SvgAnimator>(entity)
                .cloned()
                .ok_or_else(|| "Entity does not have an SvgAnimator component".to_string())?;
            let vfs_str = rel_path.replace('\\', "/");
            let handle = app
                .world_mut()
                .resource_mut::<AssetServer>()
                .ok_or_else(|| "AssetServer missing".to_string())?
                .load_str::<SvgClip>(&vfs_str)
                .map_err(|e| e.to_string())?;

            // If the clip is already cached, use its authored ClipId; otherwise pick next free id.
            let loaded_id = app
                .world()
                .resource::<AssetServer>()
                .and_then(|s| s.get::<SvgClip>(handle.id()))
                .map(|c| c.0.id);
            let mut next_anim = old_anim.clone();
            let clip_id = loaded_id.unwrap_or_else(|| {
                let mut candidate = 1u32;
                while next_anim.clip_handles.contains_key(&ClipId::new(candidate))
                    || next_anim.inline_clips.contains_key(&ClipId::new(candidate))
                {
                    candidate = candidate.saturating_add(1);
                }
                ClipId::new(candidate)
            });
            next_anim.register_clip_handle(clip_id, handle);
            if next_anim
                .layers
                .first()
                .is_some_and(|l| l.playback.is_none())
            {
                next_anim.play(clip_id, true);
            }
            let status = format!("Added SVG clip {vfs_str} (id {})", clip_id.raw());
            (old_anim, next_anim, status)
        };
        self.execute_command(Box::new(
            SetComponentCommand::<SvgAnimator>::new(entity, Some(old_anim), Some(next_anim))
                .with_label("Add SVG Clip"),
        ))?;
        self.last_status = Some(status);
        Ok(())
    }

    /// Removes a registered clip from `entity`'s [`SvgAnimator`].
    pub fn remove_svg_animator_clip(
        &mut self,
        entity: Entity,
        clip_id: ClipId,
    ) -> Result<(), String> {
        let (old_anim, mut next_anim) = {
            let app = self
                .app
                .as_ref()
                .ok_or_else(|| "EngineHost not initialized".to_string())?;
            let old_anim = app
                .world()
                .get::<SvgAnimator>(entity)
                .cloned()
                .ok_or_else(|| "Entity does not have an SvgAnimator component".to_string())?;
            let next_anim = old_anim.clone();
            (old_anim, next_anim)
        };
        next_anim.clip_handles.remove(&clip_id);
        next_anim.inline_clips.remove(&clip_id);
        for layer in &mut next_anim.layers {
            if layer.playback.is_some_and(|pb| pb.clip == clip_id) {
                layer.playback = None;
                layer.transition = None;
            }
        }
        self.execute_command(Box::new(
            SetComponentCommand::<SvgAnimator>::new(entity, Some(old_anim), Some(next_anim))
                .with_label("Remove SVG Clip"),
        ))?;
        Ok(())
    }

    /// Assigns (or clears) a `.svggraph.ron` / `.svggraph.postcard` state-machine graph on
    /// `entity`'s [`SvgAnimator`].
    pub fn set_svg_animator_graph(
        &mut self,
        entity: Entity,
        rel_path: Option<&str>,
    ) -> Result<(), String> {
        let (old_anim, next_anim, status) = {
            let app = self
                .app
                .as_mut()
                .ok_or_else(|| "EngineHost not initialized".to_string())?;
            let old_anim = app
                .world()
                .get::<SvgAnimator>(entity)
                .cloned()
                .ok_or_else(|| "Entity does not have an SvgAnimator component".to_string())?;
            let mut next_anim = old_anim.clone();
            let status = if let Some(raw_path) = rel_path {
                let vfs_str = raw_path.replace('\\', "/");
                let handle = app
                    .world_mut()
                    .resource_mut::<AssetServer>()
                    .ok_or_else(|| "AssetServer missing".to_string())?
                    .load_str::<SvgGraph>(&vfs_str)
                    .map_err(|e| e.to_string())?;
                next_anim.set_graph(Some(handle));
                next_anim.set_inline_graph(None);
                format!("Assigned SVG graph {vfs_str}")
            } else {
                next_anim.set_graph(None);
                next_anim.set_inline_graph(None);
                "Cleared SVG graph".to_string()
            };
            (old_anim, next_anim, status)
        };
        self.execute_command(Box::new(
            SetComponentCommand::<SvgAnimator>::new(entity, Some(old_anim), Some(next_anim))
                .with_label("Set SVG Graph"),
        ))?;
        self.last_status = Some(status);
        Ok(())
    }

    /// Updates initial playback settings (base clip, looping, speed, paused) on `entity`'s
    /// [`SvgAnimator`] via an undoable command.
    pub fn set_svg_animator_playback(
        &mut self,
        entity: Entity,
        clip: Option<ClipId>,
        looping: bool,
        speed: f32,
        paused: bool,
    ) -> Result<(), String> {
        let (old_anim, mut next_anim) = {
            let app = self
                .app
                .as_ref()
                .ok_or_else(|| "EngineHost not initialized".to_string())?;
            let old_anim = app
                .world()
                .get::<SvgAnimator>(entity)
                .cloned()
                .ok_or_else(|| "Entity does not have an SvgAnimator component".to_string())?;
            let next_anim = old_anim.clone();
            (old_anim, next_anim)
        };
        if let Some(cid) = clip {
            next_anim.play(cid, looping);
        } else if let Some(base) = next_anim.layers.first_mut() {
            base.playback = None;
            base.transition = None;
        }
        next_anim.speed = speed.max(0.0);
        next_anim.paused = paused;
        self.execute_command(Box::new(
            SetComponentCommand::<SvgAnimator>::new(entity, Some(old_anim), Some(next_anim))
                .with_label("Set SVG Animator Playback"),
        ))?;
        Ok(())
    }

    /// Toggles inline playback preview in Edit mode (non-undoable transient preview flag).
    pub fn set_svg_animator_preview_playing(&mut self, entity: Entity, playing: bool) {
        if let Some(app) = self.app.as_mut()
            && let Some(anim) = app.world_mut().get_mut::<SvgAnimator>(entity)
        {
            anim.preview_playing = playing;
        }
    }

    /// Resets inline playback preview time to 0.0 on `entity`.
    pub fn reset_svg_animator_preview(&mut self, entity: Entity) {
        if let Some(app) = self.app.as_mut()
            && let Some(anim) = app.world_mut().get_mut::<SvgAnimator>(entity)
        {
            anim.reset_playback();
        }
    }

    /// Scrubs inline playback preview to `time` seconds on `entity`.
    pub fn scrub_svg_animator_preview(&mut self, entity: Entity, time: f32) {
        if let Some(app) = self.app.as_mut()
            && let Some(anim) = app.world_mut().get_mut::<SvgAnimator>(entity)
        {
            anim.seek_base_layer(time);
        }
    }

    /// Assigns or clears the `.svg` asset handle on `entity`'s standalone [`Svg2d`] component.
    pub fn set_svg_2d_asset(
        &mut self,
        entity: Entity,
        rel_path: Option<&str>,
    ) -> Result<(), String> {
        let (old_svg, next_svg, status) = {
            let app = self
                .app
                .as_mut()
                .ok_or_else(|| "EngineHost not initialized".to_string())?;
            let old_svg = app
                .world()
                .get::<Svg2d>(entity)
                .cloned()
                .ok_or_else(|| "Entity does not have an Svg2d component".to_string())?;
            let mut next_svg = old_svg.clone();
            let status = if let Some(rel) = rel_path {
                let norm = rel.replace('\\', "/");
                let handle = app
                    .world_mut()
                    .resource_mut::<AssetServer>()
                    .ok_or_else(|| "AssetServer resource missing".to_string())?
                    .load_str::<replicant::assets::SvgAsset>(&norm)
                    .map_err(|e| format!("Failed to load SVG '{norm}': {e}"))?;
                next_svg.asset = Some(handle);
                format!("Assigned Svg2d asset '{norm}'")
            } else {
                next_svg.asset = None;
                "Cleared Svg2d asset".to_string()
            };
            (old_svg, next_svg, status)
        };
        self.execute_command(Box::new(
            SetComponentCommand::<Svg2d>::new(entity, Some(old_svg), Some(next_svg))
                .with_label("Set Svg2d Asset"),
        ))?;
        self.last_status = Some(status);
        Ok(())
    }

    /// Spawns a child entity parented to `parent` with an [`SvgSocketAttachment`] bound to
    /// `socket_id`, plus either a [`Collider2d`] (via [`spawn_svg_socket_collider`]) or a
    /// [`LightOccluder2d`]. Selects the newly spawned child entity.
    pub fn spawn_socket_attachment_child(
        &mut self,
        parent: Entity,
        socket_id: SocketId,
        socket_name: &str,
        kind: SocketAttachmentSpawnKind,
    ) -> Result<Entity, String> {
        let app = self
            .app
            .as_mut()
            .ok_or_else(|| "EngineHost not initialized".to_string())?;
        let world = app.world_mut();
        let parent_member = world.get::<SceneMember>(parent).copied();
        let attachment = SvgSocketAttachment::new(socket_id);
        let (child, label) = match kind {
            SocketAttachmentSpawnKind::Collider => {
                let col = Collider2d::new(replicant::collision_core::Shape2d::box_half_extents(
                    Vec2::splat(0.25),
                ));
                let e = spawn_svg_socket_collider(world, parent, attachment, col)
                    .map_err(|e| format!("Failed to spawn socket collider: {e}"))?;
                (e, format!("{socket_name} Collider"))
            }
            SocketAttachmentSpawnKind::Occluder => {
                let e = spawn_spatial(world, Transform::IDENTITY);
                set_parent(world, e, parent)
                    .map_err(|e| format!("Failed to parent socket occluder: {e}"))?;
                world
                    .add_component(e, attachment)
                    .map_err(|e| format!("Failed to attach SvgSocketAttachment: {e}"))?;
                world
                    .add_component(e, LightOccluder2d::rect(Vec2::splat(0.5)))
                    .map_err(|e| format!("Failed to attach LightOccluder2d: {e}"))?;
                (e, format!("{socket_name} Occluder"))
            }
        };
        let _ = world.add_component(child, Name::new(label.clone()));
        if let Some(member) = parent_member {
            let _ = world.add_component(child, member);
        }
        self.select_entity(Some(child));
        self.ui_dirty = true;
        self.last_status = Some(format!("Spawned socket attachment '{label}'"));
        Ok(child)
    }

    /// Clears all runtime entries on `entity`'s [`SvgNodeOverrides`] via an undoable command.
    pub fn clear_svg_node_overrides(&mut self, entity: Entity) -> Result<(), String> {
        let old_ovs = {
            let app = self
                .app
                .as_ref()
                .ok_or_else(|| "EngineHost not initialized".to_string())?;
            app.world()
                .get::<SvgNodeOverrides>(entity)
                .cloned()
                .ok_or_else(|| "Entity does not have an SvgNodeOverrides component".to_string())?
        };
        self.execute_command(Box::new(
            SetComponentCommand::<SvgNodeOverrides>::new(
                entity,
                Some(old_ovs),
                Some(SvgNodeOverrides::new()),
            )
            .with_label("Clear SVG Node Overrides"),
        ))?;
        Ok(())
    }

    /// Returns the most recent `limit` console scrollback lines.
    #[must_use]
    pub fn console_lines(&self, limit: usize) -> Vec<ConsoleLine> {
        let Some(app) = self.app.as_ref() else {
            return Vec::new();
        };
        let Some(con) = app.world().resource::<Console>() else {
            return Vec::new();
        };
        let sb = con.scrollback();
        let skip = sb.len().saturating_sub(limit);
        sb.iter().skip(skip).cloned().collect()
    }

    /// Clears the debug console scrollback buffer.
    pub fn clear_console(&mut self) {
        if let Some(app) = self.app.as_mut()
            && let Some(con) = app.world_mut().resource_mut::<Console>()
        {
            con.clear_scrollback();
        }
    }

    /// Executes a debug console command line against the live ECS `World` and appends
    /// the command + output into `Console`.
    pub fn run_console_command(&mut self, line: &str) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }
        let Some(app) = self.app.as_mut() else {
            return;
        };
        let world = app.world_mut();
        if let Some(con) = world.resource_mut::<Console>() {
            con.push_line(ConsoleLevel::Command, format!("> {trimmed}"));
            con.record_history(trimmed);
        }
        execute_command_line(world, trimmed);
        self.last_status = Some(format!("Ran `{trimmed}`"));
    }

    // -------------------------------------------------------------------------
    // Audio Mixer, Diagnostics & Isolated EditorPreview Auditioning (Phase 6)
    // -------------------------------------------------------------------------

    /// Returns a live snapshot of bus gains/mutes/peaks and RT audio diagnostics for the
    /// Audio Mixer panel.
    #[must_use]
    pub fn audio_mixer_snapshot(&self) -> AudioMixerSnapshot {
        let Some(app) = self.app.as_ref() else {
            return AudioMixerSnapshot::default();
        };
        let Some(audio) = app.world().resource::<AudioSystem>() else {
            return AudioMixerSnapshot::default();
        };
        let info = audio.device_info();
        let stats = audio.stats();
        let clock = audio.clock();

        let bus_defs = [
            (AudioBusId::MASTER, "Master"),
            (AudioBusId::MUSIC, "Music"),
            (AudioBusId::SFX, "SFX"),
            (AudioBusId::AMBIENCE, "Ambience"),
            (AudioBusId::VOICE, "Voice"),
            (AudioBusId::UI, "UI"),
        ];
        let mut buses = Vec::with_capacity(bus_defs.len());
        for (id, label) in bus_defs {
            let params = audio.bus_params(id);
            let gain = if id == AudioBusId::MASTER {
                audio.master_volume()
            } else {
                params.gain
            };
            let muted = if id == AudioBusId::MASTER {
                audio.is_muted()
            } else {
                params.muted
            };
            buses.push(AudioBusSnapshot {
                id,
                label,
                gain,
                muted,
                peak: audio.bus_peak(id),
            });
        }

        AudioMixerSnapshot {
            device_name: info.device_name,
            sample_rate: info.sample_rate,
            channels: info.channels,
            physical_voices: audio.active_physical_voices(),
            virtual_voices: audio.active_virtual_voices(),
            open_streams: audio.open_stream_count(),
            stream_underruns: audio.stream_underruns(),
            dropped_play_commands: stats.dropped_play_commands,
            mixer_frames: clock.mixer_frames,
            output_frames: clock.output_frames,
            gameplay_muted: audio.is_gameplay_muted(),
            buses,
        }
    }

    #[must_use]
    pub fn audio_is_gameplay_muted(&self) -> bool {
        self.app
            .as_ref()
            .and_then(|app| app.world().resource::<AudioSystem>())
            .is_some_and(AudioSystem::is_gameplay_muted)
    }

    pub fn audio_toggle_gameplay_mute(&mut self) -> bool {
        let Some(app) = self.app.as_mut() else {
            return false;
        };
        let Some(audio) = app.world_mut().resource_mut::<AudioSystem>() else {
            return false;
        };
        let next = !audio.is_gameplay_muted();
        audio.set_gameplay_muted(next);
        self.last_status = Some(if next {
            "Muted Play-In-Editor gameplay audio".to_string()
        } else {
            "Unmuted Play-In-Editor gameplay audio".to_string()
        });
        next
    }

    pub fn audio_set_bus_volume(&mut self, bus: AudioBusId, volume: f32) {
        if let Some(app) = self.app.as_mut()
            && let Some(audio) = app.world_mut().resource_mut::<AudioSystem>()
        {
            if bus == AudioBusId::MASTER {
                let _ = audio.set_master_volume(volume.clamp(0.0, 2.0));
            } else {
                let _ = audio.set_bus_volume(bus, volume.clamp(0.0, 2.0));
            }
        }
    }

    pub fn audio_set_bus_muted(&mut self, bus: AudioBusId, muted: bool) {
        if let Some(app) = self.app.as_mut()
            && let Some(audio) = app.world_mut().resource_mut::<AudioSystem>()
        {
            if bus == AudioBusId::MASTER {
                let _ = audio.set_muted(muted);
            } else {
                let _ = audio.set_bus_muted(bus, muted);
            }
        }
    }

    /// Auditions an audio asset in the isolated `EditorPreview` group.
    pub fn audio_preview_play(&mut self, asset_path: &str) -> Result<(), String> {
        self.audio_preview_play_with_params(asset_path, replicant::audio_core::VoiceParams::default())
    }

    /// Auditions an audio asset with explicit [`replicant::audio_core::VoiceParams`] in the
    /// isolated `EditorPreview` group.
    pub fn audio_preview_play_with_params(
        &mut self,
        asset_path: &str,
        params: replicant::audio_core::VoiceParams,
    ) -> Result<(), String> {
        let Some(app) = self.app.as_mut() else {
            return Err("engine host is not initialized".to_string());
        };
        let world = app.world_mut();
        let Some(mut audio) = world.remove_resource::<AudioSystem>() else {
            return Err("AudioSystem is not registered".to_string());
        };
        let res = if let Some(server) = world.resource::<AssetServer>() {
            audio
                .play_editor_preview_with_params(server, asset_path, params)
                .map(|_| ())
                .map_err(|e| e.to_string())
        } else {
            Err("AssetServer is not registered".to_string())
        };
        world.insert_resource(audio);
        if res.is_ok() {
            self.last_status = Some(format!("Previewing audio '{asset_path}'"));
        }
        res
    }

    /// Stops any active `EditorPreview` audition voice.
    pub fn audio_preview_stop(&mut self) {
        if let Some(app) = self.app.as_mut()
            && let Some(audio) = app.world_mut().resource_mut::<AudioSystem>()
        {
            audio.stop_editor_preview();
        }
    }

    /// Returns `true` if an `EditorPreview` audition voice is currently queued or playing.
    #[must_use]
    pub fn is_audio_preview_active(&self) -> bool {
        self.app
            .as_ref()
            .and_then(|app| app.world().resource::<AudioSystem>())
            .is_some_and(AudioSystem::is_editor_preview_active)
    }

    /// Returns a sorted snapshot of all registered CVars from [`CVarRegistry`].
    #[must_use]
    pub fn cvars_snapshot(&self) -> Vec<CVarSnapshot> {
        let Some(app) = self.app.as_ref() else {
            return Vec::new();
        };
        let Some(reg) = app.world().resource::<CVarRegistry>() else {
            return Vec::new();
        };
        let mut out: Vec<CVarSnapshot> = reg
            .iter()
            .map(|e| CVarSnapshot {
                name: e.name.to_string(),
                value: format!("{}", e.value),
                description: e.help.to_string(),
            })
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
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

fn list_dir_entries(root: &Path, rel_dir: &Path) -> Vec<AssetEntry> {
    let abs = if rel_dir.as_os_str().is_empty() {
        root.to_path_buf()
    } else {
        root.join(rel_dir)
    };
    let Ok(read_dir) = std::fs::read_dir(&abs) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for item in read_dir.flatten() {
        let name = item.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == "target" || name.starts_with("bazel-") {
            continue;
        }
        let path = item.path();
        let is_dir = path.is_dir();
        let rel_path = if rel_dir.as_os_str().is_empty() {
            PathBuf::from(&name)
        } else {
            rel_dir.join(&name)
        };
        let kind = AssetKind::from_path(&path, is_dir);
        entries.push(AssetEntry {
            name,
            rel_path,
            is_dir,
            kind,
        });
    }
    entries.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then_with(|| a.name.cmp(&b.name)));
    entries
}

fn canonical_or_owned(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn collect_audio_clip_files(dir: &Path, root: &Path, out: &mut Vec<String>) {
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in read_dir.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == "target" || name.starts_with("bazel-") {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            collect_audio_clip_files(&path, root, out);
        } else if AssetKind::from_path(&path, false) == AssetKind::Audio
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

fn collect_scene_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in read_dir.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == "target" || name.starts_with("bazel-") {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            collect_scene_files(&path, out);
        } else if AssetKind::from_path(&path, false) == AssetKind::Scene {
            out.push(path);
        }
    }
}

fn collect_texture_files(dir: &Path, root: &Path, out: &mut Vec<String>) {
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in read_dir.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == "target" || name.starts_with("bazel-") {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            collect_texture_files(&path, root, out);
        } else if AssetKind::from_path(&path, false) == AssetKind::Texture
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

fn collect_svg_files(dir: &Path, root: &Path, out: &mut Vec<String>) {
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in read_dir.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == "target" || name.starts_with("bazel-") {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            collect_svg_files(&path, root, out);
        } else if AssetKind::from_path(&path, false) == AssetKind::Svg
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

fn collect_audio_files(dir: &Path, root: &Path, out: &mut Vec<String>) {
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in read_dir.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == "target" || name.starts_with("bazel-") {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            collect_audio_files(&path, root, out);
        } else if matches!(
            AssetKind::from_path(&path, false),
            AssetKind::Audio | AssetKind::SoundCue
        ) && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

fn normalize_vfs_rel_path(raw: &str) -> Option<String> {
    let mut normalized = raw.trim().replace('\\', "/");
    loop {
        if let Some(rest) = normalized.strip_prefix("./") {
            normalized = rest.to_string();
        } else if let Some(rest) = normalized.strip_prefix('/') {
            normalized = rest.to_string();
        } else {
            break;
        }
    }
    if normalized.is_empty() {
        None
    } else {
        Some(normalized)
    }
}

fn strip_svg_rig_suffix(path: &str) -> Option<&str> {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".svgrig.ron") {
        Some(&path[..path.len() - ".svgrig.ron".len()])
    } else if lower.ends_with(".svgrig.postcard") {
        Some(&path[..path.len() - ".svgrig.postcard".len()])
    } else {
        None
    }
}

fn collect_files_with_suffixes(
    dir: &Path,
    root: &Path,
    suffixes: &[&str],
    out: &mut Vec<String>,
) {
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in read_dir.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == "target" || name.starts_with("bazel-") {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            collect_files_with_suffixes(&path, root, suffixes, out);
        } else {
            let lower = name.to_ascii_lowercase();
            if suffixes.iter().any(|s| lower.ends_with(s))
                && let Ok(rel) = path.strip_prefix(root)
            {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }
}

fn sanitize_pascal_ident(raw: &str) -> String {
    let mut out = String::new();
    let mut upper_next = true;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            if out.is_empty() && ch.is_ascii_digit() {
                out.push('S');
            }
            if upper_next {
                out.push(ch.to_ascii_uppercase());
                upper_next = false;
            } else {
                out.push(ch);
            }
        } else {
            upper_next = true;
        }
    }
    if out.is_empty() {
        "Script".to_owned()
    } else {
        out
    }
}

fn pascal_to_snake(pascal: &str) -> String {
    let mut out = String::new();
    for (i, ch) in pascal.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

fn allocate_unique_script_names(
    src_dir: &Path,
    base: &str,
    counter: &mut usize,
) -> (String, String) {
    let base_pascal = sanitize_pascal_ident(base);
    let mut suffix = 0usize;
    loop {
        let pascal = if suffix == 0 {
            base_pascal.clone()
        } else {
            format!("{base_pascal}{suffix}")
        };
        let snake = pascal_to_snake(&pascal);
        if !src_dir.join(format!("{snake}.rs")).exists() {
            *counter = counter.saturating_add(1);
            return (pascal, snake);
        }
        suffix += 1;
    }
}

fn uses_auto_script_module(lib_path: &Path) -> bool {
    std::fs::read_to_string(lib_path)
        .map(|contents| contents.contains("auto_script_module!"))
        .unwrap_or(false)
}

fn register_in_scripts_lib(
    lib_path: &Path,
    mod_line: &str,
    reg_line: &str,
) -> Result<(), String> {
    let mut contents = std::fs::read_to_string(lib_path)
        .map_err(|e| format!("Failed to read '{}': {e}", lib_path.display()))?;

    if !contents.contains(mod_line) {
        if contents.contains("// [replicant:mods]") {
            contents = contents.replace(
                "// [replicant:mods]",
                &format!("{mod_line}\n// [replicant:mods]"),
            );
        } else {
            contents = format!("{mod_line}\n{contents}");
        }
    }

    if !contents.contains(reg_line) {
        if contents.contains("// [replicant:register]") {
            contents = contents.replace(
                "// [replicant:register]",
                &format!("{reg_line}\n    // [replicant:register]"),
            );
        } else if let Some(pos) = contents.rfind('}') {
            contents.insert_str(pos, &format!("\n{reg_line}\n"));
        }
    }

    std::fs::write(lib_path, contents)
        .map_err(|e| format!("Failed to update '{}': {e}", lib_path.display()))
}

fn unregister_from_scripts_lib(lib_path: &Path, mod_name: &str) -> Result<(), String> {
    let contents = std::fs::read_to_string(lib_path)
        .map_err(|e| format!("Failed to read '{}': {e}", lib_path.display()))?;
    let mod_decl = format!("mod {mod_name};");
    let pub_mod_decl = format!("pub mod {mod_name};");
    let mod_prefix = format!("{mod_name}::");

    let mut kept = Vec::new();
    let mut skip_chained = false;
    for line in contents.lines() {
        let trimmed = line.trim();
        if skip_chained {
            if trimmed.starts_with('.') {
                skip_chained = !trimmed.ends_with(';');
                continue;
            }
            skip_chained = false;
        }
        if trimmed == mod_decl || trimmed == pub_mod_decl {
            continue;
        }
        if trimmed.contains(&mod_prefix) && trimmed.starts_with("app.") {
            skip_chained = !trimmed.ends_with(';');
            continue;
        }
        if trimmed.contains(&mod_prefix) {
            continue;
        }
        kept.push(line);
    }

    let mut out = kept.join("\n");
    if contents.ends_with('\n') {
        out.push('\n');
    }
    std::fs::write(lib_path, out)
        .map_err(|e| format!("Failed to update '{}': {e}", lib_path.display()))
}

fn validate_script_rename_target(expected_ext: &str, raw_name: &str) -> Result<String, String> {
    let trimmed = raw_name.trim();
    if trimmed.is_empty() {
        return Err("Script name cannot be empty".to_string());
    }
    if trimmed == "." || trimmed == ".." || trimmed.contains('/') || trimmed.contains('\\') {
        return Err("Script name must not contain path separators".to_string());
    }

    let suffix = format!(".{expected_ext}");
    let stem = if trimmed.len() >= suffix.len()
        && trimmed[trimmed.len() - suffix.len()..].eq_ignore_ascii_case(&suffix)
    {
        &trimmed[..trimmed.len() - suffix.len()]
    } else if Path::new(trimmed).extension().is_some() {
        return Err(format!("Script file must keep '.{expected_ext}' extension"));
    } else {
        trimmed
    };

    if stem.is_empty() {
        return Err("Script name cannot be empty".to_string());
    }

    if expected_ext == "rs" {
        if stem == "lib" || stem == "main" {
            return Err(format!("Cannot rename script to crate entry point '{stem}.rs'"));
        }
        let mut chars = stem.chars();
        let first_ok = chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
        let rest_ok = chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !first_ok || !rest_ok {
            return Err(
                "Rust script name must be a valid identifier (letters, digits, underscores; cannot start with a digit)"
                    .to_string(),
            );
        }
    } else if stem
        .chars()
        .any(|c| c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*'))
    {
        return Err("Script name contains invalid filename characters".to_string());
    }

    Ok(format!("{stem}.{expected_ext}"))
}

fn rename_file_case_safe(
    old_path: &Path,
    new_path: &Path,
    is_case_only: bool,
    new_file_name: &str,
) -> Result<(), String> {
    if is_case_only {
        let parent = old_path
            .parent()
            .ok_or_else(|| "File has no parent directory".to_string())?;
        let tmp_path = parent.join(format!(".{new_file_name}.replicant_rename_tmp"));
        std::fs::rename(old_path, &tmp_path)
            .map_err(|e| format!("Failed to rename '{}': {e}", old_path.display()))?;
        if let Err(err) = std::fs::rename(&tmp_path, new_path) {
            let _ = std::fs::rename(&tmp_path, old_path);
            return Err(format!(
                "Failed to finalize rename to '{new_file_name}': {err}"
            ));
        }
        Ok(())
    } else {
        std::fs::rename(old_path, new_path)
            .map_err(|e| format!("Failed to rename '{}': {e}", old_path.display()))
    }
}

fn scene_display_name(raw: &str) -> String {
    const SUFFIX: &str = ".rscene.ron";
    if raw.len() >= SUFFIX.len()
        && raw[raw.len() - SUFFIX.len()..].eq_ignore_ascii_case(SUFFIX)
    {
        raw[..raw.len() - SUFFIX.len()].to_string()
    } else {
        raw.to_string()
    }
}

fn validate_scene_rename_target(raw_name: &str) -> Result<String, String> {
    const SUFFIX: &str = ".rscene.ron";
    let trimmed = raw_name.trim();
    if trimmed.is_empty() {
        return Err("Scene name cannot be empty".to_string());
    }
    if trimmed == "." || trimmed == ".." || trimmed.contains('/') || trimmed.contains('\\') {
        return Err("Scene name must not contain path separators".to_string());
    }

    let stem = if trimmed.len() >= SUFFIX.len()
        && trimmed[trimmed.len() - SUFFIX.len()..].eq_ignore_ascii_case(SUFFIX)
    {
        &trimmed[..trimmed.len() - SUFFIX.len()]
    } else if Path::new(trimmed).extension().is_some() {
        return Err("Scene file must keep '.rscene.ron' extension".to_string());
    } else {
        trimmed
    };

    if stem.is_empty() {
        return Err("Scene name cannot be empty".to_string());
    }
    if stem
        .chars()
        .any(|c| c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*'))
    {
        return Err("Scene name contains invalid filename characters".to_string());
    }

    Ok(format!("{stem}{SUFFIX}"))
}

fn rename_in_scripts_lib(lib_path: &Path, old_mod: &str, new_mod: &str) -> Result<(), String> {
    let contents = std::fs::read_to_string(lib_path)
        .map_err(|e| format!("Failed to read '{}': {e}", lib_path.display()))?;
    let old_decl = format!("mod {old_mod};");
    let new_decl = format!("mod {new_mod};");
    let old_pub_decl = format!("pub mod {old_mod};");
    let new_pub_decl = format!("pub mod {new_mod};");

    let mut out_lines = Vec::new();
    for line in contents.lines() {
        let trimmed = line.trim();
        if trimmed == old_decl {
            out_lines.push(line.replacen(&old_decl, &new_decl, 1));
        } else if trimmed == old_pub_decl {
            out_lines.push(line.replacen(&old_pub_decl, &new_pub_decl, 1));
        } else {
            out_lines.push(replace_module_path_refs(line, old_mod, new_mod));
        }
    }

    let mut out = out_lines.join("\n");
    if contents.ends_with('\n') {
        out.push('\n');
    }
    std::fs::write(lib_path, out)
        .map_err(|e| format!("Failed to update '{}': {e}", lib_path.display()))
}

fn replace_module_path_refs(line: &str, old_mod: &str, new_mod: &str) -> String {
    let needle = format!("{old_mod}::");
    let replacement = format!("{new_mod}::");
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(pos) = rest.find(&needle) {
        let before_ok = rest[..pos]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_');
        if before_ok {
            out.push_str(&rest[..pos]);
            out.push_str(&replacement);
            rest = &rest[pos + needle.len()..];
        } else {
            out.push_str(&rest[..pos + needle.len()]);
            rest = &rest[pos + needle.len()..];
        }
    }
    out.push_str(rest);
    out
}

fn clamp_script_value_to_schema(value: &mut ScriptValue, schema: &PropertySchema) {
    let ScriptValue::Map(map) = value else {
        return;
    };
    for field in &schema.fields {
        if let Some(field_val) = map.get_mut(&field.name) {
            clamp_script_field_value(field_val, &field.kind);
        }
    }
}

fn clamp_script_field_value(value: &mut ScriptValue, kind: &PropertyKind) {
    match (value, kind) {
        (ScriptValue::F64(v), PropertyKind::F64 { min, max, .. }) => {
            if let Some(lo) = min {
                *v = v.max(*lo);
            }
            if let Some(hi) = max {
                *v = v.min(*hi);
            }
        }
        (ScriptValue::I64(v), PropertyKind::I64 { min, max }) => {
            if let Some(lo) = min {
                *v = (*v).max(*lo);
            }
            if let Some(hi) = max {
                *v = (*v).min(*hi);
            }
        }
        (ScriptValue::U64(v), PropertyKind::U64 { min, max }) => {
            if let Some(lo) = min {
                *v = (*v).max(*lo);
            }
            if let Some(hi) = max {
                *v = (*v).min(*hi);
            }
        }
        (ScriptValue::Option(Some(inner)), PropertyKind::Option(inner_kind)) => {
            clamp_script_field_value(inner, inner_kind);
        }
        _ => {}
    }
}

/// Synchronously preloads all transitive [`PrefabAsset`]s referenced by `entities` into
/// `asset_server` so synchronous scene spawning (`open_scene_from_path`, PIE snapshot spawn,
/// `DeleteEntityCommand::undo`, `open_prefab_source`) resolves [`PrefabRef`]s immediately
/// without failing on unloaded async handles.
pub(crate) fn preload_scene_prefabs_sync(
    entities: &[replicant::SerializedEntity],
    asset_server: &mut AssetServer,
    fs: Option<&FileSystem>,
    assets_root: Option<&Path>,
) -> Result<HashMap<AssetPath, UntypedHandle>, String> {
    let mut loaded: HashMap<AssetPath, UntypedHandle> = HashMap::new();
    let mut visiting: HashSet<AssetPath> = HashSet::new();

    fn load_one(
        raw_path: &str,
        asset_server: &mut AssetServer,
        fs: Option<&FileSystem>,
        assets_root: Option<&Path>,
        loaded: &mut HashMap<AssetPath, UntypedHandle>,
        visiting: &mut HashSet<AssetPath>,
    ) -> Result<(AssetPath, UntypedHandle), String> {
        let asset_path = AssetPath::parse(raw_path).map_err(|e| {
            format!("invalid prefab asset path '{raw_path}': {e}")
        })?;
        if let Some(existing) = loaded.get(&asset_path) {
            return Ok((asset_path, existing.clone()));
        }
        if !visiting.insert(asset_path.clone()) {
            return Err(format!("cyclic prefab dependency detected at '{asset_path}'"));
        }

        let bytes = if let Some(root) = assets_root
            && asset_path.domain() == StorageDomain::Assets
        {
            let disk = root.join(asset_path.path().as_str());
            std::fs::read(&disk).map_err(|e| {
                format!("failed to read prefab '{}' ({}): {e}", asset_path, disk.display())
            })?
        } else if let Some(fs) = fs {
            fs.read_blocking(asset_path.domain(), asset_path.path())
                .map_err(|e| format!("failed to read prefab '{asset_path}' from VFS: {e}"))?
        } else {
            return Err(format!(
                "cannot read prefab '{asset_path}': neither assets_root nor FileSystem is available"
            ));
        };

        let text = std::str::from_utf8(&bytes)
            .map_err(|e| format!("prefab '{asset_path}' is not valid UTF-8: {e}"))?;
        let doc = PrefabDocument::from_ron(text)
            .map_err(|e| format!("failed to parse prefab '{asset_path}': {e}"))?;

        let mut dependencies = HashMap::new();
        for se in &doc.entities {
            if let Some(ref prefab_ref) = se.prefab {
                let (dep_path, dep_handle) = load_one(
                    &prefab_ref.path,
                    asset_server,
                    fs,
                    assets_root,
                    loaded,
                    visiting,
                )?;
                dependencies.insert(dep_path, dep_handle);
            }
        }

        asset_server.register_asset::<PrefabAsset>();
        let handle = asset_server.add(PrefabAsset {
            path: asset_path.clone(),
            document: doc,
            dependencies,
        });
        let untyped = handle.untyped();
        visiting.remove(&asset_path);
        loaded.insert(asset_path.clone(), untyped.clone());
        Ok((asset_path, untyped))
    }

    for se in entities {
        if let Some(ref prefab_ref) = se.prefab {
            let _ = load_one(
                &prefab_ref.path,
                asset_server,
                fs,
                assets_root,
                &mut loaded,
                &mut visiting,
            )?;
        }
    }

    Ok(loaded)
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
        assert_eq!(rows[0].kind, EntityKind::Sprite);
        let inspected = host.inspect_selected().unwrap();
        assert_eq!(inspected.transform.unwrap().translation, tf2.translation);
        let loaded_sprite = inspected
            .sprite
            .expect("Sprite component must round-trip across save/open");
        assert_eq!(loaded_sprite.custom_size, Some(Vec2::splat(1.0)));
        assert_eq!(loaded_sprite.color, Color::rgba(120, 190, 250, 255));
        assert!(
            !inspected
                .generic_components
                .iter()
                .any(|(name, _)| name == TYPE_NAME_SPRITE),
            "Sprite should not be duplicated in generic_components"
        );

        let _ = std::fs::remove_file(&tmp_path);
        host.shutdown();
    }

    #[test]
    fn picking_gizmo_drag_and_pie_snapshot_restore_work() {
        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (400, 300),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        let viewport = Vec2::new(400.0, 300.0);
        let center_px = viewport * 0.5;

        // Spawn a sprite at origin and step once so GlobalTransform propagates.
        let sprite_entity = host
            .spawn_preset(EntityPreset::Sprite2d, None)
            .unwrap()
            .unwrap();
        host.select_entity(None);
        host.step_frame().unwrap();

        // 1. Picking at viewport center selects the sprite at world (0, 0).
        assert!(host.begin_viewport_lmb_2d(center_px, viewport));
        host.end_viewport_lmb_drag_2d();
        assert_eq!(host.selected_entity(), Some(sprite_entity));

        // 2. Drag the Move gizmo's +X handle by +32 logical px (+1.0 world unit at ppu=32).
        host.set_gizmo_tool(GizmoTool::Move);
        let x_handle_px = center_px + Vec2::new(30.0, 0.0);
        assert!(host.begin_viewport_lmb_2d(x_handle_px, viewport));
        assert!(host.update_viewport_lmb_drag_2d(x_handle_px + Vec2::new(32.0, 0.0), viewport));
        assert!(host.end_viewport_lmb_drag_2d());

        let moved_x = host.inspect_selected().unwrap().transform.unwrap().translation.x;
        assert!((moved_x - 1.0).abs() < 1e-3, "expected x ~= 1.0, got {moved_x}");

        // Undo reverts the entire drag in one step.
        host.undo().unwrap();
        let undone_x = host.inspect_selected().unwrap().transform.unwrap().translation.x;
        assert!(undone_x.abs() < 1e-3);
        host.redo().unwrap();

        // 3. Play-In-Editor: enter Play in a dedicated IsolationLayer, mutate the PIE entity,
        //    pause + step, then Stop unloads PIE and re-activates the untouched Edit scene.
        let edit_scene = host.edit_scene_id();
        host.enter_play_mode().unwrap();
        assert_eq!(host.editor_mode(), EditorMode::Play);
        let pie_scene = host
            .pie_scene_id()
            .expect("PIE should allocate a dedicated SceneId");
        assert_ne!(pie_scene, edit_scene);
        host.step_frame().unwrap();

        // Mutate transform of the live PIE entity (distinct from Edit's `sprite_entity`).
        let pie_entity = host
            .selected_entity()
            .expect("PIE should select its spawned root");
        assert_ne!(pie_entity, sprite_entity);
        if let Some(app) = host.app.as_mut()
            && let Some(tf) = app.world_mut().get_mut::<Transform>(pie_entity)
        {
            tf.translation.x = 42.0;
        }
        host.toggle_pause_play_mode();
        assert_eq!(host.editor_mode(), EditorMode::Paused);
        host.step_play_frame().unwrap();

        // Stop unloads the PIE layer and re-activates the original Edit scene with intact handles
        // and intact undo history (x ~= 1.0, Sprite preserved).
        host.stop_play_mode().unwrap();
        assert_eq!(host.editor_mode(), EditorMode::Edit);
        assert_eq!(host.pie_scene_id(), None);
        assert_eq!(host.selected_entity(), Some(sprite_entity));
        let restored = host.inspect_selected().unwrap();
        assert!((restored.transform.unwrap().translation.x - 1.0).abs() < 1e-3);
        assert!(restored.sprite.is_some());

        // Undo still works on the original Edit entity handle after PIE round-trip!
        host.undo().unwrap();
        assert!(host.inspect_selected().unwrap().transform.unwrap().translation.x.abs() < 1e-3);

        host.shutdown();
    }

    #[test]
    fn console_cvars_asset_browser_and_shared_surface_fallback_work() {
        let tmp_assets = std::env::temp_dir().join("replicant_editor_phase4_assets_test");
        let _ = std::fs::create_dir_all(tmp_assets.join("levels"));
        let _ = std::fs::write(tmp_assets.join("levels/demo.rscene.ron"), "()");

        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (96, 64),
            sink_kind: ViewportSinkKind::SharedSurface,
            assets_root: Some(tmp_assets.clone()),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new with SharedSurface fallback should succeed");

        let sink_name = host.stats().sink_name;
        assert!(
            sink_name == "SharedSurface" || sink_name == "SharedSurface(Fallback)",
            "unexpected sink_name: {sink_name}"
        );

        // Console command execution & CVar snapshot
        host.run_console_command("help");
        let lines = host.console_lines(32);
        assert!(lines.len() >= 2, "expected console output after running help");
        assert!(!host.cvars_snapshot().is_empty(), "expected built-in CVars");

        // Asset browser directory listing (root -> levels -> demo.rscene.ron)
        let root_entries = host.list_assets_dir(Path::new(""));
        assert!(root_entries.iter().any(|e| e.name == "levels" && e.is_dir));
        let level_entries = host.list_assets_dir(Path::new("levels"));
        assert!(
            level_entries
                .iter()
                .any(|e| e.name == "demo.rscene.ron" && e.kind == AssetKind::Scene)
        );

        // Step offscreen frames through SharedSurfaceFrameSink (zero-copy on Windows, fallback elsewhere)
        for _ in 0..4 {
            host.step_frame().unwrap();
        }
        if sink_name == "SharedSurface" {
            #[cfg(target_os = "windows")]
            {
                match host.latest_frame() {
                    Some(ViewportFrame::SharedSurface(surf)) => {
                        assert_eq!((surf.width, surf.height), (96, 64));
                        assert_ne!(surf.nt_handle, 0);
                    }
                    _ => panic!("expected ViewportFrame::SharedSurface when zero-copy is active"),
                }

                // Verify resize reallocates shared surfaces cleanly without panicking.
                host.resize_viewport(128, 96, 1.0);
                for _ in 0..4 {
                    host.step_frame().unwrap();
                }
                match host.latest_frame() {
                    Some(ViewportFrame::SharedSurface(surf)) => {
                        assert_eq!((surf.width, surf.height), (128, 96));
                        assert_ne!(surf.nt_handle, 0);
                        if surf.fence_nt_handle != 0 {
                            assert!(surf.fence_wait_value > 0);
                        }
                    }
                    _ => panic!("expected resized ViewportFrame::SharedSurface"),
                }
            }
        } else {
            assert!(host.latest_image().is_some());
        }

        host.shutdown();
        let _ = std::fs::remove_dir_all(&tmp_assets);
    }

    #[test]
    fn reparent_entity_preserves_world_transform_prevents_cycles_and_supports_undo() {
        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (64, 64),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        let parent = host
            .spawn_preset(EntityPreset::Empty, None)
            .unwrap()
            .unwrap();
        let child = host
            .spawn_preset(EntityPreset::Sprite2d, None)
            .unwrap()
            .unwrap();
        let grandchild = host
            .spawn_preset(EntityPreset::Empty, Some(child))
            .unwrap()
            .unwrap();

        // Position parent at (10, 0, 0) and child at (13, 4, 0) in world space.
        host.execute_command(Box::new(SetTransformCommand::new(
            parent,
            Transform::IDENTITY,
            Transform::from_xyz(10.0, 0.0, 0.0),
        )))
        .unwrap();
        host.execute_command(Box::new(SetTransformCommand::new(
            child,
            Transform::IDENTITY,
            Transform::from_xyz(13.0, 4.0, 0.0),
        )))
        .unwrap();
        host.step_frame().unwrap();

        // Validation guards.
        assert!(!host.can_reparent(child, Some(child))); // self
        assert!(!host.can_reparent(child, None)); // already root
        assert!(!host.can_reparent(child, Some(grandchild))); // cycle
        assert!(host.can_reparent(child, Some(parent)));

        // Reparent child under parent; local transform becomes (3, 4, 0) to keep world (13, 4, 0).
        host.reparent_entity(child, Some(parent)).unwrap();
        assert!(!host.can_reparent(parent, Some(child))); // cycle
        assert!(!host.can_reparent(child, Some(parent))); // already child of parent
        assert!(host.can_reparent(child, None)); // can unparent

        let rows = host.hierarchy_snapshot(&HashSet::new());
        let child_row = rows.iter().find(|r| r.entity == child).unwrap();
        assert_eq!(child_row.parent, Some(parent));
        assert_eq!(child_row.depth, 1);

        host.select_entity(Some(child));
        let local_after = host.inspect_selected().unwrap().transform.unwrap().translation;
        assert!((local_after - glam::Vec3::new(3.0, 4.0, 0.0)).length() < 1e-3);

        // Undo restores root parent and original local/world transform (13, 4, 0).
        host.undo().unwrap();
        let rows_undo = host.hierarchy_snapshot(&HashSet::new());
        let child_undo = rows_undo.iter().find(|r| r.entity == child).unwrap();
        assert_eq!(child_undo.parent, None);
        assert_eq!(child_undo.depth, 0);
        let local_undo = host.inspect_selected().unwrap().transform.unwrap().translation;
        assert!((local_undo - glam::Vec3::new(13.0, 4.0, 0.0)).length() < 1e-3);

        // Redo re-applies reparent.
        host.redo().unwrap();
        let rows_redo = host.hierarchy_snapshot(&HashSet::new());
        let child_redo = rows_redo.iter().find(|r| r.entity == child).unwrap();
        assert_eq!(child_redo.parent, Some(parent));

        // Play mode blocks reparenting.
        host.enter_play_mode().unwrap();
        assert!(!host.can_reparent(child, None));
        host.stop_play_mode().unwrap();

        // After PIE restore, entities may have new handles; resolve them from the snapshot.
        let rows_after_pie = host.hierarchy_snapshot(&HashSet::new());
        let restored_child = rows_after_pie
            .iter()
            .find(|r| r.parent.is_some() && r.depth == 1)
            .expect("restored child should still be parented")
            .entity;
        assert!(host.can_reparent(restored_child, None));

        // Unparent moves child back to root while preserving world position (13, 4, 0).
        host.reparent_entity(restored_child, None).unwrap();
        let rows_root = host.hierarchy_snapshot(&HashSet::new());
        let child_root = rows_root.iter().find(|r| r.entity == restored_child).unwrap();
        assert_eq!(child_root.parent, None);
        assert_eq!(child_root.depth, 0);
        host.select_entity(Some(restored_child));
        let local_root = host.inspect_selected().unwrap().transform.unwrap().translation;
        assert!((local_root - glam::Vec3::new(13.0, 4.0, 0.0)).length() < 1e-3);

        host.shutdown();
    }

    #[test]
    fn multi_scene_tabs_isolate_entities_layers_undo_and_close_cleanly() {
        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (64, 64),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        assert_eq!(host.scene_tabs().len(), 1);
        let scene_1 = host.edit_scene_id();
        let spr_1 = host
            .spawn_preset(EntityPreset::Sprite2d, None)
            .unwrap()
            .unwrap();
        assert_eq!(host.hierarchy_snapshot(&HashSet::new()).len(), 1);

        // Add Scene 2 in its own dedicated IsolationLayer.
        let scene_2 = host.add_new_scene().expect("add_new_scene should succeed");
        assert_ne!(scene_2, scene_1);
        let tabs = host.scene_tabs();
        assert_eq!(tabs.len(), 2);
        assert!(!tabs[0].is_active && tabs[1].is_active);
        assert_ne!(tabs[0].layer_slot, tabs[1].layer_slot);
        assert!(host.hierarchy_snapshot(&HashSet::new()).is_empty());

        // Spawn 2 entities in Scene 2; Scene 1 remains isolated and untouched.
        let _s2_a = host.spawn_preset(EntityPreset::Empty, None).unwrap().unwrap();
        let _s2_b = host.spawn_preset(EntityPreset::PointLight2d, None).unwrap().unwrap();
        assert_eq!(host.hierarchy_snapshot(&HashSet::new()).len(), 2);

        // Switch back to Scene 1: sees only spr_1, with its own independent selection & undo stack.
        host.switch_to_scene(scene_1).unwrap();
        let rows_1 = host.hierarchy_snapshot(&HashSet::new());
        assert_eq!(rows_1.len(), 1);
        assert_eq!(rows_1[0].entity, spr_1);
        assert_eq!(host.selected_entity(), Some(spr_1));
        assert!(host.can_undo());

        // Close Scene 2: unloads its entities and leaves Scene 1 active.
        host.close_scene(scene_2).unwrap();
        assert_eq!(host.scene_tabs().len(), 1);
        assert_eq!(host.edit_scene_id(), scene_1);
        assert_eq!(host.hierarchy_snapshot(&HashSet::new()).len(), 1);

        host.shutdown();
    }

    #[test]
    fn open_all_scenes_preserves_existing_tabs_and_loads_all_saved_levels() {
        let tmp_dir = std::env::temp_dir().join("replicant_editor_open_all_scenes_test");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (64, 64),
            assets_root: Some(tmp_dir.clone()),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        // Scene 1 has 1 entity; Scene 2 has 2 entities.
        let scene_1 = host.edit_scene_id();
        let _s1_e = host.spawn_preset(EntityPreset::Sprite2d, None).unwrap().unwrap();

        let _scene_2 = host.add_new_scene().unwrap();
        let _s2_a = host.spawn_preset(EntityPreset::Empty, None).unwrap().unwrap();
        let _s2_b = host.spawn_preset(EntityPreset::PointLight2d, None).unwrap().unwrap();

        // Save Scene 2 using its default path -> scene_2.rscene.ron.
        let path_2 = host.default_scene_path().unwrap();
        assert!(path_2.ends_with("scene_2.rscene.ron"));
        host.save_scene_to_path(&path_2).unwrap();

        // Switch back to Scene 1 and click Open (open_all_scenes):
        // Scene 1 must NOT be lost, and Scene 2 must NOT be duplicated.
        host.switch_to_scene(scene_1).unwrap();
        let opened = host.open_all_scenes().unwrap();
        assert_eq!(opened, 0);
        assert_eq!(host.scene_tabs().len(), 2);
        assert_eq!(host.edit_scene_id(), scene_1);
        assert_eq!(host.hierarchy_snapshot(&HashSet::new()).len(), 1);

        // Save Scene 1 -> scene_1.rscene.ron (distinct from scene_2.rscene.ron).
        let path_1 = host.default_scene_path().unwrap();
        assert!(path_1.ends_with("scene_1.rscene.ron"));
        assert_ne!(path_1, path_2);
        host.save_scene_to_path(&path_1).unwrap();
        host.shutdown();

        // Fresh editor session: clicking Open loads ALL saved scenes into isolated tabs.
        let mut fresh = EngineHost::new(EditorConfig {
            initial_viewport_size: (64, 64),
            assets_root: Some(tmp_dir.clone()),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("fresh EngineHost::new should succeed");

        let loaded = fresh.open_all_scenes().unwrap();
        assert_eq!(loaded, 2);
        let tabs = fresh.scene_tabs();
        assert_eq!(tabs.len(), 2);
        assert_eq!(tabs[0].title, "scene_1");
        assert_eq!(tabs[1].title, "scene_2");
        assert_ne!(tabs[0].layer_slot, tabs[1].layer_slot);

        fresh.switch_to_scene(tabs[0].scene_id).unwrap();
        assert_eq!(fresh.hierarchy_snapshot(&HashSet::new()).len(), 1);
        fresh.switch_to_scene(tabs[1].scene_id).unwrap();
        assert_eq!(fresh.hierarchy_snapshot(&HashSet::new()).len(), 2);

        fresh.shutdown();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn script_scaffolding_creates_entity_behavior_and_global_ecs_scripts() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "replicant_editor_scripts_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (64, 64),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .unwrap();

        let project = host
            .create_project(&tmp_dir, "ScriptsTestGame", ProjectTemplate::Starter2d)
            .expect("create_project should succeed");
        let scripts_dir = project.scripts_dir();

        // 1. Create an entity-attached behavior script on the selected Hero entity.
        let beh_type = host.create_entity_behavior_script().unwrap();
        assert_eq!(beh_type, "game::HeroBehavior");
        assert!(scripts_dir.join("Cargo.toml").is_file());
        assert!(scripts_dir.join("src/hero_behavior.rs").is_file());

        let inspected = host.inspect_selected().unwrap();
        let sd = inspected.script_data.expect("ScriptData attached");
        assert_eq!(sd.behaviors.len(), 1);
        assert_eq!(sd.behaviors[0].type_name, "game::HeroBehavior");

        // 2. Create a global ECS script (component + fixed system).
        let ecs_type = host.create_ecs_system_script().unwrap();
        assert_eq!(ecs_type, "game::EcsSystemData");
        assert!(scripts_dir.join("src/ecs_system.rs").is_file());

        assert!(scripts_dir.join("build.rs").is_file());
        let lib_rs = std::fs::read_to_string(scripts_dir.join("src/lib.rs")).unwrap();
        assert!(lib_rs.contains("auto_script_module!()"));
        assert!(!lib_rs.contains("mod hero_behavior;"));
        assert!(!lib_rs.contains("mod ecs_system;"));

        let ecs_rs = std::fs::read_to_string(scripts_dir.join("src/ecs_system.rs")).unwrap();
        assert!(ecs_rs.contains("#[script_system(fixed)]"));

        // 3. Wait for background build handle if running, then clean up.
        if let Some(handle) = host.script_build_handle.take() {
            let _ = handle.wait();
        }
        host.shutdown();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn project_switch_and_close_isolate_scenes_and_assets() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "replicant_editor_project_switch_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (64, 64),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .unwrap();

        // Starts with no active project and refuses to scaffold scripts into CWD.
        assert!(!host.has_active_project());
        assert!(host.default_scene_path().is_none());
        assert!(host.ensure_scripts_crate().is_err());

        // Create Project A (Starter2d -> 4 sprites) and Project B (Empty -> 0 sprites).
        let proj_a = host
            .create_project(&tmp_dir, "Project A", ProjectTemplate::Starter2d)
            .unwrap();
        assert_eq!(host.active_project_name(), Some("Project A"));
        assert_eq!(host.hierarchy_snapshot(&HashSet::new()).len(), 4);
        assert!(proj_a.default_scene_abs_path().unwrap().is_file());

        let proj_b = host
            .create_project(&tmp_dir, "Project B", ProjectTemplate::Empty)
            .unwrap();
        assert_eq!(host.active_project_name(), Some("Project B"));
        assert!(host.hierarchy_snapshot(&HashSet::new()).is_empty());

        // Switch back to Project A and verify its starter scene reloads cleanly.
        let _ = host.open_project(proj_a.clone()).unwrap();
        assert_eq!(host.active_project_name(), Some("Project A"));
        assert_eq!(host.hierarchy_snapshot(&HashSet::new()).len(), 4);

        // Close project and verify clean no-project state.
        host.close_project().unwrap();
        assert!(!host.has_active_project());
        assert!(host.assets_root().is_none());
        assert!(host.default_scene_path().is_none());

        let _ = proj_b;
        host.shutdown();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn ecs_script_components_appear_as_normal_addable_components() {
        use std::collections::BTreeMap;

        use replicant::ScriptRuntime;
        use replicant::script_sdk::{
            PropertySchema, ScriptEntity, ScriptEntitySnapshot, ScriptError, ScriptFrameInput,
            ScriptComponentDomain, ScriptFrameOutput, ScriptModuleManifest, ScriptTypeManifest,
            ScriptValue,
        };

        struct MockRuntime {
            manifest: ScriptModuleManifest,
        }
        impl ScriptRuntime for MockRuntime {
            fn name(&self) -> &str {
                "test_mod"
            }
            fn manifest(&self) -> &ScriptModuleManifest {
                &self.manifest
            }
            fn sync_in(&mut self, _frame: &ScriptFrameInput) -> Result<(), ScriptError> {
                Ok(())
            }
            fn step_fixed(&mut self, _dt: f32) -> Result<(), ScriptError> {
                Ok(())
            }
            fn step_update(&mut self, _dt: f32) -> Result<(), ScriptError> {
                Ok(())
            }
            fn sync_out(&mut self) -> ScriptFrameOutput {
                ScriptFrameOutput::default()
            }
            fn snapshot_state(
                &mut self,
            ) -> Result<BTreeMap<ScriptEntity, ScriptEntitySnapshot>, ScriptError> {
                Ok(BTreeMap::new())
            }
            fn restore_state(
                &mut self,
                _snapshot: &BTreeMap<ScriptEntity, ScriptEntitySnapshot>,
            ) -> Result<(), ScriptError> {
                Ok(())
            }
        }

        let mut default_fields = BTreeMap::new();
        default_fields.insert("speed".to_string(), ScriptValue::F64(3.0));
        let manifest = ScriptModuleManifest {
            types: vec![
                ScriptTypeManifest {
                    type_name: "game::TestVelocity".to_string(),
                    kind: ScriptTypeKind::Component,
                    schema: PropertySchema::default(),
                    default_value: ScriptValue::Map(default_fields),
                    allow_multiple: false,
                    domain: ScriptComponentDomain::Shared,
                },
                ScriptTypeManifest {
                    type_name: "game::Test2dOnly".to_string(),
                    kind: ScriptTypeKind::Component,
                    schema: PropertySchema::default(),
                    default_value: ScriptValue::Unit,
                    allow_multiple: false,
                    domain: ScriptComponentDomain::Only2D,
                },
                ScriptTypeManifest {
                    type_name: "game::Test3dOnly".to_string(),
                    kind: ScriptTypeKind::Component,
                    schema: PropertySchema::default(),
                    default_value: ScriptValue::Unit,
                    allow_multiple: false,
                    domain: ScriptComponentDomain::Only3D,
                },
                ScriptTypeManifest {
                    type_name: "game::TestBehavior".to_string(),
                    kind: ScriptTypeKind::Behavior,
                    schema: PropertySchema::default(),
                    default_value: ScriptValue::Unit,
                    allow_multiple: false,
                    domain: ScriptComponentDomain::Shared,
                },
            ],
        };

        let mut host = EngineHost::new(EditorConfig::default()).unwrap();
        host.app
            .as_mut()
            .unwrap()
            .world_mut()
            .resource_mut::<ScriptHost>()
            .unwrap()
            .add_runtime(Box::new(MockRuntime { manifest }));

        // ECS script component is listed as a normal addable component; raw ScriptData and
        // behaviors are not.
        let inspected = host.inspect_selected().unwrap();
        assert!(
            !inspected
                .addable_components
                .iter()
                .any(|c| c.type_name == TYPE_NAME_SCRIPT_DATA)
        );
        assert!(
            !inspected
                .addable_components
                .iter()
                .any(|c| c.type_name == "game::TestBehavior")
        );
        let vel_entry = inspected
            .addable_components
            .iter()
            .find(|c| c.type_name == "game::TestVelocity")
            .expect("ECS script component should appear in addable_components");
        assert_eq!(vel_entry.display_name, "TestVelocity");
        assert_eq!(vel_entry.domain, ComponentDomain::Shared);
        assert!(inspected.script_schemas.contains_key("game::TestBehavior"));
        assert!(inspected.script_schemas.contains_key("game::TestVelocity"));

        // Built-in 2D/3D domains and viewport_mode snapshot stay in sync with mode switches.
        assert_eq!(inspected.viewport_mode, ViewportMode::Mode2D);
        let cam2d_entry = inspected
            .addable_components
            .iter()
            .find(|c| c.type_name == TYPE_NAME_CAMERA_2D)
            .expect("Camera2d should be addable");
        assert_eq!(cam2d_entry.domain, ComponentDomain::Only2D);
        let cam3d_entry = inspected
            .addable_components
            .iter()
            .find(|c| c.type_name == replicant::scene::TYPE_NAME_CAMERA)
            .expect("3D Camera should be addable");
        assert_eq!(cam3d_entry.domain, ComponentDomain::Only3D);
        assert!(vel_entry.domain.matches_viewport(ViewportMode::Mode2D));
        assert!(vel_entry.domain.matches_viewport(ViewportMode::Mode3D));

        // Scoped script components propagate their manifest domain into addable_components.
        let comp2d_entry = inspected
            .addable_components
            .iter()
            .find(|c| c.type_name == "game::Test2dOnly")
            .expect("2D-scoped script component should be addable");
        assert_eq!(comp2d_entry.domain, ComponentDomain::Only2D);
        let comp3d_entry = inspected
            .addable_components
            .iter()
            .find(|c| c.type_name == "game::Test3dOnly")
            .expect("3D-scoped script component should be addable");
        assert_eq!(comp3d_entry.domain, ComponentDomain::Only3D);

        host.set_viewport_mode(ViewportMode::Mode3D);
        let inspected_3d = host.inspect_selected().unwrap();
        assert_eq!(inspected_3d.viewport_mode, ViewportMode::Mode3D);
        host.set_viewport_mode(ViewportMode::Mode2D);

        // Adding via add_component_to_selected works just like any built-in component and is undoable.
        host.add_component_to_selected("game::TestVelocity").unwrap();
        let after_add = host.inspect_selected().unwrap();
        assert!(
            after_add
                .script_data
                .as_ref()
                .is_some_and(|sd| sd.components.contains_key("game::TestVelocity"))
        );
        assert!(
            !after_add
                .addable_components
                .iter()
                .any(|c| c.type_name == "game::TestVelocity")
        );

        host.undo().unwrap();
        let after_undo = host.inspect_selected().unwrap();
        assert!(
            after_undo
                .addable_components
                .iter()
                .any(|c| c.type_name == "game::TestVelocity")
        );

        host.shutdown();
    }

    #[test]
    fn entity_presets_respect_domains_and_spawn_3d_entities_with_badges_and_undo() {
        assert_eq!(EntityPreset::Empty.domain(), ComponentDomain::Shared);
        assert!(EntityPreset::Empty.domain().matches_viewport(ViewportMode::Mode2D));
        assert!(EntityPreset::Empty.domain().matches_viewport(ViewportMode::Mode3D));

        assert_eq!(EntityPreset::Sprite2d.domain(), ComponentDomain::Only2D);
        assert!(EntityPreset::Sprite2d.domain().matches_viewport(ViewportMode::Mode2D));
        assert!(!EntityPreset::Sprite2d.domain().matches_viewport(ViewportMode::Mode3D));

        assert_eq!(EntityPreset::Camera3d.domain(), ComponentDomain::Only3D);
        assert_eq!(EntityPreset::DirectionalLight.domain(), ComponentDomain::Only3D);
        assert_eq!(EntityPreset::PointLight3d.domain(), ComponentDomain::Only3D);
        assert_eq!(EntityPreset::SpotLight3d.domain(), ComponentDomain::Only3D);
        assert!(!EntityPreset::Camera3d.domain().matches_viewport(ViewportMode::Mode2D));
        assert!(EntityPreset::Camera3d.domain().matches_viewport(ViewportMode::Mode3D));

        let mut host = EngineHost::new(EditorConfig::default()).unwrap();
        host.set_viewport_mode(ViewportMode::Mode3D);

        let cam_e = host.spawn_preset(EntityPreset::Camera3d, None).unwrap().unwrap();
        let dir_e = host
            .spawn_preset(EntityPreset::DirectionalLight, None)
            .unwrap()
            .unwrap();
        let pt_e = host
            .spawn_preset(EntityPreset::PointLight3d, None)
            .unwrap()
            .unwrap();
        let spot_e = host
            .spawn_preset(EntityPreset::SpotLight3d, None)
            .unwrap()
            .unwrap();

        let rows = host.hierarchy_snapshot(&HashSet::new());
        assert_eq!(
            rows.iter().find(|r| r.entity == cam_e).unwrap().kind,
            EntityKind::Camera3d
        );
        assert_eq!(
            rows.iter().find(|r| r.entity == dir_e).unwrap().kind,
            EntityKind::Light3d
        );
        assert_eq!(
            rows.iter().find(|r| r.entity == pt_e).unwrap().kind,
            EntityKind::Light3d
        );
        assert_eq!(
            rows.iter().find(|r| r.entity == spot_e).unwrap().kind,
            EntityKind::Light3d
        );

        host.undo().unwrap();
        let rows_after_undo = host.hierarchy_snapshot(&HashSet::new());
        assert!(!rows_after_undo.iter().any(|r| r.entity == spot_e));

        host.shutdown();
    }

    #[test]
    fn validate_script_rename_target_enforces_extension_and_identifier() {
        assert_eq!(
            validate_script_rename_target("rs", "enemy_ai").unwrap(),
            "enemy_ai.rs"
        );
        assert_eq!(
            validate_script_rename_target("rs", "enemy_ai.rs").unwrap(),
            "enemy_ai.rs"
        );
        assert!(validate_script_rename_target("rs", "").is_err());
        assert!(validate_script_rename_target("rs", "lib.rs").is_err());
        assert!(validate_script_rename_target("rs", "main").is_err());
        assert!(validate_script_rename_target("rs", "123bad").is_err());
        assert!(validate_script_rename_target("rs", "a/b").is_err());
        assert!(validate_script_rename_target("rs", "enemy.wasm").is_err());
        assert_eq!(
            validate_script_rename_target("wasm", "game-mod").unwrap(),
            "game-mod.wasm"
        );
    }

    #[test]
    fn rename_in_scripts_lib_updates_mod_and_qualified_refs() {
        let dir = std::env::temp_dir().join(format!("replicant_rename_lib_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let lib_path = dir.join("lib.rs");
        std::fs::write(
            &lib_path,
            "mod enemy;\nmod my_enemy;\npub mod enemy;\nfn reg(app: &mut App) {\n    app.register::<enemy::Enemy>();\n    app.register::<my_enemy::Other>();\n}\n",
        )
        .unwrap();

        rename_in_scripts_lib(&lib_path, "enemy", "boss").unwrap();
        let updated = std::fs::read_to_string(&lib_path).unwrap();
        assert_eq!(
            updated,
            "mod boss;\nmod my_enemy;\npub mod boss;\nfn reg(app: &mut App) {\n    app.register::<boss::Enemy>();\n    app.register::<my_enemy::Other>();\n}\n"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn clamp_script_value_to_schema_clamps_default_bounds() {
        use std::collections::BTreeMap;
        use replicant::script_sdk::PropertyFieldDesc;

        let mut map = BTreeMap::new();
        map.insert("cooldown".to_string(), ScriptValue::F64(0.0));
        map.insert("max_stacks".to_string(), ScriptValue::I64(0));
        map.insert("charges".to_string(), ScriptValue::U64(99));
        map.insert(
            "opt_delay".to_string(),
            ScriptValue::Option(Some(Box::new(ScriptValue::F64(0.0)))),
        );
        let mut val = ScriptValue::Map(map);

        let schema = PropertySchema {
            fields: vec![
                PropertyFieldDesc {
                    name: "cooldown".to_string(),
                    display_name: "Cooldown (s)".to_string(),
                    kind: PropertyKind::F64 {
                        min: Some(0.1),
                        max: Some(10.0),
                        step: Some(0.1),
                    },
                },
                PropertyFieldDesc {
                    name: "max_stacks".to_string(),
                    display_name: "Max Stacks".to_string(),
                    kind: PropertyKind::I64 {
                        min: Some(1),
                        max: Some(5),
                    },
                },
                PropertyFieldDesc {
                    name: "charges".to_string(),
                    display_name: "Charges".to_string(),
                    kind: PropertyKind::U64 {
                        min: Some(1),
                        max: Some(10),
                    },
                },
                PropertyFieldDesc {
                    name: "opt_delay".to_string(),
                    display_name: "Delay".to_string(),
                    kind: PropertyKind::Option(Box::new(PropertyKind::F64 {
                        min: Some(0.25),
                        max: Some(5.0),
                        step: None,
                    })),
                },
            ],
        };

        clamp_script_value_to_schema(&mut val, &schema);
        let ScriptValue::Map(map) = val else {
            panic!("expected map");
        };
        assert_eq!(map.get("cooldown"), Some(&ScriptValue::F64(0.1)));
        assert_eq!(map.get("max_stacks"), Some(&ScriptValue::I64(1)));
        assert_eq!(map.get("charges"), Some(&ScriptValue::U64(10)));
        assert_eq!(
            map.get("opt_delay"),
            Some(&ScriptValue::Option(Some(Box::new(ScriptValue::F64(0.25)))))
        );
    }

    #[test]
    fn validate_scene_rename_target_enforces_compound_extension_and_chars() {
        assert_eq!(
            validate_scene_rename_target("level_2").unwrap(),
            "level_2.rscene.ron"
        );
        assert_eq!(
            validate_scene_rename_target("  boss_arena.rscene.ron  ").unwrap(),
            "boss_arena.rscene.ron"
        );
        assert_eq!(
            validate_scene_rename_target("Menu.RSCENE.RON").unwrap(),
            "Menu.rscene.ron"
        );
        assert!(validate_scene_rename_target("").is_err());
        assert!(validate_scene_rename_target("   ").is_err());
        assert!(validate_scene_rename_target(".rscene.ron").is_err());
        assert!(validate_scene_rename_target("../evil").is_err());
        assert!(validate_scene_rename_target("sub/scene").is_err());
        assert!(validate_scene_rename_target("level.ron").is_err());
        assert!(validate_scene_rename_target("bad:name").is_err());
    }

    #[test]
    fn rename_unsaved_and_saved_scenes_updates_tabs_disk_and_manifest() {
        let temp_root = std::env::temp_dir().join(format!(
            "replicant_scene_rename_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&temp_root);
        std::fs::create_dir_all(&temp_root).unwrap();

        let proj = LoadedProject::create(&temp_root, "RenameProj", ProjectTemplate::Empty).unwrap();
        let mut host = EngineHost::new(EditorConfig {
            graphics: GraphicsConfig::default(),
            spawn_demo_scene: false,
            initial_project: Some(proj.clone()),
            ..EditorConfig::default()
        })
        .unwrap();

        // 1. Rename unsaved tab and confirm default_scene_path reflects it.
        let untitled_id = host.add_new_scene_named(Some("Temp Name")).unwrap();
        assert_eq!(
            host.scene_tabs().iter().find(|t| t.scene_id == untitled_id).unwrap().title,
            "Temp Name"
        );
        assert!(host.rename_scene(untitled_id, "").is_err());
        assert!(host.rename_scene(untitled_id, "bad/name").is_err());
        assert_eq!(host.rename_scene(untitled_id, "Level One").unwrap(), None);
        assert_eq!(
            host.scene_tabs().iter().find(|t| t.scene_id == untitled_id).unwrap().title,
            "Level One"
        );
        let default_path = host.default_scene_path().unwrap();
        assert_eq!(
            default_path.file_name().and_then(|n| n.to_str()),
            Some("level_one.rscene.ron")
        );

        // 2. Save scene, make it dirty, then rename and verify disk + dirty state preserved.
        host.save_scene_to_path(&default_path).unwrap();
        host.spawn_preset(EntityPreset::Empty, None).unwrap();
        assert!(host.is_dirty());

        let renamed = host
            .rename_scene(untitled_id, "stage_alpha")
            .unwrap()
            .expect("saved rename should return new path");
        assert_eq!(
            renamed.file_name().and_then(|n| n.to_str()),
            Some("stage_alpha.rscene.ron")
        );
        assert!(!default_path.exists());
        assert!(renamed.is_file());
        assert!(host.is_dirty());
        let tab = host
            .scene_tabs()
            .into_iter()
            .find(|t| t.scene_id == untitled_id)
            .unwrap();
        assert_eq!(tab.title, "stage_alpha");
        assert_eq!(tab.path.as_deref(), Some(renamed.as_path()));

        // 3. Case-only rename works safely.
        let case_renamed = host
            .rename_scene(untitled_id, "Stage_Alpha")
            .unwrap()
            .expect("case-only rename should succeed");
        assert_eq!(
            case_renamed.file_name().and_then(|n| n.to_str()),
            Some("Stage_Alpha.rscene.ron")
        );

        // 4. Collision rejected.
        let other = proj.scenes_dir().join("other.rscene.ron");
        std::fs::write(&other, "(version: 1, entities: [])").unwrap();
        assert!(host.rename_scene(untitled_id, "other").is_err());

        // 5. Renaming via rename_scene_file updates open tab and project default_scene.
        let default_abs = proj.default_scene_abs_path().unwrap();
        if !default_abs.exists() {
            std::fs::write(&default_abs, "(version: 1, entities: [])").unwrap();
        }
        let rel_default = default_abs.strip_prefix(proj.assets_dir()).unwrap();
        let renamed_default = host.rename_scene_file(rel_default, "intro").unwrap();
        assert_eq!(
            renamed_default.file_name().and_then(|n| n.to_str()),
            Some("intro.rscene.ron")
        );
        assert_eq!(
            host.active_project()
                .and_then(|p| p.manifest().default_scene.as_deref()),
            Some(Path::new("scenes/intro.rscene.ron"))
        );

        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn delete_scene_file_removes_file_closes_tab_and_clears_default() {
        let temp_root = std::env::temp_dir().join(format!(
            "replicant_editor_delete_scene_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&temp_root);
        std::fs::create_dir_all(&temp_root).unwrap();

        let proj = LoadedProject::create(&temp_root, "DeleteSceneTest", ProjectTemplate::Empty).unwrap();
        let mut host = EngineHost::new(EditorConfig {
            graphics: GraphicsConfig::default(),
            spawn_demo_scene: false,
            initial_project: Some(proj.clone()),
            ..EditorConfig::default()
        })
        .unwrap();

        // Path traversal and non-scene files are rejected.
        assert!(host.delete_scene_file(Path::new("../escape.rscene.ron")).is_err());
        let txt_path = proj.assets_dir().join("notes.txt");
        std::fs::write(&txt_path, "hello").unwrap();
        assert!(host.delete_scene_file(Path::new("notes.txt")).is_err());
        assert!(txt_path.exists());

        // Deleting a non-default scene removes the file and closes its open tab.
        let extra_path = proj.scenes_dir().join("extra.rscene.ron");
        std::fs::write(&extra_path, "(version: 1, entities: [])").unwrap();
        let extra_rel = extra_path.strip_prefix(proj.assets_dir()).unwrap();
        host.open_asset_scene(extra_rel).unwrap();
        assert!(host.tabs.iter().any(|t| t.path.as_deref() == Some(extra_path.as_path())));

        host.delete_scene_file(extra_rel).unwrap();
        assert!(!extra_path.exists());
        assert!(!host.tabs.iter().any(|t| t.path.as_deref() == Some(extra_path.as_path())));

        // Deleting the default scene clears manifest.default_scene.
        let default_abs = proj.default_scene_abs_path().unwrap();
        if !default_abs.exists() {
            std::fs::write(&default_abs, "(version: 1, entities: [])").unwrap();
        }
        let rel_default = default_abs.strip_prefix(proj.assets_dir()).unwrap();
        host.delete_scene_file(rel_default).unwrap();
        assert!(!default_abs.exists());
        assert_eq!(
            host.active_project()
                .and_then(|p| p.manifest().default_scene.as_deref()),
            None
        );

        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn p2_pie_tracks_script_scene_transition_and_cancels_when_stopped_mid_load() {
        use replicant::SceneLoadOptions;

        let temp_root = std::env::temp_dir().join(format!(
            "replicant_editor_p2_pie_transition_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&temp_root);
        let scenes_dir = temp_root.join("scenes");
        std::fs::create_dir_all(&scenes_dir).unwrap();

        let level2_ron = r#"(
            version: 1,
            resources: {},
            entities: [
                (
                    id: 1,
                    components: {
                        "replicant::Name": "PieLevel2Entity",
                        "replicant::Transform": {
                            "translation": [3.0, 4.0, 0.0],
                            "rotation": [0.0, 0.0, 0.0, 1.0],
                            "scale": [1.0, 1.0, 1.0],
                        },
                    },
                ),
            ],
        )"#;
        std::fs::write(scenes_dir.join("level_2.rscene.ron"), level2_ron).unwrap();

        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (64, 64),
            assets_root: Some(temp_root.clone()),
            spawn_demo_scene: true,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        let edit_scene = host.edit_scene_id();

        // 1. Enter PIE and request a PIE-tagged transition to scenes/level_2.rscene.ron.
        host.enter_play_mode().expect("enter_play_mode");
        let pie_initial = host.pie_scene_id().expect("pie_scene_id");
        let session_tag = host
            .app
            .as_ref()
            .unwrap()
            .world()
            .resource::<ActivePlaySession>()
            .and_then(ActivePlaySession::session_tag)
            .expect("ActivePlaySession should be set during PIE");

        let (_req, expected_target) = host
            .app
            .as_mut()
            .unwrap()
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .request_transition_str(
                Some(pie_initial),
                "scenes/level_2.rscene.ron",
                SceneLoadOptions::default().with_unknown_policy(UnknownTypePolicy::Warn),
                Some(session_tag),
            )
            .expect("request PIE transition");

        for _ in 0..10 {
            host.step_frame().expect("step_frame during PIE transition");
        }

        // PIE state must have updated to the newly transitioned scene and camera layer.
        assert_eq!(host.pie_scene_id(), Some(expected_target));
        let hierarchy = host.hierarchy_snapshot(&HashSet::new());
        assert!(
            hierarchy.iter().any(|e| e.name == "PieLevel2Entity"),
            "expected PieLevel2Entity in PIE hierarchy, got {hierarchy:?}"
        );

        // Stopping PIE must unload the transitioned scene and restore the untouched Edit scene.
        host.stop_play_mode().expect("stop_play_mode");
        assert_eq!(host.pie_scene_id(), None);
        assert_eq!(host.edit_scene_id(), edit_scene);
        {
            let mgr = host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<SceneManager>()
                .unwrap();
            assert!(!mgr.is_alive(expected_target));
            assert_eq!(mgr.active_scene(), Some(edit_scene));
        }

        // 2. Enter PIE again, start a transition, and stop PIE IMMEDIATELY before it finishes.
        host.enter_play_mode().expect("enter_play_mode 2");
        let pie_2 = host.pie_scene_id().expect("pie_scene_id 2");
        let session_tag_2 = host
            .app
            .as_ref()
            .unwrap()
            .world()
            .resource::<ActivePlaySession>()
            .and_then(ActivePlaySession::session_tag)
            .expect("ActivePlaySession 2");

        let (_req2, cancelled_target) = host
            .app
            .as_mut()
            .unwrap()
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .request_transition_str(
                Some(pie_2),
                "scenes/level_2.rscene.ron",
                SceneLoadOptions::default().with_unknown_policy(UnknownTypePolicy::Warn),
                Some(session_tag_2),
            )
            .expect("request PIE transition 2");

        // Stop PIE while the transition is still Loading.
        host.stop_play_mode().expect("stop_play_mode mid-load");
        for _ in 0..6 {
            host.step_frame().expect("step_frame after PIE stop");
        }

        // Cancelled target must never become active; Edit scene remains active.
        assert_eq!(host.editor_mode(), EditorMode::Edit);
        assert_eq!(host.pie_scene_id(), None);
        {
            let mgr = host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<SceneManager>()
                .unwrap();
            assert!(mgr.transition_state().is_idle());
            assert!(!mgr.is_alive(cancelled_target));
            assert_eq!(mgr.active_scene(), Some(edit_scene));
        }

        host.shutdown();
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn pie_gamepad_input_and_focus_release() {
        use replicant::{Axis2DSource, GamepadAxis, GamepadButton, InputBinding};

        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (256, 256),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        // Bind a 2D gamepad stick axis and a gamepad jump button.
        {
            let world = host.app.as_mut().unwrap().world_mut();
            let actions = world.resource_mut::<ActionMap>().unwrap();
            actions.bind_action(
                "jump",
                InputBinding::GamepadButton {
                    gamepad_id: None,
                    button: GamepadButton::South,
                },
            );
            actions.bind_axis_2d(
                "2d_movement",
                Axis2DSource::GamepadLeftStick { gamepad_id: None },
            );
        }

        host.enter_play_mode().expect("enter_play_mode");

        // Use a synthetic gamepad ID outside XInput slots (0..4) so the test is deterministic
        // even when a physical controller is connected on the test machine.
        const TEST_PAD_ID: u32 = 99;
        host.apply_pie_input_event(&InputEvent::GamepadConnected {
            gamepad_id: TEST_PAD_ID,
        });
        host.apply_pie_input_event(&InputEvent::GamepadButton {
            gamepad_id: TEST_PAD_ID,
            button: GamepadButton::South,
            pressed: true,
        });
        host.apply_pie_input_event(&InputEvent::GamepadAxis {
            gamepad_id: TEST_PAD_ID,
            axis: GamepadAxis::LeftStickX,
            value: 0.75,
        });

        // Before step_frame finishes, the button is JustPressed and the stick axis is active.
        {
            let world = host.app.as_ref().unwrap().world();
            let input = world.resource::<InputState>().unwrap();
            let actions = world.resource::<ActionMap>().unwrap();
            assert!(actions.is_action_just_pressed("jump", input));
            assert!(actions.is_action_down("jump", input));
            let move_axis = actions.axis_2d("2d_movement", input);
            assert!(
                move_axis[0] > 0.5,
                "expected positive LeftStickX, got {move_axis:?}"
            );
        }

        // Stepping a frame advances JustPressed -> Held while preserving the held stick value.
        host.step_frame().expect("step_frame in PIE");
        {
            let world = host.app.as_ref().unwrap().world();
            let input = world.resource::<InputState>().unwrap();
            let actions = world.resource::<ActionMap>().unwrap();
            assert!(!actions.is_action_just_pressed("jump", input));
            assert!(actions.is_action_down("jump", input));
            let move_axis = actions.axis_2d("2d_movement", input);
            assert!(
                move_axis[0] > 0.5,
                "expected LeftStickX to remain held, got {move_axis:?}"
            );
        }

        // Losing window focus releases held gamepad controls.
        host.set_pie_window_active(false);
        {
            let world = host.app.as_ref().unwrap().world();
            let input = world.resource::<InputState>().unwrap();
            let actions = world.resource::<ActionMap>().unwrap();
            assert!(!actions.is_action_down("jump", input));
            assert_eq!(actions.axis_2d("2d_movement", input), [0.0, 0.0]);
        }

        host.set_pie_window_active(true);
        host.stop_play_mode().expect("stop_play_mode");
        host.shutdown();
    }

    #[test]
    fn play_mode_collision_debug_toggle_respects_preference_and_restores_edit_state() {
        let mut host = EngineHost::new(EditorConfig {
            spawn_demo_scene: false,
            ..Default::default()
        })
        .expect("EngineHost::new");

        let debug_enabled = |h: &EngineHost| {
            h.app
                .as_ref()
                .unwrap()
                .world()
                .resource::<CollisionDebugConfig>()
                .unwrap()
                .enabled
        };

        assert!(host.show_colliders_in_play());
        assert!(debug_enabled(&host));

        // Disabling Play colliders before entering Play leaves Edit mode unchanged.
        host.set_show_colliders_in_play(false);
        assert!(!host.show_colliders_in_play());
        assert!(debug_enabled(&host));

        // Entering Play hides collision boxes; exiting restores Edit mode's state.
        host.enter_play_mode().expect("enter_play_mode");
        assert!(!debug_enabled(&host));

        // Toggling live during Play updates immediately.
        host.toggle_show_colliders_in_play();
        assert!(host.show_colliders_in_play());
        assert!(debug_enabled(&host));

        host.toggle_show_colliders_in_play();
        assert!(!host.show_colliders_in_play());
        assert!(!debug_enabled(&host));

        host.stop_play_mode().expect("stop_play_mode");
        assert!(debug_enabled(&host));

        host.shutdown();
    }

    #[test]
    fn debug_gizmo_shared_toggles_and_mode_overrides_apply_across_edit_and_play() {
        let mut host = EngineHost::new(EditorConfig {
            spawn_demo_scene: false,
            ..Default::default()
        })
        .expect("EngineHost::new");

        let flags = |h: &EngineHost| {
            let w = h.app.as_ref().unwrap().world();
            (
                w.resource::<CollisionDebugConfig>().unwrap().enabled,
                w.resource::<LightOccluderDebugConfig>().unwrap().enabled,
                w.resource::<PointLightDebugConfig>().unwrap().enabled,
                w.resource::<EditorGizmoState>().unwrap().show_camera_gizmos,
                w.resource::<AudioSystem>().unwrap().debug_draw_enabled,
            )
        };

        assert_eq!(flags(&host), (true, true, true, true, false));

        // Shared toggle updates current mode immediately and propagates to Play mode.
        host.set_debug_gizmo_shared(DebugGizmoCategory::LightOccluders, false);
        assert_eq!(flags(&host), (true, false, true, true, false));

        host.set_debug_gizmo_shared(DebugGizmoCategory::Audio, true);
        assert_eq!(flags(&host), (true, false, true, true, true));

        // Play override turns lights and audio off in Play only.
        host.set_debug_gizmo_override(DebugGizmoMode::Play, DebugGizmoCategory::Lights, Some(false));
        host.set_debug_gizmo_override(DebugGizmoMode::Play, DebugGizmoCategory::Audio, Some(false));
        assert_eq!(flags(&host), (true, false, true, true, true));

        host.enter_play_mode().expect("enter_play_mode");
        assert_eq!(flags(&host), (true, false, false, false, false));

        // Clearing Play overrides restores inheritance from Shared (lights & audio back on, occluders still off).
        host.clear_debug_gizmo_overrides(DebugGizmoMode::Play);
        assert_eq!(flags(&host), (true, false, true, false, true));

        host.stop_play_mode().expect("stop_play_mode");
        assert_eq!(flags(&host), (true, false, true, true, true));

        host.shutdown();
    }

    #[test]
    fn spawn_sprite_from_asset_loads_texture_and_renders_sprite() {
        const PNG_1X1: &[u8] = &[
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
            0x00, 0x1F, 0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x44, 0x41, 0x54, 0x78,
            0x9C, 0x63, 0xF8, 0xCF, 0xC0, 0xF0, 0x1F, 0x00, 0x05, 0x00, 0x01, 0xFF, 0x89, 0x99,
            0x3D, 0x1D, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];

        let tmp_dir = std::env::temp_dir().join(format!(
            "replicant_editor_sprite_tex_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("create temp assets dir");
        std::fs::write(tmp_dir.join("knight.png"), PNG_1X1).expect("write knight.png");

        let mut host = EngineHost::new(EditorConfig {
            assets_root: Some(tmp_dir.clone()),
            spawn_demo_scene: false,
            ..Default::default()
        })
        .expect("EngineHost::new");

        let entity = host
            .spawn_sprite_from_asset(Path::new("knight.png"))
            .expect("spawn_sprite_from_asset")
            .expect("spawned entity");

        let tex_id = host
            .app
            .as_ref()
            .unwrap()
            .world()
            .get::<Sprite>(entity)
            .and_then(|s| s.texture.as_ref().map(|h| h.id()))
            .expect("spawned Sprite should hold a TextureAsset handle");

        let mut loaded = false;
        for _ in 0..40 {
            host.step_frame().expect("step_frame");
            let server = host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<AssetServer>()
                .unwrap();
            if server.get(tex_id).is_some() {
                loaded = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(loaded, "knight.png TextureAsset should load in EngineHost");

        // Step one more frame so extract_sprites_2d_system submits the loaded sprite.
        host.step_frame().expect("step_frame after load");
        let stats = *host
            .app
            .as_ref()
            .unwrap()
            .world()
            .resource::<replicant::SpriteExtractionStats>()
            .unwrap();
        assert_eq!(stats.submitted_sprites, 1);

        host.shutdown();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn set_sprite_texture_swaps_clears_and_undoes_cleanly() {
        const PNG_1X1: &[u8] = &[
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
            0x00, 0x1F, 0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x44, 0x41, 0x54, 0x78,
            0x9C, 0x63, 0xF8, 0xCF, 0xC0, 0xF0, 0x1F, 0x00, 0x05, 0x00, 0x01, 0xFF, 0x89, 0x99,
            0x3D, 0x1D, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];

        let tmp_dir = std::env::temp_dir().join(format!(
            "replicant_editor_swap_tex_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(tmp_dir.join("sprites")).expect("create sprites subdir");
        std::fs::write(tmp_dir.join("knight.png"), PNG_1X1).expect("write knight.png");
        std::fs::write(tmp_dir.join("sprites/orc.png"), PNG_1X1).expect("write orc.png");
        std::fs::write(tmp_dir.join("notes.txt"), b"ignore").expect("write notes.txt");

        let mut host = EngineHost::new(EditorConfig {
            assets_root: Some(tmp_dir.clone()),
            spawn_demo_scene: false,
            ..Default::default()
        })
        .expect("EngineHost::new");

        assert_eq!(
            host.list_texture_assets(),
            vec!["knight.png".to_string(), "sprites/orc.png".to_string()]
        );

        let entity = host
            .spawn_sprite_from_asset(Path::new("knight.png"))
            .expect("spawn_sprite_from_asset")
            .expect("spawned entity");
        assert_eq!(
            host.inspect_selected()
                .and_then(|i| i.sprite_texture_path)
                .as_deref(),
            Some("knight.png")
        );

        // Swap to a different image asset and verify undo/redo.
        host.set_sprite_texture(entity, Some("sprites/orc.png"))
            .expect("swap texture");
        assert_eq!(
            host.inspect_selected()
                .and_then(|i| i.sprite_texture_path)
                .as_deref(),
            Some("sprites/orc.png")
        );
        host.undo().expect("undo swap");
        assert_eq!(
            host.inspect_selected()
                .and_then(|i| i.sprite_texture_path)
                .as_deref(),
            Some("knight.png")
        );
        host.redo().expect("redo swap");
        assert_eq!(
            host.inspect_selected()
                .and_then(|i| i.sprite_texture_path)
                .as_deref(),
            Some("sprites/orc.png")
        );

        // Clear back to a solid-color sprite and verify undo restores a textured sprite.
        host.set_sprite_texture(entity, None)
            .expect("clear texture");
        assert_eq!(
            host.inspect_selected().and_then(|i| i.sprite_texture_path),
            None
        );
        assert!(
            host.inspect_selected()
                .and_then(|i| i.sprite)
                .is_some_and(|s| s.texture.is_none())
        );

        host.undo().expect("undo clear");
        assert!(
            host.inspect_selected()
                .and_then(|i| i.sprite)
                .is_some_and(|s| s.texture.is_some())
        );

        host.shutdown();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn editor_sprite_size_and_picking_match_texture_and_game_camera_ppu() {
        let mut png_bytes = Vec::new();
        {
            let img = image::RgbaImage::from_pixel(64, 96, image::Rgba([255, 0, 0, 255]));
            img.write_to(
                &mut std::io::Cursor::new(&mut png_bytes),
                image::ImageFormat::Png,
            )
            .expect("encode 64x96 png");
        }

        let tmp_dir = std::env::temp_dir().join(format!(
            "replicant_editor_sprite_size_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("create temp assets dir");
        std::fs::write(tmp_dir.join("knight.png"), &png_bytes).expect("write knight.png");

        let mut host = EngineHost::new(EditorConfig {
            assets_root: Some(tmp_dir.clone()),
            spawn_demo_scene: false,
            ..Default::default()
        })
        .expect("EngineHost::new");

        let entity = host
            .spawn_sprite_from_asset(Path::new("knight.png"))
            .expect("spawn_sprite_from_asset")
            .expect("spawned entity");

        let tex_id = host
            .app
            .as_ref()
            .unwrap()
            .world()
            .get::<Sprite>(entity)
            .and_then(|s| s.texture.as_ref().map(|h| h.id()))
            .expect("sprite texture handle");

        let mut loaded = false;
        for _ in 0..40 {
            host.step_frame().expect("step_frame");
            if host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<AssetServer>()
                .unwrap()
                .get(tex_id)
                .is_some()
            {
                loaded = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(loaded, "64x96 knight.png should load");

        // With no game camera, EditorCamera2d defaults to 32 PPU -> 64x96 px = 2.0 x 3.0 world units.
        let resolved_32 = host
            .inspect_selected()
            .and_then(|i| i.sprite_resolved_size)
            .expect("resolved size");
        assert!((resolved_32 - Vec2::new(2.0, 3.0)).length() < 1e-4, "got {resolved_32:?}");

        // Picking outside the old 1x1 fallback (at y=1.2) must still hit the 2x3 sprite.
        let world = host.app.as_ref().unwrap().world();
        let layer = world.resource::<EditorCamera2d>().unwrap().render_layers;
        assert_eq!(
            pick_entity_2d_in_layers(world, Vec2::new(0.8, 1.2), 0.2, layer),
            Some(entity)
        );

        // Adding a game Camera2d with 64 PPU makes Edit mode match Play mode: 64x96 px = 1.0 x 1.5 units.
        let edit_scene = host.edit_scene_id();
        {
            let world = host.app.as_mut().unwrap().world_mut();
            let cam_e = spawn_spatial(world, Transform::IDENTITY);
            world
                .add_component(cam_e, Camera2d::pixels_per_unit(64.0, 1.0))
                .unwrap();
            if let Some(mut mgr) = world.remove_resource::<SceneManager>() {
                let _ = mgr.register_entity(world, cam_e, edit_scene);
                world.insert_resource(mgr);
            }
        }
        host.step_frame().expect("step_frame with game camera");

        let resolved_64 = host
            .inspect_selected()
            .and_then(|i| i.sprite_resolved_size)
            .expect("resolved size with 64 PPU camera");
        assert!((resolved_64 - Vec2::new(1.0, 1.5)).length() < 1e-4, "got {resolved_64:?}");

        host.shutdown();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn import_spawn_assign_and_pick_svg_sprite_in_editor() {
        const SVG_CIRCLE: &str = r##"
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">
                <circle cx="100" cy="100" r="80" fill="#14b8a6"/>
            </svg>
        "##;
        const SVG_STAR: &str = r##"
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
                <rect x="10" y="10" width="80" height="80" fill="#f59e0b"/>
            </svg>
        "##;

        let tmp_root = std::env::temp_dir().join(format!(
            "replicant_editor_svg_import_test_{}",
            std::process::id()
        ));
        let ext_dir = tmp_root.join("external");
        let assets_dir = tmp_root.join("assets");
        let _ = std::fs::remove_dir_all(&tmp_root);
        std::fs::create_dir_all(&ext_dir).unwrap();
        std::fs::create_dir_all(&assets_dir).unwrap();
        std::fs::write(ext_dir.join("badge.svg"), SVG_CIRCLE).unwrap();
        std::fs::write(ext_dir.join("alt.svg"), SVG_STAR).unwrap();

        let mut host = EngineHost::new(EditorConfig {
            assets_root: Some(assets_dir.clone()),
            spawn_demo_scene: false,
            ..Default::default()
        })
        .expect("EngineHost::new");

        // 1. Import external .svg files into project assets/icons/.
        let imported = host
            .import_asset_files(
                &[ext_dir.join("badge.svg"), ext_dir.join("alt.svg")],
                Path::new("icons"),
            )
            .expect("import_asset_files");
        assert_eq!(imported.len(), 2);
        assert_eq!(
            host.list_svg_assets(),
            vec!["icons/alt.svg".to_string(), "icons/badge.svg".to_string()]
        );

        // Verify AssetBrowser recognizes .svg as AssetKind::Svg.
        let entries = host.list_assets_dir(Path::new("icons"));
        assert!(entries.iter().any(|e| e.name == "badge.svg" && e.kind == AssetKind::Svg));

        // 2. Spawn unified 2D Sprite from imported SVG asset.
        let entity = host
            .spawn_svg_from_asset(Path::new("icons/badge.svg"))
            .expect("spawn_svg_from_asset")
            .expect("entity spawned");
        assert_eq!(
            host.inspect_selected().and_then(|i| i.sprite_texture_path),
            Some("icons/badge.svg".to_string())
        );

        let svg_id = host
            .app
            .as_ref()
            .unwrap()
            .world()
            .get::<Sprite>(entity)
            .and_then(|s| s.svg.as_ref())
            .map(|h| h.id())
            .expect("Sprite.svg handle");

        let mut loaded = false;
        for _ in 0..30 {
            host.step_frame().expect("step_frame");
            if host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<AssetServer>()
                .unwrap()
                .get::<replicant::assets::SvgAsset>(svg_id)
                .is_some()
            {
                loaded = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(loaded, "imported badge.svg should load as SvgAsset");

        // 3. 2D viewport picking hits the loaded 2x2 SVG Sprite entity.
        let world = host.app.as_ref().unwrap().world();
        let layer = world.resource::<EditorCamera2d>().unwrap().render_layers;
        assert_eq!(
            pick_entity_2d_in_layers(world, Vec2::new(0.5, 0.5), 0.1, layer),
            Some(entity)
        );

        // 4. Swap SVG asset via unified Sprite Inspector API (`set_sprite_texture`), undo, and clear.
        host.set_sprite_texture(entity, Some("icons/alt.svg")).unwrap();
        assert_eq!(
            host.inspect_selected().and_then(|i| i.sprite_texture_path),
            Some("icons/alt.svg".to_string())
        );
        host.undo().unwrap();
        assert_eq!(
            host.inspect_selected().and_then(|i| i.sprite_texture_path),
            Some("icons/badge.svg".to_string())
        );
        host.set_sprite_texture(entity, None).unwrap();
        assert_eq!(host.inspect_selected().and_then(|i| i.sprite_texture_path), None);

        host.shutdown();
        let _ = std::fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn phase1_entity_focus_nested_navigation_breadcrumbs_and_camera_restore() {
        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (64, 64),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        let player = host
            .spawn_preset(EntityPreset::Empty, None)
            .unwrap()
            .unwrap();
        let weapons = host
            .spawn_preset(EntityPreset::Empty, Some(player))
            .unwrap()
            .unwrap();
        let primary = host
            .spawn_preset(EntityPreset::Sprite2d, Some(weapons))
            .unwrap()
            .unwrap();
        let unrelated = host
            .spawn_preset(EntityPreset::Empty, None)
            .unwrap()
            .unwrap();

        {
            let world = host.app.as_mut().unwrap().world_mut();
            world.add_component(player, Name::new("Player")).unwrap();
            world.add_component(weapons, Name::new("Weapons")).unwrap();
            world.add_component(primary, Name::new("Primary")).unwrap();
        }
        host.active_tab_mut().undo.clear();
        assert!(!host.can_undo());

        // Set outer-scene camera & selection before entering focus.
        {
            let cam = host
                .app
                .as_mut()
                .unwrap()
                .world_mut()
                .resource_mut::<EditorCamera2d>()
                .unwrap();
            cam.center = Vec2::new(12.0, -4.0);
            cam.zoom = 1.5;
        }
        host.select_entity(Some(player));

        // Enter depth 1: Player.
        host.focus_selected_entity().unwrap();
        assert!(host.is_in_focus_mode());
        assert_eq!(host.focus_depth(), 1);
        assert_eq!(host.focus_root(), Some(player));
        assert_eq!(host.focus_policy(), Some(&FocusEditPolicy::EditScene));
        assert!(!host.can_undo(), "focus navigation must not push undo entries");
        assert_eq!(
            host.app
                .as_ref()
                .unwrap()
                .world()
                .resource::<EditorFocusState>()
                .unwrap()
                .root,
            Some(player)
        );

        // Cannot focus an unrelated entity outside the current focus subtree.
        assert!(host.enter_entity_focus(unrelated).is_err());

        // Move camera at depth 1, then drill into depth 2 (Weapons) and depth 3 (Primary).
        {
            let cam = host
                .app
                .as_mut()
                .unwrap()
                .world_mut()
                .resource_mut::<EditorCamera2d>()
                .unwrap();
            cam.center = Vec2::new(3.0, 2.0);
            cam.zoom = 2.5;
        }
        host.select_entity(Some(weapons));
        host.enter_entity_focus(weapons).unwrap();
        assert_eq!(host.focus_depth(), 2);
        assert_eq!(host.focus_root(), Some(weapons));

        {
            let cam = host
                .app
                .as_mut()
                .unwrap()
                .world_mut()
                .resource_mut::<EditorCamera2d>()
                .unwrap();
            cam.center = Vec2::new(0.5, -0.5);
            cam.zoom = 4.0;
        }
        host.enter_entity_focus(primary).unwrap();
        assert_eq!(host.focus_depth(), 3);
        assert_eq!(host.focus_root(), Some(primary));

        // Verify breadcrumb snapshot at depth 3.
        let crumbs = host.focus_breadcrumbs();
        assert!(crumbs.is_focused());
        assert_eq!(crumbs.items.len(), 4);
        let labels: Vec<&str> = crumbs.items.iter().map(|i| i.label.as_str()).collect();
        assert_eq!(labels, vec!["Scene 1", "Player", "Weapons", "Primary"]);
        assert!(crumbs.items[3].is_current);
        assert!(!crumbs.items[0].is_current);

        // Pop directly to depth 1 (Player) via breadcrumb jump: restores depth 1 camera & selection.
        assert!(host.pop_entity_focus_to(1));
        assert_eq!(host.focus_depth(), 1);
        assert_eq!(host.focus_root(), Some(player));
        assert_eq!(host.selected_entity(), Some(weapons));
        {
            let cam = host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<EditorCamera2d>()
                .unwrap();
            assert_eq!(cam.center, Vec2::new(3.0, 2.0));
            assert_eq!(cam.zoom, 2.5);
        }

        // Pop final level back to full scene: restores outer-scene camera & selection.
        assert!(host.exit_entity_focus());
        assert!(!host.is_in_focus_mode());
        assert_eq!(host.focus_depth(), 0);
        assert_eq!(host.focus_root(), None);
        assert_eq!(host.selected_entity(), Some(player));
        assert_eq!(
            host.app
                .as_ref()
                .unwrap()
                .world()
                .resource::<EditorFocusState>()
                .unwrap()
                .root,
            None
        );
        {
            let cam = host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<EditorCamera2d>()
                .unwrap();
            assert_eq!(cam.center, Vec2::new(12.0, -4.0));
            assert_eq!(cam.zoom, 1.5);
        }
        assert!(!host.exit_entity_focus());
        assert!(!host.can_undo(), "exiting focus must not push undo entries");

        host.shutdown();
    }

    #[test]
    fn phase1_entity_focus_is_tab_owned_across_switch_close_and_new_scene() {
        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (64, 64),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        let tab_a = host.edit_scene_id();
        let entity_a = host
            .spawn_preset(EntityPreset::Empty, None)
            .unwrap()
            .unwrap();
        host.enter_entity_focus(entity_a).unwrap();
        assert_eq!(host.focus_root(), Some(entity_a));

        // Open a second tab: focus state clears in the ECS mirror because Tab B is unfocused.
        let tab_b = host.add_new_scene().unwrap();
        assert!(!host.is_in_focus_mode());
        assert_eq!(
            host.app
                .as_ref()
                .unwrap()
                .world()
                .resource::<EditorFocusState>()
                .unwrap()
                .root,
            None
        );

        let entity_b = host
            .spawn_preset(EntityPreset::Empty, None)
            .unwrap()
            .unwrap();
        host.enter_entity_focus(entity_b).unwrap();
        assert_eq!(host.focus_root(), Some(entity_b));

        // Switch back to Tab A: Tab A's focus root is restored automatically.
        host.switch_to_scene(tab_a).unwrap();
        assert_eq!(host.focus_root(), Some(entity_a));
        assert_eq!(
            host.app
                .as_ref()
                .unwrap()
                .world()
                .resource::<EditorFocusState>()
                .unwrap()
                .root,
            Some(entity_a)
        );

        // Close Tab A: Tab B becomes active and its focus state is mirrored.
        host.close_scene(tab_a).unwrap();
        assert_eq!(host.edit_scene_id(), tab_b);
        assert_eq!(host.focus_root(), Some(entity_b));

        // `new_scene()` clears the active tab's focus stack and ECS mirror.
        host.new_scene();
        assert!(!host.is_in_focus_mode());
        assert_eq!(
            host.app
                .as_ref()
                .unwrap()
                .world()
                .resource::<EditorFocusState>()
                .unwrap()
                .root,
            None
        );

        host.shutdown();
    }

    #[test]
    fn phase2_focus_space_projection_repeated_enter_exit_and_singular_root() {
        use glam::{Quat, Vec3};
        use replicant::{GlobalTransform, compute_relative_mat4};

        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (64, 64),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        let outer = host
            .spawn_preset(EntityPreset::Empty, None)
            .unwrap()
            .unwrap();
        let focus_root = host
            .spawn_preset(EntityPreset::Empty, Some(outer))
            .unwrap()
            .unwrap();
        let child = host
            .spawn_preset(EntityPreset::Sprite2d, Some(focus_root))
            .unwrap()
            .unwrap();
        let grandchild = host
            .spawn_preset(EntityPreset::Sprite2d, Some(child))
            .unwrap()
            .unwrap();
        let singular_root = host
            .spawn_preset(EntityPreset::Empty, None)
            .unwrap()
            .unwrap();
        let singular_child = host
            .spawn_preset(EntityPreset::Sprite2d, Some(singular_root))
            .unwrap()
            .unwrap();

        let outer_tf = Transform {
            translation: Vec3::new(25.0, -10.0, 0.0),
            rotation: Quat::from_rotation_z(0.5),
            scale: Vec3::new(2.0, 0.75, 1.0),
        };
        let focus_root_tf = Transform {
            translation: Vec3::new(4.0, 6.0, 0.0),
            rotation: Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            scale: Vec3::new(1.5, 0.5, 1.0),
        };
        let child_tf = Transform {
            translation: Vec3::new(2.0, -3.0, 0.0),
            rotation: Quat::from_rotation_z(0.25),
            scale: Vec3::new(1.25, 2.0, 1.0),
        };
        let grandchild_tf = Transform::from_xyz(1.0, 2.0, 0.0);
        let singular_root_tf = Transform {
            translation: Vec3::new(50.0, 50.0, 0.0),
            rotation: Quat::IDENTITY,
            scale: Vec3::ZERO,
        };
        let singular_child_tf = Transform::from_xyz(3.0, -4.0, 0.0);

        {
            let world = host.app.as_mut().unwrap().world_mut();
            *world.get_mut::<Transform>(outer).unwrap() = outer_tf;
            *world.get_mut::<Transform>(focus_root).unwrap() = focus_root_tf;
            *world.get_mut::<Transform>(child).unwrap() = child_tf;
            *world.get_mut::<Transform>(grandchild).unwrap() = grandchild_tf;
            *world.get_mut::<Transform>(singular_root).unwrap() = singular_root_tf;
            *world.get_mut::<Transform>(singular_child).unwrap() = singular_child_tf;
        }

        // Step once in normal Scene Space and snapshot authoritative world GlobalTransforms.
        host.step_frame().unwrap();
        let (scene_root_gtf, scene_child_gtf, scene_grandchild_gtf) = {
            let world = host.app.as_ref().unwrap().world();
            (
                world.get::<GlobalTransform>(focus_root).unwrap().to_mat4(),
                world.get::<GlobalTransform>(child).unwrap().to_mat4(),
                world.get::<GlobalTransform>(grandchild).unwrap().to_mat4(),
            )
        };
        assert!(!scene_root_gtf.abs_diff_eq(Mat4::IDENTITY, 1e-4));

        // Repeat enter -> drill deeper -> exit -> exit twice to verify repeated cycle stability.
        for _ in 0..2 {
            host.enter_entity_focus(focus_root).unwrap();
            host.step_frame().unwrap();

            {
                let world = host.app.as_ref().unwrap().world();
                // Focus root is projected to identity while authored Transform & Parent stay untouched.
                assert!(
                    world
                        .get::<GlobalTransform>(focus_root)
                        .unwrap()
                        .to_mat4()
                        .abs_diff_eq(Mat4::IDENTITY, 1e-5)
                );
                assert_eq!(*world.get::<Transform>(focus_root).unwrap(), focus_root_tf);
                assert_eq!(world.get::<Parent>(focus_root), Some(&Parent(outer)));

                let expected_child =
                    compute_relative_mat4(world, child, Some(focus_root)).unwrap();
                let expected_grandchild =
                    compute_relative_mat4(world, grandchild, Some(focus_root)).unwrap();
                assert!(
                    world
                        .get::<GlobalTransform>(child)
                        .unwrap()
                        .to_mat4()
                        .abs_diff_eq(expected_child, 1e-5)
                );
                assert!(
                    world
                        .get::<GlobalTransform>(grandchild)
                        .unwrap()
                        .to_mat4()
                        .abs_diff_eq(expected_grandchild, 1e-5)
                );
            }

            // Drill into child: child becomes identity, grandchild becomes grandchild_tf.
            host.enter_entity_focus(child).unwrap();
            host.step_frame().unwrap();
            {
                let world = host.app.as_ref().unwrap().world();
                assert!(
                    world
                        .get::<GlobalTransform>(child)
                        .unwrap()
                        .to_mat4()
                        .abs_diff_eq(Mat4::IDENTITY, 1e-5)
                );
                assert!(
                    world
                        .get::<GlobalTransform>(grandchild)
                        .unwrap()
                        .to_mat4()
                        .abs_diff_eq(grandchild_tf.to_mat4(), 1e-5)
                );
            }

            // Exit back to full scene: Scene-Space GlobalTransforms must be restored exactly.
            assert!(host.exit_all_entity_focus());
            host.step_frame().unwrap();
            {
                let world = host.app.as_ref().unwrap().world();
                assert!(
                    world
                        .get::<GlobalTransform>(focus_root)
                        .unwrap()
                        .to_mat4()
                        .abs_diff_eq(scene_root_gtf, 1e-5)
                );
                assert!(
                    world
                        .get::<GlobalTransform>(child)
                        .unwrap()
                        .to_mat4()
                        .abs_diff_eq(scene_child_gtf, 1e-5)
                );
                assert!(
                    world
                        .get::<GlobalTransform>(grandchild)
                        .unwrap()
                        .to_mat4()
                        .abs_diff_eq(scene_grandchild_gtf, 1e-5)
                );
            }
        }

        // Singular (zero-scale) focus root projects cleanly without NaN/Inf.
        host.enter_entity_focus(singular_root).unwrap();
        host.step_frame().unwrap();
        {
            let world = host.app.as_ref().unwrap().world();
            let root_mat = world
                .get::<GlobalTransform>(singular_root)
                .unwrap()
                .to_mat4();
            let child_mat = world
                .get::<GlobalTransform>(singular_child)
                .unwrap()
                .to_mat4();
            assert!(root_mat.is_finite());
            assert!(root_mat.abs_diff_eq(Mat4::IDENTITY, 1e-5));
            assert!(child_mat.is_finite());
            assert!(child_mat.abs_diff_eq(singular_child_tf.to_mat4(), 1e-5));
        }

        host.shutdown();
    }

    #[test]
    fn phase3_focus_non_mutating_visibility_isolation_sprites_lights_picking_and_undo() {
        use replicant::{IsolationLayer, SpriteExtractionStats};

        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (128, 128),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        // Outer-scene entities placed right at the origin (0, 0).
        let outer_sprite = host
            .spawn_preset(EntityPreset::Sprite2d, None)
            .unwrap()
            .unwrap();
        let outer_light = host
            .spawn_preset(EntityPreset::PointLight2d, None)
            .unwrap()
            .unwrap();

        // Focused subtree located away from origin in outer scene, with mixed SceneMember layer on one node.
        let focus_root = host
            .spawn_preset(EntityPreset::Empty, None)
            .unwrap()
            .unwrap();
        let inner_sprite = host
            .spawn_preset(EntityPreset::Sprite2d, Some(focus_root))
            .unwrap()
            .unwrap();
        let inner_light = host
            .spawn_preset(EntityPreset::PointLight2d, Some(focus_root))
            .unwrap()
            .unwrap();
        let mixed_layer_child = host
            .spawn_preset(EntityPreset::Empty, Some(focus_root))
            .unwrap()
            .unwrap();

        {
            let world = host.app.as_mut().unwrap().world_mut();
            *world.get_mut::<Transform>(outer_light).unwrap() = Transform::from_xyz(2.0, 0.0, 0.0);
            *world.get_mut::<Transform>(focus_root).unwrap() = Transform::from_xyz(40.0, 20.0, 0.0);
            *world.get_mut::<Transform>(inner_sprite).unwrap() = Transform::from_xyz(0.0, 0.0, 0.0);
            *world.get_mut::<Transform>(inner_light).unwrap() = Transform::from_xyz(1.0, 0.0, 0.0);
            // Assign a custom non-default layer to verify Focus Mode never overwrites SceneMember.
            world.get_mut::<SceneMember>(mixed_layer_child).unwrap().layer = IsolationLayer(7);
        }

        let orig_members = {
            let world = host.app.as_ref().unwrap().world();
            (
                *world.get::<SceneMember>(outer_sprite).unwrap(),
                *world.get::<SceneMember>(focus_root).unwrap(),
                *world.get::<SceneMember>(inner_sprite).unwrap(),
                *world.get::<SceneMember>(mixed_layer_child).unwrap(),
            )
        };

        // Full scene: both outer_sprite (at origin) and outer_light are visible to camera at origin.
        host.step_frame().unwrap();
        {
            let world = host.app.as_ref().unwrap().world();
            let filter = world.resource::<EditorVisibilityFilter>().unwrap();
            assert!(!filter.is_active());
            let cam_layers = world.resource::<EditorCamera2d>().unwrap().render_layers;
            assert_eq!(
                pick_entity_2d_in_layers(world, Vec2::ZERO, 0.2, cam_layers),
                Some(outer_sprite)
            );
        }

        // Enter Focus Mode on `focus_root`:
        // - SceneMember must remain 100% untouched (including IsolationLayer(7)).
        // - Only inner_sprite & inner_light are extracted.
        // - Picking at (0, 0) now hits inner_sprite (projected to origin), NOT outer_sprite.
        host.enter_entity_focus(focus_root).unwrap();
        host.step_frame().unwrap();
        {
            let world = host.app.as_ref().unwrap().world();
            assert_eq!(*world.get::<SceneMember>(outer_sprite).unwrap(), orig_members.0);
            assert_eq!(*world.get::<SceneMember>(focus_root).unwrap(), orig_members.1);
            assert_eq!(*world.get::<SceneMember>(inner_sprite).unwrap(), orig_members.2);
            assert_eq!(
                *world.get::<SceneMember>(mixed_layer_child).unwrap(),
                orig_members.3
            );

            let filter = world.resource::<EditorVisibilityFilter>().unwrap();
            assert!(filter.is_active());
            assert!(filter.allows(focus_root));
            assert!(filter.allows(inner_sprite));
            assert!(filter.allows(inner_light));
            assert!(!filter.allows(outer_sprite));
            assert!(!filter.allows(outer_light));

            let sprite_stats = world.resource::<SpriteExtractionStats>().unwrap();
            assert_eq!(sprite_stats.submitted_sprites, 1);
            let light_stats = world.resource::<Light2dExtractionStats>().unwrap();
            assert_eq!(light_stats.submitted_lights, 1);

            let cam_layers = world.resource::<EditorCamera2d>().unwrap().render_layers;
            assert_eq!(
                pick_entity_2d_in_layers(world, Vec2::ZERO, 0.2, cam_layers),
                Some(inner_sprite)
            );
        }

        // Delete `inner_sprite` while focused, then Undo: restored child must immediately
        // re-enter `EditorVisibilityFilter` and be extracted again.
        host.select_entity(Some(inner_sprite));
        host.delete_selected().unwrap();
        host.step_frame().unwrap();
        assert_eq!(
            host.app
                .as_ref()
                .unwrap()
                .world()
                .resource::<SpriteExtractionStats>()
                .unwrap()
                .submitted_sprites,
            0
        );

        host.undo().unwrap();
        host.step_frame().unwrap();
        assert_eq!(
            host.app
                .as_ref()
                .unwrap()
                .world()
                .resource::<SpriteExtractionStats>()
                .unwrap()
                .submitted_sprites,
            1
        );

        // Exit Focus Mode: filter clears, SceneMember still untouched, outer_sprite is pickable again.
        assert!(host.exit_entity_focus());
        host.step_frame().unwrap();
        {
            let world = host.app.as_ref().unwrap().world();
            assert!(!world.resource::<EditorVisibilityFilter>().unwrap().is_active());
            assert_eq!(
                *world.get::<SceneMember>(mixed_layer_child).unwrap(),
                orig_members.3
            );
            let cam_layers = world.resource::<EditorCamera2d>().unwrap().render_layers;
            assert_eq!(
                pick_entity_2d_in_layers(world, Vec2::ZERO, 0.2, cam_layers),
                Some(outer_sprite)
            );
        }

        host.shutdown();
    }

    #[test]
    fn phase4_focus_editing_ops_spawn_reparent_unparent_delete_gizmo_and_hierarchy() {
        use glam::{Quat, Vec3};

        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (128, 128),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        let outer = host
            .spawn_preset(EntityPreset::Sprite2d, None)
            .unwrap()
            .unwrap();
        let focus_root = host
            .spawn_preset(EntityPreset::Empty, None)
            .unwrap()
            .unwrap();
        let child_a = host
            .spawn_preset(EntityPreset::Empty, Some(focus_root))
            .unwrap()
            .unwrap();
        let grandchild = host
            .spawn_preset(EntityPreset::Sprite2d, Some(child_a))
            .unwrap()
            .unwrap();

        {
            let world = host.app.as_mut().unwrap().world_mut();
            *world.get_mut::<Transform>(focus_root).unwrap() = Transform {
                translation: Vec3::new(30.0, -15.0, 0.0),
                rotation: Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
                scale: Vec3::new(2.0, 0.5, 1.0),
            };
            *world.get_mut::<Transform>(child_a).unwrap() = Transform::from_xyz(3.0, 1.0, 0.0);
            *world.get_mut::<Transform>(grandchild).unwrap() = Transform::from_xyz(2.0, -1.0, 0.0);
        }

        host.enter_entity_focus(focus_root).unwrap();
        host.step_frame().unwrap();

        // 1. Hierarchy snapshot is scoped to focus_root (outer is excluded; focus_root is depth 0).
        let rows = host.hierarchy_snapshot(&HashSet::new());
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].entity, focus_root);
        assert_eq!(rows[0].depth, 0);
        assert!(rows[0].is_focus_root);
        assert!(rows.iter().all(|r| r.entity != outer));

        // 2. Inspector flags focus_root as pinned at origin, and gizmo hit-testing is suppressed on it.
        host.select_entity(Some(focus_root));
        assert!(host.inspect_selected().unwrap().is_focus_root);
        {
            let world = host.app.as_ref().unwrap().world();
            let cam = world.resource::<EditorCamera2d>().unwrap();
            let center_px = cam.world_to_screen(Vec2::ZERO, Vec2::new(128.0, 128.0));
            assert_eq!(
                hit_test_gizmo_2d(
                    world,
                    cam,
                    Vec2::new(128.0, 128.0),
                    center_px,
                    focus_root,
                    GizmoTool::Move,
                    GizmoSpace::World,
                ),
                GizmoAxis::None
            );
        }
        assert_eq!(GizmoSpace::World.label_in_focus(true), "Focus");
        assert_eq!(GizmoSpace::World.label_in_focus(false), "World");

        // 3. Deleting focus_root is blocked while focused.
        assert!(host.delete_selected().is_err());
        assert!(host.app.as_ref().unwrap().world().is_alive(focus_root));

        // 4. Spawning with parent=None attaches under focus_root at Transform::IDENTITY.
        let spawned = host
            .spawn_preset(EntityPreset::Sprite2d, None)
            .unwrap()
            .unwrap();
        {
            let world = host.app.as_ref().unwrap().world();
            assert_eq!(world.get::<Parent>(spawned), Some(&Parent(focus_root)));
            assert_eq!(*world.get::<Transform>(spawned).unwrap(), Transform::IDENTITY);
        }
        assert!(!host.inspect_selected().unwrap().is_focus_root);

        // 5. Reparenting focus_root is disallowed; unparenting a direct child of focus_root is a no-op;
        //    unparenting a grandchild moves it to focus_root while preserving its focus-space position (5, 0, 0).
        assert!(!host.can_reparent(focus_root, None));
        assert!(!host.can_reparent(child_a, None));
        assert!(host.can_reparent(grandchild, None));

        host.select_entity(Some(grandchild));
        host.unparent_selected().unwrap();
        {
            let world = host.app.as_ref().unwrap().world();
            assert_eq!(world.get::<Parent>(grandchild), Some(&Parent(focus_root)));
            let tf = world.get::<Transform>(grandchild).unwrap();
            assert!(tf.translation.abs_diff_eq(Vec3::new(5.0, 0.0, 0.0), 1e-4));
        }

        // 6. Reparenting onto a singular intermediate parent falls back cleanly with a warning.
        let singular_parent = host
            .spawn_preset(EntityPreset::Empty, Some(focus_root))
            .unwrap()
            .unwrap();
        host.app
            .as_mut()
            .unwrap()
            .world_mut()
            .get_mut::<Transform>(singular_parent)
            .unwrap()
            .scale = Vec3::ZERO;
        let (_, singular_warn) = ReparentEntityCommand::preserving_relative_transform(
            host.app.as_ref().unwrap().world(),
            grandchild,
            Some(singular_parent),
            Some(focus_root),
        );
        assert!(singular_warn.is_some());

        // 7. Reparenting across a rotated non-uniformly scaled parent detects shear approximation.
        let shear_parent = host
            .spawn_preset(EntityPreset::Empty, Some(focus_root))
            .unwrap()
            .unwrap();
        {
            let world = host.app.as_mut().unwrap().world_mut();
            *world.get_mut::<Transform>(shear_parent).unwrap() = Transform {
                translation: Vec3::ZERO,
                rotation: Quat::from_rotation_z(0.5),
                scale: Vec3::new(3.0, 0.5, 1.0),
            };
            world.get_mut::<Transform>(grandchild).unwrap().rotation = Quat::from_rotation_z(0.9);
        }
        let (_, shear_warn) = ReparentEntityCommand::preserving_relative_transform(
            host.app.as_ref().unwrap().world(),
            grandchild,
            Some(shear_parent),
            Some(focus_root),
        );
        assert!(shear_warn.is_some());

        host.shutdown();
    }

    #[test]
    fn phase5_focus_undo_redo_reconciliation_and_nested_containment() {
        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (128, 128),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        // Set known outer camera before focusing.
        {
            let cam = host
                .app
                .as_mut()
                .unwrap()
                .world_mut()
                .resource_mut::<EditorCamera2d>()
                .unwrap();
            cam.center = Vec2::new(7.0, -3.0);
            cam.zoom = 1.75;
        }

        let parent = host
            .spawn_preset(EntityPreset::Empty, None)
            .unwrap()
            .unwrap();
        host.enter_entity_focus(parent).unwrap();
        assert_eq!(host.focus_depth(), 1);
        // Empty subtree falls back to (0, 0) at zoom 1.0.
        {
            let cam = host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<EditorCamera2d>()
                .unwrap();
            assert_eq!(cam.center, Vec2::ZERO);
            assert_eq!(cam.zoom, 1.0);
        }

        // Spawn child inside focus_root and drill into depth 2.
        let child = host
            .spawn_preset(EntityPreset::Sprite2d, None)
            .unwrap()
            .unwrap();
        host.enter_entity_focus(child).unwrap();
        assert_eq!(host.focus_depth(), 2);
        assert_eq!(host.focus_root(), Some(child));

        // Undo spawning `child`: centralized reconciliation pops depth 2 back to depth 1 (`parent`).
        host.undo().unwrap();
        assert_eq!(host.focus_depth(), 1);
        assert_eq!(host.focus_root(), Some(parent));
        assert!(
            host.app
                .as_ref()
                .unwrap()
                .world()
                .resource::<EditorVisibilityFilter>()
                .unwrap()
                .is_active()
        );

        // Undo spawning `parent`: centralized reconciliation pops depth 1 back to full scene,
        // restoring the exact outer camera and clearing the visibility filter.
        host.undo().unwrap();
        assert_eq!(host.focus_depth(), 0);
        assert!(!host.is_in_focus_mode());
        assert!(
            !host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<EditorVisibilityFilter>()
                .unwrap()
                .is_active()
        );
        {
            let cam = host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<EditorCamera2d>()
                .unwrap();
            assert_eq!(cam.center, Vec2::new(7.0, -3.0));
            assert_eq!(cam.zoom, 1.75);
        }

        host.shutdown();
    }

    #[test]
    fn phase5_focus_serialization_equivalence_pie_nesting_studio_light_and_scene_load() {
        use glam::{Quat, Vec3};

        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (256, 256),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        let edit_scene = host.edit_scene_id();
        let focus_root = host
            .spawn_preset(EntityPreset::Empty, None)
            .unwrap()
            .unwrap();
        let child = host
            .spawn_preset(EntityPreset::Sprite2d, Some(focus_root))
            .unwrap()
            .unwrap();

        let dark_ambient = AmbientLight2d {
            color: [0.08, 0.1, 0.16],
            intensity: 0.05,
            ..AmbientLight2d::default()
        };
        {
            let world = host.app.as_mut().unwrap().world_mut();
            *world.get_mut::<Transform>(focus_root).unwrap() = Transform {
                translation: Vec3::new(15.0, -8.0, 0.0),
                rotation: Quat::from_rotation_z(0.6),
                scale: Vec3::new(2.0, 1.5, 1.0),
            };
            *world.get_mut::<Transform>(child).unwrap() = Transform::from_xyz(1.0, 2.0, 0.0);
            world
                .resource_mut::<SceneManager>()
                .unwrap()
                .context_mut(edit_scene)
                .unwrap()
                .ambient_2d = dark_ambient;
        }
        host.step_frame().unwrap();

        // 1. Save scene BEFORE entering Focus Mode.
        let tmp_dir = std::env::temp_dir().join(format!(
            "replicant_phase5_focus_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let path_before = tmp_dir.join("before.rscene.ron");
        let path_during = tmp_dir.join("during.rscene.ron");
        host.save_scene_to_path(&path_before).unwrap();
        let ron_before = std::fs::read_to_string(&path_before).unwrap();

        // 2. Enter nested Focus Mode (depth 2) + enable Studio Lighting.
        host.enter_entity_focus(focus_root).unwrap();
        host.enter_entity_focus(child).unwrap();
        assert_eq!(host.focus_depth(), 2);
        assert!(host.toggle_focus_studio_lighting());
        assert!(
            (host.ambient_light_2d().intensity - 1.0).abs() < 1e-4,
            "Studio Lighting should override edit ambient to 1.0"
        );

        // 3. Save scene DURING Focus Mode with Studio Lighting active: must be byte-identical!
        host.step_frame().unwrap();
        {
            let staging = host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<replicant::FrameLight2dStaging>()
                .unwrap();
            assert!(staging.active);
            assert!(
                (staging.ambient_rgb[0] - 1.0).abs() < 1e-4
                    && (staging.ambient_rgb[1] - 1.0).abs() < 1e-4
                    && (staging.ambient_rgb[2] - 1.0).abs() < 1e-4,
                "Studio Lighting must actually reach FrameLight2dStaging::ambient_rgb (got {:?})",
                staging.ambient_rgb
            );
        }
        host.save_scene_to_path(&path_during).unwrap();
        let ron_during = std::fs::read_to_string(&path_during).unwrap();
        assert_eq!(
            ron_before, ron_during,
            "Saving during Focus Mode must produce byte-identical .rscene.ron"
        );
        // Studio Lighting remains active in the viewport after save.
        assert!((host.ambient_light_2d().intensity - 1.0).abs() < 1e-4);

        // 4. Start PIE at nested focus depth 2: projection, filter, and Studio Lighting suspend.
        host.enter_play_mode().unwrap();
        assert!(!host.is_in_focus_mode());
        assert!(
            !host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<EditorVisibilityFilter>()
                .unwrap()
                .is_active()
        );
        assert!(
            (host.ambient_light_2d().intensity - 0.05).abs() < 1e-4,
            "PIE must capture authoritative dark ambient, not Studio Lighting"
        );
        host.step_frame().unwrap();

        // 5. Stop PIE: nested focus depth 2, filter, and Studio Lighting restore cleanly.
        host.stop_play_mode().unwrap();
        assert_eq!(host.focus_depth(), 2);
        assert_eq!(host.focus_root(), Some(child));
        assert!(
            host.app
                .as_ref()
                .unwrap()
                .world()
                .resource::<EditorVisibilityFilter>()
                .unwrap()
                .is_active()
        );
        assert!((host.ambient_light_2d().intensity - 1.0).abs() < 1e-4);

        // 6. Loading a scene while focused clears focus stack, filter, and Studio Lighting.
        host.open_scene_from_path(&path_before).unwrap();
        assert!(!host.is_in_focus_mode());
        assert_eq!(host.focus_depth(), 0);
        assert!(
            !host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<EditorVisibilityFilter>()
                .unwrap()
                .is_active()
        );
        assert!((host.ambient_light_2d().intensity - 0.05).abs() < 1e-4);

        host.shutdown();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn phase6_focus_duplicate_subtree_undo_redo_and_visibility() {
        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (128, 128),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        let focus_root = host
            .spawn_preset(EntityPreset::Empty, None)
            .unwrap()
            .unwrap();
        let weapon = host
            .spawn_preset(EntityPreset::Empty, Some(focus_root))
            .unwrap()
            .unwrap();
        let barrel = host
            .spawn_preset(EntityPreset::Sprite2d, Some(weapon))
            .unwrap()
            .unwrap();

        host.enter_entity_focus(focus_root).unwrap();

        // Duplicating focus_root while focused is rejected.
        host.select_entity(Some(focus_root));
        assert!(host.duplicate_selected().is_err());

        // Duplicating a descendant inside Focus Mode creates a visible sibling under focus_root.
        host.select_entity(Some(weapon));
        let dup_weapon = host.duplicate_selected().unwrap().unwrap();
        assert_ne!(dup_weapon, weapon);
        assert_eq!(host.selected_entity(), Some(dup_weapon));
        {
            let world = host.app.as_ref().unwrap().world();
            assert_eq!(world.get::<Parent>(dup_weapon), Some(&Parent(focus_root)));
            let dup_children = world.get::<Children>(dup_weapon).unwrap();
            assert_eq!(dup_children.len(), 1);
            let dup_barrel = dup_children.as_slice()[0];
            assert_ne!(dup_barrel, barrel);
            let filter = world.resource::<EditorVisibilityFilter>().unwrap();
            assert!(filter.allows(dup_weapon));
            assert!(filter.allows(dup_barrel));
        }

        // Undo removes duplicated subtree; Redo restores it into the focused subtree & visibility filter.
        host.undo().unwrap();
        assert!(!host.app.as_ref().unwrap().world().is_alive(dup_weapon));

        host.redo().unwrap();
        {
            let world = host.app.as_ref().unwrap().world();
            let focus_children = world.get::<Children>(focus_root).unwrap();
            assert_eq!(focus_children.len(), 2);
            let redone_weapon = focus_children.as_slice()[1];
            let filter = world.resource::<EditorVisibilityFilter>().unwrap();
            assert!(filter.allows(redone_weapon));
        }

        host.shutdown();
    }

    #[test]
    fn phase7_focus_prefab_instance_source_apply_revert_detach_and_nested_boundaries() {
        use glam::Vec3;

        let tmp_assets = std::env::temp_dir().join(format!(
            "replicant_phase7_prefab_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_assets);
        std::fs::create_dir_all(&tmp_assets).unwrap();

        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (128, 128),
            spawn_demo_scene: false,
            assets_root: Some(tmp_assets.clone()),
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        // Build House -> Door (inner prefab candidate).
        let house = host
            .spawn_preset(EntityPreset::Empty, None)
            .unwrap()
            .unwrap();
        let door = host
            .spawn_preset(EntityPreset::Sprite2d, Some(house))
            .unwrap()
            .unwrap();
        let outer_house_tf = Transform::from_xyz(12.0, 5.0, 0.0);
        let base_door_tf = Transform::from_xyz(1.0, 2.0, 0.0);
        {
            let world = host.app.as_mut().unwrap().world_mut();
            *world.get_mut::<Transform>(house).unwrap() = outer_house_tf;
            *world.get_mut::<Transform>(door).unwrap() = base_door_tf;
        }

        // 1. Create Prefab From Subtree for House.
        let house_path = host
            .create_prefab_from_entity(house, "prefabs/house")
            .unwrap();
        let house_disk = tmp_assets.join("prefabs/house.rprefab.ron");
        assert!(house_disk.is_file());
        let ron_initial = std::fs::read_to_string(&house_disk).unwrap();

        // 2. Focus House: resolves EditPrefabInstance { prefab_root: house }.
        host.enter_entity_focus(house).unwrap();
        assert_eq!(
            host.focus_policy(),
            Some(&FocusEditPolicy::EditPrefabInstance { prefab_root: house })
        );

        // 3. Edit Door inside Instance Editing: source file MUST NOT change implicitly.
        let edited_door_tf = Transform::from_xyz(9.0, -3.0, 0.0);
        host.execute_command(Box::new(SetTransformCommand::new(
            door,
            base_door_tf,
            edited_door_tf,
        )))
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(&house_disk).unwrap(),
            ron_initial,
            "Instance editing must never implicitly mutate prefab source asset"
        );

        // 4. Revert Overrides: restores Door to base_door_tf while preserving House's outer transform.
        host.revert_prefab_overrides(house).unwrap();
        {
            let world = host.app.as_ref().unwrap().world();
            assert_eq!(*world.get::<Transform>(door).unwrap(), base_door_tf);
            assert_eq!(*world.get::<Transform>(house).unwrap(), outer_house_tf);
        }

        // 5. Edit Door again and explicitly Apply Overrides: source file IS updated.
        host.execute_command(Box::new(SetTransformCommand::new(
            door,
            base_door_tf,
            edited_door_tf,
        )))
        .unwrap();
        host.apply_prefab_overrides(house).unwrap();
        let ron_applied = std::fs::read_to_string(&house_disk).unwrap();
        assert_ne!(ron_applied, ron_initial);

        // 6. Nested prefab boundary: make Door its own nested prefab, focus Door, then Make Independent.
        let _door_path = host
            .create_prefab_from_entity(door, "prefabs/door")
            .unwrap();
        host.enter_entity_focus(door).unwrap();
        assert_eq!(
            host.focus_policy(),
            Some(&FocusEditPolicy::EditPrefabInstance { prefab_root: door })
        );

        host.make_prefab_independent(door).unwrap();
        assert_eq!(
            host.focus_policy(),
            Some(&FocusEditPolicy::EditPrefabInstance { prefab_root: house }),
            "Detaching inner prefab must fall back to enclosing outer prefab boundary"
        );

        // Undo detachment: policy reconciles back to inner prefab instance!
        host.undo().unwrap();
        assert_eq!(
            host.focus_policy(),
            Some(&FocusEditPolicy::EditPrefabInstance { prefab_root: door })
        );

        // 7. Open Prefab Source in isolated tab and Save Prefab Source.
        let _src_tab = host.open_prefab_source(&house_path).unwrap();
        assert_eq!(
            host.focus_policy(),
            Some(&FocusEditPolicy::EditPrefabSource {
                source_path: house_path.clone()
            })
        );
        let spawned_in_src = host
            .spawn_preset(EntityPreset::Empty, None)
            .unwrap()
            .unwrap();
        {
            let world = host.app.as_mut().unwrap().world_mut();
            world
                .add_component(spawned_in_src, Name::new("Chimney"))
                .unwrap();
            *world.get_mut::<Transform>(spawned_in_src).unwrap() =
                Transform::from_translation(Vec3::new(0.0, 5.0, 0.0));
        }
        host.save_focused_prefab_source().unwrap();
        let ron_saved_src = std::fs::read_to_string(&house_disk).unwrap();
        assert!(ron_saved_src.contains("Chimney"));

        host.shutdown();
        let _ = std::fs::remove_dir_all(&tmp_assets);
    }

    #[test]
    fn phase7_scene_with_prefab_reopens_cleanly_in_fresh_host_and_enters_pie() {
        let tmp_assets = std::env::temp_dir().join(format!(
            "replicant_phase7_reopen_prefab_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_assets);
        std::fs::create_dir_all(tmp_assets.join("scenes")).unwrap();

        let scene_path = tmp_assets.join("scenes/level1.rscene.ron");

        // Session 1: create Player -> Child, convert Player to prefab, save level1.rscene.ron.
        {
            let mut host = EngineHost::new(EditorConfig {
                initial_viewport_size: (128, 128),
                spawn_demo_scene: false,
                assets_root: Some(tmp_assets.clone()),
                ..EditorConfig::default()
            })
            .expect("Session 1 EngineHost::new should succeed");

            let player = host
                .spawn_preset(EntityPreset::Sprite2d, None)
                .unwrap()
                .unwrap();
            let weapon = host
                .spawn_preset(EntityPreset::Sprite2d, Some(player))
                .unwrap()
                .unwrap();
            let cam_ent = host
                .spawn_preset(EntityPreset::Camera2d, Some(player))
                .unwrap()
                .unwrap();
            {
                let edit_layer = host
                    .app
                    .as_ref()
                    .unwrap()
                    .world()
                    .resource::<SceneManager>()
                    .and_then(|m| m.layer_of(host.edit_scene_id()))
                    .unwrap();
                let world = host.app.as_mut().unwrap().world_mut();
                world.add_component(player, Name::new("player")).unwrap();
                world.add_component(weapon, Name::new("weapon")).unwrap();
                world.add_component(cam_ent, Name::new("cam")).unwrap();
                let cam = world.get_mut::<Camera2d>(cam_ent).unwrap();
                cam.active = true;
                cam.render_layers = edit_layer.mask();
            }

            host.create_prefab_from_entity(player, "prefabs/player")
                .unwrap();
            // Prefab file must normalize the transient scene IsolationLayer back to LayerMask::DEFAULT (1).
            let prefab_ron =
                std::fs::read_to_string(tmp_assets.join("prefabs/player.rprefab.ron")).unwrap();
            assert!(
                prefab_ron.contains("\"render_layers\": 1"),
                "saved prefab must normalize Camera2d render_layers to 1, got:\n{prefab_ron}"
            );

            host.save_scene_to_path(&scene_path).unwrap();
            host.shutdown();
        }

        // Session 2 (cold start, empty AssetServer): reopen level1.rscene.ron and enter PIE.
        {
            let mut host = EngineHost::new(EditorConfig {
                initial_viewport_size: (128, 128),
                spawn_demo_scene: false,
                assets_root: Some(tmp_assets.clone()),
                ..EditorConfig::default()
            })
            .expect("Session 2 EngineHost::new should succeed");

            host.open_scene_from_path(&scene_path)
                .expect("Reopening a saved scene containing PrefabRef must succeed on cold start");

            let rows = host.hierarchy_snapshot(&HashSet::new());
            assert_eq!(rows.len(), 3, "Player prefab root, Weapon, and Camera2d must all spawn");
            assert_eq!(rows[0].name, "player");
            assert!(rows[0].is_prefab_instance);
            assert_eq!(rows[1].name, "weapon");
            assert_eq!(rows[2].name, "cam");

            // Entering PIE on a scene with a prefab-owned Camera2d must remap its render_layers
            // to the PIE isolation layer and actually extract & render the sprites (not black!).
            host.enter_play_mode()
                .expect("PIE must succeed on a scene containing PrefabRef");
            host.step_frame().unwrap();
            let submitted = host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<replicant::SpriteExtractionStats>()
                .unwrap()
                .submitted_sprites;
            assert!(
                submitted >= 2,
                "PIE must render sprites through the prefab-owned Camera2d (got {submitted})"
            );
            host.stop_play_mode().unwrap();

            // Spawning the prefab from the Asset Browser instantiates a new PrefabInstance (undoable)
            // and also works inside Entity Focus Mode.
            let spawned_prefab = host
                .spawn_prefab_from_asset(Path::new("prefabs/player.rprefab.ron"))
                .expect("spawn_prefab_from_asset should succeed");
            assert!(
                host.app
                    .as_ref()
                    .unwrap()
                    .world()
                    .has::<PrefabInstance>(spawned_prefab)
            );
            assert_eq!(host.hierarchy_snapshot(&HashSet::new()).len(), 6);
            host.undo().unwrap();
            assert_eq!(host.hierarchy_snapshot(&HashSet::new()).len(), 3);
            host.redo().unwrap();
            assert_eq!(host.hierarchy_snapshot(&HashSet::new()).len(), 6);

            // Opening the prefab asset directly opens an EditPrefabSource tab.
            let _src_scene = host
                .open_asset_prefab(Path::new("prefabs/player.rprefab.ron"))
                .expect("open_asset_prefab should open prefab source");
            assert!(matches!(
                host.focus_policy(),
                Some(FocusEditPolicy::EditPrefabSource { .. })
            ));

            host.shutdown();
        }

        let _ = std::fs::remove_dir_all(&tmp_assets);
    }

    #[test]
    fn phase8_focus_recenter_origin_preserves_world_positions_and_play_focused_entity() {
        use glam::{Quat, Vec3};
        use replicant::{SpriteExtractionStats, compute_world_mat4};

        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (128, 128),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        let outer_sprite = host
            .spawn_preset(EntityPreset::Sprite2d, None)
            .unwrap()
            .unwrap();
        let focus_root = host
            .spawn_preset(EntityPreset::Empty, None)
            .unwrap()
            .unwrap();
        let child_a = host
            .spawn_preset(EntityPreset::Sprite2d, Some(focus_root))
            .unwrap()
            .unwrap();
        let child_b = host
            .spawn_preset(EntityPreset::Sprite2d, Some(focus_root))
            .unwrap()
            .unwrap();

        {
            let world = host.app.as_mut().unwrap().world_mut();
            *world.get_mut::<Transform>(outer_sprite).unwrap() = Transform::from_xyz(0.0, 0.0, 0.0);
            *world.get_mut::<Transform>(focus_root).unwrap() = Transform {
                translation: Vec3::new(10.0, 5.0, 0.0),
                rotation: Quat::from_rotation_z(0.75),
                scale: Vec3::new(2.0, 0.5, 1.0),
            };
            *world.get_mut::<Transform>(child_a).unwrap() = Transform::from_xyz(4.0, 2.0, 0.0);
            *world.get_mut::<Transform>(child_b).unwrap() = Transform::from_xyz(8.0, 6.0, 0.0);
        }

        // Snapshot true world matrices of both children BEFORE recentering.
        let (world_a_before, world_b_before, root_tf_before) = {
            let world = host.app.as_ref().unwrap().world();
            (
                compute_world_mat4(world, child_a),
                compute_world_mat4(world, child_b),
                *world.get::<Transform>(focus_root).unwrap(),
            )
        };

        // Enter Focus Mode and recenter origin onto the children's centroid (6, 4, 0).
        host.enter_entity_focus(focus_root).unwrap();
        host.recenter_focus_origin_to_bounds().unwrap();
        {
            let world = host.app.as_ref().unwrap().world();
            // Children keep their EXACT scene-space world matrices!
            assert!(compute_world_mat4(world, child_a).abs_diff_eq(world_a_before, 1e-4));
            assert!(compute_world_mat4(world, child_b).abs_diff_eq(world_b_before, 1e-4));
            // In focus space, children are now symmetric around (0, 0): (-2, -2) and (+2, +2).
            assert!(
                world
                    .get::<Transform>(child_a)
                    .unwrap()
                    .translation
                    .abs_diff_eq(Vec3::new(-2.0, -2.0, 0.0), 1e-4)
            );
            assert!(
                world
                    .get::<Transform>(child_b)
                    .unwrap()
                    .translation
                    .abs_diff_eq(Vec3::new(2.0, 2.0, 0.0), 1e-4)
            );
        }

        // Single undo restores both root and all direct children atomically.
        host.undo().unwrap();
        {
            let world = host.app.as_ref().unwrap().world();
            assert_eq!(*world.get::<Transform>(focus_root).unwrap(), root_tf_before);
            assert!(
                world
                    .get::<Transform>(child_a)
                    .unwrap()
                    .translation
                    .abs_diff_eq(Vec3::new(4.0, 2.0, 0.0), 1e-4)
            );
        }

        // Redo recentering so both children sit symmetrically at (-2,-2) and (+2,+2), then
        // Play Focused Entity launches isolated PIE with ONLY the focused subtree (3 entities, 2 sprites).
        host.redo().unwrap();
        host.enter_play_focused_entity().unwrap();
        host.step_frame().unwrap();
        {
            assert_eq!(host.hierarchy_snapshot(&HashSet::new()).len(), 3);
            let world = host.app.as_ref().unwrap().world();
            let stats = world.resource::<SpriteExtractionStats>().unwrap();
            assert_eq!(
                stats.submitted_sprites, 2,
                "Play Focused Entity must only spawn the focused subtree (excluding outer_sprite)"
            );
        }
        host.stop_play_mode().unwrap();
        assert_eq!(host.focus_root(), Some(focus_root));

        host.shutdown();
    }

    #[test]
    fn smart_selection_hover_highlight_tracks_sprites_suppresses_selected_and_emits_shader_packet()
    {
        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (160, 120),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        // Spawn two sprites: one at origin (selected) and one to the right (unselected).
        let sprite_a = host
            .spawn_preset(EntityPreset::Sprite2d, None)
            .expect("spawn sprite_a")
            .expect("sprite_a entity");
        let sprite_b = host
            .spawn_preset(EntityPreset::Sprite2d, None)
            .expect("spawn sprite_b")
            .expect("sprite_b entity");
        let tf_b = Transform::from_xyz(3.0, 0.0, 0.0);
        host.execute_command(Box::new(SetTransformCommand::new(
            sprite_b,
            Transform::IDENTITY,
            tf_b,
        )))
        .unwrap();
        host.select_entity(Some(sprite_a));
        host.step_frame().unwrap();

        let viewport = Vec2::new(160.0, 120.0);
        let (pos_a_px, pos_b_px, empty_px) = {
            let cam = host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<EditorCamera2d>()
                .unwrap();
            (
                cam.world_to_screen(Vec2::ZERO, viewport),
                cam.world_to_screen(Vec2::new(3.0, 0.0), viewport),
                cam.world_to_screen(Vec2::new(-10.0, 10.0), viewport),
            )
        };

        // 1. Hovering over the already-selected sprite suppresses hover highlight.
        assert_eq!(host.update_viewport_hover_2d(pos_a_px, viewport), None);
        assert_eq!(host.hovered_entity(), None);

        // 2. Hovering over the unselected sprite sets hovered_entity and emits an unlit
        //    highlight shader packet during step_frame().
        assert_eq!(
            host.update_viewport_hover_2d(pos_b_px, viewport),
            Some(sprite_b)
        );
        assert_eq!(host.hovered_entity(), Some(sprite_b));
        host.step_frame().unwrap();
        {
            let frame_2d = host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<Frame2dDraw>()
                .unwrap();
            assert_eq!(
                frame_2d.unlit_packets().len(),
                1,
                "hovered sprite should emit 1 custom shader highlight packet"
            );
            assert_eq!(frame_2d.unlit_packets()[0].sort_key, u64::MAX);
        }

        // 3. Selecting the hovered sprite clears hover immediately.
        host.select_entity(Some(sprite_b));
        assert_eq!(host.hovered_entity(), None);

        // 4. Hovering empty space clears hover and emits no highlight packet.
        assert_eq!(host.update_viewport_hover_2d(empty_px, viewport), None);
        host.step_frame().unwrap();
        {
            let frame_2d = host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<Frame2dDraw>()
                .unwrap();
            assert!(
                frame_2d.unlit_packets().is_empty(),
                "no highlight packet should be emitted when nothing is hovered"
            );
        }

        // 5. clear_viewport_hover_2d clears an active hover cleanly.
        assert_eq!(
            host.update_viewport_hover_2d(pos_a_px, viewport),
            Some(sprite_a)
        );
        host.clear_viewport_hover_2d();
        assert_eq!(host.hovered_entity(), None);

        host.shutdown();
    }

    #[test]
    fn hierarchy_hover_highlight_tracks_entity_handles_leave_races_and_emits_shader_packet() {
        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (160, 120),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        let sprite_a = host
            .spawn_preset(EntityPreset::Sprite2d, None)
            .expect("spawn sprite_a")
            .expect("sprite_a entity");
        let sprite_b = host
            .spawn_preset(EntityPreset::Sprite2d, None)
            .expect("spawn sprite_b")
            .expect("sprite_b entity");
        host.select_entity(Some(sprite_a));
        host.step_frame().unwrap();

        // 1. Hovering the already-selected entity in the hierarchy is suppressed.
        host.set_hierarchy_hover(Some(sprite_a));
        assert_eq!(host.hovered_entity(), None);

        // 2. Hovering an unselected sprite highlights it in the viewport.
        host.set_hierarchy_hover(Some(sprite_b));
        assert_eq!(host.hovered_entity(), Some(sprite_b));
        host.step_frame().unwrap();
        {
            let frame_2d = host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<Frame2dDraw>()
                .unwrap();
            assert_eq!(
                frame_2d.unlit_packets().len(),
                1,
                "hierarchy-hovered sprite should emit 1 custom shader highlight packet"
            );
            assert_eq!(frame_2d.unlit_packets()[0].sort_key, u64::MAX);
        }

        // 3. Leaving the viewport must NOT clobber an active hierarchy hover.
        host.clear_viewport_hover_2d();
        assert_eq!(host.hovered_entity(), Some(sprite_b));

        // 4. Stale leave event for a different row must NOT clear the active hierarchy hover.
        host.clear_hierarchy_hover_if_eq(sprite_a);
        assert_eq!(host.hovered_entity(), Some(sprite_b));

        // 5. Selecting the hovered entity clears the hover highlight.
        host.select_entity(Some(sprite_b));
        assert_eq!(host.hovered_entity(), None);

        // 6. Matching leave event clears the active hierarchy hover cleanly.
        host.set_hierarchy_hover(Some(sprite_a));
        assert_eq!(host.hovered_entity(), Some(sprite_a));
        host.clear_hierarchy_hover_if_eq(sprite_a);
        assert_eq!(host.hovered_entity(), None);

        host.shutdown();
    }

    #[test]
    fn smart_selection_hover_highlight_supports_svg_backed_sprites() {
        let tmp_assets = std::env::temp_dir().join("replicant_editor_svg_hover_test_assets");
        let _ = std::fs::remove_dir_all(&tmp_assets);
        std::fs::create_dir_all(&tmp_assets).expect("create temp assets dir");
        let svg_doc = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
            <circle cx="50" cy="50" r="40" fill="#ff5500"/>
        </svg>"##;
        std::fs::write(tmp_assets.join("badge.svg"), svg_doc).expect("write badge.svg");

        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (160, 120),
            assets_root: Some(tmp_assets.clone()),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new should succeed");

        let svg_sprite = host
            .spawn_preset(EntityPreset::Sprite2d, None)
            .expect("spawn svg_sprite")
            .expect("svg_sprite entity");
        host.set_sprite_texture(svg_sprite, Some("badge.svg"))
            .expect("assign badge.svg to sprite");
        host.select_entity(None);

        // Step frames until the async SvgAsset finishes uploading to GPU.
        for _ in 0..30 {
            host.step_frame().unwrap();
            let loaded = host
                .app
                .as_ref()
                .unwrap()
                .world()
                .get::<Sprite>(svg_sprite)
                .and_then(|s| s.svg.as_ref())
                .is_some_and(|h| {
                    host.app
                        .as_ref()
                        .unwrap()
                        .world()
                        .resource::<AssetServer>()
                        .is_some_and(|srv| srv.get::<replicant::assets::SvgAsset>(h.id()).is_some())
                });
            if loaded {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }

        let viewport = Vec2::new(160.0, 120.0);
        let center_px = {
            let cam = host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<EditorCamera2d>()
                .unwrap();
            cam.world_to_screen(Vec2::ZERO, viewport)
        };

        assert_eq!(
            host.update_viewport_hover_2d(center_px, viewport),
            Some(svg_sprite)
        );
        host.step_frame().unwrap();
        {
            let frame_2d = host
                .app
                .as_ref()
                .unwrap()
                .world()
                .resource::<Frame2dDraw>()
                .unwrap();
            let has_svg_highlight = frame_2d.unlit_packets().iter().any(|p| {
                p.kind == replicant::gfx::Draw2dKind::Svg && p.sort_key == u64::MAX
            });
            assert!(
                has_svg_highlight,
                "hovered SVG-backed sprite should emit a Draw2dKind::Svg highlight packet"
            );
        }

        host.shutdown();
        let _ = std::fs::remove_dir_all(&tmp_assets);
    }

    #[test]
    fn svg_anim_hot_reload_reflects_in_edit_preview_and_play_mode() {
        use replicant_svg_anim::{
            ComponentId, RotationMode, SvgAnimClip, SvgAnimTrack, SvgKeyframe, SvgNodeBinding,
            SvgRigAsset, SvgRigComponent, SvgTrackData, SvgTrackTarget,
        };

        let tmp_assets = std::env::temp_dir().join("replicant_editor_svg_anim_hot_reload_test");
        let _ = std::fs::remove_dir_all(&tmp_assets);
        let tex_dir = tmp_assets.join("textures");
        std::fs::create_dir_all(&tex_dir).expect("create temp textures dir");

        let svg_doc = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
            <g id="torso"><rect x="10" y="10" width="20" height="30" fill="#cccccc"/></g>
            <g id="arm"><rect x="30" y="10" width="20" height="10" fill="#888888"/></g>
        </svg>"##;
        let svg_path = tex_dir.join("Froind.svg");
        let rig_path = tex_dir.join("Froind.svgrig.ron");
        let clip_path = tex_dir.join("Froind.Wave.svganim.ron");
        std::fs::write(&svg_path, svg_doc).expect("write Froind.svg");

        let mut rig = SvgRigAsset::new("Froind", "Froind.svg");
        rig.components.push(SvgRigComponent {
            id: ComponentId::new(1),
            label: "torso".into(),
            binding: SvgNodeBinding::BySvgId("torso".into()),
            parent: None,
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        });
        rig.components.push(SvgRigComponent {
            id: ComponentId::new(2),
            label: "arm".into(),
            binding: SvgNodeBinding::BySvgId("arm".into()),
            parent: None,
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        });
        std::fs::write(&rig_path, rig.to_ron_string().unwrap()).expect("write rig");

        let mut clip_v1 = SvgAnimClip::new(ClipId::new(1), "Wave", 1.0, 24);
        clip_v1.tracks.push(SvgAnimTrack {
            target: SvgTrackTarget::Component(ComponentId::new(2)),
            data: SvgTrackData::Rotation {
                mode: RotationMode::ShortestArc,
                keys: vec![
                    SvgKeyframe::linear(0.0, 0.0),
                    SvgKeyframe::linear(1.0, 0.4),
                ],
            },
        });
        std::fs::write(&clip_path, clip_v1.to_ron_string().unwrap()).expect("write clip v1");

        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (160, 120),
            assets_root: Some(tmp_assets.clone()),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new");

        let entity = host
            .spawn_preset(EntityPreset::Sprite2d, None)
            .expect("spawn")
            .expect("entity");
        host.set_sprite_texture(entity, Some("textures/Froind.svg"))
            .expect("assign svg");
        {
            let world = host.app.as_mut().unwrap().world_mut();
            world.add_component(entity, SvgRigInstance::default()).unwrap();
            world.add_component(entity, SvgAnimator::new()).unwrap();
            world.add_component(entity, SvgNodeOverrides::new()).unwrap();
        }
        host.set_svg_rig_asset(entity, Some("textures/Froind.svgrig.ron"))
            .expect("set rig");
        host.add_svg_animator_clip(entity, "textures/Froind.Wave.svganim.ron")
            .expect("add clip");
        host.set_svg_animator_playback(entity, Some(ClipId::new(1)), true, 1.0, false)
            .expect("set playback");
        host.scrub_svg_animator_preview(entity, 0.5);

        // Wait for async asset load to settle.
        for _ in 0..40 {
            host.step_frame().unwrap();
            let ready = {
                let world = host.app.as_ref().unwrap().world();
                let a = world.get::<SvgAnimator>(entity).unwrap();
                a.evaluator.final_pose().components.len() == 2
                    && (a.evaluator.final_pose().components[1].transform.rotation - 0.2).abs()
                        < 1e-3
            };
            if ready {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }

        // Verify v1 pose in Scene Edit at t=0.5 (arm=0.2, torso=0.0).
        {
            let world = host.app.as_ref().unwrap().world();
            let pose = world
                .get::<SvgAnimator>(entity)
                .unwrap()
                .evaluator
                .final_pose();
            assert!((pose.components[1].transform.rotation - 0.2).abs() < 1e-3);
            assert!((pose.components[0].transform.rotation - 0.0).abs() < 1e-3);
        }

        // Modify clip on disk (change arm movement and add torso movement) and notify host.
        let mut clip_v2 = SvgAnimClip::new(ClipId::new(1), "Wave", 1.0, 24);
        clip_v2.tracks.push(SvgAnimTrack {
            target: SvgTrackTarget::Component(ComponentId::new(2)),
            data: SvgTrackData::Rotation {
                mode: RotationMode::ShortestArc,
                keys: vec![
                    SvgKeyframe::linear(0.0, 0.0),
                    SvgKeyframe::linear(1.0, 1.6),
                ],
            },
        });
        clip_v2.tracks.push(SvgAnimTrack {
            target: SvgTrackTarget::Component(ComponentId::new(1)),
            data: SvgTrackData::Rotation {
                mode: RotationMode::ShortestArc,
                keys: vec![
                    SvgKeyframe::linear(0.0, 0.0),
                    SvgKeyframe::linear(1.0, 0.8),
                ],
            },
        });
        std::fs::write(&clip_path, clip_v2.to_ron_string().unwrap()).expect("write clip v2");

        let reloaded = host.notify_asset_files_changed(&[rig_path.clone(), clip_path.clone()]);
        assert!(
            reloaded >= 1,
            "expected notify_asset_files_changed to queue reload for modified clip/rig"
        );
        // Simulate staying in Animation Studio for >250ms before returning to Scene view so that
        // BOTH the explicit save notification AND NativeFsBackend::with_watch fire in the same frame!
        std::thread::sleep(Duration::from_millis(350));

        // Wait for hot-reload to commit and reflect in Scene Edit preview.
        let mut edit_updated = false;
        for _ in 0..40 {
            host.step_frame().unwrap();
            let world = host.app.as_ref().unwrap().world();
            let pose = world
                .get::<SvgAnimator>(entity)
                .unwrap()
                .evaluator
                .final_pose();
            if pose.components.len() == 2
                && (pose.components[1].transform.rotation - 0.8).abs() < 1e-3
                && (pose.components[0].transform.rotation - 0.4).abs() < 1e-3
            {
                edit_updated = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            edit_updated,
            "modified animation clip must reflect immediately in Scene Edit mode"
        );

        // Enter Play Mode (PIE) and verify the PIE entity also evaluates the updated clip!
        host.enter_play_mode().expect("enter_play_mode");
        let pie_scene = host.pie_scene_id().expect("pie_scene_id");
        let mut pie_has_new_torso_movement = false;
        for _ in 0..30 {
            host.step_frame().unwrap();
            let world = host.app.as_ref().unwrap().world();
            for e in host.hierarchy_snapshot(&HashSet::new()).into_iter().map(|r| r.entity) {
                if world
                    .get::<SceneMember>(e)
                    .is_some_and(|m| m.scene == pie_scene)
                    && let Some(anim) = world.get::<SvgAnimator>(e)
                {
                    let pose = anim.evaluator.final_pose();
                    if pose.components.len() == 2
                        && pose.components[0].transform.rotation.abs() > 1e-3
                    {
                        pie_has_new_torso_movement = true;
                        break;
                    }
                }
            }
            if pie_has_new_torso_movement {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            pie_has_new_torso_movement,
            "added component movement in hot-reloaded clip must reflect in Play Mode (PIE)"
        );

        host.shutdown();
        let _ = std::fs::remove_dir_all(&tmp_assets);
    }

    #[test]
    fn svg_rig_candidate_matching_and_auto_assign() {
        use replicant_svg_anim::SvgRigAsset;

        let tmp_assets = std::env::temp_dir().join(format!(
            "replicant_svg_rig_match_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_assets);
        let chars_dir = tmp_assets.join("characters");
        let enemies_dir = tmp_assets.join("enemies");
        std::fs::create_dir_all(&chars_dir).expect("mkdir characters");
        std::fs::create_dir_all(&enemies_dir).expect("mkdir enemies");

        let minimal_svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32"><rect width="32" height="32"/></svg>"#;
        std::fs::write(chars_dir.join("hero.svg"), minimal_svg).expect("write hero.svg");

        // 1. Exact path match (with leading "./" and backslashes to verify normalization)
        let rig_exact = SvgRigAsset::new("HeroExact", ".\\characters\\hero.svg");
        std::fs::write(
            chars_dir.join("z_hero_exact.svgrig.ron"),
            rig_exact.to_ron_string().unwrap(),
        )
        .expect("write exact rig");

        // 2. Bare-filename primary_svg match
        let rig_bare = SvgRigAsset::new("HeroBare", "hero.svg");
        std::fs::write(
            chars_dir.join("a_hero_bare.svgrig.ron"),
            rig_bare.to_ron_string().unwrap(),
        )
        .expect("write bare rig");

        // 3. Empty primary_svg — should fall back to stem match ("hero") and expose primary_svg: None
        let rig_empty = SvgRigAsset::new("HeroEmpty", "   ");
        std::fs::write(
            chars_dir.join("hero.svgrig.ron"),
            rig_empty.to_ron_string().unwrap(),
        )
        .expect("write empty primary_svg rig");

        // 4. Same basename in a different directory — should be incompatible
        let rig_enemy = SvgRigAsset::new("EnemyHero", "enemies/hero.svg");
        std::fs::write(
            enemies_dir.join("hero.svgrig.ron"),
            rig_enemy.to_ron_string().unwrap(),
        )
        .expect("write enemy rig");

        // 5. Unrelated rig — incompatible
        let rig_other = SvgRigAsset::new("Other", "characters/villager.svg");
        std::fs::write(
            chars_dir.join("villager.svgrig.ron"),
            rig_other.to_ron_string().unwrap(),
        )
        .expect("write other rig");

        let mut host = EngineHost::new(EditorConfig {
            initial_viewport_size: (160, 120),
            assets_root: Some(tmp_assets.clone()),
            spawn_demo_scene: false,
            ..EditorConfig::default()
        })
        .expect("EngineHost::new");

        let entity = host
            .spawn_preset(EntityPreset::Sprite2d, None)
            .expect("spawn")
            .expect("entity");
        {
            let world = host.app.as_mut().unwrap().world_mut();
            world
                .add_component(entity, SvgRigInstance::default())
                .unwrap();
        }

        // Before assigning an SVG, entity_svg_path and find_matching_svg_rig return None.
        assert_eq!(host.entity_svg_path(entity), None);
        assert_eq!(host.find_matching_svg_rig(entity), None);

        host.set_sprite_texture(entity, Some("characters/hero.svg"))
            .expect("assign svg");
        assert_eq!(
            host.entity_svg_path(entity).as_deref(),
            Some("characters/hero.svg")
        );

        let candidates = host.list_svg_rig_candidates(entity);
        let paths: Vec<(&str, bool, Option<&str>)> = candidates
            .iter()
            .map(|c| (c.path.as_str(), c.compatible, c.primary_svg.as_deref()))
            .collect();

        assert_eq!(
            paths,
            vec![
                // Exact match ranks first even though its filename starts with 'z'
                (
                    "characters/z_hero_exact.svgrig.ron",
                    true,
                    Some("characters/hero.svg")
                ),
                // Bare-filename and empty-primary_svg stem matches are compatible, sorted by path
                ("characters/a_hero_bare.svgrig.ron", true, Some("hero.svg")),
                ("characters/hero.svgrig.ron", true, None),
                // Incompatible rigs sorted last by path
                (
                    "characters/villager.svgrig.ron",
                    false,
                    Some("characters/villager.svg")
                ),
                ("enemies/hero.svgrig.ron", false, Some("enemies/hero.svg")),
            ]
        );

        assert_eq!(
            host.find_matching_svg_rig(entity).as_deref(),
            Some("characters/z_hero_exact.svgrig.ron")
        );

        let assigned = host
            .auto_assign_svg_rig(entity)
            .expect("auto_assign_svg_rig");
        assert_eq!(
            assigned.as_deref(),
            Some("characters/z_hero_exact.svgrig.ron")
        );
        let inspected = host
            .inspect_selected()
            .and_then(|e| e.svg_rig_instance)
            .expect("svg_rig_instance");
        assert_eq!(
            inspected.rig_path.as_deref(),
            Some("characters/z_hero_exact.svgrig.ron")
        );

        host.shutdown();
        let _ = std::fs::remove_dir_all(&tmp_assets);
    }

    #[test]
    fn audio_asset_kind_spawn_and_assign_workflow() {
        assert_eq!(AssetKind::from_path(Path::new("sfx/jump.wav"), false), AssetKind::Audio);
        assert_eq!(AssetKind::from_path(Path::new("bgm/theme.OGG"), false), AssetKind::Audio);
        assert_eq!(AssetKind::from_path(Path::new("amb/wind.flac"), false), AssetKind::Audio);
        assert_eq!(AssetKind::from_path(Path::new("vo/line.mp3"), false), AssetKind::Audio);
        assert_eq!(AssetKind::Audio.badge(), "AUD");

        assert_eq!(
            AssetKind::from_path(Path::new("cues/footstep.rcue.ron"), false),
            AssetKind::SoundCue
        );
        assert_eq!(
            AssetKind::from_path(Path::new("cues/hit.rcue"), false),
            AssetKind::SoundCue
        );
        assert_eq!(AssetKind::SoundCue.badge(), "CUE");

        let mut host = EngineHost::new(EditorConfig {
            spawn_demo_scene: false,
            ..Default::default()
        })
        .expect("EngineHost::new");

        let entity = host
            .spawn_audio_source_from_asset(Path::new("cues/footstep.rcue.ron"))
            .expect("spawn_audio_source_from_asset")
            .expect("entity spawned");
        assert_eq!(host.selected_entity(), Some(entity));

        let world = host.app.as_ref().unwrap().world();
        assert_eq!(
            world.get::<Name>(entity).map(|n| n.as_str()),
            Some("footstep")
        );
        assert_eq!(
            world.get::<AudioSource>(entity).map(|s| s.path.as_str()),
            Some("cues/footstep.rcue.ron")
        );

        host.assign_audio_source_to_selected(Path::new("sfx/jump.wav"))
            .expect("assign_audio_source_to_selected");
        assert_eq!(
            host.app
                .as_ref()
                .unwrap()
                .world()
                .get::<AudioSource>(entity)
                .map(|s| s.path.as_str()),
            Some("sfx/jump.wav")
        );

        host.undo().expect("undo");
        assert_eq!(
            host.app
                .as_ref()
                .unwrap()
                .world()
                .get::<AudioSource>(entity)
                .map(|s| s.path.as_str()),
            Some("cues/footstep.rcue.ron")
        );

        host.shutdown();
    }

    #[test]
    fn create_list_and_resolve_sound_cue_helpers() {
        let base = std::env::temp_dir().join(format!(
            "replicant_editor_cue_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("sfx")).expect("create sfx dir");
        std::fs::write(base.join("sfx/step.wav"), b"RIFF").expect("write wav");
        std::fs::write(base.join("sfx/note.txt"), b"ignored").expect("write txt");

        let mut host = EngineHost::new(EditorConfig {
            spawn_demo_scene: false,
            ..Default::default()
        })
        .expect("EngineHost::new");
        host.assets_root = Some(base.clone());

        let clips = host.list_audio_clip_assets();
        assert_eq!(clips, vec!["sfx/step.wav".to_string()]);

        let first = host
            .create_sound_cue_file(Path::new("cues"), "footstep")
            .expect("create first cue");
        assert!(first.ends_with("cues/footstep.rcue.ron"));
        let second = host
            .create_sound_cue_file(Path::new("cues"), "footstep.rcue.ron")
            .expect("create second cue");
        assert!(second.ends_with("cues/footstep_2.rcue.ron"));

        assert_eq!(
            host.asset_vfs_rel_path(&first).as_deref(),
            Some("cues/footstep.rcue.ron")
        );

        let raw = std::fs::read_to_string(&first).expect("read cue");
        let parsed: replicant::SoundCueFile = ron::from_str(&raw).expect("parse default cue");
        assert!(parsed.clips.is_empty());
        assert_eq!(parsed.selection, replicant::CueSelectionMode::RandomNoRepeat);
        assert_eq!(parsed.volume_range, (1.0, 1.0));
        assert_eq!(parsed.pitch_range, (1.0, 1.0));
        assert_eq!(parsed.bus, AudioBusId::SFX);
        assert_eq!(parsed.cooldown_secs, 0.0);
        assert_eq!(parsed.max_polyphony, 0);

        host.shutdown();
        let _ = std::fs::remove_dir_all(&base);
    }
}
