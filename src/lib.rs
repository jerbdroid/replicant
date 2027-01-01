//! Replicant engine root crate.
//!
//! Integrates four cleanly separated layers:
//! - `cerberus`: Parallel DAG scheduler (`TaskPool`, `Schedule`, `TaskGraph`), ECS `World`, and `events`.
//! - `platform` (`replicant_platform`): Direct per-OS windowing (`Win32` / `AppKit` / `Wayland` / `Headless`),
//!   engine-owned `pump_events` loop, and `cerberus`-compatible `Send + Sync + 'static` events & input.
//! - `gfx` (`replicant_gfx`): Declarative `RenderGraph`, automatic barrier synthesis, swapchain viewports,
//!   and Slang shader assets.
//! - `rhi` (`replicant_rhi`): Runtime-selectable `Vulkan`, `DirectX 12`, and `Metal` Device API.

pub mod audio;
pub mod collision;
pub mod console;
pub mod input_map;
pub mod plugins;
pub mod runtime;
pub mod scene;
pub mod time;
pub mod trace;

pub use cerberus;
pub use glam;
pub use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
pub use replicant_app as app;
pub use replicant_assets as assets;
pub use replicant_audio as audio_core;
pub use replicant_collision as collision_core;
pub use replicant_gfx as gfx;
pub use replicant_gltf as gltf;
pub use replicant_io as io;
pub use replicant_kinematic as kinematic;
pub use replicant_platform as platform;
pub use replicant_rhi as rhi;
pub use replicant_script_sdk as script_sdk;
pub use replicant_scripting as scripting;
pub use replicant_text as text;

pub use app::{
    App, AppControl, AppError, BuiltApp, FixedUpdateSet, IntoSystemConfig, IntoSystemConfigs,
    IntoSystemSetConfigs, Plugin, PluginGroup, PluginGroupBuilder, Plugins, PostUpdateSet,
    PreUpdateSet, RenderSet, Runner, ScheduleLabel, SystemConfig, SystemConfigs, SystemSet,
    SystemSetConfig, SystemSetConfigs, SystemSetKey, UpdateSet, default_runner, main_thread_system,
};
pub use assets::{
    Asset, AssetDependency, AssetError, AssetEvent, AssetExecutionMode, AssetGraph, AssetId,
    AssetLoadProgress, AssetLoader, AssetPath, AssetServer, AssetServerConfig, Assets,
    DecodedTextureAsset,
    DecodedTextureSubresource, GpuUploadContext, GraphNode, Handle, LoadContext, LoadState,
    LoadedDependencies, TextureAsset, TextureAssetLoader, TextureLoaderConfig, UntypedAssetId,
    UntypedHandle, WeakHandle, asset_cpu_commit_system, asset_gpu_commit_system,
    asset_hot_reload_system, asset_server_update_system, decode_ktx2,
};
#[cfg(feature = "hot-reload")]
pub use assets::{
    DecodedSlangShader, SlangShaderAsset, SlangShaderEntryConfig, SlangShaderLoader, find_slangc,
    parse_slang_dependencies,
};
pub use gfx::{
    Aabb, AdapterInfo, AdapterType, ApiVersion, AssetEpoch, Backend, BackendPreference,
    BackendReport, BlendFactor, BlendMode2d, BlendOp, BufferDesc, BufferId, BufferUsage, CacheId,
    CachedPipeline, CachedSampler, Color, ColorBlendState, ColorTargetState, CompareOp,
    CompiledDrawList, CompiledFrameDrawLists, CullMode, DEFAULT_VIEWPORT_DRAW_PHASES,
    DebugDepthMode, DebugDepthPipelines, DebugDrawCmd, DebugLineRenderer, DebugPipelineSet,
    DebugScreenBatch, DebugSegment, DebugWorldBatch, DepthStencilStateDesc, DrawEntry,
    DrawListCompiler, DrawListShard, DrawMobility, DrawPhase, DrawPhaseMask, Frame2dDraw,
    FrameDebugDraw, FrameDrawLists, FrameGi2dData, FrameInstanceBufferPool, FrameLight2dData,
    FrameOptics2dData, FrameOverlay, FrameSceneLightingPool, FrontFace, Frustum,
    FrustumIntersection, FrustumSoa, GI_2D_SEED_HEADER_BYTES, Gi2dRenderer, Gi2dUploadParams,
    GpuEmissive2d, GpuLight2d, GpuOccluderSegment2d, GpuOptics2d, LightingDebugView2d,
    OPTICS_2D_HEADER_BYTES,
    GpuSpriteInstance, GpuTileChunkDesc, GraphicsConfig, GraphicsEngine, GraphicsPipelineDesc,
    HdrGraphOutputs, HighLevelDrawList, InstanceBuffer, InstanceData, ANALYTICAL_MAX_OCCLUDERS_2D,
    BVH2D_LEAF_FLAG, BVH2D_MAX_LEAF_SEGMENTS, Bvh2dBuildScratch, GpuBvh2dNode,
    LIGHT_2D_FLAG_CASTS_SHADOWS, LIGHTMAP_2D_FORMAT, Light2dRenderer, Light2dTraceMode,
    MaterialDesc, MaterialId,
    MaterialPushConstants, MaterialRegistry, MaterialResolver, MemoryLocation, MeshData, MeshId,
    MeshRegistry, MeshResolver, MeshVertex, NoOpPacketCache, PBR_FLAG_ALPHA_MASK, PacketCache,
    PbrMaterialPushConstants, PhasePipelineTemplate, PhaseTargetTable, PipelineId, PipelineKey,
    PipelineRegistry, PolygonMode, PresentMode, PrimitiveTopology, ProceduralTextureData,
    RenderGraph, ResolvedMaterial, ResolvedMesh, ResourceState, RhiResult, RingStorageBuffer,
    SamplerCache, SceneLightingUniforms, ShaderAsset, ShaderId, ShaderLibrary, ShaderModuleId,
    ShaderProgramDesc, ShaderProgramId, SlangShaderPackage, SlangTarget, SPRITE_2D_HEADER_BYTES,
    SPRITE_FLAG_FLIP_X, SPRITE_FLAG_FLIP_Y, SPRITE_FLAG_SHAPE_HARD_EDGE, SPRITE_FLAG_SHAPE_MASK,
    SPRITE_FLAG_SHAPE_SHIFT, SPRITE_FLAG_SOLID, Sprite2dBatch, Sprite2dDrawPacket,
    Sprite2dRenderer, SpriteFilter, SpriteHighlightStyle, SpriteShapeKind, SubmeshRange,
    SurfaceFrameStatus, TextureCompressionCaps, TextureDesc, TextureFormat, TextureHandle,
    TextureId, TextureRegistry, TextureSubresourceData, TextureUsage, Tilemap2dBatch,
    Tilemap2dRenderer, UpscaleFilter, VertexAttributeDesc, VertexBufferLayoutDesc, VertexFormat,
    VertexStepMode, ViewId, ViewportDrawConfig, ViewportSurface, VirtualCanvasTarget,
    enumerate_adapters, pack_indices, pack_instances, pack_vertices, primitives, probe_backends,
    record_2d_lit_pass, record_2d_pass, record_2d_unlit_pass, record_composite_2d_pass,
    record_debug_draw_pass, record_gi_2d_history_pass, record_gi_2d_passes, record_light_2d_pass,
    record_optics_2d_pass, record_overlay_pass, record_pixel_upscale_pass,
    record_viewport_draw_lists_pass, record_viewport_draw_lists_pass_with_depth,
};
pub use gltf::{
    DecodedAlphaMode, DecodedCamera, DecodedGltfAsset, DecodedGltfScene, DecodedNode,
    DecodedScene, GltfAsset, GltfAssetId, GltfAssetLoader, GltfCameraProjection, GltfError,
    GltfExecutionMode, GltfLoadEvent, GltfLoadState, GltfLoader, GltfUploadConfig,
    GltfUploadContext, LoadedGltf, LoadedGltfMesh, LoadedGltfPrimitive, poll_gltf_io_system,
    upload_gltf_assets_system,
};
pub use io::{
    DesktopStoragePaths, FileChangeEvent, FileChangeEvents, FileChangeKind, FileMetadata,
    FileSystem, IoCompletion, IoError, IoEvents, IoHandle, IoPayload, IoPriority, IoRequest,
    IoResult, MemoryBackend, MountBackend, MountId, NativeFsBackend, PakBackend, PakCompression,
    PakEntry, PakToc, PakWriter, StorageDomain, VfsPath, VfsUri,
};
pub use input_map::{
    ActionMapAsset, ActionMapAssetLoader, ActiveActionMap, load_action_map_asset,
    sync_action_map_asset_system,
};
pub use platform::{
    ACTION_MAP_SCHEMA_VERSION, ActionMap, ActionMapDocument, Axis1DSource, Axis2DSource,
    GamepadAxis, GamepadButton, GamepadPoller, GamepadState, InputBinding, InputEvent, InputState,
    KeyCode, LogicalSize, MouseButton, PhysicalExtent, Platform, PlatformBackendKind,
    PlatformEvents, PumpStatus, WindowDesc, WindowEvent, WindowId,
};
pub use crate::audio::{
    AudioBackendMode, AudioClipAsset, AudioClipAssetLoader, AudioEvent, AudioListener, AudioSource,
    AudioStreamAsset, AudioStreamAssetLoader, AudioSystem, AudioTimeDomain, CueSelectionMode,
    DEFAULT_MAX_RESIDENT_CLIP_BYTES, DecodedAudioClip, DecodedAudioStream, DecodedSoundCue,
    SoundCueAsset, SoundCueAssetLoader, SoundCueFile, TYPE_NAME_AUDIO_LISTENER,
    TYPE_NAME_AUDIO_SOURCE, TYPE_NAME_AUDIO_WORLD_SETTINGS, apply_script_audio_command,
    forward_script_audio_events,
};
pub use replicant_audio::{
    AttenuationModel, AudioWorldSettings, BeyondMaxDistancePolicy, BiquadMode, BusGraphConfig,
    BusNodeConfig, DirectionalCone, DspEffectSpec, LoopRegion, Spatial2dSettings,
    Spatial3dSettings, SpatialMode, UnderrunPolicy,
};
pub use crate::collision::{
    Collider2d, Collider3d, CollisionBridge2d, CollisionBridge3d, CollisionDebugConfig,
    CollisionDebugPlugin, CollisionEvent2d, CollisionEvent3d, CollisionPlugin, PreviousTransform,
    SpriteColliderFit, TYPE_NAME_COLLIDER_2D, TYPE_NAME_COLLIDER_3D,
};
pub use console::{
    CVarChangeHook, CVarEntry, CVarRegistry, CVarValue, CapturedLog, CommandArgs, CommandFn,
    CommandRegistry, CompleterFn, Console, ConsoleAppExt, ConsoleCommand, ConsoleLevel,
    ConsoleLine, ConsoleOutput, IntoCVarValue, LineEditor, PendingConsoleCommands,
};
pub use plugins::{
    ActiveTraceSink, AssetPlugin, AudioAnimEventMap, AudioPlugin, CONSOLE_OVERLAY_LAYER,
    ConsoleConfig, ConsolePlugin, DebugDraw,
    DebugDrawConfig, DebugDrawPlugin, DebugLifetime, DebugStyle, DebugText, DefaultPlugins,
    FPS_HUD_OVERLAY_LAYER, GltfPlugin, GraphicsPlugin, HdrForwardPlugin, HdrProceduralSkyConfig,
    IoPlugin, MinimalPlugins, OwnedIblEnvironment, Render2dPlugin, RenderCorePlugin, ScenePlugin,
    ScriptCommandContext, ScriptPlugin, Sprite2dGpuState, Sprite2dPlugin, TaskPoolPlugin,
    TextPlugin, TextScale,
    TimePlugin, ViewportRenderPlugin, ViewportScale, WindowMode, WindowPlugin,
    record_2d_viewport_graph, render_2d_viewport_system, render_hdr_viewport_system,
    script_fixed_update_system, script_update_system, sync_frame_control_to_app_control_system,
    track_viewport_scale_system, upload_sprites_2d_system,
};
#[cfg(feature = "wasm-scripting")]
pub use plugins::{
    load_wasm_script_asset, script_asset_instantiate_system, script_hot_reload_system,
};
pub use scripting::{
    ScriptAttachment, ScriptBuildConfig, ScriptBuildDiagnostic, ScriptBuildHandle,
    ScriptBuildResult, ScriptBuildRunner, ScriptData, ScriptEvent, ScriptHost, ScriptModuleAsset,
    ScriptModuleAssetLoader, ScriptReloadEvent, ScriptRuntime, StaticRuntime,
};
#[cfg(feature = "wasm-scripting")]
pub use scripting::WasmRuntime;
pub use runtime::{
    EngineRuntime, FrameControl, FrameSchedules, ViewportRenderSettings, check_quit_action_system,
    clear_draw_lists_system, clear_frame_debug_draw_system, clear_frame_overlay_system,
    handle_window_events_system, poll_file_changes_system, poll_io_completions_system,
    pump_platform_events_system, render_viewport_draw_lists_system,
};
pub use time::{
    DEFAULT_FIXED_HZ, DEFAULT_MAX_DELTA, DEFAULT_MAX_FIXED_STEPS_PER_FRAME, FixedTime, Time,
};
pub use scene::{
    AmbientLight2d, AtlasGridDesc, AtlasRegion, AtlasRegionId, Camera, Camera2d, Children,
    ColorGradient, ColorStop, ComponentRegistration, Curve1d, DeserializeContext,
    EditorVisibilityFilter, EmitterShape2d,
    EntityMap, ExtractedSprite, ExtractedTileChunk, Frame2dStaging, FrameInstanceStaging,
    FrameLight2dStaging, FrameTilemap2dStaging, GlobalTransform, GltfSceneRef,
    HierarchyTransformError, IsolationLayer,
    IsolationPolicy, LayerAllocator, LayerMask, Light2dExtractionStats, LightOccluder2d,
    LightOccluderDebugConfig, Lighting2dDebugDrawPlugin, Lighting2dDebugState, LightingMode2d,
    LoadedGltfHandles, MAX_ISOLATION_LAYERS, MaterialSource,
    MeshRenderer, MeshSource, Name, OptRes, PARALLEL_PARTICLE_SIM_THRESHOLD, PARALLEL_SPRITE_EXTRACT_CHUNK_SIZE,
    PARALLEL_TRANSFORM_CHUNK_SIZE, PackedTile, Parent, Particle2dStats, ParticleBlendMode,
    ParticleBurst2d, ParticleEffect2d, ParticleEffect2dFile, ParticleEffect2dLoader,
    ParticleEffectSource, ParticleEmitter2d, ParticleFilter, PendingPrefabInstance,
    PendingSceneInstance, PersistentId, PixelSnapMode, PointLight2d, PointLightDebugConfig, PrefabAsset,
    PrefabAssetLoader, PrefabDocument, PrefabInstance, PrefabNodeOverride, PrefabRef, Projection,
    RangeF32, RangeU32, RangeVec2, RayTracedLighting2dSettings, RayTracedQualityPreset2d, Rect2d,
    RenderAssetBinding, ResourceRegistration, ScalingMode2d,
    ShadowCullMode2d,
    SimulationSpace2d, SortOrder2d, SortingLayer, Sprite, SpriteExtractionStats, SpriteShape,
    SpriteSheetAnimation, SpriteSlice, SpriteSortKey, StagedVirtualCanvas, Svg2d, SvgAnim2dPlugin,
    SvgAnimClock, SvgAnimEventQueue, SvgAnimSet, SvgAnimStats, SvgAnimator, SvgClip,
    SvgClipLoader, SvgGraph, SvgGraphLoader, SvgNodeOverride, SvgNodeOverrides, SvgRig,
    SvgRigInstance, SvgRigLoader, SvgSocketAttachment, TextureAtlas,
    TextureAtlasFile, TextureAtlasLoader, TileChunk, Tilemap, TilemapExtractionStats, Tileset,
    VirtualFit, advance_sprite_animations_system, clear_frame_2d_system,
    extract_lighting_2d_system, extract_particles_2d_system, extract_sprites_2d_system,
    extract_tilemaps_2d_system, simulate_particles_2d_system, spawn_svg_socket_collider,
    sync_camera_2d_viewport_system,
    SCENE_FORMAT_VERSION, SaveOptions, SaveScope, SceneAsset, SceneAssetLoader, SceneAssignment,
    SceneContext, SceneDocument, SceneEntityId, SceneError, SceneEvent, SceneExtractionStats,
    SceneId, SceneInstance, SceneLoadError, SceneLoadOptions, SceneManager, SceneMember,
    SceneResources, SceneSimulating, SceneState, SceneTime, SceneTransitionId,
    SceneTransitionPolicy, SceneTransitionState, SceneTypeRegistry, SceneValue, SceneVisible,
    ActivePlaySession, PlaySessionId, SerializeContext, SerializedEntity, SpawnGltfOptions, SpawnMode, SpawnOptions,
    SpawnedGltfScene, SpawnedPrefab, SpawnedScene, Transform, TransformCache, Transient,
    UnknownTypePolicy, WorldBounds, WorldBoundsSyncState, camera_is_visible,
    compile_scene_draw_lists_system, compute_relative_mat4, compute_world_mat4,
    entity_is_simulating, entity_visible_to_layers, entity_visible_to_view, extract_scene_system,
    from_scene_value,
    invalidate_subtree_transform_caches, is_descendant_or_self, parent_relative_mat4,
    parent_world_mat4, pending_prefab_spawn_system,
    pending_scene_spawn_system, prefab_hot_reload_system, propagate_transforms_system,
    register_asset_ref_types, register_builtin_scene_types, remove_parent, save_prefab,
    save_prefab_to_ron, save_world, save_world_to_ron, scene_manager_lifecycle_system,
    scene_manager_tick_time_system, set_parent, set_parent_cross_scene, spawn_gltf_scene,
    walk_subtree_relative, walk_subtree_relative_with,
    spawn_prefab_asset, spawn_scene, spawn_scene_asset, spawn_scene_from_ron,
    spawn_scene_with_assets, spawn_spatial, sync_camera_aspect_system, to_scene_value,
    try_set_parent, update_world_bounds_system, upload_frame_instances_system,
};
pub use trace::{EngineTraceSink, TraceSpan, TraceSummary};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_backends_to_slang_targets() {
        assert_eq!(Backend::Vulkan.slang_target(), SlangTarget::Spirv);
        assert_eq!(Backend::Dx12.slang_target(), SlangTarget::Dxil);
        assert_eq!(Backend::Metal.slang_target(), SlangTarget::Msl);
    }

    #[test]
    fn enumerates_adapters_via_auto_backend_without_panicking() {
        let _ = enumerate_adapters(BackendPreference::Auto);
    }
}
