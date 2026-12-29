//! High-level Engine Graphics API for Replicant.
//!
//! Separates engine rendering concepts (declarative `RenderGraph`, automatic barrier synthesis,
//! swapchain viewport lifecycle, frame timeline pacing, and Slang `ShaderAsset`s) from the
//! low-level `replicant_rhi` Device API and OS windowing crates.

pub mod bvh_2d;
pub mod color;
pub mod debug_draw;
pub mod draw_list;
pub mod gi_2d;
pub mod graph;
pub mod hdr_pipeline;
pub mod ibl;
pub mod light_2d;
pub mod material;
pub mod mesh;
pub mod overlay;
pub mod ring_buffer;
pub mod screen_quad;
pub mod sprite_2d;
pub mod svg_2d;
pub mod texture;
pub mod tilemap_2d;
pub mod transient_pool;

pub use bvh_2d::{
    BVH2D_LEAF_FLAG, BVH2D_MAX_LEAF_SEGMENTS, Bvh2dBuildScratch, GpuBvh2dNode,
};
pub use color::Color;
pub use debug_draw::{
    DEBUG_CLIP_W_EPS, DEBUG_LINE_HEADER_BYTES, DEFAULT_DEBUG_DEPTH_BIAS,
    DEFAULT_XRAY_OCCLUDED_ALPHA, DebugDepthMode, DebugDepthPipelines, DebugDrawCmd,
    DebugLineRenderer, DebugPipelineSet, DebugScreenBatch, DebugSegment, DebugWorldBatch,
    FrameDebugDraw, clip_segment_near_plane, record_debug_draw_pass,
};
pub use glam;
pub use glam::{Mat4, Quat, Vec2, Vec3, Vec4};

pub use draw_list::{
    AssetEpoch, ByteSlice, CacheId, CachedPacket, CompileOptions, CompiledDrawList,
    CompiledDrawListBuilder, CompiledDrawListStats, CompiledFrameDrawLists, DrawCommand,
    DrawEntry, DrawListCompiler, DrawListShard, DrawMobility, DrawPacket, DrawPhase,
    DrawPhaseMask, FrameDrawLists, HighLevelDrawList, IndexBufferBinding, MAX_VERTEX_STREAMS,
    MaterialId, MaterialResolver, MaterialTag, MeshId, MeshResolver, MeshTag, NoOpPacketCache,
    PacketCache, ReplayStats, ResolvedMaterial, ResolvedMesh, SortKey, SortPolicy,
    VertexStreamBinding, ViewId,
};
pub use gi_2d::{
    FrameGi2dData, FrameOptics2dData, GI_2D_SEED_HEADER_BYTES, Gi2dRenderer, Gi2dUploadParams,
    GpuEmissive2d, GpuOptics2d, LightingDebugView2d, OPTICS_2D_HEADER_BYTES,
    record_gi_2d_history_pass, record_gi_2d_passes, record_optics_2d_pass,
};
pub use graph::{
    CompiledPassPlan, CompiledRenderGraph, ComputePassBuilder, GraphBuffer, GraphResources,
    GraphTexture, RenderGraph, RenderPassBuilder, ResolvedGraphBuffer, ResolvedGraphTexture,
    TransferPassBuilder, TransientAllocations, VirtualBufferTransition, VirtualTextureTransition,
};
pub use hdr_pipeline::{
    ClusterCullInputs, DEFAULT_CLUSTER_DIMS, DEFAULT_MAX_LIGHTS_PER_CLUSTER, HdrForwardPipeline,
    HdrForwardPipelineConfig, HdrGraphOutputs, SHADOW_VIEW_ID, SkyboxInputs,
};
pub use ibl::{IblBakeConfig, IblBaker, IblEnvironment, ProceduralSkyDesc};
pub use light_2d::{
    ANALYTICAL_MAX_OCCLUDERS_2D, FrameLight2dData, GpuLight2d, GpuOccluderSegment2d,
    LIGHT_2D_FLAG_CASTS_SHADOWS, LIGHT_2D_FLAG_FRUSTUM, LIGHT_LAYERS_2D_FORMAT,
    LIGHTMAP_2D_FORMAT, Light2dRenderer, Light2dTraceMode, OCCLUDER_2D_CULL_BACK,
    OCCLUDER_2D_CULL_BOTH, OCCLUDER_2D_CULL_FRONT, OCCLUDER_2D_CULL_MASK,
    record_composite_2d_pass, record_composite_2d_pass_with_layers, record_light_2d_pass,
    record_light_2d_pass_with_layers,
};
pub use material::{
    BloomExtractPushConstants, BuiltinMeshPbrShaders, BuiltinMeshUnlitShaders, CachedPipeline,
    ClusterBuildPushConstants, ClusterCullPushConstants, FrameInstanceBufferPool,
    FrameSceneLightingPool, GpuPunctualLight, InstanceBuffer, InstanceData, MaterialDesc,
    MaterialPushConstants, MaterialRegistry, MeshVertex, PBR_FLAG_ALPHA_MASK,
    PBR_FLAG_OUTPUT_LINEAR_HDR, PbrMaterialPushConstants, PhasePipelineTemplate, PhaseTargetTable,
    PipelineKey, PipelineRegistry, PunctualLightType, SceneLightingUniforms, ShaderAsset,
    ShaderAssetTag, ShaderId, ShaderLibrary, ShaderProgramDesc, ShaderProgramId, ShaderProgramTag,
    TonemapPushConstants, VertexLayoutRegistry, builtin_shaders, instance_buffer_layout,
    instanced_mesh_vertex_layouts, mesh_vertex_buffer_layout, pack_instances,
    pack_punctual_lights, pack_vertices, vertex_layout_hash,
};
pub use mesh::{
    Aabb, BVH4_EMPTY_CHILD, BVH4_LEAF_FLAG, Bvh4FrontierTask, Bvh4Input, Bvh4Node,
    Bvh4TraversalStats, ClusteredBvh4, Frustum, FrustumIntersection, FrustumSoa, FrustumSoaResult,
    MeshData, MeshRegistry, SPATIAL_CLUSTER_SIZE, SoaAabb4, SpatialCluster, SubmeshRange,
    morton_3d_10bit, pack_indices, primitives,
};
pub use overlay::{
    FrameOverlay, OVERLAY_PUSH_CONSTANT_BYTES, OverlayPacket, record_overlay_pass,
};
pub use ring_buffer::RingStorageBuffer;
pub use screen_quad::{
    QuadBatch, QuadFilter, SCREEN_QUAD_FLAG_SOLID, ScreenQuad, ScreenQuadRenderer,
};
pub use sprite_2d::{
    BlendMode2d, Draw2dCommand, Draw2dKind, Draw2dPacket, Draw2dResources, Frame2dDraw,
    Frame2dDrawStats, GpuSpriteInstance, SPRITE_2D_HEADER_BYTES, SPRITE_FLAG_FLIP_X,
    SPRITE_FLAG_FLIP_Y, SPRITE_FLAG_SHAPE_HARD_EDGE, SPRITE_FLAG_SHAPE_MASK,
    SPRITE_FLAG_SHAPE_SHIFT, SPRITE_FLAG_SOLID, Sprite2dBatch, Sprite2dDrawPacket,
    Sprite2dRenderer, SpriteFilter, SpriteHighlightStyle, SpriteShapeKind, UpscaleFilter,
    VirtualCanvasTarget,
    record_2d_lit_pass, record_2d_lit_pass_mrt, record_2d_pass, record_2d_unlit_pass,
    record_pixel_upscale_pass,
};
pub use svg_2d::{
    GpuSvgInstance, GpuSvgNodeResolved, SVG_INST_FLAG_HARD_EDGE, Svg2dBatch, Svg2dBatchKey,
    Svg2dPushConstants, Svg2dRenderer, Svg2dStandalonePacket, SvgAssetGpu, coalesce_svg_batches,
    record_standalone_svg_pass,
};
pub use tilemap_2d::{GpuTileChunkDesc, Tilemap2dBatch, Tilemap2dRenderer};
pub use texture::{
    CachedSampler, ProceduralTextureData, SamplerCache, TextureAssetTag, TextureHandle,
    TextureRegistry, mip_level_count,
};
pub use transient_pool::{
    DEFAULT_TRANSIENT_IDLE_TTL_FRAMES, TransientBufferKey, TransientPoolStats,
    TransientResourcePool, TransientTextureKey,
};
pub use replicant_rhi::{
    AdapterInfo, AdapterType, AddressMode, ApiVersion, Backend, BackendPreference, BackendReport,
    BindlessCubemapIndex, BindlessHeapConfig, BindlessRwStorageBufferIndex, BindlessSamplerIndex,
    BindlessStorageBufferIndex, BindlessStorageTextureArrayIndex, BindlessStorageTextureIndex,
    BindlessTextureIndex, BlendFactor, BlendOp, BorderColor, BufferDesc, BufferId,
    BufferTextureCopy, BufferUsage, ColorBlendState, ColorTargetState, CompareOp,
    ComputePipelineDesc, CullMode, DepthStencilStateDesc, ExternalSemaphoreHandle,
    ExternalTextureHandle, FilterMode, FrontFace, GraphicsPipelineDesc, HasDisplayHandle, HasWindowHandle, IndexFormat, LoadOp,
    MAX_PUSH_CONSTANT_BYTES, MemoryLocation, MipmapMode, PipelineId, PolygonMode, PresentMode,
    PrimitiveTopology, PushConstantBytes, QueueCapabilities, ResourceState, RhiError, RhiResult,
    SamplerDesc, SamplerId, ScissorRect, ShaderModuleId, SlangShaderPackage, SlangTarget, StoreOp,
    TextureBlitRegion, TextureCompressionCaps, TextureDesc, TextureDimension, TextureFormat,
    TextureId, TextureSubresourceRange, TextureUsage, VertexAttributeDesc, VertexBufferLayoutDesc,
    VertexFormat, VertexStepMode, Viewport,
};

use cerberus::scheduler::{ExternalGate, TaskGraph, TaskPool};
use replicant_rhi::{
    AcquireOutcome, BarrierBatch, BufferBarrier, CommandEncoder, Device, DeviceDesc, FenceId,
    Instance, InstanceDesc, PresentOutcome, SurfaceId, SwapchainDesc, SwapchainId, TextureBarrier,
};

/// Tightly packed CPU byte slice for a single `(mip_level, array_layer)` texture subresource.
#[derive(Debug, Clone, Copy)]
pub struct TextureSubresourceData<'a> {
    pub mip_level: u32,
    pub array_layer: u32,
    pub data: &'a [u8],
}

/// Engine startup configuration for graphics initialization and runtime backend selection.
#[derive(Debug, Clone)]
pub struct GraphicsConfig {
    pub application_name: String,
    pub backend_preference: BackendPreference,
    pub enable_validation: bool,
    pub frames_in_flight: usize,
    pub present_mode: PresentMode,
    pub bindless_heap: BindlessHeapConfig,
    /// Optional OS adapter LUID (Windows DXGI `LUID`) to prefer when selecting a physical GPU,
    /// ensuring cross-API shared surfaces (e.g., Vulkan <-> D3D11) reside on the same adapter.
    pub preferred_adapter_luid: Option<[u8; 8]>,
}

impl Default for GraphicsConfig {
    fn default() -> Self {
        Self {
            application_name: "replicant".to_string(),
            backend_preference: BackendPreference::Auto,
            enable_validation: false,
            frames_in_flight: 2,
            present_mode: PresentMode::Fifo,
            bindless_heap: BindlessHeapConfig::default(),
            preferred_adapter_luid: None,
        }
    }
}

/// Per-window swapchain presentation target managed by `GraphicsEngine`.
#[derive(Debug)]
pub struct ViewportSurface {
    surface_id: SurfaceId,
    swapchain_id: SwapchainId,
    desc: SwapchainDesc,
    needs_reconfigure: bool,
}

impl ViewportSurface {
    pub fn dimensions(&self) -> (u32, u32) {
        (self.desc.width, self.desc.height)
    }

    pub fn present_mode(&self) -> PresentMode {
        self.desc.present_mode
    }

    pub fn format(&self) -> TextureFormat {
        self.desc.preferred_format
    }
}

/// Default draw phases replayed onto a swapchain viewport by [`ViewportDrawConfig::default`].
pub const DEFAULT_VIEWPORT_DRAW_PHASES: &[DrawPhase] = &[
    DrawPhase::Opaque,
    DrawPhase::AlphaMask,
    DrawPhase::Transparent,
    DrawPhase::Overlay,
];

/// Configuration for rendering [`CompiledFrameDrawLists`] onto a color target or [`ViewportSurface`].
#[derive(Debug, Clone, Copy)]
pub struct ViewportDrawConfig<'a> {
    pub view: ViewId,
    pub clear_color: [f32; 4],
    pub phases: &'a [DrawPhase],
    pub depth_format: Option<TextureFormat>,
}

impl Default for ViewportDrawConfig<'static> {
    fn default() -> Self {
        Self {
            view: ViewId(0),
            clear_color: [0.0, 0.0, 0.0, 1.0],
            phases: DEFAULT_VIEWPORT_DRAW_PHASES,
            depth_format: None,
        }
    }
}

/// Appends a render pass to `graph` that clears `color_target`, optionally allocates a transient
/// depth attachment sized to `dimensions`, sets dynamic viewport & scissor to `(0, 0, w, h)`,
/// and replays all non-empty `(config.view, phase)` [`CompiledDrawList`]s from `draw_lists` in
/// `config.phases` order.
pub fn record_viewport_draw_lists_pass(
    graph: &mut RenderGraph,
    color_target: GraphTexture,
    dimensions: (u32, u32),
    draw_lists: &CompiledFrameDrawLists,
    config: &ViewportDrawConfig<'_>,
) {
    let _ = record_viewport_draw_lists_pass_with_depth(
        graph,
        color_target,
        dimensions,
        draw_lists,
        config,
        false,
    );
}

/// Same as [`record_viewport_draw_lists_pass`], returning the optional transient depth
/// [`GraphTexture`] and using `StoreOp::Store` when `keep_depth` is `true` so downstream
/// passes (such as [`record_debug_draw_pass`]) can load and depth-test against it.
pub fn record_viewport_draw_lists_pass_with_depth(
    graph: &mut RenderGraph,
    color_target: GraphTexture,
    dimensions: (u32, u32),
    draw_lists: &CompiledFrameDrawLists,
    config: &ViewportDrawConfig<'_>,
    keep_depth: bool,
) -> Option<GraphTexture> {
    let lists: Vec<std::sync::Arc<CompiledDrawList>> = config
        .phases
        .iter()
        .filter_map(|&phase| draw_lists.get(config.view, phase))
        .filter(|list| !list.is_empty())
        .collect();

    let total_weight = if lists.is_empty() {
        20
    } else {
        lists
            .iter()
            .fold(0u32, |acc, list| acc.saturating_add(list.estimated_cpu_weight()))
    };

    let depth_target = config.depth_format.map(|format| {
        graph.create_transient_texture(TextureDesc {
            label: Some("viewport_depth".to_string()),
            width: dimensions.0.max(1),
            height: dimensions.1.max(1),
            depth_or_array_layers: 1,
            mip_levels: 1,
            format,
            usage: TextureUsage::DEPTH_STENCIL,
            dimension: TextureDimension::D2,
        })
    });

    let clear_color = config.clear_color;
    let depth_store_op = if keep_depth {
        StoreOp::Store
    } else {
        StoreOp::DontCare
    };
    graph.add_render_pass("viewport_draw_lists", |pass| {
        pass.weight(total_weight);
        pass.write_color(color_target, LoadOp::Clear(clear_color), StoreOp::Store);
        if let Some(depth) = depth_target {
            pass.write_depth(depth, LoadOp::Clear(1.0), depth_store_op);
        }
        move |encoder, _resources| {
            let viewport = Viewport::new(0.0, 0.0, dimensions.0 as f32, dimensions.1 as f32);
            let scissor = ScissorRect::new(0, 0, dimensions.0, dimensions.1);
            if lists.is_empty() {
                encoder.set_viewport(viewport);
                encoder.set_scissor(scissor);
            } else {
                for list in &lists {
                    list.replay_with_default_viewport(encoder, viewport, scissor);
                }
            }
        }
    });

    depth_target
}

/// Result of attempting to render and present a single frame onto a `ViewportSurface`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceFrameStatus {
    /// Frame was rendered and queued for presentation.
    Presented { frame_number: u64 },
    /// Window client area is currently `0x0` (minimized); rendering was skipped cleanly.
    SkippedMinimized,
    /// Swapchain reported out-of-date during acquisition and was marked for reconfiguration.
    SkippedOutOfDate,
}

/// Probes all graphics backends (`Vulkan`, `DirectX 12`, `Metal`) on the host machine.
pub fn probe_backends(application_name: &str) -> Vec<BackendReport> {
    let desc = InstanceDesc {
        application_name: application_name.to_string(),
        enable_validation: false,
        surface_display: None,
    };
    Instance::probe_backends(&desc)
}

/// Enumerates physical GPU adapters using the requested runtime `BackendPreference`.
pub fn enumerate_adapters(
    preference: BackendPreference,
) -> RhiResult<(Backend, Vec<AdapterInfo>)> {
    let desc = InstanceDesc {
        enable_validation: false,
        ..InstanceDesc::default()
    };
    let instance = Instance::with_preference(preference, &desc)?;
    let backend = instance.backend();
    let adapters = instance.enumerate_adapters()?;
    Ok((backend, adapters))
}

/// Picks the best adapter index from an enumerated list (`DiscreteGpu > IntegratedGpu > VirtualGpu > Cpu`).
pub fn select_best_adapter(adapters: &[AdapterInfo]) -> Option<&AdapterInfo> {
    adapters.iter().max_by_key(|adapter| {
        let queue_bonus = (u32::from(adapter.queue_capabilities.graphics) * 20)
            + (u32::from(adapter.queue_capabilities.compute) * 10);
        adapter.adapter_type.selection_score() + queue_bonus
    })
}

/// Per-in-flight-frame slot tracking transient allocations and fence readiness.
struct FrameSlot {
    submitted_frame: u64,
    transients: Option<TransientAllocations>,
    gate: ExternalGate,
}

impl FrameSlot {
    fn new() -> Self {
        Self {
            submitted_frame: 0,
            transients: None,
            gate: ExternalGate::signaled(),
        }
    }
}

/// Persistent GPU resource queued for deferred destruction once its last-used frame completes.
enum RetiredResource {
    Buffer(BufferId),
    Texture(TextureId),
    Sampler(SamplerId),
    ShaderModule(ShaderModuleId),
    GraphicsPipeline(PipelineId),
    ComputePipeline(PipelineId),
}

impl RetiredResource {
    fn destroy(self, device: &mut Device) -> RhiResult<()> {
        match self {
            RetiredResource::Buffer(id) => device.destroy_buffer(id),
            RetiredResource::Texture(id) => device.destroy_texture(id),
            RetiredResource::Sampler(id) => device.destroy_sampler(id),
            RetiredResource::ShaderModule(id) => device.destroy_shader_module(id),
            RetiredResource::GraphicsPipeline(id) => device.destroy_graphics_pipeline(id),
            RetiredResource::ComputePipeline(id) => device.destroy_compute_pipeline(id),
        }
    }
}

fn default_post_upload_buffer_state(usage: BufferUsage) -> Option<ResourceState> {
    if usage.contains(BufferUsage::VERTEX) || usage.contains(BufferUsage::INDEX) {
        Some(ResourceState::VertexOrIndexRead)
    } else if usage.contains(BufferUsage::UNIFORM) {
        Some(ResourceState::UniformRead)
    } else if usage.contains(BufferUsage::STORAGE) {
        Some(ResourceState::ShaderRead)
    } else {
        None
    }
}

fn default_post_upload_texture_state(usage: TextureUsage) -> ResourceState {
    if usage.contains(TextureUsage::SAMPLED) {
        ResourceState::ShaderRead
    } else if usage.contains(TextureUsage::STORAGE) {
        ResourceState::ShaderReadWrite
    } else if usage.contains(TextureUsage::RENDER_TARGET) {
        ResourceState::ColorAttachmentWrite
    } else {
        ResourceState::ShaderRead
    }
}

#[allow(clippy::too_many_arguments)]
fn record_mipmap_generation_commands(
    encoder: &mut CommandEncoder,
    texture: TextureId,
    width: u32,
    height: u32,
    mip_levels: u32,
    array_layers: u32,
    mip0_state: ResourceState,
    final_state: ResourceState,
) {
    let layers = array_layers.max(1);
    if mip_levels <= 1 {
        if mip0_state != final_state {
            encoder.pipeline_barriers(&BarrierBatch {
                buffers: Vec::new(),
                textures: vec![TextureBarrier::whole(texture, mip0_state, final_state)],
            });
        }
        return;
    }

    let mut mip_w = width.max(1);
    let mut mip_h = height.max(1);
    for mip in 0..(mip_levels - 1) {
        let src_before = if mip == 0 {
            mip0_state
        } else {
            ResourceState::CopyDst
        };
        encoder.pipeline_barriers(&BarrierBatch {
            buffers: Vec::new(),
            textures: vec![
                TextureBarrier::subresource(
                    texture,
                    src_before,
                    ResourceState::CopySrc,
                    TextureSubresourceRange::single_mip(mip, layers),
                ),
                TextureBarrier::subresource(
                    texture,
                    ResourceState::Undefined,
                    ResourceState::CopyDst,
                    TextureSubresourceRange::single_mip(mip + 1, layers),
                ),
            ],
        });
        {
            let mut xfer = encoder.begin_transfer_pass();
            xfer.blit_texture(
                texture,
                texture,
                TextureBlitRegion::mip_downsample_2d(mip, mip_w, mip_h, layers),
                FilterMode::Linear,
            );
        }
        mip_w = (mip_w / 2).max(1);
        mip_h = (mip_h / 2).max(1);
    }

    encoder.pipeline_barriers(&BarrierBatch {
        buffers: Vec::new(),
        textures: vec![
            TextureBarrier::subresource(
                texture,
                ResourceState::CopySrc,
                final_state,
                TextureSubresourceRange::mip_range(0, mip_levels - 1, layers),
            ),
            TextureBarrier::subresource(
                texture,
                ResourceState::CopyDst,
                final_state,
                TextureSubresourceRange::single_mip(mip_levels - 1, layers),
            ),
        ],
    });
}

/// High-level Engine Graphics runtime owning the selected RHI `Device`, `Instance`,
/// frame timeline, ring-buffered `frames_in_flight` transient reclamation slots,
/// deferred persistent resource retirements, and an optional shared Cerberus `TaskPool`
/// + reusable `TaskGraph` for parallel `RenderGraph` pass recording.
pub struct GraphicsEngine {
    // Field drop order matters: `device` MUST drop before `instance` so `VkDevice`
    // and swapchains are destroyed prior to `VkSurfaceKHR` and `VkInstance`.
    device: Device,
    instance: Instance,
    frame_fence: FenceId,
    frame_number: u64,
    frames_in_flight: usize,
    frame_slots: Vec<FrameSlot>,
    transient_pool: TransientResourcePool,
    pending_retirements: Vec<(u64, RetiredResource)>,
    task_pool: Option<TaskPool>,
    render_task_graph: TaskGraph,
    next_external_wait: Option<(FenceId, u64)>,
    next_external_signal: Option<(FenceId, u64)>,
}

impl GraphicsEngine {
    /// Initializes an offscreen / headless `GraphicsEngine` without a presentation surface.
    pub fn new(config: GraphicsConfig) -> RhiResult<Self> {
        let instance_desc = InstanceDesc {
            application_name: config.application_name,
            enable_validation: config.enable_validation,
            surface_display: None,
        };
        let instance = Instance::with_preference(config.backend_preference, &instance_desc)?;
        let adapters = instance.enumerate_adapters()?;

        let best = config
            .preferred_adapter_luid
            .and_then(|luid| adapters.iter().find(|a| a.luid == Some(luid)))
            .or_else(|| select_best_adapter(&adapters))
            .ok_or_else(|| RhiError::NoSuitableAdapter {
                detail: format!(
                    "{} initialized, but 0 physical GPU adapters were enumerated",
                    instance.backend()
                ),
            })?;

        let mut device = instance.create_device(&DeviceDesc {
            adapter_index: best.adapter_index,
            label: Some("replicant_primary_device".to_string()),
            compatible_surface: None,
            bindless_heap: config.bindless_heap,
        })?;
        let frame_fence = device.create_timeline_fence(0)?;

        let frames_in_flight = config.frames_in_flight.max(1);
        let frame_slots = (0..frames_in_flight).map(|_| FrameSlot::new()).collect();

        Ok(Self {
            device,
            instance,
            frame_fence,
            frame_number: 0,
            frames_in_flight,
            frame_slots,
            transient_pool: TransientResourcePool::default(),
            pending_retirements: Vec::new(),
            task_pool: None,
            render_task_graph: TaskGraph::with_name("render_graph"),
            next_external_wait: None,
            next_external_signal: None,
        })
    }

    /// Initializes `GraphicsEngine` configured for presentation onto `surface_target`
    /// and creates the primary `ViewportSurface` swapchain.
    pub fn new_with_surface<T>(
        config: GraphicsConfig,
        surface_target: &T,
        width: u32,
        height: u32,
    ) -> RhiResult<(Self, ViewportSurface)>
    where
        T: HasDisplayHandle + HasWindowHandle,
    {
        let raw_display = surface_target
            .display_handle()
            .map_err(|err| RhiError::NoSuitableAdapter {
                detail: format!("failed to extract RawDisplayHandle: {err}"),
            })?
            .as_raw();

        let instance_desc = InstanceDesc {
            application_name: config.application_name,
            enable_validation: config.enable_validation,
            surface_display: Some(raw_display),
        };
        let mut instance = Instance::with_preference(config.backend_preference, &instance_desc)?;
        let surface_id = instance.create_surface(surface_target)?;

        let adapters = instance.enumerate_adapters()?;
        let best = config
            .preferred_adapter_luid
            .and_then(|luid| adapters.iter().find(|a| a.luid == Some(luid)))
            .or_else(|| select_best_adapter(&adapters))
            .ok_or_else(|| RhiError::NoSuitableAdapter {
                detail: format!(
                    "{} initialized, but 0 physical GPU adapters were enumerated",
                    instance.backend()
                ),
            })?;

        let mut device = instance.create_device(&DeviceDesc {
            adapter_index: best.adapter_index,
            label: Some("replicant_primary_device".to_string()),
            compatible_surface: Some(surface_id),
            bindless_heap: config.bindless_heap,
        })?;
        let frame_fence = device.create_timeline_fence(0)?;

        let swapchain_desc = SwapchainDesc {
            width,
            height,
            preferred_format: TextureFormat::Bgra8UnormSrgb,
            present_mode: config.present_mode,
            desired_image_count: (config.frames_in_flight as u32 + 1).max(2),
        };
        let swapchain_id = device.create_swapchain(&instance, surface_id, &swapchain_desc)?;

        let frames_in_flight = config.frames_in_flight.max(1);
        let frame_slots = (0..frames_in_flight).map(|_| FrameSlot::new()).collect();

        let engine = Self {
            device,
            instance,
            frame_fence,
            frame_number: 0,
            frames_in_flight,
            frame_slots,
            transient_pool: TransientResourcePool::default(),
            pending_retirements: Vec::new(),
            task_pool: None,
            render_task_graph: TaskGraph::with_name("render_graph"),
            next_external_wait: None,
            next_external_signal: None,
        };
        let viewport = ViewportSurface {
            surface_id,
            swapchain_id,
            desc: swapchain_desc,
            needs_reconfigure: false,
        };
        Ok((engine, viewport))
    }

    /// Creates an additional `ViewportSurface` for multi-window rendering on the same GPU device.
    pub fn create_viewport_surface<T>(
        &mut self,
        surface_target: &T,
        width: u32,
        height: u32,
        present_mode: PresentMode,
    ) -> RhiResult<ViewportSurface>
    where
        T: HasDisplayHandle + HasWindowHandle,
    {
        let surface_id = self.instance.create_surface(surface_target)?;
        let desc = SwapchainDesc {
            width,
            height,
            preferred_format: TextureFormat::Bgra8UnormSrgb,
            present_mode,
            desired_image_count: (self.frames_in_flight as u32 + 1).max(2),
        };
        let swapchain_id = self
            .device
            .create_swapchain(&self.instance, surface_id, &desc)?;
        Ok(ViewportSurface {
            surface_id,
            swapchain_id,
            desc,
            needs_reconfigure: false,
        })
    }

    /// Notifies `GraphicsEngine` that the window backing `viewport` changed physical pixel size.
    pub fn resize_viewport(&mut self, viewport: &mut ViewportSurface, width: u32, height: u32) {
        if viewport.desc.width != width || viewport.desc.height != height {
            viewport.desc.width = width;
            viewport.desc.height = height;
            viewport.needs_reconfigure = true;
        }
    }

    /// Waits for idle queues, releases all in-flight transient allocations, and destroys
    /// the swapchain and surface owned by `viewport` (must be called BEFORE destroying the OS window).
    pub fn destroy_viewport_surface(&mut self, viewport: ViewportSurface) -> RhiResult<()> {
        self.device.wait_idle()?;
        self.release_all_frame_slots()?;
        self.device.destroy_swapchain(viewport.swapchain_id)?;
        self.instance.destroy_surface(viewport.surface_id)?;
        Ok(())
    }

    /// Attaches a shared Cerberus [`TaskPool`] for parallel multi-pass `RenderGraph` recording.
    #[must_use]
    pub fn with_task_pool(mut self, pool: TaskPool) -> Self {
        self.task_pool = Some(pool);
        self
    }

    /// Attaches or replaces the shared Cerberus [`TaskPool`] used for parallel `RenderGraph` recording.
    pub fn set_task_pool(&mut self, pool: TaskPool) {
        self.task_pool = Some(pool);
    }

    /// Returns the attached [`TaskPool`], if any.
    #[inline]
    pub fn task_pool(&self) -> Option<&TaskPool> {
        self.task_pool.as_ref()
    }

    pub fn active_backend(&self) -> Backend {
        self.device.backend()
    }

    pub fn active_slang_target(&self) -> SlangTarget {
        self.device.backend().slang_target()
    }

    pub fn adapter_info(&self) -> &AdapterInfo {
        self.device.adapter_info()
    }

    /// Returns the OS-level LUID of the active GPU adapter (Windows DXGI `LUID`), if available.
    #[inline]
    pub fn adapter_luid(&self) -> Option<[u8; 8]> {
        self.device.adapter_info().luid
    }

    /// Returns `true` if the active RHI device can import Windows DXGI/D3D11 shared NT handles.
    #[inline]
    pub fn supports_external_memory_win32(&self) -> bool {
        self.device.supports_external_memory_win32()
    }

    /// Returns `true` if the active RHI device can import Windows DXGI/D3D11.4/D3D12 shared
    /// timeline fences for GPU-to-GPU cross-API synchronization.
    #[inline]
    pub fn supports_external_semaphore_win32(&self) -> bool {
        self.device.supports_external_semaphore_win32()
    }

    /// Imports an externally allocated GPU timeline fence (e.g., a Windows D3D11.4 `ID3D11Fence`)
    /// into the active device.
    pub fn import_shared_timeline_fence(
        &mut self,
        initial_value: u64,
        handle: ExternalSemaphoreHandle,
    ) -> RhiResult<FenceId> {
        self.device
            .import_shared_timeline_fence(initial_value, handle)
    }

    /// Destroys a previously created or imported timeline fence.
    pub fn destroy_fence(&mut self, fence: FenceId) -> RhiResult<()> {
        self.device.destroy_fence(fence)
    }

    /// Queues an optional external GPU-to-GPU timeline fence wait/signal pair to be attached to
    /// the next [`Self::execute_frame`] submission.
    pub fn queue_next_frame_external_sync(
        &mut self,
        wait: Option<(FenceId, u64)>,
        signal: Option<(FenceId, u64)>,
    ) {
        self.next_external_wait = wait;
        self.next_external_signal = signal;
    }

    pub fn bindless_capacities(&self) -> BindlessHeapConfig {
        self.device.bindless_capacities()
    }

    pub fn frames_in_flight(&self) -> usize {
        self.frames_in_flight
    }

    pub fn completed_frame(&self) -> RhiResult<u64> {
        self.device.fence_value(self.frame_fence)
    }

    /// Returns telemetry counters for the cross-frame `RenderGraph` transient resource pool.
    #[inline]
    #[must_use]
    pub fn transient_pool_stats(&self) -> TransientPoolStats {
        self.transient_pool.stats()
    }

    // -------------------------------------------------------------------------
    // Persistent GPU resource creation, upload, and lifecycle management
    // -------------------------------------------------------------------------

    /// Allocates a persistent GPU buffer on the active device.
    pub fn create_buffer(&mut self, desc: BufferDesc) -> RhiResult<BufferId> {
        self.device.create_buffer(desc)
    }

    /// Writes CPU bytes directly into a host-visible buffer
    /// (`MemoryLocation::CpuToGpu` or `MemoryLocation::GpuToCpu`).
    pub fn write_buffer(&mut self, id: BufferId, offset: u64, data: &[u8]) -> RhiResult<()> {
        self.device.write_buffer(id, offset, data)
    }

    /// Reads CPU bytes directly from a host-visible buffer
    /// (`MemoryLocation::GpuToCpu` or `MemoryLocation::CpuToGpu`).
    ///
    /// Caller must ensure any GPU writes to the buffer have completed (e.g. via
    /// [`Self::completed_frame`] or [`Self::wait_idle`]).
    pub fn read_buffer(&self, id: BufferId, offset: u64, dst: &mut [u8]) -> RhiResult<()> {
        self.device.read_buffer(id, offset, dst)
    }

    /// Creates a persistent GPU buffer initialized with `data`.
    ///
    /// - For `MemoryLocation::CpuToGpu` and `MemoryLocation::GpuToCpu`, allocates the buffer
    ///   and writes `data` directly via [`Self::write_buffer`].
    /// - For `MemoryLocation::GpuOnly`, automatically adds [`BufferUsage::COPY_DST`], uploads
    ///   `data` through a temporary `CpuToGpu | COPY_SRC` staging buffer, submits a transfer
    ///   copy and post-copy barrier, and retires the staging buffer once the GPU transfer completes.
    pub fn create_buffer_with_data(
        &mut self,
        label: Option<String>,
        usage: BufferUsage,
        memory: MemoryLocation,
        data: &[u8],
    ) -> RhiResult<BufferId> {
        let size_bytes = data.len() as u64;
        match memory {
            MemoryLocation::CpuToGpu | MemoryLocation::GpuToCpu => {
                let id = self.device.create_buffer(BufferDesc {
                    label,
                    size_bytes,
                    usage,
                    memory,
                })?;
                if let Err(err) = self.device.write_buffer(id, 0, data) {
                    let _ = self.device.destroy_buffer(id);
                    return Err(err);
                }
                Ok(id)
            }
            MemoryLocation::GpuOnly => {
                let dst = self.device.create_buffer(BufferDesc {
                    label: label.clone(),
                    size_bytes,
                    usage: usage | BufferUsage::COPY_DST,
                    memory: MemoryLocation::GpuOnly,
                })?;

                let staging = match self.device.create_buffer(BufferDesc {
                    label: label.map(|l| format!("{l}_staging")),
                    size_bytes,
                    usage: BufferUsage::COPY_SRC,
                    memory: MemoryLocation::CpuToGpu,
                }) {
                    Ok(id) => id,
                    Err(err) => {
                        let _ = self.device.destroy_buffer(dst);
                        return Err(err);
                    }
                };

                if let Err(err) = self.device.write_buffer(staging, 0, data) {
                    let _ = self.device.destroy_buffer(staging);
                    let _ = self.device.destroy_buffer(dst);
                    return Err(err);
                }

                let mut encoder = CommandEncoder::new(self.device.backend());
                {
                    let mut xfer = encoder.begin_transfer_pass();
                    xfer.copy_buffer(staging, dst, 0, 0, size_bytes);
                }
                if let Some(after) = default_post_upload_buffer_state(usage) {
                    let mut barriers = BarrierBatch::default();
                    barriers.buffers.push(BufferBarrier {
                        buffer: dst,
                        before: ResourceState::CopyDst,
                        after,
                    });
                    encoder.pipeline_barriers(&barriers);
                }
                let cmd_buffer = encoder.finish();

                let upload_frame = self.frame_number + 1;
                if let Err(err) = self
                    .device
                    .submit(&[cmd_buffer], Some((self.frame_fence, upload_frame)))
                {
                    let _ = self.device.destroy_buffer(staging);
                    let _ = self.device.destroy_buffer(dst);
                    return Err(err);
                }
                self.frame_number = upload_frame;
                self.retire_buffer(staging)?;
                Ok(dst)
            }
        }
    }

    /// Immediately destroys a buffer on the active device.
    ///
    /// Callers must ensure no in-flight GPU work references `id` (e.g., via [`Self::wait_idle`]).
    /// Prefer [`Self::retire_buffer`] during active rendering.
    pub fn destroy_buffer(&mut self, id: BufferId) -> RhiResult<()> {
        self.device.destroy_buffer(id)
    }

    /// Allocates a persistent GPU texture on the active device.
    pub fn create_texture(&mut self, desc: TextureDesc) -> RhiResult<TextureId> {
        self.device.create_texture(desc)
    }

    /// Imports an externally allocated GPU texture (e.g., a Windows D3D11 `SHARED_NTHANDLE`
    /// texture) into the active device for zero-copy rendering.
    pub fn import_shared_texture(
        &mut self,
        desc: TextureDesc,
        handle: ExternalTextureHandle,
    ) -> RhiResult<TextureId> {
        self.device.import_shared_texture(desc, handle)
    }

    /// Allocates a persistent GPU texture, uploads `mip0_data` via a temporary staging buffer,
    /// optionally generates the full mipmap chain via `TransferEncoder::blit_texture`, and
    /// transitions all mips into their default shader-ready state.
    pub fn create_texture_with_data(
        &mut self,
        mut desc: TextureDesc,
        mip0_data: &[u8],
        generate_mipmaps: bool,
    ) -> RhiResult<TextureId> {
        let mip_levels = desc.mip_levels.max(1);
        let array_layers = desc.depth_or_array_layers.max(1);
        desc.mip_levels = mip_levels;
        desc.depth_or_array_layers = array_layers;

        let expected_bytes = u64::from(desc.width)
            .checked_mul(u64::from(desc.height))
            .and_then(|v| v.checked_mul(u64::from(array_layers)))
            .and_then(|v| v.checked_mul(u64::from(desc.format.bytes_per_pixel())))
            .ok_or_else(|| RhiError::ApiError {
                backend: self.device.backend(),
                message: "create_texture_with_data mip0 byte size overflow".to_string(),
            })?;

        if mip0_data.len() as u64 != expected_bytes {
            return Err(RhiError::ApiError {
                backend: self.device.backend(),
                message: format!(
                    "create_texture_with_data expected {} bytes for {}x{}x{} ({:?}), got {} bytes",
                    expected_bytes,
                    desc.width,
                    desc.height,
                    array_layers,
                    desc.format,
                    mip0_data.len()
                ),
            });
        }

        let needs_blit_mips = generate_mipmaps && mip_levels > 1;
        desc.usage = desc.usage | TextureUsage::COPY_DST;
        if needs_blit_mips {
            desc.usage = desc.usage | TextureUsage::COPY_SRC;
        }

        let final_state = default_post_upload_texture_state(desc.usage);
        let width = desc.width;
        let height = desc.height;
        let staging_label = desc.label.as_ref().map(|l| format!("{l}_staging"));

        let dst = self.device.create_texture(desc)?;
        let staging = match self.device.create_buffer(BufferDesc {
            label: staging_label,
            size_bytes: expected_bytes,
            usage: BufferUsage::COPY_SRC,
            memory: MemoryLocation::CpuToGpu,
        }) {
            Ok(id) => id,
            Err(err) => {
                let _ = self.device.destroy_texture(dst);
                return Err(err);
            }
        };

        if let Err(err) = self.device.write_buffer(staging, 0, mip0_data) {
            let _ = self.device.destroy_buffer(staging);
            let _ = self.device.destroy_texture(dst);
            return Err(err);
        }

        let mut encoder = CommandEncoder::new(self.device.backend());
        let pre_copy_barrier = if needs_blit_mips {
            TextureBarrier::subresource(
                dst,
                ResourceState::Undefined,
                ResourceState::CopyDst,
                TextureSubresourceRange::single_mip(0, array_layers),
            )
        } else {
            TextureBarrier::whole(dst, ResourceState::Undefined, ResourceState::CopyDst)
        };
        encoder.pipeline_barriers(&BarrierBatch {
            buffers: Vec::new(),
            textures: vec![pre_copy_barrier],
        });
        {
            let mut xfer = encoder.begin_transfer_pass();
            xfer.copy_buffer_to_texture(
                staging,
                dst,
                BufferTextureCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: array_layers,
                    texture_offset: [0, 0, 0],
                    texture_extent: [width, height, 1],
                },
            );
        }

        if needs_blit_mips {
            record_mipmap_generation_commands(
                &mut encoder,
                dst,
                width,
                height,
                mip_levels,
                array_layers,
                ResourceState::CopyDst,
                final_state,
            );
        } else {
            encoder.pipeline_barriers(&BarrierBatch {
                buffers: Vec::new(),
                textures: vec![TextureBarrier::whole(dst, ResourceState::CopyDst, final_state)],
            });
        }

        let upload_frame = self.frame_number + 1;
        if let Err(err) = self
            .device
            .submit(&[encoder.finish()], Some((self.frame_fence, upload_frame)))
        {
            let _ = self.device.destroy_buffer(staging);
            let _ = self.device.destroy_texture(dst);
            return Err(err);
        }
        self.frame_number = upload_frame;
        self.retire_buffer(staging)?;
        Ok(dst)
    }

    /// Returns the active GPU adapter's hardware texture compression capabilities (BCn / ASTC / ETC2).
    #[inline]
    #[must_use]
    pub fn texture_compression_caps(&self) -> TextureCompressionCaps {
        self.device.adapter_info().texture_compression
    }

    /// Transfers the global bindless sampled-texture descriptor slot from `old_texture` to
    /// `new_texture` in place (for zero-churn texture hot-reloading).
    pub fn rebind_texture_bindless_slot(
        &mut self,
        old_texture: TextureId,
        new_texture: TextureId,
    ) -> RhiResult<BindlessTextureIndex> {
        self.device
            .rebind_texture_bindless_slot(old_texture, new_texture)
    }

    /// Allocates a persistent GPU texture (uncompressed or BCn/ASTC block-compressed) and uploads
    /// pre-generated mip levels / array layers via a single staging buffer, without GPU blitting.
    pub fn create_texture_with_mips(
        &mut self,
        mut desc: TextureDesc,
        subresources: &[TextureSubresourceData<'_>],
    ) -> RhiResult<TextureId> {
        if subresources.is_empty() {
            return Err(RhiError::ApiError {
                backend: self.device.backend(),
                message: "create_texture_with_mips requires at least one subresource".to_string(),
            });
        }

        let caps = self.device.adapter_info().texture_compression;
        if !desc.format.is_supported_by(caps) {
            return Err(RhiError::ApiError {
                backend: self.device.backend(),
                message: format!(
                    "adapter '{}' does not support compressed format {:?} (bc={}, astc_ldr={})",
                    self.device.adapter_info().name,
                    desc.format,
                    caps.bc,
                    caps.astc_ldr
                ),
            });
        }

        let mip_levels = desc.mip_levels.max(1);
        let array_layers = desc.depth_or_array_layers.max(1);
        desc.mip_levels = mip_levels;
        desc.depth_or_array_layers = array_layers;
        desc.usage = desc.usage | TextureUsage::COPY_DST;

        let final_state = default_post_upload_texture_state(desc.usage);
        let width = desc.width;
        let height = desc.height;
        let format = desc.format;

        // Compute 16-byte aligned staging offsets (valid for all uncompressed + 8/16-byte block formats).
        let mut total_bytes: u64 = 0;
        let mut planned_copies = Vec::with_capacity(subresources.len());
        for sub in subresources {
            if sub.mip_level >= mip_levels {
                return Err(RhiError::ApiError {
                    backend: self.device.backend(),
                    message: format!(
                        "subresource mip_level {} out of range (mip_levels={})",
                        sub.mip_level, mip_levels
                    ),
                });
            }
            if sub.array_layer >= array_layers {
                return Err(RhiError::ApiError {
                    backend: self.device.backend(),
                    message: format!(
                        "subresource array_layer {} out of range (array_layers={})",
                        sub.array_layer, array_layers
                    ),
                });
            }
            let (mip_w, mip_h) = TextureFormat::mip_dimensions(width, height, sub.mip_level);
            let expected = format.mip_byte_size(mip_w, mip_h).ok_or_else(|| {
                RhiError::ApiError {
                    backend: self.device.backend(),
                    message: "create_texture_with_mips subresource byte size overflow".to_string(),
                }
            })?;
            if sub.data.len() as u64 != expected {
                return Err(RhiError::ApiError {
                    backend: self.device.backend(),
                    message: format!(
                        "subresource (mip={}, layer={}) expected {} bytes for {}x{} ({:?}), got {}",
                        sub.mip_level,
                        sub.array_layer,
                        expected,
                        mip_w,
                        mip_h,
                        format,
                        sub.data.len()
                    ),
                });
            }

            let aligned_offset = (total_bytes + 15) & !15;
            total_bytes = aligned_offset
                .checked_add(expected)
                .ok_or_else(|| RhiError::ApiError {
                    backend: self.device.backend(),
                    message: "create_texture_with_mips staging buffer size overflow".to_string(),
                })?;

            planned_copies.push((
                aligned_offset,
                BufferTextureCopy {
                    buffer_offset: aligned_offset,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    mip_level: sub.mip_level,
                    base_array_layer: sub.array_layer,
                    layer_count: 1,
                    texture_offset: [0, 0, 0],
                    texture_extent: [mip_w, mip_h, 1],
                },
                sub.data,
            ));
        }

        let staging_label = desc.label.as_ref().map(|l| format!("{l}_mips_staging"));
        let dst = self.device.create_texture(desc)?;
        let staging = match self.device.create_buffer(BufferDesc {
            label: staging_label,
            size_bytes: total_bytes.max(16),
            usage: BufferUsage::COPY_SRC,
            memory: MemoryLocation::CpuToGpu,
        }) {
            Ok(id) => id,
            Err(err) => {
                let _ = self.device.destroy_texture(dst);
                return Err(err);
            }
        };

        for (offset, _, bytes) in &planned_copies {
            if let Err(err) = self.device.write_buffer(staging, *offset, bytes) {
                let _ = self.device.destroy_buffer(staging);
                let _ = self.device.destroy_texture(dst);
                return Err(err);
            }
        }

        let mut encoder = CommandEncoder::new(self.device.backend());
        encoder.pipeline_barriers(&BarrierBatch {
            buffers: Vec::new(),
            textures: vec![TextureBarrier::whole(
                dst,
                ResourceState::Undefined,
                ResourceState::CopyDst,
            )],
        });
        {
            let mut xfer = encoder.begin_transfer_pass();
            for (_, copy, _) in &planned_copies {
                xfer.copy_buffer_to_texture(staging, dst, *copy);
            }
        }
        encoder.pipeline_barriers(&BarrierBatch {
            buffers: Vec::new(),
            textures: vec![TextureBarrier::whole(dst, ResourceState::CopyDst, final_state)],
        });

        let upload_frame = self.frame_number + 1;
        if let Err(err) = self
            .device
            .submit(&[encoder.finish()], Some((self.frame_fence, upload_frame)))
        {
            let _ = self.device.destroy_buffer(staging);
            let _ = self.device.destroy_texture(dst);
            return Err(err);
        }
        self.frame_number = upload_frame;
        self.retire_buffer(staging)?;
        Ok(dst)
    }

    /// Uploads raw texel bytes into a specific mip/layer/offset region of an existing texture.
    pub fn upload_texture_region(
        &mut self,
        texture: TextureId,
        mut region: BufferTextureCopy,
        data: &[u8],
        before: ResourceState,
        after: ResourceState,
    ) -> RhiResult<()> {
        if data.is_empty() {
            return Err(RhiError::ApiError {
                backend: self.device.backend(),
                message: "upload_texture_region data must be non-empty".to_string(),
            });
        }

        let staging = self.device.create_buffer(BufferDesc {
            label: Some("texture_region_upload_staging".to_string()),
            size_bytes: data.len() as u64,
            usage: BufferUsage::COPY_SRC,
            memory: MemoryLocation::CpuToGpu,
        })?;

        if let Err(err) = self.device.write_buffer(staging, 0, data) {
            let _ = self.device.destroy_buffer(staging);
            return Err(err);
        }

        region.buffer_offset = 0;
        let subrange = TextureSubresourceRange {
            base_mip_level: region.mip_level,
            mip_level_count: 1,
            base_array_layer: region.base_array_layer,
            array_layer_count: region.layer_count,
        };

        let mut encoder = CommandEncoder::new(self.device.backend());
        encoder.pipeline_barriers(&BarrierBatch {
            buffers: Vec::new(),
            textures: vec![TextureBarrier::subresource(
                texture,
                before,
                ResourceState::CopyDst,
                subrange,
            )],
        });
        {
            let mut xfer = encoder.begin_transfer_pass();
            xfer.copy_buffer_to_texture(staging, texture, region);
        }
        encoder.pipeline_barriers(&BarrierBatch {
            buffers: Vec::new(),
            textures: vec![TextureBarrier::subresource(
                texture,
                ResourceState::CopyDst,
                after,
                subrange,
            )],
        });

        let upload_frame = self.frame_number + 1;
        if let Err(err) = self
            .device
            .submit(&[encoder.finish()], Some((self.frame_fence, upload_frame)))
        {
            let _ = self.device.destroy_buffer(staging);
            return Err(err);
        }
        self.frame_number = upload_frame;
        self.retire_buffer(staging)?;
        Ok(())
    }

    /// Generates mip levels `1..mip_levels` on an existing texture via GPU linear blits
    /// from mip 0 and transitions all mip levels into `final_state`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_mipmaps(
        &mut self,
        texture: TextureId,
        width: u32,
        height: u32,
        mip_levels: u32,
        array_layers: u32,
        mip0_state: ResourceState,
        final_state: ResourceState,
    ) -> RhiResult<()> {
        let mut encoder = CommandEncoder::new(self.device.backend());
        record_mipmap_generation_commands(
            &mut encoder,
            texture,
            width,
            height,
            mip_levels,
            array_layers,
            mip0_state,
            final_state,
        );
        let cmd_buf = encoder.finish();
        if cmd_buf.recorded_commands().is_empty() {
            return Ok(());
        }

        let gen_frame = self.frame_number + 1;
        self.device
            .submit(&[cmd_buf], Some((self.frame_fence, gen_frame)))?;
        self.frame_number = gen_frame;
        Ok(())
    }

    /// Immediately destroys a texture on the active device.
    ///
    /// Callers must ensure no in-flight GPU work references `id` (e.g., via [`Self::wait_idle`]).
    /// Prefer [`Self::retire_texture`] during active rendering.
    pub fn destroy_texture(&mut self, id: TextureId) -> RhiResult<()> {
        self.device.destroy_texture(id)
    }

    /// Creates a persistent GPU sampler and registers it in the global bindless sampler heap.
    pub fn create_sampler(&mut self, desc: &SamplerDesc) -> RhiResult<SamplerId> {
        self.device.create_sampler(desc)
    }

    /// Immediately destroys a sampler on the active device.
    ///
    /// Prefer [`Self::retire_sampler`] during active rendering.
    pub fn destroy_sampler(&mut self, id: SamplerId) -> RhiResult<()> {
        self.device.destroy_sampler(id)
    }

    /// Returns the bindless sampled-texture index for `id`, or `Ok(None)` if not `SAMPLED`.
    pub fn texture_bindless_index(&self, id: TextureId) -> RhiResult<Option<BindlessTextureIndex>> {
        self.device.texture_bindless_index(id)
    }

    /// Returns the bindless storage-texture index for `id`, or `Ok(None)` if not `STORAGE`.
    pub fn texture_storage_index(
        &self,
        id: TextureId,
    ) -> RhiResult<Option<BindlessStorageTextureIndex>> {
        self.device.texture_storage_index(id)
    }

    /// Returns the bindless sampler index for `id`.
    pub fn sampler_bindless_index(&self, id: SamplerId) -> RhiResult<BindlessSamplerIndex> {
        self.device.sampler_bindless_index(id)
    }

    /// Returns the bindless storage-buffer index for `id`, or `Ok(None)` if not `STORAGE`.
    pub fn buffer_storage_index(
        &self,
        id: BufferId,
    ) -> RhiResult<Option<BindlessStorageBufferIndex>> {
        self.device.buffer_storage_index(id)
    }

    /// Returns the bindless read-write storage-buffer index (`binding 4`) for `id`, or `Ok(None)` if not `STORAGE`.
    pub fn buffer_rw_storage_index(
        &self,
        id: BufferId,
    ) -> RhiResult<Option<BindlessRwStorageBufferIndex>> {
        self.device.buffer_rw_storage_index(id)
    }

    /// Returns the bindless sampled cubemap index (`binding 5`) for `id`, or `Ok(None)` if not a sampled cubemap.
    pub fn texture_cubemap_index(
        &self,
        id: TextureId,
    ) -> RhiResult<Option<BindlessCubemapIndex>> {
        self.device.texture_cubemap_index(id)
    }

    /// Returns the bindless 2D-array storage-texture index (`binding 6`) for `mip_level` of a storage cubemap.
    pub fn texture_storage_array_mip_index(
        &self,
        id: TextureId,
        mip_level: u32,
    ) -> RhiResult<Option<BindlessStorageTextureArrayIndex>> {
        self.device.texture_storage_array_mip_index(id, mip_level)
    }

    /// Creates a native shader module from a multi-target [`SlangShaderPackage`].
    pub fn create_shader_module(
        &mut self,
        package: &SlangShaderPackage,
    ) -> RhiResult<ShaderModuleId> {
        self.device.create_shader_module(package)
    }

    /// Instantiates a [`ShaderAsset`] for the currently active graphics backend.
    pub fn create_shader_asset(&mut self, asset: &ShaderAsset) -> RhiResult<ShaderModuleId> {
        asset.instantiate_on_device(&mut self.device)
    }

    /// Immediately destroys a shader module on the active device.
    ///
    /// Callers must ensure no in-flight GPU work references `id` (e.g., via [`Self::wait_idle`]).
    /// Prefer [`Self::retire_shader_module`] during active rendering.
    pub fn destroy_shader_module(&mut self, id: ShaderModuleId) -> RhiResult<()> {
        self.device.destroy_shader_module(id)
    }

    /// Creates a graphics pipeline state object (PSO) on the active device.
    pub fn create_graphics_pipeline(
        &mut self,
        desc: &GraphicsPipelineDesc,
    ) -> RhiResult<PipelineId> {
        self.device.create_graphics_pipeline(desc)
    }

    /// Immediately destroys a graphics pipeline on the active device.
    ///
    /// Callers must ensure no in-flight GPU work references `id` (e.g., via [`Self::wait_idle`]).
    /// Prefer [`Self::retire_graphics_pipeline`] during active rendering.
    pub fn destroy_graphics_pipeline(&mut self, id: PipelineId) -> RhiResult<()> {
        self.device.destroy_graphics_pipeline(id)
    }

    /// Creates a compute pipeline state object (PSO) on the active device.
    pub fn create_compute_pipeline(&mut self, desc: &ComputePipelineDesc) -> RhiResult<PipelineId> {
        self.device.create_compute_pipeline(desc)
    }

    /// Immediately destroys a compute pipeline on the active device.
    ///
    /// Callers must ensure no in-flight GPU work references `id` (e.g., via [`Self::wait_idle`]).
    /// Prefer [`Self::retire_compute_pipeline`] during active rendering.
    pub fn destroy_compute_pipeline(&mut self, id: PipelineId) -> RhiResult<()> {
        self.device.destroy_compute_pipeline(id)
    }

    /// Retires a buffer for destruction once all currently submitted GPU frames complete.
    /// If no frames are currently in flight, destroys the buffer immediately.
    pub fn retire_buffer(&mut self, id: BufferId) -> RhiResult<()> {
        self.retire_resource(RetiredResource::Buffer(id))
    }

    /// Retires a texture for destruction once all currently submitted GPU frames complete.
    /// If no frames are currently in flight, destroys the texture immediately.
    pub fn retire_texture(&mut self, id: TextureId) -> RhiResult<()> {
        self.retire_resource(RetiredResource::Texture(id))
    }

    /// Retires a sampler for destruction once all currently submitted GPU frames complete.
    /// If no frames are currently in flight, destroys the sampler immediately.
    pub fn retire_sampler(&mut self, id: SamplerId) -> RhiResult<()> {
        self.retire_resource(RetiredResource::Sampler(id))
    }

    /// Retires a shader module for destruction once all currently submitted GPU frames complete.
    /// If no frames are currently in flight, destroys the shader module immediately.
    pub fn retire_shader_module(&mut self, id: ShaderModuleId) -> RhiResult<()> {
        self.retire_resource(RetiredResource::ShaderModule(id))
    }

    /// Retires a graphics pipeline for destruction once all currently submitted GPU frames complete.
    /// If no frames are currently in flight, destroys the pipeline immediately.
    pub fn retire_graphics_pipeline(&mut self, id: PipelineId) -> RhiResult<()> {
        self.retire_resource(RetiredResource::GraphicsPipeline(id))
    }

    /// Retires a compute pipeline for destruction once all currently submitted GPU frames complete.
    /// If no frames are currently in flight, destroys the pipeline immediately.
    pub fn retire_compute_pipeline(&mut self, id: PipelineId) -> RhiResult<()> {
        self.retire_resource(RetiredResource::ComputePipeline(id))
    }

    /// Returns the number of retired persistent resources waiting for GPU frame completion.
    #[inline]
    pub fn pending_retirement_count(&self) -> usize {
        self.pending_retirements.len()
    }

    fn retire_resource(&mut self, resource: RetiredResource) -> RhiResult<()> {
        let completed = self.device.fence_value(self.frame_fence)?;
        if completed >= self.frame_number {
            resource.destroy(&mut self.device)?;
        } else {
            self.pending_retirements.push((self.frame_number, resource));
        }
        Ok(())
    }

    fn reclaim_retired_resources(&mut self, completed_frame: u64) -> RhiResult<usize> {
        let mut reclaimed = 0usize;
        let mut idx = 0usize;
        while idx < self.pending_retirements.len() {
            if completed_frame >= self.pending_retirements[idx].0 {
                let (_, resource) = self.pending_retirements.swap_remove(idx);
                resource.destroy(&mut self.device)?;
                reclaimed += 1;
            } else {
                idx += 1;
            }
        }
        Ok(reclaimed)
    }

    /// Reclaims transient allocations from all `frames_in_flight` slots (and any retired
    /// persistent resources) whose GPU timeline fence has completed (`submitted_frame <= completed_frame`),
    /// signaling their [`ExternalGate`]s. Returns the number of reclaimed frame slots.
    pub fn reclaim_completed_frames(&mut self) -> RhiResult<usize> {
        let completed = self.device.fence_value(self.frame_fence)?;
        let mut reclaimed = 0usize;
        for slot in &mut self.frame_slots {
            if slot.submitted_frame > 0 && completed >= slot.submitted_frame {
                if let Some(transients) = slot.transients.take() {
                    transients.release_to_pool(&mut self.transient_pool, completed);
                }
                slot.submitted_frame = 0;
                slot.gate.signal();
                reclaimed += 1;
            }
        }
        self.reclaim_retired_resources(completed)?;
        self.transient_pool
            .evict_stale(&mut self.device, self.frame_number)?;
        Ok(reclaimed)
    }

    /// Returns how many `frames_in_flight` slots currently hold live transient allocations.
    #[inline]
    pub fn pending_transient_slot_count(&self) -> usize {
        self.frame_slots
            .iter()
            .filter(|s| s.transients.is_some())
            .count()
    }

    fn release_all_frame_slots(&mut self) -> RhiResult<()> {
        for slot in &mut self.frame_slots {
            if let Some(transients) = slot.transients.take() {
                transients.release(&mut self.device)?;
            }
            slot.submitted_frame = 0;
            slot.gate.signal();
        }
        self.transient_pool.clear(&mut self.device)?;
        for (_, resource) in self.pending_retirements.drain(..) {
            resource.destroy(&mut self.device)?;
        }
        Ok(())
    }

    fn prepare_slot_for_next_frame(&mut self) -> RhiResult<(usize, ExternalGate)> {
        self.reclaim_completed_frames()?;
        let slot_idx = (self.frame_number as usize) % self.frames_in_flight;
        let slot = &mut self.frame_slots[slot_idx];
        if slot.submitted_frame > 0 {
            let completed = self.device.fence_value(self.frame_fence)?;
            if completed >= slot.submitted_frame {
                if let Some(transients) = slot.transients.take() {
                    transients.release_to_pool(&mut self.transient_pool, completed);
                }
                slot.submitted_frame = 0;
                slot.gate.signal();
            }
        }
        Ok((slot_idx, slot.gate.clone()))
    }

    fn commit_slot(&mut self, slot_idx: usize, frame_number: u64, transients: TransientAllocations) -> RhiResult<()> {
        let completed = self.device.fence_value(self.frame_fence)?;
        let slot = &mut self.frame_slots[slot_idx];
        // Return any previous slot transients if the slot was still occupied after wait.
        if let Some(prev) = slot.transients.take() {
            prev.release_to_pool(&mut self.transient_pool, completed);
        }
        if completed >= frame_number {
            // Backend completed synchronously during `submit`; return to pool immediately and keep gate signaled.
            transients.release_to_pool(&mut self.transient_pool, frame_number);
            slot.submitted_frame = 0;
            slot.gate.signal();
        } else {
            slot.submitted_frame = frame_number;
            slot.transients = Some(transients);
            slot.gate.reset();
        }
        Ok(())
    }

    /// Executes an offscreen `RenderGraph` frame without swapchain presentation.
    pub fn execute_frame<F>(&mut self, build: F) -> RhiResult<u64>
    where
        F: FnOnce(&mut RenderGraph),
    {
        let (slot_idx, slot_gate) = self.prepare_slot_for_next_frame()?;

        let mut graph = RenderGraph::new();
        build(&mut graph);

        let compiled = graph.compile();
        self.frame_number += 1;
        let external_wait = self.next_external_wait.take();
        let external_signal = self.next_external_signal.take();
        let transients = if let Some(pool) = self.task_pool.as_ref()
            && compiled.pass_count() > 1
            && pool.thread_count() > 1
        {
            let (cmd_buffers, transients) = compiled.encode_parallel_with_gate_and_pool(
                &mut self.device,
                &mut self.transient_pool,
                pool,
                &mut self.render_task_graph,
                Some(&slot_gate),
            )?;
            self.device.submit_with_external_sync(
                &cmd_buffers,
                Some((self.frame_fence, self.frame_number)),
                external_wait,
                external_signal,
            )?;
            transients
        } else {
            let (cmd_buffer, transients) =
                compiled.encode_with_pool(&mut self.device, &mut self.transient_pool)?;
            self.device.submit_with_external_sync(
                &[cmd_buffer],
                Some((self.frame_fence, self.frame_number)),
                external_wait,
                external_signal,
            )?;
            transients
        };
        self.commit_slot(slot_idx, self.frame_number, transients)?;

        Ok(self.frame_number)
    }

    /// Acquires the next backbuffer of `viewport`, compiles and executes the `RenderGraph`
    /// (including automatic `Present` barrier synthesis), presents the swapchain, and handles
    /// resize/minimization recovery automatically.
    pub fn render_to_viewport<F>(
        &mut self,
        viewport: &mut ViewportSurface,
        build: F,
    ) -> RhiResult<SurfaceFrameStatus>
    where
        F: FnOnce(&mut RenderGraph, GraphTexture, (u32, u32)),
    {
        if viewport.desc.width == 0 || viewport.desc.height == 0 {
            return Ok(SurfaceFrameStatus::SkippedMinimized);
        }

        if viewport.needs_reconfigure {
            self.device.reconfigure_swapchain(
                &self.instance,
                viewport.swapchain_id,
                &viewport.desc,
            )?;
            viewport.needs_reconfigure = false;
        }

        let (slot_idx, slot_gate) = self.prepare_slot_for_next_frame()?;

        let acquired = match self
            .device
            .acquire_next_swapchain_image(viewport.swapchain_id)?
        {
            AcquireOutcome::Acquired(img) => img,
            AcquireOutcome::OutOfDate => {
                viewport.needs_reconfigure = true;
                return Ok(SurfaceFrameStatus::SkippedOutOfDate);
            }
        };

        let mut graph = RenderGraph::new();
        let backbuffer = graph.import_swapchain_target(acquired.texture);
        build(
            &mut graph,
            backbuffer,
            (acquired.width, acquired.height),
        );

        let compiled = graph.compile();
        self.frame_number += 1;
        let external_wait = self.next_external_wait.take();
        let external_signal = self.next_external_signal.take();
        let transients = if let Some(pool) = self.task_pool.as_ref()
            && compiled.pass_count() > 1
            && pool.thread_count() > 1
        {
            let (cmd_buffers, transients) = compiled.encode_parallel_with_gate_and_pool(
                &mut self.device,
                &mut self.transient_pool,
                pool,
                &mut self.render_task_graph,
                Some(&slot_gate),
            )?;
            self.device.submit_with_external_sync(
                &cmd_buffers,
                Some((self.frame_fence, self.frame_number)),
                external_wait,
                external_signal,
            )?;
            transients
        } else {
            let (cmd_buffer, transients) =
                compiled.encode_with_pool(&mut self.device, &mut self.transient_pool)?;
            self.device.submit_with_external_sync(
                &[cmd_buffer],
                Some((self.frame_fence, self.frame_number)),
                external_wait,
                external_signal,
            )?;
            transients
        };

        let present_outcome = self.device.present_swapchain(viewport.swapchain_id)?;
        if present_outcome == PresentOutcome::NeedsReconfigure {
            viewport.needs_reconfigure = true;
        }

        self.commit_slot(slot_idx, self.frame_number, transients)?;
        Ok(SurfaceFrameStatus::Presented {
            frame_number: self.frame_number,
        })
    }

    /// Acquires the next backbuffer of `viewport`, records a `RenderGraph` pass that clears the
    /// backbuffer, sets dynamic viewport/scissor to the acquired swapchain dimensions, and replays
    /// all matching `(config.view, phase)` draw lists from `draw_lists`, then presents the swapchain.
    pub fn render_draw_lists_to_viewport(
        &mut self,
        viewport: &mut ViewportSurface,
        draw_lists: &CompiledFrameDrawLists,
        config: &ViewportDrawConfig<'_>,
    ) -> RhiResult<SurfaceFrameStatus> {
        self.render_to_viewport(viewport, |graph, backbuffer, dimensions| {
            record_viewport_draw_lists_pass(graph, backbuffer, dimensions, draw_lists, config);
        })
    }

    pub fn wait_idle(&mut self) -> RhiResult<()> {
        self.device.wait_idle()?;
        self.release_all_frame_slots()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_discrete_gpu_over_integrated_and_cpu() {
        let adapters = vec![
            AdapterInfo {
                adapter_index: 0,
                name: "Software Rasterizer".to_string(),
                vendor_id: 0,
                device_id: 1,
                luid: None,
                adapter_type: AdapterType::Cpu,
                backend: Backend::Vulkan,
                api_version: ApiVersion::new(1, 3, 0),
                queue_capabilities: QueueCapabilities {
                    graphics: true,
                    compute: true,
                    transfer: true,
                },
                texture_compression: TextureCompressionCaps::default(),
            },
            AdapterInfo {
                adapter_index: 1,
                name: "Integrated Graphics".to_string(),
                vendor_id: 0x8086,
                device_id: 2,
                luid: None,
                adapter_type: AdapterType::IntegratedGpu,
                backend: Backend::Vulkan,
                api_version: ApiVersion::new(1, 3, 0),
                queue_capabilities: QueueCapabilities {
                    graphics: true,
                    compute: true,
                    transfer: true,
                },
                texture_compression: TextureCompressionCaps::default(),
            },
            AdapterInfo {
                adapter_index: 2,
                name: "Discrete RTX".to_string(),
                vendor_id: 0x10DE,
                device_id: 3,
                luid: None,
                adapter_type: AdapterType::DiscreteGpu,
                backend: Backend::Vulkan,
                api_version: ApiVersion::new(1, 3, 280),
                queue_capabilities: QueueCapabilities {
                    graphics: true,
                    compute: true,
                    transfer: true,
                },
                texture_compression: TextureCompressionCaps::default(),
            },
        ];

        let selected = select_best_adapter(&adapters).unwrap();
        assert_eq!(selected.adapter_index, 2);
        assert_eq!(selected.name, "Discrete RTX");
    }

    #[test]
    fn default_post_upload_buffer_state_maps_usage_flags() {
        assert_eq!(
            default_post_upload_buffer_state(BufferUsage::VERTEX),
            Some(ResourceState::VertexOrIndexRead)
        );
        assert_eq!(
            default_post_upload_buffer_state(BufferUsage::INDEX),
            Some(ResourceState::VertexOrIndexRead)
        );
        assert_eq!(
            default_post_upload_buffer_state(BufferUsage::UNIFORM),
            Some(ResourceState::UniformRead)
        );
        assert_eq!(
            default_post_upload_buffer_state(BufferUsage::STORAGE),
            Some(ResourceState::ShaderRead)
        );
        assert_eq!(
            default_post_upload_buffer_state(BufferUsage::COPY_DST),
            None
        );
    }

    #[test]
    fn headless_resource_crud_and_upload_lifecycle() {
        let config = GraphicsConfig {
            application_name: "replicant_gfx_resource_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        };
        let Ok(mut engine) = GraphicsEngine::new(config) else {
            // Skip gracefully on headless CI hosts without a usable GPU adapter.
            return;
        };

        // Host-visible buffer: create + write + immediate destroy.
        let host_buf = engine
            .create_buffer(BufferDesc {
                label: Some("host_vb".to_string()),
                size_bytes: 64,
                usage: BufferUsage::VERTEX,
                memory: MemoryLocation::CpuToGpu,
            })
            .expect("create_buffer(CpuToGpu) should succeed");
        engine
            .write_buffer(host_buf, 0, &[1u8, 2, 3, 4])
            .expect("write_buffer should succeed");
        engine
            .destroy_buffer(host_buf)
            .expect("destroy_buffer should succeed");

        // Convenience host-visible upload + retire.
        let host_uploaded = engine
            .create_buffer_with_data(
                Some("host_uploaded".to_string()),
                BufferUsage::UNIFORM,
                MemoryLocation::CpuToGpu,
                &[0xAAu8; 32],
            )
            .expect("create_buffer_with_data(CpuToGpu) should succeed");
        engine
            .retire_buffer(host_uploaded)
            .expect("retire_buffer should succeed");

        // Convenience GPU-only staged upload + retire.
        let gpu_uploaded = engine
            .create_buffer_with_data(
                Some("gpu_vb".to_string()),
                BufferUsage::VERTEX,
                MemoryLocation::GpuOnly,
                &[0x55u8; 48],
            )
            .expect("create_buffer_with_data(GpuOnly) should succeed");
        engine
            .retire_buffer(gpu_uploaded)
            .expect("retire_buffer(gpu_uploaded) should succeed");

        // Empty payload fails cleanly without leaking handles.
        assert!(
            engine
                .create_buffer_with_data(
                    Some("empty".to_string()),
                    BufferUsage::VERTEX,
                    MemoryLocation::CpuToGpu,
                    &[],
                )
                .is_err()
        );

        // Persistent texture create + retire.
        let tex = engine
            .create_texture(TextureDesc {
                label: Some("persistent_tex".to_string()),
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                dimension: TextureDimension::D2,
            })
            .expect("create_texture should succeed");
        engine
            .retire_texture(tex)
            .expect("retire_texture should succeed");

        engine.wait_idle().expect("wait_idle should succeed");
        assert_eq!(engine.pending_retirement_count(), 0);
    }

    #[test]
    fn record_viewport_draw_lists_pass_replays_phases_with_viewport_and_scissor() {
        use replicant_rhi::RecordedCommand;

        struct TestMesh;
        impl MeshResolver for TestMesh {
            fn resolve_mesh(&self, _mesh: MeshId, _submesh: u16) -> Option<ResolvedMesh> {
                Some(ResolvedMesh {
                    vertex_streams: [None; MAX_VERTEX_STREAMS],
                    index_buffer: None,
                    draw_template: DrawCommand::NonIndexed {
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    vertex_layout_hash: 1,
                    sort_id: 1,
                    epoch: AssetEpoch(1),
                })
            }
        }

        struct TestMat {
            opaque_pipe: PipelineId,
            overlay_pipe: PipelineId,
        }
        impl MaterialResolver for TestMat {
            fn resolve_material(
                &self,
                _material: MaterialId,
                phase: DrawPhase,
                _vertex_layout_hash: u64,
            ) -> Option<ResolvedMaterial<'_>> {
                let pipeline = match phase {
                    DrawPhase::Opaque => self.opaque_pipe,
                    DrawPhase::Overlay => self.overlay_pipe,
                    _ => return None,
                };
                Some(ResolvedMaterial {
                    pipeline,
                    pipeline_sort_id: 1,
                    material_sort_id: 1,
                    push_constants: &[],
                    epoch: AssetEpoch(1),
                })
            }
        }

        let opaque_pipe = PipelineId::new(10, 1);
        let overlay_pipe = PipelineId::new(20, 1);

        let mut frame = FrameDrawLists::new();
        let entry = DrawEntry::new(MeshId::new(1, 1), MaterialId::new(1, 1));
        frame.submit_masked(ViewId(0), DrawPhaseMask::OPAQUE | DrawPhaseMask::OVERLAY, entry);

        let compiled_lists = DrawListCompiler::compile_frame(
            &frame,
            &TestMesh,
            &TestMat {
                opaque_pipe,
                overlay_pipe,
            },
            &NoOpPacketCache,
            AssetEpoch(1),
        );

        let config = ViewportDrawConfig {
            view: ViewId(0),
            clear_color: [0.1, 0.2, 0.3, 1.0],
            phases: DEFAULT_VIEWPORT_DRAW_PHASES,
            depth_format: Some(TextureFormat::Depth32Float),
        };

        let mut graph = RenderGraph::new();
        let backbuffer = graph.import_swapchain_target(TextureId::new(99, 1));
        record_viewport_draw_lists_pass(&mut graph, backbuffer, (1280, 720), &compiled_lists, &config);

        let compiled_graph = graph.compile();
        assert_eq!(compiled_graph.pass_count(), 1);
        assert_eq!(compiled_graph.pass_plans()[0].name, "viewport_draw_lists");
        assert_eq!(
            compiled_graph.final_texture_transitions(),
            &[VirtualTextureTransition {
                texture: backbuffer,
                before: ResourceState::ColorAttachmentWrite,
                after: ResourceState::Present,
            }]
        );

        // Verify recorded commands if a headless GPU adapter is available.
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "replicant_gfx_viewport_replay_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let (cmd_buffer, transients) = compiled_graph
            .encode(&mut engine.device)
            .expect("encode should succeed");
        let cmds = cmd_buffer.recorded_commands();
        let expected_vp = Viewport::new(0.0, 0.0, 1280.0, 720.0);
        let expected_scissor = ScissorRect::new(0, 0, 1280, 720);

        let opaque_pos = cmds
            .iter()
            .position(|c| *c == RecordedCommand::SetPipeline(opaque_pipe))
            .expect("opaque pipeline should be bound");
        let overlay_pos = cmds
            .iter()
            .position(|c| *c == RecordedCommand::SetPipeline(overlay_pipe))
            .expect("overlay pipeline should be bound");
        assert!(opaque_pos < overlay_pos, "Opaque must replay before Overlay");
        assert!(cmds.contains(&RecordedCommand::SetViewport(expected_vp)));
        assert!(cmds.contains(&RecordedCommand::SetScissor(expected_scissor)));
        assert_eq!(
            cmds.iter()
                .filter(|c| matches!(c, RecordedCommand::Draw { vertex_count: 3, .. }))
                .count(),
            2
        );

        transients
            .release(&mut engine.device)
            .expect("transient release should succeed");
    }

    #[test]
    fn headless_texture_upload_mipmaps_and_sampler_lifecycle() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "replicant_gfx_tex_upload_test".to_string(),
            enable_validation: true,
            bindless_heap: BindlessHeapConfig {
                max_sampled_textures: 128,
                max_samplers: 32,
                max_storage_buffers: 64,
                max_storage_textures: 32,
                max_rw_storage_buffers: 64,
                max_cubemaps: 16,
                max_storage_texture_arrays: 16,
            },
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let caps = engine.bindless_capacities();
        assert!(caps.max_sampled_textures <= 128);
        assert!(caps.max_samplers <= 32);

        // Upload a 16x16 texture with automatic GPU mipmap generation.
        let mip0_bytes = vec![0xFFu8; 16 * 16 * 4];
        let tex = engine
            .create_texture_with_data(
                TextureDesc {
                    label: Some("gfx_mip_tex".to_string()),
                    width: 16,
                    height: 16,
                    depth_or_array_layers: 1,
                    mip_levels: 5,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::SAMPLED,
                    dimension: TextureDimension::D2,
                },
                &mip0_bytes,
                true,
            )
            .expect("create_texture_with_data with mipmap generation should succeed");

        if caps.max_sampled_textures > 0 {
            let bindless_idx = engine
                .texture_bindless_index(tex)
                .unwrap()
                .expect("SAMPLED texture should receive a bindless index");
            assert!(bindless_idx.is_valid());
        }

        // Reject mismatched byte lengths before touching the GPU.
        let bad_len = engine.create_texture_with_data(
            TextureDesc {
                label: Some("bad_len".to_string()),
                width: 8,
                height: 8,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED,
                dimension: TextureDimension::D2,
            },
            &[0u8; 16],
            false,
        );
        assert!(matches!(bad_len, Err(RhiError::ApiError { .. })));

        // Explicit region upload + standalone generate_mipmaps on an existing texture.
        let manual_tex = engine
            .create_texture(TextureDesc {
                label: Some("gfx_manual_mip_tex".to_string()),
                width: 8,
                height: 8,
                depth_or_array_layers: 1,
                mip_levels: 4,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
                dimension: TextureDimension::D2,
            })
            .unwrap();
        let manual_pixels = vec![0x80u8; 8 * 8 * 4];
        engine
            .upload_texture_region(
                manual_tex,
                BufferTextureCopy::full_2d(8, 8),
                &manual_pixels,
                ResourceState::Undefined,
                ResourceState::CopyDst,
            )
            .expect("upload_texture_region should succeed");
        engine
            .generate_mipmaps(
                manual_tex,
                8,
                8,
                4,
                1,
                ResourceState::CopyDst,
                ResourceState::ShaderRead,
            )
            .expect("generate_mipmaps should succeed");

        // Sampler creation, bindless lookup, and deferred retirement.
        let sampler = engine
            .create_sampler(&SamplerDesc::linear_repeat().with_label("gfx_linear_repeat"))
            .expect("create_sampler should succeed");
        if caps.max_samplers > 0 {
            assert!(engine.sampler_bindless_index(sampler).unwrap().is_valid());
        }

        engine.retire_sampler(sampler).unwrap();
        engine.retire_texture(tex).unwrap();
        engine.retire_texture(manual_tex).unwrap();
        engine.wait_idle().unwrap();
    }
}
