//! Multi-pass HDR Forward RenderGraph pipeline:
//!
//! 1. **Shadow Map Pass** (Graphics, `Depth32Float`, `DrawPhase::Shadow`)
//! 2. **HDR Lit Forward Pass** (Graphics, pooled transient `Rgba16Float` + `Depth32Float`,
//!    `Opaque | AlphaMask | Transparent`)
//! 3. **Bloom Bright-Pass Extract** (Compute, 8×8 workgroups, pooled half-res `Rgba16Float`
//!    storage texture resolved via [`GraphResources`])
//! 4. **Tonemap + Bloom Composite** (Fullscreen-triangle Graphics directly to the swapchain /
//!    output target, resolving `hdr_color` and `bloom_half` bindless indices via [`GraphResources`])

use std::sync::Arc;

use glam::Mat4;
use replicant_rhi::{
    BindlessCubemapIndex, BindlessRwStorageBufferIndex, BindlessSamplerIndex,
    BindlessStorageBufferIndex, BindlessTextureIndex, BufferDesc, BufferId, BufferUsage,
    ColorTargetState, CompareOp, ComputePipelineDesc, CullMode, DepthStencilStateDesc, FrontFace,
    GraphicsPipelineDesc, LoadOp, MemoryLocation, PipelineId, PolygonMode, PrimitiveTopology,
    ResourceState, RhiError, RhiResult, SamplerDesc, SamplerId, ScissorRect, ShaderModuleId,
    StoreOp, TextureDesc, TextureDimension, TextureFormat, TextureId, TextureUsage, Viewport,
};

use crate::draw_list::{CompiledDrawList, CompiledFrameDrawLists, DrawPhase, ViewId};
use crate::graph::{GraphTexture, RenderGraph};
use crate::material::{
    BloomExtractPushConstants, ClusterBuildPushConstants, ClusterCullPushConstants,
    TonemapPushConstants, builtin_shaders,
};
use crate::GraphicsEngine;

/// Default [`ViewId`] reserved for the directional shadow map camera.
pub const SHADOW_VIEW_ID: ViewId = ViewId(1);

/// Default Clustered Forward+ frustum grid dimensions `(tiles_x, tiles_y, slices_z)`.
pub const DEFAULT_CLUSTER_DIMS: [u32; 3] = [16, 9, 24];

/// Default maximum punctual lights assigned to any single frustum cluster.
pub const DEFAULT_MAX_LIGHTS_PER_CLUSTER: u32 = 128;

/// Per-frame camera and light buffer inputs driving Clustered Forward+ compute culling
/// inside [`HdrForwardPipeline::record_graph_with_clusters`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterCullInputs {
    pub view_matrix: Mat4,
    pub inv_projection: Mat4,
    pub z_near: f32,
    pub z_far: f32,
    pub punctual_light_buffer: BindlessStorageBufferIndex,
    pub punctual_light_count: u32,
}

/// Per-frame skybox rendering inputs consumed by [`HdrForwardPipeline::record_graph_full`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyboxInputs {
    /// Inverse of `projection * view_rotation_only` (translation removed from view matrix).
    pub inv_view_proj_no_translation: Mat4,
    /// Bindless environment cubemap (`binding 5`).
    pub env_cubemap: BindlessCubemapIndex,
    /// Linear HDR skybox brightness multiplier.
    pub skybox_intensity: f32,
    /// Y-axis environment rotation in radians.
    pub env_rotation_y: f32,
    /// Fallback linear RGB color if `env_cubemap` is `INVALID`.
    pub fallback_color: [f32; 4],
}

impl SkyboxInputs {
    /// Builds [`SkyboxInputs`] from a camera `projection` and `view` matrix.
    #[must_use]
    pub fn from_camera(
        projection: Mat4,
        view: Mat4,
        env_cubemap: BindlessCubemapIndex,
        skybox_intensity: f32,
        env_rotation_y: f32,
    ) -> Self {
        let mut view_rot = view;
        view_rot.w_axis = glam::Vec4::new(0.0, 0.0, 0.0, 1.0);
        Self {
            inv_view_proj_no_translation: (projection * view_rot).inverse(),
            env_cubemap,
            skybox_intensity,
            env_rotation_y,
            fallback_color: [0.02, 0.03, 0.05, 1.0],
        }
    }

    fn to_push_constants(self, linear_sampler: BindlessSamplerIndex) -> [u8; 96] {
        let mut out = [0u8; 96];
        let mut offset = 0;
        for col in self.inv_view_proj_no_translation.to_cols_array_2d() {
            for v in col {
                out[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
                offset += 4;
            }
        }
        out[64..68].copy_from_slice(&self.env_cubemap.raw().to_le_bytes());
        out[68..72].copy_from_slice(&linear_sampler.raw().to_le_bytes());
        out[72..76].copy_from_slice(&self.skybox_intensity.to_le_bytes());
        out[76..80].copy_from_slice(&self.env_rotation_y.to_le_bytes());
        for (i, v) in self.fallback_color.iter().enumerate() {
            out[80 + i * 4..80 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// Configuration for [`HdrForwardPipeline`].
#[derive(Debug, Clone)]
pub struct HdrForwardPipelineConfig {
    pub main_view: ViewId,
    pub shadow_view: ViewId,
    pub shadow_map_resolution: u32,
    pub clear_color: [f32; 4],
    pub exposure: f32,
    pub bloom_threshold: f32,
    pub bloom_soft_knee: f32,
    pub bloom_intensity: f32,
    pub bloom_strength: f32,
    pub hdr_format: TextureFormat,
    pub depth_format: TextureFormat,
    /// Clustered Forward+ grid dimensions `[tiles_x, tiles_y, slices_z]`.
    pub cluster_dims: [u32; 3],
    /// Maximum lights stored per cluster (`<= 128`).
    pub max_lights_per_cluster: u32,
}

impl Default for HdrForwardPipelineConfig {
    fn default() -> Self {
        Self {
            main_view: ViewId(0),
            shadow_view: SHADOW_VIEW_ID,
            shadow_map_resolution: 2048,
            clear_color: [0.02, 0.03, 0.05, 1.0],
            exposure: 1.0,
            bloom_threshold: 1.0,
            bloom_soft_knee: 0.5,
            bloom_intensity: 0.6,
            bloom_strength: 0.25,
            hdr_format: TextureFormat::Rgba16Float,
            depth_format: TextureFormat::Depth32Float,
            cluster_dims: DEFAULT_CLUSTER_DIMS,
            max_lights_per_cluster: DEFAULT_MAX_LIGHTS_PER_CLUSTER,
        }
    }
}

struct ClusteredLightBuffers {
    bounds_buf: BufferId,
    bounds_ro: BindlessStorageBufferIndex,
    bounds_rw: BindlessRwStorageBufferIndex,
    grid_buf: BufferId,
    grid_ro: BindlessStorageBufferIndex,
    grid_rw: BindlessRwStorageBufferIndex,
    indices_buf: BufferId,
    indices_ro: BindlessStorageBufferIndex,
    indices_rw: BindlessRwStorageBufferIndex,
    counter_buf: BufferId,
    counter_rw: BindlessRwStorageBufferIndex,
    dims: [u32; 3],
    total_clusters: u32,
    max_lights_per_cluster: u32,
    max_total_indices: u32,
}

impl ClusteredLightBuffers {
    fn new(
        engine: &mut GraphicsEngine,
        dims: [u32; 3],
        max_lights_per_cluster: u32,
    ) -> RhiResult<Self> {
        let dims = [dims[0].max(1), dims[1].max(1), dims[2].max(1)];
        let total_clusters = dims[0]
            .saturating_mul(dims[1])
            .saturating_mul(dims[2])
            .max(1);
        let max_lights_per_cluster = max_lights_per_cluster.clamp(1, 128);
        let max_total_indices = total_clusters.saturating_mul(max_lights_per_cluster);

        let create_rw_buf = |engine: &mut GraphicsEngine,
                             label: &str,
                             size_bytes: u64|
         -> RhiResult<(
            BufferId,
            BindlessStorageBufferIndex,
            BindlessRwStorageBufferIndex,
        )> {
            let id = engine.create_buffer(BufferDesc {
                label: Some(label.to_string()),
                size_bytes: size_bytes.max(16),
                usage: BufferUsage::STORAGE,
                memory: MemoryLocation::GpuOnly,
            })?;
            let ro = engine
                .buffer_storage_index(id)?
                .unwrap_or(BindlessStorageBufferIndex::INVALID);
            let rw = engine
                .buffer_rw_storage_index(id)?
                .unwrap_or(BindlessRwStorageBufferIndex::INVALID);
            Ok((id, ro, rw))
        };

        let (bounds_buf, bounds_ro, bounds_rw) = create_rw_buf(
            engine,
            "clustered_light_bounds",
            u64::from(total_clusters) * 32,
        )?;
        let (grid_buf, grid_ro, grid_rw) = match create_rw_buf(
            engine,
            "clustered_light_grid",
            u64::from(total_clusters) * 8,
        ) {
            Ok(v) => v,
            Err(err) => {
                let _ = engine.retire_buffer(bounds_buf);
                return Err(err);
            }
        };
        let (indices_buf, indices_ro, indices_rw) = match create_rw_buf(
            engine,
            "clustered_light_indices",
            u64::from(max_total_indices) * 4,
        ) {
            Ok(v) => v,
            Err(err) => {
                let _ = engine.retire_buffer(bounds_buf);
                let _ = engine.retire_buffer(grid_buf);
                return Err(err);
            }
        };
        let (counter_buf, _counter_ro, counter_rw) =
            match create_rw_buf(engine, "clustered_light_counter", 16) {
                Ok(v) => v,
                Err(err) => {
                    let _ = engine.retire_buffer(bounds_buf);
                    let _ = engine.retire_buffer(grid_buf);
                    let _ = engine.retire_buffer(indices_buf);
                    return Err(err);
                }
            };

        Ok(Self {
            bounds_buf,
            bounds_ro,
            bounds_rw,
            grid_buf,
            grid_ro,
            grid_rw,
            indices_buf,
            indices_ro,
            indices_rw,
            counter_buf,
            counter_rw,
            dims,
            total_clusters,
            max_lights_per_cluster,
            max_total_indices,
        })
    }

    fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        engine.retire_buffer(self.bounds_buf)?;
        engine.retire_buffer(self.grid_buf)?;
        engine.retire_buffer(self.indices_buf)?;
        engine.retire_buffer(self.counter_buf)?;
        Ok(())
    }
}

/// Transient render-graph handles produced by [`HdrForwardPipeline::record_graph_full_with_outputs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HdrGraphOutputs {
    pub scene_depth: GraphTexture,
}

/// Reusable multi-pass HDR rendering pipeline owning the persistent directional shadow map,
/// Clustered Forward+ compute buffers/PSOs, samplers, compute bloom-extract PSO, and
/// fullscreen-triangle ACES tonemap PSO.
///
/// Viewport-sized HDR color, scene depth, and half-resolution bloom buffers are declared as
/// transient [`GraphTexture`]s per frame and automatically pooled/reused by
/// [`GraphicsEngine`]'s [`crate::TransientResourcePool`].
pub struct HdrForwardPipeline {
    config: HdrForwardPipelineConfig,
    shadow_map: TextureId,
    shadow_map_bindless: BindlessTextureIndex,
    shadow_sampler: SamplerId,
    shadow_sampler_bindless: BindlessSamplerIndex,
    linear_sampler: SamplerId,
    linear_sampler_bindless: BindlessSamplerIndex,
    clusters: ClusteredLightBuffers,
    cluster_build_pipeline: PipelineId,
    cluster_cull_pipeline: PipelineId,
    skybox_pipeline: PipelineId,
    bloom_compute_pipeline: PipelineId,
    tonemap_pipeline: PipelineId,
    shader_modules: Vec<ShaderModuleId>,
}

impl HdrForwardPipeline {
    /// Creates the persistent shadow map, samplers, compute bloom PSO, and fullscreen tonemap PSO
    /// targeting `output_format` (e.g. `viewport.format()` or `TextureFormat::Rgba8Unorm`).
    pub fn new(
        engine: &mut GraphicsEngine,
        output_format: TextureFormat,
        config: HdrForwardPipelineConfig,
    ) -> RhiResult<Self> {
        let shadow_res = config.shadow_map_resolution.max(64);
        let shadow_map = engine.create_texture(TextureDesc {
            label: Some("hdr_pipeline_shadow_map".to_string()),
            width: shadow_res,
            height: shadow_res,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: config.depth_format,
            usage: TextureUsage::DEPTH_STENCIL | TextureUsage::SAMPLED,
            dimension: TextureDimension::D2,
        })?;
        let shadow_map_bindless = engine
            .texture_bindless_index(shadow_map)?
            .ok_or_else(|| RhiError::ApiError {
                backend: engine.active_backend(),
                message: "shadow_map texture did not receive a bindless sampled index".to_string(),
            })?;

        let shadow_sampler =
            engine.create_sampler(&SamplerDesc::nearest_clamp().with_label("shadow_map_sampler"))?;
        let shadow_sampler_bindless = engine.sampler_bindless_index(shadow_sampler)?;

        let linear_sampler =
            engine.create_sampler(&SamplerDesc::linear_clamp().with_label("hdr_linear_clamp"))?;
        let linear_sampler_bindless = engine.sampler_bindless_index(linear_sampler)?;

        let cluster_build_cs_mod =
            engine.create_shader_asset(&builtin_shaders::cluster_build_bounds_cs())?;
        let cluster_cull_cs_mod =
            engine.create_shader_asset(&builtin_shaders::cluster_light_cull_cs())?;
        let skybox_vs_mod = engine.create_shader_asset(&builtin_shaders::skybox_vs())?;
        let skybox_fs_mod = engine.create_shader_asset(&builtin_shaders::skybox_fs())?;
        let bloom_cs_mod = engine.create_shader_asset(&builtin_shaders::bloom_extract_cs())?;
        let tonemap_vs_mod = engine.create_shader_asset(&builtin_shaders::tonemap_vs())?;
        let tonemap_fs_mod = engine.create_shader_asset(&builtin_shaders::tonemap_fs())?;

        let clusters = ClusteredLightBuffers::new(
            engine,
            config.cluster_dims,
            config.max_lights_per_cluster,
        )?;

        let cluster_build_pipeline = engine.create_compute_pipeline(
            &ComputePipelineDesc::new(cluster_build_cs_mod)
                .with_label("hdr_cluster_build_bounds_cs")
                .with_push_constants(builtin_shaders::CLUSTER_BUILD_PUSH_CONSTANT_BYTES),
        )?;

        let cluster_cull_pipeline = engine.create_compute_pipeline(
            &ComputePipelineDesc::new(cluster_cull_cs_mod)
                .with_label("hdr_cluster_light_cull_cs")
                .with_push_constants(builtin_shaders::CLUSTER_CULL_PUSH_CONSTANT_BYTES),
        )?;

        let mut skybox_desc = GraphicsPipelineDesc::new(skybox_vs_mod);
        skybox_desc.label = Some("hdr_skybox_fullscreen".to_string());
        skybox_desc.fragment_shader = Some(skybox_fs_mod);
        skybox_desc.topology = PrimitiveTopology::TriangleList;
        skybox_desc.cull_mode = CullMode::None;
        skybox_desc.front_face = FrontFace::CounterClockwise;
        skybox_desc.polygon_mode = PolygonMode::Fill;
        skybox_desc.depth_stencil = Some(DepthStencilStateDesc {
            format: config.depth_format,
            depth_test_enable: true,
            depth_write_enable: false,
            depth_compare_op: CompareOp::LessOrEqual,
        });
        skybox_desc.color_targets = vec![ColorTargetState::opaque(config.hdr_format)];
        skybox_desc.push_constant_bytes = builtin_shaders::SKYBOX_PUSH_CONSTANT_BYTES;
        let skybox_pipeline = engine.create_graphics_pipeline(&skybox_desc)?;

        let bloom_compute_pipeline = engine.create_compute_pipeline(
            &ComputePipelineDesc::new(bloom_cs_mod)
                .with_label("hdr_bloom_extract_cs")
                .with_push_constants(builtin_shaders::BLOOM_EXTRACT_PUSH_CONSTANT_BYTES),
        )?;

        let mut tonemap_desc = GraphicsPipelineDesc::new(tonemap_vs_mod);
        tonemap_desc.label = Some("hdr_tonemap_fullscreen".to_string());
        tonemap_desc.fragment_shader = Some(tonemap_fs_mod);
        tonemap_desc.topology = PrimitiveTopology::TriangleList;
        tonemap_desc.cull_mode = CullMode::None;
        tonemap_desc.front_face = FrontFace::CounterClockwise;
        tonemap_desc.polygon_mode = PolygonMode::Fill;
        tonemap_desc.depth_stencil = None;
        tonemap_desc.color_targets = vec![ColorTargetState::opaque(output_format)];
        tonemap_desc.push_constant_bytes = builtin_shaders::TONEMAP_PUSH_CONSTANT_BYTES;
        let tonemap_pipeline = engine.create_graphics_pipeline(&tonemap_desc)?;

        Ok(Self {
            config,
            shadow_map,
            shadow_map_bindless,
            shadow_sampler,
            shadow_sampler_bindless,
            linear_sampler,
            linear_sampler_bindless,
            clusters,
            cluster_build_pipeline,
            cluster_cull_pipeline,
            skybox_pipeline,
            bloom_compute_pipeline,
            tonemap_pipeline,
            shader_modules: vec![
                cluster_build_cs_mod,
                cluster_cull_cs_mod,
                skybox_vs_mod,
                skybox_fs_mod,
                bloom_cs_mod,
                tonemap_vs_mod,
                tonemap_fs_mod,
            ],
        })
    }

    #[inline]
    #[must_use]
    pub fn config(&self) -> &HdrForwardPipelineConfig {
        &self.config
    }

    #[inline]
    #[must_use]
    pub fn config_mut(&mut self) -> &mut HdrForwardPipelineConfig {
        &mut self.config
    }

    /// Global bindless sampled-texture index of the directional shadow map for [`crate::SceneLightingUniforms`].
    #[inline]
    #[must_use]
    pub fn shadow_map_bindless(&self) -> BindlessTextureIndex {
        self.shadow_map_bindless
    }

    /// Global bindless sampler index for sampling the directional shadow map.
    #[inline]
    #[must_use]
    pub fn shadow_sampler_bindless(&self) -> BindlessSamplerIndex {
        self.shadow_sampler_bindless
    }

    /// Global bindless read-only storage-buffer index of the Clustered Forward+ cell grid.
    #[inline]
    #[must_use]
    pub fn cluster_grid_bindless(&self) -> BindlessStorageBufferIndex {
        self.clusters.grid_ro
    }

    /// Global bindless read-only storage-buffer index of the Clustered Forward+ light index list.
    #[inline]
    #[must_use]
    pub fn cluster_indices_bindless(&self) -> BindlessStorageBufferIndex {
        self.clusters.indices_ro
    }

    /// Configured Clustered Forward+ grid dimensions `[tiles_x, tiles_y, slices_z]`.
    #[inline]
    #[must_use]
    pub fn cluster_dims(&self) -> [u32; 3] {
        self.clusters.dims
    }

    /// Appends the standard 4 passes (Shadow Map → HDR Forward → Compute Bloom Extract → Fullscreen Tonemap)
    /// into `graph`, targeting `output_target` at `dimensions`.
    pub fn record_graph(
        &self,
        graph: &mut RenderGraph,
        output_target: GraphTexture,
        dimensions: (u32, u32),
        draw_lists: &CompiledFrameDrawLists,
    ) {
        self.record_graph_with_clusters(graph, output_target, dimensions, draw_lists, None);
    }

    /// Appends all HDR Forward+ passes into `graph`. When `cluster_inputs` is `Some`, also
    /// dispatches `cluster_build_bounds` and `cluster_light_cull` compute passes (running in
    /// parallel with `shadow_map`) and binds the resulting cluster buffers to `hdr_forward`.
    pub fn record_graph_with_clusters(
        &self,
        graph: &mut RenderGraph,
        output_target: GraphTexture,
        dimensions: (u32, u32),
        draw_lists: &CompiledFrameDrawLists,
        cluster_inputs: Option<&ClusterCullInputs>,
    ) {
        self.record_graph_full(
            graph,
            output_target,
            dimensions,
            draw_lists,
            cluster_inputs,
            None,
        );
    }

    /// Appends all HDR Forward+ passes (Shadow Map + optional Clustered Light Culling →
    /// HDR Opaque/AlphaMask → optional Skybox → HDR Transparent → Compute Bloom Extract →
    /// Fullscreen Tonemap + Overlay) into `graph`.
    pub fn record_graph_full(
        &self,
        graph: &mut RenderGraph,
        output_target: GraphTexture,
        dimensions: (u32, u32),
        draw_lists: &CompiledFrameDrawLists,
        cluster_inputs: Option<&ClusterCullInputs>,
        skybox_inputs: Option<&SkyboxInputs>,
    ) {
        let _ = self.record_graph_full_with_outputs(
            graph,
            output_target,
            dimensions,
            draw_lists,
            cluster_inputs,
            skybox_inputs,
            false,
        );
    }

    /// Same as [`Self::record_graph_full`], returning [`HdrGraphOutputs`] and optionally
    /// preserving `scene_depth` (`StoreOp::Store`) when a downstream pass (such as
    /// [`crate::record_debug_draw_pass`]) will read it.
    #[allow(clippy::too_many_arguments)]
    pub fn record_graph_full_with_outputs(
        &self,
        graph: &mut RenderGraph,
        output_target: GraphTexture,
        dimensions: (u32, u32),
        draw_lists: &CompiledFrameDrawLists,
        cluster_inputs: Option<&ClusterCullInputs>,
        skybox_inputs: Option<&SkyboxInputs>,
        keep_depth: bool,
    ) -> HdrGraphOutputs {
        let width = dimensions.0.max(1);
        let height = dimensions.1.max(1);
        let shadow_res = self.config.shadow_map_resolution.max(64);

        let shadow_tex = graph.import_texture(self.shadow_map, ResourceState::Undefined);
        let hdr_color = graph.create_transient_texture(TextureDesc {
            label: Some("hdr_scene_color".to_string()),
            width,
            height,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: self.config.hdr_format,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED | TextureUsage::STORAGE,
            dimension: TextureDimension::D2,
        });
        let scene_depth = graph.create_transient_texture(TextureDesc {
            label: Some("hdr_scene_depth".to_string()),
            width,
            height,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: self.config.depth_format,
            usage: TextureUsage::DEPTH_STENCIL,
            dimension: TextureDimension::D2,
        });

        let bloom_w = (width / 2).max(1);
        let bloom_h = (height / 2).max(1);
        let bloom_half = graph.create_transient_texture(TextureDesc {
            label: Some("hdr_bloom_half".to_string()),
            width: bloom_w,
            height: bloom_h,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: self.config.hdr_format,
            usage: TextureUsage::STORAGE | TextureUsage::SAMPLED,
            dimension: TextureDimension::D2,
        });

        // ---------------------------------------------------------------------
        // Pass 1: Directional Shadow Map (Depth-Only Graphics)
        // ---------------------------------------------------------------------
        let shadow_list = draw_lists
            .get(self.config.shadow_view, DrawPhase::Shadow)
            .filter(|l| !l.is_empty());
        let shadow_weight = shadow_list
            .as_ref()
            .map_or(20, |l| l.estimated_cpu_weight());

        graph.add_render_pass("shadow_map", |pass| {
            pass.weight(shadow_weight);
            pass.write_depth(shadow_tex, LoadOp::Clear(1.0), StoreOp::Store);
            move |encoder, _resources| {
                let vp = Viewport::new(0.0, 0.0, shadow_res as f32, shadow_res as f32);
                let sc = ScissorRect::new(0, 0, shadow_res, shadow_res);
                if let Some(list) = shadow_list {
                    list.replay_with_default_viewport(encoder, vp, sc);
                } else {
                    encoder.set_viewport(vp);
                    encoder.set_scissor(sc);
                }
            }
        });

        // ---------------------------------------------------------------------
        // Optional Compute Passes: Clustered Forward+ Bounds & Light Culling
        // (Zero hazard dependency on shadow_map -> runs in parallel on TaskGraph)
        // ---------------------------------------------------------------------
        let cluster_buffers = cluster_inputs.map(|inputs| {
            let bounds_g = graph.import_buffer(self.clusters.bounds_buf, ResourceState::Undefined);
            let grid_g = graph.import_buffer(self.clusters.grid_buf, ResourceState::Undefined);
            let indices_g =
                graph.import_buffer(self.clusters.indices_buf, ResourceState::Undefined);
            let counter_g =
                graph.import_buffer(self.clusters.counter_buf, ResourceState::Undefined);

            let build_pipeline = self.cluster_build_pipeline;
            let [tiles_x, tiles_y, slices_z] = self.clusters.dims;
            let build_pc = ClusterBuildPushConstants {
                inv_proj: inputs.inv_projection.to_cols_array_2d(),
                tiles_x,
                tiles_y,
                slices_z,
                cluster_bounds_rw_buf: self.clusters.bounds_rw,
                z_near: inputs.z_near,
                z_far: inputs.z_far,
                cluster_counter_rw_buf: self.clusters.counter_rw,
                _pad0: 0,
            };

            graph.add_compute_pass("cluster_build_bounds", |pass| {
                pass.weight(30);
                pass.write_storage_buffer(bounds_g);
                pass.write_storage_buffer(counter_g);
                move |encoder, _resources| {
                    encoder.set_pipeline(build_pipeline);
                    encoder.set_push_constants(&build_pc.to_le_bytes());
                    encoder.dispatch(tiles_x.div_ceil(4), tiles_y.div_ceil(4), slices_z.div_ceil(4));
                }
            });

            let cull_pipeline = self.cluster_cull_pipeline;
            let total_clusters = self.clusters.total_clusters;
            let cull_pc = ClusterCullPushConstants {
                view_matrix: inputs.view_matrix.to_cols_array_2d(),
                cluster_bounds_buf: self.clusters.bounds_ro,
                punctual_light_buf: inputs.punctual_light_buffer,
                cluster_grid_rw_buf: self.clusters.grid_rw,
                cluster_indices_rw_buf: self.clusters.indices_rw,
                cluster_counter_rw_buf: self.clusters.counter_rw,
                punctual_light_count: inputs.punctual_light_count,
                total_clusters,
                max_lights_per_cluster: self.clusters.max_lights_per_cluster,
                max_total_indices: self.clusters.max_total_indices,
            };

            graph.add_compute_pass("cluster_light_cull", |pass| {
                pass.weight(50);
                pass.read_buffer(bounds_g);
                pass.write_storage_buffer(grid_g);
                pass.write_storage_buffer(indices_g);
                pass.write_storage_buffer(counter_g);
                move |encoder, _resources| {
                    encoder.set_pipeline(cull_pipeline);
                    encoder.set_push_constants(&cull_pc.to_le_bytes());
                    encoder.dispatch(total_clusters.div_ceil(64), 1, 1);
                }
            });

            (grid_g, indices_g)
        });

        // ---------------------------------------------------------------------
        // Pass 2: HDR Lit Forward Pass (Opaque + AlphaMask -> Skybox -> Transparent)
        // ---------------------------------------------------------------------
        let pre_skybox_lists: Vec<Arc<CompiledDrawList>> = [DrawPhase::Opaque, DrawPhase::AlphaMask]
            .iter()
            .filter_map(|&phase| draw_lists.get(self.config.main_view, phase))
            .filter(|list| !list.is_empty())
            .collect();
        let transparent_list = draw_lists
            .get(self.config.main_view, DrawPhase::Transparent)
            .filter(|list| !list.is_empty());
        let forward_weight = pre_skybox_lists
            .iter()
            .fold(0u32, |acc, l| acc.saturating_add(l.estimated_cpu_weight()))
            .saturating_add(
                transparent_list
                    .as_ref()
                    .map_or(0, |l| l.estimated_cpu_weight()),
            )
            .max(20);
        let clear_color = self.config.clear_color;
        let skybox_pipeline = self.skybox_pipeline;
        let skybox_pc = skybox_inputs.map(|sb| sb.to_push_constants(self.linear_sampler_bindless));

        let depth_store_op = if keep_depth {
            StoreOp::Store
        } else {
            StoreOp::DontCare
        };

        graph.add_render_pass("hdr_forward", |pass| {
            pass.weight(forward_weight);
            pass.read_texture(shadow_tex);
            if let Some((grid_g, indices_g)) = cluster_buffers {
                pass.read_buffer(grid_g);
                pass.read_buffer(indices_g);
            }
            pass.write_color(hdr_color, LoadOp::Clear(clear_color), StoreOp::Store);
            pass.write_depth(scene_depth, LoadOp::Clear(1.0), depth_store_op);
            move |encoder, _resources| {
                let vp = Viewport::new(0.0, 0.0, width as f32, height as f32);
                let sc = ScissorRect::new(0, 0, width, height);
                encoder.set_viewport(vp);
                encoder.set_scissor(sc);

                for list in &pre_skybox_lists {
                    list.replay_with_default_viewport(encoder, vp, sc);
                }

                if let Some(pc_bytes) = skybox_pc {
                    encoder.set_viewport(vp);
                    encoder.set_scissor(sc);
                    encoder.set_pipeline(skybox_pipeline);
                    encoder.set_push_constants(&pc_bytes);
                    encoder.draw(3, 1, 0, 0);
                }

                if let Some(list) = &transparent_list {
                    list.replay_with_default_viewport(encoder, vp, sc);
                }
            }
        });

        // ---------------------------------------------------------------------
        // Pass 3: Bloom Bright-Pass Extract (Compute, half-resolution)
        // ---------------------------------------------------------------------
        let bloom_pipeline = self.bloom_compute_pipeline;
        let linear_sampler = self.linear_sampler_bindless;
        let threshold = self.config.bloom_threshold;
        let soft_knee = self.config.bloom_soft_knee;
        let intensity = self.config.bloom_intensity;

        graph.add_compute_pass("bloom_extract", |pass| {
            pass.weight(60);
            pass.read_texture(hdr_color);
            pass.write_storage_texture(bloom_half);
            move |encoder, resources| {
                let src_hdr_tex = resources
                    .texture_sampled_index(hdr_color)
                    .unwrap_or(BindlessTextureIndex::INVALID);
                let dst_bloom_rw_tex = resources
                    .texture_storage_index(bloom_half)
                    .unwrap_or(replicant_rhi::BindlessStorageTextureIndex::INVALID);
                let pc = BloomExtractPushConstants {
                    src_hdr_tex,
                    linear_sampler,
                    dst_bloom_rw_tex,
                    dst_width: bloom_w,
                    dst_height: bloom_h,
                    threshold,
                    soft_knee,
                    intensity,
                };
                encoder.set_pipeline(bloom_pipeline);
                encoder.set_push_constants(&pc.to_le_bytes());
                encoder.dispatch(bloom_w.div_ceil(8), bloom_h.div_ceil(8), 1);
            }
        });

        // ---------------------------------------------------------------------
        // Pass 4: Fullscreen ACES Tonemap + Bloom Composite -> Swapchain Target
        // ---------------------------------------------------------------------
        let tonemap_pipeline = self.tonemap_pipeline;
        let exposure = self.config.exposure;
        let bloom_strength = self.config.bloom_strength;
        let overlay_list = draw_lists
            .get(self.config.main_view, DrawPhase::Overlay)
            .filter(|l| !l.is_empty());

        graph.add_render_pass("tonemap_present", |pass| {
            pass.weight(40);
            pass.read_texture(hdr_color);
            pass.read_texture(bloom_half);
            pass.write_color(output_target, LoadOp::DontCare, StoreOp::Store);
            move |encoder, resources| {
                let vp = Viewport::new(0.0, 0.0, width as f32, height as f32);
                let sc = ScissorRect::new(0, 0, width, height);
                let hdr_tex = resources
                    .texture_sampled_index(hdr_color)
                    .unwrap_or(BindlessTextureIndex::INVALID);
                let bloom_tex = resources
                    .texture_sampled_index(bloom_half)
                    .unwrap_or(BindlessTextureIndex::INVALID);
                let pc = TonemapPushConstants {
                    hdr_tex,
                    bloom_tex,
                    linear_sampler,
                    exposure,
                    bloom_strength,
                    flags: 0,
                    _pad0: 0,
                    _pad1: 0,
                };
                encoder.set_viewport(vp);
                encoder.set_scissor(sc);
                encoder.set_pipeline(tonemap_pipeline);
                encoder.set_push_constants(&pc.to_le_bytes());
                encoder.draw(3, 1, 0, 0);

                if let Some(overlay) = overlay_list {
                    overlay.replay_with_default_viewport(encoder, vp, sc);
                }
            }
        });

        HdrGraphOutputs { scene_depth }
    }

    /// Retires all GPU resources owned by this pipeline.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        engine.retire_texture(self.shadow_map)?;
        engine.retire_sampler(self.shadow_sampler)?;
        engine.retire_sampler(self.linear_sampler)?;
        self.clusters.retire(engine)?;
        engine.retire_compute_pipeline(self.cluster_build_pipeline)?;
        engine.retire_compute_pipeline(self.cluster_cull_pipeline)?;
        engine.retire_graphics_pipeline(self.skybox_pipeline)?;
        engine.retire_compute_pipeline(self.bloom_compute_pipeline)?;
        engine.retire_graphics_pipeline(self.tonemap_pipeline)?;
        for module in self.shader_modules {
            engine.retire_shader_module(module)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DrawEntry, DrawListCompiler, DrawPhaseMask, FrameDrawLists, FrameInstanceBufferPool,
        FrameSceneLightingPool, GraphicsConfig, InstanceData, MaterialDesc, MaterialRegistry,
        MeshRegistry, NoOpPacketCache, PbrMaterialPushConstants, PhaseTargetTable,
        PipelineRegistry, SceneLightingUniforms, ShaderLibrary, VertexLayoutRegistry, primitives,
    };
    use glam::{Mat4, Vec3};

    #[test]
    fn headless_multipass_hdr_pipeline_with_compute_bloom_and_transient_pooling() {
        let config = GraphicsConfig {
            application_name: "replicant_hdr_multipass_test".to_string(),
            enable_validation: true,
            ..GraphicsConfig::default()
        };
        let Ok(mut engine) = GraphicsEngine::new(config) else {
            return;
        };
        if engine.bindless_capacities().max_sampled_textures == 0
            || engine.bindless_capacities().max_storage_textures == 0
        {
            return;
        }

        let output_format = TextureFormat::Rgba8Unorm;
        let hdr_cfg = HdrForwardPipelineConfig {
            shadow_map_resolution: 256,
            ..HdrForwardPipelineConfig::default()
        };
        let hdr_pipeline = HdrForwardPipeline::new(&mut engine, output_format, hdr_cfg)
            .expect("create HdrForwardPipeline");

        let mut shaders = ShaderLibrary::new();
        let mut pipelines = PipelineRegistry::new();
        let mut layouts = VertexLayoutRegistry::new();
        let mut materials = MaterialRegistry::new();
        let mut meshes = MeshRegistry::new();

        let pbr_program = pipelines.register_builtin_mesh_pbr_program(&mut shaders);
        let layout_hash = layouts.register_instanced_mesh_default();
        let targets = PhaseTargetTable::for_viewport(
            TextureFormat::Rgba16Float,
            Some(TextureFormat::Depth32Float),
        );

        let mut lighting_pool =
            FrameSceneLightingPool::new(&mut engine, Some("hdr_test_lighting")).unwrap();
        let light_vp = Mat4::orthographic_rh(-5.0, 5.0, -5.0, 5.0, 0.1, 20.0)
            * Mat4::look_at_rh(Vec3::new(3.0, 6.0, 3.0), Vec3::ZERO, Vec3::Y);
        let scene_buf = lighting_pool
            .upload_next(
                &mut engine,
                &SceneLightingUniforms::default().with_shadow(
                    light_vp,
                    hdr_pipeline.shadow_map_bindless(),
                    hdr_pipeline.shadow_sampler_bindless(),
                    0.0025,
                    1.0,
                ),
            )
            .unwrap();

        let mat_id = materials.create_material(
            MaterialDesc::new(pbr_program)
                .with_label("hdr_pbr_gold")
                .with_phases(DrawPhaseMask::OPAQUE | DrawPhaseMask::SHADOW)
                .with_pbr_push_constants(
                    PbrMaterialPushConstants::from_base_color([1.0, 0.8, 0.3, 1.0])
                        .with_metallic_roughness(0.85, 0.25)
                        .with_emissive_factor([2.0, 1.5, 0.5])
                        .with_scene_buffer(scene_buf)
                        .with_linear_hdr_output(true),
                ),
        );
        materials
            .prepare_material_for_layout(
                mat_id,
                layout_hash,
                &mut engine,
                &mut pipelines,
                &mut shaders,
                &layouts,
                &targets,
            )
            .expect("prepare HDR PBR material");

        let cube_id = meshes
            .upload_mesh(&mut engine, &primitives::unit_cube(), layout_hash)
            .expect("upload cube");
        let mut inst_pool =
            FrameInstanceBufferPool::new(&mut engine, 1, 8, Some("hdr_test_inst")).unwrap();
        let binding = inst_pool
            .upload_next(&mut engine, &[InstanceData::identity()])
            .unwrap();
        meshes.set_instance_stream(Some(binding));

        let mut frame_lists = FrameDrawLists::new();
        frame_lists
            .list_mut(SHADOW_VIEW_ID, DrawPhase::Shadow)
            .push(DrawEntry::new(cube_id, mat_id).with_instances(0, 1));
        frame_lists
            .list_mut(ViewId(0), DrawPhase::Opaque)
            .push(DrawEntry::new(cube_id, mat_id).with_instances(0, 1));

        let compiled = DrawListCompiler::compile_frame(
            &frame_lists,
            &meshes,
            &materials,
            &NoOpPacketCache,
            meshes.global_epoch().max(materials.global_epoch()),
        );

        // Execute 3 identical frames and verify transient resource pooling reuses all 4
        // transient textures (hdr_color, scene_depth, bloom_half, output_target) with 0 new allocations
        // after frame 1.
        for _ in 0..3 {
            engine
                .execute_frame(|graph| {
                    let out = graph.create_color_target("hdr_out", 128, 128, output_format);
                    hdr_pipeline.record_graph(graph, out, (128, 128), &compiled);
                })
                .expect("execute 4-pass HDR RenderGraph frame");
        }

        let stats = engine.transient_pool_stats();
        assert_eq!(stats.texture_misses, 4, "frame 1 allocates 4 transient textures");
        assert_eq!(stats.texture_hits, 8, "frames 2 and 3 reuse all 4 transient textures");

        hdr_pipeline.retire(&mut engine).unwrap();
        meshes.retire_all(&mut engine).unwrap();
        inst_pool.retire(&mut engine).unwrap();
        lighting_pool.retire(&mut engine).unwrap();
        pipelines.invalidate_all(&mut engine).unwrap();
        shaders.retire_all(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn headless_clustered_forward_plus_256_lights_with_validation() {
        use crate::GpuPunctualLight;

        let config = GraphicsConfig {
            application_name: "replicant_clustered_fplus_test".to_string(),
            enable_validation: true,
            ..GraphicsConfig::default()
        };
        let Ok(mut engine) = GraphicsEngine::new(config) else {
            return;
        };
        let caps = engine.bindless_capacities();
        if caps.max_storage_buffers == 0 || caps.max_rw_storage_buffers == 0 {
            return;
        }

        let output_format = TextureFormat::Rgba8Unorm;
        let hdr_cfg = HdrForwardPipelineConfig {
            shadow_map_resolution: 256,
            cluster_dims: [8, 8, 16],
            max_lights_per_cluster: 64,
            ..HdrForwardPipelineConfig::default()
        };
        let hdr_pipeline = HdrForwardPipeline::new(&mut engine, output_format, hdr_cfg)
            .expect("create HdrForwardPipeline with clustered buffers");

        let mut shaders = ShaderLibrary::new();
        let mut pipelines = PipelineRegistry::new();
        let mut layouts = VertexLayoutRegistry::new();
        let mut materials = MaterialRegistry::new();
        let mut meshes = MeshRegistry::new();

        let pbr_program = pipelines.register_builtin_mesh_pbr_program(&mut shaders);
        let layout_hash = layouts.register_instanced_mesh_default();
        let targets = PhaseTargetTable::for_viewport(
            TextureFormat::Rgba16Float,
            Some(TextureFormat::Depth32Float),
        );

        let view = Mat4::look_at_rh(Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO, Vec3::Y);
        let mut proj = Mat4::perspective_rh(60.0_f32.to_radians(), 1.0, 0.1, 100.0);
        proj.y_axis.y = -proj.y_axis.y;

        // Spawn 256 dynamic point & spot lights (exceeds initial 64 capacity -> exercises auto-grow).
        let mut lights = Vec::with_capacity(256);
        for i in 0..256u32 {
            let angle = (i as f32) * 0.25;
            let radius = 1.5 + (i % 16) as f32 * 0.4;
            let pos = Vec3::new(
                angle.cos() * radius,
                ((i % 5) as f32 - 2.0) * 0.8,
                angle.sin() * radius - 2.0,
            );
            if i.is_multiple_of(2) {
                lights.push(GpuPunctualLight::point(
                    pos,
                    [0.9, 0.4, 0.2],
                    8.0,
                    6.0,
                    0.0,
                ));
            } else {
                lights.push(GpuPunctualLight::spot(
                    pos,
                    (Vec3::ZERO - pos).normalize_or(Vec3::NEG_Z),
                    [0.2, 0.6, 1.0],
                    12.0,
                    8.0,
                    0.2,
                    0.5,
                ));
            }
        }

        let mut lighting_pool =
            FrameSceneLightingPool::new(&mut engine, Some("clustered_test_lighting")).unwrap();
        let uniforms = SceneLightingUniforms::default()
            .with_camera_position(Vec3::new(0.0, 2.0, 6.0))
            .with_clustered_lighting(
                hdr_pipeline.cluster_grid_bindless(),
                hdr_pipeline.cluster_indices_bindless(),
                hdr_pipeline.cluster_dims(),
                0.1,
                100.0,
                (128, 128),
                view,
            );
        let scene_buf = lighting_pool
            .upload_next_with_lights(&mut engine, &uniforms, &lights)
            .expect("upload 256 punctual lights");

        let mat_id = materials.create_material(
            MaterialDesc::new(pbr_program)
                .with_label("clustered_pbr_mat")
                .with_phases(DrawPhaseMask::OPAQUE | DrawPhaseMask::SHADOW)
                .with_pbr_push_constants(
                    PbrMaterialPushConstants::from_base_color([0.8, 0.8, 0.85, 1.0])
                        .with_metallic_roughness(0.5, 0.35)
                        .with_scene_buffer(scene_buf)
                        .with_linear_hdr_output(true),
                ),
        );
        materials
            .prepare_material_for_layout(
                mat_id,
                layout_hash,
                &mut engine,
                &mut pipelines,
                &mut shaders,
                &layouts,
                &targets,
            )
            .expect("prepare clustered PBR material");

        let cube_id = meshes
            .upload_mesh(&mut engine, &primitives::unit_cube(), layout_hash)
            .expect("upload cube");
        let mut inst_pool =
            FrameInstanceBufferPool::new(&mut engine, 1, 8, Some("clustered_test_inst")).unwrap();
        let mvp = proj * view;
        let binding = inst_pool
            .upload_next(
                &mut engine,
                &[InstanceData::from_mvp_and_model(mvp, Mat4::IDENTITY)],
            )
            .unwrap();
        meshes.set_instance_stream(Some(binding));

        let mut frame_lists = FrameDrawLists::new();
        frame_lists
            .list_mut(ViewId(0), DrawPhase::Opaque)
            .push(DrawEntry::new(cube_id, mat_id).with_instances(0, 1));
        let compiled = DrawListCompiler::compile_frame(
            &frame_lists,
            &meshes,
            &materials,
            &NoOpPacketCache,
            meshes.global_epoch().max(materials.global_epoch()),
        );

        let cull_inputs = ClusterCullInputs {
            view_matrix: view,
            inv_projection: proj.inverse(),
            z_near: 0.1,
            z_far: 100.0,
            punctual_light_buffer: lighting_pool.current_lights_bindless_index(),
            punctual_light_count: lights.len() as u32,
        };

        engine
            .execute_frame(|graph| {
                let out = graph.create_color_target("clustered_out", 128, 128, output_format);
                hdr_pipeline.record_graph_with_clusters(
                    graph,
                    out,
                    (128, 128),
                    &compiled,
                    Some(&cull_inputs),
                );
            })
            .expect("execute Clustered Forward+ 6-pass HDR RenderGraph frame");

        hdr_pipeline.retire(&mut engine).unwrap();
        meshes.retire_all(&mut engine).unwrap();
        inst_pool.retire(&mut engine).unwrap();
        lighting_pool.retire(&mut engine).unwrap();
        pipelines.invalidate_all(&mut engine).unwrap();
        shaders.retire_all(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }
}
