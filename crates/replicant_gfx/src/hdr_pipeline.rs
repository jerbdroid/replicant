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

use replicant_rhi::{
    BindlessSamplerIndex, BindlessTextureIndex, ColorTargetState, ComputePipelineDesc, CullMode,
    FrontFace, GraphicsPipelineDesc, LoadOp, PipelineId, PolygonMode, PrimitiveTopology,
    ResourceState, RhiError, RhiResult, SamplerDesc, SamplerId, ScissorRect, ShaderModuleId,
    StoreOp, TextureDesc, TextureDimension, TextureFormat, TextureId, TextureUsage, Viewport,
};

use crate::draw_list::{CompiledDrawList, CompiledFrameDrawLists, DrawPhase, ViewId};
use crate::graph::{GraphTexture, RenderGraph};
use crate::material::{BloomExtractPushConstants, TonemapPushConstants, builtin_shaders};
use crate::GraphicsEngine;

/// Default [`ViewId`] reserved for the directional shadow map camera.
pub const SHADOW_VIEW_ID: ViewId = ViewId(1);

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
        }
    }
}

/// Reusable multi-pass HDR rendering pipeline owning the persistent directional shadow map,
/// samplers, compute bloom-extract PSO, and fullscreen-triangle ACES tonemap PSO.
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

        let bloom_cs_mod = engine.create_shader_asset(&builtin_shaders::bloom_extract_cs())?;
        let tonemap_vs_mod = engine.create_shader_asset(&builtin_shaders::tonemap_vs())?;
        let tonemap_fs_mod = engine.create_shader_asset(&builtin_shaders::tonemap_fs())?;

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
            bloom_compute_pipeline,
            tonemap_pipeline,
            shader_modules: vec![bloom_cs_mod, tonemap_vs_mod, tonemap_fs_mod],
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

    /// Appends all four passes (Shadow Map → HDR Forward → Compute Bloom Extract → Fullscreen Tonemap)
    /// into `graph`, targeting `output_target` at `dimensions`.
    pub fn record_graph(
        &self,
        graph: &mut RenderGraph,
        output_target: GraphTexture,
        dimensions: (u32, u32),
        draw_lists: &CompiledFrameDrawLists,
    ) {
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
        // Pass 2: HDR Lit Forward Pass (Graphics -> Rgba16Float + Depth32Float)
        // ---------------------------------------------------------------------
        let forward_phases = [
            DrawPhase::Opaque,
            DrawPhase::AlphaMask,
            DrawPhase::Transparent,
        ];
        let forward_lists: Vec<Arc<CompiledDrawList>> = forward_phases
            .iter()
            .filter_map(|&phase| draw_lists.get(self.config.main_view, phase))
            .filter(|list| !list.is_empty())
            .collect();
        let forward_weight = if forward_lists.is_empty() {
            20
        } else {
            forward_lists
                .iter()
                .fold(0u32, |acc, l| acc.saturating_add(l.estimated_cpu_weight()))
        };
        let clear_color = self.config.clear_color;

        graph.add_render_pass("hdr_forward", |pass| {
            pass.weight(forward_weight);
            pass.read_texture(shadow_tex);
            pass.write_color(hdr_color, LoadOp::Clear(clear_color), StoreOp::Store);
            pass.write_depth(scene_depth, LoadOp::Clear(1.0), StoreOp::DontCare);
            move |encoder, _resources| {
                let vp = Viewport::new(0.0, 0.0, width as f32, height as f32);
                let sc = ScissorRect::new(0, 0, width, height);
                if forward_lists.is_empty() {
                    encoder.set_viewport(vp);
                    encoder.set_scissor(sc);
                } else {
                    for list in &forward_lists {
                        list.replay_with_default_viewport(encoder, vp, sc);
                    }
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
    }

    /// Retires all GPU resources owned by this pipeline.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        engine.retire_texture(self.shadow_map)?;
        engine.retire_sampler(self.shadow_sampler)?;
        engine.retire_sampler(self.linear_sampler)?;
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
}
