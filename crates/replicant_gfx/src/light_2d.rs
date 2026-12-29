//! 2D additive lightmap renderer, analytical soft-shadow occluders, and fullscreen composite pass.

use glam::Mat4;
use replicant_rhi::{
    BindlessSamplerIndex, BindlessStorageBufferIndex, BindlessTextureIndex, BlendFactor, BlendOp,
    ColorBlendState, ColorTargetState, CullMode, FrontFace, GraphicsPipelineDesc, LoadOp,
    PipelineId, PolygonMode, PrimitiveTopology, RhiResult, SamplerDesc, SamplerId, ScissorRect,
    ShaderModuleId, StoreOp, TextureFormat, Viewport,
};

use crate::GraphicsEngine;
use crate::bvh_2d::{Bvh2dBuildScratch, GpuBvh2dNode};
use crate::gi_2d::LightingDebugView2d;
use crate::graph::{GraphTexture, RenderGraph};
use crate::material::builtin_shaders;
use crate::ring_buffer::RingStorageBuffer;
use crate::sprite_2d::SPRITE_2D_HEADER_BYTES;

/// Light flag: evaluate analytical 2D soft shadows against visible occluder segments.
pub const LIGHT_2D_FLAG_CASTS_SHADOWS: u32 = 1 << 0;
/// Light flag: clip the 2D spotlight cone by a flat near plane at `near_dist` along its forward axis.
pub const LIGHT_2D_FLAG_FRUSTUM: u32 = 1 << 1;

/// Occluder cull mode: both faces cast shadows.
pub const OCCLUDER_2D_CULL_BOTH: u32 = 0;
/// Occluder cull mode: skip light-facing edges (keeps closed interiors lit, casts shadow behind).
pub const OCCLUDER_2D_CULL_FRONT: u32 = 1;
/// Occluder cull mode: skip back-facing edges (only light-facing edges cast shadows).
pub const OCCLUDER_2D_CULL_BACK: u32 = 2;
/// Bitmask for the cull mode stored in [`GpuOccluderSegment2d::flags`].
pub const OCCLUDER_2D_CULL_MASK: u32 = 0x3;

/// Default `Rgba16Float` HDR lightmap format.
pub const LIGHTMAP_2D_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// Per-pixel 2D lighting G-buffer format (`Rg32Uint`: `.x` = 32-bit light-layer mask, `.y` = 32-bit receiver occluder ID).
pub const LIGHT_LAYERS_2D_FORMAT: TextureFormat = TextureFormat::Rg32Uint;

/// Maximum occluder segments evaluated per light in [`Light2dTraceMode::Analytical`] mode.
pub const ANALYTICAL_MAX_OCCLUDERS_2D: u32 = 512;

/// GPU shadow-evaluation strategy for [`Light2dRenderer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Light2dTraceMode {
    /// Linear per-fragment loop over up to 512 occluder segments (`shaders/light_2d.slang`).
    #[default]
    Analytical,
    /// 2D BVH-accelerated ray-segment traversal (`shaders/light_2d_bvh.slang`) supporting
    /// thousands of occluder segments with exact soft-shadow penumbras.
    RayTracedBvh,
}

const DEFAULT_INITIAL_LIGHT_CAPACITY: usize = 64;
const DEFAULT_INITIAL_OCCLUDER_CAPACITY: usize = 256;
const DEFAULT_INITIAL_BVH_NODE_CAPACITY: usize = 512;

/// 80-byte GPU 2D light record matching `shaders/light_2d.slang`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuLight2d {
    /// `[x, y, radius, falloff]`
    pub pos_radius_falloff: [f32; 4],
    /// `[r, g, b, intensity]`
    pub color_intensity: [f32; 4],
    /// `[dir_x, dir_y, cos_inner, cos_outer]` (`cos_outer <= -1.0` for omnidirectional point light)
    pub cone_params: [f32; 4],
    /// `[height_z, shadow_softness]`
    pub height_softness: [f32; 2],
    /// Bitmask of `LIGHT_2D_FLAG_*`.
    pub flags: u32,
    /// Planar near-clip distance from the virtual apex along `cone_params.xy`
    /// (used when `LIGHT_2D_FLAG_FRUSTUM` is set; `0.0` otherwise).
    pub near_dist: f32,
    /// 32-bit shadow layer mask tested against `GpuOccluderSegment2d::shadow_layers`.
    pub shadow_mask: u32,
    /// Optional self-exclusion group ID (`0` = disabled; skips occluders with the same non-zero ID).
    pub shadow_group: u32,
    /// 32-bit light layer mask tested against per-pixel `light_layers` (`R32Uint` G-buffer).
    pub light_mask: u32,
    pub _pad: u32,
}

impl GpuLight2d {
    pub const STRIDE: usize = 80;

    /// Serializes this light into 80 little-endian bytes.
    #[inline]
    pub fn write_le_bytes(&self, dst: &mut Vec<u8>) {
        for v in self.pos_radius_falloff {
            dst.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.color_intensity {
            dst.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.cone_params {
            dst.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.height_softness {
            dst.extend_from_slice(&v.to_le_bytes());
        }
        dst.extend_from_slice(&self.flags.to_le_bytes());
        dst.extend_from_slice(&self.near_dist.to_le_bytes());
        dst.extend_from_slice(&self.shadow_mask.to_le_bytes());
        dst.extend_from_slice(&self.shadow_group.to_le_bytes());
        dst.extend_from_slice(&self.light_mask.to_le_bytes());
        dst.extend_from_slice(&self._pad.to_le_bytes());
    }
}

/// 32-byte GPU 2D shadow-casting line segment (`a -> b` in world space) with layer/cull/group metadata.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuOccluderSegment2d {
    pub a: [f32; 2],
    pub b: [f32; 2],
    /// 32-bit layer membership mask tested against `GpuLight2d::shadow_mask`.
    pub shadow_layers: u32,
    /// Bits `0..2` store `OCCLUDER_2D_CULL_*`.
    pub flags: u32,
    /// Optional self-exclusion group ID (`0` = disabled; skipped by lights with the same non-zero ID).
    pub shadow_group: u32,
    /// Per-entity receiver self-shadow exclusion ID (`0` = disabled; skipped by fragments with the same non-zero ID).
    pub occluder_id: u32,
}

impl GpuOccluderSegment2d {
    pub const STRIDE: usize = 32;

    #[inline]
    pub fn write_le_bytes(&self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.a[0].to_le_bytes());
        dst.extend_from_slice(&self.a[1].to_le_bytes());
        dst.extend_from_slice(&self.b[0].to_le_bytes());
        dst.extend_from_slice(&self.b[1].to_le_bytes());
        dst.extend_from_slice(&self.shadow_layers.to_le_bytes());
        dst.extend_from_slice(&self.flags.to_le_bytes());
        dst.extend_from_slice(&self.shadow_group.to_le_bytes());
        dst.extend_from_slice(&self.occluder_id.to_le_bytes());
    }
}

/// Per-frame 2D lighting pass payload attached to [`crate::Frame2dDraw`] when 2D lighting is active.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameLight2dData {
    pub ambient_clear: [f32; 4],
    pub ambient_light_mask: u32,
    pub use_light_layers: bool,
    pub exposure: f32,
    pub debug_view: LightingDebugView2d,
    pub light_pipeline: PipelineId,
    pub light_push_constants: [u8; 48],
    pub light_count: u32,
    pub occluder_buf: u32,
    pub occluder_count: u32,
    pub bvh_node_buf: u32,
    pub bvh_node_count: u32,
    pub composite_pipeline: PipelineId,
    pub composite_sampler: BindlessSamplerIndex,
}

/// Ring-buffered 2D lightmap & composite renderer.
pub struct Light2dRenderer {
    light_pipeline: PipelineId,
    light_bvh_pipeline: PipelineId,
    light_vs: ShaderModuleId,
    light_fs: ShaderModuleId,
    light_bvh_fs: ShaderModuleId,
    composite_pipeline: PipelineId,
    composite_vs: ShaderModuleId,
    composite_fs: ShaderModuleId,
    linear_sampler: SamplerId,
    linear_sampler_bindless: BindlessSamplerIndex,
    light_ring: RingStorageBuffer,
    occluder_ring: RingStorageBuffer,
    bvh_ring: RingStorageBuffer,
    light_staging: Vec<u8>,
    occluder_staging: Vec<u8>,
    bvh_staging: Vec<u8>,
    bvh_scratch: Bvh2dBuildScratch,
}

impl Light2dRenderer {
    /// Creates the additive `Rgba16Float` 2D light pipelines (analytical + BVH ray-traced),
    /// fullscreen composite pipeline targeting `output_format`, and ring storage buffers.
    pub fn new(engine: &mut GraphicsEngine, output_format: TextureFormat) -> RhiResult<Self> {
        let light_vs = engine.create_shader_asset(&builtin_shaders::light_2d_vs())?;
        let light_fs = engine.create_shader_asset(&builtin_shaders::light_2d_fs())?;
        let light_bvh_fs = engine.create_shader_asset(&builtin_shaders::light_2d_bvh_fs())?;
        let composite_vs = engine.create_shader_asset(&builtin_shaders::composite_2d_vs())?;
        let composite_fs = engine.create_shader_asset(&builtin_shaders::composite_2d_fs())?;

        // Pure additive blending onto Rgba16Float lightmap.
        let additive_blend = ColorBlendState {
            src_color: BlendFactor::One,
            dst_color: BlendFactor::One,
            color_op: BlendOp::Add,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::One,
            alpha_op: BlendOp::Add,
        };

        let mut light_desc = GraphicsPipelineDesc::new(light_vs);
        light_desc.label = Some("light_2d_additive".to_string());
        light_desc.fragment_shader = Some(light_fs);
        light_desc.topology = PrimitiveTopology::TriangleList;
        light_desc.cull_mode = CullMode::None;
        light_desc.front_face = FrontFace::CounterClockwise;
        light_desc.polygon_mode = PolygonMode::Fill;
        light_desc.depth_stencil = None;
        light_desc.color_targets = vec![ColorTargetState {
            format: LIGHTMAP_2D_FORMAT,
            blend: Some(additive_blend),
        }];
        light_desc.push_constant_bytes = builtin_shaders::LIGHT_2D_PUSH_CONSTANT_BYTES;
        let light_pipeline = engine.create_graphics_pipeline(&light_desc)?;

        let mut light_bvh_desc = light_desc;
        light_bvh_desc.label = Some("light_2d_bvh_additive".to_string());
        light_bvh_desc.fragment_shader = Some(light_bvh_fs);
        let light_bvh_pipeline = engine.create_graphics_pipeline(&light_bvh_desc)?;

        let mut comp_desc = GraphicsPipelineDesc::new(composite_vs);
        comp_desc.label = Some("composite_2d".to_string());
        comp_desc.fragment_shader = Some(composite_fs);
        comp_desc.topology = PrimitiveTopology::TriangleList;
        comp_desc.cull_mode = CullMode::None;
        comp_desc.front_face = FrontFace::CounterClockwise;
        comp_desc.polygon_mode = PolygonMode::Fill;
        comp_desc.depth_stencil = None;
        comp_desc.color_targets = vec![ColorTargetState::opaque(output_format)];
        comp_desc.push_constant_bytes = builtin_shaders::COMPOSITE_2D_PUSH_CONSTANT_BYTES;
        let composite_pipeline = engine.create_graphics_pipeline(&comp_desc)?;

        let linear_sampler =
            engine.create_sampler(&SamplerDesc::linear_clamp().with_label("light_2d_linear"))?;
        let linear_sampler_bindless = engine.sampler_bindless_index(linear_sampler)?;

        let light_bytes =
            SPRITE_2D_HEADER_BYTES + DEFAULT_INITIAL_LIGHT_CAPACITY * GpuLight2d::STRIDE;
        let light_ring = RingStorageBuffer::new(engine, light_bytes, "light_2d_buf")?;
        let occ_bytes = DEFAULT_INITIAL_OCCLUDER_CAPACITY * GpuOccluderSegment2d::STRIDE;
        let occluder_ring = RingStorageBuffer::new(engine, occ_bytes, "occluder_2d_buf")?;
        let bvh_bytes = DEFAULT_INITIAL_BVH_NODE_CAPACITY * GpuBvh2dNode::STRIDE;
        let bvh_ring = RingStorageBuffer::new(engine, bvh_bytes, "bvh_2d_buf")?;

        Ok(Self {
            light_pipeline,
            light_bvh_pipeline,
            light_vs,
            light_fs,
            light_bvh_fs,
            composite_pipeline,
            composite_vs,
            composite_fs,
            linear_sampler,
            linear_sampler_bindless,
            light_ring,
            occluder_ring,
            bvh_ring,
            light_staging: Vec::with_capacity(light_bytes),
            occluder_staging: Vec::with_capacity(occ_bytes),
            bvh_staging: Vec::with_capacity(bvh_bytes),
            bvh_scratch: Bvh2dBuildScratch::new(),
        })
    }

    /// Uploads the frame's 2D lights and occluder segments using [`Light2dTraceMode::Analytical`]
    /// and returns a [`FrameLight2dData`] packet ready for [`record_light_2d_pass`] and
    /// [`record_composite_2d_pass`].
    pub fn upload_and_build(
        &mut self,
        engine: &mut GraphicsEngine,
        view_proj: Mat4,
        ambient_rgb: [f32; 3],
        exposure: f32,
        lights: &[GpuLight2d],
        occluders: &[GpuOccluderSegment2d],
    ) -> RhiResult<FrameLight2dData> {
        self.upload_and_build_with_mode(
            engine,
            view_proj,
            ambient_rgb,
            exposure,
            lights,
            occluders,
            Light2dTraceMode::Analytical,
        )
    }

    /// Uploads the frame's 2D lights and occluder segments using the requested [`Light2dTraceMode`],
    /// building and uploading a flat 2D BVH when [`Light2dTraceMode::RayTracedBvh`] is active.
    pub fn upload_and_build_with_mode(
        &mut self,
        engine: &mut GraphicsEngine,
        view_proj: Mat4,
        ambient_rgb: [f32; 3],
        exposure: f32,
        lights: &[GpuLight2d],
        occluders: &[GpuOccluderSegment2d],
        mode: Light2dTraceMode,
    ) -> RhiResult<FrameLight2dData> {
        let mut light_pc = [0u8; 48];
        light_pc[32..36].copy_from_slice(&BindlessTextureIndex::INVALID.raw().to_le_bytes());
        let light_count = lights.len() as u32;
        let use_bvh = mode == Light2dTraceMode::RayTracedBvh && !occluders.is_empty();

        // Always build/upload the 2D BVH when RayTracedBvh is active and occluders exist,
        // even if `light_count == 0`, so 2D GI can reuse the same BVH for wall rasterization.
        let (occ_buf_idx, occ_count, bvh_buf_idx, bvh_node_count) = if use_bvh {
            self.bvh_scratch.build(occluders);
            self.occluder_staging.clear();
            self.occluder_staging.reserve(
                self.bvh_scratch.ordered_occluders.len() * GpuOccluderSegment2d::STRIDE,
            );
            for seg in &self.bvh_scratch.ordered_occluders {
                seg.write_le_bytes(&mut self.occluder_staging);
            }
            let occ_idx = self.occluder_ring.write_next(engine, &self.occluder_staging)?;

            self.bvh_staging.clear();
            self.bvh_staging
                .reserve(self.bvh_scratch.nodes.len() * GpuBvh2dNode::STRIDE);
            for node in &self.bvh_scratch.nodes {
                node.write_le_bytes(&mut self.bvh_staging);
            }
            let bvh_idx = self.bvh_ring.write_next(engine, &self.bvh_staging)?;
            (
                occ_idx,
                self.bvh_scratch.ordered_occluders.len() as u32,
                bvh_idx,
                self.bvh_scratch.nodes.len() as u32,
            )
        } else if light_count > 0 && !occluders.is_empty() {
            self.occluder_staging.clear();
            self.occluder_staging
                .reserve(occluders.len() * GpuOccluderSegment2d::STRIDE);
            for seg in occluders {
                seg.write_le_bytes(&mut self.occluder_staging);
            }
            let occ_idx = self.occluder_ring.write_next(engine, &self.occluder_staging)?;
            (
                occ_idx,
                occluders.len() as u32,
                BindlessStorageBufferIndex::INVALID,
                0u32,
            )
        } else {
            (
                BindlessStorageBufferIndex::INVALID,
                0u32,
                BindlessStorageBufferIndex::INVALID,
                0u32,
            )
        };

        if light_count > 0 {
            let total_light_bytes =
                SPRITE_2D_HEADER_BYTES + lights.len() * GpuLight2d::STRIDE;
            self.light_staging.clear();
            self.light_staging.reserve(total_light_bytes);
            for col in view_proj.to_cols_array_2d() {
                for v in col {
                    self.light_staging.extend_from_slice(&v.to_le_bytes());
                }
            }
            for light in lights {
                light.write_le_bytes(&mut self.light_staging);
            }
            let light_buf_idx = self.light_ring.write_next(engine, &self.light_staging)?;

            let header_offset: u32 = 0;
            let light_base_offset: u32 = SPRITE_2D_HEADER_BYTES as u32;
            let base_light: u32 = 0;

            light_pc[0..4].copy_from_slice(&light_buf_idx.raw().to_le_bytes());
            light_pc[4..8].copy_from_slice(&occ_buf_idx.raw().to_le_bytes());
            light_pc[8..12].copy_from_slice(&occ_count.to_le_bytes());
            light_pc[12..16].copy_from_slice(&header_offset.to_le_bytes());
            light_pc[16..20].copy_from_slice(&light_base_offset.to_le_bytes());
            light_pc[20..24].copy_from_slice(&base_light.to_le_bytes());
            light_pc[24..28].copy_from_slice(&bvh_buf_idx.raw().to_le_bytes());
            light_pc[28..32].copy_from_slice(&bvh_node_count.to_le_bytes());
        }

        Ok(FrameLight2dData {
            ambient_clear: [ambient_rgb[0], ambient_rgb[1], ambient_rgb[2], 1.0],
            ambient_light_mask: u32::MAX,
            use_light_layers: false,
            exposure: exposure.max(0.0),
            debug_view: LightingDebugView2d::Final,
            light_pipeline: if use_bvh {
                self.light_bvh_pipeline
            } else {
                self.light_pipeline
            },
            light_push_constants: light_pc,
            light_count,
            occluder_buf: occ_buf_idx.raw(),
            occluder_count: occ_count,
            bvh_node_buf: bvh_buf_idx.raw(),
            bvh_node_count,
            composite_pipeline: self.composite_pipeline,
            composite_sampler: self.linear_sampler_bindless,
        })
    }

    /// Retires all GPU resources owned by this renderer.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        self.light_ring.retire(engine)?;
        self.occluder_ring.retire(engine)?;
        self.bvh_ring.retire(engine)?;
        engine.retire_sampler(self.linear_sampler)?;
        engine.retire_graphics_pipeline(self.light_pipeline)?;
        engine.retire_graphics_pipeline(self.light_bvh_pipeline)?;
        engine.retire_graphics_pipeline(self.composite_pipeline)?;
        engine.retire_shader_module(self.light_vs)?;
        engine.retire_shader_module(self.light_fs)?;
        engine.retire_shader_module(self.light_bvh_fs)?;
        engine.retire_shader_module(self.composite_vs)?;
        engine.retire_shader_module(self.composite_fs)?;
        Ok(())
    }
}

/// Appends the additive 2D lightmap accumulation pass onto `lightmap_target` (`Rgba16Float`).
pub fn record_light_2d_pass(
    graph: &mut RenderGraph,
    lightmap_target: GraphTexture,
    dimensions: (u32, u32),
    light_data: FrameLight2dData,
) {
    record_light_2d_pass_with_layers(graph, lightmap_target, None, dimensions, light_data);
}

/// Appends the additive 2D lightmap accumulation pass onto `lightmap_target` (`Rgba16Float`),
/// optionally reading a per-pixel `R32Uint` `light_layers_tex` G-buffer for early-out layer culling.
pub fn record_light_2d_pass_with_layers(
    graph: &mut RenderGraph,
    lightmap_target: GraphTexture,
    light_layers_tex: Option<GraphTexture>,
    dimensions: (u32, u32),
    light_data: FrameLight2dData,
) {
    let width = dimensions.0.max(1);
    let height = dimensions.1.max(1);
    let clear_color = if light_layers_tex.is_some() {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        light_data.ambient_clear
    };

    graph.add_render_pass("light_2d", |pass| {
        pass.weight((light_data.light_count * 2).max(15));
        if let Some(layers_tex) = light_layers_tex {
            pass.read_texture(layers_tex);
        }
        pass.write_color(lightmap_target, LoadOp::Clear(clear_color), StoreOp::Store);
        move |encoder, resources| {
            let vp = Viewport::new(0.0, 0.0, width as f32, height as f32);
            let sc = ScissorRect::new(0, 0, width, height);
            encoder.set_viewport(vp);
            encoder.set_scissor(sc);
            if light_data.light_count > 0 {
                let layers_idx = light_layers_tex
                    .and_then(|t| resources.texture_sampled_index(t))
                    .unwrap_or(BindlessTextureIndex::INVALID);
                let mut pc = light_data.light_push_constants;
                pc[32..36].copy_from_slice(&layers_idx.raw().to_le_bytes());
                encoder.set_pipeline(light_data.light_pipeline);
                encoder.set_push_constants(&pc);
                encoder.draw(6, light_data.light_count, 0, 0);
            }
        }
    });
}

/// Appends the fullscreen composite pass multiplying `albedo_tex` by `lightmap_tex` into `dst_target`.
pub fn record_composite_2d_pass(
    graph: &mut RenderGraph,
    albedo_tex: GraphTexture,
    lightmap_tex: GraphTexture,
    dst_target: GraphTexture,
    dimensions: (u32, u32),
    light_data: FrameLight2dData,
) {
    record_composite_2d_pass_with_layers(
        graph,
        albedo_tex,
        lightmap_tex,
        None,
        dst_target,
        dimensions,
        light_data,
    );
}

/// Appends the fullscreen composite pass multiplying `albedo_tex` by `lightmap_tex` into `dst_target`,
/// optionally reading a per-pixel `R32Uint` `light_layers_tex` G-buffer for unlit passthrough
/// (`pixel_layers == 0`) and masked ambient illumination (`ambient_light_mask`).
pub fn record_composite_2d_pass_with_layers(
    graph: &mut RenderGraph,
    albedo_tex: GraphTexture,
    lightmap_tex: GraphTexture,
    light_layers_tex: Option<GraphTexture>,
    dst_target: GraphTexture,
    dimensions: (u32, u32),
    light_data: FrameLight2dData,
) {
    let width = dimensions.0.max(1);
    let height = dimensions.1.max(1);

    graph.add_render_pass("composite_2d", |pass| {
        pass.weight(15);
        pass.read_texture(albedo_tex);
        pass.read_texture(lightmap_tex);
        if let Some(layers_tex) = light_layers_tex {
            pass.read_texture(layers_tex);
        }
        pass.write_color(dst_target, LoadOp::DontCare, StoreOp::Store);
        move |encoder, resources| {
            let albedo_idx = resources
                .texture_sampled_index(albedo_tex)
                .unwrap_or(BindlessTextureIndex::INVALID);
            let light_idx = resources
                .texture_sampled_index(lightmap_tex)
                .unwrap_or(BindlessTextureIndex::INVALID);
            let layers_idx = light_layers_tex
                .and_then(|t| resources.texture_sampled_index(t))
                .unwrap_or(BindlessTextureIndex::INVALID);
            encoder.set_viewport(Viewport::new(0.0, 0.0, width as f32, height as f32));
            encoder.set_scissor(ScissorRect::new(0, 0, width, height));
            encoder.set_pipeline(light_data.composite_pipeline);

            let mut pc = [0u8; 48];
            pc[0..4].copy_from_slice(&albedo_idx.raw().to_le_bytes());
            pc[4..8].copy_from_slice(&light_idx.raw().to_le_bytes());
            pc[8..12].copy_from_slice(&light_data.composite_sampler.raw().to_le_bytes());
            pc[12..16].copy_from_slice(&light_data.exposure.to_le_bytes());
            pc[16..20].copy_from_slice(&(light_data.debug_view as u32).to_le_bytes());
            pc[20..24].copy_from_slice(&layers_idx.raw().to_le_bytes());
            pc[24..28].copy_from_slice(&light_data.ambient_light_mask.to_le_bytes());
            pc[32..36].copy_from_slice(&light_data.ambient_clear[0].to_le_bytes());
            pc[36..40].copy_from_slice(&light_data.ambient_clear[1].to_le_bytes());
            pc[40..44].copy_from_slice(&light_data.ambient_clear[2].to_le_bytes());
            encoder.set_push_constants(&pc);
            encoder.draw(3, 1, 0, 0);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GraphicsConfig;
    use replicant_rhi::{TextureDesc, TextureDimension, TextureUsage};

    #[test]
    fn gpu_light_and_occluder_sizes_match_slang_layout() {
        assert_eq!(std::mem::size_of::<GpuLight2d>(), 80);
        assert_eq!(std::mem::size_of::<GpuOccluderSegment2d>(), 32);
    }

    #[test]
    fn light_2d_renderer_boots_uploads_and_encodes_passes_on_headless_gpu() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "light_2d_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let mut renderer = Light2dRenderer::new(&mut engine, TextureFormat::Rgba8Unorm).unwrap();
        let lights = vec![
            GpuLight2d {
                pos_radius_falloff: [0.0, 0.0, 5.0, 2.0],
                color_intensity: [1.0, 0.8, 0.5, 2.0],
                cone_params: [1.0, 0.0, -1.0, -2.0],
                height_softness: [0.5, 0.15],
                flags: LIGHT_2D_FLAG_CASTS_SHADOWS,
                near_dist: 0.0,
                shadow_mask: u32::MAX,
                shadow_group: 0,
                light_mask: u32::MAX,
                _pad: 0,
            },
            GpuLight2d {
                pos_radius_falloff: [-1.0, 0.5, 8.0, 1.8],
                color_intensity: [1.0, 0.96, 0.86, 2.5],
                cone_params: [
                    1.0,
                    0.0,
                    15.0_f32.to_radians().cos(),
                    35.0_f32.to_radians().cos(),
                ],
                height_softness: [0.5, 0.12],
                flags: LIGHT_2D_FLAG_CASTS_SHADOWS,
                near_dist: 0.0,
                shadow_mask: u32::MAX,
                shadow_group: 0,
                light_mask: u32::MAX,
                _pad: 0,
            },
            GpuLight2d {
                pos_radius_falloff: [-2.0, -0.5, 9.5, 2.0],
                color_intensity: [0.85, 0.95, 1.0, 2.2],
                cone_params: [
                    1.0,
                    0.0,
                    10.0_f32.to_radians().cos(),
                    25.0_f32.to_radians().cos(),
                ],
                height_softness: [0.5, 0.10],
                flags: LIGHT_2D_FLAG_CASTS_SHADOWS | LIGHT_2D_FLAG_FRUSTUM,
                near_dist: 1.5,
                shadow_mask: u32::MAX,
                shadow_group: 0,
                light_mask: u32::MAX,
                _pad: 0,
            },
        ];
        let occluders = vec![GpuOccluderSegment2d {
            a: [-1.0, 1.0],
            b: [1.0, 1.0],
            shadow_layers: 1,
            flags: OCCLUDER_2D_CULL_FRONT,
            shadow_group: 0,
            occluder_id: 0,
        }];

        let data = renderer
            .upload_and_build(&mut engine, Mat4::IDENTITY, [0.1, 0.12, 0.18], 1.0, &lights, &occluders)
            .unwrap();
        assert_eq!(data.light_count, 3);

        let mut graph = RenderGraph::new();
        let albedo = graph.create_transient_texture(TextureDesc {
            label: Some("albedo".to_string()),
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
            dimension: TextureDimension::D2,
        });
        let lightmap = graph.create_transient_texture(TextureDesc {
            label: Some("lightmap".to_string()),
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: LIGHTMAP_2D_FORMAT,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
            dimension: TextureDimension::D2,
        });
        let output = graph.create_color_target("out", 64, 64, TextureFormat::Rgba8Unorm);

        // Seed albedo pass so graph has a writer for albedo.
        graph.add_render_pass("albedo_clear", |pass| {
            pass.write_color(albedo, LoadOp::Clear([0.5, 0.5, 0.5, 1.0]), StoreOp::Store);
            move |_enc, _res| {}
        });
        record_light_2d_pass(&mut graph, lightmap, (64, 64), data);
        record_composite_2d_pass(&mut graph, albedo, lightmap, output, (64, 64), data);

        let compiled = graph.compile();
        assert_eq!(compiled.pass_count(), 3);
        let (_cmd, transient) = compiled.encode(&mut engine.device).unwrap();
        transient.release(&mut engine.device).unwrap();

        // Also exercise RayTracedBvh mode with > 512 occluder segments.
        let many_occluders: Vec<GpuOccluderSegment2d> = (0..600)
            .map(|i| {
                let x = (i as f32) * 0.05 - 15.0;
                GpuOccluderSegment2d {
                    a: [x, 1.0],
                    b: [x + 0.04, 1.2],
                    shadow_layers: 1,
                    flags: OCCLUDER_2D_CULL_FRONT,
                    shadow_group: 0,
                    occluder_id: 0,
                }
            })
            .collect();
        let bvh_data = renderer
            .upload_and_build_with_mode(
                &mut engine,
                Mat4::IDENTITY,
                [0.1, 0.12, 0.18],
                1.0,
                &lights,
                &many_occluders,
                Light2dTraceMode::RayTracedBvh,
            )
            .unwrap();
        assert_eq!(bvh_data.light_count, 3);
        assert_ne!(bvh_data.light_pipeline, data.light_pipeline);

        let mut bvh_graph = RenderGraph::new();
        let bvh_lightmap = bvh_graph.create_transient_texture(TextureDesc {
            label: Some("bvh_lightmap".to_string()),
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: LIGHTMAP_2D_FORMAT,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
            dimension: TextureDimension::D2,
        });
        record_light_2d_pass(&mut bvh_graph, bvh_lightmap, (64, 64), bvh_data);
        let compiled_bvh = bvh_graph.compile();
        let (_cmd2, transient2) = compiled_bvh.encode(&mut engine.device).unwrap();
        transient2.release(&mut engine.device).unwrap();

        renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn light_2d_mrt_light_layers_encodes_on_headless_gpu() {
        use crate::color::Color;
        use crate::sprite_2d::{
            BlendMode2d, Frame2dDraw, GpuSpriteInstance, Sprite2dBatch, Sprite2dRenderer,
            record_2d_lit_pass_mrt,
        };
        use glam::Vec2;

        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "light_2d_layers_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let mut sprite_renderer =
            Sprite2dRenderer::new(&mut engine, TextureFormat::Rgba8Unorm).unwrap();
        let mut light_renderer =
            Light2dRenderer::new(&mut engine, TextureFormat::Rgba8Unorm).unwrap();

        let mut unlit_inst = GpuSpriteInstance::from_world_matrix(
            Mat4::IDENTITY,
            Vec2::new(2.0, 2.0),
            Vec2::splat(0.5),
            [0.0, 0.0],
            [1.0, 1.0],
            Color::WHITE,
            0,
            None,
            sprite_renderer.nearest_sampler_bindless(),
        );
        unlit_inst.light_layers = 0;

        let mut layer1_inst = unlit_inst;
        layer1_inst.light_layers = 1 << 1;

        let instances = [unlit_inst, layer1_inst];
        let batches = [Sprite2dBatch {
            blend: BlendMode2d::Alpha,
            scissor: None,
            first_instance: 0,
            instance_count: 2,
            sort_key: 0,
        }];
        let mut frame_2d = Frame2dDraw::new();
        sprite_renderer
            .upload_and_emit_split_with_mrt(
                &mut engine,
                Mat4::IDENTITY,
                &instances,
                &batches,
                &[],
                true,
                &mut frame_2d,
            )
            .unwrap();

        let lights = [GpuLight2d {
            pos_radius_falloff: [0.0, 0.0, 5.0, 2.0],
            color_intensity: [1.0, 0.5, 0.25, 2.0],
            cone_params: [1.0, 0.0, -1.0, -2.0],
            height_softness: [0.5, 0.1],
            flags: LIGHT_2D_FLAG_CASTS_SHADOWS,
            near_dist: 0.0,
            shadow_mask: u32::MAX,
            shadow_group: 0,
            light_mask: 1 << 1,
            _pad: 0,
        }];
        let mut data = light_renderer
            .upload_and_build(
                &mut engine,
                Mat4::IDENTITY,
                [0.1, 0.1, 0.1],
                1.0,
                &lights,
                &[],
            )
            .unwrap();
        data.ambient_light_mask = 1 << 1;
        data.use_light_layers = true;

        let mut graph = RenderGraph::new();
        let albedo = graph.create_transient_texture(TextureDesc {
            label: Some("albedo".to_string()),
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
            dimension: TextureDimension::D2,
        });
        let light_layers = graph.create_transient_texture(TextureDesc {
            label: Some("light_layers".to_string()),
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: LIGHT_LAYERS_2D_FORMAT,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
            dimension: TextureDimension::D2,
        });
        let lightmap = graph.create_transient_texture(TextureDesc {
            label: Some("lightmap".to_string()),
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: LIGHTMAP_2D_FORMAT,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
            dimension: TextureDimension::D2,
        });
        let output = graph.create_color_target("out", 64, 64, TextureFormat::Rgba8Unorm);

        record_2d_lit_pass_mrt(
            &mut graph,
            albedo,
            light_layers,
            (64, 64),
            &frame_2d,
            LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
        );
        record_light_2d_pass_with_layers(&mut graph, lightmap, Some(light_layers), (64, 64), data);
        record_composite_2d_pass_with_layers(
            &mut graph,
            albedo,
            lightmap,
            Some(light_layers),
            output,
            (64, 64),
            data,
        );

        let compiled = graph.compile();
        assert_eq!(compiled.pass_count(), 3);
        let (_cmd, transient) = compiled.encode(&mut engine.device).unwrap();
        transient.release(&mut engine.device).unwrap();

        light_renderer.retire(&mut engine).unwrap();
        sprite_renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn light_2d_receiver_occluder_id_prevents_self_shadowing() {
        use crate::color::Color;
        use crate::sprite_2d::{
            BlendMode2d, Frame2dDraw, GpuSpriteInstance, Sprite2dBatch, Sprite2dRenderer,
            record_2d_lit_pass_mrt,
        };
        use glam::{Vec2, Vec3};
        use replicant_rhi::{
            BufferDesc, BufferTextureCopy, BufferUsage, CommandEncoder, MemoryLocation,
            ResourceState,
        };

        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "light_2d_self_shadow_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let mut sprite_renderer =
            Sprite2dRenderer::new(&mut engine, TextureFormat::Rgba8Unorm).unwrap();
        let mut light_renderer =
            Light2dRenderer::new(&mut engine, TextureFormat::Rgba8Unorm).unwrap();

        // Ortho view covering world X in [-4, 4], Y in [-4, 4] on a 64x64 target.
        let view_proj = Mat4::orthographic_rh(-4.0, 4.0, -4.0, 4.0, -1.0, 1.0);
        let width = 64u32;
        let height = 64u32;

        // Sprite A centered at x = 0.0 (width 2.0, x in [-1, 1]) with occluder_id = 42.
        let mut sprite_a = GpuSpriteInstance::from_world_matrix(
            Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0)),
            Vec2::new(2.0, 2.0),
            Vec2::splat(0.5),
            [0.0, 0.0],
            [1.0, 1.0],
            Color::WHITE,
            0,
            None,
            sprite_renderer.nearest_sampler_bindless(),
        );
        sprite_a.occluder_id = 42;

        // Sprite B centered at x = 2.5 (width 2.0, x in [1.5, 3.5]) with occluder_id = 99.
        let mut sprite_b = GpuSpriteInstance::from_world_matrix(
            Mat4::from_translation(Vec3::new(2.5, 0.0, 0.0)),
            Vec2::new(2.0, 2.0),
            Vec2::splat(0.5),
            [0.0, 0.0],
            [1.0, 1.0],
            Color::WHITE,
            0,
            None,
            sprite_renderer.nearest_sampler_bindless(),
        );
        sprite_b.occluder_id = 99;

        let instances = [sprite_a, sprite_b];
        let batches = [Sprite2dBatch {
            blend: BlendMode2d::Alpha,
            scissor: None,
            first_instance: 0,
            instance_count: 2,
            sort_key: 0,
        }];

        // Light on the left at x = -3.0 with large radius and hard shadows.
        let lights = [GpuLight2d {
            pos_radius_falloff: [-3.0, 0.0, 12.0, 1.0],
            color_intensity: [1.0, 1.0, 1.0, 4.0],
            cone_params: [1.0, 0.0, -1.0, -2.0],
            height_softness: [0.5, 0.0],
            flags: LIGHT_2D_FLAG_CASTS_SHADOWS,
            near_dist: 0.0,
            shadow_mask: u32::MAX,
            shadow_group: 0,
            light_mask: u32::MAX,
            _pad: 0,
        }];

        // Vertical occluder segment at x = -0.5 belonging to Sprite A (occluder_id = 42).
        // It sits between the light (-3.0) and both Sprite A's center (0.0) and Sprite B (2.5).
        let occluders = [GpuOccluderSegment2d {
            a: [-0.5, -2.0],
            b: [-0.5, 2.0],
            shadow_layers: 1,
            flags: OCCLUDER_2D_CULL_BOTH,
            shadow_group: 0,
            occluder_id: 42,
        }];

        for mode in [Light2dTraceMode::Analytical, Light2dTraceMode::RayTracedBvh] {
            let mut frame_2d = Frame2dDraw::new();
            sprite_renderer
                .upload_and_emit_split_with_mrt(
                    &mut engine,
                    view_proj,
                    &instances,
                    &batches,
                    &[],
                    true,
                    &mut frame_2d,
                )
                .unwrap();

            let mut data = light_renderer
                .upload_and_build_with_mode(
                    &mut engine,
                    view_proj,
                    [0.0, 0.0, 0.0],
                    1.0,
                    &lights,
                    &occluders,
                    mode,
                )
                .unwrap();
            data.use_light_layers = true;

            let out_tex = engine
                .create_texture(TextureDesc::d2(
                    Some("self_shadow_out".to_string()),
                    width,
                    height,
                    TextureFormat::Rgba8Unorm,
                    TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
                ))
                .unwrap();

            let mut graph = RenderGraph::new();
            let albedo = graph.create_transient_texture(TextureDesc {
                label: Some("albedo".to_string()),
                width,
                height,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                dimension: TextureDimension::D2,
            });
            let light_layers = graph.create_transient_texture(TextureDesc {
                label: Some("light_layers".to_string()),
                width,
                height,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: LIGHT_LAYERS_2D_FORMAT,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                dimension: TextureDimension::D2,
            });
            let lightmap = graph.create_transient_texture(TextureDesc {
                label: Some("lightmap".to_string()),
                width,
                height,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: LIGHTMAP_2D_FORMAT,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                dimension: TextureDimension::D2,
            });
            let g_out = graph.import_texture_with_final_state(
                out_tex,
                ResourceState::Undefined,
                ResourceState::CopySrc,
            );

            record_2d_lit_pass_mrt(
                &mut graph,
                albedo,
                light_layers,
                (width, height),
                &frame_2d,
                LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
            );
            record_light_2d_pass_with_layers(
                &mut graph,
                lightmap,
                Some(light_layers),
                (width, height),
                data,
            );
            record_composite_2d_pass_with_layers(
                &mut graph,
                albedo,
                lightmap,
                Some(light_layers),
                g_out,
                (width, height),
                data,
            );

            let compiled = graph.compile();
            let (render_cmd, transient) = compiled.encode(&mut engine.device).unwrap();

            let byte_count = (width * height * 4) as usize;
            let readback = engine
                .create_buffer(BufferDesc {
                    label: Some("self_shadow_rb".to_string()),
                    size_bytes: byte_count as u64,
                    usage: BufferUsage::COPY_DST,
                    memory: MemoryLocation::GpuToCpu,
                })
                .unwrap();

            let mut copy_enc = CommandEncoder::new(engine.active_backend());
            {
                let mut xfer = copy_enc.begin_transfer_pass();
                xfer.copy_texture_to_buffer(
                    out_tex,
                    readback,
                    BufferTextureCopy::full_2d(width, height),
                );
            }
            engine
                .device
                .submit(&[render_cmd, copy_enc.finish()], None)
                .unwrap();
            engine.wait_idle().unwrap();
            transient.release(&mut engine.device).unwrap();

            let mut raw = vec![0u8; byte_count];
            engine.read_buffer(readback, 0, &mut raw).unwrap();
            let px_r = |x: u32, y: u32| raw[((y * width + x) * 4) as usize];

            // World x=0.0 -> px x=32, y=32 (Sprite A, occluder_id=42): must stay brightly lit!
            let sprite_a_r = px_r(32, 32);
            // World x=2.5 -> px x=52, y=32 (Sprite B, occluder_id=99): must be shadowed by Sprite A!
            let sprite_b_r = px_r(52, 32);

            assert!(
                sprite_a_r > 150,
                "mode={mode:?}: Sprite A must not self-shadow (expected >150, got {sprite_a_r})"
            );
            assert!(
                sprite_b_r < 20,
                "mode={mode:?}: Sprite B must be shadowed by Sprite A's occluder (expected <20, got {sprite_b_r})"
            );

            engine.retire_buffer(readback).unwrap();
            engine.retire_texture(out_tex).unwrap();
        }

        light_renderer.retire(&mut engine).unwrap();
        sprite_renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }
}
