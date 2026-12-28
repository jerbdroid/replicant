//! 2D Global Illumination renderer (JFA → 2D SDF → Radiance Cascades) for Replicant.
//!
//! Runs as a sequence of `RenderGraph` compute passes followed by a fullscreen resolve/apply
//! pass that adds HDR indirect irradiance onto the `Rgba16Float` 2D lightmap.

use glam::Mat4;
use replicant_rhi::{
    BindlessSamplerIndex, BindlessStorageBufferIndex, BindlessStorageTextureIndex,
    BindlessTextureIndex, BlendFactor, BlendOp, ColorBlendState, ColorTargetState,
    ComputePipelineDesc, CullMode, FrontFace, GraphicsPipelineDesc, LoadOp, PipelineId,
    PolygonMode, PrimitiveTopology, ResourceState, RhiResult, SamplerDesc, SamplerId, ScissorRect,
    ShaderModuleId, StoreOp, TextureDesc, TextureDimension, TextureFormat, TextureId, TextureUsage,
    Viewport,
};

use crate::GraphicsEngine;
use crate::graph::{GraphTexture, RenderGraph};
use crate::light_2d::LIGHTMAP_2D_FORMAT;
use crate::material::builtin_shaders;
use crate::ring_buffer::RingStorageBuffer;

/// Byte size of `Gi2dSeedHeader` prepended before `GpuEmissive2d` records in `gi_2d_seed.slang`.
pub const GI_2D_SEED_HEADER_BYTES: usize = 192;

/// Byte size of `Optics2dHeader` prepended before `GpuOptics2d` records in `optics_2d.slang`.
pub const OPTICS_2D_HEADER_BYTES: usize = 80;

/// Default initial emitter capacity per ring-buffered frame slot.
const DEFAULT_INITIAL_EMITTER_CAPACITY: usize = 128;

/// Default initial optics shape capacity per ring-buffered frame slot.
const DEFAULT_INITIAL_OPTICS_CAPACITY: usize = 64;

/// Debug visualization modes for the 2D lighting / GI / optics pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum LightingDebugView2d {
    /// Normal composited 2D scene (`albedo * (direct + GI) * exposure`).
    #[default]
    Final = 0,
    /// Direct 2D lightmap only (without albedo multiply or GI).
    DirectLightmap = 1,
    /// Padded emissive + occluder mask (`emissive_mask` buffer).
    EmissiveMask = 2,
    /// 2D Euclidean distance field built from JFA (`sdf_2d` buffer).
    Sdf2d = 3,
    /// Resolved 2D Radiance Cascades GI irradiance only.
    GiIrradiance = 4,
    /// 2D reflection / refraction mask (`R = reflectivity, G = IOR, B = normal.x`).
    OpticsMask = 5,
}

impl LightingDebugView2d {
    pub const ALL: [Self; 6] = [
        Self::Final,
        Self::DirectLightmap,
        Self::EmissiveMask,
        Self::Sdf2d,
        Self::GiIrradiance,
        Self::OpticsMask,
    ];

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Final => "Final",
            Self::DirectLightmap => "Direct Light",
            Self::EmissiveMask => "Emissive Mask",
            Self::Sdf2d => "2D SDF",
            Self::GiIrradiance => "GI Irradiance",
            Self::OpticsMask => "Optics Mask",
        }
    }

    #[inline]
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Final => Self::DirectLightmap,
            Self::DirectLightmap => Self::EmissiveMask,
            Self::EmissiveMask => Self::Sdf2d,
            Self::Sdf2d => Self::GiIrradiance,
            Self::GiIrradiance => Self::OpticsMask,
            Self::OpticsMask => Self::Final,
        }
    }
}

/// 48-byte GPU emissive 2D shape record matching `shaders/gi_2d_seed.slang`.
///
/// Layout:
/// - `offset  0`: `float4(pos_x, pos_y, cos_rot, sin_rot)`
/// - `offset 16`: `float4(half_w, half_h, param0, asfloat(shape_kind))`
/// - `offset 32`: `float4(r, g, b, opacity)`
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuEmissive2d {
    pub pos_rot: [f32; 4],
    pub half_w: f32,
    pub half_h: f32,
    pub param0: f32,
    pub shape_kind: u32,
    pub emissive_rgba: [f32; 4],
}

impl GpuEmissive2d {
    pub const STRIDE: usize = 48;

    #[inline]
    pub fn write_le_bytes(&self, dst: &mut Vec<u8>) {
        for v in self.pos_rot {
            dst.extend_from_slice(&v.to_le_bytes());
        }
        dst.extend_from_slice(&self.half_w.to_le_bytes());
        dst.extend_from_slice(&self.half_h.to_le_bytes());
        dst.extend_from_slice(&self.param0.to_le_bytes());
        dst.extend_from_slice(&self.shape_kind.to_le_bytes());
        for v in self.emissive_rgba {
            dst.extend_from_slice(&v.to_le_bytes());
        }
    }
}

/// 48-byte GPU reflective/refractive 2D shape record matching `shaders/optics_2d.slang`.
///
/// Layout:
/// - `offset  0`: `float4(pos_x, pos_y, cos_rot, sin_rot)`
/// - `offset 16`: `float4(half_w, half_h, param0, asfloat(shape_kind))`
/// - `offset 32`: `float4(reflectivity, ior, _pad0, _pad1)`
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuOptics2d {
    pub pos_rot: [f32; 4],
    pub half_w: f32,
    pub half_h: f32,
    pub param0: f32,
    pub shape_kind: u32,
    pub reflectivity: f32,
    pub ior: f32,
    pub _pad: [f32; 2],
}

impl GpuOptics2d {
    pub const STRIDE: usize = 48;

    #[inline]
    pub fn write_le_bytes(&self, dst: &mut Vec<u8>) {
        for v in self.pos_rot {
            dst.extend_from_slice(&v.to_le_bytes());
        }
        dst.extend_from_slice(&self.half_w.to_le_bytes());
        dst.extend_from_slice(&self.half_h.to_le_bytes());
        dst.extend_from_slice(&self.param0.to_le_bytes());
        dst.extend_from_slice(&self.shape_kind.to_le_bytes());
        dst.extend_from_slice(&self.reflectivity.to_le_bytes());
        dst.extend_from_slice(&self.ior.to_le_bytes());
        dst.extend_from_slice(&self._pad[0].to_le_bytes());
        dst.extend_from_slice(&self._pad[1].to_le_bytes());
    }
}

/// Per-frame 2D optics pass payload attached to [`crate::Frame2dDraw`] when reflection/refraction
/// is active.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameOptics2dData {
    pub optics_buf: BindlessStorageBufferIndex,
    pub optics_count: u32,
    pub gi_width: u32,
    pub gi_height: u32,
    pub debug_view: LightingDebugView2d,
    pub optics_pipeline: PipelineId,
    pub linear_sampler: BindlessSamplerIndex,
}

/// Parameters controlling a single frame's 2D GI compute pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gi2dUploadParams {
    pub view_proj: Mat4,
    pub scene_dims: (u32, u32),
    pub resolution_scale: f32,
    pub cascade_count: u32,
    pub viewport_padding_px: f32,
    pub enable_multi_bounce: bool,
    pub bounce_intensity: f32,
    pub history_epoch: u64,
    pub occluder_buf: u32,
    pub occluder_count: u32,
    pub bvh_node_buf: u32,
    pub bvh_node_count: u32,
    pub debug_view: LightingDebugView2d,
}

/// Per-frame 2D GI pass payload attached to [`crate::Frame2dDraw`] when RayTraced GI is active.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameGi2dData {
    pub gi_buf: BindlessStorageBufferIndex,
    pub gi_width: u32,
    pub gi_height: u32,
    pub cascade_count: u32,
    pub pad_uv_x: f32,
    pub pad_uv_y: f32,
    pub debug_view: LightingDebugView2d,
    pub prev_history_tex: Option<TextureId>,
    pub curr_history_tex: Option<TextureId>,
    pub seed_pipeline: PipelineId,
    pub jfa_pipeline: PipelineId,
    pub sdf_pipeline: PipelineId,
    pub cascades_pipeline: PipelineId,
    pub history_pipeline: PipelineId,
    pub apply_additive_pipeline: PipelineId,
    pub apply_opaque_pipeline: PipelineId,
    pub linear_sampler: BindlessSamplerIndex,
}

/// Ring-buffered 2D GI renderer (JFA → 2D SDF → Radiance Cascades + multi-bounce history + optics).
pub struct Gi2dRenderer {
    seed_pipeline: PipelineId,
    jfa_pipeline: PipelineId,
    sdf_pipeline: PipelineId,
    cascades_pipeline: PipelineId,
    history_pipeline: PipelineId,
    apply_additive_pipeline: PipelineId,
    apply_opaque_pipeline: PipelineId,
    optics_pipeline: PipelineId,
    seed_cs: ShaderModuleId,
    jfa_cs: ShaderModuleId,
    sdf_cs: ShaderModuleId,
    cascades_cs: ShaderModuleId,
    history_cs: ShaderModuleId,
    apply_vs: ShaderModuleId,
    apply_fs: ShaderModuleId,
    optics_fs: ShaderModuleId,
    linear_sampler: SamplerId,
    linear_sampler_bindless: BindlessSamplerIndex,
    gi_ring: RingStorageBuffer,
    gi_staging: Vec<u8>,
    optics_ring: RingStorageBuffer,
    optics_staging: Vec<u8>,
    history_textures: Option<[TextureId; 2]>,
    history_dims: (u32, u32),
    history_valid: [bool; 2],
    history_write_idx: usize,
    prev_view_proj: Option<Mat4>,
    prev_pad_uv: [f32; 2],
    last_history_epoch: u64,
}

impl Gi2dRenderer {
    /// Creates the 2D GI compute pipelines (seed, JFA, SDF, Radiance Cascades, history),
    /// fullscreen apply pipelines targeting `LIGHTMAP_2D_FORMAT`, fullscreen optics pipeline
    /// targeting `output_format`, and ring storage buffers.
    pub fn new(engine: &mut GraphicsEngine, output_format: TextureFormat) -> RhiResult<Self> {
        let seed_cs = engine.create_shader_asset(&builtin_shaders::gi_2d_seed_cs())?;
        let jfa_cs = engine.create_shader_asset(&builtin_shaders::gi_2d_jfa_cs())?;
        let sdf_cs = engine.create_shader_asset(&builtin_shaders::gi_2d_sdf_cs())?;
        let cascades_cs = engine.create_shader_asset(&builtin_shaders::gi_2d_cascades_cs())?;
        let history_cs = engine.create_shader_asset(&builtin_shaders::gi_2d_history_cs())?;
        let apply_vs = engine.create_shader_asset(&builtin_shaders::composite_2d_vs())?;
        let apply_fs = engine.create_shader_asset(&builtin_shaders::gi_2d_apply_fs())?;
        let optics_fs = engine.create_shader_asset(&builtin_shaders::optics_2d_fs())?;

        let make_compute = |engine: &mut GraphicsEngine, label: &str, shader: ShaderModuleId| {
            let mut desc = ComputePipelineDesc::new(shader);
            desc.label = Some(label.to_string());
            desc.push_constant_bytes = builtin_shaders::GI_2D_PUSH_CONSTANT_BYTES;
            engine.create_compute_pipeline(&desc)
        };

        let seed_pipeline = make_compute(engine, "gi_2d_seed", seed_cs)?;
        let jfa_pipeline = make_compute(engine, "gi_2d_jfa", jfa_cs)?;
        let sdf_pipeline = make_compute(engine, "gi_2d_sdf", sdf_cs)?;
        let cascades_pipeline = make_compute(engine, "gi_2d_cascades", cascades_cs)?;
        let history_pipeline = make_compute(engine, "gi_2d_history", history_cs)?;

        let additive_blend = ColorBlendState {
            src_color: BlendFactor::One,
            dst_color: BlendFactor::One,
            color_op: BlendOp::Add,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::One,
            alpha_op: BlendOp::Add,
        };

        let mut apply_desc = GraphicsPipelineDesc::new(apply_vs);
        apply_desc.label = Some("gi_2d_apply_additive".to_string());
        apply_desc.fragment_shader = Some(apply_fs);
        apply_desc.topology = PrimitiveTopology::TriangleList;
        apply_desc.cull_mode = CullMode::None;
        apply_desc.front_face = FrontFace::CounterClockwise;
        apply_desc.polygon_mode = PolygonMode::Fill;
        apply_desc.depth_stencil = None;
        apply_desc.color_targets = vec![ColorTargetState {
            format: LIGHTMAP_2D_FORMAT,
            blend: Some(additive_blend),
        }];
        apply_desc.push_constant_bytes = builtin_shaders::GI_2D_PUSH_CONSTANT_BYTES;
        let apply_additive_pipeline = engine.create_graphics_pipeline(&apply_desc)?;

        let mut apply_opaque_desc = apply_desc;
        apply_opaque_desc.label = Some("gi_2d_apply_opaque".to_string());
        apply_opaque_desc.color_targets = vec![ColorTargetState::opaque(LIGHTMAP_2D_FORMAT)];
        let apply_opaque_pipeline = engine.create_graphics_pipeline(&apply_opaque_desc)?;

        let mut optics_desc = apply_opaque_desc;
        optics_desc.label = Some("optics_2d".to_string());
        optics_desc.fragment_shader = Some(optics_fs);
        optics_desc.color_targets = vec![ColorTargetState::opaque(output_format)];
        let optics_pipeline = engine.create_graphics_pipeline(&optics_desc)?;

        let linear_sampler =
            engine.create_sampler(&SamplerDesc::linear_clamp().with_label("gi_2d_linear"))?;
        let linear_sampler_bindless = engine.sampler_bindless_index(linear_sampler)?;

        let initial_bytes =
            GI_2D_SEED_HEADER_BYTES + DEFAULT_INITIAL_EMITTER_CAPACITY * GpuEmissive2d::STRIDE;
        let gi_ring = RingStorageBuffer::new(engine, initial_bytes, "gi_2d_buf")?;
        let optics_bytes =
            OPTICS_2D_HEADER_BYTES + DEFAULT_INITIAL_OPTICS_CAPACITY * GpuOptics2d::STRIDE;
        let optics_ring = RingStorageBuffer::new(engine, optics_bytes, "optics_2d_buf")?;

        Ok(Self {
            seed_pipeline,
            jfa_pipeline,
            sdf_pipeline,
            cascades_pipeline,
            history_pipeline,
            apply_additive_pipeline,
            apply_opaque_pipeline,
            optics_pipeline,
            seed_cs,
            jfa_cs,
            sdf_cs,
            cascades_cs,
            history_cs,
            apply_vs,
            apply_fs,
            optics_fs,
            linear_sampler,
            linear_sampler_bindless,
            gi_ring,
            gi_staging: Vec::with_capacity(initial_bytes),
            optics_ring,
            optics_staging: Vec::with_capacity(optics_bytes),
            history_textures: None,
            history_dims: (0, 0),
            history_valid: [false, false],
            history_write_idx: 0,
            prev_view_proj: None,
            prev_pad_uv: [0.0, 0.0],
            last_history_epoch: 0,
        })
    }

    fn ensure_history_textures(
        &mut self,
        engine: &mut GraphicsEngine,
        gi_width: u32,
        gi_height: u32,
    ) -> RhiResult<[TextureId; 2]> {
        if let Some(pair) = self.history_textures
            && self.history_dims == (gi_width, gi_height)
        {
            return Ok(pair);
        }
        if let Some([old_a, old_b]) = self.history_textures.take() {
            engine.retire_texture(old_a)?;
            engine.retire_texture(old_b)?;
        }
        let desc = |label: &str| TextureDesc {
            label: Some(label.to_string()),
            width: gi_width,
            height: gi_height,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsage::STORAGE | TextureUsage::SAMPLED,
            dimension: TextureDimension::D2,
        };
        let tex_a = engine.create_texture(desc("gi_2d_history_a"))?;
        let tex_b = engine.create_texture(desc("gi_2d_history_b"))?;
        let pair = [tex_a, tex_b];
        self.history_textures = Some(pair);
        self.history_dims = (gi_width, gi_height);
        self.history_valid = [false, false];
        self.history_write_idx = 0;
        self.prev_view_proj = None;
        Ok(pair)
    }

    /// Uploads the frame's GI seed header + emissive records and builds a [`FrameGi2dData`]
    /// packet for [`record_gi_2d_passes`] and [`record_gi_2d_history_pass`].
    pub fn upload_and_build(
        &mut self,
        engine: &mut GraphicsEngine,
        params: &Gi2dUploadParams,
        emitters: &[GpuEmissive2d],
    ) -> RhiResult<FrameGi2dData> {
        let cascade_count = params.cascade_count.clamp(2, 6);
        let align = 1u32 << (cascade_count - 1);
        let scale = params.resolution_scale.clamp(0.25, 1.0);
        let pad_px = params.viewport_padding_px.clamp(0.0, 512.0);

        let scene_w = params.scene_dims.0.max(1) as f32;
        let scene_h = params.scene_dims.1.max(1) as f32;
        let total_w = scene_w + 2.0 * pad_px;
        let total_h = scene_h + 2.0 * pad_px;

        let raw_w = (total_w * scale).round().max(align as f32) as u32;
        let raw_h = (total_h * scale).round().max(align as f32) as u32;
        let gi_width = raw_w.div_ceil(align) * align;
        let gi_height = raw_h.div_ceil(align) * align;

        let pad_uv_x = (pad_px / total_w).clamp(0.0, 0.45);
        let pad_uv_y = (pad_px / total_h).clamp(0.0, 0.45);

        let inv_vp = params.view_proj.inverse();
        // Estimate world-space width of 1 GI pixel for occluder rasterization thickness.
        let world_p0 = inv_vp.project_point3(glam::Vec3::new(-1.0, 0.0, 0.0));
        let world_p1 = inv_vp.project_point3(glam::Vec3::new(1.0, 0.0, 0.0));
        let world_view_w = (world_p1.x - world_p0.x).abs().max(1e-4);
        let pixel_world_size = (world_view_w * (total_w / scene_w)) / (gi_width as f32);

        // Manage persistent double-buffered radiance history for multi-bounce GI.
        let (prev_history_tex, curr_history_tex, prev_vp_for_shader, prev_pad_uv, prev_tex_bindless) =
            if params.enable_multi_bounce && params.bounce_intensity > 1e-4 {
                let pair = self.ensure_history_textures(engine, gi_width, gi_height)?;
                if params.history_epoch != self.last_history_epoch {
                    self.history_valid = [false, false];
                    self.prev_view_proj = None;
                    self.last_history_epoch = params.history_epoch;
                }

                // Detect camera teleport (> 2x view width jump) and invalidate history cleanly.
                let camera_teleported = self.prev_view_proj.is_some_and(|pvp| {
                    let prev_center = pvp.inverse().project_point3(glam::Vec3::ZERO);
                    let curr_center = inv_vp.project_point3(glam::Vec3::ZERO);
                    prev_center.truncate().distance(curr_center.truncate()) > world_view_w * 2.0
                });
                if camera_teleported {
                    self.history_valid = [false, false];
                }

                let read_idx = 1 - self.history_write_idx;
                let write_idx = self.history_write_idx;
                let prev_tex = if self.history_valid[read_idx] && self.prev_view_proj.is_some() {
                    Some(pair[read_idx])
                } else {
                    None
                };
                let prev_bindless = prev_tex
                    .and_then(|t| engine.texture_bindless_index(t).ok().flatten())
                    .unwrap_or(BindlessTextureIndex::INVALID);
                let prev_vp = self.prev_view_proj.unwrap_or(params.view_proj);
                let prev_pad = self.prev_pad_uv;

                let curr_tex = if params.debug_view == LightingDebugView2d::Final {
                    self.history_valid[write_idx] = true;
                    self.history_write_idx = read_idx;
                    self.prev_view_proj = Some(params.view_proj);
                    self.prev_pad_uv = [pad_uv_x, pad_uv_y];
                    Some(pair[write_idx])
                } else {
                    None
                };
                (prev_tex, curr_tex, prev_vp, prev_pad, prev_bindless)
            } else {
                self.history_valid = [false, false];
                self.prev_view_proj = None;
                (
                    None,
                    None,
                    params.view_proj,
                    [pad_uv_x, pad_uv_y],
                    BindlessTextureIndex::INVALID,
                )
            };

        let history_valid_u32: u32 = if prev_history_tex.is_some() { 1 } else { 0 };
        let bounce_intensity = params.bounce_intensity.clamp(0.0, 1.0);

        let total_bytes = GI_2D_SEED_HEADER_BYTES + emitters.len() * GpuEmissive2d::STRIDE;
        self.gi_staging.clear();
        self.gi_staging.reserve(total_bytes);

        // offset 0..64: inv_view_proj
        for col in inv_vp.to_cols_array_2d() {
            for v in col {
                self.gi_staging.extend_from_slice(&v.to_le_bytes());
            }
        }
        // offset 64..128: prev_view_proj
        for col in prev_vp_for_shader.to_cols_array_2d() {
            for v in col {
                self.gi_staging.extend_from_slice(&v.to_le_bytes());
            }
        }
        // offset 128: uint4(width, height, emitter_count, occluder_count)
        self.gi_staging.extend_from_slice(&gi_width.to_le_bytes());
        self.gi_staging.extend_from_slice(&gi_height.to_le_bytes());
        self.gi_staging
            .extend_from_slice(&(emitters.len() as u32).to_le_bytes());
        self.gi_staging
            .extend_from_slice(&params.occluder_count.to_le_bytes());
        // offset 144: float4(pad_uv_x, pad_uv_y, pixel_world_size, prev_pad_uv_x)
        self.gi_staging.extend_from_slice(&pad_uv_x.to_le_bytes());
        self.gi_staging.extend_from_slice(&pad_uv_y.to_le_bytes());
        self.gi_staging
            .extend_from_slice(&pixel_world_size.to_le_bytes());
        self.gi_staging
            .extend_from_slice(&prev_pad_uv[0].to_le_bytes());
        // offset 160: uint4(occluder_buf, bvh_node_buf, bvh_node_count, asuint(prev_pad_uv_y))
        self.gi_staging
            .extend_from_slice(&params.occluder_buf.to_le_bytes());
        self.gi_staging
            .extend_from_slice(&params.bvh_node_buf.to_le_bytes());
        self.gi_staging
            .extend_from_slice(&params.bvh_node_count.to_le_bytes());
        self.gi_staging
            .extend_from_slice(&prev_pad_uv[1].to_le_bytes());
        // offset 176: uint4(prev_radiance_tex, linear_sampler, asuint(bounce_intensity), history_valid)
        self.gi_staging
            .extend_from_slice(&prev_tex_bindless.raw().to_le_bytes());
        self.gi_staging
            .extend_from_slice(&self.linear_sampler_bindless.raw().to_le_bytes());
        self.gi_staging
            .extend_from_slice(&bounce_intensity.to_le_bytes());
        self.gi_staging
            .extend_from_slice(&history_valid_u32.to_le_bytes());

        for em in emitters {
            em.write_le_bytes(&mut self.gi_staging);
        }

        let gi_buf = self.gi_ring.write_next(engine, &self.gi_staging)?;

        Ok(FrameGi2dData {
            gi_buf,
            gi_width,
            gi_height,
            cascade_count,
            pad_uv_x,
            pad_uv_y,
            debug_view: params.debug_view,
            prev_history_tex,
            curr_history_tex,
            seed_pipeline: self.seed_pipeline,
            jfa_pipeline: self.jfa_pipeline,
            sdf_pipeline: self.sdf_pipeline,
            cascades_pipeline: self.cascades_pipeline,
            history_pipeline: self.history_pipeline,
            apply_additive_pipeline: self.apply_additive_pipeline,
            apply_opaque_pipeline: self.apply_opaque_pipeline,
            linear_sampler: self.linear_sampler_bindless,
        })
    }

    /// Uploads reflective/refractive 2D shape records and returns a [`FrameOptics2dData`]
    /// packet for [`record_optics_2d_pass`].
    pub fn upload_optics_and_build(
        &mut self,
        engine: &mut GraphicsEngine,
        view_proj: Mat4,
        scene_dims: (u32, u32),
        gi_data: Option<FrameGi2dData>,
        debug_view: LightingDebugView2d,
        optics: &[GpuOptics2d],
    ) -> RhiResult<FrameOptics2dData> {
        let inv_vp = view_proj.inverse();
        let (gi_width, gi_height, pad_uv_x, pad_uv_y) = gi_data.map_or((0, 0, 0.0, 0.0), |g| {
            (g.gi_width, g.gi_height, g.pad_uv_x, g.pad_uv_y)
        });

        let total_bytes = OPTICS_2D_HEADER_BYTES + optics.len() * GpuOptics2d::STRIDE;
        self.optics_staging.clear();
        self.optics_staging.reserve(total_bytes);

        for col in inv_vp.to_cols_array_2d() {
            for v in col {
                self.optics_staging.extend_from_slice(&v.to_le_bytes());
            }
        }
        self.optics_staging.extend_from_slice(&pad_uv_x.to_le_bytes());
        self.optics_staging.extend_from_slice(&pad_uv_y.to_le_bytes());
        self.optics_staging
            .extend_from_slice(&(scene_dims.0.max(1) as f32).to_le_bytes());
        self.optics_staging
            .extend_from_slice(&(scene_dims.1.max(1) as f32).to_le_bytes());

        for shape in optics {
            shape.write_le_bytes(&mut self.optics_staging);
        }

        let optics_buf = self.optics_ring.write_next(engine, &self.optics_staging)?;

        Ok(FrameOptics2dData {
            optics_buf,
            optics_count: optics.len() as u32,
            gi_width,
            gi_height,
            debug_view,
            optics_pipeline: self.optics_pipeline,
            linear_sampler: self.linear_sampler_bindless,
        })
    }

    /// Retires all GPU resources owned by this renderer.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        if let Some([tex_a, tex_b]) = self.history_textures {
            engine.retire_texture(tex_a)?;
            engine.retire_texture(tex_b)?;
        }
        self.gi_ring.retire(engine)?;
        self.optics_ring.retire(engine)?;
        engine.retire_sampler(self.linear_sampler)?;
        engine.retire_compute_pipeline(self.seed_pipeline)?;
        engine.retire_compute_pipeline(self.jfa_pipeline)?;
        engine.retire_compute_pipeline(self.sdf_pipeline)?;
        engine.retire_compute_pipeline(self.cascades_pipeline)?;
        engine.retire_compute_pipeline(self.history_pipeline)?;
        engine.retire_graphics_pipeline(self.apply_additive_pipeline)?;
        engine.retire_graphics_pipeline(self.apply_opaque_pipeline)?;
        engine.retire_graphics_pipeline(self.optics_pipeline)?;
        engine.retire_shader_module(self.seed_cs)?;
        engine.retire_shader_module(self.jfa_cs)?;
        engine.retire_shader_module(self.sdf_cs)?;
        engine.retire_shader_module(self.cascades_cs)?;
        engine.retire_shader_module(self.history_cs)?;
        engine.retire_shader_module(self.apply_vs)?;
        engine.retire_shader_module(self.apply_fs)?;
        engine.retire_shader_module(self.optics_fs)?;
        Ok(())
    }
}

/// Appends the 2D GI compute pipeline (Seed → JFA → SDF → Radiance Cascades) and resolves
/// indirect irradiance onto `lightmap_target` (`Rgba16Float`).
///
/// Returns the transient 2D SDF texture handle when generated so downstream passes (such as
/// [`record_optics_2d_pass`]) can reuse it for SDF raymarching.
pub fn record_gi_2d_passes(
    graph: &mut RenderGraph,
    lightmap_target: GraphTexture,
    scene_dims: (u32, u32),
    gi: FrameGi2dData,
) -> Option<GraphTexture> {
    if gi.debug_view == LightingDebugView2d::DirectLightmap {
        return None;
    }

    let gi_w = gi.gi_width.max(1);
    let gi_h = gi.gi_height.max(1);
    let groups_x = gi_w.div_ceil(8);
    let groups_y = gi_h.div_ceil(8);

    let storage_sampled = TextureUsage::STORAGE | TextureUsage::SAMPLED;
    let make_tex_desc = |label: &str, w: u32, h: u32| TextureDesc {
        label: Some(label.to_string()),
        width: w,
        height: h,
        depth_or_array_layers: 1,
        mip_levels: 1,
        format: TextureFormat::Rgba16Float,
        usage: storage_sampled,
        dimension: TextureDimension::D2,
    };

    let emissive_tex = graph.create_transient_texture(make_tex_desc("gi_2d_emissive", gi_w, gi_h));
    let jfa_a = graph.create_transient_texture(make_tex_desc("gi_2d_jfa_a", gi_w, gi_h));
    let jfa_b = graph.create_transient_texture(make_tex_desc("gi_2d_jfa_b", gi_w, gi_h));
    let sdf_tex = graph.create_transient_texture(make_tex_desc("gi_2d_sdf", gi_w, gi_h));
    let prev_hist_handle = gi
        .prev_history_tex
        .map(|id| graph.import_texture(id, ResourceState::ShaderRead));

    // 1. Seed emissive + occluder mask & initial JFA coords (with optional multi-bounce history).
    graph.add_compute_pass("gi_2d_seed", |pass| {
        pass.weight(12);
        if let Some(prev_h) = prev_hist_handle {
            pass.read_texture(prev_h);
        }
        pass.write_storage_texture(emissive_tex);
        pass.write_storage_texture(jfa_a);
        move |encoder, resources| {
            let em_rw = resources
                .texture_storage_index(emissive_tex)
                .unwrap_or(BindlessStorageTextureIndex::INVALID);
            let jfa_rw = resources
                .texture_storage_index(jfa_a)
                .unwrap_or(BindlessStorageTextureIndex::INVALID);
            let mut pc = [0u8; 32];
            pc[0..4].copy_from_slice(&gi.gi_buf.raw().to_le_bytes());
            pc[4..8].copy_from_slice(&em_rw.raw().to_le_bytes());
            pc[8..12].copy_from_slice(&jfa_rw.raw().to_le_bytes());
            pc[12..16].copy_from_slice(&gi_w.to_le_bytes());
            pc[16..20].copy_from_slice(&gi_h.to_le_bytes());
            encoder.set_pipeline(gi.seed_pipeline);
            encoder.set_push_constants(&pc);
            encoder.dispatch(groups_x, groups_y, 1);
        }
    });

    // 2. Jump Flood Algorithm ping-pong passes.
    let max_dim = gi_w.max(gi_h);
    let mut step = (max_dim.next_power_of_two() >> 1).max(1);
    let mut cur_src = jfa_a;
    let mut cur_dst = jfa_b;
    while step >= 1 {
        let src_h = cur_src;
        let dst_h = cur_dst;
        let step_val = step;
        graph.add_compute_pass(format!("gi_2d_jfa_{step_val}"), |pass| {
            pass.weight(6);
            pass.read_texture(src_h);
            pass.write_storage_texture(dst_h);
            move |encoder, resources| {
                let src_idx = resources
                    .texture_sampled_index(src_h)
                    .unwrap_or(BindlessTextureIndex::INVALID);
                let dst_idx = resources
                    .texture_storage_index(dst_h)
                    .unwrap_or(BindlessStorageTextureIndex::INVALID);
                let mut pc = [0u8; 32];
                pc[0..4].copy_from_slice(&src_idx.raw().to_le_bytes());
                pc[4..8].copy_from_slice(&dst_idx.raw().to_le_bytes());
                pc[8..12].copy_from_slice(&gi_w.to_le_bytes());
                pc[12..16].copy_from_slice(&gi_h.to_le_bytes());
                pc[16..20].copy_from_slice(&step_val.to_le_bytes());
                encoder.set_pipeline(gi.jfa_pipeline);
                encoder.set_push_constants(&pc);
                encoder.dispatch(groups_x, groups_y, 1);
            }
        });
        std::mem::swap(&mut cur_src, &mut cur_dst);
        if step == 1 {
            break;
        }
        step >>= 1;
    }
    let final_jfa = cur_src;

    // 3. Build 2D SDF from final JFA seeds.
    graph.add_compute_pass("gi_2d_sdf", |pass| {
        pass.weight(6);
        pass.read_texture(final_jfa);
        pass.write_storage_texture(sdf_tex);
        move |encoder, resources| {
            let jfa_idx = resources
                .texture_sampled_index(final_jfa)
                .unwrap_or(BindlessTextureIndex::INVALID);
            let sdf_rw = resources
                .texture_storage_index(sdf_tex)
                .unwrap_or(BindlessStorageTextureIndex::INVALID);
            let mut pc = [0u8; 32];
            pc[0..4].copy_from_slice(&jfa_idx.raw().to_le_bytes());
            pc[4..8].copy_from_slice(&sdf_rw.raw().to_le_bytes());
            pc[8..12].copy_from_slice(&gi_w.to_le_bytes());
            pc[12..16].copy_from_slice(&gi_h.to_le_bytes());
            encoder.set_pipeline(gi.sdf_pipeline);
            encoder.set_push_constants(&pc);
            encoder.dispatch(groups_x, groups_y, 1);
        }
    });

    // 4. Radiance Cascades top-down trace & merge (atlas size = 2x GI grid).
    let atlas_w = gi_w * 2;
    let atlas_h = gi_h * 2;
    let atlas_gx = atlas_w.div_ceil(8);
    let atlas_gy = atlas_h.div_ceil(8);
    let casc_a = graph.create_transient_texture(make_tex_desc("gi_2d_casc_a", atlas_w, atlas_h));
    let casc_b = graph.create_transient_texture(make_tex_desc("gi_2d_casc_b", atlas_w, atlas_h));

    let cascade_count = gi.cascade_count.clamp(2, 6);
    let mut upper_tex: Option<GraphTexture> = None;
    let mut dst_casc = casc_a;
    let mut alt_casc = casc_b;

    for c in (0..cascade_count).rev() {
        let out_h = dst_casc;
        let up_h = upper_tex;
        graph.add_compute_pass(format!("gi_2d_cascade_{c}"), |pass| {
            pass.weight(14);
            pass.read_texture(emissive_tex);
            pass.read_texture(sdf_tex);
            if let Some(u) = up_h {
                pass.read_texture(u);
            }
            pass.write_storage_texture(out_h);
            move |encoder, resources| {
                let em_idx = resources
                    .texture_sampled_index(emissive_tex)
                    .unwrap_or(BindlessTextureIndex::INVALID);
                let sdf_idx = resources
                    .texture_sampled_index(sdf_tex)
                    .unwrap_or(BindlessTextureIndex::INVALID);
                let up_idx = up_h
                    .and_then(|u| resources.texture_sampled_index(u))
                    .unwrap_or(BindlessTextureIndex::INVALID);
                let dst_rw = resources
                    .texture_storage_index(out_h)
                    .unwrap_or(BindlessStorageTextureIndex::INVALID);
                let mut pc = [0u8; 32];
                pc[0..4].copy_from_slice(&em_idx.raw().to_le_bytes());
                pc[4..8].copy_from_slice(&sdf_idx.raw().to_le_bytes());
                pc[8..12].copy_from_slice(&up_idx.raw().to_le_bytes());
                pc[12..16].copy_from_slice(&dst_rw.raw().to_le_bytes());
                pc[16..20].copy_from_slice(&gi_w.to_le_bytes());
                pc[20..24].copy_from_slice(&gi_h.to_le_bytes());
                pc[24..28].copy_from_slice(&c.to_le_bytes());
                pc[28..32].copy_from_slice(&cascade_count.to_le_bytes());
                encoder.set_pipeline(gi.cascades_pipeline);
                encoder.set_push_constants(&pc);
                encoder.dispatch(atlas_gx, atlas_gy, 1);
            }
        });
        upper_tex = Some(out_h);
        std::mem::swap(&mut dst_casc, &mut alt_casc);
    }

    let cascade0_tex = upper_tex.expect("cascade_count >= 2");

    // 5. Resolve Cascade 0 (or debug buffer) onto `lightmap_target`.
    let out_w = scene_dims.0.max(1);
    let out_h = scene_dims.1.max(1);
    let is_debug_overwrite = matches!(
        gi.debug_view,
        LightingDebugView2d::EmissiveMask
            | LightingDebugView2d::Sdf2d
            | LightingDebugView2d::GiIrradiance
    );
    let load_op = if is_debug_overwrite {
        LoadOp::DontCare
    } else {
        LoadOp::Load
    };
    let pipeline = if is_debug_overwrite {
        gi.apply_opaque_pipeline
    } else {
        gi.apply_additive_pipeline
    };
    let pad_y_u16 = ((gi.pad_uv_y.clamp(0.0, 1.0)) * 65535.0).round() as u32;
    let pad_y_and_mode = (pad_y_u16 << 16) | ((gi.debug_view as u32) & 0xFFFF);

    graph.add_render_pass("gi_2d_apply", |pass| {
        pass.weight(10);
        pass.read_texture(cascade0_tex);
        pass.read_texture(emissive_tex);
        pass.read_texture(sdf_tex);
        pass.write_color(lightmap_target, load_op, StoreOp::Store);
        move |encoder, resources| {
            let c0_idx = resources
                .texture_sampled_index(cascade0_tex)
                .unwrap_or(BindlessTextureIndex::INVALID);
            let em_idx = resources
                .texture_sampled_index(emissive_tex)
                .unwrap_or(BindlessTextureIndex::INVALID);
            let sdf_idx = resources
                .texture_sampled_index(sdf_tex)
                .unwrap_or(BindlessTextureIndex::INVALID);
            encoder.set_viewport(Viewport::new(0.0, 0.0, out_w as f32, out_h as f32));
            encoder.set_scissor(ScissorRect::new(0, 0, out_w, out_h));
            encoder.set_pipeline(pipeline);
            let mut pc = [0u8; 32];
            pc[0..4].copy_from_slice(&c0_idx.raw().to_le_bytes());
            pc[4..8].copy_from_slice(&em_idx.raw().to_le_bytes());
            pc[8..12].copy_from_slice(&sdf_idx.raw().to_le_bytes());
            pc[12..16].copy_from_slice(&gi.linear_sampler.raw().to_le_bytes());
            pc[16..20].copy_from_slice(&gi_w.to_le_bytes());
            pc[20..24].copy_from_slice(&gi_h.to_le_bytes());
            pc[24..28].copy_from_slice(&gi.pad_uv_x.to_le_bytes());
            pc[28..32].copy_from_slice(&pad_y_and_mode.to_le_bytes());
            encoder.set_push_constants(&pc);
            encoder.draw(3, 1, 0, 0);
        }
    });

    Some(sdf_tex)
}

/// Appends the fullscreen 2D reflection & refraction optics pass reading the composited
/// `lit_scene_tex` (and optional `sdf_tex`) and writing the final color into `dst_target`.
pub fn record_optics_2d_pass(
    graph: &mut RenderGraph,
    lit_scene_tex: GraphTexture,
    sdf_tex: Option<GraphTexture>,
    dst_target: GraphTexture,
    dimensions: (u32, u32),
    optics: FrameOptics2dData,
) {
    let width = dimensions.0.max(1);
    let height = dimensions.1.max(1);

    graph.add_render_pass("optics_2d", |pass| {
        pass.weight(12);
        pass.read_texture(lit_scene_tex);
        if let Some(sdf) = sdf_tex {
            pass.read_texture(sdf);
        }
        pass.write_color(dst_target, LoadOp::DontCare, StoreOp::Store);
        move |encoder, resources| {
            let scene_idx = resources
                .texture_sampled_index(lit_scene_tex)
                .unwrap_or(BindlessTextureIndex::INVALID);
            let sdf_idx = sdf_tex
                .and_then(|s| resources.texture_sampled_index(s))
                .unwrap_or(BindlessTextureIndex::INVALID);
            encoder.set_viewport(Viewport::new(0.0, 0.0, width as f32, height as f32));
            encoder.set_scissor(ScissorRect::new(0, 0, width, height));
            encoder.set_pipeline(optics.optics_pipeline);

            let mut pc = [0u8; 32];
            pc[0..4].copy_from_slice(&scene_idx.raw().to_le_bytes());
            pc[4..8].copy_from_slice(&sdf_idx.raw().to_le_bytes());
            pc[8..12].copy_from_slice(&optics.optics_buf.raw().to_le_bytes());
            pc[12..16].copy_from_slice(&optics.linear_sampler.raw().to_le_bytes());
            pc[16..20].copy_from_slice(&optics.optics_count.to_le_bytes());
            pc[20..24].copy_from_slice(&optics.gi_width.to_le_bytes());
            pc[24..28].copy_from_slice(&optics.gi_height.to_le_bytes());
            pc[28..32].copy_from_slice(&(optics.debug_view as u32).to_le_bytes());
            encoder.set_push_constants(&pc);
            encoder.draw(3, 1, 0, 0);
        }
    });
}

/// Captures the current frame's lit diffuse radiance (`albedo * lightmap`) into the persistent
/// GI history texture so the next frame's `gi_2d_seed` pass can evaluate multi-bounce GI.
pub fn record_gi_2d_history_pass(
    graph: &mut RenderGraph,
    albedo_tex: GraphTexture,
    lightmap_tex: GraphTexture,
    gi: FrameGi2dData,
) {
    let Some(curr_hist_id) = gi.curr_history_tex else {
        return;
    };
    if gi.debug_view != LightingDebugView2d::Final {
        return;
    }

    let gi_w = gi.gi_width.max(1);
    let gi_h = gi.gi_height.max(1);
    let groups_x = gi_w.div_ceil(8);
    let groups_y = gi_h.div_ceil(8);

    let curr_hist = graph.import_texture_with_final_state(
        curr_hist_id,
        ResourceState::Undefined,
        ResourceState::ShaderRead,
    );

    graph.add_compute_pass("gi_2d_history", |pass| {
        pass.weight(6);
        pass.read_texture(albedo_tex);
        pass.read_texture(lightmap_tex);
        pass.write_storage_texture(curr_hist);
        move |encoder, resources| {
            let albedo_idx = resources
                .texture_sampled_index(albedo_tex)
                .unwrap_or(BindlessTextureIndex::INVALID);
            let lm_idx = resources
                .texture_sampled_index(lightmap_tex)
                .unwrap_or(BindlessTextureIndex::INVALID);
            let dst_rw = resources
                .texture_storage_index(curr_hist)
                .unwrap_or(BindlessStorageTextureIndex::INVALID);
            let mut pc = [0u8; 32];
            pc[0..4].copy_from_slice(&albedo_idx.raw().to_le_bytes());
            pc[4..8].copy_from_slice(&lm_idx.raw().to_le_bytes());
            pc[8..12].copy_from_slice(&dst_rw.raw().to_le_bytes());
            pc[12..16].copy_from_slice(&gi.linear_sampler.raw().to_le_bytes());
            pc[16..20].copy_from_slice(&gi_w.to_le_bytes());
            pc[20..24].copy_from_slice(&gi_h.to_le_bytes());
            pc[24..28].copy_from_slice(&gi.pad_uv_x.to_le_bytes());
            pc[28..32].copy_from_slice(&gi.pad_uv_y.to_le_bytes());
            encoder.set_pipeline(gi.history_pipeline);
            encoder.set_push_constants(&pc);
            encoder.dispatch(groups_x, groups_y, 1);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GraphicsConfig;

    #[test]
    fn gpu_emissive_2d_size_matches_slang_layout() {
        assert_eq!(std::mem::size_of::<GpuEmissive2d>(), 48);
        assert_eq!(std::mem::size_of::<GpuOptics2d>(), 48);
    }

    #[test]
    fn gi_2d_renderer_boots_uploads_and_encodes_passes_on_headless_gpu() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "gi_2d_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let mut gi_renderer = Gi2dRenderer::new(&mut engine, TextureFormat::Rgba8Unorm).unwrap();
        let emitters = vec![GpuEmissive2d {
            pos_rot: [0.0, 0.0, 1.0, 0.0],
            half_w: 1.0,
            half_h: 1.0,
            param0: 0.0,
            shape_kind: 1, // Circle
            emissive_rgba: [2.0, 1.2, 0.4, 1.0],
        }];

        let params = Gi2dUploadParams {
            view_proj: Mat4::IDENTITY,
            scene_dims: (128, 128),
            resolution_scale: 0.5,
            cascade_count: 4,
            viewport_padding_px: 16.0,
            enable_multi_bounce: true,
            bounce_intensity: 0.6,
            history_epoch: 0,
            occluder_buf: BindlessStorageBufferIndex::INVALID.raw(),
            occluder_count: 0,
            bvh_node_buf: BindlessStorageBufferIndex::INVALID.raw(),
            bvh_node_count: 0,
            debug_view: LightingDebugView2d::Final,
        };
        // Frame 1: no previous history yet, writes history slot 0.
        let gi_frame1 = gi_renderer
            .upload_and_build(&mut engine, &params, &emitters)
            .unwrap();
        assert!(gi_frame1.gi_width >= 64);
        assert!(gi_frame1.gi_height >= 64);
        assert!(gi_frame1.prev_history_tex.is_none());
        assert!(gi_frame1.curr_history_tex.is_some());

        let encode_frame = |engine: &mut GraphicsEngine, gi_data: FrameGi2dData| {
            let mut graph = RenderGraph::new();
            let albedo = graph.create_transient_texture(TextureDesc {
                label: Some("albedo".to_string()),
                width: 128,
                height: 128,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                dimension: TextureDimension::D2,
            });
            let lightmap = graph.create_transient_texture(TextureDesc {
                label: Some("lightmap".to_string()),
                width: 128,
                height: 128,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: LIGHTMAP_2D_FORMAT,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                dimension: TextureDimension::D2,
            });
            graph.add_render_pass("clear_albedo", |pass| {
                pass.write_color(albedo, LoadOp::Clear([0.5, 0.5, 0.5, 1.0]), StoreOp::Store);
                move |_enc, _res| {}
            });
            graph.add_render_pass("clear_lm", |pass| {
                pass.write_color(lightmap, LoadOp::Clear([0.05, 0.05, 0.08, 1.0]), StoreOp::Store);
                move |_enc, _res| {}
            });
            record_gi_2d_passes(&mut graph, lightmap, (128, 128), gi_data);
            record_gi_2d_history_pass(&mut graph, albedo, lightmap, gi_data);

            let compiled = graph.compile();
            assert!(compiled.pass_count() >= 11);
            let (_cmd, transient) = compiled.encode(&mut engine.device).unwrap();
            transient.release(&mut engine.device).unwrap();
        };

        encode_frame(&mut engine, gi_frame1);

        // Frame 2: reads slot 0 as previous history, writes slot 1.
        let gi_frame2 = gi_renderer
            .upload_and_build(&mut engine, &params, &emitters)
            .unwrap();
        assert_eq!(gi_frame2.prev_history_tex, gi_frame1.curr_history_tex);
        assert!(gi_frame2.curr_history_tex.is_some());
        assert_ne!(gi_frame2.curr_history_tex, gi_frame2.prev_history_tex);
        encode_frame(&mut engine, gi_frame2);

        // Epoch bump invalidates history cleanly.
        let mut reset_params = params;
        reset_params.history_epoch = 1;
        let gi_frame3 = gi_renderer
            .upload_and_build(&mut engine, &reset_params, &emitters)
            .unwrap();
        assert!(gi_frame3.prev_history_tex.is_none());

        let optics_shapes = vec![GpuOptics2d {
            pos_rot: [0.5, 0.0, 1.0, 0.0],
            half_w: 0.75,
            half_h: 0.75,
            param0: 0.0,
            shape_kind: 1,
            reflectivity: 0.6,
            ior: 1.5,
            _pad: [0.0; 2],
        }];
        let optics_data = gi_renderer
            .upload_optics_and_build(
                &mut engine,
                Mat4::IDENTITY,
                (128, 128),
                Some(gi_frame2),
                LightingDebugView2d::Final,
                &optics_shapes,
            )
            .unwrap();
        assert_eq!(optics_data.optics_count, 1);

        let mut opt_graph = RenderGraph::new();
        let opt_scene = opt_graph.create_transient_texture(TextureDesc {
            label: Some("lit_scene".to_string()),
            width: 128,
            height: 128,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
            dimension: TextureDimension::D2,
        });
        let opt_out = opt_graph.create_color_target("opt_out", 128, 128, TextureFormat::Rgba8Unorm);
        opt_graph.add_render_pass("seed_scene", |pass| {
            pass.write_color(opt_scene, LoadOp::Clear([0.2, 0.3, 0.4, 1.0]), StoreOp::Store);
            move |_enc, _res| {}
        });
        record_optics_2d_pass(&mut opt_graph, opt_scene, None, opt_out, (128, 128), optics_data);
        let compiled_opt = opt_graph.compile();
        let (_cmd_opt, tr_opt) = compiled_opt.encode(&mut engine.device).unwrap();
        tr_opt.release(&mut engine.device).unwrap();

        gi_renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }
}
