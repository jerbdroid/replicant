//! Standalone 2D real-time SVG Loop-Blinn GPU asset buffers and renderer.
//!
//! Uses bindless vertex pulling (`draw(index_count, instance_count, 0, 0)`) from
//! immutable per-asset [`SvgAssetGpu`] storage buffers (`g_buffers[]`) combined
//! with a per-frame-in-flight [`RingStorageBuffer`] for `ViewHeader2d`,
//! [`GpuSvgInstance`], and optional hierarchical [`GpuSvgNodeResolved`] overrides.

use glam::Mat4;
use replicant_rhi::{
    BindlessStorageBufferIndex, BufferId, BufferUsage, ColorTargetState, CullMode, FrontFace,
    GraphicsPipelineDesc, LoadOp, MemoryLocation, PipelineId, PolygonMode, PrimitiveTopology,
    RhiError, RhiResult, ScissorRect, ShaderModuleId, StoreOp, TextureFormat, Viewport,
};
use replicant_svg::{
    DecodedSvgGeometry, GpuSvgGradientStop, GpuSvgInstance, GpuSvgNodeResolved, GpuSvgPaint,
    GpuSvgVertex,
};

use crate::GraphicsEngine;
use crate::graph::{GraphTexture, RenderGraph};
use crate::material::builtin_shaders;
use crate::ring_buffer::RingStorageBuffer;
use crate::sprite_2d::{BlendMode2d, SPRITE_2D_HEADER_BYTES};

/// Instance flag: binary hard-edge cutoff on both Loop-Blinn curves and straight-edge fringes
/// (ideal for crisp pixel-art virtual canvases).
pub const SVG_INST_FLAG_HARD_EDGE: u32 = 1 << 0;

/// Push-constant flag: output linear-light RGB for `*Srgb` render targets.
const PC_FLAG_OUTPUT_LINEAR: u32 = 1 << 0;

/// Push-constant flag: premultiply RGB by combined alpha (default for `Premultiplied` / `Multiply`).
const PC_FLAG_PREMULTIPLY_ALPHA: u32 = 1 << 1;

/// Default initial SVG instance capacity per ring-buffered frame slot.
const DEFAULT_INITIAL_SVG_INSTANCE_CAPACITY: usize = 256;

/// 48-byte push-constant layout matching `Svg2dPushConstants` in `shaders/svg_2d.slang`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Svg2dPushConstants {
    pub instance_buf: u32,
    pub vertex_buf: u32,
    pub index_buf: u32,
    pub paint_buf: u32,
    pub header_byte_offset: u32,
    pub instance_base_offset: u32,
    pub node_base_offset: u32,
    pub base_instance: u32,
    pub pc_flags: u32,
    pub _pad0: u32,
    pub viewport_width: f32,
    pub viewport_height: f32,
}

const _: () = {
    assert!(std::mem::size_of::<Svg2dPushConstants>() == 48);
    assert!(
        std::mem::size_of::<Svg2dPushConstants>()
            == builtin_shaders::SVG_2D_PUSH_CONSTANT_BYTES as usize
    );
};

impl Svg2dPushConstants {
    pub const VIEWPORT_OFFSET: u8 = 40;

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 48] {
        let mut out = [0u8; 48];
        out[0..4].copy_from_slice(&self.instance_buf.to_le_bytes());
        out[4..8].copy_from_slice(&self.vertex_buf.to_le_bytes());
        out[8..12].copy_from_slice(&self.index_buf.to_le_bytes());
        out[12..16].copy_from_slice(&self.paint_buf.to_le_bytes());
        out[16..20].copy_from_slice(&self.header_byte_offset.to_le_bytes());
        out[20..24].copy_from_slice(&self.instance_base_offset.to_le_bytes());
        out[24..28].copy_from_slice(&self.node_base_offset.to_le_bytes());
        out[28..32].copy_from_slice(&self.base_instance.to_le_bytes());
        out[32..36].copy_from_slice(&self.pc_flags.to_le_bytes());
        out[36..40].copy_from_slice(&self._pad0.to_le_bytes());
        out[40..44].copy_from_slice(&self.viewport_width.to_le_bytes());
        out[44..48].copy_from_slice(&self.viewport_height.to_le_bytes());
        out
    }
}

fn write_svg_vertex_le(v: &GpuSvgVertex, dst: &mut Vec<u8>) {
    dst.extend_from_slice(&v.position[0].to_le_bytes());
    dst.extend_from_slice(&v.position[1].to_le_bytes());
    dst.extend_from_slice(&v.curve_uv[0].to_le_bytes());
    dst.extend_from_slice(&v.curve_uv[1].to_le_bytes());
    dst.extend_from_slice(&v.node_and_paint.to_le_bytes());
    dst.extend_from_slice(&v.flags.to_le_bytes());
    dst.extend_from_slice(&v.edge_tangent[0].to_le_bytes());
    dst.extend_from_slice(&v.edge_tangent[1].to_le_bytes());
}

fn write_svg_paint_le(p: &GpuSvgPaint, dst: &mut Vec<u8>) {
    dst.extend_from_slice(&p.kind.to_le_bytes());
    dst.extend_from_slice(&p.flags.to_le_bytes());
    dst.extend_from_slice(&p.stop_offset.to_le_bytes());
    dst.extend_from_slice(&p.stop_count.to_le_bytes());
    dst.extend_from_slice(&p.color_rgba8.to_le_bytes());
    dst.extend_from_slice(&p.transform_index.to_le_bytes());
    dst.extend_from_slice(&p._pad[0].to_le_bytes());
    dst.extend_from_slice(&p._pad[1].to_le_bytes());
    for v in p.parameters {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn write_svg_stop_le(s: &GpuSvgGradientStop, dst: &mut Vec<u8>) {
    dst.extend_from_slice(&s.offset.to_le_bytes());
    dst.extend_from_slice(&s.color_rgba8.to_le_bytes());
}

fn write_svg_instance_le(inst: &GpuSvgInstance, dst: &mut Vec<u8>) {
    for v in inst.basis_xy {
        dst.extend_from_slice(&v.to_le_bytes());
    }
    for v in inst.origin_z_aa {
        dst.extend_from_slice(&v.to_le_bytes());
    }
    dst.extend_from_slice(&inst.tint_rgba8.to_le_bytes());
    dst.extend_from_slice(&inst.flags.to_le_bytes());
    dst.extend_from_slice(&inst.light_layers.to_le_bytes());
    dst.extend_from_slice(&inst.node_override_offset.to_le_bytes());
    dst.extend_from_slice(&inst.node_override_count.to_le_bytes());
    for p in inst._pad {
        dst.extend_from_slice(&p.to_le_bytes());
    }
}

fn write_svg_node_resolved_le(node: &GpuSvgNodeResolved, dst: &mut Vec<u8>) {
    for v in node.basis {
        dst.extend_from_slice(&v.to_le_bytes());
    }
    for v in node.trans_opacity_vis {
        dst.extend_from_slice(&v.to_le_bytes());
    }
    dst.extend_from_slice(&node.tint_rgba8.to_le_bytes());
    for p in node._pad {
        dst.extend_from_slice(&p.to_le_bytes());
    }
}

/// Generation-tracked immutable GPU buffers for a single decoded SVG asset.
///
/// All buffers owned by one generation are retired together via [`Self::retire`]
/// through [`GraphicsEngine::retire_buffer`] so in-flight GPU work can never race
/// with hot-reload replacement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SvgAssetGpu {
    pub generation: u64,
    pub vertex_buffer: BufferId,
    pub vertex_buf_bindless: BindlessStorageBufferIndex,
    pub index_buffer: BufferId,
    pub index_buf_bindless: BindlessStorageBufferIndex,
    pub paint_buffer: BufferId,
    pub paint_buf_bindless: BindlessStorageBufferIndex,
    pub gradient_stop_buffer: Option<BufferId>,
    pub gradient_stop_buf_bindless: Option<BindlessStorageBufferIndex>,
    pub vertex_count: u32,
    pub index_count: u32,
}

impl SvgAssetGpu {
    /// Uploads immutable vertex, index, paint, and optional gradient-stop storage buffers
    /// for `decoded` into `MemoryLocation::GpuOnly` storage buffers registered in `g_buffers[]`.
    pub fn upload(
        engine: &mut GraphicsEngine,
        decoded: &DecodedSvgGeometry,
        generation: u64,
        label: Option<&str>,
    ) -> RhiResult<Self> {
        let prefix = label.unwrap_or("svg_asset");

        let mut v_bytes = Vec::with_capacity((decoded.vertices.len() * GpuSvgVertex::STRIDE).max(32));
        for v in &decoded.vertices {
            write_svg_vertex_le(v, &mut v_bytes);
        }
        if v_bytes.is_empty() {
            v_bytes.resize(32, 0);
        }

        let mut i_bytes = Vec::with_capacity((decoded.indices.len() * 4).max(16));
        for &idx in &decoded.indices {
            i_bytes.extend_from_slice(&idx.to_le_bytes());
        }
        if i_bytes.is_empty() {
            i_bytes.resize(16, 0);
        }

        let mut p_bytes = Vec::with_capacity((decoded.paints.len() * GpuSvgPaint::STRIDE).max(48));
        for p in &decoded.paints {
            write_svg_paint_le(p, &mut p_bytes);
        }
        if p_bytes.is_empty() {
            p_bytes.resize(48, 0);
        }

        let vertex_buffer = engine.create_buffer_with_data(
            Some(format!("{prefix}_g{generation}_verts")),
            BufferUsage::STORAGE,
            MemoryLocation::GpuOnly,
            &v_bytes,
        )?;
        let vertex_buf_bindless = engine
            .buffer_storage_index(vertex_buffer)?
            .ok_or(RhiError::InvalidHandle {
                resource_kind: "svg_vertex_storage_buffer",
            })?;

        let index_buffer = match engine.create_buffer_with_data(
            Some(format!("{prefix}_g{generation}_indices")),
            BufferUsage::STORAGE,
            MemoryLocation::GpuOnly,
            &i_bytes,
        ) {
            Ok(id) => id,
            Err(err) => {
                let _ = engine.retire_buffer(vertex_buffer);
                return Err(err);
            }
        };
        let index_buf_bindless = match engine.buffer_storage_index(index_buffer)? {
            Some(idx) => idx,
            None => {
                let _ = engine.retire_buffer(index_buffer);
                let _ = engine.retire_buffer(vertex_buffer);
                return Err(RhiError::InvalidHandle {
                    resource_kind: "svg_index_storage_buffer",
                });
            }
        };

        let paint_buffer = match engine.create_buffer_with_data(
            Some(format!("{prefix}_g{generation}_paints")),
            BufferUsage::STORAGE,
            MemoryLocation::GpuOnly,
            &p_bytes,
        ) {
            Ok(id) => id,
            Err(err) => {
                let _ = engine.retire_buffer(index_buffer);
                let _ = engine.retire_buffer(vertex_buffer);
                return Err(err);
            }
        };
        let paint_buf_bindless = match engine.buffer_storage_index(paint_buffer)? {
            Some(idx) => idx,
            None => {
                let _ = engine.retire_buffer(paint_buffer);
                let _ = engine.retire_buffer(index_buffer);
                let _ = engine.retire_buffer(vertex_buffer);
                return Err(RhiError::InvalidHandle {
                    resource_kind: "svg_paint_storage_buffer",
                });
            }
        };

        let (gradient_stop_buffer, gradient_stop_buf_bindless) =
            if !decoded.gradient_stops.is_empty() {
                let mut s_bytes =
                    Vec::with_capacity(decoded.gradient_stops.len() * GpuSvgGradientStop::STRIDE);
                for s in &decoded.gradient_stops {
                    write_svg_stop_le(s, &mut s_bytes);
                }
                let buf = match engine.create_buffer_with_data(
                    Some(format!("{prefix}_g{generation}_stops")),
                    BufferUsage::STORAGE,
                    MemoryLocation::GpuOnly,
                    &s_bytes,
                ) {
                    Ok(id) => id,
                    Err(err) => {
                        let _ = engine.retire_buffer(paint_buffer);
                        let _ = engine.retire_buffer(index_buffer);
                        let _ = engine.retire_buffer(vertex_buffer);
                        return Err(err);
                    }
                };
                let bidx = match engine.buffer_storage_index(buf)? {
                    Some(idx) => idx,
                    None => {
                        let _ = engine.retire_buffer(buf);
                        let _ = engine.retire_buffer(paint_buffer);
                        let _ = engine.retire_buffer(index_buffer);
                        let _ = engine.retire_buffer(vertex_buffer);
                        return Err(RhiError::InvalidHandle {
                            resource_kind: "svg_gradient_stop_storage_buffer",
                        });
                    }
                };
                (Some(buf), Some(bidx))
            } else {
                (None, None)
            };

        Ok(Self {
            generation,
            vertex_buffer,
            vertex_buf_bindless,
            index_buffer,
            index_buf_bindless,
            paint_buffer,
            paint_buf_bindless,
            gradient_stop_buffer,
            gradient_stop_buf_bindless,
            vertex_count: decoded.vertices.len() as u32,
            index_count: decoded.indices.len() as u32,
        })
    }

    /// Defers retirement of all GPU buffers belonging to this asset generation.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        if let Some(stops) = self.gradient_stop_buffer {
            engine.retire_buffer(stops)?;
        }
        engine.retire_buffer(self.paint_buffer)?;
        engine.retire_buffer(self.index_buffer)?;
        engine.retire_buffer(self.vertex_buffer)?;
        Ok(())
    }
}

/// Contiguous instanced batch of identical-asset SVGs sharing blend mode and scissor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Svg2dBatch {
    pub asset: SvgAssetGpu,
    pub blend: BlendMode2d,
    pub scissor: Option<ScissorRect>,
    pub first_instance: u32,
    pub instance_count: u32,
    pub sort_key: u64,
}

/// Standalone Phase 1B SVG draw packet (promoted to generalized `Draw2dPacket` in Phase 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Svg2dStandalonePacket {
    pub pipeline: PipelineId,
    pub push_constants: [u8; 48],
    pub scissor: Option<ScissorRect>,
    pub vertex_count: u32,
    pub instance_count: u32,
    pub sort_key: u64,
}

fn is_srgb_format(format: TextureFormat) -> bool {
    matches!(
        format,
        TextureFormat::Rgba8UnormSrgb | TextureFormat::Bgra8UnormSrgb
    )
}

/// Ring-buffered 2D real-time SVG Loop-Blinn renderer.
///
/// Owns 4 single-RT pipelines and 4 MRT (`target_format` + `R32Uint` light layers)
/// pipelines (one per [`BlendMode2d`]) plus a per-frame-in-flight [`RingStorageBuffer`].
pub struct Svg2dRenderer {
    pipelines: [PipelineId; BlendMode2d::COUNT],
    pipelines_mrt: [PipelineId; BlendMode2d::COUNT],
    vs_module: ShaderModuleId,
    fs_module: ShaderModuleId,
    fs_mrt_module: ShaderModuleId,
    output_is_srgb: bool,
    ring: RingStorageBuffer,
    staging_bytes: Vec<u8>,
}

impl Svg2dRenderer {
    /// Creates all 4 single-RT + 4 MRT blend-mode pipelines and the per-frame ring buffer.
    pub fn new(engine: &mut GraphicsEngine, target_format: TextureFormat) -> RhiResult<Self> {
        let vs_module = engine.create_shader_asset(&builtin_shaders::svg_2d_vs())?;
        let fs_module = engine.create_shader_asset(&builtin_shaders::svg_2d_fs())?;
        let fs_mrt_module = engine.create_shader_asset(&builtin_shaders::svg_2d_fs_mrt())?;

        let mut pipelines = [PipelineId::new(0, 0); BlendMode2d::COUNT];
        let mut pipelines_mrt = [PipelineId::new(0, 0); BlendMode2d::COUNT];
        for (i, blend) in BlendMode2d::ALL.iter().enumerate() {
            let mut desc = GraphicsPipelineDesc::new(vs_module);
            desc.label = Some(format!("svg_2d_{blend:?}"));
            desc.fragment_shader = Some(fs_module);
            desc.topology = PrimitiveTopology::TriangleList;
            desc.cull_mode = CullMode::None;
            desc.front_face = FrontFace::CounterClockwise;
            desc.polygon_mode = PolygonMode::Fill;
            desc.depth_stencil = None;
            desc.color_targets = vec![ColorTargetState {
                format: target_format,
                blend: Some(blend.blend_state()),
            }];
            desc.push_constant_bytes = builtin_shaders::SVG_2D_PUSH_CONSTANT_BYTES;
            pipelines[i] = engine.create_graphics_pipeline(&desc)?;

            let mut mrt_desc = desc;
            mrt_desc.label = Some(format!("svg_2d_mrt_{blend:?}"));
            mrt_desc.fragment_shader = Some(fs_mrt_module);
            mrt_desc.color_targets = vec![
                ColorTargetState {
                    format: target_format,
                    blend: Some(blend.blend_state()),
                },
                ColorTargetState::opaque(TextureFormat::R32Uint),
            ];
            pipelines_mrt[i] = engine.create_graphics_pipeline(&mrt_desc)?;
        }

        let initial_bytes = SPRITE_2D_HEADER_BYTES
            + DEFAULT_INITIAL_SVG_INSTANCE_CAPACITY * GpuSvgInstance::STRIDE;
        let ring = RingStorageBuffer::new(engine, initial_bytes, "svg_2d_buf")?;

        Ok(Self {
            pipelines,
            pipelines_mrt,
            vs_module,
            fs_module,
            fs_mrt_module,
            output_is_srgb: is_srgb_format(target_format),
            ring,
            staging_bytes: Vec::with_capacity(initial_bytes),
        })
    }

    #[inline]
    #[must_use]
    pub const fn pipeline(&self, blend: BlendMode2d, use_mrt: bool) -> PipelineId {
        if use_mrt {
            self.pipelines_mrt[blend.as_index()]
        } else {
            self.pipelines[blend.as_index()]
        }
    }

    /// Uploads `view_proj`, `instances`, and optional `node_overrides` into the next ring slot
    /// and returns standalone draw packets for Phase 1B testing & rendering.
    pub fn upload_standalone(
        &mut self,
        engine: &mut GraphicsEngine,
        view_proj: Mat4,
        instances: &[GpuSvgInstance],
        node_overrides: &[GpuSvgNodeResolved],
        batches: &[Svg2dBatch],
        use_mrt: bool,
    ) -> RhiResult<Vec<Svg2dStandalonePacket>> {
        if instances.is_empty() || batches.is_empty() {
            return Ok(Vec::new());
        }

        let instance_base_offset = SPRITE_2D_HEADER_BYTES as u32;
        let node_base_offset =
            instance_base_offset + (instances.len() * GpuSvgInstance::STRIDE) as u32;
        let total_bytes =
            node_base_offset as usize + node_overrides.len() * GpuSvgNodeResolved::STRIDE;

        self.staging_bytes.clear();
        self.staging_bytes.reserve(total_bytes);

        for col in view_proj.to_cols_array_2d() {
            for v in col {
                self.staging_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        debug_assert_eq!(self.staging_bytes.len(), SPRITE_2D_HEADER_BYTES);

        for inst in instances {
            write_svg_instance_le(inst, &mut self.staging_bytes);
        }
        debug_assert_eq!(self.staging_bytes.len(), node_base_offset as usize);

        for node in node_overrides {
            write_svg_node_resolved_le(node, &mut self.staging_bytes);
        }

        let instance_buf = self.ring.write_next(engine, &self.staging_bytes)?;
        let base_pc_flags = if self.output_is_srgb {
            PC_FLAG_OUTPUT_LINEAR
        } else {
            0
        };

        let mut packets = Vec::with_capacity(batches.len());
        for batch in batches {
            if batch.instance_count == 0 || batch.asset.index_count == 0 {
                continue;
            }
            let mut pc_flags = base_pc_flags;
            if matches!(
                batch.blend,
                BlendMode2d::Premultiplied | BlendMode2d::Multiply
            ) {
                pc_flags |= PC_FLAG_PREMULTIPLY_ALPHA;
            }

            let pc = Svg2dPushConstants {
                instance_buf: instance_buf.raw(),
                vertex_buf: batch.asset.vertex_buf_bindless.raw(),
                index_buf: batch.asset.index_buf_bindless.raw(),
                paint_buf: batch.asset.paint_buf_bindless.raw(),
                header_byte_offset: 0,
                instance_base_offset,
                node_base_offset,
                base_instance: batch.first_instance,
                pc_flags,
                _pad0: 0,
                viewport_width: 0.0,
                viewport_height: 0.0,
            };

            packets.push(Svg2dStandalonePacket {
                pipeline: self.pipeline(batch.blend, use_mrt),
                push_constants: pc.to_le_bytes(),
                scissor: batch.scissor,
                vertex_count: batch.asset.index_count,
                instance_count: batch.instance_count,
                sort_key: batch.sort_key,
            });
        }

        Ok(packets)
    }

    /// Retires all GPU resources owned by this renderer.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        self.ring.retire(engine)?;
        for pipeline in self.pipelines {
            engine.retire_graphics_pipeline(pipeline)?;
        }
        for pipeline in self.pipelines_mrt {
            engine.retire_graphics_pipeline(pipeline)?;
        }
        engine.retire_shader_module(self.vs_module)?;
        engine.retire_shader_module(self.fs_module)?;
        engine.retire_shader_module(self.fs_mrt_module)?;
        Ok(())
    }
}

/// Records a standalone Phase 1B SVG render pass onto `target` (and optional `light_layers_target`).
pub fn record_standalone_svg_pass(
    graph: &mut RenderGraph,
    target: GraphTexture,
    light_layers_target: Option<GraphTexture>,
    dimensions: (u32, u32),
    mut packets: Vec<Svg2dStandalonePacket>,
    load_op: LoadOp<[f32; 4]>,
) {
    if packets.is_empty() && matches!(load_op, LoadOp::Load) {
        return;
    }

    let width = dimensions.0.max(1);
    let height = dimensions.1.max(1);
    packets.sort_by_key(|p| p.sort_key);

    let pass_name = if light_layers_target.is_some() {
        "svg_2d_standalone_mrt"
    } else {
        "svg_2d_standalone"
    };

    graph.add_render_pass(pass_name, |pass| {
        pass.weight((packets.len() as u32).saturating_mul(4).max(15));
        pass.write_color(target, load_op, StoreOp::Store);
        if let Some(layers_tex) = light_layers_target {
            pass.write_color(
                layers_tex,
                LoadOp::Clear([1.0, 0.0, 0.0, 0.0]),
                StoreOp::Store,
            );
        }
        move |encoder, _resources| {
            let full_vp = Viewport::new(0.0, 0.0, width as f32, height as f32);
            let full_sc = ScissorRect::new(0, 0, width, height);
            encoder.set_viewport(full_vp);

            if packets.is_empty() {
                encoder.set_scissor(full_sc);
                return;
            }

            let mut current_pipeline: Option<PipelineId> = None;
            let mut current_scissor: Option<ScissorRect> = None;

            for packet in &packets {
                if current_pipeline != Some(packet.pipeline) {
                    encoder.set_pipeline(packet.pipeline);
                    current_pipeline = Some(packet.pipeline);
                }

                let desired_scissor = packet.scissor.unwrap_or(full_sc);
                let x = desired_scissor.x.clamp(0, width as i32);
                let y = desired_scissor.y.clamp(0, height as i32);
                let max_w = width.saturating_sub(x as u32);
                let max_h = height.saturating_sub(y as u32);
                let clamped = ScissorRect::new(
                    x,
                    y,
                    desired_scissor.width.min(max_w),
                    desired_scissor.height.min(max_h),
                );
                if clamped.width == 0 || clamped.height == 0 {
                    continue;
                }
                if current_scissor != Some(clamped) {
                    encoder.set_scissor(clamped);
                    current_scissor = Some(clamped);
                }

                let mut pc = packet.push_constants;
                pc[40..44].copy_from_slice(&(width as f32).to_le_bytes());
                pc[44..48].copy_from_slice(&(height as f32).to_le_bytes());
                encoder.set_push_constants(&pc);
                encoder.draw(packet.vertex_count, packet.instance_count, 0, 0);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use glam::Vec2;
    use replicant_rhi::{
        BufferDesc, BufferTextureCopy, CommandEncoder, ResourceState, TextureDesc, TextureUsage,
    };
    use replicant_svg::{
        LoopBlinnQuadraticBackend, SvgFallbackPolicy, SvgGeometryBackend, SvgLoadLimits, parse_svg,
        validate_decoded_geometry,
    };

    use super::*;
    use crate::GraphicsConfig;

    fn build_svg_gpu(engine: &mut GraphicsEngine, xml: &str, generation: u64) -> SvgAssetGpu {
        let limits = SvgLoadLimits::default();
        let doc = parse_svg(xml.as_bytes(), &limits).expect("parse_svg failed");
        let geom = LoopBlinnQuadraticBackend::default()
            .build(&doc, &limits, SvgFallbackPolicy::FirstStop)
            .expect("backend build failed");
        validate_decoded_geometry(&geom).expect("validate_decoded_geometry failed");
        SvgAssetGpu::upload(engine, &geom, generation, Some("test_svg"))
            .expect("SvgAssetGpu::upload")
    }

    #[allow(clippy::too_many_arguments)]
    fn render_and_readback(
        engine: &mut GraphicsEngine,
        renderer: &mut Svg2dRenderer,
        format: TextureFormat,
        width: u32,
        height: u32,
        clear_color: [f32; 4],
        view_proj: Mat4,
        instances: &[GpuSvgInstance],
        batches: &[Svg2dBatch],
        use_mrt: bool,
    ) -> (Vec<[u8; 4]>, Option<Vec<u32>>) {
        let packets = renderer
            .upload_standalone(engine, view_proj, instances, &[], batches, use_mrt)
            .expect("upload_standalone");

        let color_tex = engine
            .create_texture(TextureDesc::d2(
                Some("svg_test_color".to_string()),
                width,
                height,
                format,
                TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
            ))
            .expect("create color tex");

        let layers_tex = if use_mrt {
            Some(
                engine
                    .create_texture(TextureDesc::d2(
                        Some("svg_test_layers".to_string()),
                        width,
                        height,
                        TextureFormat::R32Uint,
                        TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
                    ))
                    .expect("create layers tex"),
            )
        } else {
            None
        };

        let mut graph = RenderGraph::new();
        let g_color = graph.import_texture_with_final_state(
            color_tex,
            ResourceState::Undefined,
            ResourceState::CopySrc,
        );
        let g_layers = layers_tex.map(|t| {
            graph.import_texture_with_final_state(
                t,
                ResourceState::Undefined,
                ResourceState::CopySrc,
            )
        });

        record_standalone_svg_pass(
            &mut graph,
            g_color,
            g_layers,
            (width, height),
            packets,
            LoadOp::Clear(clear_color),
        );

        let compiled = graph.compile();
        let (render_cmd, transient) = compiled.encode(&mut engine.device).expect("encode graph");

        let byte_count = (width * height * 4) as usize;
        let color_readback = engine
            .create_buffer(BufferDesc {
                label: Some("svg_color_readback".to_string()),
                size_bytes: byte_count as u64,
                usage: BufferUsage::COPY_DST,
                memory: MemoryLocation::GpuToCpu,
            })
            .expect("create color readback");

        let layers_readback = if use_mrt {
            Some(
                engine
                    .create_buffer(BufferDesc {
                        label: Some("svg_layers_readback".to_string()),
                        size_bytes: byte_count as u64,
                        usage: BufferUsage::COPY_DST,
                        memory: MemoryLocation::GpuToCpu,
                    })
                    .expect("create layers readback"),
            )
        } else {
            None
        };

        let mut copy_enc = CommandEncoder::new(engine.active_backend());
        {
            let mut xfer = copy_enc.begin_transfer_pass();
            xfer.copy_texture_to_buffer(
                color_tex,
                color_readback,
                BufferTextureCopy::full_2d(width, height),
            );
            if let (Some(lt), Some(lb)) = (layers_tex, layers_readback) {
                xfer.copy_texture_to_buffer(lt, lb, BufferTextureCopy::full_2d(width, height));
            }
        }
        let copy_cmd = copy_enc.finish();

        engine
            .device
            .submit(&[render_cmd, copy_cmd], None)
            .expect("submit");
        engine.wait_idle().expect("wait_idle");
        transient
            .release(&mut engine.device)
            .expect("release transient");

        let mut raw_color = vec![0u8; byte_count];
        engine
            .read_buffer(color_readback, 0, &mut raw_color)
            .expect("read color");
        let pixels: Vec<[u8; 4]> = raw_color
            .chunks_exact(4)
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect();

        let layers = layers_readback.map(|lb| {
            let mut raw = vec![0u8; byte_count];
            engine.read_buffer(lb, 0, &mut raw).expect("read layers");
            raw.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        });

        engine.retire_buffer(color_readback).unwrap();
        if let Some(lb) = layers_readback {
            engine.retire_buffer(lb).unwrap();
        }
        engine.retire_texture(color_tex).unwrap();
        if let Some(lt) = layers_tex {
            engine.retire_texture(lt).unwrap();
        }

        (pixels, layers)
    }

    fn svg_ortho_100() -> Mat4 {
        Mat4::orthographic_rh(0.0, 100.0, 100.0, 0.0, -1.0, 1.0)
    }

    fn identity_instance(flags: u32, light_layers: u32) -> GpuSvgInstance {
        GpuSvgInstance {
            basis_xy: [1.0, 0.0, 0.0, 1.0],
            origin_z_aa: [0.0, 0.0, 0.0, 1.0],
            tint_rgba8: 0xFFFF_FFFF,
            flags,
            light_layers,
            node_override_offset: 0,
            node_override_count: 0,
            _pad: [0; 3],
        }
    }

    #[test]
    fn gpu_circle_loop_blinn_aa_premultiplied_dark_and_bright_backgrounds() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "svg_gpu_aa_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let format = TextureFormat::Rgba8UnormSrgb;
        let mut renderer = Svg2dRenderer::new(&mut engine, format).unwrap();
        let svg = r##"
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
                <circle cx="50" cy="50" r="35" fill="#ff0000"/>
            </svg>
        "##;
        let asset = build_svg_gpu(&mut engine, svg, 1);
        let inst = [identity_instance(0, 1)];
        let batch = [Svg2dBatch {
            asset,
            blend: BlendMode2d::Premultiplied,
            scissor: None,
            first_instance: 0,
            instance_count: 1,
            sort_key: 0,
        }];

        let (dark_px, _) = render_and_readback(
            &mut engine,
            &mut renderer,
            format,
            64,
            64,
            [0.0, 0.0, 0.0, 1.0],
            svg_ortho_100(),
            &inst,
            &batch,
            false,
        );
        let center = dark_px[32 * 64 + 32];
        let corner = dark_px[0];
        assert!(
            center[0] >= 250 && center[1] <= 5 && center[2] <= 5,
            "center={center:?}"
        );
        assert!(
            corner[0] <= 5 && corner[1] <= 5 && corner[2] <= 5,
            "corner={corner:?}"
        );
        let aa_pixels = dark_px.iter().filter(|p| p[0] > 10 && p[0] < 245).count();
        assert!(aa_pixels > 20, "expected smooth AA ring pixels, got {aa_pixels}");

        let (bright_px, _) = render_and_readback(
            &mut engine,
            &mut renderer,
            format,
            64,
            64,
            [1.0, 1.0, 1.0, 1.0],
            svg_ortho_100(),
            &inst,
            &batch,
            false,
        );
        for (i, p) in bright_px.iter().enumerate() {
            assert!(
                p[0] >= 245,
                "dark halo detected on red-over-white at pixel {i}: {p:?}"
            );
        }

        asset.retire(&mut engine).unwrap();
        renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn gpu_extreme_zoom_100x_remains_smooth() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "svg_gpu_zoom_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let format = TextureFormat::Rgba8UnormSrgb;
        let mut renderer = Svg2dRenderer::new(&mut engine, format).unwrap();
        let svg = r##"
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
                <circle cx="50" cy="50" r="40" fill="#00ff00"/>
            </svg>
        "##;
        let asset = build_svg_gpu(&mut engine, svg, 1);
        let inst = [identity_instance(0, 1)];
        let batch = [Svg2dBatch {
            asset,
            blend: BlendMode2d::Premultiplied,
            scissor: None,
            first_instance: 0,
            instance_count: 1,
            sort_key: 0,
        }];

        let zoom_vp = Mat4::orthographic_rh(89.5, 90.5, 50.5, 49.5, -1.0, 1.0);
        let (px, _) = render_and_readback(
            &mut engine,
            &mut renderer,
            format,
            64,
            64,
            [0.0, 0.0, 0.0, 1.0],
            zoom_vp,
            &inst,
            &batch,
            false,
        );

        let left_mid = px[32 * 64 + 4];
        let right_mid = px[32 * 64 + 60];
        assert!(left_mid[1] >= 250, "inside at 100x zoom={left_mid:?}");
        assert!(right_mid[1] <= 5, "outside at 100x zoom={right_mid:?}");

        asset.retire(&mut engine).unwrap();
        renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn gpu_hard_edge_binary_cutoff_and_mrt_light_layers() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "svg_gpu_hard_mrt_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let format = TextureFormat::Rgba8UnormSrgb;
        let mut renderer = Svg2dRenderer::new(&mut engine, format).unwrap();
        let svg = r##"
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
                <circle cx="50" cy="50" r="30" fill="#0080ff"/>
            </svg>
        "##;
        let asset = build_svg_gpu(&mut engine, svg, 1);
        let inst = [identity_instance(SVG_INST_FLAG_HARD_EDGE, 0x5)];
        let batch = [Svg2dBatch {
            asset,
            blend: BlendMode2d::Premultiplied,
            scissor: None,
            first_instance: 0,
            instance_count: 1,
            sort_key: 0,
        }];

        let (px, layers) = render_and_readback(
            &mut engine,
            &mut renderer,
            format,
            64,
            64,
            [0.0, 0.0, 0.0, 1.0],
            svg_ortho_100(),
            &inst,
            &batch,
            true,
        );
        let layers = layers.expect("MRT layers readback");

        let intermediate = px.iter().filter(|p| p[2] > 5 && p[2] < 250).count();
        assert_eq!(intermediate, 0, "hard_edge must produce strictly binary coverage");
        assert_eq!(layers[32 * 64 + 32], 0x5);
        assert_eq!(layers[0], 1);

        asset.retire(&mut engine).unwrap();
        renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn gpu_arbitrary_transforms_and_generation_hot_reload() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "svg_gpu_xform_reload_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let format = TextureFormat::Rgba8UnormSrgb;
        let mut renderer = Svg2dRenderer::new(&mut engine, format).unwrap();

        let svg_v1 = r##"
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
                <rect x="-10" y="-10" width="20" height="20" fill="#ffff00"/>
            </svg>
        "##;
        let gen1 = build_svg_gpu(&mut engine, svg_v1, 1);
        assert_eq!(gen1.generation, 1);

        let angle = std::f32::consts::FRAC_PI_4;
        let (s, c) = angle.sin_cos();
        let sx = -3.0;
        let sy = 0.3;
        let col0 = Vec2::new(c * sx, s * sx);
        let col1 = Vec2::new(-s * sy, c * sy);
        let inst = [GpuSvgInstance {
            basis_xy: [col0.x, col0.y, col1.x, col1.y],
            origin_z_aa: [50.0, 50.0, 0.0, 1.0],
            tint_rgba8: 0xFFFF_FFFF,
            flags: 0,
            light_layers: 1,
            node_override_offset: 0,
            node_override_count: 0,
            _pad: [0; 3],
        }];
        let batch1 = [Svg2dBatch {
            asset: gen1,
            blend: BlendMode2d::Premultiplied,
            scissor: None,
            first_instance: 0,
            instance_count: 1,
            sort_key: 0,
        }];
        let (px1, _) = render_and_readback(
            &mut engine,
            &mut renderer,
            format,
            64,
            64,
            [0.0, 0.0, 0.0, 1.0],
            svg_ortho_100(),
            &inst,
            &batch1,
            false,
        );
        let center1 = px1[32 * 64 + 32];
        assert!(
            center1[0] >= 240 && center1[1] >= 240 && center1[2] <= 10,
            "v1 center={center1:?}"
        );

        let svg_v2 = r##"
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
                <circle cx="50" cy="50" r="30" fill="#00ffff"/>
            </svg>
        "##;
        let gen2 = build_svg_gpu(&mut engine, svg_v2, gen1.generation + 1);
        assert_eq!(gen2.generation, 2);
        gen1.retire(&mut engine).unwrap();

        let inst2 = [identity_instance(0, 1)];
        let batch2 = [Svg2dBatch {
            asset: gen2,
            blend: BlendMode2d::Premultiplied,
            scissor: None,
            first_instance: 0,
            instance_count: 1,
            sort_key: 0,
        }];
        let (px2, _) = render_and_readback(
            &mut engine,
            &mut renderer,
            format,
            64,
            64,
            [0.0, 0.0, 0.0, 1.0],
            svg_ortho_100(),
            &inst2,
            &batch2,
            false,
        );
        let center2 = px2[32 * 64 + 32];
        assert!(
            center2[0] <= 10 && center2[1] >= 240 && center2[2] >= 240,
            "v2 center={center2:?}"
        );

        gen2.retire(&mut engine).unwrap();
        renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }
}
