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
    PushConstantBytes, RhiError, RhiResult, ScissorRect, ShaderModuleId, StoreOp, TextureFormat,
    Viewport,
};
pub use replicant_svg::{GpuSvgInstance, GpuSvgNodeResolved};
use replicant_svg::{
    DecodedSvgGeometry, GpuSvgGradientStop, GpuSvgGradientTransform, GpuSvgPaint, GpuSvgVertex,
};

use crate::GraphicsEngine;
use crate::graph::{GraphTexture, RenderGraph};
use crate::material::builtin_shaders;
use crate::ring_buffer::RingStorageBuffer;
use crate::sprite_2d::{
    BlendMode2d, Draw2dCommand, Draw2dKind, Draw2dPacket, Draw2dResources, Frame2dDraw,
    SPRITE_2D_HEADER_BYTES, SpriteHighlightStyle,
};

/// Instance flag: binary hard-edge cutoff on both Loop-Blinn curves and straight-edge fringes
/// (ideal for crisp pixel-art virtual canvases).
pub const SVG_INST_FLAG_HARD_EDGE: u32 = 1 << 0;

/// Push-constant flag: output linear-light RGB for `*Srgb` render targets.
const PC_FLAG_OUTPUT_LINEAR: u32 = 1 << 0;

/// Push-constant flag: premultiply RGB by combined alpha (default for `Premultiplied` / `Multiply`).
const PC_FLAG_PREMULTIPLY_ALPHA: u32 = 1 << 1;

/// Default initial SVG instance capacity per ring-buffered frame slot.
const DEFAULT_INITIAL_SVG_INSTANCE_CAPACITY: usize = 256;

/// Default initial SVG highlight instance capacity per ring-buffered frame slot.
const DEFAULT_INITIAL_SVG_HIGHLIGHT_CAPACITY: usize = 8;

/// 56-byte push-constant layout matching `Svg2dPushConstants` in `shaders/svg_2d.slang`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Svg2dPushConstants {
    pub instance_buf: u32,
    pub vertex_buf: u32,
    pub index_buf: u32,
    pub paint_buf: u32,
    pub gradient_stop_buf: u32,
    pub gradient_xform_buf: u32,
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
    assert!(std::mem::size_of::<Svg2dPushConstants>() == 56);
    assert!(
        std::mem::size_of::<Svg2dPushConstants>()
            == builtin_shaders::SVG_2D_PUSH_CONSTANT_BYTES as usize
    );
};

impl Svg2dPushConstants {
    pub const VIEWPORT_OFFSET: u8 = 48;

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 56] {
        let mut out = [0u8; 56];
        out[0..4].copy_from_slice(&self.instance_buf.to_le_bytes());
        out[4..8].copy_from_slice(&self.vertex_buf.to_le_bytes());
        out[8..12].copy_from_slice(&self.index_buf.to_le_bytes());
        out[12..16].copy_from_slice(&self.paint_buf.to_le_bytes());
        out[16..20].copy_from_slice(&self.gradient_stop_buf.to_le_bytes());
        out[20..24].copy_from_slice(&self.gradient_xform_buf.to_le_bytes());
        out[24..28].copy_from_slice(&self.header_byte_offset.to_le_bytes());
        out[28..32].copy_from_slice(&self.instance_base_offset.to_le_bytes());
        out[32..36].copy_from_slice(&self.node_base_offset.to_le_bytes());
        out[36..40].copy_from_slice(&self.base_instance.to_le_bytes());
        out[40..44].copy_from_slice(&self.pc_flags.to_le_bytes());
        out[44..48].copy_from_slice(&self._pad0.to_le_bytes());
        out[48..52].copy_from_slice(&self.viewport_width.to_le_bytes());
        out[52..56].copy_from_slice(&self.viewport_height.to_le_bytes());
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

fn write_svg_grad_xform_le(t: &GpuSvgGradientTransform, dst: &mut Vec<u8>) {
    for v in t.basis {
        dst.extend_from_slice(&v.to_le_bytes());
    }
    for v in t.trans_extra {
        dst.extend_from_slice(&v.to_le_bytes());
    }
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
    dst.extend_from_slice(&inst.occluder_id.to_le_bytes());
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
    pub gradient_xform_buffer: Option<BufferId>,
    pub gradient_xform_buf_bindless: Option<BindlessStorageBufferIndex>,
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

        let (gradient_xform_buffer, gradient_xform_buf_bindless) =
            if !decoded.gradient_transforms.is_empty() {
                let mut x_bytes = Vec::with_capacity(
                    decoded.gradient_transforms.len() * GpuSvgGradientTransform::STRIDE,
                );
                for t in &decoded.gradient_transforms {
                    write_svg_grad_xform_le(t, &mut x_bytes);
                }
                let buf = match engine.create_buffer_with_data(
                    Some(format!("{prefix}_g{generation}_gxforms")),
                    BufferUsage::STORAGE,
                    MemoryLocation::GpuOnly,
                    &x_bytes,
                ) {
                    Ok(id) => id,
                    Err(err) => {
                        if let Some(sb) = gradient_stop_buffer {
                            let _ = engine.retire_buffer(sb);
                        }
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
                        if let Some(sb) = gradient_stop_buffer {
                            let _ = engine.retire_buffer(sb);
                        }
                        let _ = engine.retire_buffer(paint_buffer);
                        let _ = engine.retire_buffer(index_buffer);
                        let _ = engine.retire_buffer(vertex_buffer);
                        return Err(RhiError::InvalidHandle {
                            resource_kind: "svg_gradient_xform_storage_buffer",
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
            gradient_xform_buffer,
            gradient_xform_buf_bindless,
            vertex_count: decoded.vertices.len() as u32,
            index_count: decoded.indices.len() as u32,
        })
    }

    /// Defers retirement of all GPU buffers belonging to this asset generation.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        if let Some(xforms) = self.gradient_xform_buffer {
            engine.retire_buffer(xforms)?;
        }
        if let Some(stops) = self.gradient_stop_buffer {
            engine.retire_buffer(stops)?;
        }
        engine.retire_buffer(self.paint_buffer)?;
        engine.retire_buffer(self.index_buffer)?;
        engine.retire_buffer(self.vertex_buffer)?;
        Ok(())
    }
}

/// Explicit GPU compatibility key for contiguous order-preserving SVG draw batching.
///
/// Two adjacent sorted SVG instances coalesce into one instanced [`Draw2dPacket`] if and
/// only if their [`Svg2dBatchKey`] values are identical.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Svg2dBatchKey {
    pub asset_generation: u64,
    pub vertex_buf: BindlessStorageBufferIndex,
    pub index_buf: BindlessStorageBufferIndex,
    pub paint_buf: BindlessStorageBufferIndex,
    pub pipeline: PipelineId,
    pub blend: BlendMode2d,
    pub scissor: Option<ScissorRect>,
    pub unlit: bool,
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

/// Coalesces a pre-sorted slice of `(asset, blend, scissor, unlit, sort_key)` entries into
/// contiguous compatible lit and unlit [`Svg2dBatch`] lists, preserving strict painter's order.
pub fn coalesce_svg_batches(
    entries: &[(SvgAssetGpu, BlendMode2d, Option<ScissorRect>, bool, u64)],
    renderer: &Svg2dRenderer,
    use_mrt: bool,
    out_lit: &mut Vec<Svg2dBatch>,
    out_unlit: &mut Vec<Svg2dBatch>,
) {
    out_lit.clear();
    out_unlit.clear();

    let mut cur_key: Option<Svg2dBatchKey> = None;
    for (idx, &(asset, blend, scissor, unlit, sort_key)) in entries.iter().enumerate() {
        if asset.index_count == 0 {
            continue;
        }
        let pipeline = renderer.pipeline(blend, use_mrt && !unlit);
        let key = Svg2dBatchKey {
            asset_generation: asset.generation,
            vertex_buf: asset.vertex_buf_bindless,
            index_buf: asset.index_buf_bindless,
            paint_buf: asset.paint_buf_bindless,
            pipeline,
            blend,
            scissor,
            unlit,
        };
        let target = if unlit { &mut *out_unlit } else { &mut *out_lit };
        if cur_key == Some(key)
            && let Some(last) = target.last_mut()
            && last.first_instance + last.instance_count == idx as u32
        {
            last.instance_count += 1;
        } else {
            target.push(Svg2dBatch {
                asset,
                blend,
                scissor,
                first_instance: idx as u32,
                instance_count: 1,
                sort_key,
            });
            cur_key = Some(key);
        }
    }
}

/// Standalone Phase 1B SVG draw packet (promoted to generalized `Draw2dPacket` in Phase 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Svg2dStandalonePacket {
    pub pipeline: PipelineId,
    pub push_constants: [u8; 56],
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
    highlight_pipeline: PipelineId,
    vs_module: ShaderModuleId,
    fs_module: ShaderModuleId,
    fs_mrt_module: ShaderModuleId,
    fs_highlight_module: ShaderModuleId,
    output_is_srgb: bool,
    ring: RingStorageBuffer,
    highlight_ring: RingStorageBuffer,
    staging_bytes: Vec<u8>,
}

impl Svg2dRenderer {
    /// Creates all 4 single-RT + 4 MRT blend-mode pipelines, the vector highlight pipeline,
    /// and the per-frame ring buffers.
    pub fn new(engine: &mut GraphicsEngine, target_format: TextureFormat) -> RhiResult<Self> {
        let vs_module = engine.create_shader_asset(&builtin_shaders::svg_2d_vs())?;
        let fs_module = engine.create_shader_asset(&builtin_shaders::svg_2d_fs())?;
        let fs_mrt_module = engine.create_shader_asset(&builtin_shaders::svg_2d_fs_mrt())?;
        let fs_highlight_module =
            engine.create_shader_asset(&builtin_shaders::svg_2d_fs_highlight())?;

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
                ColorTargetState::opaque(crate::LIGHT_LAYERS_2D_FORMAT),
            ];
            pipelines_mrt[i] = engine.create_graphics_pipeline(&mrt_desc)?;
        }

        let mut hl_desc = GraphicsPipelineDesc::new(vs_module);
        hl_desc.label = Some("svg_2d_highlight".to_string());
        hl_desc.fragment_shader = Some(fs_highlight_module);
        hl_desc.topology = PrimitiveTopology::TriangleList;
        hl_desc.cull_mode = CullMode::None;
        hl_desc.front_face = FrontFace::CounterClockwise;
        hl_desc.polygon_mode = PolygonMode::Fill;
        hl_desc.depth_stencil = None;
        hl_desc.color_targets = vec![ColorTargetState {
            format: target_format,
            blend: Some(BlendMode2d::Alpha.blend_state()),
        }];
        hl_desc.push_constant_bytes = builtin_shaders::SVG_2D_PUSH_CONSTANT_BYTES;
        let highlight_pipeline = engine.create_graphics_pipeline(&hl_desc)?;

        let initial_bytes = SPRITE_2D_HEADER_BYTES
            + DEFAULT_INITIAL_SVG_INSTANCE_CAPACITY * GpuSvgInstance::STRIDE;
        let ring = RingStorageBuffer::new(engine, initial_bytes, "svg_2d_buf")?;

        let highlight_initial_bytes = SPRITE_2D_HEADER_BYTES
            + DEFAULT_INITIAL_SVG_HIGHLIGHT_CAPACITY * GpuSvgInstance::STRIDE;
        let highlight_ring =
            RingStorageBuffer::new(engine, highlight_initial_bytes, "svg_2d_highlight_buf")?;

        Ok(Self {
            pipelines,
            pipelines_mrt,
            highlight_pipeline,
            vs_module,
            fs_module,
            fs_mrt_module,
            fs_highlight_module,
            output_is_srgb: is_srgb_format(target_format),
            ring,
            highlight_ring,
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

    /// Uploads `view_proj`, `instances`, and optional `node_overrides` once into the next ring
    /// slot and emits generalized [`Draw2dPacket`]s into [`Frame2dDraw`] (`lit_batches` into
    /// `out.packets` using single-RT or MRT pipelines, and `unlit_batches` into `out.unlit_packets`).
    #[allow(clippy::too_many_arguments)]
    pub fn upload_and_emit_split_with_mrt(
        &mut self,
        engine: &mut GraphicsEngine,
        view_proj: Mat4,
        instances: &[GpuSvgInstance],
        node_overrides: &[GpuSvgNodeResolved],
        lit_batches: &[Svg2dBatch],
        unlit_batches: &[Svg2dBatch],
        use_mrt: bool,
        out: &mut Frame2dDraw,
    ) -> RhiResult<()> {
        if instances.is_empty() || (lit_batches.is_empty() && unlit_batches.is_empty()) {
            return Ok(());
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

        let build_packet = |batch: &Svg2dBatch, mrt: bool| -> Draw2dPacket {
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
                gradient_stop_buf: batch
                    .asset
                    .gradient_stop_buf_bindless
                    .unwrap_or(BindlessStorageBufferIndex::INVALID)
                    .raw(),
                gradient_xform_buf: batch
                    .asset
                    .gradient_xform_buf_bindless
                    .unwrap_or(BindlessStorageBufferIndex::INVALID)
                    .raw(),
                header_byte_offset: 0,
                instance_base_offset,
                node_base_offset,
                base_instance: batch.first_instance,
                pc_flags,
                _pad0: 0,
                viewport_width: 0.0,
                viewport_height: 0.0,
            };
            Draw2dPacket {
                kind: Draw2dKind::Svg,
                sort_key: batch.sort_key,
                pipeline: self.pipeline(batch.blend, mrt),
                resources: Draw2dResources::Svg {
                    asset_generation: batch.asset.generation,
                    instance_buf,
                    vertex_buf: batch.asset.vertex_buf_bindless,
                    index_buf: batch.asset.index_buf_bindless,
                    paint_buf: batch.asset.paint_buf_bindless,
                },
                push_constants: PushConstantBytes::new(&pc.to_le_bytes()),
                viewport_pc_offset: Some(Svg2dPushConstants::VIEWPORT_OFFSET),
                scissor: batch.scissor,
                draw: Draw2dCommand::VertexPulled {
                    vertex_count: batch.asset.index_count,
                    first_vertex: 0,
                    instance_count: batch.instance_count,
                },
            }
        };

        for batch in lit_batches {
            if batch.instance_count > 0 && batch.asset.index_count > 0 {
                out.push(build_packet(batch, use_mrt));
            }
        }
        for batch in unlit_batches {
            if batch.instance_count > 0 && batch.asset.index_count > 0 {
                out.push_unlit(build_packet(batch, false));
            }
        }

        Ok(())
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
                gradient_stop_buf: batch
                    .asset
                    .gradient_stop_buf_bindless
                    .unwrap_or(BindlessStorageBufferIndex::INVALID)
                    .raw(),
                gradient_xform_buf: batch
                    .asset
                    .gradient_xform_buf_bindless
                    .unwrap_or(BindlessStorageBufferIndex::INVALID)
                    .raw(),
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

    /// Uploads a single hovered SVG instance into the dedicated highlight ring buffer and
    /// emits a post-composite unlit draw packet using `shaders/svg_2d.slang::fs_main_highlight`.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_and_emit_highlight(
        &mut self,
        engine: &mut GraphicsEngine,
        view_proj: Mat4,
        asset: SvgAssetGpu,
        instance: GpuSvgInstance,
        node_overrides: &[GpuSvgNodeResolved],
        style: SpriteHighlightStyle,
        out: &mut Frame2dDraw,
    ) -> RhiResult<()> {
        if asset.index_count == 0 {
            return Ok(());
        }

        let instance_base_offset = SPRITE_2D_HEADER_BYTES as u32;
        let node_base_offset = instance_base_offset + GpuSvgInstance::STRIDE as u32;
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

        write_svg_instance_le(&instance, &mut self.staging_bytes);
        debug_assert_eq!(self.staging_bytes.len(), node_base_offset as usize);

        for node in node_overrides {
            write_svg_node_resolved_le(node, &mut self.staging_bytes);
        }

        let instance_buf = self
            .highlight_ring
            .write_next(engine, &self.staging_bytes)?;
        let pc_flags = if self.output_is_srgb {
            PC_FLAG_OUTPUT_LINEAR
        } else {
            0
        };

        let pc = Svg2dPushConstants {
            instance_buf: instance_buf.raw(),
            vertex_buf: asset.vertex_buf_bindless.raw(),
            index_buf: asset.index_buf_bindless.raw(),
            paint_buf: asset.paint_buf_bindless.raw(),
            gradient_stop_buf: asset
                .gradient_stop_buf_bindless
                .unwrap_or(BindlessStorageBufferIndex::INVALID)
                .raw(),
            gradient_xform_buf: asset
                .gradient_xform_buf_bindless
                .unwrap_or(BindlessStorageBufferIndex::INVALID)
                .raw(),
            header_byte_offset: 0,
            instance_base_offset,
            node_base_offset,
            base_instance: 0,
            pc_flags,
            _pad0: style.outline_color.pack_rgba8(),
            viewport_width: 0.0,
            viewport_height: 0.0,
        };

        out.push_unlit(Draw2dPacket {
            kind: Draw2dKind::Svg,
            sort_key: u64::MAX,
            pipeline: self.highlight_pipeline,
            resources: Draw2dResources::Svg {
                asset_generation: asset.generation,
                instance_buf,
                vertex_buf: asset.vertex_buf_bindless,
                index_buf: asset.index_buf_bindless,
                paint_buf: asset.paint_buf_bindless,
            },
            push_constants: PushConstantBytes::new(&pc.to_le_bytes()),
            viewport_pc_offset: Some(Svg2dPushConstants::VIEWPORT_OFFSET),
            scissor: None,
            draw: Draw2dCommand::VertexPulled {
                vertex_count: asset.index_count,
                first_vertex: 0,
                instance_count: 1,
            },
        });

        Ok(())
    }

    /// Retires all GPU resources owned by this renderer.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        self.ring.retire(engine)?;
        self.highlight_ring.retire(engine)?;
        for pipeline in self.pipelines {
            engine.retire_graphics_pipeline(pipeline)?;
        }
        for pipeline in self.pipelines_mrt {
            engine.retire_graphics_pipeline(pipeline)?;
        }
        engine.retire_graphics_pipeline(self.highlight_pipeline)?;
        engine.retire_shader_module(self.vs_module)?;
        engine.retire_shader_module(self.fs_module)?;
        engine.retire_shader_module(self.fs_mrt_module)?;
        engine.retire_shader_module(self.fs_highlight_module)?;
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
                pc[48..52].copy_from_slice(&(width as f32).to_le_bytes());
                pc[52..56].copy_from_slice(&(height as f32).to_le_bytes());
                encoder.set_push_constants(&pc);
                encoder.draw(packet.vertex_count, packet.instance_count, 0, 0);
            }
        }
    });
}

/// Phase 5 offscreen group-isolation helper: renders `group_packets` into a transient
/// offscreen RGBA target cleared to transparent black (`[0, 0, 0, 0]`), returning the
/// transient [`GraphTexture`] ready to be composited onto the main 2D target with group opacity.
pub fn record_svg_isolated_group_layer(
    graph: &mut RenderGraph,
    target_format: TextureFormat,
    dimensions: (u32, u32),
    group_packets: Vec<Svg2dStandalonePacket>,
) -> GraphTexture {
    let layer = graph.create_transient_texture(replicant_rhi::TextureDesc::d2(
        Some("svg_2d_isolated_group".to_string()),
        dimensions.0.max(1),
        dimensions.1.max(1),
        target_format,
        replicant_rhi::TextureUsage::RENDER_TARGET | replicant_rhi::TextureUsage::SAMPLED,
    ));
    record_standalone_svg_pass(
        graph,
        layer,
        None,
        dimensions,
        group_packets,
        LoadOp::Clear([0.0, 0.0, 0.0, 0.0]),
    );
    layer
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
                        crate::LIGHT_LAYERS_2D_FORMAT,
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

        let layers_byte_count = (width * height * 8) as usize;
        let layers_readback = if use_mrt {
            Some(
                engine
                    .create_buffer(BufferDesc {
                        label: Some("svg_layers_readback".to_string()),
                        size_bytes: layers_byte_count as u64,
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
            let mut raw = vec![0u8; layers_byte_count];
            engine.read_buffer(lb, 0, &mut raw).expect("read layers");
            raw.chunks_exact(8)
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
            occluder_id: 0,
            _pad: [0; 2],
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
                <rect x="40" y="40" width="20" height="20" fill="#ffff00"/>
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
        // Map SVG center (50, 50) to viewport center (50, 50) under the rotated/flipped basis.
        let origin = Vec2::splat(50.0) - (col0 * 50.0 + col1 * 50.0);
        let inst = [GpuSvgInstance {
            basis_xy: [col0.x, col0.y, col1.x, col1.y],
            origin_z_aa: [origin.x, origin.y, 0.0, 1.0],
            tint_rgba8: 0xFFFF_FFFF,
            flags: 0,
            light_layers: 1,
            node_override_offset: 0,
            node_override_count: 0,
            occluder_id: 0,
            _pad: [0; 2],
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

    #[test]
    fn frame_2d_interleaves_sprites_and_svgs_with_exact_painter_order_and_mrt() {
        use crate::color::Color;
        use crate::sprite_2d::{
            GpuSpriteInstance, Sprite2dBatch, Sprite2dRenderer, record_2d_lit_pass_mrt,
        };

        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "svg_frame2d_interleave_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let format = TextureFormat::Rgba8UnormSrgb;
        let mut sprite_renderer = Sprite2dRenderer::new(&mut engine, format).unwrap();
        let mut svg_renderer = Svg2dRenderer::new(&mut engine, format).unwrap();

        let svg_xml = r##"
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
                <circle cx="50" cy="50" r="35" fill="#00ff00"/>
            </svg>
        "##;
        let svg_asset = build_svg_gpu(&mut engine, svg_xml, 1);

        let view_proj = svg_ortho_100();
        let sampler = sprite_renderer.nearest_sampler_bindless();

        // Sprite 0 (back, sort_key = 10): full-screen red quad, light_layers = 0x1.
        let mut bg_sprite = GpuSpriteInstance::from_world_matrix(
            Mat4::from_translation(glam::Vec3::new(50.0, 50.0, 0.0)),
            Vec2::new(100.0, 100.0),
            Vec2::splat(0.5),
            [0.0, 0.0],
            [1.0, 1.0],
            Color::rgba(255, 0, 0, 255),
            0,
            None,
            sampler,
        );
        bg_sprite.light_layers = 0x1;

        // Sprite 1 (front, sort_key = 30): right-half blue quad (x in [50..100]), light_layers = 0x8.
        let mut fg_sprite = GpuSpriteInstance::from_world_matrix(
            Mat4::from_translation(glam::Vec3::new(75.0, 50.0, 0.0)),
            Vec2::new(50.0, 100.0),
            Vec2::splat(0.5),
            [0.0, 0.0],
            [1.0, 1.0],
            Color::rgba(0, 0, 255, 255),
            0,
            None,
            sampler,
        );
        fg_sprite.light_layers = 0x8;

        let sprite_batches = [
            Sprite2dBatch {
                blend: BlendMode2d::Alpha,
                scissor: None,
                first_instance: 0,
                instance_count: 1,
                sort_key: 10,
            },
            Sprite2dBatch {
                blend: BlendMode2d::Alpha,
                scissor: None,
                first_instance: 1,
                instance_count: 1,
                sort_key: 30,
            },
        ];

        // SVG (middle, sort_key = 20): green circle, light_layers = 0x4.
        let svg_instances = [identity_instance(0, 0x4)];
        let svg_batches = [Svg2dBatch {
            asset: svg_asset,
            blend: BlendMode2d::Premultiplied,
            scissor: None,
            first_instance: 0,
            instance_count: 1,
            sort_key: 20,
        }];

        let mut frame_2d = Frame2dDraw::new();
        sprite_renderer
            .upload_and_emit_split_with_mrt(
                &mut engine,
                view_proj,
                &[bg_sprite, fg_sprite],
                &sprite_batches,
                &[],
                true,
                &mut frame_2d,
            )
            .unwrap();
        svg_renderer
            .upload_and_emit_split_with_mrt(
                &mut engine,
                view_proj,
                &svg_instances,
                &[],
                &svg_batches,
                &[],
                true,
                &mut frame_2d,
            )
            .unwrap();

        let stats = frame_2d.stats();
        assert_eq!(stats.sprite_packets, 2);
        assert_eq!(stats.svg_packets, 1);
        assert_eq!(stats.svg_instances, 1);
        assert!(stats.svg_vertices > 0);

        let (width, height) = (64u32, 64u32);
        let color_tex = engine
            .create_texture(TextureDesc::d2(
                Some("interleave_color".to_string()),
                width,
                height,
                format,
                TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
            ))
            .unwrap();
        let layers_tex = engine
            .create_texture(TextureDesc::d2(
                Some("interleave_layers".to_string()),
                width,
                height,
                crate::LIGHT_LAYERS_2D_FORMAT,
                TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
            ))
            .unwrap();

        let mut graph = RenderGraph::new();
        let g_color = graph.import_texture_with_final_state(
            color_tex,
            ResourceState::Undefined,
            ResourceState::CopySrc,
        );
        let g_layers = graph.import_texture_with_final_state(
            layers_tex,
            ResourceState::Undefined,
            ResourceState::CopySrc,
        );
        record_2d_lit_pass_mrt(
            &mut graph,
            g_color,
            g_layers,
            (width, height),
            &frame_2d,
            LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
        );

        let compiled = graph.compile();
        assert_eq!(compiled.pass_count(), 1, "sprites and SVGs must share 1 unified pass");
        let (render_cmd, transient) = compiled.encode(&mut engine.device).unwrap();

        let byte_count = (width * height * 4) as usize;
        let color_rb = engine
            .create_buffer(BufferDesc {
                label: Some("interleave_color_rb".to_string()),
                size_bytes: byte_count as u64,
                usage: BufferUsage::COPY_DST,
                memory: MemoryLocation::GpuToCpu,
            })
            .unwrap();
        let layers_byte_count = (width * height * 8) as usize;
        let layers_rb = engine
            .create_buffer(BufferDesc {
                label: Some("interleave_layers_rb".to_string()),
                size_bytes: layers_byte_count as u64,
                usage: BufferUsage::COPY_DST,
                memory: MemoryLocation::GpuToCpu,
            })
            .unwrap();

        let mut copy_enc = CommandEncoder::new(engine.active_backend());
        {
            let mut xfer = copy_enc.begin_transfer_pass();
            xfer.copy_texture_to_buffer(
                color_tex,
                color_rb,
                BufferTextureCopy::full_2d(width, height),
            );
            xfer.copy_texture_to_buffer(
                layers_tex,
                layers_rb,
                BufferTextureCopy::full_2d(width, height),
            );
        }
        engine
            .device
            .submit(&[render_cmd, copy_enc.finish()], None)
            .unwrap();
        engine.wait_idle().unwrap();
        transient.release(&mut engine.device).unwrap();

        let mut raw_c = vec![0u8; byte_count];
        let mut raw_l = vec![0u8; layers_byte_count];
        engine.read_buffer(color_rb, 0, &mut raw_c).unwrap();
        engine.read_buffer(layers_rb, 0, &mut raw_l).unwrap();
        let px = |x: usize, y: usize| -> [u8; 4] {
            let o = (y * 64 + x) * 4;
            [raw_c[o], raw_c[o + 1], raw_c[o + 2], raw_c[o + 3]]
        };
        let layer = |x: usize, y: usize| -> u32 {
            let o = (y * 64 + x) * 8;
            u32::from_le_bytes([raw_l[o], raw_l[o + 1], raw_l[o + 2], raw_l[o + 3]])
        };

        // Top-left (4, 4): only red background sprite
        let p_bg = px(4, 4);
        assert!(p_bg[0] >= 250 && p_bg[1] <= 5 && p_bg[2] <= 5, "bg={p_bg:?}");
        assert_eq!(layer(4, 4), 0x1);

        // Center-left (22, 32): green SVG over red sprite
        let p_mid = px(22, 32);
        assert!(p_mid[0] <= 5 && p_mid[1] >= 250 && p_mid[2] <= 5, "mid={p_mid:?}");
        assert_eq!(layer(22, 32), 0x4);

        // Center-right (42, 32): blue foreground sprite over green SVG over red sprite
        let p_fg = px(42, 32);
        assert!(p_fg[0] <= 5 && p_fg[1] <= 5 && p_fg[2] >= 250, "fg={p_fg:?}");
        assert_eq!(layer(42, 32), 0x8);

        engine.retire_buffer(color_rb).unwrap();
        engine.retire_buffer(layers_rb).unwrap();
        engine.retire_texture(color_tex).unwrap();
        engine.retire_texture(layers_tex).unwrap();
        svg_asset.retire(&mut engine).unwrap();
        svg_renderer.retire(&mut engine).unwrap();
        sprite_renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn coalesce_svg_batches_preserves_order_and_splits_incompatible_variants() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "svg_batch_coalesce_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let renderer = Svg2dRenderer::new(&mut engine, TextureFormat::Rgba8UnormSrgb).unwrap();
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect width="10" height="10" fill="#fff"/></svg>"##;
        let gen1 = build_svg_gpu(&mut engine, svg, 1);
        let gen2 = build_svg_gpu(&mut engine, svg, 2);

        let entries = [
            // 0 & 1: identical gen1 + Premultiplied + lit -> merge into 1 batch of 2
            (gen1, BlendMode2d::Premultiplied, None, false, 10),
            (gen1, BlendMode2d::Premultiplied, None, false, 11),
            // 2: different blend (Additive) -> separate batch
            (gen1, BlendMode2d::Additive, None, false, 12),
            // 3: gen2 (different generation) -> separate batch
            (gen2, BlendMode2d::Premultiplied, None, false, 13),
            // 4: unlit -> routes to unlit_batches
            (gen1, BlendMode2d::Premultiplied, None, true, 14),
        ];

        let mut lit = Vec::new();
        let mut unlit = Vec::new();
        coalesce_svg_batches(&entries, &renderer, true, &mut lit, &mut unlit);

        assert_eq!(lit.len(), 3);
        assert_eq!(lit[0].first_instance, 0);
        assert_eq!(lit[0].instance_count, 2);
        assert_eq!(lit[1].first_instance, 2);
        assert_eq!(lit[1].instance_count, 1);
        assert_eq!(lit[2].first_instance, 3);
        assert_eq!(lit[2].instance_count, 1);
        assert_eq!(lit[2].asset.generation, 2);

        assert_eq!(unlit.len(), 1);
        assert_eq!(unlit[0].first_instance, 4);
        assert_eq!(unlit[0].instance_count, 1);

        gen1.retire(&mut engine).unwrap();
        gen2.retire(&mut engine).unwrap();
        renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn gpu_linear_and_radial_gradients_with_spread_and_focal_point() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "svg_gpu_gradients_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let format = TextureFormat::Rgba8UnormSrgb;
        let mut renderer = Svg2dRenderer::new(&mut engine, format).unwrap();

        // 1. Horizontal LinearGradient (Red -> Blue, objectBoundingBox, pad)
        let lin_svg = r##"
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
                <defs>
                    <linearGradient id="lg" x1="0%" y1="0%" x2="100%" y2="0%">
                        <stop offset="0%" stop-color="#ff0000"/>
                        <stop offset="100%" stop-color="#0000ff"/>
                    </linearGradient>
                </defs>
                <rect x="0" y="0" width="100" height="100" fill="url(#lg)"/>
            </svg>
        "##;
        let lin_asset = build_svg_gpu(&mut engine, lin_svg, 1);
        let inst = [identity_instance(0, 1)];
        let lin_batch = [Svg2dBatch {
            asset: lin_asset,
            blend: BlendMode2d::Premultiplied,
            scissor: None,
            first_instance: 0,
            instance_count: 1,
            sort_key: 0,
        }];
        let (lin_px, _) = render_and_readback(
            &mut engine,
            &mut renderer,
            format,
            64,
            64,
            [0.0, 0.0, 0.0, 1.0],
            svg_ortho_100(),
            &inst,
            &lin_batch,
            false,
        );
        let left = lin_px[32 * 64 + 2];
        let mid = lin_px[32 * 64 + 32];
        let right = lin_px[32 * 64 + 61];
        assert!(left[0] >= 230 && left[2] <= 25, "left={left:?}");
        assert!(
            (mid[0] as i32 - mid[2] as i32).abs() <= 20 && mid[0] >= 100,
            "mid={mid:?}"
        );
        assert!(right[2] >= 230 && right[0] <= 25, "right={right:?}");

        // 2. RadialGradient with off-center focal point (White at focal (30,50) -> Blue at radius 40)
        let rad_svg = r##"
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
                <defs>
                    <radialGradient id="rg" gradientUnits="userSpaceOnUse"
                                    cx="50" cy="50" r="40" fx="30" fy="50">
                        <stop offset="0%" stop-color="#ffffff"/>
                        <stop offset="100%" stop-color="#0000ff"/>
                    </radialGradient>
                </defs>
                <circle cx="50" cy="50" r="40" fill="url(#rg)"/>
            </svg>
        "##;
        let rad_asset = build_svg_gpu(&mut engine, rad_svg, 1);
        let rad_batch = [Svg2dBatch {
            asset: rad_asset,
            blend: BlendMode2d::Premultiplied,
            scissor: None,
            first_instance: 0,
            instance_count: 1,
            sort_key: 0,
        }];
        let (rad_px, _) = render_and_readback(
            &mut engine,
            &mut renderer,
            format,
            64,
            64,
            [0.0, 0.0, 0.0, 1.0],
            svg_ortho_100(),
            &inst,
            &rad_batch,
            false,
        );
        // Focal point (30, 50) maps to pixel (~19, 32); outer right (88, 50) maps to (~56, 32).
        let focal_px = rad_px[32 * 64 + 19];
        let edge_px = rad_px[32 * 64 + 56];
        assert!(
            focal_px[0] >= 230 && focal_px[1] >= 230 && focal_px[2] >= 230,
            "focal={focal_px:?}"
        );
        assert!(
            edge_px[2] >= 230 && edge_px[0] <= 40 && edge_px[1] <= 40,
            "edge={edge_px:?}"
        );

        lin_asset.retire(&mut engine).unwrap();
        rad_asset.retire(&mut engine).unwrap();
        renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }
}
