//! Screen-space instanced quad renderer backed by vertex pulling from the
//! global bindless storage-buffer heap.
//!
//! Used by text rendering, the debug console, and any future screen-space
//! debug overlays. Emits [`OverlayPacket`]s into [`FrameOverlay`].

use replicant_rhi::{
    BindlessSamplerIndex, BindlessStorageBufferIndex, BindlessTextureIndex, BufferDesc, BufferId,
    BufferUsage, ColorTargetState, CullMode, FrontFace, GraphicsPipelineDesc, MemoryLocation,
    PipelineId, PolygonMode, PrimitiveTopology, RhiResult, SamplerDesc, SamplerId, ScissorRect,
    ShaderModuleId, TextureFormat,
};

use crate::GraphicsEngine;
use crate::material::builtin_shaders;
use crate::overlay::{FrameOverlay, OverlayPacket};

/// Quad flag: ignore atlas texture and render a solid-color rectangle.
pub const SCREEN_QUAD_FLAG_SOLID: u32 = 1 << 0;

/// Push-constant flag: convert vertex sRGB color to linear for `*Srgb` render targets.
const PC_FLAG_OUTPUT_LINEAR: u32 = 1 << 0;

/// Default initial quad capacity per ring-buffered frame slot.
const DEFAULT_INITIAL_QUAD_CAPACITY: usize = 1024;

/// 32-byte GPU-friendly screen-space quad instance (vertex-pulled via `g_buffers[]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScreenQuad {
    /// Top-left corner in physical pixels.
    pub pos: [f32; 2],
    /// Width and height in physical pixels.
    pub size: [f32; 2],
    /// Atlas UV top-left encoded as normalized `u16` (`0..=65535`).
    pub uv_min: [u16; 2],
    /// Atlas UV bottom-right encoded as normalized `u16` (`0..=65535`).
    pub uv_max: [u16; 2],
    /// Packed RGBA8 sRGB-encoded color (`r | (g << 8) | (b << 16) | (a << 24)`).
    pub color: u32,
    /// Bitmask of `SCREEN_QUAD_FLAG_*`.
    pub flags: u32,
}

impl ScreenQuad {
    pub const STRIDE: usize = 32;

    /// Packs `[r, g, b, a]` bytes into the `u32` expected by `shaders/screen_quad.slang`.
    #[inline]
    #[must_use]
    pub const fn pack_rgba8(rgba: [u8; 4]) -> u32 {
        (rgba[0] as u32)
            | ((rgba[1] as u32) << 8)
            | ((rgba[2] as u32) << 16)
            | ((rgba[3] as u32) << 24)
    }

    /// Encodes a `[0.0, 1.0]` UV coordinate as `u16`.
    #[inline]
    #[must_use]
    pub fn pack_uv(uv: [f32; 2]) -> [u16; 2] {
        [
            (uv[0].clamp(0.0, 1.0) * 65535.0).round() as u16,
            (uv[1].clamp(0.0, 1.0) * 65535.0).round() as u16,
        ]
    }

    /// Creates a solid-color rectangle quad in physical pixel coordinates.
    #[inline]
    #[must_use]
    pub const fn solid(pos: [f32; 2], size: [f32; 2], rgba: [u8; 4]) -> Self {
        Self {
            pos,
            size,
            uv_min: [0, 0],
            uv_max: [0, 0],
            color: Self::pack_rgba8(rgba),
            flags: SCREEN_QUAD_FLAG_SOLID,
        }
    }

    /// Creates a textured/glyph quad in physical pixel coordinates.
    #[inline]
    #[must_use]
    pub const fn textured(
        pos: [f32; 2],
        size: [f32; 2],
        uv_min: [u16; 2],
        uv_max: [u16; 2],
        rgba: [u8; 4],
    ) -> Self {
        Self {
            pos,
            size,
            uv_min,
            uv_max,
            color: Self::pack_rgba8(rgba),
            flags: 0,
        }
    }

    /// Serializes this quad into 32 little-endian bytes.
    #[inline]
    pub fn write_le_bytes(&self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.pos[0].to_le_bytes());
        dst.extend_from_slice(&self.pos[1].to_le_bytes());
        dst.extend_from_slice(&self.size[0].to_le_bytes());
        dst.extend_from_slice(&self.size[1].to_le_bytes());
        let uv_min_pack = (self.uv_min[0] as u32) | ((self.uv_min[1] as u32) << 16);
        let uv_max_pack = (self.uv_max[0] as u32) | ((self.uv_max[1] as u32) << 16);
        dst.extend_from_slice(&uv_min_pack.to_le_bytes());
        dst.extend_from_slice(&uv_max_pack.to_le_bytes());
        dst.extend_from_slice(&self.color.to_le_bytes());
        dst.extend_from_slice(&self.flags.to_le_bytes());
    }
}

/// Filter mode for sampling the atlas texture of a [`QuadBatch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuadFilter {
    /// Crisp nearest-neighbor sampling (ideal for integer-scaled bitmap fonts).
    #[default]
    Nearest,
    /// Bilinear filtering (for smooth/scaled glyphs or icons).
    Linear,
}

/// A contiguous batch of [`ScreenQuad`]s sharing atlas texture, filter, scissor, and layer.
#[derive(Debug, Clone, Copy)]
pub struct QuadBatch<'a> {
    pub quads: &'a [ScreenQuad],
    /// Bindless texture index of the atlas, or `None` for solid-only batches.
    pub atlas_texture: Option<BindlessTextureIndex>,
    pub filter: QuadFilter,
    pub scissor: Option<ScissorRect>,
    pub sort_key: u32,
}

#[derive(Debug)]
struct QuadRingSlot {
    buffer: BufferId,
    bindless: BindlessStorageBufferIndex,
    capacity: usize,
}

/// Ring-buffered screen-space quad uploader and pipeline owner.
///
/// Allocates one `CpuToGpu` storage buffer per `frames_in_flight` slot so CPU
/// writes never race with an in-flight GPU frame.
pub struct ScreenQuadRenderer {
    pipeline: PipelineId,
    vs_module: ShaderModuleId,
    fs_module: ShaderModuleId,
    nearest_sampler: SamplerId,
    nearest_sampler_bindless: BindlessSamplerIndex,
    linear_sampler: SamplerId,
    linear_sampler_bindless: BindlessSamplerIndex,
    output_is_srgb: bool,
    ring: Vec<QuadRingSlot>,
    cursor: usize,
    staging_bytes: Vec<u8>,
}

fn is_srgb_format(format: TextureFormat) -> bool {
    matches!(
        format,
        TextureFormat::Rgba8UnormSrgb | TextureFormat::Bgra8UnormSrgb
    )
}

fn allocate_quad_slot(
    engine: &mut GraphicsEngine,
    capacity: usize,
    slot_idx: usize,
) -> RhiResult<QuadRingSlot> {
    let cap = capacity.max(1);
    let buffer = engine.create_buffer(BufferDesc {
        label: Some(format!("screen_quad_buf_slot{slot_idx}")),
        size_bytes: (cap * ScreenQuad::STRIDE) as u64,
        usage: BufferUsage::STORAGE,
        memory: MemoryLocation::CpuToGpu,
    })?;
    let bindless = engine
        .buffer_storage_index(buffer)?
        .unwrap_or(BindlessStorageBufferIndex::INVALID);
    Ok(QuadRingSlot {
        buffer,
        bindless,
        capacity: cap,
    })
}

impl ScreenQuadRenderer {
    /// Creates the alpha-blended screen-quad pipeline, nearest & linear clamp
    /// samplers, and per-frame-in-flight storage buffer ring for `target_format`.
    pub fn new(engine: &mut GraphicsEngine, target_format: TextureFormat) -> RhiResult<Self> {
        let vs_module = engine.create_shader_asset(&builtin_shaders::screen_quad_vs())?;
        let fs_module = engine.create_shader_asset(&builtin_shaders::screen_quad_fs())?;

        let mut pipe_desc = GraphicsPipelineDesc::new(vs_module);
        pipe_desc.label = Some("screen_quad_overlay".to_string());
        pipe_desc.fragment_shader = Some(fs_module);
        pipe_desc.topology = PrimitiveTopology::TriangleList;
        pipe_desc.cull_mode = CullMode::None;
        pipe_desc.front_face = FrontFace::CounterClockwise;
        pipe_desc.polygon_mode = PolygonMode::Fill;
        pipe_desc.depth_stencil = None;
        pipe_desc.color_targets = vec![ColorTargetState::alpha_blended(target_format)];
        pipe_desc.push_constant_bytes = builtin_shaders::SCREEN_QUAD_PUSH_CONSTANT_BYTES;

        let pipeline = engine.create_graphics_pipeline(&pipe_desc)?;

        let nearest_sampler =
            engine.create_sampler(&SamplerDesc::nearest_clamp().with_label("screen_quad_nearest"))?;
        let nearest_sampler_bindless = engine.sampler_bindless_index(nearest_sampler)?;

        let linear_sampler =
            engine.create_sampler(&SamplerDesc::linear_clamp().with_label("screen_quad_linear"))?;
        let linear_sampler_bindless = engine.sampler_bindless_index(linear_sampler)?;

        let slot_count = engine.frames_in_flight().max(1);
        let mut ring = Vec::with_capacity(slot_count);
        for i in 0..slot_count {
            ring.push(allocate_quad_slot(engine, DEFAULT_INITIAL_QUAD_CAPACITY, i)?);
        }

        Ok(Self {
            pipeline,
            vs_module,
            fs_module,
            nearest_sampler,
            nearest_sampler_bindless,
            linear_sampler,
            linear_sampler_bindless,
            output_is_srgb: is_srgb_format(target_format),
            ring,
            cursor: 0,
            staging_bytes: Vec::with_capacity(DEFAULT_INITIAL_QUAD_CAPACITY * ScreenQuad::STRIDE),
        })
    }

    /// Uploads all quads in `batches` into the next ring slot (growing the slot
    /// buffer if necessary) and appends one [`OverlayPacket`] per non-empty batch
    /// to `out`.
    pub fn upload_and_emit(
        &mut self,
        engine: &mut GraphicsEngine,
        viewport_dimensions: (u32, u32),
        batches: &[QuadBatch<'_>],
        out: &mut FrameOverlay,
    ) -> RhiResult<()> {
        let total_quads: usize = batches.iter().map(|b| b.quads.len()).sum();
        if total_quads == 0 {
            return Ok(());
        }

        let slot_idx = self.cursor % self.ring.len();
        self.cursor = self.cursor.wrapping_add(1);

        if total_quads > self.ring[slot_idx].capacity {
            let new_cap = total_quads
                .next_power_of_two()
                .max(self.ring[slot_idx].capacity * 2);
            let old = std::mem::replace(
                &mut self.ring[slot_idx],
                allocate_quad_slot(engine, new_cap, slot_idx)?,
            );
            engine.retire_buffer(old.buffer)?;
        }

        self.staging_bytes.clear();
        self.staging_bytes.reserve(total_quads * ScreenQuad::STRIDE);
        for batch in batches {
            for quad in batch.quads {
                quad.write_le_bytes(&mut self.staging_bytes);
            }
        }

        let slot = &self.ring[slot_idx];
        engine.write_buffer(slot.buffer, 0, &self.staging_bytes)?;

        let inv_w = 1.0 / (viewport_dimensions.0.max(1) as f32);
        let inv_h = 1.0 / (viewport_dimensions.1.max(1) as f32);
        let pc_flags = if self.output_is_srgb {
            PC_FLAG_OUTPUT_LINEAR
        } else {
            0
        };

        let mut base_instance: u32 = 0;
        for batch in batches {
            if batch.quads.is_empty() {
                continue;
            }
            let count = batch.quads.len() as u32;
            let atlas_idx = batch
                .atlas_texture
                .unwrap_or(BindlessTextureIndex::INVALID)
                .raw();
            let sampler_idx = match batch.filter {
                QuadFilter::Nearest => self.nearest_sampler_bindless.raw(),
                QuadFilter::Linear => self.linear_sampler_bindless.raw(),
            };

            let mut pc = [0u8; 32];
            pc[0..4].copy_from_slice(&slot.bindless.raw().to_le_bytes());
            pc[4..8].copy_from_slice(&atlas_idx.to_le_bytes());
            pc[8..12].copy_from_slice(&sampler_idx.to_le_bytes());
            pc[12..16].copy_from_slice(&base_instance.to_le_bytes());
            pc[16..20].copy_from_slice(&inv_w.to_le_bytes());
            pc[20..24].copy_from_slice(&inv_h.to_le_bytes());
            pc[24..28].copy_from_slice(&pc_flags.to_le_bytes());
            pc[28..32].copy_from_slice(&0u32.to_le_bytes());

            out.push(OverlayPacket::new(
                self.pipeline,
                &pc,
                batch.scissor,
                6,
                count,
                batch.sort_key,
            ));

            base_instance = base_instance.saturating_add(count);
        }

        Ok(())
    }

    /// Retires all GPU resources owned by this renderer.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        for slot in self.ring {
            engine.retire_buffer(slot.buffer)?;
        }
        engine.retire_sampler(self.nearest_sampler)?;
        engine.retire_sampler(self.linear_sampler)?;
        engine.retire_graphics_pipeline(self.pipeline)?;
        engine.retire_shader_module(self.vs_module)?;
        engine.retire_shader_module(self.fs_module)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GraphicsConfig;

    #[test]
    fn screen_quad_serialization_is_32_bytes_and_little_endian() {
        assert_eq!(std::mem::size_of::<ScreenQuad>(), ScreenQuad::STRIDE);
        let q = ScreenQuad::textured(
            [10.0, 20.0],
            [8.0, 16.0],
            ScreenQuad::pack_uv([0.0, 0.5]),
            ScreenQuad::pack_uv([1.0, 1.0]),
            [0x11, 0x22, 0x33, 0xFF],
        );
        let mut bytes = Vec::new();
        q.write_le_bytes(&mut bytes);
        assert_eq!(bytes.len(), 32);
        assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 0xFF332211);
        assert_eq!(u32::from_le_bytes(bytes[28..32].try_into().unwrap()), 0);
    }

    #[test]
    fn screen_quad_renderer_uploads_grows_and_emits_packets_on_gpu() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "screen_quad_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let mut renderer = ScreenQuadRenderer::new(&mut engine, TextureFormat::Rgba8Unorm)
            .expect("renderer creation should succeed");
        let mut overlay = FrameOverlay::new();

        // Emit > initial capacity across two batches with different scissors/layers.
        let big_batch = vec![ScreenQuad::solid([0.0, 0.0], [10.0, 10.0], [255, 0, 0, 255]); 1500];
        let small_batch = vec![ScreenQuad::solid([10.0, 10.0], [5.0, 5.0], [0, 255, 0, 255]); 3];
        renderer
            .upload_and_emit(
                &mut engine,
                (1280, 720),
                &[
                    QuadBatch {
                        quads: &big_batch,
                        atlas_texture: None,
                        filter: QuadFilter::Nearest,
                        scissor: None,
                        sort_key: 1,
                    },
                    QuadBatch {
                        quads: &small_batch,
                        atlas_texture: None,
                        filter: QuadFilter::Nearest,
                        scissor: Some(ScissorRect::new(0, 0, 100, 100)),
                        sort_key: 2,
                    },
                ],
                &mut overlay,
            )
            .expect("upload_and_emit should succeed");

        assert_eq!(overlay.len(), 2);
        assert_eq!(overlay.packets()[0].instance_count, 1500);
        assert_eq!(overlay.packets()[1].instance_count, 3);
        // Verify base_instance of second batch == 1500 (bytes 12..16 of push constants).
        let base_inst = u32::from_le_bytes(
            overlay.packets()[1].push_constants[12..16]
                .try_into()
                .unwrap(),
        );
        assert_eq!(base_inst, 1500);

        renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }
}
