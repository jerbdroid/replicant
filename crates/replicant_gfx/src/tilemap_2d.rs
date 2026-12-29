//! Chunked GPU 2D tilemap renderer backed by bindless storage buffers.
//!
//! Draws 1 quad per visible chunk (`draw(6, chunk_count, 0, 0)`) and emits standard
//! [`Sprite2dDrawPacket`]s with explicit `sort_key`s into [`Frame2dDraw`] so ground,
//! midground, and foreground tilemap layers interleave cleanly with sprites inside
//! a single `"sprite_2d"` render pass.

use glam::Mat4;
use replicant_rhi::{
    BindlessSamplerIndex, BindlessTextureIndex, ColorTargetState, CullMode, FrontFace,
    GraphicsPipelineDesc, PipelineId, PolygonMode, PrimitiveTopology, PushConstantBytes,
    RhiResult, ScissorRect, ShaderModuleId, TextureFormat,
};

use crate::GraphicsEngine;
use crate::color::Color;
use crate::material::builtin_shaders;
use crate::ring_buffer::RingStorageBuffer;
use crate::sprite_2d::{
    BlendMode2d, Draw2dCommand, Draw2dKind, Draw2dPacket, Draw2dResources, Frame2dDraw,
    SPRITE_2D_HEADER_BYTES,
};

/// Push-constant flag: convert sRGB tint color to linear for `*Srgb` render targets.
const PC_FLAG_OUTPUT_LINEAR: u32 = 1 << 0;

/// Default initial chunk descriptor capacity per ring slot.
const DEFAULT_INITIAL_CHUNK_CAPACITY: usize = 128;

/// Default initial `u32` packed tile capacity per ring slot (e.g. 64 chunks of 16x16 tiles).
const DEFAULT_INITIAL_TILE_U32_CAPACITY: usize = 64 * 16 * 16;

/// 80-byte GPU chunk descriptor matching `shaders/tilemap_chunk_2d.slang`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuTileChunkDesc {
    /// `[origin_x, origin_y, world_w, world_h]`
    pub origin_size: [f32; 4],
    /// `[world_z, offset_uv_x, offset_uv_y, 0.0]`
    pub z_uv_offset: [f32; 4],
    /// `[tile_uv_w, tile_uv_h, stride_uv_x, stride_uv_y]`
    pub uv_step: [f32; 4],
    /// `[tiles_x, tiles_y, tile_data_offset_u32, tileset_cols]`
    pub grid_info: [u32; 4],
    /// `[texture_idx, sampler_idx, color_rgba8, light_layers]`
    pub bindings: [u32; 4],
}

impl GpuTileChunkDesc {
    pub const STRIDE: usize = 80;

    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[must_use]
    pub fn new(
        origin: [f32; 2],
        world_size: [f32; 2],
        world_z: f32,
        uv_offset: [f32; 2],
        tile_uv_size: [f32; 2],
        stride_uv: [f32; 2],
        tiles_xy: [u32; 2],
        tile_data_offset_u32: u32,
        tileset_cols: u32,
        texture: BindlessTextureIndex,
        sampler: BindlessSamplerIndex,
        color: Color,
    ) -> Self {
        Self {
            origin_size: [origin[0], origin[1], world_size[0], world_size[1]],
            z_uv_offset: [world_z, uv_offset[0], uv_offset[1], 0.0],
            uv_step: [tile_uv_size[0], tile_uv_size[1], stride_uv[0], stride_uv[1]],
            grid_info: [
                tiles_xy[0].max(1),
                tiles_xy[1].max(1),
                tile_data_offset_u32,
                tileset_cols.max(1),
            ],
            bindings: [texture.raw(), sampler.raw(), color.pack_rgba8(), 1],
        }
    }

    /// Serializes this chunk descriptor into 80 little-endian bytes.
    #[inline]
    pub fn write_le_bytes(&self, dst: &mut Vec<u8>) {
        for v in self.origin_size {
            dst.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.z_uv_offset {
            dst.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.uv_step {
            dst.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.grid_info {
            dst.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.bindings {
            dst.extend_from_slice(&v.to_le_bytes());
        }
    }
}

/// Contiguous slice of [`GpuTileChunkDesc`]s sharing a sorting key and optional scissor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tilemap2dBatch {
    pub first_chunk: u32,
    pub chunk_count: u32,
    pub sort_key: u64,
    pub scissor: Option<ScissorRect>,
}

fn is_srgb_format(format: TextureFormat) -> bool {
    matches!(
        format,
        TextureFormat::Rgba8UnormSrgb | TextureFormat::Bgra8UnormSrgb
    )
}

/// Ring-buffered GPU chunked tilemap renderer.
pub struct Tilemap2dRenderer {
    pipeline: PipelineId,
    pipeline_mrt: PipelineId,
    vs_module: ShaderModuleId,
    fs_module: ShaderModuleId,
    fs_mrt_module: ShaderModuleId,
    output_is_srgb: bool,
    chunk_ring: RingStorageBuffer,
    tile_data_ring: RingStorageBuffer,
    chunk_staging: Vec<u8>,
    tile_staging: Vec<u8>,
}

impl Tilemap2dRenderer {
    /// Creates the alpha-blended chunked tilemap pipeline and ring storage buffers.
    pub fn new(engine: &mut GraphicsEngine, target_format: TextureFormat) -> RhiResult<Self> {
        let vs_module = engine.create_shader_asset(&builtin_shaders::tilemap_chunk_2d_vs())?;
        let fs_module = engine.create_shader_asset(&builtin_shaders::tilemap_chunk_2d_fs())?;
        let fs_mrt_module =
            engine.create_shader_asset(&builtin_shaders::tilemap_chunk_2d_fs_mrt())?;

        let mut desc = GraphicsPipelineDesc::new(vs_module);
        desc.label = Some("tilemap_chunk_2d".to_string());
        desc.fragment_shader = Some(fs_module);
        desc.topology = PrimitiveTopology::TriangleList;
        desc.cull_mode = CullMode::None;
        desc.front_face = FrontFace::CounterClockwise;
        desc.polygon_mode = PolygonMode::Fill;
        desc.depth_stencil = None;
        desc.color_targets = vec![ColorTargetState {
            format: target_format,
            blend: Some(BlendMode2d::Alpha.blend_state()),
        }];
        desc.push_constant_bytes = builtin_shaders::TILEMAP_CHUNK_2D_PUSH_CONSTANT_BYTES;
        let pipeline = engine.create_graphics_pipeline(&desc)?;

        let mut mrt_desc = desc;
        mrt_desc.label = Some("tilemap_chunk_2d_mrt".to_string());
        mrt_desc.fragment_shader = Some(fs_mrt_module);
        mrt_desc.color_targets = vec![
            ColorTargetState {
                format: target_format,
                blend: Some(BlendMode2d::Alpha.blend_state()),
            },
            ColorTargetState::opaque(crate::LIGHT_LAYERS_2D_FORMAT),
        ];
        let pipeline_mrt = engine.create_graphics_pipeline(&mrt_desc)?;

        let chunk_bytes =
            SPRITE_2D_HEADER_BYTES + DEFAULT_INITIAL_CHUNK_CAPACITY * GpuTileChunkDesc::STRIDE;
        let chunk_ring = RingStorageBuffer::new(engine, chunk_bytes, "tilemap_chunk_desc_buf")?;
        let tile_bytes = DEFAULT_INITIAL_TILE_U32_CAPACITY * 4;
        let tile_data_ring = RingStorageBuffer::new(engine, tile_bytes, "tilemap_tile_data_buf")?;

        Ok(Self {
            pipeline,
            pipeline_mrt,
            vs_module,
            fs_module,
            fs_mrt_module,
            output_is_srgb: is_srgb_format(target_format),
            chunk_ring,
            tile_data_ring,
            chunk_staging: Vec::with_capacity(chunk_bytes),
            tile_staging: Vec::with_capacity(tile_bytes),
        })
    }

    /// Uploads `view_proj`, `chunks`, and `tile_data` into the ring buffers and emits one
    /// [`Sprite2dDrawPacket`] per non-empty batch into `out`.
    pub fn upload_and_emit(
        &mut self,
        engine: &mut GraphicsEngine,
        view_proj: Mat4,
        chunks: &[GpuTileChunkDesc],
        tile_data: &[u32],
        batches: &[Tilemap2dBatch],
        out: &mut Frame2dDraw,
    ) -> RhiResult<()> {
        self.upload_and_emit_with_mrt(engine, view_proj, chunks, tile_data, batches, false, out)
    }

    /// Uploads `view_proj`, `chunks`, and `tile_data` into the ring buffers and emits one
    /// [`Sprite2dDrawPacket`] per non-empty batch into `out` (using the MRT light-layers
    /// pipeline when `use_mrt` is `true`).
    #[allow(clippy::too_many_arguments)]
    pub fn upload_and_emit_with_mrt(
        &mut self,
        engine: &mut GraphicsEngine,
        view_proj: Mat4,
        chunks: &[GpuTileChunkDesc],
        tile_data: &[u32],
        batches: &[Tilemap2dBatch],
        use_mrt: bool,
        out: &mut Frame2dDraw,
    ) -> RhiResult<()> {
        if chunks.is_empty() || tile_data.is_empty() || batches.is_empty() {
            return Ok(());
        }

        let total_chunk_bytes =
            SPRITE_2D_HEADER_BYTES + chunks.len() * GpuTileChunkDesc::STRIDE;
        self.chunk_staging.clear();
        self.chunk_staging.reserve(total_chunk_bytes);
        for col in view_proj.to_cols_array_2d() {
            for v in col {
                self.chunk_staging.extend_from_slice(&v.to_le_bytes());
            }
        }
        for chunk in chunks {
            chunk.write_le_bytes(&mut self.chunk_staging);
        }

        self.tile_staging.clear();
        self.tile_staging.reserve(tile_data.len() * 4);
        for &tile in tile_data {
            self.tile_staging.extend_from_slice(&tile.to_le_bytes());
        }

        let chunk_buf_idx = self.chunk_ring.write_next(engine, &self.chunk_staging)?;
        let tile_buf_idx = self.tile_data_ring.write_next(engine, &self.tile_staging)?;
        let pc_flags = if self.output_is_srgb {
            PC_FLAG_OUTPUT_LINEAR
        } else {
            0
        };

        let header_byte_offset: u32 = 0;
        let chunk_base_byte_offset: u32 = SPRITE_2D_HEADER_BYTES as u32;
        let active_pipeline = if use_mrt {
            self.pipeline_mrt
        } else {
            self.pipeline
        };

        for batch in batches {
            if batch.chunk_count == 0 {
                continue;
            }
            let mut pc = [0u8; 32];
            pc[0..4].copy_from_slice(&chunk_buf_idx.raw().to_le_bytes());
            pc[4..8].copy_from_slice(&tile_buf_idx.raw().to_le_bytes());
            pc[8..12].copy_from_slice(&header_byte_offset.to_le_bytes());
            pc[12..16].copy_from_slice(&chunk_base_byte_offset.to_le_bytes());
            pc[16..20].copy_from_slice(&batch.first_chunk.to_le_bytes());
            pc[20..24].copy_from_slice(&pc_flags.to_le_bytes());

            out.push(Draw2dPacket {
                kind: Draw2dKind::Tilemap,
                sort_key: batch.sort_key,
                pipeline: active_pipeline,
                resources: Draw2dResources::Tilemap {
                    chunk_buf: chunk_buf_idx,
                    tile_buf: tile_buf_idx,
                },
                push_constants: PushConstantBytes::new(&pc),
                viewport_pc_offset: Some(24),
                scissor: batch.scissor,
                draw: Draw2dCommand::VertexPulled {
                    vertex_count: 6,
                    first_vertex: 0,
                    instance_count: batch.chunk_count,
                },
            });
        }

        Ok(())
    }

    /// Retires all GPU resources owned by this renderer.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        self.chunk_ring.retire(engine)?;
        self.tile_data_ring.retire(engine)?;
        engine.retire_graphics_pipeline(self.pipeline)?;
        engine.retire_graphics_pipeline(self.pipeline_mrt)?;
        engine.retire_shader_module(self.vs_module)?;
        engine.retire_shader_module(self.fs_module)?;
        engine.retire_shader_module(self.fs_mrt_module)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sprite_2d::record_2d_pass;
    use crate::{GraphicsConfig, RenderGraph};
    use replicant_rhi::LoadOp;

    #[test]
    fn gpu_tile_chunk_desc_is_80_bytes() {
        assert_eq!(std::mem::size_of::<GpuTileChunkDesc>(), 80);
        assert_eq!(GpuTileChunkDesc::STRIDE, 80);

        let desc = GpuTileChunkDesc::new(
            [0.0, 0.0],
            [16.0, 16.0],
            0.0,
            [0.0, 0.0],
            [0.25, 0.25],
            [0.25, 0.25],
            [16, 16],
            0,
            4,
            BindlessTextureIndex::new(1),
            BindlessSamplerIndex::new(2),
            Color::WHITE,
        );
        let mut bytes = Vec::new();
        desc.write_le_bytes(&mut bytes);
        assert_eq!(bytes.len(), 80);
    }

    #[test]
    fn tilemap_2d_renderer_boots_uploads_and_encodes_pass_on_headless_gpu() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "tilemap_2d_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let mut renderer = Tilemap2dRenderer::new(&mut engine, TextureFormat::Rgba8Unorm).unwrap();
        let chunks = vec![GpuTileChunkDesc::new(
            [0.0, 0.0],
            [4.0, 4.0],
            0.0,
            [0.0, 0.0],
            [0.5, 0.5],
            [0.5, 0.5],
            [4, 4],
            0,
            2,
            BindlessTextureIndex::INVALID,
            BindlessSamplerIndex::INVALID,
            Color::WHITE,
        )];
        let tile_data = vec![1u32; 16];
        let batches = vec![Tilemap2dBatch {
            first_chunk: 0,
            chunk_count: 1,
            sort_key: 100,
            scissor: None,
        }];

        let mut frame_2d = Frame2dDraw::new();
        renderer
            .upload_and_emit(
                &mut engine,
                Mat4::IDENTITY,
                &chunks,
                &tile_data,
                &batches,
                &mut frame_2d,
            )
            .unwrap();
        assert_eq!(frame_2d.len(), 1);

        let mut graph = RenderGraph::new();
        let target = graph.create_color_target("target", 64, 64, TextureFormat::Rgba8Unorm);
        record_2d_pass(
            &mut graph,
            target,
            (64, 64),
            &frame_2d,
            LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
        );
        let compiled = graph.compile();
        assert_eq!(compiled.pass_count(), 1);
        let (_cmd, transient) = compiled.encode(&mut engine.device).unwrap();
        transient.release(&mut engine.device).unwrap();

        renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }
}
