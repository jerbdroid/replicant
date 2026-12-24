use std::fmt;

use crate::handles::{BufferId, PipelineId, TextureId};
use crate::sampler::FilterMode;
use crate::types::{Backend, BarrierBatch, RenderPassDesc};

/// Guaranteed minimum push-constant capacity across Vulkan 1.3 (`maxPushConstantsSize`),
/// DX12 root constants, and Metal `setBytes`.
pub const MAX_PUSH_CONSTANT_BYTES: usize = 128;

/// Element format for an index buffer bound via [`RenderPassEncoder::bind_index_buffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexFormat {
    Uint16,
    Uint32,
}

/// Dynamic rasterization viewport rectangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

impl Viewport {
    #[inline]
    #[must_use]
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
            min_depth: 0.0,
            max_depth: 1.0,
        }
    }
}

/// Dynamic scissor clipping rectangle in framebuffer pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScissorRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl ScissorRect {
    #[inline]
    #[must_use]
    pub const fn new(x: i32, y: i32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// Inline push-constant payload stored directly in [`RecordedCommand`] without heap allocation.
#[derive(Clone, Copy)]
pub struct PushConstantBytes {
    len: u8,
    data: [u8; MAX_PUSH_CONSTANT_BYTES],
}

impl Default for PushConstantBytes {
    #[inline]
    fn default() -> Self {
        Self {
            len: 0,
            data: [0; MAX_PUSH_CONSTANT_BYTES],
        }
    }
}

impl PushConstantBytes {
    /// Copies `bytes` into an inline push-constant payload.
    ///
    /// # Panics
    /// Panics if `bytes.len() > MAX_PUSH_CONSTANT_BYTES`.
    #[inline]
    #[must_use]
    pub fn new(bytes: &[u8]) -> Self {
        Self::try_new(bytes).unwrap_or_else(|| {
            panic!(
                "push constants length {} exceeds MAX_PUSH_CONSTANT_BYTES ({})",
                bytes.len(),
                MAX_PUSH_CONSTANT_BYTES
            )
        })
    }

    /// Copies `bytes` into an inline push-constant payload, returning `None` if it exceeds
    /// [`MAX_PUSH_CONSTANT_BYTES`].
    #[inline]
    #[must_use]
    pub fn try_new(bytes: &[u8]) -> Option<Self> {
        if bytes.len() > MAX_PUSH_CONSTANT_BYTES {
            return None;
        }
        let mut out = Self::default();
        out.data[..bytes.len()].copy_from_slice(bytes);
        out.len = bytes.len() as u8;
        Some(out)
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.data[..self.len as usize]
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl PartialEq for PushConstantBytes {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for PushConstantBytes {}

impl fmt::Debug for PushConstantBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("PushConstantBytes")
            .field(&self.as_slice())
            .finish()
    }
}

/// Region description for copying texel bytes from a linear [`BufferId`] into a [`TextureId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferTextureCopy {
    pub buffer_offset: u64,
    /// Row stride in texels (`0` means tightly packed to `texture_extent[0]`).
    pub buffer_row_length: u32,
    /// Slice height in texels (`0` means tightly packed to `texture_extent[1]`).
    pub buffer_image_height: u32,
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
    pub texture_offset: [u32; 3],
    pub texture_extent: [u32; 3],
}

impl BufferTextureCopy {
    /// Tightly packed full-extent 2D upload into mip 0, array layer 0.
    #[inline]
    #[must_use]
    pub const fn full_2d(width: u32, height: u32) -> Self {
        Self::mip_2d(0, width, height)
    }

    /// Tightly packed full-extent 2D upload into `mip_level`, array layer 0.
    #[inline]
    #[must_use]
    pub const fn mip_2d(mip_level: u32, width: u32, height: u32) -> Self {
        Self {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            mip_level,
            base_array_layer: 0,
            layer_count: 1,
            texture_offset: [0, 0, 0],
            texture_extent: [width, height, 1],
        }
    }
}

/// Region description for a scaled/filtered texture blit (such as GPU mipmap downsampling).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureBlitRegion {
    pub src_mip_level: u32,
    pub src_base_array_layer: u32,
    /// Source `[min, max]` texel bounds (`[[x0, y0, z0], [x1, y1, z1]]`).
    pub src_offsets: [[i32; 3]; 2],
    pub dst_mip_level: u32,
    pub dst_base_array_layer: u32,
    /// Destination `[min, max]` texel bounds (`[[x0, y0, z0], [x1, y1, z1]]`).
    pub dst_offsets: [[i32; 3]; 2],
    pub layer_count: u32,
}

impl TextureBlitRegion {
    /// Builds a 2D mipmap downsample blit from `(src_mip_level, src_w, src_h)` to
    /// `(src_mip_level + 1, dst_w, dst_h)` across `layer_count` array layers.
    #[inline]
    #[must_use]
    pub const fn mip_downsample_2d(
        src_mip_level: u32,
        src_width: u32,
        src_height: u32,
        layer_count: u32,
    ) -> Self {
        let dst_width = if src_width > 1 { src_width / 2 } else { 1 };
        let dst_height = if src_height > 1 { src_height / 2 } else { 1 };
        Self {
            src_mip_level,
            src_base_array_layer: 0,
            src_offsets: [[0, 0, 0], [src_width as i32, src_height as i32, 1]],
            dst_mip_level: src_mip_level + 1,
            dst_base_array_layer: 0,
            dst_offsets: [[0, 0, 0], [dst_width as i32, dst_height as i32, 1]],
            layer_count,
        }
    }
}

/// Internal recorded command stream lowered by the active backend during submission.
///
/// Keeping pass scopes explicit in the RHI guarantees compatibility with Metal's
/// `MTLRenderCommandEncoder` / `MTLComputeCommandEncoder` / `MTLBlitCommandEncoder`
/// model while mapping 1:1 onto Vulkan 1.3 Dynamic Rendering and DirectX 12 Render Passes.
#[derive(Debug, Clone, PartialEq)]
pub enum RecordedCommand {
    PipelineBarriers(BarrierBatch),
    BeginRenderPass(RenderPassDesc),
    EndRenderPass,
    BeginComputePass,
    EndComputePass,
    BeginTransferPass,
    EndTransferPass,
    SetPipeline(PipelineId),
    SetPushConstants(PushConstantBytes),
    SetViewport(Viewport),
    SetScissor(ScissorRect),
    BindVertexBuffer {
        slot: u32,
        buffer: BufferId,
        offset: u64,
    },
    BindIndexBuffer {
        buffer: BufferId,
        offset: u64,
        format: IndexFormat,
    },
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    DrawIndirect {
        buffer: BufferId,
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    DrawIndexedIndirect {
        buffer: BufferId,
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    Dispatch {
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    },
    CopyBuffer {
        src: BufferId,
        dst: BufferId,
        src_offset: u64,
        dst_offset: u64,
        size_bytes: u64,
    },
    CopyBufferToTexture {
        src: BufferId,
        dst: TextureId,
        region: BufferTextureCopy,
    },
    CopyTextureToBuffer {
        src: TextureId,
        dst: BufferId,
        region: BufferTextureCopy,
    },
    BlitTexture {
        src: TextureId,
        dst: TextureId,
        region: TextureBlitRegion,
        filter: FilterMode,
    },
}

/// Finalized command buffer ready for `Device::submit`.
#[derive(Debug, Clone)]
pub struct CommandBuffer {
    pub(crate) backend: Backend,
    pub(crate) commands: Vec<RecordedCommand>,
}

impl CommandBuffer {
    pub fn backend(&self) -> Backend {
        self.backend
    }

    pub fn recorded_commands(&self) -> &[RecordedCommand] {
        &self.commands
    }
}

/// Pass-scoped command encoder.
///
/// Rust mutable borrows on `begin_*_pass` statically prevent overlapping passes or
/// recording pipeline barriers inside an active render pass.
pub struct CommandEncoder {
    backend: Backend,
    commands: Vec<RecordedCommand>,
}

impl CommandEncoder {
    /// Creates a new pass-scoped `CommandEncoder` targeting `backend`.
    ///
    /// Pure CPU-side command recording requires no `&Device` borrow, enabling
    /// parallel multi-threaded pass recording across worker threads.
    #[must_use]
    pub fn new(backend: Backend) -> Self {
        Self {
            backend,
            commands: Vec::new(),
        }
    }

    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// Emits resource transition barriers between passes.
    pub fn pipeline_barriers(&mut self, barriers: &BarrierBatch) {
        if !barriers.is_empty() {
            self.commands
                .push(RecordedCommand::PipelineBarriers(barriers.clone()));
        }
    }

    pub fn begin_render_pass(&mut self, desc: RenderPassDesc) -> RenderPassEncoder<'_> {
        self.commands.push(RecordedCommand::BeginRenderPass(desc));
        RenderPassEncoder { encoder: self }
    }

    pub fn begin_compute_pass(&mut self) -> ComputePassEncoder<'_> {
        self.commands.push(RecordedCommand::BeginComputePass);
        ComputePassEncoder { encoder: self }
    }

    pub fn begin_transfer_pass(&mut self) -> TransferEncoder<'_> {
        self.commands.push(RecordedCommand::BeginTransferPass);
        TransferEncoder { encoder: self }
    }

    pub fn finish(self) -> CommandBuffer {
        CommandBuffer {
            backend: self.backend,
            commands: self.commands,
        }
    }
}

pub struct RenderPassEncoder<'a> {
    encoder: &'a mut CommandEncoder,
}

impl RenderPassEncoder<'_> {
    pub fn set_pipeline(&mut self, pipeline: PipelineId) {
        self.encoder
            .commands
            .push(RecordedCommand::SetPipeline(pipeline));
    }

    pub fn set_push_constants(&mut self, bytes: &[u8]) {
        self.encoder
            .commands
            .push(RecordedCommand::SetPushConstants(PushConstantBytes::new(
                bytes,
            )));
    }

    pub fn set_viewport(&mut self, viewport: Viewport) {
        self.encoder
            .commands
            .push(RecordedCommand::SetViewport(viewport));
    }

    pub fn set_scissor(&mut self, scissor: ScissorRect) {
        self.encoder
            .commands
            .push(RecordedCommand::SetScissor(scissor));
    }

    pub fn bind_vertex_buffer(&mut self, slot: u32, buffer: BufferId, offset: u64) {
        self.encoder
            .commands
            .push(RecordedCommand::BindVertexBuffer {
                slot,
                buffer,
                offset,
            });
    }

    pub fn bind_index_buffer(&mut self, buffer: BufferId, offset: u64, format: IndexFormat) {
        self.encoder
            .commands
            .push(RecordedCommand::BindIndexBuffer {
                buffer,
                offset,
                format,
            });
    }

    pub fn draw(
        &mut self,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) {
        self.encoder.commands.push(RecordedCommand::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        });
    }

    pub fn draw_indexed(
        &mut self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        self.encoder.commands.push(RecordedCommand::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        });
    }

    pub fn draw_indirect(&mut self, buffer: BufferId, offset: u64, draw_count: u32, stride: u32) {
        self.encoder.commands.push(RecordedCommand::DrawIndirect {
            buffer,
            offset,
            draw_count,
            stride,
        });
    }

    pub fn draw_indexed_indirect(
        &mut self,
        buffer: BufferId,
        offset: u64,
        draw_count: u32,
        stride: u32,
    ) {
        self.encoder
            .commands
            .push(RecordedCommand::DrawIndexedIndirect {
                buffer,
                offset,
                draw_count,
                stride,
            });
    }
}

impl Drop for RenderPassEncoder<'_> {
    fn drop(&mut self) {
        self.encoder.commands.push(RecordedCommand::EndRenderPass);
    }
}

pub struct ComputePassEncoder<'a> {
    encoder: &'a mut CommandEncoder,
}

impl ComputePassEncoder<'_> {
    pub fn set_pipeline(&mut self, pipeline: PipelineId) {
        self.encoder
            .commands
            .push(RecordedCommand::SetPipeline(pipeline));
    }

    pub fn set_push_constants(&mut self, bytes: &[u8]) {
        self.encoder
            .commands
            .push(RecordedCommand::SetPushConstants(PushConstantBytes::new(
                bytes,
            )));
    }

    pub fn dispatch(&mut self, group_count_x: u32, group_count_y: u32, group_count_z: u32) {
        self.encoder.commands.push(RecordedCommand::Dispatch {
            group_count_x,
            group_count_y,
            group_count_z,
        });
    }
}

impl Drop for ComputePassEncoder<'_> {
    fn drop(&mut self) {
        self.encoder.commands.push(RecordedCommand::EndComputePass);
    }
}

pub struct TransferEncoder<'a> {
    encoder: &'a mut CommandEncoder,
}

impl TransferEncoder<'_> {
    pub fn copy_buffer(
        &mut self,
        src: BufferId,
        dst: BufferId,
        src_offset: u64,
        dst_offset: u64,
        size_bytes: u64,
    ) {
        self.encoder.commands.push(RecordedCommand::CopyBuffer {
            src,
            dst,
            src_offset,
            dst_offset,
            size_bytes,
        });
    }

    pub fn copy_buffer_to_texture(
        &mut self,
        src: BufferId,
        dst: TextureId,
        region: BufferTextureCopy,
    ) {
        self.encoder
            .commands
            .push(RecordedCommand::CopyBufferToTexture { src, dst, region });
    }

    pub fn copy_texture_to_buffer(
        &mut self,
        src: TextureId,
        dst: BufferId,
        region: BufferTextureCopy,
    ) {
        self.encoder
            .commands
            .push(RecordedCommand::CopyTextureToBuffer { src, dst, region });
    }

    pub fn blit_texture(
        &mut self,
        src: TextureId,
        dst: TextureId,
        region: TextureBlitRegion,
        filter: FilterMode,
    ) {
        self.encoder.commands.push(RecordedCommand::BlitTexture {
            src,
            dst,
            region,
            filter,
        });
    }
}

impl Drop for TransferEncoder<'_> {
    fn drop(&mut self) {
        self.encoder.commands.push(RecordedCommand::EndTransferPass);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_constant_bytes_stores_inline_and_enforces_limit() {
        let empty = PushConstantBytes::default();
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.as_slice(), &[]);

        let payload = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let pc = PushConstantBytes::new(&payload);
        assert_eq!(pc.len(), 8);
        assert_eq!(pc.as_slice(), &payload);
        assert_eq!(pc, PushConstantBytes::try_new(&payload).unwrap());

        let max_payload = [0xABu8; MAX_PUSH_CONSTANT_BYTES];
        let max_pc = PushConstantBytes::try_new(&max_payload).unwrap();
        assert_eq!(max_pc.len(), MAX_PUSH_CONSTANT_BYTES);
        assert_eq!(max_pc.as_slice(), &max_payload);

        let oversized = [0u8; MAX_PUSH_CONSTANT_BYTES + 1];
        assert!(PushConstantBytes::try_new(&oversized).is_none());
    }

    #[test]
    fn render_pass_encoder_records_dynamic_state_index_format_and_indirect_draws() {
        let mut encoder = CommandEncoder::new(Backend::Vulkan);
        let pipeline = PipelineId::new(1, 1);
        let vb = BufferId::new(2, 1);
        let ib = BufferId::new(3, 1);
        let indirect = BufferId::new(4, 1);
        let vp = Viewport::new(0.0, 0.0, 1280.0, 720.0);
        let scissor = ScissorRect::new(16, 32, 640, 360);
        let pc_bytes = [0x10u8, 0x20, 0x30, 0x40];

        {
            let mut rpass = encoder.begin_render_pass(RenderPassDesc::default());
            rpass.set_pipeline(pipeline);
            rpass.set_viewport(vp);
            rpass.set_scissor(scissor);
            rpass.set_push_constants(&pc_bytes);
            rpass.bind_vertex_buffer(0, vb, 64);
            rpass.bind_index_buffer(ib, 128, IndexFormat::Uint32);
            rpass.draw_indexed(36, 2, 0, 0, 4);
            rpass.draw_indirect(indirect, 0, 8, 16);
            rpass.draw_indexed_indirect(indirect, 256, 4, 20);
        }

        let cb = encoder.finish();
        assert_eq!(
            cb.recorded_commands(),
            &[
                RecordedCommand::BeginRenderPass(RenderPassDesc::default()),
                RecordedCommand::SetPipeline(pipeline),
                RecordedCommand::SetViewport(vp),
                RecordedCommand::SetScissor(scissor),
                RecordedCommand::SetPushConstants(PushConstantBytes::new(&pc_bytes)),
                RecordedCommand::BindVertexBuffer {
                    slot: 0,
                    buffer: vb,
                    offset: 64,
                },
                RecordedCommand::BindIndexBuffer {
                    buffer: ib,
                    offset: 128,
                    format: IndexFormat::Uint32,
                },
                RecordedCommand::DrawIndexed {
                    index_count: 36,
                    instance_count: 2,
                    first_index: 0,
                    vertex_offset: 0,
                    first_instance: 4,
                },
                RecordedCommand::DrawIndirect {
                    buffer: indirect,
                    offset: 0,
                    draw_count: 8,
                    stride: 16,
                },
                RecordedCommand::DrawIndexedIndirect {
                    buffer: indirect,
                    offset: 256,
                    draw_count: 4,
                    stride: 20,
                },
                RecordedCommand::EndRenderPass,
            ]
        );
    }

    #[test]
    fn compute_pass_encoder_records_inline_push_constants() {
        let mut encoder = CommandEncoder::new(Backend::Dx12);
        let pipeline = PipelineId::new(5, 1);
        let pc_bytes = [0xAAu8; 16];

        {
            let mut cpass = encoder.begin_compute_pass();
            cpass.set_pipeline(pipeline);
            cpass.set_push_constants(&pc_bytes);
            cpass.dispatch(16, 16, 1);
        }

        let cb = encoder.finish();
        assert_eq!(
            cb.recorded_commands(),
            &[
                RecordedCommand::BeginComputePass,
                RecordedCommand::SetPipeline(pipeline),
                RecordedCommand::SetPushConstants(PushConstantBytes::new(&pc_bytes)),
                RecordedCommand::Dispatch {
                    group_count_x: 16,
                    group_count_y: 16,
                    group_count_z: 1,
                },
                RecordedCommand::EndComputePass,
            ]
        );
    }

    #[test]
    fn transfer_encoder_records_buffer_to_texture_copy_and_blit() {
        let mut encoder = CommandEncoder::new(Backend::Vulkan);
        let staging = BufferId::new(1, 1);
        let tex = TextureId::new(2, 1);
        let copy_region = BufferTextureCopy::full_2d(256, 128);
        let blit_region = TextureBlitRegion::mip_downsample_2d(0, 256, 128, 1);

        assert_eq!(copy_region.mip_level, 0);
        assert_eq!(copy_region.texture_extent, [256, 128, 1]);
        assert_eq!(blit_region.src_mip_level, 0);
        assert_eq!(blit_region.dst_mip_level, 1);
        assert_eq!(blit_region.src_offsets, [[0, 0, 0], [256, 128, 1]]);
        assert_eq!(blit_region.dst_offsets, [[0, 0, 0], [128, 64, 1]]);

        // Non-square edge case clamps minimum mip dimension to 1.
        let tiny_blit = TextureBlitRegion::mip_downsample_2d(3, 1, 4, 2);
        assert_eq!(tiny_blit.dst_offsets, [[0, 0, 0], [1, 2, 1]]);
        assert_eq!(tiny_blit.layer_count, 2);

        {
            let mut xfer = encoder.begin_transfer_pass();
            xfer.copy_buffer_to_texture(staging, tex, copy_region);
            xfer.blit_texture(tex, tex, blit_region, FilterMode::Linear);
        }

        let cb = encoder.finish();
        assert_eq!(
            cb.recorded_commands(),
            &[
                RecordedCommand::BeginTransferPass,
                RecordedCommand::CopyBufferToTexture {
                    src: staging,
                    dst: tex,
                    region: copy_region,
                },
                RecordedCommand::BlitTexture {
                    src: tex,
                    dst: tex,
                    region: blit_region,
                    filter: FilterMode::Linear,
                },
                RecordedCommand::EndTransferPass,
            ]
        );
    }
}
