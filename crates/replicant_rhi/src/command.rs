use crate::handles::{BufferId, PipelineId};
use crate::types::{Backend, BarrierBatch, RenderPassDesc};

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
    SetPushConstants(Vec<u8>),
    BindVertexBuffer {
        slot: u32,
        buffer: BufferId,
        offset: u64,
    },
    BindIndexBuffer {
        buffer: BufferId,
        offset: u64,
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
            .push(RecordedCommand::SetPushConstants(bytes.to_vec()));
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

    pub fn bind_index_buffer(&mut self, buffer: BufferId, offset: u64) {
        self.encoder
            .commands
            .push(RecordedCommand::BindIndexBuffer { buffer, offset });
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
            .push(RecordedCommand::SetPushConstants(bytes.to_vec()));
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
}

impl Drop for TransferEncoder<'_> {
    fn drop(&mut self) {
        self.encoder.commands.push(RecordedCommand::EndTransferPass);
    }
}
