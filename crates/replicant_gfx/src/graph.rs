use std::collections::HashMap;

use cerberus::scheduler::{ExternalGate, TaskGraph, TaskPool};
use replicant_rhi::{
    Backend, BarrierBatch, BufferBarrier, BufferDesc, BufferId, ColorAttachmentDesc, CommandBuffer,
    CommandEncoder, ComputePassEncoder, DepthAttachmentDesc, Device, LoadOp, RenderPassDesc,
    RenderPassEncoder, ResourceState, RhiError, RhiResult, StoreOp, TextureBarrier, TextureDesc,
    TextureFormat, TextureId, TextureUsage, TransferEncoder,
};

const DEFAULT_RENDER_PASS_WEIGHT: u32 = 100;
const DEFAULT_COMPUTE_PASS_WEIGHT: u32 = 80;
const DEFAULT_TRANSFER_PASS_WEIGHT: u32 = 20;

/// Virtual texture handle valid within a single `RenderGraph` frame definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GraphTexture(usize);

/// Virtual buffer handle valid within a single `RenderGraph` frame definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GraphBuffer(usize);

#[derive(Debug, Clone)]
enum TextureBacking {
    Transient(TextureDesc),
    Imported {
        id: TextureId,
        initial_state: ResourceState,
        required_final_state: Option<ResourceState>,
    },
}

#[derive(Debug, Clone)]
enum BufferBacking {
    Transient(BufferDesc),
    Imported {
        id: BufferId,
        initial_state: ResourceState,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualTextureTransition {
    pub texture: GraphTexture,
    pub before: ResourceState,
    pub after: ResourceState,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualBufferTransition {
    pub buffer: GraphBuffer,
    pub before: ResourceState,
    pub after: ResourceState,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompiledPassPlan {
    pub name: String,
    pub weight: u32,
    pub texture_transitions: Vec<VirtualTextureTransition>,
    pub buffer_transitions: Vec<VirtualBufferTransition>,
}

enum PassCallback {
    Render {
        color_attachments: Vec<(GraphTexture, LoadOp<[f32; 4]>, StoreOp)>,
        depth_attachment: Option<(GraphTexture, LoadOp<f32>, StoreOp)>,
        record: Box<dyn FnOnce(&mut RenderPassEncoder<'_>) + Send>,
    },
    Compute {
        record: Box<dyn FnOnce(&mut ComputePassEncoder<'_>) + Send>,
    },
    Transfer {
        record: Box<dyn FnOnce(&mut TransferEncoder<'_>) + Send>,
    },
}

struct PassNode {
    name: String,
    weight: u32,
    texture_usages: Vec<(GraphTexture, ResourceState)>,
    buffer_usages: Vec<(GraphBuffer, ResourceState)>,
    callback: PassCallback,
}

/// Declarative engine-level Render Graph.
///
/// Engine and gameplay code declare virtual resources and read/write intents per pass;
/// `RenderGraph` automatically synthesizes cross-API `BarrierBatch` transitions (including
/// trailing `ResourceState::Present` transitions for swapchain backbuffers), tracks pass-level
/// resource hazard dependencies, and lowers passes into `replicant_rhi` pass-scoped encoders—
/// either serially or in parallel via `cerberus::scheduler::TaskGraph`.
#[derive(Default)]
pub struct RenderGraph {
    textures: Vec<TextureBacking>,
    buffers: Vec<BufferBacking>,
    passes: Vec<PassNode>,
}

impl RenderGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn create_transient_texture(&mut self, desc: TextureDesc) -> GraphTexture {
        let handle = GraphTexture(self.textures.len());
        self.textures.push(TextureBacking::Transient(desc));
        handle
    }

    pub fn create_color_target(
        &mut self,
        label: impl Into<String>,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> GraphTexture {
        self.create_transient_texture(TextureDesc {
            label: Some(label.into()),
            width,
            height,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED | TextureUsage::STORAGE,
        })
    }

    pub fn import_texture(
        &mut self,
        id: TextureId,
        initial_state: ResourceState,
    ) -> GraphTexture {
        let handle = GraphTexture(self.textures.len());
        self.textures.push(TextureBacking::Imported {
            id,
            initial_state,
            required_final_state: None,
        });
        handle
    }

    /// Imports an acquired swapchain backbuffer (`Undefined -> ... -> Present`).
    pub fn import_swapchain_target(&mut self, id: TextureId) -> GraphTexture {
        let handle = GraphTexture(self.textures.len());
        self.textures.push(TextureBacking::Imported {
            id,
            initial_state: ResourceState::Undefined,
            required_final_state: Some(ResourceState::Present),
        });
        handle
    }

    pub fn create_transient_buffer(&mut self, desc: BufferDesc) -> GraphBuffer {
        let handle = GraphBuffer(self.buffers.len());
        self.buffers.push(BufferBacking::Transient(desc));
        handle
    }

    pub fn import_buffer(&mut self, id: BufferId, initial_state: ResourceState) -> GraphBuffer {
        let handle = GraphBuffer(self.buffers.len());
        self.buffers.push(BufferBacking::Imported {
            id,
            initial_state,
        });
        handle
    }

    pub fn add_render_pass<F, R>(&mut self, name: impl Into<String>, setup: F)
    where
        F: FnOnce(&mut RenderPassBuilder) -> R,
        R: FnOnce(&mut RenderPassEncoder<'_>) + Send + 'static,
    {
        let mut builder = RenderPassBuilder::new();
        let record = setup(&mut builder);
        self.passes.push(PassNode {
            name: name.into(),
            weight: builder.weight,
            texture_usages: builder.texture_usages,
            buffer_usages: builder.buffer_usages,
            callback: PassCallback::Render {
                color_attachments: builder.color_attachments,
                depth_attachment: builder.depth_attachment,
                record: Box::new(record),
            },
        });
    }

    pub fn add_compute_pass<F, R>(&mut self, name: impl Into<String>, setup: F)
    where
        F: FnOnce(&mut ComputePassBuilder) -> R,
        R: FnOnce(&mut ComputePassEncoder<'_>) + Send + 'static,
    {
        let mut builder = ComputePassBuilder::new();
        let record = setup(&mut builder);
        self.passes.push(PassNode {
            name: name.into(),
            weight: builder.weight,
            texture_usages: builder.texture_usages,
            buffer_usages: builder.buffer_usages,
            callback: PassCallback::Compute {
                record: Box::new(record),
            },
        });
    }

    pub fn add_transfer_pass<F, R>(&mut self, name: impl Into<String>, setup: F)
    where
        F: FnOnce(&mut TransferPassBuilder) -> R,
        R: FnOnce(&mut TransferEncoder<'_>) + Send + 'static,
    {
        let mut builder = TransferPassBuilder::new();
        let record = setup(&mut builder);
        self.passes.push(PassNode {
            name: name.into(),
            weight: builder.weight,
            texture_usages: builder.texture_usages,
            buffer_usages: builder.buffer_usages,
            callback: PassCallback::Transfer {
                record: Box::new(record),
            },
        });
    }

    /// Compiles the pass schedule, synthesizes explicit resource transitions between passes
    /// plus trailing presentation transitions for imported swapchain targets, and extracts
    /// pass-to-pass resource hazard edges (RAW / WAR / WAW).
    pub fn compile(self) -> CompiledRenderGraph {
        let mut tex_states: HashMap<GraphTexture, ResourceState> = self
            .textures
            .iter()
            .enumerate()
            .map(|(idx, backing)| {
                let initial = match backing {
                    TextureBacking::Transient(_) => ResourceState::Undefined,
                    TextureBacking::Imported { initial_state, .. } => *initial_state,
                };
                (GraphTexture(idx), initial)
            })
            .collect();

        let mut buf_states: HashMap<GraphBuffer, ResourceState> = self
            .buffers
            .iter()
            .enumerate()
            .map(|(idx, backing)| {
                let initial = match backing {
                    BufferBacking::Transient(_) => ResourceState::Undefined,
                    BufferBacking::Imported { initial_state, .. } => *initial_state,
                };
                (GraphBuffer(idx), initial)
            })
            .collect();

        let mut tex_hazards = vec![ResourceHazardTracker::default(); self.textures.len()];
        let mut buf_hazards = vec![ResourceHazardTracker::default(); self.buffers.len()];
        let mut pass_dependencies: Vec<(usize, usize)> = Vec::new();

        let mut plans = Vec::with_capacity(self.passes.len());

        for (pass_idx, pass) in self.passes.iter().enumerate() {
            let mut texture_transitions = Vec::new();
            for &(tex, required_state) in &pass.texture_usages {
                tex_hazards[tex.0].record_access(pass_idx, is_write_state(required_state), &mut pass_dependencies);
                let prev_state = tex_states
                    .get(&tex)
                    .copied()
                    .unwrap_or(ResourceState::Undefined);
                if needs_barrier(prev_state, required_state) {
                    texture_transitions.push(VirtualTextureTransition {
                        texture: tex,
                        before: prev_state,
                        after: required_state,
                    });
                    tex_states.insert(tex, required_state);
                }
            }

            let mut buffer_transitions = Vec::new();
            for &(buf, required_state) in &pass.buffer_usages {
                buf_hazards[buf.0].record_access(pass_idx, is_write_state(required_state), &mut pass_dependencies);
                let prev_state = buf_states
                    .get(&buf)
                    .copied()
                    .unwrap_or(ResourceState::Undefined);
                if needs_barrier(prev_state, required_state) {
                    buffer_transitions.push(VirtualBufferTransition {
                        buffer: buf,
                        before: prev_state,
                        after: required_state,
                    });
                    buf_states.insert(buf, required_state);
                }
            }

            plans.push(CompiledPassPlan {
                name: pass.name.clone(),
                weight: pass.weight,
                texture_transitions,
                buffer_transitions,
            });
        }

        pass_dependencies.sort_unstable();
        pass_dependencies.dedup();

        let mut final_texture_transitions = Vec::new();
        for (idx, backing) in self.textures.iter().enumerate() {
            if let TextureBacking::Imported {
                required_final_state: Some(final_state),
                ..
            } = backing
            {
                let tex = GraphTexture(idx);
                let prev_state = tex_states
                    .get(&tex)
                    .copied()
                    .unwrap_or(ResourceState::Undefined);
                if prev_state != *final_state {
                    final_texture_transitions.push(VirtualTextureTransition {
                        texture: tex,
                        before: prev_state,
                        after: *final_state,
                    });
                }
            }
        }

        CompiledRenderGraph {
            textures: self.textures,
            buffers: self.buffers,
            passes: self.passes,
            plans,
            pass_dependencies,
            final_texture_transitions,
        }
    }
}

#[derive(Default, Clone)]
struct ResourceHazardTracker {
    last_writer: Option<usize>,
    readers_since_write: Vec<usize>,
}

impl ResourceHazardTracker {
    fn record_access(
        &mut self,
        pass_idx: usize,
        is_write: bool,
        edges: &mut Vec<(usize, usize)>,
    ) {
        if is_write {
            if !self.readers_since_write.is_empty() {
                for &reader in &self.readers_since_write {
                    if reader != pass_idx {
                        edges.push((reader, pass_idx));
                    }
                }
            } else if let Some(writer) = self.last_writer
                && writer != pass_idx
            {
                edges.push((writer, pass_idx));
            }
            self.last_writer = Some(pass_idx);
            self.readers_since_write.clear();
        } else {
            if let Some(writer) = self.last_writer
                && writer != pass_idx
            {
                edges.push((writer, pass_idx));
            }
            if !self.readers_since_write.contains(&pass_idx) {
                self.readers_since_write.push(pass_idx);
            }
        }
    }
}

fn is_write_state(state: ResourceState) -> bool {
    matches!(
        state,
        ResourceState::ShaderReadWrite
            | ResourceState::ColorAttachmentWrite
            | ResourceState::DepthStencilWrite
            | ResourceState::CopyDst
    )
}

fn needs_barrier(before: ResourceState, after: ResourceState) -> bool {
    if before != after {
        return true;
    }
    is_write_state(after)
}

pub struct RenderPassBuilder {
    weight: u32,
    texture_usages: Vec<(GraphTexture, ResourceState)>,
    buffer_usages: Vec<(GraphBuffer, ResourceState)>,
    color_attachments: Vec<(GraphTexture, LoadOp<[f32; 4]>, StoreOp)>,
    depth_attachment: Option<(GraphTexture, LoadOp<f32>, StoreOp)>,
}

impl RenderPassBuilder {
    fn new() -> Self {
        Self {
            weight: DEFAULT_RENDER_PASS_WEIGHT,
            texture_usages: Vec::new(),
            buffer_usages: Vec::new(),
            color_attachments: Vec::new(),
            depth_attachment: None,
        }
    }

    /// Sets an estimated CPU recording weight used by `TaskGraph` critical-path scheduling.
    pub fn weight(&mut self, weight: u32) -> &mut Self {
        self.weight = weight.max(1);
        self
    }

    /// Sets the pass scheduling weight from a [`CompiledDrawList`]'s draw count heuristic.
    pub fn weight_from_draw_list(&mut self, list: &crate::draw_list::CompiledDrawList) -> &mut Self {
        self.weight(list.estimated_cpu_weight())
    }

    pub fn write_color(
        &mut self,
        texture: GraphTexture,
        load_op: LoadOp<[f32; 4]>,
        store_op: StoreOp,
    ) -> GraphTexture {
        self.texture_usages
            .push((texture, ResourceState::ColorAttachmentWrite));
        self.color_attachments.push((texture, load_op, store_op));
        texture
    }

    pub fn write_depth(
        &mut self,
        texture: GraphTexture,
        load_op: LoadOp<f32>,
        store_op: StoreOp,
    ) -> GraphTexture {
        self.texture_usages
            .push((texture, ResourceState::DepthStencilWrite));
        self.depth_attachment = Some((texture, load_op, store_op));
        texture
    }

    pub fn read_texture(&mut self, texture: GraphTexture) -> GraphTexture {
        self.texture_usages
            .push((texture, ResourceState::ShaderRead));
        texture
    }

    pub fn read_vertex_or_index_buffer(&mut self, buffer: GraphBuffer) -> GraphBuffer {
        self.buffer_usages
            .push((buffer, ResourceState::VertexOrIndexRead));
        buffer
    }
}

pub struct ComputePassBuilder {
    weight: u32,
    texture_usages: Vec<(GraphTexture, ResourceState)>,
    buffer_usages: Vec<(GraphBuffer, ResourceState)>,
}

impl ComputePassBuilder {
    fn new() -> Self {
        Self {
            weight: DEFAULT_COMPUTE_PASS_WEIGHT,
            texture_usages: Vec::new(),
            buffer_usages: Vec::new(),
        }
    }

    /// Sets an estimated CPU recording weight used by `TaskGraph` critical-path scheduling.
    pub fn weight(&mut self, weight: u32) -> &mut Self {
        self.weight = weight.max(1);
        self
    }

    pub fn read_texture(&mut self, texture: GraphTexture) -> GraphTexture {
        self.texture_usages
            .push((texture, ResourceState::ShaderRead));
        texture
    }

    pub fn write_storage_texture(&mut self, texture: GraphTexture) -> GraphTexture {
        self.texture_usages
            .push((texture, ResourceState::ShaderReadWrite));
        texture
    }

    pub fn read_buffer(&mut self, buffer: GraphBuffer) -> GraphBuffer {
        self.buffer_usages
            .push((buffer, ResourceState::ShaderRead));
        buffer
    }

    pub fn write_storage_buffer(&mut self, buffer: GraphBuffer) -> GraphBuffer {
        self.buffer_usages
            .push((buffer, ResourceState::ShaderReadWrite));
        buffer
    }
}

pub struct TransferPassBuilder {
    weight: u32,
    texture_usages: Vec<(GraphTexture, ResourceState)>,
    buffer_usages: Vec<(GraphBuffer, ResourceState)>,
}

impl TransferPassBuilder {
    fn new() -> Self {
        Self {
            weight: DEFAULT_TRANSFER_PASS_WEIGHT,
            texture_usages: Vec::new(),
            buffer_usages: Vec::new(),
        }
    }

    /// Sets an estimated CPU recording weight used by `TaskGraph` critical-path scheduling.
    pub fn weight(&mut self, weight: u32) -> &mut Self {
        self.weight = weight.max(1);
        self
    }

    pub fn read_src_buffer(&mut self, buffer: GraphBuffer) -> GraphBuffer {
        self.buffer_usages.push((buffer, ResourceState::CopySrc));
        buffer
    }

    pub fn write_dst_buffer(&mut self, buffer: GraphBuffer) -> GraphBuffer {
        self.buffer_usages.push((buffer, ResourceState::CopyDst));
        buffer
    }

    pub fn read_texture_copy(&mut self, texture: GraphTexture) -> GraphTexture {
        self.texture_usages.push((texture, ResourceState::CopySrc));
        texture
    }

    pub fn write_texture_copy(&mut self, texture: GraphTexture) -> GraphTexture {
        self.texture_usages.push((texture, ResourceState::CopyDst));
        texture
    }
}

pub struct CompiledRenderGraph {
    textures: Vec<TextureBacking>,
    buffers: Vec<BufferBacking>,
    passes: Vec<PassNode>,
    plans: Vec<CompiledPassPlan>,
    pass_dependencies: Vec<(usize, usize)>,
    final_texture_transitions: Vec<VirtualTextureTransition>,
}

impl CompiledRenderGraph {
    pub fn pass_count(&self) -> usize {
        self.passes.len()
    }

    pub fn pass_plans(&self) -> &[CompiledPassPlan] {
        &self.plans
    }

    /// Returns deduplicated `(producer_pass_idx, consumer_pass_idx)` GPU resource hazard edges.
    pub fn pass_dependencies(&self) -> &[(usize, usize)] {
        &self.pass_dependencies
    }

    pub fn final_texture_transitions(&self) -> &[VirtualTextureTransition] {
        &self.final_texture_transitions
    }

    fn materialize_resources(
        textures: Vec<TextureBacking>,
        buffers: Vec<BufferBacking>,
        device: &mut Device,
    ) -> RhiResult<(Vec<TextureId>, Vec<BufferId>, TransientAllocations)> {
        let mut physical_textures = Vec::with_capacity(textures.len());
        let mut owned_textures = Vec::new();
        for backing in textures {
            match backing {
                TextureBacking::Transient(desc) => {
                    let id = device.create_texture(desc)?;
                    physical_textures.push(id);
                    owned_textures.push(id);
                }
                TextureBacking::Imported { id, .. } => physical_textures.push(id),
            }
        }

        let mut physical_buffers = Vec::with_capacity(buffers.len());
        let mut owned_buffers = Vec::new();
        for backing in buffers {
            match backing {
                BufferBacking::Transient(desc) => {
                    let id = device.create_buffer(desc)?;
                    physical_buffers.push(id);
                    owned_buffers.push(id);
                }
                BufferBacking::Imported { id, .. } => physical_buffers.push(id),
            }
        }

        Ok((
            physical_textures,
            physical_buffers,
            TransientAllocations {
                textures: owned_textures,
                buffers: owned_buffers,
            },
        ))
    }

    /// Materializes transient GPU resources on `Device` and records barriers and pass scopes
    /// serially into a single `CommandBuffer`.
    pub fn encode(self, device: &mut Device) -> RhiResult<(CommandBuffer, TransientAllocations)> {
        let backend = device.backend();
        let (physical_textures, physical_buffers, transients) =
            Self::materialize_resources(self.textures, self.buffers, device)?;

        let cmd_buffer = record_serial_commands(
            backend,
            self.passes,
            self.plans,
            self.final_texture_transitions,
            &physical_textures,
            &physical_buffers,
        );

        Ok((cmd_buffer, transients))
    }

    /// Materializes transient GPU resources on `Device`, then records every pass concurrently
    /// across `pool` using the reusable `task_graph`.
    ///
    /// Each pass records its synthesized `BarrierBatch` + pass commands into its own
    /// `CommandEncoder` on a worker thread, and the resulting `CommandBuffer`s are returned
    /// in deterministic topological pass order (followed by any trailing `Present` barrier)
    /// ready for `Device::submit(&cmd_buffers, ...)`.
    pub fn encode_parallel(
        self,
        device: &mut Device,
        pool: &TaskPool,
        task_graph: &mut TaskGraph,
    ) -> RhiResult<(Vec<CommandBuffer>, TransientAllocations)> {
        self.encode_parallel_with_gate(device, pool, task_graph, None)
    }

    /// Like [`encode_parallel`](Self::encode_parallel), with an optional [`ExternalGate`]
    /// representing GPU readiness of the target `frames_in_flight` slot.
    ///
    /// When `submit_gate` is `Some(gate)` and `task_graph` runs at top-level, all independent
    /// CPU pass-recording tasks execute immediately in parallel while a lightweight
    /// `frame_slot_ready` barrier node waits on `gate`—overlapping CPU recording for frame `N`
    /// with GPU completion of frame `N - frames_in_flight`.
    pub fn encode_parallel_with_gate(
        self,
        device: &mut Device,
        pool: &TaskPool,
        task_graph: &mut TaskGraph,
        submit_gate: Option<&ExternalGate>,
    ) -> RhiResult<(Vec<CommandBuffer>, TransientAllocations)> {
        let backend = device.backend();
        let (physical_textures, physical_buffers, transients) =
            Self::materialize_resources(self.textures, self.buffers, device)?;

        let cmd_buffers = record_parallel_commands(
            backend,
            self.passes,
            self.plans,
            self.final_texture_transitions,
            &physical_textures,
            &physical_buffers,
            pool,
            task_graph,
            submit_gate,
        )?;

        Ok((cmd_buffers, transients))
    }
}

fn build_barrier_batch(
    plan: CompiledPassPlan,
    physical_textures: &[TextureId],
    physical_buffers: &[BufferId],
) -> BarrierBatch {
    BarrierBatch {
        textures: plan
            .texture_transitions
            .into_iter()
            .map(|t| TextureBarrier::whole(physical_textures[t.texture.0], t.before, t.after))
            .collect(),
        buffers: plan
            .buffer_transitions
            .into_iter()
            .map(|b| BufferBarrier {
                buffer: physical_buffers[b.buffer.0],
                before: b.before,
                after: b.after,
            })
            .collect(),
    }
}

fn record_pass_into_encoder(
    encoder: &mut CommandEncoder,
    pass: PassNode,
    barriers: &BarrierBatch,
    physical_textures: &[TextureId],
) {
    encoder.pipeline_barriers(barriers);

    match pass.callback {
        PassCallback::Render {
            color_attachments,
            depth_attachment,
            record,
        } => {
            let desc = RenderPassDesc {
                label: Some(pass.name),
                color_attachments: color_attachments
                    .into_iter()
                    .map(|(tex, load_op, store_op)| ColorAttachmentDesc {
                        texture: physical_textures[tex.0],
                        load_op,
                        store_op,
                    })
                    .collect(),
                depth_attachment: depth_attachment.map(|(tex, load_op, store_op)| {
                    DepthAttachmentDesc {
                        texture: physical_textures[tex.0],
                        load_op,
                        store_op,
                    }
                }),
            };
            let mut rpass = encoder.begin_render_pass(desc);
            record(&mut rpass);
        }
        PassCallback::Compute { record } => {
            let mut cpass = encoder.begin_compute_pass();
            record(&mut cpass);
        }
        PassCallback::Transfer { record } => {
            let mut xpass = encoder.begin_transfer_pass();
            record(&mut xpass);
        }
    }
}

fn build_final_present_barriers(
    final_texture_transitions: Vec<VirtualTextureTransition>,
    physical_textures: &[TextureId],
) -> BarrierBatch {
    BarrierBatch {
        textures: final_texture_transitions
            .into_iter()
            .map(|t| TextureBarrier::whole(physical_textures[t.texture.0], t.before, t.after))
            .collect(),
        buffers: Vec::new(),
    }
}

fn record_serial_commands(
    backend: Backend,
    passes: Vec<PassNode>,
    plans: Vec<CompiledPassPlan>,
    final_texture_transitions: Vec<VirtualTextureTransition>,
    physical_textures: &[TextureId],
    physical_buffers: &[BufferId],
) -> CommandBuffer {
    let mut encoder = CommandEncoder::new(backend);

    for (pass, plan) in passes.into_iter().zip(plans.into_iter()) {
        let barriers = build_barrier_batch(plan, physical_textures, physical_buffers);
        record_pass_into_encoder(&mut encoder, pass, &barriers, physical_textures);
    }

    if !final_texture_transitions.is_empty() {
        let present_barriers =
            build_final_present_barriers(final_texture_transitions, physical_textures);
        encoder.pipeline_barriers(&present_barriers);
    }

    encoder.finish()
}

#[allow(clippy::too_many_arguments)]
fn record_parallel_commands(
    backend: Backend,
    passes: Vec<PassNode>,
    plans: Vec<CompiledPassPlan>,
    final_texture_transitions: Vec<VirtualTextureTransition>,
    physical_textures: &[TextureId],
    physical_buffers: &[BufferId],
    pool: &TaskPool,
    task_graph: &mut TaskGraph,
    submit_gate: Option<&ExternalGate>,
) -> RhiResult<Vec<CommandBuffer>> {
    let pass_count = passes.len();
    let mut pass_outputs: Vec<Option<CommandBuffer>> = (0..pass_count).map(|_| None).collect();

    if pool.current_worker_index().is_some() {
        // Called re-entrantly from inside an active `Schedule` / `TaskGraph` run on
        // this same `TaskPool`: fan out pass recording via `TaskPool::parallel_for`
        // onto the pool's `SubtaskPool` so idle workers help without deadlocking or
        // spawning a second thread pool.
        struct SyncPassSlot(std::cell::UnsafeCell<Option<(PassNode, BarrierBatch)>>);
        // SAFETY: Each index `0..pass_count` is claimed at most once by `parallel_for`.
        unsafe impl Sync for SyncPassSlot {}

        struct SyncOutSlot(std::cell::UnsafeCell<Option<CommandBuffer>>);
        // SAFETY: Each index `0..pass_count` is written at most once by `parallel_for`.
        unsafe impl Sync for SyncOutSlot {}

        let inputs: Vec<SyncPassSlot> = passes
            .into_iter()
            .zip(plans.into_iter())
            .map(|(pass, plan)| {
                let barriers = build_barrier_batch(plan, physical_textures, physical_buffers);
                SyncPassSlot(std::cell::UnsafeCell::new(Some((pass, barriers))))
            })
            .collect();
        let outputs: Vec<SyncOutSlot> = (0..pass_count)
            .map(|_| SyncOutSlot(std::cell::UnsafeCell::new(None)))
            .collect();

        pool.parallel_for(pass_count, |idx| {
            // SAFETY: `parallel_for` invokes each `idx` in `0..pass_count` exactly once.
            let (pass, barriers) = unsafe { (*inputs[idx].0.get()).take() }
                .expect("pass input slot claimed more than once");
            let mut encoder = CommandEncoder::new(backend);
            record_pass_into_encoder(&mut encoder, pass, &barriers, physical_textures);
            unsafe {
                *outputs[idx].0.get() = Some(encoder.finish());
            }
        });

        for (dst, src) in pass_outputs.iter_mut().zip(outputs.into_iter()) {
            *dst = src.0.into_inner();
        }
    } else {
        task_graph
            .try_run(pool, |scope| {
                let mut pass_tasks = Vec::with_capacity(pass_count);
                for ((pass, plan), out_slot) in passes
                    .into_iter()
                    .zip(plans.into_iter())
                    .zip(pass_outputs.iter_mut())
                {
                    let barriers = build_barrier_batch(plan, physical_textures, physical_buffers);
                    let weight = pass.weight;
                    let tid = scope.spawn_weighted(weight, move || {
                        let mut encoder = CommandEncoder::new(backend);
                        record_pass_into_encoder(&mut encoder, pass, &barriers, physical_textures);
                        *out_slot = Some(encoder.finish());
                    });
                    pass_tasks.push(tid);
                }

                if let Some(gate) = submit_gate {
                    let gate_task = scope.spawn_weighted(1, || {});
                    scope.set_name(gate_task, "frame_slot_ready");
                    scope.wait_on_gate(gate_task, gate);
                    for pass_tid in pass_tasks {
                        scope.before(pass_tid, gate_task);
                    }
                }
            })
            .map_err(|err| RhiError::ApiError {
                backend,
                message: format!("parallel RenderGraph TaskGraph failed: {err}"),
            })?;
    }

    let mut cmd_buffers =
        Vec::with_capacity(pass_count + usize::from(!final_texture_transitions.is_empty()));
    for out in pass_outputs {
        if let Some(cb) = out {
            cmd_buffers.push(cb);
        }
    }

    if !final_texture_transitions.is_empty() {
        let mut present_encoder = CommandEncoder::new(backend);
        let present_barriers =
            build_final_present_barriers(final_texture_transitions, physical_textures);
        present_encoder.pipeline_barriers(&present_barriers);
        cmd_buffers.push(present_encoder.finish());
    }

    Ok(cmd_buffers)
}

pub struct TransientAllocations {
    textures: Vec<TextureId>,
    buffers: Vec<BufferId>,
}

impl TransientAllocations {
    pub fn release(self, device: &mut Device) -> RhiResult<()> {
        for tex in self.textures {
            device.destroy_texture(tex)?;
        }
        for buf in self.buffers {
            device.destroy_buffer(buf)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};

    use super::*;
    use replicant_rhi::RecordedCommand;

    #[test]
    fn synthesizes_barriers_between_render_and_compute_passes() {
        let mut graph = RenderGraph::new();
        let hdr = graph.create_color_target("hdr_color", 1920, 1080, TextureFormat::Rgba16Float);
        let ldr = graph.create_color_target("ldr_out", 1920, 1080, TextureFormat::Rgba8Unorm);

        graph.add_render_pass("opaque_forward", |b| {
            b.write_color(hdr, LoadOp::Clear([0.0, 0.0, 0.0, 1.0]), StoreOp::Store);
            move |pass| {
                pass.draw(3, 1, 0, 0);
            }
        });

        graph.add_compute_pass("tonemap", |b| {
            b.read_texture(hdr);
            b.write_storage_texture(ldr);
            move |pass| {
                pass.dispatch(120, 68, 1);
            }
        });

        let compiled = graph.compile();
        let plans = compiled.pass_plans();
        assert_eq!(plans.len(), 2);
        assert_eq!(compiled.pass_dependencies(), &[(0, 1)]);

        assert_eq!(
            plans[0].texture_transitions,
            vec![VirtualTextureTransition {
                texture: hdr,
                before: ResourceState::Undefined,
                after: ResourceState::ColorAttachmentWrite,
            }]
        );

        assert_eq!(
            plans[1].texture_transitions,
            vec![
                VirtualTextureTransition {
                    texture: hdr,
                    before: ResourceState::ColorAttachmentWrite,
                    after: ResourceState::ShaderRead,
                },
                VirtualTextureTransition {
                    texture: ldr,
                    before: ResourceState::Undefined,
                    after: ResourceState::ShaderReadWrite,
                },
            ]
        );
    }

    #[test]
    fn synthesizes_trailing_present_barrier_for_swapchain_target() {
        let mut graph = RenderGraph::new();
        let backbuffer = graph.import_swapchain_target(TextureId::new(0, 1));

        graph.add_render_pass("main_pass", |b| {
            b.write_color(
                backbuffer,
                LoadOp::Clear([0.1, 0.2, 0.3, 1.0]),
                StoreOp::Store,
            );
            move |_pass| {}
        });

        let compiled = graph.compile();
        assert_eq!(
            compiled.pass_plans()[0].texture_transitions,
            vec![VirtualTextureTransition {
                texture: backbuffer,
                before: ResourceState::Undefined,
                after: ResourceState::ColorAttachmentWrite,
            }]
        );
        assert_eq!(
            compiled.final_texture_transitions(),
            &[VirtualTextureTransition {
                texture: backbuffer,
                before: ResourceState::ColorAttachmentWrite,
                after: ResourceState::Present,
            }]
        );
    }

    #[test]
    fn tracks_raw_war_and_waw_pass_dependencies() {
        let mut graph = RenderGraph::new();
        let tex = graph.create_color_target("shared", 512, 512, TextureFormat::Rgba8Unorm);

        // Pass 0 writes tex
        graph.add_render_pass("write_0", |b| {
            b.write_color(tex, LoadOp::Clear([0.0; 4]), StoreOp::Store);
            move |_| {}
        });
        // Pass 1 & Pass 2 read tex (RAW from 0, independent of each other)
        graph.add_compute_pass("read_1", |b| {
            b.read_texture(tex);
            move |_| {}
        });
        graph.add_compute_pass("read_2", |b| {
            b.read_texture(tex);
            move |_| {}
        });
        // Pass 3 writes tex again (WAR from 1 & 2)
        graph.add_compute_pass("write_3", |b| {
            b.write_storage_texture(tex);
            move |_| {}
        });
        // Pass 4 writes tex again (WAW from 3)
        graph.add_compute_pass("write_4", |b| {
            b.write_storage_texture(tex);
            move |_| {}
        });

        let compiled = graph.compile();
        assert_eq!(
            compiled.pass_dependencies(),
            &[(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]
        );
    }

    #[test]
    fn parallel_recording_matches_serial_command_stream_identically() {
        let build_graph = || {
            let mut graph = RenderGraph::new();
            let hdr = graph.import_texture(TextureId::new(10, 1), ResourceState::Undefined);
            let bloom = graph.import_texture(TextureId::new(11, 1), ResourceState::Undefined);
            let backbuffer = graph.import_swapchain_target(TextureId::new(12, 1));

            graph.add_render_pass("gbuffer", |b| {
                b.weight(300);
                b.write_color(hdr, LoadOp::Clear([0.0, 0.0, 0.0, 1.0]), StoreOp::Store);
                move |enc| {
                    enc.draw(36, 4, 0, 0);
                }
            });
            graph.add_compute_pass("bloom_extract", |b| {
                b.weight(150);
                b.read_texture(hdr);
                b.write_storage_texture(bloom);
                move |enc| {
                    enc.dispatch(64, 36, 1);
                }
            });
            graph.add_render_pass("composite", |b| {
                b.weight(200);
                b.read_texture(hdr);
                b.read_texture(bloom);
                b.write_color(backbuffer, LoadOp::DontCare, StoreOp::Store);
                move |enc| {
                    enc.draw(3, 1, 0, 0);
                }
            });

            graph.compile()
        };

        let physical_textures = [
            TextureId::new(10, 1),
            TextureId::new(11, 1),
            TextureId::new(12, 1),
        ];

        let serial_compiled = build_graph();
        let serial_cb = record_serial_commands(
            Backend::Vulkan,
            serial_compiled.passes,
            serial_compiled.plans,
            serial_compiled.final_texture_transitions,
            &physical_textures,
            &[],
        );

        let pool = TaskPool::with_threads(4);
        let mut task_graph = TaskGraph::with_name("test_render_graph");
        let parallel_compiled = build_graph();
        let parallel_cbs = record_parallel_commands(
            Backend::Vulkan,
            parallel_compiled.passes,
            parallel_compiled.plans,
            parallel_compiled.final_texture_transitions,
            &physical_textures,
            &[],
            &pool,
            &mut task_graph,
            None,
        )
        .unwrap();

        // 3 passes + 1 trailing Present barrier command buffer.
        assert_eq!(parallel_cbs.len(), 4);

        let flattened_parallel: Vec<RecordedCommand> = parallel_cbs
            .iter()
            .flat_map(|cb| cb.recorded_commands().iter().cloned())
            .collect();
        assert_eq!(flattened_parallel, serial_cb.recorded_commands());
    }

    #[test]
    fn parallel_recording_executes_passes_concurrently_on_task_pool() {
        let mut graph = RenderGraph::new();
        let t0 = graph.import_texture(TextureId::new(0, 1), ResourceState::Undefined);
        let t1 = graph.import_texture(TextureId::new(1, 1), ResourceState::Undefined);

        // Both passes synchronize on a 2-thread Barrier; this can only complete
        // without deadlocking if the two passes actually run concurrently!
        let barrier = Arc::new(Barrier::new(2));
        let b0 = Arc::clone(&barrier);
        let b1 = Arc::clone(&barrier);

        graph.add_render_pass("shadow_cascade_0", |b| {
            b.write_color(t0, LoadOp::Clear([1.0; 4]), StoreOp::Store);
            move |enc| {
                b0.wait();
                enc.draw(3, 1, 0, 0);
            }
        });
        graph.add_render_pass("shadow_cascade_1", |b| {
            b.write_color(t1, LoadOp::Clear([1.0; 4]), StoreOp::Store);
            move |enc| {
                b1.wait();
                enc.draw(6, 1, 0, 0);
            }
        });

        let compiled = graph.compile();
        let pool = TaskPool::with_threads(2);
        let mut task_graph = TaskGraph::with_name("concurrent_test");

        let cbs = record_parallel_commands(
            Backend::Vulkan,
            compiled.passes,
            compiled.plans,
            compiled.final_texture_transitions,
            &[TextureId::new(0, 1), TextureId::new(1, 1)],
            &[],
            &pool,
            &mut task_graph,
            None,
        )
        .unwrap();

        assert_eq!(cbs.len(), 2);
    }

    #[test]
    fn parallel_recording_works_nested_inside_active_schedule_on_same_pool() {
        use cerberus::ecs::World;
        use cerberus::scheduler::Schedule;

        let pool = TaskPool::with_threads(4);
        let pool_for_sys = pool.clone();

        let mut builder = Schedule::builder();
        builder.with_pool(pool);
        // Add an unrelated sibling so the schedule runs on the parallel DAG path.
        builder.add_system(|| {});
        builder.add_system(move || {
            let mut graph = RenderGraph::new();
            let t0 = graph.import_texture(TextureId::new(0, 1), ResourceState::Undefined);
            let t1 = graph.import_texture(TextureId::new(1, 1), ResourceState::Undefined);
            graph.add_render_pass("pass_a", |b| {
                b.write_color(t0, LoadOp::Clear([0.0; 4]), StoreOp::Store);
                move |enc| enc.draw(3, 1, 0, 0)
            });
            graph.add_compute_pass("pass_b", |b| {
                b.read_texture(t0);
                b.write_storage_texture(t1);
                move |enc| enc.dispatch(8, 8, 1)
            });

            let compiled = graph.compile();
            let mut tg = TaskGraph::with_name("nested_test");
            let cbs = record_parallel_commands(
                Backend::Vulkan,
                compiled.passes,
                compiled.plans,
                compiled.final_texture_transitions,
                &[TextureId::new(0, 1), TextureId::new(1, 1)],
                &[],
                &pool_for_sys,
                &mut tg,
                None,
            )
            .unwrap();
            assert_eq!(cbs.len(), 2);
        });

        let mut schedule = builder.build().unwrap();
        let mut world = World::new();
        schedule.try_run(&mut world).unwrap();
    }

    #[test]
    fn parallel_recording_overlaps_cpu_passes_with_external_gate() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let mut graph = RenderGraph::new();
        let t0 = graph.import_texture(TextureId::new(0, 1), ResourceState::Undefined);

        let pass_recorded = Arc::new(AtomicBool::new(false));
        let pass_recorded_flag = Arc::clone(&pass_recorded);
        let gate = ExternalGate::new();
        let gate_for_pass = gate.clone();

        // The pass records on a worker while `gate` is still unsignaled, proving CPU
        // pass recording overlaps with GPU fence waiting, then signals `gate` so the
        // `frame_slot_ready` barrier node can finish.
        graph.add_render_pass("overlap_pass", |b| {
            b.write_color(t0, LoadOp::Clear([0.0; 4]), StoreOp::Store);
            move |enc| {
                assert!(!gate_for_pass.is_signaled());
                enc.draw(3, 1, 0, 0);
                pass_recorded_flag.store(true, Ordering::Release);
                gate_for_pass.signal();
            }
        });

        let compiled = graph.compile();
        let pool = TaskPool::with_threads(2);
        let mut tg = TaskGraph::with_name("gated_test");

        let cbs = record_parallel_commands(
            Backend::Vulkan,
            compiled.passes,
            compiled.plans,
            compiled.final_texture_transitions,
            &[TextureId::new(0, 1)],
            &[],
            &pool,
            &mut tg,
            Some(&gate),
        )
        .unwrap();

        assert!(pass_recorded.load(Ordering::Acquire));
        assert!(gate.is_signaled());
        assert_eq!(cbs.len(), 1);
    }

    #[test]
    fn parallel_render_graph_replays_compiled_draw_lists_identically_to_serial() {
        use crate::draw_list::{
            CompiledDrawListBuilder, DrawCommand, DrawPacket, IndexBufferBinding, SortKey,
            VertexStreamBinding,
        };
        use replicant_rhi::{IndexFormat, PipelineId};

        let p_opaque = PipelineId::new(1, 1);
        let p_trans = PipelineId::new(2, 1);
        let vb = BufferId::new(10, 1);
        let ib = BufferId::new(11, 1);

        let mut opaque_builder = CompiledDrawListBuilder::new();
        let pc0 = opaque_builder.alloc_push_constants(&[1, 2, 3, 4]);
        opaque_builder.push(
            SortKey::opaque(0, 1, 1, 1, SortKey::quantize_depth_u16(0.8)),
            DrawPacket::new(
                p_opaque,
                DrawCommand::Indexed {
                    index_count: 36,
                    instance_count: 1,
                    first_index: 0,
                    vertex_offset: 0,
                    first_instance: 0,
                },
            )
            .with_vertex_stream(
                0,
                VertexStreamBinding {
                    slot: 0,
                    buffer: vb,
                    offset: 0,
                },
            )
            .with_index_buffer(IndexBufferBinding {
                buffer: ib,
                offset: 0,
                format: IndexFormat::Uint32,
            })
            .with_push_constants(pc0),
        );
        opaque_builder.push(
            SortKey::opaque(0, 1, 1, 1, SortKey::quantize_depth_u16(0.2)),
            DrawPacket::new(
                p_opaque,
                DrawCommand::Indexed {
                    index_count: 36,
                    instance_count: 1,
                    first_index: 36,
                    vertex_offset: 0,
                    first_instance: 1,
                },
            )
            .with_vertex_stream(
                0,
                VertexStreamBinding {
                    slot: 0,
                    buffer: vb,
                    offset: 0,
                },
            )
            .with_index_buffer(IndexBufferBinding {
                buffer: ib,
                offset: 0,
                format: IndexFormat::Uint32,
            })
            .with_push_constants(pc0),
        );
        let opaque_list = Arc::new(opaque_builder.finish(false));

        let mut trans_builder = CompiledDrawListBuilder::new();
        trans_builder.push(
            SortKey::transparent(0, SortKey::quantize_depth_u24(0.3), 2, 1),
            DrawPacket::new(
                p_trans,
                DrawCommand::NonIndexed {
                    vertex_count: 6,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            ),
        );
        trans_builder.push(
            SortKey::transparent(0, SortKey::quantize_depth_u24(0.9), 2, 1),
            DrawPacket::new(
                p_trans,
                DrawCommand::NonIndexed {
                    vertex_count: 6,
                    instance_count: 1,
                    first_vertex: 6,
                    first_instance: 0,
                },
            ),
        );
        let trans_list = Arc::new(trans_builder.finish(false));

        let build_graph = |opaque: Arc<crate::draw_list::CompiledDrawList>,
                           trans: Arc<crate::draw_list::CompiledDrawList>| {
            let mut graph = RenderGraph::new();
            let backbuffer = graph.import_swapchain_target(TextureId::new(0, 1));

            graph.add_render_pass("opaque", |b| {
                b.weight_from_draw_list(&opaque);
                b.write_color(backbuffer, LoadOp::Clear([0.0, 0.0, 0.0, 1.0]), StoreOp::Store);
                move |enc| {
                    opaque.replay(enc);
                }
            });
            graph.add_render_pass("transparent", |b| {
                b.weight_from_draw_list(&trans);
                b.write_color(backbuffer, LoadOp::Load, StoreOp::Store);
                move |enc| {
                    trans.replay(enc);
                }
            });
            graph.compile()
        };

        let physical_textures = [TextureId::new(0, 1)];
        let serial_compiled = build_graph(Arc::clone(&opaque_list), Arc::clone(&trans_list));
        let serial_cb = record_serial_commands(
            Backend::Vulkan,
            serial_compiled.passes,
            serial_compiled.plans,
            serial_compiled.final_texture_transitions,
            &physical_textures,
            &[],
        );

        let pool = TaskPool::with_threads(2);
        let mut task_graph = TaskGraph::with_name("draw_list_parallel_test");
        let parallel_compiled = build_graph(opaque_list, trans_list);
        let parallel_cbs = record_parallel_commands(
            Backend::Vulkan,
            parallel_compiled.passes,
            parallel_compiled.plans,
            parallel_compiled.final_texture_transitions,
            &physical_textures,
            &[],
            &pool,
            &mut task_graph,
            None,
        )
        .unwrap();

        let flattened: Vec<RecordedCommand> = parallel_cbs
            .iter()
            .flat_map(|cb| cb.recorded_commands().iter().cloned())
            .collect();
        assert_eq!(flattened, serial_cb.recorded_commands());
    }

    #[test]
    fn synthesizes_barriers_for_transfer_pass_texture_copy() {
        let mut graph = RenderGraph::new();
        let tex = graph.create_transient_texture(TextureDesc {
            label: Some("uploaded_albedo".to_string()),
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        });
        let backbuffer = graph.import_swapchain_target(TextureId::new(1, 1));

        graph.add_transfer_pass("upload_albedo", |pass| {
            pass.write_texture_copy(tex);
            |_enc| {}
        });
        graph.add_render_pass("sample_albedo", |pass| {
            pass.read_texture(tex);
            pass.write_color(backbuffer, LoadOp::Clear([0.0, 0.0, 0.0, 1.0]), StoreOp::Store);
            |_enc| {}
        });

        let compiled = graph.compile();
        assert_eq!(compiled.pass_count(), 2);
        assert_eq!(
            compiled.pass_plans()[0].texture_transitions,
            vec![VirtualTextureTransition {
                texture: tex,
                before: ResourceState::Undefined,
                after: ResourceState::CopyDst,
            }]
        );
        assert_eq!(
            compiled.pass_plans()[1].texture_transitions,
            vec![
                VirtualTextureTransition {
                    texture: tex,
                    before: ResourceState::CopyDst,
                    after: ResourceState::ShaderRead,
                },
                VirtualTextureTransition {
                    texture: backbuffer,
                    before: ResourceState::Undefined,
                    after: ResourceState::ColorAttachmentWrite,
                },
            ]
        );
        assert!(compiled.pass_dependencies().contains(&(0, 1)));
    }
}
