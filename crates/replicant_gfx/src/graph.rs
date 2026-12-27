use std::collections::HashMap;

use cerberus::scheduler::{ExternalGate, TaskGraph, TaskPool};
use replicant_rhi::{
    Backend, BarrierBatch, BindlessCubemapIndex, BindlessRwStorageBufferIndex,
    BindlessStorageBufferIndex, BindlessStorageTextureIndex, BindlessTextureIndex, BufferBarrier,
    BufferDesc, BufferId, ColorAttachmentDesc, CommandBuffer, CommandEncoder, ComputePassEncoder,
    DepthAttachmentDesc, Device, LoadOp, RenderPassDesc, RenderPassEncoder, ResourceState,
    RhiError, RhiResult, StoreOp, TextureBarrier, TextureDesc, TextureDimension, TextureFormat,
    TextureId, TextureUsage, TransferEncoder,
};

use crate::transient_pool::{TransientBufferKey, TransientResourcePool, TransientTextureKey};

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

/// Resolved physical handle and optional bindless descriptor indices for a [`GraphTexture`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedGraphTexture {
    pub id: TextureId,
    pub sampled_index: Option<BindlessTextureIndex>,
    pub storage_index: Option<BindlessStorageTextureIndex>,
    pub cubemap_index: Option<BindlessCubemapIndex>,
}

/// Resolved physical handle and optional bindless descriptor indices for a [`GraphBuffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedGraphBuffer {
    pub id: BufferId,
    pub storage_index: Option<BindlessStorageBufferIndex>,
    pub rw_storage_index: Option<BindlessRwStorageBufferIndex>,
}

/// Read-only, `Send + Sync` lookup table mapping virtual [`GraphTexture`] / [`GraphBuffer`]
/// handles to their materialized physical RHI handles and global bindless descriptor indices.
///
/// Built once per frame after transient materialization/pooling and passed into every pass
/// recording closure (including parallel `TaskGraph` pass workers).
#[derive(Debug, Clone, Default)]
pub struct GraphResources {
    textures: Vec<ResolvedGraphTexture>,
    buffers: Vec<ResolvedGraphBuffer>,
}

impl GraphResources {
    #[inline]
    #[must_use]
    pub fn texture(&self, handle: GraphTexture) -> ResolvedGraphTexture {
        self.textures[handle.0]
    }

    #[inline]
    #[must_use]
    pub fn texture_id(&self, handle: GraphTexture) -> TextureId {
        self.textures[handle.0].id
    }

    #[inline]
    #[must_use]
    pub fn texture_sampled_index(&self, handle: GraphTexture) -> Option<BindlessTextureIndex> {
        self.textures[handle.0].sampled_index
    }

    #[inline]
    #[must_use]
    pub fn texture_storage_index(
        &self,
        handle: GraphTexture,
    ) -> Option<BindlessStorageTextureIndex> {
        self.textures[handle.0].storage_index
    }

    #[inline]
    #[must_use]
    pub fn texture_cubemap_index(&self, handle: GraphTexture) -> Option<BindlessCubemapIndex> {
        self.textures[handle.0].cubemap_index
    }

    #[inline]
    #[must_use]
    pub fn buffer(&self, handle: GraphBuffer) -> ResolvedGraphBuffer {
        self.buffers[handle.0]
    }

    #[inline]
    #[must_use]
    pub fn buffer_id(&self, handle: GraphBuffer) -> BufferId {
        self.buffers[handle.0].id
    }

    #[inline]
    #[must_use]
    pub fn buffer_storage_index(&self, handle: GraphBuffer) -> Option<BindlessStorageBufferIndex> {
        self.buffers[handle.0].storage_index
    }

    #[inline]
    #[must_use]
    pub fn buffer_rw_storage_index(
        &self,
        handle: GraphBuffer,
    ) -> Option<BindlessRwStorageBufferIndex> {
        self.buffers[handle.0].rw_storage_index
    }

    #[cfg(test)]
    fn from_raw_ids(textures: &[TextureId], buffers: &[BufferId]) -> Self {
        Self {
            textures: textures
                .iter()
                .map(|&id| ResolvedGraphTexture {
                    id,
                    sampled_index: None,
                    storage_index: None,
                    cubemap_index: None,
                })
                .collect(),
            buffers: buffers
                .iter()
                .map(|&id| ResolvedGraphBuffer {
                    id,
                    storage_index: None,
                    rw_storage_index: None,
                })
                .collect(),
        }
    }
}

enum PassCallback {
    Render {
        color_attachments: Vec<(GraphTexture, LoadOp<[f32; 4]>, StoreOp)>,
        depth_attachment: Option<(GraphTexture, LoadOp<f32>, StoreOp, bool)>,
        record: Box<dyn FnOnce(&mut RenderPassEncoder<'_>, &GraphResources) + Send>,
    },
    Compute {
        record: Box<dyn FnOnce(&mut ComputePassEncoder<'_>, &GraphResources) + Send>,
    },
    Transfer {
        record: Box<dyn FnOnce(&mut TransferEncoder<'_>, &GraphResources) + Send>,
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
            dimension: TextureDimension::D2,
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

    /// Imports an external texture and guarantees a trailing barrier into `final_state`
    /// after all passes complete (e.g., transitioning freshly baked IBL maps to `ShaderRead`).
    pub fn import_texture_with_final_state(
        &mut self,
        id: TextureId,
        initial_state: ResourceState,
        final_state: ResourceState,
    ) -> GraphTexture {
        let handle = GraphTexture(self.textures.len());
        self.textures.push(TextureBacking::Imported {
            id,
            initial_state,
            required_final_state: Some(final_state),
        });
        handle
    }

    /// Sets or updates the trailing [`ResourceState`] barrier synthesized for an imported
    /// texture after all passes complete (e.g., `ResourceState::ExternalRead`).
    pub fn set_texture_final_state(&mut self, texture: GraphTexture, final_state: ResourceState) {
        if let Some(TextureBacking::Imported {
            required_final_state,
            ..
        }) = self.textures.get_mut(texture.0)
        {
            *required_final_state = Some(final_state);
        }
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
        R: FnOnce(&mut RenderPassEncoder<'_>, &GraphResources) + Send + 'static,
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
        R: FnOnce(&mut ComputePassEncoder<'_>, &GraphResources) + Send + 'static,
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
        R: FnOnce(&mut TransferEncoder<'_>, &GraphResources) + Send + 'static,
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
        let mut tex_lifetimes: Vec<Option<(usize, usize)>> = vec![None; self.textures.len()];
        let mut buf_lifetimes: Vec<Option<(usize, usize)>> = vec![None; self.buffers.len()];
        let mut pass_dependencies: Vec<(usize, usize)> = Vec::new();

        let mut plans = Vec::with_capacity(self.passes.len());

        for (pass_idx, pass) in self.passes.iter().enumerate() {
            let mut texture_transitions = Vec::new();
            for &(tex, required_state) in &pass.texture_usages {
                tex_lifetimes[tex.0] = Some(match tex_lifetimes[tex.0] {
                    Some((first, _)) => (first, pass_idx),
                    None => (pass_idx, pass_idx),
                });
                tex_hazards[tex.0].record_access(
                    pass_idx,
                    is_write_state(required_state),
                    &mut pass_dependencies,
                );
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
                buf_lifetimes[buf.0] = Some(match buf_lifetimes[buf.0] {
                    Some((first, _)) => (first, pass_idx),
                    None => (pass_idx, pass_idx),
                });
                buf_hazards[buf.0].record_access(
                    pass_idx,
                    is_write_state(required_state),
                    &mut pass_dependencies,
                );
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

        // Greedy intra-frame aliasing: transient resources with identical canonical keys
        // and disjoint `[first_pass, last_pass]` intervals share the same physical slot.
        let (texture_alias_slots, transient_texture_descs) =
            assign_transient_texture_slots(&self.textures, &tex_lifetimes);
        let (buffer_alias_slots, transient_buffer_descs) =
            assign_transient_buffer_slots(&self.buffers, &buf_lifetimes);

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
            texture_alias_slots,
            buffer_alias_slots,
            transient_texture_descs,
            transient_buffer_descs,
            passes: self.passes,
            plans,
            pass_dependencies,
            final_texture_transitions,
        }
    }
}

fn assign_transient_texture_slots(
    textures: &[TextureBacking],
    lifetimes: &[Option<(usize, usize)>],
) -> (Vec<Option<usize>>, Vec<TextureDesc>) {
    let mut alias_slots = vec![None; textures.len()];
    let mut slot_descs: Vec<TextureDesc> = Vec::new();
    let mut slot_keys: Vec<(TransientTextureKey, Vec<(usize, usize)>)> = Vec::new();

    for (idx, backing) in textures.iter().enumerate() {
        let TextureBacking::Transient(desc) = backing else {
            continue;
        };
        let key = TransientTextureKey::from(desc);
        let interval = lifetimes[idx];

        let mut reused = None;
        if let Some((first, last)) = interval {
            for (slot_idx, (slot_key, ranges)) in slot_keys.iter_mut().enumerate() {
                if *slot_key == key
                    && ranges
                        .iter()
                        .all(|&(a, b)| last < a || b < first)
                {
                    ranges.push((first, last));
                    reused = Some(slot_idx);
                    break;
                }
            }
        }

        let slot_idx = match reused {
            Some(s) => s,
            None => {
                let s = slot_descs.len();
                slot_descs.push(desc.clone());
                let ranges = interval.into_iter().collect();
                slot_keys.push((key, ranges));
                s
            }
        };
        alias_slots[idx] = Some(slot_idx);
    }

    (alias_slots, slot_descs)
}

fn assign_transient_buffer_slots(
    buffers: &[BufferBacking],
    lifetimes: &[Option<(usize, usize)>],
) -> (Vec<Option<usize>>, Vec<BufferDesc>) {
    let mut alias_slots = vec![None; buffers.len()];
    let mut slot_descs: Vec<BufferDesc> = Vec::new();
    let mut slot_keys: Vec<(TransientBufferKey, Vec<(usize, usize)>)> = Vec::new();

    for (idx, backing) in buffers.iter().enumerate() {
        let BufferBacking::Transient(desc) = backing else {
            continue;
        };
        let key = TransientBufferKey::from(desc);
        let interval = lifetimes[idx];

        let mut reused = None;
        if let Some((first, last)) = interval {
            for (slot_idx, (slot_key, ranges)) in slot_keys.iter_mut().enumerate() {
                if *slot_key == key
                    && ranges
                        .iter()
                        .all(|&(a, b)| last < a || b < first)
                {
                    ranges.push((first, last));
                    reused = Some(slot_idx);
                    break;
                }
            }
        }

        let slot_idx = match reused {
            Some(s) => s,
            None => {
                let s = slot_descs.len();
                slot_descs.push(desc.clone());
                let ranges = interval.into_iter().collect();
                slot_keys.push((key, ranges));
                s
            }
        };
        alias_slots[idx] = Some(slot_idx);
    }

    (alias_slots, slot_descs)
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
    depth_attachment: Option<(GraphTexture, LoadOp<f32>, StoreOp, bool)>,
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
        self.depth_attachment = Some((texture, load_op, store_op, false));
        texture
    }

    /// Binds `texture` as a read-only depth attachment (`ResourceState::DepthStencilRead`,
    /// e.g. for depth-tested post-passes that never write depth).
    pub fn read_depth(
        &mut self,
        texture: GraphTexture,
        load_op: LoadOp<f32>,
    ) -> GraphTexture {
        self.texture_usages
            .push((texture, ResourceState::DepthStencilRead));
        self.depth_attachment = Some((texture, load_op, StoreOp::DontCare, true));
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

    pub fn read_buffer(&mut self, buffer: GraphBuffer) -> GraphBuffer {
        self.buffer_usages
            .push((buffer, ResourceState::ShaderRead));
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
    texture_alias_slots: Vec<Option<usize>>,
    buffer_alias_slots: Vec<Option<usize>>,
    transient_texture_descs: Vec<TextureDesc>,
    transient_buffer_descs: Vec<BufferDesc>,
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

    /// Number of physical transient textures required after intra-frame lifetime aliasing.
    #[inline]
    #[must_use]
    pub fn physical_transient_texture_count(&self) -> usize {
        self.transient_texture_descs.len()
    }

    /// Number of physical transient buffers required after intra-frame lifetime aliasing.
    #[inline]
    #[must_use]
    pub fn physical_transient_buffer_count(&self) -> usize {
        self.transient_buffer_descs.len()
    }

    fn materialize_resources(
        textures: Vec<TextureBacking>,
        buffers: Vec<BufferBacking>,
        texture_alias_slots: Vec<Option<usize>>,
        buffer_alias_slots: Vec<Option<usize>>,
        transient_texture_descs: Vec<TextureDesc>,
        transient_buffer_descs: Vec<BufferDesc>,
        device: &mut Device,
        mut pool: Option<&mut TransientResourcePool>,
    ) -> RhiResult<(GraphResources, TransientAllocations)> {
        let mut owned_textures = Vec::with_capacity(transient_texture_descs.len());
        let mut slot_tex_ids = Vec::with_capacity(transient_texture_descs.len());
        for desc in transient_texture_descs {
            let (key, id) = match pool.as_deref_mut() {
                Some(p) => p.acquire_texture(device, desc)?,
                None => {
                    let key = TransientTextureKey::from(&desc);
                    let id = device.create_texture(desc)?;
                    (key, id)
                }
            };
            slot_tex_ids.push(id);
            owned_textures.push((key, id));
        }

        let mut owned_buffers = Vec::with_capacity(transient_buffer_descs.len());
        let mut slot_buf_ids = Vec::with_capacity(transient_buffer_descs.len());
        for desc in transient_buffer_descs {
            let (key, id) = match pool.as_deref_mut() {
                Some(p) => p.acquire_buffer(device, desc)?,
                None => {
                    let key = TransientBufferKey::from(&desc);
                    let id = device.create_buffer(desc)?;
                    (key, id)
                }
            };
            slot_buf_ids.push(id);
            owned_buffers.push((key, id));
        }

        let mut resolved_textures = Vec::with_capacity(textures.len());
        for (idx, backing) in textures.into_iter().enumerate() {
            let id = match backing {
                TextureBacking::Transient(_) => slot_tex_ids[texture_alias_slots[idx].unwrap()],
                TextureBacking::Imported { id, .. } => id,
            };
            let sampled_index = device.texture_bindless_index(id).ok().flatten();
            let storage_index = device.texture_storage_index(id).ok().flatten();
            let cubemap_index = device.texture_cubemap_index(id).ok().flatten();
            resolved_textures.push(ResolvedGraphTexture {
                id,
                sampled_index,
                storage_index,
                cubemap_index,
            });
        }

        let mut resolved_buffers = Vec::with_capacity(buffers.len());
        for (idx, backing) in buffers.into_iter().enumerate() {
            let id = match backing {
                BufferBacking::Transient(_) => slot_buf_ids[buffer_alias_slots[idx].unwrap()],
                BufferBacking::Imported { id, .. } => id,
            };
            let storage_index = device.buffer_storage_index(id).ok().flatten();
            let rw_storage_index = device.buffer_rw_storage_index(id).ok().flatten();
            resolved_buffers.push(ResolvedGraphBuffer {
                id,
                storage_index,
                rw_storage_index,
            });
        }

        Ok((
            GraphResources {
                textures: resolved_textures,
                buffers: resolved_buffers,
            },
            TransientAllocations {
                textures: owned_textures,
                buffers: owned_buffers,
            },
        ))
    }

    /// Materializes transient GPU resources on `Device` and records barriers and pass scopes
    /// serially into a single `CommandBuffer`.
    pub fn encode(self, device: &mut Device) -> RhiResult<(CommandBuffer, TransientAllocations)> {
        self.encode_internal(device, None)
    }

    /// Materializes transient GPU resources via `pool` and records barriers and pass scopes
    /// serially into a single `CommandBuffer`.
    pub fn encode_with_pool(
        self,
        device: &mut Device,
        pool: &mut TransientResourcePool,
    ) -> RhiResult<(CommandBuffer, TransientAllocations)> {
        self.encode_internal(device, Some(pool))
    }

    fn encode_internal(
        self,
        device: &mut Device,
        pool: Option<&mut TransientResourcePool>,
    ) -> RhiResult<(CommandBuffer, TransientAllocations)> {
        let backend = device.backend();
        let (resources, transients) = Self::materialize_resources(
            self.textures,
            self.buffers,
            self.texture_alias_slots,
            self.buffer_alias_slots,
            self.transient_texture_descs,
            self.transient_buffer_descs,
            device,
            pool,
        )?;

        let cmd_buffer = record_serial_commands(
            backend,
            self.passes,
            self.plans,
            self.final_texture_transitions,
            &resources,
        );

        Ok((cmd_buffer, transients))
    }

    /// Materializes transient GPU resources on `Device`, then records every pass concurrently
    /// across `pool` using the reusable `task_graph`.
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
    pub fn encode_parallel_with_gate(
        self,
        device: &mut Device,
        pool: &TaskPool,
        task_graph: &mut TaskGraph,
        submit_gate: Option<&ExternalGate>,
    ) -> RhiResult<(Vec<CommandBuffer>, TransientAllocations)> {
        self.encode_parallel_internal(device, None, pool, task_graph, submit_gate)
    }

    /// Like [`encode_parallel_with_gate`](Self::encode_parallel_with_gate), acquiring transient
    /// resources from `transient_pool` for cross-frame reuse and stable bindless indices.
    pub fn encode_parallel_with_gate_and_pool(
        self,
        device: &mut Device,
        transient_pool: &mut TransientResourcePool,
        pool: &TaskPool,
        task_graph: &mut TaskGraph,
        submit_gate: Option<&ExternalGate>,
    ) -> RhiResult<(Vec<CommandBuffer>, TransientAllocations)> {
        self.encode_parallel_internal(device, Some(transient_pool), pool, task_graph, submit_gate)
    }

    fn encode_parallel_internal(
        self,
        device: &mut Device,
        transient_pool: Option<&mut TransientResourcePool>,
        pool: &TaskPool,
        task_graph: &mut TaskGraph,
        submit_gate: Option<&ExternalGate>,
    ) -> RhiResult<(Vec<CommandBuffer>, TransientAllocations)> {
        let backend = device.backend();
        let (resources, transients) = Self::materialize_resources(
            self.textures,
            self.buffers,
            self.texture_alias_slots,
            self.buffer_alias_slots,
            self.transient_texture_descs,
            self.transient_buffer_descs,
            device,
            transient_pool,
        )?;

        let cmd_buffers = record_parallel_commands(
            backend,
            self.passes,
            self.plans,
            self.final_texture_transitions,
            &resources,
            pool,
            task_graph,
            submit_gate,
        )?;

        Ok((cmd_buffers, transients))
    }
}

fn build_barrier_batch(plan: CompiledPassPlan, resources: &GraphResources) -> BarrierBatch {
    BarrierBatch {
        textures: plan
            .texture_transitions
            .into_iter()
            .map(|t| TextureBarrier::whole(resources.texture_id(t.texture), t.before, t.after))
            .collect(),
        buffers: plan
            .buffer_transitions
            .into_iter()
            .map(|b| BufferBarrier {
                buffer: resources.buffer_id(b.buffer),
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
    resources: &GraphResources,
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
                        texture: resources.texture_id(tex),
                        load_op,
                        store_op,
                    })
                    .collect(),
                depth_attachment: depth_attachment.map(|(tex, load_op, store_op, read_only)| {
                    DepthAttachmentDesc {
                        texture: resources.texture_id(tex),
                        load_op,
                        store_op,
                        read_only,
                    }
                }),
            };
            let mut rpass = encoder.begin_render_pass(desc);
            record(&mut rpass, resources);
        }
        PassCallback::Compute { record } => {
            let mut cpass = encoder.begin_compute_pass();
            record(&mut cpass, resources);
        }
        PassCallback::Transfer { record } => {
            let mut xpass = encoder.begin_transfer_pass();
            record(&mut xpass, resources);
        }
    }
}

fn build_final_present_barriers(
    final_texture_transitions: Vec<VirtualTextureTransition>,
    resources: &GraphResources,
) -> BarrierBatch {
    BarrierBatch {
        textures: final_texture_transitions
            .into_iter()
            .map(|t| TextureBarrier::whole(resources.texture_id(t.texture), t.before, t.after))
            .collect(),
        buffers: Vec::new(),
    }
}

fn record_serial_commands(
    backend: Backend,
    passes: Vec<PassNode>,
    plans: Vec<CompiledPassPlan>,
    final_texture_transitions: Vec<VirtualTextureTransition>,
    resources: &GraphResources,
) -> CommandBuffer {
    let mut encoder = CommandEncoder::new(backend);

    for (pass, plan) in passes.into_iter().zip(plans.into_iter()) {
        let barriers = build_barrier_batch(plan, resources);
        record_pass_into_encoder(&mut encoder, pass, &barriers, resources);
    }

    if !final_texture_transitions.is_empty() {
        let present_barriers = build_final_present_barriers(final_texture_transitions, resources);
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
    resources: &GraphResources,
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
                let barriers = build_barrier_batch(plan, resources);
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
            record_pass_into_encoder(&mut encoder, pass, &barriers, resources);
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
                    let barriers = build_barrier_batch(plan, resources);
                    let weight = pass.weight;
                    let tid = scope.spawn_weighted(weight, move || {
                        let mut encoder = CommandEncoder::new(backend);
                        record_pass_into_encoder(&mut encoder, pass, &barriers, resources);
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
        let present_barriers = build_final_present_barriers(final_texture_transitions, resources);
        present_encoder.pipeline_barriers(&present_barriers);
        cmd_buffers.push(present_encoder.finish());
    }

    Ok(cmd_buffers)
}

pub struct TransientAllocations {
    textures: Vec<(TransientTextureKey, TextureId)>,
    buffers: Vec<(TransientBufferKey, BufferId)>,
}

impl TransientAllocations {
    /// Returns all transient allocations to `pool` for reuse in future frames.
    pub fn release_to_pool(self, pool: &mut TransientResourcePool, completed_frame: u64) {
        for (key, tex) in self.textures {
            pool.return_texture(key, tex, completed_frame);
        }
        for (key, buf) in self.buffers {
            pool.return_buffer(key, buf, completed_frame);
        }
    }

    /// Immediately destroys all transient allocations on `device`.
    pub fn release(self, device: &mut Device) -> RhiResult<()> {
        for (_, tex) in self.textures {
            device.destroy_texture(tex)?;
        }
        for (_, buf) in self.buffers {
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
            move |pass, _res| {
                pass.draw(3, 1, 0, 0);
            }
        });

        graph.add_compute_pass("tonemap", |b| {
            b.read_texture(hdr);
            b.write_storage_texture(ldr);
            move |pass, _res| {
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
            move |_pass, _res| {}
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
            move |_, _| {}
        });
        // Pass 1 & Pass 2 read tex (RAW from 0, independent of each other)
        graph.add_compute_pass("read_1", |b| {
            b.read_texture(tex);
            move |_, _| {}
        });
        graph.add_compute_pass("read_2", |b| {
            b.read_texture(tex);
            move |_, _| {}
        });
        // Pass 3 writes tex again (WAR from 1 & 2)
        graph.add_compute_pass("write_3", |b| {
            b.write_storage_texture(tex);
            move |_, _| {}
        });
        // Pass 4 writes tex again (WAW from 3)
        graph.add_compute_pass("write_4", |b| {
            b.write_storage_texture(tex);
            move |_, _| {}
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
                move |enc, _res| {
                    enc.draw(36, 4, 0, 0);
                }
            });
            graph.add_compute_pass("bloom_extract", |b| {
                b.weight(150);
                b.read_texture(hdr);
                b.write_storage_texture(bloom);
                move |enc, _res| {
                    enc.dispatch(64, 36, 1);
                }
            });
            graph.add_render_pass("composite", |b| {
                b.weight(200);
                b.read_texture(hdr);
                b.read_texture(bloom);
                b.write_color(backbuffer, LoadOp::DontCare, StoreOp::Store);
                move |enc, _res| {
                    enc.draw(3, 1, 0, 0);
                }
            });

            graph.compile()
        };

        let resources = GraphResources::from_raw_ids(
            &[
                TextureId::new(10, 1),
                TextureId::new(11, 1),
                TextureId::new(12, 1),
            ],
            &[],
        );

        let serial_compiled = build_graph();
        let serial_cb = record_serial_commands(
            Backend::Vulkan,
            serial_compiled.passes,
            serial_compiled.plans,
            serial_compiled.final_texture_transitions,
            &resources,
        );

        let pool = TaskPool::with_threads(4);
        let mut task_graph = TaskGraph::with_name("test_render_graph");
        let parallel_compiled = build_graph();
        let parallel_cbs = record_parallel_commands(
            Backend::Vulkan,
            parallel_compiled.passes,
            parallel_compiled.plans,
            parallel_compiled.final_texture_transitions,
            &resources,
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
            move |enc, _res| {
                b0.wait();
                enc.draw(3, 1, 0, 0);
            }
        });
        graph.add_render_pass("shadow_cascade_1", |b| {
            b.write_color(t1, LoadOp::Clear([1.0; 4]), StoreOp::Store);
            move |enc, _res| {
                b1.wait();
                enc.draw(6, 1, 0, 0);
            }
        });

        let compiled = graph.compile();
        let pool = TaskPool::with_threads(2);
        let mut task_graph = TaskGraph::with_name("concurrent_test");
        let resources = GraphResources::from_raw_ids(&[TextureId::new(0, 1), TextureId::new(1, 1)], &[]);

        let cbs = record_parallel_commands(
            Backend::Vulkan,
            compiled.passes,
            compiled.plans,
            compiled.final_texture_transitions,
            &resources,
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
                move |enc, _res| enc.draw(3, 1, 0, 0)
            });
            graph.add_compute_pass("pass_b", |b| {
                b.read_texture(t0);
                b.write_storage_texture(t1);
                move |enc, _res| enc.dispatch(8, 8, 1)
            });

            let compiled = graph.compile();
            let mut tg = TaskGraph::with_name("nested_test");
            let resources =
                GraphResources::from_raw_ids(&[TextureId::new(0, 1), TextureId::new(1, 1)], &[]);
            let cbs = record_parallel_commands(
                Backend::Vulkan,
                compiled.passes,
                compiled.plans,
                compiled.final_texture_transitions,
                &resources,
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
            move |enc, _res| {
                assert!(!gate_for_pass.is_signaled());
                enc.draw(3, 1, 0, 0);
                pass_recorded_flag.store(true, Ordering::Release);
                gate_for_pass.signal();
            }
        });

        let compiled = graph.compile();
        let pool = TaskPool::with_threads(2);
        let mut tg = TaskGraph::with_name("gated_test");
        let resources = GraphResources::from_raw_ids(&[TextureId::new(0, 1)], &[]);

        let cbs = record_parallel_commands(
            Backend::Vulkan,
            compiled.passes,
            compiled.plans,
            compiled.final_texture_transitions,
            &resources,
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
                move |enc, _res| {
                    opaque.replay(enc);
                }
            });
            graph.add_render_pass("transparent", |b| {
                b.weight_from_draw_list(&trans);
                b.write_color(backbuffer, LoadOp::Load, StoreOp::Store);
                move |enc, _res| {
                    trans.replay(enc);
                }
            });
            graph.compile()
        };

        let resources = GraphResources::from_raw_ids(&[TextureId::new(0, 1)], &[]);
        let serial_compiled = build_graph(Arc::clone(&opaque_list), Arc::clone(&trans_list));
        let serial_cb = record_serial_commands(
            Backend::Vulkan,
            serial_compiled.passes,
            serial_compiled.plans,
            serial_compiled.final_texture_transitions,
            &resources,
        );

        let pool = TaskPool::with_threads(2);
        let mut task_graph = TaskGraph::with_name("draw_list_parallel_test");
        let parallel_compiled = build_graph(opaque_list, trans_list);
        let parallel_cbs = record_parallel_commands(
            Backend::Vulkan,
            parallel_compiled.passes,
            parallel_compiled.plans,
            parallel_compiled.final_texture_transitions,
            &resources,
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
            dimension: TextureDimension::D2,
        });
        let backbuffer = graph.import_swapchain_target(TextureId::new(1, 1));

        graph.add_transfer_pass("upload_albedo", |pass| {
            pass.write_texture_copy(tex);
            |_enc, _res| {}
        });
        graph.add_render_pass("sample_albedo", |pass| {
            pass.read_texture(tex);
            pass.write_color(backbuffer, LoadOp::Clear([0.0, 0.0, 0.0, 1.0]), StoreOp::Store);
            |_enc, _res| {}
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

    #[test]
    fn aliases_non_overlapping_transients_with_identical_descriptors() {
        let mut graph = RenderGraph::new();
        let a = graph.create_color_target("temp_a", 512, 512, TextureFormat::Rgba16Float);
        let b = graph.create_color_target("temp_b", 512, 512, TextureFormat::Rgba16Float);
        let c = graph.create_color_target("temp_c", 512, 512, TextureFormat::Rgba16Float);

        // Pass 0 writes `a`, Pass 1 reads `a` and writes `b` (so `a` and `b` overlap at pass 1).
        graph.add_render_pass("pass_0", |p| {
            p.write_color(a, LoadOp::Clear([0.0; 4]), StoreOp::Store);
            |_, _| {}
        });
        graph.add_compute_pass("pass_1", |p| {
            p.read_texture(a);
            p.write_storage_texture(b);
            |_, _| {}
        });
        // Pass 2 reads `b` and writes `c` (`a`'s lifetime ended at pass 1 < 2, so `c` aliases `a`!).
        graph.add_compute_pass("pass_2", |p| {
            p.read_texture(b);
            p.write_storage_texture(c);
            |_, _| {}
        });

        let compiled = graph.compile();
        // 3 virtual transient textures collapse into 2 physical transient slots!
        assert_eq!(compiled.physical_transient_texture_count(), 2);
        assert_eq!(compiled.texture_alias_slots[a.0], compiled.texture_alias_slots[c.0]);
        assert_ne!(compiled.texture_alias_slots[a.0], compiled.texture_alias_slots[b.0]);
    }
}
