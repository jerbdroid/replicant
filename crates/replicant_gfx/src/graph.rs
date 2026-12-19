use std::collections::HashMap;

use replicant_rhi::{
    BarrierBatch, BufferBarrier, BufferDesc, BufferId, ColorAttachmentDesc, CommandBuffer,
    ComputePassEncoder, DepthAttachmentDesc, Device, LoadOp, RenderPassDesc, RenderPassEncoder,
    ResourceState, RhiResult, StoreOp, TextureBarrier, TextureDesc, TextureFormat, TextureId,
    TextureUsage, TransferEncoder,
};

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
    pub texture_transitions: Vec<VirtualTextureTransition>,
    pub buffer_transitions: Vec<VirtualBufferTransition>,
}

enum PassCallback {
    Render {
        color_attachments: Vec<(GraphTexture, LoadOp<[f32; 4]>, StoreOp)>,
        depth_attachment: Option<(GraphTexture, LoadOp<f32>, StoreOp)>,
        record: Box<dyn FnOnce(&mut RenderPassEncoder<'_>)>,
    },
    Compute {
        record: Box<dyn FnOnce(&mut ComputePassEncoder<'_>)>,
    },
    Transfer {
        record: Box<dyn FnOnce(&mut TransferEncoder<'_>)>,
    },
}

struct PassNode {
    name: String,
    texture_usages: Vec<(GraphTexture, ResourceState)>,
    buffer_usages: Vec<(GraphBuffer, ResourceState)>,
    callback: PassCallback,
}

/// Declarative engine-level Render Graph.
///
/// Engine and gameplay code declare virtual resources and read/write intents per pass;
/// `RenderGraph` automatically synthesizes cross-API `BarrierBatch` transitions (including
/// trailing `ResourceState::Present` transitions for swapchain backbuffers) and lowers
/// passes into `replicant_rhi` pass-scoped encoders.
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
        R: FnOnce(&mut RenderPassEncoder<'_>) + 'static,
    {
        let mut builder = RenderPassBuilder::default();
        let record = setup(&mut builder);
        self.passes.push(PassNode {
            name: name.into(),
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
        R: FnOnce(&mut ComputePassEncoder<'_>) + 'static,
    {
        let mut builder = ComputePassBuilder::default();
        let record = setup(&mut builder);
        self.passes.push(PassNode {
            name: name.into(),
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
        R: FnOnce(&mut TransferEncoder<'_>) + 'static,
    {
        let mut builder = TransferPassBuilder::default();
        let record = setup(&mut builder);
        self.passes.push(PassNode {
            name: name.into(),
            texture_usages: Vec::new(),
            buffer_usages: builder.buffer_usages,
            callback: PassCallback::Transfer {
                record: Box::new(record),
            },
        });
    }

    /// Compiles the pass schedule and synthesizes explicit resource transitions between passes
    /// plus trailing presentation transitions for imported swapchain targets.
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

        let mut plans = Vec::with_capacity(self.passes.len());

        for pass in &self.passes {
            let mut texture_transitions = Vec::new();
            for &(tex, required_state) in &pass.texture_usages {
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
                texture_transitions,
                buffer_transitions,
            });
        }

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
            final_texture_transitions,
        }
    }
}

fn needs_barrier(before: ResourceState, after: ResourceState) -> bool {
    if before != after {
        return true;
    }
    matches!(
        after,
        ResourceState::ShaderReadWrite
            | ResourceState::ColorAttachmentWrite
            | ResourceState::DepthStencilWrite
            | ResourceState::CopyDst
    )
}

#[derive(Default)]
pub struct RenderPassBuilder {
    texture_usages: Vec<(GraphTexture, ResourceState)>,
    buffer_usages: Vec<(GraphBuffer, ResourceState)>,
    color_attachments: Vec<(GraphTexture, LoadOp<[f32; 4]>, StoreOp)>,
    depth_attachment: Option<(GraphTexture, LoadOp<f32>, StoreOp)>,
}

impl RenderPassBuilder {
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

#[derive(Default)]
pub struct ComputePassBuilder {
    texture_usages: Vec<(GraphTexture, ResourceState)>,
    buffer_usages: Vec<(GraphBuffer, ResourceState)>,
}

impl ComputePassBuilder {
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

#[derive(Default)]
pub struct TransferPassBuilder {
    buffer_usages: Vec<(GraphBuffer, ResourceState)>,
}

impl TransferPassBuilder {
    pub fn read_src_buffer(&mut self, buffer: GraphBuffer) -> GraphBuffer {
        self.buffer_usages.push((buffer, ResourceState::CopySrc));
        buffer
    }

    pub fn write_dst_buffer(&mut self, buffer: GraphBuffer) -> GraphBuffer {
        self.buffer_usages.push((buffer, ResourceState::CopyDst));
        buffer
    }
}

pub struct CompiledRenderGraph {
    textures: Vec<TextureBacking>,
    buffers: Vec<BufferBacking>,
    passes: Vec<PassNode>,
    plans: Vec<CompiledPassPlan>,
    final_texture_transitions: Vec<VirtualTextureTransition>,
}

impl CompiledRenderGraph {
    pub fn pass_plans(&self) -> &[CompiledPassPlan] {
        &self.plans
    }

    pub fn final_texture_transitions(&self) -> &[VirtualTextureTransition] {
        &self.final_texture_transitions
    }

    /// Materializes transient GPU resources on `Device`, records barriers and pass scopes
    /// (plus trailing swapchain `Present` barriers) into a `CommandBuffer`.
    pub fn encode(self, device: &mut Device) -> RhiResult<(CommandBuffer, TransientAllocations)> {
        let mut physical_textures = Vec::with_capacity(self.textures.len());
        let mut owned_textures = Vec::new();
        for backing in self.textures {
            match backing {
                TextureBacking::Transient(desc) => {
                    let id = device.create_texture(desc)?;
                    physical_textures.push(id);
                    owned_textures.push(id);
                }
                TextureBacking::Imported { id, .. } => physical_textures.push(id),
            }
        }

        let mut physical_buffers = Vec::with_capacity(self.buffers.len());
        let mut owned_buffers = Vec::new();
        for backing in self.buffers {
            match backing {
                BufferBacking::Transient(desc) => {
                    let id = device.create_buffer(desc)?;
                    physical_buffers.push(id);
                    owned_buffers.push(id);
                }
                BufferBacking::Imported { id, .. } => physical_buffers.push(id),
            }
        }

        let mut encoder = device.create_command_encoder();

        for (pass, plan) in self.passes.into_iter().zip(self.plans.into_iter()) {
            let barriers = BarrierBatch {
                textures: plan
                    .texture_transitions
                    .into_iter()
                    .map(|t| TextureBarrier {
                        texture: physical_textures[t.texture.0],
                        before: t.before,
                        after: t.after,
                    })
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
            };
            encoder.pipeline_barriers(&barriers);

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

        if !self.final_texture_transitions.is_empty() {
            let present_barriers = BarrierBatch {
                textures: self
                    .final_texture_transitions
                    .into_iter()
                    .map(|t| TextureBarrier {
                        texture: physical_textures[t.texture.0],
                        before: t.before,
                        after: t.after,
                    })
                    .collect(),
                buffers: Vec::new(),
            };
            encoder.pipeline_barriers(&present_barriers);
        }

        Ok((
            encoder.finish(),
            TransientAllocations {
                textures: owned_textures,
                buffers: owned_buffers,
            },
        ))
    }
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
    use super::*;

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
}
