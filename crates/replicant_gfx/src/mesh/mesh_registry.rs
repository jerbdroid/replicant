use replicant_rhi::{
    BufferId, BufferUsage, HandlePool, IndexFormat, MemoryLocation, RhiError, RhiResult,
};

use crate::GraphicsEngine;
use crate::draw_list::{
    AssetEpoch, DrawCommand, IndexBufferBinding, MAX_VERTEX_STREAMS, MeshId, MeshResolver, MeshTag,
    ResolvedMesh, VertexStreamBinding,
};
use crate::material::pack_vertices;

use super::mesh_data::{Aabb, MeshData, SubmeshRange, pack_indices};

struct MeshSlot {
    vertex_buffer: BufferId,
    index_buffer: Option<BufferId>,
    owns_gpu_buffers: bool,
    vertex_layout_hash: u64,
    submeshes: Vec<SubmeshRange>,
    bounds: Aabb,
    sort_id: u8,
    epoch: AssetEpoch,
}

/// Concrete, `Send + Sync` [`MeshResolver`] managing uploaded GPU vertex/index buffers
/// and resolving `(MeshId, submesh)` to [`ResolvedMesh`] descriptors.
///
/// Mirrors [`crate::material::MaterialRegistry`] for Replicant's split-thread execution model:
/// - **Main thread**: upload CPU [`MeshData`] to GPU buffers ([`Self::upload_mesh`]), update
///   the active per-instance stream binding ([`Self::set_instance_stream`]), and retire meshes
///   ([`Self::remove_mesh`] / [`Self::retire_all`]).
/// - **Worker threads**: lock-free read-only resolution via [`MeshResolver::resolve_mesh`]
///   during [`crate::draw_list::DrawListCompiler::compile_frame_parallel`].
pub struct MeshRegistry {
    meshes: HandlePool<MeshTag, MeshSlot>,
    count: usize,
    default_instance_stream: Option<VertexStreamBinding>,
    next_sort_id: u8,
    global_epoch: AssetEpoch,
    bounds_epoch: AssetEpoch,
}

impl Default for MeshRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl MeshRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self {
            meshes: HandlePool::new(),
            count: 0,
            default_instance_stream: None,
            next_sort_id: 1,
            global_epoch: AssetEpoch(1),
            bounds_epoch: AssetEpoch(1),
        }
    }

    #[inline]
    #[must_use]
    pub const fn global_epoch(&self) -> AssetEpoch {
        self.global_epoch
    }

    /// Monotonic epoch incremented only when mesh geometry/bounds change (mesh upload,
    /// external registration, removal, or retirement)—never on per-frame instance-stream
    /// binding rotations.
    #[inline]
    #[must_use]
    pub const fn bounds_epoch(&self) -> AssetEpoch {
        self.bounds_epoch
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn bump_global_epoch(&mut self) -> AssetEpoch {
        self.global_epoch = AssetEpoch(self.global_epoch.0.wrapping_add(1).max(1));
        self.global_epoch
    }

    fn bump_bounds_epoch(&mut self) -> AssetEpoch {
        self.bounds_epoch = AssetEpoch(self.bounds_epoch.0.wrapping_add(1).max(1));
        self.bump_global_epoch()
    }

    /// Sets the default per-instance vertex stream (typically slot 1, backed by
    /// [`crate::material::InstanceBuffer`] or [`crate::material::FrameInstanceBufferPool`])
    /// attached to resolved meshes.
    pub fn set_instance_stream(&mut self, binding: Option<VertexStreamBinding>) {
        if self.default_instance_stream != binding {
            self.default_instance_stream = binding;
            self.bump_global_epoch();
        }
    }

    #[inline]
    #[must_use]
    pub const fn instance_stream(&self) -> Option<VertexStreamBinding> {
        self.default_instance_stream
    }

    /// Uploads `data` to `GpuOnly` vertex (and optional `u32` index) buffers on `engine`
    /// and registers the resulting [`MeshId`].
    pub fn upload_mesh(
        &mut self,
        engine: &mut GraphicsEngine,
        data: &MeshData,
        vertex_layout_hash: u64,
    ) -> RhiResult<MeshId> {
        if data.vertices.is_empty() {
            return Err(RhiError::ApiError {
                backend: engine.active_backend(),
                message: "cannot upload MeshData with 0 vertices".to_string(),
            });
        }
        if data.submeshes.is_empty() {
            return Err(RhiError::ApiError {
                backend: engine.active_backend(),
                message: "cannot upload MeshData with 0 submeshes".to_string(),
            });
        }

        let vb_label = data
            .label
            .as_ref()
            .map(|l| format!("{l}_vb"))
            .or_else(|| Some("mesh_vb".to_string()));
        let vb_bytes = pack_vertices(&data.vertices);
        let vertex_buffer = engine.create_buffer_with_data(
            vb_label,
            BufferUsage::VERTEX,
            MemoryLocation::GpuOnly,
            &vb_bytes,
        )?;

        let index_buffer = if let Some(indices) = &data.indices {
            if indices.is_empty() {
                None
            } else {
                let ib_label = data
                    .label
                    .as_ref()
                    .map(|l| format!("{l}_ib"))
                    .or_else(|| Some("mesh_ib".to_string()));
                let ib_bytes = pack_indices(indices);
                match engine.create_buffer_with_data(
                    ib_label,
                    BufferUsage::INDEX,
                    MemoryLocation::GpuOnly,
                    &ib_bytes,
                ) {
                    Ok(id) => Some(id),
                    Err(err) => {
                        let _ = engine.retire_buffer(vertex_buffer);
                        return Err(err);
                    }
                }
            }
        } else {
            None
        };

        let sort_id = self.next_sort_id;
        self.next_sort_id = self.next_sort_id.wrapping_add(1).max(1);
        let epoch = self.bump_bounds_epoch();

        let id = self.meshes.insert(MeshSlot {
            vertex_buffer,
            index_buffer,
            owns_gpu_buffers: true,
            vertex_layout_hash,
            submeshes: data.submeshes.clone(),
            bounds: data.bounds,
            sort_id,
            epoch,
        });
        self.count += 1;
        Ok(id)
    }

    /// Registers externally managed GPU buffers (useful for CPU-only tests or custom allocators).
    ///
    /// Buffers registered through this method are not retired by [`Self::remove_mesh`] or
    /// [`Self::retire_all`].
    pub fn register_external(
        &mut self,
        vertex_buffer: BufferId,
        index_buffer: Option<BufferId>,
        submeshes: Vec<SubmeshRange>,
        bounds: Aabb,
        vertex_layout_hash: u64,
    ) -> MeshId {
        let sort_id = self.next_sort_id;
        self.next_sort_id = self.next_sort_id.wrapping_add(1).max(1);
        let epoch = self.bump_bounds_epoch();

        self.count += 1;
        self.meshes.insert(MeshSlot {
            vertex_buffer,
            index_buffer,
            owns_gpu_buffers: false,
            vertex_layout_hash,
            submeshes,
            bounds,
            sort_id,
            epoch,
        })
    }

    /// Returns the local-space [`Aabb`] of `id`, if present.
    #[must_use]
    pub fn bounds(&self, id: MeshId) -> Option<Aabb> {
        self.meshes.get(id).map(|slot| slot.bounds)
    }

    /// Returns the local-space [`Aabb`] of `(id, submesh)`, if present.
    ///
    /// Uses the submesh's tight per-submesh [`SubmeshRange::bounds`] when valid, otherwise
    /// falls back to the mesh-level [`MeshData::bounds`].
    #[must_use]
    pub fn submesh_bounds(&self, id: MeshId, submesh: u16) -> Option<Aabb> {
        let slot = self.meshes.get(id)?;
        let range = slot.submeshes.get(usize::from(submesh))?;
        if range.bounds.is_valid() {
            Some(range.bounds)
        } else {
            Some(slot.bounds)
        }
    }

    /// Returns the number of submeshes in `id`, if present.
    #[must_use]
    pub fn submesh_count(&self, id: MeshId) -> Option<usize> {
        self.meshes.get(id).map(|slot| slot.submeshes.len())
    }

    /// Returns the per-mesh [`AssetEpoch`] of `id`, if present.
    #[must_use]
    pub fn mesh_epoch(&self, id: MeshId) -> Option<AssetEpoch> {
        self.meshes.get(id).map(|slot| slot.epoch)
    }

    /// Replaces the GPU vertex/index buffers and bounds backing `id` in place (e.g. on mesh
    /// hot-reload), preserving `id`, retiring old owned buffers via deferred frames, and
    /// bumping both `bounds_epoch` and `global_epoch`.
    pub fn replace_mesh(
        &mut self,
        id: MeshId,
        engine: &mut GraphicsEngine,
        data: &MeshData,
        vertex_layout_hash: u64,
    ) -> RhiResult<()> {
        if self.meshes.get(id).is_none() {
            return Err(RhiError::InvalidHandle {
                resource_kind: "mesh",
            });
        }
        if data.vertices.is_empty() {
            return Err(RhiError::ApiError {
                backend: engine.active_backend(),
                message: "cannot replace MeshData with 0 vertices".to_string(),
            });
        }
        if data.submeshes.is_empty() {
            return Err(RhiError::ApiError {
                backend: engine.active_backend(),
                message: "cannot replace MeshData with 0 submeshes".to_string(),
            });
        }

        let vb_label = data
            .label
            .as_ref()
            .map(|l| format!("{l}_vb"))
            .or_else(|| Some("mesh_vb".to_string()));
        let vb_bytes = pack_vertices(&data.vertices);
        let new_vb = engine.create_buffer_with_data(
            vb_label,
            BufferUsage::VERTEX,
            MemoryLocation::GpuOnly,
            &vb_bytes,
        )?;

        let new_ib = if let Some(indices) = &data.indices {
            if indices.is_empty() {
                None
            } else {
                let ib_label = data
                    .label
                    .as_ref()
                    .map(|l| format!("{l}_ib"))
                    .or_else(|| Some("mesh_ib".to_string()));
                let ib_bytes = pack_indices(indices);
                match engine.create_buffer_with_data(
                    ib_label,
                    BufferUsage::INDEX,
                    MemoryLocation::GpuOnly,
                    &ib_bytes,
                ) {
                    Ok(ib_id) => Some(ib_id),
                    Err(err) => {
                        let _ = engine.retire_buffer(new_vb);
                        return Err(err);
                    }
                }
            }
        } else {
            None
        };

        let next_epoch = self.bump_bounds_epoch();
        let (old_vb, old_ib, old_owned) = {
            let slot = self.meshes.get_mut(id).expect("validated mesh slot");
            let prev = (slot.vertex_buffer, slot.index_buffer, slot.owns_gpu_buffers);
            slot.vertex_buffer = new_vb;
            slot.index_buffer = new_ib;
            slot.owns_gpu_buffers = true;
            slot.vertex_layout_hash = vertex_layout_hash;
            slot.submeshes = data.submeshes.clone();
            slot.bounds = data.bounds;
            slot.epoch = next_epoch;
            prev
        };

        if old_owned {
            engine.retire_buffer(old_vb)?;
            if let Some(ib) = old_ib {
                engine.retire_buffer(ib)?;
            }
        }
        Ok(())
    }

    /// Removes `id` from the registry and retires its owned GPU buffers once in-flight frames complete.
    pub fn remove_mesh(&mut self, id: MeshId, engine: &mut GraphicsEngine) -> RhiResult<bool> {
        let Some(slot) = self.meshes.remove(id) else {
            return Ok(false);
        };
        self.count = self.count.saturating_sub(1);
        self.bump_bounds_epoch();
        if slot.owns_gpu_buffers {
            engine.retire_buffer(slot.vertex_buffer)?;
            if let Some(ib) = slot.index_buffer {
                engine.retire_buffer(ib)?;
            }
        }
        Ok(true)
    }

    /// Retires all owned GPU buffers and clears the registry.
    pub fn retire_all(&mut self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        let drained: Vec<MeshSlot> = self.meshes.drain_values().collect();
        self.count = 0;
        if !drained.is_empty() {
            self.bump_bounds_epoch();
        }
        for slot in drained {
            if slot.owns_gpu_buffers {
                engine.retire_buffer(slot.vertex_buffer)?;
                if let Some(ib) = slot.index_buffer {
                    engine.retire_buffer(ib)?;
                }
            }
        }
        Ok(())
    }
}

impl MeshResolver for MeshRegistry {
    fn resolve_mesh(&self, mesh: MeshId, submesh: u16) -> Option<ResolvedMesh> {
        let slot = self.meshes.get(mesh)?;
        let range = *slot.submeshes.get(usize::from(submesh))?;

        let mut vertex_streams = [None; MAX_VERTEX_STREAMS];
        vertex_streams[0] = Some(VertexStreamBinding {
            slot: 0,
            buffer: slot.vertex_buffer,
            offset: 0,
        });
        vertex_streams[1] = self.default_instance_stream;

        let (index_buffer, draw_template) = match slot.index_buffer {
            Some(ib) => (
                Some(IndexBufferBinding {
                    buffer: ib,
                    offset: 0,
                    format: IndexFormat::Uint32,
                }),
                DrawCommand::Indexed {
                    index_count: range.element_count,
                    instance_count: 1,
                    first_index: range.first_element,
                    vertex_offset: range.vertex_offset,
                    first_instance: 0,
                },
            ),
            None => (
                None,
                DrawCommand::NonIndexed {
                    vertex_count: range.element_count,
                    instance_count: 1,
                    first_vertex: range.first_element,
                    first_instance: 0,
                },
            ),
        };

        Some(ResolvedMesh {
            vertex_streams,
            index_buffer,
            draw_template,
            vertex_layout_hash: slot.vertex_layout_hash,
            sort_id: slot.sort_id,
            epoch: slot.epoch.max(self.global_epoch),
        })
    }
}
