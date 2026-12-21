use std::collections::HashMap;

use glam::Mat4;
use replicant_rhi::{
    BindlessSamplerIndex, BindlessTextureIndex, BufferDesc, BufferId, BufferUsage, MemoryLocation,
    PushConstantBytes, RhiError, RhiResult, VertexAttributeDesc, VertexBufferLayoutDesc,
    VertexFormat, VertexStepMode,
};

use crate::GraphicsEngine;
use crate::draw_list::VertexStreamBinding;

/// Standard per-vertex payload matching `shaders/mesh_unlit.slang` (slot 0, 48 bytes).
///
/// Layout:
/// - `position`: `[f32; 3]` at location 0, offset 0
/// - `normal`:   `[f32; 3]` at location 1, offset 12
/// - `uv`:       `[f32; 2]` at location 2, offset 24
/// - `color`:    `[f32; 4]` at location 3, offset 32
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

impl MeshVertex {
    pub const STRIDE: u32 = 48;

    #[inline]
    #[must_use]
    pub const fn new(
        position: [f32; 3],
        normal: [f32; 3],
        uv: [f32; 2],
        color: [f32; 4],
    ) -> Self {
        Self {
            position,
            normal,
            uv,
            color,
        }
    }

    /// Convenience constructor for unlit/color-only vertices (defaults `normal` to `+Y` and `uv` to `(0, 0)`).
    #[inline]
    #[must_use]
    pub const fn from_pos_color(position: [f32; 3], color: [f32; 4]) -> Self {
        Self {
            position,
            normal: [0.0, 1.0, 0.0],
            uv: [0.0, 0.0],
            color,
        }
    }

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 48] {
        let mut out = [0u8; 48];
        for (i, v) in self.position.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.normal.iter().enumerate() {
            out[12 + i * 4..12 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.uv.iter().enumerate() {
            out[24 + i * 4..24 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.color.iter().enumerate() {
            out[32 + i * 4..32 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// Packs a slice of [`MeshVertex`] into contiguous little-endian bytes for GPU upload.
#[must_use]
pub fn pack_vertices(vertices: &[MeshVertex]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vertices.len() * MeshVertex::STRIDE as usize);
    for &v in vertices {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// Standard per-instance payload matching `shaders/mesh_unlit.slang` (slot 1, 80 bytes).
///
/// Stores a column-major 4x4 `mvp` matrix (`[[f32; 4]; 4]`, 64 bytes) and a per-instance
/// RGBA `tint` multiplier (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InstanceData {
    pub mvp: [[f32; 4]; 4],
    pub tint: [f32; 4],
}

impl Default for InstanceData {
    fn default() -> Self {
        Self::identity()
    }
}

impl InstanceData {
    pub const STRIDE: u32 = 80;

    #[inline]
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            mvp: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            tint: [1.0, 1.0, 1.0, 1.0],
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_mvp(mvp: [[f32; 4]; 4]) -> Self {
        Self {
            mvp,
            tint: [1.0, 1.0, 1.0, 1.0],
        }
    }

    #[inline]
    #[must_use]
    pub fn from_mat4(mvp: Mat4) -> Self {
        Self::from_mvp(mvp.to_cols_array_2d())
    }

    #[inline]
    #[must_use]
    pub const fn with_tint(mut self, tint: [f32; 4]) -> Self {
        self.tint = tint;
        self
    }

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 80] {
        let mut out = [0u8; 80];
        let mut offset = 0;
        for col in self.mvp {
            for v in col {
                out[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
                offset += 4;
            }
        }
        for v in self.tint {
            out[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
            offset += 4;
        }
        out
    }
}

/// Packs a slice of [`InstanceData`] into contiguous little-endian bytes for GPU upload.
#[must_use]
pub fn pack_instances(instances: &[InstanceData]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(instances.len() * InstanceData::STRIDE as usize);
    for &inst in instances {
        bytes.extend_from_slice(&inst.to_le_bytes());
    }
    bytes
}

/// Material-scoped push-constant block matching `MaterialPushConstants` in `shaders/mesh_unlit.slang`
/// (48 bytes, 4-byte aligned, `<= MAX_PUSH_CONSTANT_BYTES`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialPushConstants {
    pub base_color: [f32; 4],
    pub params: [f32; 4],
    pub albedo_texture: BindlessTextureIndex,
    pub albedo_sampler: BindlessSamplerIndex,
    pub _pad: [u32; 2],
}

impl Default for MaterialPushConstants {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            params: [0.0; 4],
            albedo_texture: BindlessTextureIndex::INVALID,
            albedo_sampler: BindlessSamplerIndex::INVALID,
            _pad: [0; 2],
        }
    }
}

impl MaterialPushConstants {
    pub const SIZE_BYTES: u32 = 48;

    #[inline]
    #[must_use]
    pub const fn from_color(base_color: [f32; 4]) -> Self {
        Self {
            base_color,
            params: [0.0; 4],
            albedo_texture: BindlessTextureIndex::INVALID,
            albedo_sampler: BindlessSamplerIndex::INVALID,
            _pad: [0; 2],
        }
    }

    /// Attaches a bindless albedo texture and sampler to this material's push constants.
    #[inline]
    #[must_use]
    pub const fn with_albedo_texture(
        mut self,
        texture: BindlessTextureIndex,
        sampler: BindlessSamplerIndex,
    ) -> Self {
        self.albedo_texture = texture;
        self.albedo_sampler = sampler;
        self
    }

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 48] {
        let mut out = [0u8; 48];
        for (i, v) in self.base_color.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.params.iter().enumerate() {
            out[16 + i * 4..16 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        out[32..36].copy_from_slice(&self.albedo_texture.raw().to_le_bytes());
        out[36..40].copy_from_slice(&self.albedo_sampler.raw().to_le_bytes());
        out[40..44].copy_from_slice(&self._pad[0].to_le_bytes());
        out[44..48].copy_from_slice(&self._pad[1].to_le_bytes());
        out
    }

    #[must_use]
    pub fn to_push_constants(self) -> PushConstantBytes {
        PushConstantBytes::new(&self.to_le_bytes())
    }
}

/// Canonical per-vertex buffer layout for [`MeshVertex`] bound at `slot`.
#[must_use]
pub fn mesh_vertex_buffer_layout(slot: u32) -> VertexBufferLayoutDesc {
    VertexBufferLayoutDesc {
        slot,
        stride: MeshVertex::STRIDE,
        step_mode: VertexStepMode::Vertex,
        attributes: vec![
            VertexAttributeDesc {
                location: 0,
                format: VertexFormat::Float32x3,
                offset: 0,
            },
            VertexAttributeDesc {
                location: 1,
                format: VertexFormat::Float32x3,
                offset: 12,
            },
            VertexAttributeDesc {
                location: 2,
                format: VertexFormat::Float32x2,
                offset: 24,
            },
            VertexAttributeDesc {
                location: 3,
                format: VertexFormat::Float32x4,
                offset: 32,
            },
        ],
    }
}

/// Canonical per-instance buffer layout for [`InstanceData`] bound at `slot`.
#[must_use]
pub fn instance_buffer_layout(slot: u32) -> VertexBufferLayoutDesc {
    VertexBufferLayoutDesc {
        slot,
        stride: InstanceData::STRIDE,
        step_mode: VertexStepMode::Instance,
        attributes: vec![
            VertexAttributeDesc {
                location: 4,
                format: VertexFormat::Float32x4,
                offset: 0,
            },
            VertexAttributeDesc {
                location: 5,
                format: VertexFormat::Float32x4,
                offset: 16,
            },
            VertexAttributeDesc {
                location: 6,
                format: VertexFormat::Float32x4,
                offset: 32,
            },
            VertexAttributeDesc {
                location: 7,
                format: VertexFormat::Float32x4,
                offset: 48,
            },
            VertexAttributeDesc {
                location: 8,
                format: VertexFormat::Float32x4,
                offset: 64,
            },
        ],
    }
}

/// Standard two-stream layout (`slot 0`: [`MeshVertex`], `slot 1`: [`InstanceData`])
/// expected by `shaders/mesh_unlit.slang`.
#[must_use]
pub fn instanced_mesh_vertex_layouts() -> Vec<VertexBufferLayoutDesc> {
    vec![mesh_vertex_buffer_layout(0), instance_buffer_layout(1)]
}

/// Computes a deterministic 64-bit FNV-1a hash of a vertex buffer layout slice.
///
/// Stable across processes and platforms so [`crate::draw_list::ResolvedMesh::vertex_layout_hash`]
/// and [`crate::material::PipelineRegistry`] agree on the exact layout key.
#[must_use]
pub fn vertex_layout_hash(layouts: &[VertexBufferLayoutDesc]) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;

    #[inline]
    fn mix(mut hash: u64, bytes: &[u8]) -> u64 {
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash
    }

    let mut h = FNV_OFFSET_BASIS;
    h = mix(h, &(layouts.len() as u64).to_le_bytes());
    for layout in layouts {
        h = mix(h, &layout.slot.to_le_bytes());
        h = mix(h, &layout.stride.to_le_bytes());
        let step_tag: u8 = match layout.step_mode {
            VertexStepMode::Vertex => 0,
            VertexStepMode::Instance => 1,
        };
        h = mix(h, &[step_tag]);
        h = mix(h, &(layout.attributes.len() as u64).to_le_bytes());
        for attr in &layout.attributes {
            h = mix(h, &attr.location.to_le_bytes());
            let fmt_tag: u8 = match attr.format {
                VertexFormat::Float32 => 0,
                VertexFormat::Float32x2 => 1,
                VertexFormat::Float32x3 => 2,
                VertexFormat::Float32x4 => 3,
                VertexFormat::Uint32 => 4,
                VertexFormat::Uint32x2 => 5,
                VertexFormat::Uint32x4 => 6,
                VertexFormat::Unorm8x4 => 7,
            };
            h = mix(h, &[fmt_tag]);
            h = mix(h, &attr.offset.to_le_bytes());
        }
    }
    h
}

/// Registry mapping deterministic `vertex_layout_hash` keys to their full
/// `Vec<VertexBufferLayoutDesc>` so [`crate::material::PipelineRegistry`] can build
/// `GraphicsPipelineDesc`s from a mesh's `vertex_layout_hash`.
#[derive(Debug, Default, Clone)]
pub struct VertexLayoutRegistry {
    layouts: HashMap<u64, Vec<VertexBufferLayoutDesc>>,
}

impl VertexLayoutRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `layouts` and returns its deterministic [`vertex_layout_hash`].
    pub fn register(&mut self, layouts: Vec<VertexBufferLayoutDesc>) -> u64 {
        let hash = vertex_layout_hash(&layouts);
        self.layouts.entry(hash).or_insert(layouts);
        hash
    }

    /// Registers the built-in two-stream layout ([`instanced_mesh_vertex_layouts`])
    /// and returns its hash.
    pub fn register_instanced_mesh_default(&mut self) -> u64 {
        self.register(instanced_mesh_vertex_layouts())
    }

    #[must_use]
    pub fn get(&self, hash: u64) -> Option<&[VertexBufferLayoutDesc]> {
        self.layouts.get(&hash).map(Vec::as_slice)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.layouts.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layouts.is_empty()
    }
}

/// Host-visible per-instance vertex buffer (`MemoryLocation::CpuToGpu | BufferUsage::VERTEX`)
/// storing [`InstanceData`] records for instanced draw packets.
#[derive(Debug)]
pub struct InstanceBuffer {
    buffer: BufferId,
    slot: u32,
    capacity: usize,
}

impl InstanceBuffer {
    /// Allocates a host-visible GPU buffer sized for `capacity` [`InstanceData`] records.
    pub fn new(
        engine: &mut GraphicsEngine,
        slot: u32,
        capacity: usize,
        label: Option<String>,
    ) -> RhiResult<Self> {
        let cap = capacity.max(1);
        let size_bytes = (cap as u64) * u64::from(InstanceData::STRIDE);
        let buffer = engine.create_buffer(BufferDesc {
            label,
            size_bytes,
            usage: BufferUsage::VERTEX,
            memory: MemoryLocation::CpuToGpu,
        })?;
        Ok(Self {
            buffer,
            slot,
            capacity: cap,
        })
    }

    /// Uploads `instances` starting at index 0.
    pub fn write(&self, engine: &mut GraphicsEngine, instances: &[InstanceData]) -> RhiResult<()> {
        if instances.len() > self.capacity {
            return Err(RhiError::ApiError {
                backend: engine.active_backend(),
                message: format!(
                    "InstanceBuffer write count ({}) exceeds capacity ({})",
                    instances.len(),
                    self.capacity
                ),
            });
        }
        if instances.is_empty() {
            return Ok(());
        }
        let bytes = pack_instances(instances);
        engine.write_buffer(self.buffer, 0, &bytes)
    }

    #[inline]
    #[must_use]
    pub const fn binding(&self) -> VertexStreamBinding {
        VertexStreamBinding {
            slot: self.slot,
            buffer: self.buffer,
            offset: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn buffer_id(&self) -> BufferId {
        self.buffer
    }

    #[inline]
    #[must_use]
    pub const fn slot(&self) -> u32 {
        self.slot
    }

    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Retires the backing GPU buffer once in-flight frames complete.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        engine.retire_buffer(self.buffer)
    }
}

/// Ring-buffered pool of host-visible [`InstanceBuffer`]s sized to `engine.frames_in_flight()`.
///
/// Prevents CPU-vs-GPU races when uploading per-frame [`InstanceData`] while previous frames
/// are still executing on the GPU, and automatically grows (retiring the old buffer) when
/// instance count exceeds capacity.
#[derive(Debug)]
pub struct FrameInstanceBufferPool {
    buffers: Vec<InstanceBuffer>,
    slot: u32,
    cursor: usize,
    label_prefix: Option<String>,
}

impl FrameInstanceBufferPool {
    /// Allocates one [`InstanceBuffer`] per in-flight frame slot on `engine`.
    pub fn new(
        engine: &mut GraphicsEngine,
        slot: u32,
        initial_capacity: usize,
        label_prefix: Option<&str>,
    ) -> RhiResult<Self> {
        let count = engine.frames_in_flight().max(1);
        let cap = initial_capacity.max(1);
        let mut buffers = Vec::with_capacity(count);
        for i in 0..count {
            let label = label_prefix.map(|p| format!("{p}_slot{i}"));
            match InstanceBuffer::new(engine, slot, cap, label) {
                Ok(buf) => buffers.push(buf),
                Err(err) => {
                    for b in buffers {
                        let _ = b.retire(engine);
                    }
                    return Err(err);
                }
            }
        }
        Ok(Self {
            buffers,
            slot,
            cursor: 0,
            label_prefix: label_prefix.map(ToOwned::to_owned),
        })
    }

    /// Advances to the next ring slot, grows that slot's buffer if `instances.len() > capacity`,
    /// uploads `instances`, and returns the [`VertexStreamBinding`] for this frame.
    pub fn upload_next(
        &mut self,
        engine: &mut GraphicsEngine,
        instances: &[InstanceData],
    ) -> RhiResult<VertexStreamBinding> {
        let idx = self.cursor % self.buffers.len();
        self.cursor = self.cursor.wrapping_add(1);

        if instances.len() > self.buffers[idx].capacity() {
            let new_cap = instances.len().next_power_of_two().max(64);
            let label = self
                .label_prefix
                .as_ref()
                .map(|p| format!("{p}_slot{idx}_cap{new_cap}"));
            let replacement = InstanceBuffer::new(engine, self.slot, new_cap, label)?;
            let old = std::mem::replace(&mut self.buffers[idx], replacement);
            old.retire(engine)?;
        }

        self.buffers[idx].write(engine, instances)?;
        Ok(self.buffers[idx].binding())
    }

    /// Returns the binding of the most recently uploaded slot (or slot 0 before first upload).
    #[inline]
    #[must_use]
    pub fn current_binding(&self) -> VertexStreamBinding {
        let idx = if self.cursor == 0 {
            0
        } else {
            self.cursor.wrapping_sub(1) % self.buffers.len()
        };
        self.buffers[idx].binding()
    }

    /// Retires all backing GPU buffers in the ring.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        for buf in self.buffers {
            buf.retire(engine)?;
        }
        Ok(())
    }
}
