use std::collections::HashMap;

use replicant_rhi::{
    BufferDesc, BufferId, BufferUsage, Device, MemoryLocation, RhiResult, TextureDesc,
    TextureDimension, TextureFormat, TextureId, TextureUsage,
};

/// Default number of unused frames before a pooled transient resource is destroyed.
pub const DEFAULT_TRANSIENT_IDLE_TTL_FRAMES: u64 = 8;

/// Canonical pool lookup key for a transient GPU texture (ignores debug `label`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TransientTextureKey {
    pub width: u32,
    pub height: u32,
    pub depth_or_array_layers: u32,
    pub mip_levels: u32,
    pub format: TextureFormat,
    pub usage: TextureUsage,
    pub dimension: TextureDimension,
}

impl From<&TextureDesc> for TransientTextureKey {
    #[inline]
    fn from(desc: &TextureDesc) -> Self {
        Self {
            width: desc.width,
            height: desc.height,
            depth_or_array_layers: desc.depth_or_array_layers,
            mip_levels: desc.mip_levels,
            format: desc.format,
            usage: desc.usage,
            dimension: desc.dimension,
        }
    }
}

/// Canonical pool lookup key for a transient GPU buffer (ignores debug `label`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TransientBufferKey {
    pub size_bytes: u64,
    pub usage: BufferUsage,
    pub memory: MemoryLocation,
}

impl From<&BufferDesc> for TransientBufferKey {
    #[inline]
    fn from(desc: &BufferDesc) -> Self {
        Self {
            size_bytes: desc.size_bytes,
            usage: desc.usage,
            memory: desc.memory,
        }
    }
}

/// Telemetry counters for [`TransientResourcePool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TransientPoolStats {
    pub texture_hits: u64,
    pub texture_misses: u64,
    pub buffer_hits: u64,
    pub buffer_misses: u64,
    pub pooled_textures: usize,
    pub pooled_buffers: usize,
    pub evicted_textures: u64,
    pub evicted_buffers: u64,
}

struct PooledTexture {
    id: TextureId,
    last_used_frame: u64,
}

struct PooledBuffer {
    id: BufferId,
    last_used_frame: u64,
}

/// Cross-frame pool for `RenderGraph` transient textures and buffers.
///
/// Reuses physical GPU resources (and their stable global bindless descriptor slots)
/// across frames once timeline fences complete, and evicts idle resources after
/// `idle_ttl_frames` so window resizes do not leak VRAM.
pub struct TransientResourcePool {
    idle_ttl_frames: u64,
    free_textures: HashMap<TransientTextureKey, Vec<PooledTexture>>,
    free_buffers: HashMap<TransientBufferKey, Vec<PooledBuffer>>,
    stats: TransientPoolStats,
}

impl Default for TransientResourcePool {
    fn default() -> Self {
        Self::new(DEFAULT_TRANSIENT_IDLE_TTL_FRAMES)
    }
}

impl TransientResourcePool {
    #[must_use]
    pub fn new(idle_ttl_frames: u64) -> Self {
        Self {
            idle_ttl_frames: idle_ttl_frames.max(1),
            free_textures: HashMap::new(),
            free_buffers: HashMap::new(),
            stats: TransientPoolStats::default(),
        }
    }

    #[inline]
    #[must_use]
    pub fn stats(&self) -> TransientPoolStats {
        self.stats
    }

    #[inline]
    #[must_use]
    pub fn idle_ttl_frames(&self) -> u64 {
        self.idle_ttl_frames
    }

    /// Acquires a pooled texture matching `desc`, or allocates a fresh one on `device`.
    pub fn acquire_texture(
        &mut self,
        device: &mut Device,
        desc: TextureDesc,
    ) -> RhiResult<(TransientTextureKey, TextureId)> {
        let key = TransientTextureKey::from(&desc);
        if let Some(bucket) = self.free_textures.get_mut(&key)
            && let Some(entry) = bucket.pop()
        {
            self.stats.texture_hits += 1;
            self.stats.pooled_textures -= 1;
            return Ok((key, entry.id));
        }

        let id = device.create_texture(desc)?;
        self.stats.texture_misses += 1;
        Ok((key, id))
    }

    /// Acquires a pooled buffer matching `desc`, or allocates a fresh one on `device`.
    pub fn acquire_buffer(
        &mut self,
        device: &mut Device,
        desc: BufferDesc,
    ) -> RhiResult<(TransientBufferKey, BufferId)> {
        let key = TransientBufferKey::from(&desc);
        if let Some(bucket) = self.free_buffers.get_mut(&key)
            && let Some(entry) = bucket.pop()
        {
            self.stats.buffer_hits += 1;
            self.stats.pooled_buffers -= 1;
            return Ok((key, entry.id));
        }

        let id = device.create_buffer(desc)?;
        self.stats.buffer_misses += 1;
        Ok((key, id))
    }

    /// Returns a completed frame's texture to the pool for reuse in future frames.
    pub fn return_texture(
        &mut self,
        key: TransientTextureKey,
        id: TextureId,
        completed_frame: u64,
    ) {
        self.free_textures
            .entry(key)
            .or_default()
            .push(PooledTexture {
                id,
                last_used_frame: completed_frame,
            });
        self.stats.pooled_textures += 1;
    }

    /// Returns a completed frame's buffer to the pool for reuse in future frames.
    pub fn return_buffer(
        &mut self,
        key: TransientBufferKey,
        id: BufferId,
        completed_frame: u64,
    ) {
        self.free_buffers
            .entry(key)
            .or_default()
            .push(PooledBuffer {
                id,
                last_used_frame: completed_frame,
            });
        self.stats.pooled_buffers += 1;
    }

    /// Destroys pooled resources that have remained unused for at least `idle_ttl_frames`.
    pub fn evict_stale(&mut self, device: &mut Device, current_frame: u64) -> RhiResult<usize> {
        let mut evicted = 0usize;

        for bucket in self.free_textures.values_mut() {
            let mut i = 0;
            while i < bucket.len() {
                if current_frame.saturating_sub(bucket[i].last_used_frame) >= self.idle_ttl_frames {
                    let entry = bucket.swap_remove(i);
                    self.stats.pooled_textures -= 1;
                    self.stats.evicted_textures += 1;
                    evicted += 1;
                    device.destroy_texture(entry.id)?;
                } else {
                    i += 1;
                }
            }
        }
        self.free_textures.retain(|_, bucket| !bucket.is_empty());

        for bucket in self.free_buffers.values_mut() {
            let mut i = 0;
            while i < bucket.len() {
                if current_frame.saturating_sub(bucket[i].last_used_frame) >= self.idle_ttl_frames {
                    let entry = bucket.swap_remove(i);
                    self.stats.pooled_buffers -= 1;
                    self.stats.evicted_buffers += 1;
                    evicted += 1;
                    device.destroy_buffer(entry.id)?;
                } else {
                    i += 1;
                }
            }
        }
        self.free_buffers.retain(|_, bucket| !bucket.is_empty());

        Ok(evicted)
    }

    /// Destroys all currently pooled resources on `device`.
    pub fn clear(&mut self, device: &mut Device) -> RhiResult<()> {
        for (_, bucket) in self.free_textures.drain() {
            for entry in bucket {
                self.stats.pooled_textures -= 1;
                device.destroy_texture(entry.id)?;
            }
        }
        for (_, bucket) in self.free_buffers.drain() {
            for entry in bucket {
                self.stats.pooled_buffers -= 1;
                device.destroy_buffer(entry.id)?;
            }
        }
        Ok(())
    }
}
