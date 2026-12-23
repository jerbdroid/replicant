//! Per-frame-in-flight ring-buffered `CpuToGpu` storage buffer backed by the
//! global bindless `g_buffers[]` heap.
//!
//! Shared by [`crate::ScreenQuadRenderer`] and [`crate::DebugLineRenderer`] so
//! CPU uploads never race with an in-flight GPU frame and dynamically grow on
//! demand while retiring replaced buffers safely.

use replicant_rhi::{
    BindlessStorageBufferIndex, BufferDesc, BufferId, BufferUsage, MemoryLocation, RhiResult,
};

use crate::GraphicsEngine;

#[derive(Debug)]
struct RingSlot {
    buffer: BufferId,
    bindless: BindlessStorageBufferIndex,
    capacity_bytes: usize,
}

/// Ring-buffered `CpuToGpu` storage buffer with one slot per `frames_in_flight`.
pub struct RingStorageBuffer {
    label_prefix: String,
    slots: Vec<RingSlot>,
    cursor: usize,
}

fn allocate_slot(
    engine: &mut GraphicsEngine,
    capacity_bytes: usize,
    label_prefix: &str,
    slot_idx: usize,
) -> RhiResult<RingSlot> {
    let cap = capacity_bytes.max(16);
    let buffer = engine.create_buffer(BufferDesc {
        label: Some(format!("{label_prefix}_slot{slot_idx}")),
        size_bytes: cap as u64,
        usage: BufferUsage::STORAGE,
        memory: MemoryLocation::CpuToGpu,
    })?;
    let bindless = engine
        .buffer_storage_index(buffer)?
        .unwrap_or(BindlessStorageBufferIndex::INVALID);
    Ok(RingSlot {
        buffer,
        bindless,
        capacity_bytes: cap,
    })
}

impl RingStorageBuffer {
    /// Allocates one `CpuToGpu` storage buffer per `engine.frames_in_flight()` slot.
    pub fn new(
        engine: &mut GraphicsEngine,
        initial_capacity_bytes: usize,
        label_prefix: impl Into<String>,
    ) -> RhiResult<Self> {
        let label_prefix = label_prefix.into();
        let slot_count = engine.frames_in_flight().max(1);
        let mut slots = Vec::with_capacity(slot_count);
        for i in 0..slot_count {
            slots.push(allocate_slot(engine, initial_capacity_bytes, &label_prefix, i)?);
        }
        Ok(Self {
            label_prefix,
            slots,
            cursor: 0,
        })
    }

    /// Advances to the next ring slot, grows that slot's backing buffer if `data.len()`
    /// exceeds its capacity (retiring the replaced buffer), writes `data` at offset 0,
    /// and returns the slot's bindless storage-buffer index.
    pub fn write_next(
        &mut self,
        engine: &mut GraphicsEngine,
        data: &[u8],
    ) -> RhiResult<BindlessStorageBufferIndex> {
        let slot_idx = self.cursor % self.slots.len();
        self.cursor = self.cursor.wrapping_add(1);

        if data.len() > self.slots[slot_idx].capacity_bytes {
            let new_cap = data
                .len()
                .next_power_of_two()
                .max(self.slots[slot_idx].capacity_bytes * 2);
            let new_slot = allocate_slot(engine, new_cap, &self.label_prefix, slot_idx)?;
            let old = std::mem::replace(&mut self.slots[slot_idx], new_slot);
            engine.retire_buffer(old.buffer)?;
        }

        let slot = &self.slots[slot_idx];
        if !data.is_empty() {
            engine.write_buffer(slot.buffer, 0, data)?;
        }
        Ok(slot.bindless)
    }

    /// Number of ring slots (matches `frames_in_flight`).
    #[inline]
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Retires all GPU buffers owned by this ring.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        for slot in self.slots {
            engine.retire_buffer(slot.buffer)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GraphicsConfig;

    #[test]
    fn ring_storage_buffer_grows_wraps_and_retires_cleanly() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "ring_storage_buffer_test".to_string(),
            enable_validation: false,
            frames_in_flight: 2,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let mut ring =
            RingStorageBuffer::new(&mut engine, 64, "test_ring").expect("create ring");
        assert_eq!(ring.slot_count(), 2);

        let b0 = ring.write_next(&mut engine, &[1u8; 32]).unwrap();
        let b1 = ring.write_next(&mut engine, &[2u8; 32]).unwrap();
        assert_ne!(b0, b1);

        // Exceed initial capacity on slot 0 -> triggers growth + retire of old buffer.
        let b0_grown = ring.write_next(&mut engine, &[3u8; 512]).unwrap();
        assert_ne!(b0_grown, BindlessStorageBufferIndex::INVALID);
        assert!(ring.slots[0].capacity_bytes >= 512);

        ring.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }
}
