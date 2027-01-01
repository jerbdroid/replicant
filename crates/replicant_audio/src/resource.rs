//! Protocol 1: Real-time-safe audio resource ownership, pinning, and deferred reclamation.
//!
//! Invariants:
//! 1. All resident PCM allocations (`Box<[f32]>`) are owned exclusively by the main-thread
//!    [`AudioResourceTable`] and have stable heap addresses that never move while published.
//! 2. Before any `PlayClip` command referencing a resource is enqueued, the main thread pins
//!    the slot (`pending_refs += 1`). Enqueue failure rolls back the pin immediately.
//! 3. The RT thread reads immutable [`PublishedPcmDescriptor`]s through [`ResourceReader`]
//!    using `Acquire` ordering against `published_generation`. It never clones, decrements,
//!    or drops `Arc`s or heap buffers.
//! 4. A slot cannot be reclaimed or overwritten while `pending_refs + active_refs > 0`.

use std::cell::UnsafeCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::types::{AudioError, AudioResourceHandle};

/// Immutable, interleaved `f32` PCM buffer with a stable heap address.
#[derive(Debug)]
pub struct PcmBuffer {
    samples: Box<[f32]>,
    channels: u16,
    sample_rate: u32,
}

impl PcmBuffer {
    /// Creates a new `PcmBuffer`. Returns an error if `channels == 0`, `sample_rate == 0`,
    /// or `samples.len()` is not a multiple of `channels`.
    pub fn new(samples: Box<[f32]>, channels: u16, sample_rate: u32) -> Result<Self, AudioError> {
        if channels == 0 || sample_rate == 0 {
            return Err(AudioError::InvalidParameters(
                "channels and sample_rate must be non-zero",
            ));
        }
        if !samples.len().is_multiple_of(channels as usize) {
            return Err(AudioError::InvalidParameters(
                "sample count must be a multiple of channels",
            ));
        }
        Ok(Self {
            samples,
            channels,
            sample_rate,
        })
    }

    #[inline]
    #[must_use]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    #[inline]
    #[must_use]
    pub fn channels(&self) -> u16 {
        self.channels
    }

    #[inline]
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[inline]
    #[must_use]
    pub fn frame_count(&self) -> u64 {
        (self.samples.len() / self.channels as usize) as u64
    }

    #[inline]
    #[must_use]
    pub fn byte_len(&self) -> usize {
        std::mem::size_of_val(self.samples.as_ref())
    }
}

/// Lifecycle state of a slot inside [`AudioResourceTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceState {
    Empty,
    Loading,
    Published,
    RetirePending,
    Reclaimable,
}

/// Main-thread-only ownership metadata for a resource slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceSlotMetadata {
    pub generation: u32,
    pub pending_refs: u32,
    pub active_refs: u32,
    pub state: ResourceState,
    pub byte_len: usize,
    pub last_used_tick: u64,
}

impl ResourceSlotMetadata {
    const fn empty() -> Self {
        Self {
            generation: 0,
            pending_refs: 0,
            active_refs: 0,
            state: ResourceState::Empty,
            byte_len: 0,
            last_used_tick: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn total_refs(&self) -> u32 {
        self.pending_refs + self.active_refs
    }
}

/// Immutable descriptor published to the RT thread via Release/Acquire ordering.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct PublishedPcmDescriptor {
    pub generation: u32,
    pub data_ptr: *const f32,
    pub sample_len: usize,
    pub frame_count: u64,
    pub channels: u16,
    pub sample_rate: u32,
}

impl PublishedPcmDescriptor {
    const EMPTY: Self = Self {
        generation: 0,
        data_ptr: std::ptr::null(),
        sample_len: 0,
        frame_count: 0,
        channels: 0,
        sample_rate: 0,
    };
}

// SAFETY: The pointed-to `Box<[f32]>` is strictly immutable while published and guaranteed
// to outlive every RT reader via Protocol 1 pinning/reclamation invariants.
unsafe impl Send for PublishedPcmDescriptor {}
unsafe impl Sync for PublishedPcmDescriptor {}

struct SharedResourceSlot {
    /// Published generation (`0` = unpublished). Written with `Release` after `descriptor`
    /// is initialized, read with `Acquire` by RT before dereferencing `descriptor`.
    published_generation: AtomicU32,
    descriptor: UnsafeCell<PublishedPcmDescriptor>,
}

// SAFETY: Only the single main thread writes `descriptor`, and only when `total_refs == 0`
// and `published_generation == 0` (or no RT reader holds a handle to the slot). RT readers
// only read `descriptor` after observing a matching `published_generation` with `Acquire`.
unsafe impl Send for SharedResourceSlot {}
unsafe impl Sync for SharedResourceSlot {}

impl SharedResourceSlot {
    fn new() -> Self {
        Self {
            published_generation: AtomicU32::new(0),
            descriptor: UnsafeCell::new(PublishedPcmDescriptor::EMPTY),
        }
    }
}

/// Read-only view into a published PCM buffer held temporarily during RT callback processing.
#[derive(Debug, Clone, Copy)]
pub struct RtPcmView<'a> {
    pub samples: &'a [f32],
    pub frame_count: u64,
    pub channels: u16,
    pub sample_rate: u32,
}

/// Real-time-safe read-only handle to the published resource descriptor table.
#[derive(Clone)]
pub struct ResourceReader {
    slots: Arc<Box<[SharedResourceSlot]>>,
}

impl ResourceReader {
    /// Resolves a pinned [`AudioResourceHandle`] to an immutable [`RtPcmView`].
    ///
    /// # Safety contract
    /// The caller must only invoke this for a handle that was pinned on the main thread
    /// before command publication and has not yet been retired back to the main thread.
    #[inline]
    #[must_use]
    pub fn get(&self, handle: AudioResourceHandle) -> Option<RtPcmView<'_>> {
        if !handle.is_valid() {
            return None;
        }
        let slot = self.slots.get(handle.slot as usize)?;
        let pub_gen = slot.published_generation.load(Ordering::Acquire);
        if pub_gen == 0 || pub_gen != handle.generation {
            return None;
        }
        // SAFETY: `published_generation == handle.generation` observed with `Acquire` proves
        // the main thread finished writing `descriptor` before publication, and Protocol 1
        // guarantees the backing `Box<[f32]>` will not be dropped or overwritten while pinned.
        let desc = unsafe { *slot.descriptor.get() };
        if desc.generation != handle.generation || desc.data_ptr.is_null() {
            return None;
        }
        // SAFETY: `desc.data_ptr` points to `desc.sample_len` immutable `f32` samples owned
        // by the main-thread `AudioResourceTable` for the full duration of the pin.
        let samples = unsafe { std::slice::from_raw_parts(desc.data_ptr, desc.sample_len) };
        Some(RtPcmView {
            samples,
            frame_count: desc.frame_count,
            channels: desc.channels,
            sample_rate: desc.sample_rate,
        })
    }
}

/// Main-thread-owned resource table implementing Protocol 1.
pub struct AudioResourceTable {
    shared: Arc<Box<[SharedResourceSlot]>>,
    meta: Vec<ResourceSlotMetadata>,
    buffers: Vec<Option<PcmBuffer>>,
    memory_budget_bytes: usize,
    resident_bytes: usize,
    tick_counter: u64,
}

impl AudioResourceTable {
    /// Creates a new preallocated resource table and its paired RT [`ResourceReader`].
    #[must_use]
    pub fn new(max_slots: usize, memory_budget_bytes: usize) -> (Self, ResourceReader) {
        let mut shared_vec = Vec::with_capacity(max_slots);
        let mut meta = Vec::with_capacity(max_slots);
        let mut buffers = Vec::with_capacity(max_slots);
        for _ in 0..max_slots {
            shared_vec.push(SharedResourceSlot::new());
            meta.push(ResourceSlotMetadata::empty());
            buffers.push(None);
        }
        let shared = Arc::new(shared_vec.into_boxed_slice());
        let reader = ResourceReader {
            slots: Arc::clone(&shared),
        };
        let table = Self {
            shared,
            meta,
            buffers,
            memory_budget_bytes,
            resident_bytes: 0,
            tick_counter: 0,
        };
        (table, reader)
    }

    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.meta.len()
    }

    #[inline]
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    #[inline]
    #[must_use]
    pub fn memory_budget_bytes(&self) -> usize {
        self.memory_budget_bytes
    }

    /// Returns total bytes currently pinned by pending or active voices.
    #[must_use]
    pub fn active_referenced_bytes(&self) -> usize {
        self.meta
            .iter()
            .filter(|m| m.total_refs() > 0)
            .map(|m| m.byte_len)
            .sum()
    }

    /// Returns metadata for `handle` if the generation matches.
    #[inline]
    #[must_use]
    pub fn metadata(&self, handle: AudioResourceHandle) -> Option<ResourceSlotMetadata> {
        let m = self.meta.get(handle.slot as usize)?;
        if m.generation == handle.generation && handle.is_valid() {
            Some(*m)
        } else {
            None
        }
    }

    /// Publishes an immutable [`PcmBuffer`] into a free/reclaimable slot.
    ///
    /// If the table is full or over budget, evicts unreferenced (`total_refs == 0`) LRU
    /// slots first. Never evicts an actively referenced slot.
    pub fn publish(&mut self, buffer: PcmBuffer) -> Result<AudioResourceHandle, AudioError> {
        let bytes = buffer.byte_len();
        if bytes > self.memory_budget_bytes {
            return Err(AudioError::MemoryBudgetExceeded {
                requested: bytes,
                budget: self.memory_budget_bytes,
            });
        }

        // First reclaim any slots already marked Reclaimable.
        self.reclaim_all_ready();

        // Ensure memory budget by evicting unreferenced LRU slots if needed.
        while self.resident_bytes.saturating_add(bytes) > self.memory_budget_bytes {
            if !self.evict_one_lru_unreferenced() {
                return Err(AudioError::MemoryBudgetExceeded {
                    requested: bytes,
                    budget: self.memory_budget_bytes,
                });
            }
        }

        // Find an Empty or Reclaimable slot; if none, evict one unreferenced LRU slot.
        let slot_idx = match self.find_free_slot() {
            Some(idx) => idx,
            None => {
                if !self.evict_one_lru_unreferenced() {
                    return Err(AudioError::ResourceSlotExhausted);
                }
                self.find_free_slot()
                    .ok_or(AudioError::ResourceSlotExhausted)?
            }
        };

        // Reclaim any residual buffer in that slot (guaranteed total_refs == 0).
        self.reclaim_slot_unchecked(slot_idx);

        self.tick_counter = self.tick_counter.wrapping_add(1);
        let next_gen = next_nonzero_generation(self.meta[slot_idx].generation);

        let desc = PublishedPcmDescriptor {
            generation: next_gen,
            data_ptr: buffer.samples().as_ptr(),
            sample_len: buffer.samples().len(),
            frame_count: buffer.frame_count(),
            channels: buffer.channels(),
            sample_rate: buffer.sample_rate(),
        };

        self.buffers[slot_idx] = Some(buffer);
        self.resident_bytes = self.resident_bytes.saturating_add(bytes);
        self.meta[slot_idx] = ResourceSlotMetadata {
            generation: next_gen,
            pending_refs: 0,
            active_refs: 0,
            state: ResourceState::Published,
            byte_len: bytes,
            last_used_tick: self.tick_counter,
        };

        // SAFETY: `total_refs == 0` and `published_generation == 0`, so no RT reader can access
        // this slot while we write `descriptor`.
        unsafe {
            *self.shared[slot_idx].descriptor.get() = desc;
        }
        self.shared[slot_idx]
            .published_generation
            .store(next_gen, Ordering::Release);

        Ok(AudioResourceHandle::new(slot_idx as u32, next_gen))
    }

    /// Pins a published resource before enqueuing a `PlayClip` command (`pending_refs += 1`).
    pub fn pin_for_play(&mut self, handle: AudioResourceHandle) -> Result<(), AudioError> {
        let Some(m) = self.meta.get_mut(handle.slot as usize) else {
            return Err(AudioError::InvalidResource(handle));
        };
        if !handle.is_valid()
            || m.generation != handle.generation
            || m.state != ResourceState::Published
        {
            return Err(AudioError::InvalidResource(handle));
        }
        self.tick_counter = self.tick_counter.wrapping_add(1);
        m.pending_refs = m.pending_refs.saturating_add(1);
        m.last_used_tick = self.tick_counter;
        Ok(())
    }

    /// Rolls back a pending pin when enqueuing failed or the RT mixer rejected the play request.
    pub fn unpin_pending(&mut self, handle: AudioResourceHandle) {
        if let Some(m) = self.meta.get_mut(handle.slot as usize)
            && m.generation == handle.generation
            && m.pending_refs > 0
        {
            m.pending_refs -= 1;
            self.maybe_finalize_retirement(handle.slot as usize);
        }
    }

    /// Moves a pin from `pending_refs` to `active_refs` when `RequestResolved` is received.
    pub fn promote_pin_to_active(&mut self, handle: AudioResourceHandle) {
        if let Some(m) = self.meta.get_mut(handle.slot as usize)
            && m.generation == handle.generation
            && m.pending_refs > 0
        {
            m.pending_refs -= 1;
            m.active_refs = m.active_refs.saturating_add(1);
        }
    }

    /// Releases an active pin when `VoiceRetired` is received from the RT mixer.
    pub fn release_active(&mut self, handle: AudioResourceHandle) {
        if let Some(m) = self.meta.get_mut(handle.slot as usize)
            && m.generation == handle.generation
            && m.active_refs > 0
        {
            m.active_refs -= 1;
            self.maybe_finalize_retirement(handle.slot as usize);
        }
    }

    /// Marks a published resource for retirement (e.g., on unload or hot-reload).
    ///
    /// Rejects all future `pin_for_play` calls immediately. If `pending_refs + active_refs == 0`,
    /// the backing memory is reclaimed immediately; otherwise it is reclaimed automatically
    /// once the last reference is released.
    pub fn retire(&mut self, handle: AudioResourceHandle) -> bool {
        let Some(m) = self.meta.get_mut(handle.slot as usize) else {
            return false;
        };
        if !handle.is_valid() || m.generation != handle.generation {
            return false;
        }
        if m.state == ResourceState::Published {
            m.state = ResourceState::RetirePending;
            self.maybe_finalize_retirement(handle.slot as usize);
            return true;
        }
        false
    }

    /// Reclaims all slots currently in [`ResourceState::Reclaimable`].
    pub fn reclaim_all_ready(&mut self) -> usize {
        let mut count = 0;
        for idx in 0..self.meta.len() {
            if self.meta[idx].state == ResourceState::Reclaimable {
                self.reclaim_slot_unchecked(idx);
                count += 1;
            }
        }
        count
    }

    fn maybe_finalize_retirement(&mut self, slot_idx: usize) {
        let m = &mut self.meta[slot_idx];
        if m.state == ResourceState::RetirePending && m.total_refs() == 0 {
            m.state = ResourceState::Reclaimable;
            self.reclaim_slot_unchecked(slot_idx);
        }
    }

    fn reclaim_slot_unchecked(&mut self, slot_idx: usize) {
        debug_assert_eq!(self.meta[slot_idx].total_refs(), 0);
        self.shared[slot_idx]
            .published_generation
            .store(0, Ordering::Release);
        // SAFETY: `total_refs == 0` guarantees no RT voice or queued command references this slot.
        unsafe {
            *self.shared[slot_idx].descriptor.get() = PublishedPcmDescriptor::EMPTY;
        }
        if let Some(buf) = self.buffers[slot_idx].take() {
            self.resident_bytes = self.resident_bytes.saturating_sub(buf.byte_len());
        }
        self.meta[slot_idx].byte_len = 0;
        self.meta[slot_idx].state = ResourceState::Empty;
    }

    fn find_free_slot(&self) -> Option<usize> {
        self.meta
            .iter()
            .position(|m| matches!(m.state, ResourceState::Empty | ResourceState::Reclaimable))
    }

    fn evict_one_lru_unreferenced(&mut self) -> bool {
        let victim = self
            .meta
            .iter()
            .enumerate()
            .filter(|(_, m)| m.state == ResourceState::Published && m.total_refs() == 0)
            .min_by_key(|(_, m)| m.last_used_tick)
            .map(|(idx, _)| idx);

        if let Some(idx) = victim {
            self.meta[idx].state = ResourceState::Reclaimable;
            self.reclaim_slot_unchecked(idx);
            true
        } else {
            false
        }
    }
}

#[inline]
const fn next_nonzero_generation(current: u32) -> u32 {
    let next = current.wrapping_add(1);
    if next == 0 { 1 } else { next }
}
