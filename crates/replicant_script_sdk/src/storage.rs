//! Internal dense sparse-set storage primitives for [`crate::ScriptWorld`].
//!
//! Maps opaque [`ScriptEntity`] handles (both host IDs and high-bit temporary guest handles)
//! to compact recycled [`EntitySlot`] indices, enabling O(1) contiguous-memory component joins
//! and allocation-free dirty transform tracking.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::AtomicBool;

use crate::types::{ScriptEntity, ScriptTransform};

/// Sentinel value in sparse arrays indicating that a slot has no entry in the dense table.
pub(crate) const SPARSE_NONE: u32 = u32::MAX;

/// Compact, recycled internal index for an active [`ScriptEntity`] inside [`crate::ScriptWorld`].
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EntitySlot(pub(crate) u32);

impl EntitySlot {
    #[inline]
    #[must_use]
    pub(crate) const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Fast non-cryptographic hasher tailored for `u64` [`ScriptEntity`] keys (zero extra crate deps).
#[derive(Default, Clone, Copy)]
struct EntityHasher {
    hash: u64,
}

impl Hasher for EntityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        for &b in bytes {
            self.hash = (self.hash.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(K);
    }
}

#[derive(Default, Clone, Copy)]
struct BuildEntityHasher;

impl BuildHasher for BuildEntityHasher {
    type Hasher = EntityHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        EntityHasher::default()
    }
}

/// Maps arbitrary [`ScriptEntity`] handles (including high-bit temporary guest handles)
/// to compact, recycled [`EntitySlot`] indices.
#[derive(Default)]
pub(crate) struct EntityTable {
    entity_to_slot: HashMap<ScriptEntity, EntitySlot, BuildEntityHasher>,
    slot_to_entity: Vec<ScriptEntity>,
    free_slots: Vec<EntitySlot>,
}

impl EntityTable {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Looks up the active [`EntitySlot`] for `entity`, if allocated.
    #[inline]
    #[must_use]
    pub(crate) fn slot_of(&self, entity: ScriptEntity) -> Option<EntitySlot> {
        self.entity_to_slot.get(&entity).copied()
    }

    /// Returns the existing [`EntitySlot`] for `entity`, or allocates a recycled/fresh slot.
    #[inline]
    pub(crate) fn get_or_alloc(&mut self, entity: ScriptEntity) -> EntitySlot {
        if let Some(&slot) = self.entity_to_slot.get(&entity) {
            return slot;
        }
        let slot = if let Some(reused) = self.free_slots.pop() {
            self.slot_to_entity[reused.index()] = entity;
            reused
        } else {
            let idx = u32::try_from(self.slot_to_entity.len())
                .expect("ScriptWorld entity slot capacity exceeded u32::MAX");
            self.slot_to_entity.push(entity);
            EntitySlot(idx)
        };
        self.entity_to_slot.insert(entity, slot);
        slot
    }

    /// Releases the slot associated with `entity` back to the free list.
    #[inline]
    pub(crate) fn free(&mut self, entity: ScriptEntity) -> Option<EntitySlot> {
        let slot = self.entity_to_slot.remove(&entity)?;
        self.slot_to_entity[slot.index()] = ScriptEntity::INVALID;
        self.free_slots.push(slot);
        Some(slot)
    }

    /// Returns the raw slot-to-entity table (`ScriptEntity::INVALID` for free slots).
    #[inline]
    #[must_use]
    pub(crate) fn slot_to_entity(&self) -> &[ScriptEntity] {
        &self.slot_to_entity
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.entity_to_slot.len()
    }
}

/// Packed sparse-set mapping [`EntitySlot`] -> `T` with O(1) lookup, insert, and swap-remove.
pub(crate) struct SparseSet<T> {
    sparse: Vec<u32>,
    dense_slots: Vec<EntitySlot>,
    dense_entities: Vec<ScriptEntity>,
    dense_values: Vec<T>,
}

impl<T> Default for SparseSet<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> SparseSet<T> {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            sparse: Vec::new(),
            dense_slots: Vec::new(),
            dense_entities: Vec::new(),
            dense_values: Vec::new(),
        }
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.dense_values.len()
    }

    /// Returns the dense array index for `slot`, if present.
    #[inline]
    #[must_use]
    pub(crate) fn dense_index(&self, slot: EntitySlot) -> Option<usize> {
        let dense = *self.sparse.get(slot.index())?;
        if dense == SPARSE_NONE {
            None
        } else {
            Some(dense as usize)
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn get(&self, slot: EntitySlot) -> Option<&T> {
        let idx = self.dense_index(slot)?;
        self.dense_values.get(idx)
    }

    #[inline]
    #[must_use]
    pub(crate) fn get_mut(&mut self, slot: EntitySlot) -> Option<&mut T> {
        let idx = self.dense_index(slot)?;
        self.dense_values.get_mut(idx)
    }

    /// Inserts or replaces `value` for `(slot, entity)`.
    ///
    /// Returns `(dense_idx, previous_value)`.
    pub(crate) fn insert(
        &mut self,
        slot: EntitySlot,
        entity: ScriptEntity,
        value: T,
    ) -> (usize, Option<T>) {
        let slot_idx = slot.index();
        if slot_idx >= self.sparse.len() {
            self.sparse.resize(slot_idx + 1, SPARSE_NONE);
        }

        let existing = self.sparse[slot_idx];
        if existing != SPARSE_NONE {
            let dense_idx = existing as usize;
            self.dense_entities[dense_idx] = entity;
            let prev = std::mem::replace(&mut self.dense_values[dense_idx], value);
            return (dense_idx, Some(prev));
        }

        let dense_idx = self.dense_values.len();
        let dense_u32 =
            u32::try_from(dense_idx).expect("SparseSet capacity exceeded u32::MAX - 1");
        debug_assert!(dense_u32 != SPARSE_NONE);

        self.sparse[slot_idx] = dense_u32;
        self.dense_slots.push(slot);
        self.dense_entities.push(entity);
        self.dense_values.push(value);
        (dense_idx, None)
    }

    /// Removes `slot` via O(1) swap-remove.
    ///
    /// Returns `(removed_dense_idx, removed_value)` so parallel dense arrays (such as
    /// `TransformStorage::dense_dirty`) can mirror the exact same `swap_remove(removed_dense_idx)`.
    pub(crate) fn remove(&mut self, slot: EntitySlot) -> Option<(usize, T)> {
        let slot_idx = slot.index();
        let existing = *self.sparse.get(slot_idx)?;
        if existing == SPARSE_NONE {
            return None;
        }

        let dense_idx = existing as usize;
        self.sparse[slot_idx] = SPARSE_NONE;

        let last_idx = self.dense_values.len() - 1;
        self.dense_slots.swap_remove(dense_idx);
        self.dense_entities.swap_remove(dense_idx);
        let removed = self.dense_values.swap_remove(dense_idx);

        if dense_idx < last_idx {
            let moved_slot = self.dense_slots[dense_idx];
            self.sparse[moved_slot.index()] = dense_idx as u32;
        }

        Some((dense_idx, removed))
    }

    #[inline]
    #[must_use]
    pub(crate) fn slots(&self) -> &[EntitySlot] {
        &self.dense_slots
    }

    #[inline]
    #[must_use]
    pub(crate) fn sparse(&self) -> &[u32] {
        &self.sparse
    }

    #[inline]
    #[must_use]
    pub(crate) fn values(&self) -> &[T] {
        &self.dense_values
    }

    #[inline]
    #[must_use]
    pub(crate) fn raw_parts_mut(&mut self) -> (&[u32], &[EntitySlot], *mut T) {
        (&self.sparse, &self.dense_slots, self.dense_values.as_mut_ptr())
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (ScriptEntity, &T)> {
        self.dense_entities
            .iter()
            .copied()
            .zip(self.dense_values.iter())
    }

    #[inline]
    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = (ScriptEntity, &mut T)> {
        self.dense_entities
            .iter()
            .copied()
            .zip(self.dense_values.iter_mut())
    }
}

/// Dense sparse-set storage for [`ScriptTransform`] with lockstep per-element dirty flags
/// and an O(1) `any_dirty` fast-path for Sync-Out.
pub(crate) struct TransformStorage {
    inner: SparseSet<ScriptTransform>,
    dense_dirty: Vec<bool>,
    any_dirty: AtomicBool,
}

impl Default for TransformStorage {
    fn default() -> Self {
        Self::new()
    }
}

impl TransformStorage {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            inner: SparseSet::new(),
            dense_dirty: Vec::new(),
            any_dirty: AtomicBool::new(false),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn slots(&self) -> &[EntitySlot] {
        self.inner.slots()
    }

    #[inline]
    #[must_use]
    pub(crate) fn sparse(&self) -> &[u32] {
        self.inner.sparse()
    }

    #[inline]
    #[must_use]
    pub(crate) fn values(&self) -> &[ScriptTransform] {
        self.inner.values()
    }

    #[inline]
    #[must_use]
    pub(crate) fn raw_parts_mut(
        &mut self,
    ) -> (&[u32], &[EntitySlot], *mut ScriptTransform, *mut bool, &AtomicBool) {
        let (sparse, slots, values_ptr) = self.inner.raw_parts_mut();
        (
            sparse,
            slots,
            values_ptr,
            self.dense_dirty.as_mut_ptr(),
            &self.any_dirty,
        )
    }

    #[inline]
    #[must_use]
    pub(crate) fn get(&self, slot: EntitySlot) -> Option<&ScriptTransform> {
        self.inner.get(slot)
    }

    /// Inserts or updates a transform synced from the host (clears its dirty flag).
    pub(crate) fn insert_clean(
        &mut self,
        slot: EntitySlot,
        entity: ScriptEntity,
        transform: ScriptTransform,
    ) {
        let (idx, prev) = self.inner.insert(slot, entity, transform);
        if prev.is_none() {
            self.dense_dirty.push(false);
        } else {
            self.dense_dirty[idx] = false;
        }
    }

    /// Inserts or updates a transform mutated by a script (marks it dirty for Sync-Out).
    pub(crate) fn insert_dirty(
        &mut self,
        slot: EntitySlot,
        entity: ScriptEntity,
        transform: ScriptTransform,
    ) {
        let (idx, prev) = self.inner.insert(slot, entity, transform);
        if prev.is_none() {
            self.dense_dirty.push(true);
        } else {
            self.dense_dirty[idx] = true;
        }
        *self.any_dirty.get_mut() = true;
    }

    /// Removes `slot`'s transform and keeps `dense_dirty` in 1:1 lockstep via swap-remove.
    pub(crate) fn remove(&mut self, slot: EntitySlot) -> Option<ScriptTransform> {
        let (removed_idx, tf) = self.inner.remove(slot)?;
        self.dense_dirty.swap_remove(removed_idx);
        Some(tf)
    }

    /// Drains all transforms marked dirty since the last call and resets dirty flags.
    pub(crate) fn drain_dirty(&mut self) -> Vec<(ScriptEntity, ScriptTransform)> {
        if !*self.any_dirty.get_mut() {
            return Vec::new();
        }
        *self.any_dirty.get_mut() = false;

        let entities = &self.inner.dense_entities;
        let values = &self.inner.dense_values;
        let mut out = Vec::new();

        for (idx, dirty) in self.dense_dirty.iter_mut().enumerate() {
            if *dirty {
                *dirty = false;
                out.push((entities[idx], values[idx]));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entity_table_allocates_reuses_slots_and_handles_high_bit_temp_ids() {
        let mut table = EntityTable::new();
        let e1 = ScriptEntity(1);
        let e2 = ScriptEntity(2);
        let temp = ScriptEntity((1u64 << 63) | 1);

        let s1 = table.get_or_alloc(e1);
        let s2 = table.get_or_alloc(e2);
        let st = table.get_or_alloc(temp);

        assert_eq!(s1, EntitySlot(0));
        assert_eq!(s2, EntitySlot(1));
        assert_eq!(st, EntitySlot(2));
        assert_eq!(table.len(), 3);
        assert_eq!(table.slot_of(temp), Some(EntitySlot(2)));

        // Free middle slot and verify reuse on next allocation.
        assert_eq!(table.free(e2), Some(EntitySlot(1)));
        assert_eq!(table.slot_of(e2), None);
        assert_eq!(table.len(), 2);

        let e3 = ScriptEntity(999_999);
        let s3 = table.get_or_alloc(e3);
        assert_eq!(s3, EntitySlot(1));
        assert_eq!(table.len(), 3);
    }

    #[test]
    fn sparse_set_insert_overwrite_and_swap_remove_maintain_indices() {
        let mut table = EntityTable::new();
        let mut set = SparseSet::new();

        let e1 = ScriptEntity(10);
        let e2 = ScriptEntity(20);
        let e3 = ScriptEntity(30);
        let s1 = table.get_or_alloc(e1);
        let s2 = table.get_or_alloc(e2);
        let s3 = table.get_or_alloc(e3);

        assert_eq!(set.insert(s1, e1, "a"), (0, None));
        assert_eq!(set.insert(s2, e2, "b"), (1, None));
        assert_eq!(set.insert(s3, e3, "c"), (2, None));
        assert_eq!(set.len(), 3);

        // Overwrite existing entry in place.
        assert_eq!(set.insert(s2, e2, "b2"), (1, Some("b")));
        assert_eq!(set.get(s2), Some(&"b2"));
        assert_eq!(set.len(), 3);

        // Swap-remove first entry; e3 should move into dense index 0.
        assert_eq!(set.remove(s1), Some((0, "a")));
        assert_eq!(set.get(s1), None);
        assert_eq!(set.get(s3), Some(&"c"));
        assert_eq!(set.dense_index(s3), Some(0));
        assert_eq!(set.get(s2), Some(&"b2"));
        assert_eq!(set.len(), 2);

        // Removing again is a no-op.
        assert_eq!(set.remove(s1), None);
    }

    #[test]
    fn transform_storage_tracks_dirty_flags_across_swap_removes() {
        let mut table = EntityTable::new();
        let mut storage = TransformStorage::new();

        let e1 = ScriptEntity(1);
        let e2 = ScriptEntity(2);
        let e3 = ScriptEntity(3);
        let s1 = table.get_or_alloc(e1);
        let s2 = table.get_or_alloc(e2);
        let s3 = table.get_or_alloc(e3);

        storage.insert_clean(s1, e1, ScriptTransform::from_xyz(1.0, 0.0, 0.0));
        storage.insert_clean(s2, e2, ScriptTransform::from_xyz(2.0, 0.0, 0.0));
        storage.insert_dirty(s3, e3, ScriptTransform::from_xyz(3.0, 0.0, 0.0));

        // Removing e1 swaps e3 (which is dirty!) into dense index 0.
        assert!(storage.remove(s1).is_some());

        let dirty = storage.drain_dirty();
        assert_eq!(dirty, vec![(e3, ScriptTransform::from_xyz(3.0, 0.0, 0.0))]);

        // Second drain hits O(1) fast-path and returns empty.
        assert!(storage.drain_dirty().is_empty());

        // Marking e2 dirty via insert_dirty returns only e2.
        storage.insert_dirty(s2, e2, ScriptTransform::from_xyz(2.0, 5.0, 0.0));

        let dirty2 = storage.drain_dirty();
        assert_eq!(dirty2, vec![(e2, ScriptTransform::from_xyz(2.0, 5.0, 0.0))]);
    }
}
