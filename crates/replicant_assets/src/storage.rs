use std::any::Any;
use std::sync::Weak;

use replicant_gfx::AssetEpoch;

use crate::asset::{Asset, GpuUploadContext, LoadState};
use crate::error::AssetError;
use crate::handle::{AssetId, AssetPath, DropNotifier, UntypedAssetId};

/// Lifecycle event emitted for managed assets of type `T`.
pub enum AssetEvent<T: Asset> {
    Created {
        id: AssetId<T>,
    },
    Modified {
        id: AssetId<T>,
        epoch: AssetEpoch,
    },
    Removed {
        id: AssetId<T>,
    },
    Failed {
        id: AssetId<T>,
        error: AssetError,
    },
}

impl<T: Asset> Clone for AssetEvent<T> {
    fn clone(&self) -> Self {
        match self {
            Self::Created { id } => Self::Created { id: *id },
            Self::Modified { id, epoch } => Self::Modified {
                id: *id,
                epoch: *epoch,
            },
            Self::Removed { id } => Self::Removed { id: *id },
            Self::Failed { id, error } => Self::Failed {
                id: *id,
                error: error.clone(),
            },
        }
    }
}

impl<T: Asset> PartialEq for AssetEvent<T> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Created { id: a }, Self::Created { id: b }) => a == b,
            (
                Self::Modified {
                    id: a_id,
                    epoch: a_ep,
                },
                Self::Modified {
                    id: b_id,
                    epoch: b_ep,
                },
            ) => a_id == b_id && a_ep == b_ep,
            (Self::Removed { id: a }, Self::Removed { id: b }) => a == b,
            (
                Self::Failed {
                    id: a_id,
                    error: a_err,
                },
                Self::Failed {
                    id: b_id,
                    error: b_err,
                },
            ) => a_id == b_id && a_err == b_err,
            _ => false,
        }
    }
}

impl<T: Asset> Eq for AssetEvent<T> {}

impl<T: Asset> std::fmt::Debug for AssetEvent<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Created { id } => f.debug_struct("Created").field("id", id).finish(),
            Self::Modified { id, epoch } => f
                .debug_struct("Modified")
                .field("id", id)
                .field("epoch", epoch)
                .finish(),
            Self::Removed { id } => f.debug_struct("Removed").field("id", id).finish(),
            Self::Failed { id, error } => f
                .debug_struct("Failed")
                .field("id", id)
                .field("error", error)
                .finish(),
        }
    }
}

/// Generational index allocator shared between [`crate::AssetServer`] (for lock-free `load(&self)`)
/// and [`Assets<T>`].
#[derive(Debug, Default)]
pub(crate) struct IdAllocator {
    generations: Vec<u32>,
    free_indices: Vec<u32>,
}

impl IdAllocator {
    pub(crate) fn allocate(&mut self) -> (u32, u32) {
        if let Some(index) = self.free_indices.pop() {
            let generation = self.generations[index as usize];
            (index, generation)
        } else {
            let index = self.generations.len() as u32;
            let generation = 1;
            self.generations.push(generation);
            (index, generation)
        }
    }

    pub(crate) fn free(&mut self, index: u32, generation: u32) -> bool {
        let Some(slot_gen) = self.generations.get_mut(index as usize) else {
            return false;
        };
        if *slot_gen != generation {
            return false;
        }
        *slot_gen = slot_gen.wrapping_add(1).max(1);
        self.free_indices.push(index);
        true
    }
}

struct AssetSlot<T: Asset> {
    generation: u32,
    occupied: bool,
    state: LoadState,
    epoch: AssetEpoch,
    path: Option<AssetPath>,
    value: Option<T>,
    weak_notifier: Option<Weak<DropNotifier>>,
}

impl<T: Asset> Default for AssetSlot<T> {
    fn default() -> Self {
        Self {
            generation: 0,
            occupied: false,
            state: LoadState::Queued,
            epoch: AssetEpoch(0),
            path: None,
            value: None,
            weak_notifier: None,
        }
    }
}

/// Concrete, `Send + Sync` typed storage for all managed assets of type `T`.
///
/// Accessed lock-free via [`crate::AssetServer::assets`] or [`crate::AssetServer::get`]
/// from Cerberus worker systems.
pub struct Assets<T: Asset> {
    slots: Vec<AssetSlot<T>>,
    live_count: usize,
    global_epoch: AssetEpoch,
    pending_events: Vec<AssetEvent<T>>,
}

impl<T: Asset> Default for Assets<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Asset> Assets<T> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            live_count: 0,
            global_epoch: AssetEpoch(1),
            pending_events: Vec::new(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.live_count
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    #[inline]
    #[must_use]
    pub const fn global_epoch(&self) -> AssetEpoch {
        self.global_epoch
    }

    fn bump_epoch(&mut self) -> AssetEpoch {
        self.global_epoch = AssetEpoch(self.global_epoch.0.wrapping_add(1).max(1));
        self.global_epoch
    }

    fn slot(&self, id: AssetId<T>) -> Option<&AssetSlot<T>> {
        let slot = self.slots.get(id.index() as usize)?;
        if slot.occupied && slot.generation == id.generation() {
            Some(slot)
        } else {
            None
        }
    }

    fn slot_mut(&mut self, id: AssetId<T>) -> Option<&mut AssetSlot<T>> {
        let slot = self.slots.get_mut(id.index() as usize)?;
        if slot.occupied && slot.generation == id.generation() {
            Some(slot)
        } else {
            None
        }
    }

    /// Returns a shared reference to the loaded asset value, if resident and loaded.
    #[must_use]
    pub fn get(&self, id: AssetId<T>) -> Option<&T> {
        self.slot(id)?.value.as_ref()
    }

    /// Returns an exclusive reference to the loaded asset value and bumps its [`AssetEpoch`].
    pub fn get_mut(&mut self, id: AssetId<T>) -> Option<&mut T> {
        let next_epoch = self.bump_epoch();
        let idx = id.index() as usize;
        let slot = self.slots.get_mut(idx)?;
        if !slot.occupied || slot.generation != id.generation() {
            return None;
        }
        if slot.value.is_some() {
            slot.epoch = next_epoch;
            self.pending_events.push(AssetEvent::Modified {
                id,
                epoch: next_epoch,
            });
        }
        slot.value.as_mut()
    }

    #[must_use]
    pub fn state(&self, id: AssetId<T>) -> Option<&LoadState> {
        self.slot(id).map(|s| &s.state)
    }

    #[must_use]
    pub fn epoch(&self, id: AssetId<T>) -> Option<AssetEpoch> {
        self.slot(id).map(|s| s.epoch)
    }

    #[must_use]
    pub fn path(&self, id: AssetId<T>) -> Option<&AssetPath> {
        self.slot(id).and_then(|s| s.path.as_ref())
    }

    /// Iterates over all currently loaded `(AssetId<T>, &T)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (AssetId<T>, &T)> {
        self.slots.iter().enumerate().filter_map(|(idx, slot)| {
            if slot.occupied {
                slot.value
                    .as_ref()
                    .map(|v| (AssetId::new(idx as u32, slot.generation), v))
            } else {
                None
            }
        })
    }

    /// Drains accumulated [`AssetEvent<T>`]s produced since the last drain.
    pub fn drain_events(&mut self) -> Vec<AssetEvent<T>> {
        std::mem::take(&mut self.pending_events)
    }

    pub(crate) fn ensure_slot(
        &mut self,
        id: AssetId<T>,
        path: Option<AssetPath>,
        state: LoadState,
        weak_notifier: Weak<DropNotifier>,
    ) {
        let idx = id.index() as usize;
        if idx >= self.slots.len() {
            self.slots.resize_with(idx + 1, AssetSlot::default);
        }
        let slot = &mut self.slots[idx];
        if !slot.occupied || slot.generation != id.generation() {
            if !slot.occupied {
                self.live_count += 1;
            }
            slot.generation = id.generation();
            slot.occupied = true;
            slot.state = state;
            slot.epoch = self.global_epoch;
            slot.path = path;
            slot.value = None;
            slot.weak_notifier = Some(weak_notifier);
        }
    }

    pub(crate) fn insert_loaded(
        &mut self,
        id: AssetId<T>,
        path: Option<AssetPath>,
        value: T,
        weak_notifier: Weak<DropNotifier>,
    ) {
        let epoch = self.bump_epoch();
        let idx = id.index() as usize;
        if idx >= self.slots.len() {
            self.slots.resize_with(idx + 1, AssetSlot::default);
        }
        let slot = &mut self.slots[idx];
        let is_new = !slot.occupied || slot.generation != id.generation();
        if !slot.occupied {
            self.live_count += 1;
        }
        slot.generation = id.generation();
        slot.occupied = true;
        slot.state = LoadState::Loaded;
        slot.epoch = epoch;
        slot.path = path;
        slot.value = Some(value);
        slot.weak_notifier = Some(weak_notifier);

        if is_new {
            self.pending_events.push(AssetEvent::Created { id });
        } else {
            self.pending_events.push(AssetEvent::Modified { id, epoch });
        }
    }

    pub(crate) fn set_state(&mut self, id: AssetId<T>, state: LoadState) {
        let idx = id.index() as usize;
        let Some(slot) = self.slots.get_mut(idx) else {
            return;
        };
        if !slot.occupied || slot.generation != id.generation() {
            return;
        }
        if let LoadState::Failed(err) = &state {
            self.pending_events.push(AssetEvent::Failed {
                id,
                error: err.clone(),
            });
        }
        slot.state = state;
    }

    pub(crate) fn commit_decoded(
        &mut self,
        id: AssetId<T>,
        decoded: T::Decoded,
        ctx: &mut GpuUploadContext<'_>,
    ) -> Result<(), AssetError> {
        let had_existing = self
            .slot(id)
            .is_some_and(|s| s.value.is_some());

        let result = {
            let slot = self.slot_mut(id).ok_or(AssetError::Cancelled)?;
            T::upload_gpu(decoded, slot.value.as_mut(), ctx)
        };

        match result {
            Ok(asset) => {
                let epoch = self.bump_epoch();
                if let Some(slot) = self.slot_mut(id) {
                    slot.value = Some(asset);
                    slot.state = LoadState::Loaded;
                    slot.epoch = epoch;
                }
                if had_existing {
                    self.pending_events.push(AssetEvent::Modified { id, epoch });
                } else {
                    self.pending_events.push(AssetEvent::Created { id });
                }
                Ok(())
            }
            Err(err) => {
                // On hot-reload failure (had_existing == true), preserve the existing live value
                // so the engine does not crash or flicker, while still emitting AssetEvent::Failed.
                if !had_existing
                    && let Some(slot) = self.slot_mut(id)
                {
                    slot.state = LoadState::Failed(err.clone());
                }
                self.pending_events.push(AssetEvent::Failed {
                    id,
                    error: err.clone(),
                });
                Err(err)
            }
        }
    }

    pub(crate) fn has_live_strong_refs(&self, id: AssetId<T>) -> bool {
        self.slot(id)
            .and_then(|s| s.weak_notifier.as_ref())
            .is_some_and(|w| w.strong_count() > 0)
    }

    pub(crate) fn remove_and_retire(
        &mut self,
        id: AssetId<T>,
        ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Option<AssetPath>, AssetError> {
        let Some(slot) = self.slot_mut(id) else {
            return Ok(None);
        };
        let path = slot.path.take();
        let value = slot.value.take();
        slot.occupied = false;
        slot.weak_notifier = None;
        slot.state = LoadState::Queued;
        self.live_count = self.live_count.saturating_sub(1);
        self.pending_events.push(AssetEvent::Removed { id });

        if let Some(v) = value {
            v.retire_gpu(ctx)?;
        }
        Ok(path)
    }

    pub(crate) fn retire_all(&mut self, ctx: &mut GpuUploadContext<'_>) -> Result<(), AssetError> {
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.occupied {
                let id = AssetId::new(idx as u32, slot.generation);
                slot.occupied = false;
                slot.weak_notifier = None;
                slot.path = None;
                if let Some(v) = slot.value.take() {
                    v.retire_gpu(ctx)?;
                }
                self.pending_events.push(AssetEvent::Removed { id });
            }
        }
        self.live_count = 0;
        Ok(())
    }
}

/// Type-erased interface allowing [`crate::AssetServer`] to manage heterogeneous [`Assets<T>`]
/// pools uniformly during update, GPU upload commit, and garbage collection.
pub(crate) trait ErasedAssetStorage: Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;

    fn ensure_slot_erased(
        &mut self,
        id: UntypedAssetId,
        path: Option<AssetPath>,
        state: LoadState,
        weak_notifier: Weak<DropNotifier>,
    );

    fn set_state_erased(&mut self, id: UntypedAssetId, state: LoadState);
    fn state_erased(&self, id: UntypedAssetId) -> Option<LoadState>;
    fn has_live_strong_refs_erased(&self, id: UntypedAssetId) -> bool;

    fn commit_decoded_erased(
        &mut self,
        id: UntypedAssetId,
        decoded: Box<dyn Any + Send>,
        ctx: &mut GpuUploadContext<'_>,
    ) -> Result<(), AssetError>;

    fn remove_and_retire_erased(
        &mut self,
        id: UntypedAssetId,
        ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Option<AssetPath>, AssetError>;

    fn retire_all_erased(&mut self, ctx: &mut GpuUploadContext<'_>) -> Result<(), AssetError>;
}

impl<T: Asset> ErasedAssetStorage for Assets<T> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn ensure_slot_erased(
        &mut self,
        id: UntypedAssetId,
        path: Option<AssetPath>,
        state: LoadState,
        weak_notifier: Weak<DropNotifier>,
    ) {
        if let Some(typed_id) = AssetId::<T>::try_from_untyped(id) {
            self.ensure_slot(typed_id, path, state, weak_notifier);
        }
    }

    fn set_state_erased(&mut self, id: UntypedAssetId, state: LoadState) {
        if let Some(typed_id) = AssetId::<T>::try_from_untyped(id) {
            self.set_state(typed_id, state);
        }
    }

    fn state_erased(&self, id: UntypedAssetId) -> Option<LoadState> {
        let typed_id = AssetId::<T>::try_from_untyped(id)?;
        self.state(typed_id).cloned()
    }

    fn has_live_strong_refs_erased(&self, id: UntypedAssetId) -> bool {
        AssetId::<T>::try_from_untyped(id)
            .is_some_and(|typed_id| self.has_live_strong_refs(typed_id))
    }

    fn commit_decoded_erased(
        &mut self,
        id: UntypedAssetId,
        decoded: Box<dyn Any + Send>,
        ctx: &mut GpuUploadContext<'_>,
    ) -> Result<(), AssetError> {
        let typed_id = AssetId::<T>::try_from_untyped(id)
            .ok_or_else(|| AssetError::Decode("mismatched AssetId type during commit".to_string()))?;
        let typed_decoded = decoded.downcast::<T::Decoded>().map_err(|_| {
            AssetError::Decode("mismatched Decoded payload type during commit".to_string())
        })?;
        self.commit_decoded(typed_id, *typed_decoded, ctx)
    }

    fn remove_and_retire_erased(
        &mut self,
        id: UntypedAssetId,
        ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Option<AssetPath>, AssetError> {
        let Some(typed_id) = AssetId::<T>::try_from_untyped(id) else {
            return Ok(None);
        };
        self.remove_and_retire(typed_id, ctx)
    }

    fn retire_all_erased(&mut self, ctx: &mut GpuUploadContext<'_>) -> Result<(), AssetError> {
        self.retire_all(ctx)
    }
}
