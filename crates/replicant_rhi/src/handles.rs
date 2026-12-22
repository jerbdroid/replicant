use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

/// Lightweight, `Copy` generational handle indexing a device-owned resource pool.
///
/// Replaces `Arc<dyn Resource>` trait objects so hot command-encoding paths stay free of
/// heap allocations and virtual dispatch while still catching use-after-free bugs.
pub struct Handle<Tag> {
    index: u32,
    generation: u32,
    _marker: PhantomData<fn() -> Tag>,
}

impl<Tag> Handle<Tag> {
    pub const fn new(index: u32, generation: u32) -> Self {
        Self {
            index,
            generation,
            _marker: PhantomData,
        }
    }

    pub const fn index(self) -> u32 {
        self.index
    }

    pub const fn generation(self) -> u32 {
        self.generation
    }
}

impl<Tag> Clone for Handle<Tag> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Tag> Copy for Handle<Tag> {}

impl<Tag> PartialEq for Handle<Tag> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}

impl<Tag> Eq for Handle<Tag> {}

impl<Tag> Hash for Handle<Tag> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.generation.hash(state);
    }
}

impl<Tag> fmt::Debug for Handle<Tag> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Handle({}:v{})", self.index, self.generation)
    }
}

pub enum BufferTag {}
pub enum TextureTag {}
pub enum SamplerTag {}
pub enum ShaderModuleTag {}
pub enum PipelineTag {}
pub enum FenceTag {}
pub enum SurfaceTag {}
pub enum SwapchainTag {}

pub type BufferId = Handle<BufferTag>;
pub type TextureId = Handle<TextureTag>;
pub type SamplerId = Handle<SamplerTag>;
pub type ShaderModuleId = Handle<ShaderModuleTag>;
pub type PipelineId = Handle<PipelineTag>;
pub type FenceId = Handle<FenceTag>;
pub type SurfaceId = Handle<SurfaceTag>;
pub type SwapchainId = Handle<SwapchainTag>;

macro_rules! define_bindless_index {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[repr(transparent)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $name(u32);

        impl $name {
            /// Sentinel value representing an unbound / absent descriptor slot (`0xFFFF_FFFF`).
            pub const INVALID: Self = Self(u32::MAX);

            #[inline]
            #[must_use]
            pub const fn new(index: u32) -> Self {
                Self(index)
            }

            #[inline]
            #[must_use]
            pub const fn raw(self) -> u32 {
                self.0
            }

            #[inline]
            #[must_use]
            pub const fn is_valid(self) -> bool {
                self.0 != u32::MAX
            }
        }

        impl Default for $name {
            #[inline]
            fn default() -> Self {
                Self::INVALID
            }
        }
    };
}

define_bindless_index!(
    /// Shader-visible descriptor index into the global bindless sampled-texture table (`binding 0`).
    BindlessTextureIndex
);

define_bindless_index!(
    /// Shader-visible descriptor index into the global bindless sampler table (`binding 1`).
    BindlessSamplerIndex
);

define_bindless_index!(
    /// Shader-visible descriptor index into the global bindless storage-buffer table (`binding 2`).
    BindlessStorageBufferIndex
);

define_bindless_index!(
    /// Shader-visible descriptor index into the global bindless storage-texture table (`binding 3`).
    BindlessStorageTextureIndex
);

define_bindless_index!(
    /// Shader-visible descriptor index into the global bindless read-write storage-buffer table (`binding 4`).
    BindlessRwStorageBufferIndex
);

define_bindless_index!(
    /// Shader-visible descriptor index into the global bindless sampled cubemap table (`binding 5`).
    BindlessCubemapIndex
);

define_bindless_index!(
    /// Shader-visible descriptor index into the global bindless storage 2D-array texture table (`binding 6`).
    BindlessStorageTextureArrayIndex
);

struct Slot<T> {
    generation: u32,
    value: Option<T>,
}

/// Dense generational slot-map used by backend `Device` implementations to own GPU resources.
pub struct HandlePool<Tag, T> {
    slots: Vec<Slot<T>>,
    free_indices: Vec<u32>,
    _marker: PhantomData<fn() -> Tag>,
}

impl<Tag, T> Default for HandlePool<Tag, T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Tag, T> HandlePool<Tag, T> {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_indices: Vec::new(),
            _marker: PhantomData,
        }
    }

    pub fn insert(&mut self, value: T) -> Handle<Tag> {
        if let Some(index) = self.free_indices.pop() {
            let slot = &mut self.slots[index as usize];
            slot.value = Some(value);
            Handle::new(index, slot.generation)
        } else {
            let index = self.slots.len() as u32;
            let generation = 1;
            self.slots.push(Slot {
                generation,
                value: Some(value),
            });
            Handle::new(index, generation)
        }
    }

    pub fn get(&self, handle: Handle<Tag>) -> Option<&T> {
        let slot = self.slots.get(handle.index as usize)?;
        if slot.generation == handle.generation {
            slot.value.as_ref()
        } else {
            None
        }
    }

    pub fn get_mut(&mut self, handle: Handle<Tag>) -> Option<&mut T> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation == handle.generation {
            slot.value.as_mut()
        } else {
            None
        }
    }

    pub fn remove(&mut self, handle: Handle<Tag>) -> Option<T> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation != handle.generation || slot.value.is_none() {
            return None;
        }
        let removed = slot.value.take();
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free_indices.push(handle.index);
        removed
    }

    pub fn iter(&self) -> impl Iterator<Item = (Handle<Tag>, &T)> + '_ {
        self.slots.iter().enumerate().filter_map(|(idx, slot)| {
            slot.value
                .as_ref()
                .map(|v| (Handle::new(idx as u32, slot.generation), v))
        })
    }

    pub fn drain_values(&mut self) -> impl Iterator<Item = T> + '_ {
        self.free_indices.clear();
        self.slots.iter_mut().filter_map(|slot| {
            slot.generation = slot.generation.wrapping_add(1).max(1);
            slot.value.take()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_stale_generational_handles() {
        let mut pool: HandlePool<BufferTag, &'static str> = HandlePool::new();
        let first = pool.insert("vertex_buffer");
        assert_eq!(pool.get(first), Some(&"vertex_buffer"));

        assert_eq!(pool.remove(first), Some("vertex_buffer"));
        assert_eq!(pool.get(first), None);

        let reused = pool.insert("index_buffer");
        assert_eq!(reused.index(), first.index());
        assert_ne!(reused.generation(), first.generation());
        assert_eq!(pool.get(first), None);
        assert_eq!(pool.get(reused), Some(&"index_buffer"));
    }

    #[test]
    fn bindless_index_wrappers_enforce_invalid_sentinel() {
        assert!(!BindlessTextureIndex::INVALID.is_valid());
        assert_eq!(BindlessTextureIndex::default(), BindlessTextureIndex::INVALID);
        assert_eq!(BindlessTextureIndex::INVALID.raw(), u32::MAX);

        let tex = BindlessTextureIndex::new(42);
        assert!(tex.is_valid());
        assert_eq!(tex.raw(), 42);

        let smp = BindlessSamplerIndex::new(3);
        assert!(smp.is_valid());
        assert_eq!(smp.raw(), 3);
        assert!(!BindlessSamplerIndex::default().is_valid());

        let buf = BindlessStorageBufferIndex::new(7);
        assert!(buf.is_valid());
        assert_eq!(buf.raw(), 7);

        let rw_tex = BindlessStorageTextureIndex::new(11);
        assert!(rw_tex.is_valid());
        assert_eq!(rw_tex.raw(), 11);
    }
}
