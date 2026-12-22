use std::collections::HashMap;
use std::ops::BitOr;

use replicant_rhi::Handle;

pub enum MeshTag {}
pub enum MaterialTag {}

/// Generational handle to an engine-level mesh asset.
pub type MeshId = Handle<MeshTag>;
/// Generational handle to an engine-level material asset.
pub type MaterialId = Handle<MaterialTag>;

/// Identifies a camera or render target view (e.g., main camera, shadow cascade 0..N).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct ViewId(pub u32);

/// Closed set of logical rendering phases within a view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum DrawPhase {
    DepthPrepass = 0,
    Shadow = 1,
    Opaque = 2,
    AlphaMask = 3,
    Transparent = 4,
    Overlay = 5,
}

impl DrawPhase {
    pub const ALL: [DrawPhase; 6] = [
        DrawPhase::DepthPrepass,
        DrawPhase::Shadow,
        DrawPhase::Opaque,
        DrawPhase::AlphaMask,
        DrawPhase::Transparent,
        DrawPhase::Overlay,
    ];
}

/// Bitmask for submitting a single [`DrawEntry`] into multiple [`DrawPhase`]s at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DrawPhaseMask(u32);

impl DrawPhaseMask {
    pub const EMPTY: Self = Self(0);
    pub const DEPTH_PREPASS: Self = Self(1 << DrawPhase::DepthPrepass as u32);
    pub const SHADOW: Self = Self(1 << DrawPhase::Shadow as u32);
    pub const OPAQUE: Self = Self(1 << DrawPhase::Opaque as u32);
    pub const ALPHA_MASK: Self = Self(1 << DrawPhase::AlphaMask as u32);
    pub const TRANSPARENT: Self = Self(1 << DrawPhase::Transparent as u32);
    pub const OVERLAY: Self = Self(1 << DrawPhase::Overlay as u32);

    #[inline]
    #[must_use]
    pub const fn from_phase(phase: DrawPhase) -> Self {
        Self(1 << phase as u32)
    }

    #[inline]
    #[must_use]
    pub const fn contains(self, phase: DrawPhase) -> bool {
        (self.0 & (1 << phase as u32)) != 0
    }

    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl BitOr for DrawPhaseMask {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

/// Hints whether a draw entry's resolved RHI packet is eligible for future cross-frame caching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum DrawMobility {
    /// Re-resolved every frame (default for animated/dynamic objects).
    #[default]
    Dynamic = 0,
    /// Stable geometry/material binding eligible for a cross-frame `PacketCache`.
    StaticCacheable = 1,
}

/// Stable cross-frame identity for a cacheable draw entry (e.g., packed `EntityId` + submesh).
/// `CacheId(0)` indicates an uncached / anonymous entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CacheId(pub u64);

impl CacheId {
    pub const NONE: Self = Self(0);

    #[inline]
    #[must_use]
    pub const fn is_some(self) -> bool {
        self.0 != 0
    }
}

/// High-level scene drawable submitted by ECS extraction/culling systems.
///
/// Pure `Copy` scene-semantic data: contains no RHI handles (`PipelineId`, `BufferId`)
/// and requires zero heap allocations per draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawEntry {
    pub cache_id: CacheId,
    pub mobility: DrawMobility,
    pub mesh: MeshId,
    pub submesh: u16,
    pub material: MaterialId,
    pub layer: u8,
    pub first_instance: u32,
    pub instance_count: u32,
    /// Normalized view-space depth in `[0.0, 1.0]` used for `SortKey` quantization.
    pub sort_depth: f32,
    /// Optional per-draw payload index (e.g., skinning palette offset or UI clip rect id).
    pub user_data: u32,
}

impl DrawEntry {
    #[inline]
    #[must_use]
    pub const fn new(mesh: MeshId, material: MaterialId) -> Self {
        Self {
            cache_id: CacheId::NONE,
            mobility: DrawMobility::Dynamic,
            mesh,
            submesh: 0,
            material,
            layer: 0,
            first_instance: 0,
            instance_count: 1,
            sort_depth: 0.0,
            user_data: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_cache_id(mut self, cache_id: CacheId, mobility: DrawMobility) -> Self {
        self.cache_id = cache_id;
        self.mobility = mobility;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_submesh(mut self, submesh: u16) -> Self {
        self.submesh = submesh;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_layer(mut self, layer: u8) -> Self {
        self.layer = layer;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_instances(mut self, first_instance: u32, instance_count: u32) -> Self {
        self.first_instance = first_instance;
        self.instance_count = instance_count;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_depth(mut self, sort_depth: f32) -> Self {
        self.sort_depth = sort_depth;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_user_data(mut self, user_data: u32) -> Self {
        self.user_data = user_data;
        self
    }
}

/// Thread-local / per-system write buffer for lock-free parallel ECS extraction.
#[derive(Debug, Default)]
pub struct DrawListShard {
    entries: Vec<DrawEntry>,
}

impl DrawListShard {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    pub fn push(&mut self, entry: DrawEntry) {
        self.entries.push(entry);
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Offsets `first_instance` on every entry in this shard by `base_instance`.
    ///
    /// Used when merging parallel per-chunk instance staging buffers into a single
    /// contiguous [`crate::material::InstanceData`] buffer before calling
    /// [`HighLevelDrawList::append_shard`].
    #[inline]
    pub fn offset_instances(&mut self, base_instance: u32) {
        if base_instance == 0 {
            return;
        }
        for entry in &mut self.entries {
            entry.first_instance += base_instance;
        }
    }
}

/// Per-view, per-phase collection of high-level [`DrawEntry`] items.
///
/// Reused across frames via [`clear`](Self::clear) to retain backing `Vec` capacity.
#[derive(Debug, Default)]
pub struct HighLevelDrawList {
    entries: Vec<DrawEntry>,
}

impl HighLevelDrawList {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    pub fn push(&mut self, entry: DrawEntry) {
        self.entries.push(entry);
    }

    /// Moves all entries out of `shard` into this list.
    pub fn append_shard(&mut self, shard: &mut DrawListShard) {
        self.entries.append(&mut shard.entries);
    }

    #[inline]
    #[must_use]
    pub fn entries(&self) -> &[DrawEntry] {
        &self.entries
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.entries.capacity()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Frame-level container stored as a `Send + Sync` resource in `cerberus::ecs::World`.
/// Maps `(ViewId, DrawPhase)` to its [`HighLevelDrawList`].
#[derive(Debug, Default)]
pub struct FrameDrawLists {
    lists: HashMap<(ViewId, DrawPhase), HighLevelDrawList>,
}

impl FrameDrawLists {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn list_mut(&mut self, view: ViewId, phase: DrawPhase) -> &mut HighLevelDrawList {
        self.lists.entry((view, phase)).or_default()
    }

    #[must_use]
    pub fn list(&self, view: ViewId, phase: DrawPhase) -> Option<&HighLevelDrawList> {
        self.lists.get(&(view, phase))
    }

    /// Submits `entry` into every [`DrawPhase`] enabled in `mask` for `view`.
    pub fn submit_masked(&mut self, view: ViewId, mask: DrawPhaseMask, entry: DrawEntry) {
        for phase in DrawPhase::ALL {
            if mask.contains(phase) {
                self.list_mut(view, phase).push(entry);
            }
        }
    }

    /// Clears all lists while retaining per-phase `Vec` capacities across frames.
    pub fn clear_all(&mut self) {
        for list in self.lists.values_mut() {
            list.clear();
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = ((ViewId, DrawPhase), &HighLevelDrawList)> {
        self.lists.iter().map(|(&k, v)| (k, v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_level_draw_list_types_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<DrawEntry>();
        assert_send_sync::<DrawListShard>();
        assert_send_sync::<HighLevelDrawList>();
        assert_send_sync::<FrameDrawLists>();
    }

    #[test]
    fn submit_masked_routes_entries_and_clear_retains_capacity() {
        let mut frame = FrameDrawLists::new();
        let entry = DrawEntry::new(MeshId::new(1, 1), MaterialId::new(2, 1)).with_depth(0.4);

        frame.submit_masked(
            ViewId(0),
            DrawPhaseMask::DEPTH_PREPASS | DrawPhaseMask::OPAQUE | DrawPhaseMask::SHADOW,
            entry,
        );

        assert_eq!(frame.list(ViewId(0), DrawPhase::DepthPrepass).unwrap().len(), 1);
        assert_eq!(frame.list(ViewId(0), DrawPhase::Opaque).unwrap().len(), 1);
        assert_eq!(frame.list(ViewId(0), DrawPhase::Shadow).unwrap().len(), 1);
        assert!(frame.list(ViewId(0), DrawPhase::Transparent).is_none());

        let cap_before = frame.list(ViewId(0), DrawPhase::Opaque).unwrap().capacity();
        frame.clear_all();
        assert!(frame.list(ViewId(0), DrawPhase::Opaque).unwrap().is_empty());
        assert_eq!(
            frame.list(ViewId(0), DrawPhase::Opaque).unwrap().capacity(),
            cap_before
        );
    }

    #[test]
    fn append_shard_moves_entries_and_empties_shard() {
        let mut shard = DrawListShard::with_capacity(4);
        shard.push(DrawEntry::new(MeshId::new(1, 1), MaterialId::new(1, 1)));
        shard.push(DrawEntry::new(MeshId::new(2, 1), MaterialId::new(1, 1)));
        assert_eq!(shard.len(), 2);

        let mut list = HighLevelDrawList::new();
        list.append_shard(&mut shard);
        assert!(shard.is_empty());
        assert_eq!(list.len(), 2);
    }
}
