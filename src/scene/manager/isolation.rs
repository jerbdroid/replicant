//! Per-scene identity, isolation layer bitmasks, allocator, membership component,
//! and zero-cost Cerberus virtual-combo tags.

use std::fmt;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, Not};

use serde::{Deserialize, Serialize};

/// Maximum number of concurrent [`IsolationLayer`] slots (0..64).
///
/// Slot `0` is reserved for [`IsolationLayer::DEFAULT`]; slots `1..64` are dynamically
/// allocated for isolated scenes.
pub const MAX_ISOLATION_LAYERS: usize = 64;

/// Generational handle identifying a managed scene instance inside [`super::SceneManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SceneId {
    pub index: u32,
    pub generation: u32,
}

impl SceneId {
    /// Reserved scene for persistent/global entities (e.g. player, audio manager, editor camera).
    pub const PERSISTENT: Self = Self {
        index: 0,
        generation: 0,
    };

    #[inline]
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    /// Returns `true` if this handle refers to [`SceneId::PERSISTENT`].
    #[inline]
    #[must_use]
    pub const fn is_persistent(self) -> bool {
        self.index == 0 && self.generation == 0
    }
}

impl Default for SceneId {
    fn default() -> Self {
        Self::PERSISTENT
    }
}

impl fmt::Display for SceneId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_persistent() {
            write!(f, "SceneId(PERSISTENT)")
        } else {
            write!(f, "SceneId({}v{})", self.index, self.generation)
        }
    }
}

/// Bit-indexed isolation slot in `0..64`.
///
/// Slot `0` is [`IsolationLayer::DEFAULT`]; slots `1..64` are dynamically allocated per
/// isolated scene (or shared group of additive scenes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct IsolationLayer(pub u8);

impl IsolationLayer {
    /// Default shared layer used by legacy/untagged entities and persistent scenes.
    pub const DEFAULT: Self = Self(0);

    /// Creates an [`IsolationLayer`] if `slot < MAX_ISOLATION_LAYERS`.
    #[inline]
    #[must_use]
    pub const fn new(slot: u8) -> Option<Self> {
        if (slot as usize) < MAX_ISOLATION_LAYERS {
            Some(Self(slot))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn slot(self) -> u8 {
        self.0
    }

    /// Returns a [`LayerMask`] containing only this layer bit.
    #[inline]
    #[must_use]
    pub const fn mask(self) -> LayerMask {
        if (self.0 as usize) < MAX_ISOLATION_LAYERS {
            LayerMask(1u64 << self.0)
        } else {
            LayerMask::NONE
        }
    }
}

impl Default for IsolationLayer {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl fmt::Display for IsolationLayer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "IsolationLayer({})", self.0)
    }
}

/// 64-bit mask controlling which [`IsolationLayer`]s a camera, light, or spatial query observes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct LayerMask(pub u64);

impl LayerMask {
    pub const NONE: Self = Self(0);
    pub const DEFAULT: Self = Self(1);
    pub const ALL: Self = Self(u64::MAX);

    #[inline]
    #[must_use]
    pub const fn from_layer(layer: IsolationLayer) -> Self {
        layer.mask()
    }

    #[inline]
    #[must_use]
    pub const fn with(self, layer: IsolationLayer) -> Self {
        Self(self.0 | layer.mask().0)
    }

    #[inline]
    #[must_use]
    pub const fn without(self, layer: IsolationLayer) -> Self {
        Self(self.0 & !layer.mask().0)
    }

    #[inline]
    #[must_use]
    pub const fn contains(self, layer: IsolationLayer) -> bool {
        (self.0 & layer.mask().0) != 0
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

impl Default for LayerMask {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl BitOr for LayerMask {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for LayerMask {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for LayerMask {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for LayerMask {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl Not for LayerMask {
    type Output = Self;

    #[inline]
    fn not(self) -> Self::Output {
        Self(!self.0)
    }
}

/// Controls how a managed scene is assigned an [`IsolationLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IsolationPolicy {
    /// Allocate a fresh, exclusive [`IsolationLayer`] bit (`1..64`) for full isolation.
    #[default]
    Dedicated,
    /// Join an existing [`IsolationLayer`] (e.g. additive streaming chunks sharing lighting/culling).
    Shared(IsolationLayer),
    /// Use [`IsolationLayer::DEFAULT`] (backward-compatible single-scene behavior).
    DefaultLayer,
}

/// Reference-counted allocator for [`IsolationLayer`] slots `1..64`.
///
/// Slot `0` ([`IsolationLayer::DEFAULT`]) is always permanently reserved and never freed.
#[derive(Debug, Clone)]
pub struct LayerAllocator {
    refcounts: [u32; MAX_ISOLATION_LAYERS],
}

impl Default for LayerAllocator {
    fn default() -> Self {
        Self::new()
    }
}

impl LayerAllocator {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            refcounts: [0; MAX_ISOLATION_LAYERS],
        }
    }

    /// Allocates the first unused dedicated slot in `1..64`, returning `None` if exhausted.
    pub fn allocate_dedicated(&mut self) -> Option<IsolationLayer> {
        for slot in 1..MAX_ISOLATION_LAYERS {
            if self.refcounts[slot] == 0 {
                self.refcounts[slot] = 1;
                return Some(IsolationLayer(slot as u8));
            }
        }
        None
    }

    /// Increments the reference count for `layer` (no-op for [`IsolationLayer::DEFAULT`]).
    pub fn acquire(&mut self, layer: IsolationLayer) {
        let slot = layer.0 as usize;
        if slot > 0 && slot < MAX_ISOLATION_LAYERS {
            self.refcounts[slot] = self.refcounts[slot].saturating_add(1);
        }
    }

    /// Decrements the reference count for `layer` (no-op for [`IsolationLayer::DEFAULT`]).
    pub fn release(&mut self, layer: IsolationLayer) {
        let slot = layer.0 as usize;
        if slot > 0 && slot < MAX_ISOLATION_LAYERS {
            self.refcounts[slot] = self.refcounts[slot].saturating_sub(1);
        }
    }

    /// Returns the number of currently active dedicated isolation layers (`0..=63`).
    #[must_use]
    pub fn active_dedicated_count(&self) -> usize {
        self.refcounts[1..].iter().filter(|&&c| c > 0).count()
    }

    /// Returns the current reference count of `layer` (`0` if unused or `DEFAULT`).
    #[must_use]
    pub fn refcount(&self, layer: IsolationLayer) -> u32 {
        let slot = layer.0 as usize;
        if slot > 0 && slot < MAX_ISOLATION_LAYERS {
            self.refcounts[slot]
        } else {
            0
        }
    }
}

/// ECS component stamped on every entity belonging to a managed scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SceneMember {
    pub scene: SceneId,
    pub layer: IsolationLayer,
    /// `true` while the owning scene is actively simulating (`SceneState::Active`).
    pub simulating: bool,
    /// `true` while the owning scene is visible (`visible == true` and loaded).
    pub visible: bool,
}

impl SceneMember {
    #[inline]
    #[must_use]
    pub const fn new(scene: SceneId, layer: IsolationLayer) -> Self {
        Self {
            scene,
            layer,
            simulating: true,
            visible: true,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_flags(
        scene: SceneId,
        layer: IsolationLayer,
        simulating: bool,
        visible: bool,
    ) -> Self {
        Self {
            scene,
            layer,
            simulating,
            visible,
        }
    }

    #[inline]
    #[must_use]
    pub const fn persistent() -> Self {
        Self {
            scene: SceneId::PERSISTENT,
            layer: IsolationLayer::DEFAULT,
            simulating: true,
            visible: true,
        }
    }
}

/// Zero-sized Cerberus virtual-combo tag indicating an entity's scene is currently simulating
/// (`SceneState::Active`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct SceneSimulating;

/// Zero-sized Cerberus virtual-combo tag indicating an entity's scene is currently visible
/// (`visible == true` and loaded).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct SceneVisible;

/// Scene membership and initial tag flags stamped onto newly spawned entities by
/// [`crate::scene::spawn_scene`] / [`crate::scene::spawn_scene_with_assets`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SceneAssignment {
    pub scene: SceneId,
    pub layer: IsolationLayer,
    pub simulating: bool,
    pub visible: bool,
}

impl SceneAssignment {
    #[inline]
    #[must_use]
    pub const fn new(
        scene: SceneId,
        layer: IsolationLayer,
        simulating: bool,
        visible: bool,
    ) -> Self {
        Self {
            scene,
            layer,
            simulating,
            visible,
        }
    }
}

/// Returns `true` if an entity is eligible to simulate (transforms, animations, particles).
///
/// - Entities with [`SceneMember`] require `member.simulating == true` (`SceneState::Active`).
/// - Legacy/untagged entities (`member.is_none()`) always simulate.
#[inline]
#[must_use]
pub const fn entity_is_simulating(member: Option<&SceneMember>) -> bool {
    match member {
        Some(m) => m.simulating,
        None => true,
    }
}

/// Returns `true` if a camera entity is eligible to render.
///
/// Cameras belonging to a managed scene (`member.is_some()`) require `member.visible == true`.
/// Legacy/untagged cameras (`member.is_none()`) are always eligible when `active == true`.
#[inline]
#[must_use]
pub const fn camera_is_visible(member: Option<&SceneMember>) -> bool {
    match member {
        Some(m) => m.visible,
        None => true,
    }
}

/// Returns `true` if a renderable or light entity is visible to a camera with `camera_layers`.
///
/// - Entities with [`SceneMember`] must have `member.visible == true` and their `layer` bit
///   enabled in `camera_layers`.
/// - Legacy/untagged entities (`member.is_none()`) default to [`IsolationLayer::DEFAULT`].
#[inline]
#[must_use]
pub const fn entity_visible_to_layers(
    member: Option<&SceneMember>,
    camera_layers: LayerMask,
) -> bool {
    match member {
        Some(m) => m.visible && camera_layers.intersects(m.layer.mask()),
        None => camera_layers.intersects(LayerMask::DEFAULT),
    }
}
