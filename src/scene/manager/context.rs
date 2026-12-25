//! Per-scene lifecycle state, independent [`SceneTime`], type-erased [`SceneResources`],
//! and [`SceneContext`].

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::time::Duration;

use cerberus::ecs::Entity;
use replicant_assets::{AssetPath, Handle};

use super::isolation::{IsolationLayer, SceneId};
use crate::scene::lighting::SceneEnvironment;
use crate::scene::scene_2d::AmbientLight2d;
use crate::scene::serialization::{EntityMap, SceneAsset};

/// Lifecycle state of a managed scene inside [`super::SceneManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SceneState {
    /// Async [`SceneAsset`] and transitive dependencies are loading in `AssetServer`.
    Loading,
    /// Spawned in ECS and isolated, neither simulating nor rendering (e.g. preloaded level).
    Inactive,
    /// Simulating and rendering according to its [`IsolationLayer`].
    Active,
    /// Rendering allowed when `visible == true`, but simulation and [`SceneTime`] are frozen.
    Paused,
    /// Scheduled for teardown at the next `scene_manager_lifecycle_system` sync point.
    Unloading,
    /// Asset load or scene instantiation failed.
    Failed,
}

impl SceneState {
    /// Returns `true` if the scene has finished spawning and is resident in the world.
    #[inline]
    #[must_use]
    pub const fn is_loaded(self) -> bool {
        matches!(self, Self::Inactive | Self::Active | Self::Paused)
    }

    /// Returns `true` if the scene is actively simulating (`SceneState::Active`).
    #[inline]
    #[must_use]
    pub const fn is_simulating(self) -> bool {
        matches!(self, Self::Active)
    }
}

/// Independent per-scene clock derived from global [`crate::Time`].
///
/// Allows pausing or time-scaling one scene (e.g. gameplay) while another scene
/// (e.g. pause menu or HUD) continues animating at normal speed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneTime {
    delta: Duration,
    delta_secs: f32,
    elapsed: Duration,
    elapsed_secs: f64,
    scale: f64,
    paused: bool,
    tick_count: u64,
}

impl Default for SceneTime {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneTime {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            delta: Duration::ZERO,
            delta_secs: 0.0,
            elapsed: Duration::ZERO,
            elapsed_secs: 0.0,
            scale: 1.0,
            paused: false,
            tick_count: 0,
        }
    }

    /// Advances this scene's clock by `global_delta * scale` unless paused.
    pub fn advance(&mut self, global_delta: Duration) {
        if self.paused || self.scale <= 0.0 {
            self.delta = Duration::ZERO;
            self.delta_secs = 0.0;
            return;
        }
        let scaled_secs = global_delta.as_secs_f64() * self.scale;
        let scaled = Duration::from_secs_f64(scaled_secs.max(0.0));
        self.delta = scaled;
        self.delta_secs = scaled.as_secs_f32();
        self.elapsed = self.elapsed.saturating_add(scaled);
        self.elapsed_secs = self.elapsed.as_secs_f64();
        self.tick_count = self.tick_count.saturating_add(1);
    }

    /// Resets accumulated elapsed time and tick count.
    pub fn reset(&mut self) {
        self.delta = Duration::ZERO;
        self.delta_secs = 0.0;
        self.elapsed = Duration::ZERO;
        self.elapsed_secs = 0.0;
        self.tick_count = 0;
    }

    #[inline]
    #[must_use]
    pub const fn delta(&self) -> Duration {
        self.delta
    }

    #[inline]
    #[must_use]
    pub const fn delta_secs(&self) -> f32 {
        self.delta_secs
    }

    #[inline]
    #[must_use]
    pub const fn elapsed(&self) -> Duration {
        self.elapsed
    }

    #[inline]
    #[must_use]
    pub const fn elapsed_secs(&self) -> f64 {
        self.elapsed_secs
    }

    #[inline]
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    #[inline]
    pub fn set_scale(&mut self, scale: f64) {
        self.scale = scale.max(0.0);
    }

    #[inline]
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    #[inline]
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        if paused {
            self.delta = Duration::ZERO;
            self.delta_secs = 0.0;
        }
    }

    #[inline]
    #[must_use]
    pub const fn tick_count(&self) -> u64 {
        self.tick_count
    }
}

/// Type-erased container of scene-scoped singleton resources owned by a [`SceneContext`].
#[derive(Default)]
pub struct SceneResources {
    entries: HashMap<TypeId, Box<dyn Any + Send + Sync>>,
}

impl std::fmt::Debug for SceneResources {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SceneResources")
            .field("count", &self.entries.len())
            .finish()
    }
}

impl SceneResources {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces a scene-scoped resource of type `R`, returning any previous value.
    pub fn insert<R: Send + Sync + 'static>(&mut self, resource: R) -> Option<R> {
        self.entries
            .insert(TypeId::of::<R>(), Box::new(resource))
            .and_then(|prev| prev.downcast::<R>().ok().map(|b| *b))
    }

    /// Returns a shared reference to scene-scoped resource `R`, if present.
    #[must_use]
    pub fn get<R: Send + Sync + 'static>(&self) -> Option<&R> {
        self.entries
            .get(&TypeId::of::<R>())
            .and_then(|b| b.downcast_ref::<R>())
    }

    /// Returns an exclusive reference to scene-scoped resource `R`, if present.
    #[must_use]
    pub fn get_mut<R: Send + Sync + 'static>(&mut self) -> Option<&mut R> {
        self.entries
            .get_mut(&TypeId::of::<R>())
            .and_then(|b| b.downcast_mut::<R>())
    }

    /// Removes and returns scene-scoped resource `R`, if present.
    pub fn remove<R: Send + Sync + 'static>(&mut self) -> Option<R> {
        self.entries
            .remove(&TypeId::of::<R>())
            .and_then(|b| b.downcast::<R>().ok().map(|v| *v))
    }

    #[inline]
    #[must_use]
    pub fn contains<R: Send + Sync + 'static>(&self) -> bool {
        self.entries.contains_key(&TypeId::of::<R>())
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

    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Per-scene runtime metadata, isolated environment settings, clock, and custom resources.
#[derive(Debug)]
pub struct SceneContext {
    pub id: SceneId,
    pub name: String,
    pub source_path: Option<AssetPath>,
    pub asset_handle: Option<Handle<SceneAsset>>,
    pub state: SceneState,
    pub visible: bool,
    pub layer: IsolationLayer,
    pub roots: Vec<Entity>,
    pub entity_map: EntityMap,
    pub load_error: Option<String>,
    pub time: SceneTime,
    pub environment_3d: SceneEnvironment,
    pub ambient_2d: AmbientLight2d,
    pub resources: SceneResources,
}

impl SceneContext {
    #[must_use]
    pub fn new(
        id: SceneId,
        name: String,
        layer: IsolationLayer,
        state: SceneState,
        visible: bool,
    ) -> Self {
        Self {
            id,
            name,
            source_path: None,
            asset_handle: None,
            state,
            visible,
            layer,
            roots: Vec::new(),
            entity_map: EntityMap::new(),
            load_error: None,
            time: SceneTime::new(),
            environment_3d: SceneEnvironment::default(),
            ambient_2d: AmbientLight2d::default(),
            resources: SceneResources::new(),
        }
    }

    /// Returns `true` if entities in this scene should carry [`super::SceneSimulating`].
    #[inline]
    #[must_use]
    pub const fn should_simulate(&self) -> bool {
        matches!(self.state, SceneState::Active)
    }

    /// Returns `true` if entities in this scene should carry [`super::SceneVisible`].
    #[inline]
    #[must_use]
    pub const fn should_render(&self) -> bool {
        self.visible && matches!(self.state, SceneState::Active | SceneState::Paused)
    }
}
