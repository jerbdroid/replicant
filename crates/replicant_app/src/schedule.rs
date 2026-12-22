//! Schedule phases, `SystemSet` ordering, fluent system configuration, and
//! compilation to [`cerberus::scheduler::Schedule`].

use std::any::{Any, TypeId};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use cerberus::ecs::{CommandQueue, UnsafeWorldCell};
use cerberus::scheduler::{
    AccessConflict, IntoMainThreadSystem, IntoRunCondition, IntoSystem, RawSystemAccess,
    RunCondition, Schedule, ScheduleBuilder, System, SystemError, SystemId, SystemOutcome,
    TaskPool,
};

use crate::error::AppError;

/// Top-level lifecycle schedule phases managed by [`App`](crate::App).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScheduleLabel {
    /// Runs once before frame 0 (after [`Plugin::finish`](crate::Plugin::finish)),
    /// followed by [`Time::reset_clock`](crate::Time::reset_clock).
    Startup,
    /// Runs once at the beginning of each frame (OS events, windowing, input,
    /// async I/O & hot-reload polling). Can short-circuit the frame on exit.
    PreUpdate,
    /// Runs `0..=max_steps_per_frame` times per frame driven by [`FixedTime`](crate::FixedTime).
    FixedUpdate,
    /// Runs once per frame for variable-timestep gameplay and simulation.
    Update,
    /// Runs once per frame after [`Update`](Self::Update) for asset commits,
    /// scene/prefab spawning, transform propagation, bounds, and spatial indexing.
    PostUpdate,
    /// Runs once per frame after [`PostUpdate`](Self::PostUpdate) for draw-list
    /// clearing, extraction, GPU uploads, compilation, and viewport submission.
    Render,
    /// Runs once after the frame loop exits, **before** plugin `cleanup()` hooks
    /// tear down GPU and window resources.
    Shutdown,
}

impl ScheduleLabel {
    /// Human-readable schedule name passed to [`ScheduleBuilder::with_name`].
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Startup => "Startup",
            Self::PreUpdate => "PreUpdate",
            Self::FixedUpdate => "FixedUpdate",
            Self::Update => "Update",
            Self::PostUpdate => "PostUpdate",
            Self::Render => "Render",
            Self::Shutdown => "Shutdown",
        }
    }
}

/// Marker trait for user- and engine-defined system set labels.
///
/// Implement this on any `#[derive(Debug, Clone, PartialEq, Eq, Hash)]` enum or
/// unit struct to group and order systems across decoupled plugins without
/// passing [`SystemId`]s around.
pub trait SystemSet: Hash + Eq + fmt::Debug + Clone + Send + Sync + 'static {}

/// Standard system sets for [`ScheduleLabel::PreUpdate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PreUpdateSet {
    /// Pump native OS / platform events into Cerberus event channels.
    PlatformPump,
    /// Handle window close, resize, and DPI change events.
    WindowEvents,
    /// Process input actions (e.g. quit action, time controls).
    Input,
    /// Poll async VFS I/O completions and filesystem change notifications.
    IoPoll,
    /// Dispatch asset hot-reload notifications.
    AssetHotReload,
}
impl SystemSet for PreUpdateSet {}

/// Standard system sets for [`ScheduleLabel::FixedUpdate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FixedUpdateSet {
    /// Pre-physics setup and input sampling for fixed ticks.
    PrePhysics,
    /// Primary fixed-timestep simulation / physics step.
    Simulation,
    /// Post-simulation cleanup and state synchronization.
    PostSimulation,
}
impl SystemSet for FixedUpdateSet {}

/// Standard system sets for [`ScheduleLabel::Update`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UpdateSet {
    /// Default variable-timestep gameplay systems.
    Gameplay,
}
impl SystemSet for UpdateSet {}

/// Standard system sets for [`ScheduleLabel::PostUpdate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PostUpdateSet {
    /// Advance `AssetServer` and commit decoded CPU/GPU assets.
    AssetCommit,
    /// Spawn pending scenes/prefabs and apply prefab hot-reloads.
    SceneSpawn,
    /// Propagate local `Transform` hierarchies into `GlobalTransform`.
    TransformPropagate,
    /// Update `WorldBounds` and spatial acceleration structures (e.g. BVH4).
    BoundsAndSpatial,
}
impl SystemSet for PostUpdateSet {}

/// Standard system sets for [`ScheduleLabel::Render`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RenderSet {
    /// Clear per-frame draw lists while preserving capacity.
    Clear,
    /// Extract visible scene geometry and lighting into staging buffers.
    Extract,
    /// Upload staged instance and lighting data to GPU buffers.
    Upload,
    /// Compile Tier 1 high-level draw lists into Tier 2 draw packets.
    Compile,
    /// Record and submit the `RenderGraph` / viewport presentation pass.
    Submit,
}
impl SystemSet for RenderSet {}

// ---------------------------------------------------------------------------
// Type-erased SystemSetKey
// ---------------------------------------------------------------------------

trait DynSystemSet: Send + Sync + 'static {
    fn as_any(&self) -> &dyn Any;
    fn dyn_type_id(&self) -> TypeId;
    fn dyn_hash(&self, state: &mut dyn Hasher);
    fn dyn_eq(&self, other: &dyn DynSystemSet) -> bool;
    fn debug_label(&self) -> String;
}

impl<T: SystemSet> DynSystemSet for T {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn dyn_type_id(&self) -> TypeId {
        TypeId::of::<T>()
    }

    fn dyn_hash(&self, mut state: &mut dyn Hasher) {
        TypeId::of::<T>().hash(&mut state);
        self.hash(&mut state);
    }

    fn dyn_eq(&self, other: &dyn DynSystemSet) -> bool {
        if self.dyn_type_id() != other.dyn_type_id() {
            return false;
        }
        other
            .as_any()
            .downcast_ref::<T>()
            .is_some_and(|rhs| self == rhs)
    }

    fn debug_label(&self) -> String {
        format!("{self:?}")
    }
}

/// Type-erased, hashable key representing a [`SystemSet`] value.
#[derive(Clone)]
pub struct SystemSetKey(Arc<dyn DynSystemSet>);

impl SystemSetKey {
    /// Wraps a concrete [`SystemSet`] into a [`SystemSetKey`].
    #[must_use]
    pub fn new<S: SystemSet>(set: S) -> Self {
        Self(Arc::new(set))
    }

    /// Returns a human-readable debug label for diagnostics.
    #[must_use]
    pub fn label(&self) -> String {
        self.0.debug_label()
    }
}

impl PartialEq for SystemSetKey {
    fn eq(&self, other: &Self) -> bool {
        self.0.dyn_eq(other.0.as_ref())
    }
}

impl Eq for SystemSetKey {}

impl Hash for SystemSetKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.dyn_hash(state);
    }
}

impl fmt::Debug for SystemSetKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0.debug_label())
    }
}

// ---------------------------------------------------------------------------
// Cerberus System / RunCondition boxing wrappers
// ---------------------------------------------------------------------------

struct BoxedSystem(Box<dyn System>);

impl System for BoxedSystem {
    #[inline]
    fn name(&self) -> &str {
        self.0.name()
    }

    #[inline]
    fn access(&self) -> Result<RawSystemAccess, AccessConflict> {
        self.0.access()
    }

    #[inline]
    unsafe fn run(&mut self, cell: UnsafeWorldCell<'_>, cmds: &mut CommandQueue) {
        // SAFETY: Forwarded with identical access invariants.
        unsafe { self.0.run(cell, cmds) };
    }

    #[inline]
    unsafe fn run_fallible(
        &mut self,
        cell: UnsafeWorldCell<'_>,
        cmds: &mut CommandQueue,
    ) -> Result<SystemOutcome, SystemError> {
        // SAFETY: Forwarded with identical access invariants.
        unsafe { self.0.run_fallible(cell, cmds) }
    }

    #[inline]
    unsafe fn flush_deferred(&mut self, cell: UnsafeWorldCell<'_>) {
        // SAFETY: Forwarded with identical deferred-write invariants.
        unsafe { self.0.flush_deferred(cell) };
    }

    #[inline]
    fn clear_deferred(&mut self) {
        self.0.clear_deferred();
    }
}

struct BoxedRunCondition(Box<dyn RunCondition>);

impl RunCondition for BoxedRunCondition {
    #[inline]
    fn name(&self) -> &str {
        self.0.name()
    }

    #[inline]
    fn access(&self) -> Result<RawSystemAccess, AccessConflict> {
        self.0.access()
    }

    #[inline]
    unsafe fn evaluate(&mut self, cell: UnsafeWorldCell<'_>, cmds: &mut CommandQueue) -> bool {
        // SAFETY: Forwarded with identical access invariants.
        unsafe { self.0.evaluate(cell, cmds) }
    }
}

struct SystemCondition {
    condition: Box<dyn RunCondition>,
    skip_subgraph_on_false: bool,
}

// ---------------------------------------------------------------------------
// SystemConfig / SystemConfigs / IntoSystemConfigs
// ---------------------------------------------------------------------------

/// Configuration for a single system to be registered in a schedule.
pub struct SystemConfig {
    system: Box<dyn System>,
    sets: Vec<SystemSetKey>,
    before_sets: Vec<SystemSetKey>,
    after_sets: Vec<SystemSetKey>,
    conditions: Vec<SystemCondition>,
    weight: Option<u32>,
    pin_main_thread: bool,
}

impl SystemConfig {
    /// Creates a `SystemConfig` from any Cerberus [`IntoSystem`].
    #[must_use]
    pub fn new<M>(system: impl IntoSystem<M>) -> Self {
        Self {
            system: Box::new(system.into_system()),
            sets: Vec::new(),
            before_sets: Vec::new(),
            after_sets: Vec::new(),
            conditions: Vec::new(),
            weight: None,
            pin_main_thread: false,
        }
    }

    /// Creates a `SystemConfig` from a `!Send` (or `Send`) main-thread system.
    #[must_use]
    pub fn new_main_thread<M>(system: impl IntoMainThreadSystem<M>) -> Self {
        Self {
            system: Box::new(system.into_main_thread_system()),
            sets: Vec::new(),
            before_sets: Vec::new(),
            after_sets: Vec::new(),
            conditions: Vec::new(),
            weight: None,
            pin_main_thread: true,
        }
    }
}

/// Converts a `!Send` (or `Send`) closure/system into a calling-thread-pinned
/// [`SystemConfig`] that composes with `.in_set(...)`, `.before(...)`, `.chain()`, etc.
#[must_use]
pub fn main_thread_system<M>(system: impl IntoMainThreadSystem<M>) -> SystemConfig {
    SystemConfig::new_main_thread(system)
}

/// Single-system fluent modifiers (including `run_if` predicates, which are
/// non-cloneable and therefore attach to a specific system).
pub trait IntoSystemConfig<Marker>: Sized {
    /// Converts `self` into a [`SystemConfig`].
    fn into_system_config(self) -> SystemConfig;

    /// Attaches a [`RunCondition`] predicate evaluated before this system runs.
    /// When `false`, only this system is skipped.
    #[must_use]
    fn run_if<CM>(self, condition: impl IntoRunCondition<CM>) -> SystemConfig {
        let mut cfg = self.into_system_config();
        cfg.conditions.push(SystemCondition {
            condition: Box::new(condition.into_run_condition()),
            skip_subgraph_on_false: false,
        });
        cfg
    }

    /// Attaches a [`RunCondition`] predicate that skips **both** this system
    /// and its downstream subgraph when `false`.
    #[must_use]
    fn run_if_or_skip_subgraph<CM>(self, condition: impl IntoRunCondition<CM>) -> SystemConfig {
        let mut cfg = self.into_system_config();
        cfg.conditions.push(SystemCondition {
            condition: Box::new(condition.into_run_condition()),
            skip_subgraph_on_false: true,
        });
        cfg
    }
}

/// Marker for [`IntoSystemConfig`] / [`IntoSystemConfigs`] blanket impls.
pub struct IsSingleSystem;
/// Marker for [`SystemConfig`] / [`SystemConfigs`] direct impls.
pub struct IsSystemConfig;
/// Marker for tuple impls of [`IntoSystemConfigs`].
pub struct IsSystemTuple;

impl<M, S: IntoSystem<M>> IntoSystemConfig<(IsSingleSystem, M)> for S {
    #[inline]
    fn into_system_config(self) -> SystemConfig {
        SystemConfig::new(self)
    }
}

impl IntoSystemConfig<IsSystemConfig> for SystemConfig {
    #[inline]
    fn into_system_config(self) -> SystemConfig {
        self
    }
}

/// A collection of configured systems and internal ordering edges (e.g. from `.chain()`).
pub struct SystemConfigs {
    pub(crate) systems: Vec<SystemConfig>,
    pub(crate) internal_edges: Vec<(usize, usize)>,
}

impl SystemConfigs {
    fn from_single(cfg: SystemConfig) -> Self {
        Self {
            systems: vec![cfg],
            internal_edges: Vec::new(),
        }
    }

    fn merge(mut self, other: Self) -> Self {
        let offset = self.systems.len();
        self.systems.extend(other.systems);
        self.internal_edges
            .extend(other.internal_edges.into_iter().map(|(a, b)| (a + offset, b + offset)));
        self
    }
}

/// Conversion and fluent modifier trait for registering one or more systems in
/// [`App::add_systems`](crate::App::add_systems).
pub trait IntoSystemConfigs<Marker>: Sized {
    /// Converts `self` into a [`SystemConfigs`] batch.
    fn into_system_configs(self) -> SystemConfigs;

    /// Adds all systems in this batch to `set`.
    #[must_use]
    fn in_set(self, set: impl SystemSet) -> SystemConfigs {
        let key = SystemSetKey::new(set);
        let mut configs = self.into_system_configs();
        for sys in &mut configs.systems {
            sys.sets.push(key.clone());
        }
        configs
    }

    /// Orders all systems in this batch strictly before `set`.
    #[must_use]
    fn before(self, set: impl SystemSet) -> SystemConfigs {
        let key = SystemSetKey::new(set);
        let mut configs = self.into_system_configs();
        for sys in &mut configs.systems {
            sys.before_sets.push(key.clone());
        }
        configs
    }

    /// Orders all systems in this batch strictly after `set`.
    #[must_use]
    fn after(self, set: impl SystemSet) -> SystemConfigs {
        let key = SystemSetKey::new(set);
        let mut configs = self.into_system_configs();
        for sys in &mut configs.systems {
            sys.after_sets.push(key.clone());
        }
        configs
    }

    /// Orders all systems in this batch sequentially in registration order:
    /// `s[0] -> s[1] -> ... -> s[n-1]`.
    #[must_use]
    fn chain(self) -> SystemConfigs {
        let mut configs = self.into_system_configs();
        for i in 1..configs.systems.len() {
            configs.internal_edges.push((i - 1, i));
        }
        configs
    }

    /// Assigns a Cerberus critical-path scheduling weight (`>= 1`) to all
    /// systems in this batch.
    #[must_use]
    fn weight(self, weight: u32) -> SystemConfigs {
        let mut configs = self.into_system_configs();
        for sys in &mut configs.systems {
            sys.weight = Some(weight.max(1));
        }
        configs
    }

    /// Pins all systems in this batch to execute strictly on the main thread.
    #[must_use]
    fn on_main_thread(self) -> SystemConfigs {
        let mut configs = self.into_system_configs();
        for sys in &mut configs.systems {
            sys.pin_main_thread = true;
        }
        configs
    }
}

impl<M, S: IntoSystem<M>> IntoSystemConfigs<(IsSingleSystem, M)> for S {
    #[inline]
    fn into_system_configs(self) -> SystemConfigs {
        SystemConfigs::from_single(SystemConfig::new(self))
    }
}

impl IntoSystemConfigs<IsSystemConfig> for SystemConfig {
    #[inline]
    fn into_system_configs(self) -> SystemConfigs {
        SystemConfigs::from_single(self)
    }
}

impl IntoSystemConfigs<IsSystemConfig> for SystemConfigs {
    #[inline]
    fn into_system_configs(self) -> SystemConfigs {
        self
    }
}

macro_rules! impl_into_system_configs_tuple {
    ($(($T:ident, $M:ident, $idx:tt)),+) => {
        impl<$($T, $M),+> IntoSystemConfigs<(IsSystemTuple, ($($M,)+))> for ($($T,)+)
        where
            $($T: IntoSystemConfigs<$M>,)+
        {
            fn into_system_configs(self) -> SystemConfigs {
                let mut acc = SystemConfigs {
                    systems: Vec::new(),
                    internal_edges: Vec::new(),
                };
                $(
                    acc = acc.merge(self.$idx.into_system_configs());
                )+
                acc
            }
        }
    };
}

impl_into_system_configs_tuple!((S0, M0, 0));
impl_into_system_configs_tuple!((S0, M0, 0), (S1, M1, 1));
impl_into_system_configs_tuple!((S0, M0, 0), (S1, M1, 1), (S2, M2, 2));
impl_into_system_configs_tuple!((S0, M0, 0), (S1, M1, 1), (S2, M2, 2), (S3, M3, 3));
impl_into_system_configs_tuple!((S0, M0, 0), (S1, M1, 1), (S2, M2, 2), (S3, M3, 3), (S4, M4, 4));
impl_into_system_configs_tuple!((S0, M0, 0), (S1, M1, 1), (S2, M2, 2), (S3, M3, 3), (S4, M4, 4), (S5, M5, 5));
impl_into_system_configs_tuple!((S0, M0, 0), (S1, M1, 1), (S2, M2, 2), (S3, M3, 3), (S4, M4, 4), (S5, M5, 5), (S6, M6, 6));
impl_into_system_configs_tuple!((S0, M0, 0), (S1, M1, 1), (S2, M2, 2), (S3, M3, 3), (S4, M4, 4), (S5, M5, 5), (S6, M6, 6), (S7, M7, 7));
impl_into_system_configs_tuple!((S0, M0, 0), (S1, M1, 1), (S2, M2, 2), (S3, M3, 3), (S4, M4, 4), (S5, M5, 5), (S6, M6, 6), (S7, M7, 7), (S8, M8, 8));
impl_into_system_configs_tuple!((S0, M0, 0), (S1, M1, 1), (S2, M2, 2), (S3, M3, 3), (S4, M4, 4), (S5, M5, 5), (S6, M6, 6), (S7, M7, 7), (S8, M8, 8), (S9, M9, 9));
impl_into_system_configs_tuple!((S0, M0, 0), (S1, M1, 1), (S2, M2, 2), (S3, M3, 3), (S4, M4, 4), (S5, M5, 5), (S6, M6, 6), (S7, M7, 7), (S8, M8, 8), (S9, M9, 9), (S10, M10, 10));
impl_into_system_configs_tuple!((S0, M0, 0), (S1, M1, 1), (S2, M2, 2), (S3, M3, 3), (S4, M4, 4), (S5, M5, 5), (S6, M6, 6), (S7, M7, 7), (S8, M8, 8), (S9, M9, 9), (S10, M10, 10), (S11, M11, 11));

// ---------------------------------------------------------------------------
// SystemSetConfig / SystemSetConfigs / IntoSystemSetConfigs
// ---------------------------------------------------------------------------

/// Configuration for a single [`SystemSet`] within a schedule.
#[derive(Clone)]
pub struct SystemSetConfig {
    key: SystemSetKey,
    parent_sets: Vec<SystemSetKey>,
    before_sets: Vec<SystemSetKey>,
    after_sets: Vec<SystemSetKey>,
}

impl SystemSetConfig {
    #[must_use]
    fn new(set: impl SystemSet) -> Self {
        Self {
            key: SystemSetKey::new(set),
            parent_sets: Vec::new(),
            before_sets: Vec::new(),
            after_sets: Vec::new(),
        }
    }
}

/// A batch of configured [`SystemSet`]s for [`App::configure_sets`](crate::App::configure_sets).
#[derive(Clone, Default)]
pub struct SystemSetConfigs {
    pub(crate) sets: Vec<SystemSetConfig>,
}

impl SystemSetConfigs {
    fn from_single(cfg: SystemSetConfig) -> Self {
        Self { sets: vec![cfg] }
    }

    fn merge(mut self, other: Self) -> Self {
        self.sets.extend(other.sets);
        self
    }
}

/// Conversion and fluent ordering trait for [`App::configure_sets`](crate::App::configure_sets).
pub trait IntoSystemSetConfigs: Sized {
    /// Converts `self` into a [`SystemSetConfigs`] batch.
    fn into_set_configs(self) -> SystemSetConfigs;

    /// Nests all sets in this batch inside `parent` (members of a child set
    /// inherit membership in `parent`).
    #[must_use]
    fn in_set(self, parent: impl SystemSet) -> SystemSetConfigs {
        let key = SystemSetKey::new(parent);
        let mut configs = self.into_set_configs();
        for cfg in &mut configs.sets {
            cfg.parent_sets.push(key.clone());
        }
        configs
    }

    /// Orders all sets in this batch strictly before `other`.
    #[must_use]
    fn before(self, other: impl SystemSet) -> SystemSetConfigs {
        let key = SystemSetKey::new(other);
        let mut configs = self.into_set_configs();
        for cfg in &mut configs.sets {
            cfg.before_sets.push(key.clone());
        }
        configs
    }

    /// Orders all sets in this batch strictly after `other`.
    #[must_use]
    fn after(self, other: impl SystemSet) -> SystemSetConfigs {
        let key = SystemSetKey::new(other);
        let mut configs = self.into_set_configs();
        for cfg in &mut configs.sets {
            cfg.after_sets.push(key.clone());
        }
        configs
    }

    /// Orders all sets in this batch sequentially: `set[0] -> set[1] -> ... -> set[n-1]`.
    #[must_use]
    fn chain(self) -> SystemSetConfigs {
        let mut configs = self.into_set_configs();
        for i in 1..configs.sets.len() {
            let next_key = configs.sets[i].key.clone();
            configs.sets[i - 1].before_sets.push(next_key);
        }
        configs
    }
}

impl<S: SystemSet> IntoSystemSetConfigs for S {
    #[inline]
    fn into_set_configs(self) -> SystemSetConfigs {
        SystemSetConfigs::from_single(SystemSetConfig::new(self))
    }
}

impl IntoSystemSetConfigs for SystemSetConfig {
    #[inline]
    fn into_set_configs(self) -> SystemSetConfigs {
        SystemSetConfigs::from_single(self)
    }
}

impl IntoSystemSetConfigs for SystemSetConfigs {
    #[inline]
    fn into_set_configs(self) -> SystemSetConfigs {
        self
    }
}

macro_rules! impl_into_set_configs_tuple {
    ($(($T:ident, $idx:tt)),+) => {
        impl<$($T),+> IntoSystemSetConfigs for ($($T,)+)
        where
            $($T: IntoSystemSetConfigs,)+
        {
            fn into_set_configs(self) -> SystemSetConfigs {
                let mut acc = SystemSetConfigs::default();
                $(
                    acc = acc.merge(self.$idx.into_set_configs());
                )+
                acc
            }
        }
    };
}

impl_into_set_configs_tuple!((S0, 0));
impl_into_set_configs_tuple!((S0, 0), (S1, 1));
impl_into_set_configs_tuple!((S0, 0), (S1, 1), (S2, 2));
impl_into_set_configs_tuple!((S0, 0), (S1, 1), (S2, 2), (S3, 3));
impl_into_set_configs_tuple!((S0, 0), (S1, 1), (S2, 2), (S3, 3), (S4, 4));
impl_into_set_configs_tuple!((S0, 0), (S1, 1), (S2, 2), (S3, 3), (S4, 4), (S5, 5));
impl_into_set_configs_tuple!((S0, 0), (S1, 1), (S2, 2), (S3, 3), (S4, 4), (S5, 5), (S6, 6));
impl_into_set_configs_tuple!((S0, 0), (S1, 1), (S2, 2), (S3, 3), (S4, 4), (S5, 5), (S6, 6), (S7, 7));
impl_into_set_configs_tuple!((S0, 0), (S1, 1), (S2, 2), (S3, 3), (S4, 4), (S5, 5), (S6, 6), (S7, 7), (S8, 8));
impl_into_set_configs_tuple!((S0, 0), (S1, 1), (S2, 2), (S3, 3), (S4, 4), (S5, 5), (S6, 6), (S7, 7), (S8, 8), (S9, 9));
impl_into_set_configs_tuple!((S0, 0), (S1, 1), (S2, 2), (S3, 3), (S4, 4), (S5, 5), (S6, 6), (S7, 7), (S8, 8), (S9, 9), (S10, 10));
impl_into_set_configs_tuple!((S0, 0), (S1, 1), (S2, 2), (S3, 3), (S4, 4), (S5, 5), (S6, 6), (S7, 7), (S8, 8), (S9, 9), (S10, 10), (S11, 11));

// ---------------------------------------------------------------------------
// ScheduleGraph -> cerberus::Schedule lowering
// ---------------------------------------------------------------------------

/// Uncompiled schedule graph storing registered systems, sets, and ordering edges.
#[derive(Default)]
pub(crate) struct ScheduleGraph {
    systems: Vec<SystemConfig>,
    direct_edges: Vec<(usize, usize)>,
    set_configs: Vec<SystemSetConfig>,
}

impl ScheduleGraph {
    pub(crate) fn add_systems(&mut self, configs: SystemConfigs) {
        let offset = self.systems.len();
        self.systems.extend(configs.systems);
        self.direct_edges
            .extend(configs.internal_edges.into_iter().map(|(a, b)| (a + offset, b + offset)));
    }

    pub(crate) fn configure_sets(&mut self, configs: SystemSetConfigs) {
        self.set_configs.extend(configs.sets);
    }

    /// Compiles this graph into a [`cerberus::scheduler::Schedule`] attached to `pool`.
    ///
    /// Returns `Ok(None)` if no systems were registered in this schedule.
    pub(crate) fn compile(
        self,
        label: ScheduleLabel,
        pool: TaskPool,
    ) -> Result<Option<Schedule>, AppError> {
        if self.systems.is_empty() {
            return Ok(None);
        }

        // 1. Collect all known sets, parent relationships, and set-to-set ordering edges.
        let mut all_sets: HashSet<SystemSetKey> = HashSet::new();
        let mut set_parents: HashMap<SystemSetKey, HashSet<SystemSetKey>> = HashMap::new();
        let mut set_before: HashMap<SystemSetKey, HashSet<SystemSetKey>> = HashMap::new();

        for sc in &self.set_configs {
            all_sets.insert(sc.key.clone());
            for parent in &sc.parent_sets {
                all_sets.insert(parent.clone());
                set_parents
                    .entry(sc.key.clone())
                    .or_default()
                    .insert(parent.clone());
            }
            for target in &sc.before_sets {
                all_sets.insert(target.clone());
                set_before
                    .entry(sc.key.clone())
                    .or_default()
                    .insert(target.clone());
            }
            for source in &sc.after_sets {
                all_sets.insert(source.clone());
                set_before
                    .entry(source.clone())
                    .or_default()
                    .insert(sc.key.clone());
            }
        }

        for sys in &self.systems {
            for s in &sys.sets {
                all_sets.insert(s.clone());
            }
            for s in &sys.before_sets {
                all_sets.insert(s.clone());
            }
            for s in &sys.after_sets {
                all_sets.insert(s.clone());
            }
        }

        // 2. Validate set-ordering DAG & compute transitive closure so empty
        //    intermediate sets (A -> Empty -> C) still enforce A -> C.
        let (reachable_after, reachable_before) =
            compute_set_transitive_closure(label, &all_sets, &set_before)?;

        // 3. Validate parent-set hierarchy is acyclic and compute full ancestor
        //    closure for nested sets.
        let (ancestors, _) = compute_set_transitive_closure(label, &all_sets, &set_parents)?;

        // 4. Register every system into Cerberus ScheduleBuilder.
        let mut builder = Schedule::builder();
        builder.with_name(label.name()).with_pool(pool);

        let mut system_ids = Vec::with_capacity(self.systems.len());
        let mut set_members: HashMap<SystemSetKey, Vec<SystemId>> = HashMap::new();
        let mut sys_before_sets: Vec<(SystemId, Vec<SystemSetKey>)> =
            Vec::with_capacity(self.systems.len());
        let mut sys_after_sets: Vec<(SystemId, Vec<SystemSetKey>)> =
            Vec::with_capacity(self.systems.len());

        for cfg in self.systems {
            let id = builder.add_system(BoxedSystem(cfg.system));
            if cfg.pin_main_thread {
                builder.pin_to_main_thread(id);
            }
            if let Some(w) = cfg.weight {
                builder.with_weight(id, w);
            }
            for cond in cfg.conditions {
                if cond.skip_subgraph_on_false {
                    builder.run_if_or_skip_subgraph(id, BoxedRunCondition(cond.condition));
                } else {
                    builder.run_if(id, BoxedRunCondition(cond.condition));
                }
            }

            // Record membership in direct sets AND all ancestor sets.
            let mut effective_sets: HashSet<SystemSetKey> = HashSet::new();
            for s in cfg.sets {
                effective_sets.insert(s.clone());
                if let Some(anc) = ancestors.get(&s) {
                    for parent in anc {
                        effective_sets.insert(parent.clone());
                    }
                }
            }
            for s in effective_sets {
                set_members.entry(s).or_default().push(id);
            }

            sys_before_sets.push((id, cfg.before_sets));
            sys_after_sets.push((id, cfg.after_sets));
            system_ids.push(id);
        }

        // 5. Lower all direct, set-to-set, and system-to-set ordering constraints.
        let mut emitted: HashSet<(SystemId, SystemId)> = HashSet::new();
        let mut emit_edge = |u: SystemId, v: SystemId, b: &mut ScheduleBuilder| {
            if u != v && emitted.insert((u, v)) {
                b.before(u, v);
            }
        };

        // Direct edges (from `.chain()`).
        for (a, b) in self.direct_edges {
            emit_edge(system_ids[a], system_ids[b], &mut builder);
        }

        // Transitive set-to-set edges: A ->* B implies every u in A before every v in B.
        for (set_a, after_sets) in &reachable_after {
            let Some(members_a) = set_members.get(set_a) else {
                continue;
            };
            for set_b in after_sets {
                let Some(members_b) = set_members.get(set_b) else {
                    continue;
                };
                for &u in members_a {
                    for &v in members_b {
                        emit_edge(u, v, &mut builder);
                    }
                }
            }
        }

        // System `.before(set_target)` -> u before every member of set_target
        // and any set transitively after set_target.
        for (u, targets) in sys_before_sets {
            for target in targets {
                if let Some(members) = set_members.get(&target) {
                    for &v in members {
                        emit_edge(u, v, &mut builder);
                    }
                }
                if let Some(downstream) = reachable_after.get(&target) {
                    for ds in downstream {
                        if let Some(members) = set_members.get(ds) {
                            for &v in members {
                                emit_edge(u, v, &mut builder);
                            }
                        }
                    }
                }
            }
        }

        // System `.after(set_source)` -> every member of set_source (and any set
        // transitively before set_source) before v.
        for (v, sources) in sys_after_sets {
            for source in sources {
                if let Some(members) = set_members.get(&source) {
                    for &u in members {
                        emit_edge(u, v, &mut builder);
                    }
                }
                if let Some(upstream) = reachable_before.get(&source) {
                    for us in upstream {
                        if let Some(members) = set_members.get(us) {
                            for &u in members {
                                emit_edge(u, v, &mut builder);
                            }
                        }
                    }
                }
            }
        }

        builder
            .build()
            .map(Some)
            .map_err(|source| AppError::ScheduleBuild {
                schedule: label,
                source,
            })
    }
}

type SetAdjacencyMap = HashMap<SystemSetKey, HashSet<SystemSetKey>>;

/// Validates that `edges` over `nodes` is acyclic via Kahn's algorithm and
/// returns `(reachable_forward, reachable_backward)`.
fn compute_set_transitive_closure(
    label: ScheduleLabel,
    nodes: &HashSet<SystemSetKey>,
    edges: &SetAdjacencyMap,
) -> Result<(SetAdjacencyMap, SetAdjacencyMap), AppError> {
    let mut in_degree: HashMap<SystemSetKey, usize> =
        nodes.iter().map(|k| (k.clone(), 0usize)).collect();
    for (src, dsts) in edges {
        for dst in dsts {
            if src == dst {
                return Err(AppError::SetCycle {
                    schedule: label,
                    sets: vec![src.label()],
                });
            }
            *in_degree.entry(dst.clone()).or_insert(0) += 1;
        }
    }

    let mut queue: VecDeque<SystemSetKey> = in_degree
        .iter()
        .filter(|(_, deg)| **deg == 0)
        .map(|(k, _)| k.clone())
        .collect();
    let mut topo_order = Vec::with_capacity(nodes.len());

    while let Some(u) = queue.pop_front() {
        topo_order.push(u.clone());
        if let Some(dsts) = edges.get(&u) {
            for v in dsts {
                if let Some(deg) = in_degree.get_mut(v) {
                    *deg -= 1;
                    if *deg == 0 {
                        queue.push_back(v.clone());
                    }
                }
            }
        }
    }

    if topo_order.len() != nodes.len() {
        let mut cyclic: Vec<String> = in_degree
            .into_iter()
            .filter_map(|(k, deg)| (deg > 0).then(|| k.label()))
            .collect();
        cyclic.sort();
        return Err(AppError::SetCycle {
            schedule: label,
            sets: cyclic,
        });
    }

    let mut forward: HashMap<SystemSetKey, HashSet<SystemSetKey>> = HashMap::new();
    for u in topo_order.iter().rev() {
        let mut reach = HashSet::new();
        if let Some(dsts) = edges.get(u) {
            for v in dsts {
                reach.insert(v.clone());
                if let Some(v_reach) = forward.get(v) {
                    reach.extend(v_reach.iter().cloned());
                }
            }
        }
        forward.insert(u.clone(), reach);
    }

    let mut backward: HashMap<SystemSetKey, HashSet<SystemSetKey>> = HashMap::new();
    for (u, dsts) in &forward {
        for v in dsts {
            backward.entry(v.clone()).or_default().insert(u.clone());
        }
    }

    Ok((forward, backward))
}
