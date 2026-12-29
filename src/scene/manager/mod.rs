//! Multi-scene lifecycle manager ([`SceneManager`]) with per-scene isolation layers.

pub mod context;
pub mod isolation;
pub mod lifecycle;

use std::collections::{HashMap, VecDeque};
use std::fmt;

use cerberus::ecs::{Entity, World};
use replicant_assets::{AssetPath, Handle};
use replicant_io::StorageDomain;

pub use context::{SceneContext, SceneResources, SceneState, SceneTime};
pub use isolation::{
    EditorVisibilityFilter, IsolationLayer, IsolationPolicy, LayerAllocator, LayerMask,
    MAX_ISOLATION_LAYERS, OptRes, SceneAssignment, SceneId, SceneMember, SceneSimulating,
    SceneVisible, camera_is_visible, entity_is_simulating, entity_visible_to_layers,
    entity_visible_to_view,
};
pub use lifecycle::{scene_manager_lifecycle_system, scene_manager_tick_time_system};

use crate::scene::hierarchy::spawn_spatial;
use crate::scene::serialization::{
    SceneAsset, SceneDocument, SceneError, SceneTypeRegistry, SpawnMode, SpawnOptions,
    UnknownTypePolicy, spawn_scene,
};
use crate::scene::transform::Transform;

/// Monotonic identifier assigned to every scene transition request in [`SceneManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SceneTransitionId(pub u64);

impl fmt::Display for SceneTransitionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Transition({})", self.0)
    }
}

/// Monotonic identifier for an active Play-In-Editor (PIE) session.
///
/// Attached as a `session_tag` to PIE-originated scene transitions so stopping PIE can
/// cancel in-flight loads and ignore late events belonging to a stopped session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PlaySessionId(pub u64);

/// ECS resource holding the currently active [`PlaySessionId`], if a PIE session is running.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ActivePlaySession(pub Option<PlaySessionId>);

impl ActivePlaySession {
    #[inline]
    #[must_use]
    pub const fn session_tag(&self) -> Option<u64> {
        match self.0 {
            Some(id) => Some(id.0),
            None => None,
        }
    }
}

/// Policy controlling how [`SceneManager`] handles a transition request while another
/// transition is already in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SceneTransitionPolicy {
    /// Reject subsequent transition requests while a transition is in `Loading` or
    /// `TearingDown`, returning [`SceneError::TransitionInProgress`].
    #[default]
    FirstWins,
}

/// Explicit state machine tracking the active scene transition owned by [`SceneManager`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SceneTransitionState {
    #[default]
    Idle,
    /// Target scene and its transitive dependencies are preloading in an isolated
    /// [`SceneState::Inactive`] layer while `from` continues running.
    Loading {
        request_id: SceneTransitionId,
        from: Option<SceneId>,
        to: SceneId,
        target_path: AssetPath,
        session_tag: Option<u64>,
    },
    /// Lifecycle barrier: `from` has been deactivated (removed from active simulation)
    /// while `to` remains `Inactive`, waiting for script `on_destroy` teardown acknowledgement
    /// before destroying `from` and activating `to`.
    TearingDown {
        request_id: SceneTransitionId,
        from: Option<SceneId>,
        to: SceneId,
        target_path: AssetPath,
        session_tag: Option<u64>,
    },
}

impl SceneTransitionState {
    #[inline]
    #[must_use]
    pub const fn is_idle(&self) -> bool {
        matches!(self, Self::Idle)
    }

    #[inline]
    #[must_use]
    pub const fn request_id(&self) -> Option<SceneTransitionId> {
        match self {
            Self::Idle => None,
            Self::Loading { request_id, .. } | Self::TearingDown { request_id, .. } => {
                Some(*request_id)
            }
        }
    }

    #[inline]
    #[must_use]
    pub const fn target_scene(&self) -> Option<SceneId> {
        match self {
            Self::Idle => None,
            Self::Loading { to, .. } | Self::TearingDown { to, .. } => Some(*to),
        }
    }

    #[inline]
    #[must_use]
    pub const fn target_path(&self) -> Option<&AssetPath> {
        match self {
            Self::Idle => None,
            Self::Loading { target_path, .. } | Self::TearingDown { target_path, .. } => {
                Some(target_path)
            }
        }
    }

    #[inline]
    #[must_use]
    pub const fn session_tag(&self) -> Option<u64> {
        match self {
            Self::Idle => None,
            Self::Loading { session_tag, .. } | Self::TearingDown { session_tag, .. } => {
                *session_tag
            }
        }
    }
}

/// Configuration for loading or creating a managed scene via [`SceneManager`].
#[derive(Debug, Clone)]
pub struct SceneLoadOptions {
    /// Optional human-readable scene label (defaults to the asset path or `"Untitled Scene"`).
    pub name: Option<String>,
    /// Isolation layer assignment strategy (default: [`IsolationPolicy::Dedicated`]).
    pub isolation: IsolationPolicy,
    /// When `true` (default), immediately activates the scene once loaded.
    /// Set to `false` for background preloading ([`SceneState::Inactive`]).
    pub activate_on_load: bool,
    /// When `true` (default), marks the scene visible once activated.
    pub visible_on_load: bool,
    /// When `true` (default), loads scene-scoped resources into [`SceneContext`].
    pub load_resources: bool,
    /// Policy for unknown component/resource types encountered during deserialization.
    pub unknown_policy: UnknownTypePolicy,
}

impl Default for SceneLoadOptions {
    fn default() -> Self {
        Self {
            name: None,
            isolation: IsolationPolicy::Dedicated,
            activate_on_load: true,
            visible_on_load: true,
            load_resources: true,
            unknown_policy: UnknownTypePolicy::Error,
        }
    }
}

impl SceneLoadOptions {
    /// Preset for background preloading: allocates a dedicated isolation layer and spawns the
    /// scene in [`SceneState::Inactive`] (hidden and not simulating) until explicitly activated.
    #[must_use]
    pub fn preload() -> Self {
        Self {
            isolation: IsolationPolicy::Dedicated,
            activate_on_load: false,
            visible_on_load: false,
            ..Self::default()
        }
    }

    /// Preset for additive scenes that share an existing [`IsolationLayer`].
    #[must_use]
    pub fn shared_layer(layer: IsolationLayer) -> Self {
        Self {
            isolation: IsolationPolicy::Shared(layer),
            ..Self::default()
        }
    }

    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    #[must_use]
    pub const fn with_isolation(mut self, isolation: IsolationPolicy) -> Self {
        self.isolation = isolation;
        self
    }

    #[must_use]
    pub const fn with_unknown_policy(mut self, policy: UnknownTypePolicy) -> Self {
        self.unknown_policy = policy;
        self
    }
}

/// Lifecycle events emitted by [`scene_manager_lifecycle_system`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SceneEvent {
    Loaded {
        id: SceneId,
        layer: IsolationLayer,
    },
    Activated {
        id: SceneId,
    },
    Paused {
        id: SceneId,
    },
    VisibilityChanged {
        id: SceneId,
        visible: bool,
    },
    Unloaded {
        id: SceneId,
        layer: IsolationLayer,
    },
    LoadFailed {
        id: SceneId,
        error: String,
    },
    TransitionStarted {
        request_id: SceneTransitionId,
        from: Option<SceneId>,
        to: SceneId,
        target_path: AssetPath,
        session_tag: Option<u64>,
    },
    TransitionCompleted {
        request_id: SceneTransitionId,
        from: Option<SceneId>,
        to: SceneId,
        target_path: AssetPath,
        session_tag: Option<u64>,
    },
    TransitionFailed {
        request_id: SceneTransitionId,
        from: Option<SceneId>,
        to: SceneId,
        target_path: AssetPath,
        error: String,
        session_tag: Option<u64>,
    },
    TransitionCancelled {
        request_id: SceneTransitionId,
        from: Option<SceneId>,
        to: SceneId,
        target_path: AssetPath,
        session_tag: Option<u64>,
    },
}

pub(crate) struct PendingSceneLoad {
    pub handle: Handle<SceneAsset>,
    pub options: SceneLoadOptions,
}

pub(crate) enum SceneCommand {
    StartAsyncLoad {
        id: SceneId,
        path: AssetPath,
        options: SceneLoadOptions,
    },
    SetState {
        id: SceneId,
        state: SceneState,
    },
    SetVisible {
        id: SceneId,
        visible: bool,
    },
    Unload {
        id: SceneId,
    },
    TransferEntity {
        entity: Entity,
        target: SceneId,
    },
}

struct SceneSlot {
    generation: u32,
    context: Option<SceneContext>,
}

/// Central ECS resource managing multiple coexisting scenes and their per-scene isolation layers.
pub struct SceneManager {
    /// Slot 0 is reserved for [`SceneId::PERSISTENT`]; managed scenes use slots `1..`.
    slots: Vec<SceneSlot>,
    free_slots: Vec<u32>,
    layers: LayerAllocator,
    pub(crate) active_scene: Option<SceneId>,
    pub(crate) pending_commands: VecDeque<SceneCommand>,
    pub(crate) pending_loads: HashMap<SceneId, PendingSceneLoad>,
    pub(crate) pending_events: Vec<SceneEvent>,
    transition_policy: SceneTransitionPolicy,
    pub(crate) transition_state: SceneTransitionState,
    next_transition_id: u64,
    pub(crate) teardown_barrier_enabled: bool,
    pub(crate) teardown_acked_request: Option<SceneTransitionId>,
}

impl Default for SceneManager {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for SceneManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SceneManager")
            .field("scene_count", &self.scene_count())
            .field("active_scene", &self.active_scene)
            .field("dedicated_layers", &self.layers.active_dedicated_count())
            .field("pending_commands", &self.pending_commands.len())
            .field("pending_loads", &self.pending_loads.len())
            .field("transition_policy", &self.transition_policy)
            .field("transition_state", &self.transition_state)
            .finish()
    }
}

impl SceneManager {
    #[must_use]
    pub fn new() -> Self {
        // Reserve index 0 for SceneId::PERSISTENT.
        let persistent_slot = SceneSlot {
            generation: 0,
            context: None,
        };
        Self {
            slots: vec![persistent_slot],
            free_slots: Vec::new(),
            layers: LayerAllocator::new(),
            active_scene: None,
            pending_commands: VecDeque::new(),
            pending_loads: HashMap::new(),
            pending_events: Vec::new(),
            transition_policy: SceneTransitionPolicy::default(),
            transition_state: SceneTransitionState::Idle,
            next_transition_id: 1,
            teardown_barrier_enabled: false,
            teardown_acked_request: None,
        }
    }

    /// Creates an empty managed scene immediately in [`SceneState::Active`].
    pub fn create_empty(
        &mut self,
        name: impl Into<String>,
        isolation: IsolationPolicy,
    ) -> Result<SceneId, SceneError> {
        let opts = SceneLoadOptions::default()
            .with_name(name)
            .with_isolation(isolation);
        self.create_empty_with_options(opts)
    }

    /// Creates an empty managed scene with explicit [`SceneLoadOptions`].
    pub fn create_empty_with_options(
        &mut self,
        options: SceneLoadOptions,
    ) -> Result<SceneId, SceneError> {
        let layer = self.allocate_layer(options.isolation)?;
        let state = if options.activate_on_load {
            SceneState::Active
        } else {
            SceneState::Inactive
        };
        let visible = options.visible_on_load && options.activate_on_load;
        let name = options
            .name
            .unwrap_or_else(|| "Untitled Scene".to_string());
        let id = self.insert_slot(name, layer, state, visible);
        if state == SceneState::Active {
            self.active_scene = Some(id);
        }
        Ok(id)
    }

    /// Synchronously spawns an in-memory [`SceneDocument`] into a newly created managed scene.
    pub fn spawn_document(
        &mut self,
        world: &mut World,
        registry: &SceneTypeRegistry,
        document: &SceneDocument,
        options: SceneLoadOptions,
    ) -> Result<SceneId, SceneError> {
        let layer = self.allocate_layer(options.isolation)?;
        let state = if options.activate_on_load {
            SceneState::Active
        } else {
            SceneState::Inactive
        };
        let visible = options.visible_on_load && options.activate_on_load;
        let name = options
            .name
            .clone()
            .unwrap_or_else(|| "Untitled Scene".to_string());
        let id = self.insert_slot(name, layer, state, visible);

        let assignment = SceneAssignment::new(id, layer, state.is_simulating(), visible);
        let spawn_opts = SpawnOptions {
            mode: SpawnMode::Additive,
            load_resources: false,
            attach_to_parent: None,
            unknown_policy: options.unknown_policy,
            scene_assignment: Some(assignment),
        };

        match spawn_scene(world, registry, document, &spawn_opts) {
            Ok(spawned) => {
                if let Some(ctx) = self.context_mut(id) {
                    ctx.roots = spawned.roots;
                    ctx.entity_map = spawned.entity_map;
                    if options.load_resources {
                        lifecycle::apply_document_scene_resources(document, ctx);
                    }
                }
                if state == SceneState::Active {
                    self.active_scene = Some(id);
                }
                Ok(id)
            }
            Err(err) => {
                let _ = self.remove_slot(id);
                Err(err)
            }
        }
    }

    /// Allocates a [`SceneId`] and [`IsolationLayer`] immediately in [`SceneState::Loading`] and
    /// queues an asynchronous [`SceneAsset`] load via `AssetServer` on the next
    /// [`scene_manager_lifecycle_system`] tick.
    pub fn load_async(
        &mut self,
        path: impl Into<AssetPath>,
        options: SceneLoadOptions,
    ) -> Result<SceneId, SceneError> {
        let asset_path = path.into();
        let layer = self.allocate_layer(options.isolation)?;
        let name = options
            .name
            .clone()
            .unwrap_or_else(|| asset_path.to_string());
        let id = self.insert_slot(name, layer, SceneState::Loading, false);
        if let Some(ctx) = self.context_mut(id) {
            ctx.source_path = Some(asset_path.clone());
        }
        self.pending_commands.push_back(SceneCommand::StartAsyncLoad {
            id,
            path: asset_path,
            options,
        });
        Ok(id)
    }

    /// Convenience wrapper around [`Self::load_async`] that parses a string asset path
    /// (e.g. `"levels/stage1.rscene.ron"` or `"assets://levels/stage1.rscene.ron"`).
    pub fn load_async_str(
        &mut self,
        path: &str,
        options: SceneLoadOptions,
    ) -> Result<SceneId, SceneError> {
        let asset_path = AssetPath::parse(path)
            .map_err(|e| SceneError::AssetResolution(e.to_string()))?;
        self.load_async(asset_path, options)
    }

    /// Centralized scene asset path validation and normalization.
    ///
    /// Rejects empty paths, absolute OS paths, path traversal (`..`), non-`Assets` storage
    /// domains, and paths not ending in `.rscene.ron`.
    pub fn resolve_scene_path(raw: &str) -> Result<AssetPath, SceneError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(SceneError::InvalidScenePath(
                "scene path cannot be empty".to_string(),
            ));
        }

        let normalized = trimmed.replace('\\', "/");

        // Reject Windows drive-letter paths (e.g. "C:/foo.rscene.ron") or rooted OS paths
        // ("/etc/foo.rscene.ron") while allowing explicit VFS schemes like "assets://...".
        if !normalized.contains("://") {
            if normalized.starts_with('/') {
                return Err(SceneError::InvalidScenePath(format!(
                    "scene path '{raw}' must be relative to the assets root or use 'assets://'"
                )));
            }
            if normalized.as_bytes().get(1) == Some(&b':') {
                return Err(SceneError::InvalidScenePath(format!(
                    "scene path '{raw}' cannot be an absolute filesystem path"
                )));
            }
        }

        let asset_path = AssetPath::parse(&normalized)
            .map_err(|e| SceneError::InvalidScenePath(format!("'{raw}': {e}")))?;

        if asset_path.domain() != StorageDomain::Assets {
            return Err(SceneError::InvalidScenePath(format!(
                "scene path '{raw}' must belong to the 'assets://' domain"
            )));
        }

        let path_str = asset_path.path().as_str();
        if !path_str.to_ascii_lowercase().ends_with(".rscene.ron") {
            return Err(SceneError::InvalidScenePath(format!(
                "scene path '{raw}' must have a '.rscene.ron' extension"
            )));
        }

        Ok(asset_path)
    }

    #[inline]
    #[must_use]
    pub const fn transition_policy(&self) -> SceneTransitionPolicy {
        self.transition_policy
    }

    #[inline]
    pub fn set_transition_policy(&mut self, policy: SceneTransitionPolicy) {
        self.transition_policy = policy;
    }

    #[inline]
    #[must_use]
    pub const fn transition_state(&self) -> &SceneTransitionState {
        &self.transition_state
    }

    #[inline]
    #[must_use]
    pub const fn has_active_transition(&self) -> bool {
        !self.transition_state.is_idle()
    }

    /// Enables or disables the two-step `TearingDown` lifecycle barrier used by `ScriptPlugin`
    /// to ensure all old-scene `on_destroy` callbacks finish before new-scene `on_spawn` runs.
    #[inline]
    pub fn set_teardown_barrier_enabled(&mut self, enabled: bool) {
        self.teardown_barrier_enabled = enabled;
    }

    /// Returns `(request_id, from_scene)` if [`SceneManager`] is currently waiting in
    /// [`SceneTransitionState::TearingDown`] for script teardown acknowledgement.
    #[inline]
    #[must_use]
    pub const fn pending_teardown(&self) -> Option<(SceneTransitionId, Option<SceneId>)> {
        match self.transition_state {
            SceneTransitionState::TearingDown {
                request_id, from, ..
            } => Some((request_id, from)),
            _ => None,
        }
    }

    /// Acknowledges that all script `on_destroy` hooks for the tearing-down transition
    /// `request_id` have executed, allowing [`scene_manager_lifecycle_system`] to finish
    /// destroying the old scene and activating the preloaded target scene.
    pub fn ack_teardown_complete(&mut self, request_id: SceneTransitionId) {
        if let SceneTransitionState::TearingDown {
            request_id: active_id,
            ..
        } = self.transition_state
            && active_id == request_id
        {
            self.teardown_acked_request = Some(request_id);
        }
    }

    /// Requests an atomic, policy-governed scene transition to `to_path`:
    ///
    /// 1. Enforces [`Self::transition_policy`] (under `FirstWins`, rejects requests while another
    ///    transition is in `Loading` or `TearingDown`).
    /// 2. Preloads `to_path` in the background as an isolated [`SceneState::Inactive`] scene
    ///    while `from` keeps running undisturbed.
    /// 3. Once loaded, runs the teardown barrier (deactivating `from`, flushing script
    ///    `on_destroy` when enabled, then unloading `from`—or all other non-persistent scenes
    ///    when `from` is `None`—and activating `to`).
    /// 4. Emits [`SceneEvent::TransitionStarted`] immediately and
    ///    [`SceneEvent::TransitionCompleted`] / [`SceneEvent::TransitionFailed`] /
    ///    [`SceneEvent::TransitionCancelled`] on resolution.
    pub fn request_transition(
        &mut self,
        from: Option<SceneId>,
        to_path: AssetPath,
        mut options: SceneLoadOptions,
        session_tag: Option<u64>,
    ) -> Result<(SceneTransitionId, SceneId), SceneError> {
        match self.transition_policy {
            SceneTransitionPolicy::FirstWins => {
                if !self.transition_state.is_idle() {
                    let active_request_id = self
                        .transition_state
                        .request_id()
                        .map_or(0, |id| id.0);
                    let active_target = self
                        .transition_state
                        .target_path()
                        .map_or_else(String::new, ToString::to_string);
                    return Err(SceneError::TransitionInProgress {
                        active_request_id,
                        active_target,
                    });
                }
            }
        }

        options.activate_on_load = false;
        options.visible_on_load = false;
        let to_id = self.load_async(to_path.clone(), options)?;

        let request_id = SceneTransitionId(self.next_transition_id);
        self.next_transition_id = self.next_transition_id.wrapping_add(1).max(1);
        self.teardown_acked_request = None;
        self.transition_state = SceneTransitionState::Loading {
            request_id,
            from,
            to: to_id,
            target_path: to_path.clone(),
            session_tag,
        };
        self.pending_events.push(SceneEvent::TransitionStarted {
            request_id,
            from,
            to: to_id,
            target_path: to_path,
            session_tag,
        });
        Ok((request_id, to_id))
    }

    /// Validated string-path convenience wrapper around [`Self::request_transition`].
    pub fn request_transition_str(
        &mut self,
        from: Option<SceneId>,
        raw_path: &str,
        options: SceneLoadOptions,
        session_tag: Option<u64>,
    ) -> Result<(SceneTransitionId, SceneId), SceneError> {
        let asset_path = Self::resolve_scene_path(raw_path)?;
        self.request_transition(from, asset_path, options, session_tag)
    }

    /// Cancels an active transition matching `request_id`, unloading its preloading target
    /// scene, resetting [`SceneTransitionState`] to `Idle`, and emitting
    /// [`SceneEvent::TransitionCancelled`].
    pub fn cancel_transition(&mut self, request_id: SceneTransitionId) -> bool {
        if self.transition_state.request_id() != Some(request_id) {
            return false;
        }
        self.cancel_active_transition_inner();
        true
    }

    /// Cancels any active transition whose `session_tag` matches `session_tag` (used when
    /// stopping a Play-In-Editor session mid-load).
    pub fn cancel_transitions_for_session(&mut self, session_tag: u64) -> bool {
        if self.transition_state.session_tag() != Some(session_tag) {
            return false;
        }
        self.cancel_active_transition_inner();
        true
    }

    fn cancel_active_transition_inner(&mut self) {
        let prev = std::mem::replace(&mut self.transition_state, SceneTransitionState::Idle);
        self.teardown_acked_request = None;
        let (request_id, from, to, target_path, session_tag) = match prev {
            SceneTransitionState::Idle => return,
            SceneTransitionState::Loading {
                request_id,
                from,
                to,
                target_path,
                session_tag,
            }
            | SceneTransitionState::TearingDown {
                request_id,
                from,
                to,
                target_path,
                session_tag,
            } => (request_id, from, to, target_path, session_tag),
        };
        self.pending_loads.remove(&to);
        self.unload(to);
        self.pending_events.push(SceneEvent::TransitionCancelled {
            request_id,
            from,
            to,
            target_path,
            session_tag,
        });
    }

    /// Starts an atomic scene transition from `from` to `to_path` using the active
    /// [`SceneTransitionPolicy`].
    pub fn transition(
        &mut self,
        from: SceneId,
        to_path: impl Into<AssetPath>,
        options: SceneLoadOptions,
    ) -> Result<SceneId, SceneError> {
        let (_, to_id) = self.request_transition(Some(from), to_path.into(), options, None)?;
        Ok(to_id)
    }

    /// String-path convenience wrapper around [`Self::transition`].
    pub fn transition_str(
        &mut self,
        from: SceneId,
        to_path: &str,
        options: SceneLoadOptions,
    ) -> Result<SceneId, SceneError> {
        let (_, to_id) = self.request_transition_str(Some(from), to_path, options, None)?;
        Ok(to_id)
    }

    /// Centralized scene-aware entity creation: spawns a new bare entity and stamps
    /// [`SceneMember`], [`SceneSimulating`], and [`SceneVisible`] according to `scene`.
    pub fn spawn_entity(
        &mut self,
        world: &mut World,
        scene: SceneId,
    ) -> Result<Entity, SceneError> {
        if !scene.is_persistent() && !self.is_alive(scene) {
            return Err(SceneError::InvalidScene(scene));
        }
        let entity = world.spawn();
        self.register_entity(world, entity, scene)?;
        Ok(entity)
    }

    /// Centralized scene-aware spatial entity creation: spawns a spatial entity
    /// (`Transform` + `GlobalTransform` + `TransformCache`) and registers it with `scene`.
    pub fn spawn_spatial_in_scene(
        &mut self,
        world: &mut World,
        scene: SceneId,
        transform: Transform,
    ) -> Result<Entity, SceneError> {
        if !scene.is_persistent() && !self.is_alive(scene) {
            return Err(SceneError::InvalidScene(scene));
        }
        let entity = spawn_spatial(world, transform);
        self.register_entity(world, entity, scene)?;
        Ok(entity)
    }

    /// Computes the effective per-frame delta seconds for `member` using its owning scene's
    /// [`SceneTime`] scale/pause state (or `global_time.delta_secs()` for untagged entities).
    #[inline]
    #[must_use]
    pub fn delta_secs_for(
        &self,
        member: Option<&SceneMember>,
        global_time: &replicant_app::Time,
    ) -> f32 {
        let Some(m) = member else {
            return global_time.delta_secs();
        };
        if !m.simulating {
            return 0.0;
        }
        if m.scene.is_persistent() {
            return global_time.delta_secs();
        }
        let Some(ctx) = self.context(m.scene) else {
            return 0.0;
        };
        if !ctx.should_simulate() || ctx.time.is_paused() || ctx.time.scale() <= 0.0 {
            return 0.0;
        }
        (global_time.delta().as_secs_f64() * ctx.time.scale()) as f32
    }

    /// Registers an existing ECS `entity` as a member of `scene`, stamping [`SceneMember`],
    /// [`SceneSimulating`], and [`SceneVisible`] according to `scene`'s current state.
    pub fn register_entity(
        &mut self,
        world: &mut World,
        entity: Entity,
        scene: SceneId,
    ) -> Result<(), SceneError> {
        if !world.is_alive(entity) {
            return Err(SceneError::StaleEntity(entity));
        }
        let (layer, sim, vis) = if scene.is_persistent() {
            (IsolationLayer::DEFAULT, true, true)
        } else {
            let ctx = self
                .context(scene)
                .ok_or(SceneError::InvalidScene(scene))?;
            (ctx.layer, ctx.should_simulate(), ctx.should_render())
        };

        world.register_tag::<SceneSimulating>();
        world.register_tag::<SceneVisible>();
        world.add_component(entity, SceneMember::with_flags(scene, layer, sim, vis))?;
        lifecycle::set_entity_tag::<SceneSimulating>(world, entity, sim);
        lifecycle::set_entity_tag::<SceneVisible>(world, entity, vis);
        if layer != IsolationLayer::DEFAULT {
            if let Some(cam) = world.get_mut::<crate::scene::Camera>(entity)
                && cam.render_layers == LayerMask::DEFAULT
            {
                cam.render_layers = layer.mask();
            }
            if let Some(cam2d) = world.get_mut::<crate::scene::Camera2d>(entity)
                && cam2d.render_layers == LayerMask::DEFAULT
            {
                cam2d.render_layers = layer.mask();
            }
        }

        if let Some(ctx) = self.context_mut(scene)
            && !ctx.roots.contains(&entity)
        {
            ctx.roots.push(entity);
        }
        Ok(())
    }

    /// Queues activation of `id` (sets [`SceneState::Active`] and `visible = true`).
    pub fn activate(&mut self, id: SceneId) {
        self.pending_commands.push_back(SceneCommand::SetState {
            id,
            state: SceneState::Active,
        });
    }

    /// Queues pausing of `id` (freezes simulation & [`SceneTime`] while preserving visibility).
    pub fn pause(&mut self, id: SceneId) {
        self.pending_commands.push_back(SceneCommand::SetState {
            id,
            state: SceneState::Paused,
        });
    }

    /// Queues deactivation of `id` (sets [`SceneState::Inactive`] and `visible = false`).
    pub fn deactivate(&mut self, id: SceneId) {
        self.pending_commands.push_back(SceneCommand::SetState {
            id,
            state: SceneState::Inactive,
        });
    }

    /// Queues a visibility toggle for `id`.
    pub fn set_visible(&mut self, id: SceneId, visible: bool) {
        self.pending_commands
            .push_back(SceneCommand::SetVisible { id, visible });
    }

    /// Queues teardown of `id` (destroys all entities in `id`, drops its [`SceneContext`],
    /// and recycles its [`IsolationLayer`]).
    pub fn unload(&mut self, id: SceneId) {
        if id.is_persistent() {
            return;
        }
        if let Some(ctx) = self.context_mut(id) {
            ctx.state = SceneState::Unloading;
        }
        self.pending_commands
            .push_back(SceneCommand::Unload { id });
    }

    /// Queues transferring `entity` (and its `Children` subtree) into `target` scene.
    pub fn transfer_entity(&mut self, entity: Entity, target: SceneId) {
        self.pending_commands
            .push_back(SceneCommand::TransferEntity { entity, target });
    }

    /// Synchronously transfers `entity` (and its `Children` subtree) into `target` scene.
    pub fn transfer_entity_immediate(
        &mut self,
        world: &mut World,
        entity: Entity,
        target: SceneId,
    ) -> Result<(), SceneError> {
        lifecycle::apply_transfer_entity(world, self, entity, target)
    }

    #[inline]
    #[must_use]
    pub const fn active_scene(&self) -> Option<SceneId> {
        self.active_scene
    }

    pub fn set_active_scene(&mut self, id: Option<SceneId>) {
        if let Some(scene_id) = id
            && !self.is_alive(scene_id)
        {
            return;
        }
        self.active_scene = id;
    }

    #[must_use]
    pub fn is_alive(&self, id: SceneId) -> bool {
        if id.is_persistent() {
            return false;
        }
        self.slots
            .get(id.index as usize)
            .is_some_and(|s| s.generation == id.generation && s.context.is_some())
    }

    #[must_use]
    pub fn state(&self, id: SceneId) -> Option<SceneState> {
        self.context(id).map(|c| c.state)
    }

    #[must_use]
    pub fn layer_of(&self, id: SceneId) -> Option<IsolationLayer> {
        if id.is_persistent() {
            return Some(IsolationLayer::DEFAULT);
        }
        self.context(id).map(|c| c.layer)
    }

    #[must_use]
    pub fn context(&self, id: SceneId) -> Option<&SceneContext> {
        if id.is_persistent() {
            return None;
        }
        self.slots
            .get(id.index as usize)
            .filter(|s| s.generation == id.generation)
            .and_then(|s| s.context.as_ref())
    }

    #[must_use]
    pub fn context_mut(&mut self, id: SceneId) -> Option<&mut SceneContext> {
        if id.is_persistent() {
            return None;
        }
        self.slots
            .get_mut(id.index as usize)
            .filter(|s| s.generation == id.generation)
            .and_then(|s| s.context.as_mut())
    }

    pub fn scenes(&self) -> impl Iterator<Item = &SceneContext> {
        self.slots.iter().filter_map(|s| s.context.as_ref())
    }

    pub fn scenes_mut(&mut self) -> impl Iterator<Item = &mut SceneContext> {
        self.slots.iter_mut().filter_map(|s| s.context.as_mut())
    }

    #[must_use]
    pub fn scene_count(&self) -> usize {
        self.slots.iter().filter(|s| s.context.is_some()).count()
    }

    #[must_use]
    pub fn layer_allocator(&self) -> &LayerAllocator {
        &self.layers
    }

    fn allocate_layer(&mut self, policy: IsolationPolicy) -> Result<IsolationLayer, SceneError> {
        match policy {
            IsolationPolicy::Dedicated => self
                .layers
                .allocate_dedicated()
                .ok_or(SceneError::IsolationLayerExhausted),
            IsolationPolicy::Shared(layer) => {
                self.layers.acquire(layer);
                Ok(layer)
            }
            IsolationPolicy::DefaultLayer => Ok(IsolationLayer::DEFAULT),
        }
    }

    fn insert_slot(
        &mut self,
        name: String,
        layer: IsolationLayer,
        state: SceneState,
        visible: bool,
    ) -> SceneId {
        if let Some(index) = self.free_slots.pop() {
            let slot = &mut self.slots[index as usize];
            let id = SceneId::new(index, slot.generation);
            slot.context = Some(SceneContext::new(id, name, layer, state, visible));
            id
        } else {
            let index = self.slots.len() as u32;
            let id = SceneId::new(index, 1);
            self.slots.push(SceneSlot {
                generation: 1,
                context: Some(SceneContext::new(id, name, layer, state, visible)),
            });
            id
        }
    }

    pub(crate) fn remove_slot(&mut self, id: SceneId) -> Option<IsolationLayer> {
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation != id.generation {
            return None;
        }
        let ctx = slot.context.take()?;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free_slots.push(id.index);
        self.layers.release(ctx.layer);
        Some(ctx.layer)
    }

    pub(crate) fn first_active_scene(&self) -> Option<SceneId> {
        self.scenes()
            .find(|c| c.state == SceneState::Active)
            .map(|c| c.id)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use cerberus::ecs::World;
    use cerberus::events::EventReader;
    use cerberus::scheduler::ResMut;
    use glam::Vec3;
    use replicant_app::{App, PluginGroup, ScheduleLabel};
    use replicant_io::{FileSystem, MemoryBackend, StorageDomain};

    use super::*;
    use crate::plugins::{AssetPlugin, MinimalPlugins, TaskPoolPlugin};
    use crate::scene::{
        AmbientLight2d, Name, Parent, PersistentId, SaveOptions, SceneEnvironment,
        SceneTypeRegistry, Transform, register_builtin_scene_types, save_world_to_ron, set_parent,
        set_parent_cross_scene, spawn_spatial, try_set_parent,
    };

    #[test]
    fn layer_allocator_refcounts_exhaustion_and_recycling() {
        let mut alloc = LayerAllocator::new();
        assert_eq!(alloc.active_dedicated_count(), 0);

        let mut allocated = Vec::new();
        for expected_slot in 1..MAX_ISOLATION_LAYERS {
            let layer = alloc
                .allocate_dedicated()
                .expect("slot should be available");
            assert_eq!(layer.slot() as usize, expected_slot);
            assert_eq!(alloc.refcount(layer), 1);
            allocated.push(layer);
        }
        assert_eq!(alloc.active_dedicated_count(), 63);
        assert!(alloc.allocate_dedicated().is_none());

        // Shared acquire bumps refcount; releasing once keeps slot occupied.
        let shared = allocated[0];
        alloc.acquire(shared);
        assert_eq!(alloc.refcount(shared), 2);
        alloc.release(shared);
        assert_eq!(alloc.refcount(shared), 1);
        assert!(alloc.allocate_dedicated().is_none());

        // Final release recycles the slot.
        alloc.release(shared);
        assert_eq!(alloc.refcount(shared), 0);
        assert_eq!(alloc.allocate_dedicated(), Some(shared));

        // LayerMask bit operations.
        let m1 = allocated[0].mask();
        let m2 = allocated[1].mask();
        let combined = m1 | m2;
        assert!(combined.contains(allocated[0]));
        assert!(combined.contains(allocated[1]));
        assert!(!combined.contains(IsolationLayer::DEFAULT));
        assert!(combined.intersects(m2));
        assert!(!combined.without(allocated[1]).intersects(m2));
    }

    #[test]
    fn hierarchy_enforces_scene_boundaries_and_transfer_migrates_subtree() {
        let mut world = World::new();
        let mut manager = SceneManager::new();

        let scene_a = manager
            .create_empty("SceneA", IsolationPolicy::Dedicated)
            .unwrap();
        let scene_b = manager
            .create_empty_with_options(
                SceneLoadOptions::preload().with_name("SceneB"),
            )
            .unwrap();

        let layer_a = manager.layer_of(scene_a).unwrap();
        let layer_b = manager.layer_of(scene_b).unwrap();
        assert_ne!(layer_a, layer_b);

        let a_root = spawn_spatial(&mut world, Transform::IDENTITY);
        let a_child = spawn_spatial(&mut world, Transform::from_xyz(1.0, 0.0, 0.0));
        let b_root = spawn_spatial(&mut world, Transform::IDENTITY);

        manager.register_entity(&mut world, a_root, scene_a).unwrap();
        manager
            .register_entity(&mut world, a_child, scene_a)
            .unwrap();
        manager.register_entity(&mut world, b_root, scene_b).unwrap();

        // Same-scene parenting succeeds.
        try_set_parent(&mut world, a_child, a_root).unwrap();
        assert_eq!(world.get::<Parent>(a_child), Some(&Parent(a_root)));

        // Cross-scene parenting is rejected by try_set_parent and no-oped by set_parent.
        let err = try_set_parent(&mut world, b_root, a_root).unwrap_err();
        assert!(matches!(
            err,
            SceneError::CrossSceneParenting {
                child,
                child_scene,
                parent,
                parent_scene,
            } if child == b_root && child_scene == scene_b && parent == a_root && parent_scene == scene_a
        ));
        set_parent(&mut world, b_root, a_root).unwrap();
        assert_eq!(world.get::<Parent>(b_root), None);

        // Explicit opt-in still works when needed.
        set_parent_cross_scene(&mut world, b_root, a_root).unwrap();
        assert_eq!(world.get::<Parent>(b_root), Some(&Parent(a_root)));

        // Transferring a_root -> scene_b migrates both a_root and its child a_child,
        // updating SceneMember and syncing tags to scene_b's Inactive (non-simulating, hidden) state.
        manager
            .transfer_entity_immediate(&mut world, a_root, scene_b)
            .unwrap();
        assert_eq!(
            world.get::<SceneMember>(a_root),
            Some(&SceneMember::with_flags(scene_b, layer_b, false, false))
        );
        assert_eq!(
            world.get::<SceneMember>(a_child),
            Some(&SceneMember::with_flags(scene_b, layer_b, false, false))
        );
        assert!(!world.has::<SceneSimulating>(a_root));
        assert!(!world.has::<SceneVisible>(a_root));
        assert!(!world.has::<SceneSimulating>(a_child));
        assert!(!world.has::<SceneVisible>(a_child));
    }

    #[test]
    fn async_lifecycle_preload_pause_time_events_and_clean_unload() {
        // Author two distinct scenes as RON bytes.
        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();

        let ron_a = {
            let mut w = World::new();
            let mut env = SceneEnvironment::default();
            env.exposure = 2.5;
            w.insert_resource(env);
            let mut amb = AmbientLight2d::default();
            amb.intensity = 0.25;
            amb.enabled = true;
            w.insert_resource(amb);

            let e = spawn_spatial(&mut w, Transform::from_xyz(1.0, 2.0, 3.0));
            w.add_component(e, Name::new("HeroA")).unwrap();
            w.add_component(e, PersistentId::new(10)).unwrap();
            save_world_to_ron(&w, &reg, &SaveOptions::default())
                .unwrap()
                .into_bytes()
        };

        let ron_b = {
            let mut w = World::new();
            let mut env = SceneEnvironment::default();
            env.exposure = 0.75;
            w.insert_resource(env);

            let e = spawn_spatial(&mut w, Transform::from_xyz(-5.0, 0.0, 0.0));
            w.add_component(e, Name::new("BossB")).unwrap();
            w.add_component(e, PersistentId::new(20)).unwrap();
            save_world_to_ron(&w, &reg, &SaveOptions::default())
                .unwrap()
                .into_bytes()
        };

        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("levels/a.rscene.ron", ron_a)
                .unwrap()
                .with_file("levels/b.rscene.ron", ron_b)
                .unwrap(),
        );

        #[derive(Default)]
        struct RecordedSceneEvents(Vec<SceneEvent>);

        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(AssetPlugin::inline()),
        )
        .init_resource::<RecordedSceneEvents>()
        .add_systems(
            ScheduleLabel::PostUpdate,
            |mut reader: EventReader<SceneEvent>, mut log: ResMut<RecordedSceneEvents>| {
                for ev in reader.read() {
                    log.0.push(ev.clone());
                }
            },
        );

        let mut built = app.build().unwrap();
        built
            .world()
            .resource::<FileSystem>()
            .unwrap()
            .mount(StorageDomain::Assets, 0, mem);
        built.run_startup().unwrap();

        // Spawn a persistent entity that must survive scene unloads.
        let persistent_entity = spawn_spatial(built.world_mut(), Transform::IDENTITY);
        built
            .world_mut()
            .add_component(persistent_entity, Name::new("GlobalManager"))
            .unwrap();

        // Load Scene A active and Scene B preloaded (inactive + hidden) in dedicated layers.
        let (scene_a, scene_b) = {
            let mgr = built.world_mut().resource_mut::<SceneManager>().unwrap();
            let a = mgr
                .load_async_str("levels/a.rscene.ron", SceneLoadOptions::default())
                .unwrap();
            let b = mgr
                .load_async_str("levels/b.rscene.ron", SceneLoadOptions::preload())
                .unwrap();
            (a, b)
        };

        // Step frames to complete inline VFS read -> decode -> spawn.
        for _ in 0..3 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
        }

        let (hero_a, boss_b, layer_a, layer_b) = {
            let mgr = built.world().resource::<SceneManager>().unwrap();
            let ctx_a = mgr.context(scene_a).expect("Scene A loaded");
            let ctx_b = mgr.context(scene_b).expect("Scene B loaded");

            assert_eq!(ctx_a.state, SceneState::Active);
            assert!(ctx_a.visible);
            assert_eq!(ctx_b.state, SceneState::Inactive);
            assert!(!ctx_b.visible);
            assert_ne!(ctx_a.layer, ctx_b.layer);

            // Scene-scoped resources did not clobber each other or the global World resource.
            assert!((ctx_a.environment_3d.exposure - 2.5).abs() < 1e-5);
            assert!((ctx_a.ambient_2d.intensity - 0.25).abs() < 1e-5);
            assert!((ctx_b.environment_3d.exposure - 0.75).abs() < 1e-5);
            assert!(
                (built.world().resource::<SceneEnvironment>().unwrap().exposure
                    - SceneEnvironment::default().exposure)
                    .abs()
                    < 1e-5
            );

            let ha = ctx_a.entity_map.resolve_entity(crate::scene::SceneEntityId(10)).unwrap();
            let bb = ctx_b.entity_map.resolve_entity(crate::scene::SceneEntityId(20)).unwrap();
            (ha, bb, ctx_a.layer, ctx_b.layer)
        };

        // Verify virtual-combo tags reflect Active vs Inactive isolation.
        assert!(built.world().has::<SceneSimulating>(hero_a));
        assert!(built.world().has::<SceneVisible>(hero_a));
        assert!(!built.world().has::<SceneSimulating>(boss_b));
        assert!(!built.world().has::<SceneVisible>(boss_b));
        assert_eq!(
            built.world().get::<SceneMember>(hero_a),
            Some(&SceneMember::new(scene_a, layer_a))
        );
        assert_eq!(
            built.world().get::<SceneMember>(boss_b),
            Some(&SceneMember::with_flags(scene_b, layer_b, false, false))
        );

        // Pause Scene A and activate Scene B with 2x time scale.
        {
            let mgr = built.world_mut().resource_mut::<SceneManager>().unwrap();
            mgr.pause(scene_a);
            mgr.activate(scene_b);
            mgr.context_mut(scene_b).unwrap().time.set_scale(2.0);
        }
        built.update_with_delta(Duration::from_millis(16)).unwrap();

        let elapsed_a_after_pause = built
            .world()
            .resource::<SceneManager>()
            .unwrap()
            .context(scene_a)
            .unwrap()
            .time
            .elapsed();
        assert!(!built.world().has::<SceneSimulating>(hero_a));
        assert!(built.world().has::<SceneVisible>(hero_a));
        assert!(built.world().has::<SceneSimulating>(boss_b));
        assert!(built.world().has::<SceneVisible>(boss_b));

        // Step another frame: Scene A time stays frozen while Scene B advances by 2x (32ms).
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        {
            let mgr = built.world().resource::<SceneManager>().unwrap();
            assert_eq!(
                mgr.context(scene_a).unwrap().time.elapsed(),
                elapsed_a_after_pause
            );
            assert!(mgr.context(scene_b).unwrap().time.elapsed() >= Duration::from_millis(32));
        }

        // Scoped save of Scene A captures ONLY HeroA and Scene A's environment.
        let saved_a = save_world_to_ron(
            built.world(),
            built.world().resource::<SceneTypeRegistry>().unwrap(),
            &SaveOptions::scene(scene_a),
        )
        .unwrap();
        assert!(saved_a.contains("HeroA"));
        assert!(!saved_a.contains("BossB"));
        assert!(!saved_a.contains("GlobalManager"));
        assert!(saved_a.contains("2.5"));

        // Unload Scene A: destroys HeroA, preserves BossB and persistent entity, recycles layer_a.
        built
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .unload(scene_a);
        built.update_with_delta(Duration::from_millis(16)).unwrap();

        assert!(!built.world().is_alive(hero_a));
        assert!(built.world().is_alive(boss_b));
        assert!(built.world().is_alive(persistent_entity));

        let mgr = built.world().resource::<SceneManager>().unwrap();
        assert!(!mgr.is_alive(scene_a));
        assert_eq!(mgr.layer_allocator().refcount(layer_a), 0);
        assert_eq!(mgr.active_scene(), Some(scene_b));

        // Step one more frame so EventReader observes the Unloaded event emitted last frame.
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        let recorded = built.world().resource::<RecordedSceneEvents>().unwrap();
        assert!(recorded.0.contains(&SceneEvent::Loaded {
            id: scene_a,
            layer: layer_a,
        }));
        assert!(recorded.0.contains(&SceneEvent::Unloaded {
            id: scene_a,
            layer: layer_a,
        }));

        // Custom per-scene resources stay isolated inside SceneContext.
        #[derive(Debug, PartialEq)]
        struct LevelScore(u32);
        {
            let mgr = built.world_mut().resource_mut::<SceneManager>().unwrap();
            mgr.context_mut(scene_b)
                .unwrap()
                .resources
                .insert(LevelScore(4200));
            assert_eq!(
                mgr.context(scene_b)
                    .unwrap()
                    .resources
                    .get::<LevelScore>(),
                Some(&LevelScore(4200))
            );
        }

        built.shutdown().unwrap();
    }

    #[test]
    fn spawn_document_and_missing_async_scene_report_errors_cleanly() {
        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();

        let doc = {
            let mut w = World::new();
            let e = spawn_spatial(&mut w, Transform::from_xyz(3.0, 0.0, 0.0));
            w.add_component(e, Name::new("SyncNode")).unwrap();
            crate::scene::save_world(&w, &reg, &SaveOptions::default()).unwrap()
        };

        let mut world = World::new();
        let mut mgr = SceneManager::new();
        let id = mgr
            .spawn_document(
                &mut world,
                &reg,
                &doc,
                SceneLoadOptions::default().with_name("SyncScene"),
            )
            .unwrap();
        assert_eq!(mgr.state(id), Some(SceneState::Active));
        let root = mgr.context(id).unwrap().roots[0];
        assert_eq!(world.get::<Name>(root).unwrap().as_str(), "SyncNode");
        assert_eq!(
            world.get::<Transform>(root).unwrap().translation,
            Vec3::new(3.0, 0.0, 0.0)
        );
        assert!(world.has::<SceneSimulating>(root));
        assert!(world.has::<SceneVisible>(root));
    }

    #[test]
    fn phase2_3d_render_lighting_and_bvh_isolation_with_compositing() {
        use replicant_gfx::{
            Aabb, BufferId, DrawPhase, FrameDrawLists, MaterialId, MeshRegistry, SubmeshRange,
            ViewId,
        };

        use crate::runtime::{EngineRuntime, clear_draw_lists_system};
        use crate::scene::{
            Camera, DirectionalLight, FrameLightingStaging, LightingExtractionStats, MeshRenderer,
            PointLight, SceneExtractionStats, SceneSpatialIndex, WorldBounds,
            extract_lighting_system, extract_scene_system, propagate_transforms_system,
            sync_spatial_index_system, update_world_bounds_system,
        };

        let mut runtime = EngineRuntime::new(Some(2));
        let mut meshes = MeshRegistry::new();
        let unit_cube = meshes.register_external(
            BufferId::new(1, 1),
            None,
            vec![SubmeshRange::new(0, 36, 0)],
            Aabb::new(Vec3::splat(-0.5), Vec3::splat(0.5)),
            1,
        );
        runtime.world_mut().insert_resource(meshes);

        let mat_a = MaterialId::new(1, 1);
        let mat_b = MaterialId::new(2, 1);

        let (scene_a, scene_b, layer_a, layer_b) = {
            let mgr = runtime.world_mut().resource_mut::<SceneManager>().unwrap();
            let a = mgr
                .create_empty("SceneA", IsolationPolicy::Dedicated)
                .unwrap();
            let b = mgr
                .create_empty("SceneB", IsolationPolicy::Dedicated)
                .unwrap();
            mgr.context_mut(a).unwrap().environment_3d.exposure = 3.0;
            mgr.context_mut(b).unwrap().environment_3d.exposure = 0.5;
            (a, b, mgr.layer_of(a).unwrap(), mgr.layer_of(b).unwrap())
        };

        // Populate Scene A: Camera (ViewId 0), 1 mesh, 1 directional light, 1 point light.
        let (cam_a, mesh_a, dir_a, pt_a) = {
            let w = runtime.world_mut();
            let cam = spawn_spatial(
                w,
                Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
            );
            w.add_component(
                cam,
                Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0)
                    .with_view_id(ViewId(0))
                    .with_render_layers(layer_a.mask()),
            )
            .unwrap();

            let mesh = spawn_spatial(w, Transform::IDENTITY);
            w.add_component(mesh, MeshRenderer::new(unit_cube, mat_a))
                .unwrap();
            w.add_component(mesh, WorldBounds::new()).unwrap();

            let dir = spawn_spatial(w, Transform::IDENTITY);
            w.add_component(dir, DirectionalLight::new([1.0, 0.9, 0.8], 4.0))
                .unwrap();

            let pt = spawn_spatial(w, Transform::from_xyz(1.0, 0.0, 0.0));
            w.add_component(pt, PointLight::new([1.0, 0.0, 0.0], 10.0, 10.0))
                .unwrap();
            (cam, mesh, dir, pt)
        };

        // Populate Scene B: Camera (ViewId 1), 2 meshes, 2 point lights.
        let (cam_b, mesh_b1, mesh_b2, pt_b1, pt_b2) = {
            let w = runtime.world_mut();
            let cam = spawn_spatial(
                w,
                Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
            );
            w.add_component(
                cam,
                Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0)
                    .with_view_id(ViewId(1))
                    .with_render_layers(layer_b.mask()),
            )
            .unwrap();

            let m1 = spawn_spatial(w, Transform::from_xyz(-1.0, 0.0, 0.0));
            w.add_component(m1, MeshRenderer::new(unit_cube, mat_b))
                .unwrap();
            w.add_component(m1, WorldBounds::new()).unwrap();

            let m2 = spawn_spatial(w, Transform::from_xyz(1.0, 0.0, 0.0));
            w.add_component(m2, MeshRenderer::new(unit_cube, mat_b))
                .unwrap();
            w.add_component(m2, WorldBounds::new()).unwrap();

            let p1 = spawn_spatial(w, Transform::from_xyz(-1.0, 1.0, 0.0));
            w.add_component(p1, PointLight::new([0.0, 1.0, 0.0], 8.0, 10.0))
                .unwrap();
            let p2 = spawn_spatial(w, Transform::from_xyz(1.0, 1.0, 0.0));
            w.add_component(p2, PointLight::new([0.0, 0.0, 1.0], 8.0, 10.0))
                .unwrap();
            (cam, m1, m2, p1, p2)
        };

        // Compositing Camera (ViewId 2, persistent) observing BOTH layer_a and layer_b.
        {
            let w = runtime.world_mut();
            let comp_cam = spawn_spatial(
                w,
                Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
            );
            w.add_component(
                comp_cam,
                Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0)
                    .with_view_id(ViewId(2))
                    .with_render_layers(layer_a.mask() | layer_b.mask()),
            )
            .unwrap();
        }

        // Register entities into their respective scenes.
        {
            let mut mgr = runtime
                .world_mut()
                .remove_resource::<SceneManager>()
                .unwrap();
            for e in [cam_a, mesh_a, dir_a, pt_a] {
                mgr.register_entity(runtime.world_mut(), e, scene_a)
                    .unwrap();
            }
            for e in [cam_b, mesh_b1, mesh_b2, pt_b1, pt_b2] {
                mgr.register_entity(runtime.world_mut(), e, scene_b)
                    .unwrap();
            }
            runtime.world_mut().insert_resource(mgr);
        }

        let mut sched = {
            let mut b = runtime.schedule_builder("phase2_3d_iso");
            let life = b.add_system(scene_manager_lifecycle_system);
            let clear = b.add_system(clear_draw_lists_system);
            let prop = b.add_system(propagate_transforms_system);
            let wb = b.add_system(update_world_bounds_system);
            let spatial = b.add_system(sync_spatial_index_system);
            let ext = b.add_system(extract_scene_system);
            let lit = b.add_system(extract_lighting_system);
            b.before(life, prop)
                .before(prop, wb)
                .before(wb, spatial)
                .before(spatial, ext)
                .before(clear, ext)
                .before(prop, lit);
            b.build().unwrap()
        };

        runtime.step(&mut sched).unwrap();

        // 1. Hierarchical BVH4 extraction isolated ViewId(0) -> 1, ViewId(1) -> 2, ViewId(2) -> 3.
        let stats = *runtime.world().resource::<SceneExtractionStats>().unwrap();
        assert!(stats.used_hierarchical_culling);
        assert_eq!(stats.active_views, 3);
        let draw_lists = runtime.world().resource::<FrameDrawLists>().unwrap();
        assert_eq!(draw_lists.list(ViewId(0), DrawPhase::Opaque).unwrap().len(), 1);
        assert_eq!(draw_lists.list(ViewId(1), DrawPhase::Opaque).unwrap().len(), 2);
        assert_eq!(draw_lists.list(ViewId(2), DrawPhase::Opaque).unwrap().len(), 3);

        // 2. Lighting extraction saw ONLY Scene A's directional light, point light, and exposure=3.0.
        let lit_stats = *runtime
            .world()
            .resource::<LightingExtractionStats>()
            .unwrap();
        assert_eq!(lit_stats.directional_lights, 1);
        assert_eq!(lit_stats.punctual_submitted, 1);
        let lit_staging = runtime.world().resource::<FrameLightingStaging>().unwrap();
        assert!((lit_staging.header.camera_position_exposure[3] - 3.0).abs() < 1e-5);

        // 3. Deactivating Scene B removes its meshes from SceneSpatialIndex and hides ViewId(1).
        runtime
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .deactivate(scene_b);
        runtime.step(&mut sched).unwrap();

        assert_eq!(
            runtime
                .world()
                .resource::<SceneSpatialIndex>()
                .unwrap()
                .total_items(),
            1
        );
        let stats2 = *runtime.world().resource::<SceneExtractionStats>().unwrap();
        assert_eq!(stats2.active_views, 2); // ViewId(0) + compositing ViewId(2); ViewId(1) hidden
        let draw_lists2 = runtime.world().resource::<FrameDrawLists>().unwrap();
        assert_eq!(
            draw_lists2.list(ViewId(2), DrawPhase::Opaque).unwrap().len(),
            1
        );
    }

    #[test]
    fn phase2_2d_sprites_and_lighting_respect_isolation_layers_and_per_scene_ambient() {
        use glam::Vec2;
        use replicant_gfx::Color;

        use crate::runtime::EngineRuntime;
        use crate::scene::{
            Camera2d, Frame2dStaging, FrameLight2dStaging, Light2dExtractionStats, LightOccluder2d,
            PointLight2d, Sprite, SpriteExtractionStats, clear_frame_2d_system,
            extract_lighting_2d_system, extract_sprites_2d_system, propagate_transforms_system,
        };

        let mut runtime = EngineRuntime::new(Some(2));
        runtime.world_mut().insert_resource(Frame2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(crate::scene::FrameTilemap2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(FrameLight2dStaging::new());
        runtime.world_mut().insert_resource(AmbientLight2d::default());
        runtime
            .world_mut()
            .insert_resource(SpriteExtractionStats::default());
        runtime
            .world_mut()
            .insert_resource(Light2dExtractionStats::default());

        let (scene_a, scene_b, layer_a, layer_b) = {
            let mgr = runtime.world_mut().resource_mut::<SceneManager>().unwrap();
            let a = mgr
                .create_empty("Scene2dA", IsolationPolicy::Dedicated)
                .unwrap();
            let b = mgr
                .create_empty("Scene2dB", IsolationPolicy::Dedicated)
                .unwrap();
            let ctx_a = mgr.context_mut(a).unwrap();
            ctx_a.ambient_2d = AmbientLight2d::new([0.2, 0.3, 0.4], 0.8).with_exposure(2.25);
            let ctx_b = mgr.context_mut(b).unwrap();
            ctx_b.ambient_2d = AmbientLight2d::new([0.9, 0.1, 0.1], 0.5).with_exposure(0.5);
            (a, b, mgr.layer_of(a).unwrap(), mgr.layer_of(b).unwrap())
        };

        let (cam_a, spr_a, light_a, occ_a) = {
            let w = runtime.world_mut();
            let cam = spawn_spatial(w, Transform::IDENTITY);
            w.add_component(
                cam,
                Camera2d::fixed_height(10.0).with_render_layers(layer_a.mask()),
            )
            .unwrap();
            let spr = spawn_spatial(w, Transform::IDENTITY);
            w.add_component(spr, Sprite::solid(Vec2::ONE, Color::RED))
                .unwrap();
            let light = spawn_spatial(w, Transform::IDENTITY);
            w.add_component(light, PointLight2d::new([1.0, 1.0, 1.0], 2.0, 5.0))
                .unwrap();
            let occ = spawn_spatial(w, Transform::IDENTITY);
            w.add_component(
                occ,
                LightOccluder2d::segment(Vec2::new(-1.0, 0.0), Vec2::new(1.0, 0.0)),
            )
            .unwrap();
            (cam, spr, light, occ)
        };

        let (spr_b1, spr_b2, light_b, occ_b) = {
            let w = runtime.world_mut();
            let s1 = spawn_spatial(w, Transform::from_xyz(1.0, 0.0, 0.0));
            w.add_component(s1, Sprite::solid(Vec2::ONE, Color::BLUE))
                .unwrap();
            let s2 = spawn_spatial(w, Transform::from_xyz(-1.0, 0.0, 0.0));
            w.add_component(s2, Sprite::solid(Vec2::ONE, Color::GREEN))
                .unwrap();
            let light = spawn_spatial(w, Transform::IDENTITY);
            w.add_component(light, PointLight2d::new([0.0, 1.0, 0.0], 3.0, 6.0))
                .unwrap();
            let occ = spawn_spatial(w, Transform::IDENTITY);
            w.add_component(
                occ,
                LightOccluder2d::segment(Vec2::new(0.0, -1.0), Vec2::new(0.0, 1.0)),
            )
            .unwrap();
            (s1, s2, light, occ)
        };

        {
            let mut mgr = runtime
                .world_mut()
                .remove_resource::<SceneManager>()
                .unwrap();
            for e in [cam_a, spr_a, light_a, occ_a] {
                mgr.register_entity(runtime.world_mut(), e, scene_a)
                    .unwrap();
            }
            for e in [spr_b1, spr_b2, light_b, occ_b] {
                mgr.register_entity(runtime.world_mut(), e, scene_b)
                    .unwrap();
            }
            runtime.world_mut().insert_resource(mgr);
        }

        let mut sched = {
            let mut b = runtime.schedule_builder("phase2_2d_iso");
            let clear = b.add_system(clear_frame_2d_system);
            let prop = b.add_system(propagate_transforms_system);
            let ext_spr = b.add_system(extract_sprites_2d_system);
            let ext_lit = b.add_system(extract_lighting_2d_system);
            b.before(clear, ext_spr)
                .before(prop, ext_spr)
                .before(clear, ext_lit)
                .before(prop, ext_lit);
            b.build().unwrap()
        };

        runtime.step(&mut sched).unwrap();

        // Scene A's camera sees ONLY Scene A's 1 sprite, 1 light, 1 occluder, and exposure=2.25.
        assert_eq!(
            runtime
                .world()
                .resource::<SpriteExtractionStats>()
                .unwrap()
                .submitted_sprites,
            1
        );
        let l2d_stats = *runtime
            .world()
            .resource::<Light2dExtractionStats>()
            .unwrap();
        assert_eq!(l2d_stats.submitted_lights, 1);
        assert_eq!(l2d_stats.submitted_occluder_segments, 1);
        let l2d_staging = runtime.world().resource::<FrameLight2dStaging>().unwrap();
        assert!(l2d_staging.active);
        assert!((l2d_staging.exposure - 2.25).abs() < 1e-5);

        // Expanding Camera2d.render_layers to include layer_b composites both scenes cleanly.
        runtime
            .world_mut()
            .get_mut::<Camera2d>(cam_a)
            .unwrap()
            .render_layers = layer_a.mask() | layer_b.mask();
        runtime.step(&mut sched).unwrap();

        assert_eq!(
            runtime
                .world()
                .resource::<SpriteExtractionStats>()
                .unwrap()
                .submitted_sprites,
            3
        );
        let l2d_stats2 = *runtime
            .world()
            .resource::<Light2dExtractionStats>()
            .unwrap();
        assert_eq!(l2d_stats2.submitted_lights, 2);
        assert_eq!(l2d_stats2.submitted_occluder_segments, 2);
    }

    #[test]
    fn phase3_simulation_isolation_freezes_paused_scene_and_scales_active_scene() {
        use glam::Vec2;
        use replicant_gfx::Color;

        use crate::runtime::EngineRuntime;
        use crate::scene::{
            AtlasRegionId, GlobalTransform, Particle2dStats, ParticleEffect2d, ParticleEmitter2d,
            Sprite, SpriteSheetAnimation, advance_sprite_animations_system,
            propagate_transforms_system, simulate_particles_2d_system,
        };

        let mut runtime = EngineRuntime::new(Some(2));
        runtime
            .world_mut()
            .insert_resource(Particle2dStats::default());

        let (scene_a, scene_b) = {
            let mgr = runtime.world_mut().resource_mut::<SceneManager>().unwrap();
            let a = mgr
                .create_empty("PausedScene", IsolationPolicy::Dedicated)
                .unwrap();
            let b = mgr
                .create_empty("FastScene", IsolationPolicy::Dedicated)
                .unwrap();
            mgr.pause(a);
            mgr.context_mut(b).unwrap().time.set_scale(2.0);
            (a, b)
        };

        let mut effect = ParticleEffect2d::default();
        effect.spawn_rate = 100.0;

        let (ent_a, ent_b) = {
            let w = runtime.world_mut();
            let a = spawn_spatial(w, Transform::from_xyz(1.0, 0.0, 0.0));
            w.add_component(a, Sprite::solid(Vec2::ONE, Color::RED))
                .unwrap();
            w.add_component(a, SpriteSheetAnimation::from_range(0, 4, 10.0))
                .unwrap();
            w.add_component(a, ParticleEmitter2d::new(effect.clone()))
                .unwrap();

            let b = spawn_spatial(w, Transform::from_xyz(1.0, 0.0, 0.0));
            w.add_component(b, Sprite::solid(Vec2::ONE, Color::BLUE))
                .unwrap();
            w.add_component(b, SpriteSheetAnimation::from_range(0, 4, 10.0))
                .unwrap();
            w.add_component(b, ParticleEmitter2d::new(effect))
                .unwrap();
            (a, b)
        };

        {
            let mut mgr = runtime
                .world_mut()
                .remove_resource::<SceneManager>()
                .unwrap();
            mgr.register_entity(runtime.world_mut(), ent_a, scene_a)
                .unwrap();
            mgr.register_entity(runtime.world_mut(), ent_b, scene_b)
                .unwrap();
            runtime.world_mut().insert_resource(mgr);
        }

        let mut sched = {
            let mut b = runtime.schedule_builder("phase3_sim_iso");
            let life = b.add_system(scene_manager_lifecycle_system);
            let anim = b.add_system(advance_sprite_animations_system);
            let part = b.add_system(simulate_particles_2d_system);
            let prop = b.add_system(propagate_transforms_system);
            b.before(life, anim)
                .before(life, part)
                .before(life, prop);
            b.build().unwrap()
        };

        // Frame 1: apply pause(scene_a), then mutate local Transforms on both scenes.
        runtime.step(&mut sched).unwrap();
        runtime
            .world_mut()
            .get_mut::<Transform>(ent_a)
            .unwrap()
            .translation = Vec3::new(10.0, 0.0, 0.0);
        runtime
            .world_mut()
            .get_mut::<Transform>(ent_b)
            .unwrap()
            .translation = Vec3::new(10.0, 0.0, 0.0);

        // Advance global Time by 100ms -> Scene B sees 200ms (2 frames at 10fps), Scene A stays frozen.
        runtime
            .step_with_delta(&mut sched, Duration::from_millis(100))
            .unwrap();

        // Paused Scene A: GlobalTransform stayed at x=1.0, animation stayed at frame 0, 0 particles.
        assert_eq!(
            runtime
                .world()
                .get::<GlobalTransform>(ent_a)
                .unwrap()
                .translation(),
            Vec3::new(1.0, 0.0, 0.0)
        );
        assert_eq!(
            runtime
                .world()
                .get::<SpriteSheetAnimation>(ent_a)
                .unwrap()
                .current_frame,
            0
        );
        assert_eq!(
            runtime
                .world()
                .get::<ParticleEmitter2d>(ent_a)
                .unwrap()
                .alive_count(),
            0
        );

        // Active 2x Scene B: GlobalTransform updated to x=10.0, animation advanced 2 frames, particles spawned.
        assert_eq!(
            runtime
                .world()
                .get::<GlobalTransform>(ent_b)
                .unwrap()
                .translation(),
            Vec3::new(10.0, 0.0, 0.0)
        );
        assert_eq!(
            runtime
                .world()
                .get::<Sprite>(ent_b)
                .unwrap()
                .region,
            Some(AtlasRegionId(2))
        );
        assert!(
            runtime
                .world()
                .get::<ParticleEmitter2d>(ent_b)
                .unwrap()
                .alive_count()
                > 0
        );

        // Activating Scene A immediately propagates its pending Transform on the activation frame.
        runtime
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .activate(scene_a);
        runtime.step(&mut sched).unwrap();
        assert_eq!(
            runtime
                .world()
                .get::<GlobalTransform>(ent_a)
                .unwrap()
                .translation(),
            Vec3::new(10.0, 0.0, 0.0)
        );
    }

    #[test]
    fn phase3_atomic_transition_swaps_scenes_and_preserves_source_on_failure() {
        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();

        let make_ron = |label: &str, pid: u64| {
            let mut w = World::new();
            let e = spawn_spatial(&mut w, Transform::IDENTITY);
            w.add_component(e, Name::new(label)).unwrap();
            w.add_component(e, PersistentId::new(pid)).unwrap();
            save_world_to_ron(&w, &reg, &SaveOptions::default())
                .unwrap()
                .into_bytes()
        };

        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("levels/lvl1.rscene.ron", make_ron("Level1Hero", 1))
                .unwrap()
                .with_file("levels/lvl2.rscene.ron", make_ron("Level2Hero", 2))
                .unwrap(),
        );

        #[derive(Default)]
        struct RecordedEvents(Vec<SceneEvent>);

        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(AssetPlugin::inline()),
        )
        .init_resource::<RecordedEvents>()
        .add_systems(
            ScheduleLabel::PostUpdate,
            |mut reader: EventReader<SceneEvent>, mut log: ResMut<RecordedEvents>| {
                for ev in reader.read() {
                    log.0.push(ev.clone());
                }
            },
        );

        let mut built = app.build().unwrap();
        built
            .world()
            .resource::<FileSystem>()
            .unwrap()
            .mount(StorageDomain::Assets, 0, mem);
        built.run_startup().unwrap();

        // 1. Load Level 1 active.
        let lvl1 = built
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .load_async_str("levels/lvl1.rscene.ron", SceneLoadOptions::default())
            .unwrap();
        for _ in 0..3 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
        }
        let lvl1_entity = built
            .world()
            .resource::<SceneManager>()
            .unwrap()
            .context(lvl1)
            .unwrap()
            .entity_map
            .resolve_entity(crate::scene::SceneEntityId(1))
            .unwrap();
        assert!(built.world().is_alive(lvl1_entity));

        // 2. Atomic transition Level 1 -> Level 2.
        let lvl2 = built
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .transition_str(lvl1, "levels/lvl2.rscene.ron", SceneLoadOptions::default())
            .unwrap();
        for _ in 0..4 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
        }

        // Level 1 is unloaded & destroyed; Level 2 is active & visible.
        assert!(!built.world().is_alive(lvl1_entity));
        {
            let mgr = built.world().resource::<SceneManager>().unwrap();
            assert!(!mgr.is_alive(lvl1));
            assert_eq!(mgr.state(lvl2), Some(SceneState::Active));
            assert_eq!(mgr.active_scene(), Some(lvl2));
        }
        let recorded = &built.world().resource::<RecordedEvents>().unwrap().0;
        assert!(recorded.iter().any(|ev| matches!(
            ev,
            SceneEvent::TransitionCompleted { from, to, .. }
                if *from == Some(lvl1) && *to == lvl2
        )));

        // 3. Failing transition Level 2 -> missing file keeps Level 2 alive & active.
        let bad_lvl = built
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .transition_str(
                lvl2,
                "levels/does_not_exist.rscene.ron",
                SceneLoadOptions::default(),
            )
            .unwrap();
        for _ in 0..4 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
        }

        {
            let mgr = built.world().resource::<SceneManager>().unwrap();
            assert_eq!(mgr.state(lvl2), Some(SceneState::Active));
            assert_eq!(mgr.state(bad_lvl), Some(SceneState::Failed));
            assert_eq!(mgr.active_scene(), Some(lvl2));
        }
        let recorded = &built.world().resource::<RecordedEvents>().unwrap().0;
        assert!(recorded.iter().any(|ev| matches!(
            ev,
            SceneEvent::TransitionFailed { from, to, .. }
                if *from == Some(lvl2) && *to == bad_lvl
        )));

        built.shutdown().unwrap();
    }

    #[test]
    fn p0_scene_path_validation_rejects_invalid_and_normalizes_valid() {
        let ok1 = SceneManager::resolve_scene_path("levels/stage_1.rscene.ron").unwrap();
        assert_eq!(ok1.to_string(), "assets://levels/stage_1.rscene.ron");

        let ok2 = SceneManager::resolve_scene_path(r"  levels\stage_2.rscene.ron  ").unwrap();
        assert_eq!(ok2.to_string(), "assets://levels/stage_2.rscene.ron");

        let ok3 = SceneManager::resolve_scene_path("assets://scenes/main.rscene.ron").unwrap();
        assert_eq!(ok3.to_string(), "assets://scenes/main.rscene.ron");

        // Reject empty, absolute OS paths, traversal, wrong domain, and wrong extension.
        assert!(matches!(
            SceneManager::resolve_scene_path(""),
            Err(SceneError::InvalidScenePath(_))
        ));
        assert!(matches!(
            SceneManager::resolve_scene_path("/scenes/main.rscene.ron"),
            Err(SceneError::InvalidScenePath(_))
        ));
        assert!(matches!(
            SceneManager::resolve_scene_path(r"C:\scenes\main.rscene.ron"),
            Err(SceneError::InvalidScenePath(_))
        ));
        assert!(matches!(
            SceneManager::resolve_scene_path("../outside.rscene.ron"),
            Err(SceneError::InvalidScenePath(_))
        ));
        assert!(matches!(
            SceneManager::resolve_scene_path("savedata://scenes/main.rscene.ron"),
            Err(SceneError::InvalidScenePath(_))
        ));
        assert!(matches!(
            SceneManager::resolve_scene_path("scenes/not_a_scene.ron"),
            Err(SceneError::InvalidScenePath(_))
        ));
    }

    #[test]
    fn p0_transition_first_wins_policy_cancellation_and_no_active_scene_replacement() {
        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();

        let make_ron = |label: &str, pid: u64| {
            let mut w = World::new();
            let e = spawn_spatial(&mut w, Transform::IDENTITY);
            w.add_component(e, Name::new(label)).unwrap();
            w.add_component(e, PersistentId::new(pid)).unwrap();
            save_world_to_ron(&w, &reg, &SaveOptions::default())
                .unwrap()
                .into_bytes()
        };

        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("levels/a.rscene.ron", make_ron("A", 1))
                .unwrap()
                .with_file("levels/b.rscene.ron", make_ron("B", 2))
                .unwrap()
                .with_file("levels/c.rscene.ron", make_ron("C", 3))
                .unwrap(),
        );

        #[derive(Default)]
        struct RecordedEvents(Vec<SceneEvent>);

        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(AssetPlugin::inline()),
        )
        .init_resource::<RecordedEvents>()
        .add_systems(
            ScheduleLabel::PostUpdate,
            |mut reader: EventReader<SceneEvent>, mut log: ResMut<RecordedEvents>| {
                for ev in reader.read() {
                    log.0.push(ev.clone());
                }
            },
        );

        let mut built = app.build().unwrap();
        built
            .world()
            .resource::<FileSystem>()
            .unwrap()
            .mount(StorageDomain::Assets, 0, mem);
        built.run_startup().unwrap();

        // 1. Transition when no active scene exists (`from: None`) loads and activates Scene A.
        let (req1, scene_a) = built
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .request_transition_str(None, "levels/a.rscene.ron", SceneLoadOptions::default(), Some(42))
            .unwrap();
        assert!(matches!(
            built.world().resource::<SceneManager>().unwrap().transition_state(),
            SceneTransitionState::Loading { request_id, session_tag: Some(42), .. }
                if *request_id == req1
        ));

        // 2. FirstWins rejects competing transition to B while A is still Loading.
        let conflict = built
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .request_transition_str(Some(scene_a), "levels/b.rscene.ron", SceneLoadOptions::default(), Some(42));
        assert!(matches!(
            conflict,
            Err(SceneError::TransitionInProgress { active_request_id, .. })
                if active_request_id == req1.0
        ));

        // Step until A completes.
        for _ in 0..4 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
        }
        {
            let mgr = built.world().resource::<SceneManager>().unwrap();
            assert!(mgr.transition_state().is_idle());
            assert_eq!(mgr.active_scene(), Some(scene_a));
            assert_eq!(mgr.state(scene_a), Some(SceneState::Active));
        }

        // 3. Start A -> B tagged with session 99, then cancel by session before stepping.
        let (req2, scene_b) = built
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .request_transition_str(
                Some(scene_a),
                "levels/b.rscene.ron",
                SceneLoadOptions::default(),
                Some(99),
            )
            .unwrap();
        assert!(
            built
                .world_mut()
                .resource_mut::<SceneManager>()
                .unwrap()
                .cancel_transitions_for_session(99)
        );
        for _ in 0..4 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
        }
        {
            let mgr = built.world().resource::<SceneManager>().unwrap();
            assert!(mgr.transition_state().is_idle());
            assert_eq!(mgr.active_scene(), Some(scene_a));
            assert!(!mgr.is_alive(scene_b));
        }
        let recorded = &built.world().resource::<RecordedEvents>().unwrap().0;
        assert!(recorded.iter().any(|ev| matches!(
            ev,
            SceneEvent::TransitionCancelled { request_id, session_tag: Some(99), .. }
                if *request_id == req2
        )));

        // 4. Transition A -> C with `from: None` replaces A cleanly.
        let (_req3, scene_c) = built
            .world_mut()
            .resource_mut::<SceneManager>()
            .unwrap()
            .request_transition_str(None, "levels/c.rscene.ron", SceneLoadOptions::default(), None)
            .unwrap();
        for _ in 0..4 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
        }
        {
            let mgr = built.world().resource::<SceneManager>().unwrap();
            assert_eq!(mgr.active_scene(), Some(scene_c));
            assert!(!mgr.is_alive(scene_a));
            assert_eq!(mgr.scene_count(), 1);
        }

        built.shutdown().unwrap();
    }

    #[test]
    fn p0_spawn_spatial_in_scene_registers_entity_and_unloads_with_scene() {
        let mut world = World::new();
        let mut mgr = SceneManager::new();
        let scene = mgr
            .create_empty("Gameplay", IsolationPolicy::Dedicated)
            .unwrap();
        let layer = mgr.layer_of(scene).unwrap();

        let spawned = mgr
            .spawn_spatial_in_scene(&mut world, scene, Transform::from_xyz(4.0, 5.0, 6.0))
            .unwrap();

        assert_eq!(
            world.get::<SceneMember>(spawned),
            Some(&SceneMember::with_flags(scene, layer, true, true))
        );
        assert!(world.has::<SceneSimulating>(spawned));
        assert!(world.has::<SceneVisible>(spawned));

        mgr.unload(scene);
        world.insert_resource(mgr);
        scene_manager_lifecycle_system(&mut world);
        assert!(!world.is_alive(spawned));
    }

    #[test]
    fn p2_multi_camera_render_layers_preserve_custom_bits_across_save_and_isolated_load() {
        use crate::scene::{Camera2d, save_world};

        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();

        let mut world = World::new();
        let mut mgr = SceneManager::new();
        let scene_a = mgr
            .create_empty("SceneA", IsolationPolicy::Dedicated)
            .unwrap();
        let layer_a = mgr.layer_of(scene_a).unwrap();
        assert_ne!(layer_a, IsolationLayer::DEFAULT);

        let custom_ui = IsolationLayer::new(10).unwrap();
        let custom_fx = IsolationLayer::new(11).unwrap();

        // 1. Default scene camera (renders only scene_a's isolation layer).
        let cam_default = mgr
            .spawn_spatial_in_scene(&mut world, scene_a, Transform::IDENTITY)
            .unwrap();
        world.add_component(cam_default, Name::new("CamDefault")).unwrap();
        let mut c1 = Camera2d::default();
        c1.render_layers = layer_a.mask();
        world.add_component(cam_default, c1).unwrap();

        // 2. Multi-layer camera (renders scene_a's isolation layer + shared UI layer).
        let cam_multi = mgr
            .spawn_spatial_in_scene(&mut world, scene_a, Transform::IDENTITY)
            .unwrap();
        world.add_component(cam_multi, Name::new("CamMulti")).unwrap();
        let mut c2 = Camera2d::default();
        c2.render_layers = layer_a.mask() | custom_ui.mask();
        world.add_component(cam_multi, c2).unwrap();

        // 3. Custom-only FX camera (does NOT include scene_a's layer).
        let cam_fx = mgr
            .spawn_spatial_in_scene(&mut world, scene_a, Transform::IDENTITY)
            .unwrap();
        world.add_component(cam_fx, Name::new("CamFx")).unwrap();
        let mut c3 = Camera2d::default();
        c3.render_layers = custom_fx.mask();
        world.add_component(cam_fx, c3).unwrap();

        world.insert_resource(mgr);

        // Save Scene A: only `layer_a` bit should be normalized back to `DEFAULT`.
        let doc = save_world(&world, &reg, &SaveOptions::scene(scene_a)).unwrap();

        // Spawn the saved document into a brand-new Scene B with a different IsolationLayer.
        let mut mgr = world.remove_resource::<SceneManager>().unwrap();
        let scene_b = mgr
            .spawn_document(&mut world, &reg, &doc, SceneLoadOptions::default())
            .unwrap();
        let layer_b = mgr.layer_of(scene_b).unwrap();
        assert_ne!(layer_b, layer_a);

        let mut found = HashMap::new();
        for (_, entity) in mgr.context(scene_b).unwrap().entity_map.iter() {
            if let (Some(name), Some(cam)) = (
                world.get::<Name>(entity),
                world.get::<Camera2d>(entity),
            ) {
                found.insert(name.as_str().to_owned(), cam.render_layers);
            }
        }

        assert_eq!(found.get("CamDefault"), Some(&layer_b.mask()));
        assert_eq!(
            found.get("CamMulti"),
            Some(&(layer_b.mask() | custom_ui.mask()))
        );
        assert_eq!(found.get("CamFx"), Some(&custom_fx.mask()));
    }
}
