use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, Weak};
use std::thread::{self, JoinHandle};

use replicant_gfx::AssetEpoch;
use replicant_io::{
    FileSystem, IoCompletion, IoHandle, IoPayload, IoPriority, IoRequest, VfsUri,
};

use crate::asset::{
    Asset, AssetDependency, AssetLoader, GpuUploadContext, LoadContext, LoadState,
    LoadedDependencies,
};
use crate::error::AssetError;
use crate::graph::{AssetGraph, GraphNode};
use crate::handle::{
    AssetId, AssetPath, DropNotifier, Handle, UntypedAssetId, UntypedHandle,
};
use crate::storage::{AssetEvent, Assets, ErasedAssetStorage, IdAllocator};

/// Execution mode for CPU asset decoding in [`AssetServer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AssetExecutionMode {
    /// Decodes assets on a dedicated background worker thread so frame systems never stall.
    #[default]
    Background,
    /// Decodes inline inside [`AssetServer::update`] for deterministic single-step unit tests.
    Inline,
}

/// Runtime configuration for [`AssetServer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssetServerConfig {
    pub execution_mode: AssetExecutionMode,
    /// Maximum number of decoded assets committed to the GPU per main-thread frame.
    pub max_uploads_per_frame: usize,
}

impl Default for AssetServerConfig {
    fn default() -> Self {
        Self {
            execution_mode: AssetExecutionMode::Background,
            max_uploads_per_frame: 4,
        }
    }
}

trait ErasedAssetLoader: Send + Sync {
    fn extensions(&self) -> &[&str];

    fn discover_dependencies(
        &self,
        bytes: &[u8],
        ctx: &LoadContext,
    ) -> Result<Vec<AssetDependency>, AssetError>;

    fn decode_erased(
        &self,
        bytes: &[u8],
        deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<Box<dyn Any + Send>, AssetError>;
}

struct TypedLoaderAdapter<L: AssetLoader> {
    loader: L,
}

impl<L: AssetLoader> ErasedAssetLoader for TypedLoaderAdapter<L> {
    fn extensions(&self) -> &[&str] {
        self.loader.extensions()
    }

    fn discover_dependencies(
        &self,
        bytes: &[u8],
        ctx: &LoadContext,
    ) -> Result<Vec<AssetDependency>, AssetError> {
        self.loader.discover_dependencies(bytes, ctx)
    }

    fn decode_erased(
        &self,
        bytes: &[u8],
        deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<Box<dyn Any + Send>, AssetError> {
        let decoded = self.loader.decode(bytes, deps, ctx)?;
        Ok(Box::new(decoded))
    }
}

enum ServerCommand {
    Load {
        id: UntypedAssetId,
        path: AssetPath,
        priority: IoPriority,
        weak_notifier: Weak<DropNotifier>,
    },
    Reload {
        id: UntypedAssetId,
        priority: IoPriority,
    },
    Cancel {
        id: UntypedAssetId,
    },
}

struct SharedLoadState {
    allocators: HashMap<TypeId, IdAllocator>,
    path_to_handle: HashMap<(TypeId, AssetPath), Weak<DropNotifier>>,
    pending_commands: Vec<ServerCommand>,
    drop_tx: Sender<UntypedAssetId>,
}

impl SharedLoadState {
    fn new(drop_tx: Sender<UntypedAssetId>) -> Self {
        Self {
            allocators: HashMap::new(),
            path_to_handle: HashMap::new(),
            pending_commands: Vec::new(),
            drop_tx,
        }
    }

    fn get_or_alloc_untyped(
        &mut self,
        type_id: TypeId,
        path: AssetPath,
        priority: IoPriority,
    ) -> (UntypedHandle, bool) {
        let key = (type_id, path.clone());
        if let Some(weak) = self.path_to_handle.get(&key)
            && let Some(notifier) = weak.upgrade()
        {
            return (UntypedHandle::new(notifier), false);
        }

        let (index, generation) = self.allocators.entry(type_id).or_default().allocate();
        let id = UntypedAssetId::new(type_id, index, generation);
        let notifier = Arc::new(DropNotifier::new(id, self.drop_tx.clone()));
        let weak_notifier = Arc::downgrade(&notifier);

        self.path_to_handle.insert(key, weak_notifier.clone());
        self.pending_commands.push(ServerCommand::Load {
            id,
            path,
            priority,
            weak_notifier,
        });

        (UntypedHandle::new(notifier), true)
    }

    fn alloc_runtime_untyped(&mut self, type_id: TypeId) -> (UntypedAssetId, Arc<DropNotifier>) {
        let (index, generation) = self.allocators.entry(type_id).or_default().allocate();
        let id = UntypedAssetId::new(type_id, index, generation);
        let notifier = Arc::new(DropNotifier::new(id, self.drop_tx.clone()));
        (id, notifier)
    }
}

struct PendingTask {
    seq: u64,
    path: AssetPath,
    priority: IoPriority,
    loader: Arc<dyn ErasedAssetLoader>,
    stage: PendingStage,
    cancelled: bool,
}

struct WaitingDepsState {
    root_bytes: Vec<u8>,
    pending_raw: HashMap<IoHandle, VfsUri>,
    loaded_raw: HashMap<VfsUri, Vec<u8>>,
    pending_typed: HashMap<UntypedAssetId, AssetPath>,
    loaded_typed: HashMap<AssetPath, UntypedHandle>,
}

enum PendingStage {
    WaitingRoot { root_handle: IoHandle },
    WaitingDeps(Box<WaitingDepsState>),
    Decoding,
}

struct DecodeJob {
    id: UntypedAssetId,
    seq: u64,
    path: AssetPath,
    root_bytes: Vec<u8>,
    deps: LoadedDependencies,
    loader: Arc<dyn ErasedAssetLoader>,
}

struct DecodedResult {
    id: UntypedAssetId,
    seq: u64,
    result: Result<Box<dyn Any + Send>, AssetError>,
}

struct DecodeWorker {
    tx: Mutex<Option<Sender<DecodeJob>>>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for DecodeWorker {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.tx.lock() {
            guard.take();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

/// Snapshot of aggregate asset loading progress across all asset types in [`AssetServer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AssetLoadProgress {
    /// Number of assets currently queued, reading I/O, waiting on dependencies,
    /// decoding on a worker thread, or awaiting GPU upload commit.
    pub pending: usize,
    /// Number of assets completed (loaded or failed) during the current active loading batch.
    /// Resets to `0` once `pending` returns to `0`.
    pub completed: usize,
    /// Total number of assets in the current active loading batch (`completed + pending`).
    pub total: usize,
}

impl AssetLoadProgress {
    /// Returns `true` when at least one asset is currently loading or awaiting GPU commit.
    #[inline]
    #[must_use]
    pub const fn is_loading(&self) -> bool {
        self.pending > 0
    }

    /// Returns completion progress in `[0.0, 1.0]`. Returns `1.0` when idle (`total == 0`).
    #[inline]
    #[must_use]
    pub fn fraction(&self) -> f32 {
        if self.total == 0 {
            1.0
        } else {
            (self.completed as f32 / self.total as f32).clamp(0.0, 1.0)
        }
    }
}

/// Thread-safe (`Send + Sync`) unified asset manager with handle-based ref-counting,
/// dependency graph tracking, off-thread CPU decoding, and budgeted main-thread GPU commits.
pub struct AssetServer {
    config: AssetServerConfig,
    shared: Mutex<SharedLoadState>,
    drop_rx: Mutex<Receiver<UntypedAssetId>>,
    storages: HashMap<TypeId, Box<dyn ErasedAssetStorage>>,
    loaders_by_ext: HashMap<(TypeId, String), Arc<dyn ErasedAssetLoader>>,
    default_loaders: HashMap<TypeId, Arc<dyn ErasedAssetLoader>>,
    graph: AssetGraph,
    asset_paths: HashMap<UntypedAssetId, AssetPath>,
    pending_tasks: HashMap<UntypedAssetId, PendingTask>,
    in_flight_io: HashMap<IoHandle, UntypedAssetId>,
    next_task_seq: u64,
    batch_completed: usize,
    decoded_ready: Arc<Mutex<Vec<DecodedResult>>>,
    worker: Option<DecodeWorker>,
}

impl Default for AssetServer {
    fn default() -> Self {
        Self::new()
    }
}

impl AssetServer {
    /// Creates an [`AssetServer`] with a dedicated background CPU decode worker thread.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(AssetServerConfig::default())
    }

    /// Creates an [`AssetServer`] that decodes inline inside [`Self::update`]
    /// (ideal for deterministic single-step unit tests).
    #[must_use]
    pub fn new_inline() -> Self {
        Self::with_config(AssetServerConfig {
            execution_mode: AssetExecutionMode::Inline,
            ..AssetServerConfig::default()
        })
    }

    #[must_use]
    pub fn with_config(config: AssetServerConfig) -> Self {
        let (drop_tx, drop_rx) = mpsc::channel();
        let decoded_ready = Arc::new(Mutex::new(Vec::new()));

        let worker = if config.execution_mode == AssetExecutionMode::Background {
            let (tx, rx) = mpsc::channel::<DecodeJob>();
            let ready_clone = Arc::clone(&decoded_ready);
            let handle = thread::Builder::new()
                .name("replicant-asset-decode".to_string())
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        let ctx = LoadContext::new(job.path);
                        let result = job.loader.decode_erased(&job.root_bytes, &job.deps, &ctx);
                        ready_clone
                            .lock()
                            .expect("asset decoded_ready mutex poisoned")
                            .push(DecodedResult {
                                id: job.id,
                                seq: job.seq,
                                result,
                            });
                    }
                })
                .expect("failed to spawn replicant-asset-decode worker thread");
            Some(DecodeWorker {
                tx: Mutex::new(Some(tx)),
                thread: Some(handle),
            })
        } else {
            None
        };

        Self {
            config,
            shared: Mutex::new(SharedLoadState::new(drop_tx)),
            drop_rx: Mutex::new(drop_rx),
            storages: HashMap::new(),
            loaders_by_ext: HashMap::new(),
            default_loaders: HashMap::new(),
            graph: AssetGraph::new(),
            asset_paths: HashMap::new(),
            pending_tasks: HashMap::new(),
            in_flight_io: HashMap::new(),
            next_task_seq: 1,
            batch_completed: 0,
            decoded_ready,
            worker,
        }
    }

    /// Registers an [`Asset`] type so its typed [`Assets<T>`] storage exists (even if only
    /// populated with runtime/procedural assets).
    pub fn register_asset<T: Asset>(&mut self) {
        self.storages
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Box::new(Assets::<T>::new()));
    }

    /// Registers an [`AssetLoader`] for all extensions it declares and ensures [`Assets<L::Asset>`]
    /// storage is initialized.
    pub fn register_loader<L: AssetLoader>(&mut self, loader: L) {
        self.register_asset::<L::Asset>();
        let type_id = TypeId::of::<L::Asset>();
        let erased: Arc<dyn ErasedAssetLoader> = Arc::new(TypedLoaderAdapter { loader });
        for &ext in erased.extensions() {
            self.loaders_by_ext
                .insert((type_id, ext.to_ascii_lowercase()), Arc::clone(&erased));
        }
        self.default_loaders.entry(type_id).or_insert(erased);
    }

    /// Requests an async load of `path` as asset type `T` with [`IoPriority::Normal`].
    ///
    /// Thread-safe (`&self`): may be called concurrently from Cerberus worker systems.
    /// Repeated calls for the same `(T, path)` return a cloned strong [`Handle<T>`] to the
    /// existing slot (path deduplication).
    #[must_use]
    pub fn load<T: Asset>(&self, path: AssetPath) -> Handle<T> {
        self.load_with_priority(path, IoPriority::Normal)
    }

    /// Requests an async load from a parsed [`AssetPath`] with the given [`IoPriority`].
    ///
    /// Thread-safe (`&self`): deduplicates live handles by `(TypeId::of::<T>(), path)`.
    #[must_use]
    pub fn load_with_priority<T: Asset>(&self, path: AssetPath, priority: IoPriority) -> Handle<T> {
        let mut shared = self.shared.lock().expect("asset shared mutex poisoned");
        let (untyped, _) = shared.get_or_alloc_untyped(TypeId::of::<T>(), path, priority);
        untyped
            .try_typed::<T>()
            .expect("allocated UntypedHandle must match requested Asset type")
    }

    /// Requests an async load from a path string (e.g. `"textures/hero.ktx2"` or
    /// `"assets://models/scene.glb"`) with [`IoPriority::Normal`].
    pub fn load_str<T: Asset>(&self, raw: &str) -> Result<Handle<T>, AssetError> {
        let path = AssetPath::parse(raw)?;
        Ok(self.load_with_priority(path, IoPriority::Normal))
    }

    /// Requests an async load from a path string with explicit [`IoPriority`].
    pub fn load_str_with_priority<T: Asset>(
        &self,
        raw: &str,
        priority: IoPriority,
    ) -> Result<Handle<T>, AssetError> {
        let path = AssetPath::parse(raw)?;
        Ok(self.load_with_priority(path, priority))
    }

    /// Inserts an already-constructed runtime/procedural asset directly into [`Assets<T>`]
    /// and returns a strong ref-counted [`Handle<T>`].
    pub fn add<T: Asset>(&mut self, value: T) -> Handle<T> {
        self.register_asset::<T>();
        let (untyped_id, notifier) = self
            .shared
            .lock()
            .expect("asset shared mutex poisoned")
            .alloc_runtime_untyped(TypeId::of::<T>());
        let id = AssetId::<T>::new(untyped_id.index, untyped_id.generation);
        let weak = Arc::downgrade(&notifier);

        if let Some(assets) = self.assets_mut::<T>() {
            assets.insert_loaded(id, None, value, weak);
        }
        Handle::new(id, notifier)
    }

    /// Queues an in-place reload of an existing asset handle.
    ///
    /// Preserves `id` and existing live asset data until the reloaded version commits.
    pub fn reload<T: Asset>(&self, id: AssetId<T>) {
        self.reload_untyped(id.untyped(), IoPriority::Normal);
    }

    /// Queues an in-place reload of an existing untyped asset ID.
    pub fn reload_untyped(&self, id: UntypedAssetId, priority: IoPriority) {
        self.shared
            .lock()
            .expect("asset shared mutex poisoned")
            .pending_commands
            .push(ServerCommand::Reload { id, priority });
    }

    /// Requests best-effort cancellation of an in-flight load.
    pub fn cancel<T: Asset>(&self, id: AssetId<T>) {
        self.shared
            .lock()
            .expect("asset shared mutex poisoned")
            .pending_commands
            .push(ServerCommand::Cancel { id: id.untyped() });
    }

    /// Clears path deduplication caches, pending load tasks, and dependency graph entries
    /// while preserving registered asset storages, loaders, and generational allocators.
    ///
    /// Intended for switching mounted asset roots (e.g. switching projects in the editor) so
    /// relative asset paths from the previous project cannot alias with the newly mounted root.
    pub fn clear_for_remount(&mut self, fs: &FileSystem) {
        {
            let mut shared = self.shared.lock().expect("asset shared mutex poisoned");
            shared.path_to_handle.clear();
            shared.pending_commands.clear();
        }
        for (&io_handle, _) in &self.in_flight_io {
            fs.cancel(io_handle);
        }
        self.in_flight_io.clear();
        self.pending_tasks.clear();
        self.asset_paths.clear();
        self.batch_completed = 0;
        self.graph = AssetGraph::new();
        self.decoded_ready
            .lock()
            .expect("asset decoded_ready mutex poisoned")
            .clear();
    }

    /// Notifies the server that a raw VFS file changed (e.g. from a file watcher),
    /// queuing reloads for all directly or transitively dependent assets in bottom-up
    /// topological order.
    ///
    /// Returns the list of affected [`UntypedAssetId`]s queued for reload.
    pub fn notify_file_changed(&self, uri: &VfsUri) -> Vec<UntypedAssetId> {
        let mut affected_ids = Vec::new();
        let mut seen = std::collections::HashSet::new();

        // 1. Direct assets whose own source URI matches `uri`.
        for (&id, path) in &self.asset_paths {
            if path.uri() == uri && seen.insert(id) {
                affected_ids.push(id);
            }
        }

        // 2. Reverse-topological dependents of `GraphNode::RawFile(uri)` and of each matched asset.
        let mut roots = vec![GraphNode::RawFile(uri.clone())];
        for &id in &affected_ids {
            roots.push(GraphNode::Asset(id));
        }

        for root in roots {
            for node in self.graph.transitive_dependents_topo(&root) {
                if let GraphNode::Asset(dep_id) = node
                    && seen.insert(dep_id)
                {
                    affected_ids.push(dep_id);
                }
            }
        }

        if !affected_ids.is_empty() {
            let mut shared = self.shared.lock().expect("asset shared mutex poisoned");
            for &id in &affected_ids {
                shared.pending_commands.push(ServerCommand::Reload {
                    id,
                    priority: IoPriority::Streaming,
                });
            }
        }

        affected_ids
    }

    /// Lock-free read access to the typed [`Assets<T>`] storage.
    #[must_use]
    pub fn assets<T: Asset>(&self) -> Option<&Assets<T>> {
        self.storages
            .get(&TypeId::of::<T>())
            .and_then(|s| s.as_any().downcast_ref::<Assets<T>>())
    }

    /// Exclusive access to the typed [`Assets<T>`] storage.
    pub fn assets_mut<T: Asset>(&mut self) -> Option<&mut Assets<T>> {
        self.storages
            .get_mut(&TypeId::of::<T>())
            .and_then(|s| s.as_any_mut().downcast_mut::<Assets<T>>())
    }

    /// Lock-free read access to a loaded asset value.
    #[must_use]
    pub fn get<T: Asset>(&self, id: AssetId<T>) -> Option<&T> {
        self.assets::<T>()?.get(id)
    }

    /// Lock-free read access to an asset's [`LoadState`].
    #[must_use]
    pub fn state<T: Asset>(&self, id: AssetId<T>) -> Option<&LoadState> {
        self.assets::<T>()?.state(id)
    }

    /// Lock-free read access to an asset's [`AssetEpoch`].
    #[must_use]
    pub fn epoch<T: Asset>(&self, id: AssetId<T>) -> Option<AssetEpoch> {
        self.assets::<T>()?.epoch(id)
    }

    /// Returns the source [`AssetPath`] associated with `id`, if the asset was loaded from a path
    /// (including handles queued for loading that have not yet been drained by [`Self::update`]).
    #[must_use]
    pub fn path<T: Asset>(&self, id: AssetId<T>) -> Option<AssetPath> {
        self.path_untyped(id.untyped())
    }

    /// Returns the source [`AssetPath`] associated with an [`UntypedAssetId`], if any.
    #[must_use]
    pub fn path_untyped(&self, id: UntypedAssetId) -> Option<AssetPath> {
        if let Some(path) = self.asset_paths.get(&id) {
            return Some(path.clone());
        }
        let shared = self.shared.lock().expect("asset shared mutex poisoned");
        shared.pending_commands.iter().rev().find_map(|cmd| match cmd {
            ServerCommand::Load {
                id: cmd_id, path, ..
            } if *cmd_id == id => Some(path.clone()),
            _ => None,
        })
    }

    /// Returns `true` if `id` and all its transitive managed asset dependencies are [`LoadState::Loaded`].
    #[must_use]
    pub fn is_loaded_with_deps<T: Asset>(&self, id: AssetId<T>) -> bool {
        let untyped = id.untyped();
        if !self
            .storages
            .get(&untyped.type_id)
            .and_then(|s| s.state_erased(untyped))
            .is_some_and(|st| st.is_loaded())
        {
            return false;
        }

        for node in self.graph.transitive_dependencies(&GraphNode::Asset(untyped)) {
            if let GraphNode::Asset(dep_id) = node {
                let dep_loaded = self
                    .storages
                    .get(&dep_id.type_id)
                    .and_then(|s| s.state_erased(dep_id))
                    .is_some_and(|st| st.is_loaded());
                if !dep_loaded {
                    return false;
                }
            }
        }
        true
    }

    /// Returns a read-only view of the [`AssetGraph`].
    #[must_use]
    pub fn graph(&self) -> &AssetGraph {
        &self.graph
    }

    /// Returns a lightweight snapshot of aggregate asset loading progress across all asset types.
    ///
    /// Safe to poll from UI/status bars. Counts queued commands, active I/O reads, dependency
    /// waits, off-thread decodes, and decoded payloads awaiting main-thread GPU upload commit.
    #[must_use]
    pub fn load_progress(&self) -> AssetLoadProgress {
        let pending_cmds = self.pending_command_count();
        let pending = self.pending_tasks.len() + pending_cmds;
        if pending == 0 {
            return AssetLoadProgress::default();
        }
        let completed = self.batch_completed;
        AssetLoadProgress {
            pending,
            completed,
            total: completed + pending,
        }
    }

    fn pending_command_count(&self) -> usize {
        let shared = self.shared.lock().expect("asset shared mutex poisoned");
        shared
            .pending_commands
            .iter()
            .filter(|cmd| match cmd {
                ServerCommand::Load { id, .. } | ServerCommand::Reload { id, .. } => {
                    !self.pending_tasks.contains_key(id)
                }
                ServerCommand::Cancel { .. } => false,
            })
            .count()
    }

    fn maybe_reset_batch_completed(&mut self) {
        if self.pending_tasks.is_empty() && self.pending_command_count() == 0 {
            self.batch_completed = 0;
        }
    }

    /// Drains accumulated [`AssetEvent<T>`]s for asset type `T`.
    pub fn drain_events<T: Asset>(&mut self) -> Vec<AssetEvent<T>> {
        self.assets_mut::<T>()
            .map(Assets::drain_events)
            .unwrap_or_default()
    }

    /// Processes queued load/reload/cancel commands, advances incoming [`IoCompletion`]s,
    /// checks dependency readiness, and dispatches ready decode jobs.
    ///
    /// Safe to run on a Cerberus worker thread (`Send + Sync`).
    pub fn update(&mut self, fs: &FileSystem, completions: &[IoCompletion]) {
        self.drain_commands(fs);

        for completion in completions {
            self.handle_io_completion(fs, completion);
        }

        self.advance_waiting_typed_deps(fs);
        self.maybe_reset_batch_completed();
    }

    /// Main-thread commit pass: uploads ready decoded payloads up to `max_uploads_per_frame`
    /// and garbage-collects assets whose strong ref-count has dropped to 0.
    pub fn commit_gpu(&mut self, fs: &FileSystem, ctx: &mut GpuUploadContext<'_>) {
        // 1. Commit decoded payloads up to frame budget.
        let budget = self.config.max_uploads_per_frame.max(1);
        let ready_batch: Vec<DecodedResult> = {
            let mut guard = self
                .decoded_ready
                .lock()
                .expect("asset decoded_ready mutex poisoned");
            let take = guard.len().min(budget);
            guard.drain(..take).collect()
        };

        for item in ready_batch {
            let task_match = self.pending_tasks.get(&item.id).map(|t| (t.seq, t.cancelled));
            match task_match {
                Some((seq, _)) if seq != item.seq => {
                    // Superseded by a newer reload task; ignore stale decode result.
                    continue;
                }
                None => {
                    // Task was already cancelled/cleared; ignore stale decode result.
                    continue;
                }
                Some((_, cancelled)) => {
                    self.pending_tasks.remove(&item.id);
                    if cancelled {
                        self.set_state_erased(item.id, LoadState::Failed(AssetError::Cancelled));
                        continue;
                    }
                }
            }

            // Skip if all strong handles were dropped while decoding in the background.
            let still_alive = self
                .storages
                .get(&item.id.type_id)
                .is_some_and(|s| s.has_live_strong_refs_erased(item.id));
            if !still_alive {
                continue;
            }

            match item.result {
                Err(err) => {
                    self.set_state_erased(item.id, LoadState::Failed(err));
                }
                Ok(decoded) => {
                    if let Some(storage) = self.storages.get_mut(&item.id.type_id) {
                        let _ = storage.commit_decoded_erased(item.id, decoded, ctx);
                    }
                }
            }
            self.batch_completed = self.batch_completed.saturating_add(1);
        }

        // 2. Garbage-collect all assets whose strong ref-count reached 0 (including cascading drops).
        self.collect_garbage(fs, ctx);
        self.maybe_reset_batch_completed();
    }

    /// Retires all resident assets across all registered types and clears internal state.
    pub fn retire_all(&mut self, ctx: &mut GpuUploadContext<'_>) -> Result<(), AssetError> {
        self.pending_tasks.clear();
        self.in_flight_io.clear();
        self.asset_paths.clear();
        self.batch_completed = 0;
        self.graph = AssetGraph::new();
        {
            let mut shared = self.shared.lock().expect("asset shared mutex poisoned");
            shared.path_to_handle.clear();
            shared.pending_commands.clear();
        }
        for storage in self.storages.values_mut() {
            storage.retire_all_erased(ctx)?;
        }
        Ok(())
    }

    fn drain_commands(&mut self, fs: &FileSystem) {
        let commands = {
            let mut shared = self.shared.lock().expect("asset shared mutex poisoned");
            std::mem::take(&mut shared.pending_commands)
        };

        for cmd in commands {
            match cmd {
                ServerCommand::Load {
                    id,
                    path,
                    priority,
                    weak_notifier,
                } => {
                    if let Some(storage) = self.storages.get_mut(&id.type_id) {
                        storage.ensure_slot_erased(
                            id,
                            Some(path.clone()),
                            LoadState::Queued,
                            weak_notifier,
                        );
                    } else {
                        continue;
                    }
                    self.asset_paths.insert(id, path.clone());
                    self.start_load_task(fs, id, path, priority);
                }
                ServerCommand::Reload { id, priority } => {
                    let Some(path) = self.asset_paths.get(&id).cloned() else {
                        continue;
                    };
                    // Cancel any in-flight load for this same asset before starting reload.
                    self.cancel_pending_io(fs, id);
                    self.pending_tasks.remove(&id);
                    self.start_load_task(fs, id, path, priority);
                }
                ServerCommand::Cancel { id } => {
                    self.cancel_pending_io(fs, id);
                    if self.pending_tasks.remove(&id).is_some() {
                        self.set_state_erased(id, LoadState::Failed(AssetError::Cancelled));
                    }
                }
            }
        }
    }

    fn start_load_task(
        &mut self,
        fs: &FileSystem,
        id: UntypedAssetId,
        path: AssetPath,
        priority: IoPriority,
    ) {
        let Some(loader) = self.resolve_loader(id.type_id, &path) else {
            let err = match path.extension() {
                Some(ext) => AssetError::NoLoaderForExtension {
                    extension: ext.to_string(),
                    uri: path.uri().clone(),
                },
                None => AssetError::LoaderNotRegistered {
                    type_name: "unknown",
                },
            };
            self.set_state_erased(id, LoadState::Failed(err));
            return;
        };

        let root_handle = fs.submit(
            IoRequest::read_all(path.domain(), path.path().clone()).with_priority(priority),
        );
        let seq = self.next_task_seq;
        self.next_task_seq = self.next_task_seq.wrapping_add(1).max(1);
        self.in_flight_io.insert(root_handle, id);
        self.pending_tasks.insert(
            id,
            PendingTask {
                seq,
                path,
                priority,
                loader,
                stage: PendingStage::WaitingRoot { root_handle },
                cancelled: false,
            },
        );
        self.set_state_erased(id, LoadState::LoadingIo);
    }

    fn resolve_loader(
        &self,
        type_id: TypeId,
        path: &AssetPath,
    ) -> Option<Arc<dyn ErasedAssetLoader>> {
        if let Some(ext) = path.extension()
            && let Some(loader) = self
                .loaders_by_ext
                .get(&(type_id, ext.to_ascii_lowercase()))
        {
            return Some(Arc::clone(loader));
        }
        self.default_loaders.get(&type_id).map(Arc::clone)
    }

    fn cancel_pending_io(&mut self, fs: &FileSystem, id: UntypedAssetId) {
        let Some(task) = self.pending_tasks.get(&id) else {
            return;
        };
        match &task.stage {
            PendingStage::WaitingRoot { root_handle } => {
                self.in_flight_io.remove(root_handle);
                fs.cancel(*root_handle);
            }
            PendingStage::WaitingDeps(state) => {
                for &handle in state.pending_raw.keys() {
                    self.in_flight_io.remove(&handle);
                    fs.cancel(handle);
                }
            }
            PendingStage::Decoding => {}
        }
    }

    fn handle_io_completion(&mut self, fs: &FileSystem, completion: &IoCompletion) {
        let Some(id) = self.in_flight_io.remove(&completion.handle) else {
            return;
        };

        let Some(task) = self.pending_tasks.get(&id) else {
            return;
        };
        if task.cancelled {
            self.pending_tasks.remove(&id);
            self.set_state_erased(id, LoadState::Failed(AssetError::Cancelled));
            return;
        }

        let bytes = match &completion.result {
            Ok(IoPayload::Bytes(b)) => b.clone(),
            Ok(_) => {
                self.pending_tasks.remove(&id);
                self.batch_completed = self.batch_completed.saturating_add(1);
                self.set_state_erased(
                    id,
                    LoadState::Failed(AssetError::Decode(
                        "unexpected non-bytes IoPayload for asset read".to_string(),
                    )),
                );
                return;
            }
            Err(io_err) => {
                self.pending_tasks.remove(&id);
                self.batch_completed = self.batch_completed.saturating_add(1);
                self.set_state_erased(id, LoadState::Failed(AssetError::Io(io_err.clone())));
                return;
            }
        };

        let is_waiting_root = matches!(
            self.pending_tasks.get(&id).map(|t| &t.stage),
            Some(PendingStage::WaitingRoot { .. })
        );

        if is_waiting_root {
            self.handle_root_bytes(fs, id, bytes);
        } else {
            self.handle_dep_bytes(id, completion.handle, bytes);
        }
    }

    fn handle_root_bytes(&mut self, fs: &FileSystem, id: UntypedAssetId, bytes: Vec<u8>) {
        let (seq, path, priority, loader) = {
            let Some(task) = self.pending_tasks.get(&id) else {
                return;
            };
            (task.seq, task.path.clone(), task.priority, Arc::clone(&task.loader))
        };

        let ctx = LoadContext::new(path.clone());
        let deps = match loader.discover_dependencies(&bytes, &ctx) {
            Ok(deps) => deps,
            Err(err) => {
                self.pending_tasks.remove(&id);
                self.batch_completed = self.batch_completed.saturating_add(1);
                self.set_state_erased(id, LoadState::Failed(err));
                return;
            }
        };

        if deps.is_empty() {
            let _ = self
                .graph
                .replace_dependencies(GraphNode::Asset(id), std::iter::empty());
            if let Some(task) = self.pending_tasks.get_mut(&id) {
                task.stage = PendingStage::Decoding;
            }
            self.set_state_erased(id, LoadState::Decoding);
            self.dispatch_decode(DecodeJob {
                id,
                seq,
                path,
                root_bytes: bytes,
                deps: LoadedDependencies::new(),
                loader,
            });
            return;
        }

        // Resolve typed-asset dependencies (allocating/deduplicating handles) and validate
        // the dependency graph for cycles before submitting any external I/O.
        let mut graph_children = Vec::with_capacity(deps.len());
        let mut raw_uris = Vec::new();
        let mut typed_handles: Vec<(AssetPath, UntypedHandle)> = Vec::new();

        for dep in deps {
            match dep {
                AssetDependency::RawFile(uri) => {
                    graph_children.push(GraphNode::RawFile(uri.clone()));
                    raw_uris.push(uri);
                }
                AssetDependency::TypedAsset {
                    type_id,
                    path: dep_path,
                } => {
                    let handle = {
                        let mut shared = self.shared.lock().expect("asset shared mutex poisoned");
                        let (h, _) = shared.get_or_alloc_untyped(type_id, dep_path.clone(), priority);
                        h
                    };
                    graph_children.push(GraphNode::Asset(handle.id()));
                    typed_handles.push((dep_path, handle));
                }
            }
        }

        if let Err(cycle) = self
            .graph
            .replace_dependencies(GraphNode::Asset(id), graph_children)
        {
            let cycle_strs: Vec<String> = cycle.into_iter().map(|n| n.to_string()).collect();
            self.pending_tasks.remove(&id);
            self.batch_completed = self.batch_completed.saturating_add(1);
            self.set_state_erased(id, LoadState::Failed(AssetError::DependencyCycle(cycle_strs)));
            // Drain any newly queued commands cleanly on next update; handles dropped here will GC.
            return;
        }

        // Drain newly spawned typed-asset load commands so their I/O starts immediately.
        self.drain_commands(fs);

        let mut pending_raw = HashMap::with_capacity(raw_uris.len());
        for uri in raw_uris {
            let h = fs.submit(
                IoRequest::read_all(uri.domain, uri.path.clone()).with_priority(priority),
            );
            self.in_flight_io.insert(h, id);
            pending_raw.insert(h, uri);
        }

        let mut pending_typed = HashMap::new();
        let mut loaded_typed = HashMap::new();
        for (dep_path, handle) in typed_handles {
            let dep_id = handle.id();
            let already_loaded = self
                .storages
                .get(&dep_id.type_id)
                .and_then(|s| s.state_erased(dep_id))
                .is_some_and(|st| st.is_loaded());
            if !already_loaded {
                pending_typed.insert(dep_id, dep_path.clone());
            }
            loaded_typed.insert(dep_path, handle);
        }

        let ready_now = pending_raw.is_empty() && pending_typed.is_empty();
        if let Some(task) = self.pending_tasks.get_mut(&id) {
            if ready_now {
                let mut loaded_deps = LoadedDependencies::new();
                for (p, h) in loaded_typed {
                    loaded_deps.insert_typed(p, h);
                }
                task.stage = PendingStage::Decoding;
                self.set_state_erased(id, LoadState::Decoding);
                self.dispatch_decode(DecodeJob {
                    id,
                    seq,
                    path,
                    root_bytes: bytes,
                    deps: loaded_deps,
                    loader,
                });
            } else {
                task.stage = PendingStage::WaitingDeps(Box::new(WaitingDepsState {
                    root_bytes: bytes,
                    pending_raw,
                    loaded_raw: HashMap::new(),
                    pending_typed,
                    loaded_typed,
                }));
                self.set_state_erased(id, LoadState::LoadingDeps);
            }
        }
    }

    fn handle_dep_bytes(&mut self, id: UntypedAssetId, io_handle: IoHandle, bytes: Vec<u8>) {
        let mut ready_job: Option<DecodeJob> = None;

        if let Some(task) = self.pending_tasks.get_mut(&id)
            && let PendingStage::WaitingDeps(state) = &mut task.stage
        {
            if let Some(uri) = state.pending_raw.remove(&io_handle) {
                state.loaded_raw.insert(uri, bytes);
            }
            if state.pending_raw.is_empty() && state.pending_typed.is_empty() {
                let mut deps = LoadedDependencies::new();
                for (uri, data) in std::mem::take(&mut state.loaded_raw) {
                    deps.insert_raw(uri, data);
                }
                for (p, h) in std::mem::take(&mut state.loaded_typed) {
                    deps.insert_typed(p, h);
                }
                ready_job = Some(DecodeJob {
                    id,
                    seq: task.seq,
                    path: task.path.clone(),
                    root_bytes: std::mem::take(&mut state.root_bytes),
                    deps,
                    loader: Arc::clone(&task.loader),
                });
                task.stage = PendingStage::Decoding;
            }
        }

        if let Some(job) = ready_job {
            self.set_state_erased(id, LoadState::Decoding);
            self.dispatch_decode(job);
        }
    }

    fn advance_waiting_typed_deps(&mut self, fs: &FileSystem) {
        let candidate_ids: Vec<UntypedAssetId> = self
            .pending_tasks
            .iter()
            .filter_map(|(&id, task)| match &task.stage {
                PendingStage::WaitingDeps(state) if !state.pending_typed.is_empty() => Some(id),
                _ => None,
            })
            .collect();

        for id in candidate_ids {
            let mut failed_dep: Option<(AssetPath, AssetError)> = None;
            let mut completed_deps = Vec::new();

            if let Some(task) = self.pending_tasks.get(&id)
                && let PendingStage::WaitingDeps(state) = &task.stage
            {
                for (&dep_id, dep_path) in &state.pending_typed {
                    if let Some(state) = self
                        .storages
                        .get(&dep_id.type_id)
                        .and_then(|s| s.state_erased(dep_id))
                    {
                        match state {
                            LoadState::Loaded => completed_deps.push(dep_id),
                            LoadState::Failed(err) => {
                                failed_dep = Some((dep_path.clone(), err));
                                break;
                            }
                            _ => {}
                        }
                    }
                }
            }

            if let Some((dep_path, err)) = failed_dep {
                self.cancel_pending_io(fs, id);
                self.pending_tasks.remove(&id);
                self.batch_completed = self.batch_completed.saturating_add(1);
                self.set_state_erased(
                    id,
                    LoadState::Failed(AssetError::DependencyFailed {
                        dependency: dep_path.to_string(),
                        reason: err.to_string(),
                    }),
                );
                continue;
            }

            if completed_deps.is_empty() {
                continue;
            }

            let mut ready_job = None;
            if let Some(task) = self.pending_tasks.get_mut(&id)
                && let PendingStage::WaitingDeps(state) = &mut task.stage
            {
                for dep_id in completed_deps {
                    state.pending_typed.remove(&dep_id);
                }
                if state.pending_raw.is_empty() && state.pending_typed.is_empty() {
                    let mut deps = LoadedDependencies::new();
                    for (uri, data) in std::mem::take(&mut state.loaded_raw) {
                        deps.insert_raw(uri, data);
                    }
                    for (p, h) in std::mem::take(&mut state.loaded_typed) {
                        deps.insert_typed(p, h);
                    }
                    ready_job = Some(DecodeJob {
                        id,
                        seq: task.seq,
                        path: task.path.clone(),
                        root_bytes: std::mem::take(&mut state.root_bytes),
                        deps,
                        loader: Arc::clone(&task.loader),
                    });
                    task.stage = PendingStage::Decoding;
                }
            }

            if let Some(job) = ready_job {
                self.set_state_erased(id, LoadState::Decoding);
                self.dispatch_decode(job);
            }
        }
    }

    fn dispatch_decode(&mut self, job: DecodeJob) {
        match self.config.execution_mode {
            AssetExecutionMode::Inline => {
                let ctx = LoadContext::new(job.path);
                let result = job.loader.decode_erased(&job.root_bytes, &job.deps, &ctx);
                self.decoded_ready
                    .lock()
                    .expect("asset decoded_ready mutex poisoned")
                    .push(DecodedResult {
                        id: job.id,
                        seq: job.seq,
                        result,
                    });
            }
            AssetExecutionMode::Background => {
                if let Some(worker) = &self.worker
                    && let Ok(guard) = worker.tx.lock()
                    && let Some(tx) = guard.as_ref()
                {
                    let _ = tx.send(job);
                }
            }
        }
    }

    fn set_state_erased(&mut self, id: UntypedAssetId, state: LoadState) {
        if let Some(storage) = self.storages.get_mut(&id.type_id) {
            storage.set_state_erased(id, state);
        }
    }

    fn collect_garbage(&mut self, fs: &FileSystem, ctx: &mut GpuUploadContext<'_>) {
        // Loop until drained so cascading drops (parent asset dropping child Handle<T>)
        // are collected within the same frame.
        loop {
            let dropped_id = {
                let rx = self.drop_rx.lock().expect("asset drop_rx mutex poisoned");
                rx.try_recv().ok()
            };
            let Some(id) = dropped_id else {
                break;
            };

            let still_alive = self
                .storages
                .get(&id.type_id)
                .is_some_and(|s| s.has_live_strong_refs_erased(id));
            if still_alive {
                continue;
            }

            self.cancel_pending_io(fs, id);
            self.pending_tasks.remove(&id);
            self.graph.remove_node(&GraphNode::Asset(id));
            let removed_path = self.asset_paths.remove(&id);

            let storage_path = if let Some(storage) = self.storages.get_mut(&id.type_id) {
                storage.remove_and_retire_erased(id, ctx).ok().flatten()
            } else {
                None
            };

            let path_to_evict = removed_path.or(storage_path);
            let mut shared = self.shared.lock().expect("asset shared mutex poisoned");
            if let Some(path) = path_to_evict {
                let key = (id.type_id, path);
                if let Some(weak) = shared.path_to_handle.get(&key)
                    && weak.strong_count() == 0
                {
                    shared.path_to_handle.remove(&key);
                }
            }
            if let Some(alloc) = shared.allocators.get_mut(&id.type_id) {
                alloc.free(id.index, id.generation);
            }
        }
    }
}


