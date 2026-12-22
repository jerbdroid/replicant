use std::collections::HashMap;
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use cerberus::events::{EventReader, EventWriter};
use cerberus::scheduler::{NonSendMut, Res, ResMut};
use replicant_gfx::{
    BindlessSamplerIndex, BindlessStorageBufferIndex, BindlessTextureIndex, CullMode,
    DrawPhaseMask, GraphicsEngine, MaterialDesc, MaterialId, MaterialRegistry, MeshId,
    MeshRegistry, PbrMaterialPushConstants, PhaseTargetTable, PipelineRegistry, SamplerCache,
    ShaderLibrary, ShaderProgramId, TextureHandle, TextureRegistry, VertexLayoutRegistry,
};
use replicant_io::{
    FileSystem, IoCompletion, IoHandle, IoPayload, IoPriority, IoRequest, StorageDomain, VfsPath,
};
use replicant_rhi::{Handle, HandlePool, RhiResult};

use crate::decode::{
    DecodedAlphaMode, DecodedCamera, DecodedGltfScene, DecodedLight, DecodedNode, DecodedScene,
    collect_external_dependencies, decode_gltf_scene, parse_gltf_document,
};
use crate::error::GltfError;

pub enum GltfAssetTag {}

/// Generational handle identifying an in-flight or loaded glTF 2.0 / GLB asset in [`GltfLoader`].
pub type GltfAssetId = Handle<GltfAssetTag>;

/// Execution mode for CPU glTF/image decoding in [`GltfLoader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GltfExecutionMode {
    /// Decodes meshes and PNG/JPEG images on a dedicated background worker thread so
    /// [`poll_gltf_io_system`] never stalls the frame schedule.
    #[default]
    Background,
    /// Decodes directly inside [`poll_gltf_io_system`] (which itself runs on a Cerberus worker
    /// thread) for deterministic single-step testing.
    Inline,
}

/// Lifecycle state of a [`GltfAssetId`] tracked by [`GltfLoader`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GltfLoadState {
    Pending,
    Loaded,
    Failed(GltfError),
}

/// Cerberus event emitted by [`upload_gltf_assets_system`] (or [`poll_gltf_io_system`] on I/O
/// error) when a glTF asset finishes loading or fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GltfLoadEvent {
    Loaded {
        id: GltfAssetId,
        path: VfsPath,
    },
    Failed {
        id: GltfAssetId,
        path: VfsPath,
        error: GltfError,
    },
}

/// Single uploaded primitive within a [`LoadedGltfMesh`], ready to attach to a `MeshRenderer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadedGltfPrimitive {
    pub mesh: MeshId,
    pub submesh: u16,
    pub material: MaterialId,
    pub phases: DrawPhaseMask,
}

/// Uploaded glTF mesh containing all its submesh/material primitive bindings.
#[derive(Debug, Clone)]
pub struct LoadedGltfMesh {
    pub name: Option<String>,
    pub primitives: Vec<LoadedGltfPrimitive>,
}

/// GPU-uploaded glTF 2.0 / GLB asset stored inside [`GltfLoader`].
///
/// Owns its uploaded [`MeshId`]s, [`MaterialId`]s, and [`TextureHandle`]s; call
/// [`GltfLoader::remove`] or [`LoadedGltf::retire`] to release GPU resources cleanly.
#[derive(Debug, Clone)]
pub struct LoadedGltf {
    pub path: VfsPath,
    pub owned_meshes: Vec<MeshId>,
    pub owned_materials: Vec<MaterialId>,
    pub owned_textures: Vec<TextureHandle>,
    pub meshes: Vec<LoadedGltfMesh>,
    pub cameras: Vec<DecodedCamera>,
    pub lights: Vec<DecodedLight>,
    pub nodes: Vec<DecodedNode>,
    pub scenes: Vec<DecodedScene>,
    pub default_scene: Option<usize>,
}

impl LoadedGltf {
    /// Retires all GPU meshes, materials, and textures owned by this asset.
    pub fn retire(
        &self,
        engine: &mut GraphicsEngine,
        meshes: &mut MeshRegistry,
        materials: &mut MaterialRegistry,
        textures: &mut TextureRegistry,
    ) -> RhiResult<()> {
        for &mesh_id in &self.owned_meshes {
            let _ = meshes.remove_mesh(mesh_id, engine)?;
        }
        for &mat_id in &self.owned_materials {
            let _ = materials.remove_material(mat_id);
        }
        for &tex_handle in &self.owned_textures {
            let _ = textures.remove(tex_handle, engine)?;
        }
        Ok(())
    }
}

/// Resource configuring how [`upload_gltf_assets_system`] compiles PBR materials and uploads
/// decoded glTF assets on the main thread.
#[derive(Debug, Clone)]
pub struct GltfUploadConfig {
    pub pbr_program: ShaderProgramId,
    pub vertex_layout_hash: u64,
    pub targets: PhaseTargetTable,
    pub scene_lighting_buffer: BindlessStorageBufferIndex,
    pub generate_mipmaps: bool,
    pub max_uploads_per_frame: usize,
    /// When `true`, compiled PBR materials output linear HDR radiance (skipping inline ACES
    /// tonemapping) for use with multi-pass HDR pipelines such as [`replicant_gfx::HdrForwardPipeline`].
    pub output_linear_hdr: bool,
    /// When `true` and `targets` includes `DrawPhase::Shadow`, opaque and alpha-mask materials
    /// also participate in `DrawPhaseMask::SHADOW`.
    pub cast_shadows: bool,
}

impl GltfUploadConfig {
    #[must_use]
    pub fn new(
        pbr_program: ShaderProgramId,
        vertex_layout_hash: u64,
        targets: PhaseTargetTable,
    ) -> Self {
        Self {
            pbr_program,
            vertex_layout_hash,
            targets,
            scene_lighting_buffer: BindlessStorageBufferIndex::INVALID,
            generate_mipmaps: true,
            max_uploads_per_frame: 4,
            output_linear_hdr: false,
            cast_shadows: false,
        }
    }

    #[must_use]
    pub const fn with_linear_hdr_output(mut self, enabled: bool) -> Self {
        self.output_linear_hdr = enabled;
        self
    }

    #[must_use]
    pub const fn with_cast_shadows(mut self, enabled: bool) -> Self {
        self.cast_shadows = enabled;
        self
    }

    #[must_use]
    pub const fn with_scene_lighting_buffer(
        mut self,
        buffer: BindlessStorageBufferIndex,
    ) -> Self {
        self.scene_lighting_buffer = buffer;
        self
    }

    #[must_use]
    pub const fn with_generate_mipmaps(mut self, generate_mipmaps: bool) -> Self {
        self.generate_mipmaps = generate_mipmaps;
        self
    }

    #[must_use]
    pub const fn with_max_uploads_per_frame(mut self, max_uploads_per_frame: usize) -> Self {
        self.max_uploads_per_frame = max_uploads_per_frame;
        self
    }
}

/// Resource bundling the main-thread pipeline/shader/layout/sampler caches and [`GltfUploadConfig`]
/// required by [`upload_gltf_assets_system`].
pub struct GltfUploadContext {
    pub config: GltfUploadConfig,
    pub pipelines: PipelineRegistry,
    pub shaders: ShaderLibrary,
    pub layouts: VertexLayoutRegistry,
    pub samplers: SamplerCache,
}

impl GltfUploadContext {
    /// Creates a [`GltfUploadContext`] from existing engine registries.
    #[must_use]
    pub fn new(
        config: GltfUploadConfig,
        pipelines: PipelineRegistry,
        shaders: ShaderLibrary,
        layouts: VertexLayoutRegistry,
        samplers: SamplerCache,
    ) -> Self {
        Self {
            config,
            pipelines,
            shaders,
            layouts,
            samplers,
        }
    }

    /// Convenience constructor that registers the built-in `mesh_pbr` shader program,
    /// the standard instanced mesh vertex layout, and viewport render-target templates.
    #[must_use]
    pub fn for_viewport(
        color_format: replicant_gfx::TextureFormat,
        depth_format: Option<replicant_gfx::TextureFormat>,
    ) -> Self {
        let mut shaders = ShaderLibrary::new();
        let mut pipelines = PipelineRegistry::new();
        let mut layouts = VertexLayoutRegistry::new();
        let pbr_program = pipelines.register_builtin_mesh_pbr_program(&mut shaders);
        let vertex_layout_hash = layouts.register_instanced_mesh_default();
        let targets = PhaseTargetTable::for_viewport(color_format, depth_format);
        Self {
            config: GltfUploadConfig::new(pbr_program, vertex_layout_hash, targets),
            pipelines,
            shaders,
            layouts,
            samplers: SamplerCache::new(),
        }
    }

    /// Retires all cached GPU samplers, pipelines, and shader modules owned by this context.
    pub fn retire_all(&mut self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        self.samplers.retire_all(engine)?;
        self.pipelines.invalidate_all(engine)?;
        self.shaders.retire_all(engine)?;
        Ok(())
    }
}

enum AssetEntry {
    Pending(PendingTask),
    Loaded(LoadedGltf),
    Failed { error: GltfError },
}

struct PendingTask {
    domain: StorageDomain,
    path: VfsPath,
    priority: IoPriority,
    stage: PendingStage,
    cancelled: bool,
}

enum PendingStage {
    WaitingRoot {
        root_handle: IoHandle,
    },
    WaitingDeps {
        root_bytes: Vec<u8>,
        pending_deps: HashMap<IoHandle, VfsPath>,
        loaded_deps: HashMap<VfsPath, Vec<u8>>,
    },
    Decoding,
}

struct DecodeJob {
    id: GltfAssetId,
    path: VfsPath,
    root_bytes: Vec<u8>,
    external_files: HashMap<VfsPath, Vec<u8>>,
}

struct DecodedResult {
    id: GltfAssetId,
    path: VfsPath,
    result: Result<DecodedGltfScene, GltfError>,
}

struct DecodeWorker {
    tx: Option<Sender<DecodeJob>>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for DecodeWorker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

/// Thread-safe (`Send + Sync`) async glTF 2.0 / GLB asset loader resource.
///
/// Orchestrates non-blocking VFS reads via [`FileSystem`], off-main-thread CPU decoding
/// (GLB/glTF + PNG/JPEG), and budgeted main-thread GPU uploads into [`TextureRegistry`],
/// [`SamplerCache`], [`MaterialRegistry`], and [`MeshRegistry`].
pub struct GltfLoader {
    mode: GltfExecutionMode,
    assets: HandlePool<GltfAssetTag, AssetEntry>,
    in_flight_io: HashMap<IoHandle, GltfAssetId>,
    decoded_ready: Arc<Mutex<Vec<DecodedResult>>>,
    pending_events: Vec<GltfLoadEvent>,
    worker: Option<DecodeWorker>,
}

impl Default for GltfLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl GltfLoader {
    /// Creates a [`GltfLoader`] with a dedicated background CPU decode worker thread.
    #[must_use]
    pub fn new() -> Self {
        Self::with_mode(GltfExecutionMode::Background)
    }

    /// Creates a [`GltfLoader`] that decodes inline inside [`poll_gltf_io_system`]
    /// (ideal for deterministic single-step unit tests).
    #[must_use]
    pub fn new_inline() -> Self {
        Self::with_mode(GltfExecutionMode::Inline)
    }

    #[must_use]
    pub fn with_mode(mode: GltfExecutionMode) -> Self {
        let decoded_ready = Arc::new(Mutex::new(Vec::new()));
        let worker = if mode == GltfExecutionMode::Background {
            let (tx, rx) = mpsc::channel::<DecodeJob>();
            let ready_clone = Arc::clone(&decoded_ready);
            let handle = thread::Builder::new()
                .name("replicant-gltf-decode".to_string())
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        let result = decode_gltf_scene(
                            &job.root_bytes,
                            &job.path,
                            &job.external_files,
                        );
                        ready_clone
                            .lock()
                            .expect("gltf decoded_ready mutex poisoned")
                            .push(DecodedResult {
                                id: job.id,
                                path: job.path,
                                result,
                            });
                    }
                })
                .expect("failed to spawn replicant-gltf-decode worker thread");
            Some(DecodeWorker {
                tx: Some(tx),
                thread: Some(handle),
            })
        } else {
            None
        };

        Self {
            mode,
            assets: HandlePool::new(),
            in_flight_io: HashMap::new(),
            decoded_ready,
            pending_events: Vec::new(),
            worker,
        }
    }

    /// Submits an async load for a `.gltf` or `.glb` file via `fs` and immediately returns its
    /// generational [`GltfAssetId`].
    pub fn load(
        &mut self,
        fs: &FileSystem,
        domain: StorageDomain,
        path: VfsPath,
        priority: IoPriority,
    ) -> GltfAssetId {
        let root_handle = fs.submit(
            IoRequest::read_all(domain, path.clone()).with_priority(priority),
        );
        let id = self.assets.insert(AssetEntry::Pending(PendingTask {
            domain,
            path,
            priority,
            stage: PendingStage::WaitingRoot { root_handle },
            cancelled: false,
        }));
        self.in_flight_io.insert(root_handle, id);
        id
    }

    /// Requests best-effort cancellation of an in-flight glTF load and cancels its pending
    /// `replicant_io` reads.
    pub fn cancel(&mut self, fs: &FileSystem, id: GltfAssetId) {
        let Some(AssetEntry::Pending(task)) = self.assets.get_mut(id) else {
            return;
        };
        task.cancelled = true;
        match &task.stage {
            PendingStage::WaitingRoot { root_handle } => {
                fs.cancel(*root_handle);
            }
            PendingStage::WaitingDeps { pending_deps, .. } => {
                for &handle in pending_deps.keys() {
                    fs.cancel(handle);
                }
            }
            PendingStage::Decoding => {}
        }
    }

    #[must_use]
    pub fn state(&self, id: GltfAssetId) -> Option<GltfLoadState> {
        self.assets.get(id).map(|entry| match entry {
            AssetEntry::Pending(_) => GltfLoadState::Pending,
            AssetEntry::Loaded(_) => GltfLoadState::Loaded,
            AssetEntry::Failed { error, .. } => GltfLoadState::Failed(error.clone()),
        })
    }

    #[must_use]
    pub fn get(&self, id: GltfAssetId) -> Option<&LoadedGltf> {
        match self.assets.get(id) {
            Some(AssetEntry::Loaded(loaded)) => Some(loaded),
            _ => None,
        }
    }

    /// Removes `id` from the loader and retires any GPU resources if it was loaded.
    pub fn remove(
        &mut self,
        id: GltfAssetId,
        engine: &mut GraphicsEngine,
        meshes: &mut MeshRegistry,
        materials: &mut MaterialRegistry,
        textures: &mut TextureRegistry,
    ) -> RhiResult<bool> {
        let Some(entry) = self.assets.remove(id) else {
            return Ok(false);
        };
        if let AssetEntry::Loaded(loaded) = entry {
            loaded.retire(engine, meshes, materials, textures)?;
        }
        Ok(true)
    }

    /// Retires all loaded glTF assets and clears the loader.
    pub fn retire_all(
        &mut self,
        engine: &mut GraphicsEngine,
        meshes: &mut MeshRegistry,
        materials: &mut MaterialRegistry,
        textures: &mut TextureRegistry,
    ) -> RhiResult<()> {
        let drained: Vec<AssetEntry> = self.assets.drain_values().collect();
        self.in_flight_io.clear();
        self.pending_events.clear();
        for entry in drained {
            if let AssetEntry::Loaded(loaded) = entry {
                loaded.retire(engine, meshes, materials, textures)?;
            }
        }
        Ok(())
    }

    /// Processes a single [`IoCompletion`] from `replicant_io`, advancing any matching load task.
    pub fn handle_io_completion(&mut self, fs: &FileSystem, completion: &IoCompletion) {
        let Some(id) = self.in_flight_io.remove(&completion.handle) else {
            return;
        };

        let Some(AssetEntry::Pending(task)) = self.assets.get_mut(id) else {
            return;
        };

        if task.cancelled {
            let path = task.path.clone();
            let err = GltfError::Io(replicant_io::IoError::Cancelled);
            self.fail_task(id, path, err);
            return;
        }

        let bytes = match &completion.result {
            Ok(IoPayload::Bytes(b)) => b.clone(),
            Ok(_) => {
                let path = task.path.clone();
                self.fail_task(
                    id,
                    path,
                    GltfError::Parse("unexpected non-bytes IoPayload for glTF read".to_string()),
                );
                return;
            }
            Err(io_err) => {
                let path = task.path.clone();
                let err = GltfError::Io(io_err.clone());
                self.fail_task(id, path, err);
                return;
            }
        };

        let mut dispatch_job: Option<DecodeJob> = None;
        let mut new_io_handles: Vec<(IoHandle, GltfAssetId)> = Vec::new();
        let mut parse_failure: Option<(VfsPath, GltfError)> = None;

        if let Some(AssetEntry::Pending(task)) = self.assets.get_mut(id) {
            match &mut task.stage {
                PendingStage::WaitingRoot { .. } => match parse_gltf_document(&bytes) {
                    Ok(doc) => match collect_external_dependencies(&doc, &task.path) {
                        Ok(deps) if deps.is_empty() => {
                            let path = task.path.clone();
                            task.stage = PendingStage::Decoding;
                            dispatch_job = Some(DecodeJob {
                                id,
                                path,
                                root_bytes: bytes,
                                external_files: HashMap::new(),
                            });
                        }
                        Ok(deps) => {
                            let mut pending_deps = HashMap::with_capacity(deps.len());
                            for dep_path in deps {
                                let h = fs.submit(
                                    IoRequest::read_all(task.domain, dep_path.clone())
                                        .with_priority(task.priority),
                                );
                                pending_deps.insert(h, dep_path);
                                new_io_handles.push((h, id));
                            }
                            task.stage = PendingStage::WaitingDeps {
                                root_bytes: bytes,
                                pending_deps,
                                loaded_deps: HashMap::new(),
                            };
                        }
                        Err(err) => {
                            parse_failure = Some((task.path.clone(), err));
                        }
                    },
                    Err(err) => {
                        parse_failure = Some((task.path.clone(), err));
                    }
                },
                PendingStage::WaitingDeps {
                    root_bytes,
                    pending_deps,
                    loaded_deps,
                } => {
                    if let Some(dep_path) = pending_deps.remove(&completion.handle) {
                        loaded_deps.insert(dep_path, bytes);
                    }
                    if pending_deps.is_empty() {
                        let job = DecodeJob {
                            id,
                            path: task.path.clone(),
                            root_bytes: std::mem::take(root_bytes),
                            external_files: std::mem::take(loaded_deps),
                        };
                        task.stage = PendingStage::Decoding;
                        dispatch_job = Some(job);
                    }
                }
                PendingStage::Decoding => {}
            }
        }

        for (h, asset_id) in new_io_handles {
            self.in_flight_io.insert(h, asset_id);
        }

        if let Some((path, err)) = parse_failure {
            self.fail_task(id, path, err);
            return;
        }

        if let Some(job) = dispatch_job {
            self.dispatch_decode(job);
        }
    }

    fn dispatch_decode(&mut self, job: DecodeJob) {
        match self.mode {
            GltfExecutionMode::Inline => {
                let result =
                    decode_gltf_scene(&job.root_bytes, &job.path, &job.external_files);
                self.decoded_ready
                    .lock()
                    .expect("gltf decoded_ready mutex poisoned")
                    .push(DecodedResult {
                        id: job.id,
                        path: job.path,
                        result,
                    });
            }
            GltfExecutionMode::Background => {
                if let Some(tx) = self.worker.as_ref().and_then(|w| w.tx.as_ref()) {
                    let _ = tx.send(job);
                }
            }
        }
    }

    fn fail_task(&mut self, id: GltfAssetId, path: VfsPath, error: GltfError) {
        if let Some(entry) = self.assets.get_mut(id) {
            *entry = AssetEntry::Failed {
                error: error.clone(),
            };
        }
        self.pending_events
            .push(GltfLoadEvent::Failed { id, path, error });
    }

    /// Drains ready CPU-decoded glTF scenes (up to `config.max_uploads_per_frame`) and uploads
    /// their GPU textures, samplers, PBR materials, and meshes on the main thread.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_ready_assets(
        &mut self,
        engine: &mut GraphicsEngine,
        config: &GltfUploadConfig,
        meshes: &mut MeshRegistry,
        materials: &mut MaterialRegistry,
        textures: &mut TextureRegistry,
        samplers: &mut SamplerCache,
        pipelines: &mut PipelineRegistry,
        shaders: &mut ShaderLibrary,
        layouts: &VertexLayoutRegistry,
        out_events: &mut Vec<GltfLoadEvent>,
    ) {
        out_events.append(&mut self.pending_events);

        let budget = config.max_uploads_per_frame.max(1);
        let ready_batch: Vec<DecodedResult> = {
            let mut guard = self
                .decoded_ready
                .lock()
                .expect("gltf decoded_ready mutex poisoned");
            let take = guard.len().min(budget);
            guard.drain(..take).collect()
        };

        for item in ready_batch {
            // Skip if asset was cancelled or removed while decoding in the background.
            let is_active = matches!(
                self.assets.get(item.id),
                Some(AssetEntry::Pending(t)) if !t.cancelled
            );
            if !is_active {
                if let Some(AssetEntry::Pending(t)) = self.assets.get(item.id)
                    && t.cancelled
                {
                    let err = GltfError::Io(replicant_io::IoError::Cancelled);
                    self.fail_task(item.id, item.path, err);
                    out_events.append(&mut self.pending_events);
                }
                continue;
            }

            match item.result {
                Err(err) => {
                    self.fail_task(item.id, item.path, err);
                    out_events.append(&mut self.pending_events);
                }
                Ok(decoded) => match upload_decoded_scene(
                    item.path.clone(),
                    &decoded,
                    engine,
                    config,
                    meshes,
                    materials,
                    textures,
                    samplers,
                    pipelines,
                    shaders,
                    layouts,
                ) {
                    Ok(loaded) => {
                        if let Some(entry) = self.assets.get_mut(item.id) {
                            *entry = AssetEntry::Loaded(loaded);
                        }
                        out_events.push(GltfLoadEvent::Loaded {
                            id: item.id,
                            path: item.path,
                        });
                    }
                    Err(err) => {
                        self.fail_task(item.id, item.path, err);
                        out_events.append(&mut self.pending_events);
                    }
                },
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_decoded_scene(
    path: VfsPath,
    decoded: &DecodedGltfScene,
    engine: &mut GraphicsEngine,
    config: &GltfUploadConfig,
    meshes: &mut MeshRegistry,
    materials: &mut MaterialRegistry,
    textures: &mut TextureRegistry,
    samplers: &mut SamplerCache,
    pipelines: &mut PipelineRegistry,
    shaders: &mut ShaderLibrary,
    layouts: &VertexLayoutRegistry,
) -> Result<LoadedGltf, GltfError> {
    let mut owned_textures = Vec::with_capacity(decoded.images.len());
    let mut owned_materials = Vec::with_capacity(decoded.materials.len() + 1);
    let mut owned_meshes = Vec::new();

    // Helper to clean up partial uploads if any RHI call fails midway.
    let cleanup = |engine: &mut GraphicsEngine,
                   meshes: &mut MeshRegistry,
                   materials: &mut MaterialRegistry,
                   textures: &mut TextureRegistry,
                   owned_meshes: &[MeshId],
                   owned_materials: &[MaterialId],
                   owned_textures: &[TextureHandle]| {
        for &m in owned_meshes {
            let _ = meshes.remove_mesh(m, engine);
        }
        for &mat in owned_materials {
            let _ = materials.remove_material(mat);
        }
        for &tex in owned_textures {
            let _ = textures.remove(tex, engine);
        }
    };

    // 1. Upload decoded images (pre-baked KTX2 BCn/ASTC multi-mip OR uncompressed RGBA8) -> TextureRegistry
    for img in &decoded.images {
        let upload_res = if !img.subresources.is_empty() {
            let subs: Vec<replicant_gfx::TextureSubresourceData<'_>> = img
                .subresources
                .iter()
                .map(|s| replicant_gfx::TextureSubresourceData {
                    mip_level: s.mip_level,
                    array_layer: s.array_layer,
                    data: &s.data,
                })
                .collect();
            let desc = replicant_gfx::TextureDesc {
                label: img.label.clone(),
                width: img.width,
                height: img.height,
                depth_or_array_layers: if img.dimension == replicant_gfx::TextureDimension::Cube {
                    6
                } else {
                    1
                },
                mip_levels: img.mip_levels.max(1),
                format: img.format,
                usage: replicant_gfx::TextureUsage::SAMPLED,
                dimension: img.dimension,
            };
            textures.upload_with_mips(engine, desc, &subs)
        } else {
            textures.upload_rgba8(
                engine,
                img.label.clone(),
                img.width,
                img.height,
                img.format,
                &img.pixels,
                config.generate_mipmaps,
            )
        };
        match upload_res {
            Ok(h) => owned_textures.push(h),
            Err(err) => {
                cleanup(
                    engine,
                    meshes,
                    materials,
                    textures,
                    &owned_meshes,
                    &owned_materials,
                    &owned_textures,
                );
                return Err(GltfError::GpuUpload(err.to_string()));
            }
        }
    }

    // 2. Deduplicate samplers -> SamplerCache
    let default_sampler = match samplers.get_default_linear_repeat(engine) {
        Ok(s) => s,
        Err(err) => {
            cleanup(
                engine,
                meshes,
                materials,
                textures,
                &owned_meshes,
                &owned_materials,
                &owned_textures,
            );
            return Err(GltfError::GpuUpload(err.to_string()));
        }
    };

    let mut uploaded_samplers = Vec::with_capacity(decoded.samplers.len());
    for desc in &decoded.samplers {
        match samplers.get_or_create(engine, desc) {
            Ok(s) => uploaded_samplers.push(s),
            Err(err) => {
                cleanup(
                    engine,
                    meshes,
                    materials,
                    textures,
                    &owned_meshes,
                    &owned_materials,
                    &owned_textures,
                );
                return Err(GltfError::GpuUpload(err.to_string()));
            }
        }
    }

    let resolve_tex = |tex_idx: Option<usize>| -> (BindlessTextureIndex, BindlessSamplerIndex) {
        let Some(t_idx) = tex_idx else {
            return (
                BindlessTextureIndex::INVALID,
                BindlessSamplerIndex::INVALID,
            );
        };
        let Some(tex) = decoded.textures.get(t_idx) else {
            return (
                BindlessTextureIndex::INVALID,
                BindlessSamplerIndex::INVALID,
            );
        };
        let Some(&tex_handle) = owned_textures.get(tex.image_index) else {
            return (
                BindlessTextureIndex::INVALID,
                BindlessSamplerIndex::INVALID,
            );
        };
        let Some(bindless_tex) = textures.bindless_index(tex_handle) else {
            return (
                BindlessTextureIndex::INVALID,
                BindlessSamplerIndex::INVALID,
            );
        };
        let bindless_smp = tex
            .sampler_index
            .and_then(|s_idx| uploaded_samplers.get(s_idx))
            .map_or(default_sampler.bindless_index, |s| s.bindless_index);
        (bindless_tex, bindless_smp)
    };

    // 3. Create & prepare PBR materials -> MaterialRegistry
    let mut material_table: Vec<(MaterialId, DrawPhaseMask)> =
        Vec::with_capacity(decoded.materials.len());

    for mat in &decoded.materials {
        let (bc_tex, bc_smp) = resolve_tex(mat.base_color_texture);
        let (mr_tex, mr_smp) = resolve_tex(mat.metallic_roughness_texture);
        let (n_tex, n_smp) = resolve_tex(mat.normal_texture);
        let (occ_tex, occ_smp) = resolve_tex(mat.occlusion_texture);
        let (em_tex, em_smp) = resolve_tex(mat.emissive_texture);

        let mut pbr_pc = PbrMaterialPushConstants::from_base_color(mat.base_color_factor)
            .with_metallic_roughness(mat.metallic_factor, mat.roughness_factor)
            .with_emissive_factor(mat.emissive_factor)
            .with_base_color_texture(bc_tex, bc_smp)
            .with_metallic_roughness_texture(mr_tex, mr_smp)
            .with_normal_texture(n_tex, n_smp, mat.normal_scale)
            .with_occlusion_texture(occ_tex, occ_smp, mat.occlusion_strength)
            .with_emissive_texture(em_tex, em_smp)
            .with_scene_buffer(config.scene_lighting_buffer)
            .with_linear_hdr_output(config.output_linear_hdr);

        let shadow_mask = if config.cast_shadows
            && config
                .targets
                .get(replicant_gfx::DrawPhase::Shadow)
                .is_some()
        {
            DrawPhaseMask::SHADOW
        } else {
            DrawPhaseMask::EMPTY
        };

        let phases = match mat.alpha_mode {
            DecodedAlphaMode::Opaque => DrawPhaseMask::OPAQUE | shadow_mask,
            DecodedAlphaMode::Mask { cutoff } => {
                pbr_pc = pbr_pc.with_alpha_mask(cutoff);
                DrawPhaseMask::ALPHA_MASK | shadow_mask
            }
            DecodedAlphaMode::Blend => DrawPhaseMask::TRANSPARENT,
        };

        let cull_mode = if mat.double_sided {
            CullMode::None
        } else {
            CullMode::Back
        };

        let mut desc = MaterialDesc::new(config.pbr_program)
            .with_phases(phases)
            .with_cull_mode(cull_mode)
            .with_pbr_push_constants(pbr_pc);
        if let Some(name) = &mat.name {
            desc = desc.with_label(name.clone());
        }

        let mat_id = materials.create_material(desc);
        owned_materials.push(mat_id);

        if let Err(err) = materials.prepare_material_for_layout(
            mat_id,
            config.vertex_layout_hash,
            engine,
            pipelines,
            shaders,
            layouts,
            &config.targets,
        ) {
            cleanup(
                engine,
                meshes,
                materials,
                textures,
                &owned_meshes,
                &owned_materials,
                &owned_textures,
            );
            return Err(GltfError::GpuUpload(err.to_string()));
        }
        material_table.push((mat_id, phases));
    }

    // Lazily create a default PBR material if any primitive has `material_index == None`.
    let mut default_material: Option<(MaterialId, DrawPhaseMask)> = None;
    let needs_default_mat = decoded.meshes.iter().any(|m| {
        m.groups
            .iter()
            .any(|g| g.primitives.iter().any(|p| p.material_index.is_none()))
    });
    if needs_default_mat {
        let pbr_pc = PbrMaterialPushConstants::default()
            .with_scene_buffer(config.scene_lighting_buffer);
        let mat_id = materials.create_material(
            MaterialDesc::new(config.pbr_program)
                .with_label("gltf_default_pbr")
                .with_phases(DrawPhaseMask::OPAQUE)
                .with_pbr_push_constants(pbr_pc),
        );
        owned_materials.push(mat_id);
        if let Err(err) = materials.prepare_material_for_layout(
            mat_id,
            config.vertex_layout_hash,
            engine,
            pipelines,
            shaders,
            layouts,
            &config.targets,
        ) {
            cleanup(
                engine,
                meshes,
                materials,
                textures,
                &owned_meshes,
                &owned_materials,
                &owned_textures,
            );
            return Err(GltfError::GpuUpload(err.to_string()));
        }
        default_material = Some((mat_id, DrawPhaseMask::OPAQUE));
    }

    // 4. Upload meshes -> MeshRegistry
    let mut loaded_meshes = Vec::with_capacity(decoded.meshes.len());
    for mesh in &decoded.meshes {
        let mut prims = Vec::new();
        for group in &mesh.groups {
            let mesh_id = match meshes.upload_mesh(engine, &group.mesh_data, config.vertex_layout_hash) {
                Ok(id) => id,
                Err(err) => {
                    cleanup(
                        engine,
                        meshes,
                        materials,
                        textures,
                        &owned_meshes,
                        &owned_materials,
                        &owned_textures,
                    );
                    return Err(GltfError::GpuUpload(err.to_string()));
                }
            };
            owned_meshes.push(mesh_id);

            for prim in &group.primitives {
                let (material, phases) = prim
                    .material_index
                    .and_then(|idx| material_table.get(idx).copied())
                    .or(default_material)
                    .expect("default PBR material must exist for untextured primitives");
                prims.push(LoadedGltfPrimitive {
                    mesh: mesh_id,
                    submesh: prim.submesh,
                    material,
                    phases,
                });
            }
        }
        loaded_meshes.push(LoadedGltfMesh {
            name: mesh.name.clone(),
            primitives: prims,
        });
    }

    Ok(LoadedGltf {
        path,
        owned_meshes,
        owned_materials,
        owned_textures,
        meshes: loaded_meshes,
        cameras: decoded.cameras.clone(),
        lights: decoded.lights.clone(),
        nodes: decoded.nodes.clone(),
        scenes: decoded.scenes.clone(),
        default_scene: decoded.default_scene,
    })
}

/// Worker-eligible system that reads [`IoCompletion`] events from `replicant_io`, parses root
/// `.gltf`/`.glb` files, submits external `.bin`/image dependency reads, and dispatches CPU
/// decoding once all bytes for an asset arrive.
pub fn poll_gltf_io_system(
    mut io_reader: EventReader<IoCompletion>,
    fs: Res<FileSystem>,
    mut loader: ResMut<GltfLoader>,
) {
    for completion in io_reader.read() {
        loader.handle_io_completion(&fs, completion);
    }
}

/// Main-thread system that uploads ready CPU-decoded glTF assets into [`MeshRegistry`],
/// [`MaterialRegistry`], [`TextureRegistry`], and [`GltfUploadContext`], emitting [`GltfLoadEvent`]s.
pub fn upload_gltf_assets_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut upload_ctx: ResMut<GltfUploadContext>,
    mut loader: ResMut<GltfLoader>,
    mut meshes: ResMut<MeshRegistry>,
    mut materials: ResMut<MaterialRegistry>,
    mut textures: ResMut<TextureRegistry>,
    mut event_writer: EventWriter<GltfLoadEvent>,
) {
    let ctx = &mut *upload_ctx;
    let mut events = Vec::new();
    loader.upload_ready_assets(
        &mut engine,
        &ctx.config,
        &mut meshes,
        &mut materials,
        &mut textures,
        &mut ctx.samplers,
        &mut ctx.pipelines,
        &mut ctx.shaders,
        &ctx.layouts,
        &mut events,
    );
    for ev in events {
        event_writer.send(ev);
    }
}
