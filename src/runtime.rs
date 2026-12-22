//! Cerberus-backed engine runtime and standard frame-loop systems for Replicant.
//!
//! Owns the shared engine-wide [`TaskPool`], [`World`], and [`EventRegistry`],
//! stores main-thread-affine platform/graphics resources as `!Send` resources
//! (`NonSend` / `NonSendMut`), and provides reusable systems for pumping OS
//! events, dispatching window resize/close events, and tearing down GPU
//! surfaces before OS windows.

use std::sync::Arc;

use cerberus::ecs::World;
use cerberus::events::{EventReader, EventRegistry, EventWriter};
use cerberus::scheduler::{
    NonSendMut, Res, ResMut, Schedule, ScheduleBuilder, SystemError, SystemOutcome, TaskPool,
    TraceSink,
};
use replicant_assets::AssetServer;
use replicant_gfx::{
    CompiledFrameDrawLists, DEFAULT_VIEWPORT_DRAW_PHASES, DrawPhase, FrameDrawLists,
    GraphicsEngine, RhiError, SurfaceFrameStatus, TextureFormat, ViewId, ViewportDrawConfig,
    ViewportSurface,
};
use replicant_gltf::{GltfLoadEvent, GltfLoader};
use replicant_io::{FileChangeEvent, FileChangeEvents, FileSystem, IoCompletion, IoEvents};
use replicant_platform::{
    ActionMap, InputEvent, InputState, Platform, PlatformEvents, WindowEvent, WindowId,
};

use crate::scene::{
    FrameInstanceStaging, FrameLightingStaging, LightingExtractionStats, PrefabAssetLoader,
    SceneAssetLoader, SceneEnvironment, SceneExtractionStats, SceneSpatialIndex, SceneTypeRegistry,
    Transient, WorldBoundsSyncState, register_builtin_scene_types,
};

/// Shared frame lifecycle and presentation control state stored in [`World`].
#[derive(Debug, Clone)]
pub struct FrameControl {
    pub primary_window: Option<WindowId>,
    pub running: bool,
    pub frame_number: u64,
    pub presented_frames: u64,
    pub last_frame_status: Option<SurfaceFrameStatus>,
    pub max_frames: Option<u64>,
}

impl Default for FrameControl {
    fn default() -> Self {
        Self {
            primary_window: None,
            running: true,
            frame_number: 0,
            presented_frames: 0,
            last_frame_status: None,
            max_frames: None,
        }
    }
}

impl FrameControl {
    /// Returns `true` when the engine loop should continue executing frames.
    #[inline]
    pub fn should_continue(&self) -> bool {
        if !self.running {
            return false;
        }
        if let Some(limit) = self.max_frames
            && self.presented_frames >= limit
        {
            return false;
        }
        true
    }
}

/// Configurable viewport rendering parameters stored in [`World`] for
/// [`render_viewport_draw_lists_system`].
#[derive(Debug, Clone)]
pub struct ViewportRenderSettings {
    pub view: ViewId,
    pub clear_color: [f32; 4],
    pub phases: Vec<DrawPhase>,
    pub depth_format: Option<TextureFormat>,
}

impl Default for ViewportRenderSettings {
    fn default() -> Self {
        Self {
            view: ViewId(0),
            clear_color: [0.0, 0.0, 0.0, 1.0],
            phases: DEFAULT_VIEWPORT_DRAW_PHASES.to_vec(),
            depth_format: None,
        }
    }
}

/// Top-level Replicant runtime integrating [`cerberus::ecs::World`],
/// [`cerberus::events::EventRegistry`], and a shared [`cerberus::scheduler::TaskPool`].
pub struct EngineRuntime {
    pool: TaskPool,
    world: World,
    events: EventRegistry,
}

impl EngineRuntime {
    /// Creates a new `EngineRuntime` backed by a shared [`TaskPool`].
    ///
    /// Pass `Some(threads)` to pin the worker count, or `None` to use
    /// `std::thread::available_parallelism()`.
    #[must_use]
    pub fn new(threads: Option<usize>) -> Self {
        let pool = match threads {
            Some(count) => TaskPool::with_threads(count),
            None => TaskPool::new(),
        };
        Self::with_pool(pool)
    }

    /// Creates a new `EngineRuntime` backed by a shared [`TaskPool`] with an
    /// attached [`TraceSink`] for profiling `Schedule` and `RenderGraph` runs.
    #[must_use]
    pub fn with_trace_sink(threads: Option<usize>, sink: Arc<dyn TraceSink>) -> Self {
        let count = threads.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
        });
        Self::with_pool(TaskPool::with_trace_sink(count, sink))
    }

    fn with_pool(pool: TaskPool) -> Self {
        let mut world = World::new();
        let mut events = EventRegistry::new();
        events.register::<WindowEvent>(&mut world);
        events.register::<InputEvent>(&mut world);
        events.register::<IoCompletion>(&mut world);
        events.register::<FileChangeEvent>(&mut world);
        events.register::<GltfLoadEvent>(&mut world);

        world.register_tag::<Transient>();

        let mut scene_registry = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut scene_registry)
            .expect("built-in scene type registration must succeed");

        world.insert_resource(pool.clone());
        world.insert_resource(scene_registry);
        world.insert_resource(InputState::new());
        world.insert_resource(ActionMap::new());
        world.insert_resource(PlatformEvents::new());
        world.insert_resource(FileSystem::new());
        world.insert_resource(IoEvents::new());
        world.insert_resource(FileChangeEvents::new());
        let mut asset_server = AssetServer::new();
        asset_server.register_loader(SceneAssetLoader::new());
        asset_server.register_loader(PrefabAssetLoader::new());
        world.insert_resource(asset_server);
        world.insert_resource(GltfLoader::new());
        world.insert_resource(FrameDrawLists::new());
        world.insert_resource(FrameInstanceStaging::new());
        world.insert_resource(SceneExtractionStats::default());
        world.insert_resource(WorldBoundsSyncState::default());
        world.insert_resource(SceneSpatialIndex::new());
        world.insert_resource(SceneEnvironment::default());
        world.insert_resource(FrameLightingStaging::new());
        world.insert_resource(LightingExtractionStats::default());
        world.insert_resource(CompiledFrameDrawLists::new());
        world.insert_resource(ViewportRenderSettings::default());
        world.insert_resource(FrameControl::default());

        Self {
            pool,
            world,
            events,
        }
    }

    /// Returns a handle to the shared engine-wide [`TaskPool`].
    #[inline]
    #[must_use]
    pub fn pool(&self) -> &TaskPool {
        &self.pool
    }

    /// Returns a shared reference to the engine [`World`].
    #[inline]
    #[must_use]
    pub fn world(&self) -> &World {
        &self.world
    }

    /// Returns an exclusive reference to the engine [`World`].
    #[inline]
    #[must_use]
    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    /// Replaces the engine [`FileSystem`] resource stored in [`World`].
    pub fn set_file_system(&mut self, fs: FileSystem) {
        self.world.insert_resource(fs);
    }

    /// Returns a shared reference to the engine [`FileSystem`] resource.
    #[inline]
    #[must_use]
    pub fn file_system(&self) -> &FileSystem {
        self.world
            .resource::<FileSystem>()
            .expect("FileSystem resource must be registered")
    }

    /// Returns a [`ScheduleBuilder`] pre-wired to this runtime's shared [`TaskPool`].
    #[must_use]
    pub fn schedule_builder(&self, name: impl Into<String>) -> ScheduleBuilder {
        let mut builder = Schedule::builder();
        builder.with_name(name).with_pool(self.pool.clone());
        builder
    }

    /// Registers main-thread-affine windowed resources (`Platform`, `GraphicsEngine`,
    /// `ViewportSurface`) as `NonSend` resources in [`World`] and records `primary_window`
    /// in [`FrameControl`].
    pub fn attach_windowed(
        &mut self,
        platform: Platform,
        mut engine: GraphicsEngine,
        viewport: ViewportSurface,
        primary_window: WindowId,
        max_frames: Option<u64>,
    ) {
        engine.set_task_pool(self.pool.clone());
        self.world.insert_non_send_resource(platform);
        self.world.insert_non_send_resource(engine);
        self.world.insert_non_send_resource(viewport);
        let control = self
            .world
            .resource_mut::<FrameControl>()
            .expect("FrameControl resource must be registered");
        control.primary_window = Some(primary_window);
        control.max_frames = max_frames;
        control.running = true;
    }

    /// Registers a headless [`GraphicsEngine`] as a `NonSend` resource in [`World`],
    /// sharing this runtime's [`TaskPool`] for parallel `RenderGraph` pass recording.
    pub fn attach_headless(&mut self, mut engine: GraphicsEngine) {
        engine.set_task_pool(self.pool.clone());
        self.world.insert_non_send_resource(engine);
    }

    /// Executes one frame of `schedule` via [`Schedule::try_run`] and advances
    /// double-buffered [`EventRegistry`] channels.
    pub fn step(&mut self, schedule: &mut Schedule) -> Result<(), SystemError> {
        let res = schedule.try_run(&mut self.world);
        self.events.update_all(&mut self.world);
        res
    }

    /// Returns `true` if [`FrameControl::should_continue`] is still true.
    #[inline]
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.world
            .resource::<FrameControl>()
            .is_some_and(FrameControl::should_continue)
    }

    /// Returns the number of presented frames recorded in [`FrameControl`].
    #[inline]
    #[must_use]
    pub fn presented_frames(&self) -> u64 {
        self.world
            .resource::<FrameControl>()
            .map_or(0, |c| c.presented_frames)
    }

    /// Performs ordered windowed teardown:
    /// 1. Destroys `ViewportSurface` (swapchain + surface) on `GraphicsEngine`.
    /// 2. Waits for `GraphicsEngine` idle.
    /// 3. Destroys the primary OS window on `Platform`.
    pub fn shutdown_windowed(&mut self) -> Result<(), String> {
        let primary_window = self
            .world
            .resource::<FrameControl>()
            .and_then(|c| c.primary_window);

        let viewport = self.world.remove_non_send_resource::<ViewportSurface>();
        let mut engine = self.world.remove_non_send_resource::<GraphicsEngine>();
        let mut platform = self.world.remove_non_send_resource::<Platform>();

        if let (Some(eng), Some(vp)) = (engine.as_mut(), viewport) {
            eng.destroy_viewport_surface(vp)
                .map_err(|e| e.to_string())?;
        }
        if let Some(eng) = engine.as_mut() {
            eng.wait_idle().map_err(|e| e.to_string())?;
        }
        // Drop `GraphicsEngine` before destroying the OS window / platform.
        drop(engine);

        if let (Some(plat), Some(win_id)) = (platform.as_mut(), primary_window) {
            plat.destroy_window(win_id).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Performs ordered headless teardown (`GraphicsEngine::wait_idle`).
    pub fn shutdown_headless(&mut self) -> Result<(), String> {
        if let Some(mut engine) = self.world.remove_non_send_resource::<GraphicsEngine>() {
            engine.wait_idle().map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

/// Main-thread system that pumps OS events from [`Platform`], updates [`InputState`],
/// forwards [`WindowEvent`] and [`InputEvent`] into Cerberus event channels, and
/// returns [`SystemOutcome::SkipSubgraph`] if the OS requests exit.
pub fn pump_platform_events_system(
    mut platform: NonSendMut<Platform>,
    mut input_state: ResMut<InputState>,
    mut platform_events: ResMut<PlatformEvents>,
    mut frame: ResMut<FrameControl>,
    mut window_writer: EventWriter<WindowEvent>,
    mut input_writer: EventWriter<InputEvent>,
) -> SystemOutcome {
    let status = platform.pump_events(&mut input_state, &mut platform_events);

    for ev in platform_events.window_events.drain(..) {
        window_writer.send(ev);
    }
    for ev in platform_events.input_events.drain(..) {
        input_writer.send(ev);
    }

    if status.should_exit() {
        frame.running = false;
        return SystemOutcome::SkipSubgraph;
    }

    SystemOutcome::Continue
}

/// Main-thread system that reacts to [`WindowEvent`]s (close, resize, DPI change)
/// for the primary viewport. Returns [`SystemOutcome::SkipSubgraph`] on close.
pub fn handle_window_events_system(
    mut window_events: EventReader<WindowEvent>,
    mut frame: ResMut<FrameControl>,
    mut engine: NonSendMut<GraphicsEngine>,
    mut viewport: NonSendMut<ViewportSurface>,
) -> SystemOutcome {
    let Some(primary_window) = frame.primary_window else {
        return SystemOutcome::Continue;
    };

    for event in window_events.read() {
        match *event {
            WindowEvent::CloseRequested { window } if window == primary_window => {
                frame.running = false;
            }
            WindowEvent::Resized {
                window,
                physical_extent,
            }
            | WindowEvent::ScaleFactorChanged {
                window,
                physical_extent,
                ..
            } if window == primary_window => {
                engine.resize_viewport(
                    &mut viewport,
                    physical_extent.width,
                    physical_extent.height,
                );
            }
            _ => {}
        }
    }

    if !frame.running {
        return SystemOutcome::SkipSubgraph;
    }

    SystemOutcome::Continue
}

/// Worker-eligible system that drains finished async I/O completions from [`FileSystem`]
/// into the Cerberus [`EventWriter<IoCompletion>`] channel while reusing [`IoEvents`] capacity.
pub fn poll_io_completions_system(
    fs: Res<FileSystem>,
    mut io_events: ResMut<IoEvents>,
    mut io_writer: EventWriter<IoCompletion>,
) {
    fs.poll_completions(&mut io_events);
    for completion in io_events.completions.drain(..) {
        io_writer.send(completion);
    }
}

/// Worker-eligible system that drains pending [`FileChangeEvent`] notifications from
/// [`FileSystem`] into the Cerberus `Events<FileChangeEvent>` channel for live hot-reload.
pub fn poll_file_changes_system(
    fs: Res<FileSystem>,
    mut change_events: ResMut<FileChangeEvents>,
    mut change_writer: EventWriter<FileChangeEvent>,
) {
    fs.poll_file_changes(&mut change_events);
    for change in change_events.changes.drain(..) {
        change_writer.send(change);
    }
}

/// Worker-eligible system that clears all Tier 1 [`FrameDrawLists`] while retaining
/// allocated `Vec` capacities for the next frame's extraction systems.
pub fn clear_draw_lists_system(mut draw_lists: ResMut<FrameDrawLists>) {
    draw_lists.clear_all();
}

/// Main-thread system that renders the current frame's [`CompiledFrameDrawLists`] onto the
/// primary [`ViewportSurface`] via [`GraphicsEngine::render_draw_lists_to_viewport`] and updates
/// [`FrameControl`].
pub fn render_viewport_draw_lists_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut viewport: NonSendMut<ViewportSurface>,
    compiled: Res<CompiledFrameDrawLists>,
    settings: Res<ViewportRenderSettings>,
    mut frame: ResMut<FrameControl>,
) -> Result<SystemOutcome, RhiError> {
    let config = ViewportDrawConfig {
        view: settings.view,
        clear_color: settings.clear_color,
        phases: &settings.phases,
        depth_format: settings.depth_format,
    };
    let status = engine.render_draw_lists_to_viewport(&mut viewport, &compiled, &config)?;

    frame.last_frame_status = Some(status);
    match status {
        SurfaceFrameStatus::Presented { frame_number } => {
            frame.frame_number = frame_number;
            frame.presented_frames += 1;
            Ok(SystemOutcome::Continue)
        }
        SurfaceFrameStatus::SkippedMinimized | SurfaceFrameStatus::SkippedOutOfDate => {
            Ok(SystemOutcome::SkipSubgraph)
        }
    }
}

/// Worker-eligible system that checks the `"quit"` action binding and requests
/// clean shutdown via [`SystemOutcome::SkipSubgraph`].
pub fn check_quit_action_system(
    actions: Res<ActionMap>,
    input: Res<InputState>,
    mut frame: ResMut<FrameControl>,
) -> SystemOutcome {
    if actions.is_action_just_pressed("quit", &input) {
        frame.running = false;
        return SystemOutcome::SkipSubgraph;
    }
    SystemOutcome::Continue
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    use super::*;
    use replicant_platform::{LogicalSize, PhysicalExtent, WindowDesc};

    #[test]
    fn headless_platform_schedule_pins_main_thread_and_routes_events() {
        let main_tid = thread::current().id();
        let mut runtime = EngineRuntime::new(Some(2));

        let mut platform = Platform::new_headless();
        let win_id = platform
            .create_window(&WindowDesc {
                title: "test".to_string(),
                logical_size: LogicalSize::new(640.0, 480.0),
                ..WindowDesc::default()
            })
            .unwrap();
        runtime.world_mut().insert_non_send_resource(platform);
        runtime
            .world_mut()
            .resource_mut::<FrameControl>()
            .unwrap()
            .primary_window = Some(win_id);

        let received_resizes = Arc::new(AtomicUsize::new(0));
        let received_resizes_sys = Arc::clone(&received_resizes);
        let downstream_hits = Arc::new(AtomicUsize::new(0));
        let downstream_hits_sys = Arc::clone(&downstream_hits);

        let mut builder = runtime.schedule_builder("test_frame");
        let pump = builder.add_system(pump_platform_events_system);
        let verify_main = builder.add_system(move |_p: NonSendMut<Platform>| {
            assert_eq!(thread::current().id(), main_tid);
        });
        let read_resize = builder.add_system(
            move |mut reader: EventReader<WindowEvent>, mut frame: ResMut<FrameControl>| {
                for ev in reader.read() {
                    match *ev {
                        WindowEvent::Resized {
                            physical_extent, ..
                        } if physical_extent == PhysicalExtent::new(800, 600) => {
                            received_resizes_sys.fetch_add(1, Ordering::SeqCst);
                        }
                        WindowEvent::CloseRequested { .. } => {
                            frame.running = false;
                            return SystemOutcome::SkipSubgraph;
                        }
                        _ => {}
                    }
                }
                SystemOutcome::Continue
            },
        );
        let after_resize = builder.add_system(move || {
            downstream_hits_sys.fetch_add(1, Ordering::SeqCst);
        });

        builder.before(pump, verify_main);
        builder.before(pump, read_resize);
        builder.before(read_resize, after_resize);

        let mut schedule = builder.build().unwrap();
        assert_eq!(schedule.main_thread_system_count(), 2);

        // Frame 1: resize event flows through EventWriter -> EventReader and downstream runs.
        runtime
            .world_mut()
            .non_send_resource_mut::<Platform>()
            .unwrap()
            .inject_headless_window_event(WindowEvent::Resized {
                window: win_id,
                physical_extent: PhysicalExtent::new(800, 600),
            })
            .unwrap();
        runtime.step(&mut schedule).unwrap();
        assert_eq!(received_resizes.load(Ordering::SeqCst), 1);
        assert_eq!(downstream_hits.load(Ordering::SeqCst), 1);
        assert!(runtime.is_running());

        // Frame 2: CloseRequested triggers SkipSubgraph so `after_resize` is skipped.
        runtime
            .world_mut()
            .non_send_resource_mut::<Platform>()
            .unwrap()
            .inject_headless_window_event(WindowEvent::CloseRequested { window: win_id })
            .unwrap();
        runtime.step(&mut schedule).unwrap();
        assert_eq!(downstream_hits.load(Ordering::SeqCst), 1);
        assert!(!runtime.is_running());

        // Clean up window.
        let mut platform = runtime
            .world_mut()
            .remove_non_send_resource::<Platform>()
            .unwrap();
        platform.destroy_window(win_id).unwrap();
    }

    #[test]
    fn fallible_system_error_surfaces_through_runtime_step() {
        #[derive(Debug)]
        struct TestGpuError;
        impl std::fmt::Display for TestGpuError {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("simulated gpu error")
            }
        }
        impl std::error::Error for TestGpuError {}

        let mut runtime = EngineRuntime::new(Some(2));
        let mut builder = runtime.schedule_builder("fallible_test");
        builder.add_system(|| -> Result<(), TestGpuError> { Err(TestGpuError) });
        let mut schedule = builder.build().unwrap();

        let err = runtime.step(&mut schedule).unwrap_err();
        assert!(err.downcast_ref::<TestGpuError>().is_some());
    }

    #[test]
    fn poll_io_completions_system_flows_into_cerberus_event_reader() {
        use replicant_io::{IoPayload, IoRequest, MemoryBackend, StorageDomain, VfsPath};

        let mut runtime = EngineRuntime::new(Some(2));
        let assets = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("config/boot.txt", b"hello-replicant".to_vec())
                .unwrap(),
        );
        runtime
            .file_system()
            .mount(StorageDomain::Assets, 0, assets);

        let expected_handle = runtime.file_system().submit(IoRequest::read_all(
            StorageDomain::Assets,
            VfsPath::new("config/boot.txt").unwrap(),
        ));

        let received = Arc::new(AtomicUsize::new(0));
        let received_sys = Arc::clone(&received);

        let mut builder = runtime.schedule_builder("io_frame");
        let poll_io = builder.add_system(poll_io_completions_system);
        let consume_io = builder.add_system(move |mut reader: EventReader<IoCompletion>| {
            for completion in reader.read() {
                if completion.handle == expected_handle {
                    assert_eq!(
                        completion.result,
                        Ok(IoPayload::Bytes(b"hello-replicant".to_vec()))
                    );
                    received_sys.fetch_add(1, Ordering::SeqCst);
                }
            }
        });
        builder.before(poll_io, consume_io);

        let mut schedule = builder.build().unwrap();
        // Neither system requires the main thread (FileSystem and IoEvents are Send + Sync).
        assert_eq!(schedule.main_thread_system_count(), 0);

        runtime.step(&mut schedule).unwrap();
        assert_eq!(received.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn draw_list_schedule_runs_extraction_and_compilation_off_main_thread() {
        use replicant_gfx::{
            AssetEpoch, DrawCommand, DrawEntry, DrawListCompiler, DrawPhase, DrawPhaseMask,
            IndexBufferBinding, IndexFormat, MaterialId, MaterialResolver, MeshId, MeshResolver,
            NoOpPacketCache, ResolvedMaterial, ResolvedMesh, VertexStreamBinding, ViewId,
        };
        use replicant_rhi::{BufferId, PipelineId};

        struct SingleMesh(ResolvedMesh);
        impl MeshResolver for SingleMesh {
            fn resolve_mesh(&self, _mesh: MeshId, _submesh: u16) -> Option<ResolvedMesh> {
                Some(self.0)
            }
        }

        struct SingleMaterial {
            pipeline: PipelineId,
            pc: [u8; 4],
        }
        impl MaterialResolver for SingleMaterial {
            fn resolve_material(
                &self,
                _material: MaterialId,
                _phase: DrawPhase,
                _vertex_layout_hash: u64,
            ) -> Option<ResolvedMaterial<'_>> {
                Some(ResolvedMaterial {
                    pipeline: self.pipeline,
                    pipeline_sort_id: 1,
                    material_sort_id: 1,
                    push_constants: &self.pc,
                    epoch: AssetEpoch(1),
                })
            }
        }

        let mut runtime = EngineRuntime::new(Some(2));
        runtime.world_mut().insert_resource(SingleMesh(ResolvedMesh {
            vertex_streams: [
                Some(VertexStreamBinding {
                    slot: 0,
                    buffer: BufferId::new(1, 1),
                    offset: 0,
                }),
                None,
                None,
                None,
            ],
            index_buffer: Some(IndexBufferBinding {
                buffer: BufferId::new(2, 1),
                offset: 0,
                format: IndexFormat::Uint32,
            }),
            draw_template: DrawCommand::Indexed {
                index_count: 36,
                instance_count: 1,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            },
            vertex_layout_hash: 1,
            sort_id: 1,
            epoch: AssetEpoch(1),
        }));
        runtime.world_mut().insert_resource(SingleMaterial {
            pipeline: PipelineId::new(10, 1),
            pc: [1, 2, 3, 4],
        });

        let mut builder = runtime.schedule_builder("draw_list_frame");
        let clear = builder.add_system(clear_draw_lists_system);
        let extract = builder.add_system(|mut frame: ResMut<FrameDrawLists>| {
            let entry = DrawEntry::new(MeshId::new(1, 1), MaterialId::new(1, 1))
                .with_instances(0, 2)
                .with_depth(0.3);
            frame.submit_masked(ViewId(0), DrawPhaseMask::OPAQUE | DrawPhaseMask::SHADOW, entry);
        });
        let compile = builder.add_system(
            |high_level: Res<FrameDrawLists>,
             meshes: Res<SingleMesh>,
             materials: Res<SingleMaterial>,
             pool: Res<TaskPool>,
             mut compiled: ResMut<CompiledFrameDrawLists>| {
                *compiled = DrawListCompiler::compile_frame_parallel(
                    &high_level,
                    &*meshes,
                    &*materials,
                    &NoOpPacketCache,
                    &pool,
                    AssetEpoch(1),
                );
            },
        );

        builder.before(clear, extract).before(extract, compile);
        let mut schedule = builder.build().unwrap();
        assert_eq!(schedule.main_thread_system_count(), 0);

        runtime.step(&mut schedule).unwrap();
        let compiled = runtime
            .world()
            .resource::<CompiledFrameDrawLists>()
            .unwrap();
        assert_eq!(compiled.len(), 2);
        assert_eq!(compiled.get(ViewId(0), DrawPhase::Opaque).unwrap().len(), 1);
        assert_eq!(compiled.get(ViewId(0), DrawPhase::Shadow).unwrap().len(), 1);
    }
}
