//! Core, time, async I/O, asset server, and scene plugins for Replicant.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use cerberus::ecs::World;
use cerberus::scheduler::{NonSendMut, Res, ResMut};
use replicant_app::{
    App, AppError, FixedTime, IntoSystemConfigs, Plugin, PostUpdateSet, PreUpdateSet,
    ScheduleLabel, Time,
};
use replicant_assets::{
    AssetServer, AssetServerConfig, asset_cpu_commit_system, asset_gpu_commit_system,
    asset_hot_reload_system, asset_server_update_system,
};
use replicant_gfx::{
    GraphicsEngine, MaterialRegistry, MeshRegistry, PipelineRegistry, SamplerCache, ShaderLibrary,
    TextureRegistry, VertexLayoutRegistry,
};
use replicant_io::{FileChangeEvent, FileChangeEvents, FileSystem, IoCompletion, IoEvents};

use crate::input_map::{
    ActionMapAssetLoader, ActiveActionMap, sync_action_map_asset_system,
};
use crate::plugins::graphics::GraphicsPlugin;
use crate::plugins::window::WindowPlugin;
use crate::runtime::{poll_file_changes_system, poll_io_completions_system};
use crate::scene::{
    PrefabAssetLoader, SceneAssetLoader, SceneEnvironment, SceneEvent, SceneManager,
    SceneSimulating, SceneSpatialIndex, SceneTypeRegistry, SceneVisible, Transient,
    WorldBoundsSyncState, pending_prefab_spawn_system, pending_scene_spawn_system,
    prefab_hot_reload_system, propagate_transforms_system, register_builtin_scene_types,
    scene_manager_lifecycle_system, scene_manager_tick_time_system, sync_camera_aspect_system,
    sync_spatial_index_system, update_world_bounds_system,
};
use crate::time::{DEFAULT_FIXED_HZ, DEFAULT_MAX_DELTA, DEFAULT_MAX_FIXED_STEPS_PER_FRAME};
use crate::trace::EngineTraceSink;

/// Resource storing the active [`EngineTraceSink`] when tracing is enabled by [`TaskPoolPlugin`].
#[derive(Clone)]
pub struct ActiveTraceSink {
    pub sink: Arc<EngineTraceSink>,
    pub print_summary_on_exit: bool,
    pub export_json_path: Option<PathBuf>,
}

/// Configures the engine-wide Cerberus [`TaskPool`](cerberus::scheduler::TaskPool)
/// and optional [`EngineTraceSink`] profiling output.
#[derive(Debug, Clone, Default)]
pub struct TaskPoolPlugin {
    /// Pin worker thread count, or `None` to use `available_parallelism()`.
    pub threads: Option<usize>,
    /// Enable lock-free trace counters and print a summary on shutdown.
    pub trace: bool,
    /// Optional Chrome Trace / Perfetto JSON output path on shutdown.
    pub trace_json: Option<PathBuf>,
}

impl TaskPoolPlugin {
    #[must_use]
    pub fn with_threads(threads: Option<usize>) -> Self {
        Self {
            threads,
            ..Self::default()
        }
    }
}

impl Plugin for TaskPoolPlugin {
    fn build(&self, app: &mut App) {
        app.set_thread_count(self.threads);
        if self.trace || self.trace_json.is_some() {
            let sink = Arc::new(EngineTraceSink::new(self.trace_json.is_some()));
            app.set_trace_sink(sink.clone());
            app.insert_resource(ActiveTraceSink {
                sink,
                print_summary_on_exit: self.trace,
                export_json_path: self.trace_json.clone(),
            });
        }
    }

    fn cleanup(&self, world: &mut World) -> Result<(), AppError> {
        let Some(active) = world.remove_resource::<ActiveTraceSink>() else {
            return Ok(());
        };
        if active.print_summary_on_exit {
            println!("{}", active.sink.format_summary());
        }
        if let Some(path) = &active.export_json_path {
            active.sink.write_chrome_trace_json(path).map_err(|e| {
                AppError::custom(format!(
                    "failed to write trace JSON '{}': {e}",
                    path.display()
                ))
            })?;
            println!("Wrote Chrome Trace JSON to '{}'.", path.display());
        }
        Ok(())
    }
}

/// Configures [`Time`] and [`FixedTime`] resources.
#[derive(Debug, Clone)]
pub struct TimePlugin {
    pub max_delta: Duration,
    pub fixed_hz: f64,
    pub max_fixed_steps_per_frame: u32,
    pub initial_scale: f64,
}

impl Default for TimePlugin {
    fn default() -> Self {
        Self {
            max_delta: DEFAULT_MAX_DELTA,
            fixed_hz: DEFAULT_FIXED_HZ,
            max_fixed_steps_per_frame: DEFAULT_MAX_FIXED_STEPS_PER_FRAME,
            initial_scale: 1.0,
        }
    }
}

impl Plugin for TimePlugin {
    fn build(&self, app: &mut App) {
        let mut time = Time::new();
        time.set_max_delta(self.max_delta);
        time.set_scale(self.initial_scale);

        let mut fixed = FixedTime::from_hz(self.fixed_hz);
        fixed.set_max_steps_per_frame(self.max_fixed_steps_per_frame);

        app.insert_resource(time).insert_resource(fixed);
    }
}

/// Registers the async VFS [`FileSystem`], I/O completion & file-change event channels,
/// and polling systems in [`PreUpdateSet::IoPoll`].
#[derive(Debug, Clone, Default)]
pub struct IoPlugin;

impl Plugin for IoPlugin {
    fn build(&self, app: &mut App) {
        app.add_event::<IoCompletion>()
            .add_event::<FileChangeEvent>()
            .init_resource::<FileSystem>()
            .init_resource::<IoEvents>()
            .init_resource::<FileChangeEvents>()
            .add_systems(
                ScheduleLabel::PreUpdate,
                (poll_io_completions_system, poll_file_changes_system).in_set(PreUpdateSet::IoPoll),
            );
    }
}

/// Registers [`AssetServer`] and its hot-reload / update / commit systems.
///
/// Automatically selects [`asset_gpu_commit_system`] when [`GraphicsPlugin`] is
/// present, or [`asset_cpu_commit_system`] for pure CPU / headless apps.
#[derive(Debug, Clone, Default)]
pub struct AssetPlugin {
    /// Run decoding inline on the calling thread (ideal for deterministic tests/CLI tools).
    pub inline: bool,
    /// Optional explicit [`AssetServerConfig`].
    pub config: Option<AssetServerConfig>,
}

impl AssetPlugin {
    #[must_use]
    pub fn inline() -> Self {
        Self {
            inline: true,
            config: None,
        }
    }
}

#[allow(clippy::type_complexity)]
fn asset_gpu_commit_adapter_system(
    (fs, server, engine, textures, meshes): (
        Res<FileSystem>,
        ResMut<AssetServer>,
        NonSendMut<GraphicsEngine>,
        ResMut<TextureRegistry>,
        ResMut<MeshRegistry>,
    ),
    (materials, pipelines, shaders, samplers, layouts): (
        ResMut<MaterialRegistry>,
        ResMut<PipelineRegistry>,
        ResMut<ShaderLibrary>,
        ResMut<SamplerCache>,
        Res<VertexLayoutRegistry>,
    ),
) {
    asset_gpu_commit_system(
        fs, server, engine, textures, meshes, materials, pipelines, shaders, samplers, layouts,
    );
}

impl Plugin for AssetPlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<AssetServer>() {
            let server = match &self.config {
                Some(cfg) => AssetServer::with_config(*cfg),
                None if self.inline => AssetServer::new_inline(),
                None => AssetServer::new(),
            };
            app.insert_resource(server);
        }

        if let Some(server) = app.world_mut().resource_mut::<AssetServer>() {
            server.register_loader(ActionMapAssetLoader::new());
        }
        app.init_resource::<ActiveActionMap>();

        app.add_systems(
            ScheduleLabel::PreUpdate,
            asset_hot_reload_system.in_set(PreUpdateSet::AssetHotReload),
        )
        .add_systems(
            ScheduleLabel::PostUpdate,
            sync_action_map_asset_system.after(PostUpdateSet::AssetCommit),
        );
    }

    fn finish(&self, app: &mut App) -> Result<(), AppError> {
        if app.is_plugin_added::<GraphicsPlugin>() {
            app.add_systems(
                ScheduleLabel::PostUpdate,
                (asset_server_update_system, asset_gpu_commit_adapter_system)
                    .chain()
                    .in_set(PostUpdateSet::AssetCommit),
            );
        } else {
            app.add_systems(
                ScheduleLabel::PostUpdate,
                (asset_server_update_system, asset_cpu_commit_system)
                    .chain()
                    .in_set(PostUpdateSet::AssetCommit),
            );
        }
        Ok(())
    }
}

/// Registers scene serialization types, scene/prefab asset loaders, transform
/// hierarchy propagation, world bounds, and spatial index maintenance.
#[derive(Debug, Clone, Default)]
pub struct ScenePlugin;

impl Plugin for ScenePlugin {
    fn build(&self, app: &mut App) {
        app.world_mut().register_tag::<Transient>();
        app.world_mut().register_tag::<SceneSimulating>();
        app.world_mut().register_tag::<SceneVisible>();

        if !app.world().contains_resource::<SceneTypeRegistry>() {
            let mut reg = SceneTypeRegistry::new();
            if let Err(err) = register_builtin_scene_types(&mut reg) {
                app.record_error(AppError::custom(format!(
                    "failed to register built-in scene types: {err}"
                )));
                return;
            }
            app.insert_resource(reg);
        }

        if let Some(server) = app.world_mut().resource_mut::<AssetServer>() {
            server.register_loader(SceneAssetLoader::new());
            server.register_loader(PrefabAssetLoader::new());
        }

        app.add_event::<SceneEvent>()
            .init_resource::<SceneManager>()
            .init_resource::<WorldBoundsSyncState>()
            .init_resource::<SceneSpatialIndex>()
            .init_resource::<SceneEnvironment>()
            .add_systems(
                ScheduleLabel::PreUpdate,
                scene_manager_tick_time_system.after(PreUpdateSet::Input),
            )
            .add_systems(
                ScheduleLabel::PostUpdate,
                (
                    scene_manager_lifecycle_system,
                    pending_scene_spawn_system,
                    pending_prefab_spawn_system,
                    prefab_hot_reload_system,
                )
                    .chain()
                    .in_set(PostUpdateSet::SceneSpawn),
            )
            .add_systems(
                ScheduleLabel::PostUpdate,
                propagate_transforms_system.in_set(PostUpdateSet::TransformPropagate),
            );
    }

    fn finish(&self, app: &mut App) -> Result<(), AppError> {
        if app.world().contains_resource::<MeshRegistry>() {
            app.add_systems(
                ScheduleLabel::PostUpdate,
                (update_world_bounds_system, sync_spatial_index_system)
                    .chain()
                    .in_set(PostUpdateSet::BoundsAndSpatial),
            );
        }
        if app.is_plugin_added::<WindowPlugin>() {
            app.add_systems(
                ScheduleLabel::PreUpdate,
                sync_camera_aspect_system.in_set(PreUpdateSet::WindowEvents),
            );
        }
        Ok(())
    }
}
