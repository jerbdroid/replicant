//! Core [`App`] builder, compiled [`BuiltApp`] executor, [`AppControl`], and [`Runner`].

use std::any::TypeId;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use cerberus::ecs::World;
use cerberus::events::{Event, EventRegistry};
use cerberus::scheduler::{Schedule, TaskPool, TraceSink};

use crate::error::AppError;
use crate::plugin::{Plugin, Plugins};
use crate::schedule::{
    FixedUpdateSet, IntoSystemConfigs, IntoSystemSetConfigs, PostUpdateSet, PreUpdateSet,
    RenderSet, ScheduleGraph, ScheduleLabel, UpdateSet,
};
use crate::time::{FixedTime, Time};

/// Shared application lifecycle control state stored in [`World`].
#[derive(Debug, Clone)]
pub struct AppControl {
    /// Set to `false` (or call [`request_exit`](Self::request_exit)) to stop the main loop.
    pub running: bool,
    /// Number of frames completed by [`BuiltApp::update`] / [`BuiltApp::update_with_delta`].
    pub frame_count: u64,
    /// Optional hard limit on completed frames before the loop exits cleanly.
    pub max_frames: Option<u64>,
}

impl Default for AppControl {
    fn default() -> Self {
        Self {
            running: true,
            frame_count: 0,
            max_frames: None,
        }
    }
}

impl AppControl {
    /// Requests a clean exit at the end of the current phase/frame.
    #[inline]
    pub fn request_exit(&mut self) {
        self.running = false;
    }

    /// Returns `true` while the app should continue executing frames.
    #[inline]
    #[must_use]
    pub fn should_continue(&self) -> bool {
        if !self.running {
            return false;
        }
        if let Some(limit) = self.max_frames
            && self.frame_count >= limit
        {
            return false;
        }
        true
    }
}

/// Pluggable execution driver for [`App::run`].
pub type Runner = Box<dyn FnOnce(BuiltApp) -> Result<(), AppError>>;

/// Default frame-loop runner:
/// 1. Runs [`ScheduleLabel::Startup`] and resets the frame clock.
/// 2. Steps frames while [`BuiltApp::is_running`] is `true`.
/// 3. Always runs [`BuiltApp::shutdown`] before returning any loop error.
pub fn default_runner(mut app: BuiltApp) -> Result<(), AppError> {
    let mut run_result = app.run_startup();
    if run_result.is_ok() {
        while app.is_running() {
            if let Err(err) = app.update() {
                run_result = Err(err);
                break;
            }
        }
    }
    let shutdown_result = app.shutdown();
    run_result.and(shutdown_result)
}

/// Top-level Replicant application builder.
///
/// Configure resources, events, plugins, schedules, and systems on `App`, then
/// either execute via [`App::run`] or compile into a steppable [`BuiltApp`] via
/// [`App::build`] for deterministic tests, benchmarks, or external hosts.
pub struct App {
    world: World,
    events: EventRegistry,
    pool: Option<TaskPool>,
    thread_count: Option<usize>,
    trace_sink: Option<Arc<dyn TraceSink>>,
    schedules: HashMap<ScheduleLabel, ScheduleGraph>,
    plugins: Vec<Box<dyn Plugin>>,
    plugin_types: HashSet<TypeId>,
    pending_error: Option<AppError>,
    runner: Runner,
}

impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}

impl App {
    /// Creates a new `App` pre-seeded with [`AppControl`], [`Time`], [`FixedTime`],
    /// and the standard `SystemSet` ordering chains for all built-in schedules.
    #[must_use]
    pub fn new() -> Self {
        let mut world = World::new();
        world.insert_resource(AppControl::default());
        world.insert_resource(Time::default());
        world.insert_resource(FixedTime::default());

        let mut app = Self {
            world,
            events: EventRegistry::new(),
            pool: None,
            thread_count: None,
            trace_sink: None,
            schedules: HashMap::new(),
            plugins: Vec::new(),
            plugin_types: HashSet::new(),
            pending_error: None,
            runner: Box::new(default_runner),
        };

        // Pre-wire standard SystemSet ordering chains so plugins and game code
        // can target any built-in set immediately.
        app.configure_sets(
            ScheduleLabel::PreUpdate,
            (
                PreUpdateSet::PlatformPump,
                PreUpdateSet::WindowEvents,
                PreUpdateSet::Input,
            )
                .chain(),
        );
        app.configure_sets(
            ScheduleLabel::PreUpdate,
            (PreUpdateSet::IoPoll, PreUpdateSet::AssetHotReload).chain(),
        );
        app.configure_sets(
            ScheduleLabel::FixedUpdate,
            (
                FixedUpdateSet::PrePhysics,
                FixedUpdateSet::Simulation,
                FixedUpdateSet::PostSimulation,
            )
                .chain(),
        );
        app.configure_sets(ScheduleLabel::Update, UpdateSet::Gameplay);
        app.configure_sets(
            ScheduleLabel::PostUpdate,
            (
                PostUpdateSet::AssetCommit,
                PostUpdateSet::SceneSpawn,
                PostUpdateSet::TransformPropagate,
                PostUpdateSet::BoundsAndSpatial,
            )
                .chain(),
        );
        app.configure_sets(
            ScheduleLabel::Render,
            (
                RenderSet::Clear,
                RenderSet::Extract,
                RenderSet::Upload,
                RenderSet::Compile,
                RenderSet::Submit,
            )
                .chain(),
        );

        app
    }

    /// Returns a shared reference to the underlying [`World`].
    #[inline]
    #[must_use]
    pub fn world(&self) -> &World {
        &self.world
    }

    /// Returns an exclusive reference to the underlying [`World`].
    #[inline]
    #[must_use]
    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    /// Pins the worker thread count used when constructing the default [`TaskPool`].
    /// Ignored if an explicit pool is attached via [`set_task_pool`](Self::set_task_pool).
    pub fn set_thread_count(&mut self, threads: Option<usize>) -> &mut Self {
        self.thread_count = threads;
        self
    }

    /// Attaches an optional [`TraceSink`] when constructing the default [`TaskPool`].
    /// Ignored if an explicit pool is attached via [`set_task_pool`](Self::set_task_pool).
    pub fn set_trace_sink(&mut self, sink: Arc<dyn TraceSink>) -> &mut Self {
        self.trace_sink = Some(sink);
        self
    }

    /// Attaches an externally constructed [`TaskPool`] to share across all schedules.
    pub fn set_task_pool(&mut self, pool: TaskPool) -> &mut Self {
        self.pool = Some(pool);
        self
    }

    /// Inserts (or replaces) a `Send + Sync + 'static` resource in [`World`].
    pub fn insert_resource<R: Send + Sync + 'static>(&mut self, resource: R) -> &mut Self {
        self.world.insert_resource(resource);
        self
    }

    /// Inserts `R::default()` into [`World`] if `R` is not already registered.
    pub fn init_resource<R: Default + Send + Sync + 'static>(&mut self) -> &mut Self {
        if !self.world.contains_resource::<R>() {
            self.world.insert_resource(R::default());
        }
        self
    }

    /// Inserts (or replaces) a `!Send` main-thread-affine resource in [`World`].
    pub fn insert_non_send_resource<R: 'static>(&mut self, resource: R) -> &mut Self {
        self.world.insert_non_send_resource(resource);
        self
    }

    /// Registers double-buffered event type `E` in [`EventRegistry`] and [`World`].
    pub fn add_event<E: Event>(&mut self) -> &mut Self {
        self.events.register::<E>(&mut self.world);
        self
    }

    /// Registers one or more systems (with optional `.in_set(...)`, `.before(...)`,
    /// `.after(...)`, `.chain()`, `.run_if(...)`, `.weight(...)`, `.on_main_thread()`)
    /// into `schedule`.
    pub fn add_systems<M>(
        &mut self,
        schedule: ScheduleLabel,
        systems: impl IntoSystemConfigs<M>,
    ) -> &mut Self {
        self.schedules
            .entry(schedule)
            .or_default()
            .add_systems(systems.into_system_configs());
        self
    }

    /// Configures `SystemSet` ordering and nesting relationships in `schedule`.
    pub fn configure_sets(
        &mut self,
        schedule: ScheduleLabel,
        sets: impl IntoSystemSetConfigs,
    ) -> &mut Self {
        self.schedules
            .entry(schedule)
            .or_default()
            .configure_sets(sets.into_set_configs());
        self
    }

    /// Registers a [`Plugin`], [`PluginGroup`], [`PluginGroupBuilder`](crate::PluginGroupBuilder),
    /// or tuple of plugins onto this `App`.
    pub fn add_plugins<M>(&mut self, plugins: impl Plugins<M>) -> &mut Self {
        plugins.add_to_app(self);
        self
    }

    /// Returns `true` if a plugin of type `P` has already been registered.
    #[inline]
    #[must_use]
    pub fn is_plugin_added<P: Plugin>(&self) -> bool {
        self.plugin_types.contains(&TypeId::of::<P>())
    }

    /// Records an error to be returned when [`build`](Self::build) / [`run`](Self::run) is called.
    pub fn record_error(&mut self, err: AppError) {
        if self.pending_error.is_none() {
            self.pending_error = Some(err);
        }
    }

    pub(crate) fn add_boxed_plugin(&mut self, type_id: TypeId, plugin: Box<dyn Plugin>) {
        if plugin.is_unique() && !self.plugin_types.insert(type_id) {
            self.record_error(AppError::DuplicatePlugin {
                name: plugin.name().to_owned(),
            });
            return;
        }
        plugin.build(self);
        self.plugins.push(plugin);
    }

    /// Replaces the execution runner invoked by [`App::run`].
    pub fn set_runner(
        &mut self,
        runner: impl FnOnce(BuiltApp) -> Result<(), AppError> + 'static,
    ) -> &mut Self {
        self.runner = Box::new(runner);
        self
    }

    /// Finalizes plugins, constructs the shared [`TaskPool`], compiles all
    /// schedules into Cerberus [`Schedule`]s, and returns a steppable [`BuiltApp`].
    pub fn build(mut self) -> Result<BuiltApp, AppError> {
        if let Some(err) = self.pending_error.take() {
            return Err(err);
        }

        // Construct or reuse the engine-wide TaskPool and expose it as a World resource
        // before `Plugin::finish` runs so plugins can attach it to GPU/asset subsystems.
        let pool = match self.pool.take() {
            Some(existing) => existing,
            None => match self.trace_sink.take() {
                Some(sink) => {
                    let count = self.thread_count.unwrap_or_else(|| {
                        std::thread::available_parallelism()
                            .map(std::num::NonZeroUsize::get)
                            .unwrap_or(1)
                    });
                    TaskPool::with_trace_sink(count, sink)
                }
                None => match self.thread_count {
                    Some(count) => TaskPool::with_threads(count),
                    None => TaskPool::new(),
                },
            },
        };
        self.world.insert_resource(pool.clone());

        // Run `Plugin::finish` in registration order.
        let plugins = std::mem::take(&mut self.plugins);
        for (finished_count, plugin) in plugins.iter().enumerate() {
            if let Err(err) = plugin.finish(&mut self) {
                // Clean up already-finished plugins in reverse order before returning error.
                for p in plugins[..finished_count].iter().rev() {
                    let _ = p.cleanup(&mut self.world);
                }
                return Err(err);
            }
        }
        if let Some(err) = self.pending_error.take() {
            for p in plugins.iter().rev() {
                let _ = p.cleanup(&mut self.world);
            }
            return Err(err);
        }

        // Compile every registered ScheduleGraph into a Cerberus Schedule.
        let mut compile_one = |label: ScheduleLabel| -> Result<Option<Schedule>, AppError> {
            match self.schedules.remove(&label) {
                Some(graph) => graph.compile(label, pool.clone()),
                None => Ok(None),
            }
        };

        let compiled = CompiledSchedules {
            startup: compile_one(ScheduleLabel::Startup)?,
            pre_update: compile_one(ScheduleLabel::PreUpdate)?,
            fixed_update: compile_one(ScheduleLabel::FixedUpdate)?,
            update: compile_one(ScheduleLabel::Update)?,
            post_update: compile_one(ScheduleLabel::PostUpdate)?,
            render: compile_one(ScheduleLabel::Render)?,
            shutdown: compile_one(ScheduleLabel::Shutdown)?,
        };

        Ok(BuiltApp {
            pool,
            world: self.world,
            events: self.events,
            schedules: compiled,
            plugins,
            startup_ran: false,
            shut_down: false,
        })
    }

    /// Builds this application and executes it via the configured [`Runner`].
    pub fn run(mut self) -> Result<(), AppError> {
        let runner = std::mem::replace(&mut self.runner, Box::new(default_runner));
        let built = self.build()?;
        runner(built)
    }
}

struct CompiledSchedules {
    startup: Option<Schedule>,
    pre_update: Option<Schedule>,
    fixed_update: Option<Schedule>,
    update: Option<Schedule>,
    post_update: Option<Schedule>,
    render: Option<Schedule>,
    shutdown: Option<Schedule>,
}

/// A compiled, executable application returned by [`App::build`].
///
/// Supports both full frame-loop execution (via [`default_runner`]) and manual
/// single-frame stepping ([`update`](Self::update) /
/// [`update_with_delta`](Self::update_with_delta)) for tests and benchmarks.
pub struct BuiltApp {
    pool: TaskPool,
    world: World,
    events: EventRegistry,
    schedules: CompiledSchedules,
    plugins: Vec<Box<dyn Plugin>>,
    startup_ran: bool,
    shut_down: bool,
}

impl BuiltApp {
    /// Returns a handle to the shared engine-wide [`TaskPool`].
    #[inline]
    #[must_use]
    pub fn pool(&self) -> &TaskPool {
        &self.pool
    }

    /// Returns a shared reference to [`World`].
    #[inline]
    #[must_use]
    pub fn world(&self) -> &World {
        &self.world
    }

    /// Returns an exclusive reference to [`World`].
    #[inline]
    #[must_use]
    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    /// Returns `true` if [`AppControl::should_continue`] is currently `true`.
    #[inline]
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.world
            .resource::<AppControl>()
            .is_some_and(AppControl::should_continue)
    }

    /// Runs the [`ScheduleLabel::Startup`] schedule once (idempotent) and
    /// resets the [`Time`] wall-clock anchor so startup work is not counted in
    /// frame 0's delta.
    pub fn run_startup(&mut self) -> Result<(), AppError> {
        if self.startup_ran {
            return Ok(());
        }
        self.startup_ran = true;
        if let Some(startup) = self.schedules.startup.as_mut() {
            startup
                .try_run(&mut self.world)
                .map_err(|source| AppError::SystemExecution {
                    schedule: ScheduleLabel::Startup,
                    source,
                })?;
        }
        if let Some(time) = self.world.resource_mut::<Time>() {
            time.reset_clock();
        }
        Ok(())
    }

    /// Advances [`Time`] using the wall clock and executes one full frame
    /// (`PreUpdate` -> `0..N FixedUpdate` -> `Update` -> `PostUpdate` -> `Render` -> `events.update_all`).
    pub fn update(&mut self) -> Result<(), AppError> {
        if let Some(time) = self.world.resource_mut::<Time>() {
            time.advance();
        }
        self.run_frame()
    }

    /// Advances [`Time`] by an explicit `raw_delta` and executes one full frame.
    ///
    /// Ideal for deterministic tests, headless benchmarks, and replays.
    pub fn update_with_delta(&mut self, raw_delta: Duration) -> Result<(), AppError> {
        if let Some(time) = self.world.resource_mut::<Time>() {
            time.advance_with_delta(raw_delta);
        }
        self.run_frame()
    }

    fn run_frame(&mut self) -> Result<(), AppError> {
        // 1. PreUpdate (can request exit and short-circuit remaining schedules).
        if let Some(pre) = self.schedules.pre_update.as_mut() {
            if let Err(source) = pre.try_run(&mut self.world) {
                self.events.update_all(&mut self.world);
                return Err(AppError::SystemExecution {
                    schedule: ScheduleLabel::PreUpdate,
                    source,
                });
            }
            if !self.is_running() {
                self.events.update_all(&mut self.world);
                return Ok(());
            }
        }

        // 2. FixedUpdate (0..=max_steps_per_frame ticks driven by FixedTime).
        if let Some(fixed) = self.schedules.fixed_update.as_mut() {
            let scaled_delta = self.world.resource::<Time>().map_or(Duration::ZERO, |t| {
                if t.is_paused() {
                    Duration::ZERO
                } else {
                    t.delta()
                }
            });
            if let Some(fixed_time) = self.world.resource_mut::<FixedTime>() {
                fixed_time.begin_frame();
                fixed_time.accumulate(scaled_delta);
            }
            while self
                .world
                .resource_mut::<FixedTime>()
                .is_some_and(FixedTime::consume_step)
            {
                if let Err(source) = fixed.try_run(&mut self.world) {
                    self.events.update_all(&mut self.world);
                    return Err(AppError::SystemExecution {
                        schedule: ScheduleLabel::FixedUpdate,
                        source,
                    });
                }
            }
        }

        // 3. Update
        if let Some(update) = self.schedules.update.as_mut()
            && let Err(source) = update.try_run(&mut self.world)
        {
            self.events.update_all(&mut self.world);
            return Err(AppError::SystemExecution {
                schedule: ScheduleLabel::Update,
                source,
            });
        }

        // 4. PostUpdate
        if let Some(post) = self.schedules.post_update.as_mut()
            && let Err(source) = post.try_run(&mut self.world)
        {
            self.events.update_all(&mut self.world);
            return Err(AppError::SystemExecution {
                schedule: ScheduleLabel::PostUpdate,
                source,
            });
        }

        // 5. Render
        if let Some(render) = self.schedules.render.as_mut()
            && let Err(source) = render.try_run(&mut self.world)
        {
            self.events.update_all(&mut self.world);
            return Err(AppError::SystemExecution {
                schedule: ScheduleLabel::Render,
                source,
            });
        }

        // 6. Advance frame counter and double-buffered event channels.
        if let Some(control) = self.world.resource_mut::<AppControl>() {
            control.frame_count = control.frame_count.saturating_add(1);
        }
        self.events.update_all(&mut self.world);
        Ok(())
    }

    /// Runs [`ScheduleLabel::Shutdown`] and invokes every registered plugin's
    /// [`Plugin::cleanup`] hook in **reverse registration order**.
    pub fn shutdown(mut self) -> Result<(), AppError> {
        self.shutdown_inner()
    }

    fn shutdown_inner(&mut self) -> Result<(), AppError> {
        if self.shut_down {
            return Ok(());
        }
        self.shut_down = true;

        let mut first_err: Option<AppError> = None;

        if let Some(shutdown) = self.schedules.shutdown.as_mut()
            && let Err(source) = shutdown.try_run(&mut self.world)
        {
            first_err = Some(AppError::SystemExecution {
                schedule: ScheduleLabel::Shutdown,
                source,
            });
        }

        for plugin in self.plugins.iter().rev() {
            if let Err(err) = plugin.cleanup(&mut self.world)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }

        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

impl Drop for BuiltApp {
    fn drop(&mut self) {
        if !self.shut_down {
            let _ = self.shutdown_inner();
        }
    }
}
