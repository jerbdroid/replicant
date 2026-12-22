//! Application, plugin, schedule, and system-set framework for Replicant.
//!
//! `replicant_app` sits directly above `cerberus` (with no dependency on
//! windowing, graphics, or scene crates) and compiles declarative [`App`]
//! schedules and [`SystemSet`] orderings down to zero-overhead Cerberus
//! parallel DAG [`Schedule`](cerberus::scheduler::Schedule)s.

pub mod app;
pub mod error;
pub mod plugin;
pub mod schedule;
pub mod time;

pub use app::{App, AppControl, BuiltApp, Runner, default_runner};
pub use error::AppError;
pub use plugin::{
    Plugin, PluginGroup, PluginGroupBuilder, PluginGroupBuilderMarker, PluginGroupMarker,
    PluginMarker, PluginTupleMarker, Plugins,
};
pub use schedule::{
    FixedUpdateSet, IntoSystemConfig, IntoSystemConfigs, IntoSystemSetConfigs, IsSingleSystem,
    IsSystemConfig, IsSystemTuple, PostUpdateSet, PreUpdateSet, RenderSet, ScheduleLabel,
    SystemConfig, SystemConfigs, SystemSet, SystemSetConfig, SystemSetConfigs, SystemSetKey,
    UpdateSet, main_thread_system,
};
pub use time::{
    DEFAULT_FIXED_HZ, DEFAULT_MAX_DELTA, DEFAULT_MAX_FIXED_STEPS_PER_FRAME, FixedTime, Time,
};

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    use cerberus::ecs::World;
    use cerberus::events::{EventReader, EventWriter};
    use cerberus::scheduler::{Res, ResMut};

    use super::*;

    #[derive(Clone, Default)]
    struct Log(Arc<Mutex<Vec<String>>>);

    impl Log {
        fn push(&self, entry: impl Into<String>) {
            self.0.lock().unwrap().push(entry.into());
        }

        fn entries(&self) -> Vec<String> {
            self.0.lock().unwrap().clone()
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum CustomSet {
        A,
        B,
        C,
        Parent,
        Child,
    }
    impl SystemSet for CustomSet {}

    #[test]
    fn full_lifecycle_and_reverse_plugin_cleanup_order() {
        let log = Log::default();

        struct PluginOne(Log);
        impl Plugin for PluginOne {
            fn build(&self, app: &mut App) {
                self.0.push("build:1");
                let log = self.0.clone();
                app.add_systems(ScheduleLabel::Startup, move || log.push("startup"));
                let log = self.0.clone();
                app.add_systems(ScheduleLabel::PreUpdate, move || log.push("pre_update"));
                let log = self.0.clone();
                app.add_systems(ScheduleLabel::FixedUpdate, move || log.push("fixed_update"));
            }

            fn finish(&self, _app: &mut App) -> Result<(), AppError> {
                self.0.push("finish:1");
                Ok(())
            }

            fn cleanup(&self, _world: &mut World) -> Result<(), AppError> {
                self.0.push("cleanup:1");
                Ok(())
            }
        }

        struct PluginTwo(Log);
        impl Plugin for PluginTwo {
            fn build(&self, app: &mut App) {
                self.0.push("build:2");
                let log = self.0.clone();
                app.add_systems(ScheduleLabel::Update, move || log.push("update"));
                let log = self.0.clone();
                app.add_systems(ScheduleLabel::PostUpdate, move || log.push("post_update"));
                let log = self.0.clone();
                app.add_systems(ScheduleLabel::Render, move || log.push("render"));
                let log = self.0.clone();
                app.add_systems(ScheduleLabel::Shutdown, move || log.push("shutdown_sys"));
            }

            fn finish(&self, _app: &mut App) -> Result<(), AppError> {
                self.0.push("finish:2");
                Ok(())
            }

            fn cleanup(&self, _world: &mut World) -> Result<(), AppError> {
                self.0.push("cleanup:2");
                Ok(())
            }
        }

        let mut app = App::new();
        app.set_thread_count(Some(2))
            .add_plugins((PluginOne(log.clone()), PluginTwo(log.clone())));
        app.world_mut()
            .resource_mut::<FixedTime>()
            .unwrap()
            .set_timestep(Duration::from_millis(10));

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();
        // 25 ms delta at 10 ms fixed step => 2 FixedUpdate ticks.
        built.update_with_delta(Duration::from_millis(25)).unwrap();
        built.shutdown().unwrap();

        assert_eq!(
            log.entries(),
            vec![
                "build:1",
                "build:2",
                "finish:1",
                "finish:2",
                "startup",
                "pre_update",
                "fixed_update",
                "fixed_update",
                "update",
                "post_update",
                "render",
                "shutdown_sys",
                "cleanup:2",
                "cleanup:1",
            ]
        );
    }

    #[test]
    fn cross_plugin_system_sets_handle_empty_intermediate_sets_and_nesting() {
        let log = Log::default();

        let l_clear = log.clone();
        let l_submit = log.clone();
        let l_child = log.clone();
        let l_after_parent = log.clone();

        let mut app = App::new();
        app.set_thread_count(Some(2))
            // Register Submit BEFORE Clear; RenderSet::Clear -> (empty Extract/Upload/Compile) -> Submit must still hold.
            .add_systems(
                ScheduleLabel::Render,
                (
                    (move || l_submit.push("submit")).in_set(RenderSet::Submit).weight(500),
                    (move || l_clear.push("clear")).in_set(RenderSet::Clear),
                ),
            )
            // Nested set: Child in Parent, and after_parent runs after Parent.
            .configure_sets(
                ScheduleLabel::Update,
                CustomSet::Child.in_set(CustomSet::Parent),
            )
            .add_systems(
                ScheduleLabel::Update,
                (
                    (move || l_after_parent.push("after_parent")).after(CustomSet::Parent),
                    (move || l_child.push("child")).in_set(CustomSet::Child),
                ),
            );

        let mut built = app.build().unwrap();
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        built.shutdown().unwrap();

        assert_eq!(
            log.entries(),
            vec!["child", "after_parent", "clear", "submit"]
        );
    }

    #[test]
    fn detects_set_ordering_cycle() {
        let mut app = App::new();
        app.configure_sets(
            ScheduleLabel::Update,
            (
                CustomSet::A.before(CustomSet::B),
                CustomSet::B.before(CustomSet::C),
                CustomSet::C.before(CustomSet::A),
            ),
        )
        .add_systems(ScheduleLabel::Update, (|| {}).in_set(CustomSet::A));

        let err = match app.build() {
            Ok(_) => panic!("expected set cycle error"),
            Err(err) => err,
        };
        assert!(matches!(
            err,
            AppError::SetCycle {
                schedule: ScheduleLabel::Update,
                ..
            }
        ));
    }

    #[test]
    fn chain_run_if_and_main_thread_system_work() {
        let log = Log::default();
        let main_tid = thread::current().id();
        // `!Send` handle captured directly inside a main-thread closure.
        let non_send_tag = Rc::new("main_only");

        #[derive(Default)]
        struct Gate(bool);

        let l1 = log.clone();
        let l2 = log.clone();
        let l3 = log.clone();
        let l4 = log.clone();

        let mut app = App::new();
        app.set_thread_count(Some(2))
            .insert_resource(Gate(false))
            .add_systems(
                ScheduleLabel::Update,
                (
                    move || l1.push("first"),
                    (move || l2.push("gated")).run_if(|g: Res<Gate>| g.0),
                    move || l3.push("third"),
                    main_thread_system(move || {
                        assert_eq!(thread::current().id(), main_tid);
                        l4.push(*non_send_tag);
                    }),
                )
                    .chain(),
            );

        let mut built = app.build().unwrap();
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        assert_eq!(log.entries(), vec!["first", "third", "main_only"]);

        built.world_mut().resource_mut::<Gate>().unwrap().0 = true;
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        assert_eq!(
            log.entries(),
            vec![
                "first",
                "third",
                "main_only",
                "first",
                "gated",
                "third",
                "main_only"
            ]
        );
        built.shutdown().unwrap();
    }

    #[test]
    fn pre_update_exit_short_circuits_remaining_schedules() {
        let log = Log::default();
        let l_pre = log.clone();
        let l_upd = log.clone();
        let l_ren = log.clone();

        let mut app = App::new();
        app.set_thread_count(Some(2))
            .add_systems(
                ScheduleLabel::PreUpdate,
                move |mut ctrl: ResMut<AppControl>| {
                    l_pre.push("pre_exit");
                    ctrl.request_exit();
                },
            )
            .add_systems(ScheduleLabel::Update, move || l_upd.push("update"))
            .add_systems(ScheduleLabel::Render, move || l_ren.push("render"));

        let mut built = app.build().unwrap();
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        assert!(!built.is_running());
        assert_eq!(log.entries(), vec!["pre_exit"]);
        built.shutdown().unwrap();
    }

    #[test]
    fn plugin_group_set_disable_and_duplicate_detection() {
        #[derive(Clone)]
        struct Alpha(u32);
        impl Plugin for Alpha {
            fn build(&self, app: &mut App) {
                app.insert_resource(self.0);
            }
        }

        struct Beta;
        impl Plugin for Beta {
            fn build(&self, app: &mut App) {
                app.insert_resource("beta");
            }
        }

        struct SampleGroup;
        impl PluginGroup for SampleGroup {
            fn build(self) -> PluginGroupBuilder {
                PluginGroupBuilder::new().add(Alpha(1)).add(Beta)
            }
        }

        let mut app = App::new();
        app.add_plugins(SampleGroup.set(Alpha(42)).disable::<Beta>());
        assert!(app.is_plugin_added::<Alpha>());
        assert!(!app.is_plugin_added::<Beta>());
        let built = app.build().unwrap();
        assert_eq!(built.world().resource::<u32>(), Some(&42));
        assert_eq!(built.world().resource::<&'static str>(), None);
        built.shutdown().unwrap();

        // Duplicate unique plugin triggers AppError::DuplicatePlugin.
        let mut dup = App::new();
        dup.add_plugins((Alpha(1), Alpha(2)));
        let err = match dup.build() {
            Ok(_) => panic!("expected duplicate plugin error"),
            Err(err) => err,
        };
        assert!(matches!(err, AppError::DuplicatePlugin { .. }));
    }

    #[test]
    fn events_and_default_runner_with_max_frames() {
        #[derive(Clone, Copy)]
        struct Ping(u32);

        let mut app = App::new();
        app.set_thread_count(Some(2))
            .add_event::<Ping>()
            .insert_resource(0u32)
            .add_systems(
                ScheduleLabel::Update,
                |mut w: EventWriter<Ping>| w.send(Ping(5)),
            )
            .add_systems(
                ScheduleLabel::PostUpdate,
                |mut r: EventReader<Ping>, mut sum: ResMut<u32>| {
                    for p in r.read() {
                        *sum += p.0;
                    }
                },
            );
        app.world_mut()
            .resource_mut::<AppControl>()
            .unwrap()
            .max_frames = Some(3);

        let observed = Arc::new(Mutex::new(0u32));
        let obs = Arc::clone(&observed);
        app.add_systems(ScheduleLabel::Shutdown, move |sum: Res<u32>| {
            *obs.lock().unwrap() = *sum;
        });

        app.run().unwrap();
        assert_eq!(*observed.lock().unwrap(), 15);
    }

    #[test]
    fn cleanup_still_runs_when_system_fails() {
        #[derive(Debug)]
        struct Boom;
        impl std::fmt::Display for Boom {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("boom")
            }
        }
        impl std::error::Error for Boom {}

        let log = Log::default();
        struct GuardPlugin(Log);
        impl Plugin for GuardPlugin {
            fn build(&self, _app: &mut App) {}
            fn cleanup(&self, _world: &mut World) -> Result<(), AppError> {
                self.0.push("cleaned_up");
                Ok(())
            }
        }

        let mut app = App::new();
        app.set_thread_count(Some(1))
            .add_plugins(GuardPlugin(log.clone()))
            .add_systems(ScheduleLabel::Update, || -> Result<(), Boom> { Err(Boom) });

        let err = app.run().unwrap_err();
        assert!(matches!(
            err,
            AppError::SystemExecution {
                schedule: ScheduleLabel::Update,
                ..
            }
        ));
        assert_eq!(log.entries(), vec!["cleaned_up"]);
    }
}
