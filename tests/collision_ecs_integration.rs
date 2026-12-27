use std::sync::{Arc, Mutex};
use std::time::Duration;

use cerberus::ecs::{Entity, World};
use cerberus::events::EventReader;
use glam::{Vec2, Vec3};
use replicant::collision_core::{
    ColliderMobility, ColliderRole, CollisionFilter, OneWayPolicy2d, QueryFilter, Ray2d, Ray3d,
    Shape2d, Shape3d, TriggerExitReason,
};
use replicant::{
    App, Collider2d, Collider3d, CollisionBridge2d, CollisionBridge3d, CollisionDebugConfig,
    CollisionDebugPlugin, CollisionEvent2d, CollisionEvent3d, CollisionPlugin, ConsolePlugin,
    DebugDraw, DebugDrawPlugin, IsolationLayer, SceneId, SceneMember, ScenePlugin,
    SceneTypeRegistry, ScheduleLabel, TimePlugin, Transform, save_world_to_ron,
    spawn_scene_from_ron,
};

fn spawn_2d(world: &mut World, tf: Transform, col: Collider2d) -> Entity {
    let e = world.spawn();
    world.add_component(e, tf).unwrap();
    world.add_component(e, col).unwrap();
    e
}

fn spawn_3d(world: &mut World, tf: Transform, col: Collider3d) -> Entity {
    let e = world.spawn();
    world.add_component(e, tf).unwrap();
    world.add_component(e, col).unwrap();
    e
}

const FIXED_DT: Duration = Duration::from_micros(16_667);

#[test]
fn ecs_fixed_update_sensors_destroy_exit_and_isolation() {
    let recorded: Arc<Mutex<Vec<CollisionEvent2d>>> = Arc::new(Mutex::new(Vec::new()));
    let rec_clone = Arc::clone(&recorded);

    let mut app = App::new();
    app.add_plugins((TimePlugin::default(), CollisionPlugin))
        .add_systems(ScheduleLabel::Update, move |mut reader: EventReader<CollisionEvent2d>| {
            let mut log = rec_clone.lock().unwrap();
            for &ev in reader.read() {
                log.push(ev);
            }
        });
    let mut built = app.build().expect("app build");
    built.run_startup().unwrap();

    // Spawn 2D sensor at origin and kinematic player overlapping it.
    let sensor_2d = spawn_2d(
        built.world_mut(),
        Transform::from_xyz(0.0, 0.0, 0.0),
        Collider2d::sensor(Shape2d::circle(2.0)),
    );
    let player_2d = spawn_2d(
        built.world_mut(),
        Transform::from_xyz(0.5, 0.0, 0.0),
        Collider2d::kinematic(Shape2d::circle(0.5)),
    );
    // Spawn another collider in IsolationLayer(1) at the exact same spot -> must NEVER trigger!
    let isolated_2d = spawn_2d(
        built.world_mut(),
        Transform::from_xyz(0.0, 0.0, 0.0),
        Collider2d::kinematic(Shape2d::circle(0.5)),
    );
    built
        .world_mut()
        .add_component(isolated_2d, SceneMember::new(SceneId::new(1, 1), IsolationLayer(1)))
        .unwrap();

    // Tick 1: TriggerEnter for (sensor_2d, player_2d) only.
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let mut log = recorded.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert!(matches!(
            log[0],
            CollisionEvent2d::TriggerEnter { sensor, other, .. }
                if sensor == sensor_2d && other == player_2d
        ));
        log.clear();
    }

    // Tick 2: Still overlapping -> TriggerStay.
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let mut log = recorded.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert!(matches!(
            log[0],
            CollisionEvent2d::TriggerStay { sensor, other, .. }
                if sensor == sensor_2d && other == player_2d
        ));
        log.clear();
    }

    // Tick 3: Despawn player_2d while inside sensor -> TriggerExit { reason: Destroyed }!
    built.world_mut().destroy(player_2d);
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let mut log = recorded.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert!(matches!(
            log[0],
            CollisionEvent2d::TriggerExit {
                sensor,
                other,
                reason: TriggerExitReason::Destroyed,
                ..
            } if sensor == sensor_2d && other == player_2d
        ));
        log.clear();
    }
}

#[test]
fn ecs_3d_raycast_and_sensor_separation() {
    let recorded: Arc<Mutex<Vec<CollisionEvent3d>>> = Arc::new(Mutex::new(Vec::new()));
    let rec_clone = Arc::clone(&recorded);

    let mut app = App::new();
    app.add_plugins((TimePlugin::default(), CollisionPlugin))
        .add_systems(ScheduleLabel::Update, move |mut reader: EventReader<CollisionEvent3d>| {
            let mut log = rec_clone.lock().unwrap();
            for &ev in reader.read() {
                log.push(ev);
            }
        });
    let mut built = app.build().expect("app build");
    built.run_startup().unwrap();

    let wall = spawn_3d(
        built.world_mut(),
        Transform::from_xyz(5.0, 0.0, 0.0),
        Collider3d::new(Shape3d::box_half_extents(Vec3::new(0.5, 2.0, 2.0))),
    );
    let sensor = spawn_3d(
        built.world_mut(),
        Transform::from_xyz(0.0, 0.0, 0.0),
        Collider3d::sensor(Shape3d::sphere(1.5)),
    );
    let mover = spawn_3d(
        built.world_mut(),
        Transform::from_xyz(0.0, 0.0, 0.0),
        Collider3d::kinematic(Shape3d::sphere(0.5)),
    );

    built.update_with_delta(FIXED_DT).unwrap();
    recorded.lock().unwrap().clear();

    // Raycast against wall through CollisionBridge3d.
    {
        let b3 = built.world().resource::<CollisionBridge3d>().unwrap();
        let ray = Ray3d::new(Vec3::ZERO, Vec3::X).unwrap();
        let hit = b3
            .world
            .raycast(
                ray,
                20.0,
                QueryFilter::SOLID_ALL.excluding_owner(replicant::collision::entity_owner_id(mover)),
            )
            .expect("should hit wall");
        assert_eq!(b3.entity_for_handle(hit.collider), Some(wall));
        assert!((hit.distance - 4.5).abs() < 1e-4);
    }

    // Move mover outside sensor -> TriggerExit { reason: Separated }.
    built
        .world_mut()
        .get_mut::<Transform>(mover)
        .unwrap()
        .translation = Vec3::new(10.0, 0.0, 0.0);
    built.update_with_delta(FIXED_DT).unwrap();

    let log = recorded.lock().unwrap();
    assert_eq!(log.len(), 1);
    assert!(matches!(
        log[0],
        CollisionEvent3d::TriggerExit {
            sensor: s,
            other: o,
            reason: TriggerExitReason::Separated,
            ..
        } if s == sensor && o == mover
    ));
}

#[test]
fn ron_scene_round_trip_for_colliders_2d_and_3d() {
    let mut app = App::new();
    app.add_plugins((TimePlugin::default(), ScenePlugin, CollisionPlugin));
    let mut built = app.build().expect("app build");

    let c2 = Collider2d::new(Shape2d::box_half_extents(Vec2::new(3.0, 0.5)))
        .with_mobility(ColliderMobility::Static)
        .with_role(ColliderRole::Solid)
        .with_filter(CollisionFilter::new(0b0010, 0b0001).with_group(-2))
        .with_one_way(OneWayPolicy2d::UP)
        .with_surface_tag(7);

    let c3 = Collider3d::kinematic(Shape3d::capsule(1.0, 0.4)).with_surface_tag(12);

    spawn_2d(built.world_mut(), Transform::from_xyz(1.0, 2.0, 0.0), c2);
    spawn_3d(built.world_mut(), Transform::from_xyz(0.0, 3.0, -2.0), c3);

    let reg = built
        .world()
        .resource::<SceneTypeRegistry>()
        .unwrap()
        .clone();
    let ron_str = save_world_to_ron(built.world(), &reg, &Default::default()).expect("save ron");

    let mut target_app = App::new();
    target_app.add_plugins((TimePlugin::default(), ScenePlugin, CollisionPlugin));
    let mut target = target_app.build().expect("target build");
    target.run_startup().unwrap();

    let spawned = spawn_scene_from_ron(
        target.world_mut(),
        &reg,
        &ron_str,
        &Default::default(),
    )
    .expect("load ron");
    assert_eq!(spawned.roots.len(), 2);

    // Sync loaded world and verify raycast hits the deserialized 2D platform.
    target.update_with_delta(FIXED_DT).unwrap();
    let b2 = target.world().resource::<CollisionBridge2d>().unwrap();
    let hit = b2
        .world
        .raycast(
            Ray2d::new(Vec2::new(1.0, 5.0), -Vec2::Y).unwrap(),
            10.0,
            QueryFilter::SOLID_ALL,
        )
        .expect("deserialized 2D collider should be queryable");
    assert_eq!(hit.surface_tag, 7);
    assert!((hit.distance - 2.5).abs() < 1e-4);
}

#[test]
fn collision_debug_plugin_cvar_and_draw_submission() {
    let observed_segments = Arc::new(Mutex::new(0usize));
    let obs_clone = Arc::clone(&observed_segments);

    let mut app = App::new();
    app.add_plugins((
        TimePlugin::default(),
        ScenePlugin,
        ConsolePlugin::default(),
        DebugDrawPlugin::default(),
        CollisionPlugin,
        CollisionDebugPlugin::enabled(),
    ))
    .add_systems(
        ScheduleLabel::PostUpdate,
        replicant::IntoSystemConfigs::after(
            move |dd: cerberus::scheduler::Res<DebugDraw>| {
                *obs_clone.lock().unwrap() = dd.segment_count();
            },
            replicant::PostUpdateSet::BoundsAndSpatial,
        ),
    );
    let mut built = app.build().expect("app build");
    built.run_startup().unwrap();

    spawn_2d(
        built.world_mut(),
        Transform::from_xyz(0.0, 0.0, 0.0),
        Collider2d::new(Shape2d::circle(1.0)),
    );
    spawn_3d(
        built.world_mut(),
        Transform::from_xyz(2.0, 0.0, 0.0),
        Collider3d::new(Shape3d::box_half_extents(Vec3::ONE)),
    );

    assert!(built.world().resource::<CollisionDebugConfig>().unwrap().enabled);

    built.update_with_delta(FIXED_DT).unwrap();

    assert!(
        *observed_segments.lock().unwrap() > 0,
        "CollisionDebugPlugin should submit wireframe segments to DebugDraw"
    );
}

#[test]
fn collider_shape_and_local_pose_edits_sync_live_in_play_mode() {
    let mut app = App::new();
    app.add_plugins((TimePlugin::default(), ScenePlugin, CollisionPlugin));
    let mut built = app.build().expect("app build");
    built.run_startup().unwrap();

    let e2 = spawn_2d(
        built.world_mut(),
        Transform::from_xyz(0.0, 0.0, 0.0),
        Collider2d::new(Shape2d::box_half_extents(Vec2::splat(0.5))),
    );
    let e3 = spawn_3d(
        built.world_mut(),
        Transform::from_xyz(0.0, 0.0, 0.0),
        Collider3d::new(Shape3d::box_half_extents(Vec3::splat(0.5))),
    );

    built.update_with_delta(FIXED_DT).unwrap();

    // Initially a point at x=1.5 is outside both unit boxes.
    {
        let b2 = built.world().resource::<CollisionBridge2d>().unwrap();
        assert!(
            b2.world
                .raycast(
                    Ray2d::new(Vec2::new(1.5, 5.0), -Vec2::Y).unwrap(),
                    10.0,
                    QueryFilter::SOLID_ALL,
                )
                .is_none()
        );
        let b3 = built.world().resource::<CollisionBridge3d>().unwrap();
        assert!(
            b3.world
                .raycast(
                    replicant_collision::Ray3d::new(Vec3::new(1.5, 5.0, 0.0), -Vec3::Y).unwrap(),
                    10.0,
                    QueryFilter::SOLID_ALL,
                )
                .is_none()
        );
    }

    // Resize both colliders in place (as the Inspector does during Play mode).
    built.world_mut().get_mut::<Collider2d>(e2).unwrap().shape =
        replicant_collision::ShapeSource2d::Inline(Shape2d::box_half_extents(Vec2::new(2.0, 1.0)));
    built.world_mut().get_mut::<Collider3d>(e3).unwrap().shape =
        replicant_collision::ShapeSource3d::Inline(Shape3d::box_half_extents(Vec3::new(2.0, 1.0, 1.0)));

    built.update_with_delta(FIXED_DT).unwrap();

    // After the next FixedUpdate sync, raycasts at x=1.5 must hit the resized colliders.
    {
        let b2 = built.world().resource::<CollisionBridge2d>().unwrap();
        let hit2 = b2
            .world
            .raycast(
                Ray2d::new(Vec2::new(1.5, 5.0), -Vec2::Y).unwrap(),
                10.0,
                QueryFilter::SOLID_ALL,
            )
            .expect("resized 2D collider should be hit");
        assert!((hit2.distance - 4.0).abs() < 1e-4);

        let b3 = built.world().resource::<CollisionBridge3d>().unwrap();
        let hit3 = b3
            .world
            .raycast(
                replicant_collision::Ray3d::new(Vec3::new(1.5, 5.0, 0.0), -Vec3::Y).unwrap(),
                10.0,
                QueryFilter::SOLID_ALL,
            )
            .expect("resized 3D collider should be hit");
        assert!((hit3.distance - 4.0).abs() < 1e-4);
    }
}

#[test]
fn ecs_half_space_2d_sensor_lifecycle_teleport_and_exit_reasons() {
    let recorded: Arc<Mutex<Vec<CollisionEvent2d>>> = Arc::new(Mutex::new(Vec::new()));
    let rec_clone = Arc::clone(&recorded);

    let mut app = App::new();
    app.add_plugins((TimePlugin::default(), CollisionPlugin))
        .add_systems(
            ScheduleLabel::Update,
            move |mut reader: EventReader<CollisionEvent2d>| {
                let mut log = rec_clone.lock().unwrap();
                for &ev in reader.read() {
                    log.push(ev);
                }
            },
        );
    let mut built = app.build().expect("app build");
    built.run_startup().unwrap();

    // Kill plane below y = -100 (normal = +Y)
    let kill_plane = spawn_2d(
        built.world_mut(),
        Transform::from_xyz(0.0, -100.0, 0.0),
        Collider2d::sensor(Shape2d::half_space(Vec2::Y).unwrap()),
    );
    let player = spawn_2d(
        built.world_mut(),
        Transform::from_xyz(5000.0, 0.0, 0.0),
        Collider2d::kinematic(Shape2d::circle(1.0)),
    );

    // Tick 1: outside -> no event
    built.update_with_delta(FIXED_DT).unwrap();
    assert!(recorded.lock().unwrap().is_empty());

    // Tick 2: large teleport deep into active region -> TriggerEnter (no tunneling!)
    built
        .world_mut()
        .get_mut::<Transform>(player)
        .unwrap()
        .translation = Vec3::new(5000.0, -5000.0, 0.0);
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let mut log = recorded.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert!(matches!(
            log[0],
            CollisionEvent2d::TriggerEnter { sensor, other, .. }
                if sensor == kill_plane && other == player
        ));
        log.clear();
    }

    // Tick 3: remains inside -> TriggerStay
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let mut log = recorded.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert!(matches!(
            log[0],
            CollisionEvent2d::TriggerStay { sensor, other, .. }
                if sensor == kill_plane && other == player
        ));
        log.clear();
    }

    // Tick 4: leaves active region -> TriggerExit(Separated)
    built
        .world_mut()
        .get_mut::<Transform>(player)
        .unwrap()
        .translation = Vec3::new(5000.0, 10.0, 0.0);
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let mut log = recorded.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert!(matches!(
            log[0],
            CollisionEvent2d::TriggerExit {
                sensor,
                other,
                reason: TriggerExitReason::Separated,
                ..
            } if sensor == kill_plane && other == player
        ));
        log.clear();
    }

    // Tick 5: re-enter -> TriggerEnter
    built
        .world_mut()
        .get_mut::<Transform>(player)
        .unwrap()
        .translation = Vec3::new(0.0, -150.0, 0.0);
    built.update_with_delta(FIXED_DT).unwrap();
    recorded.lock().unwrap().clear();

    // Tick 6: flip normal to -Y (active region becomes y >= -100) -> TriggerExit(Separated)
    built.world_mut().get_mut::<Collider2d>(kill_plane).unwrap().shape =
        replicant_collision::ShapeSource2d::Inline(Shape2d::half_space(Vec2::NEG_Y).unwrap());
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let mut log = recorded.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert!(matches!(
            log[0],
            CollisionEvent2d::TriggerExit {
                reason: TriggerExitReason::Separated,
                ..
            }
        ));
        log.clear();
    }

    // Tick 7: move into new active region (y = 0 >= -100) -> TriggerEnter
    built
        .world_mut()
        .get_mut::<Transform>(player)
        .unwrap()
        .translation = Vec3::new(0.0, 0.0, 0.0);
    built.update_with_delta(FIXED_DT).unwrap();
    recorded.lock().unwrap().clear();

    // Tick 8: disable sensor -> TriggerExit(Disabled)
    built
        .world_mut()
        .get_mut::<Collider2d>(kill_plane)
        .unwrap()
        .enabled = false;
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let mut log = recorded.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert!(matches!(
            log[0],
            CollisionEvent2d::TriggerExit {
                reason: TriggerExitReason::Disabled,
                ..
            }
        ));
        log.clear();
    }

    // Tick 9: re-enable -> TriggerEnter
    built
        .world_mut()
        .get_mut::<Collider2d>(kill_plane)
        .unwrap()
        .enabled = true;
    built.update_with_delta(FIXED_DT).unwrap();
    recorded.lock().unwrap().clear();

    // Tick 10: filter mismatch (mask = 0) -> TriggerExit(FilterChanged)
    built
        .world_mut()
        .get_mut::<Collider2d>(kill_plane)
        .unwrap()
        .filter = CollisionFilter::new(0b0001, 0);
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let mut log = recorded.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert!(matches!(
            log[0],
            CollisionEvent2d::TriggerExit {
                reason: TriggerExitReason::FilterChanged,
                ..
            }
        ));
        log.clear();
    }

    // Tick 11: restore filter -> TriggerEnter
    built
        .world_mut()
        .get_mut::<Collider2d>(kill_plane)
        .unwrap()
        .filter = CollisionFilter::ALL;
    built.update_with_delta(FIXED_DT).unwrap();
    recorded.lock().unwrap().clear();

    // Tick 12: isolation change -> TriggerExit(IsolationChanged)
    built
        .world_mut()
        .add_component(player, SceneMember::new(SceneId::new(1, 1), IsolationLayer(2)))
        .unwrap();
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let mut log = recorded.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert!(matches!(
            log[0],
            CollisionEvent2d::TriggerExit {
                reason: TriggerExitReason::IsolationChanged,
                ..
            }
        ));
        log.clear();
    }

    // Tick 13: match isolation -> TriggerEnter, then destroy -> TriggerExit(Destroyed)
    built
        .world_mut()
        .add_component(
            kill_plane,
            SceneMember::new(SceneId::new(1, 1), IsolationLayer(2)),
        )
        .unwrap();
    built.update_with_delta(FIXED_DT).unwrap();
    recorded.lock().unwrap().clear();

    built.world_mut().destroy(player);
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let mut log = recorded.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert!(matches!(
            log[0],
            CollisionEvent2d::TriggerExit {
                reason: TriggerExitReason::Destroyed,
                ..
            }
        ));
        log.clear();
    }
}

#[test]
fn ecs_half_space_3d_moving_and_rotating_sensor_same_tick() {
    let recorded: Arc<Mutex<Vec<CollisionEvent3d>>> = Arc::new(Mutex::new(Vec::new()));
    let rec_clone = Arc::clone(&recorded);

    let mut app = App::new();
    app.add_plugins((TimePlugin::default(), CollisionPlugin))
        .add_systems(
            ScheduleLabel::Update,
            move |mut reader: EventReader<CollisionEvent3d>| {
                let mut log = rec_clone.lock().unwrap();
                for &ev in reader.read() {
                    log.push(ev);
                }
            },
        );
    let mut built = app.build().expect("app build");
    built.run_startup().unwrap();

    let plane = spawn_3d(
        built.world_mut(),
        Transform::from_xyz(0.0, -10.0, 0.0),
        Collider3d::sensor(Shape3d::half_space(Vec3::Y).unwrap())
            .with_mobility(ColliderMobility::Kinematic),
    );
    let player = spawn_3d(
        built.world_mut(),
        Transform::from_xyz(200.0, 0.0, -300.0),
        Collider3d::kinematic(Shape3d::sphere(0.5)),
    );

    // Tick 1: outside -> no event
    built.update_with_delta(FIXED_DT).unwrap();
    assert!(recorded.lock().unwrap().is_empty());

    // Tick 2: move half-space up to y = 5 -> TriggerEnter in same tick
    built
        .world_mut()
        .get_mut::<Transform>(plane)
        .unwrap()
        .translation = Vec3::new(0.0, 5.0, 0.0);
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let mut log = recorded.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert!(matches!(
            log[0],
            CollisionEvent3d::TriggerEnter { sensor, other, .. }
                if sensor == plane && other == player
        ));
        log.clear();
    }

    // Tick 3: rotate half-space 180 deg around X -> normal becomes -Y (active y >= 5) -> TriggerExit(Separated)
    built
        .world_mut()
        .get_mut::<Transform>(plane)
        .unwrap()
        .rotation = glam::Quat::from_rotation_x(std::f32::consts::PI);
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let mut log = recorded.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert!(matches!(
            log[0],
            CollisionEvent3d::TriggerExit {
                sensor,
                other,
                reason: TriggerExitReason::Separated,
                ..
            } if sensor == plane && other == player
        ));
        log.clear();
    }
}

#[test]
fn ron_scene_round_trip_for_half_space_colliders_2d_and_3d() {
    let mut app = App::new();
    app.add_plugins((TimePlugin::default(), ScenePlugin, CollisionPlugin));
    let mut built = app.build().expect("app build");

    let hs2 = Shape2d::half_space(Vec2::new(0.6, 0.8)).unwrap();
    let hs3 = Shape3d::half_space(Vec3::new(0.0, 1.0, 0.0)).unwrap();

    spawn_2d(
        built.world_mut(),
        Transform::from_xyz(0.0, -100.0, 0.0),
        Collider2d::sensor(hs2.clone()),
    );
    spawn_3d(
        built.world_mut(),
        Transform::from_xyz(0.0, -50.0, 0.0),
        Collider3d::sensor(hs3.clone()),
    );

    let reg = built
        .world()
        .resource::<SceneTypeRegistry>()
        .unwrap()
        .clone();
    let ron_str = save_world_to_ron(built.world(), &reg, &Default::default())
        .expect("serialize half-space scene");

    let mut target = World::new();
    let loaded = spawn_scene_from_ron(&mut target, &reg, &ron_str, &Default::default())
        .expect("deserialize half-space scene");
    assert_eq!(loaded.roots.len(), 2);

    let mut found_2d = false;
    let mut found_3d = false;
    for &e in &loaded.roots {
        if let Some(c2_loaded) = target.get::<Collider2d>(e) {
            assert_eq!(c2_loaded.shape, replicant_collision::ShapeSource2d::Inline(hs2.clone()));
            assert_eq!(c2_loaded.role, ColliderRole::Sensor);
            found_2d = true;
        }
        if let Some(c3_loaded) = target.get::<Collider3d>(e) {
            assert_eq!(c3_loaded.shape, replicant_collision::ShapeSource3d::Inline(hs3.clone()));
            assert_eq!(c3_loaded.role, ColliderRole::Sensor);
            found_3d = true;
        }
    }
    assert!(found_2d && found_3d);
}

#[test]
fn half_space_debug_draw_is_finite_with_rotated_2d_and_3d_cameras() {
    let observed_count = Arc::new(Mutex::new(0usize));
    let obs = Arc::clone(&observed_count);

    let mut app = App::new();
    app.add_plugins((
        TimePlugin::default(),
        ScenePlugin,
        ConsolePlugin::default(),
        DebugDrawPlugin::default(),
        CollisionPlugin,
        CollisionDebugPlugin::enabled(),
    ))
    .add_systems(
        ScheduleLabel::PostUpdate,
        replicant::IntoSystemConfigs::after(
            move |dd: cerberus::scheduler::Res<DebugDraw>| {
                *obs.lock().unwrap() = dd.segment_count();
            },
            replicant::PostUpdateSet::BoundsAndSpatial,
        ),
    );
    let mut built = app.build().expect("app build");
    built.run_startup().unwrap();

    // Active rotated 2D camera
    let cam2 = built.world_mut().spawn();
    let mut c2 = replicant::Camera2d::default();
    c2.viewport_physical = (1280, 720);
    built.world_mut().add_component(cam2, c2).unwrap();
    let cam2_tf = Transform::from_xyz(0.0, 0.0, 0.0)
        .with_rotation(glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_6));
    built.world_mut().add_component(cam2, cam2_tf).unwrap();
    built
        .world_mut()
        .add_component(cam2, replicant::GlobalTransform::from(cam2_tf))
        .unwrap();

    // Active 3D camera
    let cam3 = built.world_mut().spawn();
    built
        .world_mut()
        .add_component(cam3, replicant::Camera::default())
        .unwrap();
    let cam3_tf = Transform::from_xyz(25.0, 10.0, -15.0);
    built.world_mut().add_component(cam3, cam3_tf).unwrap();
    built
        .world_mut()
        .add_component(cam3, replicant::GlobalTransform::from(cam3_tf))
        .unwrap();

    // 2D and 3D HalfSpace sensors
    let hs2 = spawn_2d(
        built.world_mut(),
        Transform::from_xyz(0.0, 0.0, 0.0),
        Collider2d::sensor(Shape2d::half_space(Vec2::Y).unwrap()),
    );
    spawn_3d(
        built.world_mut(),
        Transform::from_xyz(0.0, 0.0, 0.0),
        Collider3d::sensor(Shape3d::half_space(Vec3::Y).unwrap()),
    );

    built.update_with_delta(FIXED_DT).unwrap();
    let total_with_both = *observed_count.lock().unwrap();
    assert!(
        total_with_both > 30,
        "expected finite 2D clipped line+ticks and 3D camera-centered plane grid, got {total_with_both} segments"
    );

    // Move 2D half-space far outside the 2D camera viewport -> fewer segments (2D clipped away cleanly)
    built
        .world_mut()
        .get_mut::<Transform>(hs2)
        .unwrap()
        .translation = Vec3::new(0.0, -100_000.0, 0.0);
    built.update_with_delta(FIXED_DT).unwrap();
    let total_3d_only = *observed_count.lock().unwrap();
    assert!(total_3d_only > 20, "3D half-space grid should still render");
    assert!(
        total_3d_only < total_with_both,
        "off-screen 2D half-space should be clipped away ({total_3d_only} vs {total_with_both})"
    );
}

#[test]
fn parented_collider_2d_and_3d_follow_parent_in_collision_world() {
    let mut app = App::new();
    app.add_plugins((TimePlugin::default(), ScenePlugin, CollisionPlugin));
    let mut built = app.build().expect("app build");
    built.run_startup().unwrap();

    let parent = replicant::spawn_spatial(built.world_mut(), Transform::from_xyz(10.0, 5.0, 0.0));
    let child = replicant::spawn_spatial(built.world_mut(), Transform::from_xyz(2.0, 0.0, 0.0));
    built
        .world_mut()
        .add_component(child, Collider2d::new(Shape2d::box_half_extents(Vec2::splat(0.5))))
        .unwrap();
    built
        .world_mut()
        .add_component(child, Collider3d::new(Shape3d::box_half_extents(Vec3::splat(0.5))))
        .unwrap();
    replicant::set_parent(built.world_mut(), child, parent).unwrap();

    // First fixed tick: child collider must already be at parent + child_local = (12, 5, 0).
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let b2 = built.world().resource::<CollisionBridge2d>().unwrap();
        let h2 = b2.primary_handle(child).expect("2D handle registered");
        let pose2 = b2.world.get(h2).unwrap().world_pose;
        assert!(
            (pose2.translation - Vec2::new(12.0, 5.0)).length() < 1e-4,
            "expected 2D child world translation (12, 5), got {:?}",
            pose2.translation
        );
        // Raycast at world (12, 5) hits; raycast at local (2, 0) misses.
        let hit_world = b2.world.raycast(
            Ray2d::new(Vec2::new(12.0, 10.0), Vec2::NEG_Y).unwrap(),
            20.0,
            QueryFilter::ALL,
        );
        assert_eq!(hit_world.and_then(|h| b2.entity_for_handle(h.collider)), Some(child));
        let miss_local = b2.world.raycast(
            Ray2d::new(Vec2::new(2.0, 10.0), Vec2::NEG_Y).unwrap(),
            20.0,
            QueryFilter::ALL,
        );
        assert!(miss_local.is_none(), "collider must not remain at local (2, 0)");

        let b3 = built.world().resource::<CollisionBridge3d>().unwrap();
        let h3 = b3.primary_handle(child).expect("3D handle registered");
        let pose3 = b3.world.get(h3).unwrap().world_pose;
        assert!(
            (pose3.translation - Vec3::new(12.0, 5.0, 0.0)).length() < 1e-4,
            "expected 3D child world translation (12, 5, 0), got {:?}",
            pose3.translation
        );
        let hit3 = b3.world.raycast(
            Ray3d::new(Vec3::new(12.0, 10.0, 0.0), Vec3::NEG_Y).unwrap(),
            20.0,
            QueryFilter::ALL,
        );
        assert_eq!(hit3.and_then(|h| b3.entity_for_handle(h.collider)), Some(child));
    }

    // Move and rotate parent +90 deg around Z -> child local (2, 0, 0) becomes world (20, -1, 0).
    {
        let ptf = built.world_mut().get_mut::<Transform>(parent).unwrap();
        ptf.translation = Vec3::new(20.0, -3.0, 0.0);
        ptf.rotation = glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
    }
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let b2 = built.world().resource::<CollisionBridge2d>().unwrap();
        let h2 = b2.primary_handle(child).unwrap();
        let pose2 = b2.world.get(h2).unwrap().world_pose;
        assert!(
            (pose2.translation - Vec2::new(20.0, -1.0)).length() < 1e-4,
            "expected rotated 2D child at (20, -1), got {:?}",
            pose2.translation
        );
        assert!(
            (pose2.rotation - std::f32::consts::FRAC_PI_2).abs() < 1e-4,
            "expected 2D child rotation FRAC_PI_2, got {}",
            pose2.rotation
        );

        let b3 = built.world().resource::<CollisionBridge3d>().unwrap();
        let h3 = b3.primary_handle(child).unwrap();
        let pose3 = b3.world.get(h3).unwrap().world_pose;
        assert!(
            (pose3.translation - Vec3::new(20.0, -1.0, 0.0)).length() < 1e-4,
            "expected rotated 3D child at (20, -1, 0), got {:?}",
            pose3.translation
        );
    }

    // Unparent child -> returns to its local transform (2, 0, 0) with 0 rotation.
    assert!(replicant::remove_parent(built.world_mut(), child));
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let b2 = built.world().resource::<CollisionBridge2d>().unwrap();
        let h2 = b2.primary_handle(child).unwrap();
        let pose2 = b2.world.get(h2).unwrap().world_pose;
        assert!(
            (pose2.translation - Vec2::new(2.0, 0.0)).length() < 1e-4,
            "expected unparented 2D child at (2, 0), got {:?}",
            pose2.translation
        );
        assert!(pose2.rotation.abs() < 1e-4);
    }
}

#[test]
fn parented_collider_2d_debug_draw_follows_parent_when_paused() {
    let observed_count: Arc<Mutex<usize>> = Arc::new(Mutex::new(0));
    let obs = Arc::clone(&observed_count);

    let mut app = App::new();
    app.add_plugins((
        TimePlugin::default(),
        ScenePlugin,
        ConsolePlugin::default(),
        DebugDrawPlugin::default(),
        CollisionPlugin,
        CollisionDebugPlugin::enabled(),
    ))
    .add_systems(
        ScheduleLabel::PostUpdate,
        replicant::IntoSystemConfigs::after(
            move |dd: cerberus::scheduler::Res<DebugDraw>| {
                *obs.lock().unwrap() = dd.segment_count();
            },
            replicant::PostUpdateSet::BoundsAndSpatial,
        ),
    );
    let mut built = app.build().expect("app build");
    built.run_startup().unwrap();

    // Pause Time to simulate Editor Edit mode (FixedUpdate does not run; only PostUpdate does).
    built
        .world_mut()
        .resource_mut::<replicant::Time>()
        .unwrap()
        .pause();

    let cam = replicant::spawn_spatial(built.world_mut(), Transform::IDENTITY);
    let mut c2 = replicant::Camera2d::default();
    c2.viewport_physical = (1280, 720);
    built.world_mut().add_component(cam, c2).unwrap();

    let parent = replicant::spawn_spatial(built.world_mut(), Transform::IDENTITY);
    let child = replicant::spawn_spatial(built.world_mut(), Transform::IDENTITY);
    built
        .world_mut()
        .add_component(child, Collider2d::sensor(Shape2d::half_space(Vec2::Y).unwrap()))
        .unwrap();
    replicant::set_parent(built.world_mut(), child, parent).unwrap();

    // Parent at origin -> child half-space is visible inside camera viewport.
    built.update_with_delta(FIXED_DT).unwrap();
    assert!(
        *observed_count.lock().unwrap() > 0,
        "child collider should render when parent is at origin"
    );

    // Move parent far off-screen while child local Transform stays at (0, 0, 0).
    built
        .world_mut()
        .get_mut::<Transform>(parent)
        .unwrap()
        .translation = Vec3::new(0.0, -100_000.0, 0.0);
    built.update_with_delta(FIXED_DT).unwrap();
    assert_eq!(
        *observed_count.lock().unwrap(),
        0,
        "child collider wireframe must follow parent off-screen instead of staying at local (0, 0)"
    );

    // Move parent back to origin -> child collider wireframe reappears.
    built
        .world_mut()
        .get_mut::<Transform>(parent)
        .unwrap()
        .translation = Vec3::ZERO;
    built.update_with_delta(FIXED_DT).unwrap();
    assert!(
        *observed_count.lock().unwrap() > 0,
        "child collider wireframe should reappear when parent returns to origin"
    );
}

#[test]
fn collider_2d_match_sprite_follows_sprite_resize_and_scale() {
    let mut app = App::new();
    app.add_plugins((TimePlugin::default(), CollisionPlugin));
    let mut built = app.build().expect("app build");
    built.run_startup().unwrap();

    let follow = built.world_mut().spawn();
    built
        .world_mut()
        .add_component(follow, Transform::from_xyz(0.0, 0.0, 0.0))
        .unwrap();
    built
        .world_mut()
        .add_component(
            follow,
            replicant::Sprite::solid(Vec2::new(2.0, 4.0), replicant::Color::WHITE)
                .with_anchor(Vec2::new(0.5, 0.0)),
        )
        .unwrap();
    built
        .world_mut()
        .add_component(
            follow,
            Collider2d::new(Shape2d::box_half_extents(Vec2::splat(0.5))).with_match_sprite(true),
        )
        .unwrap();

    let manual = built.world_mut().spawn();
    built
        .world_mut()
        .add_component(manual, Transform::from_xyz(10.0, 0.0, 0.0))
        .unwrap();
    built
        .world_mut()
        .add_component(
            manual,
            replicant::Sprite::solid(Vec2::new(2.0, 4.0), replicant::Color::WHITE),
        )
        .unwrap();
    built
        .world_mut()
        .add_component(
            manual,
            Collider2d::new(Shape2d::box_half_extents(Vec2::splat(0.5))),
        )
        .unwrap();

    // Tick 1: initial sync matches sprite size & bottom-center anchor.
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let bridge = built.world().resource::<CollisionBridge2d>().unwrap();
        let fh = bridge.primary_handle(follow).unwrap();
        let frec = bridge.world.get(fh).unwrap();
        assert_eq!(
            bridge.world.shapes().get(frec.shape_id),
            Some(&Shape2d::box_half_extents(Vec2::new(1.0, 2.0)))
        );
        assert!((frec.local_pose.translation - Vec2::new(0.0, 2.0)).length() < 1e-5);

        let mh = bridge.primary_handle(manual).unwrap();
        let mrec = bridge.world.get(mh).unwrap();
        assert_eq!(
            bridge.world.shapes().get(mrec.shape_id),
            Some(&Shape2d::box_half_extents(Vec2::splat(0.5)))
        );
    }

    // Resize sprite & apply Transform::scale (like GizmoTool::Size + GizmoTool::Scale).
    built
        .world_mut()
        .get_mut::<replicant::Sprite>(follow)
        .unwrap()
        .custom_size = Some(Vec2::new(6.0, 2.0));
    built
        .world_mut()
        .get_mut::<Transform>(follow)
        .unwrap()
        .scale = Vec3::new(1.0, 1.5, 1.0);
    built
        .world_mut()
        .get_mut::<replicant::Sprite>(manual)
        .unwrap()
        .custom_size = Some(Vec2::new(8.0, 8.0));

    // Tick 2: follow collider updates; manual collider stays untouched.
    built.update_with_delta(FIXED_DT).unwrap();
    {
        let bridge = built.world().resource::<CollisionBridge2d>().unwrap();
        let fh = bridge.primary_handle(follow).unwrap();
        let frec = bridge.world.get(fh).unwrap();
        assert_eq!(
            bridge.world.shapes().get(frec.shape_id),
            Some(&Shape2d::box_half_extents(Vec2::new(3.0, 1.5)))
        );
        assert!((frec.local_pose.translation - Vec2::new(0.0, 1.5)).length() < 1e-5);

        let mh = bridge.primary_handle(manual).unwrap();
        let mrec = bridge.world.get(mh).unwrap();
        assert_eq!(
            bridge.world.shapes().get(mrec.shape_id),
            Some(&Shape2d::box_half_extents(Vec2::splat(0.5)))
        );
    }
}
