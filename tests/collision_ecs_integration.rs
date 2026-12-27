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
