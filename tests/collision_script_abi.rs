use std::f32::consts::FRAC_PI_4;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use glam::{Quat, Vec2, Vec3};
use replicant::collision_core::{Shape2d, Shape3d};
use replicant::script_sdk::{
    COLLISION_EVENT_2D_ENTER, COLLISION_EVENT_2D_EXIT, COLLISION_EVENT_3D_ENTER,
    COLLISION_EVENT_3D_EXIT, ScriptMoveAndSlide2d, ScriptMoveAndSlide3d, ScriptQueryFilter,
    ScriptShape2d, ScriptShape3d, ScriptTriggerEvent, ScriptTriggerExitReason, ScriptWorld,
    from_script_value,
};
use replicant::scripting::{ScriptHost, StaticRuntime};
use replicant::{
    App, Camera2d, Collider2d, Collider3d, CollisionBridge2d, CollisionDebugPlugin,
    CollisionPlugin, DebugDraw, DebugDrawPlugin, GlobalTransform, IsolationLayer, SceneId,
    SceneMember, ScenePlugin, ScriptData, ScriptPlugin, Time, TimePlugin, Transform, ViewportScale,
};

const FIXED_DT: Duration = Duration::from_micros(16_667);

#[test]
fn static_script_queries_move_and_slide_and_receives_sensor_events() {
    let ray2_hit_tag = Arc::new(Mutex::new(None::<u16>));
    let ray3_hit_dist = Arc::new(Mutex::new(None::<f32>));
    let slide3_grounded = Arc::new(Mutex::new(false));
    let slide3_final_y = Arc::new(Mutex::new(0.0f32));
    let received_triggers: Arc<Mutex<Vec<ScriptTriggerEvent>>> = Arc::new(Mutex::new(Vec::new()));

    let r2_clone = Arc::clone(&ray2_hit_tag);
    let r3_clone = Arc::clone(&ray3_hit_dist);
    let sg_clone = Arc::clone(&slide3_grounded);
    let sy_clone = Arc::clone(&slide3_final_y);
    let trig_clone = Arc::clone(&received_triggers);

    let mut app = App::new();
    app.add_plugins((
        TimePlugin::default(),
        ScenePlugin,
        CollisionPlugin,
        ScriptPlugin::default(),
    ));
    let mut built = app.build().expect("app build");
    built.run_startup().unwrap();

    // Register a Static Native AOT script module.
    {
        let host = built.world_mut().resource_mut::<ScriptHost>().unwrap();
        host.add_runtime(Box::new(StaticRuntime::new("collision_test", move |sapp| {
            sapp.add_fixed_system(move |world: &mut ScriptWorld| {
                // 1. 2D Raycast against static 2D platform (surface_tag = 42).
                if let Some(hit) = world.raycast_2d(
                    Vec2::new(0.0, 5.0),
                    -Vec2::Y,
                    20.0,
                    ScriptQueryFilter::SOLID_ALL,
                ) {
                    *r2_clone.lock().unwrap() = Some(hit.surface_tag);
                }

                // 2. 3D Raycast against static 3D floor (top at y = 0.0).
                if let Some(hit) = world.raycast_3d(
                    Vec3::new(0.0, 4.0, 0.0),
                    -Vec3::Y,
                    20.0,
                    ScriptQueryFilter::SOLID_ALL,
                ) {
                    *r3_clone.lock().unwrap() = Some(hit.distance);
                }

                // 3. 3D move_and_slide landing a capsule (bottom at y - 1.0) onto y = 0.0 floor.
                if let Some(res) = world.move_and_slide_3d(ScriptMoveAndSlide3d {
                    shape: ScriptShape3d::Capsule {
                        half_height: 0.5,
                        radius: 0.5,
                    },
                    position: Vec3::new(0.0, 1.5, 0.0),
                    rotation: Quat::IDENTITY,
                    velocity: Vec3::new(0.0, -10.0, 0.0),
                    dt: 0.2,
                    was_grounded: false,
                    step_height: 0.3,
                    floor_snap_distance: 0.1,
                    max_slope_angle_rad: FRAC_PI_4,
                    filter: ScriptQueryFilter::SOLID_ALL,
                }) {
                    *sg_clone.lock().unwrap() = res.ground_state.is_grounded();
                    *sy_clone.lock().unwrap() = res.position.y;
                }

                // 4. Read forwarded 2D sensor TriggerEnter events.
                for raw in world.events(COLLISION_EVENT_2D_ENTER) {
                    if let Ok(ev) = from_script_value::<ScriptTriggerEvent>(raw) {
                        trig_clone.lock().unwrap().push(ev);
                    }
                }
            });
        })));
    }

    // Spawn 2D platform, 3D floor, 2D sensor + overlapping kinematic entity.
    let w = built.world_mut();
    let plat2 = w.spawn();
    w.add_component(plat2, Transform::from_xyz(0.0, 0.0, 0.0)).unwrap();
    w.add_component(
        plat2,
        Collider2d::new(Shape2d::box_half_extents(Vec2::new(5.0, 0.5))).with_surface_tag(42),
    )
    .unwrap();

    let floor3 = w.spawn();
    w.add_component(floor3, Transform::from_xyz(0.0, -1.0, 0.0)).unwrap();
    w.add_component(
        floor3,
        Collider3d::new(Shape3d::box_half_extents(Vec3::new(10.0, 1.0, 10.0))),
    )
    .unwrap();

    let sensor2 = w.spawn();
    w.add_component(sensor2, Transform::from_xyz(10.0, 0.0, 0.0)).unwrap();
    w.add_component(sensor2, Collider2d::sensor(Shape2d::circle(2.0))).unwrap();
    w.add_component(sensor2, ScriptData::default()).unwrap();

    let mover2 = w.spawn();
    w.add_component(mover2, Transform::from_xyz(10.5, 0.0, 0.0)).unwrap();
    w.add_component(mover2, Collider2d::kinematic(Shape2d::circle(0.5))).unwrap();
    w.add_component(mover2, ScriptData::default()).unwrap();

    // Tick 1: PrePhysics syncs colliders -> Simulation runs script (raycasts + move_and_slide)
    //         -> PostSimulation emits TriggerEnter & forwards to ScriptHost.
    built.update_with_delta(FIXED_DT).unwrap();
    assert_eq!(*ray2_hit_tag.lock().unwrap(), Some(42));
    assert!((*ray3_hit_dist.lock().unwrap()).is_some_and(|d| (d - 4.0).abs() < 1e-3));
    assert!(*slide3_grounded.lock().unwrap());
    assert!((*slide3_final_y.lock().unwrap() - 1.01).abs() < 0.05);

    // Tick 2: Script receives the forwarded TriggerEnter event from Tick 1's PostSimulation.
    built.update_with_delta(FIXED_DT).unwrap();
    let triggers = received_triggers.lock().unwrap();
    assert_eq!(triggers.len(), 1);
    assert!(triggers[0].sensor.is_valid());
    assert!(triggers[0].other.is_valid());
    assert!(triggers[0].reason.is_none());
}

#[test]
fn non_script_sensor_ids_are_valid_and_paused_edit_scene_is_ignored_in_pie() {
    let enters: Arc<Mutex<Vec<ScriptTriggerEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let exits: Arc<Mutex<Vec<ScriptTriggerEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let slide2_grounded = Arc::new(Mutex::new(false));
    let slide2_hit_entity_valid = Arc::new(Mutex::new(false));

    let enters_c = Arc::clone(&enters);
    let exits_c = Arc::clone(&exits);
    let sg_c = Arc::clone(&slide2_grounded);
    let she_c = Arc::clone(&slide2_hit_entity_valid);

    let mut app = App::new();
    app.add_plugins((
        TimePlugin::default(),
        ScenePlugin,
        CollisionPlugin,
        ScriptPlugin::default(),
    ));
    let mut built = app.build().expect("app build");
    built.run_startup().unwrap();

    {
        let host = built.world_mut().resource_mut::<ScriptHost>().unwrap();
        host.add_runtime(Box::new(StaticRuntime::new("pie_test", move |sapp| {
            sapp.add_fixed_system(move |world: &mut ScriptWorld| {
                // Default SOLID_ALL (isolation == 0) must still collide with PIE layer 1 floor.
                if let Some(res) = world.move_and_slide_2d(ScriptMoveAndSlide2d {
                    shape: ScriptShape2d::Circle { radius: 0.5 },
                    position: Vec2::new(0.0, 1.0),
                    rotation: 0.0,
                    velocity: Vec2::new(0.0, -10.0),
                    dt: 0.2,
                    was_grounded: false,
                    step_height: 0.1,
                    floor_snap_distance: 0.1,
                    max_slope_angle_rad: FRAC_PI_4,
                    filter: ScriptQueryFilter::SOLID_ALL,
                }) {
                    *sg_c.lock().unwrap() = res.ground_state.is_grounded();
                    if let replicant::script_sdk::ScriptGroundState2d::Grounded { entity, .. } =
                        res.ground_state
                    {
                        *she_c.lock().unwrap() = entity.is_valid();
                    }
                }

                for raw in world.events(COLLISION_EVENT_2D_ENTER) {
                    if let Ok(ev) = from_script_value::<ScriptTriggerEvent>(raw) {
                        enters_c.lock().unwrap().push(ev);
                    }
                }
                for raw in world.events(COLLISION_EVENT_2D_EXIT) {
                    if let Ok(ev) = from_script_value::<ScriptTriggerEvent>(raw) {
                        exits_c.lock().unwrap().push(ev);
                    }
                }
            });
        })));
    }

    let edit_member = SceneMember {
        scene: SceneId::new(1, 1),
        layer: IsolationLayer::new(0).unwrap(),
        simulating: false,
        visible: false,
    };
    let pie_member = SceneMember {
        scene: SceneId::new(2, 1),
        layer: IsolationLayer::new(1).unwrap(),
        simulating: true,
        visible: true,
    };

    let w = built.world_mut();
    // Paused Edit-scene overlapping sensor + kinematic pair (must NOT enter CollisionBridge2d!).
    let edit_sensor = w.spawn();
    w.add_component(edit_sensor, Transform::from_xyz(10.0, 0.0, 0.0)).unwrap();
    w.add_component(edit_sensor, Collider2d::sensor(Shape2d::circle(2.0))).unwrap();
    w.add_component(edit_sensor, edit_member).unwrap();

    let edit_player = w.spawn();
    w.add_component(edit_player, Transform::from_xyz(10.5, 0.0, 0.0)).unwrap();
    w.add_component(edit_player, Collider2d::kinematic(Shape2d::circle(0.5))).unwrap();
    w.add_component(edit_player, edit_member).unwrap();

    // Active PIE-scene floor (NO ScriptData!) on IsolationLayer(1).
    let pie_floor = w.spawn();
    w.add_component(pie_floor, Transform::from_xyz(0.0, -0.5, 0.0)).unwrap();
    w.add_component(
        pie_floor,
        Collider2d::new(Shape2d::box_half_extents(Vec2::new(5.0, 0.5))),
    )
    .unwrap();
    w.add_component(pie_floor, pie_member).unwrap();

    // Active PIE-scene SensorZone (NO ScriptData!) + Player (with ScriptData) on IsolationLayer(1).
    let pie_sensor = w.spawn();
    w.add_component(pie_sensor, Transform::from_xyz(10.0, 0.0, 0.0)).unwrap();
    w.add_component(pie_sensor, Collider2d::sensor(Shape2d::circle(2.0))).unwrap();
    w.add_component(pie_sensor, pie_member).unwrap();

    let pie_player = w.spawn();
    w.add_component(pie_player, Transform::from_xyz(10.5, 0.0, 0.0)).unwrap();
    w.add_component(pie_player, Collider2d::kinematic(Shape2d::circle(0.5))).unwrap();
    w.add_component(pie_player, ScriptData::default()).unwrap();
    w.add_component(pie_player, pie_member).unwrap();

    // Tick 1 + Tick 2: script queries PIE floor and receives exactly ONE TriggerEnter (from PIE only).
    built.update_with_delta(FIXED_DT).unwrap();
    built.update_with_delta(FIXED_DT).unwrap();

    assert!(
        *slide2_grounded.lock().unwrap(),
        "move_and_slide_2d with default SOLID_ALL must collide with PIE layer 1 floor"
    );
    assert!(
        *slide2_hit_entity_valid.lock().unwrap(),
        "non-ScriptData floor collider must resolve to a valid non-zero ScriptEntity"
    );

    let enter_list = enters.lock().unwrap();
    assert_eq!(
        enter_list.len(),
        1,
        "only the active PIE sensor pair should fire (paused Edit scene must be ignored), got: {enter_list:?}"
    );
    assert!(
        enter_list[0].sensor.is_valid(),
        "non-ScriptData SensorZone must have a valid non-zero ScriptEntity"
    );
    assert!(enter_list[0].other.is_valid());
    assert!(
        exits.lock().unwrap().is_empty(),
        "no spurious TriggerExit should fire"
    );

    // Clearing CollisionBridge2d on PIE stop prevents stale Destroyed exits on next Play.
    built
        .world_mut()
        .resource_mut::<CollisionBridge2d>()
        .unwrap()
        .clear();
    assert_eq!(
        built
            .world()
            .resource::<CollisionBridge2d>()
            .unwrap()
            .world
            .len(),
        0
    );
}

#[test]
fn collision_debug_2d_projects_world_shapes_into_screen_space_even_when_paused() {
    let observed_segments = Arc::new(Mutex::new(0usize));
    let obs_clone = Arc::clone(&observed_segments);

    let mut app = App::new();
    app.add_plugins((
        TimePlugin::default(),
        ScenePlugin,
        DebugDrawPlugin::default(),
        CollisionPlugin,
        CollisionDebugPlugin::enabled(),
    ))
    .add_systems(
        replicant::ScheduleLabel::PostUpdate,
        replicant::IntoSystemConfigs::after(
            move |dd: cerberus::scheduler::Res<DebugDraw>| {
                *obs_clone.lock().unwrap() = dd.segment_count();
            },
            replicant::PostUpdateSet::BoundsAndSpatial,
        ),
    );
    let mut built = app.build().expect("app build");
    built.run_startup().unwrap();

    // Pause simulation Time (simulating Editor Edit mode where FixedUpdate does not run).
    built.world_mut().resource_mut::<Time>().unwrap().pause();
    if let Some(scale) = built.world_mut().resource_mut::<ViewportScale>() {
        scale.viewport_physical = (800, 600);
        scale.scale_factor = 1.0;
    }

    let w = built.world_mut();
    let cam_e = w.spawn();
    let mut cam = Camera2d::default();
    cam.viewport_physical = (800, 600);
    cam.scale_factor = 1.0;
    w.add_component(cam_e, Transform::default()).unwrap();
    w.add_component(cam_e, GlobalTransform::default()).unwrap();
    w.add_component(cam_e, cam).unwrap();

    let box_e = w.spawn();
    w.add_component(box_e, Transform::from_xyz(0.0, 0.0, 0.0)).unwrap();
    w.add_component(
        box_e,
        Collider2d::new(Shape2d::box_half_extents(Vec2::new(1.0, 1.0))),
    )
    .unwrap();

    built.update_with_delta(FIXED_DT).unwrap();

    let count = *observed_segments.lock().unwrap();
    assert!(
        count >= 4,
        "2D collider box should submit 4 wireframe edges even when Time is paused (Edit mode), got {count}"
    );
}

#[test]
fn multi_fixed_tick_frame_does_not_duplicate_trigger_enter_or_exit_events() {
    let enters_2d: Arc<Mutex<Vec<ScriptTriggerEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let exits_2d: Arc<Mutex<Vec<ScriptTriggerEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let enters_3d: Arc<Mutex<Vec<ScriptTriggerEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let exits_3d: Arc<Mutex<Vec<ScriptTriggerEvent>>> = Arc::new(Mutex::new(Vec::new()));

    let e2 = Arc::clone(&enters_2d);
    let x2 = Arc::clone(&exits_2d);
    let e3 = Arc::clone(&enters_3d);
    let x3 = Arc::clone(&exits_3d);

    let mut app = App::new();
    app.add_plugins((
        TimePlugin::default(),
        ScenePlugin,
        CollisionPlugin,
        ScriptPlugin::default(),
    ));
    let mut built = app.build().expect("app build");
    built.run_startup().unwrap();

    {
        let host = built.world_mut().resource_mut::<ScriptHost>().unwrap();
        host.add_runtime(Box::new(StaticRuntime::new("multi_tick_triggers", move |sapp| {
            sapp.add_fixed_system(move |world: &mut ScriptWorld| {
                for raw in world.events(COLLISION_EVENT_2D_ENTER) {
                    if let Ok(ev) = from_script_value::<ScriptTriggerEvent>(raw) {
                        e2.lock().unwrap().push(ev);
                    }
                }
                for raw in world.events(COLLISION_EVENT_2D_EXIT) {
                    if let Ok(ev) = from_script_value::<ScriptTriggerEvent>(raw) {
                        x2.lock().unwrap().push(ev);
                    }
                }
                for raw in world.events(COLLISION_EVENT_3D_ENTER) {
                    if let Ok(ev) = from_script_value::<ScriptTriggerEvent>(raw) {
                        e3.lock().unwrap().push(ev);
                    }
                }
                for raw in world.events(COLLISION_EVENT_3D_EXIT) {
                    if let Ok(ev) = from_script_value::<ScriptTriggerEvent>(raw) {
                        x3.lock().unwrap().push(ev);
                    }
                }
            });
        })));
    }

    let w = built.world_mut();
    // 2D sensor + mover (initially overlapping).
    let sensor2 = w.spawn();
    w.add_component(sensor2, Transform::from_xyz(0.0, 0.0, 0.0)).unwrap();
    w.add_component(sensor2, Collider2d::sensor(Shape2d::circle(2.0))).unwrap();

    let mover2 = w.spawn();
    w.add_component(mover2, Transform::from_xyz(0.5, 0.0, 0.0)).unwrap();
    w.add_component(mover2, Collider2d::kinematic(Shape2d::circle(0.5))).unwrap();
    w.add_component(mover2, ScriptData::default()).unwrap();

    // 3D sensor + mover (initially overlapping).
    let sensor3 = w.spawn();
    w.add_component(sensor3, Transform::from_xyz(0.0, 0.0, 0.0)).unwrap();
    w.add_component(sensor3, Collider3d::sensor(Shape3d::sphere(2.0))).unwrap();

    let mover3 = w.spawn();
    w.add_component(mover3, Transform::from_xyz(0.5, 0.0, 0.0)).unwrap();
    w.add_component(mover3, Collider3d::kinematic(Shape3d::sphere(0.5))).unwrap();
    w.add_component(mover3, ScriptData::default()).unwrap();

    // Single frame spanning 3 FixedUpdate ticks: Events::update_all runs only at frame end.
    // Tick 1 emits TriggerEnter; Ticks 2 & 3 emit TriggerStay. TriggerEnter must be forwarded once.
    built.update_with_delta(FIXED_DT * 3).unwrap();
    // Flush any event queued on the final fixed tick of the frame.
    built.update_with_delta(FIXED_DT).unwrap();

    assert_eq!(
        enters_2d.lock().unwrap().len(),
        1,
        "2D TriggerEnter must be forwarded exactly once across a multi-tick frame"
    );
    assert_eq!(
        enters_3d.lock().unwrap().len(),
        1,
        "3D TriggerEnter must be forwarded exactly once across a multi-tick frame"
    );
    assert!(exits_2d.lock().unwrap().is_empty());
    assert!(exits_3d.lock().unwrap().is_empty());

    // Move both movers outside their sensor zones and run another 3-tick frame.
    built
        .world_mut()
        .get_mut::<Transform>(mover2)
        .unwrap()
        .translation = Vec3::new(10.0, 0.0, 0.0);
    built
        .world_mut()
        .get_mut::<Transform>(mover3)
        .unwrap()
        .translation = Vec3::new(10.0, 0.0, 0.0);

    built.update_with_delta(FIXED_DT * 3).unwrap();
    built.update_with_delta(FIXED_DT).unwrap();

    let x2_list = exits_2d.lock().unwrap();
    let x3_list = exits_3d.lock().unwrap();
    assert_eq!(
        x2_list.len(),
        1,
        "2D TriggerExit must be forwarded exactly once across a multi-tick frame"
    );
    assert_eq!(x2_list[0].reason, Some(ScriptTriggerExitReason::Separated));
    assert_eq!(
        x3_list.len(),
        1,
        "3D TriggerExit must be forwarded exactly once across a multi-tick frame"
    );
    assert_eq!(x3_list[0].reason, Some(ScriptTriggerExitReason::Separated));
}
