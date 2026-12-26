use std::f32::consts::FRAC_PI_4;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use glam::{Quat, Vec2, Vec3};
use replicant::collision_core::{Shape2d, Shape3d};
use replicant::script_sdk::{
    COLLISION_EVENT_2D_ENTER, ScriptMoveAndSlide3d, ScriptQueryFilter, ScriptShape3d,
    ScriptTriggerEvent, ScriptWorld, from_script_value,
};
use replicant::scripting::{ScriptHost, StaticRuntime};
use replicant::{
    App, Collider2d, Collider3d, CollisionPlugin, ScenePlugin, ScriptData, ScriptPlugin,
    TimePlugin, Transform,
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
