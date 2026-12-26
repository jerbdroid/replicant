use std::f32::consts::FRAC_PI_2;

use glam::{Quat, Vec2, Vec3};
use replicant_collision::{
    ColliderDesc2d, ColliderDesc3d, ColliderMobility, CollisionWorld2d, CollisionWorld3d,
    OneWayPolicy2d, Pose2d, Pose3d, QueryFilter, Shape2d, Shape3d,
};
use replicant_kinematic::*;

fn assert_approx(a: f32, b: f32, eps: f32) {
    assert!((a - b).abs() <= eps, "expected {a} ~= {b} (eps {eps})");
}

#[test]
fn multi_plane_clip_velocity_2d_and_3d() {
    // 2D single plane projection.
    let v2 = clip_velocity_2d(Vec2::new(3.0, -4.0), &[Vec2::Y]);
    assert!((v2 - Vec2::new(3.0, 0.0)).length() < 1e-5);

    // 2D sharp wedge -> stops completely.
    let n1 = Vec2::new(1.0, 1.0).normalize();
    let n2 = Vec2::new(-1.0, 1.0).normalize();
    let wedged = clip_velocity_2d(Vec2::new(0.0, -5.0), &[n1, n2]);
    assert!(wedged.length() < 1e-5);

    // 3D two-plane crease projection: floor (+Y) and wall (+X) -> slides purely along Z!
    let v3 = clip_velocity_3d(Vec3::new(-3.0, -4.0, 5.0), &[Vec3::Y, Vec3::X]);
    assert!((v3 - Vec3::new(0.0, 0.0, 5.0)).length() < 1e-5);

    // 3D three-plane corner -> stops completely!
    let locked = clip_velocity_3d(Vec3::new(-1.0, -1.0, -1.0), &[Vec3::X, Vec3::Y, Vec3::Z]);
    assert!(locked.length() < 1e-5);

    // Duplicate/nearly-parallel normals do not falsely trigger wedge stop.
    let parallel = clip_velocity_3d(
        Vec3::new(4.0, -2.0, 0.0),
        &[Vec3::Y, Vec3::new(0.0001, 1.0, 0.0).normalize()],
    );
    assert!((parallel - Vec3::new(4.0, 0.0, 0.0)).length() < 1e-3);
}

#[test]
fn depenetrate_2d_and_3d_recover_embedded_shapes() {
    let mut world2 = CollisionWorld2d::new();
    world2.insert_collider(ColliderDesc2d::new(
        Shape2d::box_half_extents(Vec2::new(5.0, 1.0)),
        Pose2d::IDENTITY,
    ));
    world2.flush_static_bvh();

    let player2 = Shape2d::circle(0.5);
    let res2 = depenetrate_2d(
        &world2,
        &player2,
        Pose2d::from_translation(Vec2::new(0.0, 1.25)), // 0.25 embedded in floor top at y=1.0
        QueryFilter::SOLID_ALL,
        DepenetrationConfig::default(),
    );
    assert!(res2.recovered);
    assert_approx(res2.corrected_position.y, 1.5, 1e-2);

    let mut world3 = CollisionWorld3d::new();
    world3.insert_collider(ColliderDesc3d::new(
        Shape3d::box_half_extents(Vec3::new(5.0, 1.0, 5.0)),
        Pose3d::IDENTITY,
    ));
    world3.flush_static_bvh();

    let player3 = Shape3d::capsule(0.5, 0.5); // bottom at y - 1.0
    let res3 = depenetrate_3d(
        &world3,
        &player3,
        Pose3d::from_translation(Vec3::new(0.0, 1.75, 0.0)), // 0.25 embedded
        QueryFilter::SOLID_ALL,
        DepenetrationConfig::default(),
    );
    assert!(res3.recovered);
    assert_approx(res3.corrected_position.y, 2.0, 1e-2);
}

#[test]
fn move_and_slide_3d_step_up_and_wall_block() {
    let mut world = CollisionWorld3d::new();
    // Flat floor: top at y = 0.0.
    world.insert_collider(ColliderDesc3d::new(
        Shape3d::box_half_extents(Vec3::new(20.0, 1.0, 20.0)),
        Pose3d::from_translation(Vec3::new(0.0, -1.0, 0.0)),
    ));
    // Low stair step at x = [2.0, 6.0], top at y = 0.25 (within step_height = 0.4).
    world.insert_collider(ColliderDesc3d::new(
        Shape3d::box_half_extents(Vec3::new(2.0, 0.125, 4.0)),
        Pose3d::from_translation(Vec3::new(4.0, 0.125, 0.0)),
    ));
    world.flush_static_bvh();

    let cap = Shape3d::capsule(0.5, 0.4); // bottom at y - 0.9
    let cfg = KinematicConfig3d {
        step_height: 0.4,
        ..Default::default()
    };

    // Walk toward the step while grounded: must step up onto y = 0.25 + 0.9 = 1.15!
    let res = move_and_slide_3d(
        &world,
        &cap,
        Pose3d::from_translation(Vec3::new(1.2, 0.91, 0.0)),
        Vec3::new(6.0, 0.0, 0.0),
        0.2, // delta x = 1.2 -> crosses x = 2.0
        QueryFilter::SOLID_ALL,
        &cfg,
        true,
        None,
        None,
    );
    assert!(res.stepped_up, "character should climb 0.25m step");
    assert!(res.ground_state.is_grounded());
    assert!(res.position.x > 2.0);
    assert!(res.position.y > 1.1);
}

#[test]
fn rotating_3d_moving_platform_carries_rider_in_arc() {
    let mut world = CollisionWorld3d::new();
    let mut plat_desc = ColliderDesc3d::new(
        Shape3d::box_half_extents(Vec3::new(4.0, 0.25, 4.0)),
        Pose3d::IDENTITY,
    );
    plat_desc.mobility = ColliderMobility::Kinematic;
    let plat = world.insert_collider(plat_desc);

    let mut attach = PlatformAttachment3d::default();
    attach.attach(&world, plat);

    // Rotate platform 90 deg CCW around Y and translate by (0, 1, 0).
    let new_pose = Pose3d::new(Vec3::new(0.0, 1.0, 0.0), Quat::from_rotation_y(FRAC_PI_2));
    world.set_pose(plat, new_pose);

    // Rider stands on the platform top (y = 0.25) with capsule bottom at y - 0.9 -> center y = 1.16.
    // After 90 deg CCW Y rotation + (0, 1, 0) shift, exact world point is (0, 2.16, -2)!
    let cap = Shape3d::capsule(0.5, 0.4);
    let cfg = KinematicConfig3d::default();
    let res = move_and_slide_3d(
        &world,
        &cap,
        Pose3d::from_translation(Vec3::new(2.0, 1.16, 0.0)),
        Vec3::ZERO,
        1.0 / 60.0,
        QueryFilter::SOLID_ALL,
        &cfg,
        true,
        Some(&mut attach),
        None,
    );
    assert!(
        (res.position - Vec3::new(0.0, 2.16, -2.0)).length() < 0.03,
        "unexpected carried pos: {:?}",
        res.position
    );
    assert!(res.ground_state.is_grounded());
}

#[test]
fn move_and_slide_2d_one_way_and_drop_through() {
    let mut world = CollisionWorld2d::new();
    let mut plat_desc = ColliderDesc2d::new(
        Shape2d::box_half_extents(Vec2::new(5.0, 0.2)),
        Pose2d::from_translation(Vec2::new(0.0, 2.0)),
    );
    plat_desc.one_way = Some(OneWayPolicy2d::UP);
    let plat = world.insert_collider(plat_desc);
    world.flush_static_bvh();

    let player = Shape2d::circle(0.5);
    let cfg = KinematicConfig2d::default();

    // Falling onto one-way platform -> lands and becomes Grounded.
    let land = move_and_slide_2d(
        &world,
        &player,
        Pose2d::from_translation(Vec2::new(0.0, 3.2)),
        Vec2::new(0.0, -5.0),
        0.2,
        QueryFilter::SOLID_ALL,
        &cfg,
        false,
        None,
        None,
    );
    assert!(land.ground_state.is_grounded());
    assert_eq!(land.ground_state.ground_collider(), Some(plat));

    // With DropThroughState ignoring `plat`, falling passes straight through!
    let mut dt = DropThroughState::new();
    dt.ignore(plat, 0.25);
    let pass = move_and_slide_2d(
        &world,
        &player,
        Pose2d::from_translation(Vec2::new(0.0, 3.2)),
        Vec2::new(0.0, -5.0),
        0.2,
        QueryFilter::SOLID_ALL,
        &cfg,
        false,
        None,
        Some(&dt),
    );
    assert!(!pass.ground_state.is_grounded());
    assert_approx(pass.position.y, 2.2, 1e-4);
}

#[test]
fn pixel_grid_mover_2d_subpixel_accumulation_and_corner_nudge() {
    let mut world = CollisionWorld2d::new();
    // Ceiling block covering x = [10, 20], y = [20, 30].
    world.insert_collider(ColliderDesc2d::new(
        Shape2d::box_half_extents(Vec2::new(5.0, 5.0)),
        Pose2d::from_translation(Vec2::new(15.0, 25.0)),
    ));
    world.flush_static_bvh();

    let player = Shape2d::box_half_extents(Vec2::new(3.0, 3.0));
    let mut mover = PixelGridMover2d::new(1.0, 2);

    // Sub-pixel accumulation: 0.4 + 0.4 = 0.8 -> rounds to +1 px on tick 2!
    let r1 = mover.move_by(
        &world,
        &player,
        Vec2::new(0.0, 0.0),
        Vec2::new(0.4, 0.0),
        QueryFilter::SOLID_ALL,
        None,
    );
    assert_eq!(r1.position, Vec2::new(0.0, 0.0));
    let r2 = mover.move_by(
        &world,
        &player,
        r1.position,
        Vec2::new(0.4, 0.0),
        QueryFilter::SOLID_ALL,
        None,
    );
    assert_eq!(r2.position, Vec2::new(1.0, 0.0));

    // Corner nudge: player at x = 8 (right edge at 11, overlapping ceiling left edge x = 10 by 1 px),
    // jumping upward from y = 16 (top at 19) by +2 px -> nudges left by 1-2 px and clears ceiling!
    let nudge = mover.move_by(
        &world,
        &player,
        Vec2::new(8.0, 16.0),
        Vec2::new(0.0, 2.0),
        QueryFilter::SOLID_ALL,
        None,
    );
    assert!(nudge.hit_y.is_none(), "corner nudge should avoid head bonk");
    assert!(nudge.corner_nudged_x < 0);
    assert_eq!(nudge.position.y, 18.0);
}
