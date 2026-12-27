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

#[test]
fn move_and_slide_2d_two_corner_saddle_residual_overlap_escapes() {
    // Reproduces level1.rscene.ron geometry with player circle radius = 2.7 (diameter 5.40 > 5.256 gap).
    let mut world = CollisionWorld2d::new();
    // Floor
    world.insert_collider(ColliderDesc2d::new(
        Shape2d::box_half_extents(Vec2::new(15.004355, 0.5)),
        Pose2d::from_translation(Vec2::new(1.060289, 0.0)),
    ));
    // Wall: left-top corner at (3.75, 2.50)
    world.insert_collider(ColliderDesc2d::new(
        Shape2d::box_half_extents(Vec2::new(0.75, 1.0)),
        Pose2d::from_translation(Vec2::new(4.5, 1.5)),
    ));
    // Platform: right-top corner at (-1.5, 2.75)
    world.insert_collider(ColliderDesc2d::new(
        Shape2d::box_half_extents(Vec2::new(2.0, 0.25)),
        Pose2d::from_translation(Vec2::new(-3.5, 2.5)),
    ));
    world.flush_static_bvh();

    let player = Shape2d::circle(2.7);
    let corner_l = Vec2::new(-1.5, 2.75);
    let corner_r = Vec2::new(3.75, 2.50);
    let span = corner_r - corner_l;
    let half_d = span.length() * 0.5;
    let mid = (corner_l + corner_r) * 0.5;
    let perp_up = Vec2::new(-span.y, span.x).normalize();
    let h = (2.7_f32 * 2.7_f32 - half_d * half_d).sqrt();
    let exact_saddle = mid + perp_up * h;

    // Push slightly downward into the saddle so both corners have a tiny residual penetration (<= 1e-3).
    let slightly_embedded = exact_saddle - Vec2::new(0.0, 2e-3);
    let mut overlaps = Vec::new();
    world.overlap_shape(
        &player,
        Pose2d::from_translation(slightly_embedded),
        QueryFilter::SOLID_ALL,
        &mut overlaps,
    );
    assert_eq!(overlaps.len(), 2, "circle should overlap both saddle corners");

    // 1. depenetrate_2d must strictly separate even tiny (<= 1e-3) residual overlaps.
    let depen = depenetrate_2d(
        &world,
        &player,
        Pose2d::from_translation(slightly_embedded),
        QueryFilter::SOLID_ALL,
        DepenetrationConfig::default(),
    );
    assert!(depen.recovered);
    assert_eq!(depen.remaining_penetration, 0.0);
    overlaps.clear();
    world.overlap_shape(
        &player,
        Pose2d::from_translation(depen.corrected_position),
        QueryFilter::SOLID_ALL,
        &mut overlaps,
    );
    assert!(
        overlaps.is_empty(),
        "depenetrate_2d should leave no residual overlap for subsequent sweeps"
    );

    // 2. Even with depenetration disabled (live InitialOverlap on both corners),
    //    separating/tangential escape directions must not lock up at toi = 0.0.
    let no_depen_cfg = KinematicConfig2d {
        depenetration: DepenetrationConfig {
            max_iterations: 0,
            ..Default::default()
        },
        ..Default::default()
    };
    let dt = 1.0 / 60.0;

    let escape_right = move_and_slide_2d(
        &world,
        &player,
        Pose2d::from_translation(slightly_embedded),
        Vec2::new(6.0, -24.0 * dt),
        dt,
        QueryFilter::SOLID_ALL,
        &no_depen_cfg,
        false,
        None,
        None,
    );
    assert!(
        escape_right.velocity.x > 0.05 && escape_right.velocity.y > 0.1,
        "rightward escape velocity should be preserved, got {:?}",
        escape_right.velocity
    );
    assert!(
        escape_right.position.x > slightly_embedded.x + 1e-3
            && escape_right.position.y > slightly_embedded.y + 1e-3,
        "mover should advance up-right out of saddle, moved by {:?}",
        escape_right.position - slightly_embedded
    );

    let escape_left = move_and_slide_2d(
        &world,
        &player,
        Pose2d::from_translation(slightly_embedded),
        Vec2::new(-6.0, -24.0 * dt),
        dt,
        QueryFilter::SOLID_ALL,
        &no_depen_cfg,
        false,
        None,
        None,
    );
    assert!(
        escape_left.velocity.x < -0.05 && escape_left.velocity.y > 0.1,
        "leftward escape velocity should be preserved, got {:?}",
        escape_left.velocity
    );
    assert!(
        escape_left.position.x < slightly_embedded.x - 1e-3
            && escape_left.position.y > slightly_embedded.y + 1e-3,
        "mover should advance up-left out of saddle, moved by {:?}",
        escape_left.position - slightly_embedded
    );

    let escape_up = move_and_slide_2d(
        &world,
        &player,
        Pose2d::from_translation(slightly_embedded),
        Vec2::new(0.0, 10.0),
        dt,
        QueryFilter::SOLID_ALL,
        &no_depen_cfg,
        false,
        None,
        None,
    );
    assert!(
        escape_up.position.y > slightly_embedded.y + 0.1,
        "upward jump from saddle should not stall at toi = 0.0"
    );

    // 3. Multi-tick fall-and-settle simulation matching level1.rscene.ron, then escape right.
    let cfg = KinematicConfig2d::default();
    let mut pos = Vec2::new(-1.152937, 10.047023);
    let mut vel = Vec2::ZERO;
    let mut grounded = false;
    for _ in 0..180 {
        vel.y -= 24.0 * dt;
        let res = move_and_slide_2d(
            &world,
            &player,
            Pose2d::from_translation(pos),
            vel,
            dt,
            QueryFilter::SOLID_ALL,
            &cfg,
            grounded,
            None,
            None,
        );
        pos = res.position;
        vel = res.velocity;
        grounded = res.ground_state.is_grounded();
    }
    let settled_pos = pos;
    // Now hold right for 60 ticks and confirm the circle climbs out rather than freezing.
    for _ in 0..60 {
        vel.x = 6.0;
        vel.y -= 24.0 * dt;
        let res = move_and_slide_2d(
            &world,
            &player,
            Pose2d::from_translation(pos),
            vel,
            dt,
            QueryFilter::SOLID_ALL,
            &cfg,
            grounded,
            None,
            None,
        );
        pos = res.position;
        vel = res.velocity;
        grounded = res.ground_state.is_grounded();
    }
    assert!(
        pos.x > settled_pos.x + 0.5,
        "circle should escape rightward from settled saddle (start={settled_pos:?}, end={pos:?})"
    );
}

#[test]
fn move_and_slide_3d_two_corner_saddle_residual_overlap_escapes() {
    let mut world = CollisionWorld3d::new();
    // Wall: left-top edge at x = 3.75, y = 2.50
    world.insert_collider(ColliderDesc3d::new(
        Shape3d::box_half_extents(Vec3::new(0.75, 1.0, 5.0)),
        Pose3d::from_translation(Vec3::new(4.5, 1.5, 0.0)),
    ));
    // Platform: right-top edge at x = -1.5, y = 2.75
    world.insert_collider(ColliderDesc3d::new(
        Shape3d::box_half_extents(Vec3::new(2.0, 0.25, 5.0)),
        Pose3d::from_translation(Vec3::new(-3.5, 2.5, 0.0)),
    ));
    world.flush_static_bvh();

    let player = Shape3d::sphere(2.7);
    let corner_l = Vec2::new(-1.5, 2.75);
    let corner_r = Vec2::new(3.75, 2.50);
    let span = corner_r - corner_l;
    let half_d = span.length() * 0.5;
    let mid = (corner_l + corner_r) * 0.5;
    let perp_up = Vec2::new(-span.y, span.x).normalize();
    let h = (2.7_f32 * 2.7_f32 - half_d * half_d).sqrt();
    let exact_saddle = mid + perp_up * h;
    let slightly_embedded = Vec3::new(exact_saddle.x, exact_saddle.y - 2e-3, 0.0);

    // 1. depenetrate_3d strictly separates tiny (<= 1e-3) residual overlaps.
    let depen = depenetrate_3d(
        &world,
        &player,
        Pose3d::from_translation(slightly_embedded),
        QueryFilter::SOLID_ALL,
        DepenetrationConfig::default(),
    );
    assert!(depen.recovered);
    assert_eq!(depen.remaining_penetration, 0.0);
    let mut overlaps = Vec::new();
    world.overlap_shape(
        &player,
        Pose3d::from_translation(depen.corrected_position),
        QueryFilter::SOLID_ALL,
        &mut overlaps,
    );
    assert!(
        overlaps.is_empty(),
        "depenetrate_3d should leave no residual overlap for subsequent sweeps"
    );

    // 2. With live InitialOverlap (depenetration disabled), escape along +X, +Z, and +Y succeeds.
    let no_depen_cfg = KinematicConfig3d {
        step_height: 0.0,
        depenetration: DepenetrationConfig {
            max_iterations: 0,
            ..Default::default()
        },
        ..Default::default()
    };
    let dt = 1.0 / 60.0;

    let escape_right = move_and_slide_3d(
        &world,
        &player,
        Pose3d::from_translation(slightly_embedded),
        Vec3::new(6.0, -24.0 * dt, 0.0),
        dt,
        QueryFilter::SOLID_ALL,
        &no_depen_cfg,
        false,
        None,
        None,
    );
    assert!(
        escape_right.velocity.x > 0.05 && escape_right.velocity.y > 0.1,
        "3D rightward escape velocity should be preserved, got {:?}",
        escape_right.velocity
    );
    assert!(
        escape_right.position.x > slightly_embedded.x + 1e-3
            && escape_right.position.y > slightly_embedded.y + 1e-3,
        "3D mover should advance up-right out of saddle, moved by {:?}",
        escape_right.position - slightly_embedded
    );

    // Purely tangential crease motion along +Z should also progress without stalling.
    let slide_z = move_and_slide_3d(
        &world,
        &player,
        Pose3d::from_translation(slightly_embedded),
        Vec3::new(0.0, 0.0, 6.0),
        dt,
        QueryFilter::SOLID_ALL,
        &no_depen_cfg,
        false,
        None,
        None,
    );
    assert!(
        slide_z.position.z > slightly_embedded.z + 0.05,
        "3D mover should slide along +Z crease without InitialOverlap lockup, moved by {:?}",
        slide_z.position - slightly_embedded
    );
}

#[test]
fn move_and_slide_single_corner_within_ca_tolerance_does_not_lock() {
    // Reproduces the circle perched on the Wall's right-top corner (5.25, 2.50) at tiny
    // positive separations (<= CA_TOLERANCE = 1e-4 and <= GJK origin threshold 1e-6).
    let mut world2 = CollisionWorld2d::new();
    world2.insert_collider(ColliderDesc2d::new(
        Shape2d::box_half_extents(Vec2::new(0.75, 1.0)),
        Pose2d::from_translation(Vec2::new(4.5, 1.5)),
    ));
    world2.flush_static_bvh();

    let circle = Shape2d::circle(2.7);
    let corner = Vec2::new(5.25, 2.50);
    let normal = Vec2::new(0.45, 2.66).normalize();
    let cfg2 = KinematicConfig2d::default();
    let dt = 1.0 / 60.0;

    for sep in [0.0_f32, 5e-7, 1e-5, 5e-5] {
        let start = corner + normal * (2.7 + sep);

        let right = move_and_slide_2d(
            &world2,
            &circle,
            Pose2d::from_translation(start),
            Vec2::new(6.0, -24.0 * dt),
            dt,
            QueryFilter::SOLID_ALL,
            &cfg2,
            true,
            None,
            None,
        );
        assert!(
            right.position.x > start.x + 0.05,
            "2D circle at sep={sep} should move right off corner, moved by {:?}",
            right.position - start
        );

        let left = move_and_slide_2d(
            &world2,
            &circle,
            Pose2d::from_translation(start),
            Vec2::new(-6.0, -24.0 * dt),
            dt,
            QueryFilter::SOLID_ALL,
            &cfg2,
            true,
            None,
            None,
        );
        assert!(
            left.position.x < start.x - 0.05,
            "2D circle at sep={sep} should slide left over corner, moved by {:?}",
            left.position - start
        );

        let jump = move_and_slide_2d(
            &world2,
            &circle,
            Pose2d::from_translation(start),
            Vec2::new(0.0, 10.0),
            dt,
            QueryFilter::SOLID_ALL,
            &cfg2,
            true,
            None,
            None,
        );
        assert!(
            jump.position.y > start.y + 0.1,
            "2D circle at sep={sep} should jump off corner, moved by {:?}",
            jump.position - start
        );
    }

    // 3D equivalent: sphere perched on box edge at tiny separations <= CA_TOLERANCE.
    let mut world3 = CollisionWorld3d::new();
    world3.insert_collider(ColliderDesc3d::new(
        Shape3d::box_half_extents(Vec3::new(0.75, 1.0, 5.0)),
        Pose3d::from_translation(Vec3::new(4.5, 1.5, 0.0)),
    ));
    world3.flush_static_bvh();

    let sphere = Shape3d::sphere(2.7);
    let corner3 = Vec3::new(5.25, 2.50, 0.0);
    let normal3 = Vec3::new(0.45, 2.66, 0.0).normalize();
    let cfg3 = KinematicConfig3d {
        step_height: 0.0,
        ..Default::default()
    };

    for sep in [0.0_f32, 5e-7, 1e-5, 5e-5] {
        let start = corner3 + normal3 * (2.7 + sep);

        let right = move_and_slide_3d(
            &world3,
            &sphere,
            Pose3d::from_translation(start),
            Vec3::new(6.0, -24.0 * dt, 0.0),
            dt,
            QueryFilter::SOLID_ALL,
            &cfg3,
            true,
            None,
            None,
        );
        assert!(
            right.position.x > start.x + 0.05,
            "3D sphere at sep={sep} should move right off edge, moved by {:?}",
            right.position - start
        );

        let left = move_and_slide_3d(
            &world3,
            &sphere,
            Pose3d::from_translation(start),
            Vec3::new(-6.0, -24.0 * dt, 0.0),
            dt,
            QueryFilter::SOLID_ALL,
            &cfg3,
            true,
            None,
            None,
        );
        assert!(
            left.position.x < start.x - 0.05,
            "3D sphere at sep={sep} should slide left over edge, moved by {:?}",
            left.position - start
        );
    }
}

#[test]
fn move_and_slide_and_depenetrate_against_half_space_2d_and_3d() {
    // 2D solid infinite floor at y = 0 (normal +Y)
    let mut w2 = CollisionWorld2d::new();
    let floor2 = w2
        .try_insert_collider(ColliderDesc2d::new(
            Shape2d::half_space(Vec2::Y).unwrap(),
            Pose2d::IDENTITY,
        ))
        .unwrap();
    w2.flush_static_bvh();

    let circle = Shape2d::circle(0.5);
    let cfg2 = KinematicConfig2d::default();

    // Falling diagonally far along X (x = 10_000): lands on infinite floor and slides horizontally
    let slide2 = move_and_slide_2d(
        &w2,
        &circle,
        Pose2d::from_translation(Vec2::new(10_000.0, 1.0)),
        Vec2::new(10.0, -10.0),
        0.2,
        QueryFilter::SOLID_ALL,
        &cfg2,
        false,
        None,
        None,
    );
    assert!(slide2.ground_state.is_grounded());
    assert_eq!(slide2.ground_state.ground_collider(), Some(floor2));
    assert!(slide2.position.y >= 0.49 && slide2.position.y <= 0.55);
    assert!(slide2.position.x > 10_001.5);

    // Depenetrate circle completely inside half-space (center y = -3.0, radius 0.5 -> depth 3.5)
    let dep2 = depenetrate_2d(
        &w2,
        &circle,
        Pose2d::from_translation(Vec2::new(-5000.0, -3.0)),
        QueryFilter::SOLID_ALL,
        DepenetrationConfig::default(),
    );
    assert!(dep2.recovered);
    assert_approx(dep2.corrected_position.y, 0.5, 2e-2);

    // One-way HalfSpace2d floor at y = 5.0
    let mut w2_ow = CollisionWorld2d::new();
    let mut ow_desc = ColliderDesc2d::new(
        Shape2d::half_space(Vec2::Y).unwrap(),
        Pose2d::from_translation(Vec2::new(0.0, 5.0)),
    );
    ow_desc.one_way = Some(OneWayPolicy2d::UP);
    let ow_floor = w2_ow.try_insert_collider(ow_desc).unwrap();

    // Falling onto one-way half-space from above -> lands
    let ow_land = move_and_slide_2d(
        &w2_ow,
        &circle,
        Pose2d::from_translation(Vec2::new(0.0, 6.0)),
        Vec2::new(0.0, -10.0),
        0.2,
        QueryFilter::SOLID_ALL,
        &cfg2,
        false,
        None,
        None,
    );
    assert!(ow_land.ground_state.is_grounded());
    assert_eq!(ow_land.ground_state.ground_collider(), Some(ow_floor));

    // Jumping upward from below -> passes through
    let ow_jump = move_and_slide_2d(
        &w2_ow,
        &circle,
        Pose2d::from_translation(Vec2::new(0.0, 3.0)),
        Vec2::new(0.0, 20.0),
        0.2,
        QueryFilter::SOLID_ALL,
        &cfg2,
        false,
        None,
        None,
    );
    assert!(!ow_jump.ceiling_hit);
    assert_approx(ow_jump.position.y, 7.0, 1e-3);

    // 3D solid infinite floor at y = 0 (normal +Y)
    let mut w3 = CollisionWorld3d::new();
    let floor3 = w3
        .try_insert_collider(ColliderDesc3d::new(
            Shape3d::half_space(Vec3::Y).unwrap(),
            Pose3d::IDENTITY,
        ))
        .unwrap();
    w3.flush_static_bvh();

    let cap3 = Shape3d::capsule(0.5, 0.4); // bottom at y - 0.9
    let cfg3 = KinematicConfig3d::default();

    let slide3 = move_and_slide_3d(
        &w3,
        &cap3,
        Pose3d::from_translation(Vec3::new(5000.0, 1.4, -5000.0)),
        Vec3::new(5.0, -10.0, 5.0),
        0.2,
        QueryFilter::SOLID_ALL,
        &cfg3,
        false,
        None,
        None,
    );
    assert!(slide3.ground_state.is_grounded());
    assert_eq!(slide3.ground_state.ground_collider(), Some(floor3));
    assert!(slide3.position.y >= 0.89 && slide3.position.y <= 0.95);
    assert!(slide3.position.x > 5000.5 && slide3.position.z > -4999.5);

    // Depenetrate 3D capsule completely inside half-space (center y = -2.0 -> bottom -2.9 -> depth 2.9)
    let dep3 = depenetrate_3d(
        &w3,
        &cap3,
        Pose3d::from_translation(Vec3::new(0.0, -2.0, 0.0)),
        QueryFilter::SOLID_ALL,
        DepenetrationConfig::default(),
    );
    assert!(dep3.recovered);
    assert_approx(dep3.corrected_position.y, 0.9, 2e-2);
}
