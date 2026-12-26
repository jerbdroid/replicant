use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

use glam::{Quat, Vec2, Vec3};
use replicant_collision::*;

fn assert_approx(a: f32, b: f32, eps: f32) {
    assert!(
        (a - b).abs() <= eps,
        "expected {a} ~= {b} (diff {}, eps {eps})",
        (a - b).abs()
    );
}

fn assert_vec2_approx(a: Vec2, b: Vec2, eps: f32) {
    assert!(
        (a - b).length() <= eps,
        "expected {a:?} ~= {b:?} (diff {}, eps {eps})",
        (a - b).length()
    );
}

fn assert_vec3_approx(a: Vec3, b: Vec3, eps: f32) {
    assert!(
        (a - b).length() <= eps,
        "expected {a:?} ~= {b:?} (diff {}, eps {eps})",
        (a - b).length()
    );
}

// ============================================================================
// Core Types: Send+Sync, Filters, ShapeStore, Manifolds, OneWay, SensorState
// ============================================================================

#[test]
fn query_filter_is_send_and_sync() {
    fn require_send_sync<T: Send + Sync>() {}
    require_send_sync::<QueryFilter>();
    require_send_sync::<CollisionFilter>();
    require_send_sync::<ColliderHandle>();
    require_send_sync::<ContactManifold2d>();
    require_send_sync::<ContactManifold3d>();
}

#[test]
fn collision_filter_bitmasks_and_groups() {
    let player = CollisionFilter::new(0b0001, 0b0110);
    let wall = CollisionFilter::new(0b0010, 0b0001);
    let enemy = CollisionFilter::new(0b0100, 0b0010);

    assert!(player.interacts_with(wall));
    assert!(wall.interacts_with(player));
    assert!(!player.interacts_with(enemy)); // enemy doesn't mask player

    // Negative group overrides bitmask to prevent collision (e.g. owner & own projectile).
    let owner = CollisionFilter::ALL.with_group(-7);
    let projectile = CollisionFilter::ALL.with_group(-7);
    assert!(!owner.interacts_with(projectile));

    // Positive group forces interaction even if bitmasks don't overlap.
    let a = CollisionFilter::NONE.with_group(3);
    let b = CollisionFilter::NONE.with_group(3);
    assert!(a.interacts_with(b));
}

#[test]
fn query_filter_isolation_and_exclusions() {
    let h1 = ColliderHandle::new(1, 1);
    let h2 = ColliderHandle::new(2, 1);
    let q = QueryFilter::SOLID_ALL
        .with_isolation(IsolationId::new(2))
        .excluding_collider(h1)
        .excluding_owner(99);

    assert!(!q.matches(
        h1,
        10,
        IsolationId::new(2),
        ColliderMobility::Static,
        ColliderRole::Solid,
        CollisionFilter::ALL,
    ));
    assert!(!q.matches(
        h2,
        99,
        IsolationId::new(2),
        ColliderMobility::Static,
        ColliderRole::Solid,
        CollisionFilter::ALL,
    ));
    assert!(!q.matches(
        h2,
        10,
        IsolationId::new(0), // wrong isolation layer
        ColliderMobility::Static,
        ColliderRole::Solid,
        CollisionFilter::ALL,
    ));
    assert!(!q.matches(
        h2,
        10,
        IsolationId::new(2),
        ColliderMobility::Static,
        ColliderRole::Sensor, // sensors excluded
        CollisionFilter::ALL,
    ));
    assert!(q.matches(
        h2,
        10,
        IsolationId::new(2),
        ColliderMobility::Kinematic,
        ColliderRole::Solid,
        CollisionFilter::ALL,
    ));
}

#[test]
fn shape_store_generational_lifecycle_and_compound_aabb() {
    let mut store2 = ShapeStore2d::new();
    let s1 = store2.insert(Shape2d::circle(1.0));
    let s2 = store2.insert(Shape2d::box_half_extents(Vec2::new(2.0, 1.0)));
    assert_eq!(store2.len(), 2);

    let comp = store2.insert(Shape2d::Compound(vec![
        ShapeInstance2d {
            shape_id: s1,
            pose: Pose2d::from_translation(Vec2::new(-3.0, 0.0)),
        },
        ShapeInstance2d {
            shape_id: s2,
            pose: Pose2d::from_translation(Vec2::new(4.0, 0.0)),
        },
    ]));
    let aabb = store2.compute_world_aabb(comp, Pose2d::IDENTITY).unwrap();
    assert_vec2_approx(aabb.min, Vec2::new(-4.0, -1.0), 1e-5);
    assert_vec2_approx(aabb.max, Vec2::new(6.0, 1.0), 1e-5);

    assert!(store2.remove(s1).is_some());
    assert!(store2.get(s1).is_none());
    let s1_reused = store2.insert(Shape2d::circle(2.0));
    assert_eq!(s1_reused.index, s1.index);
    assert_ne!(s1_reused.generation, s1.generation);
    assert!(store2.get(s1).is_none());
    assert!(store2.get(s1_reused).is_some());

    let mut store3 = ShapeStore3d::new();
    let b1 = store3.insert(Shape3d::sphere(1.0));
    assert!(store3.remove(b1).is_some());
    assert!(store3.get(b1).is_none());
}

#[test]
fn one_way_policy_2d_and_3d() {
    let policy2 = OneWayPolicy2d::UP;
    let plane_pt2 = Vec2::new(0.0, 5.0);

    // Approaching from above -> accepted.
    assert!(accept_one_way_2d(
        &policy2,
        plane_pt2,
        0.0,
        &OneWayContext2d {
            start_support_point: Vec2::new(0.0, 5.5),
            motion_delta: Vec2::new(0.0, -1.0),
            was_penetrating: false,
            drop_through: false,
        },
    ));

    // Approaching from below -> rejected.
    assert!(!accept_one_way_2d(
        &policy2,
        plane_pt2,
        0.0,
        &OneWayContext2d {
            start_support_point: Vec2::new(0.0, 4.0),
            motion_delta: Vec2::new(0.0, 1.5),
            was_penetrating: false,
            drop_through: false,
        },
    ));

    // Drop-through active -> rejected even from above.
    assert!(!accept_one_way_2d(
        &policy2,
        plane_pt2,
        0.0,
        &OneWayContext2d {
            start_support_point: Vec2::new(0.0, 5.1),
            motion_delta: Vec2::new(0.0, -0.5),
            was_penetrating: false,
            drop_through: true,
        },
    ));

    // 3D rotated one-way platform (tilted 90 deg around Z -> normal points -X).
    let policy3 = OneWayPolicy3d::UP;
    let rot = Quat::from_rotation_z(FRAC_PI_2);
    assert!(accept_one_way_3d(
        &policy3,
        Vec3::ZERO,
        rot,
        &OneWayContext3d {
            start_support_point: Vec3::new(-0.5, 0.0, 0.0),
            motion_delta: Vec3::new(1.0, 0.0, 0.0),
            was_penetrating: false,
            drop_through: false,
        },
    ));
}

#[test]
fn sensor_state_deterministic_events_and_destroy_exit() {
    let mut state = SensorState::new();
    let s = ColliderHandle::new(0, 1);
    let a = ColliderHandle::new(2, 1);
    let b = ColliderHandle::new(1, 1);
    let mut events = Vec::new();

    // Tick 1: record out of order -> must emit deterministically sorted Enter events.
    state.begin_tick();
    state.record_overlap(s, a);
    state.record_overlap(s, b);
    state.finish_tick_into(|_| TriggerExitReason::Separated, &mut events);
    assert_eq!(
        events,
        vec![
            RawSensorEvent::Enter(SensorPair::new(s, b)),
            RawSensorEvent::Enter(SensorPair::new(s, a)),
        ]
    );

    // Tick 2: `b` stays, `a` destroyed.
    events.clear();
    state.begin_tick();
    state.record_overlap(s, b);
    state.finish_tick_into(
        |pair| {
            if pair.other == a {
                TriggerExitReason::Destroyed
            } else {
                TriggerExitReason::Separated
            }
        },
        &mut events,
    );
    assert_eq!(
        events,
        vec![
            RawSensorEvent::Stay(SensorPair::new(s, b)),
            RawSensorEvent::Exit {
                pair: SensorPair::new(s, a),
                reason: TriggerExitReason::Destroyed,
            },
        ]
    );
}

#[test]
fn contact_manifold_capacity_and_deterministic_sort() {
    let mut m = ContactManifold3d::new();
    for (i, depth) in [0.1, 0.5, 0.2, 0.4, 0.8].iter().enumerate() {
        m.push(Contact3d {
            penetration_depth: *depth,
            feature_a: FeatureId::Vertex(i as u32),
            ..Default::default()
        });
    }
    assert_eq!(m.len(), MAX_MANIFOLD_CONTACTS);
    m.sort_deterministic();
    let depths: Vec<f32> = m.as_slice().iter().map(|c| c.penetration_depth).collect();
    assert_eq!(depths, vec![0.8, 0.5, 0.4, 0.2]);
}

#[test]
fn ray_normalization_rejects_degenerate_inputs() {
    assert!(Ray2d::new(Vec2::ZERO, Vec2::ZERO).is_none());
    assert!(Ray2d::new(Vec2::ZERO, Vec2::new(f32::NAN, 1.0)).is_none());
    let r2 = Ray2d::new(Vec2::ZERO, Vec2::new(3.0, 4.0)).unwrap();
    assert_approx(r2.dir().length(), 1.0, 1e-6);

    assert!(Ray3d::new(Vec3::ZERO, Vec3::ZERO).is_none());
    assert!(Ray3d::new(Vec3::ZERO, Vec3::new(0.0, f32::INFINITY, 0.0)).is_none());
    let r3 = Ray3d::new(Vec3::ZERO, Vec3::new(0.0, 3.0, 4.0)).unwrap();
    assert_approx(r3.dir().length(), 1.0, 1e-6);
}

// ============================================================================
// 2D Analytic Narrowphase Tests
// ============================================================================

#[test]
fn dim2_circle_and_box_contacts_and_symmetry() {
    let c = Shape2d::circle(1.0);
    let b = Shape2d::box_half_extents(Vec2::new(2.0, 1.0));

    // Circle above box.
    let contact = analytic_contact_2d(
        &c,
        Pose2d::from_translation(Vec2::new(0.0, 1.75)),
        &b,
        Pose2d::IDENTITY,
    )
    .expect("circle should overlap box");
    assert_vec2_approx(contact.normal, Vec2::Y, 1e-5);
    assert_approx(contact.penetration_depth, 0.25, 1e-5);

    // Reversed order must flip normal.
    let flipped = analytic_contact_2d(
        &b,
        Pose2d::IDENTITY,
        &c,
        Pose2d::from_translation(Vec2::new(0.0, 1.75)),
    )
    .expect("box should overlap circle");
    assert_vec2_approx(flipped.normal, -Vec2::Y, 1e-5);
    assert_approx(flipped.penetration_depth, 0.25, 1e-5);

    // Rotated box (OBB) vs Circle.
    let rot_contact = analytic_contact_2d(
        &c,
        Pose2d::from_translation(Vec2::new(1.5, 0.0)),
        &Shape2d::box_half_extents(Vec2::splat(1.0)),
        Pose2d::new(Vec2::ZERO, FRAC_PI_4),
    )
    .expect("circle should hit rotated box corner");
    assert_vec2_approx(rot_contact.normal, Vec2::X, 1e-4);
    assert_approx(rot_contact.penetration_depth, 1.0 - (1.5 - 2.0f32.sqrt()), 1e-4);
}

#[test]
fn dim2_capsule_segment_and_convex_poly_contacts() {
    let cap = Shape2d::capsule(1.0, 0.5);
    let seg = Shape2d::segment(Vec2::new(-2.0, 0.0), Vec2::new(2.0, 0.0));

    // Segment vs Capsule.
    let sc = analytic_contact_2d(
        &seg,
        Pose2d::IDENTITY,
        &cap,
        Pose2d::from_translation(Vec2::new(0.0, 1.25)),
    )
    .expect("segment should hit capsule bottom cap");
    assert_vec2_approx(sc.normal, -Vec2::Y, 1e-5);
    assert_approx(sc.penetration_depth, 0.25, 1e-5);

    // Capsule vs Capsule.
    let cc = analytic_contact_2d(
        &cap,
        Pose2d::from_translation(Vec2::new(0.8, 0.0)),
        &cap,
        Pose2d::IDENTITY,
    )
    .expect("capsules should overlap");
    assert_vec2_approx(cc.normal, Vec2::X, 1e-5);
    assert_approx(cc.penetration_depth, 0.2, 1e-5);

    // ConvexPolygon vs ConvexPolygon (SAT).
    let tri = ConvexPolygon2d::from_ccw_vertices(vec![
        Vec2::new(-1.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(0.0, 1.5),
    ])
    .unwrap();
    let poly_shape = Shape2d::ConvexPolygon(tri);
    let box_shape = Shape2d::box_half_extents(Vec2::new(2.0, 0.5));
    let sat = analytic_contact_2d(
        &poly_shape,
        Pose2d::from_translation(Vec2::new(0.0, 0.3)),
        &box_shape,
        Pose2d::IDENTITY,
    )
    .expect("triangle should overlap box");
    assert_vec2_approx(sat.normal, Vec2::Y, 1e-5);
    assert_approx(sat.penetration_depth, 0.2, 1e-5);
}

#[test]
fn dim2_point_and_ray_queries() {
    let cap = Shape2d::capsule(1.0, 0.5);
    assert!(contains_point_shape_2d(&cap, Pose2d::IDENTITY, Vec2::new(0.0, 1.4)));
    assert!(!contains_point_shape_2d(&cap, Pose2d::IDENTITY, Vec2::new(0.0, 1.6)));

    let ray = Ray2d::new(Vec2::new(-5.0, 0.0), Vec2::X).unwrap();
    let hit = raycast_shape_2d(&cap, Pose2d::IDENTITY, ray, 10.0).unwrap();
    assert_approx(hit.distance, 4.5, 1e-5);
    assert_vec2_approx(hit.normal, -Vec2::X, 1e-5);

    let poly = Shape2d::ConvexPolygon(
        ConvexPolygon2d::from_ccw_vertices(vec![
            Vec2::new(-1.0, -1.0),
            Vec2::new(1.0, -1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(-1.0, 1.0),
        ])
        .unwrap(),
    );
    let poly_hit = raycast_shape_2d(&poly, Pose2d::IDENTITY, ray, 10.0).unwrap();
    assert_approx(poly_hit.distance, 4.0, 1e-5);
    assert_vec2_approx(poly_hit.normal, -Vec2::X, 1e-5);
}

// ============================================================================
// 3D Analytic Narrowphase Tests
// ============================================================================

#[test]
fn dim3_sphere_capsule_and_triangle_contacts() {
    let floor_tri = Shape3d::triangle(
        Vec3::new(-5.0, 0.0, -5.0),
        Vec3::new(-5.0, 0.0, 5.0),
        Vec3::new(5.0, 0.0, 0.0),
    );
    let sphere = Shape3d::sphere(1.0);
    let st = analytic_contact_3d(
        &sphere,
        Pose3d::from_translation(Vec3::new(0.0, 0.75, 0.0)),
        &floor_tri,
        Pose3d::IDENTITY,
    )
    .expect("sphere should touch floor triangle");
    assert_vec3_approx(st.normal, Vec3::Y, 1e-5);
    assert_approx(st.penetration_depth, 0.25, 1e-5);
    assert_eq!(st.feature_b, FeatureId::Face(0));

    // Capsule standing on floor triangle.
    let cap = Shape3d::capsule(1.0, 0.5);
    let ct = analytic_contact_3d(
        &cap,
        Pose3d::from_translation(Vec3::new(0.0, 1.3, 0.0)),
        &floor_tri,
        Pose3d::IDENTITY,
    )
    .expect("capsule should overlap floor triangle");
    assert_vec3_approx(ct.normal, Vec3::Y, 1e-5);
    assert_approx(ct.penetration_depth, 0.2, 1e-5);
}

#[test]
fn dim3_box_vs_box_obb_and_box_vs_triangle() {
    let box_a = Shape3d::box_half_extents(Vec3::splat(1.0));
    let box_b = Shape3d::box_half_extents(Vec3::splat(1.0));

    // AABB vs rotated OBB (45 deg around Y).
    let obb_contact = analytic_contact_3d(
        &box_a,
        Pose3d::from_translation(Vec3::new(2.2, 0.0, 0.0)),
        &box_b,
        Pose3d::new(Vec3::ZERO, Quat::from_rotation_y(FRAC_PI_4)),
    )
    .expect("AABB should overlap 45-deg OBB");
    assert_vec3_approx(obb_contact.normal, Vec3::X, 1e-4);
    assert_approx(obb_contact.penetration_depth, 1.0 + 2.0f32.sqrt() - 2.2, 1e-4);

    // Box vs Triangle (resting on floor triangle).
    let floor_tri = Shape3d::triangle(
        Vec3::new(-5.0, 0.0, -5.0),
        Vec3::new(-5.0, 0.0, 5.0),
        Vec3::new(5.0, 0.0, 0.0),
    );
    let bt = analytic_contact_3d(
        &box_a,
        Pose3d::from_translation(Vec3::new(0.0, 0.8, 0.0)),
        &floor_tri,
        Pose3d::IDENTITY,
    )
    .expect("box should overlap floor triangle");
    assert_vec3_approx(bt.normal, Vec3::Y, 1e-5);
    assert_approx(bt.penetration_depth, 0.2, 1e-5);
}

#[test]
fn dim3_capsule_vs_box_and_segment_vs_capsule() {
    let cap = Shape3d::capsule(1.0, 0.5);
    let bx = Shape3d::box_half_extents(Vec3::new(2.0, 1.0, 2.0));
    let cb = analytic_contact_3d(
        &cap,
        Pose3d::from_translation(Vec3::new(0.0, 2.3, 0.0)),
        &bx,
        Pose3d::IDENTITY,
    )
    .expect("capsule should overlap top of box");
    assert_vec3_approx(cb.normal, Vec3::Y, 1e-5);
    assert_approx(cb.penetration_depth, 0.2, 1e-5);

    let seg = Shape3d::segment(Vec3::new(-2.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0));
    let sc = analytic_contact_3d(
        &seg,
        Pose3d::from_translation(Vec3::new(0.0, 0.0, 0.3)),
        &cap,
        Pose3d::IDENTITY,
    )
    .expect("segment should penetrate capsule");
    assert_vec3_approx(sc.normal, Vec3::Z, 1e-5);
    assert_approx(sc.penetration_depth, 0.2, 1e-5);
}

#[test]
fn dim3_point_and_ray_queries() {
    let tri = Shape3d::triangle(
        Vec3::new(-2.0, 0.0, -2.0),
        Vec3::new(-2.0, 0.0, 2.0),
        Vec3::new(2.0, 0.0, 0.0),
    );
    let cp = closest_point_shape_3d(&tri, Pose3d::IDENTITY, Vec3::new(0.0, 3.0, 0.0)).unwrap();
    assert_vec3_approx(cp.point, Vec3::ZERO, 1e-5);
    assert_approx(cp.distance, 3.0, 1e-5);
    assert_eq!(cp.feature, FeatureId::Face(0));

    let ray = Ray3d::new(Vec3::new(0.0, 4.0, 0.0), -Vec3::Y).unwrap();
    let hit = raycast_shape_3d(&tri, Pose3d::IDENTITY, ray, 10.0).unwrap();
    assert_approx(hit.distance, 4.0, 1e-5);
    assert_vec3_approx(hit.normal, Vec3::Y, 1e-5);

    let cap = Shape3d::capsule(1.0, 0.5);
    let ray_x = Ray3d::new(Vec3::new(-5.0, 0.0, 0.0), Vec3::X).unwrap();
    let cap_hit = raycast_shape_3d(&cap, Pose3d::IDENTITY, ray_x, 10.0).unwrap();
    assert_approx(cap_hit.distance, 4.5, 1e-5);
    assert_vec3_approx(cap_hit.normal, -Vec3::X, 1e-5);
}
