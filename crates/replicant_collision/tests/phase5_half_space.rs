//! Phase 1 acceptance tests for infinite half-space colliders (`HalfSpace2d` & `HalfSpace3d`):
//! - Scale-aware normalization & invalid normal rejection (Layer 1 & Layer 3)
//! - Contact orientation & symmetry (`(Shape, HalfSpace)` vs `(HalfSpace, Shape)`)
//! - Completely-inside penetration & initial-overlap shape casts
//! - Unbounded registry lifecycle invariants (`insert`, `remove`, `set_shape`, `set_enabled`)
//! - Rotated half-spaces (2D & 3D)
//! - Global deterministic ordering across bounded + unbounded candidates
//! - Unbounded query shape dispatch (`overlap_shape`, `shape_cast`, `distance_query`)
//! - Unsupported pair exclusions (`HalfSpace` vs `HalfSpace` / `Tilemap` / `TriMesh`)
//! - Three-layer `Compound` validation (exact child index reporting + Layer 3 defensive guard)
//! - `OneWayPolicy` with `HalfSpace`
//! - Deterministic property-based tests (2D & 3D)

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};
use std::sync::Arc;

use glam::{Quat, Vec2, Vec3};
use replicant_collision::{
    Aabb2d, Aabb3d, ColliderDesc2d, ColliderDesc3d, ColliderMobility, CollisionWorld2d,
    CollisionWorld3d, ConvexHull3d, ConvexPolygon2d, EpaFailureReason, HalfSpace2d, HalfSpace3d,
    OneWayContext2d, OneWayContext3d, OneWayPolicy2d, OneWayPolicy3d, PenetrationStatus, Pose2d,
    Pose3d, QueryFilter, Ray2d, Ray3d, Shape2d, Shape3d, ShapeInstance2d, ShapeInstance3d,
    ShapeSource2d, ShapeSource3d, ShapeStore2d, ShapeStore3d, ShapeValidationError, SweepStatus,
    TilemapGridCollider2d, TriMeshCollider3d, closest_point_shape_2d, closest_point_shape_3d,
    contains_point_shape_2d, contains_point_shape_3d, distance_2d, distance_3d,
    half_space_overlaps_aabb_2d, half_space_overlaps_aabb_3d, penetration_2d, penetration_3d,
    raycast_shape_2d, raycast_shape_3d, sweep_2d, sweep_3d,
};

// ============================================================================
// P0: Scale-Aware Normalization & Invalid Normal Rejection
// ============================================================================

#[test]
fn half_space_scale_aware_normalization_and_invalid_normals() {
    // 2D invalid normals
    for bad in [
        Vec2::ZERO,
        Vec2::new(1e-20, -1e-20),
        Vec2::NAN,
        Vec2::new(f32::NAN, 1.0),
        Vec2::INFINITY,
        Vec2::NEG_INFINITY,
    ] {
        assert!(HalfSpace2d::new(bad).is_none());
        assert!(Shape2d::half_space(bad).is_none());
        let raw = HalfSpace2d { normal: bad };
        assert!(!raw.is_valid());
        assert!(raw.world_normal(&Pose2d::IDENTITY).is_none());
    }

    // 3D invalid normals
    for bad in [
        Vec3::ZERO,
        Vec3::new(1e-20, 0.0, -1e-20),
        Vec3::NAN,
        Vec3::new(0.0, f32::NAN, 1.0),
        Vec3::INFINITY,
        Vec3::NEG_INFINITY,
    ] {
        assert!(HalfSpace3d::new(bad).is_none());
        assert!(Shape3d::half_space(bad).is_none());
        let raw = HalfSpace3d { normal: bad };
        assert!(!raw.is_valid());
        assert!(raw.world_normal(&Pose3d::IDENTITY).is_none());
    }

    // Large finite normals (1e30 would overflow length_squared() in f32)
    let hs2 = HalfSpace2d::new(Vec2::new(1e30, 1e30)).expect("large finite 2D normal");
    assert!((hs2.normal.length() - 1.0).abs() < 1e-5);
    assert!((hs2.normal - Vec2::splat(std::f32::consts::FRAC_1_SQRT_2)).length() < 1e-5);

    let hs3 = HalfSpace3d::new(Vec3::new(1e30, -1e30, 1e30)).expect("large finite 3D normal");
    assert!((hs3.normal.length() - 1.0).abs() < 1e-5);
    let expected3 = Vec3::new(1.0, -1.0, 1.0).normalize();
    assert!((hs3.normal - expected3).length() < 1e-5);

    // Small-but-valid finite normals (1e-10)
    let small2 = HalfSpace2d::new(Vec2::new(0.0, 1e-10)).expect("small valid 2D normal");
    assert!((small2.normal - Vec2::Y).length() < 1e-5);
    let small3 = HalfSpace3d::new(Vec3::new(0.0, 0.0, -1e-10)).expect("small valid 3D normal");
    assert!((small3.normal - Vec3::NEG_Z).length() < 1e-5);

    // support_world returns None for HalfSpace
    assert!(Shape2d::HalfSpace(hs2).support_world(Pose2d::IDENTITY, Vec2::Y).is_none());
    assert!(Shape3d::HalfSpace(hs3).support_world(Pose3d::IDENTITY, Vec3::Y).is_none());
}

#[test]
fn invalid_deserialized_half_space_is_rejected_safely_in_worlds() {
    // 2D
    let mut world2 = CollisionWorld2d::new();
    let bad_hs2 = Shape2d::HalfSpace(HalfSpace2d { normal: Vec2::ZERO });
    assert_eq!(
        world2.try_insert_collider(ColliderDesc2d::new(bad_hs2.clone(), Pose2d::IDENTITY)),
        Err(ShapeValidationError::InvalidHalfSpaceNormal)
    );
    // Infallible insert_collider must never panic and must keep invalid half-space out of unbounded.
    let bad_h2 = world2.insert_collider(ColliderDesc2d::new(bad_hs2, Pose2d::IDENTITY));
    let box_h2 = world2.insert_collider(ColliderDesc2d::new(
        Shape2d::box_half_extents(Vec2::ONE),
        Pose2d::IDENTITY,
    ));
    world2.flush_static_bvh();
    assert!(world2.unbounded_colliders().is_empty());
    assert_eq!(
        world2.validate_collider(bad_h2),
        Err(ShapeValidationError::InvalidHalfSpaceNormal)
    );
    assert_eq!(
        world2.overlap_pair(box_h2, bad_h2),
        PenetrationStatus::Failed(EpaFailureReason::InvalidGeometry)
    );
    assert!(!world2.contains_point(Vec2::new(0.0, -50.0), QueryFilter::ALL));

    // 3D
    let mut world3 = CollisionWorld3d::new();
    let bad_hs3 = Shape3d::HalfSpace(HalfSpace3d { normal: Vec3::NAN });
    assert_eq!(
        world3.try_insert_collider(ColliderDesc3d::new(bad_hs3.clone(), Pose3d::IDENTITY)),
        Err(ShapeValidationError::InvalidHalfSpaceNormal)
    );
    let bad_h3 = world3.insert_collider(ColliderDesc3d::new(bad_hs3, Pose3d::IDENTITY));
    let box_h3 = world3.insert_collider(ColliderDesc3d::new(
        Shape3d::box_half_extents(Vec3::ONE),
        Pose3d::IDENTITY,
    ));
    world3.flush_static_bvh();
    assert!(world3.unbounded_colliders().is_empty());
    assert_eq!(
        world3.overlap_pair(box_h3, bad_h3),
        PenetrationStatus::Failed(EpaFailureReason::InvalidGeometry)
    );
}

// ============================================================================
// P0: Contact Orientation, Symmetry, and Completely-Inside Penetration
// ============================================================================

#[test]
fn dim2_contact_orientation_symmetry_and_deep_penetration() {
    let plane = Shape2d::half_space(Vec2::Y).unwrap();
    let plane_pose = Pose2d::from_translation(Vec2::new(0.0, -10.0));

    // Box partially penetrating plane y <= -10
    let box_shape = Shape2d::box_half_extents(Vec2::new(2.0, 2.0));
    let box_pose = Pose2d::from_translation(Vec2::new(50.0, -9.0)); // bottom at -11 => depth 1

    let ab = penetration_2d(&box_shape, box_pose, &plane, plane_pose);
    let ba = penetration_2d(&plane, plane_pose, &box_shape, box_pose);

    let PenetrationStatus::Penetrating(m_ab) = ab else {
        panic!("expected penetration for (Box, HalfSpace)");
    };
    let PenetrationStatus::Penetrating(m_ba) = ba else {
        panic!("expected penetration for (HalfSpace, Box)");
    };
    let c_ab = m_ab.deepest().unwrap();
    let c_ba = m_ba.deepest().unwrap();

    assert!((c_ab.penetration_depth - 1.0).abs() < 1e-4);
    assert!((c_ab.normal - Vec2::Y).length() < 1e-4); // B -> A pushes Box upward (+Y)
    assert!((c_ba.penetration_depth - 1.0).abs() < 1e-4);
    assert!((c_ba.normal - Vec2::NEG_Y).length() < 1e-4); // Inverted for (HalfSpace, Box)
    assert_eq!(c_ab.feature_a, c_ba.feature_b);
    assert_eq!(c_ab.feature_b, c_ba.feature_a);

    // Circle completely inside half-space (center at y = -20, radius = 1.5 => bottom at -21.5 => depth 11.5)
    let circle = Shape2d::circle(1.5);
    let circle_pose = Pose2d::from_translation(Vec2::new(-500.0, -20.0));
    let PenetrationStatus::Penetrating(m_c) =
        penetration_2d(&circle, circle_pose, &plane, plane_pose)
    else {
        panic!("expected deep penetration for circle inside half-space");
    };
    let cc = m_c.deepest().unwrap();
    assert!((cc.penetration_depth - 11.5).abs() < 1e-4);
    assert!((cc.normal - Vec2::Y).length() < 1e-4);
    assert!((cc.point - Vec2::new(-500.0, -21.5)).length() < 1e-4);

    // ConvexPolygon separated above plane
    let tri = Shape2d::ConvexPolygon(
        ConvexPolygon2d::from_ccw_vertices(vec![
            Vec2::new(-1.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 2.0),
        ])
        .unwrap(),
    );
    assert_eq!(
        penetration_2d(
            &tri,
            Pose2d::from_translation(Vec2::new(0.0, -9.5)),
            &plane,
            plane_pose
        ),
        PenetrationStatus::Separated
    );
}

#[test]
fn dim3_contact_orientation_symmetry_and_deep_penetration() {
    let plane = Shape3d::half_space(Vec3::Y).unwrap();
    let plane_pose = Pose3d::from_translation(Vec3::new(0.0, 0.0, 0.0));

    let box_shape = Shape3d::box_half_extents(Vec3::splat(1.0));
    let box_pose = Pose3d::from_translation(Vec3::new(100.0, 0.25, -200.0)); // bottom at -0.75 => depth 0.75

    let PenetrationStatus::Penetrating(m_ab) =
        penetration_3d(&box_shape, box_pose, &plane, plane_pose)
    else {
        panic!("expected penetration for (Box3d, HalfSpace3d)");
    };
    let PenetrationStatus::Penetrating(m_ba) =
        penetration_3d(&plane, plane_pose, &box_shape, box_pose)
    else {
        panic!("expected penetration for (HalfSpace3d, Box3d)");
    };
    let c_ab = m_ab.deepest().unwrap();
    let c_ba = m_ba.deepest().unwrap();

    assert!((c_ab.penetration_depth - 0.75).abs() < 1e-4);
    assert!((c_ab.normal - Vec3::Y).length() < 1e-4);
    assert!((c_ba.penetration_depth - 0.75).abs() < 1e-4);
    assert!((c_ba.normal - Vec3::NEG_Y).length() < 1e-4);
    assert_eq!(c_ab.feature_a, c_ba.feature_b);
    assert_eq!(c_ab.feature_b, c_ba.feature_a);

    // Sphere completely inside half-space
    let sphere = Shape3d::sphere(2.0);
    let sphere_pose = Pose3d::from_translation(Vec3::new(10.0, -5.0, 10.0)); // bottom at -7 => depth 7
    let PenetrationStatus::Penetrating(m_s) =
        penetration_3d(&sphere, sphere_pose, &plane, plane_pose)
    else {
        panic!("expected penetration for sphere inside half-space");
    };
    let cs = m_s.deepest().unwrap();
    assert!((cs.penetration_depth - 7.0).abs() < 1e-4);
    assert!((cs.normal - Vec3::Y).length() < 1e-4);
    assert!((cs.point - Vec3::new(10.0, -7.0, 10.0)).length() < 1e-4);

    // ConvexHull penetrating
    let hull = Shape3d::ConvexHull(
        ConvexHull3d::from_points(vec![
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, -1.0, 1.0),
        ])
        .unwrap(),
    );
    let PenetrationStatus::Penetrating(m_h) = penetration_3d(
        &hull,
        Pose3d::from_translation(Vec3::new(0.0, 0.5, 0.0)),
        &plane,
        plane_pose,
    ) else {
        panic!("expected penetration for hull vs half-space");
    };
    assert!((m_h.deepest().unwrap().penetration_depth - 0.5).abs() < 1e-4);
}

// ============================================================================
// P0: Sweeps (Forward Hit, InitialOverlap, Miss, Symmetry)
// ============================================================================

#[test]
fn dim2_and_dim3_half_space_sweeps() {
    // 2D
    let plane2 = Shape2d::half_space(Vec2::Y).unwrap();
    let plane2_pose = Pose2d::from_translation(Vec2::new(0.0, 0.0));
    let circle = Shape2d::circle(1.0);

    // Forward hit: center at y = 5, bottom at y = 4, delta = (0, -8) => toi = 0.5
    let hit = sweep_2d(
        &circle,
        Pose2d::from_translation(Vec2::new(3.0, 5.0)),
        Vec2::new(0.0, -8.0),
        &plane2,
        plane2_pose,
    );
    assert_eq!(hit.status, SweepStatus::Hit);
    assert!((hit.toi - 0.5).abs() < 1e-5);
    assert!((hit.normal - Vec2::Y).length() < 1e-5);
    assert!((hit.point - Vec2::new(3.0, 0.0)).length() < 1e-4);

    // Initial overlap: center at y = 0.5, bottom at -0.5
    let init = sweep_2d(
        &circle,
        Pose2d::from_translation(Vec2::new(0.0, 0.5)),
        Vec2::new(0.0, -2.0),
        &plane2,
        plane2_pose,
    );
    assert_eq!(init.status, SweepStatus::InitialOverlap);
    assert_eq!(init.toi, 0.0);

    // Miss: moving away
    let miss = sweep_2d(
        &circle,
        Pose2d::from_translation(Vec2::new(0.0, 5.0)),
        Vec2::new(0.0, 10.0),
        &plane2,
        plane2_pose,
    );
    assert_eq!(miss.status, SweepStatus::Miss);

    // Symmetric sweep: HalfSpace moving upward into static circle
    let sym = sweep_2d(
        &plane2,
        plane2_pose,
        Vec2::new(0.0, 8.0),
        &circle,
        Pose2d::from_translation(Vec2::new(3.0, 5.0)),
    );
    assert_eq!(sym.status, SweepStatus::Hit);
    assert!((sym.toi - 0.5).abs() < 1e-5);
    assert!((sym.normal - Vec2::NEG_Y).length() < 1e-5);

    // 3D
    let plane3 = Shape3d::half_space(Vec3::Y).unwrap();
    let plane3_pose = Pose3d::IDENTITY;
    let sphere = Shape3d::sphere(1.0);

    let hit3 = sweep_3d(
        &sphere,
        Pose3d::from_translation(Vec3::new(0.0, 3.0, 0.0)),
        Vec3::new(0.0, -4.0, 0.0),
        &plane3,
        plane3_pose,
    );
    assert_eq!(hit3.status, SweepStatus::Hit);
    assert!((hit3.toi - 0.5).abs() < 1e-5);
    assert!((hit3.normal - Vec3::Y).length() < 1e-5);

    let init3 = sweep_3d(
        &sphere,
        Pose3d::from_translation(Vec3::new(0.0, 0.0, 0.0)),
        Vec3::new(0.0, -4.0, 0.0),
        &plane3,
        plane3_pose,
    );
    assert_eq!(init3.status, SweepStatus::InitialOverlap);
    assert_eq!(init3.toi, 0.0);
}

// ============================================================================
// P1: Unbounded Registry Lifecycle Invariants
// ============================================================================

#[test]
fn unbounded_registry_lifecycle_invariants_2d_and_3d() {
    // 2D
    let mut w2 = CollisionWorld2d::new();
    let h = w2
        .try_insert_collider(ColliderDesc2d::new(
            Shape2d::half_space(Vec2::Y).unwrap(),
            Pose2d::IDENTITY,
        ))
        .unwrap();
    w2.flush_static_bvh();
    assert_eq!(w2.unbounded_colliders(), &[h]);
    assert!(w2.contains_point(Vec2::new(10_000.0, -1.0), QueryFilter::ALL));

    // Disable -> removed from unbounded
    assert!(w2.set_enabled(h, false));
    assert!(w2.unbounded_colliders().is_empty());
    assert!(!w2.contains_point(Vec2::new(0.0, -1.0), QueryFilter::ALL));

    // Re-enable -> back in unbounded
    assert!(w2.set_enabled(h, true));
    assert_eq!(w2.unbounded_colliders(), &[h]);

    // Transition HalfSpace -> Box via try_set_shape
    assert_eq!(
        w2.try_set_shape(
            h,
            ShapeSource2d::Inline(Shape2d::box_half_extents(Vec2::ONE))
        ),
        Ok(true)
    );
    w2.flush_static_bvh();
    assert!(w2.unbounded_colliders().is_empty());
    assert!(!w2.contains_point(Vec2::new(10_000.0, -1.0), QueryFilter::ALL));
    assert!(w2.contains_point(Vec2::new(0.5, 0.5), QueryFilter::ALL));

    // Transition Box -> HalfSpace via try_set_shape
    assert_eq!(
        w2.try_set_shape(
            h,
            ShapeSource2d::Inline(Shape2d::half_space(Vec2::Y).unwrap())
        ),
        Ok(true)
    );
    w2.flush_static_bvh();
    assert_eq!(w2.unbounded_colliders(), &[h]);
    assert!(w2.contains_point(Vec2::new(10_000.0, -1.0), QueryFilter::ALL));
    assert!(!w2.contains_point(Vec2::new(0.5, 0.5), QueryFilter::ALL));

    // Kinematic Box -> HalfSpace -> remove (ensuring dynamic tree proxy cleanup)
    let mut k_desc = ColliderDesc2d::new(
        Shape2d::box_half_extents(Vec2::ONE),
        Pose2d::from_translation(Vec2::new(0.0, 10.0)),
    );
    k_desc.mobility = ColliderMobility::Kinematic;
    let kh = w2.try_insert_collider(k_desc).unwrap();
    assert_eq!(w2.unbounded_colliders().len(), 1);
    assert!(w2.set_shape(
        kh,
        ShapeSource2d::Inline(Shape2d::half_space(Vec2::NEG_Y).unwrap())
    ));
    assert_eq!(w2.unbounded_colliders().len(), 2);
    assert!(w2.remove_collider(kh).is_some());
    assert_eq!(w2.unbounded_colliders(), &[h]);
    assert!(w2.remove_collider(h).is_some());
    assert!(w2.unbounded_colliders().is_empty());

    // 3D mirror
    let mut w3 = CollisionWorld3d::new();
    let h3 = w3
        .try_insert_collider(ColliderDesc3d::new(
            Shape3d::half_space(Vec3::Y).unwrap(),
            Pose3d::IDENTITY,
        ))
        .unwrap();
    w3.flush_static_bvh();
    assert_eq!(w3.unbounded_colliders(), &[h3]);
    assert!(w3.set_enabled(h3, false));
    assert!(w3.unbounded_colliders().is_empty());
    assert!(w3.set_enabled(h3, true));
    assert_eq!(w3.unbounded_colliders(), &[h3]);
    assert_eq!(
        w3.try_set_shape(
            h3,
            ShapeSource3d::Inline(Shape3d::box_half_extents(Vec3::ONE))
        ),
        Ok(true)
    );
    w3.flush_static_bvh();
    assert!(w3.unbounded_colliders().is_empty());
    assert!(w3.remove_collider(h3).is_some());
    assert!(w3.unbounded_colliders().is_empty());
}

// ============================================================================
// P1: Rotated Half-Space, Analytic Queries, and Deterministic Ordering
// ============================================================================

#[test]
fn rotated_half_space_queries_2d_and_3d() {
    // 2D rotated 90 deg CCW: local +Y -> world -X (inside is x >= 10)
    let hs2 = Shape2d::half_space(Vec2::Y).unwrap();
    let pose2 = Pose2d::new(Vec2::new(10.0, 0.0), FRAC_PI_2);
    assert!(contains_point_shape_2d(&hs2, pose2, Vec2::new(12.0, 99.0)));
    assert!(!contains_point_shape_2d(&hs2, pose2, Vec2::new(8.0, 99.0)));

    let cp2 = closest_point_shape_2d(&hs2, pose2, Vec2::new(6.0, 5.0)).unwrap();
    assert!(!cp2.is_inside);
    assert!((cp2.distance - 4.0).abs() < 1e-4);
    assert!((cp2.point - Vec2::new(10.0, 5.0)).length() < 1e-4);

    // Raycast from outside (x = 2 -> +X) hits plane at x = 10, dist = 8
    let ray2 = Ray2d::new(Vec2::new(2.0, 5.0), Vec2::X).unwrap();
    let rhit2 = raycast_shape_2d(&hs2, pose2, ray2, 20.0).unwrap();
    assert!((rhit2.distance - 8.0).abs() < 1e-4);
    assert!((rhit2.normal - Vec2::NEG_X).length() < 1e-4);

    // Raycast starting inside returns immediate hit at distance 0
    let ray2_in = Ray2d::new(Vec2::new(15.0, 0.0), Vec2::NEG_X).unwrap();
    let rhit2_in = raycast_shape_2d(&hs2, pose2, ray2_in, 20.0).unwrap();
    assert_eq!(rhit2_in.distance, 0.0);

    // AABB overlap
    let Shape2d::HalfSpace(hs2_raw) = hs2 else { unreachable!() };
    assert!(half_space_overlaps_aabb_2d(
        hs2_raw,
        pose2,
        Aabb2d::from_center_half_extents(Vec2::new(9.5, 0.0), Vec2::ONE)
    ));
    assert!(!half_space_overlaps_aabb_2d(
        hs2_raw,
        pose2,
        Aabb2d::from_center_half_extents(Vec2::new(8.0, 0.0), Vec2::ONE)
    ));

    // 3D rotated 90 deg around Z: local +Y -> world -X (inside is x >= 10)
    let hs3 = Shape3d::half_space(Vec3::Y).unwrap();
    let pose3 = Pose3d::new(Vec3::new(10.0, 0.0, 0.0), Quat::from_rotation_z(FRAC_PI_2));
    assert!(contains_point_shape_3d(&hs3, pose3, Vec3::new(12.0, 0.0, -50.0)));
    assert!(!contains_point_shape_3d(&hs3, pose3, Vec3::new(8.0, 0.0, -50.0)));

    let cp3 = closest_point_shape_3d(&hs3, pose3, Vec3::new(6.0, 5.0, 3.0)).unwrap();
    assert!(!cp3.is_inside);
    assert!((cp3.distance - 4.0).abs() < 1e-4);
    assert!((cp3.point - Vec3::new(10.0, 5.0, 3.0)).length() < 1e-4);

    let ray3 = Ray3d::new(Vec3::new(2.0, 5.0, 3.0), Vec3::X).unwrap();
    let rhit3 = raycast_shape_3d(&hs3, pose3, ray3, 20.0).unwrap();
    assert!((rhit3.distance - 8.0).abs() < 1e-4);
    assert!((rhit3.normal - Vec3::NEG_X).length() < 1e-4);

    let Shape3d::HalfSpace(hs3_raw) = hs3 else { unreachable!() };
    assert!(half_space_overlaps_aabb_3d(
        hs3_raw,
        pose3,
        Aabb3d::from_center_half_extents(Vec3::new(9.5, 0.0, 0.0), Vec3::ONE)
    ));
    assert!(!half_space_overlaps_aabb_3d(
        hs3_raw,
        pose3,
        Aabb3d::from_center_half_extents(Vec3::new(8.0, 0.0, 0.0), Vec3::ONE)
    ));
}

#[test]
fn global_deterministic_ordering_bounded_and_unbounded() {
    let mut world = CollisionWorld2d::new();
    // All three surfaces lie at y = 0 (same distance = 5 from y = 5)
    let h_plane_1 = world
        .try_insert_collider(ColliderDesc2d::new(
            Shape2d::half_space(Vec2::Y).unwrap(),
            Pose2d::IDENTITY,
        ))
        .unwrap();
    let h_box = world
        .try_insert_collider(ColliderDesc2d::new(
            Shape2d::box_half_extents(Vec2::new(5.0, 1.0)),
            Pose2d::from_translation(Vec2::new(0.0, -1.0)), // top at y = 0
        ))
        .unwrap();
    let h_plane_2 = world
        .try_insert_collider(ColliderDesc2d::new(
            Shape2d::half_space(Vec2::Y).unwrap(),
            Pose2d::IDENTITY,
        ))
        .unwrap();
    world.flush_static_bvh();

    // Raycast tie-break must pick smallest ColliderHandle (h_plane_1)
    let ray = Ray2d::new(Vec2::new(0.0, 5.0), Vec2::NEG_Y).unwrap();
    let best = world.raycast(ray, 20.0, QueryFilter::ALL).unwrap();
    assert_eq!(best.collider, h_plane_1);

    let mut all_rays = Vec::new();
    world.raycast_all(ray, 20.0, QueryFilter::ALL, &mut all_rays);
    let ids: Vec<_> = all_rays.iter().map(|h| h.collider).collect();
    assert_eq!(ids, vec![h_plane_1, h_box, h_plane_2]);

    // Shape cast tie-break
    let mut all_sweeps = Vec::new();
    world.shape_cast_all(
        &Shape2d::circle(1.0),
        Pose2d::from_translation(Vec2::new(0.0, 5.0)),
        Vec2::new(0.0, -10.0),
        QueryFilter::ALL,
        None,
        &mut all_sweeps,
    );
    let sweep_ids: Vec<_> = all_sweeps.iter().map(|h| h.collider).collect();
    assert_eq!(sweep_ids, vec![h_plane_1, h_box, h_plane_2]);

    // Overlap AABB returns deterministically sorted handles
    let mut aabb_hits = Vec::new();
    world.overlap_aabb(
        Aabb2d::from_center_half_extents(Vec2::new(0.0, 0.0), Vec2::ONE),
        QueryFilter::ALL,
        &mut aabb_hits,
    );
    assert_eq!(aabb_hits, vec![h_plane_1, h_box, h_plane_2]);

    // Distance query (circle at y = 5, radius 1 => distance = 4 to all three)
    let (dist_h, dist_res) = world
        .distance_query(
            &Shape2d::circle(1.0),
            Pose2d::from_translation(Vec2::new(0.0, 5.0)),
            10.0,
            QueryFilter::ALL,
        )
        .unwrap();
    assert_eq!(dist_h, h_plane_1);
    assert!((dist_res.distance - 4.0).abs() < 1e-4);
}

// ============================================================================
// P1: Unbounded Query Path & Unsupported Pair Exclusions
// ============================================================================

#[test]
fn unbounded_query_shape_iterates_bounded_and_skips_unsupported_pairs() {
    // 2D world with: bounded box inside, bounded box outside, another HalfSpace, and a Tilemap
    let mut w2 = CollisionWorld2d::new();
    let box_inside = w2
        .try_insert_collider(ColliderDesc2d::new(
            Shape2d::box_half_extents(Vec2::ONE),
            Pose2d::from_translation(Vec2::new(0.0, -5.0)),
        ))
        .unwrap();
    let box_outside = w2
        .try_insert_collider(ColliderDesc2d::new(
            Shape2d::box_half_extents(Vec2::ONE),
            Pose2d::from_translation(Vec2::new(0.0, 5.0)),
        ))
        .unwrap();
    let other_plane = w2
        .try_insert_collider(ColliderDesc2d::new(
            Shape2d::half_space(Vec2::NEG_Y).unwrap(),
            Pose2d::from_translation(Vec2::new(0.0, -2.0)),
        ))
        .unwrap();
    let tilemap = Arc::new(TilemapGridCollider2d::from_solid_grid(
        1,
        1,
        Vec2::ONE,
        Vec2::new(0.0, -5.0),
        vec![true],
    ));
    let tm_handle = w2
        .try_insert_collider(ColliderDesc2d::new(
            Shape2d::Tilemap(tilemap.clone()),
            Pose2d::IDENTITY,
        ))
        .unwrap();
    w2.flush_static_bvh();

    let query_plane = Shape2d::half_space(Vec2::Y).unwrap();
    let mut overlaps = Vec::new();
    w2.overlap_shape(&query_plane, Pose2d::IDENTITY, QueryFilter::ALL, &mut overlaps);
    assert_eq!(overlaps, vec![box_inside]);

    // Unsupported pairs directly return Separated / None / Miss
    assert_eq!(
        penetration_2d(&query_plane, Pose2d::IDENTITY, &query_plane, Pose2d::IDENTITY),
        PenetrationStatus::Separated
    );
    assert_eq!(
        penetration_2d(
            &query_plane,
            Pose2d::IDENTITY,
            &Shape2d::Tilemap(tilemap.clone()),
            Pose2d::IDENTITY
        ),
        PenetrationStatus::Separated
    );
    assert_eq!(
        w2.overlap_pair(other_plane, tm_handle),
        PenetrationStatus::Separated
    );
    assert!(distance_2d(&query_plane, Pose2d::IDENTITY, &query_plane, Pose2d::IDENTITY).is_none());
    assert_eq!(
        sweep_2d(
            &query_plane,
            Pose2d::IDENTITY,
            Vec2::Y,
            &Shape2d::Tilemap(tilemap),
            Pose2d::IDENTITY
        )
        .status,
        SweepStatus::Miss
    );

    // Distance query with HalfSpace finds box_inside at distance 0.0 (or box_outside if excluded)
    let (dh, dres) = w2
        .distance_query(
            &query_plane,
            Pose2d::IDENTITY,
            10.0,
            QueryFilter::ALL.excluding_collider(box_inside),
        )
        .unwrap();
    assert_eq!(dh, box_outside);
    assert!((dres.distance - 4.0).abs() < 1e-4);

    // 3D mirror with TriMesh
    let mut w3 = CollisionWorld3d::new();
    let s_in = w3
        .try_insert_collider(ColliderDesc3d::new(
            Shape3d::sphere(1.0),
            Pose3d::from_translation(Vec3::new(0.0, -3.0, 0.0)),
        ))
        .unwrap();
    let _other_hs3 = w3
        .try_insert_collider(ColliderDesc3d::new(
            Shape3d::half_space(Vec3::NEG_Y).unwrap(),
            Pose3d::IDENTITY,
        ))
        .unwrap();
    let mesh = Arc::new(TriMeshCollider3d::from_mesh(
        vec![
            Vec3::new(-1.0, -3.0, -1.0),
            Vec3::new(1.0, -3.0, -1.0),
            Vec3::new(0.0, -3.0, 1.0),
        ],
        vec![[0, 1, 2]],
    ));
    let _tm3 = w3
        .try_insert_collider(ColliderDesc3d::new(
            Shape3d::TriMesh(mesh.clone()),
            Pose3d::IDENTITY,
        ))
        .unwrap();
    w3.flush_static_bvh();

    let q3 = Shape3d::half_space(Vec3::Y).unwrap();
    let mut ov3 = Vec::new();
    w3.overlap_shape(&q3, Pose3d::IDENTITY, QueryFilter::ALL, &mut ov3);
    assert_eq!(ov3, vec![s_in]);
    assert_eq!(
        penetration_3d(&q3, Pose3d::IDENTITY, &Shape3d::TriMesh(mesh.clone()), Pose3d::IDENTITY),
        PenetrationStatus::Separated
    );
    assert!(distance_3d(&q3, Pose3d::IDENTITY, &Shape3d::TriMesh(mesh), Pose3d::IDENTITY).is_none());
}

// ============================================================================
// P1: Three-Layer Compound Validation
// ============================================================================

#[test]
fn compound_containing_half_space_rejected_across_validation_layers() {
    // Layer 1 (2D): ShapeStore::try_insert reports exact child_index
    let mut store2 = ShapeStore2d::new();
    let c0 = store2.try_insert(Shape2d::circle(1.0)).unwrap();
    let c1_hs = store2
        .try_insert(Shape2d::half_space(Vec2::Y).unwrap())
        .unwrap();
    let bad_compound = Shape2d::Compound(vec![
        ShapeInstance2d {
            shape_id: c0,
            pose: Pose2d::IDENTITY,
        },
        ShapeInstance2d {
            shape_id: c1_hs,
            pose: Pose2d::IDENTITY,
        },
    ]);
    assert_eq!(
        store2.try_insert(bad_compound.clone()),
        Err(ShapeValidationError::UnboundedShapeInCompound { child_index: 1 })
    );

    // Layer 1 & Layer 3 in CollisionWorld2d
    let mut w2 = CollisionWorld2d::new();
    let wc0 = w2.shapes_mut().try_insert(Shape2d::circle(1.0)).unwrap();
    let wc1 = w2
        .shapes_mut()
        .try_insert(Shape2d::half_space(Vec2::Y).unwrap())
        .unwrap();
    let world_bad_compound = Shape2d::Compound(vec![
        ShapeInstance2d {
            shape_id: wc0,
            pose: Pose2d::IDENTITY,
        },
        ShapeInstance2d {
            shape_id: wc1,
            pose: Pose2d::IDENTITY,
        },
    ]);
    assert_eq!(
        w2.try_insert_collider(ColliderDesc2d::new(
            world_bad_compound.clone(),
            Pose2d::IDENTITY
        )),
        Err(ShapeValidationError::UnboundedShapeInCompound { child_index: 1 })
    );

    // Layer 3 defensive guard: if smuggled via infallible insert_collider,
    // it is excluded from broadphase and overlap_pair explicitly reports InvalidGeometry.
    let smuggled = w2.insert_collider(ColliderDesc2d::new(world_bad_compound, Pose2d::IDENTITY));
    let probe = w2
        .try_insert_collider(ColliderDesc2d::new(Shape2d::circle(1.0), Pose2d::IDENTITY))
        .unwrap();
    w2.flush_static_bvh();
    assert!(w2.unbounded_colliders().is_empty());
    assert_eq!(
        w2.overlap_pair(probe, smuggled),
        PenetrationStatus::Failed(EpaFailureReason::InvalidGeometry)
    );

    // 3D mirror
    let mut store3 = ShapeStore3d::new();
    let s0 = store3.try_insert(Shape3d::sphere(1.0)).unwrap();
    let s1 = store3
        .try_insert(Shape3d::half_space(Vec3::Y).unwrap())
        .unwrap();
    let bad_compound_3d = Shape3d::Compound(vec![
        ShapeInstance3d {
            shape_id: s0,
            pose: Pose3d::IDENTITY,
        },
        ShapeInstance3d {
            shape_id: s1,
            pose: Pose3d::IDENTITY,
        },
    ]);
    assert_eq!(
        store3.try_insert(bad_compound_3d),
        Err(ShapeValidationError::UnboundedShapeInCompound { child_index: 1 })
    );
}

// ============================================================================
// P1: OneWayPolicy with HalfSpace (2D & 3D)
// ============================================================================

#[test]
fn one_way_policy_works_consistently_with_half_space() {
    // 2D one-way floor half-space at y = 0, normal +Y
    let mut w2 = CollisionWorld2d::new();
    let mut desc2 = ColliderDesc2d::new(Shape2d::half_space(Vec2::Y).unwrap(), Pose2d::IDENTITY);
    desc2.one_way = Some(OneWayPolicy2d::new(Vec2::Y, 0.05));
    let floor2 = w2.try_insert_collider(desc2).unwrap();

    let circle = Shape2d::circle(0.5);
    // Approaching from above (bottom at y = 1.5, moving down by -3.0) -> accepted
    let ctx_accept = OneWayContext2d {
        start_support_point: Vec2::new(0.0, 1.5),
        motion_delta: Vec2::new(0.0, -3.0),
        drop_through: false,
        was_penetrating: false,
    };
    let hit = w2.shape_cast(
        &circle,
        Pose2d::from_translation(Vec2::new(0.0, 2.0)),
        Vec2::new(0.0, -3.0),
        QueryFilter::ALL,
        Some(&ctx_accept),
    );
    assert_eq!(hit.map(|h| h.collider), Some(floor2));

    // Approaching from below -> rejected
    let ctx_reject = OneWayContext2d {
        start_support_point: Vec2::new(0.0, -2.0),
        motion_delta: Vec2::new(0.0, 4.0),
        drop_through: false,
        was_penetrating: false,
    };
    let miss = w2.shape_cast(
        &circle,
        Pose2d::from_translation(Vec2::new(0.0, -2.0)),
        Vec2::new(0.0, 4.0),
        QueryFilter::ALL,
        Some(&ctx_reject),
    );
    assert!(miss.is_none());

    // 3D one-way floor half-space at y = 0, normal +Y
    let mut w3 = CollisionWorld3d::new();
    let mut desc3 = ColliderDesc3d::new(Shape3d::half_space(Vec3::Y).unwrap(), Pose3d::IDENTITY);
    desc3.one_way = Some(OneWayPolicy3d::new(Vec3::Y, 0.05));
    let floor3 = w3.try_insert_collider(desc3).unwrap();

    let sphere = Shape3d::sphere(0.5);
    let ctx3_accept = OneWayContext3d {
        start_support_point: Vec3::new(0.0, 1.5, 0.0),
        motion_delta: Vec3::new(0.0, -3.0, 0.0),
        drop_through: false,
        was_penetrating: false,
    };
    let hit3 = w3.shape_cast(
        &sphere,
        Pose3d::from_translation(Vec3::new(0.0, 2.0, 0.0)),
        Vec3::new(0.0, -3.0, 0.0),
        QueryFilter::ALL,
        Some(&ctx3_accept),
    );
    assert_eq!(hit3.map(|h| h.collider), Some(floor3));

    let ctx3_reject = OneWayContext3d {
        start_support_point: Vec3::new(0.0, -2.0, 0.0),
        motion_delta: Vec3::new(0.0, 4.0, 0.0),
        drop_through: false,
        was_penetrating: false,
    };
    assert!(
        w3.shape_cast(
            &sphere,
            Pose3d::from_translation(Vec3::new(0.0, -2.0, 0.0)),
            Vec3::new(0.0, 4.0, 0.0),
            QueryFilter::ALL,
            Some(&ctx3_reject),
        )
        .is_none()
    );
}

// ============================================================================
// P2: Deterministic Property-Based Tests (2D & 3D)
// ============================================================================

#[test]
fn property_contains_and_closest_point_invariants_2d_and_3d() {
    // Simple deterministic LCG for reproducible property coverage
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next_f32 = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = ((state >> 40) as u32) as f32 / (1u32 << 24) as f32;
        bits * 2.0 - 1.0
    };

    for _ in 0..200 {
        let local_n2 = Vec2::new(next_f32() + 0.01, next_f32() - 0.02);
        let hs2 = HalfSpace2d::new(local_n2).unwrap();
        let shape2 = Shape2d::HalfSpace(hs2);
        let pose2 = Pose2d::new(
            Vec2::new(next_f32() * 50.0, next_f32() * 50.0),
            next_f32() * FRAC_PI_4 * 4.0,
        );
        let n2 = hs2.world_normal(&pose2).unwrap();
        let pt2 = Vec2::new(next_f32() * 100.0, next_f32() * 100.0);
        let d2 = HalfSpace2d::signed_distance_world(pose2.translation, n2, pt2);

        assert_eq!(contains_point_shape_2d(&shape2, pose2, pt2), d2 <= 0.0);
        let cp2 = closest_point_shape_2d(&shape2, pose2, pt2).unwrap();
        assert_eq!(cp2.is_inside, d2 <= 0.0);
        if d2 > 0.0 {
            assert!((cp2.distance - d2).abs() < 1e-3);
            let plane_err =
                HalfSpace2d::signed_distance_world(pose2.translation, n2, cp2.point).abs();
            assert!(plane_err < 1e-3, "2D closest point not on plane: {plane_err}");
        } else {
            assert_eq!(cp2.distance, 0.0);
            assert_eq!(cp2.point, pt2);
        }

        // 3D
        let local_n3 = Vec3::new(next_f32() + 0.01, next_f32() - 0.02, next_f32() + 0.03);
        let hs3 = HalfSpace3d::new(local_n3).unwrap();
        let shape3 = Shape3d::HalfSpace(hs3);
        let rot3 = Quat::from_euler(
            glam::EulerRot::XYZ,
            next_f32() * 3.0,
            next_f32() * 3.0,
            next_f32() * 3.0,
        );
        let pose3 = Pose3d::new(
            Vec3::new(next_f32() * 50.0, next_f32() * 50.0, next_f32() * 50.0),
            rot3,
        );
        let n3 = hs3.world_normal(&pose3).unwrap();
        let pt3 = Vec3::new(next_f32() * 100.0, next_f32() * 100.0, next_f32() * 100.0);
        let d3 = HalfSpace3d::signed_distance_world(pose3.translation, n3, pt3);

        assert_eq!(contains_point_shape_3d(&shape3, pose3, pt3), d3 <= 0.0);
        let cp3 = closest_point_shape_3d(&shape3, pose3, pt3).unwrap();
        assert_eq!(cp3.is_inside, d3 <= 0.0);
        if d3 > 0.0 {
            assert!((cp3.distance - d3).abs() < 1e-3);
            let plane_err =
                HalfSpace3d::signed_distance_world(pose3.translation, n3, cp3.point).abs();
            assert!(plane_err < 1e-3, "3D closest point not on plane: {plane_err}");
        } else {
            assert_eq!(cp3.distance, 0.0);
            assert_eq!(cp3.point, pt3);
        }
    }
}
