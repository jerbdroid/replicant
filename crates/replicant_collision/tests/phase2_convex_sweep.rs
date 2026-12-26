use std::f32::consts::FRAC_PI_4;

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

fn unit_tetrahedron_hull() -> Shape3d {
    Shape3d::ConvexHull(
        ConvexHull3d::from_points(vec![
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(0.0, -1.0, 1.0),
            Vec3::new(0.0, 1.0, 0.0),
        ])
        .unwrap(),
    )
}

// ============================================================================
// 2D GJK, EPA, Manifolds, and Sweeps
// ============================================================================

#[test]
fn dim2_gjk_distance_and_epa_penetration() {
    let poly = Shape2d::ConvexPolygon(
        ConvexPolygon2d::from_ccw_vertices(vec![
            Vec2::new(-1.0, -1.0),
            Vec2::new(1.0, -1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(-1.0, 1.0),
        ])
        .unwrap(),
    );
    let cap = Shape2d::capsule(0.5, 0.5);

    // Separated distance via GJK.
    let dist = distance_2d(
        &cap,
        Pose2d::from_translation(Vec2::new(3.0, 0.0)),
        &poly,
        Pose2d::IDENTITY,
    )
    .expect("shapes should be separated");
    assert_approx(dist.distance, 1.5, 1e-3);
    assert_vec2_approx(dist.normal, Vec2::X, 1e-3);

    // Overlapping penetration via GJK + EPA (Capsule vs ConvexPolygon uses GJK/EPA).
    let pen = gjk_epa_contact_2d(
        &cap,
        Pose2d::from_translation(Vec2::new(1.25, 0.0)),
        &poly,
        Pose2d::IDENTITY,
    );
    match pen {
        PenetrationStatus::Penetrating(c) => {
            assert_vec2_approx(c.normal, Vec2::X, 1e-3);
            assert_approx(c.penetration_depth, 0.25, 1e-3);
        }
        other => panic!("expected Penetrating, got {other:?}"),
    }
}

#[test]
fn dim2_epa_explicit_degenerate_simplex_failure() {
    let a = Shape2d::circle(1.0);
    let b = Shape2d::circle(1.0);
    let p = SupportPoint2d {
        p: Vec2::ZERO,
        a: Vec2::ZERO,
        b: Vec2::ZERO,
    };
    let res = epa_2d(&a, Pose2d::IDENTITY, &b, Pose2d::IDENTITY, [p, p, p]);
    assert_eq!(res, Err(EpaFailureReason::DegenerateSimplex));
}

#[test]
fn dim2_box_box_manifold_produces_two_contacts() {
    let floor = Shape2d::box_half_extents(Vec2::new(5.0, 1.0));
    let player = Shape2d::box_half_extents(Vec2::new(1.0, 1.0));
    let res = penetration_2d(
        &player,
        Pose2d::from_translation(Vec2::new(0.0, 1.8)),
        &floor,
        Pose2d::IDENTITY,
    );
    match res {
        PenetrationStatus::Penetrating(m) => {
            assert_eq!(m.len(), 2, "flat box-on-box should yield 2 manifold contacts");
            for c in m.as_slice() {
                assert_vec2_approx(c.normal, Vec2::Y, 1e-4);
                assert_approx(c.penetration_depth, 0.2, 1e-4);
            }
        }
        other => panic!("expected Penetrating, got {other:?}"),
    }
}

#[test]
fn dim2_sweep_hit_initial_overlap_miss_and_failed() {
    let circle = Shape2d::circle(0.5);
    let wall = Shape2d::box_half_extents(Vec2::new(1.0, 3.0));

    // Clean forward hit via Conservative Advancement.
    let hit = sweep_2d(
        &circle,
        Pose2d::from_translation(Vec2::new(-4.0, 0.0)),
        Vec2::new(10.0, 0.0),
        &wall,
        Pose2d::IDENTITY,
    );
    assert_eq!(hit.status, SweepStatus::Hit);
    // Distance from -4.0 to -1.5 is 2.5 out of 10.0 -> toi = 0.25.
    assert_approx(hit.toi, 0.25, 1e-3);
    assert_vec2_approx(hit.normal, -Vec2::X, 1e-3);

    // Initial overlap at t = 0 must NOT be reported as Hit.
    let overlap = sweep_2d(
        &circle,
        Pose2d::from_translation(Vec2::new(-1.2, 0.0)),
        Vec2::new(5.0, 0.0),
        &wall,
        Pose2d::IDENTITY,
    );
    assert_eq!(overlap.status, SweepStatus::InitialOverlap);
    assert_approx(overlap.toi, 0.0, 1e-6);

    // Grazing miss (passes above wall).
    let miss = sweep_2d(
        &circle,
        Pose2d::from_translation(Vec2::new(-4.0, 4.0)),
        Vec2::new(10.0, 0.0),
        &wall,
        Pose2d::IDENTITY,
    );
    assert_eq!(miss.status, SweepStatus::Miss);

    // Non-finite input -> explicit Failed.
    let failed = sweep_2d(
        &circle,
        Pose2d::IDENTITY,
        Vec2::new(f32::NAN, 0.0),
        &wall,
        Pose2d::IDENTITY,
    );
    assert_eq!(failed.status, SweepStatus::Failed);

    // Analytic AABB vs AABB sweep.
    let box_a = Shape2d::box_half_extents(Vec2::splat(0.5));
    let aabb_hit = sweep_2d(
        &box_a,
        Pose2d::from_translation(Vec2::new(-3.0, 0.0)),
        Vec2::new(6.0, 0.0),
        &wall,
        Pose2d::IDENTITY,
    );
    assert_eq!(aabb_hit.status, SweepStatus::Hit);
    // -3.0 to -1.5 = 1.5 / 6.0 = 0.25
    assert_approx(aabb_hit.toi, 0.25, 1e-4);
    assert_vec2_approx(aabb_hit.normal, -Vec2::X, 1e-4);
}

// ============================================================================
// 3D GJK, EPA, Manifolds, and Sweeps
// ============================================================================

#[test]
fn dim3_gjk_distance_and_epa_convex_hull() {
    let hull = unit_tetrahedron_hull();
    let floor = Shape3d::box_half_extents(Vec3::new(5.0, 1.0, 5.0));

    // Separated distance: hull bottom is at y = pose_y - 1.0, floor top is at y = 1.0.
    let dist = distance_3d(
        &hull,
        Pose3d::from_translation(Vec3::new(0.0, 3.5, 0.0)),
        &floor,
        Pose3d::IDENTITY,
    )
    .expect("hull should be separated from floor");
    assert_approx(dist.distance, 1.5, 1e-3);
    assert_vec3_approx(dist.normal, Vec3::Y, 1e-3);

    // Overlapping penetration via GJK + EPA.
    let pen = penetration_3d(
        &hull,
        Pose3d::from_translation(Vec3::new(0.0, 1.75, 0.0)),
        &floor,
        Pose3d::IDENTITY,
    );
    match pen {
        PenetrationStatus::Penetrating(m) => {
            let c = m.deepest().unwrap();
            assert_vec3_approx(c.normal, Vec3::Y, 1e-2);
            assert_approx(c.penetration_depth, 0.25, 1e-2);
        }
        other => panic!("expected Penetrating, got {other:?}"),
    }
}

#[test]
fn dim3_epa_explicit_degenerate_simplex_failure() {
    let a = Shape3d::sphere(1.0);
    let b = Shape3d::sphere(1.0);
    let p = SupportPoint3d {
        p: Vec3::ZERO,
        a: Vec3::ZERO,
        b: Vec3::ZERO,
    };
    let res = epa_3d(&a, Pose3d::IDENTITY, &b, Pose3d::IDENTITY, [p, p, p, p]);
    assert_eq!(res, Err(EpaFailureReason::DegenerateSimplex));
}

#[test]
fn dim3_box_box_manifold_produces_four_contacts() {
    let floor = Shape3d::box_half_extents(Vec3::new(5.0, 1.0, 5.0));
    let crate_box = Shape3d::box_half_extents(Vec3::splat(1.0));
    let res = penetration_3d(
        &crate_box,
        Pose3d::from_translation(Vec3::new(0.0, 1.85, 0.0)),
        &floor,
        Pose3d::IDENTITY,
    );
    match res {
        PenetrationStatus::Penetrating(m) => {
            assert_eq!(m.len(), 4, "flat 3D box-on-box should yield 4 manifold contacts");
            for c in m.as_slice() {
                assert_vec3_approx(c.normal, Vec3::Y, 1e-4);
                assert_approx(c.penetration_depth, 0.15, 1e-4);
            }
        }
        other => panic!("expected Penetrating, got {other:?}"),
    }
}

#[test]
fn dim3_box_triangle_manifold_produces_multi_contact() {
    let tri = Shape3d::triangle(
        Vec3::new(-10.0, 0.0, -10.0),
        Vec3::new(-10.0, 0.0, 10.0),
        Vec3::new(10.0, 0.0, 0.0),
    );
    let bx = Shape3d::box_half_extents(Vec3::splat(1.0));
    let res = penetration_3d(
        &bx,
        Pose3d::from_translation(Vec3::new(-2.0, 0.8, 0.0)),
        &tri,
        Pose3d::IDENTITY,
    );
    match res {
        PenetrationStatus::Penetrating(m) => {
            assert_eq!(m.len(), 4, "box resting inside large floor triangle should yield 4 contacts");
            for c in m.as_slice() {
                assert_vec3_approx(c.normal, Vec3::Y, 1e-4);
                assert_approx(c.penetration_depth, 0.2, 1e-4);
            }
        }
        other => panic!("expected Penetrating, got {other:?}"),
    }
}

#[test]
fn dim3_sweep_capsule_triangle_and_obb_and_initial_overlap() {
    let cap = Shape3d::capsule(1.0, 0.5);
    let floor_tri = Shape3d::triangle(
        Vec3::new(-5.0, 0.0, -5.0),
        Vec3::new(-5.0, 0.0, 5.0),
        Vec3::new(5.0, 0.0, 0.0),
    );

    // Capsule bottom is at y = 3.5 - 1.5 = 2.0; sweeping down by -4.0 hits at t = 0.5.
    let hit = sweep_3d(
        &cap,
        Pose3d::from_translation(Vec3::new(0.0, 3.5, 0.0)),
        Vec3::new(0.0, -4.0, 0.0),
        &floor_tri,
        Pose3d::IDENTITY,
    );
    assert_eq!(hit.status, SweepStatus::Hit);
    assert_approx(hit.toi, 0.5, 1e-3);
    assert_vec3_approx(hit.normal, Vec3::Y, 1e-3);

    // Initial overlap at t = 0.
    let overlap = sweep_3d(
        &cap,
        Pose3d::from_translation(Vec3::new(0.0, 1.2, 0.0)),
        Vec3::new(0.0, -2.0, 0.0),
        &floor_tri,
        Pose3d::IDENTITY,
    );
    assert_eq!(overlap.status, SweepStatus::InitialOverlap);
    assert_approx(overlap.toi, 0.0, 1e-6);

    // OBB vs OBB sweep via Conservative Advancement.
    let bx = Shape3d::box_half_extents(Vec3::splat(1.0));
    let obb_hit = sweep_3d(
        &bx,
        Pose3d::from_translation(Vec3::new(-5.0, 0.0, 0.0)),
        Vec3::new(10.0, 0.0, 0.0),
        &bx,
        Pose3d::new(Vec3::ZERO, Quat::from_rotation_y(FRAC_PI_4)),
    );
    assert_eq!(obb_hit.status, SweepStatus::Hit);
    // Distance from -5.0 to -(1.0 + sqrt(2)) = 5.0 - 2.4142135 = 2.5857865 -> toi = 0.25858.
    let expected_toi = (5.0 - (1.0 + 2.0f32.sqrt())) / 10.0;
    assert_approx(obb_hit.toi, expected_toi, 1e-3);
    assert_vec3_approx(obb_hit.normal, -Vec3::X, 1e-2);

    // Moving away -> Miss.
    let miss = sweep_3d(
        &cap,
        Pose3d::from_translation(Vec3::new(0.0, 3.5, 0.0)),
        Vec3::new(0.0, 4.0, 0.0),
        &floor_tri,
        Pose3d::IDENTITY,
    );
    assert_eq!(miss.status, SweepStatus::Miss);
}
