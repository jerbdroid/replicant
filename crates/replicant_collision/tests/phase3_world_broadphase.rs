use glam::{Quat, Vec2, Vec3};
use replicant_collision::*;

/// Simple deterministic LCG PRNG for reproducible brute-force oracle tests.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn next_f32(&mut self) -> f32 {
        (self.next_u32() as f32) / (u32::MAX as f32)
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

#[test]
fn collision_worlds_are_send_and_sync() {
    fn require_send_sync<T: Send + Sync>() {}
    require_send_sync::<CollisionWorld2d>();
    require_send_sync::<CollisionWorld3d>();
}

#[test]
fn world2d_brute_force_oracle_queries() {
    let mut rng = Rng::new(0x1234_5678_9abc_def0);
    let mut world = CollisionWorld2d::new();
    let mut ground_truth: Vec<(ColliderHandle, Shape2d, Pose2d, ColliderMobility, ColliderRole, IsolationId)> =
        Vec::new();

    for i in 0..100 {
        let pos = Vec2::new(rng.range(-40.0, 40.0), rng.range(-40.0, 40.0));
        let rot = if i % 3 == 0 { 0.0 } else { rng.range(-3.14, 3.14) };
        let pose = Pose2d::new(pos, rot);
        let shape = match i % 3 {
            0 => Shape2d::circle(rng.range(0.5, 2.0)),
            1 => Shape2d::box_half_extents(Vec2::new(rng.range(0.5, 2.5), rng.range(0.5, 2.5))),
            _ => Shape2d::capsule(rng.range(0.3, 1.5), rng.range(0.3, 1.0)),
        };
        let mobility = if i % 2 == 0 {
            ColliderMobility::Static
        } else {
            ColliderMobility::Kinematic
        };
        let role = if i % 10 == 0 {
            ColliderRole::Sensor
        } else {
            ColliderRole::Solid
        };
        let isolation = if i % 15 == 0 {
            IsolationId::new(1)
        } else {
            IsolationId::DEFAULT
        };

        let mut desc = ColliderDesc2d::new(shape.clone(), pose);
        desc.mobility = mobility;
        desc.role = role;
        desc.isolation = isolation;
        desc.surface_tag = i as u16;
        let h = world.insert_collider(desc);
        ground_truth.push((h, shape, pose, mobility, role, isolation));
    }

    // Move several kinematic colliders and remove some static + kinematic ones.
    for idx in (1..ground_truth.len()).step_by(4) {
        if ground_truth[idx].3 == ColliderMobility::Kinematic {
            let new_pose = Pose2d::new(
                ground_truth[idx].2.translation + Vec2::new(3.5, -2.5),
                ground_truth[idx].2.rotation,
            );
            assert!(world.set_pose(ground_truth[idx].0, new_pose));
            ground_truth[idx].2 = new_pose;
        }
    }
    let removed_handle = ground_truth[5].0;
    assert!(world.remove_collider(removed_handle).is_some());
    assert!(world.get(removed_handle).is_none());
    ground_truth.remove(5);

    // Flush static BVH so static queries use the BVH.
    world.flush_static_bvh();

    let filter = QueryFilter::SOLID_ALL;

    // 1. Raycast & raycast_all oracle check (25 random rays).
    let mut hits = Vec::new();
    for _ in 0..25 {
        let origin = Vec2::new(rng.range(-45.0, 45.0), rng.range(-45.0, 45.0));
        let dir = Vec2::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0));
        let Some(ray) = Ray2d::new(origin, dir) else {
            continue;
        };
        let max_dist = 80.0;

        hits.clear();
        world.raycast_all(ray, max_dist, filter, &mut hits);
        let first = world.raycast(ray, max_dist, filter);

        let mut expected: Vec<(f32, ColliderHandle)> = ground_truth
            .iter()
            .filter(|(_, _, _, _, role, iso)| *role == ColliderRole::Solid && *iso == IsolationId::DEFAULT)
            .filter_map(|(h, shape, pose, _, _, _)| {
                raycast_shape_2d(shape, *pose, ray, max_dist).map(|rh| (rh.distance, *h))
            })
            .collect();
        expected.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        assert_eq!(hits.len(), expected.len());
        for (got, exp) in hits.iter().zip(expected.iter()) {
            assert_eq!(got.collider, exp.1);
            assert!((got.distance - exp.0).abs() < 1e-4);
        }
        assert_eq!(first.map(|h| h.collider), expected.first().map(|e| e.1));
    }

    // 2. Overlap shape oracle check (15 random query circles).
    let mut overlap_buf = Vec::new();
    for _ in 0..15 {
        let q_shape = Shape2d::circle(4.0);
        let q_pose = Pose2d::from_translation(Vec2::new(rng.range(-30.0, 30.0), rng.range(-30.0, 30.0)));
        overlap_buf.clear();
        world.overlap_shape(&q_shape, q_pose, filter, &mut overlap_buf);

        let mut expected: Vec<ColliderHandle> = ground_truth
            .iter()
            .filter(|(_, _, _, _, role, iso)| *role == ColliderRole::Solid && *iso == IsolationId::DEFAULT)
            .filter(|(_, shape, pose, _, _, _)| {
                matches!(
                    penetration_2d(&q_shape, q_pose, shape, *pose),
                    PenetrationStatus::Penetrating(_)
                )
            })
            .map(|(h, ..)| *h)
            .collect();
        expected.sort();

        assert_eq!(overlap_buf, expected);
    }

    // 3. Shape cast oracle check (10 random sweeps).
    let mut sweep_buf = Vec::new();
    for _ in 0..10 {
        let q_shape = Shape2d::circle(0.75);
        let q_pose = Pose2d::from_translation(Vec2::new(rng.range(-30.0, 30.0), rng.range(-30.0, 30.0)));
        let delta = Vec2::new(rng.range(-15.0, 15.0), rng.range(-15.0, 15.0));
        sweep_buf.clear();
        world.shape_cast_all(&q_shape, q_pose, delta, filter, None, &mut sweep_buf);

        let mut expected: Vec<(f32, ColliderHandle)> = ground_truth
            .iter()
            .filter(|(_, _, _, _, role, iso)| *role == ColliderRole::Solid && *iso == IsolationId::DEFAULT)
            .filter_map(|(h, shape, pose, _, _, _)| {
                let s = sweep_2d(&q_shape, q_pose, delta, shape, *pose);
                if matches!(s.status, SweepStatus::Hit | SweepStatus::InitialOverlap) {
                    Some((s.toi, *h))
                } else {
                    None
                }
            })
            .collect();
        expected.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        assert_eq!(sweep_buf.len(), expected.len());
        for (got, exp) in sweep_buf.iter().zip(expected.iter()) {
            assert_eq!(got.collider, exp.1);
            assert!((got.toi - exp.0).abs() < 1e-4);
        }
    }
}

#[test]
fn world3d_brute_force_oracle_queries() {
    let mut rng = Rng::new(0xfeed_face_cafe_beef);
    let mut world = CollisionWorld3d::new();
    let mut ground_truth: Vec<(ColliderHandle, Shape3d, Pose3d, ColliderMobility, ColliderRole)> =
        Vec::new();

    for i in 0..80 {
        let pos = Vec3::new(
            rng.range(-25.0, 25.0),
            rng.range(-25.0, 25.0),
            rng.range(-25.0, 25.0),
        );
        let rot = if i % 2 == 0 {
            Quat::IDENTITY
        } else {
            Quat::from_euler(
                glam::EulerRot::YXZ,
                rng.range(-3.14, 3.14),
                rng.range(-1.0, 1.0),
                0.0,
            )
        };
        let pose = Pose3d::new(pos, rot);
        let shape = match i % 3 {
            0 => Shape3d::sphere(rng.range(0.5, 2.0)),
            1 => Shape3d::box_half_extents(Vec3::new(
                rng.range(0.5, 2.0),
                rng.range(0.5, 2.0),
                rng.range(0.5, 2.0),
            )),
            _ => Shape3d::capsule(rng.range(0.3, 1.2), rng.range(0.3, 0.9)),
        };
        let mobility = if i % 2 == 0 {
            ColliderMobility::Static
        } else {
            ColliderMobility::Kinematic
        };
        let role = if i % 8 == 0 {
            ColliderRole::Sensor
        } else {
            ColliderRole::Solid
        };

        let mut desc = ColliderDesc3d::new(shape.clone(), pose);
        desc.mobility = mobility;
        desc.role = role;
        let h = world.insert_collider(desc);
        ground_truth.push((h, shape, pose, mobility, role));
    }

    world.flush_static_bvh();
    let filter = QueryFilter::SOLID_ALL;

    // Raycast oracle (20 rays).
    let mut hits = Vec::new();
    for _ in 0..20 {
        let origin = Vec3::new(
            rng.range(-30.0, 30.0),
            rng.range(-30.0, 30.0),
            rng.range(-30.0, 30.0),
        );
        let dir = Vec3::new(
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        );
        let Some(ray) = Ray3d::new(origin, dir) else {
            continue;
        };
        let max_dist = 70.0;

        hits.clear();
        world.raycast_all(ray, max_dist, filter, &mut hits);
        let first = world.raycast(ray, max_dist, filter);

        let mut expected: Vec<(f32, ColliderHandle)> = ground_truth
            .iter()
            .filter(|(_, _, _, _, role)| *role == ColliderRole::Solid)
            .filter_map(|(h, shape, pose, _, _)| {
                raycast_shape_3d(shape, *pose, ray, max_dist).map(|rh| (rh.distance, *h))
            })
            .collect();
        expected.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        assert_eq!(hits.len(), expected.len());
        for (got, exp) in hits.iter().zip(expected.iter()) {
            assert_eq!(got.collider, exp.1);
            assert!((got.distance - exp.0).abs() < 1e-4);
        }
        assert_eq!(first.map(|h| h.collider), expected.first().map(|e| e.1));
    }

    // Closest point oracle (10 points).
    for _ in 0..10 {
        let pt = Vec3::new(
            rng.range(-20.0, 20.0),
            rng.range(-20.0, 20.0),
            rng.range(-20.0, 20.0),
        );
        let max_dist = 12.0;
        let got = world.closest_point(pt, max_dist, filter);
        let mut expected: Vec<(f32, ColliderHandle)> = ground_truth
            .iter()
            .filter(|(_, _, _, _, role)| *role == ColliderRole::Solid)
            .filter_map(|(h, shape, pose, _, _)| {
                closest_point_shape_3d(shape, *pose, pt)
                    .filter(|cp| cp.distance <= max_dist)
                    .map(|cp| (cp.distance, *h))
            })
            .collect();
        expected.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        assert_eq!(got.map(|h| h.collider), expected.first().map(|e| e.1));
    }
}

#[test]
fn world2d_compound_one_way_and_owner_exclusion() {
    let mut world = CollisionWorld2d::new();

    // Shared compound shape: two circles at x = -2 and x = +2.
    let c_id = world.shapes_mut().insert(Shape2d::circle(1.0));
    let comp_id = world.shapes_mut().insert(Shape2d::Compound(vec![
        ShapeInstance2d {
            shape_id: c_id,
            pose: Pose2d::from_translation(Vec2::new(-2.0, 0.0)),
        },
        ShapeInstance2d {
            shape_id: c_id,
            pose: Pose2d::from_translation(Vec2::new(2.0, 0.0)),
        },
    ]));
    let mut comp_desc = ColliderDesc2d::new(Shape2d::circle(0.1), Pose2d::IDENTITY);
    comp_desc.shape = ShapeSource2d::Shared(comp_id);
    comp_desc.owner_id = 42;
    let comp_handle = world.insert_collider(comp_desc);

    // One-way platform at y = 5.0.
    let mut plat_desc = ColliderDesc2d::new(
        Shape2d::box_half_extents(Vec2::new(5.0, 0.25)),
        Pose2d::from_translation(Vec2::new(0.0, 5.0)),
    );
    plat_desc.one_way = Some(OneWayPolicy2d::UP);
    let plat_handle = world.insert_collider(plat_desc);
    world.flush_static_bvh();

    // Point inside right lobe of compound shape.
    assert!(world.contains_point(Vec2::new(2.5, 0.0), QueryFilter::SOLID_ALL));
    // Excluded by owner_id -> no hit.
    assert!(!world.contains_point(Vec2::new(2.5, 0.0), QueryFilter::SOLID_ALL.excluding_owner(42)));
    assert!(world.get(comp_handle).is_some());

    // Sweep downward from above one-way platform -> hit!
    let player = Shape2d::circle(0.5);
    let hit_down = world.shape_cast(
        &player,
        Pose2d::from_translation(Vec2::new(0.0, 7.0)),
        Vec2::new(0.0, -4.0),
        QueryFilter::SOLID_ALL,
        Some(&OneWayContext2d {
            start_support_point: Vec2::new(0.0, 6.5),
            motion_delta: Vec2::new(0.0, -4.0),
            was_penetrating: false,
            drop_through: false,
        }),
    );
    assert_eq!(hit_down.map(|h| h.collider), Some(plat_handle));

    // Sweep upward from below one-way platform -> ignored!
    let hit_up = world.shape_cast(
        &player,
        Pose2d::from_translation(Vec2::new(0.0, 3.0)),
        Vec2::new(0.0, 4.0),
        QueryFilter::SOLID_ALL,
        Some(&OneWayContext2d {
            start_support_point: Vec2::new(0.0, 2.5),
            motion_delta: Vec2::new(0.0, 4.0),
            was_penetrating: false,
            drop_through: false,
        }),
    );
    assert!(hit_up.is_none());
}
