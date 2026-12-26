use std::sync::Arc;

use glam::{Vec2, Vec3};
use replicant_collision::*;

#[test]
fn tilemap2d_merges_connected_edges_and_eliminates_floor_seams() {
    // 10x1 flat solid floor: tiles x=0..10, y=0, each 1x1.
    let solids = vec![true; 10];
    let tm = Arc::new(TilemapGridCollider2d::from_solid_grid(
        10,
        1,
        Vec2::ONE,
        Vec2::ZERO,
        solids,
    ));

    // A contiguous 10x1 solid strip must merge into exactly 4 exterior edges (top, bottom, left, right).
    assert_eq!(tm.boundary_edges().len(), 4);

    let mut world = CollisionWorld2d::new();
    let tm_handle = world.insert_collider(ColliderDesc2d::new(
        Shape2d::Tilemap(Arc::clone(&tm)),
        Pose2d::IDENTITY,
    ));
    world.flush_static_bvh();

    // Slide a circle slightly embedded along the top surface across every tile boundary x = 1..9.
    // Must ALWAYS get a pure +Y normal (zero horizontal snagging).
    let player = Shape2d::circle(0.5);
    for step in 1..=9 {
        let x = step as f32; // exact tile seam!
        let status = penetration_2d(
            &player,
            Pose2d::from_translation(Vec2::new(x, 1.45)),
            &Shape2d::Tilemap(Arc::clone(&tm)),
            Pose2d::IDENTITY,
        );
        match status {
            PenetrationStatus::Penetrating(m) => {
                let c = m.deepest().unwrap();
                assert!(
                    (c.normal - Vec2::Y).length() < 1e-5,
                    "snagged at seam x={x}: normal={:?}",
                    c.normal
                );
                assert!((c.penetration_depth - 0.05).abs() < 1e-4);
            }
            other => panic!("expected contact at x={x}, got {other:?}"),
        }
    }

    // Sweep downward onto the tilemap via CollisionWorld2d.
    let hit = world
        .shape_cast(
            &player,
            Pose2d::from_translation(Vec2::new(5.0, 3.5)),
            Vec2::new(0.0, -4.0),
            QueryFilter::SOLID_ALL,
            None,
        )
        .expect("should hit tilemap floor");
    assert_eq!(hit.collider, tm_handle);
    assert_eq!(hit.status, SweepStatus::Hit);
    // Circle bottom starts at 3.0, floor top is 1.0 -> distance 2.0 / 4.0 = 0.5.
    assert!((hit.toi - 0.5).abs() < 1e-3);
    assert!((hit.normal - Vec2::Y).length() < 1e-3);

    // Raycast from above.
    let ray = Ray2d::new(Vec2::new(3.5, 5.0), -Vec2::Y).unwrap();
    let rhit = world
        .raycast(ray, 10.0, QueryFilter::SOLID_ALL)
        .expect("ray should hit tilemap");
    assert_eq!(rhit.collider, tm_handle);
    assert!((rhit.distance - 4.0).abs() < 1e-4);
    assert!((rhit.normal - Vec2::Y).length() < 1e-4);

    // Point containment inside vs outside.
    assert!(world.contains_point(Vec2::new(5.5, 0.5), QueryFilter::SOLID_ALL));
    assert!(!world.contains_point(Vec2::new(5.5, 1.5), QueryFilter::SOLID_ALL));
}

#[test]
fn trimesh3d_classifies_flat_convex_and_concave_edges() {
    // 1. Flat 2-triangle quad on y = 0 (shared diagonal edge 0-2 must be FlatInternal).
    let flat_verts = vec![
        Vec3::new(-5.0, 0.0, -5.0), // 0
        Vec3::new(-5.0, 0.0, 5.0),  // 1
        Vec3::new(5.0, 0.0, 5.0),   // 2
        Vec3::new(5.0, 0.0, -5.0),  // 3
    ];
    let flat_indices = vec![[0, 1, 2], [0, 2, 3]];
    let flat_mesh = Arc::new(TriMeshCollider3d::from_mesh(flat_verts, flat_indices));
    assert_eq!(flat_mesh.triangle_count(), 2);

    // Triangle 0 edges: (0,1)=Boundary, (1,2)=Boundary, (2,0)=FlatInternal.
    let adj0 = flat_mesh.edge_adjacency(0).unwrap();
    assert_eq!(adj0[0].kind, MeshEdgeKind::Boundary);
    assert_eq!(adj0[1].kind, MeshEdgeKind::Boundary);
    assert_eq!(adj0[2].kind, MeshEdgeKind::FlatInternal);

    // Internal edge mitigation: even if a raw contact normal on the shared diagonal edge
    // is tilted sideways, mitigate_internal_edge_normal snaps it to pure +Y!
    let tilted = Vec3::new(0.4, 0.9, -0.4).normalize();
    let fixed = flat_mesh.mitigate_internal_edge_normal(0, FeatureId::Edge(2), tilted);
    assert!((fixed - Vec3::Y).length() < 1e-5);

    // 2. Convex 90-degree ledge (flat top + vertical drop wall): shared edge must be ConvexExternal.
    let convex_verts = vec![
        Vec3::new(-2.0, 0.0, -2.0), // 0
        Vec3::new(-2.0, 0.0, 2.0),  // 1
        Vec3::new(0.0, 0.0, 2.0),   // 2 (shared ridge)
        Vec3::new(0.0, 0.0, -2.0),  // 3 (shared ridge)
        Vec3::new(0.0, -2.0, 2.0),  // 4
    ];
    // Top triangle (0, 1, 2) normal +Y; drop wall (2, 4, 3) normal +X (bends downward away from +Y).
    let convex_mesh = TriMeshCollider3d::from_mesh(convex_verts, vec![[0, 2, 3], [2, 4, 3]]);
    let c_adj = convex_mesh.edge_adjacency(0).unwrap();
    // Edge 1 of tri 0 is (2, 3).
    assert_eq!(c_adj[1].kind, MeshEdgeKind::ConvexExternal);
    // ConvexExternal edge MUST preserve corner normal rather than snapping to face normal!
    let corner_n = Vec3::new(0.707, 0.707, 0.0).normalize();
    assert_eq!(
        convex_mesh.mitigate_internal_edge_normal(0, FeatureId::Edge(1), corner_n),
        corner_n
    );

    // 3. Concave 90-degree valley (flat floor + upward wall): shared edge must be ConcaveInternal.
    let concave_verts = vec![
        Vec3::new(-2.0, 0.0, -2.0), // 0
        Vec3::new(0.0, 0.0, 2.0),   // 1 (shared crease)
        Vec3::new(0.0, 0.0, -2.0),  // 2 (shared crease)
        Vec3::new(0.0, 2.0, 2.0),   // 3 (upward wall)
    ];
    let concave_mesh = TriMeshCollider3d::from_mesh(concave_verts, vec![[0, 1, 2], [1, 3, 2]]);
    let v_adj = concave_mesh.edge_adjacency(0).unwrap();
    assert_eq!(v_adj[1].kind, MeshEdgeKind::ConcaveInternal);
}

#[test]
fn trimesh3d_world_queries_and_seam_free_capsule_sweep() {
    let verts = vec![
        Vec3::new(-5.0, 0.0, -5.0),
        Vec3::new(-5.0, 0.0, 5.0),
        Vec3::new(5.0, 0.0, 5.0),
        Vec3::new(5.0, 0.0, -5.0),
    ];
    let mesh = Arc::new(TriMeshCollider3d::from_mesh(verts, vec![[0, 1, 2], [0, 2, 3]]));

    let mut world = CollisionWorld3d::new();
    let mesh_handle = world.insert_collider(ColliderDesc3d::new(
        Shape3d::TriMesh(Arc::clone(&mesh)),
        Pose3d::IDENTITY,
    ));
    world.flush_static_bvh();

    // Raycast directly on the shared diagonal seam (0, 0, 0).
    let ray = Ray3d::new(Vec3::new(0.0, 5.0, 0.0), -Vec3::Y).unwrap();
    let rhit = world
        .raycast(ray, 10.0, QueryFilter::SOLID_ALL)
        .expect("ray should hit mesh seam");
    assert_eq!(rhit.collider, mesh_handle);
    assert!((rhit.distance - 5.0).abs() < 1e-4);
    assert!((rhit.normal - Vec3::Y).length() < 1e-4);

    // Capsule sweep directly onto the shared diagonal seam (0, 0, 0).
    let cap = Shape3d::capsule(1.0, 0.5);
    let shit = world
        .shape_cast(
            &cap,
            Pose3d::from_translation(Vec3::new(0.0, 3.5, 0.0)),
            Vec3::new(0.0, -4.0, 0.0),
            QueryFilter::SOLID_ALL,
            None,
        )
        .expect("capsule should land cleanly on mesh seam");
    assert_eq!(shit.collider, mesh_handle);
    assert_eq!(shit.status, SweepStatus::Hit);
    assert!((shit.toi - 0.5).abs() < 1e-3);
    assert!((shit.normal - Vec3::Y).length() < 1e-4);
}
