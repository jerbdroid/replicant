//! 3D collision geometry, immutable shape storage, narrowphase, and `CollisionWorld3d`.

pub mod narrowphase;
pub mod pose;
pub mod shape;
pub mod trimesh;
pub mod world;

pub use narrowphase::analytic::{
    LocalRayHit3d, analytic_contact_3d, closest_point_on_triangle_3d, closest_point_shape_3d,
    contains_point_shape_3d, half_space_overlaps_aabb_3d, raycast_shape_3d,
};
pub use narrowphase::gjk_epa::{
    GjkResult3d, SupportPoint3d, distance_3d, epa_3d, gjk_3d, gjk_epa_contact_3d,
};
pub use narrowphase::manifold::penetration_3d;
pub use narrowphase::sweep::{LocalSweepHit3d, sweep_3d};
pub use pose::{Aabb3d, Pose3d, Ray3d};
pub use shape::{
    Capsule3d, ConvexHull3d, HalfSpace3d, Segment3d, Shape3d, ShapeInstance3d, ShapeSource3d,
    ShapeStore3d, Sphere3d, Triangle3d,
};
pub use trimesh::{MeshEdgeKind, TriEdgeAdjacency, TriMeshCollider3d};
pub use world::{ColliderDesc3d, ColliderRecord3d, CollisionWorld3d};
