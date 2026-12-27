//! Deterministic 2D & 3D collision detection and spatial query engine for Replicant.
//!
//! Designed as a pure, ECS-independent collision core (no rigid-body dynamics, forces,
//! torques, restitution, or friction solvers) supporting both 2D (`dim2`) and 3D (`dim3`)
//! in parallel.

pub mod broadphase;
pub mod contact;
pub mod dim2;
pub mod dim3;
pub mod filter;
pub mod handle;
pub mod policy;
pub mod sensor;
pub mod validation;

pub use broadphase::{Bound, DynamicAabbTree, ProxyId, StaticBvh};
pub use contact::{
    ClosestPoint2d, ClosestPoint3d, ClosestPointHit2d, ClosestPointHit3d, Contact2d, Contact3d,
    ContactManifold2d, ContactManifold3d, DistanceResult2d, DistanceResult3d, EpaFailureReason,
    MAX_MANIFOLD_CONTACTS, PenetrationStatus, RayHit2d, RayHit3d, SweepHit2d, SweepHit3d,
    SweepStatus,
};
pub use dim2::{
    Aabb2d, BoundaryEdge2d, Capsule2d, Circle2d, ColliderDesc2d, ColliderRecord2d,
    CollisionWorld2d, ConvexPolygon2d, GjkResult2d, HalfSpace2d, LocalRayHit2d, LocalSweepHit2d,
    Pose2d, Ray2d, Segment2d, Shape2d, ShapeInstance2d, ShapeSource2d, ShapeStore2d,
    SupportPoint2d, TilemapGridCollider2d, analytic_contact_2d, closest_point_shape_2d,
    contains_point_shape_2d, distance_2d, epa_2d, gjk_2d, gjk_epa_contact_2d,
    half_space_overlaps_aabb_2d, penetration_2d, raycast_shape_2d, sweep_2d,
};
pub use dim3::{
    Aabb3d, Capsule3d, ColliderDesc3d, ColliderRecord3d, CollisionWorld3d, ConvexHull3d,
    GjkResult3d, HalfSpace3d, LocalRayHit3d, LocalSweepHit3d, MeshEdgeKind, Pose3d, Ray3d,
    Segment3d, Shape3d, ShapeInstance3d, ShapeSource3d, ShapeStore3d, Sphere3d, SupportPoint3d,
    TriEdgeAdjacency, TriMeshCollider3d, Triangle3d, analytic_contact_3d,
    closest_point_on_triangle_3d, closest_point_shape_3d, contains_point_shape_3d, distance_3d,
    epa_3d, gjk_3d, gjk_epa_contact_3d, half_space_overlaps_aabb_3d, penetration_3d,
    raycast_shape_3d, sweep_3d,
};
pub use filter::{ColliderMobility, ColliderRole, CollisionFilter, QueryFilter};
pub use handle::{ColliderHandle, FeatureId, IsolationId, ShapeId};
pub use policy::{
    OneWayContext2d, OneWayContext3d, OneWayPolicy2d, OneWayPolicy3d, accept_one_way_2d,
    accept_one_way_3d,
};
pub use sensor::{RawSensorEvent, SensorPair, SensorState, TriggerExitReason};
pub use validation::{
    HALF_SPACE_NORMAL_EPS, ShapeValidationError, normalize_vec2_scale_aware,
    normalize_vec3_scale_aware,
};
