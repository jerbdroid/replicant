//! 2D collision geometry, immutable shape storage, narrowphase, and `CollisionWorld2d`.

pub mod narrowphase;
pub mod pose;
pub mod shape;
pub mod tilemap;
pub mod world;

pub use narrowphase::analytic::{
    LocalRayHit2d, analytic_contact_2d, closest_point_shape_2d, contains_point_shape_2d,
    half_space_overlaps_aabb_2d, raycast_shape_2d,
};
pub use narrowphase::gjk_epa::{
    GjkResult2d, SupportPoint2d, distance_2d, epa_2d, gjk_2d, gjk_epa_contact_2d,
};
pub use narrowphase::manifold::penetration_2d;
pub use narrowphase::sweep::{LocalSweepHit2d, sweep_2d};
pub use pose::{Aabb2d, Pose2d, Ray2d};
pub use shape::{
    Capsule2d, Circle2d, ConvexPolygon2d, HalfSpace2d, Segment2d, Shape2d, ShapeInstance2d,
    ShapeSource2d, ShapeStore2d,
};
pub use tilemap::{BoundaryEdge2d, TilemapGridCollider2d};
pub use world::{ColliderDesc2d, ColliderRecord2d, CollisionWorld2d};
