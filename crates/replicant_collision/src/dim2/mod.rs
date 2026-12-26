//! 2D collision geometry, immutable shape storage, and analytic narrowphase.

pub mod narrowphase;
pub mod pose;
pub mod shape;

pub use narrowphase::analytic::{
    LocalRayHit2d, analytic_contact_2d, closest_point_shape_2d, contains_point_shape_2d,
    raycast_shape_2d,
};
pub use pose::{Aabb2d, Pose2d, Ray2d};
pub use shape::{
    Capsule2d, Circle2d, ConvexPolygon2d, Segment2d, Shape2d, ShapeInstance2d, ShapeSource2d,
    ShapeStore2d,
};
