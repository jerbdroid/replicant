//! 3D collision geometry, immutable shape storage, and analytic narrowphase.

pub mod narrowphase;
pub mod pose;
pub mod shape;

pub use narrowphase::analytic::{
    LocalRayHit3d, analytic_contact_3d, closest_point_on_triangle_3d, closest_point_shape_3d,
    contains_point_shape_3d, raycast_shape_3d,
};
pub use pose::{Aabb3d, Pose3d, Ray3d};
pub use shape::{
    Capsule3d, ConvexHull3d, Segment3d, Shape3d, ShapeInstance3d, ShapeSource3d, ShapeStore3d,
    Sphere3d, Triangle3d,
};
