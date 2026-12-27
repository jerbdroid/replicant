//! Host-backed 2D & 3D collision query and kinematic movement ABI for guest scripts
//! (shared across both Static Native AOT and `wasm32-unknown-unknown` targets).

use glam::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::types::ScriptEntity;

/// Well-known script event channels emitted when 2D/3D sensors fire transitions.
pub const COLLISION_EVENT_2D_ENTER: &str = "replicant::collision2d::trigger_enter";
pub const COLLISION_EVENT_2D_STAY: &str = "replicant::collision2d::trigger_stay";
pub const COLLISION_EVENT_2D_EXIT: &str = "replicant::collision2d::trigger_exit";
pub const COLLISION_EVENT_3D_ENTER: &str = "replicant::collision3d::trigger_enter";
pub const COLLISION_EVENT_3D_STAY: &str = "replicant::collision3d::trigger_stay";
pub const COLLISION_EVENT_3D_EXIT: &str = "replicant::collision3d::trigger_exit";

/// Exit reason mirrored from `replicant_collision::TriggerExitReason`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScriptTriggerExitReason {
    Separated,
    Destroyed,
    Disabled,
    FilterChanged,
    IsolationChanged,
}

/// Payload delivered on `COLLISION_EVENT_*` script event channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptTriggerEvent {
    pub sensor: ScriptEntity,
    pub other: ScriptEntity,
    pub reason: Option<ScriptTriggerExitReason>,
}

/// Structured, WASM-serializable query filter passed across the script ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptQueryFilter {
    pub layer_mask: u32,
    pub group: i16,
    pub isolation: u8,
    pub include_static: bool,
    pub include_kinematic: bool,
    pub include_sensors: bool,
    pub include_solids: bool,
    pub exclude_entity: Option<ScriptEntity>,
}

impl Default for ScriptQueryFilter {
    fn default() -> Self {
        Self::SOLID_ALL
    }
}

impl ScriptQueryFilter {
    pub const SOLID_ALL: Self = Self {
        layer_mask: u32::MAX,
        group: 0,
        isolation: 0,
        include_static: true,
        include_kinematic: true,
        include_sensors: false,
        include_solids: true,
        exclude_entity: None,
    };

    #[inline]
    #[must_use]
    pub const fn excluding_entity(mut self, entity: ScriptEntity) -> Self {
        self.exclude_entity = Some(entity);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_layer_mask(mut self, mask: u32) -> Self {
        self.layer_mask = mask;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_isolation(mut self, isolation: u8) -> Self {
        self.isolation = isolation;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_sensors(mut self, include_sensors: bool) -> Self {
        self.include_sensors = include_sensors;
        self
    }
}

/// Compact 2D primitive shape descriptor for script queries and kinematic moves.
///
/// ABI note: variants are append-only for postcard wire compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ScriptShape2d {
    Circle { radius: f32 },
    Box { half_extents: Vec2 },
    Capsule { half_height: f32, radius: f32 },
    /// Infinite 2D half-space defined by an outward normal in local space (appended for ABI compatibility).
    HalfSpace { normal: Vec2 },
}

/// Compact 3D primitive shape descriptor for script queries and kinematic moves.
///
/// ABI note: variants are append-only for postcard wire compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ScriptShape3d {
    Sphere { radius: f32 },
    Box { half_extents: Vec3 },
    Capsule { half_height: f32, radius: f32 },
    /// Infinite 3D half-space defined by an outward normal in local space (appended for ABI compatibility).
    HalfSpace { normal: Vec3 },
}

/// Read-only snapshot of an entity's attached 2D collider in the host `CollisionWorld2d`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScriptCollider2d {
    /// Primitive shape of the collider, or `None` for non-primitive shapes
    /// (e.g. `Segment`, `ConvexPolygon`, `Compound`, `Tilemap`).
    pub shape: Option<ScriptShape2d>,
    pub local_translation: Vec2,
    pub local_rotation: f32,
    pub membership: u32,
    pub mask: u32,
    pub group: i16,
    pub is_sensor: bool,
    pub is_kinematic: bool,
    pub surface_tag: u16,
    pub enabled: bool,
}

/// Read-only snapshot of an entity's attached 3D collider in the host `CollisionWorld3d`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScriptCollider3d {
    /// Primitive shape of the collider, or `None` for non-primitive shapes
    /// (e.g. `Segment`, `Triangle`, `ConvexHull`, `Compound`, `TriMesh`).
    pub shape: Option<ScriptShape3d>,
    pub local_translation: Vec3,
    pub local_rotation: Quat,
    pub membership: u32,
    pub mask: u32,
    pub group: i16,
    pub is_sensor: bool,
    pub is_kinematic: bool,
    pub surface_tag: u16,
    pub enabled: bool,
}

/// Result of a 2D raycast from a script.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScriptRayHit2d {
    pub entity: ScriptEntity,
    pub distance: f32,
    pub point: Vec2,
    pub normal: Vec2,
    pub surface_tag: u16,
}

/// Result of a 3D raycast from a script.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScriptRayHit3d {
    pub entity: ScriptEntity,
    pub distance: f32,
    pub point: Vec3,
    pub normal: Vec3,
    pub surface_tag: u16,
}

/// Sweep status mirrored from `replicant_collision::SweepStatus`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScriptSweepStatus {
    Hit,
    InitialOverlap,
    Miss,
    IterationLimitReached,
    Failed,
}

/// Result of a 2D swept shape cast from a script.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScriptSweepHit2d {
    pub status: ScriptSweepStatus,
    pub entity: ScriptEntity,
    pub toi: f32,
    pub point: Vec2,
    pub normal: Vec2,
    pub surface_tag: u16,
}

/// Result of a 3D swept shape cast from a script.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScriptSweepHit3d {
    pub status: ScriptSweepStatus,
    pub entity: ScriptEntity,
    pub toi: f32,
    pub point: Vec3,
    pub normal: Vec3,
    pub surface_tag: u16,
}

/// Grounding state returned by script `move_and_slide` calls.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ScriptGroundState2d {
    Airborne,
    Grounded {
        entity: ScriptEntity,
        normal: Vec2,
        surface_tag: u16,
    },
    Sliding {
        entity: ScriptEntity,
        normal: Vec2,
        surface_tag: u16,
    },
}

impl ScriptGroundState2d {
    #[inline]
    #[must_use]
    pub const fn is_grounded(self) -> bool {
        matches!(self, Self::Grounded { .. })
    }
}

/// 3D grounding state returned by script `move_and_slide_3d` calls.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ScriptGroundState3d {
    Airborne,
    Grounded {
        entity: ScriptEntity,
        normal: Vec3,
        surface_tag: u16,
    },
    Sliding {
        entity: ScriptEntity,
        normal: Vec3,
        surface_tag: u16,
    },
}

impl ScriptGroundState3d {
    #[inline]
    #[must_use]
    pub const fn is_grounded(self) -> bool {
        matches!(self, Self::Grounded { .. })
    }
}

/// Configuration for script-driven 2D `move_and_slide_2d`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScriptMoveAndSlide2d {
    pub shape: ScriptShape2d,
    pub position: Vec2,
    pub rotation: f32,
    pub velocity: Vec2,
    pub dt: f32,
    pub was_grounded: bool,
    pub step_height: f32,
    pub floor_snap_distance: f32,
    pub max_slope_angle_rad: f32,
    pub filter: ScriptQueryFilter,
}

/// Result of script-driven 2D `move_and_slide_2d`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScriptSlideResult2d {
    pub position: Vec2,
    pub velocity: Vec2,
    pub ground_state: ScriptGroundState2d,
    pub wall_hit: bool,
    pub ceiling_hit: bool,
    pub stepped_up: bool,
    pub snapped_to_floor: bool,
}

/// Configuration for script-driven 3D `move_and_slide_3d`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScriptMoveAndSlide3d {
    pub shape: ScriptShape3d,
    pub position: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
    pub dt: f32,
    pub was_grounded: bool,
    pub step_height: f32,
    pub floor_snap_distance: f32,
    pub max_slope_angle_rad: f32,
    pub filter: ScriptQueryFilter,
}

/// Result of script-driven 3D `move_and_slide_3d`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScriptSlideResult3d {
    pub position: Vec3,
    pub velocity: Vec3,
    pub ground_state: ScriptGroundState3d,
    pub wall_hit: bool,
    pub ceiling_hit: bool,
    pub stepped_up: bool,
    pub snapped_to_floor: bool,
}

/// Configuration for entity-backed 2D `move_and_slide` using the entity's attached `Collider2d`.
///
/// The host resolves the shape, `local_pose`, and (when `filter` is `None`) collision filter
/// directly from the entity's registered collider in `CollisionWorld2d`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScriptEntityMoveAndSlide2d {
    pub entity: ScriptEntity,
    pub position: Vec2,
    pub rotation: f32,
    pub velocity: Vec2,
    pub dt: f32,
    pub was_grounded: bool,
    pub step_height: f32,
    pub floor_snap_distance: f32,
    pub max_slope_angle_rad: f32,
    /// Optional query filter override. When `None`, uses the entity's collider filter
    /// (`mask`, `group`, `isolation`) against solid static & kinematic colliders, excluding `entity`.
    /// When `Some(f)`, if `f.exclude_entity` is `None`, `entity` is excluded automatically.
    pub filter: Option<ScriptQueryFilter>,
}

/// Configuration for entity-backed 3D `move_and_slide` using the entity's attached `Collider3d`.
///
/// The host resolves the shape, `local_pose`, and (when `filter` is `None`) collision filter
/// directly from the entity's registered collider in `CollisionWorld3d`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScriptEntityMoveAndSlide3d {
    pub entity: ScriptEntity,
    pub position: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
    pub dt: f32,
    pub was_grounded: bool,
    pub step_height: f32,
    pub floor_snap_distance: f32,
    pub max_slope_angle_rad: f32,
    /// Optional query filter override. When `None`, uses the entity's collider filter
    /// (`mask`, `group`, `isolation`) against solid static & kinematic colliders, excluding `entity`.
    /// When `Some(f)`, if `f.exclude_entity` is `None`, `entity` is excluded automatically.
    pub filter: Option<ScriptQueryFilter>,
}

/// Unified request envelope sent over the host collision ABI (postcard-encoded for WASM,
/// direct call for Static Native AOT).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ScriptCollisionRequest {
    Raycast2d {
        origin: Vec2,
        dir: Vec2,
        max_dist: f32,
        filter: ScriptQueryFilter,
    },
    Raycast3d {
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        filter: ScriptQueryFilter,
    },
    ShapeCast2d {
        shape: ScriptShape2d,
        position: Vec2,
        rotation: f32,
        delta: Vec2,
        filter: ScriptQueryFilter,
    },
    ShapeCast3d {
        shape: ScriptShape3d,
        position: Vec3,
        rotation: Quat,
        delta: Vec3,
        filter: ScriptQueryFilter,
    },
    OverlapAabb2d {
        min: Vec2,
        max: Vec2,
        filter: ScriptQueryFilter,
    },
    OverlapAabb3d {
        min: Vec3,
        max: Vec3,
        filter: ScriptQueryFilter,
    },
    MoveAndSlide2d(ScriptMoveAndSlide2d),
    MoveAndSlide3d(ScriptMoveAndSlide3d),
    GetCollider2d {
        entity: ScriptEntity,
    },
    GetCollider3d {
        entity: ScriptEntity,
    },
    ShapeCastEntity2d {
        entity: ScriptEntity,
        position: Vec2,
        rotation: f32,
        delta: Vec2,
        filter: Option<ScriptQueryFilter>,
    },
    ShapeCastEntity3d {
        entity: ScriptEntity,
        position: Vec3,
        rotation: Quat,
        delta: Vec3,
        filter: Option<ScriptQueryFilter>,
    },
    MoveAndSlideEntity2d(ScriptEntityMoveAndSlide2d),
    MoveAndSlideEntity3d(ScriptEntityMoveAndSlide3d),
}

/// Explicit error returned by the host collision ABI for invalid or unsupported operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScriptCollisionError {
    /// Host collision backend is unavailable.
    Unavailable,
    /// A half-space normal was zero, near-zero, or non-finite (`NaN` / `Inf`).
    InvalidHalfSpaceNormal,
    /// Operation does not support an unbounded shape (e.g. `move_and_slide` with a `HalfSpace` mover).
    UnsupportedUnboundedShape,
    /// Referenced entity has no attached collider in the host collision world.
    MissingCollider,
}

impl std::fmt::Display for ScriptCollisionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable => write!(f, "collision host backend is unavailable"),
            Self::InvalidHalfSpaceNormal => {
                write!(f, "half-space normal must be finite and non-zero")
            }
            Self::UnsupportedUnboundedShape => {
                write!(f, "unbounded half-space shape is not supported for this operation")
            }
            Self::MissingCollider => write!(f, "entity does not have an attached collider"),
        }
    }
}

impl std::error::Error for ScriptCollisionError {}

/// Unified response envelope returned by the host collision ABI.
///
/// ABI note: variants are append-only for postcard wire compatibility.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ScriptCollisionResponse {
    Raycast2d(Option<ScriptRayHit2d>),
    Raycast3d(Option<ScriptRayHit3d>),
    ShapeCast2d(Option<ScriptSweepHit2d>),
    ShapeCast3d(Option<ScriptSweepHit3d>),
    OverlapEntities(Vec<ScriptEntity>),
    MoveAndSlide2d(ScriptSlideResult2d),
    MoveAndSlide3d(ScriptSlideResult3d),
    Unavailable,
    Collider2d(Option<ScriptCollider2d>),
    Collider3d(Option<ScriptCollider3d>),
    /// Explicit validation or unsupported-operation error (appended for ABI compatibility).
    Error(ScriptCollisionError),
}

/// Host-side trait implemented by the engine's collision layer to service script queries
/// without copying BVH structures into guest memory.
pub trait ScriptCollisionHost: Send + Sync {
    fn handle_request(&self, request: ScriptCollisionRequest) -> ScriptCollisionResponse;
}

/// Dispatches a `ScriptCollisionRequest` across the WASM host import when compiled for `wasm32`.
#[cfg(target_arch = "wasm32")]
pub(crate) fn wasm_dispatch_collision(request: ScriptCollisionRequest) -> ScriptCollisionResponse {
    #[link(wasm_import_module = "env")]
    unsafe extern "C" {
        fn replicant_collision_call(req_ptr: u32, req_len: u32) -> u64;
    }

    let Ok(bytes) = postcard::to_stdvec(&request) else {
        return ScriptCollisionResponse::Unavailable;
    };
    let packed = unsafe { replicant_collision_call(bytes.as_ptr() as u32, bytes.len() as u32) };
    if packed == 0 {
        return ScriptCollisionResponse::Unavailable;
    }
    let (ptr, len) = crate::wasm_abi::unpack_ptr_len(packed);
    if ptr == 0 || len == 0 {
        return ScriptCollisionResponse::Unavailable;
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr as usize as *const u8, len as usize) };
    let resp = postcard::from_bytes(slice).unwrap_or(ScriptCollisionResponse::Unavailable);
    unsafe { crate::wasm_abi::guest_dealloc(ptr, len) };
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_space_postcard_round_trip_and_append_only_discriminants() {
        // Verify existing variant discriminants are unchanged (0, 1, 2) and HalfSpace is appended at 3.
        let c2 = postcard::to_stdvec(&ScriptShape2d::Circle { radius: 1.0 }).unwrap();
        assert_eq!(c2[0], 0);
        let b2 = postcard::to_stdvec(&ScriptShape2d::Box {
            half_extents: Vec2::ONE,
        })
        .unwrap();
        assert_eq!(b2[0], 1);
        let cap2 = postcard::to_stdvec(&ScriptShape2d::Capsule {
            half_height: 1.0,
            radius: 0.5,
        })
        .unwrap();
        assert_eq!(cap2[0], 2);
        let hs2 = ScriptShape2d::HalfSpace { normal: Vec2::Y };
        let hs2_bytes = postcard::to_stdvec(&hs2).unwrap();
        assert_eq!(hs2_bytes[0], 3);
        assert_eq!(
            postcard::from_bytes::<ScriptShape2d>(&hs2_bytes).unwrap(),
            hs2
        );

        let hs3 = ScriptShape3d::HalfSpace {
            normal: Vec3::NEG_Z,
        };
        let hs3_bytes = postcard::to_stdvec(&hs3).unwrap();
        assert_eq!(hs3_bytes[0], 3);
        assert_eq!(
            postcard::from_bytes::<ScriptShape3d>(&hs3_bytes).unwrap(),
            hs3
        );

        // Round-trip request & explicit Error response over postcard (WASM wire format).
        let req = ScriptCollisionRequest::ShapeCast2d {
            shape: hs2,
            position: Vec2::new(1.0, 2.0),
            rotation: 0.25,
            delta: Vec2::new(0.0, -5.0),
            filter: ScriptQueryFilter::SOLID_ALL,
        };
        let req_bytes = postcard::to_stdvec(&req).unwrap();
        assert_eq!(
            postcard::from_bytes::<ScriptCollisionRequest>(&req_bytes).unwrap(),
            req
        );

        let err_resp =
            ScriptCollisionResponse::Error(ScriptCollisionError::InvalidHalfSpaceNormal);
        let err_bytes = postcard::to_stdvec(&err_resp).unwrap();
        assert_eq!(
            postcard::from_bytes::<ScriptCollisionResponse>(&err_bytes).unwrap(),
            err_resp
        );
    }
}
