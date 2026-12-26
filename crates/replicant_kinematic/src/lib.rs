//! Decoupled 2D & 3D kinematic movement and game-feel layer built on [`replicant_collision`].
//!
//! Provides:
//! - Multi-plane contact velocity clipping (`clip_velocity_2d`, `clip_velocity_3d`)
//! - Structured multi-contact depenetration (`depenetrate_2d`, `depenetrate_3d`)
//! - Explicit `GroundState`, rotating `PlatformAttachment`, and `DropThroughState`
//! - Continuous swept `move_and_collide` & `move_and_slide` (slopes, strict step-up, floor-snap, one-way)
//! - Optional `PixelGridMover2d` (Celeste-style integer remainder stepping + corner nudging)

pub mod clip;
pub mod depenetrate;
pub mod dim2;
pub mod dim3;
pub mod pixel_grid;
pub mod state;

pub use clip::{clip_velocity_2d, clip_velocity_3d};
pub use depenetrate::{
    DepenetrationConfig, DepenetrationResult2d, DepenetrationResult3d, depenetrate_2d,
    depenetrate_3d,
};
pub use dim2::{
    KinematicConfig2d, MoveResult2d, SlideResult2d, move_and_collide_2d, move_and_slide_2d,
};
pub use dim3::{
    KinematicConfig3d, MoveResult3d, SlideResult3d, move_and_collide_3d, move_and_slide_3d,
};
pub use pixel_grid::{PixelGridMover2d, PixelMoveResult};
pub use state::{
    DropThroughState, GroundState2d, GroundState3d, PlatformAttachment2d, PlatformAttachment3d,
    PlatformPolicy,
};
