//! Optional 2D integer pixel-grid mover (Celeste-style sub-pixel remainder accumulator)
//! built on top of `CollisionWorld2d`.

use glam::Vec2;
use replicant_collision::{ColliderHandle, CollisionWorld2d, Pose2d, QueryFilter, Shape2d};
use serde::{Deserialize, Serialize};

use crate::state::DropThroughState;

/// Outcome of a `PixelGridMover2d::move_by` step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelMoveResult {
    /// Exact integer-snapped world position after stepping.
    pub position: Vec2,
    /// Collider hit along X, if any.
    pub hit_x: Option<ColliderHandle>,
    /// Collider hit along Y, if any.
    pub hit_y: Option<ColliderHandle>,
    /// Number of pixels nudged horizontally around a ceiling corner (0 if none).
    pub corner_nudged_x: i32,
}

/// Sub-pixel remainder accumulator for crisp integer-grid 2D pixel-art movement.
///
/// Accumulates fractional `f32` motion into `remainder`, steps 1 integer unit at a time on
/// X then Y using `CollisionWorld2d::overlap_shape`, zeroes remainder on axis collision,
/// and supports optional ceiling corner-nudging.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PixelGridMover2d {
    pub remainder: Vec2,
    /// Size of 1 pixel in world units (default `1.0`).
    pub pixel_size: f32,
    /// Maximum pixels to nudge left/right around a ceiling corner when moving upward (`0` disables).
    pub corner_nudge_px: i32,
}

impl Default for PixelGridMover2d {
    fn default() -> Self {
        Self {
            remainder: Vec2::ZERO,
            pixel_size: 1.0,
            corner_nudge_px: 2,
        }
    }
}

impl PixelGridMover2d {
    #[must_use]
    pub fn new(pixel_size: f32, corner_nudge_px: i32) -> Self {
        Self {
            remainder: Vec2::ZERO,
            pixel_size: pixel_size.max(1e-5),
            corner_nudge_px: corner_nudge_px.max(0),
        }
    }

    /// Moves `shape` starting at `start_pos` by fractional world displacement `delta`.
    pub fn move_by(
        &mut self,
        world: &CollisionWorld2d,
        shape: &Shape2d,
        start_pos: Vec2,
        delta: Vec2,
        filter: QueryFilter,
        drop_through: Option<&DropThroughState>,
    ) -> PixelMoveResult {
        let mut pos = start_pos;
        let mut hit_x = None;
        let mut hit_y = None;
        let mut corner_nudged_x = 0i32;
        let mut overlap_buf = Vec::new();

        // 1. Horizontal stepping (X).
        self.remainder.x += delta.x / self.pixel_size;
        let move_x = self.remainder.x.round() as i32;
        if move_x != 0 {
            self.remainder.x -= move_x as f32;
            let sign = move_x.signum();
            for _ in 0..move_x.abs() {
                let candidate = pos + Vec2::new(sign as f32 * self.pixel_size, 0.0);
                if let Some(blocker) = first_solid_overlap(
                    world,
                    shape,
                    candidate,
                    filter,
                    false,
                    drop_through,
                    &mut overlap_buf,
                ) {
                    hit_x = Some(blocker);
                    self.remainder.x = 0.0;
                    break;
                }
                pos = candidate;
            }
        }

        // 2. Vertical stepping (Y).
        self.remainder.y += delta.y / self.pixel_size;
        let move_y = self.remainder.y.round() as i32;
        if move_y != 0 {
            self.remainder.y -= move_y as f32;
            let sign = move_y.signum();
            let moving_down = sign < 0;

            for _ in 0..move_y.abs() {
                let candidate = pos + Vec2::new(0.0, sign as f32 * self.pixel_size);
                let blocker = first_solid_overlap(
                    world,
                    shape,
                    candidate,
                    filter,
                    moving_down,
                    drop_through,
                    &mut overlap_buf,
                );
                if let Some(b) = blocker {
                    // Optional ceiling corner-nudge when moving upward.
                    let mut nudged = false;
                    if sign > 0 && self.corner_nudge_px > 0 {
                        for dist in 1..=self.corner_nudge_px {
                            for dir in [1, -1] {
                                let test_pos = candidate
                                    + Vec2::new((dir * dist) as f32 * self.pixel_size, 0.0);
                                if first_solid_overlap(
                                    world,
                                    shape,
                                    test_pos,
                                    filter,
                                    false,
                                    drop_through,
                                    &mut overlap_buf,
                                )
                                .is_none()
                                {
                                    pos = test_pos;
                                    corner_nudged_x += dir * dist;
                                    nudged = true;
                                    break;
                                }
                            }
                            if nudged {
                                break;
                            }
                        }
                    }

                    if !nudged {
                        hit_y = Some(b);
                        self.remainder.y = 0.0;
                        break;
                    }
                } else {
                    pos = candidate;
                }
            }
        }

        PixelMoveResult {
            position: pos,
            hit_x,
            hit_y,
            corner_nudged_x,
        }
    }
}

fn first_solid_overlap(
    world: &CollisionWorld2d,
    shape: &Shape2d,
    pos: Vec2,
    filter: QueryFilter,
    moving_down: bool,
    drop_through: Option<&DropThroughState>,
    buf: &mut Vec<ColliderHandle>,
) -> Option<ColliderHandle> {
    buf.clear();
    world.overlap_shape(shape, Pose2d::from_translation(pos), filter, buf);
    for &h in buf.iter() {
        let Some(rec) = world.get(h) else {
            continue;
        };
        if rec.one_way.is_some() {
            if !moving_down {
                continue;
            }
            if drop_through.is_some_and(|dt| dt.is_ignored(h)) {
                continue;
            }
        }
        return Some(h);
    }
    None
}
