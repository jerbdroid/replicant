//! 2D gameplay & UI helpers: 9-slice [`SpriteSlice`] and [`SpriteSheetAnimation`].

use cerberus::ecs::QueryView;
use cerberus::scheduler::Res;
use glam::{Mat4, Vec2};
use replicant_gfx::{BindlessSamplerIndex, BindlessTextureIndex, Color, GpuSpriteInstance};
use serde::{Deserialize, Serialize};

use super::atlas::AtlasRegionId;
use super::sprite::Sprite;
use crate::time::Time;

/// 9-slice border descriptor paired with [`Sprite`] to stretch UI panels, windows, and
/// platforms without distorting their corners or edges.
///
/// During `extract_sprites_2d_system`, a single entity with `(&Sprite, &SpriteSlice)` expands
/// into up to 9 [`GpuSpriteInstance`] quads inside the same bindless mega-batch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpriteSlice {
    /// World-space border thicknesses `[left, right, top, bottom]`.
    pub left: f32,
    pub right: f32,
    pub top: f32,
    pub bottom: f32,
    /// Normalized border fractions inside the sprite's UV rect `[0.0, 0.5]`.
    pub uv_left: f32,
    pub uv_right: f32,
    pub uv_top: f32,
    pub uv_bottom: f32,
}

impl SpriteSlice {
    /// Creates a symmetric 9-slice with equal world border thickness and UV margin on all 4 sides.
    #[inline]
    #[must_use]
    pub const fn uniform(world_border: f32, uv_margin: f32) -> Self {
        Self {
            left: world_border,
            right: world_border,
            top: world_border,
            bottom: world_border,
            uv_left: uv_margin,
            uv_right: uv_margin,
            uv_top: uv_margin,
            uv_bottom: uv_margin,
        }
    }

    /// Creates a 9-slice from pixel margins on a source texture/region of `source_px` at `ppu`.
    #[must_use]
    pub fn from_pixel_margins(
        source_px: Vec2,
        left_px: f32,
        right_px: f32,
        top_px: f32,
        bottom_px: f32,
        ppu: f32,
    ) -> Self {
        let p = ppu.max(1e-4);
        let sw = source_px.x.max(1.0);
        let sh = source_px.y.max(1.0);
        Self {
            left: left_px / p,
            right: right_px / p,
            top: top_px / p,
            bottom: bottom_px / p,
            uv_left: (left_px / sw).clamp(0.0, 0.5),
            uv_right: (right_px / sw).clamp(0.0, 0.5),
            uv_top: (top_px / sh).clamp(0.0, 0.5),
            uv_bottom: (bottom_px / sh).clamp(0.0, 0.5),
        }
    }

    /// Expands this 9-slice into up to 9 [`GpuSpriteInstance`] quads, invoking `emit` for each
    /// non-degenerate patch.
    #[allow(clippy::too_many_arguments)]
    pub fn expand_instances(
        &self,
        world: Mat4,
        total_size: Vec2,
        anchor: Vec2,
        uv_min: [f32; 2],
        uv_max: [f32; 2],
        color: Color,
        flags: u32,
        texture: Option<BindlessTextureIndex>,
        sampler: BindlessSamplerIndex,
        mut emit: impl FnMut(GpuSpriteInstance),
    ) {
        let sx = total_size.x.max(0.0);
        let sy = total_size.y.max(0.0);
        if sx <= 1e-6 || sy <= 1e-6 {
            return;
        }

        // Clamp world borders so opposite edges never overlap if total_size is small.
        let horiz_sum = (self.left.max(0.0) + self.right.max(0.0)).max(1e-6);
        let h_scale = if horiz_sum > sx { sx / horiz_sum } else { 1.0 };
        let wl = self.left.max(0.0) * h_scale;
        let wr = self.right.max(0.0) * h_scale;
        let wm = (sx - wl - wr).max(0.0);

        let vert_sum = (self.bottom.max(0.0) + self.top.max(0.0)).max(1e-6);
        let v_scale = if vert_sum > sy { sy / vert_sum } else { 1.0 };
        let wb = self.bottom.max(0.0) * v_scale;
        let wt = self.top.max(0.0) * v_scale;
        let vm = (sy - wb - wt).max(0.0);

        let x_widths = [wl, wm, wr];
        let x_offsets = [0.0, wl, wl + wm];
        // +Y up: row 0 = bottom, row 1 = middle, row 2 = top.
        let y_heights = [wb, vm, wt];
        let y_offsets = [0.0, wb, wb + vm];

        let du = uv_max[0] - uv_min[0];
        let dv = uv_max[1] - uv_min[1];
        let ul = self.uv_left.clamp(0.0, 0.5);
        let ur = self.uv_right.clamp(0.0, 0.5);
        let ut = self.uv_top.clamp(0.0, 0.5);
        let ub = self.uv_bottom.clamp(0.0, 0.5);

        let u_stops = [
            uv_min[0],
            uv_min[0] + du * ul,
            uv_max[0] - du * ur,
            uv_max[0],
        ];
        // Texture V=0 is top, V=1 is bottom:
        // row 0 (bottom) -> [1 - ub, 1], row 1 (mid) -> [ut, 1 - ub], row 2 (top) -> [0, ut].
        let v_ranges = [
            (uv_max[1] - dv * ub, uv_max[1]),
            (uv_min[1] + dv * ut, uv_max[1] - dv * ub),
            (uv_min[1], uv_min[1] + dv * ut),
        ];

        let x_axis = world.x_axis.truncate().truncate();
        let y_axis = world.y_axis.truncate().truncate();
        let base_origin =
            world.w_axis.truncate().truncate() - x_axis * (sx * anchor.x) - y_axis * (sy * anchor.y);

        for row in 0..3 {
            let ph = y_heights[row];
            if ph <= 1e-6 {
                continue;
            }
            let (v0, v1) = v_ranges[row];
            for col in 0..3 {
                let pw = x_widths[col];
                if pw <= 1e-6 {
                    continue;
                }
                let patch_origin = base_origin + x_axis * x_offsets[col] + y_axis * y_offsets[row];
                let mut patch_world = world;
                patch_world.w_axis.x = patch_origin.x;
                patch_world.w_axis.y = patch_origin.y;

                emit(GpuSpriteInstance::from_world_matrix(
                    patch_world,
                    Vec2::new(pw, ph),
                    Vec2::ZERO,
                    [u_stops[col], v0],
                    [u_stops[col + 1], v1],
                    color,
                    flags,
                    texture,
                    sampler,
                ));
            }
        }
    }
}

/// Frame-based spritesheet animation component paired with [`Sprite`].
///
/// Driven automatically during `Update` by [`advance_sprite_animations_system`] (registered by
/// [`crate::plugins::Sprite2dPlugin`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpriteSheetAnimation {
    pub frames: Vec<AtlasRegionId>,
    pub fps: f32,
    pub looping: bool,
    pub playing: bool,
    pub current_frame: usize,
    pub elapsed: f32,
}

impl Default for SpriteSheetAnimation {
    fn default() -> Self {
        Self {
            frames: Vec::new(),
            fps: 12.0,
            looping: true,
            playing: true,
            current_frame: 0,
            elapsed: 0.0,
        }
    }
}

impl SpriteSheetAnimation {
    #[must_use]
    pub fn new(frames: Vec<AtlasRegionId>, fps: f32) -> Self {
        Self {
            frames,
            fps: fps.max(1e-3),
            ..Self::default()
        }
    }

    /// Creates an animation from a contiguous range of [`AtlasRegionId`] indices `start..end`.
    #[must_use]
    pub fn from_range(start: u32, end: u32, fps: f32) -> Self {
        let frames = (start..end).map(AtlasRegionId).collect();
        Self::new(frames, fps)
    }

    #[inline]
    #[must_use]
    pub const fn with_looping(mut self, looping: bool) -> Self {
        self.looping = looping;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_playing(mut self, playing: bool) -> Self {
        self.playing = playing;
        self
    }

    /// Resets playback to frame 0.
    pub fn restart(&mut self) {
        self.current_frame = 0;
        self.elapsed = 0.0;
        self.playing = true;
    }

    /// Advances the animation by `delta_secs` and returns the active [`AtlasRegionId`], if any.
    pub fn advance(&mut self, delta_secs: f32) -> Option<AtlasRegionId> {
        if self.frames.is_empty() {
            return None;
        }
        if self.playing && self.fps > 0.0 && delta_secs > 0.0 {
            let frame_duration = 1.0 / self.fps;
            self.elapsed += delta_secs;
            while self.elapsed >= frame_duration {
                self.elapsed -= frame_duration;
                if self.current_frame + 1 < self.frames.len() {
                    self.current_frame += 1;
                } else if self.looping {
                    self.current_frame = 0;
                } else {
                    self.current_frame = self.frames.len() - 1;
                    self.playing = false;
                    self.elapsed = 0.0;
                    break;
                }
            }
        }
        let idx = self.current_frame.min(self.frames.len() - 1);
        Some(self.frames[idx])
    }
}

/// Worker-eligible system that advances all simulating [`SpriteSheetAnimation`] components
/// using their owning scene's [`crate::scene::SceneTime`] (or global [`Time`] for untagged
/// entities) and writes the active [`AtlasRegionId`] onto their paired [`Sprite`].
pub fn advance_sprite_animations_system(
    time: Res<Time>,
    scene_manager: Res<crate::scene::SceneManager>,
    mut query: QueryView<(
        &mut SpriteSheetAnimation,
        &mut Sprite,
        Option<&crate::scene::SceneMember>,
    )>,
) {
    query.for_each_slices(|_, (anims, sprites, members)| {
        for (idx, (anim, sprite)) in anims.iter_mut().zip(sprites.iter_mut()).enumerate() {
            let member = members.map(|m| &m[idx]);
            if !crate::scene::entity_is_simulating(member) {
                continue;
            }
            let dt = scene_manager.delta_secs_for(member, &time);
            if let Some(region) = anim.advance(dt) {
                sprite.region = Some(region);
            }
        }
    });
}
