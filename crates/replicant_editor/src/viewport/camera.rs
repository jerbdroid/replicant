//! Transient 2D editor camera (pan/zoom) and 2D world grid overlay.

use cerberus::ecs::{Entity, QueryView};
use cerberus::scheduler::{Res, ResMut};
use glam::{Vec2, Vec3};
use replicant::{
    Camera2d, Color, DebugDraw, LayerMask, OptRes, ScalingMode2d, SceneMember, Transform,
    ViewportScale, camera_is_visible, entity_visible_to_layers,
};

use super::ViewportMode;
use crate::host::focus::EditorFocusState;
use crate::host::mode::EditorMode;

/// Zero-sized marker tag attached to the editor's transient `Camera2d` entity.
#[derive(Debug, Clone, Copy, Default)]
pub struct EditorCamera2dTag;

/// Interactive 2D editor camera controller state stored as an ECS resource.
#[derive(Debug, Clone)]
pub struct EditorCamera2d {
    /// Camera center in 2D world units.
    pub center: Vec2,
    /// Base pixels per world unit.
    pub ppu: f32,
    /// Zoom multiplier (higher zooms in).
    pub zoom: f32,
    /// Minimum allowed zoom.
    pub min_zoom: f32,
    /// Maximum allowed zoom.
    pub max_zoom: f32,
    /// Whether the 2D world grid is visible.
    pub show_grid: bool,
    /// Whether the 2D grid spacing adapts dynamically to zoom level.
    /// When `false`, the grid stays fixed at [`Self::grid_spacing`] world units.
    pub adaptive_grid: bool,
    /// Base grid cell size in world units.
    pub grid_spacing: f32,
    /// Active isolation layer mask rendered by the editor's 2D viewport camera.
    pub render_layers: LayerMask,
    /// `Camera2d::sprite_ppu()` mirrored from the active scene's primary game camera so
    /// auto-sized sprites (`custom_size: None`) match Play mode world dimensions in Edit mode.
    pub scene_sprite_ppu: Option<f32>,
}

impl Default for EditorCamera2d {
    fn default() -> Self {
        Self {
            center: Vec2::ZERO,
            ppu: 32.0,
            zoom: 1.0,
            min_zoom: 0.1,
            max_zoom: 32.0,
            show_grid: true,
            adaptive_grid: false,
            grid_spacing: 1.0,
            render_layers: LayerMask::DEFAULT,
            scene_sprite_ppu: None,
        }
    }
}

impl EditorCamera2d {
    /// Resets the 2D editor camera to the origin at 1x zoom.
    pub fn reset(&mut self) {
        self.center = Vec2::ZERO;
        self.zoom = 1.0;
    }

    /// Effective logical pixels per world unit at the current zoom.
    #[inline]
    #[must_use]
    pub fn pixels_per_unit(&self) -> f32 {
        (self.ppu * self.zoom).max(0.001)
    }

    /// Effective world-unit spacing between adjacent grid lines.
    /// Fixed at `grid_spacing` when [`Self::adaptive_grid`] is `false`, or adjusted in
    /// powers of two to stay between ~18 and 96 logical pixels when `true`.
    #[must_use]
    pub fn effective_grid_step(&self) -> f32 {
        let ppu = self.pixels_per_unit();
        let mut step = self.grid_spacing.max(0.0625);
        if self.adaptive_grid {
            while step * ppu < 18.0 {
                step *= 2.0;
            }
            while step * ppu > 96.0 && step > 0.125 {
                step *= 0.5;
            }
        }
        step
    }

    /// Effective logical pixels per grid cell at the current editor zoom.
    #[inline]
    #[must_use]
    pub fn grid_pixels_per_step(&self) -> f32 {
        self.effective_grid_step() * self.pixels_per_unit()
    }

    /// Active game-camera pixels per grid cell (using [`Self::sprite_ppu`]).
    /// Reflects how many in-game pixels one grid cell spans once the game is running.
    #[inline]
    #[must_use]
    pub fn grid_game_pixels_per_step(&self) -> f32 {
        self.effective_grid_step() * self.sprite_ppu()
    }

    /// Base pixels-per-world-unit used to auto-size sprites without `custom_size`.
    /// Matches the active scene's primary game `Camera2d::sprite_ppu()` when present.
    #[inline]
    #[must_use]
    pub fn sprite_ppu(&self) -> f32 {
        self.scene_sprite_ppu.unwrap_or(self.ppu).max(1e-4)
    }

    /// Pans the camera by a delta in logical viewport pixels (screen +Y is down, world +Y is up).
    pub fn pan_pixels(&mut self, delta_logical_px: Vec2) {
        let ppu = self.pixels_per_unit();
        self.center.x -= delta_logical_px.x / ppu;
        self.center.y += delta_logical_px.y / ppu;
    }

    /// Zooms the camera multiplicatively while keeping the world point under `cursor_logical_px`
    /// anchored in place.
    pub fn zoom_at_cursor(
        &mut self,
        factor: f32,
        cursor_logical_px: Vec2,
        viewport_logical_size: Vec2,
    ) {
        let before = self.screen_to_world(cursor_logical_px, viewport_logical_size);
        self.zoom = (self.zoom * factor).clamp(self.min_zoom, self.max_zoom);
        let after = self.screen_to_world(cursor_logical_px, viewport_logical_size);
        self.center += before - after;
    }

    /// Converts a logical viewport pixel coordinate (origin top-left, +Y down) to 2D world space.
    #[must_use]
    pub fn screen_to_world(&self, screen_px: Vec2, viewport_logical_size: Vec2) -> Vec2 {
        let ppu = self.pixels_per_unit();
        let half = viewport_logical_size * 0.5;
        Vec2::new(
            self.center.x + (screen_px.x - half.x) / ppu,
            self.center.y - (screen_px.y - half.y) / ppu,
        )
    }

    /// Converts a 2D world point to logical viewport pixel coordinates (origin top-left, +Y down).
    #[must_use]
    pub fn world_to_screen(&self, world: Vec2, viewport_logical_size: Vec2) -> Vec2 {
        let ppu = self.pixels_per_unit();
        let half = viewport_logical_size * 0.5;
        Vec2::new(
            half.x + (world.x - self.center.x) * ppu,
            half.y - (world.y - self.center.y) * ppu,
        )
    }
}

/// Synchronizes [`EditorCamera2d`] state onto the transient editor [`Camera2d`] + [`Transform`].
///
/// In `EditorMode::Play` / `Paused`, yields control to any active game [`Camera2d`] if one exists.
pub fn sync_editor_camera_2d_system(
    mut editor_cam: ResMut<EditorCamera2d>,
    mode: Res<ViewportMode>,
    editor_mode: Res<EditorMode>,
    mut cams: QueryView<(
        Entity,
        &mut Camera2d,
        Option<&EditorCamera2dTag>,
        Option<&mut Transform>,
        Option<&SceneMember>,
    )>,
) {
    let mut active_game_cam: Option<(Entity, i32, f32)> = None;
    let mut has_game_cam_for_play = false;
    for (entity, cam, tag, _, member) in cams.iter_mut() {
        if tag.is_some() || !cam.active || !camera_is_visible(member) {
            continue;
        }
        has_game_cam_for_play = true;
        if cam.view_id.0 == 0 && entity_visible_to_layers(member, editor_cam.render_layers) {
            let replace = match active_game_cam {
                None => true,
                Some((prev_entity, prev_prio, _)) => {
                    cam.priority > prev_prio
                        || (cam.priority == prev_prio && entity.index() < prev_entity.index())
                }
            };
            if replace {
                active_game_cam = Some((entity, cam.priority, cam.sprite_ppu()));
            }
        }
    }

    editor_cam.scene_sprite_ppu = active_game_cam.map(|(_, _, ppu)| ppu);
    let has_game_cam = editor_mode.is_playing_or_paused() && has_game_cam_for_play;
    let editor_cam_active = *mode == ViewportMode::Mode2D && !has_game_cam;
    let sprite_ppu = editor_cam.sprite_ppu();
    let effective_zoom = (editor_cam.ppu * editor_cam.zoom) / sprite_ppu;

    for (_, cam, tag, tf, _) in cams.iter_mut() {
        if tag.is_none() {
            continue;
        }
        if let Some(tf) = tf {
            tf.translation = Vec3::new(editor_cam.center.x, editor_cam.center.y, 0.0);
        }
        cam.active = editor_cam_active;
        cam.priority = i32::MAX;
        cam.render_layers = editor_cam.render_layers;
        cam.scaling = ScalingMode2d::PixelsPerUnit {
            ppu: sprite_ppu,
            zoom: effective_zoom,
            use_dpi_scale: true,
        };
    }
}

/// Draws an adaptive 2D world grid and X/Y origin axes via [`DebugDraw`] when in 2D edit mode.
///
/// Uses a subtle teal tint when Entity Focus Mode is active so focus-origin axes are visually
/// distinct from full-scene world space.
pub fn draw_editor_2d_grid_system(
    editor_cam: Res<EditorCamera2d>,
    mode: Res<ViewportMode>,
    editor_mode: Res<EditorMode>,
    scale: Res<ViewportScale>,
    focus_state: OptRes<EditorFocusState>,
    mut debug_draw: ResMut<DebugDraw>,
) {
    if *mode != ViewportMode::Mode2D || !editor_mode.is_edit() || !editor_cam.show_grid {
        return;
    }

    let logical = scale.viewport_logical();
    if logical.x <= 1.0 || logical.y <= 1.0 {
        return;
    }

    let ppu = editor_cam.pixels_per_unit();
    let step = editor_cam.effective_grid_step();
    let show_grid_lines = step * ppu >= 4.0;

    let top_left = editor_cam.screen_to_world(Vec2::ZERO, logical);
    let bottom_right = editor_cam.screen_to_world(logical, logical);
    let min_x = top_left.x.min(bottom_right.x);
    let max_x = top_left.x.max(bottom_right.x);
    let min_y = top_left.y.min(bottom_right.y);
    let max_y = top_left.y.max(bottom_right.y);

    let is_focused = focus_state.get().is_some_and(EditorFocusState::is_focused);
    let (minor_color, major_color) = if is_focused {
        (
            Color::rgba(45, 95, 102, 115),
            Color::rgba(56, 148, 152, 175),
        )
    } else {
        (
            Color::rgba(72, 77, 92, 115),
            Color::rgba(97, 107, 128, 166),
        )
    };
    let x_axis_color = Color::rgba(217, 71, 82, 230);
    let y_axis_color = Color::rgba(77, 204, 107, 230);

    let start_ix = (min_x / step).floor() as i64;
    let end_ix = (max_x / step).ceil() as i64;
    for ix in start_ix..=end_ix {
        if ix != 0 && !show_grid_lines {
            continue;
        }
        let wx = ix as f32 * step;
        let sx = editor_cam.world_to_screen(Vec2::new(wx, 0.0), logical).x;
        let color = if ix == 0 {
            y_axis_color
        } else if ix % 4 == 0 {
            major_color
        } else {
            minor_color
        };
        debug_draw.line_2d(Vec2::new(sx, 0.0), Vec2::new(sx, logical.y), color);
    }

    let start_iy = (min_y / step).floor() as i64;
    let end_iy = (max_y / step).ceil() as i64;
    for iy in start_iy..=end_iy {
        if iy != 0 && !show_grid_lines {
            continue;
        }
        let wy = iy as f32 * step;
        let sy = editor_cam.world_to_screen(Vec2::new(0.0, wy), logical).y;
        let color = if iy == 0 {
            x_axis_color
        } else if iy % 4 == 0 {
            major_color
        } else {
            minor_color
        };
        debug_draw.line_2d(Vec2::new(0.0, sy), Vec2::new(logical.x, sy), color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screen_world_roundtrip_and_zoom_anchor() {
        let mut cam = EditorCamera2d::default();
        let viewport = Vec2::new(800.0, 600.0);
        let cursor = Vec2::new(250.0, 175.0);

        let w0 = cam.screen_to_world(cursor, viewport);
        let s0 = cam.world_to_screen(w0, viewport);
        assert!((s0 - cursor).length() < 1e-4);

        cam.zoom_at_cursor(2.0, cursor, viewport);
        let w1 = cam.screen_to_world(cursor, viewport);
        assert!((w1 - w0).length() < 1e-4);
    }
}
