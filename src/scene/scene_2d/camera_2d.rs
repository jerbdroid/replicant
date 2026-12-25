//! Dedicated 2D orthographic camera, scaling modes, pixel-snapping, and coordinate helpers.

use std::cmp::Reverse;

use cerberus::ecs::{Entity, QueryView};
use cerberus::scheduler::Res;
use glam::{Mat4, Vec2, Vec4};
use replicant_gfx::{UpscaleFilter, ViewId};
use serde::{Deserialize, Serialize};

use crate::plugins::render::ViewportScale;
use crate::scene::manager::LayerMask;
use crate::scene::transform::GlobalTransform;

/// Axis-aligned 2D rectangle in world space.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Rect2d {
    pub min: Vec2,
    pub max: Vec2,
}

impl Rect2d {
    #[inline]
    #[must_use]
    pub const fn new(min: Vec2, max: Vec2) -> Self {
        Self { min, max }
    }

    #[inline]
    #[must_use]
    pub fn from_center_half_extents(center: Vec2, half_extents: Vec2) -> Self {
        Self {
            min: center - half_extents,
            max: center + half_extents,
        }
    }

    #[inline]
    #[must_use]
    pub fn from_center_size(center: Vec2, size: Vec2) -> Self {
        Self::from_center_half_extents(center, size * 0.5)
    }

    #[inline]
    #[must_use]
    pub fn from_min_size(min: Vec2, size: Vec2) -> Self {
        Self {
            min,
            max: min + size,
        }
    }

    #[inline]
    #[must_use]
    pub fn width(self) -> f32 {
        (self.max.x - self.min.x).max(0.0)
    }

    #[inline]
    #[must_use]
    pub fn height(self) -> f32 {
        (self.max.y - self.min.y).max(0.0)
    }

    #[inline]
    #[must_use]
    pub fn size(self) -> Vec2 {
        Vec2::new(self.width(), self.height())
    }

    #[inline]
    #[must_use]
    pub fn center(self) -> Vec2 {
        (self.min + self.max) * 0.5
    }

    #[inline]
    #[must_use]
    pub fn intersects(self, other: Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
    }

    #[inline]
    #[must_use]
    pub fn contains(self, point: Vec2) -> bool {
        point.x >= self.min.x
            && point.x <= self.max.x
            && point.y >= self.min.y
            && point.y <= self.max.y
    }
}

/// How [`Camera2d`] maps viewport dimensions to world-space orthographic extents.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ScalingMode2d {
    /// Fixed world height; world width scales with viewport aspect ratio.
    FixedHeight(f32),
    /// Fixed world width; world height scales with viewport aspect ratio.
    FixedWidth(f32),
    /// Exact pixel-density projection: 1 world unit equals `ppu * zoom` pixels.
    PixelsPerUnit {
        /// Base pixels per world unit (e.g. `16.0` or `32.0` for pixel art, `1.0` for pixel coords).
        ppu: f32,
        /// Integer or fractional camera zoom multiplier (higher zooms in).
        zoom: f32,
        /// When `true`, multiplies by the window's DPI `scale_factor` so world size stays
        /// consistent across HiDPI displays.
        use_dpi_scale: bool,
    },
}

impl Default for ScalingMode2d {
    fn default() -> Self {
        Self::PixelsPerUnit {
            ppu: 1.0,
            zoom: 1.0,
            use_dpi_scale: false,
        }
    }
}

/// How a [`PixelSnapMode::VirtualCanvas`] fits inside the physical window backbuffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum VirtualFit {
    /// Largest integer scale (`>= 1`) that fits inside the backbuffer, centered with letterbox bars.
    #[default]
    IntegerScale,
    /// Aspect-preserving floating-point scale centered with letterbox bars.
    Letterbox,
    /// Aspect-preserving scale that fills the backbuffer, cropping overflow edges.
    Crop,
    /// Non-uniformly stretches the virtual canvas to fill the entire backbuffer.
    Stretch,
}

/// Pixel-snapping strategy for crisp pixel-art rendering.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum PixelSnapMode {
    /// Smooth sub-pixel camera and sprite positioning.
    #[default]
    Disabled,
    /// Snaps camera translation and sprite world positions to the texel grid (`1.0 / ppu`),
    /// applying a half-texel offset on odd viewport dimensions so texel centers align 1:1.
    WorldGrid { ppu: f32 },
    /// Renders the entire 2D scene into a low-resolution transient offscreen texture
    /// (`width x height`), then upscales to the backbuffer using [`VirtualFit`] and
    /// [`UpscaleFilter`] while keeping UI/text overlays at native DPI resolution.
    VirtualCanvas {
        width: u32,
        height: u32,
        fit: VirtualFit,
        upscale_sharp_bilinear: bool,
    },
}

/// Dedicated 2D orthographic camera ECS component paired with [`GlobalTransform`].
///
/// Uses right-handed `+X` right, `+Y` up world coordinates with `[0, 1]` NDC depth.
/// Default `near = -1000.0` and `far = 1000.0` so a camera at `z = 0` sees sprites at `z = 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera2d {
    pub view_id: ViewId,
    pub scaling: ScalingMode2d,
    pub pixel_snap: PixelSnapMode,
    pub near: f32,
    pub far: f32,
    pub clear_color: [f32; 4],
    /// Negates clip-space Y in the projection matrix (enabled by default for Vulkan).
    pub flip_y: bool,
    /// Enables 2D AABB culling of sprites against the camera's visible world rect.
    pub culling: bool,
    /// Bitmask of [`crate::scene::IsolationLayer`]s visible to this camera (defaults to [`LayerMask::DEFAULT`]).
    pub render_layers: LayerMask,
    /// Selection priority when multiple active 2D cameras share the same [`ViewId`] (higher wins).
    pub priority: i32,
    pub active: bool,
    /// Synchronized physical viewport size in pixels (updated by [`sync_camera_2d_viewport_system`]).
    pub viewport_physical: (u32, u32),
    /// Synchronized OS DPI scale factor (updated by [`sync_camera_2d_viewport_system`]).
    pub scale_factor: f32,
}

impl Default for Camera2d {
    fn default() -> Self {
        Self {
            view_id: ViewId(0),
            scaling: ScalingMode2d::default(),
            pixel_snap: PixelSnapMode::Disabled,
            near: -1000.0,
            far: 1000.0,
            clear_color: [0.06, 0.08, 0.14, 1.0],
            flip_y: true,
            culling: true,
            render_layers: LayerMask::DEFAULT,
            priority: 0,
            active: true,
            viewport_physical: (1280, 720),
            scale_factor: 1.0,
        }
    }
}

impl Camera2d {
    /// Creates a 2D camera with fixed vertical world height.
    #[must_use]
    pub fn fixed_height(height: f32) -> Self {
        Self {
            scaling: ScalingMode2d::FixedHeight(height),
            ..Self::default()
        }
    }

    /// Creates a 2D camera with fixed horizontal world width.
    #[must_use]
    pub fn fixed_width(width: f32) -> Self {
        Self {
            scaling: ScalingMode2d::FixedWidth(width),
            ..Self::default()
        }
    }

    /// Creates a pixel-density 2D camera (`1 world unit = ppu * zoom` pixels).
    #[must_use]
    pub fn pixels_per_unit(ppu: f32, zoom: f32) -> Self {
        Self {
            scaling: ScalingMode2d::PixelsPerUnit {
                ppu,
                zoom,
                use_dpi_scale: false,
            },
            ..Self::default()
        }
    }

    /// Creates a pixel-snapped orthographic 2D camera ideal for crisp pixel-art games.
    #[must_use]
    pub fn pixel_perfect(ppu: f32, zoom: f32) -> Self {
        Self {
            scaling: ScalingMode2d::PixelsPerUnit {
                ppu,
                zoom,
                use_dpi_scale: false,
            },
            pixel_snap: PixelSnapMode::WorldGrid { ppu },
            ..Self::default()
        }
    }

    /// Creates a virtual-resolution pixel-art camera (e.g. `320x180` at `16` PPU) that renders
    /// to an offscreen low-res target and integer-upscales to the backbuffer.
    #[must_use]
    pub fn virtual_canvas(width: u32, height: u32, ppu: f32) -> Self {
        Self {
            scaling: ScalingMode2d::PixelsPerUnit {
                ppu,
                zoom: 1.0,
                use_dpi_scale: false,
            },
            pixel_snap: PixelSnapMode::VirtualCanvas {
                width: width.max(1),
                height: height.max(1),
                fit: VirtualFit::IntegerScale,
                upscale_sharp_bilinear: false,
            },
            ..Self::default()
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_view_id(mut self, view_id: ViewId) -> Self {
        self.view_id = view_id;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_pixel_snap(mut self, pixel_snap: PixelSnapMode) -> Self {
        self.pixel_snap = pixel_snap;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_clear_color(mut self, clear_color: [f32; 4]) -> Self {
        self.clear_color = clear_color;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_depth_range(mut self, near: f32, far: f32) -> Self {
        self.near = near;
        self.far = far;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_flip_y(mut self, flip_y: bool) -> Self {
        self.flip_y = flip_y;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_culling(mut self, enabled: bool) -> Self {
        self.culling = enabled;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_render_layers(mut self, render_layers: LayerMask) -> Self {
        self.render_layers = render_layers;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_viewport(mut self, width: u32, height: u32) -> Self {
        self.viewport_physical = (width, height);
        self
    }

    /// Returns the dimensions of the active 2D render target (the virtual canvas size when
    /// [`PixelSnapMode::VirtualCanvas`] is enabled, or `viewport_physical` otherwise).
    #[inline]
    #[must_use]
    pub fn render_target_dimensions(&self) -> (u32, u32) {
        match self.pixel_snap {
            PixelSnapMode::VirtualCanvas { width, height, .. } => (width.max(1), height.max(1)),
            PixelSnapMode::Disabled | PixelSnapMode::WorldGrid { .. } => (
                self.viewport_physical.0.max(1),
                self.viewport_physical.1.max(1),
            ),
        }
    }

    /// Computes the destination viewport rectangle `[x, y, width, height]` on the physical
    /// backbuffer for [`PixelSnapMode::VirtualCanvas`], or `None` when rendering directly
    /// to the backbuffer.
    #[must_use]
    pub fn virtual_canvas_rect(&self) -> Option<([i32; 4], (u32, u32), UpscaleFilter)> {
        let PixelSnapMode::VirtualCanvas {
            width,
            height,
            fit,
            upscale_sharp_bilinear,
        } = self.pixel_snap
        else {
            return None;
        };
        let vw = width.max(1);
        let vh = height.max(1);
        let bw = self.viewport_physical.0.max(1);
        let bh = self.viewport_physical.1.max(1);

        let (dw, dh) = match fit {
            VirtualFit::IntegerScale => {
                let scale = (bw / vw).min(bh / vh).max(1);
                (vw * scale, vh * scale)
            }
            VirtualFit::Letterbox => {
                let s = (bw as f32 / vw as f32).min(bh as f32 / vh as f32);
                (
                    ((vw as f32 * s).round() as u32).max(1),
                    ((vh as f32 * s).round() as u32).max(1),
                )
            }
            VirtualFit::Crop => {
                let s = (bw as f32 / vw as f32).max(bh as f32 / vh as f32);
                (
                    ((vw as f32 * s).round() as u32).max(1),
                    ((vh as f32 * s).round() as u32).max(1),
                )
            }
            VirtualFit::Stretch => (bw, bh),
        };

        let x = (bw as i32 - dw as i32) / 2;
        let y = (bh as i32 - dh as i32) / 2;
        let filter = if upscale_sharp_bilinear {
            UpscaleFilter::SharpBilinear
        } else {
            UpscaleFilter::Nearest
        };
        Some(([x, y, dw as i32, dh as i32], (vw, vh), filter))
    }

    /// Returns the effective pixels-per-world-unit ratio for the current render target.
    #[must_use]
    pub fn effective_ppu(&self) -> f32 {
        let (rw, rh) = self.render_target_dimensions();
        let w = rw as f32;
        let h = rh as f32;
        match self.scaling {
            ScalingMode2d::FixedHeight(height) => h / height.max(1e-4),
            ScalingMode2d::FixedWidth(width) => w / width.max(1e-4),
            ScalingMode2d::PixelsPerUnit {
                ppu,
                zoom,
                use_dpi_scale,
            } => {
                let dpi = if use_dpi_scale
                    && !matches!(self.pixel_snap, PixelSnapMode::VirtualCanvas { .. })
                {
                    self.scale_factor.max(0.25)
                } else {
                    1.0
                };
                (ppu * zoom * dpi).max(1e-4)
            }
        }
    }

    /// Returns the base pixels-per-world-unit (ignoring zoom) used for auto-sizing sprites
    /// that do not specify `custom_size`.
    #[must_use]
    pub fn sprite_ppu(&self) -> f32 {
        match self.scaling {
            ScalingMode2d::PixelsPerUnit { ppu, .. } => ppu.max(1e-4),
            ScalingMode2d::FixedHeight(_) | ScalingMode2d::FixedWidth(_) => match self.pixel_snap {
                PixelSnapMode::WorldGrid { ppu } => ppu.max(1e-4),
                PixelSnapMode::Disabled | PixelSnapMode::VirtualCanvas { .. } => 1.0,
            },
        }
    }

    /// Computes orthographic half-width and half-height in world units.
    #[must_use]
    pub fn half_extents(&self) -> Vec2 {
        let (rw, rh) = self.render_target_dimensions();
        let w = rw as f32;
        let h = rh as f32;
        let aspect = w / h;
        match self.scaling {
            ScalingMode2d::FixedHeight(height) => {
                let half_h = (height * 0.5).max(1e-4);
                Vec2::new(half_h * aspect, half_h)
            }
            ScalingMode2d::FixedWidth(width) => {
                let half_w = (width * 0.5).max(1e-4);
                Vec2::new(half_w, half_w / aspect)
            }
            ScalingMode2d::PixelsPerUnit { .. } => {
                let eff_ppu = self.effective_ppu();
                Vec2::new((w * 0.5) / eff_ppu, (h * 0.5) / eff_ppu)
            }
        }
    }

    /// Snaps a 2D world-space coordinate to the configured pixel grid when
    /// [`PixelSnapMode::WorldGrid`] or [`PixelSnapMode::VirtualCanvas`] is active.
    #[inline]
    #[must_use]
    pub fn snap_world_xy(&self, pos: Vec2) -> Vec2 {
        match self.pixel_snap {
            PixelSnapMode::Disabled => pos,
            PixelSnapMode::WorldGrid { ppu } => {
                let p = ppu.max(1e-4);
                Vec2::new((pos.x * p).round() / p, (pos.y * p).round() / p)
            }
            PixelSnapMode::VirtualCanvas { .. } => {
                let p = self.effective_ppu();
                Vec2::new((pos.x * p).round() / p, (pos.y * p).round() / p)
            }
        }
    }

    /// Builds the right-handed `[0, 1]` orthographic projection matrix.
    #[must_use]
    pub fn projection_matrix(&self) -> Mat4 {
        let half = self.half_extents();
        let mut proj = Mat4::orthographic_rh(
            -half.x, half.x, -half.y, half.y, self.near, self.far,
        );
        if self.flip_y {
            proj.y_axis.y = -proj.y_axis.y;
        }
        proj
    }

    /// Computes the right-handed view matrix from `transform`, applying pixel-grid snapping
    /// and odd-viewport half-texel alignment when [`PixelSnapMode::WorldGrid`] is enabled.
    #[must_use]
    pub fn view_matrix(&self, transform: &GlobalTransform) -> Mat4 {
        let mut pos = transform.translation();
        if let PixelSnapMode::WorldGrid { ppu } = self.pixel_snap {
            let p = ppu.max(1e-4);
            let eff_ppu = self.effective_ppu();
            let odd_x = if self.viewport_physical.0 % 2 == 1 {
                0.5 / eff_ppu
            } else {
                0.0
            };
            let odd_y = if self.viewport_physical.1 % 2 == 1 {
                0.5 / eff_ppu
            } else {
                0.0
            };
            pos.x = (pos.x * p).round() / p + odd_x;
            pos.y = (pos.y * p).round() / p + odd_y;
        }
        Mat4::look_to_rh(pos, transform.forward(), transform.up())
    }

    /// Computes `projection * view`.
    #[inline]
    #[must_use]
    pub fn view_projection(&self, transform: &GlobalTransform) -> Mat4 {
        self.projection_matrix() * self.view_matrix(transform)
    }

    /// Computes the world-space 2D bounding rectangle visible to this camera (accounting for
    /// any camera Z-rotation).
    #[must_use]
    pub fn world_rect(&self, transform: &GlobalTransform) -> Rect2d {
        let half = self.half_extents();
        let center = transform.translation().truncate();
        let right = transform.right().truncate();
        let up = transform.up().truncate();

        let ex = right.x.abs() * half.x + up.x.abs() * half.y;
        let ey = right.y.abs() * half.x + up.y.abs() * half.y;
        Rect2d::from_center_half_extents(center, Vec2::new(ex, ey))
    }

    /// Converts a physical pixel coordinate (origin at top-left, `+Y` down) to a 2D world point,
    /// accounting for [`PixelSnapMode::VirtualCanvas`] letterboxing/cropping when active.
    #[must_use]
    pub fn screen_to_world(&self, transform: &GlobalTransform, physical_px: Vec2) -> Vec2 {
        let (rx, ry, rw, rh) = if let Some((rect, _, _)) = self.virtual_canvas_rect() {
            (
                rect[0] as f32,
                rect[1] as f32,
                rect[2].max(1) as f32,
                rect[3].max(1) as f32,
            )
        } else {
            (
                0.0,
                0.0,
                self.viewport_physical.0.max(1) as f32,
                self.viewport_physical.1.max(1) as f32,
            )
        };
        let u = (physical_px.x - rx) / rw;
        let v = (physical_px.y - ry) / rh;
        let ndc_x = u * 2.0 - 1.0;
        let ndc_y = if self.flip_y {
            v * 2.0 - 1.0
        } else {
            1.0 - v * 2.0
        };
        let inv_vp = self.view_projection(transform).inverse();
        let world = inv_vp * Vec4::new(ndc_x, ndc_y, 0.5, 1.0);
        if world.w.abs() > 1e-6 {
            Vec2::new(world.x / world.w, world.y / world.w)
        } else {
            Vec2::new(world.x, world.y)
        }
    }

    /// Converts a 2D world point to a physical pixel coordinate (origin at top-left, `+Y` down).
    #[must_use]
    pub fn world_to_screen(&self, transform: &GlobalTransform, world_pos: Vec2) -> Vec2 {
        let (rx, ry, rw, rh) = if let Some((rect, _, _)) = self.virtual_canvas_rect() {
            (
                rect[0] as f32,
                rect[1] as f32,
                rect[2].max(1) as f32,
                rect[3].max(1) as f32,
            )
        } else {
            (
                0.0,
                0.0,
                self.viewport_physical.0.max(1) as f32,
                self.viewport_physical.1.max(1) as f32,
            )
        };
        let clip = self.view_projection(transform) * Vec4::new(world_pos.x, world_pos.y, 0.0, 1.0);
        let ndc = if clip.w.abs() > 1e-6 {
            clip.truncate() / clip.w
        } else {
            clip.truncate()
        };
        let px_x = rx + (ndc.x * 0.5 + 0.5) * rw;
        let px_y = if self.flip_y {
            ry + (ndc.y * 0.5 + 0.5) * rh
        } else {
            ry + (0.5 - ndc.y * 0.5) * rh
        };
        Vec2::new(px_x, px_y)
    }
}

/// Returns `true` if `candidate` should replace `current` as the active 2D camera.
///
/// Selection is deterministic and independent of ECS archetype iteration order:
/// 1. Primary view (`ViewId(0)`) is preferred over non-zero view IDs.
/// 2. Higher [`Camera2d::priority`] wins.
/// 3. Lower [`Entity::index`] breaks remaining ties.
#[inline]
#[must_use]
pub fn prefer_active_camera_2d(
    current: Option<(Entity, &Camera2d)>,
    candidate: (Entity, &Camera2d),
) -> bool {
    let Some((cur_entity, cur_cam)) = current else {
        return true;
    };
    let (cand_entity, cand_cam) = candidate;
    let cur_key = (
        cur_cam.view_id == ViewId(0),
        cur_cam.priority,
        Reverse(cur_entity.index()),
    );
    let cand_key = (
        cand_cam.view_id == ViewId(0),
        cand_cam.priority,
        Reverse(cand_entity.index()),
    );
    cand_key > cur_key
}

/// Worker-eligible system that keeps primary [`Camera2d`] (`ViewId(0)`) viewport dimensions
/// and DPI scale synchronized with [`ViewportScale`].
pub fn sync_camera_2d_viewport_system(
    scale: Res<ViewportScale>,
    mut cameras: QueryView<&mut Camera2d>,
) {
    let dims = scale.viewport_physical;
    let factor = scale.scale_factor;
    cameras.for_each_slices(|_, cams| {
        for cam in cams.iter_mut() {
            if cam.view_id == ViewId(0) {
                cam.viewport_physical = dims;
                cam.scale_factor = factor;
            }
        }
    });
}
