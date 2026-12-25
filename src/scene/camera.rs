use glam::{Mat4, Vec3};
use replicant_gfx::{DrawPhaseMask, Frustum, ViewId};
use serde::{Deserialize, Serialize};

use super::manager::LayerMask;
use super::transform::GlobalTransform;

/// Projection model for a [`Camera`] ECS component (right-handed, `[0, 1]` NDC depth).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Projection {
    Perspective {
        fov_y_radians: f32,
        near: f32,
        far: f32,
    },
    Orthographic {
        half_height: f32,
        near: f32,
        far: f32,
    },
}

impl Default for Projection {
    fn default() -> Self {
        Self::Perspective {
            fov_y_radians: 60.0_f32.to_radians(),
            near: 0.1,
            far: 1000.0,
        }
    }
}

impl Projection {
    #[inline]
    #[must_use]
    pub const fn near_far(self) -> (f32, f32) {
        match self {
            Self::Perspective { near, far, .. } | Self::Orthographic { near, far, .. } => {
                (near, far)
            }
        }
    }

    /// Builds a right-handed `[0, 1]` depth projection matrix.
    ///
    /// When `flip_y` is `true`, negates `y_axis.y` for Vulkan's top-down clip space
    /// paired with a positive-height viewport and `FrontFace::CounterClockwise`.
    #[must_use]
    pub fn matrix(self, aspect_ratio: f32, flip_y: bool) -> Mat4 {
        let aspect = aspect_ratio.max(1e-4);
        let mut proj = match self {
            Self::Perspective {
                fov_y_radians,
                near,
                far,
            } => Mat4::perspective_rh(fov_y_radians, aspect, near, far),
            Self::Orthographic {
                half_height,
                near,
                far,
            } => {
                let half_width = half_height * aspect;
                Mat4::orthographic_rh(
                    -half_width,
                    half_width,
                    -half_height,
                    half_height,
                    near,
                    far,
                )
            }
        };
        if flip_y {
            proj.y_axis.y = -proj.y_axis.y;
        }
        proj
    }
}

/// Camera ECS component paired with a [`GlobalTransform`] (and [`super::Transform`]) to define
/// a renderable [`ViewId`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    pub view_id: ViewId,
    pub projection: Projection,
    pub aspect_ratio: f32,
    pub clear_color: [f32; 4],
    pub phases: DrawPhaseMask,
    /// Negates clip-space Y in the projection matrix (enabled by default for Vulkan).
    pub flip_y: bool,
    /// Enables CPU frustum culling against mesh AABBs during scene extraction (enabled by default).
    pub frustum_culling: bool,
    /// Bitmask of [`super::IsolationLayer`]s visible to this camera (defaults to [`LayerMask::DEFAULT`]).
    pub render_layers: LayerMask,
    pub active: bool,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            view_id: ViewId(0),
            projection: Projection::default(),
            aspect_ratio: 16.0 / 9.0,
            clear_color: [0.06, 0.08, 0.14, 1.0],
            phases: DrawPhaseMask::OPAQUE
                | DrawPhaseMask::ALPHA_MASK
                | DrawPhaseMask::TRANSPARENT
                | DrawPhaseMask::OVERLAY,
            flip_y: true,
            frustum_culling: true,
            render_layers: LayerMask::DEFAULT,
            active: true,
        }
    }
}

impl Camera {
    #[must_use]
    pub fn perspective(fov_y_radians: f32, aspect_ratio: f32, near: f32, far: f32) -> Self {
        Self {
            projection: Projection::Perspective {
                fov_y_radians,
                near,
                far,
            },
            aspect_ratio,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn orthographic(half_height: f32, aspect_ratio: f32, near: f32, far: f32) -> Self {
        Self {
            projection: Projection::Orthographic {
                half_height,
                near,
                far,
            },
            aspect_ratio,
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
    pub const fn with_clear_color(mut self, clear_color: [f32; 4]) -> Self {
        self.clear_color = clear_color;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_phases(mut self, phases: DrawPhaseMask) -> Self {
        self.phases = phases;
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
    pub const fn with_frustum_culling(mut self, enabled: bool) -> Self {
        self.frustum_culling = enabled;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_render_layers(mut self, render_layers: LayerMask) -> Self {
        self.render_layers = render_layers;
        self
    }

    /// Computes the right-handed view matrix from the camera's world [`GlobalTransform`].
    #[inline]
    #[must_use]
    pub fn view_matrix(transform: &GlobalTransform) -> Mat4 {
        Mat4::look_to_rh(transform.translation(), transform.forward(), transform.up())
    }

    /// Computes the camera's projection matrix.
    #[inline]
    #[must_use]
    pub fn projection_matrix(&self) -> Mat4 {
        self.projection.matrix(self.aspect_ratio, self.flip_y)
    }

    /// Computes `projection * view`.
    #[inline]
    #[must_use]
    pub fn view_projection(&self, transform: &GlobalTransform) -> Mat4 {
        self.projection_matrix() * Self::view_matrix(transform)
    }

    /// Extracts the world-space view [`Frustum`] from `projection * view`.
    #[inline]
    #[must_use]
    pub fn frustum(&self, transform: &GlobalTransform) -> Frustum {
        Frustum::from_view_projection(self.view_projection(transform))
    }

    /// Computes normalized view-space depth in `[0.0, 1.0]` for draw-list sorting.
    #[inline]
    #[must_use]
    pub fn normalized_depth(&self, transform: &GlobalTransform, world_position: Vec3) -> f32 {
        let (near, far) = self.projection.near_far();
        let span = (far - near).max(1e-5);
        let dist = (world_position - transform.translation()).dot(transform.forward());
        ((dist - near) / span).clamp(0.0, 1.0)
    }
}
