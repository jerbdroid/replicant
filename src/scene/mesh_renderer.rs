use replicant_gfx::{DrawMobility, DrawPhaseMask, MaterialId, MeshId};

/// Renderable mesh ECS component paired with a [`super::Transform`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshRenderer {
    pub mesh: MeshId,
    pub submesh: u16,
    pub material: MaterialId,
    pub phases: DrawPhaseMask,
    pub tint: [f32; 4],
    pub layer: u8,
    pub mobility: DrawMobility,
    pub visible: bool,
    /// When `true` (default), this renderer's mesh AABB is tested against active camera frustums
    /// during [`super::extract_scene_system`]. Set to `false` for skyboxes, vertex-displaced
    /// geometry without conservative bounds, or screen-space overlays.
    pub frustum_culled: bool,
}

impl MeshRenderer {
    #[inline]
    #[must_use]
    pub const fn new(mesh: MeshId, material: MaterialId) -> Self {
        Self {
            mesh,
            submesh: 0,
            material,
            phases: DrawPhaseMask::OPAQUE,
            tint: [1.0, 1.0, 1.0, 1.0],
            layer: 0,
            mobility: DrawMobility::Dynamic,
            visible: true,
            frustum_culled: true,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_submesh(mut self, submesh: u16) -> Self {
        self.submesh = submesh;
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
    pub const fn with_tint(mut self, tint: [f32; 4]) -> Self {
        self.tint = tint;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_layer(mut self, layer: u8) -> Self {
        self.layer = layer;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_mobility(mut self, mobility: DrawMobility) -> Self {
        self.mobility = mobility;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_frustum_culled(mut self, frustum_culled: bool) -> Self {
        self.frustum_culled = frustum_culled;
        self
    }
}
