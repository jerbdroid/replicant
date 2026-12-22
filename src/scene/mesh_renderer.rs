use replicant_gfx::{Aabb, AssetEpoch, DrawMobility, DrawPhaseMask, MaterialId, MeshId};

/// Cached world-space [`Aabb`] for a [`MeshRenderer`] entity.
///
/// Updated incrementally by [`super::update_world_bounds_system`] only when the entity's
/// [`super::TransformCache::generation`], `(mesh, submesh)`, or mesh [`AssetEpoch`] changes,
/// avoiding redundant `Aabb::transformed` work and full `Mat4` comparisons for static geometry
/// and multi-view rendering (e.g., main camera + directional shadow cascades).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldBounds {
    pub aabb: Aabb,
    cached_epoch: AssetEpoch,
    cached_mesh: MeshId,
    cached_transform_gen: u32,
    cached_submesh: u16,
    valid: bool,
}

impl Default for WorldBounds {
    fn default() -> Self {
        Self::new()
    }
}

impl WorldBounds {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            aabb: Aabb::EMPTY,
            cached_epoch: AssetEpoch(0),
            cached_mesh: MeshId::new(0, 0),
            cached_transform_gen: 0,
            cached_submesh: 0,
            valid: false,
        }
    }

    /// Returns `true` if `self.aabb` holds a valid computed world-space bounding box.
    #[inline]
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    /// Returns `true` if `self.aabb` was computed for the exact `(transform_gen, mesh, submesh)`
    /// (used when [`replicant_gfx::MeshRegistry::bounds_epoch`] has not changed).
    #[inline]
    #[must_use]
    pub fn is_fresh_gen(&self, transform_gen: u32, mesh: MeshId, submesh: u16) -> bool {
        self.valid
            && transform_gen != 0
            && self.cached_transform_gen == transform_gen
            && self.cached_mesh == mesh
            && self.cached_submesh == submesh
    }

    /// Returns `true` if `self.aabb` was computed for the exact
    /// `(transform_gen, mesh, submesh, epoch)`.
    #[inline]
    #[must_use]
    pub fn is_fresh_gen_with_epoch(
        &self,
        transform_gen: u32,
        mesh: MeshId,
        submesh: u16,
        epoch: AssetEpoch,
    ) -> bool {
        self.is_fresh_gen(transform_gen, mesh, submesh) && self.cached_epoch == epoch
    }

    /// Stores a newly computed world-space [`Aabb`] and its invalidation keys.
    #[inline]
    pub fn update(
        &mut self,
        aabb: Aabb,
        transform_gen: u32,
        mesh: MeshId,
        submesh: u16,
        epoch: AssetEpoch,
    ) {
        self.aabb = aabb;
        self.cached_epoch = epoch;
        self.cached_mesh = mesh;
        self.cached_transform_gen = transform_gen;
        self.cached_submesh = submesh;
        self.valid = true;
    }

    /// Forces recomputation on the next [`super::update_world_bounds_system`] pass.
    #[inline]
    pub fn invalidate(&mut self) {
        self.valid = false;
    }
}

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
