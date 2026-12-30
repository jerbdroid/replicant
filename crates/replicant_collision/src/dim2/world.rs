//! 2D `CollisionWorld2d`: generational collider registry, broadphase management,
//! and deterministic, buffer-reuse spatial query API.

use glam::Vec2;

use crate::broadphase::{DynamicAabbTree, ProxyId, StaticBvh};
use crate::contact::{
    ClosestPointHit2d, ContactManifold2d, DistanceResult2d, EpaFailureReason, PenetrationStatus,
    RayHit2d, SweepHit2d, SweepStatus,
};
use crate::dim2::narrowphase::analytic::{
    closest_point_shape_2d, contains_point_shape_2d, half_space_overlaps_aabb_2d, raycast_shape_2d,
};
use crate::dim2::narrowphase::gjk_epa::distance_2d;
use crate::dim2::narrowphase::manifold::penetration_2d;
use crate::dim2::narrowphase::sweep::sweep_2d;
use crate::dim2::pose::{Aabb2d, Pose2d, Ray2d};
use crate::dim2::shape::{Shape2d, ShapeSource2d, ShapeStore2d};
use crate::filter::{ColliderMobility, ColliderRole, CollisionFilter, QueryFilter};
use crate::handle::{ColliderHandle, IsolationId, ShapeId};
use crate::policy::{OneWayContext2d, OneWayPolicy2d, accept_one_way_2d};
use crate::validation::ShapeValidationError;

/// Descriptor used to insert a 2D collider into `CollisionWorld2d`.
#[derive(Debug, Clone)]
pub struct ColliderDesc2d {
    pub shape: ShapeSource2d,
    pub local_pose: Pose2d,
    pub world_pose: Pose2d,
    pub mobility: ColliderMobility,
    pub role: ColliderRole,
    pub filter: CollisionFilter,
    pub isolation: IsolationId,
    pub one_way: Option<OneWayPolicy2d>,
    pub surface_tag: u16,
    pub owner_id: u64,
    pub enabled: bool,
}

impl ColliderDesc2d {
    #[must_use]
    pub fn new(shape: Shape2d, world_pose: Pose2d) -> Self {
        Self {
            shape: ShapeSource2d::Inline(shape),
            local_pose: Pose2d::IDENTITY,
            world_pose,
            mobility: ColliderMobility::Static,
            role: ColliderRole::Solid,
            filter: CollisionFilter::ALL,
            isolation: IsolationId::DEFAULT,
            one_way: None,
            surface_tag: 0,
            owner_id: 0,
            enabled: true,
        }
    }
}

/// Stored metadata for an active 2D collider.
#[derive(Debug, Clone)]
pub struct ColliderRecord2d {
    pub shape_id: ShapeId,
    pub owns_shape: bool,
    pub local_pose: Pose2d,
    pub world_pose: Pose2d,
    pub cached_aabb: Aabb2d,
    pub mobility: ColliderMobility,
    pub role: ColliderRole,
    pub filter: CollisionFilter,
    pub isolation: IsolationId,
    pub one_way: Option<OneWayPolicy2d>,
    pub surface_tag: u16,
    pub owner_id: u64,
    pub enabled: bool,
    proxy_id: ProxyId,
}

impl ColliderRecord2d {
    #[inline]
    #[must_use]
    pub fn effective_pose(&self) -> Pose2d {
        self.world_pose.compose(self.local_pose)
    }
}

#[derive(Debug, Clone)]
struct ColliderSlot2d {
    generation: u32,
    record: Option<ColliderRecord2d>,
}

/// 2D collision & spatial query world (`Send + Sync`).
///
/// Mutations require `&mut self`; all spatial queries take `&self` for safe concurrent
/// execution across parallel systems.
#[derive(Debug, Default, Clone)]
pub struct CollisionWorld2d {
    shapes: ShapeStore2d,
    slots: Vec<ColliderSlot2d>,
    free_list: Vec<u32>,
    active_count: usize,
    static_bvh: StaticBvh<Aabb2d>,
    static_dirty: bool,
    dynamic_tree: DynamicAabbTree<Aabb2d>,
    unbounded: Vec<ColliderHandle>,
}

impl CollisionWorld2d {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub fn shapes(&self) -> &ShapeStore2d {
        &self.shapes
    }

    #[inline]
    #[must_use]
    pub fn shapes_mut(&mut self) -> &mut ShapeStore2d {
        &mut self.shapes
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.active_count
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.active_count == 0
    }

    /// Returns the slice of active, valid unbounded collider handles (e.g. `HalfSpace2d`).
    #[inline]
    #[must_use]
    pub fn unbounded_colliders(&self) -> &[ColliderHandle] {
        &self.unbounded
    }

    /// Validates a registered collider's shape and effective pose (Layer 1 & 3 validation).
    pub fn validate_collider(&self, handle: ColliderHandle) -> Result<(), ShapeValidationError> {
        let Some(rec) = self.get(handle) else {
            return Ok(());
        };
        let eff_pose = rec.effective_pose();
        if !eff_pose.translation.is_finite() || !eff_pose.rotation.is_finite() {
            return Err(ShapeValidationError::NonFinitePose);
        }
        self.shapes.validate_shape_id(rec.shape_id)?;
        if let Some(Shape2d::HalfSpace(hs)) = self.shapes.get(rec.shape_id) {
            if hs.world_normal(&eff_pose).is_none() {
                return Err(ShapeValidationError::InvalidHalfSpaceNormal);
            }
        }
        Ok(())
    }

    /// Validated collider insertion (Layer 1 enforcement).
    ///
    /// Rejects invalid half-space normals, non-finite poses, missing shared shapes,
    /// and `Compound` shapes containing `HalfSpace` or invalid children.
    pub fn try_insert_collider(
        &mut self,
        desc: ColliderDesc2d,
    ) -> Result<ColliderHandle, ShapeValidationError> {
        if !desc.world_pose.translation.is_finite()
            || !desc.world_pose.rotation.is_finite()
            || !desc.local_pose.translation.is_finite()
            || !desc.local_pose.rotation.is_finite()
        {
            return Err(ShapeValidationError::NonFinitePose);
        }
        let eff_pose = desc.world_pose.compose(desc.local_pose);
        match &desc.shape {
            ShapeSource2d::Inline(s) => {
                self.shapes.validate_shape(s)?;
                if let Shape2d::HalfSpace(hs) = s {
                    if hs.world_normal(&eff_pose).is_none() {
                        return Err(ShapeValidationError::InvalidHalfSpaceNormal);
                    }
                }
            }
            ShapeSource2d::Shared(id) => {
                self.shapes.validate_shape_id(*id)?;
                if let Some(Shape2d::HalfSpace(hs)) = self.shapes.get(*id) {
                    if hs.world_normal(&eff_pose).is_none() {
                        return Err(ShapeValidationError::InvalidHalfSpaceNormal);
                    }
                }
            }
        }
        Ok(self.insert_collider(desc))
    }

    /// Inserts a collider and returns its generational `ColliderHandle`.
    ///
    /// Invalid geometry (e.g. a deserialized `HalfSpace2d` with a zero/NaN normal or a `Compound`
    /// containing a `HalfSpace2d`) is safely excluded from broadphase and unbounded registries.
    pub fn insert_collider(&mut self, desc: ColliderDesc2d) -> ColliderHandle {
        let (shape_id, owns_shape) = match desc.shape {
            ShapeSource2d::Inline(s) => (self.shapes.insert(s), true),
            ShapeSource2d::Shared(id) => (id, false),
        };
        let eff_pose = desc.world_pose.compose(desc.local_pose);
        let is_unbounded = self.is_unbounded_shape(shape_id);
        let is_valid = self.is_valid_geometry(shape_id, eff_pose);
        let aabb = if is_unbounded {
            Aabb2d::from_center_half_extents(eff_pose.translation, Vec2::ZERO)
        } else {
            self.shapes
                .compute_world_aabb(shape_id, eff_pose)
                .unwrap_or_else(|| Aabb2d::from_center_half_extents(eff_pose.translation, Vec2::ZERO))
        };

        let (index, generation) = if let Some(idx) = self.free_list.pop() {
            let generation = self.slots[idx as usize].generation;
            (idx, generation)
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(ColliderSlot2d {
                generation: 1,
                record: None,
            });
            (idx, 1)
        };

        let handle = ColliderHandle::new(index, generation);
        let proxy_id = if is_unbounded {
            if desc.enabled && is_valid {
                self.add_unbounded(handle);
            }
            ProxyId::INVALID
        } else if !is_valid {
            ProxyId::INVALID
        } else {
            match desc.mobility {
                ColliderMobility::Static => {
                    self.static_dirty = true;
                    ProxyId::INVALID
                }
                ColliderMobility::Kinematic => {
                    if desc.enabled {
                        self.dynamic_tree.insert(aabb, handle)
                    } else {
                        ProxyId::INVALID
                    }
                }
            }
        };

        self.slots[index as usize].record = Some(ColliderRecord2d {
            shape_id,
            owns_shape,
            local_pose: desc.local_pose,
            world_pose: desc.world_pose,
            cached_aabb: aabb,
            mobility: desc.mobility,
            role: desc.role,
            filter: desc.filter,
            isolation: desc.isolation,
            one_way: desc.one_way,
            surface_tag: desc.surface_tag,
            owner_id: desc.owner_id,
            enabled: desc.enabled,
            proxy_id,
        });
        self.active_count += 1;
        handle
    }

    /// Removes a collider by handle, retiring its generation and cleaning up broadphase state.
    pub fn remove_collider(&mut self, handle: ColliderHandle) -> Option<ColliderRecord2d> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation != handle.generation {
            return None;
        }
        let record = slot.record.take()?;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free_list.push(handle.index);
        self.active_count -= 1;

        let was_unbounded = self.is_unbounded_shape(record.shape_id);
        if was_unbounded {
            self.remove_unbounded(handle);
        } else {
            match record.mobility {
                ColliderMobility::Static => self.static_dirty = true,
                ColliderMobility::Kinematic => {
                    if record.proxy_id.is_valid() {
                        self.dynamic_tree.remove(record.proxy_id);
                    }
                }
            }
        }
        if record.owns_shape {
            self.shapes.remove(record.shape_id);
        }
        Some(record)
    }

    #[inline]
    #[must_use]
    pub fn get(&self, handle: ColliderHandle) -> Option<&ColliderRecord2d> {
        let slot = self.slots.get(handle.index as usize)?;
        if slot.generation == handle.generation {
            slot.record.as_ref()
        } else {
            None
        }
    }

    /// Updates a collider's world pose, immediately updating its dynamic broadphase proxy
    /// (or marking the static BVH dirty for static colliders).
    pub fn set_pose(&mut self, handle: ColliderHandle, world_pose: Pose2d) -> bool {
        let Some(rec) = self.get_mut_internal(handle) else {
            return false;
        };
        rec.world_pose = world_pose;
        self.refresh_collider_bounds(handle);
        true
    }

    /// Updates a collider's local pose relative to its world pose, refreshing its broadphase bounds.
    pub fn set_local_pose(&mut self, handle: ColliderHandle, local_pose: Pose2d) -> bool {
        let Some(rec) = self.get_mut_internal(handle) else {
            return false;
        };
        if rec.local_pose == local_pose {
            return true;
        }
        rec.local_pose = local_pose;
        self.refresh_collider_bounds(handle);
        true
    }

    /// Validated shape update (Layer 1 enforcement).
    ///
    /// Returns `Ok(false)` if `handle` is stale/removed, `Err` if `shape` fails validation,
    /// or `Ok(true)` if the shape was updated.
    pub fn try_set_shape(
        &mut self,
        handle: ColliderHandle,
        shape: ShapeSource2d,
    ) -> Result<bool, ShapeValidationError> {
        let Some(rec) = self.get(handle) else {
            return Ok(false);
        };
        let eff_pose = rec.effective_pose();
        match &shape {
            ShapeSource2d::Inline(s) => {
                self.shapes.validate_shape(s)?;
                if let Shape2d::HalfSpace(hs) = s {
                    if hs.world_normal(&eff_pose).is_none() {
                        return Err(ShapeValidationError::InvalidHalfSpaceNormal);
                    }
                }
            }
            ShapeSource2d::Shared(id) => {
                self.shapes.validate_shape_id(*id)?;
                if let Some(Shape2d::HalfSpace(hs)) = self.shapes.get(*id) {
                    if hs.world_normal(&eff_pose).is_none() {
                        return Err(ShapeValidationError::InvalidHalfSpaceNormal);
                    }
                }
            }
        }
        Ok(self.set_shape(handle, shape))
    }

    /// Updates a collider's shape, refreshing its cached AABB and broadphase/unbounded registry.
    ///
    /// Returns `true` if the handle is valid, or `false` if it is stale or removed.
    pub fn set_shape(&mut self, handle: ColliderHandle, shape: ShapeSource2d) -> bool {
        let (old_shape_id, old_owns_shape, old_mobility) = {
            let Some(rec) = self.get(handle) else {
                return false;
            };
            (rec.shape_id, rec.owns_shape, rec.mobility)
        };
        let was_unbounded = self.is_unbounded_shape(old_shape_id);

        let (new_shape_id, new_owns_shape) = match shape {
            ShapeSource2d::Inline(new_shape) => {
                if old_owns_shape && self.shapes.get(old_shape_id) == Some(&new_shape) {
                    return true;
                }
                if old_owns_shape {
                    self.shapes.remove(old_shape_id);
                }
                (self.shapes.insert(new_shape), true)
            }
            ShapeSource2d::Shared(new_id) => {
                if !old_owns_shape && old_shape_id == new_id {
                    return true;
                }
                if old_owns_shape {
                    self.shapes.remove(old_shape_id);
                }
                (new_id, false)
            }
        };

        let is_now_unbounded = self.is_unbounded_shape(new_shape_id);
        if was_unbounded && !is_now_unbounded {
            self.remove_unbounded(handle);
        } else if !was_unbounded && is_now_unbounded && old_mobility == ColliderMobility::Static {
            self.static_dirty = true;
        }

        if let Some(rec) = self.get_mut_internal(handle) {
            rec.shape_id = new_shape_id;
            rec.owns_shape = new_owns_shape;
        }
        self.refresh_collider_bounds(handle);
        true
    }

    fn refresh_collider_bounds(&mut self, handle: ColliderHandle) {
        let (shape_id, eff_pose, mobility, enabled, old_proxy_id) = {
            let Some(rec) = self.get(handle) else {
                return;
            };
            (
                rec.shape_id,
                rec.effective_pose(),
                rec.mobility,
                rec.enabled,
                rec.proxy_id,
            )
        };

        let is_unbounded = self.is_unbounded_shape(shape_id);
        let is_valid = self.is_valid_geometry(shape_id, eff_pose);

        if is_unbounded {
            if old_proxy_id.is_valid() {
                self.dynamic_tree.remove(old_proxy_id);
                if let Some(rec) = self.get_mut_internal(handle) {
                    rec.proxy_id = ProxyId::INVALID;
                }
            }
            if let Some(rec) = self.get_mut_internal(handle) {
                rec.cached_aabb = Aabb2d::from_center_half_extents(eff_pose.translation, Vec2::ZERO);
            }
            if enabled && is_valid {
                self.add_unbounded(handle);
            } else {
                self.remove_unbounded(handle);
            }
            return;
        }

        self.remove_unbounded(handle);
        let new_aabb = self
            .shapes
            .compute_world_aabb(shape_id, eff_pose)
            .unwrap_or_else(|| Aabb2d::from_center_half_extents(eff_pose.translation, Vec2::ZERO));

        if !is_valid {
            if old_proxy_id.is_valid() {
                self.dynamic_tree.remove(old_proxy_id);
            }
            if mobility == ColliderMobility::Static {
                self.static_dirty = true;
            }
            if let Some(rec) = self.get_mut_internal(handle) {
                rec.cached_aabb = new_aabb;
                rec.proxy_id = ProxyId::INVALID;
            }
            return;
        }

        let new_proxy = match mobility {
            ColliderMobility::Static => {
                self.static_dirty = true;
                old_proxy_id
            }
            ColliderMobility::Kinematic => {
                if enabled {
                    if old_proxy_id.is_valid() {
                        self.dynamic_tree.update(old_proxy_id, new_aabb);
                        old_proxy_id
                    } else {
                        self.dynamic_tree.insert(new_aabb, handle)
                    }
                } else if old_proxy_id.is_valid() {
                    self.dynamic_tree.remove(old_proxy_id);
                    ProxyId::INVALID
                } else {
                    ProxyId::INVALID
                }
            }
        };

        if let Some(rec) = self.get_mut_internal(handle) {
            rec.cached_aabb = new_aabb;
            rec.proxy_id = new_proxy;
        }
    }

    pub fn set_enabled(&mut self, handle: ColliderHandle, enabled: bool) -> bool {
        let (shape_id, eff_pose, mobility, old_enabled, old_proxy_id, cached_aabb) = {
            let Some(rec) = self.get(handle) else {
                return false;
            };
            (
                rec.shape_id,
                rec.effective_pose(),
                rec.mobility,
                rec.enabled,
                rec.proxy_id,
                rec.cached_aabb,
            )
        };
        if old_enabled == enabled {
            return true;
        }
        if let Some(rec) = self.get_mut_internal(handle) {
            rec.enabled = enabled;
        }

        if self.is_unbounded_shape(shape_id) {
            if enabled && self.is_valid_geometry(shape_id, eff_pose) {
                self.add_unbounded(handle);
            } else {
                self.remove_unbounded(handle);
            }
            return true;
        }

        if !self.is_valid_geometry(shape_id, eff_pose) {
            return true;
        }

        match mobility {
            ColliderMobility::Static => self.static_dirty = true,
            ColliderMobility::Kinematic => {
                if enabled && !old_proxy_id.is_valid() {
                    let proxy = self.dynamic_tree.insert(cached_aabb, handle);
                    if let Some(rec) = self.get_mut_internal(handle) {
                        rec.proxy_id = proxy;
                    }
                } else if !enabled && old_proxy_id.is_valid() {
                    self.dynamic_tree.remove(old_proxy_id);
                    if let Some(rec) = self.get_mut_internal(handle) {
                        rec.proxy_id = ProxyId::INVALID;
                    }
                }
            }
        }
        true
    }

    pub fn set_filter(&mut self, handle: ColliderHandle, filter: CollisionFilter) -> bool {
        if let Some(rec) = self.get_mut_internal(handle) {
            rec.filter = filter;
            true
        } else {
            false
        }
    }

    pub fn set_owner_id(&mut self, handle: ColliderHandle, owner_id: u64) -> bool {
        if let Some(rec) = self.get_mut_internal(handle) {
            rec.owner_id = owner_id;
            true
        } else {
            false
        }
    }

    pub fn set_isolation(&mut self, handle: ColliderHandle, isolation: IsolationId) -> bool {
        if let Some(rec) = self.get_mut_internal(handle) {
            rec.isolation = isolation;
            true
        } else {
            false
        }
    }

    pub fn set_one_way(&mut self, handle: ColliderHandle, one_way: Option<OneWayPolicy2d>) -> bool {
        if let Some(rec) = self.get_mut_internal(handle) {
            rec.one_way = one_way;
            true
        } else {
            false
        }
    }

    fn get_mut_internal(&mut self, handle: ColliderHandle) -> Option<&mut ColliderRecord2d> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation == handle.generation {
            slot.record.as_mut()
        } else {
            None
        }
    }

    fn is_unbounded_shape(&self, shape_id: ShapeId) -> bool {
        self.shapes
            .get(shape_id)
            .is_some_and(Shape2d::is_unbounded)
    }

    fn is_valid_geometry(&self, shape_id: ShapeId, eff_pose: Pose2d) -> bool {
        if !eff_pose.translation.is_finite() || !eff_pose.rotation.is_finite() {
            return false;
        }
        if self.shapes.validate_shape_id(shape_id).is_err() {
            return false;
        }
        if let Some(Shape2d::HalfSpace(hs)) = self.shapes.get(shape_id) {
            return hs.world_normal(&eff_pose).is_some();
        }
        true
    }

    fn add_unbounded(&mut self, handle: ColliderHandle) {
        if !self.unbounded.contains(&handle) {
            self.unbounded.push(handle);
        }
    }

    fn remove_unbounded(&mut self, handle: ColliderHandle) {
        if !self.unbounded.is_empty() {
            self.unbounded.retain(|&h| h != handle);
        }
    }

    /// Rebuilds the static BVH if any static colliders were added, removed, or moved.
    /// Steady-state frames with no static changes are an O(1) no-op.
    pub fn flush_static_bvh(&mut self) {
        if !self.static_dirty {
            return;
        }
        let mut entries = Vec::new();
        for (idx, slot) in self.slots.iter().enumerate() {
            if let Some(rec) = &slot.record {
                if rec.enabled
                    && rec.mobility == ColliderMobility::Static
                    && !self.is_unbounded_shape(rec.shape_id)
                    && self.is_valid_geometry(rec.shape_id, rec.effective_pose())
                {
                    entries.push((rec.cached_aabb, ColliderHandle::new(idx as u32, slot.generation)));
                }
            }
        }
        self.static_bvh.rebuild(entries);
        self.static_dirty = false;
    }

    /// Iterates all active `(ColliderHandle, &ColliderRecord2d)`.
    pub fn iter_colliders(&self) -> impl Iterator<Item = (ColliderHandle, &ColliderRecord2d)> {
        self.slots.iter().enumerate().filter_map(|(i, slot)| {
            slot.record
                .as_ref()
                .map(|rec| (ColliderHandle::new(i as u32, slot.generation), rec))
        })
    }

    // ========================================================================
    // Internal Broadphase Dispatch & Compound Expansion Helpers
    // ========================================================================

    fn visit_aabb_candidates<F: FnMut(ColliderHandle)>(
        &self,
        query: Aabb2d,
        filter: QueryFilter,
        mut visit: F,
    ) {
        if filter.include_static {
            if !self.static_dirty {
                self.static_bvh.query_aabb(query, |h| visit(h));
            } else {
                for (idx, slot) in self.slots.iter().enumerate() {
                    if let Some(rec) = &slot.record {
                        if rec.enabled
                            && rec.mobility == ColliderMobility::Static
                            && !self.is_unbounded_shape(rec.shape_id)
                            && self.is_valid_geometry(rec.shape_id, rec.effective_pose())
                            && rec.cached_aabb.intersects(query)
                        {
                            visit(ColliderHandle::new(idx as u32, slot.generation));
                        }
                    }
                }
            }
        }
        if filter.include_kinematic {
            self.dynamic_tree.query_aabb(query, |h| visit(h));
        }
        if !self.unbounded.is_empty() {
            for &h in &self.unbounded {
                if let Some(rec) = self.get(h) {
                    let mobility_ok = match rec.mobility {
                        ColliderMobility::Static => filter.include_static,
                        ColliderMobility::Kinematic => filter.include_kinematic,
                    };
                    if mobility_ok {
                        visit(h);
                    }
                }
            }
        }
    }

    fn visit_bounded_candidates<F: FnMut(ColliderHandle)>(
        &self,
        filter: QueryFilter,
        mut visit: F,
    ) {
        for (idx, slot) in self.slots.iter().enumerate() {
            if let Some(rec) = &slot.record {
                if !rec.enabled
                    || self.is_unbounded_shape(rec.shape_id)
                    || !self.is_valid_geometry(rec.shape_id, rec.effective_pose())
                {
                    continue;
                }
                let mobility_ok = match rec.mobility {
                    ColliderMobility::Static => filter.include_static,
                    ColliderMobility::Kinematic => filter.include_kinematic,
                };
                if mobility_ok {
                    visit(ColliderHandle::new(idx as u32, slot.generation));
                }
            }
        }
    }

    fn visit_ray_candidates<F: FnMut(ColliderHandle, f32) -> f32>(
        &self,
        ray: Ray2d,
        mut max_dist: f32,
        filter: QueryFilter,
        mut visit: F,
    ) {
        if filter.include_static {
            if !self.static_dirty {
                self.static_bvh.query_ray(ray, max_dist, |h, t| {
                    max_dist = visit(h, t).min(max_dist);
                    max_dist
                });
            } else {
                for (idx, slot) in self.slots.iter().enumerate() {
                    if let Some(rec) = &slot.record {
                        if rec.enabled
                            && rec.mobility == ColliderMobility::Static
                            && !self.is_unbounded_shape(rec.shape_id)
                            && self.is_valid_geometry(rec.shape_id, rec.effective_pose())
                        {
                            if let Some((t_enter, _)) = rec.cached_aabb.ray_intersect(ray, max_dist) {
                                max_dist = visit(
                                    ColliderHandle::new(idx as u32, slot.generation),
                                    t_enter,
                                )
                                .min(max_dist);
                            }
                        }
                    }
                }
            }
        }
        if filter.include_kinematic {
            self.dynamic_tree.query_ray(ray, max_dist, |h, t| {
                max_dist = visit(h, t).min(max_dist);
                max_dist
            });
        }
        if !self.unbounded.is_empty() {
            for &h in &self.unbounded {
                if let Some(rec) = self.get(h) {
                    let mobility_ok = match rec.mobility {
                        ColliderMobility::Static => filter.include_static,
                        ColliderMobility::Kinematic => filter.include_kinematic,
                    };
                    if mobility_ok {
                        max_dist = visit(h, 0.0).min(max_dist);
                    }
                }
            }
        }
    }

    fn passes_filter(&self, handle: ColliderHandle, filter: QueryFilter) -> Option<&ColliderRecord2d> {
        let rec = self.get(handle)?;
        if !rec.enabled {
            return None;
        }
        if filter.matches(
            handle,
            rec.owner_id,
            rec.isolation,
            rec.mobility,
            rec.role,
            rec.filter,
        ) {
            Some(rec)
        } else {
            None
        }
    }

    fn for_each_primitive<F: FnMut(&Shape2d, Pose2d)>(
        &self,
        shape_id: ShapeId,
        pose: Pose2d,
        visit: &mut F,
    ) {
        self.for_each_primitive_inner(shape_id, pose, false, visit);
    }

    fn for_each_primitive_inner<F: FnMut(&Shape2d, Pose2d)>(
        &self,
        shape_id: ShapeId,
        pose: Pose2d,
        inside_compound: bool,
        visit: &mut F,
    ) {
        let Some(shape) = self.shapes.get(shape_id) else {
            return;
        };
        match shape {
            Shape2d::Compound(children) => {
                for child in children {
                    self.for_each_primitive_inner(
                        child.shape_id,
                        pose.compose(child.pose),
                        true,
                        visit,
                    );
                }
            }
            // Layer 3 defensive enforcement: never allow an unbounded HalfSpace inside a Compound
            // to enter narrowphase traversal.
            Shape2d::HalfSpace(_) if inside_compound => {}
            _ => visit(shape, pose),
        }
    }

    // ========================================================================
    // Public Deterministic Spatial Query API (&self, Send + Sync)
    // ========================================================================

    /// Casts a normalized ray and returns the closest hit (tie-broken by `ColliderHandle`).
    #[must_use]
    pub fn raycast(&self, ray: Ray2d, max_dist: f32, filter: QueryFilter) -> Option<RayHit2d> {
        let mut best: Option<RayHit2d> = None;
        self.visit_ray_candidates(ray, max_dist, filter, |handle, _aabb_t| {
            let Some(rec) = self.passes_filter(handle, filter) else {
                return best.map_or(max_dist, |b| b.distance);
            };
            let cur_max = best.map_or(max_dist, |b| b.distance);
            let mut local_best: Option<RayHit2d> = None;
            self.for_each_primitive(rec.shape_id, rec.effective_pose(), &mut |shape, pose| {
                let limit = local_best.map_or(cur_max, |b| b.distance);
                if let Some(hit) = raycast_shape_2d(shape, pose, ray, limit) {
                    local_best = Some(RayHit2d {
                        collider: handle,
                        distance: hit.distance,
                        point: hit.point,
                        normal: hit.normal,
                        feature: hit.feature,
                        surface_tag: rec.surface_tag,
                    });
                }
            });
            if let Some(hit) = local_best {
                let replace = match best {
                    None => true,
                    Some(prev) => {
                        hit.distance < prev.distance - 1e-6
                            || ((hit.distance - prev.distance).abs() <= 1e-6
                                && hit.collider < prev.collider)
                    }
                };
                if replace {
                    best = Some(hit);
                }
            }
            best.map_or(max_dist, |b| b.distance)
        });
        best
    }

    /// Casts a ray and appends all hits to `out`, deterministically sorted by `(distance, ColliderHandle)`.
    pub fn raycast_all(
        &self,
        ray: Ray2d,
        max_dist: f32,
        filter: QueryFilter,
        out: &mut Vec<RayHit2d>,
    ) {
        let start_len = out.len();
        self.visit_ray_candidates(ray, max_dist, filter, |handle, _aabb_t| {
            let Some(rec) = self.passes_filter(handle, filter) else {
                return max_dist;
            };
            let mut best_for_collider: Option<RayHit2d> = None;
            self.for_each_primitive(rec.shape_id, rec.effective_pose(), &mut |shape, pose| {
                let limit = best_for_collider.map_or(max_dist, |b| b.distance);
                if let Some(hit) = raycast_shape_2d(shape, pose, ray, limit) {
                    best_for_collider = Some(RayHit2d {
                        collider: handle,
                        distance: hit.distance,
                        point: hit.point,
                        normal: hit.normal,
                        feature: hit.feature,
                        surface_tag: rec.surface_tag,
                    });
                }
            });
            if let Some(hit) = best_for_collider {
                out.push(hit);
            }
            max_dist
        });
        out[start_len..].sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.collider.cmp(&b.collider))
        });
    }

    /// Sweeps `shape` from `pose` by `delta`, returning the earliest hit (or `InitialOverlap`),
    /// tie-broken deterministically by `ColliderHandle`.
    #[must_use]
    pub fn shape_cast(
        &self,
        shape: &Shape2d,
        pose: Pose2d,
        delta: Vec2,
        filter: QueryFilter,
        one_way_ctx: Option<&OneWayContext2d>,
    ) -> Option<SweepHit2d> {
        let mut all = Vec::new();
        self.shape_cast_all(shape, pose, delta, filter, one_way_ctx, &mut all);
        all.into_iter().next()
    }

    /// Sweeps `shape` from `pose` by `delta`, appending all colliding candidates to `out`,
    /// deterministically sorted by `(toi, ColliderHandle)`.
    pub fn shape_cast_all(
        &self,
        shape: &Shape2d,
        pose: Pose2d,
        delta: Vec2,
        filter: QueryFilter,
        one_way_ctx: Option<&OneWayContext2d>,
        out: &mut Vec<SweepHit2d>,
    ) {
        if let Shape2d::HalfSpace(hs) = shape {
            if hs.world_normal(&pose).is_none() {
                return;
            }
        }

        let start_len = out.len();
        let test_candidate = |handle: ColliderHandle| {
            let Some(rec) = self.passes_filter(handle, filter) else {
                return;
            };
            let eff_pose = rec.effective_pose();
            if let (Some(policy), Some(ctx)) = (rec.one_way.as_ref(), one_way_ctx) {
                let plane_pt = eff_pose.translation;
                if !accept_one_way_2d(policy, plane_pt, eff_pose.rotation, ctx) {
                    return;
                }
            }
            let mut best_for_collider: Option<SweepHit2d> = None;
            self.for_each_primitive(rec.shape_id, eff_pose, &mut |other_shape, other_pose| {
                if is_unsupported_half_space_pair_2d(shape, other_shape) {
                    return;
                }
                let hit = sweep_2d(shape, pose, delta, other_shape, other_pose);
                if matches!(hit.status, SweepStatus::Hit | SweepStatus::InitialOverlap) {
                    let cand = SweepHit2d {
                        status: hit.status,
                        collider: handle,
                        toi: hit.toi,
                        point: hit.point,
                        normal: hit.normal,
                        feature: hit.feature,
                        surface_tag: rec.surface_tag,
                    };
                    if best_for_collider.is_none_or(|prev| cand.toi < prev.toi) {
                        best_for_collider = Some(cand);
                    }
                }
            });
            if let Some(hit) = best_for_collider {
                out.push(hit);
            }
        };

        if shape.is_unbounded() {
            self.visit_bounded_candidates(filter, test_candidate);
        } else {
            let start_aabb = shape.world_aabb(pose);
            let end_aabb = shape.world_aabb(Pose2d::new(pose.translation + delta, pose.rotation));
            let swept_aabb = start_aabb.union(end_aabb);
            self.visit_aabb_candidates(swept_aabb, filter, test_candidate);
        }

        out[start_len..].sort_by(|a, b| {
            a.toi
                .total_cmp(&b.toi)
                .then_with(|| a.collider.cmp(&b.collider))
        });
    }

    /// Appends all colliders whose AABB (or half-space region) overlaps `aabb` to `out`,
    /// deterministically sorted by `ColliderHandle`.
    pub fn overlap_aabb(&self, aabb: Aabb2d, filter: QueryFilter, out: &mut Vec<ColliderHandle>) {
        let start_len = out.len();
        self.visit_aabb_candidates(aabb, filter, |handle| {
            if let Some(rec) = self.passes_filter(handle, filter) {
                let overlaps = if let Some(Shape2d::HalfSpace(hs)) = self.shapes.get(rec.shape_id) {
                    half_space_overlaps_aabb_2d(*hs, rec.effective_pose(), aabb)
                } else {
                    rec.cached_aabb.intersects(aabb)
                };
                if overlaps {
                    out.push(handle);
                }
            }
        });
        sort_and_dedup_tail(out, start_len);
    }

    /// Appends all colliders overlapping `shape` at `pose` to `out`, deterministically sorted by `ColliderHandle`.
    pub fn overlap_shape(
        &self,
        shape: &Shape2d,
        pose: Pose2d,
        filter: QueryFilter,
        out: &mut Vec<ColliderHandle>,
    ) {
        if let Shape2d::HalfSpace(hs) = shape {
            if hs.world_normal(&pose).is_none() {
                return;
            }
        }

        let start_len = out.len();
        let test_candidate = |handle: ColliderHandle| {
            let Some(rec) = self.passes_filter(handle, filter) else {
                return;
            };
            let mut hit = false;
            self.for_each_primitive(rec.shape_id, rec.effective_pose(), &mut |other_shape, other_pose| {
                if !hit
                    && !is_unsupported_half_space_pair_2d(shape, other_shape)
                    && matches!(
                        penetration_2d(shape, pose, other_shape, other_pose),
                        PenetrationStatus::Penetrating(_)
                    )
                {
                    hit = true;
                }
            });
            if hit {
                out.push(handle);
            }
        };

        if shape.is_unbounded() {
            self.visit_bounded_candidates(filter, test_candidate);
        } else {
            let query_aabb = shape.world_aabb(pose);
            self.visit_aabb_candidates(query_aabb, filter, test_candidate);
        }
        sort_and_dedup_tail(out, start_len);
    }

    /// Appends all colliders containing `point` to `out`, deterministically sorted by `ColliderHandle`.
    pub fn point_query(&self, point: Vec2, filter: QueryFilter, out: &mut Vec<ColliderHandle>) {
        let pt_aabb = Aabb2d { min: point, max: point };
        let start_len = out.len();
        self.visit_aabb_candidates(pt_aabb, filter, |handle| {
            let Some(rec) = self.passes_filter(handle, filter) else {
                return;
            };
            let mut inside = false;
            self.for_each_primitive(rec.shape_id, rec.effective_pose(), &mut |shape, pose| {
                if !inside && contains_point_shape_2d(shape, pose, point) {
                    inside = true;
                }
            });
            if inside {
                out.push(handle);
            }
        });
        sort_and_dedup_tail(out, start_len);
    }

    /// Returns `true` if any matching collider contains `point`.
    #[must_use]
    pub fn contains_point(&self, point: Vec2, filter: QueryFilter) -> bool {
        let mut hits = Vec::new();
        self.point_query(point, filter, &mut hits);
        !hits.is_empty()
    }

    /// Finds the closest point on any matching collider within `max_dist` of `point`.
    #[must_use]
    pub fn closest_point(
        &self,
        point: Vec2,
        max_dist: f32,
        filter: QueryFilter,
    ) -> Option<ClosestPointHit2d> {
        if max_dist < 0.0 || !max_dist.is_finite() {
            return None;
        }
        let search_aabb = Aabb2d::from_center_half_extents(point, Vec2::splat(max_dist));
        let mut best: Option<ClosestPointHit2d> = None;

        self.visit_aabb_candidates(search_aabb, filter, |handle| {
            let Some(rec) = self.passes_filter(handle, filter) else {
                return;
            };
            self.for_each_primitive(rec.shape_id, rec.effective_pose(), &mut |shape, pose| {
                if let Some(cp) = closest_point_shape_2d(shape, pose, point) {
                    if cp.distance <= max_dist {
                        let cand = ClosestPointHit2d {
                            collider: handle,
                            point: cp.point,
                            distance: cp.distance,
                            is_inside: cp.is_inside,
                            feature: cp.feature,
                            surface_tag: rec.surface_tag,
                        };
                        let replace = match best {
                            None => true,
                            Some(prev) => {
                                cand.distance < prev.distance - 1e-6
                                    || ((cand.distance - prev.distance).abs() <= 1e-6
                                        && cand.collider < prev.collider)
                            }
                        };
                        if replace {
                            best = Some(cand);
                        }
                    }
                }
            });
        });

        best
    }

    /// Finds the closest separated collider within `max_dist` of `shape` at `pose`.
    #[must_use]
    pub fn distance_query(
        &self,
        shape: &Shape2d,
        pose: Pose2d,
        max_dist: f32,
        filter: QueryFilter,
    ) -> Option<(ColliderHandle, DistanceResult2d)> {
        if max_dist < 0.0 || !max_dist.is_finite() {
            return None;
        }
        if let Shape2d::HalfSpace(hs) = shape {
            if hs.world_normal(&pose).is_none() {
                return None;
            }
        }
        let mut best: Option<(ColliderHandle, DistanceResult2d)> = None;

        let test_candidate = |handle: ColliderHandle| {
            let Some(rec) = self.passes_filter(handle, filter) else {
                return;
            };
            self.for_each_primitive(rec.shape_id, rec.effective_pose(), &mut |other_shape, other_pose| {
                if is_unsupported_half_space_pair_2d(shape, other_shape) {
                    return;
                }
                if let Some(res) = distance_2d(shape, pose, other_shape, other_pose) {
                    if res.distance <= max_dist {
                        let replace = match best {
                            None => true,
                            Some((prev_h, prev_r)) => {
                                res.distance < prev_r.distance - 1e-6
                                    || ((res.distance - prev_r.distance).abs() <= 1e-6
                                        && handle < prev_h)
                            }
                        };
                        if replace {
                            best = Some((handle, res));
                        }
                    }
                }
            });
        };

        if shape.is_unbounded() {
            self.visit_bounded_candidates(filter, test_candidate);
        } else {
            let search_aabb = shape.world_aabb(pose).expand(max_dist);
            self.visit_aabb_candidates(search_aabb, filter, test_candidate);
        }

        best
    }

    /// Direct pair penetration/manifold test between two registered colliders.
    #[must_use]
    pub fn overlap_pair(
        &self,
        a: ColliderHandle,
        b: ColliderHandle,
    ) -> PenetrationStatus<ContactManifold2d> {
        let (Some(rec_a), Some(rec_b)) = (self.get(a), self.get(b)) else {
            return PenetrationStatus::Separated;
        };
        if !rec_a.enabled || !rec_b.enabled {
            return PenetrationStatus::Separated;
        }
        // Layer 3 defensive enforcement: explicitly report invalid geometry rather than silently skipping.
        if self.validate_collider(a).is_err() || self.validate_collider(b).is_err() {
            return PenetrationStatus::Failed(EpaFailureReason::InvalidGeometry);
        }
        let mut combined = ContactManifold2d::new();
        let mut failed: Option<EpaFailureReason> = None;

        self.for_each_primitive(rec_a.shape_id, rec_a.effective_pose(), &mut |sa, pa| {
            self.for_each_primitive(rec_b.shape_id, rec_b.effective_pose(), &mut |sb, pb| {
                if is_unsupported_half_space_pair_2d(sa, sb) {
                    return;
                }
                match penetration_2d(sa, pa, sb, pb) {
                    PenetrationStatus::Penetrating(m) => {
                        for &c in m.as_slice() {
                            combined.push(c);
                        }
                    }
                    PenetrationStatus::Failed(r) => failed = Some(r),
                    PenetrationStatus::Separated => {}
                }
            });
        });

        if !combined.is_empty() {
            combined.sort_deterministic();
            PenetrationStatus::Penetrating(combined)
        } else if let Some(reason) = failed {
            PenetrationStatus::Failed(reason)
        } else {
            PenetrationStatus::Separated
        }
    }
}

#[inline]
fn is_unsupported_half_space_pair_2d(a: &Shape2d, b: &Shape2d) -> bool {
    matches!(
        (a, b),
        (Shape2d::HalfSpace(_), Shape2d::HalfSpace(_) | Shape2d::Tilemap(_))
            | (Shape2d::Tilemap(_), Shape2d::HalfSpace(_))
    )
}

fn sort_and_dedup_tail(out: &mut Vec<ColliderHandle>, start_len: usize) {
    out[start_len..].sort();
    let mut write = start_len;
    for read in start_len..out.len() {
        if write == start_len || out[read] != out[write - 1] {
            out[write] = out[read];
            write += 1;
        }
    }
    out.truncate(write);
}
