//! 3D `CollisionWorld3d`: generational collider registry, broadphase management,
//! and deterministic, buffer-reuse spatial query API.

use glam::Vec3;

use crate::broadphase::{DynamicAabbTree, ProxyId, StaticBvh};
use crate::contact::{
    ClosestPointHit3d, ContactManifold3d, DistanceResult3d, EpaFailureReason, PenetrationStatus,
    RayHit3d, SweepHit3d, SweepStatus,
};
use crate::dim3::narrowphase::analytic::{
    closest_point_shape_3d, contains_point_shape_3d, raycast_shape_3d,
};
use crate::dim3::narrowphase::gjk_epa::distance_3d;
use crate::dim3::narrowphase::manifold::penetration_3d;
use crate::dim3::narrowphase::sweep::sweep_3d;
use crate::dim3::pose::{Aabb3d, Pose3d, Ray3d};
use crate::dim3::shape::{Shape3d, ShapeSource3d, ShapeStore3d};
use crate::filter::{ColliderMobility, ColliderRole, CollisionFilter, QueryFilter};
use crate::handle::{ColliderHandle, IsolationId, ShapeId};
use crate::policy::{OneWayContext3d, OneWayPolicy3d, accept_one_way_3d};

/// Descriptor used to insert a 3D collider into `CollisionWorld3d`.
#[derive(Debug, Clone)]
pub struct ColliderDesc3d {
    pub shape: ShapeSource3d,
    pub local_pose: Pose3d,
    pub world_pose: Pose3d,
    pub mobility: ColliderMobility,
    pub role: ColliderRole,
    pub filter: CollisionFilter,
    pub isolation: IsolationId,
    pub one_way: Option<OneWayPolicy3d>,
    pub surface_tag: u16,
    pub owner_id: u64,
    pub enabled: bool,
}

impl ColliderDesc3d {
    #[must_use]
    pub fn new(shape: Shape3d, world_pose: Pose3d) -> Self {
        Self {
            shape: ShapeSource3d::Inline(shape),
            local_pose: Pose3d::IDENTITY,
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

/// Stored metadata for an active 3D collider.
#[derive(Debug, Clone)]
pub struct ColliderRecord3d {
    pub shape_id: ShapeId,
    pub owns_shape: bool,
    pub local_pose: Pose3d,
    pub world_pose: Pose3d,
    pub cached_aabb: Aabb3d,
    pub mobility: ColliderMobility,
    pub role: ColliderRole,
    pub filter: CollisionFilter,
    pub isolation: IsolationId,
    pub one_way: Option<OneWayPolicy3d>,
    pub surface_tag: u16,
    pub owner_id: u64,
    pub enabled: bool,
    proxy_id: ProxyId,
}

impl ColliderRecord3d {
    #[inline]
    #[must_use]
    pub fn effective_pose(&self) -> Pose3d {
        self.world_pose.compose(self.local_pose)
    }
}

#[derive(Debug, Clone)]
struct ColliderSlot3d {
    generation: u32,
    record: Option<ColliderRecord3d>,
}

/// 3D collision & spatial query world (`Send + Sync`).
///
/// Mutations require `&mut self`; all spatial queries take `&self` for safe concurrent
/// execution across parallel systems.
#[derive(Debug, Default, Clone)]
pub struct CollisionWorld3d {
    shapes: ShapeStore3d,
    slots: Vec<ColliderSlot3d>,
    free_list: Vec<u32>,
    active_count: usize,
    static_bvh: StaticBvh<Aabb3d>,
    static_dirty: bool,
    dynamic_tree: DynamicAabbTree<Aabb3d>,
}

impl CollisionWorld3d {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub fn shapes(&self) -> &ShapeStore3d {
        &self.shapes
    }

    #[inline]
    #[must_use]
    pub fn shapes_mut(&mut self) -> &mut ShapeStore3d {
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

    /// Inserts a collider and returns its generational `ColliderHandle`.
    pub fn insert_collider(&mut self, desc: ColliderDesc3d) -> ColliderHandle {
        let (shape_id, owns_shape) = match desc.shape {
            ShapeSource3d::Inline(s) => (self.shapes.insert(s), true),
            ShapeSource3d::Shared(id) => (id, false),
        };
        let eff_pose = desc.world_pose.compose(desc.local_pose);
        let aabb = self
            .shapes
            .compute_world_aabb(shape_id, eff_pose)
            .unwrap_or_else(|| Aabb3d::from_center_half_extents(eff_pose.translation, Vec3::ZERO));

        let (index, generation) = if let Some(idx) = self.free_list.pop() {
            let generation = self.slots[idx as usize].generation;
            (idx, generation)
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(ColliderSlot3d {
                generation: 1,
                record: None,
            });
            (idx, 1)
        };

        let handle = ColliderHandle::new(index, generation);
        let proxy_id = match desc.mobility {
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
        };

        self.slots[index as usize].record = Some(ColliderRecord3d {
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
    pub fn remove_collider(&mut self, handle: ColliderHandle) -> Option<ColliderRecord3d> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation != handle.generation {
            return None;
        }
        let record = slot.record.take()?;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free_list.push(handle.index);
        self.active_count -= 1;

        match record.mobility {
            ColliderMobility::Static => self.static_dirty = true,
            ColliderMobility::Kinematic => {
                if record.proxy_id.is_valid() {
                    self.dynamic_tree.remove(record.proxy_id);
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
    pub fn get(&self, handle: ColliderHandle) -> Option<&ColliderRecord3d> {
        let slot = self.slots.get(handle.index as usize)?;
        if slot.generation == handle.generation {
            slot.record.as_ref()
        } else {
            None
        }
    }

    /// Updates a collider's world pose, immediately updating its dynamic broadphase proxy
    /// (or marking the static BVH dirty for static colliders).
    pub fn set_pose(&mut self, handle: ColliderHandle, world_pose: Pose3d) -> bool {
        let Some(rec) = self.get_mut_internal(handle) else {
            return false;
        };
        rec.world_pose = world_pose;
        self.refresh_collider_bounds(handle);
        true
    }

    /// Updates a collider's local pose relative to its world pose, refreshing its broadphase bounds.
    pub fn set_local_pose(&mut self, handle: ColliderHandle, local_pose: Pose3d) -> bool {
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

    /// Updates a collider's shape, refreshing its cached AABB and broadphase proxy.
    ///
    /// Returns `true` if the handle is valid, or `false` if it is stale or removed.
    pub fn set_shape(&mut self, handle: ColliderHandle, shape: ShapeSource3d) -> bool {
        let (old_shape_id, old_owns_shape) = {
            let Some(rec) = self.get(handle) else {
                return false;
            };
            (rec.shape_id, rec.owns_shape)
        };

        let (new_shape_id, new_owns_shape) = match shape {
            ShapeSource3d::Inline(new_shape) => {
                if old_owns_shape && self.shapes.get(old_shape_id) == Some(&new_shape) {
                    return true;
                }
                if old_owns_shape {
                    self.shapes.remove(old_shape_id);
                }
                (self.shapes.insert(new_shape), true)
            }
            ShapeSource3d::Shared(new_id) => {
                if !old_owns_shape && old_shape_id == new_id {
                    return true;
                }
                if old_owns_shape {
                    self.shapes.remove(old_shape_id);
                }
                (new_id, false)
            }
        };

        if let Some(rec) = self.get_mut_internal(handle) {
            rec.shape_id = new_shape_id;
            rec.owns_shape = new_owns_shape;
        }
        self.refresh_collider_bounds(handle);
        true
    }

    fn refresh_collider_bounds(&mut self, handle: ColliderHandle) {
        let Some(slot) = self.slots.get_mut(handle.index as usize) else {
            return;
        };
        if slot.generation != handle.generation {
            return;
        }
        let Some(rec) = slot.record.as_mut() else {
            return;
        };
        let eff_pose = rec.effective_pose();
        let new_aabb = self
            .shapes
            .compute_world_aabb(rec.shape_id, eff_pose)
            .unwrap_or_else(|| Aabb3d::from_center_half_extents(eff_pose.translation, Vec3::ZERO));
        rec.cached_aabb = new_aabb;

        match rec.mobility {
            ColliderMobility::Static => self.static_dirty = true,
            ColliderMobility::Kinematic => {
                if rec.enabled {
                    if rec.proxy_id.is_valid() {
                        self.dynamic_tree.update(rec.proxy_id, new_aabb);
                    } else {
                        rec.proxy_id = self.dynamic_tree.insert(new_aabb, handle);
                    }
                }
            }
        }
    }

    pub fn set_enabled(&mut self, handle: ColliderHandle, enabled: bool) -> bool {
        let Some(slot) = self.slots.get_mut(handle.index as usize) else {
            return false;
        };
        if slot.generation != handle.generation {
            return false;
        }
        let Some(rec) = slot.record.as_mut() else {
            return false;
        };
        if rec.enabled == enabled {
            return true;
        }
        rec.enabled = enabled;
        match rec.mobility {
            ColliderMobility::Static => self.static_dirty = true,
            ColliderMobility::Kinematic => {
                if enabled && !rec.proxy_id.is_valid() {
                    rec.proxy_id = self.dynamic_tree.insert(rec.cached_aabb, handle);
                } else if !enabled && rec.proxy_id.is_valid() {
                    self.dynamic_tree.remove(rec.proxy_id);
                    rec.proxy_id = ProxyId::INVALID;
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

    pub fn set_isolation(&mut self, handle: ColliderHandle, isolation: IsolationId) -> bool {
        if let Some(rec) = self.get_mut_internal(handle) {
            rec.isolation = isolation;
            true
        } else {
            false
        }
    }

    pub fn set_one_way(&mut self, handle: ColliderHandle, one_way: Option<OneWayPolicy3d>) -> bool {
        if let Some(rec) = self.get_mut_internal(handle) {
            rec.one_way = one_way;
            true
        } else {
            false
        }
    }

    fn get_mut_internal(&mut self, handle: ColliderHandle) -> Option<&mut ColliderRecord3d> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation == handle.generation {
            slot.record.as_mut()
        } else {
            None
        }
    }

    /// Rebuilds the static BVH if any static colliders were added, removed, or moved.
    pub fn flush_static_bvh(&mut self) {
        if !self.static_dirty {
            return;
        }
        let mut entries = Vec::new();
        for (idx, slot) in self.slots.iter().enumerate() {
            if let Some(rec) = &slot.record {
                if rec.enabled && rec.mobility == ColliderMobility::Static {
                    entries.push((rec.cached_aabb, ColliderHandle::new(idx as u32, slot.generation)));
                }
            }
        }
        self.static_bvh.rebuild(entries);
        self.static_dirty = false;
    }

    /// Iterates all active `(ColliderHandle, &ColliderRecord3d)`.
    pub fn iter_colliders(&self) -> impl Iterator<Item = (ColliderHandle, &ColliderRecord3d)> {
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
        query: Aabb3d,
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
    }

    fn visit_ray_candidates<F: FnMut(ColliderHandle, f32) -> f32>(
        &self,
        ray: Ray3d,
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
                        if rec.enabled && rec.mobility == ColliderMobility::Static {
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
    }

    fn passes_filter(&self, handle: ColliderHandle, filter: QueryFilter) -> Option<&ColliderRecord3d> {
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

    fn for_each_primitive<F: FnMut(&Shape3d, Pose3d)>(&self, shape_id: ShapeId, pose: Pose3d, visit: &mut F) {
        let Some(shape) = self.shapes.get(shape_id) else {
            return;
        };
        match shape {
            Shape3d::Compound(children) => {
                for child in children {
                    self.for_each_primitive(child.shape_id, pose.compose(child.pose), visit);
                }
            }
            _ => visit(shape, pose),
        }
    }

    // ========================================================================
    // Public Deterministic Spatial Query API (&self, Send + Sync)
    // ========================================================================

    /// Casts a normalized ray and returns the closest hit (tie-broken by `ColliderHandle`).
    #[must_use]
    pub fn raycast(&self, ray: Ray3d, max_dist: f32, filter: QueryFilter) -> Option<RayHit3d> {
        let mut best: Option<RayHit3d> = None;
        self.visit_ray_candidates(ray, max_dist, filter, |handle, _aabb_t| {
            let Some(rec) = self.passes_filter(handle, filter) else {
                return best.map_or(max_dist, |b| b.distance);
            };
            let cur_max = best.map_or(max_dist, |b| b.distance);
            let mut local_best: Option<RayHit3d> = None;
            self.for_each_primitive(rec.shape_id, rec.effective_pose(), &mut |shape, pose| {
                let limit = local_best.map_or(cur_max, |b| b.distance);
                if let Some(hit) = raycast_shape_3d(shape, pose, ray, limit) {
                    local_best = Some(RayHit3d {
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
        ray: Ray3d,
        max_dist: f32,
        filter: QueryFilter,
        out: &mut Vec<RayHit3d>,
    ) {
        let start_len = out.len();
        self.visit_ray_candidates(ray, max_dist, filter, |handle, _aabb_t| {
            let Some(rec) = self.passes_filter(handle, filter) else {
                return max_dist;
            };
            let mut best_for_collider: Option<RayHit3d> = None;
            self.for_each_primitive(rec.shape_id, rec.effective_pose(), &mut |shape, pose| {
                let limit = best_for_collider.map_or(max_dist, |b| b.distance);
                if let Some(hit) = raycast_shape_3d(shape, pose, ray, limit) {
                    best_for_collider = Some(RayHit3d {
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
        shape: &Shape3d,
        pose: Pose3d,
        delta: Vec3,
        filter: QueryFilter,
        one_way_ctx: Option<&OneWayContext3d>,
    ) -> Option<SweepHit3d> {
        let mut all = Vec::new();
        self.shape_cast_all(shape, pose, delta, filter, one_way_ctx, &mut all);
        all.into_iter().next()
    }

    /// Sweeps `shape` from `pose` by `delta`, appending all colliding candidates to `out`,
    /// deterministically sorted by `(toi, ColliderHandle)`.
    pub fn shape_cast_all(
        &self,
        shape: &Shape3d,
        pose: Pose3d,
        delta: Vec3,
        filter: QueryFilter,
        one_way_ctx: Option<&OneWayContext3d>,
        out: &mut Vec<SweepHit3d>,
    ) {
        let start_aabb = shape.world_aabb(pose);
        let end_aabb = shape.world_aabb(Pose3d::new(pose.translation + delta, pose.rotation));
        let swept_aabb = start_aabb.union(end_aabb);

        let start_len = out.len();
        self.visit_aabb_candidates(swept_aabb, filter, |handle| {
            let Some(rec) = self.passes_filter(handle, filter) else {
                return;
            };
            let eff_pose = rec.effective_pose();
            if let (Some(policy), Some(ctx)) = (rec.one_way.as_ref(), one_way_ctx) {
                if !accept_one_way_3d(policy, eff_pose.translation, eff_pose.rotation, ctx) {
                    return;
                }
            }
            let mut best_for_collider: Option<SweepHit3d> = None;
            self.for_each_primitive(rec.shape_id, eff_pose, &mut |other_shape, other_pose| {
                let hit = sweep_3d(shape, pose, delta, other_shape, other_pose);
                if matches!(hit.status, SweepStatus::Hit | SweepStatus::InitialOverlap) {
                    let cand = SweepHit3d {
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
        });

        out[start_len..].sort_by(|a, b| {
            a.toi
                .total_cmp(&b.toi)
                .then_with(|| a.collider.cmp(&b.collider))
        });
    }

    /// Appends all colliders whose AABB overlaps `aabb` to `out`, deterministically sorted by `ColliderHandle`.
    pub fn overlap_aabb(&self, aabb: Aabb3d, filter: QueryFilter, out: &mut Vec<ColliderHandle>) {
        let start_len = out.len();
        self.visit_aabb_candidates(aabb, filter, |handle| {
            if let Some(rec) = self.passes_filter(handle, filter) {
                if rec.cached_aabb.intersects(aabb) {
                    out.push(handle);
                }
            }
        });
        sort_and_dedup_tail(out, start_len);
    }

    /// Appends all colliders overlapping `shape` at `pose` to `out`, deterministically sorted by `ColliderHandle`.
    pub fn overlap_shape(
        &self,
        shape: &Shape3d,
        pose: Pose3d,
        filter: QueryFilter,
        out: &mut Vec<ColliderHandle>,
    ) {
        let query_aabb = shape.world_aabb(pose);
        let start_len = out.len();
        self.visit_aabb_candidates(query_aabb, filter, |handle| {
            let Some(rec) = self.passes_filter(handle, filter) else {
                return;
            };
            let mut hit = false;
            self.for_each_primitive(rec.shape_id, rec.effective_pose(), &mut |other_shape, other_pose| {
                if !hit
                    && matches!(
                        penetration_3d(shape, pose, other_shape, other_pose),
                        PenetrationStatus::Penetrating(_)
                    )
                {
                    hit = true;
                }
            });
            if hit {
                out.push(handle);
            }
        });
        sort_and_dedup_tail(out, start_len);
    }

    /// Appends all colliders containing `point` to `out`, deterministically sorted by `ColliderHandle`.
    pub fn point_query(&self, point: Vec3, filter: QueryFilter, out: &mut Vec<ColliderHandle>) {
        let pt_aabb = Aabb3d { min: point, max: point };
        let start_len = out.len();
        self.visit_aabb_candidates(pt_aabb, filter, |handle| {
            let Some(rec) = self.passes_filter(handle, filter) else {
                return;
            };
            let mut inside = false;
            self.for_each_primitive(rec.shape_id, rec.effective_pose(), &mut |shape, pose| {
                if !inside && contains_point_shape_3d(shape, pose, point) {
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
    pub fn contains_point(&self, point: Vec3, filter: QueryFilter) -> bool {
        let mut hits = Vec::new();
        self.point_query(point, filter, &mut hits);
        !hits.is_empty()
    }

    /// Finds the closest point on any matching collider within `max_dist` of `point`.
    #[must_use]
    pub fn closest_point(
        &self,
        point: Vec3,
        max_dist: f32,
        filter: QueryFilter,
    ) -> Option<ClosestPointHit3d> {
        if max_dist < 0.0 || !max_dist.is_finite() {
            return None;
        }
        let search_aabb = Aabb3d::from_center_half_extents(point, Vec3::splat(max_dist));
        let mut best: Option<ClosestPointHit3d> = None;

        self.visit_aabb_candidates(search_aabb, filter, |handle| {
            let Some(rec) = self.passes_filter(handle, filter) else {
                return;
            };
            self.for_each_primitive(rec.shape_id, rec.effective_pose(), &mut |shape, pose| {
                if let Some(cp) = closest_point_shape_3d(shape, pose, point) {
                    if cp.distance <= max_dist {
                        let cand = ClosestPointHit3d {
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
        shape: &Shape3d,
        pose: Pose3d,
        max_dist: f32,
        filter: QueryFilter,
    ) -> Option<(ColliderHandle, DistanceResult3d)> {
        if max_dist < 0.0 || !max_dist.is_finite() {
            return None;
        }
        let search_aabb = shape.world_aabb(pose).expand(max_dist);
        let mut best: Option<(ColliderHandle, DistanceResult3d)> = None;

        self.visit_aabb_candidates(search_aabb, filter, |handle| {
            let Some(rec) = self.passes_filter(handle, filter) else {
                return;
            };
            self.for_each_primitive(rec.shape_id, rec.effective_pose(), &mut |other_shape, other_pose| {
                if let Some(res) = distance_3d(shape, pose, other_shape, other_pose) {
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
        });

        best
    }

    /// Direct pair penetration/manifold test between two registered colliders.
    #[must_use]
    pub fn overlap_pair(
        &self,
        a: ColliderHandle,
        b: ColliderHandle,
    ) -> PenetrationStatus<ContactManifold3d> {
        let (Some(rec_a), Some(rec_b)) = (self.get(a), self.get(b)) else {
            return PenetrationStatus::Separated;
        };
        if !rec_a.enabled || !rec_b.enabled {
            return PenetrationStatus::Separated;
        }
        let mut combined = ContactManifold3d::new();
        let mut failed: Option<EpaFailureReason> = None;

        self.for_each_primitive(rec_a.shape_id, rec_a.effective_pose(), &mut |sa, pa| {
            self.for_each_primitive(rec_b.shape_id, rec_b.effective_pose(), &mut |sb, pb| {
                match penetration_3d(sa, pa, sb, pb) {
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
