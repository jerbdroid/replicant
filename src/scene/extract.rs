use std::cell::UnsafeCell;

use cerberus::ecs::{Entity, QueryView};
use cerberus::events::EventReader;
use cerberus::scheduler::{Local, NonSendMut, Res, ResMut, TaskPool};
use glam::Mat4;
use replicant_gfx::{
    Aabb, AssetEpoch, CacheId, CompiledFrameDrawLists, DrawEntry, DrawListCompiler, DrawListShard,
    DrawMobility, DrawPhase, DrawPhaseMask, FrameDrawLists, FrameInstanceBufferPool, Frustum,
    FrustumIntersection, FrustumSoa, GraphicsEngine, InstanceData, MaterialRegistry, MeshRegistry,
    NoOpPacketCache, RhiError, ViewId,
};
use replicant_platform::WindowEvent;

use crate::runtime::FrameControl;

use super::camera::{Camera, Projection};
use super::mesh_renderer::{MeshRenderer, WorldBounds};
use super::transform::{GlobalTransform, TransformCache};

/// Entity slice chunk size used when fanning out [`extract_scene_system`] and
/// [`update_world_bounds_system`] across [`TaskPool`].
pub const PARALLEL_EXTRACT_CHUNK_SIZE: usize = 256;

/// Watermark published by [`update_world_bounds_system`] so [`extract_scene_system`] can verify
/// per-archetype [`WorldBounds`] freshness in $O(1)$ without per-entity `Mat4` comparisons.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WorldBoundsSyncState {
    /// World `change_tick` recorded at the end of the last [`update_world_bounds_system`] run
    /// (`0` if `update_world_bounds_system` has never run).
    pub last_sync_tick: u64,
    /// [`MeshRegistry::bounds_epoch`] observed during the last [`update_world_bounds_system`] run.
    pub last_bounds_epoch: AssetEpoch,
}

/// Per-frame culling and submission telemetry populated by [`extract_scene_system`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SceneExtractionStats {
    pub active_views: u32,
    pub tested_renderers: u32,
    pub culled_renderers: u32,
    /// Subset of `culled_renderers` whose world AABB straddled a frustum plane but was
    /// rejected by tighter OBB-vs-frustum refinement.
    pub obb_culled_renderers: u32,
    /// Number of frustum tests that reused a fresh cached [`WorldBounds`] AABB.
    pub cached_bounds_hits: u32,
    pub submitted_instances: u32,
}

/// Per-frame CPU staging buffer of [`InstanceData`] records populated by [`extract_scene_system`]
/// and uploaded to the GPU by [`upload_frame_instances_system`].
///
/// Stored as a `Send + Sync` resource in `cerberus::ecs::World` and reused across frames
/// without steady-state reallocations.
#[derive(Debug, Default)]
pub struct FrameInstanceStaging {
    instances: Vec<InstanceData>,
}

impl FrameInstanceStaging {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            instances: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.instances.clear();
    }

    /// Appends `instance` and returns its `u32` `first_instance` index.
    #[inline]
    pub fn push(&mut self, instance: InstanceData) -> u32 {
        let index = self.instances.len() as u32;
        self.instances.push(instance);
        index
    }

    /// Appends a slice of instances and returns the base `u32` `first_instance` index.
    #[inline]
    pub fn extend_from_slice(&mut self, instances: &[InstanceData]) -> u32 {
        let base = self.instances.len() as u32;
        self.instances.extend_from_slice(instances);
        base
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[InstanceData] {
        &self.instances
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.instances.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }
}

/// Worker-eligible system that keeps primary [`Camera`] (`ViewId(0)`) aspect ratios synchronized
/// with [`WindowEvent::Resized`] and [`WindowEvent::ScaleFactorChanged`] events.
pub fn sync_camera_aspect_system(
    mut window_events: EventReader<WindowEvent>,
    frame: Res<FrameControl>,
    mut cameras: QueryView<&mut Camera>,
) {
    let Some(primary_window) = frame.primary_window else {
        return;
    };

    let mut latest_aspect: Option<f32> = None;
    for event in window_events.read() {
        match *event {
            WindowEvent::Resized {
                window,
                physical_extent,
            }
            | WindowEvent::ScaleFactorChanged {
                window,
                physical_extent,
                ..
            } if window == primary_window && physical_extent.width > 0 && physical_extent.height > 0 => {
                latest_aspect =
                    Some((physical_extent.width as f32) / (physical_extent.height as f32));
            }
            _ => {}
        }
    }

    if let Some(aspect) = latest_aspect {
        cameras.for_each_slices(|_, cams| {
            for cam in cams.iter_mut() {
                if cam.view_id == ViewId(0) {
                    cam.aspect_ratio = aspect;
                }
            }
        });
    }
}

/// Worker-eligible system that keeps cached [`WorldBounds`] components synchronized with
/// [`GlobalTransform`] and [`MeshRegistry::submesh_bounds`].
///
/// Uses two-tier dirty tracking:
/// 1. **Archetype level ($O(\text{archetypes})$):** Skips untouched archetypes via Cerberus
///    bucket change ticks and [`MeshRegistry::bounds_epoch`] without reading slices or stamping
///    `WorldBounds` write ticks.
/// 2. **Per-entity level:** Inside dirty archetypes, compares [`TransformCache::generation`] and
///    `(mesh, submesh)` integers instead of full 64-byte `Mat4`s, skipping `GlobalTransform`
///    reads and `MeshRegistry` lookups for clean entities.
///
/// Should run after [`super::propagate_transforms_system`] and before [`extract_scene_system`].
pub fn update_world_bounds_system(
    mut query: QueryView<(
        &GlobalTransform,
        &MeshRenderer,
        Option<&TransformCache>,
        &mut WorldBounds,
    )>,
    meshes: Res<MeshRegistry>,
    pool: Res<TaskPool>,
    mut sync_state: ResMut<WorldBoundsSyncState>,
    mut last_run_tick: Local<u64>,
    mut last_bounds_epoch: Local<AssetEpoch>,
) {
    let prev_tick = *last_run_tick;
    let current_bounds_epoch = meshes.bounds_epoch();
    let meshes_changed = current_bounds_epoch != *last_bounds_epoch;

    query.for_each_slices_where(
        |combo| {
            prev_tick == 0
                || meshes_changed
                || combo
                    .change_tick::<GlobalTransform>()
                    .is_some_and(|t| t > prev_tick)
                || combo
                    .change_tick::<MeshRenderer>()
                    .is_some_and(|t| t > prev_tick)
                || combo
                    .change_tick::<WorldBounds>()
                    .is_some_and(|t| t > prev_tick)
        },
        |combo, _, (transforms, renderers, caches, bounds_slice)| {
            let gt_tick = combo.change_tick::<GlobalTransform>().unwrap_or(0);
            let tc_tick = combo.change_tick::<TransformCache>().unwrap_or(0);
            // Only trust `TransformCache::generation` when `TransformCache` is present and
            // `GlobalTransform` was not directly mutated bypassing `propagate_transforms_system`.
            let trust_transform_gen = caches.is_some() && gt_tick <= tc_tick;

            let len = bounds_slice.len();
            if len >= PARALLEL_EXTRACT_CHUNK_SIZE * 2 && pool.thread_count() > 1 {
                struct SyncBoundsPtr(*mut WorldBounds);
                // SAFETY: Each `parallel_for` worker accesses a strictly disjoint subslice
                // `start..end` of `bounds_slice`, and `WorldBounds` is `Send`.
                unsafe impl Sync for SyncBoundsPtr {}
                impl SyncBoundsPtr {
                    #[inline]
                    fn ptr(&self) -> *mut WorldBounds {
                        self.0
                    }
                }

                let chunk_count = len.div_ceil(PARALLEL_EXTRACT_CHUNK_SIZE);
                let base_ptr = SyncBoundsPtr(bounds_slice.as_mut_ptr());
                let meshes_ref: &MeshRegistry = &meshes;

                pool.parallel_for(chunk_count, |chunk_idx| {
                    let start = chunk_idx * PARALLEL_EXTRACT_CHUNK_SIZE;
                    let end = (start + PARALLEL_EXTRACT_CHUNK_SIZE).min(len);
                    // SAFETY: `start..end` is within `0..len` and disjoint across all `chunk_idx`.
                    let sub_bounds = unsafe {
                        std::slice::from_raw_parts_mut(base_ptr.ptr().add(start), end - start)
                    };
                    let sub_caches = caches.map(|c| &c[start..end]);
                    update_world_bounds_slice(
                        &transforms[start..end],
                        &renderers[start..end],
                        sub_caches,
                        sub_bounds,
                        meshes_ref,
                        trust_transform_gen,
                        meshes_changed,
                    );
                });
            } else {
                update_world_bounds_slice(
                    transforms,
                    renderers,
                    caches,
                    bounds_slice,
                    &meshes,
                    trust_transform_gen,
                    meshes_changed,
                );
            }
        },
    );

    let end_tick = query.change_tick();
    *last_run_tick = end_tick;
    *last_bounds_epoch = current_bounds_epoch;
    sync_state.last_sync_tick = end_tick;
    sync_state.last_bounds_epoch = current_bounds_epoch;
}

fn update_world_bounds_slice(
    transforms: &[GlobalTransform],
    renderers: &[MeshRenderer],
    caches: Option<&[TransformCache]>,
    bounds_slice: &mut [WorldBounds],
    meshes: &MeshRegistry,
    trust_transform_gen: bool,
    meshes_changed: bool,
) {
    if trust_transform_gen && let Some(caches) = caches {
        for (((tf, mr), cache), wb) in transforms
            .iter()
            .zip(renderers.iter())
            .zip(caches.iter())
            .zip(bounds_slice.iter_mut())
        {
            let transform_gen = cache.generation();
            if !meshes_changed && wb.is_fresh_gen(transform_gen, mr.mesh, mr.submesh) {
                continue;
            }
            let Some(epoch) = meshes.mesh_epoch(mr.mesh) else {
                wb.invalidate();
                continue;
            };
            if meshes_changed
                && wb.is_fresh_gen_with_epoch(transform_gen, mr.mesh, mr.submesh, epoch)
            {
                continue;
            }
            if let Some(local_bounds) = meshes.submesh_bounds(mr.mesh, mr.submesh) {
                wb.update(
                    local_bounds.transformed(tf.to_mat4()),
                    transform_gen,
                    mr.mesh,
                    mr.submesh,
                    epoch,
                );
            } else {
                wb.invalidate();
            }
        }
        return;
    }

    // Fallback path: no `TransformCache` or `GlobalTransform` was mutated directly.
    for ((tf, mr), wb) in transforms
        .iter()
        .zip(renderers.iter())
        .zip(bounds_slice.iter_mut())
    {
        let Some(epoch) = meshes.mesh_epoch(mr.mesh) else {
            wb.invalidate();
            continue;
        };
        if let Some(local_bounds) = meshes.submesh_bounds(mr.mesh, mr.submesh) {
            wb.update(
                local_bounds.transformed(tf.to_mat4()),
                0,
                mr.mesh,
                mr.submesh,
                epoch,
            );
        } else {
            wb.invalidate();
        }
    }
}

struct ActiveView {
    cam_tf: GlobalTransform,
    cam: Camera,
    view_proj: Mat4,
    frustum: Frustum,
    frustum_soa: FrustumSoa,
    is_ortho: bool,
}

#[derive(Default)]
struct ExtractionShard {
    instances: Vec<InstanceData>,
    phase_shards: [DrawListShard; 6],
    tested_renderers: u32,
    culled_renderers: u32,
    obb_culled_renderers: u32,
    cached_bounds_hits: u32,
}

impl ExtractionShard {
    #[inline]
    fn emit(&mut self, view: &ActiveView, entity: Entity, tf: &GlobalTransform, model: Mat4, mr: &MeshRenderer, overlapping: DrawPhaseMask) {
        let mvp = view.view_proj * model;
        let local_instance_idx = self.instances.len() as u32;
        self.instances
            .push(InstanceData::from_mvp_and_model(mvp, model).with_tint(mr.tint));
        let sort_depth = view.cam.normalized_depth(&view.cam_tf, tf.translation());

        let mut entry = DrawEntry::new(mr.mesh, mr.material)
            .with_submesh(mr.submesh)
            .with_layer(mr.layer)
            .with_instances(local_instance_idx, 1)
            .with_depth(sort_depth);

        if mr.mobility == DrawMobility::StaticCacheable {
            let cache_id = CacheId(
                (u64::from(entity.index()) << 16)
                    | u64::from(mr.submesh)
                    | 1u64.wrapping_shl(48),
            );
            entry = entry.with_cache_id(cache_id, mr.mobility);
        }

        for phase in DrawPhase::ALL {
            if overlapping.contains(phase) {
                self.phase_shards[phase as usize].push(entry);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct CullCandidate {
    entity: Entity,
    slice_idx: usize,
    overlapping: DrawPhaseMask,
    world_aabb: Aabb,
    /// Populated on the uncached fallback path to avoid a duplicate `MeshRegistry` lookup on OBB
    /// refinement; `None` on the cached `WorldBounds` fast path so `Outside`/`Inside` entities
    /// never touch `MeshRegistry`.
    local_bounds: Option<Aabb>,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn flush_cull_batch(
    batch: &mut [Option<CullCandidate>; 4],
    batch_len: &mut usize,
    plane_mask: u8,
    transforms: &[GlobalTransform],
    renderers: &[MeshRenderer],
    meshes: &MeshRegistry,
    view: &ActiveView,
    out: &mut ExtractionShard,
) {
    let count = *batch_len;
    if count == 0 {
        return;
    }

    let mut aabbs = [Aabb::EMPTY; 4];
    for (i, slot) in batch.iter().enumerate().take(count) {
        if let Some(cand) = slot {
            aabbs[i] = cand.world_aabb;
        }
    }

    let results = view.frustum_soa.classify_aabb_x4_masked(&aabbs, plane_mask);

    for (i, slot) in batch.iter_mut().enumerate().take(count) {
        let Some(cand) = slot.take() else {
            continue;
        };
        match results[i] {
            FrustumIntersection::Outside => {
                out.culled_renderers += 1;
            }
            FrustumIntersection::Intersecting => {
                let tf = &transforms[cand.slice_idx];
                let model = tf.to_mat4();
                let mr = &renderers[cand.slice_idx];
                let local_bounds = cand
                    .local_bounds
                    .or_else(|| meshes.submesh_bounds(mr.mesh, mr.submesh));
                if local_bounds.is_none_or(|lb| {
                    view.frustum.intersects_obb_masked(&lb, model, plane_mask)
                }) {
                    out.emit(view, cand.entity, tf, model, mr, cand.overlapping);
                } else {
                    out.culled_renderers += 1;
                    out.obb_culled_renderers += 1;
                }
            }
            FrustumIntersection::Inside => {
                let tf = &transforms[cand.slice_idx];
                let mr = &renderers[cand.slice_idx];
                out.emit(view, cand.entity, tf, tf.to_mat4(), mr, cand.overlapping);
            }
        }
    }
    *batch_len = 0;
}

#[allow(clippy::too_many_arguments)]
fn extract_slice_into_shard(
    entities: &[Entity],
    transforms: &[GlobalTransform],
    renderers: &[MeshRenderer],
    bounds_slice: Option<&[WorldBounds]>,
    bounds_synced: bool,
    meshes: &MeshRegistry,
    view: &ActiveView,
    out: &mut ExtractionShard,
) {
    let mut batch: [Option<CullCandidate>; 4] = [None; 4];
    let mut batch_len = 0usize;
    let mut batch_plane_mask = Frustum::ALL_PLANES;
    let synced_bounds = if bounds_synced { bounds_slice } else { None };

    for (slice_idx, (&entity, mr)) in entities.iter().zip(renderers.iter()).enumerate() {
        if !mr.visible {
            continue;
        }

        let mut overlapping = DrawPhaseMask::EMPTY;
        for phase in DrawPhase::ALL {
            if view.cam.phases.contains(phase) && mr.phases.contains(phase) {
                overlapping = overlapping.union(DrawPhaseMask::from_phase(phase));
            }
        }
        if overlapping.is_empty() {
            continue;
        }

        if view.cam.frustum_culling && mr.frustum_culled && overlapping != DrawPhaseMask::OVERLAY {
            out.tested_renderers += 1;
            let cached_aabb = synced_bounds
                .map(|slice| &slice[slice_idx])
                .filter(|wb| wb.is_valid())
                .map(|wb| wb.aabb);

            let world_and_local = if let Some(world_aabb) = cached_aabb {
                out.cached_bounds_hits += 1;
                Some((world_aabb, None))
            } else {
                meshes.submesh_bounds(mr.mesh, mr.submesh).map(|lb| {
                    let world_aabb = lb.transformed(transforms[slice_idx].to_mat4());
                    (world_aabb, Some(lb))
                })
            };

            if let Some((world_aabb, local_bounds)) = world_and_local {
                // For orthographic shadow views, skip the near plane so casters behind
                // the shadow camera's near plane still project shadows into the frustum.
                let plane_mask = if view.is_ortho && overlapping == DrawPhaseMask::SHADOW {
                    Frustum::WITHOUT_NEAR
                } else {
                    Frustum::ALL_PLANES
                };

                if batch_len > 0 && plane_mask != batch_plane_mask {
                    flush_cull_batch(
                        &mut batch,
                        &mut batch_len,
                        batch_plane_mask,
                        transforms,
                        renderers,
                        meshes,
                        view,
                        out,
                    );
                }
                batch_plane_mask = plane_mask;
                batch[batch_len] = Some(CullCandidate {
                    entity,
                    slice_idx,
                    overlapping,
                    world_aabb,
                    local_bounds,
                });
                batch_len += 1;

                if batch_len == 4 {
                    flush_cull_batch(
                        &mut batch,
                        &mut batch_len,
                        batch_plane_mask,
                        transforms,
                        renderers,
                        meshes,
                        view,
                        out,
                    );
                }
                continue;
            }
        }

        // Flush pending SIMD batch before emitting an unculled entry to preserve exact
        // deterministic entity ordering.
        if batch_len > 0 {
            flush_cull_batch(
                &mut batch,
                &mut batch_len,
                batch_plane_mask,
                transforms,
                renderers,
                meshes,
                view,
                out,
            );
        }
        let tf = &transforms[slice_idx];
        out.emit(view, entity, tf, tf.to_mat4(), mr, overlapping);
    }

    if batch_len > 0 {
        flush_cull_batch(
            &mut batch,
            &mut batch_len,
            batch_plane_mask,
            transforms,
            renderers,
            meshes,
            view,
            out,
        );
    }
}

fn merge_shard(
    shard: &mut ExtractionShard,
    view_id: ViewId,
    staging: &mut FrameInstanceStaging,
    draw_lists: &mut FrameDrawLists,
    stats: &mut SceneExtractionStats,
) {
    if !shard.instances.is_empty() {
        let base_instance = staging.extend_from_slice(&shard.instances);
        stats.submitted_instances += shard.instances.len() as u32;
        for phase in DrawPhase::ALL {
            let phase_shard = &mut shard.phase_shards[phase as usize];
            if !phase_shard.is_empty() {
                phase_shard.offset_instances(base_instance);
                draw_lists.list_mut(view_id, phase).append_shard(phase_shard);
            }
        }
    }
    stats.tested_renderers += shard.tested_renderers;
    stats.culled_renderers += shard.culled_renderers;
    stats.obb_culled_renderers += shard.obb_culled_renderers;
    stats.cached_bounds_hits += shard.cached_bounds_hits;
}

/// Worker-eligible system that extracts visible `(&GlobalTransform, &MeshRenderer)` entities
/// against active `(&GlobalTransform, &Camera)` views into [`FrameInstanceStaging`] and Tier 1
/// [`FrameDrawLists`], performing two-stage 4-wide SIMD CPU frustum culling (world-space AABB
/// with [`WorldBounds`] cache reuse + OBB-vs-frustum refinement on straddling bounds) and
/// automatically fanning out large entity slices across the shared Cerberus [`TaskPool`] via
/// [`DrawListShard`]s.
///
/// Must run after [`super::propagate_transforms_system`] (and after
/// [`update_world_bounds_system`] if using cached [`WorldBounds`]).
#[allow(clippy::too_many_arguments)]
pub fn extract_scene_system(
    mut cameras: QueryView<(&GlobalTransform, &Camera)>,
    renderers: QueryView<(&GlobalTransform, &MeshRenderer, Option<&WorldBounds>)>,
    meshes: Res<MeshRegistry>,
    sync_state: Res<WorldBoundsSyncState>,
    pool: Res<TaskPool>,
    mut staging: ResMut<FrameInstanceStaging>,
    mut draw_lists: ResMut<FrameDrawLists>,
    mut stats: ResMut<SceneExtractionStats>,
) {
    staging.clear();
    *stats = SceneExtractionStats::default();

    let mut active_views = Vec::new();
    cameras.for_each_slices(|_, (transforms, cams)| {
        for (tf, cam) in transforms.iter().zip(cams.iter()) {
            if cam.active {
                let view_proj = cam.view_projection(tf);
                let frustum = Frustum::from_view_projection(view_proj);
                let frustum_soa = FrustumSoa::from_frustum(&frustum);
                active_views.push(ActiveView {
                    cam_tf: *tf,
                    cam: *cam,
                    view_proj,
                    frustum,
                    frustum_soa,
                    is_ortho: matches!(cam.projection, Projection::Orthographic { .. }),
                });
            }
        }
    });

    stats.active_views = active_views.len() as u32;
    if active_views.is_empty() {
        return;
    }

    let meshes_ref: &MeshRegistry = &meshes;
    let current_bounds_epoch = meshes.bounds_epoch();
    let global_bounds_ready =
        sync_state.last_sync_tick > 0 && sync_state.last_bounds_epoch == current_bounds_epoch;

    for view in &active_views {
        renderers.for_each_slices_with_combo(
            |combo, entities, (transforms, renderer_slice, bounds_slice)| {
                let bounds_synced = global_bounds_ready
                    && bounds_slice.is_some()
                    && combo
                        .change_tick::<GlobalTransform>()
                        .is_none_or(|t| t <= sync_state.last_sync_tick)
                    && combo
                        .change_tick::<MeshRenderer>()
                        .is_none_or(|t| t <= sync_state.last_sync_tick)
                    && combo
                        .change_tick::<WorldBounds>()
                        .is_none_or(|t| t <= sync_state.last_sync_tick);

                let len = entities.len();
                if len >= PARALLEL_EXTRACT_CHUNK_SIZE * 2 && pool.thread_count() > 1 {
                    struct SyncShardSlot(UnsafeCell<ExtractionShard>);
                    // SAFETY: Each index `0..chunk_count` is written at most once by `parallel_for`.
                    unsafe impl Sync for SyncShardSlot {}

                    let chunk_count = len.div_ceil(PARALLEL_EXTRACT_CHUNK_SIZE);
                    let slots: Vec<SyncShardSlot> = (0..chunk_count)
                        .map(|_| SyncShardSlot(UnsafeCell::new(ExtractionShard::default())))
                        .collect();

                    pool.parallel_for(chunk_count, |chunk_idx| {
                        let start = chunk_idx * PARALLEL_EXTRACT_CHUNK_SIZE;
                        let end = (start + PARALLEL_EXTRACT_CHUNK_SIZE).min(len);
                        // SAFETY: `parallel_for` invokes each `chunk_idx` in `0..chunk_count` once.
                        let shard = unsafe { &mut *slots[chunk_idx].0.get() };
                        let sub_bounds = bounds_slice.map(|s| &s[start..end]);
                        extract_slice_into_shard(
                            &entities[start..end],
                            &transforms[start..end],
                            &renderer_slice[start..end],
                            sub_bounds,
                            bounds_synced,
                            meshes_ref,
                            view,
                            shard,
                        );
                    });

                    // Merge shards in deterministic chunk order `0..chunk_count`.
                    for slot in slots {
                        let mut shard = slot.0.into_inner();
                        merge_shard(
                            &mut shard,
                            view.cam.view_id,
                            &mut staging,
                            &mut draw_lists,
                            &mut stats,
                        );
                    }
                } else {
                    let mut shard = ExtractionShard::default();
                    extract_slice_into_shard(
                        entities,
                        transforms,
                        renderer_slice,
                        bounds_slice,
                        bounds_synced,
                        meshes_ref,
                        view,
                        &mut shard,
                    );
                    merge_shard(
                        &mut shard,
                        view.cam.view_id,
                        &mut staging,
                        &mut draw_lists,
                        &mut stats,
                    );
                }
            },
        );
    }
}

/// Main-thread system that uploads [`FrameInstanceStaging`] into the next ring slot of
/// [`FrameInstanceBufferPool`] and binds it on [`MeshRegistry`] before draw-list compilation.
pub fn upload_frame_instances_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut pool: ResMut<FrameInstanceBufferPool>,
    mut meshes: ResMut<MeshRegistry>,
    staging: Res<FrameInstanceStaging>,
) -> Result<(), RhiError> {
    let binding = pool.upload_next(&mut engine, staging.as_slice())?;
    meshes.set_instance_stream(Some(binding));
    Ok(())
}

/// Worker-eligible system that compiles Tier 1 [`FrameDrawLists`] in parallel into Tier 2
/// [`CompiledFrameDrawLists`] using [`MeshRegistry`] and [`MaterialRegistry`].
pub fn compile_scene_draw_lists_system(
    high_level: Res<FrameDrawLists>,
    meshes: Res<MeshRegistry>,
    materials: Res<MaterialRegistry>,
    pool: Res<TaskPool>,
    mut compiled: ResMut<CompiledFrameDrawLists>,
) {
    let epoch = meshes.global_epoch().max(materials.global_epoch());
    *compiled = DrawListCompiler::compile_frame_parallel(
        &high_level,
        &*meshes,
        &*materials,
        &NoOpPacketCache,
        &pool,
        epoch,
    );
}
