use cerberus::ecs::QueryView;
use cerberus::events::EventReader;
use cerberus::scheduler::{NonSendMut, Res, ResMut, TaskPool};
use replicant_gfx::{
    CacheId, CompiledFrameDrawLists, DrawEntry, DrawListCompiler, DrawMobility, DrawPhase,
    DrawPhaseMask, FrameDrawLists, FrameInstanceBufferPool, Frustum, FrustumIntersection,
    GraphicsEngine, InstanceData, MaterialRegistry, MeshRegistry, NoOpPacketCache, RhiError,
    ViewId,
};
use replicant_platform::WindowEvent;

use crate::runtime::FrameControl;

use super::camera::{Camera, Projection};
use super::mesh_renderer::{MeshRenderer, WorldBounds};
use super::transform::GlobalTransform;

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
/// Only recomputes `Aabb::transformed` when an entity's world matrix, `(mesh, submesh)`, or
/// mesh [`replicant_gfx::AssetEpoch`] changes—eliminating redundant AABB transforms for static
/// geometry across frames and across multiple camera/shadow views.
///
/// Should run after [`super::propagate_transforms_system`] and before [`extract_scene_system`].
pub fn update_world_bounds_system(
    mut query: QueryView<(&GlobalTransform, &MeshRenderer, &mut WorldBounds)>,
    meshes: Res<MeshRegistry>,
) {
    query.for_each_slices(|_, (transforms, renderers, bounds_slice)| {
        for ((tf, mr), wb) in transforms
            .iter()
            .zip(renderers.iter())
            .zip(bounds_slice.iter_mut())
        {
            let Some(epoch) = meshes.mesh_epoch(mr.mesh) else {
                wb.invalidate();
                continue;
            };
            let model = tf.to_mat4();
            if wb.is_fresh(model, mr.mesh, mr.submesh, epoch) {
                continue;
            }
            if let Some(local_bounds) = meshes.submesh_bounds(mr.mesh, mr.submesh) {
                wb.update(
                    local_bounds.transformed(model),
                    model,
                    mr.mesh,
                    mr.submesh,
                    epoch,
                );
            } else {
                wb.invalidate();
            }
        }
    });
}

/// Worker-eligible system that extracts visible `(&GlobalTransform, &MeshRenderer)` entities
/// against active `(&GlobalTransform, &Camera)` views into [`FrameInstanceStaging`] and Tier 1
/// [`FrameDrawLists`], performing two-stage CPU frustum culling (world-space AABB with optional
/// [`WorldBounds`] cache reuse, followed by OBB-vs-frustum refinement on straddling bounds)
/// using each submesh's local [`replicant_gfx::Aabb`] stored in [`MeshRegistry`].
///
/// Must run after [`super::propagate_transforms_system`] (and after
/// [`update_world_bounds_system`] if using cached [`WorldBounds`]).
pub fn extract_scene_system(
    mut cameras: QueryView<(&GlobalTransform, &Camera)>,
    mut renderers: QueryView<(&GlobalTransform, &MeshRenderer)>,
    world_bounds: QueryView<&WorldBounds>,
    meshes: Res<MeshRegistry>,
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
                active_views.push((*tf, *cam, view_proj, frustum));
            }
        }
    });

    stats.active_views = active_views.len() as u32;
    if active_views.is_empty() {
        return;
    }

    for (cam_tf, cam, view_proj, frustum) in &active_views {
        let is_ortho = matches!(cam.projection, Projection::Orthographic { .. });

        renderers.for_each_slices(|entities, (transforms, renderer_slice)| {
            for ((&entity, tf), mr) in entities
                .iter()
                .zip(transforms.iter())
                .zip(renderer_slice.iter())
            {
                if !mr.visible {
                    continue;
                }

                // Compute overlapping draw phases between this camera and mesh renderer.
                let mut overlapping = DrawPhaseMask::EMPTY;
                for phase in DrawPhase::ALL {
                    if cam.phases.contains(phase) && mr.phases.contains(phase) {
                        overlapping = overlapping.union(DrawPhaseMask::from_phase(phase));
                    }
                }
                if overlapping.is_empty() {
                    continue;
                }

                let model = tf.to_mat4();

                // Two-stage frustum culling against tight per-submesh AABB + OBB refinement
                // (bypassing screen-space overlay-only entries).
                if cam.frustum_culling && mr.frustum_culled && overlapping != DrawPhaseMask::OVERLAY
                {
                    stats.tested_renderers += 1;
                    if let Some(local_bounds) = meshes.submesh_bounds(mr.mesh, mr.submesh) {
                        let world_aabb = if let Some(wb) = world_bounds.get_ref(entity)
                            && let Some(epoch) = meshes.mesh_epoch(mr.mesh)
                            && wb.is_fresh(model, mr.mesh, mr.submesh, epoch)
                        {
                            stats.cached_bounds_hits += 1;
                            wb.aabb
                        } else {
                            local_bounds.transformed(model)
                        };

                        // For orthographic shadow views, skip the near plane so casters behind
                        // the shadow camera's near plane still project shadows into the frustum.
                        let plane_mask = if is_ortho && overlapping == DrawPhaseMask::SHADOW {
                            Frustum::WITHOUT_NEAR
                        } else {
                            Frustum::ALL_PLANES
                        };

                        match frustum.classify_aabb_masked(&world_aabb, plane_mask) {
                            FrustumIntersection::Outside => {
                                stats.culled_renderers += 1;
                                continue;
                            }
                            FrustumIntersection::Intersecting => {
                                if !frustum.intersects_obb_masked(&local_bounds, model, plane_mask)
                                {
                                    stats.culled_renderers += 1;
                                    stats.obb_culled_renderers += 1;
                                    continue;
                                }
                            }
                            FrustumIntersection::Inside => {}
                        }
                    }
                }

                let mvp = *view_proj * model;
                let instance_index =
                    staging.push(InstanceData::from_mvp_and_model(mvp, model).with_tint(mr.tint));
                stats.submitted_instances += 1;
                let sort_depth = cam.normalized_depth(cam_tf, tf.translation());

                let mut entry = DrawEntry::new(mr.mesh, mr.material)
                    .with_submesh(mr.submesh)
                    .with_layer(mr.layer)
                    .with_instances(instance_index, 1)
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
                        draw_lists.list_mut(cam.view_id, phase).push(entry);
                    }
                }
            }
        });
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
