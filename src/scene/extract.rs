use cerberus::ecs::QueryView;
use cerberus::events::EventReader;
use cerberus::scheduler::{NonSendMut, Res, ResMut, TaskPool};
use replicant_gfx::{
    CacheId, CompiledFrameDrawLists, DrawEntry, DrawListCompiler, DrawMobility, DrawPhase,
    FrameDrawLists, FrameInstanceBufferPool, GraphicsEngine, InstanceData, MaterialRegistry,
    MeshRegistry, NoOpPacketCache, RhiError, ViewId,
};
use replicant_platform::WindowEvent;

use crate::runtime::FrameControl;

use super::camera::Camera;
use super::mesh_renderer::MeshRenderer;
use super::transform::GlobalTransform;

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

/// Worker-eligible system that extracts visible `(&GlobalTransform, &MeshRenderer)` entities
/// against active `(&GlobalTransform, &Camera)` views into [`FrameInstanceStaging`] and Tier 1
/// [`FrameDrawLists`].
///
/// Must run after [`super::propagate_transforms_system`].
pub fn extract_scene_system(
    mut cameras: QueryView<(&GlobalTransform, &Camera)>,
    mut renderers: QueryView<(&GlobalTransform, &MeshRenderer)>,
    mut staging: ResMut<FrameInstanceStaging>,
    mut draw_lists: ResMut<FrameDrawLists>,
) {
    staging.clear();

    let mut active_views = Vec::new();
    cameras.for_each_slices(|_, (transforms, cams)| {
        for (tf, cam) in transforms.iter().zip(cams.iter()) {
            if cam.active {
                active_views.push((*tf, *cam, cam.view_projection(tf)));
            }
        }
    });

    if active_views.is_empty() {
        return;
    }

    for (cam_tf, cam, view_proj) in &active_views {
        renderers.for_each_slices(|entities, (transforms, meshes)| {
            for ((&entity, tf), mr) in entities
                .iter()
                .zip(transforms.iter())
                .zip(meshes.iter())
            {
                if !mr.visible {
                    continue;
                }

                // Check if any phase overlaps between camera and mesh renderer.
                let mut any_phase = false;
                for phase in DrawPhase::ALL {
                    if cam.phases.contains(phase) && mr.phases.contains(phase) {
                        any_phase = true;
                        break;
                    }
                }
                if !any_phase {
                    continue;
                }

                let model = tf.to_mat4();
                let mvp = *view_proj * model;
                let instance_index =
                    staging.push(InstanceData::from_mvp_and_model(mvp, model).with_tint(mr.tint));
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
                    if cam.phases.contains(phase) && mr.phases.contains(phase) {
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
