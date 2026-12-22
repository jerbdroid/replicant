//! Asynchronous glTF 2.0 / GLB loader and GPU upload plugin.

use cerberus::ecs::World;
use replicant_app::{App, AppError, IntoSystemConfigs, Plugin, PostUpdateSet, ScheduleLabel};
use replicant_gfx::{
    FrameSceneLightingPool, GraphicsEngine, MaterialRegistry, MeshRegistry, TextureFormat,
    TextureRegistry, ViewportSurface,
};
use replicant_gltf::{
    GltfLoadEvent, GltfLoader, GltfUploadConfig, GltfUploadContext, poll_gltf_io_system,
    upload_gltf_assets_system,
};

use crate::plugins::graphics::GraphicsPlugin;
use crate::plugins::render::HdrForwardPlugin;

/// Registers [`GltfLoader`], [`GltfLoadEvent`], [`GltfUploadContext`], and the
/// split-thread decode/upload systems.
///
/// Automatically configures `GltfUploadContext` for linear HDR + shadow casting
/// when [`HdrForwardPlugin`] is present, or for the active [`ViewportSurface`]
/// format otherwise.
#[derive(Debug, Clone, Default)]
pub struct GltfPlugin {
    /// Run CPU decoding inline on the calling thread (ideal for headless/deterministic tests).
    pub inline: bool,
    /// Optional explicit upload config override.
    pub upload_config: Option<GltfUploadConfig>,
}

impl GltfPlugin {
    #[must_use]
    pub fn inline() -> Self {
        Self {
            inline: true,
            upload_config: None,
        }
    }
}

impl Plugin for GltfPlugin {
    fn build(&self, app: &mut App) {
        app.add_event::<GltfLoadEvent>();
        if !app.world().contains_resource::<GltfLoader>() {
            let loader = if self.inline {
                GltfLoader::new_inline()
            } else {
                GltfLoader::new()
            };
            app.insert_resource(loader);
        }
    }

    fn finish(&self, app: &mut App) -> Result<(), AppError> {
        if app.is_plugin_added::<GraphicsPlugin>() {
            if !app.world().contains_resource::<GltfUploadContext>() {
                let mut ctx = if app.is_plugin_added::<HdrForwardPlugin>() {
                    let mut c = GltfUploadContext::for_viewport(
                        TextureFormat::Rgba16Float,
                        Some(TextureFormat::Depth32Float),
                    );
                    c.config.output_linear_hdr = true;
                    c.config.cast_shadows = true;
                    if let Some(pool) = app.world().resource::<FrameSceneLightingPool>() {
                        c.config.scene_lighting_buffer = pool.current_bindless_index();
                    }
                    c
                } else {
                    let color_fmt = app
                        .world()
                        .non_send_resource::<ViewportSurface>()
                        .map_or(TextureFormat::Rgba8UnormSrgb, ViewportSurface::format);
                    GltfUploadContext::for_viewport(color_fmt, Some(TextureFormat::Depth32Float))
                };

                if let Some(override_cfg) = &self.upload_config {
                    ctx.config = override_cfg.clone();
                }
                app.insert_resource(ctx);
            }

            app.add_systems(
                ScheduleLabel::PostUpdate,
                (poll_gltf_io_system, upload_gltf_assets_system)
                    .chain()
                    .in_set(PostUpdateSet::AssetCommit),
            );
        } else {
            app.add_systems(
                ScheduleLabel::PostUpdate,
                poll_gltf_io_system.in_set(PostUpdateSet::AssetCommit),
            );
        }
        Ok(())
    }

    fn cleanup(&self, world: &mut World) -> Result<(), AppError> {
        let mut loader = world.remove_resource::<GltfLoader>();
        let mut upload_ctx = world.remove_resource::<GltfUploadContext>();
        let mut meshes = world.remove_resource::<MeshRegistry>();
        let mut materials = world.remove_resource::<MaterialRegistry>();
        let mut textures = world.remove_resource::<TextureRegistry>();

        if let Some(engine) = world.non_send_resource_mut::<GraphicsEngine>() {
            if let (Some(l), Some(m), Some(mat), Some(t)) = (
                loader.as_mut(),
                meshes.as_mut(),
                materials.as_mut(),
                textures.as_mut(),
            ) {
                let _ = l.retire_all(engine, m, mat, t);
            }
            if let Some(ctx) = upload_ctx.as_mut() {
                let _ = ctx.retire_all(engine);
            }
        }

        // Put shared registries back so GraphicsPlugin::cleanup can retire any remaining resources.
        if let Some(m) = meshes {
            world.insert_resource(m);
        }
        if let Some(mat) = materials {
            world.insert_resource(mat);
        }
        if let Some(t) = textures {
            world.insert_resource(t);
        }
        Ok(())
    }
}
