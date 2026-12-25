//! Hybrid rendering plugin architecture:
//! - [`RenderCorePlugin`]: shared draw-list, staging, extraction, instance upload,
//!   and draw-list compilation infrastructure.
//! - [`ViewportRenderPlugin`]: swappable default forward draw-list viewport submitter.
//! - [`HdrForwardPlugin`]: swappable Clustered Forward+ HDR / shadow / IBL submitter.

use cerberus::ecs::World;
use cerberus::events::EventReader;
use cerberus::scheduler::{NonSendMut, Res, ResMut};
use glam::Vec2;
use replicant_app::{App, AppError, IntoSystemConfigs, Plugin, PreUpdateSet, RenderSet, ScheduleLabel};
use replicant_gfx::{
    CompiledFrameDrawLists, Frame2dDraw, FrameDebugDraw, FrameDrawLists, FrameInstanceBufferPool,
    FrameOverlay, FrameSceneLightingPool, GraphicsEngine, HdrForwardPipeline,
    HdrForwardPipelineConfig, IblBakeConfig, IblBaker, IblEnvironment, LoadOp, ProceduralSkyDesc,
    RhiError, SurfaceFrameStatus, TextureFormat, ViewportSurface, record_2d_pass,
    record_debug_draw_pass, record_overlay_pass,
};
use replicant_platform::WindowEvent;

/// Tracks the primary window's physical extent and DPI scale factor for screen-space
/// overlays, text, and debug drawing.
#[derive(Debug, Clone, Copy)]
pub struct ViewportScale {
    pub scale_factor: f32,
    pub viewport_physical: (u32, u32),
}

impl Default for ViewportScale {
    fn default() -> Self {
        Self {
            scale_factor: 1.0,
            viewport_physical: (1280, 720),
        }
    }
}

impl ViewportScale {
    #[inline]
    #[must_use]
    pub fn viewport_logical(&self) -> Vec2 {
        let s = self.scale_factor.max(0.25);
        Vec2::new(
            self.viewport_physical.0 as f32 / s,
            self.viewport_physical.1 as f32 / s,
        )
    }
}

/// Updates [`ViewportScale`] from OS window lifecycle events during `PreUpdateSet::WindowEvents`.
pub fn track_viewport_scale_system(
    mut events: EventReader<WindowEvent>,
    mut scale: ResMut<ViewportScale>,
) {
    for ev in events.read() {
        match *ev {
            WindowEvent::Created {
                physical_extent,
                scale_factor,
                ..
            } => {
                scale.viewport_physical = (
                    physical_extent.width.max(1),
                    physical_extent.height.max(1),
                );
                scale.scale_factor = (scale_factor as f32).max(0.25);
            }
            WindowEvent::Resized {
                physical_extent, ..
            } => {
                if physical_extent.width > 0 && physical_extent.height > 0 {
                    scale.viewport_physical = (physical_extent.width, physical_extent.height);
                }
            }
            WindowEvent::ScaleFactorChanged {
                scale_factor,
                physical_extent,
                ..
            } => {
                scale.scale_factor = (scale_factor as f32).max(0.25);
                if physical_extent.width > 0 && physical_extent.height > 0 {
                    scale.viewport_physical = (physical_extent.width, physical_extent.height);
                }
            }
            _ => {}
        }
    }
}

use crate::runtime::{
    FrameControl, ViewportRenderSettings, clear_draw_lists_system, clear_frame_debug_draw_system,
    clear_frame_overlay_system, render_viewport_draw_lists_system,
};
use crate::scene::{
    FrameInstanceStaging, FrameLightingStaging, LightingExtractionStats, SceneEnvironment,
    SceneExtractionStats, compile_scene_draw_lists_system, extract_lighting_system,
    extract_scene_system, upload_frame_instances_system, upload_frame_lighting_system,
};

/// Shared rendering foundation plugin backing both [`ViewportRenderPlugin`] and
/// [`HdrForwardPlugin`] (as well as custom/headless render submitters).
///
/// Registers:
/// - `FrameDrawLists`, `FrameInstanceStaging`, `CompiledFrameDrawLists`,
///   `SceneExtractionStats`, `FrameLightingStaging`, `LightingExtractionStats`,
///   and `FrameInstanceBufferPool`.
/// - `RenderSet::Clear` -> `Extract` -> `Upload` -> `Compile` systems.
#[derive(Debug, Clone)]
pub struct RenderCorePlugin {
    /// Initial number of ring-buffered frames in [`FrameInstanceBufferPool`].
    pub instance_buffer_frames: u32,
    /// Initial per-frame instance capacity in [`FrameInstanceBufferPool`].
    pub initial_instance_capacity: usize,
}

impl Default for RenderCorePlugin {
    fn default() -> Self {
        Self {
            instance_buffer_frames: 1,
            initial_instance_capacity: 256,
        }
    }
}

impl Plugin for RenderCorePlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<ViewportScale>() {
            app.init_resource::<ViewportScale>();
        }
        if !app.world().contains_resource::<crate::scene::SceneManager>() {
            app.init_resource::<crate::scene::SceneManager>();
        }
        app.init_resource::<FrameDrawLists>()
            .init_resource::<Frame2dDraw>()
            .init_resource::<FrameOverlay>()
            .init_resource::<FrameDebugDraw>()
            .init_resource::<FrameInstanceStaging>()
            .init_resource::<CompiledFrameDrawLists>()
            .init_resource::<SceneExtractionStats>()
            .init_resource::<SceneEnvironment>()
            .init_resource::<FrameLightingStaging>()
            .init_resource::<LightingExtractionStats>();
    }

    fn finish(&self, app: &mut App) -> Result<(), AppError> {
        if let Some(vp) = app.world().non_send_resource::<ViewportSurface>() {
            let dims = vp.dimensions();
            if dims.0 > 0
                && dims.1 > 0
                && let Some(scale) = app.world_mut().resource_mut::<ViewportScale>()
            {
                scale.viewport_physical = dims;
            }
        }

        if app
            .world()
            .contains_resource::<cerberus::events::Events<WindowEvent>>()
        {
            app.add_systems(
                ScheduleLabel::PreUpdate,
                track_viewport_scale_system.in_set(PreUpdateSet::WindowEvents),
            );
        }

        let has_engine = app
            .world()
            .non_send_resource::<GraphicsEngine>()
            .is_some();

        if has_engine && !app.world().contains_resource::<FrameInstanceBufferPool>() {
            let pool = {
                let engine = app
                    .world_mut()
                    .non_send_resource_mut::<GraphicsEngine>()
                    .expect("checked above");
                FrameInstanceBufferPool::new(
                    engine,
                    self.instance_buffer_frames,
                    self.initial_instance_capacity,
                    Some("replicant_frame_instances"),
                )
                .map_err(|e| AppError::custom(e.to_string()))?
            };
            app.insert_resource(pool);
        }

        app.add_systems(
            ScheduleLabel::Render,
            (
                clear_draw_lists_system.in_set(RenderSet::Clear),
                clear_frame_overlay_system.in_set(RenderSet::Clear),
                clear_frame_debug_draw_system.in_set(RenderSet::Clear),
                extract_scene_system.in_set(RenderSet::Extract),
                compile_scene_draw_lists_system.in_set(RenderSet::Compile),
            ),
        );

        if has_engine {
            app.add_systems(
                ScheduleLabel::Render,
                upload_frame_instances_system.in_set(RenderSet::Upload),
            );
        }

        Ok(())
    }

    fn cleanup(&self, world: &mut World) -> Result<(), AppError> {
        let pool = world.remove_resource::<FrameInstanceBufferPool>();
        if let (Some(p), Some(engine)) = (pool, world.non_send_resource_mut::<GraphicsEngine>()) {
            let _ = p.retire(engine);
        }
        Ok(())
    }
}

/// Default swappable render submitter plugin that presents [`CompiledFrameDrawLists`]
/// onto the primary [`ViewportSurface`] via [`render_viewport_draw_lists_system`].
///
/// Requires [`RenderCorePlugin`]. Disable this plugin in `DefaultPlugins` to swap
/// in [`HdrForwardPlugin`] or a custom headless/offscreen render submitter.
#[derive(Debug, Clone, Default)]
pub struct ViewportRenderPlugin {
    pub settings: ViewportRenderSettings,
}

impl ViewportRenderPlugin {
    #[must_use]
    pub fn with_settings(settings: ViewportRenderSettings) -> Self {
        Self { settings }
    }
}

impl Plugin for ViewportRenderPlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<ViewportRenderSettings>() {
            app.insert_resource(self.settings.clone());
        }
    }

    fn finish(&self, app: &mut App) -> Result<(), AppError> {
        if app
            .world()
            .non_send_resource::<ViewportSurface>()
            .is_some()
        {
            app.add_systems(
                ScheduleLabel::Render,
                render_viewport_draw_lists_system
                    .in_set(RenderSet::Submit)
                    .weight(500),
            );
        }
        Ok(())
    }
}

/// Optional procedural sky IBL baking configuration for [`HdrForwardPlugin`].
#[derive(Debug, Clone, Default)]
pub struct HdrProceduralSkyConfig {
    pub sky: ProceduralSkyDesc,
    pub bake: IblBakeConfig,
}

/// Resource wrapper holding a baked [`IblEnvironment`] owned by [`HdrForwardPlugin`]
/// so it is automatically retired during [`Plugin::cleanup`].
pub struct OwnedIblEnvironment(pub IblEnvironment);

/// Main-thread system that renders the current frame through [`HdrForwardPipeline`]
/// onto the primary [`ViewportSurface`] and updates [`FrameControl`].
pub fn render_hdr_viewport_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut viewport: NonSendMut<ViewportSurface>,
    hdr_pipeline: NonSendMut<HdrForwardPipeline>,
    draw_lists: Res<CompiledFrameDrawLists>,
    (frame_2d, debug_draw, overlay): (Res<Frame2dDraw>, Res<FrameDebugDraw>, Res<FrameOverlay>),
    env: Res<SceneEnvironment>,
    mut lighting_staging: ResMut<FrameLightingStaging>,
    mut frame: ResMut<FrameControl>,
) -> Result<(), RhiError> {
    if !frame.should_continue() {
        return Ok(());
    }
    let cluster_inputs = lighting_staging.cluster_cull_inputs();
    let skybox_inputs = lighting_staging.skybox_inputs(&env);
    let status = engine.render_to_viewport(&mut viewport, |graph, backbuffer, dimensions| {
        lighting_staging.viewport_dimensions = dimensions;
        let outs = hdr_pipeline.record_graph_full_with_outputs(
            graph,
            backbuffer,
            dimensions,
            &draw_lists,
            cluster_inputs.as_ref(),
            skybox_inputs.as_ref(),
            !debug_draw.is_empty(),
        );
        record_2d_pass(graph, backbuffer, dimensions, &frame_2d, LoadOp::Load);
        record_debug_draw_pass(graph, backbuffer, Some(outs.scene_depth), dimensions, &debug_draw);
        record_overlay_pass(graph, backbuffer, dimensions, &overlay);
    })?;
    frame.last_frame_status = Some(status);
    if let SurfaceFrameStatus::Presented { frame_number } = status {
        frame.frame_number = frame_number;
        frame.presented_frames += 1;
    }
    Ok(())
}

/// Swappable Clustered Forward+ HDR/IBL render pipeline plugin.
///
/// Requires [`RenderCorePlugin`]. Replaces [`ViewportRenderPlugin`] when
/// rendering PBR scenes with shadows, clustered lighting, procedural sky IBL,
/// bloom, and ACES tonemapping.
#[derive(Debug, Clone)]
pub struct HdrForwardPlugin {
    pub pipeline_config: HdrForwardPipelineConfig,
    /// Optional procedural sky IBL baked automatically during `finish()`.
    pub procedural_sky: Option<HdrProceduralSkyConfig>,
    /// Target color format used when running headless without a `ViewportSurface`.
    pub headless_target_format: TextureFormat,
    /// Initial viewport dimensions recorded into `FrameLightingStaging` when headless.
    pub headless_dimensions: (u32, u32),
}

impl Default for HdrForwardPlugin {
    fn default() -> Self {
        Self {
            pipeline_config: HdrForwardPipelineConfig::default(),
            procedural_sky: Some(HdrProceduralSkyConfig::default()),
            headless_target_format: TextureFormat::Rgba8Unorm,
            headless_dimensions: (1280, 720),
        }
    }
}

impl Plugin for HdrForwardPlugin {
    fn build(&self, _app: &mut App) {}

    fn finish(&self, app: &mut App) -> Result<(), AppError> {
        let (target_format, dims, has_viewport) = match app
            .world()
            .non_send_resource::<ViewportSurface>()
        {
            Some(vp) => (vp.format(), vp.dimensions(), true),
            None => (self.headless_target_format, self.headless_dimensions, false),
        };

        let (hdr_pipeline, lighting_pool, baked_ibl) = {
            let engine = app
                .world_mut()
                .non_send_resource_mut::<GraphicsEngine>()
                .ok_or_else(|| {
                    AppError::custom("GraphicsEngine missing during HdrForwardPlugin::finish")
                })?;

            let hdr_pipeline =
                HdrForwardPipeline::new(engine, target_format, self.pipeline_config.clone())
                    .map_err(|e| AppError::custom(e.to_string()))?;

            let lighting_pool =
                FrameSceneLightingPool::new(engine, Some("replicant_hdr_lighting"))
                    .map_err(|e| AppError::custom(e.to_string()))?;

            let baked_ibl = if let Some(sky_cfg) = &self.procedural_sky {
                let baker = IblBaker::new(engine).map_err(|e| AppError::custom(e.to_string()))?;
                let ibl_env = baker
                    .bake_procedural_sky(engine, &sky_cfg.sky, sky_cfg.bake)
                    .map_err(|e| AppError::custom(e.to_string()))?;
                baker
                    .retire(engine)
                    .map_err(|e| AppError::custom(e.to_string()))?;
                Some(ibl_env)
            } else {
                None
            };

            (hdr_pipeline, lighting_pool, baked_ibl)
        };

        if let Some(ibl_env) = baked_ibl {
            if let Some(env) = app.world_mut().resource_mut::<SceneEnvironment>() {
                env.apply_ibl(&ibl_env);
            }
            app.insert_non_send_resource(OwnedIblEnvironment(ibl_env));
        }

        if let Some(staging) = app.world_mut().resource_mut::<FrameLightingStaging>() {
            staging.set_shadow_map(
                hdr_pipeline.shadow_map_bindless(),
                hdr_pipeline.shadow_sampler_bindless(),
            );
            staging.set_cluster_grid(
                hdr_pipeline.cluster_grid_bindless(),
                hdr_pipeline.cluster_indices_bindless(),
                hdr_pipeline.cluster_dims(),
            );
            staging.viewport_dimensions = (dims.0.max(1), dims.1.max(1));
        }

        let initial_scene_buf = lighting_pool.current_bindless_index();
        if let Some(upload_ctx) = app
            .world_mut()
            .resource_mut::<replicant_gltf::GltfUploadContext>()
        {
            upload_ctx.config.scene_lighting_buffer = initial_scene_buf;
            upload_ctx.config.output_linear_hdr = true;
            upload_ctx.config.cast_shadows = true;
        }

        app.insert_resource(lighting_pool)
            .insert_non_send_resource(hdr_pipeline)
            .add_systems(
                ScheduleLabel::Render,
                (
                    extract_lighting_system.in_set(RenderSet::Extract),
                    upload_frame_lighting_system.in_set(RenderSet::Upload),
                ),
            );

        if has_viewport {
            app.add_systems(
                ScheduleLabel::Render,
                render_hdr_viewport_system
                    .in_set(RenderSet::Submit)
                    .weight(500),
            );
        }

        Ok(())
    }

    fn cleanup(&self, world: &mut World) -> Result<(), AppError> {
        let hdr_pipeline = world.remove_non_send_resource::<HdrForwardPipeline>();
        let ibl_env = world.remove_non_send_resource::<OwnedIblEnvironment>();
        let lighting_pool = world.remove_resource::<FrameSceneLightingPool>();

        if let Some(engine) = world.non_send_resource_mut::<GraphicsEngine>() {
            if let Some(pipeline) = hdr_pipeline {
                let _ = pipeline.retire(engine);
            }
            if let Some(OwnedIblEnvironment(ibl)) = ibl_env {
                let _ = ibl.retire(engine);
            }
            if let Some(pool) = lighting_pool {
                let _ = pool.retire(engine);
            }
        }
        Ok(())
    }
}
