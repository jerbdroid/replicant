//! 2D rendering plugins:
//! - [`Sprite2dPlugin`]: registers [`TextureAssetLoader`], [`TextureAtlasLoader`], `Frame2dDraw`, `Frame2dStaging`,
//!   `SpriteExtractionStats`, viewport sync, parallel sprite extraction, and GPU upload.
//! - [`Render2dPlugin`]: lightweight standalone 2D `RenderGraph` viewport submitter that
//!   replaces [`ViewportRenderPlugin`](crate::plugins::ViewportRenderPlugin) for 2D games
//!   while composing cleanly with [`DebugDrawPlugin`](crate::plugins::DebugDrawPlugin) and
//!   [`TextPlugin`](crate::plugins::TextPlugin).

use cerberus::ecs::World;
use cerberus::scheduler::{NonSendMut, Res, ResMut};
use replicant_app::{App, AppError, IntoSystemConfigs, Plugin, PreUpdateSet, RenderSet, ScheduleLabel};
use replicant_assets::{AssetServer, SvgAssetLoader, TextureAssetLoader};
use replicant_gfx::{
    Frame2dDraw, FrameDebugDraw, FrameOverlay, Gi2dRenderer, Gi2dUploadParams, GraphTexture,
    GraphicsEngine, LIGHT_LAYERS_2D_FORMAT, LIGHTMAP_2D_FORMAT, Light2dRenderer,
    LightingDebugView2d, LoadOp, RenderGraph, RhiError, Sprite2dRenderer, SurfaceFrameStatus,
    Svg2dRenderer, TextureDesc, TextureDimension, TextureFormat, TextureUsage, Tilemap2dRenderer,
    ViewportSurface, VirtualCanvasTarget, coalesce_svg_batches, record_2d_lit_pass,
    record_2d_lit_pass_mrt, record_2d_pass, record_2d_unlit_pass,
    record_composite_2d_pass_with_layers, record_debug_draw_pass, record_gi_2d_history_pass,
    record_gi_2d_passes, record_light_2d_pass_with_layers, record_optics_2d_pass,
    record_overlay_pass, record_pixel_upscale_pass,
};
use replicant_platform::WindowEvent;

use crate::plugins::render::{RenderCorePlugin, ViewportScale, track_viewport_scale_system};
use crate::runtime::FrameControl;
use crate::scene::{
    AmbientLight2d, Frame2dStaging, FrameLight2dStaging, FrameSvg2dStaging, FrameTilemap2dStaging,
    Light2dExtractionStats, Lighting2dDebugState, LightingMode2d, Particle2dStats,
    ParticleEffect2dLoader, SpriteExtractionStats, SvgExtractionStats, TextureAtlasLoader,
    TilemapExtractionStats, advance_sprite_animations_system, clear_frame_2d_system,
    clear_frame_svg_2d_system, extract_lighting_2d_system, extract_particles_2d_system,
    extract_sprites_2d_system, extract_svg_occluders_2d_system, extract_svgs_2d_system,
    extract_tilemaps_2d_system, simulate_particles_2d_system, sync_camera_2d_viewport_system,
};

/// Main-thread GPU state owned by [`Sprite2dPlugin`] when a [`GraphicsEngine`] is present.
pub struct Sprite2dGpuState {
    renderer: Sprite2dRenderer,
    tilemap_renderer: Tilemap2dRenderer,
    svg_renderer: Svg2dRenderer,
    light_renderer: Light2dRenderer,
    gi_renderer: Option<Gi2dRenderer>,
}

impl Sprite2dGpuState {
    fn new(engine: &mut GraphicsEngine, target_format: TextureFormat) -> Result<Self, RhiError> {
        let renderer = Sprite2dRenderer::new(engine, target_format)?;
        let tilemap_renderer = match Tilemap2dRenderer::new(engine, target_format) {
            Ok(tm) => tm,
            Err(err) => {
                let _ = renderer.retire(engine);
                return Err(err);
            }
        };
        let svg_renderer = match Svg2dRenderer::new(engine, target_format) {
            Ok(sr) => sr,
            Err(err) => {
                let _ = tilemap_renderer.retire(engine);
                let _ = renderer.retire(engine);
                return Err(err);
            }
        };
        let light_renderer = match Light2dRenderer::new(engine, target_format) {
            Ok(lr) => lr,
            Err(err) => {
                let _ = svg_renderer.retire(engine);
                let _ = tilemap_renderer.retire(engine);
                let _ = renderer.retire(engine);
                return Err(err);
            }
        };
        let gi_renderer = match Gi2dRenderer::new(engine, target_format) {
            Ok(gr) => Some(gr),
            Err(err) => {
                log::warn!(
                    "2D GI/optics renderer unavailable ({err}); falling back to direct 2D lighting"
                );
                None
            }
        };
        Ok(Self {
            renderer,
            tilemap_renderer,
            svg_renderer,
            light_renderer,
            gi_renderer,
        })
    }

    pub fn sprite_renderer_mut(&mut self) -> &mut Sprite2dRenderer {
        &mut self.renderer
    }

    pub fn svg_renderer_mut(&mut self) -> &mut Svg2dRenderer {
        &mut self.svg_renderer
    }

    fn retire(self, engine: &mut GraphicsEngine) -> Result<(), RhiError> {
        if let Some(gi) = self.gi_renderer {
            gi.retire(engine)?;
        }
        self.light_renderer.retire(engine)?;
        self.svg_renderer.retire(engine)?;
        self.tilemap_renderer.retire(engine)?;
        self.renderer.retire(engine)
    }
}

/// Main-thread system that stamps bindless sampler indices for each extracted sprite and
/// tilemap chunk, uploads sprites, tilemaps, SVGs, and 2D lights, and emits draw packets into
/// [`Frame2dDraw`] during `RenderSet::Upload`.
pub fn upload_sprites_2d_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut gpu: NonSendMut<Sprite2dGpuState>,
    mut staging: ResMut<Frame2dStaging>,
    mut tilemap_staging: ResMut<FrameTilemap2dStaging>,
    (svg_staging, mut svg_stats): (Res<FrameSvg2dStaging>, ResMut<SvgExtractionStats>),
    (light_staging, debug_state): (Res<FrameLight2dStaging>, Res<Lighting2dDebugState>),
    (mut frame_2d, mut light_stats): (ResMut<Frame2dDraw>, ResMut<Light2dExtractionStats>),
) -> Result<(), RhiError> {
    if !staging.has_active_camera {
        return Ok(());
    }
    frame_2d.clear_color = staging.clear_color;
    frame_2d.virtual_canvas = staging.virtual_canvas.map(|vc| VirtualCanvasTarget {
        width: vc.width,
        height: vc.height,
        dst_rect: vc.dst_rect,
        filter: vc.filter,
        border_color: vc.border_color,
        pipeline: gpu.renderer.upscale_pipeline(),
        sampler: gpu.renderer.sampler_for_upscale(vc.filter),
    });

    let nearest = gpu.renderer.nearest_sampler_bindless().raw();
    let linear = gpu.renderer.linear_sampler_bindless().raw();

    let svg_has_custom_layers = svg_staging
        .instances
        .iter()
        .any(|inst| inst.light_layers != 1);

    let has_receiver_occluder_ids = !light_staging.occluders.is_empty()
        && (staging.instances.iter().any(|inst| inst.occluder_id != 0)
            || svg_staging
                .instances
                .iter()
                .any(|inst| inst.occluder_id != 0));

    let use_light_layers = light_staging.active
        && ((light_staging.ambient_light_mask & 1) == 0
            || light_staging.lights.iter().any(|l| (l.light_mask & 1) == 0)
            || staging.instances.iter().any(|inst| inst.light_layers != 1)
            || tilemap_staging.chunks.iter().any(|c| c.bindings[3] != 1)
            || svg_has_custom_layers
            || has_receiver_occluder_ids);

    if !staging.instances.is_empty()
        && (!staging.batches.is_empty() || !staging.unlit_batches.is_empty())
    {
        let staging_ref = &mut *staging;
        for (inst, meta) in staging_ref
            .instances
            .iter_mut()
            .zip(staging_ref.extracted.iter())
        {
            inst.sampler_idx = match meta.filter {
                replicant_gfx::SpriteFilter::Nearest => nearest,
                replicant_gfx::SpriteFilter::Linear => linear,
            };
        }

        gpu.renderer.upload_and_emit_split_with_mrt(
            &mut engine,
            staging_ref.view_proj,
            &staging_ref.instances,
            &staging_ref.batches,
            &staging_ref.unlit_batches,
            use_light_layers,
            &mut frame_2d,
        )?;
    }

    if !tilemap_staging.chunks.is_empty() && !tilemap_staging.batches.is_empty() {
        let tm_ref = &mut *tilemap_staging;
        for (chunk, meta) in tm_ref.chunks.iter_mut().zip(tm_ref.extracted.iter()) {
            chunk.bindings[1] = match meta.filter {
                replicant_gfx::SpriteFilter::Nearest => nearest,
                replicant_gfx::SpriteFilter::Linear => linear,
            };
        }

        gpu.tilemap_renderer.upload_and_emit_with_mrt(
            &mut engine,
            staging.view_proj,
            &tm_ref.chunks,
            &tm_ref.tile_data,
            &tm_ref.batches,
            use_light_layers,
            &mut frame_2d,
        )?;
    }

    if !svg_staging.instances.is_empty() {
        let entries: Vec<_> = svg_staging
            .extracted
            .iter()
            .map(|e| (e.asset, e.blend, e.scissor, e.unlit, e.sort_key.0))
            .collect();
        let mut lit_batches = Vec::new();
        let mut unlit_batches = Vec::new();
        coalesce_svg_batches(
            &entries,
            &gpu.svg_renderer,
            use_light_layers,
            &mut lit_batches,
            &mut unlit_batches,
        );
        svg_stats.batch_count = (lit_batches.len() + unlit_batches.len()) as u32;
        gpu.svg_renderer.upload_and_emit_split_with_mrt(
            &mut engine,
            staging.view_proj,
            &svg_staging.instances,
            &svg_staging.node_overrides,
            &lit_batches,
            &unlit_batches,
            use_light_layers,
            &mut frame_2d,
        )?;
    }

    if light_staging.active {
        let debug_view = debug_state.view;
        let mut light_data = gpu.light_renderer.upload_and_build_with_mode(
            &mut engine,
            staging.view_proj,
            light_staging.ambient_rgb,
            light_staging.exposure,
            &light_staging.lights,
            &light_staging.occluders,
            light_staging.mode.to_gpu_trace_mode(),
        )?;
        light_data.debug_view = debug_view;
        light_data.ambient_light_mask = light_staging.ambient_light_mask;
        light_data.use_light_layers = use_light_layers;
        light_stats.bvh_node_count = light_data.bvh_node_count;

        let gi_active = light_staging.mode == LightingMode2d::RayTraced
            && light_staging.ray_traced.enable_gi
            && (!light_staging.emitters.is_empty()
                || (light_staging.ray_traced.enable_multi_bounce
                    && light_staging.ray_traced.bounce_intensity > 1e-4
                    && !light_staging.lights.is_empty()
                    && !light_staging.occluders.is_empty())
                || matches!(
                    debug_view,
                    LightingDebugView2d::EmissiveMask
                        | LightingDebugView2d::Sdf2d
                        | LightingDebugView2d::GiIrradiance
                ));
        if let Some(gi_renderer) = gpu.gi_renderer.as_mut() {
            if gi_active {
                let gi_params = Gi2dUploadParams {
                    view_proj: staging.view_proj,
                    scene_dims: light_staging.scene_dims,
                    resolution_scale: light_staging.ray_traced.gi_resolution_scale,
                    cascade_count: light_staging.ray_traced.cascade_count,
                    viewport_padding_px: light_staging.ray_traced.viewport_padding_px,
                    enable_multi_bounce: light_staging.ray_traced.enable_multi_bounce,
                    bounce_intensity: light_staging.ray_traced.bounce_intensity,
                    history_epoch: debug_state.history_epoch,
                    occluder_buf: light_data.occluder_buf,
                    occluder_count: light_data.occluder_count,
                    bvh_node_buf: light_data.bvh_node_buf,
                    bvh_node_count: light_data.bvh_node_count,
                    debug_view,
                };
                match gi_renderer.upload_and_build(
                    &mut engine,
                    &gi_params,
                    &light_staging.emitters,
                ) {
                    Ok(gi_data) => frame_2d.gi_2d = Some(gi_data),
                    Err(err) => {
                        log::warn!("2D GI upload failed ({err}); skipping GI pass this frame");
                    }
                }
            }

            let optics_active = light_staging.mode == LightingMode2d::RayTraced
                && (debug_view == LightingDebugView2d::OpticsMask
                    || (light_staging.ray_traced.enable_optics
                        && !light_staging.optics.is_empty()));
            if optics_active {
                match gi_renderer.upload_optics_and_build(
                    &mut engine,
                    staging.view_proj,
                    light_staging.scene_dims,
                    frame_2d.gi_2d,
                    debug_view,
                    &light_staging.optics,
                ) {
                    Ok(optics_data) => frame_2d.optics_2d = Some(optics_data),
                    Err(err) => {
                        log::warn!(
                            "2D optics upload failed ({err}); skipping optics pass this frame"
                        );
                    }
                }
            }
        }

        frame_2d.lighting_2d = Some(light_data);
    }

    Ok(())
}

/// Records the full 2D viewport `RenderGraph` (optional 2D lighting + soft shadows,
/// optional low-resolution virtual canvas + upscale, [`FrameDebugDraw`], and [`FrameOverlay`])
/// onto `target`. Shared between swapchain presentation ([`render_2d_viewport_system`]) and
/// offscreen editor viewports.
pub fn record_2d_viewport_graph(
    graph: &mut RenderGraph,
    target: GraphTexture,
    target_format: TextureFormat,
    dimensions: (u32, u32),
    frame_2d: &Frame2dDraw,
    debug_draw: &FrameDebugDraw,
    overlay: &FrameOverlay,
) {
    let clear_color = frame_2d.clear_color;
    let (scene_dims, final_2d_target, virtual_target) = if let Some(vc) = frame_2d.virtual_canvas {
        let vtex = graph.create_transient_texture(TextureDesc {
            label: Some("virtual_canvas_2d_color".to_string()),
            width: vc.width.max(1),
            height: vc.height.max(1),
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: target_format,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
            dimension: TextureDimension::D2,
        });
        ((vc.width.max(1), vc.height.max(1)), vtex, Some((vtex, vc)))
    } else {
        (dimensions, target, None)
    };

    if let Some(light_data) = frame_2d.lighting_2d {
        let albedo = graph.create_transient_texture(TextureDesc {
            label: Some("scene_2d_albedo".to_string()),
            width: scene_dims.0.max(1),
            height: scene_dims.1.max(1),
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: target_format,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
            dimension: TextureDimension::D2,
        });
        let lightmap = graph.create_transient_texture(TextureDesc {
            label: Some("lightmap_2d".to_string()),
            width: scene_dims.0.max(1),
            height: scene_dims.1.max(1),
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: LIGHTMAP_2D_FORMAT,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
            dimension: TextureDimension::D2,
        });
        let light_layers_tex = if light_data.use_light_layers {
            let layers = graph.create_transient_texture(TextureDesc {
                label: Some("scene_2d_light_layers".to_string()),
                width: scene_dims.0.max(1),
                height: scene_dims.1.max(1),
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: LIGHT_LAYERS_2D_FORMAT,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                dimension: TextureDimension::D2,
            });
            record_2d_lit_pass_mrt(
                graph,
                albedo,
                layers,
                scene_dims,
                frame_2d,
                LoadOp::Clear(clear_color),
            );
            Some(layers)
        } else {
            record_2d_lit_pass(graph, albedo, scene_dims, frame_2d, LoadOp::Clear(clear_color));
            None
        };
        record_light_2d_pass_with_layers(graph, lightmap, light_layers_tex, scene_dims, light_data);
        let sdf_tex = if let Some(gi_data) = frame_2d.gi_2d {
            let sdf = record_gi_2d_passes(graph, lightmap, scene_dims, gi_data);
            record_gi_2d_history_pass(graph, albedo, lightmap, gi_data);
            sdf
        } else {
            None
        };
        if let Some(optics_data) = frame_2d.optics_2d {
            let lit_scene = graph.create_transient_texture(TextureDesc {
                label: Some("scene_2d_lit".to_string()),
                width: scene_dims.0.max(1),
                height: scene_dims.1.max(1),
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: target_format,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                dimension: TextureDimension::D2,
            });
            record_composite_2d_pass_with_layers(
                graph,
                albedo,
                lightmap,
                light_layers_tex,
                lit_scene,
                scene_dims,
                light_data,
            );
            record_optics_2d_pass(
                graph,
                lit_scene,
                sdf_tex,
                final_2d_target,
                scene_dims,
                optics_data,
            );
        } else {
            record_composite_2d_pass_with_layers(
                graph,
                albedo,
                lightmap,
                light_layers_tex,
                final_2d_target,
                scene_dims,
                light_data,
            );
        }
        record_2d_unlit_pass(graph, final_2d_target, scene_dims, frame_2d);
    } else {
        record_2d_pass(
            graph,
            final_2d_target,
            scene_dims,
            frame_2d,
            LoadOp::Clear(clear_color),
        );
    }

    if let Some((vtex, vc)) = virtual_target {
        record_pixel_upscale_pass(graph, vtex, target, dimensions, vc);
    }

    record_debug_draw_pass(graph, target, None, dimensions, debug_draw);
    record_overlay_pass(graph, target, dimensions, overlay);
}

/// Main-thread standalone 2D viewport submitter that renders [`Frame2dDraw`] (optionally with
/// 2D lighting + soft shadows and/or a transient low-resolution virtual canvas + upscale pass),
/// [`FrameDebugDraw`], and [`FrameOverlay`] onto the primary [`ViewportSurface`].
pub fn render_2d_viewport_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut viewport: NonSendMut<ViewportSurface>,
    frame_2d: Res<Frame2dDraw>,
    debug_draw: Res<FrameDebugDraw>,
    overlay: Res<FrameOverlay>,
    mut frame: ResMut<FrameControl>,
) -> Result<(), RhiError> {
    if !frame.should_continue() {
        return Ok(());
    }
    let target_format = viewport.format();
    let status = engine.render_to_viewport(&mut viewport, |graph, backbuffer, dimensions| {
        record_2d_viewport_graph(
            graph,
            backbuffer,
            target_format,
            dimensions,
            &frame_2d,
            &debug_draw,
            &overlay,
        );
    })?;
    frame.last_frame_status = Some(status);
    if let SurfaceFrameStatus::Presented { frame_number } = status {
        frame.frame_number = frame_number;
        frame.presented_frames += 1;
    }
    Ok(())
}

/// Core 2D sprite extraction, atlas loading, and GPU upload plugin.
///
/// Works in headless CPU tests (without `GraphicsEngine`), headless GPU tests, and
/// full windowed apps paired with [`Render2dPlugin`].
#[derive(Debug, Clone)]
pub struct Sprite2dPlugin {
    /// Target color format used when running headless with a GPU but no [`ViewportSurface`].
    pub headless_target_format: TextureFormat,
}

impl Default for Sprite2dPlugin {
    fn default() -> Self {
        Self {
            headless_target_format: TextureFormat::Rgba8Unorm,
        }
    }
}

impl Plugin for Sprite2dPlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<crate::scene::SceneManager>() {
            app.init_resource::<crate::scene::SceneManager>();
        }
        if !app.world().contains_resource::<ViewportScale>() {
            app.init_resource::<ViewportScale>();
        }
        if !app.world().contains_resource::<Frame2dDraw>() {
            app.init_resource::<Frame2dDraw>();
        }
        if !app.world().contains_resource::<Frame2dStaging>() {
            app.init_resource::<Frame2dStaging>();
        }
        if !app.world().contains_resource::<FrameTilemap2dStaging>() {
            app.init_resource::<FrameTilemap2dStaging>();
        }
        if !app.world().contains_resource::<FrameSvg2dStaging>() {
            app.init_resource::<FrameSvg2dStaging>();
        }
        if !app.world().contains_resource::<SvgExtractionStats>() {
            app.init_resource::<SvgExtractionStats>();
        }
        if !app.world().contains_resource::<AmbientLight2d>() {
            app.init_resource::<AmbientLight2d>();
        }
        if !app.world().contains_resource::<FrameLight2dStaging>() {
            app.init_resource::<FrameLight2dStaging>();
        }
        if !app.world().contains_resource::<SpriteExtractionStats>() {
            app.init_resource::<SpriteExtractionStats>();
        }
        if !app.world().contains_resource::<TilemapExtractionStats>() {
            app.init_resource::<TilemapExtractionStats>();
        }
        if !app.world().contains_resource::<Light2dExtractionStats>() {
            app.init_resource::<Light2dExtractionStats>();
        }
        if !app.world().contains_resource::<Lighting2dDebugState>() {
            app.init_resource::<Lighting2dDebugState>();
        }
        if !app.world().contains_resource::<Particle2dStats>() {
            app.init_resource::<Particle2dStats>();
        }
        if let Some(server) = app.world_mut().resource_mut::<AssetServer>() {
            server.register_loader(TextureAssetLoader::default());
            server.register_loader(TextureAtlasLoader);
            server.register_loader(ParticleEffect2dLoader);
            server.register_loader(SvgAssetLoader::default());
        }
        if !app.is_plugin_added::<crate::scene::SvgAnim2dPlugin>() {
            app.add_plugins(crate::scene::SvgAnim2dPlugin);
        }
    }

    fn finish(&self, app: &mut App) -> Result<(), AppError> {
        if !app.is_plugin_added::<RenderCorePlugin>()
            && app
                .world()
                .contains_resource::<cerberus::events::Events<WindowEvent>>()
        {
            app.add_systems(
                ScheduleLabel::PreUpdate,
                (track_viewport_scale_system, sync_camera_2d_viewport_system)
                    .chain()
                    .in_set(PreUpdateSet::WindowEvents),
            );
        } else {
            app.add_systems(
                ScheduleLabel::PreUpdate,
                sync_camera_2d_viewport_system.after(PreUpdateSet::WindowEvents),
            );
        }

        let surface_info = app
            .world()
            .non_send_resource::<ViewportSurface>()
            .map(|vp| (vp.format(), vp.dimensions()));

        if let Some((_, dims)) = surface_info
            && let Some(scale) = app.world_mut().resource_mut::<ViewportScale>()
            && dims.0 > 0
            && dims.1 > 0
        {
            scale.viewport_physical = dims;
        }

        app.add_systems(
            ScheduleLabel::Update,
            (
                advance_sprite_animations_system,
                simulate_particles_2d_system,
            ),
        );

        app.add_systems(
            ScheduleLabel::Render,
            (
                (clear_frame_2d_system, clear_frame_svg_2d_system).in_set(RenderSet::Clear),
                (
                    extract_tilemaps_2d_system,
                    extract_particles_2d_system,
                    extract_sprites_2d_system,
                )
                    .chain()
                    .in_set(RenderSet::Extract),
                extract_svgs_2d_system.in_set(RenderSet::Extract),
                (extract_lighting_2d_system, extract_svg_occluders_2d_system)
                    .chain()
                    .in_set(RenderSet::Extract),
            ),
        );

        let has_engine = app
            .world()
            .non_send_resource::<GraphicsEngine>()
            .is_some();

        if has_engine {
            let target_format = surface_info
                .map(|(fmt, _)| fmt)
                .unwrap_or(self.headless_target_format);

            let gpu_state = {
                let engine = app
                    .world_mut()
                    .non_send_resource_mut::<GraphicsEngine>()
                    .expect("checked above");
                Sprite2dGpuState::new(engine, target_format)
                    .map_err(|e| AppError::custom(e.to_string()))?
            };

            app.insert_non_send_resource(gpu_state).add_systems(
                ScheduleLabel::Render,
                upload_sprites_2d_system.in_set(RenderSet::Upload),
            );
        }

        Ok(())
    }

    fn cleanup(&self, world: &mut World) -> Result<(), AppError> {
        let gpu = world.remove_non_send_resource::<Sprite2dGpuState>();
        if let (Some(state), Some(engine)) =
            (gpu, world.non_send_resource_mut::<GraphicsEngine>())
        {
            let _ = state.retire(engine);
        }
        Ok(())
    }
}

/// Standalone 2D viewport submitter plugin.
///
/// Swap in for [`ViewportRenderPlugin`](crate::plugins::ViewportRenderPlugin) when building
/// a 2D game:
/// ```ignore
/// App::new().add_plugins(
///     DefaultPlugins
///         .disable::<ViewportRenderPlugin>()
///         .add(Sprite2dPlugin::default())
///         .add(Render2dPlugin::default()),
/// )
/// ```
#[derive(Debug, Clone, Default)]
pub struct Render2dPlugin;

impl Plugin for Render2dPlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<Frame2dDraw>() {
            app.init_resource::<Frame2dDraw>();
        }
        if !app.world().contains_resource::<FrameDebugDraw>() {
            app.init_resource::<FrameDebugDraw>();
        }
        if !app.world().contains_resource::<FrameOverlay>() {
            app.init_resource::<FrameOverlay>();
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
                render_2d_viewport_system
                    .in_set(RenderSet::Submit)
                    .weight(500),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use glam::Vec2;
    use replicant_app::{App, PluginGroup, ScheduleLabel};
    use replicant_gfx::{Color, GraphicsConfig, GraphicsEngine};

    use super::*;
    use crate::plugins::{
        DefaultPlugins, GraphicsPlugin, TaskPoolPlugin, ViewportRenderPlugin, WindowPlugin,
    };
    use crate::scene::{Camera2d, SortOrder2d, SortingLayer, Sprite, Transform, spawn_spatial};

    #[test]
    fn sprite_2d_plugin_boots_extracts_uploads_and_retires_cleanly_on_headless_gpu() {
        if GraphicsEngine::new(GraphicsConfig {
            application_name: "probe".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        })
        .is_err()
        {
            return;
        }

        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(WindowPlugin::disabled())
                .set(GraphicsPlugin::headless(GraphicsConfig {
                    application_name: "replicant_sprite_2d_plugin_test".to_string(),
                    enable_validation: false,
                    ..GraphicsConfig::default()
                }))
                .disable::<ViewportRenderPlugin>()
                .add(Sprite2dPlugin::default())
                .add(Render2dPlugin),
        );

        app.add_systems(ScheduleLabel::Startup, |world: &mut World| {
            let cam = spawn_spatial(world, Transform::IDENTITY);
            world
                .add_component(cam, Camera2d::pixel_perfect(16.0, 2.0))
                .unwrap();

            let s = spawn_spatial(world, Transform::from_xyz(0.0, 0.0, 0.0));
            world
                .add_component(s, Sprite::solid(Vec2::new(2.0, 2.0), Color::GREEN))
                .unwrap();
            world
                .add_component(s, SortOrder2d::y_sorted(SortingLayer::ENTITIES, 0))
                .unwrap();
        });

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();
        built.update_with_delta(Duration::from_millis(16)).unwrap();

        let frame_2d = built.world().resource::<Frame2dDraw>().unwrap();
        assert_eq!(frame_2d.len(), 1);
        let stats = *built.world().resource::<SpriteExtractionStats>().unwrap();
        assert_eq!(stats.submitted_sprites, 1);
        assert_eq!(stats.batch_count, 1);

        built.update_with_delta(Duration::from_millis(16)).unwrap();
        built.shutdown().unwrap();
    }

    #[test]
    fn sprite_2d_plugin_registers_texture_asset_loader_and_renders_png_sprite() {
        use std::sync::Arc;
        use replicant_assets::TextureAsset;
        use replicant_io::{FileSystem, MemoryBackend, StorageDomain};
        use crate::plugins::AssetPlugin;

        if GraphicsEngine::new(GraphicsConfig {
            application_name: "probe".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        })
        .is_err()
        {
            return;
        }

        // Valid 1x1 red RGBA PNG.
        const PNG_1X1: &[u8] = &[
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
            0x00, 0x1F, 0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x44, 0x41, 0x54, 0x78,
            0x9C, 0x63, 0xF8, 0xCF, 0xC0, 0xF0, 0x1F, 0x00, 0x05, 0x00, 0x01, 0xFF, 0x89, 0x99,
            0x3D, 0x1D, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];

        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(AssetPlugin::inline())
                .set(WindowPlugin::disabled())
                .set(GraphicsPlugin::headless(GraphicsConfig {
                    application_name: "replicant_sprite_2d_texture_loader_test".to_string(),
                    enable_validation: false,
                    ..GraphicsConfig::default()
                }))
                .disable::<ViewportRenderPlugin>()
                .add(Sprite2dPlugin::default())
                .add(Render2dPlugin),
        );

        let mut built = app.build().unwrap();
        let backend = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("knight.png", PNG_1X1.to_vec())
                .unwrap(),
        );
        built
            .world()
            .resource::<FileSystem>()
            .unwrap()
            .mount(StorageDomain::Assets, 0, backend);

        let tex_handle = built
            .world()
            .resource::<AssetServer>()
            .unwrap()
            .load_str::<TextureAsset>("knight.png")
            .unwrap();

        let cam = spawn_spatial(built.world_mut(), Transform::IDENTITY);
        built
            .world_mut()
            .add_component(cam, Camera2d::pixel_perfect(16.0, 2.0))
            .unwrap();

        let sprite_entity = spawn_spatial(built.world_mut(), Transform::IDENTITY);
        built
            .world_mut()
            .add_component(sprite_entity, Sprite::from_texture(tex_handle.clone()))
            .unwrap();
        built
            .world_mut()
            .add_component(sprite_entity, SortOrder2d::y_sorted(SortingLayer::ENTITIES, 0))
            .unwrap();

        built.run_startup().unwrap();

        let mut loaded = false;
        for _ in 0..20 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
            if built
                .world()
                .resource::<AssetServer>()
                .unwrap()
                .get(tex_handle.id())
                .is_some()
            {
                loaded = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(loaded, "TextureAsset should load via Sprite2dPlugin's TextureAssetLoader");

        // One more frame after upload so extraction observes the loaded texture.
        built.update_with_delta(Duration::from_millis(16)).unwrap();

        let frame_2d = built.world().resource::<Frame2dDraw>().unwrap();
        assert_eq!(frame_2d.len(), 1);
        let stats = *built.world().resource::<SpriteExtractionStats>().unwrap();
        assert_eq!(stats.submitted_sprites, 1);
        assert_eq!(stats.batch_count, 1);

        built.shutdown().unwrap();
    }

    #[test]
    fn svg_2d_loads_renders_multi_camera_consistent_size_animates_outside_bounds_and_serializes() {
        use std::sync::Arc;
        use std::time::Duration;

        use glam::{Affine2, Vec2};
        use replicant_assets::{AssetServer, SvgAsset};
        use replicant_gfx::GraphicsConfig;
        use replicant_io::{FileSystem, MemoryBackend, StorageDomain};

        use crate::plugins::{
            AssetPlugin, DefaultPlugins, GraphicsPlugin, TaskPoolPlugin, ViewportRenderPlugin,
            WindowPlugin,
        };
        use crate::scene::{
            Camera2d, EntityMap, SceneTypeRegistry, SerializeContext, SortOrder2d, SortingLayer,
            Svg2d, SvgExtractionStats, SvgNodeOverride, SvgNodeOverrides, Transform,
            compute_svg_to_world_affine, register_builtin_scene_types, spawn_spatial,
        };

        const SVG_DOC: &str = r##"
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
                <g id="arm">
                    <circle id="hand" cx="50" cy="50" r="20" fill="#00ff88"/>
                </g>
            </svg>
        "##;

        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(AssetPlugin::inline())
                .set(WindowPlugin::disabled())
                .set(GraphicsPlugin::headless(GraphicsConfig {
                    application_name: "replicant_svg_2d_phase3_test".to_string(),
                    enable_validation: false,
                    ..GraphicsConfig::default()
                }))
                .disable::<ViewportRenderPlugin>()
                .add(Sprite2dPlugin::default())
                .add(Render2dPlugin),
        );

        let mut built = app.build().unwrap();
        let backend = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("hero.svg", SVG_DOC.as_bytes().to_vec())
                .unwrap(),
        );
        built
            .world()
            .resource::<FileSystem>()
            .unwrap()
            .mount(StorageDomain::Assets, 0, backend);

        let svg_handle = built
            .world()
            .resource::<AssetServer>()
            .unwrap()
            .load_str::<SvgAsset>("hero.svg")
            .unwrap();

        // Camera viewing x in [-10, 10], y in [-5, 5].
        let cam = spawn_spatial(built.world_mut(), Transform::IDENTITY);
        built
            .world_mut()
            .add_component(cam, Camera2d::fixed_height(10.0).with_viewport(1000, 500))
            .unwrap();

        // Place entity at x = -12 (static bounds x in [-12.5, -11.5] are OFF-SCREEN!),
        // then animate `<g id="arm">` by +600 SVG units (+6.0 world units at 0.01 scale -> x = -6.0, ON-SCREEN!).
        let svg_entity = spawn_spatial(built.world_mut(), Transform::from_xyz(-12.0, 0.0, 0.0));
        built
            .world_mut()
            .add_component(
                svg_entity,
                Svg2d::from_handle(svg_handle.clone()).with_units_per_svg_unit(0.01),
            )
            .unwrap();
        built
            .world_mut()
            .add_component(svg_entity, SortOrder2d::new(SortingLayer::ENTITIES, 0))
            .unwrap();

        built.run_startup().unwrap();

        let mut loaded = false;
        for _ in 0..20 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
            if built
                .world()
                .resource::<AssetServer>()
                .unwrap()
                .get(svg_handle.id())
                .is_some()
            {
                loaded = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(loaded, "SvgAsset should load via Sprite2dPlugin's SvgAssetLoader");

        // 1. Verify camera-independent world sizing: identical affine regardless of camera PPU.
        {
            let asset = built
                .world()
                .resource::<AssetServer>()
                .unwrap()
                .get(svg_handle.id())
                .unwrap();
            let svg_comp = built.world().get::<Svg2d>(svg_entity).unwrap();
            let (aff_a, _) = compute_svg_to_world_affine(svg_comp, asset, glam::Mat4::IDENTITY);
            let (aff_b, _) = compute_svg_to_world_affine(svg_comp, asset, glam::Mat4::IDENTITY);
            assert_eq!(aff_a, aff_b);
            // 100 SVG units * 0.01 = 1.0 world unit wide.
            assert!((aff_a.matrix2.x_axis.x - 0.01).abs() < 1e-6);
            assert!((aff_a.matrix2.y_axis.y - (-0.01)).abs() < 1e-6);
        }

        // 2. Without animation override, entity at x = -12 is frustum-culled!
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        let stats_culled = *built.world().resource::<SvgExtractionStats>().unwrap();
        assert_eq!(stats_culled.tested_svgs, 1);
        assert_eq!(stats_culled.culled_svgs, 1);
        assert_eq!(stats_culled.submitted_svgs, 0);

        // 3. Attach hierarchical `<g id="arm">` override translating +600 SVG units (+6 world units):
        //    conservative animated bounds now intersect the camera frustum -> NOT culled!
        let mut overrides = SvgNodeOverrides::new();
        {
            let asset = built
                .world()
                .resource::<AssetServer>()
                .unwrap()
                .get(svg_handle.id())
                .unwrap();
            assert!(overrides.set_by_id(
                asset,
                "arm",
                SvgNodeOverride::new(0)
                    .with_transform(Affine2::from_translation(Vec2::new(600.0, 0.0))),
            ));
        }
        built.world_mut().add_component(svg_entity, overrides).unwrap();

        built.update_with_delta(Duration::from_millis(16)).unwrap();
        let stats_anim = *built.world().resource::<SvgExtractionStats>().unwrap();
        assert_eq!(stats_anim.tested_svgs, 1);
        assert_eq!(stats_anim.culled_svgs, 0);
        assert_eq!(stats_anim.submitted_svgs, 1);
        assert_eq!(stats_anim.animated_svgs, 1);
        assert_eq!(stats_anim.batch_count, 1);

        let frame_stats = built.world().resource::<Frame2dDraw>().unwrap().stats();
        assert_eq!(frame_stats.svg_packets, 1);
        assert_eq!(frame_stats.svg_instances, 1);
        assert!(frame_stats.svg_vertices > 0);

        // 4. Verify SceneTypeRegistry serialization round-trip for Svg2d.
        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();
        let entity_map = EntityMap::new();
        let ctx = SerializeContext::new(&entity_map);
        let serialized = reg.serialize_entity(built.world(), svg_entity, &ctx).unwrap();
        assert!(serialized.contains_key(crate::scene::TYPE_NAME_SVG_2D));

        built.shutdown().unwrap();
    }

    #[test]
    fn svg_phase5_occluder_extraction_populates_light_staging() {
        use std::sync::Arc;
        use std::time::Duration;

        use replicant_assets::{AssetServer, SvgAsset};
        use replicant_gfx::GraphicsConfig;
        use replicant_io::{FileSystem, MemoryBackend, StorageDomain};

        use crate::plugins::{
            AssetPlugin, DefaultPlugins, GraphicsPlugin, TaskPoolPlugin, ViewportRenderPlugin,
            WindowPlugin,
        };
        use crate::scene::{
            AmbientLight2d, Camera2d, FrameLight2dStaging, LightOccluder2d, PointLight2d, Sprite,
            Transform, spawn_spatial,
        };

        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(AssetPlugin::inline())
                .set(WindowPlugin::disabled())
                .set(GraphicsPlugin::headless(GraphicsConfig {
                    application_name: "replicant_svg_2d_phase5_occluder_test".to_string(),
                    enable_validation: false,
                    ..GraphicsConfig::default()
                }))
                .disable::<ViewportRenderPlugin>()
                .add(Sprite2dPlugin::default())
                .add(Render2dPlugin),
        );
        let mut built = app.build().unwrap();

        let svg_bytes = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
            <rect x="20" y="20" width="60" height="60" fill="#ffffff"/>
        </svg>"##;
        let backend = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("box.svg", svg_bytes.to_vec())
                .unwrap(),
        );
        built
            .world()
            .resource::<FileSystem>()
            .unwrap()
            .mount(StorageDomain::Assets, 0, backend);

        let svg_handle = built
            .world()
            .resource::<AssetServer>()
            .unwrap()
            .load_str::<SvgAsset>("box.svg")
            .unwrap();

        built
            .world_mut()
            .insert_resource(AmbientLight2d::new([0.1, 0.1, 0.1], 1.0));

        let cam = spawn_spatial(built.world_mut(), Transform::IDENTITY);
        built
            .world_mut()
            .add_component(cam, Camera2d::fixed_height(10.0).with_viewport(800, 600))
            .unwrap();

        let light = spawn_spatial(built.world_mut(), Transform::from_xyz(0.0, 0.0, 0.0));
        built
            .world_mut()
            .add_component(
                light,
                PointLight2d::new([1.0, 1.0, 1.0], 1.0, 8.0).with_shadows(true, 0.1),
            )
            .unwrap();

        let occ_entity = spawn_spatial(built.world_mut(), Transform::from_xyz(1.0, 0.0, 0.0));
        built
            .world_mut()
            .add_component(occ_entity, Sprite::from_svg(svg_handle.clone()))
            .unwrap();
        built
            .world_mut()
            .add_component(occ_entity, LightOccluder2d::default().with_match_sprite(true))
            .unwrap();

        built.run_startup().unwrap();

        let mut loaded = false;
        for _ in 0..20 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
            if built
                .world()
                .resource::<AssetServer>()
                .unwrap()
                .get(svg_handle.id())
                .is_some()
            {
                loaded = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(loaded, "box.svg should load");

        built.update_with_delta(Duration::from_millis(16)).unwrap();
        let light_staging = built.world().resource::<FrameLight2dStaging>().unwrap();
        assert!(light_staging.active);
        assert_eq!(
            light_staging.occluders.len(),
            4,
            "SVG rectangle with LightOccluder2d::matching_sprite() should emit 4 vector occluder segments"
        );

        built.shutdown().unwrap();
    }

    #[test]
    fn svg_sprite_collider_2d_respects_svg_bounds_and_fit_modes() {
        use crate::collision::{Collider2d, CollisionBridge2d, CollisionPlugin, SpriteColliderFit};
        use crate::plugins::{
            AssetPlugin, DefaultPlugins, GraphicsPlugin, TaskPoolPlugin, ViewportRenderPlugin,
            WindowPlugin,
        };
        use crate::scene::{Sprite, SvgAspectMode, SvgBoundsMode};
        use replicant_assets::{AssetServer, SvgAsset};
        use replicant_collision::{QueryFilter, Ray2d, Shape2d};
        use replicant_io::{FileSystem, MemoryBackend, StorageDomain};
        use std::sync::Arc;
        use std::time::Duration;

        // Tall narrow diamond inside a square 100x100 viewBox:
        // Content bounds = x in [30..70] (w=40), y in [10..90] (h=80).
        let diamond_svg = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
            <polygon points="50,10 70,50 50,90 30,50" fill="white"/>
        </svg>"#;

        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(AssetPlugin::inline())
                .set(WindowPlugin::disabled())
                .set(GraphicsPlugin::headless(GraphicsConfig {
                    application_name: "replicant_svg_2d_collider_test".to_string(),
                    enable_validation: false,
                    ..GraphicsConfig::default()
                }))
                .disable::<ViewportRenderPlugin>()
                .add(Sprite2dPlugin::default())
                .add(Render2dPlugin)
                .add(CollisionPlugin),
        );

        let mut built = app.build().unwrap();
        let backend = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("diamond.svg", diamond_svg.to_vec())
                .unwrap(),
        );
        built
            .world()
            .resource::<FileSystem>()
            .unwrap()
            .mount(StorageDomain::Assets, 0, backend);

        let svg_handle = built
            .world()
            .resource::<AssetServer>()
            .unwrap()
            .load_str::<SvgAsset>("diamond.svg")
            .unwrap();

        // Box size 2.0x2.0 with Bounds=Content & Aspect=Preserve:
        // Content is 40x80 (1:2 aspect), so Preserve fits it to 1.0x2.0!
        let mut spr = Sprite::from_svg(svg_handle.clone());
        spr.custom_size = Some(Vec2::new(2.0, 2.0));
        spr.svg_aspect_mode = SvgAspectMode::Preserve;
        spr.svg_bounds_mode = SvgBoundsMode::Content;

        let entity = spawn_spatial(built.world_mut(), Transform::IDENTITY);
        built.world_mut().add_component(entity, spr).unwrap();
        built
            .world_mut()
            .add_component(
                entity,
                Collider2d::new(Shape2d::box_half_extents(Vec2::splat(0.5)))
                    .with_match_sprite(true)
                    .with_match_sprite_fit(SpriteColliderFit::Box),
            )
            .unwrap();

        built.run_startup().unwrap();
        let mut loaded = false;
        for _ in 0..20 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
            if built
                .world()
                .resource::<AssetServer>()
                .unwrap()
                .get(svg_handle.id())
                .is_some()
            {
                loaded = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(loaded, "diamond.svg should load");

        // 1. Box mode should fit 1.0 x 2.0 (half extents 0.5 x 1.0), NOT raw 2.0 x 2.0!
        built.update_with_delta(Duration::from_millis(20)).unwrap();
        {
            let bridge = built.world().resource::<CollisionBridge2d>().unwrap();
            let handle = bridge.primary_handle(entity).unwrap();
            let rec = bridge.world.get(handle).unwrap();
            let shape = bridge.world.shapes().get(rec.shape_id).unwrap();
            match shape {
                Shape2d::Box { half_extents } => {
                    assert!(
                        (half_extents.x - 0.5).abs() < 1e-3 && (half_extents.y - 1.0).abs() < 1e-3,
                        "expected Preserve+Content fitted box half_extents (0.5, 1.0), got {half_extents:?}"
                    );
                }
                other => panic!("expected Box shape, got {other:?}"),
            }
        }

        // 2. Switch to Capsule mode -> vertical capsule with radius 0.5, half_height 0.5.
        built
            .world_mut()
            .get_mut::<Collider2d>(entity)
            .unwrap()
            .match_sprite_fit = SpriteColliderFit::Capsule;
        built.update_with_delta(Duration::from_millis(20)).unwrap();
        {
            let bridge = built.world().resource::<CollisionBridge2d>().unwrap();
            let handle = bridge.primary_handle(entity).unwrap();
            let rec = bridge.world.get(handle).unwrap();
            let shape = bridge.world.shapes().get(rec.shape_id).unwrap();
            match shape {
                Shape2d::Capsule(cap) => {
                    assert!((cap.radius - 0.5).abs() < 1e-3);
                    assert!((cap.half_height - 0.5).abs() < 1e-3);
                }
                other => panic!("expected Capsule shape, got {other:?}"),
            }
        }

        // 3. Switch to ConvexHull mode -> 4-vertex diamond ConvexPolygon; raycast at corner misses!
        built
            .world_mut()
            .get_mut::<Collider2d>(entity)
            .unwrap()
            .match_sprite_fit = SpriteColliderFit::ConvexHull;
        built.update_with_delta(Duration::from_millis(20)).unwrap();
        {
            let bridge = built.world().resource::<CollisionBridge2d>().unwrap();
            let handle = bridge.primary_handle(entity).unwrap();
            let rec = bridge.world.get(handle).unwrap();
            let shape = bridge.world.shapes().get(rec.shape_id).unwrap();
            match shape {
                Shape2d::ConvexPolygon(poly) => {
                    assert_eq!(poly.vertices().len(), 4, "diamond hull should have 4 verts");
                }
                other => panic!("expected ConvexPolygon shape, got {other:?}"),
            }
            // Ray through center hits the diamond.
            let hit_center = bridge.world.raycast(
                Ray2d::new(Vec2::new(-2.0, 0.0), Vec2::X).unwrap(),
                5.0,
                QueryFilter::ALL,
            );
            assert!(hit_center.is_some(), "ray through diamond center should hit");
            // Ray grazing the top-left AABB corner (y = 0.9) misses the tapered diamond!
            let hit_corner = bridge.world.raycast(
                Ray2d::new(Vec2::new(-2.0, 0.9), Vec2::X).unwrap(),
                1.6,
                QueryFilter::ALL,
            );
            assert!(
                hit_corner.is_none(),
                "ray grazing outside tapered diamond corner should miss"
            );
        }

        built.shutdown().unwrap();
    }
}
