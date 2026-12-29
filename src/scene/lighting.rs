//! ECS light components, scene environment settings, and split-thread lighting extraction/upload.
//!
//! - [`DirectionalLight`], [`PointLight`], [`SpotLight`]: ECS light components paired with
//!   [`super::Transform`] / [`GlobalTransform`] (light direction follows `GlobalTransform::forward()`,
//!   matching glTF `KHR_lights_punctual` `-Z` local forward).
//! - [`SceneEnvironment`] & [`SkyboxMode`]: scene-wide ambient, exposure, skybox, and IBL bindings.
//! - [`FrameLightingStaging`] & [`LightingExtractionStats`]: per-frame CPU staging and telemetry.
//! - [`extract_lighting_system`] (worker-eligible) & [`upload_frame_lighting_system`] (main thread):
//!   frustum-cull punctual lights, build [`SceneLightingUniforms`], and upload into
//!   [`FrameSceneLightingPool`].

use cerberus::ecs::QueryView;
use cerberus::scheduler::{NonSendMut, Res, ResMut};
use glam::{Mat4, Vec3};
use replicant_gfx::{
    BindlessCubemapIndex, BindlessSamplerIndex, BindlessStorageBufferIndex, BindlessTextureIndex,
    ClusterCullInputs, FrameSceneLightingPool, Frustum, GpuPunctualLight, GraphicsEngine,
    IblEnvironment, RhiError, SHADOW_VIEW_ID, SceneLightingUniforms, SkyboxInputs, ViewId,
};
use serde::{Deserialize, Serialize};

use super::camera::Camera;
use super::manager::{
    EditorVisibilityFilter, LayerMask, OptRes, SceneId, SceneManager, SceneMember,
    camera_is_visible, entity_visible_to_view,
};
use super::transform::GlobalTransform;

/// World-space directional light ECS component (e.g., sun or moon).
///
/// The light shines along [`GlobalTransform::forward()`] (so the vector *toward* the light
/// evaluated by PBR shaders is `-GlobalTransform::forward()`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DirectionalLight {
    /// Linear RGB light color.
    pub color: [f32; 3],
    /// Illuminance / intensity multiplier.
    pub illuminance: f32,
    /// Whether this directional light drives the directional shadow map.
    pub casts_shadows: bool,
    /// Slope-scaled shadow depth bias.
    pub shadow_bias: f32,
    /// Shadow darkness strength in `[0.0, 1.0]`.
    pub shadow_strength: f32,
    /// Half-extent / distance hint for directional shadow frustum fitting.
    pub shadow_distance: f32,
    pub enabled: bool,
}

impl Default for DirectionalLight {
    fn default() -> Self {
        Self {
            color: [1.0, 0.98, 0.95],
            illuminance: 3.0,
            casts_shadows: true,
            shadow_bias: 0.0025,
            shadow_strength: 1.0,
            shadow_distance: 25.0,
            enabled: true,
        }
    }
}

impl DirectionalLight {
    #[must_use]
    pub const fn new(color: [f32; 3], illuminance: f32) -> Self {
        Self {
            color,
            illuminance,
            casts_shadows: true,
            shadow_bias: 0.0025,
            shadow_strength: 1.0,
            shadow_distance: 25.0,
            enabled: true,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_shadows(mut self, enabled: bool) -> Self {
        self.casts_shadows = enabled;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_shadow_params(mut self, bias: f32, strength: f32, distance: f32) -> Self {
        self.shadow_bias = bias;
        self.shadow_strength = strength;
        self.shadow_distance = distance;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }
}

/// Omnidirectional point light ECS component positioned by [`GlobalTransform::translation()`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PointLight {
    /// Linear RGB light color.
    pub color: [f32; 3],
    /// Luminous intensity / radiant power multiplier.
    pub intensity: f32,
    /// Smoothly windowed cutoff radius in world units (> 0).
    pub range: f32,
    /// Optional soft specular sphere radius in world units (`0.0` = punctual).
    pub radius: f32,
    pub enabled: bool,
}

impl Default for PointLight {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0],
            intensity: 10.0,
            range: 15.0,
            radius: 0.0,
            enabled: true,
        }
    }
}

impl PointLight {
    #[must_use]
    pub const fn new(color: [f32; 3], intensity: f32, range: f32) -> Self {
        Self {
            color,
            intensity,
            range,
            radius: 0.0,
            enabled: true,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_radius(mut self, radius: f32) -> Self {
        self.radius = radius;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }
}

/// Cone-shaped spot light ECS component positioned by [`GlobalTransform::translation()`] and
/// aimed along [`GlobalTransform::forward()`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpotLight {
    /// Linear RGB light color.
    pub color: [f32; 3],
    /// Luminous intensity multiplier.
    pub intensity: f32,
    /// Smoothly windowed cutoff range in world units (> 0).
    pub range: f32,
    /// Inner full-intensity cone half-angle in radians.
    pub inner_cone_angle: f32,
    /// Outer zero-intensity cone half-angle in radians (`>= inner_cone_angle`).
    pub outer_cone_angle: f32,
    pub enabled: bool,
}

impl Default for SpotLight {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0],
            intensity: 20.0,
            range: 20.0,
            inner_cone_angle: 15.0_f32.to_radians(),
            outer_cone_angle: 35.0_f32.to_radians(),
            enabled: true,
        }
    }
}

impl SpotLight {
    #[must_use]
    pub const fn new(
        color: [f32; 3],
        intensity: f32,
        range: f32,
        inner_cone_angle: f32,
        outer_cone_angle: f32,
    ) -> Self {
        Self {
            color,
            intensity,
            range,
            inner_cone_angle,
            outer_cone_angle,
            enabled: true,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }
}

/// Skybox rendering mode configured in [`SceneEnvironment`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SkyboxMode {
    /// No skybox pass; viewport clears to `Camera::clear_color`.
    None,
    /// Procedural sky gradient (zenith / horizon / ground + optional sun disk).
    ProceduralSky {
        zenith_color: [f32; 3],
        horizon_color: [f32; 3],
        ground_color: [f32; 3],
        sun_disk_size: f32,
        sun_disk_intensity: f32,
    },
    /// Native bindless HDR environment cubemap (`g_cubemaps[cubemap]`).
    EnvironmentCubemap {
        cubemap: BindlessCubemapIndex,
        rotation_y: f32,
    },
}

impl Default for SkyboxMode {
    fn default() -> Self {
        Self::ProceduralSky {
            zenith_color: [0.12, 0.28, 0.65],
            horizon_color: [0.55, 0.72, 0.90],
            ground_color: [0.14, 0.13, 0.12],
            sun_disk_size: 0.015,
            sun_disk_intensity: 12.0,
        }
    }
}

/// Scene-wide ambient, exposure, skybox, and IBL environment settings stored as a `World` resource.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneEnvironment {
    pub skybox: SkyboxMode,
    pub skybox_intensity: f32,
    pub exposure: f32,
    /// Fallback hemisphere ambient sky color (used when IBL cubemaps are unbound).
    pub ambient_sky_color: [f32; 3],
    /// Fallback hemisphere ambient ground color.
    pub ambient_ground_color: [f32; 3],
    pub ambient_intensity: f32,
    /// Bindless IBL diffuse irradiance cubemap (`INVALID` falls back to hemisphere ambient).
    pub ibl_irradiance_cubemap: BindlessCubemapIndex,
    /// Bindless IBL prefiltered specular radiance cubemap.
    pub ibl_prefiltered_cubemap: BindlessCubemapIndex,
    /// Bindless 2D split-sum BRDF integration LUT texture.
    pub ibl_brdf_lut_texture: BindlessTextureIndex,
    /// Bindless sampler used for IBL cubemap & LUT sampling.
    pub ibl_sampler: BindlessSamplerIndex,
    pub ibl_diffuse_intensity: f32,
    pub ibl_specular_intensity: f32,
    pub ibl_prefiltered_mip_count: u32,
    pub env_rotation_y: f32,
}

impl Default for SceneEnvironment {
    fn default() -> Self {
        Self {
            skybox: SkyboxMode::default(),
            skybox_intensity: 1.0,
            exposure: 1.0,
            ambient_sky_color: [0.22, 0.25, 0.30],
            ambient_ground_color: [0.10, 0.11, 0.14],
            ambient_intensity: 0.35,
            ibl_irradiance_cubemap: BindlessCubemapIndex::INVALID,
            ibl_prefiltered_cubemap: BindlessCubemapIndex::INVALID,
            ibl_brdf_lut_texture: BindlessTextureIndex::INVALID,
            ibl_sampler: BindlessSamplerIndex::INVALID,
            ibl_diffuse_intensity: 1.0,
            ibl_specular_intensity: 1.0,
            ibl_prefiltered_mip_count: 1,
            env_rotation_y: 0.0,
        }
    }
}

impl SceneEnvironment {
    /// Applies baked native cubemap IBL + skybox handles from an [`IblEnvironment`].
    pub fn apply_ibl(&mut self, ibl: &IblEnvironment) {
        self.skybox = SkyboxMode::EnvironmentCubemap {
            cubemap: ibl.env_cubemap_bindless,
            rotation_y: self.env_rotation_y,
        };
        self.ibl_irradiance_cubemap = ibl.irradiance_bindless;
        self.ibl_prefiltered_cubemap = ibl.prefiltered_bindless;
        self.ibl_brdf_lut_texture = ibl.brdf_lut_bindless;
        self.ibl_sampler = ibl.sampler_bindless;
        self.ibl_prefiltered_mip_count = ibl.prefilter_mip_levels;
    }
}

/// Per-frame light culling and submission telemetry populated by [`extract_lighting_system`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LightingExtractionStats {
    pub directional_lights: u32,
    pub punctual_tested: u32,
    pub punctual_culled: u32,
    pub punctual_submitted: u32,
}

/// Per-frame CPU staging buffer of [`SceneLightingUniforms`] and culled [`GpuPunctualLight`]s
/// populated by [`extract_lighting_system`] and uploaded to [`FrameSceneLightingPool`] by
/// [`upload_frame_lighting_system`].
#[derive(Debug, Clone)]
pub struct FrameLightingStaging {
    pub header: SceneLightingUniforms,
    punctual_lights: Vec<GpuPunctualLight>,
    /// Bindless storage-buffer index of the most recently uploaded `SceneLightingUniforms` slot.
    pub active_scene_buffer: BindlessStorageBufferIndex,
    /// Bindless storage-buffer index of the most recently uploaded `GpuPunctualLight[]` slot.
    pub active_punctual_buffer: BindlessStorageBufferIndex,
    /// Optional directional shadow map bindless texture index (e.g. from `HdrForwardPipeline`).
    pub shadow_map_texture: BindlessTextureIndex,
    /// Optional directional shadow map bindless sampler index.
    pub shadow_map_sampler: BindlessSamplerIndex,
    /// Optional Clustered Forward+ cell grid bindless storage-buffer index (from `HdrForwardPipeline`).
    pub cluster_grid_buffer: BindlessStorageBufferIndex,
    /// Optional Clustered Forward+ light index list bindless storage-buffer index.
    pub cluster_index_buffer: BindlessStorageBufferIndex,
    /// Clustered Forward+ grid dimensions `[tiles_x, tiles_y, slices_z]`.
    pub cluster_dims: [u32; 3],
    /// Active viewport dimensions `(width, height)` for Clustered Forward+ tile coordinate mapping.
    pub viewport_dimensions: (u32, u32),
    /// Main camera view matrix captured during [`extract_lighting_system`].
    pub camera_view_matrix: Mat4,
    /// Main camera projection matrix captured during [`extract_lighting_system`].
    pub camera_projection_matrix: Mat4,
    /// Main camera inverse projection matrix captured during [`extract_lighting_system`].
    pub camera_inv_projection: Mat4,
    /// Main camera near/far clip planes captured during [`extract_lighting_system`].
    pub camera_near_far: (f32, f32),
    /// Primary view whose camera frustum is used to cull punctual lights (defaults to `ViewId(0)`).
    pub main_view: ViewId,
    /// Shadow view whose camera provides `light_view_proj` when present (defaults to `SHADOW_VIEW_ID`).
    pub shadow_view: ViewId,
}

impl Default for FrameLightingStaging {
    fn default() -> Self {
        Self {
            header: SceneLightingUniforms::default(),
            punctual_lights: Vec::new(),
            active_scene_buffer: BindlessStorageBufferIndex::INVALID,
            active_punctual_buffer: BindlessStorageBufferIndex::INVALID,
            shadow_map_texture: BindlessTextureIndex::INVALID,
            shadow_map_sampler: BindlessSamplerIndex::INVALID,
            cluster_grid_buffer: BindlessStorageBufferIndex::INVALID,
            cluster_index_buffer: BindlessStorageBufferIndex::INVALID,
            cluster_dims: [0; 3],
            viewport_dimensions: (1280, 720),
            camera_view_matrix: Mat4::IDENTITY,
            camera_projection_matrix: Mat4::IDENTITY,
            camera_inv_projection: Mat4::IDENTITY,
            camera_near_far: (0.1, 1000.0),
            main_view: ViewId(0),
            shadow_view: SHADOW_VIEW_ID,
        }
    }
}

impl FrameLightingStaging {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures the directional shadow map bindless handles stamped into `header` each frame.
    pub fn set_shadow_map(
        &mut self,
        texture: BindlessTextureIndex,
        sampler: BindlessSamplerIndex,
    ) {
        self.shadow_map_texture = texture;
        self.shadow_map_sampler = sampler;
    }

    /// Configures the Clustered Forward+ grid/index buffers (e.g., from `HdrForwardPipeline`)
    /// stamped into `header` each frame.
    pub fn set_cluster_grid(
        &mut self,
        grid_buffer: BindlessStorageBufferIndex,
        index_buffer: BindlessStorageBufferIndex,
        dims: [u32; 3],
    ) {
        self.cluster_grid_buffer = grid_buffer;
        self.cluster_index_buffer = index_buffer;
        self.cluster_dims = dims;
    }

    /// Builds [`ClusterCullInputs`] for [`replicant_gfx::HdrForwardPipeline::record_graph_with_clusters`]
    /// when a cluster grid is configured.
    #[must_use]
    pub fn cluster_cull_inputs(&self) -> Option<ClusterCullInputs> {
        if !self.cluster_grid_buffer.is_valid()
            || !self.cluster_index_buffer.is_valid()
            || self.cluster_dims[0] == 0
            || self.cluster_dims[1] == 0
            || self.cluster_dims[2] == 0
        {
            return None;
        }
        Some(ClusterCullInputs {
            view_matrix: self.camera_view_matrix,
            inv_projection: self.camera_inv_projection,
            z_near: self.camera_near_far.0,
            z_far: self.camera_near_far.1,
            punctual_light_buffer: self.active_punctual_buffer,
            punctual_light_count: self.punctual_lights.len() as u32,
        })
    }

    /// Builds [`SkyboxInputs`] for [`replicant_gfx::HdrForwardPipeline::record_graph_full`]
    /// when `env.skybox` is configured with a valid cubemap.
    #[must_use]
    pub fn skybox_inputs(&self, env: &SceneEnvironment) -> Option<SkyboxInputs> {
        match env.skybox {
            SkyboxMode::EnvironmentCubemap {
                cubemap,
                rotation_y,
            } if cubemap.is_valid() => Some(SkyboxInputs::from_camera(
                self.camera_projection_matrix,
                self.camera_view_matrix,
                cubemap,
                env.skybox_intensity,
                rotation_y,
            )),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub fn punctual_lights(&self) -> &[GpuPunctualLight] {
        &self.punctual_lights
    }

    #[inline]
    pub fn clear(&mut self) {
        self.punctual_lights.clear();
    }
}

/// Worker-eligible system that extracts active ECS [`DirectionalLight`], [`PointLight`],
/// [`SpotLight`] entities and [`SceneEnvironment`] into [`FrameLightingStaging`], frustum-culling
/// punctual lights against the active primary [`Camera`].
///
/// Must run after [`super::propagate_transforms_system`] and before [`upload_frame_lighting_system`].
#[allow(clippy::too_many_arguments)]
pub fn extract_lighting_system(
    mut cameras: QueryView<(&GlobalTransform, &Camera, Option<&SceneMember>)>,
    mut dir_lights: QueryView<(&GlobalTransform, &DirectionalLight, Option<&SceneMember>)>,
    mut point_lights: QueryView<(&GlobalTransform, &PointLight, Option<&SceneMember>)>,
    mut spot_lights: QueryView<(&GlobalTransform, &SpotLight, Option<&SceneMember>)>,
    (global_env, scene_manager, visibility_filter): (
        Res<SceneEnvironment>,
        Res<SceneManager>,
        OptRes<EditorVisibilityFilter>,
    ),
    mut staging: ResMut<FrameLightingStaging>,
    mut stats: ResMut<LightingExtractionStats>,
) {
    staging.clear();
    *stats = LightingExtractionStats::default();

    let main_view = staging.main_view;
    let shadow_view = staging.shadow_view;

    let mut cam_pos = Vec3::new(0.0, 1.5, 4.0);
    let mut cam_view = Mat4::IDENTITY;
    let mut cam_proj = Mat4::IDENTITY;
    let mut cam_inv_proj = Mat4::IDENTITY;
    let mut cam_near_far = (0.1_f32, 1000.0_f32);
    let mut cam_layers = LayerMask::DEFAULT;
    let mut cam_scene: Option<SceneId> = None;
    let mut found_main_cam = false;
    let mut main_frustum: Option<Frustum> = None;
    let mut shadow_vp: Option<Mat4> = None;

    cameras.for_each_slices(|_, (transforms, cams, members)| {
        for (idx, (tf, cam)) in transforms.iter().zip(cams.iter()).enumerate() {
            let member = members.map(|m| &m[idx]);
            if !cam.active || !camera_is_visible(member) {
                continue;
            }
            if cam.view_id == main_view && !found_main_cam {
                found_main_cam = true;
                cam_pos = tf.translation();
                cam_view = Camera::view_matrix(tf);
                cam_proj = cam.projection_matrix();
                cam_inv_proj = cam_proj.inverse();
                cam_near_far = cam.projection.near_far();
                cam_layers = cam.render_layers;
                cam_scene = member.map(|m| m.scene);
                if cam.frustum_culling {
                    main_frustum = Some(cam.frustum(tf));
                }
            } else if cam.view_id == shadow_view && shadow_vp.is_none() {
                shadow_vp = Some(cam.view_projection(tf));
            }
        }
    });

    // Resolve SceneEnvironment from the active primary camera's SceneContext when it belongs
    // to a managed scene; otherwise fall back to the global SceneEnvironment resource.
    let env: &SceneEnvironment = cam_scene
        .and_then(|sid| scene_manager.context(sid))
        .map(|ctx| &ctx.environment_3d)
        .unwrap_or(&*global_env);

    staging.camera_view_matrix = cam_view;
    staging.camera_projection_matrix = cam_proj;
    staging.camera_inv_projection = cam_inv_proj;
    staging.camera_near_far = cam_near_far;

    // Build scene header from SceneEnvironment + primary camera.
    let mut header = SceneLightingUniforms::default()
        .with_camera_position(cam_pos)
        .with_exposure(env.exposure)
        .with_hemisphere_ambient(
            env.ambient_sky_color,
            env.ambient_ground_color,
            env.ambient_intensity,
        );
    if staging.cluster_grid_buffer.is_valid()
        && staging.cluster_index_buffer.is_valid()
        && staging.cluster_dims[0] > 0
        && staging.cluster_dims[1] > 0
        && staging.cluster_dims[2] > 0
    {
        header = header.with_clustered_lighting(
            staging.cluster_grid_buffer,
            staging.cluster_index_buffer,
            staging.cluster_dims,
            cam_near_far.0,
            cam_near_far.1,
            staging.viewport_dimensions,
            cam_view,
        );
    }
    header.sun_direction_intensity[3] = 0.0; // Disabled unless an enabled DirectionalLight exists.
    header.ibl_irradiance_cubemap = env.ibl_irradiance_cubemap;
    header.ibl_prefiltered_cubemap = env.ibl_prefiltered_cubemap;
    header.ibl_brdf_lut_texture = env.ibl_brdf_lut_texture;
    header.ibl_sampler = env.ibl_sampler;
    header.ibl_diffuse_intensity = env.ibl_diffuse_intensity;
    header.ibl_specular_intensity = env.ibl_specular_intensity;
    header.ibl_prefiltered_mip_count = env.ibl_prefiltered_mip_count.max(1);
    header.env_rotation_y = env.env_rotation_y;

    let vis_filter = visibility_filter.get();

    // 1. Directional lights: pick primary (preferring the first enabled shadow caster).
    let mut chosen_dir: Option<(GlobalTransform, DirectionalLight)> = None;
    dir_lights.for_each_slices(|entities, (transforms, lights, members)| {
        for (idx, (tf, light)) in transforms.iter().zip(lights.iter()).enumerate() {
            let member = members.map(|m| &m[idx]);
            if !light.enabled
                || light.illuminance <= 0.0
                || !entity_visible_to_view(entities[idx], member, cam_layers, vis_filter)
            {
                continue;
            }
            stats.directional_lights += 1;
            let replace = match chosen_dir {
                None => true,
                Some((_, prev)) => !prev.casts_shadows && light.casts_shadows,
            };
            if replace {
                chosen_dir = Some((*tf, *light));
            }
        }
    });

    if let Some((tf, sun)) = chosen_dir {
        // Light travels along `tf.forward()`, so vector *toward* light is `-tf.forward()`.
        let toward_sun = (-tf.forward()).normalize_or(Vec3::Y);
        header = header.with_sun(toward_sun, sun.color, sun.illuminance);
        if sun.casts_shadows
            && let Some(vp) = shadow_vp
            && staging.shadow_map_texture.is_valid()
            && staging.shadow_map_sampler.is_valid()
        {
            header = header.with_shadow(
                vp,
                staging.shadow_map_texture,
                staging.shadow_map_sampler,
                sun.shadow_bias,
                sun.shadow_strength,
            );
        }
    }

    // 2. Point lights (frustum-culled against primary camera when enabled).
    point_lights.for_each_slices(|entities, (transforms, lights, members)| {
        for (idx, (tf, light)) in transforms.iter().zip(lights.iter()).enumerate() {
            let member = members.map(|m| &m[idx]);
            if !light.enabled
                || light.intensity <= 0.0
                || light.range <= 0.0
                || !entity_visible_to_view(entities[idx], member, cam_layers, vis_filter)
            {
                continue;
            }
            let pos = tf.translation();
            if let Some(frustum) = &main_frustum {
                stats.punctual_tested += 1;
                if !frustum.intersects_sphere(pos, light.range) {
                    stats.punctual_culled += 1;
                    continue;
                }
            }
            staging.punctual_lights.push(GpuPunctualLight::point(
                pos,
                light.color,
                light.intensity,
                light.range,
                light.radius,
            ));
            stats.punctual_submitted += 1;
        }
    });

    // 3. Spot lights (frustum-culled against primary camera bounding sphere when enabled).
    spot_lights.for_each_slices(|entities, (transforms, lights, members)| {
        for (idx, (tf, light)) in transforms.iter().zip(lights.iter()).enumerate() {
            let member = members.map(|m| &m[idx]);
            if !light.enabled
                || light.intensity <= 0.0
                || light.range <= 0.0
                || !entity_visible_to_view(entities[idx], member, cam_layers, vis_filter)
            {
                continue;
            }
            let pos = tf.translation();
            if let Some(frustum) = &main_frustum {
                stats.punctual_tested += 1;
                if !frustum.intersects_sphere(pos, light.range) {
                    stats.punctual_culled += 1;
                    continue;
                }
            }
            staging.punctual_lights.push(GpuPunctualLight::spot(
                pos,
                tf.forward(),
                light.color,
                light.intensity,
                light.range,
                light.inner_cone_angle,
                light.outer_cone_angle,
            ));
            stats.punctual_submitted += 1;
        }
    });

    staging.header = header;
}

/// Main-thread system that uploads [`FrameLightingStaging`] into the next ring slot of
/// [`FrameSceneLightingPool`] and records the active bindless header index in
/// [`FrameLightingStaging::active_scene_buffer`].
pub fn upload_frame_lighting_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut pool: ResMut<FrameSceneLightingPool>,
    mut staging: ResMut<FrameLightingStaging>,
) -> Result<(), RhiError> {
    let bindless =
        pool.upload_next_with_lights(&mut engine, &staging.header, staging.punctual_lights())?;
    staging.active_scene_buffer = bindless;
    staging.active_punctual_buffer = if staging.punctual_lights().is_empty() {
        BindlessStorageBufferIndex::INVALID
    } else {
        pool.current_lights_bindless_index()
    };
    Ok(())
}
