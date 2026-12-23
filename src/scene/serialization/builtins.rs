//! Built-in Replicant scene component and resource registrations for [`SceneTypeRegistry`].
//!
//! Derived/cache components (`GlobalTransform`, `TransformCache`, `WorldBounds`, `Children`) are
//! intentionally excluded from serialization and reconstructed cleanly on load:
//! - Deserializing [`Transform`] automatically attaches `GlobalTransform::from(tf)` and an
//!   invalidated `TransformCache::new()` so `propagate_transforms_system` converges on the next
//!   frame.
//! - Hierarchy (`Parent` / `Children`) is reconstructed via [`crate::scene::set_parent`].

use std::any::TypeId;

use cerberus::ecs::{Entity, World};
use replicant_gfx::{DrawPhase, DrawPhaseMask, ViewId};
use serde::{Deserialize, Serialize};

use super::asset_refs::register_asset_ref_types;
use super::entity_map::{DeserializeContext, PersistentId, SerializeContext};
use super::error::SceneError;
use super::registry::{ComponentRegistration, ResourceRegistration, SceneTypeRegistry};
use super::value::{SceneValue, from_scene_value, to_scene_value};
use crate::scene::{
    AmbientLight2d, Camera, Camera2d, DirectionalLight, GlobalTransform, LightOccluder2d, Name,
    ParticleEffect2d, ParticleEffect2dFile, ParticleEffectSource, ParticleEmitter2d, PixelSnapMode,
    PointLight, PointLight2d, Projection, ScalingMode2d, SceneEnvironment, SkyboxMode, SortOrder2d,
    SpotLight, SpriteSheetAnimation, SpriteSlice, Transform, TransformCache,
};

pub const TYPE_NAME_NAME: &str = "replicant::Name";
pub const TYPE_NAME_PERSISTENT_ID: &str = "replicant::PersistentId";
pub const TYPE_NAME_TRANSFORM: &str = "replicant::Transform";
pub const TYPE_NAME_CAMERA: &str = "replicant::Camera";
pub const TYPE_NAME_CAMERA_2D: &str = "replicant::Camera2d";
pub const TYPE_NAME_SORT_ORDER_2D: &str = "replicant::SortOrder2d";
pub const TYPE_NAME_SPRITE_SLICE: &str = "replicant::SpriteSlice";
pub const TYPE_NAME_SPRITE_ANIMATION: &str = "replicant::SpriteSheetAnimation";
pub const TYPE_NAME_PARTICLE_EMITTER_2D: &str = "replicant::ParticleEmitter2d";
pub const TYPE_NAME_DIRECTIONAL_LIGHT: &str = "replicant::DirectionalLight";
pub const TYPE_NAME_POINT_LIGHT: &str = "replicant::PointLight";
pub const TYPE_NAME_SPOT_LIGHT: &str = "replicant::SpotLight";
pub const TYPE_NAME_POINT_LIGHT_2D: &str = "replicant::PointLight2d";
pub const TYPE_NAME_LIGHT_OCCLUDER_2D: &str = "replicant::LightOccluder2d";
pub const TYPE_NAME_SCENE_ENVIRONMENT: &str = "replicant::SceneEnvironment";
pub const TYPE_NAME_AMBIENT_LIGHT_2D: &str = "replicant::AmbientLight2d";

/// Registers all built-in Replicant scene components and resources on `registry`.
pub fn register_builtin_scene_types(registry: &mut SceneTypeRegistry) -> Result<(), SceneError> {
    registry.register::<Name>(TYPE_NAME_NAME)?;
    registry.register::<PersistentId>(TYPE_NAME_PERSISTENT_ID)?;

    // Transform requires a custom deserializer to also attach derived `GlobalTransform`
    // and an invalidated `TransformCache`.
    registry.register_custom(ComponentRegistration {
        type_name: TYPE_NAME_TRANSFORM,
        type_id: TypeId::of::<Transform>(),
        is_tag: false,
        serialize: serialize_transform,
        deserialize: deserialize_transform,
        remove: remove_transform,
        remap_entities: None,
    })?;

    // Camera uses a serde proxy for `ViewId` and `DrawPhaseMask`.
    registry.register_custom(ComponentRegistration {
        type_name: TYPE_NAME_CAMERA,
        type_id: TypeId::of::<Camera>(),
        is_tag: false,
        serialize: serialize_camera,
        deserialize: deserialize_camera,
        remove: remove_camera,
        remap_entities: None,
    })?;

    registry.register::<DirectionalLight>(TYPE_NAME_DIRECTIONAL_LIGHT)?;
    registry.register::<PointLight>(TYPE_NAME_POINT_LIGHT)?;
    registry.register::<SpotLight>(TYPE_NAME_SPOT_LIGHT)?;
    registry.register_custom(ComponentRegistration {
        type_name: TYPE_NAME_CAMERA_2D,
        type_id: TypeId::of::<Camera2d>(),
        is_tag: false,
        serialize: serialize_camera_2d,
        deserialize: deserialize_camera_2d,
        remove: remove_camera_2d,
        remap_entities: None,
    })?;
    registry.register::<SortOrder2d>(TYPE_NAME_SORT_ORDER_2D)?;
    registry.register::<SpriteSlice>(TYPE_NAME_SPRITE_SLICE)?;
    registry.register::<SpriteSheetAnimation>(TYPE_NAME_SPRITE_ANIMATION)?;
    registry.register_custom(ComponentRegistration {
        type_name: TYPE_NAME_PARTICLE_EMITTER_2D,
        type_id: TypeId::of::<ParticleEmitter2d>(),
        is_tag: false,
        serialize: serialize_particle_emitter_2d,
        deserialize: deserialize_particle_emitter_2d,
        remove: remove_particle_emitter_2d,
        remap_entities: None,
    })?;
    registry.register::<PointLight2d>(TYPE_NAME_POINT_LIGHT_2D)?;
    registry.register::<LightOccluder2d>(TYPE_NAME_LIGHT_OCCLUDER_2D)?;
    register_asset_ref_types(registry)?;

    // SceneEnvironment uses a serde proxy that excludes runtime bindless GPU indices.
    registry.register_resource_custom(ResourceRegistration {
        type_name: TYPE_NAME_SCENE_ENVIRONMENT,
        type_id: TypeId::of::<SceneEnvironment>(),
        serialize: serialize_scene_environment,
        deserialize: deserialize_scene_environment,
    })?;
    registry.register_resource::<AmbientLight2d>(TYPE_NAME_AMBIENT_LIGHT_2D)?;

    Ok(())
}

// ---------------------------------------------------------------------------
// Transform (reconstructs GlobalTransform + invalidated TransformCache)
// ---------------------------------------------------------------------------

fn serialize_transform(
    world: &World,
    entity: Entity,
    _ctx: &SerializeContext<'_>,
) -> Option<Result<SceneValue, SceneError>> {
    let tf = world.get::<Transform>(entity)?;
    Some(to_scene_value(tf))
}

fn deserialize_transform(
    world: &mut World,
    entity: Entity,
    value: &SceneValue,
    _ctx: &DeserializeContext<'_>,
) -> Result<(), SceneError> {
    let tf: Transform = from_scene_value(value)?;
    world.add_component(entity, tf)?;
    world.add_component(entity, GlobalTransform::from(tf))?;
    // Leave invalidated so `propagate_transforms_system` always computes the true world matrix
    // (including inherited parent transforms wired in Pass 3) on the very next frame.
    world.add_component(entity, TransformCache::new())?;
    Ok(())
}

fn remove_transform(world: &mut World, entity: Entity) -> Result<bool, SceneError> {
    let removed = world.remove_component::<Transform>(entity)?.is_some();
    let _ = world.remove_component::<GlobalTransform>(entity)?;
    let _ = world.remove_component::<TransformCache>(entity)?;
    Ok(removed)
}

// ---------------------------------------------------------------------------
// Camera proxy (human-readable ViewId & DrawPhase list)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum SerializedDrawPhase {
    DepthPrepass,
    Shadow,
    Opaque,
    AlphaMask,
    Transparent,
    Overlay,
}

impl From<DrawPhase> for SerializedDrawPhase {
    fn from(phase: DrawPhase) -> Self {
        match phase {
            DrawPhase::DepthPrepass => Self::DepthPrepass,
            DrawPhase::Shadow => Self::Shadow,
            DrawPhase::Opaque => Self::Opaque,
            DrawPhase::AlphaMask => Self::AlphaMask,
            DrawPhase::Transparent => Self::Transparent,
            DrawPhase::Overlay => Self::Overlay,
        }
    }
}

impl From<SerializedDrawPhase> for DrawPhase {
    fn from(phase: SerializedDrawPhase) -> Self {
        match phase {
            SerializedDrawPhase::DepthPrepass => Self::DepthPrepass,
            SerializedDrawPhase::Shadow => Self::Shadow,
            SerializedDrawPhase::Opaque => Self::Opaque,
            SerializedDrawPhase::AlphaMask => Self::AlphaMask,
            SerializedDrawPhase::Transparent => Self::Transparent,
            SerializedDrawPhase::Overlay => Self::Overlay,
        }
    }
}

fn encode_phase_mask(mask: DrawPhaseMask) -> Vec<SerializedDrawPhase> {
    DrawPhase::ALL
        .into_iter()
        .filter(|&p| mask.contains(p))
        .map(SerializedDrawPhase::from)
        .collect()
}

fn decode_phase_mask(phases: &[SerializedDrawPhase]) -> DrawPhaseMask {
    phases.iter().fold(DrawPhaseMask::EMPTY, |acc, &p| {
        acc.union(DrawPhaseMask::from_phase(DrawPhase::from(p)))
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CameraProxy {
    view_id: u32,
    projection: Projection,
    aspect_ratio: f32,
    clear_color: [f32; 4],
    phases: Vec<SerializedDrawPhase>,
    flip_y: bool,
    frustum_culling: bool,
    active: bool,
}

impl From<&Camera> for CameraProxy {
    fn from(cam: &Camera) -> Self {
        Self {
            view_id: cam.view_id.0,
            projection: cam.projection,
            aspect_ratio: cam.aspect_ratio,
            clear_color: cam.clear_color,
            phases: encode_phase_mask(cam.phases),
            flip_y: cam.flip_y,
            frustum_culling: cam.frustum_culling,
            active: cam.active,
        }
    }
}

impl From<CameraProxy> for Camera {
    fn from(proxy: CameraProxy) -> Self {
        Self {
            view_id: ViewId(proxy.view_id),
            projection: proxy.projection,
            aspect_ratio: proxy.aspect_ratio,
            clear_color: proxy.clear_color,
            phases: decode_phase_mask(&proxy.phases),
            flip_y: proxy.flip_y,
            frustum_culling: proxy.frustum_culling,
            active: proxy.active,
        }
    }
}

fn serialize_camera(
    world: &World,
    entity: Entity,
    _ctx: &SerializeContext<'_>,
) -> Option<Result<SceneValue, SceneError>> {
    let cam = world.get::<Camera>(entity)?;
    Some(to_scene_value(&CameraProxy::from(cam)))
}

fn deserialize_camera(
    world: &mut World,
    entity: Entity,
    value: &SceneValue,
    _ctx: &DeserializeContext<'_>,
) -> Result<(), SceneError> {
    let proxy: CameraProxy = from_scene_value(value)?;
    world.add_component(entity, Camera::from(proxy))?;
    Ok(())
}

fn remove_camera(world: &mut World, entity: Entity) -> Result<bool, SceneError> {
    Ok(world.remove_component::<Camera>(entity)?.is_some())
}

// ---------------------------------------------------------------------------
// SceneEnvironment proxy (excludes runtime bindless GPU indices)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
enum SerializedSkyboxMode {
    None,
    ProceduralSky {
        zenith_color: [f32; 3],
        horizon_color: [f32; 3],
        ground_color: [f32; 3],
        sun_disk_size: f32,
        sun_disk_intensity: f32,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SceneEnvironmentProxy {
    skybox: SerializedSkyboxMode,
    skybox_intensity: f32,
    exposure: f32,
    ambient_sky_color: [f32; 3],
    ambient_ground_color: [f32; 3],
    ambient_intensity: f32,
    ibl_diffuse_intensity: f32,
    ibl_specular_intensity: f32,
    env_rotation_y: f32,
}

impl From<&SceneEnvironment> for SceneEnvironmentProxy {
    fn from(env: &SceneEnvironment) -> Self {
        let skybox = match env.skybox {
            SkyboxMode::ProceduralSky {
                zenith_color,
                horizon_color,
                ground_color,
                sun_disk_size,
                sun_disk_intensity,
            } => SerializedSkyboxMode::ProceduralSky {
                zenith_color,
                horizon_color,
                ground_color,
                sun_disk_size,
                sun_disk_intensity,
            },
            // Runtime bindless cubemaps are resolved from asset refs in Phase 3.
            SkyboxMode::None | SkyboxMode::EnvironmentCubemap { .. } => SerializedSkyboxMode::None,
        };

        Self {
            skybox,
            skybox_intensity: env.skybox_intensity,
            exposure: env.exposure,
            ambient_sky_color: env.ambient_sky_color,
            ambient_ground_color: env.ambient_ground_color,
            ambient_intensity: env.ambient_intensity,
            ibl_diffuse_intensity: env.ibl_diffuse_intensity,
            ibl_specular_intensity: env.ibl_specular_intensity,
            env_rotation_y: env.env_rotation_y,
        }
    }
}

impl From<SceneEnvironmentProxy> for SceneEnvironment {
    fn from(proxy: SceneEnvironmentProxy) -> Self {
        let skybox = match proxy.skybox {
            SerializedSkyboxMode::None => SkyboxMode::None,
            SerializedSkyboxMode::ProceduralSky {
                zenith_color,
                horizon_color,
                ground_color,
                sun_disk_size,
                sun_disk_intensity,
            } => SkyboxMode::ProceduralSky {
                zenith_color,
                horizon_color,
                ground_color,
                sun_disk_size,
                sun_disk_intensity,
            },
        };

        Self {
            skybox,
            skybox_intensity: proxy.skybox_intensity,
            exposure: proxy.exposure,
            ambient_sky_color: proxy.ambient_sky_color,
            ambient_ground_color: proxy.ambient_ground_color,
            ambient_intensity: proxy.ambient_intensity,
            ibl_diffuse_intensity: proxy.ibl_diffuse_intensity,
            ibl_specular_intensity: proxy.ibl_specular_intensity,
            env_rotation_y: proxy.env_rotation_y,
            ..SceneEnvironment::default()
        }
    }
}

fn serialize_scene_environment(
    world: &World,
    _ctx: &SerializeContext<'_>,
) -> Option<Result<SceneValue, SceneError>> {
    let env = world.resource::<SceneEnvironment>()?;
    Some(to_scene_value(&SceneEnvironmentProxy::from(env)))
}

fn deserialize_scene_environment(
    world: &mut World,
    value: &SceneValue,
    _ctx: &DeserializeContext<'_>,
) -> Result<(), SceneError> {
    let proxy: SceneEnvironmentProxy = from_scene_value(value)?;
    world.insert_resource(SceneEnvironment::from(proxy));
    Ok(())
}

// ---------------------------------------------------------------------------
// Camera2d proxy (excludes runtime viewport_physical / scale_factor)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Camera2dProxy {
    view_id: u32,
    scaling: ScalingMode2d,
    pixel_snap: PixelSnapMode,
    near: f32,
    far: f32,
    clear_color: [f32; 4],
    flip_y: bool,
    culling: bool,
    active: bool,
}

fn serialize_camera_2d(
    world: &World,
    entity: Entity,
    _ctx: &SerializeContext<'_>,
) -> Option<Result<SceneValue, SceneError>> {
    let cam = world.get::<Camera2d>(entity)?;
    let proxy = Camera2dProxy {
        view_id: cam.view_id.0,
        scaling: cam.scaling,
        pixel_snap: cam.pixel_snap,
        near: cam.near,
        far: cam.far,
        clear_color: cam.clear_color,
        flip_y: cam.flip_y,
        culling: cam.culling,
        active: cam.active,
    };
    Some(to_scene_value(&proxy))
}

fn deserialize_camera_2d(
    world: &mut World,
    entity: Entity,
    value: &SceneValue,
    _ctx: &DeserializeContext<'_>,
) -> Result<(), SceneError> {
    let proxy: Camera2dProxy = from_scene_value(value)?;
    let cam = Camera2d {
        view_id: ViewId(proxy.view_id),
        scaling: proxy.scaling,
        pixel_snap: proxy.pixel_snap,
        near: proxy.near,
        far: proxy.far,
        clear_color: proxy.clear_color,
        flip_y: proxy.flip_y,
        culling: proxy.culling,
        active: proxy.active,
        ..Camera2d::default()
    };
    world.add_component(entity, cam)?;
    Ok(())
}

fn remove_camera_2d(world: &mut World, entity: Entity) -> Result<bool, SceneError> {
    Ok(world.remove_component::<Camera2d>(entity)?.is_some())
}

// ---------------------------------------------------------------------------
// ParticleEmitter2d proxy (serializes Inline effect or Asset path; omits SoA pool)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
enum ParticleEffectSourceProxy {
    Inline(Box<ParticleEffect2dFile>),
    AssetPath(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ParticleEmitter2dProxy {
    source: ParticleEffectSourceProxy,
    playing: bool,
    emit_enabled: bool,
    seed: u64,
    bounds_padding: f32,
}

fn serialize_particle_emitter_2d(
    world: &World,
    entity: Entity,
    _ctx: &SerializeContext<'_>,
) -> Option<Result<SceneValue, SceneError>> {
    let emitter = world.get::<ParticleEmitter2d>(entity)?;
    let source = match &emitter.source {
        ParticleEffectSource::Inline(effect) => {
            ParticleEffectSourceProxy::Inline(Box::new(ParticleEffect2dFile::from_effect(effect)))
        }
        ParticleEffectSource::Asset(handle) => {
            let server = world.resource::<replicant_assets::AssetServer>();
            if let Some(effect) = server.and_then(|s| s.get::<ParticleEffect2d>(handle.id())) {
                ParticleEffectSourceProxy::Inline(Box::new(ParticleEffect2dFile::from_effect(
                    effect,
                )))
            } else {
                ParticleEffectSourceProxy::Inline(Box::default())
            }
        }
    };
    let proxy = ParticleEmitter2dProxy {
        source,
        playing: emitter.playing,
        emit_enabled: emitter.emit_enabled,
        seed: emitter.seed,
        bounds_padding: emitter.bounds_padding,
    };
    Some(to_scene_value(&proxy))
}

fn deserialize_particle_emitter_2d(
    world: &mut World,
    entity: Entity,
    value: &SceneValue,
    ctx: &DeserializeContext<'_>,
) -> Result<(), SceneError> {
    let proxy: ParticleEmitter2dProxy = from_scene_value(value)?;
    let emitter = match proxy.source {
        ParticleEffectSourceProxy::Inline(file) => {
            let texture = file.texture_path.as_deref().and_then(|p| {
                ctx.asset_server
                    .and_then(|s| s.load_str::<replicant_assets::TextureAsset>(p).ok())
            });
            let atlas = file.atlas_path.as_deref().and_then(|p| {
                ctx.asset_server
                    .and_then(|s| s.load_str::<crate::scene::TextureAtlas>(p).ok())
            });
            ParticleEmitter2d::new(file.into_effect(texture, atlas))
        }
        ParticleEffectSourceProxy::AssetPath(path) => {
            if let Some(server) = ctx.asset_server {
                let handle = server
                    .load_str::<ParticleEffect2d>(&path)
                    .map_err(|e| SceneError::AssetResolution(e.to_string()))?;
                ParticleEmitter2d::from_asset(handle)
            } else {
                ParticleEmitter2d::new(ParticleEffect2d::default())
            }
        }
    }
    .with_playing(proxy.playing)
    .with_emit_enabled(proxy.emit_enabled)
    .with_seed(proxy.seed)
    .with_bounds_padding(proxy.bounds_padding);

    world.add_component(entity, emitter)?;
    Ok(())
}

fn remove_particle_emitter_2d(world: &mut World, entity: Entity) -> Result<bool, SceneError> {
    Ok(world.remove_component::<ParticleEmitter2d>(entity)?.is_some())
}
