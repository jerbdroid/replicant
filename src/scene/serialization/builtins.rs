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
use glam::{Affine2, Mat2, Vec2};
use replicant_assets::{Asset, AssetServer, Handle, SvgAsset, TextureAsset, UntypedHandle};
use replicant_gfx::{BlendMode2d, Color, DrawPhase, DrawPhaseMask, SpriteFilter, ViewId};
use replicant_svg_anim::{
    ClipId, LayerBlendMode, SkinId, SlotId, SvgAnimClip, SvgAnimGraph, SvgAnimLayer, SvgRigAsset,
    VariantId,
};
use serde::{Deserialize, Serialize};

use super::asset_refs::register_asset_ref_types;
use super::entity_map::{DeserializeContext, PersistentId, SerializeContext};
use super::error::SceneError;
use super::registry::{ComponentRegistration, ResourceRegistration, SceneTypeRegistry};
use super::value::{SceneValue, from_scene_value, to_scene_value};
use crate::scene::{
    AmbientLight2d, AtlasRegionId, Camera, Camera2d, DEFAULT_UNITS_PER_SVG_UNIT, DirectionalLight,
    GlobalTransform, LightOccluder2d, Name, PackedTile, ParticleEffect2d, ParticleEffect2dFile,
    ParticleEffectSource, ParticleEmitter2d, PixelSnapMode, PointLight, PointLight2d, Projection,
    ScalingMode2d, SceneEnvironment, SkyboxMode, SortOrder2d, SpotLight, Sprite, SpriteShape,
    SpriteSheetAnimation, SpriteSlice, Svg2d, SvgAnimator, SvgAspectMode, SvgBoundsMode, SvgClip,
    SvgGraph, SvgNodeOverride, SvgNodeOverrides, SvgRig, SvgRigInstance, SvgSocketAttachment,
    TextureAtlas, TileChunk,
    Tilemap, Tileset, Transform, TransformCache,
};

pub const TYPE_NAME_NAME: &str = "replicant::Name";
pub const TYPE_NAME_PERSISTENT_ID: &str = "replicant::PersistentId";
pub const TYPE_NAME_TRANSFORM: &str = "replicant::Transform";
pub const TYPE_NAME_CAMERA: &str = "replicant::Camera";
pub const TYPE_NAME_CAMERA_2D: &str = "replicant::Camera2d";
pub const TYPE_NAME_SPRITE: &str = "replicant::Sprite";
pub const TYPE_NAME_SVG_2D: &str = "replicant::Svg2d";
pub const TYPE_NAME_SVG_RIG_INSTANCE: &str = "replicant::SvgRigInstance";
pub const TYPE_NAME_SVG_ANIMATOR: &str = "replicant::SvgAnimator";
pub const TYPE_NAME_SVG_NODE_OVERRIDES: &str = "replicant::SvgNodeOverrides";
pub const TYPE_NAME_SVG_SOCKET_ATTACHMENT: &str = "replicant::SvgSocketAttachment";
pub const TYPE_NAME_SORT_ORDER_2D: &str = "replicant::SortOrder2d";
pub const TYPE_NAME_SPRITE_SLICE: &str = "replicant::SpriteSlice";
pub const TYPE_NAME_SPRITE_ANIMATION: &str = "replicant::SpriteSheetAnimation";
pub const TYPE_NAME_TILEMAP: &str = "replicant::Tilemap";
pub const TYPE_NAME_PARTICLE_EMITTER_2D: &str = "replicant::ParticleEmitter2d";
pub const TYPE_NAME_DIRECTIONAL_LIGHT: &str = "replicant::DirectionalLight";
pub const TYPE_NAME_POINT_LIGHT: &str = "replicant::PointLight";
pub const TYPE_NAME_SPOT_LIGHT: &str = "replicant::SpotLight";
pub const TYPE_NAME_POINT_LIGHT_2D: &str = "replicant::PointLight2d";
pub const TYPE_NAME_LIGHT_OCCLUDER_2D: &str = "replicant::LightOccluder2d";
pub const TYPE_NAME_SCRIPT_DATA: &str = "replicant::ScriptData";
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
    registry.register::<crate::collision::Collider2d>(crate::collision::TYPE_NAME_COLLIDER_2D)?;
    registry.register::<crate::collision::Collider3d>(crate::collision::TYPE_NAME_COLLIDER_3D)?;
    registry.register::<crate::audio::AudioSource>(crate::audio::TYPE_NAME_AUDIO_SOURCE)?;
    registry.register::<crate::audio::AudioListener>(crate::audio::TYPE_NAME_AUDIO_LISTENER)?;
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
    registry.register_custom(ComponentRegistration {
        type_name: TYPE_NAME_SPRITE,
        type_id: TypeId::of::<Sprite>(),
        is_tag: false,
        serialize: serialize_sprite,
        deserialize: deserialize_sprite,
        remove: remove_sprite,
        remap_entities: None,
    })?;
    registry.register_custom(ComponentRegistration {
        type_name: TYPE_NAME_SVG_2D,
        type_id: TypeId::of::<Svg2d>(),
        is_tag: false,
        serialize: serialize_svg_2d,
        deserialize: deserialize_svg_2d,
        remove: remove_svg_2d,
        remap_entities: None,
    })?;
    registry.register_custom(ComponentRegistration {
        type_name: TYPE_NAME_SVG_RIG_INSTANCE,
        type_id: TypeId::of::<SvgRigInstance>(),
        is_tag: false,
        serialize: serialize_svg_rig_instance,
        deserialize: deserialize_svg_rig_instance,
        remove: remove_svg_rig_instance,
        remap_entities: None,
    })?;
    registry.register_custom(ComponentRegistration {
        type_name: TYPE_NAME_SVG_ANIMATOR,
        type_id: TypeId::of::<SvgAnimator>(),
        is_tag: false,
        serialize: serialize_svg_animator,
        deserialize: deserialize_svg_animator,
        remove: remove_svg_animator,
        remap_entities: None,
    })?;
    registry.register_custom(ComponentRegistration {
        type_name: TYPE_NAME_SVG_NODE_OVERRIDES,
        type_id: TypeId::of::<SvgNodeOverrides>(),
        is_tag: false,
        serialize: serialize_svg_node_overrides,
        deserialize: deserialize_svg_node_overrides,
        remove: remove_svg_node_overrides,
        remap_entities: None,
    })?;
    registry.register::<SvgSocketAttachment>(TYPE_NAME_SVG_SOCKET_ATTACHMENT)?;
    registry.register::<SortOrder2d>(TYPE_NAME_SORT_ORDER_2D)?;
    registry.register::<SpriteSlice>(TYPE_NAME_SPRITE_SLICE)?;
    registry.register::<SpriteSheetAnimation>(TYPE_NAME_SPRITE_ANIMATION)?;
    registry.register_custom(ComponentRegistration {
        type_name: TYPE_NAME_TILEMAP,
        type_id: TypeId::of::<Tilemap>(),
        is_tag: false,
        serialize: serialize_tilemap,
        deserialize: deserialize_tilemap,
        remove: remove_tilemap,
        remap_entities: None,
    })?;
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
    registry.register::<replicant_scripting::ScriptData>(TYPE_NAME_SCRIPT_DATA)?;
    register_asset_ref_types(registry)?;

    // SceneEnvironment uses a serde proxy that excludes runtime bindless GPU indices.
    registry.register_resource_custom(ResourceRegistration {
        type_name: TYPE_NAME_SCENE_ENVIRONMENT,
        type_id: TypeId::of::<SceneEnvironment>(),
        serialize: serialize_scene_environment,
        deserialize: deserialize_scene_environment,
    })?;
    registry.register_resource::<AmbientLight2d>(TYPE_NAME_AMBIENT_LIGHT_2D)?;
    registry.register_resource::<replicant_audio::AudioWorldSettings>(
        crate::audio::TYPE_NAME_AUDIO_WORLD_SETTINGS,
    )?;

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
    #[serde(default)]
    render_layers: crate::scene::LayerMask,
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
            render_layers: cam.render_layers,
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
            render_layers: proxy.render_layers,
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
    Some(scene_environment_to_value(env))
}

pub(crate) fn scene_environment_to_value(env: &SceneEnvironment) -> Result<SceneValue, SceneError> {
    to_scene_value(&SceneEnvironmentProxy::from(env))
}

pub(crate) fn scene_environment_from_value(
    value: &SceneValue,
) -> Result<SceneEnvironment, SceneError> {
    let proxy: SceneEnvironmentProxy = from_scene_value(value)?;
    Ok(SceneEnvironment::from(proxy))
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
    #[serde(default)]
    render_layers: crate::scene::LayerMask,
    #[serde(default)]
    priority: i32,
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
        render_layers: cam.render_layers,
        priority: cam.priority,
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
        render_layers: proxy.render_layers,
        priority: proxy.priority,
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
            let mut file = ParticleEffect2dFile::from_effect(effect);
            file.texture_path = resolve_handle_path(world, effect.texture.as_ref());
            file.atlas_path = resolve_handle_path(world, effect.atlas.as_ref());
            ParticleEffectSourceProxy::Inline(Box::new(file))
        }
        ParticleEffectSource::Asset(handle) => {
            if let Some(path) = resolve_handle_path(world, Some(handle)) {
                ParticleEffectSourceProxy::AssetPath(path)
            } else {
                let server = world.resource::<AssetServer>();
                if let Some(effect) = server.and_then(|s| s.get::<ParticleEffect2d>(handle.id())) {
                    let mut file = ParticleEffect2dFile::from_effect(effect);
                    file.texture_path = resolve_handle_path(world, effect.texture.as_ref());
                    file.atlas_path = resolve_handle_path(world, effect.atlas.as_ref());
                    ParticleEffectSourceProxy::Inline(Box::new(file))
                } else {
                    ParticleEffectSourceProxy::Inline(Box::default())
                }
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
            let texture = load_optional_asset::<TextureAsset>(file.texture_path.as_deref(), ctx)?;
            let atlas = load_optional_asset::<TextureAtlas>(file.atlas_path.as_deref(), ctx)?;
            ParticleEmitter2d::new(file.into_effect(texture, atlas))
        }
        ParticleEffectSourceProxy::AssetPath(path) => {
            if let Some(handle) = load_optional_asset::<ParticleEffect2d>(Some(&path), ctx)? {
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

// ---------------------------------------------------------------------------
// Asset handle helpers shared by 2D component proxies
// ---------------------------------------------------------------------------

fn resolve_handle_path<T: Asset>(world: &World, handle: Option<&Handle<T>>) -> Option<String> {
    let handle = handle?;
    let server = world.resource::<AssetServer>()?;
    server.path(handle.id()).map(|p| p.to_string())
}

fn load_optional_asset<T: Asset>(
    raw_path: Option<&str>,
    ctx: &DeserializeContext<'_>,
) -> Result<Option<Handle<T>>, SceneError> {
    let Some(path_str) = raw_path else {
        return Ok(None);
    };
    let Some(server) = ctx.asset_server else {
        return Ok(None);
    };
    let asset_path = ctx.resolve_asset_path(path_str)?;
    let handle = ctx
        .dependencies
        .and_then(|deps| deps.get(&asset_path))
        .and_then(UntypedHandle::clone_typed::<T>)
        .unwrap_or_else(|| server.load::<T>(asset_path));
    Ok(Some(handle))
}

// ---------------------------------------------------------------------------
// Sprite proxy (serializes asset paths & visual fields; excludes runtime bindless indices)
// ---------------------------------------------------------------------------

const fn default_true() -> bool {
    true
}

const fn default_sprite_anchor() -> Vec2 {
    Vec2::splat(0.5)
}

const fn default_sprite_color() -> [u8; 4] {
    [255, 255, 255, 255]
}

const fn default_parallax() -> Vec2 {
    Vec2::ONE
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
enum SerializedSpriteFilter {
    #[default]
    Nearest,
    Linear,
}

impl From<SpriteFilter> for SerializedSpriteFilter {
    fn from(filter: SpriteFilter) -> Self {
        match filter {
            SpriteFilter::Nearest => Self::Nearest,
            SpriteFilter::Linear => Self::Linear,
        }
    }
}

impl From<SerializedSpriteFilter> for SpriteFilter {
    fn from(filter: SerializedSpriteFilter) -> Self {
        match filter {
            SerializedSpriteFilter::Nearest => Self::Nearest,
            SerializedSpriteFilter::Linear => Self::Linear,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
enum SerializedBlendMode2d {
    #[default]
    Alpha,
    Premultiplied,
    Additive,
    Multiply,
}

impl From<BlendMode2d> for SerializedBlendMode2d {
    fn from(blend: BlendMode2d) -> Self {
        match blend {
            BlendMode2d::Alpha => Self::Alpha,
            BlendMode2d::Premultiplied => Self::Premultiplied,
            BlendMode2d::Additive => Self::Additive,
            BlendMode2d::Multiply => Self::Multiply,
        }
    }
}

impl From<SerializedBlendMode2d> for BlendMode2d {
    fn from(blend: SerializedBlendMode2d) -> Self {
        match blend {
            SerializedBlendMode2d::Alpha => Self::Alpha,
            SerializedBlendMode2d::Premultiplied => Self::Premultiplied,
            SerializedBlendMode2d::Additive => Self::Additive,
            SerializedBlendMode2d::Multiply => Self::Multiply,
        }
    }
}

fn default_emissive_color() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SpriteProxy {
    #[serde(default)]
    texture: Option<String>,
    #[serde(default)]
    svg: Option<String>,
    #[serde(default = "default_units_per_svg_unit")]
    svg_units_per_svg_unit: f32,
    #[serde(default)]
    svg_aspect_mode: SvgAspectMode,
    #[serde(default)]
    svg_bounds_mode: SvgBoundsMode,
    #[serde(default = "default_aa_fringe_px")]
    svg_aa_fringe_px: f32,
    #[serde(default)]
    normal_map: Option<String>,
    #[serde(default)]
    atlas: Option<String>,
    #[serde(default)]
    region: Option<AtlasRegionId>,
    #[serde(default)]
    uv_rect: Option<([f32; 2], [f32; 2])>,
    #[serde(default)]
    custom_size: Option<Vec2>,
    #[serde(default = "default_sprite_anchor")]
    anchor: Vec2,
    #[serde(default = "default_sprite_color")]
    color: [u8; 4],
    #[serde(default)]
    shape: SpriteShape,
    #[serde(default)]
    hard_edges: bool,
    #[serde(default)]
    flip_x: bool,
    #[serde(default)]
    flip_y: bool,
    #[serde(default)]
    filter: SerializedSpriteFilter,
    #[serde(default)]
    blend: SerializedBlendMode2d,
    #[serde(default = "default_true")]
    visible: bool,
    #[serde(default = "default_emissive_color")]
    emissive_color: [f32; 3],
    #[serde(default)]
    emissive_intensity: f32,
    #[serde(default)]
    reflectivity: f32,
    #[serde(default)]
    ior: f32,
    #[serde(default = "default_light_layers")]
    light_layers: u32,
}

const fn default_light_layers() -> u32 {
    1
}

fn serialize_sprite(
    world: &World,
    entity: Entity,
    _ctx: &SerializeContext<'_>,
) -> Option<Result<SceneValue, SceneError>> {
    let sprite = world.get::<Sprite>(entity)?;
    let proxy = SpriteProxy {
        texture: resolve_handle_path(world, sprite.texture.as_ref()),
        svg: resolve_handle_path(world, sprite.svg.as_ref()),
        svg_units_per_svg_unit: sprite.svg_units_per_svg_unit,
        svg_aspect_mode: sprite.svg_aspect_mode,
        svg_bounds_mode: sprite.svg_bounds_mode,
        svg_aa_fringe_px: sprite.svg_aa_fringe_px,
        normal_map: resolve_handle_path(world, sprite.normal_map.as_ref()),
        atlas: resolve_handle_path(world, sprite.atlas.as_ref()),
        region: sprite.region,
        uv_rect: sprite.uv_rect,
        custom_size: sprite.custom_size,
        anchor: sprite.anchor,
        color: sprite.color.to_rgba_u8(),
        shape: sprite.shape,
        hard_edges: sprite.hard_edges,
        flip_x: sprite.flip_x,
        flip_y: sprite.flip_y,
        filter: sprite.filter.into(),
        blend: sprite.blend.into(),
        visible: sprite.visible,
        emissive_color: sprite.emissive_color,
        emissive_intensity: sprite.emissive_intensity,
        reflectivity: sprite.reflectivity,
        ior: sprite.ior,
        light_layers: sprite.light_layers,
    };
    Some(to_scene_value(&proxy))
}

fn deserialize_sprite(
    world: &mut World,
    entity: Entity,
    value: &SceneValue,
    ctx: &DeserializeContext<'_>,
) -> Result<(), SceneError> {
    let proxy: SpriteProxy = from_scene_value(value)?;
    let texture = load_optional_asset::<TextureAsset>(proxy.texture.as_deref(), ctx)?;
    let svg = load_optional_asset::<SvgAsset>(proxy.svg.as_deref(), ctx)?;
    let normal_map = load_optional_asset::<TextureAsset>(proxy.normal_map.as_deref(), ctx)?;
    let atlas = load_optional_asset::<TextureAtlas>(proxy.atlas.as_deref(), ctx)?;

    let sprite = Sprite {
        texture,
        svg,
        svg_units_per_svg_unit: proxy.svg_units_per_svg_unit,
        svg_aspect_mode: proxy.svg_aspect_mode,
        svg_bounds_mode: proxy.svg_bounds_mode,
        svg_aa_fringe_px: proxy.svg_aa_fringe_px,
        bindless_texture: None,
        normal_map,
        bindless_normal_map: None,
        atlas,
        region: proxy.region,
        uv_rect: proxy.uv_rect,
        custom_size: proxy.custom_size,
        anchor: proxy.anchor,
        color: Color(proxy.color),
        shape: proxy.shape,
        hard_edges: proxy.hard_edges,
        flip_x: proxy.flip_x,
        flip_y: proxy.flip_y,
        filter: proxy.filter.into(),
        blend: proxy.blend.into(),
        visible: proxy.visible,
        emissive_color: proxy.emissive_color,
        emissive_intensity: proxy.emissive_intensity,
        reflectivity: proxy.reflectivity,
        ior: proxy.ior,
        light_layers: proxy.light_layers,
    };
    world.add_component(entity, sprite)?;
    Ok(())
}

fn remove_sprite(world: &mut World, entity: Entity) -> Result<bool, SceneError> {
    Ok(world.remove_component::<Sprite>(entity)?.is_some())
}

// ---------------------------------------------------------------------------
// Svg2d proxy (serializes SVG asset path & visual/sizing fields)
// ---------------------------------------------------------------------------

const fn default_units_per_svg_unit() -> f32 {
    DEFAULT_UNITS_PER_SVG_UNIT
}

const fn default_svg_blend() -> SerializedBlendMode2d {
    SerializedBlendMode2d::Premultiplied
}

const fn default_aa_fringe_px() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Svg2dProxy {
    #[serde(default)]
    asset: Option<String>,
    #[serde(default)]
    size: Option<Vec2>,
    #[serde(default = "default_units_per_svg_unit")]
    units_per_svg_unit: f32,
    #[serde(default)]
    aspect_mode: SvgAspectMode,
    #[serde(default)]
    bounds_mode: SvgBoundsMode,
    #[serde(default = "default_sprite_anchor")]
    anchor: Vec2,
    #[serde(default = "default_sprite_color")]
    color: [u8; 4],
    #[serde(default)]
    flip_x: bool,
    #[serde(default)]
    flip_y: bool,
    #[serde(default = "default_svg_blend")]
    blend: SerializedBlendMode2d,
    #[serde(default)]
    hard_edges: bool,
    #[serde(default = "default_aa_fringe_px")]
    aa_fringe_px: f32,
    #[serde(default = "default_light_layers")]
    light_layers: u32,
    #[serde(default)]
    unlit: bool,
    #[serde(default = "default_true")]
    visible: bool,
}

fn serialize_svg_2d(
    world: &World,
    entity: Entity,
    _ctx: &SerializeContext<'_>,
) -> Option<Result<SceneValue, SceneError>> {
    let svg = world.get::<Svg2d>(entity)?;
    let proxy = Svg2dProxy {
        asset: resolve_handle_path(world, svg.asset.as_ref()),
        size: svg.size,
        units_per_svg_unit: svg.units_per_svg_unit,
        aspect_mode: svg.aspect_mode,
        bounds_mode: svg.bounds_mode,
        anchor: svg.anchor,
        color: svg.color.to_rgba_u8(),
        flip_x: svg.flip_x,
        flip_y: svg.flip_y,
        blend: svg.blend.into(),
        hard_edges: svg.hard_edges,
        aa_fringe_px: svg.aa_fringe_px,
        light_layers: svg.light_layers,
        unlit: svg.unlit,
        visible: svg.visible,
    };
    Some(to_scene_value(&proxy))
}

fn deserialize_svg_2d(
    world: &mut World,
    entity: Entity,
    value: &SceneValue,
    ctx: &DeserializeContext<'_>,
) -> Result<(), SceneError> {
    let proxy: Svg2dProxy = from_scene_value(value)?;
    let asset = load_optional_asset::<SvgAsset>(proxy.asset.as_deref(), ctx)?;
    let svg = Svg2d {
        asset,
        size: proxy.size,
        units_per_svg_unit: proxy.units_per_svg_unit,
        aspect_mode: proxy.aspect_mode,
        bounds_mode: proxy.bounds_mode,
        anchor: proxy.anchor,
        color: Color(proxy.color),
        flip_x: proxy.flip_x,
        flip_y: proxy.flip_y,
        blend: proxy.blend.into(),
        hard_edges: proxy.hard_edges,
        aa_fringe_px: proxy.aa_fringe_px,
        light_layers: proxy.light_layers,
        unlit: proxy.unlit,
        visible: proxy.visible,
    };
    world.add_component(entity, svg)?;
    Ok(())
}

fn remove_svg_2d(world: &mut World, entity: Entity) -> Result<bool, SceneError> {
    Ok(world.remove_component::<Svg2d>(entity)?.is_some())
}

// ---------------------------------------------------------------------------
// SvgRigInstance proxy (serializes rig asset path / inline rig + default skin/slots)
// ---------------------------------------------------------------------------

const fn default_one_f32() -> f32 {
    1.0
}

const fn default_identity_mat2() -> [f32; 4] {
    [1.0, 0.0, 0.0, 1.0]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SvgRigInstanceProxy {
    #[serde(default)]
    rig: Option<String>,
    #[serde(default)]
    inline_rig: Option<SvgRigAsset>,
    #[serde(default)]
    default_skin: Option<SkinId>,
    #[serde(default)]
    default_slot_overrides: Vec<(SlotId, Option<VariantId>)>,
}

fn serialize_svg_rig_instance(
    world: &World,
    entity: Entity,
    _ctx: &SerializeContext<'_>,
) -> Option<Result<SceneValue, SceneError>> {
    let inst = world.get::<SvgRigInstance>(entity)?;
    let proxy = SvgRigInstanceProxy {
        rig: resolve_handle_path(world, inst.rig.as_ref()),
        inline_rig: inst.inline_rig.clone(),
        default_skin: inst.default_skin,
        default_slot_overrides: inst.default_slot_overrides.clone(),
    };
    Some(to_scene_value(&proxy))
}

fn deserialize_svg_rig_instance(
    world: &mut World,
    entity: Entity,
    value: &SceneValue,
    ctx: &DeserializeContext<'_>,
) -> Result<(), SceneError> {
    let proxy: SvgRigInstanceProxy = from_scene_value(value)?;
    let rig_handle = load_optional_asset::<SvgRig>(proxy.rig.as_deref(), ctx)?;
    let mut inst = if let Some(handle) = rig_handle {
        let mut i = SvgRigInstance::from_handle(handle);
        i.inline_rig = proxy.inline_rig;
        i
    } else if let Some(inline) = proxy.inline_rig {
        SvgRigInstance::from_inline(inline)
    } else {
        SvgRigInstance::default()
    };
    inst.default_skin = proxy.default_skin;
    inst.default_slot_overrides = proxy.default_slot_overrides;
    if let Some(inline) = inst.inline_rig.clone() {
        inst.apply_defaults(&inline);
    }
    world.add_component(entity, inst)?;
    Ok(())
}

fn remove_svg_rig_instance(world: &mut World, entity: Entity) -> Result<bool, SceneError> {
    Ok(world.remove_component::<SvgRigInstance>(entity)?.is_some())
}

// ---------------------------------------------------------------------------
// SvgAnimator proxy (serializes clip handles, graph, layers, speed, paused)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SerializedSvgAnimLayer {
    name: String,
    #[serde(default)]
    blend_mode: LayerBlendMode,
    #[serde(default = "default_one_f32")]
    weight: f32,
    #[serde(default)]
    mask_tags: Vec<String>,
    #[serde(default)]
    clip: Option<ClipId>,
    #[serde(default = "default_true")]
    looping: bool,
    #[serde(default = "default_one_f32")]
    playback_speed: f32,
    #[serde(default)]
    reference_clip: Option<ClipId>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SvgAnimatorProxy {
    #[serde(default)]
    clips: Vec<(ClipId, String)>,
    #[serde(default)]
    inline_clips: Vec<SvgAnimClip>,
    #[serde(default)]
    graph: Option<String>,
    #[serde(default)]
    inline_graph: Option<SvgAnimGraph>,
    #[serde(default)]
    layers: Vec<SerializedSvgAnimLayer>,
    #[serde(default = "default_one_f32")]
    speed: f32,
    #[serde(default)]
    paused: bool,
}

fn serialize_svg_animator(
    world: &World,
    entity: Entity,
    _ctx: &SerializeContext<'_>,
) -> Option<Result<SceneValue, SceneError>> {
    let anim = world.get::<SvgAnimator>(entity)?;
    let mut clips: Vec<(ClipId, String)> = anim
        .clip_handles
        .iter()
        .filter_map(|(&id, handle)| {
            resolve_handle_path(world, Some(handle)).map(|path| (id, path))
        })
        .collect();
    clips.sort_by_key(|(id, _)| id.raw());

    let mut inline_clips: Vec<SvgAnimClip> = anim.inline_clips.values().cloned().collect();
    inline_clips.sort_by_key(|c| c.id.raw());

    let layers: Vec<SerializedSvgAnimLayer> = anim
        .layers
        .iter()
        .map(|layer| SerializedSvgAnimLayer {
            name: layer.name.clone(),
            blend_mode: layer.blend_mode,
            weight: layer.weight,
            mask_tags: layer.mask_tags.clone(),
            clip: layer.playback.map(|pb| pb.clip),
            looping: layer.playback.map_or(true, |pb| pb.looping),
            playback_speed: layer.playback.map_or(1.0, |pb| pb.speed),
            reference_clip: layer.reference_clip,
        })
        .collect();

    let proxy = SvgAnimatorProxy {
        clips,
        inline_clips,
        graph: resolve_handle_path(world, anim.graph.as_ref()),
        inline_graph: anim.inline_graph.clone(),
        layers,
        speed: anim.speed,
        paused: anim.paused,
    };
    Some(to_scene_value(&proxy))
}

fn deserialize_svg_animator(
    world: &mut World,
    entity: Entity,
    value: &SceneValue,
    ctx: &DeserializeContext<'_>,
) -> Result<(), SceneError> {
    let proxy: SvgAnimatorProxy = from_scene_value(value)?;
    let mut anim = SvgAnimator::new();

    for (clip_id, path) in proxy.clips {
        if let Some(handle) = load_optional_asset::<SvgClip>(Some(&path), ctx)? {
            anim.register_clip_handle(clip_id, handle);
        }
    }
    for clip in proxy.inline_clips {
        anim.register_inline_clip(clip);
    }

    let graph = load_optional_asset::<SvgGraph>(proxy.graph.as_deref(), ctx)?;
    anim.set_graph(graph);
    anim.set_inline_graph(proxy.inline_graph);

    if !proxy.layers.is_empty() {
        anim.layers.clear();
        for l in proxy.layers {
            let mut layer = SvgAnimLayer::new(l.name, l.blend_mode)
                .with_weight(l.weight)
                .with_mask_tags(l.mask_tags);
            layer.reference_clip = l.reference_clip;
            if let Some(clip_id) = l.clip {
                layer.play(clip_id, l.looping);
                if let Some(ref mut pb) = layer.playback {
                    pb.speed = l.playback_speed;
                }
            }
            anim.layers.push(layer);
        }
    }

    anim.speed = proxy.speed;
    anim.paused = proxy.paused;
    anim.preview_playing = false;

    world.add_component(entity, anim)?;
    Ok(())
}

fn remove_svg_animator(world: &mut World, entity: Entity) -> Result<bool, SceneError> {
    Ok(world.remove_component::<SvgAnimator>(entity)?.is_some())
}

// ---------------------------------------------------------------------------
// SvgNodeOverrides proxy (serializes per-node transform/tint/opacity/visible)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SerializedSvgNodeOverride {
    node_index: u32,
    #[serde(default = "default_identity_mat2")]
    matrix2: [f32; 4],
    #[serde(default)]
    translation: [f32; 2],
    #[serde(default = "default_sprite_color")]
    tint: [u8; 4],
    #[serde(default = "default_one_f32")]
    opacity: f32,
    #[serde(default = "default_true")]
    visible: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct SvgNodeOverridesProxy {
    #[serde(default)]
    overrides: Vec<SerializedSvgNodeOverride>,
}

fn serialize_svg_node_overrides(
    world: &World,
    entity: Entity,
    _ctx: &SerializeContext<'_>,
) -> Option<Result<SceneValue, SceneError>> {
    let ovs = world.get::<SvgNodeOverrides>(entity)?;
    let proxy = SvgNodeOverridesProxy {
        overrides: ovs
            .overrides
            .iter()
            .map(|o| {
                let m = o.transform.matrix2;
                SerializedSvgNodeOverride {
                    node_index: o.node_index,
                    matrix2: [m.x_axis.x, m.x_axis.y, m.y_axis.x, m.y_axis.y],
                    translation: [o.transform.translation.x, o.transform.translation.y],
                    tint: o.tint.to_rgba_u8(),
                    opacity: o.opacity,
                    visible: o.visible,
                }
            })
            .collect(),
    };
    Some(to_scene_value(&proxy))
}

fn deserialize_svg_node_overrides(
    world: &mut World,
    entity: Entity,
    value: &SceneValue,
    _ctx: &DeserializeContext<'_>,
) -> Result<(), SceneError> {
    let proxy: SvgNodeOverridesProxy = from_scene_value(value)?;
    let overrides = proxy
        .overrides
        .into_iter()
        .map(|o| SvgNodeOverride {
            node_index: o.node_index,
            transform: Affine2::from_mat2_translation(
                Mat2::from_cols(
                    Vec2::new(o.matrix2[0], o.matrix2[1]),
                    Vec2::new(o.matrix2[2], o.matrix2[3]),
                ),
                Vec2::new(o.translation[0], o.translation[1]),
            ),
            tint: Color(o.tint),
            opacity: o.opacity,
            visible: o.visible,
        })
        .collect();
    world.add_component(entity, SvgNodeOverrides { overrides })?;
    Ok(())
}

fn remove_svg_node_overrides(world: &mut World, entity: Entity) -> Result<bool, SceneError> {
    Ok(world.remove_component::<SvgNodeOverrides>(entity)?.is_some())
}

// ---------------------------------------------------------------------------
// Tilemap proxy (serializes tileset asset path + deterministic sorted chunks)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TilesetProxy {
    #[serde(default)]
    texture: Option<String>,
    texture_size: (u32, u32),
    tile_pixel_size: (u32, u32),
    columns: u32,
    rows: u32,
    #[serde(default)]
    padding: (u32, u32),
    #[serde(default)]
    offset: (u32, u32),
    #[serde(default)]
    filter: SerializedSpriteFilter,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TileChunkProxy {
    coord: (i32, i32),
    size: (u32, u32),
    tiles: Vec<PackedTile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TilemapProxy {
    tileset: TilesetProxy,
    tile_world_size: Vec2,
    chunk_size: (u32, u32),
    #[serde(default = "default_sprite_color")]
    tint: [u8; 4],
    #[serde(default = "default_parallax")]
    parallax: Vec2,
    #[serde(default)]
    y_sort_tiles: bool,
    #[serde(default)]
    y_sort_offset: f32,
    #[serde(default = "default_true")]
    visible: bool,
    #[serde(default = "default_light_layers")]
    light_layers: u32,
    #[serde(default)]
    chunks: Vec<TileChunkProxy>,
}

fn serialize_tilemap(
    world: &World,
    entity: Entity,
    _ctx: &SerializeContext<'_>,
) -> Option<Result<SceneValue, SceneError>> {
    let map = world.get::<Tilemap>(entity)?;
    let mut chunks: Vec<TileChunkProxy> = map
        .chunks()
        .iter()
        .filter(|(_, chunk)| !chunk.is_empty())
        .map(|(&coord, chunk)| TileChunkProxy {
            coord,
            size: chunk.size(),
            tiles: chunk.tiles().to_vec(),
        })
        .collect();
    chunks.sort_by_key(|c| c.coord);

    let proxy = TilemapProxy {
        tileset: TilesetProxy {
            texture: resolve_handle_path(world, map.tileset.texture.as_ref()),
            texture_size: map.tileset.texture_size,
            tile_pixel_size: map.tileset.tile_pixel_size,
            columns: map.tileset.columns,
            rows: map.tileset.rows,
            padding: map.tileset.padding,
            offset: map.tileset.offset,
            filter: map.tileset.filter.into(),
        },
        tile_world_size: map.tile_world_size,
        chunk_size: map.chunk_size,
        tint: map.tint.to_rgba_u8(),
        parallax: map.parallax,
        y_sort_tiles: map.y_sort_tiles,
        y_sort_offset: map.y_sort_offset,
        visible: map.visible,
        light_layers: map.light_layers,
        chunks,
    };
    Some(to_scene_value(&proxy))
}

fn deserialize_tilemap(
    world: &mut World,
    entity: Entity,
    value: &SceneValue,
    ctx: &DeserializeContext<'_>,
) -> Result<(), SceneError> {
    let proxy: TilemapProxy = from_scene_value(value)?;
    let texture = load_optional_asset::<TextureAsset>(proxy.tileset.texture.as_deref(), ctx)?;
    let tileset = Tileset {
        texture,
        bindless_texture: None,
        texture_size: (
            proxy.tileset.texture_size.0.max(1),
            proxy.tileset.texture_size.1.max(1),
        ),
        tile_pixel_size: (
            proxy.tileset.tile_pixel_size.0.max(1),
            proxy.tileset.tile_pixel_size.1.max(1),
        ),
        columns: proxy.tileset.columns.max(1),
        rows: proxy.tileset.rows.max(1),
        padding: proxy.tileset.padding,
        offset: proxy.tileset.offset,
        filter: proxy.tileset.filter.into(),
    };

    let mut tilemap = Tilemap::new(tileset, proxy.tile_world_size)
        .with_chunk_size(proxy.chunk_size.0, proxy.chunk_size.1)
        .with_tint(Color(proxy.tint))
        .with_parallax(proxy.parallax)
        .with_y_sort_tiles(proxy.y_sort_tiles);
    tilemap.y_sort_offset = proxy.y_sort_offset;
    tilemap.visible = proxy.visible;
    tilemap.light_layers = proxy.light_layers;

    for chunk_proxy in proxy.chunks {
        let chunk = TileChunk::from_tiles(chunk_proxy.size.0, chunk_proxy.size.1, chunk_proxy.tiles);
        tilemap.insert_chunk(chunk_proxy.coord, chunk);
    }

    world.add_component(entity, tilemap)?;
    Ok(())
}

fn remove_tilemap(world: &mut World, entity: Entity) -> Result<bool, SceneError> {
    Ok(world.remove_component::<Tilemap>(entity)?.is_some())
}
