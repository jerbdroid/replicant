//! Persistent asset-backed scene components bridging on-disk `AssetPath`s to live GPU handles
//! (`MeshId`, `MaterialId`) and glTF sub-scenes.

use std::any::TypeId;

use cerberus::ecs::{Entity, World};
use replicant_assets::{AssetDependency, AssetError, AssetPath, Handle, LoadContext};
use replicant_gltf::GltfAsset;
use serde::{Deserialize, Serialize};

use super::entity_map::{DeserializeContext, SerializeContext, Transient};
use super::error::SceneError;
use super::registry::{ComponentRegistration, SceneTypeRegistry};
use super::value::{SceneValue, from_scene_value, to_scene_value};
use crate::scene::{
    MeshRenderer, SpawnGltfOptions, Transform, WorldBounds, set_parent, spawn_gltf_scene,
};

pub const TYPE_NAME_RENDER_ASSET_BINDING: &str = "replicant::RenderAssetBinding";
pub const TYPE_NAME_GLTF_SCENE_REF: &str = "replicant::GltfSceneRef";

const fn default_true() -> bool {
    true
}

const fn default_tint() -> [f32; 4] {
    [1.0, 1.0, 1.0, 1.0]
}

const fn default_camera_aspect() -> f32 {
    16.0 / 9.0
}

const fn default_light_range() -> f32 {
    25.0
}

/// Persistent source for a mesh referenced by [`RenderAssetBinding`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MeshSource {
    /// Specific mesh and primitive inside a glTF/GLB asset (e.g., `"assets://models/helmet.glb"`).
    GltfPrimitive {
        path: String,
        mesh_index: usize,
        #[serde(default)]
        primitive_index: usize,
    },
}

/// Persistent source for a material referenced by [`RenderAssetBinding`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum MaterialSource {
    /// Uses the material already paired with the referenced glTF mesh primitive.
    #[default]
    FromGltfPrimitive,
    /// Explicitly overrides the material with another glTF asset's primitive material.
    GltfPrimitive {
        path: String,
        mesh_index: usize,
        #[serde(default)]
        primitive_index: usize,
    },
}

/// Persistent ECS component describing a renderable mesh/material binding via logical asset paths.
///
/// Paired at runtime with [`MeshRenderer`] and [`WorldBounds`]. When deserialized with a live
/// `AssetServer` in [`DeserializeContext`], this component automatically resolves its glTF
/// primitive into live `MeshId` / `MaterialId` handles, attaches [`MeshRenderer`] + [`WorldBounds`],
/// and keeps strong [`Handle<GltfAsset>`] references alive in [`LoadedGltfHandles`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderAssetBinding {
    pub mesh: MeshSource,
    #[serde(default)]
    pub material: MaterialSource,
    #[serde(default = "default_tint")]
    pub tint: [f32; 4],
    #[serde(default)]
    pub layer: u8,
    #[serde(default = "default_true")]
    pub visible: bool,
    #[serde(default = "default_true")]
    pub frustum_culled: bool,
}

impl RenderAssetBinding {
    #[must_use]
    pub fn gltf_primitive(path: impl Into<String>, mesh_index: usize, primitive_index: usize) -> Self {
        Self {
            mesh: MeshSource::GltfPrimitive {
                path: path.into(),
                mesh_index,
                primitive_index,
            },
            material: MaterialSource::FromGltfPrimitive,
            tint: default_tint(),
            layer: 0,
            visible: true,
            frustum_culled: true,
        }
    }

    #[must_use]
    pub const fn with_tint(mut self, tint: [f32; 4]) -> Self {
        self.tint = tint;
        self
    }

    #[must_use]
    pub const fn with_layer(mut self, layer: u8) -> Self {
        self.layer = layer;
        self
    }

    #[must_use]
    pub const fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    #[must_use]
    pub const fn with_frustum_culled(mut self, frustum_culled: bool) -> Self {
        self.frustum_culled = frustum_culled;
        self
    }

    /// Collects all `GltfAsset` dependencies referenced by this binding.
    pub fn collect_dependencies(
        &self,
        ctx: &LoadContext,
        out: &mut Vec<AssetDependency>,
    ) -> Result<(), AssetError> {
        match &self.mesh {
            MeshSource::GltfPrimitive { path, .. } => {
                let uri = ctx.resolve_relative(path)?;
                out.push(AssetDependency::asset::<GltfAsset>(AssetPath::from_uri(uri)));
            }
        }
        if let MaterialSource::GltfPrimitive { path, .. } = &self.material {
            let uri = ctx.resolve_relative(path)?;
            out.push(AssetDependency::asset::<GltfAsset>(AssetPath::from_uri(uri)));
        }
        Ok(())
    }
}

/// Persistent ECS component referencing an entire glTF/GLB sub-scene to instantiate under this entity.
///
/// Spawned child nodes from the glTF hierarchy are tagged [`Transient`] so subsequent `save_world`
/// calls serialize only this `GltfSceneRef` anchor entity rather than duplicating every glTF node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GltfSceneRef {
    pub path: String,
    #[serde(default)]
    pub scene_index: Option<usize>,
    #[serde(default = "default_true")]
    pub spawn_cameras: bool,
    #[serde(default)]
    pub activate_cameras: bool,
    #[serde(default = "default_camera_aspect")]
    pub default_camera_aspect: f32,
    #[serde(default = "default_true")]
    pub spawn_lights: bool,
    #[serde(default = "default_light_range")]
    pub default_light_range: f32,
}

impl GltfSceneRef {
    #[must_use]
    pub fn new(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            scene_index: None,
            spawn_cameras: true,
            activate_cameras: false,
            default_camera_aspect: default_camera_aspect(),
            spawn_lights: true,
            default_light_range: default_light_range(),
        }
    }

    #[must_use]
    pub const fn with_scene_index(mut self, scene_index: usize) -> Self {
        self.scene_index = Some(scene_index);
        self
    }

    #[must_use]
    pub fn to_spawn_options(&self) -> SpawnGltfOptions {
        SpawnGltfOptions {
            scene_index: self.scene_index,
            root_transform: Transform::IDENTITY,
            spawn_cameras: self.spawn_cameras,
            activate_cameras: self.activate_cameras,
            default_camera_aspect: self.default_camera_aspect,
            spawn_lights: self.spawn_lights,
            default_light_range: self.default_light_range,
        }
    }

    /// Collects the `GltfAsset` dependency referenced by this sub-scene.
    pub fn collect_dependencies(
        &self,
        ctx: &LoadContext,
        out: &mut Vec<AssetDependency>,
    ) -> Result<(), AssetError> {
        let uri = ctx.resolve_relative(&self.path)?;
        out.push(AssetDependency::asset::<GltfAsset>(AssetPath::from_uri(uri)));
        Ok(())
    }
}

/// Runtime-only component retaining strong [`Handle<GltfAsset>`] references for an entity spawned
/// via [`RenderAssetBinding`] or [`GltfSceneRef`] so GPU meshes/materials are not garbage-collected.
#[derive(Debug, Clone, Default)]
pub struct LoadedGltfHandles(pub Vec<Handle<GltfAsset>>);

impl LoadedGltfHandles {
    pub fn push_unique(&mut self, handle: Handle<GltfAsset>) {
        if !self.0.iter().any(|h| h.id() == handle.id()) {
            self.0.push(handle);
        }
    }
}

/// Registers [`RenderAssetBinding`] and [`GltfSceneRef`] on `registry`.
pub fn register_asset_ref_types(registry: &mut SceneTypeRegistry) -> Result<(), SceneError> {
    registry.register_custom(ComponentRegistration {
        type_name: TYPE_NAME_RENDER_ASSET_BINDING,
        type_id: TypeId::of::<RenderAssetBinding>(),
        is_tag: false,
        serialize: serialize_render_asset_binding,
        deserialize: deserialize_render_asset_binding,
        remove: remove_render_asset_binding,
        remap_entities: None,
    })?;

    registry.register_custom(ComponentRegistration {
        type_name: TYPE_NAME_GLTF_SCENE_REF,
        type_id: TypeId::of::<GltfSceneRef>(),
        is_tag: false,
        serialize: serialize_gltf_scene_ref,
        deserialize: deserialize_gltf_scene_ref,
        remove: remove_gltf_scene_ref,
        remap_entities: None,
    })?;

    Ok(())
}

fn retain_gltf_handle(
    world: &mut World,
    entity: Entity,
    handle: Handle<GltfAsset>,
) -> Result<(), SceneError> {
    if let Some(handles) = world.get_mut::<LoadedGltfHandles>(entity) {
        handles.push_unique(handle);
    } else {
        world.add_component(entity, LoadedGltfHandles(vec![handle]))?;
    }
    Ok(())
}

fn serialize_render_asset_binding(
    world: &World,
    entity: Entity,
    _ctx: &SerializeContext<'_>,
) -> Option<Result<SceneValue, SceneError>> {
    let binding = world.get::<RenderAssetBinding>(entity)?;
    Some(to_scene_value(binding))
}

fn deserialize_render_asset_binding(
    world: &mut World,
    entity: Entity,
    value: &SceneValue,
    ctx: &DeserializeContext<'_>,
) -> Result<(), SceneError> {
    let binding: RenderAssetBinding = from_scene_value(value)?;

    if ctx.asset_server.is_some() {
        let (mesh_id, submesh, default_mat, phases, mesh_handle) = match &binding.mesh {
            MeshSource::GltfPrimitive {
                path,
                mesh_index,
                primitive_index,
            } => {
                let (gltf, handle) = ctx.resolve_gltf(path)?;
                let mesh = gltf.loaded.meshes.get(*mesh_index).ok_or_else(|| {
                    SceneError::AssetResolution(format!(
                        "glTF '{path}' has no mesh index {mesh_index}"
                    ))
                })?;
                let prim = mesh.primitives.get(*primitive_index).ok_or_else(|| {
                    SceneError::AssetResolution(format!(
                        "glTF '{path}' mesh {mesh_index} has no primitive index {primitive_index}"
                    ))
                })?;
                (prim.mesh, prim.submesh, prim.material, prim.phases, handle)
            }
        };

        let (material_id, mat_handle) = match &binding.material {
            MaterialSource::FromGltfPrimitive => (default_mat, None),
            MaterialSource::GltfPrimitive {
                path,
                mesh_index,
                primitive_index,
            } => {
                let (gltf, handle) = ctx.resolve_gltf(path)?;
                let mesh = gltf.loaded.meshes.get(*mesh_index).ok_or_else(|| {
                    SceneError::AssetResolution(format!(
                        "glTF '{path}' has no mesh index {mesh_index}"
                    ))
                })?;
                let prim = mesh.primitives.get(*primitive_index).ok_or_else(|| {
                    SceneError::AssetResolution(format!(
                        "glTF '{path}' mesh {mesh_index} has no primitive index {primitive_index}"
                    ))
                })?;
                (prim.material, Some(handle))
            }
        };

        let mr = MeshRenderer::new(mesh_id, material_id)
            .with_submesh(submesh)
            .with_phases(phases)
            .with_tint(binding.tint)
            .with_layer(binding.layer)
            .with_visible(binding.visible)
            .with_frustum_culled(binding.frustum_culled);

        world.add_component(entity, mr)?;
        world.add_component(entity, WorldBounds::new())?;
        retain_gltf_handle(world, entity, mesh_handle)?;
        if let Some(h) = mat_handle {
            retain_gltf_handle(world, entity, h)?;
        }
    }

    world.add_component(entity, binding)?;
    Ok(())
}

fn remove_render_asset_binding(world: &mut World, entity: Entity) -> Result<bool, SceneError> {
    let removed = world.remove_component::<RenderAssetBinding>(entity)?.is_some();
    let _ = world.remove_component::<MeshRenderer>(entity)?;
    let _ = world.remove_component::<WorldBounds>(entity)?;
    Ok(removed)
}

fn serialize_gltf_scene_ref(
    world: &World,
    entity: Entity,
    _ctx: &SerializeContext<'_>,
) -> Option<Result<SceneValue, SceneError>> {
    let gltf_ref = world.get::<GltfSceneRef>(entity)?;
    Some(to_scene_value(gltf_ref))
}

fn deserialize_gltf_scene_ref(
    world: &mut World,
    entity: Entity,
    value: &SceneValue,
    ctx: &DeserializeContext<'_>,
) -> Result<(), SceneError> {
    let gltf_ref: GltfSceneRef = from_scene_value(value)?;

    if ctx.asset_server.is_some() {
        let (gltf, handle) = ctx.resolve_gltf(&gltf_ref.path)?;
        let opts = gltf_ref.to_spawn_options();
        let spawned = spawn_gltf_scene(world, &gltf.loaded, &opts).ok_or_else(|| {
            SceneError::AssetResolution(format!(
                "glTF '{}' contains no spawnable scene for index {:?}",
                gltf_ref.path, gltf_ref.scene_index
            ))
        })?;

        world.register_tag::<Transient>();
        for &child in &spawned.all_entities {
            world.add_component(child, Transient)?;
        }
        set_parent(world, spawned.root, entity)?;
        retain_gltf_handle(world, entity, handle)?;
    }

    world.add_component(entity, gltf_ref)?;
    Ok(())
}

fn remove_gltf_scene_ref(world: &mut World, entity: Entity) -> Result<bool, SceneError> {
    Ok(world.remove_component::<GltfSceneRef>(entity)?.is_some())
}
