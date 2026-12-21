use std::collections::{HashMap, HashSet};

use cerberus::ecs::{Entity, World};
use replicant_gltf::{GltfCameraProjection, GltfLightKind, LoadedGltf};

use super::camera::{Camera, Projection};
use super::hierarchy::{set_parent, spawn_spatial};
use super::lighting::{DirectionalLight, PointLight, SpotLight};
use super::mesh_renderer::{MeshRenderer, WorldBounds};
use super::transform::{Name, Transform};

/// Configuration for instantiating a [`LoadedGltf`] scene into a `cerberus::ecs::World`.
#[derive(Debug, Clone)]
pub struct SpawnGltfOptions {
    /// Specific glTF scene index to spawn, or `None` to use [`LoadedGltf::default_scene`].
    pub scene_index: Option<usize>,
    /// Root local [`Transform`] applied to the spawned scene root entity.
    pub root_transform: Transform,
    /// When `true`, attaches [`Camera`] components to nodes that reference a glTF camera.
    pub spawn_cameras: bool,
    /// Initial [`Camera::active`] flag for spawned glTF cameras (defaults to `false` so
    /// imported cameras do not unexpectedly override the application's primary `ViewId(0)` camera).
    pub activate_cameras: bool,
    /// Fallback aspect ratio used when a glTF perspective camera omits `aspectRatio`.
    pub default_camera_aspect: f32,
    /// When `true`, attaches [`DirectionalLight`], [`PointLight`], or [`SpotLight`] components
    /// to nodes referencing a `KHR_lights_punctual` light.
    pub spawn_lights: bool,
    /// Fallback cutoff range (world units) for glTF point/spot lights that omit `range`.
    pub default_light_range: f32,
}

impl Default for SpawnGltfOptions {
    fn default() -> Self {
        Self {
            scene_index: None,
            root_transform: Transform::IDENTITY,
            spawn_cameras: true,
            activate_cameras: false,
            default_camera_aspect: 16.0 / 9.0,
            spawn_lights: true,
            default_light_range: 25.0,
        }
    }
}

impl SpawnGltfOptions {
    #[must_use]
    pub const fn with_root_transform(mut self, transform: Transform) -> Self {
        self.root_transform = transform;
        self
    }

    #[must_use]
    pub const fn with_scene_index(mut self, scene_index: usize) -> Self {
        self.scene_index = Some(scene_index);
        self
    }

    #[must_use]
    pub const fn with_activate_cameras(mut self, activate: bool) -> Self {
        self.activate_cameras = activate;
        self
    }
}

/// Summary of ECS entities created by [`spawn_gltf_scene`].
#[derive(Debug, Clone)]
pub struct SpawnedGltfScene {
    /// Top-level scene root entity (owns `options.root_transform`).
    pub root: Entity,
    /// Map from glTF node index to its spawned ECS [`Entity`].
    pub node_entities: HashMap<usize, Entity>,
    /// All entities created during instantiation (root, nodes, and multi-primitive child entities).
    pub all_entities: Vec<Entity>,
    /// Entities that received a glTF [`Camera`] component.
    pub cameras: Vec<Entity>,
    /// Entities that received a `KHR_lights_punctual` light component.
    pub lights: Vec<Entity>,
}

/// Instantiates a [`LoadedGltf`] scene into `world` as a [`super::Parent`]/[`super::Children`]
/// hierarchy of [`Transform`] + [`super::GlobalTransform`] + [`MeshRenderer`] + [`Camera`] entities.
///
/// Returns `None` if the asset contains no scenes or `options.scene_index` is out of range.
pub fn spawn_gltf_scene(
    world: &mut World,
    loaded: &LoadedGltf,
    options: &SpawnGltfOptions,
) -> Option<SpawnedGltfScene> {
    let scene_idx = options.scene_index.or(loaded.default_scene)?;
    let scene = loaded.scenes.get(scene_idx)?;

    let root = spawn_spatial(world, options.root_transform);
    let root_name = scene
        .name
        .clone()
        .unwrap_or_else(|| loaded.path.as_str().to_string());
    world
        .add_component(root, Name::new(root_name))
        .expect("freshly spawned root entity must be alive");

    let mut spawned = SpawnedGltfScene {
        root,
        node_entities: HashMap::new(),
        all_entities: vec![root],
        cameras: Vec::new(),
        lights: Vec::new(),
    };
    let mut visited = HashSet::new();

    for &node_idx in &scene.roots {
        spawn_node_recursive(
            world,
            loaded,
            options,
            node_idx,
            root,
            &mut visited,
            &mut spawned,
        );
    }

    Some(spawned)
}

fn spawn_node_recursive(
    world: &mut World,
    loaded: &LoadedGltf,
    options: &SpawnGltfOptions,
    node_idx: usize,
    parent_entity: Entity,
    visited: &mut HashSet<usize>,
    spawned: &mut SpawnedGltfScene,
) {
    if !visited.insert(node_idx) {
        return;
    }
    let Some(node) = loaded.nodes.get(node_idx) else {
        return;
    };

    let local_tf = Transform {
        translation: node.translation,
        rotation: node.rotation,
        scale: node.scale,
    };
    let entity = spawn_spatial(world, local_tf);
    set_parent(world, entity, parent_entity).expect("parent and child entities must be alive");

    if let Some(name) = &node.name {
        world
            .add_component(entity, Name::new(name.clone()))
            .expect("freshly spawned node entity must be alive");
    }

    if let Some(mesh_idx) = node.mesh
        && let Some(loaded_mesh) = loaded.meshes.get(mesh_idx)
    {
        match loaded_mesh.primitives.as_slice() {
            [] => {}
            [single] => {
                let mr = MeshRenderer::new(single.mesh, single.material)
                    .with_submesh(single.submesh)
                    .with_phases(single.phases);
                world
                    .add_component(entity, mr)
                    .expect("freshly spawned node entity must be alive");
                world
                    .add_component(entity, WorldBounds::new())
                    .expect("freshly spawned node entity must be alive");
            }
            many => {
                for (prim_idx, prim) in many.iter().enumerate() {
                    let prim_entity = spawn_spatial(world, Transform::IDENTITY);
                    set_parent(world, prim_entity, entity)
                        .expect("parent and primitive entity must be alive");
                    let mr = MeshRenderer::new(prim.mesh, prim.material)
                        .with_submesh(prim.submesh)
                        .with_phases(prim.phases);
                    world
                        .add_component(prim_entity, mr)
                        .expect("freshly spawned primitive entity must be alive");
                    world
                        .add_component(prim_entity, WorldBounds::new())
                        .expect("freshly spawned primitive entity must be alive");
                    let prim_label = node
                        .name
                        .as_deref()
                        .map(|n| format!("{n}_prim{prim_idx}"))
                        .unwrap_or_else(|| format!("node{node_idx}_prim{prim_idx}"));
                    world
                        .add_component(prim_entity, Name::new(prim_label))
                        .expect("freshly spawned primitive entity must be alive");
                    spawned.all_entities.push(prim_entity);
                }
            }
        }
    }

    if options.spawn_cameras
        && let Some(cam_idx) = node.camera
        && let Some(gltf_cam) = loaded.cameras.get(cam_idx)
    {
        let mut cam = match gltf_cam.projection {
            GltfCameraProjection::Perspective {
                fov_y_radians,
                aspect_ratio,
                near,
                far,
            } => Camera {
                projection: Projection::Perspective {
                    fov_y_radians,
                    near,
                    far: far.unwrap_or(1000.0),
                },
                aspect_ratio: aspect_ratio.unwrap_or(options.default_camera_aspect),
                ..Camera::default()
            },
            GltfCameraProjection::Orthographic {
                xmag,
                ymag,
                near,
                far,
            } => Camera {
                projection: Projection::Orthographic {
                    half_height: ymag,
                    near,
                    far,
                },
                aspect_ratio: if ymag.abs() > 1e-5 {
                    (xmag / ymag).abs()
                } else {
                    options.default_camera_aspect
                },
                ..Camera::default()
            },
        };
        cam.active = options.activate_cameras;
        world
            .add_component(entity, cam)
            .expect("freshly spawned camera node entity must be alive");
        spawned.cameras.push(entity);
    }

    if options.spawn_lights
        && let Some(light_idx) = node.light
        && let Some(gltf_light) = loaded.lights.get(light_idx)
    {
        match gltf_light.kind {
            GltfLightKind::Directional => {
                world
                    .add_component(
                        entity,
                        DirectionalLight::new(gltf_light.color, gltf_light.intensity),
                    )
                    .expect("freshly spawned directional light entity must be alive");
            }
            GltfLightKind::Point => {
                world
                    .add_component(
                        entity,
                        PointLight::new(
                            gltf_light.color,
                            gltf_light.intensity,
                            gltf_light.range.unwrap_or(options.default_light_range),
                        ),
                    )
                    .expect("freshly spawned point light entity must be alive");
            }
            GltfLightKind::Spot {
                inner_cone_angle,
                outer_cone_angle,
            } => {
                world
                    .add_component(
                        entity,
                        SpotLight::new(
                            gltf_light.color,
                            gltf_light.intensity,
                            gltf_light.range.unwrap_or(options.default_light_range),
                            inner_cone_angle,
                            outer_cone_angle,
                        ),
                    )
                    .expect("freshly spawned spot light entity must be alive");
            }
        }
        spawned.lights.push(entity);
    }

    spawned.node_entities.insert(node_idx, entity);
    spawned.all_entities.push(entity);

    for &child_idx in &node.children {
        spawn_node_recursive(
            world,
            loaded,
            options,
            child_idx,
            entity,
            visited,
            spawned,
        );
    }
}
