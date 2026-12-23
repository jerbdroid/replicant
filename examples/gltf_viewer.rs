//! Async glTF 2.0 / GLB viewer example for Replicant.
//!
//! Demonstrates the full end-to-end `App` + `DefaultPlugins` + `HdrForwardPlugin` pipeline:
//! 1. `replicant_io` async VFS reads (`NativeFsBackend` for `--file <path>`, or an in-memory
//!    procedural PBR `.glb` demo scene when no `--file` is passed).
//! 2. `GltfPlugin` off-main-thread CPU decode -> main-thread GPU upload.
//! 3. `spawn_gltf_scene` instantiating the glTF node tree as `Transform` + `GlobalTransform`
//!    + `Parent` + `Children` + `MeshRenderer` entities.
//! 4. `HdrForwardPlugin` (Clustered Forward+ HDR/IBL/shadows) replacing `ViewportRenderPlugin`.
//!
//! Run with Cargo:
//!   cargo run --example gltf_viewer
//!   cargo run --example gltf_viewer -- --file path/to/model.glb
//!   cargo run --example gltf_viewer -- --headless --max-frames 3
//!
//! Run with Bazel:
//!   bazel run //:gltf_viewer_example -- --headless --max-frames 3

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use replicant::app::{
    App, AppControl, IntoSystemConfigs, PluginGroup, PostUpdateSet, RenderSet, ScheduleLabel,
    UpdateSet,
};
use replicant::cerberus::ecs::{Entity, QueryView, World};
use replicant::cerberus::events::EventReader;
use replicant::cerberus::scheduler::{NonSendMut, Res, ResMut};
use replicant::gfx::{
    CompiledFrameDrawLists, DrawPhaseMask, GraphicsConfig, GraphicsEngine, HdrForwardPipeline,
    HdrForwardPipelineConfig, IblBakeConfig, PresentMode, ProceduralSkyDesc, RhiError,
    SHADOW_VIEW_ID, TextureFormat, ViewportSurface, primitives,
};
use replicant::gltf::{GltfAssetId, GltfLoadEvent, GltfLoader};
use replicant::io::{
    FileSystem, IoPriority, MemoryBackend, NativeFsBackend, StorageDomain, VfsPath,
};
use replicant::plugins::{
    ConsolePlugin, DefaultPlugins, GltfPlugin, GraphicsPlugin, HdrForwardPlugin,
    HdrProceduralSkyConfig, TextPlugin, ViewportRenderPlugin, WindowPlugin,
};
use replicant::scene::{
    Camera, DirectionalLight, FrameLightingStaging, PointLight, Projection, SceneEnvironment,
    SpawnGltfOptions, SpotLight, Transform, spawn_gltf_scene, spawn_spatial,
};
use replicant::{Quat, Vec3};

struct CliArgs {
    file: Option<PathBuf>,
    headless: bool,
    max_frames: Option<u64>,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut file = None;
    let mut headless = false;
    let mut max_frames = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--file" | "-f" => {
                let p = args
                    .next()
                    .ok_or_else(|| "missing path after --file".to_string())?;
                file = Some(PathBuf::from(p));
            }
            "--headless" => headless = true,
            "--max-frames" => {
                let n = args
                    .next()
                    .ok_or_else(|| "missing integer after --max-frames".to_string())?;
                max_frames = Some(
                    n.parse::<u64>()
                        .map_err(|_| format!("invalid --max-frames value '{n}'"))?,
                );
            }
            "--help" | "-h" => {
                println!(
                    "Usage: gltf_viewer [--file <path.glb|path.gltf>] [--headless] [--max-frames <N>]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    Ok(CliArgs {
        file,
        headless,
        max_frames,
    })
}

/// Builds a self-contained procedural `.glb` showcase with two PBR materials (metallic gold
/// and matte cyan) arranged in a parent-child hierarchy so the viewer runs out of the box.
fn build_demo_pbr_glb() -> Vec<u8> {
    let cube = primitives::unit_cube();
    let mut bin = Vec::new();

    let pos_offset = bin.len();
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for v in &cube.vertices {
        for i in 0..3 {
            min[i] = min[i].min(v.position[i]);
            max[i] = max[i].max(v.position[i]);
            bin.extend_from_slice(&v.position[i].to_le_bytes());
        }
    }
    let pos_len = bin.len() - pos_offset;

    let norm_offset = bin.len();
    for v in &cube.vertices {
        for f in v.normal {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let norm_len = bin.len() - norm_offset;

    let uv_offset = bin.len();
    for v in &cube.vertices {
        for f in v.uv {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let uv_len = bin.len() - uv_offset;

    let idx_offset = bin.len();
    let indices = cube.indices.as_ref().unwrap();
    for &idx in indices {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    let idx_len = bin.len() - idx_offset;
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let v_count = cube.vertices.len();
    let i_count = indices.len();

    let json = format!(
        r#"{{
            "asset": {{ "version": "2.0" }},
            "scene": 0,
            "scenes": [{{ "name": "pbr_showcase", "nodes": [0, 2] }}],
            "nodes": [
                {{ "name": "gold_center", "mesh": 0, "children": [1] }},
                {{ "name": "cyan_satellite", "translation": [1.8, 0.4, 0.0], "scale": [0.45, 0.45, 0.45], "mesh": 1 }},
                {{ "name": "shadow_floor", "translation": [0.0, -1.25, 0.0], "scale": [8.0, 0.2, 8.0], "mesh": 1 }}
            ],
            "materials": [
                {{
                    "name": "gold_pbr",
                    "pbrMetallicRoughness": {{
                        "baseColorFactor": [0.95, 0.72, 0.25, 1.0],
                        "metallicFactor": 0.9,
                        "roughnessFactor": 0.25
                    }}
                }},
                {{
                    "name": "cyan_matte",
                    "pbrMetallicRoughness": {{
                        "baseColorFactor": [0.18, 0.65, 0.88, 1.0],
                        "metallicFactor": 0.1,
                        "roughnessFactor": 0.75
                    }}
                }}
            ],
            "meshes": [
                {{
                    "name": "center_cube",
                    "primitives": [{{
                        "attributes": {{ "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 }},
                        "indices": 3,
                        "material": 0
                    }}]
                }},
                {{
                    "name": "satellite_cube",
                    "primitives": [{{
                        "attributes": {{ "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 }},
                        "indices": 3,
                        "material": 1
                    }}]
                }}
            ],
            "accessors": [
                {{ "bufferView": 0, "componentType": 5126, "count": {v_count}, "type": "VEC3", "min": [{}, {}, {}], "max": [{}, {}, {}] }},
                {{ "bufferView": 1, "componentType": 5126, "count": {v_count}, "type": "VEC3" }},
                {{ "bufferView": 2, "componentType": 5126, "count": {v_count}, "type": "VEC2" }},
                {{ "bufferView": 3, "componentType": 5125, "count": {i_count}, "type": "SCALAR" }}
            ],
            "bufferViews": [
                {{ "buffer": 0, "byteOffset": {pos_offset}, "byteLength": {pos_len} }},
                {{ "buffer": 0, "byteOffset": {norm_offset}, "byteLength": {norm_len} }},
                {{ "buffer": 0, "byteOffset": {uv_offset}, "byteLength": {uv_len} }},
                {{ "buffer": 0, "byteOffset": {idx_offset}, "byteLength": {idx_len} }}
            ],
            "buffers": [{{ "byteLength": {} }}]
        }}"#,
        min[0],
        min[1],
        min[2],
        max[0],
        max[1],
        max[2],
        bin.len()
    );

    let mut json_bytes = json.into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}

struct ViewerState {
    started_at: Instant,
    target_asset: GltfAssetId,
    spawned_root: Option<Entity>,
    ready_to_spawn: bool,
    label: String,
    headless_rendered_frames: u64,
}

fn observe_gltf_events_system(
    mut events: EventReader<GltfLoadEvent>,
    mut state: ResMut<ViewerState>,
) {
    for ev in events.read() {
        match ev {
            GltfLoadEvent::Loaded { id, path } if *id == state.target_asset => {
                println!("Loaded glTF asset '{path}' ({id:?}).");
                state.ready_to_spawn = true;
            }
            GltfLoadEvent::Failed { id, path, error } if *id == state.target_asset => {
                eprintln!("Failed to load glTF asset '{path}': {error}");
            }
            _ => {}
        }
    }
}

fn maybe_spawn_loaded_scene_system(world: &mut World) {
    let should_spawn = world
        .resource::<ViewerState>()
        .is_some_and(|s| s.ready_to_spawn && s.spawned_root.is_none());
    if !should_spawn {
        return;
    }

    let target = world.resource::<ViewerState>().unwrap().target_asset;
    let loaded = world
        .resource::<GltfLoader>()
        .and_then(|l| l.get(target))
        .cloned();

    if let Some(loaded) = loaded
        && let Some(spawned) = spawn_gltf_scene(world, &loaded, &SpawnGltfOptions::default())
    {
        println!(
            "Spawned glTF scene: {} node(s), {} total entities.",
            spawned.node_entities.len(),
            spawned.all_entities.len()
        );
        world.resource_mut::<ViewerState>().unwrap().spawned_root = Some(spawned.root);
    }
}

fn spin_root_system(state: Res<ViewerState>, mut transforms: QueryView<&mut Transform>) {
    let Some(root) = state.spawned_root else {
        return;
    };
    let elapsed = state.started_at.elapsed().as_secs_f32();
    if let Some(tf) = transforms.get(root) {
        tf.rotation = Quat::from_rotation_y(elapsed * 0.7);
    }
}

fn render_hdr_offscreen_system(
    mut engine: NonSendMut<GraphicsEngine>,
    hdr_pipeline: NonSendMut<HdrForwardPipeline>,
    compiled: Res<CompiledFrameDrawLists>,
    env: Res<SceneEnvironment>,
    lighting_staging: Res<FrameLightingStaging>,
    mut state: ResMut<ViewerState>,
) -> Result<(), RhiError> {
    let cluster_inputs = lighting_staging.cluster_cull_inputs();
    let skybox_inputs = lighting_staging.skybox_inputs(&env);
    engine.execute_frame(|graph| {
        let color =
            graph.create_color_target("gltf_viewer_offscreen", 256, 256, TextureFormat::Rgba8Unorm);
        hdr_pipeline.record_graph_full(
            graph,
            color,
            (256, 256),
            &compiled,
            cluster_inputs.as_ref(),
            skybox_inputs.as_ref(),
        );
    })?;
    state.headless_rendered_frames += 1;
    Ok(())
}

fn spawn_viewer_scene_system(world: &mut World) {
    let aspect = world
        .non_send_resource::<ViewportSurface>()
        .map_or(16.0 / 9.0, |vp| {
            let (w, h) = vp.dimensions();
            (w.max(1) as f32) / (h.max(1) as f32)
        });

    let cam_entity = spawn_spatial(
        world,
        Transform::from_xyz(0.0, 1.5, 4.5).looking_at(Vec3::ZERO, Vec3::Y),
    );
    world
        .add_component(
            cam_entity,
            Camera::perspective(60.0_f32.to_radians(), aspect, 0.1, 200.0),
        )
        .unwrap();

    let sun_dir = Vec3::new(0.5, 1.0, 0.4).normalize();
    let shadow_tf = Transform::from_translation(sun_dir * 8.0).looking_at(Vec3::ZERO, Vec3::Y);
    let shadow_entity = spawn_spatial(world, shadow_tf);
    world
        .add_component(
            shadow_entity,
            Camera {
                view_id: SHADOW_VIEW_ID,
                projection: Projection::Orthographic {
                    half_height: 4.5,
                    near: 0.5,
                    far: 25.0,
                },
                aspect_ratio: 1.0,
                phases: DrawPhaseMask::SHADOW,
                ..Camera::default()
            },
        )
        .unwrap();
    world
        .add_component(
            shadow_entity,
            DirectionalLight::new([1.0, 0.96, 0.90], 3.0).with_shadow_params(0.0025, 0.85, 25.0),
        )
        .unwrap();

    let warm_pt = spawn_spatial(world, Transform::from_xyz(-2.4, 1.4, 1.8));
    world
        .add_component(warm_pt, PointLight::new([1.0, 0.55, 0.22], 14.0, 12.0))
        .unwrap();

    let cool_spot = spawn_spatial(
        world,
        Transform::from_xyz(2.8, 2.6, -2.0).looking_at(Vec3::ZERO, Vec3::Y),
    );
    world
        .add_component(
            cool_spot,
            SpotLight::new(
                [0.25, 0.65, 1.0],
                22.0,
                16.0,
                18.0_f32.to_radians(),
                38.0_f32.to_radians(),
            ),
        )
        .unwrap();
}

fn main() -> Result<(), String> {
    let cli = parse_args()?;
    let sun_dir = Vec3::new(0.5, 1.0, 0.4).normalize();

    let (vfs_path, label, mount_backend): (VfsPath, String, Arc<dyn replicant::io::MountBackend>) =
        if let Some(file_path) = &cli.file {
            let abs = std::fs::canonicalize(file_path)
                .map_err(|e| format!("failed to resolve '{}': {e}", file_path.display()))?;
            let dir = abs
                .parent()
                .ok_or_else(|| format!("file '{}' has no parent directory", abs.display()))?;
            let file_name = abs
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| format!("invalid UTF-8 file name '{}'", abs.display()))?;
            let backend = NativeFsBackend::new_read_only(dir).map_err(|e| e.to_string())?;
            let path = VfsPath::new(file_name).map_err(|e| e.to_string())?;
            (path, file_path.display().to_string(), Arc::new(backend))
        } else {
            let backend = MemoryBackend::new_read_only()
                .with_file("demo/pbr_showcase.glb", build_demo_pbr_glb())
                .map_err(|e| e.to_string())?;
            (
                VfsPath::new("demo/pbr_showcase.glb").unwrap(),
                "embedded PBR showcase".to_string(),
                Arc::new(backend),
            )
        };

    let hdr_plugin = if cli.headless {
        HdrForwardPlugin {
            pipeline_config: HdrForwardPipelineConfig {
                shadow_map_resolution: 512,
                ..HdrForwardPipelineConfig::default()
            },
            procedural_sky: Some(HdrProceduralSkyConfig {
                sky: ProceduralSkyDesc {
                    sun_direction: sun_dir,
                    ..ProceduralSkyDesc::default()
                },
                bake: IblBakeConfig {
                    env_cubemap_size: 128,
                    irradiance_size: 16,
                    prefilter_size: 64,
                    prefilter_mip_levels: 4,
                    prefilter_samples: 32,
                    brdf_lut_size: 128,
                },
            }),
            headless_target_format: TextureFormat::Rgba8Unorm,
            headless_dimensions: (256, 256),
        }
    } else {
        HdrForwardPlugin {
            procedural_sky: Some(HdrProceduralSkyConfig {
                sky: ProceduralSkyDesc {
                    sun_direction: sun_dir,
                    ..ProceduralSkyDesc::default()
                },
                bake: IblBakeConfig::default(),
            }),
            ..HdrForwardPlugin::default()
        }
    };

    let mut plugins = DefaultPlugins
        .disable::<ViewportRenderPlugin>()
        .add(hdr_plugin);

    if cli.headless {
        plugins = plugins
            .set(WindowPlugin::disabled())
            .set(GraphicsPlugin::headless(GraphicsConfig {
                application_name: "replicant_gltf_viewer_headless".to_string(),
                enable_validation: false,
                ..GraphicsConfig::default()
            }))
            .set(GltfPlugin::inline());
    } else {
        let mut win = WindowPlugin::with_title(format!("Replicant glTF Viewer — {label}"));
        win.max_frames = cli.max_frames;
        plugins = plugins
            .set(win)
            .set(GraphicsPlugin {
                config: GraphicsConfig {
                    application_name: "replicant_gltf_viewer".to_string(),
                    present_mode: PresentMode::Fifo,
                    ..GraphicsConfig::default()
                },
                headless: false,
            })
            .add(TextPlugin::default())
            .add(ConsolePlugin {
                echo_logs_to_stderr: true,
                ..ConsolePlugin::default()
            });
    }

    let mut app = App::new();
    app.add_plugins(plugins);

    app.world()
        .resource::<FileSystem>()
        .unwrap()
        .mount(StorageDomain::Assets, 0, mount_backend);

    let asset_id = {
        let mut loader = app.world_mut().remove_resource::<GltfLoader>().unwrap();
        let id = loader.load(
            app.world().resource::<FileSystem>().unwrap(),
            StorageDomain::Assets,
            vfs_path,
            IoPriority::Critical,
        );
        app.insert_resource(loader);
        id
    };

    app.insert_resource(ViewerState {
        started_at: Instant::now(),
        target_asset: asset_id,
        spawned_root: None,
        ready_to_spawn: false,
        label,
        headless_rendered_frames: 0,
    })
    .add_systems(ScheduleLabel::Startup, spawn_viewer_scene_system)
    .add_systems(
        ScheduleLabel::PostUpdate,
        (observe_gltf_events_system, maybe_spawn_loaded_scene_system)
            .chain()
            .after(PostUpdateSet::AssetCommit)
            .before(PostUpdateSet::TransformPropagate),
    )
    .add_systems(
        ScheduleLabel::Update,
        spin_root_system.in_set(UpdateSet::Gameplay),
    );

    if cli.headless {
        let frames = cli.max_frames.unwrap_or(3);
        app.world_mut()
            .resource_mut::<AppControl>()
            .unwrap()
            .max_frames = Some(frames);
        app.add_systems(
            ScheduleLabel::Render,
            render_hdr_offscreen_system.in_set(RenderSet::Submit),
        )
        .add_systems(ScheduleLabel::Shutdown, |state: Res<ViewerState>| {
            println!(
                "Headless gltf_viewer rendered {} Clustered Forward+ HDR/IBL frame(s) of {}.",
                state.headless_rendered_frames, state.label
            );
        });
    }

    app.run().map_err(|e| e.to_string())
}
