//! Async glTF 2.0 / GLB viewer example for Replicant.
//!
//! Demonstrates the full end-to-end pipeline:
//! 1. `replicant_io` async VFS reads (`NativeFsBackend` for `--file <path>`, or an in-memory
//!    procedural PBR `.glb` demo scene when no `--file` is passed).
//! 2. `replicant_gltf` off-main-thread CPU decode -> main-thread GPU upload into
//!    `TextureRegistry`, `SamplerCache`, `MaterialRegistry` (metallic-roughness PBR), and
//!    `MeshRegistry`.
//! 3. `spawn_gltf_scene` instantiating the glTF node tree as `Transform` + `GlobalTransform`
//!    + `Parent` + `Children` + `MeshRenderer` entities.
//! 4. `propagate_transforms_system` -> `extract_scene_system` -> `upload_frame_instances_system`
//!    -> `compile_scene_draw_lists_system` -> `render_viewport_draw_lists_system`.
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

use replicant::cerberus::ecs::{Entity, QueryView};
use replicant::cerberus::events::EventReader;
use replicant::cerberus::scheduler::{NonSendMut, Res, ResMut};
use replicant::gfx::{
    CompiledFrameDrawLists, DrawPhaseMask, FrameInstanceBufferPool, FrameSceneLightingPool,
    GraphicsConfig, GraphicsEngine, HdrForwardPipeline, HdrForwardPipelineConfig, IblBakeConfig,
    IblBaker, MaterialRegistry, MeshRegistry, PresentMode, ProceduralSkyDesc,
    RhiError, SHADOW_VIEW_ID, SurfaceFrameStatus, TextureFormat, TextureRegistry, ViewportSurface,
    primitives,
};
use replicant::gltf::{
    GltfAssetId, GltfLoadEvent, GltfLoader, GltfUploadContext, poll_gltf_io_system,
    upload_gltf_assets_system,
};
use replicant::io::{IoPriority, MemoryBackend, NativeFsBackend, StorageDomain, VfsPath};
use replicant::platform::{ActionMap, InputBinding, KeyCode, LogicalSize, Platform, WindowDesc};
use replicant::runtime::{
    EngineRuntime, FrameControl, check_quit_action_system, clear_draw_lists_system,
    handle_window_events_system, poll_io_completions_system, pump_platform_events_system,
};
use replicant::scene::{
    Camera, DirectionalLight, FrameLightingStaging, PointLight, Projection,
    SceneEnvironment, SpawnGltfOptions, SpotLight, Transform, compile_scene_draw_lists_system,
    extract_lighting_system, extract_scene_system, propagate_transforms_system, spawn_gltf_scene,
    spawn_spatial, sync_camera_aspect_system, upload_frame_instances_system,
    upload_frame_lighting_system,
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
        min[0], min[1], min[2], max[0], max[1], max[2], bin.len()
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

fn spin_root_system(state: Res<ViewerState>, mut transforms: QueryView<&mut Transform>) {
    let Some(root) = state.spawned_root else {
        return;
    };
    let elapsed = state.started_at.elapsed().as_secs_f32();
    if let Some(tf) = transforms.get(root) {
        tf.rotation = Quat::from_rotation_y(elapsed * 0.7);
    }
}

fn main() -> Result<(), String> {
    let cli = parse_args()?;

    let mut runtime = EngineRuntime::new(None);
    let (vfs_path, label) = if let Some(file_path) = &cli.file {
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
        runtime
            .file_system()
            .mount(StorageDomain::Assets, 0, Arc::new(backend));
        let path = VfsPath::new(file_name).map_err(|e| e.to_string())?;
        (path, file_path.display().to_string())
    } else {
        let backend = MemoryBackend::new_read_only()
            .with_file("demo/pbr_showcase.glb", build_demo_pbr_glb())
            .map_err(|e| e.to_string())?;
        runtime
            .file_system()
            .mount(StorageDomain::Assets, 0, Arc::new(backend));
        (
            VfsPath::new("demo/pbr_showcase.glb").unwrap(),
            "embedded PBR showcase".to_string(),
        )
    };

    let mut loader = if cli.headless {
        GltfLoader::new_inline()
    } else {
        GltfLoader::new()
    };
    let asset_id = loader.load(
        runtime.file_system(),
        StorageDomain::Assets,
        vfs_path,
        IoPriority::Critical,
    );
    runtime.world_mut().insert_resource(loader);
    runtime.world_mut().insert_resource(ViewerState {
        started_at: Instant::now(),
        target_asset: asset_id,
        spawned_root: None,
        ready_to_spawn: false,
    });

    if cli.headless {
        return run_headless(runtime, cli.max_frames.unwrap_or(3), &label);
    }

    run_windowed(runtime, cli.max_frames, &label)
}

fn spawn_viewer_lights_and_shadow_camera(
    runtime: &mut EngineRuntime,
    sun_direction_toward_light: Vec3,
) {
    let sun_dir = sun_direction_toward_light.normalize_or(Vec3::Y);
    let shadow_tf = Transform::from_translation(sun_dir * 8.0).looking_at(Vec3::ZERO, Vec3::Y);
    let shadow_cam = Camera {
        view_id: SHADOW_VIEW_ID,
        projection: Projection::Orthographic {
            half_height: 4.5,
            near: 0.5,
            far: 25.0,
        },
        aspect_ratio: 1.0,
        phases: DrawPhaseMask::SHADOW,
        ..Camera::default()
    };
    let shadow_entity = spawn_spatial(runtime.world_mut(), shadow_tf);
    runtime
        .world_mut()
        .add_component(shadow_entity, shadow_cam)
        .unwrap();
    // Primary shadow-casting directional sun (shines along shadow_tf.forward()).
    runtime
        .world_mut()
        .add_component(
            shadow_entity,
            DirectionalLight::new([1.0, 0.96, 0.90], 3.0).with_shadow_params(0.0025, 0.85, 25.0),
        )
        .unwrap();

    // Warm punctual point light near the scene.
    let warm_pt = spawn_spatial(runtime.world_mut(), Transform::from_xyz(-2.4, 1.4, 1.8));
    runtime
        .world_mut()
        .add_component(warm_pt, PointLight::new([1.0, 0.55, 0.22], 14.0, 12.0))
        .unwrap();

    // Cool rim spot light aimed at the origin.
    let cool_spot = spawn_spatial(
        runtime.world_mut(),
        Transform::from_xyz(2.8, 2.6, -2.0).looking_at(Vec3::ZERO, Vec3::Y),
    );
    runtime
        .world_mut()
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

fn render_hdr_viewport_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut viewport: NonSendMut<ViewportSurface>,
    hdr_pipeline: NonSendMut<HdrForwardPipeline>,
    draw_lists: Res<CompiledFrameDrawLists>,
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
        hdr_pipeline.record_graph_full(
            graph,
            backbuffer,
            dimensions,
            &draw_lists,
            cluster_inputs.as_ref(),
            skybox_inputs.as_ref(),
        );
    })?;
    frame.last_frame_status = Some(status);
    if let SurfaceFrameStatus::Presented { frame_number } = status {
        frame.frame_number = frame_number;
        frame.presented_frames += 1;
    }
    Ok(())
}

fn run_headless(mut runtime: EngineRuntime, frames: u64, label: &str) -> Result<(), String> {
    let mut engine = GraphicsEngine::new(GraphicsConfig {
        application_name: "replicant_gltf_viewer_headless".to_string(),
        enable_validation: false,
        ..GraphicsConfig::default()
    })
    .map_err(|e| e.to_string())?;

    let hdr_pipeline = HdrForwardPipeline::new(
        &mut engine,
        TextureFormat::Rgba8Unorm,
        HdrForwardPipelineConfig {
            shadow_map_resolution: 512,
            ..HdrForwardPipelineConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;

    let sun_dir = Vec3::new(0.5, 1.0, 0.4).normalize();
    let ibl_baker = IblBaker::new(&mut engine).map_err(|e| e.to_string())?;
    let ibl_env = ibl_baker
        .bake_procedural_sky(
            &mut engine,
            &ProceduralSkyDesc {
                sun_direction: sun_dir,
                ..ProceduralSkyDesc::default()
            },
            IblBakeConfig {
                env_cubemap_size: 128,
                irradiance_size: 16,
                prefilter_size: 64,
                prefilter_mip_levels: 4,
                prefilter_samples: 32,
                brdf_lut_size: 128,
            },
        )
        .map_err(|e| e.to_string())?;
    ibl_baker.retire(&mut engine).map_err(|e| e.to_string())?;

    spawn_viewer_lights_and_shadow_camera(&mut runtime, sun_dir);
    runtime
        .world_mut()
        .resource_mut::<SceneEnvironment>()
        .unwrap()
        .apply_ibl(&ibl_env);
    {
        let staging = runtime
            .world_mut()
            .resource_mut::<FrameLightingStaging>()
            .unwrap();
        staging.set_shadow_map(
            hdr_pipeline.shadow_map_bindless(),
            hdr_pipeline.shadow_sampler_bindless(),
        );
        staging.set_cluster_grid(
            hdr_pipeline.cluster_grid_bindless(),
            hdr_pipeline.cluster_indices_bindless(),
            hdr_pipeline.cluster_dims(),
        );
        staging.viewport_dimensions = (256, 256);
    }

    let lighting_pool = FrameSceneLightingPool::new(&mut engine, Some("viewer_lighting"))
        .map_err(|e| e.to_string())?;
    let initial_scene_buf = lighting_pool.current_bindless_index();

    let mut upload_ctx = GltfUploadContext::for_viewport(
        TextureFormat::Rgba16Float,
        Some(TextureFormat::Depth32Float),
    );
    upload_ctx.config.scene_lighting_buffer = initial_scene_buf;
    upload_ctx.config.output_linear_hdr = true;
    upload_ctx.config.cast_shadows = true;

    let inst_pool = FrameInstanceBufferPool::new(&mut engine, 1, 64, Some("viewer_instances"))
        .map_err(|e| e.to_string())?;

    runtime.attach_headless(engine);
    runtime.world_mut().insert_resource(upload_ctx);
    runtime.world_mut().insert_resource(MeshRegistry::new());
    runtime.world_mut().insert_resource(MaterialRegistry::new());
    runtime.world_mut().insert_resource(TextureRegistry::new());
    runtime.world_mut().insert_resource(inst_pool);
    runtime.world_mut().insert_resource(lighting_pool);

    let cam_entity = spawn_spatial(
        runtime.world_mut(),
        Transform::from_xyz(0.0, 1.5, 4.5).looking_at(Vec3::ZERO, Vec3::Y),
    );
    runtime
        .world_mut()
        .add_component(
            cam_entity,
            Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0),
        )
        .unwrap();

    let mut builder = runtime.schedule_builder("gltf_viewer_headless");
    let poll_io = builder.add_system(poll_io_completions_system);
    let poll_gltf = builder.add_system(poll_gltf_io_system);
    let upload_gltf = builder.add_system(upload_gltf_assets_system);
    let observe = builder.add_system(observe_gltf_events_system);
    let spin = builder.add_system(spin_root_system);
    let clear = builder.add_system(clear_draw_lists_system);
    let propagate = builder.add_system(propagate_transforms_system);
    let extract = builder.add_system(extract_scene_system);
    let extract_lights = builder.add_system(extract_lighting_system);
    let upload_inst = builder.add_system(upload_frame_instances_system);
    let upload_lights = builder.add_system(upload_frame_lighting_system);
    let compile = builder.add_system(compile_scene_draw_lists_system);

    builder
        .before(poll_io, poll_gltf)
        .before(poll_gltf, upload_gltf)
        .before(upload_gltf, observe)
        .before(spin, propagate)
        .before(clear, extract)
        .before(propagate, extract)
        .before(propagate, extract_lights)
        .before(extract, upload_inst)
        .before(extract_lights, upload_lights)
        .before(upload_inst, compile);

    let mut schedule = builder.build().map_err(|e| e.to_string())?;

    let mut rendered_frames = 0u64;
    for _ in 0..frames {
        runtime.step(&mut schedule).map_err(|e| e.to_string())?;
        maybe_spawn_loaded_scene(&mut runtime);

        let cluster_inputs = runtime
            .world()
            .resource::<FrameLightingStaging>()
            .unwrap()
            .cluster_cull_inputs();
        let skybox_inputs = {
            let env = runtime.world().resource::<SceneEnvironment>().unwrap();
            runtime
                .world()
                .resource::<FrameLightingStaging>()
                .unwrap()
                .skybox_inputs(env)
        };

        let mut engine = runtime
            .world_mut()
            .remove_non_send_resource::<GraphicsEngine>()
            .unwrap();
        {
            let compiled = runtime
                .world()
                .resource::<CompiledFrameDrawLists>()
                .unwrap();
            engine
                .execute_frame(|graph| {
                    let color = graph.create_color_target(
                        "gltf_viewer_offscreen",
                        256,
                        256,
                        TextureFormat::Rgba8Unorm,
                    );
                    hdr_pipeline.record_graph_full(
                        graph,
                        color,
                        (256, 256),
                        compiled,
                        cluster_inputs.as_ref(),
                        skybox_inputs.as_ref(),
                    );
                })
                .map_err(|e| e.to_string())?;
        }
        runtime.world_mut().insert_non_send_resource(engine);
        rendered_frames += 1;
    }

    if let Some(engine) = runtime
        .world_mut()
        .non_send_resource_mut::<GraphicsEngine>()
    {
        let _ = hdr_pipeline.retire(engine);
        let _ = ibl_env.retire(engine);
    }
    retire_viewer_resources(&mut runtime);
    runtime.shutdown_headless()?;
    println!(
        "Headless gltf_viewer rendered {rendered_frames} Clustered Forward+ HDR/IBL frame(s) of {label}."
    );
    Ok(())
}

fn run_windowed(
    mut runtime: EngineRuntime,
    max_frames: Option<u64>,
    label: &str,
) -> Result<(), String> {
    let mut platform = Platform::new_native().map_err(|e| e.to_string())?;
    let window_id = platform
        .create_window(&WindowDesc {
            title: format!("Replicant glTF Viewer — {label}"),
            logical_size: LogicalSize::new(1280.0, 720.0),
            ..WindowDesc::default()
        })
        .map_err(|e| e.to_string())?;
    let (mut engine, viewport) = {
        let surface_target = platform
            .surface_target(window_id)
            .map_err(|e| e.to_string())?;
        let extent = surface_target.physical_extent;
        GraphicsEngine::new_with_surface(
            GraphicsConfig {
                application_name: "replicant_gltf_viewer".to_string(),
                present_mode: PresentMode::Fifo,
                ..GraphicsConfig::default()
            },
            &surface_target,
            extent.width,
            extent.height,
        )
        .map_err(|e| e.to_string())?
    };
    let (vw, vh) = viewport.dimensions();
    let aspect = (vw.max(1) as f32) / (vh.max(1) as f32);
    let swapchain_format = viewport.format();
    let depth_format = Some(TextureFormat::Depth32Float);

    let hdr_pipeline = HdrForwardPipeline::new(
        &mut engine,
        swapchain_format,
        HdrForwardPipelineConfig::default(),
    )
    .map_err(|e| e.to_string())?;

    let sun_dir = Vec3::new(0.5, 1.0, 0.4).normalize();
    let ibl_baker = IblBaker::new(&mut engine).map_err(|e| e.to_string())?;
    let ibl_env = ibl_baker
        .bake_procedural_sky(
            &mut engine,
            &ProceduralSkyDesc {
                sun_direction: sun_dir,
                ..ProceduralSkyDesc::default()
            },
            IblBakeConfig::default(),
        )
        .map_err(|e| e.to_string())?;
    ibl_baker.retire(&mut engine).map_err(|e| e.to_string())?;

    spawn_viewer_lights_and_shadow_camera(&mut runtime, sun_dir);
    runtime
        .world_mut()
        .resource_mut::<SceneEnvironment>()
        .unwrap()
        .apply_ibl(&ibl_env);
    {
        let staging = runtime
            .world_mut()
            .resource_mut::<FrameLightingStaging>()
            .unwrap();
        staging.set_shadow_map(
            hdr_pipeline.shadow_map_bindless(),
            hdr_pipeline.shadow_sampler_bindless(),
        );
        staging.set_cluster_grid(
            hdr_pipeline.cluster_grid_bindless(),
            hdr_pipeline.cluster_indices_bindless(),
            hdr_pipeline.cluster_dims(),
        );
        staging.viewport_dimensions = (vw.max(1), vh.max(1));
    }

    let lighting_pool = FrameSceneLightingPool::new(&mut engine, Some("viewer_lighting"))
        .map_err(|e| e.to_string())?;
    let initial_scene_buf = lighting_pool.current_bindless_index();

    let mut upload_ctx = GltfUploadContext::for_viewport(TextureFormat::Rgba16Float, depth_format);
    upload_ctx.config.scene_lighting_buffer = initial_scene_buf;
    upload_ctx.config.output_linear_hdr = true;
    upload_ctx.config.cast_shadows = true;

    let inst_pool = FrameInstanceBufferPool::new(&mut engine, 1, 128, Some("viewer_instances"))
        .map_err(|e| e.to_string())?;

    {
        let actions = runtime.world_mut().resource_mut::<ActionMap>().unwrap();
        actions.bind_action("quit", InputBinding::Key(KeyCode::Escape));
    }

    runtime.world_mut().insert_resource(upload_ctx);
    runtime.world_mut().insert_resource(MeshRegistry::new());
    runtime.world_mut().insert_resource(MaterialRegistry::new());
    runtime.world_mut().insert_resource(TextureRegistry::new());
    runtime.world_mut().insert_resource(inst_pool);
    runtime.world_mut().insert_resource(lighting_pool);
    runtime.world_mut().insert_non_send_resource(hdr_pipeline);

    let cam_entity = spawn_spatial(
        runtime.world_mut(),
        Transform::from_xyz(0.0, 1.5, 4.5).looking_at(Vec3::ZERO, Vec3::Y),
    );
    runtime
        .world_mut()
        .add_component(
            cam_entity,
            Camera::perspective(60.0_f32.to_radians(), aspect, 0.1, 200.0),
        )
        .unwrap();

    runtime.attach_windowed(platform, engine, viewport, window_id, max_frames);

    let mut builder = runtime.schedule_builder("gltf_viewer_windowed");
    let pump = builder.add_system(pump_platform_events_system);
    let handle_window = builder.add_system(handle_window_events_system);
    let sync_aspect = builder.add_system(sync_camera_aspect_system);
    let check_quit = builder.add_system(check_quit_action_system);
    let poll_io = builder.add_system(poll_io_completions_system);
    let poll_gltf = builder.add_system(poll_gltf_io_system);
    let upload_gltf = builder.add_system(upload_gltf_assets_system);
    let observe = builder.add_system(observe_gltf_events_system);
    let spin = builder.add_system(spin_root_system);
    let clear = builder.add_system(clear_draw_lists_system);
    let propagate = builder.add_system(propagate_transforms_system);
    let extract = builder.add_system(extract_scene_system);
    let extract_lights = builder.add_system(extract_lighting_system);
    let upload_inst = builder.add_system(upload_frame_instances_system);
    let upload_lights = builder.add_system(upload_frame_lighting_system);
    let compile = builder.add_system(compile_scene_draw_lists_system);
    let render = builder.add_system(render_hdr_viewport_system);

    builder
        .before(pump, handle_window)
        .before(pump, sync_aspect)
        .before(pump, check_quit)
        .before(poll_io, poll_gltf)
        .before(poll_gltf, upload_gltf)
        .before(upload_gltf, observe)
        .before(spin, propagate)
        .before(clear, extract)
        .before(propagate, extract)
        .before(propagate, extract_lights)
        .before(sync_aspect, extract)
        .before(sync_aspect, extract_lights)
        .before(extract, upload_inst)
        .before(extract_lights, upload_lights)
        .before(upload_inst, compile)
        .before(handle_window, render)
        .before(check_quit, render)
        .before(upload_lights, render)
        .before(compile, render);

    let mut schedule = builder.build().map_err(|e| e.to_string())?;

    while runtime.is_running() {
        runtime.step(&mut schedule).map_err(|e| e.to_string())?;
        maybe_spawn_loaded_scene(&mut runtime);
    }

    if let Some(hdr_pipeline) = runtime
        .world_mut()
        .remove_non_send_resource::<HdrForwardPipeline>()
        && let Some(engine) = runtime
            .world_mut()
            .non_send_resource_mut::<GraphicsEngine>()
    {
        let _ = hdr_pipeline.retire(engine);
        let _ = ibl_env.retire(engine);
    }
    retire_viewer_resources(&mut runtime);
    runtime.shutdown_windowed()?;
    Ok(())
}

fn maybe_spawn_loaded_scene(runtime: &mut EngineRuntime) {
    let should_spawn = {
        let state = runtime.world().resource::<ViewerState>().unwrap();
        state.ready_to_spawn && state.spawned_root.is_none()
    };
    if !should_spawn {
        return;
    }

    let target = runtime.world().resource::<ViewerState>().unwrap().target_asset;
    let loaded = runtime
        .world()
        .resource::<GltfLoader>()
        .and_then(|l| l.get(target))
        .cloned();

    if let Some(loaded) = loaded
        && let Some(spawned) =
            spawn_gltf_scene(runtime.world_mut(), &loaded, &SpawnGltfOptions::default())
    {
        println!(
            "Spawned glTF scene: {} node(s), {} total entities.",
            spawned.node_entities.len(),
            spawned.all_entities.len()
        );
        let state = runtime.world_mut().resource_mut::<ViewerState>().unwrap();
        state.spawned_root = Some(spawned.root);
    }
}

fn retire_viewer_resources(runtime: &mut EngineRuntime) {
    let mut loader = runtime.world_mut().remove_resource::<GltfLoader>();
    let mut meshes = runtime.world_mut().remove_resource::<MeshRegistry>();
    let mut materials = runtime.world_mut().remove_resource::<MaterialRegistry>();
    let mut textures = runtime.world_mut().remove_resource::<TextureRegistry>();
    let mut upload_ctx = runtime.world_mut().remove_resource::<GltfUploadContext>();
    let inst_pool = runtime
        .world_mut()
        .remove_resource::<FrameInstanceBufferPool>();
    let lighting_pool = runtime
        .world_mut()
        .remove_resource::<FrameSceneLightingPool>();

    if let Some(engine) = runtime
        .world_mut()
        .non_send_resource_mut::<GraphicsEngine>()
    {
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
        if let Some(p) = inst_pool {
            let _ = p.retire(engine);
        }
        if let Some(lp) = lighting_pool {
            let _ = lp.retire(engine);
        }
    }
}
