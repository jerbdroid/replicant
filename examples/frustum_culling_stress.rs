//! Frustum culling stress test & benchmark example for Replicant.
//!
//! Spawns a large 3D field of meshes (default: 10,000) surrounding a sweeping camera and
//! exercises Replicant's full 4-phase frustum culling pipeline:
//! - Phase 1: Gribb–Hartmann `[0, 1]` NDC `Frustum` culling against `MeshData::bounds` AABBs.
//! - Phase 2: Cached `WorldBounds` (`update_world_bounds_system`) + OBB-vs-frustum refinement
//!   on straddling rotated objects.
//! - Phase 3: 4-wide SIMD `FrustumSoa` batch classification + parallel chunked extraction on
//!   Cerberus `TaskPool` via `DrawListShard`s.
//! - Phase 4: Hierarchical clustered 4-ary BVH (`ClusteredBvh4` / `SceneSpatialIndex`) with
//!   Morton LBVH construction, frontier-parallel traversal, `Inside` early-accept, and
//!   plane-mask propagation so 1M–10M objects aren't tested O(N) every frame.
//!
//! Controls (windowed mode):
//!   - `C`: toggle frustum culling ON/OFF live
//!   - `H`: toggle hierarchical BVH4 vs flat SIMD culling live
//!   - `Escape`: quit
//!
//! Run with Cargo:
//!   cargo run --release --example frustum_culling_stress
//!   cargo run --release --example frustum_culling_stress -- --uncapped --count 50000 --trace
//!   cargo run --release --example frustum_culling_stress -- --headless --count 50000 --max-frames 20
//!   cargo run --release --example frustum_culling_stress -- --cull-only --count 1000000 --max-frames 10
//!
//! Run with Bazel:
//!   bazel run //:frustum_culling_stress_example -- --headless --count 10000 --max-frames 10

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use replicant::cerberus::ecs::{Entity, QueryView};
use replicant::cerberus::scheduler::{Res, ResMut, TaskPool};
use replicant::gfx::{
    Aabb, BufferId, CompiledFrameDrawLists, DrawMobility, DrawPhase, DrawPhaseMask,
    FrameInstanceBufferPool, GraphicsConfig, GraphicsEngine, MaterialDesc, MaterialId,
    MaterialPushConstants, MaterialRegistry, MeshId, MeshRegistry, PhaseTargetTable,
    PipelineRegistry, PresentMode, ShaderLibrary, SubmeshRange, TextureFormat,
    VertexLayoutRegistry, ViewId, ViewportDrawConfig, primitives, record_viewport_draw_lists_pass,
};
use replicant::platform::{
    ActionMap, InputBinding, InputState, KeyCode, LogicalSize, Platform, WindowDesc,
};
use replicant::runtime::{
    EngineRuntime, ViewportRenderSettings, check_quit_action_system, clear_draw_lists_system,
    handle_window_events_system, pump_platform_events_system, render_viewport_draw_lists_system,
};
use replicant::scene::{
    Camera, GlobalTransform, MeshRenderer, SceneExtractionStats, SceneSpatialIndex, Transform,
    WorldBounds, WorldBoundsSyncState, compile_scene_draw_lists_system, extract_scene_system,
    propagate_transforms_system, spawn_spatial, sync_camera_aspect_system,
    sync_spatial_index_system, update_world_bounds_system, upload_frame_instances_system,
};
use replicant::trace::EngineTraceSink;
use replicant::{Quat, Vec3};

struct CliArgs {
    count: usize,
    threads: Option<usize>,
    headless: bool,
    cull_only: bool,
    uncapped: bool,
    max_frames: Option<u64>,
    culling: bool,
    hierarchical: bool,
    trace: bool,
    trace_json: Option<PathBuf>,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut count = 10_000usize;
    let mut threads = None;
    let mut headless = false;
    let mut cull_only = false;
    let mut uncapped = false;
    let mut max_frames = None;
    let mut culling = true;
    let mut hierarchical = true;
    let mut trace = false;
    let mut trace_json = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--count" | "-n" => {
                let val = args
                    .next()
                    .ok_or_else(|| "missing integer after --count".to_string())?;
                count = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --count '{val}'"))?;
            }
            "--threads" | "-t" => {
                let val = args
                    .next()
                    .ok_or_else(|| "missing integer after --threads".to_string())?;
                threads = Some(
                    val.parse::<usize>()
                        .map_err(|_| format!("invalid --threads '{val}'"))?,
                );
            }
            "--headless" => headless = true,
            "--cull-only" => {
                cull_only = true;
                headless = true;
            }
            "--uncapped" => uncapped = true,
            "--no-culling" => culling = false,
            "--flat" => hierarchical = false,
            "--hierarchical" => hierarchical = true,
            "--trace" => trace = true,
            "--trace-json" => {
                let val = args
                    .next()
                    .ok_or_else(|| "missing file path after --trace-json".to_string())?;
                trace = true;
                trace_json = Some(PathBuf::from(val));
            }
            _ if arg.starts_with("--trace-json=") => {
                trace = true;
                trace_json = Some(PathBuf::from(&arg["--trace-json=".len()..]));
            }
            "--max-frames" => {
                let val = args
                    .next()
                    .ok_or_else(|| "missing integer after --max-frames".to_string())?;
                max_frames = Some(
                    val.parse::<u64>()
                        .map_err(|_| format!("invalid --max-frames '{val}'"))?,
                );
            }
            "--help" | "-h" => {
                println!(
                    "Usage: frustum_culling_stress [--count <N>] [--threads <T>] [--headless] [--cull-only] [--uncapped] [--max-frames <N>] [--no-culling] [--hierarchical|--flat] [--trace] [--trace-json <PATH>]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }

    Ok(CliArgs {
        count: count.max(1),
        threads,
        headless,
        cull_only,
        uncapped,
        max_frames,
        culling,
        hierarchical,
        trace,
        trace_json,
    })
}

fn create_runtime(
    threads: Option<usize>,
    trace: bool,
    trace_json: Option<&PathBuf>,
) -> (EngineRuntime, Option<Arc<EngineTraceSink>>) {
    if trace || trace_json.is_some() {
        let sink = Arc::new(EngineTraceSink::new(trace_json.is_some()));
        let runtime = EngineRuntime::with_trace_sink(threads, sink.clone());
        (runtime, Some(sink))
    } else {
        (EngineRuntime::new(threads), None)
    }
}

fn emit_trace_output(
    sink: Option<&Arc<EngineTraceSink>>,
    trace_json: Option<&PathBuf>,
) -> Result<(), String> {
    let Some(sink) = sink else {
        return Ok(());
    };
    println!("{}", sink.format_summary());
    if let Some(path) = trace_json {
        sink.write_chrome_trace_json(path)
            .map_err(|e| format!("failed to write trace JSON '{}': {e}", path.display()))?;
        println!("Wrote Chrome Trace JSON to '{}'.", path.display());
    }
    Ok(())
}

struct CameraSweepState {
    angle_rad: f32,
    rad_per_sec: f32,
    last_tick: Instant,
}

struct HierarchicalModeState {
    enabled: bool,
}

struct TelemetryState {
    frame_idx: u64,
    last_report_time: Instant,
    accum_frames: u64,
}

fn sweep_camera_system(
    mut sweep: ResMut<CameraSweepState>,
    mut cameras: QueryView<(&mut Transform, &Camera)>,
) {
    let now = Instant::now();
    let dt = (now - sweep.last_tick).as_secs_f32().clamp(0.0, 0.1);
    sweep.last_tick = now;
    sweep.angle_rad += sweep.rad_per_sec * dt.max(1.0 / 240.0);
    let yaw = sweep.angle_rad;
    let pitch = (sweep.angle_rad * 0.5).sin() * 0.18;
    let target = Vec3::new(yaw.sin() * 10.0, pitch * 10.0, -yaw.cos() * 10.0);

    cameras.for_each_slices(|_, (transforms, cams)| {
        for (tf, cam) in transforms.iter_mut().zip(cams.iter()) {
            if cam.view_id == ViewId(0) {
                *tf = Transform::from_xyz(0.0, 0.0, 0.0).looking_at(target, Vec3::Y);
            }
        }
    });
}

fn toggle_culling_system(
    actions: Res<ActionMap>,
    input: Res<InputState>,
    mut cameras: QueryView<&mut Camera>,
    mut hier: ResMut<HierarchicalModeState>,
    mut spatial_index: ResMut<SceneSpatialIndex>,
) {
    if actions.is_action_just_pressed("toggle_culling", &input) {
        cameras.for_each_slices(|_, cams| {
            for cam in cams.iter_mut() {
                cam.frustum_culling = !cam.frustum_culling;
                println!(
                    "[input] frustum culling toggled -> {}",
                    if cam.frustum_culling { "ON" } else { "OFF" }
                );
            }
        });
    }
    if actions.is_action_just_pressed("toggle_hierarchical", &input) {
        hier.enabled = !hier.enabled;
        if !hier.enabled {
            spatial_index.invalidate();
        }
        println!(
            "[input] culling mode toggled -> {}",
            if hier.enabled {
                "HIERARCHICAL BVH4"
            } else {
                "FLAT SIMD"
            }
        );
    }
}

/// Conditional wrapper around [`sync_spatial_index_system`] so windowed mode can toggle
/// hierarchical BVH4 vs flat SIMD live via `H`.
fn conditional_sync_spatial_index_system(
    hier: Res<HierarchicalModeState>,
    renderers: QueryView<(
        &GlobalTransform,
        &MeshRenderer,
        Option<&WorldBounds>,
        Option<&replicant::SceneMember>,
    )>,
    meshes: Res<MeshRegistry>,
    bounds_sync: Res<WorldBoundsSyncState>,
    pool: Res<TaskPool>,
    mut index: ResMut<SceneSpatialIndex>,
) {
    if hier.enabled {
        sync_spatial_index_system(renderers, meshes, bounds_sync, pool, index);
    } else if index.is_synced() {
        index.invalidate();
    }
}

fn log_telemetry_system(
    stats: Res<SceneExtractionStats>,
    compiled: Res<CompiledFrameDrawLists>,
    mut cameras: QueryView<&Camera>,
    mut telemetry: ResMut<TelemetryState>,
) {
    telemetry.frame_idx += 1;
    telemetry.accum_frames += 1;

    let elapsed = telemetry.last_report_time.elapsed().as_secs_f64();
    if telemetry.frame_idx == 1 || elapsed >= 1.0 {
        let mut culling_on = true;
        cameras.for_each_slices(|_, cams| {
            if let Some(cam) = cams.first() {
                culling_on = cam.frustum_culling;
            }
        });
        let emitted_draws = compiled
            .get(ViewId(0), DrawPhase::Opaque)
            .map_or(0, |l| l.stats().emitted_draws);
        let avg_ms = if telemetry.accum_frames > 0 {
            (elapsed * 1000.0) / telemetry.accum_frames as f64
        } else {
            0.0
        };
        let fps = if avg_ms > 0.0 { 1000.0 / avg_ms } else { 0.0 };
        let mode = if !culling_on {
            "OFF "
        } else if stats.used_hierarchical_culling {
            "BVH4"
        } else {
            "FLAT"
        };

        if stats.used_hierarchical_culling {
            println!(
                "[frame {:>5} | mode={}] bvh_tested={} bvh_culled={} clusters(in={}, x={}) leaf_tested={} leaf_culled={} (obb={}) submitted={} draws={} avg={:.2}ms ({:.0} fps)",
                telemetry.frame_idx,
                mode,
                stats.bvh_nodes_tested,
                stats.bvh_nodes_culled,
                stats.clusters_accepted_inside,
                stats.clusters_tested_intersecting,
                stats.tested_renderers,
                stats.culled_renderers,
                stats.obb_culled_renderers,
                stats.submitted_instances,
                emitted_draws,
                avg_ms,
                fps,
            );
        } else {
            let cull_pct = if stats.tested_renderers > 0 {
                (stats.culled_renderers as f64 / stats.tested_renderers as f64) * 100.0
            } else {
                0.0
            };
            println!(
                "[frame {:>5} | mode={}] tested={} culled={} ({:.1}%, obb={}) cached_hits={} submitted={} draws={} avg={:.2}ms ({:.0} fps)",
                telemetry.frame_idx,
                mode,
                stats.tested_renderers,
                stats.culled_renderers,
                cull_pct,
                stats.obb_culled_renderers,
                stats.cached_bounds_hits,
                stats.submitted_instances,
                emitted_draws,
                avg_ms,
                fps,
            );
        }
        telemetry.last_report_time = Instant::now();
        telemetry.accum_frames = 0;
    }
}

struct StressGpuAssets {
    shaders: ShaderLibrary,
    pipelines: PipelineRegistry,
    camera_entity: Entity,
}

impl StressGpuAssets {
    fn retire(mut self, engine: &mut GraphicsEngine) {
        let _ = self.pipelines.invalidate_all(engine);
        let _ = self.shaders.retire_all(engine);
    }
}

/// Spawns `count` objects on a 3D cubic lattice surrounding the origin (mix of cubes, spheres,
/// and elongated rotated beams to exercise AABB + OBB + WorldBounds + BVH4).
fn spawn_lattice_entities(
    runtime: &mut EngineRuntime,
    count: usize,
    cube_id: MeshId,
    sphere_id: MeshId,
    mat_ids: &[MaterialId],
    culling_enabled: bool,
    aspect_ratio: f32,
) -> Entity {
    // Camera sits at the origin and sweeps 360 degrees with a 60-degree FOV and far = 85.
    let cam_entity = spawn_spatial(
        runtime.world_mut(),
        Transform::from_xyz(0.0, 0.0, 0.0).looking_at(Vec3::NEG_Z, Vec3::Y),
    );
    runtime
        .world_mut()
        .add_component(
            cam_entity,
            Camera::perspective(60.0_f32.to_radians(), aspect_ratio, 0.5, 85.0)
                .with_frustum_culling(culling_enabled),
        )
        .unwrap();

    let side = (count as f32).cbrt().ceil() as usize;
    let spacing = 6.5_f32;
    let half = (side as f32 - 1.0) * 0.5;
    let mut spawned = 0usize;

    'outer: for ix in 0..side {
        for iy in 0..side {
            for iz in 0..side {
                if spawned >= count {
                    break 'outer;
                }
                let mut pos = Vec3::new(
                    (ix as f32 - half) * spacing,
                    (iy as f32 - half) * spacing,
                    (iz as f32 - half) * spacing,
                );
                if pos.length() < 8.0 {
                    pos.z -= 12.0;
                }

                let is_beam = spawned % 5 == 0;
                let (mesh, scale, rot) = if is_beam {
                    let angle = (spawned as f32) * 0.37;
                    (
                        cube_id,
                        Vec3::new(0.35, 0.35, 5.5),
                        Quat::from_euler(replicant::glam::EulerRot::YXZ, angle, angle * 0.5, 0.4),
                    )
                } else if spawned % 3 == 0 {
                    (sphere_id, Vec3::splat(1.1), Quat::IDENTITY)
                } else {
                    let angle = (spawned as f32) * 0.19;
                    (
                        cube_id,
                        Vec3::splat(1.0),
                        Quat::from_rotation_y(angle) * Quat::from_rotation_x(angle * 0.5),
                    )
                };

                let mat = mat_ids[spawned % mat_ids.len()];
                let entity = spawn_spatial(
                    runtime.world_mut(),
                    Transform::from_translation(pos)
                        .with_rotation(rot)
                        .with_scale(scale),
                );
                runtime
                    .world_mut()
                    .add_component(
                        entity,
                        MeshRenderer::new(mesh, mat)
                            .with_phases(DrawPhaseMask::OPAQUE)
                            .with_mobility(DrawMobility::StaticCacheable),
                    )
                    .unwrap();
                runtime
                    .world_mut()
                    .add_component(entity, WorldBounds::new())
                    .unwrap();
                spawned += 1;
            }
        }
    }

    cam_entity
}

fn populate_stress_scene(
    runtime: &mut EngineRuntime,
    engine: &mut GraphicsEngine,
    color_format: TextureFormat,
    count: usize,
    culling_enabled: bool,
    hierarchical_enabled: bool,
    aspect_ratio: f32,
) -> Result<StressGpuAssets, String> {
    let mut shaders = ShaderLibrary::new();
    let mut pipelines = PipelineRegistry::new();
    let mut layouts = VertexLayoutRegistry::new();
    let mut materials = MaterialRegistry::new();
    let mut meshes = MeshRegistry::new();

    let program = pipelines.register_builtin_mesh_unlit_program(&mut shaders);
    let layout_hash = layouts.register_instanced_mesh_default();
    let targets = PhaseTargetTable::for_viewport(color_format, Some(TextureFormat::Depth32Float));

    let mat_colors = [
        ("stress_mat_cyan", [0.20, 0.78, 0.92, 1.0]),
        ("stress_mat_amber", [0.95, 0.65, 0.18, 1.0]),
        ("stress_mat_coral", [0.92, 0.30, 0.42, 1.0]),
    ];
    let mut mat_ids = Vec::with_capacity(mat_colors.len());
    for (label, color) in mat_colors {
        let mat_id = materials.create_material(
            MaterialDesc::new(program)
                .with_label(label)
                .with_phases(DrawPhaseMask::OPAQUE)
                .with_material_push_constants(MaterialPushConstants {
                    base_color: color,
                    ..MaterialPushConstants::default()
                }),
        );
        materials
            .prepare_material_for_layout(
                mat_id,
                layout_hash,
                engine,
                &mut pipelines,
                &mut shaders,
                &layouts,
                &targets,
            )
            .map_err(|e| e.to_string())?;
        mat_ids.push(mat_id);
    }

    let cube_id = meshes
        .upload_mesh(engine, &primitives::unit_cube(), layout_hash)
        .map_err(|e| e.to_string())?;
    let sphere_id = meshes
        .upload_mesh(engine, &primitives::uv_sphere(0.5, 10, 8), layout_hash)
        .map_err(|e| e.to_string())?;

    let inst_pool = FrameInstanceBufferPool::new(
        engine,
        1,
        count.max(64),
        Some("frustum_stress_instances"),
    )
    .map_err(|e| e.to_string())?;

    runtime.world_mut().insert_resource(meshes);
    runtime.world_mut().insert_resource(materials);
    runtime.world_mut().insert_resource(inst_pool);
    runtime.world_mut().insert_resource(CameraSweepState {
        angle_rad: 0.0,
        rad_per_sec: 0.7,
        last_tick: Instant::now(),
    });
    runtime.world_mut().insert_resource(HierarchicalModeState {
        enabled: hierarchical_enabled,
    });
    runtime.world_mut().insert_resource(TelemetryState {
        frame_idx: 0,
        last_report_time: Instant::now(),
        accum_frames: 0,
    });

    let camera_entity = spawn_lattice_entities(
        runtime,
        count,
        cube_id,
        sphere_id,
        &mat_ids,
        culling_enabled,
        aspect_ratio,
    );

    Ok(StressGpuAssets {
        shaders,
        pipelines,
        camera_entity,
    })
}

fn retire_scene_resources(runtime: &mut EngineRuntime, gpu_assets: StressGpuAssets) {
    let mut engine = runtime
        .world_mut()
        .remove_non_send_resource::<GraphicsEngine>();
    if let Some(eng) = engine.as_mut() {
        if let Some(mut meshes) = runtime.world_mut().remove_resource::<MeshRegistry>() {
            let _ = meshes.retire_all(eng);
        }
        if let Some(inst_pool) = runtime
            .world_mut()
            .remove_resource::<FrameInstanceBufferPool>()
        {
            let _ = inst_pool.retire(eng);
        }
        gpu_assets.retire(eng);
        let _ = eng.wait_idle();
    }
    if let Some(eng) = engine {
        runtime.world_mut().insert_non_send_resource(eng);
    }
}

/// CPU-only culling benchmark (no GPU/VRAM allocation) suitable for 100K–10M object tests.
fn run_cull_only(args: &CliArgs) -> Result<(), String> {
    let frames = args.max_frames.unwrap_or(10).max(1);
    let (mut runtime, trace_sink) =
        create_runtime(args.threads, args.trace, args.trace_json.as_ref());

    let spawn_start = Instant::now();
    let mut meshes = MeshRegistry::new();
    let cube_id = meshes.register_external(
        BufferId::new(1, 1),
        None,
        vec![SubmeshRange::new(0, 36, 0)],
        Aabb::new(Vec3::splat(-0.5), Vec3::splat(0.5)),
        1,
    );
    let sphere_id = meshes.register_external(
        BufferId::new(2, 1),
        None,
        vec![SubmeshRange::new(0, 36, 0)],
        Aabb::new(Vec3::splat(-0.5), Vec3::splat(0.5)),
        1,
    );
    let mat_ids = [
        MaterialId::new(1, 1),
        MaterialId::new(2, 1),
        MaterialId::new(3, 1),
    ];

    runtime.world_mut().insert_resource(meshes);
    runtime.world_mut().insert_resource(CameraSweepState {
        angle_rad: 0.0,
        rad_per_sec: 0.7,
        last_tick: Instant::now(),
    });
    runtime.world_mut().insert_resource(HierarchicalModeState {
        enabled: args.hierarchical,
    });

    let _cam_entity = spawn_lattice_entities(
        &mut runtime,
        args.count,
        cube_id,
        sphere_id,
        &mat_ids,
        args.culling,
        16.0 / 9.0,
    );
    let spawn_ms = spawn_start.elapsed().as_secs_f64() * 1000.0;

    let mut builder = runtime.schedule_builder("frustum_stress_cull_only");
    let sweep = builder.add_system(sweep_camera_system);
    let clear = builder.add_system(clear_draw_lists_system);
    let propagate = builder.add_system(propagate_transforms_system);
    let bounds = builder.add_system(update_world_bounds_system);
    let sync_spatial = builder.add_system(conditional_sync_spatial_index_system);
    let extract = builder.add_system(extract_scene_system);

    builder
        .before(sweep, propagate)
        .before(clear, extract)
        .before(propagate, bounds)
        .before(bounds, sync_spatial)
        .before(sync_spatial, extract);
    let mut schedule = builder.build().map_err(|e| e.to_string())?;

    println!(
        "Frustum culling stress test (CPU cull-only): {} objects (spawn={:.1}ms), {} worker thread(s), {} steady frame(s)/pass",
        args.count,
        spawn_ms,
        runtime.pool().thread_count(),
        frames
    );

    let reset_camera = |rt: &mut EngineRuntime| {
        if let Some(sweep) = rt.world_mut().resource_mut::<CameraSweepState>() {
            sweep.angle_rad = 0.0;
            sweep.last_tick = Instant::now();
        }
    };

    // Pass 1: Hierarchical BVH4 (1 warm-up build frame + `frames` steady-state frames).
    if args.hierarchical && args.culling {
        reset_camera(&mut runtime);
        runtime
            .world_mut()
            .resource_mut::<HierarchicalModeState>()
            .unwrap()
            .enabled = true;

        let build_start = Instant::now();
        runtime.step(&mut schedule).map_err(|e| e.to_string())?;
        let build_ms = build_start.elapsed().as_secs_f64() * 1000.0;
        let idx_stats = runtime
            .world()
            .resource::<SceneSpatialIndex>()
            .unwrap()
            .stats();

        let start = Instant::now();
        let mut last_stats = SceneExtractionStats::default();
        for _ in 0..frames {
            runtime.step(&mut schedule).map_err(|e| e.to_string())?;
            last_stats = *runtime.world().resource::<SceneExtractionStats>().unwrap();
        }
        let avg_ms = (start.elapsed().as_secs_f64() * 1000.0) / frames as f64;
        println!(
            "  BVH4 (build={:.1}ms, items={}): avg={:.3}ms | bvh_tested={} bvh_culled={} clusters(in={}, x={}) leaf_tested={} leaf_culled={} (obb={}) submitted={}",
            build_ms,
            idx_stats.static_items + idx_stats.dynamic_items,
            avg_ms,
            last_stats.bvh_nodes_tested,
            last_stats.bvh_nodes_culled,
            last_stats.clusters_accepted_inside,
            last_stats.clusters_tested_intersecting,
            last_stats.tested_renderers,
            last_stats.culled_renderers,
            last_stats.obb_culled_renderers,
            last_stats.submitted_instances,
        );
    }

    // Pass 2: Flat SIMD baseline for direct speedup comparison.
    if args.culling {
        reset_camera(&mut runtime);
        runtime
            .world_mut()
            .resource_mut::<HierarchicalModeState>()
            .unwrap()
            .enabled = false;
        runtime
            .world_mut()
            .resource_mut::<SceneSpatialIndex>()
            .unwrap()
            .invalidate();

        // Warm-up frame so WorldBounds are settled identically.
        runtime.step(&mut schedule).map_err(|e| e.to_string())?;

        let start = Instant::now();
        let mut last_stats = SceneExtractionStats::default();
        for _ in 0..frames {
            runtime.step(&mut schedule).map_err(|e| e.to_string())?;
            last_stats = *runtime.world().resource::<SceneExtractionStats>().unwrap();
        }
        let avg_ms = (start.elapsed().as_secs_f64() * 1000.0) / frames as f64;
        let cull_pct = if last_stats.tested_renderers > 0 {
            (last_stats.culled_renderers as f64 / last_stats.tested_renderers as f64) * 100.0
        } else {
            0.0
        };
        println!(
            "  Flat SIMD              : avg={:.3}ms | tested={} culled={} ({:.1}%, obb={}) cached_hits={} submitted={}",
            avg_ms,
            last_stats.tested_renderers,
            last_stats.culled_renderers,
            cull_pct,
            last_stats.obb_culled_renderers,
            last_stats.cached_bounds_hits,
            last_stats.submitted_instances,
        );
    }

    emit_trace_output(trace_sink.as_ref(), args.trace_json.as_ref())?;
    Ok(())
}

fn run_headless(args: &CliArgs) -> Result<(), String> {
    if args.cull_only {
        return run_cull_only(args);
    }

    let frames = args.max_frames.unwrap_or(10).max(1);
    let config = GraphicsConfig {
        application_name: "replicant_frustum_culling_stress".to_string(),
        enable_validation: false,
        ..GraphicsConfig::default()
    };
    let mut engine = GraphicsEngine::new(config).map_err(|e| e.to_string())?;

    let (mut runtime, trace_sink) =
        create_runtime(args.threads, args.trace, args.trace_json.as_ref());
    let gpu_assets = populate_stress_scene(
        &mut runtime,
        &mut engine,
        TextureFormat::Rgba8Unorm,
        args.count,
        args.culling,
        args.hierarchical,
        16.0 / 9.0,
    )?;
    runtime.attach_headless(engine);

    let mut builder = runtime.schedule_builder("frustum_stress_headless");
    let sweep = builder.add_system(sweep_camera_system);
    let clear = builder.add_system(clear_draw_lists_system);
    let propagate = builder.add_system(propagate_transforms_system);
    let bounds = builder.add_system(update_world_bounds_system);
    let sync_spatial = builder.add_system(conditional_sync_spatial_index_system);
    let extract = builder.add_system(extract_scene_system);
    let upload = builder.add_system(upload_frame_instances_system);
    let compile = builder.add_system(compile_scene_draw_lists_system);

    builder
        .before(sweep, propagate)
        .before(clear, extract)
        .before(propagate, bounds)
        .before(bounds, sync_spatial)
        .before(sync_spatial, extract)
        .before(extract, upload)
        .before(upload, compile);

    let mut schedule = builder.build().map_err(|e| e.to_string())?;
    let draw_cfg = ViewportDrawConfig {
        view: ViewId(0),
        clear_color: [0.03, 0.04, 0.07, 1.0],
        phases: &[DrawPhase::Opaque],
        depth_format: Some(TextureFormat::Depth32Float),
    };

    let cam_entity = gpu_assets.camera_entity;
    let run_pass = |runtime: &mut EngineRuntime,
                    schedule: &mut replicant::cerberus::scheduler::Schedule,
                    culling: bool,
                    hierarchical: bool|
     -> Result<(f64, SceneExtractionStats, u32), String> {
        if let Some(cam) = runtime.world_mut().get_mut::<Camera>(cam_entity) {
            cam.frustum_culling = culling;
        }
        if let Some(hier) = runtime.world_mut().resource_mut::<HierarchicalModeState>() {
            hier.enabled = hierarchical;
        }
        if !hierarchical
            && let Some(idx) = runtime.world_mut().resource_mut::<SceneSpatialIndex>()
        {
            idx.invalidate();
        }
        // Warm-up frame (builds BVH4 once when hierarchical is enabled).
        runtime.step(schedule).map_err(|e| e.to_string())?;

        let start = Instant::now();
        let mut last_stats = SceneExtractionStats::default();
        let mut last_draws = 0u32;

        for _ in 0..frames {
            runtime.step(schedule).map_err(|e| e.to_string())?;
            last_stats = *runtime
                .world()
                .resource::<SceneExtractionStats>()
                .unwrap();

            let mut eng = runtime
                .world_mut()
                .remove_non_send_resource::<GraphicsEngine>()
                .unwrap();
            {
                let compiled = runtime
                    .world()
                    .resource::<CompiledFrameDrawLists>()
                    .unwrap();
                last_draws = compiled
                    .get(ViewId(0), DrawPhase::Opaque)
                    .map_or(0, |l| l.stats().emitted_draws);
                eng.execute_frame(|graph| {
                    let color = graph.create_color_target(
                        "stress_offscreen",
                        512,
                        288,
                        TextureFormat::Rgba8Unorm,
                    );
                    record_viewport_draw_lists_pass(graph, color, (512, 288), compiled, &draw_cfg);
                })
                .map_err(|e| e.to_string())?;
            }
            runtime.world_mut().insert_non_send_resource(eng);
        }

        let avg_ms = (start.elapsed().as_secs_f64() * 1000.0) / frames as f64;
        Ok((avg_ms, last_stats, last_draws))
    };

    println!(
        "Frustum culling stress test (headless): {} objects, {} worker thread(s), {} frame(s)/pass",
        args.count,
        runtime.pool().thread_count(),
        frames
    );

    if args.culling {
        if args.hierarchical {
            let (bvh_ms, bvh_stats, bvh_draws) =
                run_pass(&mut runtime, &mut schedule, true, true)?;
            println!(
                "  BVH4 ON    : avg={:.2}ms | bvh_tested={} bvh_culled={} clusters(in={}, x={}) leaf_tested={} leaf_culled={} (obb={}) submitted={} draws={}",
                bvh_ms,
                bvh_stats.bvh_nodes_tested,
                bvh_stats.bvh_nodes_culled,
                bvh_stats.clusters_accepted_inside,
                bvh_stats.clusters_tested_intersecting,
                bvh_stats.tested_renderers,
                bvh_stats.culled_renderers,
                bvh_stats.obb_culled_renderers,
                bvh_stats.submitted_instances,
                bvh_draws,
            );
        }
        let (cull_ms, cull_stats, cull_draws) =
            run_pass(&mut runtime, &mut schedule, true, false)?;
        let (nocull_ms, nocull_stats, nocull_draws) =
            run_pass(&mut runtime, &mut schedule, false, false)?;
        let cull_pct = if cull_stats.tested_renderers > 0 {
            (cull_stats.culled_renderers as f64 / cull_stats.tested_renderers as f64) * 100.0
        } else {
            0.0
        };
        println!(
            "  Flat SIMD  : avg={:.2}ms | tested={} culled={} ({:.1}%, obb={}) cached_hits={} submitted={} draws={}",
            cull_ms,
            cull_stats.tested_renderers,
            cull_stats.culled_renderers,
            cull_pct,
            cull_stats.obb_culled_renderers,
            cull_stats.cached_bounds_hits,
            cull_stats.submitted_instances,
            cull_draws,
        );
        println!(
            "  Culling OFF: avg={:.2}ms | submitted={} draws={}",
            nocull_ms, nocull_stats.submitted_instances, nocull_draws,
        );
    } else {
        let (nocull_ms, nocull_stats, nocull_draws) =
            run_pass(&mut runtime, &mut schedule, false, false)?;
        println!(
            "  Culling OFF: avg={:.2}ms | submitted={} draws={}",
            nocull_ms, nocull_stats.submitted_instances, nocull_draws,
        );
    }

    retire_scene_resources(&mut runtime, gpu_assets);
    runtime.shutdown_headless()?;
    emit_trace_output(trace_sink.as_ref(), args.trace_json.as_ref())?;
    Ok(())
}

fn run_windowed(args: &CliArgs) -> Result<(), String> {
    let mut platform = Platform::new_native().map_err(|e| e.to_string())?;
    let window_id = platform
        .create_window(&WindowDesc {
            title: format!("Replicant Frustum Culling Stress ({} objects)", args.count),
            logical_size: LogicalSize::new(1280.0, 720.0),
            ..WindowDesc::default()
        })
        .map_err(|e| e.to_string())?;

    let present_mode = if args.uncapped {
        PresentMode::Immediate
    } else {
        PresentMode::Fifo
    };
    let (mut engine, viewport) = {
        let surface_target = platform
            .surface_target(window_id)
            .map_err(|e| e.to_string())?;
        let extent = surface_target.physical_extent;
        GraphicsEngine::new_with_surface(
            GraphicsConfig {
                application_name: "replicant_frustum_culling_stress".to_string(),
                enable_validation: false,
                present_mode,
                ..GraphicsConfig::default()
            },
            &surface_target,
            extent.width,
            extent.height,
        )
        .map_err(|e| e.to_string())?
    };

    let (w, h) = viewport.dimensions();
    let aspect = (w.max(1) as f32) / (h.max(1) as f32);

    let (mut runtime, trace_sink) =
        create_runtime(args.threads, args.trace, args.trace_json.as_ref());
    let gpu_assets = populate_stress_scene(
        &mut runtime,
        &mut engine,
        viewport.format(),
        args.count,
        args.culling,
        args.hierarchical,
        aspect,
    )?;

    if let Some(actions) = runtime.world_mut().resource_mut::<ActionMap>() {
        actions.bind_action("quit", InputBinding::Key(KeyCode::Escape));
        actions.bind_action("toggle_culling", InputBinding::Key(KeyCode::KeyC));
        actions.bind_action("toggle_hierarchical", InputBinding::Key(KeyCode::KeyH));
    }
    if let Some(settings) = runtime.world_mut().resource_mut::<ViewportRenderSettings>() {
        settings.view = ViewId(0);
        settings.clear_color = [0.03, 0.04, 0.07, 1.0];
        settings.phases = vec![DrawPhase::Opaque];
        settings.depth_format = Some(TextureFormat::Depth32Float);
    }

    runtime.attach_windowed(platform, engine, viewport, window_id, args.max_frames);

    let mut builder = runtime.schedule_builder("frustum_stress_windowed");
    let pump = builder.add_system(pump_platform_events_system);
    let win_ev = builder.add_system(handle_window_events_system);
    let quit = builder.add_system(check_quit_action_system);
    let toggle = builder.add_system(toggle_culling_system);
    let sync_aspect = builder.add_system(sync_camera_aspect_system);
    let sweep = builder.add_system(sweep_camera_system);
    let clear = builder.add_system(clear_draw_lists_system);
    let propagate = builder.add_system(propagate_transforms_system);
    let bounds = builder.add_system(update_world_bounds_system);
    let sync_spatial = builder.add_system(conditional_sync_spatial_index_system);
    let extract = builder.add_system(extract_scene_system);
    let upload = builder.add_system(upload_frame_instances_system);
    let compile = builder.add_system(compile_scene_draw_lists_system);
    let render = builder.add_system(render_viewport_draw_lists_system);
    let log = builder.add_system(log_telemetry_system);

    builder
        .before(pump, win_ev)
        .before(pump, quit)
        .before(pump, toggle)
        .before(pump, sync_aspect)
        .before(win_ev, render)
        .before(quit, render)
        .before(toggle, sync_spatial)
        .before(toggle, extract)
        .before(sync_aspect, extract)
        .before(sweep, propagate)
        .before(clear, extract)
        .before(propagate, bounds)
        .before(bounds, sync_spatial)
        .before(sync_spatial, extract)
        .before(extract, upload)
        .before(upload, compile)
        .before(compile, render)
        .before(compile, log);

    let mut schedule = builder.build().map_err(|e| e.to_string())?;
    println!(
        "Windowed frustum culling stress test: {} objects, {} worker thread(s), present={:?}. Press C to toggle culling, H to toggle BVH4/Flat, Esc to quit.",
        args.count,
        runtime.pool().thread_count(),
        present_mode
    );

    while runtime.is_running() {
        runtime.step(&mut schedule).map_err(|e| e.to_string())?;
    }

    retire_scene_resources(&mut runtime, gpu_assets);
    runtime.shutdown_windowed()?;
    emit_trace_output(trace_sink.as_ref(), args.trace_json.as_ref())?;
    Ok(())
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(1);
        }
    };

    let result = if args.headless {
        run_headless(&args)
    } else {
        run_windowed(&args)
    };

    if let Err(err) = result {
        eprintln!("frustum_culling_stress failed: {err}");
        std::process::exit(1);
    }
}
