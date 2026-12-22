use std::path::PathBuf;
use std::sync::Arc;

use cerberus::ecs::QueryView;
use cerberus::scheduler::{NonSend, NonSendMut, Res, ResMut};
use replicant::gfx::{
    BackendPreference, DrawPhaseMask, FrameInstanceBufferPool, GraphicsConfig, GraphicsEngine,
    LoadOp, MaterialDesc, MaterialPushConstants, MaterialRegistry, MeshRegistry, PhaseTargetTable,
    PipelineRegistry, PresentMode, ProceduralTextureData, RhiError, SamplerDesc, ShaderLibrary,
    StoreOp, TextureFormat, VertexLayoutRegistry, ViewportSurface, enumerate_adapters, primitives,
    probe_backends,
};
use replicant::platform::{
    ActionMap, Axis2DSource, InputBinding, InputState, KeyCode, LogicalSize, Platform, WindowDesc,
};
use replicant::runtime::{
    EngineRuntime, FrameControl, FrameSchedules, ViewportRenderSettings, check_quit_action_system,
    clear_draw_lists_system, handle_window_events_system, pump_platform_events_system,
    render_viewport_draw_lists_system,
};
use replicant::scene::{
    Camera, MeshRenderer, Transform, compile_scene_draw_lists_system, extract_scene_system,
    propagate_transforms_system, spawn_spatial, sync_camera_aspect_system,
    upload_frame_instances_system,
};
use replicant::time::{FixedTime, Time};
use replicant::trace::EngineTraceSink;
use replicant::{Quat, Vec3};

struct CliOptions {
    preference: BackendPreference,
    probe_only: bool,
    headless: bool,
    validation: bool,
    max_frames: Option<u64>,
    threads: Option<usize>,
    trace: bool,
    trace_json: Option<PathBuf>,
}

fn parse_cli_args() -> Result<CliOptions, String> {
    let mut preference = BackendPreference::Auto;
    let mut probe_only = false;
    let mut headless = false;
    let mut validation = false;
    let mut max_frames = None;
    let mut threads = None;
    let mut trace = false;
    let mut trace_json = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--probe" | "--list-backends" => {
                probe_only = true;
            }
            "--headless" => {
                headless = true;
            }
            "--validation" => {
                validation = true;
            }
            "--no-validation" => {
                validation = false;
            }
            "--backend" | "-b" => {
                let value = args.next().ok_or_else(|| {
                    "missing value after --backend (expected auto|vulkan|dx12|metal)".to_string()
                })?;
                preference = value.parse()?;
            }
            _ if arg.starts_with("--backend=") => {
                preference = arg["--backend=".len()..].parse()?;
            }
            "--max-frames" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing integer value after --max-frames".to_string())?;
                max_frames = Some(
                    value
                        .parse::<u64>()
                        .map_err(|_| format!("invalid --max-frames integer '{value}'"))?,
                );
            }
            _ if arg.starts_with("--max-frames=") => {
                let value = &arg["--max-frames=".len()..];
                max_frames = Some(
                    value
                        .parse::<u64>()
                        .map_err(|_| format!("invalid --max-frames integer '{value}'"))?,
                );
            }
            "--threads" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing integer value after --threads".to_string())?;
                threads = Some(
                    value
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --threads integer '{value}'"))?,
                );
            }
            _ if arg.starts_with("--threads=") => {
                let value = &arg["--threads=".len()..];
                threads = Some(
                    value
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --threads integer '{value}'"))?,
                );
            }
            "--trace" => {
                trace = true;
            }
            "--trace-json" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing file path after --trace-json".to_string())?;
                trace = true;
                trace_json = Some(PathBuf::from(value));
            }
            _ if arg.starts_with("--trace-json=") => {
                trace = true;
                trace_json = Some(PathBuf::from(&arg["--trace-json=".len()..]));
            }
            "--help" | "-h" => {
                println!(
                    "Usage: replicant [OPTIONS]\n\
                     \n\
                     Options:\n\
                       -b, --backend <NAME>     Runtime graphics backend: auto|vulkan|dx12|metal (default: auto)\n\
                           --probe              Probe all backends on this OS and exit\n\
                           --headless           Run offscreen RenderGraph execution without opening a window\n\
                           --validation         Enable graphics API validation layers and debug labels\n\
                           --max-frames <N>     Exit cleanly after presenting N frames\n\
                           --threads <N>        Worker thread count for the Cerberus TaskPool\n\
                           --trace              Print Cerberus scheduler trace summary on exit\n\
                           --trace-json <PATH>  Export Chrome Trace / Perfetto JSON on exit"
                );
                std::process::exit(0);
            }
            other => {
                return Err(format!("unrecognized argument '{other}' (try --help)"));
            }
        }
    }

    Ok(CliOptions {
        preference,
        probe_only,
        headless,
        validation,
        max_frames,
        threads,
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

fn print_backend_probe() {
    println!("Runtime Backend Probe (OS: {}):", std::env::consts::OS);
    for report in probe_backends("replicant") {
        println!(
            "  - {:<10} | OS supported: {:<5} | Available: {:<5} | {}",
            report.backend.to_string(),
            report.supported_on_os,
            report.available,
            report.status_message
        );
    }
}

#[derive(Debug, Clone, Copy)]
struct SpinTag {
    speed: f32,
}

#[derive(Debug, Clone, Copy)]
struct OrbitTag {
    radius: f32,
    speed: f32,
    height: f32,
}

struct DemoSceneState {
    cam_pos: Vec3,
}

impl Default for DemoSceneState {
    fn default() -> Self {
        Self {
            cam_pos: Vec3::new(0.0, 1.8, 4.5),
        }
    }
}

fn handle_time_controls_system(
    actions: Res<ActionMap>,
    input_state: Res<InputState>,
    mut time: ResMut<Time>,
) {
    if actions.is_action_just_pressed("toggle_pause", &input_state) {
        time.toggle_pause();
    }
    if actions.is_action_just_pressed("time_slow", &input_state) {
        time.set_scale(0.25);
    }
    if actions.is_action_just_pressed("time_normal", &input_state) {
        time.set_scale(1.0);
    }
    if actions.is_action_just_pressed("time_fast", &input_state) {
        time.set_scale(2.0);
    }
}

fn update_demo_camera_system(
    actions: Res<ActionMap>,
    input_state: Res<InputState>,
    time: Res<Time>,
    mut scene: ResMut<DemoSceneState>,
    mut cameras: QueryView<(&mut Transform, &Camera)>,
) {
    // Use unscaled (real) delta so the camera remains responsive while simulation is paused.
    let dt = time.raw_delta_secs().min(time.max_delta().as_secs_f32());

    let move_axis = actions.axis_2d("move", &input_state);
    let move_speed = 3.0;
    scene.cam_pos.x += move_axis[0] * move_speed * dt;
    scene.cam_pos.z -= move_axis[1] * move_speed * dt;

    cameras.for_each_slices(|_, (transforms, _)| {
        for tf in transforms.iter_mut() {
            *tf = Transform::from_translation(scene.cam_pos).looking_at(Vec3::ZERO, Vec3::Y);
        }
    });
}

fn animate_spinners_system(
    fixed_time: Res<FixedTime>,
    mut spinners: QueryView<(&mut Transform, &SpinTag)>,
) {
    let t = fixed_time.elapsed_secs();
    spinners.for_each_slices(|_, (transforms, tags)| {
        for (tf, tag) in transforms.iter_mut().zip(tags.iter()) {
            tf.rotation = Quat::from_rotation_y(t * tag.speed)
                * Quat::from_rotation_x(t * tag.speed * 0.6);
        }
    });
}

fn animate_orbiters_system(
    fixed_time: Res<FixedTime>,
    mut orbiters: QueryView<(&mut Transform, &OrbitTag)>,
) {
    let t = fixed_time.elapsed_secs();
    orbiters.for_each_slices(|_, (transforms, tags)| {
        for (tf, tag) in transforms.iter_mut().zip(tags.iter()) {
            let angle = t * tag.speed;
            tf.translation =
                Vec3::new(angle.cos() * tag.radius, tag.height, angle.sin() * tag.radius);
            tf.rotation = Quat::from_rotation_y(-angle);
        }
    });
}

fn update_window_title_system(
    mut platform: NonSendMut<Platform>,
    engine: NonSend<GraphicsEngine>,
    viewport: NonSend<ViewportSurface>,
    frame: Res<FrameControl>,
    time: Res<Time>,
    fixed_time: Res<FixedTime>,
) {
    let Some(window_id) = frame.primary_window else {
        return;
    };
    let frame_number = frame.frame_number;
    if frame_number == 1 || frame_number % 60 == 0 {
        let (w, h) = viewport.dimensions();
        let time_label = if time.is_paused() {
            format!("PAUSED ({:.2}x)", time.scale())
        } else {
            format!("{:.2}x", time.effective_scale())
        };
        let title = format!(
            "Replicant | {} ({}) | {}x{} | Frame #{} | Fixed #{} | {}",
            engine.active_backend(),
            engine.active_slang_target(),
            w,
            h,
            frame_number,
            fixed_time.tick_count(),
            time_label
        );
        let _ = platform.set_window_title(window_id, &title);
    }
}

fn run_headless(cli: &CliOptions) -> Result<(), String> {
    let config = GraphicsConfig {
        application_name: "replicant".to_string(),
        backend_preference: cli.preference,
        enable_validation: cli.validation,
        ..GraphicsConfig::default()
    };
    let engine = GraphicsEngine::new(config).map_err(|e| e.to_string())?;
    println!(
        "Initialized headless device '{}' on {} (Slang target: {}).",
        engine.adapter_info().name,
        engine.active_backend(),
        engine.active_slang_target()
    );

    let (mut runtime, trace_sink) = create_runtime(cli.threads, cli.trace, cli.trace_json.as_ref());
    runtime.attach_headless(engine);

    let mut builder = runtime.schedule_builder("headless_frame");
    builder.add_system(
        |mut engine: NonSendMut<GraphicsEngine>,
         mut frame: ResMut<FrameControl>|
         -> Result<(), RhiError> {
            let num = engine.execute_frame(|graph| {
                let hdr =
                    graph.create_color_target("scene_hdr", 1280, 720, TextureFormat::Rgba16Float);
                let ldr =
                    graph.create_color_target("tonemap_ldr", 1280, 720, TextureFormat::Rgba8Unorm);

                graph.add_render_pass("opaque_forward", |pass| {
                    pass.write_color(hdr, LoadOp::Clear([0.02, 0.02, 0.05, 1.0]), StoreOp::Store);
                    move |encoder, _res| {
                        encoder.draw(3, 1, 0, 0);
                    }
                });

                graph.add_compute_pass("tonemap_cs", |pass| {
                    pass.read_texture(hdr);
                    pass.write_storage_texture(ldr);
                    move |encoder, _res| {
                        encoder.dispatch(80, 45, 1);
                    }
                });
            })?;
            frame.frame_number = num;
            Ok(())
        },
    );

    let mut schedule = builder.build().map_err(|e| e.to_string())?;
    runtime.step(&mut schedule).map_err(|e| e.to_string())?;

    let frame = runtime
        .world()
        .resource::<FrameControl>()
        .map_or(0, |f| f.frame_number);
    runtime.shutdown_headless()?;
    println!(
        "Completed headless RenderGraph frame #{frame} via Cerberus Schedule ({} worker thread(s)).",
        runtime.pool().thread_count()
    );
    emit_trace_output(trace_sink.as_ref(), cli.trace_json.as_ref())?;
    Ok(())
}

fn run_windowed(cli: &CliOptions) -> Result<(), String> {
    let preference = cli.preference;
    let max_frames = cli.max_frames;
    let mut platform = Platform::new_native().map_err(|e| e.to_string())?;
    let window_id = platform
        .create_window(&WindowDesc {
            title: "Replicant Engine".to_string(),
            logical_size: LogicalSize::new(1280.0, 720.0),
            resizable: true,
            decorated: true,
            visible: true,
            ..WindowDesc::default()
        })
        .map_err(|e| e.to_string())?;

    let (mut engine, viewport) = {
        let surface_target = platform
            .surface_target(window_id)
            .map_err(|e| e.to_string())?;
        let extent = surface_target.physical_extent;

        let config = GraphicsConfig {
            application_name: "replicant".to_string(),
            backend_preference: preference,
            enable_validation: cli.validation,
            present_mode: PresentMode::Fifo,
            ..GraphicsConfig::default()
        };
        GraphicsEngine::new_with_surface(config, &surface_target, extent.width, extent.height)
            .map_err(|e| e.to_string())?
    };

    let initial_dim = viewport.dimensions();
    let initial_aspect = (initial_dim.0.max(1) as f32) / (initial_dim.1.max(1) as f32);
    println!(
        "Opened {} window ({}x{}) presenting via {} on '{}' (Slang target: {}).",
        platform.backend_kind(),
        initial_dim.0,
        initial_dim.1,
        engine.active_backend(),
        engine.adapter_info().name,
        engine.active_slang_target()
    );
    println!(
        "Controls: WASD moves camera | P pauses sim | 1/2/3 sets 0.25x/1x/2x time scale | ESC or Close exits."
    );

    // Build GPU shaders, pipelines, materials, procedural meshes, and ring-buffered instance pool.
    let mut shaders = ShaderLibrary::new();
    let mut pipelines = PipelineRegistry::new();
    let mut layouts = VertexLayoutRegistry::new();
    let mut materials = MaterialRegistry::new();
    let mut meshes = MeshRegistry::new();

    let program = pipelines.register_builtin_mesh_unlit_program(&mut shaders);
    let layout_hash = layouts.register_instanced_mesh_default();
    let targets =
        PhaseTargetTable::for_viewport(viewport.format(), Some(TextureFormat::Depth32Float));

    // Generate and upload procedural textures (with GPU mipmaps) + an anisotropic sampler.
    let uv_grid_tex = ProceduralTextureData::uv_grid(256, 256, 8)
        .upload(&mut engine, Some("demo_uv_grid".to_string()), true)
        .map_err(|e| e.to_string())?;
    let checker_tex = ProceduralTextureData::checkerboard(
        256,
        256,
        32,
        [210, 220, 235, 255],
        [45, 58, 78, 255],
    )
    .upload(&mut engine, Some("demo_ground_checker".to_string()), true)
    .map_err(|e| e.to_string())?;
    let demo_sampler = engine
        .create_sampler(&SamplerDesc::anisotropic_repeat(8.0).with_label("demo_aniso_repeat"))
        .map_err(|e| e.to_string())?;

    let (uv_grid_pc, ground_pc) = if let (Some(uv_idx), Some(checker_idx), Ok(smp_idx)) = (
        engine
            .texture_bindless_index(uv_grid_tex)
            .map_err(|e| e.to_string())?,
        engine
            .texture_bindless_index(checker_tex)
            .map_err(|e| e.to_string())?,
        engine.sampler_bindless_index(demo_sampler),
    ) {
        (
            MaterialPushConstants::default().with_albedo_texture(uv_idx, smp_idx),
            MaterialPushConstants::default().with_albedo_texture(checker_idx, smp_idx),
        )
    } else {
        (
            MaterialPushConstants::default(),
            MaterialPushConstants::default(),
        )
    };

    let unlit_mat = materials.create_material(
        MaterialDesc::new(program)
            .with_label("demo_uv_grid_unlit")
            .with_phases(DrawPhaseMask::OPAQUE)
            .with_material_push_constants(uv_grid_pc),
    );
    let ground_mat = materials.create_material(
        MaterialDesc::new(program)
            .with_label("demo_checker_ground")
            .with_phases(DrawPhaseMask::OPAQUE)
            .with_material_push_constants(ground_pc),
    );
    materials
        .prepare_material_for_layout(
            unlit_mat,
            layout_hash,
            &mut engine,
            &mut pipelines,
            &mut shaders,
            &layouts,
            &targets,
        )
        .map_err(|e| e.to_string())?;
    materials
        .prepare_material_for_layout(
            ground_mat,
            layout_hash,
            &mut engine,
            &mut pipelines,
            &mut shaders,
            &layouts,
            &targets,
        )
        .map_err(|e| e.to_string())?;

    let teapot_mesh = meshes
        .upload_mesh(&mut engine, &primitives::utah_teapot_2026(1.4), layout_hash)
        .map_err(|e| e.to_string())?;
    let sphere_mesh = meshes
        .upload_mesh(&mut engine, &primitives::uv_sphere(0.4, 24, 16), layout_hash)
        .map_err(|e| e.to_string())?;
    let plane_mesh = meshes
        .upload_mesh(&mut engine, &primitives::plane(8.0, 8.0), layout_hash)
        .map_err(|e| e.to_string())?;

    let instance_pool =
        FrameInstanceBufferPool::new(&mut engine, 1, 64, Some("demo_scene_instances"))
            .map_err(|e| e.to_string())?;

    let (mut runtime, trace_sink) = create_runtime(cli.threads, cli.trace, cli.trace_json.as_ref());
    {
        let actions = runtime
            .world_mut()
            .resource_mut::<ActionMap>()
            .expect("ActionMap resource must be registered");
        actions
            .bind_action("quit", InputBinding::Key(KeyCode::Escape))
            .bind_action("toggle_pause", InputBinding::Key(KeyCode::KeyP))
            .bind_action("time_slow", InputBinding::Key(KeyCode::Digit1))
            .bind_action("time_normal", InputBinding::Key(KeyCode::Digit2))
            .bind_action("time_fast", InputBinding::Key(KeyCode::Digit3))
            .bind_axis_2d(
                "move",
                Axis2DSource::WasdKeys {
                    up: KeyCode::KeyW,
                    down: KeyCode::KeyS,
                    left: KeyCode::KeyA,
                    right: KeyCode::KeyD,
                },
            )
            .bind_axis_2d("move", Axis2DSource::GamepadLeftStick { gamepad_id: 0 })
            .bind_axis_2d("look", Axis2DSource::RawMouseDelta { sensitivity: 0.002 });

        let render_settings = runtime
            .world_mut()
            .resource_mut::<ViewportRenderSettings>()
            .expect("ViewportRenderSettings must be registered");
        render_settings.clear_color = [0.06, 0.08, 0.14, 1.0];
        render_settings.depth_format = Some(TextureFormat::Depth32Float);
    }

    runtime
        .world_mut()
        .insert_resource(DemoSceneState::default());
    runtime.world_mut().insert_resource(meshes);
    runtime.world_mut().insert_resource(materials);
    runtime.world_mut().insert_resource(instance_pool);

    // Spawn main camera, spinning center cube, orbiting sphere, and ground plane.
    {
        let world = runtime.world_mut();
        let cam_entity = spawn_spatial(
            world,
            Transform::from_xyz(0.0, 1.8, 4.5).looking_at(Vec3::ZERO, Vec3::Y),
        );
        world
            .add_component(
                cam_entity,
                Camera::perspective(60.0_f32.to_radians(), initial_aspect, 0.1, 100.0),
            )
            .unwrap();

        let teapot_entity = spawn_spatial(world, Transform::from_xyz(0.0, 0.15, 0.0));
        world
            .add_component(teapot_entity, MeshRenderer::new(teapot_mesh, unlit_mat))
            .unwrap();
        world
            .add_component(teapot_entity, SpinTag { speed: 0.7 })
            .unwrap();

        let sphere_entity = spawn_spatial(world, Transform::from_xyz(2.0, 0.8, 0.0));
        world
            .add_component(sphere_entity, MeshRenderer::new(sphere_mesh, unlit_mat))
            .unwrap();
        world
            .add_component(
                sphere_entity,
                OrbitTag {
                    radius: 2.0,
                    speed: 1.4,
                    height: 0.8,
                },
            )
            .unwrap();

        let ground_entity = spawn_spatial(world, Transform::from_xyz(0.0, -0.8, 0.0));
        world
            .add_component(ground_entity, MeshRenderer::new(plane_mesh, ground_mat))
            .unwrap();
    }

    runtime.attach_windowed(platform, engine, viewport, window_id, max_frames);

    let mut pre_builder = runtime.schedule_builder("pre_update");
    let pump = pre_builder.add_system(pump_platform_events_system);
    let handle_window = pre_builder.add_system(handle_window_events_system);
    let sync_aspect = pre_builder.add_system(sync_camera_aspect_system);
    let check_quit = pre_builder.add_system(check_quit_action_system);
    let time_controls = pre_builder.add_system(handle_time_controls_system);
    pre_builder
        .before(pump, handle_window)
        .before(pump, sync_aspect)
        .before(pump, check_quit)
        .before(pump, time_controls);
    let mut pre_update = pre_builder.build().map_err(|e| e.to_string())?;

    let mut fixed_builder = runtime.schedule_builder("fixed_update");
    let animate_spinners = fixed_builder.add_system(animate_spinners_system);
    let animate_orbiters = fixed_builder.add_system(animate_orbiters_system);
    fixed_builder.before(animate_spinners, animate_orbiters);
    let mut fixed_update = fixed_builder.build().map_err(|e| e.to_string())?;

    let mut update_builder = runtime.schedule_builder("windowed_frame");
    let clear_lists = update_builder.add_system(clear_draw_lists_system);
    let update_camera = update_builder.add_system(update_demo_camera_system);
    let propagate_transforms = update_builder.add_system(propagate_transforms_system);
    let extract = update_builder.add_system(extract_scene_system);
    let upload_instances = update_builder.add_system(upload_frame_instances_system);
    let compile = update_builder.add_system(compile_scene_draw_lists_system);
    let render = update_builder.add_system(render_viewport_draw_lists_system);
    let title = update_builder.add_system(update_window_title_system);

    update_builder
        .before(update_camera, propagate_transforms)
        .before(propagate_transforms, extract)
        .before(clear_lists, extract)
        .before(extract, upload_instances)
        .before(upload_instances, compile)
        .before(compile, render)
        .before(render, title)
        .with_weight(render, 500);

    let mut update_schedule = update_builder.build().map_err(|e| e.to_string())?;

    // Drop startup/upload elapsed time before entering the frame loop.
    runtime.reset_clock();

    let mut loop_error: Option<String> = None;
    while runtime.is_running() {
        if let Err(err) = runtime.step_frame(FrameSchedules {
            pre_update: Some(&mut pre_update),
            fixed_update: Some(&mut fixed_update),
            update: &mut update_schedule,
        }) {
            loop_error = Some(err.to_string());
            break;
        }
    }

    let presented_frames = runtime.presented_frames();
    // Retire scene GPU resources before shutting down the viewport and device.
    {
        let mut meshes = runtime.world_mut().remove_resource::<MeshRegistry>();
        let instance_pool = runtime
            .world_mut()
            .remove_resource::<FrameInstanceBufferPool>();
        if let Some(engine) = runtime
            .world_mut()
            .non_send_resource_mut::<GraphicsEngine>()
        {
            if let Some(m) = meshes.as_mut() {
                let _ = m.retire_all(engine);
            }
            if let Some(p) = instance_pool {
                let _ = p.retire(engine);
            }
            let _ = engine.retire_texture(uv_grid_tex);
            let _ = engine.retire_texture(checker_tex);
            let _ = engine.retire_sampler(demo_sampler);
            let _ = pipelines.invalidate_all(engine);
            let _ = shaders.retire_all(engine);
        }
    }
    // Critical teardown ordering: idle GPU & destroy VkSwapchainKHR/VkSurfaceKHR BEFORE DestroyWindow(HWND).
    runtime.shutdown_windowed()?;

    if let Some(err) = loop_error {
        return Err(err);
    }

    println!(
        "Cleanly shut down after presenting {presented_frames} frame(s) via Cerberus Schedule ({} worker thread(s)).",
        runtime.pool().thread_count()
    );
    emit_trace_output(trace_sink.as_ref(), cli.trace_json.as_ref())?;
    Ok(())
}

fn main() {
    let cli = match parse_cli_args() {
        Ok(opts) => opts,
        Err(err) => {
            eprintln!("Argument error: {err}");
            std::process::exit(2);
        }
    };

    print_backend_probe();
    if cli.probe_only {
        return;
    }

    match enumerate_adapters(cli.preference) {
        Ok((backend, adapters)) if adapters.is_empty() => {
            println!("\n{backend} initialized, but no physical GPU adapters were found.");
            return;
        }
        Ok((backend, adapters)) => {
            println!(
                "\nDiscovered {} adapter(s) via {} (Slang target: {}):",
                adapters.len(),
                backend,
                backend.slang_target()
            );
            for adapter in &adapters {
                println!(
                    "  [{}] {} ({:?}) - API {}, queues(gfx={}, compute={}, xfer={})",
                    adapter.adapter_index,
                    adapter.name,
                    adapter.adapter_type,
                    adapter.api_version,
                    adapter.queue_capabilities.graphics,
                    adapter.queue_capabilities.compute,
                    adapter.queue_capabilities.transfer,
                );
            }
        }
        Err(err) => {
            eprintln!(
                "\nFailed to initialize graphics backend ({}): {err}",
                cli.preference
            );
            std::process::exit(1);
        }
    }

    let result = if cli.headless {
        run_headless(&cli)
    } else {
        run_windowed(&cli)
    };

    if let Err(err) = result {
        eprintln!("Runtime error: {err}");
        std::process::exit(1);
    }
}
