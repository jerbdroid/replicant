use std::path::PathBuf;

use cerberus::ecs::{QueryView, World};
use cerberus::scheduler::{NonSend, NonSendMut, Res, ResMut, TaskPool};
use replicant::app::{
    App, AppControl, IntoSystemConfigs, PluginGroup, PreUpdateSet, RenderSet, ScheduleLabel,
    UpdateSet,
};
use replicant::console::{CVarRegistry, ConsoleAppExt, set_cvar_in_world};
use replicant::gfx::{
    BackendPreference, DrawPhaseMask, GraphicsConfig, GraphicsEngine, LoadOp, MaterialDesc,
    MaterialPushConstants, MaterialRegistry, MeshRegistry, PhaseTargetTable, PipelineRegistry,
    PresentMode, ProceduralTextureData, RhiError, SamplerDesc, SamplerId, ShaderLibrary, StoreOp,
    TextureFormat, TextureId, VertexLayoutRegistry, ViewportSurface, enumerate_adapters,
    primitives, probe_backends,
};
use replicant::platform::{ActionMap, Axis2DSource, InputBinding, InputState, KeyCode, Platform};
use replicant::plugins::{
    ConsolePlugin, DebugDrawPlugin, DefaultPlugins, GraphicsPlugin, MinimalPlugins, TaskPoolPlugin,
    TextPlugin, ViewportRenderPlugin, WindowPlugin,
};
use replicant::runtime::{FrameControl, ViewportRenderSettings};
use replicant::scene::{Camera, MeshRenderer, Transform, WorldBounds, spawn_spatial};
use replicant::time::{FixedTime, Time};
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

/// Holds procedural GPU handles created by the demo so `Shutdown` retires them cleanly.
struct DemoGpuHandles {
    uv_grid_tex: TextureId,
    checker_tex: TextureId,
    demo_sampler: SamplerId,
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
    cvars: Res<CVarRegistry>,
    mut spinners: QueryView<(&mut Transform, &SpinTag)>,
) {
    let t = fixed_time.elapsed_secs();
    let speed = cvars.get_f32("demo.spin_speed").unwrap_or(0.6);
    spinners.for_each_slices(|_, (transforms, tags)| {
        for (tf, tag) in transforms.iter_mut().zip(tags.iter()) {
            tf.rotation = Quat::from_rotation_y(t * tag.speed + speed)
                * Quat::from_rotation_x(t * (tag.speed + speed) * 0.6);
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
            tf.translation = Vec3::new(
                angle.cos() * tag.radius,
                tag.height,
                angle.sin() * tag.radius,
            );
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

fn setup_demo_scene_system(world: &mut World) -> Result<(), String> {
    let (initial_dim, viewport_format) = {
        let vp = world
            .non_send_resource::<ViewportSurface>()
            .ok_or("ViewportSurface missing")?;
        (vp.dimensions(), vp.format())
    };
    let initial_aspect = (initial_dim.0.max(1) as f32) / (initial_dim.1.max(1) as f32);

    {
        let platform = world
            .non_send_resource::<Platform>()
            .ok_or("Platform missing")?;
        let engine = world
            .non_send_resource::<GraphicsEngine>()
            .ok_or("GraphicsEngine missing")?;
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
    }

    if let Some(actions) = world.resource_mut::<ActionMap>() {
        actions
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
            .bind_axis_2d(
                "move",
                Axis2DSource::GamepadLeftStick {
                    gamepad_id: Some(0),
                },
            )
            .bind_axis_2d("look", Axis2DSource::RawMouseDelta { sensitivity: 0.002 });
    }

    // Pull registries & engine temporarily to upload procedural textures, materials, and meshes.
    let mut shaders = world.remove_resource::<ShaderLibrary>().unwrap();
    let mut pipelines = world.remove_resource::<PipelineRegistry>().unwrap();
    let mut layouts = world.remove_resource::<VertexLayoutRegistry>().unwrap();
    let mut materials = world.remove_resource::<MaterialRegistry>().unwrap();
    let mut meshes = world.remove_resource::<MeshRegistry>().unwrap();
    let mut engine = world.remove_non_send_resource::<GraphicsEngine>().unwrap();

    let program = pipelines.register_builtin_mesh_unlit_program(&mut shaders);
    let layout_hash = layouts.register_instanced_mesh_default();
    let targets =
        PhaseTargetTable::for_viewport(viewport_format, Some(TextureFormat::Depth32Float));

    let upload_res = (|| -> Result<_, String> {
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
            .upload_mesh(
                &mut engine,
                &primitives::uv_sphere(0.4, 24, 16),
                layout_hash,
            )
            .map_err(|e| e.to_string())?;
        let plane_mesh = meshes
            .upload_mesh(&mut engine, &primitives::plane(8.0, 8.0), layout_hash)
            .map_err(|e| e.to_string())?;

        Ok((
            DemoGpuHandles {
                uv_grid_tex,
                checker_tex,
                demo_sampler,
            },
            unlit_mat,
            ground_mat,
            teapot_mesh,
            sphere_mesh,
            plane_mesh,
        ))
    })();

    world.insert_non_send_resource(engine);
    world.insert_resource(shaders);
    world.insert_resource(pipelines);
    world.insert_resource(layouts);
    world.insert_resource(materials);
    world.insert_resource(meshes);

    let (gpu_handles, unlit_mat, ground_mat, teapot_mesh, sphere_mesh, plane_mesh) = upload_res?;
    world.insert_resource(gpu_handles);

    // Spawn main camera, spinning teapot, orbiting sphere, and ground plane.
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
        .add_component(teapot_entity, WorldBounds::new())
        .unwrap();
    world
        .add_component(teapot_entity, SpinTag { speed: 0.7 })
        .unwrap();

    let sphere_entity = spawn_spatial(world, Transform::from_xyz(2.0, 0.8, 0.0));
    world
        .add_component(sphere_entity, MeshRenderer::new(sphere_mesh, unlit_mat))
        .unwrap();
    world
        .add_component(sphere_entity, WorldBounds::new())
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

    Ok(())
}

fn retire_demo_gpu_handles_system(world: &mut World) {
    let presented = world
        .resource::<FrameControl>()
        .map_or(0, |f| f.presented_frames);
    let threads = world
        .resource::<TaskPool>()
        .map_or(1, TaskPool::thread_count);

    if let Some(handles) = world.remove_resource::<DemoGpuHandles>()
        && let Some(engine) = world.non_send_resource_mut::<GraphicsEngine>()
    {
        let _ = engine.retire_texture(handles.uv_grid_tex);
        let _ = engine.retire_texture(handles.checker_tex);
        let _ = engine.retire_sampler(handles.demo_sampler);
    }

    println!(
        "Cleanly shut down after presenting {presented} frame(s) via Cerberus Schedule ({threads} worker thread(s))."
    );
}

fn run_headless(cli: &CliOptions) -> Result<(), String> {
    let mut app = App::new();
    app.add_plugins(
        MinimalPlugins
            .set(TaskPoolPlugin {
                threads: cli.threads,
                trace: cli.trace,
                trace_json: cli.trace_json.clone(),
            })
            .add(GraphicsPlugin::headless(GraphicsConfig {
                application_name: "replicant".to_string(),
                backend_preference: cli.preference,
                enable_validation: cli.validation,
                ..GraphicsConfig::default()
            })),
    )
    .init_resource::<FrameControl>()
    .add_systems(ScheduleLabel::Startup, |engine: NonSend<GraphicsEngine>| {
        println!(
            "Initialized headless device '{}' on {} (Slang target: {}).",
            engine.adapter_info().name,
            engine.active_backend(),
            engine.active_slang_target()
        );
    })
    .add_systems(
        ScheduleLabel::Render,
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
    )
    .add_systems(
        ScheduleLabel::Shutdown,
        |frame: Res<FrameControl>, pool: Res<TaskPool>| {
            println!(
                "Completed headless RenderGraph frame #{} via Cerberus Schedule ({} worker thread(s)).",
                frame.frame_number,
                pool.thread_count()
            );
        },
    );

    app.world_mut()
        .resource_mut::<AppControl>()
        .unwrap()
        .max_frames = Some(cli.max_frames.unwrap_or(1));

    app.run().map_err(|e| e.to_string())
}

fn run_windowed(cli: &CliOptions) -> Result<(), String> {
    let mut window_plugin = WindowPlugin::with_title("Replicant Engine");
    window_plugin.max_frames = cli.max_frames;

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(TaskPoolPlugin {
                threads: cli.threads,
                trace: cli.trace,
                trace_json: cli.trace_json.clone(),
            })
            .set(window_plugin)
            .set(GraphicsPlugin {
                config: GraphicsConfig {
                    application_name: "replicant".to_string(),
                    backend_preference: cli.preference,
                    enable_validation: cli.validation,
                    present_mode: PresentMode::Fifo,
                    ..GraphicsConfig::default()
                },
                headless: false,
            })
            .set(ViewportRenderPlugin::with_settings(
                ViewportRenderSettings {
                    clear_color: [0.06, 0.08, 0.14, 1.0],
                    depth_format: Some(TextureFormat::Depth32Float),
                    ..ViewportRenderSettings::default()
                },
            ))
            .add(TextPlugin::default())
            .add(ConsolePlugin {
                echo_logs_to_stderr: true,
                ..ConsolePlugin::default()
            })
            .add(DebugDrawPlugin::default()),
    )
    .insert_resource(DemoSceneState::default())
    .add_systems(ScheduleLabel::Startup, setup_demo_scene_system)
    .add_systems(
        ScheduleLabel::PreUpdate,
        handle_time_controls_system.after(PreUpdateSet::Input),
    )
    .add_systems(
        ScheduleLabel::FixedUpdate,
        (animate_spinners_system, animate_orbiters_system).chain(),
    )
    .add_systems(
        ScheduleLabel::Update,
        update_demo_camera_system.in_set(UpdateSet::Gameplay),
    )
    .add_systems(
        ScheduleLabel::Render,
        update_window_title_system.after(RenderSet::Submit),
    )
    .add_systems(ScheduleLabel::Shutdown, retire_demo_gpu_handles_system);

    app.register_cvar("demo.spin_speed", 0.6f64, "Teapot rotation speed (rad/s).");
    // .add_console_command(
    //     "spin",
    //     "Set teapot rotation speed in rad/s (shortcut for demo.spin_speed).",
    //     |world, args, out| {
    //         let speed: f64 = args.get(0)?;
    //         set_cvar_in_world(world, "demo.spin_speed", &speed.to_string())?;
    //         out.info(format!("spin speed set to {speed:.2} rad/s"));
    //         Ok(())
    //     },
    // );

    app.run().map_err(|e| e.to_string())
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
