use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use cerberus::scheduler::{NonSend, NonSendMut, Res, ResMut, SystemOutcome};
use replicant::gfx::{
    BackendPreference, GraphicsConfig, GraphicsEngine, LoadOp, PresentMode, RhiError, StoreOp,
    SurfaceFrameStatus, TextureFormat, ViewportSurface, enumerate_adapters, probe_backends,
};
use replicant::platform::{
    ActionMap, Axis2DSource, InputBinding, InputState, KeyCode, LogicalSize, Platform, WindowDesc,
};
use replicant::runtime::{
    EngineRuntime, FrameControl, check_quit_action_system, handle_window_events_system,
    pump_platform_events_system,
};
use replicant::trace::EngineTraceSink;

struct CliOptions {
    preference: BackendPreference,
    probe_only: bool,
    headless: bool,
    max_frames: Option<u64>,
    threads: Option<usize>,
    trace: bool,
    trace_json: Option<PathBuf>,
}

fn parse_cli_args() -> Result<CliOptions, String> {
    let mut preference = BackendPreference::Auto;
    let mut probe_only = false;
    let mut headless = false;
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

struct DemoSceneState {
    start_time: Instant,
    color_offset: [f32; 2],
    clear_color: [f32; 4],
}

impl Default for DemoSceneState {
    fn default() -> Self {
        Self {
            start_time: Instant::now(),
            color_offset: [0.0, 0.0],
            clear_color: [0.08, 0.12, 0.22, 1.0],
        }
    }
}

fn update_demo_scene_system(
    actions: Res<ActionMap>,
    input_state: Res<InputState>,
    mut scene: ResMut<DemoSceneState>,
) {
    let move_axis = actions.axis_2d("move", &input_state);
    scene.color_offset[0] = (scene.color_offset[0] + move_axis[0] * 0.02).clamp(-0.3, 0.3);
    scene.color_offset[1] = (scene.color_offset[1] + move_axis[1] * 0.02).clamp(-0.3, 0.3);

    let look_axis = actions.axis_2d("look", &input_state);
    if look_axis != [0.0, 0.0] {
        println!("look: {:?}", look_axis);
    }

    let t = scene.start_time.elapsed().as_secs_f32();
    scene.clear_color = [
        (0.08 + 0.06 * t.sin() + scene.color_offset[0]).clamp(0.0, 1.0),
        (0.12 + 0.06 * (t * 0.7).cos() + scene.color_offset[1]).clamp(0.0, 1.0),
        0.22 + 0.08 * (t * 1.3).sin(),
        1.0,
    ];
}

fn render_demo_viewport_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut viewport: NonSendMut<ViewportSurface>,
    scene: Res<DemoSceneState>,
    mut frame: ResMut<FrameControl>,
) -> Result<SystemOutcome, RhiError> {
    let clear_color = scene.clear_color;
    let status = engine.render_to_viewport(&mut viewport, |graph, backbuffer, (_w, _h)| {
        graph.add_render_pass("main_swapchain_pass", |pass| {
            pass.write_color(backbuffer, LoadOp::Clear(clear_color), StoreOp::Store);
            move |_encoder| {}
        });
    })?;

    frame.last_frame_status = Some(status);
    match status {
        SurfaceFrameStatus::Presented { frame_number } => {
            frame.frame_number = frame_number;
            frame.presented_frames += 1;
            Ok(SystemOutcome::Continue)
        }
        SurfaceFrameStatus::SkippedMinimized | SurfaceFrameStatus::SkippedOutOfDate => {
            Ok(SystemOutcome::SkipSubgraph)
        }
    }
}

fn update_window_title_system(
    mut platform: NonSendMut<Platform>,
    engine: NonSend<GraphicsEngine>,
    viewport: NonSend<ViewportSurface>,
    frame: Res<FrameControl>,
) {
    let Some(window_id) = frame.primary_window else {
        return;
    };
    let frame_number = frame.frame_number;
    if frame_number == 1 || frame_number % 60 == 0 {
        let (w, h) = viewport.dimensions();
        let title = format!(
            "Replicant | {} ({}) | {}x{} | Frame #{}",
            engine.active_backend(),
            engine.active_slang_target(),
            w,
            h,
            frame_number
        );
        let _ = platform.set_window_title(window_id, &title);
    }
}

fn run_headless(cli: &CliOptions) -> Result<(), String> {
    let config = GraphicsConfig {
        application_name: "replicant".to_string(),
        backend_preference: cli.preference,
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
                    move |encoder| {
                        encoder.draw(3, 1, 0, 0);
                    }
                });

                graph.add_compute_pass("tonemap_cs", |pass| {
                    pass.read_texture(hdr);
                    pass.write_storage_texture(ldr);
                    move |encoder| {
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

    let (engine, viewport) = {
        let surface_target = platform
            .surface_target(window_id)
            .map_err(|e| e.to_string())?;
        let extent = surface_target.physical_extent;

        let config = GraphicsConfig {
            application_name: "replicant".to_string(),
            backend_preference: preference,
            present_mode: PresentMode::Fifo,
            ..GraphicsConfig::default()
        };
        GraphicsEngine::new_with_surface(config, &surface_target, extent.width, extent.height)
            .map_err(|e| e.to_string())?
    };

    let initial_dim = viewport.dimensions();
    println!(
        "Opened {} window ({}x{}) presenting via {} on '{}' (Slang target: {}).",
        platform.backend_kind(),
        initial_dim.0,
        initial_dim.1,
        engine.active_backend(),
        engine.adapter_info().name,
        engine.active_slang_target()
    );
    println!("Controls: WASD adjusts clear color | Resize window freely | ESC or Close exits.");

    let (mut runtime, trace_sink) = create_runtime(cli.threads, cli.trace, cli.trace_json.as_ref());
    {
        let actions = runtime
            .world_mut()
            .resource_mut::<ActionMap>()
            .expect("ActionMap resource must be registered");
        actions
            .bind_action("quit", InputBinding::Key(KeyCode::Escape))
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
    }
    runtime
        .world_mut()
        .insert_resource(DemoSceneState::default());
    runtime.attach_windowed(platform, engine, viewport, window_id, max_frames);

    let mut builder = runtime.schedule_builder("windowed_frame");
    let pump = builder.add_system(pump_platform_events_system);
    let handle_window = builder.add_system(handle_window_events_system);
    let check_quit = builder.add_system(check_quit_action_system);
    let update_scene = builder.add_system(update_demo_scene_system);
    let render = builder.add_system(render_demo_viewport_system);
    let title = builder.add_system(update_window_title_system);

    builder
        .before(pump, handle_window)
        .before(pump, check_quit)
        .before(pump, update_scene)
        .before(handle_window, render)
        .before(check_quit, render)
        .before(update_scene, render)
        .before(render, title)
        .with_weight(render, 500);

    let mut schedule = builder.build().map_err(|e| e.to_string())?;

    let mut loop_error: Option<String> = None;
    while runtime.is_running() {
        if let Err(err) = runtime.step(&mut schedule) {
            loop_error = Some(err.to_string());
            break;
        }
    }

    let presented_frames = runtime.presented_frames();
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
