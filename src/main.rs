use std::time::Instant;

use replicant::gfx::{
    BackendPreference, GraphicsConfig, GraphicsEngine, LoadOp, PresentMode, StoreOp,
    SurfaceFrameStatus, TextureFormat, enumerate_adapters, probe_backends,
};
use replicant::platform::{
    ActionMap, Axis2DSource, InputBinding, InputState, KeyCode, LogicalSize, Platform,
    PlatformEvents, WindowDesc, WindowEvent,
};

struct CliOptions {
    preference: BackendPreference,
    probe_only: bool,
    headless: bool,
    max_frames: Option<u64>,
}

fn parse_cli_args() -> Result<CliOptions, String> {
    let mut preference = BackendPreference::Auto;
    let mut probe_only = false;
    let mut headless = false;
    let mut max_frames = None;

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
            "--help" | "-h" => {
                println!(
                    "Usage: replicant [OPTIONS]\n\
                     \n\
                     Options:\n\
                       -b, --backend <NAME>     Runtime graphics backend: auto|vulkan|dx12|metal (default: auto)\n\
                           --probe              Probe all backends on this OS and exit\n\
                           --headless           Run offscreen RenderGraph execution without opening a window\n\
                           --max-frames <N>     Exit cleanly after presenting N frames"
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

fn run_headless(preference: BackendPreference) -> Result<(), String> {
    let config = GraphicsConfig {
        application_name: "replicant".to_string(),
        backend_preference: preference,
        ..GraphicsConfig::default()
    };
    let mut engine = GraphicsEngine::new(config).map_err(|e| e.to_string())?;
    println!(
        "Initialized headless device '{}' on {} (Slang target: {}).",
        engine.adapter_info().name,
        engine.active_backend(),
        engine.active_slang_target()
    );

    let frame = engine
        .execute_frame(|graph| {
            let hdr = graph.create_color_target("scene_hdr", 1280, 720, TextureFormat::Rgba16Float);
            let ldr = graph.create_color_target("tonemap_ldr", 1280, 720, TextureFormat::Rgba8Unorm);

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
        })
        .map_err(|e| e.to_string())?;

    engine.wait_idle().map_err(|e| e.to_string())?;
    println!("Completed headless RenderGraph frame #{frame}.");
    Ok(())
}

fn run_windowed(preference: BackendPreference, max_frames: Option<u64>) -> Result<(), String> {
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

    let (mut engine, mut viewport) = {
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

    // `InputState`, `ActionMap`, and `PlatformEvents` are `Send + Sync + 'static`,
    // ready to reside directly inside `cerberus::ecs::World` resources and event channels.
    let mut input_state = InputState::new();
    let mut platform_events = PlatformEvents::new();
    let mut actions = ActionMap::new();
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
        .bind_axis_2d("move", Axis2DSource::GamepadLeftStick { gamepad_id: 0 });

    let start_time = Instant::now();
    let mut color_offset = [0.0_f32, 0.0_f32];
    let mut presented_frames = 0_u64;
    let mut running = true;

    // Engine-owned outer loop (ready for `cerberus::scheduler::Schedule::run(&mut world)`).
    while running {
        let pump_status = platform.pump_events(&mut input_state, &mut platform_events);
        if pump_status.should_exit() {
            break;
        }

        for event in &platform_events.window_events {
            match *event {
                WindowEvent::CloseRequested { window } if window == window_id => {
                    running = false;
                }
                WindowEvent::Resized {
                    window,
                    physical_extent,
                }
                | WindowEvent::ScaleFactorChanged {
                    window,
                    physical_extent,
                    ..
                } if window == window_id => {
                    engine.resize_viewport(
                        &mut viewport,
                        physical_extent.width,
                        physical_extent.height,
                    );
                }
                _ => {}
            }
        }

        if !running || actions.is_action_just_pressed("quit", &input_state) {
            break;
        }

        let move_axis = actions.axis_2d("move", &input_state);
        color_offset[0] = (color_offset[0] + move_axis[0] * 0.02).clamp(-0.3, 0.3);
        color_offset[1] = (color_offset[1] + move_axis[1] * 0.02).clamp(-0.3, 0.3);

        let t = start_time.elapsed().as_secs_f32();
        let clear_color = [
            (0.08 + 0.06 * t.sin() + color_offset[0]).clamp(0.0, 1.0),
            (0.12 + 0.06 * (t * 0.7).cos() + color_offset[1]).clamp(0.0, 1.0),
            0.22 + 0.08 * (t * 1.3).sin(),
            1.0,
        ];

        let status = engine
            .render_to_viewport(&mut viewport, |graph, backbuffer, (_w, _h)| {
                graph.add_render_pass("main_swapchain_pass", |pass| {
                    pass.write_color(backbuffer, LoadOp::Clear(clear_color), StoreOp::Store);
                    move |_encoder| {}
                });
            })
            .map_err(|e| e.to_string())?;

        if let SurfaceFrameStatus::Presented { frame_number } = status {
            presented_frames += 1;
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

        if let Some(limit) = max_frames
            && presented_frames >= limit
        {
            break;
        }
    }

    // Critical teardown ordering: idle GPU & destroy VkSwapchainKHR/VkSurfaceKHR BEFORE DestroyWindow(HWND).
    engine
        .destroy_viewport_surface(viewport)
        .map_err(|e| e.to_string())?;
    engine.wait_idle().map_err(|e| e.to_string())?;
    platform
        .destroy_window(window_id)
        .map_err(|e| e.to_string())?;

    println!("Cleanly shut down after presenting {presented_frames} frame(s).");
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
        run_headless(cli.preference)
    } else {
        run_windowed(cli.preference, cli.max_frames)
    };

    if let Err(err) = result {
        eprintln!("Runtime error: {err}");
        std::process::exit(1);
    }
}
