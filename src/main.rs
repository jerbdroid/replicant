use replicant::gfx::{
    BackendPreference, GraphicsConfig, GraphicsEngine, LoadOp, StoreOp, TextureFormat,
    enumerate_adapters, probe_backends,
};

struct CliOptions {
    preference: BackendPreference,
    probe_only: bool,
}

fn parse_cli_args() -> Result<CliOptions, String> {
    let mut preference = BackendPreference::Auto;
    let mut probe_only = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--probe" | "--list-backends" => {
                probe_only = true;
            }
            "--backend" | "-b" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing value after --backend (expected auto|vulkan|dx12|metal)".to_string())?;
                preference = value.parse()?;
            }
            _ if arg.starts_with("--backend=") => {
                let value = &arg["--backend=".len()..];
                preference = value.parse()?;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: replicant [--backend auto|vulkan|dx12|metal] [--probe]\n\
                     \n\
                     Options:\n\
                       -b, --backend <NAME>   Runtime graphics backend selection (default: auto)\n\
                           --probe            Probe all backends (Vulkan, DirectX 12, Metal) on this OS"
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

    println!("\nInitializing Replicant Graphics (preference: {})...", cli.preference);

    match enumerate_adapters(cli.preference) {
        Ok((backend, adapters)) if adapters.is_empty() => {
            println!("{backend} initialized, but no physical GPU adapters were found.");
            return;
        }
        Ok((backend, adapters)) => {
            println!(
                "Discovered {} adapter(s) via {} (Slang target: {}):",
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
            eprintln!("Failed to initialize graphics backend ({}): {err}", cli.preference);
            std::process::exit(1);
        }
    }

    let config = GraphicsConfig {
        application_name: "replicant".to_string(),
        backend_preference: cli.preference,
        ..GraphicsConfig::default()
    };

    let mut engine = match GraphicsEngine::new(config) {
        Ok(engine) => engine,
        Err(err) => {
            eprintln!("Failed to create logical device: {err}");
            std::process::exit(1);
        }
    };

    println!(
        "\nSelected active device: '{}' on {} (Slang target: {})",
        engine.adapter_info().name,
        engine.active_backend(),
        engine.active_slang_target()
    );

    let frame_result = engine.execute_frame(|graph| {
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
    });

    match frame_result {
        Ok(frame) => {
            let completed = engine.completed_frame().unwrap_or(0);
            println!(
                "Executed RenderGraph frame #{frame} (timeline fence completed: #{completed})."
            );
        }
        Err(err) => {
            eprintln!("Failed to execute RenderGraph frame: {err}");
            std::process::exit(1);
        }
    }

    if let Err(err) = engine.wait_idle() {
        eprintln!("Failed waiting for GPU idle: {err}");
        std::process::exit(1);
    }
}
