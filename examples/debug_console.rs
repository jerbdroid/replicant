//! Interactive Debug Console + Screen-Space Text Rendering example.
//!
//! Demonstrates:
//! - Opt-in `TextPlugin` + `DebugText` immediate-mode HUD rendering
//! - Opt-in `ConsolePlugin` with drop-down overlay, CVars, custom commands, and `log` capture
//! - Works seamlessly on top of `ViewportRenderPlugin` (and `HdrForwardPlugin`)
//!
//! Run interactively:
//!   cargo run --example debug_console
//!
//! Run headless smoke test:
//!   cargo run --example debug_console -- --headless --max-frames 3

use std::time::Duration;

use replicant::app::{App, PluginGroup, ScheduleLabel, Time};
use replicant::cerberus::ecs::{QueryView, World};
use replicant::cerberus::scheduler::{Res, ResMut};
use replicant::console::{CVarRegistry, ConsoleAppExt, set_cvar_in_world};
use replicant::gfx::{
    DrawPhaseMask, GraphicsConfig, GraphicsEngine, MaterialDesc, MaterialPushConstants,
    MaterialRegistry, MeshRegistry, PhaseTargetTable, PipelineRegistry, PresentMode, ShaderLibrary,
    TextureFormat, VertexLayoutRegistry, ViewportSurface, primitives,
};
use replicant::plugins::{
    ConsolePlugin, DebugText, DefaultPlugins, GraphicsPlugin, TaskPoolPlugin, TextPlugin,
    ViewportRenderPlugin, WindowPlugin,
};
use replicant::runtime::ViewportRenderSettings;
use replicant::scene::{Camera, MeshRenderer, Transform, spawn_spatial};
use replicant::text::Rect;
use replicant::{Quat, Vec2, Vec3};

struct SpinTarget;

fn parse_args() -> (bool, Option<u64>) {
    let mut headless = false;
    let mut max_frames = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--headless" => headless = true,
            "--max-frames" => {
                if let Some(v) = args.next() {
                    max_frames = v.parse().ok();
                }
            }
            _ => {}
        }
    }
    (headless, max_frames)
}

fn setup_scene(world: &mut World) {
    let color_format = world
        .non_send_resource::<ViewportSurface>()
        .map_or(TextureFormat::Rgba8Unorm, ViewportSurface::format);

    let mut shaders = world.remove_resource::<ShaderLibrary>().unwrap();
    let mut materials = world.remove_resource::<MaterialRegistry>().unwrap();
    let mut pipelines = world.remove_resource::<PipelineRegistry>().unwrap();
    let mut meshes = world.remove_resource::<MeshRegistry>().unwrap();
    let mut layouts = world.remove_resource::<VertexLayoutRegistry>().unwrap();

    let (mesh_id, material_id) = {
        let engine = world.non_send_resource_mut::<GraphicsEngine>().unwrap();

        let program = pipelines.register_builtin_mesh_unlit_program(&mut shaders);
        let layout_hash = layouts.register_instanced_mesh_default();
        let targets =
            PhaseTargetTable::for_viewport(color_format, Some(TextureFormat::Depth32Float));

        let pc = MaterialPushConstants {
            base_color: [0.88, 0.52, 0.28, 1.0],
            ..MaterialPushConstants::default()
        };
        let mat_id = materials.create_material(
            MaterialDesc::new(program)
                .with_label("teapot_unlit")
                .with_phases(DrawPhaseMask::OPAQUE)
                .with_material_push_constants(pc),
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
            .expect("prepare material");

        let mesh_id = meshes
            .upload_mesh(engine, &primitives::utah_teapot_2026(1.3), layout_hash)
            .expect("upload teapot");
        (mesh_id, mat_id)
    };

    world.insert_resource(layouts);
    world.insert_resource(meshes);
    world.insert_resource(pipelines);
    world.insert_resource(materials);
    world.insert_resource(shaders);

    let teapot = spawn_spatial(world, Transform::from_xyz(0.0, -0.5, 0.0));
    world
        .add_component(teapot, MeshRenderer::new(mesh_id, material_id))
        .unwrap();
    world.add_component(teapot, SpinTarget).unwrap();

    let cam = spawn_spatial(
        world,
        Transform::from_xyz(0.0, 1.4, 4.2).looking_at(Vec3::ZERO, Vec3::Y),
    );
    world
        .add_component(
            cam,
            Camera::perspective(55.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0),
        )
        .unwrap();

    log::info!("Debug console demo initialized. Press ` or F1 to open the console.");
}

fn spin_system(
    time: Res<Time>,
    cvars: Res<CVarRegistry>,
    mut query: QueryView<(&SpinTarget, &mut Transform)>,
) {
    let speed = cvars.get_f32("demo.spin_speed").unwrap_or(0.6);
    let angle = time.elapsed_secs() * speed;
    for (_, transform) in query.iter_mut() {
        transform.rotation = Quat::from_rotation_y(angle);
    }
}

fn hud_hint_system(time: Res<Time>, cvars: Res<CVarRegistry>, mut text: ResMut<DebugText>) {
    let hint = format!(
        "Press ` or F1 for Debug Console | time.scale={:.2} | demo.spin_speed={:.2} | Try: hud.fps true",
        time.effective_scale(),
        cvars.get_f32("demo.spin_speed").unwrap_or(0.6)
    );
    text.rect(Rect::new(8.0, 680.0, 1180.0, 26.0), [10, 14, 22, 165]);
    text.print_colored(Vec2::new(14.0, 684.0), hint, [215, 230, 250, 255]);
}

fn main() {
    let (headless, max_frames) = parse_args();

    let mut app = App::new();

    if headless {
        app.add_plugins(
            DefaultPlugins
                .set(WindowPlugin::disabled())
                .set(GraphicsPlugin::headless(GraphicsConfig {
                    application_name: "replicant_debug_console_headless".to_string(),
                    enable_validation: false,
                    ..GraphicsConfig::default()
                }))
                .add(TextPlugin::default())
                .add(ConsolePlugin::default()),
        );
    } else {
        let mut window = WindowPlugin::with_title("Replicant — Debug Console & Text Demo");
        window.max_frames = max_frames;
        let viewport_settings = ViewportRenderSettings {
            clear_color: [0.05, 0.07, 0.11, 1.0],
            depth_format: Some(TextureFormat::Depth32Float),
            ..ViewportRenderSettings::default()
        };
        app.add_plugins(
            DefaultPlugins
                .set(TaskPoolPlugin {
                    threads: Some(5),
                    trace: true,
                    trace_json: None,
                })
                .set(window)
                .set(GraphicsPlugin {
                    config: GraphicsConfig {
                        application_name: "replicant_debug_console".to_string(),
                        present_mode: PresentMode::Fifo,
                        ..GraphicsConfig::default()
                    },
                    headless: false,
                })
                .set(ViewportRenderPlugin::with_settings(viewport_settings))
                .add(TextPlugin::default())
                .add(ConsolePlugin {
                    echo_logs_to_stderr: true,
                    ..ConsolePlugin::default()
                }),
        );
    }

    app.register_cvar("demo.spin_speed", 0.6f64, "Teapot rotation speed (rad/s).")
        .add_console_command(
            "spin",
            "Set teapot rotation speed in rad/s (shortcut for demo.spin_speed).",
            |world, args, out| {
                let speed: f64 = args.get(0)?;
                set_cvar_in_world(world, "demo.spin_speed", &speed.to_string())?;
                out.info(format!("spin speed set to {speed:.2} rad/s"));
                Ok(())
            },
        );

    app.add_systems(ScheduleLabel::Startup, setup_scene)
        .add_systems(ScheduleLabel::Update, (spin_system, hud_hint_system));

    if headless {
        let mut built = app.build().expect("failed to build debug_console app");
        built.run_startup().expect("startup failed");
        let frames = max_frames.unwrap_or(3);
        for _ in 0..frames {
            built
                .update_with_delta(Duration::from_millis(16))
                .expect("headless update failed");
        }
        built.shutdown().expect("shutdown failed");
    } else {
        app.run().expect("debug_console run failed");
    }
}
