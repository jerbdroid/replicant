//! Interactive Debug Line & Shape Drawing Showcase.
//!
//! Demonstrates:
//! - Opt-in `DebugDrawPlugin` layered on `HdrForwardPlugin` (post-tonemap LDR lines
//!   depth-tested against `hdr_scene_depth`)
//! - Full 3D shape set: lines, gradients, polylines, loops, rays, arrows, points,
//!   AABBs, OBBs, cubes, circles, arcs, spheres, capsules, cylinders, cones,
//!   axes, grids, planes, and camera frustums
//! - All three depth modes: `Test`, `XRay` (occluded faded + visible solid), and `OnTop`
//! - Retained `DebugLifetime::Seconds(f32)` timed bursts
//! - Logical-pixel 2D shapes (`line_2d`, `rect_2d`, `circle_2d`) aligned with `DebugText`
//! - Console CVars (`debug_draw.show_bounds`, `show_cameras`, `show_lights`, `show_grid`,
//!   `show_axes`, `debug_draw.clear`)
//!
//! Run interactively:
//!   cargo run --example debug_draw
//!
//! Run headless smoke test:
//!   cargo run --example debug_draw -- --headless --max-frames 3

use std::f32::consts::FRAC_PI_2;
use std::time::Duration;

use replicant::app::{App, PluginGroup, ScheduleLabel, Time};
use replicant::cerberus::ecs::{QueryView, World};
use replicant::cerberus::scheduler::{Res, ResMut};
use replicant::gfx::{
    Color, DrawPhaseMask, GraphicsConfig, GraphicsEngine, MaterialDesc, MaterialRegistry,
    MeshRegistry, PbrMaterialPushConstants, PhaseTargetTable, PipelineRegistry, PresentMode,
    ShaderLibrary, TextureFormat, VertexLayoutRegistry, ViewId, primitives,
};
use replicant::plugins::{
    ConsolePlugin, DebugDraw, DebugDrawPlugin, DebugStyle, DebugText, DefaultPlugins,
    GraphicsPlugin, HdrForwardPlugin, TaskPoolPlugin, TextPlugin, ViewportRenderPlugin,
    WindowPlugin,
};
use replicant::scene::{
    Camera, DirectionalLight, MeshRenderer, PointLight, SpotLight, Transform, spawn_spatial,
};
use replicant::text::Rect;
use replicant::{Mat4, Quat, Vec2, Vec3};

struct OrbitCamera;

#[derive(Default)]
struct PulseTimer {
    accum: f32,
}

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
    let mut shaders = world.remove_resource::<ShaderLibrary>().unwrap();
    let mut materials = world.remove_resource::<MaterialRegistry>().unwrap();
    let mut pipelines = world.remove_resource::<PipelineRegistry>().unwrap();
    let mut meshes = world.remove_resource::<MeshRegistry>().unwrap();
    let mut layouts = world.remove_resource::<VertexLayoutRegistry>().unwrap();

    let (teapot_mesh, cube_mesh, mat_id) = {
        let engine = world.non_send_resource_mut::<GraphicsEngine>().unwrap();

        let program = pipelines.register_builtin_mesh_pbr_program(&mut shaders);
        let layout_hash = layouts.register_instanced_mesh_default();
        let targets = PhaseTargetTable::for_viewport(
            TextureFormat::Rgba16Float,
            Some(TextureFormat::Depth32Float),
        );

        let pc = PbrMaterialPushConstants {
            base_color_factor: [0.75, 0.45, 0.25, 1.0],
            ..PbrMaterialPushConstants::default()
        };
        let mat_id = materials.create_material(
            MaterialDesc::new(program)
                .with_label("showcase_pbr")
                .with_phases(DrawPhaseMask::OPAQUE)
                .with_pbr_push_constants(pc),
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
            .expect("prepare PBR material");

        let teapot_mesh = meshes
            .upload_mesh(engine, &primitives::utah_teapot_2026(1.3), layout_hash)
            .expect("upload teapot");
        let cube_mesh = meshes
            .upload_mesh(engine, &primitives::unit_cube(), layout_hash)
            .expect("upload cube");
        (teapot_mesh, cube_mesh, mat_id)
    };

    world.insert_resource(layouts);
    world.insert_resource(meshes);
    world.insert_resource(pipelines);
    world.insert_resource(materials);
    world.insert_resource(shaders);

    // Center teapot (occludes depth-tested & x-ray debug shapes behind it).
    let teapot = spawn_spatial(world, Transform::from_xyz(0.0, 0.0, 0.0));
    world
        .add_component(teapot, MeshRenderer::new(teapot_mesh, mat_id))
        .unwrap();

    // Side occluder cube.
    let occluder = spawn_spatial(world, Transform::from_xyz(-2.4, 0.6, 0.4));
    world
        .add_component(occluder, MeshRenderer::new(cube_mesh, mat_id))
        .unwrap();

    // Main orbiting camera (ViewId(0)).
    let cam = spawn_spatial(
        world,
        Transform::from_xyz(0.0, 3.0, 7.5).looking_at(Vec3::new(0.0, 0.6, 0.0), Vec3::Y),
    );
    world
        .add_component(
            cam,
            Camera::perspective(55.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0),
        )
        .unwrap();
    world.add_component(cam, OrbitCamera).unwrap();

    // Inactive secondary camera for `debug_draw.show_cameras`.
    let sec_cam = spawn_spatial(
        world,
        Transform::from_xyz(4.5, 2.2, 3.0).looking_at(Vec3::ZERO, Vec3::Y),
    );
    let mut inactive = Camera::perspective(45.0_f32.to_radians(), 16.0 / 9.0, 0.3, 6.0)
        .with_view_id(ViewId(2));
    inactive.active = false;
    world.add_component(sec_cam, inactive).unwrap();

    // Scene lights (also visible via `debug_draw.show_lights`).
    let sun = spawn_spatial(
        world,
        Transform::from_xyz(4.0, 6.0, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
    );
    world
        .add_component(sun, DirectionalLight::new([1.0, 0.96, 0.9], 3.2))
        .unwrap();

    let pt = spawn_spatial(world, Transform::from_xyz(-3.0, 2.2, 2.0));
    world
        .add_component(pt, PointLight::new([0.3, 0.7, 1.0], 14.0, 3.0))
        .unwrap();

    let spot = spawn_spatial(
        world,
        Transform::from_xyz(3.0, 2.8, -1.5).looking_at(Vec3::ZERO, Vec3::Y),
    );
    world
        .add_component(
            spot,
            SpotLight::new(
                [1.0, 0.75, 0.35],
                24.0,
                5.5,
                12.0_f32.to_radians(),
                26.0_f32.to_radians(),
            ),
        )
        .unwrap();
}

fn orbit_camera_system(time: Res<Time>, mut q: QueryView<(&OrbitCamera, &mut Transform)>) {
    let t = time.elapsed_secs() * 0.25;
    let pos = Vec3::new(t.sin() * 7.5, 3.0, t.cos() * 7.5);
    for (_, tf) in q.iter_mut() {
        *tf = Transform::from_translation(pos).looking_at(Vec3::new(0.0, 0.6, 0.0), Vec3::Y);
    }
}

fn debug_draw_showcase_system(
    time: Res<Time>,
    mut pulse: ResMut<PulseTimer>,
    mut dd: ResMut<DebugDraw>,
    mut text: ResMut<DebugText>,
) {
    let t = time.elapsed_secs();

    // Ground grid & world origin axes (depth-tested).
    dd.grid(Vec3::ZERO, Vec3::Y, 1.0, 6, Color::rgba(80, 90, 105, 160));
    dd.axes(Mat4::IDENTITY, 1.4);

    // Depth-tested shapes around the scene.
    dd.cube(Vec3::new(-2.4, 0.6, 0.4), Vec3::splat(0.65), Color::CYAN);
    dd.obb(
        Mat4::from_scale_rotation_translation(
            Vec3::new(0.9, 1.3, 0.7),
            Quat::from_rotation_y(t * 0.8),
            Vec3::new(2.4, 0.8, 0.5),
        ),
        Color::YELLOW,
    );
    dd.sphere(Vec3::new(2.4, 0.8, -1.8), 0.7, Color::GREEN);
    dd.capsule(
        Vec3::new(-2.2, 0.5, -2.0),
        Vec3::new(-2.2, 1.6, -2.0),
        0.4,
        Color::MAGENTA,
    );
    dd.cylinder(
        Vec3::new(0.0, 0.1, -2.6),
        Vec3::new(0.0, 1.5, -2.6),
        0.45,
        Color::BLUE,
    );
    dd.cone(
        Vec3::new(1.2, 1.8, -2.6),
        Vec3::new(1.2, 0.2, -2.6),
        0.5,
        Color::ORANGE,
    );
    dd.circle(Vec3::new(0.0, 0.02, 0.0), Vec3::Y, 1.6, Color::WHITE);
    dd.arc(
        Vec3::new(0.0, 0.05, 0.0),
        Vec3::Y,
        Vec3::X,
        1.9,
        FRAC_PI_2 * 2.5,
        Color::CYAN,
    );
    dd.plane(Vec3::new(-3.8, 1.0, 0.0), Vec3::new(1.0, 0.4, 0.2), 0.7, Color::YELLOW);
    dd.arrow(Vec3::new(0.0, 1.8, 0.0), Vec3::new(0.0, 3.0, 0.0), Color::YELLOW);
    dd.ray(Vec3::new(0.5, 0.2, 2.0), Vec3::new(1.0, 0.3, 0.0), 1.5, Color::ORANGE);
    dd.point(Vec3::new(0.0, 3.0, 0.0), 0.2, Color::RED);
    dd.line_gradient(
        Vec3::new(-2.0, 2.4, 0.0),
        Color::RED,
        Vec3::new(2.0, 2.4, 0.0),
        Color::CYAN,
    );
    dd.polyline(
        &[
            Vec3::new(-1.5, 0.3, 2.2),
            Vec3::new(-0.5, 0.9, 2.5),
            Vec3::new(0.5, 0.4, 2.3),
            Vec3::new(1.5, 1.0, 2.6),
        ],
        Color::GREEN,
    );
    dd.line_loop(
        &[
            Vec3::new(-0.5, 0.1, 3.0),
            Vec3::new(0.5, 0.1, 3.0),
            Vec3::new(0.0, 0.1, 3.8),
        ],
        Color::MAGENTA,
    );

    // XRay mode: visible solid in front of teapot, faded through teapot.
    dd.with_style(DebugStyle::default().xray().thickness(2.5), |dd| {
        dd.sphere(Vec3::new(0.0, 0.7, 0.0), 1.15, Color::ORANGE);
    });

    // OnTop mode: always visible over everything.
    dd.with_style(DebugStyle::default().on_top().thickness(2.0), |dd| {
        let vp = Mat4::perspective_rh(40.0_f32.to_radians(), 1.5, 0.4, 2.5)
            * Mat4::look_at_rh(Vec3::new(-3.2, 2.0, 2.8), Vec3::ZERO, Vec3::Y);
        dd.frustum(vp, Color::RED);
    });

    // Periodic retained timed burst (Seconds(1.5)).
    pulse.accum += time.delta_secs();
    if pulse.accum >= 1.5 {
        pulse.accum = 0.0;
        dd.with_style(DebugStyle::default().seconds(1.2).thickness(2.0), |dd| {
            dd.circle(Vec3::new(0.0, 0.12, 0.0), Vec3::Y, 2.3, Color::CYAN);
        });
    }

    // Logical-pixel 2D HUD shapes aligned with DebugText.
    dd.with_style(DebugStyle::default().thickness(1.5), |dd| {
        dd.rect_2d([12.0, 12.0], [460.0, 56.0], Color::CYAN);
        dd.circle_2d([640.0, 360.0], 10.0, Color::WHITE.with_alpha(180));
        dd.line_2d([624.0, 360.0], [634.0, 360.0], Color::WHITE.with_alpha(180));
        dd.line_2d([646.0, 360.0], [656.0, 360.0], Color::WHITE.with_alpha(180));
    });

    text.rect(Rect::new(12.0, 12.0, 460.0, 56.0), [10, 14, 22, 160]);
    text.print_colored(
        Vec2::new(20.0, 18.0),
        "DebugDraw Showcase | Press ` or F1 for Console",
        [235, 245, 255, 255],
    );
    text.print_colored(
        Vec2::new(20.0, 40.0),
        "Try: debug_draw.show_bounds true | show_lights true | show_cameras true",
        [180, 220, 245, 255],
    );
}

fn main() {
    let (headless, max_frames) = parse_args();
    let mut app = App::new();

    if headless {
        app.add_plugins(
            DefaultPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(WindowPlugin::disabled())
                .set(GraphicsPlugin::headless(GraphicsConfig {
                    application_name: "replicant_debug_draw_headless".to_string(),
                    enable_validation: false,
                    ..GraphicsConfig::default()
                }))
                .disable::<ViewportRenderPlugin>()
                .add(HdrForwardPlugin {
                    procedural_sky: None,
                    headless_target_format: TextureFormat::Rgba8Unorm,
                    headless_dimensions: (640, 360),
                    ..HdrForwardPlugin::default()
                })
                .add(TextPlugin::default())
                .add(ConsolePlugin {
                    install_logger: false,
                    ..ConsolePlugin::default()
                })
                .add(DebugDrawPlugin::default()),
        );
    } else {
        let mut window = WindowPlugin::with_title("Replicant — Debug Draw Showcase");
        window.max_frames = max_frames;
        app.add_plugins(
            DefaultPlugins
                .set(TaskPoolPlugin::with_threads(Some(4)))
                .set(window)
                .set(GraphicsPlugin {
                    config: GraphicsConfig {
                        application_name: "replicant_debug_draw".to_string(),
                        present_mode: PresentMode::Fifo,
                        ..GraphicsConfig::default()
                    },
                    headless: false,
                })
                .disable::<ViewportRenderPlugin>()
                .add(HdrForwardPlugin::default())
                .add(TextPlugin::default())
                .add(ConsolePlugin::default())
                .add(DebugDrawPlugin::default()),
        );
    }

    app.init_resource::<PulseTimer>()
        .add_systems(ScheduleLabel::Startup, setup_scene)
        .add_systems(
            ScheduleLabel::Update,
            (orbit_camera_system, debug_draw_showcase_system),
        );

    if headless {
        let mut built = app.build().expect("build headless debug_draw example");
        built.run_startup().expect("run startup");
        let frames = max_frames.unwrap_or(3);
        for _ in 0..frames {
            built
                .update_with_delta(Duration::from_millis(16))
                .expect("update frame");
        }
        built.shutdown().expect("shutdown");
    } else {
        app.run().expect("run debug_draw example");
    }
}
