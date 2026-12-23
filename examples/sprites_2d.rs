//! Phase 1 2D rendering showcase:
//! - Pixel-snapped orthographic [`Camera2d`] (`WASD`/Arrows to pan, `P` to toggle pixel snap)
//! - Procedural 2x2 spritesheet sampled via [`TextureAtlas::from_grid`]
//! - Bindless mega-batching across solid + textured sprites
//! - Deterministic [`SortingLayer`] + Y-sorting for actors and additive VFX glows
//! - Live [`SpriteExtractionStats`] HUD via [`TextPlugin`]

use replicant::cerberus::ecs::{QueryView, World};
use replicant::cerberus::scheduler::{Res, ResMut};
use replicant::{
    AmbientLight2d, App, BlendMode2d, Camera2d, Color, DebugText, DefaultPlugins, GraphicsEngine,
    InputState, KeyCode, Light2dExtractionStats, LightOccluder2d, PackedTile, PixelSnapMode,
    PluginGroup, PointLight2d, Render2dPlugin, ScheduleLabel, SortOrder2d, SortingLayer, Sprite,
    Sprite2dPlugin, SpriteExtractionStats, SpriteFilter, TextPlugin, TextureAtlas, TextureFormat,
    TextureRegistry, Tilemap, TilemapExtractionStats, Tileset, Time, Transform, Vec2,
    ViewportRenderPlugin, VirtualFit, WindowPlugin, spawn_spatial,
};

#[derive(Debug, Clone, Copy)]
struct OrbitActor {
    center: Vec2,
    radius: f32,
    speed: f32,
    phase: f32,
}

/// Builds a crisp 32x32 RGBA8 2x2 tile spritesheet (16x16 per cell).
fn build_procedural_spritesheet() -> Vec<u8> {
    let w = 32usize;
    let h = 32usize;
    let mut pixels = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let cell_x = x / 16;
            let cell_y = y / 16;
            let lx = x % 16;
            let ly = y % 16;
            let border = lx == 0 || ly == 0 || lx == 15 || ly == 15;
            let rgba: [u8; 4] = match (cell_x, cell_y) {
                // Cell (0, 0): Grass ground tile
                (0, 0) => {
                    if border {
                        [38, 102, 54, 255]
                    } else if (lx + ly) % 5 == 0 {
                        [82, 168, 88, 255]
                    } else {
                        [58, 138, 72, 255]
                    }
                }
                // Cell (1, 0): Character sprite with transparent corners
                (1, 0) => {
                    let dx = lx as i32 - 8;
                    let dy = ly as i32 - 8;
                    if dx * dx + dy * dy > 49 {
                        [0, 0, 0, 0]
                    } else if ly < 6 {
                        [245, 200, 150, 255]
                    } else if lx == 6 || lx == 10 {
                        [255, 255, 255, 255]
                    } else {
                        [70, 145, 240, 255]
                    }
                }
                // Cell (0, 1): Stone pillar
                (0, 1) => {
                    if border {
                        [70, 76, 92, 255]
                    } else {
                        [130, 140, 162, 255]
                    }
                }
                // Cell (1, 1): Soft radial glow for additive VFX
                _ => {
                    let dx = (lx as f32 - 7.5) / 7.5;
                    let dy = (ly as f32 - 7.5) / 7.5;
                    let r = (dx * dx + dy * dy).sqrt();
                    let a = ((1.0 - r).clamp(0.0, 1.0).powi(2) * 255.0) as u8;
                    [255, 220, 120, a]
                }
            };
            let idx = (y * w + x) * 4;
            pixels[idx..idx + 4].copy_from_slice(&rgba);
        }
    }
    pixels
}

fn setup_scene(world: &mut World) {
    let sheet_bytes = build_procedural_spritesheet();
    let sheet_bindless = {
        let mut textures = world
            .remove_resource::<TextureRegistry>()
            .expect("TextureRegistry resource");
        let bindless = {
            let engine = world
                .non_send_resource_mut::<GraphicsEngine>()
                .expect("GraphicsEngine resource");
            let tex_handle = textures
                .upload_rgba8(
                    engine,
                    Some("sprites_2d_sheet".to_string()),
                    32,
                    32,
                    TextureFormat::Rgba8UnormSrgb,
                    &sheet_bytes,
                    false,
                )
                .expect("upload procedural spritesheet");
            textures
                .bindless_index(tex_handle)
                .expect("spritesheet bindless index")
        };
        world.insert_resource(textures);
        bindless
    };

    let atlas = TextureAtlas::from_grid((32, 32), (16, 16), 2, 2, (0, 0), (0, 0));
    let uv_actor = atlas.uv_rect(atlas.id_by_name("cell_1_0").unwrap()).unwrap();
    let uv_pillar = atlas.uv_rect(atlas.id_by_name("cell_0_1").unwrap()).unwrap();
    let uv_glow = atlas.uv_rect(atlas.id_by_name("cell_1_1").unwrap()).unwrap();

    // 2D pixel-perfect orthographic camera (16 px/unit at 3x zoom).
    let cam = spawn_spatial(world, Transform::IDENTITY);
    world
        .add_component(
            cam,
            Camera2d::pixel_perfect(16.0, 3.0).with_clear_color([0.05, 0.07, 0.11, 1.0]),
        )
        .unwrap();

    // Chunked GPU tilemap ground on SortingLayer::GROUND (32x24 tiles -> 4 chunks total!).
    let tileset = Tileset::from_grid((32, 32), (16, 16), 2, 2)
        .with_bindless_texture(sheet_bindless)
        .with_filter(SpriteFilter::Nearest);
    let mut ground_map = Tilemap::new(tileset, Vec2::ONE).with_chunk_size(16, 16);
    ground_map.fill_rect(-16, -12, 32, 24, PackedTile::new(0));
    // Add decorative rotated/flipped border tiles.
    for x in -8..=8 {
        ground_map.set_tile(x, -5, PackedTile::new(2).with_rotation_90(1));
        ground_map.set_tile(x, 5, PackedTile::new(2).with_rotation_90(3));
    }
    let map_entity = spawn_spatial(world, Transform::IDENTITY);
    world.add_component(map_entity, ground_map).unwrap();
    world
        .add_component(map_entity, SortOrder2d::new(SortingLayer::GROUND, 0))
        .unwrap();

    // Configure atmospheric twilight ambient light for Phase 3 2D lighting.
    world.insert_resource(AmbientLight2d::new([0.16, 0.20, 0.30], 1.0));

    // Static Y-sorted pillars with 2D shadow-casting occluders on SortingLayer::ENTITIES.
    for &(px, py) in &[(-3.0, 1.0), (0.0, 0.0), (3.0, -1.0), (-1.5, -2.0), (2.0, 2.0)] {
        let e = spawn_spatial(world, Transform::from_xyz(px, py, 0.0));
        world
            .add_component(
                e,
                Sprite::from_bindless(sheet_bindless, Vec2::new(1.0, 1.6))
                    .with_anchor(Vec2::new(0.5, 0.0))
                    .with_uv_rect(uv_pillar.0, uv_pillar.1),
            )
            .unwrap();
        world
            .add_component(e, SortOrder2d::y_sorted(SortingLayer::ENTITIES, 0))
            .unwrap();
        world
            .add_component(
                e,
                LightOccluder2d::rect_with_anchor(Vec2::new(0.85, 0.85), Vec2::new(0.5, 0.0)),
            )
            .unwrap();
    }

    // Orbiting Y-sorted characters + dynamic shadow-casting PointLight2d + additive VFX glows.
    let tints = [Color::WHITE, Color::CYAN, Color::ORANGE, Color::MAGENTA];
    let light_colors = [
        [1.0, 0.92, 0.72],
        [0.35, 0.90, 1.0],
        [1.0, 0.58, 0.25],
        [0.95, 0.38, 0.95],
    ];
    for (i, &tint) in tints.iter().enumerate() {
        let phase = i as f32 * std::f32::consts::FRAC_PI_2;
        let e = spawn_spatial(world, Transform::IDENTITY);
        world
            .add_component(
                e,
                Sprite::from_bindless(sheet_bindless, Vec2::splat(1.0))
                    .with_anchor(Vec2::new(0.5, 0.0))
                    .with_uv_rect(uv_actor.0, uv_actor.1)
                    .with_color(tint),
            )
            .unwrap();
        world
            .add_component(e, SortOrder2d::y_sorted(SortingLayer::ENTITIES, 0))
            .unwrap();
        world
            .add_component(
                e,
                PointLight2d::new(light_colors[i], 1.7, 7.5).with_shadows(true, 0.14),
            )
            .unwrap();
        world
            .add_component(
                e,
                OrbitActor {
                    center: Vec2::ZERO,
                    radius: 2.5 + (i as f32) * 0.45,
                    speed: 0.9 + (i as f32) * 0.15,
                    phase,
                },
            )
            .unwrap();

        let glow = spawn_spatial(world, Transform::IDENTITY);
        world
            .add_component(
                glow,
                Sprite::from_bindless(sheet_bindless, Vec2::splat(1.8))
                    .with_uv_rect(uv_glow.0, uv_glow.1)
                    .with_color(tint.with_alpha(180))
                    .with_blend(BlendMode2d::Additive)
                    .with_filter(SpriteFilter::Linear),
            )
            .unwrap();
        world
            .add_component(glow, SortOrder2d::new(SortingLayer::VFX, 0))
            .unwrap();
        world
            .add_component(
                glow,
                OrbitActor {
                    center: Vec2::ZERO,
                    radius: 2.5 + (i as f32) * 0.45,
                    speed: 0.9 + (i as f32) * 0.15,
                    phase,
                },
            )
            .unwrap();
    }
}

fn animate_actors_system(
    time: Res<Time>,
    mut actors: QueryView<(&OrbitActor, &mut Transform)>,
) {
    let t = time.elapsed_secs();
    actors.for_each_slices(|_, (orbits, tfs)| {
        for (orbit, tf) in orbits.iter().zip(tfs.iter_mut()) {
            let angle = t * orbit.speed + orbit.phase;
            tf.translation.x = orbit.center.x + angle.cos() * orbit.radius;
            tf.translation.y = orbit.center.y + angle.sin() * (orbit.radius * 0.65);
        }
    });
}

fn camera_and_hud_system(
    time: Res<Time>,
    input: Res<InputState>,
    mut cameras: QueryView<(&mut Camera2d, &mut Transform)>,
    mut lights: QueryView<&mut PointLight2d>,
    mut ambient: ResMut<AmbientLight2d>,
    mut text: ResMut<DebugText>,
    (stats, tm_stats, l_stats): (
        Res<SpriteExtractionStats>,
        Res<TilemapExtractionStats>,
        Res<Light2dExtractionStats>,
    ),
) {
    let dt = time.delta_secs();
    if input.is_key_just_pressed(KeyCode::KeyL) {
        ambient.enabled = !ambient.enabled;
        let on = ambient.enabled;
        lights.for_each_slices(|_, slice| {
            for l in slice.iter_mut() {
                l.enabled = on;
            }
        });
    }

    let mut snap_label = "Off";
    cameras.for_each_slices(|_, (cams, tfs)| {
        for (cam, tf) in cams.iter_mut().zip(tfs.iter_mut()) {
            let mut move_dir = Vec2::ZERO;
            if input.is_key_down(KeyCode::KeyA) || input.is_key_down(KeyCode::ArrowLeft) {
                move_dir.x -= 1.0;
            }
            if input.is_key_down(KeyCode::KeyD) || input.is_key_down(KeyCode::ArrowRight) {
                move_dir.x += 1.0;
            }
            if input.is_key_down(KeyCode::KeyW) || input.is_key_down(KeyCode::ArrowUp) {
                move_dir.y += 1.0;
            }
            if input.is_key_down(KeyCode::KeyS) || input.is_key_down(KeyCode::ArrowDown) {
                move_dir.y -= 1.0;
            }
            if move_dir.length_squared() > 0.0 {
                let delta = move_dir.normalize() * 5.0 * dt;
                tf.translation.x += delta.x;
                tf.translation.y += delta.y;
            }
            if input.is_key_just_pressed(KeyCode::KeyP) {
                cam.pixel_snap = match cam.pixel_snap {
                    PixelSnapMode::WorldGrid { .. } => PixelSnapMode::VirtualCanvas {
                        width: 320,
                        height: 180,
                        fit: VirtualFit::IntegerScale,
                        upscale_sharp_bilinear: false,
                    },
                    PixelSnapMode::VirtualCanvas {
                        upscale_sharp_bilinear: false,
                        ..
                    } => PixelSnapMode::VirtualCanvas {
                        width: 320,
                        height: 180,
                        fit: VirtualFit::Letterbox,
                        upscale_sharp_bilinear: true,
                    },
                    PixelSnapMode::VirtualCanvas {
                        upscale_sharp_bilinear: true,
                        ..
                    } => PixelSnapMode::Disabled,
                    PixelSnapMode::Disabled => PixelSnapMode::WorldGrid { ppu: 16.0 },
                };
            }
            snap_label = match cam.pixel_snap {
                PixelSnapMode::Disabled => "Disabled",
                PixelSnapMode::WorldGrid { .. } => "WorldGrid (16 PPU)",
                PixelSnapMode::VirtualCanvas {
                    upscale_sharp_bilinear: false,
                    ..
                } => "VirtualCanvas 320x180 (Integer Nearest)",
                PixelSnapMode::VirtualCanvas {
                    upscale_sharp_bilinear: true,
                    ..
                } => "VirtualCanvas 320x180 (SharpBilinear)",
            };
        }
    });

    text.print(
        (12.0, 12.0),
        format!(
            "Replicant 2D (Phase 3) | Sprites: {} | Chunks: {} | Lights: {} (OccSegs: {}) [L] | Mode [P]: {} | WASD",
            stats.submitted_sprites,
            tm_stats.submitted_chunks,
            l_stats.submitted_lights,
            l_stats.submitted_occluder_segments,
            snap_label
        ),
    );
}

fn main() {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin::with_title("Replicant 2D Sprites Showcase"))
            .disable::<ViewportRenderPlugin>()
            .add(Sprite2dPlugin::default())
            .add(Render2dPlugin)
            .add(TextPlugin::default()),
    );

    app.add_systems(ScheduleLabel::Startup, setup_scene);
    app.add_systems(
        ScheduleLabel::Update,
        (animate_actors_system, camera_and_hud_system),
    );

    app.run().expect("2D showcase exited with error");
}
