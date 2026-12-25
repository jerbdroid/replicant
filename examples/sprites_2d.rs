//! 2D rendering & particle system showcase:
//! - Pixel-snapped orthographic [`Camera2d`] (`WASD`/Arrows to pan, `P` to cycle snap/virtual-canvas)
//! - Procedural 4x2 spritesheet sampled via [`TextureAtlas::from_grid`]
//! - Chunked GPU tilemap, bindless mega-batched sprites, and 2D soft-shadow lighting (`L` to toggle)
//! - CPU SoA 2D particle emitters: unlit additive brazier fire + lit Y-sorted smoke + orbiting
//!   magic trails + interactive velocity-stretched spark bursts (`Space`)
//! - Live stats HUD via [`TextPlugin`]

use replicant::cerberus::ecs::{QueryView, World};
use replicant::cerberus::scheduler::{Res, ResMut};
use replicant::{
    AmbientLight2d, App, AssetServer, AtlasRegionId, BlendMode2d, Camera2d, Color, ColorGradient,
    ColorStop, Curve1d, DebugText, DefaultPlugins, EmitterShape2d, GraphicsEngine, InputState,
    KeyCode, Light2dExtractionStats, LightOccluder2d, PackedTile, Particle2dStats,
    ParticleEffect2d, ParticleEmitter2d, PixelSnapMode, PluginGroup, PointLight2d, RangeF32,
    RangeVec2, Render2dPlugin, ScheduleLabel, SimulationSpace2d, SortOrder2d, SortingLayer, Sprite,
    Sprite2dPlugin, SpriteExtractionStats, SpriteFilter, SpriteShape, SpriteSheetAnimation,
    TextPlugin, TextureAtlas, TextureFormat, TextureRegistry, Tilemap, TilemapExtractionStats, Tileset, Time,
    Transform, Vec2, ViewportRenderPlugin, VirtualFit, WindowPlugin, spawn_spatial,
};

#[derive(Debug, Clone, Copy)]
struct OrbitActor {
    center: Vec2,
    radius: f32,
    speed: f32,
    phase: f32,
}

#[derive(Debug, Clone, Copy)]
struct SparkBurstEmitter;

/// Builds a crisp 64x32 RGBA8 4x2 tile spritesheet (16x16 per cell).
/// Row 0: grass, stone pillar (x2 for tilemap index 2), radial glow.
/// Row 1: 4-frame animated character walk cycle (indices 4..8).
fn build_procedural_spritesheet() -> Vec<u8> {
    let w = 64usize;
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
                // Cell (1, 0) & (2, 0): Stone pillar
                (1, 0) | (2, 0) => {
                    if border {
                        [70, 76, 92, 255]
                    } else {
                        [130, 140, 162, 255]
                    }
                }
                // Cell (3, 0): Soft radial glow for additive VFX
                (3, 0) => {
                    let dx = (lx as f32 - 7.5) / 7.5;
                    let dy = (ly as f32 - 7.5) / 7.5;
                    let r = (dx * dx + dy * dy).sqrt();
                    let a = ((1.0 - r).clamp(0.0, 1.0).powi(2) * 255.0) as u8;
                    [255, 220, 120, a]
                }
                // Row 1: 4-frame animated character walk cycle
                (frame, 1) => {
                    let bob: i32 = if frame % 2 == 1 { -1 } else { 0 };
                    let ly_b = ly as i32 - bob;
                    let dx = lx as i32 - 8;
                    let dy = ly_b - 7;
                    let left_leg_y = match frame {
                        0 => 13,
                        1 => 12,
                        2 => 14,
                        _ => 13,
                    };
                    let right_leg_y = match frame {
                        0 => 13,
                        1 => 14,
                        2 => 12,
                        _ => 13,
                    };
                    // Legs
                    let on_left_leg = (lx == 5 || lx == 6) && ly as i32 >= 11 && ly as i32 <= left_leg_y;
                    let on_right_leg = (lx == 9 || lx == 10) && ly as i32 >= 11 && ly as i32 <= right_leg_y;
                    if on_left_leg || on_right_leg {
                        [45, 70, 130, 255]
                    } else if dx * dx + dy * dy > 36 {
                        [0, 0, 0, 0]
                    } else if ly_b < 6 {
                        [245, 200, 150, 255]
                    } else if (lx == 6 || lx == 10) && ly_b == 7 && frame != 2 {
                        [255, 255, 255, 255]
                    } else {
                        [70, 145, 240, 255]
                    }
                }
                _ => [0, 0, 0, 0],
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
                    64,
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

    let atlas = TextureAtlas::from_grid((64, 32), (16, 16), 4, 2, (0, 0), (0, 0))
        .with_half_texel_inset(true);
    let uv_pillar = atlas.uv_rect(atlas.id_by_name("cell_1_0").unwrap()).unwrap();
    let uv_glow = atlas.uv_rect(atlas.id_by_name("cell_3_0").unwrap()).unwrap();
    let atlas_handle = world
        .resource_mut::<AssetServer>()
        .expect("AssetServer resource")
        .add(atlas);

    // 2D pixel-perfect orthographic camera (16 px/unit at 3x zoom).
    let cam = spawn_spatial(world, Transform::IDENTITY);
    world
        .add_component(
            cam,
            Camera2d::pixel_perfect(16.0, 3.0).with_clear_color([0.05, 0.07, 0.11, 1.0]),
        )
        .unwrap();

    // Chunked GPU tilemap ground on SortingLayer::GROUND (32x24 tiles -> 4 chunks total!).
    let tileset = Tileset::from_grid((64, 32), (16, 16), 4, 2)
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
                LightOccluder2d::rect_with_anchor(Vec2::new(1.0, 1.6), Vec2::new(0.5, 0.0)),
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
        let mut actor_sprite = Sprite::from_bindless(sheet_bindless, Vec2::splat(1.0))
            .with_anchor(Vec2::new(0.5, 0.0))
            .with_color(tint);
        actor_sprite.atlas = Some(atlas_handle.clone());
        actor_sprite.region = Some(AtlasRegionId(4));
        world.add_component(e, actor_sprite).unwrap();
        let mut anim = SpriteSheetAnimation::from_range(4, 8, 6.0 + (i as f32) * 1.5);
        anim.current_frame = i % 4;
        world.add_component(e, anim).unwrap();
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

        // Subtle unlit additive magic sparkle trail following each orbiting actor.
        let trail_fx = ParticleEffect2d::default()
            .with_capacity(64)
            .with_space(SimulationSpace2d::World)
            .with_spawn_rate(28.0)
            .with_shape(EmitterShape2d::Circle {
                radius: 0.14,
                edge_only: false,
            })
            .with_lifetime(RangeF32::new(0.25, 0.55))
            .with_initial_speed(RangeF32::new(0.1, 0.45))
            .with_initial_size(RangeVec2::uniform(0.16, 0.28))
            .with_size_over_life(Curve1d::linear(1.0, 0.0))
            .with_color_over_life(ColorGradient::linear(
                tint.with_alpha(210),
                tint.with_alpha(0),
            ))
            .with_bindless_texture(sheet_bindless)
            .with_atlas(atlas_handle.clone(), vec![AtlasRegionId(3)])
            .with_filter(SpriteFilter::Linear)
            .with_blend(BlendMode2d::Additive)
            .with_lit(false);
        let trail = spawn_spatial(world, Transform::IDENTITY);
        world
            .add_component(trail, ParticleEmitter2d::new(trail_fx).with_seed(100 + i as u64))
            .unwrap();
        world
            .add_component(trail, SortOrder2d::new(SortingLayer::VFX, 0))
            .unwrap();
        world
            .add_component(
                trail,
                OrbitActor {
                    center: Vec2::ZERO,
                    radius: 2.5 + (i as f32) * 0.45,
                    speed: 0.9 + (i as f32) * 0.15,
                    phase,
                },
            )
            .unwrap();
    }

    // Center brazier: unlit additive fire (glows brightly even in twilight 2D lighting).
    let fire_fx = ParticleEffect2d::default()
        .with_capacity(160)
        .with_prewarm(true)
        .with_spawn_rate(75.0)
        .with_shape(EmitterShape2d::Cone {
            angle: std::f32::consts::FRAC_PI_2,
            spread: 0.55,
        })
        .with_lifetime(RangeF32::new(0.35, 0.75))
        .with_initial_speed(RangeF32::new(1.2, 2.4))
        .with_initial_size(RangeVec2::uniform(0.35, 0.55))
        .with_gravity(Vec2::new(0.0, 1.2))
        .with_linear_drag(0.8)
        .with_size_over_life(Curve1d::from_keys(vec![(0.0, 0.7), (0.3, 1.1), (1.0, 0.0)]))
        .with_color_over_life(ColorGradient::from_stops(vec![
            ColorStop::new(0.0, Color::rgba(255, 245, 180, 240)),
            ColorStop::new(0.4, Color::rgba(255, 140, 35, 210)),
            ColorStop::new(1.0, Color::rgba(200, 30, 10, 0)),
        ]))
        .with_bindless_texture(sheet_bindless)
        .with_atlas(atlas_handle.clone(), vec![AtlasRegionId(3)])
        .with_filter(SpriteFilter::Linear)
        .with_blend(BlendMode2d::Additive)
        .with_lit(false);
    let fire_e = spawn_spatial(world, Transform::from_xyz(0.0, 1.45, 0.0));
    world
        .add_component(fire_e, ParticleEmitter2d::new(fire_fx).with_seed(42))
        .unwrap();
    world
        .add_component(fire_e, SortOrder2d::new(SortingLayer::VFX, 10))
        .unwrap();

    // Center brazier: lit Y-sorted smoke (receives dynamic 2D lighting from orbiting characters).
    let smoke_fx = ParticleEffect2d::default()
        .with_capacity(80)
        .with_prewarm(true)
        .with_spawn_rate(18.0)
        .with_shape(EmitterShape2d::Cone {
            angle: std::f32::consts::FRAC_PI_2,
            spread: 0.45,
        })
        .with_lifetime(RangeF32::new(1.2, 2.2))
        .with_initial_speed(RangeF32::new(0.6, 1.1))
        .with_initial_size(RangeVec2::uniform(0.4, 0.65))
        .with_gravity(Vec2::new(0.25, 0.35))
        .with_linear_drag(0.35)
        .with_size_over_life(Curve1d::linear(0.6, 2.2))
        .with_color_over_life(ColorGradient::from_stops(vec![
            ColorStop::new(0.0, Color::rgba(110, 115, 130, 0)),
            ColorStop::new(0.2, Color::rgba(120, 125, 140, 130)),
            ColorStop::new(1.0, Color::rgba(70, 75, 90, 0)),
        ]))
        .with_bindless_texture(sheet_bindless)
        .with_atlas(atlas_handle, vec![AtlasRegionId(3)])
        .with_filter(SpriteFilter::Linear)
        .with_blend(BlendMode2d::Alpha)
        .with_lit(true);
    let smoke_e = spawn_spatial(world, Transform::from_xyz(0.0, 1.75, 0.0));
    world
        .add_component(smoke_e, ParticleEmitter2d::new(smoke_fx).with_seed(43))
        .unwrap();
    world
        .add_component(smoke_e, SortOrder2d::y_sorted(SortingLayer::ENTITIES, 0))
        .unwrap();

    // Interactive one-shot spark burst emitter triggered with Space (textureless Capsule particles).
    let sparks_fx = ParticleEffect2d::default()
        .with_capacity(128)
        .with_spawn_rate(0.0)
        .with_shape(EmitterShape2d::Point)
        .with_lifetime(RangeF32::new(0.35, 0.85))
        .with_initial_speed(RangeF32::new(2.5, 6.5))
        .with_initial_size(RangeVec2::new(Vec2::new(0.18, 0.06), Vec2::new(0.28, 0.09)))
        .with_gravity(Vec2::new(0.0, -9.8))
        .with_linear_drag(0.6)
        .with_velocity_alignment(true, 0.06)
        .with_size_over_life(Curve1d::linear(1.0, 0.2))
        .with_color_over_life(ColorGradient::linear(
            Color::rgba(255, 240, 160, 255),
            Color::rgba(255, 110, 20, 0),
        ))
        .with_sprite_shape(SpriteShape::Capsule)
        .with_blend(BlendMode2d::Additive)
        .with_lit(false);
    let sparks_e = spawn_spatial(world, Transform::from_xyz(0.0, 1.5, 0.0));
    world
        .add_component(sparks_e, ParticleEmitter2d::new(sparks_fx).with_seed(99))
        .unwrap();
    world
        .add_component(sparks_e, SortOrder2d::new(SortingLayer::VFX, 20))
        .unwrap();
    world.add_component(sparks_e, SparkBurstEmitter).unwrap();

    // 2D analytical SDF sprite primitive gallery along y = -3.8 (with matching shadow occluders).
    let primitives_row: [(f32, Sprite); 8] = [
        (-5.25, Sprite::circle(0.5, Color::rgba(245, 95, 95, 255))),
        (
            -3.75,
            Sprite::rounded_rect(Vec2::new(1.1, 0.85), 0.2, Color::rgba(250, 175, 65, 255)),
        ),
        (
            -2.25,
            Sprite::ring(0.5, 0.14, Color::rgba(245, 230, 85, 255)),
        ),
        (
            -0.75,
            Sprite::capsule(Vec2::new(1.15, 0.55), Color::rgba(90, 225, 125, 255)),
        ),
        (
            0.75,
            Sprite::triangle(Vec2::new(1.0, 0.95), Color::rgba(75, 210, 240, 255)),
        ),
        (
            2.25,
            Sprite::hexagon(0.52, true, Color::rgba(110, 145, 250, 255)),
        ),
        (
            3.75,
            Sprite::regular_polygon(5, 0.52, Color::rgba(185, 115, 250, 255)),
        ),
        (
            5.25,
            Sprite::star(5, 0.55, 0.45, Color::rgba(255, 110, 195, 255)),
        ),
    ];
    for (x, prim_sprite) in primitives_row {
        let size = prim_sprite.custom_size.unwrap_or(Vec2::ONE);
        let occluder =
            LightOccluder2d::from_sprite_shape(prim_sprite.shape, size, prim_sprite.anchor);
        let e = spawn_spatial(world, Transform::from_xyz(x, -3.8, 0.0));
        world.add_component(e, prim_sprite).unwrap();
        world
            .add_component(e, SortOrder2d::y_sorted(SortingLayer::ENTITIES, 0))
            .unwrap();
        world.add_component(e, occluder).unwrap();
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
    mut spark_bursts: QueryView<(&SparkBurstEmitter, &mut ParticleEmitter2d)>,
    mut ambient: ResMut<AmbientLight2d>,
    mut text: ResMut<DebugText>,
    (stats, tm_stats, l_stats, p_stats): (
        Res<SpriteExtractionStats>,
        Res<TilemapExtractionStats>,
        Res<Light2dExtractionStats>,
        Res<Particle2dStats>,
    ),
) {
    let dt = time.delta_secs();
    if input.is_key_just_pressed(KeyCode::Space) {
        spark_bursts.for_each_slices(|_, (_, emitters)| {
            for emitter in emitters.iter_mut() {
                emitter.emit_burst(36);
            }
        });
    }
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
            "Replicant 2D | Sprites: {} | Particles: {} ({} emitters) [Space] | Chunks: {} | Lights: {} [L] | Mode [P]: {} | WASD",
            stats.submitted_sprites,
            p_stats.submitted_particles,
            p_stats.active_emitters,
            tm_stats.submitted_chunks,
            l_stats.submitted_lights,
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
