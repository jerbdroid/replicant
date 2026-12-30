//! 2D game scene primitives: orthographic pixel-snapped camera, texture atlases,
//! bindless mega-batched sprites, sorting layers, and parallel 2D extraction.

pub mod atlas;
pub mod camera_2d;
pub mod extract_2d;
pub mod helpers;
pub mod lighting_2d;
pub mod lighting_2d_debug;
pub mod particles_2d;
pub mod sprite;
pub mod svg;
pub mod svg_anim;
pub mod tilemap;

pub use atlas::{
    AtlasGridDesc, AtlasRegion, AtlasRegionId, TextureAtlas, TextureAtlasFile, TextureAtlasLoader,
};
pub use camera_2d::{
    Camera2d, PixelSnapMode, Rect2d, ScalingMode2d, VirtualFit, prefer_active_camera_2d,
    sync_camera_2d_viewport_system,
};
pub use extract_2d::{
    ExtractedSprite, Frame2dStaging, PARALLEL_SPRITE_EXTRACT_CHUNK_SIZE, SpriteExtractionStats,
    StagedVirtualCanvas, clear_frame_2d_system, extract_sprites_2d_system,
};
pub use helpers::{SpriteSheetAnimation, SpriteSlice, advance_sprite_animations_system};
pub use lighting_2d::{
    AmbientLight2d, FRUSTUM_MAX_OUTER_ANGLE_RAD, FRUSTUM_MIN_OUTER_ANGLE_RAD, FrameLight2dStaging,
    Light2dExtractionStats, LightOccluder2d, Lighting2dDebugState, LightingMode2d, PointLight2d,
    RayTracedLighting2dSettings, RayTracedQualityPreset2d, ShadowCullMode2d, cone_bounds_2d,
    extract_lighting_2d_system, extract_svg_occluders_2d_system, frustum_bounds_2d,
};
pub use lighting_2d_debug::{
    LightOccluderDebugConfig, Lighting2dDebugDrawPlugin, PointLightDebugConfig,
    draw_light_occluder_debug_system, draw_occluder_segments_2d, draw_point_light_debug_system,
    draw_screen_circle_2d, draw_spot_cone_2d, light_gizmo_color_2d,
};
pub use particles_2d::{
    ColorGradient, ColorStop, Curve1d, EmitterShape2d, PARALLEL_PARTICLE_SIM_THRESHOLD,
    Particle2dStats, ParticleBlendMode, ParticleBurst2d, ParticleEffect2d, ParticleEffect2dFile,
    ParticleEffect2dLoader, ParticleEffectSource, ParticleEmitter2d, ParticleFilter, RangeF32,
    RangeU32, RangeVec2, SimulationSpace2d, extract_particles_2d_system,
    simulate_particles_2d_system,
};
pub use sprite::{SortOrder2d, SortingLayer, Sprite, SpriteShape, SpriteSortKey};
pub use svg::{
    DEFAULT_UNITS_PER_SVG_UNIT, ExtractedSvg, FrameSvg2dStaging, Svg2d, SvgAspectMode,
    SvgBoundsMode, SvgExtractionStats, SvgNodeOverride, SvgNodeOverrides,
    clear_frame_svg_2d_system, compute_svg_to_world_affine, eval_node_hierarchy_and_bounds,
    eval_node_transforms_and_visibility, extract_svgs_2d_system,
};
pub use svg_anim::{
    DispatchedSvgAnimEvent, SvgAnim2dPlugin, SvgAnimClock, SvgAnimEventQueue, SvgAnimSet,
    SvgAnimStats, SvgAnimator, SvgClip, SvgClipLoader, SvgGraph, SvgGraphLoader, SvgRig,
    SvgRigInstance, SvgRigLoader, SvgSocketAttachment, SvgSocketTransformCache,
    advance_and_evaluate_svg_anim_system, apply_script_svg_anim_command,
    apply_svg_socket_attachments_system, compute_svg_to_local_affine,
    dispatch_svg_anim_events_system, resolve_svg_rig_bindings_system, spawn_svg_socket_collider,
    sync_svg_node_overrides_system,
};
pub use tilemap::{
    ExtractedTileChunk, FrameTilemap2dStaging, PackedTile, TileChunk, Tilemap,
    TilemapExtractionStats, Tileset, extract_tilemaps_2d_system,
};

#[cfg(test)]
mod tests {
    use glam::Vec2;
    use replicant_gfx::{BindlessTextureIndex, BlendMode2d, Color};

    use super::*;
    use crate::runtime::EngineRuntime;
    use crate::scene::{GlobalTransform, Transform, propagate_transforms_system, spawn_spatial};

    #[test]
    fn camera_2d_pixel_snap_and_screen_world_roundtrip() {
        let cam = Camera2d::pixel_perfect(16.0, 2.0).with_viewport(640, 360);
        // Effective PPU = 32 px/unit -> 640px = 20 units wide, 360px = 11.25 units tall.
        assert!((cam.effective_ppu() - 32.0).abs() < 1e-5);
        let half = cam.half_extents();
        assert!((half.x - 10.0).abs() < 1e-5);
        assert!((half.y - 5.625).abs() < 1e-5);

        let tf = GlobalTransform::from(Transform::from_xyz(3.0, -2.0, 0.0));
        let world_pt = Vec2::new(5.5, 1.25);
        let screen_pt = cam.world_to_screen(&tf, world_pt);
        let roundtrip = cam.screen_to_world(&tf, screen_pt);
        assert!((roundtrip - world_pt).length() < 1e-4);

        // Center of screen maps to camera translation.
        let center_world = cam.screen_to_world(&tf, Vec2::new(320.0, 180.0));
        assert!((center_world - Vec2::new(3.0, -2.0)).length() < 1e-4);

        // Pixel snapping rounds to nearest 1/16 world unit.
        let snapped = cam.snap_world_xy(Vec2::new(1.03, -0.52));
        assert!((snapped.x - 1.0).abs() < 1e-5);
        assert!((snapped.y - (-0.5)).abs() < 1e-5);
    }

    #[test]
    fn texture_atlas_grid_and_half_texel_inset() {
        let atlas = TextureAtlas::from_grid((128, 64), (32, 32), 4, 2, (0, 0), (0, 0))
            .with_half_texel_inset(false);
        assert_eq!(atlas.len(), 8);
        assert_eq!(atlas.id_by_name("cell_2_1"), Some(AtlasRegionId(6)));
        let (u0, u1) = atlas.uv_rect(AtlasRegionId(6)).unwrap();
        assert!((u0[0] - 0.5).abs() < 1e-5);
        assert!((u0[1] - 0.5).abs() < 1e-5);
        assert!((u1[0] - 0.75).abs() < 1e-5);
        assert!((u1[1] - 1.0).abs() < 1e-5);

        let inset_atlas = atlas.with_half_texel_inset(true);
        let (iu0, iu1) = inset_atlas.uv_rect(AtlasRegionId(0)).unwrap();
        assert!(iu0[0] > 0.0 && iu1[0] < 0.25);
    }

    #[test]
    fn sprite_sort_key_orders_layers_suborders_and_y_sort() {
        let bg = SpriteSortKey::build(
            SortOrder2d::new(SortingLayer::BACKGROUND, 0),
            0.0,
            10.0,
            BlendMode2d::Alpha,
            1,
        );
        let top_actor = SpriteSortKey::build(
            SortOrder2d::y_sorted(SortingLayer::ENTITIES, 0),
            5.0, // higher Y -> renders BEHIND lower Y
            0.0,
            BlendMode2d::Alpha,
            2,
        );
        let bottom_actor = SpriteSortKey::build(
            SortOrder2d::y_sorted(SortingLayer::ENTITIES, 0),
            -2.0, // lower Y -> renders IN FRONT
            0.0,
            BlendMode2d::Alpha,
            3,
        );
        let vfx = SpriteSortKey::build(
            SortOrder2d::new(SortingLayer::VFX, 0),
            100.0,
            -50.0,
            BlendMode2d::Additive,
            4,
        );
        assert!(bg < top_actor);
        assert!(top_actor < bottom_actor);
        assert!(bottom_actor < vfx);
    }

    #[test]
    fn extract_sprites_2d_culls_sorts_and_mega_batches_across_textures() {
        let mut runtime = EngineRuntime::new(Some(2));
        runtime.world_mut().insert_resource(replicant_gfx::Frame2dDraw::new());
        runtime.world_mut().insert_resource(Frame2dStaging::new());
        runtime.world_mut().insert_resource(FrameTilemap2dStaging::new());
        runtime.world_mut().insert_resource(FrameLight2dStaging::new());
        runtime.world_mut().insert_resource(SpriteExtractionStats::default());

        let cam_e = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(cam_e, Camera2d::fixed_height(10.0).with_viewport(1000, 500))
            .unwrap();
        // Visible rect: x in [-10, 10], y in [-5, 5].

        // Two visible alpha sprites with DIFFERENT bindless textures -> must merge into 1 batch!
        let s1 = spawn_spatial(runtime.world_mut(), Transform::from_xyz(-2.0, 2.0, 0.0));
        runtime
            .world_mut()
            .add_component(
                s1,
                Sprite::from_bindless(BindlessTextureIndex::new(10), Vec2::splat(1.0)),
            )
            .unwrap();
        runtime
            .world_mut()
            .add_component(s1, SortOrder2d::y_sorted(SortingLayer::ENTITIES, 0))
            .unwrap();

        let s2 = spawn_spatial(runtime.world_mut(), Transform::from_xyz(2.0, -1.0, 0.0));
        runtime
            .world_mut()
            .add_component(
                s2,
                Sprite::from_bindless(BindlessTextureIndex::new(42), Vec2::splat(1.0)),
            )
            .unwrap();
        runtime
            .world_mut()
            .add_component(s2, SortOrder2d::y_sorted(SortingLayer::ENTITIES, 0))
            .unwrap();

        // Visible additive VFX sprite -> separate batch on VFX layer.
        let vfx = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(
                vfx,
                Sprite::solid(Vec2::splat(1.0), Color::YELLOW).with_blend(BlendMode2d::Additive),
            )
            .unwrap();
        runtime
            .world_mut()
            .add_component(vfx, SortOrder2d::new(SortingLayer::VFX, 0))
            .unwrap();

        // Off-screen sprite -> culled.
        let culled = spawn_spatial(runtime.world_mut(), Transform::from_xyz(50.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(culled, Sprite::solid(Vec2::splat(1.0), Color::RED))
            .unwrap();

        let mut builder = runtime.schedule_builder("extract_2d_test");
        let prop = builder.add_system(propagate_transforms_system);
        let clear = builder.add_system(clear_frame_2d_system);
        let extract = builder.add_system(extract_sprites_2d_system);
        builder.before(prop, extract).before(clear, extract);
        let mut schedule = builder.build().unwrap();
        assert_eq!(schedule.main_thread_system_count(), 0);

        runtime.step(&mut schedule).unwrap();

        let stats = *runtime.world().resource::<SpriteExtractionStats>().unwrap();
        assert_eq!(stats.active_cameras, 1);
        assert_eq!(stats.tested_sprites, 4);
        assert_eq!(stats.culled_sprites, 1);
        assert_eq!(stats.submitted_sprites, 3);
        assert_eq!(stats.batch_count, 2); // 1 mega-batch for both Alpha sprites + 1 for Additive VFX

        let staging = runtime.world().resource::<Frame2dStaging>().unwrap();
        assert_eq!(staging.batches[0].blend, BlendMode2d::Alpha);
        assert_eq!(staging.batches[0].instance_count, 2);
        assert_eq!(staging.batches[1].blend, BlendMode2d::Additive);
        assert_eq!(staging.batches[1].instance_count, 1);
        // s1 (y=2.0) must sort before s2 (y=-1.0) because y_sort renders lower Y in front.
        assert_eq!(staging.instances[0].texture_idx, 10);
        assert_eq!(staging.instances[1].texture_idx, 42);
    }

    #[test]
    fn virtual_canvas_integer_scale_and_screen_world_picking() {
        // 320x180 virtual canvas on a 1000x600 window -> max integer scale is 3x (960x540),
        // centered at (20, 30).
        let cam = Camera2d::virtual_canvas(320, 180, 16.0).with_viewport(1000, 600);
        let (rect, (vw, vh), _) = cam.virtual_canvas_rect().unwrap();
        assert_eq!((vw, vh), (320, 180));
        assert_eq!(rect, [20, 30, 960, 540]);

        let tf = GlobalTransform::from(Transform::from_xyz(4.0, -3.0, 0.0));
        // Center of virtual canvas on backbuffer: (20 + 480, 30 + 270) = (500, 300).
        let center_w = cam.screen_to_world(&tf, Vec2::new(500.0, 300.0));
        assert!((center_w - Vec2::new(4.0, -3.0)).length() < 1e-4);

        let pt = Vec2::new(7.5, -1.0);
        let screen = cam.world_to_screen(&tf, pt);
        let back = cam.screen_to_world(&tf, screen);
        assert!((back - pt).length() < 1e-4);
    }

    #[test]
    fn tilemap_chunk_culling_and_y_sort_interleaving() {
        let mut runtime = EngineRuntime::new(Some(2));
        runtime.world_mut().insert_resource(replicant_gfx::Frame2dDraw::new());
        runtime.world_mut().insert_resource(Frame2dStaging::new());
        runtime.world_mut().insert_resource(FrameTilemap2dStaging::new());
        runtime.world_mut().insert_resource(FrameLight2dStaging::new());
        runtime.world_mut().insert_resource(SpriteExtractionStats::default());
        runtime.world_mut().insert_resource(TilemapExtractionStats::default());

        let cam_e = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(cam_e, Camera2d::fixed_height(10.0).with_viewport(1000, 500))
            .unwrap();

        let tileset = Tileset::from_grid((32, 32), (16, 16), 2, 2)
            .with_bindless_texture(BindlessTextureIndex::new(7));

        // Ground chunked tilemap: 1 visible chunk at (0,0) + 1 offscreen chunk at (100, 0).
        let mut ground = Tilemap::new(tileset.clone(), Vec2::ONE).with_chunk_size(4, 4);
        ground.set_tile(0, 0, PackedTile::new(0));
        ground.set_tile(100, 0, PackedTile::new(1));
        let ground_e = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime.world_mut().add_component(ground_e, ground).unwrap();
        runtime
            .world_mut()
            .add_component(ground_e, SortOrder2d::new(SortingLayer::GROUND, 0))
            .unwrap();

        // Foreground Y-sorted tilemap: 1 tile at (0, 2) that interleaves with a character at (0, 0).
        let mut fg = Tilemap::new(tileset, Vec2::ONE)
            .with_chunk_size(4, 4)
            .with_y_sort_tiles(true);
        fg.set_tile(0, 2, PackedTile::new(2).with_flip_x(true));
        let fg_e = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime.world_mut().add_component(fg_e, fg).unwrap();
        runtime
            .world_mut()
            .add_component(fg_e, SortOrder2d::y_sorted(SortingLayer::ENTITIES, 0))
            .unwrap();

        let hero = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(hero, Sprite::solid(Vec2::ONE, Color::CYAN))
            .unwrap();
        runtime
            .world_mut()
            .add_component(hero, SortOrder2d::y_sorted(SortingLayer::ENTITIES, 0))
            .unwrap();

        let mut builder = runtime.schedule_builder("tilemap_2d_test");
        let prop = builder.add_system(propagate_transforms_system);
        let clear = builder.add_system(clear_frame_2d_system);
        let ext_tm = builder.add_system(extract_tilemaps_2d_system);
        let ext_sp = builder.add_system(extract_sprites_2d_system);
        builder
            .before(prop, ext_tm)
            .before(clear, ext_tm)
            .before(ext_tm, ext_sp);
        let mut schedule = builder.build().unwrap();
        assert_eq!(schedule.main_thread_system_count(), 0);

        runtime.step(&mut schedule).unwrap();

        let tm_stats = *runtime.world().resource::<TilemapExtractionStats>().unwrap();
        assert_eq!(tm_stats.tested_chunks, 3);
        assert_eq!(tm_stats.culled_chunks, 1);
        assert_eq!(tm_stats.submitted_chunks, 1);
        assert_eq!(tm_stats.y_sorted_tiles_emitted, 1);

        let sp_stats = *runtime.world().resource::<SpriteExtractionStats>().unwrap();
        // Both the Y-sorted tile (y=2) and the hero sprite (y=0) are merged into 1 Alpha batch!
        assert_eq!(sp_stats.submitted_sprites, 2);
        assert_eq!(sp_stats.batch_count, 1);
        let sp_staging = runtime.world().resource::<Frame2dStaging>().unwrap();
        // Tile at y=2 renders behind hero at y=0.
        assert_eq!(sp_staging.instances[0].texture_idx, 7);
    }

    #[test]
    fn extract_lighting_2d_culls_lights_and_transforms_occluders() {
        let mut runtime = EngineRuntime::new(Some(2));
        runtime.world_mut().insert_resource(AmbientLight2d::new([0.1, 0.1, 0.2], 1.0));
        runtime.world_mut().insert_resource(FrameLight2dStaging::new());
        runtime.world_mut().insert_resource(Light2dExtractionStats::default());

        let cam_e = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(cam_e, Camera2d::fixed_height(10.0).with_viewport(1000, 500))
            .unwrap();

        // Visible point light with shadows.
        let l1 = spawn_spatial(runtime.world_mut(), Transform::from_xyz(1.0, 2.0, 0.0));
        runtime
            .world_mut()
            .add_component(l1, PointLight2d::new([1.0, 0.8, 0.5], 2.0, 6.0))
            .unwrap();

        // Off-screen point light -> culled.
        let l2 = spawn_spatial(runtime.world_mut(), Transform::from_xyz(100.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(l2, PointLight2d::new([0.5, 0.5, 1.0], 1.0, 3.0))
            .unwrap();

        // Pillar occluder (4 segments).
        let occ = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(occ, LightOccluder2d::rect(Vec2::splat(1.0)))
            .unwrap();

        let mut builder = runtime.schedule_builder("light_2d_extract_test");
        let prop = builder.add_system(propagate_transforms_system);
        let ext = builder.add_system(extract_lighting_2d_system);
        builder.before(prop, ext);
        let mut schedule = builder.build().unwrap();
        assert_eq!(schedule.main_thread_system_count(), 0);

        runtime.step(&mut schedule).unwrap();

        let stats = *runtime.world().resource::<Light2dExtractionStats>().unwrap();
        assert_eq!(stats.tested_lights, 2);
        assert_eq!(stats.culled_lights, 1);
        assert_eq!(stats.submitted_lights, 1);
        assert_eq!(stats.submitted_occluder_segments, 4);

        let staging = runtime.world().resource::<FrameLight2dStaging>().unwrap();
        assert!(staging.active);
        assert_eq!(staging.lights.len(), 1);
        assert_eq!(staging.occluders.len(), 4);
    }

    #[test]
    fn sprite_nine_slice_and_animation_helpers_work_in_schedule() {
        let mut runtime = EngineRuntime::new(Some(2));
        runtime.world_mut().insert_resource(Frame2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(FrameTilemap2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(FrameLight2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(SpriteExtractionStats::default());

        let cam_e = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(cam_e, Camera2d::fixed_height(10.0).with_viewport(800, 600))
            .unwrap();

        // 9-slice panel entity should expand into 9 GpuSpriteInstances in 1 batch.
        let panel = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(panel, Sprite::solid(Vec2::new(4.0, 3.0), Color::WHITE))
            .unwrap();
        runtime
            .world_mut()
            .add_component(panel, SpriteSlice::uniform(0.5, 0.25))
            .unwrap();

        // Animated sprite with 3 frames at 10 FPS (0.1s per frame).
        let mut anim = SpriteSheetAnimation::from_range(0, 3, 10.0);
        assert_eq!(anim.advance(0.05), Some(AtlasRegionId(0)));
        assert_eq!(anim.advance(0.06), Some(AtlasRegionId(1)));
        assert_eq!(anim.advance(0.10), Some(AtlasRegionId(2)));
        assert_eq!(anim.advance(0.10), Some(AtlasRegionId(0))); // loops

        let mut builder = runtime.schedule_builder("nine_slice_test");
        let prop = builder.add_system(propagate_transforms_system);
        let clear = builder.add_system(clear_frame_2d_system);
        let ext = builder.add_system(extract_sprites_2d_system);
        builder.before(prop, ext).before(clear, ext);
        let mut schedule = builder.build().unwrap();

        runtime.step(&mut schedule).unwrap();
        let stats = *runtime.world().resource::<SpriteExtractionStats>().unwrap();
        assert_eq!(stats.submitted_sprites, 9);
        assert_eq!(stats.batch_count, 1);
    }

    #[test]
    fn scene_serialization_roundtrips_2d_components_and_ambient_light() {
        use replicant_assets::{AssetServer, TextureAsset};
        use replicant_gfx::SpriteFilter;

        use crate::scene::{
            SaveOptions, SceneDocument, SceneTypeRegistry, SpawnOptions, save_world_to_ron,
            spawn_scene_with_assets,
        };

        let mut src = EngineRuntime::new(Some(1));
        src.world_mut()
            .insert_resource(AmbientLight2d::new([0.2, 0.3, 0.4], 0.8));

        let (tex_handle, normal_handle, atlas_handle, tile_tex_handle) = {
            let server = src.world().resource::<AssetServer>().unwrap();
            (
                server.load_str::<TextureAsset>("textures/hero.png").unwrap(),
                server
                    .load_str::<TextureAsset>("textures/hero_n.png")
                    .unwrap(),
                server
                    .load_str::<TextureAtlas>("atlases/hero.atlas.ron")
                    .unwrap(),
                server
                    .load_str::<TextureAsset>("textures/tiles.png")
                    .unwrap(),
            )
        };

        let cam = spawn_spatial(src.world_mut(), Transform::from_xyz(1.0, 2.0, 0.0));
        src.world_mut()
            .add_component(cam, Camera2d::virtual_canvas(320, 180, 16.0))
            .unwrap();

        let prop = spawn_spatial(src.world_mut(), Transform::from_xyz(3.0, -1.0, 0.0));
        let sprite = Sprite::from_atlas(tex_handle, atlas_handle, AtlasRegionId(3))
            .with_normal_map(normal_handle)
            .with_size(Vec2::new(2.5, 1.5))
            .with_anchor(Vec2::new(0.5, 0.0))
            .with_color(Color::rgba(200, 150, 100, 240))
            .with_flip_x(true)
            .with_flip_y(false)
            .with_filter(SpriteFilter::Linear)
            .with_blend(BlendMode2d::Premultiplied)
            .with_uv_rect([0.1, 0.2], [0.8, 0.9]);
        src.world_mut().add_component(prop, sprite).unwrap();
        src.world_mut()
            .add_component(prop, SortOrder2d::y_sorted(SortingLayer::ENTITIES, 5))
            .unwrap();
        src.world_mut()
            .add_component(prop, SpriteSlice::uniform(0.25, 0.2))
            .unwrap();
        src.world_mut()
            .add_component(prop, SpriteSheetAnimation::from_range(0, 4, 8.0))
            .unwrap();
        src.world_mut()
            .add_component(prop, PointLight2d::new([1.0, 0.5, 0.2], 2.0, 5.0))
            .unwrap();
        src.world_mut()
            .add_component(prop, LightOccluder2d::rect(Vec2::splat(1.0)))
            .unwrap();
        let emitter_fx = ParticleEffect2d::default()
            .with_capacity(96)
            .with_spawn_rate(30.0)
            .with_blend(BlendMode2d::Additive)
            .with_lit(false);
        src.world_mut()
            .add_component(prop, ParticleEmitter2d::new(emitter_fx).with_seed(777))
            .unwrap();

        let tileset = Tileset::from_grid((64, 64), (16, 16), 4, 4)
            .with_texture(tile_tex_handle)
            .with_filter(SpriteFilter::Linear);
        let mut tilemap = Tilemap::new(tileset, Vec2::new(1.0, 1.0))
            .with_chunk_size(4, 4)
            .with_tint(Color::rgba(255, 240, 220, 255))
            .with_parallax(Vec2::new(0.5, 0.75))
            .with_y_sort_tiles(true);
        tilemap.set_tile(0, 0, PackedTile::new(2).with_flip_x(true));
        tilemap.set_tile(-1, 3, PackedTile::new(5).with_rotation_90(1));
        src.world_mut().add_component(prop, tilemap).unwrap();

        let reg = src.world().resource::<SceneTypeRegistry>().unwrap().clone();
        let ron_a = save_world_to_ron(src.world(), &reg, &SaveOptions::default()).unwrap();
        let ron_b = save_world_to_ron(src.world(), &reg, &SaveOptions::default()).unwrap();
        assert_eq!(ron_a, ron_b);
        assert!(ron_a.contains("replicant::Sprite"));
        assert!(ron_a.contains("replicant::Tilemap"));

        let doc = SceneDocument::from_ron(&ron_a).unwrap();
        let mut dst = EngineRuntime::new(Some(1));
        let dst_server = dst.world_mut().remove_resource::<AssetServer>().unwrap();
        let spawned = spawn_scene_with_assets(
            dst.world_mut(),
            &reg,
            &doc,
            &SpawnOptions::default(),
            &dst_server,
            None,
            None,
        )
        .unwrap();
        dst.world_mut().insert_resource(dst_server);
        assert_eq!(spawned.entity_map.len(), 2);

        let amb = dst.world().resource::<AmbientLight2d>().unwrap();
        assert!(amb.enabled);
        assert!((amb.intensity - 0.8).abs() < 1e-5);

        let dst_server = dst.world().resource::<AssetServer>().unwrap();
        let mut found_cam = false;
        let mut found_prop = false;
        for (_, e) in spawned.entity_map.iter() {
            if let Some(c) = dst.world().get::<Camera2d>(e) {
                assert!(matches!(
                    c.pixel_snap,
                    PixelSnapMode::VirtualCanvas {
                        width: 320,
                        height: 180,
                        ..
                    }
                ));
                found_cam = true;
            }
            if let Some(so) = dst.world().get::<SortOrder2d>(e) {
                assert_eq!(so.order_in_layer, 5);
                let sp = dst
                    .world()
                    .get::<Sprite>(e)
                    .expect("Sprite must be deserialized");
                assert_eq!(sp.custom_size, Some(Vec2::new(2.5, 1.5)));
                assert_eq!(sp.anchor, Vec2::new(0.5, 0.0));
                assert_eq!(sp.color, Color::rgba(200, 150, 100, 240));
                assert!(sp.flip_x);
                assert!(!sp.flip_y);
                assert_eq!(sp.filter, SpriteFilter::Linear);
                assert_eq!(sp.blend, BlendMode2d::Premultiplied);
                assert_eq!(sp.region, Some(AtlasRegionId(3)));
                assert_eq!(sp.uv_rect, Some(([0.1, 0.2], [0.8, 0.9])));
                assert!(sp.visible);
                assert_eq!(
                    dst_server
                        .path(sp.texture.as_ref().unwrap().id())
                        .unwrap()
                        .to_string(),
                    "assets://textures/hero.png"
                );
                assert_eq!(
                    dst_server
                        .path(sp.normal_map.as_ref().unwrap().id())
                        .unwrap()
                        .to_string(),
                    "assets://textures/hero_n.png"
                );
                assert_eq!(
                    dst_server
                        .path(sp.atlas.as_ref().unwrap().id())
                        .unwrap()
                        .to_string(),
                    "assets://atlases/hero.atlas.ron"
                );

                let tm = dst
                    .world()
                    .get::<Tilemap>(e)
                    .expect("Tilemap must be deserialized");
                assert_eq!(tm.chunk_size, (4, 4));
                assert_eq!(tm.tint, Color::rgba(255, 240, 220, 255));
                assert_eq!(tm.parallax, Vec2::new(0.5, 0.75));
                assert!(tm.y_sort_tiles);
                assert_eq!(tm.get_tile(0, 0), PackedTile::new(2).with_flip_x(true));
                assert_eq!(tm.get_tile(-1, 3), PackedTile::new(5).with_rotation_90(1));
                assert_eq!(
                    dst_server
                        .path(tm.tileset.texture.as_ref().unwrap().id())
                        .unwrap()
                        .to_string(),
                    "assets://textures/tiles.png"
                );

                assert!(dst.world().get::<SpriteSlice>(e).is_some());
                assert!(dst.world().get::<SpriteSheetAnimation>(e).is_some());
                assert!(dst.world().get::<PointLight2d>(e).is_some());
                assert!(dst.world().get::<LightOccluder2d>(e).is_some());
                let pe = dst.world().get::<ParticleEmitter2d>(e).unwrap();
                assert_eq!(pe.seed, 777);
                let fx = pe.resolve_effect(None).unwrap();
                assert_eq!(fx.capacity, 96);
                assert_eq!(fx.blend, BlendMode2d::Additive);
                assert!(!fx.lit);
                found_prop = true;
            }
        }
        assert!(found_cam && found_prop);
    }

    #[test]
    fn particles_2d_deterministic_sim_bursts_swap_remove_and_culling() {
        let effect = ParticleEffect2d::default()
            .with_capacity(64)
            .with_spawn_rate(0.0)
            .with_burst(ParticleBurst2d::once(0.0, 10))
            .with_lifetime(RangeF32::constant(0.5))
            .with_initial_speed(RangeF32::new(1.0, 2.0))
            .with_gravity(Vec2::new(0.0, -4.0));

        let mut e1 = ParticleEmitter2d::new(effect.clone()).with_seed(12345);
        let mut e2 = ParticleEmitter2d::new(effect).with_seed(12345);

        // Step 0.1s -> burst of 10 particles spawns identically on both emitters.
        e1.step(0.1, Vec2::ZERO, None);
        e2.step(0.1, Vec2::ZERO, None);
        assert_eq!(e1.alive_count(), 10);
        assert_eq!(e2.alive_count(), 10);
        assert_eq!(e1.runtime.pos_x[..10], e2.runtime.pos_x[..10]);
        assert_eq!(e1.runtime.pos_y[..10], e2.runtime.pos_y[..10]);

        // Manual burst adds 5 more particles.
        e1.emit_burst(5);
        e1.step(0.1, Vec2::ZERO, None);
        assert_eq!(e1.alive_count(), 15);

        // Advance past the first burst's 0.5s lifetime -> first 10 expire, manual 5 remain.
        e1.step(0.45, Vec2::ZERO, None);
        assert_eq!(e1.alive_count(), 5);

        // Advance past the manual burst's lifetime -> all expire.
        e1.step(0.15, Vec2::ZERO, None);
        assert_eq!(e1.alive_count(), 0);

        // Prewarm populates particles immediately on the first tick.
        let prewarm_fx = ParticleEffect2d::default()
            .with_capacity(32)
            .with_spawn_rate(40.0)
            .with_lifetime(RangeF32::constant(0.5))
            .with_prewarm(true);
        let mut pw = ParticleEmitter2d::new(prewarm_fx).with_seed(7);
        pw.step(0.016, Vec2::ZERO, None);
        assert!(pw.alive_count() >= 15);
    }

    #[test]
    fn particles_2d_y_sort_interleaving_and_unlit_batch_split() {
        let mut runtime = EngineRuntime::new(Some(2));
        runtime.world_mut().insert_resource(replicant_gfx::Frame2dDraw::new());
        runtime.world_mut().insert_resource(Frame2dStaging::new());
        runtime.world_mut().insert_resource(FrameTilemap2dStaging::new());
        runtime.world_mut().insert_resource(FrameLight2dStaging::new());
        runtime.world_mut().insert_resource(SpriteExtractionStats::default());
        runtime.world_mut().insert_resource(Particle2dStats::default());

        let cam_e = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(cam_e, Camera2d::fixed_height(10.0).with_viewport(1000, 500))
            .unwrap();

        // Lit alpha smoke emitter at y = 2.0 (behind hero at y = 0.0).
        let smoke_fx = ParticleEffect2d::default()
            .with_capacity(16)
            .with_spawn_rate(0.0)
            .with_burst(ParticleBurst2d::once(0.0, 3))
            .with_initial_speed(RangeF32::constant(0.0))
            .with_blend(BlendMode2d::Alpha)
            .with_lit(true);
        let smoke_e = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 2.0, 0.0));
        runtime
            .world_mut()
            .add_component(smoke_e, ParticleEmitter2d::new(smoke_fx))
            .unwrap();
        runtime
            .world_mut()
            .add_component(smoke_e, SortOrder2d::y_sorted(SortingLayer::ENTITIES, 0))
            .unwrap();

        // Hero sprite at y = 0.0.
        let hero = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(hero, Sprite::solid(Vec2::ONE, Color::CYAN))
            .unwrap();
        runtime
            .world_mut()
            .add_component(hero, SortOrder2d::y_sorted(SortingLayer::ENTITIES, 0))
            .unwrap();

        // Unlit additive fire sparks on VFX layer -> must route to `staging.unlit_batches`.
        let fire_fx = ParticleEffect2d::default()
            .with_capacity(16)
            .with_spawn_rate(0.0)
            .with_burst(ParticleBurst2d::once(0.0, 4))
            .with_initial_speed(RangeF32::constant(0.0))
            .with_blend(BlendMode2d::Additive)
            .with_lit(false);
        let fire_e = spawn_spatial(runtime.world_mut(), Transform::from_xyz(1.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(fire_e, ParticleEmitter2d::new(fire_fx))
            .unwrap();
        runtime
            .world_mut()
            .add_component(fire_e, SortOrder2d::new(SortingLayer::VFX, 0))
            .unwrap();

        // Off-screen emitter -> must be culled.
        let far_fx = ParticleEffect2d::default()
            .with_capacity(8)
            .with_spawn_rate(0.0)
            .with_burst(ParticleBurst2d::once(0.0, 2))
            .with_initial_speed(RangeF32::constant(0.0));
        let far_e = spawn_spatial(runtime.world_mut(), Transform::from_xyz(100.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(far_e, ParticleEmitter2d::new(far_fx))
            .unwrap();

        let mut builder = runtime.schedule_builder("particles_2d_test");
        let prop = builder.add_system(propagate_transforms_system);
        let sim = builder.add_system(simulate_particles_2d_system);
        let clear = builder.add_system(clear_frame_2d_system);
        let ext_p = builder.add_system(extract_particles_2d_system);
        let ext_s = builder.add_system(extract_sprites_2d_system);
        builder
            .before(prop, sim)
            .before(sim, ext_p)
            .before(clear, ext_p)
            .before(ext_p, ext_s);
        let mut schedule = builder.build().unwrap();
        assert_eq!(schedule.main_thread_system_count(), 0);

        runtime
            .step_with_delta(&mut schedule, std::time::Duration::from_millis(16))
            .unwrap();

        let p_stats = *runtime.world().resource::<Particle2dStats>().unwrap();
        assert_eq!(p_stats.active_emitters, 3);
        assert_eq!(p_stats.alive_particles, 9);
        assert_eq!(p_stats.culled_emitters, 1);
        assert_eq!(p_stats.submitted_particles, 7);

        let staging = runtime.world().resource::<Frame2dStaging>().unwrap();
        // Lit batch merges the 3 smoke particles + 1 hero sprite = 4 instances!
        assert_eq!(staging.batches.len(), 1);
        assert_eq!(staging.batches[0].blend, BlendMode2d::Alpha);
        assert_eq!(staging.batches[0].instance_count, 4);
        // Unlit batch holds the 4 additive fire sparks.
        assert_eq!(staging.unlit_batches.len(), 1);
        assert_eq!(staging.unlit_batches[0].blend, BlendMode2d::Additive);
        assert_eq!(staging.unlit_batches[0].instance_count, 4);
    }

    #[test]
    fn particles_2d_ron_asset_loader_decodes_and_discovers_dependencies() {
        use replicant_assets::{AssetLoader, AssetPath, LoadContext, LoadedDependencies};
        use replicant_io::VfsUri;

        let ron_src = r#"(
            capacity: 128,
            space: World,
            spawn_rate: 45.0,
            shape: Cone(angle: 1.570796, spread: 0.5),
            lifetime: (min: 0.3, max: 0.8),
            initial_speed: (min: 2.0, max: 4.5),
            gravity: (0.0, 1.5),
            linear_drag: 0.8,
            size_over_life: (keys: [(0.0, 1.0), (1.0, 0.0)]),
            color_over_life: (stops: [
                (t: 0.0, color: (255, 220, 100, 255)),
                (t: 1.0, color: (255, 60, 10, 0)),
            ]),
            texture_path: Some("../textures/spark.png"),
            atlas_path: Some("vfx.atlas.ron"),
            frames: [0, 1, 2],
            filter: Linear,
            blend: Additive,
            lit: false,
        )"#;

        let uri = VfsUri::parse("assets://vfx/fire.particle.ron").unwrap();
        let ctx = LoadContext::new(AssetPath::from(uri));
        let loader = ParticleEffect2dLoader;

        let deps = loader
            .discover_dependencies(ron_src.as_bytes(), &ctx)
            .unwrap();
        assert_eq!(deps.len(), 2);

        let decoded = loader
            .decode(ron_src.as_bytes(), &LoadedDependencies::new(), &ctx)
            .unwrap();
        assert_eq!(decoded.capacity, 128);
        assert_eq!(decoded.blend, BlendMode2d::Additive);
        assert_eq!(decoded.filter, replicant_gfx::SpriteFilter::Linear);
        assert!(!decoded.lit);
        assert_eq!(decoded.frames.len(), 3);
        assert!((decoded.size_over_life.sample(0.5) - 0.5).abs() < 1e-5);
        assert_eq!(decoded.color_over_life.sample(0.0), Color::rgba(255, 220, 100, 255));
        assert_eq!(decoded.color_over_life.sample(1.0), Color::rgba(255, 60, 10, 0));
    }

    #[test]
    fn cone_bounds_2d_tightly_encloses_narrow_and_wide_sectors() {
        // Narrow 30-degree half-angle cone pointing along +X from origin, radius 10.
        let narrow = cone_bounds_2d(Vec2::ZERO, Vec2::X, 10.0, 30.0_f32.to_radians());
        assert!((narrow.min.x - 0.0).abs() < 1e-4);
        assert!((narrow.max.x - 10.0).abs() < 1e-4);
        assert!((narrow.min.y - (-5.0)).abs() < 1e-4);
        assert!((narrow.max.y - 5.0).abs() < 1e-4);

        // Wide 120-degree half-angle cone pointing along +X crosses +Y and -Y cardinals.
        let wide = cone_bounds_2d(Vec2::ZERO, Vec2::X, 10.0, 120.0_f32.to_radians());
        assert!((wide.min.x - (-5.0)).abs() < 1e-4);
        assert!((wide.max.x - 10.0).abs() < 1e-4);
        assert!((wide.min.y - (-10.0)).abs() < 1e-4);
        assert!((wide.max.y - 10.0).abs() < 1e-4);

        // Full 180-degree point light yields full square bounds.
        let full = cone_bounds_2d(Vec2::new(2.0, -3.0), Vec2::X, 4.0, std::f32::consts::PI);
        assert!((full.min - Vec2::new(-2.0, -7.0)).length() < 1e-4);
        assert!((full.max - Vec2::new(6.0, 1.0)).length() < 1e-4);
    }

    #[test]
    fn frustum_bounds_2d_excludes_virtual_apex_and_bounds_rotated_frustum() {
        // Virtual apex at (-2, 0), pointing +X, near_dist = 2 (emitter face at x = 0),
        // far_radius = 10 (far arc at x = 8), 30-degree half-angle.
        let outer = 30.0_f32.to_radians();
        let b = frustum_bounds_2d(Vec2::new(-2.0, 0.0), Vec2::X, 2.0, 10.0, outer);
        // Must exclude the virtual apex at x = -2 and start cleanly at x = 0!
        assert!((b.min.x - 0.0).abs() < 1e-4);
        assert!((b.max.x - 8.0).abs() < 1e-4);
        assert!((b.min.y - (-5.0)).abs() < 1e-4);
        assert!((b.max.y - 5.0).abs() < 1e-4);

        // Rotated 90° (+Y): apex at (0, -2), near_dist = 2 (emitter at y = 0), far_radius = 10.
        let b_up = frustum_bounds_2d(Vec2::new(0.0, -2.0), Vec2::Y, 2.0, 10.0, outer);
        assert!((b_up.min.y - 0.0).abs() < 1e-4);
        assert!((b_up.max.y - 8.0).abs() < 1e-4);
        assert!((b_up.min.x - (-5.0)).abs() < 1e-4);
        assert!((b_up.max.x - 5.0).abs() < 1e-4);
    }

    #[test]
    fn extract_lighting_2d_encodes_frustum_and_culls_by_emitter_face() {
        let mut runtime = EngineRuntime::new(None);
        runtime.world_mut().insert_resource(AmbientLight2d::default());
        runtime.world_mut().insert_resource(FrameLight2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(Light2dExtractionStats::default());

        // Camera sees [-5, 5] x [-5, 5].
        let cam_e = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(
                cam_e,
                Camera2d::fixed_height(10.0).with_viewport(500, 500),
            )
            .unwrap();

        // Off-screen frustum at x = 6, pointing +X, aperture_width = 2.0, outer = 30°.
        // Virtual apex is at x = 6 - 1/tan(30°) ≈ 4.27 (INSIDE camera view!),
        // but the emitter face starts at x = 6 (OUTSIDE camera view) -> must be culled!
        let culled_e = spawn_spatial(runtime.world_mut(), Transform::from_xyz(6.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(
                culled_e,
                PointLight2d::frustum(
                    [1.0, 0.9, 0.8],
                    2.0,
                    6.0,
                    2.0,
                    10.0_f32.to_radians(),
                    30.0_f32.to_radians(),
                ),
            )
            .unwrap();

        // Visible frustum at emitter (1, 2), pointing +X, aperture_width = 2.0, outer = 45°, radius = 6.
        // tan(45°) = 1.0 => apex_offset = 1.0 => virtual apex at (0, 2), far_radius = 7.0.
        let vis_e = spawn_spatial(runtime.world_mut(), Transform::from_xyz(1.0, 2.0, 0.0));
        runtime
            .world_mut()
            .add_component(
                vis_e,
                PointLight2d::frustum(
                    [0.9, 0.95, 1.0],
                    3.0,
                    6.0,
                    2.0,
                    15.0_f32.to_radians(),
                    45.0_f32.to_radians(),
                ),
            )
            .unwrap();

        let mut builder = runtime.schedule_builder("frustum_light_2d_test");
        let prop = builder.add_system(propagate_transforms_system);
        let ext = builder.add_system(extract_lighting_2d_system);
        builder.before(prop, ext);
        let mut schedule = builder.build().unwrap();
        runtime
            .step_with_delta(&mut schedule, std::time::Duration::from_millis(16))
            .unwrap();

        let stats = *runtime.world().resource::<Light2dExtractionStats>().unwrap();
        assert_eq!(stats.tested_lights, 2);
        assert_eq!(stats.culled_lights, 1);
        assert_eq!(stats.submitted_lights, 1);

        let staging = runtime.world().resource::<FrameLight2dStaging>().unwrap();
        assert_eq!(staging.lights.len(), 1);
        let gpu = staging.lights[0];
        assert_ne!(gpu.flags & replicant_gfx::LIGHT_2D_FLAG_FRUSTUM, 0);
        assert!((gpu.pos_radius_falloff[0] - 0.0).abs() < 1e-4);
        assert!((gpu.pos_radius_falloff[1] - 2.0).abs() < 1e-4);
        assert!((gpu.pos_radius_falloff[2] - 7.0).abs() < 1e-4);
        assert!((gpu.near_dist - 1.0).abs() < 1e-4);
    }

    #[test]
    fn point_light_2d_deserializes_legacy_records_without_aperture_width() {
        let legacy_ron = r#"(
            color: (1.0, 0.9, 0.8),
            intensity: 2.0,
            radius: 6.0,
            falloff: 2.0,
            inner_angle_rad: 0.25,
            outer_angle_rad: 0.5,
            height_z: 0.5,
            casts_shadows: true,
            shadow_softness: 0.12,
            enabled: true,
        )"#;
        let light: PointLight2d = ron::from_str(legacy_ron).unwrap();
        assert_eq!(light.aperture_width, 0.0);
        assert!(light.is_spot());
        assert!(!light.is_frustum());
    }

    #[test]
    fn extract_lighting_2d_culls_spotlights_by_cone_direction_and_clamps_angles() {
        let mut runtime = EngineRuntime::new(None);
        runtime.world_mut().insert_resource(AmbientLight2d::default());
        runtime.world_mut().insert_resource(FrameLight2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(Light2dExtractionStats::default());

        // Camera sees [-5, 5] x [-5, 5].
        let cam_e = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(
                cam_e,
                Camera2d::fixed_height(10.0).with_viewport(500, 500),
            )
            .unwrap();

        // Off-screen spotlight at x = 8, radius = 6, pointing AWAY (+X) -> culled by cone AABB
        // (would NOT have been culled by a full radius circle [2, 14]).
        let away_e = spawn_spatial(runtime.world_mut(), Transform::from_xyz(8.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(away_e, PointLight2d::flashlight().with_cone(0.2, 0.4))
            .unwrap();

        // Off-screen spotlight at x = 8, radius = 6, rotated 180° to point INTO (-X) -> visible!
        // Also test clamping when inner_angle_rad > outer_angle_rad.
        let mut toward_tf = Transform::from_xyz(8.0, 0.0, 0.0);
        toward_tf.rotation = glam::Quat::from_rotation_z(std::f32::consts::PI);
        let toward_e = spawn_spatial(runtime.world_mut(), toward_tf);
        runtime
            .world_mut()
            .add_component(
                toward_e,
                PointLight2d::spot([1.0, 0.9, 0.8], 3.0, 6.0, 0.8, 0.4),
            )
            .unwrap();

        let mut builder = runtime.schedule_builder("spot_light_2d_test");
        let prop = builder.add_system(propagate_transforms_system);
        let ext = builder.add_system(extract_lighting_2d_system);
        builder.before(prop, ext);
        let mut schedule = builder.build().unwrap();
        runtime
            .step_with_delta(&mut schedule, std::time::Duration::from_millis(16))
            .unwrap();

        let stats = *runtime.world().resource::<Light2dExtractionStats>().unwrap();
        assert_eq!(stats.tested_lights, 2);
        assert_eq!(stats.culled_lights, 1);
        assert_eq!(stats.submitted_lights, 1);

        let staging = runtime.world().resource::<FrameLight2dStaging>().unwrap();
        assert!(staging.active);
        assert_eq!(staging.lights.len(), 1);
        let gpu = staging.lights[0];
        // Direction should point along -X.
        assert!((gpu.cone_params[0] - (-1.0)).abs() < 1e-4);
        assert!(gpu.cone_params[1].abs() < 1e-4);
        // inner was clamped to outer = 0.4 rad.
        assert!((gpu.cone_params[2] - 0.4_f32.cos()).abs() < 1e-5);
        assert!((gpu.cone_params[3] - 0.4_f32.cos()).abs() < 1e-5);
    }

    #[test]
    fn prefer_active_camera_2d_orders_by_view_priority_and_entity() {
        let mut world = cerberus::ecs::World::new();
        let e0 = world.spawn();
        let e1 = world.spawn();

        let primary_low = Camera2d::default();
        let primary_high = Camera2d::default().with_priority(10);
        let secondary_high = Camera2d::default()
            .with_view_id(replicant_gfx::ViewId(1))
            .with_priority(100);

        // Any camera replaces None.
        assert!(prefer_active_camera_2d(None, (e1, &secondary_high)));
        // ViewId(0) beats non-zero ViewId regardless of priority.
        assert!(prefer_active_camera_2d(
            Some((e0, &secondary_high)),
            (e1, &primary_low),
        ));
        assert!(!prefer_active_camera_2d(
            Some((e1, &primary_low)),
            (e0, &secondary_high),
        ));
        // Higher priority wins on the same ViewId.
        assert!(prefer_active_camera_2d(
            Some((e0, &primary_low)),
            (e1, &primary_high),
        ));
        assert!(!prefer_active_camera_2d(
            Some((e1, &primary_high)),
            (e0, &primary_low),
        ));
        // Equal ViewId and priority breaks ties deterministically by lower entity index.
        assert!(prefer_active_camera_2d(
            Some((e1, &primary_low)),
            (e0, &primary_low),
        ));
        assert!(!prefer_active_camera_2d(
            Some((e0, &primary_low)),
            (e1, &primary_low),
        ));
    }

    #[test]
    fn sprite_primitives_extract_into_single_mega_batch_with_shape_payloads() {
        use replicant_gfx::SpriteShapeKind;

        let mut runtime = EngineRuntime::new(Some(2));
        runtime
            .world_mut()
            .insert_resource(replicant_gfx::Frame2dDraw::new());
        runtime.world_mut().insert_resource(Frame2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(FrameTilemap2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(FrameLight2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(SpriteExtractionStats::default());

        let cam_e = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(
                cam_e,
                Camera2d::fixed_height(10.0).with_viewport(1000, 500),
            )
            .unwrap();

        let sprites_to_spawn: Vec<(Sprite, SpriteShapeKind)> = vec![
            (Sprite::rect(Vec2::ONE, Color::WHITE), SpriteShapeKind::Rect),
            (Sprite::circle(0.5, Color::RED), SpriteShapeKind::Circle),
            (
                Sprite::ellipse(Vec2::new(2.0, 1.0), Color::GREEN),
                SpriteShapeKind::Ellipse,
            ),
            (
                Sprite::rounded_rect(Vec2::new(2.0, 1.0), 0.25, Color::BLUE),
                SpriteShapeKind::RoundedRect,
            ),
            (
                Sprite::ring(1.0, 0.2, Color::CYAN),
                SpriteShapeKind::Ring,
            ),
            (
                Sprite::capsule(Vec2::new(2.0, 0.8), Color::YELLOW),
                SpriteShapeKind::Capsule,
            ),
            (
                Sprite::triangle(Vec2::new(1.5, 1.2), Color::ORANGE),
                SpriteShapeKind::Triangle,
            ),
            (
                Sprite::hexagon(1.0, true, Color::MAGENTA).with_hard_edges(true),
                SpriteShapeKind::RegularPolygon,
            ),
            (
                Sprite::star(5, 1.0, 0.45, Color::WHITE),
                SpriteShapeKind::Star,
            ),
        ];

        for (i, (sprite, _)) in sprites_to_spawn.iter().enumerate() {
            let e = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 0.0));
            runtime.world_mut().add_component(e, sprite.clone()).unwrap();
            runtime
                .world_mut()
                .add_component(e, SortOrder2d::new(SortingLayer::ENTITIES, i as i16))
                .unwrap();
        }

        let mut builder = runtime.schedule_builder("sprite_primitives_extract_test");
        let prop = builder.add_system(propagate_transforms_system);
        let clear = builder.add_system(clear_frame_2d_system);
        let ext = builder.add_system(extract_sprites_2d_system);
        builder.before(prop, ext).before(clear, ext);
        let mut schedule = builder.build().unwrap();

        runtime.step(&mut schedule).unwrap();

        let stats = *runtime.world().resource::<SpriteExtractionStats>().unwrap();
        assert_eq!(stats.submitted_sprites, 9);
        assert_eq!(stats.batch_count, 1);

        let staging = runtime.world().resource::<Frame2dStaging>().unwrap();
        for (i, (_, expected_kind)) in sprites_to_spawn.iter().enumerate() {
            assert_eq!(staging.instances[i].shape_kind(), *expected_kind);
        }
        // RoundedRect corner_radius = 0.25
        assert!((staging.instances[3].shape_param0() - 0.25).abs() < 1e-6);
        // Ring thickness = 0.2
        assert!((staging.instances[4].shape_param0() - 0.2).abs() < 1e-6);
        // Flat-top hexagon: rotation = FRAC_PI_6, sides = 6, hard_edges = true
        assert!((staging.instances[7].shape_param0() - std::f32::consts::FRAC_PI_6).abs() < 1e-6);
        assert_eq!(staging.instances[7].shape_param1() & 0xFF, 6);
        assert!(staging.instances[7].shape_hard_edges());
        // 5-pointed star
        assert_eq!(staging.instances[8].shape_param1() & 0xFF, 5);
    }

    #[test]
    fn sprite_shape_ron_serialization_roundtrip_and_backwards_compat() {
        use crate::scene::{
            SaveOptions, SceneDocument, SceneTypeRegistry, SpawnOptions, save_world_to_ron,
            spawn_scene,
        };

        let mut src = EngineRuntime::new(Some(1));
        let e_hex = spawn_spatial(src.world_mut(), Transform::from_xyz(1.0, 2.0, 0.0));
        src.world_mut()
            .add_component(
                e_hex,
                Sprite::hexagon(1.5, true, Color::CYAN)
                    .with_shape(SpriteShape::RegularPolygon {
                        sides: 6,
                        rotation_rad: std::f32::consts::FRAC_PI_6,
                        corner_radius: 0.15,
                    })
                    .with_hard_edges(true),
            )
            .unwrap();

        let e_star = spawn_spatial(src.world_mut(), Transform::from_xyz(-1.0, 0.0, 0.0));
        src.world_mut()
            .add_component(e_star, Sprite::star(7, 1.0, 0.4, Color::YELLOW))
            .unwrap();

        let reg = src.world().resource::<SceneTypeRegistry>().unwrap().clone();
        let ron = save_world_to_ron(src.world(), &reg, &SaveOptions::default()).unwrap();
        assert!(ron.contains("RegularPolygon"));
        assert!(ron.contains("Star"));

        let doc = SceneDocument::from_ron(&ron).unwrap();
        let mut dst = EngineRuntime::new(Some(1));
        let spawned = spawn_scene(dst.world_mut(), &reg, &doc, &SpawnOptions::default()).unwrap();
        assert_eq!(spawned.entity_map.len(), 2);

        let mut saw_hex = false;
        let mut saw_star = false;
        for (_, e) in spawned.entity_map.iter() {
            let sp = dst.world().get::<Sprite>(e).unwrap();
            match sp.shape {
                SpriteShape::RegularPolygon {
                    sides,
                    rotation_rad,
                    corner_radius,
                } => {
                    assert_eq!(sides, 6);
                    assert!((rotation_rad - std::f32::consts::FRAC_PI_6).abs() < 1e-5);
                    assert!((corner_radius - 0.15).abs() < 1e-5);
                    assert!(sp.hard_edges);
                    saw_hex = true;
                }
                SpriteShape::Star {
                    points,
                    inner_ratio,
                    rotation_rad,
                } => {
                    assert_eq!(points, 7);
                    assert!((inner_ratio - 0.4).abs() < 1e-5);
                    assert!(rotation_rad.abs() < 1e-5);
                    assert!(!sp.hard_edges);
                    saw_star = true;
                }
                other => panic!("unexpected sprite shape: {other:?}"),
            }
        }
        assert!(saw_hex && saw_star);

        // Backwards compatibility: remove `shape` and `hard_edges` from the serialized Sprite
        // map and ensure a legacy scene document deserializes cleanly as Rect with hard_edges=false.
        let mut legacy_doc = doc;
        for entity in &mut legacy_doc.entities {
            if let Some(crate::scene::SceneValue::Map(map)) =
                entity.components.get_mut(crate::scene::TYPE_NAME_SPRITE)
            {
                map.remove("shape");
                map.remove("hard_edges");
            }
        }
        let mut legacy_dst = EngineRuntime::new(Some(1));
        let legacy_spawned =
            spawn_scene(legacy_dst.world_mut(), &reg, &legacy_doc, &SpawnOptions::default())
                .unwrap();
        for (_, e) in legacy_spawned.entity_map.iter() {
            let sp = legacy_dst.world().get::<Sprite>(e).unwrap();
            assert_eq!(sp.shape, SpriteShape::Rect);
            assert!(!sp.hard_edges);
        }
    }

    #[test]
    fn light_occluder_from_sprite_shape_and_particle_sprite_shapes_work() {
        use replicant_gfx::SpriteShapeKind;

        // 1. LightOccluder2d shape helpers produce expected segment counts & anchor offsets.
        let tri_occ = LightOccluder2d::from_sprite_shape(
            SpriteShape::Triangle { apex_offset: 0.0 },
            Vec2::new(2.0, 2.0),
            Vec2::new(0.5, 0.0),
        );
        assert_eq!(tri_occ.segments.len(), 3);
        // Bottom-center anchor shifts y=0..2 -> top apex sits at (0, 2).
        assert!(tri_occ.segments.iter().any(|s| (s[0] - Vec2::new(0.0, 2.0)).length() < 1e-4));

        let hex_occ = LightOccluder2d::from_sprite_shape(
            SpriteShape::RegularPolygon {
                sides: 6,
                rotation_rad: std::f32::consts::FRAC_PI_6,
                corner_radius: 0.0,
            },
            Vec2::splat(2.0),
            Vec2::splat(0.5),
        );
        assert_eq!(hex_occ.segments.len(), 6);

        let star_occ = LightOccluder2d::from_sprite_shape(
            SpriteShape::Star {
                points: 5,
                inner_ratio: 0.5,
                rotation_rad: 0.0,
            },
            Vec2::splat(2.0),
            Vec2::splat(0.5),
        );
        assert_eq!(star_occ.segments.len(), 10);

        let circle_occ =
            LightOccluder2d::from_sprite_shape(SpriteShape::Circle, Vec2::splat(2.0), Vec2::splat(0.5));
        assert_eq!(circle_occ.segments.len(), 16);

        let rrect_occ = LightOccluder2d::from_sprite_shape(
            SpriteShape::RoundedRect { corner_radius: 0.25 },
            Vec2::new(2.0, 1.0),
            Vec2::splat(0.5),
        );
        assert_eq!(rrect_occ.segments.len(), 20);
        // Sharp corner (1.0, 0.5) must be rounded away.
        assert!(
            rrect_occ
                .segments
                .iter()
                .all(|s| (s[0] - Vec2::new(1.0, 0.5)).length() > 0.05)
        );
        let rrect_sharp = LightOccluder2d::from_sprite_shape(
            SpriteShape::RoundedRect { corner_radius: 0.0 },
            Vec2::new(2.0, 1.0),
            Vec2::splat(0.5),
        );
        assert_eq!(rrect_sharp.segments.len(), 4);

        let h_capsule = LightOccluder2d::from_sprite_shape(
            SpriteShape::Capsule,
            Vec2::new(4.0, 1.0),
            Vec2::splat(0.5),
        );
        assert_eq!(h_capsule.segments.len(), 18);
        assert!(h_capsule.segments.iter().any(|s| (s[0].x - 2.0).abs() < 1e-4));
        assert!(h_capsule.segments.iter().any(|s| (s[0].x + 2.0).abs() < 1e-4));

        let v_capsule = LightOccluder2d::from_sprite_shape(
            SpriteShape::Capsule,
            Vec2::new(1.0, 4.0),
            Vec2::splat(0.5),
        );
        assert_eq!(v_capsule.segments.len(), 18);
        assert!(v_capsule.segments.iter().any(|s| (s[0].y - 2.0).abs() < 1e-4));
        assert!(v_capsule.segments.iter().any(|s| (s[0].y + 2.0).abs() < 1e-4));

        let rounded_hex = LightOccluder2d::from_sprite_shape(
            SpriteShape::RegularPolygon {
                sides: 6,
                rotation_rad: 0.0,
                corner_radius: 0.2,
            },
            Vec2::splat(2.0),
            Vec2::splat(0.5),
        );
        assert_eq!(rounded_hex.segments.len(), 24);

        let ring_occ = LightOccluder2d::from_sprite_shape(
            SpriteShape::Ring { thickness: 0.25 },
            Vec2::splat(2.0),
            Vec2::splat(0.5),
        );
        // Outer loop (16) + inner loop (16).
        assert_eq!(ring_occ.segments.len(), 32);

        let solid_ring = LightOccluder2d::from_sprite_shape(
            SpriteShape::Ring { thickness: 2.0 },
            Vec2::splat(2.0),
            Vec2::splat(0.5),
        );
        assert_eq!(solid_ring.segments.len(), 16);

        let empty_occ = LightOccluder2d::from_sprite_shape(
            SpriteShape::Circle,
            Vec2::ZERO,
            Vec2::splat(0.5),
        );
        assert!(empty_occ.segments.is_empty());

        // 2. ParticleEffect2d with SpriteShape extracts primitive instances into Frame2dStaging.
        let mut runtime = EngineRuntime::new(Some(2));
        runtime
            .world_mut()
            .insert_resource(replicant_gfx::Frame2dDraw::new());
        runtime.world_mut().insert_resource(Frame2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(FrameTilemap2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(FrameLight2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(SpriteExtractionStats::default());
        runtime
            .world_mut()
            .insert_resource(Particle2dStats::default());

        let cam_e = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(
                cam_e,
                Camera2d::fixed_height(10.0).with_viewport(1000, 500),
            )
            .unwrap();

        let fx = ParticleEffect2d::default()
            .with_capacity(8)
            .with_spawn_rate(0.0)
            .with_burst(ParticleBurst2d::once(0.0, 3))
            .with_initial_speed(RangeF32::constant(0.0))
            .with_sprite_shape(SpriteShape::RegularPolygon {
                sides: 6,
                rotation_rad: 0.0,
                corner_radius: 0.0,
            })
            .with_hard_edges(true);
        let pe = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(pe, ParticleEmitter2d::new(fx))
            .unwrap();

        let mut builder = runtime.schedule_builder("particle_shape_test");
        let prop = builder.add_system(propagate_transforms_system);
        let sim = builder.add_system(simulate_particles_2d_system);
        let clear = builder.add_system(clear_frame_2d_system);
        let ext_p = builder.add_system(extract_particles_2d_system);
        let ext_s = builder.add_system(extract_sprites_2d_system);
        builder
            .before(prop, sim)
            .before(sim, ext_p)
            .before(clear, ext_p)
            .before(ext_p, ext_s);
        let mut schedule = builder.build().unwrap();

        runtime
            .step_with_delta(&mut schedule, std::time::Duration::from_millis(16))
            .unwrap();

        let staging = runtime.world().resource::<Frame2dStaging>().unwrap();
        assert_eq!(staging.instances.len(), 3);
        for inst in &staging.instances {
            assert_eq!(inst.shape_kind(), SpriteShapeKind::RegularPolygon);
            assert_eq!(inst.shape_param1() & 0xFF, 6);
            assert!(inst.shape_hard_edges());
        }
    }

    #[test]
    fn extract_lighting_2d_tracks_sprite_shape_when_match_sprite_enabled() {
        let mut runtime = EngineRuntime::new(Some(2));
        runtime.world_mut().insert_resource(AmbientLight2d::default());
        runtime
            .world_mut()
            .insert_resource(crate::SceneManager::new());
        runtime
            .world_mut()
            .insert_resource(FrameLight2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(Light2dExtractionStats::default());

        let cam_e = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(
                cam_e,
                Camera2d::fixed_height(10.0).with_viewport(1000, 500),
            )
            .unwrap();

        let light_e = spawn_spatial(runtime.world_mut(), Transform::from_xyz(-2.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(
                light_e,
                PointLight2d::new([1.0, 1.0, 1.0], 1.0, 5.0).with_shadows(true, 0.0),
            )
            .unwrap();

        // Entity starts with a triangle sprite and an occluder with empty custom segments
        // but match_sprite = true.
        let occ_e = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(occ_e, Sprite::triangle(Vec2::splat(2.0), Color::WHITE))
            .unwrap();
        runtime
            .world_mut()
            .add_component(occ_e, LightOccluder2d::default().with_match_sprite(true))
            .unwrap();

        let mut builder = runtime.schedule_builder("lighting_match_sprite_test");
        let prop = builder.add_system(propagate_transforms_system);
        let ext = builder.add_system(extract_lighting_2d_system);
        builder.before(prop, ext);
        let mut schedule = builder.build().unwrap();

        runtime
            .step_with_delta(&mut schedule, std::time::Duration::from_millis(16))
            .unwrap();
        assert_eq!(
            runtime
                .world()
                .resource::<FrameLight2dStaging>()
                .unwrap()
                .occluders
                .len(),
            3
        );

        // Mutating the sprite's shape to a circle updates extracted occluder segments live.
        runtime.world_mut().get_mut::<Sprite>(occ_e).unwrap().shape = SpriteShape::Circle;
        runtime
            .step_with_delta(&mut schedule, std::time::Duration::from_millis(16))
            .unwrap();
        assert_eq!(
            runtime
                .world()
                .resource::<FrameLight2dStaging>()
                .unwrap()
                .occluders
                .len(),
            16
        );

        // Disabling match_sprite falls back to custom segments (empty here).
        runtime
            .world_mut()
            .get_mut::<LightOccluder2d>(occ_e)
            .unwrap()
            .match_sprite = false;
        runtime
            .step_with_delta(&mut schedule, std::time::Duration::from_millis(16))
            .unwrap();
        assert_eq!(
            runtime
                .world()
                .resource::<FrameLight2dStaging>()
                .unwrap()
                .occluders
                .len(),
            0
        );
    }

    #[test]
    fn occluder_shadow_layers_cull_mode_group_and_negative_scale_winding() {
        use crate::scene::{Transform, propagate_transforms_system, spawn_spatial};

        // Defaults: closed shapes use CullFront, single segment uses Both.
        assert_eq!(LightOccluder2d::default().cull_mode, ShadowCullMode2d::CullFront);
        assert_eq!(LightOccluder2d::rect(Vec2::ONE).cull_mode, ShadowCullMode2d::CullFront);
        assert_eq!(
            LightOccluder2d::segment(Vec2::ZERO, Vec2::X).cull_mode,
            ShadowCullMode2d::Both
        );
        assert_eq!(PointLight2d::default().shadow_mask, u32::MAX);
        assert_eq!(LightOccluder2d::default().shadow_layers, 1);

        // flip_winding swaps segment endpoints and reverses order.
        let mut poly = LightOccluder2d::polygon(&[Vec2::ZERO, Vec2::X, Vec2::Y]);
        let orig_first = poly.segments[0];
        poly.flip_winding();
        assert_eq!(
            poly.segments.last().copied().unwrap(),
            [orig_first[1], orig_first[0]]
        );

        let mut runtime = EngineRuntime::new(Some(2));
        runtime.world_mut().insert_resource(AmbientLight2d::default());
        runtime
            .world_mut()
            .insert_resource(FrameLight2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(Light2dExtractionStats::default());
        runtime
            .world_mut()
            .insert_resource(crate::scene::SceneManager::new());

        let cam = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(
                cam,
                Camera2d::fixed_height(10.0).with_viewport(1000, 500),
            )
            .unwrap();

        // Light only sees layer 1 (bit 1) and belongs to group 7.
        let light = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(
                light,
                PointLight2d::default()
                    .with_shadow_mask(1 << 1)
                    .with_shadow_group(7),
            )
            .unwrap();

        // Occluder on layer 0 should be culled on CPU during extraction.
        let occ_l0 = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(occ_l0, LightOccluder2d::segment(Vec2::ZERO, Vec2::X))
            .unwrap();

        // Occluder on layer 1 with negative X scale should have swapped endpoints and propagate group 7.
        let mut tf = Transform::IDENTITY;
        tf.scale = glam::Vec3::new(-1.0, 1.0, 1.0);
        let occ_l1 = spawn_spatial(runtime.world_mut(), tf);
        runtime
            .world_mut()
            .add_component(
                occ_l1,
                LightOccluder2d::segment(Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0))
                    .with_shadow_layers(1 << 1)
                    .with_cull_mode(ShadowCullMode2d::CullBack)
                    .with_shadow_group(7),
            )
            .unwrap();

        let mut builder = runtime.schedule_builder("lighting_layers_cull_group_test");
        let prop = builder.add_system(propagate_transforms_system);
        let ext = builder.add_system(extract_lighting_2d_system);
        builder.before(prop, ext);
        let mut schedule = builder.build().unwrap();
        runtime
            .step_with_delta(&mut schedule, std::time::Duration::from_millis(16))
            .unwrap();

        let staging = runtime.world().resource::<FrameLight2dStaging>().unwrap();
        assert_eq!(staging.lights.len(), 1);
        assert_eq!(staging.lights[0].shadow_mask, 1 << 1);
        assert_eq!(staging.lights[0].shadow_group, 7);

        assert_eq!(staging.occluders.len(), 1);
        let seg = staging.occluders[0];
        assert_eq!(seg.shadow_layers, 1 << 1);
        assert_eq!(seg.flags, replicant_gfx::OCCLUDER_2D_CULL_BACK);
        assert_eq!(seg.shadow_group, 7);
        // Original (0,0)->(1,0) scaled by (-1,1) is (0,0)->(-1,0), then flipped to (-1,0)->(0,0).
        assert!((seg.a[0] - (-1.0)).abs() < 1e-5);
        assert!((seg.b[0] - 0.0).abs() < 1e-5);
    }

    #[test]
    fn light_layers_defaults_builders_and_extraction() {
        use crate::scene::{Transform, propagate_transforms_system, spawn_spatial};
        use replicant_assets::AssetServer;

        // Defaults match 32-bit shadow layer parity.
        assert_eq!(Sprite::default().light_layers, 1);
        assert_eq!(Sprite::default().unlit().light_layers, 0);
        assert_eq!(Sprite::default().with_light_layers(1 << 5).light_layers, 1 << 5);
        assert_eq!(PointLight2d::default().light_mask, u32::MAX);
        assert_eq!(PointLight2d::default().with_light_mask(1 << 2).light_mask, 1 << 2);
        assert_eq!(AmbientLight2d::default().light_mask, u32::MAX);
        assert_eq!(AmbientLight2d::default().with_light_mask(0b101).light_mask, 0b101);

        let mut runtime = EngineRuntime::new(Some(2));
        runtime.world_mut().insert_resource(AssetServer::new());
        runtime
            .world_mut()
            .insert_resource(AmbientLight2d::new([0.1, 0.2, 0.3], 1.0).with_light_mask(1 << 1));
        runtime.world_mut().insert_resource(Frame2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(SpriteExtractionStats::default());
        runtime
            .world_mut()
            .insert_resource(FrameTilemap2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(TilemapExtractionStats::default());
        runtime
            .world_mut()
            .insert_resource(FrameLight2dStaging::new());
        runtime
            .world_mut()
            .insert_resource(Light2dExtractionStats::default());
        runtime
            .world_mut()
            .insert_resource(crate::scene::SceneManager::new());

        let cam = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(
                cam,
                Camera2d::fixed_height(10.0).with_viewport(1000, 500),
            )
            .unwrap();

        let s_unlit = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(s_unlit, Sprite::solid(Vec2::ONE, Color::WHITE).unlit())
            .unwrap();

        let s_l3 = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(
                s_l3,
                Sprite::solid(Vec2::ONE, Color::RED).with_light_layers(1 << 3),
            )
            .unwrap();

        let mut tileset = Tileset::from_grid((64, 64), (16, 16), 4, 4);
        tileset.bindless_texture = Some(BindlessTextureIndex::new(4));
        let mut tilemap = Tilemap::new(tileset, Vec2::ONE).with_light_layers(1 << 7);
        tilemap.set_tile(0, 0, PackedTile::new(0));
        let tm_entity = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(tm_entity, tilemap)
            .unwrap();

        let light = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(light, PointLight2d::default().with_light_mask(1 << 3))
            .unwrap();

        let mut builder = runtime.schedule_builder("light_layers_extract_test");
        let prop = builder.add_system(propagate_transforms_system);
        let ext_tm = builder.add_system(extract_tilemaps_2d_system);
        let ext_sp = builder.add_system(extract_sprites_2d_system);
        let ext_lt = builder.add_system(extract_lighting_2d_system);
        builder.before(prop, ext_tm);
        builder.before(ext_tm, ext_sp);
        builder.before(prop, ext_lt);
        let mut schedule = builder.build().unwrap();
        runtime
            .step_with_delta(&mut schedule, std::time::Duration::from_millis(16))
            .unwrap();

        let sp_staging = runtime.world().resource::<Frame2dStaging>().unwrap();
        assert_eq!(sp_staging.instances.len(), 2);
        let mut layers: Vec<u32> = sp_staging.instances.iter().map(|i| i.light_layers).collect();
        layers.sort_unstable();
        assert_eq!(layers, vec![0, 1 << 3]);

        let tm_staging = runtime.world().resource::<FrameTilemap2dStaging>().unwrap();
        assert_eq!(tm_staging.chunks.len(), 1);
        assert_eq!(tm_staging.chunks[0].bindings[3], 1 << 7);

        let lt_staging = runtime.world().resource::<FrameLight2dStaging>().unwrap();
        assert_eq!(lt_staging.ambient_light_mask, 1 << 1);
        assert_eq!(lt_staging.lights.len(), 1);
        assert_eq!(lt_staging.lights[0].light_mask, 1 << 3);
    }
}
