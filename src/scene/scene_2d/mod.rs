//! 2D game scene primitives: orthographic pixel-snapped camera, texture atlases,
//! bindless mega-batched sprites, sorting layers, and parallel 2D extraction.

pub mod atlas;
pub mod camera_2d;
pub mod extract_2d;
pub mod sprite;

pub use atlas::{
    AtlasGridDesc, AtlasRegion, AtlasRegionId, TextureAtlas, TextureAtlasFile, TextureAtlasLoader,
};
pub use camera_2d::{
    Camera2d, PixelSnapMode, Rect2d, ScalingMode2d, sync_camera_2d_viewport_system,
};
pub use extract_2d::{
    ExtractedSprite, Frame2dStaging, PARALLEL_SPRITE_EXTRACT_CHUNK_SIZE, SpriteExtractionStats,
    clear_frame_2d_system, extract_sprites_2d_system,
};
pub use sprite::{SortOrder2d, SortingLayer, Sprite, SpriteSortKey};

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
}
