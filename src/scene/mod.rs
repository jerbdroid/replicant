//! 3D Scene & Camera ECS components and extraction systems for Replicant.
//!
//! - [`Transform`], [`GlobalTransform`], [`Name`]: right-handed Y-up local TRS & propagated
//!   world-space matrix components.
//! - [`Parent`], [`Children`], [`propagate_transforms_system`], [`set_parent`], [`remove_parent`],
//!   [`spawn_spatial`]: ECS parent-child transform hierarchy.
//! - [`Camera`] & [`Projection`]: perspective/orthographic view + `[0, 1]` depth projection.
//! - [`MeshRenderer`]: renderable mesh/material component.
//! - [`FrameInstanceStaging`], [`extract_scene_system`], [`upload_frame_instances_system`],
//!   [`compile_scene_draw_lists_system`], and [`sync_camera_aspect_system`]: split-thread
//!   scene extraction -> GPU instance upload -> parallel draw-list compilation pipeline.

pub mod camera;
pub mod extract;
pub mod gltf_spawn;
pub mod hierarchy;
pub mod lighting;
pub mod manager;
pub mod mesh_renderer;
pub mod scene_2d;
pub mod serialization;
pub mod spatial_index;
pub mod transform;

pub use camera::{Camera, Projection};
pub use extract::{
    FrameInstanceStaging, SceneExtractionStats, WorldBoundsSyncState,
    compile_scene_draw_lists_system, extract_scene_system, sync_camera_aspect_system,
    update_world_bounds_system, upload_frame_instances_system,
};
pub use gltf_spawn::{SpawnGltfOptions, SpawnedGltfScene, spawn_gltf_scene};
pub use hierarchy::{
    Children, HierarchyTransformError, PARALLEL_TRANSFORM_CHUNK_SIZE, Parent,
    compute_relative_mat4, compute_world_mat4, invalidate_subtree_transform_caches,
    is_descendant_or_self, parent_relative_mat4, parent_world_mat4, propagate_transforms_system,
    remove_parent, set_parent, set_parent_cross_scene, spawn_spatial, try_set_parent,
    walk_subtree_relative, walk_subtree_relative_with,
};
pub use lighting::{
    DirectionalLight, FrameLightingStaging, LightingExtractionStats, PointLight, SceneEnvironment,
    SkyboxMode, SpotLight, extract_lighting_system, upload_frame_lighting_system,
};
pub use manager::{
    ActivePlaySession, EditorVisibilityFilter, IsolationLayer, IsolationPolicy, LayerAllocator,
    LayerMask, MAX_ISOLATION_LAYERS, OptRes, PlaySessionId, SceneAssignment, SceneContext,
    SceneEvent, SceneId, SceneLoadOptions, SceneManager, SceneMember, SceneResources,
    SceneSimulating, SceneState, SceneTime, SceneTransitionId, SceneTransitionPolicy,
    SceneTransitionState, SceneVisible, camera_is_visible, entity_is_simulating,
    entity_visible_to_layers, entity_visible_to_view, scene_manager_lifecycle_system,
    scene_manager_tick_time_system,
};
pub use mesh_renderer::{MeshRenderer, WorldBounds};
pub use scene_2d::{
    AmbientLight2d, AtlasGridDesc, AtlasRegion, AtlasRegionId, Camera2d, ColorGradient, ColorStop,
    Curve1d, DEFAULT_UNITS_PER_SVG_UNIT, EmitterShape2d, ExtractedSprite, ExtractedSvg,
    ExtractedTileChunk, Frame2dStaging, FrameLight2dStaging, FrameSvg2dStaging,
    FrameTilemap2dStaging, Light2dExtractionStats, LightOccluder2d, LightOccluderDebugConfig,
    Lighting2dDebugDrawPlugin, Lighting2dDebugState, LightingMode2d,
    PARALLEL_PARTICLE_SIM_THRESHOLD, PARALLEL_SPRITE_EXTRACT_CHUNK_SIZE,
    PackedTile, Particle2dStats, ParticleBlendMode, ParticleBurst2d, ParticleEffect2d,
    ParticleEffect2dFile, ParticleEffect2dLoader, ParticleEffectSource, ParticleEmitter2d,
    ParticleFilter, PixelSnapMode, PointLight2d, PointLightDebugConfig, RangeF32, RangeU32, RangeVec2,
    RayTracedLighting2dSettings, RayTracedQualityPreset2d, Rect2d, ScalingMode2d,
    ShadowCullMode2d, SimulationSpace2d, SortOrder2d, SortingLayer, Sprite, SpriteExtractionStats,
    SpriteShape, SpriteSheetAnimation, SpriteSlice, SpriteSortKey, StagedVirtualCanvas, Svg2d,
    SvgAnim2dPlugin, SvgAnimClock, SvgAnimEventQueue, SvgAnimSet, SvgAnimStats, SvgAnimator,
    SvgAspectMode, SvgBoundsMode, SvgClip, SvgClipLoader, SvgExtractionStats, SvgGraph,
    SvgGraphLoader, SvgNodeOverride, SvgNodeOverrides, SvgRig, SvgRigInstance, SvgRigLoader,
    SvgSocketAttachment,
    SvgSocketTransformCache, TextureAtlas, TextureAtlasFile, TextureAtlasLoader, TileChunk,
    Tilemap, TilemapExtractionStats, Tileset, VirtualFit, advance_and_evaluate_svg_anim_system,
    advance_sprite_animations_system, apply_script_svg_anim_command,
    apply_svg_socket_attachments_system, clear_frame_2d_system, clear_frame_svg_2d_system,
    compute_svg_to_local_affine, compute_svg_to_world_affine, dispatch_svg_anim_events_system,
    extract_lighting_2d_system, extract_particles_2d_system, extract_sprites_2d_system,
    extract_svg_occluders_2d_system, extract_svgs_2d_system, extract_tilemaps_2d_system,
    resolve_svg_rig_bindings_system, simulate_particles_2d_system, spawn_svg_socket_collider,
    sync_camera_2d_viewport_system, sync_svg_node_overrides_system, DispatchedSvgAnimEvent,
};
pub use serialization::{
    ComponentRegistration, DeserializeComponentFn, DeserializeContext, DeserializeResourceFn,
    EntityMap, GltfSceneRef, LoadedGltfHandles, MaterialSource, MeshSource, PendingPrefabInstance,
    PendingSceneInstance, PersistentId, PrefabAsset, PrefabAssetLoader, PrefabDocument,
    PrefabInstance, PrefabNodeOverride, PrefabRef, RemapComponentEntitiesFn, RemoveComponentFn,
    RenderAssetBinding, ResourceRegistration, SCENE_FORMAT_VERSION, SaveOptions, SaveScope,
    SceneAsset, SceneAssetLoader, SceneDocument, SceneEntityId, SceneError, SceneInstance,
    SceneLoadError, SceneTypeRegistry, SceneValue, SerializeComponentFn, SerializeContext,
    SerializeResourceFn, SerializedEntity, SpawnMode, SpawnOptions, SpawnedPrefab, SpawnedScene,
    TYPE_NAME_AMBIENT_LIGHT_2D, TYPE_NAME_CAMERA, TYPE_NAME_CAMERA_2D, TYPE_NAME_DIRECTIONAL_LIGHT,
    TYPE_NAME_GLTF_SCENE_REF, TYPE_NAME_LIGHT_OCCLUDER_2D, TYPE_NAME_NAME,
    TYPE_NAME_PARTICLE_EMITTER_2D, TYPE_NAME_PERSISTENT_ID, TYPE_NAME_POINT_LIGHT,
    TYPE_NAME_POINT_LIGHT_2D, TYPE_NAME_RENDER_ASSET_BINDING, TYPE_NAME_SCENE_ENVIRONMENT,
    TYPE_NAME_SCRIPT_DATA, TYPE_NAME_SORT_ORDER_2D, TYPE_NAME_SPOT_LIGHT, TYPE_NAME_SPRITE,
    TYPE_NAME_SPRITE_ANIMATION, TYPE_NAME_SPRITE_SLICE, TYPE_NAME_SVG_2D, TYPE_NAME_SVG_ANIMATOR,
    TYPE_NAME_SVG_NODE_OVERRIDES, TYPE_NAME_SVG_RIG_INSTANCE, TYPE_NAME_SVG_SOCKET_ATTACHMENT,
    TYPE_NAME_TILEMAP,
    TYPE_NAME_TRANSFORM,
    Transient,
    UnknownTypePolicy, entity_serde, from_scene_value, option_entity_serde,
    pending_prefab_spawn_system, pending_scene_spawn_system, prefab_hot_reload_system,
    register_asset_ref_types, register_builtin_scene_types, save_prefab, save_prefab_to_ron,
    save_world, save_world_to_ron, spawn_prefab_asset, spawn_scene, spawn_scene_asset,
    spawn_scene_from_ron, spawn_scene_with_assets, to_scene_value, vec_entity_serde,
    with_active_entity_map,
};
pub use spatial_index::{
    DEFAULT_DYNAMIC_REBUILD_SA_RATIO, DEFAULT_STATIC_REBUILD_SA_RATIO, SceneSpatialIndex,
    SpatialEntry, SpatialIndexStats, sync_spatial_index_system,
};
pub use transform::{GlobalTransform, Name, Transform, TransformCache};

#[cfg(test)]
mod tests {
    use glam::{Mat4, Quat, Vec3, Vec4};
    use replicant_gfx::{
        CompiledFrameDrawLists, DrawPhase, DrawPhaseMask, FrameInstanceBufferPool, GraphicsConfig,
        GraphicsEngine, MaterialDesc, MaterialPushConstants, MaterialRegistry, MeshRegistry,
        PhaseTargetTable, PipelineRegistry, ShaderLibrary, TextureFormat, VertexLayoutRegistry,
        ViewId, ViewportDrawConfig, primitives, record_viewport_draw_lists_pass,
    };

    use super::*;
    use crate::runtime::{EngineRuntime, clear_draw_lists_system};

    #[test]
    fn transform_and_camera_matrices_follow_right_handed_zero_to_one_depth() {
        let cam_tf = Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y);
        assert!((cam_tf.forward() - Vec3::NEG_Z).length() < 1e-5);
        assert!((cam_tf.right() - Vec3::X).length() < 1e-5);
        assert!((cam_tf.up() - Vec3::Y).length() < 1e-5);

        let cam_global = GlobalTransform::from(cam_tf);
        let cam = Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let vp = cam.view_projection(&cam_global);

        // Origin at z = 0 (distance 5.0 from camera) must map inside NDC x=0, y=0, z in (0, 1).
        let clip_origin = vp * Vec4::new(0.0, 0.0, 0.0, 1.0);
        let ndc_origin = clip_origin.truncate() / clip_origin.w;
        assert!(ndc_origin.x.abs() < 1e-5);
        assert!(ndc_origin.y.abs() < 1e-5);
        assert!(ndc_origin.z > 0.0 && ndc_origin.z < 1.0);

        // With flip_y = true (Vulkan default), +Y in world maps to negative NDC Y (top of screen).
        let clip_up = vp * Vec4::new(0.0, 1.0, 0.0, 1.0);
        let ndc_up = clip_up.truncate() / clip_up.w;
        assert!(ndc_up.y < 0.0);

        // Near plane (z = 4.9) maps to NDC z ~= 0.0; far plane (z = -95.0) maps to NDC z ~= 1.0.
        let clip_near = vp * Vec4::new(0.0, 0.0, 4.9, 1.0);
        let clip_far = vp * Vec4::new(0.0, 0.0, -95.0, 1.0);
        assert!((clip_near.z / clip_near.w).abs() < 1e-4);
        assert!((clip_far.z / clip_far.w - 1.0).abs() < 1e-4);

        // Normalized depth ordering: closer object has smaller sort_depth than farther object.
        let d_near = cam.normalized_depth(&cam_global, Vec3::new(0.0, 0.0, 2.0));
        let d_far = cam.normalized_depth(&cam_global, Vec3::new(0.0, 0.0, -10.0));
        assert!(d_near < d_far);

        let rot_tf = Transform::from_xyz(1.0, 2.0, 3.0)
            .with_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2))
            .with_scale(Vec3::splat(2.0));
        assert_ne!(rot_tf.to_mat4(), Mat4::IDENTITY);
    }

    #[test]
    fn propagate_transforms_computes_nested_hierarchy_reparenting_and_cycle_safety() {
        let mut runtime = EngineRuntime::new(Some(2));
        let world = runtime.world_mut();

        // Root at (10, 0, 0) rotated 90 degrees around +Y, scaled by 2.
        let root = spawn_spatial(
            world,
            Transform::from_xyz(10.0, 0.0, 0.0)
                .with_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2))
                .with_scale(Vec3::splat(2.0)),
        );
        // Child at local (1, 0, 0) -> rotated +90 deg around Y maps +X to -Z, scaled by 2 -> (10, 0, -2).
        let child = spawn_spatial(world, Transform::from_xyz(1.0, 0.0, 0.0));
        // Grandchild at local (0, 3, 0) -> scaled by 2 -> (10, 6, -2).
        let grandchild = spawn_spatial(world, Transform::from_xyz(0.0, 3.0, 0.0));

        set_parent(world, child, root).unwrap();
        set_parent(world, grandchild, child).unwrap();

        let mut builder = runtime.schedule_builder("hierarchy_test");
        builder.add_system(propagate_transforms_system);
        let mut schedule = builder.build().unwrap();
        assert_eq!(schedule.main_thread_system_count(), 0);

        runtime.step(&mut schedule).unwrap();

        let g_root = runtime.world().get::<GlobalTransform>(root).unwrap();
        let g_child = runtime.world().get::<GlobalTransform>(child).unwrap();
        let g_grand = runtime.world().get::<GlobalTransform>(grandchild).unwrap();
        assert!((g_root.translation() - Vec3::new(10.0, 0.0, 0.0)).length() < 1e-4);
        assert!((g_child.translation() - Vec3::new(10.0, 0.0, -2.0)).length() < 1e-4);
        assert!((g_grand.translation() - Vec3::new(10.0, 6.0, -2.0)).length() < 1e-4);

        // Detach child -> child becomes root at (1, 0, 0), grandchild moves to (1, 3, 0).
        assert!(remove_parent(runtime.world_mut(), child));
        assert!(!remove_parent(runtime.world_mut(), child));
        assert!(runtime.world().get::<Children>(root).unwrap().is_empty());

        runtime.step(&mut schedule).unwrap();
        let g_child2 = runtime.world().get::<GlobalTransform>(child).unwrap();
        let g_grand2 = runtime.world().get::<GlobalTransform>(grandchild).unwrap();
        assert!((g_child2.translation() - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-4);
        assert!((g_grand2.translation() - Vec3::new(1.0, 3.0, 0.0)).length() < 1e-4);

        // Non-spatial intermediate node passes parent transform through to spatial descendant.
        let group = runtime.world_mut().spawn();
        set_parent(runtime.world_mut(), group, root).unwrap();
        set_parent(runtime.world_mut(), child, group).unwrap();
        runtime.step(&mut schedule).unwrap();
        let g_child3 = runtime.world().get::<GlobalTransform>(child).unwrap();
        assert!((g_child3.translation() - Vec3::new(10.0, 0.0, -2.0)).length() < 1e-4);

        // Accidental cycle between root and child does not infinite-loop.
        runtime
            .world_mut()
            .get_mut::<Children>(child)
            .unwrap()
            .0
            .push(root);
        runtime.step(&mut schedule).unwrap();
    }

    #[test]
    fn propagate_transforms_dirty_tracking_skips_clean_and_handles_reparenting() {
        let mut runtime = EngineRuntime::new(Some(4));
        let world = runtime.world_mut();

        // 1. Clean flat root skips GlobalTransform writes until local Transform mutates.
        let flat_root = spawn_spatial(world, Transform::from_xyz(3.0, 4.0, 5.0));

        // 2. Static root with two branches: one moving child + grandchild, one clean sibling.
        let root_a = spawn_spatial(world, Transform::from_xyz(10.0, 0.0, 0.0));
        let root_b = spawn_spatial(world, Transform::from_xyz(-20.0, 0.0, 0.0));
        let moving_child = spawn_spatial(world, Transform::from_xyz(1.0, 0.0, 0.0));
        let grandchild = spawn_spatial(world, Transform::from_xyz(0.0, 2.0, 0.0));
        let clean_sibling = spawn_spatial(world, Transform::from_xyz(0.0, 0.0, 7.0));
        set_parent(world, moving_child, root_a).unwrap();
        set_parent(world, grandchild, moving_child).unwrap();
        set_parent(world, clean_sibling, root_a).unwrap();

        // 3. Non-spatial intermediate group reparented between two static roots.
        let group = world.spawn();
        let group_child = spawn_spatial(world, Transform::from_xyz(0.0, 5.0, 0.0));
        set_parent(world, group, root_a).unwrap();
        set_parent(world, group_child, group).unwrap();

        // 4. Manual entity without TransformCache still propagates unconditionally.
        let manual_root = world.spawn();
        world
            .add_component(manual_root, Transform::from_xyz(7.0, 8.0, 9.0))
            .unwrap();
        world
            .add_component(manual_root, GlobalTransform::IDENTITY)
            .unwrap();

        let mut builder = runtime.schedule_builder("dirty_tracking_test");
        builder.add_system(propagate_transforms_system);
        let mut schedule = builder.build().unwrap();

        // Initial propagation settles all caches.
        runtime.step(&mut schedule).unwrap();
        assert_eq!(
            runtime.world().get::<GlobalTransform>(manual_root).unwrap().translation(),
            Vec3::new(7.0, 8.0, 9.0)
        );
        assert_eq!(
            runtime.world().get::<GlobalTransform>(grandchild).unwrap().translation(),
            Vec3::new(11.0, 2.0, 0.0)
        );
        assert_eq!(
            runtime.world().get::<GlobalTransform>(group_child).unwrap().translation(),
            Vec3::new(10.0, 5.0, 0.0)
        );

        // Overwrite GlobalTransform with a sentinel on clean entities to prove the next step
        // skips writing them when their Transform and Parent did not change.
        let sentinel = GlobalTransform::from_mat4(Mat4::from_translation(Vec3::new(999.0, 0.0, 0.0)));
        *runtime.world_mut().get_mut::<GlobalTransform>(flat_root).unwrap() = sentinel;
        *runtime.world_mut().get_mut::<GlobalTransform>(clean_sibling).unwrap() = sentinel;

        // Mutate only `moving_child` under static `root_a`.
        runtime
            .world_mut()
            .get_mut::<Transform>(moving_child)
            .unwrap()
            .translation = Vec3::new(5.0, 0.0, 0.0);

        runtime.step(&mut schedule).unwrap();

        // Clean flat root and clean sibling were skipped (sentinel preserved).
        assert_eq!(
            *runtime.world().get::<GlobalTransform>(flat_root).unwrap(),
            sentinel
        );
        assert_eq!(
            *runtime.world().get::<GlobalTransform>(clean_sibling).unwrap(),
            sentinel
        );
        // Moving child and its grandchild updated despite static root_a.
        assert_eq!(
            runtime.world().get::<GlobalTransform>(moving_child).unwrap().translation(),
            Vec3::new(15.0, 0.0, 0.0)
        );
        assert_eq!(
            runtime.world().get::<GlobalTransform>(grandchild).unwrap().translation(),
            Vec3::new(15.0, 2.0, 0.0)
        );

        // Mutate flat_root -> cache detects change and overwrites sentinel.
        runtime
            .world_mut()
            .get_mut::<Transform>(flat_root)
            .unwrap()
            .translation = Vec3::new(6.0, 7.0, 8.0);
        runtime.step(&mut schedule).unwrap();
        assert_eq!(
            runtime.world().get::<GlobalTransform>(flat_root).unwrap().translation(),
            Vec3::new(6.0, 7.0, 8.0)
        );

        // Reparent spatial child between two static roots (neither root nor child Transform changed).
        set_parent(runtime.world_mut(), clean_sibling, root_b).unwrap();
        // Reparent non-spatial intermediate group between two static roots.
        set_parent(runtime.world_mut(), group, root_b).unwrap();
        runtime.step(&mut schedule).unwrap();
        assert_eq!(
            runtime.world().get::<GlobalTransform>(clean_sibling).unwrap().translation(),
            Vec3::new(-20.0, 0.0, 7.0)
        );
        assert_eq!(
            runtime.world().get::<GlobalTransform>(group_child).unwrap().translation(),
            Vec3::new(-20.0, 5.0, 0.0)
        );
    }

    #[test]
    fn propagate_transforms_parallel_root_pass_updates_many_chunks() {
        let mut runtime = EngineRuntime::new(Some(4));
        let count = PARALLEL_TRANSFORM_CHUNK_SIZE * 3 + 137;
        let mut flat_entities = Vec::with_capacity(count);
        let mut hierarchy_children = Vec::with_capacity(128);

        {
            let world = runtime.world_mut();
            for i in 0..count {
                let e = spawn_spatial(world, Transform::from_xyz(i as f32, 0.0, 0.0));
                flat_entities.push(e);
            }
            for i in 0..128usize {
                let root = spawn_spatial(world, Transform::from_xyz(0.0, i as f32, 0.0));
                let child = spawn_spatial(world, Transform::from_xyz(1.0, 2.0, 3.0));
                set_parent(world, child, root).unwrap();
                hierarchy_children.push((root, child));
            }
        }

        let mut builder = runtime.schedule_builder("parallel_roots_test");
        builder.add_system(propagate_transforms_system);
        let mut schedule = builder.build().unwrap();

        // Mutate all flat roots and half of the hierarchy roots to exercise multi-chunk parallel writes.
        {
            let world = runtime.world_mut();
            for (i, &e) in flat_entities.iter().enumerate() {
                world.get_mut::<Transform>(e).unwrap().translation =
                    Vec3::new(i as f32 * 2.0, 1.0, -3.0);
            }
            for (i, &(root, _)) in hierarchy_children.iter().enumerate() {
                if i % 2 == 0 {
                    world.get_mut::<Transform>(root).unwrap().translation =
                        Vec3::new(10.0, i as f32, 0.0);
                }
            }
        }

        runtime.step(&mut schedule).unwrap();

        for (i, &e) in flat_entities.iter().enumerate() {
            let g = runtime.world().get::<GlobalTransform>(e).unwrap();
            assert_eq!(g.translation(), Vec3::new(i as f32 * 2.0, 1.0, -3.0));
        }
        for (i, &(_, child)) in hierarchy_children.iter().enumerate() {
            let expected_x = if i % 2 == 0 { 11.0 } else { 1.0 };
            let g = runtime.world().get::<GlobalTransform>(child).unwrap();
            assert_eq!(g.translation(), Vec3::new(expected_x, i as f32 + 2.0, 3.0));
        }
    }

    #[test]
    fn propagate_transforms_skips_untouched_static_archetypes_via_bucket_ticks() {
        let mut runtime = EngineRuntime::new(Some(4));

        // Static archetype: `(Transform, GlobalTransform, TransformCache, Name)`.
        let static_entity = {
            let world = runtime.world_mut();
            let e = spawn_spatial(world, Transform::from_xyz(1.0, 2.0, 3.0));
            world.add_component(e, Name::new("static_mesh")).unwrap();
            e
        };
        // Dynamic archetype: `(Transform, GlobalTransform, TransformCache, Camera)`.
        let cam_entity = {
            let world = runtime.world_mut();
            let e = spawn_spatial(world, Transform::from_xyz(0.0, 0.0, 5.0));
            world
                .add_component(
                    e,
                    Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0),
                )
                .unwrap();
            e
        };

        let static_combo = runtime
            .world()
            .entity_record(static_entity)
            .unwrap()
            .combo_id;
        let cam_combo = runtime.world().entity_record(cam_entity).unwrap().combo_id;
        assert_ne!(static_combo, cam_combo);

        let mut builder = runtime.schedule_builder("bucket_tick_skip_test");
        builder.add_system(propagate_transforms_system);
        let mut schedule = builder.build().unwrap();

        // Frame 1: settles `last_run_tick`.
        runtime.step(&mut schedule).unwrap();
        let static_global_tick_after_frame1 = runtime
            .world()
            .combo_change_tick::<GlobalTransform>(static_combo)
            .unwrap();

        // Frame 2: only mutate the camera entity (different archetype).
        runtime
            .world_mut()
            .get_mut::<Transform>(cam_entity)
            .unwrap()
            .translation = Vec3::new(1.0, 2.0, 9.0);
        runtime.step(&mut schedule).unwrap();

        // Camera updated, while static archetype was skipped before chunking—its
        // `GlobalTransform` bucket tick did NOT advance at all.
        assert_eq!(
            runtime
                .world()
                .get::<GlobalTransform>(cam_entity)
                .unwrap()
                .translation(),
            Vec3::new(1.0, 2.0, 9.0)
        );
        assert_eq!(
            runtime
                .world()
                .combo_change_tick::<GlobalTransform>(static_combo)
                .unwrap(),
            static_global_tick_after_frame1
        );

        // Explicitly invalidating `TransformCache` on static_entity triggers propagation on frame 3.
        *runtime
            .world_mut()
            .get_mut::<GlobalTransform>(static_entity)
            .unwrap() = GlobalTransform::IDENTITY;
        runtime
            .world_mut()
            .get_mut::<TransformCache>(static_entity)
            .unwrap()
            .invalidate();
        runtime.step(&mut schedule).unwrap();
        assert_eq!(
            runtime
                .world()
                .get::<GlobalTransform>(static_entity)
                .unwrap()
                .translation(),
            Vec3::new(1.0, 2.0, 3.0)
        );
    }

    #[test]
    fn transform_cache_stays_64_bytes_and_generation_tracks_propagation_updates() {
        assert_eq!(std::mem::size_of::<GlobalTransform>(), 64);
        assert_eq!(std::mem::size_of::<TransformCache>(), 64);

        let mut runtime = EngineRuntime::new(Some(2));
        let root = spawn_spatial(runtime.world_mut(), Transform::from_xyz(1.0, 0.0, 0.0));
        let child = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 2.0, 0.0));
        set_parent(runtime.world_mut(), child, root).unwrap();

        let mut builder = runtime.schedule_builder("gen_test");
        builder.add_system(propagate_transforms_system);
        let mut schedule = builder.build().unwrap();

        assert_eq!(
            runtime.world().get::<TransformCache>(root).unwrap().generation(),
            1
        );

        // First step: root is already fresh (from_root), child propagates under parent -> gen bumps.
        runtime.step(&mut schedule).unwrap();
        let root_gen_1 = runtime.world().get::<TransformCache>(root).unwrap().generation();
        let child_gen_1 = runtime.world().get::<TransformCache>(child).unwrap().generation();
        assert_eq!(root_gen_1, 1);
        assert_eq!(child_gen_1, 2);

        // Static step: neither root nor child generation changes.
        runtime.step(&mut schedule).unwrap();
        assert_eq!(
            runtime.world().get::<TransformCache>(root).unwrap().generation(),
            root_gen_1
        );
        assert_eq!(
            runtime.world().get::<TransformCache>(child).unwrap().generation(),
            child_gen_1
        );

        // Moving root bumps both root and child generations.
        runtime
            .world_mut()
            .get_mut::<Transform>(root)
            .unwrap()
            .translation
            .x = 5.0;
        runtime.step(&mut schedule).unwrap();
        assert_eq!(
            runtime.world().get::<TransformCache>(root).unwrap().generation(),
            root_gen_1 + 1
        );
        assert_eq!(
            runtime.world().get::<TransformCache>(child).unwrap().generation(),
            child_gen_1 + 1
        );
    }

    #[test]
    fn extract_scene_system_frustum_culls_aabbs_and_respects_overrides() {
        use replicant_gfx::{Aabb, BufferId, FrameDrawLists, MaterialId, SubmeshRange};

        let mut runtime = EngineRuntime::new(Some(2));
        let mut meshes = MeshRegistry::new();
        let unit_cube = meshes.register_external(
            BufferId::new(1, 1),
            None,
            vec![SubmeshRange::new(0, 36, 0)],
            Aabb::new(Vec3::splat(-0.5), Vec3::splat(0.5)),
            1,
        );
        runtime.world_mut().insert_resource(meshes);

        let mat_id = MaterialId::new(1, 1);

        // Main perspective camera at z = 5 looking toward -Z (near = 1, far = 20 -> visible z in [-15, 4]).
        let cam_entity = spawn_spatial(
            runtime.world_mut(),
            Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
        );
        runtime
            .world_mut()
            .add_component(
                cam_entity,
                Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 1.0, 20.0),
            )
            .unwrap();

        // 1. Inside frustum (origin).
        let inside = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(inside, MeshRenderer::new(unit_cube, mat_id))
            .unwrap();

        // 2. Behind camera -> culled.
        let behind = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 10.0));
        runtime
            .world_mut()
            .add_component(behind, MeshRenderer::new(unit_cube, mat_id))
            .unwrap();

        // 3. Far to the right -> culled.
        let far_right = spawn_spatial(runtime.world_mut(), Transform::from_xyz(25.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(far_right, MeshRenderer::new(unit_cube, mat_id))
            .unwrap();

        // 4. Outside frustum, but opt-out via `frustum_culled = false` -> kept.
        let opt_out = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, -50.0));
        runtime
            .world_mut()
            .add_component(
                opt_out,
                MeshRenderer::new(unit_cube, mat_id).with_frustum_culled(false),
            )
            .unwrap();

        // 5. Outside frustum, but Overlay-only phase -> bypasses 3D culling.
        let overlay = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 50.0));
        runtime
            .world_mut()
            .add_component(
                overlay,
                MeshRenderer::new(unit_cube, mat_id).with_phases(DrawPhaseMask::OVERLAY),
            )
            .unwrap();

        let mut builder = runtime.schedule_builder("frustum_cull_test");
        let clear = builder.add_system(clear_draw_lists_system);
        let propagate = builder.add_system(propagate_transforms_system);
        let extract = builder.add_system(extract_scene_system);
        builder
            .before(clear, extract)
            .before(propagate, extract);
        let mut schedule = builder.build().unwrap();
        // Extraction with MeshRegistry must remain off-main-thread.
        assert_eq!(schedule.main_thread_system_count(), 0);

        runtime.step(&mut schedule).unwrap();

        let stats = *runtime
            .world()
            .resource::<SceneExtractionStats>()
            .unwrap();
        assert_eq!(stats.active_views, 1);
        assert_eq!(stats.tested_renderers, 3); // inside, behind, far_right
        assert_eq!(stats.culled_renderers, 2); // behind, far_right
        assert_eq!(stats.submitted_instances, 3); // inside, opt_out, overlay

        let staging = runtime.world().resource::<FrameInstanceStaging>().unwrap();
        assert_eq!(staging.len(), 3);
        let draw_lists = runtime.world().resource::<FrameDrawLists>().unwrap();
        assert_eq!(draw_lists.list(ViewId(0), DrawPhase::Opaque).unwrap().len(), 2);
        assert_eq!(draw_lists.list(ViewId(0), DrawPhase::Overlay).unwrap().len(), 1);

        // Disabling camera frustum culling submits all 5 visible renderers.
        runtime
            .world_mut()
            .get_mut::<Camera>(cam_entity)
            .unwrap()
            .frustum_culling = false;
        runtime.step(&mut schedule).unwrap();

        let stats_uncull = *runtime
            .world()
            .resource::<SceneExtractionStats>()
            .unwrap();
        assert_eq!(stats_uncull.tested_renderers, 0);
        assert_eq!(stats_uncull.culled_renderers, 0);
        assert_eq!(stats_uncull.submitted_instances, 5);

        // Orthographic shadow view keeps casters behind its near plane, but culls out-of-X/Y/Far.
        runtime
            .world_mut()
            .get_mut::<Camera>(cam_entity)
            .unwrap()
            .active = false;
        let shadow_cam = spawn_spatial(
            runtime.world_mut(),
            Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
        );
        runtime
            .world_mut()
            .add_component(
                shadow_cam,
                Camera::orthographic(5.0, 1.0, 1.0, 20.0)
                    .with_view_id(ViewId(1))
                    .with_phases(DrawPhaseMask::SHADOW),
            )
            .unwrap();

        // Mark `behind` (z=10, behind near plane at z=4) and `far_right` (x=25) as shadow casters.
        runtime
            .world_mut()
            .get_mut::<MeshRenderer>(behind)
            .unwrap()
            .phases = DrawPhaseMask::SHADOW;
        runtime
            .world_mut()
            .get_mut::<MeshRenderer>(far_right)
            .unwrap()
            .phases = DrawPhaseMask::SHADOW;

        runtime.step(&mut schedule).unwrap();
        let shadow_stats = *runtime
            .world()
            .resource::<SceneExtractionStats>()
            .unwrap();
        assert_eq!(shadow_stats.active_views, 1);
        assert_eq!(shadow_stats.tested_renderers, 2);
        assert_eq!(shadow_stats.culled_renderers, 1); // far_right culled, behind kept
        assert_eq!(shadow_stats.submitted_instances, 1);
    }

    #[test]
    fn phase2_submesh_bounds_world_bounds_cache_and_obb_refinement() {
        use replicant_gfx::{Aabb, BufferId, MaterialId, SubmeshRange};

        let mut runtime = EngineRuntime::new(Some(2));
        let mut meshes = MeshRegistry::new();

        // Multi-submesh mesh: submesh 0 sits near origin; submesh 1 sits far off at x = 30.
        // Mesh-level bounds span [-0.5, 30.5], so without per-submesh bounds submesh 1 would
        // falsely appear inside the frustum.
        let sub0_bounds = Aabb::from_center_extents(Vec3::ZERO, Vec3::splat(0.5));
        let sub1_bounds = Aabb::from_center_extents(Vec3::new(30.0, 0.0, 0.0), Vec3::splat(0.5));
        let combined_bounds = Aabb::new(sub0_bounds.min, sub1_bounds.max);
        let multi_mesh = meshes.register_external(
            BufferId::new(1, 1),
            None,
            vec![
                SubmeshRange::new(0, 18, 0).with_bounds(sub0_bounds),
                SubmeshRange::new(18, 18, 0).with_bounds(sub1_bounds),
            ],
            combined_bounds,
            1,
        );

        // Elongated beam along local Z for OBB refinement testing.
        let beam_mesh = meshes.register_external(
            BufferId::new(2, 1),
            None,
            vec![SubmeshRange::new(0, 36, 0).with_bounds(Aabb::from_center_extents(
                Vec3::ZERO,
                Vec3::new(0.1, 0.1, 6.0),
            ))],
            Aabb::from_center_extents(Vec3::ZERO, Vec3::new(0.1, 0.1, 6.0)),
            1,
        );
        runtime.world_mut().insert_resource(meshes);

        let mat_id = MaterialId::new(1, 1);

        // Two active views: main perspective camera + orthographic shadow camera.
        let main_cam = spawn_spatial(
            runtime.world_mut(),
            Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
        );
        runtime
            .world_mut()
            .add_component(
                main_cam,
                Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 1.0, 20.0)
                    .with_view_id(ViewId(0))
                    .with_phases(DrawPhaseMask::OPAQUE),
            )
            .unwrap();

        let shadow_cam = spawn_spatial(
            runtime.world_mut(),
            Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
        );
        runtime
            .world_mut()
            .add_component(
                shadow_cam,
                Camera::orthographic(5.0, 1.0, 1.0, 20.0)
                    .with_view_id(ViewId(1))
                    .with_phases(DrawPhaseMask::SHADOW),
            )
            .unwrap();

        // Spawn submesh 0 (inside both views) and submesh 1 (outside both views) with WorldBounds.
        let e_sub0 = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(
                e_sub0,
                MeshRenderer::new(multi_mesh, mat_id)
                    .with_submesh(0)
                    .with_phases(DrawPhaseMask::OPAQUE | DrawPhaseMask::SHADOW),
            )
            .unwrap();
        runtime
            .world_mut()
            .add_component(e_sub0, WorldBounds::new())
            .unwrap();

        let e_sub1 = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(
                e_sub1,
                MeshRenderer::new(multi_mesh, mat_id)
                    .with_submesh(1)
                    .with_phases(DrawPhaseMask::OPAQUE | DrawPhaseMask::SHADOW),
            )
            .unwrap();
        runtime
            .world_mut()
            .add_component(e_sub1, WorldBounds::new())
            .unwrap();

        // Spawn rotated elongated beam parallel to perspective top plane (AABB straddles, OBB outside).
        let e_beam = spawn_spatial(
            runtime.world_mut(),
            Transform::from_xyz(0.0, 3.6, 0.0)
                .with_rotation(Quat::from_rotation_x(30.0_f32.to_radians())),
        );
        runtime
            .world_mut()
            .add_component(
                e_beam,
                MeshRenderer::new(beam_mesh, mat_id).with_phases(DrawPhaseMask::OPAQUE),
            )
            .unwrap();
        runtime
            .world_mut()
            .add_component(e_beam, WorldBounds::new())
            .unwrap();

        let mut builder = runtime.schedule_builder("phase2_cull_test");
        let clear = builder.add_system(clear_draw_lists_system);
        let propagate = builder.add_system(propagate_transforms_system);
        let bounds = builder.add_system(update_world_bounds_system);
        let extract = builder.add_system(extract_scene_system);
        builder
            .before(clear, extract)
            .before(propagate, bounds)
            .before(bounds, extract);
        let mut schedule = builder.build().unwrap();
        assert_eq!(schedule.main_thread_system_count(), 0);

        runtime.step(&mut schedule).unwrap();

        let stats = *runtime
            .world()
            .resource::<SceneExtractionStats>()
            .unwrap();
        assert_eq!(stats.active_views, 2);
        // Main view tests: e_sub0, e_sub1, e_beam (3). Shadow view tests: e_sub0, e_sub1 (2). Total = 5.
        assert_eq!(stats.tested_renderers, 5);
        // All 5 tests reuse cached WorldBounds populated by update_world_bounds_system.
        assert_eq!(stats.cached_bounds_hits, 5);
        // Culled: e_sub1 in main + e_sub1 in shadow + e_beam via OBB in main = 3.
        assert_eq!(stats.culled_renderers, 3);
        assert_eq!(stats.obb_culled_renderers, 1);
        // Submitted: e_sub0 in main + e_sub0 in shadow = 2.
        assert_eq!(stats.submitted_instances, 2);

        // Moving e_sub0 far away must invalidate/update its WorldBounds cache on the next step.
        runtime
            .world_mut()
            .get_mut::<Transform>(e_sub0)
            .unwrap()
            .translation = Vec3::new(0.0, 0.0, -50.0);
        runtime.step(&mut schedule).unwrap();

        let stats_moved = *runtime
            .world()
            .resource::<SceneExtractionStats>()
            .unwrap();
        assert_eq!(stats_moved.cached_bounds_hits, 5);
        assert_eq!(stats_moved.culled_renderers, 5);
        assert_eq!(stats_moved.submitted_instances, 0);
    }

    #[test]
    fn world_bounds_dirty_tracking_skips_static_archetypes_and_handles_all_invalidation_paths() {
        use replicant_gfx::{Aabb, BufferId, MaterialId, SubmeshRange, VertexStreamBinding};

        // Layout guarantees: WorldBounds shrunk from 112B -> 48B; TransformCache & GlobalTransform stay 64B.
        assert_eq!(std::mem::size_of::<WorldBounds>(), 48);
        assert_eq!(std::mem::size_of::<GlobalTransform>(), 64);
        assert_eq!(std::mem::size_of::<TransformCache>(), 64);

        let mut runtime = EngineRuntime::new(Some(2));
        let mut meshes = MeshRegistry::new();
        let cube = meshes.register_external(
            BufferId::new(1, 1),
            None,
            vec![SubmeshRange::new(0, 36, 0).with_bounds(Aabb::from_center_extents(
                Vec3::ZERO,
                Vec3::splat(0.5),
            ))],
            Aabb::from_center_extents(Vec3::ZERO, Vec3::splat(0.5)),
            1,
        );
        runtime.world_mut().insert_resource(meshes);

        let mat_id = MaterialId::new(1, 1);

        let cam = spawn_spatial(
            runtime.world_mut(),
            Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
        );
        runtime
            .world_mut()
            .add_component(
                cam,
                Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 1.0, 20.0)
                    .with_view_id(ViewId(0)),
            )
            .unwrap();

        // Two entities sharing the same renderer archetype (both initially inside frustum).
        let e_static = spawn_spatial(runtime.world_mut(), Transform::from_xyz(-1.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(e_static, MeshRenderer::new(cube, mat_id))
            .unwrap();
        runtime
            .world_mut()
            .add_component(e_static, WorldBounds::new())
            .unwrap();

        let e_other = spawn_spatial(runtime.world_mut(), Transform::from_xyz(1.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(e_other, MeshRenderer::new(cube, mat_id))
            .unwrap();
        runtime
            .world_mut()
            .add_component(e_other, WorldBounds::new())
            .unwrap();

        // Entity with invalid submesh index in a separate archetype (has `Name`).
        let e_invalid = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(e_invalid, MeshRenderer::new(cube, mat_id).with_submesh(9))
            .unwrap();
        runtime
            .world_mut()
            .add_component(e_invalid, WorldBounds::new())
            .unwrap();
        runtime
            .world_mut()
            .add_component(e_invalid, Name::new("invalid_submesh"))
            .unwrap();

        let static_combo = runtime.world().entity_record(e_static).unwrap().combo_id;
        assert_eq!(
            static_combo,
            runtime.world().entity_record(e_other).unwrap().combo_id
        );

        let mut builder = runtime.schedule_builder("wb_dirty_tracking_test");
        let clear = builder.add_system(clear_draw_lists_system);
        let propagate = builder.add_system(propagate_transforms_system);
        let bounds = builder.add_system(update_world_bounds_system);
        let extract = builder.add_system(extract_scene_system);
        builder
            .before(clear, extract)
            .before(propagate, bounds)
            .before(bounds, extract);
        let mut schedule = builder.build().unwrap();

        // Frame 1: initial population.
        runtime.step(&mut schedule).unwrap();
        let wb_tick_after_frame1 = runtime
            .world()
            .combo_change_tick::<WorldBounds>(static_combo)
            .unwrap();
        assert!(!runtime.world().get::<WorldBounds>(e_invalid).unwrap().is_valid());
        let stats1 = *runtime.world().resource::<SceneExtractionStats>().unwrap();
        // e_static & e_other hit cached WorldBounds; e_invalid has invalid bounds -> emitted unculled.
        assert_eq!(stats1.cached_bounds_hits, 2);
        assert_eq!(stats1.submitted_instances, 3);

        // Frame 2: rotate per-frame instance stream binding (bumps global_epoch, NOT bounds_epoch)
        // and move the camera -> static renderer archetype must NOT be touched by update_world_bounds_system
        // and extract_scene_system must still hit cached bounds.
        runtime
            .world_mut()
            .resource_mut::<MeshRegistry>()
            .unwrap()
            .set_instance_stream(Some(VertexStreamBinding {
                slot: 1,
                buffer: BufferId::new(99, 1),
                offset: 0,
            }));
        runtime
            .world_mut()
            .get_mut::<Transform>(cam)
            .unwrap()
            .translation
            .y = 0.25;
        runtime.step(&mut schedule).unwrap();

        assert_eq!(
            runtime
                .world()
                .combo_change_tick::<WorldBounds>(static_combo)
                .unwrap(),
            wb_tick_after_frame1,
            "static WorldBounds archetype must be skipped in O(1) without bumping its change tick"
        );
        let stats2 = *runtime.world().resource::<SceneExtractionStats>().unwrap();
        assert_eq!(stats2.cached_bounds_hits, 2);
        assert_eq!(stats2.submitted_instances, 3);

        // Frame 3: direct GlobalTransform mutation bypassing propagate_transforms_system BEFORE
        // update_world_bounds_system must still refresh WorldBounds (gt_tick > tc_tick fallback).
        *runtime
            .world_mut()
            .get_mut::<GlobalTransform>(e_other)
            .unwrap() = GlobalTransform::from_mat4(Mat4::from_translation(Vec3::new(0.0, 0.0, -80.0)));
        runtime.step(&mut schedule).unwrap();
        let stats3 = *runtime.world().resource::<SceneExtractionStats>().unwrap();
        assert_eq!(stats3.cached_bounds_hits, 2);
        assert_eq!(stats3.culled_renderers, 1);
        assert_eq!(stats3.submitted_instances, 2);

        // Frame 4: run ONLY extract_scene_system after mutating GlobalTransform directly (no
        // update_world_bounds_system in between) -> bounds_synced must be false, falling back
        // cleanly without trusting stale WorldBounds.
        let mut extract_only_builder = runtime.schedule_builder("extract_only");
        let clear2 = extract_only_builder.add_system(clear_draw_lists_system);
        let extract2 = extract_only_builder.add_system(extract_scene_system);
        extract_only_builder.before(clear2, extract2);
        let mut extract_only = extract_only_builder.build().unwrap();

        // First move camera only -> renderer archetype is still synced!
        *runtime.world_mut().get_mut::<GlobalTransform>(cam).unwrap() =
            GlobalTransform::from_transform(
                &Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
            );
        runtime.step(&mut extract_only).unwrap();
        let stats_cam_only = *runtime.world().resource::<SceneExtractionStats>().unwrap();
        assert_eq!(
            stats_cam_only.cached_bounds_hits, 2,
            "camera movement must not invalidate renderer archetype bounds_synced"
        );

        // Now mutate e_static's GlobalTransform directly without running update_world_bounds_system.
        *runtime
            .world_mut()
            .get_mut::<GlobalTransform>(e_static)
            .unwrap() = GlobalTransform::from_mat4(Mat4::from_translation(Vec3::new(0.0, 0.0, -90.0)));
        runtime.step(&mut extract_only).unwrap();
        let stats4 = *runtime.world().resource::<SceneExtractionStats>().unwrap();
        assert_eq!(stats4.cached_bounds_hits, 0);
        assert_eq!(stats4.culled_renderers, 2);
        assert_eq!(stats4.submitted_instances, 1); // only e_invalid (unculled)
    }

    #[test]
    fn extract_scene_without_update_world_bounds_falls_back_without_stale_hits() {
        use replicant_gfx::{Aabb, BufferId, MaterialId, SubmeshRange};

        let mut runtime = EngineRuntime::new(Some(2));
        let mut meshes = MeshRegistry::new();
        let cube = meshes.register_external(
            BufferId::new(1, 1),
            None,
            vec![SubmeshRange::new(0, 36, 0).with_bounds(Aabb::from_center_extents(
                Vec3::ZERO,
                Vec3::splat(0.5),
            ))],
            Aabb::from_center_extents(Vec3::ZERO, Vec3::splat(0.5)),
            1,
        );
        runtime.world_mut().insert_resource(meshes);

        let cam = spawn_spatial(
            runtime.world_mut(),
            Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
        );
        runtime
            .world_mut()
            .add_component(
                cam,
                Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 1.0, 20.0)
                    .with_view_id(ViewId(0)),
            )
            .unwrap();

        let e = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(e, MeshRenderer::new(cube, MaterialId::new(1, 1)))
            .unwrap();
        runtime
            .world_mut()
            .add_component(e, WorldBounds::new())
            .unwrap();

        // Schedule omits `update_world_bounds_system`.
        let mut builder = runtime.schedule_builder("no_bounds_system");
        let clear = builder.add_system(clear_draw_lists_system);
        let propagate = builder.add_system(propagate_transforms_system);
        let extract = builder.add_system(extract_scene_system);
        builder.before(clear, extract).before(propagate, extract);
        let mut schedule = builder.build().unwrap();

        runtime.step(&mut schedule).unwrap();
        let stats = *runtime.world().resource::<SceneExtractionStats>().unwrap();
        assert_eq!(stats.cached_bounds_hits, 0);
        assert_eq!(stats.submitted_instances, 1);
    }

    #[test]
    fn phase3_parallel_simd_extraction_matches_serial_identically_on_10k_entities() {
        use replicant_gfx::{Aabb, BufferId, FrameDrawLists, MaterialId, SubmeshRange};

        fn run_scene(threads: usize, count: usize) -> (
            SceneExtractionStats,
            Vec<replicant_gfx::InstanceData>,
            Vec<replicant_gfx::DrawEntry>,
            Vec<replicant_gfx::DrawEntry>,
            Vec<replicant_gfx::DrawEntry>,
        ) {
            let mut runtime = EngineRuntime::new(Some(threads));
            let mut meshes = MeshRegistry::new();
            let cube = meshes.register_external(
                BufferId::new(1, 1),
                None,
                vec![SubmeshRange::new(0, 36, 0).with_bounds(Aabb::from_center_extents(
                    Vec3::ZERO,
                    Vec3::splat(0.5),
                ))],
                Aabb::from_center_extents(Vec3::ZERO, Vec3::splat(0.5)),
                1,
            );
            let beam = meshes.register_external(
                BufferId::new(2, 1),
                None,
                vec![SubmeshRange::new(0, 36, 0).with_bounds(Aabb::from_center_extents(
                    Vec3::ZERO,
                    Vec3::new(0.1, 0.1, 6.0),
                ))],
                Aabb::from_center_extents(Vec3::ZERO, Vec3::new(0.1, 0.1, 6.0)),
                1,
            );
            runtime.world_mut().insert_resource(meshes);

            let mat_id = MaterialId::new(1, 1);

            // Active main perspective camera + orthographic shadow camera.
            let main_cam = spawn_spatial(
                runtime.world_mut(),
                Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
            );
            runtime
                .world_mut()
                .add_component(
                    main_cam,
                    Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 1.0, 20.0)
                        .with_view_id(ViewId(0))
                        .with_phases(DrawPhaseMask::OPAQUE | DrawPhaseMask::OVERLAY),
                )
                .unwrap();

            let shadow_cam = spawn_spatial(
                runtime.world_mut(),
                Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
            );
            runtime
                .world_mut()
                .add_component(
                    shadow_cam,
                    Camera::orthographic(5.0, 1.0, 1.0, 20.0)
                        .with_view_id(ViewId(1))
                        .with_phases(DrawPhaseMask::SHADOW),
                )
                .unwrap();

            // Spawn `count` entities mixing inside, outside, OBB-culled, opt-out, and overlay.
            for i in 0..count {
                let (tf, mr) = match i % 5 {
                    0 => (
                        Transform::from_xyz(((i % 7) as f32 - 3.0) * 0.5, 0.0, -((i % 10) as f32)),
                        MeshRenderer::new(cube, mat_id)
                            .with_phases(DrawPhaseMask::OPAQUE | DrawPhaseMask::SHADOW),
                    ),
                    1 => (
                        Transform::from_xyz(40.0 + (i as f32) * 0.01, 0.0, 0.0),
                        MeshRenderer::new(cube, mat_id)
                            .with_phases(DrawPhaseMask::OPAQUE | DrawPhaseMask::SHADOW),
                    ),
                    2 => (
                        Transform::from_xyz(0.0, 3.6, 0.0)
                            .with_rotation(Quat::from_rotation_x(30.0_f32.to_radians())),
                        MeshRenderer::new(beam, mat_id).with_phases(DrawPhaseMask::OPAQUE),
                    ),
                    3 => (
                        Transform::from_xyz(0.0, 0.0, -80.0),
                        MeshRenderer::new(cube, mat_id)
                            .with_phases(DrawPhaseMask::OPAQUE)
                            .with_frustum_culled(false),
                    ),
                    _ => (
                        Transform::from_xyz(0.0, 0.0, 50.0),
                        MeshRenderer::new(cube, mat_id).with_phases(DrawPhaseMask::OVERLAY),
                    ),
                };
                let e = spawn_spatial(runtime.world_mut(), tf);
                runtime.world_mut().add_component(e, mr).unwrap();
                runtime
                    .world_mut()
                    .add_component(e, WorldBounds::new())
                    .unwrap();
            }

            let mut builder = runtime.schedule_builder("phase3_scale_test");
            let clear = builder.add_system(clear_draw_lists_system);
            let propagate = builder.add_system(propagate_transforms_system);
            let bounds = builder.add_system(update_world_bounds_system);
            let extract = builder.add_system(extract_scene_system);
            builder
                .before(clear, extract)
                .before(propagate, bounds)
                .before(bounds, extract);
            let mut schedule = builder.build().unwrap();
            assert_eq!(schedule.main_thread_system_count(), 0);

            runtime.step(&mut schedule).unwrap();

            let stats = *runtime.world().resource::<SceneExtractionStats>().unwrap();
            let instances = runtime
                .world()
                .resource::<FrameInstanceStaging>()
                .unwrap()
                .as_slice()
                .to_vec();
            let draw_lists = runtime.world().resource::<FrameDrawLists>().unwrap();
            let main_opaque = draw_lists
                .list(ViewId(0), DrawPhase::Opaque)
                .map(|l| l.entries().to_vec())
                .unwrap_or_default();
            let main_overlay = draw_lists
                .list(ViewId(0), DrawPhase::Overlay)
                .map(|l| l.entries().to_vec())
                .unwrap_or_default();
            let shadow = draw_lists
                .list(ViewId(1), DrawPhase::Shadow)
                .map(|l| l.entries().to_vec())
                .unwrap_or_default();

            (stats, instances, main_opaque, main_overlay, shadow)
        }

        let (serial_stats, serial_inst, serial_opaque, serial_overlay, serial_shadow) =
            run_scene(1, 10_000);
        let (par_stats, par_inst, par_opaque, par_overlay, par_shadow) = run_scene(4, 10_000);

        // Exact bit-for-bit deterministic parity between serial and 4-thread parallel extraction.
        assert_eq!(serial_stats, par_stats);
        assert_eq!(serial_inst, par_inst);
        assert_eq!(serial_opaque, par_opaque);
        assert_eq!(serial_overlay, par_overlay);
        assert_eq!(serial_shadow, par_shadow);

        // Sanity-check expected counts on 10,000 entities (2,000 per bucket):
        // Main view: 2,000 inside + 2,000 opt-out opaque + 2,000 overlay = 6,000;
        //            2,000 far-right AABB-culled + 2,000 beams OBB-culled = 4,000 culled.
        // Shadow view: 2,000 inside + 2,000 far-right AABB-culled.
        assert_eq!(par_stats.active_views, 2);
        assert_eq!(par_stats.obb_culled_renderers, 2_000);
        assert_eq!(par_stats.culled_renderers, 6_000);
        assert_eq!(par_stats.submitted_instances, 8_000);
        assert_eq!(par_stats.cached_bounds_hits, 10_000);
        assert_eq!(par_opaque.len(), 4_000);
        assert_eq!(par_overlay.len(), 2_000);
        assert_eq!(par_shadow.len(), 2_000);
    }

    #[test]
    fn headless_ecs_scene_extracts_compiles_and_renders_offscreen() {
        let config = GraphicsConfig {
            application_name: "replicant_scene_e2e_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        };
        let Ok(mut engine) = GraphicsEngine::new(config) else {
            return;
        };

        let mut shaders = ShaderLibrary::new();
        let mut pipelines = PipelineRegistry::new();
        let mut layouts = VertexLayoutRegistry::new();
        let mut materials = MaterialRegistry::new();
        let mut meshes = MeshRegistry::new();

        let program = pipelines.register_builtin_mesh_unlit_program(&mut shaders);
        let layout_hash = layouts.register_instanced_mesh_default();
        let targets = PhaseTargetTable::for_viewport(
            TextureFormat::Rgba8Unorm,
            Some(TextureFormat::Depth32Float),
        );

        let mat_id = materials.create_material(
            MaterialDesc::new(program)
                .with_label("scene_cube_mat")
                .with_phases(DrawPhaseMask::OPAQUE)
                .with_material_push_constants(MaterialPushConstants::default()),
        );
        materials
            .prepare_material_for_layout(
                mat_id,
                layout_hash,
                &mut engine,
                &mut pipelines,
                &mut shaders,
                &layouts,
                &targets,
            )
            .expect("prepare material");

        let cube_id = meshes
            .upload_mesh(&mut engine, &primitives::unit_cube(), layout_hash)
            .expect("upload cube");
        let inst_pool =
            FrameInstanceBufferPool::new(&mut engine, 1, 16, Some("scene_test_instances"))
                .expect("create instance pool");

        let mut runtime = EngineRuntime::new(Some(2));
        runtime.attach_headless(engine);
        runtime.world_mut().insert_resource(meshes);
        runtime.world_mut().insert_resource(materials);
        runtime.world_mut().insert_resource(inst_pool);

        // Spawn camera entity.
        let cam_entity = spawn_spatial(
            runtime.world_mut(),
            Transform::from_xyz(0.0, 1.5, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
        );
        runtime
            .world_mut()
            .add_component(
                cam_entity,
                Camera::perspective(60.0_f32.to_radians(), 1.0, 0.1, 100.0),
            )
            .unwrap();

        // Spawn two visible cubes (one parented under a root) and one hidden cube.
        let root_e = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 0.0));
        for (x, visible) in [(-1.0, true), (1.0, true), (3.0, false)] {
            let e = spawn_spatial(runtime.world_mut(), Transform::from_xyz(x, 0.0, 0.0));
            set_parent(runtime.world_mut(), e, root_e).unwrap();
            runtime
                .world_mut()
                .add_component(e, MeshRenderer::new(cube_id, mat_id).with_visible(visible))
                .unwrap();
        }

        let mut builder = runtime.schedule_builder("scene_e2e_frame");
        let clear = builder.add_system(clear_draw_lists_system);
        let propagate = builder.add_system(propagate_transforms_system);
        let extract = builder.add_system(extract_scene_system);
        let upload = builder.add_system(upload_frame_instances_system);
        let compile = builder.add_system(compile_scene_draw_lists_system);

        builder
            .before(clear, extract)
            .before(propagate, extract)
            .before(extract, upload)
            .before(upload, compile);

        let mut schedule = builder.build().unwrap();
        runtime.step(&mut schedule).unwrap();

        let staging = runtime.world().resource::<FrameInstanceStaging>().unwrap();
        assert_eq!(staging.len(), 2);

        let compiled = runtime
            .world()
            .resource::<CompiledFrameDrawLists>()
            .unwrap();
        let opaque = compiled.get(ViewId(0), DrawPhase::Opaque).unwrap();
        assert_eq!(opaque.stats().input_draws, 2);
        // Contiguous instances sharing identical cube mesh + material merge into 1 instanced draw!
        assert_eq!(opaque.stats().emitted_draws, 1);

        // Execute offscreen render pass using the compiled draw list.
        let draw_cfg = ViewportDrawConfig {
            view: ViewId(0),
            clear_color: [0.05, 0.05, 0.08, 1.0],
            phases: &[DrawPhase::Opaque],
            depth_format: Some(TextureFormat::Depth32Float),
        };
        let compiled_ref = compiled.get(ViewId(0), DrawPhase::Opaque).unwrap();
        assert_eq!(compiled_ref.len(), 1);
        drop(compiled_ref);

        let mut engine = runtime
            .world_mut()
            .remove_non_send_resource::<GraphicsEngine>()
            .unwrap();
        {
            let compiled = runtime
                .world()
                .resource::<CompiledFrameDrawLists>()
                .unwrap();
            engine
                .execute_frame(|graph| {
                    let color = graph.create_color_target(
                        "scene_offscreen",
                        256,
                        256,
                        TextureFormat::Rgba8Unorm,
                    );
                    record_viewport_draw_lists_pass(graph, color, (256, 256), compiled, &draw_cfg);
                })
                .expect("execute scene render pass");
        }

        let mut meshes = runtime.world_mut().remove_resource::<MeshRegistry>().unwrap();
        let inst_pool = runtime
            .world_mut()
            .remove_resource::<FrameInstanceBufferPool>()
            .unwrap();
        meshes.retire_all(&mut engine).unwrap();
        inst_pool.retire(&mut engine).unwrap();
        pipelines.invalidate_all(&mut engine).unwrap();
        shaders.retire_all(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn headless_gltf_load_spawn_propagate_and_render_pbr_offscreen() {
        use std::sync::Arc;

        use replicant_gfx::{
            FrameSceneLightingPool, SceneLightingUniforms, TextureRegistry,
        };
        use replicant_gltf::{
            GltfLoadState, GltfLoader, GltfUploadContext, poll_gltf_io_system,
            upload_gltf_assets_system,
        };
        use replicant_io::{IoPriority, MemoryBackend, StorageDomain, VfsPath};

        use crate::runtime::poll_io_completions_system;

        let config = GraphicsConfig {
            application_name: "replicant_gltf_scene_e2e_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        };
        let Ok(mut engine) = GraphicsEngine::new(config) else {
            return;
        };

        // Build a minimal valid GLB with 2 nodes (parent translated + child mesh with 2 primitives).
        let positions: [[f32; 3]; 3] = [
            [0.0, 0.5, 0.0],
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
        ];
        let indices: [u16; 3] = [0, 1, 2];
        let mut bin = Vec::new();
        for p in positions {
            for f in p {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        for idx in indices {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }

        let json = format!(
            r#"{{
                "asset": {{ "version": "2.0" }},
                "scene": 0,
                "scenes": [{{ "name": "demo_scene", "nodes": [0] }}],
                "nodes": [
                    {{ "name": "parent", "translation": [0.0, 0.2, 0.0], "children": [1] }},
                    {{ "name": "child_mesh", "translation": [0.0, -0.2, 0.0], "mesh": 0 }}
                ],
                "materials": [
                    {{ "name": "gold", "pbrMetallicRoughness": {{ "baseColorFactor": [0.9, 0.7, 0.2, 1.0], "metallicFactor": 0.9, "roughnessFactor": 0.25 }} }},
                    {{ "name": "matte", "pbrMetallicRoughness": {{ "baseColorFactor": [0.2, 0.6, 0.8, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.8 }} }}
                ],
                "meshes": [{{
                    "name": "dual_tri",
                    "primitives": [
                        {{ "attributes": {{ "POSITION": 0 }}, "indices": 1, "material": 0 }},
                        {{ "attributes": {{ "POSITION": 0 }}, "indices": 1, "material": 1 }}
                    ]
                }}],
                "accessors": [
                    {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [-0.5, -0.5, 0.0], "max": [0.5, 0.5, 0.0] }},
                    {{ "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }}
                ],
                "bufferViews": [
                    {{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }},
                    {{ "buffer": 0, "byteOffset": 36, "byteLength": 6 }}
                ],
                "buffers": [{{ "byteLength": {} }}]
            }}"#,
            bin.len()
        );
        let mut json_bytes = json.into_bytes();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);

        let mut lighting_pool =
            FrameSceneLightingPool::new(&mut engine, Some("gltf_e2e_lighting")).unwrap();
        let scene_buf = lighting_pool
            .upload_next(&mut engine, &SceneLightingUniforms::default())
            .unwrap();
        let mut upload_ctx = GltfUploadContext::for_viewport(
            TextureFormat::Rgba8Unorm,
            Some(TextureFormat::Depth32Float),
        );
        upload_ctx.config.scene_lighting_buffer = scene_buf;

        let inst_pool =
            FrameInstanceBufferPool::new(&mut engine, 1, 16, Some("gltf_e2e_instances")).unwrap();

        let mut runtime = EngineRuntime::new(Some(2));
        runtime.attach_headless(engine);
        runtime.file_system().mount(
            StorageDomain::Assets,
            0,
            Arc::new(
                MemoryBackend::new_read_only()
                    .with_file("scenes/dual.glb", glb)
                    .unwrap(),
            ),
        );
        let mut loader = GltfLoader::new_inline();
        let asset_id = loader.load(
            runtime.file_system(),
            StorageDomain::Assets,
            VfsPath::new("scenes/dual.glb").unwrap(),
            IoPriority::Critical,
        );
        runtime.world_mut().insert_resource(loader);
        runtime.world_mut().insert_resource(upload_ctx);
        runtime.world_mut().insert_resource(MeshRegistry::new());
        runtime.world_mut().insert_resource(MaterialRegistry::new());
        runtime.world_mut().insert_resource(TextureRegistry::new());
        runtime.world_mut().insert_resource(inst_pool);

        // Frame 1: poll I/O -> decode -> upload glTF GPU assets.
        let mut load_builder = runtime.schedule_builder("gltf_load_frame");
        let poll_io = load_builder.add_system(poll_io_completions_system);
        let poll_gltf = load_builder.add_system(poll_gltf_io_system);
        let upload_gltf = load_builder.add_system(upload_gltf_assets_system);
        load_builder
            .before(poll_io, poll_gltf)
            .before(poll_gltf, upload_gltf);
        let mut load_schedule = load_builder.build().unwrap();
        runtime.step(&mut load_schedule).unwrap();

        let loaded_clone = {
            let loader = runtime.world().resource::<GltfLoader>().unwrap();
            assert_eq!(loader.state(asset_id), Some(GltfLoadState::Loaded));
            loader.get(asset_id).unwrap().clone()
        };

        // Spawn camera + glTF scene hierarchy.
        let cam_entity = spawn_spatial(
            runtime.world_mut(),
            Transform::from_xyz(0.0, 0.0, 3.0).looking_at(Vec3::ZERO, Vec3::Y),
        );
        runtime
            .world_mut()
            .add_component(
                cam_entity,
                Camera::perspective(60.0_f32.to_radians(), 1.0, 0.1, 100.0),
            )
            .unwrap();

        let spawned = spawn_gltf_scene(
            runtime.world_mut(),
            &loaded_clone,
            &SpawnGltfOptions::default(),
        )
        .expect("spawn glTF scene");
        assert_eq!(spawned.node_entities.len(), 2);
        // Root + 2 nodes + 2 multi-primitive child entities = 5 entities.
        assert_eq!(spawned.all_entities.len(), 5);

        // Frame 2: propagate transforms -> extract -> upload instances -> compile draw lists.
        let mut render_builder = runtime.schedule_builder("gltf_render_frame");
        let clear = render_builder.add_system(clear_draw_lists_system);
        let propagate = render_builder.add_system(propagate_transforms_system);
        let extract = render_builder.add_system(extract_scene_system);
        let upload_inst = render_builder.add_system(upload_frame_instances_system);
        let compile = render_builder.add_system(compile_scene_draw_lists_system);
        render_builder
            .before(clear, extract)
            .before(propagate, extract)
            .before(extract, upload_inst)
            .before(upload_inst, compile);
        let mut render_schedule = render_builder.build().unwrap();
        runtime.step(&mut render_schedule).unwrap();

        // Child mesh world position should be (0, 0.2, 0) + (0, -0.2, 0) = (0, 0, 0).
        let child_entity = spawned.node_entities[&1];
        let child_global = runtime
            .world()
            .get::<GlobalTransform>(child_entity)
            .unwrap();
        assert!(child_global.translation().length() < 1e-4);

        let compiled_len = runtime
            .world()
            .resource::<CompiledFrameDrawLists>()
            .unwrap()
            .get(ViewId(0), DrawPhase::Opaque)
            .unwrap()
            .len();
        assert_eq!(compiled_len, 2);

        // Render offscreen via RenderGraph.
        let mut engine = runtime
            .world_mut()
            .remove_non_send_resource::<GraphicsEngine>()
            .unwrap();
        let draw_cfg = ViewportDrawConfig {
            view: ViewId(0),
            clear_color: [0.05, 0.05, 0.08, 1.0],
            phases: &[DrawPhase::Opaque],
            depth_format: Some(TextureFormat::Depth32Float),
        };
        {
            let compiled = runtime
                .world()
                .resource::<CompiledFrameDrawLists>()
                .unwrap();
            engine
                .execute_frame(|graph| {
                    let color = graph.create_color_target(
                        "gltf_e2e_offscreen",
                        128,
                        128,
                        TextureFormat::Rgba8Unorm,
                    );
                    record_viewport_draw_lists_pass(graph, color, (128, 128), compiled, &draw_cfg);
                })
                .expect("execute glTF PBR offscreen render pass");
        }

        // Teardown.
        let mut loader = runtime.world_mut().remove_resource::<GltfLoader>().unwrap();
        let mut meshes = runtime.world_mut().remove_resource::<MeshRegistry>().unwrap();
        let mut materials = runtime
            .world_mut()
            .remove_resource::<MaterialRegistry>()
            .unwrap();
        let mut textures = runtime
            .world_mut()
            .remove_resource::<TextureRegistry>()
            .unwrap();
        let mut upload_ctx = runtime
            .world_mut()
            .remove_resource::<GltfUploadContext>()
            .unwrap();
        let inst_pool = runtime
            .world_mut()
            .remove_resource::<FrameInstanceBufferPool>()
            .unwrap();

        loader
            .retire_all(&mut engine, &mut meshes, &mut materials, &mut textures)
            .unwrap();
        upload_ctx.retire_all(&mut engine).unwrap();
        inst_pool.retire(&mut engine).unwrap();
        lighting_pool.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn extract_lighting_system_culls_punctual_lights_and_prioritizes_shadow_sun() {
        let mut runtime = EngineRuntime::new(Some(2));
        {
            let world = runtime.world_mut();
            let env = world.resource_mut::<SceneEnvironment>().unwrap();
            env.exposure = 1.5;
            env.ambient_sky_color = [0.4, 0.5, 0.6];
            env.ambient_ground_color = [0.1, 0.1, 0.1];
            env.ambient_intensity = 0.5;
        }

        // Camera at z = 5 looking toward -Z (near = 1, far = 20).
        let cam_entity = spawn_spatial(
            runtime.world_mut(),
            Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
        );
        runtime
            .world_mut()
            .add_component(
                cam_entity,
                Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 1.0, 20.0),
            )
            .unwrap();

        // Non-shadow directional light + shadow-casting directional light (shadow caster wins).
        let fill_sun = spawn_spatial(
            runtime.world_mut(),
            Transform::IDENTITY.looking_at(Vec3::new(0.0, -1.0, 0.0), Vec3::Z),
        );
        runtime
            .world_mut()
            .add_component(
                fill_sun,
                DirectionalLight::new([0.2, 0.3, 0.4], 1.0).with_shadows(false),
            )
            .unwrap();

        let main_sun = spawn_spatial(
            runtime.world_mut(),
            Transform::IDENTITY.looking_at(Vec3::new(0.0, -1.0, -1.0), Vec3::Y),
        );
        runtime
            .world_mut()
            .add_component(
                main_sun,
                DirectionalLight::new([1.0, 0.9, 0.8], 4.0).with_shadows(true),
            )
            .unwrap();

        // Point light inside frustum.
        let pt_in = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 1.0, -2.0));
        runtime
            .world_mut()
            .add_component(pt_in, PointLight::new([1.0, 0.2, 0.1], 12.0, 8.0))
            .unwrap();

        // Point light far outside frustum -> culled.
        let pt_out = spawn_spatial(runtime.world_mut(), Transform::from_xyz(50.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(pt_out, PointLight::new([0.1, 1.0, 0.2], 12.0, 5.0))
            .unwrap();

        // Disabled point light -> skipped.
        let pt_off = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(
                pt_off,
                PointLight::new([1.0, 1.0, 1.0], 10.0, 10.0).with_enabled(false),
            )
            .unwrap();

        // Spot light inside frustum.
        let spot_in = spawn_spatial(
            runtime.world_mut(),
            Transform::from_xyz(1.0, 2.0, 0.0).looking_at(Vec3::ZERO, Vec3::Y),
        );
        runtime
            .world_mut()
            .add_component(
                spot_in,
                SpotLight::new([0.2, 0.5, 1.0], 20.0, 12.0, 0.2, 0.5),
            )
            .unwrap();

        let mut builder = runtime.schedule_builder("lighting_extract_test");
        let propagate = builder.add_system(propagate_transforms_system);
        let extract_lights = builder.add_system(extract_lighting_system);
        builder.before(propagate, extract_lights);
        let mut schedule = builder.build().unwrap();
        // Lighting extraction must remain 100% worker-eligible (0 main-thread systems).
        assert_eq!(schedule.main_thread_system_count(), 0);

        runtime.step(&mut schedule).unwrap();

        let stats = *runtime
            .world()
            .resource::<LightingExtractionStats>()
            .unwrap();
        assert_eq!(stats.directional_lights, 2);
        assert_eq!(stats.punctual_tested, 3);
        assert_eq!(stats.punctual_culled, 1);
        assert_eq!(stats.punctual_submitted, 2);

        let staging = runtime.world().resource::<FrameLightingStaging>().unwrap();
        assert_eq!(staging.punctual_lights().len(), 2);
        assert!((staging.header.sun_direction_intensity[3] - 4.0).abs() < 1e-5);
        assert!((staging.header.camera_position_exposure[3] - 1.5).abs() < 1e-5);
        // Main sun shines toward (0, -1, -1), so vector *toward* sun is normalized (0, +1, +1).
        let expected_to_sun = Vec3::new(0.0, 1.0, 1.0).normalize();
        let actual_to_sun = Vec3::new(
            staging.header.sun_direction_intensity[0],
            staging.header.sun_direction_intensity[1],
            staging.header.sun_direction_intensity[2],
        );
        assert!((actual_to_sun - expected_to_sun).length() < 1e-4);
    }

    #[test]
    fn headless_ecs_multi_light_and_gltf_punctual_render_offscreen() {
        use std::sync::Arc;

        use replicant_gfx::{
            FrameSceneLightingPool, PbrMaterialPushConstants, TextureRegistry,
        };
        use replicant_gltf::{
            GltfLoader, GltfUploadContext, poll_gltf_io_system, upload_gltf_assets_system,
        };
        use replicant_io::{IoPriority, MemoryBackend, StorageDomain, VfsPath};

        let config = GraphicsConfig {
            application_name: "replicant_multi_light_pbr_test".to_string(),
            enable_validation: true,
            ..GraphicsConfig::default()
        };
        let Ok(mut engine) = GraphicsEngine::new(config) else {
            return;
        };
        if engine.bindless_capacities().max_storage_buffers == 0 {
            return;
        }

        // Minimal glTF with KHR_lights_punctual (directional + point + spot).
        let gltf_json = br#"{
            "asset": { "version": "2.0" },
            "extensionsUsed": ["KHR_lights_punctual"],
            "extensions": {
                "KHR_lights_punctual": {
                    "lights": [
                        { "name": "key_sun", "type": "directional", "color": [1.0, 0.95, 0.9], "intensity": 2.5 },
                        { "name": "warm_lamp", "type": "point", "color": [1.0, 0.5, 0.2], "intensity": 15.0, "range": 12.0 },
                        { "name": "cool_spot", "type": "spot", "color": [0.2, 0.6, 1.0], "intensity": 25.0, "range": 18.0, "spot": { "innerConeAngle": 0.2, "outerConeAngle": 0.55 } }
                    ]
                }
            },
            "scene": 0,
            "scenes": [{ "name": "lit_scene", "nodes": [0, 1, 2] }],
            "nodes": [
                { "name": "sun_node", "extensions": { "KHR_lights_punctual": { "light": 0 } } },
                { "name": "lamp_node", "translation": [2.0, 1.5, 1.0], "extensions": { "KHR_lights_punctual": { "light": 1 } } },
                { "name": "spot_node", "translation": [-2.0, 2.0, 2.0], "extensions": { "KHR_lights_punctual": { "light": 2 } } }
            ]
        }"#;

        let lighting_pool =
            FrameSceneLightingPool::new(&mut engine, Some("multi_light_test")).unwrap();
        let initial_scene_buf = lighting_pool.current_bindless_index();

        let mut upload_ctx = GltfUploadContext::for_viewport(
            TextureFormat::Rgba8Unorm,
            Some(TextureFormat::Depth32Float),
        );
        upload_ctx.config = upload_ctx
            .config
            .with_scene_lighting_buffer(initial_scene_buf);

        let mut meshes = MeshRegistry::new();
        let mut materials = MaterialRegistry::new();
        let textures = TextureRegistry::new();

        let layout_hash = upload_ctx.config.vertex_layout_hash;
        let cube_id = meshes
            .upload_mesh(&mut engine, &primitives::unit_cube(), layout_hash)
            .expect("upload cube");
        let pbr_mat = materials.create_material(
            MaterialDesc::new(upload_ctx.config.pbr_program)
                .with_label("multi_light_pbr_mat")
                .with_phases(DrawPhaseMask::OPAQUE)
                .with_pbr_push_constants(
                    PbrMaterialPushConstants::from_base_color([0.85, 0.85, 0.9, 1.0])
                        .with_metallic_roughness(0.3, 0.4)
                        .with_scene_buffer(initial_scene_buf),
                ),
        );
        materials
            .prepare_material_for_layout(
                pbr_mat,
                layout_hash,
                &mut engine,
                &mut upload_ctx.pipelines,
                &mut upload_ctx.shaders,
                &upload_ctx.layouts,
                &upload_ctx.config.targets,
            )
            .expect("prepare PBR material");

        let inst_pool =
            FrameInstanceBufferPool::new(&mut engine, 1, 16, Some("multi_light_inst")).unwrap();

        let mut runtime = EngineRuntime::new(Some(2));
        runtime.file_system().mount(
            StorageDomain::Assets,
            0,
            Arc::new(
                MemoryBackend::new_read_only()
                    .with_file("lights.gltf", gltf_json.to_vec())
                    .unwrap(),
            ),
        );
        let mut loader = GltfLoader::new_inline();
        let asset_id = loader.load(
            runtime.file_system(),
            StorageDomain::Assets,
            VfsPath::new("lights.gltf").unwrap(),
            IoPriority::Critical,
        );
        runtime.world_mut().insert_resource(loader);

        runtime.attach_headless(engine);
        runtime.world_mut().insert_resource(meshes);
        runtime.world_mut().insert_resource(materials);
        runtime.world_mut().insert_resource(textures);
        runtime.world_mut().insert_resource(upload_ctx);
        runtime.world_mut().insert_resource(inst_pool);
        runtime.world_mut().insert_resource(lighting_pool);

        // Load and upload the KHR_lights_punctual glTF asset.
        let mut load_builder = runtime.schedule_builder("load_lights_gltf");
        let poll_io = load_builder.add_system(crate::runtime::poll_io_completions_system);
        let poll_gltf = load_builder.add_system(poll_gltf_io_system);
        let upload_gltf = load_builder.add_system(upload_gltf_assets_system);
        load_builder
            .before(poll_io, poll_gltf)
            .before(poll_gltf, upload_gltf);
        let mut load_schedule = load_builder.build().unwrap();
        for _ in 0..4 {
            runtime.step(&mut load_schedule).unwrap();
            if runtime
                .world()
                .resource::<GltfLoader>()
                .unwrap()
                .get(asset_id)
                .is_some()
            {
                break;
            }
        }

        let loaded = runtime
            .world()
            .resource::<GltfLoader>()
            .unwrap()
            .get(asset_id)
            .expect("lights.gltf should be loaded")
            .clone();
        let spawned = spawn_gltf_scene(runtime.world_mut(), &loaded, &SpawnGltfOptions::default())
            .expect("spawn lights.gltf");
        assert_eq!(spawned.lights.len(), 3);
        assert!(runtime.world().get::<DirectionalLight>(spawned.lights[0]).is_some());
        assert!(runtime.world().get::<PointLight>(spawned.lights[1]).is_some());
        assert!(runtime.world().get::<SpotLight>(spawned.lights[2]).is_some());

        // Add camera and lit cube.
        let cam_entity = spawn_spatial(
            runtime.world_mut(),
            Transform::from_xyz(0.0, 1.5, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
        );
        runtime
            .world_mut()
            .add_component(
                cam_entity,
                Camera::perspective(60.0_f32.to_radians(), 1.0, 0.1, 100.0),
            )
            .unwrap();
        let cube_entity = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(cube_entity, MeshRenderer::new(cube_id, pbr_mat))
            .unwrap();

        let mut frame_builder = runtime.schedule_builder("multi_light_frame");
        let clear = frame_builder.add_system(clear_draw_lists_system);
        let propagate = frame_builder.add_system(propagate_transforms_system);
        let extract_geo = frame_builder.add_system(extract_scene_system);
        let extract_lit = frame_builder.add_system(extract_lighting_system);
        let upload_inst = frame_builder.add_system(upload_frame_instances_system);
        let upload_lit = frame_builder.add_system(upload_frame_lighting_system);
        let compile = frame_builder.add_system(compile_scene_draw_lists_system);
        frame_builder
            .before(clear, extract_geo)
            .before(propagate, extract_geo)
            .before(propagate, extract_lit)
            .before(extract_geo, upload_inst)
            .before(extract_lit, upload_lit)
            .before(upload_inst, compile);
        let mut frame_schedule = frame_builder.build().unwrap();
        runtime.step(&mut frame_schedule).unwrap();

        let light_stats = *runtime
            .world()
            .resource::<LightingExtractionStats>()
            .unwrap();
        assert_eq!(light_stats.directional_lights, 1);
        assert_eq!(light_stats.punctual_submitted, 2);

        let active_buf = runtime
            .world()
            .resource::<FrameLightingStaging>()
            .unwrap()
            .active_scene_buffer;
        assert!(active_buf.is_valid());

        // Bind uploaded scene_buffer on material and execute offscreen PBR draw with validation.
        runtime
            .world_mut()
            .resource_mut::<MaterialRegistry>()
            .unwrap()
            .set_pbr_push_constants(
                pbr_mat,
                PbrMaterialPushConstants::from_base_color([0.85, 0.85, 0.9, 1.0])
                    .with_metallic_roughness(0.3, 0.4)
                    .with_scene_buffer(active_buf),
            );
        runtime.step(&mut frame_schedule).unwrap();

        let draw_cfg = ViewportDrawConfig {
            view: ViewId(0),
            clear_color: [0.02, 0.02, 0.04, 1.0],
            phases: &[DrawPhase::Opaque],
            depth_format: Some(TextureFormat::Depth32Float),
        };
        let mut engine = runtime
            .world_mut()
            .remove_non_send_resource::<GraphicsEngine>()
            .unwrap();
        {
            let compiled = runtime
                .world()
                .resource::<CompiledFrameDrawLists>()
                .unwrap();
            engine
                .execute_frame(|graph| {
                    let color = graph.create_color_target(
                        "multi_light_pbr_out",
                        128,
                        128,
                        TextureFormat::Rgba8Unorm,
                    );
                    record_viewport_draw_lists_pass(graph, color, (128, 128), compiled, &draw_cfg);
                })
                .expect("execute multi-light PBR offscreen render pass");
        }

        // Teardown.
        let mut loader = runtime.world_mut().remove_resource::<GltfLoader>().unwrap();
        let mut meshes = runtime.world_mut().remove_resource::<MeshRegistry>().unwrap();
        let mut materials = runtime
            .world_mut()
            .remove_resource::<MaterialRegistry>()
            .unwrap();
        let mut textures = runtime
            .world_mut()
            .remove_resource::<TextureRegistry>()
            .unwrap();
        let mut upload_ctx = runtime
            .world_mut()
            .remove_resource::<GltfUploadContext>()
            .unwrap();
        let inst_pool = runtime
            .world_mut()
            .remove_resource::<FrameInstanceBufferPool>()
            .unwrap();
        let lighting_pool = runtime
            .world_mut()
            .remove_resource::<FrameSceneLightingPool>()
            .unwrap();

        loader
            .retire_all(&mut engine, &mut meshes, &mut materials, &mut textures)
            .unwrap();
        upload_ctx.retire_all(&mut engine).unwrap();
        inst_pool.retire(&mut engine).unwrap();
        lighting_pool.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn spatial_index_partitions_static_dynamic_always_visible_and_skips_clean_frames() {
        use replicant_gfx::{Aabb, BufferId, DrawMobility, MaterialId, SubmeshRange};

        let mut runtime = EngineRuntime::new(Some(2));
        let mut meshes = MeshRegistry::new();
        let unit_cube = meshes.register_external(
            BufferId::new(1, 1),
            None,
            vec![SubmeshRange::new(0, 36, 0)],
            Aabb::new(Vec3::splat(-0.5), Vec3::splat(0.5)),
            1,
        );
        let empty_mesh = meshes.register_external(
            BufferId::new(2, 1),
            None,
            vec![SubmeshRange::new(0, 36, 0)],
            Aabb::EMPTY,
            1,
        );
        runtime.world_mut().insert_resource(meshes);

        let mat_id = MaterialId::new(1, 1);

        // Camera (separate archetype, moving it should not dirty the spatial index).
        let cam = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 10.0));
        runtime
            .world_mut()
            .add_component(
                cam,
                Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.5, 100.0),
            )
            .unwrap();

        // 3 static entities.
        for i in 0..3 {
            let e = spawn_spatial(
                runtime.world_mut(),
                Transform::from_xyz(i as f32 * 5.0, 0.0, 0.0),
            );
            runtime
                .world_mut()
                .add_component(
                    e,
                    MeshRenderer::new(unit_cube, mat_id)
                        .with_mobility(DrawMobility::StaticCacheable),
                )
                .unwrap();
            runtime
                .world_mut()
                .add_component(e, WorldBounds::new())
                .unwrap();
        }

        // 2 dynamic entities.
        for i in 0..2 {
            let e = spawn_spatial(
                runtime.world_mut(),
                Transform::from_xyz(0.0, i as f32 * 4.0, 0.0),
            );
            runtime
                .world_mut()
                .add_component(
                    e,
                    MeshRenderer::new(unit_cube, mat_id).with_mobility(DrawMobility::Dynamic),
                )
                .unwrap();
            runtime
                .world_mut()
                .add_component(e, WorldBounds::new())
                .unwrap();
        }

        // 3 always_visible entities: opt-out frustum_culled, OVERLAY-only, invalid AABB.
        let opt_out = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(
                opt_out,
                MeshRenderer::new(unit_cube, mat_id).with_frustum_culled(false),
            )
            .unwrap();

        let overlay = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(
                overlay,
                MeshRenderer::new(unit_cube, mat_id).with_phases(DrawPhaseMask::OVERLAY),
            )
            .unwrap();

        let unbounded = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(unbounded, MeshRenderer::new(empty_mesh, mat_id))
            .unwrap();

        // 1 hidden entity (should be excluded from all partitions).
        let hidden = spawn_spatial(runtime.world_mut(), Transform::IDENTITY);
        runtime
            .world_mut()
            .add_component(hidden, MeshRenderer::new(unit_cube, mat_id).with_visible(false))
            .unwrap();

        let mut builder = runtime.schedule_builder("spatial_index_partition_test");
        let propagate = builder.add_system(propagate_transforms_system);
        let bounds = builder.add_system(update_world_bounds_system);
        let sync = builder.add_system(sync_spatial_index_system);
        builder.before(propagate, bounds).before(bounds, sync);
        let mut schedule = builder.build().unwrap();
        assert_eq!(schedule.main_thread_system_count(), 0);

        // Frame 1: initial build.
        runtime.step(&mut schedule).unwrap();
        let s1 = runtime.world().resource::<SceneSpatialIndex>().unwrap().stats();
        assert_eq!(s1.static_items, 3);
        assert_eq!(s1.dynamic_items, 2);
        assert_eq!(s1.always_visible_items, 3);
        assert_eq!(s1.static_rebuilds, 1);
        assert_eq!(s1.dynamic_rebuilds, 1);
        assert_eq!(s1.skipped_clean_frames, 0);

        // Frame 2: move only the camera -> clean frame skip (zero BVH work).
        runtime
            .world_mut()
            .get_mut::<Transform>(cam)
            .unwrap()
            .translation = Vec3::new(3.0, 2.0, 12.0);
        runtime.step(&mut schedule).unwrap();
        let s2 = runtime.world().resource::<SceneSpatialIndex>().unwrap().stats();
        assert_eq!(s2.static_rebuilds, 1);
        assert_eq!(s2.dynamic_rebuilds, 1);
        assert_eq!(s2.static_refits, 0);
        assert_eq!(s2.dynamic_refits, 0);
        assert_eq!(s2.skipped_clean_frames, 1);

        // Frame 3: unhide `hidden` -> triggers rebuild and adds it to dynamic partition.
        runtime
            .world_mut()
            .get_mut::<MeshRenderer>(hidden)
            .unwrap()
            .visible = true;
        runtime.step(&mut schedule).unwrap();
        let s3 = runtime.world().resource::<SceneSpatialIndex>().unwrap().stats();
        assert_eq!(s3.dynamic_items, 3);
        assert_eq!(s3.static_items, 3);
    }

    #[test]
    fn spatial_index_refits_dynamic_rebuilds_on_degradation_and_preserves_static_on_dynamic_churn() {
        use replicant_gfx::{Aabb, BufferId, DrawMobility, MaterialId, SubmeshRange};

        let mut runtime = EngineRuntime::new(Some(2));
        let mut meshes = MeshRegistry::new();
        let unit_cube = meshes.register_external(
            BufferId::new(1, 1),
            None,
            vec![SubmeshRange::new(0, 36, 0)],
            Aabb::new(Vec3::splat(-0.5), Vec3::splat(0.5)),
            1,
        );
        runtime.world_mut().insert_resource(meshes);
        let mat_id = MaterialId::new(1, 1);

        // Static entities in their own archetype (with `Name` tag).
        for i in 0..80 {
            let e = spawn_spatial(
                runtime.world_mut(),
                Transform::from_xyz((i % 10) as f32 * 3.0, (i / 10) as f32 * 3.0, 0.0),
            );
            runtime
                .world_mut()
                .add_component(
                    e,
                    MeshRenderer::new(unit_cube, mat_id)
                        .with_mobility(DrawMobility::StaticCacheable),
                )
                .unwrap();
            runtime
                .world_mut()
                .add_component(e, WorldBounds::new())
                .unwrap();
            runtime
                .world_mut()
                .add_component(e, Name::new("static_prop"))
                .unwrap();
        }

        // Dynamic entities in a separate archetype (no `Name`).
        let mut dyn_entities = Vec::new();
        for i in 0..16 {
            let e = spawn_spatial(
                runtime.world_mut(),
                Transform::from_xyz(i as f32 * 2.0, 0.0, -5.0),
            );
            runtime
                .world_mut()
                .add_component(
                    e,
                    MeshRenderer::new(unit_cube, mat_id).with_mobility(DrawMobility::Dynamic),
                )
                .unwrap();
            runtime
                .world_mut()
                .add_component(e, WorldBounds::new())
                .unwrap();
            dyn_entities.push(e);
        }

        let mut builder = runtime.schedule_builder("spatial_index_dynamic_test");
        let propagate = builder.add_system(propagate_transforms_system);
        let bounds = builder.add_system(update_world_bounds_system);
        let sync = builder.add_system(sync_spatial_index_system);
        builder.before(propagate, bounds).before(bounds, sync);
        let mut schedule = builder.build().unwrap();

        // Frame 1: initial build.
        runtime.step(&mut schedule).unwrap();
        let s1 = runtime.world().resource::<SceneSpatialIndex>().unwrap().stats();
        assert_eq!(s1.static_items, 80);
        assert_eq!(s1.dynamic_items, 16);
        assert_eq!(s1.static_rebuilds, 1);
        assert_eq!(s1.dynamic_rebuilds, 1);

        // Frame 2: small dynamic translation -> refit only, static untouched.
        runtime
            .world_mut()
            .get_mut::<Transform>(dyn_entities[0])
            .unwrap()
            .translation
            .y += 0.25;
        runtime.step(&mut schedule).unwrap();
        let s2 = runtime.world().resource::<SceneSpatialIndex>().unwrap().stats();
        assert_eq!(s2.dynamic_refits, 1);
        assert_eq!(s2.dynamic_rebuilds, 1);
        assert_eq!(s2.static_rebuilds, 1);
        assert_eq!(s2.static_refits, 0);

        // Frame 3: extreme dynamic scatter -> exceeds SA degradation threshold -> dynamic rebuild,
        // static still untouched!
        runtime
            .world_mut()
            .get_mut::<Transform>(dyn_entities[0])
            .unwrap()
            .translation = Vec3::new(500.0, 500.0, 500.0);
        runtime.step(&mut schedule).unwrap();
        let s3 = runtime.world().resource::<SceneSpatialIndex>().unwrap().stats();
        assert_eq!(s3.dynamic_rebuilds, 2);
        assert_eq!(s3.static_rebuilds, 1);
        assert_eq!(s3.static_refits, 0);

        // Frame 4: spawn + despawn dynamic entities -> static_bvh preserved without rebuilding!
        assert!(runtime.world_mut().destroy(dyn_entities.pop().unwrap()));
        let new_dyn = spawn_spatial(runtime.world_mut(), Transform::from_xyz(1.0, 2.0, 3.0));
        runtime
            .world_mut()
            .add_component(
                new_dyn,
                MeshRenderer::new(unit_cube, mat_id).with_mobility(DrawMobility::Dynamic),
            )
            .unwrap();
        runtime
            .world_mut()
            .add_component(new_dyn, WorldBounds::new())
            .unwrap();
        let new_dyn2 = spawn_spatial(runtime.world_mut(), Transform::from_xyz(4.0, 5.0, 6.0));
        runtime
            .world_mut()
            .add_component(
                new_dyn2,
                MeshRenderer::new(unit_cube, mat_id).with_mobility(DrawMobility::Dynamic),
            )
            .unwrap();
        runtime
            .world_mut()
            .add_component(new_dyn2, WorldBounds::new())
            .unwrap();

        runtime.step(&mut schedule).unwrap();
        let s4 = runtime.world().resource::<SceneSpatialIndex>().unwrap().stats();
        assert_eq!(s4.static_items, 80);
        assert_eq!(s4.dynamic_items, 17);
        assert_eq!(s4.static_rebuilds, 1, "static BVH must be preserved on dynamic-only churn");
        assert_eq!(s4.dynamic_rebuilds, 3);

        // Frame 5: spawn a new static entity in the non-`Name` archetype -> invalidates static
        // preservation and rebuilds `static_bvh` with all 81 static entities.
        let new_static = spawn_spatial(runtime.world_mut(), Transform::from_xyz(-10.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(
                new_static,
                MeshRenderer::new(unit_cube, mat_id).with_mobility(DrawMobility::StaticCacheable),
            )
            .unwrap();
        runtime
            .world_mut()
            .add_component(new_static, WorldBounds::new())
            .unwrap();

        runtime.step(&mut schedule).unwrap();
        let s5 = runtime.world().resource::<SceneSpatialIndex>().unwrap().stats();
        assert_eq!(s5.static_items, 81);
        assert_eq!(s5.static_rebuilds, 2);
    }

    #[test]
    fn hierarchical_extraction_matches_flat_extraction_across_views_obb_and_dynamic_motion() {
        use std::collections::BTreeMap;

        use replicant_gfx::{Aabb, BufferId, DrawMobility, FrameDrawLists, MaterialId, SubmeshRange};

        let mut runtime = EngineRuntime::new(Some(4));
        let mut meshes = MeshRegistry::new();
        let unit_cube = meshes.register_external(
            BufferId::new(1, 1),
            None,
            vec![SubmeshRange::new(0, 36, 0)],
            Aabb::new(Vec3::splat(-0.5), Vec3::splat(0.5)),
            1,
        );
        let beam_mesh = meshes.register_external(
            BufferId::new(2, 1),
            None,
            vec![SubmeshRange::new(0, 36, 0)],
            Aabb::from_center_extents(Vec3::ZERO, Vec3::new(0.15, 0.15, 5.5)),
            1,
        );
        let empty_mesh = meshes.register_external(
            BufferId::new(3, 1),
            None,
            vec![SubmeshRange::new(0, 36, 0)],
            Aabb::EMPTY,
            1,
        );
        runtime.world_mut().insert_resource(meshes);
        let mat_id = MaterialId::new(1, 1);

        // Two active views: main perspective camera + orthographic shadow camera.
        let main_cam = spawn_spatial(
            runtime.world_mut(),
            Transform::from_xyz(0.0, 0.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
        );
        runtime
            .world_mut()
            .add_component(
                main_cam,
                Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.5, 45.0)
                    .with_view_id(ViewId(0))
                    .with_phases(DrawPhaseMask::OPAQUE | DrawPhaseMask::OVERLAY),
            )
            .unwrap();

        let shadow_cam = spawn_spatial(
            runtime.world_mut(),
            Transform::from_xyz(0.0, 0.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
        );
        runtime
            .world_mut()
            .add_component(
                shadow_cam,
                Camera::orthographic(12.0, 1.0, 1.0, 35.0)
                    .with_view_id(ViewId(1))
                    .with_phases(DrawPhaseMask::SHADOW),
            )
            .unwrap();

        // Spawn 12^3 = 1,728 mixed static + rotated-beam + dynamic entities.
        let side = 12usize;
        let half = (side as f32 - 1.0) * 0.5;
        let mut dynamic_entities = Vec::new();
        let mut idx = 0usize;
        for ix in 0..side {
            for iy in 0..side {
                for iz in 0..side {
                    let pos = Vec3::new(
                        (ix as f32 - half) * 5.0,
                        (iy as f32 - half) * 5.0,
                        (iz as f32 - half) * 5.0,
                    );
                    let is_beam = idx % 7 == 0;
                    let is_dynamic = idx % 11 == 0;
                    let (mesh, rot) = if is_beam {
                        let a = idx as f32 * 0.31;
                        (
                            beam_mesh,
                            Quat::from_euler(glam::EulerRot::YXZ, a, a * 0.5, 0.4),
                        )
                    } else {
                        (unit_cube, Quat::IDENTITY)
                    };
                    let mobility = if is_dynamic {
                        DrawMobility::Dynamic
                    } else {
                        DrawMobility::StaticCacheable
                    };
                    let phases = if idx % 2 == 0 {
                        DrawPhaseMask::OPAQUE | DrawPhaseMask::SHADOW
                    } else {
                        DrawPhaseMask::OPAQUE
                    };

                    let e = spawn_spatial(
                        runtime.world_mut(),
                        Transform::from_translation(pos).with_rotation(rot),
                    );
                    // Encode unique `idx` in tint so we can verify exact entity-set equality.
                    runtime
                        .world_mut()
                        .add_component(
                            e,
                            MeshRenderer::new(mesh, mat_id)
                                .with_mobility(mobility)
                                .with_phases(phases)
                                .with_tint([idx as f32, 0.0, 0.0, 1.0]),
                        )
                        .unwrap();
                    runtime
                        .world_mut()
                        .add_component(e, WorldBounds::new())
                        .unwrap();
                    if is_dynamic {
                        dynamic_entities.push(e);
                    }
                    idx += 1;
                }
            }
        }

        // Always-visible edge cases: frustum_culled=false, OVERLAY, empty bounds, hidden.
        let opt_out = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 200.0));
        runtime
            .world_mut()
            .add_component(
                opt_out,
                MeshRenderer::new(unit_cube, mat_id)
                    .with_frustum_culled(false)
                    .with_tint([100_001.0, 0.0, 0.0, 1.0]),
            )
            .unwrap();

        let overlay = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 200.0));
        runtime
            .world_mut()
            .add_component(
                overlay,
                MeshRenderer::new(unit_cube, mat_id)
                    .with_phases(DrawPhaseMask::OVERLAY)
                    .with_tint([100_002.0, 0.0, 0.0, 1.0]),
            )
            .unwrap();

        let unbounded = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 200.0));
        runtime
            .world_mut()
            .add_component(
                unbounded,
                MeshRenderer::new(empty_mesh, mat_id).with_tint([100_003.0, 0.0, 0.0, 1.0]),
            )
            .unwrap();

        let hidden = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(
                hidden,
                MeshRenderer::new(unit_cube, mat_id)
                    .with_visible(false)
                    .with_tint([100_004.0, 0.0, 0.0, 1.0]),
            )
            .unwrap();

        // Schedule A: flat extraction (no `sync_spatial_index_system`).
        let mut flat_builder = runtime.schedule_builder("flat_extract");
        let f_clear = flat_builder.add_system(clear_draw_lists_system);
        let f_prop = flat_builder.add_system(propagate_transforms_system);
        let f_bounds = flat_builder.add_system(update_world_bounds_system);
        let f_extract = flat_builder.add_system(extract_scene_system);
        flat_builder
            .before(f_clear, f_extract)
            .before(f_prop, f_bounds)
            .before(f_bounds, f_extract);
        let mut flat_schedule = flat_builder.build().unwrap();

        // Schedule B: hierarchical extraction (with `sync_spatial_index_system`).
        let mut hier_builder = runtime.schedule_builder("hier_extract");
        let h_clear = hier_builder.add_system(clear_draw_lists_system);
        let h_prop = hier_builder.add_system(propagate_transforms_system);
        let h_bounds = hier_builder.add_system(update_world_bounds_system);
        let h_sync = hier_builder.add_system(sync_spatial_index_system);
        let h_extract = hier_builder.add_system(extract_scene_system);
        hier_builder
            .before(h_clear, h_extract)
            .before(h_prop, h_bounds)
            .before(h_bounds, h_sync)
            .before(h_sync, h_extract);
        let mut hier_schedule = hier_builder.build().unwrap();
        assert_eq!(hier_schedule.main_thread_system_count(), 0);

        let snapshot_emitted_ids = |rt: &EngineRuntime| -> BTreeMap<(ViewId, DrawPhase), Vec<u32>> {
            let draw_lists = rt.world().resource::<FrameDrawLists>().unwrap();
            let staging = rt.world().resource::<FrameInstanceStaging>().unwrap();
            let instances = staging.as_slice();
            let mut map = BTreeMap::new();
            for view_id in [ViewId(0), ViewId(1)] {
                for phase in [DrawPhase::Opaque, DrawPhase::Shadow, DrawPhase::Overlay] {
                    if let Some(list) = draw_lists.list(view_id, phase) {
                        let mut ids: Vec<u32> = list
                            .entries()
                            .iter()
                            .map(|e| instances[e.first_instance as usize].tint[0] as u32)
                            .collect();
                        ids.sort_unstable();
                        map.insert((view_id, phase), ids);
                    }
                }
            }
            map
        };

        // Pass 1: initial camera pose.
        runtime.step(&mut flat_schedule).unwrap();
        let flat_stats_1 = *runtime.world().resource::<SceneExtractionStats>().unwrap();
        let flat_ids_1 = snapshot_emitted_ids(&runtime);
        assert!(!flat_stats_1.used_hierarchical_culling);

        runtime.step(&mut hier_schedule).unwrap();
        let hier_stats_1 = *runtime.world().resource::<SceneExtractionStats>().unwrap();
        let hier_ids_1 = snapshot_emitted_ids(&runtime);

        assert!(hier_stats_1.used_hierarchical_culling);
        assert!(hier_stats_1.bvh_nodes_culled > 0);
        assert!(
            hier_stats_1.tested_renderers < flat_stats_1.tested_renderers,
            "hierarchical tested ({}) should be strictly less than flat tested ({})",
            hier_stats_1.tested_renderers,
            flat_stats_1.tested_renderers
        );
        assert_eq!(hier_stats_1.submitted_instances, flat_stats_1.submitted_instances);
        assert_eq!(hier_ids_1, flat_ids_1);

        // Pass 2: move dynamic entities + rotate camera, verify refit + hierarchical parity.
        for (i, &e) in dynamic_entities.iter().enumerate() {
            let tf = runtime.world_mut().get_mut::<Transform>(e).unwrap();
            tf.translation += Vec3::new(if i % 2 == 0 { 2.5 } else { -2.5 }, 1.0, -3.0);
        }
        *runtime.world_mut().get_mut::<Transform>(main_cam).unwrap() =
            Transform::from_xyz(0.0, 0.0, 10.0).looking_at(Vec3::new(8.0, 2.0, 0.0), Vec3::Y);

        runtime.step(&mut hier_schedule).unwrap();
        let hier_stats_2 = *runtime.world().resource::<SceneExtractionStats>().unwrap();
        let hier_ids_2 = snapshot_emitted_ids(&runtime);
        assert!(hier_stats_2.used_hierarchical_culling);

        // Invalidate spatial index so flat schedule runs flat extraction on the exact same frame state.
        runtime
            .world_mut()
            .resource_mut::<SceneSpatialIndex>()
            .unwrap()
            .invalidate();
        runtime.step(&mut flat_schedule).unwrap();
        let flat_stats_2 = *runtime.world().resource::<SceneExtractionStats>().unwrap();
        let flat_ids_2 = snapshot_emitted_ids(&runtime);
        assert!(!flat_stats_2.used_hierarchical_culling);

        assert_eq!(hier_stats_2.submitted_instances, flat_stats_2.submitted_instances);
        assert_eq!(hier_ids_2, flat_ids_2);
    }
}
