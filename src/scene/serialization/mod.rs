//! ECS scene serialization and prefab foundation.
//!
//! Phase 1 primitives:
//! - [`SceneValue`], [`to_scene_value`], [`from_scene_value`]: format-agnostic `serde` IR with
//!   recursive field-level patching (`SceneValue::merge_patch`) and RON / binary wire support.
//! - [`SceneEntityId`], [`PersistentId`], [`Transient`], [`EntityMap`], [`SerializeContext`],
//!   [`DeserializeContext`], and scoped `entity_serde` helpers for stable cross-entity references.
//! - [`SceneTypeRegistry`]: explicit canonical-name registry for ECS components, `cerberus`
//!   virtual-combo tags, and singleton resources.

pub mod asset_refs;
pub mod builtins;
pub mod entity_map;
pub mod error;
pub mod format;
pub mod prefab;
pub mod registry;
pub mod scene_asset;
pub mod value;
pub mod world_io;

pub use asset_refs::{
    GltfSceneRef, LoadedGltfHandles, MaterialSource, MeshSource, RenderAssetBinding,
    TYPE_NAME_GLTF_SCENE_REF, TYPE_NAME_RENDER_ASSET_BINDING, register_asset_ref_types,
};
pub use builtins::{
    TYPE_NAME_AMBIENT_LIGHT_2D, TYPE_NAME_CAMERA, TYPE_NAME_CAMERA_2D, TYPE_NAME_DIRECTIONAL_LIGHT,
    TYPE_NAME_LIGHT_OCCLUDER_2D, TYPE_NAME_NAME, TYPE_NAME_PARTICLE_EMITTER_2D,
    TYPE_NAME_PERSISTENT_ID, TYPE_NAME_POINT_LIGHT, TYPE_NAME_POINT_LIGHT_2D,
    TYPE_NAME_SCENE_ENVIRONMENT, TYPE_NAME_SCRIPT_DATA, TYPE_NAME_SORT_ORDER_2D,
    TYPE_NAME_SPOT_LIGHT, TYPE_NAME_SPRITE, TYPE_NAME_SPRITE_ANIMATION, TYPE_NAME_SPRITE_SLICE,
    TYPE_NAME_SVG_2D, TYPE_NAME_SVG_ANIMATOR, TYPE_NAME_SVG_NODE_OVERRIDES,
    TYPE_NAME_SVG_RIG_INSTANCE, TYPE_NAME_SVG_SOCKET_ATTACHMENT, TYPE_NAME_TILEMAP,
    TYPE_NAME_TRANSFORM,
    register_builtin_scene_types,
};
pub use entity_map::{
    DeserializeContext, EntityMap, PersistentId, SceneEntityId, SerializeContext, Transient,
    entity_serde, option_entity_serde, vec_entity_serde, with_active_entity_map,
};
pub use error::SceneError;
pub use format::{
    PrefabDocument, PrefabNodeOverride, PrefabRef, SCENE_FORMAT_VERSION, SceneDocument,
    SerializedEntity,
};
pub use prefab::{
    PendingPrefabInstance, PrefabAsset, PrefabAssetLoader, PrefabInstance, SpawnedPrefab,
    pending_prefab_spawn_system, prefab_hot_reload_system, save_prefab, save_prefab_to_ron,
    spawn_prefab_asset,
};
pub use registry::{
    ComponentRegistration, DeserializeComponentFn, DeserializeResourceFn, RemapComponentEntitiesFn,
    RemoveComponentFn, ResourceRegistration, SceneTypeRegistry, SerializeComponentFn,
    SerializeResourceFn, UnknownTypePolicy,
};
pub use scene_asset::{
    PendingSceneInstance, SceneAsset, SceneAssetLoader, SceneInstance, SceneLoadError,
    pending_scene_spawn_system, spawn_scene_asset,
};
pub use value::{SceneValue, from_scene_value, to_scene_value};
pub use world_io::{
    SaveOptions, SaveScope, SpawnMode, SpawnOptions, SpawnedScene, save_world, save_world_to_ron,
    spawn_scene, spawn_scene_from_ron, spawn_scene_with_assets,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use cerberus::ecs::{Entity, World};
    use glam::{Mat4, Quat, Vec3};
    use serde::{Deserialize, Serialize};

    use super::*;

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct Health {
        current: i32,
        max: i32,
        regen: Option<f32>,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    enum AiState {
        Idle,
        Patrol(u32),
        Chase(f32, f32),
        Attack { damage: u32, crit_chance: f32 },
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct SpatialSample {
        pos: Vec3,
        rot: Quat,
        mat: Mat4,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    struct EnemyTag;

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct FollowTarget {
        #[serde(with = "entity_serde")]
        primary: Entity,
        #[serde(with = "option_entity_serde")]
        secondary: Option<Entity>,
        #[serde(with = "vec_entity_serde")]
        allies: Vec<Entity>,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct GameSettings {
        difficulty: u8,
        gravity: Vec3,
    }

    #[test]
    fn scene_value_round_trips_structs_enums_glam_and_ron() {
        let samples = (
            Health {
                current: 75,
                max: 100,
                regen: Some(2.5),
            },
            vec![
                AiState::Idle,
                AiState::Patrol(4),
                AiState::Chase(1.5, 9.0),
                AiState::Attack {
                    damage: 42,
                    crit_chance: 0.25,
                },
            ],
            SpatialSample {
                pos: Vec3::new(1.0, -2.5, 3.25),
                rot: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
                mat: Mat4::from_translation(Vec3::new(4.0, 5.0, 6.0)),
            },
        );

        let val = to_scene_value(&samples).unwrap();
        let direct: (Health, Vec<AiState>, SpatialSample) = from_scene_value(&val).unwrap();
        assert_eq!(direct, samples);

        // Round-trip SceneValue itself through human-readable RON.
        let ron_text = ron::ser::to_string_pretty(&val, ron::ser::PrettyConfig::default()).unwrap();
        let ron_val: SceneValue = ron::from_str(&ron_text).unwrap();
        let from_ron: (Health, Vec<AiState>, SpatialSample) = from_scene_value(&ron_val).unwrap();
        assert_eq!(from_ron, samples);
    }

    #[test]
    fn scene_value_merge_patch_updates_nested_fields_without_clobbering_siblings() {
        let mut base = to_scene_value(&Health {
            current: 100,
            max: 100,
            regen: Some(1.0),
        })
        .unwrap();

        let mut patch_map = BTreeMap::new();
        patch_map.insert("current".to_string(), SceneValue::I64(40));
        let patch = SceneValue::Map(patch_map);

        base.merge_patch(&patch);
        let merged: Health = from_scene_value(&base).unwrap();
        assert_eq!(
            merged,
            Health {
                current: 40,
                max: 100,
                regen: Some(1.0),
            }
        );

        // Merging a struct enum variant with the same variant patches only overridden fields.
        let mut base_enum = to_scene_value(&AiState::Attack {
            damage: 10,
            crit_chance: 0.1,
        })
        .unwrap();
        let mut enum_patch_fields = BTreeMap::new();
        enum_patch_fields.insert("damage".to_string(), SceneValue::U64(99));
        let enum_patch = SceneValue::Enum {
            variant: "Attack".to_string(),
            value: Box::new(SceneValue::Map(enum_patch_fields)),
        };
        base_enum.merge_patch(&enum_patch);
        assert_eq!(
            from_scene_value::<AiState>(&base_enum).unwrap(),
            AiState::Attack {
                damage: 99,
                crit_chance: 0.1,
            }
        );
    }

    #[test]
    fn registry_round_trips_components_virtual_tags_resources_and_entity_refs() {
        let mut registry = SceneTypeRegistry::new();
        registry
            .register::<Health>("test::Health")
            .unwrap()
            .register::<AiState>("test::AiState")
            .unwrap()
            .register::<FollowTarget>("test::FollowTarget")
            .unwrap()
            .register_tag::<EnemyTag>("test::EnemyTag")
            .unwrap()
            .register_resource::<GameSettings>("test::GameSettings")
            .unwrap();

        // Populate source world.
        let mut src = World::new();
        src.register_tag::<EnemyTag>();
        src.register_tag::<Transient>();
        src.insert_resource(GameSettings {
            difficulty: 3,
            gravity: Vec3::new(0.0, -9.81, 0.0),
        });

        let hero = src.spawn();
        let boss = src.spawn();
        let minion = src.spawn();
        let transient = src.spawn();
        src.add_component(transient, Transient).unwrap();

        src.add_component(
            hero,
            Health {
                current: 90,
                max: 100,
                regen: None,
            },
        )
        .unwrap();
        src.add_component(
            boss,
            Health {
                current: 500,
                max: 500,
                regen: Some(5.0),
            },
        )
        .unwrap();
        src.add_component(
            boss,
            AiState::Attack {
                damage: 35,
                crit_chance: 0.2,
            },
        )
        .unwrap();
        src.add_component(boss, EnemyTag).unwrap();
        src.add_component(
            boss,
            FollowTarget {
                primary: hero,
                secondary: Some(minion),
                allies: vec![minion, boss],
            },
        )
        .unwrap();
        src.add_component(minion, EnemyTag).unwrap();

        // Build source EntityMap (skipping Transient entity).
        let mut src_map = EntityMap::new();
        src_map.insert(SceneEntityId(1), hero);
        src_map.insert(SceneEntityId(2), boss);
        src_map.insert(SceneEntityId(3), minion);
        let ser_ctx = SerializeContext::new(&src_map);

        let serialized_entities: Vec<(SceneEntityId, BTreeMap<String, SceneValue>)> = [
            (SceneEntityId(1), hero),
            (SceneEntityId(2), boss),
            (SceneEntityId(3), minion),
        ]
        .into_iter()
        .map(|(id, e)| {
            assert!(!src.has::<Transient>(e));
            (id, registry.serialize_entity(&src, e, &ser_ctx).unwrap())
        })
        .collect();
        let serialized_resources = registry.serialize_resources(&src, &ser_ctx).unwrap();

        // Encode everything to RON and decode back to prove wire persistence.
        let ron_entities = ron::to_string(&serialized_entities).unwrap();
        let ron_resources = ron::to_string(&serialized_resources).unwrap();
        let decoded_entities: Vec<(SceneEntityId, BTreeMap<String, SceneValue>)> =
            ron::from_str(&ron_entities).unwrap();
        let decoded_resources: BTreeMap<String, SceneValue> =
            ron::from_str(&ron_resources).unwrap();

        // Populate destination world (intentionally spawn a dummy first so Entity indices differ).
        let mut dst = World::new();
        let _offset = dst.spawn();

        // Pass 1: allocate fresh entities and populate destination EntityMap.
        let mut dst_map = EntityMap::new();
        for &(scene_id, _) in &decoded_entities {
            let new_entity = dst.spawn();
            dst_map.insert(scene_id, new_entity);
        }
        let de_ctx = DeserializeContext::new(&dst_map);

        // Pass 2: deserialize components and resources.
        for (scene_id, comps) in &decoded_entities {
            let entity = dst_map.resolve_entity(*scene_id).unwrap();
            registry
                .deserialize_entity(&mut dst, entity, comps, &de_ctx, UnknownTypePolicy::Error)
                .unwrap();
        }
        registry
            .deserialize_resources(&mut dst, &decoded_resources, &de_ctx, UnknownTypePolicy::Error)
            .unwrap();

        let new_hero = dst_map.resolve_entity(SceneEntityId(1)).unwrap();
        let new_boss = dst_map.resolve_entity(SceneEntityId(2)).unwrap();
        let new_minion = dst_map.resolve_entity(SceneEntityId(3)).unwrap();
        assert_ne!(new_hero, hero);
        assert_ne!(new_boss, boss);

        // Verify components, virtual-combo tags, remapped Entity refs, and resources.
        assert_eq!(
            dst.get::<Health>(new_hero),
            Some(&Health {
                current: 90,
                max: 100,
                regen: None,
            })
        );
        assert!(dst.has::<EnemyTag>(new_boss));
        assert!(dst.has::<EnemyTag>(new_minion));
        assert!(!dst.has::<EnemyTag>(new_hero));
        assert!(dst.has_tags());
        assert_eq!(
            dst.get::<AiState>(new_boss),
            Some(&AiState::Attack {
                damage: 35,
                crit_chance: 0.2,
            })
        );
        assert_eq!(
            dst.get::<FollowTarget>(new_boss),
            Some(&FollowTarget {
                primary: new_hero,
                secondary: Some(new_minion),
                allies: vec![new_minion, new_boss],
            })
        );
        assert_eq!(
            dst.resource::<GameSettings>(),
            Some(&GameSettings {
                difficulty: 3,
                gravity: Vec3::new(0.0, -9.81, 0.0),
            })
        );

        // Verify component removal by canonical type name (used by prefab overrides).
        assert!(
            registry
                .remove_component_by_name(
                    &mut dst,
                    new_boss,
                    "test::EnemyTag",
                    UnknownTypePolicy::Error
                )
                .unwrap()
        );
        assert!(!dst.has::<EnemyTag>(new_boss));
    }

    #[test]
    fn registry_rejects_duplicate_names_and_non_zst_tags_and_honors_unknown_policy() {
        let mut registry = SceneTypeRegistry::new();
        registry.register::<Health>("dup::Type").unwrap();

        // Same name, different Rust type -> error.
        let err = registry.register::<AiState>("dup::Type").unwrap_err();
        assert!(matches!(err, SceneError::DuplicateTypeName { .. }));

        // Same Rust type, different name -> error.
        let err = registry.register::<Health>("other::Name").unwrap_err();
        assert!(matches!(err, SceneError::DuplicateTypeId { .. }));

        // Non-zero-sized type registered as tag -> error.
        #[derive(Default)]
        struct NonZst(#[allow(dead_code)] u32);
        let err = registry.register_tag::<NonZst>("bad::Tag").unwrap_err();
        assert!(matches!(err, SceneError::InvalidTagSize { size: 4, .. }));

        // Unknown component policy: Error vs Ignore.
        let mut world = World::new();
        let e = world.spawn();
        let map = EntityMap::new();
        let ctx = DeserializeContext::new(&map);
        let mut comps = BTreeMap::new();
        comps.insert("unknown::Comp".to_string(), SceneValue::Unit);

        assert!(matches!(
            registry.deserialize_entity(&mut world, e, &comps, &ctx, UnknownTypePolicy::Error),
            Err(SceneError::UnknownComponentType(_))
        ));
        registry
            .deserialize_entity(&mut world, e, &comps, &ctx, UnknownTypePolicy::Ignore)
            .unwrap();
    }

    #[test]
    fn phase2_world_ron_round_trip_matches_transforms_camera_and_lighting() {
        use crate::runtime::EngineRuntime;
        use crate::scene::{
            Camera, DirectionalLight, FrameLightingStaging, GlobalTransform, Name, PointLight,
            SceneEnvironment, SkyboxMode, SpotLight, Transform, extract_lighting_system,
            propagate_transforms_system, set_parent, spawn_spatial,
        };

        let mut src_rt = EngineRuntime::new(Some(2));
        {
            let world = src_rt.world_mut();
            *world.resource_mut::<SceneEnvironment>().unwrap() = SceneEnvironment {
                skybox: SkyboxMode::ProceduralSky {
                    zenith_color: [0.1, 0.2, 0.5],
                    horizon_color: [0.6, 0.7, 0.85],
                    ground_color: [0.15, 0.14, 0.12],
                    sun_disk_size: 0.02,
                    sun_disk_intensity: 15.0,
                },
                skybox_intensity: 1.25,
                exposure: 1.3,
                ambient_sky_color: [0.25, 0.3, 0.4],
                ambient_ground_color: [0.08, 0.09, 0.1],
                ambient_intensity: 0.45,
                ibl_diffuse_intensity: 0.9,
                ibl_specular_intensity: 1.1,
                env_rotation_y: 0.5,
                ..SceneEnvironment::default()
            };

            // Multi-level hierarchy: root -> child -> grandchild + non-spatial group.
            let root = spawn_spatial(
                world,
                Transform::from_xyz(10.0, 0.0, 0.0)
                    .with_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2))
                    .with_scale(Vec3::splat(2.0)),
            );
            world.add_component(root, Name::new("RigRoot")).unwrap();
            world.add_component(root, PersistentId::new(100)).unwrap();

            let child = spawn_spatial(world, Transform::from_xyz(1.0, 0.0, 0.0));
            world.add_component(child, Name::new("LampArm")).unwrap();
            world
                .add_component(child, PointLight::new([1.0, 0.8, 0.4], 18.0, 12.0).with_radius(0.2))
                .unwrap();
            set_parent(world, child, root).unwrap();

            let grandchild = spawn_spatial(
                world,
                Transform::from_xyz(0.0, 2.0, 0.0).looking_at(Vec3::new(0.0, 0.0, -5.0), Vec3::Y),
            );
            world.add_component(grandchild, Name::new("SpotHead")).unwrap();
            world
                .add_component(
                    grandchild,
                    SpotLight::new([0.4, 0.8, 1.0], 22.0, 20.0, 0.2, 0.5),
                )
                .unwrap();
            set_parent(world, grandchild, child).unwrap();

            // Main camera looking at the hierarchy.
            let cam = spawn_spatial(
                world,
                Transform::from_xyz(10.0, 4.0, 10.0).looking_at(Vec3::new(10.0, 2.0, -2.0), Vec3::Y),
            );
            world.add_component(cam, Name::new("MainCamera")).unwrap();
            world.add_component(cam, PersistentId::new(200)).unwrap();
            world
                .add_component(
                    cam,
                    Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.2, 250.0)
                        .with_clear_color([0.05, 0.06, 0.08, 1.0]),
                )
                .unwrap();

            // Directional sun light.
            let sun = spawn_spatial(
                world,
                Transform::IDENTITY.looking_at(Vec3::new(-1.0, -2.0, -1.0), Vec3::Y),
            );
            world.add_component(sun, Name::new("Sun")).unwrap();
            world
                .add_component(
                    sun,
                    DirectionalLight::new([1.0, 0.96, 0.9], 4.5).with_shadow_params(0.003, 0.85, 30.0),
                )
                .unwrap();

            // Transient debug root + child must be skipped on save.
            let gizmo = spawn_spatial(world, Transform::from_xyz(99.0, 99.0, 99.0));
            world.add_component(gizmo, Name::new("GizmoRoot")).unwrap();
            world.add_component(gizmo, Transient).unwrap();
            let gizmo_child = spawn_spatial(world, Transform::from_xyz(1.0, 0.0, 0.0));
            world.add_component(gizmo_child, Name::new("GizmoAxis")).unwrap();
            set_parent(world, gizmo_child, gizmo).unwrap();
        }

        // Step source runtime to compute reference transforms & lighting uniforms.
        let mut src_sched = {
            let mut b = src_rt.schedule_builder("src_eval");
            let p = b.add_system(propagate_transforms_system);
            let l = b.add_system(extract_lighting_system);
            b.before(p, l);
            b.build().unwrap()
        };
        src_rt.step(&mut src_sched).unwrap();

        let src_registry = src_rt.world().resource::<SceneTypeRegistry>().unwrap().clone();
        let ron_a = save_world_to_ron(src_rt.world(), &src_registry, &SaveOptions::default()).unwrap();
        let ron_b = save_world_to_ron(src_rt.world(), &src_registry, &SaveOptions::default()).unwrap();
        // Deterministic output: saving twice yields byte-identical RON.
        assert_eq!(ron_a, ron_b);
        assert!(!ron_a.contains("GizmoRoot"));
        assert!(!ron_a.contains("GizmoAxis"));

        // Load RON into a brand-new EngineRuntime.
        let mut dst_rt = EngineRuntime::new(Some(2));
        let dst_registry = dst_rt.world().resource::<SceneTypeRegistry>().unwrap().clone();
        let spawned = spawn_scene_from_ron(
            dst_rt.world_mut(),
            &dst_registry,
            &ron_a,
            &SpawnOptions::default(),
        )
        .unwrap();

        // 3 top-level roots: RigRoot (id=100), MainCamera (id=200), Sun.
        assert_eq!(spawned.roots.len(), 3);
        assert_eq!(spawned.entity_map.len(), 5);

        let mut dst_sched = {
            let mut b = dst_rt.schedule_builder("dst_eval");
            let p = b.add_system(propagate_transforms_system);
            let l = b.add_system(extract_lighting_system);
            b.before(p, l);
            b.build().unwrap()
        };
        dst_rt.step(&mut dst_sched).unwrap();

        // Verify propagated world transforms match exactly.
        let dst_root = spawned.entity_map.resolve_entity(SceneEntityId(100)).unwrap();
        let dst_cam = spawned.entity_map.resolve_entity(SceneEntityId(200)).unwrap();
        let root_children = dst_rt.world().get::<crate::scene::Children>(dst_root).unwrap();
        assert_eq!(root_children.len(), 1);
        let dst_child = root_children.as_slice()[0];
        let child_children = dst_rt.world().get::<crate::scene::Children>(dst_child).unwrap();
        assert_eq!(child_children.len(), 1);
        let dst_grandchild = child_children.as_slice()[0];

        assert!(
            (dst_rt.world().get::<GlobalTransform>(dst_root).unwrap().translation()
                - Vec3::new(10.0, 0.0, 0.0))
            .length()
                < 1e-4
        );
        assert!(
            (dst_rt.world().get::<GlobalTransform>(dst_child).unwrap().translation()
                - Vec3::new(10.0, 0.0, -2.0))
            .length()
                < 1e-4
        );
        assert!(
            (dst_rt.world().get::<GlobalTransform>(dst_grandchild).unwrap().translation()
                - Vec3::new(10.0, 4.0, -2.0))
            .length()
                < 1e-4
        );
        assert_eq!(
            dst_rt.world().get::<Name>(dst_cam).unwrap().as_str(),
            "MainCamera"
        );

        // Verify extracted SceneLightingUniforms & punctual lights match source runtime.
        let src_lighting = src_rt.world().resource::<FrameLightingStaging>().unwrap();
        let dst_lighting = dst_rt.world().resource::<FrameLightingStaging>().unwrap();
        assert_eq!(src_lighting.header, dst_lighting.header);
        assert_eq!(
            src_lighting.punctual_lights().len(),
            dst_lighting.punctual_lights().len()
        );
        assert_eq!(src_lighting.punctual_lights().len(), 2);
    }

    #[test]
    fn phase2_subtree_save_replace_mode_preserves_transient_and_rejects_bad_docs() {
        use crate::scene::{Name, Transform, set_parent, spawn_spatial};

        let mut registry = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut registry).unwrap();

        let mut world = World::new();
        world.register_tag::<Transient>();

        let root_a = spawn_spatial(&mut world, Transform::from_xyz(1.0, 0.0, 0.0));
        world.add_component(root_a, Name::new("RootA")).unwrap();
        let child_a = spawn_spatial(&mut world, Transform::from_xyz(0.0, 2.0, 0.0));
        world.add_component(child_a, Name::new("ChildA")).unwrap();
        set_parent(&mut world, child_a, root_a).unwrap();

        let root_b = spawn_spatial(&mut world, Transform::from_xyz(5.0, 0.0, 0.0));
        world.add_component(root_b, Name::new("RootB")).unwrap();

        // Save only subtree under root_a.
        let sub_doc = save_world(&world, &registry, &SaveOptions::subtree(root_a)).unwrap();
        assert_eq!(sub_doc.entities.len(), 2);
        assert!(sub_doc.resources.is_empty());

        // Spawn into a world containing a Transient entity and a normal entity with Replace mode.
        let mut dst = World::new();
        dst.register_tag::<Transient>();
        let keep_me = dst.spawn();
        dst.add_component(keep_me, Transient).unwrap();
        dst.add_component(keep_me, Name::new("Overlay")).unwrap();
        let old_entity = dst.spawn();
        dst.add_component(old_entity, Name::new("OldLevel")).unwrap();

        let spawned = spawn_scene(&mut dst, &registry, &sub_doc, &SpawnOptions::replace()).unwrap();
        assert!(dst.is_alive(keep_me));
        assert!(!dst.is_alive(old_entity));
        assert_eq!(spawned.roots.len(), 1);
        assert_eq!(spawned.entity_map.len(), 2);

        // Attach a second additive copy under `keep_me`.
        let attached = spawn_scene(
            &mut dst,
            &registry,
            &sub_doc,
            &SpawnOptions::default().with_parent(keep_me),
        )
        .unwrap();
        assert_eq!(
            dst.get::<crate::scene::Parent>(attached.roots[0]),
            Some(&crate::scene::Parent(keep_me))
        );

        // Future version -> UnsupportedVersion error.
        let future_ron = "(version: 999, entities: [])";
        assert!(matches!(
            SceneDocument::from_ron(future_ron),
            Err(SceneError::UnsupportedVersion {
                found: 999,
                max_supported: SCENE_FORMAT_VERSION,
            })
        ));

        // Duplicate SceneEntityId -> DuplicateSceneEntityId error.
        let dup_doc = SceneDocument {
            version: SCENE_FORMAT_VERSION,
            resources: BTreeMap::new(),
            entities: vec![
                SerializedEntity {
                    id: SceneEntityId(1),
                    parent: None,
                    prefab: None,
                    components: BTreeMap::new(),
                },
                SerializedEntity {
                    id: SceneEntityId(1),
                    parent: None,
                    prefab: None,
                    components: BTreeMap::new(),
                },
            ],
        };
        assert!(matches!(
            spawn_scene(&mut dst, &registry, &dup_doc, &SpawnOptions::default()),
            Err(SceneError::DuplicateSceneEntityId(SceneEntityId(1)))
        ));
    }

    #[test]
    fn phase3_scene_asset_loader_async_schedule_spawns_and_reports_errors() {
        use std::sync::Arc;

        use replicant_assets::{AssetServer, asset_cpu_commit_system, asset_server_update_system};
        use replicant_io::{MemoryBackend, StorageDomain};

        use crate::runtime::{EngineRuntime, poll_io_completions_system};
        use crate::scene::{GlobalTransform, Name, Transform, propagate_transforms_system, spawn_spatial};

        // Author a small scene and serialize it to RON.
        let mut author = World::new();
        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();
        let e = spawn_spatial(&mut author, Transform::from_xyz(3.0, 4.0, 5.0));
        author.add_component(e, Name::new("LoadedNode")).unwrap();
        author.add_component(e, PersistentId::new(42)).unwrap();
        let ron_bytes = save_world_to_ron(&author, &reg, &SaveOptions::default())
            .unwrap()
            .into_bytes();

        // Mount into MemoryBackend and drive via EngineRuntime + inline AssetServer.
        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("levels/stage1.rscene.ron", ron_bytes)
                .unwrap(),
        );
        let mut runtime = EngineRuntime::new(Some(2));
        runtime
            .file_system()
            .mount(StorageDomain::Assets, 0, mem);

        // Swap in an inline AssetServer with SceneAssetLoader for deterministic stepping.
        let mut inline_server = AssetServer::new_inline();
        inline_server.register_loader(SceneAssetLoader::new());
        let ok_handle = inline_server
            .load_str::<SceneAsset>("levels/stage1.rscene.ron")
            .unwrap();
        let missing_handle = inline_server
            .load_str::<SceneAsset>("levels/does_not_exist.rscene.ron")
            .unwrap();
        runtime.world_mut().insert_resource(inline_server);

        let anchor = spawn_spatial(runtime.world_mut(), Transform::from_xyz(10.0, 0.0, 0.0));
        runtime
            .world_mut()
            .add_component(anchor, PendingSceneInstance::new(ok_handle))
            .unwrap();

        let bad_anchor = runtime.world_mut().spawn();
        runtime
            .world_mut()
            .add_component(bad_anchor, PendingSceneInstance::new(missing_handle))
            .unwrap();

        let mut sched = {
            let mut b = runtime.schedule_builder("phase3_scene_load");
            let poll = b.add_system(poll_io_completions_system);
            let upd = b.add_system(asset_server_update_system);
            let commit = b.add_system(asset_cpu_commit_system);
            let spawn = b.add_system(pending_scene_spawn_system);
            let prop = b.add_system(propagate_transforms_system);
            b.before(poll, upd)
                .before(upd, commit)
                .before(commit, spawn)
                .before(spawn, prop);
            b.build().unwrap()
        };

        for _ in 0..3 {
            runtime.step(&mut sched).unwrap();
        }

        // Verify valid scene spawned under `anchor` and inherited anchor's (10, 0, 0) translation.
        assert!(!runtime.world().has::<PendingSceneInstance>(anchor));
        let inst = runtime
            .world()
            .get::<SceneInstance>(anchor)
            .expect("SceneInstance must be attached after load");
        assert_eq!(inst.roots.len(), 1);
        let child = inst.entity_map.resolve_entity(SceneEntityId(42)).unwrap();
        assert_eq!(
            runtime.world().get::<Name>(child).unwrap().as_str(),
            "LoadedNode"
        );
        assert_eq!(
            runtime
                .world()
                .get::<GlobalTransform>(child)
                .unwrap()
                .translation(),
            Vec3::new(13.0, 4.0, 5.0)
        );

        // Verify missing scene attached SceneLoadError.
        assert!(!runtime.world().has::<PendingSceneInstance>(bad_anchor));
        assert!(runtime.world().get::<SceneLoadError>(bad_anchor).is_some());
    }

    #[test]
    fn phase3_asset_refs_discover_deps_and_resolve_mesh_renderer_and_gltf_subscene() {
        use std::collections::HashMap;

        use replicant_assets::{AssetDependency, AssetLoader, AssetPath, AssetServer, LoadContext};
        use replicant_gfx::{DrawPhaseMask, MaterialId, MeshId};
        use replicant_gltf::{
            DecodedNode, DecodedScene, GltfAsset, LoadedGltf, LoadedGltfMesh, LoadedGltfPrimitive,
        };
        use replicant_io::VfsPath;

        use crate::scene::{MeshRenderer, Name, Transform, WorldBounds, spawn_spatial};

        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();

        // Build a synthetic scene containing both RenderAssetBinding and GltfSceneRef.
        let mut src = World::new();
        let mesh_ent = spawn_spatial(&mut src, Transform::from_xyz(1.0, 2.0, 3.0));
        src.add_component(mesh_ent, Name::new("BoundMesh")).unwrap();
        src.add_component(mesh_ent, PersistentId::new(10)).unwrap();
        src.add_component(
            mesh_ent,
            RenderAssetBinding::gltf_primitive("../models/crate.glb", 0, 0)
                .with_tint([0.8, 0.9, 1.0, 1.0])
                .with_layer(2),
        )
        .unwrap();

        let subscene_ent = spawn_spatial(&mut src, Transform::from_xyz(-5.0, 0.0, 0.0));
        src.add_component(subscene_ent, Name::new("EmbeddedGltf"))
            .unwrap();
        src.add_component(subscene_ent, PersistentId::new(20))
            .unwrap();
        src.add_component(subscene_ent, GltfSceneRef::new("../models/crate.glb"))
            .unwrap();

        let ron = save_world_to_ron(&src, &reg, &SaveOptions::default()).unwrap();

        // 1. Verify SceneAssetLoader::discover_dependencies resolves relative paths & deduplicates.
        let loader = SceneAssetLoader::new();
        let load_ctx = LoadContext::new(AssetPath::parse("assets://levels/test.rscene.ron").unwrap());
        let deps = loader
            .discover_dependencies(ron.as_bytes(), &load_ctx)
            .unwrap();
        assert_eq!(deps.len(), 1);
        assert_eq!(
            deps[0],
            AssetDependency::asset::<GltfAsset>(AssetPath::parse("assets://models/crate.glb").unwrap())
        );

        // 2. Insert a synthetic LoadedGltf into AssetServer and spawn_scene_with_assets.
        let expected_mesh = MeshId::new(7, 1);
        let expected_mat = MaterialId::new(11, 1);
        let loaded_gltf = LoadedGltf {
            path: VfsPath::new("models/crate.glb").unwrap(),
            meshes: vec![LoadedGltfMesh {
                name: Some("CrateMesh".to_string()),
                primitives: vec![LoadedGltfPrimitive {
                    mesh: expected_mesh,
                    submesh: 0,
                    material: expected_mat,
                    phases: DrawPhaseMask::OPAQUE,
                }],
            }],
            owned_meshes: vec![expected_mesh],
            owned_materials: vec![expected_mat],
            owned_textures: Vec::new(),
            cameras: Vec::new(),
            lights: Vec::new(),
            nodes: vec![DecodedNode {
                name: Some("CrateNode".to_string()),
                translation: Vec3::new(0.0, 1.0, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
                mesh: Some(0),
                camera: None,
                light: None,
                children: Vec::new(),
            }],
            scenes: vec![DecodedScene {
                name: Some("CrateScene".to_string()),
                roots: vec![0],
            }],
            default_scene: Some(0),
        };

        let mut server = AssetServer::new_inline();
        let gltf_handle = server.add(GltfAsset {
            loaded: loaded_gltf,
        });
        let mut dep_map = HashMap::new();
        dep_map.insert(
            AssetPath::parse("assets://models/crate.glb").unwrap(),
            gltf_handle.clone_untyped(),
        );

        let doc = SceneDocument::from_ron(&ron).unwrap();
        let mut dst = World::new();
        let spawned = spawn_scene_with_assets(
            &mut dst,
            &reg,
            &doc,
            &SpawnOptions::default(),
            &server,
            Some(&dep_map),
            Some(&AssetPath::parse("assets://levels/test.rscene.ron").unwrap()),
        )
        .unwrap();

        // Check RenderAssetBinding resolved to MeshRenderer + WorldBounds + LoadedGltfHandles.
        let dst_mesh = spawned.entity_map.resolve_entity(SceneEntityId(10)).unwrap();
        let mr = dst.get::<MeshRenderer>(dst_mesh).unwrap();
        assert_eq!(mr.mesh, expected_mesh);
        assert_eq!(mr.material, expected_mat);
        assert_eq!(mr.tint, [0.8, 0.9, 1.0, 1.0]);
        assert_eq!(mr.layer, 2);
        assert!(dst.has::<WorldBounds>(dst_mesh));
        assert_eq!(
            dst.get::<LoadedGltfHandles>(dst_mesh).unwrap().0.len(),
            1
        );

        // Check GltfSceneRef spawned glTF children tagged Transient so re-saving does NOT duplicate them.
        let dst_sub = spawned.entity_map.resolve_entity(SceneEntityId(20)).unwrap();
        let sub_children = dst.get::<crate::scene::Children>(dst_sub).unwrap();
        assert_eq!(sub_children.len(), 1);
        assert!(dst.has::<Transient>(sub_children.as_slice()[0]));

        let resaved = save_world(&dst, &reg, &SaveOptions::default()).unwrap();
        assert_eq!(resaved.entities.len(), 2);
    }

    #[test]
    fn phase4_nested_prefabs_merge_overrides_remove_components_and_resave_compactly() {
        use std::sync::Arc;

        use replicant_assets::{AssetServer, asset_cpu_commit_system, asset_server_update_system};
        use replicant_io::{MemoryBackend, StorageDomain};

        use crate::runtime::{EngineRuntime, poll_io_completions_system};
        use crate::scene::{
            GlobalTransform, Name, PointLight, SpotLight, Transform, propagate_transforms_system,
            spawn_spatial,
        };

        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();

        // Level 3 prefab: `bulb.rprefab.ron` (root id=10 with PointLight + SpotLight).
        let mut bulb_world = World::new();
        let bulb = spawn_spatial(&mut bulb_world, Transform::from_xyz(0.0, 1.0, 0.0));
        bulb_world.add_component(bulb, Name::new("Bulb")).unwrap();
        bulb_world
            .add_component(bulb, PersistentId::new(10))
            .unwrap();
        bulb_world
            .add_component(bulb, PointLight::new([1.0, 1.0, 1.0], 10.0, 12.0))
            .unwrap();
        bulb_world
            .add_component(bulb, SpotLight::default())
            .unwrap();
        let bulb_ron = save_prefab_to_ron(&bulb_world, &reg, bulb).unwrap();

        // Level 2 prefab: `lamp_post.rprefab.ron` (root id=1 Pole + child id=2 referencing bulb.rprefab.ron
        // with a field-level override patching PointLight.color).
        let mut color_patch = BTreeMap::new();
        color_patch.insert(
            "color".to_string(),
            to_scene_value(&[1.0_f32, 0.85, 0.6]).unwrap(),
        );
        let lamp_doc = PrefabDocument {
            version: SCENE_FORMAT_VERSION,
            root: SceneEntityId(1),
            entities: vec![
                SerializedEntity {
                    id: SceneEntityId(1),
                    parent: None,
                    prefab: None,
                    components: BTreeMap::from([
                        (TYPE_NAME_NAME.to_string(), to_scene_value("Pole").unwrap()),
                        (
                            TYPE_NAME_TRANSFORM.to_string(),
                            to_scene_value(&Transform::IDENTITY).unwrap(),
                        ),
                    ]),
                },
                SerializedEntity {
                    id: SceneEntityId(2),
                    parent: Some(SceneEntityId(1)),
                    prefab: Some(
                        PrefabRef::new("bulb.rprefab.ron").with_override(
                            PrefabNodeOverride::new(vec![SceneEntityId(10)])
                                .with_set(TYPE_NAME_POINT_LIGHT, SceneValue::Map(color_patch)),
                        ),
                    ),
                    components: BTreeMap::from([(
                        TYPE_NAME_TRANSFORM.to_string(),
                        to_scene_value(&Transform::from_xyz(0.0, 3.0, 0.0)).unwrap(),
                    )]),
                },
            ],
        };
        let lamp_ron = lamp_doc.to_ron_pretty().unwrap();

        // Level 1 scene: `street.rscene.ron` instantiating `lamp_post.rprefab.ron` at (4, 0, -2),
        // overriding nested [2, 10] PointLight.intensity -> 35.0 and removing SpotLight.
        let mut intensity_patch = BTreeMap::new();
        intensity_patch.insert("intensity".to_string(), SceneValue::F64(35.0));
        let street_doc = SceneDocument {
            version: SCENE_FORMAT_VERSION,
            resources: BTreeMap::new(),
            entities: vec![SerializedEntity {
                id: SceneEntityId(100),
                parent: None,
                prefab: Some(
                    PrefabRef::new("../prefabs/lamp_post.rprefab.ron").with_override(
                        PrefabNodeOverride::new(vec![SceneEntityId(2), SceneEntityId(10)])
                            .with_set(TYPE_NAME_POINT_LIGHT, SceneValue::Map(intensity_patch))
                            .with_remove(TYPE_NAME_SPOT_LIGHT),
                    ),
                ),
                components: BTreeMap::from([
                    (
                        TYPE_NAME_NAME.to_string(),
                        to_scene_value("StreetLamp_01").unwrap(),
                    ),
                    (
                        TYPE_NAME_TRANSFORM.to_string(),
                        to_scene_value(&Transform::from_xyz(4.0, 0.0, -2.0)).unwrap(),
                    ),
                ]),
            }],
        };
        let street_ron = street_doc.to_ron_pretty().unwrap();

        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("prefabs/bulb.rprefab.ron", bulb_ron.into_bytes())
                .unwrap()
                .with_file("prefabs/lamp_post.rprefab.ron", lamp_ron.into_bytes())
                .unwrap()
                .with_file("levels/street.rscene.ron", street_ron.into_bytes())
                .unwrap(),
        );

        let mut runtime = EngineRuntime::new(Some(2));
        runtime.file_system().mount(StorageDomain::Assets, 0, mem);

        let mut server = AssetServer::new_inline();
        server.register_loader(SceneAssetLoader::new());
        server.register_loader(PrefabAssetLoader::new());
        let scene_handle = server
            .load_str::<SceneAsset>("levels/street.rscene.ron")
            .unwrap();
        runtime.world_mut().insert_resource(server);

        let anchor = runtime.world_mut().spawn();
        runtime
            .world_mut()
            .add_component(anchor, PendingSceneInstance::new(scene_handle))
            .unwrap();

        let mut sched = {
            let mut b = runtime.schedule_builder("phase4_nested_prefab");
            let poll = b.add_system(poll_io_completions_system);
            let upd = b.add_system(asset_server_update_system);
            let commit = b.add_system(asset_cpu_commit_system);
            let spawn = b.add_system(pending_scene_spawn_system);
            let prop = b.add_system(propagate_transforms_system);
            b.before(poll, upd)
                .before(upd, commit)
                .before(commit, spawn)
                .before(spawn, prop);
            b.build().unwrap()
        };

        for _ in 0..8 {
            runtime.step(&mut sched).unwrap();
        }

        let scene_inst = runtime
            .world()
            .get::<SceneInstance>(anchor)
            .expect("SceneInstance must be spawned after nested prefabs finish loading");
        let lamp_root = scene_inst.entity_map.resolve_entity(SceneEntityId(100)).unwrap();
        assert_eq!(
            runtime.world().get::<Name>(lamp_root).unwrap().as_str(),
            "StreetLamp_01"
        );

        let prefab_inst = runtime
            .world()
            .get::<PrefabInstance>(lamp_root)
            .expect("lamp_root must carry PrefabInstance");
        let bulb_ent = prefab_inst
            .entity_at(&[SceneEntityId(2), SceneEntityId(10)])
            .expect("nested bulb entity must be indexed in node_map");

        // Verify 3-layer field-level merge on PointLight and SpotLight removal.
        let light = runtime.world().get::<PointLight>(bulb_ent).unwrap();
        assert_eq!(light.intensity, 35.0);
        assert_eq!(light.color, [1.0, 0.85, 0.6]);
        assert_eq!(light.range, 12.0);
        assert!(!runtime.world().has::<SpotLight>(bulb_ent));

        // Verify propagated world transform: Pole(4, 0, -2) + LampArm/Bulb(0, 3, 0) = (4, 3, -2).
        assert_eq!(
            runtime
                .world()
                .get::<GlobalTransform>(bulb_ent)
                .unwrap()
                .translation(),
            Vec3::new(4.0, 3.0, -2.0)
        );

        // Verify re-saving the subtree emits a single compact PrefabRef rather than flattening.
        let world_reg = runtime
            .world()
            .resource::<SceneTypeRegistry>()
            .unwrap()
            .clone();
        let resaved = save_world(runtime.world(), &world_reg, &SaveOptions::subtree(lamp_root))
            .unwrap();
        assert_eq!(resaved.entities.len(), 1);
        assert!(resaved.entities[0].prefab.is_some());
        assert_eq!(
            resaved.entities[0].prefab.as_ref().unwrap().overrides.len(),
            1
        );
    }

    #[test]
    fn phase4_prefab_cycle_is_rejected_at_load_and_spawn_time() {
        use std::sync::Arc;

        use replicant_assets::{
            AssetError, AssetPath, AssetServer, GpuUploadContext, LoadState,
        };
        use replicant_io::{FileSystem, IoEvents, MemoryBackend, StorageDomain};

        let doc_a = PrefabDocument {
            version: SCENE_FORMAT_VERSION,
            root: SceneEntityId(1),
            entities: vec![SerializedEntity {
                id: SceneEntityId(1),
                parent: None,
                prefab: Some(PrefabRef::new("b.rprefab.ron")),
                components: BTreeMap::new(),
            }],
        };
        let doc_b = PrefabDocument {
            version: SCENE_FORMAT_VERSION,
            root: SceneEntityId(1),
            entities: vec![SerializedEntity {
                id: SceneEntityId(1),
                parent: None,
                prefab: Some(PrefabRef::new("a.rprefab.ron")),
                components: BTreeMap::new(),
            }],
        };

        // 1. AssetServer / AssetGraph cycle detection during async loading.
        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file(
                    "cycle/a.rprefab.ron",
                    doc_a.to_ron_pretty().unwrap().into_bytes(),
                )
                .unwrap()
                .with_file(
                    "cycle/b.rprefab.ron",
                    doc_b.to_ron_pretty().unwrap().into_bytes(),
                )
                .unwrap(),
        );
        let fs = FileSystem::new();
        fs.mount(StorageDomain::Assets, 0, mem);

        let mut server = AssetServer::new_inline();
        server.register_loader(PrefabAssetLoader::new());
        let h_a = server.load_str::<PrefabAsset>("cycle/a.rprefab.ron").unwrap();
        let mut io_events = IoEvents::new();
        for _ in 0..6 {
            fs.poll_completions(&mut io_events);
            server.update(&fs, &io_events.completions);
            let mut ctx = GpuUploadContext::cpu_only();
            server.commit_gpu(&fs, &mut ctx);
        }
        assert!(matches!(
            server.state(h_a.id()),
            Some(LoadState::Failed(
                AssetError::DependencyCycle(_) | AssetError::DependencyFailed { .. }
            ))
        ));

        // 2. Runtime cycle detection in `spawn_prefab_asset` when synthetic prefabs self-reference.
        let mut server2 = AssetServer::new_inline();
        let self_path = AssetPath::parse("assets://cycle/self.rprefab.ron").unwrap();
        let self_doc = PrefabDocument {
            version: SCENE_FORMAT_VERSION,
            root: SceneEntityId(1),
            entities: vec![SerializedEntity {
                id: SceneEntityId(1),
                parent: None,
                prefab: Some(PrefabRef::new("assets://cycle/self.rprefab.ron")),
                components: BTreeMap::new(),
            }],
        };
        let self_handle = server2.add(PrefabAsset {
            path: self_path.clone(),
            document: self_doc.clone(),
            dependencies: std::collections::HashMap::new(),
        });
        // Point its dependency map at itself so resolve_prefab hits the runtime cycle guard.
        server2
            .assets_mut::<PrefabAsset>()
            .unwrap()
            .get_mut(self_handle.id())
            .unwrap()
            .dependencies
            .insert(self_path, self_handle.clone_untyped());

        let mut world = World::new();
        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();
        let err = spawn_prefab_asset(
            &mut world,
            &reg,
            &server2,
            &self_handle,
            &BTreeMap::new(),
            &[],
            UnknownTypePolicy::Error,
        )
        .unwrap_err();
        assert!(matches!(err, SceneError::PrefabCycle(_)));
    }

    #[test]
    fn phase4_prefab_hot_reload_updates_base_fields_while_preserving_instance_overrides() {
        use std::sync::Arc;

        use replicant_assets::{
            AssetServer, asset_cpu_commit_system, asset_hot_reload_system,
            asset_server_update_system,
        };
        use replicant_io::{MemoryBackend, StorageDomain};

        use crate::runtime::{
            EngineRuntime, poll_file_changes_system, poll_io_completions_system,
        };
        use crate::scene::{Name, PointLight, Transform};

        let make_prefab_ron = |name: &str, intensity: f32, range: f32| {
            let doc = PrefabDocument {
                version: SCENE_FORMAT_VERSION,
                root: SceneEntityId(1),
                entities: vec![SerializedEntity {
                    id: SceneEntityId(1),
                    parent: None,
                    prefab: None,
                    components: BTreeMap::from([
                        (TYPE_NAME_NAME.to_string(), to_scene_value(name).unwrap()),
                        (
                            TYPE_NAME_TRANSFORM.to_string(),
                            to_scene_value(&Transform::IDENTITY).unwrap(),
                        ),
                        (
                            TYPE_NAME_POINT_LIGHT.to_string(),
                            to_scene_value(&PointLight::new([1.0, 1.0, 1.0], intensity, range))
                                .unwrap(),
                        ),
                    ]),
                }],
            };
            doc.to_ron_pretty().unwrap().into_bytes()
        };

        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("prefabs/beacon.rprefab.ron", make_prefab_ron("BeaconV1", 5.0, 12.0))
                .unwrap(),
        );

        let mut runtime = EngineRuntime::new(Some(2));
        runtime
            .file_system()
            .mount(StorageDomain::Assets, 0, mem.clone());

        let mut server = AssetServer::new_inline();
        server.register_loader(PrefabAssetLoader::new());
        let handle = server
            .load_str::<PrefabAsset>("prefabs/beacon.rprefab.ron")
            .unwrap();
        runtime.world_mut().insert_resource(server);

        let mut intensity_override = BTreeMap::new();
        intensity_override.insert("intensity".to_string(), SceneValue::F64(99.0));

        let anchor = runtime.world_mut().spawn();
        runtime
            .world_mut()
            .add_component(
                anchor,
                PendingPrefabInstance::new(handle).with_root_override(
                    TYPE_NAME_POINT_LIGHT,
                    SceneValue::Map(intensity_override),
                ),
            )
            .unwrap();

        let mut sched = {
            let mut b = runtime.schedule_builder("phase4_hot_reload");
            let poll_chg = b.add_system(poll_file_changes_system);
            let hot = b.add_system(asset_hot_reload_system);
            let poll_io = b.add_system(poll_io_completions_system);
            let upd = b.add_system(asset_server_update_system);
            let commit = b.add_system(asset_cpu_commit_system);
            let spawn = b.add_system(pending_prefab_spawn_system);
            let reload = b.add_system(prefab_hot_reload_system);
            b.before(poll_chg, hot)
                .before(hot, upd)
                .before(poll_io, upd)
                .before(upd, commit)
                .before(commit, spawn)
                .before(spawn, reload);
            b.build().unwrap()
        };

        for _ in 0..4 {
            runtime.step(&mut sched).unwrap();
        }

        let spawned_root = runtime
            .world()
            .get::<crate::scene::Children>(anchor)
            .unwrap()
            .as_slice()[0];
        assert_eq!(
            runtime.world().get::<Name>(spawned_root).unwrap().as_str(),
            "BeaconV1"
        );
        let light_v1 = *runtime.world().get::<PointLight>(spawned_root).unwrap();
        assert_eq!(light_v1.intensity, 99.0);
        assert_eq!(light_v1.range, 12.0);

        // Edit the prefab on disk: rename to BeaconV2 and bump range to 40.0 (base intensity = 1.0).
        mem.write_and_notify(
            "prefabs/beacon.rprefab.ron",
            make_prefab_ron("BeaconV2", 1.0, 40.0),
        )
        .unwrap();

        for _ in 0..4 {
            runtime.step(&mut sched).unwrap();
        }

        // Same live Entity handle, updated base fields, AND preserved instance override!
        assert_eq!(
            runtime.world().get::<Name>(spawned_root).unwrap().as_str(),
            "BeaconV2"
        );
        let light_v2 = *runtime.world().get::<PointLight>(spawned_root).unwrap();
        assert_eq!(light_v2.range, 40.0);
        assert_eq!(light_v2.intensity, 99.0);
    }

    #[test]
    fn save_world_captures_live_prefab_instance_root_and_child_edits() {
        use std::collections::HashMap;

        use cerberus::ecs::World;
        use glam::Vec3;
        use replicant_assets::{AssetPath, AssetServer};

        use crate::scene::{Name, Transform};

        let mut world = World::new();
        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();
        world.insert_resource(reg.clone());

        let mut server = AssetServer::new();
        server.register_asset::<PrefabAsset>();

        let base_pos = Vec3::new(-6.0, 1.0, 0.0);
        let moved_pos = Vec3::new(3.5, -2.0, 0.0);

        let prefab_doc = PrefabDocument {
            version: SCENE_FORMAT_VERSION,
            root: SceneEntityId(1),
            entities: vec![
                SerializedEntity {
                    id: SceneEntityId(1),
                    parent: None,
                    prefab: None,
                    components: BTreeMap::from([
                        (
                            TYPE_NAME_NAME.to_string(),
                            to_scene_value(&Name::new("Froind")).unwrap(),
                        ),
                        (
                            TYPE_NAME_TRANSFORM.to_string(),
                            to_scene_value(&Transform::from_translation(base_pos)).unwrap(),
                        ),
                    ]),
                },
                SerializedEntity {
                    id: SceneEntityId(2),
                    parent: Some(SceneEntityId(1)),
                    prefab: None,
                    components: BTreeMap::from([(
                        TYPE_NAME_NAME.to_string(),
                        to_scene_value(&Name::new("BodyCollider")).unwrap(),
                    )]),
                },
            ],
        };

        let prefab_path = AssetPath::assets("prefabs/froind.rprefab.ron").unwrap();
        let handle = server.add(PrefabAsset {
            path: prefab_path.clone(),
            document: prefab_doc,
            dependencies: HashMap::new(),
        });
        world.insert_resource(server);

        let empty_overrides = BTreeMap::new();
        let (inst_a, inst_b) = {
            let server = world.remove_resource::<AssetServer>().unwrap();
            let a = spawn_prefab_asset(
                &mut world,
                &reg,
                &server,
                &handle,
                &empty_overrides,
                &[],
                UnknownTypePolicy::Error,
            )
            .unwrap();
            let b = spawn_prefab_asset(
                &mut world,
                &reg,
                &server,
                &handle,
                &empty_overrides,
                &[],
                UnknownTypePolicy::Error,
            )
            .unwrap();
            world.insert_resource(server);
            (a, b)
        };

        // Mutate live ECS components directly on the second instance without touching PrefabInstance.
        world.get_mut::<Transform>(inst_b.root).unwrap().translation = moved_pos;
        let child_b = inst_b.node_map[&vec![SceneEntityId(2)]];
        *world.get_mut::<Name>(child_b).unwrap() = Name::new("CustomCollider");

        let saved = save_world(&world, &reg, &SaveOptions::default()).unwrap();
        assert_eq!(saved.entities.len(), 2);

        // First instance matches the base prefab: no overrides emitted.
        assert!(saved.entities[0].components.is_empty());
        assert!(
            saved.entities[0]
                .prefab
                .as_ref()
                .unwrap()
                .overrides
                .is_empty()
        );

        // Second instance emits only the changed Transform.translation and child Name.
        let second_tf_patch = saved.entities[1]
            .components
            .get(TYPE_NAME_TRANSFORM)
            .expect("moved prefab instance must emit a Transform override");
        assert!(
            matches!(second_tf_patch, SceneValue::Map(m) if m.len() == 1 && m.contains_key("translation")),
            "expected compact translation-only patch, got {second_tf_patch:?}"
        );
        let second_overrides = &saved.entities[1].prefab.as_ref().unwrap().overrides;
        assert_eq!(second_overrides.len(), 1);
        assert_eq!(second_overrides[0].target, vec![SceneEntityId(2)]);
        assert!(second_overrides[0].set.contains_key(TYPE_NAME_NAME));

        // Respawn from the saved document (like Play mode / editor restart) and verify positions.
        let server = world.remove_resource::<AssetServer>().unwrap();
        let mut deps = HashMap::new();
        deps.insert(prefab_path, handle.untyped().clone());
        let respawned = spawn_scene_with_assets(
            &mut world,
            &reg,
            &saved,
            &SpawnOptions::replace(),
            &server,
            Some(&deps),
            None,
        )
        .unwrap();
        world.insert_resource(server);

        let _ = inst_a;
        assert_eq!(respawned.roots.len(), 2);
        let r0_pos = world.get::<Transform>(respawned.roots[0]).unwrap().translation;
        let r1_pos = world.get::<Transform>(respawned.roots[1]).unwrap().translation;
        assert_eq!(r0_pos, base_pos);
        assert_eq!(r1_pos, moved_pos);

        let r1_inst = world.get::<PrefabInstance>(respawned.roots[1]).unwrap();
        let r1_child = r1_inst.entity_at(&[SceneEntityId(2)]).unwrap();
        assert_eq!(
            world.get::<Name>(r1_child).unwrap().as_str(),
            "CustomCollider"
        );
    }

    #[test]
    fn audio_world_settings_round_trips_in_scene_document() {
        use replicant_audio::AudioWorldSettings;

        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();

        let expected = AudioWorldSettings {
            units_per_meter: 100.0,
            speed_of_sound: 340.0,
            doppler_factor: 0.5,
        };

        let mut src = World::new();
        src.insert_resource(expected);

        let ron = save_world_to_ron(&src, &reg, &SaveOptions::default()).unwrap();
        assert!(ron.contains(crate::audio::TYPE_NAME_AUDIO_WORLD_SETTINGS));

        let mut dst = World::new();
        spawn_scene_from_ron(&mut dst, &reg, &ron, &SpawnOptions::replace()).unwrap();
        assert_eq!(dst.resource::<AudioWorldSettings>().copied(), Some(expected));
    }

    #[test]
    fn audio_source_dependencies_discovered_for_clip_stream_and_cue() {
        use replicant_assets::{AssetDependency, AssetLoader, AssetPath, LoadContext};

        use crate::audio::{AudioClipAsset, AudioSource, AudioStreamAsset, SoundCueAsset};

        let mut reg = SceneTypeRegistry::new();
        register_builtin_scene_types(&mut reg).unwrap();

        let mut world = World::new();
        let clip_ent = world.spawn();
        world
            .add_component(clip_ent, AudioSource::new("../audio/jump.wav"))
            .unwrap();
        // Duplicate clip path should be deduplicated.
        let clip_dup_ent = world.spawn();
        world
            .add_component(clip_dup_ent, AudioSource::new("../audio/jump.wav"))
            .unwrap();
        let stream_ent = world.spawn();
        world
            .add_component(
                stream_ent,
                AudioSource::new("../audio/bgm.ogg").with_streaming(true),
            )
            .unwrap();
        let cue_ent = world.spawn();
        world
            .add_component(cue_ent, AudioSource::new("../audio/footstep.rcue.ron"))
            .unwrap();
        let empty_ent = world.spawn();
        world.add_component(empty_ent, AudioSource::new("")).unwrap();

        let ron = save_world_to_ron(&world, &reg, &SaveOptions::default()).unwrap();
        let loader = SceneAssetLoader::new();
        let ctx = LoadContext::new(AssetPath::parse("assets://levels/audio_test.rscene.ron").unwrap());
        let deps = loader.discover_dependencies(ron.as_bytes(), &ctx).unwrap();

        assert_eq!(deps.len(), 3);
        assert!(deps.contains(&AssetDependency::asset::<AudioClipAsset>(
            AssetPath::parse("assets://audio/jump.wav").unwrap()
        )));
        assert!(deps.contains(&AssetDependency::asset::<AudioStreamAsset>(
            AssetPath::parse("assets://audio/bgm.ogg").unwrap()
        )));
        assert!(deps.contains(&AssetDependency::asset::<SoundCueAsset>(
            AssetPath::parse("assets://audio/footstep.rcue.ron").unwrap()
        )));
    }
}
