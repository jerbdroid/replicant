//! ECS scene serialization and prefab foundation.
//!
//! Phase 1 primitives:
//! - [`SceneValue`], [`to_scene_value`], [`from_scene_value`]: format-agnostic `serde` IR with
//!   recursive field-level patching (`SceneValue::merge_patch`) and RON / binary wire support.
//! - [`SceneEntityId`], [`PersistentId`], [`Transient`], [`EntityMap`], [`SerializeContext`],
//!   [`DeserializeContext`], and scoped `entity_serde` helpers for stable cross-entity references.
//! - [`SceneTypeRegistry`]: explicit canonical-name registry for ECS components, `cerberus`
//!   virtual-combo tags, and singleton resources.

pub mod entity_map;
pub mod error;
pub mod registry;
pub mod value;

pub use entity_map::{
    DeserializeContext, EntityMap, PersistentId, SceneEntityId, SerializeContext, Transient,
    entity_serde, option_entity_serde, vec_entity_serde, with_active_entity_map,
};
pub use error::SceneError;
pub use registry::{
    ComponentRegistration, DeserializeComponentFn, DeserializeResourceFn, RemapComponentEntitiesFn,
    RemoveComponentFn, ResourceRegistration, SceneTypeRegistry, SerializeComponentFn,
    SerializeResourceFn, UnknownTypePolicy,
};
pub use value::{SceneValue, from_scene_value, to_scene_value};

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
}
