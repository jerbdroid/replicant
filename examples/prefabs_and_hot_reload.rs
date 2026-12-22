//! End-to-end example demonstrating Reusable Prefabs, 3-Level Nested Prefabs, Field-Level
//! Overrides, Component Removals, Compact Diff Re-Saving, and Live Prefab Hot-Reload.
//!
//! Asset hierarchy mounted in-memory:
//! - `assets://prefabs/bulb.rprefab.ron`        (PointLight + SpotLight)
//! - `assets://prefabs/street_lamp.rprefab.ron` (Pole + nested `bulb.rprefab.ron` with warm tint)
//! - `assets://levels/plaza.rscene.ron`         (Two street lamps; lamp #2 overrides nested bulb
//!                                               intensity and removes its SpotLight)
//! - `assets://prefabs/beacon.rprefab.ron`      (Live hot-reload demo preserving instance overrides)
//!
//! Run with Cargo:
//!   cargo run --example prefabs_and_hot_reload
//!
//! Run with Bazel:
//!   bazel run //:prefabs_and_hot_reload_example

use std::collections::BTreeMap;
use std::sync::Arc;

use replicant::assets::{
    AssetServer, asset_cpu_commit_system, asset_hot_reload_system, asset_server_update_system,
};
use replicant::cerberus::ecs::World;
use replicant::glam::Vec3;
use replicant::io::{MemoryBackend, StorageDomain};
use replicant::scene::{
    Children, GlobalTransform, Name, PendingPrefabInstance, PendingSceneInstance, PersistentId,
    PointLight, PrefabAsset, PrefabAssetLoader, PrefabDocument, PrefabInstance,
    PrefabNodeOverride, PrefabRef, SCENE_FORMAT_VERSION, SaveOptions, SceneAsset,
    SceneAssetLoader, SceneDocument, SceneEntityId, SceneInstance, SceneTypeRegistry, SceneValue,
    SerializedEntity, SpotLight, TYPE_NAME_NAME, TYPE_NAME_POINT_LIGHT, TYPE_NAME_SPOT_LIGHT,
    TYPE_NAME_TRANSFORM, Transform, pending_prefab_spawn_system, pending_scene_spawn_system,
    prefab_hot_reload_system, propagate_transforms_system, register_builtin_scene_types,
    save_prefab_to_ron, save_world_to_ron, spawn_spatial, to_scene_value,
};
use replicant::{
    EngineRuntime, poll_file_changes_system, poll_io_completions_system,
};

fn build_bulb_prefab(reg: &SceneTypeRegistry) -> Vec<u8> {
    let mut world = World::new();
    let bulb = spawn_spatial(&mut world, Transform::from_xyz(0.0, 1.0, 0.0));
    world.add_component(bulb, Name::new("Bulb")).unwrap();
    world.add_component(bulb, PersistentId::new(10)).unwrap();
    world
        .add_component(bulb, PointLight::new([1.0, 1.0, 1.0], 10.0, 12.0))
        .unwrap();
    world
        .add_component(bulb, SpotLight::default())
        .unwrap();
    save_prefab_to_ron(&world, reg, bulb)
        .expect("serialize bulb prefab")
        .into_bytes()
}

fn build_street_lamp_prefab() -> Vec<u8> {
    let mut warm_color = BTreeMap::new();
    warm_color.insert(
        "color".to_string(),
        to_scene_value(&[1.0_f32, 0.85, 0.6]).unwrap(),
    );

    let doc = PrefabDocument {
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
                            .with_set(TYPE_NAME_POINT_LIGHT, SceneValue::Map(warm_color)),
                    ),
                ),
                components: BTreeMap::from([(
                    TYPE_NAME_TRANSFORM.to_string(),
                    to_scene_value(&Transform::from_xyz(0.0, 3.0, 0.0)).unwrap(),
                )]),
            },
        ],
    };
    doc.to_ron_pretty().unwrap().into_bytes()
}

fn build_plaza_scene() -> Vec<u8> {
    let mut bright_intensity = BTreeMap::new();
    bright_intensity.insert("intensity".to_string(), SceneValue::F64(35.0));

    let doc = SceneDocument {
        version: SCENE_FORMAT_VERSION,
        resources: BTreeMap::new(),
        entities: vec![
            // Lamp 1: default street lamp at (-4, 0, 0).
            SerializedEntity {
                id: SceneEntityId(100),
                parent: None,
                prefab: Some(PrefabRef::new("../prefabs/street_lamp.rprefab.ron")),
                components: BTreeMap::from([
                    (
                        TYPE_NAME_NAME.to_string(),
                        to_scene_value("PlazaLamp_West").unwrap(),
                    ),
                    (
                        TYPE_NAME_TRANSFORM.to_string(),
                        to_scene_value(&Transform::from_xyz(-4.0, 0.0, 0.0)).unwrap(),
                    ),
                ]),
            },
            // Lamp 2: street lamp at (+4, 0, -2) with a 2-level nested override on [2, 10]
            // boosting PointLight.intensity to 35.0 and removing SpotLight.
            SerializedEntity {
                id: SceneEntityId(101),
                parent: None,
                prefab: Some(
                    PrefabRef::new("../prefabs/street_lamp.rprefab.ron").with_override(
                        PrefabNodeOverride::new(vec![SceneEntityId(2), SceneEntityId(10)])
                            .with_set(TYPE_NAME_POINT_LIGHT, SceneValue::Map(bright_intensity))
                            .with_remove(TYPE_NAME_SPOT_LIGHT),
                    ),
                ),
                components: BTreeMap::from([
                    (
                        TYPE_NAME_NAME.to_string(),
                        to_scene_value("PlazaLamp_East").unwrap(),
                    ),
                    (
                        TYPE_NAME_TRANSFORM.to_string(),
                        to_scene_value(&Transform::from_xyz(4.0, 0.0, -2.0)).unwrap(),
                    ),
                ]),
            },
        ],
    };
    doc.to_ron_pretty().unwrap().into_bytes()
}

fn build_beacon_prefab(name: &str, base_intensity: f32, range: f32) -> Vec<u8> {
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
                    to_scene_value(&Transform::from_xyz(0.0, 2.0, 0.0)).unwrap(),
                ),
                (
                    TYPE_NAME_POINT_LIGHT.to_string(),
                    to_scene_value(&PointLight::new([0.3, 0.8, 1.0], base_intensity, range))
                        .unwrap(),
                ),
            ]),
        }],
    };
    doc.to_ron_pretty().unwrap().into_bytes()
}

fn main() {
    println!("=== Replicant Nested Prefabs & Live Hot-Reload Example ===\n");

    let mut author_reg = SceneTypeRegistry::new();
    register_builtin_scene_types(&mut author_reg).unwrap();

    // Mount all scene & prefab assets into an in-memory VFS backend.
    let mem = Arc::new(
        MemoryBackend::new_read_only()
            .with_file("prefabs/bulb.rprefab.ron", build_bulb_prefab(&author_reg))
            .unwrap()
            .with_file("prefabs/street_lamp.rprefab.ron", build_street_lamp_prefab())
            .unwrap()
            .with_file("levels/plaza.rscene.ron", build_plaza_scene())
            .unwrap()
            .with_file(
                "prefabs/beacon.rprefab.ron",
                build_beacon_prefab("BeaconV1", 5.0, 12.0),
            )
            .unwrap(),
    );

    let mut runtime = EngineRuntime::new(Some(2));
    runtime
        .file_system()
        .mount(StorageDomain::Assets, 0, mem.clone());

    // Use inline AssetServer for deterministic single-process stepping in this CLI demo.
    let mut server = AssetServer::new_inline();
    server.register_loader(SceneAssetLoader::new());
    server.register_loader(PrefabAssetLoader::new());

    let plaza_handle = server
        .load_str::<SceneAsset>("levels/plaza.rscene.ron")
        .unwrap();
    let beacon_handle = server
        .load_str::<PrefabAsset>("prefabs/beacon.rprefab.ron")
        .unwrap();
    runtime.world_mut().insert_resource(server);

    // Request async scene spawn + async standalone prefab spawn with a root override.
    let plaza_anchor = runtime.world_mut().spawn();
    runtime
        .world_mut()
        .add_component(plaza_anchor, PendingSceneInstance::new(plaza_handle))
        .unwrap();

    let mut beacon_override = BTreeMap::new();
    beacon_override.insert("intensity".to_string(), SceneValue::F64(99.0));
    let beacon_anchor = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 5.0));
    runtime
        .world_mut()
        .add_component(
            beacon_anchor,
            PendingPrefabInstance::new(beacon_handle).with_root_override(
                TYPE_NAME_POINT_LIGHT,
                SceneValue::Map(beacon_override),
            ),
        )
        .unwrap();

    // Build a full Cerberus frame schedule wiring I/O, hot-reload, AssetServer, spawning, and transforms.
    let mut schedule = {
        let mut b = runtime.schedule_builder("prefab_demo_frame");
        let poll_changes = b.add_system(poll_file_changes_system);
        let hot_reload = b.add_system(asset_hot_reload_system);
        let poll_io = b.add_system(poll_io_completions_system);
        let asset_update = b.add_system(asset_server_update_system);
        let asset_commit = b.add_system(asset_cpu_commit_system);
        let spawn_scenes = b.add_system(pending_scene_spawn_system);
        let spawn_prefabs = b.add_system(pending_prefab_spawn_system);
        let prefab_reload = b.add_system(prefab_hot_reload_system);
        let propagate = b.add_system(propagate_transforms_system);

        b.before(poll_changes, hot_reload)
            .before(hot_reload, asset_update)
            .before(poll_io, asset_update)
            .before(asset_update, asset_commit)
            .before(asset_commit, spawn_scenes)
            .before(asset_commit, spawn_prefabs)
            .before(spawn_scenes, prefab_reload)
            .before(spawn_prefabs, prefab_reload)
            .before(prefab_reload, propagate);
        b.build().unwrap()
    };

    // Pump frames until transitive nested prefabs and the plaza scene finish loading & spawning.
    for _ in 0..8 {
        runtime.step(&mut schedule).unwrap();
    }

    // 1. Inspect the 3-level nested prefab instances in Plaza.
    let plaza = runtime
        .world()
        .get::<SceneInstance>(plaza_anchor)
        .expect("plaza scene spawned");
    for (label, id) in [("West", SceneEntityId(100)), ("East", SceneEntityId(101))] {
        let lamp_root = plaza.entity_map.resolve_entity(id).unwrap();
        let name = runtime.world().get::<Name>(lamp_root).unwrap().as_str();
        let prefab_inst = runtime.world().get::<PrefabInstance>(lamp_root).unwrap();
        let bulb = prefab_inst
            .entity_at(&[SceneEntityId(2), SceneEntityId(10)])
            .unwrap();
        let light = runtime.world().get::<PointLight>(bulb).unwrap();
        let has_spot = runtime.world().has::<SpotLight>(bulb);
        let bulb_world_pos = runtime
            .world()
            .get::<GlobalTransform>(bulb)
            .unwrap()
            .translation();

        println!(
            "[{label}] {name}: bulb_world_pos={bulb_world_pos:?}, color={:?}, intensity={}, range={}, has_spot={has_spot}",
            light.color, light.intensity, light.range
        );
    }

    // 2. Re-save PlazaLamp_East to verify compact PrefabRef diff preservation.
    let east_root = plaza.entity_map.resolve_entity(SceneEntityId(101)).unwrap();
    let world_reg = runtime
        .world()
        .resource::<SceneTypeRegistry>()
        .unwrap()
        .clone();
    let resaved_east = save_world_to_ron(
        runtime.world(),
        &world_reg,
        &SaveOptions::subtree(east_root),
    )
    .unwrap();
    println!("\nCompact re-saved PrefabRef for PlazaLamp_East:\n{resaved_east}\n");

    // 3. Trigger live hot-reload on `prefabs/beacon.rprefab.ron`.
    let beacon_root = runtime
        .world()
        .get::<Children>(beacon_anchor)
        .unwrap()
        .as_slice()[0];
    let before_name = runtime.world().get::<Name>(beacon_root).unwrap().0.clone();
    let before_light = *runtime.world().get::<PointLight>(beacon_root).unwrap();
    println!(
        "Before hot-reload: entity={beacon_root:?}, name={before_name:?}, range={}, intensity={} (overridden)",
        before_light.range, before_light.intensity
    );

    mem.write_and_notify(
        "prefabs/beacon.rprefab.ron",
        build_beacon_prefab("BeaconV2_LED", 2.0, 45.0),
    )
    .unwrap();
    for _ in 0..4 {
        runtime.step(&mut schedule).unwrap();
    }

    let after_name = runtime.world().get::<Name>(beacon_root).unwrap().0.clone();
    let after_light = *runtime.world().get::<PointLight>(beacon_root).unwrap();
    let after_pos = runtime
        .world()
        .get::<GlobalTransform>(beacon_root)
        .unwrap()
        .translation();
    println!(
        "After hot-reload:  entity={beacon_root:?}, name={after_name:?}, range={}, intensity={} (override preserved!), world_pos={after_pos:?}",
        after_light.range, after_light.intensity
    );
    assert_eq!(after_name, "BeaconV2_LED");
    assert_eq!(after_light.range, 45.0);
    assert_eq!(after_light.intensity, 99.0);
    assert_eq!(after_pos, Vec3::new(0.0, 2.0, 5.0));
}
