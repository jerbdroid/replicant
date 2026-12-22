//! End-to-end example demonstrating ECS World Serialization & Save/Load in Replicant:
//!
//! - Custom gameplay components, `cerberus` virtual-combo ZST tags, and singleton resources
//!   registered on [`SceneTypeRegistry`].
//! - Cross-entity [`Entity`] references serialized as stable [`SceneEntityId`]s via
//!   `#[serde(with = "entity_serde")]` and `#[serde(with = "option_entity_serde")]`.
//! - Automatic exclusion of [`Transient`] subtrees (e.g., debug gizmos / HUD anchors).
//! - Atomic persistence to `StorageDomain::SaveData` via `replicant_io::FileSystem`, followed by
//!   `SpawnMode::Replace` reload into a fresh [`EngineRuntime`] and full transform + lighting
//!   propagation.
//!
//! Run with Cargo:
//!   cargo run --example scene_serialization
//!
//! Run with Bazel:
//!   bazel run //:scene_serialization_example

use std::sync::Arc;

use replicant::cerberus::ecs::Entity;
use replicant::glam::{Quat, Vec3};
use replicant::io::{
    IoEvents, IoPayload, IoRequest, MemoryBackend, StorageDomain, VfsPath,
};
use replicant::scene::{
    Camera, DirectionalLight, FrameLightingStaging, GlobalTransform, Name, PersistentId,
    PointLight, SaveOptions, SceneEnvironment, SceneTypeRegistry, SkyboxMode, SpawnOptions,
    Transform, Transient, entity_serde, extract_lighting_system, option_entity_serde,
    propagate_transforms_system, save_world_to_ron, set_parent, spawn_scene_from_ron,
    spawn_spatial,
};
use replicant::EngineRuntime;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Health {
    current: i32,
    max: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct PatrolTarget {
    #[serde(with = "entity_serde")]
    target: Entity,
    #[serde(with = "option_entity_serde")]
    fallback: Option<Entity>,
    speed: f32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct EnemyTag;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct LevelConfig {
    name: String,
    difficulty: u8,
}

fn register_game_types(registry: &mut SceneTypeRegistry) {
    registry
        .register::<Health>("demo::Health")
        .expect("register Health")
        .register::<PatrolTarget>("demo::PatrolTarget")
        .expect("register PatrolTarget")
        .register_tag::<EnemyTag>("demo::EnemyTag")
        .expect("register EnemyTag")
        .register_resource::<LevelConfig>("demo::LevelConfig")
        .expect("register LevelConfig");
}

fn main() {
    println!("=== Replicant Scene Serialization Example ===\n");

    // 1. Build a source world with built-in scene components + custom gameplay types.
    let mut src_rt = EngineRuntime::new(Some(2));
    {
        let reg = src_rt
            .world_mut()
            .resource_mut::<SceneTypeRegistry>()
            .expect("SceneTypeRegistry resource");
        register_game_types(reg);
    }

    let (orig_hero, orig_guard, orig_waypoint) = {
        let world = src_rt.world_mut();
        world.register_tag::<EnemyTag>();
        world.insert_resource(LevelConfig {
            name: "Sector 7 Courtyard".to_string(),
            difficulty: 2,
        });
        *world.resource_mut::<SceneEnvironment>().unwrap() = SceneEnvironment {
            skybox: SkyboxMode::ProceduralSky {
                zenith_color: [0.08, 0.18, 0.45],
                horizon_color: [0.55, 0.68, 0.85],
                ground_color: [0.12, 0.11, 0.10],
                sun_disk_size: 0.018,
                sun_disk_intensity: 14.0,
            },
            exposure: 1.15,
            ambient_intensity: 0.4,
            ..SceneEnvironment::default()
        };

        // Main camera.
        let cam = spawn_spatial(
            world,
            Transform::from_xyz(0.0, 5.0, 12.0).looking_at(Vec3::ZERO, Vec3::Y),
        );
        world.add_component(cam, Name::new("MainCamera")).unwrap();
        world.add_component(cam, PersistentId::new(1)).unwrap();
        world
            .add_component(
                cam,
                Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 200.0),
            )
            .unwrap();

        // Directional sun light.
        let sun = spawn_spatial(
            world,
            Transform::IDENTITY.looking_at(Vec3::new(-1.0, -2.0, -0.5), Vec3::Y),
        );
        world.add_component(sun, Name::new("Sun")).unwrap();
        world
            .add_component(sun, DirectionalLight::new([1.0, 0.96, 0.9], 4.0))
            .unwrap();

        // Hero + attached torch light child.
        let hero = spawn_spatial(world, Transform::from_xyz(2.0, 0.0, 0.0));
        world.add_component(hero, Name::new("Hero")).unwrap();
        world.add_component(hero, PersistentId::new(10)).unwrap();
        world
            .add_component(
                hero,
                Health {
                    current: 85,
                    max: 100,
                },
            )
            .unwrap();

        let torch = spawn_spatial(world, Transform::from_xyz(0.5, 1.5, 0.0));
        world.add_component(torch, Name::new("HeroTorch")).unwrap();
        world
            .add_component(torch, PointLight::new([1.0, 0.7, 0.3], 16.0, 10.0))
            .unwrap();
        set_parent(world, torch, hero).unwrap();

        // Waypoint + enemy guard targeting Hero with fallback to Waypoint.
        let waypoint = spawn_spatial(world, Transform::from_xyz(-6.0, 0.0, -4.0));
        world
            .add_component(waypoint, Name::new("PatrolWaypoint"))
            .unwrap();
        world
            .add_component(waypoint, PersistentId::new(20))
            .unwrap();

        let guard = spawn_spatial(
            world,
            Transform::from_xyz(-4.0, 0.0, 2.0)
                .with_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_4)),
        );
        world.add_component(guard, Name::new("Sentinel")).unwrap();
        world.add_component(guard, PersistentId::new(30)).unwrap();
        world
            .add_component(
                guard,
                Health {
                    current: 150,
                    max: 150,
                },
            )
            .unwrap();
        world.add_component(guard, EnemyTag).unwrap();
        world
            .add_component(
                guard,
                PatrolTarget {
                    target: hero,
                    fallback: Some(waypoint),
                    speed: 3.5,
                },
            )
            .unwrap();

        // Transient debug gizmo subtree (must be excluded from the save file).
        let gizmo = spawn_spatial(world, Transform::from_xyz(99.0, 99.0, 99.0));
        world.add_component(gizmo, Name::new("DebugGizmo")).unwrap();
        world.add_component(gizmo, Transient).unwrap();
        let gizmo_axis = spawn_spatial(world, Transform::from_xyz(1.0, 0.0, 0.0));
        world
            .add_component(gizmo_axis, Name::new("DebugAxisX"))
            .unwrap();
        set_parent(world, gizmo_axis, gizmo).unwrap();

        (hero, guard, waypoint)
    };

    // 2. Serialize to RON and write atomically to SaveData VFS.
    let src_reg = src_rt
        .world()
        .resource::<SceneTypeRegistry>()
        .unwrap()
        .clone();
    let ron_text = save_world_to_ron(src_rt.world(), &src_reg, &SaveOptions::default())
        .expect("save world to RON");

    println!("Serialized scene ({} bytes of RON):\n{}\n", ron_text.len(), ron_text);
    assert!(!ron_text.contains("DebugGizmo"));

    let save_backend = Arc::new(MemoryBackend::new());
    src_rt
        .file_system()
        .mount(StorageDomain::SaveData, 0, save_backend.clone());

    let save_path = VfsPath::new("slot1/courtyard.rscene.ron").unwrap();
    let write_handle = src_rt.file_system().submit(IoRequest::write_atomic(
        StorageDomain::SaveData,
        save_path.clone(),
        ron_text.into_bytes(),
    ));
    let mut io_events = IoEvents::new();
    src_rt.file_system().poll_completions(&mut io_events);
    assert!(io_events
        .completions
        .iter()
        .any(|c| c.handle == write_handle && matches!(c.result, Ok(IoPayload::Written { .. }))));
    println!("Wrote save://slot1/courtyard.rscene.ron atomically.");

    // 3. Read back from SaveData VFS and load into a brand-new EngineRuntime with SpawnMode::Replace.
    let mut dst_rt = EngineRuntime::new(Some(2));
    dst_rt
        .file_system()
        .mount(StorageDomain::SaveData, 0, save_backend);
    {
        let reg = dst_rt
            .world_mut()
            .resource_mut::<SceneTypeRegistry>()
            .unwrap();
        register_game_types(reg);
    }

    // Create a Transient HUD anchor and an old non-transient entity to demonstrate Replace mode.
    let hud_anchor = dst_rt.world_mut().spawn();
    dst_rt.world_mut().add_component(hud_anchor, Transient).unwrap();
    dst_rt
        .world_mut()
        .add_component(hud_anchor, Name::new("PersistentHud"))
        .unwrap();
    let stale_prop = dst_rt.world_mut().spawn();
    dst_rt
        .world_mut()
        .add_component(stale_prop, Name::new("OldLevelProp"))
        .unwrap();

    let read_handle = dst_rt.file_system().submit(IoRequest::read_all(
        StorageDomain::SaveData,
        save_path,
    ));
    io_events.completions.clear();
    dst_rt.file_system().poll_completions(&mut io_events);
    let loaded_bytes = io_events
        .completions
        .into_iter()
        .find_map(|c| {
            if c.handle == read_handle {
                match c.result {
                    Ok(IoPayload::Bytes(b)) => Some(b),
                    _ => None,
                }
            } else {
                None
            }
        })
        .expect("read back saved scene bytes");
    let loaded_ron = String::from_utf8(loaded_bytes).expect("valid UTF-8 RON");

    let dst_reg = dst_rt
        .world()
        .resource::<SceneTypeRegistry>()
        .unwrap()
        .clone();
    let spawned = spawn_scene_from_ron(
        dst_rt.world_mut(),
        &dst_reg,
        &loaded_ron,
        &SpawnOptions::replace(),
    )
    .expect("spawn scene from RON");

    // 4. Step transform propagation & lighting extraction in the new runtime.
    let mut sched = {
        let mut b = dst_rt.schedule_builder("post_load_frame");
        let prop = b.add_system(propagate_transforms_system);
        let light = b.add_system(extract_lighting_system);
        b.before(prop, light);
        b.build().unwrap()
    };
    dst_rt.step(&mut sched).unwrap();

    let new_hero = spawned
        .entity_map
        .resolve_entity(replicant::SceneEntityId(10))
        .unwrap();
    let new_waypoint = spawned
        .entity_map
        .resolve_entity(replicant::SceneEntityId(20))
        .unwrap();
    let new_guard = spawned
        .entity_map
        .resolve_entity(replicant::SceneEntityId(30))
        .unwrap();

    let patrol = dst_rt.world().get::<PatrolTarget>(new_guard).unwrap();
    let torch_entity = dst_rt
        .world()
        .get::<replicant::Children>(new_hero)
        .unwrap()
        .as_slice()[0];
    let torch_world_pos = dst_rt
        .world()
        .get::<GlobalTransform>(torch_entity)
        .unwrap()
        .translation();
    let level_cfg = dst_rt.world().resource::<LevelConfig>().unwrap();
    let lighting = dst_rt.world().resource::<FrameLightingStaging>().unwrap();

    println!("\n=== Restored World Summary ===");
    println!(
        "Replace mode kept Transient HUD ({}) and removed old prop ({}).",
        dst_rt.world().is_alive(hud_anchor),
        !dst_rt.world().is_alive(stale_prop)
    );
    println!("Loaded resource LevelConfig: {level_cfg:?}");
    println!(
        "Remapped entities: Hero {orig_hero:?} -> {new_hero:?}, Guard {orig_guard:?} -> {new_guard:?}, Waypoint {orig_waypoint:?} -> {new_waypoint:?}"
    );
    println!("Guard EnemyTag present: {}", dst_rt.world().has::<EnemyTag>(new_guard));
    println!(
        "Guard PatrolTarget remapped cleanly: target==new_hero ({}), fallback==Some(new_waypoint) ({})",
        patrol.target == new_hero,
        patrol.fallback == Some(new_waypoint)
    );
    println!("HeroTorch propagated world position: {torch_world_pos:?}");
    println!(
        "Extracted lighting: exposure={}, punctual_lights={}",
        lighting.header.camera_position_exposure[3],
        lighting.punctual_lights().len()
    );
}
