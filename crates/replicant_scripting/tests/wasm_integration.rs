#![cfg(feature = "wasm")]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

use replicant_script_sdk::{
    ScriptBehaviorSync, ScriptCommand, ScriptEntity, ScriptEntitySyncIn, ScriptError,
    ScriptFrameInput, ScriptInputSnapshot, ScriptTime, ScriptTransform, ScriptValue,
};
use replicant_scripting::{ScriptBuildConfig, ScriptBuildRunner, ScriptRuntime, WasmRuntime};

fn build_guest_fixture_wasm() -> Vec<u8> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture_dir = manifest_dir.join("tests/fixtures/guest_script");
    let target_dir = manifest_dir.join("../../target/wasm_fixture_target");

    let status = Command::new("cargo")
        .args([
            "build",
            "--target",
            "wasm32-unknown-unknown",
            "--manifest-path",
            fixture_dir.join("Cargo.toml").to_str().unwrap(),
            "--target-dir",
            target_dir.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke cargo for wasm32 guest fixture");
    assert!(
        status.success(),
        "cargo build --target wasm32-unknown-unknown for guest_script failed"
    );

    let wasm_path = target_dir.join("wasm32-unknown-unknown/debug/guest_script.wasm");
    std::fs::read(&wasm_path).expect("failed to read compiled guest_script.wasm")
}

#[test]
fn wasm_guest_hybrid_behavior_ecs_system_and_state_snapshot_roundtrip() {
    let wasm_bytes = build_guest_fixture_wasm();
    let mut rt = WasmRuntime::from_bytes("guest_script", &wasm_bytes).expect("instantiate wasm");

    // 1. Verify exported manifest from guest WASM module.
    let manifest = rt.manifest();
    assert!(manifest.find("guest::Velocity").is_some());
    let mover_manifest = manifest
        .find("guest::GuestMover")
        .expect("GuestMover in manifest");
    assert_eq!(mover_manifest.schema.fields[0].name, "speed");
    assert_eq!(mover_manifest.schema.fields[0].display_name, "Move Speed");

    // 2. Hydrate an entity with both Velocity (ECS component) and GuestMover (behavior).
    let entity = ScriptEntity(1);
    let mut initial_components = BTreeMap::new();
    initial_components.insert(
        "guest::Velocity".to_owned(),
        ScriptValue::Map(BTreeMap::from([
            ("x".to_owned(), ScriptValue::F64(0.0)),
            ("y".to_owned(), ScriptValue::F64(0.0)),
        ])),
    );
    let initial_behaviors = vec![ScriptBehaviorSync {
        type_name: "guest::GuestMover".to_owned(),
        enabled: true,
        properties: ScriptValue::Map(BTreeMap::from([("speed".to_owned(), ScriptValue::F64(12.0))])),
    }];

    let mut input = ScriptInputSnapshot::default();
    input.axes_2d.insert("move".to_owned(), [1.0, 0.0]);

    let frame = ScriptFrameInput {
        time: ScriptTime {
            delta_seconds: 1.0 / 60.0,
            elapsed_seconds: 0.0,
            fixed_delta_seconds: 1.0 / 60.0,
            frame_count: 1,
            paused: false,
        },
        input: input.clone(),
        incoming_events: Vec::new(),
        hydrated_entities: vec![ScriptEntitySyncIn {
            entity,
            name: Some("WasmHero".to_owned()),
            transform: Some(ScriptTransform::from_xyz(0.0, 0.0, 0.0)),
            initial_components: Some(initial_components),
            initial_behaviors: Some(initial_behaviors),
        }],
        transform_updates: Vec::new(),
        name_updates: Vec::new(),
        despawned_entities: Vec::new(),
        scene: Default::default(),
    };

    rt.sync_in(&frame).expect("sync_in");
    rt.step_fixed(1.0 / 60.0).expect("step_fixed 1");
    let out = rt.sync_out();

    // Expect dirty transform moved by 12.0 * (1/60) = 0.2 on X, plus spawn log + event.
    assert_eq!(out.dirty_transforms.len(), 1);
    assert!((out.dirty_transforms[0].1.translation.x - 0.2).abs() < 1e-4);
    assert!(out.commands.iter().any(|c| matches!(
        c,
        ScriptCommand::EmitEvent { channel, .. } if channel == "guest::spawned"
    )));

    // 3. Snapshot live guest state and restore into a brand-new WasmRuntime (hot-reload simulation).
    let snap = rt.snapshot_state().expect("snapshot_state");
    assert_eq!(snap.len(), 1);
    let mut rt2 = WasmRuntime::from_bytes("guest_script", &wasm_bytes).expect("re-instantiate");
    rt2.restore_state(&snap).expect("restore_state");

    // Step one more tick on the restored runtime; ticks should advance from 1 -> 2 and x -> 0.4.
    let frame2 = ScriptFrameInput {
        time: frame.time,
        input,
        incoming_events: Vec::new(),
        hydrated_entities: Vec::new(),
        transform_updates: vec![(entity, out.dirty_transforms[0].1)],
        name_updates: vec![(entity, "WasmHero".to_owned())],
        despawned_entities: Vec::new(),
        scene: Default::default(),
    };
    rt2.sync_in(&frame2).expect("sync_in 2");
    rt2.step_fixed(1.0 / 60.0).expect("step_fixed 2");
    let out2 = rt2.sync_out();
    assert_eq!(out2.dirty_transforms.len(), 1);
    assert!((out2.dirty_transforms[0].1.translation.x - 0.4).abs() < 1e-4);
    // on_spawn must NOT re-fire after restore_state!
    assert!(!out2.commands.iter().any(|c| matches!(
        c,
        ScriptCommand::EmitEvent { channel, .. } if channel == "guest::spawned"
    )));
}

#[test]
fn wasm_trap_is_isolated_as_script_error_panic() {
    // Minimal WAT module implementing the Replicant ABI where `replicant_step_update` traps.
    // Manifest bytes at offset 16: postcard encoding of `ScriptModuleManifest { types: [] }` is `[0x00]`.
    let wat = r#"
        (module
            (memory (export "memory") 1)
            (data (i32.const 16) "\00")
            (func (export "replicant_alloc") (param i32) (result i32) (i32.const 64))
            (func (export "replicant_dealloc") (param i32 i32))
            (func (export "replicant_protocol_version") (result i32) (i32.const 2))
            (func (export "replicant_init") (result i32) (i32.const 0))
            (func (export "replicant_manifest") (result i64)
                ;; ptr = 16, len = 1 -> (16 << 32) | 1 = 68719476737
                (i64.const 68719476737))
            (func (export "replicant_sync_in") (param i32 i32) (result i32) (i32.const 0))
            (func (export "replicant_step_fixed") (param f32) (result i32) (i32.const 0))
            (func (export "replicant_step_update") (param f32) (result i32)
                (unreachable))
            (func (export "replicant_sync_out") (result i64) (i64.const 0))
            (func (export "replicant_snapshot_state") (result i64) (i64.const 0))
            (func (export "replicant_restore_state") (param i32 i32) (result i32) (i32.const 0))
            (func (export "replicant_last_error") (result i64) (i64.const 0))
        )
    "#;

    let mut rt = WasmRuntime::from_bytes("trapping_wat", wat.as_bytes()).expect("instantiate wat");
    let err = rt.step_update(0.016).expect_err("expected trap error");
    assert!(
        matches!(err, ScriptError::Panic(_)),
        "expected ScriptError::Panic, got {err:?}"
    );
}

#[test]
fn p2_wasm_protocol_version_mismatch_is_rejected_before_decoding() {
    // Legacy v1 WAT module that omits `replicant_protocol_version`.
    let legacy_v1_wat = r#"
        (module
            (memory (export "memory") 1)
            (data (i32.const 16) "\00")
            (func (export "replicant_alloc") (param i32) (result i32) (i32.const 64))
            (func (export "replicant_dealloc") (param i32 i32))
            (func (export "replicant_init") (result i32) (i32.const 0))
            (func (export "replicant_manifest") (result i64) (i64.const 68719476737))
            (func (export "replicant_sync_in") (param i32 i32) (result i32) (i32.const 0))
            (func (export "replicant_step_fixed") (param f32) (result i32) (i32.const 0))
            (func (export "replicant_step_update") (param f32) (result i32) (i32.const 0))
            (func (export "replicant_sync_out") (result i64) (i64.const 0))
            (func (export "replicant_snapshot_state") (result i64) (i64.const 0))
            (func (export "replicant_restore_state") (param i32 i32) (result i32) (i32.const 0))
            (func (export "replicant_last_error") (result i64) (i64.const 0))
        )
    "#;

    let err_v1 = WasmRuntime::from_bytes("legacy_v1", legacy_v1_wat.as_bytes())
        .err()
        .expect("v1 module must be rejected by v2 host");
    assert_eq!(
        err_v1,
        ScriptError::ProtocolMismatch {
            host: replicant_script_sdk::SCRIPT_PROTOCOL_VERSION,
            guest: 1,
        }
    );

    // Future v99 WAT module exporting an unsupported protocol version.
    let future_v99_wat = r#"
        (module
            (memory (export "memory") 1)
            (func (export "replicant_protocol_version") (result i32) (i32.const 99))
        )
    "#;
    let err_v99 = WasmRuntime::from_bytes("future_v99", future_v99_wat.as_bytes())
        .err()
        .expect("v99 module must be rejected by v2 host");
    assert_eq!(
        err_v99,
        ScriptError::ProtocolMismatch {
            host: replicant_script_sdk::SCRIPT_PROTOCOL_VERSION,
            guest: 99,
        }
    );
}

#[test]
fn cargo_script_build_runner_compiles_and_atomically_copies_wasm() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture_manifest = manifest_dir.join("tests/fixtures/guest_script/Cargo.toml");
    let target_dir = manifest_dir.join("../../target/wasm_fixture_target");
    let output_dir = manifest_dir.join("../../target/wasm_runner_test_out");

    let cfg = ScriptBuildConfig::new(&fixture_manifest, &output_dir).with_target_dir(&target_dir);
    let handle = ScriptBuildRunner::start_background_build(cfg);
    let result = handle.wait().expect("background build completed");

    assert!(result.success, "expected cargo build to succeed: {:?}", result.diagnostics);
    assert_eq!(result.wasm_outputs.len(), 1);
    assert!(result.wasm_outputs[0].ends_with("guest_script.wasm"));

    let bytes = std::fs::read(&result.wasm_outputs[0]).expect("read copied wasm");
    let rt = WasmRuntime::from_bytes("guest_script", &bytes).expect("instantiate copied wasm");
    assert!(rt.manifest().find("guest::GuestMover").is_some());
}

#[test]
fn auto_script_module_discovers_components_behaviors_and_systems_without_editing_lib_rs() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let sdk_path = manifest_dir
        .join("../replicant_script_sdk")
        .canonicalize()
        .unwrap();
    let build_path = manifest_dir
        .join("../replicant_script_build")
        .canonicalize()
        .unwrap();
    let sdk_str = sdk_path
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .replace('\\', "/");
    let build_str = build_path
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .replace('\\', "/");

    let tmp_crate = std::env::temp_dir().join(format!(
        "replicant_auto_reg_wasm_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_crate);
    std::fs::create_dir_all(tmp_crate.join("src")).unwrap();

    std::fs::write(
        tmp_crate.join("Cargo.toml"),
        format!(
            "[package]\n\
name = \"auto_guest\"\n\
version = \"0.1.0\"\n\
edition = \"2024\"\n\
\n\
[workspace]\n\
\n\
[lib]\n\
crate-type = [\"cdylib\", \"rlib\"]\n\
\n\
[dependencies]\n\
replicant_script_sdk = {{ path = \"{sdk_str}\" }}\n\
serde = {{ version = \"1\", features = [\"derive\"] }}\n\
\n\
[build-dependencies]\n\
replicant_script_build = {{ path = \"{build_str}\" }}\n"
        ),
    )
    .unwrap();

    std::fs::write(
        tmp_crate.join("build.rs"),
        "fn main() {\n    replicant_script_build::generate();\n}\n",
    )
    .unwrap();

    // `lib.rs` never lists any modules, components, behaviors, or systems.
    std::fs::write(
        tmp_crate.join("src/lib.rs"),
        "replicant_script_sdk::auto_script_module!();\n",
    )
    .unwrap();

    std::fs::write(
        tmp_crate.join("src/motion.rs"),
        r#"
use replicant_script_sdk::prelude::*;

#[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptComponent)]
pub struct AutoVelocity {
    pub x: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptProperties)]
#[script(name = "game::CustomAutoMover")]
pub struct AutoMover {
    pub boost: f32,
}

impl ScriptBehavior for AutoMover {
    fn on_fixed_update(&mut self, ctx: &mut ScriptContext<'_>, _dt: f32) {
        if let Some(vel) = ctx.get_mut::<AutoVelocity>() {
            vel.x = self.boost;
        }
    }
}

#[script_system(fixed, stage = "post", order = 5)]
pub fn apply_auto_velocity(world: &mut ScriptWorld) {
    let dt = world.time().fixed_delta_seconds;
    for (mut tf, vel) in world.query_mut::<(&mut ScriptTransform, &AutoVelocity)>() {
        tf.translation.x += vel.x * dt;
    }
}
"#,
    )
    .unwrap();

    let target_dir = manifest_dir.join("../../target/wasm_fixture_target");
    let output_dir = tmp_crate.join("out");
    let cfg = ScriptBuildConfig::new(tmp_crate.join("Cargo.toml"), &output_dir)
        .with_target_dir(&target_dir);
    let result = ScriptBuildRunner::build_sync(&cfg).expect("build_sync should run");
    assert!(
        result.success,
        "auto_guest wasm build failed: {:?}",
        result.diagnostics
    );
    assert_eq!(result.wasm_outputs.len(), 1);

    let bytes = std::fs::read(&result.wasm_outputs[0]).expect("read auto_guest.wasm");
    let mut rt = WasmRuntime::from_bytes("auto_guest", &bytes).expect("instantiate auto_guest");

    assert!(rt.manifest().find("game::AutoVelocity").is_some());
    assert!(rt.manifest().find("game::CustomAutoMover").is_some());

    let entity = ScriptEntity(42);
    let mut comps = BTreeMap::new();
    comps.insert("game::AutoVelocity".to_owned(), ScriptValue::Unit);
    let frame = ScriptFrameInput {
        time: ScriptTime {
            delta_seconds: 0.5,
            elapsed_seconds: 0.0,
            fixed_delta_seconds: 0.5,
            frame_count: 1,
            paused: false,
        },
        input: ScriptInputSnapshot::default(),
        incoming_events: Vec::new(),
        hydrated_entities: vec![ScriptEntitySyncIn {
            entity,
            name: Some("AutoEntity".into()),
            transform: Some(ScriptTransform::from_xyz(0.0, 0.0, 0.0)),
            initial_components: Some(comps),
            initial_behaviors: Some(vec![ScriptBehaviorSync {
                type_name: "game::CustomAutoMover".into(),
                enabled: true,
                properties: ScriptValue::Map(BTreeMap::from([(
                    "boost".into(),
                    ScriptValue::F64(10.0),
                )])),
            }]),
        }],
        transform_updates: Vec::new(),
        name_updates: Vec::new(),
        despawned_entities: Vec::new(),
        scene: Default::default(),
    };

    rt.sync_in(&frame).expect("sync_in");
    rt.step_fixed(0.5).expect("step_fixed");
    let out = rt.sync_out();
    assert_eq!(out.dirty_transforms.len(), 1);
    assert!((out.dirty_transforms[0].1.translation.x - 5.0).abs() < 1e-4);

    let _ = std::fs::remove_dir_all(&tmp_crate);
}

#[test]
fn wasm_guest_collision_move_and_slide_2d_roundtrip() {
    use std::sync::Arc;
    use replicant_script_sdk::{
        ScriptCollisionHost, ScriptCollisionRequest, ScriptCollisionResponse, ScriptGroundState2d,
        ScriptSlideResult2d, Vec2,
    };

    struct MockCollisionHost;
    impl ScriptCollisionHost for MockCollisionHost {
        fn handle_request(&self, request: ScriptCollisionRequest) -> ScriptCollisionResponse {
            match request {
                ScriptCollisionRequest::MoveAndSlide2d(req) => {
                    ScriptCollisionResponse::MoveAndSlide2d(ScriptSlideResult2d {
                        position: req.position + req.velocity * req.dt,
                        velocity: req.velocity,
                        ground_state: ScriptGroundState2d::Grounded {
                            entity: ScriptEntity(7),
                            normal: Vec2::Y,
                            surface_tag: 42,
                        },
                        wall_hit: false,
                        ceiling_hit: false,
                        stepped_up: false,
                        snapped_to_floor: true,
                    })
                }
                _ => ScriptCollisionResponse::Unavailable,
            }
        }
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let sdk_path = manifest_dir
        .join("../replicant_script_sdk")
        .canonicalize()
        .unwrap();
    let sdk_str = sdk_path
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .replace('\\', "/");

    let tmp_crate = std::env::temp_dir().join(format!(
        "replicant_wasm_collision_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_crate);
    std::fs::create_dir_all(tmp_crate.join("src")).unwrap();

    std::fs::write(
        tmp_crate.join("Cargo.toml"),
        format!(
            "[package]\n\
name = \"collision_guest\"\n\
version = \"0.1.0\"\n\
edition = \"2024\"\n\
\n\
[workspace]\n\
\n\
[lib]\n\
crate-type = [\"cdylib\", \"rlib\"]\n\
\n\
[dependencies]\n\
replicant_script_sdk = {{ path = \"{sdk_str}\" }}\n"
        ),
    )
    .unwrap();

    std::fs::write(
        tmp_crate.join("src/lib.rs"),
        r#"
use replicant_script_sdk::prelude::*;

fn test_move_and_slide(world: &mut ScriptWorld) {
    let res = world.move_and_slide_2d(ScriptMoveAndSlide2d {
        shape: ScriptShape2d::Circle { radius: 0.5 },
        position: Vec2::new(1.0, 2.0),
        rotation: 0.0,
        velocity: Vec2::new(4.0, 0.0),
        dt: 0.5,
        was_grounded: false,
        step_height: 0.2,
        floor_snap_distance: 0.1,
        max_slope_angle_rad: 0.78,
        filter: ScriptQueryFilter::SOLID_ALL,
    });
    match res {
        Some(slide) => {
            world.emit_event("test::slide_ok", &slide.position.x);
        }
        None => {
            world.emit_event("test::slide_none", &true);
        }
    }
}

fn register(app: &mut ScriptApp) {
    app.add_fixed_system(test_move_and_slide);
}

replicant_script_sdk::export_script_module!(register);
"#,
    )
    .unwrap();

    let target_dir = manifest_dir.join("../../target/wasm_fixture_target");
    let output_dir = tmp_crate.join("out");
    let cfg = ScriptBuildConfig::new(tmp_crate.join("Cargo.toml"), &output_dir)
        .with_target_dir(&target_dir);
    let result = ScriptBuildRunner::build_sync(&cfg).expect("build_sync should run");
    assert!(
        result.success,
        "collision_guest wasm build failed: {:?}",
        result.diagnostics
    );

    let bytes = std::fs::read(&result.wasm_outputs[0]).expect("read collision_guest.wasm");
    let mut rt = WasmRuntime::from_bytes("collision_guest", &bytes).expect("instantiate");
    rt.set_collision_host(Some(Arc::new(MockCollisionHost)));

    let frame = ScriptFrameInput {
        time: ScriptTime {
            delta_seconds: 0.5,
            elapsed_seconds: 0.0,
            fixed_delta_seconds: 0.5,
            frame_count: 1,
            paused: false,
        },
        input: ScriptInputSnapshot::default(),
        incoming_events: Vec::new(),
        hydrated_entities: Vec::new(),
        transform_updates: Vec::new(),
        name_updates: Vec::new(),
        despawned_entities: Vec::new(),
        scene: Default::default(),
    };

    rt.sync_in(&frame).expect("sync_in");
    rt.step_fixed(0.5).expect("step_fixed");
    let out = rt.sync_out();
    let _ = std::fs::remove_dir_all(&tmp_crate);

    assert!(
        out.commands.iter().any(|c| matches!(
            c,
            ScriptCommand::EmitEvent { channel, payload }
                if channel == "test::slide_ok" && matches!(payload, ScriptValue::F64(x) if (*x - 3.0).abs() < 1e-4)
        )),
        "expected test::slide_ok(3.0), got commands: {:?}",
        out.commands
    );
}
