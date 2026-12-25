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
        entities: vec![ScriptEntitySyncIn {
            entity,
            name: Some("WasmHero".to_owned()),
            transform: Some(ScriptTransform::from_xyz(0.0, 0.0, 0.0)),
            initial_components: Some(initial_components),
            initial_behaviors: Some(initial_behaviors),
        }],
        despawned_entities: Vec::new(),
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
        entities: vec![ScriptEntitySyncIn {
            entity,
            name: Some("WasmHero".to_owned()),
            transform: Some(out.dirty_transforms[0].1),
            initial_components: None,
            initial_behaviors: None,
        }],
        despawned_entities: Vec::new(),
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
