//! End-to-end integration test for Replicant standalone game publishing:
//! 1. Scaffolds an isolated project with a custom Rust script behavior and `.rscene.ron` scene.
//! 2. Publishes it into a single standalone native binary (`SingleBinary` mode, no `wasmtime`).
//! 3. Copies the standalone binary to an isolated temp folder and deletes the source project.
//! 4. Runs the standalone binary headlessly and verifies the embedded `.rpak` scene loaded and
//!    the statically linked script behavior moved the entity.

use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use replicant_io::{MountBackend, PakBackend, VfsPath};
use replicant_project::{AssetBundleMode, LoadedProject, ProjectTemplate};
use replicant_publish::{PublishOptions, PublishRunner};

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "replicant_publish_e2e_{tag}_{}_{nanos}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn publish_single_binary_bundles_scripts_and_assets_and_runs_without_source_project() {
    let work_root = temp_dir("single_bin");
    let projects_parent = work_root.join("projects");
    let isolated_run_dir = work_root.join("isolated_run");
    std::fs::create_dir_all(&projects_parent).unwrap();
    std::fs::create_dir_all(&isolated_run_dir).unwrap();

    // 1. Create an isolated Replicant project.
    let project = LoadedProject::create(&projects_parent, "Publish E2E", ProjectTemplate::Empty)
        .expect("create project");

    // 2. Write a real Rust script behavior into `<project>/scripts/src/lib.rs`.
    let script_lib = r#"
use replicant_script_sdk::prelude::*;

#[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptProperties)]
pub struct DriftBehavior {
    pub speed: f32,
}

impl ScriptBehavior for DriftBehavior {
    fn on_fixed_update(&mut self, ctx: &mut ScriptContext<'_>, dt: f32) {
        let mut tf = ctx.transform();
        tf.translation.x += self.speed * dt;
        ctx.set_transform(tf);
    }
}

fn register(app: &mut ScriptApp) {
    app.register_behavior::<DriftBehavior>("game::DriftBehavior");
}

replicant_script_sdk::export_script_module!(register);
"#;
    std::fs::write(project.scripts_dir().join("src/lib.rs"), script_lib).unwrap();

    // 3. Write default scene referencing `game::DriftBehavior` and a stale `.wasm` artifact
    //    (which must be excluded from the Static Native `.rpak`).
    let scene_ron = r#"(
    version: 1,
    resources: {},
    entities: [
        (
            id: 1,
            components: {
                "replicant::Name": "Runner",
                "replicant::ScriptData": {
                    "behaviors": [
                        {
                            "enabled": true,
                            "module": "",
                            "properties": {
                                "speed": 60.0,
                            },
                            "type_name": "game::DriftBehavior",
                        },
                    ],
                    "components": {},
                },
                "replicant::Transform": {
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                    "scale": [1.0, 1.0, 1.0],
                    "translation": [0.0, 0.0, 0.0],
                },
            },
        ),
    ],
)
"#;
    std::fs::write(project.scenes_dir().join("main.rscene.ron"), scene_ron).unwrap();
    std::fs::write(
        project.scripts_wasm_output_dir().join("stale.wasm"),
        b"\0asm\x01\0\0\0",
    )
    .unwrap();

    // 4. Publish into a standalone binary (`dev_profile: true` for fast test compilation).
    let dist_dir = work_root.join("dist");
    let shared_target_dir = std::env::temp_dir().join("replicant_publish_e2e_target");
    let res = PublishRunner::publish_sync(
        &project,
        &PublishOptions {
            output_dir: Some(dist_dir),
            dev_profile: true,
            target_dir_override: Some(shared_target_dir),
            ..PublishOptions::default()
        },
    )
    .expect("publish_sync should succeed");

    assert_eq!(res.effective_bundle_mode, AssetBundleMode::SingleBinary);
    assert!(res.sidecar_pak_path.is_none());
    assert!(res.executable_path.is_file());
    assert!(
        PakBackend::has_embedded_pak(&res.executable_path).unwrap(),
        "published executable must contain embedded .rpak footer"
    );

    // Verify `.rpak` contents: scene included, dev `.wasm` excluded.
    {
        let pak = PakBackend::from_file(&res.executable_path).unwrap();
        assert!(pak.entries().any(|e| e.path == "scenes/main.rscene.ron"));
        assert!(
            !pak.entries().any(|e| e.path.ends_with(".wasm")),
            "dev .wasm artifacts must be excluded in Static Native mode"
        );
        let packed_scene = pak
            .read_blocking(&VfsPath::new("scenes/main.rscene.ron").unwrap())
            .unwrap();
        assert_eq!(packed_scene, scene_ron.as_bytes());
    }

    // 5. Copy standalone binary to an isolated folder and DELETE the original project directory.
    let standalone_exe = isolated_run_dir.join(res.executable_path.file_name().unwrap());
    std::fs::copy(&res.executable_path, &standalone_exe).unwrap();
    LoadedProject::delete_directory(project.root()).expect("delete source project");
    assert!(!project.root().exists());

    // 6. Execute the standalone binary headlessly and verify script execution moved `Runner`.
    let output = Command::new(&standalone_exe)
        .current_dir(&isolated_run_dir)
        .args(["--headless-frames", "12", "--dump-entities"])
        .output()
        .expect("failed to execute standalone binary");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "standalone binary exited with {}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status
    );

    // Parse `ENTITY name=Runner pos=(X,Y,Z)` and assert X > 0.0 (script ran!).
    let runner_line = stdout
        .lines()
        .find(|line| line.starts_with("ENTITY name=Runner pos=("))
        .unwrap_or_else(|| {
            panic!("expected Runner entity in stdout, got:\nstdout:\n{stdout}\nstderr:\n{stderr}")
        });
    let coords = runner_line
        .strip_prefix("ENTITY name=Runner pos=(")
        .and_then(|s| s.strip_suffix(')'))
        .expect("valid pos=(...)");
    let x: f32 = coords
        .split(',')
        .next()
        .unwrap()
        .parse()
        .expect("parse x coordinate");
    assert!(
        x > 1.0,
        "expected Runner to move along +X via statically linked DriftBehavior, got x={x} (line: {runner_line})"
    );
    assert!(
        stdout.lines().any(|line| line.starts_with("ENTITY name=DefaultCamera2D pos=(")),
        "expected fallback DefaultCamera2D to be spawned when scene has no Camera2d; stdout:\n{stdout}"
    );

    let _ = std::fs::remove_dir_all(&work_root);
}
