//! Cargo `wasm32-unknown-unknown` build runner for user script crates.
//!
//! Invokes `cargo build --target wasm32-unknown-unknown --message-format=json`, parses
//! structured compiler diagnostics (for `Console` / editor display), and atomically copies
//! compiled `.wasm` artifacts into the mounted `Assets` directory to trigger `AssetServer`
//! hot-reload.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use replicant_script_sdk::{ScriptError, ScriptLogLevel};
use serde::Deserialize;

/// Configuration for building a Cargo-based Rust script crate to `wasm32-unknown-unknown`.
#[derive(Debug, Clone)]
pub struct ScriptBuildConfig {
    /// Path to the user script crate's `Cargo.toml`.
    pub manifest_path: PathBuf,
    /// Destination directory (typically inside the mounted `Assets` root, e.g. `assets/scripts`).
    pub output_dir: PathBuf,
    /// Build with `--release` when `true` (default `false` for fast dev iteration).
    pub release: bool,
    /// Optional explicit Cargo `--target-dir`.
    pub target_dir: Option<PathBuf>,
    /// Optional `-p <package>` selector for multi-crate script workspaces.
    pub package: Option<String>,
}

impl ScriptBuildConfig {
    #[must_use]
    pub fn new(manifest_path: impl Into<PathBuf>, output_dir: impl Into<PathBuf>) -> Self {
        Self {
            manifest_path: manifest_path.into(),
            output_dir: output_dir.into(),
            release: false,
            target_dir: None,
            package: None,
        }
    }

    #[must_use]
    pub const fn with_release(mut self, release: bool) -> Self {
        self.release = release;
        self
    }

    #[must_use]
    pub fn with_target_dir(mut self, target_dir: impl Into<PathBuf>) -> Self {
        self.target_dir = Some(target_dir.into());
        self
    }

    #[must_use]
    pub fn with_package(mut self, package: impl Into<String>) -> Self {
        self.package = Some(package.into());
        self
    }
}

/// Structured compiler diagnostic parsed from Cargo's JSON message stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptBuildDiagnostic {
    pub level: ScriptLogLevel,
    pub message: String,
    pub rendered: String,
    pub file: Option<String>,
    pub line: Option<u32>,
}

/// Result of a single Cargo `wasm32-unknown-unknown` script build invocation.
#[derive(Debug, Clone)]
pub struct ScriptBuildResult {
    pub success: bool,
    pub wasm_outputs: Vec<PathBuf>,
    pub diagnostics: Vec<ScriptBuildDiagnostic>,
    pub duration: Duration,
}

/// Handle to a non-blocking background Cargo script build (for editor UI integration).
pub struct ScriptBuildHandle {
    rx: Receiver<Result<ScriptBuildResult, ScriptError>>,
    finished: bool,
}

impl ScriptBuildHandle {
    /// Polls for completion without blocking. Returns `Some(result)` once the build finishes.
    pub fn try_recv(&mut self) -> Option<Result<ScriptBuildResult, ScriptError>> {
        if self.finished {
            return None;
        }
        match self.rx.try_recv() {
            Ok(res) => {
                self.finished = true;
                Some(res)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                self.finished = true;
                Some(Err(ScriptError::Runtime(
                    "background script build thread disconnected".into(),
                )))
            }
        }
    }

    /// Blocks until the background build finishes.
    pub fn wait(mut self) -> Result<ScriptBuildResult, ScriptError> {
        self.finished = true;
        self.rx.recv().map_err(|_| {
            ScriptError::Runtime("background script build thread disconnected".into())
        })?
    }

    #[inline]
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.finished
    }
}

/// Cargo-based `wasm32-unknown-unknown` script build runner.
pub struct ScriptBuildRunner;

impl ScriptBuildRunner {
    /// Runs `cargo build --target wasm32-unknown-unknown --message-format=json` synchronously
    /// and atomically copies produced `.wasm` binaries into `config.output_dir`.
    pub fn build_sync(config: &ScriptBuildConfig) -> Result<ScriptBuildResult, ScriptError> {
        let start = Instant::now();

        let mut cmd = Command::new("cargo");
        cmd.args([
            "build",
            "--target",
            "wasm32-unknown-unknown",
            "--message-format=json",
            "--manifest-path",
        ])
        .arg(&config.manifest_path);

        if config.release {
            cmd.arg("--release");
        }
        if let Some(ref td) = config.target_dir {
            cmd.arg("--target-dir").arg(td);
        }
        if let Some(ref pkg) = config.package {
            cmd.arg("-p").arg(pkg);
        }

        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| ScriptError::Runtime(format!("failed to spawn cargo: {e}")))?;

        let mut diagnostics = Vec::new();
        let mut artifact_paths: Vec<PathBuf> = Vec::new();

        if let Some(stdout) = child.stdout.take() {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                parse_cargo_json_line(&line, &mut diagnostics, &mut artifact_paths);
            }
        }

        let output = child
            .wait_with_output()
            .map_err(|e| ScriptError::Runtime(format!("failed waiting for cargo: {e}")))?;
        let success = output.status.success();

        if !success && diagnostics.is_empty() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
            if !stderr.is_empty() {
                diagnostics.push(ScriptBuildDiagnostic {
                    level: ScriptLogLevel::Error,
                    message: stderr.clone(),
                    rendered: stderr,
                    file: None,
                    line: None,
                });
            }
        }

        let mut wasm_outputs = Vec::new();
        if success && !artifact_paths.is_empty() {
            std::fs::create_dir_all(&config.output_dir).map_err(|e| {
                ScriptError::Runtime(format!(
                    "failed to create script output dir '{}': {e}",
                    config.output_dir.display()
                ))
            })?;

            for src in artifact_paths {
                if let Some(file_name) = src.file_name() {
                    let dst = config.output_dir.join(file_name);
                    atomic_copy(&src, &dst)?;
                    wasm_outputs.push(dst);
                }
            }
        }

        Ok(ScriptBuildResult {
            success,
            wasm_outputs,
            diagnostics,
            duration: start.elapsed(),
        })
    }

    /// Spawns a non-blocking background Cargo build on a dedicated thread.
    #[must_use]
    pub fn start_background_build(config: ScriptBuildConfig) -> ScriptBuildHandle {
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("replicant-script-build".into())
            .spawn(move || {
                let res = Self::build_sync(&config);
                let _ = tx.send(res);
            })
            .expect("failed to spawn script build thread");
        ScriptBuildHandle {
            rx,
            finished: false,
        }
    }
}

/// Copies `src` to `dst` via a sibling `.tmp` file + rename so filesystem watchers never
/// observe a partially written `.wasm` binary.
fn atomic_copy(src: &Path, dst: &Path) -> Result<(), ScriptError> {
    let tmp = dst.with_extension("wasm.tmp");
    std::fs::copy(src, &tmp).map_err(|e| {
        ScriptError::Runtime(format!(
            "failed to copy '{}' -> '{}': {e}",
            src.display(),
            tmp.display()
        ))
    })?;
    std::fs::rename(&tmp, dst).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        ScriptError::Runtime(format!(
            "failed to rename '{}' -> '{}': {e}",
            tmp.display(),
            dst.display()
        ))
    })
}

// ---------------------------------------------------------------------------
// Minimal serde structs for Cargo `--message-format=json`
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct CargoMessage {
    reason: String,
    #[serde(default)]
    filenames: Vec<String>,
    #[serde(default)]
    message: Option<CargoCompilerMessage>,
}

#[derive(Deserialize)]
struct CargoCompilerMessage {
    level: String,
    message: String,
    #[serde(default)]
    rendered: Option<String>,
    #[serde(default)]
    spans: Vec<CargoSpan>,
}

#[derive(Deserialize)]
struct CargoSpan {
    file_name: String,
    line_start: u32,
    #[serde(default)]
    is_primary: bool,
}

fn parse_cargo_json_line(
    line: &str,
    diagnostics: &mut Vec<ScriptBuildDiagnostic>,
    artifact_paths: &mut Vec<PathBuf>,
) {
    let Ok(msg) = serde_json::from_str::<CargoMessage>(line) else {
        return;
    };

    match msg.reason.as_str() {
        "compiler-artifact" => {
            for f in msg.filenames {
                if f.ends_with(".wasm") {
                    artifact_paths.push(PathBuf::from(f));
                }
            }
        }
        "compiler-message" => {
            if let Some(cm) = msg.message {
                let level = match cm.level.as_str() {
                    "error" | "error: internal compiler error" => ScriptLogLevel::Error,
                    "warning" => ScriptLogLevel::Warn,
                    "note" | "help" => ScriptLogLevel::Info,
                    _ => ScriptLogLevel::Debug,
                };
                let primary = cm.spans.iter().find(|s| s.is_primary).or(cm.spans.first());
                diagnostics.push(ScriptBuildDiagnostic {
                    level,
                    rendered: cm.rendered.unwrap_or_else(|| cm.message.clone()),
                    message: cm.message,
                    file: primary.map(|s| s.file_name.clone()),
                    line: primary.map(|s| s.line_start),
                });
            }
        }
        _ => {}
    }
}
