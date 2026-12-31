//! Cargo release build orchestrator and binary bundler (`SingleBinary` & `SidecarPak`).

use std::io::{BufRead, BufReader};
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use replicant_player::{DEFAULT_SIDECAR_PAK_NAME, PlayerConfig};
use replicant_project::{AssetBundleMode, LoadedProject};
use serde::Deserialize;

use crate::PublishError;
use crate::launcher::generate_launcher_crate;
use crate::packer::{PakBuildOptions, PakBuildStats, stage_assets_dir};

/// Coarse progress stage reported during a publish run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublishStage {
    Validating,
    PackingAssets,
    GeneratingLauncher,
    CompilingPlayer,
    BundlingOutput,
    Completed,
}

impl PublishStage {
    /// Human-readable short label for UI status bars and progress banners.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Validating => "Validating",
            Self::PackingAssets => "Packing assets",
            Self::GeneratingLauncher => "Generating launcher",
            Self::CompilingPlayer => "Compiling",
            Self::BundlingOutput => "Bundling",
            Self::Completed => "Published",
        }
    }

    /// 1-based stage index for display (`1..=TOTAL_STEPS`).
    #[must_use]
    pub const fn step_index(self) -> usize {
        match self {
            Self::Validating => 1,
            Self::PackingAssets => 2,
            Self::GeneratingLauncher => 3,
            Self::CompilingPlayer => 4,
            Self::BundlingOutput | Self::Completed => 5,
        }
    }

    /// Total number of active stages in the publish pipeline.
    pub const TOTAL_STEPS: usize = 5;
}

/// Progress snapshot reported during a background or synchronous publish run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PublishProgress {
    pub stage: PublishStage,
    /// Number of Cargo artifacts observed during [`PublishStage::CompilingPlayer`].
    pub compiled_crates: u32,
}

impl Default for PublishProgress {
    fn default() -> Self {
        Self {
            stage: PublishStage::Validating,
            compiled_crates: 0,
        }
    }
}

impl PublishProgress {
    /// Returns a monotonic progress fraction in `0.0..=1.0`.
    #[must_use]
    pub fn fraction(self) -> f32 {
        match self.stage {
            PublishStage::Validating => 0.05,
            PublishStage::PackingAssets => 0.15,
            PublishStage::GeneratingLauncher => 0.25,
            PublishStage::CompilingPlayer => {
                // Cargo compilation dominates wall-clock time; advance smoothly in [0.30, 0.88)
                // as Cargo emits `compiler-artifact` messages.
                let n = self.compiled_crates as f32;
                0.30 + 0.58 * (n / (n + 20.0))
            }
            PublishStage::BundlingOutput => 0.92,
            PublishStage::Completed => 1.0,
        }
    }

    /// Returns `true` while the publish pipeline is still in progress.
    #[must_use]
    pub const fn is_active(self) -> bool {
        !matches!(self.stage, PublishStage::Completed)
    }
}

/// Diagnostic severity parsed from Cargo compiler output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublishDiagnosticLevel {
    Error,
    Warning,
    Info,
}

/// Structured compiler diagnostic emitted while building the standalone player binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublishDiagnostic {
    pub level: PublishDiagnosticLevel,
    pub message: String,
    pub rendered: String,
    pub file: Option<String>,
    pub line: Option<u32>,
}

/// Options controlling a [`PublishRunner`] invocation.
#[derive(Debug, Clone, Default)]
pub struct PublishOptions {
    /// Destination folder for the final standalone binary (defaults to `<project>/dist`).
    pub output_dir: Option<PathBuf>,
    /// Optional override for `ProjectManifest::publish.bundle_mode`.
    pub bundle_mode_override: Option<AssetBundleMode>,
    /// Build with Cargo's `dev` profile instead of `--release` (faster for local smoke tests).
    pub dev_profile: bool,
    /// Optional explicit Cargo `--target-dir` (defaults to `<project>/.replicant/publish/target`).
    pub target_dir_override: Option<PathBuf>,
    /// Wrap output into a macOS `.app` bundle (`<Name>.app/Contents/{MacOS,Resources,Info.plist}`).
    pub macos_app_bundle: bool,
    /// Set `true` when packaging for a signed macOS `.app` bundle (implies `macos_app_bundle`
    /// and triggers warning / `SidecarPak` fallback).
    pub signed_macos_app: bool,
    /// Optional override for `PublishConfig::single_binary_size_threshold_bytes`.
    pub size_threshold_override: Option<u64>,
}

/// Output summary produced by a successful publish run.
#[derive(Debug, Clone)]
pub struct PublishResult {
    pub executable_path: PathBuf,
    pub sidecar_pak_path: Option<PathBuf>,
    pub app_bundle_path: Option<PathBuf>,
    pub effective_bundle_mode: AssetBundleMode,
    pub pak_stats: PakBuildStats,
    pub warnings: Vec<String>,
    pub diagnostics: Vec<PublishDiagnostic>,
    pub duration: Duration,
}

/// Handle to a non-blocking background publish operation (for Editor UI integration).
pub struct PublishHandle {
    rx: Receiver<Result<PublishResult, PublishError>>,
    progress: Arc<Mutex<PublishProgress>>,
    finished: bool,
}

impl PublishHandle {
    /// Returns the latest progress snapshot reported by the background publish thread.
    #[must_use]
    pub fn progress(&self) -> PublishProgress {
        self.progress.lock().map(|p| *p).unwrap_or_default()
    }

    pub fn try_recv(&mut self) -> Option<Result<PublishResult, PublishError>> {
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
                Some(Err(PublishError::Io(
                    "background publish thread disconnected".to_string(),
                )))
            }
        }
    }

    pub fn wait(mut self) -> Result<PublishResult, PublishError> {
        self.finished = true;
        self.rx
            .recv()
            .map_err(|_| PublishError::Io("background publish thread disconnected".to_string()))?
    }

    #[inline]
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.finished
    }
}

/// Orchestrates validation, asset packing, Static Native AOT compilation, and binary bundling.
pub struct PublishRunner;

impl PublishRunner {
    /// Executes the full publishing pipeline synchronously.
    pub fn publish_sync(
        project: &LoadedProject,
        options: &PublishOptions,
    ) -> Result<PublishResult, PublishError> {
        Self::publish_sync_with_progress(project, options, |_| {})
    }

    /// Executes the full publishing pipeline synchronously, invoking `on_progress` as stages
    /// and Cargo compilation artifacts advance.
    pub fn publish_sync_with_progress<F>(
        project: &LoadedProject,
        options: &PublishOptions,
        mut on_progress: F,
    ) -> Result<PublishResult, PublishError>
    where
        F: FnMut(PublishProgress),
    {
        let start = Instant::now();
        let mut warnings = Vec::new();

        // 1. Validate project layout & script crate.
        on_progress(PublishProgress {
            stage: PublishStage::Validating,
            compiled_crates: 0,
        });
        validate_project(project)?;

        // 2. Stage project assets into deterministic .rpak writer.
        on_progress(PublishProgress {
            stage: PublishStage::PackingAssets,
            compiled_crates: 0,
        });
        let staged_pak = stage_assets_dir(&project.assets_dir(), &PakBuildOptions::default())?;

        // 3. Resolve effective AssetBundleMode with size-threshold & signed macOS .app guard.
        let publish_cfg = &project.manifest().publish;
        let requested_mode = options
            .bundle_mode_override
            .unwrap_or(publish_cfg.bundle_mode);
        let threshold = options
            .size_threshold_override
            .unwrap_or(publish_cfg.single_binary_size_threshold_bytes);

        let effective_bundle_mode = resolve_bundle_mode(
            requested_mode,
            staged_pak.estimated_packed_bytes(),
            threshold,
            options.signed_macos_app,
            publish_cfg.auto_fallback_to_sidecar,
            &mut warnings,
        );

        // 4. Generate thin launcher crate with embedded PlayerConfig.
        on_progress(PublishProgress {
            stage: PublishStage::GeneratingLauncher,
            compiled_crates: 0,
        });
        let staging_dir = project.publish_staging_dir();
        let player_config = PlayerConfig::from_project(project, effective_bundle_mode);
        let launcher = generate_launcher_crate(project, &staging_dir, &player_config)?;

        // 5. Compile standalone player binary via Cargo.
        on_progress(PublishProgress {
            stage: PublishStage::CompilingPlayer,
            compiled_crates: 0,
        });
        let target_dir = options
            .target_dir_override
            .clone()
            .unwrap_or_else(|| project.publish_target_dir());
        let mut compiled_crates: u32 = 0;
        let (built_exe, diagnostics) = compile_launcher(
            &launcher.manifest_path,
            &target_dir,
            options.dev_profile,
            |count| {
                compiled_crates = count;
                on_progress(PublishProgress {
                    stage: PublishStage::CompilingPlayer,
                    compiled_crates: count,
                });
            },
        )?;

        // 6. Copy executable to dist/ and bundle .rpak (SingleBinary append, SidecarPak, or macOS .app).
        on_progress(PublishProgress {
            stage: PublishStage::BundlingOutput,
            compiled_crates,
        });
        let output_dir = options
            .output_dir
            .clone()
            .unwrap_or_else(|| project.default_dist_dir());
        std::fs::create_dir_all(&output_dir).map_err(|e| {
            PublishError::Io(format!(
                "failed to create output directory '{}': {e}",
                output_dir.display()
            ))
        })?;

        let exe_file_name = format!("{}{}", launcher.bin_name, std::env::consts::EXE_SUFFIX);
        let create_macos_app = options.macos_app_bundle || options.signed_macos_app;

        let (executable_path, sidecar_pak_path, app_bundle_path, pak_stats) = if create_macos_app {
            let bundle_dir = output_dir.join(format!("{}.app", project.resolved_window_title()));
            let contents_dir = bundle_dir.join("Contents");
            let macos_dir = contents_dir.join("MacOS");
            let resources_dir = contents_dir.join("Resources");
            std::fs::create_dir_all(&macos_dir).map_err(|e| {
                PublishError::Io(format!("failed to create '{}': {e}", macos_dir.display()))
            })?;
            std::fs::create_dir_all(&resources_dir).map_err(|e| {
                PublishError::Io(format!(
                    "failed to create '{}': {e}",
                    resources_dir.display()
                ))
            })?;

            let exe_dst = macos_dir.join(&exe_file_name);
            atomic_copy_file(&built_exe, &exe_dst)?;

            let plist = format_macos_info_plist(
                &project.resolved_window_title(),
                &project.resolved_app_id(),
                &exe_file_name,
            );
            std::fs::write(contents_dir.join("Info.plist"), plist).map_err(|e| {
                PublishError::Io(format!("failed to write macOS Info.plist: {e}"))
            })?;

            match effective_bundle_mode {
                AssetBundleMode::SingleBinary => {
                    let stats = staged_pak.append_to_executable(&exe_dst)?;
                    (exe_dst, None, Some(bundle_dir), stats)
                }
                AssetBundleMode::SidecarPak => {
                    let sidecar = resources_dir.join(DEFAULT_SIDECAR_PAK_NAME);
                    let stats = staged_pak.write_sidecar(&sidecar)?;
                    (exe_dst, Some(sidecar), Some(bundle_dir), stats)
                }
            }
        } else {
            let exe_dst = output_dir.join(&exe_file_name);
            atomic_copy_file(&built_exe, &exe_dst)?;
            match effective_bundle_mode {
                AssetBundleMode::SingleBinary => {
                    let stats = staged_pak.append_to_executable(&exe_dst)?;
                    (exe_dst, None, None, stats)
                }
                AssetBundleMode::SidecarPak => {
                    let sidecar = output_dir.join(DEFAULT_SIDECAR_PAK_NAME);
                    let stats = staged_pak.write_sidecar(&sidecar)?;
                    (exe_dst, Some(sidecar), None, stats)
                }
            }
        };

        on_progress(PublishProgress {
            stage: PublishStage::Completed,
            compiled_crates,
        });

        Ok(PublishResult {
            executable_path,
            sidecar_pak_path,
            app_bundle_path,
            effective_bundle_mode,
            pak_stats,
            warnings,
            diagnostics,
            duration: start.elapsed(),
        })
    }

    /// Spawns a non-blocking background publish job on a dedicated thread.
    #[must_use]
    pub fn start_background_publish(
        project: LoadedProject,
        options: PublishOptions,
    ) -> PublishHandle {
        let (tx, rx) = mpsc::channel();
        let progress = Arc::new(Mutex::new(PublishProgress::default()));
        let progress_tx = Arc::clone(&progress);
        std::thread::Builder::new()
            .name("replicant-publish".into())
            .spawn(move || {
                let res = Self::publish_sync_with_progress(&project, &options, |update| {
                    if let Ok(mut guard) = progress_tx.lock() {
                        *guard = update;
                    }
                });
                let _ = tx.send(res);
            })
            .expect("failed to spawn publish thread");
        PublishHandle {
            rx,
            progress,
            finished: false,
        }
    }
}

fn validate_project(project: &LoadedProject) -> Result<(), PublishError> {
    let scripts_manifest = project.scripts_manifest_path();
    if !scripts_manifest.is_file() {
        return Err(PublishError::Validation(format!(
            "missing scripts crate manifest '{}'",
            scripts_manifest.display()
        )));
    }
    let cargo_toml = std::fs::read_to_string(&scripts_manifest).map_err(|e| {
        PublishError::Io(format!(
            "failed to read '{}': {e}",
            scripts_manifest.display()
        ))
    })?;
    if !cargo_toml.contains("rlib") {
        return Err(PublishError::Validation(format!(
            "'{}' must include \"rlib\" in `[lib] crate-type` for Static Native AOT publishing",
            scripts_manifest.display()
        )));
    }

    if let Some(scene_abs) = project.default_scene_abs_path()
        && !scene_abs.is_file()
    {
        return Err(PublishError::Validation(format!(
            "default scene '{}' does not exist",
            scene_abs.display()
        )));
    }
    Ok(())
}

/// Resolves the final [`AssetBundleMode`], emitting warnings and falling back to `SidecarPak`
/// when `SingleBinary` exceeds the configured size threshold or targets a signed macOS `.app`.
pub fn resolve_bundle_mode(
    requested: AssetBundleMode,
    estimated_pak_bytes: u64,
    size_threshold_bytes: u64,
    signed_macos_app: bool,
    auto_fallback: bool,
    warnings: &mut Vec<String>,
) -> AssetBundleMode {
    if requested != AssetBundleMode::SingleBinary {
        return requested;
    }

    let mut fallback_reason = None;
    if signed_macos_app {
        fallback_reason = Some(
            "SingleBinary appended .rpak is incompatible with signed macOS .app bundles".to_string(),
        );
    } else if estimated_pak_bytes > size_threshold_bytes {
        fallback_reason = Some(format!(
            "packed .rpak size ({} bytes) exceeds SingleBinary threshold ({} bytes)",
            estimated_pak_bytes, size_threshold_bytes
        ));
    }

    if let Some(reason) = fallback_reason {
        if auto_fallback {
            warnings.push(format!("{reason}; automatically switching to SidecarPak."));
            return AssetBundleMode::SidecarPak;
        }
        warnings.push(format!(
            "{reason}; proceeding with SingleBinary because auto_fallback_to_sidecar is false."
        ));
    }
    AssetBundleMode::SingleBinary
}

fn compile_launcher<F>(
    manifest_path: &Path,
    target_dir: &Path,
    dev_profile: bool,
    mut on_artifact: F,
) -> Result<(PathBuf, Vec<PublishDiagnostic>), PublishError>
where
    F: FnMut(u32),
{
    let mut cmd = Command::new("cargo");
    cmd.args(["build", "--message-format=json", "--manifest-path"])
        .arg(manifest_path)
        .arg("--target-dir")
        .arg(target_dir);

    if !dev_profile {
        cmd.arg("--release");
    }

    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| PublishError::Io(format!("failed to spawn cargo: {e}")))?;

    let mut diagnostics = Vec::new();
    let mut executable: Option<PathBuf> = None;
    let mut compiled_crates: u32 = 0;

    if let Some(stdout) = child.stdout.take() {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(Result::ok) {
            if parse_cargo_json_line(&line, &mut diagnostics, &mut executable) {
                compiled_crates = compiled_crates.saturating_add(1);
                on_artifact(compiled_crates);
            }
        }
    }

    let output = child
        .wait_with_output()
        .map_err(|e| PublishError::Io(format!("failed waiting for cargo: {e}")))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        if diagnostics.is_empty() && !stderr.is_empty() {
            diagnostics.push(PublishDiagnostic {
                level: PublishDiagnosticLevel::Error,
                message: stderr.clone(),
                rendered: stderr,
                file: None,
                line: None,
            });
        }
        return Err(PublishError::BuildFailed {
            message: format!("cargo exited with status {}", output.status),
            diagnostics,
        });
    }

    let exe_path = executable.ok_or_else(|| PublishError::BuildFailed {
        message: "cargo succeeded but did not report an executable artifact".to_string(),
        diagnostics: diagnostics.clone(),
    })?;

    Ok((exe_path, diagnostics))
}

fn format_macos_info_plist(display_name: &str, app_id: &str, executable_name: &str) -> String {
    let bundle_id = format!("com.replicant.{app_id}");
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
<plist version=\"1.0\">\n\
<dict>\n\
    <key>CFBundleName</key>\n\
    <string>{display_name}</string>\n\
    <key>CFBundleDisplayName</key>\n\
    <string>{display_name}</string>\n\
    <key>CFBundleIdentifier</key>\n\
    <string>{bundle_id}</string>\n\
    <key>CFBundleVersion</key>\n\
    <string>0.1.0</string>\n\
    <key>CFBundleShortVersionString</key>\n\
    <string>0.1.0</string>\n\
    <key>CFBundleExecutable</key>\n\
    <string>{executable_name}</string>\n\
    <key>CFBundlePackageType</key>\n\
    <string>APPL</string>\n\
    <key>NSHighResolutionCapable</key>\n\
    <true/>\n\
</dict>\n\
</plist>\n"
    )
}

fn atomic_copy_file(src: &Path, dst: &Path) -> Result<(), PublishError> {
    let tmp = dst.with_extension("publish.tmp");
    std::fs::copy(src, &tmp).map_err(|e| {
        PublishError::Io(format!(
            "failed to copy '{}' -> '{}': {e}",
            src.display(),
            tmp.display()
        ))
    })?;
    if let Err(err) = std::fs::rename(&tmp, dst) {
        let _ = std::fs::remove_file(&tmp);
        std::fs::copy(src, dst).map_err(|e2| {
            PublishError::Io(format!(
                "failed to place '{}' (rename: {err}; copy: {e2})",
                dst.display()
            ))
        })?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Minimal serde structs for Cargo `--message-format=json`
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct CargoMessage {
    reason: String,
    #[serde(default)]
    executable: Option<String>,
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

/// Parses a single line of Cargo `--message-format=json` output.
/// Returns `true` when the line represents a `"compiler-artifact"` message.
fn parse_cargo_json_line(
    line: &str,
    diagnostics: &mut Vec<PublishDiagnostic>,
    executable: &mut Option<PathBuf>,
) -> bool {
    let Ok(msg) = serde_json::from_str::<CargoMessage>(line) else {
        return false;
    };

    match msg.reason.as_str() {
        "compiler-artifact" => {
            if let Some(exe) = msg.executable {
                *executable = Some(PathBuf::from(exe));
            }
            true
        }
        "compiler-message" => {
            if let Some(cm) = msg.message {
                let level = match cm.level.as_str() {
                    "error" | "error: internal compiler error" => PublishDiagnosticLevel::Error,
                    "warning" => PublishDiagnosticLevel::Warning,
                    _ => PublishDiagnosticLevel::Info,
                };
                let primary = cm.spans.iter().find(|s| s.is_primary).or(cm.spans.first());
                diagnostics.push(PublishDiagnostic {
                    level,
                    rendered: cm.rendered.unwrap_or_else(|| cm.message.clone()),
                    message: cm.message,
                    file: primary.map(|s| s.file_name.clone()),
                    line: primary.map(|s| s.line_start),
                });
            }
            false
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_threshold_and_signed_macos_guard_trigger_sidecar_fallback() {
        let mut warnings = Vec::new();
        let mode = resolve_bundle_mode(
            AssetBundleMode::SingleBinary,
            2_000_000_000,
            1_610_612_736,
            false,
            true,
            &mut warnings,
        );
        assert_eq!(mode, AssetBundleMode::SidecarPak);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("exceeds SingleBinary threshold"));

        let mut mac_warnings = Vec::new();
        let mac_mode = resolve_bundle_mode(
            AssetBundleMode::SingleBinary,
            1024,
            1_610_612_736,
            true,
            true,
            &mut mac_warnings,
        );
        assert_eq!(mac_mode, AssetBundleMode::SidecarPak);
        assert_eq!(mac_warnings.len(), 1);
        assert!(mac_warnings[0].contains("signed macOS .app"));

        // When auto_fallback is false, warn but keep SingleBinary.
        let mut keep_warnings = Vec::new();
        let kept = resolve_bundle_mode(
            AssetBundleMode::SingleBinary,
            2_000_000_000,
            1_610_612_736,
            false,
            false,
            &mut keep_warnings,
        );
        assert_eq!(kept, AssetBundleMode::SingleBinary);
        assert_eq!(keep_warnings.len(), 1);
    }

    #[test]
    fn publish_progress_fraction_is_monotonic_and_bounded() {
        let samples = [
            PublishProgress {
                stage: PublishStage::Validating,
                compiled_crates: 0,
            },
            PublishProgress {
                stage: PublishStage::PackingAssets,
                compiled_crates: 0,
            },
            PublishProgress {
                stage: PublishStage::GeneratingLauncher,
                compiled_crates: 0,
            },
            PublishProgress {
                stage: PublishStage::CompilingPlayer,
                compiled_crates: 0,
            },
            PublishProgress {
                stage: PublishStage::CompilingPlayer,
                compiled_crates: 5,
            },
            PublishProgress {
                stage: PublishStage::CompilingPlayer,
                compiled_crates: 40,
            },
            PublishProgress {
                stage: PublishStage::CompilingPlayer,
                compiled_crates: 1000,
            },
            PublishProgress {
                stage: PublishStage::BundlingOutput,
                compiled_crates: 1000,
            },
            PublishProgress {
                stage: PublishStage::Completed,
                compiled_crates: 1000,
            },
        ];

        for pair in samples.windows(2) {
            let prev = pair[0].fraction();
            let next = pair[1].fraction();
            assert!(
                prev < next,
                "expected {:?} ({prev}) < {:?} ({next})",
                pair[0],
                pair[1]
            );
            assert!((0.0..=1.0).contains(&prev));
            assert!((0.0..=1.0).contains(&next));
        }
        assert_eq!(samples.last().unwrap().fraction(), 1.0);
        assert!(!samples.last().unwrap().is_active());
        assert!(samples[0].is_active());
    }

    #[test]
    fn parse_cargo_json_line_identifies_artifacts_and_executable() {
        let mut diags = Vec::new();
        let mut exe = None;

        assert!(parse_cargo_json_line(
            r#"{"reason":"compiler-artifact","executable":null}"#,
            &mut diags,
            &mut exe
        ));
        assert!(exe.is_none());

        assert!(parse_cargo_json_line(
            r#"{"reason":"compiler-artifact","executable":"/tmp/my_game"}"#,
            &mut diags,
            &mut exe
        ));
        assert_eq!(exe, Some(PathBuf::from("/tmp/my_game")));

        assert!(!parse_cargo_json_line(
            r#"{"reason":"build-finished","success":true}"#,
            &mut diags,
            &mut exe
        ));
    }
}
