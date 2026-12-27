//! Generates the thin standalone Cargo launcher crate inside `<project>/.replicant/publish/launcher`.

use std::path::{Path, PathBuf};

use replicant_player::PlayerConfig;
use replicant_project::{LoadedProject, sanitize_project_dir_name};

use crate::PublishError;

/// Generated launcher crate layout on disk.
#[derive(Debug, Clone)]
pub struct GeneratedLauncher {
    pub crate_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub bin_name: String,
}

/// Materializes (or updates in-place) the thin standalone launcher crate that links
/// `replicant_player` + `<project>/scripts` statically.
pub fn generate_launcher_crate(
    project: &LoadedProject,
    staging_dir: &Path,
    player_config: &PlayerConfig,
) -> Result<GeneratedLauncher, PublishError> {
    let crate_dir = staging_dir.join("launcher");
    let src_dir = crate_dir.join("src");
    std::fs::create_dir_all(&src_dir).map_err(|e| {
        PublishError::Io(format!(
            "failed to create launcher dir '{}': {e}",
            src_dir.display()
        ))
    })?;

    let bin_name = {
        let slug = sanitize_project_dir_name(project.name()).to_ascii_lowercase();
        if slug.is_empty() {
            "replicant_game".to_string()
        } else {
            slug
        }
    };

    let engine_root = project.resolve_engine_root();
    let player_crate_path = normalize_toml_path(&engine_root.join("crates/replicant_player"));
    let scripts_crate_path = normalize_toml_path(&project.scripts_dir());

    let cargo_toml = format!(
        "[package]\n\
name = \"replicant_standalone_launcher\"\n\
version = \"0.1.0\"\n\
edition = \"2024\"\n\
\n\
[[bin]]\n\
name = \"{bin_name}\"\n\
path = \"src/main.rs\"\n\
\n\
[workspace]\n\
\n\
[dependencies]\n\
replicant_player = {{ path = \"{player_crate_path}\" }}\n\
game_scripts = {{ path = \"{scripts_crate_path}\" }}\n\
\n\
[profile.release]\n\
lto = \"thin\"\n\
codegen-units = 1\n\
strip = \"symbols\"\n\
panic = \"unwind\"\n"
    );

    let config_ron = player_config
        .to_ron_pretty()
        .map_err(|e| PublishError::Validation(e.to_string()))?;

    let main_rs = "\
fn main() {
    let config = replicant_player::PlayerConfig::from_ron(include_str!(\"player_config.ron\"))
        .expect(\"embedded player_config.ron must be valid\");
    if let Err(err) = replicant_player::run(config, game_scripts::register_static) {
        eprintln!(\"{err}\");
        std::process::exit(1);
    }
}
";

    let manifest_path = crate_dir.join("Cargo.toml");
    write_if_changed(&manifest_path, &cargo_toml)?;
    write_if_changed(&src_dir.join("player_config.ron"), &format!("{config_ron}\n"))?;
    write_if_changed(&src_dir.join("main.rs"), main_rs)?;

    // Generate Windows resource script (`app.rc`) + `build.rs` to embed `.ico` & version metadata.
    generate_windows_resources(project, &crate_dir, &bin_name)?;

    Ok(GeneratedLauncher {
        crate_dir,
        manifest_path,
        bin_name,
    })
}

fn generate_windows_resources(
    project: &LoadedProject,
    crate_dir: &Path,
    bin_name: &str,
) -> Result<(), PublishError> {
    let rc_path = crate_dir.join("app.rc");
    let build_rs_path = crate_dir.join("build.rs");

    let resolved_icon = project.manifest().publish.icon.as_ref().and_then(|rel| {
        let abs = if rel.is_absolute() {
            rel.clone()
        } else {
            project.root().join(rel)
        };
        abs.is_file().then_some(abs)
    });

    let app_name_escaped = project.resolved_window_title().replace('"', "");
    let mut rc = String::new();
    if let Some(ref ico) = resolved_icon {
        let ico_str = normalize_toml_path(ico);
        rc.push_str(&format!("1 ICON \"{ico_str}\"\n"));
    }
    rc.push_str(&format!(
        "1 VERSIONINFO\n\
FILEVERSION 0,1,0,0\n\
PRODUCTVERSION 0,1,0,0\n\
BEGIN\n\
  BLOCK \"StringFileInfo\"\n\
  BEGIN\n\
    BLOCK \"040904B0\"\n\
    BEGIN\n\
      VALUE \"FileDescription\", \"{app_name_escaped}\"\n\
      VALUE \"ProductName\", \"{app_name_escaped}\"\n\
      VALUE \"OriginalFilename\", \"{bin_name}.exe\"\n\
    END\n\
  END\n\
  BLOCK \"VarFileInfo\"\n\
  BEGIN\n\
    VALUE \"Translation\", 0x0409, 1200\n\
  END\n\
END\n"
    ));

    let ico_rerun = resolved_icon
        .as_ref()
        .map(|p| format!("    println!(\"cargo:rerun-if-changed={}\");\n", normalize_toml_path(p)))
        .unwrap_or_default();

    let build_rs = format!(
        r#"use std::env;
use std::fs;
use std::path::{{Path, PathBuf}};
use std::process::Command;

fn main() {{
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" {{
        return;
    }}

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let rc_path = manifest_dir.join("app.rc");

    println!("cargo:rerun-if-env-changed=RC");
    println!("cargo:rerun-if-changed={{}}", rc_path.display());
{ico_rerun}
    let Some(rc_exe) = find_resource_compiler() else {{
        println!("cargo:warning=Could not find rc.exe or llvm-rc.exe; skipping Windows icon/version metadata embedding.");
        return;
    }};

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let res_path = out_dir.join("{bin_name}.res");

    let is_llvm_rc = rc_exe
        .file_name()
        .and_then(|n| n.to_str())
        .map(|n| n.to_ascii_lowercase().contains("llvm-rc"))
        .unwrap_or(false);

    let mut cmd = Command::new(&rc_exe);
    if !is_llvm_rc {{
        cmd.arg("/nologo");
    }}
    cmd.arg("/fo").arg(&res_path).arg(&rc_path);

    match cmd.output() {{
        Ok(output) if output.status.success() => {{
            println!("cargo:rustc-link-arg-bin={bin_name}={{}}", res_path.display());
        }}
        Ok(output) => {{
            let stderr = String::from_utf8_lossy(&output.stderr);
            println!("cargo:warning=Windows resource compiler failed: {{stderr}}");
        }}
        Err(err) => {{
            println!("cargo:warning=Failed to invoke Windows resource compiler: {{err}}");
        }}
    }}
}}

fn find_resource_compiler() -> Option<PathBuf> {{
    if let Ok(explicit) = env::var("RC")
        && !explicit.is_empty()
    {{
        return Some(PathBuf::from(explicit));
    }}
    for candidate in ["rc.exe", "llvm-rc.exe", "llvm-rc"] {{
        if command_exists(candidate) {{
            return Some(PathBuf::from(candidate));
        }}
    }}
    find_windows_sdk_rc()
}}

fn command_exists(exe: &str) -> bool {{
    let Some(path_var) = env::var_os("PATH") else {{
        return false;
    }};
    env::split_paths(&path_var).any(|dir| dir.join(exe).is_file())
}}

fn find_windows_sdk_rc() -> Option<PathBuf> {{
    let arch = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {{
        Ok("x86_64") => "x64",
        Ok("x86") => "x86",
        Ok("aarch64") => "arm64",
        _ => "x64",
    }};
    let program_files_x86 =
        env::var("ProgramFiles(x86)").unwrap_or_else(|_| r"C:\Program Files (x86)".to_string());
    let kits_bin = Path::new(&program_files_x86)
        .join("Windows Kits")
        .join("10")
        .join("bin");
    let mut versions: Vec<PathBuf> = fs::read_dir(&kits_bin)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    versions.sort();
    versions.reverse();
    for version_dir in versions {{
        let candidate = version_dir.join(arch).join("rc.exe");
        if candidate.is_file() {{
            return Some(candidate);
        }}
    }}
    None
}}
"#
    );

    write_if_changed(&rc_path, &rc)?;
    write_if_changed(&build_rs_path, &build_rs)?;
    Ok(())
}

fn normalize_toml_path(path: &Path) -> String {
    path.to_string_lossy()
        .trim_start_matches(r"\\?\")
        .replace('\\', "/")
}

fn write_if_changed(path: &Path, content: &str) -> Result<(), PublishError> {
    if let Ok(existing) = std::fs::read_to_string(path)
        && existing == content
    {
        return Ok(());
    }
    std::fs::write(path, content)
        .map_err(|e| PublishError::Io(format!("failed to write '{}': {e}", path.display())))
}
