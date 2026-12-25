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
name = \"{bin_name}\"\n\
version = \"0.1.0\"\n\
edition = \"2024\"\n\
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

    Ok(GeneratedLauncher {
        crate_dir,
        manifest_path,
        bin_name,
    })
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
