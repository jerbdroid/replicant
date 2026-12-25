//! Project manifest (`replicant.project.ron`) and isolated directory scaffolding.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Canonical filename for a Replicant editor project manifest at the project root.
pub const PROJECT_MANIFEST_FILE: &str = "replicant.project.ron";

/// Current manifest schema version.
pub const PROJECT_MANIFEST_VERSION: u32 = 1;

/// Starter template used when creating a new Replicant project.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProjectTemplate {
    /// Creates a starter 2D scene with a few sprites so the viewport is immediately interactive.
    #[default]
    Starter2d,
    /// Creates an empty project with a blank default scene.
    Empty,
}

impl ProjectTemplate {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Starter2d => "2D Starter",
            Self::Empty => "Empty",
        }
    }
}

/// Serialized contents of `replicant.project.ron`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectManifest {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub name: String,
    #[serde(default)]
    pub default_scene: Option<PathBuf>,
    #[serde(default = "default_assets_dir")]
    pub assets_dir: PathBuf,
    #[serde(default = "default_scripts_dir")]
    pub scripts_dir: PathBuf,
    #[serde(default)]
    pub sdk_path: Option<PathBuf>,
}

fn default_schema_version() -> u32 {
    PROJECT_MANIFEST_VERSION
}

fn default_assets_dir() -> PathBuf {
    PathBuf::from("assets")
}

fn default_scripts_dir() -> PathBuf {
    PathBuf::from("scripts")
}

impl ProjectManifest {
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            schema_version: PROJECT_MANIFEST_VERSION,
            name: name.into(),
            default_scene: Some(PathBuf::from("scenes/main.rscene.ron")),
            assets_dir: default_assets_dir(),
            scripts_dir: default_scripts_dir(),
            sdk_path: None,
        }
    }

    pub fn to_ron_pretty(&self) -> Result<String, String> {
        let cfg = ron::ser::PrettyConfig::new()
            .struct_names(false)
            .enumerate_arrays(false);
        ron::ser::to_string_pretty(self, cfg)
            .map_err(|e| format!("Failed to serialize project manifest: {e}"))
    }

    pub fn from_ron(input: &str) -> Result<Self, String> {
        ron::from_str::<Self>(input).map_err(|e| format!("Failed to parse project manifest: {e}"))
    }
}

/// Validated, active editor project rooted at an isolated directory on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedProject {
    root: PathBuf,
    manifest: ProjectManifest,
}

impl LoadedProject {
    /// Opens an existing Replicant project from either its root directory or its
    /// `replicant.project.ron` manifest file.
    pub fn open(path: &Path) -> Result<Self, String> {
        let (root_raw, manifest_path) = if path.is_file() {
            let file_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            if !file_name.eq_ignore_ascii_case(PROJECT_MANIFEST_FILE) {
                return Err(format!(
                    "Expected '{PROJECT_MANIFEST_FILE}' or a project directory, got '{}'",
                    path.display()
                ));
            }
            let parent = path
                .parent()
                .ok_or_else(|| format!("Invalid project manifest path '{}'", path.display()))?;
            (parent.to_path_buf(), path.to_path_buf())
        } else if path.is_dir() {
            let mf = path.join(PROJECT_MANIFEST_FILE);
            if !mf.is_file() {
                return Err(format!(
                    "Directory '{}' does not contain '{PROJECT_MANIFEST_FILE}'",
                    path.display()
                ));
            }
            (path.to_path_buf(), mf)
        } else {
            return Err(format!("Project path '{}' does not exist", path.display()));
        };

        let root = canonicalize_clean(&root_raw);
        let raw = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("Failed to read '{}': {e}", manifest_path.display()))?;
        let manifest = ProjectManifest::from_ron(&raw)?;
        if manifest.name.trim().is_empty() {
            return Err("Project manifest has an empty `name`".to_string());
        }

        let loaded = Self { root, manifest };
        // Ensure the assets directory exists so VFS mounting never fails on fresh clones.
        let assets = loaded.assets_dir();
        if !assets.is_dir() {
            std::fs::create_dir_all(&assets).map_err(|e| {
                format!(
                    "Failed to create project assets directory '{}': {e}",
                    assets.display()
                )
            })?;
        }
        Ok(loaded)
    }

    /// Creates a brand-new isolated Replicant project inside `parent_dir/<dir_name>`.
    pub fn create(
        parent_dir: &Path,
        name: &str,
        template: ProjectTemplate,
    ) -> Result<Self, String> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err("Project name cannot be empty".to_string());
        }
        let dir_name = sanitize_project_dir_name(trimmed);
        if dir_name.is_empty() {
            return Err("Project name must contain at least one alphanumeric character".to_string());
        }

        let project_root = parent_dir.join(&dir_name);
        if project_root.exists() {
            let is_non_empty = std::fs::read_dir(&project_root)
                .map(|mut it| it.next().is_some())
                .unwrap_or(true);
            if is_non_empty {
                return Err(format!(
                    "Target project directory '{}' already exists and is not empty",
                    project_root.display()
                ));
            }
        }

        let manifest = ProjectManifest::new(trimmed);
        std::fs::create_dir_all(&project_root)
            .map_err(|e| format!("Failed to create '{}': {e}", project_root.display()))?;

        let root = canonicalize_clean(&project_root);
        let loaded = Self { root, manifest };

        // Create standard isolated directory layout.
        for dir in [
            loaded.assets_dir(),
            loaded.scenes_dir(),
            loaded.assets_dir().join("textures"),
            loaded.scripts_wasm_output_dir(),
            loaded.scripts_dir().join("src"),
            loaded.local_state_dir(),
        ] {
            std::fs::create_dir_all(&dir)
                .map_err(|e| format!("Failed to create '{}': {e}", dir.display()))?;
        }

        // Write replicant.project.ron.
        let manifest_ron = loaded.manifest.to_ron_pretty()?;
        std::fs::write(loaded.manifest_path(), format!("{manifest_ron}\n"))
            .map_err(|e| format!("Failed to write '{}': {e}", loaded.manifest_path().display()))?;

        // Write .gitignore for local editor state and build artifacts.
        let gitignore_path = loaded.root.join(".gitignore");
        if !gitignore_path.exists() {
            let gitignore = "\
# Replicant local editor state & build cache
.replicant/
scripts/target/
assets/scripts/*.wasm
assets/scripts/*.wasm.tmp
";
            let _ = std::fs::write(&gitignore_path, gitignore);
        }

        // Scaffold the isolated scripts crate immediately so LSP and builds work out of the box.
        loaded.ensure_scripts_crate()?;

        // Store template hint via default scene creation handled by caller (or empty scene).
        let _ = template;
        Ok(loaded)
    }

    /// Ensures `<project>/scripts/Cargo.toml` and `<project>/scripts/src/lib.rs` exist.
    pub fn ensure_scripts_crate(&self) -> Result<PathBuf, String> {
        let scripts_dir = self.scripts_dir();
        let manifest_path = scripts_dir.join("Cargo.toml");
        if manifest_path.is_file() {
            return Ok(manifest_path);
        }

        let src_dir = scripts_dir.join("src");
        std::fs::create_dir_all(&src_dir)
            .map_err(|e| format!("Failed to create '{}': {e}", src_dir.display()))?;

        let sdk_path = self.resolve_sdk_path();
        let sdk_str = sdk_path
            .to_string_lossy()
            .trim_start_matches(r"\\?\")
            .replace('\\', "/");

        let cargo_toml = format!(
            "[package]\n\
name = \"game_scripts\"\n\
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
[profile.dev]\n\
debug = false\n\
opt-level = 1\n"
        );
        std::fs::write(&manifest_path, cargo_toml)
            .map_err(|e| format!("Failed to write '{}': {e}", manifest_path.display()))?;

        let lib_rs = "\
use replicant_script_sdk::prelude::*;

// [replicant:mods]

fn register(app: &mut ScriptApp) {
    let _ = app;
    // [replicant:register]
}

replicant_script_sdk::export_script_module!(register);
";
        let lib_path = src_dir.join("lib.rs");
        if !lib_path.exists() {
            std::fs::write(&lib_path, lib_rs)
                .map_err(|e| format!("Failed to write '{}': {e}", lib_path.display()))?;
        }

        Ok(manifest_path)
    }

    /// Permanently deletes an isolated Replicant project directory from disk after verifying
    /// that it contains [`PROJECT_MANIFEST_FILE`] (preventing accidental deletion of arbitrary
    /// directories).
    pub fn delete_directory(project_root: &Path) -> Result<(), String> {
        if project_root.parent().is_none() {
            return Err("Refusing to delete a filesystem root directory".to_string());
        }
        if !project_root.exists() {
            return Ok(());
        }
        let manifest_path = project_root.join(PROJECT_MANIFEST_FILE);
        if !manifest_path.is_file() {
            return Err(format!(
                "Refusing to delete '{}': missing '{PROJECT_MANIFEST_FILE}'",
                project_root.display()
            ));
        }
        std::fs::remove_dir_all(project_root).map_err(|e| {
            format!(
                "Failed to delete project directory '{}': {e}",
                project_root.display()
            )
        })
    }

    /// Resolves `replicant_script_sdk` path from manifest override, `REPLICANT_SDK_PATH` env var,
    /// or the editor crate's workspace sibling directory.
    #[must_use]
    pub fn resolve_sdk_path(&self) -> PathBuf {
        if let Some(ref explicit) = self.manifest.sdk_path {
            let resolved = if explicit.is_absolute() {
                explicit.clone()
            } else {
                self.root.join(explicit)
            };
            return canonicalize_clean(&resolved);
        }
        if let Some(env_sdk) = std::env::var_os("REPLICANT_SDK_PATH")
            && !env_sdk.is_empty()
        {
            return canonicalize_clean(Path::new(&env_sdk));
        }
        let fallback = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../replicant_script_sdk");
        canonicalize_clean(&fallback)
    }

    #[inline]
    #[must_use]
    pub fn name(&self) -> &str {
        &self.manifest.name
    }

    #[inline]
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    #[inline]
    #[must_use]
    pub fn manifest(&self) -> &ProjectManifest {
        &self.manifest
    }

    #[must_use]
    pub fn manifest_path(&self) -> PathBuf {
        self.root.join(PROJECT_MANIFEST_FILE)
    }

    #[must_use]
    pub fn assets_dir(&self) -> PathBuf {
        self.root.join(&self.manifest.assets_dir)
    }

    #[must_use]
    pub fn scenes_dir(&self) -> PathBuf {
        self.assets_dir().join("scenes")
    }

    #[must_use]
    pub fn scripts_dir(&self) -> PathBuf {
        self.root.join(&self.manifest.scripts_dir)
    }

    #[must_use]
    pub fn scripts_manifest_path(&self) -> PathBuf {
        self.scripts_dir().join("Cargo.toml")
    }

    #[must_use]
    pub fn scripts_wasm_output_dir(&self) -> PathBuf {
        self.assets_dir().join("scripts")
    }

    #[must_use]
    pub fn local_state_dir(&self) -> PathBuf {
        self.root.join(".replicant")
    }

    #[must_use]
    pub fn cargo_target_dir(&self) -> PathBuf {
        self.local_state_dir().join("target")
    }

    #[must_use]
    pub fn session_path(&self) -> PathBuf {
        self.local_state_dir().join("session.json")
    }

    #[must_use]
    pub fn default_scene_abs_path(&self) -> Option<PathBuf> {
        self.manifest
            .default_scene
            .as_ref()
            .map(|rel| self.assets_dir().join(rel))
    }
}

/// Converts a human-readable project name into a filesystem-safe directory slug.
#[must_use]
pub fn sanitize_project_dir_name(name: &str) -> String {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_sep = false;
        } else if (ch == '-' || ch == '_' || ch.is_whitespace()) && !out.is_empty() && !prev_sep {
            out.push(if ch == '-' { '-' } else { '_' });
            prev_sep = true;
        }
    }
    while out.ends_with('_') || out.ends_with('-') {
        out.pop();
    }
    out
}

/// Returns the default parent folder suggested when creating a new project
/// (e.g. `~/ReplicantProjects`).
#[must_use]
pub fn default_projects_parent_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    let home = std::env::var_os("USERPROFILE").map(PathBuf::from);
    #[cfg(not(target_os = "windows"))]
    let home = std::env::var_os("HOME").map(PathBuf::from);

    home.unwrap_or_else(std::env::temp_dir)
        .join("ReplicantProjects")
}

pub(crate) fn canonicalize_clean(path: &Path) -> PathBuf {
    let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    #[cfg(target_os = "windows")]
    {
        let s = resolved.to_string_lossy();
        if let Some(stripped) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(stripped);
        }
    }
    resolved
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "replicant_proj_test_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn manifest_ron_roundtrip() {
        let mf = ProjectManifest::new("Space Shooter");
        let ron = mf.to_ron_pretty().unwrap();
        let parsed = ProjectManifest::from_ron(&ron).unwrap();
        assert_eq!(parsed, mf);
    }

    #[test]
    fn create_and_open_isolated_project() {
        let parent = temp_test_dir("create_open");
        let created = LoadedProject::create(&parent, "My Cool Game", ProjectTemplate::Starter2d)
            .expect("create should succeed");

        assert_eq!(created.name(), "My Cool Game");
        assert!(created.manifest_path().is_file());
        assert!(created.assets_dir().is_dir());
        assert!(created.scenes_dir().is_dir());
        assert!(created.scripts_manifest_path().is_file());
        assert!(created.scripts_dir().join("src/lib.rs").is_file());
        assert!(created.root().join(".gitignore").is_file());

        // Re-open by directory and by manifest file.
        let opened_dir = LoadedProject::open(created.root()).expect("open by dir");
        let opened_mf = LoadedProject::open(&created.manifest_path()).expect("open by manifest");
        assert_eq!(opened_dir, created);
        assert_eq!(opened_mf, created);

        // Creating again at the same location must fail cleanly.
        assert!(LoadedProject::create(&parent, "My Cool Game", ProjectTemplate::Empty).is_err());

        // Deleting a non-project directory must be refused.
        let non_proj = parent.join("random_dir");
        std::fs::create_dir_all(&non_proj).unwrap();
        assert!(LoadedProject::delete_directory(&non_proj).is_err());
        assert!(non_proj.is_dir());

        // Deleting a valid Replicant project removes its directory completely.
        LoadedProject::delete_directory(created.root()).expect("delete should succeed");
        assert!(!created.root().exists());

        let _ = std::fs::remove_dir_all(&parent);
    }

    #[test]
    fn sanitize_dir_name_handles_spaces_and_symbols() {
        assert_eq!(sanitize_project_dir_name("My Cool Game!"), "My_Cool_Game");
        assert_eq!(sanitize_project_dir_name("  hello-world  "), "hello-world");
        assert_eq!(sanitize_project_dir_name("///"), "");
    }
}
