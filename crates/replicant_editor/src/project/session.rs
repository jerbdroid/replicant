//! Global editor session persistence (`editor_session.json`) and per-project
//! session persistence (`<project>/.replicant/session.json`).

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::project::manifest::{LoadedProject, PROJECT_MANIFEST_FILE, canonicalize_clean};

pub const DEFAULT_HIERARCHY_WIDTH: f32 = 230.0;
pub const MIN_HIERARCHY_WIDTH: f32 = 160.0;
pub const MAX_HIERARCHY_WIDTH: f32 = 520.0;

pub const DEFAULT_INSPECTOR_WIDTH: f32 = 280.0;
pub const MIN_INSPECTOR_WIDTH: f32 = 220.0;
pub const MAX_INSPECTOR_WIDTH: f32 = 640.0;

pub const DEFAULT_BOTTOM_HEIGHT: f32 = 190.0;
pub const MIN_BOTTOM_HEIGHT: f32 = 80.0;
pub const MAX_BOTTOM_HEIGHT: f32 = 560.0;

pub const DEFAULT_SPLIT_RATIO: f32 = 0.5;
pub const MIN_SPLIT_RATIO: f32 = 0.2;
pub const MAX_SPLIT_RATIO: f32 = 0.8;

const MAX_RECENT_PROJECTS: usize = 10;
const MAX_RECENT_COMMANDS: usize = 20;
const SESSION_SCHEMA_VERSION: u32 = 1;

/// Persisted panel dimensions for [`crate::ui::EditorWorkspace`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EditorLayoutPrefs {
    #[serde(default = "default_hierarchy_width")]
    pub hierarchy_width: f32,
    #[serde(default = "default_inspector_width")]
    pub inspector_width: f32,
    #[serde(default = "default_bottom_height")]
    pub bottom_height: f32,
    #[serde(default = "default_split_ratio")]
    pub split_ratio: f32,
}

fn default_hierarchy_width() -> f32 {
    DEFAULT_HIERARCHY_WIDTH
}
fn default_inspector_width() -> f32 {
    DEFAULT_INSPECTOR_WIDTH
}
fn default_bottom_height() -> f32 {
    DEFAULT_BOTTOM_HEIGHT
}
fn default_split_ratio() -> f32 {
    DEFAULT_SPLIT_RATIO
}

impl Default for EditorLayoutPrefs {
    fn default() -> Self {
        Self {
            hierarchy_width: DEFAULT_HIERARCHY_WIDTH,
            inspector_width: DEFAULT_INSPECTOR_WIDTH,
            bottom_height: DEFAULT_BOTTOM_HEIGHT,
            split_ratio: DEFAULT_SPLIT_RATIO,
        }
    }
}

impl EditorLayoutPrefs {
    #[must_use]
    pub fn clamped(mut self) -> Self {
        if !self.hierarchy_width.is_finite() {
            self.hierarchy_width = DEFAULT_HIERARCHY_WIDTH;
        }
        if !self.inspector_width.is_finite() {
            self.inspector_width = DEFAULT_INSPECTOR_WIDTH;
        }
        if !self.bottom_height.is_finite() {
            self.bottom_height = DEFAULT_BOTTOM_HEIGHT;
        }
        if !self.split_ratio.is_finite() {
            self.split_ratio = DEFAULT_SPLIT_RATIO;
        }
        self.hierarchy_width = self
            .hierarchy_width
            .clamp(MIN_HIERARCHY_WIDTH, MAX_HIERARCHY_WIDTH);
        self.inspector_width = self
            .inspector_width
            .clamp(MIN_INSPECTOR_WIDTH, MAX_INSPECTOR_WIDTH);
        self.bottom_height = self
            .bottom_height
            .clamp(MIN_BOTTOM_HEIGHT, MAX_BOTTOM_HEIGHT);
        self.split_ratio = self.split_ratio.clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
        self
    }

    fn parse_legacy_cfg(contents: &str) -> Self {
        let mut prefs = Self::default();
        for line in contents.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, val)) = line.split_once('=') else {
                continue;
            };
            let Ok(num) = val.trim().parse::<f32>() else {
                continue;
            };
            if !num.is_finite() {
                continue;
            }
            match key.trim() {
                "hierarchy_width" => prefs.hierarchy_width = num,
                "inspector_width" => prefs.inspector_width = num,
                "bottom_height" => prefs.bottom_height = num,
                "split_ratio" => prefs.split_ratio = num,
                _ => {}
            }
        }
        prefs.clamped()
    }
}

/// Entry in the MRU recent projects list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecentProject {
    pub path: PathBuf,
    pub name: String,
    #[serde(default)]
    pub last_opened_unix_secs: u64,
}

/// Individual debug gizmo categories controllable in the editor toolbar popover.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DebugGizmoCategory {
    Master,
    Colliders,
    LightOccluders,
    Lights,
    Cameras,
    Audio,
}

/// Scope for debug gizmo settings (Edit or Play override targeting).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DebugGizmoMode {
    Edit,
    Play,
}

/// Optional per-mode overrides for debug gizmos; `None` inherits the shared default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugGizmoOverrides {
    #[serde(default)]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub colliders: Option<bool>,
    #[serde(default)]
    pub light_occluders: Option<bool>,
    #[serde(default)]
    pub lights: Option<bool>,
    /// Edit-mode-only (`Camera2d` frame previews are never shown in Play mode).
    #[serde(default)]
    pub cameras: Option<bool>,
    #[serde(default)]
    pub audio: Option<bool>,
}

impl DebugGizmoOverrides {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.enabled.is_none()
            && self.colliders.is_none()
            && self.light_occluders.is_none()
            && self.lights.is_none()
            && self.cameras.is_none()
            && self.audio.is_none()
    }

    #[must_use]
    pub const fn get(&self, category: DebugGizmoCategory) -> Option<bool> {
        match category {
            DebugGizmoCategory::Master => self.enabled,
            DebugGizmoCategory::Colliders => self.colliders,
            DebugGizmoCategory::LightOccluders => self.light_occluders,
            DebugGizmoCategory::Lights => self.lights,
            DebugGizmoCategory::Cameras => self.cameras,
            DebugGizmoCategory::Audio => self.audio,
        }
    }

    pub fn set(&mut self, category: DebugGizmoCategory, value: Option<bool>) {
        match category {
            DebugGizmoCategory::Master => self.enabled = value,
            DebugGizmoCategory::Colliders => self.colliders = value,
            DebugGizmoCategory::LightOccluders => self.light_occluders = value,
            DebugGizmoCategory::Lights => self.lights = value,
            DebugGizmoCategory::Cameras => self.cameras = value,
            DebugGizmoCategory::Audio => self.audio = value,
        }
    }
}

/// Resolved effective debug gizmo visibility for a single mode (Edit or Play).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedDebugGizmos {
    pub enabled: bool,
    pub colliders: bool,
    pub light_occluders: bool,
    pub lights: bool,
    pub cameras: bool,
    pub audio: bool,
}

/// Shared debug gizmo preferences with optional independent Edit / Play overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugGizmoPrefs {
    /// Shared master toggle.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Shared `Collider2d` / `Collider3d` wireframe toggle.
    #[serde(default = "default_true")]
    pub colliders: bool,
    /// Shared `LightOccluder2d` wireframe toggle.
    #[serde(default = "default_true")]
    pub light_occluders: bool,
    /// Shared `PointLight2d` radius/cone wireframe toggle.
    #[serde(default = "default_true")]
    pub lights: bool,
    /// `Camera2d` viewport frame preview toggle (Edit mode only).
    #[serde(default = "default_true")]
    pub cameras: bool,
    /// Shared spatial `AudioSource` / `AudioListener` gizmo toggle.
    #[serde(default)]
    pub audio: bool,
    /// Optional Edit-mode overrides (`None` inherits the shared value).
    #[serde(default)]
    pub edit_overrides: DebugGizmoOverrides,
    /// Optional Play-mode overrides (`None` inherits the shared value).
    #[serde(default)]
    pub play_overrides: DebugGizmoOverrides,
}

fn default_true() -> bool {
    true
}

impl Default for DebugGizmoPrefs {
    fn default() -> Self {
        Self {
            enabled: true,
            colliders: true,
            light_occluders: true,
            lights: true,
            cameras: true,
            audio: false,
            edit_overrides: DebugGizmoOverrides::default(),
            play_overrides: DebugGizmoOverrides::default(),
        }
    }
}

impl DebugGizmoPrefs {
    #[must_use]
    pub const fn shared(&self, category: DebugGizmoCategory) -> bool {
        match category {
            DebugGizmoCategory::Master => self.enabled,
            DebugGizmoCategory::Colliders => self.colliders,
            DebugGizmoCategory::LightOccluders => self.light_occluders,
            DebugGizmoCategory::Lights => self.lights,
            DebugGizmoCategory::Cameras => self.cameras,
            DebugGizmoCategory::Audio => self.audio,
        }
    }

    pub fn set_shared(&mut self, category: DebugGizmoCategory, enabled: bool) {
        match category {
            DebugGizmoCategory::Master => self.enabled = enabled,
            DebugGizmoCategory::Colliders => self.colliders = enabled,
            DebugGizmoCategory::LightOccluders => self.light_occluders = enabled,
            DebugGizmoCategory::Lights => self.lights = enabled,
            DebugGizmoCategory::Cameras => self.cameras = enabled,
            DebugGizmoCategory::Audio => self.audio = enabled,
        }
    }

    #[must_use]
    pub const fn overrides(&self, mode: DebugGizmoMode) -> &DebugGizmoOverrides {
        match mode {
            DebugGizmoMode::Edit => &self.edit_overrides,
            DebugGizmoMode::Play => &self.play_overrides,
        }
    }

    pub fn overrides_mut(&mut self, mode: DebugGizmoMode) -> &mut DebugGizmoOverrides {
        match mode {
            DebugGizmoMode::Edit => &mut self.edit_overrides,
            DebugGizmoMode::Play => &mut self.play_overrides,
        }
    }

    /// Resolves effective per-category visibility for `mode`, applying master gating
    /// and ensuring `cameras` is always `false` in Play mode.
    #[must_use]
    pub const fn resolve(&self, mode: DebugGizmoMode) -> ResolvedDebugGizmos {
        let ov = self.overrides(mode);
        let master = match ov.enabled {
            Some(v) => v,
            None => self.enabled,
        };
        let colliders = master
            && match ov.colliders {
                Some(v) => v,
                None => self.colliders,
            };
        let light_occluders = master
            && match ov.light_occluders {
                Some(v) => v,
                None => self.light_occluders,
            };
        let lights = master
            && match ov.lights {
                Some(v) => v,
                None => self.lights,
            };
        let cameras = match mode {
            DebugGizmoMode::Edit => {
                master
                    && match ov.cameras {
                        Some(v) => v,
                        None => self.cameras,
                    }
            }
            DebugGizmoMode::Play => false,
        };
        let audio = master
            && match ov.audio {
                Some(v) => v,
                None => self.audio,
            };
        ResolvedDebugGizmos {
            enabled: master,
            colliders,
            light_occluders,
            lights,
            cameras,
            audio,
        }
    }

    /// Resolves the raw (non-master-gated) value of a single category for `mode`.
    #[must_use]
    pub const fn resolve_raw(&self, mode: DebugGizmoMode, category: DebugGizmoCategory) -> bool {
        let ov = self.overrides(mode);
        match ov.get(category) {
            Some(v) => v,
            None => self.shared(category),
        }
    }

    #[must_use]
    pub const fn has_overrides(&self, mode: DebugGizmoMode) -> bool {
        !self.overrides(mode).is_empty()
    }
}

/// Global editor state persisted in the user's OS config directory (`editor_session.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EditorSession {
    #[serde(default = "default_session_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub last_project: Option<PathBuf>,
    #[serde(default)]
    pub recent_projects: Vec<RecentProject>,
    #[serde(default)]
    pub layout: EditorLayoutPrefs,
    #[serde(default = "default_format_on_save")]
    pub format_on_save: bool,
    #[serde(default = "default_show_colliders_in_play")]
    pub show_colliders_in_play: bool,
    #[serde(default)]
    pub debug_gizmos: DebugGizmoPrefs,
    #[serde(default)]
    pub recent_commands: Vec<String>,
}

fn default_session_version() -> u32 {
    SESSION_SCHEMA_VERSION
}

fn default_format_on_save() -> bool {
    true
}

fn default_show_colliders_in_play() -> bool {
    true
}

impl Default for EditorSession {
    fn default() -> Self {
        Self {
            schema_version: SESSION_SCHEMA_VERSION,
            last_project: None,
            recent_projects: Vec::new(),
            layout: EditorLayoutPrefs::default(),
            format_on_save: default_format_on_save(),
            show_colliders_in_play: default_show_colliders_in_play(),
            debug_gizmos: DebugGizmoPrefs::default(),
            recent_commands: Vec::new(),
        }
    }
}

impl EditorSession {
    /// Returns the OS-native path to `editor_session.json`.
    #[must_use]
    pub fn config_path() -> Option<PathBuf> {
        Self::config_dir().map(|dir| dir.join("editor_session.json"))
    }

    fn config_dir() -> Option<PathBuf> {
        #[cfg(target_os = "windows")]
        {
            std::env::var_os("LOCALAPPDATA").map(|dir| PathBuf::from(dir).join("replicant"))
        }
        #[cfg(target_os = "macos")]
        {
            std::env::var_os("HOME").map(|home| {
                PathBuf::from(home)
                    .join("Library")
                    .join("Application Support")
                    .join("replicant")
            })
        }
        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        {
            if let Some(dir) = std::env::var_os("XDG_CONFIG_HOME")
                && !dir.is_empty()
            {
                return Some(PathBuf::from(dir).join("replicant"));
            }
            std::env::var_os("HOME")
                .map(|home| PathBuf::from(home).join(".config").join("replicant"))
        }
    }

    /// Loads `editor_session.json` from the default config directory, pruning any recent
    /// projects whose directories no longer exist on disk, and falling back to migrating
    /// legacy `editor_layout.cfg` if present.
    #[must_use]
    pub fn load() -> Self {
        let Some(path) = Self::config_path() else {
            return Self::default();
        };
        if path.is_file() {
            let mut session = Self::load_from_path(&path);
            if session.prune_missing_projects() {
                session.save();
            }
            return session;
        }
        // Migrate legacy layout config if it exists.
        let mut session = Self::default();
        if let Some(dir) = Self::config_dir() {
            let legacy = dir.join("editor_layout.cfg");
            if let Ok(contents) = std::fs::read_to_string(&legacy) {
                session.layout = EditorLayoutPrefs::parse_legacy_cfg(&contents);
            }
        }
        session
    }

    #[must_use]
    pub fn load_from_path(path: &Path) -> Self {
        let Ok(contents) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        match serde_json::from_str::<Self>(&contents) {
            Ok(mut session) => {
                session.layout = session.layout.clamped();
                // Migrate legacy `show_colliders_in_play` when `debug_gizmos` was not yet saved.
                if let Ok(raw) = serde_json::from_str::<serde_json::Value>(&contents)
                    && raw.get("debug_gizmos").is_none()
                    && !session.show_colliders_in_play
                {
                    session.debug_gizmos.play_overrides.colliders = Some(false);
                }
                session
            }
            Err(err) => {
                log::warn!(
                    "Failed to parse editor session '{}': {err}",
                    path.display()
                );
                Self::default()
            }
        }
    }

    /// Records a Command Palette action ID at the front of the MRU list (deduplicated).
    pub fn record_command_executed(&mut self, command_id: &str) {
        self.recent_commands.retain(|id| id != command_id);
        self.recent_commands.insert(0, command_id.to_string());
        self.recent_commands.truncate(MAX_RECENT_COMMANDS);
    }

    /// Atomically saves `editor_session.json` to the default config directory.
    pub fn save(&self) {
        let Some(path) = Self::config_path() else {
            return;
        };
        if let Err(err) = self.save_to_path(&path) {
            log::warn!(
                "Failed to save editor session '{}': {err}",
                path.display()
            );
        }
    }

    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize editor session: {e}"))?;
        atomic_write_string(path, &json)
    }

    /// Records `project` as both `last_project` and the top entry in `recent_projects`.
    pub fn record_project_opened(&mut self, project: &LoadedProject) {
        let norm = canonicalize_clean(project.root());
        self.last_project = Some(norm.clone());
        self.recent_projects
            .retain(|r| canonicalize_clean(&r.path) != norm);
        self.recent_projects.insert(
            0,
            RecentProject {
                path: norm,
                name: project.name().to_owned(),
                last_opened_unix_secs: now_unix_secs(),
            },
        );
        self.recent_projects.truncate(MAX_RECENT_PROJECTS);
    }

    /// Clears `last_project` (e.g. when the user explicitly closes a project).
    pub fn clear_last_project(&mut self) {
        self.last_project = None;
    }

    /// Removes a stale/deleted project from `recent_projects` and `last_project`.
    pub fn remove_project(&mut self, path: &Path) {
        let norm = canonicalize_clean(path);
        if self
            .last_project
            .as_deref()
            .is_some_and(|p| canonicalize_clean(p) == norm)
        {
            self.last_project = None;
        }
        self.recent_projects
            .retain(|r| canonicalize_clean(&r.path) != norm);
    }

    /// Removes any entries in `recent_projects` (and `last_project`) whose project directory
    /// or `replicant.project.ron` manifest no longer exists on disk. Returns `true` if any
    /// stale entries were removed.
    pub fn prune_missing_projects(&mut self) -> bool {
        let before_recents = self.recent_projects.len();
        self.recent_projects
            .retain(|r| r.path.join(PROJECT_MANIFEST_FILE).is_file());
        let mut changed = self.recent_projects.len() != before_recents;
        if let Some(ref last) = self.last_project
            && !last.join(PROJECT_MANIFEST_FILE).is_file()
        {
            self.last_project = None;
            changed = true;
        }
        changed
    }
}

/// Per-project editor workspace state stored in `<project>/.replicant/session.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectSession {
    #[serde(default = "default_session_version")]
    pub schema_version: u32,
    /// Open `.rscene.ron` paths relative to the project's `assets_dir`.
    #[serde(default)]
    pub open_scenes: Vec<PathBuf>,
    #[serde(default)]
    pub active_scene_index: usize,
    /// Open `.rs` script paths relative to the project root.
    #[serde(default)]
    pub open_scripts: Vec<PathBuf>,
    #[serde(default)]
    pub active_script_index: Option<usize>,
    /// Recently opened workspace files (normalized forward-slash paths relative to project root).
    #[serde(default)]
    pub recent_files: Vec<String>,
    #[serde(default = "default_center_mode")]
    pub center_mode: String,
    #[serde(default = "default_left_panel")]
    pub left_panel: Option<String>,
    #[serde(default = "default_bottom_tab")]
    pub bottom_tab: String,
    #[serde(default = "default_right_panel")]
    pub right_panel: Option<String>,
    #[serde(default = "default_viewport_mode")]
    pub viewport_mode: String,
    #[serde(default = "default_gizmo_space")]
    pub gizmo_space: String,
    #[serde(default)]
    pub camera_2d_center: [f32; 2],
    #[serde(default = "default_camera_zoom")]
    pub camera_2d_zoom: f32,
}

fn default_center_mode() -> String {
    "scene".to_string()
}
fn default_left_panel() -> Option<String> {
    Some("hierarchy".to_string())
}
fn default_bottom_tab() -> String {
    "assets".to_string()
}
fn default_right_panel() -> Option<String> {
    Some("inspector".to_string())
}
fn default_viewport_mode() -> String {
    "2d".to_string()
}
fn default_gizmo_space() -> String {
    "world".to_string()
}
fn default_camera_zoom() -> f32 {
    1.0
}

impl Default for ProjectSession {
    fn default() -> Self {
        Self {
            schema_version: SESSION_SCHEMA_VERSION,
            open_scenes: Vec::new(),
            active_scene_index: 0,
            open_scripts: Vec::new(),
            active_script_index: None,
            recent_files: Vec::new(),
            center_mode: default_center_mode(),
            left_panel: default_left_panel(),
            bottom_tab: default_bottom_tab(),
            right_panel: default_right_panel(),
            viewport_mode: default_viewport_mode(),
            gizmo_space: default_gizmo_space(),
            camera_2d_center: [0.0, 0.0],
            camera_2d_zoom: 1.0,
        }
    }
}

impl ProjectSession {
    #[must_use]
    pub fn load(project: &LoadedProject) -> Option<Self> {
        let path = project.session_path();
        let contents = std::fs::read_to_string(&path).ok()?;
        match serde_json::from_str::<Self>(&contents) {
            Ok(session) => Some(session),
            Err(err) => {
                log::warn!(
                    "Failed to parse project session '{}': {err}",
                    path.display()
                );
                None
            }
        }
    }

    pub fn save(&self, project: &LoadedProject) {
        let path = project.session_path();
        match serde_json::to_string_pretty(self) {
            Ok(json) => {
                if let Err(err) = atomic_write_string(&path, &json) {
                    log::warn!(
                        "Failed to save project session '{}': {err}",
                        path.display()
                    );
                }
            }
            Err(err) => {
                log::warn!("Failed to serialize project session: {err}");
            }
        }
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn atomic_write_string(path: &Path, contents: &str) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create '{}': {e}", parent.display()))?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, contents)
        .map_err(|e| format!("Failed to write '{}': {e}", tmp.display()))?;
    if let Err(err) = std::fs::rename(&tmp, path) {
        // On Windows, rename over an existing file can occasionally fail if briefly held;
        // fall back to direct overwrite and clean up tmp.
        let _ = std::fs::remove_file(&tmp);
        std::fs::write(path, contents).map_err(|e2| {
            format!(
                "Failed to save '{}' (rename: {err}; fallback write: {e2})",
                path.display()
            )
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::manifest::ProjectTemplate;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "replicant_session_test_{tag}_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn editor_session_roundtrip_and_mru_dedup() {
        let dir = temp_dir("global");
        let p1 = LoadedProject::create(&dir, "Alpha", ProjectTemplate::Empty).unwrap();
        let p2 = LoadedProject::create(&dir, "Beta", ProjectTemplate::Empty).unwrap();

        let mut session = EditorSession::default();
        session.record_project_opened(&p1);
        session.record_project_opened(&p2);
        session.record_project_opened(&p1);

        assert_eq!(session.recent_projects.len(), 2);
        assert_eq!(session.recent_projects[0].name, "Alpha");
        assert_eq!(session.recent_projects[1].name, "Beta");
        assert_eq!(session.last_project.as_deref(), Some(p1.root()));

        let cfg = dir.join("editor_session.json");
        session.save_to_path(&cfg).unwrap();
        let loaded = EditorSession::load_from_path(&cfg);
        assert_eq!(loaded.recent_projects.len(), 2);
        assert_eq!(loaded.last_project, session.last_project);

        // Manually delete p2 on disk and verify prune_missing_projects removes it.
        LoadedProject::delete_directory(p2.root()).unwrap();
        assert!(session.prune_missing_projects());
        assert_eq!(session.recent_projects.len(), 1);
        assert_eq!(session.recent_projects[0].name, "Alpha");
        assert!(!session.prune_missing_projects());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn project_session_roundtrip() {
        let dir = temp_dir("project");
        let proj = LoadedProject::create(&dir, "Gamma", ProjectTemplate::Empty).unwrap();

        let ps = ProjectSession {
            open_scenes: vec![PathBuf::from("scenes/main.rscene.ron")],
            active_scene_index: 0,
            open_scripts: vec![PathBuf::from("scripts/src/lib.rs")],
            active_script_index: Some(0),
            center_mode: "split".to_string(),
            left_panel: None,
            bottom_tab: "console".to_string(),
            right_panel: Some("inspector".to_string()),
            viewport_mode: "2d".to_string(),
            camera_2d_center: [1.5, -2.0],
            camera_2d_zoom: 1.75,
            ..ProjectSession::default()
        };
        ps.save(&proj);

        let restored = ProjectSession::load(&proj).expect("should load saved session");
        assert_eq!(restored, ps);

        // Legacy session JSON without `left_panel` / `right_panel` defaults to open docks.
        let legacy: ProjectSession =
            serde_json::from_str(r#"{"center_mode":"scene","bottom_tab":"hidden"}"#).unwrap();
        assert_eq!(legacy.left_panel.as_deref(), Some("hierarchy"));
        assert_eq!(legacy.right_panel.as_deref(), Some("inspector"));
        assert_eq!(legacy.bottom_tab, "hidden");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn debug_gizmos_prefs_overrides_and_legacy_migration() {
        let mut prefs = DebugGizmoPrefs::default();
        assert_eq!(prefs.resolve(DebugGizmoMode::Edit).cameras, true);
        assert_eq!(prefs.resolve(DebugGizmoMode::Play).cameras, false);
        assert_eq!(prefs.resolve(DebugGizmoMode::Edit).audio, false);
        assert_eq!(prefs.resolve(DebugGizmoMode::Play).audio, false);

        // Shared toggle affects both modes unless overridden.
        prefs.set_shared(DebugGizmoCategory::LightOccluders, false);
        assert!(!prefs.resolve(DebugGizmoMode::Edit).light_occluders);
        assert!(!prefs.resolve(DebugGizmoMode::Play).light_occluders);

        prefs.set_shared(DebugGizmoCategory::Audio, true);
        assert!(prefs.resolve(DebugGizmoMode::Edit).audio);
        assert!(prefs.resolve(DebugGizmoMode::Play).audio);

        // Override turns occluders back on in Play only.
        prefs
            .overrides_mut(DebugGizmoMode::Play)
            .set(DebugGizmoCategory::LightOccluders, Some(true));
        assert!(!prefs.resolve(DebugGizmoMode::Edit).light_occluders);
        assert!(prefs.resolve(DebugGizmoMode::Play).light_occluders);
        assert!(prefs.has_overrides(DebugGizmoMode::Play));
        assert!(!prefs.has_overrides(DebugGizmoMode::Edit));

        // Master override false gates every category in that mode.
        prefs
            .overrides_mut(DebugGizmoMode::Play)
            .set(DebugGizmoCategory::Master, Some(false));
        let play = prefs.resolve(DebugGizmoMode::Play);
        assert!(
            !play.enabled
                && !play.colliders
                && !play.light_occluders
                && !play.lights
                && !play.audio
        );

        // Legacy session JSON with `show_colliders_in_play: false` migrates into play override.
        let dir = temp_dir("legacy_gizmos");
        let path = dir.join("editor_session.json");
        std::fs::write(&path, r#"{"show_colliders_in_play": false}"#).unwrap();
        let migrated = EditorSession::load_from_path(&path);
        assert_eq!(migrated.debug_gizmos.play_overrides.colliders, Some(false));
        assert!(!migrated.debug_gizmos.resolve(DebugGizmoMode::Play).colliders);
        assert!(migrated.debug_gizmos.resolve(DebugGizmoMode::Edit).colliders);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
