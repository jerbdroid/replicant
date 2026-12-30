//! Dedicated editor project manifest, directory scaffolding, and global/per-project
//! session persistence.

pub mod manifest;
pub mod session;

pub use manifest::{
    LoadedProject, PROJECT_MANIFEST_FILE, ProjectManifest, ProjectTemplate,
    default_projects_parent_dir, sanitize_project_dir_name,
};
pub use session::{
    DEFAULT_BOTTOM_HEIGHT, DEFAULT_HIERARCHY_WIDTH, DEFAULT_INSPECTOR_WIDTH, DEFAULT_SPLIT_RATIO,
    DebugGizmoCategory, DebugGizmoMode, DebugGizmoOverrides, DebugGizmoPrefs, EditorLayoutPrefs,
    EditorSession, MAX_BOTTOM_HEIGHT, MAX_HIERARCHY_WIDTH, MAX_INSPECTOR_WIDTH, MAX_SPLIT_RATIO,
    MIN_BOTTOM_HEIGHT, MIN_HIERARCHY_WIDTH, MIN_INSPECTOR_WIDTH, MIN_SPLIT_RATIO, ProjectSession,
    RecentProject, ResolvedDebugGizmos,
};
