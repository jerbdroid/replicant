//! Re-exports shared project manifest types from [`replicant_project`].

pub use replicant_project::{
    AssetBundleMode, DEFAULT_SINGLE_BINARY_SIZE_THRESHOLD_BYTES, LoadedProject,
    PROJECT_MANIFEST_FILE, PROJECT_MANIFEST_VERSION, ProjectManifest, ProjectTemplate,
    PublishConfig, RenderPipelinePreset, canonicalize_clean, default_projects_parent_dir,
    sanitize_project_dir_name,
};
