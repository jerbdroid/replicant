//! GPUI-based Editor workspace crate for the Replicant engine.

pub mod commands;
pub mod editor;
pub mod host;
pub mod lsp;
pub mod project;
pub mod registry;
pub mod svg_anim;
pub mod ui;
pub mod viewport;

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

use gpui::{
    AppContext, Bounds, Size, TaskExt, TitlebarOptions, WindowBounds, WindowDecorations,
    WindowOptions, point, px,
};

pub use commands::{
    DeleteEntityCommand, DuplicateOptions, DuplicateSubtreeCommand, EditorCommand, EntityPreset,
    ExternalEntityRefPolicy, PrefabDuplicatePolicy, RecenterOriginCommand, ReparentEntityCommand,
    SetCamera2dCommand,
    SetComponentCommand, SetComponentValueCommand, SetPointLight2dCommand, SetSortOrder2dCommand,
    SetSpriteCommand, SetTransformCommand, SpawnEntityCommand, UndoStack,
};
pub use editor::{RustHighlighter, ScriptDocument};
pub use host::{
    ActiveViewportSink, AssetEntry, AssetKind, CVarSnapshot, EditorConfig, EditorFocusPresentation,
    EditorFocusState, EditorMode, EditorStats, EngineHost, EntityKind, FocusBreadcrumbItem,
    FocusBreadcrumbSnapshot, FocusCameraSnapshot, FocusCameraSnapshot2d, FocusCameraSnapshot3d,
    FocusEditPolicy, FocusFrame, FocusSelectionSnapshot, FocusStack, HierarchyEntry,
    InspectedEntity, PlaySessionSnapshot, ReadbackFrameSink, SharedSurfaceCapabilities,
    SharedSurfaceFrameSink, ViewportFrame, ViewportFrameSink, ViewportSinkKind,
};
pub use project::{
    EditorLayoutPrefs, EditorSession, LoadedProject, PROJECT_MANIFEST_FILE, ProjectManifest,
    ProjectSession, ProjectTemplate, RecentProject,
};
pub use registry::{
    AddableComponentEntry, ComponentDomain, EditorComponentDesc, EditorComponentRegistry,
};
pub use svg_anim::{
    BindingHealthSummary, PickCandidate, SvgAnimCommand, SvgAnimEditorMode, SvgAnimEditorSession,
    SvgAnimTool, SvgAnimUndoStack, SvgGizmoFrame, TimelineViewMode, VariantBarSpan,
    compute_component_gizmo_frame, drag_pivot_in_local_space, pick_svg_components_at_doc_point,
    point_in_svg_path_geometry,
};
pub use ui::{
    AssetBrowserPanel, ConsolePanel, EditorChanged, EditorWorkspace, HierarchyPanel,
    InspectorPanel, OpenScriptFile, QuickInputEvent, QuickInputMode, QuickInputPanel,
    ScriptEditorPanel, SvgAnimStudioPanel, TitleBar, TitleBarAction, ViewportPanel,
};
use ui::assets::EditorAssets;
pub use viewport::{
    EditorCamera2d, EditorCamera2dTag, EditorGizmoState, GizmoAxis, GizmoFrame2d, GizmoSpace,
    GizmoTool, ViewportMode,
};

/// Top-level builder for launching the GPUI-hosted Replicant Editor.
pub struct EditorApp {
    config: EditorConfig,
    startup_project_path: Option<PathBuf>,
}

impl Default for EditorApp {
    fn default() -> Self {
        Self::new()
    }
}

impl EditorApp {
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: EditorConfig {
                spawn_demo_scene: false,
                sink_kind: ViewportSinkKind::from_env_or_default(),
                ..EditorConfig::default()
            },
            startup_project_path: None,
        }
    }

    #[must_use]
    pub fn with_config(mut self, config: EditorConfig) -> Self {
        self.config = config;
        self
    }

    #[must_use]
    pub fn with_startup_project_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.startup_project_path = Some(path.into());
        self
    }

    /// Starts the GPUI application event loop and opens the main editor window.
    pub fn run(self) {
        let mut config = self.config;
        let title = config.title.clone();
        let mut session = EditorSession::load();

        // Resolve initial project: CLI argument takes priority, then persisted `last_project`.
        let mut startup_error: Option<String> = None;
        if config.initial_project.is_none() {
            if let Some(cli_path) = self.startup_project_path {
                match LoadedProject::open(&cli_path) {
                    Ok(project) => {
                        session.record_project_opened(&project);
                        session.save();
                        config.initial_project = Some(project);
                    }
                    Err(err) => {
                        log::error!(
                            "Failed to open startup project '{}': {err}",
                            cli_path.display()
                        );
                        startup_error = Some(err);
                    }
                }
            } else if let Some(last_path) = session.last_project.clone() {
                match LoadedProject::open(&last_path) {
                    Ok(project) => {
                        session.record_project_opened(&project);
                        session.save();
                        config.initial_project = Some(project);
                    }
                    Err(err) => {
                        log::warn!(
                            "Last opened project '{}' is unavailable ({err}); returning to Project Hub",
                            last_path.display()
                        );
                        session.clear_last_project();
                        session.save();
                    }
                }
            }
        }

        let initial_project_session = config
            .initial_project
            .as_ref()
            .and_then(ProjectSession::load);

        gpui_platform::application()
            .with_assets(EditorAssets)
            .run(move |cx| {
            let bounds = Bounds::centered(
                None,
                Size {
                    width: px(1440.0),
                    height: px(900.0),
                },
                cx,
            );
            let window_options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some(title.clone().into()),
                    appears_transparent: true,
                    traffic_light_position: cfg!(target_os = "macos")
                        .then(|| point(px(9.0), px(9.0))),
                }),
                window_decorations: Some(WindowDecorations::Client),
                ..Default::default()
            };

            let config_for_window = config.clone();
            let session_for_window = session.clone();
            let proj_session_for_window = initial_project_session.clone();
            let err_for_window = startup_error.clone();
            cx.open_window(window_options, move |window, cx| {
                let mut host_config = config_for_window;
                #[cfg(target_os = "windows")]
                if host_config.graphics.preferred_adapter_luid.is_none() {
                    host_config.graphics.preferred_adapter_luid = window.adapter_luid();
                }

                let host = match EngineHost::new(host_config) {
                    Ok(host) => Rc::new(RefCell::new(host)),
                    Err(err) => {
                        log::error!("Failed to initialize Replicant EngineHost: {err}");
                        panic!("Failed to initialize Replicant EngineHost: {err}");
                    }
                };

                cx.new(|cx| {
                    EditorWorkspace::new_with_session(
                        host,
                        session_for_window,
                        proj_session_for_window,
                        err_for_window,
                        cx,
                    )
                })
            })
            .detach_and_log_err(cx);
            cx.activate(true);
        });
    }
}
