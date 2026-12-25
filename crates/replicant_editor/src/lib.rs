//! GPUI-based Editor workspace crate for the Replicant engine.

pub mod commands;
pub mod editor;
pub mod host;
pub mod lsp;
pub mod registry;
pub mod ui;
pub mod viewport;

use std::cell::RefCell;
use std::rc::Rc;

use gpui::{
    AppContext, Application, Bounds, Size, TitlebarOptions, WindowBounds, WindowDecorations,
    WindowOptions, point, px,
};

pub use commands::{
    DeleteEntityCommand, EditorCommand, EntityPreset, ReparentEntityCommand, SetCamera2dCommand,
    SetComponentCommand, SetComponentValueCommand, SetPointLight2dCommand, SetSortOrder2dCommand,
    SetSpriteCommand, SetTransformCommand, SpawnEntityCommand, UndoStack,
};
pub use host::{
    ActiveViewportSink, AssetEntry, AssetKind, CVarSnapshot, EditorConfig, EditorMode, EditorStats,
    EngineHost, EntityKind, HierarchyEntry, InspectedEntity, PlaySessionSnapshot,
    ReadbackFrameSink, SharedSurfaceCapabilities, SharedSurfaceFrameSink, ViewportFrameSink,
    ViewportSinkKind,
};
pub use registry::{
    AddableComponentEntry, ComponentDomain, EditorComponentDesc, EditorComponentRegistry,
};
pub use editor::{RustHighlighter, ScriptDocument};
pub use ui::{
    AssetBrowserPanel, ConsolePanel, EditorChanged, EditorWorkspace, HierarchyPanel,
    InspectorPanel, OpenScriptFile, ScriptEditorPanel, TitleBar, ViewportPanel,
};
pub use viewport::{
    EditorCamera2d, EditorCamera2dTag, EditorGizmoState, GizmoAxis, GizmoTool, ViewportMode,
};

/// Top-level builder for launching the GPUI-hosted Replicant Editor.
pub struct EditorApp {
    config: EditorConfig,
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
            config: EditorConfig::default(),
        }
    }

    #[must_use]
    pub fn with_config(mut self, config: EditorConfig) -> Self {
        self.config = config;
        self
    }

    /// Starts the GPUI application event loop and opens the main editor window.
    pub fn run(self) {
        let config = self.config;
        let title = config.title.clone();

        Application::new().run(move |cx| {
            let host = match EngineHost::new(config.clone()) {
                Ok(host) => Rc::new(RefCell::new(host)),
                Err(err) => {
                    log::error!("Failed to initialize Replicant EngineHost: {err}");
                    cx.quit();
                    return;
                }
            };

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

            let host_for_window = Rc::clone(&host);
            let _ = cx.open_window(window_options, move |_window, cx| {
                cx.new(|cx| EditorWorkspace::new(host_for_window, cx))
            });
            cx.activate(true);
        });
    }
}
