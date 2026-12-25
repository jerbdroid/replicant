pub mod asset_browser;
pub mod console_panel;
pub mod hierarchy_panel;
pub mod inspector_panel;
pub mod title_bar;
pub mod viewport_panel;
pub mod window_controls;
pub mod workspace;

/// Lightweight GPUI event emitted by child panels when scene state or selection changes.
#[derive(Debug, Clone, Copy)]
pub struct EditorChanged;

pub use asset_browser::AssetBrowserPanel;
pub use console_panel::ConsolePanel;
pub use hierarchy_panel::HierarchyPanel;
pub use inspector_panel::InspectorPanel;
pub use title_bar::TitleBar;
pub use viewport_panel::ViewportPanel;
pub use workspace::EditorWorkspace;
