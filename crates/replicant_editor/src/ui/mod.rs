pub mod hierarchy_panel;
pub mod inspector_panel;
pub mod viewport_panel;
pub mod workspace;

/// Lightweight GPUI event emitted by child panels when scene state or selection changes.
#[derive(Debug, Clone, Copy)]
pub struct EditorChanged;

pub use hierarchy_panel::HierarchyPanel;
pub use inspector_panel::InspectorPanel;
pub use viewport_panel::ViewportPanel;
pub use workspace::EditorWorkspace;
