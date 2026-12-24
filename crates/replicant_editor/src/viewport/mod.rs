pub mod camera;

pub use camera::{EditorCamera2d, EditorCamera2dTag, draw_editor_2d_grid_system, sync_editor_camera_2d_system};

/// Active rendering and interaction mode for the editor viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewportMode {
    #[default]
    Mode2D,
    Mode3D,
}

impl ViewportMode {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Mode2D => "2D",
            Self::Mode3D => "3D",
        }
    }
}
