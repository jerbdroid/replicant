pub mod camera;
pub mod gizmos;
pub mod picking;

pub use camera::{
    EditorCamera2d, EditorCamera2dTag, draw_editor_2d_grid_system, sync_editor_camera_2d_system,
};
pub use gizmos::{
    EditorGizmoState, GizmoAxis, GizmoFrame2d, GizmoSpace, GizmoTool, MIN_SPRITE_SIZE,
    apply_gizmo_drag_2d, apply_sprite_size_drag_2d, draw_editor_2d_gizmos_system,
    hit_test_gizmo_2d, is_primitive_sprite,
};
pub use picking::{pick_entity_2d, pick_entity_2d_in_layers};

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
