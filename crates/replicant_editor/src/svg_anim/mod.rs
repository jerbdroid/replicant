//! Editor rigging, animation authoring session, undo/redo commands,
//! geometry-aware SVG picking, and node-local pivot/TRS gizmo math.

pub mod picking;
pub mod session;

pub use picking::{
    PickCandidate, SvgGizmoFrame, compute_component_gizmo_frame, drag_pivot_in_local_space,
    pick_svg_components_at_doc_point, point_in_svg_path_geometry,
};
pub use session::{
    BindingHealthSummary, SvgAnimCommand, SvgAnimEditorMode, SvgAnimEditorSession, SvgAnimTool,
    SvgAnimUndoStack, TimelineViewMode, VariantBarSpan,
};
