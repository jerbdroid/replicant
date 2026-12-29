pub mod camera;
pub mod gizmos;
pub mod highlight;
pub mod picking;

use glam::Vec2;
use replicant::{AssetServer, Sprite, TextureAtlas};

pub use camera::{
    EditorCamera2d, EditorCamera2dTag, draw_editor_2d_grid_system, sync_editor_camera_2d_system,
};
pub use gizmos::{
    EditorGizmoState, GizmoAxis, GizmoFrame2d, GizmoSpace, GizmoTool, MIN_SPRITE_SIZE,
    apply_gizmo_drag_2d, apply_sprite_size_drag_2d, draw_editor_2d_gizmos_system,
    hit_test_gizmo_2d, is_primitive_sprite,
};
pub use highlight::{
    build_hover_sprite_highlight_instances, upload_editor_hover_highlight_2d_system,
};
pub use picking::{pick_entity_2d, pick_entity_2d_in_layers};

/// Resolves the rendered world-space `(width, height)` of a 2D [`Sprite`] using the exact same
/// precedence as `extract_sprites_2d_system`:
/// 1. Explicit `sprite.custom_size`
/// 2. Atlas region pixel size divided by `sprite_ppu`
/// 3. Loaded `TextureAsset` pixel size divided by `sprite_ppu`
/// 4. Fallback `Vec2::ONE`
#[must_use]
pub fn resolve_sprite_world_size(
    sprite: &Sprite,
    assets: Option<&AssetServer>,
    sprite_ppu: f32,
) -> Vec2 {
    if let Some(size) = sprite.custom_size {
        return size;
    }
    let ppu = sprite_ppu.max(1e-4);
    if let (Some(atlas_handle), Some(region_id)) = (&sprite.atlas, sprite.region)
        && let Some(atlas) = assets.and_then(|s| s.get::<TextureAtlas>(atlas_handle.id()))
        && let Some(px) = atlas.pixel_size(region_id)
    {
        return px / ppu;
    }
    if let Some(svg_handle) = &sprite.svg
        && let Some(asset) =
            assets.and_then(|s| s.get::<replicant::assets::SvgAsset>(svg_handle.id()))
    {
        let src = match sprite.svg_bounds_mode {
            replicant::scene::SvgBoundsMode::ViewBox => {
                if !asset.view_box.is_empty() {
                    asset.view_box
                } else {
                    asset.content_bounds
                }
            }
            replicant::scene::SvgBoundsMode::Content => {
                if !asset.content_bounds.is_empty() {
                    asset.content_bounds
                } else {
                    asset.view_box
                }
            }
        };
        if !src.is_empty() {
            return src.size() * sprite.svg_units_per_svg_unit.max(1e-6);
        }
    }
    if let Some(tex_handle) = &sprite.texture
        && let Some(asset) = assets.and_then(|s| s.get(tex_handle.id()))
    {
        return Vec2::new(asset.width as f32, asset.height as f32) / ppu;
    }
    Vec2::ONE
}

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
