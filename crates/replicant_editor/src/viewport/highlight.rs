//! Shader-based smart selection highlight extraction and GPU upload for hovered 2D sprites
//! (textured, SDF primitive shapes, and vector SVG-backed sprites / `Svg2d` entities).

use cerberus::ecs::QueryView;
use cerberus::scheduler::{NonSendMut, Res, ResMut};
use glam::Vec2;
use replicant::assets::SvgAsset;
use replicant::gfx::{
    BindlessSamplerIndex, BindlessTextureIndex, Frame2dDraw, GpuSpriteInstance, GpuSvgInstance,
    GpuSvgNodeResolved, GraphicsEngine, RhiError, SPRITE_FLAG_FLIP_X, SPRITE_FLAG_FLIP_Y,
    SpriteFilter, SpriteHighlightStyle, SvgAssetGpu,
};
use replicant::plugins::Sprite2dGpuState;
use replicant::scene::scene_2d::eval_node_hierarchy_and_bounds;
use replicant::scene::{
    Frame2dStaging, SpriteShape, SpriteSlice, Svg2d, SvgNodeOverrides, compute_svg_to_world_affine,
};
use replicant::{
    AssetServer, EditorVisibilityFilter, GlobalTransform, OptRes, SceneMember, Sprite,
    TextureAtlas, entity_visible_to_view,
};

use super::{EditorCamera2d, EditorGizmoState, ViewportMode};
use crate::host::mode::EditorMode;

/// Builds GPU sprite instance(s) for a hovered 2D [`Sprite`] so the custom highlight shader
/// (`shaders/sprite_2d_highlight.slang`) can render a pixel-accurate silhouette outline and tint
/// over active sprite pixels and analytical SDF primitive shapes.
///
/// Returns an empty `Vec` if the sprite is hidden, SVG-backed (handled by
/// [`build_hover_svg_highlight_instance`]), or its texture/atlas is not yet loaded.
#[must_use]
pub fn build_hover_sprite_highlight_instances<F>(
    gtf: &GlobalTransform,
    sprite: &Sprite,
    nine_slice: Option<&SpriteSlice>,
    assets: Option<&AssetServer>,
    sprite_ppu: f32,
    sampler_for_filter: F,
) -> Vec<GpuSpriteInstance>
where
    F: Fn(SpriteFilter) -> BindlessSamplerIndex,
{
    if !sprite.visible || sprite.svg.is_some() {
        return Vec::new();
    }

    let (tex_bindless, tex_px_size): (Option<BindlessTextureIndex>, Option<Vec2>) =
        if let Some(ref handle) = sprite.texture {
            if let Some(asset) = assets.and_then(|s| s.get(handle.id())) {
                (
                    Some(asset.bindless_index),
                    Some(Vec2::new(asset.width as f32, asset.height as f32)),
                )
            } else {
                return Vec::new();
            }
        } else if let Some(bindless) = sprite.bindless_texture {
            (Some(bindless), None)
        } else {
            (None, None)
        };

    let (uv_min, uv_max, region_px_size) = if let Some((u0, u1)) = sprite.uv_rect {
        (u0, u1, None)
    } else if let (Some(atlas_handle), Some(region_id)) = (&sprite.atlas, sprite.region) {
        if let Some(atlas) = assets.and_then(|s| s.get::<TextureAtlas>(atlas_handle.id())) {
            if let Some((u0, u1)) = atlas.uv_rect(region_id) {
                (u0, u1, atlas.pixel_size(region_id))
            } else {
                return Vec::new();
            }
        } else {
            return Vec::new();
        }
    } else {
        ([0.0, 0.0], [1.0, 1.0], None)
    };

    let ppu = sprite_ppu.max(1e-4);
    let size = sprite.custom_size.unwrap_or_else(|| {
        region_px_size
            .or(tex_px_size)
            .map(|px| px / ppu)
            .unwrap_or(Vec2::ONE)
    });

    let world = gtf.to_mat4();
    let mut flags = 0u32;
    if sprite.flip_x {
        flags |= SPRITE_FLAG_FLIP_X;
    }
    if sprite.flip_y {
        flags |= SPRITE_FLAG_FLIP_Y;
    }
    let sampler = sampler_for_filter(sprite.filter);

    let mut instances = Vec::new();
    if let Some(slice) = nine_slice
        && matches!(sprite.shape, SpriteShape::Rect)
    {
        slice.expand_instances(
            world,
            size,
            sprite.anchor,
            uv_min,
            uv_max,
            sprite.color,
            flags,
            tex_bindless,
            sampler,
            |instance| instances.push(instance),
        );
    } else {
        let mut instance = GpuSpriteInstance::from_world_matrix(
            world,
            size,
            sprite.anchor,
            uv_min,
            uv_max,
            sprite.color,
            flags,
            tex_bindless,
            sampler,
        );
        sprite
            .shape
            .apply_to_instance(&mut instance, sprite.hard_edges);
        instances.push(instance);
    }

    instances
}

/// Builds a [`GpuSvgInstance`] and optional resolved [`GpuSvgNodeResolved`] overrides for a
/// hovered SVG-backed [`Sprite`] or standalone [`Svg2d`] entity so `shaders/svg_2d.slang::fs_main_highlight`
/// can render a resolution-independent vector silhouette outline + active-shape tint.
#[must_use]
pub fn build_hover_svg_highlight_instance(
    gtf: &GlobalTransform,
    svg: &Svg2d,
    overrides: Option<&SvgNodeOverrides>,
    assets: &AssetServer,
    style: SpriteHighlightStyle,
) -> Option<(SvgAssetGpu, GpuSvgInstance, Vec<GpuSvgNodeResolved>)> {
    if !svg.visible {
        return None;
    }
    let handle = svg.asset.as_ref()?;
    let asset = assets.get::<SvgAsset>(handle.id())?;
    if asset.gpu.index_count == 0 {
        return None;
    }

    let world = gtf.to_mat4();
    let (svg_to_world, _) = compute_svg_to_world_affine(svg, asset, world);

    let mut resolved_nodes = Vec::new();
    let (node_override_offset, node_override_count) =
        if let Some(ov) = overrides.filter(|o| !o.is_empty()) {
            let (off, count, _) = eval_node_hierarchy_and_bounds(asset, ov, &mut resolved_nodes);
            (off, count)
        } else {
            (0, 0)
        };

    let m = svg_to_world.matrix2;
    let instance = GpuSvgInstance {
        basis_xy: [m.x_axis.x, m.x_axis.y, m.y_axis.x, m.y_axis.y],
        origin_z_aa: [
            svg_to_world.translation.x,
            svg_to_world.translation.y,
            world.w_axis.z,
            // Drive outer silhouette fringe extrusion width in physical pixels.
            style.outline_width_px.max(1.5),
        ],
        tint_rgba8: svg.color.pack_rgba8(),
        // Always enable fringe extrusion for the highlight silhouette even on hard-edge SVGs.
        flags: 0,
        light_layers: 0,
        node_override_offset,
        node_override_count,
        occluder_id: 0,
        _pad: [0; 2],
    };

    Some((asset.gpu, instance, resolved_nodes))
}

fn sprite_as_svg2d(sprite: &Sprite) -> Svg2d {
    Svg2d {
        asset: sprite.svg.clone(),
        size: sprite.custom_size,
        units_per_svg_unit: sprite.svg_units_per_svg_unit,
        aspect_mode: sprite.svg_aspect_mode,
        bounds_mode: sprite.svg_bounds_mode,
        anchor: sprite.anchor,
        color: sprite.color,
        flip_x: sprite.flip_x,
        flip_y: sprite.flip_y,
        blend: sprite.blend,
        hard_edges: sprite.hard_edges,
        aa_fringe_px: sprite.svg_aa_fringe_px,
        light_layers: sprite.light_layers,
        unlit: true,
        visible: sprite.visible,
    }
}

/// Main-thread `RenderSet::Upload` system that emits a custom pixel/vector-accurate highlight
/// draw packet for the currently hovered 2D [`Sprite`] (textured, SDF shape, or SVG-backed) or
/// standalone [`Svg2d`] entity.
#[allow(clippy::type_complexity)]
pub fn upload_editor_hover_highlight_2d_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut gpu: NonSendMut<Sprite2dGpuState>,
    (mode, editor_mode, editor_cam, gizmo, staging, assets, visibility_filter): (
        Res<ViewportMode>,
        Res<EditorMode>,
        Res<EditorCamera2d>,
        Res<EditorGizmoState>,
        Res<Frame2dStaging>,
        Res<AssetServer>,
        OptRes<EditorVisibilityFilter>,
    ),
    mut frame_2d: ResMut<Frame2dDraw>,
    (mut sprite_query, mut svg_query): (
        QueryView<(
            &GlobalTransform,
            &Sprite,
            Option<&SpriteSlice>,
            Option<&SvgNodeOverrides>,
            Option<&SceneMember>,
        )>,
        QueryView<(
            &GlobalTransform,
            &Svg2d,
            Option<&SvgNodeOverrides>,
            Option<&SceneMember>,
        )>,
    ),
) -> Result<(), RhiError> {
    if *mode != ViewportMode::Mode2D || !editor_mode.is_edit() || !staging.has_active_camera {
        return Ok(());
    }

    let Some(hovered) = gizmo.hovered else {
        return Ok(());
    };
    if gizmo.selected == Some(hovered) {
        return Ok(());
    }

    let style = SpriteHighlightStyle::default();

    if let Some((gtf, sprite, nine_slice, overrides, member)) = sprite_query.get(hovered) {
        if !entity_visible_to_view(
            hovered,
            member,
            editor_cam.render_layers,
            visibility_filter.get(),
        ) {
            return Ok(());
        }

        if sprite.svg.is_some() {
            let svg_view = sprite_as_svg2d(sprite);
            if let Some((asset_gpu, instance, nodes)) =
                build_hover_svg_highlight_instance(gtf, &svg_view, overrides, &assets, style)
            {
                return gpu.svg_renderer_mut().upload_and_emit_highlight(
                    &mut engine,
                    staging.view_proj,
                    asset_gpu,
                    instance,
                    &nodes,
                    style,
                    &mut frame_2d,
                );
            }
            return Ok(());
        }

        let renderer = gpu.sprite_renderer_mut();
        let instances = build_hover_sprite_highlight_instances(
            gtf,
            sprite,
            nine_slice,
            Some(&assets),
            editor_cam.sprite_ppu(),
            |filter| renderer.sampler_for_filter(filter),
        );
        if instances.is_empty() {
            return Ok(());
        }

        return renderer.upload_and_emit_highlights(
            &mut engine,
            staging.view_proj,
            &instances,
            style,
            &mut frame_2d,
        );
    }

    if let Some((gtf, svg, overrides, member)) = svg_query.get(hovered) {
        if !entity_visible_to_view(
            hovered,
            member,
            editor_cam.render_layers,
            visibility_filter.get(),
        ) {
            return Ok(());
        }
        if let Some((asset_gpu, instance, nodes)) =
            build_hover_svg_highlight_instance(gtf, svg, overrides, &assets, style)
        {
            return gpu.svg_renderer_mut().upload_and_emit_highlight(
                &mut engine,
                staging.view_proj,
                asset_gpu,
                instance,
                &nodes,
                style,
                &mut frame_2d,
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use replicant::gfx::{BindlessSamplerIndex, SpriteShapeKind};

    use super::*;

    #[test]
    fn build_hover_instances_preserves_sdf_shape_and_flip_flags() {
        let mut sprite = Sprite::solid(Vec2::new(2.0, 1.0), replicant::Color::WHITE);
        sprite.shape = SpriteShape::Star {
            points: 5,
            inner_ratio: 0.45,
            rotation_rad: 0.0,
        };
        sprite.flip_x = true;
        sprite.hard_edges = true;

        let instances = build_hover_sprite_highlight_instances(
            &GlobalTransform::IDENTITY,
            &sprite,
            None,
            None,
            32.0,
            |_| BindlessSamplerIndex::new(3),
        );
        assert_eq!(instances.len(), 1);
        assert_eq!(instances[0].shape_kind(), SpriteShapeKind::Star);
        assert!(instances[0].shape_hard_edges());
        assert_ne!(instances[0].flags & SPRITE_FLAG_FLIP_X, 0);
        assert_eq!(instances[0].sampler_idx, 3);
    }

    #[test]
    fn build_hover_instances_skips_hidden_sprite() {
        let mut sprite = Sprite::solid(Vec2::ONE, replicant::Color::WHITE);
        sprite.visible = false;
        let instances = build_hover_sprite_highlight_instances(
            &GlobalTransform::IDENTITY,
            &sprite,
            None,
            None,
            32.0,
            |_| BindlessSamplerIndex::new(0),
        );
        assert!(instances.is_empty());
    }
}
