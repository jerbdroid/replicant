//! 2D SVG ECS components (`Svg2d`, `SvgNodeOverrides`), camera-independent sizing,
//! conservative animated-bounds culling, and off-main-thread extraction into `FrameSvg2dStaging`.

use std::collections::HashSet;

use cerberus::ecs::{Entity, QueryView};
use cerberus::scheduler::{Res, ResMut};
use glam::{Affine2, Mat2, Mat4, Vec2};
use replicant_assets::{AssetId, AssetServer, Handle, LoadState, SvgAsset};
use replicant_gfx::{BlendMode2d, Color, ScissorRect, SvgAssetGpu};
use replicant_svg::{GpuSvgInstance, GpuSvgNodeResolved, SvgNodeKind, SvgRect};
use serde::{Deserialize, Serialize};

use super::camera_2d::{Camera2d, PixelSnapMode, Rect2d, prefer_active_camera_2d};
use super::lighting_2d::{LightOccluder2d, entity_occluder_id_2d};
use super::sprite::{SortOrder2d, Sprite, SpriteSortKey};
use crate::scene::manager::{
    EditorVisibilityFilter, LayerMask, OptRes, SceneMember, camera_is_visible,
    entity_visible_to_view,
};
use crate::scene::transform::GlobalTransform;

/// Default world units per SVG coordinate unit (`0.01` = 100 SVG units per 1 world unit).
pub const DEFAULT_UNITS_PER_SVG_UNIT: f32 = 0.01;

/// Aspect-ratio fitting policy when [`Svg2d::size`] is explicitly specified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SvgAspectMode {
    /// Preserve the SVG's intrinsic aspect ratio, centering within the requested `size`.
    #[default]
    Preserve,
    /// Stretch non-uniformly to fill the exact requested `size`.
    Stretch,
}

/// Source coordinate rectangle used to size and anchor an [`Svg2d`] entity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SvgBoundsMode {
    /// Use the SVG document's `viewBox` (falls back to `content_bounds` if empty).
    #[default]
    ViewBox,
    /// Use the tight `content_bounds` of visible artwork (falls back to `view_box` if empty).
    Content,
}

/// 2D real-time vector SVG component with camera-independent world sizing.
#[derive(Debug, Clone, PartialEq)]
pub struct Svg2d {
    /// Handle to a loaded [`SvgAsset`] (or `None` before assignment in the editor).
    pub asset: Option<Handle<SvgAsset>>,
    /// Explicit destination world size. When `None`, derived from selected bounds * `units_per_svg_unit`.
    pub size: Option<Vec2>,
    /// Explicit conversion from SVG coordinate units to world units (never depends on camera PPU).
    pub units_per_svg_unit: f32,
    pub aspect_mode: SvgAspectMode,
    pub bounds_mode: SvgBoundsMode,
    /// Normalized anchor point (`(0,0)` = bottom-left, `(0.5,0.5)` = center, `(1,1)` = top-right).
    pub anchor: Vec2,
    /// Tint color multiplied in linear light.
    pub color: Color,
    pub flip_x: bool,
    pub flip_y: bool,
    /// Hardware blend mode (defaults to [`BlendMode2d::Premultiplied`] for artifact-free AA).
    pub blend: BlendMode2d,
    /// Binary hard-edge cutoff on both Loop-Blinn curves and AA fringes (for pixel-art canvases).
    pub hard_edges: bool,
    /// Straight-edge AA fringe width in physical pixels (default `1.0`).
    pub aa_fringe_px: f32,
    /// 32-bit 2D light layer membership mask (`0` = unlit; default `1`).
    pub light_layers: u32,
    /// When `true`, renders in the post-composite unlit pass when 2D lighting is active.
    pub unlit: bool,
    pub visible: bool,
}

impl Default for Svg2d {
    fn default() -> Self {
        Self {
            asset: None,
            size: None,
            units_per_svg_unit: DEFAULT_UNITS_PER_SVG_UNIT,
            aspect_mode: SvgAspectMode::Preserve,
            bounds_mode: SvgBoundsMode::ViewBox,
            anchor: Vec2::splat(0.5),
            color: Color::WHITE,
            flip_x: false,
            flip_y: false,
            blend: BlendMode2d::Premultiplied,
            hard_edges: false,
            aa_fringe_px: 1.0,
            light_layers: 1,
            unlit: false,
            visible: true,
        }
    }
}

impl Svg2d {
    #[must_use]
    pub fn from_handle(asset: Handle<SvgAsset>) -> Self {
        Self {
            asset: Some(asset),
            ..Self::default()
        }
    }

    #[must_use]
    pub const fn with_size(mut self, size: Vec2) -> Self {
        self.size = Some(size);
        self
    }

    #[must_use]
    pub const fn with_units_per_svg_unit(mut self, scale: f32) -> Self {
        self.units_per_svg_unit = scale;
        self
    }

    #[must_use]
    pub const fn with_aspect_mode(mut self, mode: SvgAspectMode) -> Self {
        self.aspect_mode = mode;
        self
    }

    #[must_use]
    pub const fn with_bounds_mode(mut self, mode: SvgBoundsMode) -> Self {
        self.bounds_mode = mode;
        self
    }

    #[must_use]
    pub const fn with_anchor(mut self, anchor: Vec2) -> Self {
        self.anchor = anchor;
        self
    }

    #[must_use]
    pub const fn with_color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }

    #[must_use]
    pub const fn with_blend(mut self, blend: BlendMode2d) -> Self {
        self.blend = blend;
        self
    }

    #[must_use]
    pub const fn with_hard_edges(mut self, hard_edges: bool) -> Self {
        self.hard_edges = hard_edges;
        self
    }

    #[must_use]
    pub const fn with_light_layers(mut self, mask: u32) -> Self {
        self.light_layers = mask;
        self
    }

    #[must_use]
    pub const fn with_unlit(mut self, unlit: bool) -> Self {
        self.unlit = unlit;
        self
    }
}

/// Per-node rigid/hierarchical animation override targeting a resolved `node_index`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SvgNodeOverride {
    /// Pre-order index inside `SvgDocument::nodes` (resolved once from SVG element `id`).
    pub node_index: u32,
    /// Local 2D affine delta applied relative to the node's rest transform.
    pub transform: Affine2,
    /// sRGB RGBA tint multiplier (defaults to `Color::WHITE`).
    pub tint: Color,
    /// Opacity multiplier in `[0.0, 1.0]`.
    pub opacity: f32,
    /// Visibility override (`false` hides this node and all its descendants).
    pub visible: bool,
}

impl SvgNodeOverride {
    #[must_use]
    pub const fn new(node_index: u32) -> Self {
        Self {
            node_index,
            transform: Affine2::IDENTITY,
            tint: Color::WHITE,
            opacity: 1.0,
            visible: true,
        }
    }

    #[must_use]
    pub const fn with_transform(mut self, transform: Affine2) -> Self {
        self.transform = transform;
        self
    }

    #[must_use]
    pub const fn with_tint(mut self, tint: Color) -> Self {
        self.tint = tint;
        self
    }

    #[must_use]
    pub const fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }

    #[must_use]
    pub const fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }
}

/// Optional component driving rigid/hierarchical `<g>` and `<path>` animation on an [`Svg2d`].
///
/// Stores an indexed contiguous array (no per-frame string/HashMap lookups).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SvgNodeOverrides {
    pub overrides: Vec<SvgNodeOverride>,
}

impl SvgNodeOverrides {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces the override for `ov.node_index`.
    pub fn set(&mut self, ov: SvgNodeOverride) {
        if let Some(existing) = self
            .overrides
            .iter_mut()
            .find(|e| e.node_index == ov.node_index)
        {
            *existing = ov;
        } else {
            self.overrides.push(ov);
        }
    }

    /// Resolves an SVG element `id` on `asset` once and inserts/updates its override.
    pub fn set_by_id(&mut self, asset: &SvgAsset, id: &str, ov: SvgNodeOverride) -> bool {
        let Some(idx) = asset.node_index(id) else {
            return false;
        };
        let mut resolved = ov;
        resolved.node_index = idx;
        self.set(resolved);
        true
    }

    pub fn clear(&mut self) {
        self.overrides.clear();
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.overrides.is_empty()
    }
}

/// Per-frame 2D SVG extraction telemetry populated by [`extract_svgs_2d_system`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SvgExtractionStats {
    pub tested_svgs: u32,
    pub culled_svgs: u32,
    pub submitted_svgs: u32,
    pub animated_svgs: u32,
    pub batch_count: u32,
}

/// CPU-staged extracted SVG entry waiting for GPU ring-buffer upload.
#[derive(Debug, Clone, Copy)]
pub struct ExtractedSvg {
    pub sort_key: SpriteSortKey,
    pub asset: SvgAssetGpu,
    pub blend: BlendMode2d,
    pub scissor: Option<ScissorRect>,
    pub unlit: bool,
    pub instance: GpuSvgInstance,
}

/// Per-frame CPU staging buffer populated off-main-thread by [`extract_svgs_2d_system`]
/// and consumed on the main thread by `upload_sprites_2d_system`.
#[derive(Debug, Default)]
pub struct FrameSvg2dStaging {
    pub extracted: Vec<ExtractedSvg>,
    pub instances: Vec<GpuSvgInstance>,
    pub node_overrides: Vec<GpuSvgNodeResolved>,
    warned_failed_svgs: HashSet<AssetId<SvgAsset>>,
}

impl FrameSvg2dStaging {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.extracted.clear();
        self.instances.clear();
        self.node_overrides.clear();
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }
}

/// Clears [`FrameSvg2dStaging`] at `RenderSet::Clear`.
pub fn clear_frame_svg_2d_system(mut svg_staging: ResMut<FrameSvg2dStaging>) {
    svg_staging.clear();
}

/// Computes the 2D affine mapping from SVG document coordinates (Y-down) to world space (Y-up),
/// completely independent of any camera's `ppu`.
#[must_use]
pub fn compute_svg_to_world_affine(
    svg: &Svg2d,
    asset: &SvgAsset,
    entity_world: Mat4,
) -> (Affine2, SvgRect) {
    let src = match svg.bounds_mode {
        SvgBoundsMode::ViewBox => {
            if !asset.view_box.is_empty() {
                asset.view_box
            } else {
                asset.content_bounds
            }
        }
        SvgBoundsMode::Content => {
            if !asset.content_bounds.is_empty() {
                asset.content_bounds
            } else {
                asset.view_box
            }
        }
    };

    let src_size = src.size().max(Vec2::splat(1e-5));
    let (scale, extra_offset) = if let Some(req) = svg.size {
        let req = req.max(Vec2::splat(1e-5));
        match svg.aspect_mode {
            SvgAspectMode::Stretch => (req / src_size, Vec2::ZERO),
            SvgAspectMode::Preserve => {
                let s = (req.x / src_size.x).min(req.y / src_size.y);
                let fitted = src_size * s;
                let center_pad = (req - fitted) * 0.5;
                (Vec2::splat(s), center_pad)
            }
        }
    } else {
        let s = svg.units_per_svg_unit.max(1e-6);
        (Vec2::splat(s), Vec2::ZERO)
    };

    let dst_box = svg.size.unwrap_or(src_size * scale);

    // Map SVG (x, y) [Y-down] -> local world [Y-up] relative to anchor in dst_box.
    let (sx, tx) = if svg.flip_x {
        (
            -scale.x,
            extra_offset.x + src.max.x * scale.x - svg.anchor.x * dst_box.x,
        )
    } else {
        (
            scale.x,
            extra_offset.x - src.min.x * scale.x - svg.anchor.x * dst_box.x,
        )
    };

    let (sy, ty) = if svg.flip_y {
        (
            scale.y,
            extra_offset.y - src.min.y * scale.y - svg.anchor.y * dst_box.y,
        )
    } else {
        (
            -scale.y,
            extra_offset.y + src.max.y * scale.y - svg.anchor.y * dst_box.y,
        )
    };

    let svg_to_local = Affine2::from_mat2_translation(
        Mat2::from_cols(Vec2::new(sx, 0.0), Vec2::new(0.0, sy)),
        Vec2::new(tx, ty),
    );

    let world_2d = Affine2::from_mat2_translation(
        Mat2::from_cols(
            entity_world.x_axis.truncate().truncate(),
            entity_world.y_axis.truncate().truncate(),
        ),
        entity_world.w_axis.truncate().truncate(),
    );

    (world_2d * svg_to_local, src)
}

/// Evaluates pre-order accumulated document-space override transforms and effective visibility
/// for every node in `asset.document.nodes`.
pub fn eval_node_transforms_and_visibility(
    asset: &SvgAsset,
    overrides: &SvgNodeOverrides,
    out_tf: &mut Vec<Affine2>,
    out_vis: &mut Vec<bool>,
) {
    let nodes = &asset.document.nodes;
    out_tf.clear();
    out_vis.clear();
    out_tf.reserve(nodes.len());
    out_vis.reserve(nodes.len());

    for (i, node) in nodes.iter().enumerate() {
        let ov = overrides.overrides.iter().find(|o| o.node_index == i as u32);
        let parent_tf = node
            .parent
            .and_then(|p| out_tf.get(p as usize).copied())
            .unwrap_or(Affine2::IDENTITY);
        let parent_vis = node
            .parent
            .and_then(|p| out_vis.get(p as usize).copied())
            .unwrap_or(true);

        let local_delta = ov.map_or(Affine2::IDENTITY, |o| o.transform);
        out_tf.push(parent_tf * local_delta);
        out_vis.push(parent_vis && node.visible && ov.map_or(true, |o| o.visible));
    }
}

pub fn eval_node_hierarchy_and_bounds(
    asset: &SvgAsset,
    overrides: &SvgNodeOverrides,
    out_nodes: &mut Vec<GpuSvgNodeResolved>,
) -> (u32, u32, SvgRect) {
    let nodes = &asset.document.nodes;
    let count = nodes.len();
    if count == 0 {
        return (0, 0, asset.geometry_bounds);
    }

    let rest_world = asset.document.compute_rest_world_transforms();
    let base_byte_offset = (out_nodes.len() * GpuSvgNodeResolved::STRIDE) as u32;

    // Pre-order evaluation: parent index is always < child index.
    let mut eff_tf: Vec<Affine2> = Vec::with_capacity(count);
    let mut eff_op: Vec<f32> = Vec::with_capacity(count);
    let mut eff_vis: Vec<bool> = Vec::with_capacity(count);
    let mut animated_bounds = SvgRect::EMPTY;

    for (i, node) in nodes.iter().enumerate() {
        let ov = overrides.overrides.iter().find(|o| o.node_index == i as u32);
        let parent_tf = node
            .parent
            .and_then(|p| eff_tf.get(p as usize).copied())
            .unwrap_or(Affine2::IDENTITY);
        let parent_op = node
            .parent
            .and_then(|p| eff_op.get(p as usize).copied())
            .unwrap_or(1.0);
        let parent_vis = node
            .parent
            .and_then(|p| eff_vis.get(p as usize).copied())
            .unwrap_or(true);

        let local_delta = ov.map_or(Affine2::IDENTITY, |o| o.transform);
        // Vertices in SvgAsset are baked in document space (with `rest_world` applied),
        // so `tf` is the hierarchical override delta in document space.
        let tf = parent_tf * local_delta;
        let op = (parent_op * ov.map_or(1.0, |o| o.opacity)).clamp(0.0, 1.0);
        let vis = parent_vis && node.visible && ov.map_or(true, |o| o.visible);
        let tint = ov.map_or(Color::WHITE, |o| o.tint);

        eff_tf.push(tf);
        eff_op.push(op);
        eff_vis.push(vis);

        if vis && matches!(node.kind, SvgNodeKind::Path(_)) && !node.local_bounds.is_empty() {
            let doc_bounds = node.local_bounds.transform_aabb(rest_world[i]);
            animated_bounds.include_rect(doc_bounds.transform_aabb(tf));
        }

        let m = tf.matrix2;
        out_nodes.push(GpuSvgNodeResolved {
            basis: [m.x_axis.x, m.x_axis.y, m.y_axis.x, m.y_axis.y],
            trans_opacity_vis: [
                tf.translation.x,
                tf.translation.y,
                op,
                if vis { 1.0 } else { 0.0 },
            ],
            tint_rgba8: tint.pack_rgba8(),
            _pad: [0; 3],
        });
    }

    // Union with static geometry_bounds if animated_bounds is empty.
    if animated_bounds.is_empty() {
        animated_bounds = asset.geometry_bounds;
    }

    (base_byte_offset, count as u32, animated_bounds)
}

#[inline]
fn svg_world_aabb(svg_to_world: Affine2, svg_bounds: SvgRect) -> Rect2d {
    let transformed = svg_bounds.transform_aabb(svg_to_world);
    Rect2d::new(transformed.min, transformed.max)
}

#[allow(clippy::too_many_arguments)]
fn extract_one_svg(
    entity: Entity,
    transform: &GlobalTransform,
    svg: &Svg2d,
    sort_order: Option<&SortOrder2d>,
    overrides: Option<&SvgNodeOverrides>,
    occluder: Option<&LightOccluder2d>,
    member: Option<&SceneMember>,
    cam: &Camera2d,
    view_rect: Rect2d,
    assets: &AssetServer,
    visibility_filter: Option<&EditorVisibilityFilter>,
    staging: &mut FrameSvg2dStaging,
    stats: &mut SvgExtractionStats,
) {
    if !svg.visible {
        return;
    }
    if !entity_visible_to_view(entity, member, cam.render_layers, visibility_filter) {
        return;
    }
    let Some(ref handle) = svg.asset else {
        return;
    };
    let Some(asset) = assets.get::<SvgAsset>(handle.id()) else {
        if matches!(assets.state(handle.id()), Some(LoadState::Failed(_)))
            && staging.warned_failed_svgs.insert(handle.id())
        {
            log::warn!("Svg2d asset failed to load: {:?}", handle.id());
        }
        return;
    };
    if asset.gpu.index_count == 0 {
        return;
    }

    let mut world = transform.to_mat4();
    if matches!(
        cam.pixel_snap,
        PixelSnapMode::WorldGrid { .. } | PixelSnapMode::VirtualCanvas { .. }
    ) {
        let snapped = cam.snap_world_xy(world.w_axis.truncate().truncate());
        world.w_axis.x = snapped.x;
        world.w_axis.y = snapped.y;
    }

    let (svg_to_world, _) = compute_svg_to_world_affine(svg, asset, world);

    // Evaluate optional rigid/hierarchical node overrides and conservative animated bounds.
    let has_overrides = overrides.is_some_and(|o| !o.is_empty());
    let saved_node_len = staging.node_overrides.len();
    let (node_override_offset, node_override_count, local_cull_bounds) =
        if let Some(ov) = overrides.filter(|o| !o.is_empty()) {
            eval_node_hierarchy_and_bounds(asset, ov, &mut staging.node_overrides)
        } else {
            (0, 0, asset.geometry_bounds)
        };

    if cam.culling {
        stats.tested_svgs += 1;
        let world_bounds = svg_world_aabb(svg_to_world, local_cull_bounds);
        if !view_rect.intersects(world_bounds) {
            stats.culled_svgs += 1;
            // Roll back any staged node overrides for this culled entity.
            staging.node_overrides.truncate(saved_node_len);
            return;
        }
    }

    if has_overrides {
        stats.animated_svgs += 1;
    }

    let sort = sort_order.copied().unwrap_or_default();
    let sort_key = SpriteSortKey::build(
        sort,
        world.w_axis.y,
        world.w_axis.z,
        svg.blend,
        entity.index(),
    );

    let mut flags = 0u32;
    if svg.hard_edges {
        flags |= replicant_gfx::SVG_INST_FLAG_HARD_EDGE;
    }

    let occluder_id = occluder
        .filter(|occ| occ.enabled && !occ.self_shadow)
        .map_or(0, |_| entity_occluder_id_2d(entity));

    let m = svg_to_world.matrix2;
    let instance = GpuSvgInstance {
        basis_xy: [m.x_axis.x, m.x_axis.y, m.y_axis.x, m.y_axis.y],
        origin_z_aa: [
            svg_to_world.translation.x,
            svg_to_world.translation.y,
            world.w_axis.z,
            svg.aa_fringe_px.max(0.0),
        ],
        tint_rgba8: svg.color.pack_rgba8(),
        flags,
        light_layers: if svg.unlit { 0 } else { svg.light_layers },
        node_override_offset,
        node_override_count,
        occluder_id,
        _pad: [0; 2],
    };

    staging.extracted.push(ExtractedSvg {
        sort_key,
        asset: asset.gpu,
        blend: svg.blend,
        scissor: None,
        unlit: svg.unlit,
        instance,
    });
}

/// Off-main-thread 2D SVG extraction system: extracts both standalone [`Svg2d`] entities and
/// [`Sprite`] entities backed by `Sprite::svg`, frustum-culls by conservative world AABB
/// (including animated hierarchical node bounds), evaluates [`SvgNodeOverrides`], and
/// stages sorted [`ExtractedSvg`]s into [`FrameSvg2dStaging`].
pub fn extract_svgs_2d_system(
    cameras: QueryView<(&GlobalTransform, &Camera2d, Option<&SceneMember>)>,
    svgs: QueryView<(
        &GlobalTransform,
        &Svg2d,
        Option<&SortOrder2d>,
        Option<&SvgNodeOverrides>,
        Option<&LightOccluder2d>,
        Option<&SceneMember>,
    )>,
    sprite_svgs: QueryView<(
        &GlobalTransform,
        &Sprite,
        Option<&SortOrder2d>,
        Option<&SvgNodeOverrides>,
        Option<&LightOccluder2d>,
        Option<&SceneMember>,
    )>,
    assets: Res<AssetServer>,
    visibility_filter: OptRes<EditorVisibilityFilter>,
    mut staging: ResMut<FrameSvg2dStaging>,
    mut stats: ResMut<SvgExtractionStats>,
) {
    *stats = SvgExtractionStats::default();

    let mut active_cam: Option<(Entity, GlobalTransform, Camera2d)> = None;
    for (entities, (tfs, cams, members)) in cameras.iter_slices() {
        for i in 0..entities.len() {
            let e = entities[i];
            let cam = &cams[i];
            let member = members.map(|m| &m[i]);
            if !cam.active || !camera_is_visible(member) {
                continue;
            }
            let cur = active_cam.as_ref().map(|(ce, _, c)| (*ce, c));
            if prefer_active_camera_2d(cur, (e, cam)) {
                active_cam = Some((e, tfs[i], cam.clone()));
            }
        }
    }

    let Some((_, cam_tf, cam)) = active_cam else {
        return;
    };

    let view_rect = cam.world_rect(&cam_tf);
    let vis_filter = visibility_filter.get();
    let staging_ref = &mut *staging;

    // 1. Standalone Svg2d entities.
    for (entities, (transforms, svgs_slice, sort_orders, overrides_slice, occ_slice, members)) in
        svgs.iter_slices()
    {
        if members.is_none() && !cam.render_layers.intersects(LayerMask::DEFAULT) {
            continue;
        }
        for i in 0..entities.len() {
            extract_one_svg(
                entities[i],
                &transforms[i],
                &svgs_slice[i],
                sort_orders.map(|s| &s[i]),
                overrides_slice.map(|o| &o[i]),
                occ_slice.map(|o| &o[i]),
                members.map(|m| &m[i]),
                &cam,
                view_rect,
                &assets,
                vis_filter,
                staging_ref,
                &mut stats,
            );
        }
    }

    // 2. Unified Sprite entities with `sprite.svg.is_some()`.
    for (entities, (transforms, sprites_slice, sort_orders, overrides_slice, occ_slice, members)) in
        sprite_svgs.iter_slices()
    {
        if members.is_none() && !cam.render_layers.intersects(LayerMask::DEFAULT) {
            continue;
        }
        for i in 0..entities.len() {
            let sprite = &sprites_slice[i];
            if sprite.svg.is_none() {
                continue;
            }
            let svg_view = Svg2d {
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
                unlit: sprite.light_layers == 0,
                visible: sprite.visible,
            };
            extract_one_svg(
                entities[i],
                &transforms[i],
                &svg_view,
                sort_orders.map(|s| &s[i]),
                overrides_slice.map(|o| &o[i]),
                occ_slice.map(|o| &o[i]),
                members.map(|m| &m[i]),
                &cam,
                view_rect,
                &assets,
                vis_filter,
                staging_ref,
                &mut stats,
            );
        }
    }

    // Global painter's-order sort before contiguous GPU batching in upload_sprites_2d_system.
    staging_ref.extracted.sort_by_key(|e| e.sort_key);
    staging_ref.instances.reserve(staging_ref.extracted.len());
    for entry in &staging_ref.extracted {
        staging_ref.instances.push(entry.instance);
    }
    stats.submitted_svgs = staging_ref.instances.len() as u32;
}
