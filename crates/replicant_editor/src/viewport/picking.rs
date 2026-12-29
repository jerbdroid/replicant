//! 2D viewport entity picking against `Sprite`, `PointLight2d`, `Camera2d`, and spatial nodes.

use cerberus::ecs::{Entity, World};
use glam::{Vec2, Vec3};
use replicant::{
    AssetServer, Camera2d, EditorVisibilityFilter, GlobalTransform, LayerMask, PointLight2d,
    SceneMember, SortOrder2d, Sprite, Transient, entity_visible_to_view,
};
use replicant::scene::{Svg2d, compute_svg_to_world_affine};

use super::{EditorCamera2d, resolve_sprite_world_size};

/// Picks the topmost non-[`Transient`] 2D entity at `world_pos` across all visible layers.
///
/// `icon_pick_radius` is the world-space click radius used for non-sprite entities
/// (`PointLight2d`, `Camera2d`, empty nodes) so they remain clickable at any zoom level.
#[must_use]
pub fn pick_entity_2d(world: &World, world_pos: Vec2, icon_pick_radius: f32) -> Option<Entity> {
    pick_entity_2d_in_layers(world, world_pos, icon_pick_radius, LayerMask::ALL)
}

/// Picks the topmost non-[`Transient`] 2D entity at `world_pos` whose [`SceneMember`] is
/// visible and intersects `layers`.
#[must_use]
pub fn pick_entity_2d_in_layers(
    world: &World,
    world_pos: Vec2,
    icon_pick_radius: f32,
    layers: LayerMask,
) -> Option<Entity> {
    let assets = world.resource::<AssetServer>();
    let vis_filter = world.resource::<EditorVisibilityFilter>();
    let sprite_ppu = world
        .resource::<EditorCamera2d>()
        .map_or(32.0, EditorCamera2d::sprite_ppu);
    let mut best: Option<((u8, i16, i32, u32), Entity)> = None;

    for (idx, rec) in world.entity_records().iter().enumerate() {
        if !rec.alive {
            continue;
        }
        let entity = Entity::new(idx as u32, rec.generation);
        if world.has::<Transient>(entity) {
            continue;
        }
        if !entity_visible_to_view(
            entity,
            world.get::<SceneMember>(entity),
            layers,
            vis_filter,
        ) {
            continue;
        }
        let Some(gtf) = world.get::<GlobalTransform>(entity) else {
            continue;
        };

        let hit = if let Some(sprite) = world.get::<Sprite>(entity) {
            if !sprite.visible {
                false
            } else {
                let size = resolve_sprite_world_size(sprite, assets, sprite_ppu);
                hit_test_sprite(world_pos, gtf, sprite, size)
            }
        } else if let Some(svg) = world.get::<Svg2d>(entity) {
            if !svg.visible {
                false
            } else if let Some(asset) = svg
                .asset
                .as_ref()
                .and_then(|h| assets.and_then(|s| s.get::<replicant::assets::SvgAsset>(h.id())))
            {
                let (svg_to_world, src_rect) = compute_svg_to_world_affine(svg, asset, gtf.to_mat4());
                let bounds = if !asset.geometry_bounds.is_empty() {
                    asset.geometry_bounds
                } else {
                    src_rect
                };
                let world_aabb = bounds.transform_aabb(svg_to_world);
                world_aabb.contains_point(world_pos, 1e-3)
            } else {
                let center = gtf.translation().truncate();
                (world_pos - center).length() <= icon_pick_radius
            }
        } else if world.has::<PointLight2d>(entity) || world.has::<Camera2d>(entity) {
            let center = gtf.translation().truncate();
            (world_pos - center).length() <= icon_pick_radius
        } else {
            let center = gtf.translation().truncate();
            (world_pos - center).length() <= icon_pick_radius * 0.75
        };

        if !hit {
            continue;
        }

        let sort = world.get::<SortOrder2d>(entity).copied().unwrap_or_default();
        let z_bucket = (gtf.translation().z * 1000.0) as i32;
        let key = (sort.layer.0, sort.order_in_layer, z_bucket, entity.index());

        if best.is_none_or(|(best_key, _)| key >= best_key) {
            best = Some((key, entity));
        }
    }

    best.map(|(_, e)| e)
}

fn hit_test_sprite(world_pos: Vec2, gtf: &GlobalTransform, sprite: &Sprite, size: Vec2) -> bool {
    let mat = gtf.to_mat4();
    let inv = mat.inverse();
    let local = inv.transform_point3(Vec3::new(world_pos.x, world_pos.y, gtf.translation().z));

    let min_x = -sprite.anchor.x * size.x;
    let max_x = (1.0 - sprite.anchor.x) * size.x;
    let min_y = -sprite.anchor.y * size.y;
    let max_y = (1.0 - sprite.anchor.y) * size.y;

    local.x >= min_x && local.x <= max_x && local.y >= min_y && local.y <= max_y
}
