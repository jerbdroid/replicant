//! Split-thread 2D sprite extraction, 2D AABB culling, sorting, and batch coalescing.

use std::cell::UnsafeCell;
use std::collections::HashSet;

use cerberus::ecs::{Entity, QueryView};
use cerberus::scheduler::{Res, ResMut, TaskPool};
use glam::{Mat4, Vec2};
use replicant_assets::{AssetId, AssetServer, LoadState, TextureAsset};
use replicant_gfx::{
    BindlessSamplerIndex, BindlessTextureIndex, BlendMode2d, Frame2dDraw, GpuSpriteInstance,
    SPRITE_FLAG_FLIP_X, SPRITE_FLAG_FLIP_Y, Sprite2dBatch, SpriteFilter, UpscaleFilter,
};

use super::atlas::TextureAtlas;
use super::camera_2d::{Camera2d, PixelSnapMode, Rect2d, prefer_active_camera_2d};
use super::helpers::SpriteSlice;
use super::lighting_2d::{LightOccluder2d, entity_occluder_id_2d};
use super::sprite::{SortOrder2d, Sprite, SpriteShape, SpriteSortKey};
use crate::scene::manager::{
    EditorVisibilityFilter, LayerMask, OptRes, SceneMember, camera_is_visible,
    entity_visible_to_view,
};
use crate::scene::transform::GlobalTransform;

/// Entity slice chunk size for parallel 2D sprite extraction on [`TaskPool`].
pub const PARALLEL_SPRITE_EXTRACT_CHUNK_SIZE: usize = 256;

/// Per-frame 2D extraction and batching telemetry populated by [`extract_sprites_2d_system`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SpriteExtractionStats {
    pub active_cameras: u32,
    pub tested_sprites: u32,
    pub culled_sprites: u32,
    pub submitted_sprites: u32,
    pub batch_count: u32,
}

/// CPU-staged extracted sprite waiting for sampler resolution and GPU upload.
#[derive(Debug, Clone, Copy)]
pub struct ExtractedSprite {
    pub sort_key: SpriteSortKey,
    pub blend: BlendMode2d,
    pub filter: SpriteFilter,
    /// When `true`, renders in the post-composite unlit VFX pass when 2D lighting is active.
    pub unlit: bool,
    pub instance: GpuSpriteInstance,
}

/// Per-frame virtual-canvas metadata passed from `extract_sprites_2d_system` to
/// `upload_sprites_2d_system`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StagedVirtualCanvas {
    pub width: u32,
    pub height: u32,
    pub dst_rect: [i32; 4],
    pub filter: UpscaleFilter,
    pub border_color: [f32; 4],
}

/// Per-frame CPU staging buffer populated off-main-thread by [`extract_sprites_2d_system`]
/// and consumed on the main thread by `upload_sprites_2d_system`.
#[derive(Debug, Default)]
pub struct Frame2dStaging {
    pub has_active_camera: bool,
    pub view_proj: Mat4,
    pub clear_color: [f32; 4],
    pub virtual_canvas: Option<StagedVirtualCanvas>,
    pub extracted: Vec<ExtractedSprite>,
    pub instances: Vec<GpuSpriteInstance>,
    pub batches: Vec<Sprite2dBatch>,
    pub unlit_batches: Vec<Sprite2dBatch>,
    warned_missing_texture_storage: bool,
    warned_failed_textures: HashSet<AssetId<TextureAsset>>,
}

impl Frame2dStaging {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.has_active_camera = false;
        self.view_proj = Mat4::IDENTITY;
        self.virtual_canvas = None;
        self.extracted.clear();
        self.instances.clear();
        self.batches.clear();
        self.unlit_batches.clear();
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }
}

/// Clears [`Frame2dDraw`], [`Frame2dStaging`], [`super::tilemap::FrameTilemap2dStaging`],
/// and [`super::lighting_2d::FrameLight2dStaging`] at `RenderSet::Clear`.
pub fn clear_frame_2d_system(
    mut frame_2d: ResMut<Frame2dDraw>,
    mut staging: ResMut<Frame2dStaging>,
    mut tilemap_staging: ResMut<super::tilemap::FrameTilemap2dStaging>,
    mut light_staging: ResMut<super::lighting_2d::FrameLight2dStaging>,
) {
    frame_2d.clear();
    staging.clear();
    tilemap_staging.clear();
    light_staging.clear();
}

#[derive(Default)]
struct SpriteExtractShard {
    sprites: Vec<ExtractedSprite>,
    tested: u32,
    culled: u32,
    missing_texture_storage: bool,
    failed_textures: Vec<AssetId<TextureAsset>>,
}

struct SyncSpriteShardSlot(UnsafeCell<SpriteExtractShard>);
// SAFETY: Each index `0..len` is written at most once by `TaskPool::parallel_for`.
unsafe impl Sync for SyncSpriteShardSlot {}

#[inline]
fn sprite_world_aabb(world: Mat4, size: Vec2, anchor: Vec2) -> Rect2d {
    let col0 = world.x_axis.truncate().truncate() * size.x;
    let col1 = world.y_axis.truncate().truncate() * size.y;
    let trans = world.w_axis.truncate().truncate();
    let origin = trans - col0 * anchor.x - col1 * anchor.y;

    let c0 = origin;
    let c1 = origin + col0;
    let c2 = origin + col1;
    let c3 = origin + col0 + col1;

    let min = c0.min(c1).min(c2).min(c3);
    let max = c0.max(c1).max(c2).max(c3);
    Rect2d::new(min, max)
}

#[allow(clippy::too_many_arguments)]
fn extract_sprite_slice(
    entities: &[Entity],
    transforms: &[GlobalTransform],
    sprites: &[Sprite],
    sort_orders: Option<&[SortOrder2d]>,
    slices: Option<&[SpriteSlice]>,
    occluders: Option<&[LightOccluder2d]>,
    members: Option<&[SceneMember]>,
    cam: &Camera2d,
    view_rect: Rect2d,
    sprite_ppu: f32,
    assets: Option<&AssetServer>,
    visibility_filter: Option<&EditorVisibilityFilter>,
    out: &mut SpriteExtractShard,
) {
    if members.is_none() && !cam.render_layers.intersects(LayerMask::DEFAULT) {
        return;
    }
    for (idx, (&entity, sprite)) in entities.iter().zip(sprites.iter()).enumerate() {
        if !sprite.visible || sprite.svg.is_some() {
            continue;
        }
        let member = members.map(|m| &m[idx]);
        if !entity_visible_to_view(entity, member, cam.render_layers, visibility_filter) {
            continue;
        }

        // Resolve texture bindless index and intrinsic pixel size.
        let (tex_bindless, tex_px_size): (Option<BindlessTextureIndex>, Option<Vec2>) =
            if let Some(ref handle) = sprite.texture {
                if let Some(asset) = assets.and_then(|s| s.get(handle.id())) {
                    (
                        Some(asset.bindless_index),
                        Some(Vec2::new(asset.width as f32, asset.height as f32)),
                    )
                } else {
                    if let Some(server) = assets {
                        if server.assets::<TextureAsset>().is_none() {
                            out.missing_texture_storage = true;
                        } else if matches!(server.state(handle.id()), Some(LoadState::Failed(_))) {
                            out.failed_textures.push(handle.id());
                        }
                    }
                    // Texture still loading or failed; skip until ready so we don't flash a solid white box.
                    continue;
                }
            } else if let Some(bindless) = sprite.bindless_texture {
                (Some(bindless), None)
            } else {
                (None, None)
            };

        // Resolve atlas UVs & region pixel size.
        let (uv_min, uv_max, region_px_size) = if let Some((u0, u1)) = sprite.uv_rect {
            (u0, u1, None)
        } else if let (Some(atlas_handle), Some(region_id)) = (&sprite.atlas, sprite.region) {
            if let Some(atlas) = assets.and_then(|s| s.get::<TextureAtlas>(atlas_handle.id())) {
                if let Some((u0, u1)) = atlas.uv_rect(region_id) {
                    (u0, u1, atlas.pixel_size(region_id))
                } else {
                    continue;
                }
            } else {
                // Atlas still loading.
                continue;
            }
        } else {
            ([0.0, 0.0], [1.0, 1.0], None)
        };

        let size = sprite.custom_size.unwrap_or_else(|| {
            region_px_size
                .or(tex_px_size)
                .map(|px| px / sprite_ppu)
                .unwrap_or(Vec2::ONE)
        });

        let mut world = transforms[idx].to_mat4();
        if matches!(
            cam.pixel_snap,
            PixelSnapMode::WorldGrid { .. } | PixelSnapMode::VirtualCanvas { .. }
        ) {
            let snapped = cam.snap_world_xy(world.w_axis.truncate().truncate());
            world.w_axis.x = snapped.x;
            world.w_axis.y = snapped.y;
        }

        if cam.culling {
            out.tested += 1;
            let bounds = sprite_world_aabb(world, size, sprite.anchor);
            if !view_rect.intersects(bounds) {
                out.culled += 1;
                continue;
            }
        }

        let mut flags = 0u32;
        if sprite.flip_x {
            flags |= SPRITE_FLAG_FLIP_X;
        }
        if sprite.flip_y {
            flags |= SPRITE_FLAG_FLIP_Y;
        }

        let norm_idx_raw = if let Some(ref norm_handle) = sprite.normal_map {
            assets
                .and_then(|s| s.get(norm_handle.id()))
                .map(|a| a.bindless_index.raw())
        } else {
            sprite.bindless_normal_map.map(|i| i.raw())
        };

        let sort = sort_orders.map_or_else(SortOrder2d::default, |s| s[idx]);
        let sort_key = SpriteSortKey::build(
            sort,
            world.w_axis.y,
            world.w_axis.z,
            sprite.blend,
            entity.index(),
        );

        let occluder_id = occluders
            .map(|o| &o[idx])
            .filter(|occ| occ.enabled && !occ.self_shadow)
            .map_or(0, |_| entity_occluder_id_2d(entity));

        if let Some(nine_slice) = slices.map(|s| &s[idx])
            && matches!(sprite.shape, SpriteShape::Rect)
        {
            nine_slice.expand_instances(
                world,
                size,
                sprite.anchor,
                uv_min,
                uv_max,
                sprite.color,
                flags,
                tex_bindless,
                BindlessSamplerIndex::INVALID,
                |mut instance| {
                    if let Some(n) = norm_idx_raw {
                        instance.normal_idx = n;
                    }
                    instance.light_layers = sprite.light_layers;
                    instance.occluder_id = occluder_id;
                    out.sprites.push(ExtractedSprite {
                        sort_key,
                        blend: sprite.blend,
                        filter: sprite.filter,
                        unlit: false,
                        instance,
                    });
                },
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
                BindlessSamplerIndex::INVALID,
            );
            sprite
                .shape
                .apply_to_instance(&mut instance, sprite.hard_edges);
            if let Some(n) = norm_idx_raw {
                instance.normal_idx = n;
            }
            instance.light_layers = sprite.light_layers;
            instance.occluder_id = occluder_id;
            out.sprites.push(ExtractedSprite {
                sort_key,
                blend: sprite.blend,
                filter: sprite.filter,
                unlit: false,
                instance,
            });
        }
    }
}

/// Worker-eligible system that extracts visible [`Sprite`] entities for the active primary
/// [`Camera2d`] (`ViewId(0)`), performs 2D AABB culling in parallel across [`TaskPool`],
/// sorts by [`SpriteSortKey`], and coalesces adjacent sprites into minimal [`Sprite2dBatch`]es.
pub fn extract_sprites_2d_system(
    mut cameras: QueryView<(&GlobalTransform, &Camera2d, Option<&SceneMember>)>,
    mut sprites: QueryView<(
        &GlobalTransform,
        &Sprite,
        Option<&SortOrder2d>,
        Option<&SpriteSlice>,
        Option<&LightOccluder2d>,
        Option<&SceneMember>,
    )>,
    assets: Res<AssetServer>,
    pool: Res<TaskPool>,
    visibility_filter: OptRes<EditorVisibilityFilter>,
    mut staging: ResMut<Frame2dStaging>,
    mut stats: ResMut<SpriteExtractionStats>,
) {
    // Note: `staging.extracted` may already contain Y-sorted tiles or particles emitted
    // earlier in `RenderSet::Extract`; preserve them and reset only the compiled output slices.
    staging.instances.clear();
    staging.batches.clear();
    staging.unlit_batches.clear();
    *stats = SpriteExtractionStats::default();

    // Find active primary Camera2d (ViewId(0)), with deterministic priority/entity tie-breaking.
    let mut active_cam: Option<(Entity, GlobalTransform, Camera2d)> = None;
    cameras.for_each_slices(|entities, (tfs, cams, members)| {
        for (idx, (tf, cam)) in tfs.iter().zip(cams.iter()).enumerate() {
            let member = members.map(|m| &m[idx]);
            if !cam.active || !camera_is_visible(member) {
                continue;
            }
            stats.active_cameras += 1;
            let entity = entities[idx];
            if prefer_active_camera_2d(
                active_cam.as_ref().map(|(e, _, prev)| (*e, prev)),
                (entity, cam),
            ) {
                active_cam = Some((entity, *tf, *cam));
            }
        }
    });

    let Some((_, cam_tf, cam)) = active_cam else {
        return;
    };

    staging.has_active_camera = true;
    staging.view_proj = cam.view_projection(&cam_tf);
    staging.clear_color = cam.clear_color;
    staging.virtual_canvas = cam
        .virtual_canvas_rect()
        .map(|(dst_rect, (w, h), filter)| StagedVirtualCanvas {
            width: w,
            height: h,
            dst_rect,
            filter,
            border_color: [0.0, 0.0, 0.0, 1.0],
        });

    let view_rect = cam.world_rect(&cam_tf);
    let sprite_ppu = cam.sprite_ppu();
    let assets_ref: Option<&AssetServer> = Some(&*assets);
    let vis_filter = visibility_filter.get();

    sprites.for_each_slices(
        |entities, (transforms, sprite_slice, sort_slice, nine_slices, occ_slice, members)| {
            let len = entities.len();
            if len >= PARALLEL_SPRITE_EXTRACT_CHUNK_SIZE * 2 && pool.thread_count() > 1 {
                let chunk_count = len.div_ceil(PARALLEL_SPRITE_EXTRACT_CHUNK_SIZE);
                let slots: Vec<SyncSpriteShardSlot> = (0..chunk_count)
                    .map(|_| SyncSpriteShardSlot(UnsafeCell::new(SpriteExtractShard::default())))
                    .collect();

                pool.parallel_for(chunk_count, |chunk_idx| {
                    let start = chunk_idx * PARALLEL_SPRITE_EXTRACT_CHUNK_SIZE;
                    let end = (start + PARALLEL_SPRITE_EXTRACT_CHUNK_SIZE).min(len);
                    // SAFETY: `chunk_idx` is unique across all parallel workers.
                    let shard = unsafe { &mut *slots[chunk_idx].0.get() };
                    extract_sprite_slice(
                        &entities[start..end],
                        &transforms[start..end],
                        &sprite_slice[start..end],
                        sort_slice.map(|s| &s[start..end]),
                        nine_slices.map(|s| &s[start..end]),
                        occ_slice.map(|o| &o[start..end]),
                        members.map(|m| &m[start..end]),
                        &cam,
                        view_rect,
                        sprite_ppu,
                        assets_ref,
                        vis_filter,
                        shard,
                    );
                });

                for slot in slots {
                    let mut shard = slot.0.into_inner();
                    stats.tested_sprites += shard.tested;
                    stats.culled_sprites += shard.culled;
                    if shard.missing_texture_storage && !staging.warned_missing_texture_storage {
                        staging.warned_missing_texture_storage = true;
                        log::warn!(
                            "Sprite references a TextureAsset, but TextureAssetLoader is not registered with AssetServer"
                        );
                    }
                    for failed_id in shard.failed_textures {
                        if staging.warned_failed_textures.insert(failed_id)
                            && let Some(LoadState::Failed(err)) = assets.state(failed_id)
                        {
                            let path_str = assets
                                .path(failed_id)
                                .map(|p| p.to_string())
                                .unwrap_or_else(|| format!("{failed_id:?}"));
                            log::warn!("Failed to load sprite texture '{path_str}': {err}");
                        }
                    }
                    staging.extracted.append(&mut shard.sprites);
                }
            } else {
                let mut shard = SpriteExtractShard::default();
                extract_sprite_slice(
                    entities,
                    transforms,
                    sprite_slice,
                    sort_slice,
                    nine_slices,
                    occ_slice,
                    members,
                    &cam,
                    view_rect,
                    sprite_ppu,
                    assets_ref,
                    vis_filter,
                    &mut shard,
                );
                stats.tested_sprites += shard.tested;
                stats.culled_sprites += shard.culled;
                if shard.missing_texture_storage && !staging.warned_missing_texture_storage {
                    staging.warned_missing_texture_storage = true;
                    log::warn!(
                        "Sprite references a TextureAsset, but TextureAssetLoader is not registered with AssetServer"
                    );
                }
                for failed_id in shard.failed_textures {
                    if staging.warned_failed_textures.insert(failed_id)
                        && let Some(LoadState::Failed(err)) = assets.state(failed_id)
                    {
                        let path_str = assets
                            .path(failed_id)
                            .map(|p| p.to_string())
                            .unwrap_or_else(|| format!("{failed_id:?}"));
                        log::warn!("Failed to load sprite texture '{path_str}': {err}");
                    }
                }
                staging.extracted.append(&mut shard.sprites);
            }
        },
    );

    if staging.extracted.is_empty() {
        return;
    }

    // Sort back-to-front deterministically.
    staging.extracted.sort_unstable_by_key(|s| s.sort_key);

    // Coalesce adjacent sprites sharing the same BlendMode2d, SortingLayer, and lit/unlit
    // flag into mega-batches (breaking on SortingLayer ensures tilemap layers interleave
    // cleanly between sprite layers, and breaking on `unlit` lets emissive VFX render
    // post-composite when 2D lighting is active).
    let count = staging.extracted.len();
    staging.instances.reserve(count);
    let layer_of = |sk: SpriteSortKey| (sk.0 >> 56) as u8;
    let mut current_blend = staging.extracted[0].blend;
    let mut current_layer = layer_of(staging.extracted[0].sort_key);
    let mut current_unlit = staging.extracted[0].unlit;
    let mut batch_start: u32 = 0;
    let mut batch_sort_key = staging.extracted[0].sort_key.0;

    for i in 0..count {
        let item = staging.extracted[i];
        let item_layer = layer_of(item.sort_key);
        if item.blend != current_blend || item_layer != current_layer || item.unlit != current_unlit
        {
            let batch_len = (i as u32) - batch_start;
            let batch = Sprite2dBatch {
                blend: current_blend,
                scissor: None,
                first_instance: batch_start,
                instance_count: batch_len,
                sort_key: batch_sort_key,
            };
            if current_unlit {
                staging.unlit_batches.push(batch);
            } else {
                staging.batches.push(batch);
            }
            current_blend = item.blend;
            current_layer = item_layer;
            current_unlit = item.unlit;
            batch_start = i as u32;
            batch_sort_key = item.sort_key.0;
        }
        staging.instances.push(item.instance);
    }

    let final_len = (count as u32) - batch_start;
    if final_len > 0 {
        let batch = Sprite2dBatch {
            blend: current_blend,
            scissor: None,
            first_instance: batch_start,
            instance_count: final_len,
            sort_key: batch_sort_key,
        };
        if current_unlit {
            staging.unlit_batches.push(batch);
        } else {
            staging.batches.push(batch);
        }
    }

    stats.submitted_sprites = count as u32;
    stats.batch_count = (staging.batches.len() + staging.unlit_batches.len()) as u32;
}
