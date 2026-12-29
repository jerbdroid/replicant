//! Chunked 2D tilemaps: compact [`PackedTile`], [`Tileset`], [`TileChunk`], [`Tilemap`],
//! and split-thread extraction with chunk-level culling and optional Y-sort tile interleaving.

use std::collections::HashMap;

use cerberus::ecs::{Entity, QueryView};
use cerberus::scheduler::{Res, ResMut};
use glam::{Mat4, Vec2, Vec3};
use replicant_assets::{AssetServer, Handle, TextureAsset};
use replicant_gfx::{
    BindlessSamplerIndex, BindlessTextureIndex, BlendMode2d, Color, GpuSpriteInstance,
    GpuTileChunkDesc, SPRITE_FLAG_FLIP_X, SPRITE_FLAG_FLIP_Y, SpriteFilter, Tilemap2dBatch,
};
use serde::{Deserialize, Serialize};

use super::camera_2d::{Camera2d, Rect2d, prefer_active_camera_2d};
use super::extract_2d::{ExtractedSprite, Frame2dStaging};
use super::sprite::{SortOrder2d, SpriteSortKey};
use crate::scene::manager::{
    EditorVisibilityFilter, OptRes, SceneMember, camera_is_visible, entity_visible_to_view,
};
use crate::scene::transform::GlobalTransform;

/// Compact 32-bit tile cell entry matching `shaders/tilemap_chunk_2d.slang`.
///
/// Bit layout:
/// - `bits  0..20`: `0` = empty, otherwise `tile_id = (raw & 0xFFFFF) - 1`
/// - `bit      20`: `FLIP_X`
/// - `bit      21`: `FLIP_Y`
/// - `bits 22..24`: clockwise 90° rotation steps (`0..=3`)
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct PackedTile(pub u32);

impl PackedTile {
    pub const EMPTY: Self = Self(0);
    const ID_MASK: u32 = 0x000F_FFFF;
    const FLIP_X_BIT: u32 = 1 << 20;
    const FLIP_Y_BIT: u32 = 1 << 21;
    const ROT_SHIFT: u32 = 22;
    const ROT_MASK: u32 = 0x3;

    #[inline]
    #[must_use]
    pub const fn new(tile_id: u32) -> Self {
        Self((tile_id + 1) & Self::ID_MASK)
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        (self.0 & Self::ID_MASK) == 0
    }

    #[inline]
    #[must_use]
    pub const fn tile_id(self) -> Option<u32> {
        let raw = self.0 & Self::ID_MASK;
        if raw == 0 { None } else { Some(raw - 1) }
    }

    #[inline]
    #[must_use]
    pub const fn with_flip_x(self, flip: bool) -> Self {
        if flip {
            Self(self.0 | Self::FLIP_X_BIT)
        } else {
            Self(self.0 & !Self::FLIP_X_BIT)
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_flip_y(self, flip: bool) -> Self {
        if flip {
            Self(self.0 | Self::FLIP_Y_BIT)
        } else {
            Self(self.0 & !Self::FLIP_Y_BIT)
        }
    }

    /// Sets clockwise 90-degree rotation steps (`0`, `1`, `2`, `3`).
    #[inline]
    #[must_use]
    pub const fn with_rotation_90(self, steps: u8) -> Self {
        let cleared = self.0 & !(Self::ROT_MASK << Self::ROT_SHIFT);
        Self(cleared | (((steps as u32) & Self::ROT_MASK) << Self::ROT_SHIFT))
    }

    #[inline]
    #[must_use]
    pub const fn flip_x(self) -> bool {
        (self.0 & Self::FLIP_X_BIT) != 0
    }

    #[inline]
    #[must_use]
    pub const fn flip_y(self) -> bool {
        (self.0 & Self::FLIP_Y_BIT) != 0
    }

    #[inline]
    #[must_use]
    pub const fn rotation_90(self) -> u8 {
        ((self.0 >> Self::ROT_SHIFT) & Self::ROT_MASK) as u8
    }
}

/// Tileset grid descriptor referencing a spritesheet texture.
#[derive(Debug, Clone)]
pub struct Tileset {
    pub texture: Option<Handle<TextureAsset>>,
    pub bindless_texture: Option<BindlessTextureIndex>,
    pub texture_size: (u32, u32),
    pub tile_pixel_size: (u32, u32),
    pub columns: u32,
    pub rows: u32,
    pub padding: (u32, u32),
    pub offset: (u32, u32),
    pub filter: SpriteFilter,
}

impl Tileset {
    #[must_use]
    pub fn from_grid(
        texture_size: (u32, u32),
        tile_pixel_size: (u32, u32),
        columns: u32,
        rows: u32,
    ) -> Self {
        Self {
            texture: None,
            bindless_texture: None,
            texture_size: (texture_size.0.max(1), texture_size.1.max(1)),
            tile_pixel_size: (tile_pixel_size.0.max(1), tile_pixel_size.1.max(1)),
            columns: columns.max(1),
            rows: rows.max(1),
            padding: (0, 0),
            offset: (0, 0),
            filter: SpriteFilter::Nearest,
        }
    }

    #[inline]
    #[must_use]
    pub fn with_texture(mut self, texture: Handle<TextureAsset>) -> Self {
        self.texture = Some(texture);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_bindless_texture(mut self, index: BindlessTextureIndex) -> Self {
        self.bindless_texture = Some(index);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_padding(mut self, pad_x: u32, pad_y: u32) -> Self {
        self.padding = (pad_x, pad_y);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_offset(mut self, off_x: u32, off_y: u32) -> Self {
        self.offset = (off_x, off_y);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_filter(mut self, filter: SpriteFilter) -> Self {
        self.filter = filter;
        self
    }

    /// Computes normalized UV parameters `(uv_offset, tile_uv_size, stride_uv)`.
    #[must_use]
    pub fn uv_params(&self) -> ([f32; 2], [f32; 2], [f32; 2]) {
        let tw = self.texture_size.0.max(1) as f32;
        let th = self.texture_size.1.max(1) as f32;
        let uv_offset = [self.offset.0 as f32 / tw, self.offset.1 as f32 / th];
        let tile_uv = [
            self.tile_pixel_size.0 as f32 / tw,
            self.tile_pixel_size.1 as f32 / th,
        ];
        let stride_uv = [
            (self.tile_pixel_size.0 + self.padding.0) as f32 / tw,
            (self.tile_pixel_size.1 + self.padding.1) as f32 / th,
        ];
        (uv_offset, tile_uv, stride_uv)
    }

    /// Computes normalized `(uv_min, uv_max)` for a single `tile_id`.
    #[must_use]
    pub fn tile_uv_rect(&self, tile_id: u32) -> ([f32; 2], [f32; 2]) {
        let (off, tile_uv, stride) = self.uv_params();
        let cols = self.columns.max(1);
        let col = (tile_id % cols) as f32;
        let row = (tile_id / cols) as f32;
        let u0 = off[0] + col * stride[0];
        let v0 = off[1] + row * stride[1];
        ([u0, v0], [u0 + tile_uv[0], v0 + tile_uv[1]])
    }
}

/// Dense `width x height` tile chunk (row-major, `y = 0` is bottom row in `+Y`-up world space).
#[derive(Debug, Clone)]
pub struct TileChunk {
    size: (u32, u32),
    tiles: Vec<PackedTile>,
    non_empty_count: u32,
}

impl TileChunk {
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        Self {
            size: (w, h),
            tiles: vec![PackedTile::EMPTY; (w as usize) * (h as usize)],
            non_empty_count: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        self.size
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.non_empty_count == 0
    }

    #[inline]
    #[must_use]
    pub fn tiles(&self) -> &[PackedTile] {
        &self.tiles
    }

    #[inline]
    #[must_use]
    pub fn get(&self, x: u32, y: u32) -> PackedTile {
        if x >= self.size.0 || y >= self.size.1 {
            return PackedTile::EMPTY;
        }
        self.tiles[(y as usize) * (self.size.0 as usize) + (x as usize)]
    }

    pub fn set(&mut self, x: u32, y: u32, tile: PackedTile) {
        if x >= self.size.0 || y >= self.size.1 {
            return;
        }
        let idx = (y as usize) * (self.size.0 as usize) + (x as usize);
        let prev_empty = self.tiles[idx].is_empty();
        let next_empty = tile.is_empty();
        if prev_empty && !next_empty {
            self.non_empty_count += 1;
        } else if !prev_empty && next_empty {
            self.non_empty_count = self.non_empty_count.saturating_sub(1);
        }
        self.tiles[idx] = tile;
    }

    pub fn fill(&mut self, tile: PackedTile) {
        self.tiles.fill(tile);
        self.non_empty_count = if tile.is_empty() {
            0
        } else {
            self.tiles.len() as u32
        };
    }

    /// Reconstructs a [`TileChunk`] from a flat row-major tile buffer, clamping or zero-padding
    /// to `width * height` and recomputing `non_empty_count`.
    #[must_use]
    pub fn from_tiles(width: u32, height: u32, mut tiles: Vec<PackedTile>) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let len = (w as usize) * (h as usize);
        tiles.resize(len, PackedTile::EMPTY);
        let non_empty_count = tiles.iter().filter(|t| !t.is_empty()).count() as u32;
        Self {
            size: (w, h),
            tiles,
            non_empty_count,
        }
    }
}

/// Chunked 2D tilemap ECS component paired with [`GlobalTransform`] and [`SortOrder2d`].
///
/// - When `y_sort_tiles` is `false` (default), renders 1 GPU quad per visible chunk via
///   `shaders/tilemap_chunk_2d.slang`.
/// - When `y_sort_tiles` is `true`, emits visible non-empty tiles into the Y-sorted sprite
///   stream so foreground tiles interleave seamlessly with characters.
#[derive(Debug, Clone)]
pub struct Tilemap {
    pub tileset: Tileset,
    pub tile_world_size: Vec2,
    pub chunk_size: (u32, u32),
    pub tint: Color,
    /// Parallax multiplier relative to camera translation (`Vec2::ONE` = locked to world).
    pub parallax: Vec2,
    /// Emit individual tiles into the Y-sorted sprite stream instead of GPU chunk quads.
    pub y_sort_tiles: bool,
    pub y_sort_offset: f32,
    pub visible: bool,
    /// 32-bit 2D light layer bitmask tested against [`PointLight2d::light_mask`] and
    /// [`AmbientLight2d::light_mask`] (`0` = unaffected by lighting / unlit; default `1`).
    pub light_layers: u32,
    chunks: HashMap<(i32, i32), TileChunk>,
}

impl Tilemap {
    pub const DEFAULT_CHUNK_SIZE: (u32, u32) = (16, 16);

    #[must_use]
    pub fn new(tileset: Tileset, tile_world_size: Vec2) -> Self {
        Self {
            tileset,
            tile_world_size,
            chunk_size: Self::DEFAULT_CHUNK_SIZE,
            tint: Color::WHITE,
            parallax: Vec2::ONE,
            y_sort_tiles: false,
            y_sort_offset: 0.0,
            visible: true,
            light_layers: 1,
            chunks: HashMap::new(),
        }
    }

    #[inline]
    #[must_use]
    pub fn with_chunk_size(mut self, width: u32, height: u32) -> Self {
        self.chunk_size = (width.max(1), height.max(1));
        self
    }

    #[inline]
    #[must_use]
    pub fn with_tint(mut self, tint: impl Into<Color>) -> Self {
        self.tint = tint.into();
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_parallax(mut self, parallax: Vec2) -> Self {
        self.parallax = parallax;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_y_sort_tiles(mut self, enabled: bool) -> Self {
        self.y_sort_tiles = enabled;
        self
    }

    /// Sets the 32-bit 2D light layer membership mask (`0` = unlit; default `1`).
    #[inline]
    #[must_use]
    pub const fn with_light_layers(mut self, light_layers: u32) -> Self {
        self.light_layers = light_layers;
        self
    }

    #[inline]
    fn split_tile_coord(&self, tx: i32, ty: i32) -> ((i32, i32), (u32, u32)) {
        let cw = self.chunk_size.0.max(1) as i32;
        let ch = self.chunk_size.1.max(1) as i32;
        let cx = tx.div_euclid(cw);
        let cy = ty.div_euclid(ch);
        let lx = tx.rem_euclid(cw) as u32;
        let ly = ty.rem_euclid(ch) as u32;
        ((cx, cy), (lx, ly))
    }

    /// Sets the tile at integer tile coordinates `(tx, ty)`, creating the chunk if needed.
    pub fn set_tile(&mut self, tx: i32, ty: i32, tile: PackedTile) {
        let (chunk_coord, (lx, ly)) = self.split_tile_coord(tx, ty);
        if tile.is_empty() {
            if let Some(chunk) = self.chunks.get_mut(&chunk_coord) {
                chunk.set(lx, ly, PackedTile::EMPTY);
                if chunk.is_empty() {
                    self.chunks.remove(&chunk_coord);
                }
            }
            return;
        }
        let (cw, ch) = self.chunk_size;
        let chunk = self
            .chunks
            .entry(chunk_coord)
            .or_insert_with(|| TileChunk::new(cw, ch));
        chunk.set(lx, ly, tile);
    }

    /// Returns the tile at integer tile coordinates `(tx, ty)`.
    #[must_use]
    pub fn get_tile(&self, tx: i32, ty: i32) -> PackedTile {
        let (chunk_coord, (lx, ly)) = self.split_tile_coord(tx, ty);
        self.chunks
            .get(&chunk_coord)
            .map_or(PackedTile::EMPTY, |c| c.get(lx, ly))
    }

    /// Fills a rectangular tile region `[min_x..min_x+width, min_y..min_y+height)`.
    pub fn fill_rect(&mut self, min_x: i32, min_y: i32, width: i32, height: i32, tile: PackedTile) {
        for ty in min_y..(min_y + height) {
            for tx in min_x..(min_x + width) {
                self.set_tile(tx, ty, tile);
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    #[inline]
    #[must_use]
    pub fn chunks(&self) -> &HashMap<(i32, i32), TileChunk> {
        &self.chunks
    }

    /// Inserts or replaces a chunk at `coord` (removing it if `chunk.is_empty()`).
    pub fn insert_chunk(&mut self, coord: (i32, i32), chunk: TileChunk) {
        if chunk.is_empty() {
            self.chunks.remove(&coord);
        } else {
            self.chunks.insert(coord, chunk);
        }
    }
}

/// Per-frame tilemap extraction telemetry.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TilemapExtractionStats {
    pub tested_chunks: u32,
    pub culled_chunks: u32,
    pub submitted_chunks: u32,
    pub y_sorted_tiles_emitted: u32,
}

/// CPU-staged chunk descriptor paired with its sampling filter and sort key.
#[derive(Debug, Clone, Copy)]
pub struct ExtractedTileChunk {
    pub sort_key: SpriteSortKey,
    pub filter: SpriteFilter,
    pub desc: GpuTileChunkDesc,
}

/// Per-frame CPU staging buffer populated by [`extract_tilemaps_2d_system`] and uploaded
/// on the main thread by `upload_sprites_2d_system`.
#[derive(Debug, Default)]
pub struct FrameTilemap2dStaging {
    pub extracted: Vec<ExtractedTileChunk>,
    pub chunks: Vec<GpuTileChunkDesc>,
    pub tile_data: Vec<u32>,
    pub batches: Vec<Tilemap2dBatch>,
}

impl FrameTilemap2dStaging {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.extracted.clear();
        self.chunks.clear();
        self.tile_data.clear();
        self.batches.clear();
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }
}

/// Worker-eligible system that extracts visible [`Tilemap`] chunks for the active primary
/// [`Camera2d`].
///
/// - Standard layers emit 1 [`GpuTileChunkDesc`] per visible chunk into [`FrameTilemap2dStaging`].
/// - Layers with `y_sort_tiles == true` append visible non-empty tiles directly into
///   [`Frame2dStaging::extracted`] (must run BEFORE sprite sorting/batching, or after
///   `clear_frame_2d_system` and before `extract_sprites_2d_system`).
pub fn extract_tilemaps_2d_system(
    mut cameras: QueryView<(&GlobalTransform, &Camera2d, Option<&SceneMember>)>,
    mut tilemaps: QueryView<(
        &GlobalTransform,
        &Tilemap,
        Option<&SortOrder2d>,
        Option<&SceneMember>,
    )>,
    assets: Res<AssetServer>,
    visibility_filter: OptRes<EditorVisibilityFilter>,
    mut tilemap_staging: ResMut<FrameTilemap2dStaging>,
    mut sprite_staging: ResMut<Frame2dStaging>,
    mut stats: ResMut<TilemapExtractionStats>,
) {
    tilemap_staging.clear();
    *stats = TilemapExtractionStats::default();

    let mut active_cam: Option<(Entity, GlobalTransform, Camera2d)> = None;
    cameras.for_each_slices(|entities, (tfs, cams, members)| {
        for (idx, (tf, cam)) in tfs.iter().zip(cams.iter()).enumerate() {
            let member = members.map(|m| &m[idx]);
            if !cam.active || !camera_is_visible(member) {
                continue;
            }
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

    let cam_pos = cam_tf.translation().truncate();
    let view_rect = cam.world_rect(&cam_tf);

    tilemaps.for_each_slices(|entities, (transforms, maps, sort_orders, members)| {
        for (idx, (&entity, map)) in entities.iter().zip(maps.iter()).enumerate() {
            let member = members.map(|m| &m[idx]);
            if !map.visible
                || map.chunks.is_empty()
                || !entity_visible_to_view(entity, member, cam.render_layers, visibility_filter.get())
            {
                continue;
            }

            let tex_bindless = if let Some(ref handle) = map.tileset.texture {
                if let Some(asset) = assets.get(handle.id()) {
                    asset.bindless_index
                } else {
                    continue;
                }
            } else if let Some(bindless) = map.tileset.bindless_texture {
                bindless
            } else {
                continue;
            };

            let base_origin = transforms[idx].translation();
            // Parallax offset: parallax == 1.0 -> zero shift; parallax < 1.0 -> lags behind camera.
            let parallax_shift = cam_pos * (Vec2::ONE - map.parallax);
            let origin_xy = base_origin.truncate() + parallax_shift;
            let world_z = base_origin.z;

            let sort = sort_orders.map_or_else(SortOrder2d::default, |s| s[idx]);
            let chunk_world_w = (map.chunk_size.0 as f32) * map.tile_world_size.x;
            let chunk_world_h = (map.chunk_size.1 as f32) * map.tile_world_size.y;
            let (uv_offset, tile_uv_size, stride_uv) = map.tileset.uv_params();

            for (&(cx, cy), chunk) in &map.chunks {
                if chunk.is_empty() {
                    continue;
                }
                let chunk_origin = Vec2::new(
                    origin_xy.x + (cx as f32) * chunk_world_w,
                    origin_xy.y + (cy as f32) * chunk_world_h,
                );
                let chunk_rect =
                    Rect2d::from_min_size(chunk_origin, Vec2::new(chunk_world_w, chunk_world_h));

                if cam.culling {
                    stats.tested_chunks += 1;
                    if !view_rect.intersects(chunk_rect) {
                        stats.culled_chunks += 1;
                        continue;
                    }
                }

                if map.y_sort_tiles {
                    // Interleave individual non-empty tiles into the Y-sorted sprite stream.
                    let (cw, ch) = chunk.size();
                    for ly in 0..ch {
                        for lx in 0..cw {
                            let tile = chunk.get(lx, ly);
                            let Some(tile_id) = tile.tile_id() else {
                                continue;
                            };
                            let tile_origin = Vec2::new(
                                chunk_origin.x + (lx as f32) * map.tile_world_size.x,
                                chunk_origin.y + (ly as f32) * map.tile_world_size.y,
                            );
                            let tile_rect = Rect2d::from_min_size(tile_origin, map.tile_world_size);
                            if cam.culling && !view_rect.intersects(tile_rect) {
                                continue;
                            }
                            let (u0, u1) = map.tileset.tile_uv_rect(tile_id);
                            let mut flags = 0u32;
                            if tile.flip_x() {
                                flags |= SPRITE_FLAG_FLIP_X;
                            }
                            if tile.flip_y() {
                                flags |= SPRITE_FLAG_FLIP_Y;
                            }
                            let world_mat = Mat4::from_translation(Vec3::new(
                                tile_origin.x,
                                tile_origin.y,
                                world_z,
                            ));
                            let mut inst = GpuSpriteInstance::from_world_matrix(
                                world_mat,
                                map.tile_world_size,
                                Vec2::ZERO,
                                u0,
                                u1,
                                map.tint,
                                flags,
                                Some(tex_bindless),
                                BindlessSamplerIndex::INVALID,
                            );
                            inst.light_layers = map.light_layers;
                            let tile_sort = SortOrder2d {
                                layer: sort.layer,
                                order_in_layer: sort.order_in_layer,
                                y_sort: true,
                                y_sort_offset: map.y_sort_offset,
                            };
                            let sort_key = SpriteSortKey::build(
                                tile_sort,
                                tile_origin.y,
                                world_z,
                                BlendMode2d::Alpha,
                                entity.index(),
                            );
                            sprite_staging.extracted.push(ExtractedSprite {
                                sort_key,
                                blend: BlendMode2d::Alpha,
                                filter: map.tileset.filter,
                                unlit: false,
                                instance: inst,
                            });
                            stats.y_sorted_tiles_emitted += 1;
                        }
                    }
                    continue;
                }

                // Fast GPU chunk-quad path: append packed tile u32s and 1 chunk descriptor.
                let tile_data_offset = tilemap_staging.tile_data.len() as u32;
                tilemap_staging
                    .tile_data
                    .extend(chunk.tiles().iter().map(|t| t.0));

                let mut desc = GpuTileChunkDesc::new(
                    [chunk_origin.x, chunk_origin.y],
                    [chunk_world_w, chunk_world_h],
                    world_z,
                    uv_offset,
                    tile_uv_size,
                    stride_uv,
                    [chunk.size().0, chunk.size().1],
                    tile_data_offset,
                    map.tileset.columns,
                    tex_bindless,
                    BindlessSamplerIndex::INVALID,
                    map.tint,
                );
                desc.bindings[3] = map.light_layers;
                let sort_key = SpriteSortKey::build(
                    SortOrder2d::new(sort.layer, sort.order_in_layer),
                    chunk_origin.y,
                    world_z,
                    BlendMode2d::Alpha,
                    entity.index(),
                );
                tilemap_staging.extracted.push(ExtractedTileChunk {
                    sort_key,
                    filter: map.tileset.filter,
                    desc,
                });
                stats.submitted_chunks += 1;
            }
        }
    });

    if tilemap_staging.extracted.is_empty() {
        return;
    }

    tilemap_staging
        .extracted
        .sort_unstable_by_key(|c| c.sort_key);

    // Group contiguous chunks sharing the same (layer, order_in_layer) into 1 batch.
    let count = tilemap_staging.extracted.len();
    tilemap_staging.chunks.reserve(count);
    let layer_key = |sk: SpriteSortKey| sk.0 & 0xFFFF_FF00_0000_0000;
    let mut cur_group = layer_key(tilemap_staging.extracted[0].sort_key);
    let mut batch_start: u32 = 0;
    let mut batch_sort_key = tilemap_staging.extracted[0].sort_key.0;

    for i in 0..count {
        let item = tilemap_staging.extracted[i];
        let grp = layer_key(item.sort_key);
        if grp != cur_group {
            tilemap_staging.batches.push(Tilemap2dBatch {
                first_chunk: batch_start,
                chunk_count: (i as u32) - batch_start,
                sort_key: batch_sort_key,
                scissor: None,
            });
            cur_group = grp;
            batch_start = i as u32;
            batch_sort_key = item.sort_key.0;
        }
        tilemap_staging.chunks.push(item.desc);
    }
    let final_len = (count as u32) - batch_start;
    if final_len > 0 {
        tilemap_staging.batches.push(Tilemap2dBatch {
            first_chunk: batch_start,
            chunk_count: final_len,
            sort_key: batch_sort_key,
            scissor: None,
        });
    }
}
