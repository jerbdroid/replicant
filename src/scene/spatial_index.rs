//! ECS-integrated hierarchical spatial index ([`SceneSpatialIndex`]) and incremental
//! synchronization system ([`sync_spatial_index_system`]).
//!
//! Partitions renderable `(&GlobalTransform, &MeshRenderer, Option<&WorldBounds>)` entities into:
//! - `static_bvh` ([`ClusteredBvh4`]): `DrawMobility::StaticCacheable` entities with valid bounds
//!   and `frustum_culled = true`. Steady-state untouched frames incur $O(\text{archetypes})$ cost.
//! - `dynamic_bvh` ([`ClusteredBvh4`]): `DrawMobility::Dynamic` entities with valid bounds and
//!   `frustum_culled = true`. Uses fast bottom-up refitting on motion and automatically rebuilds
//!   when cluster surface-area degradation exceeds [`SceneSpatialIndex::dynamic_rebuild_sa_ratio`].
//! - `always_visible`: flat bypass list for `!frustum_culled`, `OVERLAY`-only, or invalid/empty
//!   bounds so unbounded drawables never inflate BVH bounds.

use std::sync::atomic::{AtomicBool, Ordering};

use cerberus::ecs::{ComboId, Entity, QueryView};
use cerberus::scheduler::{Res, ResMut, TaskPool};
use replicant_gfx::{
    Aabb, AssetEpoch, Bvh4Input, ClusteredBvh4, DrawMobility, DrawPhaseMask, MeshRegistry,
};

use super::extract::WorldBoundsSyncState;
use super::manager::{IsolationLayer, SceneMember};
use super::mesh_renderer::{MeshRenderer, WorldBounds};
use super::transform::GlobalTransform;

/// Default surface-area degradation ratio (`current_sa / build_sa`) above which a refitted
/// dynamic BVH4 triggers a fresh parallel LBVH rebuild.
pub const DEFAULT_DYNAMIC_REBUILD_SA_RATIO: f32 = 1.5;

/// Default surface-area degradation ratio above which a refitted static BVH4 triggers a rebuild.
pub const DEFAULT_STATIC_REBUILD_SA_RATIO: f32 = 1.5;

/// Compact ECS handle stored in [`SceneSpatialIndex`] tables, indexing directly into the
/// archetype slices captured during extraction without per-entity `World` hash lookups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpatialEntry {
    pub entity: Entity,
    pub archetype_slot: u16,
    pub layer: IsolationLayer,
    pub row_index: u32,
}

/// Cumulative maintenance and occupancy telemetry for [`SceneSpatialIndex`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SpatialIndexStats {
    pub static_items: u32,
    pub dynamic_items: u32,
    pub always_visible_items: u32,
    pub static_rebuilds: u64,
    pub static_refits: u64,
    pub dynamic_rebuilds: u64,
    pub dynamic_refits: u64,
    pub skipped_clean_frames: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ArchetypeSnapshot {
    combo_id: ComboId,
    len: usize,
    first_entity: Option<Entity>,
    last_entity: Option<Entity>,
    gt_tick: u64,
    mr_tick: u64,
    wb_tick: u64,
    sm_tick: u64,
    has_static: bool,
    has_dynamic: bool,
    has_always_visible: bool,
}

impl ArchetypeSnapshot {
    #[inline]
    fn same_structure(&self, other: &Self) -> bool {
        self.combo_id == other.combo_id
            && self.len == other.len
            && self.first_entity == other.first_entity
            && self.last_entity == other.last_entity
    }

    #[inline]
    fn same_ticks(&self, other: &Self) -> bool {
        self.gt_tick == other.gt_tick
            && self.mr_tick == other.mr_tick
            && self.wb_tick == other.wb_tick
            && self.sm_tick == other.sm_tick
    }

    #[inline]
    fn bounds_or_transform_dirty(&self, prev: &Self) -> bool {
        self.gt_tick != prev.gt_tick || self.wb_tick != prev.wb_tick
    }
}

/// Mobility-partitioned hierarchical spatial index stored as a `Send + Sync` ECS resource in
/// `cerberus::ecs::World`.
///
/// Kept synchronized by [`sync_spatial_index_system`] and consumed by
/// [`super::extract_scene_system`] for sublinear hierarchical frustum culling.
#[derive(Debug)]
pub struct SceneSpatialIndex {
    static_bvh: ClusteredBvh4,
    static_entries: Vec<SpatialEntry>,
    dynamic_bvh: ClusteredBvh4,
    dynamic_entries: Vec<SpatialEntry>,
    always_visible: Vec<SpatialEntry>,

    archetypes: Vec<ArchetypeSnapshot>,
    last_sync_tick: u64,
    last_bounds_epoch: AssetEpoch,
    synced: bool,

    /// Surface-area degradation ratio threshold for rebuilding `dynamic_bvh` after a refit.
    pub dynamic_rebuild_sa_ratio: f32,
    /// Surface-area degradation ratio threshold for rebuilding `static_bvh` after a refit.
    pub static_rebuild_sa_ratio: f32,

    stats: SpatialIndexStats,
}

impl Default for SceneSpatialIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneSpatialIndex {
    /// Creates an empty, unsynced [`SceneSpatialIndex`] with default rebuild thresholds.
    #[must_use]
    pub fn new() -> Self {
        Self {
            static_bvh: ClusteredBvh4::empty(),
            static_entries: Vec::new(),
            dynamic_bvh: ClusteredBvh4::empty(),
            dynamic_entries: Vec::new(),
            always_visible: Vec::new(),
            archetypes: Vec::new(),
            last_sync_tick: 0,
            last_bounds_epoch: AssetEpoch(0),
            synced: false,
            dynamic_rebuild_sa_ratio: DEFAULT_DYNAMIC_REBUILD_SA_RATIO,
            static_rebuild_sa_ratio: DEFAULT_STATIC_REBUILD_SA_RATIO,
            stats: SpatialIndexStats::default(),
        }
    }

    /// Forces a full rebuild on the next [`sync_spatial_index_system`] invocation.
    pub fn invalidate(&mut self) {
        self.synced = false;
        self.archetypes.clear();
    }

    /// Returns `true` if [`sync_spatial_index_system`] has populated this index at least once.
    #[inline]
    #[must_use]
    pub fn is_synced(&self) -> bool {
        self.synced
    }

    /// Returns the `World` change tick recorded at the end of the last sync.
    #[inline]
    #[must_use]
    pub fn last_sync_tick(&self) -> u64 {
        self.last_sync_tick
    }

    /// Returns the [`MeshRegistry::bounds_epoch`] observed during the last sync.
    #[inline]
    #[must_use]
    pub fn last_bounds_epoch(&self) -> AssetEpoch {
        self.last_bounds_epoch
    }

    /// Total number of tracked visible renderers across static, dynamic, and always-visible sets.
    #[inline]
    #[must_use]
    pub fn total_items(&self) -> usize {
        self.static_entries.len() + self.dynamic_entries.len() + self.always_visible.len()
    }

    #[inline]
    #[must_use]
    pub fn static_bvh(&self) -> &ClusteredBvh4 {
        &self.static_bvh
    }

    #[inline]
    #[must_use]
    pub fn static_entries(&self) -> &[SpatialEntry] {
        &self.static_entries
    }

    #[inline]
    #[must_use]
    pub fn dynamic_bvh(&self) -> &ClusteredBvh4 {
        &self.dynamic_bvh
    }

    #[inline]
    #[must_use]
    pub fn dynamic_entries(&self) -> &[SpatialEntry] {
        &self.dynamic_entries
    }

    #[inline]
    #[must_use]
    pub fn always_visible(&self) -> &[SpatialEntry] {
        &self.always_visible
    }

    #[inline]
    #[must_use]
    pub fn stats(&self) -> SpatialIndexStats {
        self.stats
    }

    /// Returns `true` if the provided `(combo_id, len, gt_tick, mr_tick, wb_tick, sm_tick)`
    /// sequence matches this index's synced archetype layout and ticks, verifying that `SpatialEntry`
    /// `(archetype_slot, row_index)` handles are safe to index directly during extraction.
    #[must_use]
    pub fn matches_archetype_layout(
        &self,
        combos: &[(ComboId, usize, u64, u64, u64, u64)],
        bounds_epoch: AssetEpoch,
    ) -> bool {
        if !self.synced
            || self.last_bounds_epoch != bounds_epoch
            || self.archetypes.len() != combos.len()
        {
            return false;
        }
        self.archetypes
            .iter()
            .zip(combos.iter())
            .all(|(snap, &(cid, len, gt, mr, wb, sm))| {
                snap.combo_id == cid
                    && snap.len == len
                    && snap.gt_tick == gt
                    && snap.mr_tick == mr
                    && snap.wb_tick == wb
                    && snap.sm_tick == sm
            })
    }

    fn update_occupancy_stats(&mut self) {
        self.stats.static_items = self.static_entries.len() as u32;
        self.stats.dynamic_items = self.dynamic_entries.len() as u32;
        self.stats.always_visible_items = self.always_visible.len() as u32;
    }
}

struct CapturedArchetype<'a> {
    snapshot: ArchetypeSnapshot,
    entities: &'a [Entity],
    transforms: &'a [GlobalTransform],
    renderers: &'a [MeshRenderer],
    bounds_slice: Option<&'a [WorldBounds]>,
    members: Option<&'a [SceneMember]>,
    bounds_synced: bool,
}

#[inline]
fn resolve_entity_world_aabb(
    arch: &CapturedArchetype<'_>,
    row: usize,
    meshes: &MeshRegistry,
) -> Option<Aabb> {
    if arch.bounds_synced
        && let Some(bounds_slice) = arch.bounds_slice
    {
        let wb = &bounds_slice[row];
        if wb.is_valid() && wb.aabb.is_valid() {
            return Some(wb.aabb);
        }
    }
    let mr = &arch.renderers[row];
    meshes
        .submesh_bounds(mr.mesh, mr.submesh)
        .filter(Aabb::is_valid)
        .map(|lb| lb.transformed(arch.transforms[row].to_mat4()))
        .filter(Aabb::is_valid)
}

#[inline]
fn is_cullable_renderer(mr: &MeshRenderer) -> bool {
    mr.frustum_culled && mr.phases != DrawPhaseMask::OVERLAY && !mr.phases.is_empty()
}

/// Worker-eligible system that keeps [`SceneSpatialIndex`] synchronized with ECS
/// `(&GlobalTransform, &MeshRenderer, Option<&WorldBounds>)` archetypes.
///
/// Must run after [`super::update_world_bounds_system`] and before
/// [`super::extract_scene_system`].
///
/// - **Untouched steady-state frames**: returns in $O(\text{archetypes})$ with zero BVH work.
/// - **Dynamic-only motion**: refits `dynamic_bvh` in place (or rebuilds it if surface-area
///   degradation exceeds [`SceneSpatialIndex::dynamic_rebuild_sa_ratio`]) while leaving
///   `static_bvh` completely untouched.
/// - **Structural / material-phase / static changes**: rebuilds only the affected partition(s)
///   using parallel Morton LBVH construction on [`TaskPool`].
pub fn sync_spatial_index_system(
    renderers: QueryView<(
        &GlobalTransform,
        &MeshRenderer,
        Option<&WorldBounds>,
        Option<&SceneMember>,
    )>,
    meshes: Res<MeshRegistry>,
    bounds_sync: Res<WorldBoundsSyncState>,
    pool: Res<TaskPool>,
    mut index: ResMut<SceneSpatialIndex>,
) {
    let index = &mut *index;
    let current_bounds_epoch = meshes.bounds_epoch();
    let global_bounds_ready = bounds_sync.last_sync_tick > 0
        && bounds_sync.last_bounds_epoch == current_bounds_epoch;

    let mut snapshots: Vec<(ArchetypeSnapshot, bool)> = Vec::new();
    renderers.for_each_slices_with_combo(|combo, entities, (_, _, bounds_slice, _)| {
        let gt_tick = combo.change_tick::<GlobalTransform>().unwrap_or(0);
        let mr_tick = combo.change_tick::<MeshRenderer>().unwrap_or(0);
        let wb_tick = combo.change_tick::<WorldBounds>().unwrap_or(0);
        let sm_tick = combo.change_tick::<SceneMember>().unwrap_or(0);
        let bounds_synced = global_bounds_ready
            && bounds_slice.is_some()
            && gt_tick <= bounds_sync.last_sync_tick
            && mr_tick <= bounds_sync.last_sync_tick
            && wb_tick <= bounds_sync.last_sync_tick;

        snapshots.push((
            ArchetypeSnapshot {
                combo_id: combo.combo_id(),
                len: entities.len(),
                first_entity: entities.first().copied(),
                last_entity: entities.last().copied(),
                gt_tick,
                mr_tick,
                wb_tick,
                sm_tick,
                has_static: false,
                has_dynamic: false,
                has_always_visible: false,
            },
            bounds_synced,
        ));
    });

    let end_tick = renderers.change_tick();
    let meshes_changed = current_bounds_epoch != index.last_bounds_epoch;

    // 1. O(archetypes) clean-frame fast path (never even touches component slices).
    if index.synced
        && !meshes_changed
        && snapshots.len() == index.archetypes.len()
        && snapshots
            .iter()
            .zip(index.archetypes.iter())
            .all(|((cur, _), prev)| cur.same_structure(prev) && cur.same_ticks(prev))
    {
        index.stats.skipped_clean_frames += 1;
        index.last_sync_tick = end_tick;
        return;
    }

    let mut captured: Vec<CapturedArchetype<'_>> = snapshots
        .into_iter()
        .zip(renderers.iter_slices())
        .map(
            |(
                (snapshot, bounds_synced),
                (entities, (transforms, renderer_slice, bounds_slice, members)),
            )| {
                debug_assert_eq!(snapshot.len, entities.len());
                CapturedArchetype {
                    snapshot,
                    entities,
                    transforms,
                    renderers: renderer_slice,
                    bounds_slice,
                    members,
                    bounds_synced,
                }
            },
        )
        .collect();

    // 2. Determine whether the archetype table structure is intact so we can refit in-place or
    //    selectively rebuild only the dirty mobility partition.
    let same_archetype_table = index.synced
        && captured.len() == index.archetypes.len()
        && captured
            .iter()
            .zip(index.archetypes.iter())
            .all(|(cur, prev)| cur.snapshot.same_structure(prev));

    if same_archetype_table && !meshes_changed {
        let mut static_mr_dirty = false;
        let mut static_bounds_dirty = false;
        let mut dynamic_mr_dirty = false;
        let mut dynamic_bounds_dirty = false;
        let mut always_vis_dirty = false;

        for (cur, prev) in captured.iter_mut().zip(index.archetypes.iter()) {
            // Preserve occupancy flags unless we rebuild this archetype's partition.
            cur.snapshot.has_static = prev.has_static;
            cur.snapshot.has_dynamic = prev.has_dynamic;
            cur.snapshot.has_always_visible = prev.has_always_visible;

            let mr_changed =
                cur.snapshot.mr_tick != prev.mr_tick || cur.snapshot.sm_tick != prev.sm_tick;
            let bounds_changed = cur.snapshot.bounds_or_transform_dirty(prev);

            if mr_changed {
                // Any `MeshRenderer` mutation could toggle visibility, mobility, phases, or
                // `frustum_culled`, so both partitions sharing this archetype must rebuild.
                static_mr_dirty = true;
                dynamic_mr_dirty = true;
                always_vis_dirty = true;
            } else if bounds_changed {
                if prev.has_static {
                    static_bounds_dirty = true;
                }
                if prev.has_dynamic {
                    dynamic_bounds_dirty = true;
                }
                if prev.has_always_visible {
                    always_vis_dirty = true;
                }
            }
        }

        // If any `always_visible` entry in a dirty archetype now has valid bounds and is cullable,
        // fall through to a full rebuild so it moves into the BVH.
        let mut promoted_from_always_visible = false;
        if always_vis_dirty && !static_mr_dirty && !dynamic_mr_dirty {
            for entry in &index.always_visible {
                let arch = &captured[entry.archetype_slot as usize];
                let row = entry.row_index as usize;
                let mr = &arch.renderers[row];
                if mr.visible
                    && is_cullable_renderer(mr)
                    && resolve_entity_world_aabb(arch, row, &meshes).is_some()
                {
                    promoted_from_always_visible = true;
                    break;
                }
            }
        }

        if !static_mr_dirty && !dynamic_mr_dirty && !promoted_from_always_visible {
            let mut need_full_rebuild = false;

            if dynamic_bounds_dirty && !index.dynamic_entries.is_empty() {
                let saw_invalid = AtomicBool::new(false);
                let entries_ref = &index.dynamic_entries;
                let captured_ref = &captured;
                let meshes_ref: &MeshRegistry = &meshes;

                index.dynamic_bvh.refit(Some(&pool), |item_idx| {
                    let entry = entries_ref[item_idx as usize];
                    let arch = &captured_ref[entry.archetype_slot as usize];
                    match resolve_entity_world_aabb(arch, entry.row_index as usize, meshes_ref) {
                        Some(aabb) => aabb,
                        None => {
                            saw_invalid.store(true, Ordering::Relaxed);
                            Aabb::EMPTY
                        }
                    }
                });

                if saw_invalid.load(Ordering::Relaxed) {
                    need_full_rebuild = true;
                } else if index.dynamic_bvh.surface_area_degradation_ratio()
                    > index.dynamic_rebuild_sa_ratio
                {
                    rebuild_partition_from_entries(
                        &index.dynamic_entries,
                        &captured,
                        &meshes,
                        &pool,
                        &mut index.dynamic_bvh,
                    );
                    index.stats.dynamic_rebuilds += 1;
                } else {
                    index.stats.dynamic_refits += 1;
                }
            }

            if !need_full_rebuild && static_bounds_dirty && !index.static_entries.is_empty() {
                let saw_invalid = AtomicBool::new(false);
                let entries_ref = &index.static_entries;
                let captured_ref = &captured;
                let meshes_ref: &MeshRegistry = &meshes;

                index.static_bvh.refit(Some(&pool), |item_idx| {
                    let entry = entries_ref[item_idx as usize];
                    let arch = &captured_ref[entry.archetype_slot as usize];
                    match resolve_entity_world_aabb(arch, entry.row_index as usize, meshes_ref) {
                        Some(aabb) => aabb,
                        None => {
                            saw_invalid.store(true, Ordering::Relaxed);
                            Aabb::EMPTY
                        }
                    }
                });

                if saw_invalid.load(Ordering::Relaxed) {
                    need_full_rebuild = true;
                } else if index.static_bvh.surface_area_degradation_ratio()
                    > index.static_rebuild_sa_ratio
                {
                    rebuild_partition_from_entries(
                        &index.static_entries,
                        &captured,
                        &meshes,
                        &pool,
                        &mut index.static_bvh,
                    );
                    index.stats.static_rebuilds += 1;
                } else {
                    index.stats.static_refits += 1;
                }
            }

            if !need_full_rebuild {
                index.archetypes = captured.iter().map(|c| c.snapshot).collect();
                index.last_sync_tick = end_tick;
                index.last_bounds_epoch = current_bounds_epoch;
                return;
            }
        }
    }

    // 3. Structural / MeshRenderer / MeshRegistry bounds_epoch change: check if all static-bearing
    //    archetypes stayed at the same slot with identical structure & ticks so we can skip scanning
    //    pure-static archetypes and preserve `static_bvh` while rebuilding `dynamic_bvh` +
    //    `always_visible`.
    let mut can_preserve_static = index.synced
        && !meshes_changed
        && !index.static_entries.is_empty()
        && index.archetypes.iter().enumerate().all(|(slot, prev)| {
            if !prev.has_static {
                return true;
            }
            captured
                .get(slot)
                .is_some_and(|cur| cur.snapshot.same_structure(prev) && cur.snapshot.same_ticks(prev))
        });

    let mut new_static_entries = Vec::new();
    let mut new_static_inputs = Vec::new();
    let mut new_dynamic_entries = Vec::new();
    let mut new_dynamic_inputs = Vec::new();
    let mut new_always_visible = Vec::new();
    let mut skipped_preserved_static_slots: Vec<usize> = Vec::new();

    for (slot_idx, arch) in captured.iter_mut().enumerate() {
        let slot = slot_idx as u16;
        let prev_snap = index.archetypes.get(slot_idx).copied();
        let preserve_this_static =
            can_preserve_static && prev_snap.is_some_and(|prev| prev.has_static);

        if preserve_this_static {
            arch.snapshot.has_static = true;
            if let Some(prev) = prev_snap
                && !prev.has_dynamic
                && !prev.has_always_visible
            {
                // Pure-static untouched archetype: O(1) skip without scanning its entities.
                skipped_preserved_static_slots.push(slot_idx);
                continue;
            }
            skipped_preserved_static_slots.push(slot_idx);
        }

        for (row_idx, (&entity, mr)) in arch.entities.iter().zip(arch.renderers.iter()).enumerate()
        {
            if !mr.visible || mr.phases.is_empty() {
                continue;
            }
            let layer = if let Some(members) = arch.members {
                let m = members[row_idx];
                if !m.visible {
                    continue;
                }
                m.layer
            } else {
                IsolationLayer::DEFAULT
            };
            let entry = SpatialEntry {
                entity,
                archetype_slot: slot,
                layer,
                row_index: row_idx as u32,
            };

            if !is_cullable_renderer(mr) {
                arch.snapshot.has_always_visible = true;
                new_always_visible.push(entry);
                continue;
            }

            let Some(world_aabb) = resolve_entity_world_aabb(arch, row_idx, &meshes) else {
                arch.snapshot.has_always_visible = true;
                new_always_visible.push(entry);
                continue;
            };

            match mr.mobility {
                DrawMobility::StaticCacheable => {
                    arch.snapshot.has_static = true;
                    if !preserve_this_static {
                        // A static entity appeared in a non-preserved archetype; we must rebuild
                        // `static_bvh` across all static archetypes.
                        can_preserve_static = false;
                        let item_index = new_static_entries.len() as u32;
                        new_static_entries.push(entry);
                        new_static_inputs.push(Bvh4Input {
                            aabb: world_aabb,
                            phase_mask: mr.phases,
                            item_index,
                        });
                    }
                }
                DrawMobility::Dynamic => {
                    arch.snapshot.has_dynamic = true;
                    let item_index = new_dynamic_entries.len() as u32;
                    new_dynamic_entries.push(entry);
                    new_dynamic_inputs.push(Bvh4Input {
                        aabb: world_aabb,
                        phase_mask: mr.phases,
                        item_index,
                    });
                }
            }
        }
    }

    // If a new static entity invalidated static preservation partway through, backfill the
    // previously skipped untouched static archetypes before rebuilding `static_bvh`.
    if !can_preserve_static && !skipped_preserved_static_slots.is_empty() {
        for slot_idx in skipped_preserved_static_slots {
            let slot = slot_idx as u16;
            let arch = &captured[slot_idx];
            for (row_idx, (&entity, mr)) in
                arch.entities.iter().zip(arch.renderers.iter()).enumerate()
            {
                if !mr.visible
                    || mr.phases.is_empty()
                    || mr.mobility != DrawMobility::StaticCacheable
                    || !is_cullable_renderer(mr)
                {
                    continue;
                }
                let layer = if let Some(members) = arch.members {
                    let m = members[row_idx];
                    if !m.visible {
                        continue;
                    }
                    m.layer
                } else {
                    IsolationLayer::DEFAULT
                };
                if let Some(world_aabb) = resolve_entity_world_aabb(arch, row_idx, &meshes) {
                    let item_index = new_static_entries.len() as u32;
                    new_static_entries.push(SpatialEntry {
                        entity,
                        archetype_slot: slot,
                        layer,
                        row_index: row_idx as u32,
                    });
                    new_static_inputs.push(Bvh4Input {
                        aabb: world_aabb,
                        phase_mask: mr.phases,
                        item_index,
                    });
                }
            }
        }
    }

    if !can_preserve_static {
        let had_static_or_new = !index.static_entries.is_empty() || !new_static_entries.is_empty();
        index.static_bvh = ClusteredBvh4::build(&new_static_inputs, Some(&pool));
        index.static_entries = new_static_entries;
        if had_static_or_new {
            index.stats.static_rebuilds += 1;
        }
    }

    let had_dynamic_or_new = !index.dynamic_entries.is_empty() || !new_dynamic_entries.is_empty();
    index.dynamic_bvh = ClusteredBvh4::build(&new_dynamic_inputs, Some(&pool));
    index.dynamic_entries = new_dynamic_entries;
    if had_dynamic_or_new {
        index.stats.dynamic_rebuilds += 1;
    }

    index.always_visible = new_always_visible;
    index.archetypes = captured.iter().map(|c| c.snapshot).collect();
    index.last_sync_tick = end_tick;
    index.last_bounds_epoch = current_bounds_epoch;
    index.synced = true;
    index.update_occupancy_stats();
}

fn rebuild_partition_from_entries(
    entries: &[SpatialEntry],
    captured: &[CapturedArchetype<'_>],
    meshes: &MeshRegistry,
    pool: &TaskPool,
    bvh: &mut ClusteredBvh4,
) {
    let mut inputs = Vec::with_capacity(entries.len());
    for (idx, &entry) in entries.iter().enumerate() {
        let arch = &captured[entry.archetype_slot as usize];
        let row = entry.row_index as usize;
        if let Some(aabb) = resolve_entity_world_aabb(arch, row, meshes) {
            inputs.push(Bvh4Input {
                aabb,
                phase_mask: arch.renderers[row].phases,
                item_index: idx as u32,
            });
        }
    }
    *bvh = ClusteredBvh4::build(&inputs, Some(pool));
}
