//! Clustered 4-ary Bounding Volume Hierarchy (BVH4 / QBVH) for sublinear hierarchical frustum
//! culling and parallel frontier extraction.
//!
//! - Spatially sorts input items via 30-bit Morton codes (parallel 4-pass 8-bit radix sort on
//!   Cerberus [`TaskPool`]) and groups them into [`SPATIAL_CLUSTER_SIZE`] (64) leaf clusters.
//! - Builds a Karras (2012) binary LBVH over the clusters in parallel, propagates bounds and
//!   [`DrawPhaseMask`] unions bottom-up, and collapses into breadth-first 128-byte [`Bvh4Node`]s
//!   with pre-packed SoA child AABBs for 1-call [`FrustumSoa::classify_soa_x4_propagated`] tests.
//! - Supports fast bottom-up refitting for dynamic objects, active plane-mask propagation,
//!   `Inside` subtree short-circuiting, and phase-mask subtree pruning.

use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering};

use cerberus::scheduler::TaskPool;
use glam::{Vec3, Vec4};

use crate::draw_list::DrawPhaseMask;

use super::frustum::FrustumSoa;
use super::mesh_data::Aabb;

/// Number of spatially-coherent items grouped into each [`SpatialCluster`] leaf.
pub const SPATIAL_CLUSTER_SIZE: usize = 64;

/// High bit set on [`Bvh4Node::children`] entries that point to a [`SpatialCluster`] leaf
/// rather than an internal [`Bvh4Node`].
pub const BVH4_LEAF_FLAG: u32 = 1 << 31;

/// Sentinel child reference indicating an unused lane in a [`Bvh4Node`].
pub const BVH4_EMPTY_CHILD: u32 = u32::MAX;

/// Minimum item count before enabling parallel `TaskPool` passes during BVH construction.
const PARALLEL_BUILD_THRESHOLD: usize = 4096;

/// Minimum cluster count before enabling parallel `TaskPool` LBVH / refit passes.
const PARALLEL_CLUSTER_THRESHOLD: usize = 512;

/// `Sync` wrapper around a raw mutable pointer for disjoint `TaskPool::parallel_for` writes.
///
/// Using `.ptr()` ensures Rust 2024 closures capture `&SyncMutPtr<T>` rather than the inner `*mut T`.
struct SyncMutPtr<T>(*mut T);
// SAFETY: Callers guarantee every parallel worker writes strictly disjoint elements or synchronizes
// via atomics.
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}
impl<T> SyncMutPtr<T> {
    #[inline]
    fn ptr(&self) -> *mut T {
        self.0
    }
}

/// Input primitive descriptor for [`ClusteredBvh4::build`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bvh4Input {
    pub aabb: Aabb,
    pub phase_mask: DrawPhaseMask,
    /// Opaque caller-defined payload index (e.g., index into an ECS spatial entry table).
    pub item_index: u32,
}

/// 4 world-space AABBs pre-packed in Structure-of-Arrays (SoA) center/half-extents form
/// (96 bytes, 16-byte aligned) for zero-transpose 4-wide SIMD [`FrustumSoa`] testing.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoaAabb4 {
    pub cx: Vec4,
    pub cy: Vec4,
    pub cz: Vec4,
    pub ex: Vec4,
    pub ey: Vec4,
    pub ez: Vec4,
}

impl Default for SoaAabb4 {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl SoaAabb4 {
    pub const ZERO: Self = Self {
        cx: Vec4::ZERO,
        cy: Vec4::ZERO,
        cz: Vec4::ZERO,
        ex: Vec4::ZERO,
        ey: Vec4::ZERO,
        ez: Vec4::ZERO,
    };

    /// Packs 4 [`Aabb`]s into SoA form. Invalid/empty AABBs are stored as zero-extent points at
    /// the origin.
    #[inline]
    #[must_use]
    pub fn from_aabbs(aabbs: &[Aabb; 4]) -> Self {
        let mut c = [Vec3::ZERO; 4];
        let mut e = [Vec3::ZERO; 4];
        for i in 0..4 {
            if aabbs[i].is_valid() {
                c[i] = aabbs[i].center();
                e[i] = aabbs[i].half_extents();
            }
        }
        Self {
            cx: Vec4::new(c[0].x, c[1].x, c[2].x, c[3].x),
            cy: Vec4::new(c[0].y, c[1].y, c[2].y, c[3].y),
            cz: Vec4::new(c[0].z, c[1].z, c[2].z, c[3].z),
            ex: Vec4::new(e[0].x, e[1].x, e[2].x, e[3].x),
            ey: Vec4::new(e[0].y, e[1].y, e[2].y, e[3].y),
            ez: Vec4::new(e[0].z, e[1].z, e[2].z, e[3].z),
        }
    }

    /// Reconstructs the [`Aabb`] stored in `lane` (`0..4`).
    #[inline]
    #[must_use]
    pub fn lane_aabb(&self, lane: usize) -> Aabb {
        let center = Vec3::new(self.cx[lane], self.cy[lane], self.cz[lane]);
        let extents = Vec3::new(self.ex[lane], self.ey[lane], self.ez[lane]);
        Aabb::from_center_extents(center, extents)
    }

    /// Updates a single `lane` (`0..4`) from `aabb`.
    #[inline]
    pub fn set_lane(&mut self, lane: usize, aabb: &Aabb) {
        let (c, e) = if aabb.is_valid() {
            (aabb.center(), aabb.half_extents())
        } else {
            (Vec3::ZERO, Vec3::ZERO)
        };
        self.cx[lane] = c.x;
        self.cy[lane] = c.y;
        self.cz[lane] = c.z;
        self.ex[lane] = e.x;
        self.ey[lane] = e.y;
        self.ez[lane] = e.z;
    }
}

/// 4-wide internal BVH4 node (128 bytes, 64-byte cache-line aligned) storing pre-packed SoA
/// child AABBs, child references, and subtree [`DrawPhaseMask`] unions.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bvh4Node {
    pub cx: Vec4,
    pub cy: Vec4,
    pub cz: Vec4,
    pub ex: Vec4,
    pub ey: Vec4,
    pub ez: Vec4,
    /// Child reference per lane:
    /// - `BVH4_EMPTY_CHILD` (`u32::MAX`): unused lane
    /// - `(ref & BVH4_LEAF_FLAG) != 0`: leaf [`SpatialCluster`] index `ref & !BVH4_LEAF_FLAG`
    /// - otherwise: internal [`Bvh4Node`] index
    pub children: [u32; 4],
    /// Bitwise OR of [`DrawPhaseMask`] across each child's subtree.
    pub child_phase_masks: [DrawPhaseMask; 4],
}

impl Default for Bvh4Node {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Bvh4Node {
    pub const EMPTY: Self = Self {
        cx: Vec4::ZERO,
        cy: Vec4::ZERO,
        cz: Vec4::ZERO,
        ex: Vec4::ZERO,
        ey: Vec4::ZERO,
        ez: Vec4::ZERO,
        children: [BVH4_EMPTY_CHILD; 4],
        child_phase_masks: [DrawPhaseMask::EMPTY; 4],
    };

    /// Sets `lane` (`0..4`) to point to `child_ref` with bounding box `aabb` and `phase_mask`.
    #[inline]
    pub fn set_child(
        &mut self,
        lane: usize,
        child_ref: u32,
        aabb: &Aabb,
        phase_mask: DrawPhaseMask,
    ) {
        let (c, e) = if aabb.is_valid() {
            (aabb.center(), aabb.half_extents())
        } else {
            (Vec3::ZERO, Vec3::ZERO)
        };
        self.cx[lane] = c.x;
        self.cy[lane] = c.y;
        self.cz[lane] = c.z;
        self.ex[lane] = e.x;
        self.ey[lane] = e.y;
        self.ez[lane] = e.z;
        self.children[lane] = child_ref;
        self.child_phase_masks[lane] = phase_mask;
    }

    /// Reconstructs the tight union [`Aabb`] of all populated children in this node.
    #[inline]
    #[must_use]
    pub fn union_aabb(&self) -> Aabb {
        let mut bounds = Aabb::EMPTY;
        for lane in 0..4 {
            if self.children[lane] != BVH4_EMPTY_CHILD {
                let c = Vec3::new(self.cx[lane], self.cy[lane], self.cz[lane]);
                let e = Vec3::new(self.ex[lane], self.ey[lane], self.ez[lane]);
                bounds = bounds.union(&Aabb::from_center_extents(c, e));
            }
        }
        bounds
    }

    /// Returns the union [`DrawPhaseMask`] of all populated children in this node.
    #[inline]
    #[must_use]
    pub fn union_phase_mask(&self) -> DrawPhaseMask {
        let mut mask = DrawPhaseMask::EMPTY;
        for lane in 0..4 {
            if self.children[lane] != BVH4_EMPTY_CHILD {
                mask = mask.union(self.child_phase_masks[lane]);
            }
        }
        mask
    }
}

/// Contiguous leaf cluster of up to [`SPATIAL_CLUSTER_SIZE`] spatially-sorted items.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpatialCluster {
    /// Start offset into [`ClusteredBvh4::item_indices`].
    pub first_item: u32,
    /// Start offset into [`ClusteredBvh4::leaf_soa_aabbs`].
    pub first_soa_block: u32,
    /// Number of items in this cluster (`1..=SPATIAL_CLUSTER_SIZE`).
    pub item_count: u16,
    /// Number of [`SoaAabb4`] blocks (`item_count.div_ceil(4)`).
    pub soa_block_count: u16,
    /// Union of [`DrawPhaseMask`] across all items in this cluster.
    pub phase_mask: DrawPhaseMask,
}

/// Subtree work item produced by [`ClusteredBvh4::collect_frontier`] for parallel extraction on
/// [`TaskPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bvh4FrontierTask {
    /// Internal node index or leaf cluster reference (`BVH4_LEAF_FLAG | cluster_idx`).
    pub node_ref: u32,
    /// Subset of frustum planes still straddled by this subtree (`0` if `guaranteed_inside`).
    pub plane_mask: u8,
    /// `true` when this entire subtree lies strictly inside all enabled frustum planes.
    pub guaranteed_inside: bool,
}

/// Telemetry counters accumulated during [`ClusteredBvh4`] frustum traversal.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Bvh4TraversalStats {
    pub nodes_tested: u32,
    pub nodes_culled: u32,
    pub clusters_accepted_inside: u32,
    pub clusters_tested_intersecting: u32,
}

impl Bvh4TraversalStats {
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.nodes_tested += other.nodes_tested;
        self.nodes_culled += other.nodes_culled;
        self.clusters_accepted_inside += other.clusters_accepted_inside;
        self.clusters_tested_intersecting += other.clusters_tested_intersecting;
    }
}

/// Flat, cache-friendly clustered 4-ary BVH (`BVH4`) storing spatially-sorted 64-item leaf
/// clusters and breadth-first internal [`Bvh4Node`]s.
#[derive(Debug, Clone)]
pub struct ClusteredBvh4 {
    nodes: Vec<Bvh4Node>,
    clusters: Vec<SpatialCluster>,
    cluster_bounds: Vec<Aabb>,
    item_indices: Vec<u32>,
    leaf_soa_aabbs: Vec<SoaAabb4>,
    root_ref: u32,
    root_bounds: Aabb,
    root_phase_mask: DrawPhaseMask,
    build_surface_area: f32,
    current_surface_area: f32,
}

impl Default for ClusteredBvh4 {
    fn default() -> Self {
        Self::empty()
    }
}

impl ClusteredBvh4 {
    /// Creates an empty [`ClusteredBvh4`].
    #[inline]
    #[must_use]
    pub fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            clusters: Vec::new(),
            cluster_bounds: Vec::new(),
            item_indices: Vec::new(),
            leaf_soa_aabbs: Vec::new(),
            root_ref: BVH4_EMPTY_CHILD,
            root_bounds: Aabb::EMPTY,
            root_phase_mask: DrawPhaseMask::EMPTY,
            build_surface_area: 0.0,
            current_surface_area: 0.0,
        }
    }

    /// Builds a [`ClusteredBvh4`] from `inputs`, optionally parallelizing Morton sorting,
    /// cluster packing, and LBVH construction across `pool`.
    #[must_use]
    pub fn build(inputs: &[Bvh4Input], pool: Option<&TaskPool>) -> Self {
        let n = inputs.len();
        if n == 0 {
            return Self::empty();
        }

        let parallel_items =
            pool.filter(|p| p.thread_count() > 1 && n >= PARALLEL_BUILD_THRESHOLD);

        // 1. Compute centroid bounding box for Morton quantization.
        let centroid_bounds = compute_centroid_bounds(inputs, parallel_items);
        let centroid_min = centroid_bounds.min;
        let centroid_extent = centroid_bounds.max - centroid_bounds.min;
        let inv_extent = Vec3::new(
            if centroid_extent.x > 0.0 {
                1.0 / centroid_extent.x
            } else {
                0.0
            },
            if centroid_extent.y > 0.0 {
                1.0 / centroid_extent.y
            } else {
                0.0
            },
            if centroid_extent.z > 0.0 {
                1.0 / centroid_extent.z
            } else {
                0.0
            },
        );

        // 2. Compute 30-bit Morton codes and sort `(morton, input_idx)` via 4-pass 8-bit radix sort.
        let mut keys = compute_morton_keys(inputs, centroid_min, inv_extent, parallel_items);
        radix_sort_morton_keys(&mut keys, parallel_items);

        // 3. Pack sorted items into `SPATIAL_CLUSTER_SIZE` leaf clusters + pre-packed `SoaAabb4`.
        let cluster_count = n.div_ceil(SPATIAL_CLUSTER_SIZE);
        let parallel_clusters =
            pool.filter(|p| p.thread_count() > 1 && cluster_count >= PARALLEL_CLUSTER_THRESHOLD);

        let (clusters, cluster_bounds, cluster_mortons, item_indices, leaf_soa_aabbs) =
            pack_spatial_clusters(inputs, &keys, cluster_count, parallel_clusters);

        let total_cluster_sa: f32 = cluster_bounds.iter().map(Aabb::surface_area).sum();

        // Single-cluster fast path (no internal BVH4 nodes required).
        if cluster_count == 1 {
            let root_bounds = cluster_bounds[0];
            let root_phase_mask = clusters[0].phase_mask;
            return Self {
                nodes: Vec::new(),
                clusters,
                cluster_bounds,
                item_indices,
                leaf_soa_aabbs,
                root_ref: BVH4_LEAF_FLAG,
                root_bounds,
                root_phase_mask,
                build_surface_area: total_cluster_sa,
                current_surface_area: total_cluster_sa,
            };
        }

        // 4. Build Karras (2012) binary LBVH over the clusters and propagate bounds bottom-up.
        let bin_tree = build_binary_lbvh(
            &cluster_mortons,
            &cluster_bounds,
            &clusters,
            parallel_clusters,
        );

        // 5. Collapse binary LBVH top-down into breadth-first 4-wide `Bvh4Node`s.
        let nodes = collapse_binary_to_bvh4(&bin_tree, &cluster_bounds, &clusters);
        let root_bounds = bin_tree.bounds[0];
        let root_phase_mask = bin_tree.phases[0];

        Self {
            nodes,
            clusters,
            cluster_bounds,
            item_indices,
            leaf_soa_aabbs,
            root_ref: 0,
            root_bounds,
            root_phase_mask,
            build_surface_area: total_cluster_sa,
            current_surface_area: total_cluster_sa,
        }
    }

    /// Refits all leaf clusters and internal [`Bvh4Node`]s bottom-up using updated world-space
    /// AABBs queried by `item_aabb(item_index)`.
    ///
    /// Exploits the breadth-first layout of `nodes`: iterating in reverse visits every child
    /// strictly before its parent in a single linear pass with zero recursion.
    pub fn refit<F>(&mut self, pool: Option<&TaskPool>, item_aabb: F)
    where
        F: Fn(u32) -> Aabb + Sync,
    {
        let cluster_count = self.clusters.len();
        if cluster_count == 0 {
            return;
        }

        let parallel_clusters =
            pool.filter(|p| p.thread_count() > 1 && cluster_count >= PARALLEL_CLUSTER_THRESHOLD);

        if let Some(pool) = parallel_clusters {
            let clusters_ref = &self.clusters;
            let items_ref = &self.item_indices;
            let bounds_ptr = SyncMutPtr(self.cluster_bounds.as_mut_ptr());
            let soa_ptr = SyncMutPtr(self.leaf_soa_aabbs.as_mut_ptr());
            let item_aabb_ref = &item_aabb;

            pool.parallel_for(cluster_count, |c_idx| {
                let cluster = clusters_ref[c_idx];
                let first_item = cluster.first_item as usize;
                let count = cluster.item_count as usize;
                let first_soa = cluster.first_soa_block as usize;
                let soa_count = cluster.soa_block_count as usize;
                // SAFETY: Disjoint per `c_idx`.
                let soa_slice = unsafe {
                    std::slice::from_raw_parts_mut(soa_ptr.ptr().add(first_soa), soa_count)
                };
                let c_aabb = refit_single_cluster(
                    &items_ref[first_item..first_item + count],
                    soa_slice,
                    item_aabb_ref,
                );
                // SAFETY: Disjoint index `c_idx < cluster_count`.
                unsafe {
                    *bounds_ptr.ptr().add(c_idx) = c_aabb;
                }
            });
        } else {
            for (c_idx, cluster) in self.clusters.iter().enumerate() {
                let first_item = cluster.first_item as usize;
                let count = cluster.item_count as usize;
                let first_soa = cluster.first_soa_block as usize;
                let soa_count = cluster.soa_block_count as usize;
                let c_aabb = refit_single_cluster(
                    &self.item_indices[first_item..first_item + count],
                    &mut self.leaf_soa_aabbs[first_soa..first_soa + soa_count],
                    &item_aabb,
                );
                self.cluster_bounds[c_idx] = c_aabb;
            }
        }

        self.current_surface_area = self.cluster_bounds.iter().map(Aabb::surface_area).sum();

        if self.nodes.is_empty() {
            self.root_bounds = self.cluster_bounds[0];
            return;
        }

        // Bottom-up reverse pass over BFS-ordered internal nodes.
        let mut node_bounds = vec![Aabb::EMPTY; self.nodes.len()];
        for idx in (0..self.nodes.len()).rev() {
            let mut node = self.nodes[idx];
            let mut parent_aabb = Aabb::EMPTY;
            for lane in 0..4 {
                let child = node.children[lane];
                if child == BVH4_EMPTY_CHILD {
                    continue;
                }
                let child_aabb = if (child & BVH4_LEAF_FLAG) != 0 {
                    self.cluster_bounds[(child & !BVH4_LEAF_FLAG) as usize]
                } else {
                    node_bounds[child as usize]
                };
                let phase = node.child_phase_masks[lane];
                node.set_child(lane, child, &child_aabb, phase);
                parent_aabb = parent_aabb.union(&child_aabb);
            }
            self.nodes[idx] = node;
            node_bounds[idx] = parent_aabb;
        }
        self.root_bounds = node_bounds[0];
    }

    /// Returns `true` if the BVH contains zero items.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.root_ref == BVH4_EMPTY_CHILD
    }

    /// Total number of items stored across all leaf clusters.
    #[inline]
    #[must_use]
    pub fn item_count(&self) -> usize {
        self.item_indices.len()
    }

    /// Number of internal [`Bvh4Node`]s.
    #[inline]
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of [`SpatialCluster`] leaves.
    #[inline]
    #[must_use]
    pub fn cluster_count(&self) -> usize {
        self.clusters.len()
    }

    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[Bvh4Node] {
        &self.nodes
    }

    #[inline]
    #[must_use]
    pub fn clusters(&self) -> &[SpatialCluster] {
        &self.clusters
    }

    #[inline]
    #[must_use]
    pub fn cluster_bounds(&self) -> &[Aabb] {
        &self.cluster_bounds
    }

    #[inline]
    #[must_use]
    pub fn item_indices(&self) -> &[u32] {
        &self.item_indices
    }

    #[inline]
    #[must_use]
    pub fn leaf_soa_aabbs(&self) -> &[SoaAabb4] {
        &self.leaf_soa_aabbs
    }

    #[inline]
    #[must_use]
    pub fn root_bounds(&self) -> Aabb {
        self.root_bounds
    }

    #[inline]
    #[must_use]
    pub fn root_phase_mask(&self) -> DrawPhaseMask {
        self.root_phase_mask
    }

    /// Ratio of current total cluster surface area to build-time surface area (`>= 1.0` when
    /// dynamic refitting stretches clusters). Useful for triggering dynamic BVH rebuilds.
    #[inline]
    #[must_use]
    pub fn surface_area_degradation_ratio(&self) -> f32 {
        if self.build_surface_area > 0.0 {
            self.current_surface_area / self.build_surface_area
        } else {
            1.0
        }
    }

    /// Returns the slice of `item_index` values belonging to `cluster_idx`.
    #[inline]
    #[must_use]
    pub fn cluster_items(&self, cluster_idx: usize) -> &[u32] {
        let c = &self.clusters[cluster_idx];
        let start = c.first_item as usize;
        &self.item_indices[start..start + c.item_count as usize]
    }

    /// Returns the pre-packed [`SoaAabb4`] slice belonging to `cluster_idx`.
    #[inline]
    #[must_use]
    pub fn cluster_soa_aabbs(&self, cluster_idx: usize) -> &[SoaAabb4] {
        let c = &self.clusters[cluster_idx];
        let start = c.first_soa_block as usize;
        &self.leaf_soa_aabbs[start..start + c.soa_block_count as usize]
    }

    /// Performs a coarse breadth-first top-down traversal from the root until at least
    /// `target_tasks` frontier subtrees are collected (or no internal nodes remain to split).
    ///
    /// The returned `out` list is in deterministic traversal order and can be fanned out across
    /// Cerberus [`TaskPool::parallel_for`] with [`Self::traverse_subtree`].
    pub fn collect_frontier(
        &self,
        frustum_soa: &FrustumSoa,
        initial_plane_mask: u8,
        view_phases: DrawPhaseMask,
        target_tasks: usize,
        out: &mut Vec<Bvh4FrontierTask>,
        stats: &mut Bvh4TraversalStats,
    ) {
        out.clear();
        if self.is_empty() || !self.root_phase_mask.intersects(view_phases) {
            return;
        }

        // Single-cluster tree: test root AABB once.
        if (self.root_ref & BVH4_LEAF_FLAG) != 0 {
            let Some((child_mask, inside)) =
                classify_single_aabb(frustum_soa, &self.root_bounds, initial_plane_mask)
            else {
                stats.nodes_culled += 1;
                return;
            };
            out.push(Bvh4FrontierTask {
                node_ref: self.root_ref,
                plane_mask: child_mask,
                guaranteed_inside: inside,
            });
            return;
        }

        let target = target_tasks.max(1);
        let mut queue: VecDeque<Bvh4FrontierTask> = VecDeque::with_capacity(target * 2);
        queue.push_back(Bvh4FrontierTask {
            node_ref: self.root_ref,
            plane_mask: initial_plane_mask,
            guaranteed_inside: initial_plane_mask == 0,
        });

        while let Some(task) = queue.front().copied() {
            if queue.len() + out.len() >= target {
                break;
            }
            queue.pop_front();

            // Leaves cannot be split further; move them straight into `out`.
            if (task.node_ref & BVH4_LEAF_FLAG) != 0 {
                out.push(task);
                continue;
            }

            let node = &self.nodes[task.node_ref as usize];
            if task.guaranteed_inside {
                for lane in 0..4 {
                    let child = node.children[lane];
                    if child == BVH4_EMPTY_CHILD
                        || !node.child_phase_masks[lane].intersects(view_phases)
                    {
                        continue;
                    }
                    queue.push_back(Bvh4FrontierTask {
                        node_ref: child,
                        plane_mask: 0,
                        guaranteed_inside: true,
                    });
                }
            } else {
                stats.nodes_tested += 1;
                let res = frustum_soa.classify_soa_x4_propagated(
                    node.cx,
                    node.cy,
                    node.cz,
                    node.ex,
                    node.ey,
                    node.ez,
                    task.plane_mask,
                );
                for lane in 0..4 {
                    let child = node.children[lane];
                    if child == BVH4_EMPTY_CHILD
                        || !node.child_phase_masks[lane].intersects(view_phases)
                    {
                        continue;
                    }
                    if res.is_outside(lane) {
                        stats.nodes_culled += 1;
                        continue;
                    }
                    let child_mask = res.child_plane_masks[lane];
                    queue.push_back(Bvh4FrontierTask {
                        node_ref: child,
                        plane_mask: child_mask,
                        guaranteed_inside: child_mask == 0,
                    });
                }
            }
        }

        out.extend(queue);
    }

    /// Traverses a single [`Bvh4FrontierTask`] subtree depth-first using a reusable `stack`,
    /// invoking `on_cluster(cluster_idx, active_plane_mask, guaranteed_inside)` for every
    /// surviving [`SpatialCluster`] leaf.
    pub fn traverse_subtree<F>(
        &self,
        task: Bvh4FrontierTask,
        frustum_soa: &FrustumSoa,
        view_phases: DrawPhaseMask,
        stack: &mut Vec<Bvh4FrontierTask>,
        stats: &mut Bvh4TraversalStats,
        mut on_cluster: F,
    ) where
        F: FnMut(u32, u8, bool),
    {
        stack.clear();
        stack.push(task);

        while let Some(cur) = stack.pop() {
            if (cur.node_ref & BVH4_LEAF_FLAG) != 0 {
                let cluster_idx = cur.node_ref & !BVH4_LEAF_FLAG;
                if cur.guaranteed_inside {
                    stats.clusters_accepted_inside += 1;
                } else {
                    stats.clusters_tested_intersecting += 1;
                }
                on_cluster(cluster_idx, cur.plane_mask, cur.guaranteed_inside);
                continue;
            }

            let node = &self.nodes[cur.node_ref as usize];
            if cur.guaranteed_inside {
                // Push in reverse lane order so DFS visits lanes 0..4 in deterministic order.
                for lane in (0..4).rev() {
                    let child = node.children[lane];
                    if child == BVH4_EMPTY_CHILD
                        || !node.child_phase_masks[lane].intersects(view_phases)
                    {
                        continue;
                    }
                    stack.push(Bvh4FrontierTask {
                        node_ref: child,
                        plane_mask: 0,
                        guaranteed_inside: true,
                    });
                }
            } else {
                stats.nodes_tested += 1;
                let res = frustum_soa.classify_soa_x4_propagated(
                    node.cx,
                    node.cy,
                    node.cz,
                    node.ex,
                    node.ey,
                    node.ez,
                    cur.plane_mask,
                );
                for lane in (0..4).rev() {
                    let child = node.children[lane];
                    if child == BVH4_EMPTY_CHILD
                        || !node.child_phase_masks[lane].intersects(view_phases)
                    {
                        continue;
                    }
                    if res.is_outside(lane) {
                        stats.nodes_culled += 1;
                        continue;
                    }
                    let child_mask = res.child_plane_masks[lane];
                    stack.push(Bvh4FrontierTask {
                        node_ref: child,
                        plane_mask: child_mask,
                        guaranteed_inside: child_mask == 0,
                    });
                }
            }
        }
    }

    /// Single-threaded convenience traversal of the entire tree against `frustum_soa`.
    pub fn traverse_frustum<F>(
        &self,
        frustum_soa: &FrustumSoa,
        initial_plane_mask: u8,
        view_phases: DrawPhaseMask,
        stats: &mut Bvh4TraversalStats,
        on_cluster: F,
    ) where
        F: FnMut(u32, u8, bool),
    {
        if self.is_empty() || !self.root_phase_mask.intersects(view_phases) {
            return;
        }
        let mut stack = Vec::with_capacity(64);
        if (self.root_ref & BVH4_LEAF_FLAG) != 0 {
            let Some((child_mask, inside)) =
                classify_single_aabb(frustum_soa, &self.root_bounds, initial_plane_mask)
            else {
                stats.nodes_culled += 1;
                return;
            };
            self.traverse_subtree(
                Bvh4FrontierTask {
                    node_ref: self.root_ref,
                    plane_mask: child_mask,
                    guaranteed_inside: inside,
                },
                frustum_soa,
                view_phases,
                &mut stack,
                stats,
                on_cluster,
            );
            return;
        }

        self.traverse_subtree(
            Bvh4FrontierTask {
                node_ref: self.root_ref,
                plane_mask: initial_plane_mask,
                guaranteed_inside: initial_plane_mask == 0,
            },
            frustum_soa,
            view_phases,
            &mut stack,
            stats,
            on_cluster,
        );
    }
}

/// Encodes a normalized 3D coordinate (`[0.0, 1.0]^3`) into a 30-bit Z-order Morton code
/// (10 bits per axis).
#[inline]
#[must_use]
pub fn morton_3d_10bit(normalized: Vec3) -> u32 {
    let clamped = normalized.clamp(Vec3::ZERO, Vec3::ONE);
    let x = ((clamped.x * 1023.0) as u32).min(1023);
    let y = ((clamped.y * 1023.0) as u32).min(1023);
    let z = ((clamped.z * 1023.0) as u32).min(1023);
    (expand_bits_10(x) << 2) | (expand_bits_10(y) << 1) | expand_bits_10(z)
}

#[inline]
const fn expand_bits_10(mut v: u32) -> u32 {
    v &= 0x0000_03FF;
    v = (v | (v << 16)) & 0x0300_00FF;
    v = (v | (v << 8)) & 0x0300_F00F;
    v = (v | (v << 4)) & 0x030C_30C3;
    v = (v | (v << 2)) & 0x0924_9249;
    v
}

#[inline]
fn classify_single_aabb(
    frustum_soa: &FrustumSoa,
    aabb: &Aabb,
    plane_mask: u8,
) -> Option<(u8, bool)> {
    if !aabb.is_valid() || plane_mask == 0 {
        return Some((0, true));
    }
    let c = aabb.center();
    let e = aabb.half_extents();
    let res = frustum_soa.classify_soa_x4_propagated(
        Vec4::splat(c.x),
        Vec4::splat(c.y),
        Vec4::splat(c.z),
        Vec4::splat(e.x),
        Vec4::splat(e.y),
        Vec4::splat(e.z),
        plane_mask,
    );
    if res.is_outside(0) {
        None
    } else {
        let mask = res.child_plane_masks[0];
        Some((mask, mask == 0))
    }
}

fn compute_centroid_bounds(inputs: &[Bvh4Input], pool: Option<&TaskPool>) -> Aabb {
    if let Some(pool) = pool {
        let chunk_count = (pool.thread_count() * 4).clamp(1, 128);
        let chunk_size = inputs.len().div_ceil(chunk_count);
        let actual_chunks = inputs.len().div_ceil(chunk_size);

        struct SyncAabbSlot(UnsafeCell<Aabb>);
        // SAFETY: Each `chunk_idx` in `0..actual_chunks` is written at most once.
        unsafe impl Sync for SyncAabbSlot {}

        let slots: Vec<SyncAabbSlot> = (0..actual_chunks)
            .map(|_| SyncAabbSlot(UnsafeCell::new(Aabb::EMPTY)))
            .collect();

        pool.parallel_for(actual_chunks, |chunk_idx| {
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(inputs.len());
            let mut local = Aabb::EMPTY;
            for input in &inputs[start..end] {
                local.expand_point(input.aabb.center());
            }
            // SAFETY: Disjoint slot `chunk_idx`.
            unsafe {
                *slots[chunk_idx].0.get() = local;
            }
        });

        let mut total = Aabb::EMPTY;
        for slot in slots {
            total = total.union(&slot.0.into_inner());
        }
        total
    } else {
        let mut total = Aabb::EMPTY;
        for input in inputs {
            total.expand_point(input.aabb.center());
        }
        total
    }
}

fn compute_morton_keys(
    inputs: &[Bvh4Input],
    centroid_min: Vec3,
    inv_extent: Vec3,
    pool: Option<&TaskPool>,
) -> Vec<(u32, u32)> {
    let n = inputs.len();
    let mut keys = vec![(0u32, 0u32); n];

    if let Some(pool) = pool {
        let chunk_count = (pool.thread_count() * 4).clamp(1, 128);
        let chunk_size = n.div_ceil(chunk_count);
        let actual_chunks = n.div_ceil(chunk_size);
        let out_ptr = SyncMutPtr(keys.as_mut_ptr());

        pool.parallel_for(actual_chunks, |chunk_idx| {
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(n);
            // SAFETY: Disjoint subslice `start..end`.
            let out_slice =
                unsafe { std::slice::from_raw_parts_mut(out_ptr.ptr().add(start), end - start) };
            for (local_i, (slot, input)) in
                out_slice.iter_mut().zip(&inputs[start..end]).enumerate()
            {
                let norm = (input.aabb.center() - centroid_min) * inv_extent;
                *slot = (morton_3d_10bit(norm), (start + local_i) as u32);
            }
        });
    } else {
        for (i, (slot, input)) in keys.iter_mut().zip(inputs.iter()).enumerate() {
            let norm = (input.aabb.center() - centroid_min) * inv_extent;
            *slot = (morton_3d_10bit(norm), i as u32);
        }
    }

    keys
}

/// 4-pass 8-bit LSB radix sort on `(morton_code, input_index)` pairs.
fn radix_sort_morton_keys(keys: &mut Vec<(u32, u32)>, pool: Option<&TaskPool>) {
    let n = keys.len();
    if n <= 1 {
        return;
    }

    let mut scratch = vec![(0u32, 0u32); n];

    if let Some(pool) = pool {
        let chunk_count = (pool.thread_count() * 2).clamp(2, 64);
        let chunk_size = n.div_ceil(chunk_count);
        let actual_chunks = n.div_ceil(chunk_size);

        struct SyncHistSlot(UnsafeCell<[u32; 256]>);
        // SAFETY: Each `chunk_idx` writes its own histogram.
        unsafe impl Sync for SyncHistSlot {}

        let histograms: Vec<SyncHistSlot> = (0..actual_chunks)
            .map(|_| SyncHistSlot(UnsafeCell::new([0u32; 256])))
            .collect();
        let offsets: Vec<SyncHistSlot> = (0..actual_chunks)
            .map(|_| SyncHistSlot(UnsafeCell::new([0u32; 256])))
            .collect();

        for pass in 0..4u32 {
            let shift = pass * 8;
            let src: &[(u32, u32)] = keys.as_slice();

            // Pass A: per-chunk 256-bin histogram in parallel.
            pool.parallel_for(actual_chunks, |chunk_idx| {
                let start = chunk_idx * chunk_size;
                let end = (start + chunk_size).min(n);
                let mut hist = [0u32; 256];
                for &(code, _) in &src[start..end] {
                    hist[((code >> shift) & 0xFF) as usize] += 1;
                }
                // SAFETY: Disjoint `chunk_idx`.
                unsafe {
                    *histograms[chunk_idx].0.get() = hist;
                }
            });

            // Pass B: exclusive prefix sum across `(bin, chunk)` to preserve stability.
            let mut running = 0u32;
            for bin in 0..256 {
                for chunk_idx in 0..actual_chunks {
                    // SAFETY: No parallel tasks running right now.
                    let count = unsafe { (*histograms[chunk_idx].0.get())[bin] };
                    unsafe {
                        (*offsets[chunk_idx].0.get())[bin] = running;
                    }
                    running += count;
                }
            }

            // Pass C: parallel scatter into `scratch`.
            let dst_ptr = SyncMutPtr(scratch.as_mut_ptr());
            pool.parallel_for(actual_chunks, |chunk_idx| {
                let start = chunk_idx * chunk_size;
                let end = (start + chunk_size).min(n);
                // SAFETY: Disjoint `chunk_idx`.
                let mut local_off = unsafe { *offsets[chunk_idx].0.get() };
                for &item in &src[start..end] {
                    let bin = ((item.0 >> shift) & 0xFF) as usize;
                    let dst_idx = local_off[bin] as usize;
                    local_off[bin] += 1;
                    // SAFETY: Prefix sums guarantee every `(bin, chunk)` writes to a unique index `< n`.
                    unsafe {
                        *dst_ptr.ptr().add(dst_idx) = item;
                    }
                }
            });

            std::mem::swap(keys, &mut scratch);
        }
    } else {
        for pass in 0..4u32 {
            let shift = pass * 8;
            let mut counts = [0u32; 256];
            for &(code, _) in keys.iter() {
                counts[((code >> shift) & 0xFF) as usize] += 1;
            }
            let mut sum = 0u32;
            for c in &mut counts {
                let v = *c;
                *c = sum;
                sum += v;
            }
            for &item in keys.iter() {
                let bin = ((item.0 >> shift) & 0xFF) as usize;
                let dst = counts[bin] as usize;
                counts[bin] += 1;
                scratch[dst] = item;
            }
            std::mem::swap(keys, &mut scratch);
        }
    }
}

type PackedClusters = (
    Vec<SpatialCluster>,
    Vec<Aabb>,
    Vec<u32>,
    Vec<u32>,
    Vec<SoaAabb4>,
);

fn pack_spatial_clusters(
    inputs: &[Bvh4Input],
    sorted_keys: &[(u32, u32)],
    cluster_count: usize,
    pool: Option<&TaskPool>,
) -> PackedClusters {
    let n = sorted_keys.len();
    let total_soa_blocks = (0..cluster_count)
        .map(|c| {
            let start = c * SPATIAL_CLUSTER_SIZE;
            let count = (start + SPATIAL_CLUSTER_SIZE).min(n) - start;
            count.div_ceil(4)
        })
        .sum();

    let mut clusters = vec![
        SpatialCluster {
            first_item: 0,
            first_soa_block: 0,
            item_count: 0,
            soa_block_count: 0,
            phase_mask: DrawPhaseMask::EMPTY,
        };
        cluster_count
    ];
    let mut cluster_bounds = vec![Aabb::EMPTY; cluster_count];
    let mut cluster_mortons = vec![0u32; cluster_count];
    let mut item_indices = vec![0u32; n];
    let mut leaf_soa_aabbs = vec![SoaAabb4::ZERO; total_soa_blocks];

    // Precompute cluster metadata ranges (O(cluster_count)).
    let mut soa_cursor = 0u32;
    for (c_idx, cluster) in clusters.iter_mut().enumerate() {
        let first_item = c_idx * SPATIAL_CLUSTER_SIZE;
        let count = (first_item + SPATIAL_CLUSTER_SIZE).min(n) - first_item;
        let soa_blocks = count.div_ceil(4);
        cluster.first_item = first_item as u32;
        cluster.first_soa_block = soa_cursor;
        cluster.item_count = count as u16;
        cluster.soa_block_count = soa_blocks as u16;
        // Median item Morton code preserves sorted order across clusters.
        cluster_mortons[c_idx] = sorted_keys[first_item + count / 2].0;
        soa_cursor += soa_blocks as u32;
    }

    if let Some(pool) = pool {
        let c_ptr = SyncMutPtr(clusters.as_mut_ptr());
        let b_ptr = SyncMutPtr(cluster_bounds.as_mut_ptr());
        let i_ptr = SyncMutPtr(item_indices.as_mut_ptr());
        let s_ptr = SyncMutPtr(leaf_soa_aabbs.as_mut_ptr());

        pool.parallel_for(cluster_count, |c_idx| {
            // SAFETY: Disjoint cluster `c_idx` owns disjoint ranges of `item_indices` & `leaf_soa_aabbs`.
            let cluster = unsafe { &mut *c_ptr.ptr().add(c_idx) };
            let first = cluster.first_item as usize;
            let count = cluster.item_count as usize;
            let first_soa = cluster.first_soa_block as usize;
            let soa_count = cluster.soa_block_count as usize;

            let items_out =
                unsafe { std::slice::from_raw_parts_mut(i_ptr.ptr().add(first), count) };
            let soa_out =
                unsafe { std::slice::from_raw_parts_mut(s_ptr.ptr().add(first_soa), soa_count) };

            let (bounds, phase_mask) =
                pack_single_cluster(inputs, &sorted_keys[first..first + count], items_out, soa_out);
            cluster.phase_mask = phase_mask;
            unsafe {
                *b_ptr.ptr().add(c_idx) = bounds;
            }
        });
    } else {
        for (c_idx, cluster) in clusters.iter_mut().enumerate() {
            let first = cluster.first_item as usize;
            let count = cluster.item_count as usize;
            let first_soa = cluster.first_soa_block as usize;
            let soa_count = cluster.soa_block_count as usize;

            let (bounds, phase_mask) = pack_single_cluster(
                inputs,
                &sorted_keys[first..first + count],
                &mut item_indices[first..first + count],
                &mut leaf_soa_aabbs[first_soa..first_soa + soa_count],
            );
            cluster.phase_mask = phase_mask;
            cluster_bounds[c_idx] = bounds;
        }
    }

    (
        clusters,
        cluster_bounds,
        cluster_mortons,
        item_indices,
        leaf_soa_aabbs,
    )
}

fn pack_single_cluster(
    inputs: &[Bvh4Input],
    cluster_keys: &[(u32, u32)],
    items_out: &mut [u32],
    soa_out: &mut [SoaAabb4],
) -> (Aabb, DrawPhaseMask) {
    let mut bounds = Aabb::EMPTY;
    let mut phase_mask = DrawPhaseMask::EMPTY;
    let count = cluster_keys.len();

    for (block_idx, soa_slot) in soa_out.iter_mut().enumerate() {
        let base = block_idx * 4;
        let mut aabbs = [Aabb::EMPTY; 4];
        for (lane, aabb_slot) in aabbs.iter_mut().enumerate() {
            let idx = base + lane;
            if idx < count {
                let input = &inputs[cluster_keys[idx].1 as usize];
                items_out[idx] = input.item_index;
                *aabb_slot = input.aabb;
                bounds = bounds.union(&input.aabb);
                phase_mask = phase_mask.union(input.phase_mask);
            }
        }
        *soa_slot = SoaAabb4::from_aabbs(&aabbs);
    }

    (bounds, phase_mask)
}

fn refit_single_cluster<F>(items: &[u32], soa_out: &mut [SoaAabb4], item_aabb: &F) -> Aabb
where
    F: Fn(u32) -> Aabb,
{
    let mut bounds = Aabb::EMPTY;
    let count = items.len();
    for (block_idx, soa_slot) in soa_out.iter_mut().enumerate() {
        let base = block_idx * 4;
        let mut aabbs = [Aabb::EMPTY; 4];
        for (lane, aabb_slot) in aabbs.iter_mut().enumerate() {
            let idx = base + lane;
            if idx < count {
                let aabb = item_aabb(items[idx]);
                *aabb_slot = aabb;
                bounds = bounds.union(&aabb);
            }
        }
        *soa_slot = SoaAabb4::from_aabbs(&aabbs);
    }
    bounds
}

/// Intermediate binary LBVH produced by Karras (2012) before 4-way collapse.
struct BinaryLbvh {
    left: Vec<u32>,
    right: Vec<u32>,
    bounds: Vec<Aabb>,
    phases: Vec<DrawPhaseMask>,
}

fn build_binary_lbvh(
    cluster_mortons: &[u32],
    cluster_bounds: &[Aabb],
    clusters: &[SpatialCluster],
    pool: Option<&TaskPool>,
) -> BinaryLbvh {
    let n = cluster_mortons.len();
    debug_assert!(n >= 2);
    let internal_count = n - 1;

    let mut left = vec![0u32; internal_count];
    let mut right = vec![0u32; internal_count];
    let mut internal_parents = vec![u32::MAX; internal_count];
    let mut leaf_parents = vec![u32::MAX; n];

    let karras_node = |i: usize| -> (u32, u32) {
        let delta = |a: i32, b: i32| -> i32 {
            if b < 0 || (b as usize) >= n {
                return -1;
            }
            let ka = (u64::from(cluster_mortons[a as usize]) << 32) | (a as u64);
            let kb = (u64::from(cluster_mortons[b as usize]) << 32) | (b as u64);
            (ka ^ kb).leading_zeros() as i32
        };

        let ii = i as i32;
        let d = if delta(ii, ii + 1) - delta(ii, ii - 1) >= 0 {
            1
        } else {
            -1
        };
        let delta_min = delta(ii, ii - d);
        let mut l_max = 2i32;
        while delta(ii, ii + l_max * d) > delta_min {
            l_max *= 2;
        }
        let mut l = 0i32;
        let mut t = l_max / 2;
        while t >= 1 {
            if delta(ii, ii + (l + t) * d) > delta_min {
                l += t;
            }
            t /= 2;
        }
        let j = ii + l * d;
        let delta_node = delta(ii, j);

        let mut s = 0i32;
        let mut step = l;
        loop {
            step = (step + 1) >> 1;
            if delta(ii, ii + (s + step) * d) > delta_node {
                s += step;
            }
            if step <= 1 {
                break;
            }
        }
        let gamma = ii + s * d + d.min(0);

        let left_child = if ii.min(j) == gamma {
            BVH4_LEAF_FLAG | (gamma as u32)
        } else {
            gamma as u32
        };
        let right_child = if ii.max(j) == gamma + 1 {
            BVH4_LEAF_FLAG | ((gamma + 1) as u32)
        } else {
            (gamma + 1) as u32
        };
        (left_child, right_child)
    };

    if let Some(pool) = pool {
        let l_ptr = SyncMutPtr(left.as_mut_ptr());
        let r_ptr = SyncMutPtr(right.as_mut_ptr());
        let ip_ptr = SyncMutPtr(internal_parents.as_mut_ptr());
        let lp_ptr = SyncMutPtr(leaf_parents.as_mut_ptr());

        pool.parallel_for(internal_count, |i| {
            let (lc, rc) = karras_node(i);
            // SAFETY: Disjoint index `i`, and in a tree every child has exactly one parent.
            unsafe {
                *l_ptr.ptr().add(i) = lc;
                *r_ptr.ptr().add(i) = rc;
                if (lc & BVH4_LEAF_FLAG) != 0 {
                    *lp_ptr.ptr().add((lc & !BVH4_LEAF_FLAG) as usize) = i as u32;
                } else {
                    *ip_ptr.ptr().add(lc as usize) = i as u32;
                }
                if (rc & BVH4_LEAF_FLAG) != 0 {
                    *lp_ptr.ptr().add((rc & !BVH4_LEAF_FLAG) as usize) = i as u32;
                } else {
                    *ip_ptr.ptr().add(rc as usize) = i as u32;
                }
            }
        });
    } else {
        for i in 0..internal_count {
            let (lc, rc) = karras_node(i);
            left[i] = lc;
            right[i] = rc;
            if (lc & BVH4_LEAF_FLAG) != 0 {
                leaf_parents[(lc & !BVH4_LEAF_FLAG) as usize] = i as u32;
            } else {
                internal_parents[lc as usize] = i as u32;
            }
            if (rc & BVH4_LEAF_FLAG) != 0 {
                leaf_parents[(rc & !BVH4_LEAF_FLAG) as usize] = i as u32;
            } else {
                internal_parents[rc as usize] = i as u32;
            }
        }
    }

    // Bottom-up bounds + phase_mask propagation using atomic arrival counters.
    let mut bounds = vec![Aabb::EMPTY; internal_count];
    let mut phases = vec![DrawPhaseMask::EMPTY; internal_count];

    if let Some(pool) = pool {
        let visited: Vec<AtomicU32> = (0..internal_count).map(|_| AtomicU32::new(0)).collect();
        let b_ptr = SyncMutPtr(bounds.as_mut_ptr());
        let p_ptr = SyncMutPtr(phases.as_mut_ptr());
        let left_ref = &left;
        let right_ref = &right;
        let ip_ref = &internal_parents;
        let lp_ref = &leaf_parents;

        pool.parallel_for(n, |leaf_idx| {
            let mut curr = lp_ref[leaf_idx];
            while curr != u32::MAX {
                let idx = curr as usize;
                // First child to arrive releases its child writes and stops; second acquires and
                // computes this internal node's union.
                if visited[idx].fetch_add(1, Ordering::AcqRel) == 0 {
                    break;
                }
                let lc = left_ref[idx];
                let rc = right_ref[idx];
                // SAFETY: Both children are finalized before the second arrival proceeds.
                let (lb, lp) = if (lc & BVH4_LEAF_FLAG) != 0 {
                    let c = (lc & !BVH4_LEAF_FLAG) as usize;
                    (cluster_bounds[c], clusters[c].phase_mask)
                } else {
                    unsafe { (*b_ptr.ptr().add(lc as usize), *p_ptr.ptr().add(lc as usize)) }
                };
                let (rb, rp) = if (rc & BVH4_LEAF_FLAG) != 0 {
                    let c = (rc & !BVH4_LEAF_FLAG) as usize;
                    (cluster_bounds[c], clusters[c].phase_mask)
                } else {
                    unsafe { (*b_ptr.ptr().add(rc as usize), *p_ptr.ptr().add(rc as usize)) }
                };
                unsafe {
                    *b_ptr.ptr().add(idx) = lb.union(&rb);
                    *p_ptr.ptr().add(idx) = lp.union(rp);
                }
                curr = ip_ref[idx];
            }
        });
    } else {
        let mut visited = vec![0u8; internal_count];
        for &parent in &leaf_parents {
            let mut curr = parent;
            while curr != u32::MAX {
                let idx = curr as usize;
                if visited[idx] == 0 {
                    visited[idx] = 1;
                    break;
                }
                let lc = left[idx];
                let rc = right[idx];
                let (lb, lp) = if (lc & BVH4_LEAF_FLAG) != 0 {
                    let c = (lc & !BVH4_LEAF_FLAG) as usize;
                    (cluster_bounds[c], clusters[c].phase_mask)
                } else {
                    (bounds[lc as usize], phases[lc as usize])
                };
                let (rb, rp) = if (rc & BVH4_LEAF_FLAG) != 0 {
                    let c = (rc & !BVH4_LEAF_FLAG) as usize;
                    (cluster_bounds[c], clusters[c].phase_mask)
                } else {
                    (bounds[rc as usize], phases[rc as usize])
                };
                bounds[idx] = lb.union(&rb);
                phases[idx] = lp.union(rp);
                curr = internal_parents[idx];
            }
        }
    }

    BinaryLbvh {
        left,
        right,
        bounds,
        phases,
    }
}

/// Collapses a binary LBVH top-down into breadth-first 4-wide [`Bvh4Node`]s, always expanding
/// the internal child with the largest AABB surface area first.
fn collapse_binary_to_bvh4(
    bin: &BinaryLbvh,
    cluster_bounds: &[Aabb],
    clusters: &[SpatialCluster],
) -> Vec<Bvh4Node> {
    let est_nodes = (clusters.len() / 3).max(1);
    let mut nodes = Vec::with_capacity(est_nodes);
    nodes.push(Bvh4Node::EMPTY);

    let mut queue: VecDeque<(usize, usize)> = VecDeque::with_capacity(est_nodes);
    queue.push_back((0, 0));

    while let Some((bvh4_idx, bin_idx)) = queue.pop_front() {
        let mut slots = [bin.left[bin_idx], bin.right[bin_idx], 0, 0];
        let mut len = 2usize;

        while len < 4 {
            // Pick the internal child in `slots[..len]` with the largest AABB surface area.
            let mut best_slot = None;
            let mut best_sa = -1.0_f32;
            for (slot_i, &child) in slots.iter().enumerate().take(len) {
                if (child & BVH4_LEAF_FLAG) == 0 {
                    let sa = bin.bounds[child as usize].surface_area();
                    if sa > best_sa {
                        best_sa = sa;
                        best_slot = Some(slot_i);
                    }
                }
            }
            let Some(expand_i) = best_slot else {
                break;
            };
            let expand_bin = slots[expand_i] as usize;
            slots[expand_i] = bin.left[expand_bin];
            slots[len] = bin.right[expand_bin];
            len += 1;
        }

        let mut node = Bvh4Node::EMPTY;
        for (lane, &child) in slots.iter().enumerate().take(len) {
            if (child & BVH4_LEAF_FLAG) != 0 {
                let c = (child & !BVH4_LEAF_FLAG) as usize;
                node.set_child(lane, child, &cluster_bounds[c], clusters[c].phase_mask);
            } else {
                let b = child as usize;
                let child_bvh4_idx = nodes.len();
                nodes.push(Bvh4Node::EMPTY);
                queue.push_back((child_bvh4_idx, b));
                node.set_child(lane, child_bvh4_idx as u32, &bin.bounds[b], bin.phases[b]);
            }
        }
        nodes[bvh4_idx] = node;
    }

    nodes
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use glam::Mat4;

    use super::*;
    use crate::mesh::frustum::Frustum;

    fn test_perspective_frustum() -> (Frustum, FrustumSoa) {
        let view = Mat4::look_to_rh(Vec3::new(0.0, 0.0, 10.0), Vec3::NEG_Z, Vec3::Y);
        let mut proj = Mat4::perspective_rh(60.0_f32.to_radians(), 16.0 / 9.0, 0.5, 40.0);
        proj.y_axis.y = -proj.y_axis.y;
        let frustum = Frustum::from_view_projection(proj * view);
        let soa = FrustumSoa::from_frustum(&frustum);
        (frustum, soa)
    }

    fn make_grid_inputs(side: usize, spacing: f32) -> Vec<Bvh4Input> {
        let mut inputs = Vec::with_capacity(side * side * side);
        let half = (side as f32 - 1.0) * 0.5;
        let mut idx = 0u32;
        for ix in 0..side {
            for iy in 0..side {
                for iz in 0..side {
                    let pos = Vec3::new(
                        (ix as f32 - half) * spacing,
                        (iy as f32 - half) * spacing,
                        (iz as f32 - half) * spacing,
                    );
                    let phase_mask = if idx.is_multiple_of(3) {
                        DrawPhaseMask::OPAQUE | DrawPhaseMask::SHADOW
                    } else if idx % 3 == 1 {
                        DrawPhaseMask::OPAQUE
                    } else {
                        DrawPhaseMask::TRANSPARENT
                    };
                    inputs.push(Bvh4Input {
                        aabb: Aabb::from_center_extents(pos, Vec3::splat(0.5)),
                        phase_mask,
                        item_index: idx,
                    });
                    idx += 1;
                }
            }
        }
        inputs
    }

    fn collect_visible_via_bvh(
        bvh: &ClusteredBvh4,
        inputs: &[Bvh4Input],
        frustum_soa: &FrustumSoa,
        plane_mask: u8,
        view_phases: DrawPhaseMask,
    ) -> (HashSet<u32>, Bvh4TraversalStats) {
        let mut visible = HashSet::new();
        let mut stats = Bvh4TraversalStats::default();

        bvh.traverse_frustum(
            frustum_soa,
            plane_mask,
            view_phases,
            &mut stats,
            |cluster_idx, active_mask, guaranteed_inside| {
                let items = bvh.cluster_items(cluster_idx as usize);
                if guaranteed_inside {
                    for &item_idx in items {
                        if inputs[item_idx as usize].phase_mask.intersects(view_phases) {
                            visible.insert(item_idx);
                        }
                    }
                } else {
                    let soa_blocks = bvh.cluster_soa_aabbs(cluster_idx as usize);
                    for (block_idx, soa) in soa_blocks.iter().enumerate() {
                        let base = block_idx * 4;
                        let count = (items.len() - base).min(4);
                        let res = frustum_soa.classify_soa_x4_propagated(
                            soa.cx,
                            soa.cy,
                            soa.cz,
                            soa.ex,
                            soa.ey,
                            soa.ez,
                            active_mask,
                        );
                        for lane in 0..count {
                            if !res.is_outside(lane) {
                                let item_idx = items[base + lane];
                                if inputs[item_idx as usize].phase_mask.intersects(view_phases) {
                                    visible.insert(item_idx);
                                }
                            }
                        }
                    }
                }
            },
        );

        (visible, stats)
    }

    fn collect_visible_brute_force(
        inputs: &[Bvh4Input],
        frustum: &Frustum,
        plane_mask: u8,
        view_phases: DrawPhaseMask,
    ) -> HashSet<u32> {
        inputs
            .iter()
            .filter(|i| {
                i.phase_mask.intersects(view_phases)
                    && frustum.intersects_aabb_masked(&i.aabb, plane_mask)
            })
            .map(|i| i.item_index)
            .collect()
    }

    #[test]
    fn layout_guarantees_and_morton_ordering() {
        assert_eq!(std::mem::size_of::<Bvh4Node>(), 128);
        assert_eq!(std::mem::align_of::<Bvh4Node>(), 64);
        assert_eq!(std::mem::size_of::<SoaAabb4>(), 96);
        assert_eq!(std::mem::align_of::<SoaAabb4>(), 16);

        assert_eq!(morton_3d_10bit(Vec3::ZERO), 0);
        assert_eq!(morton_3d_10bit(Vec3::ONE), (1 << 30) - 1);
        assert!(morton_3d_10bit(Vec3::new(0.1, 0.1, 0.1)) < morton_3d_10bit(Vec3::new(0.9, 0.9, 0.9)));
    }

    #[test]
    fn propagated_plane_masks_match_scalar_frustum_classification() {
        let (frustum, soa) = test_perspective_frustum();
        let boxes = [
            Aabb::from_center_extents(Vec3::new(0.0, 0.0, -5.0), Vec3::splat(0.5)), // Inside
            Aabb::from_center_extents(Vec3::new(0.0, 0.0, -30.2), Vec3::splat(0.5)), // Straddling Far
            Aabb::from_center_extents(Vec3::new(0.0, 0.0, 20.0), Vec3::splat(0.5)), // Outside Near
            Aabb::from_center_extents(Vec3::new(-40.0, 0.0, -5.0), Vec3::splat(0.5)), // Outside Left
        ];
        let packed = SoaAabb4::from_aabbs(&boxes);
        let res = soa.classify_soa_x4_propagated(
            packed.cx,
            packed.cy,
            packed.cz,
            packed.ex,
            packed.ey,
            packed.ez,
            Frustum::ALL_PLANES,
        );

        for (lane, aabb) in boxes.iter().enumerate() {
            assert_eq!(res.classification(lane), frustum.classify_aabb(aabb));
        }
        assert!(res.is_inside(0));
        assert_eq!(res.child_plane_masks[0], 0);
        assert!(res.is_intersecting(1));
        assert_eq!(res.child_plane_masks[1], Frustum::PLANE_FAR);
        assert!(res.is_outside(2));
        assert!(res.is_outside(3));
    }

    #[test]
    fn edge_cases_empty_single_small_and_degenerate_coincident_points() {
        let (frustum, soa) = test_perspective_frustum();

        // Empty
        let empty = ClusteredBvh4::build(&[], None);
        assert!(empty.is_empty());
        assert_eq!(empty.item_count(), 0);
        let mut stats = Bvh4TraversalStats::default();
        empty.traverse_frustum(&soa, Frustum::ALL_PLANES, DrawPhaseMask::OPAQUE, &mut stats, |_, _, _| {
            panic!("empty BVH must not visit clusters");
        });

        // Single item
        let one = vec![Bvh4Input {
            aabb: Aabb::from_center_extents(Vec3::new(0.0, 0.0, -5.0), Vec3::splat(0.5)),
            phase_mask: DrawPhaseMask::OPAQUE,
            item_index: 42,
        }];
        let bvh_one = ClusteredBvh4::build(&one, None);
        assert_eq!(bvh_one.cluster_count(), 1);
        assert_eq!(bvh_one.node_count(), 0);
        let mut seen = Vec::new();
        bvh_one.traverse_frustum(&soa, Frustum::ALL_PLANES, DrawPhaseMask::OPAQUE, &mut stats, |c, _, inside| {
            assert!(inside);
            seen.extend_from_slice(bvh_one.cluster_items(c as usize));
        });
        assert_eq!(seen, vec![42]);

        // 200 coincident points at the exact same position (all Morton codes == 0)
        let coincident: Vec<Bvh4Input> = (0..200)
            .map(|i| Bvh4Input {
                aabb: Aabb::from_center_extents(Vec3::new(0.0, 0.0, -5.0), Vec3::splat(0.25)),
                phase_mask: DrawPhaseMask::OPAQUE,
                item_index: i,
            })
            .collect();
        let bvh_deg = ClusteredBvh4::build(&coincident, None);
        assert_eq!(bvh_deg.item_count(), 200);
        assert_eq!(bvh_deg.cluster_count(), 200usize.div_ceil(SPATIAL_CLUSTER_SIZE));
        let (vis, _) = collect_visible_via_bvh(
            &bvh_deg,
            &coincident,
            &soa,
            Frustum::ALL_PLANES,
            DrawPhaseMask::OPAQUE,
        );
        let expected =
            collect_visible_brute_force(&coincident, &frustum, Frustum::ALL_PLANES, DrawPhaseMask::OPAQUE);
        assert_eq!(vis, expected);
        assert_eq!(vis.len(), 200);
    }

    #[test]
    fn parallel_build_matches_brute_force_across_phases_and_frontier_split() {
        let pool = TaskPool::with_threads(4);
        // 20^3 = 8,000 objects -> exercises parallel radix sort, parallel cluster pack, parallel LBVH.
        let inputs = make_grid_inputs(20, 4.0);
        let bvh = ClusteredBvh4::build(&inputs, Some(&pool));

        assert_eq!(bvh.item_count(), inputs.len());
        assert_eq!(
            bvh.cluster_count(),
            inputs.len().div_ceil(SPATIAL_CLUSTER_SIZE)
        );
        assert!(bvh.node_count() > 0);

        let (frustum, soa) = test_perspective_frustum();

        for view_phases in [
            DrawPhaseMask::OPAQUE,
            DrawPhaseMask::SHADOW,
            DrawPhaseMask::TRANSPARENT,
            DrawPhaseMask::OPAQUE | DrawPhaseMask::TRANSPARENT,
        ] {
            let expected =
                collect_visible_brute_force(&inputs, &frustum, Frustum::ALL_PLANES, view_phases);
            let (actual, stats) =
                collect_visible_via_bvh(&bvh, &inputs, &soa, Frustum::ALL_PLANES, view_phases);
            assert_eq!(actual, expected, "mismatch for view_phases={view_phases:?}");
            assert!(stats.nodes_culled > 0, "expected hierarchical culling");

            // Verify frontier split + parallel subtree traversal produces identical set.
            let mut frontier = Vec::new();
            let mut f_stats = Bvh4TraversalStats::default();
            bvh.collect_frontier(&soa, Frustum::ALL_PLANES, view_phases, 16, &mut frontier, &mut f_stats);

            let mut frontier_vis = HashSet::new();
            let mut stack = Vec::new();
            for task in frontier {
                bvh.traverse_subtree(
                    task,
                    &soa,
                    view_phases,
                    &mut stack,
                    &mut f_stats,
                    |cluster_idx, active_mask, guaranteed_inside| {
                        let items = bvh.cluster_items(cluster_idx as usize);
                        if guaranteed_inside {
                            for &item_idx in items {
                                if inputs[item_idx as usize].phase_mask.intersects(view_phases) {
                                    frontier_vis.insert(item_idx);
                                }
                            }
                        } else {
                            let soa_blocks = bvh.cluster_soa_aabbs(cluster_idx as usize);
                            for (block_idx, soa_block) in soa_blocks.iter().enumerate() {
                                let base = block_idx * 4;
                                let count = (items.len() - base).min(4);
                                let res = soa.classify_soa_x4_propagated(
                                    soa_block.cx,
                                    soa_block.cy,
                                    soa_block.cz,
                                    soa_block.ex,
                                    soa_block.ey,
                                    soa_block.ez,
                                    active_mask,
                                );
                                for lane in 0..count {
                                    if !res.is_outside(lane) {
                                        let item_idx = items[base + lane];
                                        if inputs[item_idx as usize].phase_mask.intersects(view_phases) {
                                            frontier_vis.insert(item_idx);
                                        }
                                    }
                                }
                            }
                        }
                    },
                );
            }
            assert_eq!(frontier_vis, expected);
        }
    }

    #[test]
    fn refit_updates_bounds_and_preserves_exact_culling_equivalence() {
        let pool = TaskPool::with_threads(2);
        let mut inputs = make_grid_inputs(10, 4.0); // 1,000 objects
        let mut bvh = ClusteredBvh4::build(&inputs, Some(&pool));
        assert!((bvh.surface_area_degradation_ratio() - 1.0).abs() < 1e-4);

        // Move half the objects far away and shift the other half into the frustum.
        for (i, item) in inputs.iter_mut().enumerate() {
            let offset = if i % 2 == 0 {
                Vec3::new(0.0, 0.0, -15.0)
            } else {
                Vec3::new(500.0, 0.0, 0.0)
            };
            item.aabb = Aabb::from_center_extents(item.aabb.center() + offset, Vec3::splat(0.75));
        }

        bvh.refit(Some(&pool), |item_idx| inputs[item_idx as usize].aabb);
        assert!(bvh.surface_area_degradation_ratio() > 1.0);

        let (frustum, soa) = test_perspective_frustum();
        let expected = collect_visible_brute_force(
            &inputs,
            &frustum,
            Frustum::ALL_PLANES,
            DrawPhaseMask::OPAQUE,
        );
        let (actual, _) = collect_visible_via_bvh(
            &bvh,
            &inputs,
            &soa,
            Frustum::ALL_PLANES,
            DrawPhaseMask::OPAQUE,
        );
        assert_eq!(actual, expected);
    }

    #[test]
    fn without_near_plane_mask_works_in_hierarchical_traversal() {
        let view = Mat4::look_to_rh(Vec3::new(0.0, 0.0, 10.0), Vec3::NEG_Z, Vec3::Y);
        let proj = Mat4::orthographic_rh(-10.0, 10.0, -10.0, 10.0, 1.0, 20.0);
        let frustum = Frustum::from_view_projection(proj * view);
        let soa = FrustumSoa::from_frustum(&frustum);

        let inputs = make_grid_inputs(12, 3.0);
        let bvh = ClusteredBvh4::build(&inputs, None);

        let expected = collect_visible_brute_force(
            &inputs,
            &frustum,
            Frustum::WITHOUT_NEAR,
            DrawPhaseMask::SHADOW,
        );
        let (actual, _) = collect_visible_via_bvh(
            &bvh,
            &inputs,
            &soa,
            Frustum::WITHOUT_NEAR,
            DrawPhaseMask::SHADOW,
        );
        assert_eq!(actual, expected);
        assert!(!actual.is_empty());

        // Sanity-check that WITHOUT_NEAR actually kept casters behind near plane (z > 9)
        // that ALL_PLANES would have culled.
        let expected_all = collect_visible_brute_force(
            &inputs,
            &frustum,
            Frustum::ALL_PLANES,
            DrawPhaseMask::SHADOW,
        );
        assert!(actual.len() > expected_all.len());
    }
}
