//! 2D Tilemap collider with connected-region boundary edge extraction and internal-edge elimination.
//!
//! Instead of colliding against individual tile boxes (which causes snagging on flat floors
//! and walls), `TilemapGridCollider2d` extracts only exterior boundary edges of connected solid
//! regions and merges contiguous collinear edges into maximal segments indexed by a local BVH.

use glam::Vec2;
use serde::{Deserialize, Serialize};

use crate::broadphase::StaticBvh;
use crate::contact::{ClosestPoint2d, Contact2d, ContactManifold2d, PenetrationStatus, SweepStatus};
use crate::dim2::narrowphase::analytic::{
    LocalRayHit2d, closest_point_on_segment_2d, raycast_shape_2d,
};
use crate::dim2::narrowphase::manifold::penetration_2d;
use crate::dim2::narrowphase::sweep::{LocalSweepHit2d, sweep_2d};
use crate::dim2::pose::{Aabb2d, Pose2d, Ray2d};
use crate::dim2::shape::{Segment2d, Shape2d};
use crate::handle::{ColliderHandle, FeatureId};

/// Merged exterior boundary segment of a solid tile region.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundaryEdge2d {
    pub a: Vec2,
    pub b: Vec2,
    /// Unit outward normal pointing away from the solid tiles into empty space.
    pub normal: Vec2,
}

/// Immutable, shareable 2D tilemap collision shape with merged boundary edges and a local BVH.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TilemapGridCollider2d {
    width: u32,
    height: u32,
    tile_size: Vec2,
    origin: Vec2,
    solids: Vec<bool>,
    edges: Vec<BoundaryEdge2d>,
    local_aabb: Aabb2d,
    #[serde(skip)]
    edge_bvh: StaticBvh<Aabb2d>,
}

impl PartialEq for TilemapGridCollider2d {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.tile_size == other.tile_size
            && self.origin == other.origin
            && self.solids == other.solids
    }
}

impl TilemapGridCollider2d {
    /// Builds a tilemap collider from a row-major `width * height` solid mask.
    ///
    /// Cell `(x, y)` spans `[origin.x + x * tile_size.x, origin.x + (x+1) * tile_size.x]`
    /// and `[origin.y + y * tile_size.y, origin.y + (y+1) * tile_size.y]`.
    #[must_use]
    pub fn from_solid_grid(
        width: u32,
        height: u32,
        tile_size: Vec2,
        origin: Vec2,
        solids: Vec<bool>,
    ) -> Self {
        assert_eq!(
            solids.len(),
            (width as usize) * (height as usize),
            "solids length must equal width * height"
        );
        let ts = tile_size.abs().max(Vec2::splat(1e-5));
        let edges = extract_merged_boundary_edges(width, height, ts, origin, &solids);
        let (local_aabb, edge_bvh) = build_edge_bvh(origin, &edges);

        Self {
            width,
            height,
            tile_size: ts,
            origin,
            solids,
            edges,
            local_aabb,
            edge_bvh,
        }
    }

    #[inline]
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    #[inline]
    #[must_use]
    pub fn tile_size(&self) -> Vec2 {
        self.tile_size
    }

    #[inline]
    #[must_use]
    pub fn origin(&self) -> Vec2 {
        self.origin
    }

    /// Returns the merged exterior boundary edges (zero internal seams).
    #[inline]
    #[must_use]
    pub fn boundary_edges(&self) -> &[BoundaryEdge2d] {
        &self.edges
    }

    #[inline]
    #[must_use]
    pub fn local_aabb(&self) -> Aabb2d {
        self.local_aabb
    }

    /// Computes a world-space AABB for this tilemap at `pose`.
    #[must_use]
    pub fn world_aabb(&self, pose: Pose2d) -> Aabb2d {
        if self.edges.is_empty() {
            return Aabb2d::from_center_half_extents(pose.translation, Vec2::ZERO);
        }
        if pose.rotation == 0.0 {
            Aabb2d {
                min: self.local_aabb.min + pose.translation,
                max: self.local_aabb.max + pose.translation,
            }
        } else {
            let c = [
                Vec2::new(self.local_aabb.min.x, self.local_aabb.min.y),
                Vec2::new(self.local_aabb.max.x, self.local_aabb.min.y),
                Vec2::new(self.local_aabb.max.x, self.local_aabb.max.y),
                Vec2::new(self.local_aabb.min.x, self.local_aabb.max.y),
            ];
            let mut min = Vec2::splat(f32::INFINITY);
            let mut max = Vec2::splat(f32::NEG_INFINITY);
            for p in c {
                let w = pose.transform_point(p);
                min = min.min(w);
                max = max.max(w);
            }
            Aabb2d { min, max }
        }
    }

    /// O(1) solid tile lookup in local space.
    #[inline]
    #[must_use]
    pub fn is_solid_cell(&self, x: i32, y: i32) -> bool {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return false;
        }
        self.solids[(y as usize) * (self.width as usize) + (x as usize)]
    }

    /// Returns `true` if `world_point` lies inside a solid tile.
    #[inline]
    #[must_use]
    pub fn contains_point(&self, pose: Pose2d, world_point: Vec2) -> bool {
        let local = pose.inverse_transform_point(world_point) - self.origin;
        if local.x < 0.0 || local.y < 0.0 {
            return false;
        }
        let cx = (local.x / self.tile_size.x).floor() as i32;
        let cy = (local.y / self.tile_size.y).floor() as i32;
        self.is_solid_cell(cx, cy)
    }

    /// Closest point on the tilemap boundary to `world_point`.
    #[must_use]
    pub fn closest_point(&self, pose: Pose2d, world_point: Vec2) -> Option<ClosestPoint2d> {
        if self.edges.is_empty() {
            return None;
        }
        if self.contains_point(pose, world_point) {
            return Some(ClosestPoint2d {
                point: world_point,
                distance: 0.0,
                is_inside: true,
                feature: FeatureId::Face(0),
            });
        }
        let local_p = pose.inverse_transform_point(world_point);
        let mut best_dist_sq = f32::INFINITY;
        let mut best_pt = Vec2::ZERO;
        let mut best_edge = 0u32;

        for (i, edge) in self.edges.iter().enumerate() {
            let (cp, _) = closest_point_on_segment_2d(local_p, edge.a, edge.b);
            let d_sq = (local_p - cp).length_squared();
            if d_sq < best_dist_sq {
                best_dist_sq = d_sq;
                best_pt = cp;
                best_edge = i as u32;
            }
        }
        Some(ClosestPoint2d {
            point: pose.transform_point(best_pt),
            distance: best_dist_sq.sqrt(),
            is_inside: false,
            feature: FeatureId::Edge(best_edge),
        })
    }

    /// BVH-accelerated raycast against the tilemap's merged boundary edges.
    #[must_use]
    pub fn raycast(&self, pose: Pose2d, ray: Ray2d, max_dist: f32) -> Option<LocalRayHit2d> {
        if self.edges.is_empty() || max_dist < 0.0 || !max_dist.is_finite() {
            return None;
        }
        if self.contains_point(pose, ray.origin) {
            return Some(LocalRayHit2d {
                distance: 0.0,
                point: ray.origin,
                normal: -ray.dir(),
                feature: FeatureId::Face(0),
            });
        }

        let local_ray = Ray2d::new_unchecked(
            pose.inverse_transform_point(ray.origin),
            pose.inverse_rotate_vec(ray.dir()),
        );
        let mut best: Option<LocalRayHit2d> = None;

        self.edge_bvh.query_ray(local_ray, max_dist, |handle, _t| {
            let edge_idx = handle.index as usize;
            let edge = self.edges[edge_idx];
            // Only hit exterior-facing edges (ray approaching against outward normal).
            if local_ray.dir().dot(edge.normal) > 1e-6 {
                return best.map_or(max_dist, |b| b.distance);
            }
            let limit = best.map_or(max_dist, |b| b.distance);
            let seg = Shape2d::Segment(Segment2d {
                a: edge.a,
                b: edge.b,
            });
            if let Some(hit) = raycast_shape_2d(&seg, Pose2d::IDENTITY, local_ray, limit) {
                best = Some(LocalRayHit2d {
                    distance: hit.distance,
                    point: pose.transform_point(hit.point),
                    normal: pose.rotate_vec(edge.normal),
                    feature: FeatureId::Edge(edge_idx as u32),
                });
            }
            best.map_or(max_dist, |b| b.distance)
        });

        best
    }

    /// Penetration/manifold query for `other` at `other_pose` against this tilemap at `tilemap_pose`.
    /// Normal always points from the tilemap (B) toward `other` (A) along exterior normals.
    #[must_use]
    pub fn penetration(
        &self,
        other: &Shape2d,
        other_pose: Pose2d,
        tilemap_pose: Pose2d,
    ) -> PenetrationStatus<ContactManifold2d> {
        if self.edges.is_empty() {
            return PenetrationStatus::Separated;
        }
        let inv_tm = tilemap_pose.inverse();
        let rel_pose = inv_tm.compose(other_pose);
        let query_aabb = other.world_aabb(rel_pose);

        let mut manifold = ContactManifold2d::new();
        self.edge_bvh.query_aabb(query_aabb, |handle| {
            let edge_idx = handle.index as usize;
            let edge = self.edges[edge_idx];
            let seg = Shape2d::Segment(Segment2d {
                a: edge.a,
                b: edge.b,
            });
            if let PenetrationStatus::Penetrating(m) =
                penetration_2d(other, rel_pose, &seg, Pose2d::IDENTITY)
            {
                for &c in m.as_slice() {
                    // Enforce outward normal direction so contacts never pull into solid tiles.
                    let local_n = if c.normal.dot(edge.normal) < 0.0 {
                        edge.normal
                    } else {
                        c.normal
                    };
                    manifold.push(Contact2d {
                        point: tilemap_pose.transform_point(c.point),
                        normal: tilemap_pose.rotate_vec(local_n),
                        penetration_depth: c.penetration_depth,
                        feature_a: c.feature_a,
                        feature_b: FeatureId::Edge(edge_idx as u32),
                    });
                }
            }
        });

        if manifold.is_empty() {
            PenetrationStatus::Separated
        } else {
            manifold.sort_deterministic();
            PenetrationStatus::Penetrating(manifold)
        }
    }

    /// Sweeps `other` from `other_pose` by `delta` against this tilemap at `tilemap_pose`.
    #[must_use]
    pub fn sweep(
        &self,
        other: &Shape2d,
        other_pose: Pose2d,
        delta: Vec2,
        tilemap_pose: Pose2d,
    ) -> LocalSweepHit2d {
        if self.edges.is_empty() {
            return LocalSweepHit2d::miss();
        }
        if !delta.is_finite() {
            return LocalSweepHit2d::failed();
        }

        // Initial overlap check.
        if let PenetrationStatus::Penetrating(m) = self.penetration(other, other_pose, tilemap_pose)
        {
            let c = m.deepest().copied().unwrap_or_default();
            return LocalSweepHit2d {
                status: SweepStatus::InitialOverlap,
                toi: 0.0,
                point: c.point,
                normal: c.normal,
                feature: c.feature_b,
            };
        }

        let inv_tm = tilemap_pose.inverse();
        let rel_pose = inv_tm.compose(other_pose);
        let rel_delta = tilemap_pose.inverse_rotate_vec(delta);
        let start_aabb = other.world_aabb(rel_pose);
        let end_aabb = other.world_aabb(Pose2d::new(rel_pose.translation + rel_delta, rel_pose.rotation));
        let swept_aabb = start_aabb.union(end_aabb);

        let mut best: Option<LocalSweepHit2d> = None;

        self.edge_bvh.query_aabb(swept_aabb, |handle| {
            let edge_idx = handle.index as usize;
            let edge = self.edges[edge_idx];
            // Skip back-facing boundary edges when moving away from their outward normal.
            if rel_delta.dot(edge.normal) > 1e-6 {
                return;
            }
            let seg = Shape2d::Segment(Segment2d {
                a: edge.a,
                b: edge.b,
            });
            let hit = sweep_2d(other, rel_pose, rel_delta, &seg, Pose2d::IDENTITY);
            if matches!(hit.status, SweepStatus::Hit | SweepStatus::InitialOverlap) {
                let local_n = if hit.normal.dot(edge.normal) < 0.0 {
                    edge.normal
                } else {
                    hit.normal
                };
                let world_hit = LocalSweepHit2d {
                    status: hit.status,
                    toi: hit.toi,
                    point: tilemap_pose.transform_point(hit.point),
                    normal: tilemap_pose.rotate_vec(local_n),
                    feature: FeatureId::Edge(edge_idx as u32),
                };
                if best.is_none_or(|prev| world_hit.toi < prev.toi) {
                    best = Some(world_hit);
                }
            }
        });

        best.unwrap_or_else(LocalSweepHit2d::miss)
    }

    /// Rebuilds the transient local edge BVH after deserialization if empty while `edges` is non-empty.
    pub fn ensure_bvh(&mut self) {
        if self.edge_bvh.is_empty() && !self.edges.is_empty() {
            let (aabb, bvh) = build_edge_bvh(self.origin, &self.edges);
            self.local_aabb = aabb;
            self.edge_bvh = bvh;
        }
    }
}

fn build_edge_bvh(origin: Vec2, edges: &[BoundaryEdge2d]) -> (Aabb2d, StaticBvh<Aabb2d>) {
    if edges.is_empty() {
        return (
            Aabb2d::from_center_half_extents(origin, Vec2::ZERO),
            StaticBvh::new(),
        );
    }
    let mut overall_min = Vec2::splat(f32::INFINITY);
    let mut overall_max = Vec2::splat(f32::NEG_INFINITY);
    let mut entries = Vec::with_capacity(edges.len());

    for (i, e) in edges.iter().enumerate() {
        let aabb = Aabb2d {
            min: e.a.min(e.b),
            max: e.a.max(e.b),
        };
        overall_min = overall_min.min(aabb.min);
        overall_max = overall_max.max(aabb.max);
        entries.push((aabb, ColliderHandle::new(i as u32, 1)));
    }
    let mut bvh = StaticBvh::new();
    bvh.rebuild(entries);
    (
        Aabb2d {
            min: overall_min,
            max: overall_max,
        },
        bvh,
    )
}

/// Extracts exterior boundary edges of solid tiles and merges contiguous collinear runs.
fn extract_merged_boundary_edges(
    width: u32,
    height: u32,
    ts: Vec2,
    origin: Vec2,
    solids: &[bool],
) -> Vec<BoundaryEdge2d> {
    let w = width as usize;
    let h = height as usize;
    let is_solid = |x: i32, y: i32| -> bool {
        if x < 0 || y < 0 || x >= width as i32 || y >= height as i32 {
            return false;
        }
        solids[(y as usize) * w + (x as usize)]
    };

    let mut edges = Vec::new();

    // 1. Horizontal runs: top edges (+Y) and bottom edges (-Y).
    for y in 0..h {
        let yi = y as i32;
        // Top edges (+Y): solid(x, y) && !solid(x, y+1)
        let mut x = 0usize;
        while x < w {
            if is_solid(x as i32, yi) && !is_solid(x as i32, yi + 1) {
                let start_x = x;
                while x < w && is_solid(x as i32, yi) && !is_solid(x as i32, yi + 1) {
                    x += 1;
                }
                let py = origin.y + (y + 1) as f32 * ts.y;
                edges.push(BoundaryEdge2d {
                    a: Vec2::new(origin.x + start_x as f32 * ts.x, py),
                    b: Vec2::new(origin.x + x as f32 * ts.x, py),
                    normal: Vec2::Y,
                });
            } else {
                x += 1;
            }
        }

        // Bottom edges (-Y): solid(x, y) && !solid(x, y-1)
        x = 0;
        while x < w {
            if is_solid(x as i32, yi) && !is_solid(x as i32, yi - 1) {
                let start_x = x;
                while x < w && is_solid(x as i32, yi) && !is_solid(x as i32, yi - 1) {
                    x += 1;
                }
                let py = origin.y + y as f32 * ts.y;
                edges.push(BoundaryEdge2d {
                    a: Vec2::new(origin.x + x as f32 * ts.x, py),
                    b: Vec2::new(origin.x + start_x as f32 * ts.x, py),
                    normal: -Vec2::Y,
                });
            } else {
                x += 1;
            }
        }
    }

    // 2. Vertical runs: right edges (+X) and left edges (-X).
    for x in 0..w {
        let xi = x as i32;
        // Right edges (+X): solid(x, y) && !solid(x+1, y)
        let mut y = 0usize;
        while y < h {
            if is_solid(xi, y as i32) && !is_solid(xi + 1, y as i32) {
                let start_y = y;
                while y < h && is_solid(xi, y as i32) && !is_solid(xi + 1, y as i32) {
                    y += 1;
                }
                let px = origin.x + (x + 1) as f32 * ts.x;
                edges.push(BoundaryEdge2d {
                    a: Vec2::new(px, origin.y + y as f32 * ts.y),
                    b: Vec2::new(px, origin.y + start_y as f32 * ts.y),
                    normal: Vec2::X,
                });
            } else {
                y += 1;
            }
        }

        // Left edges (-X): solid(x, y) && !solid(x-1, y)
        y = 0;
        while y < h {
            if is_solid(xi, y as i32) && !is_solid(xi - 1, y as i32) {
                let start_y = y;
                while y < h && is_solid(xi, y as i32) && !is_solid(xi - 1, y as i32) {
                    y += 1;
                }
                let px = origin.x + x as f32 * ts.x;
                edges.push(BoundaryEdge2d {
                    a: Vec2::new(px, origin.y + start_y as f32 * ts.y),
                    b: Vec2::new(px, origin.y + y as f32 * ts.y),
                    normal: -Vec2::X,
                });
            } else {
                y += 1;
            }
        }
    }

    edges
}
