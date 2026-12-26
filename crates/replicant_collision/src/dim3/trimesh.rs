//! 3D Static TriangleMesh BVH with precomputed edge adjacency, convexity classification,
//! and internal-edge normal mitigation.

use std::collections::HashMap;

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::broadphase::StaticBvh;
use crate::contact::{ClosestPoint3d, Contact3d, ContactManifold3d, PenetrationStatus, SweepStatus};
use crate::dim3::narrowphase::analytic::{
    LocalRayHit3d, closest_point_on_triangle_3d, raycast_shape_3d,
};
use crate::dim3::narrowphase::manifold::penetration_3d;
use crate::dim3::narrowphase::sweep::{LocalSweepHit3d, sweep_3d};
use crate::dim3::pose::{Aabb3d, Pose3d, Ray3d};
use crate::dim3::shape::{Shape3d, Triangle3d};
use crate::handle::{ColliderHandle, FeatureId};

/// Classification of a triangle edge relative to its neighbor triangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MeshEdgeKind {
    /// Open boundary edge with no neighbor triangle.
    Boundary,
    /// Shared internal triangulation edge on a coplanar / flat surface (dihedral ~ 0 deg).
    FlatInternal,
    /// Shared internal crease / concave valley (neighbor bends toward this face's normal).
    ConcaveInternal,
    /// Legitimate external convex ridge / corner (neighbor bends away from this face's normal).
    ConvexExternal,
}

/// Precomputed adjacency information for one edge of a mesh triangle.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TriEdgeAdjacency {
    pub neighbor_tri: Option<u32>,
    pub neighbor_normal: Vec3,
    pub kind: MeshEdgeKind,
}

impl Default for TriEdgeAdjacency {
    fn default() -> Self {
        Self {
            neighbor_tri: None,
            neighbor_normal: Vec3::Y,
            kind: MeshEdgeKind::Boundary,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct MeshTri {
    indices: [u32; 3],
    normal: Vec3,
    edges: [TriEdgeAdjacency; 3],
}

/// Immutable, shareable 3D static triangle mesh collider with local BVH and edge adjacency.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriMeshCollider3d {
    vertices: Vec<Vec3>,
    triangles: Vec<MeshTri>,
    local_aabb: Aabb3d,
    #[serde(skip)]
    tri_bvh: StaticBvh<Aabb3d>,
}

impl PartialEq for TriMeshCollider3d {
    fn eq(&self, other: &Self) -> bool {
        self.vertices == other.vertices && self.triangles == other.triangles
    }
}

impl TriMeshCollider3d {
    /// Builds a static triangle mesh collider, filtering degenerate triangles, computing
    /// edge adjacency + convexity classification, and building a local BVH.
    #[must_use]
    pub fn from_mesh(vertices: Vec<Vec3>, indices: Vec<[u32; 3]>) -> Self {
        let mut triangles = Vec::with_capacity(indices.len());
        let mut edge_map: HashMap<(u32, u32), Vec<(u32, usize)>> = HashMap::new();

        for idx in indices {
            let (Some(&a), Some(&b), Some(&c)) = (
                vertices.get(idx[0] as usize),
                vertices.get(idx[1] as usize),
                vertices.get(idx[2] as usize),
            ) else {
                continue;
            };
            let cross = (b - a).cross(c - a);
            let len_sq = cross.length_squared();
            if len_sq <= 1e-12 || !len_sq.is_finite() {
                continue; // Skip degenerate triangle
            }
            let normal = cross / len_sq.sqrt();
            let tri_id = triangles.len() as u32;
            triangles.push(MeshTri {
                indices: idx,
                normal,
                edges: [TriEdgeAdjacency::default(); 3],
            });

            let tri_edges = [(idx[0], idx[1]), (idx[1], idx[2]), (idx[2], idx[0])];
            for (e_slot, (v0, v1)) in tri_edges.into_iter().enumerate() {
                let key = if v0 < v1 { (v0, v1) } else { (v1, v0) };
                edge_map.entry(key).or_default().push((tri_id, e_slot));
            }
        }

        // Classify shared edges (flat, concave, or convex).
        for (&(u, v), owners) in &edge_map {
            if owners.len() != 2 {
                continue; // Boundary or non-manifold
            }
            let (t0, e0) = owners[0];
            let (t1, e1) = owners[1];
            let n0 = triangles[t0 as usize].normal;
            let n1 = triangles[t1 as usize].normal;

            // Find the vertex on t1 not on shared edge (u, v) to determine convex vs concave.
            let opp1 = triangles[t1 as usize]
                .indices
                .into_iter()
                .find(|&vi| vi != u && vi != v)
                .unwrap_or(u);
            let v_shared = vertices[u as usize];
            let v_opp1 = vertices[opp1 as usize];

            let kind = classify_shared_edge(n0, n1, v_opp1 - v_shared);

            triangles[t0 as usize].edges[e0] = TriEdgeAdjacency {
                neighbor_tri: Some(t1),
                neighbor_normal: n1,
                kind,
            };
            triangles[t1 as usize].edges[e1] = TriEdgeAdjacency {
                neighbor_tri: Some(t0),
                neighbor_normal: n0,
                kind,
            };
        }

        let (local_aabb, tri_bvh) = build_tri_bvh(&vertices, &triangles);
        Self {
            vertices,
            triangles,
            local_aabb,
            tri_bvh,
        }
    }

    #[inline]
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    #[inline]
    #[must_use]
    pub fn local_aabb(&self) -> Aabb3d {
        self.local_aabb
    }

    #[inline]
    #[must_use]
    pub fn edge_adjacency(&self, tri_idx: usize) -> Option<&[TriEdgeAdjacency; 3]> {
        self.triangles.get(tri_idx).map(|t| &t.edges)
    }

    #[inline]
    #[must_use]
    pub fn triangle_at(&self, tri_idx: usize) -> Option<Triangle3d> {
        let t = self.triangles.get(tri_idx)?;
        Some(Triangle3d::new(
            self.vertices[t.indices[0] as usize],
            self.vertices[t.indices[1] as usize],
            self.vertices[t.indices[2] as usize],
        ))
    }

    /// Computes a world-space AABB for this mesh at `pose`.
    #[must_use]
    pub fn world_aabb(&self, pose: Pose3d) -> Aabb3d {
        if self.triangles.is_empty() {
            return Aabb3d::from_center_half_extents(pose.translation, Vec3::ZERO);
        }
        let he = self.local_aabb.half_extents();
        let center = self.local_aabb.center();
        let box_shape = Shape3d::box_half_extents(he);
        box_shape.world_aabb(pose.compose(Pose3d::from_translation(center)))
    }

    /// Mitigates internal-edge normal snagging for a contact against `tri_idx`.
    ///
    /// - `FlatInternal` / `ConcaveInternal` edges: replaces snagged edge normal with face normal.
    /// - `ConvexExternal` / `Boundary` edges: preserves genuine corner/boundary normals.
    #[inline]
    #[must_use]
    pub fn mitigate_internal_edge_normal(
        &self,
        tri_idx: usize,
        feature: FeatureId,
        raw_local_normal: Vec3,
    ) -> Vec3 {
        let Some(tri) = self.triangles.get(tri_idx) else {
            return raw_local_normal;
        };
        let face_n = if raw_local_normal.dot(tri.normal) >= 0.0 {
            tri.normal
        } else {
            -tri.normal
        };

        match feature {
            FeatureId::Edge(e) if (e as usize) < 3 => {
                let adj = tri.edges[e as usize];
                match adj.kind {
                    MeshEdgeKind::FlatInternal | MeshEdgeKind::ConcaveInternal => face_n,
                    MeshEdgeKind::ConvexExternal | MeshEdgeKind::Boundary => raw_local_normal,
                }
            }
            FeatureId::Vertex(v) if (v as usize) < 3 => {
                let v_idx = v as usize;
                let e_prev = (v_idx + 2) % 3;
                let e_next = v_idx;
                let prev_internal = matches!(
                    tri.edges[e_prev].kind,
                    MeshEdgeKind::FlatInternal | MeshEdgeKind::ConcaveInternal
                );
                let next_internal = matches!(
                    tri.edges[e_next].kind,
                    MeshEdgeKind::FlatInternal | MeshEdgeKind::ConcaveInternal
                );
                if prev_internal && next_internal {
                    face_n
                } else {
                    raw_local_normal
                }
            }
            _ => raw_local_normal,
        }
    }

    /// BVH-accelerated raycast against the triangle mesh.
    #[must_use]
    pub fn raycast(&self, pose: Pose3d, ray: Ray3d, max_dist: f32) -> Option<LocalRayHit3d> {
        if self.triangles.is_empty() || max_dist < 0.0 || !max_dist.is_finite() {
            return None;
        }
        let local_ray = Ray3d::new_unchecked(
            pose.inverse_transform_point(ray.origin),
            pose.inverse_rotate_vec(ray.dir()),
        );
        let mut best: Option<LocalRayHit3d> = None;

        self.tri_bvh.query_ray(local_ray, max_dist, |handle, _t| {
            let tri_idx = handle.index as usize;
            let tri = self.triangle_at(tri_idx).unwrap();
            let limit = best.map_or(max_dist, |b| b.distance);
            let shape = Shape3d::Triangle(tri);
            if let Some(hit) = raycast_shape_3d(&shape, Pose3d::IDENTITY, local_ray, limit) {
                best = Some(LocalRayHit3d {
                    distance: hit.distance,
                    point: pose.transform_point(hit.point),
                    normal: pose.rotate_vec(hit.normal).normalize_or(Vec3::Y),
                    feature: FeatureId::Face(tri_idx as u32),
                });
            }
            best.map_or(max_dist, |b| b.distance)
        });

        best
    }

    /// Closest point on the triangle mesh to `world_point`.
    #[must_use]
    pub fn closest_point(&self, pose: Pose3d, world_point: Vec3) -> Option<ClosestPoint3d> {
        if self.triangles.is_empty() {
            return None;
        }
        let local_p = pose.inverse_transform_point(world_point);
        let mut best_dist_sq = f32::INFINITY;
        let mut best_pt = Vec3::ZERO;
        let mut best_tri = 0u32;

        for (i, t) in self.triangles.iter().enumerate() {
            let a = self.vertices[t.indices[0] as usize];
            let b = self.vertices[t.indices[1] as usize];
            let c = self.vertices[t.indices[2] as usize];
            let (cp, _) = closest_point_on_triangle_3d(local_p, a, b, c);
            let d_sq = (local_p - cp).length_squared();
            if d_sq < best_dist_sq {
                best_dist_sq = d_sq;
                best_pt = cp;
                best_tri = i as u32;
            }
        }

        let dist = best_dist_sq.sqrt();
        Some(ClosestPoint3d {
            point: pose.transform_point(best_pt),
            distance: dist,
            is_inside: dist <= 1e-6,
            feature: FeatureId::Face(best_tri),
        })
    }

    /// BVH-accelerated penetration/manifold query with internal-edge normal mitigation.
    #[must_use]
    pub fn penetration(
        &self,
        other: &Shape3d,
        other_pose: Pose3d,
        mesh_pose: Pose3d,
    ) -> PenetrationStatus<ContactManifold3d> {
        if self.triangles.is_empty() {
            return PenetrationStatus::Separated;
        }
        let inv_mesh = mesh_pose.inverse();
        let rel_pose = inv_mesh.compose(other_pose);
        let query_aabb = other.world_aabb(rel_pose);

        let mut manifold = ContactManifold3d::new();
        self.tri_bvh.query_aabb(query_aabb, |handle| {
            let tri_idx = handle.index as usize;
            let tri = self.triangle_at(tri_idx).unwrap();
            let tri_shape = Shape3d::Triangle(tri);
            if let PenetrationStatus::Penetrating(m) =
                penetration_3d(other, rel_pose, &tri_shape, Pose3d::IDENTITY)
            {
                for &c in m.as_slice() {
                    let corrected_local_n =
                        self.mitigate_internal_edge_normal(tri_idx, c.feature_b, c.normal);
                    manifold.push(Contact3d {
                        point: mesh_pose.transform_point(c.point),
                        normal: mesh_pose.rotate_vec(corrected_local_n).normalize_or(Vec3::Y),
                        penetration_depth: c.penetration_depth,
                        feature_a: c.feature_a,
                        feature_b: FeatureId::Face(tri_idx as u32),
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

    /// BVH-accelerated swept shape cast against the triangle mesh with internal-edge mitigation.
    #[must_use]
    pub fn sweep(
        &self,
        other: &Shape3d,
        other_pose: Pose3d,
        delta: Vec3,
        mesh_pose: Pose3d,
    ) -> LocalSweepHit3d {
        if self.triangles.is_empty() {
            return LocalSweepHit3d::miss();
        }
        if !delta.is_finite() {
            return LocalSweepHit3d::failed();
        }

        // Initial overlap check.
        if let PenetrationStatus::Penetrating(m) = self.penetration(other, other_pose, mesh_pose) {
            let c = m.deepest().copied().unwrap_or_default();
            return LocalSweepHit3d {
                status: SweepStatus::InitialOverlap,
                toi: 0.0,
                point: c.point,
                normal: c.normal,
                feature: c.feature_b,
            };
        }

        let inv_mesh = mesh_pose.inverse();
        let rel_pose = inv_mesh.compose(other_pose);
        let rel_delta = mesh_pose.inverse_rotate_vec(delta);
        let start_aabb = other.world_aabb(rel_pose);
        let end_aabb = other.world_aabb(Pose3d::new(rel_pose.translation + rel_delta, rel_pose.rotation));
        let swept_aabb = start_aabb.union(end_aabb);

        let mut best: Option<LocalSweepHit3d> = None;
        self.tri_bvh.query_aabb(swept_aabb, |handle| {
            let tri_idx = handle.index as usize;
            let tri = self.triangle_at(tri_idx).unwrap();
            let tri_shape = Shape3d::Triangle(tri);
            let hit = sweep_3d(other, rel_pose, rel_delta, &tri_shape, Pose3d::IDENTITY);
            if matches!(hit.status, SweepStatus::Hit | SweepStatus::InitialOverlap) {
                let corrected_local_n =
                    self.mitigate_internal_edge_normal(tri_idx, hit.feature, hit.normal);
                let world_hit = LocalSweepHit3d {
                    status: hit.status,
                    toi: hit.toi,
                    point: mesh_pose.transform_point(hit.point),
                    normal: mesh_pose.rotate_vec(corrected_local_n).normalize_or(Vec3::Y),
                    feature: FeatureId::Face(tri_idx as u32),
                };
                if best.is_none_or(|prev| world_hit.toi < prev.toi) {
                    best = Some(world_hit);
                }
            }
        });

        best.unwrap_or_else(LocalSweepHit3d::miss)
    }

    /// Rebuilds the transient local triangle BVH after deserialization if needed.
    pub fn ensure_bvh(&mut self) {
        if self.tri_bvh.is_empty() && !self.triangles.is_empty() {
            let (aabb, bvh) = build_tri_bvh(&self.vertices, &self.triangles);
            self.local_aabb = aabb;
            self.tri_bvh = bvh;
        }
    }
}

fn classify_shared_edge(n0: Vec3, n1: Vec3, to_opposite_v1: Vec3) -> MeshEdgeKind {
    let dot = n0.dot(n1);
    if dot >= 0.999 {
        return MeshEdgeKind::FlatInternal;
    }
    // If opposite vertex of neighbor lies on the +n0 side, the surface bends upward (concave valley).
    // If it lies on the -n0 side, the surface bends away (external convex ridge/corner).
    let side = to_opposite_v1.dot(n0);
    if side > 1e-4 {
        MeshEdgeKind::ConcaveInternal
    } else if side < -1e-4 {
        MeshEdgeKind::ConvexExternal
    } else {
        MeshEdgeKind::FlatInternal
    }
}

fn build_tri_bvh(vertices: &[Vec3], triangles: &[MeshTri]) -> (Aabb3d, StaticBvh<Aabb3d>) {
    if triangles.is_empty() {
        return (
            Aabb3d::from_center_half_extents(Vec3::ZERO, Vec3::ZERO),
            StaticBvh::new(),
        );
    }
    let mut overall_min = Vec3::splat(f32::INFINITY);
    let mut overall_max = Vec3::splat(f32::NEG_INFINITY);
    let mut entries = Vec::with_capacity(triangles.len());

    for (i, t) in triangles.iter().enumerate() {
        let a = vertices[t.indices[0] as usize];
        let b = vertices[t.indices[1] as usize];
        let c = vertices[t.indices[2] as usize];
        let aabb = Aabb3d {
            min: a.min(b).min(c),
            max: a.max(b).max(c),
        };
        overall_min = overall_min.min(aabb.min);
        overall_max = overall_max.max(aabb.max);
        entries.push((aabb, ColliderHandle::new(i as u32, 1)));
    }

    let mut bvh = StaticBvh::new();
    bvh.rebuild(entries);
    (
        Aabb3d {
            min: overall_min,
            max: overall_max,
        },
        bvh,
    )
}
