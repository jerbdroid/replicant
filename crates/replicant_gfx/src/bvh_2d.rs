//! Compact 2D Bounding Volume Hierarchy (BVH2) for GPU ray-segment shadow traversal.
//!
//! Organizes [`GpuOccluderSegment2d`] records into a balanced binary BVH with 32-byte
//! [`GpuBvh2dNode`]s and reordered contiguous leaf segment ranges so `shaders/light_2d_bvh.slang`
//! can traverse thousands of 2D shadow occluders in `O(log N)` per pixel while preserving exact
//! soft-shadow penumbras and shadow-layer culling.

use crate::light_2d::GpuOccluderSegment2d;

/// High bit set on [`GpuBvh2dNode::right_or_count`] to identify a leaf node.
pub const BVH2D_LEAF_FLAG: u32 = 1 << 31;

/// Maximum number of occluder segments stored per BVH leaf node.
pub const BVH2D_MAX_LEAF_SEGMENTS: usize = 4;

/// 32-byte GPU 2D BVH node matching `shaders/light_2d_bvh.slang`.
///
/// Layout:
/// - `offset  0`: `float4(min_x, min_y, max_x, max_y)`
/// - `offset 16`: `uint4(left_or_first, right_or_count, layer_mask, _pad)`
///
/// When `(right_or_count & BVH2D_LEAF_FLAG) != 0`, this is a leaf node covering
/// `ordered_occluders[left_or_first .. left_or_first + (right_or_count & !BVH2D_LEAF_FLAG)]`.
/// Otherwise, `left_or_first` and `right_or_count` are child node indices in the flat node array.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuBvh2dNode {
    pub bounds: [f32; 4],
    pub left_or_first: u32,
    pub right_or_count: u32,
    pub layer_mask: u32,
    pub _pad: u32,
}

impl GpuBvh2dNode {
    pub const STRIDE: usize = 32;

    #[inline]
    #[must_use]
    pub const fn is_leaf(&self) -> bool {
        (self.right_or_count & BVH2D_LEAF_FLAG) != 0
    }

    #[inline]
    #[must_use]
    pub const fn leaf_range(&self) -> (u32, u32) {
        (self.left_or_first, self.right_or_count & !BVH2D_LEAF_FLAG)
    }

    #[inline]
    pub fn write_le_bytes(&self, dst: &mut Vec<u8>) {
        for v in self.bounds {
            dst.extend_from_slice(&v.to_le_bytes());
        }
        dst.extend_from_slice(&self.left_or_first.to_le_bytes());
        dst.extend_from_slice(&self.right_or_count.to_le_bytes());
        dst.extend_from_slice(&self.layer_mask.to_le_bytes());
        dst.extend_from_slice(&self._pad.to_le_bytes());
    }
}

#[derive(Debug, Clone, Copy)]
struct PrimEntry {
    src_index: u32,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    cx: f32,
    cy: f32,
    layer_mask: u32,
}

/// Reusable CPU scratch storage for building a 2D occluder BVH without per-frame heap churn.
#[derive(Debug, Default)]
pub struct Bvh2dBuildScratch {
    prims: Vec<PrimEntry>,
    pub nodes: Vec<GpuBvh2dNode>,
    pub ordered_occluders: Vec<GpuOccluderSegment2d>,
}

impl Bvh2dBuildScratch {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a flat balanced binary 2D BVH over `occluders`.
    ///
    /// Populates [`Self::nodes`] (root at index `0`) and [`Self::ordered_occluders`]
    /// (segments reordered into contiguous leaf slices).
    pub fn build(&mut self, occluders: &[GpuOccluderSegment2d]) {
        self.prims.clear();
        self.nodes.clear();
        self.ordered_occluders.clear();

        if occluders.is_empty() {
            return;
        }

        self.prims.reserve(occluders.len());
        for (i, seg) in occluders.iter().enumerate() {
            let min_x = seg.a[0].min(seg.b[0]);
            let min_y = seg.a[1].min(seg.b[1]);
            let max_x = seg.a[0].max(seg.b[0]);
            let max_y = seg.a[1].max(seg.b[1]);
            self.prims.push(PrimEntry {
                src_index: i as u32,
                min_x,
                min_y,
                max_x,
                max_y,
                cx: 0.5 * (seg.a[0] + seg.b[0]),
                cy: 0.5 * (seg.a[1] + seg.b[1]),
                layer_mask: seg.shadow_layers,
            });
        }

        self.ordered_occluders.reserve(occluders.len());
        self.nodes.reserve(occluders.len().saturating_mul(2).max(1));

        let count = self.prims.len();
        build_recursive(
            &mut self.prims,
            0,
            count,
            occluders,
            &mut self.nodes,
            &mut self.ordered_occluders,
        );
    }
}

fn build_recursive(
    prims: &mut [PrimEntry],
    start: usize,
    end: usize,
    src_occluders: &[GpuOccluderSegment2d],
    nodes: &mut Vec<GpuBvh2dNode>,
    ordered: &mut Vec<GpuOccluderSegment2d>,
) -> u32 {
    let node_idx = nodes.len() as u32;
    nodes.push(GpuBvh2dNode {
        bounds: [0.0; 4],
        left_or_first: 0,
        right_or_count: 0,
        layer_mask: 0,
        _pad: 0,
    });

    let slice = &mut prims[start..end];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut c_min_x = f32::INFINITY;
    let mut c_min_y = f32::INFINITY;
    let mut c_max_x = f32::NEG_INFINITY;
    let mut c_max_y = f32::NEG_INFINITY;
    let mut layer_mask = 0u32;

    for p in slice.iter() {
        min_x = min_x.min(p.min_x);
        min_y = min_y.min(p.min_y);
        max_x = max_x.max(p.max_x);
        max_y = max_y.max(p.max_y);
        c_min_x = c_min_x.min(p.cx);
        c_min_y = c_min_y.min(p.cy);
        c_max_x = c_max_x.max(p.cx);
        c_max_y = c_max_y.max(p.cy);
        layer_mask |= p.layer_mask;
    }

    let count = end - start;
    if count <= BVH2D_MAX_LEAF_SEGMENTS {
        let first = ordered.len() as u32;
        for p in slice.iter() {
            ordered.push(src_occluders[p.src_index as usize]);
        }
        nodes[node_idx as usize] = GpuBvh2dNode {
            bounds: [min_x, min_y, max_x, max_y],
            left_or_first: first,
            right_or_count: BVH2D_LEAF_FLAG | (count as u32),
            layer_mask,
            _pad: 0,
        };
        return node_idx;
    }

    let split_x = (c_max_x - c_min_x) >= (c_max_y - c_min_y);
    let mid_rel = count / 2;
    if split_x {
        slice.select_nth_unstable_by(mid_rel, |a, b| a.cx.total_cmp(&b.cx));
    } else {
        slice.select_nth_unstable_by(mid_rel, |a, b| a.cy.total_cmp(&b.cy));
    }
    let mid = start + mid_rel;

    let left = build_recursive(prims, start, mid, src_occluders, nodes, ordered);
    let right = build_recursive(prims, mid, end, src_occluders, nodes, ordered);

    nodes[node_idx as usize] = GpuBvh2dNode {
        bounds: [min_x, min_y, max_x, max_y],
        left_or_first: left,
        right_or_count: right,
        layer_mask,
        _pad: 0,
    };
    node_idx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::light_2d::OCCLUDER_2D_CULL_BOTH;

    fn seg(ax: f32, ay: f32, bx: f32, by: f32, layers: u32) -> GpuOccluderSegment2d {
        GpuOccluderSegment2d {
            a: [ax, ay],
            b: [bx, by],
            shadow_layers: layers,
            flags: OCCLUDER_2D_CULL_BOTH,
            shadow_group: 0,
            occluder_id: 0,
        }
    }

    /// Reference CPU implementation of the exact ray-AABB slab test used in
    /// `shaders/light_2d_bvh.slang`, expanded by `softness`.
    fn ray_aabb_intersects_expanded(
        origin: [f32; 2],
        target: [f32; 2],
        bounds: [f32; 4],
        softness: f32,
    ) -> bool {
        let pad = softness.max(0.0);
        let bmin = [bounds[0] - pad, bounds[1] - pad];
        let bmax = [bounds[2] + pad, bounds[3] + pad];
        let r = [target[0] - origin[0], target[1] - origin[1]];

        let mut tmin = 0.0_f32;
        let mut tmax = 1.0_f32;
        for axis in 0..2 {
            if r[axis].abs() < 1e-8 {
                if origin[axis] < bmin[axis] || origin[axis] > bmax[axis] {
                    return false;
                }
            } else {
                let inv = 1.0 / r[axis];
                let mut t0 = (bmin[axis] - origin[axis]) * inv;
                let mut t1 = (bmax[axis] - origin[axis]) * inv;
                if t0 > t1 {
                    std::mem::swap(&mut t0, &mut t1);
                }
                tmin = tmin.max(t0);
                tmax = tmax.min(t1);
                if tmin > tmax {
                    return false;
                }
            }
        }
        true
    }

    fn ray_seg_vis_cpu(origin: [f32; 2], target: [f32; 2], a: [f32; 2], b: [f32; 2], softness: f32) -> f32 {
        let r = [target[0] - origin[0], target[1] - origin[1]];
        let s = [b[0] - a[0], b[1] - a[1]];
        let rxs = r[0] * s[1] - r[1] * s[0];
        if rxs.abs() >= 1e-6 {
            let qp = [a[0] - origin[0], a[1] - origin[1]];
            let t = (qp[0] * s[1] - qp[1] * s[0]) / rxs;
            let u = (qp[0] * r[1] - qp[1] * r[0]) / rxs;
            if t > 0.001 && t < 0.999 && (0.0..=1.0).contains(&u) {
                return 0.0;
            }
        }
        if softness <= 1e-4 {
            return 1.0;
        }
        let dist = (r[0] * r[0] + r[1] * r[1]).sqrt();
        if dist <= 1e-4 {
            return 1.0;
        }
        let dir = [r[0] / dist, r[1] / dist];
        let mut vis = 1.0_f32;
        for pt in [a, b] {
            let to_pt = [pt[0] - origin[0], pt[1] - origin[1]];
            let proj = to_pt[0] * dir[0] + to_pt[1] * dir[1];
            if proj <= 0.001 || proj >= dist - 0.001 {
                continue;
            }
            let tau = proj / dist;
            let penumbra = softness * (1.0 - tau);
            if penumbra <= 1e-4 {
                continue;
            }
            let perp = (dir[0] * to_pt[1] - dir[1] * to_pt[0]).abs();
            if perp < penumbra {
                let x = (perp / penumbra).clamp(0.0, 1.0);
                let ss = x * x * (3.0 - 2.0 * x);
                vis = vis.min(ss);
            }
        }
        vis
    }

    #[test]
    fn gpu_bvh2d_node_size_matches_slang_layout() {
        assert_eq!(std::mem::size_of::<GpuBvh2dNode>(), 32);
    }

    #[test]
    fn empty_and_single_segment_bvh_builds_cleanly() {
        let mut scratch = Bvh2dBuildScratch::new();
        scratch.build(&[]);
        assert!(scratch.nodes.is_empty());
        assert!(scratch.ordered_occluders.is_empty());

        let one = [seg(-1.0, 2.0, 3.0, -4.0, 0b101)];
        scratch.build(&one);
        assert_eq!(scratch.nodes.len(), 1);
        assert!(scratch.nodes[0].is_leaf());
        assert_eq!(scratch.nodes[0].leaf_range(), (0, 1));
        assert_eq!(scratch.nodes[0].bounds, [-1.0, -4.0, 3.0, 2.0]);
        assert_eq!(scratch.nodes[0].layer_mask, 0b101);
        assert_eq!(scratch.ordered_occluders.len(), 1);
    }

    #[test]
    fn bvh_traversal_matches_brute_force_with_soft_shadows_and_layers() {
        // Generate 1200 segments scattered across [-50, 50]^2 with varying shadow layers.
        let mut segments = Vec::with_capacity(1200);
        let mut state: u32 = 0x1234_5678;
        let mut next_f = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32) / ((1u32 << 24) as f32)
        };
        for i in 0..1200u32 {
            let x = next_f() * 100.0 - 50.0;
            let y = next_f() * 100.0 - 50.0;
            let dx = (next_f() - 0.5) * 4.0;
            let dy = (next_f() - 0.5) * 4.0;
            let layers = 1u32 << (i % 4);
            segments.push(seg(x, y, x + dx, y + dy, layers));
        }

        let mut scratch = Bvh2dBuildScratch::new();
        scratch.build(&segments);
        assert_eq!(scratch.ordered_occluders.len(), segments.len());
        assert!(!scratch.nodes.is_empty());

        // Verify BVH traversal matches brute-force across hard and soft shadows + layer masks.
        for &(softness, light_mask) in &[(0.0_f32, u32::MAX), (0.35, u32::MAX), (0.5, 0b0101)] {
            for ray_idx in 0..64 {
                let angle = (ray_idx as f32) * std::f32::consts::TAU / 64.0;
                let origin = [0.0, 0.0];
                let target = [angle.cos() * 45.0, angle.sin() * 45.0];

                let mut brute_vis = 1.0_f32;
                for s in &segments {
                    if (s.shadow_layers & light_mask) == 0 {
                        continue;
                    }
                    brute_vis *= ray_seg_vis_cpu(origin, target, s.a, s.b, softness);
                    if brute_vis <= 0.002 {
                        brute_vis = 0.0;
                        break;
                    }
                }

                let mut bvh_vis = 1.0_f32;
                let mut stack = [0u32; 32];
                let mut sp = 1usize;
                while sp > 0 {
                    sp -= 1;
                    let node = scratch.nodes[stack[sp] as usize];
                    if (node.layer_mask & light_mask) == 0 {
                        continue;
                    }
                    if !ray_aabb_intersects_expanded(origin, target, node.bounds, softness) {
                        continue;
                    }
                    if node.is_leaf() {
                        let (first, count) = node.leaf_range();
                        for s in &scratch.ordered_occluders[first as usize..(first + count) as usize]
                        {
                            if (s.shadow_layers & light_mask) == 0 {
                                continue;
                            }
                            bvh_vis *= ray_seg_vis_cpu(origin, target, s.a, s.b, softness);
                            if bvh_vis <= 0.002 {
                                bvh_vis = 0.0;
                                sp = 0;
                                break;
                            }
                        }
                    } else {
                        stack[sp] = node.left_or_first;
                        sp += 1;
                        stack[sp] = node.right_or_count;
                        sp += 1;
                    }
                }

                assert!(
                    (brute_vis - bvh_vis).abs() < 1e-4,
                    "Mismatch at ray {ray_idx} (softness={softness}, mask={light_mask:#x}): brute={brute_vis} vs bvh={bvh_vis}"
                );
            }
        }
    }
}
