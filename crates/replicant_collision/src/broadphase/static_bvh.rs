//! Cache-friendly flat Static BVH for immovable world geometry.
//!
//! Rebuilt only when static colliders change; steady-state frames incur zero maintenance cost.

use crate::broadphase::Bound;
use crate::handle::ColliderHandle;

const LEAF_THRESHOLD: usize = 4;

#[derive(Debug, Clone, Copy)]
struct StaticBvhNode<B: Bound> {
    aabb: B,
    /// When `count > 0`, leaf range `items[first_or_left..first_or_left + count]`.
    /// When `count == 0`, internal node with children `first_or_left` and `first_or_left + 1`.
    first_or_left: u32,
    count: u32,
}

/// Flat array-backed binary BVH for static colliders.
#[derive(Debug, Clone)]
pub struct StaticBvh<B: Bound> {
    nodes: Vec<StaticBvhNode<B>>,
    items: Vec<(B, ColliderHandle)>,
}

impl<B: Bound> Default for StaticBvh<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B: Bound> StaticBvh<B> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            items: Vec::new(),
        }
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.items.clear();
    }

    /// Rebuilds the BVH from a list of `(aabb, handle)` entries.
    pub fn rebuild(&mut self, entries: Vec<(B, ColliderHandle)>) {
        self.nodes.clear();
        self.items = entries;
        if self.items.is_empty() {
            return;
        }
        self.nodes.reserve(self.items.len() * 2);
        let root_aabb = compute_bounds(&self.items);
        self.nodes.push(StaticBvhNode {
            aabb: root_aabb,
            first_or_left: 0,
            count: self.items.len() as u32,
        });
        self.subdivide(0);
    }

    fn subdivide(&mut self, node_idx: usize) {
        let count = self.nodes[node_idx].count as usize;
        if count <= LEAF_THRESHOLD {
            return;
        }
        let first = self.nodes[node_idx].first_or_left as usize;
        let slice = &mut self.items[first..first + count];

        // Choose longest axis of node AABB and partition at median.
        let axis = self.nodes[node_idx].aabb.longest_axis();
        let mid = count / 2;
        slice.select_nth_unstable_by(mid, |a, b| {
            a.0.center_axis(axis)
                .total_cmp(&b.0.center_axis(axis))
                .then_with(|| a.1.cmp(&b.1))
        });

        let left_aabb = compute_bounds(&slice[..mid]);
        let right_aabb = compute_bounds(&slice[mid..]);

        let left_idx = self.nodes.len();
        self.nodes.push(StaticBvhNode {
            aabb: left_aabb,
            first_or_left: first as u32,
            count: mid as u32,
        });
        self.nodes.push(StaticBvhNode {
            aabb: right_aabb,
            first_or_left: (first + mid) as u32,
            count: (count - mid) as u32,
        });

        self.nodes[node_idx].first_or_left = left_idx as u32;
        self.nodes[node_idx].count = 0;

        self.subdivide(left_idx);
        self.subdivide(left_idx + 1);
    }

    /// Visits every static collider whose AABB intersects `query`.
    pub fn query_aabb<F: FnMut(ColliderHandle)>(&self, query: B, mut visit: F) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;
        let mut overflow = Vec::new();

        while sp > 0 || !overflow.is_empty() {
            let idx = if let Some(v) = overflow.pop() {
                v as usize
            } else {
                sp -= 1;
                stack[sp] as usize
            };
            let node = &self.nodes[idx];
            if !node.aabb.intersects(query) {
                continue;
            }
            if node.count > 0 {
                let start = node.first_or_left as usize;
                let end = start + node.count as usize;
                for &(item_aabb, handle) in &self.items[start..end] {
                    if item_aabb.intersects(query) {
                        visit(handle);
                    }
                }
            } else {
                let left = node.first_or_left;
                let right = left + 1;
                if sp + 2 <= stack.len() {
                    stack[sp] = left;
                    stack[sp + 1] = right;
                    sp += 2;
                } else {
                    overflow.push(left);
                    overflow.push(right);
                }
            }
        }
    }

    /// Near-first ray traversal. `visit` receives `(handle, item_t_enter)` and returns updated `max_dist`.
    pub fn query_ray<F: FnMut(ColliderHandle, f32) -> f32>(
        &self,
        ray: B::Ray,
        mut max_dist: f32,
        mut visit: F,
    ) {
        if self.nodes.is_empty() || max_dist < 0.0 {
            return;
        }
        let Some((root_t, _)) = self.nodes[0].aabb.ray_intersect(ray, max_dist) else {
            return;
        };

        let mut stack = Vec::with_capacity(32);
        stack.push((0usize, root_t));

        while let Some((idx, node_t)) = stack.pop() {
            if node_t > max_dist {
                continue;
            }
            let node = &self.nodes[idx];
            if node.count > 0 {
                let start = node.first_or_left as usize;
                let end = start + node.count as usize;
                for &(item_aabb, handle) in &self.items[start..end] {
                    if let Some((t_enter, _)) = item_aabb.ray_intersect(ray, max_dist) {
                        max_dist = visit(handle, t_enter).min(max_dist);
                    }
                }
            } else {
                let left = node.first_or_left as usize;
                let right = left + 1;
                let hit_l = self.nodes[left]
                    .aabb
                    .ray_intersect(ray, max_dist)
                    .map(|(t, _)| t);
                let hit_r = self.nodes[right]
                    .aabb
                    .ray_intersect(ray, max_dist)
                    .map(|(t, _)| t);

                match (hit_l, hit_r) {
                    (Some(tl), Some(tr)) => {
                        if tl <= tr {
                            stack.push((right, tr));
                            stack.push((left, tl));
                        } else {
                            stack.push((left, tl));
                            stack.push((right, tr));
                        }
                    }
                    (Some(tl), None) => stack.push((left, tl)),
                    (None, Some(tr)) => stack.push((right, tr)),
                    (None, None) => {}
                }
            }
        }
    }
}

fn compute_bounds<B: Bound>(slice: &[(B, ColliderHandle)]) -> B {
    let mut acc = slice[0].0;
    for &(b, _) in slice.iter().skip(1) {
        acc = acc.union(b);
    }
    acc
}
