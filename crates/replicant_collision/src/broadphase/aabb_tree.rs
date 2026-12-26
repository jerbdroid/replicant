//! Dynamic fat-AABB tree for kinematic colliders and movable sensors.
//!
//! Uses fat AABBs so minor per-tick movements avoid tree reinsertion, SAH sibling
//! selection on insert, and tree rotations to keep depth logarithmic.

use crate::broadphase::Bound;
use crate::handle::ColliderHandle;

const NULL_NODE: u32 = u32::MAX;

/// Default fat-AABB margin added around dynamic proxies.
pub const DEFAULT_FAT_MARGIN: f32 = 0.1;

/// Opaque index identifying a leaf proxy inside a `DynamicAabbTree`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProxyId(pub u32);

impl ProxyId {
    pub const INVALID: Self = Self(NULL_NODE);

    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.0 != NULL_NODE
    }
}

#[derive(Debug, Clone, Copy)]
struct Node<B: Bound> {
    aabb: B,
    handle: ColliderHandle,
    parent: u32,
    left: u32,
    right: u32,
    height: i32,
}

impl<B: Bound> Node<B> {
    #[inline]
    fn is_leaf(&self) -> bool {
        self.left == NULL_NODE
    }
}

/// Dynamic fat-AABB tree supporting O(log N) incremental updates, AABB overlap queries,
/// and near-first ray traversal.
#[derive(Debug, Clone)]
pub struct DynamicAabbTree<B: Bound> {
    nodes: Vec<Node<B>>,
    free_list: Vec<u32>,
    root: u32,
    fat_margin: f32,
    leaf_count: usize,
}

impl<B: Bound> Default for DynamicAabbTree<B> {
    fn default() -> Self {
        Self::new(DEFAULT_FAT_MARGIN)
    }
}

impl<B: Bound> DynamicAabbTree<B> {
    #[must_use]
    pub fn new(fat_margin: f32) -> Self {
        Self {
            nodes: Vec::new(),
            free_list: Vec::new(),
            root: NULL_NODE,
            fat_margin: fat_margin.max(0.0),
            leaf_count: 0,
        }
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.leaf_count
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.leaf_count == 0
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.free_list.clear();
        self.root = NULL_NODE;
        self.leaf_count = 0;
    }

    fn alloc_node(&mut self, aabb: B, handle: ColliderHandle, height: i32) -> u32 {
        let node = Node {
            aabb,
            handle,
            parent: NULL_NODE,
            left: NULL_NODE,
            right: NULL_NODE,
            height,
        };
        if let Some(idx) = self.free_list.pop() {
            self.nodes[idx as usize] = node;
            idx
        } else {
            let idx = self.nodes.len() as u32;
            self.nodes.push(node);
            idx
        }
    }

    fn free_node(&mut self, idx: u32) {
        self.nodes[idx as usize].height = -1;
        self.nodes[idx as usize].parent = NULL_NODE;
        self.nodes[idx as usize].left = NULL_NODE;
        self.nodes[idx as usize].right = NULL_NODE;
        self.free_list.push(idx);
    }

    /// Inserts a new collider with `tight_aabb` (automatically expanded by `fat_margin`).
    pub fn insert(&mut self, tight_aabb: B, handle: ColliderHandle) -> ProxyId {
        let fat = tight_aabb.expand(self.fat_margin);
        let leaf = self.alloc_node(fat, handle, 0);
        self.insert_leaf(leaf);
        self.leaf_count += 1;
        ProxyId(leaf)
    }

    /// Removes an existing proxy from the tree.
    pub fn remove(&mut self, proxy: ProxyId) {
        if !proxy.is_valid() {
            return;
        }
        let leaf = proxy.0;
        debug_assert!(self.nodes[leaf as usize].is_leaf());
        self.remove_leaf(leaf);
        self.free_node(leaf);
        self.leaf_count -= 1;
    }

    /// Updates a proxy with a new tight AABB. Returns `false` if the tight AABB still fits
    /// inside the existing fat AABB (zero tree mutation), or `true` if reinserted.
    pub fn update(&mut self, proxy: ProxyId, tight_aabb: B) -> bool {
        if !proxy.is_valid() {
            return false;
        }
        let leaf = proxy.0;
        if self.nodes[leaf as usize].aabb.contains_aabb(tight_aabb) {
            return false;
        }
        self.remove_leaf(leaf);
        self.nodes[leaf as usize].aabb = tight_aabb.expand(self.fat_margin);
        self.insert_leaf(leaf);
        true
    }

    /// Visits every leaf whose fat AABB intersects `query`.
    pub fn query_aabb<F: FnMut(ColliderHandle)>(&self, query: B, mut visit: F) {
        if self.root == NULL_NODE {
            return;
        }
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = self.root;
        sp += 1;
        let mut overflow = Vec::new();

        while sp > 0 || !overflow.is_empty() {
            let idx = if let Some(v) = overflow.pop() {
                v
            } else {
                sp -= 1;
                stack[sp]
            };
            let node = &self.nodes[idx as usize];
            if !node.aabb.intersects(query) {
                continue;
            }
            if node.is_leaf() {
                visit(node.handle);
            } else {
                if sp + 2 <= stack.len() {
                    stack[sp] = node.left;
                    stack[sp + 1] = node.right;
                    sp += 2;
                } else {
                    overflow.push(node.left);
                    overflow.push(node.right);
                }
            }
        }
    }

    /// Visits leaves intersected by `ray` within `max_dist`, traversing closer children first.
    /// `visit` receives `(handle, aabb_t_enter)` and returns the updated (possibly tightened) `max_dist`.
    pub fn query_ray<F: FnMut(ColliderHandle, f32) -> f32>(
        &self,
        ray: B::Ray,
        mut max_dist: f32,
        mut visit: F,
    ) {
        if self.root == NULL_NODE || max_dist < 0.0 {
            return;
        }
        let Some((root_t, _)) = self.nodes[self.root as usize].aabb.ray_intersect(ray, max_dist)
        else {
            return;
        };

        let mut stack = Vec::with_capacity(32);
        stack.push((self.root, root_t));

        while let Some((idx, node_t)) = stack.pop() {
            if node_t > max_dist {
                continue;
            }
            let node = &self.nodes[idx as usize];
            if node.is_leaf() {
                max_dist = visit(node.handle, node_t).min(max_dist);
                continue;
            }

            let hit_l = self.nodes[node.left as usize]
                .aabb
                .ray_intersect(ray, max_dist)
                .map(|(t, _)| t);
            let hit_r = self.nodes[node.right as usize]
                .aabb
                .ray_intersect(ray, max_dist)
                .map(|(t, _)| t);

            match (hit_l, hit_r) {
                (Some(tl), Some(tr)) => {
                    // Push farther child first so closer child is popped first.
                    if tl <= tr {
                        stack.push((node.right, tr));
                        stack.push((node.left, tl));
                    } else {
                        stack.push((node.left, tl));
                        stack.push((node.right, tr));
                    }
                }
                (Some(tl), None) => stack.push((node.left, tl)),
                (None, Some(tr)) => stack.push((node.right, tr)),
                (None, None) => {}
            }
        }
    }

    fn insert_leaf(&mut self, leaf: u32) {
        if self.root == NULL_NODE {
            self.root = leaf;
            self.nodes[leaf as usize].parent = NULL_NODE;
            return;
        }

        let leaf_aabb = self.nodes[leaf as usize].aabb;
        let mut index = self.root;
        while !self.nodes[index as usize].is_leaf() {
            let left = self.nodes[index as usize].left;
            let right = self.nodes[index as usize].right;
            let area = self.nodes[index as usize].aabb.cost();
            let combined_aabb = self.nodes[index as usize].aabb.union(leaf_aabb);
            let combined_area = combined_aabb.cost();

            let cost = 2.0 * combined_area;
            let inheritance_cost = 2.0 * (combined_area - area);

            let cost_left = {
                let l_node = &self.nodes[left as usize];
                let new_area = leaf_aabb.union(l_node.aabb).cost();
                if l_node.is_leaf() {
                    new_area + inheritance_cost
                } else {
                    (new_area - l_node.aabb.cost()) + inheritance_cost
                }
            };

            let cost_right = {
                let r_node = &self.nodes[right as usize];
                let new_area = leaf_aabb.union(r_node.aabb).cost();
                if r_node.is_leaf() {
                    new_area + inheritance_cost
                } else {
                    (new_area - r_node.aabb.cost()) + inheritance_cost
                }
            };

            if cost < cost_left && cost < cost_right {
                break;
            }
            index = if cost_left < cost_right { left } else { right };
        }

        let sibling = index;
        let old_parent = self.nodes[sibling as usize].parent;
        let new_parent_aabb = leaf_aabb.union(self.nodes[sibling as usize].aabb);
        let new_parent = self.alloc_node(
            new_parent_aabb,
            ColliderHandle::INVALID,
            self.nodes[sibling as usize].height + 1,
        );
        self.nodes[new_parent as usize].parent = old_parent;

        if old_parent != NULL_NODE {
            if self.nodes[old_parent as usize].left == sibling {
                self.nodes[old_parent as usize].left = new_parent;
            } else {
                self.nodes[old_parent as usize].right = new_parent;
            }
        } else {
            self.root = new_parent;
        }

        self.nodes[new_parent as usize].left = sibling;
        self.nodes[new_parent as usize].right = leaf;
        self.nodes[sibling as usize].parent = new_parent;
        self.nodes[leaf as usize].parent = new_parent;

        self.refit_ancestors(new_parent);
    }

    fn remove_leaf(&mut self, leaf: u32) {
        if leaf == self.root {
            self.root = NULL_NODE;
            return;
        }
        let parent = self.nodes[leaf as usize].parent;
        let grand_parent = self.nodes[parent as usize].parent;
        let sibling = if self.nodes[parent as usize].left == leaf {
            self.nodes[parent as usize].right
        } else {
            self.nodes[parent as usize].left
        };

        if grand_parent != NULL_NODE {
            if self.nodes[grand_parent as usize].left == parent {
                self.nodes[grand_parent as usize].left = sibling;
            } else {
                self.nodes[grand_parent as usize].right = sibling;
            }
            self.nodes[sibling as usize].parent = grand_parent;
            self.free_node(parent);
            self.refit_ancestors(grand_parent);
        } else {
            self.root = sibling;
            self.nodes[sibling as usize].parent = NULL_NODE;
            self.free_node(parent);
        }
    }

    fn refit_ancestors(&mut self, mut idx: u32) {
        while idx != NULL_NODE {
            idx = self.balance(idx);
            let left = self.nodes[idx as usize].left;
            let right = self.nodes[idx as usize].right;
            self.nodes[idx as usize].height =
                1 + self.nodes[left as usize].height.max(self.nodes[right as usize].height);
            self.nodes[idx as usize].aabb =
                self.nodes[left as usize].aabb.union(self.nodes[right as usize].aabb);
            idx = self.nodes[idx as usize].parent;
        }
    }

    fn balance(&mut self, ia: u32) -> u32 {
        if self.nodes[ia as usize].is_leaf() || self.nodes[ia as usize].height < 2 {
            return ia;
        }
        let ib = self.nodes[ia as usize].left;
        let ic = self.nodes[ia as usize].right;
        let balance = self.nodes[ic as usize].height - self.nodes[ib as usize].height;

        if balance > 1 {
            let id = self.nodes[ic as usize].left;
            let ie = self.nodes[ic as usize].right;
            let parent = self.nodes[ia as usize].parent;

            self.nodes[ic as usize].left = ia;
            self.nodes[ic as usize].parent = parent;
            self.nodes[ia as usize].parent = ic;

            if parent != NULL_NODE {
                if self.nodes[parent as usize].left == ia {
                    self.nodes[parent as usize].left = ic;
                } else {
                    self.nodes[parent as usize].right = ic;
                }
            } else {
                self.root = ic;
            }

            if self.nodes[id as usize].height > self.nodes[ie as usize].height {
                self.nodes[ic as usize].right = id;
                self.nodes[ia as usize].right = ie;
                self.nodes[ie as usize].parent = ia;
                self.nodes[ia as usize].aabb =
                    self.nodes[ib as usize].aabb.union(self.nodes[ie as usize].aabb);
                self.nodes[ic as usize].aabb =
                    self.nodes[ia as usize].aabb.union(self.nodes[id as usize].aabb);
                self.nodes[ia as usize].height =
                    1 + self.nodes[ib as usize].height.max(self.nodes[ie as usize].height);
                self.nodes[ic as usize].height =
                    1 + self.nodes[ia as usize].height.max(self.nodes[id as usize].height);
            } else {
                self.nodes[ic as usize].right = ie;
                self.nodes[ia as usize].right = id;
                self.nodes[id as usize].parent = ia;
                self.nodes[ia as usize].aabb =
                    self.nodes[ib as usize].aabb.union(self.nodes[id as usize].aabb);
                self.nodes[ic as usize].aabb =
                    self.nodes[ia as usize].aabb.union(self.nodes[ie as usize].aabb);
                self.nodes[ia as usize].height =
                    1 + self.nodes[ib as usize].height.max(self.nodes[id as usize].height);
                self.nodes[ic as usize].height =
                    1 + self.nodes[ia as usize].height.max(self.nodes[ie as usize].height);
            }
            return ic;
        }

        if balance < -1 {
            let id = self.nodes[ib as usize].left;
            let ie = self.nodes[ib as usize].right;
            let parent = self.nodes[ia as usize].parent;

            self.nodes[ib as usize].left = ia;
            self.nodes[ib as usize].parent = parent;
            self.nodes[ia as usize].parent = ib;

            if parent != NULL_NODE {
                if self.nodes[parent as usize].left == ia {
                    self.nodes[parent as usize].left = ib;
                } else {
                    self.nodes[parent as usize].right = ib;
                }
            } else {
                self.root = ib;
            }

            if self.nodes[id as usize].height > self.nodes[ie as usize].height {
                self.nodes[ib as usize].right = id;
                self.nodes[ia as usize].left = ie;
                self.nodes[ie as usize].parent = ia;
                self.nodes[ia as usize].aabb =
                    self.nodes[ic as usize].aabb.union(self.nodes[ie as usize].aabb);
                self.nodes[ib as usize].aabb =
                    self.nodes[ia as usize].aabb.union(self.nodes[id as usize].aabb);
                self.nodes[ia as usize].height =
                    1 + self.nodes[ic as usize].height.max(self.nodes[ie as usize].height);
                self.nodes[ib as usize].height =
                    1 + self.nodes[ia as usize].height.max(self.nodes[id as usize].height);
            } else {
                self.nodes[ib as usize].right = ie;
                self.nodes[ia as usize].left = id;
                self.nodes[id as usize].parent = ia;
                self.nodes[ia as usize].aabb =
                    self.nodes[ic as usize].aabb.union(self.nodes[id as usize].aabb);
                self.nodes[ib as usize].aabb =
                    self.nodes[ia as usize].aabb.union(self.nodes[ie as usize].aabb);
                self.nodes[ia as usize].height =
                    1 + self.nodes[ic as usize].height.max(self.nodes[id as usize].height);
                self.nodes[ib as usize].height =
                    1 + self.nodes[ia as usize].height.max(self.nodes[ie as usize].height);
            }
            return ib;
        }

        ia
    }
}
