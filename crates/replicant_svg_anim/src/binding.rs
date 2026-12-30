//! Generation-keyed SVG node binding cache and hot-reload diagnostics.
//!
//! Resolves stable [`ComponentId`]s via [`SvgNodeBinding`] against a specific
//! `SvgAsset::generation()` without ever persisting raw `node_index` values in
//! authored assets or silently falling back to positional indices.

use std::collections::HashMap;

use glam::Affine2;
use replicant_svg::{SvgDocument, SvgNodeKind};
use serde::{Deserialize, Serialize};

use crate::ids::ComponentId;
use crate::rig::{SvgNodeBinding, SvgRigAsset};
use crate::transform::invert_affine2_checked;

/// Diagnostic emitted when resolving rig component bindings against an [`SvgDocument`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RigBindingDiagnostic {
    /// The target SVG `id` does not exist in the current document generation.
    MissingSvgId {
        component: ComponentId,
        svg_id: String,
    },
    /// Multiple nodes in the SVG document share the same `id` (fail-closed: unbound).
    DuplicateSvgId {
        component: ComponentId,
        svg_id: String,
        occurrences: u32,
    },
    /// The bound node has a singular authored rest world transform (cannot invert `W_i`).
    SingularRestTransform {
        component: ComponentId,
        node_index: u32,
    },
    /// Informational diagnostic: a rig component that has logical children bound to a leaf path.
    GroupBecameLeafPath {
        component: ComponentId,
        node_index: u32,
    },
}

impl RigBindingDiagnostic {
    /// Returns `true` for binding errors (`MissingSvgId`, `DuplicateSvgId`, `SingularRestTransform`),
    /// and `false` for informational diagnostics (`GroupBecameLeafPath`).
    #[inline]
    #[must_use]
    pub const fn is_error(&self) -> bool {
        !matches!(self, Self::GroupBecameLeafPath { .. })
    }
}

/// Cached per-component resolution against a specific `SvgAsset` generation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedComponentBinding {
    /// Resolved pre-order index inside `SvgDocument::nodes`, or `None` if unbound/ambiguous.
    pub node_index: Option<u32>,
    /// Authored rest world transform `W_i = rest_world[node_index]`.
    pub rest_world: Affine2,
    /// Checked inverse `W_i^-1` for conjugating node-local animation transforms.
    pub rest_world_inv: Option<Affine2>,
    /// Whether the bound SVG node is a `<g>` group.
    pub is_group: bool,
}

impl Default for ResolvedComponentBinding {
    fn default() -> Self {
        Self {
            node_index: None,
            rest_world: Affine2::IDENTITY,
            rest_world_inv: Some(Affine2::IDENTITY),
            is_group: false,
        }
    }
}

/// Generation-tracked binding cache mapping `rig.components[i]` -> [`ResolvedComponentBinding`].
#[derive(Debug, Clone, Default)]
pub struct ResolvedRigCache {
    /// `SvgAsset::generation()` this cache was built for (`0` = uninitialized / invalidated).
    pub svg_generation: u64,
    /// Dense-indexed parallel to `SvgRigAsset::components`.
    pub bindings: Vec<ResolvedComponentBinding>,
    /// Nearest bound SVG ancestor's dense component index for each component (`None` if root).
    pub svg_parent_comp: Vec<Option<usize>>,
    /// Topological evaluation order of dense component indices (`rig.components[i].parent` before child).
    pub rig_topo_order: Vec<usize>,
    /// Diagnostics emitted during the most recent rebuild.
    pub diagnostics: Vec<RigBindingDiagnostic>,
}

impl ResolvedRigCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if this cache is already valid for `svg_generation` (`> 0`).
    #[inline]
    #[must_use]
    pub const fn is_valid_for(&self, svg_generation: u64) -> bool {
        svg_generation != 0 && self.svg_generation == svg_generation
    }

    /// Forces a rebuild on the next sync (e.g. when the `Handle<SvgAsset>` changes).
    #[inline]
    pub fn invalidate(&mut self) {
        self.svg_generation = 0;
    }

    /// Returns the resolved `node_index` for dense component index `component_idx`.
    #[inline]
    #[must_use]
    pub fn node_index(&self, component_idx: usize) -> Option<u32> {
        self.bindings.get(component_idx).and_then(|b| b.node_index)
    }

    /// Returns `true` if every component in the rig resolved cleanly with no binding errors.
    #[inline]
    #[must_use]
    pub fn is_healthy(&self) -> bool {
        !self.diagnostics.iter().any(RigBindingDiagnostic::is_error)
    }

    /// Rebuilds the binding cache against `doc` at `svg_generation`, reusing internal capacity.
    ///
    /// - Scans `doc.nodes` directly to detect duplicate SVG `id`s accurately.
    /// - Missing or duplicate IDs fail closed (`node_index = None`) and emit diagnostics.
    /// - Computes and caches `W_i`, checked `W_i^-1`, nearest bound SVG ancestor component,
    ///   and topological rig evaluation order.
    pub fn rebuild(&mut self, rig: &SvgRigAsset, doc: &SvgDocument, svg_generation: u64) {
        self.bindings.clear();
        self.svg_parent_comp.clear();
        self.rig_topo_order.clear();
        self.diagnostics.clear();
        self.bindings.reserve(rig.components.len());
        self.svg_parent_comp.reserve(rig.components.len());
        self.rig_topo_order.reserve(rig.components.len());

        // Scan document nodes once to detect both presence and duplicate IDs.
        let mut id_counts: HashMap<&str, (u32, u32)> = HashMap::with_capacity(doc.nodes.len());
        for (idx, node) in doc.nodes.iter().enumerate() {
            if let Some(ref id) = node.id
                && !id.is_empty()
            {
                id_counts
                    .entry(id.as_str())
                    .and_modify(|entry| entry.1 += 1)
                    .or_insert((idx as u32, 1));
            }
        }

        // Precompute which rig components have logical children (for GroupBecameLeafPath check).
        let mut has_rig_children = vec![false; rig.components.len()];
        for comp in &rig.components {
            if let Some(parent_id) = comp.parent
                && let Some(p_idx) = rig.component_index(parent_id)
            {
                has_rig_children[p_idx] = true;
            }
        }

        let rest_world = doc.compute_rest_world_transforms();

        for (comp_idx, comp) in rig.components.iter().enumerate() {
            let SvgNodeBinding::BySvgId(ref svg_id) = comp.binding;

            match id_counts.get(svg_id.as_str()).copied() {
                None => {
                    self.diagnostics.push(RigBindingDiagnostic::MissingSvgId {
                        component: comp.id,
                        svg_id: svg_id.clone(),
                    });
                    self.bindings.push(ResolvedComponentBinding::default());
                }
                Some((_, count)) if count > 1 => {
                    self.diagnostics.push(RigBindingDiagnostic::DuplicateSvgId {
                        component: comp.id,
                        svg_id: svg_id.clone(),
                        occurrences: count,
                    });
                    self.bindings.push(ResolvedComponentBinding::default());
                }
                Some((node_idx, _)) => {
                    let w = rest_world[node_idx as usize];
                    let w_inv = invert_affine2_checked(w);
                    if w_inv.is_none() {
                        self.diagnostics
                            .push(RigBindingDiagnostic::SingularRestTransform {
                                component: comp.id,
                                node_index: node_idx,
                            });
                    }
                    let is_group = matches!(
                        doc.nodes[node_idx as usize].kind,
                        SvgNodeKind::Group { .. }
                    );
                    if !is_group && has_rig_children[comp_idx] {
                        self.diagnostics
                            .push(RigBindingDiagnostic::GroupBecameLeafPath {
                                component: comp.id,
                                node_index: node_idx,
                            });
                    }
                    self.bindings.push(ResolvedComponentBinding {
                        node_index: Some(node_idx),
                        rest_world: w,
                        rest_world_inv: w_inv,
                        is_group,
                    });
                }
            }
        }

        self.svg_generation = svg_generation;

        // Map SVG node_index -> dense component index for nearest bound SVG ancestor lookup.
        let mut node_to_comp: Vec<Option<usize>> = vec![None; doc.nodes.len()];
        for (c_idx, binding) in self.bindings.iter().enumerate() {
            if let Some(n_idx) = binding.node_index
                && let Some(slot) = node_to_comp.get_mut(n_idx as usize)
            {
                *slot = Some(c_idx);
            }
        }

        for binding in &self.bindings {
            let mut svg_anc = None;
            if let Some(n_idx) = binding.node_index {
                let mut cur = doc.nodes.get(n_idx as usize).and_then(|n| n.parent);
                while let Some(p_idx) = cur {
                    if let Some(anc_comp) = node_to_comp.get(p_idx as usize).copied().flatten() {
                        svg_anc = Some(anc_comp);
                        break;
                    }
                    cur = doc.nodes.get(p_idx as usize).and_then(|n| n.parent);
                }
            }
            self.svg_parent_comp.push(svg_anc);
        }

        // Compute cycle-safe topological order of rig components (parent before child).
        let comp_count = rig.components.len();
        let parent_indices: Vec<Option<usize>> = rig
            .components
            .iter()
            .map(|c| c.parent.and_then(|pid| rig.component_index(pid)))
            .collect();
        // 0 = unvisited, 1 = visiting (on stack), 2 = visited.
        let mut visit_state = vec![0u8; comp_count];
        for start in 0..comp_count {
            if visit_state[start] != 0 {
                continue;
            }
            let mut chain = Vec::new();
            let mut cur = Some(start);
            while let Some(idx) = cur {
                if visit_state[idx] != 0 {
                    break;
                }
                visit_state[idx] = 1;
                chain.push(idx);
                cur = parent_indices[idx];
            }
            while let Some(idx) = chain.pop() {
                visit_state[idx] = 2;
                self.rig_topo_order.push(idx);
            }
        }
    }
}
