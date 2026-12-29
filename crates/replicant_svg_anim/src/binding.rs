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

    /// Returns `true` if every component in the rig resolved cleanly with no errors.
    #[inline]
    #[must_use]
    pub fn is_healthy(&self) -> bool {
        self.diagnostics.is_empty()
    }

    /// Rebuilds the binding cache against `doc` at `svg_generation`, reusing internal capacity.
    ///
    /// - Scans `doc.nodes` directly to detect duplicate SVG `id`s accurately.
    /// - Missing or duplicate IDs fail closed (`node_index = None`) and emit diagnostics.
    /// - Computes and caches `W_i` and checked `W_i^-1` for every resolved component.
    pub fn rebuild(&mut self, rig: &SvgRigAsset, doc: &SvgDocument, svg_generation: u64) {
        self.bindings.clear();
        self.diagnostics.clear();
        self.bindings.reserve(rig.components.len());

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
    }
}
