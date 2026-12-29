//! Rig, slot, skin, and socket structural validation.

use std::collections::{HashMap, HashSet};

use replicant_svg::SvgDocument;
use serde::{Deserialize, Serialize};

use crate::ids::{ComponentId, SkinId, SlotId, SocketId, VariantId};
use crate::rig::{RIG_SCHEMA_VERSION, SvgNodeBinding, SvgRigAsset};

/// Severity of a [`RigValidationDiagnostic`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RigDiagnosticSeverity {
    Error,
    Warning,
    Info,
}

/// Structural validation issue detected on an [`SvgRigAsset`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RigValidationDiagnostic {
    UnsupportedSchemaVersion {
        actual: u32,
        max_supported: u32,
    },
    DuplicateComponentId(ComponentId),
    MissingParentComponent {
        component: ComponentId,
        parent: ComponentId,
    },
    ComponentParentCycle {
        component: ComponentId,
    },
    DuplicateSlotId(SlotId),
    DuplicateVariantId {
        slot: SlotId,
        variant: VariantId,
    },
    MissingSlotVariantComponent {
        slot: SlotId,
        variant: VariantId,
        component: ComponentId,
    },
    ComponentInMultipleSlots {
        component: ComponentId,
        first_slot: SlotId,
        second_slot: SlotId,
    },
    InvalidDefaultVariant {
        slot: SlotId,
        variant: VariantId,
    },
    NestedSlotConflict {
        outer_slot: SlotId,
        inner_slot: SlotId,
        outer_component: ComponentId,
        inner_component: ComponentId,
    },
    DuplicateSkinId(SkinId),
    SkinMissingSlot {
        skin: SkinId,
        slot: SlotId,
    },
    SkinMissingVariant {
        skin: SkinId,
        slot: SlotId,
        variant: VariantId,
    },
    SkinMissingComponent {
        skin: SkinId,
        component: ComponentId,
    },
    DuplicateSocketId(SocketId),
    SocketMissingComponent {
        socket: SocketId,
        component: ComponentId,
    },
}

impl RigValidationDiagnostic {
    #[must_use]
    pub const fn severity(&self) -> RigDiagnosticSeverity {
        match self {
            Self::NestedSlotConflict { .. } => RigDiagnosticSeverity::Warning,
            _ => RigDiagnosticSeverity::Error,
        }
    }
}

/// Validates internal rig consistency (components, slots, skins, sockets).
#[must_use]
pub fn validate_rig(rig: &SvgRigAsset) -> Vec<RigValidationDiagnostic> {
    validate_rig_internal(rig, None)
}

/// Validates internal rig consistency AND checks nested slot conflicts against
/// the actual SVG document hierarchy.
#[must_use]
pub fn validate_rig_with_document(
    rig: &SvgRigAsset,
    doc: &SvgDocument,
) -> Vec<RigValidationDiagnostic> {
    validate_rig_internal(rig, Some(doc))
}

fn validate_rig_internal(
    rig: &SvgRigAsset,
    doc: Option<&SvgDocument>,
) -> Vec<RigValidationDiagnostic> {
    let mut diags = Vec::new();

    if rig.schema_version == 0 || rig.schema_version > RIG_SCHEMA_VERSION {
        diags.push(RigValidationDiagnostic::UnsupportedSchemaVersion {
            actual: rig.schema_version,
            max_supported: RIG_SCHEMA_VERSION,
        });
    }

    // 1. Components: unique IDs, valid parent references, acyclic parent chain.
    let mut comp_ids: HashSet<ComponentId> = HashSet::with_capacity(rig.components.len());
    let mut comp_parent: HashMap<ComponentId, Option<ComponentId>> =
        HashMap::with_capacity(rig.components.len());

    for comp in &rig.components {
        if !comp_ids.insert(comp.id) {
            diags.push(RigValidationDiagnostic::DuplicateComponentId(comp.id));
        } else {
            comp_parent.insert(comp.id, comp.parent);
        }
    }

    for comp in &rig.components {
        if let Some(parent) = comp.parent
            && !comp_ids.contains(&parent)
        {
            diags.push(RigValidationDiagnostic::MissingParentComponent {
                component: comp.id,
                parent,
            });
        }
    }

    // Cycle detection on organizational parent chain.
    for comp in &rig.components {
        let mut visited: HashSet<ComponentId> = HashSet::new();
        visited.insert(comp.id);
        let mut cur = comp.parent;
        while let Some(p) = cur {
            if !visited.insert(p) {
                diags.push(RigValidationDiagnostic::ComponentParentCycle { component: comp.id });
                break;
            }
            cur = comp_parent.get(&p).copied().flatten();
        }
    }

    // 2. Slots: unique slot IDs, unique variant IDs, valid component refs,
    //    disjoint component ownership across slots, valid default_variant.
    let mut slot_ids: HashSet<SlotId> = HashSet::with_capacity(rig.slots.len());
    let mut slot_variants_map: HashMap<SlotId, HashSet<VariantId>> =
        HashMap::with_capacity(rig.slots.len());
    let mut comp_owner_slot: HashMap<ComponentId, SlotId> = HashMap::new();

    for slot in &rig.slots {
        if !slot_ids.insert(slot.id) {
            diags.push(RigValidationDiagnostic::DuplicateSlotId(slot.id));
        }

        let mut variant_ids: HashSet<VariantId> = HashSet::with_capacity(slot.variants.len());
        for variant in &slot.variants {
            if !variant_ids.insert(variant.id) {
                diags.push(RigValidationDiagnostic::DuplicateVariantId {
                    slot: slot.id,
                    variant: variant.id,
                });
            }

            for &cid in &variant.components {
                if !comp_ids.contains(&cid) {
                    diags.push(RigValidationDiagnostic::MissingSlotVariantComponent {
                        slot: slot.id,
                        variant: variant.id,
                        component: cid,
                    });
                    continue;
                }
                if let Some(&first_slot) = comp_owner_slot.get(&cid) {
                    if first_slot != slot.id {
                        diags.push(RigValidationDiagnostic::ComponentInMultipleSlots {
                            component: cid,
                            first_slot,
                            second_slot: slot.id,
                        });
                    }
                } else {
                    comp_owner_slot.insert(cid, slot.id);
                }
            }
        }

        if let Some(def_vid) = slot.default_variant
            && !variant_ids.contains(&def_vid)
        {
            diags.push(RigValidationDiagnostic::InvalidDefaultVariant {
                slot: slot.id,
                variant: def_vid,
            });
        }

        slot_variants_map.insert(slot.id, variant_ids);
    }

    // 3. Nested slot conflicts (organizational parent chain + optional SVG hierarchy).
    let mut reported_nested: HashSet<(SlotId, SlotId, ComponentId, ComponentId)> = HashSet::new();

    for (&inner_cid, &inner_slot) in &comp_owner_slot {
        let mut cur = comp_parent.get(&inner_cid).copied().flatten();
        let mut guard = 0usize;
        while let Some(anc_cid) = cur {
            guard += 1;
            if guard > rig.components.len() {
                break;
            }
            if let Some(&outer_slot) = comp_owner_slot.get(&anc_cid)
                && outer_slot != inner_slot
                && reported_nested.insert((outer_slot, inner_slot, anc_cid, inner_cid))
            {
                diags.push(RigValidationDiagnostic::NestedSlotConflict {
                    outer_slot,
                    inner_slot,
                    outer_component: anc_cid,
                    inner_component: inner_cid,
                });
            }
            cur = comp_parent.get(&anc_cid).copied().flatten();
        }
    }

    if let Some(svg_doc) = doc {
        let mut node_to_owned: HashMap<u32, (ComponentId, SlotId)> = HashMap::new();
        for comp in &rig.components {
            if let Some(&slot_id) = comp_owner_slot.get(&comp.id) {
                let SvgNodeBinding::BySvgId(ref svg_id) = comp.binding;
                if let Some(node_idx) = svg_doc.node_index(svg_id) {
                    node_to_owned.insert(node_idx, (comp.id, slot_id));
                }
            }
        }

        for (&node_idx, &(inner_cid, inner_slot)) in &node_to_owned {
            let mut cur = svg_doc.nodes.get(node_idx as usize).and_then(|n| n.parent);
            while let Some(p_idx) = cur {
                if let Some(&(outer_cid, outer_slot)) = node_to_owned.get(&p_idx)
                    && outer_slot != inner_slot
                    && reported_nested.insert((outer_slot, inner_slot, outer_cid, inner_cid))
                {
                    diags.push(RigValidationDiagnostic::NestedSlotConflict {
                        outer_slot,
                        inner_slot,
                        outer_component: outer_cid,
                        inner_component: inner_cid,
                    });
                }
                cur = svg_doc.nodes.get(p_idx as usize).and_then(|n| n.parent);
            }
        }
    }

    // 4. Skins: unique skin IDs, valid slot/variant/component references.
    let mut skin_ids: HashSet<SkinId> = HashSet::with_capacity(rig.skins.len());
    for skin in &rig.skins {
        if !skin_ids.insert(skin.id) {
            diags.push(RigValidationDiagnostic::DuplicateSkinId(skin.id));
        }

        for &(slot_id, maybe_vid) in &skin.slot_selections {
            match slot_variants_map.get(&slot_id) {
                None => diags.push(RigValidationDiagnostic::SkinMissingSlot {
                    skin: skin.id,
                    slot: slot_id,
                }),
                Some(variants) => {
                    if let Some(vid) = maybe_vid
                        && !variants.contains(&vid)
                    {
                        diags.push(RigValidationDiagnostic::SkinMissingVariant {
                            skin: skin.id,
                            slot: slot_id,
                            variant: vid,
                        });
                    }
                }
            }
        }

        for &(cid, _) in &skin.component_visibility {
            if !comp_ids.contains(&cid) {
                diags.push(RigValidationDiagnostic::SkinMissingComponent {
                    skin: skin.id,
                    component: cid,
                });
            }
        }

        for &(cid, _) in &skin.component_tints {
            if !comp_ids.contains(&cid) {
                diags.push(RigValidationDiagnostic::SkinMissingComponent {
                    skin: skin.id,
                    component: cid,
                });
            }
        }
    }

    // 5. Sockets: unique socket IDs, valid component references.
    let mut socket_ids: HashSet<SocketId> = HashSet::with_capacity(rig.sockets.len());
    for socket in &rig.sockets {
        if !socket_ids.insert(socket.id) {
            diags.push(RigValidationDiagnostic::DuplicateSocketId(socket.id));
        }
        if !comp_ids.contains(&socket.component) {
            diags.push(RigValidationDiagnostic::SocketMissingComponent {
                socket: socket.id,
                component: socket.component,
            });
        }
    }

    diags
}
