//! Immutable authored rig configuration (`SvgRigAsset`), slots, skins, and sockets.

use std::collections::HashMap;
use std::fmt;

use glam::Vec2;
use replicant_svg::{SvgDocument, SvgNodeKind};
use serde::{Deserialize, Serialize};

use crate::ids::{ComponentId, SkinId, SlotId, SocketId, VariantId};

/// Current schema version for serialized `.svgrig.ron` assets.
pub const RIG_SCHEMA_VERSION: u32 = 1;

/// Linear RGBA color stored in `[r, g, b, a]` order (renderer-agnostic).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RgbaColor {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl RgbaColor {
    pub const WHITE: Self = Self {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    };

    #[inline]
    #[must_use]
    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    #[inline]
    #[must_use]
    pub const fn to_array(self) -> [f32; 4] {
        [self.r, self.g, self.b, self.a]
    }
}

impl Default for RgbaColor {
    fn default() -> Self {
        Self::WHITE
    }
}

/// 2D TRS transform in node-local coordinate space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transform2D {
    pub translation: Vec2,
    /// Rotation in radians around the component's node-local pivot.
    pub rotation: f32,
    /// Scale factor (defaults to `(1.0, 1.0)`).
    pub scale: Vec2,
}

impl Transform2D {
    pub const IDENTITY: Self = Self {
        translation: Vec2::ZERO,
        rotation: 0.0,
        scale: Vec2::ONE,
    };

    #[inline]
    #[must_use]
    pub const fn new(translation: Vec2, rotation: f32, scale: Vec2) -> Self {
        Self {
            translation,
            rotation,
            scale,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_translation(translation: Vec2) -> Self {
        Self {
            translation,
            rotation: 0.0,
            scale: Vec2::ONE,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_rotation(rotation: f32) -> Self {
        Self {
            translation: Vec2::ZERO,
            rotation,
            scale: Vec2::ONE,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_scale(scale: Vec2) -> Self {
        Self {
            translation: Vec2::ZERO,
            rotation: 0.0,
            scale,
        }
    }
}

impl Default for Transform2D {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Source-document binding from a rig component to an SVG node.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SvgNodeBinding {
    /// Binds to the unique SVG element with the given `id` attribute.
    BySvgId(String),
}

/// Labeled rig component mapped 1-to-1 to a single SVG node in v1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgRigComponent {
    /// Permanent rig-level identity referenced by clips, slots, skins, and sockets.
    pub id: ComponentId,
    /// Presentation-only animator display name.
    pub label: String,
    /// Source SVG document binding.
    pub binding: SvgNodeBinding,
    /// Rig hierarchy parent driving transform/visibility inheritance, editor nesting, and tag inheritance.
    #[serde(default)]
    pub parent: Option<ComponentId>,
    /// Rotation and scale pivot in **node-local** coordinate space.
    #[serde(default)]
    pub pivot: Vec2,
    /// Default visibility when no skin, runtime, or animation override is active.
    #[serde(default = "default_true")]
    pub default_visible: bool,
    /// Tags used for filtering and animation layer masks (e.g. `"upper_body"`, `"face"`).
    #[serde(default)]
    pub tags: Vec<String>,
}

const fn default_true() -> bool {
    true
}

/// A variant inside a mutually exclusive [`SvgSlot`], controlling one or more components.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SvgSlotVariant {
    pub id: VariantId,
    pub name: String,
    pub components: Vec<ComponentId>,
}

/// Mutually exclusive group of component sets (e.g. `Mouth`, `Weapon`, `LeftHand`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SvgSlot {
    pub id: SlotId,
    pub name: String,
    pub variants: Vec<SvgSlotVariant>,
    /// Default active variant (`None` means the entire slot is hidden by default).
    #[serde(default)]
    pub default_variant: Option<VariantId>,
}

impl SvgSlot {
    #[must_use]
    pub fn variant(&self, id: VariantId) -> Option<&SvgSlotVariant> {
        self.variants.iter().find(|v| v.id == id)
    }

    #[must_use]
    pub fn variant_by_name(&self, name: &str) -> Option<&SvgSlotVariant> {
        self.variants.iter().find(|v| v.name == name)
    }
}

/// Immutable deterministic skin preset specifying slot selections, visibility overrides, and tints.
///
/// Applying a skin resets all skin-layer values first so unspecified properties always
/// resolve to the rig defaults rather than inheriting state from a previous skin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgSkin {
    pub id: SkinId,
    pub name: String,
    #[serde(default)]
    pub slot_selections: Vec<(SlotId, Option<VariantId>)>,
    #[serde(default)]
    pub component_visibility: Vec<(ComponentId, bool)>,
    #[serde(default)]
    pub component_tints: Vec<(ComponentId, RgbaColor)>,
}

/// Visibility policy for an external modular SVG attached to an [`SvgSocket`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum AttachmentVisibilityPolicy {
    /// Hide the attachment when its socket component is hidden.
    #[default]
    FollowSocket,
    /// Attachment manages its own visibility independently of the socket component.
    Independent,
    /// Hide only if the socket component's SVG binding is unresolved.
    HideOnUnresolved,
}

/// Named attachment point on a rig component for mounting external modular SVGs or VFX.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgSocket {
    pub id: SocketId,
    pub name: String,
    pub component: ComponentId,
    #[serde(default)]
    pub local_offset: Transform2D,
}

/// Errors returned when serializing or deserializing [`SvgRigAsset`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RigIoError {
    Deserialize(String),
    Serialize(String),
    UnsupportedSchemaVersion { actual: u32, max_supported: u32 },
}

impl fmt::Display for RigIoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Deserialize(msg) => write!(f, "failed to deserialize SvgRigAsset: {msg}"),
            Self::Serialize(msg) => write!(f, "failed to serialize SvgRigAsset: {msg}"),
            Self::UnsupportedSchemaVersion {
                actual,
                max_supported,
            } => write!(
                f,
                "unsupported SvgRigAsset schema version {actual} (max supported: {max_supported})"
            ),
        }
    }
}

impl std::error::Error for RigIoError {}

/// Immutable authored rig configuration (`.svgrig.ron`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgRigAsset {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub name: String,
    /// Logical asset URI / path to the primary `.svg` artwork.
    pub primary_svg: String,
    #[serde(default)]
    pub components: Vec<SvgRigComponent>,
    #[serde(default)]
    pub slots: Vec<SvgSlot>,
    #[serde(default)]
    pub skins: Vec<SvgSkin>,
    #[serde(default)]
    pub sockets: Vec<SvgSocket>,
}

const fn default_schema_version() -> u32 {
    RIG_SCHEMA_VERSION
}

impl SvgRigAsset {
    #[must_use]
    pub fn new(name: impl Into<String>, primary_svg: impl Into<String>) -> Self {
        Self {
            schema_version: RIG_SCHEMA_VERSION,
            name: name.into(),
            primary_svg: primary_svg.into(),
            components: Vec::new(),
            slots: Vec::new(),
            skins: Vec::new(),
            sockets: Vec::new(),
        }
    }

    /// Auto-discovers labeled components, node-local pivots, and `slot:<slot>/<variant>`
    /// conventions from a parsed [`SvgDocument`].
    ///
    /// Conventions supported:
    /// - Any node with an `id` becomes an [`SvgRigComponent`] with `pivot` initialized to
    ///   its `local_bounds` center (or `Vec2::ZERO` if empty).
    /// - Nodes with `id` matching `pivot:<target_id>` set the node-local pivot of `<target_id>`
    ///   (converted into `<target_id>`'s local frame) and are hidden by default.
    /// - Nodes with `id` matching `slot:<slot_name>/<variant_name>` are automatically grouped
    ///   into a mutually exclusive [`SvgSlot`] with the first discovered variant as default.
    #[must_use]
    pub fn from_svg_document(
        name: impl Into<String>,
        primary_svg: impl Into<String>,
        doc: &SvgDocument,
    ) -> Self {
        let mut rig = Self::new(name, primary_svg);
        let rest_world = doc.compute_rest_world_transforms();

        // Map SVG node index -> assigned ComponentId so we can wire organizational parents.
        let mut node_to_comp: HashMap<u32, ComponentId> = HashMap::new();
        // Track pending `pivot:<target_id>` helpers as (target_svg_id, doc_space_center).
        let mut pivot_helpers: Vec<(String, Vec2, ComponentId)> = Vec::new();
        // Track discovered slots: slot_name -> (SlotId, Vec<(variant_name, ComponentId)>).
        let mut slot_order: Vec<String> = Vec::new();
        let mut slot_entries: HashMap<String, Vec<(String, ComponentId)>> = HashMap::new();

        let mut next_comp_id = 1u32;

        for (idx, node) in doc.nodes.iter().enumerate() {
            let Some(ref svg_id) = node.id else {
                continue;
            };
            if svg_id.is_empty() {
                continue;
            }

            let comp_id = ComponentId::new(next_comp_id);
            next_comp_id += 1;

            // Walk SVG ancestors to find the nearest ancestor that was assigned a ComponentId.
            let mut parent_comp = None;
            let mut cur_parent = node.parent;
            while let Some(p_idx) = cur_parent {
                if let Some(&p_cid) = node_to_comp.get(&p_idx) {
                    parent_comp = Some(p_cid);
                    break;
                }
                cur_parent = doc.nodes.get(p_idx as usize).and_then(|n| n.parent);
            }

            let local_pivot = if !node.local_bounds.is_empty() {
                (node.local_bounds.min + node.local_bounds.max) * 0.5
            } else {
                Vec2::ZERO
            };

            let mut default_visible = node.visible;
            let xml_label = node
                .label
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let mut label = xml_label.unwrap_or(svg_id).to_string();

            if let Some(target_id) = svg_id.strip_prefix("pivot:") {
                if !target_id.is_empty() {
                    let doc_center = rest_world[idx].transform_point2(local_pivot);
                    pivot_helpers.push((target_id.to_string(), doc_center, comp_id));
                    default_visible = false;
                }
            } else if let Some(rest) = svg_id.strip_prefix("slot:")
                && let Some((slot_name, variant_name)) = rest.split_once('/')
                && !slot_name.is_empty()
                && !variant_name.is_empty()
            {
                label = match xml_label {
                    Some(lbl) if lbl != svg_id => {
                        lbl.strip_prefix("slot:").unwrap_or(lbl).to_string()
                    }
                    _ => format!("{slot_name}/{variant_name}"),
                };
                if !slot_entries.contains_key(slot_name) {
                    slot_order.push(slot_name.to_string());
                }
                slot_entries
                    .entry(slot_name.to_string())
                    .or_default()
                    .push((variant_name.to_string(), comp_id));
            }

            let _is_group = matches!(node.kind, SvgNodeKind::Group { .. });
            rig.components.push(SvgRigComponent {
                id: comp_id,
                label,
                binding: SvgNodeBinding::BySvgId(svg_id.clone()),
                parent: parent_comp,
                pivot: local_pivot,
                default_visible,
                tags: Vec::new(),
            });
            node_to_comp.insert(idx as u32, comp_id);
        }

        // Apply `pivot:<target_id>` helpers into the target component's node-local space.
        for (target_svg_id, doc_center, _helper_cid) in pivot_helpers {
            if let Some(target_node_idx) = doc.node_index(&target_svg_id)
                && let Some(inv_w) = crate::transform::invert_affine2_checked(
                    rest_world[target_node_idx as usize],
                )
                && let Some(comp) = rig.components.iter_mut().find(|c| {
                    matches!(&c.binding, SvgNodeBinding::BySvgId(id) if id == &target_svg_id)
                })
            {
                comp.pivot = inv_w.transform_point2(doc_center);
            }
        }

        // Materialize discovered slots in deterministic encounter order.
        for (s_i, slot_name) in slot_order.into_iter().enumerate() {
            let slot_id = SlotId::new((s_i + 1) as u32);
            let entries = slot_entries.remove(&slot_name).unwrap_or_default();

            let mut variant_order: Vec<String> = Vec::new();
            let mut variant_comps: HashMap<String, Vec<ComponentId>> = HashMap::new();
            for (v_name, cid) in entries {
                if !variant_comps.contains_key(&v_name) {
                    variant_order.push(v_name.clone());
                }
                variant_comps.entry(v_name).or_default().push(cid);
            }

            let mut variants = Vec::with_capacity(variant_order.len());
            for (v_i, v_name) in variant_order.into_iter().enumerate() {
                let vid = VariantId::new((v_i + 1) as u32);
                let components = variant_comps.remove(&v_name).unwrap_or_default();
                variants.push(SvgSlotVariant {
                    id: vid,
                    name: v_name,
                    components,
                });
            }

            let default_variant = variants.first().map(|v| v.id);
            rig.slots.push(SvgSlot {
                id: slot_id,
                name: slot_name,
                variants,
                default_variant,
            });
        }

        rig
    }

    /// Reconciles an existing rig against a newly parsed [`SvgDocument`]:
    /// - Updates any component whose `label` still equals its raw XML `id` to the node's
    ///   human-readable SVG label (`inkscape:label` / `data-name`) when present, preserving
    ///   any user-customized labels.
    /// - Appends newly added `id`-bearing SVG nodes in painter's order with their SVG parent
    ///   and label, preserving all existing `ComponentId`s, reparented hierarchy, pivots, and clips.
    ///
    /// Returns `(updated_labels, added_components)`.
    pub fn sync_from_svg_document(&mut self, doc: &SvgDocument) -> (usize, usize) {
        let mut updated_labels = 0usize;
        let mut added_components = 0usize;

        let mut existing_by_svg_id: HashMap<String, ComponentId> =
            HashMap::with_capacity(self.components.len());
        let mut node_to_comp: HashMap<u32, ComponentId> =
            HashMap::with_capacity(self.components.len());

        for comp in &mut self.components {
            let SvgNodeBinding::BySvgId(ref svg_id) = comp.binding;
            existing_by_svg_id.insert(svg_id.clone(), comp.id);
            if let Some(node_idx) = doc.node_index(svg_id) {
                node_to_comp.insert(node_idx, comp.id);
                let xml_label = doc.nodes[node_idx as usize]
                    .label
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if let Some(lbl) = xml_label {
                    let target_label = if svg_id.starts_with("slot:") {
                        lbl.strip_prefix("slot:").unwrap_or(lbl)
                    } else {
                        lbl
                    };
                    if comp.label == *svg_id && target_label != comp.label {
                        comp.label = target_label.to_string();
                        updated_labels += 1;
                    }
                }
            }
        }

        let mut next_comp_id = self
            .components
            .iter()
            .map(|c| c.id.raw())
            .max()
            .unwrap_or(0)
            .saturating_add(1);

        let mut last_seen_comp: Option<ComponentId> = None;

        for (idx, node) in doc.nodes.iter().enumerate() {
            let Some(ref svg_id) = node.id else {
                continue;
            };
            if svg_id.is_empty() {
                continue;
            }
            if let Some(&existing_cid) = existing_by_svg_id.get(svg_id) {
                last_seen_comp = Some(existing_cid);
                continue;
            }

            let comp_id = ComponentId::new(next_comp_id);
            next_comp_id = next_comp_id.saturating_add(1);

            let mut parent_comp = None;
            let mut cur_parent = node.parent;
            while let Some(p_idx) = cur_parent {
                if let Some(&p_cid) = node_to_comp.get(&p_idx) {
                    parent_comp = Some(p_cid);
                    break;
                }
                cur_parent = doc.nodes.get(p_idx as usize).and_then(|n| n.parent);
            }

            let local_pivot = if !node.local_bounds.is_empty() {
                (node.local_bounds.min + node.local_bounds.max) * 0.5
            } else {
                Vec2::ZERO
            };
            let xml_label = node
                .label
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let mut default_visible = node.visible;
            let label = if svg_id.starts_with("pivot:") {
                default_visible = false;
                xml_label.unwrap_or(svg_id).to_string()
            } else if let Some(rest) = svg_id.strip_prefix("slot:")
                && let Some((slot_name, variant_name)) = rest.split_once('/')
                && !slot_name.is_empty()
                && !variant_name.is_empty()
            {
                match xml_label {
                    Some(lbl) if lbl != svg_id => {
                        lbl.strip_prefix("slot:").unwrap_or(lbl).to_string()
                    }
                    _ => format!("{slot_name}/{variant_name}"),
                }
            } else {
                xml_label.unwrap_or(svg_id).to_string()
            };

            let new_comp = SvgRigComponent {
                id: comp_id,
                label,
                binding: SvgNodeBinding::BySvgId(svg_id.clone()),
                parent: parent_comp,
                pivot: local_pivot,
                default_visible,
                tags: Vec::new(),
            };

            // Insert right after the nearest preceding bound SVG component to preserve painter's order.
            let insert_pos = last_seen_comp
                .and_then(|prev_cid| self.component_index(prev_cid))
                .map_or(0, |pos| pos + 1);
            self.components.insert(insert_pos, new_comp);

            node_to_comp.insert(idx as u32, comp_id);
            existing_by_svg_id.insert(svg_id.clone(), comp_id);
            last_seen_comp = Some(comp_id);
            added_components += 1;
        }

        // Keep bound components ordered in live SVG painter's order so the outliner matches
        // the current SVG document after layer reordering in Inkscape; unbound/missing
        // components remain at the end in their relative order.
        self.components.sort_by_key(|comp| {
            let SvgNodeBinding::BySvgId(ref svg_id) = comp.binding;
            doc.node_index(svg_id).unwrap_or(u32::MAX)
        });

        (updated_labels, added_components)
    }

    /// Removes `comp_id` from the rig, reparenting any direct children to the removed
    /// component's parent and pruning dangling references in slots, skins, and sockets.
    pub fn remove_component(&mut self, comp_id: ComponentId) -> bool {
        let Some(pos) = self.component_index(comp_id) else {
            return false;
        };
        let removed_parent = self.components[pos].parent;
        self.components.remove(pos);

        for child in &mut self.components {
            if child.parent == Some(comp_id) {
                child.parent = removed_parent;
            }
        }
        for slot in &mut self.slots {
            for variant in &mut slot.variants {
                variant.components.retain(|&id| id != comp_id);
            }
        }
        for skin in &mut self.skins {
            skin.component_visibility.retain(|&(id, _)| id != comp_id);
            skin.component_tints.retain(|&(id, _)| id != comp_id);
        }
        self.sockets.retain(|s| s.component != comp_id);
        true
    }

    #[must_use]
    pub fn component_index(&self, id: ComponentId) -> Option<usize> {
        self.components.iter().position(|c| c.id == id)
    }

    #[must_use]
    pub fn component(&self, id: ComponentId) -> Option<&SvgRigComponent> {
        self.components.iter().find(|c| c.id == id)
    }

    #[must_use]
    pub fn component_by_label(&self, label: &str) -> Option<&SvgRigComponent> {
        self.components.iter().find(|c| c.label == label)
    }

    #[must_use]
    pub fn slot_index(&self, id: SlotId) -> Option<usize> {
        self.slots.iter().position(|s| s.id == id)
    }

    #[must_use]
    pub fn slot(&self, id: SlotId) -> Option<&SvgSlot> {
        self.slots.iter().find(|s| s.id == id)
    }

    #[must_use]
    pub fn slot_by_name(&self, name: &str) -> Option<&SvgSlot> {
        self.slots.iter().find(|s| s.name == name)
    }

    #[must_use]
    pub fn skin(&self, id: SkinId) -> Option<&SvgSkin> {
        self.skins.iter().find(|s| s.id == id)
    }

    #[must_use]
    pub fn skin_by_name(&self, name: &str) -> Option<&SvgSkin> {
        self.skins.iter().find(|s| s.name == name)
    }

    #[must_use]
    pub fn socket(&self, id: SocketId) -> Option<&SvgSocket> {
        self.sockets.iter().find(|s| s.id == id)
    }

    #[must_use]
    pub fn socket_by_name(&self, name: &str) -> Option<&SvgSocket> {
        self.sockets.iter().find(|s| s.name == name)
    }

    /// Serializes this rig asset to pretty-printed RON.
    pub fn to_ron_string(&self) -> Result<String, RigIoError> {
        let pretty = ron::ser::PrettyConfig::new()
            .depth_limit(4)
            .separate_tuple_members(true)
            .enumerate_arrays(false);
        ron::ser::to_string_pretty(self, pretty)
            .map_err(|err| RigIoError::Serialize(err.to_string()))
    }

    /// Deserializes a rig asset from RON and verifies `schema_version`.
    pub fn from_ron_str(input: &str) -> Result<Self, RigIoError> {
        let rig: Self =
            ron::from_str(input).map_err(|err| RigIoError::Deserialize(err.to_string()))?;
        if rig.schema_version == 0 || rig.schema_version > RIG_SCHEMA_VERSION {
            return Err(RigIoError::UnsupportedSchemaVersion {
                actual: rig.schema_version,
                max_supported: RIG_SCHEMA_VERSION,
            });
        }
        Ok(rig)
    }
}
