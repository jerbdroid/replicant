//! Versioned [`SceneDocument`] schema and RON wire codec.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::entity_map::SceneEntityId;
use super::error::SceneError;
use super::value::SceneValue;

/// Current scene document schema version.
pub const SCENE_FORMAT_VERSION: u32 = 1;

/// Per-node override applied when instantiating a [`PrefabRef`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefabNodeOverride {
    /// Path of [`SceneEntityId`]s targeting a node inside the prefab
    /// (1 element = direct child/root in the prefab; 2+ elements = node inside a nested prefab).
    pub target: Vec<SceneEntityId>,
    /// Field-level component patches merged onto the base component via [`SceneValue::merge_patch`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub set: BTreeMap<String, SceneValue>,
    /// Canonical component type names removed from the target entity.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remove: Vec<String>,
}

impl PrefabNodeOverride {
    #[must_use]
    pub fn new(target: Vec<SceneEntityId>) -> Self {
        Self {
            target,
            set: BTreeMap::new(),
            remove: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_set(mut self, type_name: impl Into<String>, patch: SceneValue) -> Self {
        self.set.insert(type_name.into(), patch);
        self
    }

    #[must_use]
    pub fn with_remove(mut self, type_name: impl Into<String>) -> Self {
        self.remove.push(type_name.into());
        self
    }
}

/// Reference to a reusable [`PrefabDocument`] asset with optional per-node overrides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefabRef {
    /// Logical or relative path to a `.rprefab` / `.rprefab.ron` asset.
    pub path: String,
    /// Per-node component patches and removals applied on top of the base prefab.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub overrides: Vec<PrefabNodeOverride>,
}

impl PrefabRef {
    #[must_use]
    pub fn new(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            overrides: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_override(mut self, ov: PrefabNodeOverride) -> Self {
        self.overrides.push(ov);
        self
    }
}

/// Serialized representation of a single ECS entity within a [`SceneDocument`] or [`PrefabDocument`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SerializedEntity {
    /// Stable entity identifier within this document.
    pub id: SceneEntityId,
    /// Optional parent entity within this document (`Children` is rebuilt via `set_parent` on load).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<SceneEntityId>,
    /// Optional prefab instantiation; when present, `components` act as root component overrides.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefab: Option<PrefabRef>,
    /// Canonical component type name -> serialized value (sorted deterministically for clean diffs).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub components: BTreeMap<String, SceneValue>,
}

/// Reusable entity-hierarchy prefab document sharing the same entity/component representation as
/// [`SceneDocument`], anchored at a designated `root` entity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefabDocument {
    /// Format schema version (`SCENE_FORMAT_VERSION`).
    pub version: u32,
    /// Designated root entity inside [`Self::entities`].
    pub root: SceneEntityId,
    /// Entities in deterministic hierarchy order.
    #[serde(default)]
    pub entities: Vec<SerializedEntity>,
}

impl PrefabDocument {
    /// Constructs a [`PrefabDocument`] from an existing [`SceneDocument`] and validates that
    /// `root` exists in `entities`.
    pub fn from_scene_document(doc: SceneDocument, root: SceneEntityId) -> Result<Self, SceneError> {
        doc.validate_version()?;
        let prefab = Self {
            version: doc.version,
            root,
            entities: doc.entities,
        };
        prefab.validate()?;
        Ok(prefab)
    }

    /// Validates version compatibility and that [`Self::root`] exists in [`Self::entities`].
    pub fn validate(&self) -> Result<(), SceneError> {
        if self.version > SCENE_FORMAT_VERSION {
            return Err(SceneError::UnsupportedVersion {
                found: self.version,
                max_supported: SCENE_FORMAT_VERSION,
            });
        }
        if !self.entities.iter().any(|e| e.id == self.root) {
            return Err(SceneError::MissingPrefabRoot(self.root));
        }
        Ok(())
    }

    /// Encodes this prefab document to human-readable, pretty-printed RON.
    pub fn to_ron_pretty(&self) -> Result<String, SceneError> {
        let pretty = ron::ser::PrettyConfig::new()
            .struct_names(false)
            .enumerate_arrays(false)
            .indentor("    ".to_string());
        ron::ser::to_string_pretty(self, pretty).map_err(|e| SceneError::Format(e.to_string()))
    }

    /// Encodes this prefab document to compact single-line RON.
    pub fn to_ron_compact(&self) -> Result<String, SceneError> {
        ron::to_string(self).map_err(|e| SceneError::Format(e.to_string()))
    }

    /// Decodes a [`PrefabDocument`] from RON and validates its version and root entity.
    pub fn from_ron(input: &str) -> Result<Self, SceneError> {
        let doc: Self = ron::from_str(input).map_err(|e| SceneError::Format(e.to_string()))?;
        doc.validate()?;
        Ok(doc)
    }
}

/// Top-level serializable ECS scene document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneDocument {
    /// Format schema version (`SCENE_FORMAT_VERSION`).
    pub version: u32,
    /// Scene-wide singleton resources keyed by canonical type name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub resources: BTreeMap<String, SceneValue>,
    /// Entities in deterministic hierarchy order.
    #[serde(default)]
    pub entities: Vec<SerializedEntity>,
}

impl Default for SceneDocument {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneDocument {
    /// Creates an empty [`SceneDocument`] tagged with [`SCENE_FORMAT_VERSION`].
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            version: SCENE_FORMAT_VERSION,
            resources: BTreeMap::new(),
            entities: Vec::new(),
        }
    }

    /// Validates that this document's version is supported by the current engine build.
    pub fn validate_version(&self) -> Result<(), SceneError> {
        if self.version > SCENE_FORMAT_VERSION {
            return Err(SceneError::UnsupportedVersion {
                found: self.version,
                max_supported: SCENE_FORMAT_VERSION,
            });
        }
        Ok(())
    }

    /// Encodes this document to human-readable, pretty-printed RON.
    pub fn to_ron_pretty(&self) -> Result<String, SceneError> {
        let pretty = ron::ser::PrettyConfig::new()
            .struct_names(false)
            .enumerate_arrays(false)
            .indentor("    ".to_string());
        ron::ser::to_string_pretty(self, pretty).map_err(|e| SceneError::Format(e.to_string()))
    }

    /// Encodes this document to compact single-line RON.
    pub fn to_ron_compact(&self) -> Result<String, SceneError> {
        ron::to_string(self).map_err(|e| SceneError::Format(e.to_string()))
    }

    /// Decodes a [`SceneDocument`] from RON and validates its format version.
    pub fn from_ron(input: &str) -> Result<Self, SceneError> {
        let doc: Self = ron::from_str(input).map_err(|e| SceneError::Format(e.to_string()))?;
        doc.validate_version()?;
        Ok(doc)
    }
}
