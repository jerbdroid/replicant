//! Versioned [`SceneDocument`] schema and RON wire codec.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::entity_map::SceneEntityId;
use super::error::SceneError;
use super::value::SceneValue;

/// Current scene document schema version.
pub const SCENE_FORMAT_VERSION: u32 = 1;

/// Serialized representation of a single ECS entity within a [`SceneDocument`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SerializedEntity {
    /// Stable entity identifier within this document.
    pub id: SceneEntityId,
    /// Optional parent entity within this document (`Children` is rebuilt via `set_parent` on load).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<SceneEntityId>,
    /// Canonical component type name -> serialized value (sorted deterministically for clean diffs).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub components: BTreeMap<String, SceneValue>,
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
