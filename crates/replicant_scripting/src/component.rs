//! Authoritative ECS component ([`ScriptData`]) attached to Cerberus entities to store
//! user-defined ECS script components and entity-attached [`ScriptAttachment`] behaviors.

use std::collections::BTreeMap;

use replicant_script_sdk::{ScriptError, ScriptValue, to_script_value};
use serde::{Deserialize, Serialize};

/// Single entity-attached script behavior specification stored inside [`ScriptData`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScriptAttachment {
    /// Logical module name or asset path (e.g. `"game"` or `"scripts/game.wasm"`).
    /// Empty string matches any loaded module that exports `type_name`.
    #[serde(default)]
    pub module: String,
    /// Canonical exported behavior type name (e.g. `"game::PlayerController"`).
    pub type_name: String,
    /// Whether this behavior ticks during simulation.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Serialized public properties (Inspector-editable and prefab-patchable).
    #[serde(default)]
    pub properties: ScriptValue,
}

const fn default_true() -> bool {
    true
}

impl ScriptAttachment {
    /// Creates an enabled attachment from a typed behavior struct.
    pub fn from_behavior<T: Serialize>(
        type_name: impl Into<String>,
        behavior: &T,
    ) -> Result<Self, ScriptError> {
        Ok(Self {
            module: String::new(),
            type_name: type_name.into(),
            enabled: true,
            properties: to_script_value(behavior)?,
        })
    }

    #[must_use]
    pub fn with_module(mut self, module: impl Into<String>) -> Self {
        self.module = module.into();
        self
    }

    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }
}

/// Engine-owned ECS component storing an entity's user-defined ECS script components
/// and entity-attached behaviors as format-agnostic [`ScriptValue`]s.
///
/// Registered once in `SceneTypeRegistry` under `"replicant::ScriptData"`, enabling
/// `.rscene.ron` serialization, `.rprefab.ron` field-level `merge_patch`, PIE isolation,
/// and Inspector editing across both Static Native and WASM runtimes.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ScriptData {
    /// User-defined ECS script components keyed by canonical type name (e.g. `"game::Velocity"`).
    #[serde(default)]
    pub components: BTreeMap<String, ScriptValue>,
    /// Entity-attached behaviors executed in order.
    #[serde(default)]
    pub behaviors: Vec<ScriptAttachment>,
}

impl ScriptData {
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces a user ECS script component value serialized from `component`.
    pub fn with_component<T: Serialize>(
        mut self,
        type_name: impl Into<String>,
        component: &T,
    ) -> Result<Self, ScriptError> {
        self.set_component(type_name, component)?;
        Ok(self)
    }

    /// Inserts or replaces a user ECS script component value serialized from `component`.
    pub fn set_component<T: Serialize>(
        &mut self,
        type_name: impl Into<String>,
        component: &T,
    ) -> Result<(), ScriptError> {
        self.components
            .insert(type_name.into(), to_script_value(component)?);
        Ok(())
    }

    /// Appends an entity-attached behavior serialized from `behavior`.
    pub fn with_behavior<T: Serialize>(
        mut self,
        type_name: impl Into<String>,
        behavior: &T,
    ) -> Result<Self, ScriptError> {
        self.add_behavior(type_name, behavior)?;
        Ok(self)
    }

    /// Appends an entity-attached behavior serialized from `behavior`.
    pub fn add_behavior<T: Serialize>(
        &mut self,
        type_name: impl Into<String>,
        behavior: &T,
    ) -> Result<(), ScriptError> {
        self.behaviors
            .push(ScriptAttachment::from_behavior(type_name, behavior)?);
        Ok(())
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.components.is_empty() && self.behaviors.is_empty()
    }
}
