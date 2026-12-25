//! Property schema metadata and [`ScriptComponent`] marker trait for reflection,
//! Inspector UI generation, and module manifests.

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::value::ScriptValue;

/// Inspector UI hint for a single serialized field on a script component or behavior.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PropertyKind {
    Bool,
    I64 {
        min: Option<i64>,
        max: Option<i64>,
    },
    U64 {
        min: Option<u64>,
        max: Option<u64>,
    },
    F64 {
        min: Option<f64>,
        max: Option<f64>,
        step: Option<f64>,
    },
    String,
    Vec2,
    Vec3,
    Vec4,
    Quat,
    EntityRef,
    Option(Box<PropertyKind>),
    Dynamic,
}

/// Metadata describing one editable field on a script component or behavior.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PropertyFieldDesc {
    pub name: String,
    pub display_name: String,
    pub kind: PropertyKind,
}

/// Reflection schema for a script component or behavior struct.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PropertySchema {
    pub fields: Vec<PropertyFieldDesc>,
}

/// Implemented automatically by `#[derive(ScriptProperties)]` or `#[derive(ScriptComponent)]`.
pub trait HasPropertySchema {
    fn property_schema() -> PropertySchema;
}

/// Marker trait for user-defined ECS components stored in [`crate::ScriptWorld`] and
/// serialized via `ScriptData`.
///
/// Derive with `#[derive(ScriptComponent)]`.
pub trait ScriptComponent:
    Serialize + DeserializeOwned + HasPropertySchema + Default + Send + Sync + 'static
{
}

/// Distinguishes pure ECS data components from entity-attached behaviors in a manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScriptTypeKind {
    Component,
    Behavior,
}

/// Static descriptor exported by a script module for a single registered component or behavior.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScriptTypeManifest {
    pub type_name: String,
    pub kind: ScriptTypeKind,
    pub schema: PropertySchema,
    pub default_value: ScriptValue,
    /// Whether multiple instances of this behavior may be attached to the same entity.
    #[serde(default)]
    pub allow_multiple: bool,
}

/// Complete manifest exported by a script module, used by the host and editor.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ScriptModuleManifest {
    pub types: Vec<ScriptTypeManifest>,
}

impl ScriptModuleManifest {
    #[must_use]
    pub fn find(&self, type_name: &str) -> Option<&ScriptTypeManifest> {
        self.types.iter().find(|t| t.type_name == type_name)
    }
}
