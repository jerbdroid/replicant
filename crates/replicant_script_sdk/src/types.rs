//! Core ABI-friendly types shared between the host runtime and guest script modules.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use glam::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::value::ScriptValue;

/// Opaque entity handle passed across the host-script boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ScriptEntity(pub u64);

impl ScriptEntity {
    pub const INVALID: Self = Self(0);

    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }
}

impl fmt::Display for ScriptEntity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ScriptEntity({})", self.0)
    }
}

/// Mirror of `replicant::Transform` for guest scripts.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScriptTransform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for ScriptTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl ScriptTransform {
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    #[inline]
    #[must_use]
    pub const fn from_xyz(x: f32, y: f32, z: f32) -> Self {
        Self {
            translation: Vec3::new(x, y, z),
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_translation(translation: Vec3) -> Self {
        Self {
            translation,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

/// Per-frame timing snapshot synced from the host into `ScriptWorld`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ScriptTime {
    pub delta_seconds: f32,
    pub elapsed_seconds: f64,
    pub fixed_delta_seconds: f32,
    pub frame_count: u64,
    pub paused: bool,
}

/// Per-frame semantic input snapshot synced from `ActionMap` + `InputState`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ScriptInputSnapshot {
    pub actions_down: BTreeSet<String>,
    pub actions_just_pressed: BTreeSet<String>,
    #[serde(default)]
    pub actions_just_released: BTreeSet<String>,
    #[serde(default)]
    pub axes_1d: BTreeMap<String, f32>,
    pub axes_2d: BTreeMap<String, [f32; 2]>,
    pub cursor_logical: [f32; 2],
}

impl ScriptInputSnapshot {
    #[inline]
    #[must_use]
    pub fn is_action_down(&self, action: &str) -> bool {
        self.actions_down.contains(action)
    }

    #[inline]
    #[must_use]
    pub fn is_action_just_pressed(&self, action: &str) -> bool {
        self.actions_just_pressed.contains(action)
    }

    #[inline]
    #[must_use]
    pub fn is_action_just_released(&self, action: &str) -> bool {
        self.actions_just_released.contains(action)
    }

    #[inline]
    #[must_use]
    pub fn axis_1d(&self, axis: &str) -> f32 {
        self.axes_1d.get(axis).copied().unwrap_or(0.0)
    }

    #[inline]
    #[must_use]
    pub fn axis_2d(&self, axis: &str) -> Vec2 {
        self.axes_2d
            .get(axis)
            .map_or(Vec2::ZERO, |&[x, y]| Vec2::new(x, y))
    }
}

/// Named event envelope passed between host and script modules.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScriptEventEnvelope {
    pub channel: String,
    pub payload: ScriptValue,
}

/// Log severity emitted from scripts into the engine `Console` and `log` facade.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScriptLogLevel {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
}

/// Deferred command emitted by a script during a tick and applied to Cerberus `World` on Sync-Out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ScriptCommand {
    SetTransform {
        entity: ScriptEntity,
        transform: ScriptTransform,
    },
    SpawnEmpty {
        temp_id: ScriptEntity,
        #[serde(default)]
        source_entity: Option<ScriptEntity>,
        name: Option<String>,
        transform: ScriptTransform,
    },
    Despawn {
        entity: ScriptEntity,
    },
    EmitEvent {
        channel: String,
        payload: ScriptValue,
    },
    Log {
        level: ScriptLogLevel,
        message: String,
    },
}

/// Behavior entry synchronized into a script runtime when an entity is hydrated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScriptBehaviorSync {
    pub type_name: String,
    pub enabled: bool,
    pub properties: ScriptValue,
}

/// Entity hydration payload sent from Host → Runtime when an entity first enters
/// active simulation or is edited in the Inspector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScriptEntityHydrate {
    pub entity: ScriptEntity,
    pub name: Option<String>,
    pub transform: Option<ScriptTransform>,
    /// Present when the entity is newly hydrated or edited in the Inspector.
    pub initial_components: Option<BTreeMap<String, ScriptValue>>,
    /// Present when the entity is newly hydrated or edited in the Inspector.
    pub initial_behaviors: Option<Vec<ScriptBehaviorSync>>,
}

/// Backwards-compatible alias for [`ScriptEntityHydrate`].
pub type ScriptEntitySyncIn = ScriptEntityHydrate;

/// Batched delta input frame sent from Host → Runtime before stepping fixed/update schedules.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ScriptFrameInput {
    pub time: ScriptTime,
    pub input: ScriptInputSnapshot,
    pub incoming_events: Vec<ScriptEventEnvelope>,
    /// Newly simulating or Inspector-rehydrated entities.
    pub hydrated_entities: Vec<ScriptEntityHydrate>,
    /// Mirrored transforms that changed on the host since the last sync.
    pub transform_updates: Vec<(ScriptEntity, ScriptTransform)>,
    /// Mirrored entity names that changed on the host since the last sync.
    pub name_updates: Vec<(ScriptEntity, String)>,
    /// Entities despawned or deactivated since the last sync.
    pub despawned_entities: Vec<ScriptEntity>,
}

/// Batched output returned from Runtime → Host after stepping a phase.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ScriptFrameOutput {
    pub dirty_transforms: Vec<(ScriptEntity, ScriptTransform)>,
    pub commands: Vec<ScriptCommand>,
}

/// Full serialized state of one entity inside a script runtime (for hot-reload migration).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ScriptEntitySnapshot {
    pub components: BTreeMap<String, ScriptValue>,
    pub behaviors: Vec<ScriptBehaviorSync>,
}

/// Errors produced by script serialization, instantiation, or execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScriptError {
    Serialization(String),
    UnknownType(String),
    Panic(String),
    Runtime(String),
}

impl fmt::Display for ScriptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Serialization(msg) => write!(f, "script serialization error: {msg}"),
            Self::UnknownType(name) => write!(f, "unknown script type '{name}'"),
            Self::Panic(msg) => write!(f, "script panic: {msg}"),
            Self::Runtime(msg) => write!(f, "script runtime error: {msg}"),
        }
    }
}

impl std::error::Error for ScriptError {}
