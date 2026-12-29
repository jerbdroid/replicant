//! Parameterized animation state machine (`SvgAnimGraph`, `.svggraph.ron`)
//! and deterministic runtime controller (`SvgGraphController`).

use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::clip::SvgAnimClip;
use crate::evaluator::{LayerBlendMode, SvgAnimLayer, SvgPoseEvaluator};
use crate::ids::{ClipId, GraphStateId};
use crate::playback::{DiscreteSwitchPolicy, EventFilter};
use crate::pose::{SvgPose, SvgPoseConstraint};
use crate::rig::SvgRigAsset;

/// Current schema version for serialized `.svggraph.ron` assets.
pub const GRAPH_SCHEMA_VERSION: u32 = 1;

/// Typed runtime parameter driving [`SvgAnimGraph`] transitions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AnimParamValue {
    Bool(bool),
    Float(f32),
    Int(i32),
    /// One-shot trigger automatically reset to `false` when consumed by a transition.
    Trigger(bool),
}

/// Transition condition evaluated against [`SvgGraphController`] parameters and playback state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AnimCondition {
    BoolEquals { param: String, value: bool },
    FloatGreater { param: String, threshold: f32 },
    FloatLess { param: String, threshold: f32 },
    IntEquals { param: String, value: i32 },
    Trigger { param: String },
    /// Fires once the current non-looping state's clip reaches completion.
    ClipCompleted,
}

/// Directed transition between states in an [`SvgGraphLayer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgGraphTransition {
    /// Source state (`None` = AnyState transition).
    #[serde(default)]
    pub from: Option<GraphStateId>,
    pub to: GraphStateId,
    #[serde(default)]
    pub conditions: Vec<AnimCondition>,
    /// Cross-fade duration in seconds (`0.0` = instant cut).
    #[serde(default)]
    pub duration: f32,
    #[serde(default)]
    pub discrete_policy: DiscreteSwitchPolicy,
    #[serde(default)]
    pub event_filter: EventFilter,
    /// Higher priority wins deterministically when multiple transitions match simultaneously.
    #[serde(default)]
    pub priority: i32,
}

/// Single state inside an [`SvgGraphLayer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgGraphState {
    pub id: GraphStateId,
    pub name: String,
    pub clip: ClipId,
    #[serde(default = "default_true")]
    pub looping: bool,
    #[serde(default = "default_one")]
    pub speed: f32,
}

const fn default_true() -> bool {
    true
}

const fn default_one() -> f32 {
    1.0
}

/// State-machine layer definition inside an [`SvgAnimGraph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgGraphLayer {
    pub name: String,
    #[serde(default)]
    pub blend_mode: LayerBlendMode,
    #[serde(default = "default_one")]
    pub weight: f32,
    #[serde(default)]
    pub mask_tags: Vec<String>,
    pub entry_state: GraphStateId,
    #[serde(default)]
    pub states: Vec<SvgGraphState>,
    #[serde(default)]
    pub transitions: Vec<SvgGraphTransition>,
}

impl SvgGraphLayer {
    #[must_use]
    pub fn state(&self, id: GraphStateId) -> Option<&SvgGraphState> {
        self.states.iter().find(|s| s.id == id)
    }
}

/// Errors returned when serializing or deserializing [`SvgAnimGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphIoError {
    Deserialize(String),
    Serialize(String),
    UnsupportedSchemaVersion { actual: u32, max_supported: u32 },
}

impl fmt::Display for GraphIoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Deserialize(msg) => write!(f, "failed to deserialize SvgAnimGraph: {msg}"),
            Self::Serialize(msg) => write!(f, "failed to serialize SvgAnimGraph: {msg}"),
            Self::UnsupportedSchemaVersion {
                actual,
                max_supported,
            } => write!(
                f,
                "unsupported SvgAnimGraph schema version {actual} (max supported: {max_supported})"
            ),
        }
    }
}

impl std::error::Error for GraphIoError {}

/// Immutable authored animation state machine (`.svggraph.ron`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgAnimGraph {
    #[serde(default = "default_graph_schema_version")]
    pub schema_version: u32,
    pub name: String,
    #[serde(default)]
    pub parameters: Vec<(String, AnimParamValue)>,
    #[serde(default)]
    pub layers: Vec<SvgGraphLayer>,
}

const fn default_graph_schema_version() -> u32 {
    GRAPH_SCHEMA_VERSION
}

impl SvgAnimGraph {
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            schema_version: GRAPH_SCHEMA_VERSION,
            name: name.into(),
            parameters: Vec::new(),
            layers: Vec::new(),
        }
    }

    pub fn to_ron_string(&self) -> Result<String, GraphIoError> {
        let pretty = ron::ser::PrettyConfig::new()
            .depth_limit(5)
            .separate_tuple_members(true)
            .enumerate_arrays(false);
        ron::ser::to_string_pretty(self, pretty)
            .map_err(|err| GraphIoError::Serialize(err.to_string()))
    }

    pub fn from_ron_str(input: &str) -> Result<Self, GraphIoError> {
        let graph: Self =
            ron::from_str(input).map_err(|err| GraphIoError::Deserialize(err.to_string()))?;
        if graph.schema_version == 0 || graph.schema_version > GRAPH_SCHEMA_VERSION {
            return Err(GraphIoError::UnsupportedSchemaVersion {
                actual: graph.schema_version,
                max_supported: GRAPH_SCHEMA_VERSION,
            });
        }
        Ok(graph)
    }
}

/// Per-entity runtime state machine controller driving [`SvgAnimLayer`]s from an [`SvgAnimGraph`].
#[derive(Debug, Clone)]
pub struct SvgGraphController {
    params: HashMap<String, AnimParamValue>,
    active_states: Vec<GraphStateId>,
    pub layers: Vec<SvgAnimLayer>,
}

impl SvgGraphController {
    /// Initializes controller parameters, entry states, and layer playbacks from `graph`.
    #[must_use]
    pub fn new(graph: &SvgAnimGraph) -> Self {
        let mut params = HashMap::with_capacity(graph.parameters.len());
        for (name, val) in &graph.parameters {
            params.insert(name.clone(), *val);
        }

        let mut active_states = Vec::with_capacity(graph.layers.len());
        let mut layers = Vec::with_capacity(graph.layers.len());
        for g_layer in &graph.layers {
            let mut anim_layer = SvgAnimLayer::new(g_layer.name.clone(), g_layer.blend_mode)
                .with_weight(g_layer.weight)
                .with_mask_tags(g_layer.mask_tags.clone());
            if let Some(entry) = g_layer.state(g_layer.entry_state) {
                anim_layer.play(entry.clip, entry.looping);
                if let Some(ref mut pb) = anim_layer.playback {
                    pb.speed = entry.speed;
                }
            }
            active_states.push(g_layer.entry_state);
            layers.push(anim_layer);
        }

        Self {
            params,
            active_states,
            layers,
        }
    }

    pub fn set_bool(&mut self, name: &str, value: bool) {
        self.params
            .insert(name.to_string(), AnimParamValue::Bool(value));
    }

    pub fn set_float(&mut self, name: &str, value: f32) {
        self.params
            .insert(name.to_string(), AnimParamValue::Float(value));
    }

    pub fn set_int(&mut self, name: &str, value: i32) {
        self.params
            .insert(name.to_string(), AnimParamValue::Int(value));
    }

    pub fn fire_trigger(&mut self, name: &str) {
        self.params
            .insert(name.to_string(), AnimParamValue::Trigger(true));
    }

    #[must_use]
    pub fn param(&self, name: &str) -> Option<AnimParamValue> {
        self.params.get(name).copied()
    }

    #[must_use]
    pub fn active_state(&self, layer_idx: usize) -> Option<GraphStateId> {
        self.active_states.get(layer_idx).copied()
    }

    /// Evaluates state transitions deterministically (by descending priority), consumes
    /// fired triggers, and advances/blends all layers via `evaluator`.
    #[allow(clippy::too_many_arguments)]
    pub fn step<'a, 'e, F>(
        &mut self,
        graph: &SvgAnimGraph,
        rig: &SvgRigAsset,
        resolve_clip: F,
        evaluator: &'e mut SvgPoseEvaluator,
        dt: f32,
        emit_gameplay_events: bool,
        constraints: &[&dyn SvgPoseConstraint],
    ) -> &'e SvgPose
    where
        F: Fn(ClipId) -> Option<&'a SvgAnimClip>,
    {
        let mut triggers_to_consume: Vec<String> = Vec::new();
        let current_pose_snapshot = evaluator.final_pose().clone();

        for (layer_idx, g_layer) in graph.layers.iter().enumerate() {
            let Some(&cur_state_id) = self.active_states.get(layer_idx) else {
                continue;
            };
            let clip_completed = self
                .layers
                .get(layer_idx)
                .and_then(|l| l.playback)
                .is_some_and(|pb| pb.completed);

            // Pick highest-priority matching transition deterministically.
            let mut best: Option<&SvgGraphTransition> = None;
            for tr in &g_layer.transitions {
                if tr.to == cur_state_id {
                    continue;
                }
                if let Some(from_id) = tr.from
                    && from_id != cur_state_id
                {
                    continue;
                }
                if !tr
                    .conditions
                    .iter()
                    .all(|cond| self.eval_condition(cond, clip_completed))
                {
                    continue;
                }
                if best.is_none_or(|b| tr.priority > b.priority) {
                    best = Some(tr);
                }
            }

            if let Some(tr) = best
                && let Some(target_state) = g_layer.state(tr.to)
            {
                for cond in &tr.conditions {
                    if let AnimCondition::Trigger { param } = cond {
                        triggers_to_consume.push(param.clone());
                    }
                }
                self.active_states[layer_idx] = tr.to;
                if let Some(layer) = self.layers.get_mut(layer_idx) {
                    layer.cross_fade_from_pose(
                        &current_pose_snapshot,
                        target_state.clip,
                        target_state.looping,
                        tr.duration,
                        tr.discrete_policy,
                        tr.event_filter,
                    );
                    if let Some(ref mut pb) = layer.playback {
                        pb.speed = target_state.speed;
                    }
                }
            }
        }

        for trig in triggers_to_consume {
            self.params.insert(trig, AnimParamValue::Trigger(false));
        }

        evaluator.evaluate(
            rig,
            &mut self.layers,
            resolve_clip,
            dt,
            emit_gameplay_events,
            constraints,
        )
    }

    fn eval_condition(&self, cond: &AnimCondition, clip_completed: bool) -> bool {
        match cond {
            AnimCondition::BoolEquals { param, value } => {
                matches!(self.params.get(param), Some(AnimParamValue::Bool(v)) if v == value)
            }
            AnimCondition::FloatGreater { param, threshold } => {
                matches!(self.params.get(param), Some(AnimParamValue::Float(v)) if v > threshold)
            }
            AnimCondition::FloatLess { param, threshold } => {
                matches!(self.params.get(param), Some(AnimParamValue::Float(v)) if v < threshold)
            }
            AnimCondition::IntEquals { param, value } => {
                matches!(self.params.get(param), Some(AnimParamValue::Int(v)) if v == value)
            }
            AnimCondition::Trigger { param } => {
                matches!(self.params.get(param), Some(AnimParamValue::Trigger(true)))
            }
            AnimCondition::ClipCompleted => clip_completed,
        }
    }
}
