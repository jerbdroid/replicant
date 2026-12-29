//! Immutable authored animation clips (`SvgAnimClip`), tracks, keyframes,
//! per-segment curve interpolation (`Step`, `Linear`, `Bezier`), and RON I/O.

use std::f32::consts::{PI, TAU};
use std::fmt;

use glam::Vec2;
use serde::{Deserialize, Serialize};

use crate::ids::{ClipId, ComponentId, SlotId, VariantId};
use crate::rig::RgbaColor;

/// Current schema version for serialized `.svganim.ron` assets.
pub const CLIP_SCHEMA_VERSION: u32 = 1;

/// Per-keyframe-segment interpolation mode.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum Interpolation {
    /// Hold the previous keyframe value until the next keyframe timestamp.
    Step,
    /// Linearly interpolate between adjacent keyframes.
    #[default]
    Linear,
    /// Normalized cubic Bezier easing in `[0, 1]` time-vs-progress space
    /// (`P0 = (0,0)`, `P1 = out_tangent`, `P2 = in_tangent`, `P3 = (1,1)`).
    Bezier {
        out_tangent: Vec2,
        in_tangent: Vec2,
    },
}

/// Angular interpolation mode for rotation tracks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum RotationMode {
    /// Interpolate along the shortest angular arc `(-PI, PI]`.
    #[default]
    ShortestArc,
    /// Interpolate raw radian values directly (supports explicit multi-turn spins).
    Continuous,
}

/// Distinguishes gameplay-dispatched events from editor-only timeline annotations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum EventKind {
    #[default]
    Gameplay,
    EditorMarker,
}

/// Authored event marker on an [`SvgAnimClip`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgAnimEvent {
    /// Event timestamp in canonical seconds.
    pub time: f32,
    pub name: String,
    #[serde(default)]
    pub kind: EventKind,
    #[serde(default)]
    pub payload: Option<String>,
}

/// Single keyframe on a typed animation track.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SvgKeyframe<T> {
    /// Keyframe timestamp in canonical seconds.
    pub time: f32,
    pub value: T,
    #[serde(default)]
    pub interpolation: Interpolation,
}

impl<T> SvgKeyframe<T> {
    #[inline]
    #[must_use]
    pub const fn new(time: f32, value: T, interpolation: Interpolation) -> Self {
        Self {
            time,
            value,
            interpolation,
        }
    }

    #[inline]
    #[must_use]
    pub const fn linear(time: f32, value: T) -> Self {
        Self::new(time, value, Interpolation::Linear)
    }

    #[inline]
    #[must_use]
    pub const fn stepped(time: f32, value: T) -> Self {
        Self::new(time, value, Interpolation::Step)
    }
}

/// Stable rig-level target of an [`SvgAnimTrack`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SvgTrackTarget {
    Component(ComponentId),
    Slot(SlotId),
}

/// Typed keyframe payload for an [`SvgAnimTrack`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SvgTrackData {
    Translation(Vec<SvgKeyframe<Vec2>>),
    Rotation {
        #[serde(default)]
        mode: RotationMode,
        keys: Vec<SvgKeyframe<f32>>,
    },
    Scale(Vec<SvgKeyframe<Vec2>>),
    Opacity(Vec<SvgKeyframe<f32>>),
    Tint(Vec<SvgKeyframe<RgbaColor>>),
    /// Discrete visibility track (always evaluated as stepped).
    Visibility(Vec<SvgKeyframe<bool>>),
    /// Discrete mutually-exclusive slot selection track (always evaluated as stepped).
    SlotVariant(Vec<SvgKeyframe<Option<VariantId>>>),
}

/// Keyframed animation track targeting a stable [`ComponentId`] or [`SlotId`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgAnimTrack {
    pub target: SvgTrackTarget,
    pub data: SvgTrackData,
}

/// Errors returned when serializing or deserializing [`SvgAnimClip`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClipIoError {
    Deserialize(String),
    Serialize(String),
    UnsupportedSchemaVersion { actual: u32, max_supported: u32 },
}

impl fmt::Display for ClipIoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Deserialize(msg) => write!(f, "failed to deserialize SvgAnimClip: {msg}"),
            Self::Serialize(msg) => write!(f, "failed to serialize SvgAnimClip: {msg}"),
            Self::UnsupportedSchemaVersion {
                actual,
                max_supported,
            } => write!(
                f,
                "unsupported SvgAnimClip schema version {actual} (max supported: {max_supported})"
            ),
        }
    }
}

impl std::error::Error for ClipIoError {}

/// Immutable authored animation clip (`.svganim.ron`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgAnimClip {
    #[serde(default = "default_clip_schema_version")]
    pub schema_version: u32,
    pub id: ClipId,
    pub name: String,
    /// Canonical clip duration in seconds (`>= 0.0`). Zero-duration clips represent single-pose clips.
    pub duration: f32,
    /// Optional authored frame rate metadata for frame-oriented timeline editing (e.g. 24, 30, 60).
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default)]
    pub tracks: Vec<SvgAnimTrack>,
    #[serde(default)]
    pub events: Vec<SvgAnimEvent>,
}

const fn default_clip_schema_version() -> u32 {
    CLIP_SCHEMA_VERSION
}

const fn default_sample_rate() -> u32 {
    24
}

impl SvgAnimClip {
    #[must_use]
    pub fn new(id: ClipId, name: impl Into<String>, duration: f32, sample_rate: u32) -> Self {
        Self {
            schema_version: CLIP_SCHEMA_VERSION,
            id,
            name: name.into(),
            duration: duration.max(0.0),
            sample_rate: sample_rate.max(1),
            tracks: Vec::new(),
            events: Vec::new(),
        }
    }

    /// Sorts all keyframe arrays and event markers by ascending timestamp so binary-search
    /// sampling and deterministic event stepping are guaranteed.
    pub fn sort_all(&mut self) {
        for track in &mut self.tracks {
            match &mut track.data {
                SvgTrackData::Translation(k) | SvgTrackData::Scale(k) => {
                    k.sort_by(|a, b| a.time.total_cmp(&b.time));
                }
                SvgTrackData::Rotation { keys, .. } | SvgTrackData::Opacity(keys) => {
                    keys.sort_by(|a, b| a.time.total_cmp(&b.time));
                }
                SvgTrackData::Tint(k) => k.sort_by(|a, b| a.time.total_cmp(&b.time)),
                SvgTrackData::Visibility(k) => k.sort_by(|a, b| a.time.total_cmp(&b.time)),
                SvgTrackData::SlotVariant(k) => k.sort_by(|a, b| a.time.total_cmp(&b.time)),
            }
        }
        self.events.sort_by(|a, b| a.time.total_cmp(&b.time));
    }

    pub fn to_ron_string(&self) -> Result<String, ClipIoError> {
        let pretty = ron::ser::PrettyConfig::new()
            .depth_limit(5)
            .separate_tuple_members(true)
            .enumerate_arrays(false);
        ron::ser::to_string_pretty(self, pretty)
            .map_err(|err| ClipIoError::Serialize(err.to_string()))
    }

    pub fn from_ron_str(input: &str) -> Result<Self, ClipIoError> {
        let mut clip: Self =
            ron::from_str(input).map_err(|err| ClipIoError::Deserialize(err.to_string()))?;
        if clip.schema_version == 0 || clip.schema_version > CLIP_SCHEMA_VERSION {
            return Err(ClipIoError::UnsupportedSchemaVersion {
                actual: clip.schema_version,
                max_supported: CLIP_SCHEMA_VERSION,
            });
        }
        clip.duration = clip.duration.max(0.0);
        clip.sort_all();
        Ok(clip)
    }
}

/// Evaluates normalized cubic Bezier easing `y(x)` for `x in [0, 1]` with
/// `P0 = (0, 0)`, `P1 = out_tangent`, `P2 = in_tangent`, `P3 = (1, 1)`.
///
/// Uses Newton-Raphson with a bisection fallback for guaranteed convergence.
#[must_use]
pub fn evaluate_cubic_bezier_easing(x: f32, out_tangent: Vec2, in_tangent: Vec2) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }

    let x1 = out_tangent.x.clamp(0.0, 1.0);
    let y1 = out_tangent.y;
    let x2 = in_tangent.x.clamp(0.0, 1.0);
    let y2 = in_tangent.y;

    let sample_x = |u: f32| -> f32 {
        let inv = 1.0 - u;
        3.0 * inv * inv * u * x1 + 3.0 * inv * u * u * x2 + u * u * u
    };
    let sample_dx = |u: f32| -> f32 {
        let inv = 1.0 - u;
        3.0 * inv * inv * x1 + 6.0 * inv * u * (x2 - x1) + 3.0 * u * u * (1.0 - x2)
    };
    let sample_y = |u: f32| -> f32 {
        let inv = 1.0 - u;
        3.0 * inv * inv * u * y1 + 3.0 * inv * u * u * y2 + u * u * u
    };

    // Newton-Raphson first.
    let mut u = x;
    let mut converged = false;
    for _ in 0..8 {
        let err = sample_x(u) - x;
        if err.abs() < 1e-6 {
            converged = true;
            break;
        }
        let d = sample_dx(u);
        if d.abs() < 1e-6 {
            break;
        }
        u = (u - err / d).clamp(0.0, 1.0);
    }

    // Bisection fallback guarantees monotonic convergence on steep handles.
    if !converged {
        let mut lo = 0.0f32;
        let mut hi = 1.0f32;
        u = x;
        for _ in 0..20 {
            let cur = sample_x(u);
            if (cur - x).abs() < 1e-6 {
                break;
            }
            if cur < x {
                lo = u;
            } else {
                hi = u;
            }
            u = 0.5 * (lo + hi);
        }
    }

    sample_y(u)
}

/// Shortest signed angular difference `(b - a)` wrapped into `(-PI, PI]`.
#[inline]
#[must_use]
pub fn shortest_angle_delta(a: f32, b: f32) -> f32 {
    let mut diff = (b - a).rem_euclid(TAU);
    if diff > PI {
        diff -= TAU;
    }
    diff
}

/// Interpolates angle `a` toward `b` along the shortest angular arc.
#[inline]
#[must_use]
pub fn lerp_angle_shortest(a: f32, b: f32, t: f32) -> f32 {
    a + shortest_angle_delta(a, b) * t
}

/// Interpolates two linear RGBA colors component-wise.
#[inline]
#[must_use]
pub fn lerp_rgba_linear(a: RgbaColor, b: RgbaColor, t: f32) -> RgbaColor {
    RgbaColor::new(
        a.r + (b.r - a.r) * t,
        a.g + (b.g - a.g) * t,
        a.b + (b.b - a.b) * t,
        a.a + (b.a - a.a) * t,
    )
}

fn find_segment<T>(keys: &[SvgKeyframe<T>], time: f32) -> Option<(usize, usize, f32)> {
    if keys.is_empty() {
        return None;
    }
    if keys.len() == 1 || time <= keys[0].time {
        return Some((0, 0, 0.0));
    }
    let last = keys.len() - 1;
    if time >= keys[last].time {
        return Some((last, last, 0.0));
    }
    // `partition_point` returns the first index where `k.time > time`.
    let right = keys.partition_point(|k| k.time <= time);
    let left = right - 1;
    let span = keys[right].time - keys[left].time;
    if span <= 1e-7 {
        return Some((right, right, 0.0));
    }
    let raw_t = ((time - keys[left].time) / span).clamp(0.0, 1.0);
    let eased_t = match keys[left].interpolation {
        Interpolation::Step => 0.0,
        Interpolation::Linear => raw_t,
        Interpolation::Bezier {
            out_tangent,
            in_tangent,
        } => evaluate_cubic_bezier_easing(raw_t, out_tangent, in_tangent),
    };
    Some((left, right, eased_t))
}

#[must_use]
pub fn sample_vec2(keys: &[SvgKeyframe<Vec2>], time: f32) -> Option<Vec2> {
    let (l, r, t) = find_segment(keys, time)?;
    if l == r || matches!(keys[l].interpolation, Interpolation::Step) {
        Some(keys[l].value)
    } else {
        Some(keys[l].value.lerp(keys[r].value, t))
    }
}

#[must_use]
pub fn sample_f32(keys: &[SvgKeyframe<f32>], time: f32) -> Option<f32> {
    let (l, r, t) = find_segment(keys, time)?;
    if l == r || matches!(keys[l].interpolation, Interpolation::Step) {
        Some(keys[l].value)
    } else {
        Some(keys[l].value + (keys[r].value - keys[l].value) * t)
    }
}

#[must_use]
pub fn sample_rotation(keys: &[SvgKeyframe<f32>], mode: RotationMode, time: f32) -> Option<f32> {
    let (l, r, t) = find_segment(keys, time)?;
    if l == r || matches!(keys[l].interpolation, Interpolation::Step) {
        Some(keys[l].value)
    } else {
        match mode {
            RotationMode::ShortestArc => Some(lerp_angle_shortest(keys[l].value, keys[r].value, t)),
            RotationMode::Continuous => Some(keys[l].value + (keys[r].value - keys[l].value) * t),
        }
    }
}

#[must_use]
pub fn sample_color(keys: &[SvgKeyframe<RgbaColor>], time: f32) -> Option<RgbaColor> {
    let (l, r, t) = find_segment(keys, time)?;
    if l == r || matches!(keys[l].interpolation, Interpolation::Step) {
        Some(keys[l].value)
    } else {
        Some(lerp_rgba_linear(keys[l].value, keys[r].value, t))
    }
}

#[must_use]
pub fn sample_stepped<T: Copy>(keys: &[SvgKeyframe<T>], time: f32) -> Option<T> {
    if keys.is_empty() {
        return None;
    }
    if time < keys[0].time {
        return Some(keys[0].value);
    }
    let idx = keys.partition_point(|k| k.time <= time).saturating_sub(1);
    Some(keys[idx].value)
}
