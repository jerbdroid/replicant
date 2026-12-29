//! Canonical seconds playback state, deterministic time stepping, loop
//! wrap-around handling, and exact event occurrence generation.

use serde::{Deserialize, Serialize};

use crate::clip::{EventKind, SvgAnimClip};
use crate::ids::ClipId;

/// Controls whether seeking/scrubbing emits crossed gameplay events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SeekMode {
    /// Update playhead time without firing gameplay events (default for editor scrubbing).
    #[default]
    Silent,
    /// Fire events crossed between the old time and the target time.
    EmitEvents,
}

/// Controls which clips emit events during an active cross-fade transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum EventFilter {
    /// Both outgoing and incoming clips emit events.
    AllActive,
    /// Only whichever clip currently has higher blend weight emits events.
    #[default]
    DominantOnly,
    /// Only the incoming target clip emits events.
    TargetOnly,
}

/// Controls when discrete tracks (`Visibility`, `SlotVariant`) switch during a cross-fade.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DiscreteSwitchPolicy {
    /// Switch immediately at transition start (`progress > 0`).
    AtStart,
    /// Switch at transition midpoint (`progress >= 0.5`).
    #[default]
    AtMidpoint,
    /// Switch only when the transition finishes (`progress >= 1.0`).
    AtEnd,
}

impl DiscreteSwitchPolicy {
    #[inline]
    #[must_use]
    pub fn should_use_incoming(self, progress: f32) -> bool {
        match self {
            Self::AtStart => progress > 0.0,
            Self::AtMidpoint => progress >= 0.5,
            Self::AtEnd => progress >= 1.0,
        }
    }
}

/// Deterministic event occurrence produced by the animation evaluator and
/// dispatched downstream by an ECS system.
#[derive(Debug, Clone, PartialEq)]
pub struct FiredAnimEvent {
    pub clip: ClipId,
    pub time: f32,
    pub name: String,
    pub kind: EventKind,
    pub payload: Option<String>,
    pub layer_index: u16,
}

impl FiredAnimEvent {
    #[must_use]
    pub fn new(
        clip: ClipId,
        time: f32,
        name: String,
        kind: EventKind,
        payload: Option<String>,
        layer_index: u16,
    ) -> Self {
        Self {
            clip,
            time,
            name,
            kind,
            payload,
            layer_index,
        }
    }
}

/// Per-layer playback state using canonical `f32` seconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SvgPlaybackState {
    pub clip: ClipId,
    /// Current playhead time in seconds.
    pub time: f32,
    /// Playhead time before the most recent step.
    pub prev_time: f32,
    /// Playback speed multiplier (`< 0.0` plays in reverse).
    pub speed: f32,
    pub looping: bool,
    pub playing: bool,
    /// Set to `true` once a non-looping clip reaches its end boundary.
    pub completed: bool,
    /// Internal flag so an event at exact `t == 0.0` fires once when playback starts.
    started: bool,
}

impl SvgPlaybackState {
    #[must_use]
    pub const fn new(clip: ClipId, looping: bool) -> Self {
        Self {
            clip,
            time: 0.0,
            prev_time: 0.0,
            speed: 1.0,
            looping,
            playing: true,
            completed: false,
            started: false,
        }
    }

    #[inline]
    pub const fn with_speed(mut self, speed: f32) -> Self {
        self.speed = speed;
        self
    }

    #[inline]
    pub const fn with_time(mut self, time: f32) -> Self {
        self.time = time;
        self.prev_time = time;
        self
    }

    #[inline]
    pub const fn pause(&mut self) {
        self.playing = false;
    }

    #[inline]
    pub const fn resume(&mut self) {
        if !self.completed {
            self.playing = true;
        }
    }
}

/// Advances `state` by `dt` seconds against `clip` and appends any deterministically
/// crossed events to `out_events`.
///
/// Supports:
/// - Forward (`speed > 0`) and reverse (`speed < 0`) playback.
/// - Loop boundaries and multi-loop steps in a single large `dt`.
/// - Zero-duration single-pose clips.
/// - Non-looping completion clamping.
pub fn advance_playback(
    state: &mut SvgPlaybackState,
    clip: &SvgAnimClip,
    dt: f32,
    layer_index: u16,
    emit_gameplay: bool,
    out_events: &mut Vec<FiredAnimEvent>,
) {
    if !state.playing || dt <= 0.0 || !dt.is_finite() || state.speed == 0.0 {
        return;
    }

    let duration = clip.duration;
    state.prev_time = state.time;

    // Zero-duration clip: single-pose at t = 0.0.
    if duration <= 0.0 {
        if !state.started {
            state.started = true;
            emit_events_at_exact(clip, 0.0, layer_index, emit_gameplay, out_events);
        }
        state.time = 0.0;
        if !state.looping {
            state.completed = true;
            state.playing = false;
        }
        return;
    }

    let delta = dt * state.speed;
    let first_step = !state.started;
    state.started = true;

    if delta > 0.0 {
        // Forward playback.
        if first_step {
            emit_events_at_exact(clip, state.time, layer_index, emit_gameplay, out_events);
        }

        if state.looping {
            let mut remaining = delta;
            let mut cur = state.time.rem_euclid(duration);
            while remaining > 0.0 {
                let dist_to_end = duration - cur;
                if remaining < dist_to_end {
                    let next = cur + remaining;
                    emit_events_forward(clip, cur, next, layer_index, emit_gameplay, out_events);
                    cur = next;
                    remaining = 0.0;
                } else {
                    // Crosses end of clip and wraps to 0.0.
                    emit_events_forward(
                        clip,
                        cur,
                        duration,
                        layer_index,
                        emit_gameplay,
                        out_events,
                    );
                    remaining -= dist_to_end;
                    cur = 0.0;
                    if remaining > 0.0 {
                        emit_events_at_exact(clip, 0.0, layer_index, emit_gameplay, out_events);
                    }
                }
            }
            state.time = cur;
        } else {
            let raw_next = state.time + delta;
            let clamped = raw_next.min(duration);
            emit_events_forward(
                clip,
                state.time,
                clamped,
                layer_index,
                emit_gameplay,
                out_events,
            );
            state.time = clamped;
            if raw_next >= duration {
                state.completed = true;
                state.playing = false;
            }
        }
    } else {
        // Reverse playback (`delta < 0.0`).
        if first_step {
            emit_events_at_exact(clip, state.time, layer_index, emit_gameplay, out_events);
        }

        if state.looping {
            let mut remaining = -delta;
            let mut cur = if state.time <= 0.0 {
                duration
            } else {
                state.time.rem_euclid(duration)
            };
            while remaining > 0.0 {
                if remaining < cur {
                    let next = cur - remaining;
                    emit_events_reverse(clip, cur, next, layer_index, emit_gameplay, out_events);
                    cur = next;
                    remaining = 0.0;
                } else {
                    // Crosses 0.0 and wraps to `duration`.
                    emit_events_reverse(clip, cur, 0.0, layer_index, emit_gameplay, out_events);
                    remaining -= cur;
                    cur = duration;
                    if remaining > 0.0 {
                        emit_events_at_exact(
                            clip,
                            duration,
                            layer_index,
                            emit_gameplay,
                            out_events,
                        );
                    }
                }
            }
            state.time = cur;
        } else {
            let raw_next = state.time + delta;
            let clamped = raw_next.max(0.0);
            emit_events_reverse(
                clip,
                state.time,
                clamped,
                layer_index,
                emit_gameplay,
                out_events,
            );
            state.time = clamped;
            if raw_next <= 0.0 {
                state.completed = true;
                state.playing = false;
            }
        }
    }
}

/// Seeks `state` directly to `target_time` (clamped or wrapped according to `looping`).
pub fn seek_playback(
    state: &mut SvgPlaybackState,
    clip: &SvgAnimClip,
    target_time: f32,
    mode: SeekMode,
    layer_index: u16,
    out_events: &mut Vec<FiredAnimEvent>,
) {
    let old_time = state.time;
    let new_time = if clip.duration <= 0.0 {
        0.0
    } else if state.looping {
        target_time.rem_euclid(clip.duration)
    } else {
        target_time.clamp(0.0, clip.duration)
    };

    state.prev_time = old_time;
    state.time = new_time;
    state.completed = false;
    state.started = true;

    if matches!(mode, SeekMode::EmitEvents) {
        if new_time > old_time {
            emit_events_forward(clip, old_time, new_time, layer_index, true, out_events);
        } else if new_time < old_time {
            emit_events_reverse(clip, old_time, new_time, layer_index, true, out_events);
        }
    }
}

fn should_emit(kind: EventKind, emit_gameplay: bool) -> bool {
    match kind {
        EventKind::Gameplay => emit_gameplay,
        EventKind::EditorMarker => false,
    }
}

fn emit_events_at_exact(
    clip: &SvgAnimClip,
    t: f32,
    layer_index: u16,
    emit_gameplay: bool,
    out: &mut Vec<FiredAnimEvent>,
) {
    for ev in &clip.events {
        if (ev.time - t).abs() <= 1e-6 && should_emit(ev.kind, emit_gameplay) {
            out.push(FiredAnimEvent::new(
                clip.id,
                ev.time,
                ev.name.clone(),
                ev.kind,
                ev.payload.clone(),
                layer_index,
            ));
        }
    }
}

/// Emits events in the half-open interval `(from, to]`.
fn emit_events_forward(
    clip: &SvgAnimClip,
    from: f32,
    to: f32,
    layer_index: u16,
    emit_gameplay: bool,
    out: &mut Vec<FiredAnimEvent>,
) {
    for ev in &clip.events {
        if ev.time > from && ev.time <= to && should_emit(ev.kind, emit_gameplay) {
            out.push(FiredAnimEvent::new(
                clip.id,
                ev.time,
                ev.name.clone(),
                ev.kind,
                ev.payload.clone(),
                layer_index,
            ));
        }
    }
}

/// Emits events in the half-open interval `[to, from)` in reverse chronological order.
fn emit_events_reverse(
    clip: &SvgAnimClip,
    from: f32,
    to: f32,
    layer_index: u16,
    emit_gameplay: bool,
    out: &mut Vec<FiredAnimEvent>,
) {
    for ev in clip.events.iter().rev() {
        if ev.time < from && ev.time >= to && should_emit(ev.kind, emit_gameplay) {
            out.push(FiredAnimEvent::new(
                clip.id,
                ev.time,
                ev.name.clone(),
                ev.kind,
                ev.payload.clone(),
                layer_index,
            ));
        }
    }
}
