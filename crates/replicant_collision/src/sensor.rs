//! Persistent sensor overlap tracking and deterministic Enter/Stay/Exit event generation.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::handle::ColliderHandle;

/// Ordered pair `(sensor, other)` tracked across fixed simulation ticks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SensorPair {
    pub sensor: ColliderHandle,
    pub other: ColliderHandle,
}

impl SensorPair {
    #[inline]
    #[must_use]
    pub const fn new(sensor: ColliderHandle, other: ColliderHandle) -> Self {
        Self { sensor, other }
    }
}

/// Explicit reason why a `TriggerExit` transition occurred.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TriggerExitReason {
    /// The two colliders physically separated.
    Separated,
    /// Either the sensor or the overlapping collider/entity was destroyed.
    Destroyed,
    /// Either collider was disabled.
    Disabled,
    /// Collision filter rules changed so the pair no longer interacts.
    FilterChanged,
    /// Isolation domain changed so the pair no longer shares an isolation layer.
    IsolationChanged,
}

/// Raw handle-level sensor transition emitted by `SensorState::diff_into`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RawSensorEvent {
    Enter(SensorPair),
    Stay(SensorPair),
    Exit {
        pair: SensorPair,
        reason: TriggerExitReason,
    },
}

impl RawSensorEvent {
    #[inline]
    #[must_use]
    pub const fn sort_key(&self) -> (u8, SensorPair) {
        match *self {
            Self::Enter(pair) => (0, pair),
            Self::Stay(pair) => (1, pair),
            Self::Exit { pair, .. } => (2, pair),
        }
    }
}

/// Maintains previous and current sensor overlap sets and emits deterministically sorted events.
#[derive(Debug, Default, Clone)]
pub struct SensorState {
    previous: HashSet<SensorPair>,
    current: HashSet<SensorPair>,
}

impl SensorState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears `current` in preparation for recording this tick's overlaps.
    pub fn begin_tick(&mut self) {
        self.current.clear();
    }

    /// Records an active overlap for the current tick.
    #[inline]
    pub fn record_overlap(&mut self, sensor: ColliderHandle, other: ColliderHandle) {
        self.current.insert(SensorPair::new(sensor, other));
    }

    /// Diffs `current` against `previous`, appends deterministically sorted events to `out`,
    /// and commits `current` as `previous`.
    ///
    /// `exit_reason` classifies why a previously active pair is no longer present.
    pub fn finish_tick_into<F>(&mut self, mut exit_reason: F, out: &mut Vec<RawSensorEvent>)
    where
        F: FnMut(SensorPair) -> TriggerExitReason,
    {
        let start_len = out.len();

        for &pair in &self.current {
            if self.previous.contains(&pair) {
                out.push(RawSensorEvent::Stay(pair));
            } else {
                out.push(RawSensorEvent::Enter(pair));
            }
        }

        for &pair in &self.previous {
            if !self.current.contains(&pair) {
                let reason = exit_reason(pair);
                out.push(RawSensorEvent::Exit { pair, reason });
            }
        }

        // Never depend on HashSet iteration order.
        out[start_len..].sort_by_key(RawSensorEvent::sort_key);

        std::mem::swap(&mut self.previous, &mut self.current);
        self.current.clear();
    }

    #[inline]
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.previous.len()
    }

    pub fn clear(&mut self) {
        self.previous.clear();
        self.current.clear();
    }
}
