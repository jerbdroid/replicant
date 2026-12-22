//! Engine-level frame time (`Time`) and fixed-timestep (`FixedTime`) resources.
//!
//! Both resources store all durations internally as [`std::time::Duration`] (96-bit
//! nanosecond precision) to avoid floating-point accumulation drift over long
//! sessions, while exposing convenient `f32` and `f64` second accessors.
//!
//! - [`Time`] tracks both **virtual (scaled, clamped, pausable)** game time and
//!   **real (unscaled wall-clock)** time for each render frame.
//! - [`FixedTime`] accumulates virtual delta time and drives deterministic
//!   fixed-step simulation ticks (`0..=max_steps_per_frame` per render frame)
//!   with spiral-of-death protection and an [`FixedTime::overstep_fraction`]
//!   interpolation alpha in `[0.0, 1.0)`.

use std::time::{Duration, Instant};

/// Default maximum clamped frame delta (`100 ms`).
pub const DEFAULT_MAX_DELTA: Duration = Duration::from_millis(100);

/// Default fixed simulation rate (`60 Hz`).
pub const DEFAULT_FIXED_HZ: f64 = 60.0;

/// Default maximum number of fixed simulation steps executed in a single render frame.
pub const DEFAULT_MAX_FIXED_STEPS_PER_FRAME: u32 = 8;

/// Per-frame engine clock resource stored in [`cerberus::ecs::World`].
///
/// Automatically registered by [`crate::runtime::EngineRuntime`] and advanced once
/// per frame by [`crate::runtime::EngineRuntime::step`] /
/// [`crate::runtime::EngineRuntime::step_frame`].
#[derive(Debug, Clone)]
pub struct Time {
    last_instant: Option<Instant>,
    raw_delta: Duration,
    real_elapsed: Duration,
    delta: Duration,
    elapsed: Duration,
    time_scale: f64,
    paused: bool,
    max_delta: Duration,
    frame_count: u64,
}

impl Default for Time {
    fn default() -> Self {
        Self::new()
    }
}

impl Time {
    /// Creates a new `Time` resource with `time_scale = 1.0`, unpaused, and
    /// `max_delta = 100ms`.
    ///
    /// The wall-clock anchor starts unset (`None`) so the first [`Time::advance`]
    /// call yields a zero delta rather than counting startup/loading time.
    #[must_use]
    pub fn new() -> Self {
        Self {
            last_instant: None,
            raw_delta: Duration::ZERO,
            real_elapsed: Duration::ZERO,
            delta: Duration::ZERO,
            elapsed: Duration::ZERO,
            time_scale: 1.0,
            paused: false,
            max_delta: DEFAULT_MAX_DELTA,
            frame_count: 0,
        }
    }

    /// Advances the clock using [`Instant::now()`].
    pub fn advance(&mut self) {
        self.advance_to(Instant::now());
    }

    /// Advances the clock to an explicit [`Instant`].
    ///
    /// On the first call (or immediately after [`Time::reset_clock`]), sets the
    /// anchor to `now` and advances by [`Duration::ZERO`].
    pub fn advance_to(&mut self, now: Instant) {
        let raw_delta = match self.last_instant {
            Some(prev) => now.saturating_duration_since(prev),
            None => Duration::ZERO,
        };
        self.last_instant = Some(now);
        self.apply_raw_delta(raw_delta);
    }

    /// Advances the clock by an explicit `raw_delta` without reading the OS clock.
    ///
    /// Ideal for deterministic tests, headless renders, replays, and benchmarks.
    pub fn advance_with_delta(&mut self, raw_delta: Duration) {
        if let Some(prev) = self.last_instant {
            self.last_instant = Some(prev + raw_delta);
        }
        self.apply_raw_delta(raw_delta);
    }

    /// Resets the wall-clock anchor so the next [`Time::advance`] call yields
    /// [`Duration::ZERO`].
    ///
    /// Useful right before entering the main loop after heavy startup work
    /// (shader compilation, asset loading, window creation).
    pub fn reset_clock(&mut self) {
        self.last_instant = None;
    }

    fn apply_raw_delta(&mut self, raw_delta: Duration) {
        self.raw_delta = raw_delta;
        self.real_elapsed = self.real_elapsed.saturating_add(raw_delta);

        let clamped = raw_delta.min(self.max_delta);
        let scaled = if self.paused || self.time_scale == 0.0 {
            Duration::ZERO
        } else if (self.time_scale - 1.0).abs() <= f64::EPSILON {
            clamped
        } else {
            let secs = clamped.as_secs_f64() * self.time_scale;
            if secs.is_finite() && secs >= 0.0 {
                Duration::try_from_secs_f64(secs).unwrap_or(Duration::MAX)
            } else {
                Duration::ZERO
            }
        };

        self.delta = scaled;
        self.elapsed = self.elapsed.saturating_add(scaled);
        self.frame_count = self.frame_count.saturating_add(1);
    }

    /// Virtual (clamped, scaled, pausable) delta for the current frame.
    #[inline]
    #[must_use]
    pub fn delta(&self) -> Duration {
        self.delta
    }

    /// Virtual delta in `f32` seconds.
    #[inline]
    #[must_use]
    pub fn delta_secs(&self) -> f32 {
        self.delta.as_secs_f32()
    }

    /// Virtual delta in `f64` seconds.
    #[inline]
    #[must_use]
    pub fn delta_secs_f64(&self) -> f64 {
        self.delta.as_secs_f64()
    }

    /// Total elapsed virtual (scaled, pausable) time.
    #[inline]
    #[must_use]
    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }

    /// Total elapsed virtual time in `f32` seconds.
    #[inline]
    #[must_use]
    pub fn elapsed_secs(&self) -> f32 {
        self.elapsed.as_secs_f32()
    }

    /// Total elapsed virtual time in `f64` seconds.
    #[inline]
    #[must_use]
    pub fn elapsed_secs_f64(&self) -> f64 {
        self.elapsed.as_secs_f64()
    }

    /// Unscaled, unclamped wall-clock delta for the current frame.
    #[inline]
    #[must_use]
    pub fn raw_delta(&self) -> Duration {
        self.raw_delta
    }

    /// Unscaled wall-clock delta in `f32` seconds.
    #[inline]
    #[must_use]
    pub fn raw_delta_secs(&self) -> f32 {
        self.raw_delta.as_secs_f32()
    }

    /// Unscaled wall-clock delta in `f64` seconds.
    #[inline]
    #[must_use]
    pub fn raw_delta_secs_f64(&self) -> f64 {
        self.raw_delta.as_secs_f64()
    }

    /// Total elapsed real (unscaled, unpaused) wall-clock time.
    #[inline]
    #[must_use]
    pub fn real_elapsed(&self) -> Duration {
        self.real_elapsed
    }

    /// Total elapsed real wall-clock time in `f32` seconds.
    #[inline]
    #[must_use]
    pub fn real_elapsed_secs(&self) -> f32 {
        self.real_elapsed.as_secs_f32()
    }

    /// Total elapsed real wall-clock time in `f64` seconds.
    #[inline]
    #[must_use]
    pub fn real_elapsed_secs_f64(&self) -> f64 {
        self.real_elapsed.as_secs_f64()
    }

    /// Configured virtual time scale (preserved while paused).
    #[inline]
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.time_scale
    }

    /// Effective virtual time scale (`0.0` while paused, otherwise [`Time::scale`]).
    #[inline]
    #[must_use]
    pub fn effective_scale(&self) -> f64 {
        if self.paused { 0.0 } else { self.time_scale }
    }

    /// Sets the virtual time scale.
    ///
    /// Negative, `NaN`, or infinite values are clamped/sanitized to `0.0`.
    pub fn set_scale(&mut self, scale: f64) {
        if scale.is_finite() && scale >= 0.0 {
            self.time_scale = scale;
        } else {
            self.time_scale = 0.0;
        }
    }

    /// Pauses virtual time without modifying [`Time::scale`].
    #[inline]
    pub fn pause(&mut self) {
        self.paused = true;
    }

    /// Resumes virtual time at the previously configured [`Time::scale`].
    #[inline]
    pub fn unpause(&mut self) {
        self.paused = false;
    }

    /// Toggles virtual time pause state.
    #[inline]
    pub fn toggle_pause(&mut self) {
        self.paused = !self.paused;
    }

    /// Returns `true` if virtual time is currently paused.
    #[inline]
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// Returns the maximum raw delta clamped into virtual time per frame.
    #[inline]
    #[must_use]
    pub fn max_delta(&self) -> Duration {
        self.max_delta
    }

    /// Sets the maximum raw delta clamped into virtual time per frame.
    #[inline]
    pub fn set_max_delta(&mut self, max_delta: Duration) {
        self.max_delta = max_delta;
    }

    /// Number of times [`Time`] has been advanced.
    #[inline]
    #[must_use]
    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }
}

/// Fixed-timestep accumulator resource stored in [`cerberus::ecs::World`].
///
/// Automatically registered by [`crate::runtime::EngineRuntime`] with a default
/// rate of `60 Hz` (`~16.667 ms`) and `max_steps_per_frame = 8`.
#[derive(Debug, Clone)]
pub struct FixedTime {
    timestep: Duration,
    accumulator: Duration,
    elapsed: Duration,
    tick_count: u64,
    steps_this_frame: u32,
    max_steps_per_frame: u32,
    dropped_time: Duration,
}

impl Default for FixedTime {
    fn default() -> Self {
        Self::from_hz(DEFAULT_FIXED_HZ)
    }
}

impl FixedTime {
    /// Creates a new `FixedTime` with an explicit fixed `timestep`.
    ///
    /// # Panics
    /// Panics if `timestep` is [`Duration::ZERO`].
    #[must_use]
    pub fn from_timestep(timestep: Duration) -> Self {
        assert!(!timestep.is_zero(), "FixedTime timestep must be non-zero");
        Self {
            timestep,
            accumulator: Duration::ZERO,
            elapsed: Duration::ZERO,
            tick_count: 0,
            steps_this_frame: 0,
            max_steps_per_frame: DEFAULT_MAX_FIXED_STEPS_PER_FRAME,
            dropped_time: Duration::ZERO,
        }
    }

    /// Creates a new `FixedTime` from a frequency in Hertz (e.g. `60.0`).
    ///
    /// # Panics
    /// Panics if `hz` is not finite or `<= 0.0`.
    #[must_use]
    pub fn from_hz(hz: f64) -> Self {
        assert!(
            hz.is_finite() && hz > 0.0,
            "FixedTime frequency must be finite and > 0"
        );
        Self::from_timestep(Duration::from_secs_f64(1.0 / hz))
    }

    /// Fixed duration of a single simulation tick.
    #[inline]
    #[must_use]
    pub fn timestep(&self) -> Duration {
        self.timestep
    }

    /// Alias for [`FixedTime::timestep`], matching [`Time::delta`].
    #[inline]
    #[must_use]
    pub fn delta(&self) -> Duration {
        self.timestep
    }

    /// Fixed timestep in `f32` seconds.
    #[inline]
    #[must_use]
    pub fn delta_secs(&self) -> f32 {
        self.timestep.as_secs_f32()
    }

    /// Fixed timestep in `f64` seconds.
    #[inline]
    #[must_use]
    pub fn delta_secs_f64(&self) -> f64 {
        self.timestep.as_secs_f64()
    }

    /// Updates the fixed timestep duration.
    ///
    /// # Panics
    /// Panics if `timestep` is [`Duration::ZERO`].
    pub fn set_timestep(&mut self, timestep: Duration) {
        assert!(!timestep.is_zero(), "FixedTime timestep must be non-zero");
        self.timestep = timestep;
    }

    /// Updates the fixed timestep from a frequency in Hertz.
    ///
    /// # Panics
    /// Panics if `hz` is not finite or `<= 0.0`.
    pub fn set_hz(&mut self, hz: f64) {
        assert!(
            hz.is_finite() && hz > 0.0,
            "FixedTime frequency must be finite and > 0"
        );
        self.timestep = Duration::from_secs_f64(1.0 / hz);
    }

    /// Maximum number of fixed ticks allowed in a single render frame.
    #[inline]
    #[must_use]
    pub fn max_steps_per_frame(&self) -> u32 {
        self.max_steps_per_frame
    }

    /// Sets the spiral-of-death cap on fixed ticks per render frame.
    #[inline]
    pub fn set_max_steps_per_frame(&mut self, max_steps: u32) {
        self.max_steps_per_frame = max_steps;
    }

    /// Unconsumed time remaining in the accumulator after fixed ticks.
    #[inline]
    #[must_use]
    pub fn overstep(&self) -> Duration {
        self.accumulator
    }

    /// Interpolation alpha in `[0.0, 1.0)` representing `overstep / timestep`.
    #[inline]
    #[must_use]
    pub fn overstep_fraction(&self) -> f32 {
        self.overstep_fraction_f64() as f32
    }

    /// Interpolation alpha in `[0.0, 1.0)` as `f64`.
    #[inline]
    #[must_use]
    pub fn overstep_fraction_f64(&self) -> f64 {
        let denom = self.timestep.as_secs_f64();
        if denom <= 0.0 {
            0.0
        } else {
            (self.accumulator.as_secs_f64() / denom).clamp(0.0, 1.0)
        }
    }

    /// Total simulated fixed time elapsed (`sum` of consumed timesteps).
    #[inline]
    #[must_use]
    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }

    /// Total simulated fixed time in `f32` seconds.
    #[inline]
    #[must_use]
    pub fn elapsed_secs(&self) -> f32 {
        self.elapsed.as_secs_f32()
    }

    /// Total simulated fixed time in `f64` seconds.
    #[inline]
    #[must_use]
    pub fn elapsed_secs_f64(&self) -> f64 {
        self.elapsed.as_secs_f64()
    }

    /// Total number of fixed simulation ticks executed.
    #[inline]
    #[must_use]
    pub fn tick_count(&self) -> u64 {
        self.tick_count
    }

    /// Number of fixed simulation ticks executed during the current render frame.
    #[inline]
    #[must_use]
    pub fn steps_this_frame(&self) -> u32 {
        self.steps_this_frame
    }

    /// Cumulative excess time discarded when [`FixedTime::max_steps_per_frame`] was reached.
    #[inline]
    #[must_use]
    pub fn dropped_time(&self) -> Duration {
        self.dropped_time
    }

    /// Resets per-frame step counters at the beginning of a render frame.
    #[inline]
    pub fn begin_frame(&mut self) {
        self.steps_this_frame = 0;
    }

    /// Feeds virtual delta time into the fixed-step accumulator.
    #[inline]
    pub fn accumulate(&mut self, delta: Duration) {
        self.accumulator = self.accumulator.saturating_add(delta);
    }

    /// Attempts to consume one fixed timestep from the accumulator.
    ///
    /// Returns `true` if a fixed tick should run. If the accumulator still has
    /// at least one full timestep remaining after reaching
    /// [`FixedTime::max_steps_per_frame`], the excess time is discarded into
    /// [`FixedTime::dropped_time`] to prevent spiral-of-death and `false` is
    /// returned.
    pub fn consume_step(&mut self) -> bool {
        if self.accumulator < self.timestep {
            return false;
        }
        if self.steps_this_frame >= self.max_steps_per_frame {
            self.dropped_time = self.dropped_time.saturating_add(self.accumulator);
            self.accumulator = Duration::ZERO;
            return false;
        }

        self.accumulator -= self.timestep;
        self.elapsed = self.elapsed.saturating_add(self.timestep);
        self.tick_count = self.tick_count.saturating_add(1);
        self.steps_this_frame = self.steps_this_frame.saturating_add(1);
        true
    }

    /// Clears any unconsumed accumulator remainder without resetting `elapsed`
    /// or `tick_count`.
    #[inline]
    pub fn clear_accumulator(&mut self) {
        self.accumulator = Duration::ZERO;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_advance_and_reset_clock_yield_zero_delta() {
        let mut time = Time::new();
        let t0 = Instant::now();

        time.advance_to(t0);
        assert_eq!(time.raw_delta(), Duration::ZERO);
        assert_eq!(time.delta(), Duration::ZERO);
        assert_eq!(time.frame_count(), 1);

        time.advance_to(t0 + Duration::from_millis(16));
        assert_eq!(time.raw_delta(), Duration::from_millis(16));
        assert_eq!(time.delta(), Duration::from_millis(16));
        assert_eq!(time.elapsed(), Duration::from_millis(16));

        // Simulate a long loading stall followed by reset_clock().
        time.reset_clock();
        time.advance_to(t0 + Duration::from_secs(10));
        assert_eq!(time.raw_delta(), Duration::ZERO);
        assert_eq!(time.delta(), Duration::ZERO);
        assert_eq!(time.elapsed(), Duration::from_millis(16));
    }

    #[test]
    fn max_delta_clamps_virtual_but_preserves_raw_delta() {
        let mut time = Time::new();
        assert_eq!(time.max_delta(), Duration::from_millis(100));

        time.advance_with_delta(Duration::from_secs(5));
        assert_eq!(time.raw_delta(), Duration::from_secs(5));
        assert_eq!(time.real_elapsed(), Duration::from_secs(5));
        assert_eq!(time.delta(), Duration::from_millis(100));
        assert_eq!(time.elapsed(), Duration::from_millis(100));
    }

    #[test]
    fn time_scale_and_pause_preserve_scale_and_real_clock() {
        let mut time = Time::new();
        time.set_scale(0.5);
        time.advance_with_delta(Duration::from_millis(20));
        assert_eq!(time.delta(), Duration::from_millis(10));
        assert_eq!(time.elapsed(), Duration::from_millis(10));
        assert_eq!(time.real_elapsed(), Duration::from_millis(20));

        time.pause();
        assert!(time.is_paused());
        assert_eq!(time.scale(), 0.5);
        assert_eq!(time.effective_scale(), 0.0);

        time.advance_with_delta(Duration::from_millis(40));
        assert_eq!(time.delta(), Duration::ZERO);
        assert_eq!(time.elapsed(), Duration::from_millis(10));
        assert_eq!(time.raw_delta(), Duration::from_millis(40));
        assert_eq!(time.real_elapsed(), Duration::from_millis(60));

        time.unpause();
        assert_eq!(time.effective_scale(), 0.5);
        time.advance_with_delta(Duration::from_millis(20));
        assert_eq!(time.delta(), Duration::from_millis(10));
        assert_eq!(time.elapsed(), Duration::from_millis(20));

        // Negative, NaN, and infinite scales sanitize to 0.0.
        for bad in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            time.set_scale(bad);
            assert_eq!(time.scale(), 0.0);
        }
    }

    #[test]
    fn fixed_time_accumulates_non_integer_frame_rates_and_overstep() {
        let mut fixed = FixedTime::from_hz(60.0);
        let frame_144hz = Duration::from_secs_f64(1.0 / 144.0);

        let mut total_steps = 0u64;
        for _ in 0..144 {
            fixed.begin_frame();
            fixed.accumulate(frame_144hz);
            while fixed.consume_step() {
                total_steps += 1;
            }
            let alpha = fixed.overstep_fraction();
            assert!((0.0..1.0).contains(&alpha), "alpha out of range: {alpha}");
        }

        // 144 frames at 144 Hz = 1.0s => ~60 fixed ticks (59 or 60 depending on ns rounding).
        assert!(
            (59..=60).contains(&total_steps),
            "expected 59..=60 ticks, got {total_steps}"
        );
        assert_eq!(fixed.tick_count(), total_steps);
        assert_eq!(fixed.dropped_time(), Duration::ZERO);
    }

    #[test]
    fn fixed_time_caps_spiral_of_death_and_records_dropped_time() {
        let mut fixed = FixedTime::from_timestep(Duration::from_millis(10));
        fixed.set_max_steps_per_frame(4);

        fixed.begin_frame();
        fixed.accumulate(Duration::from_millis(100));

        let mut ran = 0;
        while fixed.consume_step() {
            ran += 1;
        }
        assert_eq!(ran, 4);
        assert_eq!(fixed.steps_this_frame(), 4);
        assert_eq!(fixed.tick_count(), 4);
        assert_eq!(fixed.elapsed(), Duration::from_millis(40));
        assert_eq!(fixed.overstep(), Duration::ZERO);
        assert_eq!(fixed.dropped_time(), Duration::from_millis(60));
    }
}
