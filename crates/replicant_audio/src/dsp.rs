//! Phase 5: Engine-owned, real-time-safe DSP effects and lookahead master limiter.
//!
//! All DSP implementations preallocate their delay lines and state at construction and
//! uphold strict RT invariants during [`DspEffect::process`]: zero heap allocations,
//! zero locks, zero I/O, zero panics, and bounded per-frame work.

use std::f32::consts::PI;

use serde::{Deserialize, Serialize};

use crate::mixer::{MASTER_CEILING_LINEAR, soft_clip_master};

/// Processing context supplied to every [`DspEffect::process`] invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DspContext {
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: usize,
}

/// Preallocated interleaved stereo `f32` audio buffer view passed to [`DspEffect::process`].
pub struct AudioBuffer<'a> {
    samples: &'a mut [f32],
    channels: u16,
}

impl<'a> AudioBuffer<'a> {
    #[inline]
    #[must_use]
    pub fn new_interleaved(samples: &'a mut [f32], channels: u16) -> Self {
        Self {
            samples,
            channels: channels.max(1),
        }
    }

    #[inline]
    #[must_use]
    pub fn channels(&self) -> u16 {
        self.channels
    }

    #[inline]
    #[must_use]
    pub fn frames(&self) -> usize {
        self.samples.len() / (self.channels as usize)
    }

    #[inline]
    #[must_use]
    pub fn samples(&self) -> &[f32] {
        self.samples
    }

    #[inline]
    #[must_use]
    pub fn samples_mut(&mut self) -> &mut [f32] {
        self.samples
    }
}

/// Engine-owned real-time DSP effect contract (Rev 3 §5.3).
pub trait DspEffect: Send {
    fn reset(&mut self);
    fn set_bypass(&mut self, bypassed: bool);
    fn is_bypassed(&self) -> bool;
    fn process(&mut self, buffer: &mut AudioBuffer<'_>, ctx: &DspContext);
}

/// Serializable specification for engine-owned bus DSP effects.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum DspEffectSpec {
    Biquad {
        mode: BiquadMode,
        cutoff_hz: f32,
        q: f32,
    },
    Delay {
        delay_secs: f32,
        max_delay_secs: f32,
        feedback: f32,
        wet: f32,
        dry: f32,
    },
    Reverb {
        room_size: f32,
        damping: f32,
        wet: f32,
        dry: f32,
    },
}

impl DspEffectSpec {
    /// Instantiates a preallocated engine-owned [`DspEffect`] on the main thread.
    #[must_use]
    pub fn build(self, sample_rate: u32) -> Box<dyn DspEffect> {
        match self {
            Self::Biquad { mode, cutoff_hz, q } => {
                Box::new(BiquadFilter::new(mode, cutoff_hz, q, sample_rate))
            }
            Self::Delay {
                delay_secs,
                max_delay_secs,
                feedback,
                wet,
                dry,
            } => Box::new(StereoDelay::new(
                delay_secs,
                max_delay_secs,
                feedback,
                wet,
                dry,
                sample_rate,
            )),
            Self::Reverb {
                room_size,
                damping,
                wet,
                dry,
            } => Box::new(SchroederReverb::new(
                room_size,
                damping,
                wet,
                dry,
                sample_rate,
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// 1. BiquadFilter (LowPass / HighPass / BandPass — RBJ Audio EQ Cookbook)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BiquadMode {
    #[default]
    LowPass,
    HighPass,
    BandPass,
}

/// Stereo Direct Form II Transposed biquad filter.
pub struct BiquadFilter {
    mode: BiquadMode,
    cutoff_hz: f32,
    q: f32,
    sample_rate: u32,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: [f32; 2],
    z2: [f32; 2],
    bypassed: bool,
}

impl BiquadFilter {
    #[must_use]
    pub fn new(mode: BiquadMode, cutoff_hz: f32, q: f32, sample_rate: u32) -> Self {
        let mut f = Self {
            mode,
            cutoff_hz,
            q,
            sample_rate: sample_rate.max(1),
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: [0.0; 2],
            z2: [0.0; 2],
            bypassed: false,
        };
        f.recompute_coeffs();
        f
    }

    fn recompute_coeffs(&mut self) {
        let sr = self.sample_rate.max(1) as f32;
        let max_f = (sr * 0.45).max(20.0);
        let freq = if self.cutoff_hz.is_finite() {
            self.cutoff_hz.clamp(20.0, max_f)
        } else {
            1000.0
        };
        let q = if self.q.is_finite() {
            self.q.clamp(0.1, 20.0)
        } else {
            std::f32::consts::FRAC_1_SQRT_2
        };

        let w0 = 2.0 * PI * freq / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);

        let (b0, b1, b2, a0, a1, a2) = match self.mode {
            BiquadMode::LowPass => (
                (1.0 - cos_w0) * 0.5,
                1.0 - cos_w0,
                (1.0 - cos_w0) * 0.5,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            ),
            BiquadMode::HighPass => (
                (1.0 + cos_w0) * 0.5,
                -(1.0 + cos_w0),
                (1.0 + cos_w0) * 0.5,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            ),
            BiquadMode::BandPass => (
                alpha,
                0.0,
                -alpha,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            ),
        };

        let inv_a0 = if a0.abs() > 1e-8 { 1.0 / a0 } else { 1.0 };
        self.b0 = b0 * inv_a0;
        self.b1 = b1 * inv_a0;
        self.b2 = b2 * inv_a0;
        self.a1 = a1 * inv_a0;
        self.a2 = a2 * inv_a0;
    }
}

impl DspEffect for BiquadFilter {
    fn reset(&mut self) {
        self.z1 = [0.0; 2];
        self.z2 = [0.0; 2];
    }

    fn set_bypass(&mut self, bypassed: bool) {
        self.bypassed = bypassed;
    }

    fn is_bypassed(&self) -> bool {
        self.bypassed
    }

    fn process(&mut self, buffer: &mut AudioBuffer<'_>, ctx: &DspContext) {
        if self.bypassed {
            return;
        }
        if ctx.sample_rate != self.sample_rate && ctx.sample_rate > 0 {
            self.sample_rate = ctx.sample_rate;
            self.recompute_coeffs();
        }
        let samples = buffer.samples_mut();
        for frame in samples.as_chunks_mut::<2>().0 {
            for ch in 0..2 {
                let x = frame[ch];
                let y = self.b0 * x + self.z1[ch];
                self.z1[ch] = self.b1 * x - self.a1 * y + self.z2[ch];
                self.z2[ch] = self.b2 * x - self.a2 * y;
                frame[ch] = if y.is_finite() { y } else { 0.0 };
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. StereoDelay (preallocated circular line, tail preserved after input stops)
// ---------------------------------------------------------------------------

/// Preallocated stereo feedback delay effect preserving echo tails independently of voice lifetimes.
pub struct StereoDelay {
    line: Box<[[f32; 2]]>,
    write_pos: usize,
    delay_samples: usize,
    feedback: f32,
    wet: f32,
    dry: f32,
    bypassed: bool,
}

impl StereoDelay {
    #[must_use]
    pub fn new(
        delay_secs: f32,
        max_delay_secs: f32,
        feedback: f32,
        wet: f32,
        dry: f32,
        sample_rate: u32,
    ) -> Self {
        let sr = sample_rate.max(1) as f32;
        let max_s = if max_delay_secs.is_finite() {
            max_delay_secs.clamp(0.01, 5.0)
        } else {
            1.0
        };
        let cap = ((max_s * sr).ceil() as usize).max(64);
        let d_s = if delay_secs.is_finite() {
            delay_secs.clamp(0.001, max_s)
        } else {
            0.25
        };
        let delay_samples = ((d_s * sr).round() as usize).clamp(1, cap - 1);

        Self {
            line: vec![[0.0, 0.0]; cap].into_boxed_slice(),
            write_pos: 0,
            delay_samples,
            feedback: if feedback.is_finite() {
                feedback.clamp(0.0, 0.95)
            } else {
                0.35
            },
            wet: if wet.is_finite() {
                wet.clamp(0.0, 1.0)
            } else {
                0.35
            },
            dry: if dry.is_finite() {
                dry.clamp(0.0, 1.0)
            } else {
                1.0
            },
            bypassed: false,
        }
    }
}

impl DspEffect for StereoDelay {
    fn reset(&mut self) {
        self.line.fill([0.0, 0.0]);
        self.write_pos = 0;
    }

    fn set_bypass(&mut self, bypassed: bool) {
        self.bypassed = bypassed;
    }

    fn is_bypassed(&self) -> bool {
        self.bypassed
    }

    fn process(&mut self, buffer: &mut AudioBuffer<'_>, _ctx: &DspContext) {
        if self.bypassed {
            return;
        }
        let len = self.line.len();
        let samples = buffer.samples_mut();
        for frame in samples.as_chunks_mut::<2>().0 {
            let read_pos = (self.write_pos + len - self.delay_samples) % len;
            let delayed = self.line[read_pos];
            let in_l = frame[0];
            let in_r = frame[1];
            self.line[self.write_pos] = [
                (in_l + delayed[0] * self.feedback).clamp(-4.0, 4.0),
                (in_r + delayed[1] * self.feedback).clamp(-4.0, 4.0),
            ];
            self.write_pos = (self.write_pos + 1) % len;
            frame[0] = in_l * self.dry + delayed[0] * self.wet;
            frame[1] = in_r * self.dry + delayed[1] * self.wet;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. SchroederReverb (Freeverb-style comb + allpass stereo reverb, tail preserved)
// ---------------------------------------------------------------------------

struct CombFilter {
    buf: Box<[f32]>,
    idx: usize,
    filter_store: f32,
}

impl CombFilter {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0_f32; len.max(1)].into_boxed_slice(),
            idx: 0,
            filter_store: 0.0,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
        self.filter_store = 0.0;
    }

    #[inline]
    fn process(&mut self, input: f32, feedback: f32, damp1: f32, damp2: f32) -> f32 {
        let output = self.buf[self.idx];
        self.filter_store = output * damp2 + self.filter_store * damp1;
        self.buf[self.idx] = input + self.filter_store * feedback;
        self.idx = (self.idx + 1) % self.buf.len();
        output
    }
}

struct AllpassFilter {
    buf: Box<[f32]>,
    idx: usize,
}

impl AllpassFilter {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0_f32; len.max(1)].into_boxed_slice(),
            idx: 0,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let bufout = self.buf[self.idx];
        let output = -input + bufout;
        self.buf[self.idx] = input + bufout * 0.5;
        self.idx = (self.idx + 1) % self.buf.len();
        output
    }
}

/// Preallocated stereo Schroeder/Freeverb reverb preserving smooth tails after voices end.
pub struct SchroederReverb {
    combs_l: [CombFilter; 4],
    combs_r: [CombFilter; 4],
    allpass_l: [AllpassFilter; 2],
    allpass_r: [AllpassFilter; 2],
    feedback: f32,
    damp1: f32,
    damp2: f32,
    wet: f32,
    dry: f32,
    bypassed: bool,
}

impl SchroederReverb {
    #[must_use]
    pub fn new(room_size: f32, damping: f32, wet: f32, dry: f32, sample_rate: u32) -> Self {
        let scale = sample_rate.max(1) as f32 / 44_100.0;
        let s = |n: usize| ((n as f32 * scale).round() as usize).max(1);
        let spread = s(23);

        let room = if room_size.is_finite() {
            room_size.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let damp = if damping.is_finite() {
            damping.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let feedback = 0.70 + room * 0.26;
        let damp1 = damp * 0.4;
        let damp2 = 1.0 - damp1;

        Self {
            combs_l: [
                CombFilter::new(s(1116)),
                CombFilter::new(s(1188)),
                CombFilter::new(s(1277)),
                CombFilter::new(s(1356)),
            ],
            combs_r: [
                CombFilter::new(s(1116) + spread),
                CombFilter::new(s(1188) + spread),
                CombFilter::new(s(1277) + spread),
                CombFilter::new(s(1356) + spread),
            ],
            allpass_l: [AllpassFilter::new(s(556)), AllpassFilter::new(s(441))],
            allpass_r: [
                AllpassFilter::new(s(556) + spread),
                AllpassFilter::new(s(441) + spread),
            ],
            feedback,
            damp1,
            damp2,
            wet: if wet.is_finite() {
                wet.clamp(0.0, 1.0)
            } else {
                0.3
            },
            dry: if dry.is_finite() {
                dry.clamp(0.0, 1.0)
            } else {
                1.0
            },
            bypassed: false,
        }
    }
}

impl DspEffect for SchroederReverb {
    fn reset(&mut self) {
        for c in &mut self.combs_l {
            c.reset();
        }
        for c in &mut self.combs_r {
            c.reset();
        }
        for a in &mut self.allpass_l {
            a.reset();
        }
        for a in &mut self.allpass_r {
            a.reset();
        }
    }

    fn set_bypass(&mut self, bypassed: bool) {
        self.bypassed = bypassed;
    }

    fn is_bypassed(&self) -> bool {
        self.bypassed
    }

    fn process(&mut self, buffer: &mut AudioBuffer<'_>, _ctx: &DspContext) {
        if self.bypassed {
            return;
        }
        let samples = buffer.samples_mut();
        for frame in samples.as_chunks_mut::<2>().0 {
            let in_l = frame[0];
            let in_r = frame[1];
            let mono_in = (in_l + in_r) * 0.015;

            let mut out_l = 0.0_f32;
            let mut out_r = 0.0_f32;
            for c in &mut self.combs_l {
                out_l += c.process(mono_in, self.feedback, self.damp1, self.damp2);
            }
            for c in &mut self.combs_r {
                out_r += c.process(mono_in, self.feedback, self.damp1, self.damp2);
            }
            for a in &mut self.allpass_l {
                out_l = a.process(out_l);
            }
            for a in &mut self.allpass_r {
                out_r = a.process(out_r);
            }

            frame[0] = in_l * self.dry + out_l * self.wet;
            frame[1] = in_r * self.dry + out_r * self.wet;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. LookaheadLimiter (master brickwall limiter with -0.5 dBFS ceiling)
// ---------------------------------------------------------------------------

/// Preallocated stereo lookahead master limiter enforcing `MASTER_CEILING_LINEAR` (`-0.5 dBFS`).
pub struct LookaheadLimiter {
    delay_line: Box<[[f32; 2]]>,
    pos: usize,
    envelope: f32,
    release_coeff: f32,
    ceiling: f32,
}

impl LookaheadLimiter {
    #[must_use]
    pub fn new(sample_rate: u32, lookahead_ms: f32, release_ms: f32) -> Self {
        let sr = sample_rate.max(1) as f32;
        let delay_frames = ((lookahead_ms.clamp(0.5, 20.0) / 1000.0) * sr).round() as usize;
        let release_s = (release_ms.clamp(5.0, 500.0) / 1000.0) * sr;
        let release_coeff = (-1.0 / release_s.max(1.0)).exp();
        Self {
            delay_line: vec![[0.0, 0.0]; delay_frames.max(1)].into_boxed_slice(),
            pos: 0,
            envelope: 0.0,
            release_coeff,
            ceiling: MASTER_CEILING_LINEAR,
        }
    }

    pub fn reset(&mut self) {
        self.delay_line.fill([0.0, 0.0]);
        self.pos = 0;
        self.envelope = 0.0;
    }

    /// Processes interleaved stereo `f32` samples in-place, guaranteeing finite output
    /// bounded strictly by `[-MASTER_CEILING_LINEAR, MASTER_CEILING_LINEAR]`.
    pub fn process_interleaved(&mut self, interleaved_stereo: &mut [f32]) {
        let len = self.delay_line.len();
        for frame in interleaved_stereo.as_chunks_mut::<2>().0 {
            let in_l = if frame[0].is_finite() { frame[0] } else { 0.0 };
            let in_r = if frame[1].is_finite() { frame[1] } else { 0.0 };

            let peak = in_l.abs().max(in_r.abs());
            if peak > self.envelope {
                self.envelope = peak;
            } else {
                self.envelope = peak + self.release_coeff * (self.envelope - peak);
            }

            let delayed = self.delay_line[self.pos];
            self.delay_line[self.pos] = [in_l, in_r];
            self.pos = (self.pos + 1) % len;

            let gain = if self.envelope > self.ceiling {
                self.ceiling / self.envelope
            } else {
                1.0
            };

            // Final soft_clip_master guard guarantees zero inter-sample/transient overshoot.
            frame[0] = soft_clip_master(delayed[0] * gain);
            frame[1] = soft_clip_master(delayed[1] * gain);
        }
    }
}
