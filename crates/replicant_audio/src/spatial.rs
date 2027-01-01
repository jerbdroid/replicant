//! Phase 3: Real-time-safe 2D & 3D stereo spatialization (distance attenuation, equal-power
//! stereo panning, 3D directional cones, and safe Doppler pitch shifting).
//!
//! Coordinate conventions (matching Replicant world space):
//! - Right-handed 3D: `+X` right, `+Y` up, `-Z` forward.
//! - Right-handed 2D: `+X` right, `+Y` up.
//! - All velocities are in world units/second; distances are scaled by `AudioWorldSettings::units_per_meter`.

use serde::{Deserialize, Serialize};

use crate::types::{AudioError, ListenerState};

/// World-level acoustic settings shared across a scene or audio world.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AudioWorldSettings {
    /// World units per acoustic meter (`1.0` for 3D meters; e.g. `100.0` for 2D pixel worlds).
    pub units_per_meter: f32,
    /// Speed of sound in meters/second (default `343.0`).
    pub speed_of_sound: f32,
    /// Global Doppler multiplier (`1.0` realistic; `0.0` disables Doppler globally).
    pub doppler_factor: f32,
}

impl Default for AudioWorldSettings {
    fn default() -> Self {
        Self {
            units_per_meter: 1.0,
            speed_of_sound: 343.0,
            doppler_factor: 1.0,
        }
    }
}

impl AudioWorldSettings {
    /// Validates that all settings are finite and within physically meaningful bounds.
    pub fn validate(&self) -> Result<(), AudioError> {
        if !self.units_per_meter.is_finite() || self.units_per_meter <= 0.0 {
            return Err(AudioError::InvalidParameters(
                "units_per_meter must be finite and > 0",
            ));
        }
        if !self.speed_of_sound.is_finite() || self.speed_of_sound <= 0.0 {
            return Err(AudioError::InvalidParameters(
                "speed_of_sound must be finite and > 0",
            ));
        }
        if !self.doppler_factor.is_finite() || self.doppler_factor < 0.0 {
            return Err(AudioError::InvalidParameters(
                "doppler_factor must be finite and >= 0",
            ));
        }
        Ok(())
    }

    /// Returns a sanitized copy safe for RT math (never NaN/Inf/zero-divisor).
    #[inline]
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            units_per_meter: if self.units_per_meter.is_finite() && self.units_per_meter > 0.0 {
                self.units_per_meter
            } else {
                1.0
            },
            speed_of_sound: if self.speed_of_sound.is_finite() && self.speed_of_sound > 0.0 {
                self.speed_of_sound
            } else {
                343.0
            },
            doppler_factor: if self.doppler_factor.is_finite() && self.doppler_factor >= 0.0 {
                self.doppler_factor
            } else {
                0.0
            },
        }
    }
}

/// Distance attenuation curve model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum AttenuationModel {
    #[default]
    InverseDistance,
    Linear,
    Exponential,
}

/// Policy applied when source-to-listener distance exceeds `max_distance`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum BeyondMaxDistancePolicy {
    /// Silence output (`gain = 0.0`).
    #[default]
    Mute,
    /// Clamp gain to `min_gain` (clamped into `[0.0, 1.0]`).
    ClampMinGain(f32),
    /// Silence output (`gain = 0.0`) and mark the voice immediately eligible for virtualization.
    Virtualize,
}

/// 3D directional sound cone aligned with the source's forward direction (`-Z` in local space).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DirectionalCone {
    /// Full inner cone angle in radians (`[0, 2*PI]`); gain is `1.0` inside `inner / 2`.
    pub inner_cone_angle: f32,
    /// Full outer cone angle in radians (`[inner, 2*PI]`); gain is `outer_cone_gain` outside `outer / 2`.
    pub outer_cone_angle: f32,
    /// Attenuation factor outside the outer cone (`[0.0, 1.0]`).
    pub outer_cone_gain: f32,
}

impl Default for DirectionalCone {
    fn default() -> Self {
        Self {
            inner_cone_angle: std::f32::consts::FRAC_PI_3, // 60 deg
            outer_cone_angle: std::f32::consts::FRAC_PI_2, // 90 deg
            outer_cone_gain: 0.25,
        }
    }
}

impl DirectionalCone {
    pub fn validate(&self) -> Result<(), AudioError> {
        let tau = std::f32::consts::TAU;
        if !self.inner_cone_angle.is_finite()
            || !self.outer_cone_angle.is_finite()
            || !self.outer_cone_gain.is_finite()
        {
            return Err(AudioError::InvalidParameters(
                "directional cone parameters must be finite",
            ));
        }
        if !(0.0..=tau).contains(&self.inner_cone_angle)
            || !(self.inner_cone_angle..=tau).contains(&self.outer_cone_angle)
        {
            return Err(AudioError::InvalidParameters(
                "directional cone requires 0 <= inner_cone_angle <= outer_cone_angle <= 2*PI",
            ));
        }
        if !(0.0..=1.0).contains(&self.outer_cone_gain) {
            return Err(AudioError::InvalidParameters(
                "outer_cone_gain must be in [0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

/// 2D stereo spatialization parameters (XY plane).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Spatial2dSettings {
    /// Reference distance in meters (`> 0`). Within `ref_distance`, distance gain is `1.0`.
    pub ref_distance: f32,
    /// Maximum distance in meters (`> ref_distance`).
    pub max_distance: f32,
    /// Attenuation rolloff factor (`>= 0`).
    pub rolloff: f32,
    pub attenuation: AttenuationModel,
    pub beyond_max: BeyondMaxDistancePolicy,
    /// Horizontal distance (meters) at which stereo pan reaches full left/right (`> 0`).
    pub pan_distance: f32,
    pub doppler_enabled: bool,
    pub min_doppler_pitch: f32,
    pub max_doppler_pitch: f32,
}

impl Default for Spatial2dSettings {
    fn default() -> Self {
        Self {
            ref_distance: 1.0,
            max_distance: 25.0,
            rolloff: 1.0,
            attenuation: AttenuationModel::InverseDistance,
            beyond_max: BeyondMaxDistancePolicy::Virtualize,
            pan_distance: 5.0,
            doppler_enabled: false,
            min_doppler_pitch: 0.5,
            max_doppler_pitch: 2.0,
        }
    }
}

impl Spatial2dSettings {
    pub fn validate(&self) -> Result<(), AudioError> {
        validate_distance_params(
            self.ref_distance,
            self.max_distance,
            self.rolloff,
            self.beyond_max,
            self.min_doppler_pitch,
            self.max_doppler_pitch,
        )?;
        if !self.pan_distance.is_finite() || self.pan_distance <= 0.0 {
            return Err(AudioError::InvalidParameters(
                "pan_distance must be finite and > 0",
            ));
        }
        Ok(())
    }
}

/// 3D stereo spatialization parameters (XYZ space).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Spatial3dSettings {
    /// Reference distance in meters (`> 0`).
    pub ref_distance: f32,
    /// Maximum distance in meters (`> ref_distance`).
    pub max_distance: f32,
    /// Attenuation rolloff factor (`>= 0`).
    pub rolloff: f32,
    pub attenuation: AttenuationModel,
    pub beyond_max: BeyondMaxDistancePolicy,
    /// Optional directional sound cone aligned with source forward (`-Z`).
    #[serde(default)]
    pub cone: Option<DirectionalCone>,
    pub doppler_enabled: bool,
    pub min_doppler_pitch: f32,
    pub max_doppler_pitch: f32,
}

impl Default for Spatial3dSettings {
    fn default() -> Self {
        Self {
            ref_distance: 1.0,
            max_distance: 50.0,
            rolloff: 1.0,
            attenuation: AttenuationModel::InverseDistance,
            beyond_max: BeyondMaxDistancePolicy::Virtualize,
            cone: None,
            doppler_enabled: false,
            min_doppler_pitch: 0.5,
            max_doppler_pitch: 2.0,
        }
    }
}

impl Spatial3dSettings {
    pub fn validate(&self) -> Result<(), AudioError> {
        validate_distance_params(
            self.ref_distance,
            self.max_distance,
            self.rolloff,
            self.beyond_max,
            self.min_doppler_pitch,
            self.max_doppler_pitch,
        )?;
        if let Some(cone) = &self.cone {
            cone.validate()?;
        }
        Ok(())
    }
}

/// Spatialization mode of an audio source or voice.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum SpatialMode {
    #[default]
    NonSpatial,
    Spatial2d(Spatial2dSettings),
    Spatial3d(Spatial3dSettings),
}

impl SpatialMode {
    pub fn validate(&self) -> Result<(), AudioError> {
        match self {
            Self::NonSpatial => Ok(()),
            Self::Spatial2d(s) => s.validate(),
            Self::Spatial3d(s) => s.validate(),
        }
    }
}

/// Complete spatial emitter state passed to the RT mixer via `PlayRequest` and coalesced updates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialSourceState {
    pub mode: SpatialMode,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub velocity: [f32; 3],
}

impl Default for SpatialSourceState {
    fn default() -> Self {
        Self {
            mode: SpatialMode::NonSpatial,
            position: [0.0, 0.0, 0.0],
            forward: [0.0, 0.0, -1.0],
            velocity: [0.0, 0.0, 0.0],
        }
    }
}

impl SpatialSourceState {
    pub fn validate(&self) -> Result<(), AudioError> {
        self.mode.validate()?;
        if !vec3_is_finite(self.position)
            || !vec3_is_finite(self.forward)
            || !vec3_is_finite(self.velocity)
        {
            return Err(AudioError::InvalidParameters(
                "spatial position, forward, and velocity must be finite",
            ));
        }
        Ok(())
    }
}

/// Output of RT spatial evaluation for a single voice against the current listener.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialEvaluation {
    pub distance_gain: f32,
    pub cone_gain: f32,
    /// Resulting stereo pan in `[-1.0, 1.0]` (`None` for non-spatial so voice's own `pan` is used).
    pub pan_override: Option<f32>,
    /// Multiplicative Doppler pitch ratio (`1.0` when disabled or stationary).
    pub doppler_pitch: f32,
    /// `true` when `BeyondMaxDistancePolicy::Virtualize` triggered beyond `max_distance`.
    pub virtualize_hint: bool,
}

impl Default for SpatialEvaluation {
    fn default() -> Self {
        Self {
            distance_gain: 1.0,
            cone_gain: 1.0,
            pan_override: None,
            doppler_pitch: 1.0,
            virtualize_hint: false,
        }
    }
}

/// Evaluates 2D/3D distance attenuation, stereo panning, directional cone, and safe Doppler.
///
/// Pure, panic-free, zero-allocation RT function.
#[must_use]
pub fn evaluate_spatial(
    world: AudioWorldSettings,
    listener: ListenerState,
    source: SpatialSourceState,
) -> SpatialEvaluation {
    let world = world.sanitized();

    match source.mode {
        SpatialMode::NonSpatial => SpatialEvaluation::default(),
        SpatialMode::Spatial2d(cfg) => {
            let dx = source.position[0] - listener.position[0];
            let dy = source.position[1] - listener.position[1];
            let dist_world = (dx * dx + dy * dy).sqrt();
            let dist_m = if dist_world.is_finite() {
                dist_world / world.units_per_meter
            } else {
                cfg.max_distance + 1.0
            };

            let (distance_gain, virtualize_hint) = eval_attenuation(
                dist_m,
                cfg.ref_distance,
                cfg.max_distance,
                cfg.rolloff,
                cfg.attenuation,
                cfg.beyond_max,
            );

            // Project horizontal offset onto listener's 2D right vector (fallback +X).
            let rx = listener.right[0];
            let ry = listener.right[1];
            let r_len = (rx * rx + ry * ry).sqrt();
            let horiz_world = if r_len > 1e-5 {
                (dx * rx + dy * ry) / r_len
            } else {
                dx
            };
            let pan_dist = if cfg.pan_distance.is_finite() && cfg.pan_distance > 1e-5 {
                cfg.pan_distance
            } else {
                1.0
            };
            let pan = ((horiz_world / world.units_per_meter) / pan_dist).clamp(-1.0, 1.0);

            let doppler_pitch = if cfg.doppler_enabled && world.doppler_factor > 0.0 {
                eval_doppler(
                    [dx, dy, 0.0],
                    [source.velocity[0], source.velocity[1], 0.0],
                    [listener.velocity[0], listener.velocity[1], 0.0],
                    world,
                    cfg.min_doppler_pitch,
                    cfg.max_doppler_pitch,
                )
            } else {
                1.0
            };

            SpatialEvaluation {
                distance_gain,
                cone_gain: 1.0,
                pan_override: Some(pan),
                doppler_pitch,
                virtualize_hint,
            }
        }
        SpatialMode::Spatial3d(cfg) => {
            let dx = source.position[0] - listener.position[0];
            let dy = source.position[1] - listener.position[1];
            let dz = source.position[2] - listener.position[2];
            let dist_world = (dx * dx + dy * dy + dz * dz).sqrt();
            let dist_m = if dist_world.is_finite() {
                dist_world / world.units_per_meter
            } else {
                cfg.max_distance + 1.0
            };

            let (distance_gain, virtualize_hint) = eval_attenuation(
                dist_m,
                cfg.ref_distance,
                cfg.max_distance,
                cfg.rolloff,
                cfg.attenuation,
                cfg.beyond_max,
            );

            // Equal-power stereo pan from dot(dir_to_source, listener_right).
            let pan = if dist_world > 1e-5 && dist_world.is_finite() {
                let inv = 1.0 / dist_world;
                let dir = [dx * inv, dy * inv, dz * inv];
                let right = normalize_or_default(listener.right, [1.0, 0.0, 0.0]);
                dot3(dir, right).clamp(-1.0, 1.0)
            } else {
                0.0
            };

            // Directional cone (aligned with source forward; degenerate forward -> omnidirectional 1.0).
            let cone_gain = if let Some(cone) = cfg.cone {
                eval_directional_cone(cone, source.forward, [-dx, -dy, -dz])
            } else {
                1.0
            };

            let doppler_pitch = if cfg.doppler_enabled && world.doppler_factor > 0.0 {
                eval_doppler(
                    [dx, dy, dz],
                    source.velocity,
                    listener.velocity,
                    world,
                    cfg.min_doppler_pitch,
                    cfg.max_doppler_pitch,
                )
            } else {
                1.0
            };

            SpatialEvaluation {
                distance_gain,
                cone_gain,
                pan_override: Some(pan),
                doppler_pitch,
                virtualize_hint,
            }
        }
    }
}

/// Normative attenuation evaluation order (Rev 3 §6):
/// 1. Check `d > max_distance` against `BeyondMaxDistancePolicy`.
/// 2. Evaluate curve (`InverseDistance`, `Linear`, `Exponential`) for `d <= max_distance`.
/// 3. Apply `[min_gain, 1.0]` clamp.
fn eval_attenuation(
    dist_m: f32,
    ref_distance: f32,
    max_distance: f32,
    rolloff: f32,
    model: AttenuationModel,
    beyond_max: BeyondMaxDistancePolicy,
) -> (f32, bool) {
    let d_ref = if ref_distance.is_finite() && ref_distance > 1e-5 {
        ref_distance
    } else {
        1.0
    };
    let d_max = if max_distance.is_finite() && max_distance > d_ref {
        max_distance
    } else {
        d_ref + 1.0
    };
    let r = if rolloff.is_finite() && rolloff >= 0.0 {
        rolloff
    } else {
        1.0
    };

    // Step 1: Beyond max distance policy.
    if !dist_m.is_finite() || dist_m > d_max {
        return match beyond_max {
            BeyondMaxDistancePolicy::Mute => (0.0, false),
            BeyondMaxDistancePolicy::ClampMinGain(min_g) => {
                let g = if min_g.is_finite() {
                    min_g.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (g, false)
            }
            BeyondMaxDistancePolicy::Virtualize => (0.0, true),
        };
    }

    // Step 2: Curve evaluation within `[0, d_max]`.
    let d_eff = dist_m.max(d_ref);
    let raw_gain = if r == 0.0 {
        1.0
    } else {
        match model {
            AttenuationModel::InverseDistance => {
                let denom = d_ref + r * (d_eff - d_ref);
                if denom > 1e-6 { d_ref / denom } else { 1.0 }
            }
            AttenuationModel::Linear => {
                let span = d_max - d_ref;
                if span > 1e-6 {
                    1.0 - r * ((d_eff - d_ref) / span)
                } else {
                    1.0
                }
            }
            AttenuationModel::Exponential => (d_eff / d_ref).powf(-r),
        }
    };

    // Step 3: Clamp respecting `ClampMinGain` floor if configured.
    let min_floor = match beyond_max {
        BeyondMaxDistancePolicy::ClampMinGain(min_g) if min_g.is_finite() => min_g.clamp(0.0, 1.0),
        _ => 0.0,
    };
    let gain = if raw_gain.is_finite() {
        raw_gain.clamp(min_floor, 1.0)
    } else {
        min_floor
    };
    (gain, false)
}

fn eval_directional_cone(cone: DirectionalCone, source_forward: [f32; 3], to_listener: [f32; 3]) -> f32 {
    let f_len_sq = dot3(source_forward, source_forward);
    let d_len_sq = dot3(to_listener, to_listener);
    if !f_len_sq.is_finite() || f_len_sq <= 1e-8 || !d_len_sq.is_finite() || d_len_sq <= 1e-8 {
        return 1.0; // Unoriented or coincident -> omnidirectional
    }
    let f_hat = scale3(source_forward, 1.0 / f_len_sq.sqrt());
    let d_hat = scale3(to_listener, 1.0 / d_len_sq.sqrt());
    let cos_alpha = dot3(f_hat, d_hat).clamp(-1.0, 1.0);
    let alpha = cos_alpha.acos();

    let half_inner = (cone.inner_cone_angle * 0.5).clamp(0.0, std::f32::consts::PI);
    let half_outer = (cone.outer_cone_angle * 0.5).clamp(half_inner, std::f32::consts::PI);
    let outer_gain = cone.outer_cone_gain.clamp(0.0, 1.0);

    if alpha <= half_inner {
        1.0
    } else if alpha >= half_outer {
        outer_gain
    } else {
        let span = half_outer - half_inner;
        if span > 1e-6 {
            let t = (alpha - half_inner) / span;
            1.0 + (outer_gain - 1.0) * t
        } else {
            outer_gain
        }
    }
}

fn eval_doppler(
    listener_to_source_world: [f32; 3],
    source_vel_world: [f32; 3],
    listener_vel_world: [f32; 3],
    world: AudioWorldSettings,
    min_pitch: f32,
    max_pitch: f32,
) -> f32 {
    let dist_sq = dot3(listener_to_source_world, listener_to_source_world);
    if !dist_sq.is_finite() || dist_sq <= 1e-8 {
        return 1.0;
    }
    let dir = scale3(listener_to_source_world, 1.0 / dist_sq.sqrt());
    let inv_u = 1.0 / world.units_per_meter;

    // Radial velocity along listener -> source axis (positive = moving away, lowers pitch).
    let v_src = dot3(source_vel_world, dir) * inv_u;
    let v_lst = dot3(listener_vel_world, dir) * inv_u;
    let c = world.speed_of_sound;
    let f = world.doppler_factor;

    let denom = c + f * v_src;
    let numer = c + f * v_lst;
    let lo = if min_pitch.is_finite() && min_pitch > 0.0 {
        min_pitch
    } else {
        0.5
    };
    let hi = if max_pitch.is_finite() && max_pitch >= lo {
        max_pitch
    } else {
        2.0_f32.max(lo)
    };

    if denom <= 1e-3 || !denom.is_finite() || !numer.is_finite() {
        return hi;
    }
    (numer / denom).clamp(lo, hi)
}

fn validate_distance_params(
    ref_distance: f32,
    max_distance: f32,
    rolloff: f32,
    beyond_max: BeyondMaxDistancePolicy,
    min_doppler: f32,
    max_doppler: f32,
) -> Result<(), AudioError> {
    if !ref_distance.is_finite() || ref_distance <= 0.0 {
        return Err(AudioError::InvalidParameters(
            "ref_distance must be finite and > 0",
        ));
    }
    if !max_distance.is_finite() || max_distance <= ref_distance {
        return Err(AudioError::InvalidParameters(
            "max_distance must be finite and > ref_distance",
        ));
    }
    if !rolloff.is_finite() || rolloff < 0.0 {
        return Err(AudioError::InvalidParameters(
            "rolloff must be finite and >= 0",
        ));
    }
    if let BeyondMaxDistancePolicy::ClampMinGain(g) = beyond_max
        && (!g.is_finite() || !(0.0..=1.0).contains(&g))
    {
        return Err(AudioError::InvalidParameters(
            "ClampMinGain must be finite and within [0.0, 1.0]",
        ));
    }
    if !min_doppler.is_finite()
        || min_doppler <= 0.0
        || !max_doppler.is_finite()
        || max_doppler < min_doppler
    {
        return Err(AudioError::InvalidParameters(
            "Doppler pitch bounds must satisfy 0 < min_doppler_pitch <= max_doppler_pitch",
        ));
    }
    Ok(())
}

#[inline]
fn vec3_is_finite(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn scale3(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn normalize_or_default(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len_sq = dot3(v, v);
    if len_sq.is_finite() && len_sq > 1e-8 {
        scale3(v, 1.0 / len_sq.sqrt())
    } else {
        fallback
    }
}
