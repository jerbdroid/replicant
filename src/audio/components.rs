//! ECS audio components and scene-serializable authoring types.

use replicant_audio::{AudioBusId, LoopRegion, SpatialMode, UnderrunPolicy, VoiceParams};
use serde::{Deserialize, Serialize};

use crate::scene::LayerMask;

pub const TYPE_NAME_AUDIO_SOURCE: &str = "replicant::AudioSource";
pub const TYPE_NAME_AUDIO_LISTENER: &str = "replicant::AudioListener";
pub const TYPE_NAME_AUDIO_WORLD_SETTINGS: &str = "replicant::AudioWorldSettings";

/// Active audio listener component attached to a primary `Camera` / `Camera2d` or player entity.
///
/// v1 enforces a single active simulating listener per audio world (deterministic lowest-entity
/// tie-break with a diagnostic warning if multiple are active simultaneously).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioListener {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Optional isolation layer mask controlling which scenes/layers this listener hears.
    #[serde(default = "default_layer_mask_all")]
    pub layer_mask: LayerMask,
    /// Hint for debug gizmos and 2D-first worlds (listener orientation still reads `GlobalTransform`).
    #[serde(default)]
    pub is_2d: bool,
}

const fn default_layer_mask_all() -> LayerMask {
    LayerMask::ALL
}

impl Default for AudioListener {
    fn default() -> Self {
        Self {
            enabled: true,
            layer_mask: LayerMask::ALL,
            is_2d: false,
        }
    }
}

impl AudioListener {
    #[must_use]
    pub const fn new_3d() -> Self {
        Self {
            enabled: true,
            layer_mask: LayerMask::ALL,
            is_2d: false,
        }
    }

    #[must_use]
    pub const fn new_2d() -> Self {
        Self {
            enabled: true,
            layer_mask: LayerMask::ALL,
            is_2d: true,
        }
    }
}

/// Time & pause domain governing how an [`AudioSource`] responds to scene pause and time scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum AudioTimeDomain {
    /// Pauses when the owning scene pauses and scales playback rate with `SceneTime::scale`.
    #[default]
    Scene,
    /// Pauses when the owning scene pauses, ignoring `SceneTime::scale`.
    Unscaled,
    /// Never pauses or scales with scene time (e.g. UI clicks, editor preview).
    Ui,
}

const fn default_one() -> f32 {
    1.0
}

const fn default_true() -> bool {
    true
}

const fn default_sfx_bus() -> AudioBusId {
    AudioBusId::SFX
}

const fn default_priority() -> u8 {
    128
}

/// Authored ECS component representing an audio emitter bound to a logical asset path.
///
/// Serializes cleanly in `.rscene.ron` and `.rprefab.ron` using logical `AssetPath` strings
/// (never raw handles or runtime `VoiceId`s). Runtime voice tracking and dirty-only parameter
/// synchronization are managed by [`crate::audio::AudioSystem`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioSource {
    /// Logical asset path (e.g. `"audio/jump.wav"` or `"assets://audio/bgm.ogg"`).
    pub path: String,
    #[serde(default = "default_sfx_bus")]
    pub bus: AudioBusId,
    #[serde(default)]
    pub spatial: SpatialMode,
    #[serde(default)]
    pub time_domain: AudioTimeDomain,
    #[serde(default = "default_one")]
    pub volume: f32,
    #[serde(default = "default_one")]
    pub pitch: f32,
    #[serde(default)]
    pub pan: f32,
    #[serde(default)]
    pub looping: bool,
    /// When `true`, streams compressed audio via `AudioStreamAsset` + `StreamScheduler`
    /// instead of decoding the full file into resident PCM RAM.
    #[serde(default)]
    pub streaming: bool,
    /// Optional frame-accurate loop region (`[start_frame, end_frame)`) for streaming sources.
    #[serde(default)]
    pub loop_region: Option<LoopRegion>,
    /// Underrun cursor policy for streaming sources.
    #[serde(default)]
    pub underrun_policy: UnderrunPolicy,
    #[serde(default = "default_true")]
    pub play_on_spawn: bool,
    #[serde(default = "default_priority")]
    pub priority: u8,
}

impl Default for AudioSource {
    fn default() -> Self {
        Self {
            path: String::new(),
            bus: AudioBusId::SFX,
            spatial: SpatialMode::NonSpatial,
            time_domain: AudioTimeDomain::Scene,
            volume: 1.0,
            pitch: 1.0,
            pan: 0.0,
            looping: false,
            streaming: false,
            loop_region: None,
            underrun_policy: UnderrunPolicy::FreezeCursor,
            play_on_spawn: true,
            priority: default_priority(),
        }
    }
}

impl AudioSource {
    #[must_use]
    pub fn new(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            ..Self::default()
        }
    }

    #[must_use]
    pub fn with_bus(mut self, bus: AudioBusId) -> Self {
        self.bus = bus;
        self
    }

    #[must_use]
    pub fn with_volume(mut self, volume: f32) -> Self {
        self.volume = volume;
        self
    }

    #[must_use]
    pub fn with_looping(mut self, looping: bool) -> Self {
        self.looping = looping;
        self
    }

    #[must_use]
    pub fn with_play_on_spawn(mut self, play_on_spawn: bool) -> Self {
        self.play_on_spawn = play_on_spawn;
        self
    }

    #[must_use]
    pub fn with_time_domain(mut self, domain: AudioTimeDomain) -> Self {
        self.time_domain = domain;
        self
    }

    #[must_use]
    pub fn with_spatial(mut self, spatial: SpatialMode) -> Self {
        self.spatial = spatial;
        self
    }

    #[must_use]
    pub fn with_streaming(mut self, streaming: bool) -> Self {
        self.streaming = streaming;
        self
    }

    #[must_use]
    pub fn with_loop_region(mut self, region: LoopRegion) -> Self {
        self.loop_region = Some(region);
        self
    }

    /// Computes clamped, finite [`VoiceParams`] applying an optional scene time scale.
    #[must_use]
    pub fn effective_voice_params(&self, scene_time_scale: f32) -> VoiceParams {
        let vol = if self.volume.is_finite() {
            self.volume.max(0.0)
        } else {
            0.0
        };
        let base_pitch = if self.pitch.is_finite() && self.pitch > 0.0 {
            self.pitch
        } else {
            1.0
        };
        let scaled_pitch = match self.time_domain {
            AudioTimeDomain::Scene => {
                let s = if scene_time_scale.is_finite() && scene_time_scale > 0.0 {
                    scene_time_scale
                } else {
                    1.0
                };
                (base_pitch * s).clamp(0.05, 8.0)
            }
            AudioTimeDomain::Unscaled | AudioTimeDomain::Ui => base_pitch.clamp(0.05, 8.0),
        };
        let pan = if self.pan.is_finite() {
            self.pan.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        VoiceParams {
            volume: vol,
            pitch: scaled_pitch,
            pan,
        }
    }
}
