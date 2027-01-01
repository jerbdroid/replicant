//! Guest-facing Wasm/Native scripting bindings for Replicant's Audio Engine.

use serde::{Deserialize, Serialize};

use crate::types::ScriptEntity;
use crate::value::{ScriptValue, to_script_value};
use crate::world::ScriptWorld;

/// Event channel carrying [`ScriptAudioEvent`] payloads from Host -> Scripts.
pub const AUDIO_EVENT_CHANNEL: &str = "replicant::audio::event";

/// Command channel carrying [`ScriptAudioCommand`] payloads from Scripts -> Host.
pub const AUDIO_COMMAND_CHANNEL: &str = "replicant::audio::command";

/// Opaque, generational script-side audio handle allocated synchronously by [`ScriptWorld`].
///
/// Maps 1-to-1 on the host to a generational `AudioRequestId` without exposing internal
/// mixer pointers or voice slots to guest scripts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScriptVoiceId(pub u64);

impl ScriptVoiceId {
    pub const INVALID: Self = Self(0);

    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }
}

/// Logical mixer bus target selectable from guest scripts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ScriptAudioBus {
    Master,
    Music,
    #[default]
    Sfx,
    Ambience,
    Voice,
    Ui,
    Custom(u16),
}

impl ScriptAudioBus {
    #[inline]
    #[must_use]
    pub const fn raw_id(self) -> u16 {
        match self {
            Self::Master => 0,
            Self::Music => 1,
            Self::Sfx => 2,
            Self::Ambience => 3,
            Self::Voice => 4,
            Self::Ui => 5,
            Self::Custom(id) => id,
        }
    }
}

/// Policy when a script requests playback of an audio asset that has not finished loading yet.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ScriptUnloadedAssetPolicy {
    /// Reject the play request immediately if the asset is not yet `Loaded`.
    RejectIfNotLoaded,
    /// Queue the request until loaded (up to `max_wait_secs`); automatically dropped if the
    /// owning scene stops simulating before the asset finishes loading.
    QueueUntilLoaded { max_wait_secs: f32 },
}

impl Default for ScriptUnloadedAssetPolicy {
    fn default() -> Self {
        Self::QueueUntilLoaded {
            max_wait_secs: 0.25,
        }
    }
}

/// Playback lifecycle event delivered from Host -> Scripts on [`AUDIO_EVENT_CHANNEL`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScriptAudioEvent {
    VoiceFinished {
        voice: ScriptVoiceId,
    },
    PlayRejected {
        voice: ScriptVoiceId,
        reason: String,
    },
}

/// Deferred audio command emitted by scripts on [`AUDIO_COMMAND_CHANNEL`] and validated/applied
/// by the host during sync-out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ScriptAudioCommand {
    PlayOneShot {
        voice: ScriptVoiceId,
        path: String,
        #[serde(default)]
        bus: ScriptAudioBus,
        #[serde(default = "default_one")]
        volume: f32,
        #[serde(default = "default_one")]
        pitch: f32,
        #[serde(default)]
        pan: f32,
        #[serde(default)]
        looping: bool,
        #[serde(default)]
        policy: ScriptUnloadedAssetPolicy,
    },
    PlayAt {
        voice: ScriptVoiceId,
        path: String,
        position: [f32; 3],
        #[serde(default)]
        bus: ScriptAudioBus,
        #[serde(default = "default_one")]
        volume: f32,
        #[serde(default = "default_one")]
        pitch: f32,
        #[serde(default = "default_one")]
        ref_distance: f32,
        #[serde(default = "default_max_dist")]
        max_distance: f32,
        #[serde(default)]
        policy: ScriptUnloadedAssetPolicy,
    },
    StopVoice {
        voice: ScriptVoiceId,
    },
    PauseVoice {
        voice: ScriptVoiceId,
        paused: bool,
    },
    SetVoiceParams {
        voice: ScriptVoiceId,
        volume: f32,
        pitch: f32,
        pan: f32,
    },
    PlayEntity {
        entity: ScriptEntity,
    },
    StopEntity {
        entity: ScriptEntity,
    },
    SetBusVolume {
        bus: ScriptAudioBus,
        volume: f32,
    },
    SetBusMuted {
        bus: ScriptAudioBus,
        muted: bool,
    },
}

const fn default_one() -> f32 {
    1.0
}

const fn default_max_dist() -> f32 {
    50.0
}

impl ScriptAudioCommand {
    /// Serializes and emits this command on [`AUDIO_COMMAND_CHANNEL`].
    pub fn emit(self, world: &mut ScriptWorld) {
        world.emit_event(AUDIO_COMMAND_CHANNEL, &self);
    }

    /// Encodes this command into a [`ScriptValue`].
    pub fn to_value(&self) -> Result<ScriptValue, String> {
        to_script_value(self).map_err(|e| e.to_string())
    }
}
