//! Engine-level ECS audio subsystem integrating `replicant_audio` with `AssetServer`,
//! Cerberus scenes, Play-In-Editor isolation, and Wasm/Native scripting.

pub mod asset;
pub mod components;
pub mod cue;
pub mod system;

pub use asset::{
    AudioClipAsset, AudioClipAssetLoader, AudioStreamAsset, AudioStreamAssetLoader,
    DEFAULT_MAX_RESIDENT_CLIP_BYTES, DecodedAudioClip, DecodedAudioStream,
};
pub use components::{
    AudioListener, AudioSource, AudioTimeDomain, TYPE_NAME_AUDIO_LISTENER, TYPE_NAME_AUDIO_SOURCE,
    TYPE_NAME_AUDIO_WORLD_SETTINGS,
};
pub use cue::{
    CueSelectionMode, DecodedSoundCue, SoundCueAsset, SoundCueAssetLoader, SoundCueFile,
};
pub use system::{
    AudioBackendMode, AudioEvent, AudioSystem, apply_script_audio_command,
    forward_script_audio_events,
};
