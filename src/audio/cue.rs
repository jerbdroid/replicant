//! Phase 5: Designer-facing [`SoundCueAsset`] (`.rcue.ron`) with clip variation selection,
//! volume/pitch randomization, retrigger cooldowns, and per-cue max polyphony.

use replicant_assets::{
    Asset, AssetDependency, AssetError, AssetLoader, AssetPath, GpuUploadContext, Handle,
    LoadContext, LoadedDependencies,
};
use replicant_audio::AudioBusId;
use serde::{Deserialize, Serialize};

use crate::audio::asset::AudioClipAsset;

/// Variation selection strategy for a [`SoundCueAsset`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CueSelectionMode {
    #[default]
    RandomNoRepeat,
    Random,
    RoundRobin,
    Sequential,
}

const fn default_unit_range() -> (f32, f32) {
    (1.0, 1.0)
}

const fn default_sfx_bus() -> AudioBusId {
    AudioBusId::SFX
}

/// On-disk RON representation of a `.rcue.ron` sound cue asset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoundCueFile {
    /// Logical paths to variation [`AudioClipAsset`]s (relative or `assets://...`).
    pub clips: Vec<String>,
    #[serde(default)]
    pub selection: CueSelectionMode,
    #[serde(default = "default_unit_range")]
    pub volume_range: (f32, f32),
    #[serde(default = "default_unit_range")]
    pub pitch_range: (f32, f32),
    #[serde(default = "default_sfx_bus")]
    pub bus: AudioBusId,
    /// Minimum seconds between consecutive triggers of this cue (`0.0` = no cooldown).
    #[serde(default)]
    pub cooldown_secs: f32,
    /// Maximum concurrent active voices from this cue (`0` = unlimited).
    #[serde(default)]
    pub max_polyphony: u32,
}

/// Decoded payload produced by [`SoundCueAssetLoader`].
pub struct DecodedSoundCue {
    pub clips: Vec<Handle<AudioClipAsset>>,
    pub selection: CueSelectionMode,
    pub volume_range: (f32, f32),
    pub pitch_range: (f32, f32),
    pub bus: AudioBusId,
    pub cooldown_secs: f32,
    pub max_polyphony: u32,
}

/// Live designer-facing sound cue asset holding strong handles to all variation clips.
pub struct SoundCueAsset {
    pub clips: Vec<Handle<AudioClipAsset>>,
    pub selection: CueSelectionMode,
    pub volume_range: (f32, f32),
    pub pitch_range: (f32, f32),
    pub bus: AudioBusId,
    pub cooldown_secs: f32,
    pub max_polyphony: u32,
    pub generation: u64,
}

impl Asset for SoundCueAsset {
    type Decoded = DecodedSoundCue;

    fn upload_gpu(
        decoded: Self::Decoded,
        existing: Option<&mut Self>,
        _ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError> {
        let next_gen = existing.map_or(1, |prev| prev.generation.wrapping_add(1).max(1));
        Ok(Self {
            clips: decoded.clips,
            selection: decoded.selection,
            volume_range: decoded.volume_range,
            pitch_range: decoded.pitch_range,
            bus: decoded.bus,
            cooldown_secs: decoded.cooldown_secs,
            max_polyphony: decoded.max_polyphony,
            generation: next_gen,
        })
    }
}

/// [`AssetLoader`] for `.rcue.ron` / `.rcue` files declaring typed [`AudioClipAsset`] dependencies.
#[derive(Debug, Clone, Default)]
pub struct SoundCueAssetLoader;

impl SoundCueAssetLoader {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl AssetLoader for SoundCueAssetLoader {
    type Asset = SoundCueAsset;

    fn extensions(&self) -> &[&str] {
        &["rcue.ron", "rcue"]
    }

    fn discover_dependencies(
        &self,
        bytes: &[u8],
        ctx: &LoadContext,
    ) -> Result<Vec<AssetDependency>, AssetError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|e| AssetError::Decode(format!("invalid UTF-8 in SoundCue: {e}")))?;
        let file: SoundCueFile = ron::from_str(text)
            .map_err(|e| AssetError::Decode(format!("failed to parse SoundCue RON: {e}")))?;

        let mut deps = Vec::with_capacity(file.clips.len());
        for rel in &file.clips {
            let uri = ctx.resolve_relative(rel)?;
            deps.push(AssetDependency::asset::<AudioClipAsset>(AssetPath::from(
                uri,
            )));
        }
        Ok(deps)
    }

    fn decode(
        &self,
        bytes: &[u8],
        deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<DecodedSoundCue, AssetError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|e| AssetError::Decode(format!("invalid UTF-8 in SoundCue: {e}")))?;
        let file: SoundCueFile = ron::from_str(text)
            .map_err(|e| AssetError::Decode(format!("failed to parse SoundCue RON: {e}")))?;

        let mut clips = Vec::with_capacity(file.clips.len());
        for rel in &file.clips {
            let uri = ctx.resolve_relative(rel)?;
            let path = AssetPath::from(uri);
            let handle = deps.handle::<AudioClipAsset>(&path).ok_or_else(|| {
                AssetError::Decode(format!("missing resolved clip dependency '{path}'"))
            })?;
            clips.push(handle);
        }

        let vol_lo = file.volume_range.0.clamp(0.0, 4.0);
        let vol_hi = file.volume_range.1.clamp(vol_lo, 4.0);
        let pitch_lo = file.pitch_range.0.clamp(0.05, 8.0);
        let pitch_hi = file.pitch_range.1.clamp(pitch_lo, 8.0);

        Ok(DecodedSoundCue {
            clips,
            selection: file.selection,
            volume_range: (vol_lo, vol_hi),
            pitch_range: (pitch_lo, pitch_hi),
            bus: file.bus,
            cooldown_secs: file.cooldown_secs.max(0.0),
            max_polyphony: file.max_polyphony,
        })
    }
}
