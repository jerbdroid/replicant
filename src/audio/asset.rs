//! Managed CPU-only audio clip asset ([`AudioClipAsset`]) and [`AudioClipAssetLoader`].
//!
//! Decodes WAV and OGG Vorbis (plus optional FLAC/MP3) on `AssetServer`'s background
//! decode thread and commits into `Assets<AudioClipAsset>` without requiring `GraphicsPlugin`.
//! Each hot-reload increments `generation` so [`crate::audio::AudioSystem`] publishes a new
//! `AudioResourceHandle` while existing playing voices finish cleanly on their original version.

use std::sync::Arc;

use replicant_assets::{Asset, AssetError, AssetLoader, GpuUploadContext, LoadContext, LoadedDependencies};
use replicant_audio::{AudioDecoder, PcmBuffer, decode_audio, open_stream_decoder};

/// Default maximum decoded PCM bytes allowed per resident clip (16 MiB ≈ 44 s stereo 48 kHz).
pub const DEFAULT_MAX_RESIDENT_CLIP_BYTES: usize = 16 * 1024 * 1024;

/// Decoded CPU payload produced off-thread by [`AudioClipAssetLoader`].
pub struct DecodedAudioClip {
    pub pcm: PcmBuffer,
}

/// Live resident audio clip stored in `Assets<AudioClipAsset>`.
///
/// The `generation` counter increments on every hot-reload commit so consumers can detect
/// new versions and publish a fresh `AudioResourceHandle` without disrupting active voices.
pub struct AudioClipAsset {
    pub pcm: Arc<PcmBuffer>,
    pub generation: u64,
}

impl AudioClipAsset {
    #[inline]
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.pcm.sample_rate()
    }

    #[inline]
    #[must_use]
    pub fn channels(&self) -> u16 {
        self.pcm.channels()
    }

    #[inline]
    #[must_use]
    pub fn frame_count(&self) -> u64 {
        self.pcm.frame_count()
    }

    #[inline]
    #[must_use]
    pub fn duration_secs(&self) -> f64 {
        let sr = self.pcm.sample_rate().max(1) as f64;
        self.pcm.frame_count() as f64 / sr
    }

    /// Creates a new owned [`PcmBuffer`] clone suitable for publishing into `AudioResourceTable`.
    #[must_use]
    pub fn clone_pcm_buffer(&self) -> PcmBuffer {
        PcmBuffer::new(
            self.pcm.samples().to_vec().into_boxed_slice(),
            self.pcm.channels(),
            self.pcm.sample_rate(),
        )
        .expect("AudioClipAsset always holds a valid PcmBuffer")
    }
}

impl Asset for AudioClipAsset {
    type Decoded = DecodedAudioClip;

    fn upload_gpu(
        decoded: Self::Decoded,
        existing: Option<&mut Self>,
        _ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError> {
        let next_gen = existing.map_or(1, |prev| prev.generation.wrapping_add(1).max(1));
        Ok(Self {
            pcm: Arc::new(decoded.pcm),
            generation: next_gen,
        })
    }
}

/// [`AssetLoader`] decoding `.wav`, `.ogg`, `.flac`, and `.mp3` files into [`AudioClipAsset`].
#[derive(Debug, Clone)]
pub struct AudioClipAssetLoader {
    pub max_decoded_bytes: usize,
}

impl Default for AudioClipAssetLoader {
    fn default() -> Self {
        Self {
            max_decoded_bytes: DEFAULT_MAX_RESIDENT_CLIP_BYTES,
        }
    }
}

impl AudioClipAssetLoader {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl AssetLoader for AudioClipAssetLoader {
    type Asset = AudioClipAsset;

    fn extensions(&self) -> &[&str] {
        &["wav", "ogg", "flac", "mp3"]
    }

    fn decode(
        &self,
        bytes: &[u8],
        _deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<DecodedAudioClip, AssetError> {
        let ext = ctx.uri().path.as_str().rsplit('.').next();
        let pcm = decode_audio(bytes, ext, self.max_decoded_bytes)
            .map_err(|e| AssetError::Decode(format!("audio decode failed for '{}': {e}", ctx.path())))?;
        Ok(DecodedAudioClip { pcm })
    }
}

// ---------------------------------------------------------------------------
// AudioStreamAsset (Phase 4 — compressed storage, zero full-file PCM decode)
// ---------------------------------------------------------------------------

/// Decoded header metadata + compressed bytes produced off-thread by [`AudioStreamAssetLoader`].
pub struct DecodedAudioStream {
    pub bytes: Arc<[u8]>,
    pub extension_hint: Option<String>,
    pub sample_rate: u32,
    pub channels: u16,
    pub total_frames: Option<u64>,
}

/// Streaming audio asset keeping compressed bytes in memory without decoding full-file PCM.
///
/// Each playing stream voice opens an independent [`AudioDecoder`] via [`Self::open_decoder`]
/// fed through `StreamScheduler` into a per-voice SPSC PCM ring.
pub struct AudioStreamAsset {
    pub bytes: Arc<[u8]>,
    pub extension_hint: Option<String>,
    pub sample_rate: u32,
    pub channels: u16,
    pub total_frames: Option<u64>,
    pub generation: u64,
}

impl AudioStreamAsset {
    /// Opens a fresh streaming [`AudioDecoder`] for playback.
    pub fn open_decoder(&self) -> Result<Box<dyn AudioDecoder>, replicant_audio::AudioDecodeError> {
        open_stream_decoder(Arc::clone(&self.bytes), self.extension_hint.as_deref())
    }

    #[inline]
    #[must_use]
    pub fn duration_secs(&self) -> Option<f64> {
        self.total_frames
            .map(|f| f as f64 / self.sample_rate.max(1) as f64)
    }
}

impl Asset for AudioStreamAsset {
    type Decoded = DecodedAudioStream;

    fn upload_gpu(
        decoded: Self::Decoded,
        existing: Option<&mut Self>,
        _ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError> {
        let next_gen = existing.map_or(1, |prev| prev.generation.wrapping_add(1).max(1));
        Ok(Self {
            bytes: decoded.bytes,
            extension_hint: decoded.extension_hint,
            sample_rate: decoded.sample_rate,
            channels: decoded.channels,
            total_frames: decoded.total_frames,
            generation: next_gen,
        })
    }
}

/// [`AssetLoader`] validating headers and storing compressed bytes for [`AudioStreamAsset`].
#[derive(Debug, Clone, Default)]
pub struct AudioStreamAssetLoader;

impl AudioStreamAssetLoader {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl AssetLoader for AudioStreamAssetLoader {
    type Asset = AudioStreamAsset;

    fn extensions(&self) -> &[&str] {
        &["wav", "ogg", "flac", "mp3"]
    }

    fn decode(
        &self,
        bytes: &[u8],
        _deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<DecodedAudioStream, AssetError> {
        let ext = ctx
            .uri()
            .path
            .as_str()
            .rsplit('.')
            .next()
            .map(ToOwned::to_owned);
        let shared: Arc<[u8]> = bytes.into();
        let probe = open_stream_decoder(Arc::clone(&shared), ext.as_deref()).map_err(|e| {
            AssetError::Decode(format!("audio stream header probe failed for '{}': {e}", ctx.path()))
        })?;
        Ok(DecodedAudioStream {
            bytes: shared,
            extension_hint: ext,
            sample_rate: probe.sample_rate(),
            channels: probe.channels(),
            total_frames: probe.total_frames(),
        })
    }
}
