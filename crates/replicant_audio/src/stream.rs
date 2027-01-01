//! Phase 4: Real-time-safe audio streaming (`AudioDecoder`, `StreamPcmRing`, `SharedStreamSlots`,
//! and bounded `StreamScheduler`).
//!
//! Enforces the 3-position streaming model (Rev 3 §4):
//! 1. `logical_cursor` (owned by `RealTimeMixer`, advances during `Playing` and `Virtualized`).
//! 2. `decoder_cursor` (owned by `StreamScheduler`'s `AudioDecoder`).
//! 3. `ring_read` / `ring_write` (SPSC `StreamPcmRing`, single decoder producer, single RT consumer).

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::decode::{AudioDecodeError, downmix_to_stereo_if_needed};
use crate::types::AudioError;

/// Default maximum frames decoded per stream per scheduling quantum (round-robin fairness).
pub const DEFAULT_DECODE_QUANTUM_FRAMES: usize = 2048;

/// Sentinel value in `seek_requested_frame` meaning no seek is currently pending.
pub const NO_SEEK_REQUESTED: u64 = u64::MAX;

/// Generational handle referencing a preallocated stream slot in [`SharedStreamSlots`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StreamHandle {
    pub slot: u32,
    pub generation: u32,
}

impl StreamHandle {
    pub const INVALID: Self = Self {
        slot: u32::MAX,
        generation: 0,
    };

    #[inline]
    #[must_use]
    pub const fn new(slot: u32, generation: u32) -> Self {
        Self { slot, generation }
    }

    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.generation != 0 && self.slot != u32::MAX
    }
}

/// Adaptive watermark configuration for per-stream SPSC PCM rings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamBufferConfig {
    /// Ring capacity in stereo frames (rounded up to power of two).
    pub capacity_frames: usize,
    /// Minimum buffered frames required before starting / resuming from `Seeking` or `Starved`.
    pub low_watermark_frames: usize,
    /// Target buffered frames the scheduler refills toward.
    pub target_watermark_frames: usize,
}

impl Default for StreamBufferConfig {
    fn default() -> Self {
        Self {
            capacity_frames: 32_768,        // ~0.68 s @ 48 kHz (256 KiB per stream)
            low_watermark_frames: 4_096,    // ~85 ms
            target_watermark_frames: 24_576, // ~0.51 s
        }
    }
}

/// Policy when a stream's PCM ring empties during an audio callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum UnderrunPolicy {
    /// Freeze logical playback cursor until frames arrive (default for music & dialogue).
    #[default]
    FreezeCursor,
    /// Continue advancing logical playback cursor during silence (optional for ambience).
    AdvanceCursor,
}

/// Optional frame-accurate loop region (`[start_frame, end_frame)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LoopRegion {
    pub start_frame: u64,
    pub end_frame: u64,
}

/// Normalized PCM-level streaming decoder contract (Rev 3 §4).
///
/// Implementations hide codec-specific pre-roll and encoder delay so `seek_pcm_frame` is
/// frame-accurate and seamless looping works across WAV, OGG Vorbis, FLAC, and MP3.
pub trait AudioDecoder: Send {
    fn sample_rate(&self) -> u32;
    fn channels(&self) -> u16;
    fn total_frames(&self) -> Option<u64>;
    /// Seeks to exact PCM frame `target_frame` (hiding codec pre-roll).
    fn seek_pcm_frame(&mut self, target_frame: u64) -> Result<(), AudioDecodeError>;
    /// Decodes up to `out_interleaved_stereo.len() / 2` stereo frames into `out_interleaved_stereo`.
    /// Returns the number of stereo frames written (`0` indicates EOF).
    fn decode_into(&mut self, out_interleaved_stereo: &mut [f32]) -> Result<usize, AudioDecodeError>;
}

// ---------------------------------------------------------------------------
// Built-in WavStreamDecoder (zero full-file PCM decode; frame-accurate byte seek)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum WavStreamSampleKind {
    Pcm8,
    Pcm16,
    Pcm24,
    Pcm32,
    Float32,
}

/// Streaming WAV decoder reading directly from shared compressed/raw bytes without decoding
/// the entire file into PCM RAM.
pub struct WavStreamDecoder {
    bytes: Arc<[u8]>,
    data_offset: usize,
    data_len: usize,
    kind: WavStreamSampleKind,
    channels: u16,
    sample_rate: u32,
    frame_bytes: usize,
    total_frames: u64,
    cursor_frame: u64,
}

impl WavStreamDecoder {
    pub fn new(bytes: Arc<[u8]>) -> Result<Self, AudioDecodeError> {
        if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return Err(AudioDecodeError::InvalidHeader(
                "missing RIFF/WAVE magic bytes",
            ));
        }

        let mut kind: Option<WavStreamSampleKind> = None;
        let mut channels: u16 = 0;
        let mut sample_rate: u32 = 0;
        let mut data_range: Option<(usize, usize)> = None;

        let mut cursor = 12usize;
        while cursor + 8 <= bytes.len() {
            let chunk_id = &bytes[cursor..cursor + 4];
            let chunk_size = u32::from_le_bytes([
                bytes[cursor + 4],
                bytes[cursor + 5],
                bytes[cursor + 6],
                bytes[cursor + 7],
            ]) as usize;
            let payload_start = cursor + 8;
            let payload_end = payload_start.saturating_add(chunk_size).min(bytes.len());
            let payload = &bytes[payload_start..payload_end];

            if chunk_id == b"fmt " {
                if payload.len() < 16 {
                    return Err(AudioDecodeError::InvalidHeader("fmt chunk too short"));
                }
                let raw_tag = u16::from_le_bytes([payload[0], payload[1]]);
                channels = u16::from_le_bytes([payload[2], payload[3]]);
                sample_rate = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
                let bits = u16::from_le_bytes([payload[14], payload[15]]);
                let tag = if raw_tag == 0xFFFE && payload.len() >= 40 {
                    u16::from_le_bytes([payload[24], payload[25]])
                } else {
                    raw_tag
                };
                kind = Some(match (tag, bits) {
                    (1, 8) => WavStreamSampleKind::Pcm8,
                    (1, 16) => WavStreamSampleKind::Pcm16,
                    (1, 24) => WavStreamSampleKind::Pcm24,
                    (1, 32) => WavStreamSampleKind::Pcm32,
                    (3, 32) => WavStreamSampleKind::Float32,
                    _ => {
                        return Err(AudioDecodeError::UnsupportedFormat(format!(
                            "unsupported WAV stream format tag={tag:#x} bits={bits}"
                        )));
                    }
                });
            } else if chunk_id == b"data" {
                data_range = Some((payload_start, payload_end - payload_start));
            }

            let padded = chunk_size.saturating_add(chunk_size & 1);
            cursor = payload_start.saturating_add(padded);
        }

        let kind = kind.ok_or(AudioDecodeError::InvalidHeader("missing fmt chunk"))?;
        let (data_offset, data_len) =
            data_range.ok_or(AudioDecodeError::InvalidHeader("missing data chunk"))?;
        if channels == 0 || sample_rate == 0 {
            return Err(AudioDecodeError::InvalidHeader(
                "WAV stream channels and sample_rate must be non-zero",
            ));
        }

        let bps = match kind {
            WavStreamSampleKind::Pcm8 => 1,
            WavStreamSampleKind::Pcm16 => 2,
            WavStreamSampleKind::Pcm24 => 3,
            WavStreamSampleKind::Pcm32 | WavStreamSampleKind::Float32 => 4,
        };
        let frame_bytes = bps * (channels as usize);
        let total_frames = (data_len / frame_bytes) as u64;

        Ok(Self {
            bytes,
            data_offset,
            data_len,
            kind,
            channels,
            sample_rate,
            frame_bytes,
            total_frames,
            cursor_frame: 0,
        })
    }
}

impl AudioDecoder for WavStreamDecoder {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> u16 {
        self.channels.min(2)
    }

    fn total_frames(&self) -> Option<u64> {
        Some(self.total_frames)
    }

    fn seek_pcm_frame(&mut self, target_frame: u64) -> Result<(), AudioDecodeError> {
        self.cursor_frame = target_frame.min(self.total_frames);
        Ok(())
    }

    fn decode_into(&mut self, out_interleaved_stereo: &mut [f32]) -> Result<usize, AudioDecodeError> {
        let max_frames = out_interleaved_stereo.len() / 2;
        if max_frames == 0 || self.cursor_frame >= self.total_frames {
            return Ok(0);
        }
        let avail = (self.total_frames - self.cursor_frame) as usize;
        let to_read = max_frames.min(avail);
        let byte_start = self.data_offset + (self.cursor_frame as usize) * self.frame_bytes;
        let byte_end = (byte_start + to_read * self.frame_bytes).min(self.data_offset + self.data_len);
        let raw = &self.bytes[byte_start..byte_end];

        let mut interleaved = Vec::with_capacity(to_read * (self.channels as usize));
        match self.kind {
            WavStreamSampleKind::Pcm8 => {
                for &b in raw {
                    interleaved.push((b as f32 - 128.0) / 128.0);
                }
            }
            WavStreamSampleKind::Pcm16 => {
                for &chunk in raw.as_chunks::<2>().0 {
                    interleaved.push(i16::from_le_bytes(chunk) as f32 / 32_768.0);
                }
            }
            WavStreamSampleKind::Pcm24 => {
                for &chunk in raw.as_chunks::<3>().0 {
                    let raw_i32 = ((chunk[0] as i32) << 8)
                        | ((chunk[1] as i32) << 16)
                        | ((chunk[2] as i32) << 24);
                    interleaved.push((raw_i32 >> 8) as f32 / 8_388_608.0);
                }
            }
            WavStreamSampleKind::Pcm32 => {
                for &chunk in raw.as_chunks::<4>().0 {
                    interleaved.push(i32::from_le_bytes(chunk) as f32 / 2_147_483_648.0);
                }
            }
            WavStreamSampleKind::Float32 => {
                for &chunk in raw.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(chunk);
                    interleaved.push(if v.is_finite() { v } else { 0.0 });
                }
            }
        }

        let (downmixed, out_ch) = downmix_to_stereo_if_needed(interleaved, self.channels);
        let frames_read = downmixed.len() / (out_ch as usize);
        if out_ch == 1 {
            for f in 0..frames_read {
                let s = downmixed[f];
                out_interleaved_stereo[f * 2] = s;
                out_interleaved_stereo[f * 2 + 1] = s;
            }
        } else {
            out_interleaved_stereo[..frames_read * 2].copy_from_slice(&downmixed[..frames_read * 2]);
        }

        self.cursor_frame += frames_read as u64;
        Ok(frames_read)
    }
}

/// Streaming OGG Vorbis / FLAC / MP3 decoder backed by `symphonia` with frame-accurate
/// `seek_pcm_frame` (container seek + pre-roll frame discard).
#[cfg(any(feature = "ogg", feature = "flac", feature = "mp3"))]
pub struct SymphoniaStreamDecoder {
    bytes: Arc<[u8]>,
    extension_hint: Option<String>,
    format: Box<dyn symphonia::core::formats::FormatReader>,
    decoder: Box<dyn symphonia::core::codecs::Decoder>,
    track_id: u32,
    sample_rate: u32,
    source_channels: u16,
    total_frames: Option<u64>,
    leftover_stereo: Vec<f32>,
    leftover_pos: usize,
    cursor_frame: u64,
}

#[cfg(any(feature = "ogg", feature = "flac", feature = "mp3"))]
impl SymphoniaStreamDecoder {
    pub fn new(bytes: Arc<[u8]>, extension_hint: Option<&str>) -> Result<Self, AudioDecodeError> {
        let (format, decoder, track_id, sample_rate, source_channels, total_frames) =
            Self::open_reader(&bytes, extension_hint)?;
        Ok(Self {
            bytes,
            extension_hint: extension_hint.map(ToOwned::to_owned),
            format,
            decoder,
            track_id,
            sample_rate,
            source_channels,
            total_frames,
            leftover_stereo: Vec::new(),
            leftover_pos: 0,
            cursor_frame: 0,
        })
    }

    #[allow(clippy::type_complexity)]
    fn open_reader(
        bytes: &Arc<[u8]>,
        extension_hint: Option<&str>,
    ) -> Result<
        (
            Box<dyn symphonia::core::formats::FormatReader>,
            Box<dyn symphonia::core::codecs::Decoder>,
            u32,
            u32,
            u16,
            Option<u64>,
        ),
        AudioDecodeError,
    > {
        use std::io::Cursor;
        use symphonia::core::codecs::DecoderOptions;
        use symphonia::core::formats::FormatOptions;
        use symphonia::core::io::MediaSourceStream;
        use symphonia::core::meta::MetadataOptions;
        use symphonia::core::probe::Hint;

        let owned: Vec<u8> = bytes.as_ref().to_vec();
        let mss = MediaSourceStream::new(Box::new(Cursor::new(owned)), Default::default());
        let mut hint = Hint::new();
        if let Some(ext) = extension_hint {
            hint.with_extension(ext);
        }
        let probed = symphonia::default::get_probe()
            .format(
                &hint,
                mss,
                &FormatOptions::default(),
                &MetadataOptions::default(),
            )
            .map_err(|e| AudioDecodeError::UnsupportedFormat(e.to_string()))?;
        let format = probed.format;
        let track = format
            .default_track()
            .ok_or(AudioDecodeError::InvalidHeader("no default audio track"))?;
        let track_id = track.id;
        let params = track.codec_params.clone();
        let sample_rate = params
            .sample_rate
            .ok_or(AudioDecodeError::InvalidHeader("unknown sample rate"))?;
        let channels = params
            .channels
            .map(|c| c.count() as u16)
            .ok_or(AudioDecodeError::InvalidHeader("unknown channel count"))?;
        let total_frames = params.n_frames;
        let decoder = symphonia::default::get_codecs()
            .make(&params, &DecoderOptions::default())
            .map_err(|e| AudioDecodeError::UnsupportedFormat(e.to_string()))?;
        Ok((format, decoder, track_id, sample_rate, channels, total_frames))
    }

    fn decode_next_packet_into_leftover(&mut self) -> Result<bool, AudioDecodeError> {
        use symphonia::core::audio::SampleBuffer;
        use symphonia::core::errors::Error as SymphoniaError;

        self.leftover_stereo.clear();
        self.leftover_pos = 0;

        loop {
            let packet = match self.format.next_packet() {
                Ok(p) => p,
                Err(SymphoniaError::IoError(err))
                    if err.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    return Ok(false);
                }
                Err(SymphoniaError::ResetRequired) => {
                    self.decoder.reset();
                    continue;
                }
                Err(err) => return Err(AudioDecodeError::CorruptData(err.to_string())),
            };
            if packet.track_id() != self.track_id {
                continue;
            }
            let decoded = match self.decoder.decode(&packet) {
                Ok(d) => d,
                Err(SymphoniaError::DecodeError(_)) => continue,
                Err(err) => return Err(AudioDecodeError::CorruptData(err.to_string())),
            };
            let spec = *decoded.spec();
            let ch = spec.channels.count() as u16;
            let mut sb = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
            sb.copy_interleaved_ref(decoded);
            let (downmixed, out_ch) = downmix_to_stereo_if_needed(sb.samples().to_vec(), ch);
            if out_ch == 1 {
                self.leftover_stereo.reserve(downmixed.len() * 2);
                for &s in downmixed.iter() {
                    self.leftover_stereo.push(s);
                    self.leftover_stereo.push(s);
                }
            } else {
                self.leftover_stereo.extend_from_slice(&downmixed);
            }
            return Ok(true);
        }
    }
}

#[cfg(any(feature = "ogg", feature = "flac", feature = "mp3"))]
impl AudioDecoder for SymphoniaStreamDecoder {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> u16 {
        self.source_channels.min(2)
    }

    fn total_frames(&self) -> Option<u64> {
        self.total_frames
    }

    fn seek_pcm_frame(&mut self, target_frame: u64) -> Result<(), AudioDecodeError> {
        use symphonia::core::formats::{SeekMode, SeekTo};

        self.leftover_stereo.clear();
        self.leftover_pos = 0;

        // Try container seek first; fall back to reopening from frame 0 if container seek fails.
        let seek_ok = self
            .format
            .seek(
                SeekMode::Coarse,
                SeekTo::TimeStamp {
                    ts: target_frame,
                    track_id: self.track_id,
                },
            )
            .ok();

        if let Some(seeked) = seek_ok
            && seeked.actual_ts <= target_frame
        {
            self.decoder.reset();
            self.cursor_frame = seeked.actual_ts;
        } else {
            let (fmt, dec, tid, sr, ch, total) =
                Self::open_reader(&self.bytes, self.extension_hint.as_deref())?;
            self.format = fmt;
            self.decoder = dec;
            self.track_id = tid;
            self.sample_rate = sr;
            self.source_channels = ch;
            self.total_frames = total;
            self.cursor_frame = 0;
        }

        // Discard pre-roll frames to land on the exact `target_frame`.
        let mut discard = [0.0_f32; 512 * 2];
        while self.cursor_frame < target_frame {
            let need = ((target_frame - self.cursor_frame) as usize).min(512);
            let got = self.decode_into(&mut discard[..need * 2])?;
            if got == 0 {
                break;
            }
        }
        Ok(())
    }

    fn decode_into(&mut self, out_interleaved_stereo: &mut [f32]) -> Result<usize, AudioDecodeError> {
        let max_frames = out_interleaved_stereo.len() / 2;
        let mut written = 0usize;

        while written < max_frames {
            let avail_samples = self.leftover_stereo.len().saturating_sub(self.leftover_pos);
            if avail_samples == 0 && !self.decode_next_packet_into_leftover()? {
                break;
            }
            let avail_frames = (self.leftover_stereo.len() - self.leftover_pos) / 2;
            let take = (max_frames - written).min(avail_frames);
            let src_start = self.leftover_pos;
            let src_end = src_start + take * 2;
            out_interleaved_stereo[written * 2..(written + take) * 2]
                .copy_from_slice(&self.leftover_stereo[src_start..src_end]);
            self.leftover_pos = src_end;
            written += take;
            self.cursor_frame += take as u64;
        }
        Ok(written)
    }
}

/// Opens a streaming [`AudioDecoder`] from compressed/raw bytes without full-file PCM decode.
pub fn open_stream_decoder(
    bytes: Arc<[u8]>,
    extension_hint: Option<&str>,
) -> Result<Box<dyn AudioDecoder>, AudioDecodeError> {
    let is_wav = bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE";
    let ext_lower = extension_hint.map(|s| s.trim_start_matches('.').to_ascii_lowercase());
    if is_wav || ext_lower.as_deref() == Some("wav") {
        return Ok(Box::new(WavStreamDecoder::new(bytes)?));
    }
    #[cfg(any(feature = "ogg", feature = "flac", feature = "mp3"))]
    {
        Ok(Box::new(SymphoniaStreamDecoder::new(
            bytes,
            ext_lower.as_deref(),
        )?))
    }
    #[cfg(not(any(feature = "ogg", feature = "flac", feature = "mp3")))]
    {
        Err(AudioDecodeError::CodecDisabled("ogg/flac/mp3"))
    }
}

// ---------------------------------------------------------------------------
// Preallocated Per-Stream SPSC PCM Ring & SharedStreamSlots
// ---------------------------------------------------------------------------

/// Lock-free SPSC stereo PCM ring buffer (single decoder producer, single RT mixer consumer).
pub struct StreamPcmRing {
    buffer: Box<[UnsafeCell<[f32; 2]>]>,
    mask: usize,
    head: AtomicUsize, // RT read cursor
    tail: AtomicUsize, // Decoder write cursor
}

// SAFETY: Strict SPSC invariant between `StreamScheduler` (producer) and `RealTimeMixer` (consumer).
unsafe impl Send for StreamPcmRing {}
unsafe impl Sync for StreamPcmRing {}

impl StreamPcmRing {
    #[must_use]
    pub fn new(min_capacity_frames: usize) -> Self {
        let cap = min_capacity_frames.max(64).next_power_of_two();
        let mut vec = Vec::with_capacity(cap);
        for _ in 0..cap {
            vec.push(UnsafeCell::new([0.0, 0.0]));
        }
        Self {
            buffer: vec.into_boxed_slice(),
            mask: cap - 1,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.buffer.len()
    }

    #[inline]
    #[must_use]
    pub fn available_frames(&self) -> usize {
        let tail = self.tail.load(Ordering::Acquire);
        let head = self.head.load(Ordering::Acquire);
        tail.wrapping_sub(head)
    }

    #[inline]
    #[must_use]
    pub fn available_space(&self) -> usize {
        self.capacity().saturating_sub(self.available_frames())
    }

    /// Producer (`StreamScheduler`): pushes interleaved stereo `f32` samples. Returns frames pushed.
    pub fn push_interleaved(&self, interleaved_stereo: &[f32]) -> usize {
        let in_frames = interleaved_stereo.len() / 2;
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        let space = self.capacity().saturating_sub(tail.wrapping_sub(head));
        let count = in_frames.min(space);

        for i in 0..count {
            let idx = tail.wrapping_add(i) & self.mask;
            // SAFETY: `i < space` guarantees slot `idx` is not readable by consumer.
            unsafe {
                *self.buffer[idx].get() = [interleaved_stereo[i * 2], interleaved_stereo[i * 2 + 1]];
            }
        }
        self.tail
            .store(tail.wrapping_add(count), Ordering::Release);
        count
    }

    /// Consumer (`RealTimeMixer`): pops one stereo frame without blocking or allocating.
    #[inline]
    pub fn pop_frame(&self) -> Option<[f32; 2]> {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let idx = head & self.mask;
        // SAFETY: `head != tail` observed with `Acquire` proves producer finished writing `idx`.
        let frame = unsafe { *self.buffer[idx].get() };
        self.head.store(head.wrapping_add(1), Ordering::Release);
        Some(frame)
    }

    /// Consumer (`RealTimeMixer`): discards all currently queued frames (used on seek/virtualize).
    #[inline]
    pub fn rt_clear(&self) {
        let tail = self.tail.load(Ordering::Acquire);
        self.head.store(tail, Ordering::Release);
    }

    /// Resets both cursors when stream slot is idle/closed (main thread / scheduler while inactive).
    #[inline]
    pub fn reset_inactive(&self) {
        self.head.store(0, Ordering::Release);
        self.tail.store(0, Ordering::Release);
    }
}

/// Shared lock-free state for one preallocated stream slot.
pub struct SharedStreamSlot {
    pub generation: AtomicU32,
    pub ring: StreamPcmRing,
    /// `true` while scheduler should actively decode into `ring`; `false` when virtualized or closed.
    pub decode_enabled: AtomicBool,
    /// `NO_SEEK_REQUESTED` or target PCM frame requested by RT (e.g. on promotion from Virtualized).
    pub seek_requested_frame: AtomicU64,
    /// Monotonic seek generation incremented when a seek completes.
    pub seek_generation: AtomicU64,
    pub eof_reached: AtomicBool,
    pub sample_rate: AtomicU32,
    pub total_frames: AtomicU64,
    pub low_watermark_frames: AtomicUsize,
    pub target_watermark_frames: AtomicUsize,
    /// `0 = FreezeCursor`, `1 = AdvanceCursor`.
    pub underrun_policy: AtomicU8,
}

impl SharedStreamSlot {
    fn new(cfg: StreamBufferConfig) -> Self {
        Self {
            generation: AtomicU32::new(0),
            ring: StreamPcmRing::new(cfg.capacity_frames),
            decode_enabled: AtomicBool::new(false),
            seek_requested_frame: AtomicU64::new(NO_SEEK_REQUESTED),
            seek_generation: AtomicU64::new(0),
            eof_reached: AtomicBool::new(false),
            sample_rate: AtomicU32::new(48_000),
            total_frames: AtomicU64::new(0),
            low_watermark_frames: AtomicUsize::new(cfg.low_watermark_frames),
            target_watermark_frames: AtomicUsize::new(cfg.target_watermark_frames),
            underrun_policy: AtomicU8::new(0),
        }
    }

    #[inline]
    #[must_use]
    pub fn underrun_policy(&self) -> UnderrunPolicy {
        if self.underrun_policy.load(Ordering::Acquire) == 1 {
            UnderrunPolicy::AdvanceCursor
        } else {
            UnderrunPolicy::FreezeCursor
        }
    }
}

/// Preallocated table of stream slots shared between `StreamScheduler` and `RealTimeMixer`.
pub struct SharedStreamSlots {
    slots: Box<[SharedStreamSlot]>,
    buffer_config: StreamBufferConfig,
}

impl SharedStreamSlots {
    #[must_use]
    pub fn new(max_streams: usize, buffer_config: StreamBufferConfig) -> Arc<Self> {
        let mut vec = Vec::with_capacity(max_streams);
        for _ in 0..max_streams {
            vec.push(SharedStreamSlot::new(buffer_config));
        }
        Arc::new(Self {
            slots: vec.into_boxed_slice(),
            buffer_config,
        })
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn buffer_config(&self) -> StreamBufferConfig {
        self.buffer_config
    }

    /// Total memory consumed by all preallocated stream PCM rings (bytes).
    #[inline]
    #[must_use]
    pub fn total_ring_bytes(&self) -> usize {
        self.slots
            .iter()
            .map(|s| s.ring.capacity() * std::mem::size_of::<[f32; 2]>())
            .sum()
    }

    #[inline]
    #[must_use]
    pub fn get(&self, handle: StreamHandle) -> Option<&SharedStreamSlot> {
        if !handle.is_valid() {
            return None;
        }
        let slot = self.slots.get(handle.slot as usize)?;
        if slot.generation.load(Ordering::Acquire) == handle.generation {
            Some(slot)
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Bounded StreamScheduler (round-robin fair decode worker + deterministic pump)
// ---------------------------------------------------------------------------

struct ActiveStreamDecoder {
    generation: u32,
    decoder: Box<dyn AudioDecoder>,
    decoder_cursor_frame: u64,
    looping: bool,
    loop_region: Option<LoopRegion>,
}

struct SchedulerState {
    decoders: Vec<Option<ActiveStreamDecoder>>,
    scratch: Vec<f32>,
    rr_cursor: usize,
    decode_quantum_frames: usize,
}

/// Bounded streaming decoder scheduler (single fair worker + deterministic `pump_once`).
pub struct StreamScheduler {
    shared: Arc<SharedStreamSlots>,
    state: Arc<Mutex<SchedulerState>>,
    stop_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl StreamScheduler {
    #[must_use]
    pub fn new(shared: Arc<SharedStreamSlots>, decode_quantum_frames: usize) -> Self {
        let count = shared.len();
        let quantum = decode_quantum_frames.max(64);
        let mut decoders = Vec::with_capacity(count);
        for _ in 0..count {
            decoders.push(None);
        }
        Self {
            shared,
            state: Arc::new(Mutex::new(SchedulerState {
                decoders,
                scratch: vec![0.0_f32; quantum * 2],
                rr_cursor: 0,
                decode_quantum_frames: quantum,
            })),
            stop_flag: Arc::new(AtomicBool::new(false)),
            worker: None,
        }
    }

    #[inline]
    #[must_use]
    pub fn shared_slots(&self) -> &Arc<SharedStreamSlots> {
        &self.shared
    }

    /// Starts the background decode worker thread (used with live OS backends like `CpalBackend`).
    pub fn start_worker(&mut self) {
        if self.worker.is_some() {
            return;
        }
        self.stop_flag.store(false, Ordering::Release);
        let shared = Arc::clone(&self.shared);
        let state = Arc::clone(&self.state);
        let stop = Arc::clone(&self.stop_flag);
        self.worker = Some(
            thread::Builder::new()
                .name("replicant-audio-stream".to_string())
                .spawn(move || {
                    while !stop.load(Ordering::Acquire) {
                        let work_done = pump_scheduler_once(&shared, &state);
                        if work_done == 0 {
                            thread::sleep(Duration::from_millis(2));
                        }
                    }
                })
                .expect("failed to spawn replicant-audio-stream worker thread"),
        );
    }

    /// Stops the background decode worker thread if running.
    pub fn stop_worker(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }

    /// Opens a streaming decoder into a free preallocated slot and prebuffers initial frames.
    pub fn open_stream(
        &mut self,
        decoder: Box<dyn AudioDecoder>,
        looping: bool,
        loop_region: Option<LoopRegion>,
        underrun_policy: UnderrunPolicy,
    ) -> Result<StreamHandle, AudioError> {
        let mut st = self.state.lock().unwrap();
        let slot_idx = st
            .decoders
            .iter()
            .position(Option::is_none)
            .ok_or(AudioError::ResourceSlotExhausted)?;

        let shared_slot = &self.shared.slots[slot_idx];
        let prev_gen = shared_slot.generation.load(Ordering::Relaxed);
        let next_gen = next_nonzero_gen(prev_gen);

        let sr = decoder.sample_rate().max(1);
        let total = decoder.total_frames().unwrap_or(0);

        shared_slot.decode_enabled.store(false, Ordering::Release);
        shared_slot.ring.reset_inactive();
        shared_slot
            .seek_requested_frame
            .store(NO_SEEK_REQUESTED, Ordering::Release);
        shared_slot.eof_reached.store(false, Ordering::Release);
        shared_slot.sample_rate.store(sr, Ordering::Release);
        shared_slot.total_frames.store(total, Ordering::Release);
        shared_slot.underrun_policy.store(
            match underrun_policy {
                UnderrunPolicy::FreezeCursor => 0,
                UnderrunPolicy::AdvanceCursor => 1,
            },
            Ordering::Release,
        );
        shared_slot.generation.store(next_gen, Ordering::Release);
        shared_slot.decode_enabled.store(true, Ordering::Release);

        st.decoders[slot_idx] = Some(ActiveStreamDecoder {
            generation: next_gen,
            decoder,
            decoder_cursor_frame: 0,
            looping,
            loop_region,
        });

        Ok(StreamHandle::new(slot_idx as u32, next_gen))
    }

    /// Closes a stream slot and releases its decoder on the main/scheduler side.
    pub fn close_stream(&mut self, handle: StreamHandle) {
        if !handle.is_valid() {
            return;
        }
        let mut st = self.state.lock().unwrap();
        let idx = handle.slot as usize;
        if let Some(slot_opt) = st.decoders.get_mut(idx)
            && slot_opt
                .as_ref()
                .is_some_and(|d| d.generation == handle.generation)
        {
            self.shared.slots[idx]
                .decode_enabled
                .store(false, Ordering::Release);
            self.shared.slots[idx]
                .generation
                .store(0, Ordering::Release);
            *slot_opt = None;
        }
    }

    /// Deterministically runs one round-robin scheduling pass across all active streams,
    /// returning total stereo frames decoded (ideal for offline/headless tests).
    pub fn pump_once(&self) -> usize {
        pump_scheduler_once(&self.shared, &self.state)
    }

    /// Returns the number of currently open streams.
    #[must_use]
    pub fn open_stream_count(&self) -> usize {
        self.state
            .lock()
            .unwrap()
            .decoders
            .iter()
            .filter(|d| d.is_some())
            .count()
    }
}

impl Drop for StreamScheduler {
    fn drop(&mut self) {
        self.stop_worker();
    }
}

fn pump_scheduler_once(shared: &SharedStreamSlots, state_mutex: &Mutex<SchedulerState>) -> usize {
    let mut st = state_mutex.lock().unwrap();
    let n = st.decoders.len();
    if n == 0 {
        return 0;
    }

    let quantum = st.decode_quantum_frames;
    let mut total_decoded = 0usize;

    for _ in 0..n {
        let idx = st.rr_cursor % n;
        st.rr_cursor = (idx + 1) % n;

        let shared_slot = &shared.slots[idx];
        if !shared_slot.decode_enabled.load(Ordering::Acquire) {
            continue;
        }

        // Split borrow: take decoder temporarily out of slot while decoding using `st.scratch`.
        let Some(mut active) = st.decoders[idx].take() else {
            continue;
        };

        if shared_slot.generation.load(Ordering::Acquire) != active.generation {
            st.decoders[idx] = Some(active);
            continue;
        }

        // 1. Check for pending RT seek request (e.g., promotion from Virtualized).
        let seek_req = shared_slot
            .seek_requested_frame
            .swap(NO_SEEK_REQUESTED, Ordering::AcqRel);
        if seek_req != NO_SEEK_REQUESTED {
            shared_slot.ring.rt_clear();
            shared_slot.eof_reached.store(false, Ordering::Release);
            let clamped = if let Some(region) = active.loop_region
                && active.looping
                && region.end_frame > region.start_frame
            {
                let span = region.end_frame - region.start_frame;
                if seek_req >= region.start_frame {
                    region.start_frame + ((seek_req - region.start_frame) % span)
                } else {
                    seek_req
                }
            } else if let Some(total) = active.decoder.total_frames()
                && active.looping
                && total > 0
            {
                seek_req % total
            } else {
                seek_req
            };
            if active.decoder.seek_pcm_frame(clamped).is_ok() {
                active.decoder_cursor_frame = clamped;
                shared_slot.seek_generation.fetch_add(1, Ordering::Release);
            }
        }

        // 2. Refill toward `target_watermark_frames` within bounded `quantum`.
        let target = shared_slot.target_watermark_frames.load(Ordering::Acquire);
        let avail = shared_slot.ring.available_frames();
        if avail < target && !shared_slot.eof_reached.load(Ordering::Acquire) {
            let need = (target - avail)
                .min(quantum)
                .min(shared_slot.ring.available_space());
            let mut remaining = need;
            while remaining > 0 {
                // Respect immediate virtualization/cancellation mid-quantum.
                if !shared_slot.decode_enabled.load(Ordering::Acquire)
                    || shared_slot.seek_requested_frame.load(Ordering::Acquire)
                        != NO_SEEK_REQUESTED
                {
                    break;
                }

                // Clamp chunk to loop end boundary for frame-accurate seamless looping.
                let mut chunk = remaining.min(st.scratch.len() / 2);
                if active.looping
                    && let Some(region) = active.loop_region
                    && region.end_frame > region.start_frame
                {
                    if active.decoder_cursor_frame >= region.end_frame {
                        if active.decoder.seek_pcm_frame(region.start_frame).is_ok() {
                            active.decoder_cursor_frame = region.start_frame;
                        } else {
                            shared_slot.eof_reached.store(true, Ordering::Release);
                            break;
                        }
                    }
                    let to_loop_end = (region.end_frame - active.decoder_cursor_frame) as usize;
                    chunk = chunk.min(to_loop_end);
                }

                if chunk == 0 {
                    break;
                }

                match active.decoder.decode_into(&mut st.scratch[..chunk * 2]) {
                    Ok(0) => {
                        if active.looping {
                            let loop_start = active.loop_region.map_or(0, |r| r.start_frame);
                            if active.decoder.seek_pcm_frame(loop_start).is_ok() {
                                active.decoder_cursor_frame = loop_start;
                                // Avoid infinite loop on 0-frame files.
                                if active.decoder.total_frames() == Some(0) {
                                    shared_slot.eof_reached.store(true, Ordering::Release);
                                    break;
                                }
                                continue;
                            }
                        }
                        shared_slot.eof_reached.store(true, Ordering::Release);
                        break;
                    }
                    Ok(got) => {
                        let pushed = shared_slot.ring.push_interleaved(&st.scratch[..got * 2]);
                        active.decoder_cursor_frame += pushed as u64;
                        total_decoded += pushed;
                        remaining = remaining.saturating_sub(pushed);
                        if pushed < got {
                            break;
                        }
                    }
                    Err(_) => {
                        shared_slot.eof_reached.store(true, Ordering::Release);
                        break;
                    }
                }
            }
        }

        st.decoders[idx] = Some(active);
    }

    total_decoded
}

#[inline]
const fn next_nonzero_gen(current: u32) -> u32 {
    let next = current.wrapping_add(1);
    if next == 0 { 1 } else { next }
}
