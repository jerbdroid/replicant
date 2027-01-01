//! Pure-Rust audio decoders (WAV built-in; OGG Vorbis default via `symphonia`;
//! optional `flac` and `mp3` Cargo features) with deterministic multichannel downmixing.

use std::fmt;

use crate::resource::PcmBuffer;
use crate::types::AudioError;

/// Structured error returned by audio decoders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioDecodeError {
    InvalidHeader(&'static str),
    UnsupportedFormat(String),
    CorruptData(String),
    SizeLimitExceeded {
        decoded_bytes: usize,
        max_bytes: usize,
    },
    CodecDisabled(&'static str),
}

impl fmt::Display for AudioDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeader(msg) => write!(f, "invalid audio header: {msg}"),
            Self::UnsupportedFormat(msg) => write!(f, "unsupported audio format: {msg}"),
            Self::CorruptData(msg) => write!(f, "corrupt audio data: {msg}"),
            Self::SizeLimitExceeded {
                decoded_bytes,
                max_bytes,
            } => write!(
                f,
                "decoded audio exceeds max size ({decoded_bytes} bytes > {max_bytes} bytes)"
            ),
            Self::CodecDisabled(codec) => write!(f, "audio codec feature '{codec}' is not enabled"),
        }
    }
}

impl std::error::Error for AudioDecodeError {}

impl From<AudioError> for AudioDecodeError {
    fn from(err: AudioError) -> Self {
        Self::CorruptData(err.to_string())
    }
}

/// Deterministically downmixes >2-channel interleaved PCM to stereo using ITU-R BS.775 weights.
/// Mono (1 ch) and stereo (2 ch) are preserved natively.
#[must_use]
pub fn downmix_to_stereo_if_needed(interleaved: Vec<f32>, channels: u16) -> (Box<[f32]>, u16) {
    if channels <= 2 {
        return (interleaved.into_boxed_slice(), channels);
    }

    const INV_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let ch = channels as usize;
    let frames = interleaved.len() / ch;
    let mut stereo = Vec::with_capacity(frames * 2);

    for f in 0..frames {
        let base = f * ch;
        let (l, r) = match ch {
            // 3.0: L, R, C
            3 => {
                let c = interleaved[base + 2] * INV_SQRT_2;
                (interleaved[base] + c, interleaved[base + 1] + c)
            }
            // 4.0: L, R, Ls, Rs
            4 => (
                interleaved[base] + interleaved[base + 2] * INV_SQRT_2,
                interleaved[base + 1] + interleaved[base + 3] * INV_SQRT_2,
            ),
            // 5.0: L, R, C, Ls, Rs
            5 => {
                let c = interleaved[base + 2] * INV_SQRT_2;
                (
                    interleaved[base] + c + interleaved[base + 3] * INV_SQRT_2,
                    interleaved[base + 1] + c + interleaved[base + 4] * INV_SQRT_2,
                )
            }
            // 5.1: L, R, C, LFE, Ls, Rs (standard ITU-R BS.775; LFE omitted in stereo downmix)
            6 => {
                let c = interleaved[base + 2] * INV_SQRT_2;
                (
                    interleaved[base] + c + interleaved[base + 4] * INV_SQRT_2,
                    interleaved[base + 1] + c + interleaved[base + 5] * INV_SQRT_2,
                )
            }
            // Generic >6ch fold: even channels -> L, odd channels -> R, power-normalized.
            _ => {
                let scale = 1.0 / ((ch as f32) * 0.5).sqrt();
                let mut acc_l = 0.0_f32;
                let mut acc_r = 0.0_f32;
                for c_idx in 0..ch {
                    if c_idx % 2 == 0 {
                        acc_l += interleaved[base + c_idx];
                    } else {
                        acc_r += interleaved[base + c_idx];
                    }
                }
                (acc_l * scale, acc_r * scale)
            }
        };
        stereo.push(l.clamp(-1.0, 1.0));
        stereo.push(r.clamp(-1.0, 1.0));
    }

    (stereo.into_boxed_slice(), 2)
}

/// Decodes a WAV file (PCM 8/16/24/32-bit int or 32-bit IEEE float, including WAVE_FORMAT_EXTENSIBLE)
/// into an immutable [`PcmBuffer`], enforcing `max_decoded_bytes` before allocation.
pub fn decode_wav(bytes: &[u8], max_decoded_bytes: usize) -> Result<PcmBuffer, AudioDecodeError> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(AudioDecodeError::InvalidHeader(
            "missing RIFF/WAVE magic bytes",
        ));
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum WavSampleKind {
        PcmInt,
        IeeeFloat,
    }

    let mut fmt_kind: Option<WavSampleKind> = None;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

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
            let format_tag = u16::from_le_bytes([payload[0], payload[1]]);
            channels = u16::from_le_bytes([payload[2], payload[3]]);
            sample_rate = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);

            fmt_kind = match format_tag {
                1 => Some(WavSampleKind::PcmInt),
                3 => Some(WavSampleKind::IeeeFloat),
                0xFFFE => {
                    // WAVE_FORMAT_EXTENSIBLE: sub-format GUID at bytes 24..40, first 2 bytes = tag.
                    if payload.len() < 40 {
                        return Err(AudioDecodeError::InvalidHeader(
                            "WAVE_FORMAT_EXTENSIBLE fmt chunk too short",
                        ));
                    }
                    let sub_tag = u16::from_le_bytes([payload[24], payload[25]]);
                    match sub_tag {
                        1 => Some(WavSampleKind::PcmInt),
                        3 => Some(WavSampleKind::IeeeFloat),
                        other => {
                            return Err(AudioDecodeError::UnsupportedFormat(format!(
                                "unsupported WAV extensible subformat tag {other:#x}"
                            )));
                        }
                    }
                }
                other => {
                    return Err(AudioDecodeError::UnsupportedFormat(format!(
                        "unsupported WAV format tag {other:#x}"
                    )));
                }
            };
        } else if chunk_id == b"data" {
            data_slice = Some(payload);
        }

        // RIFF chunks are padded to even byte boundaries.
        let padded = chunk_size.saturating_add(chunk_size & 1);
        cursor = payload_start.saturating_add(padded);
    }

    let kind = fmt_kind.ok_or(AudioDecodeError::InvalidHeader("missing fmt chunk"))?;
    let data = data_slice.ok_or(AudioDecodeError::InvalidHeader("missing data chunk"))?;

    if channels == 0 || sample_rate == 0 {
        return Err(AudioDecodeError::InvalidHeader(
            "WAV channels and sample_rate must be non-zero",
        ));
    }

    let bytes_per_sample = match (kind, bits_per_sample) {
        (WavSampleKind::PcmInt, 8) => 1usize,
        (WavSampleKind::PcmInt, 16) => 2,
        (WavSampleKind::PcmInt, 24) => 3,
        (WavSampleKind::PcmInt, 32) => 4,
        (WavSampleKind::IeeeFloat, 32) => 4,
        _ => {
            return Err(AudioDecodeError::UnsupportedFormat(format!(
                "unsupported WAV bit depth {bits_per_sample}"
            )));
        }
    };

    let frame_bytes = bytes_per_sample * (channels as usize);
    if frame_bytes == 0 {
        return Err(AudioDecodeError::InvalidHeader("invalid WAV frame size"));
    }
    let frame_count = data.len() / frame_bytes;
    let total_samples = frame_count.saturating_mul(channels as usize);
    let out_channels = channels.min(2) as usize;
    let out_bytes = frame_count
        .saturating_mul(out_channels)
        .saturating_mul(std::mem::size_of::<f32>());

    if out_bytes > max_decoded_bytes {
        return Err(AudioDecodeError::SizeLimitExceeded {
            decoded_bytes: out_bytes,
            max_bytes: max_decoded_bytes,
        });
    }

    let mut samples = Vec::with_capacity(total_samples);
    let valid_len = frame_count * frame_bytes;
    let raw = &data[..valid_len];

    match (kind, bits_per_sample) {
        (WavSampleKind::PcmInt, 8) => {
            for &b in raw {
                samples.push((b as f32 - 128.0) / 128.0);
            }
        }
        (WavSampleKind::PcmInt, 16) => {
            for &chunk in raw.as_chunks::<2>().0 {
                let v = i16::from_le_bytes(chunk);
                samples.push((v as f32) / 32768.0);
            }
        }
        (WavSampleKind::PcmInt, 24) => {
            for &chunk in raw.as_chunks::<3>().0 {
                // Sign-extend 24-bit little-endian signed integer into i32.
                let raw_i32 =
                    ((chunk[0] as i32) << 8) | ((chunk[1] as i32) << 16) | ((chunk[2] as i32) << 24);
                let signed = raw_i32 >> 8;
                samples.push((signed as f32) / 8_388_608.0);
            }
        }
        (WavSampleKind::PcmInt, 32) => {
            for &chunk in raw.as_chunks::<4>().0 {
                let v = i32::from_le_bytes(chunk);
                samples.push((v as f32) / 2_147_483_648.0);
            }
        }
        (WavSampleKind::IeeeFloat, 32) => {
            for &chunk in raw.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                samples.push(if v.is_finite() { v } else { 0.0 });
            }
        }
        _ => unreachable!(),
    }

    let (boxed, final_channels) = downmix_to_stereo_if_needed(samples, channels);
    Ok(PcmBuffer::new(boxed, final_channels, sample_rate)?)
}

/// Decodes OGG Vorbis (default) and optional FLAC/MP3 payloads via `symphonia`.
#[cfg(any(feature = "ogg", feature = "flac", feature = "mp3"))]
pub fn decode_with_symphonia(
    bytes: &[u8],
    extension_hint: Option<&str>,
    max_decoded_bytes: usize,
) -> Result<PcmBuffer, AudioDecodeError> {
    use std::io::Cursor;
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::DecoderOptions;
    use symphonia::core::errors::Error as SymphoniaError;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let owned: Box<[u8]> = bytes.into();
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

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or(AudioDecodeError::InvalidHeader("no default audio track"))?;
    let track_id = track.id;
    let codec_params = track.codec_params.clone();

    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|e| AudioDecodeError::UnsupportedFormat(e.to_string()))?;

    let mut sample_rate: Option<u32> = codec_params.sample_rate;
    let mut channels: Option<u16> = codec_params.channels.map(|c| c.count() as u16);
    let mut samples: Vec<f32> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(err) => return Err(AudioDecodeError::CorruptData(err.to_string())),
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(err) => return Err(AudioDecodeError::CorruptData(err.to_string())),
        };

        let spec = *decoded.spec();
        let ch = spec.channels.count() as u16;
        if ch == 0 || spec.rate == 0 {
            return Err(AudioDecodeError::InvalidHeader(
                "decoded packet has zero channels or sample rate",
            ));
        }
        sample_rate.get_or_insert(spec.rate);
        channels.get_or_insert(ch);

        let capacity = decoded.capacity() as u64;
        let sb = match &mut sample_buf {
            Some(buf) if buf.capacity() >= decoded.frames() * (ch as usize) => buf,
            _ => {
                sample_buf = Some(SampleBuffer::<f32>::new(capacity, spec));
                sample_buf.as_mut().unwrap()
            }
        };

        sb.copy_interleaved_ref(decoded);
        let slice = sb.samples();

        let next_samples = samples.len().saturating_add(slice.len());
        let out_ch = ch.min(2) as usize;
        let est_out_bytes = (next_samples / (ch as usize))
            .saturating_mul(out_ch)
            .saturating_mul(std::mem::size_of::<f32>());
        if est_out_bytes > max_decoded_bytes {
            return Err(AudioDecodeError::SizeLimitExceeded {
                decoded_bytes: est_out_bytes,
                max_bytes: max_decoded_bytes,
            });
        }

        samples.extend_from_slice(slice);
    }

    let rate = sample_rate.ok_or(AudioDecodeError::InvalidHeader("unknown sample rate"))?;
    let ch = channels.ok_or(AudioDecodeError::InvalidHeader("unknown channel count"))?;
    let (boxed, final_channels) = downmix_to_stereo_if_needed(samples, ch);
    Ok(PcmBuffer::new(boxed, final_channels, rate)?)
}

/// Unified audio decoder dispatching by magic bytes and optional file extension hint.
pub fn decode_audio(
    bytes: &[u8],
    extension_hint: Option<&str>,
    max_decoded_bytes: usize,
) -> Result<PcmBuffer, AudioDecodeError> {
    let is_wav_magic = bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE";
    let ext_lower = extension_hint.map(|s| s.trim_start_matches('.').to_ascii_lowercase());

    if is_wav_magic || ext_lower.as_deref() == Some("wav") {
        return decode_wav(bytes, max_decoded_bytes);
    }

    #[cfg(any(feature = "ogg", feature = "flac", feature = "mp3"))]
    {
        decode_with_symphonia(bytes, ext_lower.as_deref(), max_decoded_bytes)
    }

    #[cfg(not(any(feature = "ogg", feature = "flac", feature = "mp3")))]
    {
        let _ = ext_lower;
        Err(AudioDecodeError::CodecDisabled("ogg/flac/mp3"))
    }
}
