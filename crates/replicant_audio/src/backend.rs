//! Protocol 4: Audio backend abstraction, preallocated Output Format Adapter (`f32`/`i16`/`u16`),
//! [`OfflineBackend`], [`NullBackend`], and [`CpalBackend`] (default v1 desktop backend).

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::mixer::{MIXER_SUB_BLOCK_FRAMES, RealTimeMixer};
use crate::types::AudioError;

/// Sample representation negotiated with the OS audio device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OutputSampleFormat {
    F32,
    I16,
    U16,
}

/// Negotiated audio output device configuration reported by an [`AudioBackend`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NegotiatedDeviceInfo {
    pub device_name: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub sample_format: OutputSampleFormat,
    pub min_callback_frames: Option<u32>,
    pub max_callback_frames: Option<u32>,
    pub estimated_device_latency_frames: Option<u32>,
}

/// Preallocated, zero-allocation output format & channel adapter (Protocol 4).
///
/// Converts internal `f32` stereo mixer output into the device's negotiated sample format
/// (`f32`, `i16`, `u16`) and channel layout (mono downmix, stereo passthrough, or front-L/R
/// mapping with zero-filled surround channels) for arbitrary callback frame counts.
pub struct OutputFormatAdapter {
    stereo_scratch: Box<[f32]>,
}

impl Default for OutputFormatAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl OutputFormatAdapter {
    #[must_use]
    pub fn new() -> Self {
        Self {
            stereo_scratch: vec![0.0_f32; MIXER_SUB_BLOCK_FRAMES * 2].into_boxed_slice(),
        }
    }

    /// Renders stereo `f32` in bounded sub-blocks and writes converted `f32` samples to `device_out`.
    pub fn render_into_f32(
        &mut self,
        device_out: &mut [f32],
        device_channels: u16,
        mut render_stereo: impl FnMut(&mut [f32]),
    ) {
        let ch = device_channels.max(1) as usize;
        let total_frames = device_out.len() / ch;
        let mut frame_offset = 0;

        while frame_offset < total_frames {
            let chunk = (total_frames - frame_offset).min(MIXER_SUB_BLOCK_FRAMES);
            let stereo = &mut self.stereo_scratch[..chunk * 2];
            render_stereo(stereo);

            match ch {
                1 => {
                    for f in 0..chunk {
                        device_out[frame_offset + f] = 0.5 * (stereo[f * 2] + stereo[f * 2 + 1]);
                    }
                }
                2 => {
                    let dst = &mut device_out[frame_offset * 2..(frame_offset + chunk) * 2];
                    dst.copy_from_slice(stereo);
                }
                _ => {
                    for f in 0..chunk {
                        let base = (frame_offset + f) * ch;
                        device_out[base] = stereo[f * 2];
                        device_out[base + 1] = stereo[f * 2 + 1];
                        device_out[base + 2..base + ch].fill(0.0);
                    }
                }
            }
            frame_offset += chunk;
        }
    }

    /// Renders stereo `f32` in bounded sub-blocks and writes converted `i16` samples to `device_out`.
    pub fn render_into_i16(
        &mut self,
        device_out: &mut [i16],
        device_channels: u16,
        mut render_stereo: impl FnMut(&mut [f32]),
    ) {
        let ch = device_channels.max(1) as usize;
        let total_frames = device_out.len() / ch;
        let mut frame_offset = 0;

        while frame_offset < total_frames {
            let chunk = (total_frames - frame_offset).min(MIXER_SUB_BLOCK_FRAMES);
            let stereo = &mut self.stereo_scratch[..chunk * 2];
            render_stereo(stereo);

            match ch {
                1 => {
                    for f in 0..chunk {
                        let mono = 0.5 * (stereo[f * 2] + stereo[f * 2 + 1]);
                        device_out[frame_offset + f] = f32_to_i16(mono);
                    }
                }
                2 => {
                    for f in 0..chunk {
                        let base = (frame_offset + f) * 2;
                        device_out[base] = f32_to_i16(stereo[f * 2]);
                        device_out[base + 1] = f32_to_i16(stereo[f * 2 + 1]);
                    }
                }
                _ => {
                    for f in 0..chunk {
                        let base = (frame_offset + f) * ch;
                        device_out[base] = f32_to_i16(stereo[f * 2]);
                        device_out[base + 1] = f32_to_i16(stereo[f * 2 + 1]);
                        device_out[base + 2..base + ch].fill(0);
                    }
                }
            }
            frame_offset += chunk;
        }
    }

    /// Renders stereo `f32` in bounded sub-blocks and writes converted `u16` samples to `device_out`.
    pub fn render_into_u16(
        &mut self,
        device_out: &mut [u16],
        device_channels: u16,
        mut render_stereo: impl FnMut(&mut [f32]),
    ) {
        let ch = device_channels.max(1) as usize;
        let total_frames = device_out.len() / ch;
        let mut frame_offset = 0;

        while frame_offset < total_frames {
            let chunk = (total_frames - frame_offset).min(MIXER_SUB_BLOCK_FRAMES);
            let stereo = &mut self.stereo_scratch[..chunk * 2];
            render_stereo(stereo);

            match ch {
                1 => {
                    for f in 0..chunk {
                        let mono = 0.5 * (stereo[f * 2] + stereo[f * 2 + 1]);
                        device_out[frame_offset + f] = f32_to_u16(mono);
                    }
                }
                2 => {
                    for f in 0..chunk {
                        let base = (frame_offset + f) * 2;
                        device_out[base] = f32_to_u16(stereo[f * 2]);
                        device_out[base + 1] = f32_to_u16(stereo[f * 2 + 1]);
                    }
                }
                _ => {
                    for f in 0..chunk {
                        let base = (frame_offset + f) * ch;
                        device_out[base] = f32_to_u16(stereo[f * 2]);
                        device_out[base + 1] = f32_to_u16(stereo[f * 2 + 1]);
                        device_out[base + 2..base + ch].fill(32_768);
                    }
                }
            }
            frame_offset += chunk;
        }
    }
}

#[inline]
fn f32_to_i16(s: f32) -> i16 {
    let clamped = if s.is_finite() {
        s.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    (clamped * 32_767.0).round() as i16
}

#[inline]
fn f32_to_u16(s: f32) -> u16 {
    let clamped = if s.is_finite() {
        s.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    ((clamped * 0.5 + 0.5) * 65_535.0).round() as u16
}

/// Abstract audio output backend (Protocol 4).
///
/// The [`RealTimeMixer`] is moved into the backend on [`Self::start`] and reclaimed on
/// [`Self::stop`] so `DeviceSupervisor` can rebuild streams seamlessly without losing active
/// voice state and without ever sharing the mixer behind a callback-contended mutex.
pub trait AudioBackend: Send {
    fn device_info(&self) -> &NegotiatedDeviceInfo;
    fn start(
        &mut self,
        mixer: RealTimeMixer,
        error_flag: Arc<AtomicBool>,
    ) -> Result<(), AudioError>;
    fn stop(&mut self) -> Option<RealTimeMixer>;
}

// ---------------------------------------------------------------------------
// OfflineBackend (deterministic PCM rendering)
// ---------------------------------------------------------------------------

/// Deterministic offline backend rendering interleaved stereo `f32` PCM into caller buffers.
pub struct OfflineBackend {
    info: NegotiatedDeviceInfo,
    mixer: Option<RealTimeMixer>,
}

impl OfflineBackend {
    #[must_use]
    pub fn new(sample_rate: u32) -> Self {
        Self {
            info: NegotiatedDeviceInfo {
                device_name: "OfflineBackend".to_string(),
                sample_rate: sample_rate.max(1),
                channels: 2,
                sample_format: OutputSampleFormat::F32,
                min_callback_frames: None,
                max_callback_frames: None,
                estimated_device_latency_frames: Some(0),
            },
            mixer: None,
        }
    }

    /// Renders `out_interleaved_stereo.len() / 2` stereo frames deterministically.
    pub fn render_frames(&mut self, out_interleaved_stereo: &mut [f32]) {
        if let Some(mixer) = self.mixer.as_mut() {
            mixer.render_stereo_f32(out_interleaved_stereo, self.info.sample_rate);
        } else {
            out_interleaved_stereo.fill(0.0);
        }
    }

    #[inline]
    #[must_use]
    pub fn mixer(&self) -> Option<&RealTimeMixer> {
        self.mixer.as_ref()
    }
}

impl AudioBackend for OfflineBackend {
    fn device_info(&self) -> &NegotiatedDeviceInfo {
        &self.info
    }

    fn start(
        &mut self,
        mixer: RealTimeMixer,
        _error_flag: Arc<AtomicBool>,
    ) -> Result<(), AudioError> {
        self.mixer = Some(mixer);
        Ok(())
    }

    fn stop(&mut self) -> Option<RealTimeMixer> {
        self.mixer.take()
    }
}

// ---------------------------------------------------------------------------
// NullBackend (headless logical voice & clock advancement)
// ---------------------------------------------------------------------------

/// Headless backend that executes the exact same logical voice lifecycle & `AudioClock`
/// progression without opening an OS audio device or producing PCM samples.
pub struct NullBackend {
    info: NegotiatedDeviceInfo,
    mixer: Option<RealTimeMixer>,
}

impl NullBackend {
    #[must_use]
    pub fn new(sample_rate: u32) -> Self {
        Self {
            info: NegotiatedDeviceInfo {
                device_name: "NullBackend".to_string(),
                sample_rate: sample_rate.max(1),
                channels: 2,
                sample_format: OutputSampleFormat::F32,
                min_callback_frames: None,
                max_callback_frames: None,
                estimated_device_latency_frames: Some(0),
            },
            mixer: None,
        }
    }

    /// Advances logical voice state and `AudioClock` by `frames`.
    pub fn step_frames(&mut self, frames: usize) {
        if let Some(mixer) = self.mixer.as_mut() {
            mixer.step_null(frames, self.info.sample_rate);
        }
    }

    #[inline]
    #[must_use]
    pub fn mixer(&self) -> Option<&RealTimeMixer> {
        self.mixer.as_ref()
    }
}

impl AudioBackend for NullBackend {
    fn device_info(&self) -> &NegotiatedDeviceInfo {
        &self.info
    }

    fn start(
        &mut self,
        mixer: RealTimeMixer,
        _error_flag: Arc<AtomicBool>,
    ) -> Result<(), AudioError> {
        self.mixer = Some(mixer);
        Ok(())
    }

    fn stop(&mut self) -> Option<RealTimeMixer> {
        self.mixer.take()
    }
}

// ---------------------------------------------------------------------------
// CpalBackend (v1 default cross-platform desktop backend)
// ---------------------------------------------------------------------------

#[cfg(feature = "cpal-backend")]
mod cpal_impl {
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};

    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    use super::*;

    /// Guard wrapper owned exclusively by the CPAL callback closure.
    ///
    /// Never locks during audio callback invocations! When `cpal::Stream` is dropped on
    /// `CpalBackend::stop`, `Drop` returns the `RealTimeMixer` to `reclaim_slot` so
    /// `DeviceSupervisor` can resume it on a replacement device.
    struct ReclaimableCallbackState {
        mixer: Option<RealTimeMixer>,
        adapter: OutputFormatAdapter,
        output_sample_rate: u32,
        device_channels: u16,
        reclaim_slot: Arc<Mutex<Option<RealTimeMixer>>>,
    }

    impl Drop for ReclaimableCallbackState {
        fn drop(&mut self) {
            if let Some(mixer) = self.mixer.take()
                && let Ok(mut guard) = self.reclaim_slot.lock()
            {
                *guard = Some(mixer);
            }
        }
    }

    /// Cross-platform desktop audio backend powered by `cpal` (WASAPI, CoreAudio, ALSA/PipeWire).
    pub struct CpalBackend {
        device: cpal::Device,
        stream_config: cpal::StreamConfig,
        info: NegotiatedDeviceInfo,
        stream: Option<cpal::Stream>,
        reclaim_slot: Arc<Mutex<Option<RealTimeMixer>>>,
    }

    // SAFETY: `CpalBackend` is owned exclusively by the main-thread `DeviceSupervisor`;
    // `cpal::Stream` is only created, started, and dropped on the owning thread.
    unsafe impl Send for CpalBackend {}

    impl CpalBackend {
        /// Probes the default OS output device and negotiates sample rate, channels, and format
        /// following Protocol 4's fallback chain.
        pub fn new_default(preferred_sample_rate: Option<u32>) -> Result<Self, AudioError> {
            let host = cpal::default_host();
            let device = host
                .default_output_device()
                .ok_or_else(|| AudioError::Backend("no default audio output device found".into()))?;
            let device_name = device
                .name()
                .unwrap_or_else(|_| "Unknown Audio Device".to_string());

            let default_cfg = device.default_output_config().map_err(|e| {
                AudioError::Backend(format!("failed to query default output config: {e}"))
            })?;

            let mut chosen_format = map_cpal_format(default_cfg.sample_format());
            let mut chosen_channels = default_cfg.channels();
            let mut chosen_rate = default_cfg.sample_rate().0;
            let mut min_frames = None;
            let mut max_frames = None;

            if let Ok(supported) = device.supported_output_configs() {
                let candidates: Vec<_> = supported.collect();
                let target_rates: Vec<u32> = [
                    preferred_sample_rate,
                    Some(default_cfg.sample_rate().0),
                    Some(48_000),
                    Some(44_100),
                ]
                .into_iter()
                .flatten()
                .collect();

                'outer: for &rate in &target_rates {
                    for pref_ch in [2u16, default_cfg.channels(), 1u16] {
                        for pref_fmt in [
                            cpal::SampleFormat::F32,
                            cpal::SampleFormat::I16,
                            cpal::SampleFormat::U16,
                        ] {
                            if let Some(range) = candidates.iter().find(|r| {
                                r.channels() == pref_ch
                                    && r.sample_format() == pref_fmt
                                    && rate >= r.min_sample_rate().0
                                    && rate <= r.max_sample_rate().0
                            }) {
                                chosen_rate = rate;
                                chosen_channels = range.channels();
                                chosen_format = map_cpal_format(range.sample_format());
                                if let cpal::SupportedBufferSize::Range { min, max } =
                                    range.buffer_size()
                                {
                                    min_frames = Some(*min);
                                    max_frames = Some(*max);
                                }
                                break 'outer;
                            }
                        }
                    }
                }
            }

            let stream_config = cpal::StreamConfig {
                channels: chosen_channels,
                sample_rate: cpal::SampleRate(chosen_rate),
                buffer_size: cpal::BufferSize::Default,
            };

            let info = NegotiatedDeviceInfo {
                device_name,
                sample_rate: chosen_rate,
                channels: chosen_channels,
                sample_format: chosen_format,
                min_callback_frames: min_frames,
                max_callback_frames: max_frames,
                estimated_device_latency_frames: min_frames.or(Some(512)),
            };

            Ok(Self {
                device,
                stream_config,
                info,
                stream: None,
                reclaim_slot: Arc::new(Mutex::new(None)),
            })
        }
    }

    impl AudioBackend for CpalBackend {
        fn device_info(&self) -> &NegotiatedDeviceInfo {
            &self.info
        }

        fn start(
            &mut self,
            mixer: RealTimeMixer,
            error_flag: Arc<AtomicBool>,
        ) -> Result<(), AudioError> {
            let mut state = ReclaimableCallbackState {
                mixer: Some(mixer),
                adapter: OutputFormatAdapter::new(),
                output_sample_rate: self.info.sample_rate,
                device_channels: self.info.channels,
                reclaim_slot: Arc::clone(&self.reclaim_slot),
            };

            let err_cb = move |_err: cpal::StreamError| {
                // Debounced error flag; never reconstruct device inside callback.
                error_flag.swap(true, Ordering::Release);
            };

            let stream = match self.info.sample_format {
                OutputSampleFormat::F32 => self.device.build_output_stream(
                    &self.stream_config,
                    move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                        let ch = state.device_channels;
                        let rate = state.output_sample_rate;
                        if let Some(mixer) = state.mixer.as_mut() {
                            state.adapter.render_into_f32(data, ch, |stereo| {
                                mixer.render_stereo_f32(stereo, rate);
                            });
                        } else {
                            data.fill(0.0);
                        }
                    },
                    err_cb,
                    None,
                ),
                OutputSampleFormat::I16 => self.device.build_output_stream(
                    &self.stream_config,
                    move |data: &mut [i16], _: &cpal::OutputCallbackInfo| {
                        let ch = state.device_channels;
                        let rate = state.output_sample_rate;
                        if let Some(mixer) = state.mixer.as_mut() {
                            state.adapter.render_into_i16(data, ch, |stereo| {
                                mixer.render_stereo_f32(stereo, rate);
                            });
                        } else {
                            data.fill(0);
                        }
                    },
                    err_cb,
                    None,
                ),
                OutputSampleFormat::U16 => self.device.build_output_stream(
                    &self.stream_config,
                    move |data: &mut [u16], _: &cpal::OutputCallbackInfo| {
                        let ch = state.device_channels;
                        let rate = state.output_sample_rate;
                        if let Some(mixer) = state.mixer.as_mut() {
                            state.adapter.render_into_u16(data, ch, |stereo| {
                                mixer.render_stereo_f32(stereo, rate);
                            });
                        } else {
                            data.fill(32_768);
                        }
                    },
                    err_cb,
                    None,
                ),
            }
            .map_err(|e| AudioError::Backend(format!("failed to build CPAL output stream: {e}")))?;

            stream
                .play()
                .map_err(|e| AudioError::Backend(format!("failed to start CPAL stream: {e}")))?;
            self.stream = Some(stream);
            Ok(())
        }

        fn stop(&mut self) -> Option<RealTimeMixer> {
            // Dropping the CPAL stream stops the OS audio callback and runs
            // `ReclaimableCallbackState::drop`, returning `RealTimeMixer`.
            drop(self.stream.take());
            self.reclaim_slot.lock().ok().and_then(|mut g| g.take())
        }
    }

    fn map_cpal_format(fmt: cpal::SampleFormat) -> OutputSampleFormat {
        match fmt {
            cpal::SampleFormat::F32 => OutputSampleFormat::F32,
            cpal::SampleFormat::I16 => OutputSampleFormat::I16,
            cpal::SampleFormat::U16 => OutputSampleFormat::U16,
            _ => OutputSampleFormat::F32,
        }
    }
}

#[cfg(feature = "cpal-backend")]
pub use cpal_impl::CpalBackend;
