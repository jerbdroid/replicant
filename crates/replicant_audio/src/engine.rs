//! Top-level [`AudioEngine`], main-thread [`DeviceSupervisor`], and liveness-checked
//! bounded shutdown (Rev 3 Protocol 4).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::backend::{AudioBackend, NegotiatedDeviceInfo, NullBackend, OfflineBackend};
use crate::control::{AudioControl, AudioControlEvent};
use crate::types::{AudioClock, AudioEngineConfig, AudioError};

/// Liveness window used during shutdown to detect a dead/stopped OS audio callback.
const SHUTDOWN_LIVENESS_WINDOW_MS: u64 = 25;

/// Factory closure invoked by [`DeviceSupervisor`] to construct a replacement [`AudioBackend`]
/// after an OS device error or hot-plug disconnect.
pub type BackendFactory = Box<dyn FnMut() -> Result<Box<dyn AudioBackend>, AudioError> + Send>;

/// Main-thread supervisor managing backend lifecycle, hot-plug recovery, and sample-rate
/// adaptation without ever blocking the audio callback.
pub struct DeviceSupervisor {
    backend: Box<dyn AudioBackend>,
    factory: Option<BackendFactory>,
    error_flag: Arc<AtomicBool>,
    recovery_count: u64,
}

impl DeviceSupervisor {
    #[must_use]
    pub fn new(
        backend: Box<dyn AudioBackend>,
        factory: Option<BackendFactory>,
        error_flag: Arc<AtomicBool>,
    ) -> Self {
        Self {
            backend,
            factory,
            error_flag,
            recovery_count: 0,
        }
    }

    #[inline]
    #[must_use]
    pub fn device_info(&self) -> &NegotiatedDeviceInfo {
        self.backend.device_info()
    }

    #[inline]
    #[must_use]
    pub fn error_flag(&self) -> &Arc<AtomicBool> {
        &self.error_flag
    }

    #[inline]
    #[must_use]
    pub fn recovery_count(&self) -> u64 {
        self.recovery_count
    }

    /// Checks `error_flag`; if set, stops the failed backend, reclaims the `RealTimeMixer`,
    /// negotiates a replacement backend via `factory`, updates mixer rate if `internal_sample_rate`
    /// is `None`, and resumes playback seamlessly.
    ///
    /// Returns `Ok(true)` if recovery occurred, `Ok(false)` if healthy.
    pub fn poll_and_recover(
        &mut self,
        internal_sample_rate: Option<u32>,
    ) -> Result<bool, AudioError> {
        if !self.error_flag.load(Ordering::Acquire) {
            return Ok(false);
        }

        let Some(factory) = self.factory.as_mut() else {
            return Err(AudioError::Backend(
                "audio device error occurred and no recovery factory is configured".into(),
            ));
        };

        let mut mixer = self.backend.stop().ok_or_else(|| {
            AudioError::Backend("failed to reclaim mixer during device recovery".into())
        })?;

        let mut new_backend = factory()?;
        let new_rate = new_backend.device_info().sample_rate;
        if internal_sample_rate.is_none() {
            mixer.set_mixer_sample_rate(new_rate);
        }

        let new_error_flag = Arc::new(AtomicBool::new(false));
        new_backend.start(mixer, Arc::clone(&new_error_flag))?;

        self.backend = new_backend;
        self.error_flag = new_error_flag;
        self.recovery_count += 1;
        Ok(true)
    }

    pub fn stop(&mut self) {
        let _ = self.backend.stop();
    }
}

/// Top-level real-time audio engine pairing [`AudioControl`] with a supervised [`AudioBackend`].
pub struct AudioEngine {
    control: AudioControl,
    supervisor: DeviceSupervisor,
}

impl AudioEngine {
    /// Creates and starts an [`AudioEngine`] using a concrete [`AudioBackend`] and optional
    /// hot-plug recovery factory.
    pub fn new_with_backend(
        config: AudioEngineConfig,
        mut backend: Box<dyn AudioBackend>,
        factory: Option<BackendFactory>,
    ) -> Result<Self, AudioError> {
        let negotiated_rate = backend.device_info().sample_rate;
        let mixer_rate = config.internal_sample_rate.unwrap_or(negotiated_rate);
        let (mut control, mixer) =
            AudioControl::new_mixer_pair(config, mixer_rate, negotiated_rate);
        control.start_stream_worker();

        let error_flag = Arc::new(AtomicBool::new(false));
        backend.start(mixer, Arc::clone(&error_flag))?;

        let supervisor = DeviceSupervisor::new(backend, factory, error_flag);
        Ok(Self {
            control,
            supervisor,
        })
    }

    /// Creates and starts an [`AudioEngine`] backed by [`crate::backend::CpalBackend`] with
    /// automatic hot-plug recovery.
    #[cfg(feature = "cpal-backend")]
    pub fn new_cpal(config: AudioEngineConfig) -> Result<Self, AudioError> {
        let pref = config.preferred_sample_rate;
        let backend = Box::new(crate::backend::CpalBackend::new_default(pref)?);
        let factory: BackendFactory = Box::new(move || {
            Ok(Box::new(crate::backend::CpalBackend::new_default(pref)?))
        });
        Self::new_with_backend(config, backend, Some(factory))
    }

    #[inline]
    #[must_use]
    pub fn control(&self) -> &AudioControl {
        &self.control
    }

    #[inline]
    pub fn control_mut(&mut self) -> &mut AudioControl {
        &mut self.control
    }

    #[inline]
    #[must_use]
    pub fn device_info(&self) -> &NegotiatedDeviceInfo {
        self.supervisor.device_info()
    }

    #[inline]
    #[must_use]
    pub fn supervisor(&self) -> &DeviceSupervisor {
        &self.supervisor
    }

    #[inline]
    #[must_use]
    pub fn clock(&self) -> AudioClock {
        self.control.clock()
    }

    /// Polls feedback, acknowledges finished voice slots, and checks `DeviceSupervisor` for
    /// device-lost recovery.
    pub fn update(&mut self, out_events: &mut Vec<AudioControlEvent>) -> Result<bool, AudioError> {
        self.control.poll_feedback(out_events);
        self.supervisor
            .poll_and_recover(self.control.config().internal_sample_rate)
    }

    /// Executes Protocol 4 liveness-checked bounded shutdown.
    ///
    /// Never hangs indefinitely even if the OS audio callback has died or stopped firing.
    pub fn shutdown(&mut self) {
        let fade_ms = self.control.config().shutdown_fade_ms;
        let timeout = Duration::from_millis(self.control.config().shutdown_timeout_ms as u64);
        let liveness_window = Duration::from_millis(SHUTDOWN_LIVENESS_WINDOW_MS);

        self.control.begin_shutdown(fade_ms);

        let start = Instant::now();
        let mut last_frames = self.control.clock().output_frames;
        let mut last_progress = start;
        let mut scratch_events = Vec::new();

        while !self.control.is_shutdown_acknowledged() {
            self.control.poll_feedback(&mut scratch_events);
            scratch_events.clear();

            // Abort wait immediately if device already failed.
            if self.supervisor.error_flag().load(Ordering::Acquire) {
                break;
            }

            let now = Instant::now();
            if now.duration_since(start) >= timeout {
                break;
            }

            let cur_frames = self.control.clock().output_frames;
            if cur_frames != last_frames {
                last_frames = cur_frames;
                last_progress = now;
            } else if now.duration_since(last_progress) >= liveness_window {
                // Callback is dead/silent; do not wait for fade completion.
                break;
            }

            std::thread::sleep(Duration::from_millis(1));
        }

        self.supervisor.stop();
        self.control.stop_stream_worker();
        self.control.poll_feedback(&mut scratch_events);
    }
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        if !self.control.is_shutting_down() {
            self.shutdown();
        } else {
            self.supervisor.stop();
        }
    }
}

/// Convenience wrapper owning [`AudioControl`] + [`OfflineBackend`] for deterministic PCM
/// rendering and golden audio tests.
pub struct OfflineAudioEngine {
    pub control: AudioControl,
    pub backend: OfflineBackend,
}

impl OfflineAudioEngine {
    #[must_use]
    pub fn new(config: AudioEngineConfig, output_sample_rate: u32) -> Self {
        let mixer_rate = config.internal_sample_rate.unwrap_or(output_sample_rate);
        let (control, mixer) =
            AudioControl::new_mixer_pair(config, mixer_rate, output_sample_rate);
        let mut backend = OfflineBackend::new(output_sample_rate);
        backend
            .start(mixer, Arc::new(AtomicBool::new(false)))
            .expect("OfflineBackend::start is infallible");
        Self { control, backend }
    }

    pub fn render_frames(&mut self, out_interleaved_stereo: &mut [f32]) {
        self.backend.render_frames(out_interleaved_stereo);
    }

    pub fn pump_streams(&self) -> usize {
        self.control.pump_streams()
    }

    pub fn poll_feedback(&mut self, out_events: &mut Vec<AudioControlEvent>) {
        self.control.poll_feedback(out_events);
    }
}

/// Convenience wrapper owning [`AudioControl`] + [`NullBackend`] for headless simulation and CI.
pub struct NullAudioEngine {
    pub control: AudioControl,
    pub backend: NullBackend,
}

impl NullAudioEngine {
    #[must_use]
    pub fn new(config: AudioEngineConfig, sample_rate: u32) -> Self {
        let mixer_rate = config.internal_sample_rate.unwrap_or(sample_rate);
        let (control, mixer) = AudioControl::new_mixer_pair(config, mixer_rate, sample_rate);
        let mut backend = NullBackend::new(sample_rate);
        backend
            .start(mixer, Arc::new(AtomicBool::new(false)))
            .expect("NullBackend::start is infallible");
        Self { control, backend }
    }

    pub fn step_frames(&mut self, frames: usize) {
        self.backend.step_frames(frames);
    }

    pub fn pump_streams(&self) -> usize {
        self.control.pump_streams()
    }

    pub fn poll_feedback(&mut self, out_events: &mut Vec<AudioControlEvent>) {
        self.control.poll_feedback(out_events);
    }
}
