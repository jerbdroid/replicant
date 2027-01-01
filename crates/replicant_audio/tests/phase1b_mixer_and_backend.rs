//! Phase 1B tests: RealTimeMixer PCM correctness, resampling, soft clipper, OutputFormatAdapter,
//! WAV decoding & 5.1 downmix, NullBackend parity, DeviceSupervisor recovery, and bounded shutdown.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use replicant_audio::{
    AudioBackend, AudioBusId, AudioControlEvent, AudioDecodeError, AudioEngine, AudioEngineConfig,
    AudioGroupId, AudioGroupKind, BusParams, MASTER_CEILING_LINEAR, NegotiatedDeviceInfo,
    NullAudioEngine, OfflineAudioEngine, OutputFormatAdapter, OutputSampleFormat, PcmBuffer,
    PlayRequest, RealTimeMixer, VoiceFinishReason, VoiceParams, decode_audio, decode_wav,
    soft_clip_master,
};

fn dc_pcm(frames: usize, channels: u16, sample_rate: u32, value: f32) -> PcmBuffer {
    PcmBuffer::new(
        vec![value; frames * (channels as usize)].into_boxed_slice(),
        channels,
        sample_rate,
    )
    .unwrap()
}

fn sine_pcm(frames: usize, sample_rate: u32, freq_hz: f32, amp: f32) -> PcmBuffer {
    let mut samples = Vec::with_capacity(frames);
    for i in 0..frames {
        let t = i as f32 / sample_rate as f32;
        samples.push((2.0 * std::f32::consts::PI * freq_hz * t).sin() * amp);
    }
    PcmBuffer::new(samples.into_boxed_slice(), 1, sample_rate).unwrap()
}

#[test]
fn offline_mixer_renders_equal_power_panning_and_looping() {
    let mut engine = OfflineAudioEngine::new(AudioEngineConfig::default(), 48_000);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    engine.control.register_group(group).unwrap();

    // Mono DC 0.5 clip, panned hard left (-1.0) vs center (0.0) vs hard right (+1.0).
    let res = engine
        .control
        .publish_resource(dc_pcm(128, 1, 48_000, 0.5))
        .unwrap();

    // Center pan: L == R == 0.5 * cos(pi/4) = 0.5 * 0.70710678 ≈ 0.3535534
    let req_center = engine
        .control
        .play_clip(PlayRequest {
            resource: res,
            group,
            bus: AudioBusId::SFX,
            params: VoiceParams {
                volume: 1.0,
                pitch: 1.0,
                pan: 0.0,
            },
            spatial: Default::default(),
            looping: true,
            priority: 10,
        })
        .unwrap();

    let mut buf = vec![0.0_f32; 64 * 2];
    engine.render_frames(&mut buf);
    let expected = 0.5 * std::f32::consts::FRAC_1_SQRT_2;
    assert!((buf[0] - expected).abs() < 1e-4, "L={}", buf[0]);
    assert!((buf[1] - expected).abs() < 1e-4, "R={}", buf[1]);

    // Loop continuity across 300 frames (> 128-frame clip length) stays continuous.
    let mut long_buf = vec![0.0_f32; 300 * 2];
    engine.render_frames(&mut long_buf);
    for frame in long_buf.as_chunks::<2>().0 {
        assert!((frame[0] - expected).abs() < 1e-4);
        assert!((frame[1] - expected).abs() < 1e-4);
    }

    // Stop center voice and test hard-left pan (-1.0) -> L ≈ 0.5, R ≈ 0.0.
    let mut events = Vec::new();
    engine.poll_feedback(&mut events);
    engine.control.stop_request(req_center).unwrap();
    let mut drain = vec![0.0_f32; 512 * 2];
    engine.render_frames(&mut drain);
    engine.poll_feedback(&mut events);

    engine
        .control
        .play_clip(PlayRequest {
            resource: res,
            group,
            bus: AudioBusId::SFX,
            params: VoiceParams {
                volume: 1.0,
                pitch: 1.0,
                pan: -1.0,
            },
            spatial: Default::default(),
            looping: false,
            priority: 10,
        })
        .unwrap();
    engine.render_frames(&mut buf);
    assert!((buf[0] - 0.5).abs() < 1e-4, "hard-left L={}", buf[0]);
    assert!(buf[1].abs() < 1e-4, "hard-left R={}", buf[1]);
}

#[test]
fn offline_mixer_variable_callback_frame_counts_match_fixed_blocks() {
    let run = |chunk_sizes: &[usize]| -> Vec<f32> {
        let mut engine = OfflineAudioEngine::new(AudioEngineConfig::default(), 48_000);
        let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
        engine.control.register_group(group).unwrap();
        let res = engine
            .control
            .publish_resource(sine_pcm(1024, 48_000, 440.0, 0.4))
            .unwrap();
        engine
            .control
            .play_clip(PlayRequest {
                resource: res,
                group,
                bus: AudioBusId::SFX,
                params: VoiceParams::default(),
                spatial: Default::default(),
                looping: false,
                priority: 10,
            })
            .unwrap();

        let mut all = Vec::new();
        for &n in chunk_sizes {
            let mut chunk = vec![0.0_f32; n * 2];
            engine.render_frames(&mut chunk);
            all.extend_from_slice(&chunk);
        }
        all
    };

    let fixed = run(&[64, 64, 64, 64, 64, 64, 64, 64]); // 512 frames
    let variable = run(&[1, 7, 13, 63, 65, 127, 236]); // 1+7+13+63+65+127+236 = 512 frames
    assert_eq!(fixed.len(), variable.len());
    for (i, (a, b)) in fixed.iter().zip(variable.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-6,
            "sample {i} diverged between fixed ({a}) and variable ({b}) callbacks"
        );
    }
}

#[test]
fn offline_mixer_resamples_source_and_output_rates_and_tracks_dual_clock() {
    // Internal mixer at 48_000 Hz, output device at 44_100 Hz, source clip at 24_000 Hz.
    let cfg = AudioEngineConfig {
        internal_sample_rate: Some(48_000),
        ..AudioEngineConfig::default()
    };
    let mut engine = OfflineAudioEngine::new(cfg, 44_100);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    engine.control.register_group(group).unwrap();

    let res = engine
        .control
        .publish_resource(sine_pcm(2400, 24_000, 440.0, 0.3))
        .unwrap();
    engine
        .control
        .play_clip(PlayRequest {
            resource: res,
            group,
            bus: AudioBusId::SFX,
            params: VoiceParams::default(),
            spatial: Default::default(),
            looping: false,
            priority: 10,
        })
        .unwrap();

    let mut out = vec![0.0_f32; 441 * 2]; // 10 ms at 44.1 kHz
    engine.render_frames(&mut out);

    // Must produce non-silent finite audio.
    let peak = out.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
    assert!(peak > 0.1 && peak <= MASTER_CEILING_LINEAR, "peak={peak}");
    assert!(out.iter().all(|s| s.is_finite()));

    let clock = engine.control.clock();
    assert_eq!(clock.mixer_sample_rate, 48_000);
    assert_eq!(clock.output_sample_rate, 44_100);
    assert_eq!(clock.output_frames, 441);
    assert!(clock.mixer_frames >= 480);
}

#[test]
fn master_soft_clipper_enforces_ceiling_and_sanitizes_nonfinite() {
    assert_eq!(soft_clip_master(f32::NAN), 0.0);
    assert_eq!(soft_clip_master(f32::INFINITY), 0.0);
    assert_eq!(soft_clip_master(f32::NEG_INFINITY), 0.0);
    // Linear passthrough below knee
    assert_eq!(soft_clip_master(0.5), 0.5);
    assert_eq!(soft_clip_master(-0.5), -0.5);
    // Hard overdrive strictly bounded by -0.5 dBFS ceiling
    let hot = soft_clip_master(100.0);
    assert!(hot > 0.9 && hot <= MASTER_CEILING_LINEAR, "hot={hot}");
    let hot_neg = soft_clip_master(-100.0);
    assert!(
        (-MASTER_CEILING_LINEAR..-0.9).contains(&hot_neg),
        "hot_neg={hot_neg}"
    );
}

#[test]
fn bus_mute_keeps_cursor_advancing_while_bus_pause_freezes_cursor() {
    let mut engine = OfflineAudioEngine::new(AudioEngineConfig::default(), 48_000);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    engine.control.register_group(group).unwrap();
    let res = engine
        .control
        .publish_resource(dc_pcm(128, 2, 48_000, 0.4))
        .unwrap();

    // Mute SFX bus: output is silent, but 128-frame clip still completes after 256 frames.
    engine
        .control
        .set_bus_params(
            AudioBusId::SFX,
            BusParams {
                gain: 1.0,
                muted: true,
                paused: false,
            },
        )
        .unwrap();
    engine
        .control
        .play_clip(PlayRequest {
            resource: res,
            group,
            bus: AudioBusId::SFX,
            params: VoiceParams::default(),
            spatial: Default::default(),
            looping: false,
            priority: 10,
        })
        .unwrap();

    let mut buf = vec![0.0_f32; 256 * 2];
    engine.render_frames(&mut buf);
    assert!(buf.iter().all(|&s| s == 0.0), "muted bus must output silence");
    let mut events = Vec::new();
    engine.poll_feedback(&mut events);
    assert!(events.iter().any(|e| matches!(
        e,
        AudioControlEvent::VoiceFinished {
            reason: VoiceFinishReason::Completed,
            ..
        }
    )));

    // Pause SFX bus: cursor freezes and clip does NOT complete.
    engine
        .control
        .set_bus_params(
            AudioBusId::SFX,
            BusParams {
                gain: 1.0,
                muted: false,
                paused: true,
            },
        )
        .unwrap();
    engine
        .control
        .play_clip(PlayRequest {
            resource: res,
            group,
            bus: AudioBusId::SFX,
            params: VoiceParams::default(),
            spatial: Default::default(),
            looping: false,
            priority: 10,
        })
        .unwrap();
    engine.render_frames(&mut buf);
    events.clear();
    engine.poll_feedback(&mut events);
    assert!(!events
        .iter()
        .any(|e| matches!(e, AudioControlEvent::VoiceFinished { .. })));
    assert_eq!(engine.backend.mixer().unwrap().active_voice_count(), 1);
}

#[test]
fn null_backend_matches_offline_backend_lifecycle_and_clock() {
    let mut null_eng = NullAudioEngine::new(AudioEngineConfig::default(), 48_000);
    let mut off_eng = OfflineAudioEngine::new(AudioEngineConfig::default(), 48_000);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);

    null_eng.control.register_group(group).unwrap();
    off_eng.control.register_group(group).unwrap();

    let r_null = null_eng
        .control
        .publish_resource(dc_pcm(128, 2, 48_000, 0.5))
        .unwrap();
    let r_off = off_eng
        .control
        .publish_resource(dc_pcm(128, 2, 48_000, 0.5))
        .unwrap();

    null_eng
        .control
        .play_clip(PlayRequest {
            resource: r_null,
            group,
            bus: AudioBusId::SFX,
            params: VoiceParams::default(),
            spatial: Default::default(),
            looping: false,
            priority: 10,
        })
        .unwrap();
    off_eng
        .control
        .play_clip(PlayRequest {
            resource: r_off,
            group,
            bus: AudioBusId::SFX,
            params: VoiceParams::default(),
            spatial: Default::default(),
            looping: false,
            priority: 10,
        })
        .unwrap();

    let mut buf = vec![0.0_f32; 256 * 2];
    null_eng.step_frames(256);
    off_eng.render_frames(&mut buf);

    let mut ev_null = Vec::new();
    let mut ev_off = Vec::new();
    null_eng.poll_feedback(&mut ev_null);
    off_eng.poll_feedback(&mut ev_off);

    assert_eq!(ev_null, ev_off);
    assert_eq!(null_eng.control.clock(), off_eng.control.clock());
}

#[test]
fn output_format_adapter_converts_f32_i16_u16_and_channel_layouts() {
    let mut adapter = OutputFormatAdapter::new();

    // Mono downmix from stereo (L=0.8, R=0.2) -> 0.5
    let mut mono_f32 = vec![0.0_f32; 4];
    adapter.render_into_f32(&mut mono_f32, 1, |stereo| {
        for frame in stereo.as_chunks_mut::<2>().0 {
            frame[0] = 0.8;
            frame[1] = 0.2;
        }
    });
    assert!(mono_f32.iter().all(|&s| (s - 0.5).abs() < 1e-6));

    // Stereo i16 conversion: +1.0 -> 32767, -1.0 -> -32767
    let mut stereo_i16 = vec![0_i16; 4];
    adapter.render_into_i16(&mut stereo_i16, 2, |stereo| {
        for frame in stereo.as_chunks_mut::<2>().0 {
            frame[0] = 1.0;
            frame[1] = -1.0;
        }
    });
    assert_eq!(stereo_i16, vec![32_767, -32_767, 32_767, -32_767]);

    // 5.1 u16 mapping: front-L=0.0 -> 32768, front-R=+1.0 -> 65535, surround = midpoint 32768
    let mut surround_u16 = vec![0_u16; 6];
    adapter.render_into_u16(&mut surround_u16, 6, |stereo| {
        stereo[0] = 0.0;
        stereo[1] = 1.0;
    });
    assert_eq!(surround_u16, vec![32_768, 65_535, 32_768, 32_768, 32_768, 32_768]);
}

/// Helper to build a valid minimal WAV file in memory for testing.
fn build_wav(format_tag: u16, channels: u16, sample_rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
    let block_align = channels * (bits / 8);
    let byte_rate = sample_rate * (block_align as u32);
    let fmt_size = 16u32;
    let data_size = data.len() as u32;
    let riff_size = 4 + (8 + fmt_size) + (8 + data_size);

    let mut out = Vec::with_capacity((riff_size + 8) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&fmt_size.to_le_bytes());
    out.extend_from_slice(&format_tag.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_size.to_le_bytes());
    out.extend_from_slice(data);
    out
}

#[test]
fn wav_decoder_handles_pcm_float_5_1_downmix_and_errors() {
    // 16-bit mono PCM
    let mut pcm16 = Vec::new();
    pcm16.extend_from_slice(&16_384_i16.to_le_bytes()); // +0.5
    pcm16.extend_from_slice(&(-16_384_i16).to_le_bytes()); // -0.5
    let wav16 = build_wav(1, 1, 48_000, 16, &pcm16);
    let decoded = decode_audio(&wav16, Some("wav"), 1024).unwrap();
    assert_eq!(decoded.channels(), 1);
    assert_eq!(decoded.frame_count(), 2);
    assert!((decoded.samples()[0] - 0.5).abs() < 1e-4);
    assert!((decoded.samples()[1] + 0.5).abs() < 1e-4);

    // 32-bit IEEE float 5.1 -> deterministically downmixed to stereo
    let mut f32_5_1 = Vec::new();
    // L=0.5, R=0.2, C=0.0, LFE=0.9 (ignored), Ls=0.0, Rs=0.0
    for s in [0.5_f32, 0.2, 0.0, 0.9, 0.0, 0.0] {
        f32_5_1.extend_from_slice(&s.to_le_bytes());
    }
    let wav51 = build_wav(3, 6, 48_000, 32, &f32_5_1);
    let downmixed = decode_wav(&wav51, 1024).unwrap();
    assert_eq!(downmixed.channels(), 2);
    assert_eq!(downmixed.frame_count(), 1);
    assert!((downmixed.samples()[0] - 0.5).abs() < 1e-5);
    assert!((downmixed.samples()[1] - 0.2).abs() < 1e-5);

    // Size limit enforcement before allocation
    assert!(matches!(
        decode_wav(&wav16, 4),
        Err(AudioDecodeError::SizeLimitExceeded { .. })
    ));

    // Corrupt header rejected cleanly
    assert!(matches!(
        decode_wav(b"NOT_A_WAV", 1024),
        Err(AudioDecodeError::InvalidHeader(_))
    ));
}

/// Fault-injectable mock backend for testing DeviceSupervisor recovery & dead-callback shutdown.
struct MockSupervisedBackend {
    info: NegotiatedDeviceInfo,
    mixer: Option<RealTimeMixer>,
    error_flag: Option<Arc<AtomicBool>>,
}

impl MockSupervisedBackend {
    fn new(name: &str, sample_rate: u32) -> Self {
        Self {
            info: NegotiatedDeviceInfo {
                device_name: name.to_string(),
                sample_rate,
                channels: 2,
                sample_format: OutputSampleFormat::F32,
                min_callback_frames: Some(256),
                max_callback_frames: Some(512),
                estimated_device_latency_frames: Some(256),
            },
            mixer: None,
            error_flag: None,
        }
    }
}

impl AudioBackend for MockSupervisedBackend {
    fn device_info(&self) -> &NegotiatedDeviceInfo {
        &self.info
    }

    fn start(
        &mut self,
        mixer: RealTimeMixer,
        error_flag: Arc<AtomicBool>,
    ) -> Result<(), replicant_audio::AudioError> {
        self.mixer = Some(mixer);
        self.error_flag = Some(error_flag);
        Ok(())
    }

    fn stop(&mut self) -> Option<RealTimeMixer> {
        self.mixer.take()
    }
}

#[test]
fn device_supervisor_recovers_from_error_and_bounded_shutdown_handles_dead_callback() {
    let cfg = AudioEngineConfig {
        internal_sample_rate: None, // tracks device rate
        shutdown_fade_ms: 50,
        shutdown_timeout_ms: 100,
        ..AudioEngineConfig::default()
    };
    let initial = Box::new(MockSupervisedBackend::new("Headphones_48k", 48_000));
    let factory = Box::new(|| {
        Ok(Box::new(MockSupervisedBackend::new("Speakers_44k", 44_100)) as Box<dyn AudioBackend>)
    });

    let mut engine = AudioEngine::new_with_backend(cfg, initial, Some(factory)).unwrap();
    assert_eq!(engine.device_info().device_name, "Headphones_48k");
    assert_eq!(engine.device_info().sample_rate, 48_000);

    // Inject device-lost error flag (simulating CPAL error callback).
    engine.supervisor().error_flag().store(true, Ordering::Release);

    let mut events = Vec::new();
    let recovered = engine.update(&mut events).unwrap();
    assert!(recovered);
    assert_eq!(engine.supervisor().recovery_count(), 1);
    assert_eq!(engine.device_info().device_name, "Speakers_44k");
    assert_eq!(engine.device_info().sample_rate, 44_100);

    // Shutdown when callback is NOT advancing (dead callback) must complete quickly
    // within the liveness window (~25 ms) rather than hanging!
    let t0 = Instant::now();
    engine.shutdown();
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_millis() < 200,
        "bounded shutdown took too long on dead callback: {elapsed:?}"
    );
}
