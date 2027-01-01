//! Phase 4 streaming tests: WAV streaming decoder, adaptive watermarks, frame-accurate
//! LoopRegion, underrun policies (FreezeCursor / AdvanceCursor), 3-position stream
//! virtualization + seek-on-promote, and multi-stream round-robin fairness.

use std::sync::Arc;

use replicant_audio::{
    AudioBusId, AudioControlEvent, AudioEngineConfig, AudioGroupId, AudioGroupKind,
    BeyondMaxDistancePolicy, LoopRegion, OfflineAudioEngine, Spatial3dSettings, SpatialMode,
    SpatialSourceState, StreamBufferConfig, UnderrunPolicy, VoiceFinishReason, VoiceParams,
    WavStreamDecoder,
};

fn build_wav_f32_mono(sample_rate: u32, samples: &[f32]) -> Arc<[u8]> {
    let data_bytes = (samples.len() * 4) as u32;
    let riff_size = 4 + (8 + 16) + (8 + data_bytes);
    let mut out = Vec::with_capacity((riff_size + 8) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out.into()
}

#[test]
fn wav_stream_plays_deterministically_and_closes_slot_on_completion() {
    let cfg = AudioEngineConfig {
        stream_buffer_config: StreamBufferConfig {
            capacity_frames: 1024,
            low_watermark_frames: 128,
            target_watermark_frames: 512,
        },
        ..AudioEngineConfig::default()
    };
    let mut engine = OfflineAudioEngine::new(cfg, 48_000);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    engine.control.register_group(group).unwrap();

    // 400-frame constant 0.5 WAV stream.
    let wav = build_wav_f32_mono(48_000, &vec![0.5_f32; 400]);
    let decoder = Box::new(WavStreamDecoder::new(wav).unwrap());

    let req = engine
        .control
        .play_stream(
            decoder,
            group,
            AudioBusId::MUSIC,
            VoiceParams::default(),
            SpatialSourceState::default(),
            false,
            None,
            UnderrunPolicy::FreezeCursor,
            10,
        )
        .unwrap();
    assert_eq!(engine.control.open_stream_count(), 1);

    // Pump decoder to fill ring above low watermark, then render 256 frames.
    assert!(engine.pump_streams() >= 400);
    let mut buf = vec![0.0_f32; 256 * 2];
    engine.render_frames(&mut buf);
    assert!(buf[10].abs() > 0.4, "stream should render audible PCM, got {}", buf[10]);

    // Render another 256 frames -> stream completes and closes slot automatically!
    engine.render_frames(&mut buf);
    let mut events = Vec::new();
    engine.poll_feedback(&mut events);
    assert!(events.iter().any(|e| matches!(
        e,
        AudioControlEvent::VoiceFinished {
            request_id,
            reason: VoiceFinishReason::Completed,
            ..
        } if *request_id == req
    )));
    assert_eq!(engine.control.open_stream_count(), 0);
}

#[test]
fn stream_seamless_loop_region_loops_frame_accurately() {
    let cfg = AudioEngineConfig {
        stream_buffer_config: StreamBufferConfig {
            capacity_frames: 1024,
            low_watermark_frames: 64,
            target_watermark_frames: 512,
        },
        ..AudioEngineConfig::default()
    };
    let mut engine = OfflineAudioEngine::new(cfg, 48_000);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    engine.control.register_group(group).unwrap();

    // Frames 0..100 = 0.2, frames 100..200 = 0.6, frames 200..300 = 0.9.
    // LoopRegion [100, 200) must loop strictly on 0.6 after initial intro!
    let mut samples = Vec::with_capacity(300);
    samples.extend(std::iter::repeat_n(0.2_f32, 100));
    samples.extend(std::iter::repeat_n(0.6_f32, 100));
    samples.extend(std::iter::repeat_n(0.9_f32, 100));
    let wav = build_wav_f32_mono(48_000, &samples);
    let decoder = Box::new(WavStreamDecoder::new(wav).unwrap());

    engine
        .control
        .play_stream(
            decoder,
            group,
            AudioBusId::MUSIC,
            VoiceParams::default(),
            SpatialSourceState::default(),
            true,
            Some(LoopRegion {
                start_frame: 100,
                end_frame: 200,
            }),
            UnderrunPolicy::FreezeCursor,
            10,
        )
        .unwrap();

    engine.pump_streams();
    let mut buf = vec![0.0_f32; 450 * 2];
    engine.render_frames(&mut buf);

    // After intro (frame 150..440), every sample must be ~0.6 (never 0.9 from past loop end!).
    for f in 150..440 {
        let s = buf[f * 2];
        assert!(
            (s - 0.6).abs() < 0.05,
            "frame {f} expected loop value ~0.6, got {s}"
        );
    }
}

#[test]
fn stream_underrun_triggers_starved_recovers_cleanly_without_blocking() {
    let cfg = AudioEngineConfig {
        stream_buffer_config: StreamBufferConfig {
            capacity_frames: 256,
            low_watermark_frames: 64,
            target_watermark_frames: 128,
        },
        ..AudioEngineConfig::default()
    };
    let mut engine = OfflineAudioEngine::new(cfg, 48_000);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    engine.control.register_group(group).unwrap();

    let wav = build_wav_f32_mono(48_000, &vec![0.5_f32; 2000]);
    let decoder = Box::new(WavStreamDecoder::new(wav).unwrap());
    engine
        .control
        .play_stream(
            decoder,
            group,
            AudioBusId::MUSIC,
            VoiceParams::default(),
            SpatialSourceState::default(),
            false,
            None,
            UnderrunPolicy::FreezeCursor,
            10,
        )
        .unwrap();

    // Pump 128 frames, then render 256 frames WITHOUT pumping -> forces underrun!
    engine.pump_streams();
    let mut buf = vec![0.0_f32; 256 * 2];
    engine.render_frames(&mut buf);
    assert!(
        engine.control.stream_underruns() >= 1,
        "expected stream underrun counter to increment"
    );

    // Now refill (128 frames) and render 120 frames (within watermark) -> recovers cleanly!
    engine.pump_streams();
    let mut recover_buf = vec![0.0_f32; 120 * 2];
    engine.render_frames(&mut recover_buf);
    let tail_peak = recover_buf[recover_buf.len() - 2].abs();
    assert!(
        tail_peak > 0.15,
        "stream should recover after refill, peak={tail_peak}"
    );
}

#[test]
fn stream_virtualization_stops_decoding_advances_logical_cursor_and_seeks_on_promote() {
    let cfg = AudioEngineConfig {
        stream_buffer_config: StreamBufferConfig {
            capacity_frames: 512,
            low_watermark_frames: 64,
            target_watermark_frames: 256,
        },
        ..AudioEngineConfig::default()
    };
    let mut engine = OfflineAudioEngine::new(cfg, 48_000);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    engine.control.register_group(group).unwrap();

    // First 1000 frames = 0.2, frames 1000..3000 = 0.7!
    let mut samples = Vec::with_capacity(3000);
    samples.extend(std::iter::repeat_n(0.2_f32, 1000));
    samples.extend(std::iter::repeat_n(0.7_f32, 2000));
    let wav = build_wav_f32_mono(48_000, &samples);
    let decoder = Box::new(WavStreamDecoder::new(wav).unwrap());

    // Start far away (beyond max_distance=10 with BeyondMaxDistancePolicy::Virtualize).
    let far_spatial = SpatialSourceState {
        mode: SpatialMode::Spatial3d(Spatial3dSettings {
            ref_distance: 1.0,
            max_distance: 10.0,
            beyond_max: BeyondMaxDistancePolicy::Virtualize,
            ..Spatial3dSettings::default()
        }),
        position: [50.0, 0.0, 0.0],
        ..SpatialSourceState::default()
    };

    let req = engine
        .control
        .play_stream(
            decoder,
            group,
            AudioBusId::AMBIENCE,
            VoiceParams::default(),
            far_spatial,
            false,
            None,
            UnderrunPolicy::FreezeCursor,
            10,
        )
        .unwrap();

    // Step 1200 frames while virtualized -> decoder must NOT decode, logical cursor advances to ~1200!
    let mut buf = vec![0.0_f32; 1200 * 2];
    engine.render_frames(&mut buf);
    assert_eq!(engine.control.active_virtual_voices(), 1);
    assert_eq!(engine.pump_streams(), 0, "virtualized stream must stop decoding");

    // Move source close to listener -> promotes to Seeking -> seeks to frame ~1200 (value 0.7)!
    let mut events = Vec::new();
    engine.poll_feedback(&mut events);
    let near_spatial = SpatialSourceState {
        position: [0.0, 0.0, -1.0],
        ..far_spatial
    };
    engine.control.set_request_spatial(req, near_spatial).unwrap();

    // Trigger promotion & seek request on RT, then pump scheduler to execute seek + prebuffer.
    let mut small = vec![0.0_f32; 64 * 2];
    engine.render_frames(&mut small);
    assert!(engine.pump_streams() >= 64);

    // Render 512 frames in 128-frame chunks while pumping the scheduler (simulating live decode).
    let mut after = vec![0.0_f32; 128 * 2];
    for _ in 0..4 {
        engine.pump_streams();
        engine.render_frames(&mut after);
    }
    let sample = after[after.len() - 2];
    assert!(
        (sample - 0.7).abs() < 0.1,
        "promoted stream must seek to logical cursor (~0.7 region), got {sample}"
    );
}

#[test]
fn multi_stream_scheduler_serves_all_streams_fairly() {
    let cfg = AudioEngineConfig {
        max_streams: 4,
        stream_buffer_config: StreamBufferConfig {
            capacity_frames: 4096,
            low_watermark_frames: 128,
            target_watermark_frames: 2048,
        },
        ..AudioEngineConfig::default()
    };
    let mut engine = OfflineAudioEngine::new(cfg, 48_000);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    engine.control.register_group(group).unwrap();

    for i in 0..4 {
        let wav = build_wav_f32_mono(48_000, &vec![0.1 * (i + 1) as f32; 4000]);
        let dec = Box::new(WavStreamDecoder::new(wav).unwrap());
        engine
            .control
            .play_stream(
                dec,
                group,
                AudioBusId::MUSIC,
                VoiceParams::default(),
                SpatialSourceState::default(),
                false,
                None,
                UnderrunPolicy::FreezeCursor,
                10,
            )
            .unwrap();
    }

    // One round-robin pump must serve all 4 streams!
    let decoded = engine.pump_streams();
    assert_eq!(decoded, 4 * 2048);
}
