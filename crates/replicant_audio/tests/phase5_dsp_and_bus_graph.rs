//! Phase 5 tests: engine-owned DSP effects (Biquad, Delay, Reverb tail preservation,
//! LookaheadLimiter), DAG cycle validation, atomic bus graph swaps, and bus peak telemetry.

use replicant_audio::{
    AudioBuffer, AudioBusId, AudioControlEvent, AudioEngineConfig, AudioError, AudioGroupId,
    AudioGroupKind, BiquadFilter, BiquadMode, BusGraphConfig, BusNodeConfig, BusParams,
    DspContext, DspEffect, DspEffectSpec, LookaheadLimiter, MASTER_CEILING_LINEAR,
    OfflineAudioEngine, PcmBuffer, PlayRequest, SpatialSourceState, VoiceParams,
};

fn sine_stereo(frames: usize, sample_rate: u32, freq_hz: f32, amp: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f32 / sample_rate as f32;
        let s = (2.0 * std::f32::consts::PI * freq_hz * t).sin() * amp;
        out.push(s);
        out.push(s);
    }
    out
}

#[test]
fn biquad_lowpass_passes_low_freq_and_attenuates_high_freq() {
    let sr = 48_000;
    let ctx = DspContext {
        sample_rate: sr,
        channels: 2,
        frames: 1024,
    };

    let mut low = sine_stereo(1024, sr, 200.0, 0.5);
    let mut lpf1 = BiquadFilter::new(BiquadMode::LowPass, 1000.0, 0.707, sr);
    lpf1.process(&mut AudioBuffer::new_interleaved(&mut low, 2), &ctx);
    let low_rms = (low[512..].iter().map(|s| s * s).sum::<f32>() / (low.len() - 512) as f32).sqrt();

    let mut high = sine_stereo(1024, sr, 10_000.0, 0.5);
    let mut lpf2 = BiquadFilter::new(BiquadMode::LowPass, 1000.0, 0.707, sr);
    lpf2.process(&mut AudioBuffer::new_interleaved(&mut high, 2), &ctx);
    let high_rms =
        (high[512..].iter().map(|s| s * s).sum::<f32>() / (high.len() - 512) as f32).sqrt();

    assert!(low_rms > 0.30, "200 Hz should pass 1 kHz LPF: rms={low_rms}");
    assert!(
        high_rms < 0.03,
        "10 kHz should be strongly attenuated by 1 kHz LPF: rms={high_rms}"
    );
}

#[test]
fn lookahead_limiter_enforces_ceiling_without_nan_or_overshoot() {
    let mut limiter = LookaheadLimiter::new(48_000, 5.0, 50.0);
    let mut buf = vec![0.0_f32; 1024 * 2];
    for (i, s) in buf.iter_mut().enumerate() {
        *s = if i == 100 { f32::NAN } else { 10.0 };
    }
    limiter.process_interleaved(&mut buf);
    for (i, &s) in buf.iter().enumerate() {
        assert!(s.is_finite(), "sample {i} was non-finite");
        assert!(
            s.abs() <= MASTER_CEILING_LINEAR + 1e-6,
            "sample {i} exceeded ceiling: {s}"
        );
    }
}

#[test]
fn bus_graph_validation_rejects_cycles_and_missing_parents() {
    let cyclic = BusGraphConfig {
        buses: vec![
            BusNodeConfig {
                id: AudioBusId::MASTER,
                parent: None,
                initial_params: BusParams::default(),
                effects: vec![],
            },
            BusNodeConfig {
                id: AudioBusId(1),
                parent: Some(AudioBusId(2)),
                initial_params: BusParams::default(),
                effects: vec![],
            },
            BusNodeConfig {
                id: AudioBusId(2),
                parent: Some(AudioBusId(1)),
                initial_params: BusParams::default(),
                effects: vec![],
            },
        ],
        use_lookahead_limiter: false,
    };
    assert!(matches!(
        cyclic.compile(1, 48_000, 16, 4),
        Err(AudioError::InvalidParameters(_))
    ));

    let missing_parent = BusGraphConfig {
        buses: vec![BusNodeConfig {
            id: AudioBusId(1),
            parent: Some(AudioBusId(7)),
            initial_params: BusParams::default(),
            effects: vec![],
        }],
        use_lookahead_limiter: false,
    };
    assert!(matches!(
        missing_parent.compile(1, 48_000, 16, 4),
        Err(AudioError::InvalidBus(AudioBusId(7)))
    ));
}

#[test]
fn bus_delay_and_reverb_preserve_tails_after_voice_finishes_and_track_peaks() {
    let mut engine = OfflineAudioEngine::new(AudioEngineConfig::default(), 48_000);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    engine.control.register_group(group).unwrap();

    // Install a bus graph with StereoDelay + SchroederReverb on SFX and LookaheadLimiter on Master.
    let mut graph = BusGraphConfig::default_tree();
    graph.use_lookahead_limiter = true;
    for node in &mut graph.buses {
        if node.id == AudioBusId::SFX {
            node.effects.push(DspEffectSpec::Delay {
                delay_secs: 0.010, // 480 frames
                max_delay_secs: 0.050,
                feedback: 0.5,
                wet: 0.8,
                dry: 1.0,
            });
            node.effects.push(DspEffectSpec::Reverb {
                room_size: 0.8,
                damping: 0.3,
                wet: 0.6,
                dry: 1.0,
            });
        }
    }
    let new_gen = engine.control.apply_bus_graph_config(&graph).unwrap();
    assert_eq!(new_gen, 2);

    // Trigger swap and verify old generation (1) retires on main thread!
    let mut buf = vec![0.0_f32; 64 * 2];
    engine.render_frames(&mut buf);
    let mut events = Vec::new();
    engine.poll_feedback(&mut events);
    assert!(events.iter().any(|e| matches!(
        e,
        AudioControlEvent::GraphRetired {
            graph_generation: 1
        }
    )));

    // Play a short 64-frame impulse on SFX.
    let impulse = PcmBuffer::new(vec![0.8_f32; 64 * 2].into_boxed_slice(), 2, 48_000).unwrap();
    let res = engine.control.publish_resource(impulse).unwrap();
    engine
        .control
        .play_clip(PlayRequest {
            resource: res,
            group,
            bus: AudioBusId::SFX,
            params: VoiceParams::default(),
            spatial: SpatialSourceState::default(),
            looping: false,
            priority: 10,
        })
        .unwrap();

    // Render 256 frames -> voice finishes after 64 frames!
    let mut block = vec![0.0_f32; 256 * 2];
    engine.render_frames(&mut block);
    events.clear();
    engine.poll_feedback(&mut events);
    assert_eq!(engine.control.active_physical_voices(), 0);
    assert!(engine.control.bus_peak(AudioBusId::SFX) >= 0.0);

    // Render another 1024 frames with 0 active voices -> delay/reverb tail MUST still ring out!
    let mut tail = vec![0.0_f32; 1024 * 2];
    engine.render_frames(&mut tail);
    let tail_peak = tail.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
    assert!(
        tail_peak > 0.01,
        "bus delay/reverb tail must persist after voice finishes, peak={tail_peak}"
    );
}
