//! Phase 3 tests: 2D/3D stereo spatialization, attenuation validation, directional cones,
//! safe Doppler, listener-driven spatial updates, and voice virtualization with hysteresis
//! & reserved UI physical slots.

use replicant_audio::{
    AttenuationModel, AudioBusId, AudioEngineConfig, AudioError, AudioGroupId, AudioGroupKind,
    AudioWorldSettings, BeyondMaxDistancePolicy, DirectionalCone, ListenerState,
    OfflineAudioEngine, PcmBuffer, PlayRequest, Spatial2dSettings, Spatial3dSettings, SpatialMode,
    SpatialSourceState, VoiceParams, evaluate_spatial,
};

fn dc_mono(frames: usize, value: f32) -> PcmBuffer {
    PcmBuffer::new(vec![value; frames].into_boxed_slice(), 1, 48_000).unwrap()
}

#[test]
fn attenuation_validation_curves_and_beyond_max_policies() {
    // Degenerate parameters rejected by validation.
    let bad = Spatial3dSettings {
        ref_distance: 10.0,
        max_distance: 5.0,
        ..Spatial3dSettings::default()
    };
    assert!(matches!(bad.validate(), Err(AudioError::InvalidParameters(_))));

    let bad_world = AudioWorldSettings {
        units_per_meter: 0.0,
        ..AudioWorldSettings::default()
    };
    assert!(matches!(
        bad_world.validate(),
        Err(AudioError::InvalidParameters(_))
    ));

    let world = AudioWorldSettings::default();
    let listener = ListenerState::default();

    // Linear attenuation at midpoint between ref=1 and max=11 -> distance=6 -> gain=0.5.
    let src_mid = SpatialSourceState {
        mode: SpatialMode::Spatial3d(Spatial3dSettings {
            ref_distance: 1.0,
            max_distance: 11.0,
            rolloff: 1.0,
            attenuation: AttenuationModel::Linear,
            beyond_max: BeyondMaxDistancePolicy::ClampMinGain(0.2),
            ..Spatial3dSettings::default()
        }),
        position: [0.0, 0.0, -6.0],
        ..SpatialSourceState::default()
    };
    let eval_mid = evaluate_spatial(world, listener, src_mid);
    assert!((eval_mid.distance_gain - 0.5).abs() < 1e-5);
    assert!(!eval_mid.virtualize_hint);

    // Beyond max_distance with ClampMinGain(0.2) returns 0.2 (not overridden to 0.0).
    let mut src_far = src_mid;
    src_far.position = [0.0, 0.0, -20.0];
    let eval_far = evaluate_spatial(world, listener, src_far);
    assert!((eval_far.distance_gain - 0.2).abs() < 1e-5);

    // Beyond max_distance with Virtualize returns gain=0.0 + virtualize_hint=true.
    let src_virt = SpatialSourceState {
        mode: SpatialMode::Spatial3d(Spatial3dSettings {
            ref_distance: 1.0,
            max_distance: 10.0,
            beyond_max: BeyondMaxDistancePolicy::Virtualize,
            ..Spatial3dSettings::default()
        }),
        position: [15.0, 0.0, 0.0],
        ..SpatialSourceState::default()
    };
    let eval_virt = evaluate_spatial(world, listener, src_virt);
    assert_eq!(eval_virt.distance_gain, 0.0);
    assert!(eval_virt.virtualize_hint);
}

#[test]
fn directional_cone_attenuation_inner_transition_and_outer() {
    let world = AudioWorldSettings::default();
    let listener = ListenerState::default(); // at origin

    let cone = DirectionalCone {
        inner_cone_angle: std::f32::consts::FRAC_PI_3, // half = 30 deg
        outer_cone_angle: std::f32::consts::FRAC_PI_2, // half = 45 deg
        outer_cone_gain: 0.2,
    };
    cone.validate().unwrap();

    // Source at (0, 0, -2) pointing directly at listener (+Z) -> alpha = 0 -> gain = 1.0.
    let mut src = SpatialSourceState {
        mode: SpatialMode::Spatial3d(Spatial3dSettings {
            cone: Some(cone),
            ..Spatial3dSettings::default()
        }),
        position: [0.0, 0.0, -2.0],
        forward: [0.0, 0.0, 1.0],
        velocity: [0.0, 0.0, 0.0],
    };
    assert!((evaluate_spatial(world, listener, src).cone_gain - 1.0).abs() < 1e-5);

    // Pointing away from listener (-Z) -> alpha = 180 deg -> outer_cone_gain = 0.2.
    src.forward = [0.0, 0.0, -1.0];
    assert!((evaluate_spatial(world, listener, src).cone_gain - 0.2).abs() < 1e-5);

    // Degenerate zero forward falls back safely to omnidirectional 1.0.
    src.forward = [0.0, 0.0, 0.0];
    assert!((evaluate_spatial(world, listener, src).cone_gain - 1.0).abs() < 1e-5);
}

#[test]
fn doppler_approaching_receding_and_clamping() {
    let world = AudioWorldSettings::default(); // c = 343 m/s
    let listener = ListenerState::default();

    // Source at +10m on X axis, moving toward listener (-X at 50 m/s) -> higher pitch (> 1.0).
    let mut src = SpatialSourceState {
        mode: SpatialMode::Spatial3d(Spatial3dSettings {
            doppler_enabled: true,
            min_doppler_pitch: 0.5,
            max_doppler_pitch: 2.0,
            ..Spatial3dSettings::default()
        }),
        position: [10.0, 0.0, 0.0],
        forward: [0.0, 0.0, -1.0],
        velocity: [-50.0, 0.0, 0.0],
    };
    let approach = evaluate_spatial(world, listener, src).doppler_pitch;
    assert!(approach > 1.1 && approach < 1.3, "approach={approach}");

    // Receding (+X at 50 m/s) -> lower pitch (< 1.0).
    src.velocity = [50.0, 0.0, 0.0];
    let recede = evaluate_spatial(world, listener, src).doppler_pitch;
    assert!(recede > 0.7 && recede < 0.95, "recede={recede}");

    // Supersonic velocity clamps cleanly to [0.5, 2.0] with no NaN/Inf.
    src.velocity = [-10_000.0, 0.0, 0.0];
    assert_eq!(evaluate_spatial(world, listener, src).doppler_pitch, 2.0);
}

#[test]
fn moving_listener_updates_stationary_source_panning_live() {
    let mut engine = OfflineAudioEngine::new(AudioEngineConfig::default(), 48_000);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    engine.control.register_group(group).unwrap();
    let res = engine.control.publish_resource(dc_mono(48_000, 0.5)).unwrap();

    // Stationary 2D source at X = +5.0 (right of origin).
    engine
        .control
        .play_clip(PlayRequest {
            resource: res,
            group,
            bus: AudioBusId::SFX,
            params: VoiceParams::default(),
            spatial: SpatialSourceState {
                mode: SpatialMode::Spatial2d(Spatial2dSettings {
                    ref_distance: 10.0, // keep distance gain = 1.0
                    max_distance: 50.0,
                    pan_distance: 5.0,
                    ..Spatial2dSettings::default()
                }),
                position: [5.0, 0.0, 0.0],
                ..SpatialSourceState::default()
            },
            looping: true,
            priority: 10,
        })
        .unwrap();

    // Listener at origin -> source is to the right -> R > L.
    let mut buf = vec![0.0_f32; 128 * 2];
    engine.render_frames(&mut buf);
    let l1 = buf[buf.len() - 2];
    let r1 = buf[buf.len() - 1];
    assert!(r1 > l1 * 5.0, "expected hard right: L={l1}, R={r1}");

    // Move listener to X = +10.0 (source is now to the LEFT of listener) without touching source!
    engine.control.set_listener(ListenerState {
        position: [10.0, 0.0, 0.0],
        ..ListenerState::default()
    });
    // Render ~40 ms so pan smoothing converges.
    let mut settle = vec![0.0_f32; 2048 * 2];
    engine.render_frames(&mut settle);
    let l2 = settle[settle.len() - 2];
    let r2 = settle[settle.len() - 1];
    assert!(l2 > r2 * 5.0, "expected hard left after listener moved: L={l2}, R={r2}");
}

#[test]
fn voice_virtualization_enforces_reserved_ui_slots_hysteresis_and_cursor_advance() {
    // 4 physical slots total, 1 reserved for UI -> max 3 non-UI physical voices, 8 logical.
    let cfg = AudioEngineConfig {
        max_physical_voices: 4,
        max_logical_voices: 8,
        reserved_ui_physical_voices: 1,
        ..AudioEngineConfig::default()
    };
    let mut engine = OfflineAudioEngine::new(cfg, 48_000);
    let gameplay = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    let ui = AudioGroupId::application(AudioGroupKind::SystemUi, 1);
    engine.control.register_group(gameplay).unwrap();
    engine.control.register_group(ui).unwrap();

    let clip = engine.control.publish_resource(dc_mono(9600, 0.2)).unwrap(); // 200 ms

    // Spawn 5 gameplay voices (same priority 10, volumes 0.5). Only 3 may be physical; 2 virtualized!
    for _ in 0..5 {
        engine
            .control
            .play_clip(PlayRequest {
                resource: clip,
                group: gameplay,
                bus: AudioBusId::SFX,
                params: VoiceParams {
                    volume: 0.5,
                    pitch: 1.0,
                    pan: 0.0,
                },
                spatial: SpatialSourceState::default(),
                looping: false,
                priority: 10,
            })
            .unwrap();
    }

    let mut buf = vec![0.0_f32; 256 * 2];
    engine.render_frames(&mut buf);
    assert_eq!(engine.control.active_physical_voices(), 3);
    assert_eq!(engine.control.active_virtual_voices(), 2);

    // Spawn a SystemUi voice -> MUST immediately acquire the 4th (reserved) physical slot!
    engine
        .control
        .play_clip(PlayRequest {
            resource: clip,
            group: ui,
            bus: AudioBusId::UI,
            params: VoiceParams::default(),
            spatial: SpatialSourceState::default(),
            looping: false,
            priority: 10,
        })
        .unwrap();
    engine.render_frames(&mut buf);
    assert_eq!(engine.control.active_physical_voices(), 4);
    assert_eq!(engine.control.active_virtual_voices(), 2);

    // Advance 250 ms: ALL 6 voices (including the 2 virtualized ones!) must advance cursors and complete!
    let mut long_buf = vec![0.0_f32; 12_000 * 2];
    engine.render_frames(&mut long_buf);
    let mut events = Vec::new();
    engine.poll_feedback(&mut events);
    assert_eq!(engine.control.active_physical_voices(), 0);
    assert_eq!(engine.control.active_virtual_voices(), 0);
    assert_eq!(engine.control.stats().total_voices_finished, 6);
}
