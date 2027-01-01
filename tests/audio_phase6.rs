//! Phase 6 tests: `SvgAnimEventQueue` -> audio cue/clip bridge and isolated `EditorPreview`
//! auditioning vs. Play-In-Editor gameplay mute/stop.

use std::sync::Arc;
use std::time::Duration;

use replicant::scene::scene_2d::svg_anim::DispatchedSvgAnimEvent;
use replicant::{
    App, AssetPlugin, AssetServer, AudioAnimEventMap, AudioClipAsset, AudioPlugin, AudioSource,
    AudioSystem, FileSystem, MemoryBackend, MinimalPlugins, PluginGroup, SoundCueAsset,
    StorageDomain, SvgAnimEventQueue, TaskPoolPlugin, Transform, spawn_spatial,
};
use replicant_svg_anim::{ClipId, FiredAnimEvent};

fn build_wav_16bit_mono(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 4 + (8 + 16) + (8 + data_bytes);
    let mut out = Vec::with_capacity((riff_size + 8) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

#[test]
fn svg_anim_event_bridge_triggers_sound_cue_and_clip() {
    let wav = build_wav_16bit_mono(48_000, &vec![12_000_i16; 2400]);
    let cue_ron = r#"(
        clips: ["step.wav"],
        selection: RoundRobin,
        volume_range: (1.0, 1.0),
        pitch_range: (1.0, 1.0),
        bus: AudioBusId(2),
        cooldown_secs: 0.0,
        max_polyphony: 0,
    )"#;

    let mem = Arc::new(
        MemoryBackend::new_read_only()
            .with_file("audio/step.wav", wav)
            .unwrap()
            .with_file("audio/footstep.rcue.ron", cue_ron.as_bytes().to_vec())
            .unwrap(),
    );

    let mut app = App::new();
    app.add_plugins(
        MinimalPlugins
            .set(TaskPoolPlugin::with_threads(Some(1)))
            .set(AssetPlugin::inline())
            .add(AudioPlugin::headless()),
    );
    app.world()
        .resource::<FileSystem>()
        .unwrap()
        .mount(StorageDomain::Assets, 0, mem);
    app.init_resource::<SvgAnimEventQueue>();

    // Preload cue so it is immediately resident when animation event fires.
    let _cue_h = app
        .world_mut()
        .resource_mut::<AssetServer>()
        .unwrap()
        .load_str::<SoundCueAsset>("audio/footstep.rcue.ron")
        .unwrap();

    let mut anim_map = AudioAnimEventMap::new();
    anim_map.bind("footstep", "audio/footstep.rcue.ron");
    app.insert_resource(anim_map);

    let actor = spawn_spatial(app.world_mut(), Transform::IDENTITY);

    let mut built = app.build().unwrap();
    built.run_startup().unwrap();
    for _ in 0..3 {
        built.update_with_delta(Duration::from_millis(16)).unwrap();
    }

    // Push a semantic "footstep" animation event into SvgAnimEventQueue.
    built
        .world_mut()
        .resource_mut::<SvgAnimEventQueue>()
        .unwrap()
        .events
        .push(DispatchedSvgAnimEvent {
            entity: actor,
            event: FiredAnimEvent {
                clip: ClipId(1),
                time: 0.1,
                name: "footstep".to_string(),
                kind: Default::default(),
                payload: None,
                layer_index: 0,
            },
        });

    built.update_with_delta(Duration::from_millis(16)).unwrap();
    built
        .world_mut()
        .resource_mut::<SvgAnimEventQueue>()
        .unwrap()
        .clear();
    built.update_with_delta(Duration::from_millis(16)).unwrap();

    let stats = built.world().resource::<AudioSystem>().unwrap().stats();
    assert_eq!(stats.total_requests_submitted, 1);
    assert_eq!(stats.total_requests_resolved, 1);

    built.shutdown().unwrap();
}

#[test]
fn editor_preview_is_isolated_from_gameplay_mute_and_stop_all() {
    let wav = build_wav_16bit_mono(48_000, &vec![16_384_i16; 9600]);
    let mem = Arc::new(
        MemoryBackend::new_read_only()
            .with_file("audio/preview.wav", wav.clone())
            .unwrap()
            .with_file("audio/game.wav", wav)
            .unwrap(),
    );

    let mut app = App::new();
    app.add_plugins(
        MinimalPlugins
            .set(TaskPoolPlugin::with_threads(Some(1)))
            .set(AssetPlugin::inline())
            .add(AudioPlugin::offline(48_000)),
    );
    app.world()
        .resource::<FileSystem>()
        .unwrap()
        .mount(StorageDomain::Assets, 0, mem);

    let _h_prev = app
        .world_mut()
        .resource_mut::<AssetServer>()
        .unwrap()
        .load_str::<AudioClipAsset>("audio/preview.wav")
        .unwrap();

    let e = spawn_spatial(app.world_mut(), Transform::IDENTITY);
    app.world_mut()
        .add_component(e, AudioSource::new("audio/game.wav").with_looping(true))
        .unwrap();

    let mut built = app.build().unwrap();
    built.run_startup().unwrap();
    for _ in 0..3 {
        built.update_with_delta(Duration::from_millis(16)).unwrap();
    }

    // Mute gameplay and stop all gameplay voices, then audition preview clip!
    {
        let mut audio = built.world_mut().remove_resource::<AudioSystem>().unwrap();
        audio.set_gameplay_muted(true);
        audio.stop_all_gameplay();
        let server = built.world().resource::<AssetServer>().unwrap();
        audio
            .play_editor_preview(server, "audio/preview.wav")
            .unwrap();
        built.world_mut().insert_resource(audio);
    }

    // Preview voice MUST remain audible even while gameplay is muted and stopped!
    let mut pcm = vec![0.0_f32; 512 * 2];
    {
        let audio = built.world_mut().resource_mut::<AudioSystem>().unwrap();
        assert!(audio.render_offline_frames(&mut pcm));
    }
    let peak = pcm.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
    assert!(
        peak > 0.2,
        "EditorPreview must stay audible while gameplay is muted, peak={peak}"
    );

    built.shutdown().unwrap();
}
