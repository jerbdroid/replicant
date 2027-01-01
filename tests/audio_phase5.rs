//! Phase 5 ECS integration tests: `SoundCueAsset` (`.rcue.ron`) dependency loading,
//! cooldowns, max polyphony, and `AudioSystem::apply_bus_graph_config`.

use std::sync::Arc;
use std::time::Duration;

use replicant::audio_core::{AudioBusId, SpatialSourceState};
use replicant::{
    App, AssetPlugin, AssetServer, AudioPlugin, AudioSystem, BusGraphConfig, DspEffectSpec,
    FileSystem, MemoryBackend, MinimalPlugins, PluginGroup, SoundCueAsset, StorageDomain,
    TaskPoolPlugin,
};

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
fn sound_cue_asset_loads_dependencies_and_enforces_cooldown_and_polyphony() {
    let wav_a = build_wav_16bit_mono(48_000, &vec![12_000_i16; 4800]); // 100 ms
    let wav_b = build_wav_16bit_mono(48_000, &vec![18_000_i16; 4800]);
    let cue_ron = r#"(
        clips: ["step_a.wav", "step_b.wav"],
        selection: RandomNoRepeat,
        volume_range: (0.8, 1.0),
        pitch_range: (0.95, 1.05),
        bus: AudioBusId(2),
        cooldown_secs: 0.05,
        max_polyphony: 1,
    )"#;

    let mem = Arc::new(
        MemoryBackend::new_read_only()
            .with_file("audio/step_a.wav", wav_a)
            .unwrap()
            .with_file("audio/step_b.wav", wav_b)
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

    let cue_handle = app
        .world_mut()
        .resource_mut::<AssetServer>()
        .unwrap()
        .load_str::<SoundCueAsset>("audio/footstep.rcue.ron")
        .unwrap();

    let mut built = app.build().unwrap();
    built.run_startup().unwrap();
    for _ in 0..4 {
        built.update_with_delta(Duration::from_millis(16)).unwrap();
    }

    let cue = built
        .world()
        .resource::<AssetServer>()
        .unwrap()
        .get(cue_handle.id())
        .expect("SoundCueAsset and its clip dependencies should be loaded");
    assert_eq!(cue.clips.len(), 2);

    // First trigger succeeds.
    let first = {
        let mut audio = built.world_mut().remove_resource::<AudioSystem>().unwrap();
        let res = {
            let server = built.world().resource::<AssetServer>().unwrap();
            let group = audio.ui_group();
            audio
                .play_cue_handle(server, &cue_handle, group, SpatialSourceState::default(), 10)
                .unwrap()
        };
        built.world_mut().insert_resource(audio);
        res
    };
    assert!(first.is_some());

    // Immediate second trigger suppressed by cooldown (0.05 s) & max_polyphony (1)!
    let second = {
        let mut audio = built.world_mut().remove_resource::<AudioSystem>().unwrap();
        let res = {
            let server = built.world().resource::<AssetServer>().unwrap();
            let group = audio.ui_group();
            audio
                .play_cue_handle(server, &cue_handle, group, SpatialSourceState::default(), 10)
                .unwrap()
        };
        built.world_mut().insert_resource(audio);
        res
    };
    assert!(second.is_none());

    // Advance 160 ms so voice finishes and cooldown expires -> third trigger succeeds!
    for _ in 0..10 {
        built.update_with_delta(Duration::from_millis(16)).unwrap();
    }
    let third = {
        let mut audio = built.world_mut().remove_resource::<AudioSystem>().unwrap();
        let res = {
            let server = built.world().resource::<AssetServer>().unwrap();
            let group = audio.ui_group();
            audio
                .play_cue_handle(server, &cue_handle, group, SpatialSourceState::default(), 10)
                .unwrap()
        };
        built.world_mut().insert_resource(audio);
        res
    };
    assert!(third.is_some());

    // Verify AudioSystem::apply_bus_graph_config works cleanly.
    let mut graph = BusGraphConfig::default_tree();
    graph.use_lookahead_limiter = true;
    for node in &mut graph.buses {
        if node.id == AudioBusId::SFX {
            node.effects.push(DspEffectSpec::Reverb {
                room_size: 0.5,
                damping: 0.5,
                wet: 0.3,
                dry: 1.0,
            });
        }
    }
    built
        .world_mut()
        .resource_mut::<AudioSystem>()
        .unwrap()
        .apply_bus_graph_config(&graph)
        .unwrap();
    built.update_with_delta(Duration::from_millis(16)).unwrap();

    built.shutdown().unwrap();
}

#[test]
fn audio_source_entity_plays_sound_cue_on_spawn_and_loops() {
    let wav_a = build_wav_16bit_mono(48_000, &vec![12_000_i16; 2400]); // 50 ms
    let cue_ron = r#"(
        clips: ["step_a.wav"],
        selection: RandomNoRepeat,
        volume_range: (0.8, 1.0),
        pitch_range: (1.0, 1.0),
        bus: AudioBusId(2),
        cooldown_secs: 0.0,
        max_polyphony: 0,
    )"#;

    let mem = Arc::new(
        MemoryBackend::new_read_only()
            .with_file("audio/step_a.wav", wav_a)
            .unwrap()
            .with_file("audio/footstep.rcue.ron", cue_ron.as_bytes().to_vec())
            .unwrap(),
    );

    let mut app = App::new();
    app.add_plugins(
        MinimalPlugins
            .set(TaskPoolPlugin::with_threads(Some(1)))
            .set(AssetPlugin::inline())
            .add(replicant::AudioPlugin::offline(48_000)),
    );
    app.world()
        .resource::<FileSystem>()
        .unwrap()
        .mount(StorageDomain::Assets, 0, mem);

    let entity = replicant::spawn_spatial(app.world_mut(), replicant::Transform::IDENTITY);
    app.world_mut()
        .add_component(
            entity,
            replicant::AudioSource::new("audio/footstep.rcue.ron")
                .with_play_on_spawn(true)
                .with_looping(true),
        )
        .unwrap();

    let mut built = app.build().unwrap();
    built.run_startup().unwrap();
    let mut started_any = false;
    for _ in 0..8 {
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        let audio = built.world().resource::<AudioSystem>().unwrap();
        if audio.stats().total_requests_submitted > 0 {
            started_any = true;
            break;
        }
    }
    assert!(
        started_any,
        "AudioSource with .rcue.ron path and play_on_spawn should start playing"
    );

    let submitted_before_stop = built
        .world()
        .resource::<AudioSystem>()
        .unwrap()
        .stats()
        .total_requests_submitted;
    built
        .world_mut()
        .resource_mut::<AudioSystem>()
        .unwrap()
        .stop_all_gameplay();
    for _ in 0..8 {
        built.update_with_delta(Duration::from_millis(20)).unwrap();
    }
    let submitted_after_stop = built
        .world()
        .resource::<AudioSystem>()
        .unwrap()
        .stats()
        .total_requests_submitted;
    assert_eq!(
        submitted_after_stop, submitted_before_stop,
        "looping SoundCue should not restart after stop_all_gameplay()"
    );

    built.shutdown().unwrap();
}
