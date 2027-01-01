//! Phase 2 integration tests: AudioPlugin, AudioClipAsset loading & hot-reload versioning,
//! AudioSource `.rscene.ron` serialization, Play-In-Editor isolation, ScriptAudioCommand
//! bindings, and Console CVars / commands.

use std::sync::Arc;
use std::time::Duration;

use replicant::audio_core::AudioBusId;
use replicant::cerberus::ecs::World;
use replicant::console::execute_command_line;
use replicant::script_sdk::{
    ScriptApp, ScriptAudioBus, ScriptUnloadedAssetPolicy, ScriptVoiceId, ScriptWorld,
};
use replicant::{
    ActivePlaySession, App, AssetPlugin, AssetServer, AudioClipAsset, AudioPlugin, AudioSource,
    AudioSystem, AudioTimeDomain, ConsoleConfig, ConsolePlugin, FileSystem, MemoryBackend,
    MinimalPlugins, MountBackend, Name, PlaySessionId, PluginGroup, SceneTypeRegistry, ScriptData,
    ScriptPlugin, StorageDomain, TaskPoolPlugin, Transform, VfsPath, save_world_to_ron,
    spawn_scene_from_ron, spawn_spatial,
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
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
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
fn audio_plugin_loads_wav_asset_and_plays_via_audio_source_headlessly() {
    let wav_bytes = build_wav_16bit_mono(48_000, &vec![16_384_i16; 2400]); // 50 ms
    let mem = Arc::new(
        MemoryBackend::new_read_only()
            .with_file("audio/beep.wav", wav_bytes)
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

    let e = spawn_spatial(app.world_mut(), Transform::IDENTITY);
    app.world_mut()
        .add_component(e, AudioSource::new("audio/beep.wav"))
        .unwrap();

    let mut built = app.build().unwrap();
    built.run_startup().unwrap();

    // Tick enough frames (at 16 ms each) for asset load, voice start, and completion.
    for _ in 0..10 {
        built.update_with_delta(Duration::from_millis(16)).unwrap();
    }

    let stats = built.world().resource::<AudioSystem>().unwrap().stats();
    assert!(
        stats.total_requests_submitted >= 1,
        "AudioSource should have submitted play request"
    );
    assert!(
        stats.total_requests_resolved >= 1,
        "AudioSource voice should have resolved on RT mixer"
    );
    assert!(
        stats.total_voices_finished >= 1,
        "50 ms one-shot should have completed after 160 ms of headless ticks"
    );

    built.shutdown().unwrap();
}

#[test]
fn audio_source_serializes_and_deserializes_in_rscene_ron() {
    let mut app = App::new();
    app.add_plugins(
        MinimalPlugins
            .set(TaskPoolPlugin::with_threads(Some(1)))
            .set(AssetPlugin::inline())
            .add(AudioPlugin::headless()),
    );
    let mut built = app.build().unwrap();

    let e = spawn_spatial(built.world_mut(), Transform::from_xyz(1.0, 2.0, 3.0));
    built
        .world_mut()
        .add_component(e, Name::new("sfx_emitter"))
        .unwrap();
    built
        .world_mut()
        .add_component(
            e,
            AudioSource::new("audio/explosion.ogg")
                .with_bus(AudioBusId::SFX)
                .with_volume(0.75)
                .with_looping(true)
                .with_play_on_spawn(false)
                .with_time_domain(AudioTimeDomain::Unscaled),
        )
        .unwrap();

    let reg = built
        .world()
        .resource::<SceneTypeRegistry>()
        .unwrap()
        .clone();
    let ron = save_world_to_ron(built.world(), &reg, &Default::default()).unwrap();
    assert!(ron.contains("replicant::AudioSource"));
    assert!(ron.contains("audio/explosion.ogg"));

    // Spawn into a fresh world and verify component round-trip.
    let mut dst = World::new();
    let spawned = spawn_scene_from_ron(&mut dst, &reg, &ron, &Default::default()).unwrap();
    assert_eq!(spawned.entity_map.len(), 1);
    let (_, entity) = spawned.entity_map.iter().next().unwrap();
    let src = dst.get::<AudioSource>(entity).unwrap();
    assert_eq!(src.path, "audio/explosion.ogg");
    assert_eq!(src.bus, AudioBusId::SFX);
    assert!((src.volume - 0.75).abs() < 1e-6);
    assert!(src.looping);
    assert!(!src.play_on_spawn);
    assert_eq!(src.time_domain, AudioTimeDomain::Unscaled);

    built.shutdown().unwrap();
}

#[test]
fn play_in_editor_session_exit_stops_gameplay_voices_cleanly() {
    let wav_bytes = build_wav_16bit_mono(48_000, &vec![8_000_i16; 4800]);
    let mem = Arc::new(
        MemoryBackend::new_read_only()
            .with_file("audio/loop.wav", wav_bytes)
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
    app.insert_resource(ActivePlaySession(Some(PlaySessionId(1))));

    let e = spawn_spatial(app.world_mut(), Transform::IDENTITY);
    app.world_mut()
        .add_component(e, AudioSource::new("audio/loop.wav").with_looping(true))
        .unwrap();

    let mut built = app.build().unwrap();
    built.run_startup().unwrap();
    for _ in 0..4 {
        built.update_with_delta(Duration::from_millis(16)).unwrap();
    }

    let stats_before = built.world().resource::<AudioSystem>().unwrap().stats();
    assert_eq!(stats_before.total_requests_resolved, 1);
    assert_eq!(stats_before.total_voices_finished, 0);

    // Exit Play Mode (ActivePlaySession -> None): gameplay voices must stop!
    built
        .world_mut()
        .resource_mut::<ActivePlaySession>()
        .unwrap()
        .0 = None;
    // Remove entity as Play-In-Editor teardown would.
    let _ = built.world_mut().destroy(e);

    for _ in 0..4 {
        built.update_with_delta(Duration::from_millis(16)).unwrap();
    }

    let stats_after = built.world().resource::<AudioSystem>().unwrap().stats();
    assert_eq!(
        stats_after.total_voices_finished, 1,
        "exiting Play Mode must terminate active gameplay voices"
    );

    built.shutdown().unwrap();
}

#[test]
fn audio_hot_reload_publishes_new_version_while_existing_voice_finishes() {
    let wav_v1 = build_wav_16bit_mono(48_000, &vec![10_000_i16; 4800]);
    let wav_v2 = build_wav_16bit_mono(48_000, &vec![20_000_i16; 4800]);
    let mem = Arc::new(MemoryBackend::new());
    mem.insert_file(VfsPath::new("audio/sfx.wav").unwrap(), wav_v1);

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
        .mount(StorageDomain::Assets, 0, Arc::clone(&mem) as Arc<dyn MountBackend>);

    let handle = app
        .world_mut()
        .resource_mut::<AssetServer>()
        .unwrap()
        .load_str::<AudioClipAsset>("audio/sfx.wav")
        .unwrap();

    let mut built = app.build().unwrap();
    built.run_startup().unwrap();
    for _ in 0..3 {
        built.update_with_delta(Duration::from_millis(16)).unwrap();
    }

    assert_eq!(
        built
            .world()
            .resource::<AssetServer>()
            .unwrap()
            .get(handle.id())
            .unwrap()
            .generation,
        1
    );

    // Publish v1 and start a looping voice on v1.
    let v1_handle = {
        let mut audio = built.world_mut().remove_resource::<AudioSystem>().unwrap();
        let h = {
            let server = built.world().resource::<AssetServer>().unwrap();
            let h = audio.ensure_asset_published(server, handle.id()).unwrap();
            let group = audio.ui_group();
            let _ = audio
                .play_clip_handle(
                    server,
                    &handle,
                    group,
                    AudioBusId::UI,
                    Default::default(),
                    true,
                    10,
                )
                .unwrap();
            h
        };
        built.world_mut().insert_resource(audio);
        h
    };
    built.update_with_delta(Duration::from_millis(16)).unwrap();

    // Hot-reload file with v2 bytes.
    mem.insert_file(VfsPath::new("audio/sfx.wav").unwrap(), wav_v2);
    built
        .world()
        .resource::<AssetServer>()
        .unwrap()
        .reload(handle.id());
    for _ in 0..3 {
        built.update_with_delta(Duration::from_millis(16)).unwrap();
    }

    assert_eq!(
        built
            .world()
            .resource::<AssetServer>()
            .unwrap()
            .get(handle.id())
            .unwrap()
            .generation,
        2
    );

    // New publication must allocate a distinct AudioResourceHandle while old voice still plays!
    let v2_handle = {
        let mut audio = built.world_mut().remove_resource::<AudioSystem>().unwrap();
        let h = {
            let server = built.world().resource::<AssetServer>().unwrap();
            audio.ensure_asset_published(server, handle.id()).unwrap()
        };
        built.world_mut().insert_resource(audio);
        h
    };
    assert_ne!(v1_handle, v2_handle);

    built.shutdown().unwrap();
}

#[test]
fn script_audio_commands_play_control_and_stop_via_script_voice_id() {
    let wav_bytes = build_wav_16bit_mono(48_000, &vec![12_000_i16; 9600]);
    let mem = Arc::new(
        MemoryBackend::new_read_only()
            .with_file("audio/jump.wav", wav_bytes)
            .unwrap(),
    );

    let tick_counter = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let voice_holder = Arc::new(std::sync::Mutex::new(ScriptVoiceId::INVALID));
    let tc = Arc::clone(&tick_counter);
    let vh = Arc::clone(&voice_holder);

    let mut app = App::new();
    app.add_plugins(
        MinimalPlugins
            .set(TaskPoolPlugin::with_threads(Some(1)))
            .set(AssetPlugin::inline())
            .add(AudioPlugin::headless())
            .add(ScriptPlugin::new().with_static_module(
                "audio_test_script",
                move |script_app: &mut ScriptApp| {
                    let tc = Arc::clone(&tc);
                    let vh = Arc::clone(&vh);
                    script_app.add_update_system(move |world: &mut ScriptWorld| {
                        let t = tc.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if t == 0 {
                            let v = world.play_sound_ex(
                                "audio/jump.wav",
                                ScriptAudioBus::Sfx,
                                0.8,
                                1.0,
                                0.0,
                                true,
                                ScriptUnloadedAssetPolicy::QueueUntilLoaded { max_wait_secs: 1.0 },
                            );
                            *vh.lock().unwrap() = v;
                        } else if t == 4 {
                            let v = *vh.lock().unwrap();
                            world.set_sound_volume(v, 0.25);
                        } else if t == 6 {
                            let v = *vh.lock().unwrap();
                            world.stop_sound(v);
                        }
                    });
                },
            )),
    );
    app.world()
        .resource::<FileSystem>()
        .unwrap()
        .mount(StorageDomain::Assets, 0, mem);

    // Spawn a dummy simulating entity with ScriptData so ScriptPlugin steps the module.
    let e = spawn_spatial(app.world_mut(), Transform::IDENTITY);
    app.world_mut()
        .add_component(e, ScriptData::default())
        .unwrap();

    let mut built = app.build().unwrap();
    built.run_startup().unwrap();
    for _ in 0..12 {
        built.update_with_delta(Duration::from_millis(16)).unwrap();
    }

    let stats = built.world().resource::<AudioSystem>().unwrap().stats();
    assert_eq!(stats.total_requests_submitted, 1);
    assert_eq!(stats.total_requests_resolved, 1);
    assert_eq!(stats.total_voices_finished, 1);

    built.shutdown().unwrap();
}

#[test]
fn audio_cvars_and_console_commands_work_end_to_end() {
    let mut app = App::new();
    app.add_plugins(
        MinimalPlugins
            .set(TaskPoolPlugin::with_threads(Some(1)))
            .set(AssetPlugin::inline())
            .add(ConsolePlugin {
                install_logger: false,
                ..ConsolePlugin::default()
            })
            .add(AudioPlugin::headless()),
    );
    let _ = ConsoleConfig::default();

    let mut built = app.build().unwrap();
    built.run_startup().unwrap();

    // Update CVars via console command line.
    execute_command_line(built.world_mut(), "audio.master_volume 0.4");
    execute_command_line(built.world_mut(), "audio.mute true");
    {
        let audio = built.world().resource::<AudioSystem>().unwrap();
        assert!((audio.master_volume() - 0.4).abs() < 1e-5);
        assert!(audio.is_muted());
    }

    // Run audio.stats and audio.stop_all commands without error.
    execute_command_line(built.world_mut(), "audio.stats");
    execute_command_line(built.world_mut(), "audio.stop_all");

    built.shutdown().unwrap();
}
