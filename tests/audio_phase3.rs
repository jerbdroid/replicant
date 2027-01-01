//! Phase 3 ECS integration tests: AudioListener, AudioWorldSettings, spatial AudioSource
//! offline PCM rendering, `.rscene.ron` serialization, `audio.debug_draw` gizmos, and
//! `ScriptWorld::play_sound_at`.

use std::sync::Arc;
use std::time::Duration;

use replicant::cerberus::ecs::World;
use replicant::console::execute_command_line;
use replicant::script_sdk::{ScriptApp, ScriptWorld};
use replicant::{
    App, AssetPlugin, AudioListener, AudioPlugin, AudioSource, AudioSystem, AudioWorldSettings,
    ConsolePlugin, DebugDraw, DebugDrawPlugin, FileSystem, MemoryBackend, MinimalPlugins,
    PluginGroup, SceneTypeRegistry, ScriptData, ScriptPlugin, Spatial3dSettings, SpatialMode,
    StorageDomain, TaskPoolPlugin, Transform, Vec3, save_world_to_ron, spawn_scene_from_ron,
    spawn_spatial,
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
fn spatial_audio_source_and_listener_render_attenuated_panned_pcm() {
    let wav = build_wav_16bit_mono(48_000, &vec![16_384_i16; 9600]);
    let mem = Arc::new(
        MemoryBackend::new_read_only()
            .with_file("audio/hum.wav", wav)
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
    app.insert_resource(AudioWorldSettings::default());

    // Listener at origin facing -Z (+X right).
    let listener = spawn_spatial(app.world_mut(), Transform::IDENTITY);
    app.world_mut()
        .add_component(listener, AudioListener::new_3d())
        .unwrap();

    // Spatial 3D emitter at (+4, 0, 0) -> hard right!
    let emitter = spawn_spatial(app.world_mut(), Transform::from_xyz(4.0, 0.0, 0.0));
    app.world_mut()
        .add_component(
            emitter,
            AudioSource::new("audio/hum.wav")
                .with_looping(true)
                .with_spatial(SpatialMode::Spatial3d(Spatial3dSettings {
                    ref_distance: 1.0,
                    max_distance: 20.0,
                    ..Spatial3dSettings::default()
                })),
        )
        .unwrap();

    let mut built = app.build().unwrap();
    built.run_startup().unwrap();
    for _ in 0..3 {
        built.update_with_delta(Duration::from_millis(16)).unwrap();
    }

    let mut pcm = vec![0.0_f32; 512 * 2];
    assert!(
        built
            .world_mut()
            .resource_mut::<AudioSystem>()
            .unwrap()
            .render_offline_frames(&mut pcm)
    );
    let l = pcm[pcm.len() - 2].abs();
    let r = pcm[pcm.len() - 1].abs();
    assert!(r > l * 5.0 && r > 0.05, "expected right-panned 3D audio: L={l}, R={r}");

    built.shutdown().unwrap();
}

#[test]
fn audio_listener_and_spatial_source_round_trip_in_rscene_ron() {
    let mut app = App::new();
    app.add_plugins(
        MinimalPlugins
            .set(TaskPoolPlugin::with_threads(Some(1)))
            .set(AssetPlugin::inline())
            .add(AudioPlugin::headless()),
    );
    let mut built = app.build().unwrap();

    let e_l = spawn_spatial(built.world_mut(), Transform::IDENTITY);
    built
        .world_mut()
        .add_component(e_l, AudioListener::new_2d())
        .unwrap();

    let e_s = spawn_spatial(built.world_mut(), Transform::from_xyz(3.0, 0.0, 0.0));
    built
        .world_mut()
        .add_component(
            e_s,
            AudioSource::new("audio/engine.ogg")
                .with_spatial(SpatialMode::Spatial3d(Spatial3dSettings {
                    ref_distance: 2.0,
                    max_distance: 40.0,
                    doppler_enabled: true,
                    ..Spatial3dSettings::default()
                })),
        )
        .unwrap();

    let reg = built
        .world()
        .resource::<SceneTypeRegistry>()
        .unwrap()
        .clone();
    let ron = save_world_to_ron(built.world(), &reg, &Default::default()).unwrap();
    assert!(ron.contains("replicant::AudioListener"));
    assert!(ron.contains("replicant::AudioSource"));

    let mut dst = World::new();
    let spawned = spawn_scene_from_ron(&mut dst, &reg, &ron, &Default::default()).unwrap();
    assert_eq!(spawned.entity_map.len(), 2);

    built.shutdown().unwrap();
}

#[test]
fn audio_debug_draw_cvar_draws_spatial_gizmos() {
    let mut app = App::new();
    app.add_plugins(
        MinimalPlugins
            .set(TaskPoolPlugin::with_threads(Some(1)))
            .set(AssetPlugin::inline())
            .add(ConsolePlugin {
                install_logger: false,
                ..ConsolePlugin::default()
            })
            .add(DebugDrawPlugin::default())
            .add(AudioPlugin::headless()),
    );

    let emitter = spawn_spatial(app.world_mut(), Transform::from_xyz(1.0, 2.0, 3.0));
    app.world_mut()
        .add_component(
            emitter,
            AudioSource::new("audio/test.wav")
                .with_play_on_spawn(false)
                .with_spatial(SpatialMode::Spatial3d(Spatial3dSettings::default())),
        )
        .unwrap();
    let listener = spawn_spatial(app.world_mut(), Transform::IDENTITY);
    app.world_mut()
        .add_component(listener, AudioListener::new_3d())
        .unwrap();

    let mut built = app.build().unwrap();
    built.run_startup().unwrap();
    execute_command_line(built.world_mut(), "audio.debug_draw true");
    built.update_with_delta(Duration::from_millis(16)).unwrap();

    assert!(
        built
            .world()
            .resource::<AudioSystem>()
            .unwrap()
            .debug_draw_enabled
    );
    assert!(built.world().contains_resource::<DebugDraw>());
    replicant::plugins::audio_debug_draw_system(built.world_mut());
    assert!(built.world().resource::<DebugDraw>().unwrap().segment_count() > 0);
    built.shutdown().unwrap();
}

#[test]
fn audio_debug_draw_2d_projects_to_screen_space_for_spatial_and_non_spatial() {
    use replicant::audio_core::Spatial2dSettings;
    use replicant::scene::Camera2d;

    let mut app = App::new();
    app.add_plugins(
        MinimalPlugins
            .set(TaskPoolPlugin::with_threads(Some(1)))
            .set(AssetPlugin::inline())
            .add(ConsolePlugin {
                install_logger: false,
                ..ConsolePlugin::default()
            })
            .add(DebugDrawPlugin::default())
            .add(AudioPlugin::headless()),
    );

    let cam = spawn_spatial(app.world_mut(), Transform::IDENTITY);
    app.world_mut().add_component(cam, Camera2d::default()).unwrap();

    let non_spatial = spawn_spatial(app.world_mut(), Transform::from_xyz(0.0, 0.0, 0.0));
    app.world_mut()
        .add_component(
            non_spatial,
            AudioSource::new("audio/ui.wav").with_play_on_spawn(false),
        )
        .unwrap();

    let spatial = spawn_spatial(app.world_mut(), Transform::from_xyz(2.0, 1.0, 0.0));
    app.world_mut()
        .add_component(
            spatial,
            AudioSource::new("audio/sfx.wav")
                .with_play_on_spawn(false)
                .with_spatial(SpatialMode::Spatial2d(Spatial2dSettings::default())),
        )
        .unwrap();

    let listener = spawn_spatial(app.world_mut(), Transform::IDENTITY);
    app.world_mut()
        .add_component(listener, AudioListener::new_2d())
        .unwrap();

    let mut built = app.build().unwrap();
    built.run_startup().unwrap();
    execute_command_line(built.world_mut(), "audio.debug_draw true");
    built.update_with_delta(Duration::from_millis(16)).unwrap();
    replicant::plugins::audio_debug_draw_system(built.world_mut());

    assert!(built.world().resource::<DebugDraw>().unwrap().segment_count() > 0);
    built.shutdown().unwrap();
}

#[test]
fn script_play_sound_at_spatializes_one_shot() {
    let wav = build_wav_16bit_mono(48_000, &vec![16_384_i16; 4800]);
    let mem = Arc::new(
        MemoryBackend::new_read_only()
            .with_file("audio/boom.wav", wav)
            .unwrap(),
    );
    let fired = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let f2 = Arc::clone(&fired);

    let mut app = App::new();
    app.add_plugins(
        MinimalPlugins
            .set(TaskPoolPlugin::with_threads(Some(1)))
            .set(AssetPlugin::inline())
            .add(AudioPlugin::headless())
            .add(ScriptPlugin::new().with_static_module(
                "spatial_script",
                move |script_app: &mut ScriptApp| {
                    let f2 = Arc::clone(&f2);
                    script_app.add_update_system(move |world: &mut ScriptWorld| {
                        if !f2.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            world.play_sound_at("audio/boom.wav", Vec3::new(5.0, 0.0, 0.0), 0.9);
                        }
                    });
                },
            )),
    );
    app.world()
        .resource::<FileSystem>()
        .unwrap()
        .mount(StorageDomain::Assets, 0, mem);

    let e = spawn_spatial(app.world_mut(), Transform::IDENTITY);
    app.world_mut()
        .add_component(e, ScriptData::default())
        .unwrap();

    let mut built = app.build().unwrap();
    built.run_startup().unwrap();
    for _ in 0..8 {
        built.update_with_delta(Duration::from_millis(16)).unwrap();
    }

    let stats = built.world().resource::<AudioSystem>().unwrap().stats();
    assert_eq!(stats.total_requests_submitted, 1);
    assert_eq!(stats.total_requests_resolved, 1);

    built.shutdown().unwrap();
}
