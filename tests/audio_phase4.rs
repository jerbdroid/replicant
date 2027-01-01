//! Phase 4 ECS integration test: `AudioStreamAsset` + `AudioSource::with_streaming(true)`
//! playing end-to-end through `AssetServer` and `AudioPlugin::offline`.

use std::sync::Arc;
use std::time::Duration;

use replicant::{
    App, AssetPlugin, AudioPlugin, AudioSource, AudioSystem, FileSystem, MemoryBackend,
    MinimalPlugins, PluginGroup, StorageDomain, TaskPoolPlugin, Transform, spawn_spatial,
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
fn audio_stream_asset_and_streaming_audio_source_play_offline_end_to_end() {
    let wav = build_wav_16bit_mono(48_000, &vec![16_384_i16; 12_000]); // 250 ms
    let mem = Arc::new(
        MemoryBackend::new_read_only()
            .with_file("audio/music.wav", wav)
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

    let e = spawn_spatial(app.world_mut(), Transform::IDENTITY);
    app.world_mut()
        .add_component(
            e,
            AudioSource::new("audio/music.wav")
                .with_streaming(true)
                .with_looping(false),
        )
        .unwrap();

    let mut built = app.build().unwrap();
    built.run_startup().unwrap();
    for _ in 0..3 {
        built.update_with_delta(Duration::from_millis(16)).unwrap();
    }

    assert_eq!(
        built
            .world()
            .resource::<AudioSystem>()
            .unwrap()
            .open_stream_count(),
        1
    );

    let mut pcm = vec![0.0_f32; 512 * 2];
    {
        let audio = built.world_mut().resource_mut::<AudioSystem>().unwrap();
        audio.pump_streams();
        assert!(audio.render_offline_frames(&mut pcm));
    }
    let peak = pcm.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
    assert!(peak > 0.3, "streaming AudioSource should render audible PCM, peak={peak}");

    built.shutdown().unwrap();
}
