//! Dedicated integration test binary verifying ZERO heap allocations and ZERO deallocations
//! during `RealTimeMixer::render_stereo_f32` and `OutputFormatAdapter` across all Phase 1B paths.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use replicant_audio::{
    AudioBusId, AudioControl, AudioEngineConfig, AudioGroupId, AudioGroupKind, BusParams,
    ListenerState, OutputFormatAdapter, PcmBuffer, PlayRequest, VoiceParams,
};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if TRACKING.load(Ordering::Relaxed) {
            DEALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn assert_zero_allocs(label: &str, f: impl FnOnce()) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    DEALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    f();
    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let deallocs = DEALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(allocs, 0, "RT mixer '{label}' performed {allocs} allocs");
    assert_eq!(deallocs, 0, "RT mixer '{label}' performed {deallocs} deallocs");
}

#[test]
fn real_time_mixer_and_output_adapter_perform_zero_allocations() {
    let cfg = AudioEngineConfig {
        max_logical_voices: 32,
        max_physical_voices: 32,
        critical_feedback_capacity: 8,
        ..AudioEngineConfig::default()
    };
    let (mut ctrl, mut mixer) = AudioControl::new_mixer_pair(cfg, 48_000, 44_100);
    let mut adapter = OutputFormatAdapter::new();
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    ctrl.register_group(group).unwrap();
    let pcm = PcmBuffer::new(vec![0.4_f32; 256 * 2].into_boxed_slice(), 2, 48_000).unwrap();
    let res = ctrl.publish_resource(pcm).unwrap();

    // Preallocated output buffers (simulating CPAL callback slices).
    let mut out_f32 = vec![0.0_f32; 137 * 2];
    let mut out_i16 = vec![0_i16; 128 * 2];
    let mut out_u16_51 = vec![0_u16; 64 * 6];

    // 1. Cold first callback
    assert_zero_allocs("first_callback_f32", || {
        adapter.render_into_f32(&mut out_f32, 2, |stereo| {
            mixer.render_stereo_f32(stereo, 48_000);
        });
    });

    // 2. Max voice activation + coalesced state + resampling (48k -> 44.1k) + i16/u16 adapters
    ctrl.set_master_volume(0.9).unwrap();
    ctrl.set_listener(ListenerState::default());
    ctrl.set_bus_params(
        AudioBusId::SFX,
        BusParams {
            gain: 0.8,
            muted: false,
            paused: false,
        },
    )
    .unwrap();

    let mut events = Vec::new();
    for _ in 0..32 {
        let _ = ctrl.play_clip(PlayRequest {
            resource: res,
            group,
            bus: AudioBusId::SFX,
            params: VoiceParams::default(),
            spatial: Default::default(),
            looping: false,
            priority: 10,
        });
        assert_zero_allocs("activate_and_render_i16_resampled", || {
            adapter.render_into_i16(&mut out_i16, 2, |stereo| {
                mixer.render_stereo_f32(stereo, 44_100);
            });
        });
        ctrl.poll_feedback(&mut events);
        events.clear();
    }

    // 3. 5.1 u16 conversion + simultaneous completion
    assert_zero_allocs("render_u16_5_1_and_complete", || {
        for _ in 0..8 {
            adapter.render_into_u16(&mut out_u16_51, 6, |stereo| {
                mixer.render_stereo_f32(stereo, 48_000);
            });
        }
    });
    ctrl.poll_feedback(&mut events);
    events.clear();

    // 4. Shutdown fade
    let _ = ctrl.play_clip(PlayRequest {
        resource: res,
        group,
        bus: AudioBusId::SFX,
        params: VoiceParams::default(),
        spatial: Default::default(),
        looping: true,
        priority: 10,
    });
    assert_zero_allocs("play_before_shutdown", || {
        mixer.render_stereo_f32(&mut out_f32, 48_000);
    });
    ctrl.begin_shutdown(5);
    assert_zero_allocs("shutdown_fade", || {
        for _ in 0..4 {
            mixer.render_stereo_f32(&mut out_f32, 48_000);
        }
    });
}
