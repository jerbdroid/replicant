//! Dedicated integration test binary verifying ZERO heap allocations and ZERO deallocations
//! inside `RtProtocolCore::step_protocol` across all Phase 1A scenarios.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use replicant_audio::{
    AudioBusId, AudioControl, AudioEngineConfig, AudioGroupId, AudioGroupKind, BusParams,
    ListenerState, PcmBuffer, PlayRequest, VoiceParams,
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
    assert_eq!(
        allocs, 0,
        "RT callback '{label}' performed {allocs} heap allocations"
    );
    assert_eq!(
        deallocs, 0,
        "RT callback '{label}' performed {deallocs} heap deallocations"
    );
}

#[test]
fn rt_step_protocol_performs_zero_allocations_across_all_scenarios() {
    let cfg = AudioEngineConfig {
        max_logical_voices: 32,
        max_physical_voices: 32,
        critical_feedback_capacity: 8, // forces fallback bitset on simultaneous completion
        ..AudioEngineConfig::default()
    };
    let (mut ctrl, mut rt) = AudioControl::new_pair(cfg);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    ctrl.register_group(group).unwrap();
    let pcm = PcmBuffer::new(vec![0.5_f32; 256 * 2].into_boxed_slice(), 2, 48_000).unwrap();
    let res = ctrl.publish_resource(pcm).unwrap();

    // 1. First callback invocation (cold state)
    assert_zero_allocs("first_callback", || {
        rt.step_protocol(128, 48_000, 48_000);
    });

    // 2. Max voice activation + coalesced state updates + bus graph swap
    ctrl.set_master_volume(0.8).unwrap();
    ctrl.set_listener(ListenerState::default());
    ctrl.set_bus_params(
        AudioBusId::SFX,
        BusParams {
            gain: 0.75,
            muted: false,
            paused: false,
        },
    )
    .unwrap();
    ctrl.swap_bus_graph(1);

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
        assert_zero_allocs("voice_activation_and_state", || {
            rt.step_protocol(0, 48_000, 48_000);
        });
        ctrl.poll_feedback(&mut events);
        events.clear();
    }
    assert_eq!(rt.active_voice_count(), 32);

    // 3. Simultaneous completion of all 32 voices (overflows feedback ring -> fallback bitset)
    assert_zero_allocs("simultaneous_completion_fallback_bitset", || {
        rt.step_protocol(512, 48_000, 48_000);
    });
    ctrl.poll_feedback(&mut events);
    events.clear();

    // 4. Group stop + graph swap + shutdown
    let _ = ctrl.play_clip(PlayRequest {
        resource: res,
        group,
        bus: AudioBusId::SFX,
        params: VoiceParams::default(),
        spatial: Default::default(),
        looping: true,
        priority: 10,
    });
    assert_zero_allocs("play_looping", || {
        rt.step_protocol(64, 48_000, 48_000);
    });

    ctrl.stop_group(group);
    ctrl.swap_bus_graph(2);
    ctrl.begin_shutdown(20);
    assert_zero_allocs("group_stop_graph_swap_shutdown", || {
        rt.step_protocol(64, 48_000, 48_000);
    });
}
