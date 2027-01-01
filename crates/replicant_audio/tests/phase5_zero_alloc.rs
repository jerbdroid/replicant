//! Dedicated integration test binary verifying ZERO heap allocations and ZERO deallocations
//! on the RT thread during full Phase 5 DSP processing (Biquad + Delay + Reverb + LookaheadLimiter)
//! AND live atomic `CompiledBusGraph` swaps.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use replicant_audio::{
    AudioBusId, AudioControl, AudioEngineConfig, AudioGroupId, AudioGroupKind, BiquadMode,
    BusGraphConfig, DspEffectSpec, PcmBuffer, PlayRequest, SpatialSourceState, VoiceParams,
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
    assert_eq!(allocs, 0, "RT '{label}' performed {allocs} allocs");
    assert_eq!(deallocs, 0, "RT '{label}' performed {deallocs} deallocs");
}

#[test]
fn dsp_chain_and_atomic_bus_graph_swap_perform_zero_rt_allocations() {
    let (mut ctrl, mut mixer) =
        AudioControl::new_mixer_pair(AudioEngineConfig::default(), 48_000, 48_000);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    ctrl.register_group(group).unwrap();

    let pcm = PcmBuffer::new(vec![0.5_f32; 512 * 2].into_boxed_slice(), 2, 48_000).unwrap();
    let res = ctrl.publish_resource(pcm).unwrap();

    let mut graph = BusGraphConfig::default_tree();
    graph.use_lookahead_limiter = true;
    for node in &mut graph.buses {
        if node.id == AudioBusId::SFX {
            node.effects.push(DspEffectSpec::Biquad {
                mode: BiquadMode::LowPass,
                cutoff_hz: 1200.0,
                q: 0.707,
            });
            node.effects.push(DspEffectSpec::Delay {
                delay_secs: 0.02,
                max_delay_secs: 0.1,
                feedback: 0.4,
                wet: 0.5,
                dry: 1.0,
            });
            node.effects.push(DspEffectSpec::Reverb {
                room_size: 0.6,
                damping: 0.5,
                wet: 0.4,
                dry: 1.0,
            });
        }
    }

    // Compile & stage on main thread (allocations happen here, NOT on RT thread).
    ctrl.apply_bus_graph_config(&graph).unwrap();
    ctrl.play_clip(PlayRequest {
        resource: res,
        group,
        bus: AudioBusId::SFX,
        params: VoiceParams::default(),
        spatial: SpatialSourceState::default(),
        looping: true,
        priority: 10,
    })
    .unwrap();

    let mut out = vec![0.0_f32; 128 * 2];

    // Atomic bus graph swap + full DSP chain + LookaheadLimiter MUST perform 0 allocs and 0 deallocs!
    assert_zero_allocs("atomic_graph_swap_and_full_dsp", || {
        mixer.render_stereo_f32(&mut out, 48_000);
        mixer.render_stereo_f32(&mut out, 48_000);
    });

    // Main thread reclaims retired graph safely.
    let mut events = Vec::new();
    ctrl.poll_feedback(&mut events);
}
