//! Phase 1A protocol, concurrency, and randomized lifecycle stress tests.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use replicant_audio::{
    AudioBusId, AudioControl, AudioControlEvent, AudioEngineConfig, AudioError, AudioGroupId,
    AudioGroupKind, AudioResourceHandle, AudioSceneKey, AudioWorkBudget, PcmBuffer, PlayRequest,
    RejectReason, ResourceState, VoiceFinishReason, VoiceParams,
};

fn make_pcm(frames: usize, value: f32) -> PcmBuffer {
    let samples = vec![value; frames * 2].into_boxed_slice();
    PcmBuffer::new(samples, 2, 48_000).unwrap()
}

fn default_play(resource: AudioResourceHandle, group: AudioGroupId, looping: bool) -> PlayRequest {
    PlayRequest {
        resource,
        group,
        bus: AudioBusId::SFX,
        params: VoiceParams::default(),
        spatial: Default::default(),
        looping,
        priority: 10,
    }
}

#[test]
fn resource_publication_pinning_and_deferred_reclamation_vs_eviction() {
    let cfg = AudioEngineConfig {
        max_resource_slots: 2,
        pcm_memory_budget_bytes: 4096,
        ..AudioEngineConfig::default()
    };
    let (mut ctrl, mut rt) = AudioControl::new_pair(cfg);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    ctrl.register_group(group).unwrap();

    // Publish 2 resources filling both slots.
    let r1 = ctrl.publish_resource(make_pcm(256, 0.5)).unwrap();
    let r2 = ctrl.publish_resource(make_pcm(256, 0.25)).unwrap();

    // Pin r1 via a looping play.
    let req1 = ctrl.play_clip(default_play(r1, group, true)).unwrap();
    assert_eq!(ctrl.resource_metadata(r1).unwrap().pending_refs, 1);

    // Step RT: voice starts and promotes pin to active.
    rt.step_protocol(64, 48_000, 48_000);
    let mut events = Vec::new();
    ctrl.poll_feedback(&mut events);
    assert_eq!(ctrl.resource_metadata(r1).unwrap().pending_refs, 0);
    assert_eq!(ctrl.resource_metadata(r1).unwrap().active_refs, 1);

    // Retire r1 while playing: must stay RetirePending and NOT reclaim memory yet!
    assert!(ctrl.retire_resource(r1));
    assert_eq!(
        ctrl.resource_metadata(r1).unwrap().state,
        ResourceState::RetirePending
    );
    // New plays against retiring resource must be rejected.
    assert!(matches!(
        ctrl.play_clip(default_play(r1, group, false)),
        Err(AudioError::InvalidResource(_))
    ));

    // Publishing r3 must evict unreferenced r2 (LRU) and NEVER touch pinned r1.
    let r3 = ctrl.publish_resource(make_pcm(256, 0.75)).unwrap();
    assert_eq!(r3.slot, r2.slot);
    assert_ne!(r3.generation, r2.generation);

    // RT continues reading r1 safely across ticks.
    rt.step_protocol(64, 48_000, 48_000);
    assert!(rt.last_read_sample_sum() > 0.0);

    // Stop req1: once RT finishes and main polls feedback, r1 is reclaimed automatically!
    ctrl.stop_request(req1).unwrap();
    rt.step_protocol(64, 48_000, 48_000);
    events.clear();
    ctrl.poll_feedback(&mut events);
    assert!(events.iter().any(|e| matches!(
        e,
        AudioControlEvent::VoiceFinished {
            request_id,
            reason: VoiceFinishReason::Stopped,
            ..
        } if *request_id == req1
    )));
    assert_eq!(ctrl.resource_metadata(r1).unwrap().state, ResourceState::Empty);
    assert_eq!(ctrl.resource_metadata(r1).unwrap().active_refs, 0);
}

#[test]
fn resource_pin_rollback_on_play_queue_saturation() {
    let cfg = AudioEngineConfig {
        play_command_capacity: 4, // tiny ring
        ..AudioEngineConfig::default()
    };
    let (mut ctrl, _rt) = AudioControl::new_pair(cfg);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    ctrl.register_group(group).unwrap();
    let res = ctrl.publish_resource(make_pcm(128, 1.0)).unwrap();

    // Fill the play ring (capacity 4).
    for _ in 0..4 {
        ctrl.play_clip(default_play(res, group, false)).unwrap();
    }
    assert_eq!(ctrl.resource_metadata(res).unwrap().pending_refs, 4);

    // Next 5 plays must fail with CommandQueueFull and roll back pending_refs every time.
    for _ in 0..5 {
        assert_eq!(
            ctrl.play_clip(default_play(res, group, false)),
            Err(AudioError::CommandQueueFull)
        );
    }
    assert_eq!(ctrl.resource_metadata(res).unwrap().pending_refs, 4);
    assert_eq!(ctrl.stats().dropped_play_commands, 5);
    assert_eq!(ctrl.active_request_count(), 4);
}

#[test]
fn simultaneous_voice_completion_and_fallback_bitset_prevent_premature_slot_reuse() {
    // Feedback ring capacity = 4, but 16 voices finish simultaneously -> forces fallback bitset!
    let cfg = AudioEngineConfig {
        max_logical_voices: 16,
        max_physical_voices: 16,
        play_command_capacity: 32,
        critical_feedback_capacity: 4,
        work_budget: AudioWorkBudget {
            max_play_commands: 16,
            ..AudioWorkBudget::default()
        },
        ..AudioEngineConfig::default()
    };
    let (mut ctrl, mut rt) = AudioControl::new_pair(cfg);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    ctrl.register_group(group).unwrap();
    let res = ctrl.publish_resource(make_pcm(128, 0.5)).unwrap();

    // Submit 16 one-shot voices in batches while polling feedback so all 16 become active.
    let mut reqs = Vec::new();
    let mut events = Vec::new();
    for _ in 0..16 {
        reqs.push(ctrl.play_clip(default_play(res, group, false)).unwrap());
        rt.step_protocol(0, 48_000, 48_000);
        ctrl.poll_feedback(&mut events);
    }
    assert_eq!(rt.active_voice_count(), 16);
    assert_eq!(ctrl.resource_metadata(res).unwrap().active_refs, 16);

    // Advance 256 frames so ALL 16 voices finish in the SAME callback (overflowing feedback ring of 4).
    rt.step_protocol(256, 48_000, 48_000);
    assert_eq!(rt.active_voice_count(), 0);

    // BEFORE main thread acknowledges completions, NO voice slot may be reused!
    let probe = ctrl.play_clip(default_play(res, group, false)).unwrap();
    // Drain just the feedback ring on RT? No, RT won't even pop while feedback ring is full!
    rt.step_protocol(64, 48_000, 48_000);
    assert_eq!(rt.active_voice_count(), 0);

    // Now main thread polls feedback (draining ring + fallback bitset), retiring all 16 voices!
    events.clear();
    ctrl.poll_feedback(&mut events);
    let finished_count = events
        .iter()
        .filter(|e| matches!(e, AudioControlEvent::VoiceFinished { .. }))
        .count();
    assert_eq!(finished_count, 16);
    assert_eq!(ctrl.resource_metadata(res).unwrap().active_refs, 0);
    assert_eq!(ctrl.resource_metadata(res).unwrap().pending_refs, 1); // only `probe`

    // Next RT tick can now safely acquire a freed slot (with bumped generation) for `probe`!
    rt.step_protocol(64, 48_000, 48_000);
    events.clear();
    ctrl.poll_feedback(&mut events);
    assert!(events.iter().any(|e| matches!(
        e,
        AudioControlEvent::VoiceStarted { request_id, voice_id }
            if *request_id == probe && voice_id.generation >= 2
    )));
}

#[test]
fn stop_group_vs_queued_play_clip_rejects_stale_plays_and_returns_pins() {
    let (mut ctrl, mut rt) = AudioControl::new_pair(AudioEngineConfig::default());
    let scene = AudioSceneKey::new(1, 1);
    let group_s1 = AudioGroupId::scene(AudioGroupKind::Gameplay, scene, 1, 1);
    ctrl.register_group(group_s1).unwrap();
    let res = ctrl.publish_resource(make_pcm(4800, 0.5)).unwrap();

    // Queue 3 plays, then immediately stop_group BEFORE RT steps!
    let r1 = ctrl.play_clip(default_play(res, group_s1, true)).unwrap();
    let r2 = ctrl.play_clip(default_play(res, group_s1, true)).unwrap();
    let r3 = ctrl.play_clip(default_play(res, group_s1, true)).unwrap();
    assert_eq!(ctrl.resource_metadata(res).unwrap().pending_refs, 3);

    ctrl.stop_group(group_s1);
    // Calling stop_group again is idempotent.
    ctrl.stop_group(group_s1);
    // New plays for stopped group fail immediately on main thread.
    assert!(matches!(
        ctrl.play_clip(default_play(res, group_s1, true)),
        Err(AudioError::GroupStopped(_))
    ));
    // Re-registering an older session generation for the same scene is rejected.
    let stale_session = AudioGroupId::scene(AudioGroupKind::Gameplay, scene, 1, 2);
    assert!(matches!(
        ctrl.register_group(stale_session),
        Err(AudioError::GroupStopped(_))
    ));

    // RT processes Critical Control (StopGroup + tombstone) BEFORE Best-Effort Play!
    // All 3 queued plays MUST be rejected with GroupStopped and return their pinned refs!
    rt.step_protocol(64, 48_000, 48_000);
    assert_eq!(rt.active_voice_count(), 0);

    let mut events = Vec::new();
    ctrl.poll_feedback(&mut events);
    assert_eq!(ctrl.resource_metadata(res).unwrap().pending_refs, 0);
    assert_eq!(ctrl.resource_metadata(res).unwrap().active_refs, 0);
    assert_eq!(ctrl.active_request_count(), 0);

    for req in [r1, r2, r3] {
        assert!(events.iter().any(|e| matches!(
            e,
            AudioControlEvent::PlayRejected {
                request_id,
                reason: RejectReason::GroupStopped
            } if *request_id == req
        )));
    }
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AudioControlEvent::GroupStopped(g) if *g == group_s1))
    );

    // A new Play-In-Editor session (session_generation = 2) starts cleanly!
    let group_s2 = AudioGroupId::scene(AudioGroupKind::Gameplay, scene, 2, 1);
    ctrl.register_group(group_s2).unwrap();
    let r4 = ctrl.play_clip(default_play(res, group_s2, true)).unwrap();
    rt.step_protocol(64, 48_000, 48_000);
    assert_eq!(rt.active_voice_count(), 1);
    events.clear();
    ctrl.poll_feedback(&mut events);
    assert!(events.iter().any(|e| matches!(
        e,
        AudioControlEvent::VoiceStarted { request_id, .. } if *request_id == r4
    )));
}

#[test]
fn coalesced_update_does_not_revive_stopped_or_stale_voice() {
    let (mut ctrl, mut rt) = AudioControl::new_pair(AudioEngineConfig::default());
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    ctrl.register_group(group).unwrap();
    let res = ctrl.publish_resource(make_pcm(4800, 0.5)).unwrap();

    let req = ctrl.play_clip(default_play(res, group, true)).unwrap();
    rt.step_protocol(64, 48_000, 48_000);
    let mut events = Vec::new();
    ctrl.poll_feedback(&mut events);
    let voice_id = events
        .iter()
        .find_map(|e| match *e {
            AudioControlEvent::VoiceStarted { voice_id, .. } => Some(voice_id),
            _ => None,
        })
        .unwrap();

    // Update volume AND stop in the same frame -> StopVoice (Critical Control) dominates!
    ctrl.set_request_params(
        req,
        VoiceParams {
            volume: 0.25,
            pitch: 1.0,
            pan: 0.0,
        },
    )
    .unwrap();
    ctrl.stop_request(req).unwrap();

    rt.step_protocol(64, 48_000, 48_000);
    assert_eq!(rt.active_voice_count(), 0);
    assert_eq!(rt.voice_params(voice_id), None);
}

#[test]
fn stop_request_before_rt_resolution_cancels_play_and_returns_pin() {
    let (mut ctrl, mut rt) = AudioControl::new_pair(AudioEngineConfig::default());
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    ctrl.register_group(group).unwrap();
    let res = ctrl.publish_resource(make_pcm(4800, 0.5)).unwrap();

    // Script calls play_sound followed immediately by stop_sound on the same tick!
    let req = ctrl.play_clip(default_play(res, group, true)).unwrap();
    ctrl.stop_request(req).unwrap();

    rt.step_protocol(64, 48_000, 48_000);
    assert_eq!(rt.active_voice_count(), 0);

    let mut events = Vec::new();
    ctrl.poll_feedback(&mut events);
    assert!(events.iter().any(|e| matches!(
        e,
        AudioControlEvent::PlayRejected {
            request_id,
            reason: RejectReason::RequestCancelled
        } if *request_id == req
    )));
    assert_eq!(ctrl.resource_metadata(res).unwrap().total_refs(), 0);
    assert_eq!(ctrl.active_request_count(), 0);
}

#[test]
fn bus_graph_swap_retires_old_generation_and_respects_work_budget() {
    let (mut ctrl, mut rt) = AudioControl::new_pair(AudioEngineConfig::default());
    ctrl.swap_bus_graph(1);
    ctrl.swap_bus_graph(2);

    // max_graph_operations = 1 -> first tick processes only generation 1.
    rt.step_protocol(64, 48_000, 48_000);
    let mut events = Vec::new();
    ctrl.poll_feedback(&mut events);
    assert!(!events
        .iter()
        .any(|e| matches!(e, AudioControlEvent::GraphRetired { .. })));

    // Second tick processes generation 2 and retires generation 1.
    rt.step_protocol(64, 48_000, 48_000);
    ctrl.poll_feedback(&mut events);
    assert!(events.iter().any(|e| matches!(
        e,
        AudioControlEvent::GraphRetired {
            graph_generation: 1
        }
    )));
}

#[test]
fn critical_retry_queue_coalesces_redundant_commands_under_saturation() {
    let cfg = AudioEngineConfig {
        critical_command_capacity: 2,
        ..AudioEngineConfig::default()
    };
    let (mut ctrl, mut rt) = AudioControl::new_pair(cfg);
    let g1 = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    let g2 = AudioGroupId::application(AudioGroupKind::EditorPreview, 1);
    ctrl.register_group(g1).unwrap();
    ctrl.register_group(g2).unwrap();

    // Flood redundant pause/resume/stop commands while RT is not draining.
    for _ in 0..20 {
        let _ = ctrl.pause_group(g1);
        let _ = ctrl.resume_group(g1);
    }
    ctrl.stop_group(g1);
    ctrl.stop_group(g2);
    ctrl.begin_shutdown(10);
    assert!(ctrl.has_pending_critical_retries());

    // Drain over several RT ticks; Shutdown and both StopGroups must all succeed cleanly.
    let mut events = Vec::new();
    for _ in 0..8 {
        rt.step_protocol(64, 48_000, 48_000);
        ctrl.poll_feedback(&mut events);
    }
    assert!(!ctrl.has_pending_critical_retries());
    assert!(ctrl.is_shutdown_acknowledged());
}

/// Deterministic xorshift64 PRNG for reproducible randomized property testing.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

#[test]
fn randomized_command_sequence_stress_preserves_all_invariants() {
    let cfg = AudioEngineConfig {
        max_logical_voices: 24,
        max_physical_voices: 24,
        max_resource_slots: 12,
        max_pending_requests: 64,
        play_command_capacity: 16,
        critical_command_capacity: 8,
        critical_feedback_capacity: 8,
        pcm_memory_budget_bytes: 1024 * 1024,
        ..AudioEngineConfig::default()
    };
    let (mut ctrl, mut rt) = AudioControl::new_pair(cfg);
    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64);

    let mut groups = Vec::new();
    let mut session_gen = 1u64;
    for i in 0..4u32 {
        let g = AudioGroupId::scene(
            AudioGroupKind::Gameplay,
            AudioSceneKey::new(i + 1, 1),
            session_gen,
            1,
        );
        ctrl.register_group(g).unwrap();
        groups.push(g);
    }

    let mut resources = Vec::new();
    for i in 0..6 {
        resources.push(
            ctrl.publish_resource(make_pcm(64 + i * 128, 0.25))
                .unwrap(),
        );
    }

    let mut submitted = HashSet::new();
    let mut terminal = HashSet::new();
    let mut live_reqs = Vec::new();
    let mut events = Vec::new();

    for step in 0..600 {
        let op = rng.gen_range(10);
        match op {
            0..=3 => {
                // Play
                let r = resources[rng.gen_range(resources.len())];
                let g = groups[rng.gen_range(groups.len())];
                let looping = rng.gen_range(2) == 0;
                if let Ok(req_id) = ctrl.play_clip(default_play(r, g, looping)) {
                    submitted.insert(req_id);
                    live_reqs.push(req_id);
                }
            }
            4 => {
                // Stop random request
                if !live_reqs.is_empty() {
                    let idx = rng.gen_range(live_reqs.len());
                    let _ = ctrl.stop_request(live_reqs[idx]);
                }
            }
            5 => {
                // Update params on random request
                if !live_reqs.is_empty() {
                    let idx = rng.gen_range(live_reqs.len());
                    let _ = ctrl.set_request_params(
                        live_reqs[idx],
                        VoiceParams {
                            volume: 0.5,
                            pitch: 1.25,
                            pan: -0.25,
                        },
                    );
                }
            }
            6 => {
                // Pause/resume random group
                let g = groups[rng.gen_range(groups.len())];
                if rng.gen_range(2) == 0 {
                    let _ = ctrl.pause_group(g);
                } else {
                    let _ = ctrl.resume_group(g);
                }
            }
            7 => {
                // Stop group and start a fresh session generation for that scene
                let idx = rng.gen_range(groups.len());
                let old = groups[idx];
                ctrl.stop_group(old);
                session_gen += 1;
                let new_g = AudioGroupId::scene(
                    AudioGroupKind::Gameplay,
                    AudioSceneKey::new((idx + 1) as u32, 1),
                    session_gen,
                    1,
                );
                ctrl.register_group(new_g).unwrap();
                groups[idx] = new_g;
            }
            8 => {
                // Hot-reload a resource (retire old, publish new)
                let idx = rng.gen_range(resources.len());
                let old_r = resources[idx];
                ctrl.retire_resource(old_r);
                if let Ok(new_r) = ctrl.publish_resource(make_pcm(256, 0.5)) {
                    resources[idx] = new_r;
                }
            }
            _ => {
                // Swap bus graph
                ctrl.swap_bus_graph((step + 1) as u64);
            }
        }

        // Advance RT and poll feedback
        rt.step_protocol(64, 48_000, 48_000);
        events.clear();
        ctrl.poll_feedback(&mut events);
        for ev in &events {
            match *ev {
                AudioControlEvent::PlayRejected { request_id, .. }
                | AudioControlEvent::VoiceFinished { request_id, .. } => {
                    assert!(
                        terminal.insert(request_id),
                        "request {request_id:?} reached terminal state more than once"
                    );
                }
                _ => {}
            }
        }
    }

    // Final shutdown must cleanly terminate every remaining voice and release every pin.
    ctrl.begin_shutdown(0);
    for _ in 0..64 {
        rt.step_protocol(64, 48_000, 48_000);
        events.clear();
        ctrl.poll_feedback(&mut events);
        for ev in &events {
            match *ev {
                AudioControlEvent::PlayRejected { request_id, .. }
                | AudioControlEvent::VoiceFinished { request_id, .. } => {
                    assert!(
                        terminal.insert(request_id),
                        "request {request_id:?} reached terminal state more than once"
                    );
                }
                _ => {}
            }
        }
    }

    assert!(ctrl.is_shutdown_acknowledged());
    assert_eq!(rt.active_voice_count(), 0);
    assert_eq!(ctrl.active_request_count(), 0);
    assert_eq!(
        submitted.len(),
        terminal.len(),
        "every accepted request must reach a terminal state"
    );
    assert_eq!(ctrl.resources().active_referenced_bytes(), 0);
}

#[test]
fn multithreaded_main_and_rt_stress_test() {
    let cfg = AudioEngineConfig {
        max_logical_voices: 32,
        max_physical_voices: 32,
        max_resource_slots: 16,
        play_command_capacity: 32,
        critical_command_capacity: 16,
        critical_feedback_capacity: 16,
        ..AudioEngineConfig::default()
    };
    let (mut ctrl, mut rt) = AudioControl::new_pair(cfg);
    let group = AudioGroupId::application(AudioGroupKind::Gameplay, 1);
    ctrl.register_group(group).unwrap();

    let res_a = ctrl.publish_resource(make_pcm(256, 0.5)).unwrap();
    let res_b = ctrl.publish_resource(make_pcm(512, 0.25)).unwrap();

    let stop_rt = Arc::new(AtomicBool::new(false));
    let stop_rt_worker = Arc::clone(&stop_rt);

    let rt_thread = thread::spawn(move || {
        while !stop_rt_worker.load(Ordering::Acquire) {
            rt.step_protocol(64, 48_000, 48_000);
            thread::yield_now();
        }
        // Final drain ticks
        for _ in 0..32 {
            rt.step_protocol(64, 48_000, 48_000);
        }
        rt.active_voice_count()
    });

    let mut events = Vec::new();
    for i in 0..500 {
        let res = if i % 2 == 0 { res_a } else { res_b };
        if let Ok(req) = ctrl.play_clip(default_play(res, group, i % 5 == 0))
            && i % 3 == 0
        {
            let _ = ctrl.stop_request(req);
        }
        ctrl.poll_feedback(&mut events);
        events.clear();
        thread::yield_now();
    }

    ctrl.begin_shutdown(0);
    while !ctrl.is_shutdown_acknowledged() || ctrl.active_request_count() > 0 {
        ctrl.poll_feedback(&mut events);
        events.clear();
        thread::yield_now();
    }

    stop_rt.store(true, Ordering::Release);
    let remaining_rt_voices = rt_thread.join().unwrap();
    ctrl.poll_feedback(&mut events);

    assert_eq!(remaining_rt_voices, 0);
    assert_eq!(ctrl.active_request_count(), 0);
    assert_eq!(ctrl.resources().active_referenced_bytes(), 0);
}
