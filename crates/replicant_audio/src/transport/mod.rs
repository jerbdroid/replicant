//! Lock-free command and feedback transports implementing Protocols 2 and 3.
//!
//! - **Command transport (Main → RT):**
//!   1. `CriticalControlCmd` SPSC ring (never silently dropped; backed by coalescing retry queue).
//!   2. `CoalescedState` latest-value seqlock slots (listener, master volume, per-bus, per-voice).
//!   3. `PlayCmd` SPSC ring (best-effort; rejects on saturation with pin rollback).
//! - **Feedback transport (RT → Main):**
//!   1. `CriticalFeedback` SPSC ring + per-voice-slot atomic `FinishedPendingAck → Free` handshake
//!      and fallback completion bitset (zero lost retirements, zero premature slot reuse).
//!   2. `SharedTelemetry` atomic snapshots (`AudioClock`, counters, `shutdown_ack`).

pub mod spsc;

use std::cell::UnsafeCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering, fence};

use crate::spatial::{AudioWorldSettings, SpatialSourceState};
use crate::stream::StreamHandle;
use crate::types::{
    AudioBusId, AudioClock, AudioGroupId, AudioRequestId, AudioResourceHandle, BusParams,
    ListenerState, PlayRequest, PlayStreamRequest, RejectReason, VoiceFinishReason, VoiceId,
    VoiceParams,
};
use spsc::{SpscConsumer, SpscProducer, spsc_channel};

// ---------------------------------------------------------------------------
// Command types
// ---------------------------------------------------------------------------

/// Critical lifecycle & control commands sent on the reliable control ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CriticalControlCmd {
    Shutdown { fade_ms: u32 },
    StopGroup(AudioGroupId),
    PauseGroup(AudioGroupId),
    ResumeGroup(AudioGroupId),
    CancelRequest(AudioRequestId),
    StopVoice(VoiceId),
    PauseVoice(VoiceId),
    ResumeVoice(VoiceId),
    SwapBusGraph { graph_generation: u64 },
}

/// Best-effort playback command sent on the play ring.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlayCmd {
    PlayClip {
        request_id: AudioRequestId,
        request: PlayRequest,
    },
    PlayStream {
        request_id: AudioRequestId,
        request: PlayStreamRequest,
    },
}

// ---------------------------------------------------------------------------
// Wait-free single-writer / single-reader seqlock slot for coalesced state
// ---------------------------------------------------------------------------

/// Wait-free SPSC latest-value slot.
///
/// The single writer publishes updates by incrementing `seq` odd, writing `value`,
/// and incrementing `seq` even (`Release`). The RT reader never blocks: if it observes
/// an odd or changing sequence number, it simply skips reading on this callback and picks
/// up the completed write on the next callback.
pub struct CoalescedSlot<T: Copy> {
    seq: AtomicU64,
    dirty: AtomicBool,
    value: UnsafeCell<T>,
}

// SAFETY: Single writer (main thread) and single reader (RT thread) synchronized via
// seqlock sequence numbers and `Acquire`/`Release` fences.
unsafe impl<T: Copy + Send> Send for CoalescedSlot<T> {}
unsafe impl<T: Copy + Send> Sync for CoalescedSlot<T> {}

impl<T: Copy> CoalescedSlot<T> {
    #[must_use]
    pub fn new(initial: T) -> Self {
        Self {
            seq: AtomicU64::new(0),
            dirty: AtomicBool::new(false),
            value: UnsafeCell::new(initial),
        }
    }

    /// Overwrites the latest value (main thread only).
    #[inline]
    pub fn write(&self, value: T) {
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        // SAFETY: Single writer invariant; `seq` is now odd so reader will reject torn reads.
        unsafe {
            *self.value.get() = value;
        }
        self.seq.store(s.wrapping_add(2), Ordering::Release);
        self.dirty.store(true, Ordering::Release);
    }

    /// Reads the latest value if dirty and not mid-write (RT thread only).
    /// Returns `None` if not dirty or if a write is concurrently in progress (wait-free).
    #[inline]
    pub fn try_read_dirty(&self) -> Option<T> {
        if !self.dirty.load(Ordering::Acquire) {
            return None;
        }
        let s1 = self.seq.load(Ordering::Acquire);
        if (s1 & 1) != 0 {
            return None;
        }
        // SAFETY: `T: Copy`; any concurrent write is detected by `s2 != s1` below.
        let val = unsafe { std::ptr::read_volatile(self.value.get()) };
        fence(Ordering::Acquire);
        let s2 = self.seq.load(Ordering::Relaxed);
        if s1 != s2 {
            return None;
        }
        // Clear dirty only if no newer write occurred after `s1`.
        self.dirty.store(false, Ordering::Release);
        if self.seq.load(Ordering::Acquire) != s1 {
            // A newer write arrived while clearing dirty; re-arm so next tick reads it.
            self.dirty.store(true, Ordering::Release);
        }
        Some(val)
    }
}

/// Generation-tagged coalesced voice parameter + spatial state update.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CoalescedVoiceUpdate {
    pub generation: u32,
    pub params: Option<VoiceParams>,
    pub spatial: Option<SpatialSourceState>,
}

/// Shared coalesced state table (Main writes, RT reads).
pub struct SharedCoalescedState {
    pub master_volume: CoalescedSlot<f32>,
    pub listener: CoalescedSlot<ListenerState>,
    pub world_settings: CoalescedSlot<AudioWorldSettings>,
    pub buses: Box<[CoalescedSlot<BusParams>]>,
    pub voices: Box<[CoalescedSlot<CoalescedVoiceUpdate>]>,
}

impl SharedCoalescedState {
    #[must_use]
    pub fn new(max_buses: usize, max_voices: usize) -> Arc<Self> {
        let mut buses = Vec::with_capacity(max_buses);
        for _ in 0..max_buses {
            buses.push(CoalescedSlot::new(BusParams::default()));
        }
        let mut voices = Vec::with_capacity(max_voices);
        for _ in 0..max_voices {
            voices.push(CoalescedSlot::new(CoalescedVoiceUpdate::default()));
        }
        Arc::new(Self {
            master_volume: CoalescedSlot::new(1.0),
            listener: CoalescedSlot::new(ListenerState::default()),
            world_settings: CoalescedSlot::new(AudioWorldSettings::default()),
            buses: buses.into_boxed_slice(),
            voices: voices.into_boxed_slice(),
        })
    }

    #[inline]
    pub fn write_bus(&self, bus: AudioBusId, params: BusParams) -> bool {
        if let Some(slot) = self.buses.get(bus.0 as usize) {
            slot.write(params);
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn write_voice(
        &self,
        voice: VoiceId,
        params: Option<VoiceParams>,
        spatial: Option<SpatialSourceState>,
    ) -> bool {
        if !voice.is_valid() {
            return false;
        }
        if let Some(slot) = self.voices.get(voice.index as usize) {
            slot.write(CoalescedVoiceUpdate {
                generation: voice.generation,
                params,
                spatial,
            });
            true
        } else {
            false
        }
    }
}

// ---------------------------------------------------------------------------
// Critical Feedback, Voice Slot Handshake & Fallback Bitset (Protocol 2)
// ---------------------------------------------------------------------------

/// Atomic per-voice-slot lifecycle state enforcing Protocol 2 slot reuse safety.
pub const VOICE_SLOT_FREE: u8 = 0;
pub const VOICE_SLOT_ACTIVE: u8 = 1;
pub const VOICE_SLOT_FINISHED_PENDING_ACK: u8 = 2;

/// Immutable completion record written by RT before `Release` store of `VOICE_SLOT_FINISHED_PENDING_ACK`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceCompletionRecord {
    pub voice_id: VoiceId,
    pub request_id: AudioRequestId,
    pub resource: AudioResourceHandle,
    pub stream: StreamHandle,
    pub group: AudioGroupId,
    pub reason: VoiceFinishReason,
}

impl VoiceCompletionRecord {
    const EMPTY: Self = Self {
        voice_id: VoiceId::INVALID,
        request_id: AudioRequestId::INVALID,
        resource: AudioResourceHandle::INVALID,
        stream: StreamHandle::INVALID,
        group: AudioGroupId::application(crate::types::AudioGroupKind::Gameplay, 0),
        reason: VoiceFinishReason::Completed,
    };
}

/// Shared voice slot handshake cell.
pub struct VoiceSlotHandshake {
    state: AtomicU8,
    completion: UnsafeCell<VoiceCompletionRecord>,
}

// SAFETY: RT writes `completion` only while `state == VOICE_SLOT_ACTIVE`, then publishes
// `VOICE_SLOT_FINISHED_PENDING_ACK` with `Release`. Main thread reads `completion` only
// after observing `VOICE_SLOT_FINISHED_PENDING_ACK` with `Acquire`, then stores
// `VOICE_SLOT_FREE` with `Release`. RT only reuses the slot after observing `VOICE_SLOT_FREE`
// with `Acquire`.
unsafe impl Send for VoiceSlotHandshake {}
unsafe impl Sync for VoiceSlotHandshake {}

impl VoiceSlotHandshake {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(VOICE_SLOT_FREE),
            completion: UnsafeCell::new(VoiceCompletionRecord::EMPTY),
        }
    }
}

/// Shared voice slot acknowledgement table + fallback atomic completion bitset.
pub struct SharedVoiceSlots {
    slots: Box<[VoiceSlotHandshake]>,
    fallback_bitset: Box<[AtomicU64]>,
}

impl SharedVoiceSlots {
    #[must_use]
    pub fn new(max_logical_voices: usize) -> Arc<Self> {
        let mut slots = Vec::with_capacity(max_logical_voices);
        for _ in 0..max_logical_voices {
            slots.push(VoiceSlotHandshake::new());
        }
        let words = max_logical_voices.div_ceil(64).max(1);
        let mut bitset = Vec::with_capacity(words);
        for _ in 0..words {
            bitset.push(AtomicU64::new(0));
        }
        Arc::new(Self {
            slots: slots.into_boxed_slice(),
            fallback_bitset: bitset.into_boxed_slice(),
        })
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// RT thread: returns `true` if `slot_idx` is `VOICE_SLOT_FREE` and transitions it to `ACTIVE`.
    #[inline]
    pub fn rt_try_acquire(&self, slot_idx: usize) -> bool {
        let Some(slot) = self.slots.get(slot_idx) else {
            return false;
        };
        if slot.state.load(Ordering::Acquire) != VOICE_SLOT_FREE {
            return false;
        }
        slot.state.store(VOICE_SLOT_ACTIVE, Ordering::Relaxed);
        true
    }

    /// RT thread: records completion and locks the slot in `FINISHED_PENDING_ACK`.
    /// If `mark_fallback_bitset` is `true`, sets the slot's bit in `fallback_bitset`.
    #[inline]
    pub fn rt_publish_finished(
        &self,
        slot_idx: usize,
        record: VoiceCompletionRecord,
        mark_fallback_bitset: bool,
    ) {
        let slot = &self.slots[slot_idx];
        debug_assert_eq!(slot.state.load(Ordering::Relaxed), VOICE_SLOT_ACTIVE);
        // SAFETY: Only RT accesses `completion` while `state == VOICE_SLOT_ACTIVE`.
        unsafe {
            *slot.completion.get() = record;
        }
        slot.state
            .store(VOICE_SLOT_FINISHED_PENDING_ACK, Ordering::Release);
        if mark_fallback_bitset {
            let word = slot_idx / 64;
            let bit = 1u64 << (slot_idx % 64);
            self.fallback_bitset[word].fetch_or(bit, Ordering::Release);
        }
    }

    /// Main thread: if `slot_idx` is `FINISHED_PENDING_ACK`, reads its completion record
    /// and acknowledges it by transitioning the slot back to `VOICE_SLOT_FREE`.
    #[inline]
    pub fn main_try_ack(&self, slot_idx: usize) -> Option<VoiceCompletionRecord> {
        let slot = self.slots.get(slot_idx)?;
        if slot.state.load(Ordering::Acquire) != VOICE_SLOT_FINISHED_PENDING_ACK {
            return None;
        }
        // SAFETY: `FINISHED_PENDING_ACK` observed with `Acquire` guarantees RT finished writing
        // `completion` and will not touch this slot until we store `VOICE_SLOT_FREE`.
        let record = unsafe { *slot.completion.get() };
        slot.state.store(VOICE_SLOT_FREE, Ordering::Release);
        Some(record)
    }

    /// Main thread: drains all pending slots marked in the fallback bitset.
    pub fn main_drain_fallback_bitset(&self, mut f: impl FnMut(VoiceCompletionRecord)) {
        for (word_idx, word) in self.fallback_bitset.iter().enumerate() {
            let mut bits = word.swap(0, Ordering::AcqRel);
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let slot_idx = word_idx * 64 + tz;
                if let Some(rec) = self.main_try_ack(slot_idx) {
                    f(rec);
                }
            }
        }
    }

    /// Diagnostic helper: returns raw atomic state of `slot_idx`.
    #[inline]
    #[must_use]
    pub fn raw_state(&self, slot_idx: usize) -> Option<u8> {
        self.slots.get(slot_idx).map(|s| s.state.load(Ordering::Acquire))
    }
}

/// Guaranteed-delivery lifecycle notifications from RT → Main.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CriticalFeedback {
    RequestResolved {
        request_id: AudioRequestId,
        voice_id: VoiceId,
        resource: AudioResourceHandle,
    },
    PlayRejected {
        request_id: AudioRequestId,
        resource: AudioResourceHandle,
        reason: RejectReason,
    },
    VoiceFinishedSlot(u32),
    GroupStopped(AudioGroupId),
    GraphRetired {
        graph_generation: u64,
    },
}

// ---------------------------------------------------------------------------
// Coalesced Observational Telemetry & AudioClock
// ---------------------------------------------------------------------------

/// Lock-free observational telemetry shared from RT → Main.
pub struct SharedTelemetry {
    pub mixer_frames: AtomicU64,
    pub mixer_sample_rate: AtomicU32,
    pub output_frames: AtomicU64,
    pub output_sample_rate: AtomicU32,
    pub active_physical_voices: AtomicU32,
    pub active_virtual_voices: AtomicU32,
    pub stream_underruns: AtomicU64,
    pub callback_last_us: AtomicU32,
    pub callback_peak_us: AtomicU32,
    pub shutdown_ack: AtomicBool,
    /// Per-bus peak amplitude (`f32::to_bits`) for live editor mixer meters.
    pub bus_peaks: Box<[AtomicU32]>,
}

impl SharedTelemetry {
    #[must_use]
    pub fn new(mixer_sample_rate: u32, output_sample_rate: u32, max_buses: usize) -> Arc<Self> {
        let mut peaks = Vec::with_capacity(max_buses.max(1));
        for _ in 0..max_buses.max(1) {
            peaks.push(AtomicU32::new(0));
        }
        Arc::new(Self {
            mixer_frames: AtomicU64::new(0),
            mixer_sample_rate: AtomicU32::new(mixer_sample_rate),
            output_frames: AtomicU64::new(0),
            output_sample_rate: AtomicU32::new(output_sample_rate),
            active_physical_voices: AtomicU32::new(0),
            active_virtual_voices: AtomicU32::new(0),
            stream_underruns: AtomicU64::new(0),
            callback_last_us: AtomicU32::new(0),
            callback_peak_us: AtomicU32::new(0),
            shutdown_ack: AtomicBool::new(false),
            bus_peaks: peaks.into_boxed_slice(),
        })
    }

    #[inline]
    #[must_use]
    pub fn bus_peak(&self, bus: AudioBusId) -> f32 {
        self.bus_peaks
            .get(bus.0 as usize)
            .map_or(0.0, |a| f32::from_bits(a.load(Ordering::Acquire)))
    }

    #[inline]
    pub fn set_bus_peak(&self, bus_idx: usize, peak: f32) {
        if let Some(slot) = self.bus_peaks.get(bus_idx) {
            slot.store(peak.to_bits(), Ordering::Release);
        }
    }

    #[inline]
    #[must_use]
    pub fn clock(&self) -> AudioClock {
        AudioClock {
            mixer_frames: self.mixer_frames.load(Ordering::Acquire),
            mixer_sample_rate: self.mixer_sample_rate.load(Ordering::Acquire),
            output_frames: self.output_frames.load(Ordering::Acquire),
            output_sample_rate: self.output_sample_rate.load(Ordering::Acquire),
        }
    }
}

// ---------------------------------------------------------------------------
// Paired transport endpoints
// ---------------------------------------------------------------------------

/// Main-thread endpoints of the audio transport layer.
pub struct MainTransportEndpoints {
    pub critical_tx: SpscProducer<CriticalControlCmd>,
    pub play_tx: SpscProducer<PlayCmd>,
    pub coalesced: Arc<SharedCoalescedState>,
    pub feedback_rx: SpscConsumer<CriticalFeedback>,
    pub voice_slots: Arc<SharedVoiceSlots>,
    pub telemetry: Arc<SharedTelemetry>,
}

/// RT-thread endpoints of the audio transport layer.
pub struct RtTransportEndpoints {
    pub critical_rx: SpscConsumer<CriticalControlCmd>,
    pub play_rx: SpscConsumer<PlayCmd>,
    pub coalesced: Arc<SharedCoalescedState>,
    pub feedback_tx: SpscProducer<CriticalFeedback>,
    pub voice_slots: Arc<SharedVoiceSlots>,
    pub telemetry: Arc<SharedTelemetry>,
}

/// Creates matched main-thread and RT-thread lock-free transport endpoints.
#[must_use]
pub fn create_transports(
    critical_command_capacity: usize,
    play_command_capacity: usize,
    critical_feedback_capacity: usize,
    max_buses: usize,
    max_logical_voices: usize,
    mixer_sample_rate: u32,
    output_sample_rate: u32,
) -> (MainTransportEndpoints, RtTransportEndpoints) {
    let (critical_tx, critical_rx) = spsc_channel(critical_command_capacity);
    let (play_tx, play_rx) = spsc_channel(play_command_capacity);
    let (feedback_tx, feedback_rx) = spsc_channel(critical_feedback_capacity);
    let coalesced = SharedCoalescedState::new(max_buses, max_logical_voices);
    let voice_slots = SharedVoiceSlots::new(max_logical_voices);
    let telemetry = SharedTelemetry::new(mixer_sample_rate, output_sample_rate, max_buses);

    (
        MainTransportEndpoints {
            critical_tx,
            play_tx,
            coalesced: Arc::clone(&coalesced),
            feedback_rx,
            voice_slots: Arc::clone(&voice_slots),
            telemetry: Arc::clone(&telemetry),
        },
        RtTransportEndpoints {
            critical_rx,
            play_rx,
            coalesced,
            feedback_tx,
            voice_slots,
            telemetry,
        },
    )
}
