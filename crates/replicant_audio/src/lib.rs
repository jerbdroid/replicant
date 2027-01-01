//! `replicant_audio`: Real-time-safe, pure-Rust audio engine core for Replicant.
//!
//! Phase 1A implements and verifies the foundational lock-free ownership and transport
//! protocols (Rev 3 Protocols 1–3) independently of any OS audio backend:
//! - [`resource`]: Preallocated generational resource table, pre-enqueue pinning, stable
//!   PCM descriptors, and deferred reclamation.
//! - [`transport`]: Bounded SPSC rings, wait-free coalesced state seqlocks, critical
//!   lifecycle feedback + per-slot atomic acknowledgement handshake & fallback bitset,
//!   and dual-domain `AudioClock` telemetry.
//! - [`control`]: Single-producer main-thread [`AudioControl`] aggregator, `RequestTable`,
//!   group lifecycle management, and coalescing critical retry queue.
//! - [`rt_core`]: Zero-allocation, zero-lock [`RtProtocolCore`] executing the normative
//!   7-step callback order within [`AudioWorkBudget`].

pub mod control;
pub mod resource;
pub mod rt_core;
pub mod transport;
pub mod types;

pub use control::{
    AudioControl, AudioControlEvent, AudioControlStats, GroupLifecycleState, RequestLifecycleState,
    RequestTable,
};
pub use resource::{
    AudioResourceTable, PcmBuffer, PublishedPcmDescriptor, ResourceReader, ResourceSlotMetadata,
    ResourceState, RtPcmView,
};
pub use rt_core::{RtProtocolCore, RtVoiceState};
pub use transport::{
    CoalescedSlot, CoalescedVoiceUpdate, CriticalControlCmd, CriticalFeedback,
    MainTransportEndpoints, PlayCmd, RtTransportEndpoints, SharedCoalescedState, SharedTelemetry,
    SharedVoiceSlots, VOICE_SLOT_ACTIVE, VOICE_SLOT_FINISHED_PENDING_ACK, VOICE_SLOT_FREE,
    VoiceCompletionRecord, create_transports,
};
pub use types::{
    AudioBusId, AudioClock, AudioEngineConfig, AudioError, AudioGroupId, AudioGroupKind,
    AudioGroupScope, AudioRequestId, AudioResourceHandle, AudioSceneKey, AudioWorkBudget,
    BusParams, ListenerState, PlayRequest, RejectReason, VoiceFinishReason, VoiceId, VoiceParams,
};
