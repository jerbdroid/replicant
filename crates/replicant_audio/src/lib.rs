//! `replicant_audio`: Real-time-safe, pure-Rust audio engine core for Replicant.
//!
//! - **Phase 1A (Ownership & Transport Protocols):**
//!   - [`resource`]: Preallocated generational resource table, pre-enqueue pinning, stable
//!     PCM descriptors, and deferred reclamation.
//!   - [`transport`]: Bounded SPSC rings, wait-free coalesced state seqlocks, critical
//!     lifecycle feedback + per-slot atomic acknowledgement handshake & fallback bitset,
//!     and dual-domain `AudioClock` telemetry.
//!   - [`control`]: Single-producer main-thread [`AudioControl`] aggregator, `RequestTable`,
//!     group lifecycle management, and coalescing critical retry queue.
//!   - [`rt_core`]: Zero-allocation, zero-lock [`RtProtocolCore`] executing the normative
//!     7-step callback order within [`AudioWorkBudget`].
//! - **Phase 1B (Real-Time Mixer, Decoders & Backends):**
//!   - [`decode`]: Built-in WAV (PCM 8/16/24/32-bit + IEEE float) and `symphonia` OGG Vorbis
//!     (plus optional `flac`/`mp3` features) with deterministic ITU-R BS.775 downmixing.
//!   - [`mixer`]: Zero-allocation [`RealTimeMixer`] with linear resampling, equal-power stereo
//!     panning, bus gain/mute/pause, anti-click fades, and `-0.5 dBFS` bounded soft clipper.
//!   - [`backend`]: [`AudioBackend`], preallocated [`OutputFormatAdapter`] (`f32`/`i16`/`u16`),
//!     [`OfflineBackend`], [`NullBackend`], and [`CpalBackend`] (default v1 desktop backend).
//!   - [`engine`]: [`AudioEngine`], [`DeviceSupervisor`] hot-plug recovery, liveness-checked
//!     bounded shutdown, [`OfflineAudioEngine`], and [`NullAudioEngine`].

pub mod backend;
pub mod bus_graph;
pub mod control;
pub mod decode;
pub mod dsp;
pub mod engine;
pub mod mixer;
pub mod resource;
pub mod rt_core;
pub mod spatial;
pub mod stream;
pub mod transport;
pub mod types;

#[cfg(feature = "cpal-backend")]
pub use backend::CpalBackend;
pub use backend::{
    AudioBackend, NegotiatedDeviceInfo, NullBackend, OfflineBackend, OutputFormatAdapter,
    OutputSampleFormat,
};
pub use bus_graph::{
    BusGraphConfig, BusNodeConfig, CompiledBusGraph, CompiledBusNode, SharedBusGraphSwap,
};
pub use control::{
    AudioControl, AudioControlEvent, AudioControlStats, GroupLifecycleState, RequestLifecycleState,
    RequestTable,
};
#[cfg(any(feature = "ogg", feature = "flac", feature = "mp3"))]
pub use decode::decode_with_symphonia;
pub use decode::{AudioDecodeError, decode_audio, decode_wav, downmix_to_stereo_if_needed};
pub use dsp::{
    AudioBuffer, BiquadFilter, BiquadMode, DspContext, DspEffect, DspEffectSpec, LookaheadLimiter,
    SchroederReverb, StereoDelay,
};
pub use engine::{
    AudioEngine, BackendFactory, DeviceSupervisor, NullAudioEngine, OfflineAudioEngine,
};
pub use mixer::{
    MASTER_CEILING_LINEAR, MIXER_SUB_BLOCK_FRAMES, MixerVoiceState, RealTimeMixer, equal_power_pan,
    soft_clip_master,
};
pub use resource::{
    AudioResourceTable, PcmBuffer, PublishedPcmDescriptor, ResourceReader, ResourceSlotMetadata,
    ResourceState, RtPcmView,
};
pub use rt_core::{RtProtocolCore, RtVoiceState};
pub use spatial::{
    AttenuationModel, AudioWorldSettings, BeyondMaxDistancePolicy, DirectionalCone,
    Spatial2dSettings, Spatial3dSettings, SpatialEvaluation, SpatialMode, SpatialSourceState,
    evaluate_spatial,
};
#[cfg(any(feature = "ogg", feature = "flac", feature = "mp3"))]
pub use stream::SymphoniaStreamDecoder;
pub use stream::{
    AudioDecoder, DEFAULT_DECODE_QUANTUM_FRAMES, LoopRegion, NO_SEEK_REQUESTED, SharedStreamSlot,
    SharedStreamSlots, StreamBufferConfig, StreamHandle, StreamPcmRing, StreamScheduler,
    UnderrunPolicy, WavStreamDecoder, open_stream_decoder,
};
pub use transport::{
    CoalescedSlot, CoalescedVoiceUpdate, CriticalControlCmd, CriticalFeedback,
    MainTransportEndpoints, PlayCmd, RtTransportEndpoints, SharedCoalescedState, SharedTelemetry,
    SharedVoiceSlots, VOICE_SLOT_ACTIVE, VOICE_SLOT_FINISHED_PENDING_ACK, VOICE_SLOT_FREE,
    VoiceCompletionRecord, create_transports,
};
pub use types::{
    AudioBusId, AudioClock, AudioEngineConfig, AudioError, AudioGroupId, AudioGroupKind,
    AudioGroupScope, AudioRequestId, AudioResourceHandle, AudioSceneKey, AudioWorkBudget,
    BusParams, ListenerState, PlayRequest, PlayStreamRequest, RejectReason, VoiceFinishReason,
    VoiceId, VoiceParams,
};
