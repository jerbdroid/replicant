//! Core identifiers, configuration, work budgets, clock, and error types for `replicant_audio`.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::spatial::SpatialSourceState;
use crate::stream::{LoopRegion, StreamBufferConfig, StreamHandle};

/// Pure-Rust scene identity mirroring `SceneId` (`index`, `generation`) without coupling
/// `replicant_audio` to the engine's ECS crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AudioSceneKey {
    pub index: u32,
    pub generation: u32,
}

impl AudioSceneKey {
    pub const PERSISTENT: Self = Self {
        index: 0,
        generation: 0,
    };

    #[inline]
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }
}

/// Generational handle referencing a resident audio resource slot in `AudioResourceTable`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AudioResourceHandle {
    pub slot: u32,
    pub generation: u32,
}

impl AudioResourceHandle {
    pub const INVALID: Self = Self {
        slot: u32::MAX,
        generation: 0,
    };

    #[inline]
    #[must_use]
    pub const fn new(slot: u32, generation: u32) -> Self {
        Self { slot, generation }
    }

    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.generation != 0 && self.slot != u32::MAX
    }
}

/// Synchronous, main-thread-allocated generational handle returned immediately when a
/// playback request is submitted (and wrapped by `ScriptVoiceId`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AudioRequestId {
    pub index: u32,
    pub generation: u32,
}

impl AudioRequestId {
    pub const INVALID: Self = Self {
        index: u32::MAX,
        generation: 0,
    };

    #[inline]
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.generation != 0 && self.index != u32::MAX
    }
}

/// Generational handle identifying a runtime voice slot inside the RT mixer's fixed voice pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VoiceId {
    pub index: u32,
    pub generation: u32,
}

impl VoiceId {
    pub const INVALID: Self = Self {
        index: u32::MAX,
        generation: 0,
    };

    #[inline]
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.generation != 0 && self.index != u32::MAX
    }
}

/// Logical mixer bus identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AudioBusId(pub u16);

impl AudioBusId {
    pub const MASTER: Self = Self(0);
    pub const MUSIC: Self = Self(1);
    pub const SFX: Self = Self(2);
    pub const AMBIENCE: Self = Self(3);
    pub const VOICE: Self = Self(4);
    pub const UI: Self = Self(5);
}

/// High-level ownership category for audio playback groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AudioGroupKind {
    Gameplay,
    EditorPreview,
    SystemUi,
}

/// Scope distinguishing application-wide groups from scene/play-session-owned groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AudioGroupScope {
    Application,
    Scene {
        scene: AudioSceneKey,
        session_generation: u64,
    },
}

/// Generational ownership group attached to every voice and playback request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AudioGroupId {
    pub kind: AudioGroupKind,
    pub scope: AudioGroupScope,
    pub generation: u64,
}

impl AudioGroupId {
    #[inline]
    #[must_use]
    pub const fn application(kind: AudioGroupKind, generation: u64) -> Self {
        Self {
            kind,
            scope: AudioGroupScope::Application,
            generation,
        }
    }

    #[inline]
    #[must_use]
    pub const fn scene(
        kind: AudioGroupKind,
        scene: AudioSceneKey,
        session_generation: u64,
        generation: u64,
    ) -> Self {
        Self {
            kind,
            scope: AudioGroupScope::Scene {
                scene,
                session_generation,
            },
            generation,
        }
    }
}

/// Per-callback bounded work limits enforced by the real-time mixer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioWorkBudget {
    pub max_critical_commands: usize,
    pub max_play_commands: usize,
    pub max_state_updates: usize,
    pub max_graph_operations: usize,
    pub max_stream_reads: usize,
}

impl Default for AudioWorkBudget {
    fn default() -> Self {
        Self {
            max_critical_commands: 64,
            max_play_commands: 32,
            max_state_updates: 128,
            max_graph_operations: 1,
            max_stream_reads: 32,
        }
    }
}

/// Engine-wide configuration for `AudioEngine` and `RealTimeMixer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioEngineConfig {
    pub preferred_sample_rate: Option<u32>,
    pub internal_sample_rate: Option<u32>,
    pub output_channels: u16,
    pub max_physical_voices: usize,
    pub max_logical_voices: usize,
    /// Physical voice slots reserved exclusively for `SystemUi` and critical-priority voices.
    pub reserved_ui_physical_voices: usize,
    pub max_buses: usize,
    pub max_dsp_nodes_per_bus: usize,
    pub max_streams: usize,
    pub stream_buffer_config: StreamBufferConfig,
    pub max_resource_slots: usize,
    pub max_pending_requests: usize,
    pub max_groups: usize,
    pub max_group_tombstones: usize,
    pub max_cancel_tombstones: usize,
    pub work_budget: AudioWorkBudget,
    pub critical_command_capacity: usize,
    pub play_command_capacity: usize,
    pub critical_feedback_capacity: usize,
    pub pcm_memory_budget_bytes: usize,
    pub stream_memory_budget_bytes: usize,
    pub shutdown_fade_ms: u32,
    pub shutdown_timeout_ms: u32,
}

impl Default for AudioEngineConfig {
    fn default() -> Self {
        Self {
            preferred_sample_rate: Some(48_000),
            internal_sample_rate: Some(48_000),
            output_channels: 2,
            max_physical_voices: 64,
            max_logical_voices: 128,
            reserved_ui_physical_voices: 4,
            max_buses: 16,
            max_dsp_nodes_per_bus: 4,
            max_streams: 16,
            stream_buffer_config: StreamBufferConfig::default(),
            max_resource_slots: 512,
            max_pending_requests: 512,
            max_groups: 64,
            max_group_tombstones: 128,
            max_cancel_tombstones: 256,
            work_budget: AudioWorkBudget::default(),
            critical_command_capacity: 256,
            play_command_capacity: 256,
            critical_feedback_capacity: 512,
            pcm_memory_budget_bytes: 128 * 1024 * 1024,
            stream_memory_budget_bytes: 16 * 1024 * 1024,
            shutdown_fade_ms: 20,
            shutdown_timeout_ms: 100,
        }
    }
}

/// Authoritative dual-domain audio clock published atomically from the RT mixer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AudioClock {
    pub mixer_frames: u64,
    pub mixer_sample_rate: u32,
    pub output_frames: u64,
    pub output_sample_rate: u32,
}

/// Runtime parameters applied to a voice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceParams {
    pub volume: f32,
    pub pitch: f32,
    pub pan: f32,
}

impl Default for VoiceParams {
    fn default() -> Self {
        Self {
            volume: 1.0,
            pitch: 1.0,
            pan: 0.0,
        }
    }
}

impl VoiceParams {
    /// Returns `true` if all numeric fields are finite and within valid ranges.
    #[inline]
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.volume.is_finite()
            && self.volume >= 0.0
            && self.pitch.is_finite()
            && self.pitch > 0.0
            && self.pan.is_finite()
            && (-1.0..=1.0).contains(&self.pan)
    }
}

/// Runtime parameters applied to a mixer bus.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BusParams {
    pub gain: f32,
    pub muted: bool,
    pub paused: bool,
}

impl Default for BusParams {
    fn default() -> Self {
        Self {
            gain: 1.0,
            muted: false,
            paused: false,
        }
    }
}

/// Coalesced listener transform snapshot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ListenerState {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub velocity: [f32; 3],
}

impl Default for ListenerState {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            forward: [0.0, 0.0, -1.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            velocity: [0.0, 0.0, 0.0],
        }
    }
}

/// Request to start playback of a resident audio resource.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayRequest {
    pub resource: AudioResourceHandle,
    pub group: AudioGroupId,
    pub bus: AudioBusId,
    pub params: VoiceParams,
    pub spatial: SpatialSourceState,
    pub looping: bool,
    pub priority: u8,
}

/// Request to start playback of a streaming audio slot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayStreamRequest {
    pub stream: StreamHandle,
    pub group: AudioGroupId,
    pub bus: AudioBusId,
    pub params: VoiceParams,
    pub spatial: SpatialSourceState,
    pub looping: bool,
    pub loop_region: Option<LoopRegion>,
    pub priority: u8,
}

/// Reason a playback request was rejected by the RT mixer or control layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectReason {
    GroupStopped,
    RequestCancelled,
    InvalidResource,
    VoicePoolExhausted,
    EngineShuttingDown,
    CommandQueueFull,
}

/// Reason a voice finished playback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceFinishReason {
    Completed,
    Stopped,
    GroupStopped,
    Stolen,
    Shutdown,
}

/// Errors returned by `replicant_audio` control APIs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioError {
    InvalidResource(AudioResourceHandle),
    ResourceSlotExhausted,
    MemoryBudgetExceeded { requested: usize, budget: usize },
    InvalidRequest(AudioRequestId),
    RequestTableFull,
    InvalidGroup(AudioGroupId),
    GroupStopped(AudioGroupId),
    GroupTableFull,
    InvalidBus(AudioBusId),
    InvalidParameters(&'static str),
    CommandQueueFull,
    EngineShuttingDown,
    Backend(String),
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidResource(h) => write!(f, "invalid audio resource {h:?}"),
            Self::ResourceSlotExhausted => write!(f, "audio resource table has no available slots"),
            Self::MemoryBudgetExceeded { requested, budget } => {
                write!(
                    f,
                    "PCM memory budget exceeded (requested {requested} bytes, budget {budget} bytes)"
                )
            }
            Self::InvalidRequest(r) => write!(f, "invalid audio request {r:?}"),
            Self::RequestTableFull => write!(f, "audio request table is full"),
            Self::InvalidGroup(g) => write!(f, "invalid audio group {g:?}"),
            Self::GroupStopped(g) => write!(f, "audio group is stopping or stopped: {g:?}"),
            Self::GroupTableFull => write!(f, "audio group table is full"),
            Self::InvalidBus(b) => write!(f, "invalid audio bus {b:?}"),
            Self::InvalidParameters(msg) => write!(f, "invalid audio parameters: {msg}"),
            Self::CommandQueueFull => write!(f, "audio play command queue is full"),
            Self::EngineShuttingDown => write!(f, "audio engine is shutting down"),
            Self::Backend(msg) => write!(f, "audio backend error: {msg}"),
        }
    }
}

impl std::error::Error for AudioError {}
