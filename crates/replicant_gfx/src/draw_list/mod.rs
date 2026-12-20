//! Layered Draw List abstractions for Replicant.
//!
//! - **Tier 2 (`compiled`)**: Immutable, sorted, RHI-handle-only [`CompiledDrawList`]
//!   that replays into `replicant_rhi::RenderPassEncoder` with redundant-state filtering.
//! - **Tier 1 (`high_level`)** & **`compiler`** *(Milestone 3)*: Scene-semantic
//!   `HighLevelDrawList` and `DrawListCompiler` bridging assets to `CompiledDrawList`.

pub mod compiled;

pub use compiled::{
    ByteSlice, CompiledDrawList, CompiledDrawListBuilder, CompiledDrawListStats, DrawCommand,
    DrawPacket, IndexBufferBinding, MAX_VERTEX_STREAMS, ReplayStats, SortKey, VertexStreamBinding,
};
