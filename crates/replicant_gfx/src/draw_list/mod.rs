//! 3-Tier Draw List abstractions for Replicant.
//!
//! - **Tier 1 (`high_level`)**: Scene-semantic [`HighLevelDrawList`], [`DrawEntry`],
//!   [`DrawListShard`], and [`FrameDrawLists`] (zero RHI handles).
//! - **Compiler (`compiler`)**: [`DrawListCompiler`], [`MeshResolver`], [`MaterialResolver`],
//!   and the [`PacketCache`] cross-frame caching seam.
//! - **Tier 2 (`compiled`)**: Immutable, sorted, RHI-handle-only [`CompiledDrawList`]
//!   that replays into `replicant_rhi::RenderPassEncoder` with redundant-state filtering.

pub mod compiled;
pub mod compiler;
pub mod high_level;

pub use compiled::{
    ByteSlice, CompiledDrawList, CompiledDrawListBuilder, CompiledDrawListStats, DrawCommand,
    DrawPacket, IndexBufferBinding, MAX_VERTEX_STREAMS, ReplayStats, SortKey, VertexStreamBinding,
};
pub use compiler::{
    AssetEpoch, CachedPacket, CompileOptions, CompiledFrameDrawLists, DrawListCompiler,
    MaterialResolver, MeshResolver, NoOpPacketCache, PacketCache, ResolvedMaterial, ResolvedMesh,
    SortPolicy,
};
pub use high_level::{
    CacheId, DrawEntry, DrawListShard, DrawMobility, DrawPhase, DrawPhaseMask, FrameDrawLists,
    HighLevelDrawList, MaterialId, MaterialTag, MeshId, MeshTag, ViewId,
};
