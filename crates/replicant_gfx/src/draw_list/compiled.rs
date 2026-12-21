use replicant_rhi::{
    BufferId, IndexFormat, MAX_PUSH_CONSTANT_BYTES, PipelineId, RenderPassEncoder, ScissorRect,
    Viewport,
};

/// Maximum number of concurrent vertex buffer streams tracked per [`DrawPacket`].
pub const MAX_VERTEX_STREAMS: usize = 4;

/// 64-bit sortable key ordering draws within a single render pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SortKey(pub u64);

impl SortKey {
    /// Minimizes pipeline/material/mesh state switches and renders front-to-back for early-Z.
    ///
    /// Bit layout (MSB -> LSB):
    /// - `[63..56]` `layer`        (8 bits)
    /// - `[55..40]` `pipeline_key` (16 bits)
    /// - `[39..24]` `material_key` (16 bits)
    /// - `[23..16]` `mesh_key`     (8 bits)
    /// - `[15..0]`  `depth_near`   (16 bits, ascending)
    #[inline]
    #[must_use]
    pub const fn opaque(
        layer: u8,
        pipeline_key: u16,
        material_key: u16,
        mesh_key: u8,
        depth_u16: u16,
    ) -> Self {
        Self(
            ((layer as u64) << 56)
                | ((pipeline_key as u64) << 40)
                | ((material_key as u64) << 24)
                | ((mesh_key as u64) << 16)
                | (depth_u16 as u64),
        )
    }

    /// Strict back-to-front ordering for alpha-blended geometry.
    ///
    /// Bit layout (MSB -> LSB):
    /// - `[63..56]` `layer`        (8 bits)
    /// - `[55..32]` `~depth_far`   (24 bits, inverted so farther draws sort first)
    /// - `[31..16]` `pipeline_key` (16 bits)
    /// - `[15..0]`  `material_key` (16 bits)
    #[inline]
    #[must_use]
    pub const fn transparent(
        layer: u8,
        depth_u24: u32,
        pipeline_key: u16,
        material_key: u16,
    ) -> Self {
        let inverted_depth = (!depth_u24) & 0x00FF_FFFF;
        Self(
            ((layer as u64) << 56)
                | ((inverted_depth as u64) << 32)
                | ((pipeline_key as u64) << 16)
                | (material_key as u64),
        )
    }

    /// Preserves explicit submission order within a UI/overlay layer.
    #[inline]
    #[must_use]
    pub const fn overlay(layer: u8, order: u32) -> Self {
        Self(((layer as u64) << 56) | (order as u64))
    }

    /// Quantizes normalized depth `depth_01` in `[0.0, 1.0]` to `u16`.
    #[inline]
    #[must_use]
    pub fn quantize_depth_u16(depth_01: f32) -> u16 {
        (depth_01.clamp(0.0, 1.0) * 65_535.0).round() as u16
    }

    /// Quantizes normalized depth `depth_01` in `[0.0, 1.0]` to a 24-bit unsigned integer.
    #[inline]
    #[must_use]
    pub fn quantize_depth_u24(depth_01: f32) -> u32 {
        (depth_01.clamp(0.0, 1.0) * 16_777_215.0).round() as u32
    }
}

/// Vertex buffer stream bound at a specific input slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VertexStreamBinding {
    pub slot: u32,
    pub buffer: BufferId,
    pub offset: u64,
}

/// Index buffer binding with explicit index element format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IndexBufferBinding {
    pub buffer: BufferId,
    pub offset: u64,
    pub format: IndexFormat,
}

/// Low-level draw invocation stored inside a [`DrawPacket`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DrawCommand {
    NonIndexed {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    Indexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    Indirect {
        buffer: BufferId,
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    IndexedIndirect {
        buffer: BufferId,
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
}

/// Offset/length slice into [`CompiledDrawList`]'s contiguous push-constant byte arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ByteSlice {
    pub offset: u32,
    pub len: u16,
}

impl ByteSlice {
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

/// Self-contained, RHI-handle-only draw packet ready for sorting and replay.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawPacket {
    pub pipeline: PipelineId,
    pub vertex_streams: [Option<VertexStreamBinding>; MAX_VERTEX_STREAMS],
    pub index_buffer: Option<IndexBufferBinding>,
    pub viewport: Option<Viewport>,
    pub scissor: Option<ScissorRect>,
    pub push_constants: ByteSlice,
    pub command: DrawCommand,
}

impl DrawPacket {
    #[inline]
    #[must_use]
    pub const fn new(pipeline: PipelineId, command: DrawCommand) -> Self {
        Self {
            pipeline,
            vertex_streams: [None; MAX_VERTEX_STREAMS],
            index_buffer: None,
            viewport: None,
            scissor: None,
            push_constants: ByteSlice { offset: 0, len: 0 },
            command,
        }
    }

    #[inline]
    #[must_use]
    pub fn with_vertex_stream(mut self, stream_index: usize, binding: VertexStreamBinding) -> Self {
        assert!(
            stream_index < MAX_VERTEX_STREAMS,
            "stream_index {stream_index} exceeds MAX_VERTEX_STREAMS ({MAX_VERTEX_STREAMS})"
        );
        self.vertex_streams[stream_index] = Some(binding);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_index_buffer(mut self, binding: IndexBufferBinding) -> Self {
        self.index_buffer = Some(binding);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_viewport(mut self, viewport: Viewport) -> Self {
        self.viewport = Some(viewport);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_scissor(mut self, scissor: ScissorRect) -> Self {
        self.scissor = Some(scissor);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_push_constants(mut self, slice: ByteSlice) -> Self {
        self.push_constants = slice;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SortEntry {
    key: SortKey,
    packet_index: u32,
}

/// Compilation telemetry for profiling and Cerberus `TaskGraph` weighting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompiledDrawListStats {
    pub input_draws: u32,
    pub emitted_draws: u32,
    pub merged_instances: u32,
    pub push_constant_bytes: u32,
}

/// Command emission counts produced by [`CompiledDrawList::replay`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReplayStats {
    pub draws: u32,
    pub pipeline_binds: u32,
    pub vertex_buffer_binds: u32,
    pub index_buffer_binds: u32,
    pub viewport_updates: u32,
    pub scissor_updates: u32,
    pub push_constant_updates: u32,
}

/// Mutable Tier 2 builder that collects [`DrawPacket`]s, sorts them by [`SortKey`],
/// optionally merges adjacent compatible instanced draws, and freezes an immutable
/// [`CompiledDrawList`].
#[derive(Debug, Default)]
pub struct CompiledDrawListBuilder {
    sort_entries: Vec<SortEntry>,
    packets: Vec<DrawPacket>,
    push_constants: Vec<u8>,
}

impl CompiledDrawListBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_capacity(packet_capacity: usize, push_constant_bytes: usize) -> Self {
        Self {
            sort_entries: Vec::with_capacity(packet_capacity),
            packets: Vec::with_capacity(packet_capacity),
            push_constants: Vec::with_capacity(push_constant_bytes),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.sort_entries.clear();
        self.packets.clear();
        self.push_constants.clear();
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.packets.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.packets.is_empty()
    }

    /// Appends push-constant bytes into the contiguous arena and returns a [`ByteSlice`].
    ///
    /// # Panics
    /// Panics if `bytes.len() > MAX_PUSH_CONSTANT_BYTES` (128 bytes).
    pub fn alloc_push_constants(&mut self, bytes: &[u8]) -> ByteSlice {
        assert!(
            bytes.len() <= MAX_PUSH_CONSTANT_BYTES,
            "push constant payload length {} exceeds MAX_PUSH_CONSTANT_BYTES ({})",
            bytes.len(),
            MAX_PUSH_CONSTANT_BYTES
        );
        if bytes.is_empty() {
            return ByteSlice::default();
        }
        let offset = u32::try_from(self.push_constants.len())
            .expect("push constant arena exceeded u32::MAX bytes");
        self.push_constants.extend_from_slice(bytes);
        ByteSlice {
            offset,
            len: bytes.len() as u16,
        }
    }

    /// Pushes a draw packet with its associated [`SortKey`].
    #[inline]
    pub fn push(&mut self, key: SortKey, packet: DrawPacket) {
        let packet_index =
            u32::try_from(self.packets.len()).expect("draw packet count exceeded u32::MAX");
        self.packets.push(packet);
        self.sort_entries.push(SortEntry { key, packet_index });
    }

    /// Sorts entries by [`SortKey`], optionally merges adjacent compatible instanced draws,
    /// and freezes into an immutable, `Send + Sync` [`CompiledDrawList`].
    #[must_use]
    pub fn finish(mut self, merge_adjacent_instances: bool) -> CompiledDrawList {
        self.sort_entries.sort_unstable_by_key(|e| e.key);
        let input_draws = self.sort_entries.len() as u32;

        let mut sorted_packets = Vec::with_capacity(self.sort_entries.len());
        let mut merged_instances = 0u32;

        for entry in &self.sort_entries {
            let pkt = self.packets[entry.packet_index as usize];
            if merge_adjacent_instances
                && let Some(prev) = sorted_packets.last_mut()
                && try_merge_packets(prev, &pkt, &self.push_constants)
            {
                merged_instances += 1;
                continue;
            }
            sorted_packets.push(pkt);
        }

        let stats = CompiledDrawListStats {
            input_draws,
            emitted_draws: sorted_packets.len() as u32,
            merged_instances,
            push_constant_bytes: self.push_constants.len() as u32,
        };

        CompiledDrawList {
            packets: sorted_packets,
            push_constants: self.push_constants,
            stats,
        }
    }
}

fn slice_bytes(arena: &[u8], slice: ByteSlice) -> &[u8] {
    if slice.len == 0 {
        return &[];
    }
    let start = slice.offset as usize;
    let end = start + slice.len as usize;
    &arena[start..end]
}

fn try_merge_packets(prev: &mut DrawPacket, next: &DrawPacket, arena: &[u8]) -> bool {
    if prev.pipeline != next.pipeline
        || prev.vertex_streams != next.vertex_streams
        || prev.index_buffer != next.index_buffer
        || prev.viewport != next.viewport
        || prev.scissor != next.scissor
        || slice_bytes(arena, prev.push_constants) != slice_bytes(arena, next.push_constants)
    {
        return false;
    }

    match (&mut prev.command, next.command) {
        (
            DrawCommand::NonIndexed {
                vertex_count: p_vc,
                instance_count: p_ic,
                first_vertex: p_fv,
                first_instance: p_fi,
            },
            DrawCommand::NonIndexed {
                vertex_count: n_vc,
                instance_count: n_ic,
                first_vertex: n_fv,
                first_instance: n_fi,
            },
        ) if *p_vc == n_vc
            && *p_fv == n_fv
            && p_fi.checked_add(*p_ic) == Some(n_fi)
            && p_ic.checked_add(n_ic).is_some() =>
        {
            *p_ic += n_ic;
            true
        }
        (
            DrawCommand::Indexed {
                index_count: p_idx,
                instance_count: p_ic,
                first_index: p_fi_idx,
                vertex_offset: p_vo,
                first_instance: p_fi,
            },
            DrawCommand::Indexed {
                index_count: n_idx,
                instance_count: n_ic,
                first_index: n_fi_idx,
                vertex_offset: n_vo,
                first_instance: n_fi,
            },
        ) if *p_idx == n_idx
            && *p_fi_idx == n_fi_idx
            && *p_vo == n_vo
            && p_fi.checked_add(*p_ic) == Some(n_fi)
            && p_ic.checked_add(n_ic).is_some() =>
        {
            *p_ic += n_ic;
            true
        }
        _ => false,
    }
}

#[derive(Default)]
struct RenderPassStateCache<'a> {
    pipeline: Option<PipelineId>,
    vertex_streams: [Option<VertexStreamBinding>; MAX_VERTEX_STREAMS],
    index_buffer: Option<IndexBufferBinding>,
    viewport: Option<Viewport>,
    scissor: Option<ScissorRect>,
    last_push_constants: Option<&'a [u8]>,
}

/// Immutable, sorted, `Send + Sync` Tier 2 draw list ready to be shared via
/// `Arc<CompiledDrawList>` into `RenderGraph` pass closures and replayed into a thin
/// `replicant_rhi::RenderPassEncoder`.
#[derive(Debug, Default)]
pub struct CompiledDrawList {
    packets: Vec<DrawPacket>,
    push_constants: Vec<u8>,
    stats: CompiledDrawListStats,
}

impl CompiledDrawList {
    #[inline]
    #[must_use]
    pub fn packets(&self) -> &[DrawPacket] {
        &self.packets
    }

    #[inline]
    #[must_use]
    pub fn push_constants_for(&self, slice: ByteSlice) -> &[u8] {
        slice_bytes(&self.push_constants, slice)
    }

    #[inline]
    #[must_use]
    pub const fn stats(&self) -> CompiledDrawListStats {
        self.stats
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.packets.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.packets.is_empty()
    }

    /// Heuristic CPU recording weight for `RenderPassBuilder::weight()` in Cerberus `TaskGraph`.
    #[inline]
    #[must_use]
    pub const fn estimated_cpu_weight(&self) -> u32 {
        20u32.saturating_add(self.stats.emitted_draws)
    }

    /// Lowers all packets into the thin RHI `RenderPassEncoder`, eliding redundant state commands.
    pub fn replay(&self, encoder: &mut RenderPassEncoder<'_>) -> ReplayStats {
        self.replay_inner(encoder, None, None)
    }

    /// Lowers all packets into the thin RHI `RenderPassEncoder`, binding `default_viewport` and
    /// `default_scissor` for any packet that does not specify an override (and restoring them
    /// after any overriding packet), while eliding redundant state commands.
    pub fn replay_with_default_viewport(
        &self,
        encoder: &mut RenderPassEncoder<'_>,
        default_viewport: Viewport,
        default_scissor: ScissorRect,
    ) -> ReplayStats {
        self.replay_inner(encoder, Some(default_viewport), Some(default_scissor))
    }

    fn replay_inner(
        &self,
        encoder: &mut RenderPassEncoder<'_>,
        default_viewport: Option<Viewport>,
        default_scissor: Option<ScissorRect>,
    ) -> ReplayStats {
        let mut cache = RenderPassStateCache::default();
        let mut stats = ReplayStats::default();

        for pkt in &self.packets {
            if cache.pipeline != Some(pkt.pipeline) {
                encoder.set_pipeline(pkt.pipeline);
                cache.pipeline = Some(pkt.pipeline);
                stats.pipeline_binds += 1;
            }

            for (i, stream) in pkt.vertex_streams.iter().enumerate() {
                if let Some(binding) = stream
                    && cache.vertex_streams[i] != Some(*binding)
                {
                    encoder.bind_vertex_buffer(binding.slot, binding.buffer, binding.offset);
                    cache.vertex_streams[i] = Some(*binding);
                    stats.vertex_buffer_binds += 1;
                }
            }

            if let Some(ib) = pkt.index_buffer
                && cache.index_buffer != Some(ib)
            {
                encoder.bind_index_buffer(ib.buffer, ib.offset, ib.format);
                cache.index_buffer = Some(ib);
                stats.index_buffer_binds += 1;
            }

            if let Some(vp) = pkt.viewport.or(default_viewport)
                && cache.viewport != Some(vp)
            {
                encoder.set_viewport(vp);
                cache.viewport = Some(vp);
                stats.viewport_updates += 1;
            }

            if let Some(rect) = pkt.scissor.or(default_scissor)
                && cache.scissor != Some(rect)
            {
                encoder.set_scissor(rect);
                cache.scissor = Some(rect);
                stats.scissor_updates += 1;
            }

            if !pkt.push_constants.is_empty() {
                let bytes = self.push_constants_for(pkt.push_constants);
                if cache.last_push_constants != Some(bytes) {
                    encoder.set_push_constants(bytes);
                    cache.last_push_constants = Some(bytes);
                    stats.push_constant_updates += 1;
                }
            }

            match pkt.command {
                DrawCommand::NonIndexed {
                    vertex_count,
                    instance_count,
                    first_vertex,
                    first_instance,
                } => encoder.draw(vertex_count, instance_count, first_vertex, first_instance),
                DrawCommand::Indexed {
                    index_count,
                    instance_count,
                    first_index,
                    vertex_offset,
                    first_instance,
                } => encoder.draw_indexed(
                    index_count,
                    instance_count,
                    first_index,
                    vertex_offset,
                    first_instance,
                ),
                DrawCommand::Indirect {
                    buffer,
                    offset,
                    draw_count,
                    stride,
                } => encoder.draw_indirect(buffer, offset, draw_count, stride),
                DrawCommand::IndexedIndirect {
                    buffer,
                    offset,
                    draw_count,
                    stride,
                } => encoder.draw_indexed_indirect(buffer, offset, draw_count, stride),
            }
            stats.draws += 1;
        }

        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use replicant_rhi::{
        Backend, CommandEncoder, PushConstantBytes, RecordedCommand, RenderPassDesc,
    };

    #[test]
    fn compiled_draw_list_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<CompiledDrawList>();
        assert_send_sync::<DrawPacket>();
        assert_send_sync::<SortKey>();
    }

    #[test]
    fn opaque_sort_key_orders_state_then_front_to_back_depth() {
        let near = SortKey::opaque(0, 1, 2, 3, SortKey::quantize_depth_u16(0.1));
        let far = SortKey::opaque(0, 1, 2, 3, SortKey::quantize_depth_u16(0.9));
        let other_pipe = SortKey::opaque(0, 2, 1, 1, SortKey::quantize_depth_u16(0.05));
        let higher_layer = SortKey::opaque(1, 0, 0, 0, 0);

        assert!(near < far);
        assert!(far < other_pipe);
        assert!(other_pipe < higher_layer);
    }

    #[test]
    fn transparent_sort_key_orders_back_to_front_within_layer() {
        let far = SortKey::transparent(0, SortKey::quantize_depth_u24(0.9), 2, 2);
        let mid = SortKey::transparent(0, SortKey::quantize_depth_u24(0.5), 1, 1);
        let near = SortKey::transparent(0, SortKey::quantize_depth_u24(0.1), 0, 0);
        let next_layer = SortKey::transparent(1, SortKey::quantize_depth_u24(1.0), 0, 0);

        assert!(far < mid);
        assert!(mid < near);
        assert!(near < next_layer);
    }

    #[test]
    fn overlay_sort_key_preserves_layer_and_order() {
        let a = SortKey::overlay(0, 1);
        let b = SortKey::overlay(0, 2);
        let c = SortKey::overlay(1, 0);
        assert!(a < b);
        assert!(b < c);
    }

    #[test]
    fn replay_deduplicates_redundant_state_commands() {
        let p0 = PipelineId::new(1, 1);
        let p1 = PipelineId::new(2, 1);
        let vb0 = BufferId::new(10, 1);
        let ib0 = BufferId::new(20, 1);
        let vp = Viewport::new(0.0, 0.0, 1920.0, 1080.0);
        let scissor = ScissorRect::new(0, 0, 1920, 1080);

        let mut builder = CompiledDrawListBuilder::new();
        let pc_a = builder.alloc_push_constants(&[1, 2, 3, 4]);
        let pc_a_dup = builder.alloc_push_constants(&[1, 2, 3, 4]);
        let pc_b = builder.alloc_push_constants(&[5, 6, 7, 8]);

        // Two draws sharing pipeline, buffers, viewport, scissor, and push-constant bytes.
        builder.push(
            SortKey::opaque(0, 1, 1, 1, 10),
            DrawPacket::new(
                p0,
                DrawCommand::Indexed {
                    index_count: 36,
                    instance_count: 1,
                    first_index: 0,
                    vertex_offset: 0,
                    first_instance: 0,
                },
            )
            .with_vertex_stream(
                0,
                VertexStreamBinding {
                    slot: 0,
                    buffer: vb0,
                    offset: 0,
                },
            )
            .with_index_buffer(IndexBufferBinding {
                buffer: ib0,
                offset: 0,
                format: IndexFormat::Uint32,
            })
            .with_viewport(vp)
            .with_scissor(scissor)
            .with_push_constants(pc_a),
        );

        builder.push(
            SortKey::opaque(0, 1, 1, 1, 20),
            DrawPacket::new(
                p0,
                DrawCommand::Indexed {
                    index_count: 36,
                    instance_count: 1,
                    first_index: 36,
                    vertex_offset: 0,
                    first_instance: 1,
                },
            )
            .with_vertex_stream(
                0,
                VertexStreamBinding {
                    slot: 0,
                    buffer: vb0,
                    offset: 0,
                },
            )
            .with_index_buffer(IndexBufferBinding {
                buffer: ib0,
                offset: 0,
                format: IndexFormat::Uint32,
            })
            .with_viewport(vp)
            .with_scissor(scissor)
            .with_push_constants(pc_a_dup),
        );

        // Third draw changes pipeline and push constants, keeps vb0/ib0/vp/scissor.
        builder.push(
            SortKey::opaque(0, 2, 1, 1, 5),
            DrawPacket::new(
                p1,
                DrawCommand::NonIndexed {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            )
            .with_vertex_stream(
                0,
                VertexStreamBinding {
                    slot: 0,
                    buffer: vb0,
                    offset: 0,
                },
            )
            .with_viewport(vp)
            .with_scissor(scissor)
            .with_push_constants(pc_b),
        );

        let compiled = builder.finish(false);
        assert_eq!(compiled.len(), 3);
        assert_eq!(compiled.estimated_cpu_weight(), 23);

        let mut encoder = CommandEncoder::new(Backend::Vulkan);
        let replay_stats = {
            let mut rpass = encoder.begin_render_pass(RenderPassDesc::default());
            compiled.replay(&mut rpass)
        };
        let cb = encoder.finish();

        assert_eq!(
            replay_stats,
            ReplayStats {
                draws: 3,
                pipeline_binds: 2,
                vertex_buffer_binds: 1,
                index_buffer_binds: 1,
                viewport_updates: 1,
                scissor_updates: 1,
                push_constant_updates: 2,
            }
        );

        assert_eq!(
            cb.recorded_commands(),
            &[
                RecordedCommand::BeginRenderPass(RenderPassDesc::default()),
                RecordedCommand::SetPipeline(p0),
                RecordedCommand::BindVertexBuffer {
                    slot: 0,
                    buffer: vb0,
                    offset: 0,
                },
                RecordedCommand::BindIndexBuffer {
                    buffer: ib0,
                    offset: 0,
                    format: IndexFormat::Uint32,
                },
                RecordedCommand::SetViewport(vp),
                RecordedCommand::SetScissor(scissor),
                RecordedCommand::SetPushConstants(PushConstantBytes::new(&[1, 2, 3, 4])),
                RecordedCommand::DrawIndexed {
                    index_count: 36,
                    instance_count: 1,
                    first_index: 0,
                    vertex_offset: 0,
                    first_instance: 0,
                },
                RecordedCommand::DrawIndexed {
                    index_count: 36,
                    instance_count: 1,
                    first_index: 36,
                    vertex_offset: 0,
                    first_instance: 1,
                },
                RecordedCommand::SetPipeline(p1),
                RecordedCommand::SetPushConstants(PushConstantBytes::new(&[5, 6, 7, 8])),
                RecordedCommand::Draw {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                RecordedCommand::EndRenderPass,
            ]
        );
    }

    #[test]
    fn merges_adjacent_compatible_instanced_draws() {
        let p0 = PipelineId::new(1, 1);
        let mut builder = CompiledDrawListBuilder::new();
        let pc = builder.alloc_push_constants(&[0x42; 8]);

        let make_pkt = |first_instance: u32, instance_count: u32| {
            DrawPacket::new(
                p0,
                DrawCommand::Indexed {
                    index_count: 24,
                    instance_count,
                    first_index: 0,
                    vertex_offset: 0,
                    first_instance,
                },
            )
            .with_push_constants(pc)
        };

        // Contiguous instances 0..2 and 2..5 -> merge into 0..5.
        builder.push(SortKey::opaque(0, 1, 1, 1, 10), make_pkt(0, 2));
        builder.push(SortKey::opaque(0, 1, 1, 1, 11), make_pkt(2, 3));
        // Non-contiguous instance 10..11 -> stays separate.
        builder.push(SortKey::opaque(0, 1, 1, 1, 12), make_pkt(10, 1));

        let compiled = builder.finish(true);
        assert_eq!(
            compiled.stats(),
            CompiledDrawListStats {
                input_draws: 3,
                emitted_draws: 2,
                merged_instances: 1,
                push_constant_bytes: 8,
            }
        );
        assert_eq!(
            compiled.packets()[0].command,
            DrawCommand::Indexed {
                index_count: 24,
                instance_count: 5,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            }
        );
        assert_eq!(
            compiled.packets()[1].command,
            DrawCommand::Indexed {
                index_count: 24,
                instance_count: 1,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 10,
            }
        );
    }

    #[test]
    fn replays_indirect_and_indexed_indirect_draws() {
        let p0 = PipelineId::new(3, 1);
        let indirect_buf = BufferId::new(40, 1);

        let mut builder = CompiledDrawListBuilder::new();
        builder.push(
            SortKey::overlay(0, 0),
            DrawPacket::new(
                p0,
                DrawCommand::Indirect {
                    buffer: indirect_buf,
                    offset: 0,
                    draw_count: 16,
                    stride: 16,
                },
            ),
        );
        builder.push(
            SortKey::overlay(0, 1),
            DrawPacket::new(
                p0,
                DrawCommand::IndexedIndirect {
                    buffer: indirect_buf,
                    offset: 512,
                    draw_count: 32,
                    stride: 20,
                },
            ),
        );

        let compiled = builder.finish(true);
        assert_eq!(compiled.stats().merged_instances, 0);

        let mut encoder = CommandEncoder::new(Backend::Vulkan);
        {
            let mut rpass = encoder.begin_render_pass(RenderPassDesc::default());
            compiled.replay(&mut rpass);
        }
        let cb = encoder.finish();
        assert_eq!(
            cb.recorded_commands(),
            &[
                RecordedCommand::BeginRenderPass(RenderPassDesc::default()),
                RecordedCommand::SetPipeline(p0),
                RecordedCommand::DrawIndirect {
                    buffer: indirect_buf,
                    offset: 0,
                    draw_count: 16,
                    stride: 16,
                },
                RecordedCommand::DrawIndexedIndirect {
                    buffer: indirect_buf,
                    offset: 512,
                    draw_count: 32,
                    stride: 20,
                },
                RecordedCommand::EndRenderPass,
            ]
        );
    }

    #[test]
    fn replay_with_default_viewport_binds_defaults_and_restores_after_override() {
        let p0 = PipelineId::new(1, 1);
        let default_vp = Viewport::new(0.0, 0.0, 1280.0, 720.0);
        let default_scissor = ScissorRect::new(0, 0, 1280, 720);
        let custom_vp = Viewport::new(10.0, 20.0, 320.0, 240.0);
        let custom_scissor = ScissorRect::new(10, 20, 320, 240);

        let mut builder = CompiledDrawListBuilder::new();
        let draw_cmd = |first_vertex| DrawCommand::NonIndexed {
            vertex_count: 3,
            instance_count: 1,
            first_vertex,
            first_instance: 0,
        };

        // Two packets using default viewport/scissor (second should deduplicate).
        builder.push(SortKey::overlay(0, 0), DrawPacket::new(p0, draw_cmd(0)));
        builder.push(SortKey::overlay(0, 1), DrawPacket::new(p0, draw_cmd(3)));
        // Third packet overrides viewport & scissor.
        builder.push(
            SortKey::overlay(0, 2),
            DrawPacket::new(p0, draw_cmd(6))
                .with_viewport(custom_vp)
                .with_scissor(custom_scissor),
        );
        // Fourth packet returns to None -> must restore default viewport & scissor.
        builder.push(SortKey::overlay(0, 3), DrawPacket::new(p0, draw_cmd(9)));

        let compiled = builder.finish(false);
        let mut encoder = CommandEncoder::new(Backend::Vulkan);
        let stats = {
            let mut rpass = encoder.begin_render_pass(RenderPassDesc::default());
            compiled.replay_with_default_viewport(&mut rpass, default_vp, default_scissor)
        };
        let cb = encoder.finish();

        assert_eq!(stats.draws, 4);
        assert_eq!(stats.pipeline_binds, 1);
        assert_eq!(stats.viewport_updates, 3);
        assert_eq!(stats.scissor_updates, 3);
        assert_eq!(
            cb.recorded_commands(),
            &[
                RecordedCommand::BeginRenderPass(RenderPassDesc::default()),
                RecordedCommand::SetPipeline(p0),
                RecordedCommand::SetViewport(default_vp),
                RecordedCommand::SetScissor(default_scissor),
                RecordedCommand::Draw {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                RecordedCommand::Draw {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 3,
                    first_instance: 0,
                },
                RecordedCommand::SetViewport(custom_vp),
                RecordedCommand::SetScissor(custom_scissor),
                RecordedCommand::Draw {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 6,
                    first_instance: 0,
                },
                RecordedCommand::SetViewport(default_vp),
                RecordedCommand::SetScissor(default_scissor),
                RecordedCommand::Draw {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 9,
                    first_instance: 0,
                },
                RecordedCommand::EndRenderPass,
            ]
        );
    }
}
