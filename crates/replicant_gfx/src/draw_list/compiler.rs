use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::sync::Arc;

use cerberus::scheduler::TaskPool;
use replicant_rhi::{PipelineId, PushConstantBytes};

use super::compiled::{
    CompiledDrawList, CompiledDrawListBuilder, DrawCommand, DrawPacket, IndexBufferBinding,
    MAX_VERTEX_STREAMS, SortKey, VertexStreamBinding,
};
use super::high_level::{
    CacheId, DrawEntry, DrawMobility, DrawPhase, FrameDrawLists, HighLevelDrawList, MaterialId,
    MeshId, ViewId,
};

/// Monotonic invalidation token incremented whenever meshes, materials, or shaders change.
/// Used by cross-frame [`PacketCache`] implementations to validate cached packets in O(1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct AssetEpoch(pub u64);

/// GPU geometry data resolved from `(MeshId, submesh)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedMesh {
    pub vertex_streams: [Option<VertexStreamBinding>; MAX_VERTEX_STREAMS],
    pub index_buffer: Option<IndexBufferBinding>,
    /// Template draw command; `first_instance` and `instance_count` are populated from `DrawEntry`
    /// for `NonIndexed` and `Indexed` variants.
    pub draw_template: DrawCommand,
    /// Hash of vertex input layout used for pipeline variant lookup.
    pub vertex_layout_hash: u64,
    /// Compact key used for `SortKey` mesh grouping.
    pub sort_id: u8,
    pub epoch: AssetEpoch,
}

/// GPU pipeline & bindless material push-constant data resolved from
/// `(MaterialId, DrawPhase, vertex_layout_hash)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedMaterial<'a> {
    pub pipeline: PipelineId,
    pub pipeline_sort_id: u16,
    pub material_sort_id: u16,
    /// Bindless material / shader push-constant payload (must be `<= MAX_PUSH_CONSTANT_BYTES`).
    pub push_constants: &'a [u8],
    pub epoch: AssetEpoch,
}

/// Read-only asset lookup interface resolving engine [`MeshId`]s to GPU buffer bindings.
pub trait MeshResolver: Sync {
    fn resolve_mesh(&self, mesh: MeshId, submesh: u16) -> Option<ResolvedMesh>;
}

/// Read-only asset lookup interface resolving engine [`MaterialId`]s to GPU pipelines and
/// bindless push-constant payloads for a given [`DrawPhase`] and vertex layout.
pub trait MaterialResolver: Sync {
    fn resolve_material(
        &self,
        material: MaterialId,
        phase: DrawPhase,
        vertex_layout_hash: u64,
    ) -> Option<ResolvedMaterial<'_>>;
}

/// Self-contained cached draw packet valid across frames.
///
/// Stores push constants inline in [`PushConstantBytes`] (rather than a per-frame arena
/// `ByteSlice`) so cached packets carry no dangling offsets across frame boundaries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CachedPacket {
    pub packet: DrawPacket,
    pub push_constants: PushConstantBytes,
    pub pipeline_sort_id: u16,
    pub material_sort_id: u16,
    pub mesh_sort_id: u8,
    pub mesh_epoch: AssetEpoch,
    pub material_epoch: AssetEpoch,
}

/// Extension seam for cross-frame static draw packet caching.
///
/// - Default: [`NoOpPacketCache`] (per-frame compilation, zero overhead).
/// - Future (Milestone 5): `StaticDrawPacketCache` keyed by `(CacheId, DrawPhase)`, validated
///   against [`AssetEpoch`] so shader hot-reload or mesh streaming invalidates cleanly.
pub trait PacketCache: Sync {
    fn lookup(
        &self,
        cache_id: CacheId,
        phase: DrawPhase,
        expected_epoch: AssetEpoch,
    ) -> Option<CachedPacket>;

    fn store(&self, _cache_id: CacheId, _phase: DrawPhase, _packet: CachedPacket) {}
}

/// Default pass-through cache that performs no cross-frame caching.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoOpPacketCache;

impl PacketCache for NoOpPacketCache {
    #[inline]
    fn lookup(&self, _: CacheId, _: DrawPhase, _: AssetEpoch) -> Option<CachedPacket> {
        None
    }
}

/// Ordering strategy applied when building [`SortKey`]s from [`DrawEntry`] items.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortPolicy {
    OpaqueFrontToBack,
    TransparentBackToFront,
    OverlayOrder,
}

impl DrawPhase {
    #[inline]
    #[must_use]
    pub const fn default_sort_policy(self) -> SortPolicy {
        match self {
            DrawPhase::DepthPrepass
            | DrawPhase::Shadow
            | DrawPhase::Opaque
            | DrawPhase::AlphaMask => SortPolicy::OpaqueFrontToBack,
            DrawPhase::Transparent => SortPolicy::TransparentBackToFront,
            DrawPhase::Overlay => SortPolicy::OverlayOrder,
        }
    }

    #[inline]
    #[must_use]
    pub const fn default_merge_adjacent_instances(self) -> bool {
        matches!(
            self,
            DrawPhase::DepthPrepass
                | DrawPhase::Shadow
                | DrawPhase::Opaque
                | DrawPhase::AlphaMask
        )
    }
}

/// Per-list compilation configuration for [`DrawListCompiler::compile_one`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileOptions {
    pub sort_policy: SortPolicy,
    pub merge_adjacent_instances: bool,
    pub global_asset_epoch: AssetEpoch,
}

impl CompileOptions {
    #[inline]
    #[must_use]
    pub const fn for_phase(phase: DrawPhase, global_asset_epoch: AssetEpoch) -> Self {
        Self {
            sort_policy: phase.default_sort_policy(),
            merge_adjacent_instances: phase.default_merge_adjacent_instances(),
            global_asset_epoch,
        }
    }
}

/// Immutable per-frame map of compiled Tier 2 draw lists stored as a `Send + Sync` ECS resource.
#[derive(Debug, Default)]
pub struct CompiledFrameDrawLists {
    lists: HashMap<(ViewId, DrawPhase), Arc<CompiledDrawList>>,
}

impl CompiledFrameDrawLists {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub fn get(&self, view: ViewId, phase: DrawPhase) -> Option<Arc<CompiledDrawList>> {
        self.lists.get(&(view, phase)).map(Arc::clone)
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.lists.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lists.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = ((ViewId, DrawPhase), &Arc<CompiledDrawList>)> {
        self.lists.iter().map(|(&k, v)| (k, v))
    }
}

/// Stateless compiler lowering Tier 1 [`HighLevelDrawList`]s into Tier 2 [`CompiledDrawList`]s.
pub struct DrawListCompiler;

impl DrawListCompiler {
    /// Compiles a single `(ViewId, DrawPhase)` list from Tier 1 to Tier 2.
    #[must_use]
    pub fn compile_one<M, Mat, C>(
        input: &HighLevelDrawList,
        phase: DrawPhase,
        meshes: &M,
        materials: &Mat,
        cache: &C,
        options: CompileOptions,
    ) -> CompiledDrawList
    where
        M: MeshResolver,
        Mat: MaterialResolver,
        C: PacketCache,
    {
        let mut builder = CompiledDrawListBuilder::with_capacity(input.len(), input.len() * 16);

        for (order_idx, entry) in input.entries().iter().enumerate() {
            let can_cache =
                entry.mobility == DrawMobility::StaticCacheable && entry.cache_id.is_some();

            if can_cache
                && let Some(cached) =
                    cache.lookup(entry.cache_id, phase, options.global_asset_epoch)
            {
                let mut packet = cached.packet;
                packet.push_constants =
                    builder.alloc_push_constants(cached.push_constants.as_slice());
                packet.command = apply_entry_instances(packet.command, entry);
                let key = build_sort_key(
                    options.sort_policy,
                    entry,
                    order_idx as u32,
                    cached.pipeline_sort_id,
                    cached.material_sort_id,
                    cached.mesh_sort_id,
                );
                builder.push(key, packet);
                continue;
            }

            let Some(mesh) = meshes.resolve_mesh(entry.mesh, entry.submesh) else {
                continue;
            };
            let Some(material) =
                materials.resolve_material(entry.material, phase, mesh.vertex_layout_hash)
            else {
                continue;
            };

            let push_slice = builder.alloc_push_constants(material.push_constants);
            let command = apply_entry_instances(mesh.draw_template, entry);
            let packet = DrawPacket {
                pipeline: material.pipeline,
                vertex_streams: mesh.vertex_streams,
                index_buffer: mesh.index_buffer,
                viewport: None,
                scissor: None,
                push_constants: push_slice,
                command,
            };

            if can_cache {
                cache.store(
                    entry.cache_id,
                    phase,
                    CachedPacket {
                        packet,
                        push_constants: PushConstantBytes::new(material.push_constants),
                        pipeline_sort_id: material.pipeline_sort_id,
                        material_sort_id: material.material_sort_id,
                        mesh_sort_id: mesh.sort_id,
                        mesh_epoch: mesh.epoch,
                        material_epoch: material.epoch,
                    },
                );
            }

            let key = build_sort_key(
                options.sort_policy,
                entry,
                order_idx as u32,
                material.pipeline_sort_id,
                material.material_sort_id,
                mesh.sort_id,
            );
            builder.push(key, packet);
        }

        builder.finish(options.merge_adjacent_instances)
    }

    /// Compiles all non-empty `(ViewId, DrawPhase)` lists in `frame` serially.
    #[must_use]
    pub fn compile_frame<M, Mat, C>(
        frame: &FrameDrawLists,
        meshes: &M,
        materials: &Mat,
        cache: &C,
        global_asset_epoch: AssetEpoch,
    ) -> CompiledFrameDrawLists
    where
        M: MeshResolver,
        Mat: MaterialResolver,
        C: PacketCache,
    {
        let mut lists = HashMap::new();
        for ((view, phase), input) in frame.iter() {
            if input.is_empty() {
                continue;
            }
            let options = CompileOptions::for_phase(phase, global_asset_epoch);
            let compiled = Self::compile_one(input, phase, meshes, materials, cache, options);
            lists.insert((view, phase), Arc::new(compiled));
        }
        CompiledFrameDrawLists { lists }
    }

    /// Compiles all non-empty `(ViewId, DrawPhase)` lists in `frame` concurrently across
    /// the shared Cerberus [`TaskPool`] (safe both at top-level and nested inside a `Schedule`).
    #[must_use]
    pub fn compile_frame_parallel<M, Mat, C>(
        frame: &FrameDrawLists,
        meshes: &M,
        materials: &Mat,
        cache: &C,
        pool: &TaskPool,
        global_asset_epoch: AssetEpoch,
    ) -> CompiledFrameDrawLists
    where
        M: MeshResolver,
        Mat: MaterialResolver,
        C: PacketCache,
    {
        let work_items: Vec<((ViewId, DrawPhase), &HighLevelDrawList)> = frame
            .iter()
            .filter(|(_, list)| !list.is_empty())
            .collect();

        if work_items.len() <= 1 || pool.thread_count() <= 1 {
            return Self::compile_frame(frame, meshes, materials, cache, global_asset_epoch);
        }

        struct SyncOutSlot(UnsafeCell<Option<Arc<CompiledDrawList>>>);
        // SAFETY: Each index `0..work_items.len()` is written at most once by `parallel_for`.
        unsafe impl Sync for SyncOutSlot {}

        let outputs: Vec<SyncOutSlot> = (0..work_items.len())
            .map(|_| SyncOutSlot(UnsafeCell::new(None)))
            .collect();

        pool.parallel_for(work_items.len(), |idx| {
            let ((_, phase), input) = work_items[idx];
            let options = CompileOptions::for_phase(phase, global_asset_epoch);
            let compiled = Self::compile_one(input, phase, meshes, materials, cache, options);
            // SAFETY: `parallel_for` invokes each `idx` in `0..work_items.len()` exactly once.
            unsafe {
                *outputs[idx].0.get() = Some(Arc::new(compiled));
            }
        });

        let mut lists = HashMap::with_capacity(work_items.len());
        for ((key, _), slot) in work_items.into_iter().zip(outputs) {
            if let Some(compiled) = slot.0.into_inner() {
                lists.insert(key, compiled);
            }
        }
        CompiledFrameDrawLists { lists }
    }
}

#[inline]
const fn apply_entry_instances(template: DrawCommand, entry: &DrawEntry) -> DrawCommand {
    match template {
        DrawCommand::NonIndexed {
            vertex_count,
            first_vertex,
            ..
        } => DrawCommand::NonIndexed {
            vertex_count,
            instance_count: entry.instance_count,
            first_vertex,
            first_instance: entry.first_instance,
        },
        DrawCommand::Indexed {
            index_count,
            first_index,
            vertex_offset,
            ..
        } => DrawCommand::Indexed {
            index_count,
            instance_count: entry.instance_count,
            first_index,
            vertex_offset,
            first_instance: entry.first_instance,
        },
        indirect @ (DrawCommand::Indirect { .. } | DrawCommand::IndexedIndirect { .. }) => indirect,
    }
}

#[inline]
fn build_sort_key(
    policy: SortPolicy,
    entry: &DrawEntry,
    order_idx: u32,
    pipeline_sort_id: u16,
    material_sort_id: u16,
    mesh_sort_id: u8,
) -> SortKey {
    match policy {
        SortPolicy::OpaqueFrontToBack => SortKey::opaque(
            entry.layer,
            pipeline_sort_id,
            material_sort_id,
            mesh_sort_id,
            SortKey::quantize_depth_u16(entry.sort_depth),
        ),
        SortPolicy::TransparentBackToFront => SortKey::transparent(
            entry.layer,
            SortKey::quantize_depth_u24(entry.sort_depth),
            pipeline_sort_id,
            material_sort_id,
        ),
        SortPolicy::OverlayOrder => SortKey::overlay(entry.layer, order_idx),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::draw_list::DrawPhaseMask;
    use replicant_rhi::{
        Backend, BufferId, CommandEncoder, IndexFormat, RecordedCommand, RenderPassDesc,
    };

    struct MockMeshes {
        entries: HashMap<(MeshId, u16), ResolvedMesh>,
        lookups: AtomicUsize,
    }

    impl MeshResolver for MockMeshes {
        fn resolve_mesh(&self, mesh: MeshId, submesh: u16) -> Option<ResolvedMesh> {
            self.lookups.fetch_add(1, Ordering::Relaxed);
            self.entries.get(&(mesh, submesh)).copied()
        }
    }

    struct MockMaterialEntry {
        pipeline: PipelineId,
        pipeline_sort_id: u16,
        material_sort_id: u16,
        push_constants: Vec<u8>,
        epoch: AssetEpoch,
    }

    struct MockMaterials {
        entries: HashMap<(MaterialId, DrawPhase), MockMaterialEntry>,
        lookups: AtomicUsize,
    }

    impl MaterialResolver for MockMaterials {
        fn resolve_material(
            &self,
            material: MaterialId,
            phase: DrawPhase,
            _vertex_layout_hash: u64,
        ) -> Option<ResolvedMaterial<'_>> {
            self.lookups.fetch_add(1, Ordering::Relaxed);
            let entry = self.entries.get(&(material, phase))?;
            Some(ResolvedMaterial {
                pipeline: entry.pipeline,
                pipeline_sort_id: entry.pipeline_sort_id,
                material_sort_id: entry.material_sort_id,
                push_constants: entry.push_constants.as_slice(),
                epoch: entry.epoch,
            })
        }
    }

    struct StubPacketCache {
        map: Mutex<HashMap<(CacheId, DrawPhase), (AssetEpoch, CachedPacket)>>,
    }

    impl StubPacketCache {
        fn new() -> Self {
            Self {
                map: Mutex::new(HashMap::new()),
            }
        }
    }

    impl PacketCache for StubPacketCache {
        fn lookup(
            &self,
            cache_id: CacheId,
            phase: DrawPhase,
            expected_epoch: AssetEpoch,
        ) -> Option<CachedPacket> {
            let guard = self.map.lock().unwrap();
            let (stored_epoch, pkt) = guard.get(&(cache_id, phase))?;
            if *stored_epoch == expected_epoch {
                Some(*pkt)
            } else {
                None
            }
        }

        fn store(&self, cache_id: CacheId, phase: DrawPhase, packet: CachedPacket) {
            let epoch = packet.mesh_epoch.max(packet.material_epoch);
            self.map
                .lock()
                .unwrap()
                .insert((cache_id, phase), (epoch, packet));
        }
    }

    fn sample_resolvers() -> (MockMeshes, MockMaterials, MeshId, MaterialId, PipelineId, BufferId, BufferId) {
        let mesh_id = MeshId::new(1, 1);
        let mat_id = MaterialId::new(2, 1);
        let pipe_opaque = PipelineId::new(10, 1);
        let pipe_shadow = PipelineId::new(11, 1);
        let vb = BufferId::new(20, 1);
        let ib = BufferId::new(21, 1);

        let mut mesh_map = HashMap::new();
        mesh_map.insert(
            (mesh_id, 0),
            ResolvedMesh {
                vertex_streams: [
                    Some(VertexStreamBinding {
                        slot: 0,
                        buffer: vb,
                        offset: 0,
                    }),
                    None,
                    None,
                    None,
                ],
                index_buffer: Some(IndexBufferBinding {
                    buffer: ib,
                    offset: 0,
                    format: IndexFormat::Uint32,
                }),
                draw_template: DrawCommand::Indexed {
                    index_count: 36,
                    instance_count: 1,
                    first_index: 0,
                    vertex_offset: 0,
                    first_instance: 0,
                },
                vertex_layout_hash: 0xDEAD_BEEF,
                sort_id: 1,
                epoch: AssetEpoch(1),
            },
        );

        let mut mat_map = HashMap::new();
        mat_map.insert(
            (mat_id, DrawPhase::Opaque),
            MockMaterialEntry {
                pipeline: pipe_opaque,
                pipeline_sort_id: 1,
                material_sort_id: 1,
                push_constants: vec![0x01, 0x02, 0x03, 0x04],
                epoch: AssetEpoch(1),
            },
        );
        mat_map.insert(
            (mat_id, DrawPhase::Shadow),
            MockMaterialEntry {
                pipeline: pipe_shadow,
                pipeline_sort_id: 2,
                material_sort_id: 1,
                push_constants: vec![0xAA, 0xBB],
                epoch: AssetEpoch(1),
            },
        );
        mat_map.insert(
            (mat_id, DrawPhase::Transparent),
            MockMaterialEntry {
                pipeline: pipe_opaque,
                pipeline_sort_id: 1,
                material_sort_id: 2,
                push_constants: vec![0x10, 0x20],
                epoch: AssetEpoch(1),
            },
        );

        (
            MockMeshes {
                entries: mesh_map,
                lookups: AtomicUsize::new(0),
            },
            MockMaterials {
                entries: mat_map,
                lookups: AtomicUsize::new(0),
            },
            mesh_id,
            mat_id,
            pipe_opaque,
            vb,
            ib,
        )
    }

    #[test]
    fn compiles_tier1_entries_through_resolvers_to_thin_rhi_commands() {
        let (meshes, materials, mesh_id, mat_id, pipe_opaque, vb, ib) = sample_resolvers();

        let mut high_level = HighLevelDrawList::new();
        // Submit far then near; opaque policy should sort near first and merge contiguous instances.
        high_level.push(
            DrawEntry::new(mesh_id, mat_id)
                .with_instances(1, 2)
                .with_depth(0.8),
        );
        high_level.push(
            DrawEntry::new(mesh_id, mat_id)
                .with_instances(0, 1)
                .with_depth(0.2),
        );

        let compiled = DrawListCompiler::compile_one(
            &high_level,
            DrawPhase::Opaque,
            &meshes,
            &materials,
            &NoOpPacketCache,
            CompileOptions::for_phase(DrawPhase::Opaque, AssetEpoch(1)),
        );

        // Near (first_instance=0, count=1) followed by Far (first_instance=1, count=2) -> merged into 0..3.
        assert_eq!(compiled.stats().input_draws, 2);
        assert_eq!(compiled.stats().emitted_draws, 1);
        assert_eq!(compiled.stats().merged_instances, 1);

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
                RecordedCommand::SetPipeline(pipe_opaque),
                RecordedCommand::BindVertexBuffer {
                    slot: 0,
                    buffer: vb,
                    offset: 0,
                },
                RecordedCommand::BindIndexBuffer {
                    buffer: ib,
                    offset: 0,
                    format: IndexFormat::Uint32,
                },
                RecordedCommand::SetPushConstants(PushConstantBytes::new(&[0x01, 0x02, 0x03, 0x04])),
                RecordedCommand::DrawIndexed {
                    index_count: 36,
                    instance_count: 3,
                    first_index: 0,
                    vertex_offset: 0,
                    first_instance: 0,
                },
                RecordedCommand::EndRenderPass,
            ]
        );
    }

    #[test]
    fn parallel_frame_compilation_matches_serial_identically() {
        let (meshes, materials, mesh_id, mat_id, _, _, _) = sample_resolvers();

        let mut frame = FrameDrawLists::new();
        for view_idx in 0..3 {
            let view = ViewId(view_idx);
            frame.submit_masked(
                view,
                DrawPhaseMask::OPAQUE | DrawPhaseMask::SHADOW | DrawPhaseMask::TRANSPARENT,
                DrawEntry::new(mesh_id, mat_id)
                    .with_instances(0, 1)
                    .with_depth(0.75),
            );
            frame.submit_masked(
                view,
                DrawPhaseMask::OPAQUE | DrawPhaseMask::TRANSPARENT,
                DrawEntry::new(mesh_id, mat_id)
                    .with_instances(5, 2)
                    .with_depth(0.25),
            );
        }

        let serial = DrawListCompiler::compile_frame(
            &frame,
            &meshes,
            &materials,
            &NoOpPacketCache,
            AssetEpoch(1),
        );

        let pool = TaskPool::with_threads(4);
        let parallel = DrawListCompiler::compile_frame_parallel(
            &frame,
            &meshes,
            &materials,
            &NoOpPacketCache,
            &pool,
            AssetEpoch(1),
        );

        assert_eq!(serial.len(), parallel.len());
        for ((view, phase), serial_list) in serial.iter() {
            let par_list = parallel.get(view, phase).expect("missing parallel list");
            assert_eq!(serial_list.packets(), par_list.packets());
            assert_eq!(serial_list.stats(), par_list.stats());
        }
    }

    #[test]
    fn packet_cache_hit_bypasses_resolvers_and_epoch_bump_invalidates() {
        let (meshes, materials, mesh_id, mat_id, _, _, _) = sample_resolvers();
        let cache = StubPacketCache::new();

        let mut high_level = HighLevelDrawList::new();
        high_level.push(
            DrawEntry::new(mesh_id, mat_id)
                .with_cache_id(CacheId(99), DrawMobility::StaticCacheable)
                .with_instances(4, 1)
                .with_depth(0.5),
        );

        // Frame 1 (epoch 1): cache miss -> resolves once and stores.
        let frame1 = DrawListCompiler::compile_one(
            &high_level,
            DrawPhase::Opaque,
            &meshes,
            &materials,
            &cache,
            CompileOptions::for_phase(DrawPhase::Opaque, AssetEpoch(1)),
        );
        assert_eq!(meshes.lookups.load(Ordering::Relaxed), 1);
        assert_eq!(materials.lookups.load(Ordering::Relaxed), 1);

        // Frame 2 (same epoch 1): cache hit -> 0 new resolver lookups, identical push constants.
        let frame2 = DrawListCompiler::compile_one(
            &high_level,
            DrawPhase::Opaque,
            &meshes,
            &materials,
            &cache,
            CompileOptions::for_phase(DrawPhase::Opaque, AssetEpoch(1)),
        );
        assert_eq!(meshes.lookups.load(Ordering::Relaxed), 1);
        assert_eq!(materials.lookups.load(Ordering::Relaxed), 1);
        assert_eq!(frame1.packets(), frame2.packets());
        assert_eq!(
            frame1.push_constants_for(frame1.packets()[0].push_constants),
            frame2.push_constants_for(frame2.packets()[0].push_constants)
        );

        // Frame 3 (epoch bumped to 2): cache miss -> re-resolves cleanly.
        let _frame3 = DrawListCompiler::compile_one(
            &high_level,
            DrawPhase::Opaque,
            &meshes,
            &materials,
            &cache,
            CompileOptions::for_phase(DrawPhase::Opaque, AssetEpoch(2)),
        );
        assert_eq!(meshes.lookups.load(Ordering::Relaxed), 2);
        assert_eq!(materials.lookups.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn skips_unresolved_meshes_or_materials_cleanly() {
        let (meshes, materials, mesh_id, mat_id, _, _, _) = sample_resolvers();
        let mut high_level = HighLevelDrawList::new();
        high_level.push(DrawEntry::new(MeshId::new(999, 1), mat_id));
        high_level.push(DrawEntry::new(mesh_id, MaterialId::new(999, 1)));
        high_level.push(DrawEntry::new(mesh_id, mat_id));

        let compiled = DrawListCompiler::compile_one(
            &high_level,
            DrawPhase::Opaque,
            &meshes,
            &materials,
            &NoOpPacketCache,
            CompileOptions::for_phase(DrawPhase::Opaque, AssetEpoch(1)),
        );
        assert_eq!(compiled.len(), 1);
    }
}
