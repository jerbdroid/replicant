//! End-to-end example demonstrating Replicant's 3-Tier Draw List pipeline integrated
//! with `EngineRuntime` and Cerberus parallel scheduling.
//!
//! Pipeline stages (all worker-eligible, 0 main-thread systems):
//! 1. `clear_draw_lists_system` — clears Tier 1 `FrameDrawLists` (retaining capacity).
//! 2. `extract_world_scene_system` — extracts multi-view, multi-phase `DrawEntry` items
//!    (zero RHI handles) using `DrawListShard` + `DrawPhaseMask`.
//! 3. `compile_draw_lists_system` — runs `DrawListCompiler::compile_frame_parallel` on `TaskPool`
//!    to produce sorted, instance-merged Tier 2 `CompiledDrawList`s.
//! 4. `replay_draw_lists_system` — lowers `CompiledDrawList`s into thin Tier 3 RHI
//!    `CommandBuffer`s via `RenderPassEncoder` state caching.
//!
//! Run with Cargo:
//!   cargo run --example draw_list_pipeline
//!
//! Run with Bazel:
//!   bazel run //:draw_list_pipeline_example

use std::collections::HashMap;
use std::sync::Arc;

use replicant::cerberus::scheduler::{Res, ResMut, TaskPool};
use replicant::gfx::{
    AssetEpoch, CacheId, CompiledFrameDrawLists, DrawCommand, DrawEntry, DrawListCompiler,
    DrawListShard, DrawMobility, DrawPhase, DrawPhaseMask, FrameDrawLists, IndexBufferBinding,
    IndexFormat, MaterialId, MaterialResolver, MeshId, MeshResolver, NoOpPacketCache, ReplayStats,
    ResolvedMaterial, ResolvedMesh, VertexStreamBinding, ViewId,
};
use replicant::rhi::{Backend, BufferId, CommandEncoder, PipelineId, RenderPassDesc};
use replicant::{EngineRuntime, EngineTraceSink, clear_draw_lists_system};

const MAIN_VIEW: ViewId = ViewId(0);
const SHADOW_CASCADE_0: ViewId = ViewId(1);

struct DemoMeshRegistry {
    meshes: HashMap<(MeshId, u16), ResolvedMesh>,
}

impl DemoMeshRegistry {
    fn new() -> (Self, MeshId, MeshId) {
        let cube_mesh = MeshId::new(1, 1);
        let quad_mesh = MeshId::new(2, 1);

        let mut meshes = HashMap::new();
        meshes.insert(
            (cube_mesh, 0),
            ResolvedMesh {
                vertex_streams: [
                    Some(VertexStreamBinding {
                        slot: 0,
                        buffer: BufferId::new(100, 1),
                        offset: 0,
                    }),
                    None,
                    None,
                    None,
                ],
                index_buffer: Some(IndexBufferBinding {
                    buffer: BufferId::new(101, 1),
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
                vertex_layout_hash: 0x01,
                sort_id: 1,
                epoch: AssetEpoch(1),
            },
        );
        meshes.insert(
            (quad_mesh, 0),
            ResolvedMesh {
                vertex_streams: [
                    Some(VertexStreamBinding {
                        slot: 0,
                        buffer: BufferId::new(200, 1),
                        offset: 0,
                    }),
                    None,
                    None,
                    None,
                ],
                index_buffer: None,
                draw_template: DrawCommand::NonIndexed {
                    vertex_count: 6,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                vertex_layout_hash: 0x02,
                sort_id: 2,
                epoch: AssetEpoch(1),
            },
        );

        (Self { meshes }, cube_mesh, quad_mesh)
    }
}

impl MeshResolver for DemoMeshRegistry {
    fn resolve_mesh(&self, mesh: MeshId, submesh: u16) -> Option<ResolvedMesh> {
        self.meshes.get(&(mesh, submesh)).copied()
    }
}

struct DemoMaterialEntry {
    pipeline: PipelineId,
    pipeline_sort_id: u16,
    material_sort_id: u16,
    push_constants: Vec<u8>,
    epoch: AssetEpoch,
}

struct DemoMaterialRegistry {
    materials: HashMap<(MaterialId, DrawPhase), DemoMaterialEntry>,
}

impl DemoMaterialRegistry {
    fn new() -> (Self, MaterialId, MaterialId, MaterialId) {
        let opaque_pbr = MaterialId::new(10, 1);
        let glass_trans = MaterialId::new(11, 1);
        let hud_overlay = MaterialId::new(12, 1);

        let mut materials = HashMap::new();
        materials.insert(
            (opaque_pbr, DrawPhase::Opaque),
            DemoMaterialEntry {
                pipeline: PipelineId::new(1, 1),
                pipeline_sort_id: 1,
                material_sort_id: 10,
                push_constants: 10u32.to_le_bytes().to_vec(),
                epoch: AssetEpoch(1),
            },
        );
        materials.insert(
            (opaque_pbr, DrawPhase::Shadow),
            DemoMaterialEntry {
                pipeline: PipelineId::new(2, 1),
                pipeline_sort_id: 2,
                material_sort_id: 10,
                push_constants: 10u32.to_le_bytes().to_vec(),
                epoch: AssetEpoch(1),
            },
        );
        materials.insert(
            (glass_trans, DrawPhase::Transparent),
            DemoMaterialEntry {
                pipeline: PipelineId::new(3, 1),
                pipeline_sort_id: 3,
                material_sort_id: 11,
                push_constants: 11u32.to_le_bytes().to_vec(),
                epoch: AssetEpoch(1),
            },
        );
        materials.insert(
            (hud_overlay, DrawPhase::Overlay),
            DemoMaterialEntry {
                pipeline: PipelineId::new(4, 1),
                pipeline_sort_id: 4,
                material_sort_id: 12,
                push_constants: 12u32.to_le_bytes().to_vec(),
                epoch: AssetEpoch(1),
            },
        );

        (Self { materials }, opaque_pbr, glass_trans, hud_overlay)
    }
}

impl MaterialResolver for DemoMaterialRegistry {
    fn resolve_material(
        &self,
        material: MaterialId,
        phase: DrawPhase,
        _vertex_layout_hash: u64,
    ) -> Option<ResolvedMaterial<'_>> {
        let entry = self.materials.get(&(material, phase))?;
        Some(ResolvedMaterial {
            pipeline: entry.pipeline,
            pipeline_sort_id: entry.pipeline_sort_id,
            material_sort_id: entry.material_sort_id,
            push_constants: entry.push_constants.as_slice(),
            epoch: entry.epoch,
        })
    }
}

struct DemoSceneAssets {
    cube_mesh: MeshId,
    quad_mesh: MeshId,
    opaque_pbr: MaterialId,
    glass_trans: MaterialId,
    hud_overlay: MaterialId,
}

#[derive(Default)]
struct FrameReplayReport {
    total_rhi_commands: usize,
    pass_summaries: Vec<(ViewId, DrawPhase, u32, u32, u32, ReplayStats)>,
}

fn extract_world_scene_system(assets: Res<DemoSceneAssets>, mut frame: ResMut<FrameDrawLists>) {
    // 1. Extract opaque cubes via a thread-local DrawListShard (contiguous instances merge!).
    let mut opaque_shard = DrawListShard::with_capacity(8);
    for i in 0..8u32 {
        let depth = 0.1 + (i as f32) * 0.1;
        opaque_shard.push(
            DrawEntry::new(assets.cube_mesh, assets.opaque_pbr)
                .with_cache_id(CacheId(1000 + u64::from(i)), DrawMobility::StaticCacheable)
                .with_instances(i, 1)
                .with_depth(depth),
        );
    }
    frame
        .list_mut(MAIN_VIEW, DrawPhase::Opaque)
        .append_shard(&mut opaque_shard);

    // 2. Submit shadow casters into Shadow Cascade 0 via DrawPhaseMask.
    for i in 0..4u32 {
        frame.submit_masked(
            SHADOW_CASCADE_0,
            DrawPhaseMask::SHADOW,
            DrawEntry::new(assets.cube_mesh, assets.opaque_pbr)
                .with_instances(i, 1)
                .with_depth(0.2 + (i as f32) * 0.15),
        );
    }

    // 3. Submit transparent glass quads (will be sorted back-to-front).
    for (idx, depth) in [(0, 0.25f32), (1, 0.90), (2, 0.55)] {
        frame.list_mut(MAIN_VIEW, DrawPhase::Transparent).push(
            DrawEntry::new(assets.quad_mesh, assets.glass_trans)
                .with_instances(idx, 1)
                .with_depth(depth),
        );
    }

    // 4. Submit HUD overlay quads (preserves explicit submission order).
    for i in 0..2u32 {
        frame.list_mut(MAIN_VIEW, DrawPhase::Overlay).push(
            DrawEntry::new(assets.quad_mesh, assets.hud_overlay)
                .with_layer(1)
                .with_instances(i, 1),
        );
    }
}

fn compile_draw_lists_system(
    high_level: Res<FrameDrawLists>,
    meshes: Res<DemoMeshRegistry>,
    materials: Res<DemoMaterialRegistry>,
    pool: Res<TaskPool>,
    mut compiled: ResMut<CompiledFrameDrawLists>,
) {
    *compiled = DrawListCompiler::compile_frame_parallel(
        &high_level,
        &*meshes,
        &*materials,
        &NoOpPacketCache,
        &pool,
        AssetEpoch(1),
    );
}

fn replay_draw_lists_system(
    compiled: Res<CompiledFrameDrawLists>,
    mut report: ResMut<FrameReplayReport>,
) {
    report.total_rhi_commands = 0;
    report.pass_summaries.clear();

    let mut ordered_passes: Vec<_> = compiled.iter().collect();
    ordered_passes.sort_by_key(|((view, phase), _)| (*view, *phase));

    for ((view, phase), list) in ordered_passes {
        let mut encoder = CommandEncoder::new(Backend::Vulkan);
        let replay_stats = {
            let mut rpass = encoder.begin_render_pass(RenderPassDesc {
                label: Some(format!("view_{}_{phase:?}", view.0)),
                ..RenderPassDesc::default()
            });
            list.replay(&mut rpass)
        };
        let cb = encoder.finish();
        report.total_rhi_commands += cb.recorded_commands().len();
        let st = list.stats();
        report.pass_summaries.push((
            view,
            phase,
            st.input_draws,
            st.emitted_draws,
            st.merged_instances,
            replay_stats,
        ));
    }
}

fn main() {
    let trace_sink = Arc::new(EngineTraceSink::new(false));
    let mut runtime = EngineRuntime::with_trace_sink(Some(4), trace_sink.clone());

    let (mesh_registry, cube_mesh, quad_mesh) = DemoMeshRegistry::new();
    let (material_registry, opaque_pbr, glass_trans, hud_overlay) = DemoMaterialRegistry::new();

    runtime.world_mut().insert_resource(mesh_registry);
    runtime.world_mut().insert_resource(material_registry);
    runtime.world_mut().insert_resource(DemoSceneAssets {
        cube_mesh,
        quad_mesh,
        opaque_pbr,
        glass_trans,
        hud_overlay,
    });
    runtime
        .world_mut()
        .insert_resource(FrameReplayReport::default());

    let mut builder = runtime.schedule_builder("draw_list_pipeline_frame");
    let clear = builder.add_system(clear_draw_lists_system);
    let extract = builder.add_system(extract_world_scene_system);
    let compile = builder.add_system(compile_draw_lists_system);
    let replay = builder.add_system(replay_draw_lists_system);

    builder
        .before(clear, extract)
        .before(extract, compile)
        .before(compile, replay);

    let mut schedule = builder.build().expect("build draw list schedule");
    println!(
        "Built 3-tier Draw List schedule ({} worker thread(s), main-thread systems: {}).",
        runtime.pool().thread_count(),
        schedule.main_thread_system_count()
    );

    for _ in 0..3 {
        runtime.step(&mut schedule).expect("step draw list frame");
    }

    let report = runtime.world().resource::<FrameReplayReport>().unwrap();
    println!(
        "\nLowered {} passes into {} thin RHI commands:",
        report.pass_summaries.len(),
        report.total_rhi_commands
    );
    for (view, phase, input, emitted, merged, rs) in &report.pass_summaries {
        println!(
            "  View({}) {:<12?} | Tier1->Tier2: {} -> {} draw(s) (merged {}) | RHI binds: pipe={}, vb={}, ib={}, pc={}",
            view.0,
            phase,
            input,
            emitted,
            merged,
            rs.pipeline_binds,
            rs.vertex_buffer_binds,
            rs.index_buffer_binds,
            rs.push_constant_updates,
        );
    }

    println!("\n{}", trace_sink.format_summary());
}
