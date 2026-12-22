//! CPU mesh containers, procedural primitive generators, and GPU [`MeshRegistry`].
//!
//! - [`MeshData`], [`SubmeshRange`], [`Aabb`], and [`pack_indices`]: CPU geometry payloads.
//! - [`primitives`]: right-handed CCW procedural generators (`unit_cube`, `quad`, `plane`, `uv_sphere`).
//! - [`MeshRegistry`]: concrete `Send + Sync` [`crate::draw_list::MeshResolver`] owning uploaded
//!   GPU vertex/index `BufferId`s with deferred retirement.

pub mod bvh4;
pub mod frustum;
pub mod mesh_data;
pub mod mesh_registry;
pub mod primitives;

pub use bvh4::{
    BVH4_EMPTY_CHILD, BVH4_LEAF_FLAG, Bvh4FrontierTask, Bvh4Input, Bvh4Node, Bvh4TraversalStats,
    ClusteredBvh4, SPATIAL_CLUSTER_SIZE, SoaAabb4, SpatialCluster, morton_3d_10bit,
};
pub use frustum::{Frustum, FrustumIntersection, FrustumSoa, FrustumSoaResult};
pub use mesh_data::{Aabb, MeshData, SubmeshRange, pack_indices};
pub use mesh_registry::MeshRegistry;

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use replicant_rhi::{BufferId, IndexFormat, TextureFormat};

    use super::*;
    use crate::draw_list::{
        DrawCommand, DrawEntry, DrawListCompiler, DrawPhase, DrawPhaseMask, FrameDrawLists,
        MeshResolver, NoOpPacketCache, ViewId,
    };
    use crate::material::{
        FrameInstanceBufferPool, InstanceData, MaterialDesc, MaterialPushConstants,
        MaterialRegistry, PhaseTargetTable, PipelineRegistry, ShaderLibrary, VertexLayoutRegistry,
        instanced_mesh_vertex_layouts, vertex_layout_hash,
    };
    use crate::{GraphicsConfig, GraphicsEngine, ViewportDrawConfig, record_viewport_draw_lists_pass};

    fn assert_outward_ccw_winding(mesh: &MeshData) {
        let indices = mesh.indices.as_ref().expect("primitive must be indexed");
        assert_eq!(indices.len() % 3, 0);
        for tri in indices.chunks_exact(3) {
            let v0 = mesh.vertices[tri[0] as usize];
            let v1 = mesh.vertices[tri[1] as usize];
            let v2 = mesh.vertices[tri[2] as usize];

            let p0 = Vec3::from_array(v0.position);
            let p1 = Vec3::from_array(v1.position);
            let p2 = Vec3::from_array(v2.position);
            let face_n = (p1 - p0).cross(p2 - p0);
            let avg_n = (Vec3::from_array(v0.normal)
                + Vec3::from_array(v1.normal)
                + Vec3::from_array(v2.normal))
                / 3.0;
            assert!(
                face_n.dot(avg_n) > 0.0,
                "triangle {:?} winding disagrees with vertex normals (dot={})",
                tri,
                face_n.dot(avg_n)
            );
        }
    }

    #[test]
    fn procedural_primitives_have_valid_bounds_and_outward_ccw_winding() {
        let cube = primitives::unit_cube();
        assert_eq!(cube.vertex_count(), 24);
        assert_eq!(cube.index_count(), 36);
        assert_eq!(cube.bounds.min, Vec3::splat(-0.5));
        assert_eq!(cube.bounds.max, Vec3::splat(0.5));
        assert_outward_ccw_winding(&cube);

        let q = primitives::quad(2.0, 4.0);
        assert_eq!(q.vertex_count(), 4);
        assert_eq!(q.index_count(), 6);
        assert_eq!(q.bounds.min, Vec3::new(-1.0, -2.0, 0.0));
        assert_eq!(q.bounds.max, Vec3::new(1.0, 2.0, 0.0));
        assert_outward_ccw_winding(&q);

        let p = primitives::plane(10.0, 6.0);
        assert_eq!(p.vertex_count(), 4);
        assert_eq!(p.index_count(), 6);
        assert_eq!(p.bounds.min, Vec3::new(-5.0, 0.0, -3.0));
        assert_eq!(p.bounds.max, Vec3::new(5.0, 0.0, 3.0));
        assert_outward_ccw_winding(&p);

        let sphere = primitives::uv_sphere(1.0, 16, 12);
        assert!(sphere.vertex_count() > 0);
        assert!(sphere.index_count() > 0);
        assert!(sphere.bounds.is_valid());
        assert_outward_ccw_winding(&sphere);

        let teapot = primitives::utah_teapot_2026(1.0);
        assert_eq!(teapot.vertex_count(), 10_676);
        assert_eq!(teapot.index_count(), 20_196 * 3);
        assert!(teapot.bounds.is_valid());
        let height = teapot.bounds.max.y - teapot.bounds.min.y;
        assert!((height - 1.0).abs() < 1e-3, "expected unit height, got {height}");
        assert_outward_ccw_winding(&teapot);
    }

    #[test]
    fn mesh_registry_resolves_external_meshes_and_instance_stream() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<MeshRegistry>();

        let layout_hash = vertex_layout_hash(&instanced_mesh_vertex_layouts());
        let mut reg = MeshRegistry::new();
        let vb = BufferId::new(10, 1);
        let ib = BufferId::new(11, 1);
        let inst_buf = BufferId::new(12, 1);

        let mesh_id = reg.register_external(
            vb,
            Some(ib),
            vec![SubmeshRange::new(0, 36, 0)],
            Aabb::new(Vec3::splat(-0.5), Vec3::splat(0.5)),
            layout_hash,
        );

        let resolved_no_inst = reg.resolve_mesh(mesh_id, 0).expect("mesh must resolve");
        assert_eq!(resolved_no_inst.vertex_streams[0].unwrap().buffer, vb);
        assert!(resolved_no_inst.vertex_streams[1].is_none());
        assert_eq!(resolved_no_inst.index_buffer.unwrap().buffer, ib);
        assert_eq!(
            resolved_no_inst.index_buffer.unwrap().format,
            IndexFormat::Uint32
        );
        assert_eq!(
            resolved_no_inst.draw_template,
            DrawCommand::Indexed {
                index_count: 36,
                instance_count: 1,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            }
        );
        assert!(reg.resolve_mesh(mesh_id, 1).is_none());

        // Per-submesh bounds fall back to mesh-level bounds when SubmeshRange::bounds is EMPTY,
        // and return tight submesh bounds when explicitly set.
        assert_eq!(
            reg.submesh_bounds(mesh_id, 0),
            Some(Aabb::new(Vec3::splat(-0.5), Vec3::splat(0.5)))
        );
        let tight_a = Aabb::new(Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 1.0));
        let tight_b = Aabb::new(Vec3::new(10.0, 0.0, 0.0), Vec3::new(11.0, 1.0, 1.0));
        let multi_id = reg.register_external(
            vb,
            Some(ib),
            vec![
                SubmeshRange::new(0, 18, 0).with_bounds(tight_a),
                SubmeshRange::new(18, 18, 0).with_bounds(tight_b),
            ],
            Aabb::new(Vec3::new(-1.0, 0.0, 0.0), Vec3::new(11.0, 1.0, 1.0)),
            layout_hash,
        );
        assert_eq!(reg.submesh_bounds(multi_id, 0), Some(tight_a));
        assert_eq!(reg.submesh_bounds(multi_id, 1), Some(tight_b));
        assert_eq!(reg.submesh_bounds(multi_id, 2), None);

        let epoch_before = reg.global_epoch();
        let bounds_epoch_before = reg.bounds_epoch();
        reg.set_instance_stream(Some(crate::draw_list::VertexStreamBinding {
            slot: 1,
            buffer: inst_buf,
            offset: 0,
        }));
        assert!(reg.global_epoch() > epoch_before);
        assert_eq!(reg.bounds_epoch(), bounds_epoch_before);
        let resolved_with_inst = reg.resolve_mesh(mesh_id, 0).unwrap();
        assert_eq!(resolved_with_inst.vertex_streams[1].unwrap().buffer, inst_buf);

        // Registering another mesh bumps both global_epoch and bounds_epoch.
        let _extra = reg.register_external(
            vb,
            None,
            vec![SubmeshRange::new(0, 6, 0)],
            Aabb::new(Vec3::ZERO, Vec3::ONE),
            layout_hash,
        );
        assert!(reg.bounds_epoch() > bounds_epoch_before);
    }

    #[test]
    fn headless_mesh_registry_uploads_cube_and_renders_offscreen() {
        let config = GraphicsConfig {
            application_name: "replicant_gfx_mesh_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        };
        let Ok(mut engine) = GraphicsEngine::new(config) else {
            return;
        };

        let mut shaders = ShaderLibrary::new();
        let mut pipelines = PipelineRegistry::new();
        let mut layouts = VertexLayoutRegistry::new();
        let mut materials = MaterialRegistry::new();
        let mut meshes = MeshRegistry::new();

        let program = pipelines.register_builtin_mesh_unlit_program(&mut shaders);
        let layout_hash = layouts.register_instanced_mesh_default();
        let targets = PhaseTargetTable::for_viewport(
            TextureFormat::Rgba8Unorm,
            Some(TextureFormat::Depth32Float),
        );

        let mat = materials.create_material(
            MaterialDesc::new(program)
                .with_label("cube_mat")
                .with_phases(DrawPhaseMask::OPAQUE)
                .with_material_push_constants(MaterialPushConstants::default()),
        );
        materials
            .prepare_material_for_layout(
                mat,
                layout_hash,
                &mut engine,
                &mut pipelines,
                &mut shaders,
                &layouts,
                &targets,
            )
            .expect("prepare material");

        let mut inst_pool =
            FrameInstanceBufferPool::new(&mut engine, 1, 16, Some("mesh_test_instances"))
                .expect("create instance pool");
        let binding = inst_pool
            .upload_next(&mut engine, &[InstanceData::identity()])
            .expect("upload instance");
        meshes.set_instance_stream(Some(binding));

        let cube_id = meshes
            .upload_mesh(&mut engine, &primitives::unit_cube(), layout_hash)
            .expect("upload unit cube");

        let mut frame = FrameDrawLists::new();
        frame.list_mut(ViewId(0), DrawPhase::Opaque).push(
            DrawEntry::new(cube_id, mat)
                .with_instances(0, 1)
                .with_depth(0.5),
        );

        let compiled = DrawListCompiler::compile_frame(
            &frame,
            &meshes,
            &materials,
            &NoOpPacketCache,
            meshes.global_epoch().max(materials.global_epoch()),
        );
        assert_eq!(compiled.get(ViewId(0), DrawPhase::Opaque).unwrap().len(), 1);

        let draw_cfg = ViewportDrawConfig {
            view: ViewId(0),
            clear_color: [0.05, 0.05, 0.08, 1.0],
            phases: &[DrawPhase::Opaque],
            depth_format: Some(TextureFormat::Depth32Float),
        };

        engine
            .execute_frame(|graph| {
                let color =
                    graph.create_color_target("offscreen", 256, 256, TextureFormat::Rgba8Unorm);
                record_viewport_draw_lists_pass(graph, color, (256, 256), &compiled, &draw_cfg);
            })
            .expect("execute cube draw frame");

        meshes.retire_all(&mut engine).expect("retire meshes");
        inst_pool.retire(&mut engine).expect("retire instance pool");
        pipelines.invalidate_all(&mut engine).expect("retire pipelines");
        shaders.retire_all(&mut engine).expect("retire shaders");
        engine.wait_idle().expect("wait idle");
    }
}
