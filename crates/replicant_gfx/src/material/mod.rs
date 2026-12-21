//! Engine-level Shaders, Vertex Layouts, Pipeline Cache, and Material Registry.
//!
//! - [`ShaderAsset`] & [`ShaderLibrary`]: multi-target Slang shader assets and GPU module lifecycle.
//! - [`VertexLayoutRegistry`], [`MeshVertex`], [`InstanceData`], [`InstanceBuffer`], and
//!   [`MaterialPushConstants`]: canonical vertex/instance layouts and deterministic layout hashing.
//! - [`PhaseTargetTable`] & [`PipelineRegistry`]: Vulkan 1.3 dynamic-rendering PSO deduplication cache.
//! - [`MaterialRegistry`] & [`MaterialDesc`]: concrete [`crate::draw_list::MaterialResolver`] mapping
//!   `(MaterialId, DrawPhase, vertex_layout_hash)` to real `PipelineId`s and inline push constants.

pub mod material_registry;
pub mod pipeline_registry;
pub mod shader_library;
pub mod vertex_layout;

pub use material_registry::{MaterialDesc, MaterialRegistry};
pub use pipeline_registry::{
    CachedPipeline, PhasePipelineTemplate, PhaseTargetTable, PipelineKey, PipelineRegistry,
    ShaderProgramDesc, ShaderProgramId, ShaderProgramTag,
};
pub use shader_library::{
    BuiltinMeshPbrShaders, BuiltinMeshUnlitShaders, ShaderAsset, ShaderAssetTag, ShaderId,
    ShaderLibrary, builtin_shaders,
};
pub use vertex_layout::{
    BloomExtractPushConstants, ClusterBuildPushConstants, ClusterCullPushConstants,
    FrameInstanceBufferPool, FrameSceneLightingPool, GpuPunctualLight, InstanceBuffer,
    InstanceData, MaterialPushConstants, MeshVertex, PBR_FLAG_ALPHA_MASK,
    PBR_FLAG_OUTPUT_LINEAR_HDR, PbrMaterialPushConstants, PunctualLightType,
    SceneLightingUniforms, TonemapPushConstants, VertexLayoutRegistry, instance_buffer_layout,
    instanced_mesh_vertex_layouts, mesh_vertex_buffer_layout, pack_instances,
    pack_punctual_lights, pack_vertices, vertex_layout_hash,
};

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use cerberus::scheduler::TaskPool;
    use replicant_rhi::{
        Backend, BufferId, BufferUsage, CommandEncoder, IndexFormat, MemoryLocation, PipelineId,
        RecordedCommand, RenderPassDesc, ShaderStage, SlangTarget, TextureFormat,
    };

    use super::*;
    use crate::draw_list::{
        AssetEpoch, DrawCommand, DrawEntry, DrawListCompiler, DrawPhase, DrawPhaseMask,
        FrameDrawLists, IndexBufferBinding, MAX_VERTEX_STREAMS, MaterialResolver, MeshId,
        MeshResolver, NoOpPacketCache, ResolvedMesh, VertexStreamBinding, ViewId,
    };
    use crate::{GraphicsConfig, GraphicsEngine, ViewportDrawConfig, record_viewport_draw_lists_pass};

    const SPIRV_MAGIC: [u8; 4] = [0x03, 0x02, 0x23, 0x07];

    #[test]
    fn builtin_slang_shaders_embed_valid_spirv_binaries() {
        let unlit_vs = builtin_shaders::mesh_unlit_vs();
        let unlit_fs = builtin_shaders::mesh_unlit_fs();
        let unlit_depth_vs = builtin_shaders::mesh_unlit_depth_vs();
        let pbr_vs = builtin_shaders::mesh_pbr_vs();
        let pbr_fs = builtin_shaders::mesh_pbr_fs();
        let pbr_depth_vs = builtin_shaders::mesh_pbr_depth_vs();

        for (asset, expected_stage, expected_entry) in [
            (&unlit_vs, ShaderStage::Vertex, "vs_main"),
            (&unlit_fs, ShaderStage::Fragment, "fs_main"),
            (&unlit_depth_vs, ShaderStage::Vertex, "vs_depth"),
            (&pbr_vs, ShaderStage::Vertex, "vs_main"),
            (&pbr_fs, ShaderStage::Fragment, "fs_main"),
            (&pbr_depth_vs, ShaderStage::Vertex, "vs_depth"),
        ] {
            assert_eq!(asset.stage(), expected_stage);
            assert_eq!(asset.entry_point(), expected_entry);
            assert!(asset.supports_target(SlangTarget::Spirv));
            let bytes = asset.package().bytecode_for(Backend::Vulkan).unwrap();
            assert!(bytes.len() >= 20, "SPIR-V binary too small for {}", asset.name());
            assert_eq!(bytes.len() % 4, 0, "SPIR-V length must be a multiple of 4");
            assert_eq!(&bytes[..4], &SPIRV_MAGIC, "invalid SPIR-V magic header");
        }
    }

    #[test]
    fn vertex_layout_hash_is_deterministic_and_distinguishes_layouts() {
        let mut reg = VertexLayoutRegistry::new();
        let default_hash = reg.register_instanced_mesh_default();
        assert_eq!(default_hash, vertex_layout_hash(&instanced_mesh_vertex_layouts()));
        assert_eq!(reg.get(default_hash).unwrap().len(), 2);

        let vertex_only_hash = vertex_layout_hash(&[mesh_vertex_buffer_layout(0)]);
        let shifted_slot_hash = vertex_layout_hash(&[
            mesh_vertex_buffer_layout(0),
            instance_buffer_layout(2),
        ]);
        assert_ne!(default_hash, vertex_only_hash);
        assert_ne!(default_hash, shifted_slot_hash);
    }

    #[test]
    fn vertex_instance_and_push_constant_packing_matches_shader_strides() {
        let verts = [
            MeshVertex::from_pos_color([0.0, 0.5, 0.0], [1.0, 0.0, 0.0, 1.0]),
            MeshVertex::from_pos_color([-0.5, -0.5, 0.0], [0.0, 1.0, 0.0, 1.0]),
        ];
        assert_eq!(pack_vertices(&verts).len(), 2 * MeshVertex::STRIDE as usize);

        let instances = [
            InstanceData::identity().with_tint([1.0, 0.5, 0.25, 1.0]),
            InstanceData::identity(),
        ];
        assert_eq!(pack_instances(&instances).len(), 2 * InstanceData::STRIDE as usize);

        let pc = MaterialPushConstants::from_color([0.2, 0.4, 0.8, 1.0]);
        assert_eq!(pc.to_le_bytes().len(), MaterialPushConstants::SIZE_BYTES as usize);
        assert_eq!(pc.to_push_constants().len(), 48);
        assert_eq!(pc.albedo_texture, replicant_rhi::BindlessTextureIndex::INVALID);
        assert_eq!(pc.albedo_sampler, replicant_rhi::BindlessSamplerIndex::INVALID);

        let tex_pc = pc.with_albedo_texture(
            replicant_rhi::BindlessTextureIndex::new(5),
            replicant_rhi::BindlessSamplerIndex::new(2),
        );
        let bytes = tex_pc.to_le_bytes();
        assert_eq!(u32::from_le_bytes(bytes[32..36].try_into().unwrap()), 5);
        assert_eq!(u32::from_le_bytes(bytes[36..40].try_into().unwrap()), 2);

        let pbr_pc = PbrMaterialPushConstants::from_base_color([0.8, 0.2, 0.1, 1.0])
            .with_metallic_roughness(0.9, 0.25)
            .with_alpha_mask(0.5)
            .with_base_color_texture(
                replicant_rhi::BindlessTextureIndex::new(7),
                replicant_rhi::BindlessSamplerIndex::new(1),
            )
            .with_scene_buffer(replicant_rhi::BindlessStorageBufferIndex::new(4));
        let pbr_bytes = pbr_pc.to_le_bytes();
        assert_eq!(pbr_bytes.len(), PbrMaterialPushConstants::SIZE_BYTES as usize);
        assert_eq!(pbr_pc.to_push_constants().len(), 96);
        assert_eq!(u32::from_le_bytes(pbr_bytes[48..52].try_into().unwrap()), 7);
        assert_eq!(u32::from_le_bytes(pbr_bytes[52..56].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(pbr_bytes[88..92].try_into().unwrap()), 4);
        assert_eq!(
            u32::from_le_bytes(pbr_bytes[92..96].try_into().unwrap()),
            PBR_FLAG_ALPHA_MASK
        );

        let lighting = SceneLightingUniforms::default();
        assert_eq!(lighting.to_le_bytes().len(), SceneLightingUniforms::SIZE_BYTES as usize);
    }

    #[test]
    fn headless_pbr_pipeline_renders_offscreen_with_bindless_lighting_and_textures() {
        let config = GraphicsConfig {
            application_name: "replicant_pbr_pipeline_test".to_string(),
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
        let mut meshes = crate::MeshRegistry::new();
        let mut textures = crate::TextureRegistry::new();
        let mut samplers = crate::SamplerCache::new();

        let pbr_program = pipelines.register_builtin_mesh_pbr_program(&mut shaders);
        let layout_hash = layouts.register_instanced_mesh_default();
        let targets = PhaseTargetTable::for_viewport(
            TextureFormat::Rgba8Unorm,
            Some(TextureFormat::Depth32Float),
        );

        let white_h = textures.ensure_default_white_srgb(&mut engine).unwrap();
        let normal_h = textures.ensure_default_flat_normal(&mut engine).unwrap();
        let sampler = samplers.get_default_linear_repeat(&mut engine).unwrap();

        let mut lighting_pool =
            FrameSceneLightingPool::new(&mut engine, Some("pbr_test_lighting")).unwrap();
        let scene_buf = lighting_pool
            .upload_next(&mut engine, &SceneLightingUniforms::default())
            .unwrap();

        let pbr_pc = PbrMaterialPushConstants::from_base_color([0.9, 0.7, 0.3, 1.0])
            .with_metallic_roughness(0.8, 0.3)
            .with_base_color_texture(
                textures.bindless_index(white_h).unwrap(),
                sampler.bindless_index,
            )
            .with_normal_texture(
                textures.bindless_index(normal_h).unwrap(),
                sampler.bindless_index,
                1.0,
            )
            .with_scene_buffer(scene_buf);

        let mat_id = materials.create_material(
            MaterialDesc::new(pbr_program)
                .with_label("pbr_gold")
                .with_phases(DrawPhaseMask::OPAQUE)
                .with_pbr_push_constants(pbr_pc),
        );
        materials
            .prepare_material_for_layout(
                mat_id,
                layout_hash,
                &mut engine,
                &mut pipelines,
                &mut shaders,
                &layouts,
                &targets,
            )
            .expect("prepare PBR material");

        let cube_id = meshes
            .upload_mesh(&mut engine, &crate::primitives::unit_cube(), layout_hash)
            .expect("upload cube");
        let mut inst_pool =
            FrameInstanceBufferPool::new(&mut engine, 1, 4, Some("pbr_test_instances")).unwrap();
        let binding = inst_pool
            .upload_next(&mut engine, &[InstanceData::identity()])
            .unwrap();
        meshes.set_instance_stream(Some(binding));

        let mut frame_lists = FrameDrawLists::new();
        frame_lists
            .list_mut(ViewId(0), DrawPhase::Opaque)
            .push(DrawEntry::new(cube_id, mat_id).with_instances(0, 1));
        let pool = TaskPool::with_threads(2);
        let compiled = DrawListCompiler::compile_frame_parallel(
            &frame_lists,
            &meshes,
            &materials,
            &NoOpPacketCache,
            &pool,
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
                let color = graph.create_color_target(
                    "pbr_offscreen",
                    128,
                    128,
                    TextureFormat::Rgba8Unorm,
                );
                record_viewport_draw_lists_pass(graph, color, (128, 128), &compiled, &draw_cfg);
            })
            .expect("execute PBR render pass");

        meshes.retire_all(&mut engine).unwrap();
        textures.retire_all(&mut engine).unwrap();
        samplers.retire_all(&mut engine).unwrap();
        inst_pool.retire(&mut engine).unwrap();
        lighting_pool.retire(&mut engine).unwrap();
        pipelines.invalidate_all(&mut engine).unwrap();
        shaders.retire_all(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn material_registry_resolves_variants_push_constants_and_merges_instances() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<MaterialRegistry>();
        assert_send_sync::<VertexLayoutRegistry>();
        assert_send_sync::<PhaseTargetTable>();

        let layout_hash = vertex_layout_hash(&instanced_mesh_vertex_layouts());
        let program = ShaderProgramId::new(0, 1);

        let mut materials = MaterialRegistry::new();
        let pc_red = MaterialPushConstants::from_color([1.0, 0.2, 0.2, 1.0]);
        let mat_red = materials.create_material(
            MaterialDesc::new(program)
                .with_label("red")
                .with_phases(DrawPhaseMask::OPAQUE | DrawPhaseMask::DEPTH_PREPASS)
                .with_material_push_constants(pc_red),
        );

        let pipe_opaque = PipelineId::new(10, 1);
        let pipe_depth = PipelineId::new(11, 1);
        assert!(materials.bind_variant(
            mat_red,
            DrawPhase::Opaque,
            layout_hash,
            CachedPipeline {
                id: pipe_opaque,
                sort_id: 1,
                push_constant_bytes: MaterialPushConstants::SIZE_BYTES,
            },
        ));
        assert!(materials.bind_variant(
            mat_red,
            DrawPhase::DepthPrepass,
            layout_hash,
            CachedPipeline {
                id: pipe_depth,
                sort_id: 2,
                push_constant_bytes: 0,
            },
        ));

        // Depth-only phase must omit push constants when pipeline push_constant_bytes == 0.
        let resolved_depth = materials
            .resolve_material(mat_red, DrawPhase::DepthPrepass, layout_hash)
            .expect("depth variant must resolve");
        assert_eq!(resolved_depth.pipeline, pipe_depth);
        assert!(resolved_depth.push_constants.is_empty());

        // Opaque phase must return the material's 32-byte push constants.
        let resolved_opaque = materials
            .resolve_material(mat_red, DrawPhase::Opaque, layout_hash)
            .expect("opaque variant must resolve");
        assert_eq!(resolved_opaque.pipeline, pipe_opaque);
        assert_eq!(resolved_opaque.push_constants, &pc_red.to_le_bytes());

        // Epoch increments on push-constant update.
        let epoch_before = materials.material_epoch(mat_red).unwrap();
        assert!(materials.set_material_push_constants(
            mat_red,
            MaterialPushConstants::from_color([0.1, 0.9, 0.1, 1.0]),
        ));
        assert!(materials.material_epoch(mat_red).unwrap() > epoch_before);

        // Compile through DrawListCompiler::compile_frame_parallel with slot 0 + slot 1 streams.
        struct TestMeshes(HashMap<(MeshId, u16), ResolvedMesh>);
        impl MeshResolver for TestMeshes {
            fn resolve_mesh(&self, mesh: MeshId, submesh: u16) -> Option<ResolvedMesh> {
                self.0.get(&(mesh, submesh)).copied()
            }
        }

        let mesh_id = MeshId::new(1, 1);
        let vb = BufferId::new(1, 1);
        let inst_buf = BufferId::new(2, 1);
        let ib = BufferId::new(3, 1);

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
                    Some(VertexStreamBinding {
                        slot: 1,
                        buffer: inst_buf,
                        offset: 0,
                    }),
                    None,
                    None,
                ],
                index_buffer: Some(IndexBufferBinding {
                    buffer: ib,
                    offset: 0,
                    format: IndexFormat::Uint32,
                }),
                draw_template: DrawCommand::Indexed {
                    index_count: 3,
                    instance_count: 1,
                    first_index: 0,
                    vertex_offset: 0,
                    first_instance: 0,
                },
                vertex_layout_hash: layout_hash,
                sort_id: 1,
                epoch: AssetEpoch(1),
            },
        );
        let meshes = TestMeshes(mesh_map);

        let mut frame = FrameDrawLists::new();
        for i in 0..4u32 {
            frame.submit_masked(
                ViewId(0),
                DrawPhaseMask::OPAQUE | DrawPhaseMask::DEPTH_PREPASS,
                DrawEntry::new(mesh_id, mat_red)
                    .with_instances(i, 1)
                    .with_depth(0.1 * (i + 1) as f32),
            );
        }

        let pool = TaskPool::with_threads(2);
        let compiled = DrawListCompiler::compile_frame_parallel(
            &frame,
            &meshes,
            &materials,
            &NoOpPacketCache,
            &pool,
            materials.global_epoch(),
        );

        let opaque_list = compiled.get(ViewId(0), DrawPhase::Opaque).unwrap();
        assert_eq!(opaque_list.stats().input_draws, 4);
        assert_eq!(opaque_list.stats().emitted_draws, 1);
        assert_eq!(opaque_list.stats().merged_instances, 3);

        let mut enc = CommandEncoder::new(Backend::Vulkan);
        {
            let mut rpass = enc.begin_render_pass(RenderPassDesc::default());
            opaque_list.replay(&mut rpass);
        }
        let cb = enc.finish();
        assert!(cb.recorded_commands().iter().any(|cmd| matches!(
            cmd,
            RecordedCommand::DrawIndexed {
                index_count: 3,
                instance_count: 4,
                first_instance: 0,
                ..
            }
        )));
    }

    #[test]
    fn headless_slang_shaders_material_registry_and_instanced_draw() {
        let config = GraphicsConfig {
            application_name: "replicant_gfx_material_test".to_string(),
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

        let program = pipelines.register_builtin_mesh_unlit_program(&mut shaders);
        let layout_hash = layouts.register_instanced_mesh_default();
        let targets = PhaseTargetTable::for_viewport(
            TextureFormat::Rgba8Unorm,
            Some(TextureFormat::Depth32Float),
        );

        let mat_red = materials.create_material(
            MaterialDesc::new(program)
                .with_label("unlit_red")
                .with_phases(DrawPhaseMask::OPAQUE | DrawPhaseMask::DEPTH_PREPASS)
                .with_material_push_constants(MaterialPushConstants::from_color([
                    1.0, 0.2, 0.2, 1.0,
                ])),
        );
        let mat_blue = materials.create_material(
            MaterialDesc::new(program)
                .with_label("unlit_blue")
                .with_phases(DrawPhaseMask::OPAQUE)
                .with_material_push_constants(MaterialPushConstants::from_color([
                    0.2, 0.4, 1.0, 1.0,
                ])),
        );

        let red_prepared = materials
            .prepare_material_for_layout(
                mat_red,
                layout_hash,
                &mut engine,
                &mut pipelines,
                &mut shaders,
                &layouts,
                &targets,
            )
            .expect("prepare red material");
        assert_eq!(red_prepared, 2);

        let blue_prepared = materials
            .prepare_material_for_layout(
                mat_blue,
                layout_hash,
                &mut engine,
                &mut pipelines,
                &mut shaders,
                &layouts,
                &targets,
            )
            .expect("prepare blue material");
        assert_eq!(blue_prepared, 1);

        // Red and Blue share identical PSO state for Opaque, so PipelineRegistry deduplicates them
        // (1 Opaque PSO + 1 DepthPrepass PSO = 2 total cached pipelines).
        assert_eq!(pipelines.cached_pipeline_count(), 2);
        let res_red = materials
            .resolve_material(mat_red, DrawPhase::Opaque, layout_hash)
            .unwrap();
        let res_blue = materials
            .resolve_material(mat_blue, DrawPhase::Opaque, layout_hash)
            .unwrap();
        assert_eq!(res_red.pipeline, res_blue.pipeline);
        assert_ne!(res_red.push_constants, res_blue.push_constants);

        // Upload triangle vertices (slot 0) and 4 per-instance transforms (slot 1).
        let tri_verts = [
            MeshVertex::from_pos_color([0.0, 0.5, 0.0], [1.0, 1.0, 1.0, 1.0]),
            MeshVertex::from_pos_color([-0.5, -0.5, 0.0], [1.0, 1.0, 1.0, 1.0]),
            MeshVertex::from_pos_color([0.5, -0.5, 0.0], [1.0, 1.0, 1.0, 1.0]),
        ];
        let vb = engine
            .create_buffer_with_data(
                Some("tri_vb".to_string()),
                BufferUsage::VERTEX,
                MemoryLocation::GpuOnly,
                &pack_vertices(&tri_verts),
            )
            .expect("upload triangle vertex buffer");

        let inst_buffer = InstanceBuffer::new(&mut engine, 1, 4, Some("tri_instances".to_string()))
            .expect("create instance buffer");
        inst_buffer
            .write(
                &mut engine,
                &[
                    InstanceData::identity().with_tint([1.0, 1.0, 1.0, 1.0]),
                    InstanceData::identity().with_tint([0.8, 0.8, 0.8, 1.0]),
                    InstanceData::identity().with_tint([0.6, 0.6, 0.6, 1.0]),
                    InstanceData::identity().with_tint([0.4, 0.4, 0.4, 1.0]),
                ],
            )
            .expect("write instance data");

        struct SingleTriMesh {
            resolved: ResolvedMesh,
        }
        impl MeshResolver for SingleTriMesh {
            fn resolve_mesh(&self, _mesh: MeshId, _submesh: u16) -> Option<ResolvedMesh> {
                Some(self.resolved)
            }
        }

        let mut streams = [None; MAX_VERTEX_STREAMS];
        streams[0] = Some(VertexStreamBinding {
            slot: 0,
            buffer: vb,
            offset: 0,
        });
        streams[1] = Some(inst_buffer.binding());

        let meshes = SingleTriMesh {
            resolved: ResolvedMesh {
                vertex_streams: streams,
                index_buffer: None,
                draw_template: DrawCommand::NonIndexed {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                vertex_layout_hash: layout_hash,
                sort_id: 1,
                epoch: AssetEpoch(1),
            },
        };

        let mut frame = FrameDrawLists::new();
        frame.list_mut(ViewId(0), DrawPhase::Opaque).push(
            DrawEntry::new(MeshId::new(1, 1), mat_red)
                .with_instances(0, 2)
                .with_depth(0.2),
        );
        frame.list_mut(ViewId(0), DrawPhase::Opaque).push(
            DrawEntry::new(MeshId::new(1, 1), mat_blue)
                .with_instances(2, 2)
                .with_depth(0.5),
        );

        let compiled = DrawListCompiler::compile_frame(
            &frame,
            &meshes,
            &materials,
            &NoOpPacketCache,
            materials.global_epoch(),
        );

        let draw_cfg = ViewportDrawConfig {
            view: ViewId(0),
            clear_color: [0.05, 0.05, 0.08, 1.0],
            phases: &[DrawPhase::Opaque],
            depth_format: Some(TextureFormat::Depth32Float),
        };

        engine
            .execute_frame(|graph| {
                let color = graph.create_color_target("offscreen", 256, 256, TextureFormat::Rgba8Unorm);
                record_viewport_draw_lists_pass(graph, color, (256, 256), &compiled, &draw_cfg);
            })
            .expect("execute instanced draw frame");

        engine.retire_buffer(vb).expect("retire vb");
        inst_buffer.retire(&mut engine).expect("retire instance buffer");
        pipelines.invalidate_all(&mut engine).expect("retire pipelines");
        shaders.retire_all(&mut engine).expect("retire shaders");
        engine.wait_idle().expect("wait idle");
    }

    #[test]
    fn headless_bindless_textured_and_fallback_mesh_draw_with_validation() {
        use replicant_rhi::{SamplerDesc, TextureDesc, TextureUsage};

        let config = GraphicsConfig {
            application_name: "replicant_gfx_bindless_e2e_test".to_string(),
            enable_validation: true,
            ..GraphicsConfig::default()
        };
        let Ok(mut engine) = GraphicsEngine::new(config) else {
            return;
        };
        if engine.bindless_capacities().max_sampled_textures == 0 {
            return;
        }

        // Upload a 16x16 mipmapped checkerboard texture and create a sampler.
        let width = 16u32;
        let height = 16u32;
        let mut pixels = vec![0u8; (width * height * 4) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 4) as usize;
                let bright = ((x / 4 + y / 4) % 2) == 0;
                pixels[idx..idx + 4].copy_from_slice(if bright {
                    &[255, 255, 255, 255]
                } else {
                    &[40, 120, 220, 255]
                });
            }
        }
        let albedo_tex = engine
            .create_texture_with_data(
                TextureDesc {
                    label: Some("checker_albedo".to_string()),
                    width,
                    height,
                    depth_or_array_layers: 1,
                    mip_levels: 5,
                    format: TextureFormat::Rgba8UnormSrgb,
                    usage: TextureUsage::SAMPLED,
                    dimension: replicant_rhi::TextureDimension::D2,
                },
                &pixels,
                true,
            )
            .expect("upload checkerboard texture with mipmaps");
        let tex_idx = engine
            .texture_bindless_index(albedo_tex)
            .unwrap()
            .expect("albedo texture must have a bindless index");

        let sampler = engine
            .create_sampler(&SamplerDesc::anisotropic_repeat(8.0).with_label("checker_sampler"))
            .expect("create anisotropic sampler");
        let smp_idx = engine
            .sampler_bindless_index(sampler)
            .expect("sampler must have a bindless index");

        let mut shaders = ShaderLibrary::new();
        let mut pipelines = PipelineRegistry::new();
        let mut layouts = VertexLayoutRegistry::new();
        let mut materials = MaterialRegistry::new();

        let program = pipelines.register_builtin_mesh_unlit_program(&mut shaders);
        let layout_hash = layouts.register_instanced_mesh_default();
        let targets = PhaseTargetTable::for_viewport(
            TextureFormat::Rgba8Unorm,
            Some(TextureFormat::Depth32Float),
        );

        let mat_textured = materials.create_material(
            MaterialDesc::new(program)
                .with_label("textured_checker")
                .with_phases(DrawPhaseMask::OPAQUE)
                .with_material_push_constants(
                    MaterialPushConstants::default().with_albedo_texture(tex_idx, smp_idx),
                ),
        );
        let mat_untextured = materials.create_material(
            MaterialDesc::new(program)
                .with_label("untextured_fallback")
                .with_phases(DrawPhaseMask::OPAQUE)
                .with_material_push_constants(MaterialPushConstants::from_color([
                    0.9, 0.3, 0.2, 1.0,
                ])),
        );

        materials
            .prepare_material_for_layout(
                mat_textured,
                layout_hash,
                &mut engine,
                &mut pipelines,
                &mut shaders,
                &layouts,
                &targets,
            )
            .expect("prepare textured material");
        materials
            .prepare_material_for_layout(
                mat_untextured,
                layout_hash,
                &mut engine,
                &mut pipelines,
                &mut shaders,
                &layouts,
                &targets,
            )
            .expect("prepare untextured material");

        let quad_verts = [
            MeshVertex::new([-0.5, -0.5, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0], [1.0; 4]),
            MeshVertex::new([0.5, -0.5, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0], [1.0; 4]),
            MeshVertex::new([0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0], [1.0; 4]),
            MeshVertex::new([-0.5, -0.5, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0], [1.0; 4]),
            MeshVertex::new([0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0], [1.0; 4]),
            MeshVertex::new([-0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0], [1.0; 4]),
        ];
        let vb = engine
            .create_buffer_with_data(
                Some("quad_vb".to_string()),
                BufferUsage::VERTEX,
                MemoryLocation::GpuOnly,
                &pack_vertices(&quad_verts),
            )
            .expect("upload quad vertex buffer");

        let inst_buffer = InstanceBuffer::new(&mut engine, 1, 2, Some("quad_instances".to_string()))
            .expect("create instance buffer");
        inst_buffer
            .write(
                &mut engine,
                &[
                    InstanceData::identity(),
                    InstanceData::identity().with_tint([0.8, 0.9, 1.0, 1.0]),
                ],
            )
            .expect("write instance data");

        struct QuadMesh {
            resolved: ResolvedMesh,
        }
        impl MeshResolver for QuadMesh {
            fn resolve_mesh(&self, _mesh: MeshId, _submesh: u16) -> Option<ResolvedMesh> {
                Some(self.resolved)
            }
        }

        let mut streams = [None; MAX_VERTEX_STREAMS];
        streams[0] = Some(VertexStreamBinding {
            slot: 0,
            buffer: vb,
            offset: 0,
        });
        streams[1] = Some(inst_buffer.binding());

        let meshes = QuadMesh {
            resolved: ResolvedMesh {
                vertex_streams: streams,
                index_buffer: None,
                draw_template: DrawCommand::NonIndexed {
                    vertex_count: 6,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                vertex_layout_hash: layout_hash,
                sort_id: 1,
                epoch: AssetEpoch(1),
            },
        };

        let mut frame = FrameDrawLists::new();
        frame.list_mut(ViewId(0), DrawPhase::Opaque).push(
            DrawEntry::new(MeshId::new(1, 1), mat_textured)
                .with_instances(0, 1)
                .with_depth(0.2),
        );
        frame.list_mut(ViewId(0), DrawPhase::Opaque).push(
            DrawEntry::new(MeshId::new(1, 1), mat_untextured)
                .with_instances(1, 1)
                .with_depth(0.5),
        );

        let compiled = DrawListCompiler::compile_frame(
            &frame,
            &meshes,
            &materials,
            &NoOpPacketCache,
            materials.global_epoch(),
        );

        let draw_cfg = ViewportDrawConfig {
            view: ViewId(0),
            clear_color: [0.02, 0.02, 0.04, 1.0],
            phases: &[DrawPhase::Opaque],
            depth_format: Some(TextureFormat::Depth32Float),
        };

        engine
            .execute_frame(|graph| {
                let color =
                    graph.create_color_target("bindless_offscreen", 128, 128, TextureFormat::Rgba8Unorm);
                record_viewport_draw_lists_pass(graph, color, (128, 128), &compiled, &draw_cfg);
            })
            .expect("execute bindless textured + fallback render pass");

        engine.retire_buffer(vb).unwrap();
        inst_buffer.retire(&mut engine).unwrap();
        engine.retire_texture(albedo_tex).unwrap();
        engine.retire_sampler(sampler).unwrap();
        pipelines.invalidate_all(&mut engine).unwrap();
        shaders.retire_all(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }
}
