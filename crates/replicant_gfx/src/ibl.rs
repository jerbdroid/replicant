//! GPU compute Image-Based Lighting (IBL) baker and native cubemap environment assets.
//!
//! Uses `replicant_rhi`'s native `TextureDimension::Cube` (`g_cubemaps[]` binding 5) and
//! per-mip 2D-array storage views (`g_rw_texture_arrays[]` binding 6) to bake:
//! - 2D split-sum GGX BRDF integration LUT (`Rgba16Float`)
//! - HDR procedural sky environment cubemap (`Rgba16Float`, 6 faces)
//! - Diffuse irradiance cubemap (`Rgba16Float`, 6 faces)
//! - GGX prefiltered specular radiance cubemap (`Rgba16Float`, 6 faces × N mip levels)

use glam::Vec3;
use replicant_rhi::{
    BindlessCubemapIndex, BindlessSamplerIndex, BindlessStorageTextureArrayIndex,
    BindlessStorageTextureIndex, BindlessTextureIndex, ComputePipelineDesc, PipelineId,
    ResourceState, RhiError, RhiResult, SamplerDesc, SamplerId, ShaderModuleId, TextureDesc,
    TextureDimension, TextureFormat, TextureId, TextureUsage,
};

use crate::GraphicsEngine;
use crate::material::builtin_shaders;

/// Parameters for baking a procedural HDR sky environment cubemap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProceduralSkyDesc {
    pub zenith_color: [f32; 3],
    pub horizon_color: [f32; 3],
    pub ground_color: [f32; 3],
    pub sky_intensity: f32,
    /// Normalized world-space direction *toward* the sun.
    pub sun_direction: Vec3,
    pub sun_disk_size: f32,
    pub sun_disk_intensity: f32,
}

impl Default for ProceduralSkyDesc {
    fn default() -> Self {
        Self {
            zenith_color: [0.12, 0.28, 0.68],
            horizon_color: [0.58, 0.74, 0.92],
            ground_color: [0.14, 0.13, 0.12],
            sky_intensity: 1.2,
            sun_direction: Vec3::new(0.5, 0.85, 0.4).normalize(),
            sun_disk_size: 0.025,
            sun_disk_intensity: 14.0,
        }
    }
}

/// Resolution and sampling quality settings for [`IblBaker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IblBakeConfig {
    pub env_cubemap_size: u32,
    pub irradiance_size: u32,
    pub prefilter_size: u32,
    pub prefilter_mip_levels: u32,
    pub prefilter_samples: u32,
    pub brdf_lut_size: u32,
}

impl Default for IblBakeConfig {
    fn default() -> Self {
        Self {
            env_cubemap_size: 256,
            irradiance_size: 32,
            prefilter_size: 128,
            prefilter_mip_levels: 5,
            prefilter_samples: 64,
            brdf_lut_size: 256,
        }
    }
}

/// Baked native cubemap IBL + skybox GPU resources ready for `SceneLightingUniforms` and `SkyboxInputs`.
#[derive(Debug)]
pub struct IblEnvironment {
    pub env_cubemap: TextureId,
    pub env_cubemap_bindless: BindlessCubemapIndex,
    pub irradiance_cubemap: TextureId,
    pub irradiance_bindless: BindlessCubemapIndex,
    pub prefiltered_cubemap: TextureId,
    pub prefiltered_bindless: BindlessCubemapIndex,
    pub prefilter_mip_levels: u32,
    pub brdf_lut: TextureId,
    pub brdf_lut_bindless: BindlessTextureIndex,
    pub sampler: SamplerId,
    pub sampler_bindless: BindlessSamplerIndex,
}

impl IblEnvironment {
    /// Retires all GPU textures and the sampler owned by this IBL environment.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        engine.retire_texture(self.env_cubemap)?;
        engine.retire_texture(self.irradiance_cubemap)?;
        engine.retire_texture(self.prefiltered_cubemap)?;
        engine.retire_texture(self.brdf_lut)?;
        engine.retire_sampler(self.sampler)?;
        Ok(())
    }
}

/// Reusable GPU compute baker for procedural skybox cubemaps, diffuse irradiance,
/// GGX prefiltered specular cubemaps, and the split-sum BRDF LUT.
pub struct IblBaker {
    brdf_lut_pipeline: PipelineId,
    procedural_sky_pipeline: PipelineId,
    irradiance_pipeline: PipelineId,
    prefilter_pipeline: PipelineId,
    shader_modules: Vec<ShaderModuleId>,
}

impl IblBaker {
    pub fn new(engine: &mut GraphicsEngine) -> RhiResult<Self> {
        let brdf_mod = engine.create_shader_asset(&builtin_shaders::ibl_brdf_lut_cs())?;
        let sky_mod = engine.create_shader_asset(&builtin_shaders::ibl_procedural_sky_cube_cs())?;
        let irr_mod = engine.create_shader_asset(&builtin_shaders::ibl_irradiance_cs())?;
        let pf_mod = engine.create_shader_asset(&builtin_shaders::ibl_prefilter_cs())?;

        let brdf_lut_pipeline = engine.create_compute_pipeline(
            &ComputePipelineDesc::new(brdf_mod)
                .with_label("ibl_brdf_lut_cs")
                .with_push_constants(builtin_shaders::IBL_BRDF_LUT_PUSH_CONSTANT_BYTES),
        )?;
        let procedural_sky_pipeline = engine.create_compute_pipeline(
            &ComputePipelineDesc::new(sky_mod)
                .with_label("ibl_procedural_sky_cube_cs")
                .with_push_constants(builtin_shaders::IBL_PROCEDURAL_SKY_PUSH_CONSTANT_BYTES),
        )?;
        let irradiance_pipeline = engine.create_compute_pipeline(
            &ComputePipelineDesc::new(irr_mod)
                .with_label("ibl_irradiance_cs")
                .with_push_constants(builtin_shaders::IBL_IRRADIANCE_PUSH_CONSTANT_BYTES),
        )?;
        let prefilter_pipeline = engine.create_compute_pipeline(
            &ComputePipelineDesc::new(pf_mod)
                .with_label("ibl_prefilter_cs")
                .with_push_constants(builtin_shaders::IBL_PREFILTER_PUSH_CONSTANT_BYTES),
        )?;

        Ok(Self {
            brdf_lut_pipeline,
            procedural_sky_pipeline,
            irradiance_pipeline,
            prefilter_pipeline,
            shader_modules: vec![brdf_mod, sky_mod, irr_mod, pf_mod],
        })
    }

    /// Bakes a complete [`IblEnvironment`] from a procedural HDR sky in a single GPU frame.
    pub fn bake_procedural_sky(
        &self,
        engine: &mut GraphicsEngine,
        sky: &ProceduralSkyDesc,
        config: IblBakeConfig,
    ) -> RhiResult<IblEnvironment> {
        let env_size = config.env_cubemap_size.max(16);
        let irr_size = config.irradiance_size.max(8);
        let pf_size = config.prefilter_size.max(16);
        let max_mips = (32 - pf_size.leading_zeros()).max(1);
        let pf_mips = config.prefilter_mip_levels.clamp(1, max_mips);
        let brdf_size = config.brdf_lut_size.max(32);

        let sampler = engine
            .create_sampler(&SamplerDesc::linear_clamp().with_label("ibl_trilinear_clamp"))?;
        let sampler_bindless = engine.sampler_bindless_index(sampler)?;

        let env_cubemap = engine.create_texture(TextureDesc::cube(
            Some("ibl_env_cubemap".to_string()),
            env_size,
            1,
            TextureFormat::Rgba16Float,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        let env_cubemap_bindless = engine
            .texture_cubemap_index(env_cubemap)?
            .ok_or_else(|| RhiError::ApiError {
                backend: engine.active_backend(),
                message: "env_cubemap did not receive a bindless cubemap index".to_string(),
            })?;
        let env_rw_mip0 = engine
            .texture_storage_array_mip_index(env_cubemap, 0)?
            .unwrap_or(BindlessStorageTextureArrayIndex::INVALID);

        let irradiance_cubemap = engine.create_texture(TextureDesc::cube(
            Some("ibl_irradiance_cubemap".to_string()),
            irr_size,
            1,
            TextureFormat::Rgba16Float,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        let irradiance_bindless = engine
            .texture_cubemap_index(irradiance_cubemap)?
            .ok_or_else(|| RhiError::ApiError {
                backend: engine.active_backend(),
                message: "irradiance_cubemap did not receive a bindless cubemap index".to_string(),
            })?;
        let irr_rw_mip0 = engine
            .texture_storage_array_mip_index(irradiance_cubemap, 0)?
            .unwrap_or(BindlessStorageTextureArrayIndex::INVALID);

        let prefiltered_cubemap = engine.create_texture(TextureDesc::cube(
            Some("ibl_prefiltered_cubemap".to_string()),
            pf_size,
            pf_mips,
            TextureFormat::Rgba16Float,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        let prefiltered_bindless = engine
            .texture_cubemap_index(prefiltered_cubemap)?
            .ok_or_else(|| RhiError::ApiError {
                backend: engine.active_backend(),
                message: "prefiltered_cubemap did not receive a bindless cubemap index".to_string(),
            })?;
        let mut pf_rw_mips = Vec::with_capacity(pf_mips as usize);
        for mip in 0..pf_mips {
            let idx = engine
                .texture_storage_array_mip_index(prefiltered_cubemap, mip)?
                .unwrap_or(BindlessStorageTextureArrayIndex::INVALID);
            pf_rw_mips.push(idx);
        }

        let brdf_lut = engine.create_texture(TextureDesc {
            label: Some("ibl_brdf_lut".to_string()),
            width: brdf_size,
            height: brdf_size,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
            dimension: TextureDimension::D2,
        })?;
        let brdf_lut_bindless = engine
            .texture_bindless_index(brdf_lut)?
            .ok_or_else(|| RhiError::ApiError {
                backend: engine.active_backend(),
                message: "brdf_lut did not receive a bindless sampled index".to_string(),
            })?;
        let brdf_rw = engine
            .texture_storage_index(brdf_lut)?
            .unwrap_or(BindlessStorageTextureIndex::INVALID);

        let sky_copy = *sky;
        let brdf_pso = self.brdf_lut_pipeline;
        let sky_pso = self.procedural_sky_pipeline;
        let irr_pso = self.irradiance_pipeline;
        let pf_pso = self.prefilter_pipeline;
        let pf_samples = config.prefilter_samples.max(16);

        engine.execute_frame(|graph| {
            let env_g = graph.import_texture_with_final_state(
                env_cubemap,
                ResourceState::Undefined,
                ResourceState::ShaderRead,
            );
            let irr_g = graph.import_texture_with_final_state(
                irradiance_cubemap,
                ResourceState::Undefined,
                ResourceState::ShaderRead,
            );
            let pf_g = graph.import_texture_with_final_state(
                prefiltered_cubemap,
                ResourceState::Undefined,
                ResourceState::ShaderRead,
            );
            let brdf_g = graph.import_texture_with_final_state(
                brdf_lut,
                ResourceState::Undefined,
                ResourceState::ShaderRead,
            );

            // 1. Generate 2D split-sum BRDF LUT.
            graph.add_compute_pass("ibl_bake_brdf_lut", |pass| {
                pass.weight(40);
                pass.write_storage_texture(brdf_g);
                move |encoder, _res| {
                    let mut pc = [0u8; 16];
                    pc[0..4].copy_from_slice(&brdf_rw.raw().to_le_bytes());
                    pc[4..8].copy_from_slice(&brdf_size.to_le_bytes());
                    encoder.set_pipeline(brdf_pso);
                    encoder.set_push_constants(&pc);
                    encoder.dispatch(brdf_size.div_ceil(8), brdf_size.div_ceil(8), 1);
                }
            });

            // 2. Bake procedural HDR sky into 6-face environment cubemap.
            graph.add_compute_pass("ibl_bake_procedural_sky", |pass| {
                pass.weight(40);
                pass.write_storage_texture(env_g);
                move |encoder, _res| {
                    let sun_dir = sky_copy.sun_direction.normalize_or(Vec3::Y);
                    let mut pc = [0u8; 80];
                    let f4_0 = [
                        sky_copy.zenith_color[0],
                        sky_copy.zenith_color[1],
                        sky_copy.zenith_color[2],
                        sky_copy.sky_intensity,
                    ];
                    let f4_1 = [
                        sky_copy.horizon_color[0],
                        sky_copy.horizon_color[1],
                        sky_copy.horizon_color[2],
                        sky_copy.sun_disk_size,
                    ];
                    let f4_2 = [
                        sky_copy.ground_color[0],
                        sky_copy.ground_color[1],
                        sky_copy.ground_color[2],
                        sky_copy.sun_disk_intensity,
                    ];
                    let f4_3 = [sun_dir.x, sun_dir.y, sun_dir.z, 0.0];
                    for (i, v) in f4_0.iter().enumerate() {
                        pc[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                    }
                    for (i, v) in f4_1.iter().enumerate() {
                        pc[16 + i * 4..16 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                    }
                    for (i, v) in f4_2.iter().enumerate() {
                        pc[32 + i * 4..32 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                    }
                    for (i, v) in f4_3.iter().enumerate() {
                        pc[48 + i * 4..48 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                    }
                    pc[64..68].copy_from_slice(&env_rw_mip0.raw().to_le_bytes());
                    pc[68..72].copy_from_slice(&env_size.to_le_bytes());
                    encoder.set_pipeline(sky_pso);
                    encoder.set_push_constants(&pc);
                    encoder.dispatch(env_size.div_ceil(8), env_size.div_ceil(8), 6);
                }
            });

            // 3. Convolve diffuse irradiance cubemap from env_cubemap.
            graph.add_compute_pass("ibl_bake_irradiance", |pass| {
                pass.weight(50);
                pass.read_texture(env_g);
                pass.write_storage_texture(irr_g);
                move |encoder, _res| {
                    let mut pc = [0u8; 16];
                    pc[0..4].copy_from_slice(&env_cubemap_bindless.raw().to_le_bytes());
                    pc[4..8].copy_from_slice(&sampler_bindless.raw().to_le_bytes());
                    pc[8..12].copy_from_slice(&irr_rw_mip0.raw().to_le_bytes());
                    pc[12..16].copy_from_slice(&irr_size.to_le_bytes());
                    encoder.set_pipeline(irr_pso);
                    encoder.set_push_constants(&pc);
                    encoder.dispatch(irr_size.div_ceil(8), irr_size.div_ceil(8), 6);
                }
            });

            // 4. Prefilter specular radiance cubemap across all roughness mip levels.
            graph.add_compute_pass("ibl_bake_prefilter", |pass| {
                pass.weight(80);
                pass.read_texture(env_g);
                pass.write_storage_texture(pf_g);
                move |encoder, _res| {
                    encoder.set_pipeline(pf_pso);
                    for (mip_idx, &dst_rw_mip) in pf_rw_mips.iter().enumerate() {
                        let mip_size = (pf_size >> mip_idx).max(1);
                        let roughness = if pf_mips <= 1 {
                            0.0
                        } else {
                            (mip_idx as f32) / ((pf_mips - 1) as f32)
                        };
                        let mut pc = [0u8; 32];
                        pc[0..4].copy_from_slice(&env_cubemap_bindless.raw().to_le_bytes());
                        pc[4..8].copy_from_slice(&sampler_bindless.raw().to_le_bytes());
                        pc[8..12].copy_from_slice(&dst_rw_mip.raw().to_le_bytes());
                        pc[12..16].copy_from_slice(&mip_size.to_le_bytes());
                        pc[16..20].copy_from_slice(&roughness.to_le_bytes());
                        pc[20..24].copy_from_slice(&pf_samples.to_le_bytes());
                        encoder.set_push_constants(&pc);
                        encoder.dispatch(mip_size.div_ceil(8), mip_size.div_ceil(8), 6);
                    }
                }
            });
        })?;

        Ok(IblEnvironment {
            env_cubemap,
            env_cubemap_bindless,
            irradiance_cubemap,
            irradiance_bindless,
            prefiltered_cubemap,
            prefiltered_bindless,
            prefilter_mip_levels: pf_mips,
            brdf_lut,
            brdf_lut_bindless,
            sampler,
            sampler_bindless,
        })
    }

    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        engine.retire_compute_pipeline(self.brdf_lut_pipeline)?;
        engine.retire_compute_pipeline(self.procedural_sky_pipeline)?;
        engine.retire_compute_pipeline(self.irradiance_pipeline)?;
        engine.retire_compute_pipeline(self.prefilter_pipeline)?;
        for module in self.shader_modules {
            engine.retire_shader_module(module)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DrawEntry, DrawListCompiler, DrawPhase, DrawPhaseMask, FrameDrawLists,
        FrameInstanceBufferPool, FrameSceneLightingPool, GraphicsConfig, HdrForwardPipeline,
        HdrForwardPipelineConfig, InstanceData, MaterialDesc, MaterialRegistry, MeshRegistry,
        NoOpPacketCache, PbrMaterialPushConstants, PhaseTargetTable, PipelineRegistry,
        SceneLightingUniforms, ShaderLibrary, SkyboxInputs, VertexLayoutRegistry, ViewId,
        primitives,
    };
    use glam::Mat4;

    #[test]
    fn headless_ibl_baker_and_skybox_split_sum_pbr_with_validation() {
        let config = GraphicsConfig {
            application_name: "replicant_ibl_skybox_test".to_string(),
            enable_validation: true,
            ..GraphicsConfig::default()
        };
        let Ok(mut engine) = GraphicsEngine::new(config) else {
            return;
        };
        let caps = engine.bindless_capacities();
        if caps.max_cubemaps == 0 || caps.max_storage_texture_arrays == 0 {
            return;
        }

        let baker = IblBaker::new(&mut engine).expect("create IblBaker");
        let ibl = baker
            .bake_procedural_sky(
                &mut engine,
                &ProceduralSkyDesc::default(),
                IblBakeConfig {
                    env_cubemap_size: 32,
                    irradiance_size: 8,
                    prefilter_size: 16,
                    prefilter_mip_levels: 4,
                    prefilter_samples: 16,
                    brdf_lut_size: 32,
                },
            )
            .expect("bake procedural sky cubemap + irradiance + prefiltered + BRDF LUT");
        assert!(ibl.env_cubemap_bindless.is_valid());
        assert!(ibl.irradiance_bindless.is_valid());
        assert!(ibl.prefiltered_bindless.is_valid());
        assert!(ibl.brdf_lut_bindless.is_valid());
        assert_eq!(ibl.prefilter_mip_levels, 4);

        let output_format = TextureFormat::Rgba8Unorm;
        let hdr_pipeline = HdrForwardPipeline::new(
            &mut engine,
            output_format,
            HdrForwardPipelineConfig {
                shadow_map_resolution: 128,
                cluster_dims: [4, 4, 8],
                max_lights_per_cluster: 32,
                ..HdrForwardPipelineConfig::default()
            },
        )
        .expect("create HdrForwardPipeline");

        let mut shaders = ShaderLibrary::new();
        let mut pipelines = PipelineRegistry::new();
        let mut layouts = VertexLayoutRegistry::new();
        let mut materials = MaterialRegistry::new();
        let mut meshes = MeshRegistry::new();

        let pbr_program = pipelines.register_builtin_mesh_pbr_program(&mut shaders);
        let layout_hash = layouts.register_instanced_mesh_default();
        let targets = PhaseTargetTable::for_viewport(
            TextureFormat::Rgba16Float,
            Some(TextureFormat::Depth32Float),
        );

        let mut uniforms = SceneLightingUniforms::default();
        uniforms.ibl_irradiance_cubemap = ibl.irradiance_bindless;
        uniforms.ibl_prefiltered_cubemap = ibl.prefiltered_bindless;
        uniforms.ibl_brdf_lut_texture = ibl.brdf_lut_bindless;
        uniforms.ibl_sampler = ibl.sampler_bindless;
        uniforms.ibl_prefiltered_mip_count = ibl.prefilter_mip_levels;

        let mut lighting_pool =
            FrameSceneLightingPool::new(&mut engine, Some("ibl_test_lighting")).unwrap();
        let scene_buf = lighting_pool.upload_next(&mut engine, &uniforms).unwrap();

        let mat_id = materials.create_material(
            MaterialDesc::new(pbr_program)
                .with_label("ibl_chrome_mat")
                .with_phases(DrawPhaseMask::OPAQUE)
                .with_pbr_push_constants(
                    PbrMaterialPushConstants::from_base_color([0.95, 0.95, 0.95, 1.0])
                        .with_metallic_roughness(1.0, 0.15)
                        .with_scene_buffer(scene_buf)
                        .with_linear_hdr_output(true),
                ),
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
            .expect("prepare IBL PBR material");

        let cube_id = meshes
            .upload_mesh(&mut engine, &primitives::unit_cube(), layout_hash)
            .expect("upload cube");
        let view = Mat4::look_at_rh(Vec3::new(0.0, 1.0, 4.0), Vec3::ZERO, Vec3::Y);
        let mut proj = Mat4::perspective_rh(60.0_f32.to_radians(), 1.0, 0.1, 100.0);
        proj.y_axis.y = -proj.y_axis.y;

        let mut inst_pool =
            FrameInstanceBufferPool::new(&mut engine, 1, 8, Some("ibl_test_inst")).unwrap();
        let binding = inst_pool
            .upload_next(
                &mut engine,
                &[InstanceData::from_mvp_and_model(proj * view, Mat4::IDENTITY)],
            )
            .unwrap();
        meshes.set_instance_stream(Some(binding));

        let mut frame_lists = FrameDrawLists::new();
        frame_lists
            .list_mut(ViewId(0), DrawPhase::Opaque)
            .push(DrawEntry::new(cube_id, mat_id).with_instances(0, 1));
        let compiled = DrawListCompiler::compile_frame(
            &frame_lists,
            &meshes,
            &materials,
            &NoOpPacketCache,
            meshes.global_epoch().max(materials.global_epoch()),
        );

        let skybox_inputs = SkyboxInputs::from_camera(proj, view, ibl.env_cubemap_bindless, 1.0, 0.0);

        engine
            .execute_frame(|graph| {
                let out = graph.create_color_target("ibl_skybox_out", 128, 128, output_format);
                hdr_pipeline.record_graph_full(
                    graph,
                    out,
                    (128, 128),
                    &compiled,
                    None,
                    Some(&skybox_inputs),
                );
            })
            .expect("execute HDR forward pass with split-sum cubemap IBL and skybox");

        baker.retire(&mut engine).unwrap();
        ibl.retire(&mut engine).unwrap();
        hdr_pipeline.retire(&mut engine).unwrap();
        meshes.retire_all(&mut engine).unwrap();
        inst_pool.retire(&mut engine).unwrap();
        lighting_pool.retire(&mut engine).unwrap();
        pipelines.invalidate_all(&mut engine).unwrap();
        shaders.retire_all(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }
}
