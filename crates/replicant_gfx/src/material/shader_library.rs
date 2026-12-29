use replicant_rhi::{
    Device, Handle, HandlePool, RhiError, RhiResult, ShaderModuleId, ShaderReflectionLayout,
    ShaderStage, SlangShaderPackage, SlangTarget,
};

use crate::GraphicsEngine;

pub enum ShaderAssetTag {}

/// Generational handle to a registered [`ShaderAsset`] in [`ShaderLibrary`].
pub type ShaderId = Handle<ShaderAssetTag>;

/// Engine-level Slang shader asset decoupled from the active runtime graphics backend.
///
/// Holds a multi-target `SlangShaderPackage` (SPIR-V + DXIL + MSL) and instantiates
/// the appropriate native shader module on whichever backend `Device` was selected at startup.
#[derive(Debug, Clone)]
pub struct ShaderAsset {
    package: SlangShaderPackage,
}

impl ShaderAsset {
    pub fn new(package: SlangShaderPackage) -> Self {
        Self { package }
    }

    /// Convenience constructor for a SPIR-V shader compiled from a `.slang` entry point.
    pub fn from_spirv(
        name: impl Into<String>,
        entry_point: impl Into<String>,
        stage: ShaderStage,
        spirv_bytes: impl Into<Vec<u8>>,
        reflection: ShaderReflectionLayout,
    ) -> Self {
        let pkg = SlangShaderPackage::new(name, entry_point, stage)
            .with_reflection(reflection)
            .with_spirv(spirv_bytes.into());
        Self::new(pkg)
    }

    pub fn name(&self) -> &str {
        &self.package.name
    }

    pub fn entry_point(&self) -> &str {
        &self.package.entry_point
    }

    pub fn stage(&self) -> ShaderStage {
        self.package.stage
    }

    pub fn reflection(&self) -> &ShaderReflectionLayout {
        &self.package.reflection
    }

    pub fn package(&self) -> &SlangShaderPackage {
        &self.package
    }

    pub fn supports_target(&self, target: SlangTarget) -> bool {
        match target {
            SlangTarget::Spirv => self.package.spirv.is_some(),
            SlangTarget::Dxil => self.package.dxil.is_some(),
            SlangTarget::Msl => self.package.msl.is_some(),
        }
    }

    pub fn instantiate_on_device(&self, device: &mut Device) -> RhiResult<ShaderModuleId> {
        device.create_shader_module(&self.package)
    }
}

/// Built-in engine shaders compiled from `shaders/*.slang` at build time via `slangc`
/// (Cargo `build.rs`).
pub mod builtin_shaders {
    use super::*;

    /// Size in bytes of `MaterialPushConstants` in `shaders/mesh_unlit.slang`.
    pub const MESH_UNLIT_PUSH_CONSTANT_BYTES: u32 = 48;

    /// Size in bytes of `PbrMaterialPushConstants` in `shaders/mesh_pbr.slang`.
    pub const MESH_PBR_PUSH_CONSTANT_BYTES: u32 = 96;

    /// Size in bytes of `BloomExtractPushConstants` in `shaders/bloom_extract.slang`.
    pub const BLOOM_EXTRACT_PUSH_CONSTANT_BYTES: u32 = 32;

    /// Size in bytes of `TonemapPushConstants` in `shaders/tonemap.slang`.
    pub const TONEMAP_PUSH_CONSTANT_BYTES: u32 = 32;

    /// Size in bytes of `ClusterBuildPushConstants` in `shaders/cluster_build_bounds.slang`.
    pub const CLUSTER_BUILD_PUSH_CONSTANT_BYTES: u32 = 96;

    /// Size in bytes of `ClusterCullPushConstants` in `shaders/cluster_light_cull.slang`.
    pub const CLUSTER_CULL_PUSH_CONSTANT_BYTES: u32 = 100;

    /// Size in bytes of `BrdfLutPushConstants` in `shaders/ibl_brdf_lut.slang`.
    pub const IBL_BRDF_LUT_PUSH_CONSTANT_BYTES: u32 = 16;

    /// Size in bytes of `ProceduralSkyCubePushConstants` in `shaders/ibl_procedural_sky_cube.slang`.
    pub const IBL_PROCEDURAL_SKY_PUSH_CONSTANT_BYTES: u32 = 80;

    /// Size in bytes of `IrradiancePushConstants` in `shaders/ibl_irradiance.slang`.
    pub const IBL_IRRADIANCE_PUSH_CONSTANT_BYTES: u32 = 16;

    /// Size in bytes of `PrefilterPushConstants` in `shaders/ibl_prefilter.slang`.
    pub const IBL_PREFILTER_PUSH_CONSTANT_BYTES: u32 = 32;

    /// Size in bytes of `SkyboxPushConstants` in `shaders/skybox.slang`.
    pub const SKYBOX_PUSH_CONSTANT_BYTES: u32 = 96;

    /// Size in bytes of `ScreenQuadPushConstants` in `shaders/screen_quad.slang`.
    pub const SCREEN_QUAD_PUSH_CONSTANT_BYTES: u32 = 32;

    /// Size in bytes of `DebugLinePushConstants` in `shaders/debug_line.slang`.
    pub const DEBUG_LINE_PUSH_CONSTANT_BYTES: u32 = 32;

    /// Size in bytes of `Sprite2dPushConstants` in `shaders/sprite_2d.slang`.
    pub const SPRITE_2D_PUSH_CONSTANT_BYTES: u32 = 32;

    /// Size in bytes of `Sprite2dHighlightPushConstants` in `shaders/sprite_2d_highlight.slang`.
    pub const SPRITE_2D_HIGHLIGHT_PUSH_CONSTANT_BYTES: u32 = 48;

    /// Size in bytes of `TilemapChunkPushConstants` in `shaders/tilemap_chunk_2d.slang`.
    pub const TILEMAP_CHUNK_2D_PUSH_CONSTANT_BYTES: u32 = 32;

    /// Size in bytes of `PixelUpscalePushConstants` in `shaders/pixel_upscale_2d.slang`.
    pub const PIXEL_UPSCALE_2D_PUSH_CONSTANT_BYTES: u32 = 32;

    /// Size in bytes of `Light2dPushConstants` in `shaders/light_2d.slang`.
    pub const LIGHT_2D_PUSH_CONSTANT_BYTES: u32 = 48;

    /// Size in bytes of `Composite2dPushConstants` in `shaders/composite_2d.slang`.
    pub const COMPOSITE_2D_PUSH_CONSTANT_BYTES: u32 = 48;

    /// Size in bytes of push constants used by the 2D GI compute/apply shaders.
    pub const GI_2D_PUSH_CONSTANT_BYTES: u32 = 32;

    /// Size in bytes of `Svg2dPushConstants` in `shaders/svg_2d.slang`.
    pub const SVG_2D_PUSH_CONSTANT_BYTES: u32 = 56;

    const MESH_UNLIT_VS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_MESH_UNLIT_VS"));
    const MESH_UNLIT_FS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_MESH_UNLIT_FS"));
    const MESH_UNLIT_DEPTH_VS_SPIRV: &[u8] =
        include_bytes!(env!("REPLICANT_SHADER_MESH_UNLIT_DEPTH_VS"));

    const MESH_PBR_VS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_MESH_PBR_VS"));
    const MESH_PBR_FS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_MESH_PBR_FS"));
    const MESH_PBR_DEPTH_VS_SPIRV: &[u8] =
        include_bytes!(env!("REPLICANT_SHADER_MESH_PBR_DEPTH_VS"));

    const BLOOM_EXTRACT_CS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_BLOOM_EXTRACT_CS"));
    const TONEMAP_VS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_TONEMAP_VS"));
    const TONEMAP_FS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_TONEMAP_FS"));
    const CLUSTER_BUILD_BOUNDS_CS_SPIRV: &[u8] =
        include_bytes!(env!("REPLICANT_SHADER_CLUSTER_BUILD_BOUNDS_CS"));
    const CLUSTER_LIGHT_CULL_CS_SPIRV: &[u8] =
        include_bytes!(env!("REPLICANT_SHADER_CLUSTER_LIGHT_CULL_CS"));
    const IBL_BRDF_LUT_CS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_IBL_BRDF_LUT_CS"));
    const IBL_PROCEDURAL_SKY_CUBE_CS_SPIRV: &[u8] =
        include_bytes!(env!("REPLICANT_SHADER_IBL_PROCEDURAL_SKY_CUBE_CS"));
    const IBL_IRRADIANCE_CS_SPIRV: &[u8] =
        include_bytes!(env!("REPLICANT_SHADER_IBL_IRRADIANCE_CS"));
    const IBL_PREFILTER_CS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_IBL_PREFILTER_CS"));
    const SKYBOX_VS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_SKYBOX_VS"));
    const SKYBOX_FS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_SKYBOX_FS"));
    const SCREEN_QUAD_VS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_SCREEN_QUAD_VS"));
    const SCREEN_QUAD_FS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_SCREEN_QUAD_FS"));
    const DEBUG_LINE_VS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_DEBUG_LINE_VS"));
    const DEBUG_LINE_FS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_DEBUG_LINE_FS"));
    const SPRITE_2D_VS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_SPRITE_2D_VS"));
    const SPRITE_2D_FS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_SPRITE_2D_FS"));
    const SPRITE_2D_FS_MRT_SPIRV: &[u8] =
        include_bytes!(env!("REPLICANT_SHADER_SPRITE_2D_FS_MRT"));
    const SPRITE_2D_HIGHLIGHT_VS_SPIRV: &[u8] =
        include_bytes!(env!("REPLICANT_SHADER_SPRITE_2D_HIGHLIGHT_VS"));
    const SPRITE_2D_HIGHLIGHT_FS_SPIRV: &[u8] =
        include_bytes!(env!("REPLICANT_SHADER_SPRITE_2D_HIGHLIGHT_FS"));
    const TILEMAP_CHUNK_2D_VS_SPIRV: &[u8] =
        include_bytes!(env!("REPLICANT_SHADER_TILEMAP_CHUNK_2D_VS"));
    const TILEMAP_CHUNK_2D_FS_SPIRV: &[u8] =
        include_bytes!(env!("REPLICANT_SHADER_TILEMAP_CHUNK_2D_FS"));
    const TILEMAP_CHUNK_2D_FS_MRT_SPIRV: &[u8] =
        include_bytes!(env!("REPLICANT_SHADER_TILEMAP_CHUNK_2D_FS_MRT"));
    const PIXEL_UPSCALE_2D_VS_SPIRV: &[u8] =
        include_bytes!(env!("REPLICANT_SHADER_PIXEL_UPSCALE_2D_VS"));
    const PIXEL_UPSCALE_2D_FS_SPIRV: &[u8] =
        include_bytes!(env!("REPLICANT_SHADER_PIXEL_UPSCALE_2D_FS"));
    const LIGHT_2D_VS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_LIGHT_2D_VS"));
    const LIGHT_2D_FS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_LIGHT_2D_FS"));
    const LIGHT_2D_BVH_FS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_LIGHT_2D_BVH_FS"));
    const COMPOSITE_2D_VS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_COMPOSITE_2D_VS"));
    const COMPOSITE_2D_FS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_COMPOSITE_2D_FS"));
    const GI_2D_SEED_CS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_GI_2D_SEED_CS"));
    const GI_2D_JFA_CS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_GI_2D_JFA_CS"));
    const GI_2D_SDF_CS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_GI_2D_SDF_CS"));
    const GI_2D_CASCADES_CS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_GI_2D_CASCADES_CS"));
    const GI_2D_APPLY_FS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_GI_2D_APPLY_FS"));
    const GI_2D_HISTORY_CS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_GI_2D_HISTORY_CS"));
    const OPTICS_2D_FS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_OPTICS_2D_FS"));

    const SVG_2D_VS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_SVG_2D_VS"));
    const SVG_2D_FS_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_SVG_2D_FS"));
    const SVG_2D_FS_MRT_SPIRV: &[u8] = include_bytes!(env!("REPLICANT_SHADER_SVG_2D_FS_MRT"));
    const SVG_2D_FS_HIGHLIGHT_SPIRV: &[u8] =
        include_bytes!(env!("REPLICANT_SHADER_SVG_2D_FS_HIGHLIGHT"));

    /// Built-in unlit instanced mesh vertex shader (`shaders/mesh_unlit.slang::vs_main`).
    #[must_use]
    pub fn mesh_unlit_vs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "mesh_unlit_vs",
            "vs_main",
            ShaderStage::Vertex,
            MESH_UNLIT_VS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: MESH_UNLIT_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in unlit instanced mesh fragment shader (`shaders/mesh_unlit.slang::fs_main`).
    #[must_use]
    pub fn mesh_unlit_fs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "mesh_unlit_fs",
            "fs_main",
            ShaderStage::Fragment,
            MESH_UNLIT_FS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: MESH_UNLIT_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in depth-only vertex shader (`shaders/mesh_unlit.slang::vs_depth`).
    #[must_use]
    pub fn mesh_unlit_depth_vs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "mesh_unlit_depth_vs",
            "vs_depth",
            ShaderStage::Vertex,
            MESH_UNLIT_DEPTH_VS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: 0,
                bind_group_count: 0,
            },
        )
    }

    /// Built-in metallic-roughness PBR vertex shader (`shaders/mesh_pbr.slang::vs_main`).
    #[must_use]
    pub fn mesh_pbr_vs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "mesh_pbr_vs",
            "vs_main",
            ShaderStage::Vertex,
            MESH_PBR_VS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: MESH_PBR_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in metallic-roughness PBR fragment shader (`shaders/mesh_pbr.slang::fs_main`).
    #[must_use]
    pub fn mesh_pbr_fs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "mesh_pbr_fs",
            "fs_main",
            ShaderStage::Fragment,
            MESH_PBR_FS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: MESH_PBR_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in metallic-roughness PBR depth-only vertex shader (`shaders/mesh_pbr.slang::vs_depth`).
    #[must_use]
    pub fn mesh_pbr_depth_vs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "mesh_pbr_depth_vs",
            "vs_depth",
            ShaderStage::Vertex,
            MESH_PBR_DEPTH_VS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: 0,
                bind_group_count: 0,
            },
        )
    }

    /// Built-in half-resolution HDR bloom bright-pass compute shader (`shaders/bloom_extract.slang::cs_main`).
    #[must_use]
    pub fn bloom_extract_cs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "bloom_extract_cs",
            "cs_main",
            ShaderStage::Compute,
            BLOOM_EXTRACT_CS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: BLOOM_EXTRACT_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in fullscreen-triangle tonemap vertex shader (`shaders/tonemap.slang::vs_main`).
    #[must_use]
    pub fn tonemap_vs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "tonemap_vs",
            "vs_main",
            ShaderStage::Vertex,
            TONEMAP_VS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: TONEMAP_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in ACES filmic tonemap + bloom composite fragment shader (`shaders/tonemap.slang::fs_main`).
    #[must_use]
    pub fn tonemap_fs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "tonemap_fs",
            "fs_main",
            ShaderStage::Fragment,
            TONEMAP_FS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: TONEMAP_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in Clustered Forward+ frustum AABB builder compute shader (`shaders/cluster_build_bounds.slang::cs_main`).
    #[must_use]
    pub fn cluster_build_bounds_cs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "cluster_build_bounds_cs",
            "cs_main",
            ShaderStage::Compute,
            CLUSTER_BUILD_BOUNDS_CS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: CLUSTER_BUILD_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in Clustered Forward+ light culling compute shader (`shaders/cluster_light_cull.slang::cs_main`).
    #[must_use]
    pub fn cluster_light_cull_cs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "cluster_light_cull_cs",
            "cs_main",
            ShaderStage::Compute,
            CLUSTER_LIGHT_CULL_CS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: CLUSTER_CULL_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in split-sum GGX BRDF LUT compute shader (`shaders/ibl_brdf_lut.slang::cs_main`).
    #[must_use]
    pub fn ibl_brdf_lut_cs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "ibl_brdf_lut_cs",
            "cs_main",
            ShaderStage::Compute,
            IBL_BRDF_LUT_CS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: IBL_BRDF_LUT_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in procedural HDR sky cubemap baker (`shaders/ibl_procedural_sky_cube.slang::cs_main`).
    #[must_use]
    pub fn ibl_procedural_sky_cube_cs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "ibl_procedural_sky_cube_cs",
            "cs_main",
            ShaderStage::Compute,
            IBL_PROCEDURAL_SKY_CUBE_CS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: IBL_PROCEDURAL_SKY_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in diffuse IBL irradiance cubemap convolution compute shader (`shaders/ibl_irradiance.slang::cs_main`).
    #[must_use]
    pub fn ibl_irradiance_cs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "ibl_irradiance_cs",
            "cs_main",
            ShaderStage::Compute,
            IBL_IRRADIANCE_CS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: IBL_IRRADIANCE_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in specular GGX prefiltered cubemap compute shader (`shaders/ibl_prefilter.slang::cs_main`).
    #[must_use]
    pub fn ibl_prefilter_cs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "ibl_prefilter_cs",
            "cs_main",
            ShaderStage::Compute,
            IBL_PREFILTER_CS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: IBL_PREFILTER_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in fullscreen-triangle HDR skybox vertex shader (`shaders/skybox.slang::vs_main`).
    #[must_use]
    pub fn skybox_vs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "skybox_vs",
            "vs_main",
            ShaderStage::Vertex,
            SKYBOX_VS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: SKYBOX_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in fullscreen-triangle HDR skybox fragment shader (`shaders/skybox.slang::fs_main`).
    #[must_use]
    pub fn skybox_fs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "skybox_fs",
            "fs_main",
            ShaderStage::Fragment,
            SKYBOX_FS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: SKYBOX_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in screen-space instanced quad vertex shader (`shaders/screen_quad.slang::vs_main`).
    #[must_use]
    pub fn screen_quad_vs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "screen_quad_vs",
            "vs_main",
            ShaderStage::Vertex,
            SCREEN_QUAD_VS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: SCREEN_QUAD_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in screen-space instanced quad fragment shader (`shaders/screen_quad.slang::fs_main`).
    #[must_use]
    pub fn screen_quad_fs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "screen_quad_fs",
            "fs_main",
            ShaderStage::Fragment,
            SCREEN_QUAD_FS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: SCREEN_QUAD_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in thick debug line vertex shader (`shaders/debug_line.slang::vs_main`).
    #[must_use]
    pub fn debug_line_vs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "debug_line_vs",
            "vs_main",
            ShaderStage::Vertex,
            DEBUG_LINE_VS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: DEBUG_LINE_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in thick debug line fragment shader (`shaders/debug_line.slang::fs_main`).
    #[must_use]
    pub fn debug_line_fs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "debug_line_fs",
            "fs_main",
            ShaderStage::Fragment,
            DEBUG_LINE_FS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: DEBUG_LINE_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D bindless sprite vertex shader (`shaders/sprite_2d.slang::vs_main`).
    #[must_use]
    pub fn sprite_2d_vs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "sprite_2d_vs",
            "vs_main",
            ShaderStage::Vertex,
            SPRITE_2D_VS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: SPRITE_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D bindless sprite fragment shader (`shaders/sprite_2d.slang::fs_main`).
    #[must_use]
    pub fn sprite_2d_fs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "sprite_2d_fs",
            "fs_main",
            ShaderStage::Fragment,
            SPRITE_2D_FS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: SPRITE_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D bindless sprite MRT fragment shader (`shaders/sprite_2d.slang::fs_main_mrt`)
    /// writing albedo (`SV_Target0`) and 32-bit light layers (`SV_Target1`, `R32Uint`).
    #[must_use]
    pub fn sprite_2d_fs_mrt() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "sprite_2d_fs_mrt",
            "fs_main_mrt",
            ShaderStage::Fragment,
            SPRITE_2D_FS_MRT_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: SPRITE_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D smart selection highlight vertex shader
    /// (`shaders/sprite_2d_highlight.slang::vs_main`).
    #[must_use]
    pub fn sprite_2d_highlight_vs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "sprite_2d_highlight_vs",
            "vs_main",
            ShaderStage::Vertex,
            SPRITE_2D_HIGHLIGHT_VS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: SPRITE_2D_HIGHLIGHT_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D smart selection highlight fragment shader
    /// (`shaders/sprite_2d_highlight.slang::fs_main`).
    #[must_use]
    pub fn sprite_2d_highlight_fs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "sprite_2d_highlight_fs",
            "fs_main",
            ShaderStage::Fragment,
            SPRITE_2D_HIGHLIGHT_FS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: SPRITE_2D_HIGHLIGHT_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D chunked tilemap vertex shader (`shaders/tilemap_chunk_2d.slang::vs_main`).
    #[must_use]
    pub fn tilemap_chunk_2d_vs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "tilemap_chunk_2d_vs",
            "vs_main",
            ShaderStage::Vertex,
            TILEMAP_CHUNK_2D_VS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: TILEMAP_CHUNK_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D chunked tilemap fragment shader (`shaders/tilemap_chunk_2d.slang::fs_main`).
    #[must_use]
    pub fn tilemap_chunk_2d_fs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "tilemap_chunk_2d_fs",
            "fs_main",
            ShaderStage::Fragment,
            TILEMAP_CHUNK_2D_FS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: TILEMAP_CHUNK_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D chunked tilemap MRT fragment shader (`shaders/tilemap_chunk_2d.slang::fs_main_mrt`)
    /// writing albedo (`SV_Target0`) and 32-bit light layers (`SV_Target1`, `R32Uint`).
    #[must_use]
    pub fn tilemap_chunk_2d_fs_mrt() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "tilemap_chunk_2d_fs_mrt",
            "fs_main_mrt",
            ShaderStage::Fragment,
            TILEMAP_CHUNK_2D_FS_MRT_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: TILEMAP_CHUNK_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D virtual-canvas upscale vertex shader (`shaders/pixel_upscale_2d.slang::vs_main`).
    #[must_use]
    pub fn pixel_upscale_2d_vs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "pixel_upscale_2d_vs",
            "vs_main",
            ShaderStage::Vertex,
            PIXEL_UPSCALE_2D_VS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: PIXEL_UPSCALE_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D virtual-canvas upscale fragment shader (`shaders/pixel_upscale_2d.slang::fs_main`).
    #[must_use]
    pub fn pixel_upscale_2d_fs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "pixel_upscale_2d_fs",
            "fs_main",
            ShaderStage::Fragment,
            PIXEL_UPSCALE_2D_FS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: PIXEL_UPSCALE_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D additive light + soft-shadow vertex shader (`shaders/light_2d.slang::vs_main`).
    #[must_use]
    pub fn light_2d_vs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "light_2d_vs",
            "vs_main",
            ShaderStage::Vertex,
            LIGHT_2D_VS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: LIGHT_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D additive light + soft-shadow fragment shader (`shaders/light_2d.slang::fs_main`).
    #[must_use]
    pub fn light_2d_fs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "light_2d_fs",
            "fs_main",
            ShaderStage::Fragment,
            LIGHT_2D_FS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: LIGHT_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D BVH-accelerated additive light + soft-shadow fragment shader
    /// (`shaders/light_2d_bvh.slang::fs_main`).
    #[must_use]
    pub fn light_2d_bvh_fs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "light_2d_bvh_fs",
            "fs_main",
            ShaderStage::Fragment,
            LIGHT_2D_BVH_FS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: LIGHT_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D lighting composite vertex shader (`shaders/composite_2d.slang::vs_main`).
    #[must_use]
    pub fn composite_2d_vs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "composite_2d_vs",
            "vs_main",
            ShaderStage::Vertex,
            COMPOSITE_2D_VS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: COMPOSITE_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D lighting composite fragment shader (`shaders/composite_2d.slang::fs_main`).
    #[must_use]
    pub fn composite_2d_fs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "composite_2d_fs",
            "fs_main",
            ShaderStage::Fragment,
            COMPOSITE_2D_FS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: COMPOSITE_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D GI seed compute shader (`shaders/gi_2d_seed.slang::cs_main`).
    #[must_use]
    pub fn gi_2d_seed_cs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "gi_2d_seed_cs",
            "cs_main",
            ShaderStage::Compute,
            GI_2D_SEED_CS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: GI_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D GI Jump Flood Algorithm compute shader (`shaders/gi_2d_jfa.slang::cs_main`).
    #[must_use]
    pub fn gi_2d_jfa_cs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "gi_2d_jfa_cs",
            "cs_main",
            ShaderStage::Compute,
            GI_2D_JFA_CS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: GI_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D GI SDF build compute shader (`shaders/gi_2d_sdf.slang::cs_main`).
    #[must_use]
    pub fn gi_2d_sdf_cs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "gi_2d_sdf_cs",
            "cs_main",
            ShaderStage::Compute,
            GI_2D_SDF_CS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: GI_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D GI Radiance Cascades compute shader (`shaders/gi_2d_cascades.slang::cs_main`).
    #[must_use]
    pub fn gi_2d_cascades_cs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "gi_2d_cascades_cs",
            "cs_main",
            ShaderStage::Compute,
            GI_2D_CASCADES_CS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: GI_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D GI resolve/apply fragment shader (`shaders/gi_2d_apply.slang::fs_main`).
    #[must_use]
    pub fn gi_2d_apply_fs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "gi_2d_apply_fs",
            "fs_main",
            ShaderStage::Fragment,
            GI_2D_APPLY_FS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: GI_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D GI radiance history capture compute shader (`shaders/gi_2d_history.slang::cs_main`).
    #[must_use]
    pub fn gi_2d_history_cs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "gi_2d_history_cs",
            "cs_main",
            ShaderStage::Compute,
            GI_2D_HISTORY_CS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: GI_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D reflection & refraction optics fragment shader (`shaders/optics_2d.slang::fs_main`).
    #[must_use]
    pub fn optics_2d_fs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "optics_2d_fs",
            "fs_main",
            ShaderStage::Fragment,
            OPTICS_2D_FS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: GI_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D real-time SVG Loop-Blinn vertex shader (`shaders/svg_2d.slang::vs_main`).
    #[must_use]
    pub fn svg_2d_vs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "svg_2d_vs",
            "vs_main",
            ShaderStage::Vertex,
            SVG_2D_VS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: SVG_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D real-time SVG Loop-Blinn fragment shader (`shaders/svg_2d.slang::fs_main`).
    #[must_use]
    pub fn svg_2d_fs() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "svg_2d_fs",
            "fs_main",
            ShaderStage::Fragment,
            SVG_2D_FS_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: SVG_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D real-time SVG Loop-Blinn MRT fragment shader (`shaders/svg_2d.slang::fs_main_mrt`).
    #[must_use]
    pub fn svg_2d_fs_mrt() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "svg_2d_fs_mrt",
            "fs_main_mrt",
            ShaderStage::Fragment,
            SVG_2D_FS_MRT_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: SVG_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }

    /// Built-in 2D real-time SVG smart selection highlight fragment shader
    /// (`shaders/svg_2d.slang::fs_main_highlight`).
    #[must_use]
    pub fn svg_2d_fs_highlight() -> ShaderAsset {
        ShaderAsset::from_spirv(
            "svg_2d_fs_highlight",
            "fs_main_highlight",
            ShaderStage::Fragment,
            SVG_2D_FS_HIGHLIGHT_SPIRV,
            ShaderReflectionLayout {
                push_constant_bytes: SVG_2D_PUSH_CONSTANT_BYTES,
                bind_group_count: 1,
            },
        )
    }
}

/// Handles returned by [`ShaderLibrary::register_builtin_mesh_unlit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuiltinMeshUnlitShaders {
    pub vs: ShaderId,
    pub fs: ShaderId,
    pub depth_vs: ShaderId,
}

/// Handles returned by [`ShaderLibrary::register_builtin_mesh_pbr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuiltinMeshPbrShaders {
    pub vs: ShaderId,
    pub fs: ShaderId,
    pub depth_vs: ShaderId,
}

struct ShaderSlot {
    asset: ShaderAsset,
    module: Option<ShaderModuleId>,
}

/// Registry owning engine [`ShaderAsset`]s and their lazily instantiated RHI [`ShaderModuleId`]s.
#[derive(Default)]
pub struct ShaderLibrary {
    shaders: HandlePool<ShaderAssetTag, ShaderSlot>,
}

impl ShaderLibrary {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a [`ShaderAsset`] without touching the GPU device yet.
    pub fn register(&mut self, asset: ShaderAsset) -> ShaderId {
        self.shaders.insert(ShaderSlot {
            asset,
            module: None,
        })
    }

    /// Registers the built-in `mesh_unlit` vertex, fragment, and depth-only shaders.
    pub fn register_builtin_mesh_unlit(&mut self) -> BuiltinMeshUnlitShaders {
        BuiltinMeshUnlitShaders {
            vs: self.register(builtin_shaders::mesh_unlit_vs()),
            fs: self.register(builtin_shaders::mesh_unlit_fs()),
            depth_vs: self.register(builtin_shaders::mesh_unlit_depth_vs()),
        }
    }

    /// Registers the built-in `mesh_pbr` vertex, fragment, and depth-only shaders.
    pub fn register_builtin_mesh_pbr(&mut self) -> BuiltinMeshPbrShaders {
        BuiltinMeshPbrShaders {
            vs: self.register(builtin_shaders::mesh_pbr_vs()),
            fs: self.register(builtin_shaders::mesh_pbr_fs()),
            depth_vs: self.register(builtin_shaders::mesh_pbr_depth_vs()),
        }
    }

    #[must_use]
    pub fn get(&self, id: ShaderId) -> Option<&ShaderAsset> {
        self.shaders.get(id).map(|slot| &slot.asset)
    }

    #[must_use]
    pub fn module_id(&self, id: ShaderId) -> Option<ShaderModuleId> {
        self.shaders.get(id).and_then(|slot| slot.module)
    }

    /// Returns the native [`ShaderModuleId`] for `id`, instantiating it on `engine` if needed.
    pub fn ensure_module(
        &mut self,
        id: ShaderId,
        engine: &mut GraphicsEngine,
    ) -> RhiResult<ShaderModuleId> {
        let slot = self.shaders.get_mut(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "shader_asset",
        })?;
        if let Some(module) = slot.module {
            return Ok(module);
        }
        let module = engine.create_shader_asset(&slot.asset)?;
        slot.module = Some(module);
        Ok(module)
    }

    /// Replaces the [`ShaderAsset`] at `id` (e.g., on shader hot-reload), retiring any
    /// previously instantiated GPU module via `engine.retire_shader_module`.
    pub fn replace(
        &mut self,
        id: ShaderId,
        new_asset: ShaderAsset,
        engine: &mut GraphicsEngine,
    ) -> RhiResult<()> {
        let slot = self.shaders.get_mut(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "shader_asset",
        })?;
        if let Some(old_module) = slot.module.take() {
            engine.retire_shader_module(old_module)?;
        }
        slot.asset = new_asset;
        Ok(())
    }

    /// Removes `id` from the library and retires its GPU module if instantiated.
    pub fn remove(&mut self, id: ShaderId, engine: &mut GraphicsEngine) -> RhiResult<bool> {
        let Some(slot) = self.shaders.remove(id) else {
            return Ok(false);
        };
        if let Some(module) = slot.module {
            engine.retire_shader_module(module)?;
        }
        Ok(true)
    }

    /// Retires all instantiated GPU shader modules while clearing the library.
    pub fn retire_all(&mut self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        for slot in self.shaders.drain_values() {
            if let Some(module) = slot.module {
                engine.retire_shader_module(module)?;
            }
        }
        Ok(())
    }
}
