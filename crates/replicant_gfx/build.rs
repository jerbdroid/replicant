use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct ShaderEntry<'a> {
    source_rel: &'a str,
    entry_point: &'a str,
    stage: &'a str,
    out_file: &'a str,
    env_var: &'a str,
}

const BUILTIN_SHADERS: &[ShaderEntry<'_>] = &[
    ShaderEntry {
        source_rel: "shaders/mesh_unlit.slang",
        entry_point: "vs_main",
        stage: "vertex",
        out_file: "mesh_unlit.vs_main.spv",
        env_var: "REPLICANT_SHADER_MESH_UNLIT_VS",
    },
    ShaderEntry {
        source_rel: "shaders/mesh_unlit.slang",
        entry_point: "fs_main",
        stage: "fragment",
        out_file: "mesh_unlit.fs_main.spv",
        env_var: "REPLICANT_SHADER_MESH_UNLIT_FS",
    },
    ShaderEntry {
        source_rel: "shaders/mesh_unlit.slang",
        entry_point: "vs_depth",
        stage: "vertex",
        out_file: "mesh_unlit.vs_depth.spv",
        env_var: "REPLICANT_SHADER_MESH_UNLIT_DEPTH_VS",
    },
    ShaderEntry {
        source_rel: "shaders/mesh_pbr.slang",
        entry_point: "vs_main",
        stage: "vertex",
        out_file: "mesh_pbr.vs_main.spv",
        env_var: "REPLICANT_SHADER_MESH_PBR_VS",
    },
    ShaderEntry {
        source_rel: "shaders/mesh_pbr.slang",
        entry_point: "fs_main",
        stage: "fragment",
        out_file: "mesh_pbr.fs_main.spv",
        env_var: "REPLICANT_SHADER_MESH_PBR_FS",
    },
    ShaderEntry {
        source_rel: "shaders/mesh_pbr.slang",
        entry_point: "vs_depth",
        stage: "vertex",
        out_file: "mesh_pbr.vs_depth.spv",
        env_var: "REPLICANT_SHADER_MESH_PBR_DEPTH_VS",
    },
    ShaderEntry {
        source_rel: "shaders/bloom_extract.slang",
        entry_point: "cs_main",
        stage: "compute",
        out_file: "bloom_extract.cs_main.spv",
        env_var: "REPLICANT_SHADER_BLOOM_EXTRACT_CS",
    },
    ShaderEntry {
        source_rel: "shaders/tonemap.slang",
        entry_point: "vs_main",
        stage: "vertex",
        out_file: "tonemap.vs_main.spv",
        env_var: "REPLICANT_SHADER_TONEMAP_VS",
    },
    ShaderEntry {
        source_rel: "shaders/tonemap.slang",
        entry_point: "fs_main",
        stage: "fragment",
        out_file: "tonemap.fs_main.spv",
        env_var: "REPLICANT_SHADER_TONEMAP_FS",
    },
    ShaderEntry {
        source_rel: "shaders/cluster_build_bounds.slang",
        entry_point: "cs_main",
        stage: "compute",
        out_file: "cluster_build_bounds.cs_main.spv",
        env_var: "REPLICANT_SHADER_CLUSTER_BUILD_BOUNDS_CS",
    },
    ShaderEntry {
        source_rel: "shaders/cluster_light_cull.slang",
        entry_point: "cs_main",
        stage: "compute",
        out_file: "cluster_light_cull.cs_main.spv",
        env_var: "REPLICANT_SHADER_CLUSTER_LIGHT_CULL_CS",
    },
    ShaderEntry {
        source_rel: "shaders/ibl_brdf_lut.slang",
        entry_point: "cs_main",
        stage: "compute",
        out_file: "ibl_brdf_lut.cs_main.spv",
        env_var: "REPLICANT_SHADER_IBL_BRDF_LUT_CS",
    },
    ShaderEntry {
        source_rel: "shaders/ibl_procedural_sky_cube.slang",
        entry_point: "cs_main",
        stage: "compute",
        out_file: "ibl_procedural_sky_cube.cs_main.spv",
        env_var: "REPLICANT_SHADER_IBL_PROCEDURAL_SKY_CUBE_CS",
    },
    ShaderEntry {
        source_rel: "shaders/ibl_irradiance.slang",
        entry_point: "cs_main",
        stage: "compute",
        out_file: "ibl_irradiance.cs_main.spv",
        env_var: "REPLICANT_SHADER_IBL_IRRADIANCE_CS",
    },
    ShaderEntry {
        source_rel: "shaders/ibl_prefilter.slang",
        entry_point: "cs_main",
        stage: "compute",
        out_file: "ibl_prefilter.cs_main.spv",
        env_var: "REPLICANT_SHADER_IBL_PREFILTER_CS",
    },
    ShaderEntry {
        source_rel: "shaders/skybox.slang",
        entry_point: "vs_main",
        stage: "vertex",
        out_file: "skybox.vs_main.spv",
        env_var: "REPLICANT_SHADER_SKYBOX_VS",
    },
    ShaderEntry {
        source_rel: "shaders/skybox.slang",
        entry_point: "fs_main",
        stage: "fragment",
        out_file: "skybox.fs_main.spv",
        env_var: "REPLICANT_SHADER_SKYBOX_FS",
    },
    ShaderEntry {
        source_rel: "shaders/screen_quad.slang",
        entry_point: "vs_main",
        stage: "vertex",
        out_file: "screen_quad.vs_main.spv",
        env_var: "REPLICANT_SHADER_SCREEN_QUAD_VS",
    },
    ShaderEntry {
        source_rel: "shaders/screen_quad.slang",
        entry_point: "fs_main",
        stage: "fragment",
        out_file: "screen_quad.fs_main.spv",
        env_var: "REPLICANT_SHADER_SCREEN_QUAD_FS",
    },
    ShaderEntry {
        source_rel: "shaders/debug_line.slang",
        entry_point: "vs_main",
        stage: "vertex",
        out_file: "debug_line.vs_main.spv",
        env_var: "REPLICANT_SHADER_DEBUG_LINE_VS",
    },
    ShaderEntry {
        source_rel: "shaders/debug_line.slang",
        entry_point: "fs_main",
        stage: "fragment",
        out_file: "debug_line.fs_main.spv",
        env_var: "REPLICANT_SHADER_DEBUG_LINE_FS",
    },
    ShaderEntry {
        source_rel: "shaders/sprite_2d.slang",
        entry_point: "vs_main",
        stage: "vertex",
        out_file: "sprite_2d.vs_main.spv",
        env_var: "REPLICANT_SHADER_SPRITE_2D_VS",
    },
    ShaderEntry {
        source_rel: "shaders/sprite_2d.slang",
        entry_point: "fs_main",
        stage: "fragment",
        out_file: "sprite_2d.fs_main.spv",
        env_var: "REPLICANT_SHADER_SPRITE_2D_FS",
    },
    ShaderEntry {
        source_rel: "shaders/sprite_2d.slang",
        entry_point: "fs_main_mrt",
        stage: "fragment",
        out_file: "sprite_2d.fs_main_mrt.spv",
        env_var: "REPLICANT_SHADER_SPRITE_2D_FS_MRT",
    },
    ShaderEntry {
        source_rel: "shaders/sprite_2d_highlight.slang",
        entry_point: "vs_main",
        stage: "vertex",
        out_file: "sprite_2d_highlight.vs_main.spv",
        env_var: "REPLICANT_SHADER_SPRITE_2D_HIGHLIGHT_VS",
    },
    ShaderEntry {
        source_rel: "shaders/sprite_2d_highlight.slang",
        entry_point: "fs_main",
        stage: "fragment",
        out_file: "sprite_2d_highlight.fs_main.spv",
        env_var: "REPLICANT_SHADER_SPRITE_2D_HIGHLIGHT_FS",
    },
    ShaderEntry {
        source_rel: "shaders/tilemap_chunk_2d.slang",
        entry_point: "vs_main",
        stage: "vertex",
        out_file: "tilemap_chunk_2d.vs_main.spv",
        env_var: "REPLICANT_SHADER_TILEMAP_CHUNK_2D_VS",
    },
    ShaderEntry {
        source_rel: "shaders/tilemap_chunk_2d.slang",
        entry_point: "fs_main",
        stage: "fragment",
        out_file: "tilemap_chunk_2d.fs_main.spv",
        env_var: "REPLICANT_SHADER_TILEMAP_CHUNK_2D_FS",
    },
    ShaderEntry {
        source_rel: "shaders/tilemap_chunk_2d.slang",
        entry_point: "fs_main_mrt",
        stage: "fragment",
        out_file: "tilemap_chunk_2d.fs_main_mrt.spv",
        env_var: "REPLICANT_SHADER_TILEMAP_CHUNK_2D_FS_MRT",
    },
    ShaderEntry {
        source_rel: "shaders/pixel_upscale_2d.slang",
        entry_point: "vs_main",
        stage: "vertex",
        out_file: "pixel_upscale_2d.vs_main.spv",
        env_var: "REPLICANT_SHADER_PIXEL_UPSCALE_2D_VS",
    },
    ShaderEntry {
        source_rel: "shaders/pixel_upscale_2d.slang",
        entry_point: "fs_main",
        stage: "fragment",
        out_file: "pixel_upscale_2d.fs_main.spv",
        env_var: "REPLICANT_SHADER_PIXEL_UPSCALE_2D_FS",
    },
    ShaderEntry {
        source_rel: "shaders/light_2d.slang",
        entry_point: "vs_main",
        stage: "vertex",
        out_file: "light_2d.vs_main.spv",
        env_var: "REPLICANT_SHADER_LIGHT_2D_VS",
    },
    ShaderEntry {
        source_rel: "shaders/light_2d.slang",
        entry_point: "fs_main",
        stage: "fragment",
        out_file: "light_2d.fs_main.spv",
        env_var: "REPLICANT_SHADER_LIGHT_2D_FS",
    },
    ShaderEntry {
        source_rel: "shaders/light_2d_bvh.slang",
        entry_point: "fs_main",
        stage: "fragment",
        out_file: "light_2d_bvh.fs_main.spv",
        env_var: "REPLICANT_SHADER_LIGHT_2D_BVH_FS",
    },
    ShaderEntry {
        source_rel: "shaders/composite_2d.slang",
        entry_point: "vs_main",
        stage: "vertex",
        out_file: "composite_2d.vs_main.spv",
        env_var: "REPLICANT_SHADER_COMPOSITE_2D_VS",
    },
    ShaderEntry {
        source_rel: "shaders/composite_2d.slang",
        entry_point: "fs_main",
        stage: "fragment",
        out_file: "composite_2d.fs_main.spv",
        env_var: "REPLICANT_SHADER_COMPOSITE_2D_FS",
    },
    ShaderEntry {
        source_rel: "shaders/gi_2d_seed.slang",
        entry_point: "cs_main",
        stage: "compute",
        out_file: "gi_2d_seed.cs_main.spv",
        env_var: "REPLICANT_SHADER_GI_2D_SEED_CS",
    },
    ShaderEntry {
        source_rel: "shaders/gi_2d_jfa.slang",
        entry_point: "cs_main",
        stage: "compute",
        out_file: "gi_2d_jfa.cs_main.spv",
        env_var: "REPLICANT_SHADER_GI_2D_JFA_CS",
    },
    ShaderEntry {
        source_rel: "shaders/gi_2d_sdf.slang",
        entry_point: "cs_main",
        stage: "compute",
        out_file: "gi_2d_sdf.cs_main.spv",
        env_var: "REPLICANT_SHADER_GI_2D_SDF_CS",
    },
    ShaderEntry {
        source_rel: "shaders/gi_2d_cascades.slang",
        entry_point: "cs_main",
        stage: "compute",
        out_file: "gi_2d_cascades.cs_main.spv",
        env_var: "REPLICANT_SHADER_GI_2D_CASCADES_CS",
    },
    ShaderEntry {
        source_rel: "shaders/gi_2d_apply.slang",
        entry_point: "fs_main",
        stage: "fragment",
        out_file: "gi_2d_apply.fs_main.spv",
        env_var: "REPLICANT_SHADER_GI_2D_APPLY_FS",
    },
    ShaderEntry {
        source_rel: "shaders/gi_2d_history.slang",
        entry_point: "cs_main",
        stage: "compute",
        out_file: "gi_2d_history.cs_main.spv",
        env_var: "REPLICANT_SHADER_GI_2D_HISTORY_CS",
    },
    ShaderEntry {
        source_rel: "shaders/optics_2d.slang",
        entry_point: "fs_main",
        stage: "fragment",
        out_file: "optics_2d.fs_main.spv",
        env_var: "REPLICANT_SHADER_OPTICS_2D_FS",
    },
    ShaderEntry {
        source_rel: "shaders/svg_2d.slang",
        entry_point: "vs_main",
        stage: "vertex",
        out_file: "svg_2d.vs_main.spv",
        env_var: "REPLICANT_SHADER_SVG_2D_VS",
    },
    ShaderEntry {
        source_rel: "shaders/svg_2d.slang",
        entry_point: "fs_main",
        stage: "fragment",
        out_file: "svg_2d.fs_main.spv",
        env_var: "REPLICANT_SHADER_SVG_2D_FS",
    },
    ShaderEntry {
        source_rel: "shaders/svg_2d.slang",
        entry_point: "fs_main_mrt",
        stage: "fragment",
        out_file: "svg_2d.fs_main_mrt.spv",
        env_var: "REPLICANT_SHADER_SVG_2D_FS_MRT",
    },
    ShaderEntry {
        source_rel: "shaders/svg_2d.slang",
        entry_point: "fs_main_highlight",
        stage: "fragment",
        out_file: "svg_2d.fs_main_highlight.spv",
        env_var: "REPLICANT_SHADER_SVG_2D_FS_HIGHLIGHT",
    },
];

fn find_slangc() -> PathBuf {
    if let Ok(explicit) = env::var("SLANGC")
        && !explicit.is_empty()
    {
        return PathBuf::from(explicit);
    }

    if let Ok(vulkan_sdk) = env::var("VULKAN_SDK")
        && !vulkan_sdk.is_empty()
    {
        let exe = if cfg!(windows) { "slangc.exe" } else { "slangc" };
        for sub in ["Bin", "bin"] {
            let candidate = Path::new(&vulkan_sdk).join(sub).join(exe);
            if candidate.is_file() {
                return candidate;
            }
        }
    }

    PathBuf::from(if cfg!(windows) { "slangc.exe" } else { "slangc" })
}

fn main() {
    println!("cargo:rerun-if-env-changed=SLANGC");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("crates/replicant_gfx must be nested under workspace root");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR")).join("shaders");
    fs::create_dir_all(&out_dir).expect("failed to create OUT_DIR/shaders");

    let slangc = find_slangc();
    let shaders_dir = workspace_root.join("shaders");
    let bindless_module = shaders_dir.join("bindless.slang");
    println!("cargo:rerun-if-changed={}", bindless_module.display());

    for shader in BUILTIN_SHADERS {
        let src_path = workspace_root.join(shader.source_rel);
        println!("cargo:rerun-if-changed={}", src_path.display());

        let out_path = out_dir.join(shader.out_file);
        let output = Command::new(&slangc)
            .arg("-I")
            .arg(&shaders_dir)
            .arg(&src_path)
            .args([
                "-target",
                "spirv",
                "-profile",
                "spirv_1_5",
                "-matrix-layout-column-major",
                "-fvk-use-entrypoint-name",
                "-stage",
                shader.stage,
                "-entry",
                shader.entry_point,
                "-o",
            ])
            .arg(&out_path)
            .output()
            .unwrap_or_else(|err| {
                panic!(
                    "failed to invoke Slang compiler '{}' for '{}': {err}. \
                     Install Vulkan SDK / Slang or set the SLANGC environment variable.",
                    slangc.display(),
                    src_path.display()
                )
            });

        if !output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            panic!(
                "slangc failed for '{}' (entry '{}', stage '{}'):\nstdout:\n{stdout}\nstderr:\n{stderr}",
                src_path.display(),
                shader.entry_point,
                shader.stage
            );
        }

        println!("cargo:rustc-env={}={}", shader.env_var, out_path.display());
    }
}
