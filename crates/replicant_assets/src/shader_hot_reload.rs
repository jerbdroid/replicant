use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use replicant_gfx::{PhaseTargetTable, ShaderAsset, ShaderId, SlangShaderPackage, SlangTarget};
use replicant_io::VfsUri;
use replicant_rhi::{ShaderReflectionLayout, ShaderStage};

use crate::asset::{
    Asset, AssetDependency, AssetLoader, GpuUploadContext, LoadContext, LoadedDependencies,
};
use crate::error::AssetError;
use crate::handle::AssetPath;

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

/// Compilation and pipeline-invalidation metadata for a hot-reloadable `.slang` entry point.
#[derive(Debug, Clone)]
pub struct SlangShaderEntryConfig {
    pub name: String,
    pub entry_point: String,
    pub stage: ShaderStage,
    pub reflection: ShaderReflectionLayout,
    pub target: SlangTarget,
    /// Optional existing [`ShaderId`] (e.g. a built-in shader handle) to hot-swap in place.
    pub target_shader_id: Option<ShaderId>,
    /// Active vertex layout hashes to immediately re-bake when dependent materials invalidate.
    pub active_vertex_layouts: Vec<u64>,
    /// Render-target table used to immediately re-bake invalidated material PSOs.
    pub phase_targets: Option<PhaseTargetTable>,
}

impl SlangShaderEntryConfig {
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        entry_point: impl Into<String>,
        stage: ShaderStage,
        reflection: ShaderReflectionLayout,
    ) -> Self {
        Self {
            name: name.into(),
            entry_point: entry_point.into(),
            stage,
            reflection,
            target: SlangTarget::Spirv,
            target_shader_id: None,
            active_vertex_layouts: Vec::new(),
            phase_targets: None,
        }
    }

    #[must_use]
    pub const fn with_target(mut self, target: SlangTarget) -> Self {
        self.target = target;
        self
    }

    #[must_use]
    pub const fn with_target_shader_id(mut self, id: ShaderId) -> Self {
        self.target_shader_id = Some(id);
        self
    }

    #[must_use]
    pub fn with_rebake_context(
        mut self,
        vertex_layouts: Vec<u64>,
        phase_targets: PhaseTargetTable,
    ) -> Self {
        self.active_vertex_layouts = vertex_layouts;
        self.phase_targets = Some(phase_targets);
        self
    }
}

/// CPU-compiled Slang shader produced off-thread by [`SlangShaderLoader`].
#[derive(Debug, Clone)]
pub struct DecodedSlangShader {
    pub asset: ShaderAsset,
    pub target_shader_id: Option<ShaderId>,
    pub active_vertex_layouts: Vec<u64>,
    pub phase_targets: Option<PhaseTargetTable>,
}

/// Managed hot-reloadable Slang shader asset backed by [`replicant_gfx::ShaderLibrary`].
///
/// On hot-reload (`existing: Some(old)`), replaces the GPU `ShaderModuleId` in place via
/// `ShaderLibrary::replace`, surgically invalidates only affected PSOs via
/// `PipelineRegistry::invalidate_shader`, clears & bumps epochs on affected materials via
/// `MaterialRegistry::invalidate_programs`, and re-bakes active material variants.
#[derive(Debug, Clone)]
pub struct SlangShaderAsset {
    pub shader_id: ShaderId,
    pub name: String,
    pub entry_point: String,
    pub stage: ShaderStage,
    pub active_vertex_layouts: Vec<u64>,
    pub phase_targets: Option<PhaseTargetTable>,
    owns_shader_id: bool,
}

impl Asset for SlangShaderAsset {
    type Decoded = DecodedSlangShader;

    fn upload_gpu(
        decoded: Self::Decoded,
        existing: Option<&mut Self>,
        ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError> {
        let engine = ctx.engine.as_deref_mut().ok_or_else(|| {
            AssetError::GpuUpload(
                "GraphicsEngine is required to upload SlangShaderAsset".to_string(),
            )
        })?;
        let shaders = ctx.shaders.as_deref_mut().ok_or_else(|| {
            AssetError::GpuUpload("ShaderLibrary is required to upload SlangShaderAsset".to_string())
        })?;

        let name = decoded.asset.name().to_string();
        let entry_point = decoded.asset.entry_point().to_string();
        let stage = decoded.asset.stage();

        let (shader_id, owns_shader_id, active_layouts, phase_targets) = match existing {
            Some(old) => {
                shaders.replace(old.shader_id, decoded.asset, engine)?;
                let layouts = if decoded.active_vertex_layouts.is_empty() {
                    old.active_vertex_layouts.clone()
                } else {
                    decoded.active_vertex_layouts
                };
                let targets = decoded.phase_targets.or_else(|| old.phase_targets.clone());
                (old.shader_id, old.owns_shader_id, layouts, targets)
            }
            None => {
                if let Some(bound_id) = decoded.target_shader_id {
                    shaders.replace(bound_id, decoded.asset, engine)?;
                    (
                        bound_id,
                        false,
                        decoded.active_vertex_layouts,
                        decoded.phase_targets,
                    )
                } else {
                    let new_id = shaders.register(decoded.asset);
                    (
                        new_id,
                        true,
                        decoded.active_vertex_layouts,
                        decoded.phase_targets,
                    )
                }
            }
        };

        // Surgically invalidate only pipelines and materials referencing `shader_id`.
        if let Some(pipelines) = ctx.pipelines.as_deref_mut() {
            let affected_programs = pipelines.invalidate_shader(shader_id, engine)?;
            if let Some(materials) = ctx.materials.as_deref_mut() {
                let affected_mats = materials.invalidate_programs(&affected_programs);
                if let (Some(targets), Some(layout_reg)) = (&phase_targets, ctx.layouts) {
                    for mat_id in affected_mats {
                        for &layout_hash in &active_layouts {
                            materials.prepare_material_for_layout(
                                mat_id,
                                layout_hash,
                                engine,
                                pipelines,
                                shaders,
                                layout_reg,
                                targets,
                            )?;
                        }
                    }
                }
            }
        }

        Ok(Self {
            shader_id,
            name,
            entry_point,
            stage,
            active_vertex_layouts: active_layouts,
            phase_targets,
            owns_shader_id,
        })
    }

    fn retire_gpu(self, ctx: &mut GpuUploadContext<'_>) -> Result<(), AssetError> {
        if self.owns_shader_id
            && let (Some(engine), Some(shaders)) =
                (ctx.engine.as_deref_mut(), ctx.shaders.as_deref_mut())
        {
            let _ = shaders.remove(self.shader_id, engine)?;
        }
        Ok(())
    }
}

/// Feature-gated (`hot-reload`) runtime Slang compiler loader invoking `slangc` off the main thread.
///
/// Automatically parses `import <module>;` and `#include "<file>"` directives to register
/// `RawFile` dependencies in [`crate::AssetGraph`], so editing a shared header such as
/// `shaders/bindless.slang` cascades recompilation to all dependent shaders and PSOs.
pub struct SlangShaderLoader {
    slangc_override: Option<PathBuf>,
    entries: HashMap<AssetPath, SlangShaderEntryConfig>,
}

impl Default for SlangShaderLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl SlangShaderLoader {
    #[must_use]
    pub fn new() -> Self {
        Self {
            slangc_override: None,
            entries: HashMap::new(),
        }
    }

    #[must_use]
    pub fn with_slangc_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.slangc_override = Some(path.into());
        self
    }

    /// Registers compilation metadata for a specific [`AssetPath`] (including optional `#entry` label).
    pub fn register_entry(&mut self, path: AssetPath, config: SlangShaderEntryConfig) {
        self.entries.insert(path, config);
    }

    fn resolve_slangc(&self) -> PathBuf {
        if let Some(p) = &self.slangc_override {
            return p.clone();
        }
        find_slangc()
    }
}

impl AssetLoader for SlangShaderLoader {
    type Asset = SlangShaderAsset;

    fn extensions(&self) -> &[&str] {
        &["slang"]
    }

    fn discover_dependencies(
        &self,
        bytes: &[u8],
        ctx: &LoadContext,
    ) -> Result<Vec<AssetDependency>, AssetError> {
        let src = std::str::from_utf8(bytes)
            .map_err(|err| AssetError::Decode(format!("invalid UTF-8 in Slang shader: {err}")))?;
        let mut deps = Vec::new();
        for rel in parse_slang_dependencies(src) {
            if let Ok(uri) = ctx.resolve_relative(&rel) {
                let dep = AssetDependency::raw_file(uri);
                if !deps.contains(&dep) {
                    deps.push(dep);
                }
            }
        }
        Ok(deps)
    }

    fn decode(
        &self,
        bytes: &[u8],
        deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<DecodedSlangShader, AssetError> {
        let cfg = self.entries.get(ctx.path()).cloned().ok_or_else(|| {
            AssetError::Decode(format!(
                "no SlangShaderEntryConfig registered for '{}'",
                ctx.path()
            ))
        })?;

        let src = std::str::from_utf8(bytes)
            .map_err(|err| AssetError::Decode(format!("invalid UTF-8 in Slang shader: {err}")))?;

        let compiled_bytes = compile_slang_via_temp_dir(
            &self.resolve_slangc(),
            ctx,
            src,
            deps,
            &cfg.entry_point,
            cfg.stage,
            cfg.target,
        )?;

        let mut pkg = SlangShaderPackage::new(&cfg.name, &cfg.entry_point, cfg.stage)
            .with_reflection(cfg.reflection);
        pkg = match cfg.target {
            SlangTarget::Spirv => pkg.with_spirv(compiled_bytes),
            SlangTarget::Dxil => pkg.with_dxil(compiled_bytes),
            SlangTarget::Msl => pkg.with_msl(compiled_bytes),
        };

        Ok(DecodedSlangShader {
            asset: ShaderAsset::new(pkg),
            target_shader_id: cfg.target_shader_id,
            active_vertex_layouts: cfg.active_vertex_layouts,
            phase_targets: cfg.phase_targets,
        })
    }
}

/// Parses Slang `import <module>;` and `#include "<path>"` directives into relative paths.
#[must_use]
pub fn parse_slang_dependencies(source: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw_line in source.lines() {
        let line = raw_line.trim();
        if line.starts_with("//") {
            continue;
        }
        if let Some(rest) = line.strip_prefix("import ") {
            let module = rest.trim().trim_end_matches(';').trim();
            if !module.is_empty() && !module.contains(' ') {
                let rel = format!("{}.slang", module.replace('.', "/"));
                if !out.contains(&rel) {
                    out.push(rel);
                }
            }
        } else if let Some(rest) = line.strip_prefix("#include") {
            let trimmed = rest.trim();
            if let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.split('"').next())
                && !inner.is_empty()
                && !out.iter().any(|p| p == inner)
            {
                out.push(inner.to_string());
            }
        }
    }
    out
}

/// Discovers `slangc` via `SLANGC`, `VULKAN_SDK`, or `PATH` (matching `replicant_gfx/build.rs`).
#[must_use]
pub fn find_slangc() -> PathBuf {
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

fn compile_slang_via_temp_dir(
    slangc: &Path,
    ctx: &LoadContext,
    source: &str,
    deps: &LoadedDependencies,
    entry_point: &str,
    stage: ShaderStage,
    target: SlangTarget,
) -> Result<Vec<u8>, AssetError> {
    let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let scratch_root = env::temp_dir().join(format!(
        "replicant_slang_hotreload_{}_{}",
        std::process::id(),
        seq
    ));
    fs::create_dir_all(&scratch_root)
        .map_err(|e| AssetError::Decode(format!("failed to create slang scratch dir: {e}")))?;

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _guard = TempDirGuard(scratch_root.clone());

    let root_rel = ctx.path().path().as_str();
    let root_file = scratch_root.join(root_rel);
    if let Some(parent) = root_file.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| AssetError::Decode(format!("failed to create shader parent dir: {e}")))?;
    }
    fs::write(&root_file, source.as_bytes())
        .map_err(|e| AssetError::Decode(format!("failed to write temp shader source: {e}")))?;

    // Write all discovered raw dependencies (e.g. `bindless.slang`) preserving relative layout.
    for rel in parse_slang_dependencies(source) {
        if let Ok(uri) = ctx.resolve_relative(&rel)
            && let Some(dep_bytes) = deps.raw_bytes(&uri)
        {
            write_dep_file(&scratch_root, &uri, dep_bytes)?;
        }
    }

    let include_dir = root_file
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| scratch_root.clone());

    let (target_arg, profile_arg, ext) = match target {
        SlangTarget::Spirv => ("spirv", "spirv_1_5", "spv"),
        SlangTarget::Dxil => ("dxil", "sm_6_6", "dxil"),
        SlangTarget::Msl => ("metal", "metal_2_4", "metal"),
    };
    let stage_arg = match stage {
        ShaderStage::Vertex => "vertex",
        ShaderStage::Fragment => "fragment",
        ShaderStage::Compute => "compute",
    };

    let out_file = scratch_root.join(format!("out.{ext}"));
    let mut cmd = Command::new(slangc);
    cmd.arg("-I")
        .arg(&include_dir)
        .arg("-I")
        .arg(&scratch_root)
        .arg(&root_file)
        .args([
            "-target",
            target_arg,
            "-profile",
            profile_arg,
            "-matrix-layout-column-major",
        ]);
    if target == SlangTarget::Spirv {
        cmd.arg("-fvk-use-entrypoint-name");
    }
    cmd.args(["-stage", stage_arg, "-entry", entry_point, "-o"])
        .arg(&out_file);

    let output = cmd.output().map_err(|err| {
        AssetError::Decode(format!(
            "failed to invoke slangc '{}' for '{}': {err}",
            slangc.display(),
            ctx.path()
        ))
    })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(AssetError::Decode(format!(
            "slangc failed for '{}' (entry '{entry_point}'):\n{stderr}{stdout}",
            ctx.path()
        )));
    }

    fs::read(&out_file)
        .map_err(|e| AssetError::Decode(format!("failed to read compiled shader output: {e}")))
}

fn write_dep_file(scratch_root: &Path, uri: &VfsUri, bytes: &[u8]) -> Result<(), AssetError> {
    let dep_file = scratch_root.join(uri.path.as_str());
    if let Some(parent) = dep_file.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| AssetError::Decode(format!("failed to create dep parent dir: {e}")))?;
    }
    fs::write(&dep_file, bytes)
        .map_err(|e| AssetError::Decode(format!("failed to write temp dep file: {e}")))
}
