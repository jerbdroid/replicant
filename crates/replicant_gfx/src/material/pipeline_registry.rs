use std::collections::HashMap;

use replicant_rhi::{
    ColorTargetState, ComputePipelineDesc, CullMode, DepthStencilStateDesc, FrontFace,
    GraphicsPipelineDesc, Handle, HandlePool, PipelineId, PolygonMode, PrimitiveTopology,
    RhiError, RhiResult, TextureFormat,
};

use crate::GraphicsEngine;
use crate::draw_list::DrawPhase;

use super::shader_library::{ShaderId, ShaderLibrary, builtin_shaders};
use super::vertex_layout::VertexLayoutRegistry;

pub enum ShaderProgramTag {}

/// Generational handle to a registered [`ShaderProgramDesc`] in [`PipelineRegistry`].
pub type ShaderProgramId = Handle<ShaderProgramTag>;

/// Render-target and attachment state template for a single [`DrawPhase`].
///
/// Must match the color/depth attachment formats declared by the `RenderGraph` pass
/// (e.g., [`crate::ViewportDrawConfig`]) for Vulkan 1.3 Dynamic Rendering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhasePipelineTemplate {
    pub color_targets: Vec<ColorTargetState>,
    pub depth_stencil: Option<DepthStencilStateDesc>,
    /// When `false` (e.g., `DepthPrepass` / `Shadow`), the pipeline omits the fragment shader
    /// and prefers `ShaderProgramDesc::depth_vertex` if provided.
    pub use_fragment_shader: bool,
    pub cull_mode_override: Option<CullMode>,
}

/// Per-[`DrawPhase`] attachment/blend configuration table used when compiling PSOs.
#[derive(Debug, Default, Clone)]
pub struct PhaseTargetTable {
    phases: HashMap<DrawPhase, PhasePipelineTemplate>,
}

impl PhaseTargetTable {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds standard templates for all [`DrawPhase`]s targeting a viewport color format
    /// and optional depth format.
    #[must_use]
    pub fn for_viewport(
        color_format: TextureFormat,
        depth_format: Option<TextureFormat>,
    ) -> Self {
        let mut table = Self::new();

        if let Some(depth_fmt) = depth_format {
            let depth_only = PhasePipelineTemplate {
                color_targets: Vec::new(),
                depth_stencil: Some(DepthStencilStateDesc::standard_depth(depth_fmt)),
                use_fragment_shader: false,
                cull_mode_override: None,
            };
            table.set_phase(DrawPhase::DepthPrepass, depth_only.clone());
            table.set_phase(DrawPhase::Shadow, depth_only);
        }

        let opaque = PhasePipelineTemplate {
            color_targets: vec![ColorTargetState::opaque(color_format)],
            depth_stencil: depth_format.map(DepthStencilStateDesc::standard_depth),
            use_fragment_shader: true,
            cull_mode_override: None,
        };
        table.set_phase(DrawPhase::Opaque, opaque.clone());
        table.set_phase(DrawPhase::AlphaMask, opaque);

        table.set_phase(
            DrawPhase::Transparent,
            PhasePipelineTemplate {
                color_targets: vec![ColorTargetState::alpha_blended(color_format)],
                depth_stencil: depth_format.map(|fmt| {
                    let mut ds = DepthStencilStateDesc::standard_depth(fmt);
                    ds.depth_write_enable = false;
                    ds
                }),
                use_fragment_shader: true,
                cull_mode_override: None,
            },
        );

        table.set_phase(
            DrawPhase::Overlay,
            PhasePipelineTemplate {
                color_targets: vec![ColorTargetState::alpha_blended(color_format)],
                depth_stencil: None,
                use_fragment_shader: true,
                cull_mode_override: Some(CullMode::None),
            },
        );

        table
    }

    pub fn set_phase(&mut self, phase: DrawPhase, template: PhasePipelineTemplate) {
        self.phases.insert(phase, template);
    }

    #[must_use]
    pub fn get(&self, phase: DrawPhase) -> Option<&PhasePipelineTemplate> {
        self.phases.get(&phase)
    }
}

/// Shader program pairing vertex, optional fragment, and optional depth-only vertex shaders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderProgramDesc {
    pub label: Option<String>,
    pub vertex: ShaderId,
    pub fragment: Option<ShaderId>,
    pub depth_vertex: Option<ShaderId>,
    pub push_constant_bytes: u32,
}

/// Cache key uniquely identifying a compiled graphics pipeline state object (PSO).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    pub program: ShaderProgramId,
    pub phase: DrawPhase,
    pub vertex_layout_hash: u64,
    pub topology: PrimitiveTopology,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub polygon_mode: PolygonMode,
}

/// Cached GPU pipeline handle paired with a dense `u16` key for [`crate::draw_list::SortKey`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CachedPipeline {
    pub id: PipelineId,
    pub sort_id: u16,
    /// Push-constant byte capacity configured on this pipeline's layout.
    pub push_constant_bytes: u32,
}

/// Main-thread graphics & compute pipeline registry and deduplication cache.
pub struct PipelineRegistry {
    programs: HandlePool<ShaderProgramTag, ShaderProgramDesc>,
    cache: HashMap<PipelineKey, CachedPipeline>,
    compute_cache: HashMap<ShaderId, PipelineId>,
    next_sort_id: u16,
}

impl Default for PipelineRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl PipelineRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self {
            programs: HandlePool::new(),
            cache: HashMap::new(),
            compute_cache: HashMap::new(),
            next_sort_id: 1,
        }
    }

    pub fn register_program(&mut self, desc: ShaderProgramDesc) -> ShaderProgramId {
        self.programs.insert(desc)
    }

    /// Registers the built-in `mesh_unlit` shaders into `shaders` and returns a
    /// [`ShaderProgramId`] wired for color + depth-only phases.
    pub fn register_builtin_mesh_unlit_program(
        &mut self,
        shaders: &mut ShaderLibrary,
    ) -> ShaderProgramId {
        let handles = shaders.register_builtin_mesh_unlit();
        self.register_program(ShaderProgramDesc {
            label: Some("builtin_mesh_unlit".to_string()),
            vertex: handles.vs,
            fragment: Some(handles.fs),
            depth_vertex: Some(handles.depth_vs),
            push_constant_bytes: builtin_shaders::MESH_UNLIT_PUSH_CONSTANT_BYTES,
        })
    }

    /// Registers the built-in metallic-roughness `mesh_pbr` shaders into `shaders` and
    /// returns a [`ShaderProgramId`] wired for color + depth-only phases.
    pub fn register_builtin_mesh_pbr_program(
        &mut self,
        shaders: &mut ShaderLibrary,
    ) -> ShaderProgramId {
        let handles = shaders.register_builtin_mesh_pbr();
        self.register_program(ShaderProgramDesc {
            label: Some("builtin_mesh_pbr".to_string()),
            vertex: handles.vs,
            fragment: Some(handles.fs),
            depth_vertex: Some(handles.depth_vs),
            push_constant_bytes: builtin_shaders::MESH_PBR_PUSH_CONSTANT_BYTES,
        })
    }

    #[must_use]
    pub fn get_program(&self, id: ShaderProgramId) -> Option<&ShaderProgramDesc> {
        self.programs.get(id)
    }

    #[must_use]
    pub fn get_cached(&self, key: &PipelineKey) -> Option<CachedPipeline> {
        self.cache.get(key).copied()
    }

    #[must_use]
    pub fn cached_pipeline_count(&self) -> usize {
        self.cache.len()
    }

    #[must_use]
    pub fn cached_compute_pipeline_count(&self) -> usize {
        self.compute_cache.len()
    }

    /// Looks up `shader` in the compute PSO cache or compiles a new backend compute pipeline.
    pub fn get_or_create_compute_pipeline(
        &mut self,
        engine: &mut GraphicsEngine,
        shaders: &mut ShaderLibrary,
        shader: ShaderId,
    ) -> RhiResult<PipelineId> {
        if let Some(&id) = self.compute_cache.get(&shader) {
            return Ok(id);
        }

        let (label, push_constant_bytes) = {
            let asset = shaders.get(shader).ok_or(RhiError::InvalidHandle {
                resource_kind: "shader_asset",
            })?;
            (
                Some(asset.name().to_string()),
                asset.reflection().push_constant_bytes,
            )
        };

        let cs_module = shaders.ensure_module(shader, engine)?;
        let desc = ComputePipelineDesc {
            label,
            compute_shader: cs_module,
            push_constant_bytes,
        };
        let id = engine.create_compute_pipeline(&desc)?;
        self.compute_cache.insert(shader, id);
        Ok(id)
    }

    /// Looks up `key` in the PSO cache or compiles a new backend graphics pipeline via `engine`.
    pub fn get_or_create(
        &mut self,
        engine: &mut GraphicsEngine,
        shaders: &mut ShaderLibrary,
        layouts: &VertexLayoutRegistry,
        targets: &PhaseTargetTable,
        key: PipelineKey,
    ) -> RhiResult<CachedPipeline> {
        if let Some(&cached) = self.cache.get(&key) {
            return Ok(cached);
        }

        let program = self
            .programs
            .get(key.program)
            .ok_or(RhiError::InvalidHandle {
                resource_kind: "shader_program",
            })?
            .clone();

        let vertex_buffers = layouts
            .get(key.vertex_layout_hash)
            .ok_or_else(|| RhiError::ApiError {
                backend: engine.active_backend(),
                message: format!(
                    "vertex layout hash 0x{:016x} is not registered in VertexLayoutRegistry",
                    key.vertex_layout_hash
                ),
            })?
            .to_vec();

        let template = targets.get(key.phase).ok_or_else(|| RhiError::ApiError {
            backend: engine.active_backend(),
            message: format!(
                "DrawPhase::{:?} has no render-target template in PhaseTargetTable",
                key.phase
            ),
        })?;

        let (vs_id, fs_id, push_constant_bytes) = if template.use_fragment_shader {
            let vs = shaders.ensure_module(program.vertex, engine)?;
            let fs = match program.fragment {
                Some(frag_id) => Some(shaders.ensure_module(frag_id, engine)?),
                None => None,
            };
            (vs, fs, program.push_constant_bytes)
        } else {
            let depth_vs_handle = program.depth_vertex.unwrap_or(program.vertex);
            let vs = shaders.ensure_module(depth_vs_handle, engine)?;
            let pc_bytes = shaders
                .get(depth_vs_handle)
                .map_or(0, |asset| asset.reflection().push_constant_bytes);
            (vs, None, pc_bytes)
        };

        let mut desc = GraphicsPipelineDesc::new(vs_id);
        desc.label = program
            .label
            .as_ref()
            .map(|l| format!("{l}_{:?}", key.phase));
        desc.fragment_shader = fs_id;
        desc.vertex_buffers = vertex_buffers;
        desc.topology = key.topology;
        desc.cull_mode = template.cull_mode_override.unwrap_or(key.cull_mode);
        desc.front_face = key.front_face;
        desc.polygon_mode = key.polygon_mode;
        desc.depth_stencil = template.depth_stencil;
        desc.color_targets = template.color_targets.clone();
        desc.push_constant_bytes = push_constant_bytes;

        let id = engine.create_graphics_pipeline(&desc)?;
        let sort_id = self.next_sort_id;
        self.next_sort_id = self.next_sort_id.saturating_add(1).max(1);

        let cached = CachedPipeline {
            id,
            sort_id,
            push_constant_bytes,
        };
        self.cache.insert(key, cached);
        Ok(cached)
    }

    /// Retires and evicts only the cached graphics & compute pipelines referencing `shader`,
    /// returning all affected [`ShaderProgramId`]s so [`crate::MaterialRegistry`] can clear
    /// and re-bake only the impacted materials.
    pub fn invalidate_shader(
        &mut self,
        shader: ShaderId,
        engine: &mut GraphicsEngine,
    ) -> RhiResult<Vec<ShaderProgramId>> {
        if let Some(compute_id) = self.compute_cache.remove(&shader) {
            engine.retire_compute_pipeline(compute_id)?;
        }

        let affected_programs: Vec<ShaderProgramId> = self
            .programs
            .iter()
            .filter_map(|(prog_id, desc)| {
                let uses_shader = desc.vertex == shader
                    || desc.fragment == Some(shader)
                    || desc.depth_vertex == Some(shader);
                uses_shader.then_some(prog_id)
            })
            .collect();

        if !affected_programs.is_empty() {
            let keys_to_remove: Vec<PipelineKey> = self
                .cache
                .keys()
                .copied()
                .filter(|k| affected_programs.contains(&k.program))
                .collect();
            for key in keys_to_remove {
                if let Some(cached) = self.cache.remove(&key) {
                    engine.retire_graphics_pipeline(cached.id)?;
                }
            }
        }

        Ok(affected_programs)
    }

    /// Retires all cached GPU pipelines via [`GraphicsEngine::retire_graphics_pipeline`]
    /// and [`GraphicsEngine::retire_compute_pipeline`] (e.g., on swapchain format change
    /// or shader hot-reload) and clears the caches.
    pub fn invalidate_all(&mut self, engine: &mut GraphicsEngine) -> RhiResult<usize> {
        let mut count = 0usize;
        for (_, cached) in self.cache.drain() {
            engine.retire_graphics_pipeline(cached.id)?;
            count += 1;
        }
        for (_, id) in self.compute_cache.drain() {
            engine.retire_compute_pipeline(id)?;
            count += 1;
        }
        Ok(count)
    }
}
