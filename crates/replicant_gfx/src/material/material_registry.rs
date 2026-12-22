use std::collections::HashMap;

use replicant_rhi::{
    CullMode, FrontFace, HandlePool, PolygonMode, PrimitiveTopology, PushConstantBytes, RhiError,
    RhiResult,
};

use crate::GraphicsEngine;
use crate::draw_list::{
    AssetEpoch, DrawPhase, DrawPhaseMask, MaterialId, MaterialResolver, MaterialTag,
    ResolvedMaterial,
};

use super::pipeline_registry::{
    CachedPipeline, PhaseTargetTable, PipelineKey, PipelineRegistry, ShaderProgramId,
};
use super::shader_library::ShaderLibrary;
use super::vertex_layout::{
    MaterialPushConstants, PbrMaterialPushConstants, VertexLayoutRegistry,
};

/// Engine-level material description stored in [`MaterialRegistry`].
#[derive(Debug, Clone)]
pub struct MaterialDesc {
    pub label: Option<String>,
    pub program: ShaderProgramId,
    /// Optional per-phase shader program overrides (e.g., custom shadow or alpha-mask shader).
    pub phase_programs: HashMap<DrawPhase, ShaderProgramId>,
    pub supported_phases: DrawPhaseMask,
    pub topology: PrimitiveTopology,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub polygon_mode: PolygonMode,
    pub push_constants: PushConstantBytes,
}

impl MaterialDesc {
    #[must_use]
    pub fn new(program: ShaderProgramId) -> Self {
        Self {
            label: None,
            program,
            phase_programs: HashMap::new(),
            supported_phases: DrawPhaseMask::OPAQUE,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::Back,
            front_face: FrontFace::CounterClockwise,
            polygon_mode: PolygonMode::Fill,
            push_constants: PushConstantBytes::default(),
        }
    }

    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    #[must_use]
    pub fn with_phases(mut self, phases: DrawPhaseMask) -> Self {
        self.supported_phases = phases;
        self
    }

    #[must_use]
    pub fn with_phase_program(mut self, phase: DrawPhase, program: ShaderProgramId) -> Self {
        self.phase_programs.insert(phase, program);
        self
    }

    #[must_use]
    pub fn with_topology(mut self, topology: PrimitiveTopology) -> Self {
        self.topology = topology;
        self
    }

    #[must_use]
    pub fn with_cull_mode(mut self, cull_mode: CullMode) -> Self {
        self.cull_mode = cull_mode;
        self
    }

    #[must_use]
    pub fn with_front_face(mut self, front_face: FrontFace) -> Self {
        self.front_face = front_face;
        self
    }

    #[must_use]
    pub fn with_polygon_mode(mut self, polygon_mode: PolygonMode) -> Self {
        self.polygon_mode = polygon_mode;
        self
    }

    #[must_use]
    pub fn with_push_constants(mut self, bytes: &[u8]) -> Self {
        self.push_constants = PushConstantBytes::new(bytes);
        self
    }

    #[must_use]
    pub fn with_material_push_constants(mut self, pc: MaterialPushConstants) -> Self {
        self.push_constants = pc.to_push_constants();
        self
    }

    #[must_use]
    pub fn with_pbr_push_constants(mut self, pc: PbrMaterialPushConstants) -> Self {
        self.push_constants = pc.to_push_constants();
        self
    }

    #[inline]
    #[must_use]
    pub fn program_for_phase(&self, phase: DrawPhase) -> ShaderProgramId {
        self.phase_programs
            .get(&phase)
            .copied()
            .unwrap_or(self.program)
    }

    #[inline]
    #[must_use]
    pub fn pipeline_key(&self, phase: DrawPhase, vertex_layout_hash: u64) -> PipelineKey {
        PipelineKey {
            program: self.program_for_phase(phase),
            phase,
            vertex_layout_hash,
            topology: self.topology,
            cull_mode: self.cull_mode,
            front_face: self.front_face,
            polygon_mode: self.polygon_mode,
        }
    }
}

struct MaterialSlot {
    desc: MaterialDesc,
    sort_id: u16,
    epoch: AssetEpoch,
    variants: HashMap<(DrawPhase, u64), CachedPipeline>,
}

/// Concrete, `Send + Sync` [`MaterialResolver`] mapping `(MaterialId, DrawPhase, vertex_layout_hash)`
/// to compiled RHI [`replicant_rhi::PipelineId`]s and inline material push constants.
///
/// Designed for Replicant's split-thread execution model:
/// - **Main thread**: create materials, update push constants, and bake/prepare GPU PSOs via
///   [`Self::prepare_pipeline`] / [`Self::prepare_material_for_layout`] (with `&mut GraphicsEngine`).
/// - **Worker threads**: lock-free read-only resolution via [`MaterialResolver::resolve_material`]
///   during [`crate::draw_list::DrawListCompiler::compile_frame_parallel`].
pub struct MaterialRegistry {
    materials: HandlePool<MaterialTag, MaterialSlot>,
    next_sort_id: u16,
    global_epoch: AssetEpoch,
}

impl Default for MaterialRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl MaterialRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self {
            materials: HandlePool::new(),
            next_sort_id: 1,
            global_epoch: AssetEpoch(1),
        }
    }

    #[inline]
    #[must_use]
    pub const fn global_epoch(&self) -> AssetEpoch {
        self.global_epoch
    }

    fn bump_global_epoch(&mut self) -> AssetEpoch {
        self.global_epoch = AssetEpoch(self.global_epoch.0.wrapping_add(1).max(1));
        self.global_epoch
    }

    /// Creates a new material entry and returns its generational [`MaterialId`].
    pub fn create_material(&mut self, desc: MaterialDesc) -> MaterialId {
        let sort_id = self.next_sort_id;
        self.next_sort_id = self.next_sort_id.saturating_add(1).max(1);
        let epoch = self.bump_global_epoch();
        self.materials.insert(MaterialSlot {
            desc,
            sort_id,
            epoch,
            variants: HashMap::new(),
        })
    }

    #[must_use]
    pub fn get_desc(&self, id: MaterialId) -> Option<&MaterialDesc> {
        self.materials.get(id).map(|slot| &slot.desc)
    }

    #[must_use]
    pub fn material_epoch(&self, id: MaterialId) -> Option<AssetEpoch> {
        self.materials.get(id).map(|slot| slot.epoch)
    }

    /// Updates a material's inline push-constant payload and increments its [`AssetEpoch`]
    /// so cross-frame `PacketCache` entries invalidate automatically.
    pub fn set_push_constants(&mut self, id: MaterialId, bytes: &[u8]) -> bool {
        let new_pc = PushConstantBytes::new(bytes);
        let next_epoch = AssetEpoch(self.global_epoch.0.wrapping_add(1).max(1));
        let Some(slot) = self.materials.get_mut(id) else {
            return false;
        };
        slot.desc.push_constants = new_pc;
        slot.epoch = next_epoch;
        self.global_epoch = next_epoch;
        true
    }

    /// Convenience wrapper around [`Self::set_push_constants`] for [`MaterialPushConstants`].
    pub fn set_material_push_constants(
        &mut self,
        id: MaterialId,
        pc: MaterialPushConstants,
    ) -> bool {
        self.set_push_constants(id, &pc.to_le_bytes())
    }

    /// Convenience wrapper around [`Self::set_push_constants`] for [`PbrMaterialPushConstants`].
    pub fn set_pbr_push_constants(
        &mut self,
        id: MaterialId,
        pc: PbrMaterialPushConstants,
    ) -> bool {
        self.set_push_constants(id, &pc.to_le_bytes())
    }

    /// Directly binds a pre-resolved [`CachedPipeline`] for `(id, phase, vertex_layout_hash)`.
    ///
    /// Useful for headless/CPU unit tests or externally compiled pipelines.
    pub fn bind_variant(
        &mut self,
        id: MaterialId,
        phase: DrawPhase,
        vertex_layout_hash: u64,
        pipeline: CachedPipeline,
    ) -> bool {
        let next_epoch = AssetEpoch(self.global_epoch.0.wrapping_add(1).max(1));
        let Some(slot) = self.materials.get_mut(id) else {
            return false;
        };
        slot.variants.insert((phase, vertex_layout_hash), pipeline);
        slot.epoch = next_epoch;
        self.global_epoch = next_epoch;
        true
    }

    /// Compiles (or retrieves from `pipelines`) the GPU pipeline for `(id, phase, vertex_layout_hash)`
    /// and binds it into the material's lock-free lookup table.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_pipeline(
        &mut self,
        id: MaterialId,
        phase: DrawPhase,
        vertex_layout_hash: u64,
        engine: &mut GraphicsEngine,
        pipelines: &mut PipelineRegistry,
        shaders: &mut ShaderLibrary,
        layouts: &VertexLayoutRegistry,
        targets: &PhaseTargetTable,
    ) -> RhiResult<CachedPipeline> {
        let key = {
            let slot = self.materials.get(id).ok_or(RhiError::InvalidHandle {
                resource_kind: "material",
            })?;
            slot.desc.pipeline_key(phase, vertex_layout_hash)
        };

        let cached = pipelines.get_or_create(engine, shaders, layouts, targets, key)?;
        self.bind_variant(id, phase, vertex_layout_hash, cached);
        Ok(cached)
    }

    /// Prepares GPU pipelines for every phase enabled in the material's `supported_phases`
    /// that also has a template in `targets`, returning the number of prepared variants.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_material_for_layout(
        &mut self,
        id: MaterialId,
        vertex_layout_hash: u64,
        engine: &mut GraphicsEngine,
        pipelines: &mut PipelineRegistry,
        shaders: &mut ShaderLibrary,
        layouts: &VertexLayoutRegistry,
        targets: &PhaseTargetTable,
    ) -> RhiResult<usize> {
        let supported = self
            .materials
            .get(id)
            .ok_or(RhiError::InvalidHandle {
                resource_kind: "material",
            })?
            .desc
            .supported_phases;

        let mut prepared = 0usize;
        for phase in DrawPhase::ALL {
            if supported.contains(phase) && targets.get(phase).is_some() {
                self.prepare_pipeline(
                    id,
                    phase,
                    vertex_layout_hash,
                    engine,
                    pipelines,
                    shaders,
                    layouts,
                    targets,
                )?;
                prepared += 1;
            }
        }
        Ok(prepared)
    }

    /// Removes a material from the registry.
    pub fn remove_material(&mut self, id: MaterialId) -> bool {
        if self.materials.remove(id).is_some() {
            self.bump_global_epoch();
            true
        } else {
            false
        }
    }

    /// Clears all bound pipeline variants on a material (e.g., after [`PipelineRegistry::invalidate_all`])
    /// and bumps its [`AssetEpoch`].
    pub fn clear_material_variants(&mut self, id: MaterialId) -> bool {
        let next_epoch = AssetEpoch(self.global_epoch.0.wrapping_add(1).max(1));
        let Some(slot) = self.materials.get_mut(id) else {
            return false;
        };
        slot.variants.clear();
        slot.epoch = next_epoch;
        self.global_epoch = next_epoch;
        true
    }

    /// Clears bound pipeline variants on every material referencing any program in `programs`,
    /// bumps their [`AssetEpoch`]s, and returns the affected [`MaterialId`]s for immediate re-baking.
    pub fn invalidate_programs(&mut self, programs: &[ShaderProgramId]) -> Vec<MaterialId> {
        if programs.is_empty() {
            return Vec::new();
        }
        let affected: Vec<MaterialId> = self
            .materials
            .iter()
            .filter_map(|(id, slot)| {
                let uses = programs.contains(&slot.desc.program)
                    || slot
                        .desc
                        .phase_programs
                        .values()
                        .any(|p| programs.contains(p));
                uses.then_some(id)
            })
            .collect();

        for &id in &affected {
            self.clear_material_variants(id);
        }
        affected
    }
}

impl MaterialResolver for MaterialRegistry {
    fn resolve_material(
        &self,
        material: MaterialId,
        phase: DrawPhase,
        vertex_layout_hash: u64,
    ) -> Option<ResolvedMaterial<'_>> {
        let slot = self.materials.get(material)?;
        let cached = slot.variants.get(&(phase, vertex_layout_hash))?;
        let push_constants = if cached.push_constant_bytes == 0 {
            &[]
        } else {
            slot.desc.push_constants.as_slice()
        };
        Some(ResolvedMaterial {
            pipeline: cached.id,
            pipeline_sort_id: cached.sort_id,
            material_sort_id: slot.sort_id,
            push_constants,
            epoch: slot.epoch,
        })
    }
}
