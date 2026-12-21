use std::collections::HashMap;

use glam::{Mat4, Vec3};
use replicant_rhi::{
    BindlessCubemapIndex, BindlessRwStorageBufferIndex, BindlessSamplerIndex,
    BindlessStorageBufferIndex, BindlessTextureIndex, BufferDesc, BufferId, BufferUsage,
    MemoryLocation, PushConstantBytes, RhiError, RhiResult, VertexAttributeDesc,
    VertexBufferLayoutDesc, VertexFormat, VertexStepMode,
};

use crate::GraphicsEngine;
use crate::draw_list::VertexStreamBinding;

/// Standard per-vertex payload matching `shaders/mesh_unlit.slang` (slot 0, 48 bytes).
///
/// Layout:
/// - `position`: `[f32; 3]` at location 0, offset 0
/// - `normal`:   `[f32; 3]` at location 1, offset 12
/// - `uv`:       `[f32; 2]` at location 2, offset 24
/// - `color`:    `[f32; 4]` at location 3, offset 32
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

impl MeshVertex {
    pub const STRIDE: u32 = 48;

    #[inline]
    #[must_use]
    pub const fn new(
        position: [f32; 3],
        normal: [f32; 3],
        uv: [f32; 2],
        color: [f32; 4],
    ) -> Self {
        Self {
            position,
            normal,
            uv,
            color,
        }
    }

    /// Convenience constructor for unlit/color-only vertices (defaults `normal` to `+Y` and `uv` to `(0, 0)`).
    #[inline]
    #[must_use]
    pub const fn from_pos_color(position: [f32; 3], color: [f32; 4]) -> Self {
        Self {
            position,
            normal: [0.0, 1.0, 0.0],
            uv: [0.0, 0.0],
            color,
        }
    }

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 48] {
        let mut out = [0u8; 48];
        for (i, v) in self.position.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.normal.iter().enumerate() {
            out[12 + i * 4..12 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.uv.iter().enumerate() {
            out[24 + i * 4..24 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.color.iter().enumerate() {
            out[32 + i * 4..32 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// Packs a slice of [`MeshVertex`] into contiguous little-endian bytes for GPU upload.
#[must_use]
pub fn pack_vertices(vertices: &[MeshVertex]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vertices.len() * MeshVertex::STRIDE as usize);
    for &v in vertices {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// Standard per-instance payload matching `shaders/mesh_unlit.slang` and `shaders/mesh_pbr.slang`
/// (slot 1, 144 bytes).
///
/// Layout:
/// - `mvp`:   `[[f32; 4]; 4]` column-major clip transform at locations `4..7`, offsets `0..64`
/// - `tint`:  `[f32; 4]` RGBA multiplier at location `8`, offset `64..80`
/// - `model`: `[[f32; 4]; 4]` column-major world transform at locations `9..12`, offsets `80..144`
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InstanceData {
    pub mvp: [[f32; 4]; 4],
    pub tint: [f32; 4],
    pub model: [[f32; 4]; 4],
}

impl Default for InstanceData {
    fn default() -> Self {
        Self::identity()
    }
}

impl InstanceData {
    pub const STRIDE: u32 = 144;

    const IDENTITY_MAT4: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    #[inline]
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            mvp: Self::IDENTITY_MAT4,
            tint: [1.0, 1.0, 1.0, 1.0],
            model: Self::IDENTITY_MAT4,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_mvp(mvp: [[f32; 4]; 4]) -> Self {
        Self {
            mvp,
            tint: [1.0, 1.0, 1.0, 1.0],
            model: Self::IDENTITY_MAT4,
        }
    }

    #[inline]
    #[must_use]
    pub fn from_mat4(mvp: Mat4) -> Self {
        Self::from_mvp(mvp.to_cols_array_2d())
    }

    #[inline]
    #[must_use]
    pub fn from_mvp_and_model(mvp: Mat4, model: Mat4) -> Self {
        Self {
            mvp: mvp.to_cols_array_2d(),
            tint: [1.0, 1.0, 1.0, 1.0],
            model: model.to_cols_array_2d(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_tint(mut self, tint: [f32; 4]) -> Self {
        self.tint = tint;
        self
    }

    #[inline]
    #[must_use]
    pub fn with_model(mut self, model: Mat4) -> Self {
        self.model = model.to_cols_array_2d();
        self
    }

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 144] {
        let mut out = [0u8; 144];
        let mut offset = 0;
        for col in self.mvp {
            for v in col {
                out[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
                offset += 4;
            }
        }
        for v in self.tint {
            out[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
            offset += 4;
        }
        for col in self.model {
            for v in col {
                out[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
                offset += 4;
            }
        }
        out
    }
}

/// Packs a slice of [`InstanceData`] into contiguous little-endian bytes for GPU upload.
#[must_use]
pub fn pack_instances(instances: &[InstanceData]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(instances.len() * InstanceData::STRIDE as usize);
    for &inst in instances {
        bytes.extend_from_slice(&inst.to_le_bytes());
    }
    bytes
}

/// Material-scoped push-constant block matching `MaterialPushConstants` in `shaders/mesh_unlit.slang`
/// (48 bytes, 4-byte aligned, `<= MAX_PUSH_CONSTANT_BYTES`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialPushConstants {
    pub base_color: [f32; 4],
    pub params: [f32; 4],
    pub albedo_texture: BindlessTextureIndex,
    pub albedo_sampler: BindlessSamplerIndex,
    pub _pad: [u32; 2],
}

impl Default for MaterialPushConstants {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            params: [0.0; 4],
            albedo_texture: BindlessTextureIndex::INVALID,
            albedo_sampler: BindlessSamplerIndex::INVALID,
            _pad: [0; 2],
        }
    }
}

impl MaterialPushConstants {
    pub const SIZE_BYTES: u32 = 48;

    #[inline]
    #[must_use]
    pub const fn from_color(base_color: [f32; 4]) -> Self {
        Self {
            base_color,
            params: [0.0; 4],
            albedo_texture: BindlessTextureIndex::INVALID,
            albedo_sampler: BindlessSamplerIndex::INVALID,
            _pad: [0; 2],
        }
    }

    /// Attaches a bindless albedo texture and sampler to this material's push constants.
    #[inline]
    #[must_use]
    pub const fn with_albedo_texture(
        mut self,
        texture: BindlessTextureIndex,
        sampler: BindlessSamplerIndex,
    ) -> Self {
        self.albedo_texture = texture;
        self.albedo_sampler = sampler;
        self
    }

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 48] {
        let mut out = [0u8; 48];
        for (i, v) in self.base_color.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.params.iter().enumerate() {
            out[16 + i * 4..16 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        out[32..36].copy_from_slice(&self.albedo_texture.raw().to_le_bytes());
        out[36..40].copy_from_slice(&self.albedo_sampler.raw().to_le_bytes());
        out[40..44].copy_from_slice(&self._pad[0].to_le_bytes());
        out[44..48].copy_from_slice(&self._pad[1].to_le_bytes());
        out
    }

    #[must_use]
    pub fn to_push_constants(self) -> PushConstantBytes {
        PushConstantBytes::new(&self.to_le_bytes())
    }
}

/// Flag bit in [`PbrMaterialPushConstants::flags`] enabling alpha-mask discard when
/// `albedo.a < alpha_cutoff`.
pub const PBR_FLAG_ALPHA_MASK: u32 = 1 << 0;

/// Flag bit in [`PbrMaterialPushConstants::flags`] instructing `mesh_pbr.slang` to output
/// linear HDR radiance directly (skipping inline ACES tonemapping) for multi-pass HDR pipelines.
pub const PBR_FLAG_OUTPUT_LINEAR_HDR: u32 = 1 << 1;

/// Material-scoped push-constant block matching `PbrMaterialPushConstants` in
/// `shaders/mesh_pbr.slang` (96 bytes, 4-byte aligned, `<= MAX_PUSH_CONSTANT_BYTES`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PbrMaterialPushConstants {
    pub base_color_factor: [f32; 4],
    pub emissive_factor: [f32; 3],
    pub alpha_cutoff: f32,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub base_color_texture: BindlessTextureIndex,
    pub base_color_sampler: BindlessSamplerIndex,
    pub metallic_roughness_texture: BindlessTextureIndex,
    pub metallic_roughness_sampler: BindlessSamplerIndex,
    pub normal_texture: BindlessTextureIndex,
    pub normal_sampler: BindlessSamplerIndex,
    pub occlusion_texture: BindlessTextureIndex,
    pub occlusion_sampler: BindlessSamplerIndex,
    pub emissive_texture: BindlessTextureIndex,
    pub emissive_sampler: BindlessSamplerIndex,
    pub scene_buffer: BindlessStorageBufferIndex,
    pub flags: u32,
}

impl Default for PbrMaterialPushConstants {
    fn default() -> Self {
        Self {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            emissive_factor: [0.0, 0.0, 0.0],
            alpha_cutoff: 0.5,
            metallic_factor: 1.0,
            roughness_factor: 1.0,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            base_color_texture: BindlessTextureIndex::INVALID,
            base_color_sampler: BindlessSamplerIndex::INVALID,
            metallic_roughness_texture: BindlessTextureIndex::INVALID,
            metallic_roughness_sampler: BindlessSamplerIndex::INVALID,
            normal_texture: BindlessTextureIndex::INVALID,
            normal_sampler: BindlessSamplerIndex::INVALID,
            occlusion_texture: BindlessTextureIndex::INVALID,
            occlusion_sampler: BindlessSamplerIndex::INVALID,
            emissive_texture: BindlessTextureIndex::INVALID,
            emissive_sampler: BindlessSamplerIndex::INVALID,
            scene_buffer: BindlessStorageBufferIndex::INVALID,
            flags: 0,
        }
    }
}

impl PbrMaterialPushConstants {
    pub const SIZE_BYTES: u32 = 96;

    #[inline]
    #[must_use]
    pub const fn from_base_color(base_color_factor: [f32; 4]) -> Self {
        Self {
            base_color_factor,
            emissive_factor: [0.0, 0.0, 0.0],
            alpha_cutoff: 0.5,
            metallic_factor: 0.0,
            roughness_factor: 0.5,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            base_color_texture: BindlessTextureIndex::INVALID,
            base_color_sampler: BindlessSamplerIndex::INVALID,
            metallic_roughness_texture: BindlessTextureIndex::INVALID,
            metallic_roughness_sampler: BindlessSamplerIndex::INVALID,
            normal_texture: BindlessTextureIndex::INVALID,
            normal_sampler: BindlessSamplerIndex::INVALID,
            occlusion_texture: BindlessTextureIndex::INVALID,
            occlusion_sampler: BindlessSamplerIndex::INVALID,
            emissive_texture: BindlessTextureIndex::INVALID,
            emissive_sampler: BindlessSamplerIndex::INVALID,
            scene_buffer: BindlessStorageBufferIndex::INVALID,
            flags: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_metallic_roughness(mut self, metallic: f32, roughness: f32) -> Self {
        self.metallic_factor = metallic;
        self.roughness_factor = roughness;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_emissive_factor(mut self, emissive: [f32; 3]) -> Self {
        self.emissive_factor = emissive;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_alpha_mask(mut self, cutoff: f32) -> Self {
        self.alpha_cutoff = cutoff;
        self.flags |= PBR_FLAG_ALPHA_MASK;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_base_color_texture(
        mut self,
        texture: BindlessTextureIndex,
        sampler: BindlessSamplerIndex,
    ) -> Self {
        self.base_color_texture = texture;
        self.base_color_sampler = sampler;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_metallic_roughness_texture(
        mut self,
        texture: BindlessTextureIndex,
        sampler: BindlessSamplerIndex,
    ) -> Self {
        self.metallic_roughness_texture = texture;
        self.metallic_roughness_sampler = sampler;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_normal_texture(
        mut self,
        texture: BindlessTextureIndex,
        sampler: BindlessSamplerIndex,
        scale: f32,
    ) -> Self {
        self.normal_texture = texture;
        self.normal_sampler = sampler;
        self.normal_scale = scale;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_occlusion_texture(
        mut self,
        texture: BindlessTextureIndex,
        sampler: BindlessSamplerIndex,
        strength: f32,
    ) -> Self {
        self.occlusion_texture = texture;
        self.occlusion_sampler = sampler;
        self.occlusion_strength = strength;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_emissive_texture(
        mut self,
        texture: BindlessTextureIndex,
        sampler: BindlessSamplerIndex,
    ) -> Self {
        self.emissive_texture = texture;
        self.emissive_sampler = sampler;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_scene_buffer(mut self, scene_buffer: BindlessStorageBufferIndex) -> Self {
        self.scene_buffer = scene_buffer;
        self
    }

    /// Instructs `mesh_pbr.slang` to output linear HDR radiance without inline ACES tonemapping.
    #[inline]
    #[must_use]
    pub const fn with_linear_hdr_output(mut self, enabled: bool) -> Self {
        if enabled {
            self.flags |= PBR_FLAG_OUTPUT_LINEAR_HDR;
        } else {
            self.flags &= !PBR_FLAG_OUTPUT_LINEAR_HDR;
        }
        self
    }

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 96] {
        let mut out = [0u8; 96];
        for (i, v) in self.base_color_factor.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.emissive_factor.iter().enumerate() {
            out[16 + i * 4..16 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        out[28..32].copy_from_slice(&self.alpha_cutoff.to_le_bytes());
        out[32..36].copy_from_slice(&self.metallic_factor.to_le_bytes());
        out[36..40].copy_from_slice(&self.roughness_factor.to_le_bytes());
        out[40..44].copy_from_slice(&self.normal_scale.to_le_bytes());
        out[44..48].copy_from_slice(&self.occlusion_strength.to_le_bytes());
        out[48..52].copy_from_slice(&self.base_color_texture.raw().to_le_bytes());
        out[52..56].copy_from_slice(&self.base_color_sampler.raw().to_le_bytes());
        out[56..60].copy_from_slice(&self.metallic_roughness_texture.raw().to_le_bytes());
        out[60..64].copy_from_slice(&self.metallic_roughness_sampler.raw().to_le_bytes());
        out[64..68].copy_from_slice(&self.normal_texture.raw().to_le_bytes());
        out[68..72].copy_from_slice(&self.normal_sampler.raw().to_le_bytes());
        out[72..76].copy_from_slice(&self.occlusion_texture.raw().to_le_bytes());
        out[76..80].copy_from_slice(&self.occlusion_sampler.raw().to_le_bytes());
        out[80..84].copy_from_slice(&self.emissive_texture.raw().to_le_bytes());
        out[84..88].copy_from_slice(&self.emissive_sampler.raw().to_le_bytes());
        out[88..92].copy_from_slice(&self.scene_buffer.raw().to_le_bytes());
        out[92..96].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    #[must_use]
    pub fn to_push_constants(self) -> PushConstantBytes {
        PushConstantBytes::new(&self.to_le_bytes())
    }
}

/// Discriminant stored in [`GpuPunctualLight::light_type`] matching `shaders/mesh_pbr.slang`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PunctualLightType {
    Point = 0,
    Spot = 1,
}

/// GPU-ready punctual light record (Point or Spot, 64 bytes, 16-byte aligned) stored in the
/// per-frame bindless punctual-light storage buffer (`g_buffers[punctual_light_buffer]`).
///
/// Layout:
/// - `position_range`:  `xyz` = world-space position, `w` = cutoff range (> 0)
/// - `color_intensity`: `rgb` = linear RGB color, `w` = intensity
/// - `direction_type`:  `xyz` = normalized spot direction (light travel dir), `w` = `f32::from_bits(type)`
/// - `spot_params`:     `x` = `cos(outer)`, `y` = `1 / max(cos(inner) - cos(outer), 1e-4)`,
///                      `z` = `1 / (range * range)`, `w` = sphere radius
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuPunctualLight {
    pub position_range: [f32; 4],
    pub color_intensity: [f32; 4],
    pub direction_type: [f32; 4],
    pub spot_params: [f32; 4],
}

impl GpuPunctualLight {
    pub const SIZE_BYTES: u64 = 64;

    /// Constructs a GPU point light record.
    #[must_use]
    pub fn point(position: Vec3, color: [f32; 3], intensity: f32, range: f32, radius: f32) -> Self {
        let range = range.max(1e-3);
        Self {
            position_range: [position.x, position.y, position.z, range],
            color_intensity: [color[0], color[1], color[2], intensity.max(0.0)],
            direction_type: [0.0, -1.0, 0.0, f32::from_bits(PunctualLightType::Point as u32)],
            spot_params: [0.0, 0.0, 1.0 / (range * range), radius.max(0.0)],
        }
    }

    /// Constructs a GPU spot light record (`direction` is the world-space direction the cone points).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn spot(
        position: Vec3,
        direction: Vec3,
        color: [f32; 3],
        intensity: f32,
        range: f32,
        inner_cone_angle: f32,
        outer_cone_angle: f32,
    ) -> Self {
        let range = range.max(1e-3);
        let dir = direction.normalize_or(Vec3::NEG_Z);
        let outer = outer_cone_angle.clamp(1e-3, std::f32::consts::FRAC_PI_2);
        let inner = inner_cone_angle.clamp(0.0, outer);
        let cos_outer = outer.cos();
        let cos_inner = inner.cos();
        let inv_cos_diff = 1.0 / (cos_inner - cos_outer).max(1e-4);
        Self {
            position_range: [position.x, position.y, position.z, range],
            color_intensity: [color[0], color[1], color[2], intensity.max(0.0)],
            direction_type: [
                dir.x,
                dir.y,
                dir.z,
                f32::from_bits(PunctualLightType::Spot as u32),
            ],
            spot_params: [cos_outer, inv_cos_diff, 1.0 / (range * range), 0.0],
        }
    }

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 64] {
        let mut out = [0u8; 64];
        for (i, v) in self.position_range.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.color_intensity.iter().enumerate() {
            out[16 + i * 4..16 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.direction_type.iter().enumerate() {
            out[32 + i * 4..32 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.spot_params.iter().enumerate() {
            out[48 + i * 4..48 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// Packs a slice of [`GpuPunctualLight`] records into contiguous little-endian bytes for GPU upload.
#[must_use]
pub fn pack_punctual_lights(lights: &[GpuPunctualLight]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(lights.len() * GpuPunctualLight::SIZE_BYTES as usize);
    for &light in lights {
        bytes.extend_from_slice(&light.to_le_bytes());
    }
    bytes
}

/// Per-frame scene lighting, camera, directional shadow, multi-light, cluster, and IBL globals
/// read by `shaders/mesh_pbr.slang` from the global bindless storage-buffer heap
/// (`g_buffers[scene_buffer]`, 256 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneLightingUniforms {
    /// `xyz`: camera world-space position, `w`: exposure multiplier.
    pub camera_position_exposure: [f32; 4],
    /// `xyz`: normalized world-space direction *toward* the directional light, `w`: intensity.
    pub sun_direction_intensity: [f32; 4],
    /// `rgb`: linear directional light color, `a`: unused.
    pub sun_color: [f32; 4],
    /// `rgb`: linear ambient/hemisphere sky color, `a`: ambient intensity.
    pub ambient_color_intensity: [f32; 4],
    /// Column-major directional light view-projection matrix matching the shadow pass camera.
    pub light_view_proj: [[f32; 4]; 4],
    /// Bindless sampled-texture index of the directional shadow map (`INVALID` disables shadows).
    pub shadow_map_texture: BindlessTextureIndex,
    /// Bindless sampler index used to sample the directional shadow map.
    pub shadow_map_sampler: BindlessSamplerIndex,
    /// Slope-scaled depth bias applied during shadow PCF comparison.
    pub shadow_bias: f32,
    /// Shadow darkness weight in `[0.0, 1.0]`.
    pub shadow_strength: f32,
    /// `rgb`: linear hemisphere ground color (fallback when IBL is unbound), `a`: unused.
    pub ambient_ground_color: [f32; 4],
    /// Bindless storage-buffer index holding `GpuPunctualLight[]` (`INVALID` if none).
    pub punctual_light_buffer: BindlessStorageBufferIndex,
    /// Number of active punctual lights in `punctual_light_buffer`.
    pub punctual_light_count: u32,
    /// Bindless storage-buffer index of Clustered Forward+ cell headers (`INVALID` = unclustered).
    pub cluster_grid_buffer: BindlessStorageBufferIndex,
    /// Bindless storage-buffer index of Clustered Forward+ light index list.
    pub cluster_index_buffer: BindlessStorageBufferIndex,
    /// `[tiles_x, tiles_y, slices_z, tile_size_px]` for Clustered Forward+.
    pub cluster_dims: [u32; 4],
    /// `[near, far, z_scale, z_bias]` for logarithmic cluster depth slicing.
    pub cluster_z_params: [f32; 4],
    /// Bindless cubemap index for diffuse IBL irradiance (`INVALID` disables IBL).
    pub ibl_irradiance_cubemap: BindlessCubemapIndex,
    /// Bindless cubemap index for specular prefiltered IBL radiance.
    pub ibl_prefiltered_cubemap: BindlessCubemapIndex,
    /// Bindless 2D texture index for the split-sum BRDF LUT.
    pub ibl_brdf_lut_texture: BindlessTextureIndex,
    /// Bindless sampler index used for IBL sampling.
    pub ibl_sampler: BindlessSamplerIndex,
    /// Diffuse IBL intensity multiplier.
    pub ibl_diffuse_intensity: f32,
    /// Specular IBL intensity multiplier.
    pub ibl_specular_intensity: f32,
    /// Number of mip levels in `ibl_prefiltered_cubemap`.
    pub ibl_prefiltered_mip_count: u32,
    /// Y-axis rotation (radians) applied to environment sampling.
    pub env_rotation_y: f32,
    /// `[width, height, 1/width, 1/height]` of the active render target.
    pub screen_params: [f32; 4],
    /// Row 2 of the camera view matrix (`view_pos.z = dot(view_z_row, vec4(world_pos, 1.0))`)
    /// used for right-handed Clustered Forward+ depth slice lookup (`z_view = -view_pos.z`).
    pub view_z_row: [f32; 4],
}

impl Default for SceneLightingUniforms {
    fn default() -> Self {
        let dir = Vec3::new(0.5, 1.0, 0.4).normalize();
        Self {
            camera_position_exposure: [0.0, 1.5, 4.0, 1.0],
            sun_direction_intensity: [dir.x, dir.y, dir.z, 3.0],
            sun_color: [1.0, 0.98, 0.95, 1.0],
            ambient_color_intensity: [0.22, 0.25, 0.30, 0.35],
            light_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            shadow_map_texture: BindlessTextureIndex::INVALID,
            shadow_map_sampler: BindlessSamplerIndex::INVALID,
            shadow_bias: 0.0025,
            shadow_strength: 1.0,
            ambient_ground_color: [0.10, 0.11, 0.14, 1.0],
            punctual_light_buffer: BindlessStorageBufferIndex::INVALID,
            punctual_light_count: 0,
            cluster_grid_buffer: BindlessStorageBufferIndex::INVALID,
            cluster_index_buffer: BindlessStorageBufferIndex::INVALID,
            cluster_dims: [0; 4],
            cluster_z_params: [0.1, 1000.0, 0.0, 0.0],
            ibl_irradiance_cubemap: BindlessCubemapIndex::INVALID,
            ibl_prefiltered_cubemap: BindlessCubemapIndex::INVALID,
            ibl_brdf_lut_texture: BindlessTextureIndex::INVALID,
            ibl_sampler: BindlessSamplerIndex::INVALID,
            ibl_diffuse_intensity: 1.0,
            ibl_specular_intensity: 1.0,
            ibl_prefiltered_mip_count: 1,
            env_rotation_y: 0.0,
            screen_params: [1280.0, 720.0, 1.0 / 1280.0, 1.0 / 720.0],
            view_z_row: [0.0, 0.0, 1.0, 0.0],
        }
    }
}

impl SceneLightingUniforms {
    pub const SIZE_BYTES: u64 = 272;

    #[must_use]
    pub fn with_camera_position(mut self, pos: Vec3) -> Self {
        self.camera_position_exposure[0] = pos.x;
        self.camera_position_exposure[1] = pos.y;
        self.camera_position_exposure[2] = pos.z;
        self
    }

    #[must_use]
    pub const fn with_exposure(mut self, exposure: f32) -> Self {
        self.camera_position_exposure[3] = exposure;
        self
    }

    #[must_use]
    pub fn with_sun(mut self, direction_toward_light: Vec3, color: [f32; 3], intensity: f32) -> Self {
        let dir = direction_toward_light.normalize_or(Vec3::Y);
        self.sun_direction_intensity = [dir.x, dir.y, dir.z, intensity];
        self.sun_color = [color[0], color[1], color[2], 1.0];
        self
    }

    #[must_use]
    pub const fn with_ambient(mut self, color: [f32; 3], intensity: f32) -> Self {
        self.ambient_color_intensity = [color[0], color[1], color[2], intensity];
        self.ambient_ground_color = [color[0] * 0.45, color[1] * 0.45, color[2] * 0.45, 1.0];
        self
    }

    #[must_use]
    pub const fn with_hemisphere_ambient(
        mut self,
        sky_color: [f32; 3],
        ground_color: [f32; 3],
        intensity: f32,
    ) -> Self {
        self.ambient_color_intensity = [sky_color[0], sky_color[1], sky_color[2], intensity];
        self.ambient_ground_color = [ground_color[0], ground_color[1], ground_color[2], 1.0];
        self
    }

    #[must_use]
    pub fn with_shadow(
        mut self,
        light_view_proj: Mat4,
        shadow_map_texture: BindlessTextureIndex,
        shadow_map_sampler: BindlessSamplerIndex,
        bias: f32,
        strength: f32,
    ) -> Self {
        self.light_view_proj = light_view_proj.to_cols_array_2d();
        self.shadow_map_texture = shadow_map_texture;
        self.shadow_map_sampler = shadow_map_sampler;
        self.shadow_bias = bias;
        self.shadow_strength = strength;
        self
    }

    #[must_use]
    pub const fn with_punctual_lights(
        mut self,
        buffer: BindlessStorageBufferIndex,
        count: u32,
    ) -> Self {
        self.punctual_light_buffer = buffer;
        self.punctual_light_count = count;
        self
    }

    /// Configures Clustered Forward+ lookup metadata for a camera with `view_matrix`, `[near, far]`,
    /// viewport `dimensions`, and cluster grid `(tiles_x, tiles_y, slices_z)`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn with_clustered_lighting(
        mut self,
        cluster_grid_buffer: BindlessStorageBufferIndex,
        cluster_index_buffer: BindlessStorageBufferIndex,
        dims: [u32; 3],
        near: f32,
        far: f32,
        dimensions: (u32, u32),
        view_matrix: Mat4,
    ) -> Self {
        let near = near.max(1e-4);
        let far = far.max(near + 1e-3);
        let slices_z = dims[2].max(1) as f32;
        let ln_ratio = (far / near).ln().max(1e-5);
        let z_scale = slices_z / ln_ratio;
        let z_bias = -slices_z * near.ln() / ln_ratio;
        let w = dimensions.0.max(1) as f32;
        let h = dimensions.1.max(1) as f32;

        self.cluster_grid_buffer = cluster_grid_buffer;
        self.cluster_index_buffer = cluster_index_buffer;
        self.cluster_dims = [dims[0].max(1), dims[1].max(1), dims[2].max(1), 0];
        self.cluster_z_params = [near, far, z_scale, z_bias];
        self.screen_params = [w, h, 1.0 / w, 1.0 / h];
        self.view_z_row = view_matrix.row(2).to_array();
        self
    }

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 272] {
        let mut out = [0u8; 272];
        for (i, v) in self.camera_position_exposure.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.sun_direction_intensity.iter().enumerate() {
            out[16 + i * 4..16 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.sun_color.iter().enumerate() {
            out[32 + i * 4..32 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.ambient_color_intensity.iter().enumerate() {
            out[48 + i * 4..48 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut offset = 64;
        for col in self.light_view_proj {
            for v in col {
                out[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
                offset += 4;
            }
        }
        out[128..132].copy_from_slice(&self.shadow_map_texture.raw().to_le_bytes());
        out[132..136].copy_from_slice(&self.shadow_map_sampler.raw().to_le_bytes());
        out[136..140].copy_from_slice(&self.shadow_bias.to_le_bytes());
        out[140..144].copy_from_slice(&self.shadow_strength.to_le_bytes());
        for (i, v) in self.ambient_ground_color.iter().enumerate() {
            out[144 + i * 4..144 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        out[160..164].copy_from_slice(&self.punctual_light_buffer.raw().to_le_bytes());
        out[164..168].copy_from_slice(&self.punctual_light_count.to_le_bytes());
        out[168..172].copy_from_slice(&self.cluster_grid_buffer.raw().to_le_bytes());
        out[172..176].copy_from_slice(&self.cluster_index_buffer.raw().to_le_bytes());
        for (i, v) in self.cluster_dims.iter().enumerate() {
            out[176 + i * 4..176 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.cluster_z_params.iter().enumerate() {
            out[192 + i * 4..192 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        out[208..212].copy_from_slice(&self.ibl_irradiance_cubemap.raw().to_le_bytes());
        out[212..216].copy_from_slice(&self.ibl_prefiltered_cubemap.raw().to_le_bytes());
        out[216..220].copy_from_slice(&self.ibl_brdf_lut_texture.raw().to_le_bytes());
        out[220..224].copy_from_slice(&self.ibl_sampler.raw().to_le_bytes());
        out[224..228].copy_from_slice(&self.ibl_diffuse_intensity.to_le_bytes());
        out[228..232].copy_from_slice(&self.ibl_specular_intensity.to_le_bytes());
        out[232..236].copy_from_slice(&self.ibl_prefiltered_mip_count.to_le_bytes());
        out[236..240].copy_from_slice(&self.env_rotation_y.to_le_bytes());
        for (i, v) in self.screen_params.iter().enumerate() {
            out[240 + i * 4..240 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in self.view_z_row.iter().enumerate() {
            out[256 + i * 4..256 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// Push-constant payload matching `ClusterBuildPushConstants` in `shaders/cluster_build_bounds.slang`
/// (96 bytes, 4-byte aligned, `<= MAX_PUSH_CONSTANT_BYTES`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterBuildPushConstants {
    pub inv_proj: [[f32; 4]; 4],
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub slices_z: u32,
    pub cluster_bounds_rw_buf: BindlessRwStorageBufferIndex,
    pub z_near: f32,
    pub z_far: f32,
    pub cluster_counter_rw_buf: BindlessRwStorageBufferIndex,
    pub _pad0: u32,
}

impl ClusterBuildPushConstants {
    pub const SIZE_BYTES: u32 = 96;

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 96] {
        let mut out = [0u8; 96];
        let mut offset = 0;
        for col in self.inv_proj {
            for v in col {
                out[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
                offset += 4;
            }
        }
        out[64..68].copy_from_slice(&self.tiles_x.to_le_bytes());
        out[68..72].copy_from_slice(&self.tiles_y.to_le_bytes());
        out[72..76].copy_from_slice(&self.slices_z.to_le_bytes());
        out[76..80].copy_from_slice(&self.cluster_bounds_rw_buf.raw().to_le_bytes());
        out[80..84].copy_from_slice(&self.z_near.to_le_bytes());
        out[84..88].copy_from_slice(&self.z_far.to_le_bytes());
        out[88..92].copy_from_slice(&self.cluster_counter_rw_buf.raw().to_le_bytes());
        out[92..96].copy_from_slice(&self._pad0.to_le_bytes());
        out
    }
}

/// Push-constant payload matching `ClusterCullPushConstants` in `shaders/cluster_light_cull.slang`
/// (100 bytes, 4-byte aligned, `<= MAX_PUSH_CONSTANT_BYTES`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterCullPushConstants {
    pub view_matrix: [[f32; 4]; 4],
    pub cluster_bounds_buf: BindlessStorageBufferIndex,
    pub punctual_light_buf: BindlessStorageBufferIndex,
    pub cluster_grid_rw_buf: BindlessRwStorageBufferIndex,
    pub cluster_indices_rw_buf: BindlessRwStorageBufferIndex,
    pub cluster_counter_rw_buf: BindlessRwStorageBufferIndex,
    pub punctual_light_count: u32,
    pub total_clusters: u32,
    pub max_lights_per_cluster: u32,
    pub max_total_indices: u32,
}

impl ClusterCullPushConstants {
    pub const SIZE_BYTES: u32 = 100;

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 100] {
        let mut out = [0u8; 100];
        let mut offset = 0;
        for col in self.view_matrix {
            for v in col {
                out[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
                offset += 4;
            }
        }
        out[64..68].copy_from_slice(&self.cluster_bounds_buf.raw().to_le_bytes());
        out[68..72].copy_from_slice(&self.punctual_light_buf.raw().to_le_bytes());
        out[72..76].copy_from_slice(&self.cluster_grid_rw_buf.raw().to_le_bytes());
        out[76..80].copy_from_slice(&self.cluster_indices_rw_buf.raw().to_le_bytes());
        out[80..84].copy_from_slice(&self.cluster_counter_rw_buf.raw().to_le_bytes());
        out[84..88].copy_from_slice(&self.punctual_light_count.to_le_bytes());
        out[88..92].copy_from_slice(&self.total_clusters.to_le_bytes());
        out[92..96].copy_from_slice(&self.max_lights_per_cluster.to_le_bytes());
        out[96..100].copy_from_slice(&self.max_total_indices.to_le_bytes());
        out
    }
}

/// Push-constant payload matching `BloomExtractPushConstants` in `shaders/bloom_extract.slang`
/// (32 bytes, 4-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BloomExtractPushConstants {
    pub src_hdr_tex: BindlessTextureIndex,
    pub linear_sampler: BindlessSamplerIndex,
    pub dst_bloom_rw_tex: replicant_rhi::BindlessStorageTextureIndex,
    pub dst_width: u32,
    pub dst_height: u32,
    pub threshold: f32,
    pub soft_knee: f32,
    pub intensity: f32,
}

impl BloomExtractPushConstants {
    pub const SIZE_BYTES: u32 = 32;

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..4].copy_from_slice(&self.src_hdr_tex.raw().to_le_bytes());
        out[4..8].copy_from_slice(&self.linear_sampler.raw().to_le_bytes());
        out[8..12].copy_from_slice(&self.dst_bloom_rw_tex.raw().to_le_bytes());
        out[12..16].copy_from_slice(&self.dst_width.to_le_bytes());
        out[16..20].copy_from_slice(&self.dst_height.to_le_bytes());
        out[20..24].copy_from_slice(&self.threshold.to_le_bytes());
        out[24..28].copy_from_slice(&self.soft_knee.to_le_bytes());
        out[28..32].copy_from_slice(&self.intensity.to_le_bytes());
        out
    }
}

/// Push-constant payload matching `TonemapPushConstants` in `shaders/tonemap.slang`
/// (32 bytes, 4-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TonemapPushConstants {
    pub hdr_tex: BindlessTextureIndex,
    pub bloom_tex: BindlessTextureIndex,
    pub linear_sampler: BindlessSamplerIndex,
    pub exposure: f32,
    pub bloom_strength: f32,
    pub flags: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

impl TonemapPushConstants {
    pub const SIZE_BYTES: u32 = 32;

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..4].copy_from_slice(&self.hdr_tex.raw().to_le_bytes());
        out[4..8].copy_from_slice(&self.bloom_tex.raw().to_le_bytes());
        out[8..12].copy_from_slice(&self.linear_sampler.raw().to_le_bytes());
        out[12..16].copy_from_slice(&self.exposure.to_le_bytes());
        out[16..20].copy_from_slice(&self.bloom_strength.to_le_bytes());
        out[20..24].copy_from_slice(&self.flags.to_le_bytes());
        out[24..28].copy_from_slice(&self._pad0.to_le_bytes());
        out[28..32].copy_from_slice(&self._pad1.to_le_bytes());
        out
    }
}

#[derive(Debug)]
struct LightingFrameSlot {
    header_buf: BufferId,
    header_bindless: BindlessStorageBufferIndex,
    lights_buf: BufferId,
    lights_bindless: BindlessStorageBufferIndex,
    lights_capacity: usize,
}

/// Ring-buffered pool of host-visible bindless storage buffers holding [`SceneLightingUniforms`]
/// and dynamic [`GpuPunctualLight`] arrays (one slot per `engine.frames_in_flight()`).
#[derive(Debug)]
pub struct FrameSceneLightingPool {
    slots: Vec<LightingFrameSlot>,
    cursor: usize,
    label_prefix: Option<String>,
}

impl FrameSceneLightingPool {
    const INITIAL_LIGHT_CAPACITY: usize = 64;

    /// Allocates one `CpuToGpu | BufferUsage::STORAGE` header + punctual-light buffer pair
    /// per in-flight frame slot.
    pub fn new(engine: &mut GraphicsEngine, label_prefix: Option<&str>) -> RhiResult<Self> {
        let count = engine.frames_in_flight().max(1);
        let mut slots = Vec::with_capacity(count);
        for i in 0..count {
            let header_label = label_prefix.map(|p| format!("{p}_slot{i}"));
            let lights_label = label_prefix.map(|p| format!("{p}_lights_slot{i}"));
            match Self::allocate_slot(
                engine,
                header_label,
                lights_label,
                Self::INITIAL_LIGHT_CAPACITY,
            ) {
                Ok(slot) => slots.push(slot),
                Err(err) => {
                    for prev in slots {
                        let _ = engine.retire_buffer(prev.header_buf);
                        let _ = engine.retire_buffer(prev.lights_buf);
                    }
                    return Err(err);
                }
            }
        }
        Ok(Self {
            slots,
            cursor: 0,
            label_prefix: label_prefix.map(ToOwned::to_owned),
        })
    }

    fn allocate_storage_buffer(
        engine: &mut GraphicsEngine,
        label: Option<String>,
        size_bytes: u64,
    ) -> RhiResult<(BufferId, BindlessStorageBufferIndex)> {
        let id = engine.create_buffer(BufferDesc {
            label,
            size_bytes,
            usage: BufferUsage::STORAGE,
            memory: MemoryLocation::CpuToGpu,
        })?;
        match engine.buffer_storage_index(id) {
            Ok(Some(idx)) => Ok((id, idx)),
            Ok(None) => {
                let _ = engine.retire_buffer(id);
                Err(RhiError::ApiError {
                    backend: engine.active_backend(),
                    message: "STORAGE buffer did not receive a bindless storage-buffer index"
                        .to_string(),
                })
            }
            Err(err) => {
                let _ = engine.retire_buffer(id);
                Err(err)
            }
        }
    }

    fn allocate_slot(
        engine: &mut GraphicsEngine,
        header_label: Option<String>,
        lights_label: Option<String>,
        lights_capacity: usize,
    ) -> RhiResult<LightingFrameSlot> {
        let cap = lights_capacity.max(1);
        let (header_buf, header_bindless) =
            Self::allocate_storage_buffer(engine, header_label, SceneLightingUniforms::SIZE_BYTES)?;
        let (lights_buf, lights_bindless) = match Self::allocate_storage_buffer(
            engine,
            lights_label,
            (cap as u64) * GpuPunctualLight::SIZE_BYTES,
        ) {
            Ok(pair) => pair,
            Err(err) => {
                let _ = engine.retire_buffer(header_buf);
                return Err(err);
            }
        };
        Ok(LightingFrameSlot {
            header_buf,
            header_bindless,
            lights_buf,
            lights_bindless,
            lights_capacity: cap,
        })
    }

    /// Writes `uniforms` into the next ring slot and returns its [`BindlessStorageBufferIndex`].
    pub fn upload_next(
        &mut self,
        engine: &mut GraphicsEngine,
        uniforms: &SceneLightingUniforms,
    ) -> RhiResult<BindlessStorageBufferIndex> {
        let idx = self.cursor % self.slots.len();
        self.cursor = self.cursor.wrapping_add(1);
        let slot = &self.slots[idx];
        engine.write_buffer(slot.header_buf, 0, &uniforms.to_le_bytes())?;
        Ok(slot.header_bindless)
    }

    /// Uploads `lights` into the next ring slot's punctual-light buffer (auto-growing if needed),
    /// stamps `punctual_light_buffer` and `punctual_light_count` on a copy of `uniforms`, writes
    /// the header, and returns the header's [`BindlessStorageBufferIndex`].
    pub fn upload_next_with_lights(
        &mut self,
        engine: &mut GraphicsEngine,
        uniforms: &SceneLightingUniforms,
        lights: &[GpuPunctualLight],
    ) -> RhiResult<BindlessStorageBufferIndex> {
        let idx = self.cursor % self.slots.len();
        self.cursor = self.cursor.wrapping_add(1);

        if lights.len() > self.slots[idx].lights_capacity {
            let new_cap = lights
                .len()
                .next_power_of_two()
                .max(Self::INITIAL_LIGHT_CAPACITY);
            let label = self
                .label_prefix
                .as_deref()
                .map(|p| format!("{p}_lights_slot{idx}_cap{new_cap}"));
            let (new_buf, new_bindless) = Self::allocate_storage_buffer(
                engine,
                label,
                (new_cap as u64) * GpuPunctualLight::SIZE_BYTES,
            )?;
            let old_buf = self.slots[idx].lights_buf;
            self.slots[idx].lights_buf = new_buf;
            self.slots[idx].lights_bindless = new_bindless;
            self.slots[idx].lights_capacity = new_cap;
            engine.retire_buffer(old_buf)?;
        }

        let slot = &self.slots[idx];
        if !lights.is_empty() {
            let packed = pack_punctual_lights(lights);
            engine.write_buffer(slot.lights_buf, 0, &packed)?;
        }

        let mut header = *uniforms;
        header.punctual_light_buffer = if lights.is_empty() {
            BindlessStorageBufferIndex::INVALID
        } else {
            slot.lights_bindless
        };
        header.punctual_light_count = lights.len() as u32;
        engine.write_buffer(slot.header_buf, 0, &header.to_le_bytes())?;
        Ok(slot.header_bindless)
    }

    /// Returns the bindless index of the most recently uploaded header slot (or slot 0 before first upload).
    #[inline]
    #[must_use]
    pub fn current_bindless_index(&self) -> BindlessStorageBufferIndex {
        let idx = if self.cursor == 0 {
            0
        } else {
            self.cursor.wrapping_sub(1) % self.slots.len()
        };
        self.slots[idx].header_bindless
    }

    /// Returns the punctual-light buffer bindless index of the most recently uploaded slot.
    #[inline]
    #[must_use]
    pub fn current_lights_bindless_index(&self) -> BindlessStorageBufferIndex {
        let idx = if self.cursor == 0 {
            0
        } else {
            self.cursor.wrapping_sub(1) % self.slots.len()
        };
        self.slots[idx].lights_bindless
    }

    /// Retires all backing GPU buffers in the ring.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        for slot in self.slots {
            engine.retire_buffer(slot.header_buf)?;
            engine.retire_buffer(slot.lights_buf)?;
        }
        Ok(())
    }
}

/// Canonical per-vertex buffer layout for [`MeshVertex`] bound at `slot`.
#[must_use]
pub fn mesh_vertex_buffer_layout(slot: u32) -> VertexBufferLayoutDesc {
    VertexBufferLayoutDesc {
        slot,
        stride: MeshVertex::STRIDE,
        step_mode: VertexStepMode::Vertex,
        attributes: vec![
            VertexAttributeDesc {
                location: 0,
                format: VertexFormat::Float32x3,
                offset: 0,
            },
            VertexAttributeDesc {
                location: 1,
                format: VertexFormat::Float32x3,
                offset: 12,
            },
            VertexAttributeDesc {
                location: 2,
                format: VertexFormat::Float32x2,
                offset: 24,
            },
            VertexAttributeDesc {
                location: 3,
                format: VertexFormat::Float32x4,
                offset: 32,
            },
        ],
    }
}

/// Canonical per-instance buffer layout for [`InstanceData`] bound at `slot`.
#[must_use]
pub fn instance_buffer_layout(slot: u32) -> VertexBufferLayoutDesc {
    VertexBufferLayoutDesc {
        slot,
        stride: InstanceData::STRIDE,
        step_mode: VertexStepMode::Instance,
        attributes: vec![
            VertexAttributeDesc {
                location: 4,
                format: VertexFormat::Float32x4,
                offset: 0,
            },
            VertexAttributeDesc {
                location: 5,
                format: VertexFormat::Float32x4,
                offset: 16,
            },
            VertexAttributeDesc {
                location: 6,
                format: VertexFormat::Float32x4,
                offset: 32,
            },
            VertexAttributeDesc {
                location: 7,
                format: VertexFormat::Float32x4,
                offset: 48,
            },
            VertexAttributeDesc {
                location: 8,
                format: VertexFormat::Float32x4,
                offset: 64,
            },
            VertexAttributeDesc {
                location: 9,
                format: VertexFormat::Float32x4,
                offset: 80,
            },
            VertexAttributeDesc {
                location: 10,
                format: VertexFormat::Float32x4,
                offset: 96,
            },
            VertexAttributeDesc {
                location: 11,
                format: VertexFormat::Float32x4,
                offset: 112,
            },
            VertexAttributeDesc {
                location: 12,
                format: VertexFormat::Float32x4,
                offset: 128,
            },
        ],
    }
}

/// Standard two-stream layout (`slot 0`: [`MeshVertex`], `slot 1`: [`InstanceData`])
/// expected by `shaders/mesh_unlit.slang`.
#[must_use]
pub fn instanced_mesh_vertex_layouts() -> Vec<VertexBufferLayoutDesc> {
    vec![mesh_vertex_buffer_layout(0), instance_buffer_layout(1)]
}

/// Computes a deterministic 64-bit FNV-1a hash of a vertex buffer layout slice.
///
/// Stable across processes and platforms so [`crate::draw_list::ResolvedMesh::vertex_layout_hash`]
/// and [`crate::material::PipelineRegistry`] agree on the exact layout key.
#[must_use]
pub fn vertex_layout_hash(layouts: &[VertexBufferLayoutDesc]) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;

    #[inline]
    fn mix(mut hash: u64, bytes: &[u8]) -> u64 {
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash
    }

    let mut h = FNV_OFFSET_BASIS;
    h = mix(h, &(layouts.len() as u64).to_le_bytes());
    for layout in layouts {
        h = mix(h, &layout.slot.to_le_bytes());
        h = mix(h, &layout.stride.to_le_bytes());
        let step_tag: u8 = match layout.step_mode {
            VertexStepMode::Vertex => 0,
            VertexStepMode::Instance => 1,
        };
        h = mix(h, &[step_tag]);
        h = mix(h, &(layout.attributes.len() as u64).to_le_bytes());
        for attr in &layout.attributes {
            h = mix(h, &attr.location.to_le_bytes());
            let fmt_tag: u8 = match attr.format {
                VertexFormat::Float32 => 0,
                VertexFormat::Float32x2 => 1,
                VertexFormat::Float32x3 => 2,
                VertexFormat::Float32x4 => 3,
                VertexFormat::Uint32 => 4,
                VertexFormat::Uint32x2 => 5,
                VertexFormat::Uint32x4 => 6,
                VertexFormat::Unorm8x4 => 7,
            };
            h = mix(h, &[fmt_tag]);
            h = mix(h, &attr.offset.to_le_bytes());
        }
    }
    h
}

/// Registry mapping deterministic `vertex_layout_hash` keys to their full
/// `Vec<VertexBufferLayoutDesc>` so [`crate::material::PipelineRegistry`] can build
/// `GraphicsPipelineDesc`s from a mesh's `vertex_layout_hash`.
#[derive(Debug, Default, Clone)]
pub struct VertexLayoutRegistry {
    layouts: HashMap<u64, Vec<VertexBufferLayoutDesc>>,
}

impl VertexLayoutRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `layouts` and returns its deterministic [`vertex_layout_hash`].
    pub fn register(&mut self, layouts: Vec<VertexBufferLayoutDesc>) -> u64 {
        let hash = vertex_layout_hash(&layouts);
        self.layouts.entry(hash).or_insert(layouts);
        hash
    }

    /// Registers the built-in two-stream layout ([`instanced_mesh_vertex_layouts`])
    /// and returns its hash.
    pub fn register_instanced_mesh_default(&mut self) -> u64 {
        self.register(instanced_mesh_vertex_layouts())
    }

    #[must_use]
    pub fn get(&self, hash: u64) -> Option<&[VertexBufferLayoutDesc]> {
        self.layouts.get(&hash).map(Vec::as_slice)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.layouts.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layouts.is_empty()
    }
}

/// Host-visible per-instance vertex buffer (`MemoryLocation::CpuToGpu | BufferUsage::VERTEX`)
/// storing [`InstanceData`] records for instanced draw packets.
#[derive(Debug)]
pub struct InstanceBuffer {
    buffer: BufferId,
    slot: u32,
    capacity: usize,
}

impl InstanceBuffer {
    /// Allocates a host-visible GPU buffer sized for `capacity` [`InstanceData`] records.
    pub fn new(
        engine: &mut GraphicsEngine,
        slot: u32,
        capacity: usize,
        label: Option<String>,
    ) -> RhiResult<Self> {
        let cap = capacity.max(1);
        let size_bytes = (cap as u64) * u64::from(InstanceData::STRIDE);
        let buffer = engine.create_buffer(BufferDesc {
            label,
            size_bytes,
            usage: BufferUsage::VERTEX,
            memory: MemoryLocation::CpuToGpu,
        })?;
        Ok(Self {
            buffer,
            slot,
            capacity: cap,
        })
    }

    /// Uploads `instances` starting at index 0.
    pub fn write(&self, engine: &mut GraphicsEngine, instances: &[InstanceData]) -> RhiResult<()> {
        if instances.len() > self.capacity {
            return Err(RhiError::ApiError {
                backend: engine.active_backend(),
                message: format!(
                    "InstanceBuffer write count ({}) exceeds capacity ({})",
                    instances.len(),
                    self.capacity
                ),
            });
        }
        if instances.is_empty() {
            return Ok(());
        }
        let bytes = pack_instances(instances);
        engine.write_buffer(self.buffer, 0, &bytes)
    }

    #[inline]
    #[must_use]
    pub const fn binding(&self) -> VertexStreamBinding {
        VertexStreamBinding {
            slot: self.slot,
            buffer: self.buffer,
            offset: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn buffer_id(&self) -> BufferId {
        self.buffer
    }

    #[inline]
    #[must_use]
    pub const fn slot(&self) -> u32 {
        self.slot
    }

    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Retires the backing GPU buffer once in-flight frames complete.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        engine.retire_buffer(self.buffer)
    }
}

/// Ring-buffered pool of host-visible [`InstanceBuffer`]s sized to `engine.frames_in_flight()`.
///
/// Prevents CPU-vs-GPU races when uploading per-frame [`InstanceData`] while previous frames
/// are still executing on the GPU, and automatically grows (retiring the old buffer) when
/// instance count exceeds capacity.
#[derive(Debug)]
pub struct FrameInstanceBufferPool {
    buffers: Vec<InstanceBuffer>,
    slot: u32,
    cursor: usize,
    label_prefix: Option<String>,
}

impl FrameInstanceBufferPool {
    /// Allocates one [`InstanceBuffer`] per in-flight frame slot on `engine`.
    pub fn new(
        engine: &mut GraphicsEngine,
        slot: u32,
        initial_capacity: usize,
        label_prefix: Option<&str>,
    ) -> RhiResult<Self> {
        let count = engine.frames_in_flight().max(1);
        let cap = initial_capacity.max(1);
        let mut buffers = Vec::with_capacity(count);
        for i in 0..count {
            let label = label_prefix.map(|p| format!("{p}_slot{i}"));
            match InstanceBuffer::new(engine, slot, cap, label) {
                Ok(buf) => buffers.push(buf),
                Err(err) => {
                    for b in buffers {
                        let _ = b.retire(engine);
                    }
                    return Err(err);
                }
            }
        }
        Ok(Self {
            buffers,
            slot,
            cursor: 0,
            label_prefix: label_prefix.map(ToOwned::to_owned),
        })
    }

    /// Advances to the next ring slot, grows that slot's buffer if `instances.len() > capacity`,
    /// uploads `instances`, and returns the [`VertexStreamBinding`] for this frame.
    pub fn upload_next(
        &mut self,
        engine: &mut GraphicsEngine,
        instances: &[InstanceData],
    ) -> RhiResult<VertexStreamBinding> {
        let idx = self.cursor % self.buffers.len();
        self.cursor = self.cursor.wrapping_add(1);

        if instances.len() > self.buffers[idx].capacity() {
            let new_cap = instances.len().next_power_of_two().max(64);
            let label = self
                .label_prefix
                .as_ref()
                .map(|p| format!("{p}_slot{idx}_cap{new_cap}"));
            let replacement = InstanceBuffer::new(engine, self.slot, new_cap, label)?;
            let old = std::mem::replace(&mut self.buffers[idx], replacement);
            old.retire(engine)?;
        }

        self.buffers[idx].write(engine, instances)?;
        Ok(self.buffers[idx].binding())
    }

    /// Returns the binding of the most recently uploaded slot (or slot 0 before first upload).
    #[inline]
    #[must_use]
    pub fn current_binding(&self) -> VertexStreamBinding {
        let idx = if self.cursor == 0 {
            0
        } else {
            self.cursor.wrapping_sub(1) % self.buffers.len()
        };
        self.buffers[idx].binding()
    }

    /// Retires all backing GPU buffers in the ring.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        for buf in self.buffers {
            buf.retire(engine)?;
        }
        Ok(())
    }
}
