use std::fmt;
use std::str::FromStr;

use crate::handles::{BufferId, TextureId};
use crate::shader::SlangTarget;

/// Native low-level GPU API targeted by the Device API (RHI).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Backend {
    Vulkan,
    Dx12,
    Metal,
}

impl Backend {
    pub const ALL: [Backend; 3] = [Backend::Vulkan, Backend::Dx12, Backend::Metal];

    /// Ordered list of native backends candidates to try at runtime on the host OS.
    pub const fn native_priority_for_current_os() -> &'static [Backend] {
        if cfg!(target_os = "windows") {
            &[Backend::Vulkan, Backend::Dx12]
        } else if cfg!(target_vendor = "apple") {
            &[Backend::Metal, Backend::Vulkan]
        } else {
            &[Backend::Vulkan]
        }
    }

    /// Returns whether the current operating system can support this backend natively.
    pub const fn is_supported_on_current_os(self) -> bool {
        match self {
            Backend::Vulkan => true,
            Backend::Dx12 => cfg!(target_os = "windows"),
            Backend::Metal => cfg!(target_vendor = "apple"),
        }
    }

    /// Returns the Slang compiler target consumed by this backend.
    pub const fn slang_target(self) -> SlangTarget {
        match self {
            Backend::Vulkan => SlangTarget::Spirv,
            Backend::Dx12 => SlangTarget::Dxil,
            Backend::Metal => SlangTarget::Msl,
        }
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Backend::Vulkan => f.write_str("Vulkan"),
            Backend::Dx12 => f.write_str("DirectX 12"),
            Backend::Metal => f.write_str("Metal"),
        }
    }
}

impl FromStr for Backend {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "vulkan" | "vk" => Ok(Backend::Vulkan),
            "dx12" | "d3d12" | "directx" | "directx12" => Ok(Backend::Dx12),
            "metal" | "mtl" => Ok(Backend::Metal),
            other => Err(format!(
                "unknown backend '{other}' (expected 'auto', 'vulkan', 'dx12', or 'metal')"
            )),
        }
    }
}

/// Runtime backend selection policy on the host operating system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendPreference {
    /// Automatically probes OS-supported backends in priority order at runtime.
    #[default]
    Auto,
    /// Forces a specific backend at runtime (e.g. `--backend vulkan` vs `--backend dx12`).
    Specific(Backend),
}

impl FromStr for BackendPreference {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.trim().eq_ignore_ascii_case("auto") {
            Ok(BackendPreference::Auto)
        } else {
            Backend::from_str(s).map(BackendPreference::Specific)
        }
    }
}

impl fmt::Display for BackendPreference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackendPreference::Auto => f.write_str("Auto"),
            BackendPreference::Specific(backend) => fmt::Display::fmt(backend, f),
        }
    }
}

/// Runtime probe report for a backend on the current system.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendReport {
    pub backend: Backend,
    pub supported_on_os: bool,
    pub available: bool,
    pub adapter_count: usize,
    pub status_message: String,
}

/// Backend-agnostic classification of physical GPU hardware.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AdapterType {
    DiscreteGpu,
    IntegratedGpu,
    VirtualGpu,
    Cpu,
    Other,
}

impl AdapterType {
    /// Heuristic score used by engine adapter selection (`DiscreteGpu` preferred).
    pub const fn selection_score(self) -> u32 {
        match self {
            AdapterType::DiscreteGpu => 400,
            AdapterType::IntegratedGpu => 300,
            AdapterType::VirtualGpu => 200,
            AdapterType::Other => 100,
            AdapterType::Cpu => 50,
        }
    }
}

/// Semantic API version (`major.minor.patch`), decoupled from Vulkan bit-packing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ApiVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl ApiVersion {
    pub const fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }
}

impl fmt::Display for ApiVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Hardware command queue capabilities available on an adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QueueCapabilities {
    pub graphics: bool,
    pub compute: bool,
    pub transfer: bool,
}

/// Hardware compressed texture format families supported by an adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TextureCompressionCaps {
    /// Block Compression (BC1–BC7 / S3TC / RGTC / BPTC).
    pub bc: bool,
    /// Adaptive Scalable Texture Compression (ASTC LDR 4x4, 6x6, 8x8, ...).
    pub astc_ldr: bool,
    /// Ericsson Texture Compression (ETC2 / EAC).
    pub etc2: bool,
}

/// Backend-agnostic summary of a physical GPU adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterInfo {
    pub adapter_index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    /// OS-level adapter Locally Unique Identifier (Windows DXGI `LUID`, 8 bytes), if available.
    pub luid: Option<[u8; 8]>,
    pub adapter_type: AdapterType,
    pub backend: Backend,
    pub api_version: ApiVersion,
    pub queue_capabilities: QueueCapabilities,
    pub texture_compression: TextureCompressionCaps,
}

/// Configuration for initializing a backend `Instance`.
#[derive(Debug, Clone)]
pub struct InstanceDesc {
    pub application_name: String,
    pub enable_validation: bool,
    /// Optional OS display handle so backends like Vulkan enable `VK_KHR_surface`
    /// and the matching platform surface extension at `VkInstance` creation time.
    pub surface_display: Option<raw_window_handle::RawDisplayHandle>,
}

impl Default for InstanceDesc {
    fn default() -> Self {
        Self {
            application_name: "replicant".to_string(),
            enable_validation: false,
            surface_display: None,
        }
    }
}

/// Capacity configuration for the device-owned global bindless descriptor heap (Set 0).
///
/// Backends clamp each requested capacity to `[1, hardware_limit]` at logical device creation time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BindlessHeapConfig {
    pub max_sampled_textures: u32,
    pub max_samplers: u32,
    pub max_storage_buffers: u32,
    pub max_storage_textures: u32,
    pub max_rw_storage_buffers: u32,
    pub max_cubemaps: u32,
    pub max_storage_texture_arrays: u32,
}

impl BindlessHeapConfig {
    pub const DEFAULT_MAX_SAMPLED_TEXTURES: u32 = 16_384;
    pub const DEFAULT_MAX_SAMPLERS: u32 = 256;
    pub const DEFAULT_MAX_STORAGE_BUFFERS: u32 = 4_096;
    pub const DEFAULT_MAX_STORAGE_TEXTURES: u32 = 2_048;
    pub const DEFAULT_MAX_RW_STORAGE_BUFFERS: u32 = 4_096;
    pub const DEFAULT_MAX_CUBEMAPS: u32 = 256;
    pub const DEFAULT_MAX_STORAGE_TEXTURE_ARRAYS: u32 = 256;
}

impl Default for BindlessHeapConfig {
    fn default() -> Self {
        Self {
            max_sampled_textures: Self::DEFAULT_MAX_SAMPLED_TEXTURES,
            max_samplers: Self::DEFAULT_MAX_SAMPLERS,
            max_storage_buffers: Self::DEFAULT_MAX_STORAGE_BUFFERS,
            max_storage_textures: Self::DEFAULT_MAX_STORAGE_TEXTURES,
            max_rw_storage_buffers: Self::DEFAULT_MAX_RW_STORAGE_BUFFERS,
            max_cubemaps: Self::DEFAULT_MAX_CUBEMAPS,
            max_storage_texture_arrays: Self::DEFAULT_MAX_STORAGE_TEXTURE_ARRAYS,
        }
    }
}

/// Configuration for creating a logical GPU `Device` from an enumerated adapter.
#[derive(Debug, Clone)]
pub struct DeviceDesc {
    pub adapter_index: usize,
    pub label: Option<String>,
    /// Optional `SurfaceId` that the logical device's presentation queue must support
    /// (enables `VK_KHR_swapchain` on Vulkan).
    pub compatible_surface: Option<crate::handles::SurfaceId>,
    /// Requested descriptor capacities for the global bindless descriptor heap.
    pub bindless_heap: BindlessHeapConfig,
}

impl Default for DeviceDesc {
    fn default() -> Self {
        Self {
            adapter_index: 0,
            label: None,
            compatible_surface: None,
            bindless_heap: BindlessHeapConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryLocation {
    GpuOnly,
    CpuToGpu,
    GpuToCpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferUsage(u32);

impl BufferUsage {
    pub const VERTEX: Self = Self(1 << 0);
    pub const INDEX: Self = Self(1 << 1);
    pub const UNIFORM: Self = Self(1 << 2);
    pub const STORAGE: Self = Self(1 << 3);
    pub const COPY_SRC: Self = Self(1 << 4);
    pub const COPY_DST: Self = Self(1 << 5);
    pub const INDIRECT: Self = Self(1 << 6);

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl std::ops::BitOr for BufferUsage {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

#[derive(Debug, Clone)]
pub struct BufferDesc {
    pub label: Option<String>,
    pub size_bytes: u64,
    pub usage: BufferUsage,
    pub memory: MemoryLocation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureFormat {
    Rgba8Unorm,
    Rgba8UnormSrgb,
    Bgra8Unorm,
    Bgra8UnormSrgb,
    Rgba16Float,
    R32Float,
    R32Uint,
    Rg32Uint,
    Depth32Float,
    // Block Compression (BCn)
    Bc1RgbaUnorm,
    Bc1RgbaUnormSrgb,
    Bc3RgbaUnorm,
    Bc3RgbaUnormSrgb,
    Bc4RUnorm,
    Bc5RgUnorm,
    Bc6hRgbUfloat,
    Bc7RgbaUnorm,
    Bc7RgbaUnormSrgb,
    // Adaptive Scalable Texture Compression (ASTC LDR)
    Astc4x4Unorm,
    Astc4x4UnormSrgb,
    Astc6x6Unorm,
    Astc6x6UnormSrgb,
    Astc8x8Unorm,
    Astc8x8UnormSrgb,
}

impl TextureFormat {
    /// Returns `true` if this format is block-compressed (BCn / ASTC).
    #[inline]
    #[must_use]
    pub const fn is_compressed(self) -> bool {
        matches!(
            self,
            Self::Bc1RgbaUnorm
                | Self::Bc1RgbaUnormSrgb
                | Self::Bc3RgbaUnorm
                | Self::Bc3RgbaUnormSrgb
                | Self::Bc4RUnorm
                | Self::Bc5RgUnorm
                | Self::Bc6hRgbUfloat
                | Self::Bc7RgbaUnorm
                | Self::Bc7RgbaUnormSrgb
                | Self::Astc4x4Unorm
                | Self::Astc4x4UnormSrgb
                | Self::Astc6x6Unorm
                | Self::Astc6x6UnormSrgb
                | Self::Astc8x8Unorm
                | Self::Astc8x8UnormSrgb
        )
    }

    /// Returns `true` if this format requires [`TextureCompressionCaps::bc`].
    #[inline]
    #[must_use]
    pub const fn is_bc(self) -> bool {
        matches!(
            self,
            Self::Bc1RgbaUnorm
                | Self::Bc1RgbaUnormSrgb
                | Self::Bc3RgbaUnorm
                | Self::Bc3RgbaUnormSrgb
                | Self::Bc4RUnorm
                | Self::Bc5RgUnorm
                | Self::Bc6hRgbUfloat
                | Self::Bc7RgbaUnorm
                | Self::Bc7RgbaUnormSrgb
        )
    }

    /// Returns `true` if this format requires [`TextureCompressionCaps::astc_ldr`].
    #[inline]
    #[must_use]
    pub const fn is_astc(self) -> bool {
        matches!(
            self,
            Self::Astc4x4Unorm
                | Self::Astc4x4UnormSrgb
                | Self::Astc6x6Unorm
                | Self::Astc6x6UnormSrgb
                | Self::Astc8x8Unorm
                | Self::Astc8x8UnormSrgb
        )
    }

    /// Returns whether `caps` supports this texture format (always `true` for uncompressed formats).
    #[inline]
    #[must_use]
    pub const fn is_supported_by(self, caps: TextureCompressionCaps) -> bool {
        if self.is_bc() {
            caps.bc
        } else if self.is_astc() {
            caps.astc_ldr
        } else {
            true
        }
    }

    /// Returns `true` if this format is an unsigned integer format (cannot use hardware blending).
    #[inline]
    #[must_use]
    pub const fn is_uint(self) -> bool {
        matches!(self, Self::R32Uint | Self::Rg32Uint)
    }

    /// Returns the texel block dimensions `(block_width, block_height)` (`(1, 1)` for uncompressed).
    #[inline]
    #[must_use]
    pub const fn block_dimensions(self) -> (u32, u32) {
        match self {
            Self::Rgba8Unorm
            | Self::Rgba8UnormSrgb
            | Self::Bgra8Unorm
            | Self::Bgra8UnormSrgb
            | Self::Rgba16Float
            | Self::R32Float
            | Self::R32Uint
            | Self::Rg32Uint
            | Self::Depth32Float => (1, 1),
            Self::Bc1RgbaUnorm
            | Self::Bc1RgbaUnormSrgb
            | Self::Bc3RgbaUnorm
            | Self::Bc3RgbaUnormSrgb
            | Self::Bc4RUnorm
            | Self::Bc5RgUnorm
            | Self::Bc6hRgbUfloat
            | Self::Bc7RgbaUnorm
            | Self::Bc7RgbaUnormSrgb
            | Self::Astc4x4Unorm
            | Self::Astc4x4UnormSrgb => (4, 4),
            Self::Astc6x6Unorm | Self::Astc6x6UnormSrgb => (6, 6),
            Self::Astc8x8Unorm | Self::Astc8x8UnormSrgb => (8, 8),
        }
    }

    /// Returns the byte size of one texel (uncompressed) or one compressed block.
    #[inline]
    #[must_use]
    pub const fn bytes_per_block(self) -> u32 {
        match self {
            Self::Rgba8Unorm
            | Self::Rgba8UnormSrgb
            | Self::Bgra8Unorm
            | Self::Bgra8UnormSrgb
            | Self::R32Float
            | Self::R32Uint
            | Self::Depth32Float => 4,
            Self::Rgba16Float
            | Self::Rg32Uint
            | Self::Bc1RgbaUnorm
            | Self::Bc1RgbaUnormSrgb
            | Self::Bc4RUnorm => 8,
            Self::Bc3RgbaUnorm
            | Self::Bc3RgbaUnormSrgb
            | Self::Bc5RgUnorm
            | Self::Bc6hRgbUfloat
            | Self::Bc7RgbaUnorm
            | Self::Bc7RgbaUnormSrgb
            | Self::Astc4x4Unorm
            | Self::Astc4x4UnormSrgb
            | Self::Astc6x6Unorm
            | Self::Astc6x6UnormSrgb
            | Self::Astc8x8Unorm
            | Self::Astc8x8UnormSrgb => 16,
        }
    }

    /// Returns the tightly-packed byte size of a single 2D mip image of dimensions `width x height`.
    #[inline]
    #[must_use]
    pub const fn mip_byte_size(self, width: u32, height: u32) -> Option<u64> {
        let (bw, bh) = self.block_dimensions();
        let blocks_x = (width as u64).div_ceil(bw as u64);
        let blocks_y = (height as u64).div_ceil(bh as u64);
        match blocks_x.checked_mul(blocks_y) {
            Some(blocks) => blocks.checked_mul(self.bytes_per_block() as u64),
            None => None,
        }
    }

    /// Computes the clamped `(width, height)` of `mip_level` from base dimensions.
    #[inline]
    #[must_use]
    pub const fn mip_dimensions(base_width: u32, base_height: u32, mip_level: u32) -> (u32, u32) {
        let shift = if mip_level >= 32 { 31 } else { mip_level };
        let w = base_width >> shift;
        let h = base_height >> shift;
        (if w == 0 { 1 } else { w }, if h == 0 { 1 } else { h })
    }

    /// Returns the uncompressed texel size in bytes for this format (or `bytes_per_block()` for compressed).
    #[inline]
    #[must_use]
    pub const fn bytes_per_pixel(self) -> u32 {
        self.bytes_per_block()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureUsage(u32);

impl TextureUsage {
    pub const SAMPLED: Self = Self(1 << 0);
    pub const STORAGE: Self = Self(1 << 1);
    pub const RENDER_TARGET: Self = Self(1 << 2);
    pub const DEPTH_STENCIL: Self = Self(1 << 3);
    pub const COPY_SRC: Self = Self(1 << 4);
    pub const COPY_DST: Self = Self(1 << 5);

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl std::ops::BitOr for TextureUsage {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

/// Dimensionality and view kind for a GPU texture created via [`TextureDesc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TextureDimension {
    /// Standard 2D (or 2D array when `depth_or_array_layers > 1`) texture.
    #[default]
    D2,
    /// Six-face cubemap texture (`width == height`, `depth_or_array_layers == 6`).
    Cube,
}

#[derive(Debug, Clone)]
pub struct TextureDesc {
    pub label: Option<String>,
    pub width: u32,
    pub height: u32,
    pub depth_or_array_layers: u32,
    pub mip_levels: u32,
    pub format: TextureFormat,
    pub usage: TextureUsage,
    pub dimension: TextureDimension,
}

impl TextureDesc {
    /// Convenience builder for a standard 2D texture (`depth_or_array_layers = 1`, `mip_levels = 1`).
    #[must_use]
    pub fn d2(
        label: Option<String>,
        width: u32,
        height: u32,
        format: TextureFormat,
        usage: TextureUsage,
    ) -> Self {
        Self {
            label,
            width,
            height,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format,
            usage,
            dimension: TextureDimension::D2,
        }
    }

    /// Convenience builder for a 6-face cubemap texture (`size x size x 6`).
    #[must_use]
    pub fn cube(
        label: Option<String>,
        size: u32,
        mip_levels: u32,
        format: TextureFormat,
        usage: TextureUsage,
    ) -> Self {
        Self {
            label,
            width: size,
            height: size,
            depth_or_array_layers: 6,
            mip_levels: mip_levels.max(1),
            format,
            usage,
            dimension: TextureDimension::Cube,
        }
    }
}

/// Platform-native handle to an externally allocated GPU texture imported into the RHI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalTextureHandle {
    /// Windows DXGI/D3D11 shared NT handle (`IDXGIResource1::CreateSharedHandle` from an
    /// `ID3D11Texture2D` created with `D3D11_RESOURCE_MISC_SHARED_NTHANDLE`).
    #[cfg(target_os = "windows")]
    Win32D3d11NtHandle(isize),
}

/// Platform-native handle to an externally allocated GPU timeline fence/semaphore imported into the RHI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalSemaphoreHandle {
    /// Windows DXGI/D3D11.4/D3D12 shared timeline fence NT handle (`ID3D11Fence::CreateSharedHandle`).
    #[cfg(target_os = "windows")]
    Win32D3d12FenceNtHandle(isize),
}

/// Cross-API resource synchronization state synthesized by the engine Render Graph
/// and lowered into `VkPipelineBarrier2` (VK), Enhanced Barriers (DX12), or `MTLBarrierScope` (Metal).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceState {
    Undefined,
    VertexOrIndexRead,
    UniformRead,
    ShaderRead,
    ShaderReadWrite,
    ColorAttachmentWrite,
    DepthStencilWrite,
    DepthStencilRead,
    CopySrc,
    CopyDst,
    Present,
    /// Releases ownership and flushes GPU caches for an external cross-API consumer
    /// (e.g., D3D11/DXGI sampling a Vulkan-rendered shared texture via `VK_QUEUE_FAMILY_EXTERNAL`).
    ExternalRead,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferBarrier {
    pub buffer: BufferId,
    pub before: ResourceState,
    pub after: ResourceState,
}

/// Explicit mip-level and array-layer range for subresource-scoped texture barriers
/// (such as per-mip layout transitions during GPU mipmap generation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureSubresourceRange {
    pub base_mip_level: u32,
    pub mip_level_count: u32,
    pub base_array_layer: u32,
    pub array_layer_count: u32,
}

impl TextureSubresourceRange {
    /// Selects a single mip level across `array_layer_count` layers starting at layer 0.
    #[inline]
    #[must_use]
    pub const fn single_mip(mip_level: u32, array_layer_count: u32) -> Self {
        Self {
            base_mip_level: mip_level,
            mip_level_count: 1,
            base_array_layer: 0,
            array_layer_count,
        }
    }

    /// Selects a range of mip levels across `array_layer_count` layers starting at layer 0.
    #[inline]
    #[must_use]
    pub const fn mip_range(
        base_mip_level: u32,
        mip_level_count: u32,
        array_layer_count: u32,
    ) -> Self {
        Self {
            base_mip_level,
            mip_level_count,
            base_array_layer: 0,
            array_layer_count,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureBarrier {
    pub texture: TextureId,
    pub before: ResourceState,
    pub after: ResourceState,
    /// Optional subresource slice. `None` transitions all mip levels and array layers.
    pub subresource_range: Option<TextureSubresourceRange>,
}

impl TextureBarrier {
    /// Transitions all mip levels and array layers of `texture`.
    #[inline]
    #[must_use]
    pub const fn whole(texture: TextureId, before: ResourceState, after: ResourceState) -> Self {
        Self {
            texture,
            before,
            after,
            subresource_range: None,
        }
    }

    /// Transitions a specific mip/layer subresource range of `texture`.
    #[inline]
    #[must_use]
    pub const fn subresource(
        texture: TextureId,
        before: ResourceState,
        after: ResourceState,
        range: TextureSubresourceRange,
    ) -> Self {
        Self {
            texture,
            before,
            after,
            subresource_range: Some(range),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BarrierBatch {
    pub buffers: Vec<BufferBarrier>,
    pub textures: Vec<TextureBarrier>,
}

impl BarrierBatch {
    pub fn is_empty(&self) -> bool {
        self.buffers.is_empty() && self.textures.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoadOp<T> {
    Load,
    Clear(T),
    DontCare,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreOp {
    Store,
    DontCare,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ColorAttachmentDesc {
    pub texture: TextureId,
    pub load_op: LoadOp<[f32; 4]>,
    pub store_op: StoreOp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DepthAttachmentDesc {
    pub texture: TextureId,
    pub load_op: LoadOp<f32>,
    pub store_op: StoreOp,
    /// When `true`, the attachment is bound in read-only depth layout (`DEPTH_STENCIL_READ_ONLY_OPTIMAL`).
    pub read_only: bool,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct RenderPassDesc {
    pub label: Option<String>,
    pub color_attachments: Vec<ColorAttachmentDesc>,
    pub depth_attachment: Option<DepthAttachmentDesc>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bindless_heap_config_has_expected_defaults() {
        let cfg = BindlessHeapConfig::default();
        assert_eq!(cfg.max_sampled_textures, 16_384);
        assert_eq!(cfg.max_samplers, 256);
        assert_eq!(cfg.max_storage_buffers, 4_096);
        assert_eq!(cfg.max_storage_textures, 2_048);
        assert_eq!(cfg.max_rw_storage_buffers, 4_096);
        assert_eq!(cfg.max_cubemaps, 256);
        assert_eq!(cfg.max_storage_texture_arrays, 256);

        let dev = DeviceDesc::default();
        assert_eq!(dev.bindless_heap, cfg);
    }

    #[test]
    fn texture_format_bytes_per_pixel_matches_formats() {
        assert_eq!(TextureFormat::Rgba8Unorm.bytes_per_pixel(), 4);
        assert_eq!(TextureFormat::Rgba8UnormSrgb.bytes_per_pixel(), 4);
        assert_eq!(TextureFormat::Bgra8Unorm.bytes_per_pixel(), 4);
        assert_eq!(TextureFormat::Bgra8UnormSrgb.bytes_per_pixel(), 4);
        assert_eq!(TextureFormat::R32Float.bytes_per_pixel(), 4);
        assert_eq!(TextureFormat::R32Uint.bytes_per_pixel(), 4);
        assert!(TextureFormat::R32Uint.is_uint());
        assert_eq!(TextureFormat::Rg32Uint.bytes_per_pixel(), 8);
        assert!(TextureFormat::Rg32Uint.is_uint());
        assert!(!TextureFormat::R32Float.is_uint());
        assert_eq!(TextureFormat::Depth32Float.bytes_per_pixel(), 4);
        assert_eq!(TextureFormat::Rgba16Float.bytes_per_pixel(), 8);
    }

    #[test]
    fn texture_barrier_constructors_set_subresource_ranges() {
        let tex = TextureId::new(2, 1);
        let whole = TextureBarrier::whole(tex, ResourceState::Undefined, ResourceState::CopyDst);
        assert_eq!(whole.subresource_range, None);

        let mip1 = TextureSubresourceRange::single_mip(1, 2);
        assert_eq!(mip1.base_mip_level, 1);
        assert_eq!(mip1.mip_level_count, 1);
        assert_eq!(mip1.base_array_layer, 0);
        assert_eq!(mip1.array_layer_count, 2);

        let sub = TextureBarrier::subresource(
            tex,
            ResourceState::CopyDst,
            ResourceState::CopySrc,
            mip1,
        );
        assert_eq!(sub.subresource_range, Some(mip1));
    }
}
