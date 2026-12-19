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

/// Backend-agnostic summary of a physical GPU adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterInfo {
    pub adapter_index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub adapter_type: AdapterType,
    pub backend: Backend,
    pub api_version: ApiVersion,
    pub queue_capabilities: QueueCapabilities,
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
            enable_validation: cfg!(debug_assertions),
            surface_display: None,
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
}

impl Default for DeviceDesc {
    fn default() -> Self {
        Self {
            adapter_index: 0,
            label: None,
            compatible_surface: None,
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
    Depth32Float,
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

#[derive(Debug, Clone)]
pub struct TextureDesc {
    pub label: Option<String>,
    pub width: u32,
    pub height: u32,
    pub depth_or_array_layers: u32,
    pub mip_levels: u32,
    pub format: TextureFormat,
    pub usage: TextureUsage,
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
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferBarrier {
    pub buffer: BufferId,
    pub before: ResourceState,
    pub after: ResourceState,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureBarrier {
    pub texture: TextureId,
    pub before: ResourceState,
    pub after: ResourceState,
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
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct RenderPassDesc {
    pub label: Option<String>,
    pub color_attachments: Vec<ColorAttachmentDesc>,
    pub depth_attachment: Option<DepthAttachmentDesc>,
}
