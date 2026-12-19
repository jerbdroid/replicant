use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use crate::handles::TextureId;
use crate::types::TextureFormat;

/// Presentation synchronization mode across Vulkan (`VkPresentModeKHR`),
/// DirectX 12 (`IDXGISwapChain4::Present`), and Metal (`CAMetalLayer::displaySyncEnabled`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PresentMode {
    /// VSync enabled (`VK_PRESENT_MODE_FIFO_KHR` / DXGI `SyncInterval = 1`). Always supported.
    #[default]
    Fifo,
    /// Low-latency triple-buffered VSync (`VK_PRESENT_MODE_MAILBOX_KHR`), falls back to `Fifo`.
    Mailbox,
    /// Uncapped presentation with tearing allowed (`VK_PRESENT_MODE_IMMEDIATE_KHR` / `ALLOW_TEARING`).
    Immediate,
}

/// Raw OS display + window descriptor consumed by `Instance::create_surface`.
#[derive(Debug, Clone, Copy)]
pub struct RawSurfaceDesc {
    pub display: RawDisplayHandle,
    pub window: RawWindowHandle,
}

/// Configuration for creating or resizing a presentation `Swapchain`.
#[derive(Debug, Clone)]
pub struct SwapchainDesc {
    pub width: u32,
    pub height: u32,
    pub preferred_format: TextureFormat,
    pub present_mode: PresentMode,
    pub desired_image_count: u32,
}

impl Default for SwapchainDesc {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            preferred_format: TextureFormat::Bgra8UnormSrgb,
            present_mode: PresentMode::Fifo,
            desired_image_count: 3,
        }
    }
}

/// Acquired backbuffer texture for the current frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcquiredSwapchainImage {
    pub texture: TextureId,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub suboptimal: bool,
}

/// Outcome of `Device::acquire_next_swapchain_image`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcquireOutcome {
    Acquired(AcquiredSwapchainImage),
    /// Swapchain does not match the OS surface extent (or window is minimized to `0x0`).
    OutOfDate,
}

/// Outcome of `Device::present_swapchain`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresentOutcome {
    Presented,
    /// Presentation succeeded or aborted because the surface resized; reconfigure before next frame.
    NeedsReconfigure,
}
