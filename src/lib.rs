//! Replicant engine root crate.
//!
//! Integrates three cleanly separated layers:
//! - `platform` (`replicant_platform`): Direct per-OS windowing (`Win32` / `AppKit` / `Wayland` / `Headless`),
//!   engine-owned `pump_events` loop, and `cerberus`-compatible `Send + Sync + 'static` events & input.
//! - `gfx` (`replicant_gfx`): Declarative `RenderGraph`, automatic barrier synthesis, swapchain viewports,
//!   and Slang shader assets.
//! - `rhi` (`replicant_rhi`): Runtime-selectable `Vulkan`, `DirectX 12`, and `Metal` Device API.

pub use replicant_gfx as gfx;
pub use replicant_platform as platform;
pub use replicant_rhi as rhi;

pub use gfx::{
    AdapterInfo, AdapterType, ApiVersion, Backend, BackendPreference, BackendReport,
    GraphicsConfig, GraphicsEngine, PresentMode, RenderGraph, SlangShaderPackage, SlangTarget,
    SurfaceFrameStatus, ViewportSurface, enumerate_adapters, probe_backends,
};
pub use platform::{
    ActionMap, Axis2DSource, InputBinding, InputEvent, InputState, KeyCode, LogicalSize,
    MouseButton, PhysicalExtent, Platform, PlatformBackendKind, PlatformEvents, PumpStatus,
    WindowDesc, WindowEvent, WindowId,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_backends_to_slang_targets() {
        assert_eq!(Backend::Vulkan.slang_target(), SlangTarget::Spirv);
        assert_eq!(Backend::Dx12.slang_target(), SlangTarget::Dxil);
        assert_eq!(Backend::Metal.slang_target(), SlangTarget::Msl);
    }

    #[test]
    fn enumerates_adapters_via_auto_backend_without_panicking() {
        let _ = enumerate_adapters(BackendPreference::Auto);
    }
}
