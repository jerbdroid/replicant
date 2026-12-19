//! Replicant engine root crate.
//!
//! Exposes the backend-agnostic Engine Graphics API (`gfx`) cleanly separated from
//! the low-level Device API (`rhi`). Native driver crates (`ash`, `windows`, `objc2-metal`)
//! are isolated strictly inside `replicant_rhi` backend modules.

pub use replicant_gfx as gfx;
pub use replicant_rhi as rhi;

pub use gfx::{
    AdapterInfo, AdapterType, ApiVersion, Backend, BackendPreference, BackendReport,
    GraphicsConfig, GraphicsEngine, RenderGraph, SlangShaderPackage, SlangTarget,
    enumerate_adapters, probe_backends,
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
        // Succeeds on hosts with an active GPU runtime, or returns a structured RhiError on headless CI.
        let _ = enumerate_adapters(BackendPreference::Auto);
    }
}
