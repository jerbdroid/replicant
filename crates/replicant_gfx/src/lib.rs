//! High-level Engine Graphics API for Replicant.
//!
//! Separates engine rendering concepts (declarative `RenderGraph`, automatic barrier synthesis,
//! frame timeline pacing, and Slang `ShaderAsset`s) from the low-level `replicant_rhi` Device API.
//! This crate has **zero** direct dependencies on Vulkan (`ash`), DirectX 12 (`windows`), or Metal (`objc2-metal`).

pub mod graph;
pub mod material;

pub use graph::{
    CompiledPassPlan, CompiledRenderGraph, ComputePassBuilder, GraphBuffer, GraphTexture,
    RenderGraph, RenderPassBuilder, TransferPassBuilder, VirtualBufferTransition,
    VirtualTextureTransition,
};
pub use material::ShaderAsset;
pub use replicant_rhi::{
    AdapterInfo, AdapterType, ApiVersion, Backend, BackendPreference, BackendReport, LoadOp,
    QueueCapabilities, RhiError, SlangShaderPackage, SlangTarget, StoreOp, TextureFormat,
};

use replicant_rhi::{Device, DeviceDesc, FenceId, Instance, InstanceDesc, RhiResult};

/// Engine startup configuration for graphics initialization and runtime backend selection.
#[derive(Debug, Clone)]
pub struct GraphicsConfig {
    pub application_name: String,
    pub backend_preference: BackendPreference,
    pub enable_validation: bool,
    pub frames_in_flight: usize,
}

impl Default for GraphicsConfig {
    fn default() -> Self {
        Self {
            application_name: "replicant".to_string(),
            backend_preference: BackendPreference::Auto,
            enable_validation: cfg!(debug_assertions),
            frames_in_flight: 2,
        }
    }
}

/// Probes all graphics backends (`Vulkan`, `DirectX 12`, `Metal`) on the host machine.
pub fn probe_backends(application_name: &str) -> Vec<BackendReport> {
    let desc = InstanceDesc {
        application_name: application_name.to_string(),
        enable_validation: false,
    };
    Instance::probe_backends(&desc)
}

/// Enumerates physical GPU adapters using the requested runtime `BackendPreference`.
pub fn enumerate_adapters(
    preference: BackendPreference,
) -> RhiResult<(Backend, Vec<AdapterInfo>)> {
    let instance = Instance::with_preference(preference, &InstanceDesc::default())?;
    let backend = instance.backend();
    let adapters = instance.enumerate_adapters()?;
    Ok((backend, adapters))
}

/// Picks the best adapter index from an enumerated list (`DiscreteGpu > IntegratedGpu > VirtualGpu > Cpu`).
pub fn select_best_adapter(adapters: &[AdapterInfo]) -> Option<&AdapterInfo> {
    adapters.iter().max_by_key(|adapter| {
        let queue_bonus = (u32::from(adapter.queue_capabilities.graphics) * 20)
            + (u32::from(adapter.queue_capabilities.compute) * 10);
        adapter.adapter_type.selection_score() + queue_bonus
    })
}

/// High-level Engine Graphics runtime owning the selected RHI `Device`, `Instance`, and frame timeline.
pub struct GraphicsEngine {
    // Field drop order matters: `device` MUST drop before `instance` so `VkDevice`
    // is destroyed prior to `VkInstance`.
    device: Device,
    _instance: Instance,
    frame_fence: FenceId,
    frame_number: u64,
    frames_in_flight: usize,
}

impl GraphicsEngine {
    /// Initializes the engine graphics subsystem using runtime backend selection
    /// and picks the highest-ranked physical GPU adapter.
    pub fn new(config: GraphicsConfig) -> RhiResult<Self> {
        let instance_desc = InstanceDesc {
            application_name: config.application_name,
            enable_validation: config.enable_validation,
        };
        let instance = Instance::with_preference(config.backend_preference, &instance_desc)?;
        let adapters = instance.enumerate_adapters()?;

        let best = select_best_adapter(&adapters).ok_or_else(|| RhiError::NoSuitableAdapter {
            detail: format!(
                "{} initialized, but 0 physical GPU adapters were enumerated",
                instance.backend()
            ),
        })?;

        let mut device = instance.create_device(&DeviceDesc {
            adapter_index: best.adapter_index,
            label: Some("replicant_primary_device".to_string()),
        })?;
        let frame_fence = device.create_timeline_fence(0)?;

        Ok(Self {
            device,
            _instance: instance,
            frame_fence,
            frame_number: 0,
            frames_in_flight: config.frames_in_flight.max(1),
        })
    }

    pub fn active_backend(&self) -> Backend {
        self.device.backend()
    }

    pub fn active_slang_target(&self) -> SlangTarget {
        self.device.backend().slang_target()
    }

    pub fn adapter_info(&self) -> &AdapterInfo {
        self.device.adapter_info()
    }

    pub fn frames_in_flight(&self) -> usize {
        self.frames_in_flight
    }

    pub fn completed_frame(&self) -> RhiResult<u64> {
        self.device.fence_value(self.frame_fence)
    }

    /// Builds, compiles (synthesizing resource barriers), encodes, and submits a frame's `RenderGraph`.
    pub fn execute_frame<F>(&mut self, build: F) -> RhiResult<u64>
    where
        F: FnOnce(&mut RenderGraph),
    {
        let mut graph = RenderGraph::new();
        build(&mut graph);

        let compiled = graph.compile();
        let (cmd_buffer, transients) = compiled.encode(&mut self.device)?;

        self.frame_number += 1;
        self.device
            .submit(&[cmd_buffer], Some((self.frame_fence, self.frame_number)))?;
        transients.release(&mut self.device)?;

        Ok(self.frame_number)
    }

    pub fn wait_idle(&self) -> RhiResult<()> {
        self.device.wait_idle()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_discrete_gpu_over_integrated_and_cpu() {
        let adapters = vec![
            AdapterInfo {
                adapter_index: 0,
                name: "Software Rasterizer".to_string(),
                vendor_id: 0,
                device_id: 1,
                adapter_type: AdapterType::Cpu,
                backend: Backend::Vulkan,
                api_version: ApiVersion::new(1, 3, 0),
                queue_capabilities: QueueCapabilities {
                    graphics: true,
                    compute: true,
                    transfer: true,
                },
            },
            AdapterInfo {
                adapter_index: 1,
                name: "Integrated Graphics".to_string(),
                vendor_id: 0x8086,
                device_id: 2,
                adapter_type: AdapterType::IntegratedGpu,
                backend: Backend::Vulkan,
                api_version: ApiVersion::new(1, 3, 0),
                queue_capabilities: QueueCapabilities {
                    graphics: true,
                    compute: true,
                    transfer: true,
                },
            },
            AdapterInfo {
                adapter_index: 2,
                name: "Discrete RTX".to_string(),
                vendor_id: 0x10DE,
                device_id: 3,
                adapter_type: AdapterType::DiscreteGpu,
                backend: Backend::Vulkan,
                api_version: ApiVersion::new(1, 3, 280),
                queue_capabilities: QueueCapabilities {
                    graphics: true,
                    compute: true,
                    transfer: true,
                },
            },
        ];

        let selected = select_best_adapter(&adapters).unwrap();
        assert_eq!(selected.adapter_index, 2);
        assert_eq!(selected.name, "Discrete RTX");
    }
}
