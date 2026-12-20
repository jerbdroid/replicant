//! High-level Engine Graphics API for Replicant.
//!
//! Separates engine rendering concepts (declarative `RenderGraph`, automatic barrier synthesis,
//! swapchain viewport lifecycle, frame timeline pacing, and Slang `ShaderAsset`s) from the
//! low-level `replicant_rhi` Device API and OS windowing crates.

pub mod draw_list;
pub mod graph;
pub mod material;

pub use draw_list::{
    AssetEpoch, ByteSlice, CacheId, CachedPacket, CompileOptions, CompiledDrawList,
    CompiledDrawListBuilder, CompiledDrawListStats, CompiledFrameDrawLists, DrawCommand,
    DrawEntry, DrawListCompiler, DrawListShard, DrawMobility, DrawPacket, DrawPhase,
    DrawPhaseMask, FrameDrawLists, HighLevelDrawList, IndexBufferBinding, MAX_VERTEX_STREAMS,
    MaterialId, MaterialResolver, MaterialTag, MeshId, MeshResolver, MeshTag, NoOpPacketCache,
    PacketCache, ReplayStats, ResolvedMaterial, ResolvedMesh, SortKey, SortPolicy,
    VertexStreamBinding, ViewId,
};
pub use graph::{
    CompiledPassPlan, CompiledRenderGraph, ComputePassBuilder, GraphBuffer, GraphTexture,
    RenderGraph, RenderPassBuilder, TransferPassBuilder, TransientAllocations,
    VirtualBufferTransition, VirtualTextureTransition,
};
pub use material::ShaderAsset;
pub use replicant_rhi::{
    AdapterInfo, AdapterType, ApiVersion, Backend, BackendPreference, BackendReport,
    HasDisplayHandle, HasWindowHandle, IndexFormat, LoadOp, MAX_PUSH_CONSTANT_BYTES, PresentMode,
    PushConstantBytes, QueueCapabilities, RhiError, ScissorRect, SlangShaderPackage, SlangTarget,
    StoreOp, TextureFormat, Viewport,
};

use cerberus::scheduler::{ExternalGate, TaskGraph, TaskPool};
use replicant_rhi::{
    AcquireOutcome, Device, DeviceDesc, FenceId, Instance, InstanceDesc, PresentOutcome, RhiResult,
    SurfaceId, SwapchainDesc, SwapchainId,
};

/// Engine startup configuration for graphics initialization and runtime backend selection.
#[derive(Debug, Clone)]
pub struct GraphicsConfig {
    pub application_name: String,
    pub backend_preference: BackendPreference,
    pub enable_validation: bool,
    pub frames_in_flight: usize,
    pub present_mode: PresentMode,
}

impl Default for GraphicsConfig {
    fn default() -> Self {
        Self {
            application_name: "replicant".to_string(),
            backend_preference: BackendPreference::Auto,
            enable_validation: cfg!(debug_assertions),
            frames_in_flight: 2,
            present_mode: PresentMode::Fifo,
        }
    }
}

/// Per-window swapchain presentation target managed by `GraphicsEngine`.
#[derive(Debug)]
pub struct ViewportSurface {
    surface_id: SurfaceId,
    swapchain_id: SwapchainId,
    desc: SwapchainDesc,
    needs_reconfigure: bool,
}

impl ViewportSurface {
    pub fn dimensions(&self) -> (u32, u32) {
        (self.desc.width, self.desc.height)
    }

    pub fn present_mode(&self) -> PresentMode {
        self.desc.present_mode
    }
}

/// Result of attempting to render and present a single frame onto a `ViewportSurface`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceFrameStatus {
    /// Frame was rendered and queued for presentation.
    Presented { frame_number: u64 },
    /// Window client area is currently `0x0` (minimized); rendering was skipped cleanly.
    SkippedMinimized,
    /// Swapchain reported out-of-date during acquisition and was marked for reconfiguration.
    SkippedOutOfDate,
}

/// Probes all graphics backends (`Vulkan`, `DirectX 12`, `Metal`) on the host machine.
pub fn probe_backends(application_name: &str) -> Vec<BackendReport> {
    let desc = InstanceDesc {
        application_name: application_name.to_string(),
        enable_validation: false,
        surface_display: None,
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

/// Per-in-flight-frame slot tracking transient allocations and fence readiness.
struct FrameSlot {
    submitted_frame: u64,
    transients: Option<TransientAllocations>,
    gate: ExternalGate,
}

impl FrameSlot {
    fn new() -> Self {
        Self {
            submitted_frame: 0,
            transients: None,
            gate: ExternalGate::signaled(),
        }
    }
}

/// High-level Engine Graphics runtime owning the selected RHI `Device`, `Instance`,
/// frame timeline, ring-buffered `frames_in_flight` transient reclamation slots,
/// and an optional shared Cerberus `TaskPool` + reusable `TaskGraph` for parallel
/// `RenderGraph` pass recording.
pub struct GraphicsEngine {
    // Field drop order matters: `device` MUST drop before `instance` so `VkDevice`
    // and swapchains are destroyed prior to `VkSurfaceKHR` and `VkInstance`.
    device: Device,
    instance: Instance,
    frame_fence: FenceId,
    frame_number: u64,
    frames_in_flight: usize,
    frame_slots: Vec<FrameSlot>,
    task_pool: Option<TaskPool>,
    render_task_graph: TaskGraph,
}

impl GraphicsEngine {
    /// Initializes an offscreen / headless `GraphicsEngine` without a presentation surface.
    pub fn new(config: GraphicsConfig) -> RhiResult<Self> {
        let instance_desc = InstanceDesc {
            application_name: config.application_name,
            enable_validation: config.enable_validation,
            surface_display: None,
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
            compatible_surface: None,
        })?;
        let frame_fence = device.create_timeline_fence(0)?;

        let frames_in_flight = config.frames_in_flight.max(1);
        let frame_slots = (0..frames_in_flight).map(|_| FrameSlot::new()).collect();

        Ok(Self {
            device,
            instance,
            frame_fence,
            frame_number: 0,
            frames_in_flight,
            frame_slots,
            task_pool: None,
            render_task_graph: TaskGraph::with_name("render_graph"),
        })
    }

    /// Initializes `GraphicsEngine` configured for presentation onto `surface_target`
    /// and creates the primary `ViewportSurface` swapchain.
    pub fn new_with_surface<T>(
        config: GraphicsConfig,
        surface_target: &T,
        width: u32,
        height: u32,
    ) -> RhiResult<(Self, ViewportSurface)>
    where
        T: HasDisplayHandle + HasWindowHandle,
    {
        let raw_display = surface_target
            .display_handle()
            .map_err(|err| RhiError::NoSuitableAdapter {
                detail: format!("failed to extract RawDisplayHandle: {err}"),
            })?
            .as_raw();

        let instance_desc = InstanceDesc {
            application_name: config.application_name,
            enable_validation: config.enable_validation,
            surface_display: Some(raw_display),
        };
        let mut instance = Instance::with_preference(config.backend_preference, &instance_desc)?;
        let surface_id = instance.create_surface(surface_target)?;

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
            compatible_surface: Some(surface_id),
        })?;
        let frame_fence = device.create_timeline_fence(0)?;

        let swapchain_desc = SwapchainDesc {
            width,
            height,
            preferred_format: TextureFormat::Bgra8UnormSrgb,
            present_mode: config.present_mode,
            desired_image_count: (config.frames_in_flight as u32 + 1).max(2),
        };
        let swapchain_id = device.create_swapchain(&instance, surface_id, &swapchain_desc)?;

        let frames_in_flight = config.frames_in_flight.max(1);
        let frame_slots = (0..frames_in_flight).map(|_| FrameSlot::new()).collect();

        let engine = Self {
            device,
            instance,
            frame_fence,
            frame_number: 0,
            frames_in_flight,
            frame_slots,
            task_pool: None,
            render_task_graph: TaskGraph::with_name("render_graph"),
        };
        let viewport = ViewportSurface {
            surface_id,
            swapchain_id,
            desc: swapchain_desc,
            needs_reconfigure: false,
        };
        Ok((engine, viewport))
    }

    /// Creates an additional `ViewportSurface` for multi-window rendering on the same GPU device.
    pub fn create_viewport_surface<T>(
        &mut self,
        surface_target: &T,
        width: u32,
        height: u32,
        present_mode: PresentMode,
    ) -> RhiResult<ViewportSurface>
    where
        T: HasDisplayHandle + HasWindowHandle,
    {
        let surface_id = self.instance.create_surface(surface_target)?;
        let desc = SwapchainDesc {
            width,
            height,
            preferred_format: TextureFormat::Bgra8UnormSrgb,
            present_mode,
            desired_image_count: (self.frames_in_flight as u32 + 1).max(2),
        };
        let swapchain_id = self
            .device
            .create_swapchain(&self.instance, surface_id, &desc)?;
        Ok(ViewportSurface {
            surface_id,
            swapchain_id,
            desc,
            needs_reconfigure: false,
        })
    }

    /// Notifies `GraphicsEngine` that the window backing `viewport` changed physical pixel size.
    pub fn resize_viewport(&mut self, viewport: &mut ViewportSurface, width: u32, height: u32) {
        if viewport.desc.width != width || viewport.desc.height != height {
            viewport.desc.width = width;
            viewport.desc.height = height;
            viewport.needs_reconfigure = true;
        }
    }

    /// Waits for idle queues, releases all in-flight transient allocations, and destroys
    /// the swapchain and surface owned by `viewport` (must be called BEFORE destroying the OS window).
    pub fn destroy_viewport_surface(&mut self, viewport: ViewportSurface) -> RhiResult<()> {
        self.device.wait_idle()?;
        self.release_all_frame_slots()?;
        self.device.destroy_swapchain(viewport.swapchain_id)?;
        self.instance.destroy_surface(viewport.surface_id)?;
        Ok(())
    }

    /// Attaches a shared Cerberus [`TaskPool`] for parallel multi-pass `RenderGraph` recording.
    #[must_use]
    pub fn with_task_pool(mut self, pool: TaskPool) -> Self {
        self.task_pool = Some(pool);
        self
    }

    /// Attaches or replaces the shared Cerberus [`TaskPool`] used for parallel `RenderGraph` recording.
    pub fn set_task_pool(&mut self, pool: TaskPool) {
        self.task_pool = Some(pool);
    }

    /// Returns the attached [`TaskPool`], if any.
    #[inline]
    pub fn task_pool(&self) -> Option<&TaskPool> {
        self.task_pool.as_ref()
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

    /// Reclaims transient allocations from all `frames_in_flight` slots whose GPU
    /// timeline fence has completed (`submitted_frame <= completed_frame`), signaling
    /// their [`ExternalGate`]s. Returns the number of reclaimed slots.
    pub fn reclaim_completed_frames(&mut self) -> RhiResult<usize> {
        let completed = self.device.fence_value(self.frame_fence)?;
        let mut reclaimed = 0usize;
        for slot in &mut self.frame_slots {
            if slot.submitted_frame > 0 && completed >= slot.submitted_frame {
                if let Some(transients) = slot.transients.take() {
                    transients.release(&mut self.device)?;
                }
                slot.submitted_frame = 0;
                slot.gate.signal();
                reclaimed += 1;
            }
        }
        Ok(reclaimed)
    }

    /// Returns how many `frames_in_flight` slots currently hold live transient allocations.
    #[inline]
    pub fn pending_transient_slot_count(&self) -> usize {
        self.frame_slots
            .iter()
            .filter(|s| s.transients.is_some())
            .count()
    }

    fn release_all_frame_slots(&mut self) -> RhiResult<()> {
        for slot in &mut self.frame_slots {
            if let Some(transients) = slot.transients.take() {
                transients.release(&mut self.device)?;
            }
            slot.submitted_frame = 0;
            slot.gate.signal();
        }
        Ok(())
    }

    fn prepare_slot_for_next_frame(&mut self) -> RhiResult<(usize, ExternalGate)> {
        self.reclaim_completed_frames()?;
        let slot_idx = (self.frame_number as usize) % self.frames_in_flight;
        let slot = &mut self.frame_slots[slot_idx];
        if slot.submitted_frame > 0 {
            let completed = self.device.fence_value(self.frame_fence)?;
            if completed >= slot.submitted_frame {
                if let Some(transients) = slot.transients.take() {
                    transients.release(&mut self.device)?;
                }
                slot.submitted_frame = 0;
                slot.gate.signal();
            }
        }
        Ok((slot_idx, slot.gate.clone()))
    }

    fn commit_slot(&mut self, slot_idx: usize, frame_number: u64, transients: TransientAllocations) -> RhiResult<()> {
        let completed = self.device.fence_value(self.frame_fence)?;
        let slot = &mut self.frame_slots[slot_idx];
        // Release any previous slot transients if the slot was still occupied after wait.
        if let Some(prev) = slot.transients.take() {
            prev.release(&mut self.device)?;
        }
        if completed >= frame_number {
            // Backend completed synchronously during `submit`; release immediately and keep gate signaled.
            transients.release(&mut self.device)?;
            slot.submitted_frame = 0;
            slot.gate.signal();
        } else {
            slot.submitted_frame = frame_number;
            slot.transients = Some(transients);
            slot.gate.reset();
        }
        Ok(())
    }

    /// Executes an offscreen `RenderGraph` frame without swapchain presentation.
    pub fn execute_frame<F>(&mut self, build: F) -> RhiResult<u64>
    where
        F: FnOnce(&mut RenderGraph),
    {
        let (slot_idx, slot_gate) = self.prepare_slot_for_next_frame()?;

        let mut graph = RenderGraph::new();
        build(&mut graph);

        let compiled = graph.compile();
        self.frame_number += 1;
        let transients = if let Some(pool) = self.task_pool.as_ref()
            && compiled.pass_count() > 1
            && pool.thread_count() > 1
        {
            let (cmd_buffers, transients) = compiled.encode_parallel_with_gate(
                &mut self.device,
                pool,
                &mut self.render_task_graph,
                Some(&slot_gate),
            )?;
            self.device
                .submit(&cmd_buffers, Some((self.frame_fence, self.frame_number)))?;
            transients
        } else {
            let (cmd_buffer, transients) = compiled.encode(&mut self.device)?;
            self.device
                .submit(&[cmd_buffer], Some((self.frame_fence, self.frame_number)))?;
            transients
        };
        self.commit_slot(slot_idx, self.frame_number, transients)?;

        Ok(self.frame_number)
    }

    /// Acquires the next backbuffer of `viewport`, compiles and executes the `RenderGraph`
    /// (including automatic `Present` barrier synthesis), presents the swapchain, and handles
    /// resize/minimization recovery automatically.
    pub fn render_to_viewport<F>(
        &mut self,
        viewport: &mut ViewportSurface,
        build: F,
    ) -> RhiResult<SurfaceFrameStatus>
    where
        F: FnOnce(&mut RenderGraph, GraphTexture, (u32, u32)),
    {
        if viewport.desc.width == 0 || viewport.desc.height == 0 {
            return Ok(SurfaceFrameStatus::SkippedMinimized);
        }

        if viewport.needs_reconfigure {
            self.device.reconfigure_swapchain(
                &self.instance,
                viewport.swapchain_id,
                &viewport.desc,
            )?;
            viewport.needs_reconfigure = false;
        }

        let (slot_idx, slot_gate) = self.prepare_slot_for_next_frame()?;

        let acquired = match self
            .device
            .acquire_next_swapchain_image(viewport.swapchain_id)?
        {
            AcquireOutcome::Acquired(img) => img,
            AcquireOutcome::OutOfDate => {
                viewport.needs_reconfigure = true;
                return Ok(SurfaceFrameStatus::SkippedOutOfDate);
            }
        };

        let mut graph = RenderGraph::new();
        let backbuffer = graph.import_swapchain_target(acquired.texture);
        build(
            &mut graph,
            backbuffer,
            (acquired.width, acquired.height),
        );

        let compiled = graph.compile();
        self.frame_number += 1;
        let transients = if let Some(pool) = self.task_pool.as_ref()
            && compiled.pass_count() > 1
            && pool.thread_count() > 1
        {
            let (cmd_buffers, transients) = compiled.encode_parallel_with_gate(
                &mut self.device,
                pool,
                &mut self.render_task_graph,
                Some(&slot_gate),
            )?;
            self.device
                .submit(&cmd_buffers, Some((self.frame_fence, self.frame_number)))?;
            transients
        } else {
            let (cmd_buffer, transients) = compiled.encode(&mut self.device)?;
            self.device
                .submit(&[cmd_buffer], Some((self.frame_fence, self.frame_number)))?;
            transients
        };

        let present_outcome = self.device.present_swapchain(viewport.swapchain_id)?;
        if present_outcome == PresentOutcome::NeedsReconfigure {
            viewport.needs_reconfigure = true;
        }

        self.commit_slot(slot_idx, self.frame_number, transients)?;
        Ok(SurfaceFrameStatus::Presented {
            frame_number: self.frame_number,
        })
    }

    pub fn wait_idle(&mut self) -> RhiResult<()> {
        self.device.wait_idle()?;
        self.release_all_frame_slots()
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
