//! Low-level Render Hardware Interface (Device API) for Replicant.
//!
//! Abstracts **Vulkan 1.3**, **DirectX 12**, and **Apple Metal 3** behind runtime enum dispatch,
//! generational resource handles, pass-scoped command encoders, OS surface/swapchain presentation,
//! and Slang multi-target shaders.

mod backends;
pub mod command;
pub mod error;
pub mod handles;
pub mod pipeline;
pub mod sampler;
pub mod shader;
pub mod surface;
pub mod types;

pub use command::{
    BufferTextureCopy, CommandBuffer, CommandEncoder, ComputePassEncoder, IndexFormat,
    MAX_PUSH_CONSTANT_BYTES, PushConstantBytes, RecordedCommand, RenderPassEncoder, ScissorRect,
    TextureBlitRegion, TransferEncoder, Viewport,
};
pub use error::{RhiError, RhiResult};
pub use handles::{
    BindlessCubemapIndex, BindlessRwStorageBufferIndex, BindlessSamplerIndex,
    BindlessStorageBufferIndex, BindlessStorageTextureArrayIndex, BindlessStorageTextureIndex,
    BindlessTextureIndex, BufferId, FenceId, Handle, HandlePool, PipelineId, SamplerId,
    ShaderModuleId, SurfaceId, SwapchainId, TextureId,
};
pub use pipeline::{
    BlendFactor, BlendOp, ColorBlendState, ColorTargetState, CompareOp, ComputePipelineDesc,
    CullMode, DepthStencilStateDesc, FrontFace, GraphicsPipelineDesc, PolygonMode,
    PrimitiveTopology, VertexAttributeDesc, VertexBufferLayoutDesc, VertexFormat, VertexStepMode,
};
pub use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
pub use sampler::{AddressMode, BorderColor, FilterMode, MipmapMode, SamplerDesc};
pub use shader::{ShaderReflectionLayout, ShaderStage, SlangShaderPackage, SlangTarget};
pub use surface::{
    AcquireOutcome, AcquiredSwapchainImage, PresentMode, PresentOutcome, RawSurfaceDesc,
    SwapchainDesc,
};
pub use types::{
    AdapterInfo, AdapterType, ApiVersion, Backend, BackendPreference, BackendReport, BarrierBatch,
    BindlessHeapConfig, BufferBarrier, BufferDesc, BufferUsage, ColorAttachmentDesc,
    DepthAttachmentDesc, DeviceDesc, ExternalSemaphoreHandle, ExternalTextureHandle, InstanceDesc,
    LoadOp, MemoryLocation, QueueCapabilities, RenderPassDesc, ResourceState, StoreOp,
    TextureBarrier, TextureCompressionCaps, TextureDesc, TextureDimension, TextureFormat,
    TextureSubresourceRange, TextureUsage,
};

use backends::{BackendDevice, BackendInstance};

/// Runtime-selected GPU API entry point (`VkInstance` / `IDXGIFactory6` / Metal system query).
pub struct Instance {
    inner: BackendInstance,
}

impl Instance {
    /// Initializes an `Instance` for a specific `Backend` chosen at runtime.
    pub fn new(backend: Backend, desc: &InstanceDesc) -> RhiResult<Self> {
        Ok(Self {
            inner: BackendInstance::new(backend, desc)?,
        })
    }

    /// Initializes an `Instance` according to `BackendPreference`.
    pub fn with_preference(preference: BackendPreference, desc: &InstanceDesc) -> RhiResult<Self> {
        match preference {
            BackendPreference::Specific(backend) => Self::new(backend, desc),
            BackendPreference::Auto => {
                let mut errors = Vec::new();
                for &backend in Backend::native_priority_for_current_os() {
                    match Self::new(backend, desc) {
                        Ok(instance) => return Ok(instance),
                        Err(err) => errors.push(format!("{backend}: {err}")),
                    }
                }
                Err(RhiError::NoSuitableAdapter {
                    detail: format!(
                        "no runtime graphics backend succeeded ({})",
                        errors.join("; ")
                    ),
                })
            }
        }
    }

    /// Probes all known backends (`Vulkan`, `DirectX 12`, `Metal`) on the host system.
    pub fn probe_backends(desc: &InstanceDesc) -> Vec<BackendReport> {
        Backend::ALL
            .into_iter()
            .map(|backend| {
                let supported_on_os = backend.is_supported_on_current_os();
                match Self::new(backend, desc) {
                    Ok(instance) => match instance.enumerate_adapters() {
                        Ok(adapters) => BackendReport {
                            backend,
                            supported_on_os,
                            available: true,
                            adapter_count: adapters.len(),
                            status_message: format!(
                                "ready ({} adapter(s), Slang target: {})",
                                adapters.len(),
                                backend.slang_target()
                            ),
                        },
                        Err(err) => BackendReport {
                            backend,
                            supported_on_os,
                            available: false,
                            adapter_count: 0,
                            status_message: err.to_string(),
                        },
                    },
                    Err(err) => BackendReport {
                        backend,
                        supported_on_os,
                        available: false,
                        adapter_count: 0,
                        status_message: err.to_string(),
                    },
                }
            })
            .collect()
    }

    pub fn backend(&self) -> Backend {
        self.inner.backend()
    }

    /// Creates a presentation surface from any `raw-window-handle` provider (such as `replicant_platform::SurfaceTarget`).
    pub fn create_surface<T>(&mut self, target: &T) -> RhiResult<SurfaceId>
    where
        T: HasDisplayHandle + HasWindowHandle,
    {
        let display = target
            .display_handle()
            .map_err(|err| RhiError::ApiError {
                backend: self.backend(),
                message: format!("failed to borrow RawDisplayHandle: {err}"),
            })?
            .as_raw();
        let window = target
            .window_handle()
            .map_err(|err| RhiError::ApiError {
                backend: self.backend(),
                message: format!("failed to borrow RawWindowHandle: {err}"),
            })?
            .as_raw();

        self.inner.create_surface(RawSurfaceDesc { display, window })
    }

    pub fn destroy_surface(&mut self, id: SurfaceId) -> RhiResult<()> {
        self.inner.destroy_surface(id)
    }

    pub fn enumerate_adapters(&self) -> RhiResult<Vec<AdapterInfo>> {
        self.inner.enumerate_adapters()
    }

    pub fn create_device(&self, desc: &DeviceDesc) -> RhiResult<Device> {
        Ok(Device {
            inner: self.inner.create_device(desc)?,
        })
    }
}

/// Logical GPU device owning generational resource pools, swapchains, command queues, and timeline fences.
pub struct Device {
    inner: BackendDevice,
}

impl Device {
    pub fn backend(&self) -> Backend {
        self.inner.backend()
    }

    pub fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }

    /// Returns the effective descriptor capacities of the device's global bindless heap
    /// (clamped to physical adapter limits).
    pub fn bindless_capacities(&self) -> BindlessHeapConfig {
        self.inner.bindless_capacities()
    }

    pub fn create_command_encoder(&self) -> CommandEncoder {
        CommandEncoder::new(self.backend())
    }

    pub fn create_buffer(&mut self, desc: BufferDesc) -> RhiResult<BufferId> {
        self.inner.create_buffer(desc)
    }

    /// Writes CPU bytes directly into a host-visible buffer (`MemoryLocation::CpuToGpu` or `GpuToCpu`).
    ///
    /// For `MemoryLocation::GpuOnly` buffers, upload into a `CpuToGpu | BufferUsage::COPY_SRC`
    /// staging buffer and copy via `TransferEncoder::copy_buffer`.
    pub fn write_buffer(&mut self, id: BufferId, offset: u64, data: &[u8]) -> RhiResult<()> {
        self.inner.write_buffer(id, offset, data)
    }

    /// Reads CPU bytes directly from a host-visible buffer (`MemoryLocation::GpuToCpu` or `CpuToGpu`).
    ///
    /// Caller must ensure any GPU writes to the buffer have completed (e.g. via timeline fence).
    pub fn read_buffer(&self, id: BufferId, offset: u64, dst: &mut [u8]) -> RhiResult<()> {
        self.inner.read_buffer(id, offset, dst)
    }

    pub fn destroy_buffer(&mut self, id: BufferId) -> RhiResult<()> {
        self.inner.destroy_buffer(id)
    }

    pub fn create_texture(&mut self, desc: TextureDesc) -> RhiResult<TextureId> {
        self.inner.create_texture(desc)
    }

    /// Returns `true` if this device can import Windows DXGI/D3D11 shared NT texture handles
    /// (`VK_KHR_external_memory_win32` with `D3D11_TEXTURE` handle type).
    pub fn supports_external_memory_win32(&self) -> bool {
        self.inner.supports_external_memory_win32()
    }

    /// Imports an externally allocated GPU texture (e.g., a D3D11 `SHARED_NTHANDLE` texture on
    /// Windows) into this device for zero-copy rendering.
    ///
    /// Ownership of the OS handle remains with the caller; destroying the returned [`TextureId`]
    /// releases only this device's imported view/image/memory binding.
    pub fn import_shared_texture(
        &mut self,
        desc: TextureDesc,
        handle: ExternalTextureHandle,
    ) -> RhiResult<TextureId> {
        self.inner.import_shared_texture(desc, handle)
    }

    pub fn destroy_texture(&mut self, id: TextureId) -> RhiResult<()> {
        self.inner.destroy_texture(id)
    }

    pub fn create_sampler(&mut self, desc: &SamplerDesc) -> RhiResult<SamplerId> {
        self.inner.create_sampler(desc)
    }

    pub fn destroy_sampler(&mut self, id: SamplerId) -> RhiResult<()> {
        self.inner.destroy_sampler(id)
    }

    /// Returns the global bindless sampled-texture index for `id`, or `Ok(None)` if the texture
    /// was not created with [`TextureUsage::SAMPLED`].
    pub fn texture_bindless_index(&self, id: TextureId) -> RhiResult<Option<BindlessTextureIndex>> {
        self.inner.texture_bindless_index(id)
    }

    /// Transfers the global bindless sampled-texture descriptor slot from `old_texture` to
    /// `new_texture` in place and overwrites the descriptor with `new_texture`'s view.
    ///
    /// Ownership of the bindless slot moves to `new_texture`, so subsequently destroying
    /// `old_texture` does **not** free the bindless index back to the free-list.
    ///
    /// Callers must ensure no in-flight GPU submission is actively sampling `old_texture`
    /// when invoking this method (e.g., `device.wait_idle()` on dev hot-reload).
    pub fn rebind_texture_bindless_slot(
        &mut self,
        old_texture: TextureId,
        new_texture: TextureId,
    ) -> RhiResult<BindlessTextureIndex> {
        self.inner
            .rebind_texture_bindless_slot(old_texture, new_texture)
    }

    /// Returns the global bindless storage-texture index for `id`, or `Ok(None)` if the texture
    /// was not created with [`TextureUsage::STORAGE`].
    pub fn texture_storage_index(
        &self,
        id: TextureId,
    ) -> RhiResult<Option<BindlessStorageTextureIndex>> {
        self.inner.texture_storage_index(id)
    }

    /// Returns the global bindless sampler index for `id`.
    pub fn sampler_bindless_index(&self, id: SamplerId) -> RhiResult<BindlessSamplerIndex> {
        self.inner.sampler_bindless_index(id)
    }

    /// Returns the global bindless storage-buffer index for `id`, or `Ok(None)` if the buffer
    /// was not created with [`BufferUsage::STORAGE`].
    pub fn buffer_storage_index(
        &self,
        id: BufferId,
    ) -> RhiResult<Option<BindlessStorageBufferIndex>> {
        self.inner.buffer_storage_index(id)
    }

    /// Returns the global bindless read-write storage-buffer index (`binding 4`) for `id`,
    /// or `Ok(None)` if the buffer was not created with [`BufferUsage::STORAGE`].
    pub fn buffer_rw_storage_index(
        &self,
        id: BufferId,
    ) -> RhiResult<Option<BindlessRwStorageBufferIndex>> {
        self.inner.buffer_rw_storage_index(id)
    }

    /// Returns the global bindless sampled cubemap index (`binding 5`) for `id`, or `Ok(None)`
    /// if the texture is not a sampled [`TextureDimension::Cube`].
    pub fn texture_cubemap_index(
        &self,
        id: TextureId,
    ) -> RhiResult<Option<BindlessCubemapIndex>> {
        self.inner.texture_cubemap_index(id)
    }

    /// Returns the global bindless 2D-array storage-texture index (`binding 6`) for `mip_level`
    /// of a storage [`TextureDimension::Cube`], or `Ok(None)` if unavailable.
    pub fn texture_storage_array_mip_index(
        &self,
        id: TextureId,
        mip_level: u32,
    ) -> RhiResult<Option<BindlessStorageTextureArrayIndex>> {
        self.inner.texture_storage_array_mip_index(id, mip_level)
    }

    pub fn create_shader_module(&mut self, pkg: &SlangShaderPackage) -> RhiResult<ShaderModuleId> {
        self.inner.create_shader_module(pkg)
    }

    pub fn destroy_shader_module(&mut self, id: ShaderModuleId) -> RhiResult<()> {
        self.inner.destroy_shader_module(id)
    }

    pub fn create_graphics_pipeline(
        &mut self,
        desc: &GraphicsPipelineDesc,
    ) -> RhiResult<PipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }

    pub fn destroy_graphics_pipeline(&mut self, id: PipelineId) -> RhiResult<()> {
        self.inner.destroy_graphics_pipeline(id)
    }

    pub fn create_compute_pipeline(
        &mut self,
        desc: &ComputePipelineDesc,
    ) -> RhiResult<PipelineId> {
        self.inner.create_compute_pipeline(desc)
    }

    pub fn destroy_compute_pipeline(&mut self, id: PipelineId) -> RhiResult<()> {
        self.inner.destroy_compute_pipeline(id)
    }

    pub fn create_timeline_fence(&mut self, initial_value: u64) -> RhiResult<FenceId> {
        self.inner.create_timeline_fence(initial_value)
    }

    /// Returns `true` if this device can import Windows DXGI/D3D11.4/D3D12 shared timeline fences
    /// (`VK_KHR_external_semaphore_win32` + Vulkan 1.2 timeline semaphores).
    pub fn supports_external_semaphore_win32(&self) -> bool {
        self.inner.supports_external_semaphore_win32()
    }

    /// Imports an externally allocated GPU timeline fence (e.g., a D3D11.4 `ID3D11Fence` shared
    /// NT handle) for GPU-to-GPU cross-API synchronization.
    pub fn import_shared_timeline_fence(
        &mut self,
        initial_value: u64,
        handle: ExternalSemaphoreHandle,
    ) -> RhiResult<FenceId> {
        self.inner
            .import_shared_timeline_fence(initial_value, handle)
    }

    pub fn destroy_fence(&mut self, fence: FenceId) -> RhiResult<()> {
        self.inner.destroy_fence(fence)
    }

    pub fn fence_value(&self, fence: FenceId) -> RhiResult<u64> {
        self.inner.fence_value(fence)
    }

    pub fn create_swapchain(
        &mut self,
        instance: &Instance,
        surface_id: SurfaceId,
        desc: &SwapchainDesc,
    ) -> RhiResult<SwapchainId> {
        self.inner
            .create_swapchain(&instance.inner, surface_id, desc)
    }

    pub fn reconfigure_swapchain(
        &mut self,
        instance: &Instance,
        swapchain_id: SwapchainId,
        desc: &SwapchainDesc,
    ) -> RhiResult<()> {
        self.inner
            .reconfigure_swapchain(&instance.inner, swapchain_id, desc)
    }

    pub fn destroy_swapchain(&mut self, swapchain_id: SwapchainId) -> RhiResult<()> {
        self.inner.destroy_swapchain(swapchain_id)
    }

    pub fn acquire_next_swapchain_image(
        &mut self,
        swapchain_id: SwapchainId,
    ) -> RhiResult<AcquireOutcome> {
        self.inner.acquire_next_swapchain_image(swapchain_id)
    }

    pub fn present_swapchain(&mut self, swapchain_id: SwapchainId) -> RhiResult<PresentOutcome> {
        self.inner.present_swapchain(swapchain_id)
    }

    pub fn submit(
        &mut self,
        command_buffers: &[CommandBuffer],
        signal_fence: Option<(FenceId, u64)>,
    ) -> RhiResult<u64> {
        self.inner
            .submit_with_external_sync(command_buffers, signal_fence, None, None)
    }

    /// Submits `command_buffers` with optional external GPU-to-GPU timeline fence wait/signal
    /// pairs (e.g., signaling an imported D3D11.4 `ID3D11Fence` on completion).
    pub fn submit_with_external_sync(
        &mut self,
        command_buffers: &[CommandBuffer],
        signal_fence: Option<(FenceId, u64)>,
        external_wait: Option<(FenceId, u64)>,
        external_signal: Option<(FenceId, u64)>,
    ) -> RhiResult<u64> {
        self.inner.submit_with_external_sync(
            command_buffers,
            signal_fence,
            external_wait,
            external_signal,
        )
    }

    pub fn wait_idle(&self) -> RhiResult<()> {
        self.inner.wait_idle()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_runtime_backend_preferences() {
        assert_eq!(
            "auto".parse::<BackendPreference>().unwrap(),
            BackendPreference::Auto
        );
        assert_eq!(
            "vulkan".parse::<BackendPreference>().unwrap(),
            BackendPreference::Specific(Backend::Vulkan)
        );
        assert_eq!(
            "dx12".parse::<BackendPreference>().unwrap(),
            BackendPreference::Specific(Backend::Dx12)
        );
        assert_eq!(
            "metal".parse::<BackendPreference>().unwrap(),
            BackendPreference::Specific(Backend::Metal)
        );
    }

    #[test]
    fn formats_api_version() {
        let version = ApiVersion::new(1, 3, 280);
        assert_eq!(version.to_string(), "1.3.280");
    }

    #[test]
    fn records_pass_scoped_commands() {
        let mut encoder = CommandEncoder::new(Backend::Vulkan);
        let tex = TextureId::new(0, 1);
        let buf_a = BufferId::new(0, 1);
        let buf_b = BufferId::new(1, 1);

        {
            let mut xfer = encoder.begin_transfer_pass();
            xfer.copy_buffer(buf_a, buf_b, 0, 0, 256);
        }

        let mut barriers = BarrierBatch::default();
        barriers.textures.push(TextureBarrier::whole(
            tex,
            ResourceState::Undefined,
            ResourceState::ColorAttachmentWrite,
        ));
        encoder.pipeline_barriers(&barriers);

        {
            let mut rpass = encoder.begin_render_pass(RenderPassDesc {
                label: Some("forward".to_string()),
                color_attachments: vec![ColorAttachmentDesc {
                    texture: tex,
                    load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store_op: StoreOp::Store,
                }],
                depth_attachment: None,
            });
            rpass.draw(3, 1, 0, 0);
        }

        let cmd_buf = encoder.finish();
        assert_eq!(cmd_buf.recorded_commands().len(), 7);
    }

    #[test]
    fn probes_backends_without_panicking() {
        let reports = Instance::probe_backends(&InstanceDesc::default());
        assert_eq!(reports.len(), 3);
    }
}
