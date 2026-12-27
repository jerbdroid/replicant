#[cfg(feature = "dx12")]
pub mod dx12;
#[cfg(feature = "metal")]
pub mod metal;
#[cfg(feature = "vulkan")]
pub mod vulkan;

use crate::command::CommandBuffer;
use crate::error::{RhiError, RhiResult};
use crate::handles::{
    BindlessCubemapIndex, BindlessRwStorageBufferIndex, BindlessSamplerIndex,
    BindlessStorageBufferIndex, BindlessStorageTextureArrayIndex, BindlessStorageTextureIndex,
    BindlessTextureIndex, BufferId, FenceId, PipelineId, SamplerId, ShaderModuleId, SurfaceId,
    SwapchainId, TextureId,
};
use crate::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc};
use crate::sampler::SamplerDesc;
use crate::shader::SlangShaderPackage;
use crate::surface::{AcquireOutcome, PresentOutcome, RawSurfaceDesc, SwapchainDesc};
use crate::types::{
    AdapterInfo, Backend, BindlessHeapConfig, BufferDesc, DeviceDesc, ExternalSemaphoreHandle,
    ExternalTextureHandle, InstanceDesc, TextureDesc,
};

/// Enum-dispatched backend instance enabling zero-vtable runtime selection
/// (e.g. Vulkan vs DirectX 12 on Windows, or Metal vs Vulkan on macOS).
pub(crate) enum BackendInstance {
    #[cfg(feature = "vulkan")]
    Vulkan(vulkan::VulkanInstance),
    #[cfg(feature = "dx12")]
    Dx12(dx12::Dx12Instance),
    #[cfg(feature = "metal")]
    Metal(metal::MetalInstance),
}

impl BackendInstance {
    pub fn new(backend: Backend, desc: &InstanceDesc) -> RhiResult<Self> {
        match backend {
            Backend::Vulkan => {
                #[cfg(feature = "vulkan")]
                {
                    vulkan::VulkanInstance::new(desc).map(Self::Vulkan)
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    let _ = desc;
                    Err(RhiError::BackendDisabledAtCompileTime {
                        backend: Backend::Vulkan,
                    })
                }
            }
            Backend::Dx12 => {
                #[cfg(feature = "dx12")]
                {
                    dx12::Dx12Instance::new(desc).map(Self::Dx12)
                }
                #[cfg(not(feature = "dx12"))]
                {
                    let _ = desc;
                    Err(RhiError::BackendDisabledAtCompileTime {
                        backend: Backend::Dx12,
                    })
                }
            }
            Backend::Metal => {
                #[cfg(feature = "metal")]
                {
                    metal::MetalInstance::new(desc).map(Self::Metal)
                }
                #[cfg(not(feature = "metal"))]
                {
                    let _ = desc;
                    Err(RhiError::BackendDisabledAtCompileTime {
                        backend: Backend::Metal,
                    })
                }
            }
        }
    }

    pub fn backend(&self) -> Backend {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => Backend::Vulkan,
            #[cfg(feature = "dx12")]
            Self::Dx12(_) => Backend::Dx12,
            #[cfg(feature = "metal")]
            Self::Metal(_) => Backend::Metal,
        }
    }

    pub fn create_surface(&mut self, raw: RawSurfaceDesc) -> RhiResult<SurfaceId> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(inner) => inner.create_surface(raw),
            #[cfg(feature = "dx12")]
            Self::Dx12(inner) => inner.create_surface(raw),
            #[cfg(feature = "metal")]
            Self::Metal(inner) => inner.create_surface(raw),
        }
    }

    pub fn destroy_surface(&mut self, id: SurfaceId) -> RhiResult<()> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(inner) => inner.destroy_surface(id),
            #[cfg(feature = "dx12")]
            Self::Dx12(inner) => inner.destroy_surface(id),
            #[cfg(feature = "metal")]
            Self::Metal(inner) => inner.destroy_surface(id),
        }
    }

    pub fn enumerate_adapters(&self) -> RhiResult<Vec<AdapterInfo>> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(inner) => inner.enumerate_adapters(),
            #[cfg(feature = "dx12")]
            Self::Dx12(inner) => inner.enumerate_adapters(),
            #[cfg(feature = "metal")]
            Self::Metal(inner) => inner.enumerate_adapters(),
        }
    }

    pub fn create_device(&self, desc: &DeviceDesc) -> RhiResult<BackendDevice> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(inner) => inner.create_device(desc).map(BackendDevice::Vulkan),
            #[cfg(feature = "dx12")]
            Self::Dx12(inner) => inner.create_device(desc).map(BackendDevice::Dx12),
            #[cfg(feature = "metal")]
            Self::Metal(inner) => inner.create_device(desc).map(BackendDevice::Metal),
        }
    }
}

pub(crate) enum BackendDevice {
    #[cfg(feature = "vulkan")]
    Vulkan(vulkan::VulkanDevice),
    #[cfg(feature = "dx12")]
    Dx12(dx12::Dx12Device),
    #[cfg(feature = "metal")]
    Metal(metal::MetalDevice),
}

impl BackendDevice {
    pub fn backend(&self) -> Backend {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => Backend::Vulkan,
            #[cfg(feature = "dx12")]
            Self::Dx12(_) => Backend::Dx12,
            #[cfg(feature = "metal")]
            Self::Metal(_) => Backend::Metal,
        }
    }

    pub fn adapter_info(&self) -> &AdapterInfo {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.adapter_info(),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.adapter_info(),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.adapter_info(),
        }
    }

    pub fn bindless_capacities(&self) -> BindlessHeapConfig {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.bindless_capacities(),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.bindless_capacities(),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.bindless_capacities(),
        }
    }

    pub fn create_buffer(&mut self, desc: BufferDesc) -> RhiResult<BufferId> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.create_buffer(desc),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.create_buffer(desc),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.create_buffer(desc),
        }
    }

    pub fn write_buffer(&mut self, id: BufferId, offset: u64, data: &[u8]) -> RhiResult<()> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.write_buffer(id, offset, data),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.write_buffer(id, offset, data),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.write_buffer(id, offset, data),
        }
    }

    pub fn read_buffer(&self, id: BufferId, offset: u64, dst: &mut [u8]) -> RhiResult<()> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.read_buffer(id, offset, dst),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.read_buffer(id, offset, dst),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.read_buffer(id, offset, dst),
        }
    }

    pub fn destroy_buffer(&mut self, id: BufferId) -> RhiResult<()> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.destroy_buffer(id),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.destroy_buffer(id),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.destroy_buffer(id),
        }
    }

    pub fn create_texture(&mut self, desc: TextureDesc) -> RhiResult<TextureId> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.create_texture(desc),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.create_texture(desc),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.create_texture(desc),
        }
    }

    pub fn supports_external_memory_win32(&self) -> bool {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.supports_external_memory_win32(),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.supports_external_memory_win32(),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.supports_external_memory_win32(),
        }
    }

    pub fn import_shared_texture(
        &mut self,
        desc: TextureDesc,
        handle: ExternalTextureHandle,
    ) -> RhiResult<TextureId> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.import_shared_texture(desc, handle),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.import_shared_texture(desc, handle),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.import_shared_texture(desc, handle),
        }
    }

    pub fn destroy_texture(&mut self, id: TextureId) -> RhiResult<()> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.destroy_texture(id),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.destroy_texture(id),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.destroy_texture(id),
        }
    }

    pub fn create_sampler(&mut self, desc: &SamplerDesc) -> RhiResult<SamplerId> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.create_sampler(desc),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.create_sampler(desc),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.create_sampler(desc),
        }
    }

    pub fn destroy_sampler(&mut self, id: SamplerId) -> RhiResult<()> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.destroy_sampler(id),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.destroy_sampler(id),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.destroy_sampler(id),
        }
    }

    pub fn texture_bindless_index(&self, id: TextureId) -> RhiResult<Option<BindlessTextureIndex>> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.texture_bindless_index(id),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.texture_bindless_index(id),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.texture_bindless_index(id),
        }
    }

    pub fn rebind_texture_bindless_slot(
        &mut self,
        old_texture: TextureId,
        new_texture: TextureId,
    ) -> RhiResult<BindlessTextureIndex> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.rebind_texture_bindless_slot(old_texture, new_texture),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.rebind_texture_bindless_slot(old_texture, new_texture),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.rebind_texture_bindless_slot(old_texture, new_texture),
        }
    }

    pub fn texture_storage_index(
        &self,
        id: TextureId,
    ) -> RhiResult<Option<BindlessStorageTextureIndex>> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.texture_storage_index(id),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.texture_storage_index(id),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.texture_storage_index(id),
        }
    }

    pub fn sampler_bindless_index(&self, id: SamplerId) -> RhiResult<BindlessSamplerIndex> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.sampler_bindless_index(id),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.sampler_bindless_index(id),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.sampler_bindless_index(id),
        }
    }

    pub fn buffer_storage_index(
        &self,
        id: BufferId,
    ) -> RhiResult<Option<BindlessStorageBufferIndex>> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.buffer_storage_index(id),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.buffer_storage_index(id),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.buffer_storage_index(id),
        }
    }

    pub fn buffer_rw_storage_index(
        &self,
        id: BufferId,
    ) -> RhiResult<Option<BindlessRwStorageBufferIndex>> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.buffer_rw_storage_index(id),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.buffer_rw_storage_index(id),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.buffer_rw_storage_index(id),
        }
    }

    pub fn texture_cubemap_index(
        &self,
        id: TextureId,
    ) -> RhiResult<Option<BindlessCubemapIndex>> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.texture_cubemap_index(id),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.texture_cubemap_index(id),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.texture_cubemap_index(id),
        }
    }

    pub fn texture_storage_array_mip_index(
        &self,
        id: TextureId,
        mip_level: u32,
    ) -> RhiResult<Option<BindlessStorageTextureArrayIndex>> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.texture_storage_array_mip_index(id, mip_level),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.texture_storage_array_mip_index(id, mip_level),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.texture_storage_array_mip_index(id, mip_level),
        }
    }

    pub fn create_shader_module(&mut self, pkg: &SlangShaderPackage) -> RhiResult<ShaderModuleId> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.create_shader_module(pkg),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.create_shader_module(pkg),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.create_shader_module(pkg),
        }
    }

    pub fn destroy_shader_module(&mut self, id: ShaderModuleId) -> RhiResult<()> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.destroy_shader_module(id),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.destroy_shader_module(id),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.destroy_shader_module(id),
        }
    }

    pub fn create_graphics_pipeline(
        &mut self,
        desc: &GraphicsPipelineDesc,
    ) -> RhiResult<PipelineId> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.create_graphics_pipeline(desc),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.create_graphics_pipeline(desc),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.create_graphics_pipeline(desc),
        }
    }

    pub fn destroy_graphics_pipeline(&mut self, id: PipelineId) -> RhiResult<()> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.destroy_graphics_pipeline(id),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.destroy_graphics_pipeline(id),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.destroy_graphics_pipeline(id),
        }
    }

    pub fn create_compute_pipeline(
        &mut self,
        desc: &ComputePipelineDesc,
    ) -> RhiResult<PipelineId> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.create_compute_pipeline(desc),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.create_compute_pipeline(desc),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.create_compute_pipeline(desc),
        }
    }

    pub fn destroy_compute_pipeline(&mut self, id: PipelineId) -> RhiResult<()> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.destroy_compute_pipeline(id),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.destroy_compute_pipeline(id),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.destroy_compute_pipeline(id),
        }
    }

    pub fn create_timeline_fence(&mut self, initial_value: u64) -> RhiResult<FenceId> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.create_timeline_fence(initial_value),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.create_timeline_fence(initial_value),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.create_timeline_fence(initial_value),
        }
    }

    pub fn supports_external_semaphore_win32(&self) -> bool {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.supports_external_semaphore_win32(),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.supports_external_semaphore_win32(),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.supports_external_semaphore_win32(),
        }
    }

    pub fn import_shared_timeline_fence(
        &mut self,
        initial_value: u64,
        handle: ExternalSemaphoreHandle,
    ) -> RhiResult<FenceId> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.import_shared_timeline_fence(initial_value, handle),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.import_shared_timeline_fence(initial_value, handle),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.import_shared_timeline_fence(initial_value, handle),
        }
    }

    pub fn destroy_fence(&mut self, fence: FenceId) -> RhiResult<()> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.destroy_fence(fence),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.destroy_fence(fence),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.destroy_fence(fence),
        }
    }

    pub fn fence_value(&self, fence: FenceId) -> RhiResult<u64> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.fence_value(fence),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.fence_value(fence),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.fence_value(fence),
        }
    }

    pub fn create_swapchain(
        &mut self,
        instance: &BackendInstance,
        surface_id: SurfaceId,
        desc: &SwapchainDesc,
    ) -> RhiResult<SwapchainId> {
        match (self, instance) {
            #[cfg(feature = "vulkan")]
            (Self::Vulkan(dev), BackendInstance::Vulkan(inst)) => {
                dev.create_swapchain(inst, surface_id, desc)
            }
            #[cfg(feature = "dx12")]
            (Self::Dx12(dev), BackendInstance::Dx12(inst)) => {
                dev.create_swapchain(inst, surface_id, desc)
            }
            #[cfg(feature = "metal")]
            (Self::Metal(dev), BackendInstance::Metal(inst)) => {
                dev.create_swapchain(inst, surface_id, desc)
            }
            _ => Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: "mismatched backend between Instance and Device".to_string(),
            }),
        }
    }

    pub fn reconfigure_swapchain(
        &mut self,
        instance: &BackendInstance,
        swapchain_id: SwapchainId,
        desc: &SwapchainDesc,
    ) -> RhiResult<()> {
        match (self, instance) {
            #[cfg(feature = "vulkan")]
            (Self::Vulkan(dev), BackendInstance::Vulkan(inst)) => {
                dev.reconfigure_swapchain(inst, swapchain_id, desc)
            }
            #[cfg(feature = "dx12")]
            (Self::Dx12(dev), BackendInstance::Dx12(inst)) => {
                dev.reconfigure_swapchain(inst, swapchain_id, desc)
            }
            #[cfg(feature = "metal")]
            (Self::Metal(dev), BackendInstance::Metal(inst)) => {
                dev.reconfigure_swapchain(inst, swapchain_id, desc)
            }
            _ => Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: "mismatched backend between Instance and Device".to_string(),
            }),
        }
    }

    pub fn destroy_swapchain(&mut self, swapchain_id: SwapchainId) -> RhiResult<()> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.destroy_swapchain(swapchain_id),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.destroy_swapchain(swapchain_id),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.destroy_swapchain(swapchain_id),
        }
    }

    pub fn acquire_next_swapchain_image(
        &mut self,
        swapchain_id: SwapchainId,
    ) -> RhiResult<AcquireOutcome> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.acquire_next_swapchain_image(swapchain_id),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.acquire_next_swapchain_image(swapchain_id),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.acquire_next_swapchain_image(swapchain_id),
        }
    }

    pub fn present_swapchain(&mut self, swapchain_id: SwapchainId) -> RhiResult<PresentOutcome> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.present_swapchain(swapchain_id),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.present_swapchain(swapchain_id),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.present_swapchain(swapchain_id),
        }
    }

    pub fn submit_with_external_sync(
        &mut self,
        command_buffers: &[CommandBuffer],
        signal_fence: Option<(FenceId, u64)>,
        external_wait: Option<(FenceId, u64)>,
        external_signal: Option<(FenceId, u64)>,
    ) -> RhiResult<u64> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.submit_with_external_sync(
                command_buffers,
                signal_fence,
                external_wait,
                external_signal,
            ),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.submit_with_external_sync(
                command_buffers,
                signal_fence,
                external_wait,
                external_signal,
            ),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.submit_with_external_sync(
                command_buffers,
                signal_fence,
                external_wait,
                external_signal,
            ),
        }
    }

    pub fn wait_idle(&self) -> RhiResult<()> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(dev) => dev.wait_idle(),
            #[cfg(feature = "dx12")]
            Self::Dx12(dev) => dev.wait_idle(),
            #[cfg(feature = "metal")]
            Self::Metal(dev) => dev.wait_idle(),
        }
    }
}
