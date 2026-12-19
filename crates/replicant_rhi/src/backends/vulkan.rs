use std::ffi::{CStr, CString};

use ash::vk;

use crate::command::CommandBuffer;
use crate::error::{RhiError, RhiResult};
use crate::handles::{
    BufferId, BufferTag, FenceId, FenceTag, HandlePool, ShaderModuleId, ShaderModuleTag, TextureId,
    TextureTag,
};
use crate::shader::SlangShaderPackage;
use crate::types::{
    AdapterInfo, AdapterType, ApiVersion, Backend, BufferDesc, DeviceDesc, InstanceDesc,
    QueueCapabilities, TextureDesc,
};

struct PhysicalAdapterEntry {
    handle: vk::PhysicalDevice,
    info: AdapterInfo,
    primary_queue_family: u32,
}

pub struct VulkanInstance {
    _entry: ash::Entry,
    instance: ash::Instance,
}

impl VulkanInstance {
    pub fn new(desc: &InstanceDesc) -> RhiResult<Self> {
        // SAFETY: Dynamically loads the platform Vulkan loader (`vulkan-1.dll`, `libvulkan.so.1`, etc.).
        let entry = unsafe {
            ash::Entry::load().map_err(|err| RhiError::LoaderError {
                backend: Backend::Vulkan,
                message: err.to_string(),
            })?
        };

        let app_name =
            CString::new(desc.application_name.as_str()).unwrap_or_else(|_| c"replicant".into());

        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name.as_c_str())
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"replicant")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_3);

        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);

        // SAFETY: `create_info` and `app_info` remain alive for the duration of `create_instance`.
        let instance = unsafe {
            entry
                .create_instance(&create_info, None)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateInstance failed: {err}"),
                })?
        };

        Ok(Self {
            _entry: entry,
            instance,
        })
    }

    fn query_physical_adapters(&self) -> RhiResult<Vec<PhysicalAdapterEntry>> {
        // SAFETY: `self.instance` is a valid `VkInstance`.
        let physical_devices = unsafe {
            self.instance
                .enumerate_physical_devices()
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkEnumeratePhysicalDevices failed: {err}"),
                })?
        };

        let mut adapters = Vec::with_capacity(physical_devices.len());
        for (adapter_index, device) in physical_devices.into_iter().enumerate() {
            // SAFETY: `device` is a valid physical device handle from `self.instance`.
            let props = unsafe { self.instance.get_physical_device_properties(device) };
            let queue_families =
                unsafe { self.instance.get_physical_device_queue_family_properties(device) };

            let mut capabilities = QueueCapabilities::default();
            let mut primary_queue_family = None;

            for (qf_idx, qf) in queue_families.iter().enumerate() {
                let has_graphics = qf.queue_flags.contains(vk::QueueFlags::GRAPHICS);
                let has_compute = qf.queue_flags.contains(vk::QueueFlags::COMPUTE);
                let has_transfer = qf.queue_flags.contains(vk::QueueFlags::TRANSFER)
                    || has_graphics
                    || has_compute;

                capabilities.graphics |= has_graphics;
                capabilities.compute |= has_compute;
                capabilities.transfer |= has_transfer;

                if primary_queue_family.is_none() && (has_graphics || has_compute) {
                    primary_queue_family = Some(qf_idx as u32);
                }
            }

            // SAFETY: Vulkan guarantees `device_name` is a null-terminated UTF-8/ASCII C string.
            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();

            let adapter_type = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => AdapterType::DiscreteGpu,
                vk::PhysicalDeviceType::INTEGRATED_GPU => AdapterType::IntegratedGpu,
                vk::PhysicalDeviceType::VIRTUAL_GPU => AdapterType::VirtualGpu,
                vk::PhysicalDeviceType::CPU => AdapterType::Cpu,
                _ => AdapterType::Other,
            };

            let api_version = ApiVersion::new(
                vk::api_version_major(props.api_version),
                vk::api_version_minor(props.api_version),
                vk::api_version_patch(props.api_version),
            );

            adapters.push(PhysicalAdapterEntry {
                handle: device,
                info: AdapterInfo {
                    adapter_index,
                    name,
                    vendor_id: props.vendor_id,
                    device_id: props.device_id,
                    adapter_type,
                    backend: Backend::Vulkan,
                    api_version,
                    queue_capabilities: capabilities,
                },
                primary_queue_family: primary_queue_family.unwrap_or(0),
            });
        }

        Ok(adapters)
    }

    pub fn enumerate_adapters(&self) -> RhiResult<Vec<AdapterInfo>> {
        Ok(self
            .query_physical_adapters()?
            .into_iter()
            .map(|entry| entry.info)
            .collect())
    }

    pub fn create_device(&self, desc: &DeviceDesc) -> RhiResult<VulkanDevice> {
        let mut adapters = self.query_physical_adapters()?;
        if desc.adapter_index >= adapters.len() {
            return Err(RhiError::NoSuitableAdapter {
                detail: format!(
                    "requested Vulkan adapter index {} out of {} enumerated adapter(s)",
                    desc.adapter_index,
                    adapters.len()
                ),
            });
        }

        let chosen = adapters.swap_remove(desc.adapter_index);
        let queue_priorities = [1.0_f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(chosen.primary_queue_family)
            .queue_priorities(&queue_priorities);

        let queue_infos = [queue_info];
        let device_create_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_infos);

        // SAFETY: `chosen.handle` and `device_create_info` are valid for `create_device`.
        let device = unsafe {
            self.instance
                .create_device(chosen.handle, &device_create_info, None)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateDevice failed: {err}"),
                })?
        };

        // SAFETY: Queue family index and queue index 0 were requested in `device_create_info`.
        let queue = unsafe { device.get_device_queue(chosen.primary_queue_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(chosen.primary_queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);

        // SAFETY: `device` is valid and `pool_info` references a valid queue family.
        let command_pool = match unsafe { device.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(err) => {
                unsafe { device.destroy_device(None) };
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateCommandPool failed: {err}"),
                });
            }
        };

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);

        // SAFETY: `command_pool` is valid on `device`.
        let cmd_buffer = match unsafe { device.allocate_command_buffers(&alloc_info) } {
            Ok(mut bufs) => bufs.remove(0),
            Err(err) => {
                unsafe {
                    device.destroy_command_pool(command_pool, None);
                    device.destroy_device(None);
                }
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkAllocateCommandBuffers failed: {err}"),
                });
            }
        };

        Ok(VulkanDevice {
            adapter_info: chosen.info,
            device,
            queue,
            command_pool,
            primary_cmd_buffer: cmd_buffer,
            buffers: HandlePool::new(),
            textures: HandlePool::new(),
            shaders: HandlePool::new(),
            fences: HandlePool::new(),
            submission_serial: 0,
        })
    }
}

impl Drop for VulkanInstance {
    fn drop(&mut self) {
        // SAFETY: Logical devices must be dropped before `VulkanInstance`; `self.instance` is owned here.
        unsafe { self.instance.destroy_instance(None) };
    }
}

pub struct VulkanDevice {
    adapter_info: AdapterInfo,
    device: ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    primary_cmd_buffer: vk::CommandBuffer,
    buffers: HandlePool<BufferTag, BufferDesc>,
    textures: HandlePool<TextureTag, TextureDesc>,
    shaders: HandlePool<ShaderModuleTag, vk::ShaderModule>,
    fences: HandlePool<FenceTag, u64>,
    submission_serial: u64,
}

impl VulkanDevice {
    pub fn adapter_info(&self) -> &AdapterInfo {
        &self.adapter_info
    }

    pub fn create_buffer(&mut self, desc: BufferDesc) -> RhiResult<BufferId> {
        Ok(self.buffers.insert(desc))
    }

    pub fn destroy_buffer(&mut self, id: BufferId) -> RhiResult<()> {
        self.buffers
            .remove(id)
            .map(|_| ())
            .ok_or(RhiError::InvalidHandle {
                resource_kind: "buffer",
            })
    }

    pub fn create_texture(&mut self, desc: TextureDesc) -> RhiResult<TextureId> {
        Ok(self.textures.insert(desc))
    }

    pub fn destroy_texture(&mut self, id: TextureId) -> RhiResult<()> {
        self.textures
            .remove(id)
            .map(|_| ())
            .ok_or(RhiError::InvalidHandle {
                resource_kind: "texture",
            })
    }

    pub fn create_shader_module(&mut self, pkg: &SlangShaderPackage) -> RhiResult<ShaderModuleId> {
        let spirv_bytes = pkg.bytecode_for(Backend::Vulkan)?;
        if spirv_bytes.is_empty() || !spirv_bytes.len().is_multiple_of(4) {
            return Err(RhiError::InvalidShaderBytecode {
                backend: Backend::Vulkan,
                message: format!(
                    "SPIR-V byte length ({}) must be non-empty and divisible by 4",
                    spirv_bytes.len()
                ),
            });
        }

        let words: Vec<u32> = spirv_bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        let create_info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: `words` is a properly aligned 32-bit SPIR-V buffer alive for `create_shader_module`.
        let module = unsafe {
            self.device
                .create_shader_module(&create_info, None)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateShaderModule failed: {err}"),
                })?
        };

        Ok(self.shaders.insert(module))
    }

    pub fn destroy_shader_module(&mut self, id: ShaderModuleId) -> RhiResult<()> {
        let module = self.shaders.remove(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "shader_module",
        })?;
        // SAFETY: `module` was created on `self.device` and removed from the active handle pool.
        unsafe { self.device.destroy_shader_module(module, None) };
        Ok(())
    }

    pub fn create_timeline_fence(&mut self, initial_value: u64) -> RhiResult<FenceId> {
        Ok(self.fences.insert(initial_value))
    }

    pub fn fence_value(&self, fence: FenceId) -> RhiResult<u64> {
        self.fences
            .get(fence)
            .copied()
            .ok_or(RhiError::InvalidHandle {
                resource_kind: "fence",
            })
    }

    pub fn submit(
        &mut self,
        _command_buffers: &[CommandBuffer],
        signal_fence: Option<(FenceId, u64)>,
    ) -> RhiResult<u64> {
        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: `self.device` is valid.
        let vk_fence = unsafe {
            self.device
                .create_fence(&fence_info, None)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateFence failed: {err}"),
                })?
        };

        let result = (|| -> RhiResult<()> {
            unsafe {
                self.device
                    .reset_command_buffer(
                        self.primary_cmd_buffer,
                        vk::CommandBufferResetFlags::empty(),
                    )
                    .map_err(|err| RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!("vkResetCommandBuffer failed: {err}"),
                    })?;

                let begin_info = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                self.device
                    .begin_command_buffer(self.primary_cmd_buffer, &begin_info)
                    .map_err(|err| RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!("vkBeginCommandBuffer failed: {err}"),
                    })?;

                self.device
                    .end_command_buffer(self.primary_cmd_buffer)
                    .map_err(|err| RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!("vkEndCommandBuffer failed: {err}"),
                    })?;

                let cmd_bufs = [self.primary_cmd_buffer];
                let submit_info = vk::SubmitInfo::default().command_buffers(&cmd_bufs);
                self.device
                    .queue_submit(self.queue, &[submit_info], vk_fence)
                    .map_err(|err| RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!("vkQueueSubmit failed: {err}"),
                    })?;

                self.device
                    .wait_for_fences(&[vk_fence], true, u64::MAX)
                    .map_err(|err| RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!("vkWaitForFences failed: {err}"),
                    })?;
            }
            Ok(())
        })();

        // SAFETY: `vk_fence` has either completed waiting or submission failed before/after use.
        unsafe { self.device.destroy_fence(vk_fence, None) };
        result?;

        self.submission_serial += 1;
        if let Some((fence_id, value)) = signal_fence {
            let slot = self
                .fences
                .get_mut(fence_id)
                .ok_or(RhiError::InvalidHandle {
                    resource_kind: "fence",
                })?;
            *slot = value;
        }
        Ok(self.submission_serial)
    }

    pub fn wait_idle(&self) -> RhiResult<()> {
        // SAFETY: `self.device` is a valid logical Vulkan device.
        unsafe {
            self.device
                .device_wait_idle()
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkDeviceWaitIdle failed: {err}"),
                })
        }
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for shader in self.shaders.drain_values() {
                self.device.destroy_shader_module(shader, None);
            }
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
        }
    }
}
