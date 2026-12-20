use std::ffi::{CStr, CString, c_char};

use ash::vk;
use raw_window_handle::RawDisplayHandle;
#[cfg(target_os = "windows")]
use raw_window_handle::RawWindowHandle;

use crate::command::{CommandBuffer, RecordedCommand};
use crate::error::{RhiError, RhiResult};
use crate::handles::{
    BufferId, BufferTag, FenceId, FenceTag, HandlePool, ShaderModuleId, ShaderModuleTag, SurfaceId,
    SurfaceTag, SwapchainId, SwapchainTag, TextureId, TextureTag,
};
use crate::shader::SlangShaderPackage;
use crate::surface::{
    AcquireOutcome, AcquiredSwapchainImage, PresentMode, PresentOutcome, RawSurfaceDesc,
    SwapchainDesc,
};
use crate::types::{
    AdapterInfo, AdapterType, ApiVersion, Backend, BufferDesc, BufferUsage, DeviceDesc,
    InstanceDesc, LoadOp, MemoryLocation, QueueCapabilities, ResourceState, StoreOp, TextureDesc,
    TextureFormat,
};

struct PhysicalAdapterEntry {
    handle: vk::PhysicalDevice,
    info: AdapterInfo,
    primary_queue_family: u32,
}

pub struct VulkanInstance {
    entry: ash::Entry,
    instance: ash::Instance,
    surface_loader: Option<ash::khr::surface::Instance>,
    surfaces: HandlePool<SurfaceTag, vk::SurfaceKHR>,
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

        let ext_names = match desc.surface_display {
            Some(display) => required_surface_extensions(display)?,
            None => Vec::new(),
        };

        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&ext_names);

        // SAFETY: `create_info`, `app_info`, and `ext_names` remain valid for `create_instance`.
        let instance = unsafe {
            entry
                .create_instance(&create_info, None)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateInstance failed: {err}"),
                })?
        };

        let surface_loader = desc
            .surface_display
            .map(|_| ash::khr::surface::Instance::new(&entry, &instance));

        Ok(Self {
            entry,
            instance,
            surface_loader,
            surfaces: HandlePool::new(),
        })
    }

    pub fn create_surface(&mut self, raw: RawSurfaceDesc) -> RhiResult<SurfaceId> {
        if self.surface_loader.is_none() {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: "InstanceDesc::surface_display was None at VkInstance creation time"
                    .to_string(),
            });
        }

        let surface = create_platform_vk_surface(&self.entry, &self.instance, raw)?;
        Ok(self.surfaces.insert(surface))
    }

    pub fn destroy_surface(&mut self, id: SurfaceId) -> RhiResult<()> {
        let surface = self.surfaces.remove(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "surface",
        })?;
        if let Some(loader) = &self.surface_loader {
            // SAFETY: `surface` was created on `self.instance` and is no longer referenced by swapchains.
            unsafe { loader.destroy_surface(surface, None) };
        }
        Ok(())
    }

    pub(crate) fn vk_surface(&self, id: SurfaceId) -> RhiResult<vk::SurfaceKHR> {
        self.surfaces
            .get(id)
            .copied()
            .ok_or(RhiError::InvalidHandle {
                resource_kind: "surface",
            })
    }

    pub(crate) fn surface_loader(&self) -> RhiResult<&ash::khr::surface::Instance> {
        self.surface_loader
            .as_ref()
            .ok_or_else(|| RhiError::ApiError {
                backend: Backend::Vulkan,
                message: "VK_KHR_surface extension was not enabled on this Instance".to_string(),
            })
    }

    fn query_physical_adapters(
        &self,
        compatible_surface: Option<vk::SurfaceKHR>,
    ) -> RhiResult<Vec<PhysicalAdapterEntry>> {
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
            let mut present_graphics_family = None;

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

                if has_graphics
                    && present_graphics_family.is_none()
                    && let (Some(surface), Some(loader)) =
                        (compatible_surface, &self.surface_loader)
                {
                    let supports_present = unsafe {
                        loader
                            .get_physical_device_surface_support(device, qf_idx as u32, surface)
                            .unwrap_or(false)
                    };
                    if supports_present {
                        present_graphics_family = Some(qf_idx as u32);
                    }
                }
            }

            if compatible_surface.is_some() && present_graphics_family.is_none() {
                continue;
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
                primary_queue_family: present_graphics_family
                    .or(primary_queue_family)
                    .unwrap_or(0),
            });
        }

        Ok(adapters)
    }

    pub fn enumerate_adapters(&self) -> RhiResult<Vec<AdapterInfo>> {
        Ok(self
            .query_physical_adapters(None)?
            .into_iter()
            .map(|entry| entry.info)
            .collect())
    }

    pub fn create_device(&self, desc: &DeviceDesc) -> RhiResult<VulkanDevice> {
        let vk_surface = match desc.compatible_surface {
            Some(id) => Some(self.vk_surface(id)?),
            None => None,
        };

        let adapters = self.query_physical_adapters(vk_surface)?;
        let chosen = adapters
            .into_iter()
            .find(|a| a.info.adapter_index == desc.adapter_index)
            .ok_or_else(|| RhiError::NoSuitableAdapter {
                detail: format!(
                    "Vulkan adapter index {} is unavailable or incompatible with requested surface",
                    desc.adapter_index
                ),
            })?;

        let queue_priorities = [1.0_f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(chosen.primary_queue_family)
            .queue_priorities(&queue_priorities);
        let queue_infos = [queue_info];

        let mut device_extensions: Vec<*const c_char> = Vec::new();
        if vk_surface.is_some() {
            device_extensions.push(ash::khr::swapchain::NAME.as_ptr());
        }

        let mut supports_dynamic_rendering = false;
        let mut enabled_vk13 = vk::PhysicalDeviceVulkan13Features::default();
        if chosen.info.api_version >= ApiVersion::new(1, 3, 0) {
            let mut queried_vk13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut queried_vk13);
            unsafe {
                self.instance
                    .get_physical_device_features2(chosen.handle, &mut features2);
            }
            if queried_vk13.dynamic_rendering == vk::TRUE {
                supports_dynamic_rendering = true;
                enabled_vk13 = enabled_vk13.dynamic_rendering(true);
            }
        }

        let mut device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&device_extensions);
        if supports_dynamic_rendering {
            device_create_info = device_create_info.push_next(&mut enabled_vk13);
        }

        // SAFETY: `chosen.handle` and `device_create_info` remain valid for `create_device`.
        let device = unsafe {
            self.instance
                .create_device(chosen.handle, &device_create_info, None)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateDevice failed: {err}"),
                })?
        };

        let swapchain_loader = vk_surface
            .map(|_| ash::khr::swapchain::Device::new(&self.instance, &device));

        // SAFETY: Queue family index and queue 0 were requested in `device_create_info`.
        let queue = unsafe { device.get_device_queue(chosen.primary_queue_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(chosen.primary_queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);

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

        // SAFETY: `chosen.handle` is a valid physical device handle from `self.instance`.
        let memory_properties = unsafe {
            self.instance
                .get_physical_device_memory_properties(chosen.handle)
        };

        Ok(VulkanDevice {
            physical_device: chosen.handle,
            memory_properties,
            adapter_info: chosen.info,
            supports_dynamic_rendering,
            device,
            swapchain_loader,
            queue,
            command_pool,
            primary_cmd_buffer: cmd_buffer,
            buffers: HandlePool::new(),
            textures: HandlePool::new(),
            shaders: HandlePool::new(),
            fences: HandlePool::new(),
            swapchains: HandlePool::new(),
            active_acquire: None,
            pending_present: None,
            submission_serial: 0,
        })
    }
}

impl Drop for VulkanInstance {
    fn drop(&mut self) {
        if let Some(loader) = &self.surface_loader {
            for surface in self.surfaces.drain_values() {
                unsafe { loader.destroy_surface(surface, None) };
            }
        }
        // SAFETY: Logical devices must drop before `VulkanInstance`; `self.instance` is owned here.
        unsafe { self.instance.destroy_instance(None) };
    }
}

fn required_surface_extensions(display: RawDisplayHandle) -> RhiResult<Vec<*const c_char>> {
    match display {
        RawDisplayHandle::Windows(_) => Ok(vec![
            ash::khr::surface::NAME.as_ptr(),
            ash::khr::win32_surface::NAME.as_ptr(),
        ]),
        RawDisplayHandle::AppKit(_) | RawDisplayHandle::UiKit(_) => Ok(vec![
            ash::khr::surface::NAME.as_ptr(),
            ash::ext::metal_surface::NAME.as_ptr(),
        ]),
        RawDisplayHandle::Wayland(_) => Ok(vec![
            ash::khr::surface::NAME.as_ptr(),
            ash::khr::wayland_surface::NAME.as_ptr(),
        ]),
        RawDisplayHandle::Xlib(_) => Ok(vec![
            ash::khr::surface::NAME.as_ptr(),
            ash::khr::xlib_surface::NAME.as_ptr(),
        ]),
        RawDisplayHandle::Xcb(_) => Ok(vec![
            ash::khr::surface::NAME.as_ptr(),
            ash::khr::xcb_surface::NAME.as_ptr(),
        ]),
        other => Err(RhiError::ApiError {
            backend: Backend::Vulkan,
            message: format!("unsupported RawDisplayHandle variant for Vulkan surface: {other:?}"),
        }),
    }
}

fn create_platform_vk_surface(
    entry: &ash::Entry,
    instance: &ash::Instance,
    raw: RawSurfaceDesc,
) -> RhiResult<vk::SurfaceKHR> {
    #[cfg(target_os = "windows")]
    {
        if let (RawDisplayHandle::Windows(_), RawWindowHandle::Win32(win32)) =
            (raw.display, raw.window)
        {
            let win32_loader = ash::khr::win32_surface::Instance::new(entry, instance);
            let hinstance = win32.hinstance.map(|h| h.get()).unwrap_or(0);
            let create_info = vk::Win32SurfaceCreateInfoKHR::default()
                .hinstance(hinstance)
                .hwnd(win32.hwnd.get());
            return unsafe {
                win32_loader
                    .create_win32_surface(&create_info, None)
                    .map_err(|err| RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!("vkCreateWin32SurfaceKHR failed: {err}"),
                    })
            };
        }
    }

    let _ = (entry, instance);
    Err(RhiError::ApiError {
        backend: Backend::Vulkan,
        message: format!(
            "unsupported platform window handle pair on {}: ({:?}, {:?})",
            std::env::consts::OS,
            raw.display,
            raw.window
        ),
    })
}

struct VulkanBuffer {
    desc: BufferDesc,
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped_ptr: Option<*mut u8>,
}

enum VulkanTexture {
    DescriptorOnly {
        _desc: TextureDesc,
    },
    SwapchainImage {
        image: vk::Image,
        view: vk::ImageView,
        extent: vk::Extent2D,
    },
}

struct VulkanSwapchain {
    surface_id: SurfaceId,
    vk_surface: vk::SurfaceKHR,
    handle: vk::SwapchainKHR,
    extent: vk::Extent2D,
    rhi_format: TextureFormat,
    image_views: Vec<vk::ImageView>,
    texture_ids: Vec<TextureId>,
    acquire_semaphores: Vec<vk::Semaphore>,
    acquire_ring_cursor: usize,
    render_finished_semaphores: Vec<vk::Semaphore>,
    minimized_zero_area: bool,
}

#[derive(Clone, Copy)]
struct ActiveSwapchainFrame {
    swapchain_id: SwapchainId,
    image_index: u32,
    wait_semaphore: vk::Semaphore,
    signal_semaphore: vk::Semaphore,
    suboptimal: bool,
}

pub struct VulkanDevice {
    physical_device: vk::PhysicalDevice,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    adapter_info: AdapterInfo,
    supports_dynamic_rendering: bool,
    device: ash::Device,
    swapchain_loader: Option<ash::khr::swapchain::Device>,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    primary_cmd_buffer: vk::CommandBuffer,
    buffers: HandlePool<BufferTag, VulkanBuffer>,
    textures: HandlePool<TextureTag, VulkanTexture>,
    shaders: HandlePool<ShaderModuleTag, vk::ShaderModule>,
    fences: HandlePool<FenceTag, u64>,
    swapchains: HandlePool<SwapchainTag, VulkanSwapchain>,
    active_acquire: Option<ActiveSwapchainFrame>,
    pending_present: Option<ActiveSwapchainFrame>,
    submission_serial: u64,
}

impl VulkanDevice {
    pub fn adapter_info(&self) -> &AdapterInfo {
        &self.adapter_info
    }

    fn find_memory_type(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> RhiResult<u32> {
        find_memory_type_in(&self.memory_properties, type_bits, required, preferred)
    }

    pub fn create_buffer(&mut self, desc: BufferDesc) -> RhiResult<BufferId> {
        if desc.size_bytes == 0 {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: "BufferDesc::size_bytes must be greater than 0".to_string(),
            });
        }

        let vk_usage = map_buffer_usage(desc.usage);
        if vk_usage.is_empty() {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: "BufferDesc::usage must specify at least one BufferUsage flag".to_string(),
            });
        }

        let create_info = vk::BufferCreateInfo::default()
            .size(desc.size_bytes)
            .usage(vk_usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        // SAFETY: `self.device` is valid and `create_info` lives for the call.
        let handle = unsafe {
            self.device
                .create_buffer(&create_info, None)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateBuffer failed: {err}"),
                })?
        };

        // SAFETY: `handle` was just created on `self.device`.
        let mem_reqs = unsafe { self.device.get_buffer_memory_requirements(handle) };
        let (required_props, preferred_props) = memory_property_flags(desc.memory);

        let memory_type_index = match self.find_memory_type(
            mem_reqs.memory_type_bits,
            required_props,
            preferred_props,
        ) {
            Ok(index) => index,
            Err(err) => {
                unsafe { self.device.destroy_buffer(handle, None) };
                return Err(err);
            }
        };

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs.size)
            .memory_type_index(memory_type_index);

        // SAFETY: `alloc_info` uses a valid memory type index and size from `mem_reqs`.
        let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
            Ok(mem) => mem,
            Err(err) => {
                unsafe { self.device.destroy_buffer(handle, None) };
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkAllocateMemory failed for buffer: {err}"),
                });
            }
        };

        if let Err(err) = unsafe { self.device.bind_buffer_memory(handle, memory, 0) } {
            unsafe {
                self.device.destroy_buffer(handle, None);
                self.device.free_memory(memory, None);
            }
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: format!("vkBindBufferMemory failed: {err}"),
            });
        }

        let mapped_ptr = match desc.memory {
            MemoryLocation::GpuOnly => None,
            MemoryLocation::CpuToGpu | MemoryLocation::GpuToCpu => {
                // SAFETY: `memory` was allocated with HOST_VISIBLE | HOST_COHERENT and is not yet mapped.
                let ptr = match unsafe {
                    self.device
                        .map_memory(memory, 0, desc.size_bytes, vk::MemoryMapFlags::empty())
                } {
                    Ok(ptr) => ptr,
                    Err(err) => {
                        unsafe {
                            self.device.destroy_buffer(handle, None);
                            self.device.free_memory(memory, None);
                        }
                        return Err(RhiError::ApiError {
                            backend: Backend::Vulkan,
                            message: format!("vkMapMemory failed for buffer: {err}"),
                        });
                    }
                };
                Some(ptr.cast::<u8>())
            }
        };

        Ok(self.buffers.insert(VulkanBuffer {
            desc,
            handle,
            memory,
            mapped_ptr,
        }))
    }

    pub fn write_buffer(&mut self, id: BufferId, offset: u64, data: &[u8]) -> RhiResult<()> {
        let buf = self.buffers.get(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "buffer",
        })?;

        let mapped_ptr = buf.mapped_ptr.ok_or_else(|| RhiError::ApiError {
            backend: Backend::Vulkan,
            message: format!(
                "buffer {id:?} has MemoryLocation::{:?} and is not host-visible; upload via a CpuToGpu staging buffer and TransferEncoder::copy_buffer",
                buf.desc.memory
            ),
        })?;

        let write_len = data.len() as u64;
        let end = offset.checked_add(write_len).ok_or_else(|| RhiError::ApiError {
            backend: Backend::Vulkan,
            message: format!("write_buffer offset ({offset}) + len ({write_len}) overflows u64"),
        })?;

        if end > buf.desc.size_bytes {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: format!(
                    "write_buffer range [{offset}..{end}) exceeds buffer size ({} bytes)",
                    buf.desc.size_bytes
                ),
            });
        }

        if !data.is_empty() {
            // SAFETY: `mapped_ptr` is persistently mapped for `buf.desc.size_bytes` bytes of
            // HOST_VISIBLE | HOST_COHERENT memory, `offset + data.len() <= buf.desc.size_bytes`,
            // and `&mut self` guarantees exclusive CPU access during the copy.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    mapped_ptr.add(offset as usize),
                    data.len(),
                );
            }
        }

        Ok(())
    }

    pub fn destroy_buffer(&mut self, id: BufferId) -> RhiResult<()> {
        let buffer = self.buffers.remove(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "buffer",
        })?;
        self.teardown_buffer(buffer);
        Ok(())
    }

    fn teardown_buffer(&self, buffer: VulkanBuffer) {
        // SAFETY: Buffer is no longer referenced by caller handles; memory was allocated on `self.device`.
        unsafe {
            if buffer.mapped_ptr.is_some() {
                self.device.unmap_memory(buffer.memory);
            }
            self.device.destroy_buffer(buffer.handle, None);
            self.device.free_memory(buffer.memory, None);
        }
    }

    pub fn create_texture(&mut self, desc: TextureDesc) -> RhiResult<TextureId> {
        Ok(self.textures.insert(VulkanTexture::DescriptorOnly { _desc: desc }))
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

    pub fn create_swapchain(
        &mut self,
        instance: &VulkanInstance,
        surface_id: SurfaceId,
        desc: &SwapchainDesc,
    ) -> RhiResult<SwapchainId> {
        let vk_surface = instance.vk_surface(surface_id)?;
        let state = self.build_vk_swapchain(
            instance,
            surface_id,
            vk_surface,
            desc,
            vk::SwapchainKHR::null(),
        )?;
        Ok(self.swapchains.insert(state))
    }

    pub fn reconfigure_swapchain(
        &mut self,
        instance: &VulkanInstance,
        swapchain_id: SwapchainId,
        desc: &SwapchainDesc,
    ) -> RhiResult<()> {
        self.wait_idle()?;

        let (surface_id, vk_surface, old_handle) = {
            let existing =
                self.swapchains
                    .get_mut(swapchain_id)
                    .ok_or(RhiError::InvalidHandle {
                        resource_kind: "swapchain",
                    })?;
            (existing.surface_id, existing.vk_surface, existing.handle)
        };

        let new_state =
            self.build_vk_swapchain(instance, surface_id, vk_surface, desc, old_handle)?;

        let old_state = std::mem::replace(
            self.swapchains
                .get_mut(swapchain_id)
                .expect("validated swapchain slot"),
            new_state,
        );
        self.teardown_swapchain_resources(old_state);
        Ok(())
    }

    pub fn destroy_swapchain(&mut self, swapchain_id: SwapchainId) -> RhiResult<()> {
        self.wait_idle()?;
        let state = self
            .swapchains
            .remove(swapchain_id)
            .ok_or(RhiError::InvalidHandle {
                resource_kind: "swapchain",
            })?;
        self.teardown_swapchain_resources(state);
        Ok(())
    }

    fn build_vk_swapchain(
        &mut self,
        instance: &VulkanInstance,
        surface_id: SurfaceId,
        vk_surface: vk::SurfaceKHR,
        desc: &SwapchainDesc,
        old_swapchain: vk::SwapchainKHR,
    ) -> RhiResult<VulkanSwapchain> {
        let surface_loader = instance.surface_loader()?;
        let swapchain_loader = self
            .swapchain_loader
            .as_ref()
            .ok_or_else(|| RhiError::ApiError {
                backend: Backend::Vulkan,
                message: "VK_KHR_swapchain was not enabled on this VulkanDevice".to_string(),
            })?
            .clone();

        let caps = unsafe {
            surface_loader
                .get_physical_device_surface_capabilities(self.physical_device, vk_surface)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed: {err}"),
                })?
        };

        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: desc
                    .width
                    .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: desc
                    .height
                    .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };

        // Minimized Win32 windows report 0x0 client extent; Vulkan forbids 0x0 swapchain creation.
        if extent.width == 0 || extent.height == 0 || desc.width == 0 || desc.height == 0 {
            return Ok(VulkanSwapchain {
                surface_id,
                vk_surface,
                handle: vk::SwapchainKHR::null(),
                extent: vk::Extent2D {
                    width: 0,
                    height: 0,
                },
                rhi_format: desc.preferred_format,
                image_views: Vec::new(),
                texture_ids: Vec::new(),
                acquire_semaphores: Vec::new(),
                acquire_ring_cursor: 0,
                render_finished_semaphores: Vec::new(),
                minimized_zero_area: true,
            });
        }

        let formats = unsafe {
            surface_loader
                .get_physical_device_surface_formats(self.physical_device, vk_surface)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkGetPhysicalDeviceSurfaceFormatsKHR failed: {err}"),
                })?
        };
        let (surface_format, rhi_format) = choose_surface_format(&formats, desc.preferred_format);

        let present_modes = unsafe {
            surface_loader
                .get_physical_device_surface_present_modes(self.physical_device, vk_surface)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkGetPhysicalDeviceSurfacePresentModesKHR failed: {err}"),
                })?
        };
        let vk_present_mode = choose_present_mode(&present_modes, desc.present_mode);

        let mut image_count = desc.desired_image_count.max(caps.min_image_count);
        if caps.max_image_count > 0 {
            image_count = image_count.min(caps.max_image_count);
        }

        let pre_transform = if caps
            .supported_transforms
            .contains(vk::SurfaceTransformFlagsKHR::IDENTITY)
        {
            vk::SurfaceTransformFlagsKHR::IDENTITY
        } else {
            caps.current_transform
        };

        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(vk_surface)
            .min_image_count(image_count)
            .image_format(surface_format.format)
            .image_color_space(surface_format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(pre_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(vk_present_mode)
            .clipped(true)
            .old_swapchain(old_swapchain);

        let handle = unsafe {
            swapchain_loader
                .create_swapchain(&create_info, None)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateSwapchainKHR failed: {err}"),
                })?
        };

        let images = unsafe {
            swapchain_loader
                .get_swapchain_images(handle)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkGetSwapchainImagesKHR failed: {err}"),
                })?
        };

        let mut image_views = Vec::with_capacity(images.len());
        let mut texture_ids = Vec::with_capacity(images.len());

        for &image in &images {
            let view_info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(surface_format.format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });

            let view = unsafe {
                self.device
                    .create_image_view(&view_info, None)
                    .map_err(|err| RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!("vkCreateImageView failed: {err}"),
                    })?
            };
            image_views.push(view);
            let tex_id = self.textures.insert(VulkanTexture::SwapchainImage {
                image,
                view,
                extent,
            });
            texture_ids.push(tex_id);
        }

        let sem_info = vk::SemaphoreCreateInfo::default();
        let acquire_sem_count = images.len() + 1;
        let mut acquire_semaphores = Vec::with_capacity(acquire_sem_count);
        for _ in 0..acquire_sem_count {
            let sem = unsafe {
                self.device
                    .create_semaphore(&sem_info, None)
                    .map_err(|err| RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!("vkCreateSemaphore failed: {err}"),
                    })?
            };
            acquire_semaphores.push(sem);
        }

        let mut render_finished_semaphores = Vec::with_capacity(images.len());
        for _ in 0..images.len() {
            let sem = unsafe {
                self.device
                    .create_semaphore(&sem_info, None)
                    .map_err(|err| RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!("vkCreateSemaphore failed: {err}"),
                    })?
            };
            render_finished_semaphores.push(sem);
        }

        Ok(VulkanSwapchain {
            surface_id,
            vk_surface,
            handle,
            extent,
            rhi_format,
            image_views,
            texture_ids,
            acquire_semaphores,
            acquire_ring_cursor: 0,
            render_finished_semaphores,
            minimized_zero_area: false,
        })
    }

    fn teardown_swapchain_resources(&mut self, state: VulkanSwapchain) {
        for tex_id in state.texture_ids {
            let _ = self.textures.remove(tex_id);
        }
        unsafe {
            for sem in state.acquire_semaphores {
                self.device.destroy_semaphore(sem, None);
            }
            for sem in state.render_finished_semaphores {
                self.device.destroy_semaphore(sem, None);
            }
            for view in state.image_views {
                self.device.destroy_image_view(view, None);
            }
            if state.handle != vk::SwapchainKHR::null()
                && let Some(loader) = &self.swapchain_loader
            {
                loader.destroy_swapchain(state.handle, None);
            }
        }
    }

    pub fn acquire_next_swapchain_image(
        &mut self,
        swapchain_id: SwapchainId,
    ) -> RhiResult<AcquireOutcome> {
        let loader = self
            .swapchain_loader
            .as_ref()
            .ok_or_else(|| RhiError::ApiError {
                backend: Backend::Vulkan,
                message: "VK_KHR_swapchain was not enabled".to_string(),
            })?;

        let swapchain =
            self.swapchains
                .get_mut(swapchain_id)
                .ok_or(RhiError::InvalidHandle {
                    resource_kind: "swapchain",
                })?;

        if swapchain.minimized_zero_area || swapchain.handle == vk::SwapchainKHR::null() {
            return Ok(AcquireOutcome::OutOfDate);
        }

        let sem_slot = swapchain.acquire_ring_cursor % swapchain.acquire_semaphores.len();
        let wait_semaphore = swapchain.acquire_semaphores[sem_slot];
        swapchain.acquire_ring_cursor = swapchain.acquire_ring_cursor.wrapping_add(1);

        let acquire_res = unsafe {
            loader.acquire_next_image(
                swapchain.handle,
                u64::MAX,
                wait_semaphore,
                vk::Fence::null(),
            )
        };

        match acquire_res {
            Ok((image_index, suboptimal)) => {
                let idx = image_index as usize;
                let texture = swapchain.texture_ids[idx];
                let signal_semaphore = swapchain.render_finished_semaphores[idx];
                let extent = swapchain.extent;
                let format = swapchain.rhi_format;

                self.active_acquire = Some(ActiveSwapchainFrame {
                    swapchain_id,
                    image_index,
                    wait_semaphore,
                    signal_semaphore,
                    suboptimal,
                });

                Ok(AcquireOutcome::Acquired(AcquiredSwapchainImage {
                    texture,
                    width: extent.width,
                    height: extent.height,
                    format,
                    suboptimal,
                }))
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(AcquireOutcome::OutOfDate),
            Err(err) => Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: format!("vkAcquireNextImageKHR failed: {err}"),
            }),
        }
    }

    pub fn submit(
        &mut self,
        command_buffers: &[CommandBuffer],
        signal_fence: Option<(FenceId, u64)>,
    ) -> RhiResult<u64> {
        let fence_info = vk::FenceCreateInfo::default();
        let vk_fence = unsafe {
            self.device
                .create_fence(&fence_info, None)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateFence failed: {err}"),
                })?
        };

        let active_frame = self.active_acquire.take();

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

                self.record_vk_commands(command_buffers);

                self.device
                    .end_command_buffer(self.primary_cmd_buffer)
                    .map_err(|err| RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!("vkEndCommandBuffer failed: {err}"),
                    })?;

                let cmd_bufs = [self.primary_cmd_buffer];
                let wait_sems;
                let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
                let signal_sems;

                let submit_info = if let Some(frame) = active_frame {
                    wait_sems = [frame.wait_semaphore];
                    signal_sems = [frame.signal_semaphore];
                    vk::SubmitInfo::default()
                        .command_buffers(&cmd_bufs)
                        .wait_semaphores(&wait_sems)
                        .wait_dst_stage_mask(&wait_stages)
                        .signal_semaphores(&signal_sems)
                } else {
                    vk::SubmitInfo::default().command_buffers(&cmd_bufs)
                };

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

        unsafe { self.device.destroy_fence(vk_fence, None) };
        result?;

        if active_frame.is_some() {
            self.pending_present = active_frame;
        }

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

    unsafe fn record_vk_commands(&self, command_buffers: &[CommandBuffer]) {
        let mut active_dynamic_rendering = false;

        for cb in command_buffers {
            for cmd in cb.recorded_commands() {
                match cmd {
                    RecordedCommand::PipelineBarriers(batch) => {
                        for tex_barrier in &batch.textures {
                            if let Some(VulkanTexture::SwapchainImage { image, .. }) =
                                self.textures.get(tex_barrier.texture)
                            {
                                let (old_layout, src_access, src_stage) =
                                    map_resource_state(tex_barrier.before);
                                let (new_layout, dst_access, dst_stage) =
                                    map_resource_state(tex_barrier.after);

                                let img_barrier = vk::ImageMemoryBarrier::default()
                                    .old_layout(old_layout)
                                    .new_layout(new_layout)
                                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                    .image(*image)
                                    .src_access_mask(src_access)
                                    .dst_access_mask(dst_access)
                                    .subresource_range(vk::ImageSubresourceRange {
                                        aspect_mask: vk::ImageAspectFlags::COLOR,
                                        base_mip_level: 0,
                                        level_count: 1,
                                        base_array_layer: 0,
                                        layer_count: 1,
                                    });

                                unsafe {
                                    self.device.cmd_pipeline_barrier(
                                        self.primary_cmd_buffer,
                                        src_stage,
                                        dst_stage,
                                        vk::DependencyFlags::empty(),
                                        &[],
                                        &[],
                                        &[img_barrier],
                                    );
                                }
                            }
                        }
                    }
                    RecordedCommand::BeginRenderPass(desc) => {
                        let mut vk_attachments = Vec::new();
                        let mut render_extent = vk::Extent2D {
                            width: 0,
                            height: 0,
                        };
                        let mut fallback_clears = Vec::new();

                        for color in &desc.color_attachments {
                            if let Some(VulkanTexture::SwapchainImage {
                                image,
                                view,
                                extent,
                            }) = self.textures.get(color.texture)
                            {
                                render_extent = *extent;
                                let (load_op, clear_value) = match color.load_op {
                                    LoadOp::Load => {
                                        (vk::AttachmentLoadOp::LOAD, vk::ClearValue::default())
                                    }
                                    LoadOp::DontCare => {
                                        (vk::AttachmentLoadOp::DONT_CARE, vk::ClearValue::default())
                                    }
                                    LoadOp::Clear(rgba) => {
                                        fallback_clears.push((*image, rgba));
                                        (
                                            vk::AttachmentLoadOp::CLEAR,
                                            vk::ClearValue {
                                                color: vk::ClearColorValue { float32: rgba },
                                            },
                                        )
                                    }
                                };
                                let store_op = match color.store_op {
                                    StoreOp::Store => vk::AttachmentStoreOp::STORE,
                                    StoreOp::DontCare => vk::AttachmentStoreOp::DONT_CARE,
                                };
                                vk_attachments.push(
                                    vk::RenderingAttachmentInfo::default()
                                        .image_view(*view)
                                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                        .load_op(load_op)
                                        .store_op(store_op)
                                        .clear_value(clear_value),
                                );
                            }
                        }

                        if !vk_attachments.is_empty() && render_extent.width > 0 {
                            if self.supports_dynamic_rendering {
                                let rendering_info = vk::RenderingInfo::default()
                                    .render_area(vk::Rect2D {
                                        offset: vk::Offset2D { x: 0, y: 0 },
                                        extent: render_extent,
                                    })
                                    .layer_count(1)
                                    .color_attachments(&vk_attachments);
                                unsafe {
                                    self.device.cmd_begin_rendering(
                                        self.primary_cmd_buffer,
                                        &rendering_info,
                                    );
                                }
                                active_dynamic_rendering = true;
                            } else {
                                for (image, rgba) in fallback_clears {
                                    let subrange = vk::ImageSubresourceRange {
                                        aspect_mask: vk::ImageAspectFlags::COLOR,
                                        base_mip_level: 0,
                                        level_count: 1,
                                        base_array_layer: 0,
                                        layer_count: 1,
                                    };
                                    let to_transfer = vk::ImageMemoryBarrier::default()
                                        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                        .image(image)
                                        .src_access_mask(
                                            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                                        )
                                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                        .subresource_range(subrange);
                                    let back_to_color = vk::ImageMemoryBarrier::default()
                                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                                        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                        .image(image)
                                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                        .dst_access_mask(
                                            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                                        )
                                        .subresource_range(subrange);

                                    unsafe {
                                        self.device.cmd_pipeline_barrier(
                                            self.primary_cmd_buffer,
                                            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                                            vk::PipelineStageFlags::TRANSFER,
                                            vk::DependencyFlags::empty(),
                                            &[],
                                            &[],
                                            &[to_transfer],
                                        );
                                        self.device.cmd_clear_color_image(
                                            self.primary_cmd_buffer,
                                            image,
                                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                            &vk::ClearColorValue { float32: rgba },
                                            &[subrange],
                                        );
                                        self.device.cmd_pipeline_barrier(
                                            self.primary_cmd_buffer,
                                            vk::PipelineStageFlags::TRANSFER,
                                            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                                            vk::DependencyFlags::empty(),
                                            &[],
                                            &[],
                                            &[back_to_color],
                                        );
                                    }
                                }
                            }
                        }
                    }
                    RecordedCommand::SetViewport(vp) => {
                        if active_dynamic_rendering {
                            let vk_vp = vk::Viewport {
                                x: vp.x,
                                y: vp.y,
                                width: vp.width,
                                height: vp.height,
                                min_depth: vp.min_depth,
                                max_depth: vp.max_depth,
                            };
                            unsafe {
                                self.device.cmd_set_viewport(
                                    self.primary_cmd_buffer,
                                    0,
                                    &[vk_vp],
                                );
                            }
                        }
                    }
                    RecordedCommand::SetScissor(rect) => {
                        if active_dynamic_rendering {
                            let vk_rect = vk::Rect2D {
                                offset: vk::Offset2D {
                                    x: rect.x,
                                    y: rect.y,
                                },
                                extent: vk::Extent2D {
                                    width: rect.width,
                                    height: rect.height,
                                },
                            };
                            unsafe {
                                self.device.cmd_set_scissor(
                                    self.primary_cmd_buffer,
                                    0,
                                    &[vk_rect],
                                );
                            }
                        }
                    }
                    RecordedCommand::EndRenderPass => {
                        if active_dynamic_rendering {
                            unsafe {
                                self.device.cmd_end_rendering(self.primary_cmd_buffer);
                            }
                            active_dynamic_rendering = false;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    pub fn present_swapchain(&mut self, swapchain_id: SwapchainId) -> RhiResult<PresentOutcome> {
        let frame = self
            .pending_present
            .take()
            .ok_or_else(|| RhiError::ApiError {
                backend: Backend::Vulkan,
                message: "present_swapchain called without a submitted acquired swapchain image"
                    .to_string(),
            })?;

        if frame.swapchain_id != swapchain_id {
            return Err(RhiError::InvalidHandle {
                resource_kind: "swapchain",
            });
        }

        let loader = self
            .swapchain_loader
            .as_ref()
            .ok_or_else(|| RhiError::ApiError {
                backend: Backend::Vulkan,
                message: "VK_KHR_swapchain was not enabled".to_string(),
            })?;

        let swapchain = self
            .swapchains
            .get(swapchain_id)
            .ok_or(RhiError::InvalidHandle {
                resource_kind: "swapchain",
            })?;

        let wait_sems = [frame.signal_semaphore];
        let swapchains = [swapchain.handle];
        let indices = [frame.image_index];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_sems)
            .swapchains(&swapchains)
            .image_indices(&indices);

        let res = unsafe { loader.queue_present(self.queue, &present_info) };
        match res {
            Ok(suboptimal) if suboptimal || frame.suboptimal => {
                Ok(PresentOutcome::NeedsReconfigure)
            }
            Ok(_) => Ok(PresentOutcome::Presented),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(PresentOutcome::NeedsReconfigure),
            Err(err) => Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: format!("vkQueuePresentKHR failed: {err}"),
            }),
        }
    }

    pub fn wait_idle(&self) -> RhiResult<()> {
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
        }
        let live_swapchains: Vec<VulkanSwapchain> = self.swapchains.drain_values().collect();
        for sc in live_swapchains {
            self.teardown_swapchain_resources(sc);
        }
        let live_buffers: Vec<VulkanBuffer> = self.buffers.drain_values().collect();
        for buf in live_buffers {
            self.teardown_buffer(buf);
        }
        unsafe {
            for shader in self.shaders.drain_values() {
                self.device.destroy_shader_module(shader, None);
            }
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
        }
    }
}

fn choose_surface_format(
    available: &[vk::SurfaceFormatKHR],
    preferred: TextureFormat,
) -> (vk::SurfaceFormatKHR, TextureFormat) {
    let desired_vk = match preferred {
        TextureFormat::Bgra8UnormSrgb => vk::Format::B8G8R8A8_SRGB,
        TextureFormat::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        TextureFormat::Rgba8UnormSrgb => vk::Format::R8G8B8A8_SRGB,
        TextureFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        TextureFormat::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        _ => vk::Format::B8G8R8A8_SRGB,
    };

    if let Some(&exact) = available.iter().find(|sf| sf.format == desired_vk) {
        return (exact, preferred);
    }

    for &(vk_fmt, rhi_fmt) in &[
        (vk::Format::B8G8R8A8_SRGB, TextureFormat::Bgra8UnormSrgb),
        (vk::Format::R8G8B8A8_SRGB, TextureFormat::Rgba8UnormSrgb),
        (vk::Format::B8G8R8A8_UNORM, TextureFormat::Bgra8Unorm),
        (vk::Format::R8G8B8A8_UNORM, TextureFormat::Rgba8Unorm),
    ] {
        if let Some(&found) = available.iter().find(|sf| sf.format == vk_fmt) {
            return (found, rhi_fmt);
        }
    }

    let fallback = available.first().copied().unwrap_or(vk::SurfaceFormatKHR {
        format: vk::Format::B8G8R8A8_UNORM,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    });
    (fallback, TextureFormat::Bgra8Unorm)
}

fn choose_present_mode(
    available: &[vk::PresentModeKHR],
    preferred: PresentMode,
) -> vk::PresentModeKHR {
    let target = match preferred {
        PresentMode::Fifo => vk::PresentModeKHR::FIFO,
        PresentMode::Mailbox => vk::PresentModeKHR::MAILBOX,
        PresentMode::Immediate => vk::PresentModeKHR::IMMEDIATE,
    };
    if available.contains(&target) {
        target
    } else {
        // Vulkan guarantees `VK_PRESENT_MODE_FIFO_KHR` is always supported.
        vk::PresentModeKHR::FIFO
    }
}

fn map_resource_state(
    state: ResourceState,
) -> (vk::ImageLayout, vk::AccessFlags, vk::PipelineStageFlags) {
    match state {
        ResourceState::Undefined => (
            vk::ImageLayout::UNDEFINED,
            vk::AccessFlags::empty(),
            vk::PipelineStageFlags::TOP_OF_PIPE,
        ),
        ResourceState::ColorAttachmentWrite => (
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        ),
        ResourceState::CopyDst => (
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::TRANSFER,
        ),
        ResourceState::CopySrc => (
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::AccessFlags::TRANSFER_READ,
            vk::PipelineStageFlags::TRANSFER,
        ),
        ResourceState::Present => (
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::AccessFlags::empty(),
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
        ),
        ResourceState::ShaderRead => (
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::ALL_COMMANDS,
        ),
        _ => (
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            vk::PipelineStageFlags::ALL_COMMANDS,
        ),
    }
}

fn map_buffer_usage(usage: BufferUsage) -> vk::BufferUsageFlags {
    let mut flags = vk::BufferUsageFlags::empty();
    if usage.contains(BufferUsage::VERTEX) {
        flags |= vk::BufferUsageFlags::VERTEX_BUFFER;
    }
    if usage.contains(BufferUsage::INDEX) {
        flags |= vk::BufferUsageFlags::INDEX_BUFFER;
    }
    if usage.contains(BufferUsage::UNIFORM) {
        flags |= vk::BufferUsageFlags::UNIFORM_BUFFER;
    }
    if usage.contains(BufferUsage::STORAGE) {
        flags |= vk::BufferUsageFlags::STORAGE_BUFFER;
    }
    if usage.contains(BufferUsage::COPY_SRC) {
        flags |= vk::BufferUsageFlags::TRANSFER_SRC;
    }
    if usage.contains(BufferUsage::COPY_DST) {
        flags |= vk::BufferUsageFlags::TRANSFER_DST;
    }
    if usage.contains(BufferUsage::INDIRECT) {
        flags |= vk::BufferUsageFlags::INDIRECT_BUFFER;
    }
    flags
}

fn memory_property_flags(
    location: MemoryLocation,
) -> (vk::MemoryPropertyFlags, vk::MemoryPropertyFlags) {
    match location {
        MemoryLocation::GpuOnly => (
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ),
        MemoryLocation::CpuToGpu => (
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ),
        MemoryLocation::GpuToCpu => (
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        ),
    }
}

fn find_memory_type_in(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
    preferred: vk::MemoryPropertyFlags,
) -> RhiResult<u32> {
    let count = (props.memory_type_count as usize).min(props.memory_types.len());

    for (i, mem_type) in props.memory_types[..count].iter().enumerate() {
        if (type_bits & (1u32 << i)) != 0 && mem_type.property_flags.contains(preferred) {
            return Ok(i as u32);
        }
    }

    for (i, mem_type) in props.memory_types[..count].iter().enumerate() {
        if (type_bits & (1u32 << i)) != 0 && mem_type.property_flags.contains(required) {
            return Ok(i as u32);
        }
    }

    Err(RhiError::ApiError {
        backend: Backend::Vulkan,
        message: format!(
            "no compatible Vulkan memory type found (type_bits={type_bits:#x}, required={required:?}, preferred={preferred:?})"
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_all_buffer_usage_flags() {
        let usage = BufferUsage::VERTEX
            | BufferUsage::INDEX
            | BufferUsage::UNIFORM
            | BufferUsage::STORAGE
            | BufferUsage::COPY_SRC
            | BufferUsage::COPY_DST
            | BufferUsage::INDIRECT;
        let vk_flags = map_buffer_usage(usage);
        assert!(vk_flags.contains(vk::BufferUsageFlags::VERTEX_BUFFER));
        assert!(vk_flags.contains(vk::BufferUsageFlags::INDEX_BUFFER));
        assert!(vk_flags.contains(vk::BufferUsageFlags::UNIFORM_BUFFER));
        assert!(vk_flags.contains(vk::BufferUsageFlags::STORAGE_BUFFER));
        assert!(vk_flags.contains(vk::BufferUsageFlags::TRANSFER_SRC));
        assert!(vk_flags.contains(vk::BufferUsageFlags::TRANSFER_DST));
        assert!(vk_flags.contains(vk::BufferUsageFlags::INDIRECT_BUFFER));
    }

    #[test]
    fn find_memory_type_prefers_preferred_and_falls_back_to_required() {
        let mut props = vk::PhysicalDeviceMemoryProperties::default();
        props.memory_type_count = 3;
        props.memory_types[0].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        props.memory_types[1].property_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        props.memory_types[2].property_flags = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::DEVICE_LOCAL;

        let (req, pref) = memory_property_flags(MemoryLocation::CpuToGpu);
        // Prefers index 2 (ReBAR / UMA DEVICE_LOCAL + HOST_VISIBLE + HOST_COHERENT).
        assert_eq!(find_memory_type_in(&props, 0b111, req, pref).unwrap(), 2);
        // Falls back to index 1 when bit 2 is excluded.
        assert_eq!(find_memory_type_in(&props, 0b011, req, pref).unwrap(), 1);
        // Errors when no compatible type bit matches required flags.
        assert!(find_memory_type_in(&props, 0b001, req, pref).is_err());
    }

    #[test]
    fn vulkan_buffer_allocation_and_write_buffer() {
        let Ok(instance) = VulkanInstance::new(&InstanceDesc::default()) else {
            return;
        };
        let Ok(adapters) = instance.enumerate_adapters() else {
            return;
        };
        if adapters.is_empty() {
            return;
        }
        let Ok(mut device) = instance.create_device(&DeviceDesc::default()) else {
            return;
        };

        // Reject zero-sized buffer.
        assert!(
            device
                .create_buffer(BufferDesc {
                    label: Some("zero".into()),
                    size_bytes: 0,
                    usage: BufferUsage::VERTEX,
                    memory: MemoryLocation::CpuToGpu,
                })
                .is_err()
        );

        // Allocate CpuToGpu buffer and write data.
        let staging = device
            .create_buffer(BufferDesc {
                label: Some("staging".into()),
                size_bytes: 64,
                usage: BufferUsage::COPY_SRC | BufferUsage::VERTEX,
                memory: MemoryLocation::CpuToGpu,
            })
            .expect("CpuToGpu buffer allocation should succeed");

        let payload = [1u8, 2, 3, 4, 5, 6, 7, 8];
        device
            .write_buffer(staging, 16, &payload)
            .expect("in-bounds write_buffer should succeed");

        // Verify bytes landed in the persistently mapped memory.
        {
            let buf = device.buffers.get(staging).unwrap();
            let ptr = buf.mapped_ptr.expect("CpuToGpu buffer should be mapped");
            let readback = unsafe { std::slice::from_raw_parts(ptr.add(16), payload.len()) };
            assert_eq!(readback, &payload);
        }

        // Empty write at end boundary succeeds; out-of-bounds fails.
        device.write_buffer(staging, 64, &[]).unwrap();
        assert!(device.write_buffer(staging, 60, &payload).is_err());
        assert!(device.write_buffer(staging, u64::MAX, &[1]).is_err());

        // Allocate GpuOnly buffer and verify write_buffer rejects it.
        let gpu_buf = device
            .create_buffer(BufferDesc {
                label: Some("gpu_vertex".into()),
                size_bytes: 256,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
                memory: MemoryLocation::GpuOnly,
            })
            .expect("GpuOnly buffer allocation should succeed");
        assert!(device.write_buffer(gpu_buf, 0, &payload).is_err());

        // Destroy and verify stale handle rejection.
        device.destroy_buffer(staging).unwrap();
        assert!(matches!(
            device.write_buffer(staging, 0, &payload),
            Err(RhiError::InvalidHandle {
                resource_kind: "buffer"
            })
        ));
        assert!(matches!(
            device.destroy_buffer(staging),
            Err(RhiError::InvalidHandle {
                resource_kind: "buffer"
            })
        ));

        // Leave `gpu_buf` live to exercise Drop cleanup as well.
        drop(device);
    }
}
