use std::ffi::{CStr, CString, c_char};

use ash::vk;
use raw_window_handle::RawDisplayHandle;
#[cfg(target_os = "windows")]
use raw_window_handle::RawWindowHandle;

use crate::command::{CommandBuffer, IndexFormat, MAX_PUSH_CONSTANT_BYTES, RecordedCommand};
use crate::error::{RhiError, RhiResult};
use crate::handles::{
    BindlessCubemapIndex, BindlessRwStorageBufferIndex, BindlessSamplerIndex,
    BindlessStorageBufferIndex, BindlessStorageTextureArrayIndex, BindlessStorageTextureIndex,
    BindlessTextureIndex, BufferId, BufferTag, FenceId, FenceTag, HandlePool, PipelineId,
    PipelineTag, SamplerId, SamplerTag, ShaderModuleId, ShaderModuleTag, SurfaceId, SurfaceTag,
    SwapchainId, SwapchainTag, TextureId, TextureTag,
};
use crate::pipeline::{
    BlendFactor, BlendOp, CompareOp, ComputePipelineDesc, CullMode, FrontFace,
    GraphicsPipelineDesc, PolygonMode, PrimitiveTopology, VertexFormat, VertexStepMode,
};
use crate::sampler::{AddressMode, BorderColor, FilterMode, MipmapMode, SamplerDesc};
use crate::shader::{ShaderStage, SlangShaderPackage};
use crate::surface::{
    AcquireOutcome, AcquiredSwapchainImage, PresentMode, PresentOutcome, RawSurfaceDesc,
    SwapchainDesc,
};
use crate::types::{
    AdapterInfo, AdapterType, ApiVersion, Backend, BindlessHeapConfig, BufferDesc, BufferUsage,
    DeviceDesc, ExternalSemaphoreHandle, ExternalTextureHandle, InstanceDesc, LoadOp,
    MemoryLocation, QueueCapabilities, ResourceState, StoreOp, TextureCompressionCaps, TextureDesc,
    TextureDimension, TextureFormat, TextureUsage,
};

const VALIDATION_LAYER_NAME: &CStr = c"VK_LAYER_KHRONOS_validation";

struct PhysicalAdapterEntry {
    handle: vk::PhysicalDevice,
    info: AdapterInfo,
    primary_queue_family: u32,
}

pub struct VulkanInstance {
    entry: ash::Entry,
    instance: ash::Instance,
    debug_utils_loader: Option<ash::ext::debug_utils::Instance>,
    debug_messenger: Option<vk::DebugUtilsMessengerEXT>,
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

        let mut ext_names = match desc.surface_display {
            Some(display) => required_surface_extensions(display)?,
            None => Vec::new(),
        };

        let mut layer_names: Vec<*const c_char> = Vec::new();
        let mut debug_utils_enabled = false;

        if desc.enable_validation {
            if is_validation_layer_available(&entry) {
                layer_names.push(VALIDATION_LAYER_NAME.as_ptr());
            } else {
                eprintln!(
                    "[Vulkan][WARN] validation requested, but layer '{}' is not installed; continuing without validation",
                    VALIDATION_LAYER_NAME.to_string_lossy()
                );
            }

            if is_debug_utils_extension_available(&entry) {
                ext_names.push(ash::ext::debug_utils::NAME.as_ptr());
                debug_utils_enabled = true;
            } else {
                eprintln!(
                    "[Vulkan][WARN] validation requested, but extension '{}' is unavailable; continuing without debug messenger or object labels",
                    ash::ext::debug_utils::NAME.to_string_lossy()
                );
            }
        }

        let mut debug_create_info = debug_messenger_create_info();
        let mut create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layer_names)
            .enabled_extension_names(&ext_names);
        if debug_utils_enabled {
            create_info = create_info.push_next(&mut debug_create_info);
        }

        // SAFETY: `create_info`, `app_info`, `layer_names`, `ext_names`, and `debug_create_info`
        // remain valid for `create_instance`.
        let instance = unsafe {
            entry
                .create_instance(&create_info, None)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateInstance failed: {err}"),
                })?
        };

        let (debug_utils_loader, debug_messenger) = if debug_utils_enabled {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            // SAFETY: `debug_create_info` and `instance` are valid; `VK_EXT_debug_utils` is enabled.
            match unsafe { loader.create_debug_utils_messenger(&debug_create_info, None) } {
                Ok(messenger) => (Some(loader), Some(messenger)),
                Err(err) => {
                    eprintln!(
                        "[Vulkan][WARN] failed to create VkDebugUtilsMessengerEXT ({err}); continuing without debug messenger"
                    );
                    (Some(loader), None)
                }
            }
        } else {
            (None, None)
        };

        let surface_loader = desc
            .surface_display
            .map(|_| ash::khr::surface::Instance::new(&entry, &instance));

        Ok(Self {
            entry,
            instance,
            debug_utils_loader,
            debug_messenger,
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

            let features = unsafe { self.instance.get_physical_device_features(device) };
            let texture_compression = TextureCompressionCaps {
                bc: features.texture_compression_bc == vk::TRUE,
                astc_ldr: features.texture_compression_astc_ldr == vk::TRUE,
                etc2: features.texture_compression_etc2 == vk::TRUE,
            };

            let luid = if api_version >= ApiVersion::new(1, 1, 0) {
                let mut id_props = vk::PhysicalDeviceIDProperties::default();
                let mut props2 =
                    vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
                // SAFETY: `device` is a valid physical device supporting Vulkan >= 1.1.
                unsafe {
                    self.instance
                        .get_physical_device_properties2(device, &mut props2);
                }
                (id_props.device_luid_valid == vk::TRUE).then_some(id_props.device_luid)
            } else {
                None
            };

            adapters.push(PhysicalAdapterEntry {
                handle: device,
                info: AdapterInfo {
                    adapter_index,
                    name,
                    vendor_id: props.vendor_id,
                    device_id: props.device_id,
                    luid,
                    adapter_type,
                    backend: Backend::Vulkan,
                    api_version,
                    queue_capabilities: capabilities,
                    texture_compression,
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

        #[cfg(target_os = "windows")]
        let enable_external_memory_win32 = chosen.info.api_version >= ApiVersion::new(1, 1, 0)
            && is_device_extension_available(
                &self.instance,
                chosen.handle,
                ash::khr::external_memory_win32::NAME,
            )
            && supports_win32_d3d11_texture_import(&self.instance, chosen.handle);
        #[cfg(target_os = "windows")]
        if enable_external_memory_win32 {
            device_extensions.push(ash::khr::external_memory_win32::NAME.as_ptr());
        }

        let mut supports_dynamic_rendering = false;
        let mut supports_bindless = false;
        let mut supports_timeline_semaphore = false;
        let mut supports_sampler_anisotropy = false;
        let mut enabled_features = vk::PhysicalDeviceFeatures::default();
        let mut enabled_vk12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut enabled_vk13 = vk::PhysicalDeviceVulkan13Features::default();

        if chosen.info.api_version >= ApiVersion::new(1, 2, 0) {
            let mut queried_vk12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut queried_vk13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut queried_vk12);
            if chosen.info.api_version >= ApiVersion::new(1, 3, 0) {
                features2 = features2.push_next(&mut queried_vk13);
            }
            unsafe {
                self.instance
                    .get_physical_device_features2(chosen.handle, &mut features2);
            }

            if features2.features.sampler_anisotropy == vk::TRUE {
                supports_sampler_anisotropy = true;
                enabled_features = enabled_features.sampler_anisotropy(true);
            }
            if features2.features.texture_compression_bc == vk::TRUE {
                enabled_features = enabled_features.texture_compression_bc(true);
            }
            if features2.features.texture_compression_astc_ldr == vk::TRUE {
                enabled_features = enabled_features.texture_compression_astc_ldr(true);
            }
            if features2.features.texture_compression_etc2 == vk::TRUE {
                enabled_features = enabled_features.texture_compression_etc2(true);
            }

            if queried_vk12.descriptor_indexing == vk::TRUE
                && queried_vk12.runtime_descriptor_array == vk::TRUE
                && queried_vk12.descriptor_binding_partially_bound == vk::TRUE
                && queried_vk12.descriptor_binding_update_unused_while_pending == vk::TRUE
                && queried_vk12.descriptor_binding_sampled_image_update_after_bind == vk::TRUE
                && queried_vk12.descriptor_binding_storage_buffer_update_after_bind == vk::TRUE
                && queried_vk12.descriptor_binding_storage_image_update_after_bind == vk::TRUE
                && queried_vk12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
                && queried_vk12.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE
                && queried_vk12.shader_storage_image_array_non_uniform_indexing == vk::TRUE
            {
                supports_bindless = true;
                enabled_vk12 = enabled_vk12
                    .descriptor_indexing(true)
                    .runtime_descriptor_array(true)
                    .descriptor_binding_partially_bound(true)
                    .descriptor_binding_update_unused_while_pending(true)
                    .descriptor_binding_sampled_image_update_after_bind(true)
                    .descriptor_binding_storage_buffer_update_after_bind(true)
                    .descriptor_binding_storage_image_update_after_bind(true)
                    .shader_sampled_image_array_non_uniform_indexing(true)
                    .shader_storage_buffer_array_non_uniform_indexing(true)
                    .shader_storage_image_array_non_uniform_indexing(true);
            }

            if queried_vk12.timeline_semaphore == vk::TRUE {
                supports_timeline_semaphore = true;
                enabled_vk12 = enabled_vk12.timeline_semaphore(true);
            }

            if chosen.info.api_version >= ApiVersion::new(1, 3, 0)
                && queried_vk13.dynamic_rendering == vk::TRUE
            {
                supports_dynamic_rendering = true;
                enabled_vk13 = enabled_vk13.dynamic_rendering(true);
            }
        } else {
            let queried = unsafe { self.instance.get_physical_device_features(chosen.handle) };
            if queried.sampler_anisotropy == vk::TRUE {
                supports_sampler_anisotropy = true;
                enabled_features = enabled_features.sampler_anisotropy(true);
            }
            if queried.texture_compression_bc == vk::TRUE {
                enabled_features = enabled_features.texture_compression_bc(true);
            }
            if queried.texture_compression_astc_ldr == vk::TRUE {
                enabled_features = enabled_features.texture_compression_astc_ldr(true);
            }
            if queried.texture_compression_etc2 == vk::TRUE {
                enabled_features = enabled_features.texture_compression_etc2(true);
            }
        }

        let mut queried_vk12_props = vk::PhysicalDeviceVulkan12Properties::default();
        let max_sampler_anisotropy = if chosen.info.api_version >= ApiVersion::new(1, 2, 0) {
            let mut props2 =
                vk::PhysicalDeviceProperties2::default().push_next(&mut queried_vk12_props);
            unsafe {
                self.instance
                    .get_physical_device_properties2(chosen.handle, &mut props2);
            }
            props2.properties.limits.max_sampler_anisotropy.max(1.0)
        } else {
            let props = unsafe { self.instance.get_physical_device_properties(chosen.handle) };
            props.limits.max_sampler_anisotropy.max(1.0)
        };

        let effective_bindless_capacities = if supports_bindless {
            clamp_bindless_capacities(desc.bindless_heap, &queried_vk12_props)
        } else {
            BindlessHeapConfig {
                max_sampled_textures: 0,
                max_samplers: 0,
                max_storage_buffers: 0,
                max_storage_textures: 0,
                max_rw_storage_buffers: 0,
                max_cubemaps: 0,
                max_storage_texture_arrays: 0,
            }
        };

        #[cfg(target_os = "windows")]
        let enable_external_semaphore_win32 = supports_timeline_semaphore
            && is_device_extension_available(
                &self.instance,
                chosen.handle,
                ash::khr::external_semaphore_win32::NAME,
            )
            && supports_win32_d3d12_fence_import(&self.instance, chosen.handle);
        #[cfg(target_os = "windows")]
        if enable_external_semaphore_win32 {
            device_extensions.push(ash::khr::external_semaphore_win32::NAME.as_ptr());
        }

        let mut device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&device_extensions)
            .enabled_features(&enabled_features);
        if supports_bindless || supports_timeline_semaphore {
            device_create_info = device_create_info.push_next(&mut enabled_vk12);
        }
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

        #[cfg(target_os = "windows")]
        let external_memory_win32 = enable_external_memory_win32
            .then(|| ash::khr::external_memory_win32::Device::new(&self.instance, &device));
        #[cfg(target_os = "windows")]
        let external_semaphore_win32 = enable_external_semaphore_win32
            .then(|| ash::khr::external_semaphore_win32::Device::new(&self.instance, &device));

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
        let linear_blit_formats = query_linear_blit_formats(&self.instance, chosen.handle);

        let bindless = if supports_bindless {
            match VulkanBindlessHeap::new(&device, effective_bindless_capacities) {
                Ok(heap) => Some(heap),
                Err(err) => {
                    unsafe {
                        device.destroy_command_pool(command_pool, None);
                        device.destroy_device(None);
                    }
                    return Err(err);
                }
            }
        } else {
            None
        };

        let debug_utils_device = self
            .debug_utils_loader
            .as_ref()
            .map(|_| ash::ext::debug_utils::Device::new(&self.instance, &device));

        let vk_device = VulkanDevice {
            physical_device: chosen.handle,
            primary_queue_family: chosen.primary_queue_family,
            memory_properties,
            adapter_info: chosen.info,
            bindless_capacities: effective_bindless_capacities,
            supports_dynamic_rendering,
            supports_sampler_anisotropy,
            max_sampler_anisotropy,
            linear_blit_formats,
            device,
            debug_utils_device,
            swapchain_loader,
            #[cfg(target_os = "windows")]
            external_memory_win32,
            #[cfg(target_os = "windows")]
            external_semaphore_win32,
            queue,
            command_pool,
            primary_cmd_buffer: cmd_buffer,
            bindless,
            buffers: HandlePool::new(),
            textures: HandlePool::new(),
            samplers: HandlePool::new(),
            shaders: HandlePool::new(),
            pipelines: HandlePool::new(),
            fences: HandlePool::new(),
            swapchains: HandlePool::new(),
            active_acquire: None,
            pending_present: None,
            submission_serial: 0,
        };

        if let Some(label) = desc.label.as_deref() {
            vk_device.set_object_name(vk_device.device.handle(), label);
            vk_device.set_object_name(vk_device.queue, &format!("{label}/primary_queue"));
            vk_device.set_object_name(vk_device.command_pool, &format!("{label}/command_pool"));
            vk_device.set_object_name(
                vk_device.primary_cmd_buffer,
                &format!("{label}/primary_cmd_buffer"),
            );
            if let Some(ref heap) = vk_device.bindless {
                vk_device.set_object_name(heap.set_layout, &format!("{label}/bindless_set_layout"));
                vk_device.set_object_name(heap.pool, &format!("{label}/bindless_descriptor_pool"));
                vk_device.set_object_name(
                    heap.descriptor_set,
                    &format!("{label}/bindless_descriptor_set"),
                );
            }
        }

        Ok(vk_device)
    }
}

impl Drop for VulkanInstance {
    fn drop(&mut self) {
        if let Some(loader) = &self.surface_loader {
            for surface in self.surfaces.drain_values() {
                unsafe { loader.destroy_surface(surface, None) };
            }
        }
        if let (Some(loader), Some(messenger)) = (&self.debug_utils_loader, self.debug_messenger) {
            // SAFETY: `messenger` was created on `self.instance` and is destroyed before `destroy_instance`.
            unsafe { loader.destroy_debug_utils_messenger(messenger, None) };
        }
        // SAFETY: Logical devices must drop before `VulkanInstance`; `self.instance` is owned here.
        unsafe { self.instance.destroy_instance(None) };
    }
}

fn is_validation_layer_available(entry: &ash::Entry) -> bool {
    let Ok(layers) = (unsafe { entry.enumerate_instance_layer_properties() }) else {
        return false;
    };
    layers.iter().any(|layer| {
        // SAFETY: Vulkan guarantees `layer_name` is a null-terminated C string.
        let name = unsafe { CStr::from_ptr(layer.layer_name.as_ptr()) };
        name == VALIDATION_LAYER_NAME
    })
}

fn is_debug_utils_extension_available(entry: &ash::Entry) -> bool {
    let Ok(extensions) = (unsafe { entry.enumerate_instance_extension_properties(None) }) else {
        return false;
    };
    extensions.iter().any(|ext| {
        // SAFETY: Vulkan guarantees `extension_name` is a null-terminated C string.
        let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
        name == ash::ext::debug_utils::NAME
    })
}

fn debug_messenger_create_info() -> vk::DebugUtilsMessengerCreateInfoEXT<'static> {
    vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(
            vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
        )
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(vulkan_debug_callback))
}

unsafe extern "system" fn vulkan_debug_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    message_type: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _p_user_data: *mut std::ffi::c_void,
) -> vk::Bool32 {
    let _ = std::panic::catch_unwind(|| {
        let severity = if message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
            "ERROR"
        } else if message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
            "WARN"
        } else if message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::INFO) {
            "INFO"
        } else {
            "VERBOSE"
        };

        let kind = if message_type.contains(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION) {
            "VALIDATION"
        } else if message_type.contains(vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE) {
            "PERF"
        } else {
            "GENERAL"
        };

        let (msg_id, message) = if p_callback_data.is_null() {
            (String::new(), "<null callback data>".to_string())
        } else {
            // SAFETY: Vulkan guarantees `p_callback_data` is valid for the duration of the callback.
            let data = unsafe { &*p_callback_data };
            let id = if data.p_message_id_name.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(data.p_message_id_name) }
                    .to_string_lossy()
                    .into_owned()
            };
            let msg = if data.p_message.is_null() {
                "<empty message>".to_string()
            } else {
                unsafe { CStr::from_ptr(data.p_message) }
                    .to_string_lossy()
                    .into_owned()
            };
            (id, msg)
        };

        if msg_id.is_empty() {
            eprintln!("[Vulkan][{severity}][{kind}] {message}");
        } else {
            eprintln!("[Vulkan][{severity}][{kind}][{msg_id}] {message}");
        }
    });

    vk::FALSE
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

const BINDLESS_SAMPLED_IMAGE_BINDING: u32 = 0;
const BINDLESS_SAMPLER_BINDING: u32 = 1;
const BINDLESS_STORAGE_BUFFER_BINDING: u32 = 2;
const BINDLESS_STORAGE_IMAGE_BINDING: u32 = 3;
const BINDLESS_RW_STORAGE_BUFFER_BINDING: u32 = 4;
const BINDLESS_CUBEMAP_BINDING: u32 = 5;
const BINDLESS_STORAGE_IMAGE_ARRAY_BINDING: u32 = 6;

fn split_descriptor_budget(req_a: u32, req_b: u32, limit: u32) -> (u32, u32) {
    let limit = limit.max(2);
    let a = req_a.max(1);
    let b = req_b.max(1);
    if (a as u64) + (b as u64) <= (limit as u64) {
        return (a, b);
    }
    let b_clamped = b.min(limit / 2).max(1);
    let a_clamped = a.min(limit.saturating_sub(b_clamped)).max(1);
    (a_clamped, b_clamped)
}

fn clamp_bindless_capacities(
    requested: BindlessHeapConfig,
    vk12_props: &vk::PhysicalDeviceVulkan12Properties<'_>,
) -> BindlessHeapConfig {
    let max_sampled = vk12_props
        .max_descriptor_set_update_after_bind_sampled_images
        .min(vk12_props.max_per_stage_descriptor_update_after_bind_sampled_images)
        .max(2);
    let max_samplers = vk12_props
        .max_descriptor_set_update_after_bind_samplers
        .min(vk12_props.max_per_stage_descriptor_update_after_bind_samplers)
        .max(1);
    let max_storage_buffers = vk12_props
        .max_descriptor_set_update_after_bind_storage_buffers
        .min(vk12_props.max_per_stage_descriptor_update_after_bind_storage_buffers)
        .max(2);
    let max_storage_images = vk12_props
        .max_descriptor_set_update_after_bind_storage_images
        .min(vk12_props.max_per_stage_descriptor_update_after_bind_storage_images)
        .max(2);

    let (max_sampled_textures, max_cubemaps) = split_descriptor_budget(
        requested.max_sampled_textures,
        requested.max_cubemaps,
        max_sampled,
    );
    let (max_storage_buffers_ro, max_rw_storage_buffers) = split_descriptor_budget(
        requested.max_storage_buffers,
        requested.max_rw_storage_buffers,
        max_storage_buffers,
    );
    let (max_storage_textures, max_storage_texture_arrays) = split_descriptor_budget(
        requested.max_storage_textures,
        requested.max_storage_texture_arrays,
        max_storage_images,
    );

    BindlessHeapConfig {
        max_sampled_textures,
        max_samplers: requested.max_samplers.clamp(1, max_samplers),
        max_storage_buffers: max_storage_buffers_ro,
        max_storage_textures,
        max_rw_storage_buffers,
        max_cubemaps,
        max_storage_texture_arrays,
    }
}

struct BindlessSlotAllocator {
    next: u32,
    capacity: u32,
    free_list: Vec<u32>,
}

impl BindlessSlotAllocator {
    fn new(capacity: u32) -> Self {
        Self {
            next: 0,
            capacity,
            free_list: Vec::new(),
        }
    }

    fn allocate(&mut self, kind: &'static str) -> RhiResult<u32> {
        if let Some(slot) = self.free_list.pop() {
            return Ok(slot);
        }
        if self.next < self.capacity {
            let slot = self.next;
            self.next += 1;
            return Ok(slot);
        }
        Err(RhiError::ApiError {
            backend: Backend::Vulkan,
            message: format!(
                "bindless {kind} descriptor heap exhausted (capacity {})",
                self.capacity
            ),
        })
    }

    fn free(&mut self, slot: u32) {
        if slot < self.next {
            self.free_list.push(slot);
        }
    }
}

struct VulkanBindlessHeap {
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    sampled_images: BindlessSlotAllocator,
    samplers: BindlessSlotAllocator,
    storage_buffers: BindlessSlotAllocator,
    storage_images: BindlessSlotAllocator,
    rw_storage_buffers: BindlessSlotAllocator,
    cubemaps: BindlessSlotAllocator,
    storage_image_arrays: BindlessSlotAllocator,
}

impl VulkanBindlessHeap {
    fn new(device: &ash::Device, capacities: BindlessHeapConfig) -> RhiResult<Self> {
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_SAMPLED_IMAGE_BINDING)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(capacities.max_sampled_textures)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_SAMPLER_BINDING)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(capacities.max_samplers)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_STORAGE_BUFFER_BINDING)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(capacities.max_storage_buffers)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_STORAGE_IMAGE_BINDING)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(capacities.max_storage_textures)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_RW_STORAGE_BUFFER_BINDING)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(capacities.max_rw_storage_buffers)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_CUBEMAP_BINDING)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(capacities.max_cubemaps)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_STORAGE_IMAGE_ARRAY_BINDING)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(capacities.max_storage_texture_arrays)
                .stage_flags(vk::ShaderStageFlags::ALL),
        ];

        let binding_flags = [vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING; 7];

        let mut flags_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);

        let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(&bindings)
            .push_next(&mut flags_info);

        // SAFETY: `device` is valid and `layout_info` / `flags_info` live for the call.
        let set_layout = unsafe {
            device
                .create_descriptor_set_layout(&layout_info, None)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateDescriptorSetLayout (bindless) failed: {err}"),
                })?
        };

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: capacities
                    .max_sampled_textures
                    .saturating_add(capacities.max_cubemaps),
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: capacities.max_samplers,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: capacities
                    .max_storage_buffers
                    .saturating_add(capacities.max_rw_storage_buffers),
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: capacities
                    .max_storage_textures
                    .saturating_add(capacities.max_storage_texture_arrays),
            },
        ];

        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(1)
            .pool_sizes(&pool_sizes);

        let pool = match unsafe { device.create_descriptor_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(err) => {
                unsafe { device.destroy_descriptor_set_layout(set_layout, None) };
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateDescriptorPool (bindless) failed: {err}"),
                });
            }
        };

        let set_layouts = [set_layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&set_layouts);

        let descriptor_set = match unsafe { device.allocate_descriptor_sets(&alloc_info) } {
            Ok(mut sets) => sets.remove(0),
            Err(err) => {
                unsafe {
                    device.destroy_descriptor_pool(pool, None);
                    device.destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkAllocateDescriptorSets (bindless) failed: {err}"),
                });
            }
        };

        Ok(Self {
            set_layout,
            pool,
            descriptor_set,
            sampled_images: BindlessSlotAllocator::new(capacities.max_sampled_textures),
            samplers: BindlessSlotAllocator::new(capacities.max_samplers),
            storage_buffers: BindlessSlotAllocator::new(capacities.max_storage_buffers),
            storage_images: BindlessSlotAllocator::new(capacities.max_storage_textures),
            rw_storage_buffers: BindlessSlotAllocator::new(capacities.max_rw_storage_buffers),
            cubemaps: BindlessSlotAllocator::new(capacities.max_cubemaps),
            storage_image_arrays: BindlessSlotAllocator::new(capacities.max_storage_texture_arrays),
        })
    }

    fn register_sampled_texture(
        &mut self,
        device: &ash::Device,
        view: vk::ImageView,
    ) -> RhiResult<BindlessTextureIndex> {
        let slot = self.sampled_images.allocate("sampled_texture")?;
        let image_info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(BINDLESS_SAMPLED_IMAGE_BINDING)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&image_info);
        // SAFETY: `self.descriptor_set` and `view` are valid on `device`; `UPDATE_AFTER_BIND` is enabled.
        unsafe { device.update_descriptor_sets(&[write], &[]) };
        Ok(BindlessTextureIndex::new(slot))
    }

    fn unregister_sampled_texture(&mut self, index: BindlessTextureIndex) {
        if index.is_valid() {
            self.sampled_images.free(index.raw());
        }
    }

    fn overwrite_sampled_texture(
        &self,
        device: &ash::Device,
        index: BindlessTextureIndex,
        view: vk::ImageView,
    ) {
        let image_info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(BINDLESS_SAMPLED_IMAGE_BINDING)
            .dst_array_element(index.raw())
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&image_info);
        // SAFETY: `self.descriptor_set` and `view` are valid on `device`; `UPDATE_AFTER_BIND` is enabled.
        unsafe { device.update_descriptor_sets(&[write], &[]) };
    }

    fn register_storage_texture(
        &mut self,
        device: &ash::Device,
        view: vk::ImageView,
    ) -> RhiResult<BindlessStorageTextureIndex> {
        let slot = self.storage_images.allocate("storage_texture")?;
        let image_info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(BINDLESS_STORAGE_IMAGE_BINDING)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&image_info);
        // SAFETY: `self.descriptor_set` and `view` are valid on `device`; `UPDATE_AFTER_BIND` is enabled.
        unsafe { device.update_descriptor_sets(&[write], &[]) };
        Ok(BindlessStorageTextureIndex::new(slot))
    }

    fn unregister_storage_texture(&mut self, index: BindlessStorageTextureIndex) {
        if index.is_valid() {
            self.storage_images.free(index.raw());
        }
    }

    fn register_sampler(
        &mut self,
        device: &ash::Device,
        sampler: vk::Sampler,
    ) -> RhiResult<BindlessSamplerIndex> {
        let slot = self.samplers.allocate("sampler")?;
        let image_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(BINDLESS_SAMPLER_BINDING)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(&image_info);
        // SAFETY: `self.descriptor_set` and `sampler` are valid on `device`; `UPDATE_AFTER_BIND` is enabled.
        unsafe { device.update_descriptor_sets(&[write], &[]) };
        Ok(BindlessSamplerIndex::new(slot))
    }

    fn unregister_sampler(&mut self, index: BindlessSamplerIndex) {
        if index.is_valid() {
            self.samplers.free(index.raw());
        }
    }

    fn register_storage_buffer(
        &mut self,
        device: &ash::Device,
        buffer: vk::Buffer,
    ) -> RhiResult<BindlessStorageBufferIndex> {
        let slot = self.storage_buffers.allocate("storage_buffer")?;
        let buffer_info = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(BINDLESS_STORAGE_BUFFER_BINDING)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&buffer_info);
        // SAFETY: `self.descriptor_set` and `buffer` are valid on `device`; `UPDATE_AFTER_BIND` is enabled.
        unsafe { device.update_descriptor_sets(&[write], &[]) };
        Ok(BindlessStorageBufferIndex::new(slot))
    }

    fn unregister_storage_buffer(&mut self, index: BindlessStorageBufferIndex) {
        if index.is_valid() {
            self.storage_buffers.free(index.raw());
        }
    }

    fn register_rw_storage_buffer(
        &mut self,
        device: &ash::Device,
        buffer: vk::Buffer,
    ) -> RhiResult<BindlessRwStorageBufferIndex> {
        let slot = self.rw_storage_buffers.allocate("rw_storage_buffer")?;
        let buffer_info = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(BINDLESS_RW_STORAGE_BUFFER_BINDING)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&buffer_info);
        // SAFETY: `self.descriptor_set` and `buffer` are valid on `device`; `UPDATE_AFTER_BIND` is enabled.
        unsafe { device.update_descriptor_sets(&[write], &[]) };
        Ok(BindlessRwStorageBufferIndex::new(slot))
    }

    fn unregister_rw_storage_buffer(&mut self, index: BindlessRwStorageBufferIndex) {
        if index.is_valid() {
            self.rw_storage_buffers.free(index.raw());
        }
    }

    fn register_cubemap(
        &mut self,
        device: &ash::Device,
        view: vk::ImageView,
    ) -> RhiResult<BindlessCubemapIndex> {
        let slot = self.cubemaps.allocate("cubemap")?;
        let image_info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(BINDLESS_CUBEMAP_BINDING)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&image_info);
        // SAFETY: `self.descriptor_set` and `view` are valid on `device`; `UPDATE_AFTER_BIND` is enabled.
        unsafe { device.update_descriptor_sets(&[write], &[]) };
        Ok(BindlessCubemapIndex::new(slot))
    }

    fn unregister_cubemap(&mut self, index: BindlessCubemapIndex) {
        if index.is_valid() {
            self.cubemaps.free(index.raw());
        }
    }

    fn register_storage_texture_array(
        &mut self,
        device: &ash::Device,
        view: vk::ImageView,
    ) -> RhiResult<BindlessStorageTextureArrayIndex> {
        let slot = self.storage_image_arrays.allocate("storage_texture_array")?;
        let image_info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(BINDLESS_STORAGE_IMAGE_ARRAY_BINDING)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&image_info);
        // SAFETY: `self.descriptor_set` and `view` are valid on `device`; `UPDATE_AFTER_BIND` is enabled.
        unsafe { device.update_descriptor_sets(&[write], &[]) };
        Ok(BindlessStorageTextureArrayIndex::new(slot))
    }

    fn unregister_storage_texture_array(&mut self, index: BindlessStorageTextureArrayIndex) {
        if index.is_valid() {
            self.storage_image_arrays.free(index.raw());
        }
    }

    fn destroy(&self, device: &ash::Device) {
        // SAFETY: Caller has waited for GPU idle and destroyed all pipelines referencing `set_layout`.
        unsafe {
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

struct VulkanBuffer {
    desc: BufferDesc,
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped_ptr: Option<*mut u8>,
    storage_index: Option<BindlessStorageBufferIndex>,
    rw_storage_index: Option<BindlessRwStorageBufferIndex>,
}

enum VulkanTexture {
    Allocated {
        desc: TextureDesc,
        image: vk::Image,
        memory: vk::DeviceMemory,
        view: vk::ImageView,
        aspect: vk::ImageAspectFlags,
        extent: vk::Extent2D,
        mip_levels: u32,
        array_layers: u32,
        sampled_index: Option<BindlessTextureIndex>,
        storage_index: Option<BindlessStorageTextureIndex>,
        cubemap_index: Option<BindlessCubemapIndex>,
        storage_array_mip_views: Vec<vk::ImageView>,
        storage_array_mip_indices: Vec<BindlessStorageTextureArrayIndex>,
    },
    SwapchainImage {
        image: vk::Image,
        view: vk::ImageView,
        extent: vk::Extent2D,
    },
}

struct VulkanSampler {
    handle: vk::Sampler,
    bindless_index: BindlessSamplerIndex,
}

impl VulkanTexture {
    fn image(&self) -> vk::Image {
        match self {
            Self::Allocated { image, .. } | Self::SwapchainImage { image, .. } => *image,
        }
    }

    fn view(&self) -> vk::ImageView {
        match self {
            Self::Allocated { view, .. } | Self::SwapchainImage { view, .. } => *view,
        }
    }

    fn extent(&self) -> vk::Extent2D {
        match self {
            Self::Allocated { extent, .. } | Self::SwapchainImage { extent, .. } => *extent,
        }
    }

    fn aspect(&self) -> vk::ImageAspectFlags {
        match self {
            Self::Allocated { aspect, .. } => *aspect,
            Self::SwapchainImage { .. } => vk::ImageAspectFlags::COLOR,
        }
    }

    fn mip_levels(&self) -> u32 {
        match self {
            Self::Allocated { mip_levels, .. } => *mip_levels,
            Self::SwapchainImage { .. } => 1,
        }
    }

    fn array_layers(&self) -> u32 {
        match self {
            Self::Allocated { array_layers, .. } => *array_layers,
            Self::SwapchainImage { .. } => 1,
        }
    }

    fn format(&self) -> Option<TextureFormat> {
        match self {
            Self::Allocated { desc, .. } => Some(desc.format),
            Self::SwapchainImage { .. } => None,
        }
    }

    fn mip_extent(&self, mip_level: u32) -> (u32, u32) {
        let e = self.extent();
        let w = e.width.checked_shr(mip_level).unwrap_or(0).max(1);
        let h = e.height.checked_shr(mip_level).unwrap_or(0).max(1);
        (w, h)
    }
}

struct VulkanShaderModule {
    module: vk::ShaderModule,
    entry_point: CString,
    stage: ShaderStage,
}

struct VulkanPipeline {
    handle: vk::Pipeline,
    layout: vk::PipelineLayout,
    bind_point: vk::PipelineBindPoint,
    push_constant_size: u32,
    push_constant_stages: vk::ShaderStageFlags,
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

enum VulkanFence {
    CpuTracked(u64),
    ExternalTimeline {
        semaphore: vk::Semaphore,
        last_signaled: u64,
    },
}

pub struct VulkanDevice {
    physical_device: vk::PhysicalDevice,
    primary_queue_family: u32,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    adapter_info: AdapterInfo,
    bindless_capacities: BindlessHeapConfig,
    supports_dynamic_rendering: bool,
    supports_sampler_anisotropy: bool,
    max_sampler_anisotropy: f32,
    linear_blit_formats: Vec<TextureFormat>,
    device: ash::Device,
    debug_utils_device: Option<ash::ext::debug_utils::Device>,
    swapchain_loader: Option<ash::khr::swapchain::Device>,
    #[cfg(target_os = "windows")]
    external_memory_win32: Option<ash::khr::external_memory_win32::Device>,
    #[cfg(target_os = "windows")]
    external_semaphore_win32: Option<ash::khr::external_semaphore_win32::Device>,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    primary_cmd_buffer: vk::CommandBuffer,
    bindless: Option<VulkanBindlessHeap>,
    buffers: HandlePool<BufferTag, VulkanBuffer>,
    textures: HandlePool<TextureTag, VulkanTexture>,
    samplers: HandlePool<SamplerTag, VulkanSampler>,
    shaders: HandlePool<ShaderModuleTag, VulkanShaderModule>,
    pipelines: HandlePool<PipelineTag, VulkanPipeline>,
    fences: HandlePool<FenceTag, VulkanFence>,
    swapchains: HandlePool<SwapchainTag, VulkanSwapchain>,
    active_acquire: Option<ActiveSwapchainFrame>,
    pending_present: Option<ActiveSwapchainFrame>,
    submission_serial: u64,
}

impl VulkanDevice {
    pub fn adapter_info(&self) -> &AdapterInfo {
        &self.adapter_info
    }

    pub fn bindless_capacities(&self) -> BindlessHeapConfig {
        self.bindless_capacities
    }

    fn set_object_name<H: vk::Handle>(&self, handle: H, name: &str) {
        let Some(debug_utils) = &self.debug_utils_device else {
            return;
        };
        let Ok(c_name) = CString::new(name) else {
            return;
        };
        let name_info = vk::DebugUtilsObjectNameInfoEXT::default()
            .object_handle(handle)
            .object_name(c_name.as_c_str());
        // SAFETY: `handle` belongs to `self.device` and `VK_EXT_debug_utils` is enabled.
        let _ = unsafe { debug_utils.set_debug_utils_object_name(&name_info) };
    }

    fn begin_cmd_label(&self, name: &str, color: [f32; 4]) -> bool {
        let Some(debug_utils) = &self.debug_utils_device else {
            return false;
        };
        let Ok(c_name) = CString::new(name) else {
            return false;
        };
        let label_info = vk::DebugUtilsLabelEXT::default()
            .label_name(c_name.as_c_str())
            .color(color);
        // SAFETY: `self.primary_cmd_buffer` is in the recording state and `VK_EXT_debug_utils` is enabled.
        unsafe { debug_utils.cmd_begin_debug_utils_label(self.primary_cmd_buffer, &label_info) };
        true
    }

    fn end_cmd_label(&self) {
        if let Some(debug_utils) = &self.debug_utils_device {
            // SAFETY: Matches a prior `begin_cmd_label` on `self.primary_cmd_buffer`.
            unsafe { debug_utils.cmd_end_debug_utils_label(self.primary_cmd_buffer) };
        }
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

        let (storage_index, rw_storage_index) = if desc.usage.contains(BufferUsage::STORAGE) {
            if let Some(heap) = self.bindless.as_mut() {
                let ro_idx = match heap.register_storage_buffer(&self.device, handle) {
                    Ok(idx) => idx,
                    Err(err) => {
                        unsafe {
                            if mapped_ptr.is_some() {
                                self.device.unmap_memory(memory);
                            }
                            self.device.destroy_buffer(handle, None);
                            self.device.free_memory(memory, None);
                        }
                        return Err(err);
                    }
                };
                let rw_idx = match heap.register_rw_storage_buffer(&self.device, handle) {
                    Ok(idx) => idx,
                    Err(err) => {
                        heap.unregister_storage_buffer(ro_idx);
                        unsafe {
                            if mapped_ptr.is_some() {
                                self.device.unmap_memory(memory);
                            }
                            self.device.destroy_buffer(handle, None);
                            self.device.free_memory(memory, None);
                        }
                        return Err(err);
                    }
                };
                (Some(ro_idx), Some(rw_idx))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        if let Some(label) = desc.label.as_deref() {
            self.set_object_name(handle, label);
            self.set_object_name(memory, &format!("{label}/memory"));
        }

        Ok(self.buffers.insert(VulkanBuffer {
            desc,
            handle,
            memory,
            mapped_ptr,
            storage_index,
            rw_storage_index,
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

    pub fn read_buffer(&self, id: BufferId, offset: u64, dst: &mut [u8]) -> RhiResult<()> {
        let buf = self.buffers.get(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "buffer",
        })?;

        let mapped_ptr = buf.mapped_ptr.ok_or_else(|| RhiError::ApiError {
            backend: Backend::Vulkan,
            message: format!(
                "buffer {id:?} has MemoryLocation::{:?} and is not host-visible; copy to a GpuToCpu staging buffer first",
                buf.desc.memory
            ),
        })?;

        let read_len = dst.len() as u64;
        let end = offset.checked_add(read_len).ok_or_else(|| RhiError::ApiError {
            backend: Backend::Vulkan,
            message: format!("read_buffer offset ({offset}) + len ({read_len}) overflows u64"),
        })?;

        if end > buf.desc.size_bytes {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: format!(
                    "read_buffer range [{offset}..{end}) exceeds buffer size ({} bytes)",
                    buf.desc.size_bytes
                ),
            });
        }

        if !dst.is_empty() {
            // SAFETY: `mapped_ptr` is persistently mapped for `buf.desc.size_bytes` bytes of
            // HOST_VISIBLE | HOST_COHERENT memory, `offset + dst.len() <= buf.desc.size_bytes`,
            // and the caller guarantees GPU writes to this range have completed.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    mapped_ptr.add(offset as usize),
                    dst.as_mut_ptr(),
                    dst.len(),
                );
            }
        }

        Ok(())
    }

    pub fn destroy_buffer(&mut self, id: BufferId) -> RhiResult<()> {
        let buffer = self.buffers.remove(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "buffer",
        })?;
        if let Some(heap) = self.bindless.as_mut() {
            if let Some(idx) = buffer.storage_index {
                heap.unregister_storage_buffer(idx);
            }
            if let Some(idx) = buffer.rw_storage_index {
                heap.unregister_rw_storage_buffer(idx);
            }
        }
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
        if desc.width == 0 || desc.height == 0 {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: format!(
                    "TextureDesc dimensions ({}x{}) must be non-zero",
                    desc.width, desc.height
                ),
            });
        }

        let vk_usage = map_texture_usage(desc.usage);
        if vk_usage.is_empty() {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: "TextureDesc::usage must specify at least one TextureUsage flag"
                    .to_string(),
            });
        }

        let is_cube = desc.dimension == TextureDimension::Cube;
        if is_cube && (desc.width != desc.height || desc.depth_or_array_layers != 6) {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: format!(
                    "TextureDimension::Cube requires width == height and depth_or_array_layers == 6 (got {}x{}, layers={})",
                    desc.width, desc.height, desc.depth_or_array_layers
                ),
            });
        }

        let vk_format = map_texture_format(desc.format);
        let aspect = texture_aspect(desc.format);
        let mip_levels = desc.mip_levels.max(1);
        let array_layers = desc.depth_or_array_layers.max(1);
        let extent = vk::Extent2D {
            width: desc.width,
            height: desc.height,
        };

        let mut image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_format)
            .extent(vk::Extent3D {
                width: desc.width,
                height: desc.height,
                depth: 1,
            })
            .mip_levels(mip_levels)
            .array_layers(array_layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk_usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if is_cube {
            image_info = image_info.flags(vk::ImageCreateFlags::CUBE_COMPATIBLE);
        }

        // SAFETY: `self.device` is valid and `image_info` lives for the call.
        let image = unsafe {
            self.device
                .create_image(&image_info, None)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateImage failed: {err}"),
                })?
        };

        // SAFETY: `image` was just created on `self.device`.
        let mem_reqs = unsafe { self.device.get_image_memory_requirements(image) };
        let memory_type_index = match self.find_memory_type(
            mem_reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) {
            Ok(index) => index,
            Err(err) => {
                unsafe { self.device.destroy_image(image, None) };
                return Err(err);
            }
        };

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs.size)
            .memory_type_index(memory_type_index);

        let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
            Ok(mem) => mem,
            Err(err) => {
                unsafe { self.device.destroy_image(image, None) };
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkAllocateMemory failed for texture: {err}"),
                });
            }
        };

        if let Err(err) = unsafe { self.device.bind_image_memory(image, memory, 0) } {
            unsafe {
                self.device.destroy_image(image, None);
                self.device.free_memory(memory, None);
            }
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: format!("vkBindImageMemory failed: {err}"),
            });
        }

        let view_type = if is_cube {
            vk::ImageViewType::CUBE
        } else if array_layers > 1 {
            vk::ImageViewType::TYPE_2D_ARRAY
        } else {
            vk::ImageViewType::TYPE_2D
        };

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(vk_format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: array_layers,
            });

        let view = match unsafe { self.device.create_image_view(&view_info, None) } {
            Ok(view) => view,
            Err(err) => {
                unsafe {
                    self.device.destroy_image(image, None);
                    self.device.free_memory(memory, None);
                }
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateImageView failed for texture: {err}"),
                });
            }
        };

        let mut sampled_index = None;
        let mut cubemap_index = None;
        if desc.usage.contains(TextureUsage::SAMPLED)
            && let Some(heap) = self.bindless.as_mut()
        {
            if is_cube {
                match heap.register_cubemap(&self.device, view) {
                    Ok(idx) => cubemap_index = Some(idx),
                    Err(err) => {
                        unsafe {
                            self.device.destroy_image_view(view, None);
                            self.device.destroy_image(image, None);
                            self.device.free_memory(memory, None);
                        }
                        return Err(err);
                    }
                }
            } else {
                match heap.register_sampled_texture(&self.device, view) {
                    Ok(idx) => sampled_index = Some(idx),
                    Err(err) => {
                        unsafe {
                            self.device.destroy_image_view(view, None);
                            self.device.destroy_image(image, None);
                            self.device.free_memory(memory, None);
                        }
                        return Err(err);
                    }
                }
            }
        }

        let mut storage_index = None;
        let mut storage_array_mip_views = Vec::new();
        let mut storage_array_mip_indices = Vec::new();
        if desc.usage.contains(TextureUsage::STORAGE)
            && let Some(heap) = self.bindless.as_mut()
        {
            if is_cube {
                for mip in 0..mip_levels {
                    let mip_view_info = vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                        .format(vk_format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: aspect,
                            base_mip_level: mip,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 6,
                        });
                    let mip_view = match unsafe { self.device.create_image_view(&mip_view_info, None) } {
                        Ok(v) => v,
                        Err(err) => {
                            if let Some(idx) = cubemap_index {
                                heap.unregister_cubemap(idx);
                            }
                            for idx in storage_array_mip_indices {
                                heap.unregister_storage_texture_array(idx);
                            }
                            unsafe {
                                for v in storage_array_mip_views {
                                    self.device.destroy_image_view(v, None);
                                }
                                self.device.destroy_image_view(view, None);
                                self.device.destroy_image(image, None);
                                self.device.free_memory(memory, None);
                            }
                            return Err(RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: format!(
                                    "vkCreateImageView failed for cubemap storage mip {mip}: {err}"
                                ),
                            });
                        }
                    };
                    match heap.register_storage_texture_array(&self.device, mip_view) {
                        Ok(idx) => {
                            storage_array_mip_views.push(mip_view);
                            storage_array_mip_indices.push(idx);
                        }
                        Err(err) => {
                            if let Some(idx) = cubemap_index {
                                heap.unregister_cubemap(idx);
                            }
                            for idx in storage_array_mip_indices {
                                heap.unregister_storage_texture_array(idx);
                            }
                            unsafe {
                                self.device.destroy_image_view(mip_view, None);
                                for v in storage_array_mip_views {
                                    self.device.destroy_image_view(v, None);
                                }
                                self.device.destroy_image_view(view, None);
                                self.device.destroy_image(image, None);
                                self.device.free_memory(memory, None);
                            }
                            return Err(err);
                        }
                    }
                }
            } else {
                match heap.register_storage_texture(&self.device, view) {
                    Ok(idx) => storage_index = Some(idx),
                    Err(err) => {
                        if let Some(idx) = sampled_index {
                            heap.unregister_sampled_texture(idx);
                        }
                        unsafe {
                            self.device.destroy_image_view(view, None);
                            self.device.destroy_image(image, None);
                            self.device.free_memory(memory, None);
                        }
                        return Err(err);
                    }
                }
            }
        }

        if let Some(label) = desc.label.as_deref() {
            self.set_object_name(image, label);
            self.set_object_name(view, &format!("{label}/view"));
            self.set_object_name(memory, &format!("{label}/memory"));
            for (mip, &mip_view) in storage_array_mip_views.iter().enumerate() {
                self.set_object_name(mip_view, &format!("{label}/storage_mip{mip}"));
            }
        }

        Ok(self.textures.insert(VulkanTexture::Allocated {
            desc,
            image,
            memory,
            view,
            aspect,
            extent,
            mip_levels,
            array_layers,
            sampled_index,
            storage_index,
            cubemap_index,
            storage_array_mip_views,
            storage_array_mip_indices,
        }))
    }

    pub fn supports_external_memory_win32(&self) -> bool {
        #[cfg(target_os = "windows")]
        {
            self.external_memory_win32.is_some()
        }
        #[cfg(not(target_os = "windows"))]
        {
            false
        }
    }

    pub fn import_shared_texture(
        &mut self,
        desc: TextureDesc,
        handle: ExternalTextureHandle,
    ) -> RhiResult<TextureId> {
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (desc, handle);
            Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: "Win32 external texture import is only supported on Windows".to_string(),
            })
        }

        #[cfg(target_os = "windows")]
        {
            let ext_loader = self
                .external_memory_win32
                .as_ref()
                .ok_or_else(|| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: "VK_KHR_external_memory_win32 is not enabled on this VulkanDevice"
                        .to_string(),
                })?;

            let ExternalTextureHandle::Win32D3d11NtHandle(raw_handle) = handle;
            if raw_handle == 0 {
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: "Win32D3d11NtHandle must be non-null".to_string(),
                });
            }
            if desc.width == 0 || desc.height == 0 {
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!(
                        "Shared TextureDesc dimensions ({}x{}) must be non-zero",
                        desc.width, desc.height
                    ),
                });
            }
            if desc.dimension != TextureDimension::D2
                || desc.mip_levels != 1
                || desc.depth_or_array_layers != 1
            {
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: "Shared D3D11 texture import requires 2D, 1 mip, 1 array layer"
                        .to_string(),
                });
            }

            let vk_usage = map_texture_usage(desc.usage);
            if vk_usage.is_empty() {
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: "TextureDesc::usage must specify at least one TextureUsage flag"
                        .to_string(),
                });
            }

            let vk_format = map_texture_format(desc.format);
            let aspect = texture_aspect(desc.format);
            let extent = vk::Extent2D {
                width: desc.width,
                height: desc.height,
            };

            let mut ext_img_info = vk::ExternalMemoryImageCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE);
            let image_info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk_format)
                .extent(vk::Extent3D {
                    width: desc.width,
                    height: desc.height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk_usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .push_next(&mut ext_img_info);

            // SAFETY: `self.device` is valid and `image_info` / `ext_img_info` live for the call.
            let image = unsafe {
                self.device
                    .create_image(&image_info, None)
                    .map_err(|err| RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!("vkCreateImage failed for shared texture: {err}"),
                    })?
            };

            let mem_reqs = unsafe { self.device.get_image_memory_requirements(image) };
            let mut handle_props = vk::MemoryWin32HandlePropertiesKHR::default();
            if let Err(err) = unsafe {
                ext_loader.get_memory_win32_handle_properties(
                    vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE,
                    raw_handle as vk::HANDLE,
                    &mut handle_props,
                )
            } {
                unsafe { self.device.destroy_image(image, None) };
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkGetMemoryWin32HandlePropertiesKHR failed: {err}"),
                });
            }

            let compatible_type_bits = mem_reqs.memory_type_bits & handle_props.memory_type_bits;
            let memory_type_index = match self.find_memory_type(
                compatible_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::empty(),
            ) {
                Ok(index) => index,
                Err(err) => {
                    unsafe { self.device.destroy_image(image, None) };
                    return Err(err);
                }
            };

            let mut import_info = vk::ImportMemoryWin32HandleInfoKHR::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE)
                .handle(raw_handle as vk::HANDLE);
            let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(mem_reqs.size)
                .memory_type_index(memory_type_index)
                .push_next(&mut import_info)
                .push_next(&mut dedicated_info);

            let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
                Ok(mem) => mem,
                Err(err) => {
                    unsafe { self.device.destroy_image(image, None) };
                    return Err(RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!("vkAllocateMemory (Win32 import) failed: {err}"),
                    });
                }
            };

            if let Err(err) = unsafe { self.device.bind_image_memory(image, memory, 0) } {
                unsafe {
                    self.device.destroy_image(image, None);
                    self.device.free_memory(memory, None);
                }
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkBindImageMemory failed for shared texture: {err}"),
                });
            }

            let view_info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk_format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });

            let view = match unsafe { self.device.create_image_view(&view_info, None) } {
                Ok(view) => view,
                Err(err) => {
                    unsafe {
                        self.device.destroy_image(image, None);
                        self.device.free_memory(memory, None);
                    }
                    return Err(RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!("vkCreateImageView failed for shared texture: {err}"),
                    });
                }
            };

            let mut sampled_index = None;
            if desc.usage.contains(TextureUsage::SAMPLED)
                && let Some(heap) = self.bindless.as_mut()
            {
                match heap.register_sampled_texture(&self.device, view) {
                    Ok(idx) => sampled_index = Some(idx),
                    Err(err) => {
                        unsafe {
                            self.device.destroy_image_view(view, None);
                            self.device.destroy_image(image, None);
                            self.device.free_memory(memory, None);
                        }
                        return Err(err);
                    }
                }
            }

            let mut storage_index = None;
            if desc.usage.contains(TextureUsage::STORAGE)
                && let Some(heap) = self.bindless.as_mut()
            {
                match heap.register_storage_texture(&self.device, view) {
                    Ok(idx) => storage_index = Some(idx),
                    Err(err) => {
                        if let Some(idx) = sampled_index {
                            heap.unregister_sampled_texture(idx);
                        }
                        unsafe {
                            self.device.destroy_image_view(view, None);
                            self.device.destroy_image(image, None);
                            self.device.free_memory(memory, None);
                        }
                        return Err(err);
                    }
                }
            }

            if let Some(label) = desc.label.as_deref() {
                self.set_object_name(image, label);
                self.set_object_name(view, &format!("{label}/view"));
                self.set_object_name(memory, &format!("{label}/memory"));
            }

            Ok(self.textures.insert(VulkanTexture::Allocated {
                desc,
                image,
                memory,
                view,
                aspect,
                extent,
                mip_levels: 1,
                array_layers: 1,
                sampled_index,
                storage_index,
                cubemap_index: None,
                storage_array_mip_views: Vec::new(),
                storage_array_mip_indices: Vec::new(),
            }))
        }
    }

    pub fn destroy_texture(&mut self, id: TextureId) -> RhiResult<()> {
        match self.textures.get(id) {
            None => {
                return Err(RhiError::InvalidHandle {
                    resource_kind: "texture",
                });
            }
            Some(VulkanTexture::SwapchainImage { .. }) => {
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: "cannot directly destroy a swapchain-owned texture; destroy or reconfigure the swapchain instead".to_string(),
                });
            }
            Some(VulkanTexture::Allocated { .. }) => {}
        }

        let tex = self.textures.remove(id).expect("validated texture slot");
        if let VulkanTexture::Allocated {
            sampled_index,
            storage_index,
            cubemap_index,
            storage_array_mip_indices,
            ..
        } = &tex
            && let Some(heap) = self.bindless.as_mut()
        {
            if let Some(idx) = *sampled_index {
                heap.unregister_sampled_texture(idx);
            }
            if let Some(idx) = *storage_index {
                heap.unregister_storage_texture(idx);
            }
            if let Some(idx) = *cubemap_index {
                heap.unregister_cubemap(idx);
            }
            for &idx in storage_array_mip_indices {
                heap.unregister_storage_texture_array(idx);
            }
        }
        self.teardown_texture(tex);
        Ok(())
    }

    pub fn create_sampler(&mut self, desc: &SamplerDesc) -> RhiResult<SamplerId> {
        let (anisotropy_enable, max_anisotropy) = match desc.max_anisotropy {
            Some(aniso) if self.supports_sampler_anisotropy && aniso > 1.0 => {
                (true, aniso.clamp(1.0, self.max_sampler_anisotropy))
            }
            _ => (false, 1.0),
        };

        let max_lod = if !desc.max_lod.is_finite() || desc.max_lod >= vk::LOD_CLAMP_NONE {
            vk::LOD_CLAMP_NONE
        } else {
            desc.max_lod.max(desc.min_lod)
        };

        let (compare_enable, compare_op) = match desc.compare {
            Some(op) => (true, map_compare_op(op)),
            None => (false, vk::CompareOp::ALWAYS),
        };

        let create_info = vk::SamplerCreateInfo::default()
            .mag_filter(map_filter_mode(desc.mag_filter))
            .min_filter(map_filter_mode(desc.min_filter))
            .mipmap_mode(map_mipmap_mode(desc.mipmap_mode))
            .address_mode_u(map_address_mode(desc.address_u))
            .address_mode_v(map_address_mode(desc.address_v))
            .address_mode_w(map_address_mode(desc.address_w))
            .mip_lod_bias(desc.mip_lod_bias)
            .anisotropy_enable(anisotropy_enable)
            .max_anisotropy(max_anisotropy)
            .compare_enable(compare_enable)
            .compare_op(compare_op)
            .min_lod(desc.min_lod)
            .max_lod(max_lod)
            .border_color(map_border_color(desc.border_color))
            .unnormalized_coordinates(false);

        // SAFETY: `self.device` is valid and `create_info` lives for the call.
        let handle = unsafe {
            self.device
                .create_sampler(&create_info, None)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateSampler failed: {err}"),
                })?
        };

        let bindless_index = if let Some(heap) = self.bindless.as_mut() {
            match heap.register_sampler(&self.device, handle) {
                Ok(idx) => idx,
                Err(err) => {
                    unsafe { self.device.destroy_sampler(handle, None) };
                    return Err(err);
                }
            }
        } else {
            BindlessSamplerIndex::INVALID
        };

        if let Some(label) = desc.label.as_deref() {
            self.set_object_name(handle, label);
        }

        Ok(self.samplers.insert(VulkanSampler {
            handle,
            bindless_index,
        }))
    }

    pub fn destroy_sampler(&mut self, id: SamplerId) -> RhiResult<()> {
        let sampler = self.samplers.remove(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "sampler",
        })?;
        if let Some(heap) = self.bindless.as_mut() {
            heap.unregister_sampler(sampler.bindless_index);
        }
        // SAFETY: Sampler is no longer referenced by caller handles and belongs to `self.device`.
        unsafe { self.device.destroy_sampler(sampler.handle, None) };
        Ok(())
    }

    pub fn texture_bindless_index(
        &self,
        id: TextureId,
    ) -> RhiResult<Option<BindlessTextureIndex>> {
        let tex = self.textures.get(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "texture",
        })?;
        Ok(match tex {
            VulkanTexture::Allocated { sampled_index, .. } => *sampled_index,
            VulkanTexture::SwapchainImage { .. } => None,
        })
    }

    pub fn rebind_texture_bindless_slot(
        &mut self,
        old_texture: TextureId,
        new_texture: TextureId,
    ) -> RhiResult<BindlessTextureIndex> {
        if old_texture == new_texture {
            return self
                .texture_bindless_index(old_texture)?
                .ok_or_else(|| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: "texture does not own a bindless sampled-texture slot".to_string(),
                });
        }

        let Some(heap) = self.bindless.as_mut() else {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: "bindless descriptor heap is not enabled on this Vulkan device"
                    .to_string(),
            });
        };

        let old_slot = match self.textures.get(old_texture) {
            Some(VulkanTexture::Allocated {
                sampled_index: Some(idx),
                ..
            }) => *idx,
            Some(_) => {
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: "old_texture does not own a bindless sampled-texture slot".to_string(),
                });
            }
            None => {
                return Err(RhiError::InvalidHandle {
                    resource_kind: "texture",
                });
            }
        };

        let (new_view, prev_new_slot) = match self.textures.get(new_texture) {
            Some(VulkanTexture::Allocated {
                view,
                sampled_index,
                ..
            }) => (*view, *sampled_index),
            Some(_) => {
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: "cannot rebind a swapchain image into a bindless slot".to_string(),
                });
            }
            None => {
                return Err(RhiError::InvalidHandle {
                    resource_kind: "texture",
                });
            }
        };

        // Overwrite `old_slot` in-place with `new_view` and free any temporary slot on `new_texture`.
        heap.overwrite_sampled_texture(&self.device, old_slot, new_view);
        if let Some(temp_slot) = prev_new_slot
            && temp_slot != old_slot
        {
            heap.unregister_sampled_texture(temp_slot);
        }

        // Transfer slot ownership from `old_texture` to `new_texture`.
        if let Some(VulkanTexture::Allocated { sampled_index, .. }) =
            self.textures.get_mut(old_texture)
        {
            *sampled_index = None;
        }
        if let Some(VulkanTexture::Allocated { sampled_index, .. }) =
            self.textures.get_mut(new_texture)
        {
            *sampled_index = Some(old_slot);
        }

        Ok(old_slot)
    }

    pub fn texture_storage_index(
        &self,
        id: TextureId,
    ) -> RhiResult<Option<BindlessStorageTextureIndex>> {
        let tex = self.textures.get(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "texture",
        })?;
        Ok(match tex {
            VulkanTexture::Allocated { storage_index, .. } => *storage_index,
            VulkanTexture::SwapchainImage { .. } => None,
        })
    }

    pub fn sampler_bindless_index(&self, id: SamplerId) -> RhiResult<BindlessSamplerIndex> {
        let sampler = self.samplers.get(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "sampler",
        })?;
        if !sampler.bindless_index.is_valid() {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: "bindless descriptor heap is not supported by this Vulkan adapter"
                    .to_string(),
            });
        }
        Ok(sampler.bindless_index)
    }

    pub fn buffer_storage_index(
        &self,
        id: BufferId,
    ) -> RhiResult<Option<BindlessStorageBufferIndex>> {
        let buf = self.buffers.get(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "buffer",
        })?;
        Ok(buf.storage_index)
    }

    pub fn buffer_rw_storage_index(
        &self,
        id: BufferId,
    ) -> RhiResult<Option<BindlessRwStorageBufferIndex>> {
        let buf = self.buffers.get(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "buffer",
        })?;
        Ok(buf.rw_storage_index)
    }

    pub fn texture_cubemap_index(
        &self,
        id: TextureId,
    ) -> RhiResult<Option<BindlessCubemapIndex>> {
        let tex = self.textures.get(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "texture",
        })?;
        Ok(match tex {
            VulkanTexture::Allocated { cubemap_index, .. } => *cubemap_index,
            VulkanTexture::SwapchainImage { .. } => None,
        })
    }

    pub fn texture_storage_array_mip_index(
        &self,
        id: TextureId,
        mip_level: u32,
    ) -> RhiResult<Option<BindlessStorageTextureArrayIndex>> {
        let tex = self.textures.get(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "texture",
        })?;
        Ok(match tex {
            VulkanTexture::Allocated {
                storage_array_mip_indices,
                ..
            } => storage_array_mip_indices.get(mip_level as usize).copied(),
            VulkanTexture::SwapchainImage { .. } => None,
        })
    }

    fn teardown_texture(&self, tex: VulkanTexture) {
        if let VulkanTexture::Allocated {
            image,
            memory,
            view,
            storage_array_mip_views,
            ..
        } = tex
        {
            // SAFETY: Texture is no longer referenced by caller handles; resources belong to `self.device`.
            unsafe {
                for mip_view in storage_array_mip_views {
                    self.device.destroy_image_view(mip_view, None);
                }
                self.device.destroy_image_view(view, None);
                self.device.destroy_image(image, None);
                self.device.free_memory(memory, None);
            }
        }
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

        let entry_point =
            CString::new(pkg.entry_point.as_str()).map_err(|_| RhiError::InvalidShaderBytecode {
                backend: Backend::Vulkan,
                message: format!(
                    "shader '{}' entry point '{}' contains an interior NUL byte",
                    pkg.name, pkg.entry_point
                ),
            })?;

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

        self.set_object_name(module, &format!("{}:{}", pkg.name, pkg.entry_point));

        Ok(self.shaders.insert(VulkanShaderModule {
            module,
            entry_point,
            stage: pkg.stage,
        }))
    }

    pub fn destroy_shader_module(&mut self, id: ShaderModuleId) -> RhiResult<()> {
        let shader = self.shaders.remove(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "shader_module",
        })?;
        unsafe { self.device.destroy_shader_module(shader.module, None) };
        Ok(())
    }

    pub fn create_graphics_pipeline(
        &mut self,
        desc: &GraphicsPipelineDesc,
    ) -> RhiResult<PipelineId> {
        if !self.supports_dynamic_rendering {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: "create_graphics_pipeline requires Vulkan 1.3 dynamic rendering support"
                    .to_string(),
            });
        }

        if desc.push_constant_bytes as usize > MAX_PUSH_CONSTANT_BYTES {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: format!(
                    "push_constant_bytes ({}) exceeds MAX_PUSH_CONSTANT_BYTES ({MAX_PUSH_CONSTANT_BYTES})",
                    desc.push_constant_bytes
                ),
            });
        }
        if !desc.push_constant_bytes.is_multiple_of(4) {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: format!(
                    "push_constant_bytes ({}) must be a multiple of 4",
                    desc.push_constant_bytes
                ),
            });
        }

        let vs = self
            .shaders
            .get(desc.vertex_shader)
            .ok_or(RhiError::InvalidHandle {
                resource_kind: "shader_module",
            })?;
        if vs.stage != ShaderStage::Vertex {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: format!(
                    "vertex_shader handle has stage {:?}, expected ShaderStage::Vertex",
                    vs.stage
                ),
            });
        }

        let fs = match desc.fragment_shader {
            Some(id) => {
                let shader = self.shaders.get(id).ok_or(RhiError::InvalidHandle {
                    resource_kind: "shader_module",
                })?;
                if shader.stage != ShaderStage::Fragment {
                    return Err(RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!(
                            "fragment_shader handle has stage {:?}, expected ShaderStage::Fragment",
                            shader.stage
                        ),
                    });
                }
                Some(shader)
            }
            None => None,
        };

        let mut stages = Vec::with_capacity(2);
        stages.push(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs.module)
                .name(vs.entry_point.as_c_str()),
        );
        let mut push_constant_stages = vk::ShaderStageFlags::VERTEX;
        if let Some(fs) = fs {
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(fs.module)
                    .name(fs.entry_point.as_c_str()),
            );
            push_constant_stages |= vk::ShaderStageFlags::FRAGMENT;
        }

        let mut vertex_bindings = Vec::with_capacity(desc.vertex_buffers.len());
        let mut vertex_attributes = Vec::new();
        for vb in &desc.vertex_buffers {
            vertex_bindings.push(vk::VertexInputBindingDescription {
                binding: vb.slot,
                stride: vb.stride,
                input_rate: map_vertex_step_mode(vb.step_mode),
            });
            for attr in &vb.attributes {
                vertex_attributes.push(vk::VertexInputAttributeDescription {
                    location: attr.location,
                    binding: vb.slot,
                    format: map_vertex_format(attr.format),
                    offset: attr.offset,
                });
            }
        }

        let vertex_input_state = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&vertex_bindings)
            .vertex_attribute_descriptions(&vertex_attributes);

        let input_assembly_state = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(map_topology(desc.topology))
            .primitive_restart_enable(false);

        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);

        let rasterization_state = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(false)
            .rasterizer_discard_enable(false)
            .polygon_mode(map_polygon_mode(desc.polygon_mode))
            .cull_mode(map_cull_mode(desc.cull_mode))
            .front_face(map_front_face(desc.front_face))
            .depth_bias_enable(false)
            .line_width(1.0);

        let multisample_state = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1)
            .sample_shading_enable(false);

        let depth_stencil_state = match desc.depth_stencil {
            Some(ds) => vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(ds.depth_test_enable)
                .depth_write_enable(ds.depth_write_enable)
                .depth_compare_op(map_compare_op(ds.depth_compare_op))
                .depth_bounds_test_enable(false)
                .stencil_test_enable(false),
            None => vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(false)
                .depth_write_enable(false),
        };

        let color_blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> = desc
            .color_targets
            .iter()
            .map(|target| match target.blend {
                Some(blend) => vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(true)
                    .src_color_blend_factor(map_blend_factor(blend.src_color))
                    .dst_color_blend_factor(map_blend_factor(blend.dst_color))
                    .color_blend_op(map_blend_op(blend.color_op))
                    .src_alpha_blend_factor(map_blend_factor(blend.src_alpha))
                    .dst_alpha_blend_factor(map_blend_factor(blend.dst_alpha))
                    .alpha_blend_op(map_blend_op(blend.alpha_op))
                    .color_write_mask(vk::ColorComponentFlags::RGBA),
                None => vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(false)
                    .color_write_mask(vk::ColorComponentFlags::RGBA),
            })
            .collect();

        let color_blend_state = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(false)
            .attachments(&color_blend_attachments);

        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let color_formats: Vec<vk::Format> = desc
            .color_targets
            .iter()
            .map(|t| map_texture_format(t.format))
            .collect();
        let depth_format = desc
            .depth_stencil
            .map(|ds| map_texture_format(ds.format))
            .unwrap_or(vk::Format::UNDEFINED);

        let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(depth_format);

        let push_constant_ranges = if desc.push_constant_bytes > 0 {
            vec![vk::PushConstantRange {
                stage_flags: push_constant_stages,
                offset: 0,
                size: desc.push_constant_bytes,
            }]
        } else {
            Vec::new()
        };

        let set_layouts: Vec<vk::DescriptorSetLayout> = self
            .bindless
            .as_ref()
            .map(|heap| vec![heap.set_layout])
            .unwrap_or_default();

        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_constant_ranges);

        // SAFETY: `self.device` is valid and `layout_info` lives for the call.
        let layout = unsafe {
            self.device
                .create_pipeline_layout(&layout_info, None)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreatePipelineLayout failed: {err}"),
                })?
        };

        let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
            .push_next(&mut rendering_info)
            .stages(&stages)
            .vertex_input_state(&vertex_input_state)
            .input_assembly_state(&input_assembly_state)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterization_state)
            .multisample_state(&multisample_state)
            .depth_stencil_state(&depth_stencil_state)
            .color_blend_state(&color_blend_state)
            .dynamic_state(&dynamic_state)
            .layout(layout)
            .render_pass(vk::RenderPass::null());

        // SAFETY: All referenced state structs and shader modules remain valid for the call.
        let handle = match unsafe {
            self.device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
        } {
            Ok(mut pipelines) => pipelines.remove(0),
            Err((_partial, err)) => {
                unsafe { self.device.destroy_pipeline_layout(layout, None) };
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateGraphicsPipelines failed: {err}"),
                });
            }
        };

        if let Some(label) = desc.label.as_deref() {
            self.set_object_name(handle, label);
            self.set_object_name(layout, &format!("{label}/layout"));
        }

        Ok(self.pipelines.insert(VulkanPipeline {
            handle,
            layout,
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            push_constant_size: desc.push_constant_bytes,
            push_constant_stages,
        }))
    }

    pub fn destroy_graphics_pipeline(&mut self, id: PipelineId) -> RhiResult<()> {
        let pipeline = self.pipelines.remove(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "pipeline",
        })?;
        self.teardown_pipeline(pipeline);
        Ok(())
    }

    pub fn create_compute_pipeline(
        &mut self,
        desc: &ComputePipelineDesc,
    ) -> RhiResult<PipelineId> {
        if desc.push_constant_bytes as usize > MAX_PUSH_CONSTANT_BYTES {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: format!(
                    "compute pipeline push_constant_bytes ({}) exceeds MAX_PUSH_CONSTANT_BYTES ({MAX_PUSH_CONSTANT_BYTES})",
                    desc.push_constant_bytes
                ),
            });
        }
        if !desc.push_constant_bytes.is_multiple_of(4) {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: format!(
                    "compute pipeline push_constant_bytes ({}) must be a multiple of 4",
                    desc.push_constant_bytes
                ),
            });
        }

        let cs = self
            .shaders
            .get(desc.compute_shader)
            .ok_or(RhiError::InvalidHandle {
                resource_kind: "shader_module",
            })?;
        if cs.stage != ShaderStage::Compute {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: format!(
                    "create_compute_pipeline compute_shader must have ShaderStage::Compute, got {:?}",
                    cs.stage
                ),
            });
        }

        let stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(cs.module)
            .name(cs.entry_point.as_c_str());

        let push_constant_stages = vk::ShaderStageFlags::COMPUTE;
        let push_constant_ranges = if desc.push_constant_bytes > 0 {
            vec![vk::PushConstantRange {
                stage_flags: push_constant_stages,
                offset: 0,
                size: desc.push_constant_bytes,
            }]
        } else {
            Vec::new()
        };

        let set_layouts: Vec<vk::DescriptorSetLayout> = self
            .bindless
            .as_ref()
            .map(|heap| vec![heap.set_layout])
            .unwrap_or_default();

        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_constant_ranges);

        // SAFETY: `self.device` is valid and `layout_info` lives for the call.
        let layout = unsafe {
            self.device
                .create_pipeline_layout(&layout_info, None)
                .map_err(|err| RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreatePipelineLayout (compute) failed: {err}"),
                })?
        };

        let pipeline_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(layout);

        // SAFETY: Shader module and pipeline layout remain valid for the call.
        let handle = match unsafe {
            self.device
                .create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
        } {
            Ok(mut pipelines) => pipelines.remove(0),
            Err((_partial, err)) => {
                unsafe { self.device.destroy_pipeline_layout(layout, None) };
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkCreateComputePipelines failed: {err}"),
                });
            }
        };

        if let Some(label) = desc.label.as_deref() {
            self.set_object_name(handle, label);
            self.set_object_name(layout, &format!("{label}/layout"));
        }

        Ok(self.pipelines.insert(VulkanPipeline {
            handle,
            layout,
            bind_point: vk::PipelineBindPoint::COMPUTE,
            push_constant_size: desc.push_constant_bytes,
            push_constant_stages,
        }))
    }

    pub fn destroy_compute_pipeline(&mut self, id: PipelineId) -> RhiResult<()> {
        let pipeline = self.pipelines.remove(id).ok_or(RhiError::InvalidHandle {
            resource_kind: "pipeline",
        })?;
        self.teardown_pipeline(pipeline);
        Ok(())
    }

    fn teardown_pipeline(&self, pipeline: VulkanPipeline) {
        // SAFETY: Pipeline is no longer referenced by caller handles; resources belong to `self.device`.
        unsafe {
            self.device.destroy_pipeline(pipeline.handle, None);
            self.device.destroy_pipeline_layout(pipeline.layout, None);
        }
    }

    pub fn create_timeline_fence(&mut self, initial_value: u64) -> RhiResult<FenceId> {
        Ok(self.fences.insert(VulkanFence::CpuTracked(initial_value)))
    }

    pub fn supports_external_semaphore_win32(&self) -> bool {
        #[cfg(target_os = "windows")]
        {
            self.external_semaphore_win32.is_some()
        }
        #[cfg(not(target_os = "windows"))]
        {
            false
        }
    }

    pub fn import_shared_timeline_fence(
        &mut self,
        initial_value: u64,
        handle: ExternalSemaphoreHandle,
    ) -> RhiResult<FenceId> {
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (initial_value, handle);
            Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: "Win32 external semaphore import is only supported on Windows".to_string(),
            })
        }

        #[cfg(target_os = "windows")]
        {
            let ext_loader =
                self.external_semaphore_win32
                    .as_ref()
                    .ok_or_else(|| RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message:
                            "VK_KHR_external_semaphore_win32 is not enabled on this VulkanDevice"
                                .to_string(),
                    })?;

            let ExternalSemaphoreHandle::Win32D3d12FenceNtHandle(raw_handle) = handle;
            if raw_handle == 0 {
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: "Win32D3d12FenceNtHandle must be non-null".to_string(),
                });
            }

            let mut type_info = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(initial_value);
            let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);

            let semaphore = unsafe {
                self.device
                    .create_semaphore(&create_info, None)
                    .map_err(|err| RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!("vkCreateSemaphore (timeline) failed: {err}"),
                    })?
            };

            let import_info = vk::ImportSemaphoreWin32HandleInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::D3D12_FENCE)
                .handle(raw_handle as vk::HANDLE);

            if let Err(err) = unsafe { ext_loader.import_semaphore_win32_handle(&import_info) } {
                unsafe { self.device.destroy_semaphore(semaphore, None) };
                return Err(RhiError::ApiError {
                    backend: Backend::Vulkan,
                    message: format!("vkImportSemaphoreWin32HandleKHR failed: {err}"),
                });
            }

            Ok(self.fences.insert(VulkanFence::ExternalTimeline {
                semaphore,
                last_signaled: initial_value,
            }))
        }
    }

    pub fn destroy_fence(&mut self, fence: FenceId) -> RhiResult<()> {
        let removed = self.fences.remove(fence).ok_or(RhiError::InvalidHandle {
            resource_kind: "fence",
        })?;
        if let VulkanFence::ExternalTimeline { semaphore, .. } = removed {
            unsafe {
                self.device.destroy_semaphore(semaphore, None);
            }
        }
        Ok(())
    }

    pub fn fence_value(&self, fence: FenceId) -> RhiResult<u64> {
        match self.fences.get(fence) {
            Some(VulkanFence::CpuTracked(v)) => Ok(*v),
            Some(VulkanFence::ExternalTimeline { semaphore, .. }) => unsafe {
                self.device
                    .get_semaphore_counter_value(*semaphore)
                    .map_err(|err| RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!("vkGetSemaphoreCounterValue failed: {err}"),
                    })
            },
            None => Err(RhiError::InvalidHandle {
                resource_kind: "fence",
            }),
        }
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

    #[cfg(test)]
    pub fn submit(
        &mut self,
        command_buffers: &[CommandBuffer],
        signal_fence: Option<(FenceId, u64)>,
    ) -> RhiResult<u64> {
        self.submit_with_external_sync(command_buffers, signal_fence, None, None)
    }

    pub fn submit_with_external_sync(
        &mut self,
        command_buffers: &[CommandBuffer],
        signal_fence: Option<(FenceId, u64)>,
        external_wait: Option<(FenceId, u64)>,
        external_signal: Option<(FenceId, u64)>,
    ) -> RhiResult<u64> {
        let ext_wait_sem = match external_wait {
            Some((id, val)) => match self.fences.get(id) {
                Some(VulkanFence::ExternalTimeline { semaphore, .. }) => Some((*semaphore, val)),
                Some(_) => {
                    return Err(RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: "external_wait fence is not an ExternalTimeline semaphore"
                            .to_string(),
                    });
                }
                None => {
                    return Err(RhiError::InvalidHandle {
                        resource_kind: "fence",
                    });
                }
            },
            None => None,
        };

        let ext_signal_sem = match external_signal {
            Some((id, val)) => match self.fences.get(id) {
                Some(VulkanFence::ExternalTimeline { semaphore, .. }) => Some((*semaphore, val)),
                Some(_) => {
                    return Err(RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: "external_signal fence is not an ExternalTimeline semaphore"
                            .to_string(),
                    });
                }
                None => {
                    return Err(RhiError::InvalidHandle {
                        resource_kind: "fence",
                    });
                }
            },
            None => None,
        };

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

                self.record_vk_commands(command_buffers)?;

                self.device
                    .end_command_buffer(self.primary_cmd_buffer)
                    .map_err(|err| RhiError::ApiError {
                        backend: Backend::Vulkan,
                        message: format!("vkEndCommandBuffer failed: {err}"),
                    })?;

                let cmd_bufs = [self.primary_cmd_buffer];
                let mut wait_sems: Vec<vk::Semaphore> = Vec::with_capacity(2);
                let mut wait_stages: Vec<vk::PipelineStageFlags> = Vec::with_capacity(2);
                let mut wait_values: Vec<u64> = Vec::with_capacity(2);
                let mut signal_sems: Vec<vk::Semaphore> = Vec::with_capacity(2);
                let mut signal_values: Vec<u64> = Vec::with_capacity(2);

                if let Some(frame) = active_frame {
                    wait_sems.push(frame.wait_semaphore);
                    wait_stages.push(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT);
                    wait_values.push(0);
                    signal_sems.push(frame.signal_semaphore);
                    signal_values.push(0);
                }
                if let Some((sem, val)) = ext_wait_sem {
                    wait_sems.push(sem);
                    wait_stages.push(vk::PipelineStageFlags::ALL_COMMANDS);
                    wait_values.push(val);
                }
                if let Some((sem, val)) = ext_signal_sem {
                    signal_sems.push(sem);
                    signal_values.push(val);
                }

                let has_timeline = ext_wait_sem.is_some() || ext_signal_sem.is_some();
                let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&wait_values)
                    .signal_semaphore_values(&signal_values);

                let mut submit_info = vk::SubmitInfo::default().command_buffers(&cmd_bufs);
                if !wait_sems.is_empty() {
                    submit_info = submit_info
                        .wait_semaphores(&wait_sems)
                        .wait_dst_stage_mask(&wait_stages);
                }
                if !signal_sems.is_empty() {
                    submit_info = submit_info.signal_semaphores(&signal_sems);
                }
                if has_timeline {
                    submit_info = submit_info.push_next(&mut timeline_info);
                }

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
            match slot {
                VulkanFence::CpuTracked(v) => *v = value,
                VulkanFence::ExternalTimeline { last_signaled, .. } => *last_signaled = value,
            }
        }
        if let Some((fence_id, value)) = external_signal
            && let Some(VulkanFence::ExternalTimeline { last_signaled, .. }) =
                self.fences.get_mut(fence_id)
        {
            *last_signaled = value;
        }
        Ok(self.submission_serial)
    }

    unsafe fn record_vk_commands(&self, command_buffers: &[CommandBuffer]) -> RhiResult<()> {
        let mut active_dynamic_rendering = false;
        let mut active_render_pass_label = false;
        let mut active_compute_pass = false;
        let mut bound_pipeline: Option<(vk::PipelineLayout, u32, vk::ShaderStageFlags)> = None;
        let mut bound_compute_pipeline: Option<(vk::PipelineLayout, u32, vk::ShaderStageFlags)> =
            None;
        let mut bindless_bound = false;
        let mut compute_bindless_bound = false;

        for cb in command_buffers {
            for cmd in cb.recorded_commands() {
                match cmd {
                    RecordedCommand::PipelineBarriers(batch) => {
                        for buf_barrier in &batch.buffers {
                            if let Some(buf) = self.buffers.get(buf_barrier.buffer) {
                                let (_, src_access, src_stage) =
                                    map_resource_state(buf_barrier.before);
                                let (_, dst_access, dst_stage) =
                                    map_resource_state(buf_barrier.after);

                                let barrier = vk::BufferMemoryBarrier::default()
                                    .src_access_mask(src_access)
                                    .dst_access_mask(dst_access)
                                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                    .buffer(buf.handle)
                                    .offset(0)
                                    .size(vk::WHOLE_SIZE);

                                unsafe {
                                    self.device.cmd_pipeline_barrier(
                                        self.primary_cmd_buffer,
                                        src_stage,
                                        dst_stage,
                                        vk::DependencyFlags::empty(),
                                        &[],
                                        &[barrier],
                                        &[],
                                    );
                                }
                            }
                        }

                        for tex_barrier in &batch.textures {
                            if let Some(tex) = self.textures.get(tex_barrier.texture) {
                                let (old_layout, src_access, src_stage) =
                                    map_resource_state(tex_barrier.before);
                                let (new_layout, dst_access, dst_stage) =
                                    map_resource_state(tex_barrier.after);

                                let (base_mip_level, level_count, base_array_layer, layer_count) =
                                    match tex_barrier.subresource_range {
                                        Some(range) => {
                                            let mip_end = range
                                                .base_mip_level
                                                .checked_add(range.mip_level_count);
                                            let layer_end = range
                                                .base_array_layer
                                                .checked_add(range.array_layer_count);
                                            if range.mip_level_count == 0
                                                || range.array_layer_count == 0
                                                || mip_end.is_none_or(|end| end > tex.mip_levels())
                                                || layer_end
                                                    .is_none_or(|end| end > tex.array_layers())
                                            {
                                                return Err(RhiError::ApiError {
                                                    backend: Backend::Vulkan,
                                                    message: format!(
                                                        "texture barrier subresource range (mips {}+{}, layers {}+{}) exceeds texture bounds ({} mips, {} layers)",
                                                        range.base_mip_level,
                                                        range.mip_level_count,
                                                        range.base_array_layer,
                                                        range.array_layer_count,
                                                        tex.mip_levels(),
                                                        tex.array_layers(),
                                                    ),
                                                });
                                            }
                                            (
                                                range.base_mip_level,
                                                range.mip_level_count,
                                                range.base_array_layer,
                                                range.array_layer_count,
                                            )
                                        }
                                        None => (0, tex.mip_levels(), 0, tex.array_layers()),
                                    };

                                let (src_queue_family, dst_queue_family) =
                                    if tex_barrier.after == ResourceState::ExternalRead {
                                        (self.primary_queue_family, vk::QUEUE_FAMILY_EXTERNAL)
                                    } else if tex_barrier.before == ResourceState::ExternalRead {
                                        (vk::QUEUE_FAMILY_EXTERNAL, self.primary_queue_family)
                                    } else {
                                        (vk::QUEUE_FAMILY_IGNORED, vk::QUEUE_FAMILY_IGNORED)
                                    };

                                let img_barrier = vk::ImageMemoryBarrier::default()
                                    .old_layout(old_layout)
                                    .new_layout(new_layout)
                                    .src_queue_family_index(src_queue_family)
                                    .dst_queue_family_index(dst_queue_family)
                                    .image(tex.image())
                                    .src_access_mask(src_access)
                                    .dst_access_mask(dst_access)
                                    .subresource_range(vk::ImageSubresourceRange {
                                        aspect_mask: tex.aspect(),
                                        base_mip_level,
                                        level_count,
                                        base_array_layer,
                                        layer_count,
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
                        bindless_bound = false;
                        if let Some(label) = desc.label.as_deref() {
                            active_render_pass_label =
                                self.begin_cmd_label(label, [0.2, 0.6, 0.9, 1.0]);
                        }
                        let mut vk_attachments = Vec::new();
                        let mut render_extent = vk::Extent2D {
                            width: 0,
                            height: 0,
                        };
                        let mut fallback_clears = Vec::new();

                        for color in &desc.color_attachments {
                            if let Some(tex) = self.textures.get(color.texture) {
                                render_extent = tex.extent();
                                let (load_op, clear_value) = match color.load_op {
                                    LoadOp::Load => {
                                        (vk::AttachmentLoadOp::LOAD, vk::ClearValue::default())
                                    }
                                    LoadOp::DontCare => {
                                        (vk::AttachmentLoadOp::DONT_CARE, vk::ClearValue::default())
                                    }
                                    LoadOp::Clear(rgba) => {
                                        let is_uint = tex.format().is_some_and(TextureFormat::is_uint);
                                        let color = if is_uint {
                                            vk::ClearColorValue {
                                                uint32: rgba.map(|v| v.max(0.0) as u32),
                                            }
                                        } else {
                                            vk::ClearColorValue { float32: rgba }
                                        };
                                        fallback_clears.push((tex.image(), color));
                                        (
                                            vk::AttachmentLoadOp::CLEAR,
                                            vk::ClearValue { color },
                                        )
                                    }
                                };
                                let store_op = match color.store_op {
                                    StoreOp::Store => vk::AttachmentStoreOp::STORE,
                                    StoreOp::DontCare => vk::AttachmentStoreOp::DONT_CARE,
                                };
                                vk_attachments.push(
                                    vk::RenderingAttachmentInfo::default()
                                        .image_view(tex.view())
                                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                        .load_op(load_op)
                                        .store_op(store_op)
                                        .clear_value(clear_value),
                                );
                            }
                        }

                        let vk_depth_attachment = desc.depth_attachment.as_ref().and_then(|depth| {
                            let tex = self.textures.get(depth.texture)?;
                            if render_extent.width == 0 || render_extent.height == 0 {
                                render_extent = tex.extent();
                            }
                            let (load_op, clear_value) = match depth.load_op {
                                LoadOp::Load => {
                                    (vk::AttachmentLoadOp::LOAD, vk::ClearValue::default())
                                }
                                LoadOp::DontCare => {
                                    (vk::AttachmentLoadOp::DONT_CARE, vk::ClearValue::default())
                                }
                                LoadOp::Clear(depth_val) => (
                                    vk::AttachmentLoadOp::CLEAR,
                                    vk::ClearValue {
                                        depth_stencil: vk::ClearDepthStencilValue {
                                            depth: depth_val,
                                            stencil: 0,
                                        },
                                    },
                                ),
                            };
                            let store_op = match depth.store_op {
                                StoreOp::Store => vk::AttachmentStoreOp::STORE,
                                StoreOp::DontCare => vk::AttachmentStoreOp::DONT_CARE,
                            };
                            let depth_layout = if depth.read_only {
                                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                            } else {
                                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                            };
                            Some(
                                vk::RenderingAttachmentInfo::default()
                                    .image_view(tex.view())
                                    .image_layout(depth_layout)
                                    .load_op(load_op)
                                    .store_op(store_op)
                                    .clear_value(clear_value),
                            )
                        });

                        let has_attachments =
                            !vk_attachments.is_empty() || vk_depth_attachment.is_some();

                        if has_attachments && render_extent.width > 0 && render_extent.height > 0 {
                            if self.supports_dynamic_rendering {
                                let mut rendering_info = vk::RenderingInfo::default()
                                    .render_area(vk::Rect2D {
                                        offset: vk::Offset2D { x: 0, y: 0 },
                                        extent: render_extent,
                                    })
                                    .layer_count(1)
                                    .color_attachments(&vk_attachments);
                                if let Some(ref depth_info) = vk_depth_attachment {
                                    rendering_info = rendering_info.depth_attachment(depth_info);
                                }
                                unsafe {
                                    self.device.cmd_begin_rendering(
                                        self.primary_cmd_buffer,
                                        &rendering_info,
                                    );
                                }
                                active_dynamic_rendering = true;
                            } else {
                                for (image, clear_color) in fallback_clears {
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
                                            &clear_color,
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
                    RecordedCommand::SetPipeline(pipeline_id) => {
                        let pipe = self
                            .pipelines
                            .get(*pipeline_id)
                            .ok_or(RhiError::InvalidHandle {
                                resource_kind: "pipeline",
                            })?;
                        if active_dynamic_rendering {
                            if pipe.bind_point != vk::PipelineBindPoint::GRAPHICS {
                                return Err(RhiError::ApiError {
                                    backend: Backend::Vulkan,
                                    message: "attempted to bind a non-graphics pipeline inside a render pass"
                                        .to_string(),
                                });
                            }
                            unsafe {
                                self.device.cmd_bind_pipeline(
                                    self.primary_cmd_buffer,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    pipe.handle,
                                );
                            }
                            if !bindless_bound
                                && let Some(heap) = &self.bindless
                            {
                                // SAFETY: Set 0 matches `heap.set_layout` on every pipeline layout.
                                unsafe {
                                    self.device.cmd_bind_descriptor_sets(
                                        self.primary_cmd_buffer,
                                        vk::PipelineBindPoint::GRAPHICS,
                                        pipe.layout,
                                        0,
                                        &[heap.descriptor_set],
                                        &[],
                                    );
                                }
                                bindless_bound = true;
                            }
                            bound_pipeline = Some((
                                pipe.layout,
                                pipe.push_constant_size,
                                pipe.push_constant_stages,
                            ));
                        } else if active_compute_pass {
                            if pipe.bind_point != vk::PipelineBindPoint::COMPUTE {
                                return Err(RhiError::ApiError {
                                    backend: Backend::Vulkan,
                                    message: "attempted to bind a non-compute pipeline inside a compute pass"
                                        .to_string(),
                                });
                            }
                            unsafe {
                                self.device.cmd_bind_pipeline(
                                    self.primary_cmd_buffer,
                                    vk::PipelineBindPoint::COMPUTE,
                                    pipe.handle,
                                );
                            }
                            if !compute_bindless_bound
                                && let Some(heap) = &self.bindless
                            {
                                // SAFETY: Set 0 matches `heap.set_layout` on every pipeline layout.
                                unsafe {
                                    self.device.cmd_bind_descriptor_sets(
                                        self.primary_cmd_buffer,
                                        vk::PipelineBindPoint::COMPUTE,
                                        pipe.layout,
                                        0,
                                        &[heap.descriptor_set],
                                        &[],
                                    );
                                }
                                compute_bindless_bound = true;
                            }
                            bound_compute_pipeline = Some((
                                pipe.layout,
                                pipe.push_constant_size,
                                pipe.push_constant_stages,
                            ));
                        }
                    }
                    RecordedCommand::SetPushConstants(pc) => {
                        let active_binding = if active_dynamic_rendering {
                            Some(bound_pipeline)
                        } else if active_compute_pass {
                            Some(bound_compute_pipeline)
                        } else {
                            None
                        };
                        if let Some(binding) = active_binding
                            && !pc.is_empty()
                        {
                            let (layout, max_size, stages) =
                                binding.ok_or_else(|| RhiError::ApiError {
                                    backend: Backend::Vulkan,
                                    message: "set_push_constants called without a bound pipeline"
                                        .to_string(),
                                })?;
                            if pc.len() > max_size as usize {
                                return Err(RhiError::ApiError {
                                    backend: Backend::Vulkan,
                                    message: format!(
                                        "push constants length ({}) exceeds pipeline layout limit ({max_size})",
                                        pc.len()
                                    ),
                                });
                            }
                            if !pc.len().is_multiple_of(4) {
                                return Err(RhiError::ApiError {
                                    backend: Backend::Vulkan,
                                    message: format!(
                                        "push constants length ({}) must be a multiple of 4",
                                        pc.len()
                                    ),
                                });
                            }
                            unsafe {
                                self.device.cmd_push_constants(
                                    self.primary_cmd_buffer,
                                    layout,
                                    stages,
                                    0,
                                    pc.as_slice(),
                                );
                            }
                        }
                    }
                    RecordedCommand::BindVertexBuffer {
                        slot,
                        buffer,
                        offset,
                    } => {
                        let buf = self.buffers.get(*buffer).ok_or(RhiError::InvalidHandle {
                            resource_kind: "buffer",
                        })?;
                        if active_dynamic_rendering {
                            unsafe {
                                self.device.cmd_bind_vertex_buffers(
                                    self.primary_cmd_buffer,
                                    *slot,
                                    &[buf.handle],
                                    &[*offset],
                                );
                            }
                        }
                    }
                    RecordedCommand::BindIndexBuffer {
                        buffer,
                        offset,
                        format,
                    } => {
                        let buf = self.buffers.get(*buffer).ok_or(RhiError::InvalidHandle {
                            resource_kind: "buffer",
                        })?;
                        if active_dynamic_rendering {
                            let index_type = match format {
                                IndexFormat::Uint16 => vk::IndexType::UINT16,
                                IndexFormat::Uint32 => vk::IndexType::UINT32,
                            };
                            unsafe {
                                self.device.cmd_bind_index_buffer(
                                    self.primary_cmd_buffer,
                                    buf.handle,
                                    *offset,
                                    index_type,
                                );
                            }
                        }
                    }
                    RecordedCommand::Draw {
                        vertex_count,
                        instance_count,
                        first_vertex,
                        first_instance,
                    } => {
                        if active_dynamic_rendering {
                            unsafe {
                                self.device.cmd_draw(
                                    self.primary_cmd_buffer,
                                    *vertex_count,
                                    *instance_count,
                                    *first_vertex,
                                    *first_instance,
                                );
                            }
                        }
                    }
                    RecordedCommand::DrawIndexed {
                        index_count,
                        instance_count,
                        first_index,
                        vertex_offset,
                        first_instance,
                    } => {
                        if active_dynamic_rendering {
                            unsafe {
                                self.device.cmd_draw_indexed(
                                    self.primary_cmd_buffer,
                                    *index_count,
                                    *instance_count,
                                    *first_index,
                                    *vertex_offset,
                                    *first_instance,
                                );
                            }
                        }
                    }
                    RecordedCommand::DrawIndirect {
                        buffer,
                        offset,
                        draw_count,
                        stride,
                    } => {
                        let buf = self.buffers.get(*buffer).ok_or(RhiError::InvalidHandle {
                            resource_kind: "buffer",
                        })?;
                        if active_dynamic_rendering {
                            unsafe {
                                self.device.cmd_draw_indirect(
                                    self.primary_cmd_buffer,
                                    buf.handle,
                                    *offset,
                                    *draw_count,
                                    *stride,
                                );
                            }
                        }
                    }
                    RecordedCommand::DrawIndexedIndirect {
                        buffer,
                        offset,
                        draw_count,
                        stride,
                    } => {
                        let buf = self.buffers.get(*buffer).ok_or(RhiError::InvalidHandle {
                            resource_kind: "buffer",
                        })?;
                        if active_dynamic_rendering {
                            unsafe {
                                self.device.cmd_draw_indexed_indirect(
                                    self.primary_cmd_buffer,
                                    buf.handle,
                                    *offset,
                                    *draw_count,
                                    *stride,
                                );
                            }
                        }
                    }
                    RecordedCommand::CopyBuffer {
                        src,
                        dst,
                        src_offset,
                        dst_offset,
                        size_bytes,
                    } => {
                        let src_buf = self.buffers.get(*src).ok_or(RhiError::InvalidHandle {
                            resource_kind: "buffer",
                        })?;
                        let dst_buf = self.buffers.get(*dst).ok_or(RhiError::InvalidHandle {
                            resource_kind: "buffer",
                        })?;
                        let src_end = src_offset.checked_add(*size_bytes).ok_or_else(|| {
                            RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: "copy_buffer src_offset + size_bytes overflow".to_string(),
                            }
                        })?;
                        let dst_end = dst_offset.checked_add(*size_bytes).ok_or_else(|| {
                            RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: "copy_buffer dst_offset + size_bytes overflow".to_string(),
                            }
                        })?;
                        if src_end > src_buf.desc.size_bytes || dst_end > dst_buf.desc.size_bytes {
                            return Err(RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: format!(
                                    "copy_buffer out of bounds (src [{}..{}] of {}, dst [{}..{}] of {})",
                                    src_offset,
                                    src_end,
                                    src_buf.desc.size_bytes,
                                    dst_offset,
                                    dst_end,
                                    dst_buf.desc.size_bytes
                                ),
                            });
                        }
                        if *size_bytes > 0 {
                            let region = vk::BufferCopy {
                                src_offset: *src_offset,
                                dst_offset: *dst_offset,
                                size: *size_bytes,
                            };
                            unsafe {
                                self.device.cmd_copy_buffer(
                                    self.primary_cmd_buffer,
                                    src_buf.handle,
                                    dst_buf.handle,
                                    &[region],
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
                        if active_render_pass_label {
                            self.end_cmd_label();
                            active_render_pass_label = false;
                        }
                        bound_pipeline = None;
                        bindless_bound = false;
                    }
                    RecordedCommand::CopyBufferToTexture { src, dst, region } => {
                        let src_buf = self.buffers.get(*src).ok_or(RhiError::InvalidHandle {
                            resource_kind: "buffer",
                        })?;
                        let dst_tex = self.textures.get(*dst).ok_or(RhiError::InvalidHandle {
                            resource_kind: "texture",
                        })?;
                        let dst_format = dst_tex.format().ok_or_else(|| RhiError::ApiError {
                            backend: Backend::Vulkan,
                            message: "copy_buffer_to_texture cannot target a swapchain image"
                                .to_string(),
                        })?;

                        if region.layer_count == 0
                            || region.texture_extent[0] == 0
                            || region.texture_extent[1] == 0
                            || region.texture_extent[2] == 0
                        {
                            return Err(RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message:
                                    "copy_buffer_to_texture extent and layer_count must be non-zero"
                                        .to_string(),
                            });
                        }

                        if region.mip_level >= dst_tex.mip_levels() {
                            return Err(RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: format!(
                                    "copy_buffer_to_texture mip_level ({}) >= texture mip_levels ({})",
                                    region.mip_level,
                                    dst_tex.mip_levels()
                                ),
                            });
                        }

                        let layer_end = region
                            .base_array_layer
                            .checked_add(region.layer_count)
                            .ok_or_else(|| RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: "copy_buffer_to_texture array layer overflow".to_string(),
                            })?;
                        if layer_end > dst_tex.array_layers() {
                            return Err(RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: format!(
                                    "copy_buffer_to_texture layers [{}..{}) exceed texture array_layers ({})",
                                    region.base_array_layer,
                                    layer_end,
                                    dst_tex.array_layers()
                                ),
                            });
                        }

                        let (mip_w, mip_h) = dst_tex.mip_extent(region.mip_level);
                        let end_x = region.texture_offset[0].checked_add(region.texture_extent[0]);
                        let end_y = region.texture_offset[1].checked_add(region.texture_extent[1]);
                        let end_z = region.texture_offset[2].checked_add(region.texture_extent[2]);
                        if end_x.is_none_or(|x| x > mip_w)
                            || end_y.is_none_or(|y| y > mip_h)
                            || end_z.is_none_or(|z| z > 1)
                        {
                            return Err(RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: format!(
                                    "copy_buffer_to_texture region ({:?} + {:?}) exceeds mip {} extent ({}x{}x1)",
                                    region.texture_offset,
                                    region.texture_extent,
                                    region.mip_level,
                                    mip_w,
                                    mip_h
                                ),
                            });
                        }

                        let row_texels = if region.buffer_row_length == 0 {
                            region.texture_extent[0]
                        } else {
                            if region.buffer_row_length < region.texture_extent[0] {
                                return Err(RhiError::ApiError {
                                    backend: Backend::Vulkan,
                                    message: format!(
                                        "copy_buffer_to_texture buffer_row_length ({}) < texture_extent[0] ({})",
                                        region.buffer_row_length, region.texture_extent[0]
                                    ),
                                });
                            }
                            region.buffer_row_length
                        };
                        let image_rows = if region.buffer_image_height == 0 {
                            region.texture_extent[1]
                        } else {
                            if region.buffer_image_height < region.texture_extent[1] {
                                return Err(RhiError::ApiError {
                                    backend: Backend::Vulkan,
                                    message: format!(
                                        "copy_buffer_to_texture buffer_image_height ({}) < texture_extent[1] ({})",
                                        region.buffer_image_height, region.texture_extent[1]
                                    ),
                                });
                            }
                            region.buffer_image_height
                        };

                        let required_bytes = dst_format
                            .mip_byte_size(row_texels, image_rows)
                            .and_then(|v| v.checked_mul(u64::from(region.texture_extent[2])))
                            .and_then(|v| v.checked_mul(u64::from(region.layer_count)))
                            .ok_or_else(|| RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: "copy_buffer_to_texture byte size overflow".to_string(),
                            })?;
                        let src_end = region
                            .buffer_offset
                            .checked_add(required_bytes)
                            .ok_or_else(|| RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: "copy_buffer_to_texture buffer_offset + size overflow"
                                    .to_string(),
                            })?;
                        if src_end > src_buf.desc.size_bytes {
                            return Err(RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: format!(
                                    "copy_buffer_to_texture out of bounds (src [{}..{}] exceeds buffer size {})",
                                    region.buffer_offset, src_end, src_buf.desc.size_bytes
                                ),
                            });
                        }

                        let vk_region = vk::BufferImageCopy {
                            buffer_offset: region.buffer_offset,
                            buffer_row_length: region.buffer_row_length,
                            buffer_image_height: region.buffer_image_height,
                            image_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: dst_tex.aspect(),
                                mip_level: region.mip_level,
                                base_array_layer: region.base_array_layer,
                                layer_count: region.layer_count,
                            },
                            image_offset: vk::Offset3D {
                                x: region.texture_offset[0] as i32,
                                y: region.texture_offset[1] as i32,
                                z: region.texture_offset[2] as i32,
                            },
                            image_extent: vk::Extent3D {
                                width: region.texture_extent[0],
                                height: region.texture_extent[1],
                                depth: region.texture_extent[2],
                            },
                        };

                        // SAFETY: Validated buffer/image handles and subresource bounds; caller transitions image to CopyDst.
                        unsafe {
                            self.device.cmd_copy_buffer_to_image(
                                self.primary_cmd_buffer,
                                src_buf.handle,
                                dst_tex.image(),
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                &[vk_region],
                            );
                        }
                    }
                    RecordedCommand::CopyTextureToBuffer { src, dst, region } => {
                        let src_tex = self.textures.get(*src).ok_or(RhiError::InvalidHandle {
                            resource_kind: "texture",
                        })?;
                        let dst_buf = self.buffers.get(*dst).ok_or(RhiError::InvalidHandle {
                            resource_kind: "buffer",
                        })?;
                        let src_format = src_tex.format().ok_or_else(|| RhiError::ApiError {
                            backend: Backend::Vulkan,
                            message: "copy_texture_to_buffer cannot read from a swapchain image"
                                .to_string(),
                        })?;

                        if region.layer_count == 0
                            || region.texture_extent[0] == 0
                            || region.texture_extent[1] == 0
                            || region.texture_extent[2] == 0
                        {
                            return Err(RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message:
                                    "copy_texture_to_buffer extent and layer_count must be non-zero"
                                        .to_string(),
                            });
                        }

                        if region.mip_level >= src_tex.mip_levels() {
                            return Err(RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: format!(
                                    "copy_texture_to_buffer mip_level ({}) >= texture mip_levels ({})",
                                    region.mip_level,
                                    src_tex.mip_levels()
                                ),
                            });
                        }

                        let layer_end = region
                            .base_array_layer
                            .checked_add(region.layer_count)
                            .ok_or_else(|| RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: "copy_texture_to_buffer array layer overflow".to_string(),
                            })?;
                        if layer_end > src_tex.array_layers() {
                            return Err(RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: format!(
                                    "copy_texture_to_buffer layers [{}..{}) exceed texture array_layers ({})",
                                    region.base_array_layer,
                                    layer_end,
                                    src_tex.array_layers()
                                ),
                            });
                        }

                        let (mip_w, mip_h) = src_tex.mip_extent(region.mip_level);
                        let end_x = region.texture_offset[0].checked_add(region.texture_extent[0]);
                        let end_y = region.texture_offset[1].checked_add(region.texture_extent[1]);
                        let end_z = region.texture_offset[2].checked_add(region.texture_extent[2]);
                        if end_x.is_none_or(|x| x > mip_w)
                            || end_y.is_none_or(|y| y > mip_h)
                            || end_z.is_none_or(|z| z > 1)
                        {
                            return Err(RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: format!(
                                    "copy_texture_to_buffer region ({:?} + {:?}) exceeds mip {} extent ({}x{}x1)",
                                    region.texture_offset,
                                    region.texture_extent,
                                    region.mip_level,
                                    mip_w,
                                    mip_h
                                ),
                            });
                        }

                        let row_texels = if region.buffer_row_length == 0 {
                            region.texture_extent[0]
                        } else {
                            if region.buffer_row_length < region.texture_extent[0] {
                                return Err(RhiError::ApiError {
                                    backend: Backend::Vulkan,
                                    message: format!(
                                        "copy_texture_to_buffer buffer_row_length ({}) < texture_extent[0] ({})",
                                        region.buffer_row_length, region.texture_extent[0]
                                    ),
                                });
                            }
                            region.buffer_row_length
                        };
                        let image_rows = if region.buffer_image_height == 0 {
                            region.texture_extent[1]
                        } else {
                            if region.buffer_image_height < region.texture_extent[1] {
                                return Err(RhiError::ApiError {
                                    backend: Backend::Vulkan,
                                    message: format!(
                                        "copy_texture_to_buffer buffer_image_height ({}) < texture_extent[1] ({})",
                                        region.buffer_image_height, region.texture_extent[1]
                                    ),
                                });
                            }
                            region.buffer_image_height
                        };

                        let required_bytes = src_format
                            .mip_byte_size(row_texels, image_rows)
                            .and_then(|v| v.checked_mul(u64::from(region.texture_extent[2])))
                            .and_then(|v| v.checked_mul(u64::from(region.layer_count)))
                            .ok_or_else(|| RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: "copy_texture_to_buffer byte size overflow".to_string(),
                            })?;
                        let dst_end = region
                            .buffer_offset
                            .checked_add(required_bytes)
                            .ok_or_else(|| RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: "copy_texture_to_buffer buffer_offset + size overflow"
                                    .to_string(),
                            })?;
                        if dst_end > dst_buf.desc.size_bytes {
                            return Err(RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: format!(
                                    "copy_texture_to_buffer out of bounds (dst [{}..{}] exceeds buffer size {})",
                                    region.buffer_offset, dst_end, dst_buf.desc.size_bytes
                                ),
                            });
                        }

                        let vk_region = vk::BufferImageCopy {
                            buffer_offset: region.buffer_offset,
                            buffer_row_length: region.buffer_row_length,
                            buffer_image_height: region.buffer_image_height,
                            image_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: src_tex.aspect(),
                                mip_level: region.mip_level,
                                base_array_layer: region.base_array_layer,
                                layer_count: region.layer_count,
                            },
                            image_offset: vk::Offset3D {
                                x: region.texture_offset[0] as i32,
                                y: region.texture_offset[1] as i32,
                                z: region.texture_offset[2] as i32,
                            },
                            image_extent: vk::Extent3D {
                                width: region.texture_extent[0],
                                height: region.texture_extent[1],
                                depth: region.texture_extent[2],
                            },
                        };

                        // SAFETY: Validated image/buffer handles and subresource bounds; caller transitions image to CopySrc.
                        unsafe {
                            self.device.cmd_copy_image_to_buffer(
                                self.primary_cmd_buffer,
                                src_tex.image(),
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                dst_buf.handle,
                                &[vk_region],
                            );
                        }
                    }
                    RecordedCommand::BlitTexture {
                        src,
                        dst,
                        region,
                        filter,
                    } => {
                        let src_tex = self.textures.get(*src).ok_or(RhiError::InvalidHandle {
                            resource_kind: "texture",
                        })?;
                        let dst_tex = self.textures.get(*dst).ok_or(RhiError::InvalidHandle {
                            resource_kind: "texture",
                        })?;

                        if region.layer_count == 0 {
                            return Err(RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: "blit_texture layer_count must be greater than 0"
                                    .to_string(),
                            });
                        }

                        if region.src_mip_level >= src_tex.mip_levels()
                            || region.dst_mip_level >= dst_tex.mip_levels()
                        {
                            return Err(RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: format!(
                                    "blit_texture mip levels (src {} of {}, dst {} of {}) out of bounds",
                                    region.src_mip_level,
                                    src_tex.mip_levels(),
                                    region.dst_mip_level,
                                    dst_tex.mip_levels()
                                ),
                            });
                        }

                        let src_layer_end = region.src_base_array_layer.checked_add(region.layer_count);
                        let dst_layer_end = region.dst_base_array_layer.checked_add(region.layer_count);
                        if src_layer_end.is_none_or(|e| e > src_tex.array_layers())
                            || dst_layer_end.is_none_or(|e| e > dst_tex.array_layers())
                        {
                            return Err(RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: "blit_texture array layer range out of bounds".to_string(),
                            });
                        }

                        let (src_w, src_h) = src_tex.mip_extent(region.src_mip_level);
                        let (dst_w, dst_h) = dst_tex.mip_extent(region.dst_mip_level);
                        validate_blit_offsets("src", region.src_offsets, src_w, src_h)?;
                        validate_blit_offsets("dst", region.dst_offsets, dst_w, dst_h)?;

                        if *filter == FilterMode::Linear
                            && let Some(src_fmt) = src_tex.format()
                            && !self.linear_blit_formats.contains(&src_fmt)
                        {
                            return Err(RhiError::ApiError {
                                backend: Backend::Vulkan,
                                message: format!(
                                    "blit_texture with FilterMode::Linear is not supported for format {src_fmt:?} on this Vulkan adapter"
                                ),
                            });
                        }

                        let vk_region = vk::ImageBlit {
                            src_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: src_tex.aspect(),
                                mip_level: region.src_mip_level,
                                base_array_layer: region.src_base_array_layer,
                                layer_count: region.layer_count,
                            },
                            src_offsets: [
                                vk::Offset3D {
                                    x: region.src_offsets[0][0],
                                    y: region.src_offsets[0][1],
                                    z: region.src_offsets[0][2],
                                },
                                vk::Offset3D {
                                    x: region.src_offsets[1][0],
                                    y: region.src_offsets[1][1],
                                    z: region.src_offsets[1][2],
                                },
                            ],
                            dst_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: dst_tex.aspect(),
                                mip_level: region.dst_mip_level,
                                base_array_layer: region.dst_base_array_layer,
                                layer_count: region.layer_count,
                            },
                            dst_offsets: [
                                vk::Offset3D {
                                    x: region.dst_offsets[0][0],
                                    y: region.dst_offsets[0][1],
                                    z: region.dst_offsets[0][2],
                                },
                                vk::Offset3D {
                                    x: region.dst_offsets[1][0],
                                    y: region.dst_offsets[1][1],
                                    z: region.dst_offsets[1][2],
                                },
                            ],
                        };

                        // SAFETY: Validated image handles, bounds, and filter support; caller transitions src->CopySrc and dst->CopyDst.
                        unsafe {
                            self.device.cmd_blit_image(
                                self.primary_cmd_buffer,
                                src_tex.image(),
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                dst_tex.image(),
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                &[vk_region],
                                map_filter_mode(*filter),
                            );
                        }
                    }
                    RecordedCommand::BeginComputePass => {
                        active_compute_pass = true;
                        bound_compute_pipeline = None;
                        compute_bindless_bound = false;
                    }
                    RecordedCommand::EndComputePass => {
                        active_compute_pass = false;
                        bound_compute_pipeline = None;
                    }
                    RecordedCommand::Dispatch {
                        group_count_x,
                        group_count_y,
                        group_count_z,
                    } => {
                        if active_compute_pass && bound_compute_pipeline.is_some() {
                            // SAFETY: A valid compute pipeline (and bindless set 0 if enabled) is bound.
                            unsafe {
                                self.device.cmd_dispatch(
                                    self.primary_cmd_buffer,
                                    *group_count_x,
                                    *group_count_y,
                                    *group_count_z,
                                );
                            }
                        }
                    }
                    RecordedCommand::BeginTransferPass | RecordedCommand::EndTransferPass => {}
                }
            }
        }
        Ok(())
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
        let live_fences: Vec<VulkanFence> = self.fences.drain_values().collect();
        for fence in live_fences {
            if let VulkanFence::ExternalTimeline { semaphore, .. } = fence {
                unsafe {
                    self.device.destroy_semaphore(semaphore, None);
                }
            }
        }
        let live_swapchains: Vec<VulkanSwapchain> = self.swapchains.drain_values().collect();
        for sc in live_swapchains {
            self.teardown_swapchain_resources(sc);
        }
        let live_textures: Vec<VulkanTexture> = self.textures.drain_values().collect();
        for tex in live_textures {
            self.teardown_texture(tex);
        }
        let live_buffers: Vec<VulkanBuffer> = self.buffers.drain_values().collect();
        for buf in live_buffers {
            self.teardown_buffer(buf);
        }
        let live_pipelines: Vec<VulkanPipeline> = self.pipelines.drain_values().collect();
        for pipe in live_pipelines {
            self.teardown_pipeline(pipe);
        }
        unsafe {
            for sampler in self.samplers.drain_values() {
                self.device.destroy_sampler(sampler.handle, None);
            }
            for shader in self.shaders.drain_values() {
                self.device.destroy_shader_module(shader.module, None);
            }
            if let Some(heap) = self.bindless.take() {
                heap.destroy(&self.device);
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
        ResourceState::VertexOrIndexRead => (
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::VERTEX_ATTRIBUTE_READ | vk::AccessFlags::INDEX_READ,
            vk::PipelineStageFlags::VERTEX_INPUT,
        ),
        ResourceState::UniformRead => (
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::UNIFORM_READ,
            vk::PipelineStageFlags::VERTEX_SHADER
                | vk::PipelineStageFlags::FRAGMENT_SHADER
                | vk::PipelineStageFlags::COMPUTE_SHADER,
        ),
        ResourceState::ShaderRead => (
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::ALL_COMMANDS,
        ),
        ResourceState::ShaderReadWrite => (
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            vk::PipelineStageFlags::ALL_COMMANDS,
        ),
        ResourceState::ColorAttachmentWrite => (
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        ),
        ResourceState::DepthStencilWrite => (
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
        ),
        ResourceState::DepthStencilRead => (
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ,
            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
        ),
        ResourceState::CopySrc => (
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::AccessFlags::TRANSFER_READ,
            vk::PipelineStageFlags::TRANSFER,
        ),
        ResourceState::CopyDst => (
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::TRANSFER,
        ),
        ResourceState::Present => (
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::AccessFlags::empty(),
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
        ),
        ResourceState::ExternalRead => (
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::empty(),
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
        ),
    }
}

#[cfg(target_os = "windows")]
fn is_device_extension_available(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    extension_name: &CStr,
) -> bool {
    let Ok(props) = (unsafe { instance.enumerate_device_extension_properties(physical_device) })
    else {
        return false;
    };
    props.iter().any(|prop| {
        // SAFETY: Vulkan guarantees null-terminated UTF-8/ASCII extension names.
        unsafe { CStr::from_ptr(prop.extension_name.as_ptr()) == extension_name }
    })
}

#[cfg(target_os = "windows")]
fn supports_win32_d3d11_texture_import(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> bool {
    let mut ext_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE);
    let format_info = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(vk::Format::B8G8R8A8_UNORM)
        .ty(vk::ImageType::TYPE_2D)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
        .push_next(&mut ext_info);

    let mut ext_props = vk::ExternalImageFormatProperties::default();
    let mut format_props = vk::ImageFormatProperties2::default().push_next(&mut ext_props);

    let res = unsafe {
        instance.get_physical_device_image_format_properties2(
            physical_device,
            &format_info,
            &mut format_props,
        )
    };
    res.is_ok()
        && ext_props
            .external_memory_properties
            .external_memory_features
            .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
}

#[cfg(target_os = "windows")]
fn supports_win32_d3d12_fence_import(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> bool {
    let sem_info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
        .handle_type(vk::ExternalSemaphoreHandleTypeFlags::D3D12_FENCE);
    let mut sem_props = vk::ExternalSemaphoreProperties::default();
    unsafe {
        instance.get_physical_device_external_semaphore_properties(
            physical_device,
            &sem_info,
            &mut sem_props,
        );
    }
    sem_props
        .external_semaphore_features
        .contains(vk::ExternalSemaphoreFeatureFlags::IMPORTABLE)
}

fn map_texture_format(format: TextureFormat) -> vk::Format {
    match format {
        TextureFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        TextureFormat::Rgba8UnormSrgb => vk::Format::R8G8B8A8_SRGB,
        TextureFormat::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        TextureFormat::Bgra8UnormSrgb => vk::Format::B8G8R8A8_SRGB,
        TextureFormat::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        TextureFormat::R32Float => vk::Format::R32_SFLOAT,
        TextureFormat::R32Uint => vk::Format::R32_UINT,
        TextureFormat::Rg32Uint => vk::Format::R32G32_UINT,
        TextureFormat::Depth32Float => vk::Format::D32_SFLOAT,
        TextureFormat::Bc1RgbaUnorm => vk::Format::BC1_RGBA_UNORM_BLOCK,
        TextureFormat::Bc1RgbaUnormSrgb => vk::Format::BC1_RGBA_SRGB_BLOCK,
        TextureFormat::Bc3RgbaUnorm => vk::Format::BC3_UNORM_BLOCK,
        TextureFormat::Bc3RgbaUnormSrgb => vk::Format::BC3_SRGB_BLOCK,
        TextureFormat::Bc4RUnorm => vk::Format::BC4_UNORM_BLOCK,
        TextureFormat::Bc5RgUnorm => vk::Format::BC5_UNORM_BLOCK,
        TextureFormat::Bc6hRgbUfloat => vk::Format::BC6H_UFLOAT_BLOCK,
        TextureFormat::Bc7RgbaUnorm => vk::Format::BC7_UNORM_BLOCK,
        TextureFormat::Bc7RgbaUnormSrgb => vk::Format::BC7_SRGB_BLOCK,
        TextureFormat::Astc4x4Unorm => vk::Format::ASTC_4X4_UNORM_BLOCK,
        TextureFormat::Astc4x4UnormSrgb => vk::Format::ASTC_4X4_SRGB_BLOCK,
        TextureFormat::Astc6x6Unorm => vk::Format::ASTC_6X6_UNORM_BLOCK,
        TextureFormat::Astc6x6UnormSrgb => vk::Format::ASTC_6X6_SRGB_BLOCK,
        TextureFormat::Astc8x8Unorm => vk::Format::ASTC_8X8_UNORM_BLOCK,
        TextureFormat::Astc8x8UnormSrgb => vk::Format::ASTC_8X8_SRGB_BLOCK,
    }
}

fn texture_aspect(format: TextureFormat) -> vk::ImageAspectFlags {
    match format {
        TextureFormat::Depth32Float => vk::ImageAspectFlags::DEPTH,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

fn map_texture_usage(usage: TextureUsage) -> vk::ImageUsageFlags {
    let mut flags = vk::ImageUsageFlags::empty();
    if usage.contains(TextureUsage::SAMPLED) {
        flags |= vk::ImageUsageFlags::SAMPLED;
    }
    if usage.contains(TextureUsage::STORAGE) {
        flags |= vk::ImageUsageFlags::STORAGE;
    }
    if usage.contains(TextureUsage::RENDER_TARGET) {
        flags |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if usage.contains(TextureUsage::DEPTH_STENCIL) {
        flags |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    }
    if usage.contains(TextureUsage::COPY_SRC) {
        flags |= vk::ImageUsageFlags::TRANSFER_SRC;
    }
    if usage.contains(TextureUsage::COPY_DST) {
        flags |= vk::ImageUsageFlags::TRANSFER_DST;
    }
    flags
}

fn map_vertex_format(format: VertexFormat) -> vk::Format {
    match format {
        VertexFormat::Float32 => vk::Format::R32_SFLOAT,
        VertexFormat::Float32x2 => vk::Format::R32G32_SFLOAT,
        VertexFormat::Float32x3 => vk::Format::R32G32B32_SFLOAT,
        VertexFormat::Float32x4 => vk::Format::R32G32B32A32_SFLOAT,
        VertexFormat::Uint32 => vk::Format::R32_UINT,
        VertexFormat::Uint32x2 => vk::Format::R32G32_UINT,
        VertexFormat::Uint32x4 => vk::Format::R32G32B32A32_UINT,
        VertexFormat::Unorm8x4 => vk::Format::R8G8B8A8_UNORM,
    }
}

fn map_vertex_step_mode(step_mode: VertexStepMode) -> vk::VertexInputRate {
    match step_mode {
        VertexStepMode::Vertex => vk::VertexInputRate::VERTEX,
        VertexStepMode::Instance => vk::VertexInputRate::INSTANCE,
    }
}

fn map_topology(topology: PrimitiveTopology) -> vk::PrimitiveTopology {
    match topology {
        PrimitiveTopology::TriangleList => vk::PrimitiveTopology::TRIANGLE_LIST,
        PrimitiveTopology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
        PrimitiveTopology::LineList => vk::PrimitiveTopology::LINE_LIST,
        PrimitiveTopology::PointList => vk::PrimitiveTopology::POINT_LIST,
    }
}

fn map_cull_mode(cull: CullMode) -> vk::CullModeFlags {
    match cull {
        CullMode::None => vk::CullModeFlags::NONE,
        CullMode::Front => vk::CullModeFlags::FRONT,
        CullMode::Back => vk::CullModeFlags::BACK,
    }
}

fn map_front_face(front_face: FrontFace) -> vk::FrontFace {
    match front_face {
        FrontFace::CounterClockwise => vk::FrontFace::COUNTER_CLOCKWISE,
        FrontFace::Clockwise => vk::FrontFace::CLOCKWISE,
    }
}

fn map_polygon_mode(mode: PolygonMode) -> vk::PolygonMode {
    match mode {
        PolygonMode::Fill => vk::PolygonMode::FILL,
        PolygonMode::Line => vk::PolygonMode::LINE,
    }
}

fn map_compare_op(op: CompareOp) -> vk::CompareOp {
    match op {
        CompareOp::Never => vk::CompareOp::NEVER,
        CompareOp::Less => vk::CompareOp::LESS,
        CompareOp::Equal => vk::CompareOp::EQUAL,
        CompareOp::LessOrEqual => vk::CompareOp::LESS_OR_EQUAL,
        CompareOp::Greater => vk::CompareOp::GREATER,
        CompareOp::NotEqual => vk::CompareOp::NOT_EQUAL,
        CompareOp::GreaterOrEqual => vk::CompareOp::GREATER_OR_EQUAL,
        CompareOp::Always => vk::CompareOp::ALWAYS,
    }
}

fn map_blend_factor(factor: BlendFactor) -> vk::BlendFactor {
    match factor {
        BlendFactor::Zero => vk::BlendFactor::ZERO,
        BlendFactor::One => vk::BlendFactor::ONE,
        BlendFactor::SrcColor => vk::BlendFactor::SRC_COLOR,
        BlendFactor::OneMinusSrcColor => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        BlendFactor::DstColor => vk::BlendFactor::DST_COLOR,
        BlendFactor::OneMinusDstColor => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        BlendFactor::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        BlendFactor::DstAlpha => vk::BlendFactor::DST_ALPHA,
        BlendFactor::OneMinusDstAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
    }
}

fn map_blend_op(op: BlendOp) -> vk::BlendOp {
    match op {
        BlendOp::Add => vk::BlendOp::ADD,
        BlendOp::Subtract => vk::BlendOp::SUBTRACT,
        BlendOp::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOp::Min => vk::BlendOp::MIN,
        BlendOp::Max => vk::BlendOp::MAX,
    }
}

fn map_filter_mode(filter: FilterMode) -> vk::Filter {
    match filter {
        FilterMode::Nearest => vk::Filter::NEAREST,
        FilterMode::Linear => vk::Filter::LINEAR,
    }
}

fn map_mipmap_mode(mode: MipmapMode) -> vk::SamplerMipmapMode {
    match mode {
        MipmapMode::Nearest => vk::SamplerMipmapMode::NEAREST,
        MipmapMode::Linear => vk::SamplerMipmapMode::LINEAR,
    }
}

fn map_address_mode(mode: AddressMode) -> vk::SamplerAddressMode {
    match mode {
        AddressMode::Repeat => vk::SamplerAddressMode::REPEAT,
        AddressMode::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
        AddressMode::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        AddressMode::ClampToBorder => vk::SamplerAddressMode::CLAMP_TO_BORDER,
    }
}

fn map_border_color(color: BorderColor) -> vk::BorderColor {
    match color {
        BorderColor::TransparentBlack => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        BorderColor::OpaqueBlack => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        BorderColor::OpaqueWhite => vk::BorderColor::FLOAT_OPAQUE_WHITE,
    }
}

fn query_linear_blit_formats(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Vec<TextureFormat> {
    const ALL_FORMATS: [TextureFormat; 7] = [
        TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8UnormSrgb,
        TextureFormat::Bgra8Unorm,
        TextureFormat::Bgra8UnormSrgb,
        TextureFormat::Rgba16Float,
        TextureFormat::R32Float,
        TextureFormat::Depth32Float,
    ];
    let mut supported = Vec::with_capacity(ALL_FORMATS.len());
    for fmt in ALL_FORMATS {
        // SAFETY: `physical_device` is valid on `instance`.
        let props = unsafe {
            instance.get_physical_device_format_properties(physical_device, map_texture_format(fmt))
        };
        if props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
        {
            supported.push(fmt);
        }
    }
    supported
}

fn validate_blit_offsets(
    side: &str,
    offsets: [[i32; 3]; 2],
    mip_w: u32,
    mip_h: u32,
) -> RhiResult<()> {
    let max_x = mip_w as i32;
    let max_y = mip_h as i32;
    for pt in offsets {
        if pt[0] < 0 || pt[0] > max_x || pt[1] < 0 || pt[1] > max_y || pt[2] < 0 || pt[2] > 1 {
            return Err(RhiError::ApiError {
                backend: Backend::Vulkan,
                message: format!(
                    "blit_texture {side} offset {pt:?} out of bounds for mip extent ({mip_w}x{mip_h}x1)"
                ),
            });
        }
    }
    if offsets[0][0] == offsets[1][0]
        || offsets[0][1] == offsets[1][1]
        || offsets[0][2] == offsets[1][2]
    {
        return Err(RhiError::ApiError {
            backend: Backend::Vulkan,
            message: format!("blit_texture {side} offsets {offsets:?} must have non-zero extent"),
        });
    }
    Ok(())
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

    #[test]
    fn maps_texture_formats_aspects_and_usages() {
        assert_eq!(map_texture_format(TextureFormat::Depth32Float), vk::Format::D32_SFLOAT);
        assert_eq!(texture_aspect(TextureFormat::Depth32Float), vk::ImageAspectFlags::DEPTH);
        assert_eq!(map_texture_format(TextureFormat::Rgba8Unorm), vk::Format::R8G8B8A8_UNORM);
        assert_eq!(texture_aspect(TextureFormat::Rgba8Unorm), vk::ImageAspectFlags::COLOR);
        assert_eq!(
            map_texture_format(TextureFormat::Rgba16Float),
            vk::Format::R16G16B16A16_SFLOAT
        );

        let usage = TextureUsage::SAMPLED
            | TextureUsage::STORAGE
            | TextureUsage::RENDER_TARGET
            | TextureUsage::DEPTH_STENCIL
            | TextureUsage::COPY_SRC
            | TextureUsage::COPY_DST;
        let vk_usage = map_texture_usage(usage);
        assert!(vk_usage.contains(vk::ImageUsageFlags::SAMPLED));
        assert!(vk_usage.contains(vk::ImageUsageFlags::STORAGE));
        assert!(vk_usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
        assert!(vk_usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT));
        assert!(vk_usage.contains(vk::ImageUsageFlags::TRANSFER_SRC));
        assert!(vk_usage.contains(vk::ImageUsageFlags::TRANSFER_DST));
    }

    #[test]
    fn maps_depth_and_buffer_resource_states() {
        let (layout, access, stage) = map_resource_state(ResourceState::DepthStencilWrite);
        assert_eq!(layout, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        assert!(access.contains(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE));
        assert!(stage.contains(vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS));

        let (layout, access, stage) = map_resource_state(ResourceState::DepthStencilRead);
        assert_eq!(layout, vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        assert_eq!(access, vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ);
        assert!(stage.contains(vk::PipelineStageFlags::LATE_FRAGMENT_TESTS));

        let (_, access, stage) = map_resource_state(ResourceState::VertexOrIndexRead);
        assert!(access.contains(vk::AccessFlags::VERTEX_ATTRIBUTE_READ));
        assert!(access.contains(vk::AccessFlags::INDEX_READ));
        assert_eq!(stage, vk::PipelineStageFlags::VERTEX_INPUT);
    }

    #[test]
    fn vulkan_texture_allocation_and_depth_render_pass() {
        use crate::command::CommandEncoder;
        use crate::types::{
            BarrierBatch, ColorAttachmentDesc, DepthAttachmentDesc, RenderPassDesc, TextureBarrier,
        };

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

        // Reject zero-dimension texture.
        assert!(
            device
                .create_texture(TextureDesc {
                    label: Some("zero".into()),
                    width: 0,
                    height: 64,
                    depth_or_array_layers: 1,
                    mip_levels: 1,
                    format: TextureFormat::Depth32Float,
                    usage: TextureUsage::DEPTH_STENCIL,
                    dimension: TextureDimension::D2,
                })
                .is_err()
        );

        let color_tex = device
            .create_texture(TextureDesc {
                label: Some("offscreen_color".into()),
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
                dimension: TextureDimension::D2,
            })
            .expect("color texture allocation should succeed");

        let depth_tex = device
            .create_texture(TextureDesc {
                label: Some("depth_buffer".into()),
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: TextureFormat::Depth32Float,
                usage: TextureUsage::DEPTH_STENCIL,
                dimension: TextureDimension::D2,
            })
            .expect("depth texture allocation should succeed");

        let mut encoder = CommandEncoder::new(Backend::Vulkan);
        encoder.pipeline_barriers(&BarrierBatch {
            buffers: Vec::new(),
            textures: vec![
                TextureBarrier::whole(
                    color_tex,
                    ResourceState::Undefined,
                    ResourceState::ColorAttachmentWrite,
                ),
                TextureBarrier::whole(
                    depth_tex,
                    ResourceState::Undefined,
                    ResourceState::DepthStencilWrite,
                ),
            ],
        });

        // Color + depth render pass.
        {
            let _rpass = encoder.begin_render_pass(RenderPassDesc {
                label: Some("color_depth_clear".into()),
                color_attachments: vec![ColorAttachmentDesc {
                    texture: color_tex,
                    load_op: LoadOp::Clear([0.1, 0.2, 0.3, 1.0]),
                    store_op: StoreOp::Store,
                }],
                depth_attachment: Some(DepthAttachmentDesc {
                    texture: depth_tex,
                    load_op: LoadOp::Clear(1.0),
                    store_op: StoreOp::Store,
                    read_only: false,
                }),
            });
        }

        // Depth-only render pass.
        {
            let _rpass = encoder.begin_render_pass(RenderPassDesc {
                label: Some("depth_only".into()),
                color_attachments: Vec::new(),
                depth_attachment: Some(DepthAttachmentDesc {
                    texture: depth_tex,
                    load_op: LoadOp::Load,
                    store_op: StoreOp::Store,
                    read_only: false,
                }),
            });
        }

        let cmd_buf = encoder.finish();
        device
            .submit(&[cmd_buf], None)
            .expect("color+depth and depth-only render passes should submit cleanly");

        device.destroy_texture(color_tex).unwrap();
        assert!(matches!(
            device.destroy_texture(color_tex),
            Err(RhiError::InvalidHandle {
                resource_kind: "texture"
            })
        ));

        // Leave `depth_tex` live to exercise Drop cleanup as well.
        drop(device);
    }

    fn minimal_spirv_module(is_fragment: bool) -> Vec<u8> {
        let exec_model: u32 = if is_fragment { 4 } else { 0 };
        let mut words: Vec<u32> = vec![
            0x0723_0203, // Magic
            0x0001_0000, // SPIR-V 1.0
            0,           // Generator
            5,           // Bound (IDs 1..=4)
            0,           // Schema
            (2 << 16) | 17,
            1, // OpCapability Shader
            (3 << 16) | 14,
            0,
            1, // OpMemoryModel Logical GLSL450
            (5 << 16) | 15,
            exec_model,
            4,
            u32::from_le_bytes(*b"main"),
            0, // OpEntryPoint <model> %4 "main"
        ];
        if is_fragment {
            words.extend_from_slice(&[(3 << 16) | 16, 4, 7]); // OpExecutionMode %4 OriginUpperLeft
        }
        words.extend_from_slice(&[
            (2 << 16) | 19,
            1, // OpTypeVoid %1
            (3 << 16) | 33,
            2,
            1, // OpTypeFunction %2 %1
            (5 << 16) | 54,
            1,
            4,
            0,
            2, // OpFunction %1 None %2 -> %4
            (2 << 16) | 248,
            3,              // OpLabel %3
            (1 << 16) | 253, // OpReturn
            (1 << 16) | 56,  // OpFunctionEnd
        ]);
        words.into_iter().flat_map(u32::to_le_bytes).collect()
    }

    #[test]
    fn maps_pipeline_state_enums() {
        assert_eq!(map_vertex_format(VertexFormat::Float32x3), vk::Format::R32G32B32_SFLOAT);
        assert_eq!(map_vertex_format(VertexFormat::Unorm8x4), vk::Format::R8G8B8A8_UNORM);
        assert_eq!(map_vertex_step_mode(VertexStepMode::Instance), vk::VertexInputRate::INSTANCE);
        assert_eq!(map_topology(PrimitiveTopology::TriangleList), vk::PrimitiveTopology::TRIANGLE_LIST);
        assert_eq!(map_cull_mode(CullMode::Back), vk::CullModeFlags::BACK);
        assert_eq!(map_front_face(FrontFace::CounterClockwise), vk::FrontFace::COUNTER_CLOCKWISE);
        assert_eq!(map_polygon_mode(PolygonMode::Fill), vk::PolygonMode::FILL);
        assert_eq!(map_compare_op(CompareOp::LessOrEqual), vk::CompareOp::LESS_OR_EQUAL);
        assert_eq!(map_blend_factor(BlendFactor::OneMinusSrcAlpha), vk::BlendFactor::ONE_MINUS_SRC_ALPHA);
        assert_eq!(map_blend_op(BlendOp::Add), vk::BlendOp::ADD);
    }

    #[test]
    fn vulkan_graphics_pipeline_creation_and_validation() {
        use crate::pipeline::{
            ColorTargetState, DepthStencilStateDesc, VertexAttributeDesc, VertexBufferLayoutDesc,
        };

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
        if !device.supports_dynamic_rendering {
            return;
        }

        let vs_pkg = SlangShaderPackage::new("test_vs", "main", ShaderStage::Vertex)
            .with_spirv(minimal_spirv_module(false));
        let fs_pkg = SlangShaderPackage::new("test_fs", "main", ShaderStage::Fragment)
            .with_spirv(minimal_spirv_module(true));

        let vs = device
            .create_shader_module(&vs_pkg)
            .expect("vertex shader module should succeed");
        let fs = device
            .create_shader_module(&fs_pkg)
            .expect("fragment shader module should succeed");

        // Validation: wrong stage for vertex_shader.
        assert!(device.create_graphics_pipeline(&GraphicsPipelineDesc::new(fs)).is_err());

        // Validation: unaligned or oversized push constants.
        let mut bad_pc = GraphicsPipelineDesc::new(vs);
        bad_pc.push_constant_bytes = 6;
        assert!(device.create_graphics_pipeline(&bad_pc).is_err());
        bad_pc.push_constant_bytes = (MAX_PUSH_CONSTANT_BYTES as u32) + 4;
        assert!(device.create_graphics_pipeline(&bad_pc).is_err());

        // Valid full graphics pipeline with vertex attributes, depth, color target, and push constants.
        let mut desc = GraphicsPipelineDesc::new(vs);
        desc.label = Some("test_forward".into());
        desc.fragment_shader = Some(fs);
        desc.vertex_buffers = vec![VertexBufferLayoutDesc {
            slot: 0,
            stride: 24,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![
                VertexAttributeDesc {
                    location: 0,
                    format: VertexFormat::Float32x3,
                    offset: 0,
                },
                VertexAttributeDesc {
                    location: 1,
                    format: VertexFormat::Float32x3,
                    offset: 12,
                },
            ],
        }];
        desc.depth_stencil = Some(DepthStencilStateDesc::standard_depth(
            TextureFormat::Depth32Float,
        ));
        desc.color_targets = vec![ColorTargetState::alpha_blended(TextureFormat::Rgba8Unorm)];
        desc.push_constant_bytes = 64;

        let pipeline = device
            .create_graphics_pipeline(&desc)
            .expect("graphics pipeline creation should succeed");

        device.destroy_graphics_pipeline(pipeline).unwrap();
        assert!(matches!(
            device.destroy_graphics_pipeline(pipeline),
            Err(RhiError::InvalidHandle {
                resource_kind: "pipeline"
            })
        ));

        // Create a second depth-only pipeline and leave it live to exercise Drop cleanup.
        let mut depth_only = GraphicsPipelineDesc::new(vs);
        depth_only.depth_stencil = Some(DepthStencilStateDesc::standard_depth(
            TextureFormat::Depth32Float,
        ));
        let _live_pipeline = device
            .create_graphics_pipeline(&depth_only)
            .expect("depth-only graphics pipeline should succeed");

        device.destroy_shader_module(vs).unwrap();
        device.destroy_shader_module(fs).unwrap();
        drop(device);
    }

    #[test]
    fn vulkan_end_to_end_copy_buffer_and_draw_indexed() {
        use crate::command::{CommandEncoder, ScissorRect, Viewport};
        use crate::pipeline::{
            ColorTargetState, DepthStencilStateDesc, VertexAttributeDesc, VertexBufferLayoutDesc,
        };
        use crate::types::{
            BarrierBatch, BufferBarrier, ColorAttachmentDesc, DepthAttachmentDesc, RenderPassDesc,
            TextureBarrier,
        };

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
        if !device.supports_dynamic_rendering {
            return;
        }

        // 1. Allocate staging, GPU vertex/index, and GPU->CPU readback buffers.
        let vertices: [f32; 9] = [0.0, -0.5, 0.0, 0.5, 0.5, 0.0, -0.5, 0.5, 0.0];
        let vertex_bytes: Vec<u8> = vertices.iter().flat_map(|f| f.to_le_bytes()).collect();
        let indices: [u32; 3] = [0, 1, 2];
        let index_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let total_staging = (vertex_bytes.len() + index_bytes.len()) as u64;

        let staging = device
            .create_buffer(BufferDesc {
                label: Some("staging".into()),
                size_bytes: total_staging,
                usage: BufferUsage::COPY_SRC,
                memory: MemoryLocation::CpuToGpu,
            })
            .unwrap();
        let vb = device
            .create_buffer(BufferDesc {
                label: Some("vb".into()),
                size_bytes: vertex_bytes.len() as u64,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
                memory: MemoryLocation::GpuOnly,
            })
            .unwrap();
        let ib = device
            .create_buffer(BufferDesc {
                label: Some("ib".into()),
                size_bytes: index_bytes.len() as u64,
                usage: BufferUsage::INDEX | BufferUsage::COPY_DST,
                memory: MemoryLocation::GpuOnly,
            })
            .unwrap();
        let readback = device
            .create_buffer(BufferDesc {
                label: Some("readback".into()),
                size_bytes: vertex_bytes.len() as u64,
                usage: BufferUsage::COPY_DST,
                memory: MemoryLocation::GpuToCpu,
            })
            .unwrap();

        device.write_buffer(staging, 0, &vertex_bytes).unwrap();
        device
            .write_buffer(staging, vertex_bytes.len() as u64, &index_bytes)
            .unwrap();

        // 2. Allocate offscreen color + depth textures.
        let color_tex = device
            .create_texture(TextureDesc {
                label: Some("color".into()),
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_TARGET,
                dimension: TextureDimension::D2,
            })
            .unwrap();
        let depth_tex = device
            .create_texture(TextureDesc {
                label: Some("depth".into()),
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: TextureFormat::Depth32Float,
                usage: TextureUsage::DEPTH_STENCIL,
                dimension: TextureDimension::D2,
            })
            .unwrap();

        // 3. Create shader modules & graphics pipeline with push constants.
        let vs = device
            .create_shader_module(
                &SlangShaderPackage::new("vs", "main", ShaderStage::Vertex)
                    .with_spirv(minimal_spirv_module(false)),
            )
            .unwrap();
        let fs = device
            .create_shader_module(
                &SlangShaderPackage::new("fs", "main", ShaderStage::Fragment)
                    .with_spirv(minimal_spirv_module(true)),
            )
            .unwrap();

        let mut pipe_desc = GraphicsPipelineDesc::new(vs);
        pipe_desc.fragment_shader = Some(fs);
        pipe_desc.vertex_buffers = vec![VertexBufferLayoutDesc {
            slot: 0,
            stride: 12,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![VertexAttributeDesc {
                location: 0,
                format: VertexFormat::Float32x3,
                offset: 0,
            }],
        }];
        pipe_desc.depth_stencil = Some(DepthStencilStateDesc::standard_depth(
            TextureFormat::Depth32Float,
        ));
        pipe_desc.color_targets = vec![ColorTargetState::opaque(TextureFormat::Rgba8Unorm)];
        pipe_desc.push_constant_bytes = 16;

        let pipeline = device.create_graphics_pipeline(&pipe_desc).unwrap();

        // 4. Record transfer copies -> barriers -> full render pass with draw & draw_indexed -> readback copy.
        let mut encoder = CommandEncoder::new(Backend::Vulkan);
        {
            let mut xfer = encoder.begin_transfer_pass();
            xfer.copy_buffer(staging, vb, 0, 0, vertex_bytes.len() as u64);
            xfer.copy_buffer(
                staging,
                ib,
                vertex_bytes.len() as u64,
                0,
                index_bytes.len() as u64,
            );
        }
        encoder.pipeline_barriers(&BarrierBatch {
            buffers: vec![
                BufferBarrier {
                    buffer: vb,
                    before: ResourceState::CopyDst,
                    after: ResourceState::VertexOrIndexRead,
                },
                BufferBarrier {
                    buffer: ib,
                    before: ResourceState::CopyDst,
                    after: ResourceState::VertexOrIndexRead,
                },
            ],
            textures: vec![
                TextureBarrier::whole(
                    color_tex,
                    ResourceState::Undefined,
                    ResourceState::ColorAttachmentWrite,
                ),
                TextureBarrier::whole(
                    depth_tex,
                    ResourceState::Undefined,
                    ResourceState::DepthStencilWrite,
                ),
            ],
        });
        {
            let mut rpass = encoder.begin_render_pass(RenderPassDesc {
                label: Some("e2e_draw".into()),
                color_attachments: vec![ColorAttachmentDesc {
                    texture: color_tex,
                    load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store_op: StoreOp::Store,
                }],
                depth_attachment: Some(DepthAttachmentDesc {
                    texture: depth_tex,
                    load_op: LoadOp::Clear(1.0),
                    store_op: StoreOp::Store,
                    read_only: false,
                }),
            });
            rpass.set_pipeline(pipeline);
            rpass.set_viewport(Viewport::new(0.0, 0.0, 64.0, 64.0));
            rpass.set_scissor(ScissorRect::new(0, 0, 64, 64));
            rpass.set_push_constants(&[1u8; 16]);
            rpass.bind_vertex_buffer(0, vb, 0);
            rpass.bind_index_buffer(ib, 0, IndexFormat::Uint32);
            rpass.draw(3, 1, 0, 0);
            rpass.draw_indexed(3, 1, 0, 0, 0);
        }
        encoder.pipeline_barriers(&BarrierBatch {
            buffers: vec![BufferBarrier {
                buffer: vb,
                before: ResourceState::VertexOrIndexRead,
                after: ResourceState::CopySrc,
            }],
            textures: Vec::new(),
        });
        {
            let mut xfer = encoder.begin_transfer_pass();
            xfer.copy_buffer(vb, readback, 0, 0, vertex_bytes.len() as u64);
        }

        let cmd_buf = encoder.finish();
        device
            .submit(&[cmd_buf], None)
            .expect("end-to-end copy + draw submission should succeed");

        // Verify GPU round-trip: staging -> GpuOnly vb -> GpuToCpu readback matches bit-for-bit.
        {
            let rb = device.buffers.get(readback).unwrap();
            let ptr = rb.mapped_ptr.expect("GpuToCpu readback should be mapped");
            let gpu_bytes = unsafe { std::slice::from_raw_parts(ptr, vertex_bytes.len()) };
            assert_eq!(gpu_bytes, vertex_bytes.as_slice());
        }

        // 5. Verify validation errors in command recording fail submit cleanly.
        let mut bad_encoder = CommandEncoder::new(Backend::Vulkan);
        {
            let mut rpass = bad_encoder.begin_render_pass(RenderPassDesc {
                label: Some("bad_pc".into()),
                color_attachments: vec![ColorAttachmentDesc {
                    texture: color_tex,
                    load_op: LoadOp::Load,
                    store_op: StoreOp::Store,
                }],
                depth_attachment: None,
            });
            // Push constants without a bound pipeline should error.
            rpass.set_push_constants(&[0u8; 16]);
        }
        assert!(device.submit(&[bad_encoder.finish()], None).is_err());

        drop(device);
    }

    #[test]
    fn vulkan_validation_and_debug_labels_initialize_cleanly() {
        use crate::command::CommandEncoder;
        use crate::types::{BarrierBatch, ColorAttachmentDesc, RenderPassDesc, TextureBarrier};

        let desc = InstanceDesc {
            application_name: "replicant_validation_test".to_string(),
            enable_validation: true,
            surface_display: None,
        };
        let Ok(instance) = VulkanInstance::new(&desc) else {
            return;
        };
        let Ok(adapters) = instance.enumerate_adapters() else {
            return;
        };
        let Some(adapter) = adapters.first() else {
            return;
        };

        let mut device = instance
            .create_device(&DeviceDesc {
                adapter_index: adapter.adapter_index,
                label: Some("validation_test_device".to_string()),
                compatible_surface: None,
                ..DeviceDesc::default()
            })
            .expect("device creation with validation enabled should succeed");

        let buf = device
            .create_buffer(BufferDesc {
                label: Some("validation_test_buffer".to_string()),
                size_bytes: 256,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
                memory: MemoryLocation::CpuToGpu,
            })
            .expect("labeled buffer creation should succeed");

        let color_tex = device
            .create_texture(TextureDesc {
                label: Some("validation_test_color".to_string()),
                width: 32,
                height: 32,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_TARGET,
                dimension: TextureDimension::D2,
            })
            .expect("labeled texture creation should succeed");

        let mut encoder = CommandEncoder::new(Backend::Vulkan);
        encoder.pipeline_barriers(&BarrierBatch {
            buffers: Vec::new(),
            textures: vec![TextureBarrier::whole(
                color_tex,
                ResourceState::Undefined,
                ResourceState::ColorAttachmentWrite,
            )],
        });
        {
            let _rpass = encoder.begin_render_pass(RenderPassDesc {
                label: Some("validation_test_pass".to_string()),
                color_attachments: vec![ColorAttachmentDesc {
                    texture: color_tex,
                    load_op: LoadOp::Clear([0.1, 0.2, 0.3, 1.0]),
                    store_op: StoreOp::Store,
                }],
                depth_attachment: None,
            });
        }
        device
            .submit(&[encoder.finish()], None)
            .expect("labeled render pass submission should succeed");

        device.destroy_texture(color_tex).unwrap();
        device.destroy_buffer(buf).unwrap();
        device.wait_idle().unwrap();
        drop(device);
    }

    #[test]
    fn bindless_slot_allocator_recycles_freed_slots_and_enforces_capacity() {
        let mut alloc = BindlessSlotAllocator::new(2);
        assert_eq!(alloc.allocate("sampler").unwrap(), 0);
        assert_eq!(alloc.allocate("sampler").unwrap(), 1);
        assert!(alloc.allocate("sampler").is_err());

        alloc.free(0);
        assert_eq!(alloc.allocate("sampler").unwrap(), 0);
        assert!(alloc.allocate("sampler").is_err());

        alloc.free(1);
        alloc.free(0);
        assert_eq!(alloc.allocate("sampler").unwrap(), 0);
        assert_eq!(alloc.allocate("sampler").unwrap(), 1);
    }

    #[test]
    fn maps_sampler_enums() {
        assert_eq!(map_filter_mode(FilterMode::Nearest), vk::Filter::NEAREST);
        assert_eq!(map_filter_mode(FilterMode::Linear), vk::Filter::LINEAR);
        assert_eq!(
            map_mipmap_mode(MipmapMode::Nearest),
            vk::SamplerMipmapMode::NEAREST
        );
        assert_eq!(
            map_mipmap_mode(MipmapMode::Linear),
            vk::SamplerMipmapMode::LINEAR
        );
        assert_eq!(
            map_address_mode(AddressMode::Repeat),
            vk::SamplerAddressMode::REPEAT
        );
        assert_eq!(
            map_address_mode(AddressMode::MirroredRepeat),
            vk::SamplerAddressMode::MIRRORED_REPEAT
        );
        assert_eq!(
            map_address_mode(AddressMode::ClampToEdge),
            vk::SamplerAddressMode::CLAMP_TO_EDGE
        );
        assert_eq!(
            map_address_mode(AddressMode::ClampToBorder),
            vk::SamplerAddressMode::CLAMP_TO_BORDER
        );
        assert_eq!(
            map_border_color(BorderColor::TransparentBlack),
            vk::BorderColor::FLOAT_TRANSPARENT_BLACK
        );
        assert_eq!(
            map_border_color(BorderColor::OpaqueBlack),
            vk::BorderColor::FLOAT_OPAQUE_BLACK
        );
        assert_eq!(
            map_border_color(BorderColor::OpaqueWhite),
            vk::BorderColor::FLOAT_OPAQUE_WHITE
        );
    }

    #[test]
    fn vulkan_bindless_heap_registers_recycles_and_clamps_capacities() {
        let Ok(instance) = VulkanInstance::new(&InstanceDesc {
            application_name: "replicant_bindless_test".to_string(),
            enable_validation: true,
            surface_display: None,
        }) else {
            return;
        };

        let requested = BindlessHeapConfig {
            max_sampled_textures: 64,
            max_samplers: 16,
            max_storage_buffers: 32,
            max_storage_textures: 16,
            max_rw_storage_buffers: 32,
            max_cubemaps: 16,
            max_storage_texture_arrays: 16,
        };

        let Ok(mut device) = instance.create_device(&DeviceDesc {
            adapter_index: 0,
            label: Some("bindless_test_device".to_string()),
            compatible_surface: None,
            bindless_heap: requested,
        }) else {
            return;
        };

        if device.bindless.is_none() {
            // Adapter does not support Vulkan 1.2 descriptor indexing; skip GPU bindless assertions.
            return;
        }

        let caps = device.bindless_capacities();
        assert!(caps.max_sampled_textures >= 1 && caps.max_sampled_textures <= 64);
        assert!(caps.max_samplers >= 1 && caps.max_samplers <= 16);
        assert!(caps.max_storage_buffers >= 1 && caps.max_storage_buffers <= 32);
        assert!(caps.max_storage_textures >= 1 && caps.max_storage_textures <= 16);

        // Texture with both SAMPLED and STORAGE gets slots in both tables.
        let tex_a = device
            .create_texture(TextureDesc {
                label: Some("bindless_tex_a".to_string()),
                width: 16,
                height: 16,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_DST,
                dimension: TextureDimension::D2,
            })
            .expect("sampled+storage texture creation should succeed");
        let sampled_a = device
            .texture_bindless_index(tex_a)
            .unwrap()
            .expect("SAMPLED texture must have a bindless sampled index");
        let storage_a = device
            .texture_storage_index(tex_a)
            .unwrap()
            .expect("STORAGE texture must have a bindless storage index");
        assert!(sampled_a.is_valid());
        assert!(storage_a.is_valid());

        // Render-target-only texture does not allocate bindless slots.
        let rt_only = device
            .create_texture(TextureDesc {
                label: Some("rt_only".to_string()),
                width: 16,
                height: 16,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_TARGET,
                dimension: TextureDimension::D2,
            })
            .unwrap();
        assert_eq!(device.texture_bindless_index(rt_only).unwrap(), None);
        assert_eq!(device.texture_storage_index(rt_only).unwrap(), None);

        // Storage buffer registers in binding 2; vertex-only buffer does not.
        let ssbo = device
            .create_buffer(BufferDesc {
                label: Some("bindless_ssbo".to_string()),
                size_bytes: 256,
                usage: BufferUsage::STORAGE,
                memory: MemoryLocation::CpuToGpu,
            })
            .unwrap();
        let ssbo_idx = device
            .buffer_storage_index(ssbo)
            .unwrap()
            .expect("STORAGE buffer must have a bindless storage index");
        assert!(ssbo_idx.is_valid());

        let vb = device
            .create_buffer(BufferDesc {
                label: Some("vb_only".to_string()),
                size_bytes: 64,
                usage: BufferUsage::VERTEX,
                memory: MemoryLocation::CpuToGpu,
            })
            .unwrap();
        assert_eq!(device.buffer_storage_index(vb).unwrap(), None);

        // Samplers (linear, anisotropic, shadow PCF) register in binding 1 and recycle on destroy.
        let smp_a = device
            .create_sampler(&SamplerDesc::anisotropic_repeat(8.0).with_label("aniso_8x"))
            .unwrap();
        let smp_b = device
            .create_sampler(&SamplerDesc::shadow_pcf().with_label("shadow_pcf"))
            .unwrap();
        let smp_a_idx = device.sampler_bindless_index(smp_a).unwrap();
        let smp_b_idx = device.sampler_bindless_index(smp_b).unwrap();
        assert!(smp_a_idx.is_valid());
        assert!(smp_b_idx.is_valid());
        assert_ne!(smp_a_idx, smp_b_idx);

        // Destroy and recreate sampler to verify free-list slot recycling.
        device.destroy_sampler(smp_a).unwrap();
        assert!(matches!(
            device.sampler_bindless_index(smp_a),
            Err(RhiError::InvalidHandle {
                resource_kind: "sampler"
            })
        ));
        let smp_c = device.create_sampler(&SamplerDesc::nearest_clamp()).unwrap();
        assert_eq!(device.sampler_bindless_index(smp_c).unwrap(), smp_a_idx);

        // Destroy and recreate texture to verify texture slot recycling.
        device.destroy_texture(tex_a).unwrap();
        let tex_b = device
            .create_texture(TextureDesc {
                label: Some("bindless_tex_b".to_string()),
                width: 8,
                height: 8,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: TextureFormat::Rgba8UnormSrgb,
                usage: TextureUsage::SAMPLED,
                dimension: TextureDimension::D2,
            })
            .unwrap();
        assert_eq!(device.texture_bindless_index(tex_b).unwrap(), Some(sampled_a));

        // Verify RW storage buffer index (binding 4) on STORAGE buffer.
        assert!(device.buffer_rw_storage_index(ssbo).unwrap().is_some());
        assert_eq!(device.buffer_rw_storage_index(vb).unwrap(), None);

        // Native cubemap validation and bindless registration (bindings 5 & 6).
        assert!(
            device
                .create_texture(TextureDesc {
                    label: Some("invalid_cube".to_string()),
                    width: 16,
                    height: 8,
                    depth_or_array_layers: 6,
                    mip_levels: 1,
                    format: TextureFormat::Rgba16Float,
                    usage: TextureUsage::SAMPLED,
                    dimension: TextureDimension::Cube,
                })
                .is_err()
        );
        let cube = device
            .create_texture(TextureDesc::cube(
                Some("bindless_cube".to_string()),
                16,
                3,
                TextureFormat::Rgba16Float,
                TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_DST,
            ))
            .expect("cubemap creation should succeed");
        let cube_idx = device
            .texture_cubemap_index(cube)
            .unwrap()
            .expect("SAMPLED cubemap must have a bindless cubemap index");
        assert!(cube_idx.is_valid());
        assert_eq!(device.texture_bindless_index(cube).unwrap(), None);
        let mip0 = device.texture_storage_array_mip_index(cube, 0).unwrap().unwrap();
        let mip1 = device.texture_storage_array_mip_index(cube, 1).unwrap().unwrap();
        let mip2 = device.texture_storage_array_mip_index(cube, 2).unwrap().unwrap();
        assert_ne!(mip0, mip1);
        assert_ne!(mip1, mip2);
        assert_eq!(device.texture_storage_array_mip_index(cube, 3).unwrap(), None);
        device.destroy_texture(cube).unwrap();

        device.destroy_texture(tex_b).unwrap();
        device.destroy_texture(rt_only).unwrap();
        device.destroy_buffer(ssbo).unwrap();
        device.destroy_buffer(vb).unwrap();
        device.destroy_sampler(smp_b).unwrap();
        device.destroy_sampler(smp_c).unwrap();
        device.wait_idle().unwrap();
    }

    #[test]
    fn vulkan_texture_upload_and_gpu_mipmap_blit_with_validation() {
        use crate::command::{BufferTextureCopy, CommandEncoder, TextureBlitRegion};
        use crate::types::{BarrierBatch, TextureBarrier, TextureSubresourceRange};

        let Ok(instance) = VulkanInstance::new(&InstanceDesc {
            application_name: "replicant_tex_upload_test".to_string(),
            enable_validation: true,
            surface_display: None,
        }) else {
            return;
        };
        let Ok(mut device) = instance.create_device(&DeviceDesc {
            adapter_index: 0,
            label: Some("tex_upload_test_device".to_string()),
            compatible_surface: None,
            ..DeviceDesc::default()
        }) else {
            return;
        };

        let width = 16u32;
        let height = 16u32;
        let mip_levels = 5u32; // 16 -> 8 -> 4 -> 2 -> 1

        let tex = device
            .create_texture(TextureDesc {
                label: Some("checker_mip_tex".to_string()),
                width,
                height,
                depth_or_array_layers: 1,
                mip_levels,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
                dimension: TextureDimension::D2,
            })
            .expect("mipmapped texture creation should succeed");

        let mut pixels = vec![0u8; (width * height * 4) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 4) as usize;
                let bright = ((x / 4 + y / 4) % 2) == 0;
                pixels[idx..idx + 4].copy_from_slice(if bright {
                    &[255, 255, 255, 255]
                } else {
                    &[32, 64, 128, 255]
                });
            }
        }

        let staging = device
            .create_buffer(BufferDesc {
                label: Some("checker_staging".to_string()),
                size_bytes: pixels.len() as u64,
                usage: BufferUsage::COPY_SRC,
                memory: MemoryLocation::CpuToGpu,
            })
            .expect("staging buffer creation should succeed");
        device.write_buffer(staging, 0, &pixels).unwrap();

        let mut encoder = CommandEncoder::new(Backend::Vulkan);
        encoder.pipeline_barriers(&BarrierBatch {
            buffers: Vec::new(),
            textures: vec![TextureBarrier::subresource(
                tex,
                ResourceState::Undefined,
                ResourceState::CopyDst,
                TextureSubresourceRange::single_mip(0, 1),
            )],
        });
        {
            let mut xfer = encoder.begin_transfer_pass();
            xfer.copy_buffer_to_texture(staging, tex, BufferTextureCopy::full_2d(width, height));
        }

        let mut mip_w = width;
        let mut mip_h = height;
        for mip in 0..(mip_levels - 1) {
            encoder.pipeline_barriers(&BarrierBatch {
                buffers: Vec::new(),
                textures: vec![
                    TextureBarrier::subresource(
                        tex,
                        ResourceState::CopyDst,
                        ResourceState::CopySrc,
                        TextureSubresourceRange::single_mip(mip, 1),
                    ),
                    TextureBarrier::subresource(
                        tex,
                        ResourceState::Undefined,
                        ResourceState::CopyDst,
                        TextureSubresourceRange::single_mip(mip + 1, 1),
                    ),
                ],
            });
            {
                let mut xfer = encoder.begin_transfer_pass();
                xfer.blit_texture(
                    tex,
                    tex,
                    TextureBlitRegion::mip_downsample_2d(mip, mip_w, mip_h, 1),
                    FilterMode::Linear,
                );
            }
            mip_w = (mip_w / 2).max(1);
            mip_h = (mip_h / 2).max(1);
        }

        encoder.pipeline_barriers(&BarrierBatch {
            buffers: Vec::new(),
            textures: vec![
                TextureBarrier::subresource(
                    tex,
                    ResourceState::CopySrc,
                    ResourceState::ShaderRead,
                    TextureSubresourceRange::mip_range(0, mip_levels - 1, 1),
                ),
                TextureBarrier::subresource(
                    tex,
                    ResourceState::CopyDst,
                    ResourceState::ShaderRead,
                    TextureSubresourceRange::single_mip(mip_levels - 1, 1),
                ),
            ],
        });

        device
            .submit(&[encoder.finish()], None)
            .expect("mip 0 upload + GPU mipmap blit chain should succeed");

        // Error case 1: staging buffer too small for requested copy region.
        let tiny_buf = device
            .create_buffer(BufferDesc {
                label: Some("tiny_staging".to_string()),
                size_bytes: 16,
                usage: BufferUsage::COPY_SRC,
                memory: MemoryLocation::CpuToGpu,
            })
            .unwrap();
        let mut bad_copy = CommandEncoder::new(Backend::Vulkan);
        {
            let mut xfer = bad_copy.begin_transfer_pass();
            xfer.copy_buffer_to_texture(tiny_buf, tex, BufferTextureCopy::full_2d(width, height));
        }
        assert!(matches!(
            device.submit(&[bad_copy.finish()], None),
            Err(RhiError::ApiError { .. })
        ));

        // Error case 2: out-of-bounds mip level in CopyBufferToTexture.
        let mut bad_mip = CommandEncoder::new(Backend::Vulkan);
        {
            let mut xfer = bad_mip.begin_transfer_pass();
            xfer.copy_buffer_to_texture(staging, tex, BufferTextureCopy::mip_2d(mip_levels, 1, 1));
        }
        assert!(matches!(
            device.submit(&[bad_mip.finish()], None),
            Err(RhiError::ApiError { .. })
        ));

        // Error case 3: out-of-bounds subresource barrier.
        let mut bad_barrier = CommandEncoder::new(Backend::Vulkan);
        bad_barrier.pipeline_barriers(&BarrierBatch {
            buffers: Vec::new(),
            textures: vec![TextureBarrier::subresource(
                tex,
                ResourceState::ShaderRead,
                ResourceState::CopyDst,
                TextureSubresourceRange::single_mip(mip_levels, 1),
            )],
        });
        assert!(matches!(
            device.submit(&[bad_barrier.finish()], None),
            Err(RhiError::ApiError { .. })
        ));

        // Error case 4: out-of-bounds blit destination mip.
        let mut bad_blit = CommandEncoder::new(Backend::Vulkan);
        {
            let mut xfer = bad_blit.begin_transfer_pass();
            xfer.blit_texture(
                tex,
                tex,
                TextureBlitRegion::mip_downsample_2d(mip_levels - 1, 1, 1, 1),
                FilterMode::Linear,
            );
        }
        assert!(matches!(
            device.submit(&[bad_blit.finish()], None),
            Err(RhiError::ApiError { .. })
        ));

        device.destroy_buffer(tiny_buf).unwrap();
        device.destroy_buffer(staging).unwrap();
        device.destroy_texture(tex).unwrap();
        device.wait_idle().unwrap();
    }
}
