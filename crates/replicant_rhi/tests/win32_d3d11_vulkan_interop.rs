#![cfg(target_os = "windows")]

use replicant_rhi::{
    Backend, BarrierBatch, ColorAttachmentDesc, DeviceDesc, ExternalSemaphoreHandle,
    ExternalTextureHandle, Instance, InstanceDesc, LoadOp, RenderPassDesc, ResourceState, StoreOp,
    TextureBarrier, TextureDesc, TextureDimension, TextureFormat, TextureUsage,
};
use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, HMODULE, LUID};
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_CPU_ACCESS_READ,
    D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_FENCE_FLAG_SHARED, D3D11_MAP_READ,
    D3D11_MAPPED_SUBRESOURCE, D3D11_RESOURCE_MISC_SHARED, D3D11_RESOURCE_MISC_SHARED_NTHANDLE,
    D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_USAGE_STAGING,
    D3D11CreateDevice, ID3D11Device, ID3D11Device5, ID3D11DeviceContext, ID3D11DeviceContext4,
    ID3D11Fence, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_SHARED_RESOURCE_READ, DXGI_SHARED_RESOURCE_WRITE, IDXGIAdapter1,
    IDXGIFactory1, IDXGIResource1,
};
use windows::core::Interface;

fn luid_to_bytes(luid: LUID) -> [u8; 8] {
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(&luid.LowPart.to_le_bytes());
    out[4..].copy_from_slice(&luid.HighPart.to_le_bytes());
    out
}

#[test]
fn vulkan_renders_into_d3d11_shared_nt_handle_texture_zero_copy() {
    let Ok(vk_instance) = Instance::new(Backend::Vulkan, &InstanceDesc::default()) else {
        return;
    };
    let Ok(vk_adapters) = vk_instance.enumerate_adapters() else {
        return;
    };
    if vk_adapters.is_empty() {
        return;
    }

    // Create a D3D11 device on the first DXGI adapter that matches a Vulkan adapter's LUID.
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1().expect("CreateDXGIFactory1") };
    let mut chosen_pair: Option<(IDXGIAdapter1, usize)> = None;
    for i in 0..16 {
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(i) }) else {
            break;
        };
        let desc = unsafe { adapter.GetDesc1().expect("GetDesc1") };
        let luid = luid_to_bytes(desc.AdapterLuid);
        if let Some(vk_adapter) = vk_adapters.iter().find(|a| a.luid == Some(luid)) {
            chosen_pair = Some((adapter, vk_adapter.adapter_index));
            break;
        }
    }

    let Some((dxgi_adapter, vk_adapter_index)) = chosen_pair else {
        panic!("no DXGI adapter LUID matched any enumerated Vulkan adapter");
    };

    let mut d3d_device: Option<ID3D11Device> = None;
    let mut d3d_context: Option<ID3D11DeviceContext> = None;
    unsafe {
        D3D11CreateDevice(
            &dxgi_adapter,
            D3D_DRIVER_TYPE_UNKNOWN,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(&[D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0]),
            D3D11_SDK_VERSION,
            Some(&mut d3d_device),
            None,
            Some(&mut d3d_context),
        )
        .expect("D3D11CreateDevice");
    }
    let d3d_device = d3d_device.expect("ID3D11Device");
    let d3d_context = d3d_context.expect("ID3D11DeviceContext");

    let mut vk_device = vk_instance
        .create_device(&DeviceDesc {
            adapter_index: vk_adapter_index,
            label: Some("interop_test_vk".to_string()),
            ..DeviceDesc::default()
        })
        .expect("Vulkan create_device");

    assert!(
        vk_device.supports_external_memory_win32(),
        "expected VK_KHR_external_memory_win32 D3D11_TEXTURE import support on Windows"
    );

    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 64;

    let shared_desc = D3D11_TEXTURE2D_DESC {
        Width: WIDTH,
        Height: HEIGHT,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0) as u32,
        CPUAccessFlags: 0,
        MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED.0) as u32,
    };

    let mut shared_tex: Option<ID3D11Texture2D> = None;
    unsafe {
        d3d_device
            .CreateTexture2D(&shared_desc, None, Some(&mut shared_tex))
            .expect("CreateTexture2D (shared)");
    }
    let shared_tex = shared_tex.expect("shared ID3D11Texture2D");

    let dxgi_resource: IDXGIResource1 = shared_tex.cast().expect("cast IDXGIResource1");
    let nt_handle = unsafe {
        dxgi_resource
            .CreateSharedHandle(
                None,
                (DXGI_SHARED_RESOURCE_READ.0 | DXGI_SHARED_RESOURCE_WRITE.0) as u32,
                None,
            )
            .expect("CreateSharedHandle")
    };

    let vk_tex = vk_device
        .import_shared_texture(
            TextureDesc {
                label: Some("interop_shared_bgra".to_string()),
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: TextureFormat::Bgra8Unorm,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                dimension: TextureDimension::D2,
            },
            ExternalTextureHandle::Win32D3d11NtHandle(nt_handle.0 as isize),
        )
        .expect("import_shared_texture");

    // Clear the imported texture in Vulkan to RGBA = (0.25, 0.50, 0.75, 1.0)
    // -> BGRA8 bytes = [191, 128, 64, 255].
    let mut encoder = vk_device.create_command_encoder();
    encoder.pipeline_barriers(&BarrierBatch {
        buffers: Vec::new(),
        textures: vec![TextureBarrier::whole(
            vk_tex,
            ResourceState::Undefined,
            ResourceState::ColorAttachmentWrite,
        )],
    });
    {
        let _pass = encoder.begin_render_pass(RenderPassDesc {
            label: Some("interop_clear".to_string()),
            color_attachments: vec![ColorAttachmentDesc {
                texture: vk_tex,
                load_op: LoadOp::Clear([0.25, 0.50, 0.75, 1.0]),
                store_op: StoreOp::Store,
            }],
            depth_attachment: None,
        });
    }
    encoder.pipeline_barriers(&BarrierBatch {
        buffers: Vec::new(),
        textures: vec![TextureBarrier::whole(
            vk_tex,
            ResourceState::ColorAttachmentWrite,
            ResourceState::ExternalRead,
        )],
    });

    let cmd = encoder.finish();
    vk_device.submit(&[cmd], None).expect("Vulkan submit");

    // Read back via D3D11 staging texture to prove D3D11 sees Vulkan's rendered pixels directly.
    let staging_desc = D3D11_TEXTURE2D_DESC {
        Width: WIDTH,
        Height: HEIGHT,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_STAGING,
        BindFlags: 0,
        CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
        MiscFlags: 0,
    };
    let mut staging_tex: Option<ID3D11Texture2D> = None;
    unsafe {
        d3d_device
            .CreateTexture2D(&staging_desc, None, Some(&mut staging_tex))
            .expect("CreateTexture2D (staging)");
    }
    let staging_tex = staging_tex.expect("staging ID3D11Texture2D");

    unsafe {
        d3d_context.CopyResource(&staging_tex, &shared_tex);
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        d3d_context
            .Map(&staging_tex, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
            .expect("D3D11 Map");

        let row_pitch = mapped.RowPitch as usize;
        let data = std::slice::from_raw_parts(mapped.pData as *const u8, row_pitch * HEIGHT as usize);

        for &(x, y) in &[(0usize, 0usize), (31, 31), (63, 63)] {
            let offset = y * row_pitch + x * 4;
            let bgra = [data[offset], data[offset + 1], data[offset + 2], data[offset + 3]];
            assert!(
                (bgra[0] as i32 - 191).abs() <= 1
                    && (bgra[1] as i32 - 128).abs() <= 1
                    && (bgra[2] as i32 - 64).abs() <= 1
                    && bgra[3] == 255,
                "pixel ({x},{y}) mismatch: got BGRA {bgra:?}, expected ~[191, 128, 64, 255]"
            );
        }

        d3d_context.Unmap(&staging_tex, 0);
    }

    vk_device.destroy_texture(vk_tex).expect("destroy_texture");
    unsafe {
        let _ = CloseHandle(nt_handle);
    }
}

#[test]
fn vulkan_signals_shared_d3d11_timeline_fence_on_gpu() {
    let Ok(vk_instance) = Instance::new(Backend::Vulkan, &InstanceDesc::default()) else {
        return;
    };
    let Ok(vk_adapters) = vk_instance.enumerate_adapters() else {
        return;
    };
    if vk_adapters.is_empty() {
        return;
    }

    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1().expect("CreateDXGIFactory1") };
    let mut chosen_pair: Option<(IDXGIAdapter1, usize)> = None;
    for i in 0..16 {
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(i) }) else {
            break;
        };
        let desc = unsafe { adapter.GetDesc1().expect("GetDesc1") };
        let luid = luid_to_bytes(desc.AdapterLuid);
        if let Some(vk_adapter) = vk_adapters.iter().find(|a| a.luid == Some(luid)) {
            chosen_pair = Some((adapter, vk_adapter.adapter_index));
            break;
        }
    }
    let Some((dxgi_adapter, vk_adapter_index)) = chosen_pair else {
        panic!("no DXGI adapter LUID matched any enumerated Vulkan adapter");
    };

    let mut d3d_device: Option<ID3D11Device> = None;
    let mut d3d_context: Option<ID3D11DeviceContext> = None;
    unsafe {
        D3D11CreateDevice(
            &dxgi_adapter,
            D3D_DRIVER_TYPE_UNKNOWN,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(&[D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0]),
            D3D11_SDK_VERSION,
            Some(&mut d3d_device),
            None,
            Some(&mut d3d_context),
        )
        .expect("D3D11CreateDevice");
    }
    let d3d_device = d3d_device.expect("ID3D11Device");
    let d3d_context = d3d_context.expect("ID3D11DeviceContext");
    let d3d_device5: ID3D11Device5 = d3d_device.cast().expect("ID3D11Device5");
    let d3d_context4: ID3D11DeviceContext4 = d3d_context.cast().expect("ID3D11DeviceContext4");

    let mut vk_device = vk_instance
        .create_device(&DeviceDesc {
            adapter_index: vk_adapter_index,
            label: Some("interop_fence_test_vk".to_string()),
            ..DeviceDesc::default()
        })
        .expect("Vulkan create_device");

    assert!(
        vk_device.supports_external_semaphore_win32(),
        "expected VK_KHR_external_semaphore_win32 D3D12_FENCE support on Windows"
    );

    let mut d3d_fence: Option<ID3D11Fence> = None;
    unsafe {
        d3d_device5
            .CreateFence(0, D3D11_FENCE_FLAG_SHARED, &mut d3d_fence)
            .expect("ID3D11Device5::CreateFence");
    }
    let d3d_fence = d3d_fence.expect("ID3D11Fence");
    let fence_nt_handle = unsafe {
        d3d_fence
            .CreateSharedHandle(None, GENERIC_ALL.0, None)
            .expect("ID3D11Fence::CreateSharedHandle")
    };

    let vk_fence = vk_device
        .import_shared_timeline_fence(
            0,
            ExternalSemaphoreHandle::Win32D3d12FenceNtHandle(fence_nt_handle.0 as isize),
        )
        .expect("import_shared_timeline_fence");

    let encoder = vk_device.create_command_encoder();
    let cmd = encoder.finish();
    vk_device
        .submit_with_external_sync(&[cmd], None, None, Some((vk_fence, 1)))
        .expect("Vulkan submit_with_external_sync");

    unsafe {
        d3d_context4
            .Wait(&d3d_fence, 1)
            .expect("ID3D11DeviceContext4::Wait");
        d3d_context4.Flush();
    }

    assert!(
        vk_device.fence_value(vk_fence).expect("fence_value") >= 1,
        "expected Vulkan timeline semaphore counter >= 1"
    );
    assert!(
        unsafe { d3d_fence.GetCompletedValue() } >= 1,
        "expected D3D11 shared fence completed value >= 1"
    );

    vk_device.destroy_fence(vk_fence).expect("destroy_fence");
    unsafe {
        let _ = CloseHandle(fence_nt_handle);
    }
}
