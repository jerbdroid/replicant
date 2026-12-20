use crate::command::CommandBuffer;
use crate::error::{RhiError, RhiResult};
use crate::handles::{
    BufferId, FenceId, PipelineId, ShaderModuleId, SurfaceId, SwapchainId, TextureId,
};
use crate::pipeline::GraphicsPipelineDesc;
use crate::shader::SlangShaderPackage;
use crate::surface::{AcquireOutcome, PresentOutcome, RawSurfaceDesc, SwapchainDesc};
use crate::types::{AdapterInfo, Backend, BufferDesc, DeviceDesc, InstanceDesc, TextureDesc};

/// DirectX 12 backend scaffold (`IDXGIFactory6` / `IDXGISwapChain4` / `ID3D12Device` + DXIL).
pub struct Dx12Instance {
    _private: (),
}

impl Dx12Instance {
    pub fn new(_desc: &InstanceDesc) -> RhiResult<Self> {
        if !cfg!(target_os = "windows") {
            return Err(RhiError::BackendUnsupportedOnOs {
                backend: Backend::Dx12,
                os: std::env::consts::OS,
            });
        }

        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "wire `windows` crate (Win32_Graphics_Dxgi + Win32_Graphics_Direct3D12)",
        })
    }

    pub fn create_surface(&mut self, _raw: RawSurfaceDesc) -> RhiResult<SurfaceId> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "HWND DXGI surface registration pending",
        })
    }

    pub fn destroy_surface(&mut self, _id: SurfaceId) -> RhiResult<()> {
        Err(RhiError::InvalidHandle {
            resource_kind: "surface",
        })
    }

    pub fn enumerate_adapters(&self) -> RhiResult<Vec<AdapterInfo>> {
        Ok(Vec::new())
    }

    pub fn create_device(&self, _desc: &DeviceDesc) -> RhiResult<Dx12Device> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "ID3D12Device creation pending `windows` crate integration",
        })
    }
}

pub struct Dx12Device {
    adapter_info: AdapterInfo,
}

impl Dx12Device {
    pub fn adapter_info(&self) -> &AdapterInfo {
        &self.adapter_info
    }

    pub fn create_buffer(&mut self, _desc: BufferDesc) -> RhiResult<BufferId> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "ID3D12Resource buffer allocation pending",
        })
    }

    pub fn write_buffer(&mut self, _id: BufferId, _offset: u64, _data: &[u8]) -> RhiResult<()> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "ID3D12Resource::Map buffer write pending",
        })
    }

    pub fn destroy_buffer(&mut self, _id: BufferId) -> RhiResult<()> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "ID3D12Resource buffer destruction pending",
        })
    }

    pub fn create_texture(&mut self, _desc: TextureDesc) -> RhiResult<TextureId> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "ID3D12Resource texture allocation pending",
        })
    }

    pub fn destroy_texture(&mut self, _id: TextureId) -> RhiResult<()> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "ID3D12Resource texture destruction pending",
        })
    }

    pub fn create_shader_module(&mut self, pkg: &SlangShaderPackage) -> RhiResult<ShaderModuleId> {
        let _dxil = pkg.bytecode_for(Backend::Dx12)?;
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "DXIL bytecode validation & root signature binding pending",
        })
    }

    pub fn destroy_shader_module(&mut self, _id: ShaderModuleId) -> RhiResult<()> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "DXIL shader destruction pending",
        })
    }

    pub fn create_graphics_pipeline(
        &mut self,
        _desc: &GraphicsPipelineDesc,
    ) -> RhiResult<PipelineId> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "ID3D12PipelineState creation pending",
        })
    }

    pub fn destroy_graphics_pipeline(&mut self, _id: PipelineId) -> RhiResult<()> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "ID3D12PipelineState release pending",
        })
    }

    pub fn create_timeline_fence(&mut self, _initial_value: u64) -> RhiResult<FenceId> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "ID3D12Fence creation pending",
        })
    }

    pub fn fence_value(&self, _fence: FenceId) -> RhiResult<u64> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "ID3D12Fence::GetCompletedValue pending",
        })
    }

    pub fn create_swapchain(
        &mut self,
        _instance: &Dx12Instance,
        _surface_id: SurfaceId,
        _desc: &SwapchainDesc,
    ) -> RhiResult<SwapchainId> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "IDXGIFactory4::CreateSwapChainForHwnd pending",
        })
    }

    pub fn reconfigure_swapchain(
        &mut self,
        _instance: &Dx12Instance,
        _swapchain_id: SwapchainId,
        _desc: &SwapchainDesc,
    ) -> RhiResult<()> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "IDXGISwapChain4::ResizeBuffers pending",
        })
    }

    pub fn destroy_swapchain(&mut self, _swapchain_id: SwapchainId) -> RhiResult<()> {
        Err(RhiError::InvalidHandle {
            resource_kind: "swapchain",
        })
    }

    pub fn acquire_next_swapchain_image(
        &mut self,
        _swapchain_id: SwapchainId,
    ) -> RhiResult<AcquireOutcome> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "IDXGISwapChain4::GetCurrentBackBufferIndex pending",
        })
    }

    pub fn present_swapchain(&mut self, _swapchain_id: SwapchainId) -> RhiResult<PresentOutcome> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "IDXGISwapChain4::Present pending",
        })
    }

    pub fn submit(
        &mut self,
        _command_buffers: &[CommandBuffer],
        _signal_fence: Option<(FenceId, u64)>,
    ) -> RhiResult<u64> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Dx12,
            detail: "ID3D12CommandQueue::ExecuteCommandLists pending",
        })
    }

    pub fn wait_idle(&self) -> RhiResult<()> {
        Ok(())
    }
}
