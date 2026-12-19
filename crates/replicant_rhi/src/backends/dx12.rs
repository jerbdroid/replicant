use crate::command::CommandBuffer;
use crate::error::{RhiError, RhiResult};
use crate::handles::{BufferId, FenceId, ShaderModuleId, TextureId};
use crate::shader::SlangShaderPackage;
use crate::types::{AdapterInfo, Backend, BufferDesc, DeviceDesc, InstanceDesc, TextureDesc};

/// DirectX 12 backend scaffold (`IDXGIFactory6` / `ID3D12Device` / Enhanced Barriers + DXIL).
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
