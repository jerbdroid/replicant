use crate::command::CommandBuffer;
use crate::error::{RhiError, RhiResult};
use crate::handles::{BufferId, FenceId, ShaderModuleId, TextureId};
use crate::shader::SlangShaderPackage;
use crate::types::{AdapterInfo, Backend, BufferDesc, DeviceDesc, InstanceDesc, TextureDesc};

/// Apple Metal 3 backend scaffold (`MTLDevice` / `MTLCommandQueue` / `MTLSharedEvent` + MSL).
pub struct MetalInstance {
    _private: (),
}

impl MetalInstance {
    pub fn new(_desc: &InstanceDesc) -> RhiResult<Self> {
        if !cfg!(target_vendor = "apple") {
            return Err(RhiError::BackendUnsupportedOnOs {
                backend: Backend::Metal,
                os: std::env::consts::OS,
            });
        }

        Err(RhiError::BackendNotImplemented {
            backend: Backend::Metal,
            detail: "wire `objc2-metal` (MTLCopyAllDevices / MTLCreateSystemDefaultDevice)",
        })
    }

    pub fn enumerate_adapters(&self) -> RhiResult<Vec<AdapterInfo>> {
        Ok(Vec::new())
    }

    pub fn create_device(&self, _desc: &DeviceDesc) -> RhiResult<MetalDevice> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Metal,
            detail: "MTLDevice queue initialization pending `objc2-metal` integration",
        })
    }
}

pub struct MetalDevice {
    adapter_info: AdapterInfo,
}

impl MetalDevice {
    pub fn adapter_info(&self) -> &AdapterInfo {
        &self.adapter_info
    }

    pub fn create_buffer(&mut self, _desc: BufferDesc) -> RhiResult<BufferId> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Metal,
            detail: "MTLBuffer allocation pending",
        })
    }

    pub fn destroy_buffer(&mut self, _id: BufferId) -> RhiResult<()> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Metal,
            detail: "MTLBuffer release pending",
        })
    }

    pub fn create_texture(&mut self, _desc: TextureDesc) -> RhiResult<TextureId> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Metal,
            detail: "MTLTexture allocation pending",
        })
    }

    pub fn destroy_texture(&mut self, _id: TextureId) -> RhiResult<()> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Metal,
            detail: "MTLTexture release pending",
        })
    }

    pub fn create_shader_module(&mut self, pkg: &SlangShaderPackage) -> RhiResult<ShaderModuleId> {
        let _msl = pkg.bytecode_for(Backend::Metal)?;
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Metal,
            detail: "MTLLibrary creation from Slang MSL/Metallib pending",
        })
    }

    pub fn destroy_shader_module(&mut self, _id: ShaderModuleId) -> RhiResult<()> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Metal,
            detail: "MTLLibrary release pending",
        })
    }

    pub fn create_timeline_fence(&mut self, _initial_value: u64) -> RhiResult<FenceId> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Metal,
            detail: "MTLSharedEvent creation pending",
        })
    }

    pub fn fence_value(&self, _fence: FenceId) -> RhiResult<u64> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Metal,
            detail: "MTLSharedEvent::signaledValue pending",
        })
    }

    pub fn submit(
        &mut self,
        _command_buffers: &[CommandBuffer],
        _signal_fence: Option<(FenceId, u64)>,
    ) -> RhiResult<u64> {
        Err(RhiError::BackendNotImplemented {
            backend: Backend::Metal,
            detail: "MTLCommandBuffer commit pending",
        })
    }

    pub fn wait_idle(&self) -> RhiResult<()> {
        Ok(())
    }
}
