use replicant_rhi::{Device, RhiResult, ShaderModuleId, SlangShaderPackage, SlangTarget};

/// Engine-level Slang shader asset decoupled from the active runtime graphics backend.
///
/// Holds a multi-target `SlangShaderPackage` (SPIR-V + DXIL + MSL) and instantiates
/// the appropriate native shader module on whichever backend `Device` was selected at startup.
#[derive(Debug, Clone)]
pub struct ShaderAsset {
    package: SlangShaderPackage,
}

impl ShaderAsset {
    pub fn new(package: SlangShaderPackage) -> Self {
        Self { package }
    }

    pub fn name(&self) -> &str {
        &self.package.name
    }

    pub fn package(&self) -> &SlangShaderPackage {
        &self.package
    }

    pub fn supports_target(&self, target: SlangTarget) -> bool {
        match target {
            SlangTarget::Spirv => self.package.spirv.is_some(),
            SlangTarget::Dxil => self.package.dxil.is_some(),
            SlangTarget::Msl => self.package.msl.is_some(),
        }
    }

    pub fn instantiate_on_device(&self, device: &mut Device) -> RhiResult<ShaderModuleId> {
        device.create_shader_module(&self.package)
    }
}
