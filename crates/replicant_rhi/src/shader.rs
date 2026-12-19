use std::fmt;

use crate::error::{RhiError, RhiResult};
use crate::types::Backend;

/// Target shader intermediate representation emitted by the Slang compiler (`slangc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlangTarget {
    /// Vulkan 1.3 SPIR-V binary (`slangc -target spirv`).
    Spirv,
    /// DirectX 12 DXIL container (`slangc -target dxil`).
    Dxil,
    /// Apple Metal Shading Language / Metallib (`slangc -target metal` / `metallib`).
    Msl,
}

impl fmt::Display for SlangTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SlangTarget::Spirv => f.write_str("SPIR-V"),
            SlangTarget::Dxil => f.write_str("DXIL"),
            SlangTarget::Msl => f.write_str("MSL"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Compute,
}

/// Reflection metadata extracted from Slang modules to configure root signatures,
/// Vulkan pipeline layouts, and Metal argument buffers uniformly.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShaderReflectionLayout {
    pub push_constant_bytes: u32,
    pub bind_group_count: u32,
}

/// Multi-backend shader bundle compiled from a single `.slang` source module.
///
/// Allows runtime backend selection (`--backend vulkan` vs `--backend dx12` vs `--backend metal`)
/// on the same OS without changing engine material or pass code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlangShaderPackage {
    pub name: String,
    pub entry_point: String,
    pub stage: ShaderStage,
    pub reflection: ShaderReflectionLayout,
    pub spirv: Option<Vec<u8>>,
    pub dxil: Option<Vec<u8>>,
    pub msl: Option<Vec<u8>>,
}

impl SlangShaderPackage {
    pub fn new(name: impl Into<String>, entry_point: impl Into<String>, stage: ShaderStage) -> Self {
        Self {
            name: name.into(),
            entry_point: entry_point.into(),
            stage,
            reflection: ShaderReflectionLayout::default(),
            spirv: None,
            dxil: None,
            msl: None,
        }
    }

    pub fn with_reflection(mut self, reflection: ShaderReflectionLayout) -> Self {
        self.reflection = reflection;
        self
    }

    pub fn with_spirv(mut self, bytes: Vec<u8>) -> Self {
        self.spirv = Some(bytes);
        self
    }

    pub fn with_dxil(mut self, bytes: Vec<u8>) -> Self {
        self.dxil = Some(bytes);
        self
    }

    pub fn with_msl(mut self, bytes: Vec<u8>) -> Self {
        self.msl = Some(bytes);
        self
    }

    /// Selects the compiled Slang target binary matching the active runtime `Backend`.
    pub fn bytecode_for(&self, backend: Backend) -> RhiResult<&[u8]> {
        let bytes = match backend.slang_target() {
            SlangTarget::Spirv => self.spirv.as_deref(),
            SlangTarget::Dxil => self.dxil.as_deref(),
            SlangTarget::Msl => self.msl.as_deref(),
        };

        bytes.ok_or_else(|| RhiError::MissingShaderTarget {
            shader_name: self.name.clone(),
            backend,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_slang_bytecode_matching_runtime_backend() {
        let pkg = SlangShaderPackage::new("tonemap", "cs_main", ShaderStage::Compute)
            .with_spirv(vec![0x03, 0x02, 0x23, 0x07])
            .with_dxil(b"DXBC".to_vec());

        assert_eq!(pkg.bytecode_for(Backend::Vulkan).unwrap(), &[0x03, 0x02, 0x23, 0x07]);
        assert_eq!(pkg.bytecode_for(Backend::Dx12).unwrap(), b"DXBC");
        assert!(matches!(
            pkg.bytecode_for(Backend::Metal),
            Err(RhiError::MissingShaderTarget {
                backend: Backend::Metal,
                ..
            })
        ));
    }
}
