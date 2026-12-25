//! Managed [`ScriptModuleAsset`] and [`ScriptModuleAssetLoader`] for loading `.wasm`
//! script modules asynchronously through `replicant_assets::AssetServer`.

use std::sync::Arc;

use replicant_assets::{
    Asset, AssetError, AssetLoader, AssetPath, GpuUploadContext, LoadContext, LoadedDependencies,
};

const WASM_MAGIC: [u8; 4] = [0x00, 0x61, 0x73, 0x6D]; // "\0asm"

/// Managed WebAssembly script module asset loaded via [`replicant_assets::AssetServer`].
///
/// Pure CPU asset (`upload_gpu` is a no-op) holding validated `.wasm` bytecode ready to
/// be instantiated into a [`crate::WasmRuntime`].
#[derive(Debug, Clone)]
pub struct ScriptModuleAsset {
    pub path: AssetPath,
    pub wasm_bytes: Arc<[u8]>,
}

impl Asset for ScriptModuleAsset {
    type Decoded = Self;

    fn upload_gpu(
        decoded: Self::Decoded,
        _existing: Option<&mut Self>,
        _ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError> {
        Ok(decoded)
    }
}

/// [`AssetLoader`] for `.wasm` script modules on `AssetServer`.
#[derive(Debug, Default, Clone, Copy)]
pub struct ScriptModuleAssetLoader;

impl ScriptModuleAssetLoader {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl AssetLoader for ScriptModuleAssetLoader {
    type Asset = ScriptModuleAsset;

    fn extensions(&self) -> &'static [&'static str] {
        &["wasm"]
    }

    fn decode(
        &self,
        bytes: &[u8],
        _deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<<Self::Asset as Asset>::Decoded, AssetError> {
        if bytes.len() < 8 || bytes[..4] != WASM_MAGIC {
            return Err(AssetError::Decode(format!(
                "'{}' is not a valid WebAssembly binary (missing \\0asm magic header)",
                ctx.path()
            )));
        }
        Ok(ScriptModuleAsset {
            path: ctx.path().clone(),
            wasm_bytes: Arc::from(bytes),
        })
    }
}
