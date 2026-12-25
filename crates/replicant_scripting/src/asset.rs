//! Managed [`ScriptModuleAsset`] and [`ScriptModuleAssetLoader`] for loading `.wasm`
//! script modules asynchronously through `replicant_assets::AssetServer`.

use std::sync::Arc;

use replicant_assets::{
    Asset, AssetError, AssetLoader, AssetPath, GpuUploadContext, LoadContext, LoadedDependencies,
};

#[cfg(feature = "wasm")]
use crate::wasm_runtime::compile_module_large_stack;

const WASM_MAGIC: [u8; 4] = [0x00, 0x61, 0x73, 0x6D]; // "\0asm"

/// Managed WebAssembly script module asset loaded via [`replicant_assets::AssetServer`].
///
/// Pure CPU asset (`upload_gpu` is a no-op) holding validated `.wasm` bytecode and (when
/// the `wasm` feature is enabled) a pre-compiled `wasmtime::Module` compiled off the main
/// thread during `AssetLoader::decode`.
#[derive(Clone)]
pub struct ScriptModuleAsset {
    pub path: AssetPath,
    pub wasm_bytes: Arc<[u8]>,
    #[cfg(feature = "wasm")]
    pub engine: wasmtime::Engine,
    #[cfg(feature = "wasm")]
    pub compiled_module: wasmtime::Module,
}

impl std::fmt::Debug for ScriptModuleAsset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScriptModuleAsset")
            .field("path", &self.path)
            .field("wasm_bytes_len", &self.wasm_bytes.len())
            .finish()
    }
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
#[derive(Clone)]
pub struct ScriptModuleAssetLoader {
    #[cfg(feature = "wasm")]
    engine: wasmtime::Engine,
}

impl Default for ScriptModuleAssetLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for ScriptModuleAssetLoader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScriptModuleAssetLoader").finish()
    }
}

impl ScriptModuleAssetLoader {
    #[must_use]
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "wasm")]
            engine: wasmtime::Engine::default(),
        }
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
        #[cfg(feature = "wasm")]
        let compiled_module = compile_module_large_stack(&self.engine, bytes)
            .map_err(|e| AssetError::Decode(e.to_string()))?;

        Ok(ScriptModuleAsset {
            path: ctx.path().clone(),
            wasm_bytes: Arc::from(bytes),
            #[cfg(feature = "wasm")]
            engine: self.engine.clone(),
            #[cfg(feature = "wasm")]
            compiled_module,
        })
    }
}
