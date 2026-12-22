use std::collections::HashMap;
use std::ops::Deref;

use replicant_assets::{
    Asset, AssetDependency, AssetError, AssetLoader, GpuUploadContext, LoadContext,
    LoadedDependencies,
};
use replicant_io::{VfsPath, VfsUri};

use crate::decode::{
    DecodedGltfScene, collect_external_dependencies, decode_gltf_scene, parse_gltf_document,
};
use crate::loader::{GltfUploadConfig, LoadedGltf, upload_decoded_scene};

/// CPU-decoded glTF 2.0 / GLB payload produced off-thread by [`GltfAssetLoader`].
#[derive(Debug, Clone)]
pub struct DecodedGltfAsset {
    pub path: VfsPath,
    pub scene: DecodedGltfScene,
    pub config: GltfUploadConfig,
}

/// Managed glTF 2.0 / GLB scene asset integrated with [`replicant_assets::AssetServer`].
///
/// Derefs to [`LoadedGltf`] so existing scene spawners (e.g. `spawn_gltf_scene`) work directly
/// with `&GltfAsset`. Automatically retires all owned GPU meshes, materials, and textures when
/// the last strong [`replicant_assets::Handle<GltfAsset>`] is dropped.
#[derive(Debug, Clone)]
pub struct GltfAsset {
    pub loaded: LoadedGltf,
}

impl Deref for GltfAsset {
    type Target = LoadedGltf;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.loaded
    }
}

impl Asset for GltfAsset {
    type Decoded = DecodedGltfAsset;

    fn upload_gpu(
        decoded: Self::Decoded,
        existing: Option<&mut Self>,
        ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError> {
        let engine = ctx.engine.as_deref_mut().ok_or_else(|| {
            AssetError::GpuUpload("GraphicsEngine is required to upload GltfAsset".to_string())
        })?;
        let meshes = ctx.meshes.as_deref_mut().ok_or_else(|| {
            AssetError::GpuUpload("MeshRegistry is required to upload GltfAsset".to_string())
        })?;
        let materials = ctx.materials.as_deref_mut().ok_or_else(|| {
            AssetError::GpuUpload("MaterialRegistry is required to upload GltfAsset".to_string())
        })?;
        let textures = ctx.textures.as_deref_mut().ok_or_else(|| {
            AssetError::GpuUpload("TextureRegistry is required to upload GltfAsset".to_string())
        })?;
        let samplers = ctx.samplers.as_deref_mut().ok_or_else(|| {
            AssetError::GpuUpload("SamplerCache is required to upload GltfAsset".to_string())
        })?;
        let pipelines = ctx.pipelines.as_deref_mut().ok_or_else(|| {
            AssetError::GpuUpload("PipelineRegistry is required to upload GltfAsset".to_string())
        })?;
        let shaders = ctx.shaders.as_deref_mut().ok_or_else(|| {
            AssetError::GpuUpload("ShaderLibrary is required to upload GltfAsset".to_string())
        })?;
        let layouts = ctx.layouts.ok_or_else(|| {
            AssetError::GpuUpload(
                "VertexLayoutRegistry is required to upload GltfAsset".to_string(),
            )
        })?;

        let new_loaded = upload_decoded_scene(
            decoded.path,
            &decoded.scene,
            engine,
            &decoded.config,
            meshes,
            materials,
            textures,
            samplers,
            pipelines,
            shaders,
            layouts,
        )
        .map_err(|err| AssetError::GpuUpload(err.to_string()))?;

        // On hot-reload, retire the previous GPU resources only after the new upload succeeds.
        if let Some(old) = existing {
            let _ = old.loaded.retire(engine, meshes, materials, textures);
        }

        Ok(Self { loaded: new_loaded })
    }

    fn retire_gpu(self, ctx: &mut GpuUploadContext<'_>) -> Result<(), AssetError> {
        if let (Some(engine), Some(meshes), Some(materials), Some(textures)) = (
            ctx.engine.as_deref_mut(),
            ctx.meshes.as_deref_mut(),
            ctx.materials.as_deref_mut(),
            ctx.textures.as_deref_mut(),
        ) {
            self.loaded
                .retire(engine, meshes, materials, textures)
                .map_err(|err| AssetError::GpuUpload(err.to_string()))?;
        }
        Ok(())
    }
}

/// [`AssetLoader`] implementation for `.gltf` and `.glb` scenes on [`replicant_assets::AssetServer`].
///
/// Automatically declares external `.bin` buffers and external images (`.ktx2`, `.png`, `.jpg`)
/// in `AssetGraph` so dependency fan-out and hot-reload invalidation work out of the box.
#[derive(Debug, Clone)]
pub struct GltfAssetLoader {
    config: GltfUploadConfig,
}

impl GltfAssetLoader {
    #[must_use]
    pub fn new(config: GltfUploadConfig) -> Self {
        Self { config }
    }

    #[inline]
    #[must_use]
    pub fn config(&self) -> &GltfUploadConfig {
        &self.config
    }
}

impl AssetLoader for GltfAssetLoader {
    type Asset = GltfAsset;

    fn extensions(&self) -> &[&str] {
        &["glb", "gltf"]
    }

    fn discover_dependencies(
        &self,
        bytes: &[u8],
        ctx: &LoadContext,
    ) -> Result<Vec<AssetDependency>, AssetError> {
        let doc = parse_gltf_document(bytes).map_err(|err| AssetError::Decode(err.to_string()))?;
        let dep_paths = collect_external_dependencies(&doc, ctx.path().path())
            .map_err(|err| AssetError::Decode(err.to_string()))?;

        let domain = ctx.uri().domain;
        Ok(dep_paths
            .into_iter()
            .map(|p| AssetDependency::raw_file(VfsUri::new(domain, p)))
            .collect())
    }

    fn decode(
        &self,
        bytes: &[u8],
        deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<DecodedGltfAsset, AssetError> {
        let doc = parse_gltf_document(bytes).map_err(|err| AssetError::Decode(err.to_string()))?;
        let dep_paths = collect_external_dependencies(&doc, ctx.path().path())
            .map_err(|err| AssetError::Decode(err.to_string()))?;

        let domain = ctx.uri().domain;
        let mut external_files = HashMap::with_capacity(dep_paths.len());
        for dep_path in dep_paths {
            let uri = VfsUri::new(domain, dep_path.clone());
            let raw = deps.raw_bytes(&uri).ok_or_else(|| {
                AssetError::Decode(format!("missing resolved glTF dependency '{uri}'"))
            })?;
            external_files.insert(dep_path, raw.to_vec());
        }

        let scene = decode_gltf_scene(bytes, ctx.path().path(), &external_files)
            .map_err(|err| AssetError::Decode(err.to_string()))?;

        Ok(DecodedGltfAsset {
            path: ctx.path().path().clone(),
            scene,
            config: self.config.clone(),
        })
    }
}
