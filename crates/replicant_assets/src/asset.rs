use std::any::TypeId;
use std::collections::HashMap;

use replicant_gfx::{
    GraphicsEngine, MaterialRegistry, MeshRegistry, PipelineRegistry, SamplerCache, ShaderLibrary,
    TextureRegistry, VertexLayoutRegistry,
};
use replicant_io::{VfsPath, VfsUri};

use crate::error::AssetError;
use crate::handle::{AssetPath, Handle, UntypedHandle};

/// Lifecycle state of an asset tracked by [`crate::AssetServer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadState {
    Queued,
    LoadingIo,
    LoadingDeps,
    Decoding,
    Uploading,
    Loaded,
    Failed(AssetError),
}

impl LoadState {
    #[inline]
    #[must_use]
    pub const fn is_loaded(&self) -> bool {
        matches!(self, Self::Loaded)
    }

    #[inline]
    #[must_use]
    pub const fn is_failed(&self) -> bool {
        matches!(self, Self::Failed(_))
    }

    #[inline]
    #[must_use]
    pub const fn is_pending(&self) -> bool {
        matches!(
            self,
            Self::Queued | Self::LoadingIo | Self::LoadingDeps | Self::Decoding | Self::Uploading
        )
    }
}

/// Main-thread GPU context passed into [`Asset::upload_gpu`] and [`Asset::retire_gpu`].
///
/// Supports a pure-CPU headless mode (`GpuUploadContext::cpu_only()`) for unit tests and
/// non-GPU assets that do not require a live [`GraphicsEngine`].
pub struct GpuUploadContext<'a> {
    pub engine: Option<&'a mut GraphicsEngine>,
    pub textures: Option<&'a mut TextureRegistry>,
    pub meshes: Option<&'a mut MeshRegistry>,
    pub materials: Option<&'a mut MaterialRegistry>,
    pub pipelines: Option<&'a mut PipelineRegistry>,
    pub shaders: Option<&'a mut ShaderLibrary>,
    pub samplers: Option<&'a mut SamplerCache>,
    pub layouts: Option<&'a VertexLayoutRegistry>,
}

impl<'a> GpuUploadContext<'a> {
    /// Creates a pure-CPU context with no GPU device attached (ideal for CPU-only assets and tests).
    #[must_use]
    pub fn cpu_only() -> Self {
        Self {
            engine: None,
            textures: None,
            meshes: None,
            materials: None,
            pipelines: None,
            shaders: None,
            samplers: None,
            layouts: None,
        }
    }

    /// Creates a full main-thread GPU upload context wired to all `replicant_gfx` registries.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        engine: &'a mut GraphicsEngine,
        textures: &'a mut TextureRegistry,
        meshes: &'a mut MeshRegistry,
        materials: &'a mut MaterialRegistry,
        pipelines: &'a mut PipelineRegistry,
        shaders: &'a mut ShaderLibrary,
        samplers: &'a mut SamplerCache,
        layouts: &'a VertexLayoutRegistry,
    ) -> Self {
        Self {
            engine: Some(engine),
            textures: Some(textures),
            meshes: Some(meshes),
            materials: Some(materials),
            pipelines: Some(pipelines),
            shaders: Some(shaders),
            samplers: Some(samplers),
            layouts: Some(layouts),
        }
    }

    pub fn engine_mut(&mut self) -> Result<&mut GraphicsEngine, AssetError> {
        self.engine.as_deref_mut().ok_or_else(|| {
            AssetError::GpuUpload("GraphicsEngine is not attached to GpuUploadContext".to_string())
        })
    }
}

/// Core trait implemented by every managed engine asset type.
///
/// Enforces Replicant's split-thread architecture:
/// - [`Asset::Decoded`] is produced off the main thread by an [`AssetLoader`].
/// - [`Asset::upload_gpu`] and [`Asset::retire_gpu`] run exclusively on the main thread.
pub trait Asset: Send + Sync + 'static {
    /// CPU-side decoded payload produced by [`AssetLoader::decode`] off the main thread.
    type Decoded: Send + 'static;

    /// Commits a decoded payload into a live asset on the main thread.
    ///
    /// When `existing` is `Some`, this is a hot-reload into an existing slot so the
    /// implementation may swap GPU resources in place (e.g. bindless slot replacement).
    fn upload_gpu(
        decoded: Self::Decoded,
        existing: Option<&mut Self>,
        ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError>
    where
        Self: Sized;

    /// Retires any GPU resources owned by this asset when its strong ref-count hits 0.
    fn retire_gpu(self, _ctx: &mut GpuUploadContext<'_>) -> Result<(), AssetError>
    where
        Self: Sized,
    {
        Ok(())
    }
}

/// Dependency declared by an [`AssetLoader::discover_dependencies`] call.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum AssetDependency {
    /// Raw file loaded through `replicant_io::FileSystem` (e.g. `.bin` buffers, `.slang` headers).
    RawFile(VfsUri),
    /// First-class managed asset loaded through [`crate::AssetServer`].
    TypedAsset {
        type_id: TypeId,
        path: AssetPath,
    },
}

impl AssetDependency {
    /// Declares a raw VFS file dependency.
    #[must_use]
    pub fn raw_file(uri: VfsUri) -> Self {
        Self::RawFile(uri)
    }

    /// Declares a strongly typed managed asset dependency.
    #[must_use]
    pub fn asset<T: Asset>(path: AssetPath) -> Self {
        Self::TypedAsset {
            type_id: TypeId::of::<T>(),
            path,
        }
    }
}

/// Read-only context supplied to [`AssetLoader::discover_dependencies`] and [`AssetLoader::decode`].
#[derive(Debug, Clone)]
pub struct LoadContext {
    path: AssetPath,
}

impl LoadContext {
    #[must_use]
    pub fn new(path: AssetPath) -> Self {
        Self { path }
    }

    #[inline]
    #[must_use]
    pub fn path(&self) -> &AssetPath {
        &self.path
    }

    #[inline]
    #[must_use]
    pub fn uri(&self) -> &VfsUri {
        self.path.uri()
    }

    /// Resolves a relative path (including `./` and `../` segments) against this asset's parent directory.
    pub fn resolve_relative(&self, relative: &str) -> Result<VfsUri, AssetError> {
        if relative.contains("://") {
            return VfsUri::parse(relative).map_err(|e| AssetError::InvalidUri(e.to_string()));
        }

        let mut segments: Vec<String> = self
            .uri()
            .path
            .parent()
            .map(|p| p.segments().map(ToString::to_string).collect())
            .unwrap_or_default();

        for part in relative.split('/') {
            match part {
                "" | "." => {}
                ".." => {
                    if segments.pop().is_none() {
                        return Err(AssetError::InvalidUri(format!(
                            "relative path '{relative}' escapes VFS root from '{}'",
                            self.uri()
                        )));
                    }
                }
                other => segments.push(other.to_string()),
            }
        }

        let joined = segments.join("/");
        let vfs_path = VfsPath::new(joined).map_err(|e| AssetError::InvalidUri(e.to_string()))?;
        Ok(VfsUri::new(self.uri().domain, vfs_path))
    }
}

/// Resolved dependencies supplied to [`AssetLoader::decode`].
#[derive(Debug, Default, Clone)]
pub struct LoadedDependencies {
    raw_files: HashMap<VfsUri, Vec<u8>>,
    typed_assets: HashMap<AssetPath, UntypedHandle>,
}

impl LoadedDependencies {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn insert_raw(&mut self, uri: VfsUri, bytes: Vec<u8>) {
        self.raw_files.insert(uri, bytes);
    }

    pub(crate) fn insert_typed(&mut self, path: AssetPath, handle: UntypedHandle) {
        self.typed_assets.insert(path, handle);
    }

    #[must_use]
    pub fn raw_bytes(&self, uri: &VfsUri) -> Option<&[u8]> {
        self.raw_files.get(uri).map(Vec::as_slice)
    }

    #[must_use]
    pub fn handle<T: Asset>(&self, path: &AssetPath) -> Option<Handle<T>> {
        self.typed_assets
            .get(path)
            .and_then(UntypedHandle::clone_typed::<T>)
    }

    #[must_use]
    pub fn untyped_handle(&self, path: &AssetPath) -> Option<&UntypedHandle> {
        self.typed_assets.get(path)
    }
}

/// Pluggable decoder for one or more file extensions targeting [`Self::Asset`].
pub trait AssetLoader: Send + Sync + 'static {
    type Asset: Asset;

    /// Lowercase file extensions handled by this loader (without leading `.`), e.g. `&["ktx2", "png"]`.
    fn extensions(&self) -> &[&str];

    /// Inspects raw root bytes to declare external raw-file or typed-asset dependencies
    /// that must be fetched before [`Self::decode`] runs.
    fn discover_dependencies(
        &self,
        _bytes: &[u8],
        _ctx: &LoadContext,
    ) -> Result<Vec<AssetDependency>, AssetError> {
        Ok(Vec::new())
    }

    /// Decodes raw bytes + resolved dependencies into `<Self::Asset as Asset>::Decoded` off-thread.
    fn decode(
        &self,
        bytes: &[u8],
        deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<<Self::Asset as Asset>::Decoded, AssetError>;
}
