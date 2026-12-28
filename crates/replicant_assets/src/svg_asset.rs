//! Async VFS SVG asset loader and generation-tracked GPU [`SvgAsset`].
//!
//! - Off-main-thread [`SvgAssetLoader::decode`] parses `.svg` via `usvg`, builds the
//!   [`SvgDocument`] IR, runs the planar arrangement + Loop-Blinn geometry backend,
//!   and validates all GPU invariants.
//! - Main-thread [`SvgAsset::upload_gpu`] uploads immutable bindless storage buffers
//!   at `generation + 1` and defers retirement of the replaced generation via
//!   [`replicant_gfx::SvgAssetGpu::retire`] so in-flight GPU frames never race with hot reload.

use replicant_gfx::SvgAssetGpu;
use replicant_svg::{
    DecodedSvgGeometry, LoopBlinnQuadraticBackend, SvgDiagnostic, SvgDocument, SvgFallbackPolicy,
    SvgGeometryBackend, SvgGeometryStats, SvgIsolationRange, SvgLoadLimits, SvgOccluderData,
    SvgRect, parse_svg, validate_decoded_geometry,
};

use crate::asset::{Asset, AssetLoader, GpuUploadContext, LoadContext, LoadedDependencies};
use crate::error::AssetError;

/// CPU-decoded and validated SVG payload produced off-main-thread by [`SvgAssetLoader`].
#[derive(Debug, Clone)]
pub struct DecodedSvgAsset {
    pub label: Option<String>,
    pub document: SvgDocument,
    pub geometry: DecodedSvgGeometry,
}

/// Managed GPU SVG asset with generation-tracked immutable bindless storage buffers.
#[derive(Debug, Clone)]
pub struct SvgAsset {
    pub gpu: SvgAssetGpu,
    pub document: SvgDocument,
    pub view_box: SvgRect,
    pub content_bounds: SvgRect,
    pub geometry_bounds: SvgRect,
    pub occluder_data: SvgOccluderData,
    pub isolation_groups: Vec<SvgIsolationRange>,
    pub diagnostics: Vec<SvgDiagnostic>,
    pub stats: SvgGeometryStats,
}

impl SvgAsset {
    /// Returns the monotonic GPU buffer generation of this asset (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.gpu.generation
    }

    /// Resolves an SVG element `id` to its stable pre-order node index (for `SvgNodeOverrides`).
    #[inline]
    #[must_use]
    pub fn node_index(&self, id: &str) -> Option<u32> {
        self.document.node_index(id)
    }
}

impl Asset for SvgAsset {
    type Decoded = DecodedSvgAsset;

    fn upload_gpu(
        decoded: Self::Decoded,
        existing: Option<&mut Self>,
        ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError> {
        let engine = ctx.engine.as_deref_mut().ok_or_else(|| {
            AssetError::GpuUpload("GraphicsEngine is required to upload SvgAsset".to_string())
        })?;

        let next_generation = existing
            .as_ref()
            .map_or(1, |old| old.gpu.generation.saturating_add(1));

        let new_gpu = SvgAssetGpu::upload(
            engine,
            &decoded.geometry,
            next_generation,
            decoded.label.as_deref(),
        )?;

        // Retire the previous generation ONLY after the new generation uploaded cleanly.
        if let Some(old) = existing {
            old.gpu.retire(engine)?;
        }

        Ok(Self {
            gpu: new_gpu,
            document: decoded.document,
            view_box: decoded.geometry.view_box,
            content_bounds: decoded.geometry.content_bounds,
            geometry_bounds: decoded.geometry.geometry_bounds,
            occluder_data: decoded.geometry.occluder_data,
            isolation_groups: decoded.geometry.isolation_groups,
            diagnostics: decoded.geometry.diagnostics,
            stats: decoded.geometry.stats,
        })
    }

    fn retire_gpu(self, ctx: &mut GpuUploadContext<'_>) -> Result<(), AssetError> {
        if let Some(engine) = ctx.engine.as_deref_mut() {
            self.gpu.retire(engine)?;
        }
        Ok(())
    }
}

/// Configuration for [`SvgAssetLoader`].
#[derive(Debug, Clone, Copy)]
pub struct SvgLoaderConfig {
    pub limits: SvgLoadLimits,
    pub fallback: SvgFallbackPolicy,
    pub cubic_tolerance: Option<f32>,
    pub emit_aa_fringes: bool,
}

impl Default for SvgLoaderConfig {
    fn default() -> Self {
        Self {
            limits: SvgLoadLimits::default(),
            fallback: SvgFallbackPolicy::FirstStop,
            cubic_tolerance: None,
            emit_aa_fringes: true,
        }
    }
}

/// Async off-main-thread `.svg` [`AssetLoader`] producing [`SvgAsset`].
#[derive(Debug, Clone, Default)]
pub struct SvgAssetLoader {
    pub config: SvgLoaderConfig,
}

impl SvgAssetLoader {
    #[must_use]
    pub const fn new(config: SvgLoaderConfig) -> Self {
        Self { config }
    }
}

impl AssetLoader for SvgAssetLoader {
    type Asset = SvgAsset;

    fn extensions(&self) -> &[&str] {
        &["svg"]
    }

    fn decode(
        &self,
        bytes: &[u8],
        _deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<DecodedSvgAsset, AssetError> {
        let document = parse_svg(bytes, &self.config.limits)
            .map_err(|err| AssetError::Decode(err.to_string()))?;

        let mut backend =
            LoopBlinnQuadraticBackend::default().with_aa_fringes(self.config.emit_aa_fringes);
        if let Some(tol) = self.config.cubic_tolerance {
            backend = backend.with_cubic_tolerance(tol);
        }

        let geometry = backend
            .build(&document, &self.config.limits, self.config.fallback)
            .map_err(|err| AssetError::Decode(err.to_string()))?;

        validate_decoded_geometry(&geometry)
            .map_err(|err| AssetError::Decode(err.to_string()))?;

        Ok(DecodedSvgAsset {
            label: Some(ctx.uri().to_string()),
            document,
            geometry,
        })
    }
}
