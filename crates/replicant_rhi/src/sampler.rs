use crate::pipeline::CompareOp;

/// Magnification / minification texel filter mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FilterMode {
    Nearest,
    #[default]
    Linear,
}

/// Mipmap level interpolation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MipmapMode {
    Nearest,
    #[default]
    Linear,
}

/// Texture coordinate wrapping mode outside `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AddressMode {
    #[default]
    Repeat,
    MirroredRepeat,
    ClampToEdge,
    ClampToBorder,
}

/// Border color used when [`AddressMode::ClampToBorder`] is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BorderColor {
    #[default]
    TransparentBlack,
    OpaqueBlack,
    OpaqueWhite,
}

/// Backend-agnostic sampler state descriptor (`VkSampler`, `D3D12_SAMPLER_DESC`, `MTLSamplerDescriptor`).
#[derive(Debug, Clone, PartialEq)]
pub struct SamplerDesc {
    pub label: Option<String>,
    pub mag_filter: FilterMode,
    pub min_filter: FilterMode,
    pub mipmap_mode: MipmapMode,
    pub address_u: AddressMode,
    pub address_v: AddressMode,
    pub address_w: AddressMode,
    pub mip_lod_bias: f32,
    pub min_lod: f32,
    /// Upper mip LOD clamp. Defaults to `f32::MAX` (mapped to `VK_LOD_CLAMP_NONE` on Vulkan).
    pub max_lod: f32,
    /// Optional anisotropic filtering ratio (e.g. `Some(8.0)` or `Some(16.0)`).
    /// Clamped to the physical device's supported maximum; disabled when `None` or unsupported.
    pub max_anisotropy: Option<f32>,
    /// Optional depth comparison operator for hardware PCF shadow map sampling.
    pub compare: Option<CompareOp>,
    pub border_color: BorderColor,
}

impl Default for SamplerDesc {
    fn default() -> Self {
        Self::linear_repeat()
    }
}

impl SamplerDesc {
    /// Trilinear filtering with `Repeat` addressing on all axes.
    #[must_use]
    pub const fn linear_repeat() -> Self {
        Self {
            label: None,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_mode: MipmapMode::Linear,
            address_u: AddressMode::Repeat,
            address_v: AddressMode::Repeat,
            address_w: AddressMode::Repeat,
            mip_lod_bias: 0.0,
            min_lod: 0.0,
            max_lod: f32::MAX,
            max_anisotropy: None,
            compare: None,
            border_color: BorderColor::TransparentBlack,
        }
    }

    /// Trilinear filtering with `ClampToEdge` addressing on all axes.
    #[must_use]
    pub fn linear_clamp() -> Self {
        Self {
            address_u: AddressMode::ClampToEdge,
            address_v: AddressMode::ClampToEdge,
            address_w: AddressMode::ClampToEdge,
            ..Self::linear_repeat()
        }
    }

    /// Point (nearest-neighbor) filtering with `Repeat` addressing on all axes.
    #[must_use]
    pub fn nearest_repeat() -> Self {
        Self {
            mag_filter: FilterMode::Nearest,
            min_filter: FilterMode::Nearest,
            mipmap_mode: MipmapMode::Nearest,
            ..Self::linear_repeat()
        }
    }

    /// Point (nearest-neighbor) filtering with `ClampToEdge` addressing on all axes.
    #[must_use]
    pub fn nearest_clamp() -> Self {
        Self {
            address_u: AddressMode::ClampToEdge,
            address_v: AddressMode::ClampToEdge,
            address_w: AddressMode::ClampToEdge,
            ..Self::nearest_repeat()
        }
    }

    /// Trilinear `Repeat` sampler with anisotropic filtering up to `max_anisotropy`.
    #[must_use]
    pub fn anisotropic_repeat(max_anisotropy: f32) -> Self {
        Self {
            max_anisotropy: Some(max_anisotropy),
            ..Self::linear_repeat()
        }
    }

    /// Hardware PCF shadow comparison sampler (`Linear`, `ClampToBorder(OpaqueWhite)`, `LessOrEqual`).
    #[must_use]
    pub fn shadow_pcf() -> Self {
        Self {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_mode: MipmapMode::Nearest,
            address_u: AddressMode::ClampToBorder,
            address_v: AddressMode::ClampToBorder,
            address_w: AddressMode::ClampToBorder,
            compare: Some(CompareOp::LessOrEqual),
            border_color: BorderColor::OpaqueWhite,
            ..Self::linear_repeat()
        }
    }

    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_presets_configure_expected_modes() {
        let lin_rep = SamplerDesc::linear_repeat();
        assert_eq!(lin_rep, SamplerDesc::default());
        assert_eq!(lin_rep.mag_filter, FilterMode::Linear);
        assert_eq!(lin_rep.min_filter, FilterMode::Linear);
        assert_eq!(lin_rep.mipmap_mode, MipmapMode::Linear);
        assert_eq!(lin_rep.address_u, AddressMode::Repeat);
        assert_eq!(lin_rep.max_anisotropy, None);
        assert_eq!(lin_rep.compare, None);

        let lin_clamp = SamplerDesc::linear_clamp();
        assert_eq!(lin_clamp.address_u, AddressMode::ClampToEdge);
        assert_eq!(lin_clamp.address_v, AddressMode::ClampToEdge);
        assert_eq!(lin_clamp.address_w, AddressMode::ClampToEdge);

        let near_rep = SamplerDesc::nearest_repeat();
        assert_eq!(near_rep.mag_filter, FilterMode::Nearest);
        assert_eq!(near_rep.min_filter, FilterMode::Nearest);
        assert_eq!(near_rep.mipmap_mode, MipmapMode::Nearest);
        assert_eq!(near_rep.address_u, AddressMode::Repeat);

        let near_clamp = SamplerDesc::nearest_clamp();
        assert_eq!(near_clamp.address_u, AddressMode::ClampToEdge);

        let aniso = SamplerDesc::anisotropic_repeat(16.0).with_label("aniso_16x");
        assert_eq!(aniso.max_anisotropy, Some(16.0));
        assert_eq!(aniso.label.as_deref(), Some("aniso_16x"));

        let shadow = SamplerDesc::shadow_pcf();
        assert_eq!(shadow.compare, Some(CompareOp::LessOrEqual));
        assert_eq!(shadow.address_u, AddressMode::ClampToBorder);
        assert_eq!(shadow.border_color, BorderColor::OpaqueWhite);
    }
}
