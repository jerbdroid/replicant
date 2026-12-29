//! Multi-source visibility, slot selection, and tint resolution.
//!
//! Each component resolves visibility from independent ownership layers so
//! animation, gameplay scripts, skins, defaults, and editor Solo/Hide never
//! clobber each other.

use crate::ids::VariantId;
use crate::rig::RgbaColor;

/// Multi-source visibility state for a single rig component.
///
/// Effective local visibility policy:
/// `V_resolved = animation ?? runtime ?? skin ?? default`
/// `V_effective_local = editor.unwrap_or(true) && V_resolved`
///
/// Hierarchy propagation (`V_hierarchy`) is applied downstream by the SVG renderer's
/// pre-order `eval_node_hierarchy_and_bounds`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SvgComponentVisibility {
    pub default_visible: bool,
    pub skin_visible: Option<bool>,
    pub runtime_override: Option<bool>,
    pub animation_override: Option<bool>,
    /// Presentation-only editor override (e.g. Solo / Isolation). Never mutates runtime state.
    pub editor_override: Option<bool>,
}

impl SvgComponentVisibility {
    #[inline]
    #[must_use]
    pub const fn new(default_visible: bool) -> Self {
        Self {
            default_visible,
            skin_visible: None,
            runtime_override: None,
            animation_override: None,
            editor_override: None,
        }
    }

    /// Resolves `V_resolved = animation ?? runtime ?? skin ?? default` (without editor gating).
    #[inline]
    #[must_use]
    pub const fn resolve_runtime(self) -> bool {
        if let Some(v) = self.animation_override {
            v
        } else if let Some(v) = self.runtime_override {
            v
        } else if let Some(v) = self.skin_visible {
            v
        } else {
            self.default_visible
        }
    }

    /// Resolves `V_effective_local = editor.unwrap_or(true) && V_resolved`.
    #[inline]
    #[must_use]
    pub const fn resolve(self) -> bool {
        let editor_vis = match self.editor_override {
            Some(v) => v,
            None => true,
        };
        editor_vis && self.resolve_runtime()
    }
}

impl Default for SvgComponentVisibility {
    fn default() -> Self {
        Self::new(true)
    }
}

/// Multi-source active variant state for a mutually exclusive [`crate::SvgSlot`].
///
/// Each override layer is `Option<Option<VariantId>>`:
/// - `None` = this layer does not specify a selection (fall through to lower layer).
/// - `Some(None)` = this layer explicitly hides the entire slot ("None" variant).
/// - `Some(Some(vid))` = this layer selects variant `vid`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SvgSlotSelection {
    pub default_variant: Option<VariantId>,
    pub skin_variant: Option<Option<VariantId>>,
    pub runtime_override: Option<Option<VariantId>>,
    pub animation_override: Option<Option<VariantId>>,
}

impl SvgSlotSelection {
    #[inline]
    #[must_use]
    pub const fn new(default_variant: Option<VariantId>) -> Self {
        Self {
            default_variant,
            skin_variant: None,
            runtime_override: None,
            animation_override: None,
        }
    }

    /// Resolves the active variant (`animation ?? runtime ?? skin ?? default`).
    #[inline]
    #[must_use]
    pub const fn resolve(self) -> Option<VariantId> {
        if let Some(v) = self.animation_override {
            v
        } else if let Some(v) = self.runtime_override {
            v
        } else if let Some(v) = self.skin_variant {
            v
        } else {
            self.default_variant
        }
    }
}

/// Multi-source linear RGBA tint for a single rig component.
///
/// Precedence: `animation ?? runtime ?? skin ?? RgbaColor::WHITE`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SvgComponentTint {
    pub skin_tint: Option<RgbaColor>,
    pub runtime_override: Option<RgbaColor>,
    pub animation_override: Option<RgbaColor>,
}

impl SvgComponentTint {
    #[inline]
    #[must_use]
    pub const fn resolve(self) -> RgbaColor {
        if let Some(c) = self.animation_override {
            c
        } else if let Some(c) = self.runtime_override {
            c
        } else if let Some(c) = self.skin_tint {
            c
        } else {
            RgbaColor::WHITE
        }
    }
}
