//! 2D lighting ECS components (`PointLight2d`, `LightOccluder2d`), `AmbientLight2d` resource,
//! and worker-eligible 2D light & shadow-occluder extraction.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use cerberus::ecs::{Entity, QueryView};
use cerberus::scheduler::{Res, ResMut};
use glam::{Affine2, Mat4, Vec2, Vec3};
use replicant_assets::{AssetServer, SvgAsset};
use replicant_gfx::{
    GpuEmissive2d, GpuLight2d, GpuOccluderSegment2d, GpuOptics2d, LIGHT_2D_FLAG_CASTS_SHADOWS,
    LIGHT_2D_FLAG_FRUSTUM, Light2dTraceMode, LightingDebugView2d, OCCLUDER_2D_CULL_BACK,
    OCCLUDER_2D_CULL_BOTH, OCCLUDER_2D_CULL_FRONT,
};
use replicant_svg::{SvgOccluderContour, SvgOccluderData};
use serde::{Deserialize, Serialize};

use super::camera_2d::{Camera2d, Rect2d, prefer_active_camera_2d};
use super::sprite::{Sprite, SpriteShape};
use super::svg::{
    Svg2d, SvgNodeOverrides, compute_svg_to_world_affine, eval_node_transforms_and_visibility,
};
use crate::scene::manager::{
    EditorVisibilityFilter, OptRes, SceneId, SceneManager, SceneMember, camera_is_visible,
    entity_visible_to_view,
};
use crate::scene::transform::GlobalTransform;

/// Selects the 2D lighting evaluation backend for a scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LightingMode2d {
    /// Existing linear analytical 2D lightmap & soft-shadow pass (up to 512 occluder segments).
    #[default]
    Analytical,
    /// Ray-traced 2D lighting pipeline (2D BVH direct shadows at scale, with future GI/optics).
    RayTraced,
}

impl LightingMode2d {
    #[inline]
    #[must_use]
    pub const fn to_gpu_trace_mode(self) -> Light2dTraceMode {
        match self {
            Self::Analytical => Light2dTraceMode::Analytical,
            Self::RayTraced => Light2dTraceMode::RayTracedBvh,
        }
    }
}

/// Quality preset for [`RayTracedLighting2dSettings`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum RayTracedQualityPreset2d {
    /// Quarter-res GI, 3 cascades, single-bounce, optics off (fast on integrated GPUs).
    Low,
    /// Half-res GI, 4 cascades, multi-bounce on, optics off (balanced default).
    #[default]
    Medium,
    /// Full-res GI, 5 cascades, multi-bounce + reflection/refraction optics on.
    High,
    /// User-customized settings that do not match a built-in preset.
    Custom,
}

impl RayTracedQualityPreset2d {
    pub const SELECTABLE: [Self; 3] = [Self::Low, Self::Medium, Self::High];

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Custom => "Custom",
        }
    }
}

/// Configuration for [`LightingMode2d::RayTraced`] stored on [`AmbientLight2d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RayTracedLighting2dSettings {
    /// Maximum number of occluder segments submitted to the GPU 2D BVH per frame.
    pub max_bvh_occluders: u32,
    /// Enables emissive 2D global illumination (Phase 2).
    pub enable_gi: bool,
    /// Enables multi-bounce radiance feedback (Phase 3).
    pub enable_multi_bounce: bool,
    /// Indirect bounce strength multiplier (`0.0..=1.0`).
    pub bounce_intensity: f32,
    /// Resolution scale for the 2D GI cascade pass (`0.25..=1.0`).
    pub gi_resolution_scale: f32,
    /// Number of Radiance Cascade levels (`2..=6`).
    pub cascade_count: u32,
    /// Base ray count for cascade level 0.
    pub ray_count_base: u32,
    /// Extra viewport border in pixels for off-screen emitters/occluders.
    pub viewport_padding_px: f32,
    /// Enables 2D reflection/refraction optics pass (Phase 4).
    pub enable_optics: bool,
}

impl Default for RayTracedLighting2dSettings {
    fn default() -> Self {
        Self::from_preset(RayTracedQualityPreset2d::Medium)
    }
}

impl RayTracedLighting2dSettings {
    /// Returns the built-in settings for `preset` (`Custom` falls back to `Medium`).
    #[must_use]
    pub const fn from_preset(preset: RayTracedQualityPreset2d) -> Self {
        match preset {
            RayTracedQualityPreset2d::Low => Self {
                max_bvh_occluders: 4_096,
                enable_gi: true,
                enable_multi_bounce: false,
                bounce_intensity: 0.4,
                gi_resolution_scale: 0.25,
                cascade_count: 3,
                ray_count_base: 4,
                viewport_padding_px: 64.0,
                enable_optics: false,
            },
            RayTracedQualityPreset2d::Medium | RayTracedQualityPreset2d::Custom => Self {
                max_bvh_occluders: 16_384,
                enable_gi: true,
                enable_multi_bounce: true,
                bounce_intensity: 0.6,
                gi_resolution_scale: 0.5,
                cascade_count: 4,
                ray_count_base: 4,
                viewport_padding_px: 128.0,
                enable_optics: false,
            },
            RayTracedQualityPreset2d::High => Self {
                max_bvh_occluders: 32_768,
                enable_gi: true,
                enable_multi_bounce: true,
                bounce_intensity: 0.65,
                gi_resolution_scale: 1.0,
                cascade_count: 5,
                ray_count_base: 4,
                viewport_padding_px: 192.0,
                enable_optics: true,
            },
        }
    }

    /// Detects which built-in [`RayTracedQualityPreset2d`] matches these settings, or `Custom`.
    #[must_use]
    pub fn detected_preset(&self) -> RayTracedQualityPreset2d {
        for preset in RayTracedQualityPreset2d::SELECTABLE {
            if *self == Self::from_preset(preset) {
                return preset;
            }
        }
        RayTracedQualityPreset2d::Custom
    }
}

/// Scene-wide 2D ambient light and lighting toggle stored as a resource in [`cerberus::ecs::World`].
///
/// By default `enabled` is `false` so unlit 2D games incur zero lightmap overhead;
/// spawning any enabled [`PointLight2d`] or setting `enabled = true` activates the 2D lighting pass.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AmbientLight2d {
    /// Linear RGB ambient color.
    pub color: [f32; 3],
    /// Ambient brightness multiplier (`0.0` = pitch black shadows, `1.0` = full unlit).
    pub intensity: f32,
    /// Post-multiply exposure multiplier in `composite_2d.slang`.
    pub exposure: f32,
    /// Forces the 2D lighting pass on even when zero [`PointLight2d`] entities exist.
    pub enabled: bool,
    /// 32-bit light layer mask tested against `Sprite::light_layers` / `Tilemap::light_layers`.
    #[serde(default = "default_light_mask")]
    pub light_mask: u32,
    /// Selects between [`LightingMode2d::Analytical`] and [`LightingMode2d::RayTraced`].
    #[serde(default)]
    pub mode: LightingMode2d,
    /// Settings used when [`Self::mode`] is [`LightingMode2d::RayTraced`].
    #[serde(default)]
    pub ray_traced: RayTracedLighting2dSettings,
}

impl Default for AmbientLight2d {
    fn default() -> Self {
        Self {
            color: [0.18, 0.22, 0.32],
            intensity: 1.0,
            exposure: 1.0,
            enabled: false,
            light_mask: default_light_mask(),
            mode: LightingMode2d::Analytical,
            ray_traced: RayTracedLighting2dSettings::default(),
        }
    }
}

impl AmbientLight2d {
    #[must_use]
    pub fn new(color: [f32; 3], intensity: f32) -> Self {
        Self {
            color,
            intensity,
            exposure: 1.0,
            enabled: true,
            light_mask: default_light_mask(),
            mode: LightingMode2d::Analytical,
            ray_traced: RayTracedLighting2dSettings::default(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_exposure(mut self, exposure: f32) -> Self {
        self.exposure = exposure;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_light_mask(mut self, light_mask: u32) -> Self {
        self.light_mask = light_mask;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_mode(mut self, mode: LightingMode2d) -> Self {
        self.mode = mode;
        self
    }

    #[inline]
    #[must_use]
    pub fn effective_rgb(&self) -> [f32; 3] {
        let i = self.intensity.max(0.0);
        [self.color[0] * i, self.color[1] * i, self.color[2] * i]
    }
}

/// Minimum half-angle (in radians, 0.5°) for a 2D cone frustum to keep the virtual apex finite.
pub const FRUSTUM_MIN_OUTER_ANGLE_RAD: f32 = 0.5 * PI / 180.0;
/// Maximum half-angle (in radians, 85°) for a 2D cone frustum so the flat near plane cuts both sides.
pub const FRUSTUM_MAX_OUTER_ANGLE_RAD: f32 = 85.0 * PI / 180.0;

const fn default_shadow_mask() -> u32 {
    u32::MAX
}

const fn default_light_mask() -> u32 {
    u32::MAX
}

const fn default_shadow_layers() -> u32 {
    1
}

/// Controls which oriented faces of a [`LightOccluder2d`] segment cast shadows.
///
/// Assumes CCW polygon winding (matching all closed [`LightOccluder2d`] shape constructors).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ShadowCullMode2d {
    /// Both sides cast shadows (best for thin/open single segments).
    Both,
    /// Skip edges facing the light; only back-facing edges cast shadows.
    /// Keeps the interior/front face of closed shapes lit while casting shadow behind them.
    #[default]
    CullFront,
    /// Skip edges facing away from the light; only light-facing edges cast shadows.
    /// Darkens the interior from the lit boundary inward (useful for hollow rooms / silhouettes).
    CullBack,
}

impl ShadowCullMode2d {
    #[inline]
    #[must_use]
    pub const fn to_gpu_flags(self) -> u32 {
        match self {
            Self::Both => OCCLUDER_2D_CULL_BOTH,
            Self::CullFront => OCCLUDER_2D_CULL_FRONT,
            Self::CullBack => OCCLUDER_2D_CULL_BACK,
        }
    }
}

/// 2D point, spotlight cone, or cone-frustum light ECS component positioned by
/// [`GlobalTransform::translation()`].
///
/// For directional 2D cones (`outer_angle_rad < PI`), the cone points along the entity's
/// local `+X` axis (`GlobalTransform::right().truncate()`). When `aperture_width > 0.0` on a
/// directional cone, the entity's position is the center of the flat near emitter face and
/// `radius` is the reach forward from that face.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PointLight2d {
    /// Linear RGB light color.
    pub color: [f32; 3],
    /// Brightness multiplier.
    pub intensity: f32,
    /// Smoothly windowed cutoff radius in world units (> 0).
    /// For frustum lights (`aperture_width > 0`), this is the forward reach from the emitter face.
    pub radius: f32,
    /// Radial falloff exponent (default `2.0`).
    pub falloff: f32,
    /// Half-angle of inner full-brightness cone in radians (`>= PI` for 360° point light).
    pub inner_angle_rad: f32,
    /// Half-angle of outer cone cutoff in radians (`>= PI` for 360° point light).
    pub outer_angle_rad: f32,
    /// Width of the flat near emitter aperture in world units (`0.0` = point apex).
    #[serde(default)]
    pub aperture_width: f32,
    /// Virtual Z elevation above the 2D plane (for normal-mapped lighting).
    pub height_z: f32,
    /// Whether this light evaluates analytical 2D shadows against [`LightOccluder2d`]s.
    pub casts_shadows: bool,
    /// World-space light source radius controlling shadow penumbra softness (`0.0` = hard shadows).
    pub shadow_softness: f32,
    /// 32-bit shadow layer mask tested against [`LightOccluder2d::shadow_layers`].
    #[serde(default = "default_shadow_mask")]
    pub shadow_mask: u32,
    /// Optional self-exclusion group ID (`0` = disabled; skips occluders with the same non-zero ID).
    #[serde(default)]
    pub shadow_group: u32,
    /// 32-bit light layer mask tested against `Sprite::light_layers` / `Tilemap::light_layers`.
    #[serde(default = "default_light_mask")]
    pub light_mask: u32,
    pub enabled: bool,
}

impl Default for PointLight2d {
    fn default() -> Self {
        Self {
            color: [1.0, 0.92, 0.78],
            intensity: 1.8,
            radius: 6.0,
            falloff: 2.0,
            inner_angle_rad: std::f32::consts::PI,
            outer_angle_rad: std::f32::consts::PI,
            aperture_width: 0.0,
            height_z: 0.5,
            casts_shadows: true,
            shadow_softness: 0.12,
            shadow_mask: default_shadow_mask(),
            shadow_group: 0,
            light_mask: default_light_mask(),
            enabled: true,
        }
    }
}

impl PointLight2d {
    #[must_use]
    pub fn new(color: [f32; 3], intensity: f32, radius: f32) -> Self {
        Self {
            color,
            intensity,
            radius,
            ..Self::default()
        }
    }

    /// Creates a 2D spotlight / flashlight cone pointing along local `+X`.
    #[must_use]
    pub fn spot(
        color: [f32; 3],
        intensity: f32,
        radius: f32,
        inner_half_angle_rad: f32,
        outer_half_angle_rad: f32,
    ) -> Self {
        Self {
            color,
            intensity,
            radius,
            inner_angle_rad: inner_half_angle_rad,
            outer_angle_rad: outer_half_angle_rad,
            ..Self::default()
        }
    }

    /// Creates a 2D cone frustum light whose flat near emitter face (of width `aperture_width`)
    /// sits at the entity's origin and projects forward along local `+X` for `radius` units.
    #[must_use]
    pub fn frustum(
        color: [f32; 3],
        intensity: f32,
        radius: f32,
        aperture_width: f32,
        inner_half_angle_rad: f32,
        outer_half_angle_rad: f32,
    ) -> Self {
        Self {
            color,
            intensity,
            radius,
            inner_angle_rad: inner_half_angle_rad,
            outer_angle_rad: outer_half_angle_rad,
            aperture_width: aperture_width.max(0.0),
            ..Self::default()
        }
    }

    /// Returns a sensible flashlight-style 2D spotlight preset pointing along local `+X`.
    #[must_use]
    pub fn flashlight() -> Self {
        Self {
            color: [1.0, 0.96, 0.86],
            intensity: 2.5,
            radius: 8.0,
            falloff: 1.8,
            inner_angle_rad: 15.0_f32.to_radians(),
            outer_angle_rad: 35.0_f32.to_radians(),
            aperture_width: 0.0,
            height_z: 0.5,
            casts_shadows: true,
            shadow_softness: 0.12,
            shadow_mask: default_shadow_mask(),
            shadow_group: 0,
            light_mask: default_light_mask(),
            enabled: true,
        }
    }

    /// Returns a sensible headlight / searchlight 2D cone frustum preset pointing along local `+X`.
    #[must_use]
    pub fn headlight() -> Self {
        Self {
            color: [1.0, 0.96, 0.88],
            intensity: 2.5,
            radius: 8.0,
            falloff: 1.8,
            inner_angle_rad: 10.0_f32.to_radians(),
            outer_angle_rad: 25.0_f32.to_radians(),
            aperture_width: 1.2,
            height_z: 0.5,
            casts_shadows: true,
            shadow_softness: 0.12,
            shadow_mask: default_shadow_mask(),
            shadow_group: 0,
            light_mask: default_light_mask(),
            enabled: true,
        }
    }

    /// Returns `true` when this light is configured as a directional cone (`outer_angle_rad < PI`).
    #[inline]
    #[must_use]
    pub fn is_spot(&self) -> bool {
        self.outer_angle_rad < std::f32::consts::PI - 1e-4
    }

    /// Returns `true` when this light is configured as a 2D cone frustum
    /// (`is_spot()` and `aperture_width > 1e-4`).
    #[inline]
    #[must_use]
    pub fn is_frustum(&self) -> bool {
        self.is_spot() && self.aperture_width > 1e-4
    }

    #[inline]
    #[must_use]
    pub const fn with_falloff(mut self, falloff: f32) -> Self {
        self.falloff = falloff;
        self
    }

    /// Converts this point light into a 2D spotlight cone pointing along local `+X`.
    #[inline]
    #[must_use]
    pub const fn with_cone(mut self, inner_half_angle_rad: f32, outer_half_angle_rad: f32) -> Self {
        self.inner_angle_rad = inner_half_angle_rad;
        self.outer_angle_rad = outer_half_angle_rad;
        self
    }

    /// Sets the flat near emitter aperture width (in world units) for a 2D cone frustum.
    #[inline]
    #[must_use]
    pub fn with_aperture_width(mut self, aperture_width: f32) -> Self {
        self.aperture_width = aperture_width.max(0.0);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_shadows(mut self, enabled: bool, softness: f32) -> Self {
        self.casts_shadows = enabled;
        self.shadow_softness = softness;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_shadow_mask(mut self, shadow_mask: u32) -> Self {
        self.shadow_mask = shadow_mask;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_shadow_group(mut self, shadow_group: u32) -> Self {
        self.shadow_group = shadow_group;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_light_mask(mut self, light_mask: u32) -> Self {
        self.light_mask = light_mask;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }
}

/// Computes the deterministic non-zero per-entity receiver self-shadow exclusion ID
/// shared between sprite/SVG extraction and `LightOccluder2d` segment extraction.
#[inline]
#[must_use]
pub const fn entity_occluder_id_2d(entity: Entity) -> u32 {
    match entity.index().checked_add(1) {
        Some(id) => id,
        None => 1,
    }
}

/// 2D shadow-casting occluder geometry in local entity space, transformed by [`GlobalTransform`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LightOccluder2d {
    pub segments: Vec<[Vec2; 2]>,
    pub enabled: bool,
    /// When `true` and the entity also has a [`Sprite`], occluder segments are dynamically
    /// derived from that sprite's `(shape, custom_size, anchor)` during extraction and gizmo
    /// rendering instead of using the manually stored [`Self::segments`].
    #[serde(default)]
    pub match_sprite: bool,
    /// 32-bit shadow layer bitmask tested against [`PointLight2d::shadow_mask`].
    #[serde(default = "default_shadow_layers")]
    pub shadow_layers: u32,
    /// Face culling mode for shadow casting (defaults to [`ShadowCullMode2d::CullFront`]).
    #[serde(default)]
    pub cull_mode: ShadowCullMode2d,
    /// Optional self-exclusion group ID (`0` = disabled; skipped by lights with the same non-zero ID).
    #[serde(default)]
    pub shadow_group: u32,
    /// When `false` (default), this entity's own sprite/SVG pixels ignore shadows cast by
    /// this occluder so concave or multi-part silhouettes do not shadow themselves.
    #[serde(default)]
    pub self_shadow: bool,
}

impl Default for LightOccluder2d {
    fn default() -> Self {
        Self {
            segments: Vec::new(),
            enabled: true,
            match_sprite: false,
            shadow_layers: default_shadow_layers(),
            cull_mode: ShadowCullMode2d::default(),
            shadow_group: 0,
            self_shadow: false,
        }
    }
}

impl LightOccluder2d {
    /// Creates a single local-space shadow-casting segment `a -> b`.
    /// Defaults to [`ShadowCullMode2d::Both`] because a single open segment has no interior.
    #[must_use]
    pub fn segment(a: Vec2, b: Vec2) -> Self {
        Self {
            segments: vec![[a, b]],
            enabled: true,
            match_sprite: false,
            shadow_layers: default_shadow_layers(),
            cull_mode: ShadowCullMode2d::Both,
            shadow_group: 0,
            self_shadow: false,
        }
    }

    /// Enables or disables live tracking of a sibling [`Sprite`]'s shape, size, and anchor.
    #[must_use]
    pub const fn with_match_sprite(mut self, match_sprite: bool) -> Self {
        self.match_sprite = match_sprite;
        self
    }

    /// Sets the 32-bit shadow layer membership bitmask.
    #[must_use]
    pub const fn with_shadow_layers(mut self, shadow_layers: u32) -> Self {
        self.shadow_layers = shadow_layers;
        self
    }

    /// Sets the face culling mode for shadow casting.
    #[must_use]
    pub const fn with_cull_mode(mut self, cull_mode: ShadowCullMode2d) -> Self {
        self.cull_mode = cull_mode;
        self
    }

    /// Sets the optional self-exclusion group ID (`0` = disabled).
    #[must_use]
    pub const fn with_shadow_group(mut self, shadow_group: u32) -> Self {
        self.shadow_group = shadow_group;
        self
    }

    /// Enables or disables self-shadowing on this entity's own sprite/SVG pixels.
    #[must_use]
    pub const fn with_self_shadow(mut self, self_shadow: bool) -> Self {
        self.self_shadow = self_shadow;
        self
    }

    /// Reverses the winding direction of all stored segments (`[a, b] -> [b, a]` and reverses order).
    pub fn flip_winding(&mut self) {
        for seg in &mut self.segments {
            seg.swap(0, 1);
        }
        self.segments.reverse();
    }

    /// Creates a closed 4-segment rectangular occluder centered at `(0, 0)`.
    #[must_use]
    pub fn rect(size: Vec2) -> Self {
        Self::rect_with_anchor(size, Vec2::splat(0.5))
    }

    /// Creates a closed 4-segment rectangular occluder matching a [`super::Sprite`] anchor.
    #[must_use]
    pub fn rect_with_anchor(size: Vec2, anchor: Vec2) -> Self {
        if size.x <= 0.0 || size.y <= 0.0 {
            return Self::default();
        }
        let min = -size * anchor;
        let max = min + size;
        let p0 = Vec2::new(min.x, min.y);
        let p1 = Vec2::new(max.x, min.y);
        let p2 = Vec2::new(max.x, max.y);
        let p3 = Vec2::new(min.x, max.y);
        Self {
            segments: vec![[p0, p1], [p1, p2], [p2, p3], [p3, p0]],
            enabled: true,
            match_sprite: false,
            shadow_layers: default_shadow_layers(),
            cull_mode: ShadowCullMode2d::default(),
            shadow_group: 0,
            self_shadow: false,
        }
    }

    /// Creates a closed polygon occluder from ordered vertices.
    #[must_use]
    pub fn polygon(points: &[Vec2]) -> Self {
        let mut segments = Vec::with_capacity(points.len());
        Self::push_polygon_segments(points, &mut segments);
        Self {
            segments,
            enabled: true,
            match_sprite: false,
            shadow_layers: default_shadow_layers(),
            cull_mode: ShadowCullMode2d::default(),
            shadow_group: 0,
            self_shadow: false,
        }
    }

    /// Creates a closed circular occluder approximated with `segments` edges (minimum 3).
    #[must_use]
    pub fn circle(radius: f32, segments: u32) -> Self {
        let r = radius.max(0.0);
        if r <= 0.0 {
            return Self::default();
        }
        let n = segments.max(3) as usize;
        let pts: Vec<Vec2> = (0..n)
            .map(|i| {
                let a = (i as f32) * (TAU / n as f32);
                Vec2::new(a.cos() * r, a.sin() * r)
            })
            .collect();
        Self::polygon(&pts)
    }

    /// Creates a closed axis-aligned elliptical occluder filling `size`.
    #[must_use]
    pub fn ellipse(size: Vec2, segments: u32) -> Self {
        if size.x <= 0.0 || size.y <= 0.0 {
            return Self::default();
        }
        let half = size * 0.5;
        let n = segments.max(3) as usize;
        let pts: Vec<Vec2> = (0..n)
            .map(|i| {
                let a = (i as f32) * (TAU / n as f32);
                Vec2::new(a.cos() * half.x, a.sin() * half.y)
            })
            .collect();
        Self::polygon(&pts)
    }

    /// Creates a closed rounded-rectangle occluder matching [`SpriteShape::RoundedRect`].
    #[must_use]
    pub fn rounded_rect(size: Vec2, corner_radius: f32, corner_segments: u32) -> Self {
        if size.x <= 0.0 || size.y <= 0.0 {
            return Self::default();
        }
        let half = size * 0.5;
        let r = corner_radius.clamp(0.0, half.x.min(half.y));
        if r <= 1e-4 {
            return Self::rect(size);
        }
        let ix = (half.x - r).max(0.0);
        let iy = (half.y - r).max(0.0);
        let segs = corner_segments.max(1) as usize;
        let centers = [
            Vec2::new(ix, iy),
            Vec2::new(-ix, iy),
            Vec2::new(-ix, -iy),
            Vec2::new(ix, -iy),
        ];
        let mut pts = Vec::with_capacity(4 * (segs + 1));
        for (c, center) in centers.iter().enumerate() {
            let start = (c as f32) * FRAC_PI_2;
            for k in 0..=segs {
                let a = start + (k as f32 / segs as f32) * FRAC_PI_2;
                let p = *center + Vec2::new(a.cos(), a.sin()) * r;
                if pts
                    .last()
                    .is_none_or(|prev: &Vec2| prev.distance_squared(p) > 1e-10)
                {
                    pts.push(p);
                }
            }
        }
        if pts.len() > 1 && pts[0].distance_squared(*pts.last().unwrap()) <= 1e-10 {
            pts.pop();
        }
        Self::polygon(&pts)
    }

    /// Creates a closed stadium / capsule occluder oriented along the longer axis of `size`,
    /// matching [`SpriteShape::Capsule`].
    #[must_use]
    pub fn capsule(size: Vec2, cap_segments: u32) -> Self {
        if size.x <= 0.0 || size.y <= 0.0 {
            return Self::default();
        }
        let half = size * 0.5;
        let r = half.x.min(half.y);
        let segs = cap_segments.max(2) as usize;
        let (c0, a0, c1, a1) = if half.x >= half.y {
            let half_seg = (half.x - r).max(0.0);
            (
                Vec2::new(half_seg, 0.0),
                -FRAC_PI_2,
                Vec2::new(-half_seg, 0.0),
                FRAC_PI_2,
            )
        } else {
            let half_seg = (half.y - r).max(0.0);
            (
                Vec2::new(0.0, half_seg),
                0.0,
                Vec2::new(0.0, -half_seg),
                PI,
            )
        };
        let mut pts = Vec::with_capacity(2 * (segs + 1));
        for (center, start) in [(c0, a0), (c1, a1)] {
            for k in 0..=segs {
                let a = start + (k as f32 / segs as f32) * PI;
                let p = center + Vec2::new(a.cos(), a.sin()) * r;
                if pts
                    .last()
                    .is_none_or(|prev: &Vec2| prev.distance_squared(p) > 1e-10)
                {
                    pts.push(p);
                }
            }
        }
        if pts.len() > 1 && pts[0].distance_squared(*pts.last().unwrap()) <= 1e-10 {
            pts.pop();
        }
        Self::polygon(&pts)
    }

    /// Creates a closed regular convex N-gon occluder matching [`SpriteShape::RegularPolygon`].
    #[must_use]
    pub fn regular_polygon(sides: u8, radius: f32, rotation_rad: f32) -> Self {
        Self::regular_polygon_rounded(sides, radius, rotation_rad, 0.0, 3)
    }

    /// Creates a closed regular convex N-gon occluder with optional rounded corners matching
    /// [`SpriteShape::RegularPolygon`].
    #[must_use]
    pub fn regular_polygon_rounded(
        sides: u8,
        radius: f32,
        rotation_rad: f32,
        corner_radius: f32,
        corner_segments: u32,
    ) -> Self {
        let r = radius.max(0.0);
        if r <= 0.0 {
            return Self::default();
        }
        let n = sides.max(3) as usize;
        let an = PI / n as f32;
        let apothem = r * an.cos();
        let cr = corner_radius.clamp(0.0, apothem);
        if cr <= 1e-4 {
            let pts: Vec<Vec2> = (0..n)
                .map(|i| {
                    let a = FRAC_PI_2 + rotation_rad + (i as f32) * (TAU / n as f32);
                    Vec2::new(a.cos() * r, a.sin() * r)
                })
                .collect();
            return Self::polygon(&pts);
        }
        if cr >= apothem - 1e-4 {
            return Self::circle(apothem, 16);
        }
        let eff_r = (apothem - cr) / an.cos();
        let segs = corner_segments.max(1) as usize;
        let mut pts = Vec::with_capacity(n * (segs + 1));
        for i in 0..n {
            let vertex_angle = FRAC_PI_2 + rotation_rad + (i as f32) * (TAU / n as f32);
            let center = Vec2::new(vertex_angle.cos(), vertex_angle.sin()) * eff_r;
            let start = vertex_angle - an;
            let sweep = 2.0 * an;
            for k in 0..=segs {
                let a = start + (k as f32 / segs as f32) * sweep;
                let p = center + Vec2::new(a.cos(), a.sin()) * cr;
                if pts
                    .last()
                    .is_none_or(|prev: &Vec2| prev.distance_squared(p) > 1e-10)
                {
                    pts.push(p);
                }
            }
        }
        if pts.len() > 1 && pts[0].distance_squared(*pts.last().unwrap()) <= 1e-10 {
            pts.pop();
        }
        Self::polygon(&pts)
    }

    /// Creates a closed triangular occluder matching [`SpriteShape::Triangle`].
    #[must_use]
    pub fn triangle(size: Vec2, apex_offset: f32) -> Self {
        if size.x <= 0.0 || size.y <= 0.0 {
            return Self::default();
        }
        let half = size * 0.5;
        let apex_x = apex_offset.clamp(-0.5, 0.5) * size.x;
        Self::polygon(&[
            Vec2::new(-half.x, -half.y),
            Vec2::new(half.x, -half.y),
            Vec2::new(apex_x, half.y),
        ])
    }

    /// Creates a closed N-pointed star occluder matching [`SpriteShape::Star`].
    #[must_use]
    pub fn star(points: u8, outer_radius: f32, inner_ratio: f32, rotation_rad: f32) -> Self {
        let r_out = outer_radius.max(0.0);
        if r_out <= 0.0 {
            return Self::default();
        }
        let n = points.max(3) as usize;
        let r_in = r_out * inner_ratio.clamp(0.05, 0.99);
        let step = PI / n as f32;
        let pts: Vec<Vec2> = (0..(n * 2))
            .map(|i| {
                let a = FRAC_PI_2 + rotation_rad + (i as f32) * step;
                let r = if i % 2 == 0 { r_out } else { r_in };
                Vec2::new(a.cos() * r, a.sin() * r)
            })
            .collect();
        Self::polygon(&pts)
    }

    /// Creates a hollow ring / annulus occluder matching [`SpriteShape::Ring`],
    /// consisting of an outer circular loop and (when `thickness < outer_radius`) an inner loop.
    #[must_use]
    pub fn ring(outer_radius: f32, thickness: f32, segments: u32) -> Self {
        let r_outer = outer_radius.max(0.0);
        if r_outer <= 0.0 {
            return Self::default();
        }
        let mut occ = Self::circle(r_outer, segments);
        let r_inner = (r_outer - thickness.clamp(0.0, r_outer)).max(0.0);
        if r_inner > 1e-4 {
            let inner = Self::circle(r_inner, segments);
            occ.segments.extend(inner.segments);
        }
        occ
    }

    /// Builds a shadow-casting occluder matching a [`Sprite`]'s `(shape, custom_size, anchor)`.
    #[must_use]
    pub fn from_sprite(sprite: &Sprite) -> Self {
        let size = sprite.custom_size.unwrap_or(Vec2::ONE);
        Self::from_sprite_shape(sprite.shape, size, sprite.anchor)
    }

    /// Builds a shadow-casting occluder matching a [`Sprite`]'s `(shape, size, anchor)`.
    #[must_use]
    pub fn from_sprite_shape(shape: SpriteShape, size: Vec2, anchor: Vec2) -> Self {
        const CURVE_SEGMENTS: u32 = 16;
        const CORNER_SEGMENTS: u32 = 4;
        const CAP_SEGMENTS: u32 = 8;
        const POLY_CORNER_SEGMENTS: u32 = 3;

        if size.x <= 0.0 || size.y <= 0.0 {
            return Self::default();
        }
        let min_r = 0.5 * size.x.min(size.y).max(0.0);
        let mut occ = match shape {
            SpriteShape::Rect => Self::rect(size),
            SpriteShape::RoundedRect { corner_radius } => {
                Self::rounded_rect(size, corner_radius, CORNER_SEGMENTS)
            }
            SpriteShape::Capsule => Self::capsule(size, CAP_SEGMENTS),
            SpriteShape::Circle => Self::circle(min_r, CURVE_SEGMENTS),
            SpriteShape::Ring { thickness } => Self::ring(min_r, thickness, CURVE_SEGMENTS),
            SpriteShape::Ellipse => Self::ellipse(size, CURVE_SEGMENTS),
            SpriteShape::Triangle { apex_offset } => Self::triangle(size, apex_offset),
            SpriteShape::RegularPolygon {
                sides,
                rotation_rad,
                corner_radius,
            } => Self::regular_polygon_rounded(
                sides,
                min_r,
                rotation_rad,
                corner_radius,
                POLY_CORNER_SEGMENTS,
            ),
            SpriteShape::Star {
                points,
                inner_ratio,
                rotation_rad,
            } => Self::star(points, min_r, inner_ratio, rotation_rad),
        };
        let center_offset = size * (Vec2::splat(0.5) - anchor);
        if center_offset.length_squared() > 0.0 {
            for seg in &mut occ.segments {
                seg[0] += center_offset;
                seg[1] += center_offset;
            }
        }
        occ
    }

    fn push_svg_contour_segments(
        contours: &[SvgOccluderContour],
        to_local: Affine2,
        out: &mut Vec<[Vec2; 2]>,
    ) {
        let flipped = to_local.matrix2.determinant() < 0.0;
        for contour in contours {
            if contour.points.len() < 2 {
                continue;
            }
            let n = contour.points.len();
            let edge_count = if contour.closed { n } else { n - 1 };
            for i in 0..edge_count {
                let mut a = to_local.transform_point2(contour.points[i]);
                let mut b = to_local.transform_point2(contour.points[(i + 1) % n]);
                if flipped {
                    std::mem::swap(&mut a, &mut b);
                }
                if a.distance_squared(b) > 1e-10 {
                    out.push([a, b]);
                }
            }
        }
    }

    /// Builds a [`LightOccluder2d`] from decoupled [`SvgOccluderData`] transformed by `svg_to_local`.
    #[must_use]
    pub fn from_svg_occluder_data(data: &SvgOccluderData, svg_to_local: Affine2) -> Self {
        let mut segments = Vec::new();
        Self::push_svg_contour_segments(&data.contours, svg_to_local, &mut segments);
        Self {
            segments,
            enabled: true,
            match_sprite: false,
            shadow_layers: default_shadow_layers(),
            cull_mode: ShadowCullMode2d::default(),
            shadow_group: 0,
            self_shadow: false,
        }
    }

    /// Resolves local-space shadow-occluder segments for an [`SvgAsset`], using per-node
    /// transformed contours when `overrides` is non-empty and falling back to the merged static
    /// outer silhouette otherwise.
    pub fn resolve_svg_segments_with_overrides(
        asset: &SvgAsset,
        svg_to_local: Affine2,
        overrides: Option<&SvgNodeOverrides>,
        out: &mut Vec<[Vec2; 2]>,
    ) {
        out.clear();
        if let Some(ov) = overrides.filter(|o| !o.is_empty())
            && !asset.occluder_data.node_contours.is_empty()
        {
            let mut eff_tf = Vec::new();
            let mut eff_vis = Vec::new();
            eval_node_transforms_and_visibility(asset, ov, &mut eff_tf, &mut eff_vis);

            for entry in &asset.occluder_data.node_contours {
                let idx = entry.node_index as usize;
                if !eff_vis.get(idx).copied().unwrap_or(true) {
                    continue;
                }
                let node_tf = eff_tf.get(idx).copied().unwrap_or(Affine2::IDENTITY);
                Self::push_svg_contour_segments(&entry.contours, svg_to_local * node_tf, out);
            }
            return;
        }
        Self::push_svg_contour_segments(&asset.occluder_data.contours, svg_to_local, out);
    }

    /// Resolves the effective local-space segments for this occluder into `out`,
    /// deriving them from `sprite` (including `Sprite::svg` via `SvgAsset::occluder_data`)
    /// when [`Self::match_sprite`] is `true` and `sprite` is `Some`.
    pub fn resolve_segments(&self, sprite: Option<&Sprite>, out: &mut Vec<[Vec2; 2]>) {
        self.resolve_segments_with_assets(sprite, None, out);
    }

    /// Resolves effective local-space segments using `assets` when `sprite.svg` is set.
    pub fn resolve_segments_with_assets(
        &self,
        sprite: Option<&Sprite>,
        assets: Option<&AssetServer>,
        out: &mut Vec<[Vec2; 2]>,
    ) {
        self.resolve_segments_with_assets_and_overrides(sprite, None, None, assets, out);
    }

    /// Resolves effective local-space segments using `assets` and optional animated
    /// [`SvgNodeOverrides`] for both `Sprite::svg` and standalone [`Svg2d`] entities.
    pub fn resolve_segments_with_assets_and_overrides(
        &self,
        sprite: Option<&Sprite>,
        svg: Option<&Svg2d>,
        overrides: Option<&SvgNodeOverrides>,
        assets: Option<&AssetServer>,
        out: &mut Vec<[Vec2; 2]>,
    ) {
        out.clear();
        if self.match_sprite {
            let svg_owned;
            let svg_view: Option<&Svg2d> = if let Some(s) = svg.filter(|s| s.asset.is_some()) {
                Some(s)
            } else if let Some(sp) = sprite.filter(|sp| sp.svg.is_some()) {
                svg_owned = sp.to_svg_2d_view();
                Some(&svg_owned)
            } else {
                None
            };

            if let Some(svg_view) = svg_view {
                if let Some(ref svg_handle) = svg_view.asset
                    && let Some(asset) = assets.and_then(|s| s.get::<SvgAsset>(svg_handle.id()))
                {
                    let (svg_to_local, _) =
                        compute_svg_to_world_affine(svg_view, asset, Mat4::IDENTITY);
                    Self::resolve_svg_segments_with_overrides(asset, svg_to_local, overrides, out);
                }
                return;
            }
            if let Some(sprite) = sprite {
                let derived = Self::from_sprite(sprite);
                out.extend_from_slice(&derived.segments);
                return;
            }
        }
        out.extend_from_slice(&self.segments);
    }

    fn push_polygon_segments(points: &[Vec2], out: &mut Vec<[Vec2; 2]>) {
        if points.len() < 2 {
            return;
        }
        for i in 0..points.len() {
            out.push([points[i], points[(i + 1) % points.len()]]);
        }
    }
}

/// Per-frame 2D lighting extraction telemetry.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Light2dExtractionStats {
    pub tested_lights: u32,
    pub culled_lights: u32,
    pub submitted_lights: u32,
    pub submitted_occluder_segments: u32,
    pub bvh_node_count: u32,
    pub submitted_emissive_sprites: u32,
    pub submitted_optics_sprites: u32,
}

/// Non-serialized runtime/editor debug visualization & history state for 2D lighting & GI.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Lighting2dDebugState {
    pub view: LightingDebugView2d,
    /// Monotonic counter bumped whenever persistent GI radiance history should be invalidated
    /// (e.g. scene switch, Play/Stop transition, or lighting reset).
    pub history_epoch: u64,
}

impl Lighting2dDebugState {
    #[inline]
    pub fn invalidate_history(&mut self) {
        self.history_epoch = self.history_epoch.wrapping_add(1);
    }
}

/// Per-frame CPU staging buffer populated by [`extract_lighting_2d_system`].
#[derive(Debug, Default)]
pub struct FrameLight2dStaging {
    pub active: bool,
    pub mode: LightingMode2d,
    pub ray_traced: RayTracedLighting2dSettings,
    pub debug_view: LightingDebugView2d,
    pub scene_dims: (u32, u32),
    pub ambient_rgb: [f32; 3],
    pub ambient_light_mask: u32,
    pub exposure: f32,
    pub lights: Vec<GpuLight2d>,
    pub occluders: Vec<GpuOccluderSegment2d>,
    pub emitters: Vec<GpuEmissive2d>,
    pub optics: Vec<GpuOptics2d>,
}

impl FrameLight2dStaging {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.active = false;
        self.mode = LightingMode2d::Analytical;
        self.debug_view = LightingDebugView2d::Final;
        self.scene_dims = (1, 1);
        self.ambient_light_mask = default_light_mask();
        self.lights.clear();
        self.occluders.clear();
        self.emitters.clear();
        self.optics.clear();
    }
}

/// Computes the tight world-space AABB enclosing a 2D circular sector (spotlight cone)
/// centered at `pos`, aimed along `dir`, with `radius` and half-angle `outer_angle_rad`.
#[must_use]
pub fn cone_bounds_2d(pos: Vec2, dir: Vec2, radius: f32, outer_angle_rad: f32) -> Rect2d {
    if outer_angle_rad >= std::f32::consts::PI - 1e-4 {
        return Rect2d::from_center_half_extents(pos, Vec2::splat(radius));
    }
    let dir = dir.normalize_or(Vec2::X);
    let cos_o = outer_angle_rad.cos();
    let sin_o = outer_angle_rad.sin();

    let left_dir = Vec2::new(
        dir.x * cos_o - dir.y * sin_o,
        dir.x * sin_o + dir.y * cos_o,
    );
    let right_dir = Vec2::new(
        dir.x * cos_o + dir.y * sin_o,
        -dir.x * sin_o + dir.y * cos_o,
    );

    let mut min = pos;
    let mut max = pos;
    for pt in [pos + left_dir * radius, pos + right_dir * radius] {
        min = min.min(pt);
        max = max.max(pt);
    }

    // Any cardinal axis direction inside the cone achieves an extremum on the outer arc.
    for cardinal in [Vec2::X, Vec2::NEG_X, Vec2::Y, Vec2::NEG_Y] {
        if cardinal.dot(dir) >= cos_o {
            let pt = pos + cardinal * radius;
            min = min.min(pt);
            max = max.max(pt);
        }
    }

    Rect2d::new(min, max)
}

/// Computes the tight world-space AABB enclosing a 2D cone frustum with virtual apex `apex`,
/// forward unit direction `dir`, planar near-clip distance `near_dist`, outer radius `far_radius`,
/// and half-angle `outer_angle_rad`.
///
/// Unlike [`cone_bounds_2d`], the virtual apex is excluded when `near_dist > 0.0`.
#[must_use]
pub fn frustum_bounds_2d(
    apex: Vec2,
    dir: Vec2,
    near_dist: f32,
    far_radius: f32,
    outer_angle_rad: f32,
) -> Rect2d {
    if near_dist <= 1e-4 {
        return cone_bounds_2d(apex, dir, far_radius, outer_angle_rad);
    }
    let dir = dir.normalize_or(Vec2::X);
    let right = Vec2::new(-dir.y, dir.x);
    let outer = outer_angle_rad.clamp(FRUSTUM_MIN_OUTER_ANGLE_RAD, FRUSTUM_MAX_OUTER_ANGLE_RAD);
    let cos_o = outer.cos();
    let sin_o = outer.sin();

    let near_center = apex + dir * near_dist;
    let (n_left, n_right, f_left, f_right) = if near_dist <= far_radius * cos_o {
        let near_half_w = near_dist * (sin_o / cos_o);
        let left_dir = Vec2::new(
            dir.x * cos_o - dir.y * sin_o,
            dir.x * sin_o + dir.y * cos_o,
        );
        let right_dir = Vec2::new(
            dir.x * cos_o + dir.y * sin_o,
            -dir.x * sin_o + dir.y * cos_o,
        );
        (
            near_center + right * near_half_w,
            near_center - right * near_half_w,
            apex + left_dir * far_radius,
            apex + right_dir * far_radius,
        )
    } else {
        let half_chord = (far_radius * far_radius - near_dist * near_dist)
            .max(0.0)
            .sqrt();
        let p0 = near_center + right * half_chord;
        let p1 = near_center - right * half_chord;
        (p0, p1, p0, p1)
    };

    let mut min = n_left.min(n_right).min(f_left).min(f_right);
    let mut max = n_left.max(n_right).max(f_left).max(f_right);

    // Any cardinal axis inside the cone AND in front of the near plane achieves an outer-arc extremum.
    for cardinal in [Vec2::X, Vec2::NEG_X, Vec2::Y, Vec2::NEG_Y] {
        let proj = cardinal.dot(dir);
        if proj >= cos_o && far_radius * proj >= near_dist {
            let pt = apex + cardinal * far_radius;
            min = min.min(pt);
            max = max.max(pt);
        }
    }

    Rect2d::new(min, max)
}

/// Worker-eligible system that extracts visible [`PointLight2d`]s, [`LightOccluder2d`]
/// segments, and emissive [`Sprite`]s (for 2D GI) for the active primary [`Camera2d`].
pub fn extract_lighting_2d_system(
    mut cameras: QueryView<(&GlobalTransform, &Camera2d, Option<&SceneMember>)>,
    mut lights: QueryView<(&GlobalTransform, &PointLight2d, Option<&SceneMember>)>,
    (mut occluders, mut emissive_sprites): (
        QueryView<(
            &GlobalTransform,
            &LightOccluder2d,
            Option<&Sprite>,
            Option<&SceneMember>,
        )>,
        QueryView<(&GlobalTransform, &Sprite, Option<&SceneMember>)>,
    ),
    (global_ambient, scene_manager, visibility_filter): (
        Res<AmbientLight2d>,
        Res<SceneManager>,
        OptRes<EditorVisibilityFilter>,
    ),
    mut staging: ResMut<FrameLight2dStaging>,
    mut stats: ResMut<Light2dExtractionStats>,
) {
    staging.clear();
    *stats = Light2dExtractionStats::default();

    let mut active_cam: Option<(Entity, GlobalTransform, Camera2d, Option<SceneId>)> = None;
    cameras.for_each_slices(|entities, (tfs, cams, members)| {
        for (idx, (tf, cam)) in tfs.iter().zip(cams.iter()).enumerate() {
            let member = members.map(|m| &m[idx]);
            if !cam.active || !camera_is_visible(member) {
                continue;
            }
            let entity = entities[idx];
            if prefer_active_camera_2d(
                active_cam.as_ref().map(|(e, _, prev, _)| (*e, prev)),
                (entity, cam),
            ) {
                active_cam = Some((entity, *tf, *cam, member.map(|m| m.scene)));
            }
        }
    });

    let Some((_, cam_tf, cam, cam_scene)) = active_cam else {
        return;
    };

    let ambient: &AmbientLight2d = cam_scene
        .and_then(|sid| scene_manager.context(sid))
        .map(|ctx| &ctx.ambient_2d)
        .unwrap_or(&*global_ambient);

    let view_rect = cam.world_rect(&cam_tf);
    let vis_filter = visibility_filter.get();
    let mut max_light_radius: f32 = 0.0;
    let mut any_shadow_caster = false;
    let mut active_shadow_mask_or: u32 = 0;

    lights.for_each_slices(|entities, (tfs, light_slice, members)| {
        for (idx, (tf, light)) in tfs.iter().zip(light_slice.iter()).enumerate() {
            let member = members.map(|m| &m[idx]);
            if !light.enabled
                || light.intensity <= 0.0
                || light.radius <= 0.0
                || light.outer_angle_rad <= 1e-4
                || !entity_visible_to_view(entities[idx], member, cam.render_layers, vis_filter)
            {
                continue;
            }
            let pos = tf.translation().truncate();
            let dir = tf.right().truncate().normalize_or(Vec2::X);
            let is_frustum = light.is_frustum();

            let (gpu_pos, gpu_radius, near_dist, outer, inner, light_bounds) = if is_frustum {
                let outer = light
                    .outer_angle_rad
                    .clamp(FRUSTUM_MIN_OUTER_ANGLE_RAD, FRUSTUM_MAX_OUTER_ANGLE_RAD);
                let inner = light.inner_angle_rad.clamp(0.0, outer);
                let apex_offset = (0.5 * light.aperture_width) / outer.tan();
                let apex = pos - dir * apex_offset;
                let far_radius = light.radius + apex_offset;
                let bounds = frustum_bounds_2d(apex, dir, apex_offset, far_radius, outer);
                (apex, far_radius, apex_offset, outer, inner, bounds)
            } else {
                let outer = light.outer_angle_rad.clamp(1e-4, std::f32::consts::PI);
                let inner = light.inner_angle_rad.clamp(0.0, outer);
                let bounds = cone_bounds_2d(pos, dir, light.radius, outer);
                (pos, light.radius, 0.0, outer, inner, bounds)
            };

            if cam.culling {
                stats.tested_lights += 1;
                if !view_rect.intersects(light_bounds) {
                    stats.culled_lights += 1;
                    continue;
                }
            }

            max_light_radius = max_light_radius.max(light.radius);
            let (cos_inner, cos_outer) = if !is_frustum && outer >= std::f32::consts::PI - 1e-4 {
                (-1.0, -2.0)
            } else {
                (inner.cos(), outer.cos())
            };
            let mut flags = 0u32;
            if light.casts_shadows {
                flags |= LIGHT_2D_FLAG_CASTS_SHADOWS;
                any_shadow_caster = true;
                active_shadow_mask_or |= light.shadow_mask;
            }
            if is_frustum {
                flags |= LIGHT_2D_FLAG_FRUSTUM;
            }

            staging.lights.push(GpuLight2d {
                pos_radius_falloff: [gpu_pos.x, gpu_pos.y, gpu_radius, light.falloff.max(0.1)],
                color_intensity: [
                    light.color[0],
                    light.color[1],
                    light.color[2],
                    light.intensity,
                ],
                cone_params: [dir.x, dir.y, cos_inner, cos_outer],
                height_softness: [light.height_z, light.shadow_softness.max(0.0)],
                flags,
                near_dist,
                shadow_mask: light.shadow_mask,
                shadow_group: light.shadow_group,
                light_mask: light.light_mask,
                _pad: 0,
            });
            stats.submitted_lights += 1;
        }
    });

    let gi_enabled = ambient.mode == LightingMode2d::RayTraced && ambient.ray_traced.enable_gi;
    let optics_enabled = ambient.mode == LightingMode2d::RayTraced && ambient.ray_traced.enable_optics;
    let scene_dims = cam.render_target_dimensions();
    let pad_world = if gi_enabled {
        let half = cam.half_extents();
        let px_w = (half.x * 2.0) / (scene_dims.0.max(1) as f32);
        let px_h = (half.y * 2.0) / (scene_dims.1.max(1) as f32);
        Vec2::new(px_w, px_h) * ambient.ray_traced.viewport_padding_px.clamp(0.0, 512.0)
    } else {
        Vec2::ZERO
    };

    if gi_enabled || optics_enabled {
        let gi_cull_rect = Rect2d::new(view_rect.min - pad_world, view_rect.max + pad_world);
        emissive_sprites.for_each_slices(|entities, (tfs, sprite_slice, members)| {
            for (idx, (tf, sprite)) in tfs.iter().zip(sprite_slice.iter()).enumerate() {
                if !sprite.visible {
                    continue;
                }
                let is_emissive = gi_enabled && sprite.emissive_intensity > 0.0;
                let is_optics = optics_enabled && (sprite.reflectivity > 1e-4 || sprite.ior > 1.001);
                if !is_emissive && !is_optics {
                    continue;
                }
                let member = members.map(|m| &m[idx]);
                if !entity_visible_to_view(entities[idx], member, cam.render_layers, vis_filter) {
                    continue;
                }
                let size = sprite.custom_size.unwrap_or(Vec2::ONE);
                let mat = tf.to_mat4();
                let sx = Vec2::new(mat.x_axis.x, mat.x_axis.y).length();
                let sy = Vec2::new(mat.y_axis.x, mat.y_axis.y).length();
                let half_w = 0.5 * size.x * sx;
                let half_h = 0.5 * size.y * sy;
                if half_w <= 1e-4 || half_h <= 1e-4 {
                    continue;
                }
                let local_offset = size * (Vec2::splat(0.5) - sprite.anchor);
                let center = mat
                    .transform_point3(Vec3::new(local_offset.x, local_offset.y, 0.0))
                    .truncate();
                let bound_r = (half_w * half_w + half_h * half_h).sqrt();
                let em_rect = Rect2d::from_center_half_extents(center, Vec2::splat(bound_r));
                let dir_x = Vec2::new(mat.x_axis.x, mat.x_axis.y).normalize_or(Vec2::X);
                let param0 = match sprite.shape {
                    SpriteShape::RoundedRect { corner_radius } => corner_radius.max(0.0),
                    SpriteShape::Ring { thickness } => thickness.max(0.0),
                    SpriteShape::Triangle { apex_offset } => apex_offset,
                    _ => 0.0,
                };
                if is_emissive && (!cam.culling || gi_cull_rect.intersects(em_rect)) {
                    let intensity = sprite.emissive_intensity.max(0.0);
                    staging.emitters.push(GpuEmissive2d {
                        pos_rot: [center.x, center.y, dir_x.x, dir_x.y],
                        half_w,
                        half_h,
                        param0,
                        shape_kind: sprite.shape.kind() as u32,
                        emissive_rgba: [
                            sprite.emissive_color[0] * intensity,
                            sprite.emissive_color[1] * intensity,
                            sprite.emissive_color[2] * intensity,
                            1.0,
                        ],
                    });
                    stats.submitted_emissive_sprites += 1;
                }
                if is_optics && (!cam.culling || view_rect.intersects(em_rect)) {
                    staging.optics.push(GpuOptics2d {
                        pos_rot: [center.x, center.y, dir_x.x, dir_x.y],
                        half_w,
                        half_h,
                        param0,
                        shape_kind: sprite.shape.kind() as u32,
                        reflectivity: sprite.reflectivity.clamp(0.0, 1.0),
                        ior: if sprite.ior > 1.001 {
                            sprite.ior.clamp(1.0, 2.5)
                        } else {
                            0.0
                        },
                        _pad: [0.0; 2],
                    });
                    stats.submitted_optics_sprites += 1;
                }
            }
        });
    }

    if !ambient.enabled
        && staging.lights.is_empty()
        && staging.emitters.is_empty()
        && staging.optics.is_empty()
    {
        return;
    }

    staging.active = true;
    staging.mode = ambient.mode;
    staging.ray_traced = ambient.ray_traced;
    staging.scene_dims = scene_dims;
    staging.ambient_rgb = ambient.effective_rgb();
    staging.ambient_light_mask = ambient.light_mask;
    staging.exposure = ambient.exposure;

    let max_occluders = match ambient.mode {
        LightingMode2d::Analytical => usize::MAX,
        LightingMode2d::RayTraced => ambient.ray_traced.max_bvh_occluders.max(1) as usize,
    };

    let need_occluders = (any_shadow_caster && active_shadow_mask_or != 0) || gi_enabled;
    let effective_layer_mask = if gi_enabled {
        u32::MAX
    } else {
        active_shadow_mask_or
    };

    if need_occluders {
        // Expand culling rect by max_light_radius (and GI padding) so off-screen occluders
        // can still cast shadows or block GI rays.
        let margin = Vec2::splat(max_light_radius).max(pad_world);
        let occ_cull_rect = Rect2d::new(view_rect.min - margin, view_rect.max + margin);
        let mut resolved_segments = Vec::new();
        occluders.for_each_slices(|entities, (tfs, occ_slice, sprites, members)| {
            for (idx, (tf, occ)) in tfs.iter().zip(occ_slice.iter()).enumerate() {
                if staging.occluders.len() >= max_occluders {
                    break;
                }
                let member = members.map(|m| &m[idx]);
                if !occ.enabled
                    || (occ.shadow_layers & effective_layer_mask) == 0
                    || !entity_visible_to_view(entities[idx], member, cam.render_layers, vis_filter)
                {
                    continue;
                }
                let sprite = sprites.map(|s| &s[idx]);
                occ.resolve_segments(sprite, &mut resolved_segments);
                if resolved_segments.is_empty() {
                    continue;
                }
                let mat = tf.to_mat4();
                // Preserve outward normal orientation for negative-scale (flipped) transforms.
                let flipped =
                    (mat.x_axis.x * mat.y_axis.y - mat.x_axis.y * mat.y_axis.x) < 0.0;
                let occ_flags = occ.cull_mode.to_gpu_flags();
                let occ_id = if occ.self_shadow {
                    0
                } else {
                    entity_occluder_id_2d(entities[idx])
                };
                for &[la, lb] in &resolved_segments {
                    if staging.occluders.len() >= max_occluders {
                        break;
                    }
                    let mut wa = mat.transform_point3(Vec3::new(la.x, la.y, 0.0)).truncate();
                    let mut wb = mat.transform_point3(Vec3::new(lb.x, lb.y, 0.0)).truncate();
                    if flipped {
                        std::mem::swap(&mut wa, &mut wb);
                    }
                    let seg_rect = Rect2d::new(wa.min(wb), wa.max(wb));
                    if cam.culling && !occ_cull_rect.intersects(seg_rect) {
                        continue;
                    }
                    staging.occluders.push(GpuOccluderSegment2d {
                        a: [wa.x, wa.y],
                        b: [wb.x, wb.y],
                        shadow_layers: occ.shadow_layers,
                        flags: occ_flags,
                        shadow_group: occ.shadow_group,
                        occluder_id: occ_id,
                    });
                    stats.submitted_occluder_segments += 1;
                }
            }
        });
    }
}

/// Worker-eligible companion system to [`extract_lighting_2d_system`] that extracts vector
/// shadow-occluder segments for [`Sprite`] entities backed by an [`SvgAsset`](replicant_assets::SvgAsset)
/// and standalone [`Svg2d`] entities when [`LightOccluder2d::match_sprite`] is enabled.
///
/// When [`SvgNodeOverrides`] is present and non-empty, per-node contours are transformed and
/// visibility-culled using the animated node hierarchy; static SVGs use the merged outer silhouette.
///
/// Chained immediately after [`extract_lighting_2d_system`] in `RenderSet::Extract` so
/// [`FrameLight2dStaging`] receives exact SVG outline occluders without requiring
/// `AssetServer` in standalone lighting unit tests.
pub fn extract_svg_occluders_2d_system(
    mut cameras: QueryView<(&GlobalTransform, &Camera2d, Option<&SceneMember>)>,
    mut occluders: QueryView<(
        &GlobalTransform,
        &LightOccluder2d,
        Option<&Sprite>,
        Option<&Svg2d>,
        Option<&SvgNodeOverrides>,
        Option<&SceneMember>,
    )>,
    assets: Res<AssetServer>,
    visibility_filter: OptRes<EditorVisibilityFilter>,
    mut staging: ResMut<FrameLight2dStaging>,
    mut stats: ResMut<Light2dExtractionStats>,
) {
    if !staging.active {
        return;
    }

    let gi_enabled = staging.mode == LightingMode2d::RayTraced && staging.ray_traced.enable_gi;
    let mut any_shadow_caster = false;
    let mut active_shadow_mask_or: u32 = 0;
    let mut max_light_radius: f32 = 0.0;
    for light in &staging.lights {
        if (light.flags & LIGHT_2D_FLAG_CASTS_SHADOWS) != 0 && light.shadow_mask != 0 {
            any_shadow_caster = true;
            active_shadow_mask_or |= light.shadow_mask;
            max_light_radius = max_light_radius.max(light.pos_radius_falloff[2]);
        }
    }

    let need_occluders = (any_shadow_caster && active_shadow_mask_or != 0) || gi_enabled;
    if !need_occluders {
        return;
    }

    let mut active_cam: Option<(Entity, GlobalTransform, Camera2d)> = None;
    cameras.for_each_slices(|entities, (tfs, cams, members)| {
        for (idx, (tf, cam)) in tfs.iter().zip(cams.iter()).enumerate() {
            let member = members.map(|m| &m[idx]);
            if !cam.active || !camera_is_visible(member) {
                continue;
            }
            let entity = entities[idx];
            if prefer_active_camera_2d(
                active_cam.as_ref().map(|(e, _, prev)| (*e, prev)),
                (entity, cam),
            ) {
                active_cam = Some((entity, *tf, *cam));
            }
        }
    });

    let Some((_, cam_tf, cam)) = active_cam else {
        return;
    };

    let max_occluders = match staging.mode {
        LightingMode2d::Analytical => usize::MAX,
        LightingMode2d::RayTraced => staging.ray_traced.max_bvh_occluders.max(1) as usize,
    };
    let effective_layer_mask = if gi_enabled {
        u32::MAX
    } else {
        active_shadow_mask_or
    };

    let view_rect = cam.world_rect(&cam_tf);
    let pad_world = if gi_enabled {
        let half = cam.half_extents();
        let px_w = (half.x * 2.0) / (staging.scene_dims.0.max(1) as f32);
        let px_h = (half.y * 2.0) / (staging.scene_dims.1.max(1) as f32);
        Vec2::new(px_w, px_h) * staging.ray_traced.viewport_padding_px.clamp(0.0, 512.0)
    } else {
        Vec2::ZERO
    };
    let margin = Vec2::splat(max_light_radius).max(pad_world);
    let occ_cull_rect = Rect2d::new(view_rect.min - margin, view_rect.max + margin);

    let mut resolved_segments = Vec::new();
    occluders.for_each_slices(|entities, (tfs, occ_slice, sprites, svgs, overrides_slice, members)| {
        for (idx, (tf, occ)) in tfs.iter().zip(occ_slice.iter()).enumerate() {
            if staging.occluders.len() >= max_occluders {
                break;
            }
            if !occ.enabled || !occ.match_sprite {
                continue;
            }

            let svg_owned;
            let svg_ref: Option<&Svg2d> = if let Some(s) = svgs.map(|slice| &slice[idx])
                && s.asset.is_some()
            {
                Some(s)
            } else if let Some(sp) = sprites.map(|slice| &slice[idx])
                && sp.svg.is_some()
            {
                svg_owned = sp.to_svg_2d_view();
                Some(&svg_owned)
            } else {
                None
            };
            let Some(svg_view) = svg_ref else {
                continue;
            };
            let Some(ref svg_handle) = svg_view.asset else {
                continue;
            };
            let Some(asset) = assets.get::<SvgAsset>(svg_handle.id()) else {
                continue;
            };

            let member = members.map(|m| &m[idx]);
            if (occ.shadow_layers & effective_layer_mask) == 0
                || !entity_visible_to_view(
                    entities[idx],
                    member,
                    cam.render_layers,
                    visibility_filter.get(),
                )
            {
                continue;
            }

            let (svg_to_local, _) = compute_svg_to_world_affine(svg_view, asset, Mat4::IDENTITY);
            let overrides = overrides_slice.map(|o| &o[idx]);
            LightOccluder2d::resolve_svg_segments_with_overrides(
                asset,
                svg_to_local,
                overrides,
                &mut resolved_segments,
            );
            if resolved_segments.is_empty() {
                continue;
            }
            let mat = tf.to_mat4();
            let flipped = (mat.x_axis.x * mat.y_axis.y - mat.x_axis.y * mat.y_axis.x) < 0.0;
            let occ_flags = occ.cull_mode.to_gpu_flags();
            let occ_id = if occ.self_shadow {
                0
            } else {
                entity_occluder_id_2d(entities[idx])
            };
            for &[la, lb] in &resolved_segments {
                if staging.occluders.len() >= max_occluders {
                    break;
                }
                let mut wa = mat.transform_point3(Vec3::new(la.x, la.y, 0.0)).truncate();
                let mut wb = mat.transform_point3(Vec3::new(lb.x, lb.y, 0.0)).truncate();
                if flipped {
                    std::mem::swap(&mut wa, &mut wb);
                }
                let seg_rect = Rect2d::new(wa.min(wb), wa.max(wb));
                if cam.culling && !occ_cull_rect.intersects(seg_rect) {
                    continue;
                }
                staging.occluders.push(GpuOccluderSegment2d {
                    a: [wa.x, wa.y],
                    b: [wb.x, wb.y],
                    shadow_layers: occ.shadow_layers,
                    flags: occ_flags,
                    shadow_group: occ.shadow_group,
                    occluder_id: occ_id,
                });
                stats.submitted_occluder_segments += 1;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ambient_light_2d_deserializes_legacy_ron_without_mode_or_ray_traced() {
        let legacy = "(color: (0.2, 0.3, 0.4), intensity: 0.75, exposure: 1.25, enabled: true)";
        let parsed: AmbientLight2d = ron::from_str(legacy).expect("deserialize legacy AmbientLight2d");
        assert_eq!(parsed.color, [0.2, 0.3, 0.4]);
        assert!((parsed.intensity - 0.75).abs() < 1e-6);
        assert!((parsed.exposure - 1.25).abs() < 1e-6);
        assert!(parsed.enabled);
        assert_eq!(parsed.light_mask, u32::MAX);
        assert_eq!(parsed.mode, LightingMode2d::Analytical);
        assert_eq!(parsed.ray_traced, RayTracedLighting2dSettings::default());
    }

    #[test]
    fn ambient_light_2d_roundtrips_ray_traced_mode() {
        let mut amb = AmbientLight2d::new([0.1, 0.1, 0.15], 0.5).with_mode(LightingMode2d::RayTraced);
        amb.ray_traced.max_bvh_occluders = 4096;
        let encoded = ron::to_string(&amb).expect("serialize AmbientLight2d");
        let decoded: AmbientLight2d = ron::from_str(&encoded).expect("deserialize AmbientLight2d");
        assert_eq!(decoded, amb);
        assert_eq!(decoded.mode.to_gpu_trace_mode(), Light2dTraceMode::RayTracedBvh);
    }

    #[test]
    fn ray_traced_quality_presets_detect_and_roundtrip() {
        for preset in RayTracedQualityPreset2d::SELECTABLE {
            let settings = RayTracedLighting2dSettings::from_preset(preset);
            assert_eq!(settings.detected_preset(), preset);
        }
        let mut custom = RayTracedLighting2dSettings::from_preset(RayTracedQualityPreset2d::Medium);
        custom.cascade_count = 6;
        assert_eq!(custom.detected_preset(), RayTracedQualityPreset2d::Custom);
    }

    #[test]
    fn light_occluder_2d_self_shadow_defaults_false_and_deserializes_legacy() {
        assert!(!LightOccluder2d::default().self_shadow);
        assert!(LightOccluder2d::default().with_self_shadow(true).self_shadow);

        let legacy = "(segments: [], enabled: true)";
        let parsed: LightOccluder2d =
            ron::from_str(legacy).expect("deserialize legacy LightOccluder2d");
        assert!(!parsed.self_shadow);

        let entity = Entity::new(0, 1);
        assert_ne!(entity_occluder_id_2d(entity), 0);
    }

    #[test]
    fn resolve_svg_segments_with_overrides_transforms_and_culls_per_node() {
        use super::super::svg::SvgNodeOverride;
        use replicant_rhi::{BindlessStorageBufferIndex, BufferId};
        use replicant_svg::{
            LoopBlinnQuadraticBackend, SvgFallbackPolicy, SvgGeometryBackend, SvgLoadLimits,
            parse_svg,
        };

        let svg_src = r##"
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
                <rect id="body" x="10" y="10" width="20" height="20" fill="#ff0000"/>
                <rect id="arm" x="40" y="10" width="20" height="20" fill="#00ff00"/>
            </svg>
        "##;
        let limits = SvgLoadLimits::default();
        let doc = parse_svg(svg_src.as_bytes(), &limits).unwrap();
        let decoded = LoopBlinnQuadraticBackend::default()
            .build(&doc, &limits, SvgFallbackPolicy::FirstStop)
            .unwrap();
        let asset = SvgAsset {
            document: doc,
            gpu: replicant_gfx::SvgAssetGpu {
                generation: 1,
                vertex_buffer: BufferId::new(0, 1),
                vertex_buf_bindless: BindlessStorageBufferIndex::INVALID,
                index_buffer: BufferId::new(0, 1),
                index_buf_bindless: BindlessStorageBufferIndex::INVALID,
                paint_buffer: BufferId::new(0, 1),
                paint_buf_bindless: BindlessStorageBufferIndex::INVALID,
                gradient_stop_buffer: None,
                gradient_stop_buf_bindless: None,
                gradient_xform_buffer: None,
                gradient_xform_buf_bindless: None,
                index_count: decoded.indices.len() as u32,
                vertex_count: decoded.vertices.len() as u32,
            },
            view_box: decoded.view_box,
            content_bounds: decoded.content_bounds,
            geometry_bounds: decoded.geometry_bounds,
            occluder_data: decoded.occluder_data,
            isolation_groups: decoded.isolation_groups,
            diagnostics: decoded.diagnostics,
            stats: decoded.stats,
        };

        let svg_view = Svg2d::default();
        let (svg_to_local, _) = compute_svg_to_world_affine(&svg_view, &asset, Mat4::IDENTITY);

        // Static path (no overrides): emits both rects from merged contours.
        let mut static_segs = Vec::new();
        LightOccluder2d::resolve_svg_segments_with_overrides(
            &asset,
            svg_to_local,
            None,
            &mut static_segs,
        );
        assert_eq!(static_segs.len(), 8);

        // Animated path: translate "arm" by (+100, 0) in SVG units (+1.0 in world X) and hide "body".
        let mut overrides = SvgNodeOverrides::new();
        let body_idx = asset.node_index("body").expect("body node");
        let arm_idx = asset.node_index("arm").expect("arm node");
        overrides.set(SvgNodeOverride::new(body_idx).with_visible(false));
        overrides.set(
            SvgNodeOverride::new(arm_idx)
                .with_transform(Affine2::from_translation(Vec2::new(100.0, 0.0))),
        );

        let mut anim_segs = Vec::new();
        LightOccluder2d::resolve_svg_segments_with_overrides(
            &asset,
            svg_to_local,
            Some(&overrides),
            &mut anim_segs,
        );
        // Only the 4 edges of the visible "arm" rect remain.
        assert_eq!(anim_segs.len(), 4);
        // Arm originally spanned SVG x=[40, 60] -> world x=[-0.1, 0.1]; shifted by +100 SVG units -> [0.9, 1.1].
        let min_x = anim_segs
            .iter()
            .flat_map(|s| [s[0].x, s[1].x])
            .fold(f32::INFINITY, f32::min);
        let max_x = anim_segs
            .iter()
            .flat_map(|s| [s[0].x, s[1].x])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!((min_x - 0.9).abs() < 1e-3, "expected min_x ~0.9, got {min_x}");
        assert!((max_x - 1.1).abs() < 1e-3, "expected max_x ~1.1, got {max_x}");
    }
}
