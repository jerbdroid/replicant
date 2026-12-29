//! CPU Structure-of-Arrays (SoA) 2D particle system with `.particle.ron` asset loading,
//! deterministic per-emitter PRNG, parallel simulation on [`TaskPool`], and direct
//! mega-batched extraction into [`Frame2dStaging`].

use std::cell::UnsafeCell;
use std::f32::consts::TAU;

use cerberus::ecs::{Entity, QueryView};
use cerberus::scheduler::{Res, ResMut, TaskPool};
use glam::Vec2;
use replicant_assets::{
    Asset, AssetDependency, AssetError, AssetLoader, AssetPath, AssetServer, GpuUploadContext,
    Handle, LoadContext, LoadedDependencies, TextureAsset,
};
use replicant_gfx::{
    BindlessSamplerIndex, BindlessTextureIndex, BlendMode2d, Color, GpuSpriteInstance,
    SPRITE_FLAG_SOLID, SpriteFilter,
};
use serde::{Deserialize, Serialize};

use super::atlas::{AtlasRegionId, TextureAtlas};
use super::camera_2d::{Camera2d, PixelSnapMode, Rect2d, prefer_active_camera_2d};
use super::extract_2d::{ExtractedSprite, Frame2dStaging};
use super::sprite::{SortOrder2d, SpriteShape, SpriteSortKey};
use crate::scene::manager::{
    EditorVisibilityFilter, OptRes, SceneManager, SceneMember, camera_is_visible,
    entity_is_simulating, entity_visible_to_view,
};
use crate::scene::transform::GlobalTransform;
use crate::time::Time;

/// Minimum number of particle emitters in an archetype slice before dispatching across [`TaskPool`].
pub const PARALLEL_PARTICLE_SIM_THRESHOLD: usize = 4;

const DEFAULT_RNG_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
const PREWARM_STEP_SECS: f32 = 1.0 / 60.0;
const MAX_PREWARM_STEPS: u32 = 300;

/// Per-frame 2D particle simulation and extraction telemetry.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Particle2dStats {
    pub active_emitters: u32,
    pub culled_emitters: u32,
    pub alive_particles: u32,
    pub submitted_particles: u32,
}

/// Inclusive floating-point value range sampled uniformly per particle.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RangeF32 {
    pub min: f32,
    pub max: f32,
}

impl RangeF32 {
    #[inline]
    #[must_use]
    pub const fn constant(value: f32) -> Self {
        Self {
            min: value,
            max: value,
        }
    }

    #[inline]
    #[must_use]
    pub const fn new(min: f32, max: f32) -> Self {
        Self { min, max }
    }

    #[inline]
    #[must_use]
    pub fn sample(self, u01: f32) -> f32 {
        self.min + (self.max - self.min) * u01
    }
}

impl Default for RangeF32 {
    fn default() -> Self {
        Self::constant(1.0)
    }
}

/// Inclusive unsigned integer range (e.g. burst particle counts).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RangeU32 {
    pub min: u32,
    pub max: u32,
}

impl RangeU32 {
    #[inline]
    #[must_use]
    pub const fn constant(value: u32) -> Self {
        Self {
            min: value,
            max: value,
        }
    }

    #[inline]
    #[must_use]
    pub const fn new(min: u32, max: u32) -> Self {
        Self { min, max }
    }

    #[inline]
    #[must_use]
    pub fn sample(self, u01: f32) -> u32 {
        if self.max <= self.min {
            return self.min;
        }
        let span = (self.max - self.min) as f32;
        self.min + (span * u01).round() as u32
    }
}

impl Default for RangeU32 {
    fn default() -> Self {
        Self::constant(1)
    }
}

/// Inclusive 2D vector range sampled uniformly per particle (preserving aspect ratio between
/// `min` and `max`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RangeVec2 {
    pub min: Vec2,
    pub max: Vec2,
}

impl RangeVec2 {
    #[inline]
    #[must_use]
    pub const fn constant(value: Vec2) -> Self {
        Self {
            min: value,
            max: value,
        }
    }

    #[inline]
    #[must_use]
    pub const fn uniform(min: f32, max: f32) -> Self {
        Self {
            min: Vec2::splat(min),
            max: Vec2::splat(max),
        }
    }

    #[inline]
    #[must_use]
    pub const fn new(min: Vec2, max: Vec2) -> Self {
        Self { min, max }
    }

    #[inline]
    #[must_use]
    pub fn sample(self, u01: f32) -> Vec2 {
        self.min.lerp(self.max, u01)
    }
}

impl Default for RangeVec2 {
    fn default() -> Self {
        Self::uniform(0.25, 0.25)
    }
}

/// Piecewise-linear 1D curve over normalized lifetime `t ∈ [0.0, 1.0]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Curve1d {
    pub keys: Vec<(f32, f32)>,
}

impl Default for Curve1d {
    fn default() -> Self {
        Self::constant(1.0)
    }
}

impl Curve1d {
    #[must_use]
    pub fn constant(value: f32) -> Self {
        Self {
            keys: vec![(0.0, value)],
        }
    }

    #[must_use]
    pub fn linear(start: f32, end: f32) -> Self {
        Self {
            keys: vec![(0.0, start), (1.0, end)],
        }
    }

    #[must_use]
    pub fn from_keys(mut keys: Vec<(f32, f32)>) -> Self {
        keys.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self { keys }
    }

    /// Evaluates the curve at `t ∈ [0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn sample(&self, t: f32) -> f32 {
        if self.keys.is_empty() {
            return 1.0;
        }
        let t = t.clamp(0.0, 1.0);
        if self.keys.len() == 1 || t <= self.keys[0].0 {
            return self.keys[0].1;
        }
        for pair in self.keys.windows(2) {
            let (t0, v0) = pair[0];
            let (t1, v1) = pair[1];
            if t <= t1 {
                let denom = (t1 - t0).max(1e-6);
                let frac = ((t - t0) / denom).clamp(0.0, 1.0);
                return v0 + (v1 - v0) * frac;
            }
        }
        self.keys.last().map_or(1.0, |k| k.1)
    }
}

/// Single color stop in a [`ColorGradient`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ColorStop {
    pub t: f32,
    pub color: [u8; 4],
}

impl ColorStop {
    #[inline]
    #[must_use]
    pub fn new(t: f32, color: impl Into<Color>) -> Self {
        Self {
            t,
            color: color.into().to_rgba_u8(),
        }
    }
}

/// Piecewise-linear RGBA8 color gradient over normalized lifetime `t ∈ [0.0, 1.0]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorGradient {
    pub stops: Vec<ColorStop>,
}

impl Default for ColorGradient {
    fn default() -> Self {
        Self::solid(Color::WHITE)
    }
}

impl ColorGradient {
    #[must_use]
    pub fn solid(color: impl Into<Color>) -> Self {
        Self {
            stops: vec![ColorStop::new(0.0, color)],
        }
    }

    #[must_use]
    pub fn linear(start: impl Into<Color>, end: impl Into<Color>) -> Self {
        Self {
            stops: vec![ColorStop::new(0.0, start), ColorStop::new(1.0, end)],
        }
    }

    #[must_use]
    pub fn from_stops(mut stops: Vec<ColorStop>) -> Self {
        stops.sort_by(|a, b| a.t.total_cmp(&b.t));
        Self { stops }
    }

    /// Evaluates the gradient at `t ∈ [0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn sample(&self, t: f32) -> Color {
        if self.stops.is_empty() {
            return Color::WHITE;
        }
        let t = t.clamp(0.0, 1.0);
        if self.stops.len() == 1 || t <= self.stops[0].t {
            return Color(self.stops[0].color);
        }
        for pair in self.stops.windows(2) {
            let a = pair[0];
            let b = pair[1];
            if t <= b.t {
                let denom = (b.t - a.t).max(1e-6);
                let frac = ((t - a.t) / denom).clamp(0.0, 1.0);
                let lerp_u8 = |c0: u8, c1: u8| -> u8 {
                    (f32::from(c0) + (f32::from(c1) - f32::from(c0)) * frac)
                        .round()
                        .clamp(0.0, 255.0) as u8
                };
                return Color([
                    lerp_u8(a.color[0], b.color[0]),
                    lerp_u8(a.color[1], b.color[1]),
                    lerp_u8(a.color[2], b.color[2]),
                    lerp_u8(a.color[3], b.color[3]),
                ]);
            }
        }
        self.stops
            .last()
            .map_or(Color::WHITE, |s| Color(s.color))
    }
}

/// Coordinate space in which particles are simulated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SimulationSpace2d {
    /// Particles detach from the emitter after spawning and evolve in world space.
    #[default]
    World,
    /// Particles remain relative to the emitter's transform.
    Local,
}

/// Spawn geometry for a 2D particle emitter.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum EmitterShape2d {
    /// Emit from the emitter origin.
    #[default]
    Point,
    /// Emit inside (or on the perimeter of) a circle of `radius`.
    Circle { radius: f32, edge_only: bool },
    /// Emit uniformly inside a rectangle of `[-half_extents, +half_extents]`.
    Rect { half_extents: Vec2 },
    /// Emit from the origin within a directional cone centered at `angle` (radians, `0` = +X)
    /// with total angular width `spread` (radians).
    Cone { angle: f32, spread: f32 },
}

/// Timed burst of particles fired during an emitter cycle.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ParticleBurst2d {
    /// Time in seconds from cycle start when the first burst fires.
    pub time: f32,
    /// Number of particles to emit per burst.
    pub count: RangeU32,
    /// Number of times this burst repeats (`1` = once per cycle).
    #[serde(default = "default_burst_cycles")]
    pub cycles: u32,
    /// Delay in seconds between repeated burst cycles.
    #[serde(default)]
    pub interval: f32,
}

const fn default_burst_cycles() -> u32 {
    1
}

impl ParticleBurst2d {
    #[must_use]
    pub const fn once(time: f32, count: u32) -> Self {
        Self {
            time,
            count: RangeU32::constant(count),
            cycles: 1,
            interval: 0.0,
        }
    }
}

/// Serializable mirror of [`BlendMode2d`] for `.particle.ron` files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ParticleBlendMode {
    #[default]
    Alpha,
    Premultiplied,
    Additive,
    Multiply,
}

impl From<ParticleBlendMode> for BlendMode2d {
    fn from(v: ParticleBlendMode) -> Self {
        match v {
            ParticleBlendMode::Alpha => Self::Alpha,
            ParticleBlendMode::Premultiplied => Self::Premultiplied,
            ParticleBlendMode::Additive => Self::Additive,
            ParticleBlendMode::Multiply => Self::Multiply,
        }
    }
}

impl From<BlendMode2d> for ParticleBlendMode {
    fn from(v: BlendMode2d) -> Self {
        match v {
            BlendMode2d::Alpha => Self::Alpha,
            BlendMode2d::Premultiplied => Self::Premultiplied,
            BlendMode2d::Additive => Self::Additive,
            BlendMode2d::Multiply => Self::Multiply,
        }
    }
}

/// Serializable mirror of [`SpriteFilter`] for `.particle.ron` files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ParticleFilter {
    #[default]
    Nearest,
    Linear,
}

impl From<ParticleFilter> for SpriteFilter {
    fn from(v: ParticleFilter) -> Self {
        match v {
            ParticleFilter::Nearest => Self::Nearest,
            ParticleFilter::Linear => Self::Linear,
        }
    }
}

impl From<SpriteFilter> for ParticleFilter {
    fn from(v: SpriteFilter) -> Self {
        match v {
            SpriteFilter::Nearest => Self::Nearest,
            SpriteFilter::Linear => Self::Linear,
        }
    }
}

/// Authorable 2D particle effect definition.
///
/// Implements [`Asset`] so effects can be loaded from `.particle.ron` files via
/// [`ParticleEffect2dLoader`] (with automatic dependency loading for `texture_path` /
/// `atlas_path` and hot-reload support), or constructed inline in Rust code.
#[derive(Debug, Clone)]
pub struct ParticleEffect2d {
    pub capacity: u32,
    pub space: SimulationSpace2d,
    pub duration: Option<f32>,
    pub looping: bool,
    pub prewarm: bool,

    // Emission
    pub spawn_rate: f32,
    pub bursts: Vec<ParticleBurst2d>,
    pub shape: EmitterShape2d,

    // Initial state
    pub lifetime: RangeF32,
    pub initial_speed: RangeF32,
    pub initial_angle: RangeF32,
    pub initial_rotation: RangeF32,
    pub angular_velocity: RangeF32,
    pub initial_size: RangeVec2,

    // Forces & over-lifetime curves
    pub gravity: Vec2,
    pub linear_drag: f32,
    pub size_over_life: Curve1d,
    pub color_over_life: ColorGradient,
    pub align_to_velocity: bool,
    pub velocity_stretch: f32,

    // Visuals
    pub texture: Option<Handle<TextureAsset>>,
    pub bindless_texture: Option<BindlessTextureIndex>,
    pub atlas: Option<Handle<TextureAtlas>>,
    pub frames: Vec<AtlasRegionId>,
    pub filter: SpriteFilter,
    pub blend: BlendMode2d,
    /// Analytical 2D primitive shape rendered for each particle (defaults to [`SpriteShape::Rect`]).
    pub sprite_shape: SpriteShape,
    /// When `true`, particle primitive shapes use binary hard-edge cutoff instead of `fwidth` AA.
    pub hard_edges: bool,
    /// When `true`, particles render into the 2D albedo pass and receive 2D lighting.
    /// When `false`, particles render in the post-composite unlit VFX pass so additive
    /// fire/sparks glow brightly even in dark scenes.
    pub lit: bool,
}

impl Default for ParticleEffect2d {
    fn default() -> Self {
        Self {
            capacity: 256,
            space: SimulationSpace2d::World,
            duration: None,
            looping: true,
            prewarm: false,
            spawn_rate: 20.0,
            bursts: Vec::new(),
            shape: EmitterShape2d::Point,
            lifetime: RangeF32::new(0.5, 1.5),
            initial_speed: RangeF32::new(1.0, 3.0),
            initial_angle: RangeF32::new(0.0, TAU),
            initial_rotation: RangeF32::constant(0.0),
            angular_velocity: RangeF32::constant(0.0),
            initial_size: RangeVec2::uniform(0.2, 0.35),
            gravity: Vec2::ZERO,
            linear_drag: 0.0,
            size_over_life: Curve1d::constant(1.0),
            color_over_life: ColorGradient::solid(Color::WHITE),
            align_to_velocity: false,
            velocity_stretch: 0.0,
            texture: None,
            bindless_texture: None,
            atlas: None,
            frames: Vec::new(),
            filter: SpriteFilter::Nearest,
            blend: BlendMode2d::Alpha,
            sprite_shape: SpriteShape::Rect,
            hard_edges: false,
            lit: true,
        }
    }
}

impl ParticleEffect2d {
    #[must_use]
    pub fn with_capacity(mut self, capacity: u32) -> Self {
        self.capacity = capacity;
        self
    }

    #[must_use]
    pub const fn with_space(mut self, space: SimulationSpace2d) -> Self {
        self.space = space;
        self
    }

    #[must_use]
    pub const fn with_duration(mut self, duration: Option<f32>, looping: bool) -> Self {
        self.duration = duration;
        self.looping = looping;
        self
    }

    #[must_use]
    pub const fn with_prewarm(mut self, prewarm: bool) -> Self {
        self.prewarm = prewarm;
        self
    }

    #[must_use]
    pub const fn with_spawn_rate(mut self, spawn_rate: f32) -> Self {
        self.spawn_rate = spawn_rate;
        self
    }

    #[must_use]
    pub fn with_burst(mut self, burst: ParticleBurst2d) -> Self {
        self.bursts.push(burst);
        self
    }

    #[must_use]
    pub const fn with_shape(mut self, shape: EmitterShape2d) -> Self {
        self.shape = shape;
        self
    }

    #[must_use]
    pub const fn with_lifetime(mut self, lifetime: RangeF32) -> Self {
        self.lifetime = lifetime;
        self
    }

    #[must_use]
    pub const fn with_initial_speed(mut self, speed: RangeF32) -> Self {
        self.initial_speed = speed;
        self
    }

    #[must_use]
    pub const fn with_initial_angle(mut self, angle: RangeF32) -> Self {
        self.initial_angle = angle;
        self
    }

    #[must_use]
    pub const fn with_initial_size(mut self, size: RangeVec2) -> Self {
        self.initial_size = size;
        self
    }

    #[must_use]
    pub const fn with_gravity(mut self, gravity: Vec2) -> Self {
        self.gravity = gravity;
        self
    }

    #[must_use]
    pub const fn with_linear_drag(mut self, drag: f32) -> Self {
        self.linear_drag = drag;
        self
    }

    #[must_use]
    pub fn with_size_over_life(mut self, curve: Curve1d) -> Self {
        self.size_over_life = curve;
        self
    }

    #[must_use]
    pub fn with_color_over_life(mut self, gradient: ColorGradient) -> Self {
        self.color_over_life = gradient;
        self
    }

    #[must_use]
    pub const fn with_velocity_alignment(mut self, align: bool, stretch: f32) -> Self {
        self.align_to_velocity = align;
        self.velocity_stretch = stretch;
        self
    }

    #[must_use]
    pub fn with_texture(mut self, texture: Handle<TextureAsset>) -> Self {
        self.texture = Some(texture);
        self
    }

    #[must_use]
    pub const fn with_bindless_texture(mut self, index: BindlessTextureIndex) -> Self {
        self.bindless_texture = Some(index);
        self
    }

    #[must_use]
    pub fn with_atlas(mut self, atlas: Handle<TextureAtlas>, frames: Vec<AtlasRegionId>) -> Self {
        self.atlas = Some(atlas);
        self.frames = frames;
        self
    }

    #[must_use]
    pub const fn with_filter(mut self, filter: SpriteFilter) -> Self {
        self.filter = filter;
        self
    }

    #[must_use]
    pub const fn with_blend(mut self, blend: BlendMode2d) -> Self {
        self.blend = blend;
        self
    }

    #[must_use]
    pub const fn with_sprite_shape(mut self, sprite_shape: SpriteShape) -> Self {
        self.sprite_shape = sprite_shape;
        self
    }

    #[must_use]
    pub const fn with_hard_edges(mut self, hard_edges: bool) -> Self {
        self.hard_edges = hard_edges;
        self
    }

    #[must_use]
    pub const fn with_lit(mut self, lit: bool) -> Self {
        self.lit = lit;
        self
    }
}

impl Asset for ParticleEffect2d {
    type Decoded = Self;

    fn upload_gpu(
        decoded: Self::Decoded,
        _existing: Option<&mut Self>,
        _ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError> {
        Ok(decoded)
    }
}

/// RON file schema for `.particle.ron` 2D particle effect assets.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ParticleEffect2dFile {
    pub capacity: u32,
    pub space: SimulationSpace2d,
    pub duration: Option<f32>,
    pub looping: bool,
    pub prewarm: bool,
    pub spawn_rate: f32,
    pub bursts: Vec<ParticleBurst2d>,
    pub shape: EmitterShape2d,
    pub lifetime: RangeF32,
    pub initial_speed: RangeF32,
    pub initial_angle: RangeF32,
    pub initial_rotation: RangeF32,
    pub angular_velocity: RangeF32,
    pub initial_size: RangeVec2,
    pub gravity: Vec2,
    pub linear_drag: f32,
    pub size_over_life: Curve1d,
    pub color_over_life: ColorGradient,
    pub align_to_velocity: bool,
    pub velocity_stretch: f32,
    pub texture_path: Option<String>,
    pub atlas_path: Option<String>,
    pub frames: Vec<u32>,
    pub filter: ParticleFilter,
    pub blend: ParticleBlendMode,
    pub sprite_shape: SpriteShape,
    pub hard_edges: bool,
    pub lit: bool,
}

impl Default for ParticleEffect2dFile {
    fn default() -> Self {
        Self::from_effect(&ParticleEffect2d::default())
    }
}

impl ParticleEffect2dFile {
    /// Converts a runtime [`ParticleEffect2d`] into its serializable [`ParticleEffect2dFile`]
    /// representation (excluding runtime GPU handles).
    #[must_use]
    pub fn from_effect(d: &ParticleEffect2d) -> Self {
        Self {
            capacity: d.capacity,
            space: d.space,
            duration: d.duration,
            looping: d.looping,
            prewarm: d.prewarm,
            spawn_rate: d.spawn_rate,
            bursts: d.bursts.clone(),
            shape: d.shape,
            lifetime: d.lifetime,
            initial_speed: d.initial_speed,
            initial_angle: d.initial_angle,
            initial_rotation: d.initial_rotation,
            angular_velocity: d.angular_velocity,
            initial_size: d.initial_size,
            gravity: d.gravity,
            linear_drag: d.linear_drag,
            size_over_life: d.size_over_life.clone(),
            color_over_life: d.color_over_life.clone(),
            align_to_velocity: d.align_to_velocity,
            velocity_stretch: d.velocity_stretch,
            texture_path: None,
            atlas_path: None,
            frames: d.frames.iter().map(|id| id.0).collect(),
            filter: d.filter.into(),
            blend: d.blend.into(),
            sprite_shape: d.sprite_shape,
            hard_edges: d.hard_edges,
            lit: d.lit,
        }
    }

    /// Converts this serializable descriptor into a [`ParticleEffect2d`] with optional
    /// pre-resolved texture and atlas handles.
    #[must_use]
    pub fn into_effect(
        self,
        texture: Option<Handle<TextureAsset>>,
        atlas: Option<Handle<TextureAtlas>>,
    ) -> ParticleEffect2d {
        ParticleEffect2d {
            capacity: self.capacity,
            space: self.space,
            duration: self.duration,
            looping: self.looping,
            prewarm: self.prewarm,
            spawn_rate: self.spawn_rate,
            bursts: self.bursts,
            shape: self.shape,
            lifetime: self.lifetime,
            initial_speed: self.initial_speed,
            initial_angle: self.initial_angle,
            initial_rotation: self.initial_rotation,
            angular_velocity: self.angular_velocity,
            initial_size: self.initial_size,
            gravity: self.gravity,
            linear_drag: self.linear_drag,
            size_over_life: self.size_over_life,
            color_over_life: self.color_over_life,
            align_to_velocity: self.align_to_velocity,
            velocity_stretch: self.velocity_stretch,
            texture,
            bindless_texture: None,
            atlas,
            frames: self.frames.into_iter().map(AtlasRegionId).collect(),
            filter: self.filter.into(),
            blend: self.blend.into(),
            sprite_shape: self.sprite_shape,
            hard_edges: self.hard_edges,
            lit: self.lit,
        }
    }
}

/// [`AssetLoader`] for `.particle.ron` files producing [`ParticleEffect2d`] assets.
#[derive(Debug, Clone, Default)]
pub struct ParticleEffect2dLoader;

impl AssetLoader for ParticleEffect2dLoader {
    type Asset = ParticleEffect2d;

    fn extensions(&self) -> &[&str] {
        &["particle.ron"]
    }

    fn discover_dependencies(
        &self,
        bytes: &[u8],
        ctx: &LoadContext,
    ) -> Result<Vec<AssetDependency>, AssetError> {
        let text = std::str::from_utf8(bytes).map_err(|e| AssetError::Decode(e.to_string()))?;
        let file: ParticleEffect2dFile =
            ron::from_str(text).map_err(|e| AssetError::Decode(e.to_string()))?;

        let mut deps = Vec::new();
        if let Some(ref tex_rel) = file.texture_path {
            let uri = ctx.resolve_relative(tex_rel)?;
            deps.push(AssetDependency::asset::<TextureAsset>(AssetPath::from(uri)));
        }
        if let Some(ref atlas_rel) = file.atlas_path {
            let uri = ctx.resolve_relative(atlas_rel)?;
            deps.push(AssetDependency::asset::<TextureAtlas>(AssetPath::from(uri)));
        }
        Ok(deps)
    }

    fn decode(
        &self,
        bytes: &[u8],
        deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<ParticleEffect2d, AssetError> {
        let text = std::str::from_utf8(bytes).map_err(|e| AssetError::Decode(e.to_string()))?;
        let file: ParticleEffect2dFile =
            ron::from_str(text).map_err(|e| AssetError::Decode(e.to_string()))?;

        let texture = if let Some(ref tex_rel) = file.texture_path {
            let path = AssetPath::from(ctx.resolve_relative(tex_rel)?);
            deps.handle::<TextureAsset>(&path)
        } else {
            None
        };

        let atlas = if let Some(ref atlas_rel) = file.atlas_path {
            let path = AssetPath::from(ctx.resolve_relative(atlas_rel)?);
            deps.handle::<TextureAtlas>(&path)
        } else {
            None
        };

        Ok(ParticleEffect2d {
            capacity: file.capacity,
            space: file.space,
            duration: file.duration,
            looping: file.looping,
            prewarm: file.prewarm,
            spawn_rate: file.spawn_rate,
            bursts: file.bursts,
            shape: file.shape,
            lifetime: file.lifetime,
            initial_speed: file.initial_speed,
            initial_angle: file.initial_angle,
            initial_rotation: file.initial_rotation,
            angular_velocity: file.angular_velocity,
            initial_size: file.initial_size,
            gravity: file.gravity,
            linear_drag: file.linear_drag,
            size_over_life: file.size_over_life,
            color_over_life: file.color_over_life,
            align_to_velocity: file.align_to_velocity,
            velocity_stretch: file.velocity_stretch,
            texture,
            bindless_texture: None,
            atlas,
            frames: file.frames.into_iter().map(AtlasRegionId).collect(),
            filter: file.filter.into(),
            blend: file.blend.into(),
            sprite_shape: file.sprite_shape,
            hard_edges: file.hard_edges,
            lit: file.lit,
        })
    }
}

/// Source of a [`ParticleEmitter2d`]'s effect definition: inline config or managed asset handle.
#[derive(Debug, Clone)]
pub enum ParticleEffectSource {
    Inline(Box<ParticleEffect2d>),
    Asset(Handle<ParticleEffect2d>),
}

/// Structure-of-Arrays runtime state owned by each [`ParticleEmitter2d`].
#[derive(Debug, Clone, Default)]
pub(crate) struct ParticlePool2d {
    alive: usize,
    initialized: bool,
    elapsed: f32,
    spawn_accumulator: f32,
    pending_manual_burst: u32,
    rng_state: u64,
    last_emitter_pos: Option<Vec2>,
    pub(crate) pos_x: Vec<f32>,
    pub(crate) pos_y: Vec<f32>,
    vel_x: Vec<f32>,
    vel_y: Vec<f32>,
    age: Vec<f32>,
    inv_lifetime: Vec<f32>,
    rotation: Vec<f32>,
    angular_vel: Vec<f32>,
    base_size_x: Vec<f32>,
    base_size_y: Vec<f32>,
    bounds_min: Vec2,
    bounds_max: Vec2,
}

impl ParticlePool2d {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng_state;
        if x == 0 {
            x = DEFAULT_RNG_SEED;
        }
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        // 24-bit mantissa uniform float in [0.0, 1.0)
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    fn ensure_capacity(&mut self, capacity: usize) {
        if self.pos_x.len() < capacity {
            self.pos_x.resize(capacity, 0.0);
            self.pos_y.resize(capacity, 0.0);
            self.vel_x.resize(capacity, 0.0);
            self.vel_y.resize(capacity, 0.0);
            self.age.resize(capacity, 0.0);
            self.inv_lifetime.resize(capacity, 1.0);
            self.rotation.resize(capacity, 0.0);
            self.angular_vel.resize(capacity, 0.0);
            self.base_size_x.resize(capacity, 0.0);
            self.base_size_y.resize(capacity, 0.0);
        } else if self.alive > capacity {
            self.alive = capacity;
        }
    }

    fn clear(&mut self) {
        self.alive = 0;
        self.elapsed = 0.0;
        self.spawn_accumulator = 0.0;
        self.pending_manual_burst = 0;
        self.last_emitter_pos = None;
        self.bounds_min = Vec2::ZERO;
        self.bounds_max = Vec2::ZERO;
    }

    #[inline]
    fn swap_remove(&mut self, idx: usize) {
        let last = self.alive - 1;
        if idx != last {
            self.pos_x[idx] = self.pos_x[last];
            self.pos_y[idx] = self.pos_y[last];
            self.vel_x[idx] = self.vel_x[last];
            self.vel_y[idx] = self.vel_y[last];
            self.age[idx] = self.age[last];
            self.inv_lifetime[idx] = self.inv_lifetime[last];
            self.rotation[idx] = self.rotation[last];
            self.angular_vel[idx] = self.angular_vel[last];
            self.base_size_x[idx] = self.base_size_x[last];
            self.base_size_y[idx] = self.base_size_y[last];
        }
        self.alive = last;
    }

    fn spawn_one(
        &mut self,
        effect: &ParticleEffect2d,
        origin: Vec2,
        initial_age: f32,
        capacity: usize,
    ) {
        if self.alive >= capacity {
            return;
        }

        let (offset, dir_angle) = match effect.shape {
            EmitterShape2d::Point => (Vec2::ZERO, effect.initial_angle.sample(self.next_f32())),
            EmitterShape2d::Circle { radius, edge_only } => {
                let theta = self.next_f32() * TAU;
                let r = if edge_only {
                    radius
                } else {
                    radius * self.next_f32().sqrt()
                };
                let off = Vec2::new(theta.cos() * r, theta.sin() * r);
                let angle = effect.initial_angle.sample(self.next_f32());
                (off, angle)
            }
            EmitterShape2d::Rect { half_extents } => {
                let rx = (self.next_f32() * 2.0 - 1.0) * half_extents.x;
                let ry = (self.next_f32() * 2.0 - 1.0) * half_extents.y;
                let angle = effect.initial_angle.sample(self.next_f32());
                (Vec2::new(rx, ry), angle)
            }
            EmitterShape2d::Cone { angle, spread } => {
                let half = spread * 0.5;
                let a = angle + (self.next_f32() * 2.0 - 1.0) * half;
                (Vec2::ZERO, a)
            }
        };

        let lifetime = effect.lifetime.sample(self.next_f32()).max(1e-4);
        let speed = effect.initial_speed.sample(self.next_f32());
        let rot = effect.initial_rotation.sample(self.next_f32());
        let ang_vel = effect.angular_velocity.sample(self.next_f32());
        let size = effect.initial_size.sample(self.next_f32());

        let vx = dir_angle.cos() * speed;
        let vy = dir_angle.sin() * speed;

        let px = origin.x + offset.x + vx * initial_age;
        let py = origin.y + offset.y + vy * initial_age;

        let idx = self.alive;
        self.pos_x[idx] = px;
        self.pos_y[idx] = py;
        self.vel_x[idx] = vx;
        self.vel_y[idx] = vy;
        self.age[idx] = initial_age;
        self.inv_lifetime[idx] = 1.0 / lifetime;
        self.rotation[idx] = rot + ang_vel * initial_age;
        self.angular_vel[idx] = ang_vel;
        self.base_size_x[idx] = size.x.max(0.0);
        self.base_size_y[idx] = size.y.max(0.0);
        self.alive += 1;
    }

    fn step_once(
        &mut self,
        effect: &ParticleEffect2d,
        emitter_pos: Vec2,
        dt: f32,
        emit_enabled: bool,
        bounds_padding: f32,
    ) {
        let capacity = effect.capacity as usize;
        if capacity == 0 {
            self.alive = 0;
            return;
        }
        self.ensure_capacity(capacity);

        let prev_elapsed = self.elapsed;
        let mut curr_elapsed = prev_elapsed + dt;
        let mut can_emit = emit_enabled;

        if let Some(dur) = effect.duration {
            let dur = dur.max(1e-4);
            if effect.looping {
                while curr_elapsed >= dur {
                    curr_elapsed -= dur;
                }
            } else if prev_elapsed >= dur {
                can_emit = false;
                curr_elapsed = dur;
            }
        }
        self.elapsed = curr_elapsed;

        let spawn_origin_curr = match effect.space {
            SimulationSpace2d::World => emitter_pos,
            SimulationSpace2d::Local => Vec2::ZERO,
        };
        let spawn_origin_prev = match effect.space {
            SimulationSpace2d::World => self.last_emitter_pos.unwrap_or(emitter_pos),
            SimulationSpace2d::Local => Vec2::ZERO,
        };
        self.last_emitter_pos = Some(emitter_pos);

        // 1. Advance existing particles and swap-remove expired ones.
        let drag_factor = if effect.linear_drag > 0.0 {
            (-effect.linear_drag * dt).exp()
        } else {
            1.0
        };
        let gx = effect.gravity.x * dt;
        let gy = effect.gravity.y * dt;

        let mut i = 0;
        while i < self.alive {
            let new_age = self.age[i] + dt;
            if new_age * self.inv_lifetime[i] >= 1.0 {
                self.swap_remove(i);
                continue;
            }
            self.age[i] = new_age;
            let vx = (self.vel_x[i] + gx) * drag_factor;
            let vy = (self.vel_y[i] + gy) * drag_factor;
            self.vel_x[i] = vx;
            self.vel_y[i] = vy;
            self.pos_x[i] += vx * dt;
            self.pos_y[i] += vy * dt;
            self.rotation[i] += self.angular_vel[i] * dt;
            i += 1;
        }

        // 2. Manual one-shot bursts (always honored even if emit_enabled is false).
        let manual = std::mem::take(&mut self.pending_manual_burst);
        for _ in 0..manual {
            self.spawn_one(effect, spawn_origin_curr, 0.0, capacity);
        }

        // 3. Timed bursts & continuous spawn rate.
        if can_emit {
            let wrapped = effect.looping && effect.duration.is_some() && curr_elapsed < prev_elapsed;
            for burst in &effect.bursts {
                let cycles = burst.cycles.max(1);
                for c in 0..cycles {
                    let trigger_t = burst.time + burst.interval * (c as f32);
                    let fired = if wrapped {
                        let dur = effect.duration.unwrap_or(f32::MAX);
                        (trigger_t > prev_elapsed && trigger_t <= dur)
                            || (trigger_t >= 0.0 && trigger_t <= curr_elapsed)
                    } else if prev_elapsed == 0.0 && trigger_t == 0.0 {
                        true
                    } else {
                        trigger_t > prev_elapsed && trigger_t <= curr_elapsed
                    };
                    if fired {
                        let count = burst.count.sample(self.next_f32());
                        for _ in 0..count {
                            self.spawn_one(effect, spawn_origin_curr, 0.0, capacity);
                        }
                    }
                }
            }

            if effect.spawn_rate > 0.0 {
                self.spawn_accumulator += effect.spawn_rate * dt;
                let to_spawn = self.spawn_accumulator.floor() as u32;
                self.spawn_accumulator -= to_spawn as f32;
                if to_spawn > 0 {
                    let inv_n = 1.0 / (to_spawn as f32);
                    for s in 0..to_spawn {
                        let frac = ((s as f32) + 0.5) * inv_n;
                        let origin = spawn_origin_prev.lerp(spawn_origin_curr, frac);
                        let sub_age = (1.0 - frac) * dt;
                        self.spawn_one(effect, origin, sub_age, capacity);
                    }
                }
            }
        }

        // 4. Recompute tight AABB for O(1) emitter frustum culling.
        if self.alive == 0 {
            self.bounds_min = spawn_origin_curr;
            self.bounds_max = spawn_origin_curr;
        } else {
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut max_half = 0.0_f32;
            for idx in 0..self.alive {
                let x = self.pos_x[idx];
                let y = self.pos_y[idx];
                if x < min_x {
                    min_x = x;
                }
                if x > max_x {
                    max_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if y > max_y {
                    max_y = y;
                }
                let s = self.base_size_x[idx].max(self.base_size_y[idx]);
                if s > max_half {
                    max_half = s;
                }
            }
            let pad = max_half + bounds_padding.max(0.0);
            self.bounds_min = Vec2::new(min_x - pad, min_y - pad);
            self.bounds_max = Vec2::new(max_x + pad, max_y + pad);
        }
    }
}

/// 2D particle emitter ECS component paired with [`crate::scene::Transform`] /
/// [`GlobalTransform`] and optional [`SortOrder2d`].
#[derive(Debug, Clone)]
pub struct ParticleEmitter2d {
    pub source: ParticleEffectSource,
    pub playing: bool,
    pub emit_enabled: bool,
    pub seed: u64,
    pub bounds_padding: f32,
    pub(crate) runtime: ParticlePool2d,
}

impl ParticleEmitter2d {
    /// Creates a new emitter from an inline [`ParticleEffect2d`].
    #[must_use]
    pub fn new(effect: ParticleEffect2d) -> Self {
        Self {
            source: ParticleEffectSource::Inline(Box::new(effect)),
            playing: true,
            emit_enabled: true,
            seed: DEFAULT_RNG_SEED,
            bounds_padding: 0.5,
            runtime: ParticlePool2d::default(),
        }
    }

    /// Creates a new emitter backed by a `.particle.ron` [`Handle<ParticleEffect2d>`] asset.
    #[must_use]
    pub fn from_asset(handle: Handle<ParticleEffect2d>) -> Self {
        Self {
            source: ParticleEffectSource::Asset(handle),
            playing: true,
            emit_enabled: true,
            seed: DEFAULT_RNG_SEED,
            bounds_padding: 0.5,
            runtime: ParticlePool2d::default(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_playing(mut self, playing: bool) -> Self {
        self.playing = playing;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_emit_enabled(mut self, emit_enabled: bool) -> Self {
        self.emit_enabled = emit_enabled;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_bounds_padding(mut self, padding: f32) -> Self {
        self.bounds_padding = padding;
        self
    }

    /// Starts or resumes simulation and emission.
    #[inline]
    pub fn play(&mut self) {
        self.playing = true;
        self.emit_enabled = true;
    }

    /// Pauses simulation (particles freeze in place).
    #[inline]
    pub fn pause(&mut self) {
        self.playing = false;
    }

    /// Stops spawning new particles while allowing existing particles to live out their lifetime.
    #[inline]
    pub fn stop(&mut self) {
        self.emit_enabled = false;
    }

    /// Immediately removes all live particles and resets emitter time.
    #[inline]
    pub fn clear(&mut self) {
        self.runtime.clear();
        self.runtime.initialized = false;
    }

    /// Queues an immediate one-shot burst of `count` particles on the next simulation tick.
    #[inline]
    pub fn emit_burst(&mut self, count: u32) {
        self.runtime.pending_manual_burst = self.runtime.pending_manual_burst.saturating_add(count);
    }

    /// Returns the number of currently alive particles in this emitter.
    #[inline]
    #[must_use]
    pub const fn alive_count(&self) -> usize {
        self.runtime.alive
    }

    /// Resolves this emitter's [`ParticleEffect2d`] either inline or from `assets`.
    #[inline]
    #[must_use]
    pub fn resolve_effect<'a>(&'a self, assets: Option<&'a AssetServer>) -> Option<&'a ParticleEffect2d> {
        match &self.source {
            ParticleEffectSource::Inline(effect) => Some(effect),
            ParticleEffectSource::Asset(handle) => {
                assets.and_then(|server| server.get::<ParticleEffect2d>(handle.id()))
            }
        }
    }

    /// Advances this emitter by `dt` seconds at world position `emitter_pos`.
    pub fn step(&mut self, dt: f32, emitter_pos: Vec2, assets: Option<&AssetServer>) {
        if !self.playing || dt <= 0.0 {
            return;
        }
        // Clone-free resolution: handle Inline vs Asset cleanly without borrow conflict.
        match &self.source {
            ParticleEffectSource::Inline(effect) => {
                step_pool_with_effect(
                    &mut self.runtime,
                    effect,
                    self.seed,
                    self.emit_enabled,
                    self.bounds_padding,
                    emitter_pos,
                    dt,
                );
            }
            ParticleEffectSource::Asset(handle) => {
                if let Some(effect) = assets.and_then(|s| s.get::<ParticleEffect2d>(handle.id())) {
                    step_pool_with_effect(
                        &mut self.runtime,
                        effect,
                        self.seed,
                        self.emit_enabled,
                        self.bounds_padding,
                        emitter_pos,
                        dt,
                    );
                }
            }
        }
    }
}

fn step_pool_with_effect(
    runtime: &mut ParticlePool2d,
    effect: &ParticleEffect2d,
    seed: u64,
    emit_enabled: bool,
    bounds_padding: f32,
    emitter_pos: Vec2,
    dt: f32,
) {
    if !runtime.initialized {
        runtime.initialized = true;
        runtime.rng_state = if seed == 0 { DEFAULT_RNG_SEED } else { seed };
        runtime.last_emitter_pos = Some(emitter_pos);
        if effect.prewarm && emit_enabled {
            let prewarm_time = effect
                .duration
                .unwrap_or_else(|| effect.lifetime.max.max(0.5));
            let steps = ((prewarm_time / PREWARM_STEP_SECS).ceil() as u32).min(MAX_PREWARM_STEPS);
            for _ in 0..steps {
                runtime.step_once(effect, emitter_pos, PREWARM_STEP_SECS, true, bounds_padding);
            }
        }
    }
    runtime.step_once(effect, emitter_pos, dt, emit_enabled, bounds_padding);
}

struct SyncEmitterPtr(*mut ParticleEmitter2d);
// SAFETY: `TaskPool::parallel_for` assigns each index `i` exclusively to a single worker.
unsafe impl Sync for SyncEmitterPtr {}

impl SyncEmitterPtr {
    #[inline]
    unsafe fn get_mut(&self, index: usize) -> &mut ParticleEmitter2d {
        // SAFETY: caller guarantees `index` is in-bounds and uniquely accessed.
        unsafe { &mut *self.0.add(index) }
    }
}

struct SyncCountSlot(UnsafeCell<u32>);
unsafe impl Sync for SyncCountSlot {}

/// Worker-eligible system that advances all simulating [`ParticleEmitter2d`] components in
/// `Update` using each emitter's scene clock, parallelizing across [`TaskPool`] when multiple
/// emitters are active.
pub fn simulate_particles_2d_system(
    (time, scene_manager): (Res<Time>, Res<SceneManager>),
    assets: Res<AssetServer>,
    pool: Res<TaskPool>,
    mut query: QueryView<(
        &GlobalTransform,
        &mut ParticleEmitter2d,
        Option<&SceneMember>,
    )>,
    mut stats: ResMut<Particle2dStats>,
) {
    stats.active_emitters = 0;
    stats.alive_particles = 0;
    let assets_ref: Option<&AssetServer> = Some(&*assets);
    let time_ref: &Time = &time;
    let mgr_ref: &SceneManager = &scene_manager;

    query.for_each_slices(|_, (transforms, emitters, members)| {
        let len = emitters.len();

        if len >= PARALLEL_PARTICLE_SIM_THRESHOLD && pool.thread_count() > 1 {
            let ptr = SyncEmitterPtr(emitters.as_mut_ptr());
            let counts: Vec<SyncCountSlot> =
                (0..len).map(|_| SyncCountSlot(UnsafeCell::new(0))).collect();
            let active_flags: Vec<SyncCountSlot> =
                (0..len).map(|_| SyncCountSlot(UnsafeCell::new(0))).collect();

            pool.parallel_for(len, |i| {
                // SAFETY: `i` is unique across all parallel workers and within `0..len`.
                let emitter = unsafe { ptr.get_mut(i) };
                let member = members.map(|m| &m[i]);
                if entity_is_simulating(member) {
                    let dt = mgr_ref.delta_secs_for(member, time_ref);
                    let pos = transforms[i].translation().truncate();
                    emitter.step(dt, pos, assets_ref);
                    // SAFETY: `i` is unique across all parallel workers.
                    unsafe {
                        *active_flags[i].0.get() = 1;
                    }
                }
                // SAFETY: `i` is unique across all parallel workers.
                unsafe {
                    *counts[i].0.get() = emitter.alive_count() as u32;
                }
            });

            for slot in active_flags {
                stats.active_emitters += slot.0.into_inner();
            }
            for slot in counts {
                stats.alive_particles += slot.0.into_inner();
            }
        } else {
            for (idx, (tf, emitter)) in transforms.iter().zip(emitters.iter_mut()).enumerate() {
                let member = members.map(|m| &m[idx]);
                if entity_is_simulating(member) {
                    let dt = mgr_ref.delta_secs_for(member, time_ref);
                    let pos = tf.translation().truncate();
                    emitter.step(dt, pos, assets_ref);
                    stats.active_emitters += 1;
                }
                stats.alive_particles += emitter.alive_count() as u32;
            }
        }
    });
}

/// Worker-eligible extraction system that culls visible [`ParticleEmitter2d`]s against the
/// active primary [`Camera2d`] and appends particle [`ExtractedSprite`]s into
/// [`Frame2dStaging::extracted`] so they sort and mega-batch alongside sprites and tilemaps.
pub fn extract_particles_2d_system(
    mut cameras: QueryView<(&GlobalTransform, &Camera2d, Option<&SceneMember>)>,
    mut emitters: QueryView<(
        &GlobalTransform,
        &ParticleEmitter2d,
        Option<&SortOrder2d>,
        Option<&SceneMember>,
    )>,
    assets: Res<AssetServer>,
    visibility_filter: OptRes<EditorVisibilityFilter>,
    mut staging: ResMut<Frame2dStaging>,
    mut stats: ResMut<Particle2dStats>,
) {
    stats.culled_emitters = 0;
    stats.submitted_particles = 0;

    // Find active primary Camera2d (ViewId(0)), with deterministic priority/entity tie-breaking.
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

    let view_rect = cam.world_rect(&cam_tf);
    let snap_enabled = matches!(
        cam.pixel_snap,
        PixelSnapMode::WorldGrid { .. } | PixelSnapMode::VirtualCanvas { .. }
    );
    let assets_ref: Option<&AssetServer> = Some(&*assets);

    emitters.for_each_slices(|entities, (transforms, emitter_slice, sort_slice, members)| {
        for (idx, (&entity, emitter)) in entities.iter().zip(emitter_slice.iter()).enumerate() {
            let member = members.map(|m| &m[idx]);
            let alive = emitter.runtime.alive;
            if alive == 0
                || !entity_visible_to_view(
                    entity,
                    member,
                    cam.render_layers,
                    visibility_filter.get(),
                )
            {
                continue;
            }

            let Some(effect) = emitter.resolve_effect(assets_ref) else {
                continue;
            };

            let tf_world = transforms[idx].to_mat4();
            let emitter_origin = tf_world.w_axis.truncate().truncate();
            let world_z = tf_world.w_axis.z;

            // Compute emitter world AABB and frustum-cull.
            let bounds = match effect.space {
                SimulationSpace2d::World => {
                    Rect2d::new(emitter.runtime.bounds_min, emitter.runtime.bounds_max)
                }
                SimulationSpace2d::Local => Rect2d::new(
                    emitter.runtime.bounds_min + emitter_origin,
                    emitter.runtime.bounds_max + emitter_origin,
                ),
            };
            if cam.culling && !view_rect.intersects(bounds) {
                stats.culled_emitters += 1;
                continue;
            }

            // Resolve bindless texture once per emitter.
            let tex_bindless = if let Some(ref handle) = effect.texture {
                if let Some(asset) = assets.get(handle.id()) {
                    Some(asset.bindless_index)
                } else {
                    // Texture still loading; skip until ready.
                    continue;
                }
            } else {
                effect.bindless_texture
            };

            let (texture_idx, flags) = match tex_bindless {
                Some(tex) if tex.is_valid() => (tex.raw(), 0u32),
                _ => (BindlessTextureIndex::INVALID.raw(), SPRITE_FLAG_SOLID),
            };

            // Resolve atlas once per emitter if flipbook frames are configured.
            let atlas_ref = effect
                .atlas
                .as_ref()
                .and_then(|h| assets.get::<TextureAtlas>(h.id()));
            if effect.atlas.is_some() && atlas_ref.is_none() {
                // Atlas still loading.
                continue;
            }

            let sort = sort_slice.map_or_else(SortOrder2d::default, |s| s[idx]);
            let unlit = !effect.lit;
            let pool = &emitter.runtime;

            staging.extracted.reserve(alive);
            for i in 0..alive {
                let life_t = (pool.age[i] * pool.inv_lifetime[i]).clamp(0.0, 1.0);
                let size_mul = effect.size_over_life.sample(life_t).max(0.0);
                let mut sx = pool.base_size_x[i] * size_mul;
                let sy = pool.base_size_y[i] * size_mul;
                if sx <= 1e-6 || sy <= 1e-6 {
                    continue;
                }

                let mut pos = Vec2::new(pool.pos_x[i], pool.pos_y[i]);
                if effect.space == SimulationSpace2d::Local {
                    pos += emitter_origin;
                }
                if snap_enabled {
                    pos = cam.snap_world_xy(pos);
                }

                let (cos_r, sin_r) = if effect.align_to_velocity {
                    let vx = pool.vel_x[i];
                    let vy = pool.vel_y[i];
                    let speed_sq = vx * vx + vy * vy;
                    if speed_sq > 1e-8 {
                        let speed = speed_sq.sqrt();
                        sx += speed * effect.velocity_stretch;
                        (vx / speed, vy / speed)
                    } else {
                        let r = pool.rotation[i];
                        (r.cos(), r.sin())
                    }
                } else {
                    let r = pool.rotation[i];
                    (r.cos(), r.sin())
                };

                let col0 = Vec2::new(cos_r * sx, sin_r * sx);
                let col1 = Vec2::new(-sin_r * sy, cos_r * sy);
                let origin = pos - (col0 + col1) * 0.5;

                let (uv_min, uv_max) = if let (Some(atlas), false) =
                    (atlas_ref, effect.frames.is_empty())
                {
                    let frame_idx =
                        ((life_t * effect.frames.len() as f32) as usize).min(effect.frames.len() - 1);
                    atlas
                        .uv_rect(effect.frames[frame_idx])
                        .unwrap_or(([0.0, 0.0], [1.0, 1.0]))
                } else {
                    ([0.0, 0.0], [1.0, 1.0])
                };

                let color = effect.color_over_life.sample(life_t);
                let mut instance = GpuSpriteInstance {
                    basis_xy: [col0.x, col0.y, col1.x, col1.y],
                    origin_z: [origin.x, origin.y, world_z, 0.0],
                    uv_min: GpuSpriteInstance::pack_uv(uv_min),
                    uv_max: GpuSpriteInstance::pack_uv(uv_max),
                    color: color.pack_rgba8(),
                    flags,
                    texture_idx,
                    sampler_idx: BindlessSamplerIndex::INVALID.raw(),
                    normal_idx: BindlessTextureIndex::INVALID.raw(),
                    custom_data: 0,
                    light_layers: 1,
                    occluder_id: 0,
                    _pad: [0; 2],
                };
                if effect.sprite_shape != SpriteShape::Rect {
                    effect
                        .sprite_shape
                        .apply_to_instance(&mut instance, effect.hard_edges);
                }

                let sort_key = build_particle_sort_key(sort, pos.y, world_z, effect.blend, entity);
                staging.extracted.push(ExtractedSprite {
                    sort_key,
                    blend: effect.blend,
                    filter: effect.filter,
                    unlit,
                    instance,
                });
                stats.submitted_particles += 1;
            }
        }
    });
}

#[inline]
fn build_particle_sort_key(
    sort: SortOrder2d,
    world_y: f32,
    world_z: f32,
    blend: BlendMode2d,
    entity: Entity,
) -> SpriteSortKey {
    SpriteSortKey::build(sort, world_y, world_z, blend, entity.index())
}
