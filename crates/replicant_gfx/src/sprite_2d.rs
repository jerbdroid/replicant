//! World-space 2D bindless mega-batched sprite renderer and `RenderGraph` pass hook.
//!
//! Uses vertex pulling (`draw(6, instance_count, 0, 0)`) from the global bindless
//! `g_buffers[]` heap via [`RingStorageBuffer`]. Because each [`GpuSpriteInstance`]
//! carries its own [`BindlessTextureIndex`] and [`BindlessSamplerIndex`], sprites
//! using different textures, atlases, or filter modes merge into a single draw call;
//! batches only break on [`BlendMode2d`] or [`ScissorRect`] changes.

use glam::{Mat4, Vec2};
use replicant_rhi::{
    BindlessSamplerIndex, BindlessStorageBufferIndex, BindlessTextureIndex, BlendFactor, BlendOp,
    ColorBlendState, ColorTargetState, CullMode, FrontFace, GraphicsPipelineDesc, LoadOp,
    MAX_PUSH_CONSTANT_BYTES, PipelineId, PolygonMode, PrimitiveTopology, PushConstantBytes,
    RhiResult, SamplerDesc, SamplerId, ScissorRect, ShaderModuleId, StoreOp, TextureFormat,
    Viewport,
};

use crate::GraphicsEngine;
use crate::color::Color;
use crate::gi_2d::{FrameGi2dData, FrameOptics2dData};
use crate::graph::{GraphTexture, RenderGraph};
use crate::light_2d::FrameLight2dData;
use crate::material::builtin_shaders;
use crate::ring_buffer::RingStorageBuffer;

/// Byte size of the per-view header (`Mat4 view_proj`) prepended before sprite instances.
pub const SPRITE_2D_HEADER_BYTES: usize = 64;

/// Sprite flag: ignore texture and render a solid-color quad.
pub const SPRITE_FLAG_SOLID: u32 = 1 << 0;

/// Sprite flag: mirror texture horizontally.
pub const SPRITE_FLAG_FLIP_X: u32 = 1 << 1;

/// Sprite flag: mirror texture vertically.
pub const SPRITE_FLAG_FLIP_Y: u32 = 1 << 2;

/// Sprite flag: use binary hard-edge cutoff (`d <= 0.0`) instead of `fwidth` anti-aliasing
/// for analytical SDF primitive shapes (ideal for crisp pixel-art virtual canvases).
pub const SPRITE_FLAG_SHAPE_HARD_EDGE: u32 = 1 << 3;

/// Bit shift of the 4-bit [`SpriteShapeKind`] discriminator inside [`GpuSpriteInstance::flags`].
pub const SPRITE_FLAG_SHAPE_SHIFT: u32 = 4;

/// Bit mask of the 4-bit [`SpriteShapeKind`] discriminator inside [`GpuSpriteInstance::flags`].
pub const SPRITE_FLAG_SHAPE_MASK: u32 = 0x0F << SPRITE_FLAG_SHAPE_SHIFT;

/// Push-constant flag: convert sRGB tint color to linear for `*Srgb` render targets.
const PC_FLAG_OUTPUT_LINEAR: u32 = 1 << 0;

/// Push-constant flag: multiply RGB as well as alpha by analytical shape coverage
/// (required for [`BlendMode2d::Premultiplied`] and [`BlendMode2d::Multiply`] batches).
const PC_FLAG_PREMULTIPLY_COVERAGE: u32 = 1 << 1;

/// Analytical 2D primitive shape kind encoded in bits `4..8` of [`GpuSpriteInstance::flags`].
///
/// Discriminant values match `SPRITE_SHAPE_*` constants in `shaders/sprite_2d.slang` verbatim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum SpriteShapeKind {
    /// Standard full-quad rectangle (fast path; zero SDF evaluation overhead).
    #[default]
    Rect = 0,
    /// Inscribed circle (`radius = min(half_w, half_h)`).
    Circle = 1,
    /// Axis-aligned ellipse filling `(width, height)`.
    Ellipse = 2,
    /// Rectangle with circular corners (`shape_param0` = world-space corner radius).
    RoundedRect = 3,
    /// Hollow circle/annulus (`shape_param0` = world-space ring thickness).
    Ring = 4,
    /// Stadium / capsule oriented automatically along the longer axis of `(width, height)`.
    Capsule = 5,
    /// Isosceles/skewed triangle (`shape_param0` = normalized apex X offset in `[-0.5, 0.5]`).
    Triangle = 6,
    /// Regular convex N-gon (`shape_param0` = `rotation_rad`, `custom_data` = `sides | (corner_norm << 16)`).
    RegularPolygon = 7,
    /// Regular N-pointed star (`shape_param0` = `rotation_rad`, `custom_data` = `points | (inner_ratio << 16)`).
    Star = 8,
}

impl SpriteShapeKind {
    /// Encodes this shape kind into its [`GpuSpriteInstance::flags`] bitfield position.
    #[inline]
    #[must_use]
    pub const fn to_flags(self) -> u32 {
        (self as u32) << SPRITE_FLAG_SHAPE_SHIFT
    }

    /// Decodes a [`SpriteShapeKind`] from [`GpuSpriteInstance::flags`] (unknown values fall back to `Rect`).
    #[inline]
    #[must_use]
    pub const fn from_flags(flags: u32) -> Self {
        match (flags & SPRITE_FLAG_SHAPE_MASK) >> SPRITE_FLAG_SHAPE_SHIFT {
            1 => Self::Circle,
            2 => Self::Ellipse,
            3 => Self::RoundedRect,
            4 => Self::Ring,
            5 => Self::Capsule,
            6 => Self::Triangle,
            7 => Self::RegularPolygon,
            8 => Self::Star,
            _ => Self::Rect,
        }
    }
}

/// Default initial sprite instance capacity per ring-buffered frame slot.
const DEFAULT_INITIAL_SPRITE_CAPACITY: usize = 2048;

/// Texture sampling filter for a 2D sprite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum SpriteFilter {
    /// Crisp nearest-neighbor sampling (ideal for pixel art).
    #[default]
    Nearest = 0,
    /// Smooth bilinear filtering (for vector/HD 2D art).
    Linear = 1,
}

/// Hardware color blend mode for a 2D sprite batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum BlendMode2d {
    /// Standard straight-alpha blending (`src.rgb * src.a + dst.rgb * (1 - src.a)`).
    #[default]
    Alpha = 0,
    /// Premultiplied alpha blending (`src.rgb + dst.rgb * (1 - src.a)`).
    Premultiplied = 1,
    /// Additive glow/VFX blending (`src.rgb * src.a + dst.rgb`).
    Additive = 2,
    /// Multiplicative darkening/tinting (`src.rgb * dst.rgb`).
    Multiply = 3,
}

impl BlendMode2d {
    pub const COUNT: usize = 4;

    pub const ALL: [Self; Self::COUNT] = [
        Self::Alpha,
        Self::Premultiplied,
        Self::Additive,
        Self::Multiply,
    ];

    #[inline]
    #[must_use]
    pub const fn as_index(self) -> usize {
        self as usize
    }

    #[inline]
    #[must_use]
    pub const fn blend_state(self) -> ColorBlendState {
        match self {
            Self::Alpha => ColorBlendState {
                src_color: BlendFactor::SrcAlpha,
                dst_color: BlendFactor::OneMinusSrcAlpha,
                color_op: BlendOp::Add,
                src_alpha: BlendFactor::One,
                dst_alpha: BlendFactor::OneMinusSrcAlpha,
                alpha_op: BlendOp::Add,
            },
            Self::Premultiplied => ColorBlendState {
                src_color: BlendFactor::One,
                dst_color: BlendFactor::OneMinusSrcAlpha,
                color_op: BlendOp::Add,
                src_alpha: BlendFactor::One,
                dst_alpha: BlendFactor::OneMinusSrcAlpha,
                alpha_op: BlendOp::Add,
            },
            Self::Additive => ColorBlendState {
                src_color: BlendFactor::SrcAlpha,
                dst_color: BlendFactor::One,
                color_op: BlendOp::Add,
                src_alpha: BlendFactor::Zero,
                dst_alpha: BlendFactor::One,
                alpha_op: BlendOp::Add,
            },
            Self::Multiply => ColorBlendState {
                src_color: BlendFactor::DstColor,
                dst_color: BlendFactor::OneMinusSrcAlpha,
                color_op: BlendOp::Add,
                src_alpha: BlendFactor::Zero,
                dst_alpha: BlendFactor::One,
                alpha_op: BlendOp::Add,
            },
        }
    }
}

/// 80-byte GPU-friendly 2D sprite instance (vertex-pulled via `g_buffers[]`).
///
/// Layout matches `shaders/sprite_2d.slang` verbatim.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSpriteInstance {
    /// 2D world basis vectors pre-scaled by sprite world size:
    /// `[col0.x, col0.y, col1.x, col1.y]`.
    pub basis_xy: [f32; 4],
    /// Bottom-left world-space quad origin `(origin.x, origin.y)`, `world_z`, and `shape_param0`.
    pub origin_z: [f32; 4],
    /// Atlas UV top-left encoded as normalized `u16` (`0..=65535`).
    pub uv_min: [u16; 2],
    /// Atlas UV bottom-right encoded as normalized `u16` (`0..=65535`).
    pub uv_max: [u16; 2],
    /// Packed RGBA8 sRGB-encoded tint (`r | (g << 8) | (b << 16) | (a << 24)`).
    pub color: u32,
    /// Bitmask of `SPRITE_FLAG_*` plus 4-bit [`SpriteShapeKind`] in bits `4..8`.
    pub flags: u32,
    /// Global bindless texture index (or `BindlessTextureIndex::INVALID` for solid quads).
    pub texture_idx: u32,
    /// Global bindless sampler index.
    pub sampler_idx: u32,
    /// Optional 2D normal-map bindless texture index.
    pub normal_idx: u32,
    /// Packed per-shape secondary payload (`shape_param1`, e.g., `sides | (unorm16 << 16)`).
    pub custom_data: u32,
    /// 32-bit 2D light layer membership mask (`0` = unaffected by lighting / unlit; default `1`).
    pub light_layers: u32,
    /// Per-entity receiver self-shadow exclusion ID (`0` = disabled).
    pub occluder_id: u32,
    /// Reserved 16-byte alignment padding.
    pub _pad: [u32; 2],
}

impl GpuSpriteInstance {
    pub const STRIDE: usize = 80;

    /// Encodes a `[0.0, 1.0]` UV coordinate as `u16`.
    #[inline]
    #[must_use]
    pub fn pack_uv(uv: [f32; 2]) -> [u16; 2] {
        [
            (uv[0].clamp(0.0, 1.0) * 65535.0).round() as u16,
            (uv[1].clamp(0.0, 1.0) * 65535.0).round() as u16,
        ]
    }

    /// Packs a `u8` count (`sides` / `points`) and a normalized `[0.0, 1.0]` float parameter
    /// into the 32-bit `custom_data` (`shape_param1`) field.
    #[inline]
    #[must_use]
    pub fn pack_shape_param1(count: u8, norm_param: f32) -> u32 {
        let hi = (norm_param.clamp(0.0, 1.0) * 65535.0).round() as u32;
        u32::from(count) | (hi << 16)
    }

    /// Configures the analytical SDF primitive shape fields in-place.
    #[inline]
    pub fn set_shape_raw(
        &mut self,
        kind: SpriteShapeKind,
        param0: f32,
        param1: u32,
        hard_edges: bool,
    ) {
        self.flags &= !(SPRITE_FLAG_SHAPE_MASK | SPRITE_FLAG_SHAPE_HARD_EDGE);
        self.flags |= kind.to_flags();
        if hard_edges {
            self.flags |= SPRITE_FLAG_SHAPE_HARD_EDGE;
        }
        self.origin_z[3] = param0;
        self.custom_data = param1;
    }

    /// Builder variant of [`Self::set_shape_raw`].
    #[inline]
    #[must_use]
    pub fn with_shape_raw(
        mut self,
        kind: SpriteShapeKind,
        param0: f32,
        param1: u32,
        hard_edges: bool,
    ) -> Self {
        self.set_shape_raw(kind, param0, param1, hard_edges);
        self
    }

    #[inline]
    #[must_use]
    pub fn with_circle(self, hard_edges: bool) -> Self {
        self.with_shape_raw(SpriteShapeKind::Circle, 0.0, 0, hard_edges)
    }

    #[inline]
    #[must_use]
    pub fn with_ellipse(self, hard_edges: bool) -> Self {
        self.with_shape_raw(SpriteShapeKind::Ellipse, 0.0, 0, hard_edges)
    }

    #[inline]
    #[must_use]
    pub fn with_rounded_rect(self, corner_radius: f32, hard_edges: bool) -> Self {
        self.with_shape_raw(
            SpriteShapeKind::RoundedRect,
            corner_radius.max(0.0),
            0,
            hard_edges,
        )
    }

    #[inline]
    #[must_use]
    pub fn with_ring(self, thickness: f32, hard_edges: bool) -> Self {
        self.with_shape_raw(SpriteShapeKind::Ring, thickness.max(0.0), 0, hard_edges)
    }

    #[inline]
    #[must_use]
    pub fn with_capsule(self, hard_edges: bool) -> Self {
        self.with_shape_raw(SpriteShapeKind::Capsule, 0.0, 0, hard_edges)
    }

    #[inline]
    #[must_use]
    pub fn with_triangle(self, apex_offset: f32, hard_edges: bool) -> Self {
        self.with_shape_raw(
            SpriteShapeKind::Triangle,
            apex_offset.clamp(-0.5, 0.5),
            0,
            hard_edges,
        )
    }

    #[inline]
    #[must_use]
    pub fn with_regular_polygon(
        self,
        sides: u8,
        rotation_rad: f32,
        corner_radius_norm: f32,
        hard_edges: bool,
    ) -> Self {
        self.with_shape_raw(
            SpriteShapeKind::RegularPolygon,
            rotation_rad,
            Self::pack_shape_param1(sides.max(3), corner_radius_norm),
            hard_edges,
        )
    }

    #[inline]
    #[must_use]
    pub fn with_star(
        self,
        points: u8,
        inner_ratio: f32,
        rotation_rad: f32,
        hard_edges: bool,
    ) -> Self {
        self.with_shape_raw(
            SpriteShapeKind::Star,
            rotation_rad,
            Self::pack_shape_param1(points.max(3), inner_ratio.clamp(0.05, 0.99)),
            hard_edges,
        )
    }

    /// Decodes the [`SpriteShapeKind`] stored in `self.flags`.
    #[inline]
    #[must_use]
    pub const fn shape_kind(&self) -> SpriteShapeKind {
        SpriteShapeKind::from_flags(self.flags)
    }

    /// Returns `true` when binary hard-edge SDF cutoff is enabled.
    #[inline]
    #[must_use]
    pub const fn shape_hard_edges(&self) -> bool {
        (self.flags & SPRITE_FLAG_SHAPE_HARD_EDGE) != 0
    }

    /// Returns the primary float shape parameter (`origin_z[3]`).
    #[inline]
    #[must_use]
    pub const fn shape_param0(&self) -> f32 {
        self.origin_z[3]
    }

    /// Returns the packed secondary shape payload (`custom_data`).
    #[inline]
    #[must_use]
    pub const fn shape_param1(&self) -> u32 {
        self.custom_data
    }

    /// Builds a [`GpuSpriteInstance`] from a world 4×4 transform matrix, sprite size,
    /// normalized anchor (`[0.5, 0.5]` = center, `[0.5, 0.0]` = bottom-center), UV rect,
    /// color tint, flags, and bindless texture/sampler indices.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[must_use]
    pub fn from_world_matrix(
        world: Mat4,
        size: Vec2,
        anchor: Vec2,
        uv_min: [f32; 2],
        uv_max: [f32; 2],
        color: Color,
        flags: u32,
        texture: Option<BindlessTextureIndex>,
        sampler: BindlessSamplerIndex,
    ) -> Self {
        let col0 = world.x_axis.truncate().truncate() * size.x;
        let col1 = world.y_axis.truncate().truncate() * size.y;
        let trans = world.w_axis.truncate();
        let origin = trans.truncate() - col0 * anchor.x - col1 * anchor.y;

        let (texture_idx, eff_flags) = match texture {
            Some(tex) if tex.is_valid() => (tex.raw(), flags),
            _ => (BindlessTextureIndex::INVALID.raw(), flags | SPRITE_FLAG_SOLID),
        };

        Self {
            basis_xy: [col0.x, col0.y, col1.x, col1.y],
            origin_z: [origin.x, origin.y, trans.z, 0.0],
            uv_min: Self::pack_uv(uv_min),
            uv_max: Self::pack_uv(uv_max),
            color: color.pack_rgba8(),
            flags: eff_flags,
            texture_idx,
            sampler_idx: sampler.raw(),
            normal_idx: BindlessTextureIndex::INVALID.raw(),
            custom_data: 0,
            light_layers: 1,
            occluder_id: 0,
            _pad: [0; 2],
        }
    }

    /// Serializes this sprite instance into 80 little-endian bytes.
    #[inline]
    pub fn write_le_bytes(&self, dst: &mut Vec<u8>) {
        for v in self.basis_xy {
            dst.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.origin_z {
            dst.extend_from_slice(&v.to_le_bytes());
        }
        let uv_min_pack = (self.uv_min[0] as u32) | ((self.uv_min[1] as u32) << 16);
        let uv_max_pack = (self.uv_max[0] as u32) | ((self.uv_max[1] as u32) << 16);
        dst.extend_from_slice(&uv_min_pack.to_le_bytes());
        dst.extend_from_slice(&uv_max_pack.to_le_bytes());
        dst.extend_from_slice(&self.color.to_le_bytes());
        dst.extend_from_slice(&self.flags.to_le_bytes());
        dst.extend_from_slice(&self.texture_idx.to_le_bytes());
        dst.extend_from_slice(&self.sampler_idx.to_le_bytes());
        dst.extend_from_slice(&self.normal_idx.to_le_bytes());
        dst.extend_from_slice(&self.custom_data.to_le_bytes());
        dst.extend_from_slice(&self.light_layers.to_le_bytes());
        dst.extend_from_slice(&self.occluder_id.to_le_bytes());
        for p in self._pad {
            dst.extend_from_slice(&p.to_le_bytes());
        }
    }
}

/// Contiguous slice of [`GpuSpriteInstance`]s sharing a hardware [`BlendMode2d`] and optional scissor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sprite2dBatch {
    pub blend: BlendMode2d,
    pub scissor: Option<ScissorRect>,
    pub first_instance: u32,
    pub instance_count: u32,
    /// Painter's-order sort key used to interleave sprite batches with tilemap chunk batches.
    pub sort_key: u64,
}

/// Geometry category of a generalized [`Draw2dPacket`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Draw2dKind {
    Sprite,
    Tilemap,
    Svg,
    Particle,
}

/// Self-contained bindless resource references bound by a [`Draw2dPacket`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Draw2dResources {
    Sprite {
        instance_buf: BindlessStorageBufferIndex,
    },
    Tilemap {
        chunk_buf: BindlessStorageBufferIndex,
        tile_buf: BindlessStorageBufferIndex,
    },
    Svg {
        asset_generation: u64,
        instance_buf: BindlessStorageBufferIndex,
        vertex_buf: BindlessStorageBufferIndex,
        index_buf: BindlessStorageBufferIndex,
        paint_buf: BindlessStorageBufferIndex,
    },
}

/// Draw call descriptor for a generalized [`Draw2dPacket`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Draw2dCommand {
    /// Vertex-pulled draw (`encoder.draw(vertex_count, instance_count, first_vertex, 0)`).
    /// Authoritative first-instance offset is carried in push constants (`base_instance`).
    VertexPulled {
        vertex_count: u32,
        first_vertex: u32,
        instance_count: u32,
    },
}

impl Draw2dCommand {
    #[inline]
    #[must_use]
    pub const fn instance_count(self) -> u32 {
        match self {
            Self::VertexPulled { instance_count, .. } => instance_count,
        }
    }

    #[inline]
    #[must_use]
    pub const fn vertex_count(self) -> u32 {
        match self {
            Self::VertexPulled { vertex_count, .. } => vertex_count,
        }
    }
}

/// Geometry-agnostic GPU draw packet emitted into [`Frame2dDraw`] by [`Sprite2dRenderer`],
/// [`crate::Tilemap2dRenderer`], and [`crate::Svg2dRenderer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Draw2dPacket {
    pub kind: Draw2dKind,
    /// Ascending back-to-front draw order inside the unified 2D render pass.
    pub sort_key: u64,
    pub pipeline: PipelineId,
    pub resources: Draw2dResources,
    pub push_constants: PushConstantBytes,
    /// Optional byte offset inside `push_constants` where `record_2d_packets_pass` stamps
    /// `(viewport_width: f32, viewport_height: f32)`.
    pub viewport_pc_offset: Option<u8>,
    pub scissor: Option<ScissorRect>,
    pub draw: Draw2dCommand,
}

/// Backwards-compatible alias for [`Draw2dPacket`].
pub type Sprite2dDrawPacket = Draw2dPacket;

/// Per-frame draw-packet profiling counters derived from [`Frame2dDraw`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Frame2dDrawStats {
    pub sprite_packets: u32,
    pub tilemap_packets: u32,
    pub svg_packets: u32,
    pub svg_instances: u32,
    pub svg_vertices: u64,
}

/// Upscaling filter used when presenting a low-resolution pixel-art virtual canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum UpscaleFilter {
    /// Crisp nearest-neighbor sampling (ideal for integer scaling).
    #[default]
    Nearest = 0,
    /// Pixel-art anti-aliased sharp bilinear sampling (crisp at non-integer scales).
    SharpBilinear = 1,
}

/// Per-frame virtual-canvas presentation descriptor attached to [`Frame2dDraw`] when
/// `PixelSnapMode::VirtualCanvas` is active.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VirtualCanvasTarget {
    pub width: u32,
    pub height: u32,
    /// Destination viewport rectangle `[x, y, width, height]` on the physical backbuffer.
    pub dst_rect: [i32; 4],
    pub filter: UpscaleFilter,
    pub border_color: [f32; 4],
    pub pipeline: PipelineId,
    pub sampler: BindlessSamplerIndex,
}

/// Per-frame 2D draw packets cleared at `RenderSet::Clear` and replayed by [`record_2d_pass`],
/// [`record_2d_lit_pass`], and [`record_2d_unlit_pass`].
#[derive(Debug, Default)]
pub struct Frame2dDraw {
    packets: Vec<Sprite2dDrawPacket>,
    unlit_packets: Vec<Sprite2dDrawPacket>,
    pub clear_color: [f32; 4],
    pub virtual_canvas: Option<VirtualCanvasTarget>,
    pub lighting_2d: Option<FrameLight2dData>,
    pub gi_2d: Option<FrameGi2dData>,
    pub optics_2d: Option<FrameOptics2dData>,
}

impl Frame2dDraw {
    #[must_use]
    pub fn new() -> Self {
        Self {
            packets: Vec::new(),
            unlit_packets: Vec::new(),
            clear_color: [0.06, 0.08, 0.14, 1.0],
            virtual_canvas: None,
            lighting_2d: None,
            gi_2d: None,
            optics_2d: None,
        }
    }

    pub fn push(&mut self, packet: Draw2dPacket) {
        if packet.draw.instance_count() > 0 && packet.draw.vertex_count() > 0 {
            self.packets.push(packet);
        }
    }

    /// Appends an unlit/emissive draw packet (e.g. additive VFX particles or unlit SVGs) that
    /// renders **after** `composite_2d` when 2D lighting is enabled, or interleaves into the main
    /// `"sprite_2d"` pass when lighting is disabled.
    pub fn push_unlit(&mut self, packet: Draw2dPacket) {
        if packet.draw.instance_count() > 0 && packet.draw.vertex_count() > 0 {
            self.unlit_packets.push(packet);
        }
    }

    /// Aggregates per-geometry packet, instance, and vertex profiling counters.
    #[must_use]
    pub fn stats(&self) -> Frame2dDrawStats {
        let mut s = Frame2dDrawStats::default();
        for p in self.packets.iter().chain(self.unlit_packets.iter()) {
            match p.kind {
                Draw2dKind::Sprite | Draw2dKind::Particle => s.sprite_packets += 1,
                Draw2dKind::Tilemap => s.tilemap_packets += 1,
                Draw2dKind::Svg => {
                    s.svg_packets += 1;
                    let inst = p.draw.instance_count();
                    s.svg_instances = s.svg_instances.saturating_add(inst);
                    s.svg_vertices = s
                        .svg_vertices
                        .saturating_add(u64::from(p.draw.vertex_count()) * u64::from(inst));
                }
            }
        }
        s
    }

    pub fn clear(&mut self) {
        self.packets.clear();
        self.unlit_packets.clear();
        self.virtual_canvas = None;
        self.lighting_2d = None;
        self.gi_2d = None;
        self.optics_2d = None;
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.packets.is_empty() && self.unlit_packets.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn is_unlit_empty(&self) -> bool {
        self.unlit_packets.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.packets.len() + self.unlit_packets.len()
    }

    #[inline]
    #[must_use]
    pub fn unlit_len(&self) -> usize {
        self.unlit_packets.len()
    }

    #[inline]
    #[must_use]
    pub fn packets(&self) -> &[Sprite2dDrawPacket] {
        &self.packets
    }

    #[inline]
    #[must_use]
    pub fn unlit_packets(&self) -> &[Sprite2dDrawPacket] {
        &self.unlit_packets
    }
}

fn is_srgb_format(format: TextureFormat) -> bool {
    matches!(
        format,
        TextureFormat::Rgba8UnormSrgb | TextureFormat::Bgra8UnormSrgb
    )
}

/// Visual styling parameters for shader-based smart selection highlighting of 2D sprites.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpriteHighlightStyle {
    /// RGBA sRGB color of the silhouette outline around active sprite pixels.
    pub outline_color: Color,
    /// RGBA sRGB tint overlaid strictly on active (non-transparent) sprite pixels.
    pub fill_color: Color,
    /// Screen-space thickness of the silhouette outline in pixels.
    pub outline_width_px: f32,
    /// Minimum effective alpha (`texel.a * shape_coverage * tint.a`) considered an active pixel.
    pub alpha_threshold: f32,
}

impl Default for SpriteHighlightStyle {
    fn default() -> Self {
        Self {
            outline_color: Color::rgba(56, 189, 248, 235),
            fill_color: Color::rgba(56, 189, 248, 52),
            outline_width_px: 2.0,
            alpha_threshold: 0.1,
        }
    }
}

/// Default initial highlight instance capacity per ring-buffered frame slot.
const DEFAULT_INITIAL_HIGHLIGHT_CAPACITY: usize = 16;

/// Ring-buffered 2D bindless mega-batching sprite renderer.
///
/// Owns one graphics pipeline per [`BlendMode2d`], nearest & linear clamp samplers,
/// a dedicated pixel-accurate highlight pipeline, and per-frame-in-flight [`RingStorageBuffer`]s.
pub struct Sprite2dRenderer {
    pipelines: [PipelineId; BlendMode2d::COUNT],
    pipelines_mrt: [PipelineId; BlendMode2d::COUNT],
    vs_module: ShaderModuleId,
    fs_module: ShaderModuleId,
    fs_mrt_module: ShaderModuleId,
    highlight_pipeline: PipelineId,
    highlight_vs_module: ShaderModuleId,
    highlight_fs_module: ShaderModuleId,
    upscale_pipeline: PipelineId,
    upscale_vs_module: ShaderModuleId,
    upscale_fs_module: ShaderModuleId,
    nearest_sampler: SamplerId,
    nearest_sampler_bindless: BindlessSamplerIndex,
    linear_sampler: SamplerId,
    linear_sampler_bindless: BindlessSamplerIndex,
    output_is_srgb: bool,
    ring: RingStorageBuffer,
    highlight_ring: RingStorageBuffer,
    staging_bytes: Vec<u8>,
}

impl Sprite2dRenderer {
    /// Creates all 4 blend-mode pipelines, the virtual-canvas upscale pipeline, nearest &
    /// linear samplers, and the ring storage buffer targeting `target_format`.
    pub fn new(engine: &mut GraphicsEngine, target_format: TextureFormat) -> RhiResult<Self> {
        let vs_module = engine.create_shader_asset(&builtin_shaders::sprite_2d_vs())?;
        let fs_module = engine.create_shader_asset(&builtin_shaders::sprite_2d_fs())?;
        let fs_mrt_module = engine.create_shader_asset(&builtin_shaders::sprite_2d_fs_mrt())?;

        let mut pipelines = [PipelineId::new(0, 0); BlendMode2d::COUNT];
        let mut pipelines_mrt = [PipelineId::new(0, 0); BlendMode2d::COUNT];
        for (i, blend) in BlendMode2d::ALL.iter().enumerate() {
            let mut desc = GraphicsPipelineDesc::new(vs_module);
            desc.label = Some(format!("sprite_2d_{blend:?}"));
            desc.fragment_shader = Some(fs_module);
            desc.topology = PrimitiveTopology::TriangleList;
            desc.cull_mode = CullMode::None;
            desc.front_face = FrontFace::CounterClockwise;
            desc.polygon_mode = PolygonMode::Fill;
            desc.depth_stencil = None;
            desc.color_targets = vec![ColorTargetState {
                format: target_format,
                blend: Some(blend.blend_state()),
            }];
            desc.push_constant_bytes = builtin_shaders::SPRITE_2D_PUSH_CONSTANT_BYTES;
            pipelines[i] = engine.create_graphics_pipeline(&desc)?;

            let mut mrt_desc = desc;
            mrt_desc.label = Some(format!("sprite_2d_mrt_{blend:?}"));
            mrt_desc.fragment_shader = Some(fs_mrt_module);
            mrt_desc.color_targets = vec![
                ColorTargetState {
                    format: target_format,
                    blend: Some(blend.blend_state()),
                },
                ColorTargetState::opaque(crate::LIGHT_LAYERS_2D_FORMAT),
            ];
            pipelines_mrt[i] = engine.create_graphics_pipeline(&mrt_desc)?;
        }

        let highlight_vs_module =
            engine.create_shader_asset(&builtin_shaders::sprite_2d_highlight_vs())?;
        let highlight_fs_module =
            engine.create_shader_asset(&builtin_shaders::sprite_2d_highlight_fs())?;
        let mut hl_desc = GraphicsPipelineDesc::new(highlight_vs_module);
        hl_desc.label = Some("sprite_2d_highlight".to_string());
        hl_desc.fragment_shader = Some(highlight_fs_module);
        hl_desc.topology = PrimitiveTopology::TriangleList;
        hl_desc.cull_mode = CullMode::None;
        hl_desc.front_face = FrontFace::CounterClockwise;
        hl_desc.polygon_mode = PolygonMode::Fill;
        hl_desc.depth_stencil = None;
        hl_desc.color_targets = vec![ColorTargetState {
            format: target_format,
            blend: Some(BlendMode2d::Alpha.blend_state()),
        }];
        hl_desc.push_constant_bytes = builtin_shaders::SPRITE_2D_HIGHLIGHT_PUSH_CONSTANT_BYTES;
        let highlight_pipeline = engine.create_graphics_pipeline(&hl_desc)?;

        let upscale_vs_module =
            engine.create_shader_asset(&builtin_shaders::pixel_upscale_2d_vs())?;
        let upscale_fs_module =
            engine.create_shader_asset(&builtin_shaders::pixel_upscale_2d_fs())?;
        let mut up_desc = GraphicsPipelineDesc::new(upscale_vs_module);
        up_desc.label = Some("pixel_upscale_2d".to_string());
        up_desc.fragment_shader = Some(upscale_fs_module);
        up_desc.topology = PrimitiveTopology::TriangleList;
        up_desc.cull_mode = CullMode::None;
        up_desc.front_face = FrontFace::CounterClockwise;
        up_desc.polygon_mode = PolygonMode::Fill;
        up_desc.depth_stencil = None;
        up_desc.color_targets = vec![ColorTargetState::opaque(target_format)];
        up_desc.push_constant_bytes = builtin_shaders::PIXEL_UPSCALE_2D_PUSH_CONSTANT_BYTES;
        let upscale_pipeline = engine.create_graphics_pipeline(&up_desc)?;

        let nearest_sampler =
            engine.create_sampler(&SamplerDesc::nearest_clamp().with_label("sprite_2d_nearest"))?;
        let nearest_sampler_bindless = engine.sampler_bindless_index(nearest_sampler)?;

        let linear_sampler =
            engine.create_sampler(&SamplerDesc::linear_clamp().with_label("sprite_2d_linear"))?;
        let linear_sampler_bindless = engine.sampler_bindless_index(linear_sampler)?;

        let initial_bytes =
            SPRITE_2D_HEADER_BYTES + DEFAULT_INITIAL_SPRITE_CAPACITY * GpuSpriteInstance::STRIDE;
        let ring = RingStorageBuffer::new(engine, initial_bytes, "sprite_2d_buf")?;

        let highlight_initial_bytes =
            SPRITE_2D_HEADER_BYTES + DEFAULT_INITIAL_HIGHLIGHT_CAPACITY * GpuSpriteInstance::STRIDE;
        let highlight_ring =
            RingStorageBuffer::new(engine, highlight_initial_bytes, "sprite_2d_highlight_buf")?;

        Ok(Self {
            pipelines,
            pipelines_mrt,
            vs_module,
            fs_module,
            fs_mrt_module,
            highlight_pipeline,
            highlight_vs_module,
            highlight_fs_module,
            upscale_pipeline,
            upscale_vs_module,
            upscale_fs_module,
            nearest_sampler,
            nearest_sampler_bindless,
            linear_sampler,
            linear_sampler_bindless,
            output_is_srgb: is_srgb_format(target_format),
            ring,
            highlight_ring,
            staging_bytes: Vec::with_capacity(initial_bytes),
        })
    }

    #[inline]
    #[must_use]
    pub const fn upscale_pipeline(&self) -> PipelineId {
        self.upscale_pipeline
    }

    #[inline]
    #[must_use]
    pub const fn sampler_for_upscale(&self, filter: UpscaleFilter) -> BindlessSamplerIndex {
        match filter {
            UpscaleFilter::Nearest => self.nearest_sampler_bindless,
            UpscaleFilter::SharpBilinear => self.linear_sampler_bindless,
        }
    }

    #[inline]
    #[must_use]
    pub const fn nearest_sampler_bindless(&self) -> BindlessSamplerIndex {
        self.nearest_sampler_bindless
    }

    #[inline]
    #[must_use]
    pub const fn linear_sampler_bindless(&self) -> BindlessSamplerIndex {
        self.linear_sampler_bindless
    }

    #[inline]
    #[must_use]
    pub const fn sampler_for_filter(&self, filter: SpriteFilter) -> BindlessSamplerIndex {
        match filter {
            SpriteFilter::Nearest => self.nearest_sampler_bindless,
            SpriteFilter::Linear => self.linear_sampler_bindless,
        }
    }

    /// Uploads `view_proj` and `instances` into the next ring slot and emits one
    /// [`Sprite2dDrawPacket`] per non-empty batch into `out`.
    pub fn upload_and_emit(
        &mut self,
        engine: &mut GraphicsEngine,
        view_proj: Mat4,
        instances: &[GpuSpriteInstance],
        batches: &[Sprite2dBatch],
        out: &mut Frame2dDraw,
    ) -> RhiResult<()> {
        self.upload_and_emit_split(engine, view_proj, instances, batches, &[], out)
    }

    /// Uploads `view_proj` and `instances` once into the next ring slot and emits
    /// `lit_batches` into `out.packets` and `unlit_batches` into `out.unlit_packets`.
    pub fn upload_and_emit_split(
        &mut self,
        engine: &mut GraphicsEngine,
        view_proj: Mat4,
        instances: &[GpuSpriteInstance],
        lit_batches: &[Sprite2dBatch],
        unlit_batches: &[Sprite2dBatch],
        out: &mut Frame2dDraw,
    ) -> RhiResult<()> {
        self.upload_and_emit_split_with_mrt(
            engine,
            view_proj,
            instances,
            lit_batches,
            unlit_batches,
            false,
            out,
        )
    }

    /// Uploads `view_proj` and `instances` once into the next ring slot and emits
    /// `lit_batches` into `out.packets` (using the MRT light-layers pipeline when `use_mrt`
    /// is `true`) and `unlit_batches` into `out.unlit_packets` (always single-RT).
    #[allow(clippy::too_many_arguments)]
    pub fn upload_and_emit_split_with_mrt(
        &mut self,
        engine: &mut GraphicsEngine,
        view_proj: Mat4,
        instances: &[GpuSpriteInstance],
        lit_batches: &[Sprite2dBatch],
        unlit_batches: &[Sprite2dBatch],
        use_mrt: bool,
        out: &mut Frame2dDraw,
    ) -> RhiResult<()> {
        if instances.is_empty() || (lit_batches.is_empty() && unlit_batches.is_empty()) {
            return Ok(());
        }

        let total_bytes = SPRITE_2D_HEADER_BYTES + instances.len() * GpuSpriteInstance::STRIDE;
        self.staging_bytes.clear();
        self.staging_bytes.reserve(total_bytes);

        for col in view_proj.to_cols_array_2d() {
            for v in col {
                self.staging_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        debug_assert_eq!(self.staging_bytes.len(), SPRITE_2D_HEADER_BYTES);

        for inst in instances {
            inst.write_le_bytes(&mut self.staging_bytes);
        }

        let buf_bindless = self.ring.write_next(engine, &self.staging_bytes)?;
        let pc_flags = if self.output_is_srgb {
            PC_FLAG_OUTPUT_LINEAR
        } else {
            0
        };

        let header_byte_offset: u32 = 0;
        let instance_base_byte_offset: u32 = SPRITE_2D_HEADER_BYTES as u32;

        let build_packet = |batch: &Sprite2dBatch, pipeline_table: &[PipelineId; BlendMode2d::COUNT]| {
            let mut batch_pc_flags = pc_flags;
            if matches!(batch.blend, BlendMode2d::Premultiplied | BlendMode2d::Multiply) {
                batch_pc_flags |= PC_FLAG_PREMULTIPLY_COVERAGE;
            }
            let mut pc = [0u8; 32];
            pc[0..4].copy_from_slice(&buf_bindless.raw().to_le_bytes());
            pc[4..8].copy_from_slice(&header_byte_offset.to_le_bytes());
            pc[8..12].copy_from_slice(&instance_base_byte_offset.to_le_bytes());
            pc[12..16].copy_from_slice(&batch.first_instance.to_le_bytes());
            pc[16..20].copy_from_slice(&batch_pc_flags.to_le_bytes());

            Draw2dPacket {
                kind: Draw2dKind::Sprite,
                sort_key: batch.sort_key,
                pipeline: pipeline_table[batch.blend.as_index()],
                resources: Draw2dResources::Sprite {
                    instance_buf: buf_bindless,
                },
                push_constants: PushConstantBytes::new(&pc),
                viewport_pc_offset: Some(24),
                scissor: batch.scissor,
                draw: Draw2dCommand::VertexPulled {
                    vertex_count: 6,
                    first_vertex: 0,
                    instance_count: batch.instance_count,
                },
            }
        };

        let lit_pipelines = if use_mrt {
            &self.pipelines_mrt
        } else {
            &self.pipelines
        };
        for batch in lit_batches {
            if batch.instance_count > 0 {
                out.push(build_packet(batch, lit_pipelines));
            }
        }
        for batch in unlit_batches {
            if batch.instance_count > 0 {
                out.push_unlit(build_packet(batch, &self.pipelines));
            }
        }

        Ok(())
    }

    /// Uploads `view_proj` and `instances` into the dedicated highlight ring buffer and emits
    /// a post-composite unlit draw packet using the custom pixel-accurate silhouette + tint
    /// highlight shader (`shaders/sprite_2d_highlight.slang`).
    ///
    /// No-op when `instances` is empty.
    pub fn upload_and_emit_highlights(
        &mut self,
        engine: &mut GraphicsEngine,
        view_proj: Mat4,
        instances: &[GpuSpriteInstance],
        style: SpriteHighlightStyle,
        out: &mut Frame2dDraw,
    ) -> RhiResult<()> {
        if instances.is_empty() {
            return Ok(());
        }

        let total_bytes = SPRITE_2D_HEADER_BYTES + instances.len() * GpuSpriteInstance::STRIDE;
        self.staging_bytes.clear();
        self.staging_bytes.reserve(total_bytes);

        for col in view_proj.to_cols_array_2d() {
            for v in col {
                self.staging_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        debug_assert_eq!(self.staging_bytes.len(), SPRITE_2D_HEADER_BYTES);

        for inst in instances {
            inst.write_le_bytes(&mut self.staging_bytes);
        }

        let buf_bindless = self.highlight_ring.write_next(engine, &self.staging_bytes)?;
        let pc_flags = if self.output_is_srgb {
            PC_FLAG_OUTPUT_LINEAR
        } else {
            0
        };
        let header_byte_offset: u32 = 0;
        let instance_base_byte_offset: u32 = SPRITE_2D_HEADER_BYTES as u32;
        let base_instance: u32 = 0;

        let mut pc = [0u8; 48];
        pc[0..4].copy_from_slice(&buf_bindless.raw().to_le_bytes());
        pc[4..8].copy_from_slice(&header_byte_offset.to_le_bytes());
        pc[8..12].copy_from_slice(&instance_base_byte_offset.to_le_bytes());
        pc[12..16].copy_from_slice(&base_instance.to_le_bytes());
        pc[16..20].copy_from_slice(&pc_flags.to_le_bytes());
        pc[20..24].copy_from_slice(&style.outline_width_px.max(0.5).to_le_bytes());
        // Offsets 24..32 are stamped with (viewport_width, viewport_height) by record_2d_packets_pass.
        pc[32..36].copy_from_slice(&style.outline_color.pack_rgba8().to_le_bytes());
        pc[36..40].copy_from_slice(&style.fill_color.pack_rgba8().to_le_bytes());
        pc[40..44].copy_from_slice(&style.alpha_threshold.clamp(0.001, 1.0).to_le_bytes());

        out.push_unlit(Draw2dPacket {
            kind: Draw2dKind::Sprite,
            sort_key: u64::MAX,
            pipeline: self.highlight_pipeline,
            resources: Draw2dResources::Sprite {
                instance_buf: buf_bindless,
            },
            push_constants: PushConstantBytes::new(&pc),
            viewport_pc_offset: Some(24),
            scissor: None,
            draw: Draw2dCommand::VertexPulled {
                vertex_count: 6,
                first_vertex: 0,
                instance_count: instances.len() as u32,
            },
        });

        Ok(())
    }

    /// Retires all GPU resources owned by this renderer.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        self.ring.retire(engine)?;
        self.highlight_ring.retire(engine)?;
        engine.retire_sampler(self.nearest_sampler)?;
        engine.retire_sampler(self.linear_sampler)?;
        for pipeline in self.pipelines {
            engine.retire_graphics_pipeline(pipeline)?;
        }
        for pipeline in self.pipelines_mrt {
            engine.retire_graphics_pipeline(pipeline)?;
        }
        engine.retire_graphics_pipeline(self.highlight_pipeline)?;
        engine.retire_graphics_pipeline(self.upscale_pipeline)?;
        engine.retire_shader_module(self.vs_module)?;
        engine.retire_shader_module(self.fs_module)?;
        engine.retire_shader_module(self.fs_mrt_module)?;
        engine.retire_shader_module(self.highlight_vs_module)?;
        engine.retire_shader_module(self.highlight_fs_module)?;
        engine.retire_shader_module(self.upscale_vs_module)?;
        engine.retire_shader_module(self.upscale_fs_module)?;
        Ok(())
    }
}

fn record_2d_packets_pass(
    graph: &mut RenderGraph,
    pass_name: &'static str,
    target: GraphTexture,
    light_layers_target: Option<GraphTexture>,
    dimensions: (u32, u32),
    mut packets: Vec<Sprite2dDrawPacket>,
    load_op: LoadOp<[f32; 4]>,
) {
    if packets.is_empty() && matches!(load_op, LoadOp::Load) {
        return;
    }

    let width = dimensions.0.max(1);
    let height = dimensions.1.max(1);
    packets.sort_by_key(|p| p.sort_key);
    let pass_weight = (packets.len() as u32).saturating_mul(4).max(15);

    graph.add_render_pass(pass_name, |pass| {
        pass.weight(pass_weight);
        pass.write_color(target, load_op, StoreOp::Store);
        if let Some(layers_tex) = light_layers_target {
            // Clear background pixels to layer 0 (`1u32`) so empty canvas matches the
            // default lit fast path; sprites with `light_layers = 0` overwrite with `0u32`.
            pass.write_color(layers_tex, LoadOp::Clear([1.0, 0.0, 0.0, 0.0]), StoreOp::Store);
        }
        move |encoder, _resources| {
            let full_vp = Viewport::new(0.0, 0.0, width as f32, height as f32);
            let full_sc = ScissorRect::new(0, 0, width, height);
            encoder.set_viewport(full_vp);

            if packets.is_empty() {
                encoder.set_scissor(full_sc);
                return;
            }

            let mut current_pipeline: Option<PipelineId> = None;
            let mut current_scissor: Option<ScissorRect> = None;

            for packet in &packets {
                if current_pipeline != Some(packet.pipeline) {
                    encoder.set_pipeline(packet.pipeline);
                    current_pipeline = Some(packet.pipeline);
                }

                let desired_scissor = packet.scissor.unwrap_or(full_sc);
                let x = desired_scissor.x.clamp(0, width as i32);
                let y = desired_scissor.y.clamp(0, height as i32);
                let max_w = width.saturating_sub(x as u32);
                let max_h = height.saturating_sub(y as u32);
                let clamped = ScissorRect::new(
                    x,
                    y,
                    desired_scissor.width.min(max_w),
                    desired_scissor.height.min(max_h),
                );
                if clamped.width == 0 || clamped.height == 0 {
                    continue;
                }
                if current_scissor != Some(clamped) {
                    encoder.set_scissor(clamped);
                    current_scissor = Some(clamped);
                }

                let mut pc_buf = [0u8; MAX_PUSH_CONSTANT_BYTES];
                let pc_len = packet.push_constants.len();
                pc_buf[..pc_len].copy_from_slice(packet.push_constants.as_slice());
                if let Some(vp_off) = packet.viewport_pc_offset {
                    let off = vp_off as usize;
                    if off + 8 <= pc_len {
                        pc_buf[off..off + 4].copy_from_slice(&(width as f32).to_le_bytes());
                        pc_buf[off + 4..off + 8].copy_from_slice(&(height as f32).to_le_bytes());
                    }
                }
                encoder.set_push_constants(&pc_buf[..pc_len]);
                match packet.draw {
                    Draw2dCommand::VertexPulled {
                        vertex_count,
                        first_vertex,
                        instance_count,
                    } => {
                        encoder.draw(vertex_count, instance_count, first_vertex, 0);
                    }
                }
            }
        }
    });
}

/// Appends a 2D sprite render pass onto `target` at `dimensions`, drawing both lit and
/// unlit packets sorted together (used when 2D lighting is disabled).
///
/// - When `load_op` is `LoadOp::Load` and `frame_2d.is_empty()`, this is a no-op.
/// - When `load_op` is `LoadOp::Clear(_)`, the pass still executes so the target is cleared.
pub fn record_2d_pass(
    graph: &mut RenderGraph,
    target: GraphTexture,
    dimensions: (u32, u32),
    frame_2d: &Frame2dDraw,
    load_op: LoadOp<[f32; 4]>,
) {
    if frame_2d.is_empty() && matches!(load_op, LoadOp::Load) {
        return;
    }

    let mut packets = Vec::with_capacity(frame_2d.packets.len() + frame_2d.unlit_packets.len());
    packets.extend_from_slice(&frame_2d.packets);
    packets.extend_from_slice(&frame_2d.unlit_packets);
    record_2d_packets_pass(graph, "sprite_2d", target, None, dimensions, packets, load_op);
}

/// Appends the lit-only 2D albedo pass onto `target` (used before `light_2d` + `composite_2d`
/// when 2D lighting is enabled without per-pixel light layers).
pub fn record_2d_lit_pass(
    graph: &mut RenderGraph,
    target: GraphTexture,
    dimensions: (u32, u32),
    frame_2d: &Frame2dDraw,
    load_op: LoadOp<[f32; 4]>,
) {
    record_2d_packets_pass(
        graph,
        "sprite_2d",
        target,
        None,
        dimensions,
        frame_2d.packets.clone(),
        load_op,
    );
}

/// Appends the MRT 2D albedo + 32-bit light-layers pass onto `(target, light_layers_target)`
/// (used when 2D lighting is enabled with non-default light layers).
pub fn record_2d_lit_pass_mrt(
    graph: &mut RenderGraph,
    target: GraphTexture,
    light_layers_target: GraphTexture,
    dimensions: (u32, u32),
    frame_2d: &Frame2dDraw,
    load_op: LoadOp<[f32; 4]>,
) {
    record_2d_packets_pass(
        graph,
        "sprite_2d_mrt",
        target,
        Some(light_layers_target),
        dimensions,
        frame_2d.packets.clone(),
        load_op,
    );
}

/// Appends the post-composite unlit/emissive 2D VFX pass onto `target` using `LoadOp::Load`
/// (no-op when `frame_2d.is_unlit_empty()`).
pub fn record_2d_unlit_pass(
    graph: &mut RenderGraph,
    target: GraphTexture,
    dimensions: (u32, u32),
    frame_2d: &Frame2dDraw,
) {
    if frame_2d.unlit_packets.is_empty() {
        return;
    }
    record_2d_packets_pass(
        graph,
        "sprite_2d_unlit",
        target,
        None,
        dimensions,
        frame_2d.unlit_packets.clone(),
        LoadOp::Load,
    );
}

/// Appends a fullscreen upscale pass that presents a low-resolution `src_virtual`
/// [`GraphTexture`] onto `dst_target` inside `vc.dst_rect` (clearing letterbox bars with
/// `vc.border_color`).
pub fn record_pixel_upscale_pass(
    graph: &mut RenderGraph,
    src_virtual: GraphTexture,
    dst_target: GraphTexture,
    dst_dimensions: (u32, u32),
    vc: VirtualCanvasTarget,
) {
    let dst_w = dst_dimensions.0.max(1);
    let dst_h = dst_dimensions.1.max(1);

    graph.add_render_pass("pixel_upscale_2d", |pass| {
        pass.weight(15);
        pass.read_texture(src_virtual);
        pass.write_color(dst_target, LoadOp::Clear(vc.border_color), StoreOp::Store);
        move |encoder, resources| {
            let src_idx = resources
                .texture_sampled_index(src_virtual)
                .unwrap_or(BindlessTextureIndex::INVALID);
            let rx = vc.dst_rect[0];
            let ry = vc.dst_rect[1];
            let rw = vc.dst_rect[2].max(1) as u32;
            let rh = vc.dst_rect[3].max(1) as u32;

            encoder.set_viewport(Viewport::new(rx as f32, ry as f32, rw as f32, rh as f32));

            let sc_x = rx.clamp(0, dst_w as i32);
            let sc_y = ry.clamp(0, dst_h as i32);
            let sc_w = rw.min(dst_w.saturating_sub(sc_x as u32));
            let sc_h = rh.min(dst_h.saturating_sub(sc_y as u32));
            if sc_w == 0 || sc_h == 0 {
                return;
            }
            encoder.set_scissor(ScissorRect::new(sc_x, sc_y, sc_w, sc_h));
            encoder.set_pipeline(vc.pipeline);

            let mut pc = [0u8; 32];
            pc[0..4].copy_from_slice(&src_idx.raw().to_le_bytes());
            pc[4..8].copy_from_slice(&vc.sampler.raw().to_le_bytes());
            pc[8..12].copy_from_slice(&(vc.width.max(1) as f32).to_le_bytes());
            pc[12..16].copy_from_slice(&(vc.height.max(1) as f32).to_le_bytes());
            pc[16..20].copy_from_slice(&(rw as f32).to_le_bytes());
            pc[20..24].copy_from_slice(&(rh as f32).to_le_bytes());
            pc[24..28].copy_from_slice(&(vc.filter as u32).to_le_bytes());
            encoder.set_push_constants(&pc);
            encoder.draw(3, 1, 0, 0);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GraphicsConfig;

    #[test]
    fn gpu_sprite_instance_is_80_bytes_and_serializes_correctly() {
        assert_eq!(std::mem::size_of::<GpuSpriteInstance>(), 80);
        assert_eq!(GpuSpriteInstance::STRIDE, 80);

        let inst = GpuSpriteInstance::from_world_matrix(
            Mat4::from_translation(glam::Vec3::new(10.0, 20.0, 0.5)),
            Vec2::new(4.0, 6.0),
            Vec2::new(0.5, 0.0),
            [0.0, 0.0],
            [1.0, 1.0],
            Color::RED,
            SPRITE_FLAG_FLIP_X,
            None,
            BindlessSamplerIndex::new(3),
        );
        // Anchor (0.5, 0.0) with size (4, 6) at (10, 20) -> origin at (8, 20).
        assert_eq!(inst.origin_z, [8.0, 20.0, 0.5, 0.0]);
        assert_eq!(inst.basis_xy, [4.0, 0.0, 0.0, 6.0]);
        assert_eq!(inst.flags, SPRITE_FLAG_FLIP_X | SPRITE_FLAG_SOLID);
        assert_eq!(inst.sampler_idx, 3);
        assert_eq!(inst.light_layers, 1);

        let mut bytes = Vec::new();
        inst.write_le_bytes(&mut bytes);
        assert_eq!(bytes.len(), 80);
    }

    #[test]
    fn gpu_sprite_instance_shape_packing_preserves_flags_and_layout() {
        assert_eq!(std::mem::size_of::<GpuSpriteInstance>(), 80);

        let all_kinds = [
            SpriteShapeKind::Rect,
            SpriteShapeKind::Circle,
            SpriteShapeKind::Ellipse,
            SpriteShapeKind::RoundedRect,
            SpriteShapeKind::Ring,
            SpriteShapeKind::Capsule,
            SpriteShapeKind::Triangle,
            SpriteShapeKind::RegularPolygon,
            SpriteShapeKind::Star,
        ];
        for kind in all_kinds {
            assert_eq!(SpriteShapeKind::from_flags(kind.to_flags()), kind);
        }
        // Unknown 4-bit discriminator falls back safely to Rect.
        assert_eq!(
            SpriteShapeKind::from_flags(0xF << SPRITE_FLAG_SHAPE_SHIFT),
            SpriteShapeKind::Rect
        );

        let base = GpuSpriteInstance::from_world_matrix(
            Mat4::IDENTITY,
            Vec2::new(2.0, 2.0),
            Vec2::splat(0.5),
            [0.0, 0.0],
            [1.0, 1.0],
            Color::CYAN,
            SPRITE_FLAG_FLIP_X,
            None,
            BindlessSamplerIndex::new(1),
        );
        assert_eq!(base.shape_kind(), SpriteShapeKind::Rect);
        assert!(!base.shape_hard_edges());

        let hex = base.with_regular_polygon(6, std::f32::consts::FRAC_PI_6, 0.25, true);
        assert_eq!(hex.shape_kind(), SpriteShapeKind::RegularPolygon);
        assert!(hex.shape_hard_edges());
        assert_ne!(hex.flags & SPRITE_FLAG_FLIP_X, 0);
        assert_ne!(hex.flags & SPRITE_FLAG_SOLID, 0);
        assert!((hex.shape_param0() - std::f32::consts::FRAC_PI_6).abs() < 1e-6);
        assert_eq!(hex.shape_param1() & 0xFF, 6);
        let unpacked_corner = ((hex.shape_param1() >> 16) as f32) / 65535.0;
        assert!((unpacked_corner - 0.25).abs() < 1e-4);

        let mut bytes = Vec::new();
        hex.write_le_bytes(&mut bytes);
        assert_eq!(bytes.len(), 80);
        assert_eq!(
            f32::from_le_bytes(bytes[28..32].try_into().unwrap()),
            hex.shape_param0()
        );
        assert_eq!(
            u32::from_le_bytes(bytes[60..64].try_into().unwrap()),
            hex.shape_param1()
        );

        // Clamping: sides < 3 clamps to 3, apex_offset clamps to [-0.5, 0.5], star inner_ratio clamps to [0.05, 0.99].
        let tri_clamped = base.with_triangle(2.0, false);
        assert_eq!(tri_clamped.shape_kind(), SpriteShapeKind::Triangle);
        assert_eq!(tri_clamped.shape_param0(), 0.5);
        assert!(!tri_clamped.shape_hard_edges());

        let poly_clamped = base.with_regular_polygon(1, 0.0, 0.0, false);
        assert_eq!(poly_clamped.shape_param1() & 0xFF, 3);

        let star = base.with_star(5, 0.45, 0.0, false);
        assert_eq!(star.shape_kind(), SpriteShapeKind::Star);
        assert_eq!(star.shape_param1() & 0xFF, 5);
    }

    #[test]
    fn sprite_2d_renderer_sets_premultiply_coverage_flag_and_encodes_all_shapes() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "sprite_2d_shapes_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let mut renderer = Sprite2dRenderer::new(&mut engine, TextureFormat::Rgba8Unorm).unwrap();
        let sampler = renderer.nearest_sampler_bindless();
        let make = |x: f32| {
            GpuSpriteInstance::from_world_matrix(
                Mat4::from_translation(glam::Vec3::new(x, 0.0, 0.0)),
                Vec2::new(1.5, 1.0),
                Vec2::splat(0.5),
                [0.0, 0.0],
                [1.0, 1.0],
                Color::WHITE,
                0,
                None,
                sampler,
            )
        };

        let instances = vec![
            make(0.0),
            make(2.0).with_circle(false),
            make(4.0).with_ellipse(false),
            make(6.0).with_rounded_rect(0.2, false),
            make(8.0).with_ring(0.15, false),
            make(10.0).with_capsule(false),
            make(12.0).with_triangle(0.0, false),
            make(14.0).with_regular_polygon(6, 0.0, 0.1, true),
            make(16.0).with_star(5, 0.45, 0.0, false),
        ];

        let batches = vec![
            Sprite2dBatch {
                blend: BlendMode2d::Alpha,
                scissor: None,
                first_instance: 0,
                instance_count: 5,
                sort_key: 0,
            },
            Sprite2dBatch {
                blend: BlendMode2d::Premultiplied,
                scissor: None,
                first_instance: 5,
                instance_count: 2,
                sort_key: 1,
            },
            Sprite2dBatch {
                blend: BlendMode2d::Multiply,
                scissor: None,
                first_instance: 7,
                instance_count: 2,
                sort_key: 2,
            },
        ];

        let mut frame_2d = Frame2dDraw::new();
        renderer
            .upload_and_emit(&mut engine, Mat4::IDENTITY, &instances, &batches, &mut frame_2d)
            .unwrap();
        assert_eq!(frame_2d.packets().len(), 3);

        let pc_flags = |idx: usize| {
            u32::from_le_bytes(
                frame_2d.packets()[idx].push_constants.as_slice()[16..20]
                    .try_into()
                    .unwrap(),
            )
        };
        assert_eq!(pc_flags(0) & PC_FLAG_PREMULTIPLY_COVERAGE, 0);
        assert_ne!(pc_flags(1) & PC_FLAG_PREMULTIPLY_COVERAGE, 0);
        assert_ne!(pc_flags(2) & PC_FLAG_PREMULTIPLY_COVERAGE, 0);

        let mut graph = RenderGraph::new();
        let target = graph.create_color_target("target", 64, 64, TextureFormat::Rgba8Unorm);
        record_2d_pass(
            &mut graph,
            target,
            (64, 64),
            &frame_2d,
            LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
        );
        let compiled = graph.compile();
        let (_cmd, transient) = compiled.encode(&mut engine.device).unwrap();
        transient.release(&mut engine.device).unwrap();

        renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn sprite_2d_renderer_boots_uploads_and_records_pass_on_headless_gpu() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "sprite_2d_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let mut renderer = Sprite2dRenderer::new(&mut engine, TextureFormat::Rgba8Unorm).unwrap();
        let sampler = renderer.nearest_sampler_bindless();
        let instances = vec![
            GpuSpriteInstance::from_world_matrix(
                Mat4::IDENTITY,
                Vec2::new(2.0, 2.0),
                Vec2::splat(0.5),
                [0.0, 0.0],
                [1.0, 1.0],
                Color::CYAN,
                0,
                None,
                sampler,
            ),
            GpuSpriteInstance::from_world_matrix(
                Mat4::from_translation(glam::Vec3::new(3.0, 0.0, 0.0)),
                Vec2::new(1.0, 1.0),
                Vec2::splat(0.5),
                [0.0, 0.0],
                [1.0, 1.0],
                Color::YELLOW,
                0,
                None,
                sampler,
            ),
        ];
        let batches = vec![Sprite2dBatch {
            blend: BlendMode2d::Alpha,
            scissor: None,
            first_instance: 0,
            instance_count: 2,
            sort_key: 0,
        }];

        let mut frame_2d = Frame2dDraw::new();
        renderer
            .upload_and_emit(&mut engine, Mat4::IDENTITY, &instances, &batches, &mut frame_2d)
            .unwrap();
        assert_eq!(frame_2d.len(), 1);

        let mut graph = RenderGraph::new();
        let target = graph.create_color_target("target", 64, 64, TextureFormat::Rgba8Unorm);
        record_2d_pass(
            &mut graph,
            target,
            (64, 64),
            &frame_2d,
            LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
        );
        let compiled = graph.compile();
        assert_eq!(compiled.pass_count(), 1);
        let (_cmd, transient) = compiled.encode(&mut engine.device).unwrap();
        transient.release(&mut engine.device).unwrap();

        renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn sprite_2d_split_lit_and_unlit_passes_encode_cleanly() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "sprite_2d_unlit_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let mut renderer = Sprite2dRenderer::new(&mut engine, TextureFormat::Rgba8Unorm).unwrap();
        let sampler = renderer.nearest_sampler_bindless();
        let instances = vec![
            GpuSpriteInstance::from_world_matrix(
                Mat4::IDENTITY,
                Vec2::ONE,
                Vec2::splat(0.5),
                [0.0, 0.0],
                [1.0, 1.0],
                Color::WHITE,
                0,
                None,
                sampler,
            ),
            GpuSpriteInstance::from_world_matrix(
                Mat4::from_translation(glam::Vec3::new(1.0, 0.0, 0.0)),
                Vec2::ONE,
                Vec2::splat(0.5),
                [0.0, 0.0],
                [1.0, 1.0],
                Color::ORANGE,
                0,
                None,
                sampler,
            ),
        ];
        let lit_batches = vec![Sprite2dBatch {
            blend: BlendMode2d::Alpha,
            scissor: None,
            first_instance: 0,
            instance_count: 1,
            sort_key: 10,
        }];
        let unlit_batches = vec![Sprite2dBatch {
            blend: BlendMode2d::Additive,
            scissor: None,
            first_instance: 1,
            instance_count: 1,
            sort_key: 20,
        }];

        let mut frame_2d = Frame2dDraw::new();
        renderer
            .upload_and_emit_split(
                &mut engine,
                Mat4::IDENTITY,
                &instances,
                &lit_batches,
                &unlit_batches,
                &mut frame_2d,
            )
            .unwrap();
        assert_eq!(frame_2d.packets().len(), 1);
        assert_eq!(frame_2d.unlit_packets().len(), 1);
        assert_eq!(frame_2d.len(), 2);

        let mut graph = RenderGraph::new();
        let target = graph.create_color_target("target", 64, 64, TextureFormat::Rgba8Unorm);
        record_2d_lit_pass(
            &mut graph,
            target,
            (64, 64),
            &frame_2d,
            LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
        );
        record_2d_unlit_pass(&mut graph, target, (64, 64), &frame_2d);
        let compiled = graph.compile();
        assert_eq!(compiled.pass_count(), 2);
        let (_cmd, transient) = compiled.encode(&mut engine.device).unwrap();
        transient.release(&mut engine.device).unwrap();

        renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn sprite_2d_highlight_shader_uploads_and_records_pass_on_headless_gpu() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "sprite_2d_highlight_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let mut renderer = Sprite2dRenderer::new(&mut engine, TextureFormat::Rgba8Unorm).unwrap();
        let sampler = renderer.nearest_sampler_bindless();
        let style = SpriteHighlightStyle::default();

        // Empty slice is a no-op.
        let mut frame_2d = Frame2dDraw::new();
        renderer
            .upload_and_emit_highlights(&mut engine, Mat4::IDENTITY, &[], style, &mut frame_2d)
            .unwrap();
        assert!(frame_2d.unlit_packets().is_empty());

        // Highlight an SDF circle sprite and verify unlit packet emission + graph encoding.
        let instance = GpuSpriteInstance::from_world_matrix(
            Mat4::IDENTITY,
            Vec2::new(1.5, 1.5),
            Vec2::splat(0.5),
            [0.0, 0.0],
            [1.0, 1.0],
            Color::WHITE,
            0,
            None,
            sampler,
        )
        .with_circle(false);

        renderer
            .upload_and_emit_highlights(
                &mut engine,
                Mat4::IDENTITY,
                &[instance],
                style,
                &mut frame_2d,
            )
            .unwrap();
        assert_eq!(frame_2d.unlit_packets().len(), 1);
        assert_eq!(frame_2d.unlit_packets()[0].sort_key, u64::MAX);
        assert_eq!(frame_2d.unlit_packets()[0].push_constants.len(), 48);

        let mut graph = RenderGraph::new();
        let target = graph.create_color_target("target", 64, 64, TextureFormat::Rgba8Unorm);
        record_2d_pass(
            &mut graph,
            target,
            (64, 64),
            &frame_2d,
            LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
        );
        let compiled = graph.compile();
        let (_cmd, transient) = compiled.encode(&mut engine.device).unwrap();
        transient.release(&mut engine.device).unwrap();

        renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }
}
