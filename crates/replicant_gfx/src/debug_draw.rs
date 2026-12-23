//! GPU thick-line renderer, per-frame [`FrameDebugDraw`] resource, and
//! [`record_debug_draw_pass`] render-graph hook for 3D and 2D debug drawing.
//!
//! Uses vertex pulling (`draw(6, segment_count, 0, 0)`) from the global bindless
//! `g_buffers[]` heap via [`RingStorageBuffer`], sharing one shader pair
//! (`shaders/debug_line.slang`) and one upload per frame for both 3D world lines
//! (drawn in the post-tonemap `debug_world` pass) and 2D screen-space lines
//! (emitted as [`OverlayPacket`]s into [`FrameOverlay`]).

use std::collections::HashMap;

use glam::{Mat4, Vec4};
use replicant_rhi::{
    BindlessStorageBufferIndex, ColorTargetState, CompareOp, CullMode, DepthStencilStateDesc,
    FrontFace, GraphicsPipelineDesc, LoadOp, PipelineId, PolygonMode, PrimitiveTopology, RhiResult,
    ScissorRect, ShaderModuleId, StoreOp, TextureFormat, Viewport,
};

use crate::GraphicsEngine;
use crate::color::Color;
use crate::graph::{GraphTexture, RenderGraph};
use crate::material::builtin_shaders;
use crate::overlay::{FrameOverlay, OverlayPacket};
use crate::ring_buffer::RingStorageBuffer;

/// Size in bytes of the per-frame header prepended before `DebugSegment`s in each ring slot.
pub const DEBUG_LINE_HEADER_BYTES: usize = 128;

/// Default alpha multiplier for the occluded half of [`DebugDepthMode::XRay`] draws.
pub const DEFAULT_XRAY_OCCLUDED_ALPHA: f32 = 0.25;

/// Default clip-space depth bias pulling 3D debug lines slightly toward the camera.
pub const DEFAULT_DEBUG_DEPTH_BIAS: f32 = 1e-4;

/// Push-constant flag: convert sRGB segment colors to linear for `*Srgb` render targets.
const PC_FLAG_OUTPUT_LINEAR: u32 = 1 << 0;

/// Push-constant flag: interpret `a.xy` / `b.xy` as physical pixels (2D overlay mode).
const PC_FLAG_SCREEN_SPACE: u32 = 1 << 1;

/// Near-plane clip epsilon for positive clip-space `w`.
pub const DEBUG_CLIP_W_EPS: f32 = 1e-5;

/// Depth-testing mode for 3D debug line buckets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DebugDepthMode {
    /// Depth-tested against scene depth (`LessOrEqual`, no depth writes).
    #[default]
    Test,
    /// Always visible on top of scene geometry (depth test disabled).
    OnTop,
    /// Solid where visible (`LessOrEqual`) plus faded where occluded (`Greater`).
    XRay,
}

/// 32-byte GPU-friendly line segment (vertex-pulled via `g_buffers[]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DebugSegment {
    pub a: [f32; 3],
    /// Packed RGBA8 sRGB color at endpoint `a` (`r | (g << 8) | (b << 16) | (a << 24)`).
    pub color_a: u32,
    pub b: [f32; 3],
    /// Packed RGBA8 sRGB color at endpoint `b`.
    pub color_b: u32,
}

impl DebugSegment {
    pub const STRIDE: usize = 32;

    #[inline]
    #[must_use]
    pub fn new(a: [f32; 3], b: [f32; 3], color: impl Into<Color>) -> Self {
        let packed = color.into().pack_rgba8();
        Self {
            a,
            color_a: packed,
            b,
            color_b: packed,
        }
    }

    #[inline]
    #[must_use]
    pub fn gradient(
        a: [f32; 3],
        color_a: impl Into<Color>,
        b: [f32; 3],
        color_b: impl Into<Color>,
    ) -> Self {
        Self {
            a,
            color_a: color_a.into().pack_rgba8(),
            b,
            color_b: color_b.into().pack_rgba8(),
        }
    }

    /// Serializes this segment into 32 little-endian bytes matching `shaders/debug_line.slang`.
    #[inline]
    pub fn write_le_bytes(&self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.a[0].to_le_bytes());
        dst.extend_from_slice(&self.a[1].to_le_bytes());
        dst.extend_from_slice(&self.a[2].to_le_bytes());
        dst.extend_from_slice(&self.color_a.to_le_bytes());
        dst.extend_from_slice(&self.b[0].to_le_bytes());
        dst.extend_from_slice(&self.b[1].to_le_bytes());
        dst.extend_from_slice(&self.b[2].to_le_bytes());
        dst.extend_from_slice(&self.color_b.to_le_bytes());
    }
}

/// A contiguous batch of 3D world-space [`DebugSegment`]s sharing depth mode and thickness.
#[derive(Debug, Clone, Copy)]
pub struct DebugWorldBatch<'a> {
    pub segments: &'a [DebugSegment],
    pub depth_mode: DebugDepthMode,
    /// Line thickness in physical pixels.
    pub thickness_px: f32,
}

/// A contiguous batch of 2D screen-space [`DebugSegment`]s (physical pixels) routed to [`FrameOverlay`].
#[derive(Debug, Clone, Copy)]
pub struct DebugScreenBatch<'a> {
    pub segments: &'a [DebugSegment],
    /// Line thickness in physical pixels.
    pub thickness_px: f32,
    pub sort_key: u32,
}

/// Depth-compatible graphics pipelines cached for a specific scene depth [`TextureFormat`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DebugDepthPipelines {
    pub format: TextureFormat,
    pub depth_test: PipelineId,
    pub depth_occluded: PipelineId,
    pub on_top_with_depth: PipelineId,
}

/// Resolved pipeline handles carried by [`FrameDebugDraw`] for the current frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DebugPipelineSet {
    pub no_depth: PipelineId,
    pub depth: Option<DebugDepthPipelines>,
}

/// Single instanced draw command inside [`FrameDebugDraw`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DebugDrawCmd {
    pub depth_mode: DebugDepthMode,
    pub base_segment: u32,
    pub segment_count: u32,
    /// Line thickness in physical pixels.
    pub thickness_px: f32,
}

/// Per-frame render-side resource populated during `RenderSet::Upload` and consumed
/// by [`record_debug_draw_pass`] in `RenderSet::Submit`.
///
/// Always registered (empty) by `RenderCorePlugin` / `EngineRuntime` so submitters
/// can unconditionally accept `Res<FrameDebugDraw>` with zero cost when unused.
#[derive(Debug, Clone)]
pub struct FrameDebugDraw {
    pub buffer_index: BindlessStorageBufferIndex,
    pub pipelines: Option<DebugPipelineSet>,
    pub output_is_srgb: bool,
    pub xray_occluded_alpha: f32,
    draws: Vec<DebugDrawCmd>,
}

impl Default for FrameDebugDraw {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameDebugDraw {
    #[must_use]
    pub fn new() -> Self {
        Self {
            buffer_index: BindlessStorageBufferIndex::INVALID,
            pipelines: None,
            output_is_srgb: false,
            xray_occluded_alpha: DEFAULT_XRAY_OCCLUDED_ALPHA,
            draws: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.draws.clear();
        self.buffer_index = BindlessStorageBufferIndex::INVALID;
        self.pipelines = None;
    }

    pub fn push(&mut self, cmd: DebugDrawCmd) {
        if cmd.segment_count > 0 {
            self.draws.push(cmd);
        }
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.draws.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.draws.len()
    }

    #[inline]
    #[must_use]
    pub fn draws(&self) -> &[DebugDrawCmd] {
        &self.draws
    }

    /// Returns `true` if any queued draw requests depth testing (`Test` or `XRay`).
    #[inline]
    #[must_use]
    pub fn has_depth_tested_draws(&self) -> bool {
        self.draws
            .iter()
            .any(|d| matches!(d.depth_mode, DebugDepthMode::Test | DebugDepthMode::XRay))
    }
}

fn is_srgb_format(format: TextureFormat) -> bool {
    matches!(
        format,
        TextureFormat::Rgba8UnormSrgb | TextureFormat::Bgra8UnormSrgb
    )
}

fn encode_push_constants(
    buf: BindlessStorageBufferIndex,
    base_segment: u32,
    thickness_px: f32,
    alpha_scale: f32,
    flags: u32,
) -> [u8; 32] {
    let mut pc = [0u8; 32];
    pc[0..4].copy_from_slice(&buf.raw().to_le_bytes());
    pc[4..8].copy_from_slice(&base_segment.to_le_bytes());
    pc[8..12].copy_from_slice(&thickness_px.to_le_bytes());
    pc[12..16].copy_from_slice(&alpha_scale.to_le_bytes());
    pc[16..20].copy_from_slice(&flags.to_le_bytes());
    pc
}

fn write_header_le(
    dst: &mut Vec<u8>,
    view_proj: Mat4,
    viewport_dimensions: (u32, u32),
    depth_bias: f32,
) {
    let w = viewport_dimensions.0.max(1) as f32;
    let h = viewport_dimensions.1.max(1) as f32;
    for col in view_proj.to_cols_array_2d() {
        for v in col {
            dst.extend_from_slice(&v.to_le_bytes());
        }
    }
    // Offset 64..80: viewport_px, inv_viewport
    dst.extend_from_slice(&w.to_le_bytes());
    dst.extend_from_slice(&h.to_le_bytes());
    dst.extend_from_slice(&(1.0f32 / w).to_le_bytes());
    dst.extend_from_slice(&(1.0f32 / h).to_le_bytes());
    // Offset 80..96: depth_bias + 12 bytes padding
    dst.extend_from_slice(&depth_bias.to_le_bytes());
    dst.extend_from_slice(&[0u8; 12]);
    // Offset 96..128: reserved padding
    dst.extend_from_slice(&[0u8; 32]);
    debug_assert_eq!(dst.len(), DEBUG_LINE_HEADER_BYTES);
}

/// Rust mirror of `shaders/debug_line.slang`'s homogeneous clip-space near-plane
/// clipper (`clip.z >= 0.0` and `clip.w >= DEBUG_CLIP_W_EPS`).
///
/// Returns `None` if the segment lies completely outside the near half-space.
#[must_use]
pub fn clip_segment_near_plane(mut clip_a: Vec4, mut clip_b: Vec4) -> Option<(Vec4, Vec4)> {
    fn clip_plane(a: &mut Vec4, b: &mut Vec4, da: f32, db: f32) -> bool {
        if da < 0.0 && db < 0.0 {
            return false;
        }
        if da < 0.0 {
            let t = da / (da - db);
            *a = a.lerp(*b, t);
        } else if db < 0.0 {
            let t = da / (da - db);
            *b = a.lerp(*b, t);
        }
        true
    }

    let (za, zb) = (clip_a.z, clip_b.z);
    if !clip_plane(&mut clip_a, &mut clip_b, za, zb) {
        return None;
    }
    let (wa, wb) = (clip_a.w - DEBUG_CLIP_W_EPS, clip_b.w - DEBUG_CLIP_W_EPS);
    if !clip_plane(&mut clip_a, &mut clip_b, wa, wb) {
        return None;
    }
    Some((clip_a, clip_b))
}

/// Owns thick-line graphics pipelines (no-depth + lazily cached per-depth-format sets)
/// and the per-frame-in-flight [`RingStorageBuffer`].
pub struct DebugLineRenderer {
    target_format: TextureFormat,
    output_is_srgb: bool,
    vs_module: ShaderModuleId,
    fs_module: ShaderModuleId,
    no_depth_pipeline: PipelineId,
    depth_pipelines: HashMap<TextureFormat, DebugDepthPipelines>,
    ring: RingStorageBuffer,
    staging_bytes: Vec<u8>,
}

impl DebugLineRenderer {
    /// Creates the `no_depth` pipeline, shader modules, and ring buffer for `target_format`.
    pub fn new(
        engine: &mut GraphicsEngine,
        target_format: TextureFormat,
        initial_segment_capacity: usize,
    ) -> RhiResult<Self> {
        let vs_module = engine.create_shader_asset(&builtin_shaders::debug_line_vs())?;
        let fs_module = engine.create_shader_asset(&builtin_shaders::debug_line_fs())?;

        let no_depth_pipeline = Self::create_pipeline(
            engine,
            vs_module,
            fs_module,
            target_format,
            None,
            "debug_line_no_depth",
        )?;

        let init_cap = initial_segment_capacity.max(64);
        let init_bytes = DEBUG_LINE_HEADER_BYTES + init_cap * DebugSegment::STRIDE;
        let ring = RingStorageBuffer::new(engine, init_bytes, "debug_line_buf")?;

        Ok(Self {
            target_format,
            output_is_srgb: is_srgb_format(target_format),
            vs_module,
            fs_module,
            no_depth_pipeline,
            depth_pipelines: HashMap::new(),
            ring,
            staging_bytes: Vec::with_capacity(init_bytes),
        })
    }

    fn create_pipeline(
        engine: &mut GraphicsEngine,
        vs_module: ShaderModuleId,
        fs_module: ShaderModuleId,
        target_format: TextureFormat,
        depth_stencil: Option<DepthStencilStateDesc>,
        label: &str,
    ) -> RhiResult<PipelineId> {
        let mut desc = GraphicsPipelineDesc::new(vs_module);
        desc.label = Some(label.to_string());
        desc.fragment_shader = Some(fs_module);
        desc.topology = PrimitiveTopology::TriangleList;
        desc.cull_mode = CullMode::None;
        desc.front_face = FrontFace::CounterClockwise;
        desc.polygon_mode = PolygonMode::Fill;
        desc.depth_stencil = depth_stencil;
        desc.color_targets = vec![ColorTargetState::alpha_blended(target_format)];
        desc.push_constant_bytes = builtin_shaders::DEBUG_LINE_PUSH_CONSTANT_BYTES;
        engine.create_graphics_pipeline(&desc)
    }

    /// Lazily creates and caches the three depth-compatible pipelines for `depth_format`.
    pub fn ensure_depth_pipelines(
        &mut self,
        engine: &mut GraphicsEngine,
        depth_format: TextureFormat,
    ) -> RhiResult<DebugDepthPipelines> {
        if let Some(&cached) = self.depth_pipelines.get(&depth_format) {
            return Ok(cached);
        }

        let depth_test = Self::create_pipeline(
            engine,
            self.vs_module,
            self.fs_module,
            self.target_format,
            Some(DepthStencilStateDesc {
                format: depth_format,
                depth_test_enable: true,
                depth_write_enable: false,
                depth_compare_op: CompareOp::LessOrEqual,
            }),
            "debug_line_depth_test",
        )?;

        let depth_occluded = Self::create_pipeline(
            engine,
            self.vs_module,
            self.fs_module,
            self.target_format,
            Some(DepthStencilStateDesc {
                format: depth_format,
                depth_test_enable: true,
                depth_write_enable: false,
                depth_compare_op: CompareOp::Greater,
            }),
            "debug_line_depth_occluded",
        )?;

        let on_top_with_depth = Self::create_pipeline(
            engine,
            self.vs_module,
            self.fs_module,
            self.target_format,
            Some(DepthStencilStateDesc {
                format: depth_format,
                depth_test_enable: false,
                depth_write_enable: false,
                depth_compare_op: CompareOp::Always,
            }),
            "debug_line_on_top_with_depth",
        )?;

        let set = DebugDepthPipelines {
            format: depth_format,
            depth_test,
            depth_occluded,
            on_top_with_depth,
        };
        self.depth_pipelines.insert(depth_format, set);
        Ok(set)
    }

    /// Uploads the frame header and all 3D + 2D segments into the next ring slot,
    /// populates `out_world` for the `debug_world` pass, and emits 2D [`OverlayPacket`]s
    /// into `out_overlay`.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_and_emit(
        &mut self,
        engine: &mut GraphicsEngine,
        view_proj: Mat4,
        viewport_dimensions: (u32, u32),
        depth_bias: f32,
        depth_format: Option<TextureFormat>,
        world_batches: &[DebugWorldBatch<'_>],
        screen_batches: &[DebugScreenBatch<'_>],
        out_world: &mut FrameDebugDraw,
        out_overlay: &mut FrameOverlay,
    ) -> RhiResult<()> {
        let total_world: usize = world_batches.iter().map(|b| b.segments.len()).sum();
        let total_screen: usize = screen_batches.iter().map(|b| b.segments.len()).sum();
        let total_segments = total_world + total_screen;
        if total_segments == 0 {
            return Ok(());
        }

        let depth_pipes = match (total_world > 0, depth_format) {
            (true, Some(fmt)) => Some(self.ensure_depth_pipelines(engine, fmt)?),
            _ => None,
        };

        let required_bytes = DEBUG_LINE_HEADER_BYTES + total_segments * DebugSegment::STRIDE;
        self.staging_bytes.clear();
        self.staging_bytes.reserve(required_bytes);
        write_header_le(&mut self.staging_bytes, view_proj, viewport_dimensions, depth_bias);

        for batch in world_batches {
            for seg in batch.segments {
                seg.write_le_bytes(&mut self.staging_bytes);
            }
        }
        for batch in screen_batches {
            for seg in batch.segments {
                seg.write_le_bytes(&mut self.staging_bytes);
            }
        }

        let buf_bindless = self.ring.write_next(engine, &self.staging_bytes)?;

        let mut base_segment: u32 = 0;
        if total_world > 0 {
            out_world.buffer_index = buf_bindless;
            out_world.pipelines = Some(DebugPipelineSet {
                no_depth: self.no_depth_pipeline,
                depth: depth_pipes,
            });
            out_world.output_is_srgb = self.output_is_srgb;
            for batch in world_batches {
                if batch.segments.is_empty() {
                    continue;
                }
                let count = batch.segments.len() as u32;
                out_world.push(DebugDrawCmd {
                    depth_mode: batch.depth_mode,
                    base_segment,
                    segment_count: count,
                    thickness_px: batch.thickness_px,
                });
                base_segment = base_segment.saturating_add(count);
            }
        }

        let srgb_flag = if self.output_is_srgb {
            PC_FLAG_OUTPUT_LINEAR
        } else {
            0
        };
        for batch in screen_batches {
            if batch.segments.is_empty() {
                continue;
            }
            let count = batch.segments.len() as u32;
            let pc = encode_push_constants(
                buf_bindless,
                base_segment,
                batch.thickness_px,
                1.0,
                srgb_flag | PC_FLAG_SCREEN_SPACE,
            );
            out_overlay.push(OverlayPacket::new(
                self.no_depth_pipeline,
                &pc,
                None,
                6,
                count,
                batch.sort_key,
            ));
            base_segment = base_segment.saturating_add(count);
        }

        Ok(())
    }

    /// Retires all GPU resources owned by this renderer.
    pub fn retire(self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        self.ring.retire(engine)?;
        engine.retire_graphics_pipeline(self.no_depth_pipeline)?;
        for pipes in self.depth_pipelines.into_values() {
            engine.retire_graphics_pipeline(pipes.depth_test)?;
            engine.retire_graphics_pipeline(pipes.depth_occluded)?;
            engine.retire_graphics_pipeline(pipes.on_top_with_depth)?;
        }
        engine.retire_shader_module(self.vs_module)?;
        engine.retire_shader_module(self.fs_module)?;
        Ok(())
    }
}

/// Appends the post-tonemap `debug_world` render pass onto `target`, optionally
/// loading `depth` for depth-tested and x-ray lines.
///
/// This is a complete no-op when `frame.is_empty()`.
pub fn record_debug_draw_pass(
    graph: &mut RenderGraph,
    target: GraphTexture,
    depth: Option<GraphTexture>,
    dimensions: (u32, u32),
    frame: &FrameDebugDraw,
) {
    if frame.is_empty() {
        return;
    }
    let Some(pipelines) = frame.pipelines else {
        return;
    };

    let width = dimensions.0.max(1);
    let height = dimensions.1.max(1);
    let draws = frame.draws.clone();
    let buffer_index = frame.buffer_index;
    let base_flags = if frame.output_is_srgb {
        PC_FLAG_OUTPUT_LINEAR
    } else {
        0
    };
    let xray_alpha = frame.xray_occluded_alpha;
    let active_depth = depth.zip(pipelines.depth);

    let pass_weight = (draws.len() as u32).saturating_mul(2).max(10);

    graph.add_render_pass("debug_world", |pass| {
        pass.weight(pass_weight);
        pass.write_color(target, LoadOp::Load, StoreOp::Store);
        if let Some((depth_tex, _)) = active_depth {
            pass.read_depth(depth_tex, LoadOp::Load);
        }
        move |encoder, _resources| {
            let vp = Viewport::new(0.0, 0.0, width as f32, height as f32);
            let sc = ScissorRect::new(0, 0, width, height);
            encoder.set_viewport(vp);
            encoder.set_scissor(sc);

            let mut current_pipeline: Option<PipelineId> = None;
            let mut emit = |pipeline: PipelineId, cmd: &DebugDrawCmd, alpha_scale: f32| {
                if current_pipeline != Some(pipeline) {
                    encoder.set_pipeline(pipeline);
                    current_pipeline = Some(pipeline);
                }
                let pc = encode_push_constants(
                    buffer_index,
                    cmd.base_segment,
                    cmd.thickness_px,
                    alpha_scale,
                    base_flags,
                );
                encoder.set_push_constants(&pc);
                encoder.draw(6, cmd.segment_count, 0, 0);
            };

            if let Some((_, depth_pipes)) = active_depth {
                // 1. Occluded half of XRay draws
                for cmd in &draws {
                    if cmd.depth_mode == DebugDepthMode::XRay {
                        emit(depth_pipes.depth_occluded, cmd, xray_alpha);
                    }
                }
                // 2. Depth-tested draws (Test + visible half of XRay)
                for cmd in &draws {
                    if matches!(
                        cmd.depth_mode,
                        DebugDepthMode::Test | DebugDepthMode::XRay
                    ) {
                        emit(depth_pipes.depth_test, cmd, 1.0);
                    }
                }
                // 3. Always-on-top draws
                for cmd in &draws {
                    if cmd.depth_mode == DebugDepthMode::OnTop {
                        emit(depth_pipes.on_top_with_depth, cmd, 1.0);
                    }
                }
            } else {
                // No depth buffer attached: collapse every mode to a single no_depth draw.
                for cmd in &draws {
                    emit(pipelines.no_depth, cmd, 1.0);
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use replicant_rhi::{RecordedCommand, TextureId};

    use super::*;
    use crate::{GraphicsConfig, GraphicsEngine};

    #[test]
    fn debug_segment_serialization_is_32_bytes_and_little_endian() {
        assert_eq!(std::mem::size_of::<DebugSegment>(), DebugSegment::STRIDE);
        let seg = DebugSegment::gradient(
            [1.0, 2.0, 3.0],
            Color::rgba(0x11, 0x22, 0x33, 0xFF),
            [4.0, 5.0, 6.0],
            Color::rgba(0xAA, 0xBB, 0xCC, 0xDD),
        );
        let mut bytes = Vec::new();
        seg.write_le_bytes(&mut bytes);
        assert_eq!(bytes.len(), 32);
        assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()), 0xFF332211);
        assert_eq!(u32::from_le_bytes(bytes[28..32].try_into().unwrap()), 0xDDCCBBAA);
    }

    #[test]
    fn near_plane_clip_handles_front_behind_crossing_and_ortho() {
        let proj = Mat4::perspective_rh(60.0_f32.to_radians(), 16.0 / 9.0, 0.5, 100.0);
        let view = Mat4::look_to_rh(Vec3::ZERO, -Vec3::Z, Vec3::Y);
        let vp = proj * view;

        // Fully in front of near plane (z_view = -2 and -10).
        let a = vp * Vec4::new(0.0, 0.0, -2.0, 1.0);
        let b = vp * Vec4::new(1.0, 1.0, -10.0, 1.0);
        let (ca, cb) = clip_segment_near_plane(a, b).expect("in-front segment kept");
        assert_eq!(ca, a);
        assert_eq!(cb, b);

        // Fully behind near plane (z_view = -0.1 and +5.0).
        let behind_a = vp * Vec4::new(0.0, 0.0, -0.1, 1.0);
        let behind_b = vp * Vec4::new(0.0, 0.0, 5.0, 1.0);
        assert!(clip_segment_near_plane(behind_a, behind_b).is_none());

        // Crossing near plane (z_view = -2.0 to +2.0): clipped endpoint lands at z = 0, w = near (0.5).
        let cross_a = vp * Vec4::new(0.0, 0.0, -2.0, 1.0);
        let cross_b = vp * Vec4::new(0.0, 0.0, 2.0, 1.0);
        let (ca, cb) = clip_segment_near_plane(cross_a, cross_b).expect("crossing segment kept");
        assert_eq!(ca, cross_a);
        assert!(cb.z.abs() < 1e-5, "clipped z should lie on near plane: {}", cb.z);
        assert!((cb.w - 0.5).abs() < 1e-4, "clipped w should equal near=0.5: {}", cb.w);

        // Orthographic crossing near plane (w = 1 everywhere, z < 0 behind near).
        let ortho = Mat4::orthographic_rh(-5.0, 5.0, -5.0, 5.0, 1.0, 20.0) * view;
        let oa = ortho * Vec4::new(0.0, 0.0, -5.0, 1.0);
        let ob = ortho * Vec4::new(0.0, 0.0, 3.0, 1.0);
        let (_, ocb) = clip_segment_near_plane(oa, ob).expect("ortho crossing kept");
        assert!(ocb.z.abs() < 1e-5);
        assert!((ocb.w - 1.0).abs() < 1e-5);
    }

    #[test]
    fn record_debug_draw_pass_is_noop_when_empty() {
        let mut graph = RenderGraph::new();
        let target = graph.create_color_target("bb", 640, 480, TextureFormat::Bgra8UnormSrgb);
        let frame = FrameDebugDraw::new();
        record_debug_draw_pass(&mut graph, target, None, (640, 480), &frame);
        let compiled = graph.compile();
        assert_eq!(compiled.pass_count(), 0);
    }

    #[test]
    fn record_debug_draw_pass_orders_occluded_test_ontop_and_loads_depth() {
        let mut graph = RenderGraph::new();
        let bb = graph.import_swapchain_target(TextureId::new(99, 1));
        let depth = graph.create_transient_texture(replicant_rhi::TextureDesc {
            label: Some("scene_depth".to_string()),
            width: 800,
            height: 600,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: TextureFormat::Depth32Float,
            usage: replicant_rhi::TextureUsage::DEPTH_STENCIL,
            dimension: replicant_rhi::TextureDimension::D2,
        });
        graph.add_render_pass("hdr_forward", |pass| {
            pass.write_depth(depth, LoadOp::Clear(1.0), StoreOp::Store);
            move |_encoder, _res| {}
        });
        graph.add_render_pass("tonemap_present", |pass| {
            pass.write_color(bb, LoadOp::Clear([0.0, 0.0, 0.0, 1.0]), StoreOp::Store);
            move |_encoder, _res| {}
        });

        let p_no_depth = PipelineId::new(1, 1);
        let p_test = PipelineId::new(2, 1);
        let p_occ = PipelineId::new(3, 1);
        let p_ontop = PipelineId::new(4, 1);

        let mut frame = FrameDebugDraw::new();
        frame.buffer_index = BindlessStorageBufferIndex::new(7);
        frame.pipelines = Some(DebugPipelineSet {
            no_depth: p_no_depth,
            depth: Some(DebugDepthPipelines {
                format: TextureFormat::Depth32Float,
                depth_test: p_test,
                depth_occluded: p_occ,
                on_top_with_depth: p_ontop,
            }),
        });
        frame.push(DebugDrawCmd {
            depth_mode: DebugDepthMode::OnTop,
            base_segment: 0,
            segment_count: 1,
            thickness_px: 2.0,
        });
        frame.push(DebugDrawCmd {
            depth_mode: DebugDepthMode::Test,
            base_segment: 1,
            segment_count: 2,
            thickness_px: 1.5,
        });
        frame.push(DebugDrawCmd {
            depth_mode: DebugDepthMode::XRay,
            base_segment: 3,
            segment_count: 3,
            thickness_px: 1.5,
        });

        record_debug_draw_pass(&mut graph, bb, Some(depth), (800, 600), &frame);

        let compiled = graph.compile();
        assert_eq!(compiled.pass_count(), 3);
        assert_eq!(compiled.pass_plans()[2].name, "debug_world");
        assert!(compiled.pass_dependencies().contains(&(0, 2)));
        assert!(compiled.pass_dependencies().contains(&(1, 2)));

        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "debug_draw_graph_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let (cmd, transient) = compiled.encode(&mut engine.device).unwrap();

        let mut bound_draws = Vec::new();
        let mut active_pipe = None;
        for rec in cmd.recorded_commands() {
            match *rec {
                RecordedCommand::SetPipeline(p) => active_pipe = Some(p),
                RecordedCommand::Draw {
                    vertex_count,
                    instance_count,
                    ..
                } => bound_draws.push((active_pipe.unwrap(), vertex_count, instance_count)),
                RecordedCommand::BeginRenderPass(ref desc)
                    if desc.label.as_deref() == Some("debug_world") =>
                {
                    assert_eq!(desc.color_attachments[0].load_op, LoadOp::Load);
                    let depth_desc = desc.depth_attachment.as_ref().unwrap();
                    assert_eq!(depth_desc.load_op, LoadOp::Load);
                    assert!(depth_desc.read_only, "debug_world should bind depth read-only");
                }
                _ => {}
            }
        }
        // Order: XRay occluded (3) -> Test (2) -> XRay visible (3) -> OnTop (1).
        assert_eq!(
            bound_draws,
            vec![
                (p_occ, 6, 3),
                (p_test, 6, 2),
                (p_test, 6, 3),
                (p_ontop, 6, 1),
            ]
        );

        transient.release(&mut engine.device).unwrap();
    }

    #[test]
    fn record_debug_draw_pass_collapses_xray_when_no_depth_target() {
        let mut graph = RenderGraph::new();
        let bb = graph.import_swapchain_target(TextureId::new(99, 1));
        let p_no_depth = PipelineId::new(10, 1);

        let mut frame = FrameDebugDraw::new();
        frame.buffer_index = BindlessStorageBufferIndex::new(3);
        frame.pipelines = Some(DebugPipelineSet {
            no_depth: p_no_depth,
            depth: None,
        });
        frame.push(DebugDrawCmd {
            depth_mode: DebugDepthMode::XRay,
            base_segment: 0,
            segment_count: 5,
            thickness_px: 2.0,
        });
        record_debug_draw_pass(&mut graph, bb, None, (640, 480), &frame);

        let compiled = graph.compile();
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "debug_draw_nodepth_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let (cmd, transient) = compiled.encode(&mut engine.device).unwrap();
        let draws: Vec<u32> = cmd
            .recorded_commands()
            .iter()
            .filter_map(|c| match *c {
                RecordedCommand::Draw { instance_count, .. } => Some(instance_count),
                _ => None,
            })
            .collect();
        // XRay must emit a single no_depth draw (no double blending).
        assert_eq!(draws, vec![5]);
        transient.release(&mut engine.device).unwrap();
    }

    #[test]
    fn debug_line_renderer_uploads_grows_and_retires_cleanly_on_gpu() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "debug_line_renderer_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let mut renderer = DebugLineRenderer::new(&mut engine, TextureFormat::Rgba8Unorm, 64)
            .expect("create DebugLineRenderer");
        let mut frame = FrameDebugDraw::new();
        let mut overlay = FrameOverlay::new();

        let world_segs = vec![DebugSegment::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], Color::RED); 128];
        let screen_segs = vec![DebugSegment::new([10.0, 10.0, 0.0], [100.0, 50.0, 0.0], Color::WHITE); 4];

        renderer
            .upload_and_emit(
                &mut engine,
                Mat4::IDENTITY,
                (1280, 720),
                DEFAULT_DEBUG_DEPTH_BIAS,
                Some(TextureFormat::Depth32Float),
                &[DebugWorldBatch {
                    segments: &world_segs,
                    depth_mode: DebugDepthMode::Test,
                    thickness_px: 2.0,
                }],
                &[DebugScreenBatch {
                    segments: &screen_segs,
                    thickness_px: 1.5,
                    sort_key: 10,
                }],
                &mut frame,
                &mut overlay,
            )
            .expect("upload_and_emit should succeed");

        assert_eq!(frame.len(), 1);
        assert_eq!(frame.draws()[0].segment_count, 128);
        assert!(frame.pipelines.unwrap().depth.is_some());
        assert_eq!(overlay.len(), 1);
        assert_eq!(overlay.packets()[0].instance_count, 4);
        // base_segment of screen batch should be 128 (bytes 4..8 of push constants).
        let base_seg = u32::from_le_bytes(
            overlay.packets()[0].push_constants[4..8]
                .try_into()
                .unwrap(),
        );
        assert_eq!(base_seg, 128);

        renderer.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn hdr_pipeline_preserves_scene_depth_only_when_debug_draw_is_non_empty() {
        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "hdr_debug_depth_store_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };
        if engine.bindless_capacities().max_sampled_textures == 0
            || engine.bindless_capacities().max_storage_textures == 0
        {
            return;
        }

        let hdr = crate::HdrForwardPipeline::new(
            &mut engine,
            TextureFormat::Rgba8Unorm,
            crate::HdrForwardPipelineConfig {
                shadow_map_resolution: 64,
                ..crate::HdrForwardPipelineConfig::default()
            },
        )
        .expect("create HdrForwardPipeline");

        let draw_lists = crate::CompiledFrameDrawLists::new();
        let overlay = FrameOverlay::new();

        // Case 1: empty FrameDebugDraw -> no debug_world pass, scene_depth uses StoreOp::DontCare.
        {
            let mut graph = RenderGraph::new();
            let bb = graph.import_swapchain_target(TextureId::new(1, 1));
            let empty_debug = FrameDebugDraw::new();
            let outs = hdr.record_graph_full_with_outputs(
                &mut graph,
                bb,
                (128, 128),
                &draw_lists,
                None,
                None,
                !empty_debug.is_empty(),
            );
            record_debug_draw_pass(&mut graph, bb, Some(outs.scene_depth), (128, 128), &empty_debug);
            crate::record_overlay_pass(&mut graph, bb, (128, 128), &overlay);
            let compiled = graph.compile();
            assert!(!compiled.pass_plans().iter().any(|p| p.name == "debug_world"));
            let (cmd, transient) = compiled.encode(&mut engine.device).unwrap();
            let store_op = cmd
                .recorded_commands()
                .iter()
                .find_map(|c| match c {
                    RecordedCommand::BeginRenderPass(desc)
                        if desc.label.as_deref() == Some("hdr_forward") =>
                    {
                        Some(desc.depth_attachment.as_ref().unwrap().store_op)
                    }
                    _ => None,
                })
                .unwrap();
            assert_eq!(store_op, StoreOp::DontCare);
            transient.release(&mut engine.device).unwrap();
        }

        // Case 2: non-empty FrameDebugDraw -> scene_depth uses StoreOp::Store and debug_world loads it.
        {
            let mut renderer =
                DebugLineRenderer::new(&mut engine, TextureFormat::Rgba8Unorm, 64).unwrap();
            let mut frame = FrameDebugDraw::new();
            let mut ov = FrameOverlay::new();
            let segs = [DebugSegment::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], Color::RED)];
            renderer
                .upload_and_emit(
                    &mut engine,
                    Mat4::IDENTITY,
                    (128, 128),
                    DEFAULT_DEBUG_DEPTH_BIAS,
                    Some(TextureFormat::Depth32Float),
                    &[DebugWorldBatch {
                        segments: &segs,
                        depth_mode: DebugDepthMode::Test,
                        thickness_px: 1.5,
                    }],
                    &[],
                    &mut frame,
                    &mut ov,
                )
                .unwrap();

            let mut graph = RenderGraph::new();
            let bb = graph.import_swapchain_target(TextureId::new(1, 1));
            let outs = hdr.record_graph_full_with_outputs(
                &mut graph,
                bb,
                (128, 128),
                &draw_lists,
                None,
                None,
                !frame.is_empty(),
            );
            record_debug_draw_pass(&mut graph, bb, Some(outs.scene_depth), (128, 128), &frame);
            crate::record_overlay_pass(&mut graph, bb, (128, 128), &ov);
            let compiled = graph.compile();
            let names: Vec<&str> = compiled
                .pass_plans()
                .iter()
                .map(|p| p.name.as_str())
                .collect();
            let tonemap_idx = names.iter().position(|&n| n == "tonemap_present").unwrap();
            let debug_idx = names.iter().position(|&n| n == "debug_world").unwrap();
            assert_eq!(debug_idx, tonemap_idx + 1);

            let (cmd, transient) = compiled.encode(&mut engine.device).unwrap();
            let mut hdr_depth_store = None;
            let mut debug_depth_load = None;
            for c in cmd.recorded_commands() {
                if let RecordedCommand::BeginRenderPass(desc) = c {
                    if desc.label.as_deref() == Some("hdr_forward") {
                        hdr_depth_store = Some(desc.depth_attachment.as_ref().unwrap().store_op);
                    } else if desc.label.as_deref() == Some("debug_world") {
                        debug_depth_load = Some(desc.depth_attachment.as_ref().unwrap().load_op);
                    }
                }
            }
            assert_eq!(hdr_depth_store, Some(StoreOp::Store));
            assert_eq!(debug_depth_load, Some(LoadOp::Load));
            transient.release(&mut engine.device).unwrap();
            renderer.retire(&mut engine).unwrap();
        }

        hdr.retire(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }
}
