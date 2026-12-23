//! Generic per-frame screen-space overlay hook for `RenderGraph`.
//!
//! Any subsystem (text rendering, debug console, HUDs, gizmo labels, profiler bars)
//! can submit [`OverlayPacket`]s into the [`FrameOverlay`] resource during
//! `RenderSet::Upload` (or earlier). Both `ViewportRenderPlugin` and
//! `HdrForwardPlugin` append [`record_overlay_pass`] as a trailing `LoadOp::Load`
//! pass onto the acquired backbuffer just before presentation.
//!
//! When [`FrameOverlay`] is empty, [`record_overlay_pass`] is a complete no-op
//! (zero render passes, zero barriers).

use replicant_rhi::{LoadOp, PipelineId, ScissorRect, StoreOp, Viewport};

use crate::graph::{GraphTexture, RenderGraph};

/// Maximum inline push-constant payload stored per [`OverlayPacket`].
pub const OVERLAY_PUSH_CONSTANT_BYTES: usize = 32;

/// A single non-indexed screen-space draw packet replayed in the trailing overlay pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayPacket {
    pub pipeline: PipelineId,
    pub push_constants: [u8; OVERLAY_PUSH_CONSTANT_BYTES],
    /// Number of valid bytes in `push_constants` (must be a multiple of 4, `<= 32`).
    pub push_constant_len: u8,
    /// Optional clip rectangle in physical pixels; `None` uses the full viewport.
    pub scissor: Option<ScissorRect>,
    /// Number of vertices per instance (e.g. `6` for an expanded quad).
    pub vertex_count: u32,
    /// Number of instances to draw.
    pub instance_count: u32,
    /// Ascending draw order (lower values render behind higher values).
    pub sort_key: u32,
}

impl OverlayPacket {
    /// Creates an [`OverlayPacket`] from a push-constant byte slice (`<= 32` bytes).
    ///
    /// # Panics
    /// Panics if `push_constants.len() > OVERLAY_PUSH_CONSTANT_BYTES`.
    #[must_use]
    pub fn new(
        pipeline: PipelineId,
        push_constants: &[u8],
        scissor: Option<ScissorRect>,
        vertex_count: u32,
        instance_count: u32,
        sort_key: u32,
    ) -> Self {
        assert!(
            push_constants.len() <= OVERLAY_PUSH_CONSTANT_BYTES,
            "overlay push constants ({}) exceed maximum ({})",
            push_constants.len(),
            OVERLAY_PUSH_CONSTANT_BYTES
        );
        let mut buf = [0u8; OVERLAY_PUSH_CONSTANT_BYTES];
        buf[..push_constants.len()].copy_from_slice(push_constants);
        Self {
            pipeline,
            push_constants: buf,
            push_constant_len: push_constants.len() as u8,
            scissor,
            vertex_count,
            instance_count,
            sort_key,
        }
    }
}

/// Per-frame list of screen-space [`OverlayPacket`]s cleared at `RenderSet::Clear`
/// and replayed onto the backbuffer by [`record_overlay_pass`].
#[derive(Debug, Default)]
pub struct FrameOverlay {
    packets: Vec<OverlayPacket>,
}

impl FrameOverlay {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, packet: OverlayPacket) {
        if packet.vertex_count > 0 && packet.instance_count > 0 {
            self.packets.push(packet);
        }
    }

    pub fn clear(&mut self) {
        self.packets.clear();
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.packets.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.packets.len()
    }

    #[inline]
    #[must_use]
    pub fn packets(&self) -> &[OverlayPacket] {
        &self.packets
    }
}

/// Appends a trailing `LoadOp::Load` render pass on `target` that replays all
/// packets in `overlay` sorted stably by [`OverlayPacket::sort_key`].
///
/// This is a no-op when `overlay.is_empty()`.
pub fn record_overlay_pass(
    graph: &mut RenderGraph,
    target: GraphTexture,
    dimensions: (u32, u32),
    overlay: &FrameOverlay,
) {
    if overlay.is_empty() {
        return;
    }

    let width = dimensions.0.max(1);
    let height = dimensions.1.max(1);
    let mut packets = overlay.packets.clone();
    packets.sort_by_key(|p| p.sort_key);

    let pass_weight = (packets.len() as u32).saturating_mul(2).max(10);

    graph.add_render_pass("overlay", |pass| {
        pass.weight(pass_weight);
        pass.write_color(target, LoadOp::Load, StoreOp::Store);
        move |encoder, _resources| {
            let full_vp = Viewport::new(0.0, 0.0, width as f32, height as f32);
            let full_sc = ScissorRect::new(0, 0, width, height);
            encoder.set_viewport(full_vp);

            let mut current_pipeline: Option<PipelineId> = None;
            let mut current_scissor: Option<ScissorRect> = None;

            for packet in &packets {
                if current_pipeline != Some(packet.pipeline) {
                    encoder.set_pipeline(packet.pipeline);
                    current_pipeline = Some(packet.pipeline);
                }

                let desired_scissor = packet.scissor.unwrap_or(full_sc);
                // Clamp scissor inside target bounds so Vulkan validation never rejects it.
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

                let pc_len = usize::from(packet.push_constant_len).min(OVERLAY_PUSH_CONSTANT_BYTES);
                if pc_len > 0 {
                    encoder.set_push_constants(&packet.push_constants[..pc_len]);
                }

                encoder.draw(packet.vertex_count, packet.instance_count, 0, 0);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use replicant_rhi::{RecordedCommand, TextureFormat, TextureId};

    use super::*;
    use crate::{GraphicsConfig, GraphicsEngine};

    #[test]
    fn record_overlay_pass_is_noop_when_empty() {
        let mut graph = RenderGraph::new();
        let target = graph.create_color_target("bb", 640, 480, TextureFormat::Bgra8UnormSrgb);
        let overlay = FrameOverlay::new();
        record_overlay_pass(&mut graph, target, (640, 480), &overlay);
        let compiled = graph.compile();
        assert_eq!(compiled.pass_count(), 0);
    }

    #[test]
    fn record_overlay_pass_appends_load_pass_with_waw_dependency_and_sorts_packets() {
        let mut graph = RenderGraph::new();
        let bb = graph.import_swapchain_target(TextureId::new(99, 1));
        graph.add_render_pass("tonemap_present", |pass| {
            pass.write_color(bb, LoadOp::Clear([0.0, 0.0, 0.0, 1.0]), StoreOp::Store);
            move |_encoder, _res| {}
        });

        let mut overlay = FrameOverlay::new();
        let pipe_a = PipelineId::new(1, 1);
        let pipe_b = PipelineId::new(2, 1);
        overlay.push(OverlayPacket::new(pipe_b, &[2, 0, 0, 0], None, 6, 4, 200));
        overlay.push(OverlayPacket::new(
            pipe_a,
            &[1, 0, 0, 0],
            Some(ScissorRect::new(10, 20, 100, 50)),
            6,
            2,
            10,
        ));
        record_overlay_pass(&mut graph, bb, (800, 600), &overlay);

        let compiled = graph.compile();
        assert_eq!(compiled.pass_count(), 2);
        assert_eq!(compiled.pass_plans()[1].name, "overlay");
        assert!(
            compiled.pass_dependencies().contains(&(0, 1)),
            "overlay pass must depend on prior writer to backbuffer"
        );

        let Ok(mut engine) = GraphicsEngine::new(GraphicsConfig {
            application_name: "overlay_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        }) else {
            return;
        };

        let (cmd, transient) = compiled.encode(&mut engine.device).unwrap();
        let draws: Vec<(u32, u32)> = cmd
            .recorded_commands()
            .iter()
            .filter_map(|c| match *c {
                RecordedCommand::Draw {
                    vertex_count,
                    instance_count,
                    ..
                } => Some((vertex_count, instance_count)),
                _ => None,
            })
            .collect();
        // sort_key=10 (2 instances) must replay before sort_key=200 (4 instances).
        assert_eq!(draws, vec![(6, 2), (6, 4)]);

        let overlay_pass_load = cmd
            .recorded_commands()
            .iter()
            .filter_map(|c| match c {
                RecordedCommand::BeginRenderPass(desc)
                    if desc.label.as_deref() == Some("overlay") =>
                {
                    Some(desc.color_attachments[0].load_op)
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(overlay_pass_load, vec![LoadOp::Load]);

        transient.release(&mut engine.device).unwrap();
    }
}
