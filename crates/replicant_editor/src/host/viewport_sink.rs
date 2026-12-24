//! Offscreen viewport frame transport from Replicant's GPU device into GPUI.
//!
//! Phase 1 implements [`ReadbackFrameSink`], a portable ring-buffered CPU readback sink that
//! renders into an offscreen `Rgba8Unorm` texture, copies to a `GpuToCpu` staging buffer via a
//! `RenderGraph` transfer pass, and wraps completed frames in [`gpui::RenderImage`].
//! Phase 4 can swap in a zero-copy `SharedSurfaceFrameSink` behind the same [`ViewportFrameSink`]
//! trait without touching viewport controls or UI panels.

use std::sync::Arc;

use gpui::RenderImage;
use image::{Frame, RgbaImage};
use replicant::gfx::{GraphTexture, GraphicsEngine, RenderGraph, ResourceState, RhiResult};
use replicant::rhi::{
    BufferDesc, BufferId, BufferTextureCopy, BufferUsage, MemoryLocation, TextureDesc,
    TextureDimension, TextureFormat, TextureId, TextureUsage,
};

/// Transport boundary between Replicant's offscreen `RenderGraph` and GPUI's viewport element.
pub trait ViewportFrameSink {
    /// Ensures the offscreen render target matches `(width, height)` in physical pixels.
    fn resize(&mut self, engine: &mut GraphicsEngine, width: u32, height: u32) -> RhiResult<()>;

    /// Current offscreen physical dimensions `(width, height)`.
    fn dimensions(&self) -> (u32, u32);

    /// Color format of the offscreen render target.
    fn target_format(&self) -> TextureFormat;

    /// Physical GPU texture ID for the offscreen color target, if allocated.
    fn target_texture(&self) -> Option<TextureId>;

    /// Appends any post-render copy/resolve pass needed to publish `color_target` into the sink.
    fn record_publish_pass(
        &mut self,
        graph: &mut RenderGraph,
        color_target: GraphTexture,
    );

    /// Records the timeline frame number returned by `GraphicsEngine::execute_frame`.
    fn on_frame_submitted(&mut self, frame_number: u64);

    /// Polls for the newest completed frame and updates the cached GPUI [`RenderImage`].
    fn poll_latest_image(
        &mut self,
        engine: &GraphicsEngine,
    ) -> RhiResult<Option<Arc<RenderImage>>>;

    /// Retires all GPU resources owned by the sink.
    fn retire(&mut self, engine: &mut GraphicsEngine) -> RhiResult<()>;
}

const READBACK_RING_LEN: usize = 3;

struct ReadbackSlot {
    buffer: BufferId,
    submitted_frame: u64,
    width: u32,
    height: u32,
}

/// Portable ring-buffered CPU readback [`ViewportFrameSink`].
pub struct ReadbackFrameSink {
    format: TextureFormat,
    dimensions: (u32, u32),
    color_target: Option<TextureId>,
    slots: Vec<ReadbackSlot>,
    next_slot: usize,
    last_read_frame: u64,
    scratch_bytes: Vec<u8>,
    latest_image: Option<Arc<RenderImage>>,
}

impl ReadbackFrameSink {
    /// Creates a new `ReadbackFrameSink` using `Bgra8Unorm` (GPUI's native `RenderImage`
    /// channel order on Windows/macOS/Linux).
    #[must_use]
    pub fn new(format: TextureFormat) -> Self {
        Self {
            format,
            dimensions: (0, 0),
            color_target: None,
            slots: Vec::with_capacity(READBACK_RING_LEN),
            next_slot: 0,
            last_read_frame: 0,
            scratch_bytes: Vec::new(),
            latest_image: None,
        }
    }

    /// Returns the most recently decoded GPUI [`RenderImage`], if any.
    #[must_use]
    pub fn latest_image(&self) -> Option<Arc<RenderImage>> {
        self.latest_image.clone()
    }

    fn release_resources(&mut self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        if let Some(tex) = self.color_target.take() {
            engine.retire_texture(tex)?;
        }
        for slot in self.slots.drain(..) {
            engine.retire_buffer(slot.buffer)?;
        }
        self.next_slot = 0;
        Ok(())
    }
}

impl ViewportFrameSink for ReadbackFrameSink {
    fn resize(&mut self, engine: &mut GraphicsEngine, width: u32, height: u32) -> RhiResult<()> {
        let width = width.max(1);
        let height = height.max(1);
        if self.dimensions == (width, height) && self.color_target.is_some() {
            return Ok(());
        }

        self.release_resources(engine)?;

        let color_target = engine.create_texture(TextureDesc {
            label: Some("editor_viewport_color".to_string()),
            width,
            height,
            depth_or_array_layers: 1,
            mip_levels: 1,
            format: self.format,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC | TextureUsage::SAMPLED,
            dimension: TextureDimension::D2,
        })?;

        let byte_size = u64::from(width) * u64::from(height) * 4;
        for i in 0..READBACK_RING_LEN {
            let buffer = engine.create_buffer(BufferDesc {
                label: Some(format!("editor_viewport_readback_{i}")),
                size_bytes: byte_size,
                usage: BufferUsage::COPY_DST,
                memory: MemoryLocation::GpuToCpu,
            })?;
            self.slots.push(ReadbackSlot {
                buffer,
                submitted_frame: 0,
                width,
                height,
            });
        }

        self.color_target = Some(color_target);
        self.dimensions = (width, height);
        self.scratch_bytes.resize(byte_size as usize, 0);
        Ok(())
    }

    #[inline]
    fn dimensions(&self) -> (u32, u32) {
        self.dimensions
    }

    #[inline]
    fn target_format(&self) -> TextureFormat {
        self.format
    }

    #[inline]
    fn target_texture(&self) -> Option<TextureId> {
        self.color_target
    }

    fn record_publish_pass(
        &mut self,
        graph: &mut RenderGraph,
        color_target: GraphTexture,
    ) {
        let Some(src_tex) = self.color_target else {
            return;
        };
        if self.slots.is_empty() {
            return;
        }
        let slot = &self.slots[self.next_slot];
        let dst_buf = slot.buffer;
        let (width, height) = (slot.width, slot.height);
        let graph_buf = graph.import_buffer(dst_buf, ResourceState::CopyDst);

        graph.add_transfer_pass("editor_viewport_readback", |builder| {
            builder.read_texture_copy(color_target);
            builder.write_dst_buffer(graph_buf);
            move |encoder, _resources| {
                encoder.copy_texture_to_buffer(
                    src_tex,
                    dst_buf,
                    BufferTextureCopy {
                        buffer_offset: 0,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                        texture_offset: [0, 0, 0],
                        texture_extent: [width, height, 1],
                    },
                );
            }
        });
    }

    fn on_frame_submitted(&mut self, frame_number: u64) {
        if self.slots.is_empty() {
            return;
        }
        self.slots[self.next_slot].submitted_frame = frame_number;
        self.next_slot = (self.next_slot + 1) % self.slots.len();
    }

    fn poll_latest_image(
        &mut self,
        engine: &GraphicsEngine,
    ) -> RhiResult<Option<Arc<RenderImage>>> {
        if self.slots.is_empty() {
            return Ok(self.latest_image.clone());
        }
        let completed = engine.completed_frame()?;

        let mut best_idx: Option<usize> = None;
        let mut best_frame = self.last_read_frame;
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.submitted_frame > best_frame && slot.submitted_frame <= completed {
                best_frame = slot.submitted_frame;
                best_idx = Some(idx);
            }
        }

        if let Some(idx) = best_idx {
            let slot = &self.slots[idx];
            let expected_len = (slot.width as usize) * (slot.height as usize) * 4;
            self.scratch_bytes.resize(expected_len, 0);
            engine.read_buffer(slot.buffer, 0, &mut self.scratch_bytes)?;

            // GPUI's RenderImage expects BGRA8 pixel bytes packed in an `image::RgbaImage`
            // buffer (each pixel is [B, G, R, A]). If our offscreen target is `Rgba8Unorm`,
            // swizzle R <-> B in place; if `Bgra8Unorm`, copy directly.
            let mut pixels = self.scratch_bytes.clone();
            if self.format == TextureFormat::Rgba8Unorm {
                for px in pixels.chunks_exact_mut(4) {
                    px.swap(0, 2);
                }
            }

            if let Some(rgba) = RgbaImage::from_raw(slot.width, slot.height, pixels) {
                let render_image = Arc::new(RenderImage::new(vec![Frame::new(rgba)]));
                self.latest_image = Some(render_image);
                self.last_read_frame = best_frame;
            }
        }

        Ok(self.latest_image.clone())
    }

    fn retire(&mut self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        self.release_resources(engine)?;
        self.latest_image = None;
        Ok(())
    }
}
