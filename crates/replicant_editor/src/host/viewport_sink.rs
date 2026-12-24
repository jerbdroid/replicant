//! Offscreen viewport frame transport from Replicant's GPU device into GPUI.
//!
//! Provides two implementations behind [`ViewportFrameSink`]:
//! - [`ReadbackFrameSink`]: Portable 3-slot ring-buffered CPU readback (`Bgra8Unorm` ->
//!   `GpuToCpu` transfer pass -> [`gpui::RenderImage`]). Works across Vulkan, DX12, and Metal.
//! - [`SharedSurfaceFrameSink`]: Zero-copy GPU interop sink negotiation layer
//!   (Windows DXGI shared handle -> DX11/DirectComposition, macOS `IOSurface` -> `CVPixelBuffer`,
//!   Linux DMA-BUF -> Blade/Vulkan). Automatically falls back to [`ReadbackFrameSink`] when
//!   external-memory interop is not yet active on the RHI backend.

use std::sync::Arc;

use gpui::RenderImage;
use image::{Frame, RgbaImage};
use replicant::gfx::{GraphTexture, GraphicsEngine, RenderGraph, ResourceState, RhiResult};
use replicant::rhi::{
    Backend, BufferDesc, BufferId, BufferTextureCopy, BufferUsage, MemoryLocation, TextureDesc,
    TextureDimension, TextureFormat, TextureId, TextureUsage,
};

/// Requested viewport presentation transport mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewportSinkKind {
    /// Portable ring-buffered GPU-to-CPU readback into `gpui::RenderImage`.
    #[default]
    Readback,
    /// Attempt zero-copy native shared-surface interop, falling back to `Readback` if unavailable.
    SharedSurface,
}

/// Platform capability report for zero-copy GPU surface sharing with GPUI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedSurfaceCapabilities {
    pub backend: Backend,
    pub zero_copy_supported: bool,
    pub mechanism: &'static str,
}

impl SharedSurfaceCapabilities {
    /// Probes whether the active Replicant RHI backend + OS can share a zero-copy texture
    /// directly with GPUI's native compositor.
    #[must_use]
    pub fn probe(backend: Backend) -> Self {
        let mechanism = match (std::env::consts::OS, backend) {
            ("windows", Backend::Vulkan) => "VK_KHR_external_memory_win32 -> DXGI/D3D11",
            ("windows", Backend::Dx12) => "ID3D12Device::CreateSharedHandle -> D3D11",
            ("macos", Backend::Metal) => "IOSurface -> CVPixelBuffer -> gpui::surface",
            ("linux", Backend::Vulkan) => "VK_KHR_external_memory_fd (DMA-BUF) -> Blade",
            _ => "Unsupported OS/Backend pair",
        };
        // External-memory handle export is not yet exposed on `replicant_rhi::Device`;
        // once added, flip `zero_copy_supported` to `true` for supported OS/backend pairs.
        Self {
            backend,
            zero_copy_supported: false,
            mechanism,
        }
    }
}

/// Transport boundary between Replicant's offscreen `RenderGraph` and GPUI's viewport element.
pub trait ViewportFrameSink {
    /// Human-readable label shown in the editor status bar.
    fn sink_name(&self) -> &'static str;

    /// Ensures the offscreen render target matches `(width, height)` in physical pixels.
    fn resize(&mut self, engine: &mut GraphicsEngine, width: u32, height: u32) -> RhiResult<()>;

    /// Current offscreen physical dimensions `(width, height)`.
    fn dimensions(&self) -> (u32, u32);

    /// Color format of the offscreen render target.
    fn target_format(&self) -> TextureFormat;

    /// Physical GPU texture ID for the offscreen color target, if allocated.
    fn target_texture(&self) -> Option<TextureId>;

    /// Appends any post-render copy/resolve pass needed to publish `color_target` into the sink.
    fn record_publish_pass(&mut self, graph: &mut RenderGraph, color_target: GraphTexture);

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
    /// Creates a new `ReadbackFrameSink` using `format` (typically `Bgra8Unorm` to match
    /// GPUI's native `RenderImage` channel order).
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
    fn sink_name(&self) -> &'static str {
        "Readback"
    }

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

    fn record_publish_pass(&mut self, graph: &mut RenderGraph, color_target: GraphTexture) {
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

/// Zero-copy native shared-surface sink with automatic fallback to [`ReadbackFrameSink`].
pub struct SharedSurfaceFrameSink {
    caps: SharedSurfaceCapabilities,
    fallback: ReadbackFrameSink,
}

impl SharedSurfaceFrameSink {
    #[must_use]
    pub fn new(format: TextureFormat, backend: Backend) -> Self {
        let caps = SharedSurfaceCapabilities::probe(backend);
        if !caps.zero_copy_supported {
            log::info!(
                "SharedSurfaceFrameSink ({}) unavailable on {:?}; using ReadbackFrameSink fallback",
                caps.mechanism,
                caps.backend
            );
        }
        Self {
            caps,
            fallback: ReadbackFrameSink::new(format),
        }
    }

    #[must_use]
    pub const fn capabilities(&self) -> SharedSurfaceCapabilities {
        self.caps
    }
}

impl ViewportFrameSink for SharedSurfaceFrameSink {
    fn sink_name(&self) -> &'static str {
        if self.caps.zero_copy_supported {
            "SharedSurface"
        } else {
            "SharedSurface(Fallback)"
        }
    }

    fn resize(&mut self, engine: &mut GraphicsEngine, width: u32, height: u32) -> RhiResult<()> {
        self.fallback.resize(engine, width, height)
    }

    fn dimensions(&self) -> (u32, u32) {
        self.fallback.dimensions()
    }

    fn target_format(&self) -> TextureFormat {
        self.fallback.target_format()
    }

    fn target_texture(&self) -> Option<TextureId> {
        self.fallback.target_texture()
    }

    fn record_publish_pass(&mut self, graph: &mut RenderGraph, color_target: GraphTexture) {
        self.fallback.record_publish_pass(graph, color_target);
    }

    fn on_frame_submitted(&mut self, frame_number: u64) {
        self.fallback.on_frame_submitted(frame_number);
    }

    fn poll_latest_image(
        &mut self,
        engine: &GraphicsEngine,
    ) -> RhiResult<Option<Arc<RenderImage>>> {
        self.fallback.poll_latest_image(engine)
    }

    fn retire(&mut self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        self.fallback.retire(engine)
    }
}

/// Runtime-selectable viewport sink wrapper stored inside `EditorViewportState`.
pub enum ActiveViewportSink {
    Readback(ReadbackFrameSink),
    SharedSurface(SharedSurfaceFrameSink),
}

impl ActiveViewportSink {
    #[must_use]
    pub fn new(kind: ViewportSinkKind, format: TextureFormat, backend: Backend) -> Self {
        match kind {
            ViewportSinkKind::Readback => Self::Readback(ReadbackFrameSink::new(format)),
            ViewportSinkKind::SharedSurface => {
                Self::SharedSurface(SharedSurfaceFrameSink::new(format, backend))
            }
        }
    }
}

impl ViewportFrameSink for ActiveViewportSink {
    fn sink_name(&self) -> &'static str {
        match self {
            Self::Readback(s) => s.sink_name(),
            Self::SharedSurface(s) => s.sink_name(),
        }
    }

    fn resize(&mut self, engine: &mut GraphicsEngine, width: u32, height: u32) -> RhiResult<()> {
        match self {
            Self::Readback(s) => s.resize(engine, width, height),
            Self::SharedSurface(s) => s.resize(engine, width, height),
        }
    }

    fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::Readback(s) => s.dimensions(),
            Self::SharedSurface(s) => s.dimensions(),
        }
    }

    fn target_format(&self) -> TextureFormat {
        match self {
            Self::Readback(s) => s.target_format(),
            Self::SharedSurface(s) => s.target_format(),
        }
    }

    fn target_texture(&self) -> Option<TextureId> {
        match self {
            Self::Readback(s) => s.target_texture(),
            Self::SharedSurface(s) => s.target_texture(),
        }
    }

    fn record_publish_pass(&mut self, graph: &mut RenderGraph, color_target: GraphTexture) {
        match self {
            Self::Readback(s) => s.record_publish_pass(graph, color_target),
            Self::SharedSurface(s) => s.record_publish_pass(graph, color_target),
        }
    }

    fn on_frame_submitted(&mut self, frame_number: u64) {
        match self {
            Self::Readback(s) => s.on_frame_submitted(frame_number),
            Self::SharedSurface(s) => s.on_frame_submitted(frame_number),
        }
    }

    fn poll_latest_image(
        &mut self,
        engine: &GraphicsEngine,
    ) -> RhiResult<Option<Arc<RenderImage>>> {
        match self {
            Self::Readback(s) => s.poll_latest_image(engine),
            Self::SharedSurface(s) => s.poll_latest_image(engine),
        }
    }

    fn retire(&mut self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        match self {
            Self::Readback(s) => s.retire(engine),
            Self::SharedSurface(s) => s.retire(engine),
        }
    }
}
