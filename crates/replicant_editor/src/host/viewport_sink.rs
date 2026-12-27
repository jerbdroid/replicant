//! Offscreen viewport frame transport from Replicant's GPU device into GPUI.
//!
//! Provides two implementations behind [`ViewportFrameSink`]:
//! - [`ReadbackFrameSink`]: Portable 3-slot ring-buffered CPU readback (`Bgra8Unorm` ->
//!   `GpuToCpu` transfer pass -> [`gpui::RenderImage`]). Works across Vulkan, DX12, and Metal.
//! - [`SharedSurfaceFrameSink`]: Zero-copy GPU interop sink (Windows D3D11 `SHARED_NTHANDLE` ->
//!   Vulkan `VK_KHR_external_memory_win32` -> GPUI `D3D11Renderer::draw_surfaces`).
//!   Automatically falls back to [`ReadbackFrameSink`] when external-memory interop is
//!   unavailable on the active OS/GPU backend.

use std::sync::Arc;

use gpui::RenderImage;
use image::{Frame, RgbaImage};
use replicant::gfx::{GraphTexture, GraphicsEngine, RenderGraph, ResourceState, RhiResult};
use replicant::rhi::{
    Backend, BufferDesc, BufferId, BufferTextureCopy, BufferUsage, MemoryLocation, TextureDesc,
    TextureDimension, TextureFormat, TextureId, TextureUsage,
};

/// Frame payload delivered from a [`ViewportFrameSink`] to GPUI's `ViewportPanel`.
#[derive(Clone)]
pub enum ViewportFrame {
    /// CPU-backed BGRA/RGBA image rendered via `gpui::img(...)`.
    Image(Arc<RenderImage>),
    /// Zero-copy Windows DXGI/D3D11 shared texture rendered via `gpui::surface(...)`.
    #[cfg(target_os = "windows")]
    SharedSurface(gpui::Win32SharedSurface),
}

impl ViewportFrame {
    /// Returns the CPU-backed [`RenderImage`] if this frame came from [`ReadbackFrameSink`].
    #[must_use]
    pub fn as_image(&self) -> Option<Arc<RenderImage>> {
        match self {
            Self::Image(img) => Some(Arc::clone(img)),
            #[cfg(target_os = "windows")]
            Self::SharedSurface(_) => None,
        }
    }
}

/// Requested viewport presentation transport mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewportSinkKind {
    /// Portable ring-buffered GPU-to-CPU readback into `gpui::RenderImage`.
    #[default]
    Readback,
    /// Attempt zero-copy native shared-surface interop, falling back to `Readback` if unavailable.
    SharedSurface,
}

impl ViewportSinkKind {
    /// Resolves the default sink kind for the current OS, honoring the optional
    /// `REPLICANT_VIEWPORT_SINK=readback|shared` environment override.
    #[must_use]
    pub fn from_env_or_default() -> Self {
        if let Ok(val) = std::env::var("REPLICANT_VIEWPORT_SINK") {
            match val.trim().to_ascii_lowercase().as_str() {
                "readback" | "cpu" => return Self::Readback,
                "shared" | "shared_surface" | "zerocopy" | "zero_copy" => {
                    return Self::SharedSurface;
                }
                _ => {}
            }
        }
        #[cfg(target_os = "windows")]
        {
            Self::SharedSurface
        }
        #[cfg(not(target_os = "windows"))]
        {
            Self::Readback
        }
    }
}

/// Platform capability report for zero-copy GPU surface sharing with GPUI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedSurfaceCapabilities {
    pub backend: Backend,
    pub zero_copy_supported: bool,
    pub mechanism: &'static str,
}

impl SharedSurfaceCapabilities {
    /// Probes static OS + backend capability without a live [`GraphicsEngine`].
    #[must_use]
    pub fn probe(backend: Backend) -> Self {
        let mechanism = Self::mechanism_for(backend);
        Self {
            backend,
            zero_copy_supported: false,
            mechanism,
        }
    }

    /// Probes whether the active [`GraphicsEngine`] + OS can share a zero-copy texture
    /// directly with GPUI's native compositor.
    #[must_use]
    pub fn probe_engine(engine: &GraphicsEngine) -> Self {
        let backend = engine.active_backend();
        let mechanism = Self::mechanism_for(backend);
        let zero_copy_supported = cfg!(target_os = "windows")
            && backend == Backend::Vulkan
            && engine.supports_external_memory_win32()
            && engine.adapter_luid().is_some();
        Self {
            backend,
            zero_copy_supported,
            mechanism,
        }
    }

    fn mechanism_for(backend: Backend) -> &'static str {
        match (std::env::consts::OS, backend) {
            ("windows", Backend::Vulkan) => "VK_KHR_external_memory_win32 <-> DXGI/D3D11",
            ("windows", Backend::Dx12) => "ID3D12Device::OpenSharedHandle <-> D3D11",
            ("macos", Backend::Metal) => "IOSurface -> CVPixelBuffer -> gpui::surface",
            ("linux", Backend::Vulkan) => "VK_KHR_external_memory_fd (DMA-BUF) -> Blade",
            _ => "Unsupported OS/Backend pair",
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

    /// Appends any post-render copy/resolve/barrier needed to publish `color_target` into the sink.
    fn record_publish_pass(&mut self, graph: &mut RenderGraph, color_target: GraphTexture);

    /// Queues any per-frame GPU-to-GPU external synchronization (e.g. shared timeline fence signal)
    /// on `engine` immediately prior to `GraphicsEngine::execute_frame`.
    fn prepare_frame_sync(&mut self, _engine: &mut GraphicsEngine) {}

    /// Records the timeline frame number returned by `GraphicsEngine::execute_frame`.
    fn on_frame_submitted(&mut self, frame_number: u64);

    /// Polls for the newest completed frame and returns it as a [`ViewportFrame`].
    fn poll_latest_frame(&mut self, engine: &GraphicsEngine) -> RhiResult<Option<ViewportFrame>>;

    /// Convenience helper returning the newest completed CPU-backed [`RenderImage`], if any.
    fn poll_latest_image(
        &mut self,
        engine: &GraphicsEngine,
    ) -> RhiResult<Option<Arc<RenderImage>>> {
        Ok(self.poll_latest_frame(engine)?.and_then(|f| f.as_image()))
    }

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

    fn poll_latest_frame(&mut self, engine: &GraphicsEngine) -> RhiResult<Option<ViewportFrame>> {
        if self.slots.is_empty() {
            return Ok(self.latest_image.clone().map(ViewportFrame::Image));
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

        Ok(self.latest_image.clone().map(ViewportFrame::Image))
    }

    fn retire(&mut self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        self.release_resources(engine)?;
        self.latest_image = None;
        Ok(())
    }
}

#[cfg(target_os = "windows")]
mod win32_shared {
    use std::sync::atomic::{AtomicU64, Ordering};

    use replicant::gfx::{GraphicsEngine, RhiResult};
    use replicant::rhi::{
        ExternalSemaphoreHandle, ExternalTextureHandle, FenceId, TextureDesc, TextureDimension,
        TextureFormat, TextureId, TextureUsage,
    };
    use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, HANDLE, HMODULE, LUID};
    use windows::Win32::Graphics::Direct3D::{
        D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
    };
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
        D3D11_FENCE_FLAG_SHARED, D3D11_RESOURCE_MISC_SHARED, D3D11_RESOURCE_MISC_SHARED_NTHANDLE,
        D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11CreateDevice,
        ID3D11Device, ID3D11Device5, ID3D11Fence, ID3D11Texture2D,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_SHARED_RESOURCE_READ, DXGI_SHARED_RESOURCE_WRITE, IDXGIFactory1,
        IDXGIResource1,
    };
    use windows::core::Interface;

    const SHARED_RING_LEN: usize = 2;
    const RETIRE_DELAY_FRAMES: u64 = 3;

    static NEXT_SURFACE_ID: AtomicU64 = AtomicU64::new(1);

    struct OwnedWin32Handle(HANDLE);

    impl OwnedWin32Handle {
        #[inline]
        fn as_isize(&self) -> isize {
            self.0.0 as isize
        }
    }

    impl Drop for OwnedWin32Handle {
        fn drop(&mut self) {
            if !self.0.is_invalid() {
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    struct SharedSlot {
        surface_id: u64,
        _d3d_texture: ID3D11Texture2D,
        nt_handle: OwnedWin32Handle,
        vk_texture: TextureId,
        width: u32,
        height: u32,
        submitted_frame: u64,
        fence_signal_value: u64,
    }

    struct SharedTimelineFence {
        _d3d_fence: ID3D11Fence,
        nt_handle: OwnedWin32Handle,
        vk_fence: FenceId,
        next_value: u64,
    }

    struct RetiredSlot {
        retire_after_frame: u64,
        _d3d_texture: ID3D11Texture2D,
        _nt_handle: OwnedWin32Handle,
    }

    pub(super) struct Win32SharedSurfacePool {
        d3d_device: ID3D11Device,
        format: TextureFormat,
        dimensions: (u32, u32),
        slots: Vec<SharedSlot>,
        retired: Vec<RetiredSlot>,
        shared_fence: Option<SharedTimelineFence>,
        fence_init_attempted: bool,
        next_slot: usize,
        last_submitted_frame: u64,
        latest_surface: Option<gpui::Win32SharedSurface>,
    }

    fn luid_to_bytes(luid: LUID) -> [u8; 8] {
        let mut out = [0u8; 8];
        out[..4].copy_from_slice(&luid.LowPart.to_le_bytes());
        out[4..].copy_from_slice(&luid.HighPart.to_le_bytes());
        out
    }

    impl Win32SharedSurfacePool {
        pub(super) fn new(format: TextureFormat, adapter_luid: [u8; 8]) -> Result<Self, String> {
            if format != TextureFormat::Bgra8Unorm {
                return Err(format!(
                    "Win32SharedSurfacePool requires Bgra8Unorm (got {format:?})"
                ));
            }

            let factory: IDXGIFactory1 =
                unsafe { CreateDXGIFactory1() }.map_err(|e| format!("CreateDXGIFactory1: {e}"))?;

            let mut matching_adapter = None;
            for i in 0..32 {
                let Ok(adapter) = (unsafe { factory.EnumAdapters1(i) }) else {
                    break;
                };
                if let Ok(desc) = unsafe { adapter.GetDesc1() }
                    && luid_to_bytes(desc.AdapterLuid) == adapter_luid
                {
                    matching_adapter = Some(adapter);
                    break;
                }
            }

            let adapter = matching_adapter.ok_or_else(|| {
                format!("No DXGI adapter found matching Vulkan LUID {adapter_luid:02x?}")
            })?;

            let mut d3d_device: Option<ID3D11Device> = None;
            unsafe {
                D3D11CreateDevice(
                    &adapter,
                    D3D_DRIVER_TYPE_UNKNOWN,
                    HMODULE::default(),
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    Some(&[D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0]),
                    D3D11_SDK_VERSION,
                    Some(&mut d3d_device),
                    None,
                    None,
                )
            }
            .map_err(|e| format!("D3D11CreateDevice: {e}"))?;

            let d3d_device = d3d_device.ok_or_else(|| "D3D11CreateDevice returned null".to_string())?;

            Ok(Self {
                d3d_device,
                format,
                dimensions: (0, 0),
                slots: Vec::with_capacity(SHARED_RING_LEN),
                retired: Vec::new(),
                shared_fence: None,
                fence_init_attempted: false,
                next_slot: 0,
                last_submitted_frame: 0,
                latest_surface: None,
            })
        }

        pub(super) fn dimensions(&self) -> (u32, u32) {
            self.dimensions
        }

        pub(super) fn target_format(&self) -> TextureFormat {
            self.format
        }

        pub(super) fn target_texture(&self) -> Option<TextureId> {
            self.slots.get(self.next_slot).map(|s| s.vk_texture)
        }

        fn ensure_shared_fence(&mut self, engine: &mut GraphicsEngine) {
            if self.fence_init_attempted {
                return;
            }
            self.fence_init_attempted = true;
            if !engine.supports_external_semaphore_win32() {
                return;
            }
            let Ok(device5) = self.d3d_device.cast::<ID3D11Device5>() else {
                return;
            };
            let mut d3d_fence: Option<ID3D11Fence> = None;
            if let Err(err) =
                unsafe { device5.CreateFence(0, D3D11_FENCE_FLAG_SHARED, &mut d3d_fence) }
            {
                log::warn!("ID3D11Device5::CreateFence failed ({err}); continuing without GPU timeline fence");
                return;
            }
            let Some(d3d_fence) = d3d_fence else {
                return;
            };
            let nt_handle = match unsafe { d3d_fence.CreateSharedHandle(None, GENERIC_ALL.0, None) }
            {
                Ok(h) => OwnedWin32Handle(h),
                Err(err) => {
                    log::warn!("ID3D11Fence::CreateSharedHandle failed ({err}); continuing without GPU timeline fence");
                    return;
                }
            };
            match engine.import_shared_timeline_fence(
                0,
                ExternalSemaphoreHandle::Win32D3d12FenceNtHandle(nt_handle.as_isize()),
            ) {
                Ok(vk_fence) => {
                    log::info!(
                        "SharedSurfaceFrameSink GPU timeline fence active (VK_KHR_external_semaphore_win32 <-> ID3D11Fence)"
                    );
                    self.shared_fence = Some(SharedTimelineFence {
                        _d3d_fence: d3d_fence,
                        nt_handle,
                        vk_fence,
                        next_value: 0,
                    });
                }
                Err(err) => {
                    log::warn!(
                        "import_shared_timeline_fence failed ({err}); continuing without GPU timeline fence"
                    );
                }
            }
        }

        pub(super) fn prepare_frame_sync(&mut self, engine: &mut GraphicsEngine) {
            self.ensure_shared_fence(engine);
            if let (Some(fence), Some(slot)) =
                (self.shared_fence.as_mut(), self.slots.get_mut(self.next_slot))
            {
                fence.next_value += 1;
                slot.fence_signal_value = fence.next_value;
                engine.queue_next_frame_external_sync(None, Some((fence.vk_fence, fence.next_value)));
            }
        }

        pub(super) fn resize(
            &mut self,
            engine: &mut GraphicsEngine,
            width: u32,
            height: u32,
        ) -> Result<(), String> {
            self.ensure_shared_fence(engine);
            let width = width.max(1);
            let height = height.max(1);
            if self.dimensions == (width, height) && !self.slots.is_empty() {
                return Ok(());
            }

            let mut new_slots: Vec<SharedSlot> = Vec::with_capacity(SHARED_RING_LEN);
            for i in 0..SHARED_RING_LEN {
                let desc = D3D11_TEXTURE2D_DESC {
                    Width: width,
                    Height: height,
                    MipLevels: 1,
                    ArraySize: 1,
                    Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Usage: D3D11_USAGE_DEFAULT,
                    BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0) as u32,
                    CPUAccessFlags: 0,
                    MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0
                        | D3D11_RESOURCE_MISC_SHARED.0) as u32,
                };

                let mut d3d_tex: Option<ID3D11Texture2D> = None;
                unsafe {
                    self.d3d_device
                        .CreateTexture2D(&desc, None, Some(&mut d3d_tex))
                }
                .map_err(|e| format!("CreateTexture2D ({width}x{height}): {e}"))?;
                let d3d_tex = d3d_tex.ok_or_else(|| "CreateTexture2D returned null".to_string())?;

                let dxgi_res: IDXGIResource1 = d3d_tex
                    .cast()
                    .map_err(|e| format!("cast IDXGIResource1: {e}"))?;
                let nt_handle = unsafe {
                    dxgi_res.CreateSharedHandle(
                        None,
                        (DXGI_SHARED_RESOURCE_READ.0 | DXGI_SHARED_RESOURCE_WRITE.0) as u32,
                        None,
                    )
                }
                .map_err(|e| format!("CreateSharedHandle: {e}"))?;
                let nt_handle = OwnedWin32Handle(nt_handle);

                let vk_tex = match engine.import_shared_texture(
                    TextureDesc {
                        label: Some(format!("editor_viewport_shared_{i}")),
                        width,
                        height,
                        depth_or_array_layers: 1,
                        mip_levels: 1,
                        format: self.format,
                        usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
                        dimension: TextureDimension::D2,
                    },
                    ExternalTextureHandle::Win32D3d11NtHandle(nt_handle.as_isize()),
                ) {
                    Ok(id) => id,
                    Err(err) => {
                        for slot in new_slots {
                            let _ = engine.retire_texture(slot.vk_texture);
                        }
                        return Err(format!("import_shared_texture: {err}"));
                    }
                };

                new_slots.push(SharedSlot {
                    surface_id: NEXT_SURFACE_ID.fetch_add(1, Ordering::Relaxed),
                    _d3d_texture: d3d_tex,
                    nt_handle,
                    vk_texture: vk_tex,
                    width,
                    height,
                    submitted_frame: 0,
                    fence_signal_value: 0,
                });
            }

            // Retire previous slots after the new ones are successfully allocated.
            let retire_after = self.last_submitted_frame.saturating_add(RETIRE_DELAY_FRAMES);
            for old in self.slots.drain(..) {
                let _ = engine.retire_texture(old.vk_texture);
                self.retired.push(RetiredSlot {
                    retire_after_frame: retire_after,
                    _d3d_texture: old._d3d_texture,
                    _nt_handle: old.nt_handle,
                });
            }

            self.slots = new_slots;
            self.next_slot = 0;
            self.dimensions = (width, height);
            Ok(())
        }

        pub(super) fn on_frame_submitted(&mut self, frame_number: u64) {
            self.last_submitted_frame = frame_number;
            if !self.slots.is_empty() {
                self.slots[self.next_slot].submitted_frame = frame_number;
                self.next_slot = (self.next_slot + 1) % self.slots.len();
            }
            self.retired
                .retain(|slot| frame_number < slot.retire_after_frame);
        }

        pub(super) fn poll_latest_surface(
            &mut self,
            engine: &GraphicsEngine,
        ) -> RhiResult<Option<gpui::Win32SharedSurface>> {
            if self.slots.is_empty() {
                return Ok(self.latest_surface);
            }
            let completed = engine.completed_frame()?;

            let mut best: Option<&SharedSlot> = None;
            for slot in &self.slots {
                if slot.submitted_frame > 0
                    && slot.submitted_frame <= completed
                    && best.is_none_or(|b| slot.submitted_frame > b.submitted_frame)
                {
                    best = Some(slot);
                }
            }

            if let Some(slot) = best {
                let (fence_nt_handle, fence_wait_value) = match self.shared_fence.as_ref() {
                    Some(fence) if slot.fence_signal_value > 0 => {
                        (fence.nt_handle.as_isize(), slot.fence_signal_value)
                    }
                    _ => (0, 0),
                };
                self.latest_surface = Some(gpui::Win32SharedSurface {
                    id: slot.surface_id,
                    nt_handle: slot.nt_handle.as_isize(),
                    width: slot.width,
                    height: slot.height,
                    fence_nt_handle,
                    fence_wait_value,
                });
            }
            Ok(self.latest_surface)
        }

        pub(super) fn retire(&mut self, engine: &mut GraphicsEngine) -> RhiResult<()> {
            for slot in self.slots.drain(..) {
                engine.retire_texture(slot.vk_texture)?;
            }
            if let Some(fence) = self.shared_fence.take() {
                let _ = engine.destroy_fence(fence.vk_fence);
            }
            self.retired.clear();
            self.latest_surface = None;
            self.next_slot = 0;
            Ok(())
        }
    }
}

/// Zero-copy native shared-surface sink with automatic fallback to [`ReadbackFrameSink`].
pub struct SharedSurfaceFrameSink {
    caps: SharedSurfaceCapabilities,
    #[cfg(target_os = "windows")]
    win32: Option<win32_shared::Win32SharedSurfacePool>,
    fallback: ReadbackFrameSink,
}

impl SharedSurfaceFrameSink {
    /// Creates a `SharedSurfaceFrameSink` without a live [`GraphicsEngine`] (falls back to
    /// [`ReadbackFrameSink`]). Prefer [`Self::new_for_engine`] when a `GraphicsEngine` is available.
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
            #[cfg(target_os = "windows")]
            win32: None,
            fallback: ReadbackFrameSink::new(format),
        }
    }

    /// Creates a `SharedSurfaceFrameSink` bound to `engine`, activating zero-copy GPU sharing
    /// when supported and falling back to [`ReadbackFrameSink`] otherwise.
    #[must_use]
    pub fn new_for_engine(format: TextureFormat, engine: &GraphicsEngine) -> Self {
        let mut caps = SharedSurfaceCapabilities::probe_engine(engine);

        #[cfg(target_os = "windows")]
        let win32 = if caps.zero_copy_supported {
            match engine
                .adapter_luid()
                .ok_or_else(|| "Vulkan adapter LUID unavailable".to_string())
                .and_then(|luid| win32_shared::Win32SharedSurfacePool::new(format, luid))
            {
                Ok(pool) => {
                    log::info!(
                        "SharedSurfaceFrameSink active ({})",
                        caps.mechanism
                    );
                    Some(pool)
                }
                Err(err) => {
                    log::warn!(
                        "SharedSurfaceFrameSink initialization failed ({err}); falling back to ReadbackFrameSink"
                    );
                    caps.zero_copy_supported = false;
                    None
                }
            }
        } else {
            log::info!(
                "SharedSurfaceFrameSink ({}) unavailable on {:?}; using ReadbackFrameSink fallback",
                caps.mechanism,
                caps.backend
            );
            None
        };

        #[cfg(not(target_os = "windows"))]
        if !caps.zero_copy_supported {
            log::info!(
                "SharedSurfaceFrameSink ({}) unavailable on {:?}; using ReadbackFrameSink fallback",
                caps.mechanism,
                caps.backend
            );
        }

        Self {
            caps,
            #[cfg(target_os = "windows")]
            win32,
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
        #[cfg(target_os = "windows")]
        if let Some(pool) = self.win32.as_mut() {
            match pool.resize(engine, width, height) {
                Ok(()) => return Ok(()),
                Err(err) => {
                    log::warn!(
                        "SharedSurfaceFrameSink resize failed ({err}); switching to ReadbackFrameSink fallback"
                    );
                    let _ = pool.retire(engine);
                    self.win32 = None;
                    self.caps.zero_copy_supported = false;
                }
            }
        }
        self.fallback.resize(engine, width, height)
    }

    fn dimensions(&self) -> (u32, u32) {
        #[cfg(target_os = "windows")]
        if let Some(pool) = self.win32.as_ref() {
            return pool.dimensions();
        }
        self.fallback.dimensions()
    }

    fn target_format(&self) -> TextureFormat {
        #[cfg(target_os = "windows")]
        if let Some(pool) = self.win32.as_ref() {
            return pool.target_format();
        }
        self.fallback.target_format()
    }

    fn target_texture(&self) -> Option<TextureId> {
        #[cfg(target_os = "windows")]
        if let Some(pool) = self.win32.as_ref() {
            return pool.target_texture();
        }
        self.fallback.target_texture()
    }

    fn record_publish_pass(&mut self, graph: &mut RenderGraph, color_target: GraphTexture) {
        #[cfg(target_os = "windows")]
        if self.win32.is_some() {
            graph.set_texture_final_state(color_target, ResourceState::ExternalRead);
            return;
        }
        self.fallback.record_publish_pass(graph, color_target);
    }

    fn prepare_frame_sync(&mut self, engine: &mut GraphicsEngine) {
        #[cfg(target_os = "windows")]
        if let Some(pool) = self.win32.as_mut() {
            pool.prepare_frame_sync(engine);
        }
    }

    fn on_frame_submitted(&mut self, frame_number: u64) {
        #[cfg(target_os = "windows")]
        if let Some(pool) = self.win32.as_mut() {
            pool.on_frame_submitted(frame_number);
            return;
        }
        self.fallback.on_frame_submitted(frame_number);
    }

    fn poll_latest_frame(&mut self, engine: &GraphicsEngine) -> RhiResult<Option<ViewportFrame>> {
        #[cfg(target_os = "windows")]
        if let Some(pool) = self.win32.as_mut() {
            return Ok(pool
                .poll_latest_surface(engine)?
                .map(ViewportFrame::SharedSurface));
        }
        self.fallback.poll_latest_frame(engine)
    }

    fn retire(&mut self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        #[cfg(target_os = "windows")]
        if let Some(mut pool) = self.win32.take() {
            pool.retire(engine)?;
        }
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

    #[must_use]
    pub fn new_for_engine(
        kind: ViewportSinkKind,
        format: TextureFormat,
        engine: &GraphicsEngine,
    ) -> Self {
        match kind {
            ViewportSinkKind::Readback => Self::Readback(ReadbackFrameSink::new(format)),
            ViewportSinkKind::SharedSurface => {
                Self::SharedSurface(SharedSurfaceFrameSink::new_for_engine(format, engine))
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

    fn prepare_frame_sync(&mut self, engine: &mut GraphicsEngine) {
        match self {
            Self::Readback(s) => s.prepare_frame_sync(engine),
            Self::SharedSurface(s) => s.prepare_frame_sync(engine),
        }
    }

    fn on_frame_submitted(&mut self, frame_number: u64) {
        match self {
            Self::Readback(s) => s.on_frame_submitted(frame_number),
            Self::SharedSurface(s) => s.on_frame_submitted(frame_number),
        }
    }

    fn poll_latest_frame(&mut self, engine: &GraphicsEngine) -> RhiResult<Option<ViewportFrame>> {
        match self {
            Self::Readback(s) => s.poll_latest_frame(engine),
            Self::SharedSurface(s) => s.poll_latest_frame(engine),
        }
    }

    fn retire(&mut self, engine: &mut GraphicsEngine) -> RhiResult<()> {
        match self {
            Self::Readback(s) => s.retire(engine),
            Self::SharedSurface(s) => s.retire(engine),
        }
    }
}
