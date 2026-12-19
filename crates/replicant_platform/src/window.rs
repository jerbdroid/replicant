use std::fmt;
use std::marker::PhantomData;

use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
    RawWindowHandle, WindowHandle,
};

/// Lightweight generational window identifier (`Send + Sync + 'static`).
///
/// Safe to store inside `cerberus` ECS components, resources, and event channels.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct WindowId {
    index: u32,
    generation: u32,
}

impl WindowId {
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    pub const fn index(self) -> u32 {
        self.index
    }

    pub const fn generation(self) -> u32 {
        self.generation
    }
}

impl fmt::Debug for WindowId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "WindowId({}:v{})", self.index, self.generation)
    }
}

/// DPI-independent logical coordinates used for UI layout and window sizing requests.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogicalSize {
    pub width: f32,
    pub height: f32,
}

impl LogicalSize {
    pub const fn new(width: f32, height: f32) -> Self {
        Self { width, height }
    }

    pub fn to_physical(self, scale_factor: f64) -> PhysicalExtent {
        let width = ((self.width as f64) * scale_factor).round().max(0.0) as u32;
        let height = ((self.height as f64) * scale_factor).round().max(0.0) as u32;
        PhysicalExtent { width, height }
    }
}

/// Backing pixel dimensions used by GPU surfaces, swapchains, and viewports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PhysicalExtent {
    pub width: u32,
    pub height: u32,
}

impl PhysicalExtent {
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    /// Returns `true` when minimized or collapsed to zero pixels on either axis.
    pub const fn is_zero_area(self) -> bool {
        self.width == 0 || self.height == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WindowMode {
    #[default]
    Windowed,
    BorderlessFullscreen,
    ExclusiveFullscreen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CursorMode {
    #[default]
    Normal,
    Confined,
    LockedHidden,
}

/// Creation descriptor for an OS or headless window.
#[derive(Debug, Clone)]
pub struct WindowDesc {
    pub title: String,
    pub logical_size: LogicalSize,
    pub resizable: bool,
    pub decorated: bool,
    pub visible: bool,
    pub mode: WindowMode,
}

impl Default for WindowDesc {
    fn default() -> Self {
        Self {
            title: "Replicant".to_string(),
            logical_size: LogicalSize::new(1280.0, 720.0),
            resizable: true,
            decorated: true,
            visible: true,
            mode: WindowMode::Windowed,
        }
    }
}

/// Lifetime-bound OS display & window descriptor passed across the RHI surface bridge.
///
/// The `'a` borrow ties the raw OS handles (`HWND`, `NSView`, `wl_surface`) to the owning
/// platform window so surface creation cannot outlive a destroyed window.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceTarget<'a> {
    pub raw_display: RawDisplayHandle,
    pub raw_window: RawWindowHandle,
    pub physical_extent: PhysicalExtent,
    pub scale_factor: f64,
    _lifetime: PhantomData<&'a ()>,
}

impl<'a> SurfaceTarget<'a> {
    /// Constructs a `SurfaceTarget` bound to borrow `'a`.
    pub fn from_raw(
        raw_display: RawDisplayHandle,
        raw_window: RawWindowHandle,
        physical_extent: PhysicalExtent,
        scale_factor: f64,
    ) -> Self {
        Self {
            raw_display,
            raw_window,
            physical_extent,
            scale_factor,
            _lifetime: PhantomData,
        }
    }
}

impl HasDisplayHandle for SurfaceTarget<'_> {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        // SAFETY: `SurfaceTarget<'a>` borrows the live OS display/window from `Platform`.
        Ok(unsafe { DisplayHandle::borrow_raw(self.raw_display) })
    }
}

impl HasWindowHandle for SurfaceTarget<'_> {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        // SAFETY: `SurfaceTarget<'a>` borrows the live OS window handle from `Platform`.
        Ok(unsafe { WindowHandle::borrow_raw(self.raw_window) })
    }
}
