pub mod headless;
pub mod linux;
pub mod macos;
#[cfg(target_os = "windows")]
pub mod win32;
#[cfg(target_os = "windows")]
pub(crate) mod win32_hid;
#[cfg(target_os = "windows")]
pub(crate) mod win32_xinput;

use crate::PlatformBackendKind;
use crate::error::{PlatformError, PlatformResult};
use crate::event::{InputEvent, PlatformEvents, PumpStatus, WindowEvent};
use crate::window::{CursorMode, PhysicalExtent, SurfaceTarget, WindowDesc, WindowId};

pub(crate) enum BackendPlatform {
    #[cfg(target_os = "windows")]
    Win32(win32::Win32Platform),
    AppKit(macos::AppKitPlatform),
    Wayland(linux::LinuxPlatform),
    X11(linux::LinuxPlatform),
    Headless(headless::HeadlessPlatform),
}

impl BackendPlatform {
    pub fn new(kind: PlatformBackendKind) -> PlatformResult<Self> {
        match kind {
            PlatformBackendKind::Win32 => {
                #[cfg(target_os = "windows")]
                {
                    win32::Win32Platform::new().map(Self::Win32)
                }
                #[cfg(not(target_os = "windows"))]
                {
                    Err(PlatformError::BackendUnsupportedOnOs {
                        backend: PlatformBackendKind::Win32,
                        os: std::env::consts::OS,
                    })
                }
            }
            PlatformBackendKind::AppKit => macos::AppKitPlatform::new().map(Self::AppKit),
            PlatformBackendKind::Wayland => {
                linux::LinuxPlatform::new(PlatformBackendKind::Wayland).map(Self::Wayland)
            }
            PlatformBackendKind::X11 => {
                linux::LinuxPlatform::new(PlatformBackendKind::X11).map(Self::X11)
            }
            PlatformBackendKind::Headless => Ok(Self::Headless(headless::HeadlessPlatform::new())),
        }
    }

    pub fn kind(&self) -> PlatformBackendKind {
        match self {
            #[cfg(target_os = "windows")]
            Self::Win32(_) => PlatformBackendKind::Win32,
            Self::AppKit(_) => PlatformBackendKind::AppKit,
            Self::Wayland(_) => PlatformBackendKind::Wayland,
            Self::X11(_) => PlatformBackendKind::X11,
            Self::Headless(_) => PlatformBackendKind::Headless,
        }
    }

    pub fn create_window(&mut self, desc: &WindowDesc) -> PlatformResult<WindowId> {
        match self {
            #[cfg(target_os = "windows")]
            Self::Win32(p) => p.create_window(desc),
            Self::AppKit(p) => p.create_window(desc),
            Self::Wayland(p) | Self::X11(p) => p.create_window(desc),
            Self::Headless(p) => p.create_window(desc),
        }
    }

    pub fn destroy_window(&mut self, id: WindowId) -> PlatformResult<()> {
        match self {
            #[cfg(target_os = "windows")]
            Self::Win32(p) => p.destroy_window(id),
            Self::AppKit(p) => p.destroy_window(id),
            Self::Wayland(p) | Self::X11(p) => p.destroy_window(id),
            Self::Headless(p) => p.destroy_window(id),
        }
    }

    pub fn active_window_count(&self) -> usize {
        match self {
            #[cfg(target_os = "windows")]
            Self::Win32(p) => p.active_window_count(),
            Self::AppKit(p) => p.active_window_count(),
            Self::Wayland(p) | Self::X11(p) => p.active_window_count(),
            Self::Headless(p) => p.active_window_count(),
        }
    }

    pub fn set_window_title(&mut self, id: WindowId, title: &str) -> PlatformResult<()> {
        match self {
            #[cfg(target_os = "windows")]
            Self::Win32(p) => p.set_window_title(id, title),
            Self::AppKit(p) => p.set_window_title(id, title),
            Self::Wayland(p) | Self::X11(p) => p.set_window_title(id, title),
            Self::Headless(p) => p.set_window_title(id, title),
        }
    }

    pub fn set_cursor_mode(&mut self, id: WindowId, mode: CursorMode) -> PlatformResult<()> {
        match self {
            #[cfg(target_os = "windows")]
            Self::Win32(p) => p.set_cursor_mode(id, mode),
            Self::AppKit(p) => p.set_cursor_mode(id, mode),
            Self::Wayland(p) | Self::X11(p) => p.set_cursor_mode(id, mode),
            Self::Headless(p) => p.set_cursor_mode(id, mode),
        }
    }

    pub fn window_extent(&self, id: WindowId) -> PlatformResult<PhysicalExtent> {
        match self {
            #[cfg(target_os = "windows")]
            Self::Win32(p) => p.window_extent(id),
            Self::AppKit(p) => p.window_extent(id),
            Self::Wayland(p) | Self::X11(p) => p.window_extent(id),
            Self::Headless(p) => p.window_extent(id),
        }
    }

    pub fn window_scale_factor(&self, id: WindowId) -> PlatformResult<f64> {
        match self {
            #[cfg(target_os = "windows")]
            Self::Win32(p) => p.window_scale_factor(id),
            Self::AppKit(p) => p.window_scale_factor(id),
            Self::Wayland(p) | Self::X11(p) => p.window_scale_factor(id),
            Self::Headless(p) => p.window_scale_factor(id),
        }
    }

    pub fn surface_target(&self, id: WindowId) -> PlatformResult<SurfaceTarget<'_>> {
        match self {
            #[cfg(target_os = "windows")]
            Self::Win32(p) => p.surface_target(id),
            Self::AppKit(p) => p.surface_target(id),
            Self::Wayland(p) | Self::X11(p) => p.surface_target(id),
            Self::Headless(p) => p.surface_target(id),
        }
    }

    pub fn request_exit(&mut self, exit_code: i32) {
        match self {
            #[cfg(target_os = "windows")]
            Self::Win32(p) => p.request_exit(exit_code),
            Self::AppKit(p) => p.request_exit(exit_code),
            Self::Wayland(p) | Self::X11(p) => p.request_exit(exit_code),
            Self::Headless(p) => p.request_exit(exit_code),
        }
    }

    pub fn set_gamepad_rumble(
        &mut self,
        gamepad_id: u32,
        low_frequency: f32,
        high_frequency: f32,
    ) -> PlatformResult<()> {
        match self {
            #[cfg(target_os = "windows")]
            Self::Win32(p) => p.set_gamepad_rumble(gamepad_id, low_frequency, high_frequency),
            Self::AppKit(p) => p.set_gamepad_rumble(gamepad_id, low_frequency, high_frequency),
            Self::Wayland(p) | Self::X11(p) => {
                p.set_gamepad_rumble(gamepad_id, low_frequency, high_frequency)
            }
            Self::Headless(p) => p.set_gamepad_rumble(gamepad_id, low_frequency, high_frequency),
        }
    }

    pub fn pump_events(&mut self, out_events: &mut PlatformEvents) -> PumpStatus {
        match self {
            #[cfg(target_os = "windows")]
            Self::Win32(p) => p.pump_events(out_events),
            Self::AppKit(p) => p.pump_events(out_events),
            Self::Wayland(p) | Self::X11(p) => p.pump_events(out_events),
            Self::Headless(p) => p.pump_events(out_events),
        }
    }

    pub fn inject_headless_resize(
        &mut self,
        id: WindowId,
        extent: PhysicalExtent,
    ) -> PlatformResult<()> {
        match self {
            Self::Headless(p) => p.inject_window_resize(id, extent),
            _ => Err(PlatformError::BackendNotImplemented {
                backend: self.kind(),
                detail: "synthetic event injection is only available on Headless backend",
            }),
        }
    }

    pub fn inject_headless_window_event(&mut self, event: WindowEvent) -> PlatformResult<()> {
        match self {
            Self::Headless(p) => {
                p.inject_window_event(event);
                Ok(())
            }
            _ => Err(PlatformError::BackendNotImplemented {
                backend: self.kind(),
                detail: "synthetic event injection is only available on Headless backend",
            }),
        }
    }

    pub fn inject_headless_input_event(&mut self, event: InputEvent) -> PlatformResult<()> {
        match self {
            Self::Headless(p) => {
                p.inject_input_event(event);
                Ok(())
            }
            _ => Err(PlatformError::BackendNotImplemented {
                backend: self.kind(),
                detail: "synthetic event injection is only available on Headless backend",
            }),
        }
    }
}
