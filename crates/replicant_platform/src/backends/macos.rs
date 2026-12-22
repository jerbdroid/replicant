use crate::PlatformBackendKind;
use crate::error::{PlatformError, PlatformResult};
use crate::event::{PlatformEvents, PumpStatus};
use crate::window::{CursorMode, PhysicalExtent, SurfaceTarget, WindowDesc, WindowId};

/// Direct macOS AppKit backend scaffold (`NSApplication::nextEventMatchingMask:` non-hijacking pump + `NSWindow`/`NSView`).
pub struct AppKitPlatform {
    _private: (),
}

impl AppKitPlatform {
    pub fn new() -> PlatformResult<Self> {
        if !cfg!(target_vendor = "apple") {
            return Err(PlatformError::BackendUnsupportedOnOs {
                backend: PlatformBackendKind::AppKit,
                os: std::env::consts::OS,
            });
        }
        Err(PlatformError::BackendNotImplemented {
            backend: PlatformBackendKind::AppKit,
            detail: "wire `objc2-app-kit` NSApplication nextEventMatchingMask pump + CAMetalLayer NSView",
        })
    }

    pub fn create_window(&mut self, _desc: &WindowDesc) -> PlatformResult<WindowId> {
        Err(PlatformError::BackendNotImplemented {
            backend: PlatformBackendKind::AppKit,
            detail: "NSWindow creation pending",
        })
    }

    pub fn destroy_window(&mut self, _id: WindowId) -> PlatformResult<()> {
        Err(PlatformError::InvalidWindowId)
    }

    pub fn active_window_count(&self) -> usize {
        0
    }

    pub fn set_window_title(&mut self, _id: WindowId, _title: &str) -> PlatformResult<()> {
        Err(PlatformError::InvalidWindowId)
    }

    pub fn set_cursor_mode(&mut self, _id: WindowId, _mode: CursorMode) -> PlatformResult<()> {
        Err(PlatformError::InvalidWindowId)
    }

    pub fn window_extent(&self, _id: WindowId) -> PlatformResult<PhysicalExtent> {
        Err(PlatformError::InvalidWindowId)
    }

    pub fn window_scale_factor(&self, _id: WindowId) -> PlatformResult<f64> {
        Err(PlatformError::InvalidWindowId)
    }

    pub fn surface_target(&self, _id: WindowId) -> PlatformResult<SurfaceTarget<'_>> {
        Err(PlatformError::InvalidWindowId)
    }

    pub fn request_exit(&mut self, _exit_code: i32) {}

    pub fn set_gamepad_rumble(
        &mut self,
        _gamepad_id: u32,
        _low_frequency: f32,
        _high_frequency: f32,
    ) -> PlatformResult<()> {
        Err(PlatformError::BackendNotImplemented {
            backend: PlatformBackendKind::AppKit,
            detail: "gamepad rumble is not implemented on AppKit backend",
        })
    }

    pub fn pump_events(&mut self, _out_events: &mut PlatformEvents) -> PumpStatus {
        PumpStatus::ExitRequested { exit_code: 0 }
    }
}
