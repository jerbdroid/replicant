//! Direct Per-OS Platform Abstraction Layer for Replicant.
//!
//! Provides:
//! 1. **Windowing System Abstraction** (`WindowId`, `WindowDesc`, HiDPI `LogicalSize` vs `PhysicalExtent`).
//! 2. **Surface Bridge** (`SurfaceTarget<'_>` yielding `raw-window-handle` descriptors without coupling to `replicant_rhi`).
//! 3. **Engine-Owned Event Pump & Input System** (`Platform::pump_events`, `PlatformEvents`, `InputState`, `ActionMap`,
//!    and `GamepadState` stub), where all event and state types are `Send + Sync + 'static` for zero-allocation
//!    integration with `cerberus` (`Events<E>::drain_from` and `Res<InputState>`).

mod backends;
pub mod error;
pub mod event;
pub mod input;
pub mod window;

use std::fmt;

pub use error::{PlatformError, PlatformResult};
pub use event::{InputEvent, PlatformEvents, PumpStatus, WindowEvent};
pub use input::{
    ACTION_MAP_SCHEMA_VERSION, ActionMap, ActionMapDocument, Axis1DSource, Axis2DSource,
    ButtonState, GamepadAxis, GamepadButton, GamepadState, InputBinding, InputState, KeyCode,
    MouseButton,
};
pub use window::{
    CursorMode, LogicalSize, PhysicalExtent, SurfaceTarget, WindowDesc, WindowId, WindowMode,
};

use backends::BackendPlatform;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlatformBackendKind {
    Win32,
    AppKit,
    Wayland,
    X11,
    Headless,
}

impl PlatformBackendKind {
    pub const fn native_for_current_os() -> Self {
        if cfg!(target_os = "windows") {
            Self::Win32
        } else if cfg!(target_vendor = "apple") {
            Self::AppKit
        } else {
            Self::Wayland
        }
    }
}

impl fmt::Display for PlatformBackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Win32 => f.write_str("Win32"),
            Self::AppKit => f.write_str("AppKit"),
            Self::Wayland => f.write_str("Wayland"),
            Self::X11 => f.write_str("X11"),
            Self::Headless => f.write_str("Headless"),
        }
    }
}

/// Standalone cross-platform gamepad poller for hosts that own their own window/event loop
/// (such as the GPUI editor).
///
/// On Windows this wraps the XInput backend (`xinput1_4.dll` / `xinput1_3.dll` / `xinput9_1_0.dll`)
/// and emits [`InputEvent::GamepadConnected`], [`InputEvent::GamepadDisconnected`],
/// [`InputEvent::GamepadButton`], and [`InputEvent::GamepadAxis`] events without requiring a
/// [`Platform`]-owned window handle. On other platforms it is a harmless no-op stub.
pub struct GamepadPoller {
    #[cfg(target_os = "windows")]
    inner: backends::win32_xinput::XInputManager,
}

impl Default for GamepadPoller {
    fn default() -> Self {
        Self::new()
    }
}

impl GamepadPoller {
    /// Creates a new gamepad poller and schedules an initial scan of all controller slots.
    pub fn new() -> Self {
        Self {
            #[cfg(target_os = "windows")]
            inner: backends::win32_xinput::XInputManager::new(),
        }
    }

    /// Requests an immediate rescan of all controller slots on the next [`poll`](Self::poll) call.
    pub fn request_rescan(&mut self) {
        #[cfg(target_os = "windows")]
        self.inner.request_rescan();
    }

    /// Notifies the poller of host window focus changes (resets cached inputs on focus loss).
    pub fn on_focus_changed(&mut self, focused: bool) {
        #[cfg(target_os = "windows")]
        self.inner.on_focus_changed(focused);
    }

    /// Polls connected gamepads and appends any new [`InputEvent`]s to `out_events`.
    pub fn poll(&mut self, out_events: &mut Vec<InputEvent>) {
        #[cfg(target_os = "windows")]
        self.inner.poll(out_events);
        #[cfg(not(target_os = "windows"))]
        let _ = out_events;
    }

    /// Sets gamepad vibration motors (`low_frequency` and `high_frequency` clamped to `[0.0, 1.0]`).
    pub fn set_rumble(&self, gamepad_id: u32, low_frequency: f32, high_frequency: f32) -> bool {
        #[cfg(target_os = "windows")]
        {
            self.inner
                .set_rumble(gamepad_id, low_frequency, high_frequency)
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (gamepad_id, low_frequency, high_frequency);
            false
        }
    }
}

/// Main-thread OS windowing and non-blocking event pump controller.
///
/// Unlike callback-hijacking toolkits (`winit`), `Platform` lets the engine own the outer
/// frame loop (`pump_events` -> `cerberus::Schedule::run` -> `GraphicsEngine` render & present).
pub struct Platform {
    inner: BackendPlatform,
}

impl Platform {
    /// Initializes the native OS windowing backend (`Win32` on Windows, `AppKit` on macOS, `Wayland` on Linux).
    pub fn new_native() -> PlatformResult<Self> {
        Self::with_backend(PlatformBackendKind::native_for_current_os())
    }

    /// Initializes the deterministic `Headless` backend for tests and headless servers.
    pub fn new_headless() -> Self {
        Self {
            inner: BackendPlatform::new(PlatformBackendKind::Headless)
                .expect("headless backend is infallible"),
        }
    }

    /// Initializes a specific `PlatformBackendKind`.
    pub fn with_backend(kind: PlatformBackendKind) -> PlatformResult<Self> {
        Ok(Self {
            inner: BackendPlatform::new(kind)?,
        })
    }

    pub fn backend_kind(&self) -> PlatformBackendKind {
        self.inner.kind()
    }

    pub fn create_window(&mut self, desc: &WindowDesc) -> PlatformResult<WindowId> {
        self.inner.create_window(desc)
    }

    pub fn destroy_window(&mut self, id: WindowId) -> PlatformResult<()> {
        self.inner.destroy_window(id)
    }

    pub fn active_window_count(&self) -> usize {
        self.inner.active_window_count()
    }

    pub fn set_window_title(&mut self, id: WindowId, title: &str) -> PlatformResult<()> {
        self.inner.set_window_title(id, title)
    }

    pub fn set_cursor_mode(&mut self, id: WindowId, mode: CursorMode) -> PlatformResult<()> {
        self.inner.set_cursor_mode(id, mode)
    }

    pub fn window_extent(&self, id: WindowId) -> PlatformResult<PhysicalExtent> {
        self.inner.window_extent(id)
    }

    pub fn window_scale_factor(&self, id: WindowId) -> PlatformResult<f64> {
        self.inner.window_scale_factor(id)
    }

    /// Borrows the OS display & window handles needed to create an RHI presentation surface.
    pub fn surface_target(&self, id: WindowId) -> PlatformResult<SurfaceTarget<'_>> {
        self.inner.surface_target(id)
    }

    pub fn request_exit(&mut self, exit_code: i32) {
        self.inner.request_exit(exit_code);
    }

    /// Sets gamepad vibration motors (`low_frequency` and `high_frequency` clamped to `[0.0, 1.0]`).
    pub fn set_gamepad_rumble(
        &mut self,
        gamepad_id: u32,
        low_frequency: f32,
        high_frequency: f32,
    ) -> PlatformResult<()> {
        self.inner.set_gamepad_rumble(
            gamepad_id,
            low_frequency.clamp(0.0, 1.0),
            high_frequency.clamp(0.0, 1.0),
        )
    }

    /// Non-blocking OS message pump for an engine-owned main loop.
    ///
    /// Advances `input_state.begin_frame()`, drains pending OS events into `out_events`
    /// (preserving `Vec` capacities for zero-allocation `cerberus::events::Events::drain_from`),
    /// and folds input & focus transitions into `input_state`.
    pub fn pump_events(
        &mut self,
        input_state: &mut InputState,
        out_events: &mut PlatformEvents,
    ) -> PumpStatus {
        input_state.begin_frame();
        out_events.clear();

        let status = self.inner.pump_events(out_events);

        for win_event in &out_events.window_events {
            if let WindowEvent::Focused { focused: false, .. } = win_event {
                input_state.release_all_held();
            }
        }

        for input_event in &out_events.input_events {
            input_state.apply_event(input_event);
        }

        status
    }

    pub fn inject_headless_resize(
        &mut self,
        id: WindowId,
        extent: PhysicalExtent,
    ) -> PlatformResult<()> {
        self.inner.inject_headless_resize(id, extent)
    }

    pub fn inject_headless_window_event(&mut self, event: WindowEvent) -> PlatformResult<()> {
        self.inner.inject_headless_window_event(event)
    }

    pub fn inject_headless_input_event(&mut self, event: InputEvent) -> PlatformResult<()> {
        self.inner.inject_headless_input_event(event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_pump_tracks_window_lifecycle_and_input_state() {
        let mut platform = Platform::new_headless();
        let mut input = InputState::new();
        let mut events = PlatformEvents::new();

        let win = platform.create_window(&WindowDesc::default()).unwrap();
        assert_eq!(platform.active_window_count(), 1);
        assert_eq!(
            platform.window_extent(win).unwrap(),
            PhysicalExtent::new(1280, 720)
        );

        platform
            .inject_headless_resize(win, PhysicalExtent::new(1920, 1080))
            .unwrap();
        platform
            .inject_headless_input_event(InputEvent::Key {
                window: win,
                physical_key: KeyCode::KeyD,
                pressed: true,
                repeat: false,
            })
            .unwrap();

        let status = platform.pump_events(&mut input, &mut events);
        assert_eq!(status, PumpStatus::Running { events_dispatched: 3 });
        assert_eq!(events.window_events.len(), 2); // Created + Resized
        assert_eq!(events.input_events.len(), 1);
        assert!(input.is_key_just_pressed(KeyCode::KeyD));
        assert_eq!(
            platform.window_extent(win).unwrap(),
            PhysicalExtent::new(1920, 1080)
        );

        // Simulate focus loss releasing held keys.
        platform
            .inject_headless_window_event(WindowEvent::Focused {
                window: win,
                focused: false,
            })
            .unwrap();
        platform.pump_events(&mut input, &mut events);
        assert!(!input.is_key_down(KeyCode::KeyD));

        platform.destroy_window(win).unwrap();
        assert_eq!(platform.active_window_count(), 0);
        assert_eq!(
            platform.window_extent(win),
            Err(PlatformError::InvalidWindowId)
        );
    }

    #[test]
    fn headless_pump_handles_gamepad_lifecycle_focus_loss_and_rumble() {
        let mut platform = Platform::new_headless();
        let mut input = InputState::new();
        let mut events = PlatformEvents::new();

        let win = platform.create_window(&WindowDesc::default()).unwrap();
        platform
            .inject_headless_input_event(InputEvent::GamepadConnected { gamepad_id: 0 })
            .unwrap();
        platform
            .inject_headless_input_event(InputEvent::GamepadButton {
                gamepad_id: 0,
                button: GamepadButton::South,
                pressed: true,
            })
            .unwrap();
        platform
            .inject_headless_input_event(InputEvent::GamepadAxis {
                gamepad_id: 0,
                axis: GamepadAxis::LeftStickY,
                value: 0.75,
            })
            .unwrap();

        platform.pump_events(&mut input, &mut events);
        let pad = input.gamepad(0).expect("gamepad 0 must exist");
        assert!(pad.connected);
        assert!(pad.is_button_just_pressed(GamepadButton::South));
        assert!(pad.left_stick()[1] > 0.5);
        platform.set_gamepad_rumble(0, 0.5, 0.25).unwrap();

        // Focus loss releases held gamepad buttons and zeroes sticks.
        platform
            .inject_headless_window_event(WindowEvent::Focused {
                window: win,
                focused: false,
            })
            .unwrap();
        platform.pump_events(&mut input, &mut events);
        let pad = input.gamepad(0).unwrap();
        assert!(!pad.is_button_down(GamepadButton::South));
        assert_eq!(pad.left_stick(), [0.0, 0.0]);
    }
}
