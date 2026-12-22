use crate::input::{GamepadAxis, GamepadButton, KeyCode, MouseButton};
use crate::window::{PhysicalExtent, WindowId};

/// Window lifecycle events (`Send + Sync + 'static` for direct `cerberus::events::Events` use).
#[derive(Debug, Clone, PartialEq)]
pub enum WindowEvent {
    Created {
        window: WindowId,
        physical_extent: PhysicalExtent,
        scale_factor: f64,
    },
    Resized {
        window: WindowId,
        physical_extent: PhysicalExtent,
    },
    ScaleFactorChanged {
        window: WindowId,
        scale_factor: f64,
        physical_extent: PhysicalExtent,
    },
    Focused {
        window: WindowId,
        focused: bool,
    },
    RedrawRequested {
        window: WindowId,
    },
    CloseRequested {
        window: WindowId,
    },
    Destroyed {
        window: WindowId,
    },
}

/// Lossless ordered device input stream (`Send + Sync + 'static` for `cerberus::events::Events`).
#[derive(Debug, Clone, PartialEq)]
pub enum InputEvent {
    Key {
        window: WindowId,
        physical_key: KeyCode,
        pressed: bool,
        repeat: bool,
    },
    CharCommitted {
        window: WindowId,
        character: char,
    },
    MouseButton {
        window: WindowId,
        button: MouseButton,
        pressed: bool,
    },
    CursorMoved {
        window: WindowId,
        physical_position: [f32; 2],
        logical_position: [f32; 2],
    },
    /// Unaccelerated hardware mouse motion counts (e.g. Win32 `WM_INPUT` `RAWMOUSE`).
    RawMouseMotion {
        delta: [f32; 2],
    },
    MouseWheel {
        window: WindowId,
        delta: [f32; 2],
    },
    GamepadConnected {
        gamepad_id: u32,
    },
    GamepadDisconnected {
        gamepad_id: u32,
    },
    GamepadButton {
        gamepad_id: u32,
        button: GamepadButton,
        pressed: bool,
    },
    GamepadAxis {
        gamepad_id: u32,
        axis: GamepadAxis,
        /// Normalized axis value: `[-1.0, 1.0]` for sticks (+Y is up), `[0.0, 1.0]` for triggers.
        value: f32,
    },
}

/// Reusable event batch buffers populated by `Platform::pump_events`.
///
/// Designed for zero-allocation integration with `cerberus::events::Events<E>::drain_from`:
/// ```ignore
/// platform.pump_events(&mut input_state, &mut platform_events);
/// world.resource_mut::<Events<WindowEvent>>().unwrap()
///     .drain_from(&mut platform_events.window_events);
/// world.resource_mut::<Events<InputEvent>>().unwrap()
///     .drain_from(&mut platform_events.input_events);
/// ```
#[derive(Debug, Default)]
pub struct PlatformEvents {
    pub window_events: Vec<WindowEvent>,
    pub input_events: Vec<InputEvent>,
}

impl PlatformEvents {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.window_events.clear();
        self.input_events.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.window_events.is_empty() && self.input_events.is_empty()
    }
}

/// Result of a non-blocking `Platform::pump_events` tick in an engine-owned main loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PumpStatus {
    Running { events_dispatched: usize },
    ExitRequested { exit_code: i32 },
}

impl PumpStatus {
    pub const fn should_exit(self) -> bool {
        matches!(self, PumpStatus::ExitRequested { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    #[test]
    fn event_types_satisfy_cerberus_event_bounds() {
        assert_send_sync_static::<WindowEvent>();
        assert_send_sync_static::<InputEvent>();
        assert_send_sync_static::<PlatformEvents>();
    }
}
