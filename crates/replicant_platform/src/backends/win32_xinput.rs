use std::ffi::c_void;
use std::time::{Duration, Instant};

use crate::event::InputEvent;
use crate::input::{GamepadAxis, GamepadButton};

type Hmodule = *mut c_void;
type Bool = i32;

windows_link::link!("kernel32.dll" "system" fn LoadLibraryW(lpLibFileName: *const u16) -> Hmodule);
windows_link::link!("kernel32.dll" "system" fn GetProcAddress(hModule: Hmodule, lpProcName: *const u8) -> *const c_void);
windows_link::link!("kernel32.dll" "system" fn FreeLibrary(hLibModule: Hmodule) -> Bool);

const ERROR_SUCCESS: u32 = 0;
pub(crate) const XINPUT_MAX_SLOTS: usize = 4;
const AXIS_EPSILON: f32 = 1e-4;
const DISCONNECTED_RESCAN_INTERVAL: Duration = Duration::from_secs(1);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct XInputGamepad {
    pub w_buttons: u16,
    pub b_left_trigger: u8,
    pub b_right_trigger: u8,
    pub s_thumb_lx: i16,
    pub s_thumb_ly: i16,
    pub s_thumb_rx: i16,
    pub s_thumb_ry: i16,
}

const _: () = assert!(std::mem::size_of::<XInputGamepad>() == 12);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct XInputState {
    pub dw_packet_number: u32,
    pub gamepad: XInputGamepad,
}

const _: () = assert!(std::mem::size_of::<XInputState>() == 16);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct XInputVibration {
    w_left_motor_speed: u16,
    w_right_motor_speed: u16,
}

const _: () = assert!(std::mem::size_of::<XInputVibration>() == 4);

type XInputGetStateFn = unsafe extern "system" fn(u32, *mut XInputState) -> u32;
type XInputSetStateFn = unsafe extern "system" fn(u32, *const XInputVibration) -> u32;

const XINPUT_BUTTON_MAP: [(u16, GamepadButton); 14] = [
    (0x0001, GamepadButton::DPadUp),
    (0x0002, GamepadButton::DPadDown),
    (0x0004, GamepadButton::DPadLeft),
    (0x0008, GamepadButton::DPadRight),
    (0x0010, GamepadButton::Start),
    (0x0020, GamepadButton::Select),
    (0x0040, GamepadButton::LeftThumb),
    (0x0080, GamepadButton::RightThumb),
    (0x0100, GamepadButton::LeftBumper),
    (0x0200, GamepadButton::RightBumper),
    (0x1000, GamepadButton::South),
    (0x2000, GamepadButton::East),
    (0x4000, GamepadButton::West),
    (0x8000, GamepadButton::North),
];

const GAMEPAD_AXES: [GamepadAxis; 6] = [
    GamepadAxis::LeftStickX,
    GamepadAxis::LeftStickY,
    GamepadAxis::RightStickX,
    GamepadAxis::RightStickY,
    GamepadAxis::LeftTrigger,
    GamepadAxis::RightTrigger,
];

struct XInputDll {
    module: Hmodule,
    get_state: XInputGetStateFn,
    set_state: Option<XInputSetStateFn>,
}

impl XInputDll {
    fn load() -> Option<Self> {
        const CANDIDATES: [&str; 3] = ["xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"];
        for name in CANDIDATES {
            let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
            let module = unsafe { LoadLibraryW(wide.as_ptr()) };
            if module.is_null() {
                continue;
            }
            let get_ptr = unsafe { GetProcAddress(module, b"XInputGetState\0".as_ptr()) };
            if get_ptr.is_null() {
                unsafe {
                    let _ = FreeLibrary(module);
                }
                continue;
            }
            let set_ptr = unsafe { GetProcAddress(module, b"XInputSetState\0".as_ptr()) };
            let get_state: XInputGetStateFn = unsafe { std::mem::transmute(get_ptr) };
            let set_state: Option<XInputSetStateFn> = if set_ptr.is_null() {
                None
            } else {
                Some(unsafe { std::mem::transmute(set_ptr) })
            };
            return Some(Self {
                module,
                get_state,
                set_state,
            });
        }
        None
    }
}

impl Drop for XInputDll {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = FreeLibrary(self.module);
            }
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct XInputSlotState {
    pub connected: bool,
    pub last_packet_number: Option<u32>,
    pub last_buttons: u16,
    pub last_axes: [f32; 6],
}

impl XInputSlotState {
    fn reset_inputs(&mut self) {
        self.last_packet_number = None;
        self.last_buttons = 0;
        self.last_axes = [0.0; 6];
    }
}

pub(crate) struct XInputManager {
    dll: Option<XInputDll>,
    slots: [XInputSlotState; XINPUT_MAX_SLOTS],
    rescan_all: bool,
    fallback_slot_cursor: usize,
    last_fallback_scan: Instant,
    has_focus: bool,
}

impl XInputManager {
    pub fn new() -> Self {
        Self {
            dll: XInputDll::load(),
            slots: std::array::from_fn(|_| XInputSlotState::default()),
            rescan_all: true,
            fallback_slot_cursor: 0,
            last_fallback_scan: Instant::now(),
            has_focus: true,
        }
    }

    pub fn request_rescan(&mut self) {
        self.rescan_all = true;
    }

    pub fn on_focus_changed(&mut self, focused: bool) {
        if self.has_focus == focused {
            return;
        }
        self.has_focus = focused;
        if !focused {
            for slot in &mut self.slots {
                slot.reset_inputs();
            }
        }
    }

    pub fn poll(&mut self, out_events: &mut Vec<InputEvent>) {
        let Some(dll) = &self.dll else {
            return;
        };

        let mut fallback_slot: Option<usize> = None;
        if !self.rescan_all && self.last_fallback_scan.elapsed() >= DISCONNECTED_RESCAN_INTERVAL {
            self.last_fallback_scan = Instant::now();
            // Pick the next disconnected slot round-robin so we never stall all 4 slots at once.
            for offset in 0..XINPUT_MAX_SLOTS {
                let idx = (self.fallback_slot_cursor + offset) % XINPUT_MAX_SLOTS;
                if !self.slots[idx].connected {
                    fallback_slot = Some(idx);
                    self.fallback_slot_cursor = (idx + 1) % XINPUT_MAX_SLOTS;
                    break;
                }
            }
        }

        let scan_all = self.rescan_all;
        self.rescan_all = false;

        for idx in 0..XINPUT_MAX_SLOTS {
            let should_probe =
                self.slots[idx].connected || scan_all || fallback_slot == Some(idx);
            if !should_probe {
                continue;
            }

            let mut state = XInputState::default();
            let result = unsafe { (dll.get_state)(idx as u32, &mut state) };
            let slot = &mut self.slots[idx];

            if result == ERROR_SUCCESS {
                if !slot.connected {
                    slot.connected = true;
                    slot.reset_inputs();
                    out_events.push(InputEvent::GamepadConnected {
                        gamepad_id: idx as u32,
                    });
                }
                if self.has_focus {
                    diff_xinput_state(idx as u32, slot, &state, out_events);
                }
            } else if slot.connected {
                slot.connected = false;
                slot.reset_inputs();
                out_events.push(InputEvent::GamepadDisconnected {
                    gamepad_id: idx as u32,
                });
            }
        }
    }

    pub fn set_rumble(&self, gamepad_id: u32, low_frequency: f32, high_frequency: f32) -> bool {
        let idx = gamepad_id as usize;
        if idx >= XINPUT_MAX_SLOTS || !self.slots[idx].connected {
            return false;
        }
        let Some(dll) = &self.dll else {
            return false;
        };
        let Some(set_state) = dll.set_state else {
            return false;
        };

        let vibration = XInputVibration {
            w_left_motor_speed: (low_frequency.clamp(0.0, 1.0) * 65535.0).round() as u16,
            w_right_motor_speed: (high_frequency.clamp(0.0, 1.0) * 65535.0).round() as u16,
        };
        let res = unsafe { set_state(gamepad_id, &vibration) };
        res == ERROR_SUCCESS
    }
}

#[inline]
pub(crate) fn normalize_xinput_stick(raw: i16) -> f32 {
    if raw == i16::MIN {
        -1.0
    } else {
        (raw as f32 / 32767.0).clamp(-1.0, 1.0)
    }
}

#[inline]
pub(crate) fn normalize_xinput_trigger(raw: u8) -> f32 {
    (raw as f32 / 255.0).clamp(0.0, 1.0)
}

pub(crate) fn diff_xinput_state(
    gamepad_id: u32,
    slot: &mut XInputSlotState,
    state: &XInputState,
    out_events: &mut Vec<InputEvent>,
) {
    if slot.last_packet_number == Some(state.dw_packet_number) {
        return;
    }
    slot.last_packet_number = Some(state.dw_packet_number);

    let changed_buttons = slot.last_buttons ^ state.gamepad.w_buttons;
    if changed_buttons != 0 {
        for &(mask, button) in &XINPUT_BUTTON_MAP {
            if (changed_buttons & mask) != 0 {
                let pressed = (state.gamepad.w_buttons & mask) != 0;
                out_events.push(InputEvent::GamepadButton {
                    gamepad_id,
                    button,
                    pressed,
                });
            }
        }
        slot.last_buttons = state.gamepad.w_buttons;
    }

    let new_axes = [
        normalize_xinput_stick(state.gamepad.s_thumb_lx),
        normalize_xinput_stick(state.gamepad.s_thumb_ly),
        normalize_xinput_stick(state.gamepad.s_thumb_rx),
        normalize_xinput_stick(state.gamepad.s_thumb_ry),
        normalize_xinput_trigger(state.gamepad.b_left_trigger),
        normalize_xinput_trigger(state.gamepad.b_right_trigger),
    ];

    for (i, &axis) in GAMEPAD_AXES.iter().enumerate() {
        let value = new_axes[i];
        if (value - slot.last_axes[i]).abs() > AXIS_EPSILON {
            slot.last_axes[i] = value;
            out_events.push(InputEvent::GamepadAxis {
                gamepad_id,
                axis,
                value,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_xinput_sticks_and_triggers() {
        assert_eq!(normalize_xinput_stick(i16::MIN), -1.0);
        assert_eq!(normalize_xinput_stick(-32767), -1.0);
        assert_eq!(normalize_xinput_stick(0), 0.0);
        assert_eq!(normalize_xinput_stick(i16::MAX), 1.0);
        assert_eq!(normalize_xinput_trigger(0), 0.0);
        assert_eq!(normalize_xinput_trigger(255), 1.0);
        assert!((normalize_xinput_trigger(128) - (128.0 / 255.0)).abs() < 1e-6);
    }

    #[test]
    fn diffs_xinput_buttons_axes_and_skips_unchanged_packet_numbers() {
        let mut slot = XInputSlotState {
            connected: true,
            ..Default::default()
        };
        let mut events = Vec::new();

        let state1 = XInputState {
            dw_packet_number: 1,
            gamepad: XInputGamepad {
                w_buttons: 0x1000 | 0x0001, // South + DPadUp
                b_left_trigger: 255,
                b_right_trigger: 0,
                s_thumb_lx: 32767,
                s_thumb_ly: -32768,
                s_thumb_rx: 0,
                s_thumb_ry: 0,
            },
        };
        diff_xinput_state(0, &mut slot, &state1, &mut events);
        assert!(events.contains(&InputEvent::GamepadButton {
            gamepad_id: 0,
            button: GamepadButton::South,
            pressed: true,
        }));
        assert!(events.contains(&InputEvent::GamepadButton {
            gamepad_id: 0,
            button: GamepadButton::DPadUp,
            pressed: true,
        }));
        assert!(events.contains(&InputEvent::GamepadAxis {
            gamepad_id: 0,
            axis: GamepadAxis::LeftStickX,
            value: 1.0,
        }));
        assert!(events.contains(&InputEvent::GamepadAxis {
            gamepad_id: 0,
            axis: GamepadAxis::LeftStickY,
            value: -1.0,
        }));
        assert!(events.contains(&InputEvent::GamepadAxis {
            gamepad_id: 0,
            axis: GamepadAxis::LeftTrigger,
            value: 1.0,
        }));

        // Same packet number -> zero events emitted.
        events.clear();
        diff_xinput_state(0, &mut slot, &state1, &mut events);
        assert!(events.is_empty());

        // Release South, keep DPadUp held.
        let state2 = XInputState {
            dw_packet_number: 2,
            gamepad: XInputGamepad {
                w_buttons: 0x0001,
                ..state1.gamepad
            },
        };
        diff_xinput_state(0, &mut slot, &state2, &mut events);
        assert_eq!(
            events,
            vec![InputEvent::GamepadButton {
                gamepad_id: 0,
                button: GamepadButton::South,
                pressed: false,
            }]
        );
    }
}
