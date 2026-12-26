use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::event::InputEvent;

/// Current `.rinput.ron` action map document schema version.
pub const ACTION_MAP_SCHEMA_VERSION: u32 = 1;

fn default_action_map_schema_version() -> u32 {
    ACTION_MAP_SCHEMA_VERSION
}

fn default_scale_one() -> f32 {
    1.0
}

/// Physical keyboard scan-code independent of user keyboard layout (WASD works on AZERTY/Dvorak).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum KeyCode {
    Escape,
    Space,
    Enter,
    Tab,
    Backspace,
    ArrowUp,
    ArrowDown,
    ArrowLeft,
    ArrowRight,
    ShiftLeft,
    ShiftRight,
    ControlLeft,
    ControlRight,
    AltLeft,
    AltRight,
    KeyA,
    KeyB,
    KeyC,
    KeyD,
    KeyE,
    KeyF,
    KeyG,
    KeyH,
    KeyI,
    KeyJ,
    KeyK,
    KeyL,
    KeyM,
    KeyN,
    KeyO,
    KeyP,
    KeyQ,
    KeyR,
    KeyS,
    KeyT,
    KeyU,
    KeyV,
    KeyW,
    KeyX,
    KeyY,
    KeyZ,
    Digit0,
    Digit1,
    Digit2,
    Digit3,
    Digit4,
    Digit5,
    Digit6,
    Digit7,
    Digit8,
    Digit9,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
    Backquote,
    Minus,
    Equal,
    BracketLeft,
    BracketRight,
    Backslash,
    Semicolon,
    Quote,
    Comma,
    Period,
    Slash,
    CapsLock,
    Delete,
    Insert,
    Home,
    End,
    PageUp,
    PageDown,
    SuperLeft,
    SuperRight,
    Unknown(u16),
}

impl KeyCode {
    /// All standard (non-`Unknown`) keys in a stable display order for editor pickers.
    pub const ALL_NAMED: &'static [KeyCode] = &[
        KeyCode::KeyA, KeyCode::KeyB, KeyCode::KeyC, KeyCode::KeyD, KeyCode::KeyE, KeyCode::KeyF,
        KeyCode::KeyG, KeyCode::KeyH, KeyCode::KeyI, KeyCode::KeyJ, KeyCode::KeyK, KeyCode::KeyL,
        KeyCode::KeyM, KeyCode::KeyN, KeyCode::KeyO, KeyCode::KeyP, KeyCode::KeyQ, KeyCode::KeyR,
        KeyCode::KeyS, KeyCode::KeyT, KeyCode::KeyU, KeyCode::KeyV, KeyCode::KeyW, KeyCode::KeyX,
        KeyCode::KeyY, KeyCode::KeyZ,
        KeyCode::Digit0, KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3, KeyCode::Digit4,
        KeyCode::Digit5, KeyCode::Digit6, KeyCode::Digit7, KeyCode::Digit8, KeyCode::Digit9,
        KeyCode::Space, KeyCode::Enter, KeyCode::Escape, KeyCode::Tab, KeyCode::Backspace,
        KeyCode::ArrowUp, KeyCode::ArrowDown, KeyCode::ArrowLeft, KeyCode::ArrowRight,
        KeyCode::ShiftLeft, KeyCode::ShiftRight, KeyCode::ControlLeft, KeyCode::ControlRight,
        KeyCode::AltLeft, KeyCode::AltRight, KeyCode::SuperLeft, KeyCode::SuperRight,
        KeyCode::F1, KeyCode::F2, KeyCode::F3, KeyCode::F4, KeyCode::F5, KeyCode::F6,
        KeyCode::F7, KeyCode::F8, KeyCode::F9, KeyCode::F10, KeyCode::F11, KeyCode::F12,
        KeyCode::Backquote, KeyCode::Minus, KeyCode::Equal, KeyCode::BracketLeft,
        KeyCode::BracketRight, KeyCode::Backslash, KeyCode::Semicolon, KeyCode::Quote,
        KeyCode::Comma, KeyCode::Period, KeyCode::Slash, KeyCode::CapsLock, KeyCode::Delete,
        KeyCode::Insert, KeyCode::Home, KeyCode::End, KeyCode::PageUp, KeyCode::PageDown,
    ];

    /// Short human-readable label for UI display.
    #[must_use]
    pub fn label(self) -> String {
        match self {
            KeyCode::KeyA => "A".into(),
            KeyCode::KeyB => "B".into(),
            KeyCode::KeyC => "C".into(),
            KeyCode::KeyD => "D".into(),
            KeyCode::KeyE => "E".into(),
            KeyCode::KeyF => "F".into(),
            KeyCode::KeyG => "G".into(),
            KeyCode::KeyH => "H".into(),
            KeyCode::KeyI => "I".into(),
            KeyCode::KeyJ => "J".into(),
            KeyCode::KeyK => "K".into(),
            KeyCode::KeyL => "L".into(),
            KeyCode::KeyM => "M".into(),
            KeyCode::KeyN => "N".into(),
            KeyCode::KeyO => "O".into(),
            KeyCode::KeyP => "P".into(),
            KeyCode::KeyQ => "Q".into(),
            KeyCode::KeyR => "R".into(),
            KeyCode::KeyS => "S".into(),
            KeyCode::KeyT => "T".into(),
            KeyCode::KeyU => "U".into(),
            KeyCode::KeyV => "V".into(),
            KeyCode::KeyW => "W".into(),
            KeyCode::KeyX => "X".into(),
            KeyCode::KeyY => "Y".into(),
            KeyCode::KeyZ => "Z".into(),
            KeyCode::Digit0 => "0".into(),
            KeyCode::Digit1 => "1".into(),
            KeyCode::Digit2 => "2".into(),
            KeyCode::Digit3 => "3".into(),
            KeyCode::Digit4 => "4".into(),
            KeyCode::Digit5 => "5".into(),
            KeyCode::Digit6 => "6".into(),
            KeyCode::Digit7 => "7".into(),
            KeyCode::Digit8 => "8".into(),
            KeyCode::Digit9 => "9".into(),
            KeyCode::ArrowUp => "Up".into(),
            KeyCode::ArrowDown => "Down".into(),
            KeyCode::ArrowLeft => "Left".into(),
            KeyCode::ArrowRight => "Right".into(),
            KeyCode::ShiftLeft => "LShift".into(),
            KeyCode::ShiftRight => "RShift".into(),
            KeyCode::ControlLeft => "LCtrl".into(),
            KeyCode::ControlRight => "RCtrl".into(),
            KeyCode::AltLeft => "LAlt".into(),
            KeyCode::AltRight => "RAlt".into(),
            KeyCode::SuperLeft => "LSuper".into(),
            KeyCode::SuperRight => "RSuper".into(),
            KeyCode::Backquote => "`".into(),
            KeyCode::Minus => "-".into(),
            KeyCode::Equal => "=".into(),
            KeyCode::BracketLeft => "[".into(),
            KeyCode::BracketRight => "]".into(),
            KeyCode::Backslash => "\\".into(),
            KeyCode::Semicolon => ";".into(),
            KeyCode::Quote => "'".into(),
            KeyCode::Comma => ",".into(),
            KeyCode::Period => ".".into(),
            KeyCode::Slash => "/".into(),
            KeyCode::Unknown(code) => format!("Key({code})"),
            other => format!("{other:?}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
    Back,
    Forward,
    Other(u8),
}

impl MouseButton {
    pub const ALL_NAMED: &'static [MouseButton] = &[
        MouseButton::Left,
        MouseButton::Right,
        MouseButton::Middle,
        MouseButton::Back,
        MouseButton::Forward,
    ];

    #[must_use]
    pub fn label(self) -> String {
        match self {
            MouseButton::Left => "Mouse Left".into(),
            MouseButton::Right => "Mouse Right".into(),
            MouseButton::Middle => "Mouse Middle".into(),
            MouseButton::Back => "Mouse Back".into(),
            MouseButton::Forward => "Mouse Forward".into(),
            MouseButton::Other(n) => format!("Mouse {n}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ButtonState {
    #[default]
    Released,
    JustPressed,
    Held,
    JustReleased,
}

impl ButtonState {
    pub const fn is_down(self) -> bool {
        matches!(self, ButtonState::JustPressed | ButtonState::Held)
    }

    pub const fn just_pressed(self) -> bool {
        matches!(self, ButtonState::JustPressed)
    }

    pub const fn just_released(self) -> bool {
        matches!(self, ButtonState::JustReleased)
    }

    fn advance_frame(self) -> Self {
        match self {
            ButtonState::JustPressed => ButtonState::Held,
            ButtonState::JustReleased => ButtonState::Released,
            other => other,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum GamepadButton {
    South,
    East,
    West,
    North,
    LeftBumper,
    RightBumper,
    Select,
    Start,
    LeftThumb,
    RightThumb,
    DPadUp,
    DPadDown,
    DPadLeft,
    DPadRight,
}

impl GamepadButton {
    pub const ALL: &'static [GamepadButton] = &[
        GamepadButton::South,
        GamepadButton::East,
        GamepadButton::West,
        GamepadButton::North,
        GamepadButton::LeftBumper,
        GamepadButton::RightBumper,
        GamepadButton::Select,
        GamepadButton::Start,
        GamepadButton::LeftThumb,
        GamepadButton::RightThumb,
        GamepadButton::DPadUp,
        GamepadButton::DPadDown,
        GamepadButton::DPadLeft,
        GamepadButton::DPadRight,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            GamepadButton::South => "South (A/Cross)",
            GamepadButton::East => "East (B/Circle)",
            GamepadButton::West => "West (X/Square)",
            GamepadButton::North => "North (Y/Triangle)",
            GamepadButton::LeftBumper => "Left Bumper (LB)",
            GamepadButton::RightBumper => "Right Bumper (RB)",
            GamepadButton::Select => "Select / Back",
            GamepadButton::Start => "Start / Menu",
            GamepadButton::LeftThumb => "Left Stick Press",
            GamepadButton::RightThumb => "Right Stick Press",
            GamepadButton::DPadUp => "D-Pad Up",
            GamepadButton::DPadDown => "D-Pad Down",
            GamepadButton::DPadLeft => "D-Pad Left",
            GamepadButton::DPadRight => "D-Pad Right",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum GamepadAxis {
    LeftStickX = 0,
    LeftStickY = 1,
    RightStickX = 2,
    RightStickY = 3,
    LeftTrigger = 4,
    RightTrigger = 5,
}

impl GamepadAxis {
    pub const ALL: &'static [GamepadAxis] = &[
        GamepadAxis::LeftStickX,
        GamepadAxis::LeftStickY,
        GamepadAxis::RightStickX,
        GamepadAxis::RightStickY,
        GamepadAxis::LeftTrigger,
        GamepadAxis::RightTrigger,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            GamepadAxis::LeftStickX => "Left Stick X",
            GamepadAxis::LeftStickY => "Left Stick Y",
            GamepadAxis::RightStickX => "Right Stick X",
            GamepadAxis::RightStickY => "Right Stick Y",
            GamepadAxis::LeftTrigger => "Left Trigger (LT)",
            GamepadAxis::RightTrigger => "Right Trigger (RT)",
        }
    }
}

/// Clean `Send + Sync + 'static` gamepad snapshot updated from XInput, Raw Input HID, or headless events.
#[derive(Debug, Clone)]
pub struct GamepadState {
    pub gamepad_id: u32,
    pub connected: bool,
    pub name: String,
    pub deadzone: f32,
    pub trigger_deadzone: f32,
    axes: [f32; 6],
    prev_axes: [f32; 6],
    buttons: HashMap<GamepadButton, ButtonState>,
}

impl GamepadState {
    pub fn new(gamepad_id: u32, name: impl Into<String>) -> Self {
        Self {
            gamepad_id,
            connected: false,
            name: name.into(),
            deadzone: 0.12,
            trigger_deadzone: 0.05,
            axes: [0.0; 6],
            prev_axes: [0.0; 6],
            buttons: HashMap::new(),
        }
    }

    pub fn new_stub(gamepad_id: u32) -> Self {
        Self::new(gamepad_id, format!("Gamepad #{gamepad_id}"))
    }

    /// Returns the raw normalized axis value before deadzone filtering.
    pub fn raw_axis(&self, axis: GamepadAxis) -> f32 {
        self.axes[axis as usize]
    }

    /// Returns the previous frame's raw normalized axis value before deadzone filtering.
    pub fn prev_raw_axis(&self, axis: GamepadAxis) -> f32 {
        self.prev_axes[axis as usize]
    }

    /// Returns the deadzone-filtered, rescaled axis value.
    ///
    /// Sticks are rescaled into `[-1.0, 1.0]` using `self.deadzone`;
    /// triggers are rescaled into `[0.0, 1.0]` using `self.trigger_deadzone`.
    pub fn axis(&self, axis: GamepadAxis) -> f32 {
        self.filter_axis(axis, self.axes[axis as usize])
    }

    /// Returns the previous frame's deadzone-filtered, rescaled axis value.
    pub fn prev_axis(&self, axis: GamepadAxis) -> f32 {
        self.filter_axis(axis, self.prev_axes[axis as usize])
    }

    fn filter_axis(&self, axis: GamepadAxis, raw: f32) -> f32 {
        match axis {
            GamepadAxis::LeftTrigger | GamepadAxis::RightTrigger => {
                apply_trigger_deadzone(raw, self.trigger_deadzone)
            }
            _ => apply_axis_deadzone(raw, self.deadzone),
        }
    }

    /// Evaluates an analog axis as a digital button crossing `threshold`.
    ///
    /// Positive (or zero) thresholds trigger when `axis >= threshold`; negative thresholds
    /// trigger when `axis <= threshold`.
    pub fn axis_threshold_state(&self, axis: GamepadAxis, threshold: f32) -> ButtonState {
        let now = if threshold < 0.0 {
            self.axis(axis) <= threshold
        } else {
            self.axis(axis) >= threshold
        };
        let was = if threshold < 0.0 {
            self.prev_axis(axis) <= threshold
        } else {
            self.prev_axis(axis) >= threshold
        };
        match (was, now) {
            (false, true) => ButtonState::JustPressed,
            (true, true) => ButtonState::Held,
            (true, false) => ButtonState::JustReleased,
            (false, false) => ButtonState::Released,
        }
    }

    /// Returns the left analog stick `[x, y]` with radial deadzone filtering and rescaling.
    pub fn left_stick(&self) -> [f32; 2] {
        apply_radial_deadzone(
            self.axes[GamepadAxis::LeftStickX as usize],
            self.axes[GamepadAxis::LeftStickY as usize],
            self.deadzone,
        )
    }

    /// Returns the right analog stick `[x, y]` with radial deadzone filtering and rescaling.
    pub fn right_stick(&self) -> [f32; 2] {
        apply_radial_deadzone(
            self.axes[GamepadAxis::RightStickX as usize],
            self.axes[GamepadAxis::RightStickY as usize],
            self.deadzone,
        )
    }

    pub fn left_trigger(&self) -> f32 {
        self.axis(GamepadAxis::LeftTrigger)
    }

    pub fn right_trigger(&self) -> f32 {
        self.axis(GamepadAxis::RightTrigger)
    }

    pub fn button_state(&self, button: GamepadButton) -> ButtonState {
        self.buttons.get(&button).copied().unwrap_or_default()
    }

    pub fn is_button_down(&self, button: GamepadButton) -> bool {
        self.button_state(button).is_down()
    }

    pub fn is_button_just_pressed(&self, button: GamepadButton) -> bool {
        self.button_state(button).just_pressed()
    }

    pub fn is_button_just_released(&self, button: GamepadButton) -> bool {
        self.button_state(button).just_released()
    }

    fn advance_frame(&mut self) {
        self.prev_axes = self.axes;
        for state in self.buttons.values_mut() {
            *state = state.advance_frame();
        }
    }

    fn release_all_held(&mut self) {
        self.axes = [0.0; 6];
        for state in self.buttons.values_mut() {
            if state.is_down() {
                *state = ButtonState::JustReleased;
            }
        }
    }
}

fn apply_axis_deadzone(raw: f32, deadzone: f32) -> f32 {
    let clamped = raw.clamp(-1.0, 1.0);
    let dz = deadzone.clamp(0.0, 0.99);
    if clamped.abs() <= dz {
        0.0
    } else {
        clamped.signum() * ((clamped.abs() - dz) / (1.0 - dz)).clamp(0.0, 1.0)
    }
}

fn apply_trigger_deadzone(raw: f32, deadzone: f32) -> f32 {
    let clamped = raw.clamp(0.0, 1.0);
    let dz = deadzone.clamp(0.0, 0.99);
    if clamped <= dz {
        0.0
    } else {
        ((clamped - dz) / (1.0 - dz)).clamp(0.0, 1.0)
    }
}

pub(crate) fn apply_radial_deadzone(x: f32, y: f32, deadzone: f32) -> [f32; 2] {
    let dz = deadzone.clamp(0.0, 0.99);
    let len = (x * x + y * y).sqrt();
    if len <= dz || len == 0.0 {
        return [0.0, 0.0];
    }
    let scaled = ((len - dz) / (1.0 - dz)).min(1.0);
    let factor = scaled / len;
    [x * factor, y * factor]
}

/// Frame-coherent sampled input resource (`Send + Sync + 'static` for `cerberus::scheduler::Res<InputState>`).
#[derive(Debug, Clone, Default)]
pub struct InputState {
    keys: HashMap<KeyCode, ButtonState>,
    mouse_buttons: HashMap<MouseButton, ButtonState>,
    cursor_physical: [f32; 2],
    cursor_logical: [f32; 2],
    raw_mouse_delta: [f32; 2],
    scroll_delta: [f32; 2],
    committed_text: String,
    gamepads: HashMap<u32, GamepadState>,
}

impl InputState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Transitions per-frame edge states (`JustPressed -> Held`, `JustReleased -> Released`)
    /// and clears per-frame motion/wheel accumulators before pumping new OS events.
    pub fn begin_frame(&mut self) {
        for state in self.keys.values_mut() {
            *state = state.advance_frame();
        }
        for state in self.mouse_buttons.values_mut() {
            *state = state.advance_frame();
        }
        for pad in self.gamepads.values_mut() {
            pad.advance_frame();
        }
        self.raw_mouse_delta = [0.0, 0.0];
        self.scroll_delta = [0.0, 0.0];
        self.committed_text.clear();
    }

    /// Folds a single `InputEvent` into the sampled frame snapshot.
    pub fn apply_event(&mut self, event: &InputEvent) {
        match *event {
            InputEvent::Key {
                physical_key,
                pressed,
                repeat,
                ..
            } => {
                let entry = self.keys.entry(physical_key).or_default();
                if pressed {
                    if !repeat && !entry.is_down() {
                        *entry = ButtonState::JustPressed;
                    }
                } else if entry.is_down() {
                    *entry = ButtonState::JustReleased;
                }
            }
            InputEvent::CharCommitted { character, .. } => {
                self.committed_text.push(character);
            }
            InputEvent::MouseButton {
                button, pressed, ..
            } => {
                let entry = self.mouse_buttons.entry(button).or_default();
                if pressed {
                    if !entry.is_down() {
                        *entry = ButtonState::JustPressed;
                    }
                } else if entry.is_down() {
                    *entry = ButtonState::JustReleased;
                }
            }
            InputEvent::CursorMoved {
                physical_position,
                logical_position,
                ..
            } => {
                self.cursor_physical = physical_position;
                self.cursor_logical = logical_position;
            }
            InputEvent::RawMouseMotion { delta } => {
                self.raw_mouse_delta[0] += delta[0];
                self.raw_mouse_delta[1] += delta[1];
            }
            InputEvent::MouseWheel { delta, .. } => {
                self.scroll_delta[0] += delta[0];
                self.scroll_delta[1] += delta[1];
            }
            InputEvent::GamepadConnected { gamepad_id } => {
                let pad = self
                    .gamepads
                    .entry(gamepad_id)
                    .or_insert_with(|| GamepadState::new_stub(gamepad_id));
                pad.connected = true;
            }
            InputEvent::GamepadDisconnected { gamepad_id } => {
                if let Some(pad) = self.gamepads.get_mut(&gamepad_id) {
                    pad.connected = false;
                    pad.release_all_held();
                }
            }
            InputEvent::GamepadButton {
                gamepad_id,
                button,
                pressed,
            } => {
                let pad = self
                    .gamepads
                    .entry(gamepad_id)
                    .or_insert_with(|| GamepadState::new_stub(gamepad_id));
                pad.connected = true;
                let entry = pad.buttons.entry(button).or_default();
                if pressed {
                    if !entry.is_down() {
                        *entry = ButtonState::JustPressed;
                    }
                } else if entry.is_down() {
                    *entry = ButtonState::JustReleased;
                }
            }
            InputEvent::GamepadAxis {
                gamepad_id,
                axis,
                value,
            } => {
                let pad = self
                    .gamepads
                    .entry(gamepad_id)
                    .or_insert_with(|| GamepadState::new_stub(gamepad_id));
                pad.connected = true;
                pad.axes[axis as usize] = value;
            }
        }
    }

    /// Releases held keys, mouse buttons, and gamepad controls when focus is lost
    /// (prevents stuck movement on Alt+Tab).
    pub fn release_all_held(&mut self) {
        for state in self.keys.values_mut() {
            if state.is_down() {
                *state = ButtonState::JustReleased;
            }
        }
        for state in self.mouse_buttons.values_mut() {
            if state.is_down() {
                *state = ButtonState::JustReleased;
            }
        }
        for pad in self.gamepads.values_mut() {
            pad.release_all_held();
        }
    }

    /// Hides all keyboard state (held/edge key states and committed text) from
    /// downstream systems for the remainder of the current frame.
    ///
    /// Intended for focus-capturing overlays (e.g. a debug console): systems that
    /// read [`InputState`] or [`ActionMap`] after this call observe no keyboard
    /// activity. Keys still physically held reappear as `JustPressed` only after
    /// they are released and pressed again, preventing "leaked" presses when the
    /// overlay closes.
    pub fn suppress_keyboard(&mut self) {
        for state in self.keys.values_mut() {
            *state = ButtonState::Released;
        }
        self.committed_text.clear();
    }

    pub fn key_state(&self, key: KeyCode) -> ButtonState {
        self.keys.get(&key).copied().unwrap_or_default()
    }

    pub fn is_key_down(&self, key: KeyCode) -> bool {
        self.key_state(key).is_down()
    }

    pub fn is_key_just_pressed(&self, key: KeyCode) -> bool {
        self.key_state(key).just_pressed()
    }

    pub fn mouse_button_state(&self, button: MouseButton) -> ButtonState {
        self.mouse_buttons.get(&button).copied().unwrap_or_default()
    }

    pub fn cursor_physical(&self) -> [f32; 2] {
        self.cursor_physical
    }

    pub fn cursor_logical(&self) -> [f32; 2] {
        self.cursor_logical
    }

    pub fn raw_mouse_delta(&self) -> [f32; 2] {
        self.raw_mouse_delta
    }

    pub fn scroll_delta(&self) -> [f32; 2] {
        self.scroll_delta
    }

    pub fn committed_text(&self) -> &str {
        &self.committed_text
    }

    pub fn gamepad(&self, gamepad_id: u32) -> Option<&GamepadState> {
        self.gamepads.get(&gamepad_id)
    }

    pub fn gamepad_mut(&mut self, gamepad_id: u32) -> Option<&mut GamepadState> {
        self.gamepads.get_mut(&gamepad_id)
    }

    pub fn connected_gamepads(&self) -> impl Iterator<Item = &GamepadState> {
        self.gamepads.values().filter(|pad| pad.connected)
    }
}

fn default_threshold_half() -> f32 {
    0.5
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum InputBinding {
    Key(KeyCode),
    MouseButton(MouseButton),
    GamepadButton {
        /// Specific gamepad index, or `None` to match any connected gamepad.
        #[serde(default)]
        gamepad_id: Option<u32>,
        button: GamepadButton,
    },
    /// Treats an analog gamepad axis (e.g. RT/LT trigger or stick deflection) as a digital button.
    ///
    /// Positive (or zero) thresholds trigger when `axis >= threshold`;
    /// negative thresholds trigger when `axis <= threshold`.
    GamepadAxisThreshold {
        /// Specific gamepad index, or `None` to match any connected gamepad.
        #[serde(default)]
        gamepad_id: Option<u32>,
        axis: GamepadAxis,
        #[serde(default = "default_threshold_half")]
        threshold: f32,
    },
}

/// 1D scalar axis input source (e.g. throttle, zoom, lean, camera roll).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Axis1DSource {
    /// Positive / negative key pair (`+1.0` when `positive` held, `-1.0` when `negative` held).
    KeyPair {
        positive: KeyCode,
        negative: KeyCode,
    },
    /// Vertical mouse scroll wheel delta multiplied by `sensitivity`.
    MouseWheelY {
        #[serde(default = "default_scale_one")]
        sensitivity: f32,
    },
    /// Horizontal mouse scroll wheel delta multiplied by `sensitivity`.
    MouseWheelX {
        #[serde(default = "default_scale_one")]
        sensitivity: f32,
    },
    /// Gamepad analog trigger (`right = false` -> LeftTrigger, `right = true` -> RightTrigger).
    GamepadTrigger {
        #[serde(default)]
        gamepad_id: Option<u32>,
        right: bool,
        #[serde(default = "default_scale_one")]
        scale: f32,
    },
    /// Arbitrary single gamepad analog axis multiplied by `scale`.
    GamepadAxis {
        #[serde(default)]
        gamepad_id: Option<u32>,
        axis: GamepadAxis,
        #[serde(default = "default_scale_one")]
        scale: f32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Axis2DSource {
    WasdKeys {
        up: KeyCode,
        down: KeyCode,
        left: KeyCode,
        right: KeyCode,
    },
    RawMouseDelta {
        sensitivity: f32,
    },
    GamepadLeftStick {
        #[serde(default)]
        gamepad_id: Option<u32>,
    },
    GamepadRightStick {
        #[serde(default)]
        gamepad_id: Option<u32>,
    },
}

/// Versioned serializable `.rinput.ron` action map document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionMapDocument {
    #[serde(default = "default_action_map_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub actions: BTreeMap<String, Vec<InputBinding>>,
    #[serde(default)]
    pub axes_1d: BTreeMap<String, Vec<Axis1DSource>>,
    #[serde(default)]
    pub axes_2d: BTreeMap<String, Vec<Axis2DSource>>,
}

impl Default for ActionMapDocument {
    fn default() -> Self {
        Self {
            schema_version: ACTION_MAP_SCHEMA_VERSION,
            actions: BTreeMap::new(),
            axes_1d: BTreeMap::new(),
            axes_2d: BTreeMap::new(),
        }
    }
}

impl ActionMapDocument {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Starter input map scaffolded for new Replicant 2D starter projects.
    #[must_use]
    pub fn starter_2d_default() -> Self {
        let mut map = ActionMap::new();
        map.bind_action("jump", InputBinding::Key(KeyCode::Space))
            .bind_action(
                "jump",
                InputBinding::GamepadButton {
                    gamepad_id: None,
                    button: GamepadButton::South,
                },
            )
            .bind_action("fire", InputBinding::MouseButton(MouseButton::Left))
            .bind_action(
                "fire",
                InputBinding::GamepadButton {
                    gamepad_id: None,
                    button: GamepadButton::RightBumper,
                },
            )
            .bind_axis_1d("zoom", Axis1DSource::MouseWheelY { sensitivity: 1.0 })
            .bind_axis_2d(
                "move",
                Axis2DSource::WasdKeys {
                    up: KeyCode::KeyW,
                    down: KeyCode::KeyS,
                    left: KeyCode::KeyA,
                    right: KeyCode::KeyD,
                },
            )
            .bind_axis_2d("move", Axis2DSource::GamepadLeftStick { gamepad_id: None });
        Self::from_action_map(&map)
    }

    #[must_use]
    pub fn from_action_map(map: &ActionMap) -> Self {
        Self {
            schema_version: ACTION_MAP_SCHEMA_VERSION,
            actions: map.actions.clone(),
            axes_1d: map.axes_1d.clone(),
            axes_2d: map.axes_2d.clone(),
        }
    }

    #[must_use]
    pub fn to_action_map(&self) -> ActionMap {
        ActionMap {
            actions: self.actions.clone(),
            axes_1d: self.axes_1d.clone(),
            axes_2d: self.axes_2d.clone(),
        }
    }

    pub fn to_ron_pretty(&self) -> Result<String, String> {
        let cfg = ron::ser::PrettyConfig::new()
            .struct_names(false)
            .enumerate_arrays(false);
        ron::ser::to_string_pretty(self, cfg)
            .map_err(|e| format!("Failed to serialize ActionMapDocument: {e}"))
    }

    pub fn from_ron(input: &str) -> Result<Self, String> {
        ron::from_str::<Self>(input)
            .map_err(|e| format!("Failed to parse ActionMapDocument: {e}"))
    }
}

/// Semantic action, 1D axis, and 2D axis mapper (`Send + Sync + 'static` for `cerberus` ECS resources).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionMap {
    #[serde(default)]
    actions: BTreeMap<String, Vec<InputBinding>>,
    #[serde(default)]
    axes_1d: BTreeMap<String, Vec<Axis1DSource>>,
    #[serde(default)]
    axes_2d: BTreeMap<String, Vec<Axis2DSource>>,
}

impl ActionMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.actions.clear();
        self.axes_1d.clear();
        self.axes_2d.clear();
    }

    /// Merges `overrides` on top of `self`. Any action or axis key present in `overrides`
    /// replaces the corresponding entry in `self`; keys only in `self` are preserved.
    pub fn apply_overrides(&mut self, overrides: &ActionMap) {
        for (name, bindings) in &overrides.actions {
            self.actions.insert(name.clone(), bindings.clone());
        }
        for (name, sources) in &overrides.axes_1d {
            self.axes_1d.insert(name.clone(), sources.clone());
        }
        for (name, sources) in &overrides.axes_2d {
            self.axes_2d.insert(name.clone(), sources.clone());
        }
    }

    /// Returns a new [`ActionMap`] formed by starting from `self` and applying `overrides`.
    #[must_use]
    pub fn with_overrides(&self, overrides: &ActionMap) -> Self {
        let mut combined = self.clone();
        combined.apply_overrides(overrides);
        combined
    }

    pub fn bind_action(&mut self, action: impl Into<String>, binding: InputBinding) -> &mut Self {
        self.actions.entry(action.into()).or_default().push(binding);
        self
    }

    pub fn set_action_bindings(
        &mut self,
        action: impl Into<String>,
        bindings: Vec<InputBinding>,
    ) -> &mut Self {
        self.actions.insert(action.into(), bindings);
        self
    }

    pub fn remove_action(&mut self, action: &str) -> Option<Vec<InputBinding>> {
        self.actions.remove(action)
    }

    pub fn rename_action(&mut self, old_name: &str, new_name: impl Into<String>) -> bool {
        let new_name = new_name.into();
        if old_name == new_name || new_name.is_empty() || self.actions.contains_key(&new_name) {
            return false;
        }
        if let Some(bindings) = self.actions.remove(old_name) {
            self.actions.insert(new_name, bindings);
            true
        } else {
            false
        }
    }

    pub fn bind_axis_1d(&mut self, axis: impl Into<String>, source: Axis1DSource) -> &mut Self {
        self.axes_1d.entry(axis.into()).or_default().push(source);
        self
    }

    pub fn set_axis_1d_sources(
        &mut self,
        axis: impl Into<String>,
        sources: Vec<Axis1DSource>,
    ) -> &mut Self {
        self.axes_1d.insert(axis.into(), sources);
        self
    }

    pub fn remove_axis_1d(&mut self, axis: &str) -> Option<Vec<Axis1DSource>> {
        self.axes_1d.remove(axis)
    }

    pub fn rename_axis_1d(&mut self, old_name: &str, new_name: impl Into<String>) -> bool {
        let new_name = new_name.into();
        if old_name == new_name || new_name.is_empty() || self.axes_1d.contains_key(&new_name) {
            return false;
        }
        if let Some(sources) = self.axes_1d.remove(old_name) {
            self.axes_1d.insert(new_name, sources);
            true
        } else {
            false
        }
    }

    pub fn bind_axis_2d(&mut self, axis: impl Into<String>, source: Axis2DSource) -> &mut Self {
        self.axes_2d.entry(axis.into()).or_default().push(source);
        self
    }

    pub fn set_axis_2d_sources(
        &mut self,
        axis: impl Into<String>,
        sources: Vec<Axis2DSource>,
    ) -> &mut Self {
        self.axes_2d.insert(axis.into(), sources);
        self
    }

    pub fn remove_axis_2d(&mut self, axis: &str) -> Option<Vec<Axis2DSource>> {
        self.axes_2d.remove(axis)
    }

    pub fn rename_axis_2d(&mut self, old_name: &str, new_name: impl Into<String>) -> bool {
        let new_name = new_name.into();
        if old_name == new_name || new_name.is_empty() || self.axes_2d.contains_key(&new_name) {
            return false;
        }
        if let Some(sources) = self.axes_2d.remove(old_name) {
            self.axes_2d.insert(new_name, sources);
            true
        } else {
            false
        }
    }

    #[must_use]
    pub fn actions(&self) -> &BTreeMap<String, Vec<InputBinding>> {
        &self.actions
    }

    #[must_use]
    pub fn axes_1d(&self) -> &BTreeMap<String, Vec<Axis1DSource>> {
        &self.axes_1d
    }

    #[must_use]
    pub fn axes_2d(&self) -> &BTreeMap<String, Vec<Axis2DSource>> {
        &self.axes_2d
    }

    pub fn action_names(&self) -> impl Iterator<Item = &str> {
        self.actions.keys().map(String::as_str)
    }

    pub fn axis_1d_names(&self) -> impl Iterator<Item = &str> {
        self.axes_1d.keys().map(String::as_str)
    }

    pub fn axis_2d_names(&self) -> impl Iterator<Item = &str> {
        self.axes_2d.keys().map(String::as_str)
    }

    pub fn is_action_down(&self, action: &str, input: &InputState) -> bool {
        self.actions
            .get(action)
            .is_some_and(|bindings| bindings.iter().any(|b| Self::binding_state(*b, input).is_down()))
    }

    pub fn is_action_just_pressed(&self, action: &str, input: &InputState) -> bool {
        self.actions.get(action).is_some_and(|bindings| {
            bindings
                .iter()
                .any(|b| Self::binding_state(*b, input).just_pressed())
        })
    }

    pub fn is_action_just_released(&self, action: &str, input: &InputState) -> bool {
        self.actions.get(action).is_some_and(|bindings| {
            bindings
                .iter()
                .any(|b| Self::binding_state(*b, input).just_released())
        })
    }

    pub fn axis_1d(&self, axis: &str, input: &InputState) -> f32 {
        let Some(sources) = self.axes_1d.get(axis) else {
            return 0.0;
        };

        let mut value = 0.0_f32;
        for src in sources {
            match *src {
                Axis1DSource::KeyPair { positive, negative } => {
                    if input.is_key_down(positive) {
                        value += 1.0;
                    }
                    if input.is_key_down(negative) {
                        value -= 1.0;
                    }
                }
                Axis1DSource::MouseWheelY { sensitivity } => {
                    value += input.scroll_delta()[1] * sensitivity;
                }
                Axis1DSource::MouseWheelX { sensitivity } => {
                    value += input.scroll_delta()[0] * sensitivity;
                }
                Axis1DSource::GamepadTrigger {
                    gamepad_id,
                    right,
                    scale,
                } => {
                    let axis = if right {
                        GamepadAxis::RightTrigger
                    } else {
                        GamepadAxis::LeftTrigger
                    };
                    value += Self::sample_gamepad_axis(input, gamepad_id, axis) * scale;
                }
                Axis1DSource::GamepadAxis {
                    gamepad_id,
                    axis,
                    scale,
                } => {
                    value += Self::sample_gamepad_axis(input, gamepad_id, axis) * scale;
                }
            }
        }
        value
    }

    pub fn axis_2d(&self, axis: &str, input: &InputState) -> [f32; 2] {
        let Some(sources) = self.axes_2d.get(axis) else {
            return [0.0, 0.0];
        };

        let mut x = 0.0_f32;
        let mut y = 0.0_f32;
        for src in sources {
            match *src {
                Axis2DSource::WasdKeys {
                    up,
                    down,
                    left,
                    right,
                } => {
                    if input.is_key_down(right) {
                        x += 1.0;
                    }
                    if input.is_key_down(left) {
                        x -= 1.0;
                    }
                    if input.is_key_down(up) {
                        y += 1.0;
                    }
                    if input.is_key_down(down) {
                        y -= 1.0;
                    }
                }
                Axis2DSource::RawMouseDelta { sensitivity } => {
                    let delta = input.raw_mouse_delta();
                    x += delta[0] * sensitivity;
                    y += delta[1] * sensitivity;
                }
                Axis2DSource::GamepadLeftStick { gamepad_id } => {
                    let [sx, sy] = Self::sample_gamepad_stick(input, gamepad_id, false);
                    x += sx;
                    y += sy;
                }
                Axis2DSource::GamepadRightStick { gamepad_id } => {
                    let [sx, sy] = Self::sample_gamepad_stick(input, gamepad_id, true);
                    x += sx;
                    y += sy;
                }
            }
        }
        [x, y]
    }

    fn sample_gamepad_axis(
        input: &InputState,
        gamepad_id: Option<u32>,
        axis: GamepadAxis,
    ) -> f32 {
        match gamepad_id {
            Some(id) => input.gamepad(id).map_or(0.0, |pad| pad.axis(axis)),
            None => input
                .connected_gamepads()
                .map(|pad| pad.axis(axis))
                .max_by(|a, b| a.abs().total_cmp(&b.abs()))
                .unwrap_or(0.0),
        }
    }

    fn sample_gamepad_stick(
        input: &InputState,
        gamepad_id: Option<u32>,
        right: bool,
    ) -> [f32; 2] {
        let read = |pad: &GamepadState| {
            if right {
                pad.right_stick()
            } else {
                pad.left_stick()
            }
        };
        match gamepad_id {
            Some(id) => input.gamepad(id).map_or([0.0, 0.0], read),
            None => input
                .connected_gamepads()
                .map(read)
                .max_by(|a, b| {
                    let la = a[0] * a[0] + a[1] * a[1];
                    let lb = b[0] * b[0] + b[1] * b[1];
                    la.total_cmp(&lb)
                })
                .unwrap_or([0.0, 0.0]),
        }
    }

    fn binding_state(binding: InputBinding, input: &InputState) -> ButtonState {
        match binding {
            InputBinding::Key(key) => input.key_state(key),
            InputBinding::MouseButton(btn) => input.mouse_button_state(btn),
            InputBinding::GamepadButton { gamepad_id, button } => match gamepad_id {
                Some(id) => input
                    .gamepad(id)
                    .map(|pad| pad.button_state(button))
                    .unwrap_or_default(),
                None => {
                    let mut best = ButtonState::Released;
                    for pad in input.connected_gamepads() {
                        let st = pad.button_state(button);
                        match (best, st) {
                            (_, ButtonState::JustPressed) => return ButtonState::JustPressed,
                            (ButtonState::Released | ButtonState::JustReleased, ButtonState::Held) => {
                                best = ButtonState::Held;
                            }
                            (ButtonState::Released, ButtonState::JustReleased) => {
                                best = ButtonState::JustReleased;
                            }
                            _ => {}
                        }
                    }
                    best
                }
            },
            InputBinding::GamepadAxisThreshold {
                gamepad_id,
                axis,
                threshold,
            } => match gamepad_id {
                Some(id) => input
                    .gamepad(id)
                    .map(|pad| pad.axis_threshold_state(axis, threshold))
                    .unwrap_or_default(),
                None => {
                    let mut best = ButtonState::Released;
                    for pad in input.connected_gamepads() {
                        let st = pad.axis_threshold_state(axis, threshold);
                        match (best, st) {
                            (_, ButtonState::JustPressed) => return ButtonState::JustPressed,
                            (ButtonState::Released | ButtonState::JustReleased, ButtonState::Held) => {
                                best = ButtonState::Held;
                            }
                            (ButtonState::Released, ButtonState::JustReleased) => {
                                best = ButtonState::JustReleased;
                            }
                            _ => {}
                        }
                    }
                    best
                }
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::WindowId;

    #[test]
    fn suppress_keyboard_hides_keys_and_text_until_repressed() {
        let win = WindowId::new(0, 1);
        let mut input = InputState::new();
        let key = |pressed, repeat| InputEvent::Key {
            window: win,
            physical_key: KeyCode::Escape,
            pressed,
            repeat,
        };
        input.begin_frame();
        input.apply_event(&key(true, false));
        input.apply_event(&InputEvent::CharCommitted {
            window: win,
            character: 'x',
        });
        assert!(input.is_key_just_pressed(KeyCode::Escape));
        input.suppress_keyboard();
        assert!(!input.is_key_down(KeyCode::Escape));
        assert!(input.committed_text().is_empty());

        // Auto-repeat while still held must not resurrect the key.
        input.begin_frame();
        input.apply_event(&key(true, true));
        assert!(!input.is_key_down(KeyCode::Escape));

        // Release + fresh press is observed normally.
        input.begin_frame();
        input.apply_event(&key(false, false));
        input.apply_event(&key(true, false));
        assert!(input.is_key_just_pressed(KeyCode::Escape));
    }

    #[test]
    fn transitions_button_states_and_evaluates_action_map() {
        let win = WindowId::new(0, 1);
        let mut input = InputState::new();
        let mut actions = ActionMap::new();
        actions
            .bind_action("jump", InputBinding::Key(KeyCode::Space))
            .bind_axis_2d(
                "move",
                Axis2DSource::WasdKeys {
                    up: KeyCode::KeyW,
                    down: KeyCode::KeyS,
                    left: KeyCode::KeyA,
                    right: KeyCode::KeyD,
                },
            );

        input.begin_frame();
        input.apply_event(&InputEvent::Key {
            window: win,
            physical_key: KeyCode::Space,
            pressed: true,
            repeat: false,
        });
        input.apply_event(&InputEvent::Key {
            window: win,
            physical_key: KeyCode::KeyW,
            pressed: true,
            repeat: false,
        });
        input.apply_event(&InputEvent::RawMouseMotion {
            delta: [12.5, -4.0],
        });

        assert!(actions.is_action_just_pressed("jump", &input));
        assert!(actions.is_action_down("jump", &input));
        assert_eq!(actions.axis_2d("move", &input), [0.0, 1.0]);
        assert_eq!(input.raw_mouse_delta(), [12.5, -4.0]);

        // Next frame: Space/W transition from JustPressed -> Held, raw mouse delta resets to 0.
        input.begin_frame();
        assert!(!actions.is_action_just_pressed("jump", &input));
        assert!(actions.is_action_down("jump", &input));
        assert_eq!(input.raw_mouse_delta(), [0.0, 0.0]);
    }

    #[test]
    fn gamepad_events_deadzone_and_disconnect_cleanup() {
        let mut input = InputState::new();
        let mut actions = ActionMap::new();
        actions
            .bind_action(
                "accept",
                InputBinding::GamepadButton {
                    gamepad_id: Some(0),
                    button: GamepadButton::South,
                },
            )
            .bind_axis_2d(
                "move",
                Axis2DSource::GamepadLeftStick {
                    gamepad_id: Some(0),
                },
            );

        input.begin_frame();
        input.apply_event(&InputEvent::GamepadConnected { gamepad_id: 0 });
        input.apply_event(&InputEvent::GamepadButton {
            gamepad_id: 0,
            button: GamepadButton::South,
            pressed: true,
        });
        // Inside radial deadzone (0.12): magnitude ~0.085 -> [0.0, 0.0]
        input.apply_event(&InputEvent::GamepadAxis {
            gamepad_id: 0,
            axis: GamepadAxis::LeftStickX,
            value: 0.06,
        });
        input.apply_event(&InputEvent::GamepadAxis {
            gamepad_id: 0,
            axis: GamepadAxis::LeftStickY,
            value: 0.06,
        });
        assert_eq!(actions.axis_2d("move", &input), [0.0, 0.0]);
        assert!(actions.is_action_just_pressed("accept", &input));
        assert_eq!(input.connected_gamepads().count(), 1);

        // Outside radial deadzone on X, plus trigger above trigger_deadzone (0.05).
        input.begin_frame();
        input.apply_event(&InputEvent::GamepadAxis {
            gamepad_id: 0,
            axis: GamepadAxis::LeftStickX,
            value: 1.0,
        });
        input.apply_event(&InputEvent::GamepadAxis {
            gamepad_id: 0,
            axis: GamepadAxis::LeftStickY,
            value: 0.0,
        });
        input.apply_event(&InputEvent::GamepadAxis {
            gamepad_id: 0,
            axis: GamepadAxis::RightTrigger,
            value: 1.0,
        });
        let pad = input.gamepad(0).unwrap();
        assert!((pad.left_stick()[0] - 1.0).abs() < 1e-5);
        assert_eq!(pad.left_stick()[1], 0.0);
        assert_eq!(pad.right_trigger(), 1.0);
        assert!(!actions.is_action_just_pressed("accept", &input));
        assert!(actions.is_action_down("accept", &input));

        // Disconnecting clears held buttons and zeroes axes.
        input.begin_frame();
        input.apply_event(&InputEvent::GamepadDisconnected { gamepad_id: 0 });
        let pad = input.gamepad(0).unwrap();
        assert!(!pad.connected);
        assert!(pad.is_button_just_released(GamepadButton::South));
        assert_eq!(pad.left_stick(), [0.0, 0.0]);
        assert_eq!(pad.right_trigger(), 0.0);
        assert_eq!(input.connected_gamepads().count(), 0);
    }

    #[test]
    fn radial_deadzone_rescales_smoothly_without_cardinal_snapping() {
        let inside = apply_radial_deadzone(0.05, 0.05, 0.12);
        assert_eq!(inside, [0.0, 0.0]);

        let mid = apply_radial_deadzone(0.56, 0.0, 0.12);
        assert!((mid[0] - 0.5).abs() < 1e-5);
        assert_eq!(mid[1], 0.0);

        let diag = apply_radial_deadzone(1.0, 1.0, 0.12);
        let len = (diag[0] * diag[0] + diag[1] * diag[1]).sqrt();
        assert!((len - 1.0).abs() < 1e-5);
        assert!((diag[0] - diag[1]).abs() < 1e-5);
    }

    #[test]
    fn axis_1d_and_action_map_ron_roundtrip() {
        let win = WindowId::new(0, 1);
        let mut input = InputState::new();
        let mut actions = ActionMap::new();
        actions
            .bind_action("jump", InputBinding::Key(KeyCode::Space))
            .bind_axis_1d(
                "lean",
                Axis1DSource::KeyPair {
                    positive: KeyCode::KeyE,
                    negative: KeyCode::KeyQ,
                },
            )
            .bind_axis_1d("zoom", Axis1DSource::MouseWheelY { sensitivity: 0.5 })
            .bind_axis_1d(
                "throttle",
                Axis1DSource::GamepadTrigger {
                    gamepad_id: None,
                    right: true,
                    scale: 1.0,
                },
            );

        input.begin_frame();
        input.apply_event(&InputEvent::Key {
            window: win,
            physical_key: KeyCode::KeyE,
            pressed: true,
            repeat: false,
        });
        input.apply_event(&InputEvent::MouseWheel {
            window: win,
            delta: [0.0, 4.0],
        });
        input.apply_event(&InputEvent::GamepadConnected { gamepad_id: 2 });
        input.apply_event(&InputEvent::GamepadAxis {
            gamepad_id: 2,
            axis: GamepadAxis::RightTrigger,
            value: 1.0,
        });

        assert_eq!(actions.axis_1d("lean", &input), 1.0);
        assert!((actions.axis_1d("zoom", &input) - 2.0).abs() < 1e-5);
        assert!((actions.axis_1d("throttle", &input) - 1.0).abs() < 1e-5);

        let doc = ActionMapDocument::from_action_map(&actions);
        let ron = doc.to_ron_pretty().unwrap();
        let parsed = ActionMapDocument::from_ron(&ron).unwrap();
        assert_eq!(parsed, doc);
        assert_eq!(parsed.to_action_map(), actions);
    }

    #[test]
    fn gamepad_axis_threshold_handles_triggers_negative_sticks_and_ron_roundtrip() {
        let mut map = ActionMap::new();
        map.bind_action("shoot", InputBinding::MouseButton(MouseButton::Left))
            .bind_action(
                "shoot",
                InputBinding::GamepadAxisThreshold {
                    gamepad_id: None,
                    axis: GamepadAxis::RightTrigger,
                    threshold: 0.5,
                },
            )
            .bind_action(
                "dash_left",
                InputBinding::GamepadAxisThreshold {
                    gamepad_id: Some(0),
                    axis: GamepadAxis::LeftStickX,
                    threshold: -0.5,
                },
            );

        let mut input = InputState::new();
        input.apply_event(&InputEvent::GamepadConnected { gamepad_id: 0 });
        assert!(!map.is_action_down("shoot", &input));

        // Partial pull below threshold -> still Released.
        input.begin_frame();
        input.apply_event(&InputEvent::GamepadAxis {
            gamepad_id: 0,
            axis: GamepadAxis::RightTrigger,
            value: 0.3,
        });
        assert!(!map.is_action_down("shoot", &input));

        // Pull past threshold -> JustPressed.
        input.begin_frame();
        input.apply_event(&InputEvent::GamepadAxis {
            gamepad_id: 0,
            axis: GamepadAxis::RightTrigger,
            value: 0.85,
        });
        assert!(map.is_action_just_pressed("shoot", &input));
        assert!(map.is_action_down("shoot", &input));

        // Next frame still past threshold -> Held, not JustPressed.
        input.begin_frame();
        assert!(!map.is_action_just_pressed("shoot", &input));
        assert!(map.is_action_down("shoot", &input));

        // Negative stick threshold crossing.
        input.apply_event(&InputEvent::GamepadAxis {
            gamepad_id: 0,
            axis: GamepadAxis::LeftStickX,
            value: -0.8,
        });
        assert!(map.is_action_just_pressed("dash_left", &input));
        assert!(map.is_action_down("dash_left", &input));

        // Focus loss on a subsequent frame releases held threshold bindings.
        input.begin_frame();
        input.release_all_held();
        assert!(map.is_action_just_released("shoot", &input));
        assert!(map.is_action_just_released("dash_left", &input));
        assert!(!map.is_action_down("shoot", &input));

        // RON roundtrip preserves GamepadAxisThreshold.
        let doc = ActionMapDocument::from_action_map(&map);
        let ron = doc.to_ron_pretty().expect("serialize");
        let parsed = ActionMapDocument::from_ron(&ron).expect("deserialize");
        assert_eq!(parsed, doc);
    }

    #[test]
    fn action_map_overrides_preserve_engine_defaults_unless_overridden() {
        let mut defaults = ActionMap::new();
        defaults
            .bind_action("quit", InputBinding::Key(KeyCode::Escape))
            .bind_action("console_toggle", InputBinding::Key(KeyCode::Backquote));

        let mut game = ActionMap::new();
        game.bind_action("jump", InputBinding::Key(KeyCode::Space))
            .bind_action("quit", InputBinding::Key(KeyCode::KeyQ));

        let merged = defaults.with_overrides(&game);
        assert_eq!(
            merged.actions().get("quit"),
            Some(&vec![InputBinding::Key(KeyCode::KeyQ)])
        );
        assert_eq!(
            merged.actions().get("console_toggle"),
            Some(&vec![InputBinding::Key(KeyCode::Backquote)])
        );
        assert_eq!(
            merged.actions().get("jump"),
            Some(&vec![InputBinding::Key(KeyCode::Space)])
        );
    }
}
