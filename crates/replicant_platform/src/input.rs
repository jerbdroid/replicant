use std::collections::HashMap;

use crate::event::InputEvent;

/// Physical keyboard scan-code independent of user keyboard layout (WASD works on AZERTY/Dvorak).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
    Back,
    Forward,
    Other(u8),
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GamepadAxis {
    LeftStickX = 0,
    LeftStickY = 1,
    RightStickX = 2,
    RightStickY = 3,
    LeftTrigger = 4,
    RightTrigger = 5,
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

    /// Returns the deadzone-filtered, rescaled axis value.
    ///
    /// Sticks are rescaled into `[-1.0, 1.0]` using `self.deadzone`;
    /// triggers are rescaled into `[0.0, 1.0]` using `self.trigger_deadzone`.
    pub fn axis(&self, axis: GamepadAxis) -> f32 {
        match axis {
            GamepadAxis::LeftTrigger | GamepadAxis::RightTrigger => {
                apply_trigger_deadzone(self.axes[axis as usize], self.trigger_deadzone)
            }
            _ => apply_axis_deadzone(self.axes[axis as usize], self.deadzone),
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InputBinding {
    Key(KeyCode),
    MouseButton(MouseButton),
    GamepadButton {
        gamepad_id: u32,
        button: GamepadButton,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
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
        gamepad_id: u32,
    },
    GamepadRightStick {
        gamepad_id: u32,
    },
}

/// Semantic action and 2D axis mapper (`Send + Sync + 'static` for `cerberus` ECS resources).
#[derive(Debug, Clone, Default)]
pub struct ActionMap {
    actions: HashMap<String, Vec<InputBinding>>,
    axes_2d: HashMap<String, Vec<Axis2DSource>>,
}

impl ActionMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bind_action(&mut self, action: impl Into<String>, binding: InputBinding) -> &mut Self {
        self.actions.entry(action.into()).or_default().push(binding);
        self
    }

    pub fn bind_axis_2d(&mut self, axis: impl Into<String>, source: Axis2DSource) -> &mut Self {
        self.axes_2d.entry(axis.into()).or_default().push(source);
        self
    }

    pub fn action_names(&self) -> impl Iterator<Item = &str> {
        self.actions.keys().map(String::as_str)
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
                    if let Some(pad) = input.gamepad(gamepad_id) {
                        let [sx, sy] = pad.left_stick();
                        x += sx;
                        y += sy;
                    }
                }
                Axis2DSource::GamepadRightStick { gamepad_id } => {
                    if let Some(pad) = input.gamepad(gamepad_id) {
                        let [sx, sy] = pad.right_stick();
                        x += sx;
                        y += sy;
                    }
                }
            }
        }
        [x, y]
    }

    fn binding_state(binding: InputBinding, input: &InputState) -> ButtonState {
        match binding {
            InputBinding::Key(key) => input.key_state(key),
            InputBinding::MouseButton(btn) => input.mouse_button_state(btn),
            InputBinding::GamepadButton { gamepad_id, button } => input
                .gamepad(gamepad_id)
                .map(|pad| pad.button_state(button))
                .unwrap_or_default(),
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
                    gamepad_id: 0,
                    button: GamepadButton::South,
                },
            )
            .bind_axis_2d("move", Axis2DSource::GamepadLeftStick { gamepad_id: 0 });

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
}
