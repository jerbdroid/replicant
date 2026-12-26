//! Bidirectional/one-way mapping from GPUI keyboard and mouse events to
//! `replicant_platform` [`KeyCode`] and [`MouseButton`] types.
//!
//! Shared by Play-In-Editor (PIE) input forwarding in [`crate::ui::ViewportPanel`]
//! and interactive "Listen for key/mouse" binding capture in [`crate::ui::ActionMapEditorPanel`].

use gpui::{Keystroke, MouseButton as GpuiMouseButton, NavigationDirection};
use replicant::{KeyCode, MouseButton};

/// Maps a GPUI [`Keystroke`] (from `KeyDownEvent` / `KeyUpEvent`) to a Replicant [`KeyCode`].
#[must_use]
pub fn gpui_keystroke_to_key_code(ks: &Keystroke) -> Option<KeyCode> {
    gpui_key_str_to_key_code(&ks.key)
}

/// Maps a GPUI key identifier string (lowercase) to a Replicant [`KeyCode`].
#[must_use]
pub fn gpui_key_str_to_key_code(key: &str) -> Option<KeyCode> {
    let lower = key.to_ascii_lowercase();
    let code = match lower.as_str() {
        "a" => KeyCode::KeyA,
        "b" => KeyCode::KeyB,
        "c" => KeyCode::KeyC,
        "d" => KeyCode::KeyD,
        "e" => KeyCode::KeyE,
        "f" => KeyCode::KeyF,
        "g" => KeyCode::KeyG,
        "h" => KeyCode::KeyH,
        "i" => KeyCode::KeyI,
        "j" => KeyCode::KeyJ,
        "k" => KeyCode::KeyK,
        "l" => KeyCode::KeyL,
        "m" => KeyCode::KeyM,
        "n" => KeyCode::KeyN,
        "o" => KeyCode::KeyO,
        "p" => KeyCode::KeyP,
        "q" => KeyCode::KeyQ,
        "r" => KeyCode::KeyR,
        "s" => KeyCode::KeyS,
        "t" => KeyCode::KeyT,
        "u" => KeyCode::KeyU,
        "v" => KeyCode::KeyV,
        "w" => KeyCode::KeyW,
        "x" => KeyCode::KeyX,
        "y" => KeyCode::KeyY,
        "z" => KeyCode::KeyZ,
        "0" | ")" => KeyCode::Digit0,
        "1" | "!" => KeyCode::Digit1,
        "2" | "@" => KeyCode::Digit2,
        "3" | "#" => KeyCode::Digit3,
        "4" | "$" => KeyCode::Digit4,
        "5" | "%" => KeyCode::Digit5,
        "6" | "^" => KeyCode::Digit6,
        "7" | "&" => KeyCode::Digit7,
        "8" | "*" => KeyCode::Digit8,
        "9" | "(" => KeyCode::Digit9,
        "escape" | "esc" => KeyCode::Escape,
        "space" | " " => KeyCode::Space,
        "enter" | "return" => KeyCode::Enter,
        "tab" => KeyCode::Tab,
        "backspace" => KeyCode::Backspace,
        "up" | "arrowup" => KeyCode::ArrowUp,
        "down" | "arrowdown" => KeyCode::ArrowDown,
        "left" | "arrowleft" => KeyCode::ArrowLeft,
        "right" | "arrowright" => KeyCode::ArrowRight,
        "shift" | "shiftleft" => KeyCode::ShiftLeft,
        "shiftright" => KeyCode::ShiftRight,
        "control" | "ctrl" | "controlleft" => KeyCode::ControlLeft,
        "controlright" => KeyCode::ControlRight,
        "alt" | "altleft" => KeyCode::AltLeft,
        "altright" => KeyCode::AltRight,
        "super" | "platform" | "meta" | "superleft" => KeyCode::SuperLeft,
        "superright" => KeyCode::SuperRight,
        "f1" => KeyCode::F1,
        "f2" => KeyCode::F2,
        "f3" => KeyCode::F3,
        "f4" => KeyCode::F4,
        "f5" => KeyCode::F5,
        "f6" => KeyCode::F6,
        "f7" => KeyCode::F7,
        "f8" => KeyCode::F8,
        "f9" => KeyCode::F9,
        "f10" => KeyCode::F10,
        "f11" => KeyCode::F11,
        "f12" => KeyCode::F12,
        "`" | "~" | "backquote" => KeyCode::Backquote,
        "-" | "_" | "minus" => KeyCode::Minus,
        "=" | "+" | "equal" => KeyCode::Equal,
        "[" | "{" | "bracketleft" => KeyCode::BracketLeft,
        "]" | "}" | "bracketright" => KeyCode::BracketRight,
        "\\" | "|" | "backslash" => KeyCode::Backslash,
        ";" | ":" | "semicolon" => KeyCode::Semicolon,
        "'" | "\"" | "quote" => KeyCode::Quote,
        "," | "<" | "comma" => KeyCode::Comma,
        "." | ">" | "period" => KeyCode::Period,
        "/" | "?" | "slash" => KeyCode::Slash,
        "capslock" => KeyCode::CapsLock,
        "delete" | "del" => KeyCode::Delete,
        "insert" => KeyCode::Insert,
        "home" => KeyCode::Home,
        "end" => KeyCode::End,
        "pageup" => KeyCode::PageUp,
        "pagedown" => KeyCode::PageDown,
        _ => return None,
    };
    Some(code)
}

/// Maps a GPUI [`gpui::MouseButton`] to a Replicant [`MouseButton`].
#[must_use]
pub fn gpui_mouse_button_to_platform(button: GpuiMouseButton) -> MouseButton {
    match button {
        GpuiMouseButton::Left => MouseButton::Left,
        GpuiMouseButton::Right => MouseButton::Right,
        GpuiMouseButton::Middle => MouseButton::Middle,
        GpuiMouseButton::Navigate(NavigationDirection::Back) => MouseButton::Back,
        GpuiMouseButton::Navigate(NavigationDirection::Forward) => MouseButton::Forward,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_common_gpui_keys_and_mouse_buttons() {
        assert_eq!(gpui_key_str_to_key_code("w"), Some(KeyCode::KeyW));
        assert_eq!(gpui_key_str_to_key_code("space"), Some(KeyCode::Space));
        assert_eq!(gpui_key_str_to_key_code("up"), Some(KeyCode::ArrowUp));
        assert_eq!(gpui_key_str_to_key_code("f12"), Some(KeyCode::F12));
        assert_eq!(gpui_key_str_to_key_code("unknown_xyz"), None);

        assert_eq!(
            gpui_mouse_button_to_platform(GpuiMouseButton::Left),
            MouseButton::Left
        );
        assert_eq!(
            gpui_mouse_button_to_platform(GpuiMouseButton::Navigate(NavigationDirection::Back)),
            MouseButton::Back
        );
    }
}
