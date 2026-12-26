//! Shared blinking block cursor (`█`) timer and rendering helpers for editor text inputs.

use std::time::Duration;

use gpui::{Context, Hsla, IntoElement, ParentElement, Styled, Task, div, rgba};

/// Unicode FULL BLOCK (`█`) used as the editor's blinking cursor glyph.
pub const CURSOR_CHAR: &str = "█";

/// Standard caret blink half-period (on/off toggle interval).
pub const CURSOR_BLINK_INTERVAL: Duration = Duration::from_millis(530);

/// Manages a blinking cursor timer tied to the lifetime of a GPUI view.
///
/// The timer stops automatically (zero idle wakeups) when [`stop`](Self::stop)
/// is called or when the owning view is dropped.
pub struct CursorBlink {
    visible: bool,
    generation: u64,
    task: Option<Task<()>>,
}

impl Default for CursorBlink {
    fn default() -> Self {
        Self::new()
    }
}

impl CursorBlink {
    pub fn new() -> Self {
        Self {
            visible: false,
            generation: 0,
            task: None,
        }
    }

    pub fn is_visible(&self) -> bool {
        self.visible
    }

    /// Shows the cursor immediately and restarts the blink timer so it stays
    /// visible while the user is actively typing or moving the caret.
    pub fn reset<T: 'static>(
        &mut self,
        cx: &mut Context<T>,
        get_blink: fn(&mut T) -> &mut CursorBlink,
    ) {
        self.visible = true;
        self.generation = self.generation.wrapping_add(1);
        let generation = self.generation;
        self.task = Some(cx.spawn(async move |weak, cx| {
            loop {
                cx.background_executor().timer(CURSOR_BLINK_INTERVAL).await;
                let keep_going = weak
                    .update(cx, |this, cx| {
                        let blink = get_blink(this);
                        if blink.generation != generation {
                            return false;
                        }
                        blink.visible = !blink.visible;
                        cx.notify();
                        true
                    })
                    .unwrap_or(false);
                if !keep_going {
                    break;
                }
            }
        }));
    }

    /// Stops blinking and hides the cursor, cancelling the background timer.
    pub fn stop(&mut self) {
        self.visible = false;
        self.generation = self.generation.wrapping_add(1);
        self.task = None;
    }

    /// Synchronizes the blink timer with whether an input surface is currently
    /// active/focused. Safe to call during `render` (does not notify synchronously).
    pub fn sync_active<T: 'static>(
        &mut self,
        active: bool,
        cx: &mut Context<T>,
        get_blink: fn(&mut T) -> &mut CursorBlink,
    ) {
        if active {
            if self.task.is_none() {
                self.reset(cx, get_blink);
            }
        } else if self.task.is_some() || self.visible {
            self.stop();
        }
    }
}

/// Renders a literal `█` block cursor without horizontal layout jitter when blinking off.
pub fn render_block_cursor(visible: bool, color: Hsla) -> impl IntoElement {
    let transparent: Hsla = rgba(0x00000000).into();
    div()
        .flex_none()
        .text_color(if visible { color } else { transparent })
        .child(CURSOR_CHAR)
}

/// Renders single-line text with a blinking block cursor at `cursor_byte`.
///
/// When the cursor sits **on** an existing character, that character is rendered
/// as an inverted block cell (same advance width so trailing characters never shift).
/// When the cursor is **at the end** of the text, a literal `█` glyph is drawn.
pub fn render_text_with_block_cursor(
    text: &str,
    cursor_byte: usize,
    visible: bool,
    cursor_bg: Hsla,
    inverted_fg: Hsla,
) -> impl IntoElement {
    let idx = cursor_byte.min(text.len());
    let before = text[..idx].to_string();
    let tail = &text[idx..];

    let mut row = div().flex().items_center().child(before);
    if let Some(ch) = tail.chars().next() {
        let after = tail[ch.len_utf8()..].to_string();
        let cell = if visible {
            div()
                .bg(cursor_bg)
                .text_color(inverted_fg)
                .child(ch.to_string())
        } else {
            div().child(ch.to_string())
        };
        row = row.child(cell).child(after);
    } else {
        row = row.child(render_block_cursor(visible, cursor_bg));
    }
    row
}
