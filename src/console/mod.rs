//! Interactive debug console state, line editor, commands, CVars, and log capture.

pub mod commands;
pub mod cvar;
pub mod logger;
pub mod parser;

use std::collections::VecDeque;

use cerberus::ecs::World;
use replicant_app::App;

pub use commands::{
    CommandFn, CommandRegistry, CompleterFn, ConsoleCommand, execute_command_line,
    register_builtin_commands,
};
pub use cvar::{
    CVarChangeHook, CVarEntry, CVarRegistry, CVarValue, IntoCVarValue, register_builtin_cvars,
    reset_cvar_in_world, set_cvar_in_world,
};
pub use logger::{CapturedLog, drain_captured_logs, install_console_logger};
pub use parser::{CommandArgs, levenshtein, split_command_lines, tokenize_command};

/// Visual severity level of a line in the console scrollback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsoleLevel {
    Command,
    Trace,
    Debug,
    Info,
    Warn,
    Error,
}

impl ConsoleLevel {
    /// Default sRGB RGBA8 foreground color for this level.
    #[must_use]
    pub const fn color(self) -> [u8; 4] {
        match self {
            Self::Command => [140, 210, 255, 255],
            Self::Trace => [145, 150, 165, 255],
            Self::Debug => [175, 185, 200, 255],
            Self::Info => [235, 240, 245, 255],
            Self::Warn => [255, 215, 95, 255],
            Self::Error => [255, 105, 105, 255],
        }
    }
}

impl From<log::Level> for ConsoleLevel {
    fn from(level: log::Level) -> Self {
        match level {
            log::Level::Error => Self::Error,
            log::Level::Warn => Self::Warn,
            log::Level::Info => Self::Info,
            log::Level::Debug => Self::Debug,
            log::Level::Trace => Self::Trace,
        }
    }
}

/// A single stored line in the console scrollback buffer.
#[derive(Debug, Clone)]
pub struct ConsoleLine {
    pub level: ConsoleLevel,
    pub text: String,
}

/// Output collector passed into command handlers.
#[derive(Debug, Default)]
pub struct ConsoleOutput {
    lines: Vec<(ConsoleLevel, String)>,
}

impl ConsoleOutput {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn info(&mut self, msg: impl Into<String>) {
        self.lines.push((ConsoleLevel::Info, msg.into()));
    }

    pub fn warn(&mut self, msg: impl Into<String>) {
        self.lines.push((ConsoleLevel::Warn, msg.into()));
    }

    pub fn error(&mut self, msg: impl Into<String>) {
        self.lines.push((ConsoleLevel::Error, msg.into()));
    }

    pub fn push(&mut self, level: ConsoleLevel, msg: impl Into<String>) {
        self.lines.push((level, msg.into()));
    }

    #[must_use]
    pub fn into_lines(self) -> Vec<(ConsoleLevel, String)> {
        self.lines
    }
}

/// UTF-8 safe single-line text editor with byte-aligned cursor.
#[derive(Debug, Default, Clone)]
pub struct LineEditor {
    buffer: String,
    cursor: usize,
}

impl LineEditor {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub fn text(&self) -> &str {
        &self.buffer
    }

    #[inline]
    #[must_use]
    pub fn cursor_byte(&self) -> usize {
        self.cursor
    }

    /// Number of Unicode scalar values before the cursor.
    #[must_use]
    pub fn cursor_chars(&self) -> usize {
        self.buffer[..self.cursor].chars().count()
    }

    pub fn clear(&mut self) {
        self.buffer.clear();
        self.cursor = 0;
    }

    pub fn set_text(&mut self, s: impl Into<String>) {
        self.buffer = s.into();
        self.cursor = self.buffer.len();
    }

    pub fn take(&mut self) -> String {
        self.cursor = 0;
        std::mem::take(&mut self.buffer)
    }

    pub fn insert_char(&mut self, ch: char) {
        self.buffer.insert(self.cursor, ch);
        self.cursor += ch.len_utf8();
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let prev = self.prev_char_boundary(self.cursor);
        self.buffer.drain(prev..self.cursor);
        self.cursor = prev;
    }

    pub fn delete(&mut self) {
        if self.cursor >= self.buffer.len() {
            return;
        }
        let next = self.next_char_boundary(self.cursor);
        self.buffer.drain(self.cursor..next);
    }

    pub fn move_left(&mut self) {
        self.cursor = self.prev_char_boundary(self.cursor);
    }

    pub fn move_right(&mut self) {
        self.cursor = self.next_char_boundary(self.cursor);
    }

    pub fn move_word_left(&mut self) {
        let mut pos = self.cursor;
        while pos > 0 {
            let prev = self.prev_char_boundary(pos);
            if !self.buffer[prev..pos].chars().all(char::is_whitespace) {
                break;
            }
            pos = prev;
        }
        while pos > 0 {
            let prev = self.prev_char_boundary(pos);
            if self.buffer[prev..pos].chars().all(char::is_whitespace) {
                break;
            }
            pos = prev;
        }
        self.cursor = pos;
    }

    pub fn move_word_right(&mut self) {
        let len = self.buffer.len();
        let mut pos = self.cursor;
        while pos < len {
            let next = self.next_char_boundary(pos);
            if self.buffer[pos..next].chars().all(char::is_whitespace) {
                break;
            }
            pos = next;
        }
        while pos < len {
            let next = self.next_char_boundary(pos);
            if !self.buffer[pos..next].chars().all(char::is_whitespace) {
                break;
            }
            pos = next;
        }
        self.cursor = pos;
    }

    pub fn move_home(&mut self) {
        self.cursor = 0;
    }

    pub fn move_end(&mut self) {
        self.cursor = self.buffer.len();
    }

    fn prev_char_boundary(&self, idx: usize) -> usize {
        self.buffer[..idx]
            .char_indices()
            .next_back()
            .map_or(0, |(i, _)| i)
    }

    fn next_char_boundary(&self, idx: usize) -> usize {
        self.buffer[idx..]
            .chars()
            .next()
            .map_or(self.buffer.len(), |c| idx + c.len_utf8())
    }
}

/// Queue of submitted command strings waiting for exclusive `&mut World` execution.
#[derive(Debug, Default)]
pub struct PendingConsoleCommands {
    queue: VecDeque<String>,
}

impl PendingConsoleCommands {
    pub fn push(&mut self, line: String) {
        if !line.trim().is_empty() {
            self.queue.push_back(line);
        }
    }

    pub fn pop(&mut self) -> Option<String> {
        self.queue.pop_front()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}

/// Primary debug console state resource.
pub struct Console {
    pub open: bool,
    /// Smoothed open animation progress in `[0.0, 1.0]`.
    pub anim: f32,
    pub input: LineEditor,
    history: VecDeque<String>,
    max_history: usize,
    history_cursor: Option<usize>,
    saved_draft: String,
    scrollback: VecDeque<ConsoleLine>,
    max_scrollback: usize,
    /// Lines scrolled up from the bottom (`0` = pinned to newest line).
    pub scroll_offset: usize,
    /// Suppresses the toggle key's `CharCommitted` (e.g. `` ` ``) on the frame it opens.
    pub(crate) ignore_next_char: Option<char>,
}

impl Default for Console {
    fn default() -> Self {
        Self::new(4096, 256)
    }
}

impl Console {
    #[must_use]
    pub fn new(max_scrollback: usize, max_history: usize) -> Self {
        Self {
            open: false,
            anim: 0.0,
            input: LineEditor::new(),
            history: VecDeque::with_capacity(max_history.min(256)),
            max_history: max_history.max(1),
            history_cursor: None,
            saved_draft: String::new(),
            scrollback: VecDeque::with_capacity(max_scrollback.min(512)),
            max_scrollback: max_scrollback.max(16),
            scroll_offset: 0,
            ignore_next_char: None,
        }
    }

    pub fn toggle(&mut self) {
        self.open = !self.open;
    }

    pub fn close(&mut self) {
        self.open = false;
    }

    pub fn push_line(&mut self, level: ConsoleLevel, text: impl Into<String>) {
        let text = text.into();
        for sub in text.split('\n') {
            if self.scrollback.len() >= self.max_scrollback {
                self.scrollback.pop_front();
            }
            self.scrollback.push_back(ConsoleLine {
                level,
                text: sub.to_string(),
            });
            if self.scroll_offset > 0 {
                self.scroll_offset = (self.scroll_offset + 1).min(self.scrollback.len());
            }
        }
    }

    pub fn clear_scrollback(&mut self) {
        self.scrollback.clear();
        self.scroll_offset = 0;
    }

    #[must_use]
    pub fn scrollback(&self) -> &VecDeque<ConsoleLine> {
        &self.scrollback
    }

    #[must_use]
    pub fn history(&self) -> &VecDeque<String> {
        &self.history
    }

    pub fn record_history(&mut self, line: &str) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.history.back().is_some_and(|last| last == trimmed) {
            return;
        }
        if self.history.len() >= self.max_history {
            self.history.pop_front();
        }
        self.history.push_back(trimmed.to_string());
        self.history_cursor = None;
        self.saved_draft.clear();
    }

    pub fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let next_idx = match self.history_cursor {
            None => {
                self.saved_draft = self.input.text().to_string();
                self.history.len() - 1
            }
            Some(0) => 0,
            Some(i) => i - 1,
        };
        self.history_cursor = Some(next_idx);
        let entry = self.history[next_idx].clone();
        self.input.set_text(entry);
    }

    pub fn history_next(&mut self) {
        let Some(idx) = self.history_cursor else {
            return;
        };
        if idx + 1 >= self.history.len() {
            self.history_cursor = None;
            let draft = std::mem::take(&mut self.saved_draft);
            self.input.set_text(draft);
        } else {
            let next_idx = idx + 1;
            self.history_cursor = Some(next_idx);
            let entry = self.history[next_idx].clone();
            self.input.set_text(entry);
        }
    }

    pub fn scroll_up(&mut self, lines: usize) {
        let max_off = self.scrollback.len().saturating_sub(1);
        self.scroll_offset = self.scroll_offset.saturating_add(lines).min(max_off);
    }

    pub fn scroll_down(&mut self, lines: usize) {
        self.scroll_offset = self.scroll_offset.saturating_sub(lines);
    }

    /// Performs tab completion against registered commands and CVars.
    pub fn tab_complete(&mut self, commands: &CommandRegistry, cvars: &CVarRegistry) {
        let text = self.input.text().to_string();
        let trimmed = text.trim_start();
        if trimmed.contains(char::is_whitespace) {
            // Complete second token as CVar name for `get`/`set`/`reset`/`help`.
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            if parts.len() == 2
                && matches!(parts[0], "get" | "set" | "reset" | "help")
                && !text.ends_with(' ')
            {
                let prefix = parts[1];
                let mut matches: Vec<&str> = cvars
                    .names()
                    .filter(|n| n.starts_with(prefix))
                    .collect();
                if parts[0] == "help" {
                    matches.extend(commands.names().filter(|n| n.starts_with(prefix)));
                }
                matches.sort_unstable();
                matches.dedup();
                self.apply_completion(Some(parts[0]), prefix, &matches);
            }
            return;
        }

        let mut matches: Vec<&str> = commands
            .names()
            .chain(cvars.names())
            .filter(|n| n.starts_with(trimmed))
            .collect();
        matches.sort_unstable();
        matches.dedup();
        self.apply_completion(None, trimmed, &matches);
    }

    fn apply_completion(&mut self, head: Option<&str>, prefix: &str, matches: &[&str]) {
        if matches.is_empty() {
            return;
        }
        if matches.len() == 1 {
            let completed = match head {
                Some(h) => format!("{h} {} ", matches[0]),
                None => format!("{} ", matches[0]),
            };
            self.input.set_text(completed);
            return;
        }
        let lcp = longest_common_prefix(matches);
        if lcp.len() > prefix.len() {
            let completed = match head {
                Some(h) => format!("{h} {lcp}"),
                None => lcp,
            };
            self.input.set_text(completed);
        } else {
            self.push_line(ConsoleLevel::Info, matches.join("  "));
        }
    }
}

fn longest_common_prefix(items: &[&str]) -> String {
    let Some((first, rest)) = items.split_first() else {
        return String::new();
    };
    let mut prefix = (*first).to_string();
    for item in rest {
        let common_len = prefix
            .char_indices()
            .zip(item.chars())
            .take_while(|((_, a), b)| a == b)
            .map(|((idx, ch), _)| idx + ch.len_utf8())
            .last()
            .unwrap_or(0);
        prefix.truncate(common_len);
        if prefix.is_empty() {
            break;
        }
    }
    prefix
}

/// Extension methods on [`App`] for ergonomically registering console commands and CVars.
pub trait ConsoleAppExt {
    fn add_console_command(
        &mut self,
        name: &'static str,
        help: &'static str,
        handler: impl Fn(&mut World, &CommandArgs, &mut ConsoleOutput) -> Result<(), String>
        + Send
        + Sync
        + 'static,
    ) -> &mut Self;

    fn register_cvar<T: IntoCVarValue>(
        &mut self,
        name: &'static str,
        default: T,
        help: &'static str,
    ) -> &mut Self;
}

impl ConsoleAppExt for App {
    fn add_console_command(
        &mut self,
        name: &'static str,
        help: &'static str,
        handler: impl Fn(&mut World, &CommandArgs, &mut ConsoleOutput) -> Result<(), String>
        + Send
        + Sync
        + 'static,
    ) -> &mut Self {
        if !self.world().contains_resource::<CommandRegistry>() {
            self.init_resource::<CommandRegistry>();
        }
        if let Some(reg) = self.world_mut().resource_mut::<CommandRegistry>() {
            reg.register(name, help, name, handler);
        }
        self
    }

    fn register_cvar<T: IntoCVarValue>(
        &mut self,
        name: &'static str,
        default: T,
        help: &'static str,
    ) -> &mut Self {
        if !self.world().contains_resource::<CVarRegistry>() {
            self.init_resource::<CVarRegistry>();
        }
        if let Some(reg) = self.world_mut().resource_mut::<CVarRegistry>() {
            reg.register(name, default, help);
        }
        self
    }
}
