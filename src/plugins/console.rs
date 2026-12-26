//! Opt-in interactive debug console plugin (`ConsolePlugin`).
//!
//! Provides a drop-down Quake-style console with scrollback, UTF-8 line editing,
//! command history, tab completion, CVars, exclusive `&mut World` command execution,
//! and thread-safe `log` crate capture.
//!
//! Pairs with [`TextPlugin`](crate::plugins::TextPlugin) for on-screen rendering,
//! and degrades gracefully to headless mode if `TextPlugin` is not registered.

use cerberus::ecs::World;
use cerberus::events::EventReader;
use cerberus::scheduler::{Res, ResMut};
use glam::Vec2;
use log::LevelFilter;
use replicant_app::{
    App, AppError, IntoSystemConfigs, Plugin, PreUpdateSet, ScheduleLabel, SystemSet, Time,
};
use replicant_platform::{ActionMap, InputBinding, InputEvent, InputState, KeyCode};
use replicant_text::{Rect, TextLayoutOptions, TextStyle, Wrap};

use crate::console::{
    CVarRegistry, CommandRegistry, Console, ConsoleLevel, PendingConsoleCommands,
    drain_captured_logs, execute_command_line, install_console_logger, register_builtin_commands,
    register_builtin_cvars,
};
use crate::input_map::ActiveActionMap;
use crate::plugins::text::{DebugText, TextPlugin, TextScale};

/// System set containing [`console_execute_system`] so rendering and game systems
/// can explicitly order themselves relative to console command execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConsoleExecuteSet;
impl SystemSet for ConsoleExecuteSet {}

/// Overlay sort layer reserved for the debug console (draws above normal `DebugText`).
pub const CONSOLE_OVERLAY_LAYER: u32 = u32::MAX - 1;

/// Overlay sort layer for the built-in FPS HUD (`hud.fps` CVar).
pub const FPS_HUD_OVERLAY_LAYER: u32 = u32::MAX - 2;

/// Resource holding configurable keybindings for [`ConsolePlugin`].
#[derive(Debug, Clone)]
pub struct ConsoleConfig {
    pub toggle_keys: Vec<KeyCode>,
    pub open_speed: f32,
}

impl Default for ConsoleConfig {
    fn default() -> Self {
        Self {
            toggle_keys: vec![KeyCode::Backquote, KeyCode::F1],
            open_speed: 10.0,
        }
    }
}

/// Opt-in plugin adding the interactive debug console, CVars, command registry,
/// and `log` crate capture.
#[derive(Debug, Clone)]
pub struct ConsolePlugin {
    /// Keys that toggle the console open/closed (default: `` ` `` and `F1`).
    pub toggle_keys: Vec<KeyCode>,
    /// Maximum scrollback lines retained.
    pub max_scrollback: usize,
    /// Maximum command history entries retained.
    pub max_history: usize,
    /// Install the global `log` crate backend feeding the console scrollback (default: `true`).
    pub install_logger: bool,
    /// Maximum `log` level captured when `install_logger` is enabled.
    pub log_level: LevelFilter,
    /// Also echo captured `log` records to stderr.
    pub echo_logs_to_stderr: bool,
    /// Slide open/close animation speed (units/sec).
    pub open_speed: f32,
}

impl Default for ConsolePlugin {
    fn default() -> Self {
        Self {
            toggle_keys: vec![KeyCode::Backquote, KeyCode::F1],
            max_scrollback: 4096,
            max_history: 256,
            install_logger: true,
            log_level: LevelFilter::Info,
            echo_logs_to_stderr: false,
            open_speed: 10.0,
        }
    }
}

impl Plugin for ConsolePlugin {
    fn build(&self, app: &mut App) {
        if self.install_logger {
            install_console_logger(self.log_level, self.echo_logs_to_stderr);
        }

        if !app.world().contains_resource::<Console>() {
            let mut con = Console::new(self.max_scrollback, self.max_history);
            con.push_line(
                ConsoleLevel::Info,
                "Replicant Debug Console ready. Type 'help' for commands.",
            );
            app.insert_resource(con);
        }

        if !app.world().contains_resource::<CommandRegistry>() {
            app.init_resource::<CommandRegistry>();
        }
        if let Some(reg) = app.world_mut().resource_mut::<CommandRegistry>() {
            register_builtin_commands(reg);
        }

        if !app.world().contains_resource::<CVarRegistry>() {
            app.init_resource::<CVarRegistry>();
        }
        if let Some(reg) = app.world_mut().resource_mut::<CVarRegistry>() {
            register_builtin_cvars(reg);
        }

        app.init_resource::<PendingConsoleCommands>()
            .insert_resource(ConsoleConfig {
                toggle_keys: self.toggle_keys.clone(),
                open_speed: self.open_speed,
            });
    }

    fn finish(&self, app: &mut App) -> Result<(), AppError> {
        if let Some(actions) = app.world_mut().resource_mut::<ActionMap>() {
            for &key in &self.toggle_keys {
                actions.bind_action("console_toggle", InputBinding::Key(key));
            }
        }
        app.init_resource::<ActiveActionMap>();
        if let Some(active) = app.world_mut().resource_mut::<ActiveActionMap>() {
            for &key in &self.toggle_keys {
                active.bind_engine_default_action("console_toggle", InputBinding::Key(key));
            }
        }

        let has_input = app
            .world()
            .contains_resource::<cerberus::events::Events<InputEvent>>()
            && app.world().contains_resource::<InputState>();

        if has_input {
            app.add_systems(
                ScheduleLabel::PreUpdate,
                console_input_system
                    .after(PreUpdateSet::PlatformPump)
                    .before(PreUpdateSet::Input),
            );
        }

        app.add_systems(
            ScheduleLabel::Update,
            console_execute_system.in_set(ConsoleExecuteSet),
        )
        .add_systems(ScheduleLabel::PostUpdate, console_drain_log_system);

        if app.is_plugin_added::<TextPlugin>() || app.world().contains_resource::<DebugText>() {
            app.add_systems(
                ScheduleLabel::Update,
                (console_render_system, fps_hud_system).after(ConsoleExecuteSet),
            );
        } else {
            log::warn!(
                "ConsolePlugin added without TextPlugin; console will run headlessly without on-screen rendering."
            );
        }

        Ok(())
    }
}

/// Processes keyboard & mouse-wheel input for the debug console and suppresses
/// keyboard state for downstream systems whenever the console captures focus.
pub fn console_input_system(
    mut events: EventReader<InputEvent>,
    mut input: ResMut<InputState>,
    mut console: ResMut<Console>,
    config: Res<ConsoleConfig>,
    commands: Res<CommandRegistry>,
    cvars: Res<CVarRegistry>,
    mut pending: ResMut<PendingConsoleCommands>,
) {
    let ctrl_down =
        input.is_key_down(KeyCode::ControlLeft) || input.is_key_down(KeyCode::ControlRight);
    let mut captured_this_frame = console.open;

    for ev in events.read() {
        match *ev {
            InputEvent::Key {
                physical_key,
                pressed: true,
                repeat,
                ..
            } => {
                if !repeat && config.toggle_keys.contains(&physical_key) {
                    console.toggle();
                    if console.open && physical_key == KeyCode::Backquote {
                        console.ignore_next_char = Some('`');
                    }
                    captured_this_frame = true;
                    continue;
                }

                if !console.open {
                    continue;
                }
                captured_this_frame = true;

                match physical_key {
                    KeyCode::Escape => {
                        console.close();
                    }
                    KeyCode::Backspace => console.input.backspace(),
                    KeyCode::Delete => console.input.delete(),
                    KeyCode::ArrowLeft => {
                        if ctrl_down {
                            console.input.move_word_left();
                        } else {
                            console.input.move_left();
                        }
                    }
                    KeyCode::ArrowRight => {
                        if ctrl_down {
                            console.input.move_word_right();
                        } else {
                            console.input.move_right();
                        }
                    }
                    KeyCode::Home => console.input.move_home(),
                    KeyCode::End => console.input.move_end(),
                    KeyCode::ArrowUp => console.history_prev(),
                    KeyCode::ArrowDown => console.history_next(),
                    KeyCode::PageUp => console.scroll_up(6),
                    KeyCode::PageDown => console.scroll_down(6),
                    KeyCode::Tab => console.tab_complete(&commands, &cvars),
                    KeyCode::KeyL if ctrl_down => console.clear_scrollback(),
                    KeyCode::Enter => {
                        let line = console.input.take();
                        let trimmed = line.trim();
                        if !trimmed.is_empty() {
                            console.push_line(ConsoleLevel::Command, format!("> {trimmed}"));
                            console.record_history(trimmed);
                            console.scroll_offset = 0;
                            pending.push(trimmed.to_string());
                        }
                    }
                    _ => {}
                }
            }
            InputEvent::CharCommitted { character, .. } => {
                if !console.open {
                    continue;
                }
                if let Some(ignored) = console.ignore_next_char.take()
                    && (character == ignored || (ignored == '`' && character == '~'))
                {
                    continue;
                }
                if !character.is_control() {
                    console.input.insert_char(character);
                }
                captured_this_frame = true;
            }
            InputEvent::MouseWheel { delta, .. } => {
                if console.open {
                    if delta[1] > 0.0 {
                        console.scroll_up(3);
                    } else if delta[1] < 0.0 {
                        console.scroll_down(3);
                    }
                }
            }
            _ => {}
        }
    }

    // Clear one-shot toggle char suppression if no CharCommitted arrived on that frame.
    console.ignore_next_char = None;

    if captured_this_frame || console.open {
        input.suppress_keyboard();
    }
}

/// Exclusive `&mut World` system executing all queued console commands.
pub fn console_execute_system(world: &mut World) {
    loop {
        let next = world
            .resource_mut::<PendingConsoleCommands>()
            .and_then(PendingConsoleCommands::pop);
        let Some(line) = next else {
            break;
        };
        execute_command_line(world, &line);
    }
}

/// Drains log records emitted by the `log` facade from any thread into [`Console`].
pub fn console_drain_log_system(mut console: ResMut<Console>) {
    let mut batch = Vec::new();
    drain_captured_logs(&mut batch);
    for rec in batch {
        let level = ConsoleLevel::from(rec.level);
        console.push_line(level, format!("[{}] {}", rec.target, rec.message));
    }
}

/// Renders the drop-down console overlay into [`DebugText`].
pub fn console_render_system(
    mut console: ResMut<Console>,
    config: Res<ConsoleConfig>,
    cvars: Res<CVarRegistry>,
    time: Res<Time>,
    scale: Res<TextScale>,
    mut text: ResMut<DebugText>,
) {
    let dt = time.raw_delta_secs().min(0.1);
    let target = if console.open { 1.0 } else { 0.0 };
    let step = (config.open_speed.max(1.0) * dt).min(1.0);
    if (console.anim - target).abs() <= step {
        console.anim = target;
    } else if console.anim < target {
        console.anim += step;
    } else {
        console.anim -= step;
    }

    if console.anim <= 0.001 {
        return;
    }

    // Smoothstep easing for the drop-down slide.
    let t = console.anim;
    let eased = t * t * (3.0 - 2.0 * t);

    let vp = scale.viewport_logical();
    let height_frac = cvars
        .get_f32("con.height")
        .unwrap_or(0.45)
        .clamp(0.15, 0.95);
    let bg_alpha = (cvars.get_f32("con.alpha").unwrap_or(0.86).clamp(0.0, 1.0) * 255.0) as u8;
    let font_size = cvars
        .get_f32("con.font_size")
        .unwrap_or(16.0)
        .clamp(8.0, 48.0);

    let panel_h = (vp.y * height_frac).max(80.0);
    let panel_y = -panel_h * (1.0 - eased);
    let pad = 8.0f32;

    let style = TextStyle {
        size_px: font_size,
        ..text.default_style
    };
    let line_h = text.fonts().get(style.font).metrics(font_size).line_height();
    let input_bar_h = line_h + pad;
    let input_y = panel_y + panel_h - input_bar_h;

    text.push_layer(CONSOLE_OVERLAY_LAYER);

    // Main translucent backdrop + input strip + bottom border.
    text.rect(Rect::new(0.0, panel_y, vp.x, panel_h), [14, 17, 24, bg_alpha]);
    text.rect(
        Rect::new(0.0, input_y, vp.x, input_bar_h),
        [22, 27, 38, bg_alpha.saturating_add(20)],
    );
    text.rect(
        Rect::new(0.0, input_y - 1.0, vp.x, 1.0),
        [75, 110, 165, 220],
    );
    text.rect(
        Rect::new(0.0, panel_y + panel_h - 2.0, vp.x, 2.0),
        [90, 145, 225, 255],
    );

    // Scrollback area (bottom-up inside a clip rectangle).
    let scroll_clip = Rect::new(
        pad,
        panel_y.max(0.0) + pad * 0.5,
        (vp.x - pad * 2.0).max(0.0),
        (input_y - panel_y.max(0.0) - pad).max(0.0),
    );
    if scroll_clip.height > 0.0 && scroll_clip.width > 0.0 {
        text.push_clip(scroll_clip);
        let total = console.scrollback().len();
        let end = total.saturating_sub(console.scroll_offset);
        let max_visible = ((scroll_clip.height / line_h).ceil() as usize) + 2;
        let start = end.saturating_sub(max_visible);

        let mut y = input_y - pad * 0.5 - line_h;
        let opts = TextLayoutOptions {
            max_width: Some(scroll_clip.width),
            wrap: Wrap::None,
            ..TextLayoutOptions::default()
        };
        for idx in (start..end).rev() {
            if y + line_h < scroll_clip.y {
                break;
            }
            if let Some(line) = console.scrollback().get(idx) {
                let mut line_style = style;
                line_style.color = line.level.color();
                text.print_with_options(Vec2::new(pad, y), &line.text, &line_style, &opts);
            }
            y -= line_h;
        }
        text.pop_clip();

        if console.scroll_offset > 0 {
            let indicator = format!("[^ scrolled +{} lines ^]", console.scroll_offset);
            let ind_w = text.measure(&indicator, &style, &TextLayoutOptions::default()).x;
            let mut ind_style = style;
            ind_style.color = [255, 215, 95, 230];
            text.print_styled(
                Vec2::new((vp.x - ind_w - pad).max(pad), panel_y.max(0.0) + 4.0),
                &indicator,
                &ind_style,
            );
        }
    }

    // Prompt + active input line + blinking caret.
    let prompt = "> ";
    let prompt_y = input_y + pad * 0.5;
    let mut prompt_style = style;
    prompt_style.color = [110, 195, 255, 255];
    text.print_styled(Vec2::new(pad, prompt_y), prompt, &prompt_style);

    let prompt_w = text.measure(prompt, &style, &TextLayoutOptions::default()).x;
    let input_x = pad + prompt_w;
    let mut input_style = style;
    input_style.color = [245, 248, 255, 255];
    text.print_styled(Vec2::new(input_x, prompt_y), console.input.text(), &input_style);

    // Blink caret at ~2 Hz using unscaled real elapsed time.
    let blink_on = ((time.real_elapsed_secs() * 2.0) as u64).is_multiple_of(2);
    if console.open && blink_on {
        let before_cursor = &console.input.text()[..console.input.cursor_byte()];
        let cursor_w = text
            .measure(before_cursor, &style, &TextLayoutOptions::default())
            .x;
        text.rect(
            Rect::new(input_x + cursor_w, prompt_y, 2.0, font_size),
            [140, 215, 255, 255],
        );
    }

    text.pop_layer();
}

/// Optional FPS & frame-time HUD controlled by the `hud.fps` CVar.
pub fn fps_hud_system(cvars: Res<CVarRegistry>, time: Res<Time>, mut text: ResMut<DebugText>) {
    if !cvars.get_bool("hud.fps").unwrap_or(false) {
        return;
    }
    let dt = time.raw_delta_secs();
    let fps = if dt > 1e-6 { 1.0 / dt } else { 0.0 };
    let msg = format!(
        "FPS: {:5.1}  ({:5.2} ms)  frame: {}",
        fps,
        dt * 1000.0,
        time.frame_count()
    );
    let style = text.default_style;
    let sz = text.measure(&msg, &style, &TextLayoutOptions::default());
    text.push_layer(FPS_HUD_OVERLAY_LAYER);
    text.rect(Rect::new(6.0, 6.0, sz.x + 12.0, sz.y + 8.0), [10, 12, 18, 180]);
    text.print_colored(Vec2::new(12.0, 10.0), msg, [120, 245, 160, 255]);
    text.pop_layer();
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use replicant_app::{App, PluginGroup};
    use replicant_platform::{InputEvent, KeyCode, LogicalSize, Platform, WindowDesc, WindowId};

    use super::*;
    use crate::console::ConsoleAppExt;
    use crate::plugins::{MinimalPlugins, TaskPoolPlugin, WindowPlugin};

    fn inject_key(plat: &mut Platform, win: WindowId, key: KeyCode, pressed: bool) {
        plat.inject_headless_input_event(InputEvent::Key {
            window: win,
            physical_key: key,
            pressed,
            repeat: false,
        })
        .unwrap();
    }

    fn inject_text(plat: &mut Platform, win: WindowId, s: &str) {
        for ch in s.chars() {
            plat.inject_headless_input_event(InputEvent::CharCommitted {
                window: win,
                character: ch,
            })
            .unwrap();
        }
    }

    #[test]
    fn headless_console_toggle_input_escape_suppression_commands_and_cvars() {
        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .add(WindowPlugin::headless(WindowDesc {
                    title: "console_test".to_string(),
                    logical_size: LogicalSize::new(1280.0, 720.0),
                    ..WindowDesc::default()
                }))
                .add(TextPlugin::default())
                .add(ConsolePlugin {
                    echo_logs_to_stderr: false,
                    ..ConsolePlugin::default()
                }),
        );

        app.add_console_command("ping", "Reply with pong.", |_, args, out| {
            out.info(format!("pong {}", args.rest(0)));
            Ok(())
        });

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();
        let win = built
            .world()
            .resource::<crate::runtime::FrameControl>()
            .unwrap()
            .primary_window
            .unwrap();

        // 1. Open console with Backquote (also inject '`' char to verify it is suppressed).
        {
            let plat = built.world_mut().non_send_resource_mut::<Platform>().unwrap();
            inject_key(plat, win, KeyCode::Backquote, true);
            inject_text(plat, win, "`");
            inject_key(plat, win, KeyCode::Backquote, false);
        }
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        assert!(built.world().resource::<Console>().unwrap().open);
        assert_eq!(built.world().resource::<Console>().unwrap().input.text(), "");

        // 2. Type a semicolon-separated command with CVar set + custom command + backspace test.
        {
            let plat = built.world_mut().non_send_resource_mut::<Platform>().unwrap();
            inject_text(plat, win, "time.scale 0.25; ping hellox");
            inject_key(plat, win, KeyCode::Backspace, true);
            inject_key(plat, win, KeyCode::Backspace, false);
            inject_key(plat, win, KeyCode::Enter, true);
            inject_key(plat, win, KeyCode::Enter, false);
        }
        built.update_with_delta(Duration::from_millis(16)).unwrap();

        assert!((built.world().resource::<Time>().unwrap().scale() - 0.25).abs() < 1e-6);
        assert!(
            built
                .world()
                .resource::<Console>()
                .unwrap()
                .scrollback()
                .iter()
                .any(|l| l.text == "pong hello"),
            "custom command output should appear in scrollback"
        );

        // 3. Emit a `log::warn!` and verify it is captured into scrollback.
        log::warn!("console_capture_probe_123");
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        assert!(
            built
                .world()
                .resource::<Console>()
                .unwrap()
                .scrollback()
                .iter()
                .any(|l| l.text.contains("console_capture_probe_123")),
            "log::warn! should be captured into console scrollback"
        );

        // 4. Tab completion completes "pi" -> "ping ".
        {
            let plat = built.world_mut().non_send_resource_mut::<Platform>().unwrap();
            inject_text(plat, win, "pi");
            inject_key(plat, win, KeyCode::Tab, true);
            inject_key(plat, win, KeyCode::Tab, false);
        }
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        assert_eq!(
            built.world().resource::<Console>().unwrap().input.text(),
            "ping "
        );

        // 5. Pressing Escape while console is open MUST close console and NOT quit app!
        {
            let plat = built.world_mut().non_send_resource_mut::<Platform>().unwrap();
            inject_key(plat, win, KeyCode::Escape, true);
            inject_key(plat, win, KeyCode::Escape, false);
        }
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        assert!(!built.world().resource::<Console>().unwrap().open);
        assert!(
            built.is_running(),
            "Escape while console is open must not trigger quit action"
        );

        built.shutdown().unwrap();
    }
}
