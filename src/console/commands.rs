//! Command registry and built-in engine console commands.

use std::collections::BTreeMap;

use cerberus::ecs::World;
use replicant_app::AppControl;
use replicant_io::{FileSystem, StorageDomain, VfsPath};

use crate::console::cvar::{CVarRegistry, reset_cvar_in_world, set_cvar_in_world};
use crate::console::parser::{CommandArgs, levenshtein, split_command_lines, tokenize_command};
use crate::console::{Console, ConsoleLevel, ConsoleOutput, PendingConsoleCommands};
use crate::plugins::ActiveTraceSink;
use crate::runtime::FrameControl;
use crate::scene::{LightingExtractionStats, SceneExtractionStats};

/// Handler signature for a console command (runs with exclusive `&mut World` access).
pub type CommandFn =
    dyn Fn(&mut World, &CommandArgs, &mut ConsoleOutput) -> Result<(), String> + Send + Sync;

/// Optional argument completer for a console command.
pub type CompleterFn = dyn Fn(&str) -> Vec<String> + Send + Sync;

/// Definition of a registered console command.
pub struct ConsoleCommand {
    pub name: String,
    pub help: String,
    pub usage: String,
    pub handler: Box<CommandFn>,
    pub completer: Option<Box<CompleterFn>>,
}

/// Resource holding all registered console commands.
#[derive(Default)]
pub struct CommandRegistry {
    commands: BTreeMap<String, ConsoleCommand>,
}

impl CommandRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(
        &mut self,
        name: impl Into<String>,
        help: impl Into<String>,
        usage: impl Into<String>,
        handler: impl Fn(&mut World, &CommandArgs, &mut ConsoleOutput) -> Result<(), String>
        + Send
        + Sync
        + 'static,
    ) {
        let name = name.into();
        self.commands.insert(
            name.clone(),
            ConsoleCommand {
                name,
                help: help.into(),
                usage: usage.into(),
                handler: Box::new(handler),
                completer: None,
            },
        );
    }

    pub fn register_with_completer(
        &mut self,
        name: impl Into<String>,
        help: impl Into<String>,
        usage: impl Into<String>,
        handler: impl Fn(&mut World, &CommandArgs, &mut ConsoleOutput) -> Result<(), String>
        + Send
        + Sync
        + 'static,
        completer: impl Fn(&str) -> Vec<String> + Send + Sync + 'static,
    ) {
        let name = name.into();
        self.commands.insert(
            name.clone(),
            ConsoleCommand {
                name,
                help: help.into(),
                usage: usage.into(),
                handler: Box::new(handler),
                completer: Some(Box::new(completer)),
            },
        );
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ConsoleCommand> {
        self.commands.get(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = &ConsoleCommand> {
        self.commands.values()
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.commands.keys().map(String::as_str)
    }

    pub(crate) fn take_command(&mut self, name: &str) -> Option<ConsoleCommand> {
        self.commands.remove(name)
    }

    pub(crate) fn restore_command(&mut self, cmd: ConsoleCommand) {
        self.commands.insert(cmd.name.clone(), cmd);
    }
}

/// Executes a raw command line (which may contain `;`-separated statements) against `world`.
pub fn execute_command_line(world: &mut World, raw_line: &str) {
    let statements = split_command_lines(raw_line);
    for stmt in statements {
        execute_single_statement(world, &stmt);
    }
}

fn execute_single_statement(world: &mut World, stmt: &str) {
    let tokens = match tokenize_command(stmt) {
        Ok(t) => t,
        Err(err) => {
            if let Some(con) = world.resource_mut::<Console>() {
                con.push_line(ConsoleLevel::Error, format!("parse error: {err}"));
            }
            return;
        }
    };
    let Some((cmd_name, rest)) = tokens.split_first() else {
        return;
    };
    let args = CommandArgs::new(cmd_name.clone(), rest.to_vec());

    // 1. Try registered command first.
    let taken_cmd = world
        .resource_mut::<CommandRegistry>()
        .and_then(|reg| reg.take_command(cmd_name));

    if let Some(cmd) = taken_cmd {
        let mut out = ConsoleOutput::new();
        let result = (cmd.handler)(world, &args, &mut out);
        if let Some(reg) = world.resource_mut::<CommandRegistry>() {
            reg.restore_command(cmd);
        }
        flush_output(world, out, result);
        return;
    }

    // 2. Fallback: direct CVar lookup (`cvar` prints value; `cvar <val>` sets it).
    let is_cvar = world
        .resource::<CVarRegistry>()
        .is_some_and(|cvars| cvars.contains(cmd_name));
    if is_cvar {
        let mut out = ConsoleOutput::new();
        let res = if args.is_empty() {
            if let Some(entry) = world
                .resource::<CVarRegistry>()
                .and_then(|c| c.entry(cmd_name))
            {
                out.info(format!(
                    "{} = {} (default: {}, {}) — {}",
                    entry.name,
                    entry.value,
                    entry.default,
                    entry.value.type_name(),
                    entry.help
                ));
            }
            Ok(())
        } else {
            let value_str = args.rest(0);
            match set_cvar_in_world(world, cmd_name, &value_str) {
                Ok(v) => {
                    out.info(format!("{cmd_name} = {v}"));
                    Ok(())
                }
                Err(e) => Err(e),
            }
        };
        flush_output(world, out, res);
        return;
    }

    // 3. Unknown command: suggest closest command or CVar.
    let suggestion = suggest_closest(world, cmd_name);
    if let Some(con) = world.resource_mut::<Console>() {
        if let Some(best) = suggestion {
            con.push_line(
                ConsoleLevel::Error,
                format!("unknown command '{cmd_name}'. Did you mean '{best}'?"),
            );
        } else {
            con.push_line(
                ConsoleLevel::Error,
                format!("unknown command '{cmd_name}'. Type 'help' for a list of commands."),
            );
        }
    }
}

fn flush_output(world: &mut World, out: ConsoleOutput, result: Result<(), String>) {
    let Some(con) = world.resource_mut::<Console>() else {
        return;
    };
    for (level, text) in out.into_lines() {
        con.push_line(level, text);
    }
    if let Err(err) = result {
        con.push_line(ConsoleLevel::Error, format!("error: {err}"));
    }
}

fn suggest_closest(world: &World, needle: &str) -> Option<String> {
    let mut best: Option<(usize, String)> = None;
    let max_dist = (needle.len() / 2).clamp(1, 3);

    let mut consider = |candidate: &str| {
        let d = levenshtein(needle, candidate);
        if d <= max_dist && best.as_ref().is_none_or(|(bd, _)| d < *bd) {
            best = Some((d, candidate.to_string()));
        }
    };

    if let Some(reg) = world.resource::<CommandRegistry>() {
        for name in reg.names() {
            consider(name);
        }
    }
    if let Some(cvars) = world.resource::<CVarRegistry>() {
        for name in cvars.names() {
            consider(name);
        }
    }

    best.map(|(_, s)| s)
}

/// Registers all built-in Replicant console commands.
pub fn register_builtin_commands(reg: &mut CommandRegistry) {
    reg.register(
        "help",
        "List commands or show detailed help for a command/cvar.",
        "help [name]",
        |world, args, out| {
            if let Some(name) = args.str(0) {
                if let Some(cmd) = world.resource::<CommandRegistry>().and_then(|r| r.get(name)) {
                    out.info(format!("{} — {}", cmd.name, cmd.help));
                    if !cmd.usage.is_empty() {
                        out.info(format!("  usage: {}", cmd.usage));
                    }
                    return Ok(());
                }
                if let Some(cv) = world.resource::<CVarRegistry>().and_then(|r| r.entry(name)) {
                    out.info(format!(
                        "{} ({}) = {} [default: {}] — {}",
                        cv.name,
                        cv.value.type_name(),
                        cv.value,
                        cv.default,
                        cv.help
                    ));
                    return Ok(());
                }
                return Err(format!("no command or cvar named '{name}'"));
            }

            out.info("Commands:");
            if let Some(cmds) = world.resource::<CommandRegistry>() {
                for cmd in cmds.iter() {
                    out.info(format!("  {:12} {}", cmd.name, cmd.help));
                }
            }
            out.info("Type 'cvars' to list runtime variables, or 'help <name>' for details.");
            Ok(())
        },
    );

    reg.register("clear", "Clear console scrollback.", "clear", |world, _, _| {
        if let Some(con) = world.resource_mut::<Console>() {
            con.clear_scrollback();
        }
        Ok(())
    });

    reg.register(
        "echo",
        "Print arguments to the console.",
        "echo <text...>",
        |_, args, out| {
            out.info(args.rest(0));
            Ok(())
        },
    );

    let quit_fn = |world: &mut World, _: &CommandArgs, out: &mut ConsoleOutput| -> Result<(), String> {
        out.info("Requesting shutdown...");
        if let Some(ctrl) = world.resource_mut::<AppControl>() {
            ctrl.request_exit();
        }
        if let Some(frame) = world.resource_mut::<FrameControl>() {
            frame.running = false;
        }
        Ok(())
    };
    reg.register("quit", "Exit the application cleanly.", "quit", quit_fn);
    reg.register("exit", "Alias for 'quit'.", "exit", quit_fn);

    reg.register(
        "cvars",
        "List registered CVars (optionally filtered by substring).",
        "cvars [filter]",
        |world, args, out| {
            let filter = args.str(0).unwrap_or("");
            let Some(cvars) = world.resource::<CVarRegistry>() else {
                return Err("CVarRegistry unavailable".to_string());
            };
            let mut count = 0usize;
            for entry in cvars.iter() {
                if filter.is_empty() || entry.name.contains(filter) {
                    out.info(format!(
                        "  {:16} = {:8} ({})  {}",
                        entry.name,
                        entry.value,
                        entry.value.type_name(),
                        entry.help
                    ));
                    count += 1;
                }
            }
            if count == 0 {
                out.warn(format!("no cvars matching '{filter}'"));
            }
            Ok(())
        },
    );

    reg.register(
        "get",
        "Read a CVar value.",
        "get <cvar>",
        |world, args, out| {
            let name = args.str(0).ok_or_else(|| "usage: get <cvar>".to_string())?;
            let Some(entry) = world.resource::<CVarRegistry>().and_then(|c| c.entry(name)) else {
                return Err(format!("unknown cvar '{name}'"));
            };
            out.info(format!("{} = {}", entry.name, entry.value));
            Ok(())
        },
    );

    reg.register(
        "set",
        "Set a CVar value.",
        "set <cvar> <value>",
        |world, args, out| {
            let name = args
                .str(0)
                .ok_or_else(|| "usage: set <cvar> <value>".to_string())?;
            if args.len() < 2 {
                return Err("usage: set <cvar> <value>".to_string());
            }
            let raw = args.rest(1);
            let val = set_cvar_in_world(world, name, &raw)?;
            out.info(format!("{name} = {val}"));
            Ok(())
        },
    );

    reg.register(
        "reset",
        "Reset a CVar to its default value.",
        "reset <cvar>",
        |world, args, out| {
            let name = args.str(0).ok_or_else(|| "usage: reset <cvar>".to_string())?;
            let val = reset_cvar_in_world(world, name)?;
            out.info(format!("{name} reset to {val}"));
            Ok(())
        },
    );

    reg.register(
        "history",
        "Print recent command history.",
        "history",
        |world, _, out| {
            if let Some(con) = world.resource::<Console>() {
                for (i, line) in con.history().iter().enumerate() {
                    out.info(format!("{:>3}: {line}", i + 1));
                }
            }
            Ok(())
        },
    );

    reg.register(
        "stats",
        "Print frame, scene extraction, and lighting statistics.",
        "stats",
        |world, _, out| {
            if let Some(time) = world.resource::<replicant_app::Time>() {
                let dt_ms = time.raw_delta_secs() * 1000.0;
                let fps = if time.raw_delta_secs() > 0.0 {
                    1.0 / time.raw_delta_secs()
                } else {
                    0.0
                };
                out.info(format!(
                    "frame={} dt={:.2}ms ({:.1} fps) scale={:.2}",
                    time.frame_count(),
                    dt_ms,
                    fps,
                    time.effective_scale()
                ));
            }
            if let Some(s) = world.resource::<SceneExtractionStats>() {
                out.info(format!("scene: {s:?}"));
            }
            if let Some(l) = world.resource::<LightingExtractionStats>() {
                out.info(format!("lighting: {l:?}"));
            }
            Ok(())
        },
    );

    reg.register(
        "trace",
        "Print Cerberus task/frame trace summary (if TaskPoolPlugin::trace enabled).",
        "trace",
        |world, _, out| {
            if let Some(active) = world.resource::<ActiveTraceSink>() {
                for line in active.sink.format_summary().lines() {
                    out.info(line.to_string());
                }
                Ok(())
            } else {
                Err("tracing is not enabled (set TaskPoolPlugin::trace = true)".to_string())
            }
        },
    );

    reg.register(
        "exec",
        "Execute console commands from a file in the VFS (User or Assets domain).",
        "exec <path>",
        |world, args, out| {
            let path_str = args.str(0).ok_or_else(|| "usage: exec <path>".to_string())?;
            let vfs_path = VfsPath::new(path_str).map_err(|e| format!("invalid path: {e}"))?;
            let bytes = {
                let Some(fs) = world.resource::<FileSystem>() else {
                    return Err("FileSystem resource unavailable".to_string());
                };
                fs.read_blocking(StorageDomain::Config, &vfs_path)
                    .or_else(|_| fs.read_blocking(StorageDomain::Assets, &vfs_path))
                    .map_err(|e| format!("failed to read '{path_str}': {e}"))?
            };
            let text = String::from_utf8(bytes)
                .map_err(|e| format!("'{path_str}' is not valid UTF-8: {e}"))?;
            let mut count = 0usize;
            if let Some(pending) = world.resource_mut::<PendingConsoleCommands>() {
                for line in text.lines() {
                    let trimmed = line.trim();
                    if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
                        continue;
                    }
                    pending.push(trimmed.to_string());
                    count += 1;
                }
            }
            out.info(format!("queued {count} command(s) from '{path_str}'"));
            Ok(())
        },
    );
}
