//! Thread-safe `log` crate backend that captures log records for the debug console.

use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

use log::{Level, LevelFilter, Log, Metadata, Record};

/// A single captured `log` record buffered from any engine thread.
#[derive(Debug, Clone)]
pub struct CapturedLog {
    pub level: Level,
    pub target: String,
    pub message: String,
}

const MAX_PENDING_LOGS: usize = 2048;

struct ConsoleLogHub {
    queue: Mutex<VecDeque<CapturedLog>>,
    echo_stderr: Mutex<bool>,
}

impl ConsoleLogHub {
    fn new(echo_stderr: bool) -> Self {
        Self {
            queue: Mutex::new(VecDeque::with_capacity(256)),
            echo_stderr: Mutex::new(echo_stderr),
        }
    }

    fn push(&self, entry: CapturedLog) {
        if let Ok(mut q) = self.queue.lock() {
            if q.len() >= MAX_PENDING_LOGS {
                q.pop_front();
            }
            q.push_back(entry);
        }
    }

    fn drain_into(&self, out: &mut Vec<CapturedLog>) {
        if let Ok(mut q) = self.queue.lock() {
            out.extend(q.drain(..));
        }
    }
}

struct GlobalConsoleLogger {
    hub: &'static ConsoleLogHub,
}

impl Log for GlobalConsoleLogger {
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }

    fn log(&self, record: &Record<'_>) {
        let message = format!("{}", record.args());
        let echo = self.hub.echo_stderr.lock().map(|g| *g).unwrap_or(false);
        if echo {
            eprintln!("[{}] {}: {}", record.level(), record.target(), message);
        }
        self.hub.push(CapturedLog {
            level: record.level(),
            target: record.target().to_string(),
            message,
        });
    }

    fn flush(&self) {}
}

static LOG_HUB: OnceLock<ConsoleLogHub> = OnceLock::new();
static LOGGER_INSTALLED: OnceLock<bool> = OnceLock::new();

/// Installs the global `log` facade backend feeding [`drain_captured_logs`].
///
/// Safe to call multiple times (e.g. across unit tests); subsequent calls update
/// the max level and stderr-echo preference without panicking.
pub fn install_console_logger(max_level: LevelFilter, echo_stderr: bool) {
    let hub = LOG_HUB.get_or_init(|| ConsoleLogHub::new(echo_stderr));
    if let Ok(mut guard) = hub.echo_stderr.lock() {
        *guard = echo_stderr;
    }
    LOGGER_INSTALLED.get_or_init(|| {
        let logger: &'static GlobalConsoleLogger = Box::leak(Box::new(GlobalConsoleLogger { hub }));
        log::set_logger(logger).is_ok()
    });
    log::set_max_level(max_level);
}

/// Drains all log records captured since the last call into `out`.
pub fn drain_captured_logs(out: &mut Vec<CapturedLog>) {
    if let Some(hub) = LOG_HUB.get() {
        hub.drain_into(out);
    }
}
