//! Cerberus `TraceSink` implementation for profiling Replicant `Schedule` and
//! `RenderGraph` `TaskGraph` runs, worker park/unpark bubbles, and exporting
//! Chrome Trace / Perfetto JSON (`--trace` / `--trace-json`).

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use cerberus::scheduler::{TraceNodeKind, TraceNodeStatus, TraceSink};

/// A single completed node span captured by [`EngineTraceSink`].
#[derive(Debug, Clone)]
pub struct TraceSpan {
    pub name: String,
    pub kind: TraceNodeKind,
    pub status: TraceNodeStatus,
    pub worker_idx: usize,
    pub start_us: u64,
    pub duration_us: u64,
}

/// Aggregated statistics over all runs observed by an [`EngineTraceSink`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TraceSummary {
    pub runs: u64,
    pub nodes_completed: u64,
    pub nodes_skipped: u64,
    pub nodes_failed: u64,
    pub worker_parks: u64,
    pub worker_unparks: u64,
    pub total_node_us: u64,
    pub max_node_us: u64,
    pub captured_spans: usize,
}

/// Lightweight [`TraceSink`] that tracks lock-free execution counters and
/// optionally captures per-node spans for CLI summaries or Chrome Trace JSON export.
pub struct EngineTraceSink {
    origin: Instant,
    capture_spans: bool,
    runs: AtomicU64,
    nodes_completed: AtomicU64,
    nodes_skipped: AtomicU64,
    nodes_failed: AtomicU64,
    worker_parks: AtomicU64,
    worker_unparks: AtomicU64,
    total_node_us: AtomicU64,
    max_node_us: AtomicU64,
    spans: Mutex<Vec<TraceSpan>>,
}

impl EngineTraceSink {
    /// Creates a new `EngineTraceSink`.
    ///
    /// When `capture_spans` is `true`, individual node spans are recorded for
    /// [`write_chrome_trace_json`](Self::write_chrome_trace_json). When `false`,
    /// only lock-free atomic counters are updated.
    #[must_use]
    pub fn new(capture_spans: bool) -> Self {
        Self {
            origin: Instant::now(),
            capture_spans,
            runs: AtomicU64::new(0),
            nodes_completed: AtomicU64::new(0),
            nodes_skipped: AtomicU64::new(0),
            nodes_failed: AtomicU64::new(0),
            worker_parks: AtomicU64::new(0),
            worker_unparks: AtomicU64::new(0),
            total_node_us: AtomicU64::new(0),
            max_node_us: AtomicU64::new(0),
            spans: Mutex::new(Vec::new()),
        }
    }

    #[inline]
    fn elapsed_us(&self) -> u64 {
        u64::try_from(self.origin.elapsed().as_micros()).unwrap_or(u64::MAX)
    }

    /// Returns a snapshot of aggregated trace statistics.
    #[must_use]
    pub fn summary(&self) -> TraceSummary {
        let captured_spans = self
            .spans
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        TraceSummary {
            runs: self.runs.load(Ordering::Relaxed),
            nodes_completed: self.nodes_completed.load(Ordering::Relaxed),
            nodes_skipped: self.nodes_skipped.load(Ordering::Relaxed),
            nodes_failed: self.nodes_failed.load(Ordering::Relaxed),
            worker_parks: self.worker_parks.load(Ordering::Relaxed),
            worker_unparks: self.worker_unparks.load(Ordering::Relaxed),
            total_node_us: self.total_node_us.load(Ordering::Relaxed),
            max_node_us: self.max_node_us.load(Ordering::Relaxed),
            captured_spans,
        }
    }

    /// Formats a concise human-readable summary suitable for CLI output.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let s = self.summary();
        format!(
            "Cerberus Trace Summary: {} run(s) | nodes: {} completed, {} skipped, {} failed | \
             CPU time: {} us (max node: {} us) | worker parks: {} / unparks: {}",
            s.runs,
            s.nodes_completed,
            s.nodes_skipped,
            s.nodes_failed,
            s.total_node_us,
            s.max_node_us,
            s.worker_parks,
            s.worker_unparks,
        )
    }

    /// Serializes captured spans to Chrome Trace Event Format JSON (viewable in
    /// `chrome://tracing` or https://ui.perfetto.dev).
    #[must_use]
    pub fn to_chrome_trace_json(&self) -> String {
        let spans = self
            .spans
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out = String::with_capacity(spans.len().saturating_mul(128) + 32);
        out.push_str("{\"traceEvents\":[\n");
        for (idx, span) in spans.iter().enumerate() {
            if idx > 0 {
                out.push_str(",\n");
            }
            let cat = match span.kind {
                TraceNodeKind::System => "system",
                TraceNodeKind::Flush => "flush",
                TraceNodeKind::DeferredMerge => "deferred_merge",
                TraceNodeKind::Task => "task",
            };
            let status = match span.status {
                TraceNodeStatus::Completed => "completed",
                TraceNodeStatus::SkippedSubgraph => "skipped_subgraph",
                TraceNodeStatus::Skipped => "skipped",
                TraceNodeStatus::Failed => "failed",
                TraceNodeStatus::Panicked => "panicked",
            };
            let escaped_name = escape_json(&span.name);
            let _ = write!(
                out,
                "  {{\"name\":\"{escaped_name}\",\"cat\":\"{cat}\",\"ph\":\"X\",\
                 \"ts\":{},\"dur\":{},\"pid\":1,\"tid\":{},\"args\":{{\"status\":\"{status}\"}}}}",
                span.start_us, span.duration_us, span.worker_idx
            );
        }
        out.push_str("\n]}\n");
        out
    }

    /// Writes captured spans to `path` in Chrome Trace Event Format JSON.
    pub fn write_chrome_trace_json(&self, path: &Path) -> io::Result<()> {
        fs::write(path, self.to_chrome_trace_json())
    }
}

fn escape_json(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

impl TraceSink for EngineTraceSink {
    fn on_run_begin(&self, _graph_name: &str, _thread_count: usize) {
        self.runs.fetch_add(1, Ordering::Relaxed);
    }

    fn on_node_begin(&self, _worker_idx: usize, _kind: TraceNodeKind, _name: &str) -> u64 {
        self.elapsed_us()
    }

    fn on_node_end(
        &self,
        worker_idx: usize,
        kind: TraceNodeKind,
        name: &str,
        start_us: u64,
        status: TraceNodeStatus,
    ) {
        let end_us = self.elapsed_us();
        let dur_us = end_us.saturating_sub(start_us);

        match status {
            TraceNodeStatus::Completed | TraceNodeStatus::SkippedSubgraph => {
                self.nodes_completed.fetch_add(1, Ordering::Relaxed);
            }
            TraceNodeStatus::Skipped => {
                self.nodes_skipped.fetch_add(1, Ordering::Relaxed);
            }
            TraceNodeStatus::Failed | TraceNodeStatus::Panicked => {
                self.nodes_failed.fetch_add(1, Ordering::Relaxed);
            }
        }

        self.total_node_us.fetch_add(dur_us, Ordering::Relaxed);
        self.max_node_us.fetch_max(dur_us, Ordering::Relaxed);

        if self.capture_spans {
            let mut spans = self
                .spans
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            spans.push(TraceSpan {
                name: name.to_owned(),
                kind,
                status,
                worker_idx,
                start_us,
                duration_us: dur_us,
            });
        }
    }

    fn on_worker_park(&self, _worker_idx: usize) {
        self.worker_parks.fetch_add(1, Ordering::Relaxed);
    }

    fn on_worker_unpark(&self, _worker_idx: usize) {
        self.worker_unparks.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::runtime::EngineRuntime;

    #[test]
    fn trace_sink_records_schedule_runs_and_exports_chrome_json() {
        let sink = Arc::new(EngineTraceSink::new(true));
        let mut runtime = EngineRuntime::with_trace_sink(Some(2), sink.clone());

        let mut builder = runtime.schedule_builder("trace_test");
        let a = builder.add_system(|| {});
        let b = builder.add_system(|| {});
        builder.before(a, b);
        let mut schedule = builder.build().unwrap();

        runtime.step(&mut schedule).unwrap();

        let summary = sink.summary();
        assert_eq!(summary.runs, 1);
        assert_eq!(summary.nodes_completed, 2);
        assert_eq!(summary.nodes_failed, 0);
        assert_eq!(summary.captured_spans, 2);

        let json = sink.to_chrome_trace_json();
        assert!(json.starts_with("{\"traceEvents\":["));
        assert!(json.contains("\"cat\":\"system\""));
        assert!(json.contains("\"status\":\"completed\""));
    }
}
