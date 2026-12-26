//! Workspace file indexing, `:line[:col]` query parsing, and fuzzy filtering
//! for Quick Open (`Ctrl+P`).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use crate::ui::quick_input::fuzzy::fuzzy_match_path;
use crate::ui::quick_input::{QuickPickBadge, QuickPickItem, QuickPickRow};

const MAX_RESULTS: usize = 200;

/// Coarse file category for badge rendering and open dispatch in Quick Open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum WorkspaceFileKind {
    Script,
    Scene,
    InputMap,
    Config,
    Shader,
    Markdown,
    Texture,
    Wasm,
    Other,
}

impl WorkspaceFileKind {
    #[must_use]
    pub fn from_path(path: &Path) -> Self {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if name.ends_with(".rscene.ron") {
            return Self::Scene;
        }
        if name.ends_with(".rinput.ron") {
            return Self::InputMap;
        }

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        match ext.as_str() {
            "rs" => Self::Script,
            "toml" | "ron" | "json" | "yaml" | "yml" | "cfg" | "ini" => Self::Config,
            "wgsl" | "glsl" | "vert" | "frag" | "hlsl" => Self::Shader,
            "md" | "txt" => Self::Markdown,
            "png" | "jpg" | "jpeg" | "webp" | "ktx2" | "bmp" | "tga" => Self::Texture,
            "wasm" => Self::Wasm,
            _ => Self::Other,
        }
    }

    /// Returns `true` if this file should open in the integrated text/script editor.
    #[must_use]
    pub const fn is_text_editable(self) -> bool {
        matches!(
            self,
            Self::Script | Self::Config | Self::Shader | Self::Markdown
        )
    }

    #[must_use]
    pub fn badge(self) -> QuickPickBadge {
        let (label, bg) = match self {
            Self::Script => ("SCR", 0x0891b2),
            Self::Scene => ("SCN", 0x2563eb),
            Self::InputMap => ("INP", 0x0ea5e9),
            Self::Config => ("CFG", 0x7c3aed),
            Self::Shader => ("SHD", 0xdb2777),
            Self::Markdown => ("DOC", 0x475569),
            Self::Texture => ("TEX", 0x059669),
            Self::Wasm => ("WSM", 0xd97706),
            Self::Other => ("FILE", 0x334155),
        };
        QuickPickBadge::new(label, bg, 0xffffff)
    }
}

/// A single indexed file within the active Replicant project workspace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceFileEntry {
    pub abs_path: PathBuf,
    /// Forward-slash normalized path relative to the project root (also used as row ID).
    pub rel_path: String,
    pub file_name: String,
    pub parent_dir: String,
    pub kind: WorkspaceFileKind,
}

impl WorkspaceFileEntry {
    #[must_use]
    pub fn from_abs(root: &Path, abs_path: PathBuf) -> Option<Self> {
        let rel = abs_path.strip_prefix(root).ok()?;
        let rel_path = normalize_rel_path(rel);
        if rel_path.is_empty() {
            return None;
        }
        let (parent_dir, file_name) = match rel_path.rsplit_once('/') {
            Some((dir, name)) => (dir.to_string(), name.to_string()),
            None => (String::new(), rel_path.clone()),
        };
        let kind = WorkspaceFileKind::from_path(&abs_path);
        Some(Self {
            abs_path,
            rel_path,
            file_name,
            parent_dir,
            kind,
        })
    }
}

/// Normalizes a relative path to forward slashes for cross-platform display & matching.
#[must_use]
pub fn normalize_rel_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn should_skip_dir(name: &str) -> bool {
    name.starts_with('.')
        || matches!(
            name,
            "target"
                | "node_modules"
                | "bazel-bin"
                | "bazel-out"
                | "bazel-testlogs"
                | "bazel-replicant"
        )
}

fn should_skip_file(name: &str) -> bool {
    name.ends_with(".tmp") || name == "Cargo.lock" || name == ".DS_Store"
}

/// Recursively scans `root` for workspace files, excluding build artifacts and hidden directories.
#[must_use]
pub fn scan_workspace_files(root: &Path) -> Vec<WorkspaceFileEntry> {
    let mut entries = Vec::new();
    let mut stack = vec![root.to_path_buf()];

    while let Some(dir) = stack.pop() {
        let Ok(read_dir) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in read_dir.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            let name_str = name.to_string_lossy();

            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                if !should_skip_dir(&name_str) {
                    stack.push(path);
                }
            } else if ft.is_file() && !should_skip_file(&name_str) {
                if let Some(item) = WorkspaceFileEntry::from_abs(root, path) {
                    entries.push(item);
                }
            }
        }
    }

    entries.sort_by(|a, b| a.kind.cmp(&b.kind).then_with(|| a.rel_path.cmp(&b.rel_path)));
    entries
}

/// Parses a `line[:col]` string (1-based) such as `"42"` or `"42:10"`.
#[must_use]
pub fn parse_line_col(s: &str) -> Option<(usize, Option<usize>)> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((line_str, col_str)) = trimmed.split_once(':') {
        let line = line_str.trim().parse::<usize>().ok()?;
        let col = if col_str.trim().is_empty() {
            None
        } else {
            Some(col_str.trim().parse::<usize>().ok()?)
        };
        Some((line.max(1), col.map(|c| c.max(1))))
    } else {
        let line = trimmed.parse::<usize>().ok()?;
        Some((line.max(1), None))
    }
}

/// Splits a Quick Open file query into `(file_query, optional_line_col)`, e.g.:
/// - `"player.rs:42"` -> `("player.rs", Some((42, None)))`
/// - `"player.rs:42:8"` -> `("player.rs", Some((42, Some(8))))`
/// - `"player.rs"` -> `("player.rs", None)`
#[must_use]
pub fn parse_file_query(query: &str) -> (&str, Option<(usize, Option<usize>)>) {
    let trimmed = query.trim();
    let Some(colon_idx) = trimmed.find(':') else {
        return (trimmed, None);
    };
    let file_part = trimmed[..colon_idx].trim();
    let suffix = &trimmed[colon_idx + 1..];
    if let Some(lc) = parse_line_col(suffix) {
        (file_part, Some(lc))
    } else {
        (trimmed, None)
    }
}

fn build_file_item(
    entry: &WorkspaceFileEntry,
    label_match_indices: Vec<usize>,
    is_open: bool,
    line_col: Option<(usize, Option<usize>)>,
) -> QuickPickItem {
    let mut item = QuickPickItem::new(entry.rel_path.clone(), entry.file_name.clone())
        .with_badge(entry.kind.badge())
        .with_match_indices(label_match_indices);

    if !entry.parent_dir.is_empty() {
        item = item.with_detail(entry.parent_dir.clone());
    }

    if let Some((line, col)) = line_col {
        let loc = match col {
            Some(c) => format!(":{line}:{c}"),
            None => format!(":{line}"),
        };
        item = item.with_shortcut(loc);
    } else if is_open {
        item = item.with_shortcut("Open");
    }

    item
}

/// Filters and ranks workspace files for Quick Open (`Ctrl+P`).
#[must_use]
pub fn filter_workspace_files(
    raw_query: &str,
    entries: &[WorkspaceFileEntry],
    open_rel_paths: &[String],
    recent_files: &[String],
) -> Vec<QuickPickRow> {
    let (file_query, line_col) = parse_file_query(raw_query);
    let open_set: HashSet<&str> = open_rel_paths.iter().map(String::as_str).collect();

    if file_query.is_empty() {
        let mut rows = Vec::new();
        let mut seen = HashSet::new();
        let mut open_or_recent = Vec::new();

        // 1. Currently open tabs first
        for rel in open_rel_paths {
            if let Some(entry) = entries.iter().find(|e| &e.rel_path == rel)
                && seen.insert(entry.rel_path.as_str())
            {
                open_or_recent.push(QuickPickRow::Item(build_file_item(
                    entry,
                    Vec::new(),
                    true,
                    line_col,
                )));
            }
        }

        // 2. Recently opened files next
        for rel in recent_files {
            if let Some(entry) = entries.iter().find(|e| &e.rel_path == rel)
                && seen.insert(entry.rel_path.as_str())
            {
                open_or_recent.push(QuickPickRow::Item(build_file_item(
                    entry,
                    Vec::new(),
                    false,
                    line_col,
                )));
            }
        }

        let mut remaining = Vec::new();
        for entry in entries {
            if !seen.contains(entry.rel_path.as_str()) {
                remaining.push(QuickPickRow::Item(build_file_item(
                    entry,
                    Vec::new(),
                    false,
                    line_col,
                )));
                if remaining.len() >= MAX_RESULTS {
                    break;
                }
            }
        }

        if !open_or_recent.is_empty() {
            rows.push(QuickPickRow::Header {
                title: "Open & Recent".to_string(),
                count: open_or_recent.len(),
            });
            rows.extend(open_or_recent);
            if !remaining.is_empty() {
                rows.push(QuickPickRow::Header {
                    title: "Workspace Files".to_string(),
                    count: remaining.len(),
                });
            }
        }
        rows.extend(remaining);
        return rows;
    }

    let mut scored: Vec<(i32, usize, QuickPickRow)> = Vec::new();
    for (idx, entry) in entries.iter().enumerate() {
        let Some(m) = fuzzy_match_path(file_query, &entry.rel_path) else {
            continue;
        };

        // Remap char indices from `rel_path` into `file_name` for label highlighting.
        let prefix_chars = if entry.parent_dir.is_empty() {
            0
        } else {
            entry.parent_dir.chars().count() + 1
        };
        let label_indices: Vec<usize> = m
            .indices
            .iter()
            .filter_map(|&ci| ci.checked_sub(prefix_chars))
            .collect();

        let is_open = open_set.contains(entry.rel_path.as_str());
        let mut score = m.score;
        if is_open {
            score += 12;
        } else if let Some(pos) = recent_files.iter().position(|r| r == &entry.rel_path) {
            score += (10i32 - pos as i32).max(2);
        }

        scored.push((
            score,
            idx,
            QuickPickRow::Item(build_file_item(entry, label_indices, is_open, line_col)),
        ));
    }

    scored.sort_by(|(sa, ia, _), (sb, ib, _)| sb.cmp(sa).then_with(|| ia.cmp(ib)));
    scored
        .into_iter()
        .take(MAX_RESULTS)
        .map(|(_, _, row)| row)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_entries() -> Vec<WorkspaceFileEntry> {
        let root = Path::new("/proj");
        [
            "scripts/src/lib.rs",
            "scripts/src/player.rs",
            "assets/scenes/main.rscene.ron",
            "assets/textures/hero.png",
            "replicant.project.ron",
        ]
        .into_iter()
        .filter_map(|rel| WorkspaceFileEntry::from_abs(root, root.join(rel)))
        .collect()
    }

    #[test]
    fn classifies_workspace_file_kinds() {
        assert_eq!(
            WorkspaceFileKind::from_path(Path::new("assets/level.rscene.ron")),
            WorkspaceFileKind::Scene
        );
        assert_eq!(
            WorkspaceFileKind::from_path(Path::new("scripts/src/player.rs")),
            WorkspaceFileKind::Script
        );
        assert_eq!(
            WorkspaceFileKind::from_path(Path::new("replicant.project.ron")),
            WorkspaceFileKind::Config
        );
        assert_eq!(
            WorkspaceFileKind::from_path(Path::new("assets/hero.png")),
            WorkspaceFileKind::Texture
        );
    }

    #[test]
    fn parses_file_query_with_line_and_column() {
        assert_eq!(parse_file_query("player.rs"), ("player.rs", None));
        assert_eq!(
            parse_file_query("player.rs:42"),
            ("player.rs", Some((42, None)))
        );
        assert_eq!(
            parse_file_query("player.rs:42:10"),
            ("player.rs", Some((42, Some(10))))
        );
        assert_eq!(parse_line_col("0"), Some((1, None)));
        assert_eq!(parse_line_col("15:3"), Some((15, Some(3))));
        assert_eq!(parse_line_col("abc"), None);
    }

    #[test]
    fn empty_query_shows_open_and_recent_section_first() {
        let entries = sample_entries();
        let open = vec!["scripts/src/player.rs".to_string()];
        let recent = vec!["assets/scenes/main.rscene.ron".to_string()];
        let rows = filter_workspace_files("", &entries, &open, &recent);

        assert!(matches!(
            rows.first(),
            Some(QuickPickRow::Header { title, count: 2 }) if title == "Open & Recent"
        ));
        assert_eq!(
            rows[1].item().map(|i| i.id.as_str()),
            Some("scripts/src/player.rs")
        );
        assert_eq!(rows[1].item().and_then(|i| i.shortcut.as_deref()), Some("Open"));
        assert_eq!(
            rows[2].item().map(|i| i.id.as_str()),
            Some("assets/scenes/main.rscene.ron")
        );
    }

    #[test]
    fn fuzzy_query_ranks_filename_match_and_attaches_line_shortcut() {
        let entries = sample_entries();
        let rows = filter_workspace_files("play:25", &entries, &[], &[]);
        let first = rows.first().and_then(QuickPickRow::item).expect("match");
        assert_eq!(first.id, "scripts/src/player.rs");
        assert_eq!(first.label, "player.rs");
        assert_eq!(first.detail.as_deref(), Some("scripts/src"));
        assert_eq!(first.shortcut.as_deref(), Some(":25"));
        assert_eq!(first.match_indices, vec![0, 1, 2, 3]);
    }
}
