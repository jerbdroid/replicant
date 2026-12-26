//! Script formatting helpers: applying LSP `TextEdit` batches atomically and
//! running `rustfmt` over stdin/stdout as a fallback when `rust-analyzer` is unavailable.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use ropey::Rope;

use crate::editor::ScriptDocument;
use crate::lsp::LspTextEdit;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const DEFAULT_RUST_EDITION: &str = "2024";

/// Applies a batch of LSP UTF-16 `TextEdit`s to `doc` as a single atomic undoable edit,
/// preserving cursor `(line, col)`. Returns `true` if the document text changed.
pub fn apply_lsp_text_edits(doc: &mut ScriptDocument, edits: &[LspTextEdit]) -> bool {
    if edits.is_empty() {
        return false;
    }

    // Resolve all UTF-16 ranges against the pre-edit document before mutating.
    let mut resolved: Vec<(usize, usize, &str)> = edits
        .iter()
        .map(|e| {
            let start = doc.lsp_position_to_char(e.range.start);
            let end = doc.lsp_position_to_char(e.range.end).max(start);
            (start, end, e.new_text.as_str())
        })
        .collect();

    // Apply in descending order of start offset so earlier offsets stay valid.
    resolved.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

    let mut working = Rope::from_str(&doc.text());
    for (start, end, new_text) in resolved {
        let s = start.min(working.len_chars());
        let e = end.min(working.len_chars()).max(s);
        if s < e {
            working.remove(s..e);
        }
        if !new_text.is_empty() {
            working.insert(s, new_text);
        }
    }

    doc.replace_full_text_preserving_cursor(&working.to_string())
}

/// Attempts to locate a working `rustfmt` executable via:
/// 1. `REPLICANT_RUSTFMT` environment variable
/// 2. `rustup which rustfmt`
/// 3. `rustfmt` on `PATH`
#[must_use]
pub fn discover_rustfmt() -> Option<PathBuf> {
    if let Some(env_path) = std::env::var_os("REPLICANT_RUSTFMT") {
        let p = PathBuf::from(env_path);
        if probe_rustfmt(&p) {
            return Some(p);
        }
    }

    let mut cmd = Command::new("rustup");
    cmd.args(["which", "rustfmt"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    if let Ok(out) = cmd.output()
        && out.status.success()
    {
        let p = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        if p.is_file() && probe_rustfmt(&p) {
            return Some(p);
        }
    }

    let path_bin = PathBuf::from("rustfmt");
    if probe_rustfmt(&path_bin) {
        return Some(path_bin);
    }

    None
}

/// Formats `source` using `rustfmt --edition <edition> --emit stdout` without touching disk.
///
/// `file_path` is used to locate the nearest `Cargo.toml` (for `edition` and `rustfmt.toml`
/// working directory resolution).
pub fn format_rust_with_rustfmt(source: &str, file_path: &Path) -> Result<String, String> {
    let Some(binary) = discover_rustfmt() else {
        return Err(
            "rustfmt not found (install via `rustup component add rustfmt`)".to_string(),
        );
    };

    let cargo_root = find_cargo_root(file_path);
    let edition = cargo_root
        .as_deref()
        .and_then(|root| detect_cargo_edition(&root.join("Cargo.toml")))
        .unwrap_or_else(|| DEFAULT_RUST_EDITION.to_string());

    let mut cmd = Command::new(&binary);
    cmd.args(["--edition", &edition, "--emit", "stdout"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    if let Some(dir) = cargo_root.as_deref().or_else(|| file_path.parent())
        && dir.is_dir()
    {
        cmd.current_dir(dir);
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn rustfmt ('{}'): {e}", binary.display()))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(source.as_bytes())
            .map_err(|e| format!("Failed to write source to rustfmt stdin: {e}"))?;
    }

    let output = child
        .wait_with_output()
        .map_err(|e| format!("Failed waiting for rustfmt: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let first_line = stderr
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("syntax error or formatting failure");
        return Err(format!("Format failed: {first_line}"));
    }

    String::from_utf8(output.stdout)
        .map_err(|e| format!("rustfmt produced invalid UTF-8 output: {e}"))
}

fn probe_rustfmt(binary: &Path) -> bool {
    let mut cmd = Command::new(binary);
    cmd.arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd.status().is_ok_and(|s| s.success())
}

fn find_cargo_root(file_path: &Path) -> Option<PathBuf> {
    let mut cur = file_path.parent()?;
    loop {
        if cur.join("Cargo.toml").is_file() {
            return Some(cur.to_path_buf());
        }
        cur = cur.parent()?;
    }
}

/// Parses `edition = "..."` from a `Cargo.toml` file (if present and literal).
#[must_use]
pub fn detect_cargo_edition(cargo_toml_path: &Path) -> Option<String> {
    let content = std::fs::read_to_string(cargo_toml_path).ok()?;
    parse_edition_from_cargo_toml(&content)
}

fn parse_edition_from_cargo_toml(content: &str) -> Option<String> {
    for raw_line in content.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        if key.trim() != "edition" {
            continue;
        }
        let val = val.trim();
        if let Some(stripped) = val.strip_prefix('"').and_then(|s| s.strip_suffix('"'))
            && matches!(stripped, "2015" | "2018" | "2021" | "2024")
        {
            return Some(stripped.to_string());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editor::{TextPosition, TextRange};

    #[test]
    fn applies_multiple_lsp_text_edits_atomically_with_multibyte_chars() {
        let mut doc = ScriptDocument::from_str(
            PathBuf::from("test.rs"),
            "fn main(){\nlet s = \"🦀\";let x=1;\n}\n",
        );
        doc.set_cursor(doc.line_col_to_char(1, 4), false);

        let edits = vec![
            LspTextEdit {
                range: TextRange {
                    start: TextPosition {
                        line: 0,
                        col_utf16: 9,
                    },
                    end: TextPosition {
                        line: 0,
                        col_utf16: 10,
                    },
                },
                new_text: " {".to_string(),
            },
            LspTextEdit {
                range: TextRange {
                    start: TextPosition {
                        line: 1,
                        col_utf16: 0,
                    },
                    end: TextPosition {
                        line: 1,
                        col_utf16: 0,
                    },
                },
                new_text: "    ".to_string(),
            },
            // Line 1: `let s = "🦀";` has 13 UTF-16 code units (`🦀` = 2 UTF-16 units)
            LspTextEdit {
                range: TextRange {
                    start: TextPosition {
                        line: 1,
                        col_utf16: 13,
                    },
                    end: TextPosition {
                        line: 1,
                        col_utf16: 21,
                    },
                },
                new_text: "\n    let x = 1;".to_string(),
            },
        ];

        assert!(apply_lsp_text_edits(&mut doc, &edits));
        assert_eq!(
            doc.text(),
            "fn main() {\n    let s = \"🦀\";\n    let x = 1;\n}\n"
        );
        assert_eq!(doc.cursor_line_col(), (1, 4));

        // Single undo reverts all 3 LSP edits at once.
        assert!(doc.undo());
        assert_eq!(doc.text(), "fn main(){\nlet s = \"🦀\";let x=1;\n}\n");
    }

    #[test]
    fn parses_edition_from_cargo_toml() {
        assert_eq!(
            parse_edition_from_cargo_toml("[package]\nname = \"foo\"\nedition = \"2021\"\n"),
            Some("2021".to_string())
        );
        assert_eq!(
            parse_edition_from_cargo_toml("[package]\nedition.workspace = true\n"),
            None
        );
        assert_eq!(
            parse_edition_from_cargo_toml("[package]\nedition = \"2024\" # latest\n"),
            Some("2024".to_string())
        );
    }
}
