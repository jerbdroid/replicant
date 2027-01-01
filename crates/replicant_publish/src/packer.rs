//! Deterministic project asset walker and `.rpak` staging builder.

use std::path::{Path, PathBuf};

use replicant_io::{PakCompression, PakWriter, RPAK_FOOTER_LEN, VfsPath};

use crate::PublishError;

/// Options controlling which files under `<project>/assets` are packed into `.rpak`.
#[derive(Debug, Clone)]
pub struct PakBuildOptions {
    /// Exclude `scripts/*.wasm` artifacts (default `true` for Static Native AOT builds).
    pub exclude_wasm_scripts: bool,
}

impl Default for PakBuildOptions {
    fn default() -> Self {
        Self {
            exclude_wasm_scripts: true,
        }
    }
}

/// Summary statistics for a packed `.rpak` archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PakBuildStats {
    pub file_count: usize,
    pub uncompressed_bytes: u64,
    pub packed_bytes: u64,
}

/// In-memory staged `.rpak` archive ready to be written standalone or appended to an executable.
pub struct StagedPak {
    writer: PakWriter,
    file_count: usize,
    uncompressed_bytes: u64,
    estimated_packed_bytes: u64,
}

impl StagedPak {
    #[inline]
    #[must_use]
    pub fn file_count(&self) -> usize {
        self.file_count
    }

    #[inline]
    #[must_use]
    pub fn uncompressed_bytes(&self) -> u64 {
        self.uncompressed_bytes
    }

    /// Conservative estimate of the final `.rpak` size (payload + TOC + 32-byte footer) used
    /// for size-threshold checks before compiling the player binary.
    #[inline]
    #[must_use]
    pub fn estimated_packed_bytes(&self) -> u64 {
        self.estimated_packed_bytes
    }

    /// Writes a standalone sidecar `.rpak` file (`pak_offset = 0`).
    pub fn write_sidecar(&self, dst: &Path) -> Result<PakBuildStats, PublishError> {
        if let Some(parent) = dst.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                PublishError::Io(format!("failed to create '{}': {e}", parent.display()))
            })?;
        }
        let packed_bytes = self.writer.write_to_file(dst).map_err(|e| {
            PublishError::Io(format!("failed to write sidecar .rpak '{}': {e}", dst.display()))
        })?;
        Ok(PakBuildStats {
            file_count: self.file_count,
            uncompressed_bytes: self.uncompressed_bytes,
            packed_bytes,
        })
    }

    /// Appends the `.rpak` archive directly to the end of `exe_path` (`SingleBinary` mode).
    pub fn append_to_executable(&self, exe_path: &Path) -> Result<PakBuildStats, PublishError> {
        let packed_bytes = self.writer.append_to_file(exe_path).map_err(|e| {
            PublishError::Io(format!(
                "failed to append .rpak to executable '{}': {e}",
                exe_path.display()
            ))
        })?;
        Ok(PakBuildStats {
            file_count: self.file_count,
            uncompressed_bytes: self.uncompressed_bytes,
            packed_bytes,
        })
    }
}

/// Walks `assets_dir`, filters out dev-only files, and stages all game assets into a [`StagedPak`].
pub fn stage_assets_dir(
    assets_dir: &Path,
    options: &PakBuildOptions,
) -> Result<StagedPak, PublishError> {
    if !assets_dir.is_dir() {
        return Err(PublishError::Validation(format!(
            "project assets directory '{}' does not exist",
            assets_dir.display()
        )));
    }

    let mut files = Vec::new();
    collect_files_recursive(assets_dir, assets_dir, options, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut writer = PakWriter::new();
    let mut uncompressed_bytes: u64 = 0;
    let mut toc_estimate: u64 = 8;

    for (rel_str, abs_path) in files {
        let vfs_path = VfsPath::new(&rel_str).map_err(|e| {
            PublishError::Validation(format!("invalid asset VFS path '{rel_str}': {e}"))
        })?;
        let data = std::fs::read(&abs_path).map_err(|e| {
            PublishError::Io(format!(
                "failed to read asset '{}': {e}",
                abs_path.display()
            ))
        })?;
        uncompressed_bytes = uncompressed_bytes.saturating_add(data.len() as u64);
        // Binary TOC entry overhead: 2 (path_len) + path + 8*3 + 1 + 4 = 31 + path_len
        toc_estimate = toc_estimate.saturating_add(31 + vfs_path.as_str().len() as u64);
        writer.add_entry(vfs_path, data);
    }

    let file_count = writer.entry_count();
    let estimated_packed_bytes = uncompressed_bytes
        .saturating_add(toc_estimate)
        .saturating_add(RPAK_FOOTER_LEN as u64);

    Ok(StagedPak {
        writer,
        file_count,
        uncompressed_bytes,
        estimated_packed_bytes,
    })
}

fn collect_files_recursive(
    root: &Path,
    dir: &Path,
    options: &PakBuildOptions,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), PublishError> {
    let entries = std::fs::read_dir(dir).map_err(|e| {
        PublishError::Io(format!(
            "failed to read directory '{}': {e}",
            dir.display()
        ))
    })?;

    for entry in entries {
        let entry = entry.map_err(|e| PublishError::Io(e.to_string()))?;
        let path = entry.path();
        let file_name = entry.file_name();
        let name_str = file_name.to_string_lossy();

        if should_skip_name(&name_str) {
            continue;
        }

        if path.is_dir() {
            collect_files_recursive(root, &path, options, out)?;
        } else if path.is_file() {
            let rel = path.strip_prefix(root).map_err(|e| {
                PublishError::Io(format!("failed to relativize '{}': {e}", path.display()))
            })?;
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            if should_skip_rel_path(&rel_str, options) {
                continue;
            }
            out.push((rel_str, path));
        }
    }
    Ok(())
}

fn should_skip_name(name: &str) -> bool {
    name.starts_with('.')
        || name.eq_ignore_ascii_case("Thumbs.db")
        || name.ends_with(".tmp")
}

/// Per-format `.rpak` compression policy (Rev 3 §3.2):
/// Already-compressed audio formats (`.ogg`, `.mp3`, `.flac`) are always stored uncompressed
/// (`PakCompression::None`) to avoid wasted compression overhead and enable direct offset
/// streaming. Uncompressed `.wav` files remain eligible for archive compression when supported.
#[must_use]
pub fn compression_policy_for_asset_path(rel_path: &str) -> PakCompression {
    let lower = rel_path.to_ascii_lowercase();
    if lower.ends_with(".ogg") || lower.ends_with(".mp3") || lower.ends_with(".flac") {
        PakCompression::None
    } else {
        // v1 PakWriter stores all entries uncompressed; this policy hook guarantees compressed
        // audio stays `PakCompression::None` even if default compression is enabled later.
        PakCompression::None
    }
}

fn should_skip_rel_path(rel_path: &str, options: &PakBuildOptions) -> bool {
    let lower = rel_path.to_ascii_lowercase();
    if options.exclude_wasm_scripts && lower.starts_with("scripts/") && lower.ends_with(".wasm") {
        return true;
    }
    false
}
