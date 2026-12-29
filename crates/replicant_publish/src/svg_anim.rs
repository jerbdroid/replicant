//! Publishes `.svgrig.ron`, `.svganim.ron`, and `.svggraph.ron` assets into
//! compact compiled `.postcard` runtime payloads for shipping builds.

use std::fs;
use std::path::Path;

use replicant_svg_anim::{
    SvgAnimClip, SvgAnimGraph, SvgRigAsset, compile_clip_to_postcard, compile_graph_to_postcard,
    compile_rig_to_postcard,
};

use crate::PublishError;

/// Statistics reported by [`compile_svg_anim_assets_dir`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SvgAnimCompileStats {
    pub compiled_rigs: u32,
    pub compiled_clips: u32,
    pub compiled_graphs: u32,
}

/// Recursively compiles all `.svgrig.ron`, `.svganim.ron`, and `.svggraph.ron` files under
/// `src_assets_dir` into `.svgrig.postcard`, `.svganim.postcard`, and `.svggraph.postcard`
/// under `dst_dir`, preserving relative paths and hashing sibling `.svg` artwork when present.
pub fn compile_svg_anim_assets_dir(
    src_assets_dir: &Path,
    dst_dir: &Path,
) -> Result<SvgAnimCompileStats, PublishError> {
    let mut stats = SvgAnimCompileStats::default();
    if !src_assets_dir.exists() {
        return Ok(stats);
    }
    compile_recursive(src_assets_dir, src_assets_dir, dst_dir, &mut stats)?;
    Ok(stats)
}

fn compile_recursive(
    root_src: &Path,
    cur_src: &Path,
    root_dst: &Path,
    stats: &mut SvgAnimCompileStats,
) -> Result<(), PublishError> {
    let entries = fs::read_dir(cur_src)
        .map_err(|e| PublishError::Io(format!("read_dir {}: {e}", cur_src.display())))?;

    for entry in entries {
        let entry = entry.map_err(|e| PublishError::Io(e.to_string()))?;
        let path = entry.path();
        if path.is_dir() {
            compile_recursive(root_src, &path, root_dst, stats)?;
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let rel = path
            .strip_prefix(root_src)
            .map_err(|e| PublishError::Io(e.to_string()))?;

        if let Some(stem) = name.strip_suffix(".svgrig.ron") {
            let text = fs::read_to_string(&path)
                .map_err(|e| PublishError::Io(format!("read {}: {e}", path.display())))?;
            let rig = SvgRigAsset::from_ron_str(&text)
                .map_err(|e| PublishError::Validation(format!("{}: {e}", path.display())))?;

            // Look up referenced primary SVG bytes relative to assets root for hash coupling.
            let svg_bytes = if !rig.primary_svg.is_empty() {
                fs::read(root_src.join(&rig.primary_svg)).ok()
            } else {
                None
            };
            let bytes = compile_rig_to_postcard(&rig, svg_bytes.as_deref())
                .map_err(|e| PublishError::Validation(format!("{}: {e}", path.display())))?;

            let out_path = root_dst
                .join(rel.parent().unwrap_or_else(|| Path::new("")))
                .join(format!("{stem}.svgrig.postcard"));
            write_compiled(&out_path, &bytes)?;
            stats.compiled_rigs += 1;
        } else if let Some(stem) = name.strip_suffix(".svganim.ron") {
            let text = fs::read_to_string(&path)
                .map_err(|e| PublishError::Io(format!("read {}: {e}", path.display())))?;
            let clip = SvgAnimClip::from_ron_str(&text)
                .map_err(|e| PublishError::Validation(format!("{}: {e}", path.display())))?;
            let bytes = compile_clip_to_postcard(&clip)
                .map_err(|e| PublishError::Validation(format!("{}: {e}", path.display())))?;

            let out_path = root_dst
                .join(rel.parent().unwrap_or_else(|| Path::new("")))
                .join(format!("{stem}.svganim.postcard"));
            write_compiled(&out_path, &bytes)?;
            stats.compiled_clips += 1;
        } else if let Some(stem) = name.strip_suffix(".svggraph.ron") {
            let text = fs::read_to_string(&path)
                .map_err(|e| PublishError::Io(format!("read {}: {e}", path.display())))?;
            let graph = SvgAnimGraph::from_ron_str(&text)
                .map_err(|e| PublishError::Validation(format!("{}: {e}", path.display())))?;
            let bytes = compile_graph_to_postcard(&graph)
                .map_err(|e| PublishError::Validation(format!("{}: {e}", path.display())))?;

            let out_path = root_dst
                .join(rel.parent().unwrap_or_else(|| Path::new("")))
                .join(format!("{stem}.svggraph.postcard"));
            write_compiled(&out_path, &bytes)?;
            stats.compiled_graphs += 1;
        }
    }
    Ok(())
}

fn write_compiled(path: &Path, bytes: &[u8]) -> Result<(), PublishError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| PublishError::Io(format!("create_dir_all {}: {e}", parent.display())))?;
    }
    fs::write(path, bytes)
        .map_err(|e| PublishError::Io(format!("write {}: {e}", path.display())))
}
