//! Compiled binary `.postcard` runtime assets for `replicant_publish`.
//!
//! Compiled rigs retain a verifiable FNV-1a content hash of the source `.svg`
//! bytes rather than baking unguarded raw `node_index` values.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::clip::SvgAnimClip;
use crate::graph::SvgAnimGraph;
use crate::rig::SvgRigAsset;
use crate::validation::{RigDiagnosticSeverity, validate_rig};

/// Magic header for compiled Replicant SVG animation binary assets.
pub const COMPILED_MAGIC: [u8; 4] = *b"RSVA";
/// Current binary container format version.
pub const COMPILED_FORMAT_VERSION: u32 = 1;

/// Errors returned when compiling or decoding `.postcard` SVG animation assets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompiledAssetError {
    InvalidMagic,
    UnsupportedFormatVersion { actual: u32, max_supported: u32 },
    ValidationFailed(String),
    Postcard(String),
}

impl fmt::Display for CompiledAssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => write!(f, "invalid compiled SVG animation magic header"),
            Self::UnsupportedFormatVersion {
                actual,
                max_supported,
            } => write!(
                f,
                "unsupported compiled SVG animation format version {actual} (max: {max_supported})"
            ),
            Self::ValidationFailed(msg) => write!(f, "rig validation failed: {msg}"),
            Self::Postcard(msg) => write!(f, "postcard codec error: {msg}"),
        }
    }
}

impl std::error::Error for CompiledAssetError {}

/// Deterministic 64-bit FNV-1a hash used to version-couple compiled rigs to their source `.svg`.
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct CompiledEnvelope<T> {
    magic: [u8; 4],
    format_version: u32,
    payload: T,
}

/// Compiled runtime representation of an [`SvgRigAsset`] version-coupled to its source `.svg`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledSvgRig {
    /// FNV-1a 64-bit hash of the source `.svg` bytes (when available at publish time).
    pub svg_content_hash: Option<u64>,
    pub rig: SvgRigAsset,
}

impl CompiledSvgRig {
    /// Verifies that `svg_bytes` matches the recorded source hash (returns `true` if no hash was recorded).
    #[must_use]
    pub fn matches_svg_bytes(&self, svg_bytes: &[u8]) -> bool {
        self.svg_content_hash
            .is_none_or(|expected| fnv1a_64(svg_bytes) == expected)
    }
}

/// Compiled runtime representation of a sorted [`SvgAnimClip`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledSvgClip {
    pub clip: SvgAnimClip,
}

/// Compiled runtime representation of an [`SvgAnimGraph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledSvgGraph {
    pub graph: SvgAnimGraph,
}

/// Validates and compiles an [`SvgRigAsset`] into binary `.svgrig.postcard` bytes.
pub fn compile_rig_to_postcard(
    rig: &SvgRigAsset,
    source_svg_bytes: Option<&[u8]>,
) -> Result<Vec<u8>, CompiledAssetError> {
    let diags = validate_rig(rig);
    if let Some(first_err) = diags
        .iter()
        .find(|d| d.severity() == RigDiagnosticSeverity::Error)
    {
        return Err(CompiledAssetError::ValidationFailed(format!("{first_err:?}")));
    }

    let envelope = CompiledEnvelope {
        magic: COMPILED_MAGIC,
        format_version: COMPILED_FORMAT_VERSION,
        payload: CompiledSvgRig {
            svg_content_hash: source_svg_bytes.map(fnv1a_64),
            rig: rig.clone(),
        },
    };
    postcard::to_stdvec(&envelope).map_err(|e| CompiledAssetError::Postcard(e.to_string()))
}

/// Decodes a compiled `.svgrig.postcard` payload.
pub fn decode_compiled_rig(bytes: &[u8]) -> Result<CompiledSvgRig, CompiledAssetError> {
    decode_envelope(bytes)
}

/// Sorts keyframes/events and compiles an [`SvgAnimClip`] into binary `.svganim.postcard` bytes.
pub fn compile_clip_to_postcard(clip: &SvgAnimClip) -> Result<Vec<u8>, CompiledAssetError> {
    let mut sorted = clip.clone();
    sorted.sort_all();
    let envelope = CompiledEnvelope {
        magic: COMPILED_MAGIC,
        format_version: COMPILED_FORMAT_VERSION,
        payload: CompiledSvgClip { clip: sorted },
    };
    postcard::to_stdvec(&envelope).map_err(|e| CompiledAssetError::Postcard(e.to_string()))
}

/// Decodes a compiled `.svganim.postcard` payload.
pub fn decode_compiled_clip(bytes: &[u8]) -> Result<CompiledSvgClip, CompiledAssetError> {
    decode_envelope(bytes)
}

/// Compiles an [`SvgAnimGraph`] into binary `.svggraph.postcard` bytes.
pub fn compile_graph_to_postcard(graph: &SvgAnimGraph) -> Result<Vec<u8>, CompiledAssetError> {
    let envelope = CompiledEnvelope {
        magic: COMPILED_MAGIC,
        format_version: COMPILED_FORMAT_VERSION,
        payload: CompiledSvgGraph {
            graph: graph.clone(),
        },
    };
    postcard::to_stdvec(&envelope).map_err(|e| CompiledAssetError::Postcard(e.to_string()))
}

/// Decodes a compiled `.svggraph.postcard` payload.
pub fn decode_compiled_graph(bytes: &[u8]) -> Result<CompiledSvgGraph, CompiledAssetError> {
    decode_envelope(bytes)
}

fn decode_envelope<T: for<'de> Deserialize<'de>>(bytes: &[u8]) -> Result<T, CompiledAssetError> {
    let env: CompiledEnvelope<T> =
        postcard::from_bytes(bytes).map_err(|e| CompiledAssetError::Postcard(e.to_string()))?;
    if env.magic != COMPILED_MAGIC {
        return Err(CompiledAssetError::InvalidMagic);
    }
    if env.format_version == 0 || env.format_version > COMPILED_FORMAT_VERSION {
        return Err(CompiledAssetError::UnsupportedFormatVersion {
            actual: env.format_version,
            max_supported: COMPILED_FORMAT_VERSION,
        });
    }
    Ok(env.payload)
}
