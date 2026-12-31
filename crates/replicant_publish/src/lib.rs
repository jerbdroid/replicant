//! Game publishing pipeline for Replicant:
//! - Deterministic `.rpak` asset packing ([`packer`])
//! - Standalone launcher crate generation ([`launcher`])
//! - Static Native AOT Cargo release build runner & binary bundler ([`runner`])

pub mod launcher;
pub mod packer;
pub mod runner;
pub mod svg_anim;

use std::fmt;

pub use packer::{PakBuildOptions, PakBuildStats, StagedPak, stage_assets_dir};
pub use runner::{
    PublishDiagnostic, PublishDiagnosticLevel, PublishHandle, PublishOptions, PublishProgress,
    PublishResult, PublishRunner, PublishStage,
};
pub use svg_anim::{SvgAnimCompileStats, compile_svg_anim_assets_dir};

/// Error returned during game publishing.
#[derive(Debug)]
pub enum PublishError {
    Validation(String),
    Io(String),
    BuildFailed {
        message: String,
        diagnostics: Vec<PublishDiagnostic>,
    },
}

impl fmt::Display for PublishError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(msg) => write!(f, "publish validation error: {msg}"),
            Self::Io(msg) => write!(f, "publish I/O error: {msg}"),
            Self::BuildFailed { message, .. } => write!(f, "publish build failed: {message}"),
        }
    }
}

impl std::error::Error for PublishError {}
