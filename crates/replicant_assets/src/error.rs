use std::error::Error;
use std::fmt;

use replicant_io::{IoError, VfsUri};
use replicant_rhi::RhiError;

/// Errors produced during asset loading, dependency resolution, CPU decoding, or GPU upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssetError {
    Io(IoError),
    InvalidUri(String),
    NoLoaderForExtension {
        extension: String,
        uri: VfsUri,
    },
    LoaderNotRegistered {
        type_name: &'static str,
    },
    DependencyCycle(Vec<String>),
    DependencyFailed {
        dependency: String,
        reason: String,
    },
    Decode(String),
    GpuUpload(String),
    Cancelled,
    UnsupportedCompression(String),
}

impl fmt::Display for AssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "asset I/O error: {err}"),
            Self::InvalidUri(msg) => write!(f, "invalid asset URI: {msg}"),
            Self::NoLoaderForExtension { extension, uri } => {
                write!(f, "no asset loader registered for '.{extension}' ({uri})")
            }
            Self::LoaderNotRegistered { type_name } => {
                write!(f, "no asset loader registered for asset type '{type_name}'")
            }
            Self::DependencyCycle(cycle) => {
                write!(f, "asset dependency cycle detected: {}", cycle.join(" -> "))
            }
            Self::DependencyFailed { dependency, reason } => {
                write!(f, "asset dependency '{dependency}' failed: {reason}")
            }
            Self::Decode(msg) => write!(f, "asset decode error: {msg}"),
            Self::GpuUpload(msg) => write!(f, "asset GPU upload error: {msg}"),
            Self::Cancelled => f.write_str("asset load cancelled"),
            Self::UnsupportedCompression(msg) => {
                write!(f, "unsupported compressed texture format: {msg}")
            }
        }
    }
}

impl Error for AssetError {}

impl From<IoError> for AssetError {
    fn from(value: IoError) -> Self {
        Self::Io(value)
    }
}

impl From<RhiError> for AssetError {
    fn from(value: RhiError) -> Self {
        Self::GpuUpload(value.to_string())
    }
}
