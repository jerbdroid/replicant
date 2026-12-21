use std::fmt;

use replicant_io::IoError;

/// Error returned while parsing, decoding, or uploading a glTF 2.0 / GLB asset.
///
/// Implements `Clone + PartialEq + Eq + Send + Sync + 'static` so it can be embedded directly
/// inside [`crate::GltfLoadEvent`] for Cerberus event channels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GltfError {
    Io(IoError),
    Parse(String),
    Uri(String),
    Base64(String),
    ImageDecode(String),
    Unsupported(String),
    GpuUpload(String),
}

impl fmt::Display for GltfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "glTF I/O error: {err}"),
            Self::Parse(msg) => write!(f, "glTF parse error: {msg}"),
            Self::Uri(msg) => write!(f, "glTF URI error: {msg}"),
            Self::Base64(msg) => write!(f, "glTF base64 error: {msg}"),
            Self::ImageDecode(msg) => write!(f, "glTF image decode error: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported glTF feature: {msg}"),
            Self::GpuUpload(msg) => write!(f, "glTF GPU upload error: {msg}"),
        }
    }
}

impl std::error::Error for GltfError {}

impl From<IoError> for GltfError {
    fn from(value: IoError) -> Self {
        Self::Io(value)
    }
}
