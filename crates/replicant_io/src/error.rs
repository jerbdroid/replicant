use std::error::Error;
use std::fmt;

use crate::IoBackendKind;
use crate::path::StorageDomain;

pub type IoResult<T> = Result<T, IoError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IoError {
    InvalidPath {
        path: String,
        reason: &'static str,
    },
    NoMountForDomain(StorageDomain),
    ReadOnlyDomain(StorageDomain),
    NotFound,
    AlreadyExists,
    PermissionDenied,
    OutOfSpace,
    Cancelled,
    OutOfRange {
        offset: u64,
        len: usize,
        file_size: u64,
    },
    UnsupportedOperation {
        backend: IoBackendKind,
        op: &'static str,
    },
    OsError {
        backend: IoBackendKind,
        code: Option<i32>,
        message: String,
    },
}

impl fmt::Display for IoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPath { path, reason } => {
                write!(f, "invalid virtual path '{path}': {reason}")
            }
            Self::NoMountForDomain(domain) => {
                write!(f, "no backend mounted for storage domain '{domain}'")
            }
            Self::ReadOnlyDomain(domain) => {
                write!(f, "storage domain '{domain}' is read-only")
            }
            Self::NotFound => f.write_str("file or directory not found"),
            Self::AlreadyExists => f.write_str("file or directory already exists"),
            Self::PermissionDenied => f.write_str("permission denied"),
            Self::OutOfSpace => f.write_str("storage device out of space"),
            Self::Cancelled => f.write_str("I/O operation was cancelled"),
            Self::OutOfRange {
                offset,
                len,
                file_size,
            } => write!(
                f,
                "read range [{offset}..+{len}] exceeds file size ({file_size} bytes)"
            ),
            Self::UnsupportedOperation { backend, op } => {
                write!(f, "operation '{op}' is not supported by {backend} backend")
            }
            Self::OsError {
                backend,
                code: Some(code),
                message,
            } => write!(f, "{backend} OS error ({code}): {message}"),
            Self::OsError {
                backend,
                code: None,
                message,
            } => write!(f, "{backend} OS error: {message}"),
        }
    }
}

impl Error for IoError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_display_messages_are_clear() {
        assert_eq!(
            IoError::ReadOnlyDomain(StorageDomain::Assets).to_string(),
            "storage domain 'assets' is read-only"
        );
        assert_eq!(
            IoError::OutOfRange {
                offset: 16,
                len: 32,
                file_size: 20,
            }
            .to_string(),
            "read range [16..+32] exceeds file size (20 bytes)"
        );
        assert_eq!(
            IoError::OsError {
                backend: IoBackendKind::NativeFs,
                code: Some(5),
                message: "access denied".to_string(),
            }
            .to_string(),
            "NativeFs OS error (5): access denied"
        );
    }
}
