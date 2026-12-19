use std::error::Error;
use std::fmt;

use crate::PlatformBackendKind;

pub type PlatformResult<T> = Result<T, PlatformError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlatformError {
    BackendUnsupportedOnOs {
        backend: PlatformBackendKind,
        os: &'static str,
    },
    BackendNotImplemented {
        backend: PlatformBackendKind,
        detail: &'static str,
    },
    OsError {
        backend: PlatformBackendKind,
        code: i32,
        message: String,
    },
    InvalidWindowId,
    WindowAlreadyClosed,
}

impl fmt::Display for PlatformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BackendUnsupportedOnOs { backend, os } => {
                write!(f, "platform backend {backend} is not supported on OS '{os}'")
            }
            Self::BackendNotImplemented { backend, detail } => {
                write!(f, "platform backend {backend} is scaffolded: {detail}")
            }
            Self::OsError {
                backend,
                code,
                message,
            } => {
                write!(f, "{backend} OS error ({code:#x}): {message}")
            }
            Self::InvalidWindowId => f.write_str("invalid or stale WindowId"),
            Self::WindowAlreadyClosed => f.write_str("window has already been closed"),
        }
    }
}

impl Error for PlatformError {}
