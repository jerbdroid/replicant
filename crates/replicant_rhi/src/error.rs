use std::error::Error;
use std::fmt;

use crate::types::Backend;

pub type RhiResult<T> = Result<T, RhiError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RhiError {
    /// The requested backend cannot run natively on the host operating system
    /// (for example, DirectX 12 on Linux/macOS or Metal on Windows/Linux).
    BackendUnsupportedOnOs {
        backend: Backend,
        os: &'static str,
    },
    /// The backend feature was disabled at compile time via Cargo features.
    BackendDisabledAtCompileTime {
        backend: Backend,
    },
    /// The backend is scaffolded in the RHI enum dispatch layer, awaiting its native driver crate.
    BackendNotImplemented {
        backend: Backend,
        detail: &'static str,
    },
    /// Failed to dynamically load the runtime/driver library (e.g. `vulkan-1.dll`, `d3d12.dll`).
    LoaderError {
        backend: Backend,
        message: String,
    },
    /// Native graphics API call returned an error.
    ApiError {
        backend: Backend,
        message: String,
    },
    /// No GPU adapter matched the requested criteria across probed backends.
    NoSuitableAdapter {
        detail: String,
    },
    /// A stale or invalid generational resource handle was passed to the device.
    InvalidHandle {
        resource_kind: &'static str,
    },
    /// Shader package did not contain compiled Slang target bytecode for the active backend.
    MissingShaderTarget {
        shader_name: String,
        backend: Backend,
    },
    /// Malformed shader bytecode (e.g. SPIR-V byte length not divisible by 4).
    InvalidShaderBytecode {
        backend: Backend,
        message: String,
    },
}

impl fmt::Display for RhiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BackendUnsupportedOnOs { backend, os } => {
                write!(f, "{backend} is not supported on host OS '{os}'")
            }
            Self::BackendDisabledAtCompileTime { backend } => {
                write!(f, "{backend} backend feature was not enabled at compile time")
            }
            Self::BackendNotImplemented { backend, detail } => {
                write!(f, "{backend} backend is scaffolded but not yet active: {detail}")
            }
            Self::LoaderError { backend, message } => {
                write!(f, "failed to load {backend} runtime: {message}")
            }
            Self::ApiError { backend, message } => {
                write!(f, "{backend} API error: {message}")
            }
            Self::NoSuitableAdapter { detail } => {
                write!(f, "no suitable GPU adapter found: {detail}")
            }
            Self::InvalidHandle { resource_kind } => {
                write!(f, "invalid or stale {resource_kind} handle")
            }
            Self::MissingShaderTarget {
                shader_name,
                backend,
            } => {
                write!(
                    f,
                    "Slang shader '{shader_name}' is missing target bytecode for {backend} ({})",
                    backend.slang_target()
                )
            }
            Self::InvalidShaderBytecode { backend, message } => {
                write!(f, "invalid {backend} shader bytecode: {message}")
            }
        }
    }
}

impl Error for RhiError {}
