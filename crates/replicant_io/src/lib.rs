//! Cross-Platform Virtual File System & Async I/O Abstraction for Replicant.
//!
//! Milestone 1 provides the core portable vocabulary:
//! 1. **Storage Domains & Virtual Paths** (`StorageDomain`, `VfsPath`, `VfsUri`).
//! 2. **Async I/O Request & Completion Types** (`IoHandle`, `IoPriority`, `IoRequest`,
//!    `IoPayload`, `FileMetadata`, `IoCompletion`, `IoEvents`), all `Send + Sync + 'static`
//!    for zero-allocation integration with `cerberus::events::Events`.
//! 3. **Platform-Agnostic Error Taxonomy** (`IoError`, `IoResult`, `IoBackendKind`).

pub mod error;
pub mod event;
pub mod path;
pub mod request;

use std::fmt;

pub use error::{IoError, IoResult};
pub use event::{IoCompletion, IoEvents};
pub use path::{StorageDomain, VfsPath, VfsUri};
pub use request::{FileMetadata, IoHandle, IoPayload, IoPriority, IoRequest};

/// Identifies the storage backend implementation behind a VFS mount.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IoBackendKind {
    Memory,
    NativeFs,
}

impl fmt::Display for IoBackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Memory => f.write_str("Memory"),
            Self::NativeFs => f.write_str("NativeFs"),
        }
    }
}
