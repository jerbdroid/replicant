pub mod memory;
pub mod native_fs;
pub mod pak;

use std::ops::{BitAnd, BitOr, BitOrAssign};

use crate::IoBackendKind;
use crate::error::{IoError, IoResult};
use crate::event::{FileChangeEvent, IoCompletion};
use crate::path::{StorageDomain, VfsPath};
use crate::request::{IoHandle, IoPriority, IoRequest};

/// Zero-dependency capability bitmask reported by a [`MountBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct BackendCaps(u32);

impl BackendCaps {
    pub const NONE: Self = Self(0);
    pub const READ: Self = Self(1 << 0);
    pub const WRITE: Self = Self(1 << 1);
    pub const RANGE_READ: Self = Self(1 << 2);
    pub const LIST_DIR: Self = Self(1 << 3);
    pub const WATCH: Self = Self(1 << 4);

    pub const READ_ONLY: Self = Self(Self::READ.0 | Self::RANGE_READ.0 | Self::LIST_DIR.0);
    pub const ALL: Self =
        Self(Self::READ.0 | Self::WRITE.0 | Self::RANGE_READ.0 | Self::LIST_DIR.0);

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn bits(self) -> u32 {
        self.0
    }
}

impl BitOr for BackendCaps {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for BackendCaps {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for BackendCaps {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

/// Domain-stripped I/O request dispatched to a specific [`MountBackend`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendRequest {
    ReadAll {
        path: VfsPath,
        priority: IoPriority,
    },
    ReadRange {
        path: VfsPath,
        offset: u64,
        len: usize,
        priority: IoPriority,
        dst: Option<Vec<u8>>,
    },
    WriteAtomic {
        path: VfsPath,
        data: Vec<u8>,
        priority: IoPriority,
    },
    Remove {
        path: VfsPath,
        priority: IoPriority,
    },
    Stat {
        path: VfsPath,
        priority: IoPriority,
    },
    ListDir {
        path: VfsPath,
        priority: IoPriority,
    },
}

impl BackendRequest {
    pub fn from_io_request(req: IoRequest) -> (StorageDomain, Self) {
        match req {
            IoRequest::ReadAll {
                domain,
                path,
                priority,
            } => (domain, Self::ReadAll { path, priority }),
            IoRequest::ReadRange {
                domain,
                path,
                offset,
                len,
                priority,
                dst,
            } => (
                domain,
                Self::ReadRange {
                    path,
                    offset,
                    len,
                    priority,
                    dst,
                },
            ),
            IoRequest::WriteAtomic {
                domain,
                path,
                data,
                priority,
            } => (
                domain,
                Self::WriteAtomic {
                    path,
                    data,
                    priority,
                },
            ),
            IoRequest::Remove {
                domain,
                path,
                priority,
            } => (domain, Self::Remove { path, priority }),
            IoRequest::Stat {
                domain,
                path,
                priority,
            } => (domain, Self::Stat { path, priority }),
            IoRequest::ListDir {
                domain,
                path,
                priority,
            } => (domain, Self::ListDir { path, priority }),
        }
    }

    pub fn path(&self) -> &VfsPath {
        match self {
            Self::ReadAll { path, .. }
            | Self::ReadRange { path, .. }
            | Self::WriteAtomic { path, .. }
            | Self::Remove { path, .. }
            | Self::Stat { path, .. }
            | Self::ListDir { path, .. } => path,
        }
    }

    pub const fn priority(&self) -> IoPriority {
        match self {
            Self::ReadAll { priority, .. }
            | Self::ReadRange { priority, .. }
            | Self::WriteAtomic { priority, .. }
            | Self::Remove { priority, .. }
            | Self::Stat { priority, .. }
            | Self::ListDir { priority, .. } => *priority,
        }
    }
}

/// Pluggable storage backend mounted into a [`crate::FileSystem`] domain.
pub trait MountBackend: Send + Sync {
    fn kind(&self) -> IoBackendKind;
    fn capabilities(&self) -> BackendCaps;

    /// Fast existence check used for top-down mount-stack resolution.
    fn contains(&self, path: &VfsPath) -> bool;

    /// Non-blocking submission of a backend I/O operation.
    fn submit(&self, handle: IoHandle, req: BackendRequest) -> IoResult<()>;

    /// Best-effort cancellation of an in-flight handle.
    fn cancel(&self, handle: IoHandle);

    /// Drains completed operations into `out` without blocking.
    fn poll_completions(&self, out: &mut Vec<IoCompletion>);

    /// Drains file change notifications into `out` without blocking (no-op unless watching).
    fn poll_file_changes(&self, _domain: StorageDomain, _out: &mut Vec<FileChangeEvent>) {}

    /// Optional synchronous read for desktop boot/CLI tools.
    fn read_blocking(&self, path: &VfsPath) -> IoResult<Vec<u8>> {
        let _ = path;
        Err(IoError::UnsupportedOperation {
            backend: self.kind(),
            op: "read_blocking",
        })
    }
}
