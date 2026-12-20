use std::fmt;

use crate::path::{StorageDomain, VfsPath};

/// Opaque, monotonically allocated handle identifying an in-flight I/O request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IoHandle(u64);

impl IoHandle {
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl fmt::Display for IoHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "IoHandle({})", self.0)
    }
}

/// Scheduling priority for async I/O operations.
///
/// Higher variants preempt lower ones in backend worker queues.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum IoPriority {
    Background = 0,
    #[default]
    Normal = 1,
    Streaming = 2,
    Critical = 3,
}

/// Asynchronous file I/O request submitted to the VFS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IoRequest {
    ReadAll {
        domain: StorageDomain,
        path: VfsPath,
        priority: IoPriority,
    },
    ReadRange {
        domain: StorageDomain,
        path: VfsPath,
        offset: u64,
        len: usize,
        priority: IoPriority,
        /// Optional caller-owned/pooled buffer reused by the backend to avoid heap churn.
        dst: Option<Vec<u8>>,
    },
    WriteAtomic {
        domain: StorageDomain,
        path: VfsPath,
        data: Vec<u8>,
        priority: IoPriority,
    },
    Remove {
        domain: StorageDomain,
        path: VfsPath,
        priority: IoPriority,
    },
    Stat {
        domain: StorageDomain,
        path: VfsPath,
        priority: IoPriority,
    },
    ListDir {
        domain: StorageDomain,
        path: VfsPath,
        priority: IoPriority,
    },
}

impl IoRequest {
    pub fn read_all(domain: StorageDomain, path: VfsPath) -> Self {
        Self::ReadAll {
            domain,
            path,
            priority: IoPriority::Normal,
        }
    }

    pub fn read_range(domain: StorageDomain, path: VfsPath, offset: u64, len: usize) -> Self {
        Self::ReadRange {
            domain,
            path,
            offset,
            len,
            priority: IoPriority::Normal,
            dst: None,
        }
    }

    pub fn read_range_into(
        domain: StorageDomain,
        path: VfsPath,
        offset: u64,
        len: usize,
        dst: Vec<u8>,
    ) -> Self {
        Self::ReadRange {
            domain,
            path,
            offset,
            len,
            priority: IoPriority::Normal,
            dst: Some(dst),
        }
    }

    pub fn write_atomic(domain: StorageDomain, path: VfsPath, data: Vec<u8>) -> Self {
        Self::WriteAtomic {
            domain,
            path,
            data,
            priority: IoPriority::Normal,
        }
    }

    pub fn remove(domain: StorageDomain, path: VfsPath) -> Self {
        Self::Remove {
            domain,
            path,
            priority: IoPriority::Normal,
        }
    }

    pub fn stat(domain: StorageDomain, path: VfsPath) -> Self {
        Self::Stat {
            domain,
            path,
            priority: IoPriority::Normal,
        }
    }

    pub fn list_dir(domain: StorageDomain, path: VfsPath) -> Self {
        Self::ListDir {
            domain,
            path,
            priority: IoPriority::Normal,
        }
    }

    pub fn with_priority(mut self, new_priority: IoPriority) -> Self {
        match &mut self {
            Self::ReadAll { priority, .. }
            | Self::ReadRange { priority, .. }
            | Self::WriteAtomic { priority, .. }
            | Self::Remove { priority, .. }
            | Self::Stat { priority, .. }
            | Self::ListDir { priority, .. } => *priority = new_priority,
        }
        self
    }

    pub const fn domain(&self) -> StorageDomain {
        match self {
            Self::ReadAll { domain, .. }
            | Self::ReadRange { domain, .. }
            | Self::WriteAtomic { domain, .. }
            | Self::Remove { domain, .. }
            | Self::Stat { domain, .. }
            | Self::ListDir { domain, .. } => *domain,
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

    pub const fn is_write(&self) -> bool {
        matches!(self, Self::WriteAtomic { .. } | Self::Remove { .. })
    }
}

/// Platform-agnostic file metadata returned by [`IoRequest::Stat`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileMetadata {
    pub size: u64,
    pub modified_unix_secs: Option<u64>,
    pub is_dir: bool,
}

/// Result payload carried by a successful [`crate::event::IoCompletion`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IoPayload {
    Bytes(Vec<u8>),
    Written { bytes: usize },
    Removed,
    Metadata(FileMetadata),
    DirEntries(Vec<String>),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn priority_ordering_is_monotonic() {
        assert!(IoPriority::Critical > IoPriority::Streaming);
        assert!(IoPriority::Streaming > IoPriority::Normal);
        assert!(IoPriority::Normal > IoPriority::Background);
    }

    #[test]
    fn request_builders_and_accessors() {
        let req = IoRequest::read_all(
            StorageDomain::Assets,
            VfsPath::new("shaders/main.spv").unwrap(),
        )
        .with_priority(IoPriority::Critical);

        assert_eq!(req.domain(), StorageDomain::Assets);
        assert_eq!(req.path().as_str(), "shaders/main.spv");
        assert_eq!(req.priority(), IoPriority::Critical);
        assert!(!req.is_write());

        let write = IoRequest::write_atomic(
            StorageDomain::SaveData,
            VfsPath::new("slot0.sav").unwrap(),
            vec![1, 2, 3],
        );
        assert!(write.is_write());
        assert_eq!(write.priority(), IoPriority::Normal);
    }
}
