use crate::error::IoResult;
use crate::path::{StorageDomain, VfsPath};
use crate::request::{IoHandle, IoPayload};

/// Completed async I/O event (`Send + Sync + 'static` for direct `cerberus::events::Events` use).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoCompletion {
    pub handle: IoHandle,
    pub result: IoResult<IoPayload>,
}

impl IoCompletion {
    pub fn ok(handle: IoHandle, payload: IoPayload) -> Self {
        Self {
            handle,
            result: Ok(payload),
        }
    }

    pub fn err(handle: IoHandle, error: crate::error::IoError) -> Self {
        Self {
            handle,
            result: Err(error),
        }
    }

    pub fn is_ok(&self) -> bool {
        self.result.is_ok()
    }

    pub fn is_err(&self) -> bool {
        self.result.is_err()
    }
}

/// Reusable completion batch buffer populated by `FileSystem::poll_completions`.
///
/// Designed for zero-allocation integration with `cerberus::events::Events<IoCompletion>::drain_from`:
/// ```ignore
/// fs.poll_completions(&mut io_events);
/// world.resource_mut::<Events<IoCompletion>>().unwrap()
///     .drain_from(&mut io_events.completions);
/// ```
#[derive(Debug, Default)]
pub struct IoEvents {
    pub completions: Vec<IoCompletion>,
}

impl IoEvents {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.completions.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.completions.is_empty()
    }

    pub fn len(&self) -> usize {
        self.completions.len()
    }
}

/// Kind of filesystem change detected by a watching [`crate::MountBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FileChangeKind {
    Created,
    Modified,
    Removed,
}

/// VFS-level file change notification (`Send + Sync + 'static` for `cerberus::events::Events`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FileChangeEvent {
    pub domain: StorageDomain,
    pub path: VfsPath,
    pub kind: FileChangeKind,
}

impl FileChangeEvent {
    #[must_use]
    pub fn new(domain: StorageDomain, path: VfsPath, kind: FileChangeKind) -> Self {
        Self { domain, path, kind }
    }
}

/// Reusable batch buffer populated by [`crate::FileSystem::poll_file_changes`].
#[derive(Debug, Default)]
pub struct FileChangeEvents {
    pub changes: Vec<FileChangeEvent>,
}

impl FileChangeEvents {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.changes.clear();
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.changes.is_empty()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.changes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::IoError;
    use crate::path::{StorageDomain, VfsPath, VfsUri};
    use crate::request::{FileMetadata, IoPriority, IoRequest};

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    #[test]
    fn core_types_satisfy_cerberus_event_bounds() {
        assert_send_sync_static::<IoHandle>();
        assert_send_sync_static::<IoPriority>();
        assert_send_sync_static::<IoRequest>();
        assert_send_sync_static::<FileMetadata>();
        assert_send_sync_static::<IoPayload>();
        assert_send_sync_static::<IoCompletion>();
        assert_send_sync_static::<IoEvents>();
        assert_send_sync_static::<IoError>();
        assert_send_sync_static::<StorageDomain>();
        assert_send_sync_static::<VfsPath>();
        assert_send_sync_static::<VfsUri>();
    }

    #[test]
    fn io_events_buffer_retains_capacity_on_clear() {
        let mut events = IoEvents::new();
        assert!(events.is_empty());

        events
            .completions
            .push(IoCompletion::ok(IoHandle::new(1), IoPayload::Removed));
        assert_eq!(events.len(), 1);
        assert!(events.completions[0].is_ok());

        let cap = events.completions.capacity();
        events.clear();
        assert!(events.is_empty());
        assert_eq!(events.completions.capacity(), cap);
    }
}
