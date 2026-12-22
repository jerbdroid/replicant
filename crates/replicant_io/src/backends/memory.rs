use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque};
use std::sync::Mutex;

use crate::IoBackendKind;
use crate::backends::{BackendCaps, BackendRequest, MountBackend};
use crate::error::{IoError, IoResult};
use crate::event::{FileChangeEvent, FileChangeKind, IoCompletion};
use crate::path::{StorageDomain, VfsPath};
use crate::request::{FileMetadata, IoHandle, IoPayload, IoPriority};

/// Controls when [`MemoryBackend`] executes submitted requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemoryExecutionMode {
    /// Execute immediately inside `submit()` and push straight to the completion queue.
    #[default]
    Immediate,
    /// Queue jobs in priority order until tests call [`MemoryBackend::step`] or [`MemoryBackend::step_all`].
    ManualStep,
}

struct PendingJob {
    priority: IoPriority,
    seq: u64,
    handle: IoHandle,
    req: BackendRequest,
}

impl PartialEq for PendingJob {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.seq == other.seq
    }
}

impl Eq for PendingJob {}

impl PartialOrd for PendingJob {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PendingJob {
    fn cmp(&self, other: &Self) -> Ordering {
        // Higher priority first; FIFO (lower seq) within the same priority lane.
        self.priority
            .cmp(&other.priority)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

struct MemoryEntry {
    bytes: Vec<u8>,
    modified_unix_secs: Option<u64>,
}

struct MemoryState {
    files: BTreeMap<VfsPath, MemoryEntry>,
    pending: BinaryHeap<PendingJob>,
    cancelled: HashSet<IoHandle>,
    completions: Vec<IoCompletion>,
    next_seq: u64,
    next_errors: VecDeque<IoError>,
    path_errors: HashMap<VfsPath, IoError>,
    pending_changes: Vec<(VfsPath, FileChangeKind)>,
}

/// Deterministic in-memory [`MountBackend`] for CI, headless servers, and unit testing.
///
/// Supports both immediate execution and manual priority-stepped execution, as well as
/// fault injection (`inject_next_error`, `inject_error_for_path`).
pub struct MemoryBackend {
    caps: BackendCaps,
    mode: MemoryExecutionMode,
    state: Mutex<MemoryState>,
}

impl Default for MemoryBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryBackend {
    pub fn new() -> Self {
        Self::with_config(BackendCaps::ALL, MemoryExecutionMode::Immediate)
    }

    pub fn new_read_only() -> Self {
        Self::with_config(BackendCaps::READ_ONLY, MemoryExecutionMode::Immediate)
    }

    pub fn new_manual_step(caps: BackendCaps) -> Self {
        Self::with_config(caps, MemoryExecutionMode::ManualStep)
    }

    pub fn with_config(caps: BackendCaps, mode: MemoryExecutionMode) -> Self {
        Self {
            caps,
            mode,
            state: Mutex::new(MemoryState {
                files: BTreeMap::new(),
                pending: BinaryHeap::new(),
                cancelled: HashSet::new(),
                completions: Vec::new(),
                next_seq: 0,
                next_errors: VecDeque::new(),
                path_errors: HashMap::new(),
                pending_changes: Vec::new(),
            }),
        }
    }

    /// Builder helper to pre-populate a file in memory.
    pub fn with_file(self, path: &str, data: impl Into<Vec<u8>>) -> IoResult<Self> {
        self.insert_file(VfsPath::new(path)?, data.into());
        Ok(self)
    }

    /// Writes `data` at `path` and queues a deterministic [`FileChangeEvent`] (`Created` or `Modified`)
    /// delivered on the next [`crate::FileSystem::poll_file_changes`].
    pub fn write_and_notify(&self, path: &str, data: impl Into<Vec<u8>>) -> IoResult<()> {
        let vfs_path = VfsPath::new(path)?;
        let mut state = self.state.lock().expect("memory backend mutex poisoned");
        let kind = if state.files.contains_key(&vfs_path) {
            FileChangeKind::Modified
        } else {
            FileChangeKind::Created
        };
        state.files.insert(
            vfs_path.clone(),
            MemoryEntry {
                bytes: data.into(),
                modified_unix_secs: None,
            },
        );
        state.pending_changes.push((vfs_path, kind));
        Ok(())
    }

    /// Removes `path` and queues a deterministic [`FileChangeKind::Removed`] notification if it existed.
    pub fn remove_and_notify(&self, path: &str) -> IoResult<bool> {
        let vfs_path = VfsPath::new(path)?;
        let mut state = self.state.lock().expect("memory backend mutex poisoned");
        if state.files.remove(&vfs_path).is_some() {
            state
                .pending_changes
                .push((vfs_path, FileChangeKind::Removed));
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn insert_file(&self, path: VfsPath, data: Vec<u8>) {
        let mut state = self.state.lock().expect("memory backend mutex poisoned");
        state.files.insert(
            path,
            MemoryEntry {
                bytes: data,
                modified_unix_secs: None,
            },
        );
    }

    pub fn file_bytes(&self, path: &VfsPath) -> Option<Vec<u8>> {
        let state = self.state.lock().expect("memory backend mutex poisoned");
        state.files.get(path).map(|e| e.bytes.clone())
    }

    pub fn pending_count(&self) -> usize {
        let state = self.state.lock().expect("memory backend mutex poisoned");
        state.pending.len()
    }

    /// Forces the next executed operation on this backend to fail with `error`.
    pub fn inject_next_error(&self, error: IoError) {
        let mut state = self.state.lock().expect("memory backend mutex poisoned");
        state.next_errors.push_back(error);
    }

    /// Forces the next operation targeting `path` to fail with `error` (one-shot).
    pub fn inject_error_for_path(&self, path: VfsPath, error: IoError) {
        let mut state = self.state.lock().expect("memory backend mutex poisoned");
        state.path_errors.insert(path, error);
    }

    /// In [`MemoryExecutionMode::ManualStep`], executes up to `max_jobs` highest-priority
    /// queued jobs and moves their results to the completion queue. Returns jobs executed.
    pub fn step(&self, max_jobs: usize) -> usize {
        let mut state = self.state.lock().expect("memory backend mutex poisoned");
        let mut processed = 0;
        while processed < max_jobs {
            let Some(job) = state.pending.pop() else {
                break;
            };
            let completion = self.execute_locked(&mut state, job.handle, job.req);
            state.completions.push(completion);
            processed += 1;
        }
        processed
    }

    /// Executes all queued jobs in priority order. Returns jobs executed.
    pub fn step_all(&self) -> usize {
        self.step(usize::MAX)
    }

    fn execute_locked(
        &self,
        state: &mut MemoryState,
        handle: IoHandle,
        req: BackendRequest,
    ) -> IoCompletion {
        if state.cancelled.remove(&handle) {
            return IoCompletion::err(handle, IoError::Cancelled);
        }

        if let Some(err) = state.next_errors.pop_front() {
            return IoCompletion::err(handle, err);
        }

        if let Some(err) = state.path_errors.remove(req.path()) {
            return IoCompletion::err(handle, err);
        }

        let result = match req {
            BackendRequest::ReadAll { path, .. } => {
                if !self.caps.contains(BackendCaps::READ) {
                    Err(IoError::UnsupportedOperation {
                        backend: IoBackendKind::Memory,
                        op: "read_all",
                    })
                } else {
                    state
                        .files
                        .get(&path)
                        .map(|e| IoPayload::Bytes(e.bytes.clone()))
                        .ok_or(IoError::NotFound)
                }
            }
            BackendRequest::ReadRange {
                path,
                offset,
                len,
                dst,
                ..
            } => {
                if !self.caps.contains(BackendCaps::RANGE_READ) {
                    Err(IoError::UnsupportedOperation {
                        backend: IoBackendKind::Memory,
                        op: "read_range",
                    })
                } else if let Some(entry) = state.files.get(&path) {
                    let file_size = entry.bytes.len() as u64;
                    let end = offset.checked_add(len as u64);
                    match end {
                        Some(end_u64) if end_u64 <= file_size => {
                            let start = offset as usize;
                            let slice = &entry.bytes[start..start + len];
                            let mut buf = dst.unwrap_or_else(|| Vec::with_capacity(len));
                            buf.clear();
                            buf.extend_from_slice(slice);
                            Ok(IoPayload::Bytes(buf))
                        }
                        _ => Err(IoError::OutOfRange {
                            offset,
                            len,
                            file_size,
                        }),
                    }
                } else {
                    Err(IoError::NotFound)
                }
            }
            BackendRequest::WriteAtomic { path, data, .. } => {
                if !self.caps.contains(BackendCaps::WRITE) {
                    Err(IoError::UnsupportedOperation {
                        backend: IoBackendKind::Memory,
                        op: "write_atomic",
                    })
                } else if path.is_root() {
                    Err(IoError::InvalidPath {
                        path: String::new(),
                        reason: "cannot write to domain root",
                    })
                } else {
                    let bytes = data.len();
                    state.files.insert(
                        path,
                        MemoryEntry {
                            bytes: data,
                            modified_unix_secs: None,
                        },
                    );
                    Ok(IoPayload::Written { bytes })
                }
            }
            BackendRequest::Remove { path, .. } => {
                if !self.caps.contains(BackendCaps::WRITE) {
                    Err(IoError::UnsupportedOperation {
                        backend: IoBackendKind::Memory,
                        op: "remove",
                    })
                } else if state.files.remove(&path).is_some() {
                    Ok(IoPayload::Removed)
                } else {
                    Err(IoError::NotFound)
                }
            }
            BackendRequest::Stat { path, .. } => {
                if let Some(entry) = state.files.get(&path) {
                    Ok(IoPayload::Metadata(FileMetadata {
                        size: entry.bytes.len() as u64,
                        modified_unix_secs: entry.modified_unix_secs,
                        is_dir: false,
                    }))
                } else if path.is_root() || has_directory_prefix(&state.files, &path) {
                    Ok(IoPayload::Metadata(FileMetadata {
                        size: 0,
                        modified_unix_secs: None,
                        is_dir: true,
                    }))
                } else {
                    Err(IoError::NotFound)
                }
            }
            BackendRequest::ListDir { path, .. } => {
                if !self.caps.contains(BackendCaps::LIST_DIR) {
                    Err(IoError::UnsupportedOperation {
                        backend: IoBackendKind::Memory,
                        op: "list_dir",
                    })
                } else {
                    let entries = list_direct_children(&state.files, &path);
                    if entries.is_empty() && !path.is_root() {
                        Err(IoError::NotFound)
                    } else {
                        Ok(IoPayload::DirEntries(entries))
                    }
                }
            }
        };

        IoCompletion { handle, result }
    }
}

fn has_directory_prefix(files: &BTreeMap<VfsPath, MemoryEntry>, dir: &VfsPath) -> bool {
    let prefix = format!("{}/", dir.as_str());
    files.keys().any(|k| k.as_str().starts_with(&prefix))
}

fn list_direct_children(files: &BTreeMap<VfsPath, MemoryEntry>, dir: &VfsPath) -> Vec<String> {
    let mut children = BTreeSet::new();
    let prefix = if dir.is_root() {
        String::new()
    } else {
        format!("{}/", dir.as_str())
    };

    for key in files.keys() {
        let rest = if prefix.is_empty() {
            key.as_str()
        } else if let Some(stripped) = key.as_str().strip_prefix(&prefix) {
            stripped
        } else {
            continue;
        };

        if let Some((first_segment, _)) = rest.split_once('/') {
            children.insert(first_segment.to_string());
        } else if !rest.is_empty() {
            children.insert(rest.to_string());
        }
    }

    children.into_iter().collect()
}

impl MountBackend for MemoryBackend {
    fn kind(&self) -> IoBackendKind {
        IoBackendKind::Memory
    }

    fn capabilities(&self) -> BackendCaps {
        self.caps
    }

    fn contains(&self, path: &VfsPath) -> bool {
        let state = self.state.lock().expect("memory backend mutex poisoned");
        state.files.contains_key(path) || has_directory_prefix(&state.files, path)
    }

    fn submit(&self, handle: IoHandle, req: BackendRequest) -> IoResult<()> {
        let mut state = self.state.lock().expect("memory backend mutex poisoned");
        match self.mode {
            MemoryExecutionMode::Immediate => {
                let completion = self.execute_locked(&mut state, handle, req);
                state.completions.push(completion);
            }
            MemoryExecutionMode::ManualStep => {
                let seq = state.next_seq;
                state.next_seq = state.next_seq.wrapping_add(1);
                let priority = req.priority();
                state.pending.push(PendingJob {
                    priority,
                    seq,
                    handle,
                    req,
                });
            }
        }
        Ok(())
    }

    fn cancel(&self, handle: IoHandle) {
        let mut state = self.state.lock().expect("memory backend mutex poisoned");
        state.cancelled.insert(handle);
    }

    fn poll_completions(&self, out: &mut Vec<IoCompletion>) {
        let mut state = self.state.lock().expect("memory backend mutex poisoned");
        out.append(&mut state.completions);
    }

    fn poll_file_changes(&self, domain: StorageDomain, out: &mut Vec<FileChangeEvent>) {
        let mut state = self.state.lock().expect("memory backend mutex poisoned");
        for (path, kind) in state.pending_changes.drain(..) {
            out.push(FileChangeEvent::new(domain, path, kind));
        }
    }

    fn read_blocking(&self, path: &VfsPath) -> IoResult<Vec<u8>> {
        if !self.caps.contains(BackendCaps::READ) {
            return Err(IoError::UnsupportedOperation {
                backend: IoBackendKind::Memory,
                op: "read_blocking",
            });
        }
        let mut state = self.state.lock().expect("memory backend mutex poisoned");
        if let Some(err) = state.next_errors.pop_front() {
            return Err(err);
        }
        if let Some(err) = state.path_errors.remove(path) {
            return Err(err);
        }
        state
            .files
            .get(path)
            .map(|e| e.bytes.clone())
            .ok_or(IoError::NotFound)
    }
}
