use std::cmp::Ordering;
#[cfg(feature = "hot-reload")]
use std::collections::HashMap;
use std::collections::{BinaryHeap, HashSet};
use std::fs::{self, File};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
#[cfg(feature = "hot-reload")]
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
#[cfg(feature = "hot-reload")]
use std::time::{Duration, SystemTime};
use std::time::UNIX_EPOCH;

use crate::IoBackendKind;
use crate::backends::{BackendCaps, BackendRequest, MountBackend};
use crate::error::{IoError, IoResult};
#[cfg(feature = "hot-reload")]
use crate::event::{FileChangeEvent, FileChangeKind};
use crate::event::IoCompletion;
#[cfg(feature = "hot-reload")]
use crate::path::StorageDomain;
use crate::path::VfsPath;
use crate::request::{FileMetadata, IoHandle, IoPayload, IoPriority};

const DEFAULT_WORKER_THREADS: usize = 2;

struct QueuedJob {
    priority: IoPriority,
    seq: u64,
    handle: IoHandle,
    req: BackendRequest,
}

impl PartialEq for QueuedJob {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.seq == other.seq
    }
}

impl Eq for QueuedJob {}

impl PartialOrd for QueuedJob {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueuedJob {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

struct QueueState {
    pending: BinaryHeap<QueuedJob>,
    cancelled: HashSet<IoHandle>,
    next_seq: u64,
    shutdown: bool,
}

struct WorkerShared {
    root: PathBuf,
    caps: BackendCaps,
    queue: Mutex<QueueState>,
    condvar: Condvar,
    completions: Mutex<Vec<IoCompletion>>,
    #[cfg(feature = "hot-reload")]
    pending_changes: Mutex<Vec<(VfsPath, FileChangeKind)>>,
    #[cfg(feature = "hot-reload")]
    watch_stop: AtomicBool,
}

/// Cross-platform desktop [`MountBackend`] backed by `std::fs` and a priority worker pool.
///
/// All paths are sandboxed inside `root` (with symlink escape verification), ranged reads
/// reuse caller-supplied buffers when provided, and writes are committed atomically via
/// sibling temp file + `sync_all()` + `rename()`.
pub struct NativeFsBackend {
    shared: Arc<WorkerShared>,
    workers: Vec<JoinHandle<()>>,
    #[cfg(feature = "hot-reload")]
    watcher: Option<JoinHandle<()>>,
    #[cfg(feature = "hot-reload")]
    watching: bool,
}

impl NativeFsBackend {
    /// Creates a read-only desktop filesystem backend rooted at `root`.
    ///
    /// Returns `IoError::NotFound` if `root` does not exist.
    pub fn new_read_only(root: impl Into<PathBuf>) -> IoResult<Self> {
        Self::new(root, false, DEFAULT_WORKER_THREADS)
    }

    /// Creates a read-write desktop filesystem backend rooted at `root`,
    /// creating `root` (and parent directories) if it does not yet exist.
    pub fn new_read_write(root: impl Into<PathBuf>) -> IoResult<Self> {
        Self::new(root, true, DEFAULT_WORKER_THREADS)
    }

    /// Creates a desktop filesystem backend with explicit writability and worker pool size.
    pub fn new(root: impl Into<PathBuf>, writable: bool, worker_threads: usize) -> IoResult<Self> {
        let root_path = root.into();
        if writable {
            fs::create_dir_all(&root_path).map_err(map_io_error)?;
        }
        let canonical_root = fs::canonicalize(&root_path).map_err(map_io_error)?;
        if !canonical_root.is_dir() {
            return Err(IoError::InvalidPath {
                path: canonical_root.display().to_string(),
                reason: "NativeFsBackend root must be a directory",
            });
        }

        let caps = if writable {
            BackendCaps::ALL
        } else {
            BackendCaps::READ_ONLY
        };

        let shared = Arc::new(WorkerShared {
            root: canonical_root,
            caps,
            queue: Mutex::new(QueueState {
                pending: BinaryHeap::new(),
                cancelled: HashSet::new(),
                next_seq: 0,
                shutdown: false,
            }),
            condvar: Condvar::new(),
            completions: Mutex::new(Vec::new()),
            #[cfg(feature = "hot-reload")]
            pending_changes: Mutex::new(Vec::new()),
            #[cfg(feature = "hot-reload")]
            watch_stop: AtomicBool::new(false),
        });

        let thread_count = worker_threads.max(1);
        let mut workers = Vec::with_capacity(thread_count);
        for idx in 0..thread_count {
            let shared_clone = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("replicant-io-{idx}"))
                .spawn(move || worker_loop(&shared_clone))
                .map_err(map_io_error)?;
            workers.push(handle);
        }

        Ok(Self {
            shared,
            workers,
            #[cfg(feature = "hot-reload")]
            watcher: None,
            #[cfg(feature = "hot-reload")]
            watching: false,
        })
    }

    /// Enables debounced background filesystem watching on this mount (feature `hot-reload`).
    #[cfg(feature = "hot-reload")]
    pub fn with_watch(mut self, poll_interval: Duration) -> IoResult<Self> {
        if self.watching {
            return Ok(self);
        }
        let shared_clone = Arc::clone(&self.shared);
        let interval = poll_interval.max(Duration::from_millis(25));
        let handle = thread::Builder::new()
            .name("replicant-io-watch".to_string())
            .spawn(move || watch_loop(&shared_clone, interval))
            .map_err(map_io_error)?;
        self.watcher = Some(handle);
        self.watching = true;
        Ok(self)
    }

    pub fn root(&self) -> &Path {
        &self.shared.root
    }
}

impl Drop for NativeFsBackend {
    fn drop(&mut self) {
        #[cfg(feature = "hot-reload")]
        self.shared.watch_stop.store(true, AtomicOrdering::Relaxed);
        {
            let mut queue = self
                .shared
                .queue
                .lock()
                .expect("native_fs queue mutex poisoned");
            queue.shutdown = true;
            self.shared.condvar.notify_all();
        }

        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
        #[cfg(feature = "hot-reload")]
        if let Some(watcher) = self.watcher.take() {
            let _ = watcher.join();
        }
    }
}

impl MountBackend for NativeFsBackend {
    fn kind(&self) -> IoBackendKind {
        IoBackendKind::NativeFs
    }

    fn capabilities(&self) -> BackendCaps {
        #[cfg(feature = "hot-reload")]
        if self.watching {
            return self.shared.caps | BackendCaps::WATCH;
        }
        self.shared.caps
    }

    fn contains(&self, path: &VfsPath) -> bool {
        let candidate = join_vfs_path(&self.shared.root, path);
        match fs::canonicalize(&candidate) {
            Ok(canonical) => canonical.starts_with(&self.shared.root),
            Err(_) => false,
        }
    }

    fn submit(&self, handle: IoHandle, req: BackendRequest) -> IoResult<()> {
        let mut queue = self
            .shared
            .queue
            .lock()
            .expect("native_fs queue mutex poisoned");
        if queue.shutdown {
            return Err(IoError::Cancelled);
        }
        let seq = queue.next_seq;
        queue.next_seq = queue.next_seq.wrapping_add(1);
        let priority = req.priority();
        queue.pending.push(QueuedJob {
            priority,
            seq,
            handle,
            req,
        });
        self.shared.condvar.notify_one();
        Ok(())
    }

    fn cancel(&self, handle: IoHandle) {
        let mut queue = self
            .shared
            .queue
            .lock()
            .expect("native_fs queue mutex poisoned");
        queue.cancelled.insert(handle);
    }

    fn poll_completions(&self, out: &mut Vec<IoCompletion>) {
        let mut completions = self
            .shared
            .completions
            .lock()
            .expect("native_fs completions mutex poisoned");
        out.append(&mut completions);
    }

    #[cfg(feature = "hot-reload")]
    fn poll_file_changes(&self, domain: StorageDomain, out: &mut Vec<FileChangeEvent>) {
        let mut pending = self
            .shared
            .pending_changes
            .lock()
            .expect("native_fs pending_changes mutex poisoned");
        for (path, kind) in pending.drain(..) {
            out.push(FileChangeEvent::new(domain, path, kind));
        }
    }

    fn read_blocking(&self, path: &VfsPath) -> IoResult<Vec<u8>> {
        if !self.shared.caps.contains(BackendCaps::READ) {
            return Err(IoError::UnsupportedOperation {
                backend: IoBackendKind::NativeFs,
                op: "read_blocking",
            });
        }
        let resolved = resolve_existing(&self.shared.root, path)?;
        fs::read(&resolved).map_err(map_io_error)
    }
}

#[cfg(feature = "hot-reload")]
fn watch_loop(shared: &WorkerShared, interval: Duration) {
    let mut prev = scan_directory_snapshot(&shared.root);
    while !shared.watch_stop.load(AtomicOrdering::Relaxed) {
        thread::sleep(interval);
        if shared.watch_stop.load(AtomicOrdering::Relaxed) {
            break;
        }
        let curr = scan_directory_snapshot(&shared.root);
        let mut diffs = Vec::new();

        for (path, &(mtime, len)) in &curr {
            match prev.get(path) {
                None => diffs.push((path.clone(), FileChangeKind::Created)),
                Some(&(old_mtime, old_len)) if old_mtime != mtime || old_len != len => {
                    diffs.push((path.clone(), FileChangeKind::Modified));
                }
                _ => {}
            }
        }
        for path in prev.keys() {
            if !curr.contains_key(path) {
                diffs.push((path.clone(), FileChangeKind::Removed));
            }
        }

        if !diffs.is_empty() {
            let mut pending = shared
                .pending_changes
                .lock()
                .expect("native_fs pending_changes mutex poisoned");
            pending.extend(diffs);
        }
        prev = curr;
    }
}

#[cfg(feature = "hot-reload")]
fn scan_directory_snapshot(root: &Path) -> HashMap<VfsPath, (Option<SystemTime>, u64)> {
    let mut out = HashMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file()
                && let Ok(rel) = path.strip_prefix(root)
            {
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                if let Ok(vfs_path) = VfsPath::new(rel_str) {
                    out.insert(vfs_path, (meta.modified().ok(), meta.len()));
                }
            }
        }
    }
    out
}

fn worker_loop(shared: &WorkerShared) {
    loop {
        let (job, is_cancelled) = {
            let mut queue = shared.queue.lock().expect("native_fs queue mutex poisoned");
            while queue.pending.is_empty() && !queue.shutdown {
                queue = shared
                    .condvar
                    .wait(queue)
                    .expect("native_fs condvar poisoned");
            }
            if queue.pending.is_empty() && queue.shutdown {
                return;
            }
            let job = queue
                .pending
                .pop()
                .expect("pending queue checked non-empty");
            let is_cancelled = queue.cancelled.remove(&job.handle);
            (job, is_cancelled)
        };

        let completion = if is_cancelled {
            IoCompletion::err(job.handle, IoError::Cancelled)
        } else {
            let result = execute_job(&shared.root, shared.caps, job.handle, job.req);
            IoCompletion {
                handle: job.handle,
                result,
            }
        };

        let mut completions = shared
            .completions
            .lock()
            .expect("native_fs completions mutex poisoned");
        completions.push(completion);
    }
}

fn execute_job(
    root: &Path,
    caps: BackendCaps,
    handle: IoHandle,
    req: BackendRequest,
) -> IoResult<IoPayload> {
    match req {
        BackendRequest::ReadAll { path, .. } => {
            if !caps.contains(BackendCaps::READ) {
                return Err(IoError::UnsupportedOperation {
                    backend: IoBackendKind::NativeFs,
                    op: "read_all",
                });
            }
            let resolved = resolve_existing(root, &path)?;
            let bytes = fs::read(&resolved).map_err(map_io_error)?;
            Ok(IoPayload::Bytes(bytes))
        }
        BackendRequest::ReadRange {
            path,
            offset,
            len,
            dst,
            ..
        } => {
            if !caps.contains(BackendCaps::RANGE_READ) {
                return Err(IoError::UnsupportedOperation {
                    backend: IoBackendKind::NativeFs,
                    op: "read_range",
                });
            }
            let resolved = resolve_existing(root, &path)?;
            let mut file = File::open(&resolved).map_err(map_io_error)?;
            let file_size = file.metadata().map_err(map_io_error)?.len();
            let end = offset.checked_add(len as u64);
            match end {
                Some(end_u64) if end_u64 <= file_size => {
                    let mut buf = dst.unwrap_or_else(|| Vec::with_capacity(len));
                    buf.clear();
                    buf.resize(len, 0);
                    if len > 0 {
                        file.seek(SeekFrom::Start(offset)).map_err(map_io_error)?;
                        file.read_exact(&mut buf).map_err(map_io_error)?;
                    }
                    Ok(IoPayload::Bytes(buf))
                }
                _ => Err(IoError::OutOfRange {
                    offset,
                    len,
                    file_size,
                }),
            }
        }
        BackendRequest::WriteAtomic { path, data, .. } => {
            if !caps.contains(BackendCaps::WRITE) {
                return Err(IoError::UnsupportedOperation {
                    backend: IoBackendKind::NativeFs,
                    op: "write_atomic",
                });
            }
            if path.is_root() {
                return Err(IoError::InvalidPath {
                    path: String::new(),
                    reason: "cannot write to domain root",
                });
            }
            let target = resolve_for_write(root, &path)?;
            let parent = target.parent().ok_or_else(|| IoError::InvalidPath {
                path: path.to_string(),
                reason: "target path has no parent directory",
            })?;
            fs::create_dir_all(parent).map_err(map_io_error)?;

            // Re-verify parent after creation to prevent symlink escape.
            let canonical_parent = fs::canonicalize(parent).map_err(map_io_error)?;
            if !canonical_parent.starts_with(root) {
                return Err(IoError::PermissionDenied);
            }

            let file_name = path.file_name().ok_or_else(|| IoError::InvalidPath {
                path: path.to_string(),
                reason: "missing file name",
            })?;
            let tmp_name = format!(".{file_name}.{}.{}.tmp", std::process::id(), handle.raw());
            let tmp_path = canonical_parent.join(tmp_name);
            let final_path = canonical_parent.join(file_name);

            let write_result = (|| -> std::io::Result<()> {
                let mut tmp_file = File::create(&tmp_path)?;
                tmp_file.write_all(&data)?;
                tmp_file.sync_all()?;
                drop(tmp_file);
                fs::rename(&tmp_path, &final_path)?;
                Ok(())
            })();

            if let Err(err) = write_result {
                let _ = fs::remove_file(&tmp_path);
                return Err(map_io_error(err));
            }

            Ok(IoPayload::Written { bytes: data.len() })
        }
        BackendRequest::Remove { path, .. } => {
            if !caps.contains(BackendCaps::WRITE) {
                return Err(IoError::UnsupportedOperation {
                    backend: IoBackendKind::NativeFs,
                    op: "remove",
                });
            }
            if path.is_root() {
                return Err(IoError::InvalidPath {
                    path: String::new(),
                    reason: "cannot remove domain root",
                });
            }
            let resolved = resolve_existing(root, &path)?;
            fs::remove_file(&resolved).map_err(map_io_error)?;
            Ok(IoPayload::Removed)
        }
        BackendRequest::Stat { path, .. } => {
            let resolved = resolve_existing(root, &path)?;
            let meta = fs::metadata(&resolved).map_err(map_io_error)?;
            let modified_unix_secs = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs());
            Ok(IoPayload::Metadata(FileMetadata {
                size: if meta.is_dir() { 0 } else { meta.len() },
                modified_unix_secs,
                is_dir: meta.is_dir(),
            }))
        }
        BackendRequest::ListDir { path, .. } => {
            if !caps.contains(BackendCaps::LIST_DIR) {
                return Err(IoError::UnsupportedOperation {
                    backend: IoBackendKind::NativeFs,
                    op: "list_dir",
                });
            }
            let resolved = resolve_existing(root, &path)?;
            let mut entries = Vec::new();
            for entry in fs::read_dir(&resolved).map_err(map_io_error)? {
                let entry = entry.map_err(map_io_error)?;
                if let Some(name) = entry.file_name().to_str() {
                    entries.push(name.to_string());
                }
            }
            entries.sort();
            Ok(IoPayload::DirEntries(entries))
        }
    }
}

fn join_vfs_path(root: &Path, path: &VfsPath) -> PathBuf {
    let mut full = root.to_path_buf();
    for segment in path.segments() {
        full.push(segment);
    }
    full
}

fn resolve_existing(root: &Path, path: &VfsPath) -> IoResult<PathBuf> {
    let candidate = join_vfs_path(root, path);
    let canonical = fs::canonicalize(&candidate).map_err(map_io_error)?;
    if !canonical.starts_with(root) {
        return Err(IoError::PermissionDenied);
    }
    Ok(canonical)
}

fn resolve_for_write(root: &Path, path: &VfsPath) -> IoResult<PathBuf> {
    let candidate = join_vfs_path(root, path);
    // Verify the deepest existing ancestor stays within `root`.
    let mut ancestor = candidate.parent();
    while let Some(dir) = ancestor {
        if dir.exists() {
            let canonical = fs::canonicalize(dir).map_err(map_io_error)?;
            if !canonical.starts_with(root) {
                return Err(IoError::PermissionDenied);
            }
            break;
        }
        ancestor = dir.parent();
    }
    Ok(candidate)
}

fn map_io_error(err: std::io::Error) -> IoError {
    match err.kind() {
        ErrorKind::NotFound => IoError::NotFound,
        ErrorKind::PermissionDenied => IoError::PermissionDenied,
        ErrorKind::AlreadyExists => IoError::AlreadyExists,
        ErrorKind::StorageFull => IoError::OutOfSpace,
        _ => IoError::OsError {
            backend: IoBackendKind::NativeFs,
            code: err.raw_os_error(),
            message: err.to_string(),
        },
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    use super::*;
    use crate::event::IoEvents;
    use crate::path::StorageDomain;
    use crate::request::IoRequest;
    use crate::FileSystem;

    struct TestTempDir {
        path: PathBuf,
    }

    impl TestTempDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "replicant_io_test_{label}_{}_{}",
                std::process::id(),
                id
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("failed to create test temp dir");
            Self { path: dir }
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn wait_completions(fs: &FileSystem, expected: usize) -> Vec<IoCompletion> {
        let mut collected = Vec::with_capacity(expected);
        let mut batch = IoEvents::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while collected.len() < expected {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {expected} completions (got {})",
                collected.len()
            );
            fs.poll_completions(&mut batch);
            collected.append(&mut batch.completions);
            if collected.len() < expected {
                thread::sleep(Duration::from_millis(2));
            }
        }
        collected
    }

    #[test]
    fn native_fs_backend_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<NativeFsBackend>();
    }

    #[test]
    fn write_atomic_read_stat_list_and_remove_roundtrip() {
        let tmp = TestTempDir::new("roundtrip");
        let fs = FileSystem::new();
        let backend = Arc::new(NativeFsBackend::new_read_write(&tmp.path).unwrap());
        fs.mount(StorageDomain::SaveData, 0, backend);

        let slot = VfsPath::new("profiles/slot0.sav").unwrap();

        // 1. Atomic write (creates parent directory).
        let w1 = fs.submit(IoRequest::write_atomic(
            StorageDomain::SaveData,
            slot.clone(),
            b"save-version-1".to_vec(),
        ));
        let comps = wait_completions(&fs, 1);
        assert_eq!(
            comps[0],
            IoCompletion::ok(w1, IoPayload::Written { bytes: 14 })
        );

        // 2. Atomic overwrite replaces cleanly without leaving .tmp files.
        let w2 = fs.submit(IoRequest::write_atomic(
            StorageDomain::SaveData,
            slot.clone(),
            b"save-v2".to_vec(),
        ));
        let comps = wait_completions(&fs, 1);
        assert_eq!(
            comps[0],
            IoCompletion::ok(w2, IoPayload::Written { bytes: 7 })
        );

        // 3. ReadAll + Stat + ListDir.
        let r = fs.submit(IoRequest::read_all(StorageDomain::SaveData, slot.clone()));
        let st = fs.submit(IoRequest::stat(StorageDomain::SaveData, slot.clone()));
        let ls = fs.submit(IoRequest::list_dir(
            StorageDomain::SaveData,
            VfsPath::new("profiles").unwrap(),
        ));
        let mut comps = wait_completions(&fs, 3);
        comps.sort_by_key(|c| c.handle);

        assert_eq!(
            comps[0],
            IoCompletion::ok(r, IoPayload::Bytes(b"save-v2".to_vec()))
        );
        match &comps[1].result {
            Ok(IoPayload::Metadata(meta)) => {
                assert_eq!(comps[1].handle, st);
                assert_eq!(meta.size, 7);
                assert!(!meta.is_dir);
                assert!(meta.modified_unix_secs.is_some());
            }
            other => panic!("unexpected stat result: {other:?}"),
        }
        assert_eq!(
            comps[2],
            IoCompletion::ok(ls, IoPayload::DirEntries(vec!["slot0.sav".to_string()]))
        );

        // 4. Remove deletes the file.
        let rm = fs.submit(IoRequest::remove(StorageDomain::SaveData, slot.clone()));
        let comps = wait_completions(&fs, 1);
        assert_eq!(comps[0], IoCompletion::ok(rm, IoPayload::Removed));
        assert!(!fs.exists(StorageDomain::SaveData, &slot));
    }

    #[test]
    fn read_range_reuses_buffer_and_enforces_bounds() {
        let tmp = TestTempDir::new("range");
        fs::write(tmp.path.join("blob.bin"), b"abcdefghij").unwrap();

        let fs = FileSystem::new();
        let backend = Arc::new(NativeFsBackend::new_read_only(&tmp.path).unwrap());
        fs.mount(StorageDomain::Assets, 0, backend);

        let blob = VfsPath::new("blob.bin").unwrap();
        assert_eq!(
            fs.read_blocking(StorageDomain::Assets, &blob).unwrap(),
            b"abcdefghij"
        );

        let pooled = Vec::with_capacity(128);
        let h_ok = fs.submit(IoRequest::read_range_into(
            StorageDomain::Assets,
            blob.clone(),
            2,
            5,
            pooled,
        ));
        let h_oob = fs.submit(IoRequest::read_range(
            StorageDomain::Assets,
            blob,
            7,
            10,
        ));

        let mut comps = wait_completions(&fs, 2);
        comps.sort_by_key(|c| c.handle);

        match &comps[0].result {
            Ok(IoPayload::Bytes(buf)) => {
                assert_eq!(comps[0].handle, h_ok);
                assert_eq!(buf.as_slice(), b"cdefg");
                assert!(buf.capacity() >= 128);
            }
            other => panic!("unexpected range result: {other:?}"),
        }

        assert_eq!(
            comps[1],
            IoCompletion::err(
                h_oob,
                IoError::OutOfRange {
                    offset: 7,
                    len: 10,
                    file_size: 10,
                }
            )
        );
    }

    #[test]
    fn read_only_mount_rejects_writes_and_missing_root_fails() {
        let missing = std::env::temp_dir().join("replicant_io_nonexistent_dir_xyz_99999");
        let _ = fs::remove_dir_all(&missing);
        assert_eq!(
            NativeFsBackend::new_read_only(&missing).err(),
            Some(IoError::NotFound)
        );

        let tmp = TestTempDir::new("ro");
        let fs = FileSystem::new();
        let backend = Arc::new(NativeFsBackend::new_read_only(&tmp.path).unwrap());
        fs.mount(StorageDomain::SaveData, 0, backend);

        let w = fs.submit(IoRequest::write_atomic(
            StorageDomain::SaveData,
            VfsPath::new("blocked.sav").unwrap(),
            vec![1, 2, 3],
        ));
        let comps = wait_completions(&fs, 1);
        assert_eq!(
            comps[0],
            IoCompletion::err(w, IoError::ReadOnlyDomain(StorageDomain::SaveData))
        );
    }

    #[test]
    fn concurrent_submissions_and_clean_worker_shutdown() {
        let tmp = TestTempDir::new("concurrent");
        let fs = Arc::new(FileSystem::new());
        let backend = Arc::new(NativeFsBackend::new(&tmp.path, true, 4).unwrap());
        fs.mount(StorageDomain::Cache, 0, backend);

        let mut handles = Vec::new();
        for i in 0..24u32 {
            let path = VfsPath::new(format!("chunks/chunk_{i:02}.bin")).unwrap();
            let payload = vec![i as u8; 64];
            let h = fs.submit(IoRequest::write_atomic(StorageDomain::Cache, path, payload));
            handles.push(h);
        }

        let comps = wait_completions(&fs, handles.len());
        assert_eq!(comps.len(), 24);
        assert!(comps.iter().all(|c| c.is_ok()));

        // Verify all files readable concurrently.
        let mut read_handles = Vec::new();
        for i in 0..24u32 {
            let path = VfsPath::new(format!("chunks/chunk_{i:02}.bin")).unwrap();
            let h = fs.submit(IoRequest::read_all(StorageDomain::Cache, path));
            read_handles.push((h, i as u8));
        }

        let read_comps = wait_completions(&fs, read_handles.len());
        assert_eq!(read_comps.len(), 24);
        for (h, expected_byte) in read_handles {
            let comp = read_comps.iter().find(|c| c.handle == h).unwrap();
            assert_eq!(comp.result, Ok(IoPayload::Bytes(vec![expected_byte; 64])));
        }
    }
}
