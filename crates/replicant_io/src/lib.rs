//! Cross-Platform Virtual File System & Async I/O Abstraction for Replicant.
//!
//! Provides:
//! 1. **Storage Domains & Virtual Paths** (`StorageDomain`, `VfsPath`, `VfsUri`).
//! 2. **Async I/O Request & Completion Types** (`IoHandle`, `IoPriority`, `IoRequest`,
//!    `IoPayload`, `FileMetadata`, `IoCompletion`, `IoEvents`), all `Send + Sync + 'static`
//!    for zero-allocation integration with `cerberus::events::Events`.
//! 3. **Priority-Ordered Virtual File System** (`FileSystem`, `MountId`, `MountBackend`,
//!    `BackendCaps`) and deterministic [`MemoryBackend`] for CI and unit testing.

pub mod backends;
pub mod error;
pub mod event;
pub mod path;
pub mod paths_os;
pub mod request;

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

pub use backends::memory::{MemoryBackend, MemoryExecutionMode};
pub use backends::native_fs::NativeFsBackend;
pub use backends::pak::{
    PakBackend, PakCompression, PakEntry, PakToc, PakWriter, RPAK_FOOTER_LEN, RPAK_MAGIC,
    RPAK_VERSION, crc32,
};
pub use backends::{BackendCaps, BackendRequest, MountBackend};
pub use error::{IoError, IoResult};
pub use event::{FileChangeEvent, FileChangeEvents, FileChangeKind, IoCompletion, IoEvents};
pub use path::{StorageDomain, VfsPath, VfsUri};
pub use paths_os::DesktopStoragePaths;
pub use request::{FileMetadata, IoHandle, IoPayload, IoPriority, IoRequest};

/// Identifies the storage backend implementation behind a VFS mount.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IoBackendKind {
    Memory,
    NativeFs,
    Pak,
}

impl fmt::Display for IoBackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Memory => f.write_str("Memory"),
            Self::NativeFs => f.write_str("NativeFs"),
            Self::Pak => f.write_str("Pak"),
        }
    }
}

/// Opaque handle identifying a mounted backend in [`FileSystem`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MountId(u32);

impl MountId {
    pub const fn raw(self) -> u32 {
        self.0
    }
}

impl fmt::Display for MountId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MountId({})", self.0)
    }
}

struct MountEntry {
    id: MountId,
    priority: i32,
    mount_order: u64,
    backend: Arc<dyn MountBackend>,
}

/// Thread-safe (`Send + Sync`) Virtual File System & async I/O dispatcher.
///
/// Systems and worker threads may call [`FileSystem::submit`] concurrently while the
/// engine main loop drains completed work once per frame via [`FileSystem::poll_completions`].
pub struct FileSystem {
    next_handle: AtomicU64,
    next_mount_id: AtomicU32,
    next_mount_order: AtomicU64,
    mounts: RwLock<BTreeMap<StorageDomain, Vec<MountEntry>>>,
    in_flight: Mutex<HashMap<IoHandle, MountId>>,
    local_completions: Mutex<Vec<IoCompletion>>,
}

impl Default for FileSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl FileSystem {
    pub fn new() -> Self {
        Self {
            next_handle: AtomicU64::new(1),
            next_mount_id: AtomicU32::new(1),
            next_mount_order: AtomicU64::new(0),
            mounts: RwLock::new(BTreeMap::new()),
            in_flight: Mutex::new(HashMap::new()),
            local_completions: Mutex::new(Vec::new()),
        }
    }

    /// Creates a pre-mounted in-memory [`FileSystem`] with all four [`StorageDomain`]s
    /// ready for deterministic tests and headless servers.
    pub fn new_memory() -> Self {
        let fs = Self::new();
        fs.mount(StorageDomain::Assets, 0, Arc::new(MemoryBackend::new_read_only()));
        fs.mount(StorageDomain::SaveData, 0, Arc::new(MemoryBackend::new()));
        fs.mount(StorageDomain::Config, 0, Arc::new(MemoryBackend::new()));
        fs.mount(StorageDomain::Cache, 0, Arc::new(MemoryBackend::new()));
        fs
    }

    /// Creates a pre-mounted desktop [`FileSystem`] using [`NativeFsBackend`] for all
    /// four [`StorageDomain`]s (`Assets` read-only; `SaveData`, `Config`, `Cache` read-write).
    pub fn new_desktop(paths: &DesktopStoragePaths) -> IoResult<Self> {
        let fs = Self::new();
        fs.mount(
            StorageDomain::Assets,
            0,
            Arc::new(NativeFsBackend::new_read_only(&paths.assets)?),
        );
        fs.mount(
            StorageDomain::SaveData,
            0,
            Arc::new(NativeFsBackend::new_read_write(&paths.save_data)?),
        );
        fs.mount(
            StorageDomain::Config,
            0,
            Arc::new(NativeFsBackend::new_read_write(&paths.config)?),
        );
        fs.mount(
            StorageDomain::Cache,
            0,
            Arc::new(NativeFsBackend::new_read_write(&paths.cache)?),
        );
        Ok(fs)
    }

    /// Mounts a backend into `domain` at the given `priority`.
    ///
    /// Higher priorities shadow lower ones; ties are broken in favor of the most recently mounted backend.
    pub fn mount(
        &self,
        domain: StorageDomain,
        priority: i32,
        backend: Arc<dyn MountBackend>,
    ) -> MountId {
        let id = MountId(self.next_mount_id.fetch_add(1, Ordering::Relaxed));
        let mount_order = self.next_mount_order.fetch_add(1, Ordering::Relaxed);

        let mut mounts = self.mounts.write().expect("vfs mounts rwlock poisoned");
        let list = mounts.entry(domain).or_default();
        list.push(MountEntry {
            id,
            priority,
            mount_order,
            backend,
        });
        list.sort_by(|a, b| {
            b.priority
                .cmp(&a.priority)
                .then_with(|| b.mount_order.cmp(&a.mount_order))
        });

        id
    }

    /// Removes a previously mounted backend, draining any already-finished completions
    /// so callers do not lose them on the next [`FileSystem::poll_completions`].
    pub fn unmount(&self, id: MountId) -> bool {
        let removed_backend = {
            let mut mounts = self.mounts.write().expect("vfs mounts rwlock poisoned");
            let mut found = None;
            for list in mounts.values_mut() {
                if let Some(pos) = list.iter().position(|m| m.id == id) {
                    found = Some(list.remove(pos).backend);
                    break;
                }
            }
            found
        };

        if let Some(backend) = removed_backend {
            let mut local = self
                .local_completions
                .lock()
                .expect("vfs local_completions mutex poisoned");
            backend.poll_completions(&mut local);
            true
        } else {
            false
        }
    }

    pub fn mount_count(&self, domain: StorageDomain) -> usize {
        let mounts = self.mounts.read().expect("vfs mounts rwlock poisoned");
        mounts.get(&domain).map_or(0, Vec::len)
    }

    /// Fast synchronous existence check across all readable mounts in `domain`.
    pub fn exists(&self, domain: StorageDomain, path: &VfsPath) -> bool {
        let mounts = self.mounts.read().expect("vfs mounts rwlock poisoned");
        let Some(list) = mounts.get(&domain) else {
            return false;
        };
        list.iter()
            .any(|m| m.backend.capabilities().contains(BackendCaps::READ) && m.backend.contains(path))
    }

    /// Submits an async I/O request and immediately returns its [`IoHandle`].
    ///
    /// VFS policy errors (such as writing to [`StorageDomain::Assets`] or missing mounts)
    /// are delivered uniformly as an `Err` [`IoCompletion`] on the next [`FileSystem::poll_completions`].
    pub fn submit(&self, req: IoRequest) -> IoHandle {
        let handle = IoHandle::new(self.next_handle.fetch_add(1, Ordering::Relaxed));
        let is_write = req.is_write();
        let (domain, backend_req) = BackendRequest::from_io_request(req);

        if is_write && domain.is_read_only() {
            self.push_local(IoCompletion::err(handle, IoError::ReadOnlyDomain(domain)));
            return handle;
        }

        let target = self.resolve_mount(domain, &backend_req);
        match target {
            Ok((mount_id, backend)) => {
                {
                    let mut in_flight = self
                        .in_flight
                        .lock()
                        .expect("vfs in_flight mutex poisoned");
                    in_flight.insert(handle, mount_id);
                }
                if let Err(err) = backend.submit(handle, backend_req) {
                    let mut in_flight = self
                        .in_flight
                        .lock()
                        .expect("vfs in_flight mutex poisoned");
                    in_flight.remove(&handle);
                    self.push_local(IoCompletion::err(handle, err));
                }
            }
            Err(err) => {
                self.push_local(IoCompletion::err(handle, err));
            }
        }

        handle
    }

    /// Requests best-effort cancellation of an in-flight handle.
    pub fn cancel(&self, handle: IoHandle) {
        let mount_id = {
            let in_flight = self
                .in_flight
                .lock()
                .expect("vfs in_flight mutex poisoned");
            in_flight.get(&handle).copied()
        };

        let Some(mount_id) = mount_id else {
            return;
        };

        let backend = {
            let mounts = self.mounts.read().expect("vfs mounts rwlock poisoned");
            mounts
                .values()
                .flat_map(|list| list.iter())
                .find(|m| m.id == mount_id)
                .map(|m| Arc::clone(&m.backend))
        };

        if let Some(backend) = backend {
            backend.cancel(handle);
        }
    }

    /// Drains all finished completions from VFS policy checks and mounted backends into `out`.
    ///
    /// Clears `out` at the start of the call while preserving `Vec` capacity for zero-allocation
    /// frame-loop integration with `cerberus::events::Events<IoCompletion>::drain_from`.
    pub fn poll_completions(&self, out: &mut IoEvents) -> usize {
        out.clear();

        {
            let mut local = self
                .local_completions
                .lock()
                .expect("vfs local_completions mutex poisoned");
            out.completions.append(&mut local);
        }

        let backends: Vec<Arc<dyn MountBackend>> = {
            let mounts = self.mounts.read().expect("vfs mounts rwlock poisoned");
            mounts
                .values()
                .flat_map(|list| list.iter().map(|m| Arc::clone(&m.backend)))
                .collect()
        };

        for backend in backends {
            backend.poll_completions(&mut out.completions);
        }

        if !out.completions.is_empty() {
            let mut in_flight = self
                .in_flight
                .lock()
                .expect("vfs in_flight mutex poisoned");
            for completion in &out.completions {
                in_flight.remove(&completion.handle);
            }
        }

        out.len()
    }

    /// Drains all pending file change notifications from mounted backends into `out`.
    ///
    /// Clears `out` at the start while preserving `Vec` capacity for zero-allocation
    /// frame-loop integration with `cerberus::events::Events<FileChangeEvent>`.
    pub fn poll_file_changes(&self, out: &mut FileChangeEvents) -> usize {
        out.clear();

        let mount_list: Vec<(StorageDomain, Arc<dyn MountBackend>)> = {
            let mounts = self.mounts.read().expect("vfs mounts rwlock poisoned");
            mounts
                .iter()
                .flat_map(|(&domain, list)| {
                    list.iter().map(move |m| (domain, Arc::clone(&m.backend)))
                })
                .collect()
        };

        for (domain, backend) in mount_list {
            backend.poll_file_changes(domain, &mut out.changes);
        }

        out.len()
    }

    /// Optional synchronous read helper for boot config and desktop CLI tools.
    pub fn read_blocking(&self, domain: StorageDomain, path: &VfsPath) -> IoResult<Vec<u8>> {
        let backend = {
            let mounts = self.mounts.read().expect("vfs mounts rwlock poisoned");
            let list = mounts
                .get(&domain)
                .filter(|l| !l.is_empty())
                .ok_or(IoError::NoMountForDomain(domain))?;

            list.iter()
                .find(|m| {
                    m.backend.capabilities().contains(BackendCaps::READ)
                        && m.backend.contains(path)
                })
                .map(|m| Arc::clone(&m.backend))
                .ok_or(IoError::NotFound)?
        };

        backend.read_blocking(path)
    }

    fn resolve_mount(
        &self,
        domain: StorageDomain,
        req: &BackendRequest,
    ) -> IoResult<(MountId, Arc<dyn MountBackend>)> {
        let mounts = self.mounts.read().expect("vfs mounts rwlock poisoned");
        let list = mounts
            .get(&domain)
            .filter(|l| !l.is_empty())
            .ok_or(IoError::NoMountForDomain(domain))?;

        let selected = match req {
            BackendRequest::ReadAll { path, .. } | BackendRequest::ReadRange { path, .. } => list
                .iter()
                .find(|m| {
                    m.backend.capabilities().contains(BackendCaps::READ)
                        && m.backend.contains(path)
                })
                .ok_or(IoError::NotFound)?,
            BackendRequest::Stat { path, .. } => {
                if path.is_root() {
                    list.iter()
                        .find(|m| m.backend.capabilities().contains(BackendCaps::READ))
                        .ok_or(IoError::NotFound)?
                } else {
                    list.iter()
                        .find(|m| {
                            m.backend.capabilities().contains(BackendCaps::READ)
                                && m.backend.contains(path)
                        })
                        .ok_or(IoError::NotFound)?
                }
            }
            BackendRequest::ListDir { path, .. } => {
                if path.is_root() {
                    list.iter()
                        .find(|m| m.backend.capabilities().contains(BackendCaps::LIST_DIR))
                        .ok_or(IoError::NotFound)?
                } else {
                    list.iter()
                        .find(|m| {
                            m.backend.capabilities().contains(BackendCaps::LIST_DIR)
                                && m.backend.contains(path)
                        })
                        .ok_or(IoError::NotFound)?
                }
            }
            BackendRequest::WriteAtomic { .. } | BackendRequest::Remove { .. } => list
                .iter()
                .find(|m| m.backend.capabilities().contains(BackendCaps::WRITE))
                .ok_or(IoError::ReadOnlyDomain(domain))?,
        };

        Ok((selected.id, Arc::clone(&selected.backend)))
    }

    fn push_local(&self, completion: IoCompletion) {
        let mut local = self
            .local_completions
            .lock()
            .expect("vfs local_completions mutex poisoned");
        local.push(completion);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn filesystem_and_memory_backend_are_send_sync() {
        assert_send_sync::<FileSystem>();
        assert_send_sync::<MemoryBackend>();
    }

    #[test]
    fn mount_priority_shadows_and_unmount_falls_back() {
        let fs = FileSystem::new();
        let base = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("textures/hero.ktx2", b"base-hero".to_vec())
                .unwrap()
                .with_file("textures/sky.ktx2", b"base-sky".to_vec())
                .unwrap(),
        );
        let patch = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("textures/hero.ktx2", b"patch-hero".to_vec())
                .unwrap(),
        );

        fs.mount(StorageDomain::Assets, 0, base);
        let patch_id = fs.mount(StorageDomain::Assets, 50, patch);
        assert_eq!(fs.mount_count(StorageDomain::Assets), 2);

        let hero = VfsPath::new("textures/hero.ktx2").unwrap();
        let sky = VfsPath::new("textures/sky.ktx2").unwrap();

        // Patch shadows base for hero; sky falls back to base.
        assert_eq!(
            fs.read_blocking(StorageDomain::Assets, &hero).unwrap(),
            b"patch-hero"
        );
        assert_eq!(
            fs.read_blocking(StorageDomain::Assets, &sky).unwrap(),
            b"base-sky"
        );

        // Unmounting patch restores base.
        assert!(fs.unmount(patch_id));
        assert!(!fs.unmount(patch_id));
        assert_eq!(
            fs.read_blocking(StorageDomain::Assets, &hero).unwrap(),
            b"base-hero"
        );
    }

    #[test]
    fn assets_domain_rejects_writes_and_missing_domain_reports_error() {
        let fs = FileSystem::new();
        let mem = Arc::new(MemoryBackend::new());
        fs.mount(StorageDomain::Assets, 0, mem);

        let write_handle = fs.submit(IoRequest::write_atomic(
            StorageDomain::Assets,
            VfsPath::new("hack.bin").unwrap(),
            vec![1, 2, 3],
        ));
        let missing_domain_handle = fs.submit(IoRequest::read_all(
            StorageDomain::Cache,
            VfsPath::new("pso.bin").unwrap(),
        ));

        let mut events = IoEvents::new();
        assert_eq!(fs.poll_completions(&mut events), 2);
        assert_eq!(
            events.completions[0],
            IoCompletion::err(write_handle, IoError::ReadOnlyDomain(StorageDomain::Assets))
        );
        assert_eq!(
            events.completions[1],
            IoCompletion::err(
                missing_domain_handle,
                IoError::NoMountForDomain(StorageDomain::Cache)
            )
        );
    }

    #[test]
    fn manual_step_respects_priority_and_cancellation() {
        let fs = FileSystem::new();
        let mem = Arc::new(
            MemoryBackend::new_manual_step(BackendCaps::READ_ONLY)
                .with_file("a.bin", b"bg".to_vec())
                .unwrap()
                .with_file("b.bin", b"crit".to_vec())
                .unwrap()
                .with_file("c.bin", b"cancel-me".to_vec())
                .unwrap(),
        );
        fs.mount(StorageDomain::Assets, 0, mem.clone());

        let bg = fs.submit(
            IoRequest::read_all(StorageDomain::Assets, VfsPath::new("a.bin").unwrap())
                .with_priority(IoPriority::Background),
        );
        let crit = fs.submit(
            IoRequest::read_all(StorageDomain::Assets, VfsPath::new("b.bin").unwrap())
                .with_priority(IoPriority::Critical),
        );
        let cancelled = fs.submit(
            IoRequest::read_all(StorageDomain::Assets, VfsPath::new("c.bin").unwrap())
                .with_priority(IoPriority::Streaming),
        );

        fs.cancel(cancelled);
        assert_eq!(mem.pending_count(), 3);

        let mut events = IoEvents::new();
        assert_eq!(fs.poll_completions(&mut events), 0);

        // Step 1: Critical executes first.
        assert_eq!(mem.step(1), 1);
        assert_eq!(fs.poll_completions(&mut events), 1);
        assert_eq!(
            events.completions[0],
            IoCompletion::ok(crit, IoPayload::Bytes(b"crit".to_vec()))
        );

        // Step remaining: Streaming (cancelled) then Background.
        assert_eq!(mem.step_all(), 2);
        assert_eq!(fs.poll_completions(&mut events), 2);
        assert_eq!(
            events.completions[0],
            IoCompletion::err(cancelled, IoError::Cancelled)
        );
        assert_eq!(
            events.completions[1],
            IoCompletion::ok(bg, IoPayload::Bytes(b"bg".to_vec()))
        );
    }

    #[test]
    fn read_range_reuses_buffer_and_checks_bounds() {
        let fs = FileSystem::new();
        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("data.bin", b"0123456789".to_vec())
                .unwrap(),
        );
        fs.mount(StorageDomain::Assets, 0, mem);

        let pooled = Vec::with_capacity(64);
        let h_ok = fs.submit(IoRequest::read_range_into(
            StorageDomain::Assets,
            VfsPath::new("data.bin").unwrap(),
            3,
            4,
            pooled,
        ));
        let h_oob = fs.submit(IoRequest::read_range(
            StorageDomain::Assets,
            VfsPath::new("data.bin").unwrap(),
            8,
            5,
        ));

        let mut events = IoEvents::new();
        assert_eq!(fs.poll_completions(&mut events), 2);

        match &events.completions[0].result {
            Ok(IoPayload::Bytes(buf)) => {
                assert_eq!(events.completions[0].handle, h_ok);
                assert_eq!(buf.as_slice(), b"3456");
                assert!(buf.capacity() >= 64);
            }
            other => panic!("unexpected result: {other:?}"),
        }

        assert_eq!(
            events.completions[1],
            IoCompletion::err(
                h_oob,
                IoError::OutOfRange {
                    offset: 8,
                    len: 5,
                    file_size: 10,
                }
            )
        );
    }

    #[test]
    fn save_domain_write_stat_list_remove_and_fault_injection() {
        let fs = FileSystem::new();
        let mem = Arc::new(MemoryBackend::new());
        fs.mount(StorageDomain::SaveData, 0, mem.clone());

        let slot = VfsPath::new("profiles/slot0.sav").unwrap();
        let w = fs.submit(IoRequest::write_atomic(
            StorageDomain::SaveData,
            slot.clone(),
            b"save-v1".to_vec(),
        ));
        let st = fs.submit(IoRequest::stat(StorageDomain::SaveData, slot.clone()));
        let ls = fs.submit(IoRequest::list_dir(
            StorageDomain::SaveData,
            VfsPath::root(),
        ));

        let mut events = IoEvents::new();
        assert_eq!(fs.poll_completions(&mut events), 3);
        assert_eq!(
            events.completions[0],
            IoCompletion::ok(w, IoPayload::Written { bytes: 7 })
        );
        assert_eq!(
            events.completions[1],
            IoCompletion::ok(
                st,
                IoPayload::Metadata(FileMetadata {
                    size: 7,
                    modified_unix_secs: None,
                    is_dir: false,
                })
            )
        );
        assert_eq!(
            events.completions[2],
            IoCompletion::ok(ls, IoPayload::DirEntries(vec!["profiles".to_string()]))
        );

        // Inject OutOfSpace on next write.
        mem.inject_next_error(IoError::OutOfSpace);
        let failed_w = fs.submit(IoRequest::write_atomic(
            StorageDomain::SaveData,
            slot.clone(),
            b"save-v2".to_vec(),
        ));
        assert_eq!(fs.poll_completions(&mut events), 1);
        assert_eq!(
            events.completions[0],
            IoCompletion::err(failed_w, IoError::OutOfSpace)
        );

        // Remove succeeds and file disappears.
        let rm = fs.submit(IoRequest::remove(StorageDomain::SaveData, slot.clone()));
        assert_eq!(fs.poll_completions(&mut events), 1);
        assert_eq!(
            events.completions[0],
            IoCompletion::ok(rm, IoPayload::Removed)
        );
        assert!(!fs.exists(StorageDomain::SaveData, &slot));
    }
}
