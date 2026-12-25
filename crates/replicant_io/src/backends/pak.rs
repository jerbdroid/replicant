//! Read-only `.rpak` archive format and [`PakBackend`] VFS mount.
//!
//! Supports both standalone sidecar archives (`data.rpak`) and self-contained single-binary
//! executables where the `.rpak` payload + TOC + 32-byte EOF footer are appended directly to
//! the end of the native executable.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::IoBackendKind;
use crate::backends::{BackendCaps, BackendRequest, MountBackend};
use crate::error::{IoError, IoResult};
use crate::event::IoCompletion;
use crate::path::VfsPath;
use crate::request::{FileMetadata, IoHandle, IoPayload, IoPriority};

/// 8-byte magic identifier at the start of the 32-byte `.rpak` EOF footer.
pub const RPAK_MAGIC: [u8; 8] = *b"RPAK0001";

/// Current `.rpak` TOC schema version.
pub const RPAK_VERSION: u32 = 1;

/// Fixed byte length of the `.rpak` EOF footer (`magic[8] + pak_offset[8] + toc_offset[8] + toc_len[8]`).
pub const RPAK_FOOTER_LEN: usize = 32;

const DEFAULT_WORKER_THREADS: usize = 2;

/// Compression codec applied to a single `.rpak` entry payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PakCompression {
    None = 0,
    Zstd = 1,
}

impl PakCompression {
    fn from_u8(val: u8) -> IoResult<Self> {
        match val {
            0 => Ok(Self::None),
            1 => Ok(Self::Zstd),
            other => Err(pak_error(format!(
                "unsupported .rpak compression codec id: {other}"
            ))),
        }
    }
}

/// Metadata for a single file stored in a `.rpak` archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PakEntry {
    /// Normalized VFS path (e.g. `"scenes/main.rscene.ron"`).
    pub path: String,
    /// Byte offset relative to `pak_offset`.
    pub offset: u64,
    /// Byte length of the stored payload in the archive.
    pub compressed_len: u64,
    /// Byte length of the uncompressed file contents.
    pub uncompressed_len: u64,
    /// Compression codec applied to the stored payload.
    pub compression: PakCompression,
    /// IEEE 802.3 CRC32 checksum of the uncompressed bytes.
    pub crc32: u32,
}

/// Table of Contents stored at the end of a `.rpak` archive immediately before the footer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PakToc {
    pub version: u32,
    pub entries: Vec<PakEntry>,
}

impl PakToc {
    /// Encodes this TOC into a deterministic little-endian binary representation.
    pub fn encode(&self) -> IoResult<Vec<u8>> {
        let count = u32::try_from(self.entries.len())
            .map_err(|_| pak_error("too many entries in .rpak TOC"))?;
        let mut out = Vec::with_capacity(8 + self.entries.len() * 48);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        for entry in &self.entries {
            let path_bytes = entry.path.as_bytes();
            let path_len = u16::try_from(path_bytes.len())
                .map_err(|_| pak_error(format!("entry path too long: '{}'", entry.path)))?;
            out.extend_from_slice(&path_len.to_le_bytes());
            out.extend_from_slice(path_bytes);
            out.extend_from_slice(&entry.offset.to_le_bytes());
            out.extend_from_slice(&entry.compressed_len.to_le_bytes());
            out.extend_from_slice(&entry.uncompressed_len.to_le_bytes());
            out.push(entry.compression as u8);
            out.extend_from_slice(&entry.crc32.to_le_bytes());
        }
        Ok(out)
    }

    /// Decodes a binary TOC produced by [`PakToc::encode`].
    pub fn decode(bytes: &[u8]) -> IoResult<Self> {
        let mut cursor = 0usize;
        let version = read_u32(bytes, &mut cursor)?;
        if version != RPAK_VERSION {
            return Err(pak_error(format!(
                "unsupported .rpak TOC version {version} (expected {RPAK_VERSION})"
            )));
        }
        let count = read_u32(bytes, &mut cursor)? as usize;
        let mut entries = Vec::with_capacity(count.min(65_536));
        for _ in 0..count {
            let path_len = read_u16(bytes, &mut cursor)? as usize;
            let path_slice = read_slice(bytes, &mut cursor, path_len)?;
            let path = std::str::from_utf8(path_slice)
                .map_err(|e| pak_error(format!("invalid UTF-8 path in .rpak TOC: {e}")))?
                .to_owned();
            let offset = read_u64(bytes, &mut cursor)?;
            let compressed_len = read_u64(bytes, &mut cursor)?;
            let uncompressed_len = read_u64(bytes, &mut cursor)?;
            let comp_byte = read_u8(bytes, &mut cursor)?;
            let compression = PakCompression::from_u8(comp_byte)?;
            let crc32 = read_u32(bytes, &mut cursor)?;
            entries.push(PakEntry {
                path,
                offset,
                compressed_len,
                uncompressed_len,
                compression,
                crc32,
            });
        }
        if cursor != bytes.len() {
            return Err(pak_error(format!(
                "trailing {} unexpected bytes in .rpak TOC",
                bytes.len() - cursor
            )));
        }
        Ok(Self { version, entries })
    }
}

/// Decoded 32-byte `.rpak` EOF footer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PakFooter {
    pak_offset: u64,
    toc_offset: u64,
    toc_len: u64,
}

impl PakFooter {
    fn encode(self) -> [u8; RPAK_FOOTER_LEN] {
        let mut buf = [0u8; RPAK_FOOTER_LEN];
        buf[0..8].copy_from_slice(&RPAK_MAGIC);
        buf[8..16].copy_from_slice(&self.pak_offset.to_le_bytes());
        buf[16..24].copy_from_slice(&self.toc_offset.to_le_bytes());
        buf[24..32].copy_from_slice(&self.toc_len.to_le_bytes());
        buf
    }

    fn decode(buf: &[u8; RPAK_FOOTER_LEN], file_len: u64) -> IoResult<Self> {
        if buf[0..8] != RPAK_MAGIC {
            return Err(pak_error("missing RPAK0001 magic footer"));
        }
        let pak_offset = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        let toc_offset = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let toc_len = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let footer_start = file_len
            .checked_sub(RPAK_FOOTER_LEN as u64)
            .ok_or_else(|| pak_error("file smaller than .rpak footer"))?;

        let toc_end = toc_offset
            .checked_add(toc_len)
            .ok_or_else(|| pak_error(".rpak TOC offset overflow"))?;
        if pak_offset > toc_offset || toc_end != footer_start {
            return Err(pak_error(format!(
                "invalid .rpak footer offsets (pak_offset={pak_offset}, toc_offset={toc_offset}, toc_len={toc_len}, file_len={file_len})"
            )));
        }
        Ok(Self {
            pak_offset,
            toc_offset,
            toc_len,
        })
    }
}

/// Computes the standard IEEE 802.3 CRC32 checksum of `bytes`.
#[must_use]
pub fn crc32(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0u32; 256];
        let mut i = 0u32;
        while i < 256 {
            let mut crc = i;
            let mut bit = 0;
            while bit < 8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
                bit += 1;
            }
            table[i as usize] = crc;
            i += 1;
        }
        table
    };

    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = (crc >> 8) ^ TABLE[idx];
    }
    !crc
}

// ---------------------------------------------------------------------------
// PakWriter — deterministic .rpak builder (standalone or appended-tail)
// ---------------------------------------------------------------------------

struct StagedEntry {
    data: Vec<u8>,
    uncompressed_len: u64,
    compression: PakCompression,
    crc32: u32,
}

/// Deterministic `.rpak` archive writer supporting both standalone sidecar files and
/// appended-tail single-binary executables.
#[derive(Default)]
pub struct PakWriter {
    entries: BTreeMap<String, StagedEntry>,
}

impl PakWriter {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Stages an uncompressed file entry at `path` (replaces any prior entry at `path`).
    pub fn add_entry(&mut self, path: VfsPath, data: Vec<u8>) -> &mut Self {
        let uncompressed_len = data.len() as u64;
        let checksum = crc32(&data);
        self.entries.insert(
            path.as_str().to_owned(),
            StagedEntry {
                data,
                uncompressed_len,
                compression: PakCompression::None,
                crc32: checksum,
            },
        );
        self
    }

    /// Stages a pre-compressed entry at `path` with explicit uncompressed length and CRC32.
    pub fn add_compressed_entry(
        &mut self,
        path: VfsPath,
        compressed_data: Vec<u8>,
        uncompressed_len: u64,
        uncompressed_crc32: u32,
        compression: PakCompression,
    ) -> &mut Self {
        self.entries.insert(
            path.as_str().to_owned(),
            StagedEntry {
                data: compressed_data,
                uncompressed_len,
                compression,
                crc32: uncompressed_crc32,
            },
        );
        self
    }

    #[inline]
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Writes the `.rpak` archive payload, TOC, and 32-byte footer to `writer` assuming
    /// the archive begins at byte offset `base_offset` within the destination file.
    ///
    /// Returns total bytes written (payload + TOC + footer).
    pub fn write_to<W: Write>(&self, writer: &mut W, base_offset: u64) -> IoResult<u64> {
        let mut toc_entries = Vec::with_capacity(self.entries.len());
        let mut payload_cursor: u64 = 0;

        for (path, staged) in &self.entries {
            writer.write_all(&staged.data).map_err(map_io_error)?;
            let compressed_len = staged.data.len() as u64;
            toc_entries.push(PakEntry {
                path: path.clone(),
                offset: payload_cursor,
                compressed_len,
                uncompressed_len: staged.uncompressed_len,
                compression: staged.compression,
                crc32: staged.crc32,
            });
            payload_cursor = payload_cursor
                .checked_add(compressed_len)
                .ok_or_else(|| pak_error(".rpak payload size overflow"))?;
        }

        let toc = PakToc {
            version: RPAK_VERSION,
            entries: toc_entries,
        };
        let toc_bytes = toc.encode()?;
        let toc_offset = base_offset
            .checked_add(payload_cursor)
            .ok_or_else(|| pak_error(".rpak TOC offset overflow"))?;
        let toc_len = toc_bytes.len() as u64;

        writer.write_all(&toc_bytes).map_err(map_io_error)?;
        let footer = PakFooter {
            pak_offset: base_offset,
            toc_offset,
            toc_len,
        };
        writer.write_all(&footer.encode()).map_err(map_io_error)?;
        writer.flush().map_err(map_io_error)?;

        payload_cursor
            .checked_add(toc_len)
            .and_then(|n| n.checked_add(RPAK_FOOTER_LEN as u64))
            .ok_or_else(|| pak_error(".rpak total size overflow"))
    }

    /// Writes a standalone `.rpak` file (`pak_offset = 0`).
    pub fn write_to_file(&self, path: &Path) -> IoResult<u64> {
        let mut file = File::create(path).map_err(map_io_error)?;
        let written = self.write_to(&mut file, 0)?;
        file.sync_all().map_err(map_io_error)?;
        Ok(written)
    }

    /// Appends this `.rpak` archive to the end of an existing executable file (`SingleBinary` mode).
    ///
    /// Returns the total `.rpak` bytes appended (payload + TOC + footer).
    pub fn append_to_file(&self, exe_path: &Path) -> IoResult<u64> {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(exe_path)
            .map_err(map_io_error)?;
        let base_offset = file.seek(SeekFrom::End(0)).map_err(map_io_error)?;
        let written = self.write_to(&mut file, base_offset)?;
        file.sync_all().map_err(map_io_error)?;
        Ok(written)
    }
}

// ---------------------------------------------------------------------------
// PakBackend — MountBackend backed by a .rpak file or appended-tail executable
// ---------------------------------------------------------------------------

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

struct PakShared {
    source_path: PathBuf,
    pak_offset: u64,
    pak_size: u64,
    entries: HashMap<VfsPath, PakEntry>,
    /// Maps normalized directory path (`""` for root, `"scenes"`, `"textures/ui"`) to sorted
    /// direct child names (both files and subdirectories).
    dirs: HashMap<String, Vec<String>>,
    blocking_file: Mutex<File>,
    queue: Mutex<QueueState>,
    condvar: Condvar,
    completions: Mutex<Vec<IoCompletion>>,
}

/// Read-only [`MountBackend`] serving assets from a `.rpak` archive file or an appended-tail
/// standalone executable.
pub struct PakBackend {
    shared: Arc<PakShared>,
    workers: Vec<JoinHandle<()>>,
}

impl PakBackend {
    /// Opens a standalone `.rpak` archive or an executable with an appended `.rpak` payload.
    pub fn from_file(path: impl Into<PathBuf>) -> IoResult<Self> {
        Self::from_file_with_threads(path, DEFAULT_WORKER_THREADS)
    }

    /// Opens the currently running executable and mounts its appended `.rpak` payload.
    pub fn from_current_exe() -> IoResult<Self> {
        let exe = std::env::current_exe().map_err(map_io_error)?;
        Self::from_file(exe)
    }

    /// Fast 32-byte tail check returning `true` if `path` ends with a valid `.rpak` footer.
    pub fn has_embedded_pak(path: &Path) -> IoResult<bool> {
        let mut file = File::open(path).map_err(map_io_error)?;
        let file_len = file.metadata().map_err(map_io_error)?.len();
        if file_len < RPAK_FOOTER_LEN as u64 {
            return Ok(false);
        }
        file.seek(SeekFrom::End(-(RPAK_FOOTER_LEN as i64)))
            .map_err(map_io_error)?;
        let mut footer_buf = [0u8; RPAK_FOOTER_LEN];
        file.read_exact(&mut footer_buf).map_err(map_io_error)?;
        Ok(PakFooter::decode(&footer_buf, file_len).is_ok())
    }

    /// Opens a `.rpak` archive with an explicit background I/O worker count.
    pub fn from_file_with_threads(
        path: impl Into<PathBuf>,
        worker_threads: usize,
    ) -> IoResult<Self> {
        let source_path = path.into();
        let mut file = File::open(&source_path).map_err(map_io_error)?;
        let file_len = file.metadata().map_err(map_io_error)?.len();
        if file_len < RPAK_FOOTER_LEN as u64 {
            return Err(pak_error(format!(
                "'{}' is too small to contain a .rpak footer",
                source_path.display()
            )));
        }

        file.seek(SeekFrom::End(-(RPAK_FOOTER_LEN as i64)))
            .map_err(map_io_error)?;
        let mut footer_buf = [0u8; RPAK_FOOTER_LEN];
        file.read_exact(&mut footer_buf).map_err(map_io_error)?;
        let footer = PakFooter::decode(&footer_buf, file_len)?;

        file.seek(SeekFrom::Start(footer.toc_offset))
            .map_err(map_io_error)?;
        let toc_len_usize = usize::try_from(footer.toc_len)
            .map_err(|_| pak_error(".rpak TOC length exceeds addressable memory"))?;
        let mut toc_buf = vec![0u8; toc_len_usize];
        file.read_exact(&mut toc_buf).map_err(map_io_error)?;
        let toc = PakToc::decode(&toc_buf)?;

        let payload_len = footer.toc_offset - footer.pak_offset;
        let mut entries = HashMap::with_capacity(toc.entries.len());
        let mut dir_sets: HashMap<String, BTreeSet<String>> = HashMap::new();
        dir_sets.entry(String::new()).or_default();

        for entry in toc.entries {
            let entry_end = entry
                .offset
                .checked_add(entry.compressed_len)
                .ok_or_else(|| pak_error(format!("entry '{}' offset overflow", entry.path)))?;
            if entry_end > payload_len {
                return Err(pak_error(format!(
                    "entry '{}' range [{}..{}] exceeds .rpak payload ({} bytes)",
                    entry.path, entry.offset, entry_end, payload_len
                )));
            }
            let vfs_path = VfsPath::new(&entry.path)?;
            index_path_directories(vfs_path.as_str(), &mut dir_sets);
            entries.insert(vfs_path, entry);
        }

        let dirs = dir_sets
            .into_iter()
            .map(|(dir, children)| (dir, children.into_iter().collect()))
            .collect();

        let pak_size = file_len - footer.pak_offset;
        let shared = Arc::new(PakShared {
            source_path: source_path.clone(),
            pak_offset: footer.pak_offset,
            pak_size,
            entries,
            dirs,
            blocking_file: Mutex::new(file),
            queue: Mutex::new(QueueState {
                pending: BinaryHeap::new(),
                cancelled: HashSet::new(),
                next_seq: 0,
                shutdown: false,
            }),
            condvar: Condvar::new(),
            completions: Mutex::new(Vec::new()),
        });

        let thread_count = worker_threads.max(1);
        let mut workers = Vec::with_capacity(thread_count);
        for idx in 0..thread_count {
            let worker_file = File::open(&source_path).map_err(map_io_error)?;
            let shared_clone = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("replicant-pak-{idx}"))
                .spawn(move || worker_loop(&shared_clone, worker_file))
                .map_err(map_io_error)?;
            workers.push(handle);
        }

        Ok(Self { shared, workers })
    }

    #[inline]
    #[must_use]
    pub fn source_path(&self) -> &Path {
        &self.shared.source_path
    }

    #[inline]
    #[must_use]
    pub fn pak_offset(&self) -> u64 {
        self.shared.pak_offset
    }

    #[inline]
    #[must_use]
    pub fn pak_size(&self) -> u64 {
        self.shared.pak_size
    }

    #[inline]
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.shared.entries.len()
    }

    pub fn entries(&self) -> impl Iterator<Item = &PakEntry> {
        self.shared.entries.values()
    }
}

impl Drop for PakBackend {
    fn drop(&mut self) {
        {
            let mut queue = self
                .shared
                .queue
                .lock()
                .expect("pak queue mutex poisoned");
            queue.shutdown = true;
            self.shared.condvar.notify_all();
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

impl MountBackend for PakBackend {
    fn kind(&self) -> IoBackendKind {
        IoBackendKind::Pak
    }

    fn capabilities(&self) -> BackendCaps {
        BackendCaps::READ_ONLY
    }

    fn contains(&self, path: &VfsPath) -> bool {
        if path.is_root() {
            return true;
        }
        self.shared.entries.contains_key(path)
            || self.shared.dirs.contains_key(path.as_str())
    }

    fn submit(&self, handle: IoHandle, req: BackendRequest) -> IoResult<()> {
        let mut queue = self
            .shared
            .queue
            .lock()
            .expect("pak queue mutex poisoned");
        let seq = queue.next_seq;
        queue.next_seq = queue.next_seq.wrapping_add(1);
        queue.pending.push(QueuedJob {
            priority: req.priority(),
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
            .expect("pak queue mutex poisoned");
        queue.cancelled.insert(handle);
    }

    fn poll_completions(&self, out: &mut Vec<IoCompletion>) {
        let mut completions = self
            .shared
            .completions
            .lock()
            .expect("pak completions mutex poisoned");
        out.append(&mut completions);
    }

    fn read_blocking(&self, path: &VfsPath) -> IoResult<Vec<u8>> {
        let entry = self
            .shared
            .entries
            .get(path)
            .ok_or(IoError::NotFound)?;
        let mut file = self
            .shared
            .blocking_file
            .lock()
            .expect("pak blocking_file mutex poisoned");
        read_entry_all(&mut file, self.shared.pak_offset, entry)
    }
}

// ---------------------------------------------------------------------------
// Worker execution & entry reading
// ---------------------------------------------------------------------------

fn worker_loop(shared: &PakShared, mut file: File) {
    loop {
        let (job, was_cancelled) = {
            let mut queue = shared.queue.lock().expect("pak queue mutex poisoned");
            while queue.pending.is_empty() && !queue.shutdown {
                queue = shared
                    .condvar
                    .wait(queue)
                    .expect("pak condvar wait poisoned");
            }
            if queue.shutdown && queue.pending.is_empty() {
                break;
            }
            let Some(job) = queue.pending.pop() else {
                continue;
            };
            let cancelled = queue.cancelled.remove(&job.handle);
            (job, cancelled)
        };

        let result = if was_cancelled {
            Err(IoError::Cancelled)
        } else {
            execute_request(shared, &mut file, job.req)
        };

        let completion = match result {
            Ok(payload) => IoCompletion::ok(job.handle, payload),
            Err(err) => IoCompletion::err(job.handle, err),
        };
        shared
            .completions
            .lock()
            .expect("pak completions mutex poisoned")
            .push(completion);
    }
}

fn execute_request(shared: &PakShared, file: &mut File, req: BackendRequest) -> IoResult<IoPayload> {
    match req {
        BackendRequest::ReadAll { path, .. } => {
            let entry = shared.entries.get(&path).ok_or(IoError::NotFound)?;
            let bytes = read_entry_all(file, shared.pak_offset, entry)?;
            Ok(IoPayload::Bytes(bytes))
        }
        BackendRequest::ReadRange {
            path,
            offset,
            len,
            dst,
            ..
        } => {
            let entry = shared.entries.get(&path).ok_or(IoError::NotFound)?;
            let end = offset
                .checked_add(len as u64)
                .ok_or(IoError::OutOfRange {
                    offset,
                    len,
                    file_size: entry.uncompressed_len,
                })?;
            if end > entry.uncompressed_len {
                return Err(IoError::OutOfRange {
                    offset,
                    len,
                    file_size: entry.uncompressed_len,
                });
            }

            let mut buf = dst.unwrap_or_default();
            buf.clear();

            match entry.compression {
                PakCompression::None => {
                    buf.resize(len, 0);
                    if len > 0 {
                        let abs_offset = shared
                            .pak_offset
                            .checked_add(entry.offset)
                            .and_then(|o| o.checked_add(offset))
                            .ok_or_else(|| pak_error("range read offset overflow"))?;
                        file.seek(SeekFrom::Start(abs_offset))
                            .map_err(map_io_error)?;
                        file.read_exact(&mut buf).map_err(map_io_error)?;
                    }
                    Ok(IoPayload::Bytes(buf))
                }
                PakCompression::Zstd => {
                    let full = read_entry_all(file, shared.pak_offset, entry)?;
                    let start_usize = offset as usize;
                    let end_usize = start_usize + len;
                    buf.extend_from_slice(&full[start_usize..end_usize]);
                    Ok(IoPayload::Bytes(buf))
                }
            }
        }
        BackendRequest::Stat { path, .. } => {
            if let Some(entry) = shared.entries.get(&path) {
                Ok(IoPayload::Metadata(FileMetadata {
                    size: entry.uncompressed_len,
                    modified_unix_secs: None,
                    is_dir: false,
                }))
            } else if path.is_root() || shared.dirs.contains_key(path.as_str()) {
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
            let key = if path.is_root() { "" } else { path.as_str() };
            let children = shared.dirs.get(key).ok_or(IoError::NotFound)?;
            Ok(IoPayload::DirEntries(children.clone()))
        }
        BackendRequest::WriteAtomic { .. } => Err(IoError::UnsupportedOperation {
            backend: IoBackendKind::Pak,
            op: "write_atomic",
        }),
        BackendRequest::Remove { .. } => Err(IoError::UnsupportedOperation {
            backend: IoBackendKind::Pak,
            op: "remove",
        }),
    }
}

fn read_entry_all(file: &mut File, pak_offset: u64, entry: &PakEntry) -> IoResult<Vec<u8>> {
    let abs_offset = pak_offset
        .checked_add(entry.offset)
        .ok_or_else(|| pak_error("entry offset overflow"))?;
    let comp_len = usize::try_from(entry.compressed_len)
        .map_err(|_| pak_error("entry compressed length exceeds addressable memory"))?;

    file.seek(SeekFrom::Start(abs_offset))
        .map_err(map_io_error)?;
    let mut raw = vec![0u8; comp_len];
    if comp_len > 0 {
        file.read_exact(&mut raw).map_err(map_io_error)?;
    }

    let data = match entry.compression {
        PakCompression::None => raw,
        PakCompression::Zstd => decompress_zstd(&raw, entry.uncompressed_len)?,
    };

    if data.len() as u64 != entry.uncompressed_len {
        return Err(pak_error(format!(
            "entry '{}' uncompressed size mismatch (expected {}, got {})",
            entry.path,
            entry.uncompressed_len,
            data.len()
        )));
    }
    let actual_crc = crc32(&data);
    if actual_crc != entry.crc32 {
        return Err(pak_error(format!(
            "entry '{}' CRC32 mismatch (expected 0x{:08X}, got 0x{:08X})",
            entry.path, entry.crc32, actual_crc
        )));
    }
    Ok(data)
}

fn decompress_zstd(compressed: &[u8], expected_len: u64) -> IoResult<Vec<u8>> {
    let mut decoder = ruzstd::StreamingDecoder::new(compressed)
        .map_err(|e| pak_error(format!("zstd header decode failed: {e}")))?;
    let cap = usize::try_from(expected_len).unwrap_or(0);
    let mut out = Vec::with_capacity(cap);
    decoder
        .read_to_end(&mut out)
        .map_err(|e| pak_error(format!("zstd decompression failed: {e}")))?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn index_path_directories(path: &str, dir_sets: &mut HashMap<String, BTreeSet<String>>) {
    let parts: Vec<&str> = path.split('/').collect();
    if parts.is_empty() {
        return;
    }
    let mut parent = String::new();
    for (i, segment) in parts.iter().enumerate() {
        dir_sets
            .entry(parent.clone())
            .or_default()
            .insert((*segment).to_owned());
        if i + 1 < parts.len() {
            if !parent.is_empty() {
                parent.push('/');
            }
            parent.push_str(segment);
            dir_sets.entry(parent.clone()).or_default();
        }
    }
}

fn pak_error(message: impl Into<String>) -> IoError {
    IoError::OsError {
        backend: IoBackendKind::Pak,
        code: None,
        message: message.into(),
    }
}

fn map_io_error(err: std::io::Error) -> IoError {
    match err.kind() {
        ErrorKind::NotFound => IoError::NotFound,
        ErrorKind::PermissionDenied => IoError::PermissionDenied,
        ErrorKind::AlreadyExists => IoError::AlreadyExists,
        _ => IoError::OsError {
            backend: IoBackendKind::Pak,
            code: err.raw_os_error(),
            message: err.to_string(),
        },
    }
}

fn read_slice<'a>(bytes: &'a [u8], cursor: &mut usize, len: usize) -> IoResult<&'a [u8]> {
    let end = cursor
        .checked_add(len)
        .ok_or_else(|| pak_error("truncated .rpak TOC"))?;
    if end > bytes.len() {
        return Err(pak_error("truncated .rpak TOC"));
    }
    let slice = &bytes[*cursor..end];
    *cursor = end;
    Ok(slice)
}

fn read_u8(bytes: &[u8], cursor: &mut usize) -> IoResult<u8> {
    Ok(read_slice(bytes, cursor, 1)?[0])
}

fn read_u16(bytes: &[u8], cursor: &mut usize) -> IoResult<u16> {
    let s = read_slice(bytes, cursor, 2)?;
    Ok(u16::from_le_bytes(s.try_into().unwrap()))
}

fn read_u32(bytes: &[u8], cursor: &mut usize) -> IoResult<u32> {
    let s = read_slice(bytes, cursor, 4)?;
    Ok(u32::from_le_bytes(s.try_into().unwrap()))
}

fn read_u64(bytes: &[u8], cursor: &mut usize) -> IoResult<u64> {
    let s = read_slice(bytes, cursor, 8)?;
    Ok(u64::from_le_bytes(s.try_into().unwrap()))
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use super::*;
    use crate::{FileSystem, IoEvents, IoRequest, StorageDomain};

    fn temp_file(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("replicant_pak_tests");
        std::fs::create_dir_all(&dir).unwrap();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        dir.join(format!("{tag}_{}_{nanos}.bin", std::process::id()))
    }

    fn wait_for_completions(fs: &FileSystem, expected: usize) -> Vec<IoCompletion> {
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut events = IoEvents::new();
        let mut collected = Vec::new();
        while collected.len() < expected {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {expected} completions (got {})",
                collected.len()
            );
            fs.poll_completions(&mut events);
            collected.append(&mut events.completions);
            if collected.len() < expected {
                thread::sleep(Duration::from_millis(2));
            }
        }
        collected
    }

    #[test]
    fn crc32_matches_standard_ieee_check_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0x0000_0000);
    }

    #[test]
    fn standalone_rpak_roundtrip_async_read_range_stat_list_and_blocking() {
        let pak_path = temp_file("standalone");

        let mut writer = PakWriter::new();
        writer
            .add_entry(
                VfsPath::new("scenes/main.rscene.ron").unwrap(),
                b"(entities: [])".to_vec(),
            )
            .add_entry(
                VfsPath::new("textures/ui/logo.png").unwrap(),
                b"0123456789abcdef".to_vec(),
            )
            .add_entry(VfsPath::new("empty.bin").unwrap(), Vec::new());

        let written = writer.write_to_file(&pak_path).unwrap();
        assert!(written > RPAK_FOOTER_LEN as u64);
        assert!(PakBackend::has_embedded_pak(&pak_path).unwrap());

        let backend = Arc::new(PakBackend::from_file(&pak_path).unwrap());
        assert_eq!(backend.entry_count(), 3);
        assert_eq!(backend.pak_offset(), 0);
        assert_eq!(backend.pak_size(), written);

        let fs = FileSystem::new();
        fs.mount(StorageDomain::Assets, 0, backend);

        // Blocking read.
        let scene_bytes = fs
            .read_blocking(
                StorageDomain::Assets,
                &VfsPath::new("scenes/main.rscene.ron").unwrap(),
            )
            .unwrap();
        assert_eq!(scene_bytes, b"(entities: [])");

        // Empty file blocking read.
        let empty_bytes = fs
            .read_blocking(StorageDomain::Assets, &VfsPath::new("empty.bin").unwrap())
            .unwrap();
        assert!(empty_bytes.is_empty());

        // Async ReadAll, ReadRange (with buffer reuse), OutOfRange, Stat (file & dir), ListDir.
        let h_all = fs.submit(IoRequest::read_all(
            StorageDomain::Assets,
            VfsPath::new("textures/ui/logo.png").unwrap(),
        ));
        let h_range = fs.submit(IoRequest::read_range_into(
            StorageDomain::Assets,
            VfsPath::new("textures/ui/logo.png").unwrap(),
            4,
            6,
            Vec::with_capacity(64),
        ));
        let h_oob = fs.submit(IoRequest::read_range(
            StorageDomain::Assets,
            VfsPath::new("textures/ui/logo.png").unwrap(),
            12,
            10,
        ));
        let h_stat_file = fs.submit(IoRequest::stat(
            StorageDomain::Assets,
            VfsPath::new("textures/ui/logo.png").unwrap(),
        ));
        let h_stat_dir = fs.submit(IoRequest::stat(
            StorageDomain::Assets,
            VfsPath::new("textures").unwrap(),
        ));
        let h_list_root = fs.submit(IoRequest::list_dir(
            StorageDomain::Assets,
            VfsPath::root(),
        ));
        let h_list_sub = fs.submit(IoRequest::list_dir(
            StorageDomain::Assets,
            VfsPath::new("textures/ui").unwrap(),
        ));

        let completions = wait_for_completions(&fs, 7);
        let by_handle: HashMap<IoHandle, IoCompletion> = completions
            .into_iter()
            .map(|c| (c.handle, c))
            .collect();

        assert_eq!(
            by_handle[&h_all].result,
            Ok(IoPayload::Bytes(b"0123456789abcdef".to_vec()))
        );
        match &by_handle[&h_range].result {
            Ok(IoPayload::Bytes(buf)) => {
                assert_eq!(buf.as_slice(), b"456789");
                assert!(buf.capacity() >= 64);
            }
            other => panic!("unexpected range result: {other:?}"),
        }
        assert_eq!(
            by_handle[&h_oob].result,
            Err(IoError::OutOfRange {
                offset: 12,
                len: 10,
                file_size: 16,
            })
        );
        assert_eq!(
            by_handle[&h_stat_file].result,
            Ok(IoPayload::Metadata(FileMetadata {
                size: 16,
                modified_unix_secs: None,
                is_dir: false,
            }))
        );
        assert_eq!(
            by_handle[&h_stat_dir].result,
            Ok(IoPayload::Metadata(FileMetadata {
                size: 0,
                modified_unix_secs: None,
                is_dir: true,
            }))
        );
        assert_eq!(
            by_handle[&h_list_root].result,
            Ok(IoPayload::DirEntries(vec![
                "empty.bin".to_string(),
                "scenes".to_string(),
                "textures".to_string(),
            ]))
        );
        assert_eq!(
            by_handle[&h_list_sub].result,
            Ok(IoPayload::DirEntries(vec!["logo.png".to_string()]))
        );

        let _ = std::fs::remove_file(&pak_path);
    }

    #[test]
    fn appended_tail_single_binary_mounts_and_reads_at_nonzero_offset() {
        let exe_path = temp_file("fake_exe");

        // Simulate a host native executable prefix (arbitrary binary bytes).
        let fake_exe_prefix = vec![0x4D, 0x5A, 0x90, 0x00, 0xDE, 0xAD, 0xBE, 0xEF].repeat(512);
        let prefix_len = fake_exe_prefix.len() as u64;
        std::fs::write(&exe_path, &fake_exe_prefix).unwrap();

        assert!(!PakBackend::has_embedded_pak(&exe_path).unwrap());

        let mut writer = PakWriter::new();
        writer
            .add_entry(
                VfsPath::new("config/boot.ron").unwrap(),
                b"(title: \"Standalone\")".to_vec(),
            )
            .add_entry(
                VfsPath::new("levels/l1.rscene.ron").unwrap(),
                b"level-one-data".to_vec(),
            );
        let appended = writer.append_to_file(&exe_path).unwrap();

        assert!(PakBackend::has_embedded_pak(&exe_path).unwrap());

        // Verify original executable prefix is untouched.
        let full_file = std::fs::read(&exe_path).unwrap();
        assert_eq!(&full_file[..fake_exe_prefix.len()], fake_exe_prefix.as_slice());

        let backend = Arc::new(PakBackend::from_file(&exe_path).unwrap());
        assert_eq!(backend.pak_offset(), prefix_len);
        assert_eq!(backend.pak_size(), appended);
        assert_eq!(backend.entry_count(), 2);

        let fs = FileSystem::new();
        fs.mount(StorageDomain::Assets, 0, backend);

        assert_eq!(
            fs.read_blocking(
                StorageDomain::Assets,
                &VfsPath::new("config/boot.ron").unwrap()
            )
            .unwrap(),
            b"(title: \"Standalone\")"
        );
        assert_eq!(
            fs.read_blocking(
                StorageDomain::Assets,
                &VfsPath::new("levels/l1.rscene.ron").unwrap()
            )
            .unwrap(),
            b"level-one-data"
        );

        let _ = std::fs::remove_file(&exe_path);
    }

    #[test]
    fn zstd_compressed_entry_decompresses_and_supports_range_reads() {
        let pak_path = temp_file("zstd");

        // Valid standard zstd frame encoding "hello replicant rpak!" (raw block, no external encoder needed).
        let plaintext = b"hello replicant rpak!";
        let mut zstd_frame = Vec::new();
        // Zstd frame magic (little-endian 0xFD2FB528).
        zstd_frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
        // Frame_Header_Descriptor: Single_Segment_Flag=1 (0x20), FCS_Field_Size=0 (1 byte FCS).
        zstd_frame.push(0x20);
        // Frame_Content_Size (1 byte).
        zstd_frame.push(plaintext.len() as u8);
        // Block_Header (3 bytes LE): Last_Block=1, Block_Type=0 (Raw), Block_Size=plaintext.len().
        let block_header: u32 = 1 | ((plaintext.len() as u32) << 3);
        zstd_frame.extend_from_slice(&block_header.to_le_bytes()[..3]);
        zstd_frame.extend_from_slice(plaintext);

        let mut writer = PakWriter::new();
        writer.add_compressed_entry(
            VfsPath::new("scenes/compressed.rscene.ron").unwrap(),
            zstd_frame,
            plaintext.len() as u64,
            crc32(plaintext),
            PakCompression::Zstd,
        );
        writer.write_to_file(&pak_path).unwrap();

        let backend = Arc::new(PakBackend::from_file(&pak_path).unwrap());
        let fs = FileSystem::new();
        fs.mount(StorageDomain::Assets, 0, backend);

        let decoded = fs
            .read_blocking(
                StorageDomain::Assets,
                &VfsPath::new("scenes/compressed.rscene.ron").unwrap(),
            )
            .unwrap();
        assert_eq!(decoded, plaintext);

        let h = fs.submit(IoRequest::read_range(
            StorageDomain::Assets,
            VfsPath::new("scenes/compressed.rscene.ron").unwrap(),
            6,
            9,
        ));
        let completions = wait_for_completions(&fs, 1);
        assert_eq!(
            completions[0],
            IoCompletion::ok(h, IoPayload::Bytes(b"replicant".to_vec()))
        );

        let _ = std::fs::remove_file(&pak_path);
    }

    #[test]
    fn corrupted_entry_payload_fails_crc32_verification() {
        let pak_path = temp_file("corrupt");

        let mut writer = PakWriter::new();
        writer.add_entry(
            VfsPath::new("data.txt").unwrap(),
            b"integrity-check-payload".to_vec(),
        );
        writer.write_to_file(&pak_path).unwrap();

        // Flip a byte inside the stored payload.
        let mut bytes = std::fs::read(&pak_path).unwrap();
        bytes[0] ^= 0xFF;
        std::fs::write(&pak_path, &bytes).unwrap();

        let backend = PakBackend::from_file(&pak_path).unwrap();
        let err = backend
            .read_blocking(&VfsPath::new("data.txt").unwrap())
            .unwrap_err();
        assert!(
            matches!(err, IoError::OsError { backend: IoBackendKind::Pak, ref message, .. } if message.contains("CRC32")),
            "expected CRC32 mismatch error, got: {err:?}"
        );

        let _ = std::fs::remove_file(&pak_path);
    }

    #[test]
    fn mount_priority_patch_pak_shadows_base_pak() {
        let base_path = temp_file("base_pak");
        let patch_path = temp_file("patch_pak");

        PakWriter::new()
            .add_entry(VfsPath::new("a.txt").unwrap(), b"base-a".to_vec())
            .add_entry(VfsPath::new("b.txt").unwrap(), b"base-b".to_vec())
            .write_to_file(&base_path)
            .unwrap();
        PakWriter::new()
            .add_entry(VfsPath::new("a.txt").unwrap(), b"patch-a".to_vec())
            .write_to_file(&patch_path)
            .unwrap();

        let fs = FileSystem::new();
        fs.mount(
            StorageDomain::Assets,
            0,
            Arc::new(PakBackend::from_file(&base_path).unwrap()),
        );
        fs.mount(
            StorageDomain::Assets,
            10,
            Arc::new(PakBackend::from_file(&patch_path).unwrap()),
        );

        assert_eq!(
            fs.read_blocking(StorageDomain::Assets, &VfsPath::new("a.txt").unwrap())
                .unwrap(),
            b"patch-a"
        );
        assert_eq!(
            fs.read_blocking(StorageDomain::Assets, &VfsPath::new("b.txt").unwrap())
                .unwrap(),
            b"base-b"
        );

        let _ = std::fs::remove_file(&base_path);
        let _ = std::fs::remove_file(&patch_path);
    }
}
