//! End-to-end example demonstrating `replicant_io` integrated with `EngineRuntime` and `cerberus`.
//!
//! Run with Cargo:
//!   cargo run --example vfs_async_io
//!
//! Run with Bazel:
//!   bazel run //:vfs_async_io_example

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use replicant::cerberus::events::EventReader;
use replicant::cerberus::scheduler::{Res, ResMut};
use replicant::io::{
    DesktopStoragePaths, FileSystem, IoCompletion, IoHandle, IoPayload, IoPriority, IoRequest,
    MemoryBackend, StorageDomain, VfsPath, VfsUri,
};
use replicant::{EngineRuntime, poll_io_completions_system};

/// RAII temporary workspace so the example leaves no files behind on disk.
struct DemoWorkspace {
    root: PathBuf,
}

impl DemoWorkspace {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "replicant_vfs_example_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("assets/config")).expect("create assets/config");
        fs::create_dir_all(root.join("assets/textures")).expect("create assets/textures");

        // Seed base desktop assets on disk.
        fs::write(
            root.join("assets/config/world.cfg"),
            b"gravity=9.81\nversion=base\n",
        )
        .expect("write base world.cfg");
        fs::write(
            root.join("assets/textures/hero.bin"),
            b"HDR!MIP0_DATA_1234567890",
        )
        .expect("write hero.bin");

        Self { root }
    }
}

impl Drop for DemoWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[derive(Debug, Clone, Copy)]
enum DemoTaskKind {
    ReadPatchedConfig,
    StreamTextureSlice,
    WriteSaveSlot,
    ReadBackSaveSlot,
    StatSaveSlot,
    IllegalAssetWrite,
}

#[derive(Default)]
struct DemoTracker {
    frame: u64,
    in_flight: HashMap<IoHandle, DemoTaskKind>,
    completed: usize,
    save_readback_submitted: bool,
    done: bool,
}

fn handle_io_completions_system(
    fs: Res<FileSystem>,
    mut reader: EventReader<IoCompletion>,
    mut tracker: ResMut<DemoTracker>,
) {
    tracker.frame += 1;

    for completion in reader.read() {
        let Some(kind) = tracker.in_flight.remove(&completion.handle) else {
            continue;
        };
        tracker.completed += 1;

        match (kind, &completion.result) {
            (DemoTaskKind::ReadPatchedConfig, Ok(IoPayload::Bytes(bytes))) => {
                let text = String::from_utf8_lossy(bytes);
                println!(
                    "[frame {}] {} ReadPatchedConfig OK (from priority-50 overlay): {:?}",
                    tracker.frame,
                    completion.handle,
                    text.trim()
                );
            }
            (DemoTaskKind::StreamTextureSlice, Ok(IoPayload::Bytes(bytes))) => {
                let text = String::from_utf8_lossy(bytes);
                println!(
                    "[frame {}] {} StreamTextureSlice OK (pooled cap={}): {:?}",
                    tracker.frame,
                    completion.handle,
                    bytes.capacity(),
                    text
                );
            }
            (DemoTaskKind::WriteSaveSlot, Ok(IoPayload::Written { bytes })) => {
                println!(
                    "[frame {}] {} WriteSaveSlot OK ({bytes} bytes committed atomically)",
                    tracker.frame, completion.handle
                );

                // Chain follow-up Stat + ReadAll once the atomic save write completes.
                if !tracker.save_readback_submitted {
                    tracker.save_readback_submitted = true;
                    let save_path = VfsPath::new("profiles/slot0.sav").unwrap();
                    let h_stat = fs.submit(IoRequest::stat(StorageDomain::SaveData, save_path.clone()));
                    let h_read = fs.submit(IoRequest::read_all(StorageDomain::SaveData, save_path));
                    tracker.in_flight.insert(h_stat, DemoTaskKind::StatSaveSlot);
                    tracker.in_flight.insert(h_read, DemoTaskKind::ReadBackSaveSlot);
                }
            }
            (DemoTaskKind::StatSaveSlot, Ok(IoPayload::Metadata(meta))) => {
                println!(
                    "[frame {}] {} StatSaveSlot OK (size={} bytes, is_dir={})",
                    tracker.frame, completion.handle, meta.size, meta.is_dir
                );
            }
            (DemoTaskKind::ReadBackSaveSlot, Ok(IoPayload::Bytes(bytes))) => {
                println!(
                    "[frame {}] {} ReadBackSaveSlot OK: {:?}",
                    tracker.frame,
                    completion.handle,
                    String::from_utf8_lossy(bytes)
                );
            }
            (DemoTaskKind::IllegalAssetWrite, Err(err)) => {
                println!(
                    "[frame {}] {} IllegalAssetWrite rejected as expected: {err}",
                    tracker.frame, completion.handle
                );
            }
            (kind, other) => {
                panic!("unexpected completion for {kind:?}: {other:?}");
            }
        }
    }

    if tracker.save_readback_submitted && tracker.in_flight.is_empty() {
        tracker.done = true;
    }
}

fn main() {
    let workspace = DemoWorkspace::new();
    let storage_paths = DesktopStoragePaths::under_dir(&workspace.root);

    // 1. Create a desktop VFS (NativeFsBackend mounted on all 4 StorageDomains).
    let fs = FileSystem::new_desktop(&storage_paths).expect("initialize desktop FileSystem");

    // 2. Mount a higher-priority in-memory patch overlay on Assets that shadows world.cfg.
    let patch_overlay = Arc::new(
        MemoryBackend::new_read_only()
            .with_file("config/world.cfg", b"gravity=9.81\nversion=patch_01\n".to_vec())
            .expect("seed patch overlay"),
    );
    fs.mount(StorageDomain::Assets, 50, patch_overlay);

    // 3. Wire the FileSystem into EngineRuntime and build a Cerberus frame schedule.
    let mut runtime = EngineRuntime::new(Some(2));
    runtime.set_file_system(fs);
    runtime.world_mut().insert_resource(DemoTracker::default());

    let mut builder = runtime.schedule_builder("vfs_demo_frame");
    let poll_io = builder.add_system(poll_io_completions_system);
    let handle_io = builder.add_system(handle_io_completions_system);
    builder.before(poll_io, handle_io);
    let mut schedule = builder.build().expect("build schedule");

    println!(
        "Built Cerberus schedule (main-thread systems: {})",
        schedule.main_thread_system_count()
    );

    // 4. Submit initial async I/O requests using logical VfsUris and priorities.
    let config_uri = VfsUri::parse("assets://config/world.cfg").unwrap();
    let texture_uri = VfsUri::parse("assets://textures/hero.bin").unwrap();
    let save_uri = VfsUri::parse("save://profiles/slot0.sav").unwrap();
    let illegal_uri = VfsUri::parse("assets://cannot_write.bin").unwrap();

    let h_cfg = runtime.file_system().submit(
        IoRequest::read_all(config_uri.domain, config_uri.path).with_priority(IoPriority::Critical),
    );
    let pooled_buf = Vec::with_capacity(64);
    let h_tex = runtime.file_system().submit(
        IoRequest::read_range_into(texture_uri.domain, texture_uri.path, 4, 9, pooled_buf)
            .with_priority(IoPriority::Streaming),
    );
    let h_save = runtime.file_system().submit(IoRequest::write_atomic(
        save_uri.domain,
        save_uri.path,
        b"player=Deckard;level=7".to_vec(),
    ));
    let h_illegal = runtime.file_system().submit(IoRequest::write_atomic(
        illegal_uri.domain,
        illegal_uri.path,
        b"nope".to_vec(),
    ));

    {
        let tracker = runtime.world_mut().resource_mut::<DemoTracker>().unwrap();
        tracker.in_flight.insert(h_cfg, DemoTaskKind::ReadPatchedConfig);
        tracker.in_flight.insert(h_tex, DemoTaskKind::StreamTextureSlice);
        tracker.in_flight.insert(h_save, DemoTaskKind::WriteSaveSlot);
        tracker.in_flight.insert(h_illegal, DemoTaskKind::IllegalAssetWrite);
    }

    // 5. Run the engine frame loop until all async I/O requests complete.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        runtime.step(&mut schedule).expect("step schedule");

        let done = runtime.world().resource::<DemoTracker>().unwrap().done;
        if done {
            break;
        }
        assert!(Instant::now() < deadline, "timed out waiting for async I/O");
        thread::sleep(Duration::from_millis(2));
    }

    let tracker = runtime.world().resource::<DemoTracker>().unwrap();
    println!(
        "Completed {} async I/O operations across {} frame(s).",
        tracker.completed, tracker.frame
    );
}
