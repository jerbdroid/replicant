//! Unified Generic Asset Manager, Dependency Graph, and Hot-Reload Core for Replicant.
//!
//! Built on Replicant's split-thread Cerberus ECS architecture:
//! - All file reads flow through [`replicant_io::FileSystem`] (zero blocking OS I/O).
//! - Strong ref-counted [`Handle<T>`] and non-owning [`WeakHandle<T>`] automatically trigger
//!   garbage collection and deferred GPU retirement when the last strong reference drops.
//! - [`AssetGraph`] tracks direct and transitive dependencies, rejects cycles, and computes
//!   bottom-up topological reload order when files change.
//! - CPU decoding runs off the main thread; GPU uploads commit on the main thread up to a
//!   configurable per-frame budget via [`asset_gpu_commit_system`].

pub mod asset;
pub mod error;
pub mod graph;
pub mod handle;
pub mod server;
pub mod storage;
pub mod systems;

pub use asset::{
    Asset, AssetDependency, AssetLoader, GpuUploadContext, LoadContext, LoadState,
    LoadedDependencies,
};
pub use error::AssetError;
pub use graph::{AssetGraph, GraphNode};
pub use handle::{AssetId, AssetPath, Handle, UntypedAssetId, UntypedHandle, WeakHandle};
pub use server::{AssetExecutionMode, AssetServer, AssetServerConfig};
pub use storage::{AssetEvent, Assets};
pub use systems::{asset_cpu_commit_system, asset_gpu_commit_system, asset_server_update_system};

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use cerberus::ecs::World;
    use cerberus::events::{EventRegistry, EventWriter};
    use cerberus::scheduler::{Res, ResMut, Schedule, TaskPool};
    use replicant_io::{
        BackendCaps, FileSystem, IoCompletion, IoEvents, IoPriority, MemoryBackend, StorageDomain,
        VfsPath, VfsUri,
    };

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[derive(Debug, Clone)]
    struct TextAsset {
        content: String,
        retire_counter: Option<Arc<AtomicUsize>>,
    }

    impl Asset for TextAsset {
        type Decoded = String;

        fn upload_gpu(
            decoded: Self::Decoded,
            existing: Option<&mut Self>,
            _ctx: &mut GpuUploadContext<'_>,
        ) -> Result<Self, AssetError> {
            let retire_counter = existing.and_then(|e| e.retire_counter.clone());
            Ok(Self {
                content: decoded,
                retire_counter,
            })
        }

        fn retire_gpu(self, _ctx: &mut GpuUploadContext<'_>) -> Result<(), AssetError> {
            if let Some(counter) = self.retire_counter {
                counter.fetch_add(1, Ordering::SeqCst);
            }
            Ok(())
        }
    }

    struct TextLoader;

    impl AssetLoader for TextLoader {
        type Asset = TextAsset;

        fn extensions(&self) -> &[&str] {
            &["txt"]
        }

        fn decode(
            &self,
            bytes: &[u8],
            _deps: &LoadedDependencies,
            _ctx: &LoadContext,
        ) -> Result<String, AssetError> {
            String::from_utf8(bytes.to_vec()).map_err(|e| AssetError::Decode(e.to_string()))
        }
    }

    /// Composite asset referencing a raw `.inc` file and a typed `TextAsset` dependency.
    #[derive(Debug, Clone)]
    struct CompositeAsset {
        body: String,
        inc_text: String,
        child_text: Handle<TextAsset>,
    }

    impl Asset for CompositeAsset {
        type Decoded = (String, String, Handle<TextAsset>);

        fn upload_gpu(
            decoded: Self::Decoded,
            _existing: Option<&mut Self>,
            _ctx: &mut GpuUploadContext<'_>,
        ) -> Result<Self, AssetError> {
            Ok(Self {
                body: decoded.0,
                inc_text: decoded.1,
                child_text: decoded.2,
            })
        }
    }

    struct CompositeLoader;

    impl AssetLoader for CompositeLoader {
        type Asset = CompositeAsset;

        fn extensions(&self) -> &[&str] {
            &["comp"]
        }

        fn discover_dependencies(
            &self,
            bytes: &[u8],
            ctx: &LoadContext,
        ) -> Result<Vec<AssetDependency>, AssetError> {
            let text = std::str::from_utf8(bytes).map_err(|e| AssetError::Decode(e.to_string()))?;
            let mut deps = Vec::new();
            for line in text.lines() {
                if let Some(raw) = line.strip_prefix("raw:") {
                    let uri = ctx.resolve_relative(raw.trim())?;
                    deps.push(AssetDependency::raw_file(uri));
                } else if let Some(typed) = line.strip_prefix("txt:") {
                    let uri = ctx.resolve_relative(typed.trim())?;
                    deps.push(AssetDependency::asset::<TextAsset>(AssetPath::from_uri(uri)));
                } else if let Some(comp) = line.strip_prefix("comp:") {
                    let uri = ctx.resolve_relative(comp.trim())?;
                    deps.push(AssetDependency::asset::<CompositeAsset>(
                        AssetPath::from_uri(uri),
                    ));
                }
            }
            Ok(deps)
        }

        fn decode(
            &self,
            bytes: &[u8],
            deps: &LoadedDependencies,
            ctx: &LoadContext,
        ) -> Result<(String, String, Handle<TextAsset>), AssetError> {
            let text = std::str::from_utf8(bytes)
                .map_err(|e| AssetError::Decode(e.to_string()))?
                .to_string();
            let mut inc_text = String::new();
            let mut child_handle = None;
            for line in text.lines() {
                if let Some(raw) = line.strip_prefix("raw:") {
                    let uri = ctx.resolve_relative(raw.trim())?;
                    let b = deps
                        .raw_bytes(&uri)
                        .ok_or_else(|| AssetError::Decode(format!("missing raw dep {uri}")))?;
                    inc_text = String::from_utf8(b.to_vec())
                        .map_err(|e| AssetError::Decode(e.to_string()))?;
                } else if let Some(typed) = line.strip_prefix("txt:") {
                    let uri = ctx.resolve_relative(typed.trim())?;
                    child_handle = deps.handle::<TextAsset>(&AssetPath::from_uri(uri));
                }
            }
            let child_text = child_handle
                .ok_or_else(|| AssetError::Decode("missing child TextAsset handle".to_string()))?;
            Ok((text, inc_text, child_text))
        }
    }

    fn step_inline(server: &mut AssetServer, fs: &FileSystem, mem: &MemoryBackend) {
        mem.step_all();
        let mut io_events = IoEvents::new();
        fs.poll_completions(&mut io_events);
        server.update(fs, &io_events.completions);
        let mut ctx = GpuUploadContext::cpu_only();
        server.commit_gpu(fs, &mut ctx);
    }

    #[test]
    fn core_types_are_send_sync() {
        assert_send_sync::<AssetServer>();
        assert_send_sync::<Assets<TextAsset>>();
        assert_send_sync::<Handle<TextAsset>>();
        assert_send_sync::<WeakHandle<TextAsset>>();
        assert_send_sync::<UntypedHandle>();
        assert_send_sync::<AssetEvent<TextAsset>>();
        assert_send_sync::<AssetGraph>();
    }

    #[test]
    fn path_deduplication_and_ref_counted_garbage_collection() {
        let mem = Arc::new(
            MemoryBackend::new_manual_step(BackendCaps::READ_ONLY)
                .with_file("docs/hello.txt", b"hello world".to_vec())
                .unwrap(),
        );
        let fs = FileSystem::new();
        fs.mount(StorageDomain::Assets, 0, mem.clone());

        let mut server = AssetServer::new_inline();
        server.register_loader(TextLoader);

        // Two loads of the same path deduplicate to the same generational ID.
        let h1 = server.load_str::<TextAsset>("docs/hello.txt").unwrap();
        let h2 = server
            .load_str::<TextAsset>("assets://DOCS/Hello.TXT")
            .unwrap();
        assert_eq!(h1.id(), h2.id());
        assert_eq!(h1.strong_count(), 2);

        let weak = h1.downgrade();
        assert!(weak.is_alive());

        // Step 1: submit I/O.
        step_inline(&mut server, &fs, &mem);
        // Step 2: I/O completes -> inline decode -> commit.
        step_inline(&mut server, &fs, &mem);

        assert_eq!(server.state(h1.id()), Some(&LoadState::Loaded));
        assert_eq!(
            server.get(h1.id()).map(|a| a.content.as_str()),
            Some("hello world")
        );

        let retired = Arc::new(AtomicUsize::new(0));
        server
            .assets_mut::<TextAsset>()
            .unwrap()
            .get_mut(h1.id())
            .unwrap()
            .retire_counter = Some(Arc::clone(&retired));

        let id = h1.id();
        drop(h1);
        step_inline(&mut server, &fs, &mem);
        // Still kept alive by h2.
        assert_eq!(retired.load(Ordering::SeqCst), 0);
        assert!(server.get(id).is_some());

        drop(h2);
        assert!(!weak.is_alive());
        assert!(weak.upgrade().is_none());

        step_inline(&mut server, &fs, &mem);
        // Garbage collected and retired cleanly!
        assert_eq!(retired.load(Ordering::SeqCst), 1);
        assert!(server.get(id).is_none());
        assert!(server.assets::<TextAsset>().unwrap().is_empty());

        // Reloading the same path after GC allocates a fresh generation.
        let h3 = server.load_str::<TextAsset>("docs/hello.txt").unwrap();
        assert_eq!(h3.id().index(), id.index());
        assert_ne!(h3.id().generation(), id.generation());
    }

    #[test]
    fn dependency_fanout_cascading_gc_and_file_change_topo_reload() {
        let mem = Arc::new(
            MemoryBackend::new_manual_step(BackendCaps::READ_ONLY)
                .with_file("shaders/common.inc", b"v1_inc".to_vec())
                .unwrap()
                .with_file("texts/sub.txt", b"sub_v1".to_vec())
                .unwrap()
                .with_file(
                    "scenes/main.comp",
                    b"raw:../shaders/common.inc\ntxt:../texts/sub.txt\n".to_vec(),
                )
                .unwrap(),
        );
        let fs = FileSystem::new();
        fs.mount(StorageDomain::Assets, 0, mem.clone());

        let mut server = AssetServer::new_inline();
        server.register_loader(TextLoader);
        server.register_loader(CompositeLoader);

        let comp = server.load_str::<CompositeAsset>("scenes/main.comp").unwrap();

        // Pump until loaded (root -> fan-out raw + typed -> child commit -> parent decode + commit).
        for _ in 0..5 {
            step_inline(&mut server, &fs, &mem);
        }

        assert!(server.is_loaded_with_deps(comp.id()));
        let loaded = server.get(comp.id()).unwrap();
        assert!(loaded.body.contains("common.inc"));
        assert_eq!(loaded.inc_text, "v1_inc");
        let child_id = loaded.child_text.id();
        assert_eq!(server.get(child_id).unwrap().content, "sub_v1");

        // Notify that raw include file changed -> should find `comp` via reverse dep graph.
        let inc_uri = VfsUri::parse("assets://shaders/common.inc").unwrap();
        let affected = server.notify_file_changed(&inc_uri);
        assert_eq!(affected, vec![comp.untyped_id()]);

        // Dropping `comp` should cascade-GC both `CompositeAsset` and its child `TextAsset`.
        drop(comp);
        step_inline(&mut server, &fs, &mem);
        assert!(server.assets::<CompositeAsset>().unwrap().is_empty());
        assert!(server.assets::<TextAsset>().unwrap().is_empty());
    }

    #[test]
    fn dependency_cycle_is_detected_and_rejected() {
        let mem = Arc::new(
            MemoryBackend::new_manual_step(BackendCaps::READ_ONLY)
                .with_file("cycle/a.comp", b"comp:b.comp\n".to_vec())
                .unwrap()
                .with_file("cycle/b.comp", b"comp:a.comp\n".to_vec())
                .unwrap(),
        );
        let fs = FileSystem::new();
        fs.mount(StorageDomain::Assets, 0, mem.clone());

        let mut server = AssetServer::new_inline();
        server.register_loader(TextLoader);
        server.register_loader(CompositeLoader);

        let a = server.load_str::<CompositeAsset>("cycle/a.comp").unwrap();

        for _ in 0..5 {
            step_inline(&mut server, &fs, &mem);
        }

        assert!(matches!(
            server.state(a.id()),
            Some(LoadState::Failed(
                AssetError::DependencyCycle(_) | AssetError::DependencyFailed { .. }
            ))
        ));
    }

    #[test]
    fn asset_graph_returns_bottom_up_topological_order() {
        let mut graph = AssetGraph::new();
        let common = GraphNode::RawFile(VfsUri::parse("assets://shaders/bindless.slang").unwrap());
        let pbr = GraphNode::Asset(UntypedAssetId::new(
            std::any::TypeId::of::<TextAsset>(),
            1,
            1,
        ));
        let mat = GraphNode::Asset(UntypedAssetId::new(
            std::any::TypeId::of::<CompositeAsset>(),
            2,
            1,
        ));

        graph.add_dependency(pbr.clone(), common.clone()).unwrap();
        graph.add_dependency(mat.clone(), pbr.clone()).unwrap();
        graph.add_dependency(mat.clone(), common.clone()).unwrap();

        // Cycle check: common -> mat would close a loop.
        assert!(graph.add_dependency(common.clone(), mat.clone()).is_err());

        // Bottom-up order: `pbr` must come before `mat`.
        let order = graph.transitive_dependents_topo(&common);
        assert_eq!(order, vec![pbr, mat]);
    }

    #[test]
    fn cerberus_ecs_schedule_drives_asset_server_end_to_end() {
        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("cfg/motd.txt", b"welcome replicant".to_vec())
                .unwrap(),
        );
        let fs = FileSystem::new();
        fs.mount(StorageDomain::Assets, 0, mem);

        let mut server = AssetServer::new_inline();
        server.register_loader(TextLoader);
        let handle = server
            .load_str_with_priority::<TextAsset>("cfg/motd.txt", IoPriority::Critical)
            .unwrap();

        let mut world = World::new();
        let mut events = EventRegistry::new();
        events.register::<IoCompletion>(&mut world);

        world.insert_resource(fs);
        world.insert_resource(IoEvents::new());
        world.insert_resource(server);

        let pool = TaskPool::with_threads(2);
        let mut builder = Schedule::builder();
        builder.with_name("asset_server_test").with_pool(pool);

        let poll_io = builder.add_system(
            |fs: Res<FileSystem>,
             mut io_events: ResMut<IoEvents>,
             mut writer: EventWriter<IoCompletion>| {
                fs.poll_completions(&mut io_events);
                for c in io_events.completions.drain(..) {
                    writer.send(c);
                }
            },
        );
        let update_assets = builder.add_system(asset_server_update_system);
        let commit_assets = builder.add_system(asset_cpu_commit_system);

        builder
            .before(poll_io, update_assets)
            .before(update_assets, commit_assets);

        let mut schedule = builder.build().unwrap();

        // Frame 1: drains command and submits IoRequest; Frame 2: polls completion, decodes, commits.
        for _ in 0..2 {
            schedule.try_run(&mut world).unwrap();
            events.update_all(&mut world);
        }

        let server = world.resource::<AssetServer>().unwrap();
        assert_eq!(server.state(handle.id()), Some(&LoadState::Loaded));
        assert_eq!(
            server.get(handle.id()).map(|t| t.content.as_str()),
            Some("welcome replicant")
        );
    }

    #[test]
    fn asset_path_parses_uris_labels_and_extensions() {
        let p = AssetPath::parse("Assets://Models/Helmet.GLB#mesh/0").unwrap();
        assert_eq!(p.domain(), StorageDomain::Assets);
        assert_eq!(p.path(), &VfsPath::new("models/helmet.glb").unwrap());
        assert_eq!(p.label(), Some("mesh/0"));
        assert_eq!(p.extension(), Some("glb"));

        let default_domain = AssetPath::parse("textures/albedo.ktx2").unwrap();
        assert_eq!(default_domain.domain(), StorageDomain::Assets);
        assert_eq!(default_domain.extension(), Some("ktx2"));
        assert!(AssetPath::parse("models/a.glb#").is_err());
    }

    #[test]
    fn in_place_reload_preserves_id_bumps_epoch_and_cancellation_works() {
        let mem_base = Arc::new(
            MemoryBackend::new_manual_step(BackendCaps::READ_ONLY)
                .with_file("cfg/title.txt", b"v1".to_vec())
                .unwrap()
                .with_file("cfg/cancel.txt", b"never".to_vec())
                .unwrap(),
        );
        let fs = FileSystem::new();
        fs.mount(StorageDomain::Assets, 0, mem_base.clone());

        let mut server = AssetServer::new_inline();
        server.register_loader(TextLoader);

        let h = server.load_str::<TextAsset>("cfg/title.txt").unwrap();
        let h_cancel = server.load_str::<TextAsset>("cfg/cancel.txt").unwrap();
        server.cancel(h_cancel.id());

        for _ in 0..3 {
            step_inline(&mut server, &fs, &mem_base);
        }

        assert_eq!(server.get(h.id()).unwrap().content, "v1");
        assert_eq!(
            server.state(h_cancel.id()),
            Some(&LoadState::Failed(AssetError::Cancelled))
        );
        let epoch_v1 = server.epoch(h.id()).unwrap();
        let events_v1 = server.drain_events::<TextAsset>();
        assert!(events_v1.contains(&AssetEvent::Created { id: h.id() }));

        // Mount a higher-priority patch overlay with updated content and reload in place.
        let mem_patch = Arc::new(
            MemoryBackend::new_manual_step(BackendCaps::READ_ONLY)
                .with_file("cfg/title.txt", b"v2_reloaded".to_vec())
                .unwrap(),
        );
        fs.mount(StorageDomain::Assets, 10, mem_patch.clone());

        server.reload(h.id());
        for _ in 0..3 {
            mem_patch.step_all();
            step_inline(&mut server, &fs, &mem_base);
        }

        assert_eq!(server.get(h.id()).unwrap().content, "v2_reloaded");
        let epoch_v2 = server.epoch(h.id()).unwrap();
        assert!(epoch_v2 > epoch_v1);
        let events_v2 = server.drain_events::<TextAsset>();
        assert!(events_v2.contains(&AssetEvent::Modified {
            id: h.id(),
            epoch: epoch_v2,
        }));
    }
}
