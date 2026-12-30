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
#[cfg(feature = "hot-reload")]
pub mod shader_hot_reload;
pub mod storage;
pub mod svg_asset;
pub mod systems;
pub mod texture_asset;

pub use asset::{
    Asset, AssetDependency, AssetLoader, GpuUploadContext, LoadContext, LoadState,
    LoadedDependencies,
};
pub use error::AssetError;
pub use graph::{AssetGraph, GraphNode};
pub use handle::{AssetId, AssetPath, Handle, UntypedAssetId, UntypedHandle, WeakHandle};
pub use server::{AssetExecutionMode, AssetLoadProgress, AssetServer, AssetServerConfig};
#[cfg(feature = "hot-reload")]
pub use shader_hot_reload::{
    DecodedSlangShader, SlangShaderAsset, SlangShaderEntryConfig, SlangShaderLoader, find_slangc,
    parse_slang_dependencies,
};
pub use storage::{AssetEvent, Assets};
pub use svg_asset::{DecodedSvgAsset, SvgAsset, SvgAssetLoader, SvgLoaderConfig};
pub use systems::{
    asset_cpu_commit_system, asset_gpu_commit_system, asset_hot_reload_system,
    asset_server_update_system,
};
pub use texture_asset::{
    DecodedTextureAsset, DecodedTextureSubresource, TextureAsset, TextureAssetLoader,
    TextureLoaderConfig, decode_ktx2,
};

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

    /// Builds a minimal valid KTX2 container for unit testing.
    fn build_synthetic_ktx2(
        vk_format: u32,
        width: u32,
        height: u32,
        mip_datas: &[Vec<u8>],
        supercompression_scheme: u32,
    ) -> Vec<u8> {
        let level_count = mip_datas.len() as u32;
        let header_size = 80usize;
        let level_index_size = 24usize * mip_datas.len();
        let dfd_offset = (header_size + level_index_size) as u32;
        // Minimal valid KTX2 DFD: totalSize (4) + basic DFD header (24) = 28 bytes.
        let mut dfd = Vec::with_capacity(28);
        dfd.extend_from_slice(&28u32.to_le_bytes()); // dfdTotalSize
        dfd.extend_from_slice(&0u32.to_le_bytes()); // vendorId=0, descriptorType=0
        dfd.extend_from_slice(&2u16.to_le_bytes()); // versionNumber=2
        dfd.extend_from_slice(&24u16.to_le_bytes()); // descriptorBlockSize=24
        dfd.extend_from_slice(&[0u8; 16]); // colorModel/primaries/transfer/flags/texelBlock/bytesPlane
        let dfd_len = dfd.len() as u32;
        let data_start = (dfd_offset + dfd_len) as usize;

        let mut out = Vec::new();
        // 12-byte identifier
        out.extend_from_slice(b"\xABKTX 20\xBB\r\n\x1A\n");
        // vkFormat, typeSize, pixelWidth, pixelHeight, pixelDepth
        out.extend_from_slice(&vk_format.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&width.to_le_bytes());
        out.extend_from_slice(&height.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        // layerCount, faceCount, levelCount, supercompressionScheme
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&level_count.to_le_bytes());
        out.extend_from_slice(&supercompression_scheme.to_le_bytes());
        // dfdByteOffset, dfdByteLength, kvdByteOffset, kvdByteLength, sgdByteOffset, sgdByteLength
        out.extend_from_slice(&dfd_offset.to_le_bytes());
        out.extend_from_slice(&dfd_len.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        assert_eq!(out.len(), header_size);

        // Level index entries: byteOffset (u64), byteLength (u64), uncompressedByteLength (u64)
        let mut cursor = data_start as u64;
        for mip in mip_datas {
            let len = mip.len() as u64;
            out.extend_from_slice(&cursor.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            cursor += len;
        }
        out.extend_from_slice(&dfd);
        for mip in mip_datas {
            out.extend_from_slice(mip);
        }
        out
    }

    #[test]
    fn decodes_prebaked_bc7_ktx2_multi_mip_and_rejects_basis_without_feature() {
        use replicant_gfx::TextureFormat;

        // 8x8 BC7 sRGB (VkFormat::BC7_SRGB_BLOCK = 146):
        // mip 0: 8x8 -> 2x2 blocks * 16 bytes = 64 bytes
        // mip 1: 4x4 -> 1x1 block  * 16 bytes = 16 bytes
        // mip 2: 2x2 -> 1x1 block  * 16 bytes = 16 bytes
        let bc7_srgb_vk: u32 = 146;
        let mips = vec![vec![0xAAu8; 64], vec![0xBBu8; 16], vec![0xCCu8; 16]];
        let ktx_bytes = build_synthetic_ktx2(bc7_srgb_vk, 8, 8, &mips, 0);

        let decoded = decode_ktx2(&ktx_bytes, Some("test_bc7.ktx2".to_string())).unwrap();
        assert_eq!(decoded.width, 8);
        assert_eq!(decoded.height, 8);
        assert_eq!(decoded.mip_levels, 3);
        assert_eq!(decoded.format, TextureFormat::Bc7RgbaUnormSrgb);
        assert_eq!(decoded.subresources.len(), 3);
        assert_eq!(decoded.subresources[0].data.len(), 64);
        assert_eq!(decoded.subresources[1].data.len(), 16);
        assert_eq!(decoded.subresources[2].data.len(), 16);

        // Basis Universal (vkFormat = 0 / UNDEFINED) should return UnsupportedCompression when feature is off.
        let basis_ktx = build_synthetic_ktx2(0, 4, 4, &[vec![0u8; 16]], 1);
        let err = decode_ktx2(&basis_ktx, None).unwrap_err();
        assert!(matches!(err, AssetError::UnsupportedCompression(_)));
    }

    #[test]
    fn headless_vulkan_uploads_bc7_ktx2_and_hot_reloads_in_place_preserving_bindless_slot() {
        use replicant_gfx::{
            GraphicsConfig, GraphicsEngine, MaterialRegistry, MeshRegistry, PipelineRegistry,
            SamplerCache, ShaderLibrary, TextureFormat, TextureRegistry, VertexLayoutRegistry,
        };

        let config = GraphicsConfig {
            application_name: "replicant_assets_ktx2_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        };
        let Ok(mut engine) = GraphicsEngine::new(config) else {
            return;
        };

        let bc_supported = engine.texture_compression_caps().bc;
        // Use BC7 sRGB when supported by the adapter, otherwise RGBA8 sRGB.
        let (vk_fmt, expected_fmt, mips_v1, mips_v2) = if bc_supported {
            (
                146u32, // VK_FORMAT_BC7_SRGB_BLOCK
                TextureFormat::Bc7RgbaUnormSrgb,
                vec![vec![0x11u8; 64], vec![0x22u8; 16]],
                vec![vec![0x33u8; 16]], // 4x4 on reload!
            )
        } else {
            (
                43u32, // VK_FORMAT_R8G8B8A8_SRGB
                TextureFormat::Rgba8UnormSrgb,
                vec![vec![0x11u8; 8 * 8 * 4], vec![0x22u8; 4 * 4 * 4]],
                vec![vec![0x33u8; 4 * 4 * 4]],
            )
        };

        let ktx_v1 = build_synthetic_ktx2(vk_fmt, 8, 8, &mips_v1, 0);
        let ktx_v2 = build_synthetic_ktx2(vk_fmt, 4, 4, &mips_v2, 0);

        let mem_base = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("textures/albedo.ktx2", ktx_v1)
                .unwrap(),
        );
        let fs = FileSystem::new();
        fs.mount(StorageDomain::Assets, 0, mem_base);

        let mut textures = TextureRegistry::new();
        let mut meshes = MeshRegistry::new();
        let mut materials = MaterialRegistry::new();
        let mut pipelines = PipelineRegistry::new();
        let mut shaders = ShaderLibrary::new();
        let mut samplers = SamplerCache::new();
        let layouts = VertexLayoutRegistry::new();

        let mut server = AssetServer::new_inline();
        server.register_loader(TextureAssetLoader::new());

        let tex_handle = server.load_str::<TextureAsset>("textures/albedo.ktx2").unwrap();

        let pump_gpu = |server: &mut AssetServer,
                        fs: &FileSystem,
                        engine: &mut GraphicsEngine,
                        textures: &mut TextureRegistry,
                        meshes: &mut MeshRegistry,
                        materials: &mut MaterialRegistry,
                        pipelines: &mut PipelineRegistry,
                        shaders: &mut ShaderLibrary,
                        samplers: &mut SamplerCache| {
            let mut io_events = IoEvents::new();
            fs.poll_completions(&mut io_events);
            server.update(fs, &io_events.completions);
            let mut ctx = GpuUploadContext::new(
                engine, textures, meshes, materials, pipelines, shaders, samplers, &layouts,
            );
            server.commit_gpu(fs, &mut ctx);
        };

        for _ in 0..3 {
            pump_gpu(
                &mut server,
                &fs,
                &mut engine,
                &mut textures,
                &mut meshes,
                &mut materials,
                &mut pipelines,
                &mut shaders,
                &mut samplers,
            );
        }

        let v1 = *server
            .get(tex_handle.id())
            .unwrap_or_else(|| panic!("expected Loaded, got {:?}", server.state(tex_handle.id())));
        assert_eq!(v1.width, 8);
        assert_eq!(v1.height, 8);
        assert_eq!(v1.mip_levels, 2);
        assert_eq!(v1.format, expected_fmt);
        assert!(v1.bindless_index.is_valid());

        // Hot-reload with a 4x4 texture via higher-priority mount -> must preserve TextureHandle & BindlessTextureIndex!
        let mem_patch = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("textures/albedo.ktx2", ktx_v2)
                .unwrap(),
        );
        fs.mount(StorageDomain::Assets, 10, mem_patch);
        server.reload(tex_handle.id());

        for _ in 0..3 {
            pump_gpu(
                &mut server,
                &fs,
                &mut engine,
                &mut textures,
                &mut meshes,
                &mut materials,
                &mut pipelines,
                &mut shaders,
                &mut samplers,
            );
        }

        let v2 = *server.get(tex_handle.id()).unwrap();
        assert_eq!(v2.handle, v1.handle);
        assert_eq!(v2.bindless_index, v1.bindless_index);
        assert_eq!(v2.width, 4);
        assert_eq!(v2.height, 4);
        assert_eq!(v2.mip_levels, 1);

        // Drop handle -> GC retires GPU texture cleanly.
        drop(tex_handle);
        pump_gpu(
            &mut server,
            &fs,
            &mut engine,
            &mut textures,
            &mut meshes,
            &mut materials,
            &mut pipelines,
            &mut shaders,
            &mut samplers,
        );
        assert!(textures.is_empty());
        engine.wait_idle().unwrap();
    }

    #[test]
    fn memory_backend_file_change_events_drive_hot_reload_end_to_end() {
        use replicant_io::FileChangeEvents;

        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("docs/live.txt", b"initial".to_vec())
                .unwrap(),
        );
        let fs = FileSystem::new();
        fs.mount(StorageDomain::Assets, 0, mem.clone());

        let mut server = AssetServer::new_inline();
        server.register_loader(TextLoader);

        let handle = server.load_str::<TextAsset>("docs/live.txt").unwrap();
        let mut io_events = IoEvents::new();
        let mut change_events = FileChangeEvents::new();

        for _ in 0..3 {
            fs.poll_completions(&mut io_events);
            server.update(&fs, &io_events.completions);
            let mut ctx = GpuUploadContext::cpu_only();
            server.commit_gpu(&fs, &mut ctx);
        }
        assert_eq!(server.get(handle.id()).unwrap().content, "initial");
        let epoch_v1 = server.epoch(handle.id()).unwrap();

        // Simulate an external edit via MemoryBackend::write_and_notify.
        mem.write_and_notify("docs/live.txt", b"hot_reloaded_v2".to_vec())
            .unwrap();
        assert_eq!(fs.poll_file_changes(&mut change_events), 1);
        for ev in &change_events.changes {
            server.notify_file_changed(&VfsUri::new(ev.domain, ev.path.clone()));
        }

        for _ in 0..3 {
            fs.poll_completions(&mut io_events);
            server.update(&fs, &io_events.completions);
            let mut ctx = GpuUploadContext::cpu_only();
            server.commit_gpu(&fs, &mut ctx);
        }

        assert_eq!(server.get(handle.id()).unwrap().content, "hot_reloaded_v2");
        assert!(server.epoch(handle.id()).unwrap() > epoch_v1);
    }

    #[cfg(feature = "hot-reload")]
    #[test]
    fn slang_hot_reload_cascades_include_invalidates_pso_and_preserves_live_on_compile_error() {
        use replicant_gfx::{
            DrawPhase, DrawPhaseMask, GraphicsConfig, GraphicsEngine, MaterialDesc,
            MaterialRegistry, MaterialResolver, MeshRegistry, PhaseTargetTable, PipelineRegistry,
            SamplerCache, ShaderLibrary, ShaderProgramDesc, TextureFormat, TextureRegistry,
            VertexLayoutRegistry, builtin_shaders,
        };
        use replicant_rhi::{ShaderReflectionLayout, ShaderStage};
        use replicant_io::FileChangeEvents;

        // Verify import/#include parser first.
        let parsed = parse_slang_dependencies(
            "import bindless;\n#include \"common/math.slang\"\n// import ignored;\n",
        );
        assert_eq!(parsed, vec!["bindless.slang", "common/math.slang"]);

        let config = GraphicsConfig {
            application_name: "replicant_slang_hot_reload_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        };
        let Ok(mut engine) = GraphicsEngine::new(config) else {
            return;
        };

        // Shared Slang module imported by fragment shader.
        let common_v1 = r#"
module common_color;
public float4 tint_color() { return float4(1.0, 0.0, 0.0, 1.0); }
"#;
        let common_v2 = r#"
module common_color;
public float4 tint_color() { return float4(0.0, 1.0, 0.0, 1.0); }
"#;
        let frag_src = r#"
import common_color;
[shader("fragment")]
float4 fs_main() : SV_Target {
    return tint_color();
}
"#;
        let broken_frag_src = r#"
import common_color;
[shader("fragment")]
float4 fs_main() : SV_Target {
    return THIS_DOES_NOT_COMPILE;
}
"#;

        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("shaders/common_color.slang", common_v1.as_bytes().to_vec())
                .unwrap()
                .with_file("shaders/test_tint.slang", frag_src.as_bytes().to_vec())
                .unwrap(),
        );
        let fs = FileSystem::new();
        fs.mount(StorageDomain::Assets, 0, mem.clone());

        let mut textures = TextureRegistry::new();
        let mut meshes = MeshRegistry::new();
        let mut materials = MaterialRegistry::new();
        let mut pipelines = PipelineRegistry::new();
        let mut shaders = ShaderLibrary::new();
        let mut samplers = SamplerCache::new();
        let mut layouts = VertexLayoutRegistry::new();

        let layout_hash = layouts.register_instanced_mesh_default();
        let targets = PhaseTargetTable::for_viewport(TextureFormat::Rgba8Unorm, None);
        let vs_id = shaders.register(builtin_shaders::mesh_unlit_vs());
        let fs_id = shaders.register(builtin_shaders::mesh_unlit_fs());
        let prog_id = pipelines.register_program(ShaderProgramDesc {
            label: Some("hot_reload_test_prog".to_string()),
            vertex: vs_id,
            fragment: Some(fs_id),
            depth_vertex: None,
            push_constant_bytes: 0,
        });
        let mat_id = materials.create_material(
            MaterialDesc::new(prog_id).with_phases(DrawPhaseMask::OPAQUE),
        );
        materials
            .prepare_material_for_layout(
                mat_id,
                layout_hash,
                &mut engine,
                &mut pipelines,
                &mut shaders,
                &layouts,
                &targets,
            )
            .unwrap();
        let initial_mat_epoch = materials.material_epoch(mat_id).unwrap();

        let shader_path = AssetPath::parse("shaders/test_tint.slang#fs_main").unwrap();
        let mut loader = SlangShaderLoader::new();
        loader.register_entry(
            shader_path.clone(),
            SlangShaderEntryConfig::new(
                "test_tint_fs",
                "fs_main",
                ShaderStage::Fragment,
                ShaderReflectionLayout {
                    push_constant_bytes: 0,
                    bind_group_count: 1,
                },
            )
            .with_target_shader_id(fs_id)
            .with_rebake_context(vec![layout_hash], targets.clone()),
        );

        let mut server = AssetServer::new_inline();
        server.register_loader(loader);
        let shader_handle = server.load::<SlangShaderAsset>(shader_path);

        let mut io_events = IoEvents::new();
        let mut change_events = FileChangeEvents::new();

        let mut pump = |server: &mut AssetServer,
                        engine: &mut GraphicsEngine,
                        textures: &mut TextureRegistry,
                        meshes: &mut MeshRegistry,
                        materials: &mut MaterialRegistry,
                        pipelines: &mut PipelineRegistry,
                        shaders: &mut ShaderLibrary,
                        samplers: &mut SamplerCache| {
            for _ in 0..4 {
                fs.poll_completions(&mut io_events);
                server.update(&fs, &io_events.completions);
                let mut ctx = GpuUploadContext::new(
                    engine, textures, meshes, materials, pipelines, shaders, samplers, &layouts,
                );
                server.commit_gpu(&fs, &mut ctx);
            }
        };

        pump(
            &mut server,
            &mut engine,
            &mut textures,
            &mut meshes,
            &mut materials,
            &mut pipelines,
            &mut shaders,
            &mut samplers,
        );

        // If slangc is not installed on this host, skip live compilation assertions cleanly.
        if let Some(LoadState::Failed(AssetError::Decode(msg))) = server.state(shader_handle.id())
            && msg.contains("failed to invoke slangc")
        {
            pipelines.invalidate_all(&mut engine).unwrap();
            shaders.retire_all(&mut engine).unwrap();
            engine.wait_idle().unwrap();
            return;
        }

        assert_eq!(server.state(shader_handle.id()), Some(&LoadState::Loaded));
        let epoch_after_v1 = materials.material_epoch(mat_id).unwrap();
        assert!(epoch_after_v1 > initial_mat_epoch);
        let pso_v1 = materials
            .resolve_material(mat_id, DrawPhase::Opaque, layout_hash)
            .unwrap()
            .pipeline;

        // 1. Edit imported `common_color.slang` -> must cascade reload to `test_tint.slang`,
        //    invalidate & re-bake the material PSO, and bump material epoch.
        mem.write_and_notify("shaders/common_color.slang", common_v2.as_bytes().to_vec())
            .unwrap();
        assert_eq!(fs.poll_file_changes(&mut change_events), 1);
        for ev in &change_events.changes {
            server.notify_file_changed(&VfsUri::new(ev.domain, ev.path.clone()));
        }
        pump(
            &mut server,
            &mut engine,
            &mut textures,
            &mut meshes,
            &mut materials,
            &mut pipelines,
            &mut shaders,
            &mut samplers,
        );

        let epoch_after_v2 = materials.material_epoch(mat_id).unwrap();
        assert!(epoch_after_v2 > epoch_after_v1);
        let pso_v2 = materials
            .resolve_material(mat_id, DrawPhase::Opaque, layout_hash)
            .unwrap()
            .pipeline;
        assert_ne!(pso_v1, pso_v2);

        // 2. Write broken Slang syntax -> must emit AssetEvent::Failed while keeping live PSO intact!
        let _ = server.drain_events::<SlangShaderAsset>();
        mem.write_and_notify("shaders/test_tint.slang", broken_frag_src.as_bytes().to_vec())
            .unwrap();
        assert_eq!(fs.poll_file_changes(&mut change_events), 1);
        for ev in &change_events.changes {
            server.notify_file_changed(&VfsUri::new(ev.domain, ev.path.clone()));
        }
        pump(
            &mut server,
            &mut engine,
            &mut textures,
            &mut meshes,
            &mut materials,
            &mut pipelines,
            &mut shaders,
            &mut samplers,
        );

        let failed_events = server.drain_events::<SlangShaderAsset>();
        assert!(failed_events.iter().any(|e| matches!(e, AssetEvent::Failed { .. })));
        // Live shader asset and compiled PSO v2 must still be intact!
        assert!(server.get(shader_handle.id()).is_some());
        assert_eq!(
            materials
                .resolve_material(mat_id, DrawPhase::Opaque, layout_hash)
                .unwrap()
                .pipeline,
            pso_v2
        );

        pipelines.invalidate_all(&mut engine).unwrap();
        shaders.retire_all(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn load_progress_tracks_batch_and_resets_when_idle() {
        let backend = Arc::new(MemoryBackend::new());
        backend.insert_file(VfsPath::new("a.txt").unwrap(), b"alpha".to_vec());
        backend.insert_file(VfsPath::new("b.txt").unwrap(), b"beta".to_vec());
        backend.insert_file(VfsPath::new("c.txt").unwrap(), b"gamma".to_vec());
        let fs = FileSystem::new();
        fs.mount(StorageDomain::Assets, 0, backend);

        let mut server = AssetServer::with_config(AssetServerConfig {
            execution_mode: AssetExecutionMode::Inline,
            max_uploads_per_frame: 1,
        });
        server.register_loader(TextLoader);

        // Idle initially.
        let p0 = server.load_progress();
        assert!(!p0.is_loading());
        assert_eq!(p0.pending, 0);
        assert_eq!(p0.completed, 0);
        assert_eq!(p0.total, 0);
        assert_eq!(p0.fraction(), 1.0);

        // Queue two assets; visible immediately before update().
        let _ha = server.load_str::<TextAsset>("a.txt").unwrap();
        let _hb = server.load_str::<TextAsset>("b.txt").unwrap();
        let p1 = server.load_progress();
        assert!(p1.is_loading());
        assert_eq!(p1.pending, 2);
        assert_eq!(p1.completed, 0);
        assert_eq!(p1.total, 2);

        // Drain commands and complete I/O + inline decode (no GPU commit yet).
        let mut io_events = IoEvents::default();
        server.update(&fs, &[]);
        let _ = fs.poll_completions(&mut io_events);
        server.update(&fs, &io_events.completions);

        let p2 = server.load_progress();
        assert!(p2.is_loading());
        assert_eq!(p2.pending, 2);
        assert_eq!(p2.completed, 0);
        assert_eq!(p2.total, 2);

        // Commit 1 of 2 (max_uploads_per_frame = 1).
        let mut ctx = GpuUploadContext::cpu_only();
        server.commit_gpu(&fs, &mut ctx);
        let p3 = server.load_progress();
        assert!(p3.is_loading());
        assert_eq!(p3.pending, 1);
        assert_eq!(p3.completed, 1);
        assert_eq!(p3.total, 2);
        assert!((p3.fraction() - 0.5).abs() < f32::EPSILON);

        // Queue a third asset mid-batch.
        let _hc = server.load_str::<TextAsset>("c.txt").unwrap();
        let p4 = server.load_progress();
        assert_eq!(p4.pending, 2);
        assert_eq!(p4.completed, 1);
        assert_eq!(p4.total, 3);

        // Finish remaining two assets.
        server.commit_gpu(&fs, &mut ctx);
        server.update(&fs, &[]);
        io_events.completions.clear();
        let _ = fs.poll_completions(&mut io_events);
        server.update(&fs, &io_events.completions);
        server.commit_gpu(&fs, &mut ctx);

        // Idle again and batch counters reset.
        let p_done = server.load_progress();
        assert!(!p_done.is_loading());
        assert_eq!(p_done.pending, 0);
        assert_eq!(p_done.completed, 0);
        assert_eq!(p_done.total, 0);
    }
}
