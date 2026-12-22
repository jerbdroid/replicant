//! Asynchronous glTF 2.0 / GLB loader for Replicant.
//!
//! Built on Replicant's split-thread architecture:
//! - All file reads flow through [`replicant_io::FileSystem`] (zero blocking OS I/O).
//! - Mesh geometry and PNG/JPEG texture decoding run off the main thread (`GltfLoader`).
//! - GPU buffer, texture, sampler, and metallic-roughness PBR pipeline uploads happen on the
//!   main thread via [`upload_gltf_assets_system`].

pub mod asset_loader;
pub mod decode;
pub mod error;
pub mod loader;
pub mod uri;

pub use asset_loader::{DecodedGltfAsset, GltfAsset, GltfAssetLoader};

pub use decode::{
    DecodedAlphaMode, DecodedCamera, DecodedGltfScene, DecodedImage, DecodedLight, DecodedMaterial,
    DecodedMesh, DecodedMeshGroup, DecodedNode, DecodedPrimitive, DecodedScene, DecodedTexture,
    GltfCameraProjection, GltfLightKind, collect_external_dependencies, decode_gltf_scene,
    parse_gltf_document,
};
pub use error::GltfError;
pub use loader::{
    GltfAssetId, GltfAssetTag, GltfExecutionMode, GltfLoadEvent, GltfLoadState, GltfLoader,
    GltfUploadConfig, GltfUploadContext, LoadedGltf, LoadedGltfMesh, LoadedGltfPrimitive,
    poll_gltf_io_system, upload_gltf_assets_system,
};
pub use uri::{ResolvedUri, decode_base64, resolve_gltf_uri};

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::Cursor;
    use std::sync::Arc;

    use cerberus::ecs::World;
    use cerberus::events::{EventReader, EventRegistry, EventWriter};
    use cerberus::scheduler::{Res, ResMut, Schedule, TaskPool};
    use image::{ImageFormat, Rgba, RgbaImage};
    use replicant_gfx::{
        GraphicsConfig, GraphicsEngine, MaterialRegistry, MeshRegistry, TextureFormat,
        TextureRegistry,
    };
    use replicant_io::{
        BackendCaps, FileSystem, IoCompletion, IoEvents, IoPriority, MemoryBackend, StorageDomain,
        VfsPath,
    };

    use super::*;

    fn make_test_png_bytes() -> Vec<u8> {
        let mut img = RgbaImage::new(2, 2);
        img.put_pixel(0, 0, Rgba([255, 0, 0, 255]));
        img.put_pixel(1, 0, Rgba([0, 255, 0, 255]));
        img.put_pixel(0, 1, Rgba([0, 0, 255, 255]));
        img.put_pixel(1, 1, Rgba([255, 255, 255, 255]));
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        buf.into_inner()
    }

    fn make_triangle_bin() -> Vec<u8> {
        let positions: [[f32; 3]; 3] = [
            [0.0, 0.5, 0.0],
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
        ];
        let uvs: [[f32; 2]; 3] = [[0.5, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let indices: [u16; 3] = [0, 1, 2];

        let mut bin = Vec::new();
        for p in positions {
            for f in p {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        for uv in uvs {
            for f in uv {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        for idx in indices {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        // Pad to 4-byte boundary.
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        bin
    }

    fn make_test_glb() -> Vec<u8> {
        let mut bin = make_triangle_bin();
        let png_offset = bin.len();
        let png_bytes = make_test_png_bytes();
        let png_len = png_bytes.len();
        bin.extend_from_slice(&png_bytes);
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }

        let json = format!(
            r#"{{
                "asset": {{ "version": "2.0" }},
                "scene": 0,
                "scenes": [{{ "name": "main", "nodes": [0] }}],
                "nodes": [
                    {{ "name": "root", "translation": [1.0, 2.0, 3.0], "children": [1] }},
                    {{ "name": "tri_node", "mesh": 0, "camera": 0 }}
                ],
                "cameras": [{{
                    "name": "cam0",
                    "type": "perspective",
                    "perspective": {{ "yfov": 1.0, "znear": 0.1, "zfar": 50.0, "aspectRatio": 1.5 }}
                }}],
                "samplers": [{{ "magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 33071 }}],
                "images": [{{ "name": "albedo_img", "bufferView": 3, "mimeType": "image/png" }}],
                "textures": [{{ "source": 0, "sampler": 0 }}],
                "materials": [{{
                    "name": "pbr_mat",
                    "doubleSided": true,
                    "alphaMode": "MASK",
                    "alphaCutoff": 0.4,
                    "pbrMetallicRoughness": {{
                        "baseColorFactor": [0.8, 0.9, 1.0, 1.0],
                        "metallicFactor": 0.7,
                        "roughnessFactor": 0.3,
                        "baseColorTexture": {{ "index": 0 }}
                    }}
                }}],
                "meshes": [{{
                    "name": "tri_mesh",
                    "primitives": [{{
                        "attributes": {{ "POSITION": 0, "TEXCOORD_0": 1 }},
                        "indices": 2,
                        "material": 0
                    }}]
                }}],
                "accessors": [
                    {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [-0.5, -0.5, 0.0], "max": [0.5, 0.5, 0.0] }},
                    {{ "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2" }},
                    {{ "bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR" }}
                ],
                "bufferViews": [
                    {{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }},
                    {{ "buffer": 0, "byteOffset": 36, "byteLength": 24 }},
                    {{ "buffer": 0, "byteOffset": 60, "byteLength": 6 }},
                    {{ "buffer": 0, "byteOffset": {png_offset}, "byteLength": {png_len} }}
                ],
                "buffers": [{{ "byteLength": {} }}]
            }}"#,
            bin.len()
        );

        let mut json_bytes = json.into_bytes();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // "glTF"
        glb.extend_from_slice(&2u32.to_le_bytes()); // version 2
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
        glb.extend_from_slice(&bin);
        glb
    }

    fn make_external_gltf_json(bin_len: usize) -> Vec<u8> {
        format!(
            r#"{{
                "asset": {{ "version": "2.0" }},
                "scenes": [{{ "nodes": [0] }}],
                "nodes": [{{ "mesh": 0 }}],
                "images": [{{ "uri": "../textures/albedo.png" }}],
                "textures": [{{ "source": 0 }}],
                "materials": [{{
                    "pbrMetallicRoughness": {{
                        "baseColorTexture": {{ "index": 0 }}
                    }}
                }}],
                "meshes": [{{
                    "primitives": [{{
                        "attributes": {{ "POSITION": 0 }},
                        "indices": 1,
                        "material": 0
                    }}]
                }}],
                "accessors": [
                    {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [-0.5, -0.5, 0.0], "max": [0.5, 0.5, 0.0] }},
                    {{ "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }}
                ],
                "bufferViews": [
                    {{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }},
                    {{ "buffer": 0, "byteOffset": 60, "byteLength": 6 }}
                ],
                "buffers": [{{ "uri": "tri.bin", "byteLength": {bin_len} }}]
            }}"#
        )
        .into_bytes()
    }

    #[test]
    fn decodes_embedded_glb_with_png_normals_materials_camera_and_hierarchy() {
        let glb = make_test_glb();
        let path = VfsPath::new("models/tri.glb").unwrap();
        let decoded = decode_gltf_scene(&glb, &path, &HashMap::new()).unwrap();

        assert_eq!(decoded.images.len(), 1);
        assert_eq!(decoded.images[0].width, 2);
        assert_eq!(decoded.images[0].height, 2);
        assert_eq!(decoded.images[0].format, TextureFormat::Rgba8UnormSrgb);
        assert_eq!(&decoded.images[0].pixels[0..4], &[255, 0, 0, 255]);

        assert_eq!(decoded.samplers.len(), 1);
        assert_eq!(decoded.materials.len(), 1);
        assert!(decoded.materials[0].double_sided);
        assert_eq!(
            decoded.materials[0].alpha_mode,
            DecodedAlphaMode::Mask { cutoff: 0.4 }
        );
        assert_eq!(decoded.materials[0].base_color_texture, Some(0));

        assert_eq!(decoded.meshes.len(), 1);
        let group = &decoded.meshes[0].groups[0];
        assert_eq!(group.mesh_data.vertex_count(), 3);
        assert_eq!(group.mesh_data.index_count(), 3);
        // Flat normal generated for CCW triangle in XY plane points along +Z.
        assert!((group.mesh_data.vertices[0].normal[2] - 1.0).abs() < 1e-4);

        assert_eq!(decoded.cameras.len(), 1);
        assert_eq!(decoded.nodes.len(), 2);
        assert_eq!(decoded.nodes[0].children, vec![1]);
        assert_eq!(decoded.default_scene, Some(0));
    }

    #[test]
    fn loader_fans_out_external_gltf_dependencies_via_vfs_and_supports_cancellation() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<GltfLoader>();
        assert_send_sync::<GltfLoadEvent>();

        let bin = make_triangle_bin();
        let gltf_json = make_external_gltf_json(bin.len());
        let png = make_test_png_bytes();

        let mem = Arc::new(
            MemoryBackend::new_manual_step(BackendCaps::READ_ONLY)
                .with_file("models/tri.gltf", gltf_json)
                .unwrap()
                .with_file("models/tri.bin", bin)
                .unwrap()
                .with_file("textures/albedo.png", png)
                .unwrap(),
        );
        let fs = FileSystem::new();
        fs.mount(StorageDomain::Assets, 0, mem.clone());

        let mut loader = GltfLoader::new_inline();
        let id = loader.load(
            &fs,
            StorageDomain::Assets,
            VfsPath::new("models/tri.gltf").unwrap(),
            IoPriority::Streaming,
        );
        let cancelled_id = loader.load(
            &fs,
            StorageDomain::Assets,
            VfsPath::new("models/tri.gltf").unwrap(),
            IoPriority::Background,
        );
        loader.cancel(&fs, cancelled_id);

        // Step 1: root .gltf completes -> loader fans out tri.bin and textures/albedo.png.
        mem.step_all();
        let mut io_events = IoEvents::new();
        fs.poll_completions(&mut io_events);
        for c in &io_events.completions {
            loader.handle_io_completion(&fs, c);
        }
        assert_eq!(loader.state(id), Some(GltfLoadState::Pending));
        assert!(matches!(
            loader.state(cancelled_id),
            Some(GltfLoadState::Failed(GltfError::Io(
                replicant_io::IoError::Cancelled
            )))
        ));
        assert_eq!(mem.pending_count(), 2);

        // Step 2: external dependencies complete -> inline decode finishes and queues ready result.
        mem.step_all();
        fs.poll_completions(&mut io_events);
        for c in &io_events.completions {
            loader.handle_io_completion(&fs, c);
        }
        assert_eq!(loader.state(id), Some(GltfLoadState::Pending));
    }

    #[test]
    fn headless_gltf_loader_schedule_uploads_glb_to_gpu_registries() {
        let config = GraphicsConfig {
            application_name: "replicant_gltf_upload_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        };
        let Ok(engine) = GraphicsEngine::new(config) else {
            return;
        };

        let upload_ctx = GltfUploadContext::for_viewport(
            TextureFormat::Rgba8Unorm,
            Some(TextureFormat::Depth32Float),
        );

        let fs = FileSystem::new();
        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("models/tri.glb", make_test_glb())
                .unwrap(),
        );
        fs.mount(StorageDomain::Assets, 0, mem);

        let mut loader = GltfLoader::new_inline();
        let asset_id = loader.load(
            &fs,
            StorageDomain::Assets,
            VfsPath::new("models/tri.glb").unwrap(),
            IoPriority::Critical,
        );

        let mut world = World::new();
        let mut events = EventRegistry::new();
        events.register::<IoCompletion>(&mut world);
        events.register::<GltfLoadEvent>(&mut world);

        world.insert_non_send_resource(engine);
        world.insert_resource(fs);
        world.insert_resource(IoEvents::new());
        world.insert_resource(loader);
        world.insert_resource(upload_ctx);
        world.insert_resource(MeshRegistry::new());
        world.insert_resource(MaterialRegistry::new());
        world.insert_resource(TextureRegistry::new());

        let loaded_events = Arc::new(std::sync::Mutex::new(Vec::<GltfLoadEvent>::new()));
        let loaded_events_sys = Arc::clone(&loaded_events);

        let pool = TaskPool::with_threads(2);
        let mut builder = Schedule::builder();
        builder.with_name("gltf_upload_test").with_pool(pool);

        let poll_io = builder.add_system(
            |fs: Res<FileSystem>,
             mut io_events: ResMut<IoEvents>,
             mut io_writer: EventWriter<IoCompletion>| {
                fs.poll_completions(&mut io_events);
                for c in io_events.completions.drain(..) {
                    io_writer.send(c);
                }
            },
        );
        let poll_gltf = builder.add_system(poll_gltf_io_system);
        let upload_gltf = builder.add_system(upload_gltf_assets_system);
        let observe = builder.add_system(move |mut reader: EventReader<GltfLoadEvent>| {
            for ev in reader.read() {
                loaded_events_sys.lock().unwrap().push(ev.clone());
            }
        });

        builder
            .before(poll_io, poll_gltf)
            .before(poll_gltf, upload_gltf)
            .before(upload_gltf, observe);

        let mut schedule = builder.build().unwrap();
        assert_eq!(schedule.main_thread_system_count(), 1);

        schedule.try_run(&mut world).unwrap();
        events.update_all(&mut world);

        let received = loaded_events.lock().unwrap();
        assert_eq!(received.len(), 1);
        assert_eq!(
            received[0],
            GltfLoadEvent::Loaded {
                id: asset_id,
                path: VfsPath::new("models/tri.glb").unwrap(),
            }
        );
        drop(received);

        {
            let loader = world.resource::<GltfLoader>().unwrap();
            assert_eq!(loader.state(asset_id), Some(GltfLoadState::Loaded));
            let loaded = loader.get(asset_id).unwrap();
            assert_eq!(loaded.owned_meshes.len(), 1);
            assert_eq!(loaded.owned_materials.len(), 1);
            assert_eq!(loaded.owned_textures.len(), 1);
            assert_eq!(loaded.meshes[0].primitives.len(), 1);
            assert_eq!(
                loaded.meshes[0].primitives[0].phases,
                replicant_gfx::DrawPhaseMask::ALPHA_MASK
            );
        }

        // Clean GPU teardown.
        let mut engine = world.remove_non_send_resource::<GraphicsEngine>().unwrap();
        let mut loader = world.remove_resource::<GltfLoader>().unwrap();
        let mut meshes = world.remove_resource::<MeshRegistry>().unwrap();
        let mut materials = world.remove_resource::<MaterialRegistry>().unwrap();
        let mut textures = world.remove_resource::<TextureRegistry>().unwrap();
        let mut upload_ctx = world.remove_resource::<GltfUploadContext>().unwrap();

        loader
            .retire_all(&mut engine, &mut meshes, &mut materials, &mut textures)
            .unwrap();
        upload_ctx.retire_all(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }

    #[test]
    fn decodes_khr_lights_punctual_extension() {
        let json = r#"{
            "asset": { "version": "2.0" },
            "extensionsUsed": ["KHR_lights_punctual"],
            "extensions": {
                "KHR_lights_punctual": {
                    "lights": [
                        {
                            "name": "sun",
                            "type": "directional",
                            "color": [1.0, 0.95, 0.85],
                            "intensity": 4.5
                        },
                        {
                            "name": "lamp",
                            "type": "point",
                            "color": [0.2, 0.6, 1.0],
                            "intensity": 12.0,
                            "range": 15.0
                        },
                        {
                            "name": "flash",
                            "type": "spot",
                            "color": [1.0, 0.3, 0.1],
                            "intensity": 25.0,
                            "range": 30.0,
                            "spot": {
                                "innerConeAngle": 0.25,
                                "outerConeAngle": 0.6
                            }
                        }
                    ]
                }
            },
            "scene": 0,
            "scenes": [{ "nodes": [0, 1, 2] }],
            "nodes": [
                { "name": "sun_node", "extensions": { "KHR_lights_punctual": { "light": 0 } } },
                { "name": "lamp_node", "translation": [1.0, 2.0, 3.0], "extensions": { "KHR_lights_punctual": { "light": 1 } } },
                { "name": "flash_node", "translation": [-2.0, 4.0, 0.0], "extensions": { "KHR_lights_punctual": { "light": 2 } } }
            ]
        }"#;

        let path = VfsPath::new("lights.gltf").unwrap();
        let decoded = decode_gltf_scene(json.as_bytes(), &path, &HashMap::new()).unwrap();
        assert_eq!(decoded.lights.len(), 3);
        assert_eq!(decoded.lights[0].name.as_deref(), Some("sun"));
        assert_eq!(decoded.lights[0].kind, GltfLightKind::Directional);
        assert!((decoded.lights[0].intensity - 4.5).abs() < 1e-5);
        assert_eq!(decoded.lights[0].range, None);

        assert_eq!(decoded.lights[1].kind, GltfLightKind::Point);
        assert_eq!(decoded.lights[1].range, Some(15.0));

        assert_eq!(
            decoded.lights[2].kind,
            GltfLightKind::Spot {
                inner_cone_angle: 0.25,
                outer_cone_angle: 0.6,
            }
        );
        assert_eq!(decoded.nodes[0].light, Some(0));
        assert_eq!(decoded.nodes[1].light, Some(1));
        assert_eq!(decoded.nodes[2].light, Some(2));
    }

    #[test]
    fn asset_server_loads_gltf_with_external_deps_and_ref_counted_gpu_retirement() {
        use replicant_assets::{AssetServer, GpuUploadContext, LoadState};
        use replicant_io::VfsUri;

        let config = GraphicsConfig {
            application_name: "replicant_gltf_asset_server_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        };
        let Ok(mut engine) = GraphicsEngine::new(config) else {
            return;
        };

        let mut upload_ctx = GltfUploadContext::for_viewport(
            TextureFormat::Rgba8Unorm,
            Some(TextureFormat::Depth32Float),
        );
        let mut meshes = MeshRegistry::new();
        let mut materials = MaterialRegistry::new();
        let mut textures = TextureRegistry::new();

        let bin = make_triangle_bin();
        let gltf_json = make_external_gltf_json(bin.len());
        let png = make_test_png_bytes();

        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("models/tri.gltf", gltf_json)
                .unwrap()
                .with_file("models/tri.bin", bin)
                .unwrap()
                .with_file("textures/albedo.png", png)
                .unwrap(),
        );
        let fs = FileSystem::new();
        fs.mount(StorageDomain::Assets, 0, mem);

        let mut server = AssetServer::new_inline();
        server.register_loader(GltfAssetLoader::new(upload_ctx.config.clone()));

        let handle = server.load_str::<GltfAsset>("models/tri.gltf").unwrap();

        let mut io_events = IoEvents::new();
        for _ in 0..4 {
            fs.poll_completions(&mut io_events);
            server.update(&fs, &io_events.completions);
            let mut gpu_ctx = GpuUploadContext::new(
                &mut engine,
                &mut textures,
                &mut meshes,
                &mut materials,
                &mut upload_ctx.pipelines,
                &mut upload_ctx.shaders,
                &mut upload_ctx.samplers,
                &upload_ctx.layouts,
            );
            server.commit_gpu(&fs, &mut gpu_ctx);
        }

        assert_eq!(server.state(handle.id()), Some(&LoadState::Loaded));
        let asset = server.get(handle.id()).unwrap();
        assert_eq!(asset.owned_meshes.len(), 1);
        assert_eq!(asset.owned_textures.len(), 1);
        assert_eq!(textures.len(), 1);
        assert_eq!(meshes.len(), 1);

        // External texture dependency is tracked in AssetGraph for hot-reload propagation.
        let tex_uri = VfsUri::parse("assets://textures/albedo.png").unwrap();
        let affected = server.notify_file_changed(&tex_uri);
        assert_eq!(affected, vec![handle.untyped_id()]);

        // Dropping the last strong handle automatically retires GPU meshes, materials, and textures.
        drop(handle);
        let mut gpu_ctx = GpuUploadContext::new(
            &mut engine,
            &mut textures,
            &mut meshes,
            &mut materials,
            &mut upload_ctx.pipelines,
            &mut upload_ctx.shaders,
            &mut upload_ctx.samplers,
            &upload_ctx.layouts,
        );
        server.commit_gpu(&fs, &mut gpu_ctx);

        assert!(textures.is_empty());
        assert!(meshes.is_empty());

        upload_ctx.retire_all(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }
}
