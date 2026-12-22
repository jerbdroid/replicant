use std::collections::{BTreeMap, HashMap};

use glam::{Quat, Vec3};
use replicant_assets::{DecodedTextureSubresource, decode_ktx2};
use replicant_gfx::{
    Aabb, AddressMode, FilterMode, MeshData, MeshVertex, MipmapMode, PrimitiveTopology,
    SamplerDesc, SubmeshRange, TextureDimension, TextureFormat,
};
use replicant_io::VfsPath;

use crate::error::GltfError;
use crate::uri::{ResolvedUri, resolve_gltf_uri};

/// Decoded image (uncompressed RGBA8 or pre-baked KTX2 BCn/ASTC multi-mip) ready for GPU upload.
#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub label: Option<String>,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub dimension: TextureDimension,
    pub mip_levels: u32,
    /// Uncompressed mip-0 RGBA8 pixels (empty when `subresources` carries pre-baked KTX2 mips).
    pub pixels: Vec<u8>,
    /// Pre-baked mip subresources (populated for KTX2 containers; empty for PNG/JPEG).
    pub subresources: Vec<DecodedTextureSubresource>,
}

/// Texture entry pairing a decoded image index with an optional sampler index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedTexture {
    pub image_index: usize,
    pub sampler_index: Option<usize>,
}

/// glTF 2.0 alpha rendering mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DecodedAlphaMode {
    Opaque,
    Mask { cutoff: f32 },
    Blend,
}

/// Decoded metallic-roughness PBR material parameters.
#[derive(Debug, Clone)]
pub struct DecodedMaterial {
    pub name: Option<String>,
    pub base_color_factor: [f32; 4],
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub emissive_factor: [f32; 3],
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub alpha_mode: DecodedAlphaMode,
    pub double_sided: bool,
    pub base_color_texture: Option<usize>,
    pub metallic_roughness_texture: Option<usize>,
    pub normal_texture: Option<usize>,
    pub occlusion_texture: Option<usize>,
    pub emissive_texture: Option<usize>,
}

/// Single submesh primitive within a [`DecodedMeshGroup`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedPrimitive {
    pub submesh: u16,
    pub material_index: Option<usize>,
    pub topology: PrimitiveTopology,
}

/// Contiguous [`MeshData`] grouping all primitives of a glTF mesh that share a [`PrimitiveTopology`].
#[derive(Debug, Clone)]
pub struct DecodedMeshGroup {
    pub mesh_data: MeshData,
    pub topology: PrimitiveTopology,
    pub primitives: Vec<DecodedPrimitive>,
}

/// Decoded glTF mesh containing one or more topology-grouped [`DecodedMeshGroup`]s.
#[derive(Debug, Clone)]
pub struct DecodedMesh {
    pub name: Option<String>,
    pub groups: Vec<DecodedMeshGroup>,
}

/// Decoded glTF camera projection parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GltfCameraProjection {
    Perspective {
        fov_y_radians: f32,
        aspect_ratio: Option<f32>,
        near: f32,
        far: Option<f32>,
    },
    Orthographic {
        xmag: f32,
        ymag: f32,
        near: f32,
        far: f32,
    },
}

/// Decoded glTF camera definition.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedCamera {
    pub name: Option<String>,
    pub projection: GltfCameraProjection,
}

/// Decoded `KHR_lights_punctual` light kind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GltfLightKind {
    Directional,
    Point,
    Spot {
        inner_cone_angle: f32,
        outer_cone_angle: f32,
    },
}

/// Decoded `KHR_lights_punctual` light definition.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedLight {
    pub name: Option<String>,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: Option<f32>,
    pub kind: GltfLightKind,
}

/// Decoded glTF scene graph node.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedNode {
    pub name: Option<String>,
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub children: Vec<usize>,
    pub mesh: Option<usize>,
    pub camera: Option<usize>,
    pub light: Option<usize>,
}

/// Decoded glTF scene listing its root node indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedScene {
    pub name: Option<String>,
    pub roots: Vec<usize>,
}

/// Complete CPU-decoded glTF 2.0 / GLB scene ready for main-thread GPU upload.
#[derive(Debug, Clone)]
pub struct DecodedGltfScene {
    pub images: Vec<DecodedImage>,
    pub samplers: Vec<SamplerDesc>,
    pub textures: Vec<DecodedTexture>,
    pub materials: Vec<DecodedMaterial>,
    pub meshes: Vec<DecodedMesh>,
    pub cameras: Vec<DecodedCamera>,
    pub lights: Vec<DecodedLight>,
    pub nodes: Vec<DecodedNode>,
    pub scenes: Vec<DecodedScene>,
    pub default_scene: Option<usize>,
}

/// Parses a `.glb` or `.gltf` root payload into a [`gltf::Gltf`] document without performing I/O.
pub fn parse_gltf_document(bytes: &[u8]) -> Result<gltf::Gltf, GltfError> {
    gltf::Gltf::from_slice(bytes).map_err(|err| GltfError::Parse(err.to_string()))
}

/// Collects all unique external [`VfsPath`] dependencies (buffers and images) referenced by `doc`.
pub fn collect_external_dependencies(
    doc: &gltf::Gltf,
    base_file: &VfsPath,
) -> Result<Vec<VfsPath>, GltfError> {
    let mut deps = Vec::new();

    for buffer in doc.buffers() {
        if let gltf::buffer::Source::Uri(uri) = buffer.source()
            && let ResolvedUri::Vfs(path) = resolve_gltf_uri(base_file, uri)?
            && !deps.contains(&path)
        {
            deps.push(path);
        }
    }

    for image in doc.images() {
        if let gltf::image::Source::Uri { uri, .. } = image.source()
            && let ResolvedUri::Vfs(path) = resolve_gltf_uri(base_file, uri)?
            && !deps.contains(&path)
        {
            deps.push(path);
        }
    }

    Ok(deps)
}

/// Decodes a complete glTF 2.0 / GLB document and its resolved external buffers/images on CPU
/// worker threads into a [`DecodedGltfScene`].
pub fn decode_gltf_scene(
    root_bytes: &[u8],
    base_file: &VfsPath,
    external_files: &HashMap<VfsPath, Vec<u8>>,
) -> Result<DecodedGltfScene, GltfError> {
    let gltf_doc = parse_gltf_document(root_bytes)?;
    let buffers = resolve_buffers(&gltf_doc, base_file, external_files)?;

    // 1. Samplers
    let samplers: Vec<SamplerDesc> = gltf_doc.samplers().map(convert_sampler).collect();

    // 2. Determine color space (sRGB vs Linear) per texture slot so images decode with the
    //    exact TextureFormat needed by PBR sampling.
    let mut srgb_textures = vec![false; gltf_doc.textures().len()];
    for mat in gltf_doc.materials() {
        if let Some(info) = mat.pbr_metallic_roughness().base_color_texture() {
            srgb_textures[info.texture().index()] = true;
        }
        if let Some(info) = mat.emissive_texture() {
            srgb_textures[info.texture().index()] = true;
        }
    }

    // Cache decoded images keyed by (gltf_image_index, is_srgb) to avoid redundant PNG/JPEG decodes.
    let mut image_cache: HashMap<(usize, bool), usize> = HashMap::new();
    let mut images: Vec<DecodedImage> = Vec::new();
    let mut textures: Vec<DecodedTexture> = Vec::with_capacity(gltf_doc.textures().len());

    for tex in gltf_doc.textures() {
        let is_srgb = srgb_textures[tex.index()];
        let gltf_img = tex.source();
        let cache_key = (gltf_img.index(), is_srgb);

        let image_index = if let Some(&existing) = image_cache.get(&cache_key) {
            existing
        } else {
            let decoded = decode_image(&gltf_img, is_srgb, base_file, &buffers, external_files)?;
            let idx = images.len();
            images.push(decoded);
            image_cache.insert(cache_key, idx);
            idx
        };

        textures.push(DecodedTexture {
            image_index,
            sampler_index: tex.sampler().index(),
        });
    }

    // 3. Materials
    let materials: Vec<DecodedMaterial> = gltf_doc
        .materials()
        .map(|mat| {
            let pbr = mat.pbr_metallic_roughness();
            let alpha_mode = match mat.alpha_mode() {
                gltf::material::AlphaMode::Opaque => DecodedAlphaMode::Opaque,
                gltf::material::AlphaMode::Mask => DecodedAlphaMode::Mask {
                    cutoff: mat.alpha_cutoff().unwrap_or(0.5),
                },
                gltf::material::AlphaMode::Blend => DecodedAlphaMode::Blend,
            };
            DecodedMaterial {
                name: mat.name().map(ToOwned::to_owned),
                base_color_factor: pbr.base_color_factor(),
                metallic_factor: pbr.metallic_factor(),
                roughness_factor: pbr.roughness_factor(),
                emissive_factor: mat.emissive_factor(),
                normal_scale: mat.normal_texture().map_or(1.0, |n| n.scale()),
                occlusion_strength: mat.occlusion_texture().map_or(1.0, |o| o.strength()),
                alpha_mode,
                double_sided: mat.double_sided(),
                base_color_texture: pbr.base_color_texture().map(|t| t.texture().index()),
                metallic_roughness_texture: pbr
                    .metallic_roughness_texture()
                    .map(|t| t.texture().index()),
                normal_texture: mat.normal_texture().map(|t| t.texture().index()),
                occlusion_texture: mat.occlusion_texture().map(|t| t.texture().index()),
                emissive_texture: mat.emissive_texture().map(|t| t.texture().index()),
            }
        })
        .collect();

    // 4. Meshes
    let mut meshes = Vec::with_capacity(gltf_doc.meshes().len());
    for mesh in gltf_doc.meshes() {
        meshes.push(decode_mesh(&mesh, &buffers)?);
    }

    // 5. Cameras
    let cameras: Vec<DecodedCamera> = gltf_doc
        .cameras()
        .map(|cam| {
            let projection = match cam.projection() {
                gltf::camera::Projection::Perspective(p) => GltfCameraProjection::Perspective {
                    fov_y_radians: p.yfov(),
                    aspect_ratio: p.aspect_ratio(),
                    near: p.znear(),
                    far: p.zfar(),
                },
                gltf::camera::Projection::Orthographic(o) => GltfCameraProjection::Orthographic {
                    xmag: o.xmag(),
                    ymag: o.ymag(),
                    near: o.znear(),
                    far: o.zfar(),
                },
            };
            DecodedCamera {
                name: cam.name().map(ToOwned::to_owned),
                projection,
            }
        })
        .collect();

    // 6. Lights (KHR_lights_punctual)
    let lights: Vec<DecodedLight> = gltf_doc
        .lights()
        .map(|iter| {
            iter.map(|light| {
                let kind = match light.kind() {
                    gltf::khr_lights_punctual::Kind::Directional => GltfLightKind::Directional,
                    gltf::khr_lights_punctual::Kind::Point => GltfLightKind::Point,
                    gltf::khr_lights_punctual::Kind::Spot {
                        inner_cone_angle,
                        outer_cone_angle,
                    } => GltfLightKind::Spot {
                        inner_cone_angle,
                        outer_cone_angle,
                    },
                };
                DecodedLight {
                    name: light.name().map(ToOwned::to_owned),
                    color: light.color(),
                    intensity: light.intensity(),
                    range: light.range(),
                    kind,
                }
            })
            .collect()
        })
        .unwrap_or_default();

    // 7. Nodes
    let nodes: Vec<DecodedNode> = gltf_doc
        .nodes()
        .map(|node| {
            let (t, r, s) = node.transform().decomposed();
            DecodedNode {
                name: node.name().map(ToOwned::to_owned),
                translation: Vec3::from_array(t),
                rotation: Quat::from_xyzw(r[0], r[1], r[2], r[3]).normalize(),
                scale: Vec3::from_array(s),
                children: node.children().map(|c| c.index()).collect(),
                mesh: node.mesh().map(|m| m.index()),
                camera: node.camera().map(|c| c.index()),
                light: node.light().map(|l| l.index()),
            }
        })
        .collect();

    // 8. Scenes
    let scenes: Vec<DecodedScene> = gltf_doc
        .scenes()
        .map(|scene| DecodedScene {
            name: scene.name().map(ToOwned::to_owned),
            roots: scene.nodes().map(|n| n.index()).collect(),
        })
        .collect();

    let default_scene = gltf_doc
        .default_scene()
        .map(|s| s.index())
        .or_else(|| (!scenes.is_empty()).then_some(0));

    Ok(DecodedGltfScene {
        images,
        samplers,
        textures,
        materials,
        meshes,
        cameras,
        lights,
        nodes,
        scenes,
        default_scene,
    })
}

fn resolve_buffers(
    doc: &gltf::Gltf,
    base_file: &VfsPath,
    external_files: &HashMap<VfsPath, Vec<u8>>,
) -> Result<Vec<Vec<u8>>, GltfError> {
    let mut buffers = Vec::with_capacity(doc.buffers().len());
    for buffer in doc.buffers() {
        let data = match buffer.source() {
            gltf::buffer::Source::Bin => doc
                .blob
                .as_ref()
                .ok_or_else(|| GltfError::Parse("GLB missing binary chunk".to_string()))?
                .clone(),
            gltf::buffer::Source::Uri(uri) => match resolve_gltf_uri(base_file, uri)? {
                ResolvedUri::Data { bytes, .. } => bytes,
                ResolvedUri::Vfs(path) => external_files
                    .get(&path)
                    .ok_or_else(|| {
                        GltfError::Parse(format!("missing resolved external buffer '{path}'"))
                    })?
                    .clone(),
            },
        };
        if data.len() < buffer.length() {
            return Err(GltfError::Parse(format!(
                "glTF buffer {} shorter than declared length ({} < {})",
                buffer.index(),
                data.len(),
                buffer.length()
            )));
        }
        buffers.push(data);
    }
    Ok(buffers)
}

fn decode_image(
    gltf_img: &gltf::Image<'_>,
    is_srgb: bool,
    base_file: &VfsPath,
    buffers: &[Vec<u8>],
    external_files: &HashMap<VfsPath, Vec<u8>>,
) -> Result<DecodedImage, GltfError> {
    let raw_bytes: &[u8] = match gltf_img.source() {
        gltf::image::Source::View { view, .. } => {
            let buf = buffers.get(view.buffer().index()).ok_or_else(|| {
                GltfError::Parse(format!(
                    "image {} references out-of-range buffer {}",
                    gltf_img.index(),
                    view.buffer().index()
                ))
            })?;
            let start = view.offset();
            let end = start.saturating_add(view.length());
            buf.get(start..end).ok_or_else(|| {
                GltfError::Parse(format!(
                    "image {} bufferView ({start}..{end}) out of bounds",
                    gltf_img.index()
                ))
            })?
        }
        gltf::image::Source::Uri { uri, .. } => match resolve_gltf_uri(base_file, uri)? {
            ResolvedUri::Data { bytes, .. } => {
                return decode_image_bytes(
                    &bytes,
                    gltf_img.name().map(ToOwned::to_owned),
                    is_srgb,
                );
            }
            ResolvedUri::Vfs(path) => external_files.get(&path).ok_or_else(|| {
                GltfError::Parse(format!("missing resolved external image '{path}'"))
            })?,
        },
    };

    decode_image_bytes(
        raw_bytes,
        gltf_img.name().map(ToOwned::to_owned),
        is_srgb,
    )
}

fn decode_image_bytes(
    bytes: &[u8],
    label: Option<String>,
    is_srgb: bool,
) -> Result<DecodedImage, GltfError> {
    if bytes.starts_with(b"\xABKTX 20\xBB\r\n\x1A\n") {
        let decoded = decode_ktx2(bytes, label)
            .map_err(|err| GltfError::ImageDecode(err.to_string()))?;
        return Ok(DecodedImage {
            label: decoded.label,
            width: decoded.width,
            height: decoded.height,
            format: decoded.format,
            dimension: decoded.dimension,
            mip_levels: decoded.mip_levels,
            pixels: Vec::new(),
            subresources: decoded.subresources,
        });
    }

    let dyn_img = image::load_from_memory(bytes)
        .map_err(|err| GltfError::ImageDecode(format!("failed to decode image: {err}")))?;
    let rgba = dyn_img.to_rgba8();
    let (width, height) = rgba.dimensions();
    let format = if is_srgb {
        TextureFormat::Rgba8UnormSrgb
    } else {
        TextureFormat::Rgba8Unorm
    };
    Ok(DecodedImage {
        label,
        width,
        height,
        format,
        dimension: TextureDimension::D2,
        mip_levels: 1,
        pixels: rgba.into_raw(),
        subresources: Vec::new(),
    })
}

fn convert_sampler(sampler: gltf::texture::Sampler<'_>) -> SamplerDesc {
    use gltf::texture::{MagFilter, MinFilter, WrappingMode};

    let mag_filter = match sampler.mag_filter() {
        Some(MagFilter::Nearest) => FilterMode::Nearest,
        Some(MagFilter::Linear) | None => FilterMode::Linear,
    };

    let (min_filter, mipmap_mode) = match sampler.min_filter() {
        Some(MinFilter::Nearest) | Some(MinFilter::NearestMipmapNearest) => {
            (FilterMode::Nearest, MipmapMode::Nearest)
        }
        Some(MinFilter::NearestMipmapLinear) => (FilterMode::Nearest, MipmapMode::Linear),
        Some(MinFilter::Linear) | Some(MinFilter::LinearMipmapNearest) => {
            (FilterMode::Linear, MipmapMode::Nearest)
        }
        Some(MinFilter::LinearMipmapLinear) | None => (FilterMode::Linear, MipmapMode::Linear),
    };

    let map_wrap = |w: WrappingMode| match w {
        WrappingMode::ClampToEdge => AddressMode::ClampToEdge,
        WrappingMode::MirroredRepeat => AddressMode::MirroredRepeat,
        WrappingMode::Repeat => AddressMode::Repeat,
    };

    SamplerDesc {
        label: sampler.name().map(ToOwned::to_owned),
        mag_filter,
        min_filter,
        mipmap_mode,
        address_u: map_wrap(sampler.wrap_s()),
        address_v: map_wrap(sampler.wrap_t()),
        address_w: AddressMode::Repeat,
        ..SamplerDesc::linear_repeat()
    }
}

fn convert_topology(mode: gltf::mesh::Mode) -> Result<PrimitiveTopology, GltfError> {
    match mode {
        gltf::mesh::Mode::Triangles => Ok(PrimitiveTopology::TriangleList),
        gltf::mesh::Mode::TriangleStrip => Ok(PrimitiveTopology::TriangleStrip),
        gltf::mesh::Mode::Lines => Ok(PrimitiveTopology::LineList),
        gltf::mesh::Mode::Points => Ok(PrimitiveTopology::PointList),
        other => Err(GltfError::Unsupported(format!(
            "primitive topology {other:?} is not supported"
        ))),
    }
}

#[derive(Default)]
struct TopologyBuilder {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
    submeshes: Vec<SubmeshRange>,
    primitives: Vec<DecodedPrimitive>,
}

fn decode_mesh(mesh: &gltf::Mesh<'_>, buffers: &[Vec<u8>]) -> Result<DecodedMesh, GltfError> {
    let mut grouped: BTreeMap<u8, (PrimitiveTopology, TopologyBuilder)> = BTreeMap::new();

    for prim in mesh.primitives() {
        let topology = convert_topology(prim.mode())?;
        let topo_key = match topology {
            PrimitiveTopology::TriangleList => 0,
            PrimitiveTopology::TriangleStrip => 1,
            PrimitiveTopology::LineList => 2,
            PrimitiveTopology::PointList => 3,
        };

        let reader = prim.reader(|buf| buffers.get(buf.index()).map(Vec::as_slice));
        let positions: Vec<[f32; 3]> = reader
            .read_positions()
            .ok_or_else(|| {
                GltfError::Parse(format!(
                    "mesh {} primitive {} is missing POSITION attribute",
                    mesh.index(),
                    prim.index()
                ))
            })?
            .collect();

        if positions.is_empty() {
            continue;
        }

        let uvs: Vec<[f32; 2]> = reader
            .read_tex_coords(0)
            .map(|iter| iter.into_f32().collect())
            .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);

        let colors: Vec<[f32; 4]> = reader
            .read_colors(0)
            .map(|iter| iter.into_rgba_f32().collect())
            .unwrap_or_else(|| vec![[1.0, 1.0, 1.0, 1.0]; positions.len()]);

        let mut prim_indices: Vec<u32> = reader
            .read_indices()
            .map(|iter| iter.into_u32().collect())
            .unwrap_or_else(|| (0..positions.len() as u32).collect());

        let normals: Vec<[f32; 3]> = match reader.read_normals() {
            Some(iter) => iter.collect(),
            None => generate_normals(&positions, &prim_indices, topology),
        };

        let (_, builder) = grouped
            .entry(topo_key)
            .or_insert_with(|| (topology, TopologyBuilder::default()));

        let base_vertex = builder.vertices.len();
        let first_index = builder.indices.len() as u32;
        let submesh_idx = u16::try_from(builder.submeshes.len()).map_err(|_| {
            GltfError::Unsupported(format!(
                "mesh {} exceeds maximum submesh count (65535)",
                mesh.index()
            ))
        })?;

        for (i, &position) in positions.iter().enumerate() {
            builder.vertices.push(MeshVertex::new(
                position,
                normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                colors.get(i).copied().unwrap_or([1.0, 1.0, 1.0, 1.0]),
            ));
        }

        let prim_bounds = Aabb::from_positions(&positions);
        let index_count = prim_indices.len() as u32;
        builder.indices.append(&mut prim_indices);
        builder.submeshes.push(
            SubmeshRange::new(first_index, index_count, base_vertex as i32)
                .with_bounds(prim_bounds),
        );
        builder.primitives.push(DecodedPrimitive {
            submesh: submesh_idx,
            material_index: prim.material().index(),
            topology,
        });
    }

    let mut groups = Vec::with_capacity(grouped.len());
    for (_, (topology, builder)) in grouped {
        if builder.vertices.is_empty() || builder.submeshes.is_empty() {
            continue;
        }
        let mut mesh_data = MeshData::new(builder.vertices, Some(builder.indices))
            .with_submeshes(builder.submeshes);
        if let Some(name) = mesh.name() {
            mesh_data = mesh_data.with_label(name);
        }
        groups.push(DecodedMeshGroup {
            mesh_data,
            topology,
            primitives: builder.primitives,
        });
    }

    Ok(DecodedMesh {
        name: mesh.name().map(ToOwned::to_owned),
        groups,
    })
}

fn generate_normals(
    positions: &[[f32; 3]],
    indices: &[u32],
    topology: PrimitiveTopology,
) -> Vec<[f32; 3]> {
    let mut accum = vec![Vec3::ZERO; positions.len()];
    if topology == PrimitiveTopology::TriangleList {
        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if let (Some(&p0), Some(&p1), Some(&p2)) =
                (positions.get(i0), positions.get(i1), positions.get(i2))
            {
                let v0 = Vec3::from_array(p0);
                let v1 = Vec3::from_array(p1);
                let v2 = Vec3::from_array(p2);
                let n = (v1 - v0).cross(v2 - v0);
                accum[i0] += n;
                accum[i1] += n;
                accum[i2] += n;
            }
        }
    }
    accum
        .into_iter()
        .map(|n| n.normalize_or(Vec3::Y).to_array())
        .collect()
}
