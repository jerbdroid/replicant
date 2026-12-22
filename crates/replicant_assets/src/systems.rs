use cerberus::events::EventReader;
use cerberus::scheduler::{NonSendMut, Res, ResMut};
use replicant_gfx::{
    GraphicsEngine, MaterialRegistry, MeshRegistry, PipelineRegistry, SamplerCache, ShaderLibrary,
    TextureRegistry, VertexLayoutRegistry,
};
use replicant_io::{FileSystem, IoCompletion};

use crate::asset::GpuUploadContext;
use crate::server::AssetServer;

/// Cerberus worker-thread system that drains [`IoCompletion`] events from `replicant_io`
/// and advances all in-flight [`AssetServer`] loads, dependency fan-outs, and CPU decodes.
pub fn asset_server_update_system(
    fs: Res<FileSystem>,
    mut server: ResMut<AssetServer>,
    mut io_reader: EventReader<IoCompletion>,
) {
    let completions: Vec<IoCompletion> = io_reader.read().cloned().collect();
    server.update(&fs, &completions);
}

/// Main-thread Cerberus system (`NonSendMut<GraphicsEngine>`) that commits budgeted GPU uploads
/// and garbage-collects unreferenced assets (retiring their GPU resources via deferred frames).
#[allow(clippy::too_many_arguments)]
pub fn asset_gpu_commit_system(
    fs: Res<FileSystem>,
    mut server: ResMut<AssetServer>,
    mut engine: NonSendMut<GraphicsEngine>,
    mut textures: ResMut<TextureRegistry>,
    mut meshes: ResMut<MeshRegistry>,
    mut materials: ResMut<MaterialRegistry>,
    mut pipelines: ResMut<PipelineRegistry>,
    mut shaders: ResMut<ShaderLibrary>,
    mut samplers: ResMut<SamplerCache>,
    layouts: Res<VertexLayoutRegistry>,
) {
    let mut ctx = GpuUploadContext::new(
        &mut engine,
        &mut textures,
        &mut meshes,
        &mut materials,
        &mut pipelines,
        &mut shaders,
        &mut samplers,
        &layouts,
    );
    server.commit_gpu(&fs, &mut ctx);
}

/// Pure-CPU Cerberus system for headless/server workloads without a [`GraphicsEngine`].
pub fn asset_cpu_commit_system(fs: Res<FileSystem>, mut server: ResMut<AssetServer>) {
    let mut ctx = GpuUploadContext::cpu_only();
    server.commit_gpu(&fs, &mut ctx);
}
