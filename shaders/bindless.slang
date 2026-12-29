// Shared global bindless descriptor heap bindings (Set 0) for Replicant Slang shaders.
//
// Layout matches `VulkanBindlessHeap` in `crates/replicant_rhi/src/backends/vulkan.rs`:
//   set 0, binding 0: SampledImage   (`Texture2D[]`)
//   set 0, binding 1: Sampler        (`SamplerState[]`)
//   set 0, binding 2: StorageBuffer  (`ByteAddressBuffer[]`, read-only)
//   set 0, binding 3: StorageImage   (`RWTexture2D<float4>[]`)
//   set 0, binding 4: StorageBuffer  (`RWByteAddressBuffer[]`, read-write)
//   set 0, binding 5: SampledImage   (`TextureCube[]`)
//   set 0, binding 6: StorageImage   (`RWTexture2DArray<float4>[]`)
module bindless;

public static const uint BINDLESS_INVALID = 0xFFFFFFFFu;

[[vk::binding(0, 0)]] public Texture2D                g_textures[];
[[vk::binding(0, 0)]] public Texture2D<uint>          g_uint_textures[];
[[vk::binding(0, 0)]] public Texture2D<uint2>         g_uint2_textures[];
[[vk::binding(1, 0)]] public SamplerState             g_samplers[];
[[vk::binding(2, 0)]] public ByteAddressBuffer        g_buffers[];
[[vk::binding(3, 0)]] public RWTexture2D<float4>      g_rw_textures[];
[[vk::binding(4, 0)]] public RWByteAddressBuffer      g_rw_buffers[];
[[vk::binding(5, 0)]] public TextureCube              g_cubemaps[];
[[vk::binding(6, 0)]] public RWTexture2DArray<float4> g_rw_texture_arrays[];

/// Samples a 2D texture from the global bindless heap using `tex_idx` and `smp_idx`,
/// returning `fallback` when either index is `BINDLESS_INVALID`.
public float4 sample_texture_2d(uint tex_idx, uint smp_idx, float2 uv, float4 fallback) {
    if (tex_idx == BINDLESS_INVALID || smp_idx == BINDLESS_INVALID) {
        return fallback;
    }
    return g_textures[NonUniformResourceIndex(tex_idx)]
        .Sample(g_samplers[NonUniformResourceIndex(smp_idx)], uv);
}

/// Samples a cubemap from the global bindless heap at explicit mip `lod`,
/// returning `fallback` when either index is `BINDLESS_INVALID`.
public float4 sample_cubemap_lod(uint cube_idx, uint smp_idx, float3 dir, float lod, float4 fallback) {
    if (cube_idx == BINDLESS_INVALID || smp_idx == BINDLESS_INVALID) {
        return fallback;
    }
    return g_cubemaps[NonUniformResourceIndex(cube_idx)]
        .SampleLevel(g_samplers[NonUniformResourceIndex(smp_idx)], dir, lod);
}
