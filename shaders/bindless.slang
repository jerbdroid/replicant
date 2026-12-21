// Shared global bindless descriptor heap bindings (Set 0) for Replicant Slang shaders.
//
// Layout matches `VulkanBindlessHeap` in `crates/replicant_rhi/src/backends/vulkan.rs`:
//   set 0, binding 0: SampledImage   (`Texture2D[]`)
//   set 0, binding 1: Sampler        (`SamplerState[]`)
//   set 0, binding 2: StorageBuffer  (`ByteAddressBuffer[]`)
//   set 0, binding 3: StorageImage   (`RWTexture2D<float4>[]`)
module bindless;

public static const uint BINDLESS_INVALID = 0xFFFFFFFFu;

[[vk::binding(0, 0)]] public Texture2D           g_textures[];
[[vk::binding(1, 0)]] public SamplerState        g_samplers[];
[[vk::binding(2, 0)]] public ByteAddressBuffer   g_buffers[];
[[vk::binding(3, 0)]] public RWTexture2D<float4> g_rw_textures[];

/// Samples a 2D texture from the global bindless heap using `tex_idx` and `smp_idx`,
/// returning `fallback` when either index is `BINDLESS_INVALID`.
public float4 sample_texture_2d(uint tex_idx, uint smp_idx, float2 uv, float4 fallback) {
    if (tex_idx == BINDLESS_INVALID || smp_idx == BINDLESS_INVALID) {
        return fallback;
    }
    return g_textures[NonUniformResourceIndex(tex_idx)]
        .Sample(g_samplers[NonUniformResourceIndex(smp_idx)], uv);
}
