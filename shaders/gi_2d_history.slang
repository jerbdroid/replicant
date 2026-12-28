// 2D GI Radiance History Capture (Compute) — records the current frame's lit diffuse
// radiance (`albedo * lightmap` with soft energy rolloff) into the persistent GI history
// texture (`Rgba16Float`) so the next frame's `gi_2d_seed.slang` can sample multi-bounce GI.

import bindless;

struct Gi2dHistoryPushConstants {
    uint  albedo_tex;
    uint  lightmap_tex;
    uint  dst_rw_tex;
    uint  sampler_idx;
    uint  gi_width;
    uint  gi_height;
    float pad_uv_x;
    float pad_uv_y;
};

[[vk::push_constant]]
ConstantBuffer<Gi2dHistoryPushConstants> hist_pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= hist_pc.gi_width || gid.y >= hist_pc.gi_height) {
        return;
    }
    if (hist_pc.dst_rw_tex == BINDLESS_INVALID) {
        return;
    }

    float2 gi_uv = (float2(gid.xy) + 0.5) / float2(float(hist_pc.gi_width), float(hist_pc.gi_height));
    float2 pad_uv = float2(hist_pc.pad_uv_x, hist_pc.pad_uv_y);
    float2 screen_uv = (gi_uv - pad_uv) / max(float2(1.0, 1.0) - 2.0 * pad_uv, float2(1e-4, 1e-4));

    float3 radiance = float3(0.0, 0.0, 0.0);
    if (screen_uv.x >= 0.0 && screen_uv.x <= 1.0 && screen_uv.y >= 0.0 && screen_uv.y <= 1.0) {
        float4 albedo = sample_texture_2d(
            hist_pc.albedo_tex,
            hist_pc.sampler_idx,
            screen_uv,
            float4(0.0, 0.0, 0.0, 0.0)
        );
        float3 light = sample_texture_2d(
            hist_pc.lightmap_tex,
            hist_pc.sampler_idx,
            screen_uv,
            float4(0.0, 0.0, 0.0, 1.0)
        ).rgb;

        // Sprites bounce their albedo-tinted lit color; sprite-less occluder walls bounce neutral 0.5.
        float3 surface_albedo = lerp(float3(0.5, 0.5, 0.5), albedo.rgb, saturate(albedo.a * 4.0));
        float3 lit = surface_albedo * light;
        // Soft HDR rolloff prevents multi-bounce energy runaway.
        radiance = lit / (1.0 + max(lit - 1.0, 0.0) * 0.5);
    }

    g_rw_textures[NonUniformResourceIndex(hist_pc.dst_rw_tex)][gid.xy] = float4(radiance, 1.0);
}
