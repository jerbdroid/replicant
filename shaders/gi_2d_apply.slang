// Fullscreen 2D GI Resolve & Apply fragment shader.
//
// Pairs with `shaders/composite_2d.slang::vs_main`.
// Averages the 2x2 base rays of Cascade 0 (or visualizes a debug buffer) and outputs
// HDR irradiance onto the `Rgba16Float` lightmap (additive in Final mode).

import bindless;

static const uint DEBUG_VIEW_FINAL         = 0u;
static const uint DEBUG_VIEW_EMISSIVE_MASK = 2u;
static const uint DEBUG_VIEW_SDF_2D        = 3u;
static const uint DEBUG_VIEW_GI_IRRADIANCE = 4u;

struct Gi2dApplyPushConstants {
    uint  cascade0_tex;
    uint  emissive_tex;
    uint  sdf_tex;
    uint  sampler_idx;
    uint  gi_width;
    uint  gi_height;
    float pad_uv_x;
    uint  pad_uv_y_and_mode; // low 16 bits = debug_mode, high 16 bits = pad_uv_y_unorm16
};

[[vk::push_constant]]
ConstantBuffer<Gi2dApplyPushConstants> apply_pc;

struct VertexOutput {
    float4 clip_position : SV_Position;
    float2 uv            : TEXCOORD0;
};

float3 sample_cascade0_irradiance(float2 gi_uv) {
    if (apply_pc.cascade0_tex == BINDLESS_INVALID) {
        return float3(0.0, 0.0, 0.0);
    }
    Texture2D c0 = g_textures[NonUniformResourceIndex(apply_pc.cascade0_tex)];
    // Bilinearly sample the 4 probe neighbors in GI space, averaging each probe's 2x2 base rays.
    float2 p = gi_uv * float2(float(apply_pc.gi_width), float(apply_pc.gi_height)) - 0.5;
    int2 base_p = int2(floor(p));
    float2 frac = saturate(p - float2(base_p));
    int2 max_p = int2(int(apply_pc.gi_width) - 1, int(apply_pc.gi_height) - 1);

    float3 sum_probes[4];
    int2 offsets[4] = { int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1) };
    for (int k = 0; k < 4; k++) {
        int2 pp = clamp(base_p + offsets[k], int2(0, 0), max_p);
        int2 tile = pp * 2;
        float3 r = c0.Load(int3(tile + int2(0, 0), 0)).rgb
                 + c0.Load(int3(tile + int2(1, 0), 0)).rgb
                 + c0.Load(int3(tile + int2(0, 1), 0)).rgb
                 + c0.Load(int3(tile + int2(1, 1), 0)).rgb;
        sum_probes[k] = r * 0.25;
    }
    return lerp(lerp(sum_probes[0], sum_probes[1], frac.x),
                lerp(sum_probes[2], sum_probes[3], frac.x), frac.y);
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    uint debug_mode = apply_pc.pad_uv_y_and_mode & 0xFFFFu;
    float pad_uv_y = float((apply_pc.pad_uv_y_and_mode >> 16u) & 0xFFFFu) / 65535.0;
    float2 pad_uv = float2(apply_pc.pad_uv_x, pad_uv_y);
    float2 gi_uv = pad_uv + input.uv * (float2(1.0, 1.0) - 2.0 * pad_uv);

    if (debug_mode == DEBUG_VIEW_EMISSIVE_MASK) {
        float4 em = sample_texture_2d(
            apply_pc.emissive_tex,
            apply_pc.sampler_idx,
            gi_uv,
            float4(0.0, 0.0, 0.0, 0.0)
        );
        // Show opaque walls in muted blue-gray and emissives in full HDR RGB.
        float3 wall_tint = (em.a > 0.5 && dot(em.rgb, em.rgb) < 1e-4)
            ? float3(0.25, 0.35, 0.55)
            : em.rgb;
        return float4(wall_tint, 1.0);
    }

    if (debug_mode == DEBUG_VIEW_SDF_2D) {
        float4 sdf = sample_texture_2d(
            apply_pc.sdf_tex,
            apply_pc.sampler_idx,
            gi_uv,
            float4(0.0, 0.0, 0.0, 0.0)
        );
        float norm = saturate(sdf.x / max(float(max(apply_pc.gi_width, apply_pc.gi_height)) * 0.25, 1.0));
        float bands = 0.85 + 0.15 * sin(sdf.x * 1.2);
        return float4(float3(norm, norm * 0.8, 1.0 - norm) * bands, 1.0);
    }

    float3 gi = sample_cascade0_irradiance(gi_uv);
    return float4(gi, 1.0);
}
