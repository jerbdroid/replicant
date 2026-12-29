// Fullscreen 2D lighting composite shader for Replicant.
//
// Multiplies the unlit 2D scene albedo by the accumulated `Rgba16Float` 2D lightmap
// (with soft HDR highlight roll-off so bright overlapping lights never harsh-clip).

import bindless;

struct Composite2dPushConstants {
    uint  albedo_tex;
    uint  lightmap_tex;
    uint  sampler_idx;
    float exposure;
    uint  debug_view;
    uint  light_layers_tex;
    uint  ambient_light_mask;
    uint  _pad0;
    float ambient_r;
    float ambient_g;
    float ambient_b;
    uint  _pad1;
};

[[vk::push_constant]]
ConstantBuffer<Composite2dPushConstants> c2d_pc;

struct VertexOutput {
    float4 clip_position : SV_Position;
    float2 uv            : TEXCOORD0;
};

[shader("vertex")]
VertexOutput vs_main(uint vertex_id : SV_VertexID) {
    VertexOutput out;
    float2 pos = float2(
        (vertex_id == 1u) ? 3.0 : -1.0,
        (vertex_id == 2u) ? 3.0 : -1.0
    );
    out.clip_position = float4(pos, 0.0, 1.0);
    out.uv = pos * 0.5 + 0.5;
    return out;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    float4 albedo = sample_texture_2d(
        c2d_pc.albedo_tex,
        c2d_pc.sampler_idx,
        input.uv,
        float4(0.0, 0.0, 0.0, 1.0)
    );
    float3 light = sample_texture_2d(
        c2d_pc.lightmap_tex,
        c2d_pc.sampler_idx,
        input.uv,
        float4(1.0, 1.0, 1.0, 1.0)
    ).rgb;

    bool has_light_layers = (c2d_pc.light_layers_tex != BINDLESS_INVALID);
    uint pixel_layers = 0xFFFFFFFFu;
    if (has_light_layers) {
        pixel_layers = g_uint2_textures[NonUniformResourceIndex(c2d_pc.light_layers_tex)]
            .Load(int3(int2(input.clip_position.xy), 0)).x;
        if ((c2d_pc.ambient_light_mask & pixel_layers) != 0u) {
            light += float3(c2d_pc.ambient_r, c2d_pc.ambient_g, c2d_pc.ambient_b);
        }
    }

    if (c2d_pc.debug_view != 0u) {
        float3 dbg = (has_light_layers && pixel_layers == 0u)
            ? float3(0.0, 0.0, 0.0)
            : (light * c2d_pc.exposure);
        float3 dbg_mapped = dbg / (1.0 + max(dbg - 1.0, 0.0) * 0.5);
        return float4(dbg_mapped, 1.0);
    }

    if (has_light_layers && pixel_layers == 0u) {
        return albedo;
    }

    // Subtle additive air-scatter preserves colored light/GI hue over dark backgrounds.
    float3 air_scatter = max(light, float3(0.0, 0.0, 0.0)) * 0.08;
    float3 lit = (albedo.rgb * light + air_scatter) * c2d_pc.exposure;
    // Soft Reinhard-style roll-off only above 1.0 so midtones stay crisp & exact.
    float3 mapped = lit / (1.0 + max(lit - 1.0, 0.0) * 0.5);
    return float4(mapped, albedo.a);
}
