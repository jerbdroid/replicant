// Fullscreen-triangle HDR skybox shader rendered at far-plane depth (z = 1.0, LessOrEqual,
// depth writes disabled) inside `HdrForwardPipeline`'s HDR forward pass.
//
// Push constants (96 bytes <= MAX_PUSH_CONSTANT_BYTES):
//   float4 inv_vp_col0..col3 (offsets 0..64, inverse of projection * rotation_only_view)
//   uint   env_cubemap       (offset 64, binding 5)
//   uint   linear_sampler    (offset 68, binding 1)
//   float  skybox_intensity  (offset 72)
//   float  env_rotation_y    (offset 76)
//   float4 fallback_color    (offset 80, used when env_cubemap == BINDLESS_INVALID)

import bindless;

struct SkyboxPushConstants {
    float4 inv_vp_col0;
    float4 inv_vp_col1;
    float4 inv_vp_col2;
    float4 inv_vp_col3;
    uint   env_cubemap;
    uint   linear_sampler;
    float  skybox_intensity;
    float  env_rotation_y;
    float4 fallback_color;
};

[[vk::push_constant]]
ConstantBuffer<SkyboxPushConstants> sb_pc;

struct VertexOutput {
    float4 clip_position : SV_Position;
    float2 ndc           : TEXCOORD0;
};

float3 rotate_y(float3 v, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return float3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

[shader("vertex")]
VertexOutput vs_main(uint vertex_id : SV_VertexID) {
    VertexOutput out;
    float2 uv = float2(float((vertex_id << 1u) & 2u), float(vertex_id & 2u));
    float2 ndc = uv * 2.0 - 1.0;
    out.ndc = ndc;
    // Far-plane depth z = 1.0 so early-Z rejects all pixels covered by opaque geometry.
    out.clip_position = float4(ndc, 1.0, 1.0);
    return out;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    float4 clip = float4(input.ndc, 1.0, 1.0);
    float4 world_dir = sb_pc.inv_vp_col0 * clip.x
                     + sb_pc.inv_vp_col1 * clip.y
                     + sb_pc.inv_vp_col2 * clip.z
                     + sb_pc.inv_vp_col3 * clip.w;
    float3 dir = normalize(world_dir.xyz / max(abs(world_dir.w), 1e-6));
    if (abs(sb_pc.env_rotation_y) > 1e-5) {
        dir = rotate_y(dir, sb_pc.env_rotation_y);
    }

    float3 hdr = sample_cubemap_lod(
        sb_pc.env_cubemap,
        sb_pc.linear_sampler,
        dir,
        0.0,
        sb_pc.fallback_color
    ).rgb * max(sb_pc.skybox_intensity, 0.0);

    return float4(hdr, 1.0);
}
