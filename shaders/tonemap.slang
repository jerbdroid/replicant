// Fullscreen-triangle ACES filmic tonemap + bloom composite shader for Replicant.
//
// Renders directly to the swapchain backbuffer (e.g. Bgra8UnormSrgb), letting the GPU
// perform hardware linear-to-sRGB conversion with zero vertex buffers (`draw(3, 1, 0, 0)`).
//
// Push constants (32 bytes <= MAX_PUSH_CONSTANT_BYTES):
//   uint  hdr_tex        (offset 0)
//   uint  bloom_tex      (offset 4)
//   uint  linear_sampler (offset 8)
//   float exposure       (offset 12)
//   float bloom_strength (offset 16)
//   uint  flags          (offset 20)
//   uint  _pad0          (offset 24)
//   uint  _pad1          (offset 28)

import bindless;

struct TonemapPushConstants {
    uint  hdr_tex;
    uint  bloom_tex;
    uint  linear_sampler;
    float exposure;
    float bloom_strength;
    uint  flags;
    uint  _pad0;
    uint  _pad1;
};

[[vk::push_constant]]
ConstantBuffer<TonemapPushConstants> tm_pc;

struct VertexOutput {
    float4 clip_position : SV_Position;
    float2 uv            : TEXCOORD0;
};

float3 aces_tonemap(float3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

[shader("vertex")]
VertexOutput vs_main(uint vertex_id : SV_VertexID) {
    VertexOutput out;
    // Fullscreen triangle in Vulkan top-down clip space:
    //   id 0: uv=(0,0) -> clip=(-1,-1)
    //   id 1: uv=(2,0) -> clip=( 3,-1)
    //   id 2: uv=(0,2) -> clip=(-1, 3)
    float2 uv = float2(float((vertex_id << 1u) & 2u), float(vertex_id & 2u));
    out.uv = uv;
    out.clip_position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    float3 hdr = sample_texture_2d(
        tm_pc.hdr_tex,
        tm_pc.linear_sampler,
        input.uv,
        float4(0.0, 0.0, 0.0, 1.0)
    ).rgb;

    if (tm_pc.bloom_tex != BINDLESS_INVALID && tm_pc.bloom_strength > 0.0) {
        float3 bloom = sample_texture_2d(
            tm_pc.bloom_tex,
            tm_pc.linear_sampler,
            input.uv,
            float4(0.0, 0.0, 0.0, 0.0)
        ).rgb;
        hdr += bloom * tm_pc.bloom_strength;
    }

    float exposure = max(tm_pc.exposure, 1e-3);
    float3 ldr = aces_tonemap(hdr * exposure);
    return float4(ldr, 1.0);
}
