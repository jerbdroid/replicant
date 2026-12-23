// Screen-space vertex-pulled instanced quad shader for Replicant overlays & text.
//
// Reads 32-byte `ScreenQuad` instances from the global bindless `g_buffers[]` heap
// with zero vertex buffers (`draw(6, instance_count, 0, 0)`).
//
// `ScreenQuad` layout (32 bytes):
//   float2 pos          (offset  0, top-left in physical pixels)
//   float2 size         (offset  8, width/height in physical pixels)
//   uint   uv_min_pack  (offset 16, u16x2 unorm16)
//   uint   uv_max_pack  (offset 20, u16x2 unorm16)
//   uint   color_rgba8  (offset 24, RGBA8 sRGB-encoded: r | g<<8 | b<<16 | a<<24)
//   uint   flags        (offset 28, bit 0: SOLID = skip atlas sample)
//
// Push constants (32 bytes <= OVERLAY_PUSH_CONSTANT_BYTES):
//   uint   quad_buf        (offset  0, BindlessStorageBufferIndex)
//   uint   atlas_tex       (offset  4, BindlessTextureIndex or BINDLESS_INVALID)
//   uint   sampler_idx     (offset  8, BindlessSamplerIndex)
//   uint   base_instance   (offset 12, starting ScreenQuad index)
//   float2 inv_target_size (offset 16, 1.0 / physical viewport width, height)
//   uint   pc_flags        (offset 24, bit 0: OUTPUT_LINEAR_FOR_SRGB)
//   uint   _pad0           (offset 28)

import bindless;

static const uint QUAD_FLAG_SOLID = 1u;
static const uint PC_FLAG_OUTPUT_LINEAR = 1u;

struct ScreenQuadPushConstants {
    uint   quad_buf;
    uint   atlas_tex;
    uint   sampler_idx;
    uint   base_instance;
    float2 inv_target_size;
    uint   pc_flags;
    uint   _pad0;
};

[[vk::push_constant]]
ConstantBuffer<ScreenQuadPushConstants> sq_pc;

struct VertexOutput {
    float4 clip_position : SV_Position;
    float2 uv            : TEXCOORD0;
    float4 color         : COLOR0;
    nointerpolation uint quad_flags : TEXCOORD1;
};

float srgb_channel_to_linear(float c) {
    return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}

float3 srgb_to_linear(float3 c) {
    return float3(
        srgb_channel_to_linear(c.r),
        srgb_channel_to_linear(c.g),
        srgb_channel_to_linear(c.b)
    );
}

float2 unpack_unorm16x2(uint packed) {
    float x = float(packed & 0xFFFFu) / 65535.0;
    float y = float((packed >> 16u) & 0xFFFFu) / 65535.0;
    return float2(x, y);
}

float4 unpack_rgba8(uint packed) {
    return float4(
        float(packed & 0xFFu),
        float((packed >> 8u) & 0xFFu),
        float((packed >> 16u) & 0xFFu),
        float((packed >> 24u) & 0xFFu)
    ) / 255.0;
}

[shader("vertex")]
VertexOutput vs_main(uint vertex_id : SV_VertexID, uint instance_id : SV_InstanceID) {
    VertexOutput out;

    // Two triangles per quad: (0,0), (1,0), (1,1), (0,0), (1,1), (0,1)
    static const float2 CORNERS[6] = {
        float2(0.0, 0.0),
        float2(1.0, 0.0),
        float2(1.0, 1.0),
        float2(0.0, 0.0),
        float2(1.0, 1.0),
        float2(0.0, 1.0),
    };
    float2 corner = CORNERS[vertex_id % 6u];

    uint idx = sq_pc.base_instance + instance_id;
    uint byte_offset = idx * 32u;

    ByteAddressBuffer buf = g_buffers[NonUniformResourceIndex(sq_pc.quad_buf)];
    uint4 raw0 = buf.Load4(byte_offset);
    uint4 raw1 = buf.Load4(byte_offset + 16u);

    float2 pos  = asfloat(raw0.xy);
    float2 size = asfloat(raw0.zw);
    float2 uv_min = unpack_unorm16x2(raw1.x);
    float2 uv_max = unpack_unorm16x2(raw1.y);
    float4 color  = unpack_rgba8(raw1.z);

    if ((sq_pc.pc_flags & PC_FLAG_OUTPUT_LINEAR) != 0u) {
        color.rgb = srgb_to_linear(color.rgb);
    }

    float2 px = pos + corner * size;
    float2 ndc = px * sq_pc.inv_target_size * 2.0 - 1.0;

    out.clip_position = float4(ndc.x, ndc.y, 0.0, 1.0);
    out.uv = lerp(uv_min, uv_max, corner);
    out.color = color;
    out.quad_flags = raw1.w;
    return out;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    if ((input.quad_flags & QUAD_FLAG_SOLID) != 0u || sq_pc.atlas_tex == BINDLESS_INVALID) {
        return input.color;
    }
    float4 texel = sample_texture_2d(
        sq_pc.atlas_tex,
        sq_pc.sampler_idx,
        input.uv,
        float4(1.0, 1.0, 1.0, 1.0)
    );
    return input.color * texel;
}
