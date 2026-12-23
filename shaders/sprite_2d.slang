// World-space 2D bindless mega-batched sprite shader for Replicant.
//
// Reads a 64-byte `ViewHeader2d` (`float4x4 view_proj`) at `pc.header_byte_offset`
// and 64-byte `GpuSpriteInstance` records starting at `pc.instance_base_byte_offset`
// from the global bindless `g_buffers[]` heap with zero vertex buffers
// (`draw(6, instance_count, 0, 0)`).
//
// `GpuSpriteInstance` layout (64 bytes, 16-byte aligned):
//   float4 basis_xy    (offset  0: col0.x, col0.y, col1.x, col1.y; scaled by world size)
//   float4 origin_z    (offset 16: origin.x, origin.y, world_z, reserved)
//   uint   uv_min_pack (offset 32: u16x2 unorm16, top-left texel UV)
//   uint   uv_max_pack (offset 36: u16x2 unorm16, bottom-right texel UV)
//   uint   color_rgba8 (offset 40: RGBA8 sRGB-encoded tint: r | g<<8 | b<<16 | a<<24)
//   uint   flags       (offset 44: bit 0 = SOLID, bit 1 = FLIP_X, bit 2 = FLIP_Y)
//   uint   texture_idx (offset 48: BindlessTextureIndex or BINDLESS_INVALID)
//   uint   sampler_idx (offset 52: BindlessSamplerIndex)
//   uint   normal_idx  (offset 56: reserved for 2D lighting normal map)
//   uint   custom_data (offset 60: reserved)
//
// Push constants (32 bytes):
//   uint sprite_buf                (offset  0, BindlessStorageBufferIndex)
//   uint header_byte_offset        (offset  4, byte offset of ViewHeader2d)
//   uint instance_base_byte_offset (offset  8, byte offset of GpuSpriteInstance[0])
//   uint base_instance             (offset 12, starting instance index for this batch)
//   uint pc_flags                  (offset 16, bit 0: OUTPUT_LINEAR_FOR_SRGB)
//   uint _pad0                     (offset 20)
//   uint _pad1                     (offset 24)
//   uint _pad2                     (offset 28)

import bindless;

static const uint SPRITE_FLAG_SOLID  = 1u << 0u;
static const uint SPRITE_FLAG_FLIP_X = 1u << 1u;
static const uint SPRITE_FLAG_FLIP_Y = 1u << 2u;

static const uint PC_FLAG_OUTPUT_LINEAR = 1u << 0u;

struct Sprite2dPushConstants {
    uint sprite_buf;
    uint header_byte_offset;
    uint instance_base_byte_offset;
    uint base_instance;
    uint pc_flags;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

[[vk::push_constant]]
ConstantBuffer<Sprite2dPushConstants> sp_pc;

struct VertexOutput {
    float4 clip_position : SV_Position;
    float2 uv            : TEXCOORD0;
    float4 color         : COLOR0;
    nointerpolation uint texture_idx  : TEXCOORD1;
    nointerpolation uint sampler_idx  : TEXCOORD2;
    nointerpolation uint sprite_flags : TEXCOORD3;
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

float4x4 load_mat4(ByteAddressBuffer buf, uint byte_offset) {
    float4 c0 = asfloat(buf.Load4(byte_offset +  0u));
    float4 c1 = asfloat(buf.Load4(byte_offset + 16u));
    float4 c2 = asfloat(buf.Load4(byte_offset + 32u));
    float4 c3 = asfloat(buf.Load4(byte_offset + 48u));
    // Replicant compiles Slang with -matrix-layout-column-major; construct from columns.
    return transpose(float4x4(c0, c1, c2, c3));
}

[shader("vertex")]
VertexOutput vs_main(uint vertex_id : SV_VertexID, uint instance_id : SV_InstanceID) {
    VertexOutput out;

    // Two CCW triangles per quad in +Y-up local space:
    // (0,0)=bottom-left, (1,0)=bottom-right, (1,1)=top-right, (0,1)=top-left.
    static const float2 CORNERS[6] = {
        float2(0.0, 0.0),
        float2(1.0, 0.0),
        float2(1.0, 1.0),
        float2(0.0, 0.0),
        float2(1.0, 1.0),
        float2(0.0, 1.0),
    };
    float2 corner = CORNERS[vertex_id % 6u];

    ByteAddressBuffer buf = g_buffers[NonUniformResourceIndex(sp_pc.sprite_buf)];
    float4x4 view_proj = load_mat4(buf, sp_pc.header_byte_offset);

    uint idx = sp_pc.base_instance + instance_id;
    uint byte_offset = sp_pc.instance_base_byte_offset + idx * 64u;

    uint4 raw0 = buf.Load4(byte_offset +  0u);
    uint4 raw1 = buf.Load4(byte_offset + 16u);
    uint4 raw2 = buf.Load4(byte_offset + 32u);
    uint4 raw3 = buf.Load4(byte_offset + 48u);

    float4 basis = asfloat(raw0);
    float4 origin_z = asfloat(raw1);
    float2 col0 = basis.xy;
    float2 col1 = basis.zw;

    float2 world_xy = origin_z.xy + col0 * corner.x + col1 * corner.y;
    float4 world_pos = float4(world_xy.x, world_xy.y, origin_z.z, 1.0);

    float2 uv_min = unpack_unorm16x2(raw2.x);
    float2 uv_max = unpack_unorm16x2(raw2.y);
    float4 color  = unpack_rgba8(raw2.z);
    uint flags    = raw2.w;

    if ((sp_pc.pc_flags & PC_FLAG_OUTPUT_LINEAR) != 0u) {
        color.rgb = srgb_to_linear(color.rgb);
    }

    // Texture V=0 is top, V=1 is bottom, while corner.y=0 is bottom, corner.y=1 is top.
    float2 uv_t = float2(corner.x, 1.0 - corner.y);
    if ((flags & SPRITE_FLAG_FLIP_X) != 0u) {
        uv_t.x = 1.0 - uv_t.x;
    }
    if ((flags & SPRITE_FLAG_FLIP_Y) != 0u) {
        uv_t.y = 1.0 - uv_t.y;
    }

    out.clip_position = mul(view_proj, world_pos);
    out.uv = lerp(uv_min, uv_max, uv_t);
    out.color = color;
    out.texture_idx = raw3.x;
    out.sampler_idx = raw3.y;
    out.sprite_flags = flags;
    return out;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    if ((input.sprite_flags & SPRITE_FLAG_SOLID) != 0u || input.texture_idx == BINDLESS_INVALID) {
        return input.color;
    }
    float4 texel = sample_texture_2d(
        input.texture_idx,
        input.sampler_idx,
        input.uv,
        float4(1.0, 1.0, 1.0, 1.0)
    );
    return input.color * texel;
}
