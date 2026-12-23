// Vertex-pulled, screen-space-expanded thick debug line shader for Replicant.
//
// Reads a 128-byte frame header followed by 32-byte `DebugSegment` instances from
// the global bindless `g_buffers[]` heap with zero vertex buffers
// (`draw(6, segment_count, 0, 0)`).
//
// Buffer layout per ring slot:
//   Header (128 bytes):
//     float4 vp_col0       (offset   0, column-major view_proj col 0)
//     float4 vp_col1       (offset  16, column-major view_proj col 1)
//     float4 vp_col2       (offset  32, column-major view_proj col 2)
//     float4 vp_col3       (offset  48, column-major view_proj col 3)
//     float2 viewport_px   (offset  64, physical viewport width, height)
//     float2 inv_viewport  (offset  72, 1.0 / viewport_px)
//     float  depth_bias    (offset  80, constant clip-space depth bias)
//     float3 _pad0         (offset  84..96)
//     float4 _pad1         (offset  96..112)
//     float4 _pad2         (offset 112..128)
//
//   `DebugSegment` (32 bytes each, starting at byte offset 128):
//     float3 a             (offset  0, world xyz or physical xy0 in SCREEN_SPACE)
//     uint   color_a       (offset 12, RGBA8 sRGB: r | g<<8 | b<<16 | a<<24)
//     float3 b             (offset 16, world xyz or physical xy0 in SCREEN_SPACE)
//     uint   color_b       (offset 28, RGBA8 sRGB)
//
// Push constants (32 bytes <= OVERLAY_PUSH_CONSTANT_BYTES):
//   uint  buf              (offset  0, BindlessStorageBufferIndex)
//   uint  base_segment     (offset  4, starting DebugSegment index after header)
//   float thickness_px     (offset  8, line thickness in physical pixels)
//   float alpha_scale      (offset 12, 1.0 normal, ~0.25 occluded XRay)
//   uint  flags            (offset 16, bit 0: OUTPUT_LINEAR_FOR_SRGB, bit 1: SCREEN_SPACE)
//   uint  _pad0..2         (offset 20..32)

import bindless;

static const uint HEADER_BYTES = 128u;
static const uint SEGMENT_STRIDE = 32u;
static const uint DL_FLAG_OUTPUT_LINEAR = 1u << 0u;
static const uint DL_FLAG_SCREEN_SPACE  = 1u << 1u;
static const float CLIP_W_EPS = 1e-5;

struct DebugLinePushConstants {
    uint  buf;
    uint  base_segment;
    float thickness_px;
    float alpha_scale;
    uint  flags;
    uint  _pad0;
    uint  _pad1;
    uint  _pad2;
};

[[vk::push_constant]]
ConstantBuffer<DebugLinePushConstants> dl_pc;

struct VertexOutput {
    float4 clip_position : SV_Position;
    float4 color         : COLOR0;
    float  edge_dist     : TEXCOORD0;
    nointerpolation float half_width : TEXCOORD1;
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

float4 unpack_rgba8(uint packed) {
    return float4(
        float(packed & 0xFFu),
        float((packed >> 8u) & 0xFFu),
        float((packed >> 16u) & 0xFFu),
        float((packed >> 24u) & 0xFFu)
    ) / 255.0;
}

float4 mul_vp(float4 col0, float4 col1, float4 col2, float4 col3, float3 p) {
    return col0 * p.x + col1 * p.y + col2 * p.z + col3;
}

// Clips segment (clip_a, clip_b) against half-space `da >= 0, db >= 0`.
// Returns false if both endpoints are outside (segment should be culled).
bool clip_halfspace(
    inout float4 clip_a,
    inout float4 clip_b,
    inout float4 color_a,
    inout float4 color_b,
    float da,
    float db
) {
    if (da < 0.0 && db < 0.0) {
        return false;
    }
    if (da < 0.0) {
        float t = da / (da - db);
        clip_a = lerp(clip_a, clip_b, t);
        color_a = lerp(color_a, color_b, t);
    } else if (db < 0.0) {
        float t = da / (da - db);
        clip_b = lerp(clip_a, clip_b, t);
        color_b = lerp(color_a, color_b, t);
    }
    return true;
}

[shader("vertex")]
VertexOutput vs_main(uint vertex_id : SV_VertexID, uint instance_id : SV_InstanceID) {
    VertexOutput out;

    ByteAddressBuffer buf = g_buffers[NonUniformResourceIndex(dl_pc.buf)];

    float4 vp_col0 = asfloat(buf.Load4(0u));
    float4 vp_col1 = asfloat(buf.Load4(16u));
    float4 vp_col2 = asfloat(buf.Load4(32u));
    float4 vp_col3 = asfloat(buf.Load4(48u));
    float4 vp_info = asfloat(buf.Load4(64u));
    float4 bias_info = asfloat(buf.Load4(80u));

    float2 viewport_px = vp_info.xy;
    float2 inv_viewport = vp_info.zw;
    float depth_bias = bias_info.x;

    uint seg_idx = dl_pc.base_segment + instance_id;
    uint byte_offset = HEADER_BYTES + seg_idx * SEGMENT_STRIDE;

    uint4 raw0 = buf.Load4(byte_offset);
    uint4 raw1 = buf.Load4(byte_offset + 16u);

    float3 pos_a = asfloat(raw0.xyz);
    float4 color_a = unpack_rgba8(raw0.w);
    float3 pos_b = asfloat(raw1.xyz);
    float4 color_b = unpack_rgba8(raw1.w);

    bool screen_space = (dl_pc.flags & DL_FLAG_SCREEN_SPACE) != 0u;

    float4 clip_a;
    float4 clip_b;
    float2 px_a;
    float2 px_b;

    if (screen_space) {
        px_a = pos_a.xy;
        px_b = pos_b.xy;
        float2 ndc_a = px_a * inv_viewport * 2.0 - 1.0;
        float2 ndc_b = px_b * inv_viewport * 2.0 - 1.0;
        clip_a = float4(ndc_a, 0.0, 1.0);
        clip_b = float4(ndc_b, 0.0, 1.0);
    } else {
        clip_a = mul_vp(vp_col0, vp_col1, vp_col2, vp_col3, pos_a);
        clip_b = mul_vp(vp_col0, vp_col1, vp_col2, vp_col3, pos_b);

        // Clip against [0, 1] near plane (z >= 0) and guard positive w before divide.
        bool visible = clip_halfspace(clip_a, clip_b, color_a, color_b, clip_a.z, clip_b.z);
        if (visible) {
            visible = clip_halfspace(
                clip_a,
                clip_b,
                color_a,
                color_b,
                clip_a.w - CLIP_W_EPS,
                clip_b.w - CLIP_W_EPS
            );
        }
        if (!visible) {
            out.clip_position = float4(0.0, 0.0, -1.0, 1.0);
            out.color = float4(0.0, 0.0, 0.0, 0.0);
            out.edge_dist = 0.0;
            out.half_width = 0.0;
            return out;
        }

        float2 ndc_a = clip_a.xy / clip_a.w;
        float2 ndc_b = clip_b.xy / clip_b.w;
        px_a = (ndc_a * 0.5 + 0.5) * viewport_px;
        px_b = (ndc_b * 0.5 + 0.5) * viewport_px;
    }

    if ((dl_pc.flags & DL_FLAG_OUTPUT_LINEAR) != 0u) {
        color_a.rgb = srgb_to_linear(color_a.rgb);
        color_b.rgb = srgb_to_linear(color_b.rgb);
    }

    // Two triangles per line quad:
    // (a,-1), (b,-1), (b,+1), (a,-1), (b,+1), (a,+1)
    static const float END_T[6] = { 0.0, 1.0, 1.0, 0.0, 1.0, 0.0 };
    static const float SIDE[6]  = { -1.0, -1.0, 1.0, -1.0, 1.0, 1.0 };

    uint corner = vertex_id % 6u;
    float end_t = END_T[corner];
    float side = SIDE[corner];
    float cap_sign = end_t * 2.0 - 1.0;

    float2 delta = px_b - px_a;
    float seg_len = length(delta);
    float2 dir = (seg_len < 1e-4) ? float2(1.0, 0.0) : (delta / seg_len);
    float2 normal = float2(-dir.y, dir.x);

    float half_width = max(dl_pc.thickness_px, 0.5) * 0.5;
    float aa_margin = 1.0;
    float half_ext = half_width + aa_margin;

    float2 offset_px = normal * (side * half_ext) + dir * (cap_sign * half_width);
    float2 offset_ndc = offset_px * (2.0 * inv_viewport);

    float4 base_clip = (end_t < 0.5) ? clip_a : clip_b;
    base_clip.xy += offset_ndc * base_clip.w;
    if (!screen_space) {
        base_clip.z = max(0.0, base_clip.z - depth_bias * base_clip.w);
    }

    out.clip_position = base_clip;
    out.color = (end_t < 0.5) ? color_a : color_b;
    out.edge_dist = side * half_ext;
    out.half_width = half_width;
    return out;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    float coverage = saturate(input.half_width + 0.5 - abs(input.edge_dist));
    float alpha = input.color.a * dl_pc.alpha_scale * coverage;
    if (alpha <= 1e-4) {
        discard;
    }
    return float4(input.color.rgb, alpha);
}
