// World-space 2D bindless mega-batched sprite shader for Replicant.
//
// Reads a 64-byte `ViewHeader2d` (`float4x4 view_proj`) at `pc.header_byte_offset`
// and 64-byte `GpuSpriteInstance` records starting at `pc.instance_base_byte_offset`
// from the global bindless `g_buffers[]` heap with zero vertex buffers
// (`draw(6, instance_count, 0, 0)`).
//
// `GpuSpriteInstance` layout (64 bytes, 16-byte aligned):
//   float4 basis_xy    (offset  0: col0.x, col0.y, col1.x, col1.y; scaled by world size)
//   float4 origin_z    (offset 16: origin.x, origin.y, world_z, shape_param0)
//   uint   uv_min_pack (offset 32: u16x2 unorm16, top-left texel UV)
//   uint   uv_max_pack (offset 36: u16x2 unorm16, bottom-right texel UV)
//   uint   color_rgba8 (offset 40: RGBA8 sRGB-encoded tint: r | g<<8 | b<<16 | a<<24)
//   uint   flags       (offset 44: bit 0 = SOLID, bit 1 = FLIP_X, bit 2 = FLIP_Y,
//                                  bit 3 = SHAPE_HARD_EDGE, bits 4..7 = SpriteShapeKind)
//   uint   texture_idx (offset 48: BindlessTextureIndex or BINDLESS_INVALID)
//   uint   sampler_idx (offset 52: BindlessSamplerIndex)
//   uint   normal_idx  (offset 56: optional 2D lighting normal map)
//   uint   custom_data (offset 60: packed shape_param1, e.g. sides | (unorm16 << 16))
//
// Push constants (32 bytes):
//   uint sprite_buf                (offset  0, BindlessStorageBufferIndex)
//   uint header_byte_offset        (offset  4, byte offset of ViewHeader2d)
//   uint instance_base_byte_offset (offset  8, byte offset of GpuSpriteInstance[0])
//   uint base_instance             (offset 12, starting instance index for this batch)
//   uint pc_flags                  (offset 16, bit 0: OUTPUT_LINEAR_FOR_SRGB,
//                                              bit 1: PREMULTIPLY_COVERAGE)
//   uint _pad0                     (offset 20)
//   uint _pad1                     (offset 24)
//   uint _pad2                     (offset 28)

import bindless;

static const uint SPRITE_FLAG_SOLID           = 1u << 0u;
static const uint SPRITE_FLAG_FLIP_X          = 1u << 1u;
static const uint SPRITE_FLAG_FLIP_Y          = 1u << 2u;
static const uint SPRITE_FLAG_SHAPE_HARD_EDGE = 1u << 3u;
static const uint SPRITE_FLAG_SHAPE_SHIFT     = 4u;
static const uint SPRITE_FLAG_SHAPE_MASK      = 0xFu << SPRITE_FLAG_SHAPE_SHIFT;

static const uint SPRITE_SHAPE_RECT            = 0u;
static const uint SPRITE_SHAPE_CIRCLE          = 1u;
static const uint SPRITE_SHAPE_ELLIPSE         = 2u;
static const uint SPRITE_SHAPE_ROUNDED_RECT    = 3u;
static const uint SPRITE_SHAPE_RING            = 4u;
static const uint SPRITE_SHAPE_CAPSULE         = 5u;
static const uint SPRITE_SHAPE_TRIANGLE        = 6u;
static const uint SPRITE_SHAPE_REGULAR_POLYGON = 7u;
static const uint SPRITE_SHAPE_STAR            = 8u;

static const uint PC_FLAG_OUTPUT_LINEAR        = 1u << 0u;
static const uint PC_FLAG_PREMULTIPLY_COVERAGE = 1u << 1u;

static const float PI = 3.14159265359;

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
    float2 local_pos                  : TEXCOORD4;
    nointerpolation float2 half_size  : TEXCOORD5;
    nointerpolation float shape_p0    : TEXCOORD6;
    nointerpolation uint  shape_p1    : TEXCOORD7;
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

float sd_triangle(float2 p, float2 p0, float2 p1, float2 p2) {
    float2 e0 = p1 - p0;
    float2 e1 = p2 - p1;
    float2 e2 = p0 - p2;
    float2 v0 = p - p0;
    float2 v1 = p - p1;
    float2 v2 = p - p2;
    float2 pq0 = v0 - e0 * clamp(dot(v0, e0) / max(dot(e0, e0), 1e-8), 0.0, 1.0);
    float2 pq1 = v1 - e1 * clamp(dot(v1, e1) / max(dot(e1, e1), 1e-8), 0.0, 1.0);
    float2 pq2 = v2 - e2 * clamp(dot(v2, e2) / max(dot(e2, e2), 1e-8), 0.0, 1.0);
    float s = sign(e0.x * e2.y - e0.y * e2.x);
    float2 d = min(
        min(
            float2(dot(pq0, pq0), s * (v0.x * e0.y - v0.y * e0.x)),
            float2(dot(pq1, pq1), s * (v1.x * e1.y - v1.y * e1.x))
        ),
        float2(dot(pq2, pq2), s * (v2.x * e2.y - v2.y * e2.x))
    );
    return -sqrt(d.x) * sign(d.y);
}

float sd_regular_polygon(float2 p, float radius, float sides, float rotation_rad, float corner_norm) {
    float c = cos(rotation_rad);
    float s = sin(rotation_rad);
    float2 q = float2(c * p.x + s * p.y, -s * p.x + c * p.y);

    float an = PI / sides;
    float sector = 2.0 * an;
    float a = atan2(q.x, q.y);
    float shifted = a - an;
    float folded = shifted - sector * floor((shifted + an) / sector);
    float r_len = length(q);
    float2 pe = float2(abs(sin(folded)), cos(folded)) * r_len;

    float apothem = radius * cos(an);
    float cr = clamp(corner_norm, 0.0, 1.0) * apothem;
    float eff_apothem = apothem - cr;
    float half_edge = eff_apothem * tan(an);

    float2 d_vec = float2(pe.x - half_edge, pe.y - eff_apothem);
    float edge_dist = (pe.x > half_edge) ? length(d_vec) : (pe.y - eff_apothem);
    return edge_dist - cr;
}

float sd_star(float2 p, float radius, float points, float inner_ratio, float rotation_rad) {
    float c = cos(rotation_rad);
    float s = sin(rotation_rad);
    float2 q = float2(c * p.x + s * p.y, -s * p.x + c * p.y);

    float an = PI / points;
    float sector = 2.0 * an;
    float a = atan2(q.x, q.y);
    float folded = abs(a - sector * floor((a + an) / sector));
    float2 pe = float2(sin(folded), cos(folded)) * length(q);

    float2 tip = float2(0.0, radius);
    float2 valley = float2(sin(an), cos(an)) * (radius * inner_ratio);
    float2 ab = valley - tip;
    float2 ap = pe - tip;
    float t = clamp(dot(ap, ab) / max(dot(ab, ab), 1e-8), 0.0, 1.0);
    float dist = length(ap - ab * t);
    float side = (ab.x * ap.y - ab.y * ap.x >= 0.0) ? 1.0 : -1.0;
    return dist * side;
}

float sd_sprite_shape(uint shape_kind, float2 p, float2 hs, float p0, uint p1) {
    if (shape_kind == SPRITE_SHAPE_CIRCLE) {
        return length(p) - min(hs.x, hs.y);
    }
    if (shape_kind == SPRITE_SHAPE_ELLIPSE) {
        float2 ab = max(hs, float2(1e-5, 1e-5));
        float2 q = p / ab;
        float k0 = length(q);
        if (k0 < 1e-6) {
            return -min(ab.x, ab.y);
        }
        float k1 = length(q / ab);
        return k0 * (k0 - 1.0) / max(k1, 1e-6);
    }
    if (shape_kind == SPRITE_SHAPE_ROUNDED_RECT) {
        float r = clamp(p0, 0.0, min(hs.x, hs.y));
        float2 q = abs(p) - (hs - float2(r, r));
        return length(max(q, float2(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - r;
    }
    if (shape_kind == SPRITE_SHAPE_RING) {
        float r_outer = min(hs.x, hs.y);
        float t = clamp(p0, 0.0, r_outer);
        float half_t = 0.5 * t;
        float r_mid = r_outer - half_t;
        return abs(length(p) - r_mid) - half_t;
    }
    if (shape_kind == SPRITE_SHAPE_CAPSULE) {
        float r = min(hs.x, hs.y);
        float2 q = p;
        if (hs.x >= hs.y) {
            float half_seg = hs.x - r;
            q.x -= clamp(q.x, -half_seg, half_seg);
        } else {
            float half_seg = hs.y - r;
            q.y -= clamp(q.y, -half_seg, half_seg);
        }
        return length(q) - r;
    }
    if (shape_kind == SPRITE_SHAPE_TRIANGLE) {
        float apex_x = clamp(p0, -0.5, 0.5) * 2.0 * hs.x;
        return sd_triangle(p, float2(-hs.x, -hs.y), float2(hs.x, -hs.y), float2(apex_x, hs.y));
    }
    if (shape_kind == SPRITE_SHAPE_REGULAR_POLYGON) {
        float sides = float(max(p1 & 0xFFu, 3u));
        float corner_norm = float((p1 >> 16u) & 0xFFFFu) / 65535.0;
        return sd_regular_polygon(p, min(hs.x, hs.y), sides, p0, corner_norm);
    }
    if (shape_kind == SPRITE_SHAPE_STAR) {
        float points = float(max(p1 & 0xFFu, 3u));
        float inner_ratio = clamp(float((p1 >> 16u) & 0xFFFFu) / 65535.0, 0.05, 0.99);
        return sd_star(p, min(hs.x, hs.y), points, inner_ratio, p0);
    }
    return -1.0;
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

    float2 world_size = float2(length(col0), length(col1));
    float2 half_size = world_size * 0.5;

    out.clip_position = mul(view_proj, world_pos);
    out.uv = lerp(uv_min, uv_max, uv_t);
    out.color = color;
    out.texture_idx = raw3.x;
    out.sampler_idx = raw3.y;
    out.sprite_flags = flags;
    out.local_pos = (corner - float2(0.5, 0.5)) * world_size;
    out.half_size = half_size;
    out.shape_p0 = origin_z.w;
    out.shape_p1 = raw3.w;
    return out;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    float4 out_color;
    if ((input.sprite_flags & SPRITE_FLAG_SOLID) != 0u || input.texture_idx == BINDLESS_INVALID) {
        out_color = input.color;
    } else {
        float4 texel = sample_texture_2d(
            input.texture_idx,
            input.sampler_idx,
            input.uv,
            float4(1.0, 1.0, 1.0, 1.0)
        );
        out_color = input.color * texel;
    }

    uint shape_kind = (input.sprite_flags & SPRITE_FLAG_SHAPE_MASK) >> SPRITE_FLAG_SHAPE_SHIFT;
    if (shape_kind != SPRITE_SHAPE_RECT) {
        float d = sd_sprite_shape(
            shape_kind,
            input.local_pos,
            input.half_size,
            input.shape_p0,
            input.shape_p1
        );
        float coverage;
        if ((input.sprite_flags & SPRITE_FLAG_SHAPE_HARD_EDGE) != 0u) {
            coverage = (d <= 0.0) ? 1.0 : 0.0;
        } else {
            float aa = max(fwidth(d), 1e-5);
            coverage = 1.0 - smoothstep(-0.5 * aa, 0.5 * aa, d);
        }
        if (coverage <= 0.001) {
            discard;
        }
        out_color.a *= coverage;
        if ((sp_pc.pc_flags & PC_FLAG_PREMULTIPLY_COVERAGE) != 0u) {
            out_color.rgb *= coverage;
        }
    }

    return out_color;
}
