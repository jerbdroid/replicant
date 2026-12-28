// 2D GI Seed Pass (Compute) — rasterizes emissive 2D sprites and 2D BVH occluder segments
// into `emissive_mask` (`Rgba16Float`: RGB = HDR radiance, A = opacity) and seeds the initial
// Jump Flood Algorithm buffer (`Rgba16Float`: RG = seed pixel coords or -1, B = valid, A = 1).
//
// `Gi2dSeedHeader` layout at byte offset 0 of `gi_buf` (192 bytes):
//   offset   0..64:  float4x4 inv_view_proj
//   offset  64..128: float4x4 prev_view_proj
//   offset 128..144: uint4(width, height, emitter_count, occluder_count)
//   offset 144..160: float4(pad_uv_x, pad_uv_y, pixel_world_size, prev_pad_uv_x)
//   offset 160..176: uint4(occluder_buf, bvh_node_buf, bvh_node_count, asuint(prev_pad_uv_y))
//   offset 176..192: uint4(prev_radiance_tex, linear_sampler, asuint(bounce_intensity), history_valid)
//
// `GpuEmissive2d` records start at byte offset 192 (48 bytes each):
//   offset  0: float4(pos_x, pos_y, cos_rot, sin_rot)
//   offset 16: float4(half_w, half_h, param0, asfloat(shape_kind))
//   offset 32: float4(r, g, b, opacity)

import bindless;

static const uint BVH2D_LEAF_FLAG = 0x80000000u;

struct Gi2dSeedPushConstants {
    uint gi_buf;
    uint emissive_rw_tex;
    uint jfa_rw_tex;
    uint width;
    uint height;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

[[vk::push_constant]]
ConstantBuffer<Gi2dSeedPushConstants> seed_pc;

float4x4 load_mat4(ByteAddressBuffer buf, uint byte_offset) {
    float4 c0 = asfloat(buf.Load4(byte_offset +  0u));
    float4 c1 = asfloat(buf.Load4(byte_offset + 16u));
    float4 c2 = asfloat(buf.Load4(byte_offset + 32u));
    float4 c3 = asfloat(buf.Load4(byte_offset + 48u));
    return transpose(float4x4(c0, c1, c2, c3));
}

float point_segment_dist_sq(float2 p, float2 a, float2 b) {
    float2 ab = b - a;
    float len_sq = dot(ab, ab);
    if (len_sq <= 1e-10) {
        float2 d = p - a;
        return dot(d, d);
    }
    float t = clamp(dot(p - a, ab) / len_sq, 0.0, 1.0);
    float2 proj = a + ab * t;
    float2 d = p - proj;
    return dot(d, d);
}

float emitter_sdf_world(float2 world_xy, float4 pos_rot, float4 size_shape) {
    float2 d = world_xy - pos_rot.xy;
    float c = pos_rot.z;
    float s = pos_rot.w;
    // Rotate world delta into emitter local space (transpose of rotation matrix).
    float2 local = float2(c * d.x + s * d.y, -s * d.x + c * d.y);
    float2 half_ext = max(size_shape.xy, float2(1e-4, 1e-4));
    uint shape_kind = asuint(size_shape.w);

    if (shape_kind == 1u) {
        // Circle
        float r = min(half_ext.x, half_ext.y);
        return length(local) - r;
    } else if (shape_kind == 2u) {
        // Ellipse (approximate Euclidean SDF)
        float2 q = local / half_ext;
        float k0 = length(q);
        float k1 = length(local / (half_ext * half_ext));
        return (k0 < 1e-5) ? -min(half_ext.x, half_ext.y) : (k0 * (k0 - 1.0) / max(k1, 1e-5));
    } else if (shape_kind == 3u) {
        // RoundedRect
        float r = clamp(size_shape.z, 0.0, min(half_ext.x, half_ext.y));
        float2 q = abs(local) - (half_ext - float2(r, r));
        return length(max(q, float2(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - r;
    } else if (shape_kind == 5u) {
        // Capsule
        if (half_ext.x >= half_ext.y) {
            float r = half_ext.y;
            float seg = max(half_ext.x - r, 0.0);
            float2 q = float2(max(abs(local.x) - seg, 0.0), abs(local.y));
            return length(q) - r;
        } else {
            float r = half_ext.x;
            float seg = max(half_ext.y - r, 0.0);
            float2 q = float2(abs(local.x), max(abs(local.y) - seg, 0.0));
            return length(q) - r;
        }
    }
    // Rect / default fallback
    float2 q = abs(local) - half_ext;
    return length(max(q, float2(0.0, 0.0))) + min(max(q.x, q.y), 0.0);
}

bool point_near_bvh_occluder(
    float2 world_xy,
    float radius,
    uint occ_buf_idx,
    uint occ_count,
    uint bvh_buf_idx,
    uint bvh_node_count
) {
    if (occ_count == 0u || occ_buf_idx == BINDLESS_INVALID) {
        return false;
    }
    float radius_sq = radius * radius;
    ByteAddressBuffer occ_buf = g_buffers[NonUniformResourceIndex(occ_buf_idx)];

    if (bvh_node_count > 0u && bvh_buf_idx != BINDLESS_INVALID) {
        ByteAddressBuffer bvh_buf = g_buffers[NonUniformResourceIndex(bvh_buf_idx)];
        uint stack[32];
        uint sp = 1u;
        stack[0] = 0u;
        while (sp > 0u) {
            sp -= 1u;
            uint node_idx = stack[sp];
            if (node_idx >= bvh_node_count) {
                continue;
            }
            uint node_off = node_idx * 32u;
            float4 bounds = asfloat(bvh_buf.Load4(node_off));
            if (world_xy.x < bounds.x - radius || world_xy.x > bounds.z + radius
                || world_xy.y < bounds.y - radius || world_xy.y > bounds.w + radius)
            {
                continue;
            }
            uint4 meta = bvh_buf.Load4(node_off + 16u);
            if ((meta.y & BVH2D_LEAF_FLAG) != 0u) {
                uint first_seg = meta.x;
                uint seg_count = meta.y & ~BVH2D_LEAF_FLAG;
                uint seg_end = min(first_seg + seg_count, occ_count);
                for (uint i = first_seg; i < seg_end; i++) {
                    float4 seg = asfloat(occ_buf.Load4(i * 32u));
                    if (point_segment_dist_sq(world_xy, seg.xy, seg.zw) <= radius_sq) {
                        return true;
                    }
                }
            } else if (sp + 2u <= 32u) {
                stack[sp] = meta.x;
                sp += 1u;
                stack[sp] = meta.y;
                sp += 1u;
            }
        }
        return false;
    }

    uint limit = min(occ_count, 512u);
    for (uint i = 0u; i < limit; i++) {
        float4 seg = asfloat(occ_buf.Load4(i * 32u));
        if (point_segment_dist_sq(world_xy, seg.xy, seg.zw) <= radius_sq) {
            return true;
        }
    }
    return false;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= seed_pc.width || gid.y >= seed_pc.height) {
        return;
    }
    if (seed_pc.gi_buf == BINDLESS_INVALID
        || seed_pc.emissive_rw_tex == BINDLESS_INVALID
        || seed_pc.jfa_rw_tex == BINDLESS_INVALID)
    {
        return;
    }

    ByteAddressBuffer gi_buf = g_buffers[NonUniformResourceIndex(seed_pc.gi_buf)];
    float4x4 inv_view_proj  = load_mat4(gi_buf, 0u);
    float4x4 prev_view_proj = load_mat4(gi_buf, 64u);
    uint4 dims_counts = gi_buf.Load4(128u);
    float4 pad_world  = asfloat(gi_buf.Load4(144u));
    uint4 bvh_meta    = gi_buf.Load4(160u);
    uint4 bounce_meta = gi_buf.Load4(176u);

    uint emitter_count = dims_counts.z;
    uint occluder_count = dims_counts.w;
    float2 pad_uv = pad_world.xy;
    float pixel_world_size = max(pad_world.z, 1e-4);
    float2 prev_pad_uv = float2(pad_world.w, asfloat(bvh_meta.w));

    float2 gi_uv = (float2(gid.xy) + 0.5) / float2(float(seed_pc.width), float(seed_pc.height));
    float2 screen_uv = (gi_uv - pad_uv) / max(float2(1.0, 1.0) - 2.0 * pad_uv, float2(1e-4, 1e-4));
    float2 ndc = screen_uv * 2.0 - 1.0;
    float4 world4 = mul(inv_view_proj, float4(ndc.x, ndc.y, 0.0, 1.0));
    float2 world_xy = world4.xy / max(abs(world4.w), 1e-6);

    float3 emissive_rgb = float3(0.0, 0.0, 0.0);
    float opacity = 0.0;
    float3 border_emissive_rgb = float3(0.0, 0.0, 0.0);
    bool near_emitter_border = false;
    float border_tol = pixel_world_size * 1.15;

    uint max_emitters = min(emitter_count, 1024u);
    for (uint i = 0u; i < max_emitters; i++) {
        uint off = 192u + i * 48u;
        float4 pos_rot = asfloat(gi_buf.Load4(off));
        float4 size_shape = asfloat(gi_buf.Load4(off + 16u));
        float sd = emitter_sdf_world(world_xy, pos_rot, size_shape);
        if (sd <= 0.0) {
            float4 em_rgba = asfloat(gi_buf.Load4(off + 32u));
            emissive_rgb += em_rgba.rgb;
            opacity = max(opacity, em_rgba.a);
        } else if (sd <= border_tol) {
            float4 em_rgba = asfloat(gi_buf.Load4(off + 32u));
            border_emissive_rgb += em_rgba.rgb;
            near_emitter_border = true;
        }
    }

    if (opacity < 0.5) {
        if (point_near_bvh_occluder(
            world_xy,
            pixel_world_size * 0.75,
            bvh_meta.x,
            occluder_count,
            bvh_meta.y,
            bvh_meta.z
        )) {
            opacity = 1.0;
            // Prevent an occluder segment on an emissive sprite's own border from
            // rasterizing as a 1-texel black wall that blocks the emitter's radiation.
            if (near_emitter_border) {
                emissive_rgb += border_emissive_rgb;
            }
        }
    }

    // Multi-bounce feedback: reproject opaque surfaces into previous frame's lit radiance.
    uint prev_rad_tex = bounce_meta.x;
    uint linear_smp   = bounce_meta.y;
    float bounce_int  = asfloat(bounce_meta.z);
    uint hist_valid   = bounce_meta.w;
    if (opacity > 0.5 && hist_valid != 0u && bounce_int > 1e-4 && prev_rad_tex != BINDLESS_INVALID) {
        float4 prev_clip = mul(prev_view_proj, float4(world_xy.x, world_xy.y, 0.0, 1.0));
        float2 prev_ndc = prev_clip.xy / max(abs(prev_clip.w), 1e-6);
        float2 prev_screen_uv = prev_ndc * 0.5 + 0.5;
        float2 prev_gi_uv = prev_pad_uv + prev_screen_uv * (float2(1.0, 1.0) - 2.0 * prev_pad_uv);
        if (prev_gi_uv.x >= 0.0 && prev_gi_uv.x <= 1.0 && prev_gi_uv.y >= 0.0 && prev_gi_uv.y <= 1.0) {
            float3 prev_rad = sample_texture_2d(
                prev_rad_tex,
                linear_smp,
                prev_gi_uv,
                float4(0.0, 0.0, 0.0, 0.0)
            ).rgb;
            float3 bounce = min(prev_rad * bounce_int, float3(4.0, 4.0, 4.0));
            emissive_rgb += bounce;
        }
    }

    g_rw_textures[NonUniformResourceIndex(seed_pc.emissive_rw_tex)][gid.xy] =
        float4(emissive_rgb, opacity);

    float4 jfa_seed = (opacity > 0.5)
        ? float4(float(gid.x), float(gid.y), 1.0, 1.0)
        : float4(-1.0, -1.0, 0.0, 0.0);
    g_rw_textures[NonUniformResourceIndex(seed_pc.jfa_rw_tex)][gid.xy] = jfa_seed;
}
