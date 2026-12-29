// Additive 2D light accumulation + BVH-accelerated analytical soft-shadow fragment shader.
//
// Pairs with `shaders/light_2d.slang::vs_main` and uses the exact same 32-byte push-constant
// block, repurposing the two trailing slots for `bvh_node_buf` and `bvh_node_count`.
//
// `GpuBvh2dNode` layout (32 bytes, 16-byte aligned):
//   offset  0: float4(min_x, min_y, max_x, max_y)
//   offset 16: uint4(left_or_first, right_or_count, layer_mask, _pad)
//   Leaf when `(right_or_count & 0x80000000u) != 0u`:
//     first_segment = left_or_first
//     segment_count = right_or_count & 0x7FFFFFFFu

import bindless;

static const uint LIGHT_2D_FLAG_CASTS_SHADOWS = 1u << 0u;
static const uint LIGHT_2D_FLAG_FRUSTUM       = 1u << 1u;

static const uint OCCLUDER_2D_CULL_BOTH  = 0u;
static const uint OCCLUDER_2D_CULL_FRONT = 1u;
static const uint OCCLUDER_2D_CULL_BACK  = 2u;
static const uint OCCLUDER_2D_CULL_MASK  = 0x3u;

static const uint BVH2D_LEAF_FLAG = 0x80000000u;

struct Light2dBvhPushConstants {
    uint light_buf;
    uint occluder_buf;
    uint occluder_count;
    uint header_byte_offset;
    uint light_base_byte_offset;
    uint base_light;
    uint bvh_node_buf;
    uint bvh_node_count;
    uint light_layers_tex;
    uint _pad2;
    uint _pad3;
    uint _pad4;
};

[[vk::push_constant]]
ConstantBuffer<Light2dBvhPushConstants> l2d_pc;

struct VertexOutput {
    float4 clip_position : SV_Position;
    float2 world_xy      : TEXCOORD0;
    nointerpolation float4 pos_radius_falloff : TEXCOORD1;
    nointerpolation float4 color_intensity    : TEXCOORD2;
    nointerpolation float4 cone_params          : TEXCOORD3;
    nointerpolation float3 height_softness_near : TEXCOORD4;
    nointerpolation uint   light_flags          : TEXCOORD5;
    nointerpolation uint3  shadow_mask_group_light : TEXCOORD6;
};

// Tests whether the finite 2D ray segment `origin -> target` intersects an AABB expanded by
// `pad` (equal to `softness` so soft-shadow penumbra endpoints are never clipped by BVH pruning).
bool ray_aabb_intersects_expanded(
    float2 origin,
    float2 ray_dir,
    float4 bounds,
    float pad
) {
    float2 bmin = bounds.xy - float2(pad, pad);
    float2 bmax = bounds.zw + float2(pad, pad);

    float tmin = 0.0;
    float tmax = 1.0;

    if (abs(ray_dir.x) < 1e-8) {
        if (origin.x < bmin.x || origin.x > bmax.x) {
            return false;
        }
    } else {
        float inv_x = 1.0 / ray_dir.x;
        float tx0 = (bmin.x - origin.x) * inv_x;
        float tx1 = (bmax.x - origin.x) * inv_x;
        tmin = max(tmin, min(tx0, tx1));
        tmax = min(tmax, max(tx0, tx1));
        if (tmin > tmax) {
            return false;
        }
    }

    if (abs(ray_dir.y) < 1e-8) {
        if (origin.y < bmin.y || origin.y > bmax.y) {
            return false;
        }
    } else {
        float inv_y = 1.0 / ray_dir.y;
        float ty0 = (bmin.y - origin.y) * inv_y;
        float ty1 = (bmax.y - origin.y) * inv_y;
        tmin = max(tmin, min(ty0, ty1));
        tmax = min(tmax, max(ty0, ty1));
        if (tmin > tmax) {
            return false;
        }
    }

    return true;
}

float ray_segment_visibility(float2 origin, float2 target, float2 a, float2 b, float softness) {
    float2 r = target - origin;
    float2 s = b - a;
    float rxs = r.x * s.y - r.y * s.x;
    if (abs(rxs) >= 1e-6) {
        float2 q_minus_p = a - origin;
        float t = (q_minus_p.x * s.y - q_minus_p.y * s.x) / rxs;
        float u = (q_minus_p.x * r.y - q_minus_p.y * r.x) / rxs;
        if (t > 0.001 && t < 0.999 && u >= 0.0 && u <= 1.0) {
            return 0.0;
        }
    }

    if (softness <= 1e-4) {
        return 1.0;
    }

    float dist_target = length(r);
    if (dist_target <= 1e-4) {
        return 1.0;
    }
    float2 ray_dir = r / dist_target;
    float vis = 1.0;

    float2 endpoints[2] = { a, b };
    for (int e = 0; e < 2; e++) {
        float2 to_pt = endpoints[e] - origin;
        float proj = dot(to_pt, ray_dir);
        if (proj <= 0.001 || proj >= dist_target - 0.001) {
            continue;
        }
        float tau = proj / dist_target;
        float penumbra = softness * (1.0 - tau);
        if (penumbra <= 1e-4) {
            continue;
        }
        float perp = abs(ray_dir.x * to_pt.y - ray_dir.y * to_pt.x);
        if (perp < penumbra) {
            vis = min(vis, smoothstep(0.0, penumbra, perp));
        }
    }
    return vis;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    uint pixel_occluder_id = 0u;
    if (l2d_pc.light_layers_tex != BINDLESS_INVALID) {
        uint2 pixel_meta = g_uint2_textures[NonUniformResourceIndex(l2d_pc.light_layers_tex)]
            .Load(int3(int2(input.clip_position.xy), 0));
        if ((input.shadow_mask_group_light.z & pixel_meta.x) == 0u) {
            discard;
        }
        pixel_occluder_id = pixel_meta.y;
    }

    float2 light_pos = input.pos_radius_falloff.xy;
    float  radius    = max(input.pos_radius_falloff.z, 1e-4);
    float  falloff   = max(input.pos_radius_falloff.w, 0.1);

    float2 delta = input.world_xy - light_pos;
    float dist = length(delta);
    if (dist >= radius) {
        discard;
    }

    bool   is_frustum = (input.light_flags & LIGHT_2D_FLAG_FRUSTUM) != 0u;
    float  near_dist  = input.height_softness_near.z;
    float2 forward    = normalize(input.cone_params.xy);

    float proj = 0.0;
    if (is_frustum) {
        proj = dot(delta, forward);
        if (proj < near_dist) {
            discard;
        }
    }

    float cos_outer  = input.cone_params.w;
    float cone_atten = 1.0;
    float ray_near   = 0.0;
    if (cos_outer > -0.999 && dist > 1e-4) {
        float2 dir_to_frag = delta / dist;
        float cos_angle = dot(dir_to_frag, forward);
        float cos_inner = max(input.cone_params.z, cos_outer + 1e-4);
        cone_atten = smoothstep(cos_outer, cos_inner, cos_angle);
        if (cone_atten <= 1e-4) {
            discard;
        }
        if (is_frustum) {
            ray_near = near_dist / max(cos_angle, 1e-4);
        }
    } else if (is_frustum) {
        ray_near = near_dist;
    }

    float norm_d = is_frustum
        ? saturate((dist - ray_near) / max(radius - ray_near, 1e-4))
        : (dist / radius);
    float radial = pow(saturate(1.0 - norm_d * norm_d), falloff);

    float visibility = 1.0;
    if ((input.light_flags & LIGHT_2D_FLAG_CASTS_SHADOWS) != 0u
        && l2d_pc.occluder_count > 0u
        && l2d_pc.occluder_buf != BINDLESS_INVALID
        && l2d_pc.bvh_node_count > 0u
        && l2d_pc.bvh_node_buf != BINDLESS_INVALID)
    {
        float2 shadow_origin = light_pos;
        if (is_frustum) {
            float t_near = clamp(near_dist / max(proj, 1e-4), 0.0, 1.0);
            shadow_origin = lerp(light_pos, input.world_xy, t_near);
        }
        float2 shadow_ray = input.world_xy - shadow_origin;
        ByteAddressBuffer occ_buf = g_buffers[NonUniformResourceIndex(l2d_pc.occluder_buf)];
        ByteAddressBuffer bvh_buf = g_buffers[NonUniformResourceIndex(l2d_pc.bvh_node_buf)];
        float softness = max(input.height_softness_near.y, 0.0);
        uint light_shadow_mask = input.shadow_mask_group_light.x;
        uint light_shadow_group = input.shadow_mask_group_light.y;

        uint stack[32];
        uint sp = 1u;
        stack[0] = 0u;

        while (sp > 0u) {
            sp -= 1u;
            uint node_idx = stack[sp];
            if (node_idx >= l2d_pc.bvh_node_count) {
                continue;
            }
            uint node_off = node_idx * 32u;
            uint4 node_meta = bvh_buf.Load4(node_off + 16u);
            if ((light_shadow_mask & node_meta.z) == 0u) {
                continue;
            }
            float4 bounds = asfloat(bvh_buf.Load4(node_off));
            if (!ray_aabb_intersects_expanded(shadow_origin, shadow_ray, bounds, softness)) {
                continue;
            }

            if ((node_meta.y & BVH2D_LEAF_FLAG) != 0u) {
                uint first_seg = node_meta.x;
                uint seg_count = node_meta.y & ~BVH2D_LEAF_FLAG;
                uint seg_end = min(first_seg + seg_count, l2d_pc.occluder_count);
                for (uint i = first_seg; i < seg_end; i++) {
                    uint occ_off = i * 32u;
                    uint4 meta = occ_buf.Load4(occ_off + 16u);
                    if ((light_shadow_mask & meta.x) == 0u) {
                        continue;
                    }
                    if (light_shadow_group != 0u && light_shadow_group == meta.z) {
                        continue;
                    }
                    if (pixel_occluder_id != 0u && pixel_occluder_id == meta.w) {
                        continue;
                    }
                    float4 seg = asfloat(occ_buf.Load4(occ_off));
                    float seg_softness = softness;
                    uint cull_mode = meta.y & OCCLUDER_2D_CULL_MASK;
                    if (cull_mode != OCCLUDER_2D_CULL_BOTH) {
                        float2 s = seg.zw - seg.xy;
                        float2 outward_n = float2(s.y, -s.x);
                        float facing = dot(seg.xy - shadow_origin, outward_n);
                        float target_side = dot(seg.xy - input.world_xy, outward_n);
                        if (cull_mode == OCCLUDER_2D_CULL_FRONT && (facing <= 0.0 || target_side >= 0.0)) {
                            continue;
                        }
                        if (cull_mode == OCCLUDER_2D_CULL_BACK && (facing >= 0.0 || target_side <= 0.0)) {
                            continue;
                        }
                        float s_len = length(s);
                        if (s_len > 1e-4) {
                            seg_softness = min(seg_softness, abs(facing) / s_len);
                        }
                    }
                    visibility *= ray_segment_visibility(shadow_origin, input.world_xy, seg.xy, seg.zw, seg_softness);
                    if (visibility <= 0.002) {
                        visibility = 0.0;
                        sp = 0u;
                        break;
                    }
                }
            } else {
                if (sp + 2u <= 32u) {
                    stack[sp] = node_meta.x;
                    sp += 1u;
                    stack[sp] = node_meta.y;
                    sp += 1u;
                }
            }
        }
    }

    float3 radiance = input.color_intensity.rgb * (input.color_intensity.a * radial * cone_atten * visibility);
    return float4(radiance, 1.0);
}
