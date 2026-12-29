// Additive 2D light accumulation + analytical soft-shadow shader for Replicant.
//
// Draws 1 bounding quad per visible `PointLight2d` (`draw(6, light_count, 0, 0)`).
// Reads:
//   - 64-byte `ViewHeader2d` (`float4x4 view_proj`) at offset 0 of `pc.light_buf`
//   - 80-byte `GpuLight2d` records starting at offset 64 of `pc.light_buf`
//   - Optional 32-byte `GpuOccluderSegment2d` records from `pc.occluder_buf`:
//       offset  0: float4(ax, ay, bx, by)
//       offset 16: uint4(shadow_layers, flags, shadow_group, occluder_id)
//
// `GpuLight2d` layout (80 bytes, 16-byte aligned):
//   float4 pos_radius_falloff  (offset  0: x, y, radius, falloff)
//   float4 color_intensity     (offset 16: r, g, b, intensity)
//   float4 cone_params         (offset 32: dir_x, dir_y, cos_inner, cos_outer)
//   float4 extra               (offset 48: height_z, shadow_softness, asfloat(flags), near_dist)
//   uint4  shadow_meta         (offset 64: shadow_mask, shadow_group, light_mask, _pad1)

import bindless;

static const uint LIGHT_2D_FLAG_CASTS_SHADOWS = 1u << 0u;
static const uint LIGHT_2D_FLAG_FRUSTUM       = 1u << 1u;

static const uint OCCLUDER_2D_CULL_BOTH  = 0u;
static const uint OCCLUDER_2D_CULL_FRONT = 1u;
static const uint OCCLUDER_2D_CULL_BACK  = 2u;
static const uint OCCLUDER_2D_CULL_MASK  = 0x3u;

struct Light2dPushConstants {
    uint light_buf;
    uint occluder_buf;
    uint occluder_count;
    uint header_byte_offset;
    uint light_base_byte_offset;
    uint base_light;
    uint _pad0;
    uint _pad1;
    uint light_layers_tex;
    uint _pad2;
    uint _pad3;
    uint _pad4;
};

[[vk::push_constant]]
ConstantBuffer<Light2dPushConstants> l2d_pc;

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

float4x4 load_mat4(ByteAddressBuffer buf, uint byte_offset) {
    float4 c0 = asfloat(buf.Load4(byte_offset +  0u));
    float4 c1 = asfloat(buf.Load4(byte_offset + 16u));
    float4 c2 = asfloat(buf.Load4(byte_offset + 32u));
    float4 c3 = asfloat(buf.Load4(byte_offset + 48u));
    return transpose(float4x4(c0, c1, c2, c3));
}

// Tests whether the 2D ray from `origin` to `target` intersects segment `(a, b)`.
// Returns `0.0` if fully blocked, `1.0` if unoccluded, or a smooth soft-penumbra factor.
// Uses exact perpendicular distance from segment endpoints to the ray so nearly-collinear
// light/occluder configurations cannot divide by tiny `t` or cast shadows behind the light.
float ray_segment_visibility(float2 origin, float2 target, float2 a, float2 b, float softness) {
    float2 r = target - origin;
    float2 s = b - a;
    float rxs = r.x * s.y - r.y * s.x;
    if (abs(rxs) >= 1e-6) {
        float2 q_minus_p = a - origin;
        float t = (q_minus_p.x * s.y - q_minus_p.y * s.x) / rxs;
        float u = (q_minus_p.x * r.y - q_minus_p.y * r.x) / rxs;
        // Only occlude if the segment sits strictly between the light and the fragment.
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

    // For a circular area light of radius `softness`, the penumbra half-width projected
    // onto the occluder plane at fraction `tau = proj / dist_target` is `softness * (1 - tau)`.
    // Only endpoints strictly between the light and the fragment can cast a shadow.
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

[shader("vertex")]
VertexOutput vs_main(uint vertex_id : SV_VertexID, uint instance_id : SV_InstanceID) {
    VertexOutput out;

    static const float2 CORNERS[6] = {
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2( 1.0,  1.0),
        float2(-1.0, -1.0),
        float2( 1.0,  1.0),
        float2(-1.0,  1.0),
    };
    float2 corner = CORNERS[vertex_id % 6u];

    ByteAddressBuffer buf = g_buffers[NonUniformResourceIndex(l2d_pc.light_buf)];
    float4x4 view_proj = load_mat4(buf, l2d_pc.header_byte_offset);

    uint idx = l2d_pc.base_light + instance_id;
    uint off = l2d_pc.light_base_byte_offset + idx * 80u;

    float4 pos_rf      = asfloat(buf.Load4(off +  0u));
    float4 col_in      = asfloat(buf.Load4(off + 16u));
    float4 cone        = asfloat(buf.Load4(off + 32u));
    uint4  extra       = buf.Load4(off + 48u);
    uint4  shadow_meta = buf.Load4(off + 64u);

    uint  flags     = extra.z;
    bool  is_frustum = (flags & LIGHT_2D_FLAG_FRUSTUM) != 0u;
    float near_dist  = is_frustum ? max(asfloat(extra.w), 0.0) : 0.0;

    float2 world_xy;
    if (cone.w > -0.999) {
        // Tight oriented bounding quad around the 2D spotlight cone / frustum to minimize fragment overdraw.
        float2 forward = normalize(cone.xy);
        float2 right   = float2(-forward.y, forward.x);
        float  radius  = pos_rf.z;
        float  cos_o   = clamp(cone.w, -1.0, 1.0);
        float  sin_o   = sqrt(max(0.0, 1.0 - cos_o * cos_o));
        float  min_f   = is_frustum ? near_dist : min(0.0, radius * cos_o);
        float  max_f   = radius;
        float  half_r  = (cos_o < 0.0) ? radius : (radius * sin_o);
        float  f       = lerp(min_f, max_f, corner.x * 0.5 + 0.5);
        float  r       = corner.y * half_r;
        world_xy = pos_rf.xy + forward * f + right * r;
    } else {
        world_xy = pos_rf.xy + corner * pos_rf.z;
    }
    out.clip_position = mul(view_proj, float4(world_xy.x, world_xy.y, 0.0, 1.0));
    out.world_xy = world_xy;
    out.pos_radius_falloff = pos_rf;
    out.color_intensity = col_in;
    out.cone_params = cone;
    out.height_softness_near = float3(asfloat(extra.x), asfloat(extra.y), near_dist);
    out.light_flags = flags;
    out.shadow_mask_group_light = shadow_meta.xyz;
    return out;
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

    // Optional planar near-clip for 2D cone frustum lights.
    float proj = 0.0;
    if (is_frustum) {
        proj = dot(delta, forward);
        if (proj < near_dist) {
            discard;
        }
    }

    // Optional 2D spotlight cone attenuation.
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
            // Distance along this ray from the virtual apex to the flat near plane.
            ray_near = near_dist / max(cos_angle, 1e-4);
        }
    } else if (is_frustum) {
        ray_near = near_dist;
    }

    // Smooth radial attenuation (1.0 at the near boundary, 0.0 at `dist == radius`).
    float norm_d = is_frustum
        ? saturate((dist - ray_near) / max(radius - ray_near, 1e-4))
        : (dist / radius);
    float radial = pow(saturate(1.0 - norm_d * norm_d), falloff);

    // Optional 2D analytical soft shadows against visible occluder segments.
    // For frustum lights, clip the shadow ray origin to the near plane so occluders
    // behind the emitter aperture do not block the beam while preserving cone divergence.
    float visibility = 1.0;
    if ((input.light_flags & LIGHT_2D_FLAG_CASTS_SHADOWS) != 0u
        && l2d_pc.occluder_count > 0u
        && l2d_pc.occluder_buf != BINDLESS_INVALID)
    {
        float2 shadow_origin = light_pos;
        if (is_frustum) {
            float t_near = clamp(near_dist / max(proj, 1e-4), 0.0, 1.0);
            shadow_origin = lerp(light_pos, input.world_xy, t_near);
        }
        ByteAddressBuffer occ_buf = g_buffers[NonUniformResourceIndex(l2d_pc.occluder_buf)];
        float softness = input.height_softness_near.y;
        uint light_shadow_mask = input.shadow_mask_group_light.x;
        uint light_shadow_group = input.shadow_mask_group_light.y;
        uint count = min(l2d_pc.occluder_count, 512u);
        for (uint i = 0u; i < count; i++) {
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
                // Taper penumbra softness to zero at grazing angles (`facing -> 0`) so shadows
                // never bleed or pop when the light approaches the plane of a culled edge.
                float s_len = length(s);
                if (s_len > 1e-4) {
                    seg_softness = min(seg_softness, abs(facing) / s_len);
                }
            }
            visibility *= ray_segment_visibility(shadow_origin, input.world_xy, seg.xy, seg.zw, seg_softness);
            if (visibility <= 0.002) {
                visibility = 0.0;
                break;
            }
        }
    }

    float3 radiance = input.color_intensity.rgb * (input.color_intensity.a * radial * cone_atten * visibility);
    return float4(radiance, 1.0);
}
