// 2D Radiance Cascades compute shader (top-down cascade trace + bilinear angular merge).
//
// Each cascade level `c` (`0 <= c < cascade_count`) packs its directional probes into a
// fixed-size `(gi_w * 2, gi_h * 2)` `Rgba16Float` atlas:
//   - Probe grid: `(probes_x, probes_y) = (gi_w >> c, gi_h >> c)`
//   - Angular grid per probe: `ang_dim = 2 << c` (so `c=0` -> 2x2 = 4 rays, `c=1` -> 4x4 = 16 rays, ...)
//   - Probe `(px, py)` stores its angular ray `(ax, ay)` at atlas pixel
//     `(px * ang_dim + ax, py * ang_dim + ay)`.
//   - RGB = radiance, A = visibility (1.0 = unoccluded, 0.0 = hit).

import bindless;

static const float TAU = 6.28318530718;

struct Gi2dCascadePushConstants {
    uint emissive_tex;
    uint sdf_tex;
    uint upper_cascade_tex; // BINDLESS_INVALID for top-most cascade
    uint dst_rw_tex;
    uint gi_width;
    uint gi_height;
    uint cascade_index;
    uint cascade_count;
};

[[vk::push_constant]]
ConstantBuffer<Gi2dCascadePushConstants> rc_pc;

float4 sample_upper_probe(
    Texture2D upper_tex,
    int2 probe_coord,
    int2 upper_probes,
    uint upper_ang_dim,
    uint base_ang_idx
) {
    int2 clamped = clamp(probe_coord, int2(0, 0), upper_probes - int2(1, 1));
    int2 tile_origin = clamped * int(upper_ang_dim);
    // Average the 4 child angular rays in the upper cascade corresponding to `base_ang_idx`.
    float4 sum = float4(0.0, 0.0, 0.0, 0.0);
    for (uint k = 0u; k < 4u; k++) {
        uint idx = base_ang_idx * 4u + k;
        uint ax = idx % upper_ang_dim;
        uint ay = idx / upper_ang_dim;
        sum += upper_tex.Load(int3(tile_origin + int2(int(ax), int(ay)), 0));
    }
    return sum * 0.25;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_main(uint3 gid : SV_DispatchThreadID) {
    uint atlas_w = rc_pc.gi_width * 2u;
    uint atlas_h = rc_pc.gi_height * 2u;
    if (gid.x >= atlas_w || gid.y >= atlas_h) {
        return;
    }
    if (rc_pc.emissive_tex == BINDLESS_INVALID
        || rc_pc.sdf_tex == BINDLESS_INVALID
        || rc_pc.dst_rw_tex == BINDLESS_INVALID)
    {
        return;
    }

    uint c = rc_pc.cascade_index;
    uint ang_dim = 2u << c;
    uint ray_count = ang_dim * ang_dim;
    uint probe_spacing = 1u << c;

    uint2 probe_xy = gid.xy / ang_dim;
    uint2 ang_xy = gid.xy % ang_dim;
    uint ray_idx = ang_xy.y * ang_dim + ang_xy.x;

    // Probe center in GI pixel coordinates.
    float2 probe_pos = (float2(probe_xy) + 0.5) * float(probe_spacing);

    float angle = (float(ray_idx) + 0.5) * (TAU / float(ray_count));
    float2 ray_dir = float2(cos(angle), sin(angle));

    // Scale cascade intervals to a consistent fraction of the viewport regardless of
    // `gi_resolution_scale` or `cascade_count`, with slight overlap to prevent ringing.
    float max_range = max(float(max(rc_pc.gi_width, rc_pc.gi_height)) * 0.65, 16.0);
    float top_scale = float(1u << (2u * max(rc_pc.cascade_count, 1u) - 2u));
    float interval_base = max_range / max(top_scale, 1.0);
    float t_start = (c == 0u) ? 0.0 : interval_base * float(1u << (2u * (c - 1u))) * 0.92;
    float t_end   = interval_base * float(1u << (2u * c));

    Texture2D emissive_tex = g_textures[NonUniformResourceIndex(rc_pc.emissive_tex)];
    Texture2D sdf_tex      = g_textures[NonUniformResourceIndex(rc_pc.sdf_tex)];
    int2 gi_max = int2(int(rc_pc.gi_width) - 1, int(rc_pc.gi_height) - 1);

    float3 radiance = float3(0.0, 0.0, 0.0);
    float visibility = 1.0;

    float t = t_start;
    for (uint step = 0u; step < 48u; step++) {
        if (t > t_end) {
            break;
        }
        float2 p = probe_pos + ray_dir * t;
        if (p.x < 0.0 || p.y < 0.0 || p.x >= float(rc_pc.gi_width) || p.y >= float(rc_pc.gi_height)) {
            break;
        }
        int2 ip = clamp(int2(floor(p)), int2(0, 0), gi_max);
        float4 sdf_val = sdf_tex.Load(int3(ip, 0));
        float dist = sdf_val.x;

        if (dist < 0.75) {
            float4 em = emissive_tex.Load(int3(ip, 0));
            if (em.a > 0.5) {
                // Smooth radial attenuation fading to zero at `max_range` (no hard box cutoff).
                float u = saturate(t / max_range);
                float atten = pow(saturate(1.0 - u), 1.6) / (1.0 + u * 2.5);
                radiance = em.rgb * atten;
                visibility = 0.0;
                break;
            }
            t += 0.75;
        } else {
            t += max(dist * 0.9, 0.75);
        }
    }

    // Merge unoccluded interval with bilinearly interpolated upper cascade.
    if (visibility > 0.5
        && c + 1u < rc_pc.cascade_count
        && rc_pc.upper_cascade_tex != BINDLESS_INVALID)
    {
        Texture2D upper_tex = g_textures[NonUniformResourceIndex(rc_pc.upper_cascade_tex)];
        uint upper_ang_dim = 2u << (c + 1u);
        int2 upper_probes = max(int2(int(rc_pc.gi_width >> (c + 1u)), int(rc_pc.gi_height >> (c + 1u))), int2(1, 1));

        // Map current probe position into upper-cascade probe coordinates.
        float2 upper_coord = (probe_pos / float(1u << (c + 1u))) - 0.5;
        int2 base_p = int2(floor(upper_coord));
        float2 frac = saturate(upper_coord - float2(base_p));

        float4 p00 = sample_upper_probe(upper_tex, base_p + int2(0, 0), upper_probes, upper_ang_dim, ray_idx);
        float4 p10 = sample_upper_probe(upper_tex, base_p + int2(1, 0), upper_probes, upper_ang_dim, ray_idx);
        float4 p01 = sample_upper_probe(upper_tex, base_p + int2(0, 1), upper_probes, upper_ang_dim, ray_idx);
        float4 p11 = sample_upper_probe(upper_tex, base_p + int2(1, 1), upper_probes, upper_ang_dim, ray_idx);

        float4 merged = lerp(lerp(p00, p10, frac.x), lerp(p01, p11, frac.x), frac.y);
        radiance += merged.rgb * visibility;
        visibility *= merged.a;
    }

    g_rw_textures[NonUniformResourceIndex(rc_pc.dst_rw_tex)][gid.xy] =
        float4(radiance, visibility);
}
