// Compute shader baking a procedural HDR sky environment into a 6-face cubemap (Rgba16Float)
// via a 2D-array storage view (`g_rw_texture_arrays[]`, binding 6).
//
// Push constants (80 bytes <= MAX_PUSH_CONSTANT_BYTES):
//   float4 zenith_color_intensity (offset 0)
//   float4 horizon_color_sun_size (offset 16)
//   float4 ground_color_sun_int   (offset 32)
//   float4 sun_dir_unused         (offset 48)
//   uint   dst_rw_array_tex       (offset 64)
//   uint   size                   (offset 68)
//   uint   _pad0                  (offset 72)
//   uint   _pad1                  (offset 76)

import bindless;

struct ProceduralSkyCubePushConstants {
    float4 zenith_color_intensity;
    float4 horizon_color_sun_size;
    float4 ground_color_sun_int;
    float4 sun_dir_unused;
    uint   dst_rw_array_tex;
    uint   size;
    uint   _pad0;
    uint   _pad1;
};

[[vk::push_constant]]
ConstantBuffer<ProceduralSkyCubePushConstants> sky_pc;

float3 cubemap_direction(uint face, float2 uv) {
    if (face == 0u) return normalize(float3( 1.0, -uv.y, -uv.x));
    if (face == 1u) return normalize(float3(-1.0, -uv.y,  uv.x));
    if (face == 2u) return normalize(float3( uv.x,  1.0,  uv.y));
    if (face == 3u) return normalize(float3( uv.x, -1.0, -uv.y));
    if (face == 4u) return normalize(float3( uv.x, -uv.y,  1.0));
    return normalize(float3(-uv.x, -uv.y, -1.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= sky_pc.size || gid.y >= sky_pc.size || gid.z >= 6u
        || sky_pc.dst_rw_array_tex == BINDLESS_INVALID) {
        return;
    }

    float2 uv = ((float2(gid.xy) + 0.5) / float(max(sky_pc.size, 1u))) * 2.0 - 1.0;
    float3 dir = cubemap_direction(gid.z, uv);

    float3 zenith  = sky_pc.zenith_color_intensity.rgb;
    float3 horizon = sky_pc.horizon_color_sun_size.rgb;
    float3 ground  = sky_pc.ground_color_sun_int.rgb;
    float  sky_int = sky_pc.zenith_color_intensity.w;

    float3 color;
    if (dir.y >= 0.0) {
        float t = pow(saturate(dir.y), 0.55);
        color = lerp(horizon, zenith, t);
    } else {
        float t = pow(saturate(-dir.y), 0.45);
        color = lerp(horizon * 0.75, ground, t);
    }

    // Add soft sun halo + HDR sun disk.
    float3 sun_dir = normalize(sky_pc.sun_dir_unused.xyz);
    float sun_cos = dot(dir, sun_dir);
    float sun_size = max(sky_pc.horizon_color_sun_size.w, 1e-4);
    float sun_int  = max(sky_pc.ground_color_sun_int.w, 0.0);
    float disk = smoothstep(cos(sun_size * 1.4), cos(sun_size * 0.6), sun_cos);
    float halo = pow(saturate(sun_cos), 64.0) * 0.35;
    float3 sun_tint = float3(1.0, 0.96, 0.88);
    color = color * sky_int + sun_tint * (disk * sun_int + halo * max(sky_int, 0.5));

    g_rw_texture_arrays[NonUniformResourceIndex(sky_pc.dst_rw_array_tex)][uint3(gid.xy, gid.z)] =
        float4(max(color, float3(0.0, 0.0, 0.0)), 1.0);
}
