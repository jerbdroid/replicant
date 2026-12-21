// Compute shader convolving an HDR environment cubemap (`g_cubemaps[]`, binding 5) into
// a diffuse irradiance cubemap (`g_rw_texture_arrays[]`, binding 6).
//
// Push constants (16 bytes <= MAX_PUSH_CONSTANT_BYTES):
//   uint src_cubemap      (offset 0, binding 5)
//   uint linear_sampler   (offset 4, binding 1)
//   uint dst_rw_array_tex (offset 8, binding 6)
//   uint size             (offset 12)

import bindless;

static const float PI = 3.14159265359;

struct IrradiancePushConstants {
    uint src_cubemap;
    uint linear_sampler;
    uint dst_rw_array_tex;
    uint size;
};

[[vk::push_constant]]
ConstantBuffer<IrradiancePushConstants> irr_pc;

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
    if (gid.x >= irr_pc.size || gid.y >= irr_pc.size || gid.z >= 6u
        || irr_pc.src_cubemap == BINDLESS_INVALID
        || irr_pc.linear_sampler == BINDLESS_INVALID
        || irr_pc.dst_rw_array_tex == BINDLESS_INVALID) {
        return;
    }

    float2 uv = ((float2(gid.xy) + 0.5) / float(max(irr_pc.size, 1u))) * 2.0 - 1.0;
    float3 N = cubemap_direction(gid.z, uv);

    float3 up = abs(N.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 right = normalize(cross(up, N));
    up = normalize(cross(N, right));

    TextureCube env_cube = g_cubemaps[NonUniformResourceIndex(irr_pc.src_cubemap)];
    SamplerState smp = g_samplers[NonUniformResourceIndex(irr_pc.linear_sampler)];

    float3 irradiance = float3(0.0, 0.0, 0.0);
    float sample_delta = 0.05;
    float sample_count = 0.0;

    for (float phi = 0.0; phi < 2.0 * PI; phi += sample_delta) {
        float sin_phi = sin(phi);
        float cos_phi = cos(phi);
        for (float theta = 0.0; theta < 0.5 * PI; theta += sample_delta) {
            float sin_theta = sin(theta);
            float cos_theta = cos(theta);
            float3 tangent_sample = float3(sin_theta * cos_phi, sin_theta * sin_phi, cos_theta);
            float3 sample_vec = tangent_sample.x * right + tangent_sample.y * up + tangent_sample.z * N;
            irradiance += env_cube.SampleLevel(smp, sample_vec, 0.0).rgb * cos_theta * sin_theta;
            sample_count += 1.0;
        }
    }

    irradiance = PI * irradiance / max(sample_count, 1.0);
    g_rw_texture_arrays[NonUniformResourceIndex(irr_pc.dst_rw_array_tex)][uint3(gid.xy, gid.z)] =
        float4(irradiance, 1.0);
}
