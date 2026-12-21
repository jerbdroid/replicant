// Compute shader generating a single roughness mip level of a GGX prefiltered specular
// radiance cubemap from an HDR environment cubemap (`g_cubemaps[]`, binding 5).
//
// Push constants (32 bytes <= MAX_PUSH_CONSTANT_BYTES):
//   uint  src_cubemap      (offset 0, binding 5)
//   uint  linear_sampler   (offset 4, binding 1)
//   uint  dst_rw_array_tex (offset 8, binding 6, per-mip 2D array view)
//   uint  dst_size         (offset 12)
//   float roughness        (offset 16)
//   uint  sample_count     (offset 20)
//   uint  _pad0            (offset 24)
//   uint  _pad1            (offset 28)

import bindless;

static const float PI = 3.14159265359;

struct PrefilterPushConstants {
    uint  src_cubemap;
    uint  linear_sampler;
    uint  dst_rw_array_tex;
    uint  dst_size;
    float roughness;
    uint  sample_count;
    uint  _pad0;
    uint  _pad1;
};

[[vk::push_constant]]
ConstantBuffer<PrefilterPushConstants> pf_pc;

float3 cubemap_direction(uint face, float2 uv) {
    if (face == 0u) return normalize(float3( 1.0, -uv.y, -uv.x));
    if (face == 1u) return normalize(float3(-1.0, -uv.y,  uv.x));
    if (face == 2u) return normalize(float3( uv.x,  1.0,  uv.y));
    if (face == 3u) return normalize(float3( uv.x, -1.0, -uv.y));
    if (face == 4u) return normalize(float3( uv.x, -uv.y,  1.0));
    return normalize(float3(-uv.x, -uv.y, -1.0));
}

float radical_inverse_vdc(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10;
}

float2 hammersley(uint i, uint n) {
    return float2(float(i) / float(n), radical_inverse_vdc(i));
}

float3 importance_sample_ggx(float2 xi, float3 N, float roughness) {
    float a = roughness * roughness;
    float phi = 2.0 * PI * xi.x;
    float cos_theta = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    float sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));

    float3 H = float3(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    float3 up = abs(N.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(up, N));
    float3 bitangent = cross(N, tangent);
    return normalize(tangent * H.x + bitangent * H.y + N * H.z);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= pf_pc.dst_size || gid.y >= pf_pc.dst_size || gid.z >= 6u
        || pf_pc.src_cubemap == BINDLESS_INVALID
        || pf_pc.linear_sampler == BINDLESS_INVALID
        || pf_pc.dst_rw_array_tex == BINDLESS_INVALID) {
        return;
    }

    float2 uv = ((float2(gid.xy) + 0.5) / float(max(pf_pc.dst_size, 1u))) * 2.0 - 1.0;
    float3 N = cubemap_direction(gid.z, uv);
    float3 R = N;
    float3 V = R;

    TextureCube env_cube = g_cubemaps[NonUniformResourceIndex(pf_pc.src_cubemap)];
    SamplerState smp = g_samplers[NonUniformResourceIndex(pf_pc.linear_sampler)];

    float roughness = clamp(pf_pc.roughness, 0.0, 1.0);
    uint samples = max(pf_pc.sample_count, 1u);

    if (roughness < 1e-3) {
        float3 c = env_cube.SampleLevel(smp, R, 0.0).rgb;
        g_rw_texture_arrays[NonUniformResourceIndex(pf_pc.dst_rw_array_tex)][uint3(gid.xy, gid.z)] =
            float4(c, 1.0);
        return;
    }

    float3 prefiltered = float3(0.0, 0.0, 0.0);
    float total_weight = 0.0;

    for (uint i = 0u; i < samples; ++i) {
        float2 xi = hammersley(i, samples);
        float3 H = importance_sample_ggx(xi, N, roughness);
        float3 L = normalize(2.0 * dot(V, H) * H - V);
        float n_dot_l = max(dot(N, L), 0.0);
        if (n_dot_l > 0.0) {
            prefiltered += env_cube.SampleLevel(smp, L, 0.0).rgb * n_dot_l;
            total_weight += n_dot_l;
        }
    }

    prefiltered = prefiltered / max(total_weight, 1e-4);
    g_rw_texture_arrays[NonUniformResourceIndex(pf_pc.dst_rw_array_tex)][uint3(gid.xy, gid.z)] =
        float4(prefiltered, 1.0);
}
