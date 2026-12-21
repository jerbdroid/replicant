// Compute shader generating a 2D split-sum GGX BRDF integration LUT (Rgba16Float).
//
// Push constants (16 bytes <= MAX_PUSH_CONSTANT_BYTES):
//   uint dst_rw_tex (offset 0, binding 3)
//   uint size       (offset 4)
//   uint _pad0      (offset 8)
//   uint _pad1      (offset 12)

import bindless;

static const float PI = 3.14159265359;
static const uint SAMPLE_COUNT = 256u;

struct BrdfLutPushConstants {
    uint dst_rw_tex;
    uint size;
    uint _pad0;
    uint _pad1;
};

[[vk::push_constant]]
ConstantBuffer<BrdfLutPushConstants> brdf_pc;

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

float geometry_schlick_ggx_ibl(float n_dot_x, float roughness) {
    float a = roughness;
    float k = (a * a) * 0.5;
    return n_dot_x / max(n_dot_x * (1.0 - k) + k, 1e-7);
}

float geometry_smith_ibl(float n_dot_v, float n_dot_l, float roughness) {
    return geometry_schlick_ggx_ibl(n_dot_v, roughness)
         * geometry_schlick_ggx_ibl(n_dot_l, roughness);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= brdf_pc.size || gid.y >= brdf_pc.size || brdf_pc.dst_rw_tex == BINDLESS_INVALID) {
        return;
    }

    float n_dot_v = max((float(gid.x) + 0.5) / float(brdf_pc.size), 1e-4);
    float roughness = max((float(gid.y) + 0.5) / float(brdf_pc.size), 1e-4);

    float3 V = float3(sqrt(max(1.0 - n_dot_v * n_dot_v, 0.0)), 0.0, n_dot_v);
    float3 N = float3(0.0, 0.0, 1.0);

    float A = 0.0;
    float B = 0.0;

    for (uint i = 0u; i < SAMPLE_COUNT; ++i) {
        float2 xi = hammersley(i, SAMPLE_COUNT);
        float3 H = importance_sample_ggx(xi, N, roughness);
        float3 L = normalize(2.0 * dot(V, H) * H - V);

        float n_dot_l = max(L.z, 0.0);
        float n_dot_h = max(H.z, 0.0);
        float v_dot_h = max(dot(V, H), 0.0);

        if (n_dot_l > 0.0) {
            float G = geometry_smith_ibl(n_dot_v, n_dot_l, roughness);
            float G_vis = (G * v_dot_h) / max(n_dot_h * n_dot_v, 1e-5);
            float Fc = pow(1.0 - v_dot_h, 5.0);
            A += (1.0 - Fc) * G_vis;
            B += Fc * G_vis;
        }
    }

    float inv_samples = 1.0 / float(SAMPLE_COUNT);
    g_rw_textures[NonUniformResourceIndex(brdf_pc.dst_rw_tex)][gid.xy] =
        float4(A * inv_samples, B * inv_samples, 0.0, 1.0);
}
