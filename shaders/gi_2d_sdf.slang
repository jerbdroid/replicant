// 2D Distance Field build pass (Compute) — converts the final JFA seed texture into a
// pixel-space Euclidean distance field (`Rgba16Float`):
//   R = distance in GI pixels to nearest occluder/emitter
//   G = 1.0 if a valid seed exists, else 0.0
//   B, A = unit direction toward nearest seed (usable for surface normals in optics/GI)

import bindless;

struct Gi2dSdfPushConstants {
    uint jfa_tex;
    uint sdf_rw_tex;
    uint width;
    uint height;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    uint _pad3;
};

[[vk::push_constant]]
ConstantBuffer<Gi2dSdfPushConstants> sdf_pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= sdf_pc.width || gid.y >= sdf_pc.height) {
        return;
    }
    if (sdf_pc.jfa_tex == BINDLESS_INVALID || sdf_pc.sdf_rw_tex == BINDLESS_INVALID) {
        return;
    }

    float4 seed = g_textures[NonUniformResourceIndex(sdf_pc.jfa_tex)].Load(int3(gid.xy, 0));
    float max_dist = float(max(sdf_pc.width, sdf_pc.height));
    float dist = max_dist;
    float valid = 0.0;
    float2 dir = float2(0.0, 0.0);

    if (seed.z > 0.5) {
        valid = 1.0;
        float2 delta = seed.xy - float2(gid.xy);
        dist = length(delta);
        if (dist > 1e-4) {
            dir = delta / dist;
        }
    }

    g_rw_textures[NonUniformResourceIndex(sdf_pc.sdf_rw_tex)][gid.xy] =
        float4(dist, valid, dir.x, dir.y);
}
