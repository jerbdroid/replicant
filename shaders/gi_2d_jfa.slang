// 2D Jump Flood Algorithm (JFA) step compute shader.
//
// Reads nearest-seed coordinates from `src_tex` (`Rgba16Float`: RG = pixel coords, B = valid)
// across a 3x3 neighborhood spaced by `step_size` and writes the closest seed to `dst_rw_tex`.

import bindless;

struct Gi2dJfaPushConstants {
    uint src_tex;
    uint dst_rw_tex;
    uint width;
    uint height;
    uint step_size;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

[[vk::push_constant]]
ConstantBuffer<Gi2dJfaPushConstants> jfa_pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= jfa_pc.width || gid.y >= jfa_pc.height) {
        return;
    }
    if (jfa_pc.src_tex == BINDLESS_INVALID || jfa_pc.dst_rw_tex == BINDLESS_INVALID) {
        return;
    }

    Texture2D src = g_textures[NonUniformResourceIndex(jfa_pc.src_tex)];
    float2 my_pos = float2(gid.xy);
    int step = int(max(jfa_pc.step_size, 1u));
    int max_x = int(jfa_pc.width) - 1;
    int max_y = int(jfa_pc.height) - 1;

    float best_dist_sq = 1e30;
    float4 best_seed = float4(-1.0, -1.0, 0.0, 0.0);

    for (int dy = -1; dy <= 1; dy++) {
        int sy = clamp(int(gid.y) + dy * step, 0, max_y);
        for (int dx = -1; dx <= 1; dx++) {
            int sx = clamp(int(gid.x) + dx * step, 0, max_x);
            float4 cand = src.Load(int3(sx, sy, 0));
            if (cand.z > 0.5) {
                float2 diff = cand.xy - my_pos;
                float d2 = dot(diff, diff);
                if (d2 < best_dist_sq) {
                    best_dist_sq = d2;
                    best_seed = cand;
                }
            }
        }
    }

    g_rw_textures[NonUniformResourceIndex(jfa_pc.dst_rw_tex)][gid.xy] = best_seed;
}
