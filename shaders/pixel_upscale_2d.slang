// Fullscreen pixel-art virtual-canvas upscale shader for Replicant 2D.
//
// Supports:
//   mode == 0 : Nearest-neighbor (ideal for integer scaling)
//   mode == 1 : Sharp bilinear (crisp pixel-art anti-aliasing at non-integer scales)

import bindless;

struct PixelUpscalePushConstants {
    uint   src_tex;
    uint   sampler_idx;
    float2 src_size;
    float2 dst_size;
    uint   mode;
    uint   _pad0;
};

[[vk::push_constant]]
ConstantBuffer<PixelUpscalePushConstants> up_pc;

struct VertexOutput {
    float4 clip_position : SV_Position;
    float2 uv            : TEXCOORD0;
};

[shader("vertex")]
VertexOutput vs_main(uint vertex_id : SV_VertexID) {
    VertexOutput out;
    // Fullscreen triangle covering NDC [-1, 1] with UV [0, 1].
    float2 pos = float2(
        (vertex_id == 1u) ? 3.0 : -1.0,
        (vertex_id == 2u) ? 3.0 : -1.0
    );
    out.clip_position = float4(pos, 0.0, 1.0);
    out.uv = pos * 0.5 + 0.5;
    return out;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    float2 uv = input.uv;
    if (up_pc.mode == 1u) {
        // Sharp bilinear: keep texel interiors flat and smoothly blend only across
        // the 1-output-pixel boundary between adjacent source texels.
        float2 texel = uv * up_pc.src_size;
        float2 scale = max(up_pc.dst_size / max(up_pc.src_size, float2(1.0, 1.0)), float2(1.0, 1.0));
        float2 fl = floor(texel);
        float2 fr = texel - fl;
        float2 sharp_fr = clamp((fr - 0.5) * scale + 0.5, 0.0, 1.0);
        uv = (fl + sharp_fr) / max(up_pc.src_size, float2(1.0, 1.0));
    }
    return sample_texture_2d(
        up_pc.src_tex,
        up_pc.sampler_idx,
        uv,
        float4(0.0, 0.0, 0.0, 1.0)
    );
}
