// Compute shader extracting bright HDR highlights into a half-resolution bloom buffer
// using a 4-tap box/tent downsample and soft-knee luminance threshold.
//
// Push constants (32 bytes <= MAX_PUSH_CONSTANT_BYTES):
//   uint  src_hdr_tex      (offset 0)
//   uint  linear_sampler   (offset 4)
//   uint  dst_bloom_rw_tex (offset 8)
//   uint  dst_width        (offset 12)
//   uint  dst_height       (offset 16)
//   float threshold        (offset 20)
//   float soft_knee        (offset 24)
//   float intensity        (offset 28)

import bindless;

struct BloomExtractPushConstants {
    uint  src_hdr_tex;
    uint  linear_sampler;
    uint  dst_bloom_rw_tex;
    uint  dst_width;
    uint  dst_height;
    float threshold;
    float soft_knee;
    float intensity;
};

[[vk::push_constant]]
ConstantBuffer<BloomExtractPushConstants> bloom_pc;

float luminance(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= bloom_pc.dst_width || gid.y >= bloom_pc.dst_height) {
        return;
    }
    if (bloom_pc.src_hdr_tex == BINDLESS_INVALID
        || bloom_pc.linear_sampler == BINDLESS_INVALID
        || bloom_pc.dst_bloom_rw_tex == BINDLESS_INVALID) {
        return;
    }

    float2 inv_size = float2(1.0 / float(max(bloom_pc.dst_width, 1u)),
                             1.0 / float(max(bloom_pc.dst_height, 1u)));
    float2 uv = (float2(gid.xy) + 0.5) * inv_size;
    float2 half_texel = inv_size * 0.25;

    Texture2D hdr_tex = g_textures[NonUniformResourceIndex(bloom_pc.src_hdr_tex)];
    SamplerState smp  = g_samplers[NonUniformResourceIndex(bloom_pc.linear_sampler)];

    // 4-tap bilinear downsample for smooth, flicker-free bright-pass extraction.
    float3 c0 = hdr_tex.SampleLevel(smp, uv + float2(-half_texel.x, -half_texel.y), 0.0).rgb;
    float3 c1 = hdr_tex.SampleLevel(smp, uv + float2( half_texel.x, -half_texel.y), 0.0).rgb;
    float3 c2 = hdr_tex.SampleLevel(smp, uv + float2(-half_texel.x,  half_texel.y), 0.0).rgb;
    float3 c3 = hdr_tex.SampleLevel(smp, uv + float2( half_texel.x,  half_texel.y), 0.0).rgb;
    float3 color = 0.25 * (c0 + c1 + c2 + c3);

    float lum = luminance(color);
    float knee = max(bloom_pc.threshold * bloom_pc.soft_knee, 1e-4);
    float soft = clamp(lum - bloom_pc.threshold + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee);
    float contrib = max(soft, lum - bloom_pc.threshold) / max(lum, 1e-4);

    float3 bloom = max(color * contrib * bloom_pc.intensity, float3(0.0, 0.0, 0.0));
    g_rw_textures[NonUniformResourceIndex(bloom_pc.dst_bloom_rw_tex)][gid.xy] = float4(bloom, 1.0);
}
