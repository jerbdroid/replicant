// Built-in unlit instanced mesh shader for Replicant with global bindless texturing.
//
// Vertex streams:
//   Slot 0 (per-vertex, stride 48 bytes):
//     location 0: float3 position (offset 0)
//     location 1: float3 normal   (offset 12)
//     location 2: float2 uv       (offset 24)
//     location 3: float4 color    (offset 32)
//   Slot 1 (per-instance, stride 80 bytes):
//     location 4..7: float4 mvp_col0..mvp_col3 (column-major MVP, offsets 0..48)
//     location 8:    float4 instance_tint      (offset 64)
//
// Push constants (48 bytes <= MAX_PUSH_CONSTANT_BYTES):
//   float4 base_color     (offset 0)
//   float4 params         (offset 16, reserved for alpha cutoff / material parameters)
//   uint   albedo_texture (offset 32, BINDLESS_INVALID = untextured)
//   uint   albedo_sampler (offset 36, BINDLESS_INVALID = untextured)
//   uint2  _pad           (offset 40..48)

import bindless;

struct MaterialPushConstants {
    float4 base_color;
    float4 params;
    uint   albedo_texture;
    uint   albedo_sampler;
    uint2  _pad;
};

[[vk::push_constant]]
ConstantBuffer<MaterialPushConstants> material_pc;

struct VertexInput {
    [[vk::location(0)]] float3 position      : POSITION;
    [[vk::location(1)]] float3 normal        : NORMAL;
    [[vk::location(2)]] float2 uv            : TEXCOORD0;
    [[vk::location(3)]] float4 color         : COLOR0;
    [[vk::location(4)]] float4 mvp_col0      : TEXCOORD1;
    [[vk::location(5)]] float4 mvp_col1      : TEXCOORD2;
    [[vk::location(6)]] float4 mvp_col2      : TEXCOORD3;
    [[vk::location(7)]] float4 mvp_col3      : TEXCOORD4;
    [[vk::location(8)]] float4 instance_tint : TEXCOORD5;
};

struct VertexOutput {
    float4 clip_position : SV_Position;
    float3 normal        : NORMAL;
    float2 uv            : TEXCOORD0;
    float4 color         : COLOR0;
};

float4 transform_clip(VertexInput input) {
    float4 p = float4(input.position, 1.0);
    return input.mvp_col0 * p.x
         + input.mvp_col1 * p.y
         + input.mvp_col2 * p.z
         + input.mvp_col3 * p.w;
}

[shader("vertex")]
VertexOutput vs_main(VertexInput input) {
    VertexOutput out;
    out.clip_position = transform_clip(input);
    out.normal = input.normal;
    out.uv = input.uv;
    out.color = input.color * input.instance_tint * material_pc.base_color;
    return out;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    float4 albedo = sample_texture_2d(
        material_pc.albedo_texture,
        material_pc.albedo_sampler,
        input.uv,
        float4(1.0, 1.0, 1.0, 1.0)
    );
    float4 out_color = input.color * albedo;
    if (material_pc.params.x > 0.0 && out_color.a < material_pc.params.x) {
        discard;
    }
    return out_color;
}

[shader("vertex")]
float4 vs_depth(VertexInput input) : SV_Position {
    return transform_clip(input);
}
