// Built-in unlit instanced mesh shader for Replicant.
//
// Vertex streams:
//   Slot 0 (per-vertex, stride 28 bytes):
//     location 0: float3 position (offset 0)
//     location 1: float4 color    (offset 12)
//   Slot 1 (per-instance, stride 80 bytes):
//     location 2..5: float4 mvp_col0..mvp_col3 (column-major MVP, offsets 0..48)
//     location 6:    float4 instance_tint      (offset 64)
//
// Push constants (32 bytes <= MAX_PUSH_CONSTANT_BYTES):
//   float4 base_color (offset 0)
//   float4 params     (offset 16, reserved for alpha cutoff / material parameters)

struct MaterialPushConstants {
    float4 base_color;
    float4 params;
};

[[vk::push_constant]]
ConstantBuffer<MaterialPushConstants> material_pc;

struct VertexInput {
    [[vk::location(0)]] float3 position      : POSITION;
    [[vk::location(1)]] float4 color         : COLOR0;
    [[vk::location(2)]] float4 mvp_col0      : TEXCOORD0;
    [[vk::location(3)]] float4 mvp_col1      : TEXCOORD1;
    [[vk::location(4)]] float4 mvp_col2      : TEXCOORD2;
    [[vk::location(5)]] float4 mvp_col3      : TEXCOORD3;
    [[vk::location(6)]] float4 instance_tint : TEXCOORD4;
};

struct VertexOutput {
    float4 clip_position : SV_Position;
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
    out.color = input.color * input.instance_tint * material_pc.base_color;
    return out;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    return input.color;
}

[shader("vertex")]
float4 vs_depth(VertexInput input) : SV_Position {
    return transform_clip(input);
}
