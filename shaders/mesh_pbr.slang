// Built-in metallic-roughness PBR instanced mesh shader for Replicant with global bindless
// textures, samplers, and scene lighting storage buffer.
//
// Vertex streams:
//   Slot 0 (per-vertex, stride 48 bytes):
//     location 0: float3 position (offset 0)
//     location 1: float3 normal   (offset 12)
//     location 2: float2 uv       (offset 24)
//     location 3: float4 color    (offset 32)
//   Slot 1 (per-instance, stride 144 bytes):
//     location 4..7:  float4 mvp_col0..mvp_col3     (column-major MVP, offsets 0..48)
//     location 8:     float4 instance_tint          (offset 64)
//     location 9..12: float4 model_col0..model_col3 (column-major model, offsets 80..128)
//
// Push constants (96 bytes <= MAX_PUSH_CONSTANT_BYTES):
//   float4 base_color_factor              (offset 0)
//   float3 emissive_factor                (offset 16)
//   float  alpha_cutoff                   (offset 28)
//   float  metallic_factor                (offset 32)
//   float  roughness_factor               (offset 36)
//   float  normal_scale                   (offset 40)
//   float  occlusion_strength             (offset 44)
//   uint   base_color_texture             (offset 48)
//   uint   base_color_sampler             (offset 52)
//   uint   metallic_roughness_texture     (offset 56)
//   uint   metallic_roughness_sampler     (offset 60)
//   uint   normal_texture                 (offset 64)
//   uint   normal_sampler                 (offset 68)
//   uint   occlusion_texture              (offset 72)
//   uint   occlusion_sampler              (offset 76)
//   uint   emissive_texture               (offset 80)
//   uint   emissive_sampler               (offset 84)
//   uint   scene_buffer                   (offset 88)
//   uint   flags                          (offset 92, bit 0 = alpha mask)

import bindless;

static const float PI = 3.14159265359;
static const uint PBR_FLAG_ALPHA_MASK        = 1u << 0;
static const uint PBR_FLAG_OUTPUT_LINEAR_HDR = 1u << 1;

struct PbrMaterialPushConstants {
    float4 base_color_factor;
    float3 emissive_factor;
    float  alpha_cutoff;
    float  metallic_factor;
    float  roughness_factor;
    float  normal_scale;
    float  occlusion_strength;
    uint   base_color_texture;
    uint   base_color_sampler;
    uint   metallic_roughness_texture;
    uint   metallic_roughness_sampler;
    uint   normal_texture;
    uint   normal_sampler;
    uint   occlusion_texture;
    uint   occlusion_sampler;
    uint   emissive_texture;
    uint   emissive_sampler;
    uint   scene_buffer;
    uint   flags;
};

[[vk::push_constant]]
ConstantBuffer<PbrMaterialPushConstants> pbr_pc;

struct SceneLighting {
    float4 camera_position_exposure;
    float4 sun_direction_intensity;
    float4 sun_color;
    float4 ambient_color_intensity;
    float4 light_vp_col0;
    float4 light_vp_col1;
    float4 light_vp_col2;
    float4 light_vp_col3;
    uint   shadow_map_texture;
    uint   shadow_map_sampler;
    float  shadow_bias;
    float  shadow_strength;
};

struct VertexInput {
    [[vk::location(0)]]  float3 position      : POSITION;
    [[vk::location(1)]]  float3 normal        : NORMAL;
    [[vk::location(2)]]  float2 uv            : TEXCOORD0;
    [[vk::location(3)]]  float4 color         : COLOR0;
    [[vk::location(4)]]  float4 mvp_col0      : TEXCOORD1;
    [[vk::location(5)]]  float4 mvp_col1      : TEXCOORD2;
    [[vk::location(6)]]  float4 mvp_col2      : TEXCOORD3;
    [[vk::location(7)]]  float4 mvp_col3      : TEXCOORD4;
    [[vk::location(8)]]  float4 instance_tint : TEXCOORD5;
    [[vk::location(9)]]  float4 model_col0    : TEXCOORD6;
    [[vk::location(10)]] float4 model_col1    : TEXCOORD7;
    [[vk::location(11)]] float4 model_col2    : TEXCOORD8;
    [[vk::location(12)]] float4 model_col3    : TEXCOORD9;
};

struct VertexOutput {
    float4 clip_position : SV_Position;
    float3 world_pos     : POSITION1;
    float3 world_normal  : NORMAL;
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

float4 transform_world(VertexInput input) {
    float4 p = float4(input.position, 1.0);
    return input.model_col0 * p.x
         + input.model_col1 * p.y
         + input.model_col2 * p.z
         + input.model_col3 * p.w;
}

float3 transform_world_normal(VertexInput input) {
    float3 n = input.normal;
    float3 wn = input.model_col0.xyz * n.x
              + input.model_col1.xyz * n.y
              + input.model_col2.xyz * n.z;
    float len_sq = dot(wn, wn);
    return len_sq > 1e-10 ? wn * rsqrt(len_sq) : float3(0.0, 1.0, 0.0);
}

SceneLighting load_scene_lighting(uint buf_idx) {
    SceneLighting light;
    if (buf_idx == BINDLESS_INVALID) {
        light.camera_position_exposure = float4(0.0, 1.5, 4.0, 1.0);
        light.sun_direction_intensity  = float4(normalize(float3(0.5, 1.0, 0.4)), 3.0);
        light.sun_color                = float4(1.0, 0.98, 0.95, 1.0);
        light.ambient_color_intensity  = float4(0.22, 0.25, 0.30, 0.35);
        light.light_vp_col0            = float4(1.0, 0.0, 0.0, 0.0);
        light.light_vp_col1            = float4(0.0, 1.0, 0.0, 0.0);
        light.light_vp_col2            = float4(0.0, 0.0, 1.0, 0.0);
        light.light_vp_col3            = float4(0.0, 0.0, 0.0, 1.0);
        light.shadow_map_texture       = BINDLESS_INVALID;
        light.shadow_map_sampler       = BINDLESS_INVALID;
        light.shadow_bias              = 0.002;
        light.shadow_strength          = 1.0;
        return light;
    }
    ByteAddressBuffer buf = g_buffers[NonUniformResourceIndex(buf_idx)];
    light.camera_position_exposure = asfloat(buf.Load4(0));
    light.sun_direction_intensity  = asfloat(buf.Load4(16));
    light.sun_color                = asfloat(buf.Load4(32));
    light.ambient_color_intensity  = asfloat(buf.Load4(48));
    light.light_vp_col0            = asfloat(buf.Load4(64));
    light.light_vp_col1            = asfloat(buf.Load4(80));
    light.light_vp_col2            = asfloat(buf.Load4(96));
    light.light_vp_col3            = asfloat(buf.Load4(112));
    uint4 shadow_meta              = buf.Load4(128);
    light.shadow_map_texture       = shadow_meta.x;
    light.shadow_map_sampler       = shadow_meta.y;
    light.shadow_bias              = asfloat(shadow_meta.z);
    light.shadow_strength          = asfloat(shadow_meta.w);
    return light;
}

float sample_shadow_pcf(float3 world_pos, float3 N, float3 L, SceneLighting light) {
    if (light.shadow_map_texture == BINDLESS_INVALID
        || light.shadow_map_sampler == BINDLESS_INVALID
        || light.shadow_strength <= 0.0) {
        return 1.0;
    }

    float4 p = float4(world_pos + N * 0.015, 1.0);
    float4 clip = light.light_vp_col0 * p.x
                + light.light_vp_col1 * p.y
                + light.light_vp_col2 * p.z
                + light.light_vp_col3 * p.w;
    if (abs(clip.w) < 1e-6) {
        return 1.0;
    }
    float3 ndc = clip.xyz / clip.w;
    float2 uv  = ndc.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }

    Texture2D shadow_tex = g_textures[NonUniformResourceIndex(light.shadow_map_texture)];
    SamplerState smp     = g_samplers[NonUniformResourceIndex(light.shadow_map_sampler)];
    uint w, h;
    shadow_tex.GetDimensions(w, h);
    float2 texel_size = float2(1.0 / float(max(w, 1u)), 1.0 / float(max(h, 1u)));

    float slope_bias = light.shadow_bias * max(1.0 - dot(N, L), 0.15);
    float compare_depth = ndc.z - slope_bias;

    float lit = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float sample_depth = shadow_tex.SampleLevel(
                smp,
                uv + float2(float(dx), float(dy)) * texel_size,
                0.0
            ).r;
            lit += (compare_depth <= sample_depth) ? 1.0 : 0.0;
        }
    }
    float visibility = lit * (1.0 / 9.0);
    return lerp(1.0, visibility, saturate(light.shadow_strength));
}

// Perturbs geometric normal `N` using screen-space derivative cotangent frame (Schuler).
float3 perturb_normal(float3 N, float3 world_pos, float2 uv, float3 map_n, float scale) {
    float3 dp1  = ddx(world_pos);
    float3 dp2  = ddy(world_pos);
    float2 duv1 = ddx(uv);
    float2 duv2 = ddy(uv);

    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;

    float max_len = max(dot(T, T), dot(B, B));
    if (max_len < 1e-10) {
        return N;
    }
    float invmax = rsqrt(max_len);
    float3 t_norm = T * invmax;
    float3 b_norm = B * invmax;

    float3 ts = float3(map_n.xy * scale, map_n.z);
    return normalize(t_norm * ts.x + b_norm * ts.y + N * ts.z);
}

float distribution_ggx(float n_dot_h, float alpha) {
    float a2 = alpha * alpha;
    float denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-7);
}

float geometry_schlick_ggx(float n_dot_x, float k) {
    return n_dot_x / max(n_dot_x * (1.0 - k) + k, 1e-7);
}

float geometry_smith(float n_dot_v, float n_dot_l, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) * 0.125;
    return geometry_schlick_ggx(n_dot_v, k) * geometry_schlick_ggx(n_dot_l, k);
}

float3 fresnel_schlick(float cos_theta, float3 f0) {
    float f = pow(saturate(1.0 - cos_theta), 5.0);
    return f0 + (1.0 - f0) * f;
}

float3 aces_tonemap(float3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

[shader("vertex")]
VertexOutput vs_main(VertexInput input) {
    VertexOutput out;
    out.clip_position = transform_clip(input);
    out.world_pos     = transform_world(input).xyz;
    out.world_normal  = transform_world_normal(input);
    out.uv            = input.uv;
    out.color         = input.color * input.instance_tint;
    return out;
}

[shader("fragment")]
float4 fs_main(VertexOutput input, bool is_front_face : SV_IsFrontFace) : SV_Target0 {
    float4 base_tex = sample_texture_2d(
        pbr_pc.base_color_texture,
        pbr_pc.base_color_sampler,
        input.uv,
        float4(1.0, 1.0, 1.0, 1.0)
    );
    float4 albedo = base_tex * pbr_pc.base_color_factor * input.color;

    if ((pbr_pc.flags & PBR_FLAG_ALPHA_MASK) != 0u && albedo.a < pbr_pc.alpha_cutoff) {
        discard;
    }

    // glTF 2.0 metallic-roughness: G = roughness, B = metallic.
    float4 mr_tex = sample_texture_2d(
        pbr_pc.metallic_roughness_texture,
        pbr_pc.metallic_roughness_sampler,
        input.uv,
        float4(1.0, 1.0, 1.0, 1.0)
    );
    float metallic  = saturate(pbr_pc.metallic_factor * mr_tex.b);
    float roughness = clamp(pbr_pc.roughness_factor * mr_tex.g, 0.04, 1.0);
    float alpha_r   = roughness * roughness;

    float3 N = normalize(input.world_normal);
    if (!is_front_face) {
        N = -N;
    }
    if (pbr_pc.normal_texture != BINDLESS_INVALID && pbr_pc.normal_sampler != BINDLESS_INVALID) {
        float3 map_n = g_textures[NonUniformResourceIndex(pbr_pc.normal_texture)]
            .Sample(g_samplers[NonUniformResourceIndex(pbr_pc.normal_sampler)], input.uv).xyz * 2.0 - 1.0;
        N = perturb_normal(N, input.world_pos, input.uv, map_n, pbr_pc.normal_scale);
    }

    float occ_tex = sample_texture_2d(
        pbr_pc.occlusion_texture,
        pbr_pc.occlusion_sampler,
        input.uv,
        float4(1.0, 1.0, 1.0, 1.0)
    ).r;
    float ao = lerp(1.0, occ_tex, saturate(pbr_pc.occlusion_strength));

    float3 emissive_tex = sample_texture_2d(
        pbr_pc.emissive_texture,
        pbr_pc.emissive_sampler,
        input.uv,
        float4(1.0, 1.0, 1.0, 1.0)
    ).rgb;
    float3 emissive = emissive_tex * pbr_pc.emissive_factor;

    SceneLighting light = load_scene_lighting(pbr_pc.scene_buffer);
    float3 V = normalize(light.camera_position_exposure.xyz - input.world_pos);
    float3 L = normalize(light.sun_direction_intensity.xyz);
    float3 H = normalize(V + L);

    float n_dot_v = max(dot(N, V), 1e-4);
    float n_dot_l = max(dot(N, L), 0.0);
    float n_dot_h = max(dot(N, H), 0.0);
    float h_dot_v = max(dot(H, V), 0.0);

    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo.rgb, metallic);
    float  D  = distribution_ggx(n_dot_h, alpha_r);
    float  G  = geometry_smith(n_dot_v, n_dot_l, roughness);
    float3 F  = fresnel_schlick(h_dot_v, f0);

    float3 specular = (D * G * F) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    float3 k_d      = (1.0 - F) * (1.0 - metallic);
    float3 diffuse  = k_d * albedo.rgb / PI;

    float  shadow   = sample_shadow_pcf(input.world_pos, N, L, light);
    float3 radiance = light.sun_color.rgb * light.sun_direction_intensity.w;
    float3 direct   = (diffuse + specular) * radiance * n_dot_l * shadow;

    // Simple hemisphere ambient approximation weighted by AO.
    float hemi = 0.5 + 0.5 * N.y;
    float3 ambient_color = light.ambient_color_intensity.rgb * light.ambient_color_intensity.w;
    float3 ambient = lerp(ambient_color * 0.45, ambient_color, hemi) * albedo.rgb * (1.0 - 0.5 * metallic) * ao;

    float3 hdr = direct + ambient + emissive;
    if ((pbr_pc.flags & PBR_FLAG_OUTPUT_LINEAR_HDR) != 0u) {
        return float4(hdr, albedo.a);
    }

    float  exposure = max(light.camera_position_exposure.w, 1e-3);
    float3 ldr = aces_tonemap(hdr * exposure);

    return float4(ldr, albedo.a);
}

[shader("vertex")]
float4 vs_depth(VertexInput input) : SV_Position {
    return transform_clip(input);
}
