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

static const uint LIGHT_TYPE_POINT = 0u;
static const uint LIGHT_TYPE_SPOT  = 1u;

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
    float4 ambient_ground_color;
    uint   punctual_light_buffer;
    uint   punctual_light_count;
    uint   cluster_grid_buffer;
    uint   cluster_index_buffer;
    uint4  cluster_dims;
    float4 cluster_z_params;
    uint   ibl_irradiance_cubemap;
    uint   ibl_prefiltered_cubemap;
    uint   ibl_brdf_lut_texture;
    uint   ibl_sampler;
    float  ibl_diffuse_intensity;
    float  ibl_specular_intensity;
    uint   ibl_prefiltered_mip_count;
    float  env_rotation_y;
    float4 screen_params;
    float4 view_z_row;
};

struct GpuPunctualLight {
    float4 position_range;
    float4 color_intensity;
    float4 direction_type;
    float4 spot_params;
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
        light.camera_position_exposure  = float4(0.0, 1.5, 4.0, 1.0);
        light.sun_direction_intensity   = float4(normalize(float3(0.5, 1.0, 0.4)), 3.0);
        light.sun_color                 = float4(1.0, 0.98, 0.95, 1.0);
        light.ambient_color_intensity   = float4(0.22, 0.25, 0.30, 0.35);
        light.light_vp_col0             = float4(1.0, 0.0, 0.0, 0.0);
        light.light_vp_col1             = float4(0.0, 1.0, 0.0, 0.0);
        light.light_vp_col2             = float4(0.0, 0.0, 1.0, 0.0);
        light.light_vp_col3             = float4(0.0, 0.0, 0.0, 1.0);
        light.shadow_map_texture        = BINDLESS_INVALID;
        light.shadow_map_sampler        = BINDLESS_INVALID;
        light.shadow_bias               = 0.002;
        light.shadow_strength           = 1.0;
        light.ambient_ground_color      = float4(0.10, 0.11, 0.14, 1.0);
        light.punctual_light_buffer     = BINDLESS_INVALID;
        light.punctual_light_count      = 0u;
        light.cluster_grid_buffer       = BINDLESS_INVALID;
        light.cluster_index_buffer      = BINDLESS_INVALID;
        light.cluster_dims              = uint4(0u, 0u, 0u, 0u);
        light.cluster_z_params          = float4(0.1, 1000.0, 0.0, 0.0);
        light.ibl_irradiance_cubemap    = BINDLESS_INVALID;
        light.ibl_prefiltered_cubemap   = BINDLESS_INVALID;
        light.ibl_brdf_lut_texture      = BINDLESS_INVALID;
        light.ibl_sampler               = BINDLESS_INVALID;
        light.ibl_diffuse_intensity     = 1.0;
        light.ibl_specular_intensity    = 1.0;
        light.ibl_prefiltered_mip_count = 1u;
        light.env_rotation_y            = 0.0;
        light.screen_params             = float4(1280.0, 720.0, 1.0 / 1280.0, 1.0 / 720.0);
        light.view_z_row                = float4(0.0, 0.0, 1.0, 0.0);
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
    light.ambient_ground_color     = asfloat(buf.Load4(144));
    uint4 punctual_meta            = buf.Load4(160);
    light.punctual_light_buffer    = punctual_meta.x;
    light.punctual_light_count     = punctual_meta.y;
    light.cluster_grid_buffer      = punctual_meta.z;
    light.cluster_index_buffer     = punctual_meta.w;
    light.cluster_dims             = buf.Load4(176);
    light.cluster_z_params         = asfloat(buf.Load4(192));
    uint4 ibl_meta                 = buf.Load4(208);
    light.ibl_irradiance_cubemap   = ibl_meta.x;
    light.ibl_prefiltered_cubemap  = ibl_meta.y;
    light.ibl_brdf_lut_texture     = ibl_meta.z;
    light.ibl_sampler              = ibl_meta.w;
    uint4 ibl_params               = buf.Load4(224);
    light.ibl_diffuse_intensity    = asfloat(ibl_params.x);
    light.ibl_specular_intensity   = asfloat(ibl_params.y);
    light.ibl_prefiltered_mip_count = ibl_params.z;
    light.env_rotation_y           = asfloat(ibl_params.w);
    light.screen_params            = asfloat(buf.Load4(240));
    light.view_z_row               = asfloat(buf.Load4(256));
    return light;
}

GpuPunctualLight load_punctual_light(ByteAddressBuffer buf, uint light_index) {
    uint base = light_index * 64u;
    GpuPunctualLight pl;
    pl.position_range  = asfloat(buf.Load4(base));
    pl.color_intensity = asfloat(buf.Load4(base + 16u));
    pl.direction_type  = asfloat(buf.Load4(base + 32u));
    pl.spot_params     = asfloat(buf.Load4(base + 48u));
    return pl;
}

float3 evaluate_brdf(
    float3 N,
    float3 V,
    float3 L,
    float n_dot_v,
    float3 albedo_rgb,
    float metallic,
    float roughness,
    float alpha_r,
    float3 f0
) {
    float n_dot_l = max(dot(N, L), 0.0);
    if (n_dot_l <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }
    float3 H = normalize(V + L);
    float n_dot_h = max(dot(N, H), 0.0);
    float h_dot_v = max(dot(H, V), 0.0);

    float  D = distribution_ggx(n_dot_h, alpha_r);
    float  G = geometry_smith(n_dot_v, n_dot_l, roughness);
    float3 F = fresnel_schlick(h_dot_v, f0);

    float3 specular = (D * G * F) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    float3 k_d      = (1.0 - F) * (1.0 - metallic);
    float3 diffuse  = k_d * albedo_rgb / PI;
    return (diffuse + specular) * n_dot_l;
}

float3 evaluate_punctual_light(
    GpuPunctualLight pl,
    float3 world_pos,
    float3 N,
    float3 V,
    float n_dot_v,
    float3 albedo_rgb,
    float metallic,
    float roughness,
    float alpha_r,
    float3 f0
) {
    float3 to_light = pl.position_range.xyz - world_pos;
    float  dist_sq  = dot(to_light, to_light);
    float  range    = pl.position_range.w;
    if (dist_sq >= range * range || dist_sq < 1e-8) {
        return float3(0.0, 0.0, 0.0);
    }

    float  inv_dist = rsqrt(dist_sq);
    float3 L        = to_light * inv_dist;

    // Physically based inverse-square falloff with Karis/glTF smooth range window.
    float factor = dist_sq * pl.spot_params.z; // (d / range)^2
    float smooth_window = saturate(1.0 - factor * factor);
    float atten = (smooth_window * smooth_window) / (dist_sq + 1e-4);

    uint light_type = asuint(pl.direction_type.w);
    if (light_type == LIGHT_TYPE_SPOT) {
        float cos_theta = dot(-L, pl.direction_type.xyz);
        float spot_atten = saturate((cos_theta - pl.spot_params.x) * pl.spot_params.y);
        atten *= spot_atten * spot_atten;
    }

    if (atten <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }

    float3 radiance = pl.color_intensity.rgb * pl.color_intensity.w * atten;
    return evaluate_brdf(N, V, L, n_dot_v, albedo_rgb, metallic, roughness, alpha_r, f0) * radiance;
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

float3 fresnel_schlick_roughness(float cos_theta, float3 f0, float roughness) {
    float f = pow(saturate(1.0 - cos_theta), 5.0);
    return f0 + (max(float3(1.0 - roughness, 1.0 - roughness, 1.0 - roughness), f0) - f0) * f;
}

float3 rotate_env_y(float3 v, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return float3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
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

    float n_dot_v = max(dot(N, V), 1e-4);
    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo.rgb, metallic);

    float3 direct = float3(0.0, 0.0, 0.0);
    if (light.sun_direction_intensity.w > 0.0) {
        float  shadow   = sample_shadow_pcf(input.world_pos, N, L, light);
        float3 radiance = light.sun_color.rgb * light.sun_direction_intensity.w;
        direct += evaluate_brdf(N, V, L, n_dot_v, albedo.rgb, metallic, roughness, alpha_r, f0)
                * radiance * shadow;
    }

    // Punctual (point + spot) lights: Clustered Forward+ lookup when cluster grid is bound,
    // falling back to unclustered iteration when unbound.
    if (light.punctual_light_buffer != BINDLESS_INVALID && light.punctual_light_count > 0u) {
        ByteAddressBuffer light_buf = g_buffers[NonUniformResourceIndex(light.punctual_light_buffer)];
        if (light.cluster_grid_buffer != BINDLESS_INVALID
            && light.cluster_index_buffer != BINDLESS_INVALID
            && light.cluster_dims.x > 0u
            && light.cluster_dims.y > 0u
            && light.cluster_dims.z > 0u) {
            float2 uv_px = saturate(input.clip_position.xy * light.screen_params.zw);
            uint tx = min(uint(uv_px.x * float(light.cluster_dims.x)), light.cluster_dims.x - 1u);
            uint ty = min(uint(uv_px.y * float(light.cluster_dims.y)), light.cluster_dims.y - 1u);
            float z_view = max(-dot(light.view_z_row, float4(input.world_pos, 1.0)), light.cluster_z_params.x);
            float z_slice_f = log(z_view) * light.cluster_z_params.z + light.cluster_z_params.w;
            uint tz = min(uint(max(z_slice_f, 0.0)), light.cluster_dims.z - 1u);
            uint cluster_idx = tx + ty * light.cluster_dims.x + tz * light.cluster_dims.x * light.cluster_dims.y;

            ByteAddressBuffer grid_buf    = g_buffers[NonUniformResourceIndex(light.cluster_grid_buffer)];
            ByteAddressBuffer indices_buf = g_buffers[NonUniformResourceIndex(light.cluster_index_buffer)];
            uint2 cell = grid_buf.Load2(cluster_idx * 8u);
            for (uint i = 0u; i < cell.y; ++i) {
                uint light_idx = indices_buf.Load((cell.x + i) * 4u);
                if (light_idx < light.punctual_light_count) {
                    GpuPunctualLight pl = load_punctual_light(light_buf, light_idx);
                    direct += evaluate_punctual_light(
                        pl, input.world_pos, N, V, n_dot_v, albedo.rgb, metallic, roughness, alpha_r, f0
                    );
                }
            }
        } else {
            for (uint i = 0u; i < light.punctual_light_count; ++i) {
                GpuPunctualLight pl = load_punctual_light(light_buf, i);
                direct += evaluate_punctual_light(
                    pl, input.world_pos, N, V, n_dot_v, albedo.rgb, metallic, roughness, alpha_r, f0
                );
            }
        }
    }

    // Split-sum Image-Based Lighting (native cubemaps + BRDF LUT) with hemisphere fallback.
    float3 ambient;
    if (light.ibl_irradiance_cubemap != BINDLESS_INVALID
        && light.ibl_prefiltered_cubemap != BINDLESS_INVALID
        && light.ibl_brdf_lut_texture != BINDLESS_INVALID
        && light.ibl_sampler != BINDLESS_INVALID) {
        SamplerState ibl_smp = g_samplers[NonUniformResourceIndex(light.ibl_sampler)];
        float3 F_ibl = fresnel_schlick_roughness(n_dot_v, f0, roughness);
        float3 k_d_ibl = (1.0 - F_ibl) * (1.0 - metallic);

        float3 N_env = abs(light.env_rotation_y) > 1e-5 ? rotate_env_y(N, light.env_rotation_y) : N;
        float3 R = reflect(-V, N);
        float3 R_env = abs(light.env_rotation_y) > 1e-5 ? rotate_env_y(R, light.env_rotation_y) : R;

        float3 irradiance = g_cubemaps[NonUniformResourceIndex(light.ibl_irradiance_cubemap)]
            .SampleLevel(ibl_smp, N_env, 0.0).rgb;
        float max_mip = float(max(light.ibl_prefiltered_mip_count, 1u) - 1u);
        float3 prefiltered = g_cubemaps[NonUniformResourceIndex(light.ibl_prefiltered_cubemap)]
            .SampleLevel(ibl_smp, R_env, roughness * max_mip).rgb;
        float2 brdf = g_textures[NonUniformResourceIndex(light.ibl_brdf_lut_texture)]
            .SampleLevel(ibl_smp, float2(n_dot_v, roughness), 0.0).rg;

        float3 diffuse_ibl  = irradiance * albedo.rgb * k_d_ibl * light.ibl_diffuse_intensity;
        float3 specular_ibl = prefiltered * (F_ibl * brdf.x + brdf.y) * light.ibl_specular_intensity;
        ambient = (diffuse_ibl + specular_ibl) * ao;
    } else {
        float hemi = 0.5 + 0.5 * N.y;
        float3 ambient_sky = light.ambient_color_intensity.rgb * light.ambient_color_intensity.w;
        float3 ambient_ground = light.ambient_ground_color.rgb * light.ambient_color_intensity.w;
        ambient = lerp(ambient_ground, ambient_sky, hemi) * albedo.rgb * (1.0 - 0.5 * metallic) * ao;
    }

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
