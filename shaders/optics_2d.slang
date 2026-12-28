// Fullscreen 2D Reflection & Refraction (Optics) fragment shader for Replicant.
//
// Pairs with `shaders/composite_2d.slang::vs_main`.
// Evaluates reflective and refractive 2D shapes (`GpuOptics2d`) using analytical shape
// normals and optional 2D SDF sphere-tracing (`sdf_tex`) against the composited lit scene.
//
// `Optics2dHeader` at offset 0 of `optics_buf` (80 bytes):
//   offset  0..64: float4x4 inv_view_proj
//   offset 64..80: float4(pad_uv_x, pad_uv_y, scene_w, scene_h)
//
// `GpuOptics2d` records start at offset 80 (48 bytes each):
//   offset  0: float4(pos_x, pos_y, cos_rot, sin_rot)
//   offset 16: float4(half_w, half_h, param0, asfloat(shape_kind))
//   offset 32: float4(reflectivity, ior, _pad0, _pad1)

import bindless;

static const uint DEBUG_VIEW_OPTICS_MASK = 5u;

struct Optics2dPushConstants {
    uint scene_tex;
    uint sdf_tex;
    uint optics_buf;
    uint sampler_idx;
    uint optics_count;
    uint gi_width;
    uint gi_height;
    uint debug_mode;
};

[[vk::push_constant]]
ConstantBuffer<Optics2dPushConstants> opt_pc;

struct VertexOutput {
    float4 clip_position : SV_Position;
    float2 uv            : TEXCOORD0;
};

float4x4 load_mat4(ByteAddressBuffer buf, uint byte_offset) {
    float4 c0 = asfloat(buf.Load4(byte_offset +  0u));
    float4 c1 = asfloat(buf.Load4(byte_offset + 16u));
    float4 c2 = asfloat(buf.Load4(byte_offset + 32u));
    float4 c3 = asfloat(buf.Load4(byte_offset + 48u));
    return transpose(float4x4(c0, c1, c2, c3));
}

float eval_shape_sdf_local(float2 p, float2 half_ext, float param0, uint shape_kind) {
    if (shape_kind == 1u) {
        // Circle
        return length(p) - min(half_ext.x, half_ext.y);
    } else if (shape_kind == 2u) {
        // Ellipse (approximate Euclidean SDF)
        float2 q = p / half_ext;
        float k0 = length(q);
        float k1 = length(p / (half_ext * half_ext));
        return (k0 < 1e-5) ? -min(half_ext.x, half_ext.y) : (k0 * (k0 - 1.0) / max(k1, 1e-5));
    } else if (shape_kind == 3u) {
        // RoundedRect
        float r = clamp(param0, 0.0, min(half_ext.x, half_ext.y));
        float2 q = abs(p) - (half_ext - float2(r, r));
        return length(max(q, float2(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - r;
    } else if (shape_kind == 5u) {
        // Capsule
        if (half_ext.x >= half_ext.y) {
            float r = half_ext.y;
            float seg = max(half_ext.x - r, 0.0);
            float2 q = float2(max(abs(p.x) - seg, 0.0), abs(p.y));
            return length(q) - r;
        } else {
            float r = half_ext.x;
            float seg = max(half_ext.y - r, 0.0);
            float2 q = float2(abs(p.x), max(abs(p.y) - seg, 0.0));
            return length(q) - r;
        }
    }
    // Rect / default
    float2 q = abs(p) - half_ext;
    return length(max(q, float2(0.0, 0.0))) + min(max(q.x, q.y), 0.0);
}

float2 eval_shape_normal_world(float2 local_p, float2 half_ext, float param0, uint shape_kind, float c, float s) {
    float eps = max(min(half_ext.x, half_ext.y) * 0.01, 1e-4);
    float gx = eval_shape_sdf_local(local_p + float2(eps, 0.0), half_ext, param0, shape_kind)
             - eval_shape_sdf_local(local_p - float2(eps, 0.0), half_ext, param0, shape_kind);
    float gy = eval_shape_sdf_local(local_p + float2(0.0, eps), half_ext, param0, shape_kind)
             - eval_shape_sdf_local(local_p - float2(0.0, eps), half_ext, param0, shape_kind);
    float2 n_local = float2(gx, gy);
    float len = length(n_local);
    n_local = (len > 1e-6) ? (n_local / len) : float2(0.0, 1.0);
    // Rotate local normal back to world space.
    return normalize(float2(c * n_local.x - s * n_local.y, s * n_local.x + c * n_local.y));
}

float3 trace_reflection_2d(float2 screen_uv, float2 normal_uv, float2 pad_uv) {
    float2 ray_dir_uv = normalize(normal_uv);

    if (opt_pc.sdf_tex != BINDLESS_INVALID && opt_pc.gi_width > 0u && opt_pc.gi_height > 0u) {
        Texture2D sdf_tex = g_textures[NonUniformResourceIndex(opt_pc.sdf_tex)];
        float2 gi_dims = float2(float(opt_pc.gi_width), float(opt_pc.gi_height));
        int2 gi_max = int2(int(opt_pc.gi_width) - 1, int(opt_pc.gi_height) - 1);

        float2 gi_uv = pad_uv + screen_uv * (float2(1.0, 1.0) - 2.0 * pad_uv);
        float2 p = gi_uv * gi_dims + ray_dir_uv * 4.0;
        float2 inv_inner = 1.0 / max(float2(1.0, 1.0) - 2.0 * pad_uv, float2(1e-4, 1e-4));

        for (uint step = 0u; step < 24u; step++) {
            if (p.x < 0.0 || p.y < 0.0 || p.x >= gi_dims.x || p.y >= gi_dims.y) {
                break;
            }
            int2 ip = clamp(int2(floor(p)), int2(0, 0), gi_max);
            float dist = sdf_tex.Load(int3(ip, 0)).x;
            if (dist < 1.0) {
                float2 hit_gi_uv = (p + 0.5) / gi_dims;
                float2 hit_screen_uv = saturate((hit_gi_uv - pad_uv) * inv_inner);
                return sample_texture_2d(
                    opt_pc.scene_tex,
                    opt_pc.sampler_idx,
                    hit_screen_uv,
                    float4(0.0, 0.0, 0.0, 1.0)
                ).rgb;
            }
            p += ray_dir_uv * max(dist * 0.85, 1.0);
        }
    }

    // Fallback: sample along reflected normal direction at a moderate screen-space offset.
    float2 fallback_uv = saturate(screen_uv + ray_dir_uv * 0.08);
    return sample_texture_2d(
        opt_pc.scene_tex,
        opt_pc.sampler_idx,
        fallback_uv,
        float4(0.0, 0.0, 0.0, 1.0)
    ).rgb;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    float4 base_color = sample_texture_2d(
        opt_pc.scene_tex,
        opt_pc.sampler_idx,
        input.uv,
        float4(0.0, 0.0, 0.0, 1.0)
    );

    if (opt_pc.optics_count == 0u || opt_pc.optics_buf == BINDLESS_INVALID) {
        if (opt_pc.debug_mode == DEBUG_VIEW_OPTICS_MASK) {
            return float4(0.05, 0.06, 0.08, 1.0);
        }
        return base_color;
    }

    ByteAddressBuffer opt_buf = g_buffers[NonUniformResourceIndex(opt_pc.optics_buf)];
    float4x4 inv_view_proj = load_mat4(opt_buf, 0u);
    float4 pad_dims = asfloat(opt_buf.Load4(64u));
    float2 pad_uv = pad_dims.xy;

    float2 ndc = input.uv * 2.0 - 1.0;
    float4 world4 = mul(inv_view_proj, float4(ndc.x, ndc.y, 0.0, 1.0));
    float2 world_xy = world4.xy / max(abs(world4.w), 1e-6);

    bool hit = false;
    float best_refl = 0.0;
    float best_ior = 0.0;
    float2 best_normal = float2(0.0, 1.0);
    float best_edge_factor = 0.0;
    float best_interior_aa = 0.0;

    uint count = min(opt_pc.optics_count, 256u);
    for (uint i = 0u; i < count; i++) {
        uint off = 80u + i * 48u;
        float4 pos_rot = asfloat(opt_buf.Load4(off));
        float4 size_shape = asfloat(opt_buf.Load4(off + 16u));
        float4 mat_props = asfloat(opt_buf.Load4(off + 32u));

        float2 d = world_xy - pos_rot.xy;
        float c = pos_rot.z;
        float s = pos_rot.w;
        float2 local_p = float2(c * d.x + s * d.y, -s * d.x + c * d.y);
        float2 half_ext = max(size_shape.xy, float2(1e-4, 1e-4));
        uint shape_kind = asuint(size_shape.w);

        float sd = eval_shape_sdf_local(local_p, half_ext, size_shape.z, shape_kind);
        if (sd <= 0.0) {
            hit = true;
            best_refl = saturate(mat_props.x);
            best_ior = mat_props.y;
            best_normal = eval_shape_normal_world(local_p, half_ext, size_shape.z, shape_kind, c, s);
            float min_ext = max(min(half_ext.x, half_ext.y), 1e-4);
            // Smoothly taper optics near the outermost border pixels to avoid dark inset seams.
            best_interior_aa = smoothstep(0.0, min_ext * 0.14, -sd);
            best_edge_factor = saturate(1.0 + sd / min_ext) * best_interior_aa;
        }
    }

    if (opt_pc.debug_mode == DEBUG_VIEW_OPTICS_MASK) {
        if (!hit) {
            return float4(0.05, 0.06, 0.08, 1.0);
        }
        float ior_vis = (best_ior > 1.0) ? saturate((best_ior - 1.0) / 1.5) : 0.0;
        return float4(best_refl, ior_vis, best_normal.x * 0.5 + 0.5, 1.0);
    }

    if (!hit) {
        return base_color;
    }

    // Vulkan screen UV has +Y down while world space has +Y up.
    float2 normal_uv = float2(best_normal.x, -best_normal.y);
    float3 result = base_color.rgb;

    // Refraction (dielectric bending + subtle tint absorption).
    if (best_ior > 1.001) {
        float bend = (1.0 - 1.0 / best_ior) * (0.02 + 0.03 * best_edge_factor) * best_interior_aa;
        float2 refract_uv = saturate(input.uv - normal_uv * bend);
        float3 refracted = sample_texture_2d(
            opt_pc.scene_tex,
            opt_pc.sampler_idx,
            refract_uv,
            base_color
        ).rgb;
        // Tint refracted background gently by the sprite's lit color.
        float3 tint = lerp(float3(1.0, 1.0, 1.0), saturate(base_color.rgb + 0.25), 0.35);
        result = lerp(base_color.rgb, refracted * tint, best_interior_aa);
    }

    // Reflection (Schlick Fresnel + SDF-traced 2D reflection).
    if (best_refl > 1e-4) {
        float f0 = (best_ior > 1.001)
            ? pow((best_ior - 1.0) / (best_ior + 1.0), 2.0)
            : 0.04;
        float fresnel = f0 + (1.0 - f0) * pow(best_edge_factor, 3.0);
        float refl_weight = saturate(max(best_refl * 0.65, best_refl * fresnel)) * best_interior_aa;
        float3 reflected = trace_reflection_2d(input.uv, normal_uv, pad_uv);
        result = lerp(result, reflected, refl_weight);
    }

    return float4(result, base_color.a);
}
