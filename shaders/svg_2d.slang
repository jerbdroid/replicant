// World-space 2D real-time SVG vector shader (Loop-Blinn quadratic curves +
// covariant tangent-based clip-space AA fringes + hierarchical node overrides).
//
// Zero vertex buffers: pulls `GpuSvgVertex` (32B), `u32` indices, `GpuSvgPaint` (48B),
// `ViewHeader2d` (64B), `GpuSvgInstance` (64B), and optional `GpuSvgNodeResolved` (48B)
// from the global bindless `g_buffers[]` heap via `draw(index_count, instance_count, 0, 0)`.

import bindless;

static const uint PRIM_KIND_MASK           = 0x3u;
static const uint PRIM_INTERIOR            = 0u;
static const uint PRIM_CURVE_CONVEX        = 1u;
static const uint PRIM_CURVE_CONCAVE       = 2u;
static const uint PRIM_AA_FRINGE           = 3u;

static const uint VERTEX_FLAG_FRINGE_OUTER = 1u << 2u;
static const uint VERTEX_FLAG_IS_STROKE    = 1u << 3u;

static const uint SVG_INST_FLAG_HARD_EDGE  = 1u << 0u;

static const uint PC_FLAG_OUTPUT_LINEAR     = 1u << 0u;
static const uint PC_FLAG_PREMULTIPLY_ALPHA = 1u << 1u;

static const uint SVG_PAINT_SOLID           = 0u;
static const uint SVG_PAINT_LINEAR_GRADIENT = 1u;
static const uint SVG_PAINT_RADIAL_GRADIENT = 2u;

static const uint SVG_SPREAD_PAD            = 0u;
static const uint SVG_SPREAD_REFLECT        = 1u;
static const uint SVG_SPREAD_REPEAT         = 2u;

struct Svg2dPushConstants {
    uint  instance_buf;         // offset  0: RingStorageBuffer (ViewHeader2d + Instances + Nodes)
    uint  vertex_buf;           // offset  4: Asset immutable GpuSvgVertex[] (32B stride)
    uint  index_buf;            // offset  8: Asset immutable u32[]
    uint  paint_buf;            // offset 12: Asset immutable GpuSvgPaint[] (48B stride)
    uint  gradient_stop_buf;    // offset 16: Asset immutable GpuSvgGradientStop[] (8B stride) or INVALID
    uint  gradient_xform_buf;   // offset 20: Asset immutable GpuSvgGradientTransform[] (32B stride) or INVALID
    uint  header_byte_offset;   // offset 24: ViewHeader2d byte offset (0)
    uint  instance_base_offset; // offset 28: GpuSvgInstance[0] byte offset
    uint  node_base_offset;     // offset 32: GpuSvgNodeResolved[0] byte offset
    uint  base_instance;        // offset 36: sole authoritative first-instance offset
    uint  pc_flags;             // offset 40: bit 0 = OUTPUT_LINEAR, bit 1 = PREMULTIPLY_ALPHA
    uint  _pad0;                // offset 44
    float viewport_width;       // offset 48: target viewport width in physical pixels
    float viewport_height;      // offset 52: target viewport height in physical pixels
};

[[vk::push_constant]]
ConstantBuffer<Svg2dPushConstants> svg_pc;

struct VertexOutput {
    float4 clip_position               : SV_Position;
    float2 curve_uv                    : TEXCOORD0;
    float  fringe_coverage             : TEXCOORD1;
    nointerpolation float4 linear_rgba : COLOR0;
    nointerpolation uint prim_kind     : TEXCOORD2;
    nointerpolation uint inst_flags    : TEXCOORD3;
    nointerpolation uint light_layers  : TEXCOORD4;
    nointerpolation float aa_fringe_px : TEXCOORD5;
    float2 svg_doc_pos                 : TEXCOORD6;
    nointerpolation uint paint_idx     : TEXCOORD7;
    nointerpolation uint occluder_id   : TEXCOORD8;
};

float srgb_channel_to_linear(float c) {
    return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}

float3 srgb_to_linear(float3 c) {
    return float3(
        srgb_channel_to_linear(c.r),
        srgb_channel_to_linear(c.g),
        srgb_channel_to_linear(c.b)
    );
}

float linear_channel_to_srgb(float c) {
    float x = saturate(c);
    return (x <= 0.0031308) ? (x * 12.92) : (1.055 * pow(x, 1.0 / 2.4) - 0.055);
}

float3 linear_to_srgb(float3 c) {
    return float3(
        linear_channel_to_srgb(c.r),
        linear_channel_to_srgb(c.g),
        linear_channel_to_srgb(c.b)
    );
}

float4 unpack_rgba8(uint packed) {
    return float4(
        float(packed & 0xFFu),
        float((packed >> 8u) & 0xFFu),
        float((packed >> 16u) & 0xFFu),
        float((packed >> 24u) & 0xFFu)
    ) / 255.0;
}

float4x4 load_mat4(ByteAddressBuffer buf, uint byte_offset) {
    float4 c0 = asfloat(buf.Load4(byte_offset +  0u));
    float4 c1 = asfloat(buf.Load4(byte_offset + 16u));
    float4 c2 = asfloat(buf.Load4(byte_offset + 32u));
    float4 c3 = asfloat(buf.Load4(byte_offset + 48u));
    return transpose(float4x4(c0, c1, c2, c3));
}

float2 mul_basis_2x2(float4 basis, float2 v) {
    // basis = [col0.x, col0.y, col1.x, col1.y]
    return basis.xy * v.x + basis.zw * v.y;
}

[shader("vertex")]
VertexOutput vs_main(uint vertex_id : SV_VertexID, uint instance_id : SV_InstanceID) {
    VertexOutput out;

    ByteAddressBuffer inst_buf = g_buffers[NonUniformResourceIndex(svg_pc.instance_buf)];
    ByteAddressBuffer v_buf    = g_buffers[NonUniformResourceIndex(svg_pc.vertex_buf)];
    ByteAddressBuffer i_buf    = g_buffers[NonUniformResourceIndex(svg_pc.index_buf)];
    ByteAddressBuffer p_buf    = g_buffers[NonUniformResourceIndex(svg_pc.paint_buf)];

    float4x4 view_proj = load_mat4(inst_buf, svg_pc.header_byte_offset);

    // Load GpuSvgInstance (64 bytes)
    uint inst_idx = svg_pc.base_instance + instance_id;
    uint inst_off = svg_pc.instance_base_offset + inst_idx * 64u;
    uint4 iraw0 = inst_buf.Load4(inst_off +  0u);
    uint4 iraw1 = inst_buf.Load4(inst_off + 16u);
    uint4 iraw2 = inst_buf.Load4(inst_off + 32u);
    uint4 iraw3 = inst_buf.Load4(inst_off + 48u);

    float4 inst_basis    = asfloat(iraw0);
    float4 origin_z_aa   = asfloat(iraw1);
    float4 inst_tint     = unpack_rgba8(iraw2.x);
    uint   inst_flags    = iraw2.y;
    uint   light_layers  = iraw2.z;
    uint   node_ov_off   = iraw2.w;
    uint   node_ov_count = iraw3.x;
    uint   occluder_id   = iraw3.y;

    // Pull vertex index and GpuSvgVertex (32 bytes)
    uint v_idx = i_buf.Load(vertex_id * 4u);
    uint v_off = v_idx * 32u;
    uint4 vraw0 = v_buf.Load4(v_off +  0u);
    uint4 vraw1 = v_buf.Load4(v_off + 16u);

    float2 local_pos    = asfloat(vraw0.xy);
    float2 curve_uv     = asfloat(vraw0.zw);
    uint node_and_paint = vraw1.x;
    uint v_flags        = vraw1.y;
    float2 edge_tangent = asfloat(vraw1.zw);

    uint node_idx  = node_and_paint & 0xFFFFu;
    uint paint_idx = (node_and_paint >> 16u) & 0xFFFFu;
    uint prim_kind = v_flags & PRIM_KIND_MASK;

    // Optional hierarchical node override (48 bytes per resolved node)
    float4 node_basis = float4(1.0, 0.0, 0.0, 1.0);
    float2 node_trans = float2(0.0, 0.0);
    float4 node_tint  = float4(1.0, 1.0, 1.0, 1.0);
    float  node_vis   = 1.0;

    if (node_ov_count > 0u && node_idx < node_ov_count) {
        uint n_off = svg_pc.node_base_offset + node_ov_off + node_idx * 48u;
        uint4 nraw0 = inst_buf.Load4(n_off +  0u);
        uint4 nraw1 = inst_buf.Load4(n_off + 16u);
        uint4 nraw2 = inst_buf.Load4(n_off + 32u);
        node_basis = asfloat(nraw0);
        float4 tov = asfloat(nraw1);
        node_trans = tov.xy;
        node_vis   = tov.w;
        node_tint  = unpack_rgba8(nraw2.x);
        node_tint.a *= tov.z;
    }

    // Load GpuSvgPaint (48 bytes; Phase 1 solid paint color_rgba8 at offset 16)
    uint p_off = paint_idx * 48u;
    uint4 praw1 = p_buf.Load4(p_off + 16u);
    float4 paint_rgba = unpack_rgba8(praw1.x);

    // Linear-light color multiplication
    float3 rgb_lin = srgb_to_linear(paint_rgba.rgb)
                   * srgb_to_linear(inst_tint.rgb)
                   * srgb_to_linear(node_tint.rgb);
    float alpha_combined = paint_rgba.a * inst_tint.a * node_tint.a * node_vis;

    // Transform local SVG point -> node-transformed SVG point -> world point -> clip space
    float2 svg_pos  = mul_basis_2x2(node_basis, local_pos) + node_trans;
    float2 world_xy = origin_z_aa.xy + mul_basis_2x2(inst_basis, svg_pos);
    float  world_z  = origin_z_aa.z;
    float4 clip_p   = mul(view_proj, float4(world_xy.x, world_xy.y, world_z, 1.0));

    bool is_outer_fringe = (prim_kind == PRIM_AA_FRINGE) && ((v_flags & VERTEX_FLAG_FRINGE_OUTER) != 0u);
    bool hard_edge       = (inst_flags & SVG_INST_FLAG_HARD_EDGE) != 0u;
    float vp_w = svg_pc.viewport_width;
    float vp_h = svg_pc.viewport_height;
    float aa_px = origin_z_aa.w;

    // Exact affine exterior expansion for sub-pixel Loop-Blinn convex curve apexes (P1).
    // Moving P1 -> P1 + alpha*(P1 - M) with curve_uv.y -= 0.5*alpha preserves u^2 - v = 0
    // algebraically while ensuring at least 1.5 physical pixels of exterior AA rasterization.
    if (prim_kind == PRIM_CURVE_CONVEX && !hard_edge && vp_w > 0.0 && vp_h > 0.0
        && (edge_tangent.x != 0.0 || edge_tangent.y != 0.0))
    {
        float2 world_apex = mul_basis_2x2(inst_basis, mul_basis_2x2(node_basis, edge_tangent));
        float4 clip_mid   = mul(view_proj, float4(world_xy - world_apex, world_z, 1.0));
        float2 ndc_to_px  = float2(vp_w * 0.5, -vp_h * 0.5);
        float inv_wp = (abs(clip_p.w)   > 1e-6) ? (1.0 / clip_p.w)   : 1.0;
        float inv_wm = (abs(clip_mid.w) > 1e-6) ? (1.0 / clip_mid.w) : 1.0;
        float px_h = length((clip_p.xy * inv_wp - clip_mid.xy * inv_wm) * ndc_to_px);
        float min_px = max(1.5 * max(aa_px, 1.0), 1.5);
        if (px_h < min_px) {
            float alpha = clamp((min_px / max(px_h, 1e-3)) - 1.0, 0.0, 64.0);
            world_xy += world_apex * alpha;
            clip_p    = mul(view_proj, float4(world_xy.x, world_xy.y, world_z, 1.0));
            curve_uv.y -= 0.5 * alpha;
        }
    }

    if (is_outer_fringe && !hard_edge && vp_w > 0.0 && vp_h > 0.0 && aa_px > 0.0) {
        // Transform local edge tangent and local unit axes covariantly into world & clip space.
        float2 world_t  = mul_basis_2x2(inst_basis, mul_basis_2x2(node_basis, edge_tangent));
        float2 world_ex = mul_basis_2x2(inst_basis, mul_basis_2x2(node_basis, float2(1.0, 0.0)));
        float2 world_ey = mul_basis_2x2(inst_basis, mul_basis_2x2(node_basis, float2(0.0, 1.0)));

        float4 clip_q  = mul(view_proj, float4(world_xy + world_t,  world_z, 1.0));
        float4 clip_ex = mul(view_proj, float4(world_xy + world_ex, world_z, 1.0));
        float4 clip_ey = mul(view_proj, float4(world_xy + world_ey, world_z, 1.0));

        float2 ndc_to_px = float2(vp_w * 0.5, -vp_h * 0.5);
        float inv_wp  = (abs(clip_p.w)  > 1e-6) ? (1.0 / clip_p.w)  : 1.0;
        float inv_wq  = (abs(clip_q.w)  > 1e-6) ? (1.0 / clip_q.w)  : 1.0;
        float inv_wex = (abs(clip_ex.w) > 1e-6) ? (1.0 / clip_ex.w) : 1.0;
        float inv_wey = (abs(clip_ey.w) > 1e-6) ? (1.0 / clip_ey.w) : 1.0;

        float2 px_p  = (clip_p.xy  * inv_wp)  * ndc_to_px;
        float2 px_q  = (clip_q.xy  * inv_wq)  * ndc_to_px;
        float2 px_ex = (clip_ex.xy * inv_wex) * ndc_to_px - px_p;
        float2 px_ey = (clip_ey.xy * inv_wey) * ndc_to_px - px_p;

        // Screen-pixel Jacobian determinant automatically tracks SVG Y-flip, world basis,
        // negative scale, and flips so outward normal always points into the empty exterior.
        float det_px = px_ex.x * px_ey.y - px_ex.y * px_ey.x;
        float det_sign = (det_px < 0.0) ? -1.0 : 1.0;

        float2 px_t = px_q - px_p;
        float2 px_n = float2(px_t.y, -px_t.x) * det_sign;
        float px_n_len = length(px_n);
        if (px_n_len > 1e-6) {
            float2 unit_px_n = px_n / px_n_len;
            float2 delta_ndc = float2(
                (2.0 * unit_px_n.x * aa_px) / vp_w,
                (-2.0 * unit_px_n.y * aa_px) / vp_h
            );
            clip_p.xy += delta_ndc * clip_p.w;
        }
    }

    // Degenerate-collapse invisible nodes outside clip space
    if (node_vis <= 0.0) {
        clip_p = float4(2.0, 2.0, 2.0, 1.0);
    }

    out.clip_position   = clip_p;
    out.curve_uv        = curve_uv;
    out.fringe_coverage = is_outer_fringe ? 0.0 : 1.0;
    out.linear_rgba     = float4(rgb_lin, alpha_combined);
    out.prim_kind       = prim_kind;
    out.inst_flags      = inst_flags;
    out.light_layers    = light_layers;
    out.aa_fringe_px    = aa_px;
    out.svg_doc_pos     = local_pos;
    out.paint_idx       = paint_idx;
    out.occluder_id     = occluder_id;
    return out;
}

float apply_spread(float t, uint spread) {
    if (spread == SVG_SPREAD_REFLECT) {
        float u = frac(abs(t) * 0.5) * 2.0;
        return (u > 1.0) ? (2.0 - u) : u;
    }
    if (spread == SVG_SPREAD_REPEAT) {
        return frac(t);
    }
    return saturate(t);
}

float4 sample_gradient_stops(uint stop_offset, uint stop_count, float t) {
    if (stop_count == 0u || svg_pc.gradient_stop_buf == BINDLESS_INVALID) {
        return float4(1.0, 1.0, 1.0, 1.0);
    }
    ByteAddressBuffer s_buf = g_buffers[NonUniformResourceIndex(svg_pc.gradient_stop_buf)];
    uint2 first_raw = s_buf.Load2(stop_offset * 8u);
    float prev_off = asfloat(first_raw.x);
    float4 prev_col = unpack_rgba8(first_raw.y);
    if (t <= prev_off || stop_count == 1u) {
        return float4(srgb_to_linear(prev_col.rgb), prev_col.a);
    }

    uint max_stops = min(stop_count, 256u);
    for (uint i = 1u; i < max_stops; ++i) {
        uint2 raw = s_buf.Load2((stop_offset + i) * 8u);
        float cur_off = asfloat(raw.x);
        float4 cur_col = unpack_rgba8(raw.y);
        if (t <= cur_off) {
            float span = max(cur_off - prev_off, 1e-6);
            float f = saturate((t - prev_off) / span);
            // Interpolate in sRGB (SVG 1.1 default color-interpolation) then convert to linear light.
            float4 blended = lerp(prev_col, cur_col, f);
            return float4(srgb_to_linear(blended.rgb), blended.a);
        }
        prev_off = cur_off;
        prev_col = cur_col;
    }

    return float4(srgb_to_linear(prev_col.rgb), prev_col.a);
}

float4 eval_svg_paint(VertexOutput input) {
    float4 base_rgba = input.linear_rgba;
    if (svg_pc.gradient_stop_buf == BINDLESS_INVALID || svg_pc.gradient_xform_buf == BINDLESS_INVALID) {
        return base_rgba;
    }

    ByteAddressBuffer p_buf = g_buffers[NonUniformResourceIndex(svg_pc.paint_buf)];
    uint p_off = input.paint_idx * 48u;
    uint4 praw0 = p_buf.Load4(p_off + 0u);
    uint paint_kind = praw0.x;
    if (paint_kind == SVG_PAINT_SOLID) {
        return base_rgba;
    }

    uint spread      = praw0.y & 0x3u;
    uint stop_offset = praw0.z;
    uint stop_count  = praw0.w;

    uint4 praw1 = p_buf.Load4(p_off + 16u);
    uint xform_idx = praw1.y;
    float4 params  = asfloat(p_buf.Load4(p_off + 32u));

    ByteAddressBuffer x_buf = g_buffers[NonUniformResourceIndex(svg_pc.gradient_xform_buf)];
    uint x_off = xform_idx * 32u;
    float4 x_basis = asfloat(x_buf.Load4(x_off + 0u));
    float4 x_extra = asfloat(x_buf.Load4(x_off + 16u));

    float2 p_grad = mul_basis_2x2(x_basis, input.svg_doc_pos) + x_extra.xy;

    float t = 0.0;
    if (paint_kind == SVG_PAINT_LINEAR_GRADIENT) {
        float2 p0 = params.xy;
        float2 p1 = params.zw;
        float2 d = p1 - p0;
        float len2 = dot(d, d);
        t = (len2 > 1e-10) ? (dot(p_grad - p0, d) / len2) : 0.0;
    } else if (paint_kind == SVG_PAINT_RADIAL_GRADIENT) {
        float2 c = params.xy;
        float r = max(params.z, 1e-6);
        float2 f_pt = x_extra.zw;
        float2 f_vec = f_pt - c;
        float f_len = length(f_vec);
        if (f_len <= 1e-5 * r) {
            t = length(p_grad - c) / r;
        } else {
            // Clamp focal point strictly inside circle per SVG spec.
            if (f_len >= 0.999 * r) {
                f_vec = f_vec * (0.999 * r / f_len);
                f_pt = c + f_vec;
            }
            float2 d = p_grad - f_pt;
            float k = max(r * r - dot(f_vec, f_vec), 1e-6);
            float df = dot(d, f_vec);
            float disc = max(df * df + k * dot(d, d), 0.0);
            t = (df + sqrt(disc)) / k;
        }
    }

    float t_spread = apply_spread(t, spread);
    float4 grad_lin = sample_gradient_stops(stop_offset, stop_count, t_spread);
    return float4(grad_lin.rgb * base_rgba.rgb, grad_lin.a * base_rgba.a);
}

float4 eval_svg_color(VertexOutput input) {
    bool hard_edge = (input.inst_flags & SVG_INST_FLAG_HARD_EDGE) != 0u;
    float coverage = 1.0;

    if (input.prim_kind == PRIM_CURVE_CONVEX || input.prim_kind == PRIM_CURVE_CONCAVE) {
        float f = input.curve_uv.x * input.curve_uv.x - input.curve_uv.y;
        float s = (input.prim_kind == PRIM_CURVE_CONVEX) ? 1.0 : -1.0;
        if (hard_edge || input.aa_fringe_px <= 1e-4) {
            coverage = (s * f <= 0.0) ? 1.0 : 0.0;
        } else {
            // Exact analytic chain rule using linear UV derivatives (immune to 2x2 quad helper-lane error).
            float2 du = float2(ddx_fine(input.curve_uv.x), ddy_fine(input.curve_uv.x));
            float2 dv = float2(ddx_fine(input.curve_uv.y), ddy_fine(input.curve_uv.y));
            float2 grad = 2.0 * input.curve_uv.x * du - dv;
            float grad_len = max(length(grad), 1e-6);
            float signed_px = f / (grad_len * input.aa_fringe_px);
            coverage = saturate(0.5 - s * signed_px);
        }
    } else if (input.prim_kind == PRIM_AA_FRINGE) {
        if (hard_edge || input.aa_fringe_px <= 1e-4) {
            coverage = 0.0;
        } else {
            coverage = saturate(input.fringe_coverage);
        }
    }

    float4 paint_rgba = eval_svg_paint(input);
    float alpha_out = paint_rgba.a * coverage;
    if (alpha_out <= 0.001) {
        discard;
    }

    float3 rgb_out = paint_rgba.rgb;
    if ((svg_pc.pc_flags & PC_FLAG_OUTPUT_LINEAR) == 0u) {
        rgb_out = linear_to_srgb(rgb_out);
    }
    if ((svg_pc.pc_flags & PC_FLAG_PREMULTIPLY_ALPHA) != 0u) {
        rgb_out *= alpha_out;
    }

    return float4(rgb_out, alpha_out);
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    return eval_svg_color(input);
}

struct FragmentOutputMrt {
    float4 color        : SV_Target0;
    uint2  light_layers : SV_Target1;
};

[shader("fragment")]
FragmentOutputMrt fs_main_mrt(VertexOutput input) {
    float4 out_color = eval_svg_color(input);
    FragmentOutputMrt res;
    res.color = out_color;
    res.light_layers = uint2(input.light_layers, input.occluder_id);
    return res;
}

// Smart Selection Highlight fragment shader for vector SVGs (`Sprite::svg` and `Svg2d`).
// Uses `svg_pc._pad0` as packed RGBA8 sRGB outline highlight color and `input.aa_fringe_px`
// as the screen-space outline thickness in pixels.
[shader("fragment")]
float4 fs_main_highlight(VertexOutput input) : SV_Target0 {
    float4 paint_rgba = eval_svg_paint(input);
    if (paint_rgba.a <= 0.01) {
        discard;
    }

    float outline_w = max(input.aa_fringe_px, 1.0);
    float inside = 0.0;
    float outline = 0.0;

    if (input.prim_kind == PRIM_INTERIOR) {
        inside = 1.0;
    } else if (input.prim_kind == PRIM_AA_FRINGE) {
        outline = smoothstep(0.0, 0.35, saturate(input.fringe_coverage));
    } else if (input.prim_kind == PRIM_CURVE_CONVEX || input.prim_kind == PRIM_CURVE_CONCAVE) {
        float f = input.curve_uv.x * input.curve_uv.x - input.curve_uv.y;
        float s = (input.prim_kind == PRIM_CURVE_CONVEX) ? 1.0 : -1.0;
        float2 du = float2(ddx_fine(input.curve_uv.x), ddy_fine(input.curve_uv.x));
        float2 dv = float2(ddx_fine(input.curve_uv.y), ddy_fine(input.curve_uv.y));
        float2 grad = 2.0 * input.curve_uv.x * du - dv;
        float grad_len = max(length(grad), 1e-6);
        float dist_px = s * (f / grad_len);
        inside = saturate(0.5 - dist_px);
        float outer = saturate(0.5 - (dist_px - outline_w));
        outline = saturate(outer - inside);
    }

    float4 outline_col = unpack_rgba8(svg_pc._pad0);
    float4 fill_col = float4(outline_col.rgb, outline_col.a * 0.22);
    if ((svg_pc.pc_flags & PC_FLAG_OUTPUT_LINEAR) != 0u) {
        outline_col.rgb = srgb_to_linear(outline_col.rgb);
        fill_col.rgb = srgb_to_linear(fill_col.rgb);
    }

    float oa = outline_col.a * outline;
    float fa = fill_col.a * inside;
    float out_a = oa + fa * (1.0 - oa);
    if (out_a <= 0.001) {
        discard;
    }

    float3 out_rgb = (outline_col.rgb * oa + fill_col.rgb * fa * (1.0 - oa)) / out_a;
    return float4(out_rgb, out_a);
}
