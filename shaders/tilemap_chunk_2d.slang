// Chunked GPU 2D tilemap shader for Replicant.
//
// Draws 1 quad per visible `TileChunk` (`draw(6, chunk_count, 0, 0)`).
// Reads:
//   - 64-byte `ViewHeader2d` (`float4x4 view_proj`) at offset 0 of `pc.chunk_buf`
//   - 80-byte `GpuTileChunkDesc` records starting at offset 64 of `pc.chunk_buf`
//   - Packed `u32` tile IDs from `pc.tile_data_buf` starting at `desc.tile_data_offset_u32 * 4`
//
// `PackedTile` bit layout:
//   bits  0..20 : 0 = empty (discard), else `tile_id = (raw & 0xFFFFFu) - 1u`
//   bit      20 : FLIP_X
//   bit      21 : FLIP_Y
//   bits 22..24 : ROT_90 (0, 1, 2, 3 clockwise 90-degree steps)
//
// `GpuTileChunkDesc` layout (80 bytes, 16-byte aligned):
//   float4 origin_size   (offset  0: origin.x, origin.y, world_w, world_h)
//   float4 z_uv_offset   (offset 16: world_z, offset_uv.x, offset_uv.y, _pad0)
//   float4 uv_step       (offset 32: tile_uv.x, tile_uv.y, stride_uv.x, stride_uv.y)
//   uint4  grid_info     (offset 48: tiles_x, tiles_y, tile_data_offset_u32, tileset_cols)
//   uint4  bindings      (offset 64: texture_idx, sampler_idx, color_rgba8, light_layers)

import bindless;

static const uint TILE_ID_MASK  = 0xFFFFFu;
static const uint TILE_FLIP_X   = 1u << 20u;
static const uint TILE_FLIP_Y   = 1u << 21u;
static const uint TILE_ROT_SHIFT = 22u;
static const uint TILE_ROT_MASK  = 3u;

static const uint PC_FLAG_OUTPUT_LINEAR = 1u << 0u;

struct TilemapChunkPushConstants {
    uint chunk_buf;
    uint tile_data_buf;
    uint header_byte_offset;
    uint chunk_base_byte_offset;
    uint base_chunk;
    uint pc_flags;
    uint _pad0;
    uint _pad1;
};

[[vk::push_constant]]
ConstantBuffer<TilemapChunkPushConstants> tm_pc;

struct VertexOutput {
    float4 clip_position : SV_Position;
    float2 chunk_uv      : TEXCOORD0;
    float4 color         : COLOR0;
    nointerpolation float2 uv_offset     : TEXCOORD1;
    nointerpolation float2 tile_uv_size  : TEXCOORD2;
    nointerpolation float2 stride_uv     : TEXCOORD3;
    nointerpolation uint4  grid_info     : TEXCOORD4;
    nointerpolation uint2  tex_sampler   : TEXCOORD5;
    nointerpolation uint   light_layers  : TEXCOORD6;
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

[shader("vertex")]
VertexOutput vs_main(uint vertex_id : SV_VertexID, uint instance_id : SV_InstanceID) {
    VertexOutput out;

    static const float2 CORNERS[6] = {
        float2(0.0, 0.0),
        float2(1.0, 0.0),
        float2(1.0, 1.0),
        float2(0.0, 0.0),
        float2(1.0, 1.0),
        float2(0.0, 1.0),
    };
    float2 corner = CORNERS[vertex_id % 6u];

    ByteAddressBuffer chunk_buf = g_buffers[NonUniformResourceIndex(tm_pc.chunk_buf)];
    float4x4 view_proj = load_mat4(chunk_buf, tm_pc.header_byte_offset);

    uint idx = tm_pc.base_chunk + instance_id;
    uint off = tm_pc.chunk_base_byte_offset + idx * 80u;

    float4 origin_size = asfloat(chunk_buf.Load4(off +  0u));
    float4 z_uv_offset = asfloat(chunk_buf.Load4(off + 16u));
    float4 uv_step     = asfloat(chunk_buf.Load4(off + 32u));
    uint4  grid_info   = chunk_buf.Load4(off + 48u);
    uint4  bindings    = chunk_buf.Load4(off + 64u);

    float2 world_xy = origin_size.xy + corner * origin_size.zw;
    float4 world_pos = float4(world_xy.x, world_xy.y, z_uv_offset.x, 1.0);

    float4 color = unpack_rgba8(bindings.z);
    if ((tm_pc.pc_flags & PC_FLAG_OUTPUT_LINEAR) != 0u) {
        color.rgb = srgb_to_linear(color.rgb);
    }

    out.clip_position = mul(view_proj, world_pos);
    out.chunk_uv = corner;
    out.color = color;
    out.uv_offset = z_uv_offset.yz;
    out.tile_uv_size = uv_step.xy;
    out.stride_uv = uv_step.zw;
    out.grid_info = grid_info;
    out.tex_sampler = bindings.xy;
    out.light_layers = bindings.w;
    return out;
}

float4 eval_tile_color(VertexOutput input) {
    uint tiles_x = max(input.grid_info.x, 1u);
    uint tiles_y = max(input.grid_info.y, 1u);
    uint data_offset = input.grid_info.z;
    uint tileset_cols = max(input.grid_info.w, 1u);

    float2 tile_pos = input.chunk_uv * float2(float(tiles_x), float(tiles_y));
    int2 cell = clamp(int2(floor(tile_pos)), int2(0, 0), int2(int(tiles_x) - 1, int(tiles_y) - 1));
    float2 local = frac(tile_pos);

    uint flat_idx = uint(cell.y) * tiles_x + uint(cell.x);
    ByteAddressBuffer tile_buf = g_buffers[NonUniformResourceIndex(tm_pc.tile_data_buf)];
    uint packed = tile_buf.Load((data_offset + flat_idx) * 4u);

    uint raw_id = packed & TILE_ID_MASK;
    if (raw_id == 0u) {
        discard;
    }
    uint tile_id = raw_id - 1u;

    // Texture V=0 is top, while chunk_uv.y=0 is bottom.
    float2 uv_t = float2(local.x, 1.0 - local.y);

    // Apply optional 90-degree clockwise rotation steps.
    uint rot = (packed >> TILE_ROT_SHIFT) & TILE_ROT_MASK;
    if (rot == 1u) {
        uv_t = float2(uv_t.y, 1.0 - uv_t.x);
    } else if (rot == 2u) {
        uv_t = float2(1.0 - uv_t.x, 1.0 - uv_t.y);
    } else if (rot == 3u) {
        uv_t = float2(1.0 - uv_t.y, uv_t.x);
    }

    if ((packed & TILE_FLIP_X) != 0u) {
        uv_t.x = 1.0 - uv_t.x;
    }
    if ((packed & TILE_FLIP_Y) != 0u) {
        uv_t.y = 1.0 - uv_t.y;
    }

    uint col = tile_id % tileset_cols;
    uint row = tile_id / tileset_cols;
    float2 tile_origin = input.uv_offset + float2(float(col), float(row)) * input.stride_uv;
    float2 sample_uv = tile_origin + uv_t * input.tile_uv_size;

    float4 texel = sample_texture_2d(
        input.tex_sampler.x,
        input.tex_sampler.y,
        sample_uv,
        float4(1.0, 1.0, 1.0, 1.0)
    );
    return input.color * texel;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    return eval_tile_color(input);
}

struct FragmentOutputMrt {
    float4 color        : SV_Target0;
    uint2  light_layers : SV_Target1;
};

[shader("fragment")]
FragmentOutputMrt fs_main_mrt(VertexOutput input) {
    float4 out_color = eval_tile_color(input);
    if (out_color.a <= 0.001) {
        discard;
    }
    FragmentOutputMrt res;
    res.color = out_color;
    res.light_layers = uint2(input.light_layers, 0u);
    return res;
}
