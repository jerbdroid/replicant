// Compute shader building view-space AABBs for a 3D Clustered Forward+ frustum grid
// (right-handed Y-up, [0, 1] NDC depth, logarithmic Z slicing) and resetting the global
// cluster light-index atomic counter.
//
// Push constants (96 bytes <= MAX_PUSH_CONSTANT_BYTES):
//   float4 inv_proj_col0..col3   (offsets 0..64, column-major inverse projection)
//   uint   tiles_x               (offset 64)
//   uint   tiles_y               (offset 68)
//   uint   slices_z              (offset 72)
//   uint   cluster_bounds_rw_buf (offset 76, binding 4)
//   float  z_near                (offset 80)
//   float  z_far                 (offset 84)
//   uint   cluster_counter_rw_buf(offset 88, binding 4)
//   uint   _pad0                 (offset 92)

import bindless;

struct ClusterBuildPushConstants {
    float4 inv_proj_col0;
    float4 inv_proj_col1;
    float4 inv_proj_col2;
    float4 inv_proj_col3;
    uint   tiles_x;
    uint   tiles_y;
    uint   slices_z;
    uint   cluster_bounds_rw_buf;
    float  z_near;
    float  z_far;
    uint   cluster_counter_rw_buf;
    uint   _pad0;
};

[[vk::push_constant]]
ConstantBuffer<ClusterBuildPushConstants> cb_pc;

float3 unproject_ndc_to_view(float2 ndc_xy, float ndc_z) {
    float4 p = float4(ndc_xy, ndc_z, 1.0);
    float4 v = cb_pc.inv_proj_col0 * p.x
             + cb_pc.inv_proj_col1 * p.y
             + cb_pc.inv_proj_col2 * p.z
             + cb_pc.inv_proj_col3 * p.w;
    return v.xyz / max(abs(v.w), 1e-6) * (v.w < 0.0 ? -1.0 : 1.0);
}

float3 intersect_ray_z_plane(float3 ray_point, float z_plane_neg) {
    // Intersects ray from origin through `ray_point` with plane z = z_plane_neg (negative in RH view space).
    float denom = abs(ray_point.z) > 1e-6 ? ray_point.z : -1e-6;
    float t = z_plane_neg / denom;
    return ray_point * t;
}

[shader("compute")]
[numthreads(4, 4, 4)]
void cs_main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x == 0u && gid.y == 0u && gid.z == 0u
        && cb_pc.cluster_counter_rw_buf != BINDLESS_INVALID) {
        g_rw_buffers[NonUniformResourceIndex(cb_pc.cluster_counter_rw_buf)].Store(0u, 0u);
    }

    if (gid.x >= cb_pc.tiles_x || gid.y >= cb_pc.tiles_y || gid.z >= cb_pc.slices_z) {
        return;
    }
    if (cb_pc.cluster_bounds_rw_buf == BINDLESS_INVALID) {
        return;
    }

    float2 inv_tiles = float2(1.0 / float(max(cb_pc.tiles_x, 1u)),
                              1.0 / float(max(cb_pc.tiles_y, 1u)));
    float2 ndc_min = float2(float(gid.x), float(gid.y)) * inv_tiles * 2.0 - 1.0;
    float2 ndc_max = float2(float(gid.x + 1u), float(gid.y + 1u)) * inv_tiles * 2.0 - 1.0;

    float z_near = max(cb_pc.z_near, 1e-4);
    float z_far  = max(cb_pc.z_far, z_near + 1e-3);
    float ratio  = z_far / z_near;
    float inv_sz = 1.0 / float(max(cb_pc.slices_z, 1u));

    float slice_near = -z_near * pow(ratio, float(gid.z) * inv_sz);
    float slice_far  = -z_near * pow(ratio, float(gid.z + 1u) * inv_sz);

    // Unproject the 4 tile corners on the far plane and intersect with slice_near & slice_far.
    float3 c00 = unproject_ndc_to_view(float2(ndc_min.x, ndc_min.y), 1.0);
    float3 c10 = unproject_ndc_to_view(float2(ndc_max.x, ndc_min.y), 1.0);
    float3 c01 = unproject_ndc_to_view(float2(ndc_min.x, ndc_max.y), 1.0);
    float3 c11 = unproject_ndc_to_view(float2(ndc_max.x, ndc_max.y), 1.0);

    float3 n00 = intersect_ray_z_plane(c00, slice_near);
    float3 n10 = intersect_ray_z_plane(c10, slice_near);
    float3 n01 = intersect_ray_z_plane(c01, slice_near);
    float3 n11 = intersect_ray_z_plane(c11, slice_near);

    float3 f00 = intersect_ray_z_plane(c00, slice_far);
    float3 f10 = intersect_ray_z_plane(c10, slice_far);
    float3 f01 = intersect_ray_z_plane(c01, slice_far);
    float3 f11 = intersect_ray_z_plane(c11, slice_far);

    float3 aabb_min = min(min(min(n00, n10), min(n01, n11)), min(min(f00, f10), min(f01, f11)));
    float3 aabb_max = max(max(max(n00, n10), max(n01, n11)), max(max(f00, f10), max(f01, f11)));

    uint cluster_idx = gid.x + gid.y * cb_pc.tiles_x + gid.z * cb_pc.tiles_x * cb_pc.tiles_y;
    uint byte_offset = cluster_idx * 32u;

    RWByteAddressBuffer bounds_buf = g_rw_buffers[NonUniformResourceIndex(cb_pc.cluster_bounds_rw_buf)];
    bounds_buf.Store4(byte_offset,       asuint(float4(aabb_min, 0.0)));
    bounds_buf.Store4(byte_offset + 16u, asuint(float4(aabb_max, 0.0)));
}
