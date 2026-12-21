// Compute shader culling punctual (point + spot) lights against Clustered Forward+ view-space
// AABBs using 64-light shared-memory batching and atomic light-index list compaction.
//
// Push constants (100 bytes <= MAX_PUSH_CONSTANT_BYTES):
//   float4 view_col0..col3        (offsets 0..64, column-major camera view matrix)
//   uint   cluster_bounds_buf     (offset 64, binding 2 RO)
//   uint   punctual_light_buf     (offset 68, binding 2 RO)
//   uint   cluster_grid_rw_buf    (offset 72, binding 4 RW)
//   uint   cluster_indices_rw_buf (offset 76, binding 4 RW)
//   uint   cluster_counter_rw_buf (offset 80, binding 4 RW)
//   uint   punctual_light_count   (offset 84)
//   uint   total_clusters         (offset 88)
//   uint   max_lights_per_cluster (offset 92)
//   uint   max_total_indices      (offset 96)

import bindless;

static const uint GROUP_SIZE = 64u;
static const uint MAX_LOCAL_LIGHTS = 128u;

struct ClusterCullPushConstants {
    float4 view_col0;
    float4 view_col1;
    float4 view_col2;
    float4 view_col3;
    uint   cluster_bounds_buf;
    uint   punctual_light_buf;
    uint   cluster_grid_rw_buf;
    uint   cluster_indices_rw_buf;
    uint   cluster_counter_rw_buf;
    uint   punctual_light_count;
    uint   total_clusters;
    uint   max_lights_per_cluster;
    uint   max_total_indices;
};

[[vk::push_constant]]
ConstantBuffer<ClusterCullPushConstants> cc_pc;

groupshared float4 gs_light_pos_range[GROUP_SIZE];

float3 transform_to_view(float3 world_pos) {
    return (cc_pc.view_col0 * world_pos.x
          + cc_pc.view_col1 * world_pos.y
          + cc_pc.view_col2 * world_pos.z
          + cc_pc.view_col3).xyz;
}

bool sphere_intersects_aabb(float3 center, float radius, float3 aabb_min, float3 aabb_max) {
    float3 closest = clamp(center, aabb_min, aabb_max);
    float3 delta = center - closest;
    return dot(delta, delta) <= radius * radius;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cs_main(uint3 gid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    uint cluster_idx = gid.x;
    bool active_cluster = cluster_idx < cc_pc.total_clusters;

    if (cc_pc.cluster_bounds_buf == BINDLESS_INVALID
        || cc_pc.cluster_grid_rw_buf == BINDLESS_INVALID
        || cc_pc.cluster_indices_rw_buf == BINDLESS_INVALID
        || cc_pc.cluster_counter_rw_buf == BINDLESS_INVALID) {
        return;
    }

    float3 aabb_min = float3(0.0, 0.0, 0.0);
    float3 aabb_max = float3(0.0, 0.0, 0.0);
    if (active_cluster) {
        ByteAddressBuffer bounds_buf = g_buffers[NonUniformResourceIndex(cc_pc.cluster_bounds_buf)];
        uint base = cluster_idx * 32u;
        aabb_min = asfloat(bounds_buf.Load4(base)).xyz;
        aabb_max = asfloat(bounds_buf.Load4(base + 16u)).xyz;
    }

    uint local_indices[MAX_LOCAL_LIGHTS];
    uint local_count = 0u;
    uint cap_per_cluster = min(cc_pc.max_lights_per_cluster, MAX_LOCAL_LIGHTS);

    if (cc_pc.punctual_light_buf != BINDLESS_INVALID && cc_pc.punctual_light_count > 0u) {
        ByteAddressBuffer lights_buf = g_buffers[NonUniformResourceIndex(cc_pc.punctual_light_buf)];
        uint batch_count = (cc_pc.punctual_light_count + GROUP_SIZE - 1u) / GROUP_SIZE;

        for (uint batch = 0u; batch < batch_count; ++batch) {
            uint light_idx = batch * GROUP_SIZE + gtid.x;
            if (light_idx < cc_pc.punctual_light_count) {
                float4 pos_range = asfloat(lights_buf.Load4(light_idx * 64u));
                float3 view_pos = transform_to_view(pos_range.xyz);
                gs_light_pos_range[gtid.x] = float4(view_pos, pos_range.w);
            } else {
                gs_light_pos_range[gtid.x] = float4(0.0, 0.0, 0.0, 0.0);
            }

            GroupMemoryBarrierWithGroupSync();

            if (active_cluster && local_count < cap_per_cluster) {
                uint batch_len = min(GROUP_SIZE, cc_pc.punctual_light_count - batch * GROUP_SIZE);
                for (uint i = 0u; i < batch_len; ++i) {
                    float4 lr = gs_light_pos_range[i];
                    if (lr.w > 0.0 && sphere_intersects_aabb(lr.xyz, lr.w, aabb_min, aabb_max)) {
                        local_indices[local_count] = batch * GROUP_SIZE + i;
                        local_count += 1u;
                        if (local_count >= cap_per_cluster) {
                            break;
                        }
                    }
                }
            }

            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (!active_cluster) {
        return;
    }

    uint offset = 0u;
    uint written_count = 0u;
    if (local_count > 0u) {
        RWByteAddressBuffer counter_buf = g_rw_buffers[NonUniformResourceIndex(cc_pc.cluster_counter_rw_buf)];
        counter_buf.InterlockedAdd(0u, local_count, offset);

        if (offset < cc_pc.max_total_indices) {
            written_count = min(local_count, cc_pc.max_total_indices - offset);
            RWByteAddressBuffer indices_buf = g_rw_buffers[NonUniformResourceIndex(cc_pc.cluster_indices_rw_buf)];
            for (uint i = 0u; i < written_count; ++i) {
                indices_buf.Store((offset + i) * 4u, local_indices[i]);
            }
        }
    }

    RWByteAddressBuffer grid_buf = g_rw_buffers[NonUniformResourceIndex(cc_pc.cluster_grid_rw_buf)];
    grid_buf.Store2(cluster_idx * 8u, uint2(offset, written_count));
}
