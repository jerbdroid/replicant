use std::f32::consts::{PI, TAU};

use crate::material::MeshVertex;

use super::mesh_data::MeshData;

/// Generates a right-handed, outward-facing CCW unit cube (`[-0.5, 0.5]^3`, 24 vertices, 36 indices)
/// with per-face normals, `[0, 1]` UVs, and distinct per-face vertex colors.
#[must_use]
pub fn unit_cube() -> MeshData {
    let faces: [([[f32; 3]; 4], [f32; 3], [f32; 4]); 6] = [
        // +Z (front) - coral red
        (
            [
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
            [0.0, 0.0, 1.0],
            [0.92, 0.34, 0.34, 1.0],
        ),
        // -Z (back) - cyan
        (
            [
                [0.5, -0.5, -0.5],
                [-0.5, -0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [0.5, 0.5, -0.5],
            ],
            [0.0, 0.0, -1.0],
            [0.24, 0.78, 0.86, 1.0],
        ),
        // +X (right) - emerald green
        (
            [
                [0.5, -0.5, 0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
            ],
            [1.0, 0.0, 0.0],
            [0.32, 0.84, 0.48, 1.0],
        ),
        // -X (left) - amber orange
        (
            [
                [-0.5, -0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [-0.5, 0.5, 0.5],
                [-0.5, 0.5, -0.5],
            ],
            [-1.0, 0.0, 0.0],
            [0.96, 0.64, 0.22, 1.0],
        ),
        // +Y (top) - sky blue
        (
            [
                [-0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
            ],
            [0.0, 1.0, 0.0],
            [0.36, 0.56, 0.96, 1.0],
        ),
        // -Y (bottom) - violet
        (
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5],
                [-0.5, -0.5, 0.5],
            ],
            [0.0, -1.0, 0.0],
            [0.68, 0.42, 0.92, 1.0],
        ),
    ];

    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];

    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);

    for (face_idx, (corners, normal, color)) in faces.into_iter().enumerate() {
        let base = (face_idx as u32) * 4;
        for (pos, uv) in corners.into_iter().zip(uvs) {
            vertices.push(MeshVertex::new(pos, normal, uv, color));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    MeshData::new(vertices, Some(indices)).with_label("primitive_unit_cube")
}

/// Generates an XY-plane quad centered at the origin facing `+Z` (CCW winding).
#[must_use]
pub fn quad(width: f32, height: f32) -> MeshData {
    let hw = width * 0.5;
    let hh = height * 0.5;
    let normal = [0.0, 0.0, 1.0];
    let white = [1.0, 1.0, 1.0, 1.0];

    let vertices = vec![
        MeshVertex::new([-hw, -hh, 0.0], normal, [0.0, 1.0], white),
        MeshVertex::new([hw, -hh, 0.0], normal, [1.0, 1.0], white),
        MeshVertex::new([hw, hh, 0.0], normal, [1.0, 0.0], white),
        MeshVertex::new([-hw, hh, 0.0], normal, [0.0, 0.0], white),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];

    MeshData::new(vertices, Some(indices)).with_label("primitive_quad")
}

/// Generates an XZ ground plane centered at the origin facing `+Y` (CCW winding).
#[must_use]
pub fn plane(width: f32, depth: f32) -> MeshData {
    let hw = width * 0.5;
    let hd = depth * 0.5;
    let normal = [0.0, 1.0, 0.0];
    let white = [1.0, 1.0, 1.0, 1.0];

    let vertices = vec![
        MeshVertex::new([-hw, 0.0, hd], normal, [0.0, 1.0], white),
        MeshVertex::new([hw, 0.0, hd], normal, [1.0, 1.0], white),
        MeshVertex::new([hw, 0.0, -hd], normal, [1.0, 0.0], white),
        MeshVertex::new([-hw, 0.0, -hd], normal, [0.0, 0.0], white),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];

    MeshData::new(vertices, Some(indices)).with_label("primitive_plane")
}

/// Generates a UV sphere centered at the origin with outward-facing CCW winding.
///
/// `sectors` (longitude segments) is clamped to `>= 3`; `stacks` (latitude segments) is clamped to `>= 2`.
#[must_use]
pub fn uv_sphere(radius: f32, sectors: u32, stacks: u32) -> MeshData {
    let sectors = sectors.max(3);
    let stacks = stacks.max(2);
    let cols = sectors + 1;

    let mut vertices = Vec::with_capacity(((stacks + 1) * cols) as usize);
    let mut indices = Vec::with_capacity((stacks * sectors * 6) as usize);

    for stack in 0..=stacks {
        let v = (stack as f32) / (stacks as f32);
        // phi goes from 0 (north pole +Y) to PI (south pole -Y).
        let phi = v * PI;
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();

        for sector in 0..=sectors {
            let u = (sector as f32) / (sectors as f32);
            let theta = u * TAU;
            let sin_theta = theta.sin();
            let cos_theta = theta.cos();

            let nx = sin_phi * cos_theta;
            let ny = cos_phi;
            let nz = sin_phi * sin_theta;

            let pos = [nx * radius, ny * radius, nz * radius];
            let normal = [nx, ny, nz];
            let color = [0.5 + 0.5 * nx, 0.5 + 0.5 * ny, 0.5 + 0.5 * nz, 1.0];
            vertices.push(MeshVertex::new(pos, normal, [u, v], color));
        }
    }

    for stack in 0..stacks {
        let row0 = stack * cols;
        let row1 = (stack + 1) * cols;

        for sector in 0..sectors {
            let a = row0 + sector;
            let b = row1 + sector;
            let c = row1 + sector + 1;
            let d = row0 + sector + 1;

            // Right-handed outward CCW winding:
            // On the +Z hemisphere (sin_theta > 0, cos_theta decreasing with sector):
            // `a` is north-east, `b` is south-east, `c` is south-west, `d` is north-west.
            // Wait: as theta increases from 0 (+X) toward PI/2 (+Z), moving along +sector goes
            // clockwise when viewed from +Y, so on the outside looking inward, +sector goes LEFT.
            // Thus (a -> d -> b) and (d -> c -> b) are CCW from outside.
            if stack != 0 {
                indices.extend_from_slice(&[a, d, b]);
            }
            if stack != stacks - 1 {
                indices.extend_from_slice(&[d, c, b]);
            }
        }
    }

    MeshData::new(vertices, Some(indices)).with_label("primitive_uv_sphere")
}
