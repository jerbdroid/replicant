use glam::{Mat4, Vec3};

use crate::material::MeshVertex;

/// Axis-aligned bounding box in mesh-local space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Default for Aabb {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    #[inline]
    #[must_use]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    #[must_use]
    pub fn from_positions(positions: &[[f32; 3]]) -> Self {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for &pos in positions {
            let p = Vec3::from_array(pos);
            min = min.min(p);
            max = max.max(p);
        }
        Self { min, max }
    }

    #[must_use]
    pub fn from_vertices(vertices: &[MeshVertex]) -> Self {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for v in vertices {
            let p = Vec3::from_array(v.position);
            min = min.min(p);
            max = max.max(p);
        }
        Self { min, max }
    }

    #[inline]
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.min.x <= self.max.x && self.min.y <= self.max.y && self.min.z <= self.max.z
    }

    #[inline]
    #[must_use]
    pub fn center(&self) -> Vec3 {
        if self.is_valid() {
            (self.min + self.max) * 0.5
        } else {
            Vec3::ZERO
        }
    }

    #[inline]
    #[must_use]
    pub fn half_extents(&self) -> Vec3 {
        if self.is_valid() {
            (self.max - self.min) * 0.5
        } else {
            Vec3::ZERO
        }
    }

    /// Returns the tightest [`Aabb`] enclosing both `self` and `other`.
    ///
    /// [`Aabb::EMPTY`] acts as the identity element.
    #[inline]
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// Expands this [`Aabb`] in place to include `point`.
    #[inline]
    pub fn expand_point(&mut self, point: Vec3) {
        self.min = self.min.min(point);
        self.max = self.max.max(point);
    }

    /// Returns the surface area of this [`Aabb`], or `0.0` if invalid/empty.
    #[inline]
    #[must_use]
    pub fn surface_area(&self) -> f32 {
        if !self.is_valid() {
            return 0.0;
        }
        let d = self.max - self.min;
        2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
    }

    /// Constructs an [`Aabb`] from its center and non-negative half-extents.
    #[inline]
    #[must_use]
    pub fn from_center_extents(center: Vec3, half_extents: Vec3) -> Self {
        let extents = half_extents.abs();
        Self {
            min: center - extents,
            max: center + extents,
        }
    }

    /// Transforms this local-space [`Aabb`] by an affine matrix into a tight enclosing
    /// world-space [`Aabb`] using Arvo's method (handles rotation, non-uniform/negative scale,
    /// and shear without transforming all 8 corners).
    #[inline]
    #[must_use]
    pub fn transformed(&self, matrix: Mat4) -> Self {
        if !self.is_valid() {
            return Self::EMPTY;
        }
        let center = self.center();
        let extents = self.half_extents();

        let world_center = matrix.transform_point3(center);
        let world_extents = matrix.x_axis.truncate().abs() * extents.x
            + matrix.y_axis.truncate().abs() * extents.y
            + matrix.z_axis.truncate().abs() * extents.z;

        Self {
            min: world_center - world_extents,
            max: world_center + world_extents,
        }
    }
}

/// Contiguous element range within a [`MeshData`] representing a single draw submesh.
///
/// - For indexed meshes (`MeshData::indices.is_some()`): `first_element` is `first_index`,
///   `element_count` is `index_count`, and `vertex_offset` is added to each index.
/// - For non-indexed meshes: `first_element` is `first_vertex` and `element_count` is `vertex_count`.
/// - `bounds` optionally stores a tight local-space [`Aabb`] for this submesh; when empty
///   ([`Aabb::EMPTY`]), [`crate::mesh::MeshRegistry::submesh_bounds`] falls back to [`MeshData::bounds`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubmeshRange {
    pub first_element: u32,
    pub element_count: u32,
    pub vertex_offset: i32,
    pub bounds: Aabb,
}

impl SubmeshRange {
    #[inline]
    #[must_use]
    pub const fn new(first_element: u32, element_count: u32, vertex_offset: i32) -> Self {
        Self {
            first_element,
            element_count,
            vertex_offset,
            bounds: Aabb::EMPTY,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_bounds(mut self, bounds: Aabb) -> Self {
        self.bounds = bounds;
        self
    }
}

/// CPU-side geometry payload ready for upload into [`crate::mesh::MeshRegistry`].
#[derive(Debug, Clone)]
pub struct MeshData {
    pub label: Option<String>,
    pub vertices: Vec<MeshVertex>,
    pub indices: Option<Vec<u32>>,
    pub submeshes: Vec<SubmeshRange>,
    pub bounds: Aabb,
}

impl MeshData {
    /// Creates a [`MeshData`] from vertex and optional `u32` index buffers, automatically
    /// computing its [`Aabb`] and a single full-range [`SubmeshRange`].
    #[must_use]
    pub fn new(vertices: Vec<MeshVertex>, indices: Option<Vec<u32>>) -> Self {
        let bounds = Aabb::from_vertices(&vertices);
        let element_count = match &indices {
            Some(idx) => idx.len() as u32,
            None => vertices.len() as u32,
        };
        let submeshes = if element_count > 0 {
            vec![SubmeshRange::new(0, element_count, 0).with_bounds(bounds)]
        } else {
            Vec::new()
        };
        Self {
            label: None,
            vertices,
            indices,
            submeshes,
            bounds,
        }
    }

    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    #[must_use]
    pub fn with_submeshes(mut self, submeshes: Vec<SubmeshRange>) -> Self {
        self.submeshes = submeshes;
        self
    }

    #[inline]
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    #[inline]
    #[must_use]
    pub fn index_count(&self) -> usize {
        self.indices.as_ref().map_or(0, Vec::len)
    }

    #[inline]
    #[must_use]
    pub fn is_indexed(&self) -> bool {
        self.indices.is_some()
    }
}

/// Packs a slice of `u32` triangle indices into contiguous little-endian bytes for GPU upload.
#[must_use]
pub fn pack_indices(indices: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(indices.len() * 4);
    for &idx in indices {
        bytes.extend_from_slice(&idx.to_le_bytes());
    }
    bytes
}
