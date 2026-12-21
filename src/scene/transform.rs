use glam::{Mat4, Quat, Vec3};

/// 3D spatial transform ECS component (right-handed, Y-up, `-Z` forward).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    #[inline]
    #[must_use]
    pub const fn from_xyz(x: f32, y: f32, z: f32) -> Self {
        Self {
            translation: Vec3::new(x, y, z),
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_translation(translation: Vec3) -> Self {
        Self {
            translation,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_rotation(rotation: Quat) -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation,
            scale: Vec3::ONE,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_scale(scale: Vec3) -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_translation(mut self, translation: Vec3) -> Self {
        self.translation = translation;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_scale(mut self, scale: Vec3) -> Self {
        self.scale = scale;
        self
    }

    /// Rotates this transform so its local `-Z` axis points toward `target` with the given `up` hint.
    #[must_use]
    pub fn looking_at(mut self, target: Vec3, up: Vec3) -> Self {
        let forward = (target - self.translation).normalize_or_zero();
        if forward.length_squared() > 0.0 {
            let up_dir = up.normalize_or_zero();
            let up_safe = if up_dir.length_squared() > 0.0 && forward.dot(up_dir).abs() < 0.9999 {
                up_dir
            } else {
                Vec3::Z
            };
            let right = forward.cross(up_safe).normalize();
            let ortho_up = right.cross(forward);
            let rot_mat = glam::Mat3::from_cols(right, ortho_up, -forward);
            self.rotation = Quat::from_mat3(&rot_mat).normalize();
        }
        self
    }

    /// Computes the column-major `TRS` model matrix (`T * R * S`).
    #[inline]
    #[must_use]
    pub fn to_mat4(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    /// Local forward direction (`-Z` in right-handed coordinates).
    #[inline]
    #[must_use]
    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }

    /// Local right direction (`+X`).
    #[inline]
    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.rotation * Vec3::X
    }

    /// Local up direction (`+Y`).
    #[inline]
    #[must_use]
    pub fn up(&self) -> Vec3 {
        self.rotation * Vec3::Y
    }
}

/// World-space 4×4 transform matrix computed from [`Transform`] and the [`super::Parent`]/[`super::Children`]
/// hierarchy by [`super::propagate_transforms_system`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlobalTransform(Mat4);

impl Default for GlobalTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl GlobalTransform {
    pub const IDENTITY: Self = Self(Mat4::IDENTITY);

    #[inline]
    #[must_use]
    pub const fn from_mat4(matrix: Mat4) -> Self {
        Self(matrix)
    }

    #[inline]
    #[must_use]
    pub fn from_transform(transform: &Transform) -> Self {
        Self(transform.to_mat4())
    }

    #[inline]
    #[must_use]
    pub const fn to_mat4(&self) -> Mat4 {
        self.0
    }

    /// World-space translation (column 3 of the matrix).
    #[inline]
    #[must_use]
    pub fn translation(&self) -> Vec3 {
        self.0.w_axis.truncate()
    }

    /// World-space normalized right direction (`+X` basis vector).
    #[inline]
    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.0.x_axis.truncate().normalize_or(Vec3::X)
    }

    /// World-space normalized up direction (`+Y` basis vector).
    #[inline]
    #[must_use]
    pub fn up(&self) -> Vec3 {
        self.0.y_axis.truncate().normalize_or(Vec3::Y)
    }

    /// World-space normalized forward direction (`-Z` basis vector in right-handed coordinates).
    #[inline]
    #[must_use]
    pub fn forward(&self) -> Vec3 {
        (-self.0.z_axis.truncate()).normalize_or(Vec3::NEG_Z)
    }
}

impl From<Transform> for GlobalTransform {
    #[inline]
    fn from(transform: Transform) -> Self {
        Self::from_transform(&transform)
    }
}

impl From<Mat4> for GlobalTransform {
    #[inline]
    fn from(matrix: Mat4) -> Self {
        Self(matrix)
    }
}

/// Human-readable debug/scene-node name ECS component (e.g., glTF node names).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct Name(pub String);

impl Name {
    #[inline]
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for Name {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl From<&str> for Name {
    #[inline]
    fn from(value: &str) -> Self {
        Self(value.to_string())
    }
}

impl From<String> for Name {
    #[inline]
    fn from(value: String) -> Self {
        Self(value)
    }
}
