//! ECS components and deterministic collision events for Replicant's collision layer.

use cerberus::ecs::Entity;
use replicant_collision::{
    ColliderHandle, ColliderMobility, ColliderRole, CollisionFilter, OneWayPolicy2d,
    OneWayPolicy3d, Pose2d, Pose3d, Shape2d, Shape3d, ShapeSource2d, ShapeSource3d,
    TriggerExitReason,
};
use serde::{Deserialize, Serialize};

use crate::scene::{Sprite, SpriteShape, Transform};

/// 2D collider ECS component (serializable via `SceneTypeRegistry`).
///
/// Separates immutable geometry (`ShapeSource2d`), local placement (`Pose2d`), mobility
/// (`Static` / `Kinematic`), physical role (`Solid` / `Sensor`), filtering (`CollisionFilter`),
/// and optional directional contact policy (`OneWayPolicy2d`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Collider2d {
    pub shape: ShapeSource2d,
    pub local_pose: Pose2d,
    pub mobility: ColliderMobility,
    pub role: ColliderRole,
    pub filter: CollisionFilter,
    pub one_way: Option<OneWayPolicy2d>,
    pub surface_tag: u16,
    pub enabled: bool,
    /// When `true` and a sibling [`Sprite`] exists, dynamically derives the collision shape
    /// and anchor offset from the sprite's size, shape, anchor, and world XY scale.
    #[serde(default)]
    pub match_sprite: bool,
}

impl Collider2d {
    #[must_use]
    pub fn new(shape: Shape2d) -> Self {
        Self {
            shape: ShapeSource2d::Inline(shape),
            local_pose: Pose2d::IDENTITY,
            mobility: ColliderMobility::Static,
            role: ColliderRole::Solid,
            filter: CollisionFilter::ALL,
            one_way: None,
            surface_tag: 0,
            enabled: true,
            match_sprite: false,
        }
    }

    #[must_use]
    pub fn kinematic(shape: Shape2d) -> Self {
        Self {
            mobility: ColliderMobility::Kinematic,
            ..Self::new(shape)
        }
    }

    #[must_use]
    pub fn sensor(shape: Shape2d) -> Self {
        Self {
            role: ColliderRole::Sensor,
            ..Self::new(shape)
        }
    }

    #[must_use]
    pub fn with_mobility(mut self, mobility: ColliderMobility) -> Self {
        self.mobility = mobility;
        self
    }

    #[must_use]
    pub fn with_role(mut self, role: ColliderRole) -> Self {
        self.role = role;
        self
    }

    #[must_use]
    pub fn with_filter(mut self, filter: CollisionFilter) -> Self {
        self.filter = filter;
        self
    }

    #[must_use]
    pub fn with_one_way(mut self, policy: OneWayPolicy2d) -> Self {
        self.one_way = Some(policy);
        self
    }

    #[must_use]
    pub fn with_local_pose(mut self, pose: Pose2d) -> Self {
        self.local_pose = pose;
        self
    }

    #[must_use]
    pub fn with_surface_tag(mut self, tag: u16) -> Self {
        self.surface_tag = tag;
        self
    }

    /// Enables or disables live tracking of a sibling [`Sprite`]'s size, shape, anchor, and scale.
    #[must_use]
    pub const fn with_match_sprite(mut self, match_sprite: bool) -> Self {
        self.match_sprite = match_sprite;
        self
    }

    /// Derives a 2D collision shape and local pose (anchor offset + capsule axis rotation)
    /// from a [`Sprite`] and unsigned world XY scale.
    ///
    /// - `SpriteShape::Circle` → inscribed `Shape2d::Circle`
    /// - `SpriteShape::Capsule` → axis-aligned `Shape2d::Capsule` (rotated 90° when wider than tall)
    /// - All other shapes → bounding `Shape2d::Box`
    #[must_use]
    pub fn shape_from_sprite(sprite: &Sprite, world_scale: glam::Vec2) -> (Shape2d, Pose2d) {
        let base_size = sprite.custom_size.unwrap_or(glam::Vec2::ONE);
        let sx = if world_scale.x.is_finite() {
            world_scale.x.abs()
        } else {
            1.0
        };
        let sy = if world_scale.y.is_finite() {
            world_scale.y.abs()
        } else {
            1.0
        };
        let size = glam::Vec2::new(
            (base_size.x.abs() * sx).max(1e-4),
            (base_size.y.abs() * sy).max(1e-4),
        );
        let center_offset = (glam::Vec2::splat(0.5) - sprite.anchor) * size;

        let (shape, rot) = match sprite.shape {
            SpriteShape::Circle => (Shape2d::circle(0.5 * size.x.min(size.y)), 0.0),
            SpriteShape::Capsule => {
                let half = size * 0.5;
                if half.x > half.y {
                    let r = half.y;
                    let hh = (half.x - r).max(0.0);
                    (Shape2d::capsule(hh, r), std::f32::consts::FRAC_PI_2)
                } else {
                    let r = half.x;
                    let hh = (half.y - r).max(0.0);
                    (Shape2d::capsule(hh, r), 0.0)
                }
            }
            _ => (Shape2d::box_half_extents(size * 0.5), 0.0),
        };

        (shape, Pose2d::new(center_offset, rot))
    }

    /// Resolves the effective `(ShapeSource2d, Pose2d)` for syncing and debug drawing,
    /// deriving from `sprite` when [`Self::match_sprite`] is `true` and `sprite` is `Some`.
    #[must_use]
    pub fn resolve_shape_and_pose(
        &self,
        sprite: Option<&Sprite>,
        world_scale: glam::Vec2,
    ) -> (ShapeSource2d, Pose2d) {
        if self.match_sprite
            && let Some(sprite) = sprite
        {
            let (shape, sprite_pose) = Self::shape_from_sprite(sprite, world_scale);
            (
                ShapeSource2d::Inline(shape),
                self.local_pose.compose(sprite_pose),
            )
        } else {
            (self.shape.clone(), self.local_pose)
        }
    }
}

/// 3D collider ECS component (serializable via `SceneTypeRegistry`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Collider3d {
    pub shape: ShapeSource3d,
    pub local_pose: Pose3d,
    pub mobility: ColliderMobility,
    pub role: ColliderRole,
    pub filter: CollisionFilter,
    pub one_way: Option<OneWayPolicy3d>,
    pub surface_tag: u16,
    pub enabled: bool,
}

impl Collider3d {
    #[must_use]
    pub fn new(shape: Shape3d) -> Self {
        Self {
            shape: ShapeSource3d::Inline(shape),
            local_pose: Pose3d::IDENTITY,
            mobility: ColliderMobility::Static,
            role: ColliderRole::Solid,
            filter: CollisionFilter::ALL,
            one_way: None,
            surface_tag: 0,
            enabled: true,
        }
    }

    #[must_use]
    pub fn kinematic(shape: Shape3d) -> Self {
        Self {
            mobility: ColliderMobility::Kinematic,
            ..Self::new(shape)
        }
    }

    #[must_use]
    pub fn sensor(shape: Shape3d) -> Self {
        Self {
            role: ColliderRole::Sensor,
            ..Self::new(shape)
        }
    }

    #[must_use]
    pub fn with_mobility(mut self, mobility: ColliderMobility) -> Self {
        self.mobility = mobility;
        self
    }

    #[must_use]
    pub fn with_role(mut self, role: ColliderRole) -> Self {
        self.role = role;
        self
    }

    #[must_use]
    pub fn with_filter(mut self, filter: CollisionFilter) -> Self {
        self.filter = filter;
        self
    }

    #[must_use]
    pub fn with_one_way(mut self, policy: OneWayPolicy3d) -> Self {
        self.one_way = Some(policy);
        self
    }

    #[must_use]
    pub fn with_local_pose(mut self, pose: Pose3d) -> Self {
        self.local_pose = pose;
        self
    }

    #[must_use]
    pub fn with_surface_tag(mut self, tag: u16) -> Self {
        self.surface_tag = tag;
        self
    }
}

/// Snapshot of an entity's `Transform` at the start of the current `FixedUpdate` tick.
///
/// Used both for moving-platform attachment deltas and smooth fixed-timestep render interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PreviousTransform(pub Transform);

/// Deterministic 2D sensor transition event published at the end of every `FixedUpdate` tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollisionEvent2d {
    TriggerEnter {
        sensor: Entity,
        sensor_collider: ColliderHandle,
        other: Entity,
        other_collider: ColliderHandle,
    },
    TriggerStay {
        sensor: Entity,
        sensor_collider: ColliderHandle,
        other: Entity,
        other_collider: ColliderHandle,
    },
    TriggerExit {
        sensor: Entity,
        sensor_collider: ColliderHandle,
        other: Entity,
        other_collider: ColliderHandle,
        reason: TriggerExitReason,
    },
}

/// Deterministic 3D sensor transition event published at the end of every `FixedUpdate` tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollisionEvent3d {
    TriggerEnter {
        sensor: Entity,
        sensor_collider: ColliderHandle,
        other: Entity,
        other_collider: ColliderHandle,
    },
    TriggerStay {
        sensor: Entity,
        sensor_collider: ColliderHandle,
        other: Entity,
        other_collider: ColliderHandle,
    },
    TriggerExit {
        sensor: Entity,
        sensor_collider: ColliderHandle,
        other: Entity,
        other_collider: ColliderHandle,
        reason: TriggerExitReason,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;
    use replicant_collision::Capsule2d;

    #[test]
    fn resolve_shape_and_pose_matches_sprite_shapes_anchors_and_scale() {
        // Default rect with custom size & bottom-center anchor.
        let spr = Sprite::solid(Vec2::new(4.0, 2.0), replicant_gfx::Color::WHITE)
            .with_anchor(Vec2::new(0.5, 0.0));
        let col = Collider2d::new(Shape2d::box_half_extents(Vec2::splat(0.5))).with_match_sprite(true);

        let (shape, pose) = col.resolve_shape_and_pose(Some(&spr), Vec2::new(1.5, 2.0));
        assert_eq!(
            shape,
            ShapeSource2d::Inline(Shape2d::box_half_extents(Vec2::new(3.0, 2.0)))
        );
        assert!((pose.translation - Vec2::new(0.0, 2.0)).length() < 1e-5);
        assert_eq!(pose.rotation, 0.0);

        // Circle uses inscribed radius.
        let circle_spr = Sprite::solid(Vec2::new(6.0, 4.0), replicant_gfx::Color::WHITE)
            .with_shape(SpriteShape::Circle);
        let (shape, pose) = col.resolve_shape_and_pose(Some(&circle_spr), Vec2::ONE);
        assert_eq!(shape, ShapeSource2d::Inline(Shape2d::circle(2.0)));
        assert_eq!(pose, Pose2d::IDENTITY);

        // Horizontal capsule rotates 90 degrees so it aligns with local X.
        let hcap_spr = Sprite::capsule(Vec2::new(6.0, 2.0), replicant_gfx::Color::WHITE);
        let (shape, pose) = col.resolve_shape_and_pose(Some(&hcap_spr), Vec2::ONE);
        assert_eq!(
            shape,
            ShapeSource2d::Inline(Shape2d::Capsule(Capsule2d {
                half_height: 2.0,
                radius: 1.0,
            }))
        );
        assert!((pose.rotation - std::f32::consts::FRAC_PI_2).abs() < 1e-5);

        // Vertical capsule stays unrotated.
        let vcap_spr = Sprite::capsule(Vec2::new(2.0, 6.0), replicant_gfx::Color::WHITE);
        let (shape, pose) = col.resolve_shape_and_pose(Some(&vcap_spr), Vec2::ONE);
        assert_eq!(
            shape,
            ShapeSource2d::Inline(Shape2d::Capsule(Capsule2d {
                half_height: 2.0,
                radius: 1.0,
            }))
        );
        assert_eq!(pose.rotation, 0.0);

        // Non-circle/capsule shape (e.g. Triangle) uses simple bounding Box.
        let tri_spr = Sprite::triangle(Vec2::new(3.0, 5.0), replicant_gfx::Color::WHITE);
        let (shape, _) = col.resolve_shape_and_pose(Some(&tri_spr), Vec2::ONE);
        assert_eq!(
            shape,
            ShapeSource2d::Inline(Shape2d::box_half_extents(Vec2::new(1.5, 2.5)))
        );

        // Opt-in disabled -> leaves authored shape and local_pose untouched.
        let manual = Collider2d::new(Shape2d::box_half_extents(Vec2::splat(0.5)))
            .with_local_pose(Pose2d::from_translation(Vec2::new(1.0, 2.0)));
        let (shape, pose) = manual.resolve_shape_and_pose(Some(&spr), Vec2::splat(3.0));
        assert_eq!(
            shape,
            ShapeSource2d::Inline(Shape2d::box_half_extents(Vec2::splat(0.5)))
        );
        assert_eq!(pose, Pose2d::from_translation(Vec2::new(1.0, 2.0)));
    }

    #[test]
    fn collider_2d_serde_defaults_match_sprite_to_false() {
        let col = Collider2d::new(Shape2d::box_half_extents(Vec2::splat(0.5)));
        let ron_str = ron::to_string(&col).unwrap();
        // Strip the match_sprite field to simulate a pre-existing scene file.
        let legacy = ron_str
            .replace(",match_sprite:false", "")
            .replace("match_sprite:false,", "");
        assert!(!legacy.contains("match_sprite"));
        let decoded: Collider2d = ron::from_str(&legacy).unwrap();
        assert!(!decoded.match_sprite);
    }
}
