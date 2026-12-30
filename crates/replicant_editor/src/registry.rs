//! Editor-local registry of addable ECS components.
//!
//! Kept strictly inside `replicant_editor` so the engine crate (`replicant`) stays free of
//! editor UI metadata and default-construction hooks.

use std::borrow::Cow;

use cerberus::ecs::{Entity, World};
use glam::{Vec2, Vec3};
use replicant::collision_core::{Shape2d, Shape3d};
use replicant::scene::{
    Camera, DirectionalLight, ParticleEffect2d, PointLight, SpotLight, TYPE_NAME_CAMERA,
    TYPE_NAME_CAMERA_2D, TYPE_NAME_DIRECTIONAL_LIGHT, TYPE_NAME_LIGHT_OCCLUDER_2D,
    TYPE_NAME_PARTICLE_EMITTER_2D, TYPE_NAME_POINT_LIGHT, TYPE_NAME_POINT_LIGHT_2D,
    TYPE_NAME_SORT_ORDER_2D, TYPE_NAME_SPOT_LIGHT, TYPE_NAME_SPRITE, TYPE_NAME_SPRITE_ANIMATION,
    TYPE_NAME_SPRITE_SLICE, TYPE_NAME_SVG_ANIMATOR, TYPE_NAME_SVG_NODE_OVERRIDES,
    TYPE_NAME_SVG_RIG_INSTANCE,
};
use replicant::{
    Camera2d, Collider2d, Collider3d, Color, LightOccluder2d, ParticleEmitter2d, PointLight2d,
    SortOrder2d, Sprite, SpriteSheetAnimation, SpriteSlice, SvgAnimator, SvgNodeOverrides,
    SvgRigInstance, TYPE_NAME_COLLIDER_2D, TYPE_NAME_COLLIDER_3D,
};

use crate::commands::{EditorCommand, SetComponentCommand};
use crate::viewport::ViewportMode;

/// Spatial mode(s) in which a component or entity preset is primarily relevant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ComponentDomain {
    /// Relevant only in 2D workflows (e.g., `Sprite`, `Camera2d`, `PointLight2d`).
    Only2D,
    /// Relevant only in 3D workflows (e.g., `Camera`, `DirectionalLight`, `PointLight`).
    Only3D,
    /// Relevant in both 2D and 3D workflows (e.g., scripts, audio, tags).
    #[default]
    Shared,
}

impl ComponentDomain {
    #[inline]
    #[must_use]
    pub const fn matches_viewport(self, mode: ViewportMode) -> bool {
        match (self, mode) {
            (Self::Shared, _) => true,
            (Self::Only2D, ViewportMode::Mode2D) => true,
            (Self::Only3D, ViewportMode::Mode3D) => true,
            _ => false,
        }
    }
}

impl From<replicant::script_sdk::ScriptComponentDomain> for ComponentDomain {
    fn from(domain: replicant::script_sdk::ScriptComponentDomain) -> Self {
        match domain {
            replicant::script_sdk::ScriptComponentDomain::Only2D => Self::Only2D,
            replicant::script_sdk::ScriptComponentDomain::Only3D => Self::Only3D,
            replicant::script_sdk::ScriptComponentDomain::Shared => Self::Shared,
        }
    }
}

/// Editor metadata and default-construction hook for a single component type.
#[derive(Clone, Copy)]
pub struct EditorComponentDesc {
    /// Canonical type name (matches `SceneTypeRegistry` where serialized).
    pub type_name: &'static str,
    /// Short human-readable label displayed in the Add Component bar.
    pub display_name: &'static str,
    /// Coarse grouping label (e.g., `"2D"`, `"2D Lighting"`, `"3D"`).
    pub category: &'static str,
    /// Spatial mode(s) in which this component is primarily applicable.
    pub domain: ComponentDomain,
    /// Returns `true` if `entity` already has this component.
    pub is_present: fn(&World, Entity) -> bool,
    /// Builds an undoable command that attaches a sensible default instance to `entity`.
    pub add_default_cmd: fn(Entity, &World) -> Box<dyn EditorCommand>,
}

impl std::fmt::Debug for EditorComponentDesc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EditorComponentDesc")
            .field("type_name", &self.type_name)
            .field("display_name", &self.display_name)
            .field("category", &self.category)
            .field("domain", &self.domain)
            .finish()
    }
}

/// Snapshot entry for the Inspector's "Add Component" bar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddableComponentEntry {
    pub type_name: Cow<'static, str>,
    pub display_name: Cow<'static, str>,
    pub category: Cow<'static, str>,
    pub domain: ComponentDomain,
}

/// Editor-local registry mapping component type names to UI metadata and undoable add commands.
#[derive(Debug, Default, Clone)]
pub struct EditorComponentRegistry {
    entries: Vec<EditorComponentDesc>,
}

impl EditorComponentRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a registry pre-populated with Replicant's built-in 2D and 3D scene components.
    #[must_use]
    pub fn with_builtins() -> Self {
        let mut reg = Self::new();

        // 2D rendering & camera
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_SPRITE,
            display_name: "Sprite",
            category: "2D",
            domain: ComponentDomain::Only2D,
            is_present: |w, e| w.has::<Sprite>(e),
            add_default_cmd: |e, _| {
                Box::new(
                    SetComponentCommand::new(
                        e,
                        None,
                        Some(Sprite::solid(Vec2::ONE, Color::rgba(120, 190, 250, 255))),
                    )
                    .with_label("Add Sprite"),
                )
            },
        });
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_SORT_ORDER_2D,
            display_name: "SortOrder2d",
            category: "2D",
            domain: ComponentDomain::Only2D,
            is_present: |w, e| w.has::<SortOrder2d>(e),
            add_default_cmd: |e, _| {
                Box::new(
                    SetComponentCommand::new(e, None, Some(SortOrder2d::default()))
                        .with_label("Add SortOrder2d"),
                )
            },
        });
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_SPRITE_SLICE,
            display_name: "SpriteSlice",
            category: "2D",
            domain: ComponentDomain::Only2D,
            is_present: |w, e| w.has::<SpriteSlice>(e),
            add_default_cmd: |e, _| {
                Box::new(
                    SetComponentCommand::new(e, None, Some(SpriteSlice::uniform(0.25, 0.25)))
                        .with_label("Add SpriteSlice"),
                )
            },
        });
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_SPRITE_ANIMATION,
            display_name: "SpriteSheetAnimation",
            category: "2D",
            domain: ComponentDomain::Only2D,
            is_present: |w, e| w.has::<SpriteSheetAnimation>(e),
            add_default_cmd: |e, _| {
                Box::new(
                    SetComponentCommand::new(
                        e,
                        None,
                        Some(SpriteSheetAnimation::from_range(0, 4, 8.0)),
                    )
                    .with_label("Add SpriteSheetAnimation"),
                )
            },
        });
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_CAMERA_2D,
            display_name: "Camera2d",
            category: "2D",
            domain: ComponentDomain::Only2D,
            is_present: |w, e| w.has::<Camera2d>(e),
            add_default_cmd: |e, w| {
                let mut cam = Camera2d::pixels_per_unit(32.0, 1.0);
                cam.active = false;
                if let Some(member) = w.get::<replicant::SceneMember>(e)
                    && member.layer != replicant::IsolationLayer::DEFAULT
                {
                    cam.render_layers = member.layer.mask();
                }
                Box::new(
                    SetComponentCommand::new(e, None, Some(cam)).with_label("Add Camera2d"),
                )
            },
        });
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_PARTICLE_EMITTER_2D,
            display_name: "ParticleEmitter2d",
            category: "2D",
            domain: ComponentDomain::Only2D,
            is_present: |w, e| w.has::<ParticleEmitter2d>(e),
            add_default_cmd: |e, _| {
                Box::new(
                    SetComponentCommand::new(
                        e,
                        None,
                        Some(ParticleEmitter2d::new(ParticleEffect2d::default())),
                    )
                    .with_label("Add ParticleEmitter2d"),
                )
            },
        });

        // 2D SVG animation
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_SVG_RIG_INSTANCE,
            display_name: "SvgRigInstance",
            category: "2D SVG Animation",
            domain: ComponentDomain::Only2D,
            is_present: |w, e| w.has::<SvgRigInstance>(e),
            add_default_cmd: |e, _| {
                Box::new(
                    SetComponentCommand::new(e, None, Some(SvgRigInstance::default()))
                        .with_label("Add SvgRigInstance"),
                )
            },
        });
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_SVG_ANIMATOR,
            display_name: "SvgAnimator",
            category: "2D SVG Animation",
            domain: ComponentDomain::Only2D,
            is_present: |w, e| w.has::<SvgAnimator>(e),
            add_default_cmd: |e, _| {
                Box::new(
                    SetComponentCommand::new(e, None, Some(SvgAnimator::new()))
                        .with_label("Add SvgAnimator"),
                )
            },
        });
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_SVG_NODE_OVERRIDES,
            display_name: "SvgNodeOverrides",
            category: "2D SVG Animation",
            domain: ComponentDomain::Only2D,
            is_present: |w, e| w.has::<SvgNodeOverrides>(e),
            add_default_cmd: |e, _| {
                Box::new(
                    SetComponentCommand::new(e, None, Some(SvgNodeOverrides::new()))
                        .with_label("Add SvgNodeOverrides"),
                )
            },
        });

        // 2D lighting
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_POINT_LIGHT_2D,
            display_name: "PointLight2d",
            category: "2D Lighting",
            domain: ComponentDomain::Only2D,
            is_present: |w, e| w.has::<PointLight2d>(e),
            add_default_cmd: |e, _| {
                Box::new(
                    SetComponentCommand::new(e, None, Some(PointLight2d::default()))
                        .with_label("Add PointLight2d"),
                )
            },
        });
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_LIGHT_OCCLUDER_2D,
            display_name: "LightOccluder2d",
            category: "2D Lighting",
            domain: ComponentDomain::Only2D,
            is_present: |w, e| w.has::<LightOccluder2d>(e),
            add_default_cmd: |e, world| {
                // Match sibling Sprite shape & bounds when available so new occluders align
                // immediately and continue following sprite edits.
                let occluder = if let Some(sprite) = world.get::<Sprite>(e) {
                    LightOccluder2d::from_sprite(sprite).with_match_sprite(true)
                } else {
                    LightOccluder2d::rect(Vec2::ONE)
                };
                Box::new(
                    SetComponentCommand::new(e, None, Some(occluder))
                        .with_label("Add LightOccluder2d"),
                )
            },
        });

        // 2D Physics / Collision
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_COLLIDER_2D,
            display_name: "Collider2d",
            category: "2D Physics",
            domain: ComponentDomain::Only2D,
            is_present: |w, e| w.has::<Collider2d>(e),
            add_default_cmd: |e, world| {
                // Match sibling Sprite bounds when available for instant WYSIWYG alignment.
                let shape = if let Some(sprite) = world.get::<Sprite>(e) {
                    let size = sprite.custom_size.unwrap_or(Vec2::ONE);
                    match sprite.shape {
                        replicant::SpriteShape::Circle => Shape2d::circle(size.x.max(size.y) * 0.5),
                        replicant::SpriteShape::Capsule => {
                            let r = (size.x * 0.5).min(size.y * 0.5);
                            let hh = ((size.y * 0.5) - r).max(0.0);
                            Shape2d::capsule(hh, r)
                        }
                        _ => Shape2d::box_half_extents(size * 0.5),
                    }
                } else {
                    Shape2d::box_half_extents(Vec2::splat(0.5))
                };
                Box::new(
                    SetComponentCommand::new(e, None, Some(Collider2d::new(shape)))
                        .with_label("Add Collider2d"),
                )
            },
        });

        // 3D Physics / Collision
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_COLLIDER_3D,
            display_name: "Collider3d",
            category: "3D Physics",
            domain: ComponentDomain::Only3D,
            is_present: |w, e| w.has::<Collider3d>(e),
            add_default_cmd: |e, _| {
                Box::new(
                    SetComponentCommand::new(
                        e,
                        None,
                        Some(Collider3d::new(Shape3d::box_half_extents(Vec3::splat(0.5)))),
                    )
                    .with_label("Add Collider3d"),
                )
            },
        });

        // 3D camera & lighting
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_CAMERA,
            display_name: "Camera (3D)",
            category: "3D",
            domain: ComponentDomain::Only3D,
            is_present: |w, e| w.has::<Camera>(e),
            add_default_cmd: |e, w| {
                let mut cam = Camera::default();
                cam.active = false;
                if let Some(member) = w.get::<replicant::SceneMember>(e)
                    && member.layer != replicant::IsolationLayer::DEFAULT
                {
                    cam.render_layers = member.layer.mask();
                }
                Box::new(SetComponentCommand::new(e, None, Some(cam)).with_label("Add Camera"))
            },
        });
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_DIRECTIONAL_LIGHT,
            display_name: "DirectionalLight",
            category: "3D Lighting",
            domain: ComponentDomain::Only3D,
            is_present: |w, e| w.has::<DirectionalLight>(e),
            add_default_cmd: |e, _| {
                Box::new(
                    SetComponentCommand::new(e, None, Some(DirectionalLight::default()))
                        .with_label("Add DirectionalLight"),
                )
            },
        });
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_POINT_LIGHT,
            display_name: "PointLight",
            category: "3D Lighting",
            domain: ComponentDomain::Only3D,
            is_present: |w, e| w.has::<PointLight>(e),
            add_default_cmd: |e, _| {
                Box::new(
                    SetComponentCommand::new(e, None, Some(PointLight::default()))
                        .with_label("Add PointLight"),
                )
            },
        });
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_SPOT_LIGHT,
            display_name: "SpotLight",
            category: "3D Lighting",
            domain: ComponentDomain::Only3D,
            is_present: |w, e| w.has::<SpotLight>(e),
            add_default_cmd: |e, _| {
                Box::new(
                    SetComponentCommand::new(e, None, Some(SpotLight::default()))
                        .with_label("Add SpotLight"),
                )
            },
        });

        reg
    }

    /// Registers or replaces a component descriptor keyed by `type_name`.
    pub fn register(&mut self, desc: EditorComponentDesc) {
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|entry| entry.type_name == desc.type_name)
        {
            *existing = desc;
        } else {
            self.entries.push(desc);
        }
    }

    #[inline]
    #[must_use]
    pub fn entries(&self) -> &[EditorComponentDesc] {
        &self.entries
    }

    #[must_use]
    pub fn get(&self, type_name: &str) -> Option<&EditorComponentDesc> {
        self.entries.iter().find(|entry| entry.type_name == type_name)
    }

    /// Lists components that are not currently attached to `entity`.
    #[must_use]
    pub fn available_for(&self, world: &World, entity: Entity) -> Vec<AddableComponentEntry> {
        self.entries
            .iter()
            .filter(|desc| !(desc.is_present)(world, entity))
            .map(|desc| AddableComponentEntry {
                type_name: Cow::Borrowed(desc.type_name),
                display_name: Cow::Borrowed(desc.display_name),
                category: Cow::Borrowed(desc.category),
                domain: desc.domain,
            })
            .collect()
    }

    /// Lists components not currently attached to `entity` that match `mode` (including `Shared`).
    #[must_use]
    pub fn available_for_mode(
        &self,
        world: &World,
        entity: Entity,
        mode: ViewportMode,
    ) -> Vec<AddableComponentEntry> {
        self.entries
            .iter()
            .filter(|desc| desc.domain.matches_viewport(mode) && !(desc.is_present)(world, entity))
            .map(|desc| AddableComponentEntry {
                type_name: Cow::Borrowed(desc.type_name),
                display_name: Cow::Borrowed(desc.display_name),
                category: Cow::Borrowed(desc.category),
                domain: desc.domain,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::UndoStack;
    use replicant::{Transform, spawn_spatial};

    #[test]
    fn registry_lists_missing_components_and_adds_undoable_light_occluder_matching_sprite() {
        let reg = EditorComponentRegistry::with_builtins();
        assert!(reg.get(TYPE_NAME_LIGHT_OCCLUDER_2D).is_some());

        let mut world = World::new();
        let entity = spawn_spatial(&mut world, Transform::IDENTITY);
        world
            .add_component(
                entity,
                Sprite::solid(Vec2::new(2.0, 4.0), Color::WHITE),
            )
            .unwrap();

        let available = reg.available_for(&world, entity);
        assert!(!available.iter().any(|e| e.type_name == TYPE_NAME_SPRITE));
        assert!(
            available
                .iter()
                .any(|e| e.type_name == TYPE_NAME_LIGHT_OCCLUDER_2D)
        );

        let desc = reg.get(TYPE_NAME_LIGHT_OCCLUDER_2D).unwrap();
        let cmd = (desc.add_default_cmd)(entity, &world);
        let mut undo = UndoStack::default();
        undo.execute(cmd, &mut world).unwrap();

        let occ = world.get::<LightOccluder2d>(entity).unwrap();
        assert!(occ.enabled);
        assert!(occ.match_sprite);
        assert_eq!(occ.segments.len(), 4);
        assert_eq!(occ.segments[0][0], Vec2::new(-1.0, -2.0));
        assert_eq!(occ.segments[1][0], Vec2::new(1.0, -2.0));

        assert!(
            !reg.available_for(&world, entity)
                .iter()
                .any(|e| e.type_name == TYPE_NAME_LIGHT_OCCLUDER_2D)
        );

        undo.undo(&mut world).unwrap();
        assert!(!world.has::<LightOccluder2d>(entity));
        undo.redo(&mut world).unwrap();
        assert!(world.has::<LightOccluder2d>(entity));

        // ScriptData is an internal storage container; individual ECS script components
        // are surfaced dynamically from ScriptHost instead of exposing raw ScriptData.
        assert!(reg.get(replicant::scene::TYPE_NAME_SCRIPT_DATA).is_none());
    }

    #[test]
    fn add_light_occluder_to_primitive_sprites_follows_shape() {
        let reg = EditorComponentRegistry::with_builtins();
        let desc = reg.get(TYPE_NAME_LIGHT_OCCLUDER_2D).unwrap();
        let mut world = World::new();
        let mut undo = UndoStack::default();

        let cases: [(Sprite, usize); 6] = [
            (Sprite::circle(0.5, Color::WHITE), 16),
            (Sprite::triangle(Vec2::splat(2.0), Color::WHITE), 3),
            (Sprite::hexagon(0.5, true, Color::WHITE), 6),
            (Sprite::star(5, 0.5, 0.45, Color::WHITE), 10),
            (Sprite::capsule(Vec2::new(2.0, 1.0), Color::WHITE), 18),
            (
                Sprite::rounded_rect(Vec2::new(2.0, 1.0), 0.2, Color::WHITE),
                20,
            ),
        ];

        for (sprite, expected_segments) in cases {
            let e = spawn_spatial(&mut world, Transform::IDENTITY);
            world.add_component(e, sprite).unwrap();
            let cmd = (desc.add_default_cmd)(e, &world);
            undo.execute(cmd, &mut world).unwrap();
            let occ = world.get::<LightOccluder2d>(e).unwrap();
            assert!(occ.enabled);
            assert!(occ.match_sprite);
            assert_eq!(occ.segments.len(), expected_segments);
        }

        // Without a sibling Sprite, defaults to a custom unit rect (match_sprite = false).
        let bare = spawn_spatial(&mut world, Transform::IDENTITY);
        let cmd = (desc.add_default_cmd)(bare, &world);
        undo.execute(cmd, &mut world).unwrap();
        let bare_occ = world.get::<LightOccluder2d>(bare).unwrap();
        assert!(!bare_occ.match_sprite);
        assert_eq!(bare_occ.segments.len(), 4);
    }

    #[test]
    fn component_domain_filters_2d_3d_and_shared() {
        assert!(ComponentDomain::Only2D.matches_viewport(ViewportMode::Mode2D));
        assert!(!ComponentDomain::Only2D.matches_viewport(ViewportMode::Mode3D));
        assert!(!ComponentDomain::Only3D.matches_viewport(ViewportMode::Mode2D));
        assert!(ComponentDomain::Only3D.matches_viewport(ViewportMode::Mode3D));
        assert!(ComponentDomain::Shared.matches_viewport(ViewportMode::Mode2D));
        assert!(ComponentDomain::Shared.matches_viewport(ViewportMode::Mode3D));

        let mut reg = EditorComponentRegistry::with_builtins();
        reg.register(EditorComponentDesc {
            type_name: "test::SharedTag",
            display_name: "SharedTag",
            category: "General",
            domain: ComponentDomain::Shared,
            is_present: |_, _| false,
            add_default_cmd: |e, _| {
                Box::new(SetComponentCommand::new(e, None, Some(SortOrder2d::default())))
            },
        });

        let mut world = World::new();
        let entity = spawn_spatial(&mut world, Transform::IDENTITY);

        let avail_2d = reg.available_for_mode(&world, entity, ViewportMode::Mode2D);
        assert!(avail_2d.iter().any(|e| e.type_name == TYPE_NAME_SPRITE));
        assert!(avail_2d.iter().any(|e| e.type_name == TYPE_NAME_CAMERA_2D));
        assert!(avail_2d.iter().any(|e| e.type_name == TYPE_NAME_POINT_LIGHT_2D));
        assert!(avail_2d.iter().any(|e| e.type_name == TYPE_NAME_COLLIDER_2D));
        assert!(avail_2d.iter().any(|e| e.type_name == "test::SharedTag"));
        assert!(!avail_2d.iter().any(|e| e.type_name == TYPE_NAME_CAMERA));
        assert!(!avail_2d.iter().any(|e| e.type_name == TYPE_NAME_DIRECTIONAL_LIGHT));
        assert!(!avail_2d.iter().any(|e| e.type_name == TYPE_NAME_POINT_LIGHT));
        assert!(!avail_2d.iter().any(|e| e.type_name == TYPE_NAME_SPOT_LIGHT));
        assert!(!avail_2d.iter().any(|e| e.type_name == TYPE_NAME_COLLIDER_3D));

        let avail_3d = reg.available_for_mode(&world, entity, ViewportMode::Mode3D);
        assert!(avail_3d.iter().any(|e| e.type_name == TYPE_NAME_CAMERA));
        assert!(avail_3d.iter().any(|e| e.type_name == TYPE_NAME_DIRECTIONAL_LIGHT));
        assert!(avail_3d.iter().any(|e| e.type_name == TYPE_NAME_POINT_LIGHT));
        assert!(avail_3d.iter().any(|e| e.type_name == TYPE_NAME_SPOT_LIGHT));
        assert!(avail_3d.iter().any(|e| e.type_name == TYPE_NAME_COLLIDER_3D));
        assert!(avail_3d.iter().any(|e| e.type_name == "test::SharedTag"));
        assert!(!avail_3d.iter().any(|e| e.type_name == TYPE_NAME_SPRITE));
        assert!(!avail_3d.iter().any(|e| e.type_name == TYPE_NAME_CAMERA_2D));
        assert!(!avail_3d.iter().any(|e| e.type_name == TYPE_NAME_POINT_LIGHT_2D));
        assert!(!avail_3d.iter().any(|e| e.type_name == TYPE_NAME_COLLIDER_2D));
    }

    #[test]
    fn registry_adds_collider_2d_matching_sprite_and_collider_3d() {
        let reg = EditorComponentRegistry::with_builtins();
        let mut world = World::new();
        let e2 = spawn_spatial(&mut world, Transform::IDENTITY);
        world
            .add_component(e2, Sprite::solid(Vec2::new(4.0, 2.0), Color::WHITE))
            .unwrap();

        let mut cmd2 = (reg
            .get(TYPE_NAME_COLLIDER_2D)
            .expect("Collider2d registered")
            .add_default_cmd)(e2, &world);
        cmd2.apply(&mut world).unwrap();
        let col2 = world.get::<Collider2d>(e2).expect("Collider2d attached");
        assert_eq!(
            col2.shape,
            replicant::collision_core::ShapeSource2d::Inline(Shape2d::box_half_extents(Vec2::new(
                2.0, 1.0
            )))
        );

        let e3 = spawn_spatial(&mut world, Transform::IDENTITY);
        let mut cmd3 = (reg
            .get(TYPE_NAME_COLLIDER_3D)
            .expect("Collider3d registered")
            .add_default_cmd)(e3, &world);
        cmd3.apply(&mut world).unwrap();
        assert!(world.has::<Collider3d>(e3));
    }

    #[test]
    fn registry_exposes_svg_anim_components_in_2d_mode() {
        let reg = EditorComponentRegistry::with_builtins();
        let mut world = World::new();
        let entity = spawn_spatial(&mut world, Transform::IDENTITY);

        let avail_2d = reg.available_for_mode(&world, entity, ViewportMode::Mode2D);
        assert!(avail_2d.iter().any(|e| e.type_name == TYPE_NAME_SVG_RIG_INSTANCE));
        assert!(avail_2d.iter().any(|e| e.type_name == TYPE_NAME_SVG_ANIMATOR));
        assert!(avail_2d.iter().any(|e| e.type_name == TYPE_NAME_SVG_NODE_OVERRIDES));

        let mut undo = UndoStack::default();
        for type_name in [
            TYPE_NAME_SVG_RIG_INSTANCE,
            TYPE_NAME_SVG_ANIMATOR,
            TYPE_NAME_SVG_NODE_OVERRIDES,
        ] {
            let desc = reg.get(type_name).unwrap();
            let cmd = (desc.add_default_cmd)(entity, &world);
            undo.execute(cmd, &mut world).unwrap();
        }
        assert!(world.has::<SvgRigInstance>(entity));
        assert!(world.has::<SvgAnimator>(entity));
        assert!(world.has::<SvgNodeOverrides>(entity));

        let avail_after = reg.available_for_mode(&world, entity, ViewportMode::Mode2D);
        assert!(!avail_after.iter().any(|e| e.type_name == TYPE_NAME_SVG_RIG_INSTANCE));
        assert!(!avail_after.iter().any(|e| e.type_name == TYPE_NAME_SVG_ANIMATOR));
        assert!(!avail_after.iter().any(|e| e.type_name == TYPE_NAME_SVG_NODE_OVERRIDES));
    }
}
