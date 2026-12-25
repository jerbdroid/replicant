//! Editor-local registry of addable ECS components.
//!
//! Kept strictly inside `replicant_editor` so the engine crate (`replicant`) stays free of
//! editor UI metadata and default-construction hooks.

use cerberus::ecs::{Entity, World};
use glam::Vec2;
use replicant::scene::{
    Camera, DirectionalLight, ParticleEffect2d, PointLight, SpotLight, TYPE_NAME_CAMERA,
    TYPE_NAME_CAMERA_2D, TYPE_NAME_DIRECTIONAL_LIGHT, TYPE_NAME_LIGHT_OCCLUDER_2D,
    TYPE_NAME_PARTICLE_EMITTER_2D, TYPE_NAME_POINT_LIGHT, TYPE_NAME_POINT_LIGHT_2D,
    TYPE_NAME_SCRIPT_DATA, TYPE_NAME_SORT_ORDER_2D, TYPE_NAME_SPOT_LIGHT, TYPE_NAME_SPRITE,
    TYPE_NAME_SPRITE_ANIMATION, TYPE_NAME_SPRITE_SLICE,
};
use replicant::{
    Camera2d, Color, LightOccluder2d, ParticleEmitter2d, PointLight2d, ScriptData, SortOrder2d,
    Sprite, SpriteSheetAnimation, SpriteSlice,
};

use crate::commands::{EditorCommand, SetComponentCommand};

/// Editor metadata and default-construction hook for a single component type.
#[derive(Clone, Copy)]
pub struct EditorComponentDesc {
    /// Canonical type name (matches `SceneTypeRegistry` where serialized).
    pub type_name: &'static str,
    /// Short human-readable label displayed in the Add Component bar.
    pub display_name: &'static str,
    /// Coarse grouping label (e.g., `"2D"`, `"2D Lighting"`, `"3D"`).
    pub category: &'static str,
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
            .finish()
    }
}

/// Snapshot entry for the Inspector's "Add Component" bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AddableComponentEntry {
    pub type_name: &'static str,
    pub display_name: &'static str,
    pub category: &'static str,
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
            is_present: |w, e| w.has::<Camera2d>(e),
            add_default_cmd: |e, _| {
                let mut cam = Camera2d::default();
                cam.active = false;
                Box::new(
                    SetComponentCommand::new(e, None, Some(cam)).with_label("Add Camera2d"),
                )
            },
        });
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_PARTICLE_EMITTER_2D,
            display_name: "ParticleEmitter2d",
            category: "2D",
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

        // 2D lighting
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_POINT_LIGHT_2D,
            display_name: "PointLight2d",
            category: "2D Lighting",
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
            is_present: |w, e| w.has::<LightOccluder2d>(e),
            add_default_cmd: |e, world| {
                // Match sibling Sprite bounds when available so new occluders align immediately.
                let occluder = if let Some(sprite) = world.get::<Sprite>(e) {
                    let size = sprite.custom_size.unwrap_or(Vec2::ONE);
                    LightOccluder2d::rect_with_anchor(size, sprite.anchor)
                } else {
                    LightOccluder2d::rect(Vec2::ONE)
                };
                Box::new(
                    SetComponentCommand::new(e, None, Some(occluder))
                        .with_label("Add LightOccluder2d"),
                )
            },
        });

        // 3D camera & lighting
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_CAMERA,
            display_name: "Camera (3D)",
            category: "3D",
            is_present: |w, e| w.has::<Camera>(e),
            add_default_cmd: |e, _| {
                let mut cam = Camera::default();
                cam.active = false;
                Box::new(SetComponentCommand::new(e, None, Some(cam)).with_label("Add Camera"))
            },
        });
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_DIRECTIONAL_LIGHT,
            display_name: "DirectionalLight",
            category: "3D Lighting",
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
            is_present: |w, e| w.has::<SpotLight>(e),
            add_default_cmd: |e, _| {
                Box::new(
                    SetComponentCommand::new(e, None, Some(SpotLight::default()))
                        .with_label("Add SpotLight"),
                )
            },
        });

        // Scripting
        reg.register(EditorComponentDesc {
            type_name: TYPE_NAME_SCRIPT_DATA,
            display_name: "ScriptData",
            category: "Scripting",
            is_present: |w, e| w.has::<ScriptData>(e),
            add_default_cmd: |e, _| {
                Box::new(
                    SetComponentCommand::new(e, None, Some(ScriptData::default()))
                        .with_label("Add ScriptData"),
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
                type_name: desc.type_name,
                display_name: desc.display_name,
                category: desc.category,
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

        // Verify ScriptData is registered and undoable via the editor registry.
        let script_desc = reg
            .get(TYPE_NAME_SCRIPT_DATA)
            .expect("ScriptData registered");
        assert_eq!(script_desc.category, "Scripting");
        let add_script = (script_desc.add_default_cmd)(entity, &world);
        undo.execute(add_script, &mut world).unwrap();
        assert!(world.has::<ScriptData>(entity));
        undo.undo(&mut world).unwrap();
        assert!(!world.has::<ScriptData>(entity));
    }
}
