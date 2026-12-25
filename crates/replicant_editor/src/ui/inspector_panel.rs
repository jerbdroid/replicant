//! Inspector GPUI panel with dedicated 2D component editors (`Transform`, `Sprite`,
//! `SortOrder2d`, `PointLight2d`, `Camera2d`) and a generic `SceneValue` fallback
//! for any other component registered in `SceneTypeRegistry`.

use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

use cerberus::ecs::Entity;
use glam::{Quat, Vec2};
use gpui::{
    AnyElement, Context, ElementId, EventEmitter, InteractiveElement, IntoElement, ParentElement,
    Render, ScrollHandle, StatefulInteractiveElement, Styled, Window, div, px, rgb,
};
use replicant::{
    Camera2d, Color, LightOccluder2d, PointLight2d, SceneValue, SortOrder2d, SortingLayer, Sprite,
    Transform,
};

use crate::commands::{
    EditorCommand, SetCamera2dCommand, SetComponentCommand, SetComponentValueCommand,
    SetPointLight2dCommand, SetSortOrder2dCommand, SetSpriteCommand, SetTransformCommand,
};
use crate::host::EngineHost;
use crate::ui::EditorChanged;

/// GPUI view inspecting and editing the currently selected entity.
pub struct InspectorPanel {
    host: Rc<RefCell<EngineHost>>,
    show_3d_transform: bool,
    collapsed_components: HashSet<String>,
    scroll_handle: ScrollHandle,
}

impl EventEmitter<EditorChanged> for InspectorPanel {}

impl InspectorPanel {
    pub fn new(host: Rc<RefCell<EngineHost>>) -> Self {
        Self {
            host,
            show_3d_transform: false,
            collapsed_components: HashSet::new(),
            scroll_handle: ScrollHandle::new(),
        }
    }

    fn toggle_component_collapsed(&mut self, key: &str, cx: &mut Context<Self>) {
        if !self.collapsed_components.remove(key) {
            self.collapsed_components.insert(key.to_string());
        }
        cx.notify();
    }

    fn run_cmd(&mut self, cmd: Box<dyn EditorCommand>, cx: &mut Context<Self>) {
        if let Err(err) = self.host.borrow_mut().execute_command(cmd) {
            log::error!("Inspector command failed: {err}");
        }
        cx.emit(EditorChanged);
        cx.notify();
    }

    fn render_transform_card(
        &self,
        entity: Entity,
        tf: Transform,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let (_, _, rot_z_rad) = tf.rotation.to_euler(glam::EulerRot::XYZ);
        let rot_z_deg = rot_z_rad.to_degrees();
        let collapsed = self.collapsed_components.contains("Transform");

        let mut card = section_card(
            "tf-toggle",
            "Transform",
            collapsed,
            Some(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .child(small_chip(
                        "tf-3d-toggle",
                        if self.show_3d_transform { "2D+3D" } else { "2D" },
                        self.show_3d_transform,
                        cx.listener(|this, _, _, cx| {
                            this.show_3d_transform = !this.show_3d_transform;
                            cx.notify();
                        }),
                    ))
                    .child(small_chip(
                        "tf-reset",
                        "Reset",
                        false,
                        cx.listener(move |this, _, _, cx| {
                            this.run_cmd(
                                Box::new(SetTransformCommand::new(entity, tf, Transform::IDENTITY)),
                                cx,
                            );
                        }),
                    ))
                    .into_any_element(),
            ),
            cx.listener(|this, _, _, cx| {
                this.toggle_component_collapsed("Transform", cx);
            }),
        );

        if collapsed {
            return card.into_any_element();
        }

        card = card
            .child(float_stepper_row(
                "tf-pos-x",
                "Pos X",
                tf.translation.x,
                0.25,
                cx.listener(move |this, _, _, cx| {
                    let mut next = tf;
                    next.translation.x -= 0.25;
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = tf;
                    next.translation.x += 0.25;
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                }),
            ))
            .child(float_stepper_row(
                "tf-pos-y",
                "Pos Y",
                tf.translation.y,
                0.25,
                cx.listener(move |this, _, _, cx| {
                    let mut next = tf;
                    next.translation.y -= 0.25;
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = tf;
                    next.translation.y += 0.25;
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                }),
            ))
            .child(float_stepper_row(
                "tf-rot-z",
                "Rot Z°",
                rot_z_deg,
                15.0,
                cx.listener(move |this, _, _, cx| {
                    let mut next = tf;
                    next.rotation = Quat::from_rotation_z((rot_z_deg - 15.0).to_radians());
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = tf;
                    next.rotation = Quat::from_rotation_z((rot_z_deg + 15.0).to_radians());
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                }),
            ))
            .child(float_stepper_row(
                "tf-scl-x",
                "Scale X",
                tf.scale.x,
                0.25,
                cx.listener(move |this, _, _, cx| {
                    let mut next = tf;
                    next.scale.x = (next.scale.x - 0.25).max(0.05);
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = tf;
                    next.scale.x += 0.25;
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                }),
            ))
            .child(float_stepper_row(
                "tf-scl-y",
                "Scale Y",
                tf.scale.y,
                0.25,
                cx.listener(move |this, _, _, cx| {
                    let mut next = tf;
                    next.scale.y = (next.scale.y - 0.25).max(0.05);
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = tf;
                    next.scale.y += 0.25;
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                }),
            ));

        if self.show_3d_transform {
            card = card.child(float_stepper_row(
                "tf-pos-z",
                "Pos Z",
                tf.translation.z,
                0.25,
                cx.listener(move |this, _, _, cx| {
                    let mut next = tf;
                    next.translation.z -= 0.25;
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = tf;
                    next.translation.z += 0.25;
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                }),
            ));
        }

        card.into_any_element()
    }

    fn render_sprite_card(
        &self,
        entity: Entity,
        sprite: Sprite,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("Sprite");
        let s_remove = sprite.clone();

        let card = section_card(
            "spr-toggle",
            "Sprite (2D)",
            collapsed,
            Some(
                small_chip(
                    "spr-remove",
                    "Remove",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(entity, Some(s_remove.clone()), None)),
                            cx,
                        );
                    }),
                )
                .into_any_element(),
            ),
            cx.listener(|this, _, _, cx| {
                this.toggle_component_collapsed("Sprite", cx);
            }),
        );

        if collapsed {
            return card.into_any_element();
        }

        let size = sprite.custom_size.unwrap_or(Vec2::ONE);
        let s_vis = sprite.clone();
        let s_fx = sprite.clone();
        let s_fy = sprite.clone();
        let s_w_dec = sprite.clone();
        let s_w_inc = sprite.clone();
        let s_h_dec = sprite.clone();
        let s_h_inc = sprite.clone();

        let palette: [(&'static str, Color, u32); 6] = [
            ("sw-sky", Color::rgba(82, 184, 245, 255), 0x52b8f5),
            ("sw-mint", Color::rgba(92, 199, 122, 255), 0x5cc77a),
            ("sw-amber", Color::rgba(242, 166, 71, 255), 0xf2a647),
            ("sw-coral", Color::rgba(235, 89, 115, 255), 0xeb5973),
            ("sw-violet", Color::rgba(167, 139, 250, 255), 0xa78bfa),
            ("sw-white", Color::rgba(240, 244, 248, 255), 0xf0f4f8),
        ];

        let mut swatch_row = div().flex().items_center().gap(px(5.0)).pt(px(2.0)).child(
            div()
                .w(px(58.0))
                .text_xs()
                .text_color(rgb(0x94a3b8))
                .child("Color"),
        );
        for (id, color, hex) in palette {
            let s_cur = sprite.clone();
            swatch_row = swatch_row.child(
                div()
                    .id(id)
                    .w(px(16.0))
                    .h(px(16.0))
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .bg(rgb(hex))
                    .border_1()
                    .border_color(if sprite.color == color {
                        rgb(0xffffff)
                    } else {
                        rgb(0x2e3340)
                    })
                    .on_click(cx.listener(move |this, _, _, cx| {
                        let mut next = s_cur.clone();
                        next.color = color;
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(entity, Some(s_cur.clone()), Some(next))),
                            cx,
                        );
                    })),
            );
        }

        card.child(
            div()
                .flex()
                .items_center()
                .gap(px(4.0))
                .child(small_chip(
                    "spr-vis",
                    if sprite.visible { "Visible" } else { "Hidden" },
                    sprite.visible,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_vis.clone();
                        next.visible = !next.visible;
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(entity, Some(s_vis.clone()), Some(next))),
                            cx,
                        );
                    }),
                ))
                .child(small_chip(
                    "spr-fx",
                    "Flip X",
                    sprite.flip_x,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_fx.clone();
                        next.flip_x = !next.flip_x;
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(entity, Some(s_fx.clone()), Some(next))),
                            cx,
                        );
                    }),
                ))
                .child(small_chip(
                    "spr-fy",
                    "Flip Y",
                    sprite.flip_y,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_fy.clone();
                        next.flip_y = !next.flip_y;
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(entity, Some(s_fy.clone()), Some(next))),
                            cx,
                        );
                    }),
                )),
        )
        .child(float_stepper_row(
            "spr-size-w",
            "Width",
            size.x,
            0.25,
            cx.listener(move |this, _, _, cx| {
                let mut next = s_w_dec.clone();
                let cur = next.custom_size.unwrap_or(Vec2::ONE);
                next.custom_size = Some(Vec2::new((cur.x - 0.25).max(0.1), cur.y));
                this.run_cmd(
                    Box::new(SetSpriteCommand::new(entity, Some(s_w_dec.clone()), Some(next))),
                    cx,
                );
            }),
            cx.listener(move |this, _, _, cx| {
                let mut next = s_w_inc.clone();
                let cur = next.custom_size.unwrap_or(Vec2::ONE);
                next.custom_size = Some(Vec2::new(cur.x + 0.25, cur.y));
                this.run_cmd(
                    Box::new(SetSpriteCommand::new(entity, Some(s_w_inc.clone()), Some(next))),
                    cx,
                );
            }),
        ))
        .child(float_stepper_row(
            "spr-size-h",
            "Height",
            size.y,
            0.25,
            cx.listener(move |this, _, _, cx| {
                let mut next = s_h_dec.clone();
                let cur = next.custom_size.unwrap_or(Vec2::ONE);
                next.custom_size = Some(Vec2::new(cur.x, (cur.y - 0.25).max(0.1)));
                this.run_cmd(
                    Box::new(SetSpriteCommand::new(entity, Some(s_h_dec.clone()), Some(next))),
                    cx,
                );
            }),
            cx.listener(move |this, _, _, cx| {
                let mut next = s_h_inc.clone();
                let cur = next.custom_size.unwrap_or(Vec2::ONE);
                next.custom_size = Some(Vec2::new(cur.x, cur.y + 0.25));
                this.run_cmd(
                    Box::new(SetSpriteCommand::new(entity, Some(s_h_inc.clone()), Some(next))),
                    cx,
                );
            }),
        ))
        .child(swatch_row)
        .into_any_element()
    }

    fn render_sort_order_card(
        &self,
        entity: Entity,
        sort: SortOrder2d,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("SortOrder2d");
        let card = section_card(
            "sort-toggle",
            "SortOrder2d",
            collapsed,
            Some(
                small_chip(
                    "sort-remove",
                    "Remove",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        this.run_cmd(
                            Box::new(SetSortOrder2dCommand::new(entity, Some(sort), None)),
                            cx,
                        );
                    }),
                )
                .into_any_element(),
            ),
            cx.listener(|this, _, _, cx| {
                this.toggle_component_collapsed("SortOrder2d", cx);
            }),
        );
        if collapsed {
            return card.into_any_element();
        }
        card.child(int_stepper_row(
            "sort-layer",
            "Layer",
            i64::from(sort.layer.0),
            cx.listener(move |this, _, _, cx| {
                let mut next = sort;
                next.layer = SortingLayer(sort.layer.0.saturating_sub(16));
                this.run_cmd(
                    Box::new(SetSortOrder2dCommand::new(entity, Some(sort), Some(next))),
                    cx,
                );
            }),
            cx.listener(move |this, _, _, cx| {
                let mut next = sort;
                next.layer = SortingLayer(sort.layer.0.saturating_add(16));
                this.run_cmd(
                    Box::new(SetSortOrder2dCommand::new(entity, Some(sort), Some(next))),
                    cx,
                );
            }),
        ))
        .child(int_stepper_row(
            "sort-order",
            "Order",
            i64::from(sort.order_in_layer),
            cx.listener(move |this, _, _, cx| {
                let mut next = sort;
                next.order_in_layer = sort.order_in_layer.saturating_sub(1);
                this.run_cmd(
                    Box::new(SetSortOrder2dCommand::new(entity, Some(sort), Some(next))),
                    cx,
                );
            }),
            cx.listener(move |this, _, _, cx| {
                let mut next = sort;
                next.order_in_layer = sort.order_in_layer.saturating_add(1);
                this.run_cmd(
                    Box::new(SetSortOrder2dCommand::new(entity, Some(sort), Some(next))),
                    cx,
                );
            }),
        ))
        .child(small_chip(
            "sort-ysort",
            if sort.y_sort { "Y-Sort: On" } else { "Y-Sort: Off" },
            sort.y_sort,
            cx.listener(move |this, _, _, cx| {
                let mut next = sort;
                next.y_sort = !next.y_sort;
                this.run_cmd(
                    Box::new(SetSortOrder2dCommand::new(entity, Some(sort), Some(next))),
                    cx,
                );
            }),
        ))
        .into_any_element()
    }

    fn render_light_2d_card(
        &self,
        entity: Entity,
        light: PointLight2d,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("PointLight2d");
        let card = section_card(
            "lgt-toggle",
            "PointLight2d",
            collapsed,
            Some(
                small_chip(
                    "lgt-remove",
                    "Remove",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        this.run_cmd(
                            Box::new(SetPointLight2dCommand::new(entity, Some(light), None)),
                            cx,
                        );
                    }),
                )
                .into_any_element(),
            ),
            cx.listener(|this, _, _, cx| {
                this.toggle_component_collapsed("PointLight2d", cx);
            }),
        );
        if collapsed {
            return card.into_any_element();
        }
        let is_spot = light.is_spot();
        let mut card = card
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(4.0))
                    .child(small_chip(
                        "lgt-enabled",
                        if light.enabled { "Enabled" } else { "Disabled" },
                        light.enabled,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = light;
                            next.enabled = !next.enabled;
                            this.run_cmd(
                                Box::new(SetPointLight2dCommand::new(
                                    entity,
                                    Some(light),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                    ))
                    .child(small_chip(
                        "lgt-shadows",
                        "Shadows",
                        light.casts_shadows,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = light;
                            next.casts_shadows = !next.casts_shadows;
                            this.run_cmd(
                                Box::new(SetPointLight2dCommand::new(
                                    entity,
                                    Some(light),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                    ))
                    .child(small_chip(
                        "lgt-spot-mode",
                        if is_spot { "Spot" } else { "Point" },
                        is_spot,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = light;
                            if is_spot {
                                next.inner_angle_rad = std::f32::consts::PI;
                                next.outer_angle_rad = std::f32::consts::PI;
                            } else {
                                next.inner_angle_rad = 15.0_f32.to_radians();
                                next.outer_angle_rad = 35.0_f32.to_radians();
                            }
                            this.run_cmd(
                                Box::new(SetPointLight2dCommand::new(
                                    entity,
                                    Some(light),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                    )),
            )
            .child(float_stepper_row(
                "lgt-intensity",
                "Intensity",
                light.intensity,
                0.25,
                cx.listener(move |this, _, _, cx| {
                    let mut next = light;
                    next.intensity = (next.intensity - 0.25).max(0.0);
                    this.run_cmd(
                        Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                        cx,
                    );
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = light;
                    next.intensity += 0.25;
                    this.run_cmd(
                        Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                        cx,
                    );
                }),
            ))
            .child(float_stepper_row(
                "lgt-radius",
                "Radius",
                light.radius,
                0.5,
                cx.listener(move |this, _, _, cx| {
                    let mut next = light;
                    next.radius = (next.radius - 0.5).max(0.25);
                    this.run_cmd(
                        Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                        cx,
                    );
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = light;
                    next.radius += 0.5;
                    this.run_cmd(
                        Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                        cx,
                    );
                }),
            ))
            .child(float_stepper_row(
                "lgt-falloff",
                "Falloff",
                light.falloff,
                0.25,
                cx.listener(move |this, _, _, cx| {
                    let mut next = light;
                    next.falloff = (next.falloff - 0.25).max(0.1);
                    this.run_cmd(
                        Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                        cx,
                    );
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = light;
                    next.falloff += 0.25;
                    this.run_cmd(
                        Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                        cx,
                    );
                }),
            ))
            .child(float_stepper_row(
                "lgt-softness",
                "Softness",
                light.shadow_softness,
                0.05,
                cx.listener(move |this, _, _, cx| {
                    let mut next = light;
                    next.shadow_softness = (next.shadow_softness - 0.05).max(0.0);
                    this.run_cmd(
                        Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                        cx,
                    );
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = light;
                    next.shadow_softness += 0.05;
                    this.run_cmd(
                        Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                        cx,
                    );
                }),
            ));

        if is_spot {
            let outer_deg = light.outer_angle_rad.to_degrees();
            let inner_deg = light.inner_angle_rad.to_degrees().min(outer_deg);
            card = card
                .child(float_stepper_row(
                    "lgt-inner-deg",
                    "Inner (°)",
                    inner_deg,
                    5.0,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = light;
                        let deg = (next.inner_angle_rad.to_degrees() - 5.0).max(0.0);
                        next.inner_angle_rad = deg.to_radians().min(next.outer_angle_rad);
                        this.run_cmd(
                            Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = light;
                        let max_deg = next.outer_angle_rad.to_degrees();
                        let deg = (next.inner_angle_rad.to_degrees() + 5.0).min(max_deg);
                        next.inner_angle_rad = deg.to_radians();
                        this.run_cmd(
                            Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                            cx,
                        );
                    }),
                ))
                .child(float_stepper_row(
                    "lgt-outer-deg",
                    "Outer (°)",
                    outer_deg,
                    5.0,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = light;
                        let deg = (next.outer_angle_rad.to_degrees() - 5.0).max(2.0);
                        next.outer_angle_rad = deg.to_radians();
                        next.inner_angle_rad = next.inner_angle_rad.min(next.outer_angle_rad);
                        this.run_cmd(
                            Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = light;
                        let deg = (next.outer_angle_rad.to_degrees() + 5.0).min(179.0);
                        next.outer_angle_rad = deg.to_radians();
                        this.run_cmd(
                            Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                            cx,
                        );
                    }),
                ));
        }

        card.into_any_element()
    }

    fn render_light_occluder_2d_card(
        &self,
        entity: Entity,
        occluder: LightOccluder2d,
        sprite_bounds: Option<(Vec2, Vec2)>,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("LightOccluder2d");
        let o_remove = occluder.clone();
        let o_toggle = occluder.clone();
        let o_rect = occluder.clone();
        let o_seg = occluder.clone();
        let o_clear = occluder.clone();
        let o_add = occluder.clone();

        let mut card = section_card(
            "occ-toggle",
            "LightOccluder2d",
            collapsed,
            Some(
                small_chip(
                    "occ-remove",
                    "Remove",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::new(entity, Some(o_remove.clone()), None)
                                    .with_label("Remove LightOccluder2d"),
                            ),
                            cx,
                        );
                    }),
                )
                .into_any_element(),
            ),
            cx.listener(|this, _, _, cx| {
                this.toggle_component_collapsed("LightOccluder2d", cx);
            }),
        );
        if collapsed {
            return card.into_any_element();
        }
        card = card.child(
            div()
                .flex()
                .flex_wrap()
                .gap(px(4.0))
                .child(small_chip(
                    "occ-enabled",
                    if occluder.enabled {
                        "Enabled"
                    } else {
                        "Disabled"
                    },
                    occluder.enabled,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = o_toggle.clone();
                        next.enabled = !next.enabled;
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::new(
                                    entity,
                                    Some(o_toggle.clone()),
                                    Some(next),
                                )
                                .with_label("Edit LightOccluder2d"),
                            ),
                            cx,
                        );
                    }),
                ))
                .child(small_chip(
                    "occ-preset-rect",
                    "Rect",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = match sprite_bounds {
                            Some((size, anchor)) => LightOccluder2d::rect_with_anchor(size, anchor),
                            None => LightOccluder2d::rect(Vec2::ONE),
                        };
                        next.enabled = o_rect.enabled;
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::new(
                                    entity,
                                    Some(o_rect.clone()),
                                    Some(next),
                                )
                                .with_label("Set LightOccluder2d Rect"),
                            ),
                            cx,
                        );
                    }),
                ))
                .child(small_chip(
                    "occ-preset-seg",
                    "Segment",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        let mut next =
                            LightOccluder2d::segment(Vec2::new(-0.5, 0.0), Vec2::new(0.5, 0.0));
                        next.enabled = o_seg.enabled;
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::new(entity, Some(o_seg.clone()), Some(next))
                                    .with_label("Set LightOccluder2d Segment"),
                            ),
                            cx,
                        );
                    }),
                ))
                .child(small_chip(
                    "occ-clear",
                    "Clear",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = o_clear.clone();
                        next.segments.clear();
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::new(
                                    entity,
                                    Some(o_clear.clone()),
                                    Some(next),
                                )
                                .with_label("Clear LightOccluder2d"),
                            ),
                            cx,
                        );
                    }),
                )),
        )
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x94a3b8))
                        .child(format!("Segments ({})", occluder.segments.len())),
                )
                .child(small_chip(
                    "occ-add-seg",
                    "+ Seg",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = o_add.clone();
                        next.segments.push([Vec2::new(-0.5, 0.0), Vec2::new(0.5, 0.0)]);
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::new(entity, Some(o_add.clone()), Some(next))
                                    .with_label("Add Occluder Segment"),
                            ),
                            cx,
                        );
                    }),
                )),
        );

        let max_shown = 8usize;
        for (idx, &[a, b]) in occluder.segments.iter().take(max_shown).enumerate() {
            let o_del = occluder.clone();
            let o_ax_dec = occluder.clone();
            let o_ax_inc = occluder.clone();
            let o_ay_dec = occluder.clone();
            let o_ay_inc = occluder.clone();
            let o_bx_dec = occluder.clone();
            let o_bx_inc = occluder.clone();
            let o_by_dec = occluder.clone();
            let o_by_inc = occluder.clone();

            card = card.child(
                div()
                    .p(px(4.0))
                    .rounded(px(3.0))
                    .bg(rgb(0x1b1f29))
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x94a3b8))
                                    .child(format!("#{idx}")),
                            )
                            .child(
                                div()
                                    .id(("occ-del-seg", idx))
                                    .px(px(5.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .bg(rgb(0x3f2529))
                                    .text_xs()
                                    .text_color(rgb(0xfecdd3))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        let mut next = o_del.clone();
                                        if idx < next.segments.len() {
                                            next.segments.remove(idx);
                                            this.run_cmd(
                                                Box::new(
                                                    SetComponentCommand::new(
                                                        entity,
                                                        Some(o_del.clone()),
                                                        Some(next),
                                                    )
                                                    .with_label("Remove Occluder Segment"),
                                                ),
                                                cx,
                                            );
                                        }
                                    }))
                                    .child("×"),
                            ),
                    )
                    .child(mini_float_row(
                        "occ-ax",
                        idx,
                        "A.x",
                        a.x,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = o_ax_dec.clone();
                            next.segments[idx][0].x -= 0.25;
                            this.run_cmd(
                                Box::new(SetComponentCommand::new(
                                    entity,
                                    Some(o_ax_dec.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = o_ax_inc.clone();
                            next.segments[idx][0].x += 0.25;
                            this.run_cmd(
                                Box::new(SetComponentCommand::new(
                                    entity,
                                    Some(o_ax_inc.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                    ))
                    .child(mini_float_row(
                        "occ-ay",
                        idx,
                        "A.y",
                        a.y,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = o_ay_dec.clone();
                            next.segments[idx][0].y -= 0.25;
                            this.run_cmd(
                                Box::new(SetComponentCommand::new(
                                    entity,
                                    Some(o_ay_dec.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = o_ay_inc.clone();
                            next.segments[idx][0].y += 0.25;
                            this.run_cmd(
                                Box::new(SetComponentCommand::new(
                                    entity,
                                    Some(o_ay_inc.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                    ))
                    .child(mini_float_row(
                        "occ-bx",
                        idx,
                        "B.x",
                        b.x,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = o_bx_dec.clone();
                            next.segments[idx][1].x -= 0.25;
                            this.run_cmd(
                                Box::new(SetComponentCommand::new(
                                    entity,
                                    Some(o_bx_dec.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = o_bx_inc.clone();
                            next.segments[idx][1].x += 0.25;
                            this.run_cmd(
                                Box::new(SetComponentCommand::new(
                                    entity,
                                    Some(o_bx_inc.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                    ))
                    .child(mini_float_row(
                        "occ-by",
                        idx,
                        "B.y",
                        b.y,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = o_by_dec.clone();
                            next.segments[idx][1].y -= 0.25;
                            this.run_cmd(
                                Box::new(SetComponentCommand::new(
                                    entity,
                                    Some(o_by_dec.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = o_by_inc.clone();
                            next.segments[idx][1].y += 0.25;
                            this.run_cmd(
                                Box::new(SetComponentCommand::new(
                                    entity,
                                    Some(o_by_inc.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                    )),
            );
        }

        if occluder.segments.len() > max_shown {
            card = card.child(
                div()
                    .text_xs()
                    .text_color(rgb(0x64748b))
                    .child(format!(
                        "...and {} more segments",
                        occluder.segments.len() - max_shown
                    )),
            );
        }

        card.into_any_element()
    }

    fn render_camera_2d_card(
        &self,
        entity: Entity,
        cam: Camera2d,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("Camera2d");
        let c_remove = cam.clone();
        let c_toggle = cam.clone();
        let card = section_card(
            "cam2d-toggle",
            "Camera2d",
            collapsed,
            Some(
                small_chip(
                    "cam2d-remove",
                    "Remove",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        this.run_cmd(
                            Box::new(SetCamera2dCommand::new(entity, Some(c_remove.clone()), None)),
                            cx,
                        );
                    }),
                )
                .into_any_element(),
            ),
            cx.listener(|this, _, _, cx| {
                this.toggle_component_collapsed("Camera2d", cx);
            }),
        );
        if collapsed {
            return card.into_any_element();
        }
        card.child(small_chip(
            "cam2d-active",
            if cam.active { "Active" } else { "Inactive" },
            cam.active,
            cx.listener(move |this, _, _, cx| {
                let mut next = c_toggle.clone();
                next.active = !next.active;
                this.run_cmd(
                    Box::new(SetCamera2dCommand::new(
                        entity,
                        Some(c_toggle.clone()),
                        Some(next),
                    )),
                    cx,
                );
            }),
        ))
        .child(
            div()
                .text_xs()
                .text_color(rgb(0x94a3b8))
                .child(format!("Scaling: {:?}", cam.scaling)),
        )
        .into_any_element()
    }

    fn render_generic_component_card(
        &self,
        entity: Entity,
        comp_idx: usize,
        type_name: String,
        root_val: SceneValue,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains(&type_name);
        let remove_name = type_name.clone();
        let remove_before = root_val.clone();
        let toggle_name = type_name.clone();

        let mut card = section_card(
            ("gen-toggle", comp_idx),
            &type_name,
            collapsed,
            Some(
                div()
                    .id(("gen-rem", comp_idx))
                    .px(px(6.0))
                    .py(px(2.0))
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .bg(rgb(0x2b303b))
                    .text_xs()
                    .text_color(rgb(0xcbd5e1))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.run_cmd(
                            Box::new(SetComponentValueCommand::new(
                                entity,
                                remove_name.clone(),
                                Some(remove_before.clone()),
                                None,
                            )),
                            cx,
                        );
                    }))
                    .child("Remove")
                    .into_any_element(),
            ),
            cx.listener(move |this, _, _, cx| {
                this.toggle_component_collapsed(&toggle_name, cx);
            }),
        );

        if collapsed {
            return card.into_any_element();
        }

        if let SceneValue::Map(map) = &root_val {
            for (field_idx, (key, val)) in map.iter().enumerate() {
                let id_hash = comp_idx * 1000 + field_idx;
                card = card.child(self.render_scene_value_field(
                    entity,
                    id_hash,
                    &type_name,
                    &root_val,
                    key,
                    val,
                    cx,
                ));
            }
        } else {
            card = card.child(
                div()
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child(format_scene_value_summary(&root_val)),
            );
        }

        card.into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    fn render_scene_value_field(
        &self,
        entity: Entity,
        id_hash: usize,
        type_name: &str,
        root_val: &SceneValue,
        key: &str,
        val: &SceneValue,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        match val {
            SceneValue::Bool(b) => {
                let b_val = *b;
                let tn = type_name.to_string();
                let before = root_val.clone();
                let k = key.to_string();
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child(key.to_string()),
                    )
                    .child(
                        div()
                            .id(("sv-bool", id_hash))
                            .px(px(6.0))
                            .py(px(1.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(if b_val { rgb(0x2563eb) } else { rgb(0x2b303b) })
                            .text_xs()
                            .text_color(rgb(0xf8fafc))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let mut after = before.clone();
                                if let Some(m) = after.as_map_mut() {
                                    m.insert(k.clone(), SceneValue::Bool(!b_val));
                                }
                                this.run_cmd(
                                    Box::new(SetComponentValueCommand::new(
                                        entity,
                                        tn.clone(),
                                        Some(before.clone()),
                                        Some(after),
                                    )),
                                    cx,
                                );
                            }))
                            .child(if b_val { "true" } else { "false" }),
                    )
                    .into_any_element()
            }
            SceneValue::F64(f) => {
                let f_val = *f;
                let tn1 = type_name.to_string();
                let tn2 = type_name.to_string();
                let before1 = root_val.clone();
                let before2 = root_val.clone();
                let k1 = key.to_string();
                let k2 = key.to_string();
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child(key.to_string()),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .id(("sv-f-dec", id_hash))
                                    .px(px(5.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .bg(rgb(0x2b303b))
                                    .text_xs()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        let mut after = before1.clone();
                                        if let Some(m) = after.as_map_mut() {
                                            m.insert(k1.clone(), SceneValue::F64(f_val - 0.1));
                                        }
                                        this.run_cmd(
                                            Box::new(SetComponentValueCommand::new(
                                                entity,
                                                tn1.clone(),
                                                Some(before1.clone()),
                                                Some(after),
                                            )),
                                            cx,
                                        );
                                    }))
                                    .child("-"),
                            )
                            .child(
                                div()
                                    .w(px(52.0))
                                    .text_xs()
                                    .text_color(rgb(0xe2e8f0))
                                    .child(format!("{f_val:.2}")),
                            )
                            .child(
                                div()
                                    .id(("sv-f-inc", id_hash))
                                    .px(px(5.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .bg(rgb(0x2b303b))
                                    .text_xs()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        let mut after = before2.clone();
                                        if let Some(m) = after.as_map_mut() {
                                            m.insert(k2.clone(), SceneValue::F64(f_val + 0.1));
                                        }
                                        this.run_cmd(
                                            Box::new(SetComponentValueCommand::new(
                                                entity,
                                                tn2.clone(),
                                                Some(before2.clone()),
                                                Some(after),
                                            )),
                                            cx,
                                        );
                                    }))
                                    .child("+"),
                            ),
                    )
                    .into_any_element()
            }
            SceneValue::I64(i) => {
                let i_val = *i;
                let tn1 = type_name.to_string();
                let tn2 = type_name.to_string();
                let before1 = root_val.clone();
                let before2 = root_val.clone();
                let k1 = key.to_string();
                let k2 = key.to_string();
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child(key.to_string()),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .id(("sv-i-dec", id_hash))
                                    .px(px(5.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .bg(rgb(0x2b303b))
                                    .text_xs()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        let mut after = before1.clone();
                                        if let Some(m) = after.as_map_mut() {
                                            m.insert(k1.clone(), SceneValue::I64(i_val - 1));
                                        }
                                        this.run_cmd(
                                            Box::new(SetComponentValueCommand::new(
                                                entity,
                                                tn1.clone(),
                                                Some(before1.clone()),
                                                Some(after),
                                            )),
                                            cx,
                                        );
                                    }))
                                    .child("-"),
                            )
                            .child(
                                div()
                                    .w(px(52.0))
                                    .text_xs()
                                    .text_color(rgb(0xe2e8f0))
                                    .child(format!("{i_val}")),
                            )
                            .child(
                                div()
                                    .id(("sv-i-inc", id_hash))
                                    .px(px(5.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .bg(rgb(0x2b303b))
                                    .text_xs()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        let mut after = before2.clone();
                                        if let Some(m) = after.as_map_mut() {
                                            m.insert(k2.clone(), SceneValue::I64(i_val + 1));
                                        }
                                        this.run_cmd(
                                            Box::new(SetComponentValueCommand::new(
                                                entity,
                                                tn2.clone(),
                                                Some(before2.clone()),
                                                Some(after),
                                            )),
                                            cx,
                                        );
                                    }))
                                    .child("+"),
                            ),
                    )
                    .into_any_element()
            }
            SceneValue::U64(u) => {
                let u_val = *u;
                let tn1 = type_name.to_string();
                let tn2 = type_name.to_string();
                let before1 = root_val.clone();
                let before2 = root_val.clone();
                let k1 = key.to_string();
                let k2 = key.to_string();
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child(key.to_string()),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .id(("sv-u-dec", id_hash))
                                    .px(px(5.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .bg(rgb(0x2b303b))
                                    .text_xs()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        let mut after = before1.clone();
                                        if let Some(m) = after.as_map_mut() {
                                            m.insert(
                                                k1.clone(),
                                                SceneValue::U64(u_val.saturating_sub(1)),
                                            );
                                        }
                                        this.run_cmd(
                                            Box::new(SetComponentValueCommand::new(
                                                entity,
                                                tn1.clone(),
                                                Some(before1.clone()),
                                                Some(after),
                                            )),
                                            cx,
                                        );
                                    }))
                                    .child("-"),
                            )
                            .child(
                                div()
                                    .w(px(52.0))
                                    .text_xs()
                                    .text_color(rgb(0xe2e8f0))
                                    .child(format!("{u_val}")),
                            )
                            .child(
                                div()
                                    .id(("sv-u-inc", id_hash))
                                    .px(px(5.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .bg(rgb(0x2b303b))
                                    .text_xs()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        let mut after = before2.clone();
                                        if let Some(m) = after.as_map_mut() {
                                            m.insert(
                                                k2.clone(),
                                                SceneValue::U64(u_val.saturating_add(1)),
                                            );
                                        }
                                        this.run_cmd(
                                            Box::new(SetComponentValueCommand::new(
                                                entity,
                                                tn2.clone(),
                                                Some(before2.clone()),
                                                Some(after),
                                            )),
                                            cx,
                                        );
                                    }))
                                    .child("+"),
                            ),
                    )
                    .into_any_element()
            }
            _ => div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(6.0))
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x94a3b8))
                        .child(key.to_string()),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0xcbd5e1))
                        .child(format_scene_value_summary(val)),
                )
                .into_any_element(),
        }
    }
}

impl Render for InspectorPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let inspected = self.host.borrow().inspect_selected();

        let mut panel = div()
            .w(px(280.0))
            .h_full()
            .p(px(8.0))
            .bg(rgb(0x1c1f26))
            .border_l_1()
            .border_color(rgb(0x2e3340))
            .flex()
            .flex_col()
            .gap(px(6.0))
            .child(
                div()
                    .text_sm()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(rgb(0xcbd5e1))
                    .child("Inspector"),
            );

        let mut body = div()
            .id("inspector-scroll")
            .flex_1()
            .min_h_0()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .pr(px(4.0))
            .overflow_y_scroll()
            .track_scroll(&self.scroll_handle);

        if let Some(info) = inspected {
            let entity = info.entity;

            // Entity header pinned above the scroll area
            panel = panel.child(
                div()
                    .flex_shrink_0()
                    .p(px(6.0))
                    .rounded(px(4.0))
                    .bg(rgb(0x232732))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xf8fafc))
                                    .child(info.name),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x64748b))
                                    .child(format!("Entity #{}", entity.index())),
                            ),
                    ),
            );

            if let Some(tf) = info.transform {
                body = body.child(self.render_transform_card(entity, tf, cx));
            }
            if let Some(sprite) = info.sprite.clone() {
                body = body.child(self.render_sprite_card(entity, sprite, cx));
            }
            if let Some(sort) = info.sort_order {
                body = body.child(self.render_sort_order_card(entity, sort, cx));
            }
            if let Some(light) = info.point_light_2d {
                body = body.child(self.render_light_2d_card(entity, light, cx));
            }
            if let Some(occluder) = info.light_occluder_2d.clone() {
                let sprite_bounds = info
                    .sprite
                    .as_ref()
                    .map(|s| (s.custom_size.unwrap_or(Vec2::ONE), s.anchor));
                body = body.child(self.render_light_occluder_2d_card(
                    entity,
                    occluder,
                    sprite_bounds,
                    cx,
                ));
            }
            if let Some(cam) = info.camera_2d.clone() {
                body = body.child(self.render_camera_2d_card(entity, cam, cx));
            }

            for (comp_idx, (type_name, val)) in info.generic_components.into_iter().enumerate() {
                body = body.child(self.render_generic_component_card(
                    entity, comp_idx, type_name, val, cx,
                ));
            }

            // Registry-driven Add Component bar
            let mut add_row = div().flex().flex_wrap().gap(px(4.0));
            for (idx, entry) in info.addable_components.into_iter().enumerate() {
                let type_name = entry.type_name;
                add_row = add_row.child(
                    div()
                        .id(("add-comp", idx))
                        .px(px(6.0))
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .bg(rgb(0x2b303b))
                        .text_xs()
                        .text_color(rgb(0xcbd5e1))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            if let Err(err) =
                                this.host.borrow_mut().add_component_to_selected(type_name)
                            {
                                log::error!("Failed to add component {type_name}: {err}");
                            }
                            cx.emit(EditorChanged);
                            cx.notify();
                        }))
                        .child(format!("+ {}", entry.display_name)),
                );
            }

            body = body.child(
                div()
                    .flex_shrink_0()
                    .pt(px(4.0))
                    .border_t_1()
                    .border_color(rgb(0x2e3340))
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child("Add Component"),
                    )
                    .child(add_row),
            );
        } else {
            body = body.child(
                div()
                    .pt(px(12.0))
                    .text_xs()
                    .text_color(rgb(0x64748b))
                    .child("Select an entity in the Hierarchy to inspect and edit its components."),
            );
        }

        panel.child(body)
    }
}

fn section_card(
    toggle_id: impl Into<ElementId>,
    title: &str,
    collapsed: bool,
    right_action: Option<AnyElement>,
    on_toggle: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> gpui::Div {
    let mut header = div().flex().items_center().justify_between().gap(px(4.0));
    if !collapsed {
        header = header
            .pb(px(4.0))
            .border_b_1()
            .border_color(rgb(0x2e3340));
    }
    header = header.child(
        div()
            .id(toggle_id.into())
            .flex_1()
            .flex()
            .items_center()
            .gap(px(4.0))
            .cursor_pointer()
            .on_click(on_toggle)
            .child(
                div()
                    .w(px(10.0))
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child(if collapsed { "▸" } else { "▾" }),
            )
            .child(
                div()
                    .text_xs()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(rgb(0xe2e8f0))
                    .child(title.to_string()),
            ),
    );
    if let Some(el) = right_action {
        header = header.child(el);
    }
    div()
        .flex_shrink_0()
        .p(px(6.0))
        .rounded(px(4.0))
        .bg(rgb(0x222631))
        .flex()
        .flex_col()
        .gap(px(4.0))
        .child(header)
}

fn small_chip(
    id: &'static str,
    label: &'static str,
    active: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .px(px(6.0))
        .py(px(2.0))
        .rounded(px(3.0))
        .cursor_pointer()
        .bg(if active { rgb(0x2563eb) } else { rgb(0x2b303b) })
        .text_xs()
        .text_color(if active { rgb(0xffffff) } else { rgb(0xcbd5e1) })
        .on_click(on_click)
        .child(label)
}

fn mini_float_row(
    id_prefix: &'static str,
    row_idx: usize,
    label: &'static str,
    value: f32,
    on_dec: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
    on_inc: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .justify_between()
        .child(div().text_xs().text_color(rgb(0x94a3b8)).child(label))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(4.0))
                .child(
                    div()
                        .id((id_prefix, row_idx * 2))
                        .px(px(5.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .bg(rgb(0x2b303b))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(on_dec)
                        .child("−"),
                )
                .child(
                    div()
                        .w(px(50.0))
                        .text_xs()
                        .text_color(rgb(0xf1f5f9))
                        .child(format!("{value:.2}")),
                )
                .child(
                    div()
                        .id((id_prefix, row_idx * 2 + 1))
                        .px(px(5.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .bg(rgb(0x2b303b))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(on_inc)
                        .child("+"),
                ),
        )
}

fn float_stepper_row(
    id_prefix: &'static str,
    label: &'static str,
    value: f32,
    _step: f32,
    on_dec: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
    on_inc: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .justify_between()
        .child(div().text_xs().text_color(rgb(0x94a3b8)).child(label))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(4.0))
                .child(
                    div()
                        .id((id_prefix, 0usize))
                        .px(px(6.0))
                        .py(px(1.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .bg(rgb(0x2b303b))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(on_dec)
                        .child("−"),
                )
                .child(
                    div()
                        .w(px(58.0))
                        .text_xs()
                        .text_color(rgb(0xf1f5f9))
                        .child(format!("{value:.2}")),
                )
                .child(
                    div()
                        .id((id_prefix, 1usize))
                        .px(px(6.0))
                        .py(px(1.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .bg(rgb(0x2b303b))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(on_inc)
                        .child("+"),
                ),
        )
}

fn int_stepper_row(
    id_prefix: &'static str,
    label: &'static str,
    value: i64,
    on_dec: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
    on_inc: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .justify_between()
        .child(div().text_xs().text_color(rgb(0x94a3b8)).child(label))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(4.0))
                .child(
                    div()
                        .id((id_prefix, 0usize))
                        .px(px(6.0))
                        .py(px(1.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .bg(rgb(0x2b303b))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(on_dec)
                        .child("−"),
                )
                .child(
                    div()
                        .w(px(58.0))
                        .text_xs()
                        .text_color(rgb(0xf1f5f9))
                        .child(format!("{value}")),
                )
                .child(
                    div()
                        .id((id_prefix, 1usize))
                        .px(px(6.0))
                        .py(px(1.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .bg(rgb(0x2b303b))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(on_inc)
                        .child("+"),
                ),
        )
}

fn format_scene_value_summary(val: &SceneValue) -> String {
    match val {
        SceneValue::Unit => "()".to_string(),
        SceneValue::Bool(b) => b.to_string(),
        SceneValue::I64(i) => i.to_string(),
        SceneValue::U64(u) => u.to_string(),
        SceneValue::F64(f) => format!("{f:.2}"),
        SceneValue::Char(c) => format!("'{c}'"),
        SceneValue::String(s) => s.clone(),
        SceneValue::Bytes(b) => format!("[{} bytes]", b.len()),
        SceneValue::Option(None) => "None".to_string(),
        SceneValue::Option(Some(inner)) => format!("Some({})", format_scene_value_summary(inner)),
        SceneValue::Seq(items) => format!("[{} items]", items.len()),
        SceneValue::Map(m) => format!("{{{} fields}}", m.len()),
        SceneValue::Enum { variant, value } => {
            if value.is_unit() {
                variant.clone()
            } else {
                format!("{variant}({})", format_scene_value_summary(value))
            }
        }
    }
}
