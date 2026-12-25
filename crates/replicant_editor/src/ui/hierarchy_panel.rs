//! Scene Hierarchy GPUI panel: tree view over non-Transient ECS entities with
//! entity creation presets, selection, collapse/expand, unparent, and delete.

use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

use cerberus::ecs::Entity;
use gpui::{
    AppContext, Context, EventEmitter, InteractiveElement, IntoElement, ParentElement, Render,
    ScrollHandle, StatefulInteractiveElement, Styled, Window, div, px, rgb,
};

use crate::commands::EntityPreset;
use crate::host::{EngineHost, EntityKind};
use crate::ui::EditorChanged;

/// Drag payload carried when dragging an entity row inside the Hierarchy panel.
#[derive(Clone)]
struct DraggedHierarchyEntity {
    entity: Entity,
    name: String,
    kind: EntityKind,
}

impl Render for DraggedHierarchyEntity {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .px(px(8.0))
            .py(px(4.0))
            .rounded(px(4.0))
            .bg(rgb(0x2d4a7c))
            .border_1()
            .border_color(rgb(0x60a5fa))
            .flex()
            .items_center()
            .gap(px(6.0))
            .child(
                div()
                    .px(px(4.0))
                    .py(px(1.0))
                    .rounded(px(3.0))
                    .bg(badge_bg_for_kind(self.kind))
                    .text_xs()
                    .text_color(rgb(0xf8fafc))
                    .child(self.kind.badge()),
            )
            .child(
                div()
                    .text_sm()
                    .text_color(rgb(0xffffff))
                    .child(self.name.clone()),
            )
    }
}

fn entity_element_id(entity: Entity) -> u64 {
    ((entity.generation() as u64) << 32) | (entity.index() as u64)
}

fn badge_bg_for_kind(kind: EntityKind) -> gpui::Rgba {
    match kind {
        EntityKind::Sprite => rgb(0x1d4ed8),
        EntityKind::Camera2d => rgb(0x0f766e),
        EntityKind::Light2d => rgb(0xb45309),
        EntityKind::Node => rgb(0x475569),
    }
}

/// GPUI view displaying the live ECS scene hierarchy.
pub struct HierarchyPanel {
    host: Rc<RefCell<EngineHost>>,
    collapsed: HashSet<Entity>,
    scroll_handle: ScrollHandle,
}

impl EventEmitter<EditorChanged> for HierarchyPanel {}

impl HierarchyPanel {
    pub fn new(host: Rc<RefCell<EngineHost>>) -> Self {
        Self {
            host,
            collapsed: HashSet::new(),
            scroll_handle: ScrollHandle::new(),
        }
    }

    fn spawn_preset(&mut self, preset: EntityPreset, as_child: bool, cx: &mut Context<Self>) {
        let parent = if as_child {
            self.host.borrow().selected_entity()
        } else {
            None
        };
        if let Err(err) = self.host.borrow_mut().spawn_preset(preset, parent) {
            log::error!("Failed to spawn preset {preset:?}: {err}");
        }
        cx.emit(EditorChanged);
        cx.notify();
    }
}

impl Render for HierarchyPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (selected, is_edit, rows) = {
            let host = self.host.borrow();
            (
                host.selected_entity(),
                host.editor_mode().is_edit(),
                host.hierarchy_snapshot(&self.collapsed),
            )
        };
        let selected_has_parent = selected.is_some_and(|sel| {
            rows.iter()
                .find(|r| r.entity == sel)
                .is_some_and(|r| r.parent.is_some())
        });

        let add_bar = div()
            .flex()
            .flex_wrap()
            .gap(px(4.0))
            .pb(px(6.0))
            .border_b_1()
            .border_color(rgb(0x2e3340))
            .child(preset_btn("add-empty", "+Ent", cx.listener(|this, _, _, cx| {
                this.spawn_preset(EntityPreset::Empty, false, cx);
            })))
            .child(preset_btn("add-sprite", "+Spr", cx.listener(|this, _, _, cx| {
                this.spawn_preset(EntityPreset::Sprite2d, false, cx);
            })))
            .child(preset_btn("add-circle", "+Circ", cx.listener(|this, _, _, cx| {
                this.spawn_preset(EntityPreset::Circle2d, false, cx);
            })))
            .child(preset_btn("add-triangle", "+Tri", cx.listener(|this, _, _, cx| {
                this.spawn_preset(EntityPreset::Triangle2d, false, cx);
            })))
            .child(preset_btn("add-hexagon", "+Hex", cx.listener(|this, _, _, cx| {
                this.spawn_preset(EntityPreset::Hexagon2d, false, cx);
            })))
            .child(preset_btn("add-light", "+Lgt", cx.listener(|this, _, _, cx| {
                this.spawn_preset(EntityPreset::PointLight2d, false, cx);
            })))
            .child(preset_btn("add-spot-light", "+Spot", cx.listener(|this, _, _, cx| {
                this.spawn_preset(EntityPreset::SpotLight2d, false, cx);
            })))
            .child(preset_btn("add-cam", "+Cam", cx.listener(|this, _, _, cx| {
                this.spawn_preset(EntityPreset::Camera2d, false, cx);
            })))
            .child(preset_btn("add-child", "+Child", cx.listener(|this, _, _, cx| {
                this.spawn_preset(EntityPreset::Sprite2d, true, cx);
            })));

        let mut action_bar = div().flex().items_center().gap(px(4.0));
        if selected.is_some() {
            action_bar = action_bar.child(
                div()
                    .id("hier-delete-btn")
                    .px(px(6.0))
                    .py(px(2.0))
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .bg(rgb(0x5c242b))
                    .text_color(rgb(0xfecdd3))
                    .text_xs()
                    .on_click(cx.listener(|this, _, _, cx| {
                        let _ = this.host.borrow_mut().delete_selected();
                        cx.emit(EditorChanged);
                        cx.notify();
                    }))
                    .child("Del"),
            );
        }
        if selected_has_parent {
            action_bar = action_bar.child(
                div()
                    .id("hier-unparent-btn")
                    .px(px(6.0))
                    .py(px(2.0))
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .bg(rgb(0x2b303b))
                    .text_color(rgb(0xcbd5e1))
                    .text_xs()
                    .on_click(cx.listener(|this, _, _, cx| {
                        let _ = this.host.borrow_mut().unparent_selected();
                        cx.emit(EditorChanged);
                        cx.notify();
                    }))
                    .child("Unparent"),
            );
        }

        let mut list = div()
            .id("hierarchy-scroll")
            .flex_1()
            .min_h_0()
            .flex()
            .flex_col()
            .gap(px(2.0))
            .pr(px(2.0))
            .overflow_y_scroll()
            .track_scroll(&self.scroll_handle);

        if rows.is_empty() {
            list = list.child(
                div()
                    .pt(px(8.0))
                    .text_xs()
                    .text_color(rgb(0x64748b))
                    .child("Empty scene. Click +Spr or +Ent above."),
            );
        } else {
            for entry in rows {
                let entity = entry.entity;
                let row_key = entity_element_id(entity);
                let is_selected = selected == Some(entity);
                let is_collapsed = self.collapsed.contains(&entity);
                let indent = (entry.depth as f32) * 14.0;
                let badge_bg = badge_bg_for_kind(entry.kind);
                let row_name = entry.name.clone();
                let row_kind = entry.kind;

                let mut row = div()
                    .id(("hier-row", row_key))
                    .flex_shrink_0()
                    .w_full()
                    .pl(px(4.0 + indent))
                    .pr(px(6.0))
                    .py(px(3.0))
                    .rounded(px(4.0))
                    .border_1()
                    .border_color(if is_selected {
                        rgb(0x3b82f6)
                    } else {
                        rgb(0x1c1f26)
                    })
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .bg(if is_selected {
                        rgb(0x2d4a7c)
                    } else {
                        rgb(0x1c1f26)
                    })
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.host.borrow_mut().select_entity(Some(entity));
                        cx.emit(EditorChanged);
                        cx.notify();
                    }));

                if is_edit {
                    let host_for_can_drop = Rc::clone(&self.host);
                    let host_for_drag_over = Rc::clone(&self.host);
                    row = row
                        .on_drag(
                            DraggedHierarchyEntity {
                                entity,
                                name: row_name,
                                kind: row_kind,
                            },
                            |payload, _pos, _window, cx| cx.new(|_| payload.clone()),
                        )
                        .can_drop(move |any, _window, _cx| {
                            any.downcast_ref::<DraggedHierarchyEntity>()
                                .is_some_and(|payload| {
                                    host_for_can_drop
                                        .borrow()
                                        .can_reparent(payload.entity, Some(entity))
                                })
                        })
                        .drag_over::<DraggedHierarchyEntity>(move |style, payload, _window, _cx| {
                            if host_for_drag_over
                                .borrow()
                                .can_reparent(payload.entity, Some(entity))
                            {
                                style
                                    .bg(rgb(0x1f355c))
                                    .border_color(rgb(0x60a5fa))
                            } else {
                                style
                            }
                        })
                        .on_drop(cx.listener(
                            move |this, payload: &DraggedHierarchyEntity, _window, cx| {
                                match this
                                    .host
                                    .borrow_mut()
                                    .reparent_entity(payload.entity, Some(entity))
                                {
                                    Ok(()) => {
                                        this.collapsed.remove(&entity);
                                        cx.emit(EditorChanged);
                                        cx.notify();
                                    }
                                    Err(err) => {
                                        log::error!("Failed to reparent entity: {err}");
                                    }
                                }
                            },
                        ));
                }

                if entry.has_children {
                    row = row.child(
                        div()
                            .id(("hier-toggle", row_key))
                            .w(px(14.0))
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                if !this.collapsed.remove(&entity) {
                                    this.collapsed.insert(entity);
                                }
                                cx.notify();
                            }))
                            .child(if is_collapsed { "▸" } else { "▾" }),
                    );
                } else {
                    row = row.child(div().w(px(14.0)));
                }

                row = row
                    .child(
                        div()
                            .px(px(4.0))
                            .py(px(1.0))
                            .rounded(px(3.0))
                            .bg(badge_bg)
                            .text_xs()
                            .text_color(rgb(0xf8fafc))
                            .child(entry.kind.badge()),
                    )
                    .child(
                        div()
                            .flex_1()
                            .text_sm()
                            .text_color(if is_selected {
                                rgb(0xffffff)
                            } else {
                                rgb(0xd8dee9)
                            })
                            .child(entry.name),
                    );

                list = list.child(row);
            }

            if is_edit {
                let host_for_root_can_drop = Rc::clone(&self.host);
                let host_for_root_drag_over = Rc::clone(&self.host);
                list = list.child(
                    div()
                        .id("hier-root-drop-zone")
                        .flex_1()
                        .min_h(px(24.0))
                        .w_full()
                        .mt(px(4.0))
                        .rounded(px(4.0))
                        .border_t_1()
                        .border_color(rgb(0x1c1f26))
                        .can_drop(move |any, _window, _cx| {
                            any.downcast_ref::<DraggedHierarchyEntity>()
                                .is_some_and(|payload| {
                                    host_for_root_can_drop
                                        .borrow()
                                        .can_reparent(payload.entity, None)
                                })
                        })
                        .drag_over::<DraggedHierarchyEntity>(move |style, payload, _window, _cx| {
                            if host_for_root_drag_over
                                .borrow()
                                .can_reparent(payload.entity, None)
                            {
                                style
                                    .border_color(rgb(0x60a5fa))
                                    .bg(rgb(0x1a263d))
                            } else {
                                style
                            }
                        })
                        .on_drop(cx.listener(
                            |this, payload: &DraggedHierarchyEntity, _window, cx| {
                                match this.host.borrow_mut().reparent_entity(payload.entity, None) {
                                    Ok(()) => {
                                        cx.emit(EditorChanged);
                                        cx.notify();
                                    }
                                    Err(err) => {
                                        log::error!("Failed to unparent entity: {err}");
                                    }
                                }
                            },
                        )),
                );
            }
        }

        div()
            .size_full()
            .p(px(8.0))
            .bg(rgb(0x1c1f26))
            .border_r_1()
            .border_color(rgb(0x2e3340))
            .flex()
            .flex_col()
            .gap(px(6.0))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_sm()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(0xcbd5e1))
                            .child("Hierarchy"),
                    )
                    .child(action_bar),
            )
            .child(add_bar)
            .child(list)
    }
}

fn preset_btn(
    id: &'static str,
    label: &'static str,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .px(px(6.0))
        .py(px(2.0))
        .rounded(px(3.0))
        .cursor_pointer()
        .bg(rgb(0x2b303b))
        .text_color(rgb(0xd8dee9))
        .text_xs()
        .on_click(on_click)
        .child(label)
}
