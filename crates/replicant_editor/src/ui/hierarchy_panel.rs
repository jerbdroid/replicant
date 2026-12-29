//! Scene Hierarchy GPUI panel: tree view over non-Transient ECS entities with
//! right-click context menu entity creation, selection, collapse/expand, drag-to-reparent,
//! unparent, and delete.

use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

use cerberus::ecs::Entity;
use gpui::{
    AppContext, ClickEvent, Context, EventEmitter, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, ParentElement, Pixels, Point, Render, ScrollHandle, StatefulInteractiveElement,
    Styled, Window, div, px, rgb,
};

use crate::host::{EngineHost, EntityKind};
use crate::ui::EditorChanged;

/// Request emitted by [`HierarchyPanel`] when the user right-clicks inside the panel.
#[derive(Debug, Clone)]
pub struct HierarchyContextMenuRequest {
    /// Window-space mouse position where the context menu should open.
    pub position: Point<Pixels>,
    /// Target parent entity when right-clicking an existing row, or `None` for root.
    pub parent: Option<Entity>,
    /// Display name of the right-clicked entity, if any.
    pub parent_name: Option<String>,
    /// Whether the right-clicked entity currently has a parent (enables Unparent).
    pub parent_has_parent: bool,
    /// Whether the right-clicked entity is the active Entity Focus Mode root.
    pub parent_is_focus_root: bool,
    /// Whether the right-clicked entity owns a `PrefabInstance`.
    pub parent_is_prefab_instance: bool,
}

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
        EntityKind::Camera2d | EntityKind::Camera3d => rgb(0x0f766e),
        EntityKind::Light2d | EntityKind::Light3d => rgb(0xb45309),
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
impl EventEmitter<HierarchyContextMenuRequest> for HierarchyPanel {}

impl HierarchyPanel {
    pub fn new(host: Rc<RefCell<EngineHost>>) -> Self {
        Self {
            host,
            collapsed: HashSet::new(),
            scroll_handle: ScrollHandle::new(),
        }
    }

    pub fn expand_entity(&mut self, entity: Entity, cx: &mut Context<Self>) {
        if self.collapsed.remove(&entity) {
            cx.notify();
        }
    }
}

impl Render for HierarchyPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (selected, focus_root, is_edit, rows) = {
            let host = self.host.borrow();
            (
                host.selected_entity(),
                host.focus_root(),
                host.editor_mode().is_edit(),
                host.hierarchy_snapshot(&self.collapsed),
            )
        };
        let selected_is_focus_root = selected.is_some() && selected == focus_root;
        let selected_can_unparent = selected.is_some_and(|sel| {
            !selected_is_focus_root
                && rows
                    .iter()
                    .find(|r| r.entity == sel)
                    .is_some_and(|r| r.parent.is_some() && r.parent != focus_root)
        });

        let mut action_bar = div().flex().items_center().gap(px(4.0));
        if is_edit && selected.is_some() && !selected_is_focus_root {
            action_bar = action_bar.child(
                div()
                    .id("hier-focus-btn")
                    .px(px(6.0))
                    .py(px(2.0))
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .bg(rgb(0x134e4a))
                    .text_color(rgb(0x99f6e4))
                    .text_xs()
                    .on_click(cx.listener(|this, _, _, cx| {
                        let _ = this.host.borrow_mut().focus_selected_entity();
                        cx.emit(EditorChanged);
                        cx.notify();
                    }))
                    .child("Focus"),
            );
        }
        if selected.is_some() && !selected_is_focus_root {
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
        if selected_can_unparent {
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
                    .child("Empty scene. Right-click to add an entity."),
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
                let row_name_ctx = entry.name.clone();
                let row_has_parent = entry.parent.is_some() && entry.parent != focus_root;
                let row_is_focus_root = entry.is_focus_root;
                let row_is_prefab = entry.is_prefab_instance;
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
                    } else if row_is_focus_root {
                        rgb(0x0f766e)
                    } else {
                        rgb(0x1c1f26)
                    })
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .bg(if is_selected {
                        rgb(0x2d4a7c)
                    } else if row_is_focus_root {
                        rgb(0x16292d)
                    } else {
                        rgb(0x1c1f26)
                    })
                    .hover(move |style| {
                        if is_selected {
                            style
                        } else {
                            style.bg(rgb(0x252b38))
                        }
                    })
                    .on_hover(cx.listener(move |this, hovered: &bool, _window, _cx| {
                        let mut host = this.host.borrow_mut();
                        if *hovered {
                            host.set_hierarchy_hover(Some(entity));
                        } else {
                            host.clear_hierarchy_hover_if_eq(entity);
                        }
                    }))
                    .on_click(cx.listener(move |this, event: &ClickEvent, _, cx| {
                        if is_edit && event.click_count() == 2 && !row_is_focus_root {
                            let _ = this.host.borrow_mut().enter_entity_focus(entity);
                        } else {
                            this.host.borrow_mut().select_entity(Some(entity));
                        }
                        cx.emit(EditorChanged);
                        cx.notify();
                    }))
                    .on_mouse_down(
                        MouseButton::Right,
                        cx.listener(move |this, event: &MouseDownEvent, _, cx| {
                            cx.stop_propagation();
                            this.host.borrow_mut().select_entity(Some(entity));
                            cx.emit(EditorChanged);
                            cx.emit(HierarchyContextMenuRequest {
                                position: event.position,
                                parent: Some(entity),
                                parent_name: Some(row_name_ctx.clone()),
                                parent_has_parent: row_has_parent,
                                parent_is_focus_root: row_is_focus_root,
                                parent_is_prefab_instance: row_is_prefab,
                            });
                            cx.notify();
                        }),
                    );

                if is_edit {
                    let host_for_can_drop = Rc::clone(&self.host);
                    let host_for_drag_over = Rc::clone(&self.host);
                    if !row_is_focus_root {
                        row = row.on_drag(
                            DraggedHierarchyEntity {
                                entity,
                                name: row_name,
                                kind: row_kind,
                            },
                            |payload, _pos, _window, cx| cx.new(|_| payload.clone()),
                        );
                    }
                    row = row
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

                if row_is_prefab {
                    row = row.child(
                        div()
                            .px(px(4.0))
                            .py(px(1.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x4c1d95))
                            .text_xs()
                            .text_color(rgb(0xe9d5ff))
                            .child("PFB"),
                    );
                }

                if row_is_focus_root {
                    row = row.child(
                        div()
                            .px(px(4.0))
                            .py(px(1.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x0f766e))
                            .text_xs()
                            .text_color(rgb(0xccfbf1))
                            .child("ROOT"),
                    );
                }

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
            .id("hierarchy-panel-root")
            .size_full()
            .p(px(8.0))
            .bg(rgb(0x1c1f26))
            .border_r_1()
            .border_color(rgb(0x2e3340))
            .flex()
            .flex_col()
            .gap(px(6.0))
            .on_hover(cx.listener(|this, hovered: &bool, _window, _cx| {
                if !*hovered {
                    this.host.borrow_mut().set_hierarchy_hover(None);
                }
            }))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(|_, event: &MouseDownEvent, _, cx| {
                    cx.stop_propagation();
                    cx.emit(HierarchyContextMenuRequest {
                        position: event.position,
                        parent: None,
                        parent_name: None,
                        parent_has_parent: false,
                        parent_is_focus_root: false,
                        parent_is_prefab_instance: false,
                    });
                }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .pb(px(4.0))
                    .border_b_1()
                    .border_color(rgb(0x2e3340))
                    .child(
                        div()
                            .text_sm()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(0xcbd5e1))
                            .child("Hierarchy"),
                    )
                    .child(action_bar),
            )
            .child(list)
    }
}
