//! Inspector GPUI panel with dedicated 2D component editors (`Transform`, `Sprite`,
//! `SortOrder2d`, `PointLight2d`, `Camera2d`) and a generic `SceneValue` fallback
//! for any other component registered in `SceneTypeRegistry`.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;
use std::time::{Duration, Instant};

use cerberus::ecs::Entity;
use glam::{Quat, Vec2, Vec3};
use gpui::prelude::FluentBuilder;
use gpui::{
    AnyElement, Bounds, Context, ElementId, EventEmitter, FocusHandle, InteractiveElement,
    IntoElement, KeyDownEvent, MouseButton, MouseMoveEvent, MouseUpEvent, ParentElement, Pixels,
    Render, ScrollHandle, StatefulInteractiveElement, Styled, Window, canvas, div, fill, point, px,
    rgb, size,
};
use replicant::audio_core::{
    AttenuationModel, AudioBusId, BeyondMaxDistancePolicy, DirectionalCone, LoopRegion,
    Spatial2dSettings, Spatial3dSettings, SpatialMode, UnderrunPolicy,
};
use replicant::collision_core::{
    ColliderMobility, ColliderRole, OneWayPolicy2d, OneWayPolicy3d, Pose2d, Shape2d, Shape3d,
    ShapeSource2d, ShapeSource3d,
};
use replicant::scene::{SvgAspectMode, SvgBoundsMode};
use replicant::script_sdk::{PropertyKind, PropertySchema, ScriptTypeKind, ScriptValue};
use replicant::{
    ANALYTICAL_MAX_OCCLUDERS_2D, AmbientLight2d, AudioListener, AudioSource, AudioTimeDomain,
    Camera2d, Collider2d, Collider3d, Color, LayerMask,
    LightOccluder2d, LightingDebugView2d, LightingMode2d, Name, PointLight2d,
    RayTracedLighting2dSettings, RayTracedQualityPreset2d, ScalingMode2d, SceneValue, ScriptData,
    ShadowCullMode2d, SortOrder2d, SortingLayer, Sprite, SpriteColliderFit, SpriteShape,
    SpriteShapeKind, Svg2d, SvgAnimator, SvgNodeOverrides, SvgRigInstance, SvgSocketAttachment,
    Transform,
};
use replicant_svg_anim::{AttachmentVisibilityPolicy, SocketId, Transform2D};

use crate::commands::{
    EditorCommand, SetAmbientLight2dCommand, SetCamera2dCommand, SetComponentCommand,
    SetComponentValueCommand, SetNameCommand, SetPointLight2dCommand, SetSortOrder2dCommand,
    SetSpriteCommand, SetTransformCommand,
};
use crate::host::{
    EngineHost, InspectedSvgAnimator, InspectedSvgRig, SocketAttachmentSpawnKind, SvgRigCandidate,
};
use crate::ui::EditorChanged;
use crate::ui::cursor::{CursorBlink, render_text_with_block_cursor};
use crate::ui::color_util::{
    hsv_to_srgb, linear_rgb_to_srgb, parse_hex_to_srgb, srgb_f32_to_u8, srgb_f32_to_u32,
    srgb_to_hex, srgb_to_hsv, srgb_to_linear_rgb, srgb_u8_to_f32,
};
use crate::viewport::ViewportMode;

type CommitFn = Rc<dyn Fn(&mut InspectorPanel, &str, &mut Context<InspectorPanel>)>;

#[derive(Debug, Clone, PartialEq, Eq)]
enum FieldKey {
    Static(&'static str),
    OccluderSegment { idx: usize, component: &'static str },
    SceneField { type_name: String, key: String },
    ScriptBehaviorField { index: usize, key: String },
    ScriptComponentField { name: String, key: String },
}

#[derive(Debug, Clone)]
enum ScriptFieldTarget {
    Behavior(usize),
    Component(String),
}

impl ScriptFieldTarget {
    fn field_key(&self, key: &str) -> FieldKey {
        match self {
            Self::Behavior(index) => FieldKey::ScriptBehaviorField {
                index: *index,
                key: key.to_string(),
            },
            Self::Component(name) => FieldKey::ScriptComponentField {
                name: name.clone(),
                key: key.to_string(),
            },
        }
    }

    fn set_value(&self, data: &mut ScriptData, key: &str, new_val: ScriptValue) {
        let slot = match self {
            Self::Behavior(index) => data.behaviors.get_mut(*index).map(|b| &mut b.properties),
            Self::Component(name) => data.components.get_mut(name),
        };
        if let Some(target_val) = slot {
            match target_val {
                ScriptValue::Map(map) => {
                    map.insert(key.to_string(), new_val);
                }
                other => {
                    *other = new_val;
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EditMode {
    Float,
    Integer,
    HexColor,
    Text,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ColorTarget {
    PointLight2d,
    AmbientLight2d,
    Sprite,
    SpriteEmissive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColorSliderMode {
    Hsv,
    Rgb,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ColorChannel {
    Hue,
    Sat,
    Val,
    Red,
    Green,
    Blue,
    Alpha,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ColorSliderKey {
    target: ColorTarget,
    channel: ColorChannel,
}

#[derive(Debug, Clone, Copy)]
struct ActiveColorDrag {
    entity: Option<Entity>,
    target: ColorTarget,
    channel: ColorChannel,
    track_left: f32,
    track_width: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioDropdown {
    PathPicker,
    Bus,
    Spatial,
    Domain,
    Attenuation,
    BeyondMax,
    UnderrunPolicy,
}

#[derive(Clone)]
struct ActiveScalarDrag {
    entity: Entity,
    track_left: f32,
    track_width: f32,
    min: f32,
    max: f32,
    apply: Rc<dyn Fn(&mut InspectorPanel, f32, &mut Context<InspectorPanel>)>,
}

struct ActiveEdit {
    entity: Option<Entity>,
    field: FieldKey,
    buffer: String,
    cursor: usize,
    select_all: bool,
    mode: EditMode,
    commit: CommitFn,
}

impl ActiveEdit {
    fn is_for(&self, entity: Entity, field: &FieldKey) -> bool {
        self.entity == Some(entity) && &self.field == field
    }

    fn is_for_opt(&self, entity: Option<Entity>, field: &FieldKey) -> bool {
        self.entity == entity && &self.field == field
    }

    fn clear_selection_if_all(&mut self) {
        if self.select_all {
            self.buffer.clear();
            self.cursor = 0;
            self.select_all = false;
        }
    }

    fn insert_str(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        self.clear_selection_if_all();
        let idx = self.cursor.min(self.buffer.len());
        self.buffer.insert_str(idx, text);
        self.cursor = idx + text.len();
    }

    fn backspace(&mut self) {
        if self.select_all {
            self.clear_selection_if_all();
            return;
        }
        if self.cursor == 0 || self.buffer.is_empty() {
            return;
        }
        let prev = self.buffer[..self.cursor]
            .char_indices()
            .next_back()
            .map(|(i, _)| i)
            .unwrap_or(0);
        self.buffer.drain(prev..self.cursor);
        self.cursor = prev;
    }

    fn delete(&mut self) {
        if self.select_all {
            self.clear_selection_if_all();
            return;
        }
        if self.cursor >= self.buffer.len() {
            return;
        }
        let next = self.buffer[self.cursor..]
            .char_indices()
            .nth(1)
            .map(|(i, _)| self.cursor + i)
            .unwrap_or(self.buffer.len());
        self.buffer.drain(self.cursor..next);
    }

    fn move_left(&mut self) {
        if self.select_all {
            self.cursor = 0;
            self.select_all = false;
            return;
        }
        if self.cursor > 0 {
            self.cursor = self.buffer[..self.cursor]
                .char_indices()
                .next_back()
                .map(|(i, _)| i)
                .unwrap_or(0);
        }
    }

    fn move_right(&mut self) {
        if self.select_all {
            self.cursor = self.buffer.len();
            self.select_all = false;
            return;
        }
        if self.cursor < self.buffer.len() {
            self.cursor = self.buffer[self.cursor..]
                .char_indices()
                .nth(1)
                .map(|(i, _)| self.cursor + i)
                .unwrap_or(self.buffer.len());
        }
    }

    fn move_home(&mut self) {
        self.cursor = 0;
        self.select_all = false;
    }

    fn move_end(&mut self) {
        self.cursor = self.buffer.len();
        self.select_all = false;
    }

    fn select_all(&mut self) {
        self.select_all = true;
        self.cursor = self.buffer.len();
    }
}

const SVG_RIG_CANDIDATES_CACHE_TTL: Duration = Duration::from_secs(2);

struct SvgRigCandidatesCache {
    entity: Entity,
    entity_svg: Option<String>,
    project_epoch: u64,
    fetched_at: Instant,
    candidates: Vec<SvgRigCandidate>,
}

/// GPUI view inspecting and editing the currently selected entity.
pub struct InspectorPanel {
    host: Rc<RefCell<EngineHost>>,
    focus_handle: FocusHandle,
    transform_3d_override: Option<bool>,
    show_all_components: bool,
    collapsed_components: HashSet<String>,
    expanded_layer_masks: HashSet<&'static str>,
    scroll_handle: ScrollHandle,
    active_edit: Option<ActiveEdit>,
    cursor_blink: CursorBlink,
    expanded_color_pickers: HashSet<ColorTarget>,
    color_slider_modes: HashMap<ColorTarget, ColorSliderMode>,
    hsv_cache: HashMap<(Option<Entity>, ColorTarget), [f32; 3]>,
    color_slider_bounds: Rc<RefCell<HashMap<ColorSliderKey, Bounds<Pixels>>>>,
    active_color_drag: Option<ActiveColorDrag>,
    sprite_texture_picker_entity: Option<Entity>,
    svg_2d_picker_entity: Option<Entity>,
    svg_rig_picker_entity: Option<Entity>,
    svg_rig_candidates_cache: RefCell<Option<SvgRigCandidatesCache>>,
    svg_clip_picker_entity: Option<Entity>,
    svg_graph_picker_entity: Option<Entity>,
    svg_socket_picker_entity: Option<Entity>,
    open_audio_dropdown: Option<(Entity, AudioDropdown)>,
    scalar_slider_bounds: Rc<RefCell<HashMap<&'static str, Bounds<Pixels>>>>,
    active_scalar_drag: Option<ActiveScalarDrag>,
}

impl EventEmitter<EditorChanged> for InspectorPanel {}

impl InspectorPanel {
    pub fn new(host: Rc<RefCell<EngineHost>>, cx: &mut Context<Self>) -> Self {
        Self {
            host,
            focus_handle: cx.focus_handle(),
            transform_3d_override: None,
            show_all_components: false,
            collapsed_components: HashSet::new(),
            expanded_layer_masks: HashSet::new(),
            scroll_handle: ScrollHandle::new(),
            active_edit: None,
            cursor_blink: CursorBlink::new(),
            expanded_color_pickers: HashSet::new(),
            color_slider_modes: HashMap::new(),
            hsv_cache: HashMap::new(),
            color_slider_bounds: Rc::new(RefCell::new(HashMap::new())),
            active_color_drag: None,
            sprite_texture_picker_entity: None,
            svg_2d_picker_entity: None,
            svg_rig_picker_entity: None,
            svg_rig_candidates_cache: RefCell::new(None),
            svg_clip_picker_entity: None,
            svg_graph_picker_entity: None,
            svg_socket_picker_entity: None,
            open_audio_dropdown: None,
            scalar_slider_bounds: Rc::new(RefCell::new(HashMap::new())),
            active_scalar_drag: None,
        }
    }

    #[must_use]
    pub fn is_text_input_focused(&self, window: &Window) -> bool {
        self.active_edit.is_some() && self.focus_handle.is_focused(window)
    }

    fn toggle_component_collapsed(&mut self, key: &str, cx: &mut Context<Self>) {
        if !self.collapsed_components.remove(key) {
            self.collapsed_components.insert(key.to_string());
        }
        cx.notify();
    }

    fn run_cmd(&mut self, cmd: Box<dyn EditorCommand>, cx: &mut Context<Self>) {
        self.active_edit = None;
        self.cursor_blink.stop();
        if let Err(err) = self.host.borrow_mut().execute_command(cmd) {
            log::error!("Inspector command failed: {err}");
        }
        cx.emit(EditorChanged);
        cx.notify();
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_edit(
        &mut self,
        entity: Entity,
        field: FieldKey,
        initial_text: String,
        mode: EditMode,
        commit: CommitFn,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.begin_edit_opt(Some(entity), field, initial_text, mode, commit, window, cx);
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_edit_opt(
        &mut self,
        entity: Option<Entity>,
        field: FieldKey,
        initial_text: String,
        mode: EditMode,
        commit: CommitFn,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(existing) = &self.active_edit
            && existing.is_for_opt(entity, &field)
        {
            self.focus_handle.focus(window, cx);
            return;
        }
        self.commit_active_edit(cx);
        let len = initial_text.len();
        self.active_edit = Some(ActiveEdit {
            entity,
            field,
            buffer: initial_text,
            cursor: len,
            select_all: true,
            mode,
            commit,
        });
        self.focus_handle.focus(window, cx);
        self.cursor_blink.reset(cx, |this| &mut this.cursor_blink);
        cx.notify();
    }

    fn commit_active_edit(&mut self, cx: &mut Context<Self>) {
        if let Some(edit) = self.active_edit.take() {
            self.cursor_blink.stop();
            let trimmed = edit.buffer.trim();
            if !trimmed.is_empty() {
                (edit.commit)(self, trimmed, cx);
            }
            cx.notify();
        }
    }

    fn cancel_active_edit(&mut self, cx: &mut Context<Self>) {
        if self.active_edit.take().is_some() {
            self.cursor_blink.stop();
            cx.notify();
        }
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, _window: &mut Window, cx: &mut Context<Self>) {
        let Some(ref mut edit) = self.active_edit else {
            return;
        };
        let ks = &event.keystroke;
        let ctrl_or_cmd = ks.modifiers.control || ks.modifiers.platform;
        let mode = edit.mode;
        let mut cursor_changed = false;

        match ks.key.as_str() {
            "enter" => {
                self.commit_active_edit(cx);
            }
            "escape" => {
                self.cancel_active_edit(cx);
            }
            "backspace" => {
                edit.backspace();
                cursor_changed = true;
                cx.notify();
            }
            "delete" => {
                edit.delete();
                cursor_changed = true;
                cx.notify();
            }
            "left" => {
                edit.move_left();
                cursor_changed = true;
                cx.notify();
            }
            "right" => {
                edit.move_right();
                cursor_changed = true;
                cx.notify();
            }
            "home" => {
                edit.move_home();
                cursor_changed = true;
                cx.notify();
            }
            "end" => {
                edit.move_end();
                cursor_changed = true;
                cx.notify();
            }
            "a" if ctrl_or_cmd => {
                edit.select_all();
                cx.notify();
            }
            _ if !ctrl_or_cmd && !ks.modifiers.alt => {
                let raw = ks
                    .key_char
                    .as_deref()
                    .or_else(|| (ks.key.len() == 1).then_some(ks.key.as_str()));
                if let Some(text) = raw {
                    let filtered: String = text
                        .chars()
                        .filter(|c| is_allowed_edit_char(*c, mode))
                        .collect();
                    if !filtered.is_empty() {
                        if mode == EditMode::HexColor && !edit.select_all && edit.buffer.len() >= 7
                        {
                            // Cap hex input at `#RRGGBB` (7 chars).
                        } else {
                            edit.insert_str(&filtered);
                            cursor_changed = true;
                            cx.notify();
                        }
                    }
                }
            }
            _ => {}
        }

        if cursor_changed {
            self.cursor_blink.reset(cx, |this| &mut this.cursor_blink);
        }

        // Prevent workspace shortcuts (delete/backspace/q/w/e/r/f) while typing in a field.
        cx.stop_propagation();
    }

    fn render_entity_name_input(
        &self,
        entity: Entity,
        name: String,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let field = FieldKey::Static("entity-name");
        let is_editing = self
            .active_edit
            .as_ref()
            .is_some_and(|e| e.is_for(entity, &field));

        if is_editing {
            let edit = self.active_edit.as_ref().expect("checked above");
            let content = if edit.select_all {
                div()
                    .px(px(2.0))
                    .rounded(px(2.0))
                    .bg(rgb(0x2563eb))
                    .text_color(rgb(0xffffff))
                    .child(edit.buffer.clone())
                    .into_any_element()
            } else {
                let cursor = edit.cursor.min(edit.buffer.len());
                render_text_with_block_cursor(
                    &edit.buffer,
                    cursor,
                    self.cursor_blink.is_visible(),
                    rgb(0x60a5fa).into(),
                    rgb(0x0f172a).into(),
                )
                .into_any_element()
            };

            div()
                .id("inspector-entity-name")
                .w_full()
                .h(px(22.0))
                .px(px(4.0))
                .rounded(px(3.0))
                .bg(rgb(0x14161b))
                .border_1()
                .border_color(rgb(0x3b82f6))
                .overflow_hidden()
                .flex()
                .items_center()
                .text_sm()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(rgb(0xf8fafc))
                .cursor_text()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, window, cx| {
                        this.focus_handle.focus(window, cx);
                        if let Some(ref mut e) = this.active_edit
                            && e.select_all
                        {
                            e.select_all = false;
                            e.cursor = e.buffer.len();
                            this.cursor_blink.reset(cx, |this| &mut this.cursor_blink);
                            cx.notify();
                        }
                        cx.stop_propagation();
                    }),
                )
                .child(content)
                .into_any_element()
        } else {
            let edit_text = name.clone();
            let commit: CommitFn = Rc::new(move |this, text, cx| {
                let before = this.host.borrow().entity_name_component(entity);
                if before.as_ref().map(Name::as_str) == Some(text) {
                    return;
                }
                let after = Some(Name::new(text));
                this.run_cmd(
                    Box::new(
                        SetNameCommand::new(entity, before, after).with_label("Rename Entity"),
                    ),
                    cx,
                );
            });

            div()
                .id("inspector-entity-name")
                .w_full()
                .h(px(22.0))
                .px(px(4.0))
                .rounded(px(3.0))
                .border_1()
                .border_color(rgb(0x232732))
                .hover(|s| s.bg(rgb(0x181b22)).border_color(rgb(0x475569)))
                .overflow_hidden()
                .flex()
                .items_center()
                .text_sm()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(rgb(0xf8fafc))
                .cursor_text()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, window, cx| {
                        cx.stop_propagation();
                        this.begin_edit(
                            entity,
                            field.clone(),
                            edit_text.clone(),
                            EditMode::Text,
                            Rc::clone(&commit),
                            window,
                            cx,
                        );
                    }),
                )
                .child(name)
                .into_any_element()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_value_box(
        &self,
        id: impl Into<ElementId>,
        width: f32,
        entity: Entity,
        field: FieldKey,
        display_text: String,
        edit_text: String,
        is_integer: bool,
        commit: CommitFn,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let mode = if is_integer {
            EditMode::Integer
        } else {
            EditMode::Float
        };
        self.render_value_box_with_mode(
            id,
            width,
            entity,
            field,
            display_text,
            edit_text,
            mode,
            commit,
            cx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_value_box_with_mode(
        &self,
        id: impl Into<ElementId>,
        width: f32,
        entity: Entity,
        field: FieldKey,
        display_text: String,
        edit_text: String,
        mode: EditMode,
        commit: CommitFn,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        self.render_value_box_for(
            id,
            width,
            Some(entity),
            field,
            display_text,
            edit_text,
            mode,
            commit,
            cx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_value_box_for(
        &self,
        id: impl Into<ElementId>,
        width: f32,
        entity: Option<Entity>,
        field: FieldKey,
        display_text: String,
        edit_text: String,
        mode: EditMode,
        commit: CommitFn,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let is_editing = self
            .active_edit
            .as_ref()
            .is_some_and(|e| e.is_for_opt(entity, &field));

        if is_editing {
            let edit = self.active_edit.as_ref().expect("checked above");
            let content = if edit.select_all {
                div()
                    .px(px(2.0))
                    .rounded(px(2.0))
                    .bg(rgb(0x2563eb))
                    .text_color(rgb(0xffffff))
                    .child(edit.buffer.clone())
                    .into_any_element()
            } else {
                let cursor = edit.cursor.min(edit.buffer.len());
                render_text_with_block_cursor(
                    &edit.buffer,
                    cursor,
                    self.cursor_blink.is_visible(),
                    rgb(0x60a5fa).into(),
                    rgb(0x0f172a).into(),
                )
                .into_any_element()
            };

            div()
                .id(id.into())
                .w(px(width))
                .h(px(18.0))
                .px(px(4.0))
                .rounded(px(3.0))
                .bg(rgb(0x14161b))
                .border_1()
                .border_color(rgb(0x3b82f6))
                .overflow_hidden()
                .flex()
                .items_center()
                .text_xs()
                .text_color(rgb(0xf8fafc))
                .cursor_text()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, window, cx| {
                        this.focus_handle.focus(window, cx);
                        if let Some(ref mut e) = this.active_edit
                            && e.select_all
                        {
                            e.select_all = false;
                            e.cursor = e.buffer.len();
                            this.cursor_blink.reset(cx, |this| &mut this.cursor_blink);
                            cx.notify();
                        }
                        cx.stop_propagation();
                    }),
                )
                .child(content)
                .into_any_element()
        } else {
            div()
                .id(id.into())
                .w(px(width))
                .h(px(18.0))
                .px(px(4.0))
                .rounded(px(3.0))
                .bg(rgb(0x181b22))
                .border_1()
                .border_color(rgb(0x2e3340))
                .hover(|s| s.border_color(rgb(0x475569)))
                .overflow_hidden()
                .flex()
                .items_center()
                .text_xs()
                .text_color(rgb(0xf1f5f9))
                .cursor_text()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, window, cx| {
                        cx.stop_propagation();
                        this.begin_edit_opt(
                            entity,
                            field.clone(),
                            edit_text.clone(),
                            mode,
                            Rc::clone(&commit),
                            window,
                            cx,
                        );
                    }),
                )
                .child(display_text)
                .into_any_element()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn float_stepper_row(
        &self,
        id_prefix: &'static str,
        label: &'static str,
        entity: Entity,
        value: f32,
        on_dec: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
        on_inc: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
        on_commit: impl Fn(&mut InspectorPanel, f32, &mut Context<InspectorPanel>) + 'static,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let commit: CommitFn = Rc::new(move |this, text, cx| {
            if let Ok(parsed) = text.parse::<f32>()
                && parsed.is_finite()
            {
                on_commit(this, parsed, cx);
            }
        });
        let value_box = self.render_value_box(
            (id_prefix, 2usize),
            58.0,
            entity,
            FieldKey::Static(id_prefix),
            format!("{value:.2}"),
            format_float_edit(f64::from(value)),
            false,
            commit,
            cx,
        );
        stepper_row_shell(id_prefix, label, value_box, on_dec, on_inc)
    }

    #[allow(clippy::too_many_arguments)]
    fn int_stepper_row(
        &self,
        id_prefix: &'static str,
        label: &'static str,
        entity: Entity,
        value: i64,
        on_dec: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
        on_inc: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
        on_commit: impl Fn(&mut InspectorPanel, i64, &mut Context<InspectorPanel>) + 'static,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let commit: CommitFn = Rc::new(move |this, text, cx| {
            if let Ok(parsed) = text.parse::<i64>() {
                on_commit(this, parsed, cx);
            }
        });
        let value_box = self.render_value_box(
            (id_prefix, 2usize),
            58.0,
            entity,
            FieldKey::Static(id_prefix),
            format!("{value}"),
            format!("{value}"),
            true,
            commit,
            cx,
        );
        stepper_row_shell(id_prefix, label, value_box, on_dec, on_inc)
    }

    #[allow(clippy::too_many_arguments)]
    fn mini_float_row(
        &self,
        id_prefix: &'static str,
        row_idx: usize,
        label: &'static str,
        entity: Entity,
        component: &'static str,
        value: f32,
        on_dec: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
        on_inc: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
        on_commit: impl Fn(&mut InspectorPanel, f32, &mut Context<InspectorPanel>) + 'static,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let commit: CommitFn = Rc::new(move |this, text, cx| {
            if let Ok(parsed) = text.parse::<f32>()
                && parsed.is_finite()
            {
                on_commit(this, parsed, cx);
            }
        });
        let value_box = self.render_value_box(
            (id_prefix, row_idx * 3 + 2),
            50.0,
            entity,
            FieldKey::OccluderSegment {
                idx: row_idx,
                component,
            },
            format!("{value:.2}"),
            format_float_edit(f64::from(value)),
            false,
            commit,
            cx,
        );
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
                            .id((id_prefix, row_idx * 3))
                            .px(px(5.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x2b303b))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .on_click(on_dec)
                            .child("−"),
                    )
                    .child(value_box)
                    .child(
                        div()
                            .id((id_prefix, row_idx * 3 + 1))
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
            .into_any_element()
    }

    fn resolve_hsv(&self, entity: Option<Entity>, target: ColorTarget, srgb: [f32; 3]) -> [f32; 3] {
        if let Some(&cached) = self.hsv_cache.get(&(entity, target)) {
            let back = hsv_to_srgb(cached);
            let max_diff = (back[0] - srgb[0])
                .abs()
                .max((back[1] - srgb[1]).abs())
                .max((back[2] - srgb[2]).abs());
            if max_diff <= 0.008 {
                return cached;
            }
        }
        srgb_to_hsv(srgb)
    }

    fn current_color_for_target(
        &self,
        entity: Option<Entity>,
        target: ColorTarget,
    ) -> Option<([f32; 3], f32)> {
        if target == ColorTarget::AmbientLight2d {
            let ambient = self.host.borrow().ambient_light_2d();
            return Some((linear_rgb_to_srgb(ambient.color), 1.0));
        }
        let entity = entity?;
        let info = self.host.borrow().inspect_selected()?;
        if info.entity != entity {
            return None;
        }
        match target {
            ColorTarget::PointLight2d => {
                let light = info.point_light_2d?;
                Some((linear_rgb_to_srgb(light.color), 1.0))
            }
            ColorTarget::AmbientLight2d => unreachable!(),
            ColorTarget::Sprite => {
                let sprite = info.sprite?;
                let [r, g, b, a] = sprite.color.0;
                Some((srgb_u8_to_f32([r, g, b]), f32::from(a) / 255.0))
            }
            ColorTarget::SpriteEmissive => {
                let sprite = info.sprite?;
                Some((linear_rgb_to_srgb(sprite.emissive_color), 1.0))
            }
        }
    }

    fn apply_color_change(
        &mut self,
        entity: Option<Entity>,
        target: ColorTarget,
        srgb: [f32; 3],
        alpha: f32,
        cx: &mut Context<Self>,
    ) {
        if target == ColorTarget::AmbientLight2d {
            let (scene, before) = {
                let host = self.host.borrow();
                (host.viewed_scene_id(), host.ambient_light_2d())
            };
            let mut next = before;
            next.color = srgb_to_linear_rgb(srgb);
            if next != before {
                self.run_cmd(
                    Box::new(SetAmbientLight2dCommand::new(scene, before, next)),
                    cx,
                );
            }
            return;
        }
        let Some(entity) = entity else {
            return;
        };
        let inspected = self.host.borrow().inspect_selected();
        let Some(info) = inspected else {
            return;
        };
        if info.entity != entity {
            return;
        }
        match target {
            ColorTarget::PointLight2d => {
                let Some(light) = info.point_light_2d else {
                    return;
                };
                let mut next = light;
                next.color = srgb_to_linear_rgb(srgb);
                if next != light {
                    self.run_cmd(
                        Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                        cx,
                    );
                }
            }
            ColorTarget::AmbientLight2d => unreachable!(),
            ColorTarget::Sprite => {
                let Some(sprite) = info.sprite else {
                    return;
                };
                let [r, g, b] = srgb_f32_to_u8(srgb);
                let a = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
                let mut next = sprite.clone();
                next.color = Color::rgba(r, g, b, a);
                if next.color != sprite.color {
                    self.run_cmd(
                        Box::new(SetSpriteCommand::new(entity, Some(sprite), Some(next))),
                        cx,
                    );
                }
            }
            ColorTarget::SpriteEmissive => {
                let Some(sprite) = info.sprite else {
                    return;
                };
                let mut next = sprite.clone();
                next.emissive_color = srgb_to_linear_rgb(srgb);
                if next.emissive_color != sprite.emissive_color {
                    self.run_cmd(
                        Box::new(SetSpriteCommand::new(entity, Some(sprite), Some(next))),
                        cx,
                    );
                }
            }
        }
    }

    fn apply_color_channel_t(
        &mut self,
        entity: Option<Entity>,
        target: ColorTarget,
        channel: ColorChannel,
        t: f32,
        cx: &mut Context<Self>,
    ) {
        let Some((mut srgb, mut alpha)) = self.current_color_for_target(entity, target) else {
            return;
        };
        let t = t.clamp(0.0, 1.0);
        match channel {
            ColorChannel::Hue | ColorChannel::Sat | ColorChannel::Val => {
                let mut hsv = self.resolve_hsv(entity, target, srgb);
                match channel {
                    ColorChannel::Hue => hsv[0] = (t * 360.0).min(359.999),
                    ColorChannel::Sat => hsv[1] = t,
                    ColorChannel::Val => hsv[2] = t,
                    _ => {}
                }
                self.hsv_cache.insert((entity, target), hsv);
                srgb = hsv_to_srgb(hsv);
            }
            ColorChannel::Red => {
                srgb[0] = t;
                self.hsv_cache.insert((entity, target), srgb_to_hsv(srgb));
            }
            ColorChannel::Green => {
                srgb[1] = t;
                self.hsv_cache.insert((entity, target), srgb_to_hsv(srgb));
            }
            ColorChannel::Blue => {
                srgb[2] = t;
                self.hsv_cache.insert((entity, target), srgb_to_hsv(srgb));
            }
            ColorChannel::Alpha => {
                alpha = t;
            }
        }
        self.apply_color_change(entity, target, srgb, alpha, cx);
    }

    fn on_color_drag_move(
        &mut self,
        event: &MouseMoveEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(drag) = self.active_scalar_drag.clone() {
            if drag.track_width > 1.0 {
                let mouse_x: f32 = event.position.x.into();
                let t = ((mouse_x - drag.track_left) / drag.track_width).clamp(0.0, 1.0);
                let val = drag.min + t * (drag.max - drag.min);
                (drag.apply)(self, val, cx);
            }
            return;
        }
        let Some(drag) = self.active_color_drag else {
            return;
        };
        if drag.track_width <= 1.0 {
            return;
        }
        let mouse_x: f32 = event.position.x.into();
        let t = ((mouse_x - drag.track_left) / drag.track_width).clamp(0.0, 1.0);
        self.apply_color_channel_t(drag.entity, drag.target, drag.channel, t, cx);
    }

    fn on_color_drag_up(
        &mut self,
        _event: &MouseUpEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let mut changed = false;
        if self.active_scalar_drag.take().is_some() {
            changed = true;
        }
        if self.active_color_drag.take().is_some() {
            changed = true;
        }
        if changed {
            cx.notify();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_color_slider(
        &self,
        id_prefix: &'static str,
        entity: Option<Entity>,
        target: ColorTarget,
        channel: ColorChannel,
        label: &'static str,
        t: f32,
        readout: String,
        srgb: [f32; 3],
        hsv: [f32; 3],
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let key = ColorSliderKey { target, channel };
        let bounds_map = Rc::clone(&self.color_slider_bounds);
        let bounds_for_down = Rc::clone(&self.color_slider_bounds);
        let t_clamped = t.clamp(0.0, 1.0);

        let track_canvas = canvas(
            move |bounds, _window, _cx| {
                bounds_map.borrow_mut().insert(key, bounds);
            },
            move |bounds, _state, window, _cx| {
                const STEPS: usize = 24;
                let left: f32 = bounds.origin.x.into();
                let top: f32 = bounds.origin.y.into();
                let width: f32 = bounds.size.width.into();
                let height: f32 = bounds.size.height.into();
                if width <= 0.0 || height <= 0.0 {
                    return;
                }
                let step_w = width / STEPS as f32;
                for i in 0..STEPS {
                    let frac = (i as f32 + 0.5) / STEPS as f32;
                    let sample_srgb = match channel {
                        ColorChannel::Hue => hsv_to_srgb([frac * 360.0, 1.0, 1.0]),
                        ColorChannel::Sat => hsv_to_srgb([hsv[0], frac, hsv[2].max(0.15)]),
                        ColorChannel::Val => hsv_to_srgb([hsv[0], hsv[1], frac]),
                        ColorChannel::Red => [frac, srgb[1], srgb[2]],
                        ColorChannel::Green => [srgb[0], frac, srgb[2]],
                        ColorChannel::Blue => [srgb[0], srgb[1], frac],
                        ColorChannel::Alpha => {
                            let bg = 0.14;
                            [
                                bg + (srgb[0] - bg) * frac,
                                bg + (srgb[1] - bg) * frac,
                                bg + (srgb[2] - bg) * frac,
                            ]
                        }
                    };
                    let x0 = left + i as f32 * step_w;
                    let seg_w = if i + 1 == STEPS {
                        (left + width - x0).max(0.0)
                    } else {
                        step_w + 0.5
                    };
                    window.paint_quad(fill(
                        Bounds::new(point(px(x0), px(top)), size(px(seg_w), px(height))),
                        rgb(srgb_f32_to_u32(sample_srgb)),
                    ));
                }

                // Thumb indicator (dark outer + white inner bar).
                let thumb_x = left + t_clamped * width;
                window.paint_quad(fill(
                    Bounds::new(
                        point(px((thumb_x - 2.5).clamp(left, (left + width - 5.0).max(left))), px(top)),
                        size(px(5.0), px(height)),
                    ),
                    rgb(0x0f172a),
                ));
                window.paint_quad(fill(
                    Bounds::new(
                        point(px((thumb_x - 1.5).clamp(left, (left + width - 3.0).max(left))), px(top + 1.0)),
                        size(px(3.0), px((height - 2.0).max(1.0))),
                    ),
                    rgb(0xffffff),
                ));
            },
        )
        .size_full();

        div()
            .flex()
            .items_center()
            .gap(px(5.0))
            .child(
                div()
                    .w(px(14.0))
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child(label),
            )
            .child(
                div()
                    .id((id_prefix, channel as usize))
                    .flex_1()
                    .h(px(14.0))
                    .rounded(px(3.0))
                    .border_1()
                    .border_color(rgb(0x2e3340))
                    .overflow_hidden()
                    .cursor_ew_resize()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, event: &gpui::MouseDownEvent, _window, cx| {
                            cx.stop_propagation();
                            this.commit_active_edit(cx);
                            if let Some(bounds) = bounds_for_down.borrow().get(&key).copied() {
                                let track_left: f32 = bounds.origin.x.into();
                                let track_width: f32 = bounds.size.width.into();
                                if track_width > 1.0 {
                                    this.active_color_drag = Some(ActiveColorDrag {
                                        entity,
                                        target,
                                        channel,
                                        track_left,
                                        track_width,
                                    });
                                    let mouse_x: f32 = event.position.x.into();
                                    let click_t = ((mouse_x - track_left) / track_width).clamp(0.0, 1.0);
                                    this.apply_color_channel_t(entity, target, channel, click_t, cx);
                                }
                            }
                        }),
                    )
                    .child(track_canvas),
            )
            .child(
                div()
                    .w(px(34.0))
                    .text_right()
                    .text_xs()
                    .text_color(rgb(0xcbd5e1))
                    .child(readout),
            )
            .into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    fn render_color_editor(
        &self,
        id_prefix: &'static str,
        entity: Option<Entity>,
        target: ColorTarget,
        srgb: [f32; 3],
        alpha: Option<f32>,
        presets: &[(&'static str, [f32; 3])],
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let expanded = self.expanded_color_pickers.contains(&target);
        let slider_mode = self
            .color_slider_modes
            .get(&target)
            .copied()
            .unwrap_or(ColorSliderMode::Hsv);
        let hex_str = srgb_to_hex(srgb);
        let preview_u32 = srgb_f32_to_u32(srgb);
        let alpha_val = alpha.unwrap_or(1.0);

        let hex_commit: CommitFn = Rc::new(move |this, text, cx| {
            if let Some(parsed) = parse_hex_to_srgb(text) {
                this.hsv_cache.insert((entity, target), srgb_to_hsv(parsed));
                this.apply_color_change(entity, target, parsed, alpha_val, cx);
            }
        });
        let hex_box = self.render_value_box_for(
            (id_prefix, 100usize),
            66.0,
            entity,
            FieldKey::Static(id_prefix),
            hex_str.clone(),
            hex_str,
            EditMode::HexColor,
            hex_commit,
            cx,
        );

        let header_row = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(5.0))
            .pt(px(2.0))
            .child(
                div()
                    .w(px(58.0))
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child("Color"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .child(
                        div()
                            .id((id_prefix, 101usize))
                            .w(px(22.0))
                            .h(px(18.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(preview_u32))
                            .border_1()
                            .border_color(if expanded {
                                rgb(0x60a5fa)
                            } else {
                                rgb(0x475569)
                            })
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if !this.expanded_color_pickers.remove(&target) {
                                    this.expanded_color_pickers.insert(target);
                                }
                                cx.notify();
                            })),
                    )
                    .child(hex_box)
                    .child(
                        div()
                            .id((id_prefix, 102usize))
                            .px(px(5.0))
                            .h(px(18.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(if expanded { rgb(0x2563eb) } else { rgb(0x2b303b) })
                            .flex()
                            .items_center()
                            .text_xs()
                            .text_color(if expanded { rgb(0xffffff) } else { rgb(0xcbd5e1) })
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if !this.expanded_color_pickers.remove(&target) {
                                    this.expanded_color_pickers.insert(target);
                                }
                                cx.notify();
                            }))
                            .child(if expanded { "▴" } else { "▾" }),
                    ),
            );

        let mut preset_row = div()
            .flex()
            .items_center()
            .gap(px(5.0))
            .child(div().w(px(58.0)));
        for &(preset_id, preset_srgb) in presets {
            let is_match = (srgb[0] - preset_srgb[0]).abs() < 0.015
                && (srgb[1] - preset_srgb[1]).abs() < 0.015
                && (srgb[2] - preset_srgb[2]).abs() < 0.015;
            preset_row = preset_row.child(
                div()
                    .id(preset_id)
                    .w(px(16.0))
                    .h(px(16.0))
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .bg(rgb(srgb_f32_to_u32(preset_srgb)))
                    .border_1()
                    .border_color(if is_match {
                        rgb(0xffffff)
                    } else {
                        rgb(0x2e3340)
                    })
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.hsv_cache
                            .insert((entity, target), srgb_to_hsv(preset_srgb));
                        this.apply_color_change(entity, target, preset_srgb, alpha_val, cx);
                    })),
            );
        }

        let mut container = div()
            .flex()
            .flex_col()
            .gap(px(4.0))
            .child(header_row)
            .child(preset_row);

        if expanded {
            let hsv = self.resolve_hsv(entity, target, srgb);
            let mode_row = div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x64748b))
                        .child("Sliders"),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .child(small_chip(
                            (id_prefix, 103usize),
                            "HSV",
                            slider_mode == ColorSliderMode::Hsv,
                            cx.listener(move |this, _, _, cx| {
                                this.color_slider_modes.insert(target, ColorSliderMode::Hsv);
                                cx.notify();
                            }),
                        ))
                        .child(small_chip(
                            (id_prefix, 104usize),
                            "RGB",
                            slider_mode == ColorSliderMode::Rgb,
                            cx.listener(move |this, _, _, cx| {
                                this.color_slider_modes.insert(target, ColorSliderMode::Rgb);
                                cx.notify();
                            }),
                        )),
                );

            let mut drawer = div()
                .p(px(6.0))
                .rounded(px(4.0))
                .bg(rgb(0x1b1f29))
                .border_1()
                .border_color(rgb(0x2e3340))
                .flex()
                .flex_col()
                .gap(px(4.0))
                .child(mode_row);

            match slider_mode {
                ColorSliderMode::Hsv => {
                    drawer = drawer
                        .child(self.render_color_slider(
                            id_prefix,
                            entity,
                            target,
                            ColorChannel::Hue,
                            "H",
                            hsv[0] / 360.0,
                            format!("{}°", hsv[0].round() as u32),
                            srgb,
                            hsv,
                            cx,
                        ))
                        .child(self.render_color_slider(
                            id_prefix,
                            entity,
                            target,
                            ColorChannel::Sat,
                            "S",
                            hsv[1],
                            format!("{}%", (hsv[1] * 100.0).round() as u32),
                            srgb,
                            hsv,
                            cx,
                        ))
                        .child(self.render_color_slider(
                            id_prefix,
                            entity,
                            target,
                            ColorChannel::Val,
                            "V",
                            hsv[2],
                            format!("{}%", (hsv[2] * 100.0).round() as u32),
                            srgb,
                            hsv,
                            cx,
                        ));
                }
                ColorSliderMode::Rgb => {
                    let [r8, g8, b8] = srgb_f32_to_u8(srgb);
                    drawer = drawer
                        .child(self.render_color_slider(
                            id_prefix,
                            entity,
                            target,
                            ColorChannel::Red,
                            "R",
                            srgb[0],
                            format!("{r8}"),
                            srgb,
                            hsv,
                            cx,
                        ))
                        .child(self.render_color_slider(
                            id_prefix,
                            entity,
                            target,
                            ColorChannel::Green,
                            "G",
                            srgb[1],
                            format!("{g8}"),
                            srgb,
                            hsv,
                            cx,
                        ))
                        .child(self.render_color_slider(
                            id_prefix,
                            entity,
                            target,
                            ColorChannel::Blue,
                            "B",
                            srgb[2],
                            format!("{b8}"),
                            srgb,
                            hsv,
                            cx,
                        ));
                }
            }

            if let Some(a) = alpha {
                let a_readout = match slider_mode {
                    ColorSliderMode::Hsv => format!("{}%", (a * 100.0).round() as u32),
                    ColorSliderMode::Rgb => format!("{}", (a * 255.0).round() as u32),
                };
                drawer = drawer.child(self.render_color_slider(
                    id_prefix,
                    entity,
                    target,
                    ColorChannel::Alpha,
                    "A",
                    a,
                    a_readout,
                    srgb,
                    hsv,
                    cx,
                ));
            }

            container = container.child(drawer);
        }

        container.into_any_element()
    }

    fn render_transform_card(
        &self,
        entity: Entity,
        tf: Transform,
        viewport_mode: ViewportMode,
        is_focus_root: bool,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let (rot_x_rad, rot_y_rad, rot_z_rad) = tf.rotation.to_euler(glam::EulerRot::XYZ);
        let rot_x_deg = rot_x_rad.to_degrees();
        let rot_y_deg = rot_y_rad.to_degrees();
        let rot_z_deg = rot_z_rad.to_degrees();
        let collapsed = self.collapsed_components.contains("Transform");
        let show_3d = self
            .transform_3d_override
            .unwrap_or(viewport_mode == ViewportMode::Mode3D);

        if is_focus_root {
            let mut card = section_card(
                "tf-toggle",
                "Transform",
                collapsed,
                Some(
                    div()
                        .px(px(6.0))
                        .py(px(1.0))
                        .rounded(px(3.0))
                        .bg(rgb(0x134e4a))
                        .text_xs()
                        .text_color(rgb(0x99f6e4))
                        .child("Focus Origin")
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
                .child(
                    div()
                        .px(px(6.0))
                        .py(px(4.0))
                        .rounded(px(4.0))
                        .bg(rgb(0x16292d))
                        .border_1()
                        .border_color(rgb(0x0f766e))
                        .text_xs()
                        .text_color(rgb(0xccfbf1))
                        .child("Pinned at Focus Origin (0, 0, 0). Exit Focus Mode to edit outer placement."),
                )
                .child(
                    div()
                        .mt(px(4.0))
                        .text_xs()
                        .text_color(rgb(0x94a3b8))
                        .child(format!(
                            "Outer Pos: ({:.2}, {:.2}, {:.2})",
                            tf.translation.x, tf.translation.y, tf.translation.z
                        )),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x94a3b8))
                        .child(format!(
                            "Outer Rot: ({:.1}°, {:.1}°, {:.1}°)",
                            rot_x_deg, rot_y_deg, rot_z_deg
                        )),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x94a3b8))
                        .child(format!(
                            "Outer Scale: ({:.2}, {:.2}, {:.2})",
                            tf.scale.x, tf.scale.y, tf.scale.z
                        )),
                );
            return card.into_any_element();
        }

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
                        if show_3d { "2D+3D" } else { "2D" },
                        show_3d,
                        cx.listener(move |this, _, _, cx| {
                            this.transform_3d_override = Some(!show_3d);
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
            .child(self.float_stepper_row(
                "tf-pos-x",
                "Pos X",
                entity,
                tf.translation.x,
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
                move |this, val, cx| {
                    let mut next = tf;
                    next.translation.x = val;
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                },
                cx,
            ))
            .child(self.float_stepper_row(
                "tf-pos-y",
                "Pos Y",
                entity,
                tf.translation.y,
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
                move |this, val, cx| {
                    let mut next = tf;
                    next.translation.y = val;
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                },
                cx,
            ));

        if show_3d {
            card = card
                .child(self.float_stepper_row(
                    "tf-pos-z",
                    "Pos Z",
                    entity,
                    tf.translation.z,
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
                    move |this, val, cx| {
                        let mut next = tf;
                        next.translation.z = val;
                        this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                    },
                    cx,
                ))
                .child(self.float_stepper_row(
                    "tf-rot-x",
                    "Rot X°",
                    entity,
                    rot_x_deg,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = tf;
                        next.rotation = Quat::from_euler(
                            glam::EulerRot::XYZ,
                            (rot_x_deg - 15.0).to_radians(),
                            rot_y_rad,
                            rot_z_rad,
                        );
                        this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = tf;
                        next.rotation = Quat::from_euler(
                            glam::EulerRot::XYZ,
                            (rot_x_deg + 15.0).to_radians(),
                            rot_y_rad,
                            rot_z_rad,
                        );
                        this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                    }),
                    move |this, val, cx| {
                        let mut next = tf;
                        next.rotation = Quat::from_euler(
                            glam::EulerRot::XYZ,
                            val.to_radians(),
                            rot_y_rad,
                            rot_z_rad,
                        );
                        this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                    },
                    cx,
                ))
                .child(self.float_stepper_row(
                    "tf-rot-y",
                    "Rot Y°",
                    entity,
                    rot_y_deg,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = tf;
                        next.rotation = Quat::from_euler(
                            glam::EulerRot::XYZ,
                            rot_x_rad,
                            (rot_y_deg - 15.0).to_radians(),
                            rot_z_rad,
                        );
                        this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = tf;
                        next.rotation = Quat::from_euler(
                            glam::EulerRot::XYZ,
                            rot_x_rad,
                            (rot_y_deg + 15.0).to_radians(),
                            rot_z_rad,
                        );
                        this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                    }),
                    move |this, val, cx| {
                        let mut next = tf;
                        next.rotation = Quat::from_euler(
                            glam::EulerRot::XYZ,
                            rot_x_rad,
                            val.to_radians(),
                            rot_z_rad,
                        );
                        this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                    },
                    cx,
                ));
        }

        card = card
            .child(self.float_stepper_row(
                "tf-rot-z",
                "Rot Z°",
                entity,
                rot_z_deg,
                cx.listener(move |this, _, _, cx| {
                    let mut next = tf;
                    next.rotation = Quat::from_euler(
                        glam::EulerRot::XYZ,
                        rot_x_rad,
                        rot_y_rad,
                        (rot_z_deg - 15.0).to_radians(),
                    );
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = tf;
                    next.rotation = Quat::from_euler(
                        glam::EulerRot::XYZ,
                        rot_x_rad,
                        rot_y_rad,
                        (rot_z_deg + 15.0).to_radians(),
                    );
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                }),
                move |this, val, cx| {
                    let mut next = tf;
                    next.rotation = Quat::from_euler(
                        glam::EulerRot::XYZ,
                        rot_x_rad,
                        rot_y_rad,
                        val.to_radians(),
                    );
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                },
                cx,
            ))
            .child(self.float_stepper_row(
                "tf-scl-x",
                "Scale X",
                entity,
                tf.scale.x,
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
                move |this, val, cx| {
                    let mut next = tf;
                    next.scale.x = val.max(0.05);
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                },
                cx,
            ))
            .child(self.float_stepper_row(
                "tf-scl-y",
                "Scale Y",
                entity,
                tf.scale.y,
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
                move |this, val, cx| {
                    let mut next = tf;
                    next.scale.y = val.max(0.05);
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                },
                cx,
            ));

        if show_3d {
            card = card.child(self.float_stepper_row(
                "tf-scl-z",
                "Scale Z",
                entity,
                tf.scale.z,
                cx.listener(move |this, _, _, cx| {
                    let mut next = tf;
                    next.scale.z = (next.scale.z - 0.25).max(0.05);
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = tf;
                    next.scale.z += 0.25;
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                }),
                move |this, val, cx| {
                    let mut next = tf;
                    next.scale.z = val.max(0.05);
                    this.run_cmd(Box::new(SetTransformCommand::new(entity, tf, next)), cx);
                },
                cx,
            ));
        }

        card.into_any_element()
    }

    fn render_sprite_card(
        &self,
        entity: Entity,
        sprite: Sprite,
        sprite_texture_path: Option<String>,
        sprite_resolved_size: Option<Vec2>,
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

        let size = sprite_resolved_size.unwrap_or_else(|| sprite.custom_size.unwrap_or(Vec2::ONE));
        let s_vis = sprite.clone();
        let s_fx = sprite.clone();
        let s_fy = sprite.clone();
        let s_hard = sprite.clone();
        let s_w_dec = sprite.clone();
        let s_w_inc = sprite.clone();
        let s_w_set = sprite.clone();
        let s_h_dec = sprite.clone();
        let s_h_inc = sprite.clone();
        let s_h_set = sprite.clone();

        let texture_picker_open = self.sprite_texture_picker_entity == Some(entity);
        let is_svg = sprite.svg.is_some();
        let has_texture = sprite.texture.is_some() || is_svg;
        let texture_display = sprite_texture_path
            .clone()
            .unwrap_or_else(|| {
                if is_svg {
                    "<svg>".to_string()
                } else if has_texture {
                    "<texture>".to_string()
                } else {
                    "None (Solid Color)".to_string()
                }
            });

        let mut texture_header = div()
            .flex()
            .items_center()
            .gap(px(4.0))
            .child(
                div()
                    .w(px(48.0))
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child("Asset"),
            )
            .child(
                div()
                    .id("spr-tex-picker-toggle")
                    .flex_1()
                    .min_w(px(0.0))
                    .px(px(6.0))
                    .py(px(3.0))
                    .rounded(px(4.0))
                    .bg(if texture_picker_open {
                        rgb(0x1d4ed8)
                    } else {
                        rgb(0x1e293b)
                    })
                    .border_1()
                    .border_color(if texture_picker_open {
                        rgb(0x3b82f6)
                    } else {
                        rgb(0x334155)
                    })
                    .text_xs()
                    .text_color(if has_texture {
                        rgb(0xe2e8f0)
                    } else {
                        rgb(0x94a3b8)
                    })
                    .overflow_hidden()
                    .cursor_pointer()
                    .hover(|s| s.bg(rgb(0x334155)))
                    .child(texture_display)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if this.sprite_texture_picker_entity == Some(entity) {
                            this.sprite_texture_picker_entity = None;
                        } else {
                            this.sprite_texture_picker_entity = Some(entity);
                        }
                        cx.notify();
                    })),
            );

        if has_texture {
            texture_header = texture_header.child(small_chip(
                "spr-tex-clear",
                "Clear",
                false,
                cx.listener(move |this, _, _, cx| {
                    this.sprite_texture_picker_entity = None;
                    if let Err(err) = this.host.borrow_mut().set_sprite_texture(entity, None) {
                        log::error!("Failed to clear sprite texture: {err}");
                    }
                    cx.emit(EditorChanged);
                    cx.notify();
                }),
            ));
        }

        let mut texture_section = div()
            .flex()
            .flex_col()
            .gap(px(3.0))
            .pt(px(2.0))
            .child(texture_header);

        if texture_picker_open {
            let available_textures = self.host.borrow().list_sprite_assets();
            let mut list = div()
                .id("spr-tex-picker-list")
                .flex()
                .flex_col()
                .gap(px(2.0))
                .p(px(4.0))
                .rounded(px(4.0))
                .bg(rgb(0x0f172a))
                .border_1()
                .border_color(rgb(0x334155))
                .max_h(px(160.0))
                .overflow_y_scroll()
                .child(
                    div()
                        .id("spr-tex-opt-none")
                        .px(px(6.0))
                        .py(px(3.0))
                        .rounded(px(3.0))
                        .bg(if !has_texture {
                            rgb(0x1d4ed8)
                        } else {
                            rgb(0x0f172a)
                        })
                        .text_xs()
                        .text_color(if !has_texture {
                            rgb(0xf8fafc)
                        } else {
                            rgb(0x94a3b8)
                        })
                        .cursor_pointer()
                        .hover(|s| s.bg(rgb(0x1e293b)))
                        .child("None (Solid Color)")
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.sprite_texture_picker_entity = None;
                            if let Err(err) =
                                this.host.borrow_mut().set_sprite_texture(entity, None)
                            {
                                log::error!("Failed to clear sprite texture: {err}");
                            }
                            cx.emit(EditorChanged);
                            cx.notify();
                        })),
                );

            if available_textures.is_empty() {
                list = list.child(
                    div()
                        .px(px(6.0))
                        .py(px(3.0))
                        .text_xs()
                        .text_color(rgb(0x64748b))
                        .child("No texture assets found in assets/"),
                );
            } else {
                for (idx, rel_path) in available_textures.into_iter().enumerate() {
                    let is_selected = sprite_texture_path.as_deref() == Some(rel_path.as_str());
                    let chosen = rel_path.clone();
                    list = list.child(
                        div()
                            .id(("spr-tex-opt", idx))
                            .px(px(6.0))
                            .py(px(3.0))
                            .rounded(px(3.0))
                            .bg(if is_selected {
                                rgb(0x1d4ed8)
                            } else {
                                rgb(0x0f172a)
                            })
                            .text_xs()
                            .text_color(if is_selected {
                                rgb(0xf8fafc)
                            } else {
                                rgb(0xe2e8f0)
                            })
                            .cursor_pointer()
                            .hover(|s| s.bg(rgb(0x1e293b)))
                            .child(rel_path)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.sprite_texture_picker_entity = None;
                                if let Err(err) = this
                                    .host
                                    .borrow_mut()
                                    .set_sprite_texture(entity, Some(&chosen))
                                {
                                    log::error!("Failed to assign sprite texture '{chosen}': {err}");
                                }
                                cx.emit(EditorChanged);
                                cx.notify();
                            })),
                    );
                }
            }

            texture_section = texture_section.child(list);
        }

        if is_svg {
            use replicant::scene::{SvgAspectMode, SvgBoundsMode};

            let s_scale_dec = sprite.clone();
            let s_scale_inc = sprite.clone();
            let s_scale_set = sprite.clone();
            let s_aa_dec = sprite.clone();
            let s_aa_inc = sprite.clone();
            let s_aa_set = sprite.clone();
            let s_asp_pres = sprite.clone();
            let s_asp_str = sprite.clone();
            let s_bnd_vb = sprite.clone();
            let s_bnd_cnt = sprite.clone();

            let cur_scale = sprite.svg_units_per_svg_unit;
            let cur_aa = sprite.svg_aa_fringe_px;

            let svg_box = div()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .mt(px(3.0))
                .p(px(5.0))
                .rounded(px(4.0))
                .bg(rgb(0x132229))
                .border_1()
                .border_color(rgb(0x0f766e))
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x5eead4))
                        .child("SVG Vector Settings"),
                )
                .child(self.float_stepper_row(
                    "spr-svg-scale",
                    "Scale",
                    entity,
                    cur_scale,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_scale_dec.clone();
                        next.svg_units_per_svg_unit = (cur_scale * 0.5).max(1e-4);
                        next.custom_size = None;
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(
                                entity,
                                Some(s_scale_dec.clone()),
                                Some(next),
                            )),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_scale_inc.clone();
                        next.svg_units_per_svg_unit = (cur_scale * 2.0).min(10.0);
                        next.custom_size = None;
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(
                                entity,
                                Some(s_scale_inc.clone()),
                                Some(next),
                            )),
                            cx,
                        );
                    }),
                    move |this, val, cx| {
                        let mut next = s_scale_set.clone();
                        next.svg_units_per_svg_unit = val.max(1e-5);
                        next.custom_size = None;
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(
                                entity,
                                Some(s_scale_set.clone()),
                                Some(next),
                            )),
                            cx,
                        );
                    },
                    cx,
                ))
                .child(self.float_stepper_row(
                    "spr-svg-aa",
                    "AA px",
                    entity,
                    cur_aa,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_aa_dec.clone();
                        next.svg_aa_fringe_px = (cur_aa - 0.25).max(0.0);
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(
                                entity,
                                Some(s_aa_dec.clone()),
                                Some(next),
                            )),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_aa_inc.clone();
                        next.svg_aa_fringe_px = (cur_aa + 0.25).min(4.0);
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(
                                entity,
                                Some(s_aa_inc.clone()),
                                Some(next),
                            )),
                            cx,
                        );
                    }),
                    move |this, val, cx| {
                        let mut next = s_aa_set.clone();
                        next.svg_aa_fringe_px = val.clamp(0.0, 8.0);
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(
                                entity,
                                Some(s_aa_set.clone()),
                                Some(next),
                            )),
                            cx,
                        );
                    },
                    cx,
                ))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .child(
                            div()
                                .w(px(48.0))
                                .text_xs()
                                .text_color(rgb(0x94a3b8))
                                .child("Aspect"),
                        )
                        .child(small_chip(
                            "spr-svg-asp-pres",
                            "Preserve",
                            sprite.svg_aspect_mode == SvgAspectMode::Preserve,
                            cx.listener(move |this, _, _, cx| {
                                let mut next = s_asp_pres.clone();
                                next.svg_aspect_mode = SvgAspectMode::Preserve;
                                this.run_cmd(
                                    Box::new(SetSpriteCommand::new(
                                        entity,
                                        Some(s_asp_pres.clone()),
                                        Some(next),
                                    )),
                                    cx,
                                );
                            }),
                        ))
                        .child(small_chip(
                            "spr-svg-asp-str",
                            "Stretch",
                            sprite.svg_aspect_mode == SvgAspectMode::Stretch,
                            cx.listener(move |this, _, _, cx| {
                                let mut next = s_asp_str.clone();
                                next.svg_aspect_mode = SvgAspectMode::Stretch;
                                this.run_cmd(
                                    Box::new(SetSpriteCommand::new(
                                        entity,
                                        Some(s_asp_str.clone()),
                                        Some(next),
                                    )),
                                    cx,
                                );
                            }),
                        )),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .child(
                            div()
                                .w(px(48.0))
                                .text_xs()
                                .text_color(rgb(0x94a3b8))
                                .child("Bounds"),
                        )
                        .child(small_chip(
                            "spr-svg-bnd-vb",
                            "ViewBox",
                            sprite.svg_bounds_mode == SvgBoundsMode::ViewBox,
                            cx.listener(move |this, _, _, cx| {
                                let mut next = s_bnd_vb.clone();
                                next.svg_bounds_mode = SvgBoundsMode::ViewBox;
                                this.run_cmd(
                                    Box::new(SetSpriteCommand::new(
                                        entity,
                                        Some(s_bnd_vb.clone()),
                                        Some(next),
                                    )),
                                    cx,
                                );
                            }),
                        ))
                        .child(small_chip(
                            "spr-svg-bnd-cnt",
                            "Content",
                            sprite.svg_bounds_mode == SvgBoundsMode::Content,
                            cx.listener(move |this, _, _, cx| {
                                let mut next = s_bnd_cnt.clone();
                                next.svg_bounds_mode = SvgBoundsMode::Content;
                                this.run_cmd(
                                    Box::new(SetSpriteCommand::new(
                                        entity,
                                        Some(s_bnd_cnt.clone()),
                                        Some(next),
                                    )),
                                    cx,
                                );
                            }),
                        )),
                );

            texture_section = texture_section.child(svg_box);
        }

        let current_kind = sprite.shape.kind();
        let shape_presets: [(&'static str, &'static str, SpriteShapeKind, SpriteShape); 9] = [
            ("spr-sh-rect", "Rect", SpriteShapeKind::Rect, SpriteShape::Rect),
            ("spr-sh-circ", "Circle", SpriteShapeKind::Circle, SpriteShape::Circle),
            ("spr-sh-elli", "Ellipse", SpriteShapeKind::Ellipse, SpriteShape::Ellipse),
            (
                "spr-sh-rrect",
                "RoundRect",
                SpriteShapeKind::RoundedRect,
                SpriteShape::RoundedRect {
                    corner_radius: 0.2,
                },
            ),
            (
                "spr-sh-ring",
                "Ring",
                SpriteShapeKind::Ring,
                SpriteShape::Ring { thickness: 0.15 },
            ),
            (
                "spr-sh-caps",
                "Capsule",
                SpriteShapeKind::Capsule,
                SpriteShape::Capsule,
            ),
            (
                "spr-sh-tri",
                "Triangle",
                SpriteShapeKind::Triangle,
                SpriteShape::Triangle { apex_offset: 0.0 },
            ),
            (
                "spr-sh-poly",
                "Polygon",
                SpriteShapeKind::RegularPolygon,
                SpriteShape::RegularPolygon {
                    sides: 6,
                    rotation_rad: 0.0,
                    corner_radius: 0.0,
                },
            ),
            (
                "spr-sh-star",
                "Star",
                SpriteShapeKind::Star,
                SpriteShape::Star {
                    points: 5,
                    inner_ratio: 0.45,
                    rotation_rad: 0.0,
                },
            ),
        ];

        let mut shape_chips = div().flex().flex_wrap().gap(px(4.0));
        for (id, label, kind, preset_shape) in shape_presets {
            let s_cur = sprite.clone();
            shape_chips = shape_chips.child(small_chip(
                id,
                label,
                current_kind == kind,
                cx.listener(move |this, _, _, cx| {
                    if s_cur.shape.kind() == kind {
                        return;
                    }
                    let mut next = s_cur.clone();
                    next.shape = preset_shape;
                    this.run_cmd(
                        Box::new(SetSpriteCommand::new(entity, Some(s_cur.clone()), Some(next))),
                        cx,
                    );
                }),
            ));
        }

        let shape_section = div()
            .flex()
            .flex_col()
            .gap(px(3.0))
            .pt(px(2.0))
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child("Shape"),
            )
            .child(shape_chips);

        let mut shape_params = div().flex().flex_col().gap(px(3.0));
        match sprite.shape {
            SpriteShape::RoundedRect { corner_radius } => {
                let s_dec = sprite.clone();
                let s_inc = sprite.clone();
                let s_set = sprite.clone();
                shape_params = shape_params.child(self.float_stepper_row(
                    "spr-sh-corner",
                    "Corner",
                    entity,
                    corner_radius,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_dec.clone();
                        next.shape = SpriteShape::RoundedRect {
                            corner_radius: (corner_radius - 0.05).max(0.0),
                        };
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(entity, Some(s_dec.clone()), Some(next))),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_inc.clone();
                        next.shape = SpriteShape::RoundedRect {
                            corner_radius: corner_radius + 0.05,
                        };
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(entity, Some(s_inc.clone()), Some(next))),
                            cx,
                        );
                    }),
                    move |this, val, cx| {
                        let mut next = s_set.clone();
                        next.shape = SpriteShape::RoundedRect {
                            corner_radius: val.max(0.0),
                        };
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(entity, Some(s_set.clone()), Some(next))),
                            cx,
                        );
                    },
                    cx,
                ));
            }
            SpriteShape::Ring { thickness } => {
                let s_dec = sprite.clone();
                let s_inc = sprite.clone();
                let s_set = sprite.clone();
                shape_params = shape_params.child(self.float_stepper_row(
                    "spr-sh-thick",
                    "Thick",
                    entity,
                    thickness,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_dec.clone();
                        next.shape = SpriteShape::Ring {
                            thickness: (thickness - 0.05).max(0.01),
                        };
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(entity, Some(s_dec.clone()), Some(next))),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_inc.clone();
                        next.shape = SpriteShape::Ring {
                            thickness: thickness + 0.05,
                        };
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(entity, Some(s_inc.clone()), Some(next))),
                            cx,
                        );
                    }),
                    move |this, val, cx| {
                        let mut next = s_set.clone();
                        next.shape = SpriteShape::Ring {
                            thickness: val.max(0.01),
                        };
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(entity, Some(s_set.clone()), Some(next))),
                            cx,
                        );
                    },
                    cx,
                ));
            }
            SpriteShape::Triangle { apex_offset } => {
                let s_dec = sprite.clone();
                let s_inc = sprite.clone();
                let s_set = sprite.clone();
                shape_params = shape_params.child(self.float_stepper_row(
                    "spr-sh-apex",
                    "Apex X",
                    entity,
                    apex_offset,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_dec.clone();
                        next.shape = SpriteShape::Triangle {
                            apex_offset: (apex_offset - 0.05).clamp(-0.5, 0.5),
                        };
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(entity, Some(s_dec.clone()), Some(next))),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_inc.clone();
                        next.shape = SpriteShape::Triangle {
                            apex_offset: (apex_offset + 0.05).clamp(-0.5, 0.5),
                        };
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(entity, Some(s_inc.clone()), Some(next))),
                            cx,
                        );
                    }),
                    move |this, val, cx| {
                        let mut next = s_set.clone();
                        next.shape = SpriteShape::Triangle {
                            apex_offset: val.clamp(-0.5, 0.5),
                        };
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(entity, Some(s_set.clone()), Some(next))),
                            cx,
                        );
                    },
                    cx,
                ));
            }
            SpriteShape::RegularPolygon {
                sides,
                rotation_rad,
                corner_radius,
            } => {
                let s_sdec = sprite.clone();
                let s_sinc = sprite.clone();
                let s_sset = sprite.clone();
                let s_rdec = sprite.clone();
                let s_rinc = sprite.clone();
                let s_rset = sprite.clone();
                let s_cdec = sprite.clone();
                let s_cinc = sprite.clone();
                let s_cset = sprite.clone();
                let rot_deg = rotation_rad.to_degrees();
                shape_params = shape_params
                    .child(self.int_stepper_row(
                        "spr-sh-sides",
                        "Sides",
                        entity,
                        i64::from(sides),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = s_sdec.clone();
                            next.shape = SpriteShape::RegularPolygon {
                                sides: sides.saturating_sub(1).max(3),
                                rotation_rad,
                                corner_radius,
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_sdec.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = s_sinc.clone();
                            next.shape = SpriteShape::RegularPolygon {
                                sides: sides.saturating_add(1).min(32),
                                rotation_rad,
                                corner_radius,
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_sinc.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                        move |this, val, cx| {
                            let mut next = s_sset.clone();
                            next.shape = SpriteShape::RegularPolygon {
                                sides: val.clamp(3, 32) as u8,
                                rotation_rad,
                                corner_radius,
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_sset.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        },
                        cx,
                    ))
                    .child(self.float_stepper_row(
                        "spr-sh-rot",
                        "Rot deg",
                        entity,
                        rot_deg,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = s_rdec.clone();
                            next.shape = SpriteShape::RegularPolygon {
                                sides,
                                rotation_rad: (rot_deg - 15.0).to_radians(),
                                corner_radius,
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_rdec.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = s_rinc.clone();
                            next.shape = SpriteShape::RegularPolygon {
                                sides,
                                rotation_rad: (rot_deg + 15.0).to_radians(),
                                corner_radius,
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_rinc.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                        move |this, val, cx| {
                            let mut next = s_rset.clone();
                            next.shape = SpriteShape::RegularPolygon {
                                sides,
                                rotation_rad: val.to_radians(),
                                corner_radius,
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_rset.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        },
                        cx,
                    ))
                    .child(self.float_stepper_row(
                        "spr-sh-poly-corner",
                        "Corner",
                        entity,
                        corner_radius,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = s_cdec.clone();
                            next.shape = SpriteShape::RegularPolygon {
                                sides,
                                rotation_rad,
                                corner_radius: (corner_radius - 0.05).max(0.0),
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_cdec.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = s_cinc.clone();
                            next.shape = SpriteShape::RegularPolygon {
                                sides,
                                rotation_rad,
                                corner_radius: corner_radius + 0.05,
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_cinc.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                        move |this, val, cx| {
                            let mut next = s_cset.clone();
                            next.shape = SpriteShape::RegularPolygon {
                                sides,
                                rotation_rad,
                                corner_radius: val.max(0.0),
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_cset.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        },
                        cx,
                    ));
            }
            SpriteShape::Star {
                points,
                inner_ratio,
                rotation_rad,
            } => {
                let s_pdec = sprite.clone();
                let s_pinc = sprite.clone();
                let s_pset = sprite.clone();
                let s_idec = sprite.clone();
                let s_iinc = sprite.clone();
                let s_iset = sprite.clone();
                let s_rdec = sprite.clone();
                let s_rinc = sprite.clone();
                let s_rset = sprite.clone();
                let rot_deg = rotation_rad.to_degrees();
                shape_params = shape_params
                    .child(self.int_stepper_row(
                        "spr-sh-points",
                        "Points",
                        entity,
                        i64::from(points),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = s_pdec.clone();
                            next.shape = SpriteShape::Star {
                                points: points.saturating_sub(1).max(3),
                                inner_ratio,
                                rotation_rad,
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_pdec.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = s_pinc.clone();
                            next.shape = SpriteShape::Star {
                                points: points.saturating_add(1).min(32),
                                inner_ratio,
                                rotation_rad,
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_pinc.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                        move |this, val, cx| {
                            let mut next = s_pset.clone();
                            next.shape = SpriteShape::Star {
                                points: val.clamp(3, 32) as u8,
                                inner_ratio,
                                rotation_rad,
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_pset.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        },
                        cx,
                    ))
                    .child(self.float_stepper_row(
                        "spr-sh-inner",
                        "Inner",
                        entity,
                        inner_ratio,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = s_idec.clone();
                            next.shape = SpriteShape::Star {
                                points,
                                inner_ratio: (inner_ratio - 0.05).clamp(0.05, 0.99),
                                rotation_rad,
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_idec.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = s_iinc.clone();
                            next.shape = SpriteShape::Star {
                                points,
                                inner_ratio: (inner_ratio + 0.05).clamp(0.05, 0.99),
                                rotation_rad,
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_iinc.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                        move |this, val, cx| {
                            let mut next = s_iset.clone();
                            next.shape = SpriteShape::Star {
                                points,
                                inner_ratio: val.clamp(0.05, 0.99),
                                rotation_rad,
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_iset.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        },
                        cx,
                    ))
                    .child(self.float_stepper_row(
                        "spr-sh-star-rot",
                        "Rot deg",
                        entity,
                        rot_deg,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = s_rdec.clone();
                            next.shape = SpriteShape::Star {
                                points,
                                inner_ratio,
                                rotation_rad: (rot_deg - 15.0).to_radians(),
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_rdec.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = s_rinc.clone();
                            next.shape = SpriteShape::Star {
                                points,
                                inner_ratio,
                                rotation_rad: (rot_deg + 15.0).to_radians(),
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_rinc.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        }),
                        move |this, val, cx| {
                            let mut next = s_rset.clone();
                            next.shape = SpriteShape::Star {
                                points,
                                inner_ratio,
                                rotation_rad: val.to_radians(),
                            };
                            this.run_cmd(
                                Box::new(SetSpriteCommand::new(
                                    entity,
                                    Some(s_rset.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        },
                        cx,
                    ));
            }
            _ => {}
        }

        let s_em_dec = sprite.clone();
        let s_em_inc = sprite.clone();
        let s_em_set = sprite.clone();
        let s_ref_dec = sprite.clone();
        let s_ref_inc = sprite.clone();
        let s_ref_set = sprite.clone();
        let s_ior_dec = sprite.clone();
        let s_ior_inc = sprite.clone();
        let s_ior_set = sprite.clone();
        let s_ior_off = sprite.clone();
        let s_ior_water = sprite.clone();
        let s_ior_glass = sprite.clone();
        let emissive_color_row = (sprite.emissive_intensity > 0.0).then(|| {
            self.render_color_editor(
                "spr-emissive-color",
                Some(entity),
                ColorTarget::SpriteEmissive,
                linear_rgb_to_srgb(sprite.emissive_color),
                None,
                &[
                    ("em-sw-warm", linear_rgb_to_srgb([1.0, 0.72, 0.35])),
                    ("em-sw-cyan", linear_rgb_to_srgb([0.25, 0.85, 1.0])),
                    ("em-sw-magenta", linear_rgb_to_srgb([1.0, 0.25, 0.75])),
                    ("em-sw-lime", linear_rgb_to_srgb([0.45, 1.0, 0.35])),
                    ("em-sw-red", linear_rgb_to_srgb([1.0, 0.25, 0.2])),
                    ("em-sw-white", [1.0, 1.0, 1.0]),
                ],
                cx,
            )
        });

        let swatch_row = self.render_color_editor(
            "spr-color",
            Some(entity),
            ColorTarget::Sprite,
            srgb_u8_to_f32([sprite.color.0[0], sprite.color.0[1], sprite.color.0[2]]),
            Some(f32::from(sprite.color.0[3]) / 255.0),
            &[
                ("sw-sky", srgb_u8_to_f32([82, 184, 245])),
                ("sw-mint", srgb_u8_to_f32([92, 199, 122])),
                ("sw-amber", srgb_u8_to_f32([242, 166, 71])),
                ("sw-coral", srgb_u8_to_f32([235, 89, 115])),
                ("sw-violet", srgb_u8_to_f32([167, 139, 250])),
                ("sw-white", srgb_u8_to_f32([240, 244, 248])),
            ],
            cx,
        );

        let mut card = card
            .child(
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
                ))
                .child(small_chip(
                    "spr-hard-edges",
                    "Hard Edge",
                    sprite.hard_edges,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_hard.clone();
                        next.hard_edges = !next.hard_edges;
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(entity, Some(s_hard.clone()), Some(next))),
                            cx,
                        );
                    }),
                )),
        )
        .child(texture_section)
        .when(!has_texture, |card| card.child(shape_section))
        .child(shape_params)
        .child(self.float_stepper_row(
            "spr-size-w",
            "Width",
            entity,
            size.x,
            cx.listener(move |this, _, _, cx| {
                let mut next = s_w_dec.clone();
                let cur = next.custom_size.unwrap_or(size);
                next.custom_size = Some(Vec2::new((cur.x - 0.25).max(0.1), cur.y));
                this.run_cmd(
                    Box::new(SetSpriteCommand::new(entity, Some(s_w_dec.clone()), Some(next))),
                    cx,
                );
            }),
            cx.listener(move |this, _, _, cx| {
                let mut next = s_w_inc.clone();
                let cur = next.custom_size.unwrap_or(size);
                next.custom_size = Some(Vec2::new(cur.x + 0.25, cur.y));
                this.run_cmd(
                    Box::new(SetSpriteCommand::new(entity, Some(s_w_inc.clone()), Some(next))),
                    cx,
                );
            }),
            move |this, val, cx| {
                let mut next = s_w_set.clone();
                let cur = next.custom_size.unwrap_or(size);
                next.custom_size = Some(Vec2::new(val.max(0.1), cur.y));
                this.run_cmd(
                    Box::new(SetSpriteCommand::new(entity, Some(s_w_set.clone()), Some(next))),
                    cx,
                );
            },
            cx,
        ))
        .child(self.float_stepper_row(
            "spr-size-h",
            "Height",
            entity,
            size.y,
            cx.listener(move |this, _, _, cx| {
                let mut next = s_h_dec.clone();
                let cur = next.custom_size.unwrap_or(size);
                next.custom_size = Some(Vec2::new(cur.x, (cur.y - 0.25).max(0.1)));
                this.run_cmd(
                    Box::new(SetSpriteCommand::new(entity, Some(s_h_dec.clone()), Some(next))),
                    cx,
                );
            }),
            cx.listener(move |this, _, _, cx| {
                let mut next = s_h_inc.clone();
                let cur = next.custom_size.unwrap_or(size);
                next.custom_size = Some(Vec2::new(cur.x, cur.y + 0.25));
                this.run_cmd(
                    Box::new(SetSpriteCommand::new(entity, Some(s_h_inc.clone()), Some(next))),
                    cx,
                );
            }),
            move |this, val, cx| {
                let mut next = s_h_set.clone();
                let cur = next.custom_size.unwrap_or(size);
                next.custom_size = Some(Vec2::new(cur.x, val.max(0.1)));
                this.run_cmd(
                    Box::new(SetSpriteCommand::new(entity, Some(s_h_set.clone()), Some(next))),
                    cx,
                );
            },
            cx,
        ))
        .child(swatch_row);
        if self.host.borrow().ambient_light_2d().mode == LightingMode2d::RayTraced {
            card = card.child(self.float_stepper_row(
                "spr-emissive-int",
                "Emissive",
                entity,
                sprite.emissive_intensity,
                cx.listener(move |this, _, _, cx| {
                    let mut next = s_em_dec.clone();
                    next.emissive_intensity = (next.emissive_intensity - 0.25).max(0.0);
                    this.run_cmd(
                        Box::new(SetSpriteCommand::new(entity, Some(s_em_dec.clone()), Some(next))),
                        cx,
                    );
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = s_em_inc.clone();
                    next.emissive_intensity += 0.25;
                    this.run_cmd(
                        Box::new(SetSpriteCommand::new(entity, Some(s_em_inc.clone()), Some(next))),
                        cx,
                    );
                }),
                move |this, val, cx| {
                    let mut next = s_em_set.clone();
                    next.emissive_intensity = val.max(0.0);
                    this.run_cmd(
                        Box::new(SetSpriteCommand::new(entity, Some(s_em_set.clone()), Some(next))),
                        cx,
                    );
                },
                cx,
            ));
            if let Some(em_row) = emissive_color_row {
                card = card.child(em_row);
            }
            card = card
                .child(self.float_stepper_row(
                    "spr-reflectivity",
                    "Reflect",
                    entity,
                    sprite.reflectivity,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_ref_dec.clone();
                        next.reflectivity = (next.reflectivity - 0.1).clamp(0.0, 1.0);
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(
                                entity,
                                Some(s_ref_dec.clone()),
                                Some(next),
                            )),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_ref_inc.clone();
                        next.reflectivity = (next.reflectivity + 0.1).clamp(0.0, 1.0);
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(
                                entity,
                                Some(s_ref_inc.clone()),
                                Some(next),
                            )),
                            cx,
                        );
                    }),
                    move |this, val, cx| {
                        let mut next = s_ref_set.clone();
                        next.reflectivity = val.clamp(0.0, 1.0);
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(
                                entity,
                                Some(s_ref_set.clone()),
                                Some(next),
                            )),
                            cx,
                        );
                    },
                    cx,
                ))
                .child(self.float_stepper_row(
                    "spr-ior",
                    "IOR",
                    entity,
                    sprite.ior,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_ior_dec.clone();
                        next.ior = if next.ior <= 1.05 {
                            0.0
                        } else {
                            (next.ior - 0.1).clamp(1.0, 2.5)
                        };
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(
                                entity,
                                Some(s_ior_dec.clone()),
                                Some(next),
                            )),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = s_ior_inc.clone();
                        next.ior = if next.ior <= 0.01 {
                            1.33
                        } else {
                            (next.ior + 0.1).clamp(1.0, 2.5)
                        };
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(
                                entity,
                                Some(s_ior_inc.clone()),
                                Some(next),
                            )),
                            cx,
                        );
                    }),
                    move |this, val, cx| {
                        let mut next = s_ior_set.clone();
                        next.ior = if val <= 0.01 { 0.0 } else { val.clamp(1.0, 2.5) };
                        this.run_cmd(
                            Box::new(SetSpriteCommand::new(
                                entity,
                                Some(s_ior_set.clone()),
                                Some(next),
                            )),
                            cx,
                        );
                    },
                    cx,
                ))
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap(px(4.0))
                        .child(small_chip(
                            "spr-ior-off",
                            "Opaque",
                            sprite.ior <= 0.01,
                            cx.listener(move |this, _, _, cx| {
                                let mut next = s_ior_off.clone();
                                next.ior = 0.0;
                                this.run_cmd(
                                    Box::new(SetSpriteCommand::new(
                                        entity,
                                        Some(s_ior_off.clone()),
                                        Some(next),
                                    )),
                                    cx,
                                );
                            }),
                        ))
                        .child(small_chip(
                            "spr-ior-water",
                            "Water 1.33",
                            (sprite.ior - 1.33).abs() < 0.02,
                            cx.listener(move |this, _, _, cx| {
                                let mut next = s_ior_water.clone();
                                next.ior = 1.33;
                                this.run_cmd(
                                    Box::new(SetSpriteCommand::new(
                                        entity,
                                        Some(s_ior_water.clone()),
                                        Some(next),
                                    )),
                                    cx,
                                );
                            }),
                        ))
                        .child(small_chip(
                            "spr-ior-glass",
                            "Glass 1.50",
                            (sprite.ior - 1.50).abs() < 0.02,
                            cx.listener(move |this, _, _, cx| {
                                let mut next = s_ior_glass.clone();
                                next.ior = 1.50;
                                this.run_cmd(
                                    Box::new(SetSpriteCommand::new(
                                        entity,
                                        Some(s_ior_glass.clone()),
                                        Some(next),
                                    )),
                                    cx,
                                );
                            }),
                        )),
                );
        }
        let s_light_layers = sprite.clone();
        card = card.child(self.render_layer_mask_editor(
            "spr-light-layers",
            "Light Layers",
            Some(entity),
            sprite.light_layers,
            Rc::new(move |this, next_layers, cx| {
                let mut next = s_light_layers.clone();
                next.light_layers = next_layers;
                this.run_cmd(
                    Box::new(SetSpriteCommand::new(
                        entity,
                        Some(s_light_layers.clone()),
                        Some(next),
                    )),
                    cx,
                );
            }),
            cx,
        ));
        card.into_any_element()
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
        card.child(self.int_stepper_row(
            "sort-layer",
            "Layer",
            entity,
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
            move |this, val, cx| {
                let mut next = sort;
                next.layer = SortingLayer(val.clamp(i64::from(u8::MIN), i64::from(u8::MAX)) as u8);
                this.run_cmd(
                    Box::new(SetSortOrder2dCommand::new(entity, Some(sort), Some(next))),
                    cx,
                );
            },
            cx,
        ))
        .child(self.int_stepper_row(
            "sort-order",
            "Order",
            entity,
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
            move |this, val, cx| {
                let mut next = sort;
                next.order_in_layer = val.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
                this.run_cmd(
                    Box::new(SetSortOrder2dCommand::new(entity, Some(sort), Some(next))),
                    cx,
                );
            },
            cx,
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

    fn render_ambient_light_2d_section(
        &self,
        scene_id: replicant::SceneId,
        ambient: AmbientLight2d,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("AmbientLight2d");
        let card = section_card(
            "amb-toggle",
            "AmbientLight2d",
            collapsed,
            Some(
                small_chip(
                    "amb-reset",
                    "Reset",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        let next = AmbientLight2d::default();
                        this.host.borrow_mut().invalidate_lighting_2d_history();
                        if next != ambient {
                            this.run_cmd(
                                Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                                cx,
                            );
                        }
                    }),
                )
                .into_any_element(),
            ),
            cx.listener(|this, _, _, cx| {
                this.toggle_component_collapsed("AmbientLight2d", cx);
            }),
        );
        if collapsed {
            return card.into_any_element();
        }

        let ambient_presets: [(&'static str, [f32; 3]); 6] = [
            ("amb-sw-night", linear_rgb_to_srgb([0.18, 0.22, 0.32])),
            ("amb-sw-dusk", linear_rgb_to_srgb([0.38, 0.24, 0.34])),
            ("amb-sw-dawn", linear_rgb_to_srgb([0.62, 0.48, 0.42])),
            ("amb-sw-overcast", linear_rgb_to_srgb([0.65, 0.70, 0.78])),
            ("amb-sw-warm", linear_rgb_to_srgb([1.0, 0.92, 0.78])),
            ("amb-sw-white", [1.0, 1.0, 1.0]),
        ];

        let intensity_box = self.render_value_box_for(
            ("amb-intensity", 2usize),
            58.0,
            None,
            FieldKey::Static("amb-intensity"),
            format!("{:.2}", ambient.intensity),
            format_float_edit(f64::from(ambient.intensity)),
            EditMode::Float,
            Rc::new(move |this, text, cx| {
                if let Ok(parsed) = text.parse::<f32>()
                    && parsed.is_finite()
                {
                    let mut next = ambient;
                    next.intensity = parsed.max(0.0);
                    if next != ambient {
                        this.run_cmd(
                            Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                            cx,
                        );
                    }
                }
            }),
            cx,
        );
        let exposure_box = self.render_value_box_for(
            ("amb-exposure", 2usize),
            58.0,
            None,
            FieldKey::Static("amb-exposure"),
            format!("{:.2}", ambient.exposure),
            format_float_edit(f64::from(ambient.exposure)),
            EditMode::Float,
            Rc::new(move |this, text, cx| {
                if let Ok(parsed) = text.parse::<f32>()
                    && parsed.is_finite()
                {
                    let mut next = ambient;
                    next.exposure = parsed.max(0.0);
                    if next != ambient {
                        this.run_cmd(
                            Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                            cx,
                        );
                    }
                }
            }),
            cx,
        );

        let light_stats = self.host.borrow().light_2d_extraction_stats();
        let is_ray_traced = ambient.mode == LightingMode2d::RayTraced;
        let max_bvh_box = self.render_value_box_for(
            ("amb-max-bvh", 2usize),
            64.0,
            None,
            FieldKey::Static("amb-max-bvh"),
            format!("{}", ambient.ray_traced.max_bvh_occluders),
            format!("{}", ambient.ray_traced.max_bvh_occluders),
            EditMode::Integer,
            Rc::new(move |this, text, cx| {
                if let Ok(parsed) = text.parse::<u32>() {
                    let mut next = ambient;
                    next.ray_traced.max_bvh_occluders = parsed.clamp(64, 131_072);
                    if next != ambient {
                        this.run_cmd(
                            Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                            cx,
                        );
                    }
                }
            }),
            cx,
        );

        let mut card = card
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(4.0))
                    .child(small_chip(
                        "amb-enabled",
                        if ambient.enabled {
                            "Enabled"
                        } else {
                            "Disabled"
                        },
                        ambient.enabled,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = ambient;
                            next.enabled = !next.enabled;
                            this.run_cmd(
                                Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                                cx,
                            );
                        }),
                    ))
                    .child(small_chip(
                        "amb-mode-analytical",
                        "Analytical",
                        ambient.mode == LightingMode2d::Analytical,
                        cx.listener(move |this, _, _, cx| {
                            if ambient.mode != LightingMode2d::Analytical {
                                let mut next = ambient;
                                next.mode = LightingMode2d::Analytical;
                                this.run_cmd(
                                    Box::new(SetAmbientLight2dCommand::new(
                                        scene_id, ambient, next,
                                    )),
                                    cx,
                                );
                            }
                        }),
                    ))
                    .child(small_chip(
                        "amb-mode-raytraced",
                        "RayTraced",
                        is_ray_traced,
                        cx.listener(move |this, _, _, cx| {
                            if ambient.mode != LightingMode2d::RayTraced {
                                let mut next = ambient;
                                next.mode = LightingMode2d::RayTraced;
                                this.run_cmd(
                                    Box::new(SetAmbientLight2dCommand::new(
                                        scene_id, ambient, next,
                                    )),
                                    cx,
                                );
                            }
                        }),
                    )),
            )
            .child(self.render_color_editor(
                "amb-color",
                None,
                ColorTarget::AmbientLight2d,
                linear_rgb_to_srgb(ambient.color),
                None,
                &ambient_presets,
                cx,
            ))
            .child(stepper_row_shell(
                "amb-intensity",
                "Intensity",
                intensity_box,
                cx.listener(move |this, _, _, cx| {
                    let mut next = ambient;
                    next.intensity = (next.intensity - 0.1).max(0.0);
                    this.run_cmd(
                        Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                        cx,
                    );
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = ambient;
                    next.intensity += 0.1;
                    this.run_cmd(
                        Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                        cx,
                    );
                }),
            ))
            .child(stepper_row_shell(
                "amb-exposure",
                "Exposure",
                exposure_box,
                cx.listener(move |this, _, _, cx| {
                    let mut next = ambient;
                    next.exposure = (next.exposure - 0.1).max(0.0);
                    this.run_cmd(
                        Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                        cx,
                    );
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = ambient;
                    next.exposure += 0.1;
                    this.run_cmd(
                        Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                        cx,
                    );
                }),
            ))
            .child(self.render_layer_mask_editor(
                "amb-light-mask",
                "Light Mask",
                None,
                ambient.light_mask,
                Rc::new(move |this, next_mask, cx| {
                    let mut next = ambient;
                    next.light_mask = next_mask;
                    this.run_cmd(
                        Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                        cx,
                    );
                }),
                cx,
            ));

        if !is_ray_traced && light_stats.submitted_occluder_segments > ANALYTICAL_MAX_OCCLUDERS_2D {
            card = card.child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(4.0))
                    .px(px(6.0))
                    .py(px(4.0))
                    .rounded(px(4.0))
                    .bg(rgb(0x3a2a14))
                    .text_xs()
                    .text_color(rgb(0xf5c06b))
                    .child(format!(
                        "{} occluders exceeds Analytical limit ({ANALYTICAL_MAX_OCCLUDERS_2D})",
                        light_stats.submitted_occluder_segments
                    ))
                    .child(small_chip(
                        "amb-switch-rt",
                        "Switch to RayTraced",
                        false,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = ambient;
                            next.mode = LightingMode2d::RayTraced;
                            this.run_cmd(
                                Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                                cx,
                            );
                        }),
                    )),
            );
        } else if is_ray_traced {
            let debug_view = self.host.borrow().lighting_2d_debug_view();
            let gi_scale_box = self.render_value_box_for(
                ("amb-gi-scale", 2usize),
                58.0,
                None,
                FieldKey::Static("amb-gi-scale"),
                format!("{:.2}", ambient.ray_traced.gi_resolution_scale),
                format_float_edit(f64::from(ambient.ray_traced.gi_resolution_scale)),
                EditMode::Float,
                Rc::new(move |this, text, cx| {
                    if let Ok(parsed) = text.parse::<f32>()
                        && parsed.is_finite()
                    {
                        let mut next = ambient;
                        next.ray_traced.gi_resolution_scale = parsed.clamp(0.25, 1.0);
                        if next != ambient {
                            this.run_cmd(
                                Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                                cx,
                            );
                        }
                    }
                }),
                cx,
            );
            let cascades_box = self.render_value_box_for(
                ("amb-gi-cascades", 2usize),
                48.0,
                None,
                FieldKey::Static("amb-gi-cascades"),
                format!("{}", ambient.ray_traced.cascade_count),
                format!("{}", ambient.ray_traced.cascade_count),
                EditMode::Integer,
                Rc::new(move |this, text, cx| {
                    if let Ok(parsed) = text.parse::<u32>() {
                        let mut next = ambient;
                        next.ray_traced.cascade_count = parsed.clamp(2, 6);
                        if next != ambient {
                            this.run_cmd(
                                Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                                cx,
                            );
                        }
                    }
                }),
                cx,
            );
            let pad_box = self.render_value_box_for(
                ("amb-gi-pad", 2usize),
                58.0,
                None,
                FieldKey::Static("amb-gi-pad"),
                format!("{:.0}", ambient.ray_traced.viewport_padding_px),
                format!("{:.0}", ambient.ray_traced.viewport_padding_px),
                EditMode::Float,
                Rc::new(move |this, text, cx| {
                    if let Ok(parsed) = text.parse::<f32>()
                        && parsed.is_finite()
                    {
                        let mut next = ambient;
                        next.ray_traced.viewport_padding_px = parsed.clamp(0.0, 512.0);
                        if next != ambient {
                            this.run_cmd(
                                Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                                cx,
                            );
                        }
                    }
                }),
                cx,
            );

            let bounce_box = self.render_value_box_for(
                ("amb-gi-bounce", 2usize),
                58.0,
                None,
                FieldKey::Static("amb-gi-bounce"),
                format!("{:.2}", ambient.ray_traced.bounce_intensity),
                format_float_edit(f64::from(ambient.ray_traced.bounce_intensity)),
                EditMode::Float,
                Rc::new(move |this, text, cx| {
                    if let Ok(parsed) = text.parse::<f32>()
                        && parsed.is_finite()
                    {
                        let mut next = ambient;
                        next.ray_traced.bounce_intensity = parsed.clamp(0.0, 1.0);
                        if next != ambient {
                            this.run_cmd(
                                Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                                cx,
                            );
                        }
                    }
                }),
                cx,
            );

            let active_preset = ambient.ray_traced.detected_preset();
            let mut preset_chips = div().flex().flex_wrap().items_center().gap(px(4.0));
            for preset in RayTracedQualityPreset2d::SELECTABLE {
                preset_chips = preset_chips.child(small_chip(
                    ("amb-rt-preset", preset as usize),
                    preset.label(),
                    active_preset == preset,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = ambient;
                        next.ray_traced = RayTracedLighting2dSettings::from_preset(preset);
                        if next != ambient {
                            this.host.borrow_mut().invalidate_lighting_2d_history();
                            this.run_cmd(
                                Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                                cx,
                            );
                        }
                    }),
                ));
            }
            if active_preset == RayTracedQualityPreset2d::Custom {
                preset_chips = preset_chips.child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x8c92a4))
                        .px(px(4.0))
                        .child("Custom"),
                );
            }

            let mut debug_chips = div().flex().flex_wrap().items_center().gap(px(4.0));
            for view in LightingDebugView2d::ALL {
                debug_chips = debug_chips.child(small_chip(
                    ("amb-dbg-view", view as usize),
                    view.label(),
                    debug_view == view,
                    cx.listener(move |this, _, _, cx| {
                        this.host.borrow_mut().set_lighting_2d_debug_view(view);
                        cx.emit(EditorChanged);
                        cx.notify();
                    }),
                ));
            }

            card = card
                .child(preset_chips)
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap(px(4.0))
                        .child(small_chip(
                            "amb-gi-enabled",
                            if ambient.ray_traced.enable_gi {
                                "GI: On"
                            } else {
                                "GI: Off"
                            },
                            ambient.ray_traced.enable_gi,
                            cx.listener(move |this, _, _, cx| {
                                let mut next = ambient;
                                next.ray_traced.enable_gi = !next.ray_traced.enable_gi;
                                this.run_cmd(
                                    Box::new(SetAmbientLight2dCommand::new(
                                        scene_id, ambient, next,
                                    )),
                                    cx,
                                );
                            }),
                        ))
                        .child(small_chip(
                            "amb-gi-multi-bounce",
                            if ambient.ray_traced.enable_multi_bounce {
                                "Bounce: On"
                            } else {
                                "Bounce: Off"
                            },
                            ambient.ray_traced.enable_multi_bounce,
                            cx.listener(move |this, _, _, cx| {
                                let mut next = ambient;
                                next.ray_traced.enable_multi_bounce =
                                    !next.ray_traced.enable_multi_bounce;
                                this.host.borrow_mut().invalidate_lighting_2d_history();
                                this.run_cmd(
                                    Box::new(SetAmbientLight2dCommand::new(
                                        scene_id, ambient, next,
                                    )),
                                    cx,
                                );
                            }),
                        ))
                        .child(small_chip(
                            "amb-gi-optics",
                            if ambient.ray_traced.enable_optics {
                                "Optics: On"
                            } else {
                                "Optics: Off"
                            },
                            ambient.ray_traced.enable_optics,
                            cx.listener(move |this, _, _, cx| {
                                let mut next = ambient;
                                next.ray_traced.enable_optics = !next.ray_traced.enable_optics;
                                this.run_cmd(
                                    Box::new(SetAmbientLight2dCommand::new(
                                        scene_id, ambient, next,
                                    )),
                                    cx,
                                );
                            }),
                        )),
                )
                .child(stepper_row_shell(
                    "amb-gi-bounce",
                    "Bounce",
                    bounce_box,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = ambient;
                        next.ray_traced.bounce_intensity =
                            (next.ray_traced.bounce_intensity - 0.1).clamp(0.0, 1.0);
                        this.run_cmd(
                            Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = ambient;
                        next.ray_traced.bounce_intensity =
                            (next.ray_traced.bounce_intensity + 0.1).clamp(0.0, 1.0);
                        this.run_cmd(
                            Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                            cx,
                        );
                    }),
                ))
                .child(stepper_row_shell(
                    "amb-gi-scale",
                    "GI Scale",
                    gi_scale_box,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = ambient;
                        next.ray_traced.gi_resolution_scale =
                            (next.ray_traced.gi_resolution_scale - 0.25).clamp(0.25, 1.0);
                        this.run_cmd(
                            Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = ambient;
                        next.ray_traced.gi_resolution_scale =
                            (next.ray_traced.gi_resolution_scale + 0.25).clamp(0.25, 1.0);
                        this.run_cmd(
                            Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                            cx,
                        );
                    }),
                ))
                .child(stepper_row_shell(
                    "amb-gi-cascades",
                    "Cascades",
                    cascades_box,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = ambient;
                        next.ray_traced.cascade_count =
                            next.ray_traced.cascade_count.saturating_sub(1).max(2);
                        this.run_cmd(
                            Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = ambient;
                        next.ray_traced.cascade_count =
                            next.ray_traced.cascade_count.saturating_add(1).min(6);
                        this.run_cmd(
                            Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                            cx,
                        );
                    }),
                ))
                .child(stepper_row_shell(
                    "amb-gi-pad",
                    "Pad (px)",
                    pad_box,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = ambient;
                        next.ray_traced.viewport_padding_px =
                            (next.ray_traced.viewport_padding_px - 32.0).clamp(0.0, 512.0);
                        this.run_cmd(
                            Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = ambient;
                        next.ray_traced.viewport_padding_px =
                            (next.ray_traced.viewport_padding_px + 32.0).clamp(0.0, 512.0);
                        this.run_cmd(
                            Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                            cx,
                        );
                    }),
                ))
                .child(stepper_row_shell(
                    "amb-max-bvh",
                    "Max BVH Segs",
                    max_bvh_box,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = ambient;
                        next.ray_traced.max_bvh_occluders =
                            next.ray_traced.max_bvh_occluders.saturating_sub(1024).max(64);
                        this.run_cmd(
                            Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = ambient;
                        next.ray_traced.max_bvh_occluders = next
                            .ray_traced
                            .max_bvh_occluders
                            .saturating_add(1024)
                            .min(131_072);
                        this.run_cmd(
                            Box::new(SetAmbientLight2dCommand::new(scene_id, ambient, next)),
                            cx,
                        );
                    }),
                ))
                .child(debug_chips)
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x8c92a4))
                        .child(format!(
                            "BVH: {} / {} ({} nodes)  |  Emissives: {}  |  Optics: {}",
                            light_stats.submitted_occluder_segments,
                            ambient.ray_traced.max_bvh_occluders,
                            light_stats.bvh_node_count,
                            light_stats.submitted_emissive_sprites,
                            light_stats.submitted_optics_sprites,
                        )),
                );
        }

        card.into_any_element()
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
        let is_frustum = light.is_frustum();
        let light_presets: [(&'static str, [f32; 3]); 7] = [
            ("lgt-sw-warm", linear_rgb_to_srgb([1.0, 0.92, 0.78])),
            ("lgt-sw-white", [1.0, 1.0, 1.0]),
            ("lgt-sw-sky", srgb_u8_to_f32([96, 165, 250])),
            ("lgt-sw-amber", srgb_u8_to_f32([251, 146, 60])),
            ("lgt-sw-mint", srgb_u8_to_f32([52, 211, 153])),
            ("lgt-sw-rose", srgb_u8_to_f32([251, 113, 133])),
            ("lgt-sw-violet", srgb_u8_to_f32([167, 139, 250])),
        ];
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
                        "lgt-mode-point",
                        "Point",
                        !is_spot,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = light;
                            next.inner_angle_rad = std::f32::consts::PI;
                            next.outer_angle_rad = std::f32::consts::PI;
                            next.aperture_width = 0.0;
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
                        "lgt-mode-spot",
                        "Spot",
                        is_spot && !is_frustum,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = light;
                            if !is_spot {
                                next.inner_angle_rad = 15.0_f32.to_radians();
                                next.outer_angle_rad = 35.0_f32.to_radians();
                            }
                            next.aperture_width = 0.0;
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
                        "lgt-mode-frustum",
                        "Frustum",
                        is_frustum,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = light;
                            if !is_spot {
                                next.inner_angle_rad = 10.0_f32.to_radians();
                                next.outer_angle_rad = 25.0_f32.to_radians();
                            } else {
                                next.outer_angle_rad = next.outer_angle_rad.clamp(
                                    replicant::scene::scene_2d::FRUSTUM_MIN_OUTER_ANGLE_RAD,
                                    replicant::scene::scene_2d::FRUSTUM_MAX_OUTER_ANGLE_RAD,
                                );
                                next.inner_angle_rad =
                                    next.inner_angle_rad.min(next.outer_angle_rad);
                            }
                            if next.aperture_width <= 1e-4 {
                                next.aperture_width = 1.2;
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
            .child(self.render_color_editor(
                "lgt-color",
                Some(entity),
                ColorTarget::PointLight2d,
                linear_rgb_to_srgb(light.color),
                None,
                &light_presets,
                cx,
            ))
            .child(self.float_stepper_row(
                "lgt-intensity",
                "Intensity",
                entity,
                light.intensity,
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
                move |this, val, cx| {
                    let mut next = light;
                    next.intensity = val.max(0.0);
                    this.run_cmd(
                        Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                        cx,
                    );
                },
                cx,
            ))
            .child(self.float_stepper_row(
                "lgt-radius",
                "Radius",
                entity,
                light.radius,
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
                move |this, val, cx| {
                    let mut next = light;
                    next.radius = val.max(0.25);
                    this.run_cmd(
                        Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                        cx,
                    );
                },
                cx,
            ))
            .child(self.float_stepper_row(
                "lgt-falloff",
                "Falloff",
                entity,
                light.falloff,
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
                move |this, val, cx| {
                    let mut next = light;
                    next.falloff = val.max(0.1);
                    this.run_cmd(
                        Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                        cx,
                    );
                },
                cx,
            ))
            .child(self.float_stepper_row(
                "lgt-softness",
                "Softness",
                entity,
                light.shadow_softness,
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
                move |this, val, cx| {
                    let mut next = light;
                    next.shadow_softness = val.max(0.0);
                    this.run_cmd(
                        Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                        cx,
                    );
                },
                cx,
            ));

        if is_spot {
            let max_outer_deg = if is_frustum { 85.0 } else { 179.0 };
            let min_outer_deg = if is_frustum { 0.5 } else { 2.0 };
            let outer_deg = light.outer_angle_rad.to_degrees();
            let inner_deg = light.inner_angle_rad.to_degrees().min(outer_deg);
            card = card
                .child(self.float_stepper_row(
                    "lgt-aperture-width",
                    "Aperture",
                    entity,
                    light.aperture_width,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = light;
                        next.aperture_width = (next.aperture_width - 0.25).max(0.0);
                        this.run_cmd(
                            Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = light;
                        next.aperture_width += 0.25;
                        next.outer_angle_rad = next.outer_angle_rad.clamp(
                            replicant::scene::scene_2d::FRUSTUM_MIN_OUTER_ANGLE_RAD,
                            replicant::scene::scene_2d::FRUSTUM_MAX_OUTER_ANGLE_RAD,
                        );
                        next.inner_angle_rad = next.inner_angle_rad.min(next.outer_angle_rad);
                        this.run_cmd(
                            Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                            cx,
                        );
                    }),
                    move |this, val, cx| {
                        let mut next = light;
                        next.aperture_width = val.max(0.0);
                        if next.aperture_width > 1e-4 {
                            next.outer_angle_rad = next.outer_angle_rad.clamp(
                                replicant::scene::scene_2d::FRUSTUM_MIN_OUTER_ANGLE_RAD,
                                replicant::scene::scene_2d::FRUSTUM_MAX_OUTER_ANGLE_RAD,
                            );
                            next.inner_angle_rad = next.inner_angle_rad.min(next.outer_angle_rad);
                        }
                        this.run_cmd(
                            Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                            cx,
                        );
                    },
                    cx,
                ))
                .child(self.float_stepper_row(
                    "lgt-inner-deg",
                    "Inner (°)",
                    entity,
                    inner_deg,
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
                    move |this, val, cx| {
                        let mut next = light;
                        let max_deg = next.outer_angle_rad.to_degrees();
                        next.inner_angle_rad = val.clamp(0.0, max_deg).to_radians();
                        this.run_cmd(
                            Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                            cx,
                        );
                    },
                    cx,
                ))
                .child(self.float_stepper_row(
                    "lgt-outer-deg",
                    "Outer (°)",
                    entity,
                    outer_deg,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = light;
                        let deg = (next.outer_angle_rad.to_degrees() - 5.0).max(min_outer_deg);
                        next.outer_angle_rad = deg.to_radians();
                        next.inner_angle_rad = next.inner_angle_rad.min(next.outer_angle_rad);
                        this.run_cmd(
                            Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = light;
                        let deg = (next.outer_angle_rad.to_degrees() + 5.0).min(max_outer_deg);
                        next.outer_angle_rad = deg.to_radians();
                        this.run_cmd(
                            Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                            cx,
                        );
                    }),
                    move |this, val, cx| {
                        let mut next = light;
                        next.outer_angle_rad =
                            val.clamp(min_outer_deg, max_outer_deg).to_radians();
                        next.inner_angle_rad = next.inner_angle_rad.min(next.outer_angle_rad);
                        this.run_cmd(
                            Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                            cx,
                        );
                    },
                    cx,
                ));
        }

        card = card.child(self.render_layer_mask_editor(
            "lgt-light-mask",
            "Light Mask",
            Some(entity),
            light.light_mask,
            Rc::new(move |this, next_mask, cx| {
                let mut next = light;
                next.light_mask = next_mask;
                this.run_cmd(
                    Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                    cx,
                );
            }),
            cx,
        ));
        card = card.child(self.render_layer_mask_editor(
            "lgt-shadow-mask",
            "Shadow Mask",
            Some(entity),
            light.shadow_mask,
            Rc::new(move |this, next_mask, cx| {
                let mut next = light;
                next.shadow_mask = next_mask;
                this.run_cmd(
                    Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                    cx,
                );
            }),
            cx,
        ));
        card = card.child(self.int_stepper_row(
            "lgt-shadow-group",
            "Shadow Group",
            entity,
            i64::from(light.shadow_group),
            cx.listener(move |this, _, _, cx| {
                let mut next = light;
                next.shadow_group = next.shadow_group.saturating_sub(1);
                this.run_cmd(
                    Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                    cx,
                );
            }),
            cx.listener(move |this, _, _, cx| {
                let mut next = light;
                next.shadow_group = next.shadow_group.saturating_add(1);
                this.run_cmd(
                    Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                    cx,
                );
            }),
            move |this, val, cx| {
                let mut next = light;
                next.shadow_group = val.clamp(0, i64::from(u32::MAX)) as u32;
                this.run_cmd(
                    Box::new(SetPointLight2dCommand::new(entity, Some(light), Some(next))),
                    cx,
                );
            },
            cx,
        ));

        card.into_any_element()
    }

    fn render_layer_mask_editor(
        &self,
        id_prefix: &'static str,
        label: &'static str,
        entity: Option<Entity>,
        mask: u32,
        on_change: Rc<dyn Fn(&mut InspectorPanel, u32, &mut Context<InspectorPanel>)>,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let show_all_32 = self.expanded_layer_masks.contains(id_prefix);
        let bit_count = if show_all_32 { 32u32 } else { 16u32 };

        let on_all = on_change.clone();
        let on_none = on_change.clone();
        let on_hex = on_change.clone();
        let hex_commit: CommitFn = Rc::new(move |this, text, cx| {
            let trimmed = text
                .trim()
                .trim_start_matches("0x")
                .trim_start_matches("0X");
            if let Ok(parsed) = u32::from_str_radix(trimmed, 16) {
                on_hex(this, parsed, cx);
            }
        });

        let header = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(4.0))
            .child(div().text_xs().text_color(rgb(0x94a3b8)).child(label))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(3.0))
                    .child(small_chip(
                        (id_prefix, 100usize),
                        "All",
                        mask == u32::MAX,
                        cx.listener(move |this, _, _, cx| {
                            on_all(this, u32::MAX, cx);
                        }),
                    ))
                    .child(small_chip(
                        (id_prefix, 101usize),
                        "None",
                        mask == 0,
                        cx.listener(move |this, _, _, cx| {
                            on_none(this, 0, cx);
                        }),
                    ))
                    .child(small_chip(
                        (id_prefix, 102usize),
                        if show_all_32 { "0-15" } else { "All 32" },
                        show_all_32,
                        cx.listener(move |this, _, _, cx| {
                            if !this.expanded_layer_masks.remove(id_prefix) {
                                this.expanded_layer_masks.insert(id_prefix);
                            }
                            cx.notify();
                        }),
                    )),
            );

        let mut grid = div().flex().flex_col().gap(px(2.0));
        for row in 0..(bit_count / 8) {
            let mut row_div = div().flex().gap(px(2.0));
            for col in 0..8u32 {
                let bit = row * 8 + col;
                let active = (mask & (1u32 << bit)) != 0;
                let on_bit = on_change.clone();
                row_div = row_div.child(
                    div()
                        .id((id_prefix, bit as usize))
                        .w(px(22.0))
                        .py(px(1.0))
                        .rounded(px(2.0))
                        .cursor_pointer()
                        .bg(if active { rgb(0x2563eb) } else { rgb(0x2b303b) })
                        .text_xs()
                        .text_color(if active { rgb(0xffffff) } else { rgb(0x94a3b8) })
                        .flex()
                        .justify_center()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            on_bit(this, mask ^ (1u32 << bit), cx);
                        }))
                        .child(format!("{bit}")),
                );
            }
            grid = grid.child(row_div);
        }

        let hex_box = self.render_value_box_for(
            (id_prefix, 103usize),
            92.0,
            entity,
            FieldKey::Static(id_prefix),
            format!("0x{mask:08X}"),
            format!("0x{mask:08X}"),
            EditMode::Text,
            hex_commit,
            cx,
        );

        div()
            .flex()
            .flex_col()
            .gap(px(3.0))
            .pt(px(2.0))
            .child(header)
            .child(grid)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(div().text_xs().text_color(rgb(0x64748b)).child("Hex"))
                    .child(hex_box),
            )
            .into_any_element()
    }

    fn render_collider_2d_card(
        &self,
        entity: Entity,
        collider: Collider2d,
        sprite: Option<Sprite>,
        sprite_collider_resolved: Option<(Shape2d, Pose2d)>,
        scale_xy: Vec2,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("Collider2d");
        let c_remove = collider.clone();
        let mut card = section_card(
            "col2d-toggle",
            "Collider2d",
            collapsed,
            Some(
                small_chip(
                    "col2d-remove",
                    "Remove",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::new(entity, Some(c_remove.clone()), None)
                                    .with_label("Remove Collider2d"),
                            ),
                            cx,
                        );
                    }),
                )
                .into_any_element(),
            ),
            cx.listener(|this, _, _, cx| {
                this.toggle_component_collapsed("Collider2d", cx);
            }),
        );
        if collapsed {
            return card.into_any_element();
        }

        let edit_cmd = move |prev: &Collider2d, next: Collider2d| -> Box<dyn EditorCommand> {
            Box::new(
                SetComponentCommand::new(entity, Some(prev.clone()), Some(next))
                    .with_label("Edit Collider2d"),
            )
        };

        let following_sprite = collider.match_sprite && sprite.is_some();

        // Top row: Enabled, Mobility, Role, One-Way, Follow Sprite
        let c_en = collider.clone();
        let c_mob = collider.clone();
        let c_role = collider.clone();
        let c_ow = collider.clone();
        let mut top_row = div()
            .flex()
            .flex_wrap()
            .gap(px(4.0))
            .child(small_chip(
                "col2d-enabled",
                if collider.enabled { "Enabled" } else { "Disabled" },
                collider.enabled,
                cx.listener(move |this, _, _, cx| {
                    let mut next = c_en.clone();
                    next.enabled = !next.enabled;
                    this.run_cmd(edit_cmd(&c_en, next), cx);
                }),
            ))
            .child(small_chip(
                "col2d-mobility",
                match collider.mobility {
                    ColliderMobility::Static => "Static",
                    ColliderMobility::Kinematic => "Kinematic",
                },
                collider.mobility == ColliderMobility::Kinematic,
                cx.listener(move |this, _, _, cx| {
                    let mut next = c_mob.clone();
                    next.mobility = match next.mobility {
                        ColliderMobility::Static => ColliderMobility::Kinematic,
                        ColliderMobility::Kinematic => ColliderMobility::Static,
                    };
                    this.run_cmd(edit_cmd(&c_mob, next), cx);
                }),
            ))
            .child(small_chip(
                "col2d-role",
                match collider.role {
                    ColliderRole::Solid => "Solid",
                    ColliderRole::Sensor => "Sensor",
                },
                collider.role == ColliderRole::Sensor,
                cx.listener(move |this, _, _, cx| {
                    let mut next = c_role.clone();
                    next.role = match next.role {
                        ColliderRole::Solid => ColliderRole::Sensor,
                        ColliderRole::Sensor => ColliderRole::Solid,
                    };
                    this.run_cmd(edit_cmd(&c_role, next), cx);
                }),
            ))
            .child(small_chip(
                "col2d-oneway",
                "One-Way",
                collider.one_way.is_some(),
                cx.listener(move |this, _, _, cx| {
                    let mut next = c_ow.clone();
                    next.one_way = if next.one_way.is_some() {
                        None
                    } else {
                        Some(OneWayPolicy2d::UP)
                    };
                    this.run_cmd(edit_cmd(&c_ow, next), cx);
                }),
            ));
        if let Some(ref spr) = sprite {
            let c_follow = collider.clone();
            let spr_follow = spr.clone();
            let resolved_follow = sprite_collider_resolved.clone();
            top_row = top_row.child(small_chip(
                "col2d-follow-sprite",
                "Follow Sprite",
                collider.match_sprite,
                cx.listener(move |this, _, _, cx| {
                    let mut next = c_follow.clone();
                    if next.match_sprite {
                        let (resolved_shape, resolved_pose) =
                            if let Some((ref sh, sp)) = resolved_follow {
                                (
                                    ShapeSource2d::Inline(sh.clone()),
                                    next.local_pose.compose(sp),
                                )
                            } else {
                                next.resolve_shape_and_pose(Some(&spr_follow), scale_xy)
                            };
                        next.shape = resolved_shape;
                        next.local_pose = resolved_pose;
                        next.match_sprite = false;
                    } else {
                        next.match_sprite = true;
                    }
                    this.run_cmd(edit_cmd(&c_follow, next), cx);
                }),
            ));
        }
        card = card.child(top_row);

        if following_sprite {
            let spr_ref = sprite.as_ref().unwrap();
            let resolved_shape = sprite_collider_resolved
                .as_ref()
                .map(|(sh, _)| ShapeSource2d::Inline(sh.clone()))
                .unwrap_or_else(|| collider.resolve_shape_and_pose(Some(spr_ref), scale_xy).0);
            let shape_label = match &resolved_shape {
                ShapeSource2d::Inline(Shape2d::Box { .. }) => "Box".to_string(),
                ShapeSource2d::Inline(Shape2d::Circle(_)) => "Circle".to_string(),
                ShapeSource2d::Inline(Shape2d::Capsule(_)) => "Capsule".to_string(),
                ShapeSource2d::Inline(Shape2d::ConvexPolygon(poly)) => {
                    format!("Convex Hull, {} verts", poly.vertices().len())
                }
                _ => "Shape".to_string(),
            };
            // Fit mode selector chips: Auto / Box / Capsule / Convex Hull
            let mut fit_row = div().flex().flex_wrap().items_center().gap(px(4.0)).child(
                div()
                    .text_size(px(11.0))
                    .text_color(rgb(0x94a3b8))
                    .child("Fit"),
            );
            let fit_options: &[(&str, &str, SpriteColliderFit)] = if spr_ref.svg.is_some() {
                &[
                    ("col2d-fit-auto", "Auto", SpriteColliderFit::Auto),
                    ("col2d-fit-box", "Box", SpriteColliderFit::Box),
                    ("col2d-fit-capsule", "Capsule", SpriteColliderFit::Capsule),
                    (
                        "col2d-fit-hull",
                        "Convex Hull",
                        SpriteColliderFit::ConvexHull,
                    ),
                ]
            } else {
                &[
                    ("col2d-fit-auto", "Auto", SpriteColliderFit::Auto),
                    ("col2d-fit-box", "Box", SpriteColliderFit::Box),
                    ("col2d-fit-capsule", "Capsule", SpriteColliderFit::Capsule),
                ]
            };
            for &(chip_id, label, fit_val) in fit_options {
                let c_fit = collider.clone();
                fit_row = fit_row.child(small_chip(
                    chip_id,
                    label,
                    collider.match_sprite_fit == fit_val,
                    cx.listener(move |this, _, _, cx| {
                        if c_fit.match_sprite_fit == fit_val {
                            return;
                        }
                        let mut next = c_fit.clone();
                        next.match_sprite_fit = fit_val;
                        this.run_cmd(edit_cmd(&c_fit, next), cx);
                    }),
                ));
            }
            card = card.child(fit_row);

            let c_bake = collider.clone();
            let spr_bake = spr_ref.clone();
            let resolved_bake = sprite_collider_resolved.clone();
            card = card.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child(format!("Following Sprite ({shape_label})")),
                    )
                    .child(small_chip(
                        "col2d-bake-custom",
                        "Bake to Custom",
                        false,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = c_bake.clone();
                            let (baked_shape, baked_pose) =
                                if let Some((ref sh, sp)) = resolved_bake {
                                    (
                                        ShapeSource2d::Inline(sh.clone()),
                                        next.local_pose.compose(sp),
                                    )
                                } else {
                                    next.resolve_shape_and_pose(Some(&spr_bake), scale_xy)
                                };
                            next.shape = baked_shape;
                            next.local_pose = baked_pose;
                            next.match_sprite = false;
                            this.run_cmd(edit_cmd(&c_bake, next), cx);
                        }),
                    )),
            );
        } else {
            // Shape selector chips: Box / Circle / Capsule / HalfSpace (+ one-shot Match Sprite)
            let (is_box, is_circle, is_capsule, is_half_space) = match &collider.shape {
                ShapeSource2d::Inline(Shape2d::Box { .. }) => (true, false, false, false),
                ShapeSource2d::Inline(Shape2d::Circle(_)) => (false, true, false, false),
                ShapeSource2d::Inline(Shape2d::Capsule(_)) => (false, false, true, false),
                ShapeSource2d::Inline(Shape2d::HalfSpace(_)) => (false, false, false, true),
                _ => (false, false, false, false),
            };
            let c_box = collider.clone();
            let c_cir = collider.clone();
            let c_cap = collider.clone();
            let c_hs = collider.clone();
            let mut shape_row = div()
                .flex()
                .flex_wrap()
                .gap(px(4.0))
                .child(small_chip(
                    "col2d-shape-box",
                    "Box",
                    is_box,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c_box.clone();
                        next.shape =
                            ShapeSource2d::Inline(Shape2d::box_half_extents(Vec2::splat(0.5)));
                        this.run_cmd(edit_cmd(&c_box, next), cx);
                    }),
                ))
                .child(small_chip(
                    "col2d-shape-circle",
                    "Circle",
                    is_circle,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c_cir.clone();
                        next.shape = ShapeSource2d::Inline(Shape2d::circle(0.5));
                        this.run_cmd(edit_cmd(&c_cir, next), cx);
                    }),
                ))
                .child(small_chip(
                    "col2d-shape-capsule",
                    "Capsule",
                    is_capsule,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c_cap.clone();
                        next.shape = ShapeSource2d::Inline(Shape2d::capsule(0.5, 0.25));
                        this.run_cmd(edit_cmd(&c_cap, next), cx);
                    }),
                ))
                .child(small_chip(
                    "col2d-shape-half-space",
                    "HalfSpace",
                    is_half_space,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c_hs.clone();
                        if let Some(hs) = Shape2d::half_space(Vec2::Y) {
                            next.shape = ShapeSource2d::Inline(hs);
                            this.run_cmd(edit_cmd(&c_hs, next), cx);
                        }
                    }),
                ));
            if let Some(ref spr) = sprite {
                let c_match = collider.clone();
                let spr_match = spr.clone();
                let resolved_match = sprite_collider_resolved.clone();
                shape_row = shape_row.child(small_chip(
                    "col2d-preset-match-sprite",
                    "Match Sprite",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c_match.clone();
                        let (matched_shape, matched_pose) =
                            if let Some((ref sh, sp)) = resolved_match {
                                (sh.clone(), sp)
                            } else {
                                Collider2d::shape_from_sprite(&spr_match, scale_xy)
                            };
                        next.shape = ShapeSource2d::Inline(matched_shape);
                        next.local_pose = matched_pose;
                        next.match_sprite = false;
                        this.run_cmd(edit_cmd(&c_match, next), cx);
                    }),
                ));
            }
            card = card.child(shape_row);

            // Shape dimension steppers
            match &collider.shape {
            ShapeSource2d::Inline(Shape2d::Box { half_extents }) => {
                let he = *half_extents;
                let (c1, c2, c3) = (collider.clone(), collider.clone(), collider.clone());
                let (c4, c5, c6) = (collider.clone(), collider.clone(), collider.clone());
                card = card
                    .child(self.float_stepper_row(
                        "col2d-he-x",
                        "Half W",
                        entity,
                        he.x,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = c1.clone();
                            next.shape = ShapeSource2d::Inline(Shape2d::box_half_extents(
                                Vec2::new((he.x - 0.1).max(0.01), he.y),
                            ));
                            this.run_cmd(edit_cmd(&c1, next), cx);
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = c2.clone();
                            next.shape = ShapeSource2d::Inline(Shape2d::box_half_extents(
                                Vec2::new(he.x + 0.1, he.y),
                            ));
                            this.run_cmd(edit_cmd(&c2, next), cx);
                        }),
                        move |this, val, cx| {
                            let mut next = c3.clone();
                            next.shape = ShapeSource2d::Inline(Shape2d::box_half_extents(
                                Vec2::new(val.max(0.01), he.y),
                            ));
                            this.run_cmd(edit_cmd(&c3, next), cx);
                        },
                        cx,
                    ))
                    .child(self.float_stepper_row(
                        "col2d-he-y",
                        "Half H",
                        entity,
                        he.y,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = c4.clone();
                            next.shape = ShapeSource2d::Inline(Shape2d::box_half_extents(
                                Vec2::new(he.x, (he.y - 0.1).max(0.01)),
                            ));
                            this.run_cmd(edit_cmd(&c4, next), cx);
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = c5.clone();
                            next.shape = ShapeSource2d::Inline(Shape2d::box_half_extents(
                                Vec2::new(he.x, he.y + 0.1),
                            ));
                            this.run_cmd(edit_cmd(&c5, next), cx);
                        }),
                        move |this, val, cx| {
                            let mut next = c6.clone();
                            next.shape = ShapeSource2d::Inline(Shape2d::box_half_extents(
                                Vec2::new(he.x, val.max(0.01)),
                            ));
                            this.run_cmd(edit_cmd(&c6, next), cx);
                        },
                        cx,
                    ));
            }
            ShapeSource2d::Inline(Shape2d::Circle(circle)) => {
                let r = circle.radius;
                let (c1, c2, c3) = (collider.clone(), collider.clone(), collider.clone());
                card = card.child(self.float_stepper_row(
                    "col2d-radius",
                    "Radius",
                    entity,
                    r,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c1.clone();
                        next.shape = ShapeSource2d::Inline(Shape2d::circle((r - 0.1).max(0.01)));
                        this.run_cmd(edit_cmd(&c1, next), cx);
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c2.clone();
                        next.shape = ShapeSource2d::Inline(Shape2d::circle(r + 0.1));
                        this.run_cmd(edit_cmd(&c2, next), cx);
                    }),
                    move |this, val, cx| {
                        let mut next = c3.clone();
                        next.shape = ShapeSource2d::Inline(Shape2d::circle(val.max(0.01)));
                        this.run_cmd(edit_cmd(&c3, next), cx);
                    },
                    cx,
                ));
            }
            ShapeSource2d::Inline(Shape2d::Capsule(cap)) => {
                let (hh, r) = (cap.half_height, cap.radius);
                let (c1, c2, c3) = (collider.clone(), collider.clone(), collider.clone());
                let (c4, c5, c6) = (collider.clone(), collider.clone(), collider.clone());
                card = card
                    .child(self.float_stepper_row(
                        "col2d-cap-hh",
                        "Half H",
                        entity,
                        hh,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = c1.clone();
                            next.shape =
                                ShapeSource2d::Inline(Shape2d::capsule((hh - 0.1).max(0.0), r));
                            this.run_cmd(edit_cmd(&c1, next), cx);
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = c2.clone();
                            next.shape = ShapeSource2d::Inline(Shape2d::capsule(hh + 0.1, r));
                            this.run_cmd(edit_cmd(&c2, next), cx);
                        }),
                        move |this, val, cx| {
                            let mut next = c3.clone();
                            next.shape = ShapeSource2d::Inline(Shape2d::capsule(val.max(0.0), r));
                            this.run_cmd(edit_cmd(&c3, next), cx);
                        },
                        cx,
                    ))
                    .child(self.float_stepper_row(
                        "col2d-cap-r",
                        "Radius",
                        entity,
                        r,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = c4.clone();
                            next.shape =
                                ShapeSource2d::Inline(Shape2d::capsule(hh, (r - 0.05).max(0.01)));
                            this.run_cmd(edit_cmd(&c4, next), cx);
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = c5.clone();
                            next.shape = ShapeSource2d::Inline(Shape2d::capsule(hh, r + 0.05));
                            this.run_cmd(edit_cmd(&c5, next), cx);
                        }),
                        move |this, val, cx| {
                            let mut next = c6.clone();
                            next.shape = ShapeSource2d::Inline(Shape2d::capsule(hh, val.max(0.01)));
                            this.run_cmd(edit_cmd(&c6, next), cx);
                        },
                        cx,
                    ));
            }
            ShapeSource2d::Inline(Shape2d::HalfSpace(hs)) => {
                let n = hs.normal;
                let (c1, c2, c3) = (collider.clone(), collider.clone(), collider.clone());
                let (c4, c5, c6) = (collider.clone(), collider.clone(), collider.clone());
                let c_flip = collider.clone();
                let (p_kill, p_ceil, p_px, p_nx) = (
                    collider.clone(),
                    collider.clone(),
                    collider.clone(),
                    collider.clone(),
                );
                card = card
                    .child(self.float_stepper_row(
                        "col2d-hs-nx",
                        "Normal X",
                        entity,
                        n.x,
                        cx.listener(move |this, _, _, cx| {
                            if let Some(next) =
                                half_space_normal_edit_2d(&c1, Vec2::new(n.x - 0.1, n.y))
                            {
                                this.run_cmd(edit_cmd(&c1, next), cx);
                            }
                        }),
                        cx.listener(move |this, _, _, cx| {
                            if let Some(next) =
                                half_space_normal_edit_2d(&c2, Vec2::new(n.x + 0.1, n.y))
                            {
                                this.run_cmd(edit_cmd(&c2, next), cx);
                            }
                        }),
                        move |this, val, cx| {
                            if let Some(next) =
                                half_space_normal_edit_2d(&c3, Vec2::new(val, n.y))
                            {
                                this.run_cmd(edit_cmd(&c3, next), cx);
                            }
                        },
                        cx,
                    ))
                    .child(self.float_stepper_row(
                        "col2d-hs-ny",
                        "Normal Y",
                        entity,
                        n.y,
                        cx.listener(move |this, _, _, cx| {
                            if let Some(next) =
                                half_space_normal_edit_2d(&c4, Vec2::new(n.x, n.y - 0.1))
                            {
                                this.run_cmd(edit_cmd(&c4, next), cx);
                            }
                        }),
                        cx.listener(move |this, _, _, cx| {
                            if let Some(next) =
                                half_space_normal_edit_2d(&c5, Vec2::new(n.x, n.y + 0.1))
                            {
                                this.run_cmd(edit_cmd(&c5, next), cx);
                            }
                        }),
                        move |this, val, cx| {
                            if let Some(next) =
                                half_space_normal_edit_2d(&c6, Vec2::new(n.x, val))
                            {
                                this.run_cmd(edit_cmd(&c6, next), cx);
                            }
                        },
                        cx,
                    ))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .text_color(rgb(0x94a3b8))
                                    .child(active_side_label_2d(n)),
                            )
                            .child(small_chip(
                                "col2d-hs-flip",
                                "Flip Normal",
                                false,
                                cx.listener(move |this, _, _, cx| {
                                    if let Some(next) = flip_half_space_normal_2d(&c_flip) {
                                        this.run_cmd(edit_cmd(&c_flip, next), cx);
                                    }
                                }),
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(px(4.0))
                            .child(small_chip(
                                "col2d-hs-preset-kill",
                                "Kill Plane (Y)",
                                false,
                                cx.listener(move |this, _, _, cx| {
                                    let next = apply_half_space_preset_2d(&p_kill, Vec2::Y);
                                    this.run_cmd(edit_cmd(&p_kill, next), cx);
                                }),
                            ))
                            .child(small_chip(
                                "col2d-hs-preset-ceil",
                                "Ceiling (-Y)",
                                false,
                                cx.listener(move |this, _, _, cx| {
                                    let next = apply_half_space_preset_2d(&p_ceil, Vec2::NEG_Y);
                                    this.run_cmd(edit_cmd(&p_ceil, next), cx);
                                }),
                            ))
                            .child(small_chip(
                                "col2d-hs-preset-px",
                                "Trigger (+X)",
                                false,
                                cx.listener(move |this, _, _, cx| {
                                    let next = apply_half_space_preset_2d(&p_px, Vec2::NEG_X);
                                    this.run_cmd(edit_cmd(&p_px, next), cx);
                                }),
                            ))
                            .child(small_chip(
                                "col2d-hs-preset-nx",
                                "Trigger (-X)",
                                false,
                                cx.listener(move |this, _, _, cx| {
                                    let next = apply_half_space_preset_2d(&p_nx, Vec2::X);
                                    this.run_cmd(edit_cmd(&p_nx, next), cx);
                                }),
                            )),
                    );
            }
                ShapeSource2d::Inline(Shape2d::ConvexPolygon(poly)) => {
                    card = card.child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child(format!("Convex Polygon ({} verts)", poly.vertices().len())),
                    );
                }
                _ => {}
            }
        }

        // Local offset X/Y
        let off = collider.local_pose.translation;
        let (ox1, ox2, ox3) = (collider.clone(), collider.clone(), collider.clone());
        let (oy1, oy2, oy3) = (collider.clone(), collider.clone(), collider.clone());
        card = card
            .child(self.float_stepper_row(
                "col2d-off-x",
                "Offset X",
                entity,
                off.x,
                cx.listener(move |this, _, _, cx| {
                    let mut next = ox1.clone();
                    next.local_pose.translation.x -= 0.1;
                    this.run_cmd(edit_cmd(&ox1, next), cx);
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = ox2.clone();
                    next.local_pose.translation.x += 0.1;
                    this.run_cmd(edit_cmd(&ox2, next), cx);
                }),
                move |this, val, cx| {
                    let mut next = ox3.clone();
                    next.local_pose.translation.x = val;
                    this.run_cmd(edit_cmd(&ox3, next), cx);
                },
                cx,
            ))
            .child(self.float_stepper_row(
                "col2d-off-y",
                "Offset Y",
                entity,
                off.y,
                cx.listener(move |this, _, _, cx| {
                    let mut next = oy1.clone();
                    next.local_pose.translation.y -= 0.1;
                    this.run_cmd(edit_cmd(&oy1, next), cx);
                }),
                cx.listener(move |this, _, _, cx| {
                    let mut next = oy2.clone();
                    next.local_pose.translation.y += 0.1;
                    this.run_cmd(edit_cmd(&oy2, next), cx);
                }),
                move |this, val, cx| {
                    let mut next = oy3.clone();
                    next.local_pose.translation.y = val;
                    this.run_cmd(edit_cmd(&oy3, next), cx);
                },
                cx,
            ));

        card.into_any_element()
    }

    fn render_collider_3d_card(
        &self,
        entity: Entity,
        collider: Collider3d,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("Collider3d");
        let c_remove = collider.clone();
        let mut card = section_card(
            "col3d-toggle",
            "Collider3d",
            collapsed,
            Some(
                small_chip(
                    "col3d-remove",
                    "Remove",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::new(entity, Some(c_remove.clone()), None)
                                    .with_label("Remove Collider3d"),
                            ),
                            cx,
                        );
                    }),
                )
                .into_any_element(),
            ),
            cx.listener(|this, _, _, cx| {
                this.toggle_component_collapsed("Collider3d", cx);
            }),
        );
        if collapsed {
            return card.into_any_element();
        }

        let edit_cmd = move |prev: &Collider3d, next: Collider3d| -> Box<dyn EditorCommand> {
            Box::new(
                SetComponentCommand::new(entity, Some(prev.clone()), Some(next))
                    .with_label("Edit Collider3d"),
            )
        };

        let c_en = collider.clone();
        let c_mob = collider.clone();
        let c_role = collider.clone();
        let c_ow = collider.clone();
        card = card.child(
            div()
                .flex()
                .flex_wrap()
                .gap(px(4.0))
                .child(small_chip(
                    "col3d-enabled",
                    if collider.enabled { "Enabled" } else { "Disabled" },
                    collider.enabled,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c_en.clone();
                        next.enabled = !next.enabled;
                        this.run_cmd(edit_cmd(&c_en, next), cx);
                    }),
                ))
                .child(small_chip(
                    "col3d-mobility",
                    match collider.mobility {
                        ColliderMobility::Static => "Static",
                        ColliderMobility::Kinematic => "Kinematic",
                    },
                    collider.mobility == ColliderMobility::Kinematic,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c_mob.clone();
                        next.mobility = match next.mobility {
                            ColliderMobility::Static => ColliderMobility::Kinematic,
                            ColliderMobility::Kinematic => ColliderMobility::Static,
                        };
                        this.run_cmd(edit_cmd(&c_mob, next), cx);
                    }),
                ))
                .child(small_chip(
                    "col3d-role",
                    match collider.role {
                        ColliderRole::Solid => "Solid",
                        ColliderRole::Sensor => "Sensor",
                    },
                    collider.role == ColliderRole::Sensor,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c_role.clone();
                        next.role = match next.role {
                            ColliderRole::Solid => ColliderRole::Sensor,
                            ColliderRole::Sensor => ColliderRole::Solid,
                        };
                        this.run_cmd(edit_cmd(&c_role, next), cx);
                    }),
                ))
                .child(small_chip(
                    "col3d-oneway",
                    "One-Way",
                    collider.one_way.is_some(),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c_ow.clone();
                        next.one_way = if next.one_way.is_some() {
                            None
                        } else {
                            Some(OneWayPolicy3d::UP)
                        };
                        this.run_cmd(edit_cmd(&c_ow, next), cx);
                    }),
                )),
        );

        let (is_box, is_sphere, is_capsule, is_half_space) = match &collider.shape {
            ShapeSource3d::Inline(Shape3d::Box { .. }) => (true, false, false, false),
            ShapeSource3d::Inline(Shape3d::Sphere(_)) => (false, true, false, false),
            ShapeSource3d::Inline(Shape3d::Capsule(_)) => (false, false, true, false),
            ShapeSource3d::Inline(Shape3d::HalfSpace(_)) => (false, false, false, true),
            _ => (false, false, false, false),
        };
        let c_box = collider.clone();
        let c_sph = collider.clone();
        let c_cap = collider.clone();
        let c_hs = collider.clone();
        card = card.child(
            div()
                .flex()
                .flex_wrap()
                .gap(px(4.0))
                .child(small_chip(
                    "col3d-shape-box",
                    "Box",
                    is_box,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c_box.clone();
                        next.shape = ShapeSource3d::Inline(Shape3d::box_half_extents(Vec3::splat(0.5)));
                        this.run_cmd(edit_cmd(&c_box, next), cx);
                    }),
                ))
                .child(small_chip(
                    "col3d-shape-sphere",
                    "Sphere",
                    is_sphere,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c_sph.clone();
                        next.shape = ShapeSource3d::Inline(Shape3d::sphere(0.5));
                        this.run_cmd(edit_cmd(&c_sph, next), cx);
                    }),
                ))
                .child(small_chip(
                    "col3d-shape-capsule",
                    "Capsule",
                    is_capsule,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c_cap.clone();
                        next.shape = ShapeSource3d::Inline(Shape3d::capsule(0.5, 0.35));
                        this.run_cmd(edit_cmd(&c_cap, next), cx);
                    }),
                ))
                .child(small_chip(
                    "col3d-shape-half-space",
                    "HalfSpace",
                    is_half_space,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c_hs.clone();
                        if let Some(hs) = Shape3d::half_space(Vec3::Y) {
                            next.shape = ShapeSource3d::Inline(hs);
                            this.run_cmd(edit_cmd(&c_hs, next), cx);
                        }
                    }),
                )),
        );

        match &collider.shape {
            ShapeSource3d::Inline(Shape3d::Box { half_extents }) => {
                let he = *half_extents;
                let (cx1, cx2, cx3) = (collider.clone(), collider.clone(), collider.clone());
                let (cy1, cy2, cy3) = (collider.clone(), collider.clone(), collider.clone());
                let (cz1, cz2, cz3) = (collider.clone(), collider.clone(), collider.clone());
                card = card
                    .child(self.float_stepper_row(
                        "col3d-he-x",
                        "Half X",
                        entity,
                        he.x,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = cx1.clone();
                            next.shape = ShapeSource3d::Inline(Shape3d::box_half_extents(
                                Vec3::new((he.x - 0.1).max(0.01), he.y, he.z),
                            ));
                            this.run_cmd(edit_cmd(&cx1, next), cx);
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = cx2.clone();
                            next.shape = ShapeSource3d::Inline(Shape3d::box_half_extents(
                                Vec3::new(he.x + 0.1, he.y, he.z),
                            ));
                            this.run_cmd(edit_cmd(&cx2, next), cx);
                        }),
                        move |this, val, cx| {
                            let mut next = cx3.clone();
                            next.shape = ShapeSource3d::Inline(Shape3d::box_half_extents(
                                Vec3::new(val.max(0.01), he.y, he.z),
                            ));
                            this.run_cmd(edit_cmd(&cx3, next), cx);
                        },
                        cx,
                    ))
                    .child(self.float_stepper_row(
                        "col3d-he-y",
                        "Half Y",
                        entity,
                        he.y,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = cy1.clone();
                            next.shape = ShapeSource3d::Inline(Shape3d::box_half_extents(
                                Vec3::new(he.x, (he.y - 0.1).max(0.01), he.z),
                            ));
                            this.run_cmd(edit_cmd(&cy1, next), cx);
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = cy2.clone();
                            next.shape = ShapeSource3d::Inline(Shape3d::box_half_extents(
                                Vec3::new(he.x, he.y + 0.1, he.z),
                            ));
                            this.run_cmd(edit_cmd(&cy2, next), cx);
                        }),
                        move |this, val, cx| {
                            let mut next = cy3.clone();
                            next.shape = ShapeSource3d::Inline(Shape3d::box_half_extents(
                                Vec3::new(he.x, val.max(0.01), he.z),
                            ));
                            this.run_cmd(edit_cmd(&cy3, next), cx);
                        },
                        cx,
                    ))
                    .child(self.float_stepper_row(
                        "col3d-he-z",
                        "Half Z",
                        entity,
                        he.z,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = cz1.clone();
                            next.shape = ShapeSource3d::Inline(Shape3d::box_half_extents(
                                Vec3::new(he.x, he.y, (he.z - 0.1).max(0.01)),
                            ));
                            this.run_cmd(edit_cmd(&cz1, next), cx);
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = cz2.clone();
                            next.shape = ShapeSource3d::Inline(Shape3d::box_half_extents(
                                Vec3::new(he.x, he.y, he.z + 0.1),
                            ));
                            this.run_cmd(edit_cmd(&cz2, next), cx);
                        }),
                        move |this, val, cx| {
                            let mut next = cz3.clone();
                            next.shape = ShapeSource3d::Inline(Shape3d::box_half_extents(
                                Vec3::new(he.x, he.y, val.max(0.01)),
                            ));
                            this.run_cmd(edit_cmd(&cz3, next), cx);
                        },
                        cx,
                    ));
            }
            ShapeSource3d::Inline(Shape3d::Sphere(sphere)) => {
                let r = sphere.radius;
                let (c1, c2, c3) = (collider.clone(), collider.clone(), collider.clone());
                card = card.child(self.float_stepper_row(
                    "col3d-radius",
                    "Radius",
                    entity,
                    r,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c1.clone();
                        next.shape = ShapeSource3d::Inline(Shape3d::sphere((r - 0.1).max(0.01)));
                        this.run_cmd(edit_cmd(&c1, next), cx);
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = c2.clone();
                        next.shape = ShapeSource3d::Inline(Shape3d::sphere(r + 0.1));
                        this.run_cmd(edit_cmd(&c2, next), cx);
                    }),
                    move |this, val, cx| {
                        let mut next = c3.clone();
                        next.shape = ShapeSource3d::Inline(Shape3d::sphere(val.max(0.01)));
                        this.run_cmd(edit_cmd(&c3, next), cx);
                    },
                    cx,
                ));
            }
            ShapeSource3d::Inline(Shape3d::Capsule(cap)) => {
                let (hh, r) = (cap.half_height, cap.radius);
                let (c1, c2, c3) = (collider.clone(), collider.clone(), collider.clone());
                let (c4, c5, c6) = (collider.clone(), collider.clone(), collider.clone());
                card = card
                    .child(self.float_stepper_row(
                        "col3d-cap-hh",
                        "Half H",
                        entity,
                        hh,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = c1.clone();
                            next.shape =
                                ShapeSource3d::Inline(Shape3d::capsule((hh - 0.1).max(0.0), r));
                            this.run_cmd(edit_cmd(&c1, next), cx);
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = c2.clone();
                            next.shape = ShapeSource3d::Inline(Shape3d::capsule(hh + 0.1, r));
                            this.run_cmd(edit_cmd(&c2, next), cx);
                        }),
                        move |this, val, cx| {
                            let mut next = c3.clone();
                            next.shape = ShapeSource3d::Inline(Shape3d::capsule(val.max(0.0), r));
                            this.run_cmd(edit_cmd(&c3, next), cx);
                        },
                        cx,
                    ))
                    .child(self.float_stepper_row(
                        "col3d-cap-r",
                        "Radius",
                        entity,
                        r,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = c4.clone();
                            next.shape =
                                ShapeSource3d::Inline(Shape3d::capsule(hh, (r - 0.05).max(0.01)));
                            this.run_cmd(edit_cmd(&c4, next), cx);
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = c5.clone();
                            next.shape = ShapeSource3d::Inline(Shape3d::capsule(hh, r + 0.05));
                            this.run_cmd(edit_cmd(&c5, next), cx);
                        }),
                        move |this, val, cx| {
                            let mut next = c6.clone();
                            next.shape = ShapeSource3d::Inline(Shape3d::capsule(hh, val.max(0.01)));
                            this.run_cmd(edit_cmd(&c6, next), cx);
                        },
                        cx,
                    ));
            }
            ShapeSource3d::Inline(Shape3d::HalfSpace(hs)) => {
                let n = hs.normal;
                let (cx1, cx2, cx3) = (collider.clone(), collider.clone(), collider.clone());
                let (cy1, cy2, cy3) = (collider.clone(), collider.clone(), collider.clone());
                let (cz1, cz2, cz3) = (collider.clone(), collider.clone(), collider.clone());
                let c_flip = collider.clone();
                let (p_kill, p_px, p_nx, p_pz, p_nz) = (
                    collider.clone(),
                    collider.clone(),
                    collider.clone(),
                    collider.clone(),
                    collider.clone(),
                );
                card = card
                    .child(self.float_stepper_row(
                        "col3d-hs-nx",
                        "Normal X",
                        entity,
                        n.x,
                        cx.listener(move |this, _, _, cx| {
                            if let Some(next) =
                                half_space_normal_edit_3d(&cx1, Vec3::new(n.x - 0.1, n.y, n.z))
                            {
                                this.run_cmd(edit_cmd(&cx1, next), cx);
                            }
                        }),
                        cx.listener(move |this, _, _, cx| {
                            if let Some(next) =
                                half_space_normal_edit_3d(&cx2, Vec3::new(n.x + 0.1, n.y, n.z))
                            {
                                this.run_cmd(edit_cmd(&cx2, next), cx);
                            }
                        }),
                        move |this, val, cx| {
                            if let Some(next) =
                                half_space_normal_edit_3d(&cx3, Vec3::new(val, n.y, n.z))
                            {
                                this.run_cmd(edit_cmd(&cx3, next), cx);
                            }
                        },
                        cx,
                    ))
                    .child(self.float_stepper_row(
                        "col3d-hs-ny",
                        "Normal Y",
                        entity,
                        n.y,
                        cx.listener(move |this, _, _, cx| {
                            if let Some(next) =
                                half_space_normal_edit_3d(&cy1, Vec3::new(n.x, n.y - 0.1, n.z))
                            {
                                this.run_cmd(edit_cmd(&cy1, next), cx);
                            }
                        }),
                        cx.listener(move |this, _, _, cx| {
                            if let Some(next) =
                                half_space_normal_edit_3d(&cy2, Vec3::new(n.x, n.y + 0.1, n.z))
                            {
                                this.run_cmd(edit_cmd(&cy2, next), cx);
                            }
                        }),
                        move |this, val, cx| {
                            if let Some(next) =
                                half_space_normal_edit_3d(&cy3, Vec3::new(n.x, val, n.z))
                            {
                                this.run_cmd(edit_cmd(&cy3, next), cx);
                            }
                        },
                        cx,
                    ))
                    .child(self.float_stepper_row(
                        "col3d-hs-nz",
                        "Normal Z",
                        entity,
                        n.z,
                        cx.listener(move |this, _, _, cx| {
                            if let Some(next) =
                                half_space_normal_edit_3d(&cz1, Vec3::new(n.x, n.y, n.z - 0.1))
                            {
                                this.run_cmd(edit_cmd(&cz1, next), cx);
                            }
                        }),
                        cx.listener(move |this, _, _, cx| {
                            if let Some(next) =
                                half_space_normal_edit_3d(&cz2, Vec3::new(n.x, n.y, n.z + 0.1))
                            {
                                this.run_cmd(edit_cmd(&cz2, next), cx);
                            }
                        }),
                        move |this, val, cx| {
                            if let Some(next) =
                                half_space_normal_edit_3d(&cz3, Vec3::new(n.x, n.y, val))
                            {
                                this.run_cmd(edit_cmd(&cz3, next), cx);
                            }
                        },
                        cx,
                    ))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .text_color(rgb(0x94a3b8))
                                    .child(active_side_label_3d(n)),
                            )
                            .child(small_chip(
                                "col3d-hs-flip",
                                "Flip Normal",
                                false,
                                cx.listener(move |this, _, _, cx| {
                                    if let Some(next) = flip_half_space_normal_3d(&c_flip) {
                                        this.run_cmd(edit_cmd(&c_flip, next), cx);
                                    }
                                }),
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(px(4.0))
                            .child(small_chip(
                                "col3d-hs-preset-kill",
                                "Kill Plane (Y)",
                                false,
                                cx.listener(move |this, _, _, cx| {
                                    let next = apply_half_space_preset_3d(&p_kill, Vec3::Y);
                                    this.run_cmd(edit_cmd(&p_kill, next), cx);
                                }),
                            ))
                            .child(small_chip(
                                "col3d-hs-preset-px",
                                "Trigger (+X)",
                                false,
                                cx.listener(move |this, _, _, cx| {
                                    let next = apply_half_space_preset_3d(&p_px, Vec3::NEG_X);
                                    this.run_cmd(edit_cmd(&p_px, next), cx);
                                }),
                            ))
                            .child(small_chip(
                                "col3d-hs-preset-nx",
                                "Trigger (-X)",
                                false,
                                cx.listener(move |this, _, _, cx| {
                                    let next = apply_half_space_preset_3d(&p_nx, Vec3::X);
                                    this.run_cmd(edit_cmd(&p_nx, next), cx);
                                }),
                            ))
                            .child(small_chip(
                                "col3d-hs-preset-pz",
                                "Trigger (+Z)",
                                false,
                                cx.listener(move |this, _, _, cx| {
                                    let next = apply_half_space_preset_3d(&p_pz, Vec3::NEG_Z);
                                    this.run_cmd(edit_cmd(&p_pz, next), cx);
                                }),
                            ))
                            .child(small_chip(
                                "col3d-hs-preset-nz",
                                "Trigger (-Z)",
                                false,
                                cx.listener(move |this, _, _, cx| {
                                    let next = apply_half_space_preset_3d(&p_nz, Vec3::Z);
                                    this.run_cmd(edit_cmd(&p_nz, next), cx);
                                }),
                            )),
                    );
            }
            _ => {}
        }

        card.into_any_element()
    }

    fn render_light_occluder_2d_card(
        &self,
        entity: Entity,
        occluder: LightOccluder2d,
        sprite_info: Option<(SpriteShape, Vec2, Vec2)>,
        sprite_occluder_segments: Option<Vec<[Vec2; 2]>>,
        is_animated_svg: bool,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("LightOccluder2d");
        let resolved_sprite_segments: Option<Vec<[Vec2; 2]>> =
            sprite_occluder_segments.or_else(|| {
                sprite_info.map(|(shape, size, anchor)| {
                    LightOccluder2d::from_sprite_shape(shape, size, anchor).segments
                })
            });
        let is_standalone_svg = sprite_info.is_none() && resolved_sprite_segments.is_some();
        let following_sprite = occluder.match_sprite && resolved_sprite_segments.is_some();
        let o_remove = occluder.clone();
        let o_toggle = occluder.clone();
        let o_follow = occluder.clone();
        let o_bake = occluder.clone();
        let o_rect = occluder.clone();
        let o_match = occluder.clone();
        let o_seg = occluder.clone();
        let o_clear = occluder.clone();
        let o_flip = occluder.clone();
        let o_cull = occluder.clone();
        let o_layers = occluder.clone();
        let o_group = occluder.clone();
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
        let mut top_row = div().flex().flex_wrap().gap(px(4.0)).child(small_chip(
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
                        SetComponentCommand::new(entity, Some(o_toggle.clone()), Some(next))
                            .with_label("Edit LightOccluder2d"),
                    ),
                    cx,
                );
            }),
        ));

        if let Some(follow_segments) = resolved_sprite_segments.clone() {
            let follow_label = if is_standalone_svg {
                "Follow SVG"
            } else {
                "Follow Sprite"
            };
            top_row = top_row.child(small_chip(
                "occ-follow-sprite",
                follow_label,
                occluder.match_sprite,
                cx.listener(move |this, _, _, cx| {
                    let mut next = o_follow.clone();
                    next.match_sprite = !next.match_sprite;
                    next.segments = follow_segments.clone();
                    this.run_cmd(
                        Box::new(
                            SetComponentCommand::new(entity, Some(o_follow.clone()), Some(next))
                                .with_label("Toggle LightOccluder2d Follow Sprite"),
                        ),
                        cx,
                    );
                }),
            ));
        }

        let o_self_shadow = occluder.clone();
        top_row = top_row.child(small_chip(
            "occ-self-shadow",
            "Self Shadow",
            occluder.self_shadow,
            cx.listener(move |this, _, _, cx| {
                let mut next = o_self_shadow.clone();
                next.self_shadow = !next.self_shadow;
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(o_self_shadow.clone()), Some(next))
                            .with_label("Toggle LightOccluder2d Self Shadow"),
                    ),
                    cx,
                );
            }),
        ));

        let o_cull_both = o_cull.clone();
        let o_cull_front = o_cull.clone();
        let o_cull_back = o_cull.clone();
        let cull_row = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(4.0))
            .child(div().text_xs().text_color(rgb(0x94a3b8)).child("Cull Mode"))
            .child(
                div()
                    .flex()
                    .gap(px(3.0))
                    .child(small_chip(
                        "occ-cull-both",
                        "Both",
                        occluder.cull_mode == ShadowCullMode2d::Both,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = o_cull_both.clone();
                            next.cull_mode = ShadowCullMode2d::Both;
                            this.run_cmd(
                                Box::new(
                                    SetComponentCommand::new(
                                        entity,
                                        Some(o_cull_both.clone()),
                                        Some(next),
                                    )
                                    .with_label("Set LightOccluder2d Cull Mode"),
                                ),
                                cx,
                            );
                        }),
                    ))
                    .child(small_chip(
                        "occ-cull-front",
                        "CullFront",
                        occluder.cull_mode == ShadowCullMode2d::CullFront,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = o_cull_front.clone();
                            next.cull_mode = ShadowCullMode2d::CullFront;
                            this.run_cmd(
                                Box::new(
                                    SetComponentCommand::new(
                                        entity,
                                        Some(o_cull_front.clone()),
                                        Some(next),
                                    )
                                    .with_label("Set LightOccluder2d Cull Mode"),
                                ),
                                cx,
                            );
                        }),
                    ))
                    .child(small_chip(
                        "occ-cull-back",
                        "CullBack",
                        occluder.cull_mode == ShadowCullMode2d::CullBack,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = o_cull_back.clone();
                            next.cull_mode = ShadowCullMode2d::CullBack;
                            this.run_cmd(
                                Box::new(
                                    SetComponentCommand::new(
                                        entity,
                                        Some(o_cull_back.clone()),
                                        Some(next),
                                    )
                                    .with_label("Set LightOccluder2d Cull Mode"),
                                ),
                                cx,
                            );
                        }),
                    )),
            );

        let layers_editor = self.render_layer_mask_editor(
            "occ-shadow-layers",
            "Shadow Layers",
            Some(entity),
            occluder.shadow_layers,
            Rc::new(move |this, next_layers, cx| {
                let mut next = o_layers.clone();
                next.shadow_layers = next_layers;
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(o_layers.clone()), Some(next))
                            .with_label("Edit LightOccluder2d Shadow Layers"),
                    ),
                    cx,
                );
            }),
            cx,
        );

        let o_group_dec = o_group.clone();
        let o_group_inc = o_group.clone();
        let group_row = self.int_stepper_row(
            "occ-shadow-group",
            "Shadow Group",
            entity,
            i64::from(occluder.shadow_group),
            cx.listener(move |this, _, _, cx| {
                let mut next = o_group_dec.clone();
                next.shadow_group = next.shadow_group.saturating_sub(1);
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(o_group_dec.clone()), Some(next))
                            .with_label("Edit LightOccluder2d Shadow Group"),
                    ),
                    cx,
                );
            }),
            cx.listener(move |this, _, _, cx| {
                let mut next = o_group_inc.clone();
                next.shadow_group = next.shadow_group.saturating_add(1);
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(o_group_inc.clone()), Some(next))
                            .with_label("Edit LightOccluder2d Shadow Group"),
                    ),
                    cx,
                );
            }),
            move |this, val, cx| {
                let mut next = o_group.clone();
                next.shadow_group = val.clamp(0, i64::from(u32::MAX)) as u32;
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(o_group.clone()), Some(next))
                            .with_label("Edit LightOccluder2d Shadow Group"),
                    ),
                    cx,
                );
            },
            cx,
        );

        if following_sprite {
            let bake_segments = resolved_sprite_segments.clone().unwrap_or_default();
            let resolved_len = bake_segments.len();
            let bake_label = if is_animated_svg {
                "Bake Static Pose"
            } else {
                "Bake to Custom"
            };
            top_row = top_row.child(small_chip(
                "occ-bake-custom",
                bake_label,
                false,
                cx.listener(move |this, _, _, cx| {
                    let next = LightOccluder2d {
                        segments: bake_segments.clone(),
                        enabled: o_bake.enabled,
                        match_sprite: false,
                        shadow_layers: o_bake.shadow_layers,
                        cull_mode: o_bake.cull_mode,
                        shadow_group: o_bake.shadow_group,
                        self_shadow: o_bake.self_shadow,
                    };
                    this.run_cmd(
                        Box::new(
                            SetComponentCommand::new(entity, Some(o_bake.clone()), Some(next))
                                .with_label("Bake LightOccluder2d to Custom"),
                        ),
                        cx,
                    );
                }),
            ));
            let status_text = if is_animated_svg {
                format!("Following Animated SVG ({resolved_len} segments — updates per frame)")
            } else if is_standalone_svg {
                format!("Following SVG ({resolved_len} segments)")
            } else {
                format!("Following Sprite ({resolved_len} segments)")
            };
            card = card
                .child(top_row)
                .child(cull_row)
                .child(layers_editor)
                .child(group_row)
                .child(div().text_xs().text_color(rgb(0x94a3b8)).child(status_text));
            if is_animated_svg {
                card = card.child(
                    div()
                        .text_xs()
                        .text_color(rgb(0xf5c451))
                        .bg(rgb(0x3a2a14))
                        .px(px(6.0))
                        .py(px(4.0))
                        .rounded(px(4.0))
                        .child("Baking writes static segments from the current preview pose and disables Follow Sprite, stopping per-frame animation tracking."),
                );
            }
            return card.into_any_element();
        }

        top_row = top_row
            .child(small_chip(
                "occ-preset-rect",
                "Rect",
                false,
                cx.listener(move |this, _, _, cx| {
                    let mut next = match sprite_info {
                        Some((_, size, anchor)) => LightOccluder2d::rect_with_anchor(size, anchor),
                        None => LightOccluder2d::rect(Vec2::ONE),
                    };
                    next.enabled = o_rect.enabled;
                    next.match_sprite = false;
                    next.shadow_layers = o_rect.shadow_layers;
                    next.cull_mode = o_rect.cull_mode;
                    next.shadow_group = o_rect.shadow_group;
                    next.self_shadow = o_rect.self_shadow;
                    this.run_cmd(
                        Box::new(
                            SetComponentCommand::new(entity, Some(o_rect.clone()), Some(next))
                                .with_label("Set LightOccluder2d Rect"),
                        ),
                        cx,
                    );
                }),
            ))
            .when_some(resolved_sprite_segments, |row, match_segments| {
                row.child(small_chip(
                    "occ-preset-match-sprite",
                    "Match Sprite",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        let next = LightOccluder2d {
                            segments: match_segments.clone(),
                            enabled: o_match.enabled,
                            match_sprite: false,
                            shadow_layers: o_match.shadow_layers,
                            cull_mode: o_match.cull_mode,
                            shadow_group: o_match.shadow_group,
                            self_shadow: o_match.self_shadow,
                        };
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::new(
                                    entity,
                                    Some(o_match.clone()),
                                    Some(next),
                                )
                                .with_label("Match LightOccluder2d to Sprite"),
                            ),
                            cx,
                        );
                    }),
                ))
            })
            .child(small_chip(
                "occ-preset-seg",
                "Segment",
                false,
                cx.listener(move |this, _, _, cx| {
                    let mut next =
                        LightOccluder2d::segment(Vec2::new(-0.5, 0.0), Vec2::new(0.5, 0.0));
                    next.enabled = o_seg.enabled;
                    next.match_sprite = false;
                    next.shadow_layers = o_seg.shadow_layers;
                    next.shadow_group = o_seg.shadow_group;
                    next.self_shadow = o_seg.self_shadow;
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
                "occ-flip-winding",
                "Flip Winding",
                false,
                cx.listener(move |this, _, _, cx| {
                    let mut next = o_flip.clone();
                    next.flip_winding();
                    this.run_cmd(
                        Box::new(
                            SetComponentCommand::new(entity, Some(o_flip.clone()), Some(next))
                                .with_label("Flip LightOccluder2d Winding"),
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
                    next.match_sprite = false;
                    this.run_cmd(
                        Box::new(
                            SetComponentCommand::new(entity, Some(o_clear.clone()), Some(next))
                                .with_label("Clear LightOccluder2d"),
                        ),
                        cx,
                    );
                }),
            ));

        card = card
            .child(top_row)
            .child(cull_row)
            .child(layers_editor)
            .child(group_row)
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
            let o_ax_set = occluder.clone();
            let o_ay_dec = occluder.clone();
            let o_ay_inc = occluder.clone();
            let o_ay_set = occluder.clone();
            let o_bx_dec = occluder.clone();
            let o_bx_inc = occluder.clone();
            let o_bx_set = occluder.clone();
            let o_by_dec = occluder.clone();
            let o_by_inc = occluder.clone();
            let o_by_set = occluder.clone();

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
                    .child(self.mini_float_row(
                        "occ-ax",
                        idx,
                        "A.x",
                        entity,
                        "ax",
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
                        move |this, val, cx| {
                            let mut next = o_ax_set.clone();
                            next.segments[idx][0].x = val;
                            this.run_cmd(
                                Box::new(SetComponentCommand::new(
                                    entity,
                                    Some(o_ax_set.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        },
                        cx,
                    ))
                    .child(self.mini_float_row(
                        "occ-ay",
                        idx,
                        "A.y",
                        entity,
                        "ay",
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
                        move |this, val, cx| {
                            let mut next = o_ay_set.clone();
                            next.segments[idx][0].y = val;
                            this.run_cmd(
                                Box::new(SetComponentCommand::new(
                                    entity,
                                    Some(o_ay_set.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        },
                        cx,
                    ))
                    .child(self.mini_float_row(
                        "occ-bx",
                        idx,
                        "B.x",
                        entity,
                        "bx",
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
                        move |this, val, cx| {
                            let mut next = o_bx_set.clone();
                            next.segments[idx][1].x = val;
                            this.run_cmd(
                                Box::new(SetComponentCommand::new(
                                    entity,
                                    Some(o_bx_set.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        },
                        cx,
                    ))
                    .child(self.mini_float_row(
                        "occ-by",
                        idx,
                        "B.y",
                        entity,
                        "by",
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
                        move |this, val, cx| {
                            let mut next = o_by_set.clone();
                            next.segments[idx][1].y = val;
                            this.run_cmd(
                                Box::new(SetComponentCommand::new(
                                    entity,
                                    Some(o_by_set.clone()),
                                    Some(next),
                                )),
                                cx,
                            );
                        },
                        cx,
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

    fn cached_svg_rig_candidates(&self, entity: Entity) -> (bool, Vec<SvgRigCandidate>) {
        let host = self.host.borrow();
        let entity_svg = host.entity_svg_path(entity);
        let has_entity_svg = entity_svg.is_some();
        let project_epoch = host.project_epoch();
        let now = Instant::now();

        if let Some(cache) = self.svg_rig_candidates_cache.borrow().as_ref()
            && cache.entity == entity
            && cache.entity_svg == entity_svg
            && cache.project_epoch == project_epoch
            && now.duration_since(cache.fetched_at) < SVG_RIG_CANDIDATES_CACHE_TTL
        {
            return (has_entity_svg, cache.candidates.clone());
        }

        let candidates = host.list_svg_rig_candidates(entity);
        *self.svg_rig_candidates_cache.borrow_mut() = Some(SvgRigCandidatesCache {
            entity,
            entity_svg,
            project_epoch,
            fetched_at: now,
            candidates: candidates.clone(),
        });
        (has_entity_svg, candidates)
    }

    fn render_svg_rig_card(
        &self,
        entity: Entity,
        rig: InspectedSvgRig,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("SvgRigInstance");
        let remove_inst = rig.instance.clone();
        let mut card = section_card(
            "svg-rig-toggle",
            "SvgRigInstance",
            collapsed,
            Some(
                small_chip(
                    "svg-rig-remove",
                    "Remove",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::<SvgRigInstance>::new(
                                    entity,
                                    Some(remove_inst.clone()),
                                    None,
                                )
                                .with_label("Remove SvgRigInstance"),
                            ),
                            cx,
                        );
                    }),
                )
                .into_any_element(),
            ),
            cx.listener(|this, _, _, cx| {
                this.toggle_component_collapsed("SvgRigInstance", cx);
            }),
        );
        if collapsed {
            return card.into_any_element();
        }

        let picker_open = self.svg_rig_picker_entity == Some(entity);
        let has_rig = rig.instance.rig.is_some() || rig.instance.inline_rig.is_some();
        let rig_display = rig.rig_path.clone().unwrap_or_else(|| {
            if rig.instance.inline_rig.is_some() {
                rig.rig_name
                    .clone()
                    .unwrap_or_else(|| "<inline rig>".to_string())
            } else {
                "None (.svgrig.ron / .postcard)".to_string()
            }
        });

        let mut rig_row = div()
            .flex()
            .items_center()
            .gap(px(4.0))
            .child(
                div()
                    .w(px(48.0))
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child("Rig"),
            )
            .child(
                div()
                    .id("svg-rig-picker-toggle")
                    .flex_1()
                    .min_w(px(0.0))
                    .px(px(6.0))
                    .py(px(3.0))
                    .rounded(px(4.0))
                    .bg(if picker_open {
                        rgb(0x1d4ed8)
                    } else {
                        rgb(0x1e293b)
                    })
                    .border_1()
                    .border_color(if picker_open {
                        rgb(0x3b82f6)
                    } else {
                        rgb(0x334155)
                    })
                    .text_xs()
                    .text_color(if has_rig {
                        rgb(0xe2e8f0)
                    } else {
                        rgb(0x94a3b8)
                    })
                    .overflow_hidden()
                    .cursor_pointer()
                    .hover(|s| s.bg(rgb(0x334155)))
                    .child(rig_display)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.svg_rig_picker_entity =
                            if this.svg_rig_picker_entity == Some(entity) {
                                None
                            } else {
                                *this.svg_rig_candidates_cache.borrow_mut() = None;
                                Some(entity)
                            };
                        cx.notify();
                    })),
            );

        let rig_candidates = if !has_rig || picker_open {
            Some(self.cached_svg_rig_candidates(entity))
        } else {
            None
        };

        if has_rig {
            rig_row = rig_row.child(small_chip(
                "svg-rig-clear",
                "Clear",
                false,
                cx.listener(move |this, _, _, cx| {
                    this.svg_rig_picker_entity = None;
                    *this.svg_rig_candidates_cache.borrow_mut() = None;
                    if let Err(err) = this.host.borrow_mut().set_svg_rig_asset(entity, None) {
                        log::error!("Failed to clear SVG rig asset: {err}");
                    }
                    cx.emit(EditorChanged);
                    cx.notify();
                }),
            ));
        } else if let Some(auto_path) = rig_candidates.as_ref().and_then(|(has_svg, list)| {
            if *has_svg {
                list.iter().find(|c| c.compatible).map(|c| c.path.clone())
            } else {
                None
            }
        }) {
            rig_row = rig_row.child(small_chip(
                "svg-rig-auto",
                "Auto",
                false,
                cx.listener(move |this, _, _, cx| {
                    this.svg_rig_picker_entity = None;
                    if let Err(err) = this
                        .host
                        .borrow_mut()
                        .set_svg_rig_asset(entity, Some(&auto_path))
                    {
                        log::error!("Failed to auto-assign SVG rig asset: {err}");
                    }
                    cx.emit(EditorChanged);
                    cx.notify();
                }),
            ));
        }

        card = card.child(rig_row);

        if picker_open {
            let candidates = rig_candidates
                .map(|(_, list)| list)
                .unwrap_or_default();
            let mut list = div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .p(px(4.0))
                .rounded(px(4.0))
                .bg(rgb(0x151922))
                .border_1()
                .border_color(rgb(0x334155));
            if candidates.is_empty() {
                list = list.child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x64748b))
                        .child("No .svgrig.ron / .svgrig.postcard files in assets/"),
                );
            } else {
                for (idx, candidate) in candidates.into_iter().enumerate() {
                    let is_selected = rig.rig_path.as_deref() == Some(candidate.path.as_str());
                    let path_for_click = candidate.path.clone();
                    let label = if candidate.compatible {
                        candidate.path
                    } else if let Some(ref primary) = candidate.primary_svg {
                        format!("{} (for {primary})", candidate.path)
                    } else {
                        format!("{} (incompatible)", candidate.path)
                    };
                    list = list.child(
                        div()
                            .id(("svg-rig-opt", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(if is_selected {
                                rgb(0x1e3a8a)
                            } else {
                                rgb(0x1e2430)
                            })
                            .hover(|s| s.bg(rgb(0x334155)))
                            .text_xs()
                            .text_color(if candidate.compatible {
                                rgb(0xe2e8f0)
                            } else {
                                rgb(0x64748b)
                            })
                            .child(label)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.svg_rig_picker_entity = None;
                                if let Err(err) = this
                                    .host
                                    .borrow_mut()
                                    .set_svg_rig_asset(entity, Some(&path_for_click))
                                {
                                    log::error!("Failed to assign SVG rig asset: {err}");
                                }
                                cx.emit(EditorChanged);
                                cx.notify();
                            })),
                    );
                }
            }
            card = card.child(list);
        }

        if let Some(ref rig_name) = rig.rig_name {
            card = card.child(
                div()
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child(format!("{rig_name} ({} components)", rig.component_count)),
            );
        }

        // Default Skin selector
        if !rig.available_skins.is_empty() {
            let active_skin = rig.instance.default_skin;
            let mut skin_chips = div().flex().flex_wrap().gap(px(4.0)).child(small_chip(
                "svg-skin-none",
                "Default",
                active_skin.is_none(),
                cx.listener(move |this, _, _, cx| {
                    if let Err(err) = this.host.borrow_mut().set_svg_rig_default_skin(entity, None)
                    {
                        log::error!("Failed to clear default SVG skin: {err}");
                    }
                    cx.emit(EditorChanged);
                    cx.notify();
                }),
            ));
            for (idx, (skin_id, skin_name)) in rig.available_skins.iter().enumerate() {
                let sid = *skin_id;
                let selected = active_skin == Some(sid);
                skin_chips = skin_chips.child(small_chip(
                    ("svg-skin-opt", idx),
                    skin_name.clone(),
                    selected,
                    cx.listener(move |this, _, _, cx| {
                        if let Err(err) = this
                            .host
                            .borrow_mut()
                            .set_svg_rig_default_skin(entity, Some(sid))
                        {
                            log::error!("Failed to set default SVG skin: {err}");
                        }
                        cx.emit(EditorChanged);
                        cx.notify();
                    }),
                ));
            }
            card = card.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.0))
                    .pt(px(2.0))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child("Default Skin"),
                    )
                    .child(skin_chips),
            );
        }

        // Default Slot overrides
        if !rig.available_slots.is_empty() {
            let mut slots_box = div()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .pt(px(2.0))
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x94a3b8))
                        .child("Default Slots"),
                );

            for (s_idx, (slot_id, slot_name, _default_var, variants)) in
                rig.available_slots.iter().enumerate()
            {
                let sid = *slot_id;
                let current_override = rig
                    .instance
                    .default_slot_overrides
                    .iter()
                    .find(|(id, _)| *id == sid)
                    .map(|(_, v)| *v);
                let mut var_row = div()
                    .flex()
                    .flex_wrap()
                    .gap(px(3.0))
                    .child(small_chip(
                        ("svg-slot-auto", s_idx),
                        "Auto",
                        current_override.is_none(),
                        cx.listener(move |this, _, _, cx| {
                            if let Err(err) = this
                                .host
                                .borrow_mut()
                                .set_svg_rig_default_slot(entity, sid, None)
                            {
                                log::error!("Failed to clear default slot: {err}");
                            }
                            cx.emit(EditorChanged);
                            cx.notify();
                        }),
                    ))
                    .child(small_chip(
                        ("svg-slot-hide", s_idx),
                        "Hide",
                        current_override == Some(None),
                        cx.listener(move |this, _, _, cx| {
                            if let Err(err) = this
                                .host
                                .borrow_mut()
                                .set_svg_rig_default_slot(entity, sid, Some(None))
                            {
                                log::error!("Failed to hide default slot: {err}");
                            }
                            cx.emit(EditorChanged);
                            cx.notify();
                        }),
                    ));
                for (v_idx, (vid, vname)) in variants.iter().enumerate() {
                    let var_id = *vid;
                    let selected = current_override == Some(Some(var_id));
                    var_row = var_row.child(small_chip(
                        ("svg-slot-var", s_idx * 100 + v_idx),
                        vname.clone(),
                        selected,
                        cx.listener(move |this, _, _, cx| {
                            if let Err(err) = this.host.borrow_mut().set_svg_rig_default_slot(
                                entity,
                                sid,
                                Some(Some(var_id)),
                            ) {
                                log::error!("Failed to set default slot variant: {err}");
                            }
                            cx.emit(EditorChanged);
                            cx.notify();
                        }),
                    ));
                }
                slots_box = slots_box.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(0xcbd5e1))
                                .child(slot_name.clone()),
                        )
                        .child(var_row),
                );
            }
            card = card.child(slots_box);
        }

        if !rig.available_sockets.is_empty() {
            let mut socks_box = div()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x94a3b8))
                        .child(format!("Sockets ({})", rig.available_sockets.len())),
                );
            for (s_idx, (sid, sname)) in rig.available_sockets.iter().enumerate() {
                let socket_id = *sid;
                let name_col = sname.clone();
                let name_occ = sname.clone();
                socks_box = socks_box.child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(4.0))
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(0xcbd5e1))
                                .child(format!("◆ {sname} (#{})", sid.raw())),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(3.0))
                                .child(small_chip(
                                    ("svg-rig-attach-col", s_idx),
                                    "+ Collider",
                                    false,
                                    cx.listener(move |this, _, _, cx| {
                                        if let Err(err) = this
                                            .host
                                            .borrow_mut()
                                            .spawn_socket_attachment_child(
                                                entity,
                                                socket_id,
                                                &name_col,
                                                SocketAttachmentSpawnKind::Collider,
                                            )
                                        {
                                            log::error!("Failed to spawn socket collider: {err}");
                                        }
                                        cx.emit(EditorChanged);
                                        cx.notify();
                                    }),
                                ))
                                .child(small_chip(
                                    ("svg-rig-attach-occ", s_idx),
                                    "+ Occluder",
                                    false,
                                    cx.listener(move |this, _, _, cx| {
                                        if let Err(err) = this
                                            .host
                                            .borrow_mut()
                                            .spawn_socket_attachment_child(
                                                entity,
                                                socket_id,
                                                &name_occ,
                                                SocketAttachmentSpawnKind::Occluder,
                                            )
                                        {
                                            log::error!("Failed to spawn socket occluder: {err}");
                                        }
                                        cx.emit(EditorChanged);
                                        cx.notify();
                                    }),
                                )),
                        ),
                );
            }
            card = card.child(socks_box);
        }

        if !rig.binding_diagnostics.is_empty() {
            let mut diag_box = div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .p(px(4.0))
                .rounded(px(4.0))
                .bg(rgb(0x3a2a14))
                .border_1()
                .border_color(rgb(0xd99b26))
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0xf5c451))
                        .child(format!("Rig Bindings ({})", rig.binding_diagnostics.len())),
                );
            for diag in rig.binding_diagnostics.iter().take(4) {
                diag_box = diag_box.child(
                    div()
                        .text_xs()
                        .text_color(rgb(0xf0d8a8))
                        .child(diag.clone()),
                );
            }
            card = card.child(diag_box);
        }

        card.into_any_element()
    }

    fn render_svg_animator_card(
        &self,
        entity: Entity,
        anim_info: InspectedSvgAnimator,
        has_node_overrides: bool,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("SvgAnimator");
        let remove_anim = anim_info.animator.clone();
        let mut card = section_card(
            "svg-anim-toggle",
            "SvgAnimator",
            collapsed,
            Some(
                small_chip(
                    "svg-anim-remove",
                    "Remove",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::<SvgAnimator>::new(
                                    entity,
                                    Some(remove_anim.clone()),
                                    None,
                                )
                                .with_label("Remove SvgAnimator"),
                            ),
                            cx,
                        );
                    }),
                )
                .into_any_element(),
            ),
            cx.listener(|this, _, _, cx| {
                this.toggle_component_collapsed("SvgAnimator", cx);
            }),
        );
        if collapsed {
            return card.into_any_element();
        }

        let animator = &anim_info.animator;
        let base_pb = animator.layers.first().and_then(|l| l.playback);
        let active_clip = base_pb.map(|pb| pb.clip);
        let looping = base_pb.map_or(true, |pb| pb.looping);
        let speed = animator.speed;
        let paused = animator.paused;
        let preview_playing = animator.preview_playing;

        // 1. State Machine Graph picker (.svggraph.ron / .svggraph.postcard)
        let graph_picker_open = self.svg_graph_picker_entity == Some(entity);
        let has_graph = animator.graph.is_some() || animator.inline_graph.is_some();
        let graph_display = anim_info.graph_path.clone().unwrap_or_else(|| {
            if animator.inline_graph.is_some() {
                anim_info
                    .graph_name
                    .clone()
                    .unwrap_or_else(|| "<inline graph>".to_string())
            } else {
                "None (Direct Clips)".to_string()
            }
        });

        let mut graph_row = div()
            .flex()
            .items_center()
            .gap(px(4.0))
            .child(
                div()
                    .w(px(48.0))
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child("Graph"),
            )
            .child(
                div()
                    .id("svg-graph-picker-toggle")
                    .flex_1()
                    .min_w(px(0.0))
                    .px(px(6.0))
                    .py(px(3.0))
                    .rounded(px(4.0))
                    .bg(if graph_picker_open {
                        rgb(0x1d4ed8)
                    } else {
                        rgb(0x1e293b)
                    })
                    .border_1()
                    .border_color(if graph_picker_open {
                        rgb(0x3b82f6)
                    } else {
                        rgb(0x334155)
                    })
                    .text_xs()
                    .text_color(if has_graph {
                        rgb(0xe2e8f0)
                    } else {
                        rgb(0x94a3b8)
                    })
                    .overflow_hidden()
                    .cursor_pointer()
                    .hover(|s| s.bg(rgb(0x334155)))
                    .child(graph_display)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.svg_graph_picker_entity =
                            if this.svg_graph_picker_entity == Some(entity) {
                                None
                            } else {
                                Some(entity)
                            };
                        cx.notify();
                    })),
            );
        if has_graph {
            graph_row = graph_row.child(small_chip(
                "svg-graph-clear",
                "Clear",
                false,
                cx.listener(move |this, _, _, cx| {
                    this.svg_graph_picker_entity = None;
                    if let Err(err) = this.host.borrow_mut().set_svg_animator_graph(entity, None) {
                        log::error!("Failed to clear SVG graph: {err}");
                    }
                    cx.emit(EditorChanged);
                    cx.notify();
                }),
            ));
        }
        card = card.child(graph_row);

        if graph_picker_open {
            let candidates = self.host.borrow().list_svg_graph_assets();
            let mut list = div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .p(px(4.0))
                .rounded(px(4.0))
                .bg(rgb(0x151922))
                .border_1()
                .border_color(rgb(0x334155));
            if candidates.is_empty() {
                list = list.child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x64748b))
                        .child("No .svggraph.ron / .svggraph.postcard files in assets/"),
                );
            } else {
                for (idx, rel_path) in candidates.into_iter().enumerate() {
                    let is_selected = anim_info.graph_path.as_deref() == Some(rel_path.as_str());
                    let path_for_click = rel_path.clone();
                    list = list.child(
                        div()
                            .id(("svg-graph-opt", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(if is_selected {
                                rgb(0x1e3a8a)
                            } else {
                                rgb(0x1e2430)
                            })
                            .hover(|s| s.bg(rgb(0x334155)))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .child(rel_path)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.svg_graph_picker_entity = None;
                                if let Err(err) = this
                                    .host
                                    .borrow_mut()
                                    .set_svg_animator_graph(entity, Some(&path_for_click))
                                {
                                    log::error!("Failed to assign SVG graph: {err}");
                                }
                                cx.emit(EditorChanged);
                                cx.notify();
                            })),
                    );
                }
            }
            card = card.child(list);
        }

        if !anim_info.graph_state_names.is_empty() {
            card = card.child(
                div()
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child(format!("States: {}", anim_info.graph_state_names.join(", "))),
            );
        }

        // 2. Clips list + Add Clip picker (.svganim.ron / .svganim.postcard)
        let clip_picker_open = self.svg_clip_picker_entity == Some(entity);
        let mut clips_section = div()
            .flex()
            .flex_col()
            .gap(px(3.0))
            .pt(px(2.0))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child(format!("Clips ({})", anim_info.clips.len())),
                    )
                    .child(small_chip(
                        "svg-clip-add-toggle",
                        if clip_picker_open { "Close" } else { "+ Add Clip" },
                        clip_picker_open,
                        cx.listener(move |this, _, _, cx| {
                            this.svg_clip_picker_entity =
                                if this.svg_clip_picker_entity == Some(entity) {
                                    None
                                } else {
                                    Some(entity)
                                };
                            cx.notify();
                        }),
                    )),
            );

        for (idx, clip) in anim_info.clips.iter().enumerate() {
            let cid = clip.clip_id;
            let is_active = active_clip == Some(cid);
            let label = if clip.duration > 0.0 {
                format!("#{} {} ({:.2}s)", cid.raw(), clip.name, clip.duration)
            } else {
                format!("#{} {}", cid.raw(), clip.name)
            };
            clips_section = clips_section.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .px(px(4.0))
                    .py(px(2.0))
                    .rounded(px(3.0))
                    .bg(if is_active {
                        rgb(0x1e3a5f)
                    } else {
                        rgb(0x1a1f2b)
                    })
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(0.0))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .overflow_hidden()
                            .child(label),
                    )
                    .child(small_chip(
                        ("svg-clip-select", idx),
                        if is_active { "Active" } else { "Select" },
                        is_active,
                        cx.listener(move |this, _, _, cx| {
                            if let Err(err) = this
                                .host
                                .borrow_mut()
                                .set_svg_animator_playback(entity, Some(cid), looping, speed, paused)
                            {
                                log::error!("Failed to select SVG clip: {err}");
                            }
                            cx.emit(EditorChanged);
                            cx.notify();
                        }),
                    ))
                    .child(small_chip(
                        ("svg-clip-del", idx),
                        "x",
                        false,
                        cx.listener(move |this, _, _, cx| {
                            if let Err(err) =
                                this.host.borrow_mut().remove_svg_animator_clip(entity, cid)
                            {
                                log::error!("Failed to remove SVG clip: {err}");
                            }
                            cx.emit(EditorChanged);
                            cx.notify();
                        }),
                    )),
            );
        }

        if clip_picker_open {
            let candidates = self.host.borrow().list_svg_clip_assets();
            let mut list = div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .p(px(4.0))
                .rounded(px(4.0))
                .bg(rgb(0x151922))
                .border_1()
                .border_color(rgb(0x334155));
            if candidates.is_empty() {
                list = list.child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x64748b))
                        .child("No .svganim.ron / .svganim.postcard files in assets/"),
                );
            } else {
                for (idx, rel_path) in candidates.into_iter().enumerate() {
                    let path_for_click = rel_path.clone();
                    list = list.child(
                        div()
                            .id(("svg-clip-opt", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x1e2430))
                            .hover(|s| s.bg(rgb(0x334155)))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .child(rel_path)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.svg_clip_picker_entity = None;
                                if let Err(err) = this
                                    .host
                                    .borrow_mut()
                                    .add_svg_animator_clip(entity, &path_for_click)
                                {
                                    log::error!("Failed to add SVG clip: {err}");
                                }
                                cx.emit(EditorChanged);
                                cx.notify();
                            })),
                    );
                }
            }
            clips_section = clips_section.child(list);
        }
        card = card.child(clips_section);

        // 3. Initial Playback Settings (Loop, Paused, Speed)
        card = card.child(
            div()
                .flex()
                .items_center()
                .gap(px(4.0))
                .pt(px(2.0))
                .child(
                    div()
                        .w(px(48.0))
                        .text_xs()
                        .text_color(rgb(0x94a3b8))
                        .child("Initial"),
                )
                .child(small_chip(
                    "svg-anim-loop",
                    if looping { "Loop: On" } else { "Loop: Off" },
                    looping,
                    cx.listener(move |this, _, _, cx| {
                        if let Err(err) = this.host.borrow_mut().set_svg_animator_playback(
                            entity,
                            active_clip,
                            !looping,
                            speed,
                            paused,
                        ) {
                            log::error!("Failed to toggle SVG clip loop: {err}");
                        }
                        cx.emit(EditorChanged);
                        cx.notify();
                    }),
                ))
                .child(small_chip(
                    "svg-anim-paused",
                    if paused { "Start Paused" } else { "Auto-Play" },
                    paused,
                    cx.listener(move |this, _, _, cx| {
                        if let Err(err) = this.host.borrow_mut().set_svg_animator_playback(
                            entity,
                            active_clip,
                            looping,
                            speed,
                            !paused,
                        ) {
                            log::error!("Failed to toggle SVG animator paused: {err}");
                        }
                        cx.emit(EditorChanged);
                        cx.notify();
                    }),
                )),
        );

        card = card.child(self.float_stepper_row(
            "svg-anim-speed",
            "Speed",
            entity,
            speed,
            cx.listener(move |this, _, _, cx| {
                let next_speed = (speed - 0.25).max(0.0);
                if let Err(err) = this.host.borrow_mut().set_svg_animator_playback(
                    entity,
                    active_clip,
                    looping,
                    next_speed,
                    paused,
                ) {
                    log::error!("Failed to update SVG animator speed: {err}");
                }
                cx.emit(EditorChanged);
                cx.notify();
            }),
            cx.listener(move |this, _, _, cx| {
                let next_speed = (speed + 0.25).min(10.0);
                if let Err(err) = this.host.borrow_mut().set_svg_animator_playback(
                    entity,
                    active_clip,
                    looping,
                    next_speed,
                    paused,
                ) {
                    log::error!("Failed to update SVG animator speed: {err}");
                }
                cx.emit(EditorChanged);
                cx.notify();
            }),
            move |this, val, cx| {
                let next_speed = val.clamp(0.0, 20.0);
                if let Err(err) = this.host.borrow_mut().set_svg_animator_playback(
                    entity,
                    active_clip,
                    looping,
                    next_speed,
                    paused,
                ) {
                    log::error!("Failed to set SVG animator speed: {err}");
                }
                cx.emit(EditorChanged);
                cx.notify();
            },
            cx,
        ));

        // 4. Inline Playback Preview (Edit mode play/pause, reset, scrub)
        let cur_t = anim_info.current_time;
        let dur = anim_info.current_duration;
        let time_label = if dur > 0.0 {
            format!("{cur_t:.2}s / {dur:.2}s")
        } else {
            format!("{cur_t:.2}s")
        };

        let mut preview_box = div()
            .flex()
            .flex_col()
            .gap(px(3.0))
            .p(px(5.0))
            .rounded(px(4.0))
            .bg(rgb(0x161b26))
            .border_1()
            .border_color(rgb(0x2e3545))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child("Inline Preview"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0xcbd5e1))
                            .child(time_label),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .child(small_chip(
                        "svg-prev-play",
                        if preview_playing { "Pause" } else { "Play" },
                        preview_playing,
                        cx.listener(move |this, _, _, cx| {
                            this.host
                                .borrow_mut()
                                .set_svg_animator_preview_playing(entity, !preview_playing);
                            cx.notify();
                        }),
                    ))
                    .child(small_chip(
                        "svg-prev-reset",
                        "Reset",
                        false,
                        cx.listener(move |this, _, _, cx| {
                            this.host.borrow_mut().reset_svg_animator_preview(entity);
                            cx.notify();
                        }),
                    ))
                    .child(small_chip(
                        "svg-prev-step-back",
                        "-0.1s",
                        false,
                        cx.listener(move |this, _, _, cx| {
                            this.host
                                .borrow_mut()
                                .scrub_svg_animator_preview(entity, (cur_t - 0.1).max(0.0));
                            cx.notify();
                        }),
                    ))
                    .child(small_chip(
                        "svg-prev-step-fwd",
                        "+0.1s",
                        false,
                        cx.listener(move |this, _, _, cx| {
                            let target = if dur > 0.0 {
                                (cur_t + 0.1).min(dur)
                            } else {
                                cur_t + 0.1
                            };
                            this.host
                                .borrow_mut()
                                .scrub_svg_animator_preview(entity, target);
                            cx.notify();
                        }),
                    )),
            );

        if dur > 0.0 {
            let mut scrub_row = div().flex().items_center().gap(px(3.0));
            for (idx, frac) in [0.0f32, 0.25, 0.5, 0.75, 1.0].into_iter().enumerate() {
                let target_t = dur * frac;
                let pct = (frac * 100.0) as u32;
                scrub_row = scrub_row.child(small_chip(
                    ("svg-prev-scrub", idx),
                    format!("{pct}%"),
                    (cur_t - target_t).abs() < 0.02,
                    cx.listener(move |this, _, _, cx| {
                        this.host
                            .borrow_mut()
                            .scrub_svg_animator_preview(entity, target_t);
                        cx.notify();
                    }),
                ));
            }
            preview_box = preview_box.child(scrub_row);
        }

        card = card.child(preview_box);

        if !has_node_overrides {
            card = card.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(4.0))
                    .p(px(5.0))
                    .rounded(px(4.0))
                    .bg(rgb(0x3a2a14))
                    .border_1()
                    .border_color(rgb(0xd99b26))
                    .child(
                        div()
                            .flex_1()
                            .text_xs()
                            .text_color(rgb(0xf5c451))
                            .child("Missing SvgNodeOverrides (required to deform SVG)"),
                    )
                    .child(small_chip(
                        "svg-anim-add-overrides",
                        "+ Add",
                        false,
                        cx.listener(|this, _, _, cx| {
                            if let Err(err) = this
                                .host
                                .borrow_mut()
                                .add_component_to_selected(
                                    replicant::scene::TYPE_NAME_SVG_NODE_OVERRIDES,
                                )
                            {
                                log::error!("Failed to add SvgNodeOverrides: {err}");
                            }
                            cx.emit(EditorChanged);
                            cx.notify();
                        }),
                    )),
            );
        }

        card.into_any_element()
    }

    fn render_svg_node_overrides_card(
        &self,
        entity: Entity,
        overrides: SvgNodeOverrides,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("SvgNodeOverrides");
        let remove_ovs = overrides.clone();
        let mut card = section_card(
            "svg-ov-toggle",
            "SvgNodeOverrides",
            collapsed,
            Some(
                small_chip(
                    "svg-ov-remove",
                    "Remove",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::<SvgNodeOverrides>::new(
                                    entity,
                                    Some(remove_ovs.clone()),
                                    None,
                                )
                                .with_label("Remove SvgNodeOverrides"),
                            ),
                            cx,
                        );
                    }),
                )
                .into_any_element(),
            ),
            cx.listener(|this, _, _, cx| {
                this.toggle_component_collapsed("SvgNodeOverrides", cx);
            }),
        );
        if collapsed {
            return card.into_any_element();
        }

        let count = overrides.overrides.len();
        let mut header_row = div()
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child(format!("{count} active node override(s)")),
            );
        if count > 0 {
            header_row = header_row.child(small_chip(
                "svg-ov-clear",
                "Clear",
                false,
                cx.listener(move |this, _, _, cx| {
                    if let Err(err) = this.host.borrow_mut().clear_svg_node_overrides(entity) {
                        log::error!("Failed to clear SvgNodeOverrides: {err}");
                    }
                    cx.emit(EditorChanged);
                    cx.notify();
                }),
            ));
        }
        card = card.child(header_row);

        for ov in overrides.overrides.iter().take(6) {
            let vis_str = if ov.visible { "vis" } else { "hidden" };
            card = card.child(
                div()
                    .text_xs()
                    .text_color(rgb(0xcbd5e1))
                    .child(format!(
                        "node #{} | {vis_str} | op {:.2} | t ({:.1}, {:.1})",
                        ov.node_index,
                        ov.opacity,
                        ov.transform.translation.x,
                        ov.transform.translation.y
                    )),
            );
        }
        if count > 6 {
            card = card.child(
                div()
                    .text_xs()
                    .text_color(rgb(0x64748b))
                    .child(format!("... and {} more", count - 6)),
            );
        }

        card.into_any_element()
    }

    fn render_svg_2d_card(
        &self,
        entity: Entity,
        svg: Svg2d,
        asset_path: Option<String>,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("Svg2d");
        let s_remove = svg.clone();
        let mut card = section_card(
            "svg2d-toggle",
            "Svg2d",
            collapsed,
            Some(
                small_chip(
                    "svg2d-remove",
                    "Remove",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::<Svg2d>::new(
                                    entity,
                                    Some(s_remove.clone()),
                                    None,
                                )
                                .with_label("Remove Svg2d"),
                            ),
                            cx,
                        );
                    }),
                )
                .into_any_element(),
            ),
            cx.listener(|this, _, _, cx| {
                this.toggle_component_collapsed("Svg2d", cx);
            }),
        );
        if collapsed {
            return card.into_any_element();
        }

        let picker_open = self.svg_2d_picker_entity == Some(entity);
        let has_asset = svg.asset.is_some();
        let display_path = asset_path
            .clone()
            .unwrap_or_else(|| "None (.svg)".to_string());

        let mut asset_row = div()
            .flex()
            .items_center()
            .gap(px(4.0))
            .child(
                div()
                    .w(px(48.0))
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child("SVG"),
            )
            .child(
                div()
                    .id("svg2d-asset-picker-toggle")
                    .flex_1()
                    .min_w(px(0.0))
                    .px(px(6.0))
                    .py(px(3.0))
                    .rounded(px(4.0))
                    .bg(if picker_open {
                        rgb(0x1d4ed8)
                    } else {
                        rgb(0x1e293b)
                    })
                    .border_1()
                    .border_color(if picker_open {
                        rgb(0x3b82f6)
                    } else {
                        rgb(0x334155)
                    })
                    .text_xs()
                    .text_color(if has_asset {
                        rgb(0xe2e8f0)
                    } else {
                        rgb(0x94a3b8)
                    })
                    .overflow_hidden()
                    .cursor_pointer()
                    .hover(|s| s.bg(rgb(0x334155)))
                    .child(display_path)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.svg_2d_picker_entity = if this.svg_2d_picker_entity == Some(entity) {
                            None
                        } else {
                            Some(entity)
                        };
                        cx.notify();
                    })),
            );
        if has_asset {
            asset_row = asset_row.child(small_chip(
                "svg2d-asset-clear",
                "Clear",
                false,
                cx.listener(move |this, _, _, cx| {
                    this.svg_2d_picker_entity = None;
                    if let Err(err) = this.host.borrow_mut().set_svg_2d_asset(entity, None) {
                        log::error!("Failed to clear Svg2d asset: {err}");
                    }
                    cx.emit(EditorChanged);
                    cx.notify();
                }),
            ));
        }
        card = card.child(asset_row);

        if picker_open {
            let candidates = self.host.borrow().list_svg_assets();
            let mut list = div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .p(px(4.0))
                .rounded(px(4.0))
                .bg(rgb(0x151922))
                .border_1()
                .border_color(rgb(0x334155));
            if candidates.is_empty() {
                list = list.child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x64748b))
                        .child("No .svg files in assets/"),
                );
            } else {
                for (idx, rel_path) in candidates.into_iter().enumerate() {
                    let is_selected = asset_path.as_deref() == Some(rel_path.as_str());
                    let path_for_click = rel_path.clone();
                    list = list.child(
                        div()
                            .id(("svg2d-opt", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(if is_selected {
                                rgb(0x1e3a8a)
                            } else {
                                rgb(0x1e2430)
                            })
                            .hover(|s| s.bg(rgb(0x334155)))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .child(rel_path)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.svg_2d_picker_entity = None;
                                if let Err(err) = this
                                    .host
                                    .borrow_mut()
                                    .set_svg_2d_asset(entity, Some(&path_for_click))
                                {
                                    log::error!("Failed to assign Svg2d asset: {err}");
                                }
                                cx.emit(EditorChanged);
                                cx.notify();
                            })),
                    );
                }
            }
            card = card.child(list);
        }

        let s_vis = svg.clone();
        let s_unlit = svg.clone();
        let s_hard = svg.clone();
        let s_fx = svg.clone();
        let s_fy = svg.clone();
        let flags_row = div()
            .flex()
            .flex_wrap()
            .gap(px(4.0))
            .child(small_chip(
                "svg2d-visible",
                if svg.visible { "Visible" } else { "Hidden" },
                svg.visible,
                cx.listener(move |this, _, _, cx| {
                    let mut next = s_vis.clone();
                    next.visible = !next.visible;
                    this.run_cmd(
                        Box::new(
                            SetComponentCommand::new(entity, Some(s_vis.clone()), Some(next))
                                .with_label("Toggle Svg2d Visible"),
                        ),
                        cx,
                    );
                }),
            ))
            .child(small_chip(
                "svg2d-unlit",
                "Unlit",
                svg.unlit,
                cx.listener(move |this, _, _, cx| {
                    let mut next = s_unlit.clone();
                    next.unlit = !next.unlit;
                    this.run_cmd(
                        Box::new(
                            SetComponentCommand::new(entity, Some(s_unlit.clone()), Some(next))
                                .with_label("Toggle Svg2d Unlit"),
                        ),
                        cx,
                    );
                }),
            ))
            .child(small_chip(
                "svg2d-hard-edges",
                "Hard Edges",
                svg.hard_edges,
                cx.listener(move |this, _, _, cx| {
                    let mut next = s_hard.clone();
                    next.hard_edges = !next.hard_edges;
                    this.run_cmd(
                        Box::new(
                            SetComponentCommand::new(entity, Some(s_hard.clone()), Some(next))
                                .with_label("Toggle Svg2d Hard Edges"),
                        ),
                        cx,
                    );
                }),
            ))
            .child(small_chip(
                "svg2d-flip-x",
                "Flip X",
                svg.flip_x,
                cx.listener(move |this, _, _, cx| {
                    let mut next = s_fx.clone();
                    next.flip_x = !next.flip_x;
                    this.run_cmd(
                        Box::new(
                            SetComponentCommand::new(entity, Some(s_fx.clone()), Some(next))
                                .with_label("Toggle Svg2d Flip X"),
                        ),
                        cx,
                    );
                }),
            ))
            .child(small_chip(
                "svg2d-flip-y",
                "Flip Y",
                svg.flip_y,
                cx.listener(move |this, _, _, cx| {
                    let mut next = s_fy.clone();
                    next.flip_y = !next.flip_y;
                    this.run_cmd(
                        Box::new(
                            SetComponentCommand::new(entity, Some(s_fy.clone()), Some(next))
                                .with_label("Toggle Svg2d Flip Y"),
                        ),
                        cx,
                    );
                }),
            ));
        card = card.child(flags_row);

        let s_up_dec = svg.clone();
        let s_up_inc = svg.clone();
        let s_up_edit = svg.clone();
        card = card.child(self.float_stepper_row(
            "svg2d-units",
            "Units / SVG",
            entity,
            svg.units_per_svg_unit,
            cx.listener(move |this, _, _, cx| {
                let mut next = s_up_dec.clone();
                next.units_per_svg_unit = (next.units_per_svg_unit - 0.005).max(0.0001);
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(s_up_dec.clone()), Some(next))
                            .with_label("Edit Svg2d Units"),
                    ),
                    cx,
                );
            }),
            cx.listener(move |this, _, _, cx| {
                let mut next = s_up_inc.clone();
                next.units_per_svg_unit = (next.units_per_svg_unit + 0.005).max(0.0001);
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(s_up_inc.clone()), Some(next))
                            .with_label("Edit Svg2d Units"),
                    ),
                    cx,
                );
            }),
            move |this, val, cx| {
                let mut next = s_up_edit.clone();
                next.units_per_svg_unit = val.max(0.0001);
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(s_up_edit.clone()), Some(next))
                            .with_label("Edit Svg2d Units"),
                    ),
                    cx,
                );
            },
            cx,
        ));

        let s_asp_p = svg.clone();
        let s_asp_s = svg.clone();
        let s_bnd_v = svg.clone();
        let s_bnd_c = svg.clone();
        card = card
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(div().text_xs().text_color(rgb(0x94a3b8)).child("Aspect"))
                    .child(
                        div()
                            .flex()
                            .gap(px(3.0))
                            .child(small_chip(
                                "svg2d-aspect-preserve",
                                "Preserve",
                                svg.aspect_mode == SvgAspectMode::Preserve,
                                cx.listener(move |this, _, _, cx| {
                                    let mut next = s_asp_p.clone();
                                    next.aspect_mode = SvgAspectMode::Preserve;
                                    this.run_cmd(
                                        Box::new(
                                            SetComponentCommand::new(
                                                entity,
                                                Some(s_asp_p.clone()),
                                                Some(next),
                                            )
                                            .with_label("Set Svg2d Aspect Mode"),
                                        ),
                                        cx,
                                    );
                                }),
                            ))
                            .child(small_chip(
                                "svg2d-aspect-stretch",
                                "Stretch",
                                svg.aspect_mode == SvgAspectMode::Stretch,
                                cx.listener(move |this, _, _, cx| {
                                    let mut next = s_asp_s.clone();
                                    next.aspect_mode = SvgAspectMode::Stretch;
                                    this.run_cmd(
                                        Box::new(
                                            SetComponentCommand::new(
                                                entity,
                                                Some(s_asp_s.clone()),
                                                Some(next),
                                            )
                                            .with_label("Set Svg2d Aspect Mode"),
                                        ),
                                        cx,
                                    );
                                }),
                            )),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(div().text_xs().text_color(rgb(0x94a3b8)).child("Bounds"))
                    .child(
                        div()
                            .flex()
                            .gap(px(3.0))
                            .child(small_chip(
                                "svg2d-bounds-vb",
                                "ViewBox",
                                svg.bounds_mode == SvgBoundsMode::ViewBox,
                                cx.listener(move |this, _, _, cx| {
                                    let mut next = s_bnd_v.clone();
                                    next.bounds_mode = SvgBoundsMode::ViewBox;
                                    this.run_cmd(
                                        Box::new(
                                            SetComponentCommand::new(
                                                entity,
                                                Some(s_bnd_v.clone()),
                                                Some(next),
                                            )
                                            .with_label("Set Svg2d Bounds Mode"),
                                        ),
                                        cx,
                                    );
                                }),
                            ))
                            .child(small_chip(
                                "svg2d-bounds-content",
                                "Content",
                                svg.bounds_mode == SvgBoundsMode::Content,
                                cx.listener(move |this, _, _, cx| {
                                    let mut next = s_bnd_c.clone();
                                    next.bounds_mode = SvgBoundsMode::Content;
                                    this.run_cmd(
                                        Box::new(
                                            SetComponentCommand::new(
                                                entity,
                                                Some(s_bnd_c.clone()),
                                                Some(next),
                                            )
                                            .with_label("Set Svg2d Bounds Mode"),
                                        ),
                                        cx,
                                    );
                                }),
                            )),
                    ),
            );

        card.into_any_element()
    }

    fn render_svg_socket_attachment_card(
        &self,
        entity: Entity,
        attach: SvgSocketAttachment,
        parent_rig_sockets: Vec<(SocketId, String)>,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("SvgSocketAttachment");
        let a_remove = attach;
        let mut card = section_card(
            "svg-sock-att-toggle",
            "SvgSocketAttachment",
            collapsed,
            Some(
                small_chip(
                    "svg-sock-att-remove",
                    "Remove",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::<SvgSocketAttachment>::new(
                                    entity,
                                    Some(a_remove),
                                    None,
                                )
                                .with_label("Remove SvgSocketAttachment"),
                            ),
                            cx,
                        );
                    }),
                )
                .into_any_element(),
            ),
            cx.listener(|this, _, _, cx| {
                this.toggle_component_collapsed("SvgSocketAttachment", cx);
            }),
        );
        if collapsed {
            return card.into_any_element();
        }

        if !parent_rig_sockets.is_empty() {
            let picker_open = self.svg_socket_picker_entity == Some(entity);
            let current_label = parent_rig_sockets
                .iter()
                .find(|(sid, _)| *sid == attach.socket_id)
                .map(|(sid, name)| format!("◆ {name} (#{})", sid.raw()))
                .unwrap_or_else(|| format!("Unbound (#{})", attach.socket_id.raw()));
            card = card.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .child(
                        div()
                            .w(px(56.0))
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child("Socket"),
                    )
                    .child(
                        div()
                            .id("svg-sock-picker-toggle")
                            .flex_1()
                            .min_w(px(0.0))
                            .px(px(6.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .bg(if picker_open {
                                rgb(0x1d4ed8)
                            } else {
                                rgb(0x1e293b)
                            })
                            .border_1()
                            .border_color(if picker_open {
                                rgb(0x3b82f6)
                            } else {
                                rgb(0x334155)
                            })
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .cursor_pointer()
                            .hover(|s| s.bg(rgb(0x334155)))
                            .child(current_label)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.svg_socket_picker_entity =
                                    if this.svg_socket_picker_entity == Some(entity) {
                                        None
                                    } else {
                                        Some(entity)
                                    };
                                cx.notify();
                            })),
                    ),
            );
            if picker_open {
                let mut list = div()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .p(px(4.0))
                    .rounded(px(4.0))
                    .bg(rgb(0x151922))
                    .border_1()
                    .border_color(rgb(0x334155));
                for (idx, (sid, sname)) in parent_rig_sockets.iter().enumerate() {
                    let socket_id = *sid;
                    let is_cur = socket_id == attach.socket_id;
                    let old_att = attach;
                    list = list.child(
                        div()
                            .id(("svg-sock-att-opt", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(if is_cur {
                                rgb(0x1e3a8a)
                            } else {
                                rgb(0x1e2430)
                            })
                            .hover(|s| s.bg(rgb(0x334155)))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .child(format!("◆ {sname} (#{})", socket_id.raw()))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.svg_socket_picker_entity = None;
                                let mut next = old_att;
                                next.socket_id = socket_id;
                                this.run_cmd(
                                    Box::new(
                                        SetComponentCommand::new(
                                            entity,
                                            Some(old_att),
                                            Some(next),
                                        )
                                        .with_label("Set SvgSocketAttachment Socket"),
                                    ),
                                    cx,
                                );
                            })),
                    );
                }
                card = card.child(list);
            }
        } else {
            card = card.child(
                div()
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child("Parent has no SvgRigInstance sockets (raw ID mode)"),
            );
        }

        let a_id_dec = attach;
        let a_id_inc = attach;
        let a_id_edit = attach;
        card = card.child(self.int_stepper_row(
            "svg-sock-att-id",
            "Socket ID",
            entity,
            i64::from(attach.socket_id.raw()),
            cx.listener(move |this, _, _, cx| {
                let mut next = a_id_dec;
                next.socket_id = SocketId::new(next.socket_id.raw().saturating_sub(1).max(1));
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_id_dec), Some(next))
                            .with_label("Edit SvgSocketAttachment ID"),
                    ),
                    cx,
                );
            }),
            cx.listener(move |this, _, _, cx| {
                let mut next = a_id_inc;
                next.socket_id = SocketId::new(next.socket_id.raw().saturating_add(1));
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_id_inc), Some(next))
                            .with_label("Edit SvgSocketAttachment ID"),
                    ),
                    cx,
                );
            }),
            move |this, val, cx| {
                let mut next = a_id_edit;
                next.socket_id = SocketId::new(val.clamp(1, i64::from(u32::MAX)) as u32);
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_id_edit), Some(next))
                            .with_label("Edit SvgSocketAttachment ID"),
                    ),
                    cx,
                );
            },
            cx,
        ));

        let a_vis_f = attach;
        let a_vis_h = attach;
        let a_vis_i = attach;
        card = card.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(4.0))
                .child(div().text_xs().text_color(rgb(0x94a3b8)).child("Visibility"))
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px(3.0))
                        .child(small_chip(
                            "svg-sock-vis-follow",
                            "Follow",
                            attach.visibility_policy == AttachmentVisibilityPolicy::FollowSocket,
                            cx.listener(move |this, _, _, cx| {
                                let mut next = a_vis_f;
                                next.visibility_policy = AttachmentVisibilityPolicy::FollowSocket;
                                this.run_cmd(
                                    Box::new(
                                        SetComponentCommand::new(
                                            entity,
                                            Some(a_vis_f),
                                            Some(next),
                                        )
                                        .with_label("Set Socket Visibility Policy"),
                                    ),
                                    cx,
                                );
                            }),
                        ))
                        .child(small_chip(
                            "svg-sock-vis-hide",
                            "HideUnres",
                            attach.visibility_policy
                                == AttachmentVisibilityPolicy::HideOnUnresolved,
                            cx.listener(move |this, _, _, cx| {
                                let mut next = a_vis_h;
                                next.visibility_policy =
                                    AttachmentVisibilityPolicy::HideOnUnresolved;
                                this.run_cmd(
                                    Box::new(
                                        SetComponentCommand::new(
                                            entity,
                                            Some(a_vis_h),
                                            Some(next),
                                        )
                                        .with_label("Set Socket Visibility Policy"),
                                    ),
                                    cx,
                                );
                            }),
                        ))
                        .child(small_chip(
                            "svg-sock-vis-indep",
                            "Indep",
                            attach.visibility_policy == AttachmentVisibilityPolicy::Independent,
                            cx.listener(move |this, _, _, cx| {
                                let mut next = a_vis_i;
                                next.visibility_policy = AttachmentVisibilityPolicy::Independent;
                                this.run_cmd(
                                    Box::new(
                                        SetComponentCommand::new(
                                            entity,
                                            Some(a_vis_i),
                                            Some(next),
                                        )
                                        .with_label("Set Socket Visibility Policy"),
                                    ),
                                    cx,
                                );
                            }),
                        )),
                ),
        );

        let a_reset = attach;
        card = card.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x94a3b8))
                        .child("Local Offset"),
                )
                .child(small_chip(
                    "svg-sock-att-reset-offset",
                    "Reset",
                    false,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = a_reset;
                        next.local_offset = Transform2D::IDENTITY;
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::new(entity, Some(a_reset), Some(next))
                                    .with_label("Reset Socket Local Offset"),
                            ),
                            cx,
                        );
                    }),
                )),
        );

        let a_tx_dec = attach;
        let a_tx_inc = attach;
        let a_tx_edit = attach;
        card = card.child(self.float_stepper_row(
            "svg-sock-att-tx",
            "Offset X",
            entity,
            attach.local_offset.translation.x,
            cx.listener(move |this, _, _, cx| {
                let mut next = a_tx_dec;
                next.local_offset.translation.x -= 0.1;
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_tx_dec), Some(next))
                            .with_label("Edit Socket Offset X"),
                    ),
                    cx,
                );
            }),
            cx.listener(move |this, _, _, cx| {
                let mut next = a_tx_inc;
                next.local_offset.translation.x += 0.1;
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_tx_inc), Some(next))
                            .with_label("Edit Socket Offset X"),
                    ),
                    cx,
                );
            }),
            move |this, val, cx| {
                let mut next = a_tx_edit;
                next.local_offset.translation.x = val;
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_tx_edit), Some(next))
                            .with_label("Edit Socket Offset X"),
                    ),
                    cx,
                );
            },
            cx,
        ));

        let a_ty_dec = attach;
        let a_ty_inc = attach;
        let a_ty_edit = attach;
        card = card.child(self.float_stepper_row(
            "svg-sock-att-ty",
            "Offset Y",
            entity,
            attach.local_offset.translation.y,
            cx.listener(move |this, _, _, cx| {
                let mut next = a_ty_dec;
                next.local_offset.translation.y -= 0.1;
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_ty_dec), Some(next))
                            .with_label("Edit Socket Offset Y"),
                    ),
                    cx,
                );
            }),
            cx.listener(move |this, _, _, cx| {
                let mut next = a_ty_inc;
                next.local_offset.translation.y += 0.1;
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_ty_inc), Some(next))
                            .with_label("Edit Socket Offset Y"),
                    ),
                    cx,
                );
            }),
            move |this, val, cx| {
                let mut next = a_ty_edit;
                next.local_offset.translation.y = val;
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_ty_edit), Some(next))
                            .with_label("Edit Socket Offset Y"),
                    ),
                    cx,
                );
            },
            cx,
        ));

        let a_rot_dec = attach;
        let a_rot_inc = attach;
        let a_rot_edit = attach;
        card = card.child(self.float_stepper_row(
            "svg-sock-att-rot",
            "Rot (deg)",
            entity,
            attach.local_offset.rotation.to_degrees(),
            cx.listener(move |this, _, _, cx| {
                let mut next = a_rot_dec;
                next.local_offset.rotation -= 5.0f32.to_radians();
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_rot_dec), Some(next))
                            .with_label("Edit Socket Rotation"),
                    ),
                    cx,
                );
            }),
            cx.listener(move |this, _, _, cx| {
                let mut next = a_rot_inc;
                next.local_offset.rotation += 5.0f32.to_radians();
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_rot_inc), Some(next))
                            .with_label("Edit Socket Rotation"),
                    ),
                    cx,
                );
            }),
            move |this, deg, cx| {
                let mut next = a_rot_edit;
                next.local_offset.rotation = deg.to_radians();
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_rot_edit), Some(next))
                            .with_label("Edit Socket Rotation"),
                    ),
                    cx,
                );
            },
            cx,
        ));

        let a_sx_dec = attach;
        let a_sx_inc = attach;
        let a_sx_edit = attach;
        card = card.child(self.float_stepper_row(
            "svg-sock-att-sx",
            "Scale X",
            entity,
            attach.local_offset.scale.x,
            cx.listener(move |this, _, _, cx| {
                let mut next = a_sx_dec;
                next.local_offset.scale.x = (next.local_offset.scale.x - 0.1).max(0.01);
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_sx_dec), Some(next))
                            .with_label("Edit Socket Scale X"),
                    ),
                    cx,
                );
            }),
            cx.listener(move |this, _, _, cx| {
                let mut next = a_sx_inc;
                next.local_offset.scale.x += 0.1;
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_sx_inc), Some(next))
                            .with_label("Edit Socket Scale X"),
                    ),
                    cx,
                );
            }),
            move |this, val, cx| {
                let mut next = a_sx_edit;
                next.local_offset.scale.x = val.max(0.01);
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_sx_edit), Some(next))
                            .with_label("Edit Socket Scale X"),
                    ),
                    cx,
                );
            },
            cx,
        ));

        let a_sy_dec = attach;
        let a_sy_inc = attach;
        let a_sy_edit = attach;
        card = card.child(self.float_stepper_row(
            "svg-sock-att-sy",
            "Scale Y",
            entity,
            attach.local_offset.scale.y,
            cx.listener(move |this, _, _, cx| {
                let mut next = a_sy_dec;
                next.local_offset.scale.y = (next.local_offset.scale.y - 0.1).max(0.01);
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_sy_dec), Some(next))
                            .with_label("Edit Socket Scale Y"),
                    ),
                    cx,
                );
            }),
            cx.listener(move |this, _, _, cx| {
                let mut next = a_sy_inc;
                next.local_offset.scale.y += 0.1;
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_sy_inc), Some(next))
                            .with_label("Edit Socket Scale Y"),
                    ),
                    cx,
                );
            }),
            move |this, val, cx| {
                let mut next = a_sy_edit;
                next.local_offset.scale.y = val.max(0.01);
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::new(entity, Some(a_sy_edit), Some(next))
                            .with_label("Edit Socket Scale Y"),
                    ),
                    cx,
                );
            },
            cx,
        ));

        card.into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    fn render_scalar_slider(
        &self,
        id: &'static str,
        label: &'static str,
        entity: Entity,
        field: FieldKey,
        value: f32,
        min: f32,
        max: f32,
        is_integer: bool,
        display_text: String,
        edit_text: String,
        apply: Rc<dyn Fn(&mut InspectorPanel, f32, &mut Context<InspectorPanel>)>,
        on_text_commit: CommitFn,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let range = (max - min).max(f32::EPSILON);
        let t = ((value - min) / range).clamp(0.0, 1.0);
        let bounds_map = Rc::clone(&self.scalar_slider_bounds);
        let bounds_for_down = Rc::clone(&self.scalar_slider_bounds);
        let apply_down = Rc::clone(&apply);

        let track_canvas = canvas(
            move |bounds, _window, _cx| {
                bounds_map.borrow_mut().insert(id, bounds);
            },
            move |bounds, _state, window, _cx| {
                let left: f32 = bounds.origin.x.into();
                let top: f32 = bounds.origin.y.into();
                let width: f32 = bounds.size.width.into();
                let height: f32 = bounds.size.height.into();
                if width <= 0.0 || height <= 0.0 {
                    return;
                }
                window.paint_quad(fill(bounds, rgb(0x181b22)));
                let fill_w = (width * t).clamp(0.0, width);
                if fill_w > 0.0 {
                    window.paint_quad(fill(
                        Bounds::new(point(px(left), px(top)), size(px(fill_w), px(height))),
                        rgb(0x2563eb),
                    ));
                }
                let thumb_x = left + fill_w;
                window.paint_quad(fill(
                    Bounds::new(
                        point(
                            px((thumb_x - 2.0).clamp(left, (left + width - 4.0).max(left))),
                            px(top),
                        ),
                        size(px(4.0), px(height)),
                    ),
                    rgb(0xe2e8f0),
                ));
            },
        )
        .size_full();

        div()
            .flex()
            .items_center()
            .gap(px(5.0))
            .child(
                div()
                    .w(px(56.0))
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child(label),
            )
            .child(
                div()
                    .id(id)
                    .flex_1()
                    .min_w(px(40.0))
                    .h(px(14.0))
                    .rounded(px(3.0))
                    .border_1()
                    .border_color(rgb(0x2e3340))
                    .overflow_hidden()
                    .cursor_ew_resize()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, event: &gpui::MouseDownEvent, _window, cx| {
                            cx.stop_propagation();
                            this.commit_active_edit(cx);
                            if let Some(bounds) = bounds_for_down.borrow().get(id).copied() {
                                let track_left: f32 = bounds.origin.x.into();
                                let track_width: f32 = bounds.size.width.into();
                                if track_width > 1.0 {
                                    this.active_scalar_drag = Some(ActiveScalarDrag {
                                        entity,
                                        track_left,
                                        track_width,
                                        min,
                                        max,
                                        apply: Rc::clone(&apply_down),
                                    });
                                    let mouse_x: f32 = event.position.x.into();
                                    let click_t = ((mouse_x - track_left) / track_width).clamp(0.0, 1.0);
                                    let next_val = min + click_t * (max - min);
                                    apply_down(this, next_val, cx);
                                }
                            }
                        }),
                    )
                    .child(track_canvas),
            )
            .child(self.render_value_box(
                (id, 1usize),
                52.0,
                entity,
                field,
                display_text,
                edit_text,
                is_integer,
                on_text_commit,
                cx,
            ))
            .into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    fn render_audio_dropdown_row(
        &self,
        id: &'static str,
        label: &'static str,
        entity: Entity,
        dropdown: AudioDropdown,
        current_label: &'static str,
        options: Vec<(&'static str, bool, Rc<dyn Fn(&mut InspectorPanel, &mut Context<InspectorPanel>)>)>,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let is_open = self.open_audio_dropdown == Some((entity, dropdown));
        let mut container = div().flex().flex_col().gap(px(2.0)).child(
            div()
                .flex()
                .items_center()
                .gap(px(4.0))
                .child(
                    div()
                        .w(px(56.0))
                        .text_xs()
                        .text_color(rgb(0x94a3b8))
                        .child(label),
                )
                .child(
                    div()
                        .id(id)
                        .flex_1()
                        .min_w(px(0.0))
                        .px(px(6.0))
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .bg(if is_open {
                            rgb(0x1d4ed8)
                        } else {
                            rgb(0x181b22)
                        })
                        .border_1()
                        .border_color(if is_open {
                            rgb(0x3b82f6)
                        } else {
                            rgb(0x2e3340)
                        })
                        .hover(|s| s.border_color(rgb(0x475569)))
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.open_audio_dropdown =
                                if this.open_audio_dropdown == Some((entity, dropdown)) {
                                    None
                                } else {
                                    Some((entity, dropdown))
                                };
                            cx.notify();
                        }))
                        .child(current_label)
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(0x94a3b8))
                                .child(if is_open { "▴" } else { "▾" }),
                        ),
                ),
        );

        if is_open {
            let mut list = div()
                .ml(px(60.0))
                .flex()
                .flex_col()
                .gap(px(2.0))
                .p(px(4.0))
                .rounded(px(4.0))
                .bg(rgb(0x151922))
                .border_1()
                .border_color(rgb(0x334155));
            for (idx, (opt_label, is_selected, on_select)) in options.into_iter().enumerate() {
                list = list.child(
                    div()
                        .id((id, idx + 10))
                        .px(px(6.0))
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .bg(if is_selected {
                            rgb(0x1e3a8a)
                        } else {
                            rgb(0x1e2430)
                        })
                        .hover(|s| s.bg(rgb(0x334155)))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.open_audio_dropdown = None;
                            on_select(this, cx);
                        }))
                        .child(opt_label),
                );
            }
            container = container.child(list);
        }

        container.into_any_element()
    }

    fn render_audio_source_card(
        &self,
        entity: Entity,
        source: AudioSource,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("AudioSource");
        let remove_source = source.clone();
        let remove_btn = small_chip(
            "audio-source-remove",
            "Remove",
            false,
            cx.listener(move |this, _, _, cx| {
                this.open_audio_dropdown = None;
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::<AudioSource>::new(
                            entity,
                            Some(remove_source.clone()),
                            None,
                        )
                        .with_label("Remove AudioSource"),
                    ),
                    cx,
                );
            }),
        )
        .into_any_element();

        let mut card = section_card(
            "audio-source-toggle",
            "AudioSource",
            collapsed,
            Some(remove_btn),
            cx.listener(|this, _, _, cx| {
                this.toggle_component_collapsed("AudioSource", cx);
            }),
        );
        if collapsed {
            return card.into_any_element();
        }

        // Helper closure builder for undoable AudioSource updates.
        let update_source = move |this: &mut InspectorPanel,
                                  prev: AudioSource,
                                  next: AudioSource,
                                  label: &'static str,
                                  cx: &mut Context<InspectorPanel>| {
            if prev == next {
                return;
            }
            this.run_cmd(
                Box::new(
                    SetComponentCommand::<AudioSource>::new(entity, Some(prev), Some(next))
                        .with_label(label),
                ),
                cx,
            );
        };

        // --- Path picker / editable input ---
        let picker_open = self.open_audio_dropdown == Some((entity, AudioDropdown::PathPicker));
        let path_display = if source.path.is_empty() {
            "None (audio path)".to_string()
        } else {
            source.path.clone()
        };
        let path_edit_initial = source.path.clone();
        let prev_path = source.clone();
        let path_commit: CommitFn = Rc::new(move |this, text, cx| {
            let mut next = prev_path.clone();
            next.path = text.to_string();
            update_source(this, prev_path.clone(), next, "Set AudioSource Path", cx);
        });

        let mut path_row = div()
            .flex()
            .items_center()
            .gap(px(4.0))
            .child(
                div()
                    .w(px(56.0))
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child("Path"),
            )
            .child(
                div()
                    .flex_1()
                    .min_w(px(0.0))
                    .child(self.render_value_box_with_mode(
                        "audio-source-path-edit",
                        150.0,
                        entity,
                        FieldKey::Static("audio-source-path"),
                        path_display,
                        path_edit_initial,
                        EditMode::Text,
                        path_commit,
                        cx,
                    )),
            )
            .child(small_chip(
                "audio-source-browse",
                if picker_open { "Close" } else { "Browse" },
                picker_open,
                cx.listener(move |this, _, _, cx| {
                    this.open_audio_dropdown =
                        if this.open_audio_dropdown == Some((entity, AudioDropdown::PathPicker)) {
                            None
                        } else {
                            Some((entity, AudioDropdown::PathPicker))
                        };
                    cx.notify();
                }),
            ));

        if !source.path.is_empty() {
            let prev_clear = source.clone();
            path_row = path_row.child(small_chip(
                "audio-source-path-clear",
                "Clear",
                false,
                cx.listener(move |this, _, _, cx| {
                    this.open_audio_dropdown = None;
                    let mut next = prev_clear.clone();
                    next.path.clear();
                    update_source(this, prev_clear.clone(), next, "Clear AudioSource Path", cx);
                }),
            ));
        }
        card = card.child(path_row);

        if picker_open {
            let candidates = self.host.borrow().list_audio_assets();
            let mut list = div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .p(px(4.0))
                .rounded(px(4.0))
                .bg(rgb(0x151922))
                .border_1()
                .border_color(rgb(0x334155));
            if candidates.is_empty() {
                list = list.child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x64748b))
                        .child("No audio files in assets/"),
                );
            } else {
                for (idx, rel_path) in candidates.into_iter().enumerate() {
                    let is_selected = source.path == rel_path;
                    let path_for_click = rel_path.clone();
                    let prev_pick = source.clone();
                    list = list.child(
                        div()
                            .id(("audio-source-opt", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(if is_selected {
                                rgb(0x1e3a8a)
                            } else {
                                rgb(0x1e2430)
                            })
                            .hover(|s| s.bg(rgb(0x334155)))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .child(rel_path)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.open_audio_dropdown = None;
                                let mut next = prev_pick.clone();
                                next.path = path_for_click.clone();
                                update_source(
                                    this,
                                    prev_pick.clone(),
                                    next,
                                    "Assign AudioSource Path",
                                    cx,
                                );
                            })),
                    );
                }
            }
            card = card.child(list);
        }

        // --- Inline Play / Stop preview controls ---
        let preview_active = self.host.borrow().is_audio_preview_active();
        let play_path = source.path.clone();
        let preview_params = source.effective_voice_params(1.0);
        let can_play = !play_path.trim().is_empty();
        card = card.child(
            div()
                .flex()
                .items_center()
                .gap(px(4.0))
                .child(
                    div()
                        .w(px(56.0))
                        .text_xs()
                        .text_color(rgb(0x94a3b8))
                        .child("Preview"),
                )
                .child(small_chip(
                    "audio-source-preview-play",
                    if preview_active { "Replay" } else { "Play" },
                    preview_active && can_play,
                    cx.listener(move |this, _, _, cx| {
                        let trimmed = play_path.trim();
                        if trimmed.is_empty() {
                            return;
                        }
                        if let Err(err) = this
                            .host
                            .borrow_mut()
                            .audio_preview_play_with_params(trimmed, preview_params)
                        {
                            log::error!("Failed to preview audio '{trimmed}': {err}");
                        }
                        cx.emit(EditorChanged);
                        cx.notify();
                    }),
                ))
                .child(small_chip(
                    "audio-source-preview-stop",
                    "Stop",
                    false,
                    cx.listener(|this, _, _, cx| {
                        this.host.borrow_mut().audio_preview_stop();
                        cx.emit(EditorChanged);
                        cx.notify();
                    }),
                ))
                .when(!can_play, |el| {
                    el.child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x64748b))
                            .child("(no path)"),
                    )
                }),
        );

        // --- Bus dropdown ---
        let bus_options = AUDIO_BUS_OPTIONS
            .iter()
            .map(|&(bus_id, bus_label)| {
                let prev = source.clone();
                let is_sel = source.bus == bus_id;
                let on_sel: Rc<dyn Fn(&mut InspectorPanel, &mut Context<InspectorPanel>)> =
                    Rc::new(move |this, cx| {
                        let mut next = prev.clone();
                        next.bus = bus_id;
                        update_source(this, prev.clone(), next, "Set AudioSource Bus", cx);
                    });
                (bus_label, is_sel, on_sel)
            })
            .collect();
        card = card.child(self.render_audio_dropdown_row(
            "audio-source-bus",
            "Bus",
            entity,
            AudioDropdown::Bus,
            audio_bus_label(source.bus),
            bus_options,
            cx,
        ));

        // --- Time domain dropdown ---
        let domain_options = [
            (AudioTimeDomain::Scene, "Scene"),
            (AudioTimeDomain::Unscaled, "Unscaled"),
            (AudioTimeDomain::Ui, "Ui"),
        ]
        .into_iter()
        .map(|(domain, dom_label)| {
            let prev = source.clone();
            let is_sel = source.time_domain == domain;
            let on_sel: Rc<dyn Fn(&mut InspectorPanel, &mut Context<InspectorPanel>)> =
                Rc::new(move |this, cx| {
                    let mut next = prev.clone();
                    next.time_domain = domain;
                    update_source(this, prev.clone(), next, "Set AudioSource Time Domain", cx);
                });
            (dom_label, is_sel, on_sel)
        })
        .collect();
        card = card.child(self.render_audio_dropdown_row(
            "audio-source-domain",
            "Domain",
            entity,
            AudioDropdown::Domain,
            audio_time_domain_label(source.time_domain),
            domain_options,
            cx,
        ));

        // --- Volume / Pitch / Pan / Priority sliders ---
        let prev_vol_s = source.clone();
        let prev_vol_t = source.clone();
        card = card.child(self.render_scalar_slider(
            "audio-source-volume",
            "Volume",
            entity,
            FieldKey::Static("audio-source-volume"),
            clamp_audio_volume(source.volume),
            0.0,
            2.0,
            false,
            format!("{:.2}", source.volume),
            format_float_edit(source.volume as f64),
            Rc::new(move |this, val, cx| {
                let mut next = prev_vol_s.clone();
                next.volume = clamp_audio_volume(val);
                update_source(this, prev_vol_s.clone(), next, "Set AudioSource Volume", cx);
            }),
            Rc::new(move |this, text, cx| {
                if let Ok(parsed) = text.parse::<f32>()
                    && parsed.is_finite()
                {
                    let mut next = prev_vol_t.clone();
                    next.volume = parsed.max(0.0);
                    update_source(this, prev_vol_t.clone(), next, "Set AudioSource Volume", cx);
                }
            }),
            cx,
        ));

        let prev_pitch_s = source.clone();
        let prev_pitch_t = source.clone();
        card = card.child(self.render_scalar_slider(
            "audio-source-pitch",
            "Pitch",
            entity,
            FieldKey::Static("audio-source-pitch"),
            clamp_audio_pitch(source.pitch),
            0.05,
            8.0,
            false,
            format!("{:.2}", source.pitch),
            format_float_edit(source.pitch as f64),
            Rc::new(move |this, val, cx| {
                let mut next = prev_pitch_s.clone();
                next.pitch = clamp_audio_pitch(val);
                update_source(this, prev_pitch_s.clone(), next, "Set AudioSource Pitch", cx);
            }),
            Rc::new(move |this, text, cx| {
                if let Ok(parsed) = text.parse::<f32>()
                    && parsed.is_finite()
                {
                    let mut next = prev_pitch_t.clone();
                    next.pitch = clamp_audio_pitch(parsed);
                    update_source(this, prev_pitch_t.clone(), next, "Set AudioSource Pitch", cx);
                }
            }),
            cx,
        ));

        let prev_pan_s = source.clone();
        let prev_pan_t = source.clone();
        card = card.child(self.render_scalar_slider(
            "audio-source-pan",
            "Pan",
            entity,
            FieldKey::Static("audio-source-pan"),
            clamp_audio_pan(source.pan),
            -1.0,
            1.0,
            false,
            format!("{:.2}", source.pan),
            format_float_edit(source.pan as f64),
            Rc::new(move |this, val, cx| {
                let mut next = prev_pan_s.clone();
                next.pan = clamp_audio_pan(val);
                update_source(this, prev_pan_s.clone(), next, "Set AudioSource Pan", cx);
            }),
            Rc::new(move |this, text, cx| {
                if let Ok(parsed) = text.parse::<f32>()
                    && parsed.is_finite()
                {
                    let mut next = prev_pan_t.clone();
                    next.pan = clamp_audio_pan(parsed);
                    update_source(this, prev_pan_t.clone(), next, "Set AudioSource Pan", cx);
                }
            }),
            cx,
        ));

        let prev_prio_s = source.clone();
        let prev_prio_t = source.clone();
        card = card.child(self.render_scalar_slider(
            "audio-source-priority",
            "Priority",
            entity,
            FieldKey::Static("audio-source-priority"),
            source.priority as f32,
            0.0,
            255.0,
            true,
            source.priority.to_string(),
            source.priority.to_string(),
            Rc::new(move |this, val, cx| {
                let mut next = prev_prio_s.clone();
                next.priority = clamp_audio_priority(val);
                update_source(this, prev_prio_s.clone(), next, "Set AudioSource Priority", cx);
            }),
            Rc::new(move |this, text, cx| {
                if let Ok(parsed) = text.parse::<i64>() {
                    let mut next = prev_prio_t.clone();
                    next.priority = parsed.clamp(0, 255) as u8;
                    update_source(this, prev_prio_t.clone(), next, "Set AudioSource Priority", cx);
                }
            }),
            cx,
        ));

        // --- Playback toggles ---
        let prev_pos = source.clone();
        let prev_loop = source.clone();
        let prev_stream = source.clone();
        card = card.child(
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(4.0))
                .child(small_chip(
                    "audio-source-play-on-spawn",
                    if source.play_on_spawn {
                        "Play On Spawn: On"
                    } else {
                        "Play On Spawn: Off"
                    },
                    source.play_on_spawn,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_pos.clone();
                        next.play_on_spawn = !next.play_on_spawn;
                        update_source(
                            this,
                            prev_pos.clone(),
                            next,
                            "Toggle AudioSource Play On Spawn",
                            cx,
                        );
                    }),
                ))
                .child(small_chip(
                    "audio-source-looping",
                    if source.looping {
                        "Looping: On"
                    } else {
                        "Looping: Off"
                    },
                    source.looping,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_loop.clone();
                        next.looping = !next.looping;
                        update_source(
                            this,
                            prev_loop.clone(),
                            next,
                            "Toggle AudioSource Looping",
                            cx,
                        );
                    }),
                ))
                .child(small_chip(
                    "audio-source-streaming",
                    if source.streaming {
                        "Streaming: On"
                    } else {
                        "Streaming: Off"
                    },
                    source.streaming,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_stream.clone();
                        next.streaming = !next.streaming;
                        update_source(
                            this,
                            prev_stream.clone(),
                            next,
                            "Toggle AudioSource Streaming",
                            cx,
                        );
                    }),
                )),
        );

        // --- Underrun policy dropdown ---
        let underrun_options = [
            (UnderrunPolicy::FreezeCursor, "FreezeCursor"),
            (UnderrunPolicy::AdvanceCursor, "AdvanceCursor"),
        ]
        .into_iter()
        .map(|(policy, pol_label)| {
            let prev = source.clone();
            let is_sel = source.underrun_policy == policy;
            let on_sel: Rc<dyn Fn(&mut InspectorPanel, &mut Context<InspectorPanel>)> =
                Rc::new(move |this, cx| {
                    let mut next = prev.clone();
                    next.underrun_policy = policy;
                    update_source(
                        this,
                        prev.clone(),
                        next,
                        "Set AudioSource Underrun Policy",
                        cx,
                    );
                });
            (pol_label, is_sel, on_sel)
        })
        .collect();
        card = card.child(self.render_audio_dropdown_row(
            "audio-source-underrun",
            "Underrun",
            entity,
            AudioDropdown::UnderrunPolicy,
            underrun_policy_label(source.underrun_policy),
            underrun_options,
            cx,
        ));

        // --- Optional loop_region ---
        let prev_lr_toggle = source.clone();
        card = card.child(
            div()
                .flex()
                .items_center()
                .gap(px(4.0))
                .child(
                    div()
                        .w(px(56.0))
                        .text_xs()
                        .text_color(rgb(0x94a3b8))
                        .child("Loop Reg"),
                )
                .child(small_chip(
                    "audio-source-loop-region-toggle",
                    if source.loop_region.is_some() {
                        "Enabled"
                    } else {
                        "None"
                    },
                    source.loop_region.is_some(),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_lr_toggle.clone();
                        next.loop_region = if next.loop_region.is_some() {
                            None
                        } else {
                            Some(LoopRegion {
                                start_frame: 0,
                                end_frame: 48_000,
                            })
                        };
                        update_source(
                            this,
                            prev_lr_toggle.clone(),
                            next,
                            "Toggle AudioSource Loop Region",
                            cx,
                        );
                    }),
                )),
        );
        if let Some(region) = source.loop_region {
            let prev_lr_start = source.clone();
            let prev_lr_end = source.clone();
            card = card.child(
                div()
                    .pl(px(8.0))
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(3.0))
                            .child(div().text_xs().text_color(rgb(0x94a3b8)).child("Start"))
                            .child(self.render_value_box(
                                "audio-source-loop-start",
                                68.0,
                                entity,
                                FieldKey::Static("audio-source-loop-start"),
                                region.start_frame.to_string(),
                                region.start_frame.to_string(),
                                true,
                                Rc::new(move |this, text, cx| {
                                    if let Ok(parsed) = text.parse::<u64>() {
                                        let mut next = prev_lr_start.clone();
                                        let end = next
                                            .loop_region
                                            .map_or(parsed, |r| r.end_frame.max(parsed));
                                        next.loop_region = Some(LoopRegion {
                                            start_frame: parsed,
                                            end_frame: end,
                                        });
                                        update_source(
                                            this,
                                            prev_lr_start.clone(),
                                            next,
                                            "Set Loop Region Start",
                                            cx,
                                        );
                                    }
                                }),
                                cx,
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(3.0))
                            .child(div().text_xs().text_color(rgb(0x94a3b8)).child("End"))
                            .child(self.render_value_box(
                                "audio-source-loop-end",
                                68.0,
                                entity,
                                FieldKey::Static("audio-source-loop-end"),
                                region.end_frame.to_string(),
                                region.end_frame.to_string(),
                                true,
                                Rc::new(move |this, text, cx| {
                                    if let Ok(parsed) = text.parse::<u64>() {
                                        let mut next = prev_lr_end.clone();
                                        let start = next.loop_region.map_or(0, |r| r.start_frame);
                                        next.loop_region = Some(LoopRegion {
                                            start_frame: start,
                                            end_frame: parsed.max(start),
                                        });
                                        update_source(
                                            this,
                                            prev_lr_end.clone(),
                                            next,
                                            "Set Loop Region End",
                                            cx,
                                        );
                                    }
                                }),
                                cx,
                            )),
                    ),
            );
        }

        // --- SpatialMode switcher ---
        let current_spatial_kind = match source.spatial {
            SpatialMode::NonSpatial => 0u8,
            SpatialMode::Spatial2d(_) => 1u8,
            SpatialMode::Spatial3d(_) => 2u8,
        };
        let spatial_options = [
            (0u8, "NonSpatial"),
            (1u8, "Spatial2d"),
            (2u8, "Spatial3d"),
        ]
        .into_iter()
        .map(|(kind, sp_label)| {
            let prev = source.clone();
            let is_sel = current_spatial_kind == kind;
            let on_sel: Rc<dyn Fn(&mut InspectorPanel, &mut Context<InspectorPanel>)> =
                Rc::new(move |this, cx| {
                    let mut next = prev.clone();
                    next.spatial = switch_spatial_mode(prev.spatial, kind);
                    update_source(this, prev.clone(), next, "Set AudioSource Spatial Mode", cx);
                });
            (sp_label, is_sel, on_sel)
        })
        .collect();
        card = card.child(self.render_audio_dropdown_row(
            "audio-source-spatial",
            "Spatial",
            entity,
            AudioDropdown::Spatial,
            spatial_mode_label(source.spatial),
            spatial_options,
            cx,
        ));

        // --- Spatial attenuation parameters ---
        match source.spatial {
            SpatialMode::NonSpatial => {}
            SpatialMode::Spatial2d(s) => {
                let mut spatial_box = div()
                    .pl(px(8.0))
                    .border_l_1()
                    .border_color(rgb(0x334155))
                    .flex()
                    .flex_col()
                    .gap(px(4.0));

                let atten_opts = [
                    (AttenuationModel::InverseDistance, "InverseDistance"),
                    (AttenuationModel::Linear, "Linear"),
                    (AttenuationModel::Exponential, "Exponential"),
                ]
                .into_iter()
                .map(|(model, m_label)| {
                    let prev = source.clone();
                    let is_sel = s.attenuation == model;
                    let on_sel: Rc<dyn Fn(&mut InspectorPanel, &mut Context<InspectorPanel>)> =
                        Rc::new(move |this, cx| {
                            let mut next = prev.clone();
                            let mut ns = s;
                            ns.attenuation = model;
                            next.spatial = SpatialMode::Spatial2d(ns);
                            update_source(this, prev.clone(), next, "Set Attenuation Model", cx);
                        });
                    (m_label, is_sel, on_sel)
                })
                .collect();
                spatial_box = spatial_box.child(self.render_audio_dropdown_row(
                    "audio-s2d-atten",
                    "Curve",
                    entity,
                    AudioDropdown::Attenuation,
                    attenuation_model_label(s.attenuation),
                    atten_opts,
                    cx,
                ));

                let prev_ref = source.clone();
                let prev_ref_dec = source.clone();
                let prev_ref_inc = source.clone();
                spatial_box = spatial_box.child(self.float_stepper_row(
                    "audio-s2d-ref",
                    "Ref Dist",
                    entity,
                    s.ref_distance,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_ref_dec.clone();
                        let mut ns = s;
                        ns.ref_distance = (ns.ref_distance - 0.5).max(0.01);
                        ns.max_distance = ns.max_distance.max(ns.ref_distance + 0.01);
                        next.spatial = SpatialMode::Spatial2d(ns);
                        update_source(this, prev_ref_dec.clone(), next, "Set Ref Distance", cx);
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_ref_inc.clone();
                        let mut ns = s;
                        ns.ref_distance = (ns.ref_distance + 0.5).max(0.01);
                        ns.max_distance = ns.max_distance.max(ns.ref_distance + 0.01);
                        next.spatial = SpatialMode::Spatial2d(ns);
                        update_source(this, prev_ref_inc.clone(), next, "Set Ref Distance", cx);
                    }),
                    move |this, val, cx| {
                        let mut next = prev_ref.clone();
                        let mut ns = s;
                        ns.ref_distance = val.max(0.01);
                        ns.max_distance = ns.max_distance.max(ns.ref_distance + 0.01);
                        next.spatial = SpatialMode::Spatial2d(ns);
                        update_source(this, prev_ref.clone(), next, "Set Ref Distance", cx);
                    },
                    cx,
                ));

                let prev_max = source.clone();
                let prev_max_dec = source.clone();
                let prev_max_inc = source.clone();
                spatial_box = spatial_box.child(self.float_stepper_row(
                    "audio-s2d-max",
                    "Max Dist",
                    entity,
                    s.max_distance,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_max_dec.clone();
                        let mut ns = s;
                        ns.max_distance = (ns.max_distance - 1.0).max(ns.ref_distance + 0.01);
                        next.spatial = SpatialMode::Spatial2d(ns);
                        update_source(this, prev_max_dec.clone(), next, "Set Max Distance", cx);
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_max_inc.clone();
                        let mut ns = s;
                        ns.max_distance = (ns.max_distance + 1.0).max(ns.ref_distance + 0.01);
                        next.spatial = SpatialMode::Spatial2d(ns);
                        update_source(this, prev_max_inc.clone(), next, "Set Max Distance", cx);
                    }),
                    move |this, val, cx| {
                        let mut next = prev_max.clone();
                        let mut ns = s;
                        ns.max_distance = val.max(ns.ref_distance + 0.01);
                        next.spatial = SpatialMode::Spatial2d(ns);
                        update_source(this, prev_max.clone(), next, "Set Max Distance", cx);
                    },
                    cx,
                ));

                let prev_rol = source.clone();
                let prev_rol_dec = source.clone();
                let prev_rol_inc = source.clone();
                spatial_box = spatial_box.child(self.float_stepper_row(
                    "audio-s2d-rolloff",
                    "Rolloff",
                    entity,
                    s.rolloff,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_rol_dec.clone();
                        let mut ns = s;
                        ns.rolloff = (ns.rolloff - 0.1).max(0.0);
                        next.spatial = SpatialMode::Spatial2d(ns);
                        update_source(this, prev_rol_dec.clone(), next, "Set Rolloff", cx);
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_rol_inc.clone();
                        let mut ns = s;
                        ns.rolloff = (ns.rolloff + 0.1).max(0.0);
                        next.spatial = SpatialMode::Spatial2d(ns);
                        update_source(this, prev_rol_inc.clone(), next, "Set Rolloff", cx);
                    }),
                    move |this, val, cx| {
                        let mut next = prev_rol.clone();
                        let mut ns = s;
                        ns.rolloff = val.max(0.0);
                        next.spatial = SpatialMode::Spatial2d(ns);
                        update_source(this, prev_rol.clone(), next, "Set Rolloff", cx);
                    },
                    cx,
                ));

                let prev_pan_d = source.clone();
                let prev_pan_d_dec = source.clone();
                let prev_pan_d_inc = source.clone();
                spatial_box = spatial_box.child(self.float_stepper_row(
                    "audio-s2d-pandist",
                    "Pan Dist",
                    entity,
                    s.pan_distance,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_pan_d_dec.clone();
                        let mut ns = s;
                        ns.pan_distance = (ns.pan_distance - 0.5).max(0.01);
                        next.spatial = SpatialMode::Spatial2d(ns);
                        update_source(this, prev_pan_d_dec.clone(), next, "Set Pan Distance", cx);
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_pan_d_inc.clone();
                        let mut ns = s;
                        ns.pan_distance = (ns.pan_distance + 0.5).max(0.01);
                        next.spatial = SpatialMode::Spatial2d(ns);
                        update_source(this, prev_pan_d_inc.clone(), next, "Set Pan Distance", cx);
                    }),
                    move |this, val, cx| {
                        let mut next = prev_pan_d.clone();
                        let mut ns = s;
                        ns.pan_distance = val.max(0.01);
                        next.spatial = SpatialMode::Spatial2d(ns);
                        update_source(this, prev_pan_d.clone(), next, "Set Pan Distance", cx);
                    },
                    cx,
                ));

                let beyond_opts = [
                    (BeyondMaxDistancePolicy::Mute, "Mute"),
                    (BeyondMaxDistancePolicy::ClampMinGain(0.1), "ClampMinGain"),
                    (BeyondMaxDistancePolicy::Virtualize, "Virtualize"),
                ]
                .into_iter()
                .map(|(pol, p_label)| {
                    let prev = source.clone();
                    let is_sel = std::mem::discriminant(&s.beyond_max)
                        == std::mem::discriminant(&pol);
                    let on_sel: Rc<dyn Fn(&mut InspectorPanel, &mut Context<InspectorPanel>)> =
                        Rc::new(move |this, cx| {
                            let mut next = prev.clone();
                            let mut ns = s;
                            ns.beyond_max = pol;
                            next.spatial = SpatialMode::Spatial2d(ns);
                            update_source(
                                this,
                                prev.clone(),
                                next,
                                "Set Beyond Max Policy",
                                cx,
                            );
                        });
                    (p_label, is_sel, on_sel)
                })
                .collect();
                spatial_box = spatial_box.child(self.render_audio_dropdown_row(
                    "audio-s2d-beyond",
                    "Beyond",
                    entity,
                    AudioDropdown::BeyondMax,
                    beyond_max_label(s.beyond_max),
                    beyond_opts,
                    cx,
                ));
                if let BeyondMaxDistancePolicy::ClampMinGain(min_gain) = s.beyond_max {
                    let prev_mg = source.clone();
                    let prev_mg_dec = source.clone();
                    let prev_mg_inc = source.clone();
                    spatial_box = spatial_box.child(self.float_stepper_row(
                        "audio-s2d-mingain",
                        "Min Gain",
                        entity,
                        min_gain,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = prev_mg_dec.clone();
                            let mut ns = s;
                            ns.beyond_max = BeyondMaxDistancePolicy::ClampMinGain(
                                (min_gain - 0.05).clamp(0.0, 1.0),
                            );
                            next.spatial = SpatialMode::Spatial2d(ns);
                            update_source(this, prev_mg_dec.clone(), next, "Set Min Gain", cx);
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = prev_mg_inc.clone();
                            let mut ns = s;
                            ns.beyond_max = BeyondMaxDistancePolicy::ClampMinGain(
                                (min_gain + 0.05).clamp(0.0, 1.0),
                            );
                            next.spatial = SpatialMode::Spatial2d(ns);
                            update_source(this, prev_mg_inc.clone(), next, "Set Min Gain", cx);
                        }),
                        move |this, val, cx| {
                            let mut next = prev_mg.clone();
                            let mut ns = s;
                            ns.beyond_max =
                                BeyondMaxDistancePolicy::ClampMinGain(val.clamp(0.0, 1.0));
                            next.spatial = SpatialMode::Spatial2d(ns);
                            update_source(this, prev_mg.clone(), next, "Set Min Gain", cx);
                        },
                        cx,
                    ));
                }

                let prev_dop = source.clone();
                spatial_box = spatial_box.child(small_chip(
                    "audio-s2d-doppler",
                    if s.doppler_enabled {
                        "Doppler: On"
                    } else {
                        "Doppler: Off"
                    },
                    s.doppler_enabled,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_dop.clone();
                        let mut ns = s;
                        ns.doppler_enabled = !ns.doppler_enabled;
                        next.spatial = SpatialMode::Spatial2d(ns);
                        update_source(this, prev_dop.clone(), next, "Toggle Doppler", cx);
                    }),
                ));

                card = card.child(spatial_box);
            }
            SpatialMode::Spatial3d(s) => {
                let mut spatial_box = div()
                    .pl(px(8.0))
                    .border_l_1()
                    .border_color(rgb(0x334155))
                    .flex()
                    .flex_col()
                    .gap(px(4.0));

                let atten_opts = [
                    (AttenuationModel::InverseDistance, "InverseDistance"),
                    (AttenuationModel::Linear, "Linear"),
                    (AttenuationModel::Exponential, "Exponential"),
                ]
                .into_iter()
                .map(|(model, m_label)| {
                    let prev = source.clone();
                    let is_sel = s.attenuation == model;
                    let on_sel: Rc<dyn Fn(&mut InspectorPanel, &mut Context<InspectorPanel>)> =
                        Rc::new(move |this, cx| {
                            let mut next = prev.clone();
                            let mut ns = s;
                            ns.attenuation = model;
                            next.spatial = SpatialMode::Spatial3d(ns);
                            update_source(this, prev.clone(), next, "Set Attenuation Model", cx);
                        });
                    (m_label, is_sel, on_sel)
                })
                .collect();
                spatial_box = spatial_box.child(self.render_audio_dropdown_row(
                    "audio-s3d-atten",
                    "Curve",
                    entity,
                    AudioDropdown::Attenuation,
                    attenuation_model_label(s.attenuation),
                    atten_opts,
                    cx,
                ));

                let prev_ref = source.clone();
                let prev_ref_dec = source.clone();
                let prev_ref_inc = source.clone();
                spatial_box = spatial_box.child(self.float_stepper_row(
                    "audio-s3d-ref",
                    "Ref Dist",
                    entity,
                    s.ref_distance,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_ref_dec.clone();
                        let mut ns = s;
                        ns.ref_distance = (ns.ref_distance - 0.5).max(0.01);
                        ns.max_distance = ns.max_distance.max(ns.ref_distance + 0.01);
                        next.spatial = SpatialMode::Spatial3d(ns);
                        update_source(this, prev_ref_dec.clone(), next, "Set Ref Distance", cx);
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_ref_inc.clone();
                        let mut ns = s;
                        ns.ref_distance = (ns.ref_distance + 0.5).max(0.01);
                        ns.max_distance = ns.max_distance.max(ns.ref_distance + 0.01);
                        next.spatial = SpatialMode::Spatial3d(ns);
                        update_source(this, prev_ref_inc.clone(), next, "Set Ref Distance", cx);
                    }),
                    move |this, val, cx| {
                        let mut next = prev_ref.clone();
                        let mut ns = s;
                        ns.ref_distance = val.max(0.01);
                        ns.max_distance = ns.max_distance.max(ns.ref_distance + 0.01);
                        next.spatial = SpatialMode::Spatial3d(ns);
                        update_source(this, prev_ref.clone(), next, "Set Ref Distance", cx);
                    },
                    cx,
                ));

                let prev_max = source.clone();
                let prev_max_dec = source.clone();
                let prev_max_inc = source.clone();
                spatial_box = spatial_box.child(self.float_stepper_row(
                    "audio-s3d-max",
                    "Max Dist",
                    entity,
                    s.max_distance,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_max_dec.clone();
                        let mut ns = s;
                        ns.max_distance = (ns.max_distance - 1.0).max(ns.ref_distance + 0.01);
                        next.spatial = SpatialMode::Spatial3d(ns);
                        update_source(this, prev_max_dec.clone(), next, "Set Max Distance", cx);
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_max_inc.clone();
                        let mut ns = s;
                        ns.max_distance = (ns.max_distance + 1.0).max(ns.ref_distance + 0.01);
                        next.spatial = SpatialMode::Spatial3d(ns);
                        update_source(this, prev_max_inc.clone(), next, "Set Max Distance", cx);
                    }),
                    move |this, val, cx| {
                        let mut next = prev_max.clone();
                        let mut ns = s;
                        ns.max_distance = val.max(ns.ref_distance + 0.01);
                        next.spatial = SpatialMode::Spatial3d(ns);
                        update_source(this, prev_max.clone(), next, "Set Max Distance", cx);
                    },
                    cx,
                ));

                let prev_rol = source.clone();
                let prev_rol_dec = source.clone();
                let prev_rol_inc = source.clone();
                spatial_box = spatial_box.child(self.float_stepper_row(
                    "audio-s3d-rolloff",
                    "Rolloff",
                    entity,
                    s.rolloff,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_rol_dec.clone();
                        let mut ns = s;
                        ns.rolloff = (ns.rolloff - 0.1).max(0.0);
                        next.spatial = SpatialMode::Spatial3d(ns);
                        update_source(this, prev_rol_dec.clone(), next, "Set Rolloff", cx);
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = prev_rol_inc.clone();
                        let mut ns = s;
                        ns.rolloff = (ns.rolloff + 0.1).max(0.0);
                        next.spatial = SpatialMode::Spatial3d(ns);
                        update_source(this, prev_rol_inc.clone(), next, "Set Rolloff", cx);
                    }),
                    move |this, val, cx| {
                        let mut next = prev_rol.clone();
                        let mut ns = s;
                        ns.rolloff = val.max(0.0);
                        next.spatial = SpatialMode::Spatial3d(ns);
                        update_source(this, prev_rol.clone(), next, "Set Rolloff", cx);
                    },
                    cx,
                ));

                let beyond_opts = [
                    (BeyondMaxDistancePolicy::Mute, "Mute"),
                    (BeyondMaxDistancePolicy::ClampMinGain(0.1), "ClampMinGain"),
                    (BeyondMaxDistancePolicy::Virtualize, "Virtualize"),
                ]
                .into_iter()
                .map(|(pol, p_label)| {
                    let prev = source.clone();
                    let is_sel = std::mem::discriminant(&s.beyond_max)
                        == std::mem::discriminant(&pol);
                    let on_sel: Rc<dyn Fn(&mut InspectorPanel, &mut Context<InspectorPanel>)> =
                        Rc::new(move |this, cx| {
                            let mut next = prev.clone();
                            let mut ns = s;
                            ns.beyond_max = pol;
                            next.spatial = SpatialMode::Spatial3d(ns);
                            update_source(
                                this,
                                prev.clone(),
                                next,
                                "Set Beyond Max Policy",
                                cx,
                            );
                        });
                    (p_label, is_sel, on_sel)
                })
                .collect();
                spatial_box = spatial_box.child(self.render_audio_dropdown_row(
                    "audio-s3d-beyond",
                    "Beyond",
                    entity,
                    AudioDropdown::BeyondMax,
                    beyond_max_label(s.beyond_max),
                    beyond_opts,
                    cx,
                ));
                if let BeyondMaxDistancePolicy::ClampMinGain(min_gain) = s.beyond_max {
                    let prev_mg = source.clone();
                    let prev_mg_dec = source.clone();
                    let prev_mg_inc = source.clone();
                    spatial_box = spatial_box.child(self.float_stepper_row(
                        "audio-s3d-mingain",
                        "Min Gain",
                        entity,
                        min_gain,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = prev_mg_dec.clone();
                            let mut ns = s;
                            ns.beyond_max = BeyondMaxDistancePolicy::ClampMinGain(
                                (min_gain - 0.05).clamp(0.0, 1.0),
                            );
                            next.spatial = SpatialMode::Spatial3d(ns);
                            update_source(this, prev_mg_dec.clone(), next, "Set Min Gain", cx);
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = prev_mg_inc.clone();
                            let mut ns = s;
                            ns.beyond_max = BeyondMaxDistancePolicy::ClampMinGain(
                                (min_gain + 0.05).clamp(0.0, 1.0),
                            );
                            next.spatial = SpatialMode::Spatial3d(ns);
                            update_source(this, prev_mg_inc.clone(), next, "Set Min Gain", cx);
                        }),
                        move |this, val, cx| {
                            let mut next = prev_mg.clone();
                            let mut ns = s;
                            ns.beyond_max =
                                BeyondMaxDistancePolicy::ClampMinGain(val.clamp(0.0, 1.0));
                            next.spatial = SpatialMode::Spatial3d(ns);
                            update_source(this, prev_mg.clone(), next, "Set Min Gain", cx);
                        },
                        cx,
                    ));
                }

                let prev_cone_t = source.clone();
                spatial_box = spatial_box.child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .child(small_chip(
                            "audio-s3d-cone-toggle",
                            if s.cone.is_some() {
                                "Cone: On"
                            } else {
                                "Cone: Off"
                            },
                            s.cone.is_some(),
                            cx.listener(move |this, _, _, cx| {
                                let mut next = prev_cone_t.clone();
                                let mut ns = s;
                                ns.cone = if ns.cone.is_some() {
                                    None
                                } else {
                                    Some(DirectionalCone::default())
                                };
                                next.spatial = SpatialMode::Spatial3d(ns);
                                update_source(
                                    this,
                                    prev_cone_t.clone(),
                                    next,
                                    "Toggle Directional Cone",
                                    cx,
                                );
                            }),
                        ))
                        .child({
                            let prev_dop = source.clone();
                            small_chip(
                                "audio-s3d-doppler",
                                if s.doppler_enabled {
                                    "Doppler: On"
                                } else {
                                    "Doppler: Off"
                                },
                                s.doppler_enabled,
                                cx.listener(move |this, _, _, cx| {
                                    let mut next = prev_dop.clone();
                                    let mut ns = s;
                                    ns.doppler_enabled = !ns.doppler_enabled;
                                    next.spatial = SpatialMode::Spatial3d(ns);
                                    update_source(
                                        this,
                                        prev_dop.clone(),
                                        next,
                                        "Toggle Doppler",
                                        cx,
                                    );
                                }),
                            )
                        }),
                );

                if let Some(cone) = s.cone {
                    let prev_in = source.clone();
                    let prev_in_dec = source.clone();
                    let prev_in_inc = source.clone();
                    let inner_deg = cone.inner_cone_angle.to_degrees();
                    let outer_deg = cone.outer_cone_angle.to_degrees();
                    spatial_box = spatial_box.child(self.float_stepper_row(
                        "audio-s3d-cone-inner",
                        "Inner °",
                        entity,
                        inner_deg,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = prev_in_dec.clone();
                            let mut ns = s;
                            let inner = (inner_deg - 5.0).clamp(0.0, outer_deg).to_radians();
                            ns.cone = Some(DirectionalCone {
                                inner_cone_angle: inner,
                                ..cone
                            });
                            next.spatial = SpatialMode::Spatial3d(ns);
                            update_source(this, prev_in_dec.clone(), next, "Set Inner Cone", cx);
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = prev_in_inc.clone();
                            let mut ns = s;
                            let inner = (inner_deg + 5.0).clamp(0.0, outer_deg).to_radians();
                            ns.cone = Some(DirectionalCone {
                                inner_cone_angle: inner,
                                ..cone
                            });
                            next.spatial = SpatialMode::Spatial3d(ns);
                            update_source(this, prev_in_inc.clone(), next, "Set Inner Cone", cx);
                        }),
                        move |this, val, cx| {
                            let mut next = prev_in.clone();
                            let mut ns = s;
                            let inner = val.clamp(0.0, outer_deg).to_radians();
                            ns.cone = Some(DirectionalCone {
                                inner_cone_angle: inner,
                                ..cone
                            });
                            next.spatial = SpatialMode::Spatial3d(ns);
                            update_source(this, prev_in.clone(), next, "Set Inner Cone", cx);
                        },
                        cx,
                    ));

                    let prev_out = source.clone();
                    let prev_out_dec = source.clone();
                    let prev_out_inc = source.clone();
                    spatial_box = spatial_box.child(self.float_stepper_row(
                        "audio-s3d-cone-outer",
                        "Outer °",
                        entity,
                        outer_deg,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = prev_out_dec.clone();
                            let mut ns = s;
                            let outer = (outer_deg - 5.0).clamp(inner_deg, 360.0).to_radians();
                            ns.cone = Some(DirectionalCone {
                                outer_cone_angle: outer,
                                ..cone
                            });
                            next.spatial = SpatialMode::Spatial3d(ns);
                            update_source(this, prev_out_dec.clone(), next, "Set Outer Cone", cx);
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = prev_out_inc.clone();
                            let mut ns = s;
                            let outer = (outer_deg + 5.0).clamp(inner_deg, 360.0).to_radians();
                            ns.cone = Some(DirectionalCone {
                                outer_cone_angle: outer,
                                ..cone
                            });
                            next.spatial = SpatialMode::Spatial3d(ns);
                            update_source(this, prev_out_inc.clone(), next, "Set Outer Cone", cx);
                        }),
                        move |this, val, cx| {
                            let mut next = prev_out.clone();
                            let mut ns = s;
                            let outer = val.clamp(inner_deg, 360.0).to_radians();
                            ns.cone = Some(DirectionalCone {
                                outer_cone_angle: outer,
                                ..cone
                            });
                            next.spatial = SpatialMode::Spatial3d(ns);
                            update_source(this, prev_out.clone(), next, "Set Outer Cone", cx);
                        },
                        cx,
                    ));

                    let prev_og = source.clone();
                    let prev_og_dec = source.clone();
                    let prev_og_inc = source.clone();
                    spatial_box = spatial_box.child(self.float_stepper_row(
                        "audio-s3d-cone-gain",
                        "Outer Gain",
                        entity,
                        cone.outer_cone_gain,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = prev_og_dec.clone();
                            let mut ns = s;
                            ns.cone = Some(DirectionalCone {
                                outer_cone_gain: (cone.outer_cone_gain - 0.05).clamp(0.0, 1.0),
                                ..cone
                            });
                            next.spatial = SpatialMode::Spatial3d(ns);
                            update_source(this, prev_og_dec.clone(), next, "Set Outer Cone Gain", cx);
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = prev_og_inc.clone();
                            let mut ns = s;
                            ns.cone = Some(DirectionalCone {
                                outer_cone_gain: (cone.outer_cone_gain + 0.05).clamp(0.0, 1.0),
                                ..cone
                            });
                            next.spatial = SpatialMode::Spatial3d(ns);
                            update_source(this, prev_og_inc.clone(), next, "Set Outer Cone Gain", cx);
                        }),
                        move |this, val, cx| {
                            let mut next = prev_og.clone();
                            let mut ns = s;
                            ns.cone = Some(DirectionalCone {
                                outer_cone_gain: val.clamp(0.0, 1.0),
                                ..cone
                            });
                            next.spatial = SpatialMode::Spatial3d(ns);
                            update_source(this, prev_og.clone(), next, "Set Outer Cone Gain", cx);
                        },
                        cx,
                    ));
                }

                card = card.child(spatial_box);
            }
        }

        card.into_any_element()
    }

    fn render_audio_listener_card(
        &self,
        entity: Entity,
        listener: AudioListener,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("AudioListener");
        let remove_btn = small_chip(
            "audio-listener-remove",
            "Remove",
            false,
            cx.listener(move |this, _, _, cx| {
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::<AudioListener>::new(entity, Some(listener), None)
                            .with_label("Remove AudioListener"),
                    ),
                    cx,
                );
            }),
        )
        .into_any_element();

        let mut card = section_card(
            "audio-listener-toggle",
            "AudioListener",
            collapsed,
            Some(remove_btn),
            cx.listener(|this, _, _, cx| {
                this.toggle_component_collapsed("AudioListener", cx);
            }),
        );
        if collapsed {
            return card.into_any_element();
        }

        card = card.child(
            div()
                .flex()
                .items_center()
                .gap(px(4.0))
                .child(small_chip(
                    "audio-listener-enabled",
                    if listener.enabled {
                        "Enabled: On"
                    } else {
                        "Enabled: Off"
                    },
                    listener.enabled,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = listener;
                        next.enabled = !next.enabled;
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::<AudioListener>::new(
                                    entity,
                                    Some(listener),
                                    Some(next),
                                )
                                .with_label("Toggle AudioListener Enabled"),
                            ),
                            cx,
                        );
                    }),
                ))
                .child(small_chip(
                    "audio-listener-is-2d",
                    if listener.is_2d { "2D: On" } else { "2D: Off" },
                    listener.is_2d,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = listener;
                        next.is_2d = !next.is_2d;
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::<AudioListener>::new(
                                    entity,
                                    Some(listener),
                                    Some(next),
                                )
                                .with_label("Toggle AudioListener 2D"),
                            ),
                            cx,
                        );
                    }),
                )),
        );

        let mask_u32 = (listener.layer_mask.0 & 0xFFFF_FFFF) as u32;
        card = card.child(self.render_layer_mask_editor(
            "audio-listener-layer-mask",
            "Layer Mask",
            Some(entity),
            mask_u32,
            Rc::new(move |this, next_mask, cx| {
                let mut next = listener;
                next.layer_mask = merge_audio_listener_layer_mask(listener.layer_mask, next_mask);
                this.run_cmd(
                    Box::new(
                        SetComponentCommand::<AudioListener>::new(
                            entity,
                            Some(listener),
                            Some(next),
                        )
                        .with_label("Set AudioListener Layer Mask"),
                    ),
                    cx,
                );
            }),
            cx,
        ));

        card.into_any_element()
    }

    fn render_camera_2d_card(
        &self,
        entity: Entity,
        cam: Camera2d,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains("Camera2d");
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
                            Box::new(SetCamera2dCommand::new(entity, Some(cam), None)),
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
        let is_fixed_h = matches!(cam.scaling, ScalingMode2d::FixedHeight(_));
        let is_fixed_w = matches!(cam.scaling, ScalingMode2d::FixedWidth(_));
        let is_ppu = matches!(cam.scaling, ScalingMode2d::PixelsPerUnit { .. });

        let (rw, rh) = cam.render_target_dimensions();
        let eff_ppu = cam.effective_ppu();
        let round2 = |v: f32| (v * 100.0).round() / 100.0;

        let mut card = card
            .child(small_chip(
                "cam2d-active",
                if cam.active { "Active" } else { "Inactive" },
                cam.active,
                cx.listener(move |this, _, _, cx| {
                    let mut next = cam;
                    next.active = !next.active;
                    this.run_cmd(
                        Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                        cx,
                    );
                }),
            ))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(4.0))
                    .child(small_chip(
                        "cam2d-mode-fixed-h",
                        "Fixed Height",
                        is_fixed_h,
                        cx.listener(move |this, _, _, cx| {
                            if is_fixed_h {
                                return;
                            }
                            let height = round2((rh as f32 / eff_ppu).max(0.1));
                            let mut next = cam;
                            next.scaling = ScalingMode2d::FixedHeight(height);
                            this.run_cmd(
                                Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                                cx,
                            );
                        }),
                    ))
                    .child(small_chip(
                        "cam2d-mode-fixed-w",
                        "Fixed Width",
                        is_fixed_w,
                        cx.listener(move |this, _, _, cx| {
                            if is_fixed_w {
                                return;
                            }
                            let width = round2((rw as f32 / eff_ppu).max(0.1));
                            let mut next = cam;
                            next.scaling = ScalingMode2d::FixedWidth(width);
                            this.run_cmd(
                                Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                                cx,
                            );
                        }),
                    ))
                    .child(small_chip(
                        "cam2d-mode-ppu",
                        "PPU",
                        is_ppu,
                        cx.listener(move |this, _, _, cx| {
                            if is_ppu {
                                return;
                            }
                            let ppu = round2(eff_ppu.max(0.1));
                            let mut next = cam;
                            next.scaling = ScalingMode2d::PixelsPerUnit {
                                ppu,
                                zoom: 1.0,
                                use_dpi_scale: false,
                            };
                            this.run_cmd(
                                Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                                cx,
                            );
                        }),
                    )),
            );

        match cam.scaling {
            ScalingMode2d::FixedHeight(height) => {
                card = card.child(self.float_stepper_row(
                    "cam2d-fixed-h",
                    "Height",
                    entity,
                    height,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = cam;
                        next.scaling = ScalingMode2d::FixedHeight((height - 1.0).max(0.1));
                        this.run_cmd(
                            Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = cam;
                        next.scaling = ScalingMode2d::FixedHeight((height + 1.0).max(0.1));
                        this.run_cmd(
                            Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                            cx,
                        );
                    }),
                    move |this, val, cx| {
                        let mut next = cam;
                        next.scaling = ScalingMode2d::FixedHeight(val.max(0.1));
                        this.run_cmd(
                            Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                            cx,
                        );
                    },
                    cx,
                ));
            }
            ScalingMode2d::FixedWidth(width) => {
                card = card.child(self.float_stepper_row(
                    "cam2d-fixed-w",
                    "Width",
                    entity,
                    width,
                    cx.listener(move |this, _, _, cx| {
                        let mut next = cam;
                        next.scaling = ScalingMode2d::FixedWidth((width - 1.0).max(0.1));
                        this.run_cmd(
                            Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                            cx,
                        );
                    }),
                    cx.listener(move |this, _, _, cx| {
                        let mut next = cam;
                        next.scaling = ScalingMode2d::FixedWidth((width + 1.0).max(0.1));
                        this.run_cmd(
                            Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                            cx,
                        );
                    }),
                    move |this, val, cx| {
                        let mut next = cam;
                        next.scaling = ScalingMode2d::FixedWidth(val.max(0.1));
                        this.run_cmd(
                            Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                            cx,
                        );
                    },
                    cx,
                ));
            }
            ScalingMode2d::PixelsPerUnit {
                ppu,
                zoom,
                use_dpi_scale,
            } => {
                card = card
                    .child(self.float_stepper_row(
                        "cam2d-ppu",
                        "PPU",
                        entity,
                        ppu,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = cam;
                            next.scaling = ScalingMode2d::PixelsPerUnit {
                                ppu: (ppu - 4.0).max(0.1),
                                zoom,
                                use_dpi_scale,
                            };
                            this.run_cmd(
                                Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                                cx,
                            );
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = cam;
                            next.scaling = ScalingMode2d::PixelsPerUnit {
                                ppu: (ppu + 4.0).max(0.1),
                                zoom,
                                use_dpi_scale,
                            };
                            this.run_cmd(
                                Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                                cx,
                            );
                        }),
                        move |this, val, cx| {
                            let mut next = cam;
                            next.scaling = ScalingMode2d::PixelsPerUnit {
                                ppu: val.max(0.1),
                                zoom,
                                use_dpi_scale,
                            };
                            this.run_cmd(
                                Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                                cx,
                            );
                        },
                        cx,
                    ))
                    .child(self.float_stepper_row(
                        "cam2d-zoom",
                        "Zoom",
                        entity,
                        zoom,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = cam;
                            next.scaling = ScalingMode2d::PixelsPerUnit {
                                ppu,
                                zoom: (zoom - 0.25).max(0.05),
                                use_dpi_scale,
                            };
                            this.run_cmd(
                                Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                                cx,
                            );
                        }),
                        cx.listener(move |this, _, _, cx| {
                            let mut next = cam;
                            next.scaling = ScalingMode2d::PixelsPerUnit {
                                ppu,
                                zoom: (zoom + 0.25).max(0.05),
                                use_dpi_scale,
                            };
                            this.run_cmd(
                                Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                                cx,
                            );
                        }),
                        move |this, val, cx| {
                            let mut next = cam;
                            next.scaling = ScalingMode2d::PixelsPerUnit {
                                ppu,
                                zoom: val.max(0.05),
                                use_dpi_scale,
                            };
                            this.run_cmd(
                                Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                                cx,
                            );
                        },
                        cx,
                    ))
                    .child(small_chip(
                        "cam2d-dpi",
                        if use_dpi_scale {
                            "DPI Scale: On"
                        } else {
                            "DPI Scale: Off"
                        },
                        use_dpi_scale,
                        cx.listener(move |this, _, _, cx| {
                            let mut next = cam;
                            next.scaling = ScalingMode2d::PixelsPerUnit {
                                ppu,
                                zoom,
                                use_dpi_scale: !use_dpi_scale,
                            };
                            this.run_cmd(
                                Box::new(SetCamera2dCommand::new(entity, Some(cam), Some(next))),
                                cx,
                            );
                        }),
                    ));
            }
        }

        card.into_any_element()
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
                let tn3 = type_name.to_string();
                let before1 = root_val.clone();
                let before2 = root_val.clone();
                let before3 = root_val.clone();
                let k1 = key.to_string();
                let k2 = key.to_string();
                let k3 = key.to_string();
                let commit: CommitFn = Rc::new(move |this, text, cx| {
                    if let Ok(parsed) = text.parse::<f64>()
                        && parsed.is_finite()
                    {
                        let mut after = before3.clone();
                        if let Some(m) = after.as_map_mut() {
                            m.insert(k3.clone(), SceneValue::F64(parsed));
                        }
                        this.run_cmd(
                            Box::new(SetComponentValueCommand::new(
                                entity,
                                tn3.clone(),
                                Some(before3.clone()),
                                Some(after),
                            )),
                            cx,
                        );
                    }
                });
                let value_box = self.render_value_box(
                    ("sv-f-val", id_hash),
                    52.0,
                    entity,
                    FieldKey::SceneField {
                        type_name: type_name.to_string(),
                        key: key.to_string(),
                    },
                    format!("{f_val:.2}"),
                    format_float_edit(f_val),
                    false,
                    commit,
                    cx,
                );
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
                            .child(value_box)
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
                let tn3 = type_name.to_string();
                let before1 = root_val.clone();
                let before2 = root_val.clone();
                let before3 = root_val.clone();
                let k1 = key.to_string();
                let k2 = key.to_string();
                let k3 = key.to_string();
                let commit: CommitFn = Rc::new(move |this, text, cx| {
                    if let Ok(parsed) = text.parse::<i64>() {
                        let mut after = before3.clone();
                        if let Some(m) = after.as_map_mut() {
                            m.insert(k3.clone(), SceneValue::I64(parsed));
                        }
                        this.run_cmd(
                            Box::new(SetComponentValueCommand::new(
                                entity,
                                tn3.clone(),
                                Some(before3.clone()),
                                Some(after),
                            )),
                            cx,
                        );
                    }
                });
                let value_box = self.render_value_box(
                    ("sv-i-val", id_hash),
                    52.0,
                    entity,
                    FieldKey::SceneField {
                        type_name: type_name.to_string(),
                        key: key.to_string(),
                    },
                    format!("{i_val}"),
                    format!("{i_val}"),
                    true,
                    commit,
                    cx,
                );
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
                            .child(value_box)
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
                let tn3 = type_name.to_string();
                let before1 = root_val.clone();
                let before2 = root_val.clone();
                let before3 = root_val.clone();
                let k1 = key.to_string();
                let k2 = key.to_string();
                let k3 = key.to_string();
                let commit: CommitFn = Rc::new(move |this, text, cx| {
                    if let Ok(parsed) = text.parse::<u64>() {
                        let mut after = before3.clone();
                        if let Some(m) = after.as_map_mut() {
                            m.insert(k3.clone(), SceneValue::U64(parsed));
                        }
                        this.run_cmd(
                            Box::new(SetComponentValueCommand::new(
                                entity,
                                tn3.clone(),
                                Some(before3.clone()),
                                Some(after),
                            )),
                            cx,
                        );
                    }
                });
                let value_box = self.render_value_box(
                    ("sv-u-val", id_hash),
                    52.0,
                    entity,
                    FieldKey::SceneField {
                        type_name: type_name.to_string(),
                        key: key.to_string(),
                    },
                    format!("{u_val}"),
                    format!("{u_val}"),
                    true,
                    commit,
                    cx,
                );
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
                            .child(value_box)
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
    #[allow(clippy::too_many_arguments)]
    fn render_script_value_editor(
        &self,
        entity: Entity,
        id_base: usize,
        root_data: &ScriptData,
        value: &ScriptValue,
        schema: Option<&PropertySchema>,
        target: ScriptFieldTarget,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        match value {
            ScriptValue::Unit => div()
                .text_xs()
                .text_color(rgb(0x64748b))
                .child("No editable properties")
                .into_any_element(),
            ScriptValue::Map(map) => {
                let fields = visible_script_fields(map, schema);
                if fields.is_empty() {
                    return div()
                        .text_xs()
                        .text_color(rgb(0x64748b))
                        .child("No editable properties")
                        .into_any_element();
                }
                let mut col = div().flex().flex_col().gap(px(3.0));
                for (f_idx, (key, display_name, field_val, kind)) in fields.into_iter().enumerate() {
                    col = col.child(self.render_script_value_field(
                        entity,
                        id_base + f_idx,
                        root_data,
                        key,
                        display_name,
                        field_val,
                        kind,
                        target.clone(),
                        cx,
                    ));
                }
                col.into_any_element()
            }
            _ => self.render_script_value_field(
                entity,
                id_base,
                root_data,
                "value",
                "value",
                value,
                None,
                target,
                cx,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_script_value_field(
        &self,
        entity: Entity,
        id_hash: usize,
        root_data: &ScriptData,
        key: &str,
        display_name: &str,
        val: &ScriptValue,
        kind: Option<&PropertyKind>,
        target: ScriptFieldTarget,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let field_key = target.field_key(key);
        let apply_change =
            move |before: &ScriptData, key: &str, new_val: ScriptValue| -> ScriptData {
                let mut after = before.clone();
                target.set_value(&mut after, key, new_val);
                after
            };
        let cmd_label = "Edit Script Property";

        match val {
            ScriptValue::Bool(b) => {
                let b_val = *b;
                let before = root_data.clone();
                let k = key.to_string();
                let apply = apply_change.clone();
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child(display_name.to_string()),
                    )
                    .child(
                        div()
                            .id(("scv-bool", id_hash))
                            .px(px(6.0))
                            .py(px(1.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(if b_val { rgb(0x2563eb) } else { rgb(0x2b303b) })
                            .text_xs()
                            .text_color(rgb(0xf8fafc))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let after = apply(&before, &k, ScriptValue::Bool(!b_val));
                                this.run_cmd(
                                    Box::new(
                                        SetComponentCommand::new(
                                            entity,
                                            Some(before.clone()),
                                            Some(after),
                                        )
                                        .with_label(cmd_label),
                                    ),
                                    cx,
                                );
                            }))
                            .child(if b_val { "true" } else { "false" }),
                    )
                    .into_any_element()
            }
            ScriptValue::F64(f) => {
                let f_val = *f;
                let step = f64_step(kind);
                let kind_cloned = kind.cloned();
                let kind_dec = kind.cloned();
                let kind_inc = kind.cloned();
                let before1 = root_data.clone();
                let before2 = root_data.clone();
                let before3 = root_data.clone();
                let k1 = key.to_string();
                let k2 = key.to_string();
                let k3 = key.to_string();
                let apply1 = apply_change.clone();
                let apply2 = apply_change.clone();
                let apply3 = apply_change;
                let commit: CommitFn = Rc::new(move |this, text, cx| {
                    if let Ok(parsed) = text.parse::<f64>()
                        && parsed.is_finite()
                    {
                        let clamped = clamp_f64(parsed, kind_cloned.as_ref());
                        let after = apply3(&before3, &k3, ScriptValue::F64(clamped));
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::new(
                                    entity,
                                    Some(before3.clone()),
                                    Some(after),
                                )
                                .with_label(cmd_label),
                            ),
                            cx,
                        );
                    }
                });
                let value_box = self.render_value_box(
                    ("scv-f-val", id_hash),
                    52.0,
                    entity,
                    field_key,
                    format!("{f_val:.2}"),
                    format_float_edit(f_val),
                    false,
                    commit,
                    cx,
                );
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child(display_name.to_string()),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .id(("scv-f-dec", id_hash))
                                    .px(px(5.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .bg(rgb(0x2b303b))
                                    .text_xs()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        let next = clamp_f64(f_val - step, kind_dec.as_ref());
                                        let after =
                                            apply1(&before1, &k1, ScriptValue::F64(next));
                                        this.run_cmd(
                                            Box::new(
                                                SetComponentCommand::new(
                                                    entity,
                                                    Some(before1.clone()),
                                                    Some(after),
                                                )
                                                .with_label(cmd_label),
                                            ),
                                            cx,
                                        );
                                    }))
                                    .child("-"),
                            )
                            .child(value_box)
                            .child(
                                div()
                                    .id(("scv-f-inc", id_hash))
                                    .px(px(5.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .bg(rgb(0x2b303b))
                                    .text_xs()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        let next = clamp_f64(f_val + step, kind_inc.as_ref());
                                        let after =
                                            apply2(&before2, &k2, ScriptValue::F64(next));
                                        this.run_cmd(
                                            Box::new(
                                                SetComponentCommand::new(
                                                    entity,
                                                    Some(before2.clone()),
                                                    Some(after),
                                                )
                                                .with_label(cmd_label),
                                            ),
                                            cx,
                                        );
                                    }))
                                    .child("+"),
                            ),
                    )
                    .into_any_element()
            }
            ScriptValue::I64(i) => {
                let i_val = *i;
                let kind_cloned = kind.cloned();
                let kind_dec = kind.cloned();
                let kind_inc = kind.cloned();
                let before1 = root_data.clone();
                let before2 = root_data.clone();
                let before3 = root_data.clone();
                let k1 = key.to_string();
                let k2 = key.to_string();
                let k3 = key.to_string();
                let apply1 = apply_change.clone();
                let apply2 = apply_change.clone();
                let apply3 = apply_change;
                let commit: CommitFn = Rc::new(move |this, text, cx| {
                    if let Ok(parsed) = text.parse::<i64>() {
                        let clamped = clamp_i64(parsed, kind_cloned.as_ref());
                        let after = apply3(&before3, &k3, ScriptValue::I64(clamped));
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::new(
                                    entity,
                                    Some(before3.clone()),
                                    Some(after),
                                )
                                .with_label(cmd_label),
                            ),
                            cx,
                        );
                    }
                });
                let value_box = self.render_value_box(
                    ("scv-i-val", id_hash),
                    52.0,
                    entity,
                    field_key,
                    format!("{i_val}"),
                    format!("{i_val}"),
                    true,
                    commit,
                    cx,
                );
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child(display_name.to_string()),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .id(("scv-i-dec", id_hash))
                                    .px(px(5.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .bg(rgb(0x2b303b))
                                    .text_xs()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        let next =
                                            clamp_i64(i_val.saturating_sub(1), kind_dec.as_ref());
                                        let after =
                                            apply1(&before1, &k1, ScriptValue::I64(next));
                                        this.run_cmd(
                                            Box::new(
                                                SetComponentCommand::new(
                                                    entity,
                                                    Some(before1.clone()),
                                                    Some(after),
                                                )
                                                .with_label(cmd_label),
                                            ),
                                            cx,
                                        );
                                    }))
                                    .child("-"),
                            )
                            .child(value_box)
                            .child(
                                div()
                                    .id(("scv-i-inc", id_hash))
                                    .px(px(5.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .bg(rgb(0x2b303b))
                                    .text_xs()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        let next =
                                            clamp_i64(i_val.saturating_add(1), kind_inc.as_ref());
                                        let after =
                                            apply2(&before2, &k2, ScriptValue::I64(next));
                                        this.run_cmd(
                                            Box::new(
                                                SetComponentCommand::new(
                                                    entity,
                                                    Some(before2.clone()),
                                                    Some(after),
                                                )
                                                .with_label(cmd_label),
                                            ),
                                            cx,
                                        );
                                    }))
                                    .child("+"),
                            ),
                    )
                    .into_any_element()
            }
            ScriptValue::U64(u) => {
                let u_val = *u;
                let kind_cloned = kind.cloned();
                let kind_dec = kind.cloned();
                let kind_inc = kind.cloned();
                let before1 = root_data.clone();
                let before2 = root_data.clone();
                let before3 = root_data.clone();
                let k1 = key.to_string();
                let k2 = key.to_string();
                let k3 = key.to_string();
                let apply1 = apply_change.clone();
                let apply2 = apply_change.clone();
                let apply3 = apply_change;
                let commit: CommitFn = Rc::new(move |this, text, cx| {
                    if let Ok(parsed) = text.parse::<u64>() {
                        let clamped = clamp_u64(parsed, kind_cloned.as_ref());
                        let after = apply3(&before3, &k3, ScriptValue::U64(clamped));
                        this.run_cmd(
                            Box::new(
                                SetComponentCommand::new(
                                    entity,
                                    Some(before3.clone()),
                                    Some(after),
                                )
                                .with_label(cmd_label),
                            ),
                            cx,
                        );
                    }
                });
                let value_box = self.render_value_box(
                    ("scv-u-val", id_hash),
                    52.0,
                    entity,
                    field_key,
                    format!("{u_val}"),
                    format!("{u_val}"),
                    true,
                    commit,
                    cx,
                );
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child(display_name.to_string()),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .id(("scv-u-dec", id_hash))
                                    .px(px(5.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .bg(rgb(0x2b303b))
                                    .text_xs()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        let next =
                                            clamp_u64(u_val.saturating_sub(1), kind_dec.as_ref());
                                        let after = apply1(
                                            &before1,
                                            &k1,
                                            ScriptValue::U64(next),
                                        );
                                        this.run_cmd(
                                            Box::new(
                                                SetComponentCommand::new(
                                                    entity,
                                                    Some(before1.clone()),
                                                    Some(after),
                                                )
                                                .with_label(cmd_label),
                                            ),
                                            cx,
                                        );
                                    }))
                                    .child("-"),
                            )
                            .child(value_box)
                            .child(
                                div()
                                    .id(("scv-u-inc", id_hash))
                                    .px(px(5.0))
                                    .rounded(px(3.0))
                                    .cursor_pointer()
                                    .bg(rgb(0x2b303b))
                                    .text_xs()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        let next =
                                            clamp_u64(u_val.saturating_add(1), kind_inc.as_ref());
                                        let after = apply2(
                                            &before2,
                                            &k2,
                                            ScriptValue::U64(next),
                                        );
                                        this.run_cmd(
                                            Box::new(
                                                SetComponentCommand::new(
                                                    entity,
                                                    Some(before2.clone()),
                                                    Some(after),
                                                )
                                                .with_label(cmd_label),
                                            ),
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
                        .child(display_name.to_string()),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0xcbd5e1))
                        .child(format!("{val:?}")),
                )
                .into_any_element(),
        }
    }

    fn render_script_component_card(
        &self,
        entity: Entity,
        comp_idx: usize,
        root_data: &ScriptData,
        type_name: &str,
        value: &ScriptValue,
        schema: Option<&PropertySchema>,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let collapsed = self.collapsed_components.contains(type_name);
        let display_name = type_name.rsplit("::").next().unwrap_or(type_name);
        let toggle_name = type_name.to_string();
        let prev_remove = root_data.clone();
        let mut next_remove = root_data.clone();
        next_remove.components.remove(type_name);
        let next_remove_opt = if next_remove.is_empty() {
            None
        } else {
            Some(next_remove)
        };

        let mut card = section_card(
            ("script-comp-toggle", comp_idx),
            display_name,
            collapsed,
            Some(
                div()
                    .id(("script-comp-rm", comp_idx))
                    .px(px(6.0))
                    .py(px(2.0))
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .bg(rgb(0x2b303b))
                    .text_xs()
                    .text_color(rgb(0xcbd5e1))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        let cmd = SetComponentCommand::new(
                            entity,
                            Some(prev_remove.clone()),
                            next_remove_opt.clone(),
                        )
                        .with_label("Remove Script Component");
                        this.run_cmd(Box::new(cmd), cx);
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

        card = card.child(self.render_script_value_editor(
            entity,
            (1 << 20) + comp_idx * 256,
            root_data,
            value,
            schema,
            ScriptFieldTarget::Component(type_name.to_string()),
            cx,
        ));

        card.into_any_element()
    }

    fn render_script_data_card(
        &self,
        entity: Entity,
        script_data: Option<ScriptData>,
        available_types: &[(String, ScriptTypeKind, bool)],
        script_schemas: &HashMap<String, PropertySchema>,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let mut header_actions = div().flex().items_center().gap(px(4.0)).child(
            div()
                .id("new-entity-script-btn")
                .px(px(6.0))
                .py(px(2.0))
                .rounded(px(3.0))
                .cursor_pointer()
                .bg(rgb(0x0e7490))
                .text_xs()
                .text_color(rgb(0xffffff))
                .on_click(cx.listener(|this, _, _, cx| {
                    if let Err(err) = this.host.borrow_mut().create_entity_behavior_script() {
                        log::error!("Failed to create entity script: {err}");
                    }
                    cx.emit(EditorChanged);
                    cx.notify();
                }))
                .child("+ New Script"),
        );

        if let Some(prev_data) = script_data.as_ref().filter(|sd| !sd.behaviors.is_empty()) {
            let prev_clear = prev_data.clone();
            let mut next_clear = prev_data.clone();
            next_clear.behaviors.clear();
            let next_clear_opt = if next_clear.is_empty() {
                None
            } else {
                Some(next_clear)
            };
            header_actions = header_actions.child(
                div()
                    .id("remove-script-data-btn")
                    .px(px(6.0))
                    .py(px(2.0))
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .bg(rgb(0x7f1d1d))
                    .text_xs()
                    .text_color(rgb(0xfecaca))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        let cmd = SetComponentCommand::new(
                            entity,
                            Some(prev_clear.clone()),
                            next_clear_opt.clone(),
                        )
                        .with_label("Remove Script Behaviors");
                        let _ = this.host.borrow_mut().execute_command(Box::new(cmd));
                        cx.emit(EditorChanged);
                        cx.notify();
                    }))
                    .child("Remove"),
            );
        }

        let mut card = div()
            .flex_shrink_0()
            .p(px(8.0))
            .rounded(px(4.0))
            .bg(rgb(0x232732))
            .border_1()
            .border_color(rgb(0x2e3340))
            .flex()
            .flex_col()
            .gap(px(6.0))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(4.0))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x38bdf8))
                            .child("Scripting"),
                    )
                    .child(header_actions),
            );

        if let Some(ref data) = script_data
            && !data.behaviors.is_empty()
        {
            card = card.child(
                div()
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child("Behaviors"),
            );
            for (b_idx, beh) in data.behaviors.iter().enumerate() {
                let prev_toggle = data.clone();
                let mut next_toggle = data.clone();
                next_toggle.behaviors[b_idx].enabled = !beh.enabled;

                let prev_remove = data.clone();
                let mut next_remove = data.clone();
                next_remove.behaviors.remove(b_idx);
                let next_remove_opt = if next_remove.is_empty() {
                    None
                } else {
                    Some(next_remove)
                };

                let props_editor = self.render_script_value_editor(
                    entity,
                    b_idx * 256,
                    data,
                    &beh.properties,
                    script_schemas.get(&beh.type_name),
                    ScriptFieldTarget::Behavior(b_idx),
                    cx,
                );
                card = card.child(
                    div()
                        .p(px(5.0))
                        .rounded(px(3.0))
                        .bg(rgb(0x1b1f29))
                        .flex()
                        .flex_col()
                        .gap(px(3.0))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(px(4.0))
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(0xe2e8f0))
                                        .child(beh.type_name.clone()),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(4.0))
                                        .child(
                                            div()
                                                .id(("script-beh-toggle", b_idx))
                                                .px(px(5.0))
                                                .py(px(1.0))
                                                .rounded(px(2.0))
                                                .cursor_pointer()
                                                .text_xs()
                                                .bg(if beh.enabled {
                                                    rgb(0x059669)
                                                } else {
                                                    rgb(0x475569)
                                                })
                                                .text_color(rgb(0xffffff))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    let cmd = SetComponentCommand::new(
                                                        entity,
                                                        Some(prev_toggle.clone()),
                                                        Some(next_toggle.clone()),
                                                    )
                                                    .with_label("Toggle Script Behavior");
                                                    let _ = this
                                                        .host
                                                        .borrow_mut()
                                                        .execute_command(Box::new(cmd));
                                                    cx.emit(EditorChanged);
                                                    cx.notify();
                                                }))
                                                .child(if beh.enabled { "On" } else { "Off" }),
                                        )
                                        .child(
                                            div()
                                                .id(("script-beh-rm", b_idx))
                                                .px(px(5.0))
                                                .py(px(1.0))
                                                .rounded(px(2.0))
                                                .cursor_pointer()
                                                .text_xs()
                                                .bg(rgb(0x7f1d1d))
                                                .text_color(rgb(0xfecaca))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    let cmd = SetComponentCommand::new(
                                                        entity,
                                                        Some(prev_remove.clone()),
                                                        next_remove_opt.clone(),
                                                    )
                                                    .with_label("Remove Script Behavior");
                                                    let _ = this
                                                        .host
                                                        .borrow_mut()
                                                        .execute_command(Box::new(cmd));
                                                    cx.emit(EditorChanged);
                                                    cx.notify();
                                                }))
                                                .child("x"),
                                        ),
                                ),
                        )
                        .child(props_editor),
                );
            }
        }

        let available_behaviors: Vec<_> = available_types
            .iter()
            .filter(|(_, kind, _)| *kind == ScriptTypeKind::Behavior)
            .collect();
        if !available_behaviors.is_empty() {
            let mut attach_row = div().flex().flex_wrap().gap(px(4.0));
            for (idx, (type_name, _, allow_multiple)) in available_behaviors.into_iter().enumerate() {
                let tn = type_name.clone();
                let already_attached = !*allow_multiple
                    && script_data.as_ref().is_some_and(|sd| {
                        sd.behaviors.iter().any(|b| b.type_name == *type_name)
                    });
                if already_attached {
                    attach_row = attach_row.child(
                        div()
                            .id(("attach-script-type", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x272c38))
                            .text_xs()
                            .text_color(rgb(0x64748b))
                            .child(format!("+ Beh: {type_name}")),
                    );
                } else {
                    attach_row = attach_row.child(
                        div()
                            .id(("attach-script-type", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x164e63))
                            .text_xs()
                            .text_color(rgb(0xe0f2fe))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Err(err) = this
                                    .host
                                    .borrow_mut()
                                    .attach_script_behavior_to_selected(&tn)
                                {
                                    log::error!("Failed to attach script behavior {tn}: {err}");
                                }
                                cx.emit(EditorChanged);
                                cx.notify();
                            }))
                            .child(format!("+ Beh: {type_name}")),
                    );
                }
            }
            card = card.child(attach_row);
        }

        card.into_any_element()
    }
}

impl Render for InspectorPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let inspected = self.host.borrow().inspect_selected();
        if let Some(ref edit) = self.active_edit {
            let selected = inspected.as_ref().map(|i| i.entity);
            if selected != edit.entity {
                self.active_edit = None;
                self.cursor_blink.stop();
            }
        }
        let cursor_active = self.active_edit.as_ref().is_some_and(|e| !e.select_all)
            && self.focus_handle.is_focused(window);
        self.cursor_blink
            .sync_active(cursor_active, cx, |this| &mut this.cursor_blink);
        if let Some(drag) = self.active_color_drag {
            let selected = inspected.as_ref().map(|i| i.entity);
            if selected != drag.entity {
                self.active_color_drag = None;
            }
        }
        if let Some(ref drag) = self.active_scalar_drag {
            let selected = inspected.as_ref().map(|i| i.entity);
            if selected != Some(drag.entity) {
                self.active_scalar_drag = None;
            }
        }
        if let Some((dropdown_entity, _)) = self.open_audio_dropdown {
            let selected = inspected.as_ref().map(|i| i.entity);
            if selected != Some(dropdown_entity) {
                self.open_audio_dropdown = None;
            }
        }

        let mut panel = div()
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::on_key_down))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.commit_active_edit(cx);
                }),
            )
            .on_mouse_move(cx.listener(Self::on_color_drag_move))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_color_drag_up))
            .on_mouse_up_out(MouseButton::Left, cx.listener(Self::on_color_drag_up))
            .size_full()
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
                    .flex_col()
                    .gap(px(2.0))
                    .child(self.render_entity_name_input(entity, info.name, cx))
                    .child(
                        div()
                            .px(px(4.0))
                            .text_xs()
                            .text_color(rgb(0x64748b))
                            .child(format!("Entity #{}", entity.index())),
                    ),
            );

            if let Some(tf) = info.transform {
                body = body.child(self.render_transform_card(
                    entity,
                    tf,
                    info.viewport_mode,
                    info.is_focus_root,
                    cx,
                ));
            }
            if let Some(sprite) = info.sprite.clone() {
                body = body.child(self.render_sprite_card(
                    entity,
                    sprite,
                    info.sprite_texture_path.clone(),
                    info.sprite_resolved_size,
                    cx,
                ));
            }
            if let Some(sort) = info.sort_order {
                body = body.child(self.render_sort_order_card(entity, sort, cx));
            }
            if let Some(light) = info.point_light_2d {
                body = body.child(self.render_light_2d_card(entity, light, cx));
            }
            if let Some(occluder) = info.light_occluder_2d.clone() {
                let sprite_info = info.sprite.as_ref().map(|s| {
                    (
                        s.shape,
                        info.sprite_resolved_size
                            .or(s.custom_size)
                            .unwrap_or(Vec2::ONE),
                        s.anchor,
                    )
                });
                let is_animated_svg = info.svg_rig_instance.is_some()
                    || info.svg_animator.is_some()
                    || info
                        .svg_node_overrides
                        .as_ref()
                        .is_some_and(|o| !o.overrides.is_empty());
                body = body.child(self.render_light_occluder_2d_card(
                    entity,
                    occluder,
                    sprite_info,
                    info.sprite_occluder_segments.clone(),
                    is_animated_svg,
                    cx,
                ));
            }
            if let Some(collider) = info.collider_2d.clone() {
                let scale_xy = info
                    .transform
                    .map_or(Vec2::ONE, |tf| Vec2::new(tf.scale.x.abs(), tf.scale.y.abs()));
                body = body.child(self.render_collider_2d_card(
                    entity,
                    collider,
                    info.sprite.clone(),
                    info.sprite_collider_resolved.clone(),
                    scale_xy,
                    cx,
                ));
            }
            if let Some(collider) = info.collider_3d.clone() {
                body = body.child(self.render_collider_3d_card(entity, collider, cx));
            }
            if let Some(audio_source) = info.audio_source.clone() {
                body = body.child(self.render_audio_source_card(entity, audio_source, cx));
            }
            if let Some(audio_listener) = info.audio_listener {
                body = body.child(self.render_audio_listener_card(entity, audio_listener, cx));
            }
            if let Some(cam) = info.camera_2d.clone() {
                body = body.child(self.render_camera_2d_card(entity, cam, cx));
            }
            if let Some(svg_2d) = info.svg_2d.clone() {
                body = body.child(self.render_svg_2d_card(
                    entity,
                    svg_2d,
                    info.svg_2d_asset_path.clone(),
                    cx,
                ));
            }
            if let Some(svg_rig) = info.svg_rig_instance.clone() {
                body = body.child(self.render_svg_rig_card(entity, svg_rig, cx));
            }
            if let Some(svg_anim) = info.svg_animator.clone() {
                body = body.child(self.render_svg_animator_card(
                    entity,
                    svg_anim,
                    info.svg_node_overrides.is_some(),
                    cx,
                ));
            }
            if let Some(svg_ovs) = info.svg_node_overrides.clone() {
                body = body.child(self.render_svg_node_overrides_card(entity, svg_ovs, cx));
            }
            if let Some(sock_att) = info.svg_socket_attachment {
                body = body.child(self.render_svg_socket_attachment_card(
                    entity,
                    sock_att,
                    info.parent_rig_sockets.clone(),
                    cx,
                ));
            }
            if let Some(ref sd) = info.script_data {
                for (comp_idx, (cname, cval)) in sd.components.iter().enumerate() {
                    body = body.child(self.render_script_component_card(
                        entity,
                        comp_idx,
                        sd,
                        cname,
                        cval,
                        info.script_schemas.get(cname),
                        cx,
                    ));
                }
            }

            for (comp_idx, (type_name, val)) in info.generic_components.into_iter().enumerate() {
                body = body.child(self.render_generic_component_card(
                    entity, comp_idx, type_name, val, cx,
                ));
            }

            if !info.svg_diagnostics.is_empty() {
                let mut diag_box = div()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .p(px(6.0))
                    .rounded(px(4.0))
                    .bg(rgb(0x3a2a14))
                    .border_1()
                    .border_color(rgb(0xd99b26))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0xf5c451))
                            .child(format!("SVG Diagnostics ({})", info.svg_diagnostics.len())),
                    );
                for diag in &info.svg_diagnostics {
                    diag_box = diag_box.child(
                        div()
                            .text_xs()
                            .text_color(rgb(0xf0d8a8))
                            .child(diag.clone()),
                    );
                }
                body = body.child(diag_box);
            }

            body = body.child(self.render_script_data_card(
                entity,
                info.script_data.clone(),
                &info.available_script_types,
                &info.script_schemas,
                cx,
            ));

            // Registry-driven Add Component bar (built-ins + ECS script components)
            let viewport_mode = info.viewport_mode;
            let show_all = self.show_all_components;
            let mut add_row = div().flex().flex_wrap().gap(px(4.0));
            for (idx, entry) in info
                .addable_components
                .into_iter()
                .filter(|entry| show_all || entry.domain.matches_viewport(viewport_mode))
                .enumerate()
            {
                let type_name = entry.type_name.into_owned();
                let display_name = entry.display_name;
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
                                this.host.borrow_mut().add_component_to_selected(&type_name)
                            {
                                log::error!("Failed to add component {type_name}: {err}");
                            }
                            cx.emit(EditorChanged);
                            cx.notify();
                        }))
                        .child(format!("+ {display_name}")),
                );
            }

            let filter_label = if show_all {
                "All"
            } else {
                viewport_mode.label()
            };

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
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x94a3b8))
                                    .child("Add Component"),
                            )
                            .child(small_chip(
                                "add-comp-domain-toggle",
                                filter_label,
                                show_all,
                                cx.listener(|this, _, _, cx| {
                                    this.show_all_components = !this.show_all_components;
                                    cx.notify();
                                }),
                            )),
                    )
                    .child(add_row),
            );
        } else {
            let (scene_id, ambient) = {
                let host = self.host.borrow();
                (host.viewed_scene_id(), host.ambient_light_2d())
            };
            body = body
                .child(self.render_ambient_light_2d_section(scene_id, ambient, cx))
                .child(
                    div()
                        .pt(px(8.0))
                        .text_xs()
                        .text_color(rgb(0x64748b))
                        .child("Select an entity in the Hierarchy to inspect its components."),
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
    id: impl Into<ElementId>,
    label: impl Into<gpui::SharedString>,
    active: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .id(id.into())
        .px(px(6.0))
        .py(px(2.0))
        .rounded(px(3.0))
        .cursor_pointer()
        .bg(if active { rgb(0x2563eb) } else { rgb(0x2b303b) })
        .text_xs()
        .text_color(if active { rgb(0xffffff) } else { rgb(0xcbd5e1) })
        .on_click(on_click)
        .child(label.into())
}

fn is_allowed_edit_char(c: char, mode: EditMode) -> bool {
    match mode {
        EditMode::Integer => c.is_ascii_digit() || c == '-' || c == '+',
        EditMode::Float => c.is_ascii_digit() || c == '-' || c == '+' || c == '.',
        EditMode::HexColor => c.is_ascii_hexdigit() || c == '#',
        EditMode::Text => !c.is_control(),
    }
}

fn visible_script_fields<'a>(
    map: &'a BTreeMap<String, ScriptValue>,
    schema: Option<&'a PropertySchema>,
) -> Vec<(&'a str, &'a str, &'a ScriptValue, Option<&'a PropertyKind>)> {
    if let Some(schema) = schema {
        schema
            .fields
            .iter()
            .filter_map(|field| {
                let value = map.get(&field.name)?;
                let display_name = if field.display_name.is_empty() {
                    field.name.as_str()
                } else {
                    field.display_name.as_str()
                };
                Some((field.name.as_str(), display_name, value, Some(&field.kind)))
            })
            .collect()
    } else {
        map.iter()
            .map(|(k, v)| (k.as_str(), k.as_str(), v, None))
            .collect()
    }
}

fn f64_step(kind: Option<&PropertyKind>) -> f64 {
    match kind {
        Some(PropertyKind::F64 {
            step: Some(step), ..
        }) if step.is_finite() && *step > 0.0 => *step,
        _ => 0.1,
    }
}

fn clamp_f64(value: f64, kind: Option<&PropertyKind>) -> f64 {
    match kind {
        Some(PropertyKind::F64 { min, max, .. }) => {
            let mut out = value;
            if let Some(lo) = min {
                out = out.max(*lo);
            }
            if let Some(hi) = max {
                out = out.min(*hi);
            }
            out
        }
        _ => value,
    }
}

fn clamp_i64(value: i64, kind: Option<&PropertyKind>) -> i64 {
    match kind {
        Some(PropertyKind::I64 { min, max }) => {
            let mut out = value;
            if let Some(lo) = min {
                out = out.max(*lo);
            }
            if let Some(hi) = max {
                out = out.min(*hi);
            }
            out
        }
        _ => value,
    }
}

fn clamp_u64(value: u64, kind: Option<&PropertyKind>) -> u64 {
    match kind {
        Some(PropertyKind::U64 { min, max }) => {
            let mut out = value;
            if let Some(lo) = min {
                out = out.max(*lo);
            }
            if let Some(hi) = max {
                out = out.min(*hi);
            }
            out
        }
        _ => value,
    }
}

fn format_float_edit(v: f64) -> String {
    if !v.is_finite() {
        return "0".to_string();
    }
    let s = format!("{v:.4}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" || s.is_empty() {
        "0".to_string()
    } else {
        s.to_string()
    }
}

fn stepper_row_shell(
    id_prefix: &'static str,
    label: &'static str,
    value_box: AnyElement,
    on_dec: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
    on_inc: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> AnyElement {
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
                .child(value_box)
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
        .into_any_element()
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

#[cfg(test)]
mod tests {
    use super::*;

    fn make_edit(text: &str, mode: EditMode) -> ActiveEdit {
        let len = text.len();
        ActiveEdit {
            entity: Some(Entity::new(0, 0)),
            field: FieldKey::Static("test"),
            buffer: text.to_string(),
            cursor: len,
            select_all: true,
            mode,
            commit: Rc::new(|_, _, _| {}),
        }
    }

    #[test]
    fn active_edit_replaces_when_selected_all() {
        let mut edit = make_edit("12.5", EditMode::Float);
        edit.insert_str("3");
        assert_eq!(edit.buffer, "3");
        assert_eq!(edit.cursor, 1);
        assert!(!edit.select_all);

        edit.insert_str(".75");
        assert_eq!(edit.buffer, "3.75");
        assert_eq!(edit.cursor, 4);
    }

    #[test]
    fn active_edit_cursor_and_deletions() {
        let mut edit = make_edit("1234", EditMode::Integer);
        edit.move_right();
        assert!(!edit.select_all);
        assert_eq!(edit.cursor, 4);

        edit.move_left();
        assert_eq!(edit.cursor, 3);
        edit.backspace();
        assert_eq!(edit.buffer, "124");
        assert_eq!(edit.cursor, 2);

        edit.move_home();
        edit.delete();
        assert_eq!(edit.buffer, "24");
        assert_eq!(edit.cursor, 0);

        edit.move_end();
        edit.insert_str("9");
        assert_eq!(edit.buffer, "249");

        edit.select_all();
        edit.backspace();
        assert_eq!(edit.buffer, "");
        assert_eq!(edit.cursor, 0);
    }

    #[test]
    fn format_float_edit_trims_trailing_zeros() {
        assert_eq!(format_float_edit(0.0), "0");
        assert_eq!(format_float_edit(-0.0), "0");
        assert_eq!(format_float_edit(1.0), "1");
        assert_eq!(format_float_edit(0.25), "0.25");
        assert_eq!(format_float_edit(-12.345), "-12.345");
        assert_eq!(format_float_edit(f64::NAN), "0");
    }

    #[test]
    fn visible_script_fields_filters_and_orders_by_schema() {
        use replicant::script_sdk::PropertyFieldDesc;

        let mut map = BTreeMap::new();
        map.insert("internal_timer".to_string(), ScriptValue::F64(1.5));
        map.insert("speed".to_string(), ScriptValue::F64(5.0));
        map.insert("enabled".to_string(), ScriptValue::Bool(true));

        let schema = PropertySchema {
            fields: vec![
                PropertyFieldDesc {
                    name: "speed".to_string(),
                    display_name: "Move Speed".to_string(),
                    kind: PropertyKind::F64 {
                        min: Some(0.0),
                        max: Some(10.0),
                        step: Some(0.5),
                    },
                },
                PropertyFieldDesc {
                    name: "enabled".to_string(),
                    display_name: String::new(),
                    kind: PropertyKind::Bool,
                },
                PropertyFieldDesc {
                    name: "missing_in_map".to_string(),
                    display_name: "Missing".to_string(),
                    kind: PropertyKind::Bool,
                },
            ],
        };

        let fields = visible_script_fields(&map, Some(&schema));
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0].0, "speed");
        assert_eq!(fields[0].1, "Move Speed");
        assert_eq!(fields[1].0, "enabled");
        assert_eq!(fields[1].1, "enabled");
        assert!(fields.iter().all(|(k, _, _, _)| *k != "internal_timer"));

        // Empty schema (e.g., all fields marked #[prop(skip)]) hides everything.
        let empty = PropertySchema::default();
        assert!(visible_script_fields(&map, Some(&empty)).is_empty());

        // Missing schema falls back to showing all map keys.
        let fallback = visible_script_fields(&map, None);
        assert_eq!(fallback.len(), 3);
        assert!(fallback.iter().all(|(k, d, _, kind)| k == d && kind.is_none()));
    }

    #[test]
    fn script_numeric_helpers_apply_step_and_bounds() {
        let f_kind = PropertyKind::F64 {
            min: Some(0.0),
            max: Some(10.0),
            step: Some(0.5),
        };
        assert_eq!(f64_step(Some(&f_kind)), 0.5);
        assert_eq!(f64_step(None), 0.1);
        assert_eq!(clamp_f64(-2.0, Some(&f_kind)), 0.0);
        assert_eq!(clamp_f64(12.0, Some(&f_kind)), 10.0);
        assert_eq!(clamp_f64(4.5, Some(&f_kind)), 4.5);

        let i_kind = PropertyKind::I64 {
            min: Some(-5),
            max: Some(5),
        };
        assert_eq!(clamp_i64(-10, Some(&i_kind)), -5);
        assert_eq!(clamp_i64(10, Some(&i_kind)), 5);

        let u_kind = PropertyKind::U64 {
            min: Some(1),
            max: Some(4),
        };
        assert_eq!(clamp_u64(0, Some(&u_kind)), 1);
        assert_eq!(clamp_u64(9, Some(&u_kind)), 4);
    }

    #[test]
    fn allowed_edit_chars() {
        assert!(is_allowed_edit_char('0', EditMode::Integer));
        assert!(is_allowed_edit_char('-', EditMode::Integer));
        assert!(is_allowed_edit_char('+', EditMode::Float));
        assert!(!is_allowed_edit_char('.', EditMode::Integer));
        assert!(is_allowed_edit_char('.', EditMode::Float));
        assert!(!is_allowed_edit_char('a', EditMode::Float));
        assert!(is_allowed_edit_char('#', EditMode::HexColor));
        assert!(is_allowed_edit_char('f', EditMode::HexColor));
        assert!(is_allowed_edit_char('A', EditMode::HexColor));
        assert!(!is_allowed_edit_char('g', EditMode::HexColor));
        assert!(is_allowed_edit_char('H', EditMode::Text));
        assert!(is_allowed_edit_char(' ', EditMode::Text));
        assert!(is_allowed_edit_char('_', EditMode::Text));
        assert!(!is_allowed_edit_char('\n', EditMode::Text));
    }

    #[test]
    fn half_space_inspector_helpers_flip_presets_and_undo_redo() {
        let mut world = cerberus::ecs::World::new();
        let e2 = world.spawn();
        let initial2 = Collider2d::sensor(Shape2d::half_space(Vec2::Y).unwrap());
        world.add_component(e2, initial2.clone()).unwrap();

        // Scale-aware normal edit rejects invalid normals and normalizes valid ones
        assert!(half_space_normal_edit_2d(&initial2, Vec2::ZERO).is_none());
        assert!(half_space_normal_edit_2d(&initial2, Vec2::NAN).is_none());
        let angled2 = half_space_normal_edit_2d(&initial2, Vec2::new(3.0, 4.0)).unwrap();
        assert_eq!(
            angled2.shape,
            ShapeSource2d::Inline(Shape2d::half_space(Vec2::new(0.6, 0.8)).unwrap())
        );

        // Flip Normal via SetComponentCommand undo/redo restores exact prior state
        let flipped2 = flip_half_space_normal_2d(&initial2).unwrap();
        assert_eq!(
            flipped2.shape,
            ShapeSource2d::Inline(Shape2d::half_space(Vec2::NEG_Y).unwrap())
        );
        let mut cmd = SetComponentCommand::new(e2, Some(initial2.clone()), Some(flipped2.clone()));
        cmd.apply(&mut world).unwrap();
        assert_eq!(world.get::<Collider2d>(e2).unwrap().shape, flipped2.shape);
        cmd.undo(&mut world).unwrap();
        assert_eq!(world.get::<Collider2d>(e2).unwrap().shape, initial2.shape);

        // Preset sets role = Sensor, mobility = Static, and normalized normal
        let solid2 = Collider2d::kinematic(Shape2d::circle(1.0));
        let preset2 = apply_half_space_preset_2d(&solid2, Vec2::NEG_X);
        assert_eq!(preset2.role, ColliderRole::Sensor);
        assert_eq!(preset2.mobility, ColliderMobility::Static);
        assert_eq!(
            preset2.shape,
            ShapeSource2d::Inline(Shape2d::half_space(Vec2::NEG_X).unwrap())
        );

        // 3D mirror
        let initial3 = Collider3d::sensor(Shape3d::half_space(Vec3::Y).unwrap());
        assert!(half_space_normal_edit_3d(&initial3, Vec3::ZERO).is_none());
        let flipped3 = flip_half_space_normal_3d(&initial3).unwrap();
        assert_eq!(
            flipped3.shape,
            ShapeSource3d::Inline(Shape3d::half_space(Vec3::NEG_Y).unwrap())
        );
        let preset3 = apply_half_space_preset_3d(&Collider3d::kinematic(Shape3d::sphere(1.0)), Vec3::NEG_Z);
        assert_eq!(preset3.role, ColliderRole::Sensor);
        assert_eq!(preset3.mobility, ColliderMobility::Static);
        assert_eq!(
            preset3.shape,
            ShapeSource3d::Inline(Shape3d::half_space(Vec3::NEG_Z).unwrap())
        );
    }

    #[test]
    fn audio_inspector_helpers_clamp_switch_and_mask() {
        assert_eq!(audio_bus_label(AudioBusId::MASTER), "Master");
        assert_eq!(audio_bus_label(AudioBusId::MUSIC), "Music");
        assert_eq!(audio_bus_label(AudioBusId::SFX), "SFX");
        assert_eq!(audio_bus_label(AudioBusId::AMBIENCE), "Ambience");
        assert_eq!(audio_bus_label(AudioBusId::VOICE), "Voice");
        assert_eq!(audio_bus_label(AudioBusId::UI), "UI");

        assert_eq!(audio_time_domain_label(AudioTimeDomain::Scene), "Scene");
        assert_eq!(audio_time_domain_label(AudioTimeDomain::Unscaled), "Unscaled");
        assert_eq!(audio_time_domain_label(AudioTimeDomain::Ui), "Ui");

        assert!((clamp_audio_volume(-1.0) - 0.0).abs() < f32::EPSILON);
        assert!((clamp_audio_volume(3.0) - 2.0).abs() < f32::EPSILON);
        assert!((clamp_audio_pitch(0.01) - 0.05).abs() < f32::EPSILON);
        assert!((clamp_audio_pitch(12.0) - 8.0).abs() < f32::EPSILON);
        assert!((clamp_audio_pan(-2.0) - -1.0).abs() < f32::EPSILON);
        assert!((clamp_audio_pan(2.0) - 1.0).abs() < f32::EPSILON);
        assert_eq!(clamp_audio_priority(-5.0), 0);
        assert_eq!(clamp_audio_priority(300.0), 255);
        assert_eq!(clamp_audio_priority(f32::NAN), 128);

        let s2d = SpatialMode::Spatial2d(Spatial2dSettings {
            ref_distance: 2.5,
            max_distance: 40.0,
            rolloff: 1.5,
            attenuation: AttenuationModel::Linear,
            ..Spatial2dSettings::default()
        });
        let s3d = switch_spatial_mode(s2d, 2);
        match s3d {
            SpatialMode::Spatial3d(s) => {
                assert!((s.ref_distance - 2.5).abs() < f32::EPSILON);
                assert!((s.max_distance - 40.0).abs() < f32::EPSILON);
                assert!((s.rolloff - 1.5).abs() < f32::EPSILON);
                assert_eq!(s.attenuation, AttenuationModel::Linear);
            }
            _ => panic!("expected Spatial3d"),
        }
        assert_eq!(switch_spatial_mode(s3d, 0), SpatialMode::NonSpatial);

        assert_eq!(merge_audio_listener_layer_mask(LayerMask(1), u32::MAX), LayerMask::ALL);
        assert_eq!(merge_audio_listener_layer_mask(LayerMask::ALL, 0), LayerMask::NONE);
        assert_eq!(
            merge_audio_listener_layer_mask(LayerMask(0xAAAA_0000_0000_0001), 0x0003),
            LayerMask(0xAAAA_0000_0000_0003)
        );
    }
}

const AUDIO_BUS_OPTIONS: [(AudioBusId, &str); 6] = [
    (AudioBusId::MASTER, "Master"),
    (AudioBusId::MUSIC, "Music"),
    (AudioBusId::SFX, "SFX"),
    (AudioBusId::AMBIENCE, "Ambience"),
    (AudioBusId::VOICE, "Voice"),
    (AudioBusId::UI, "UI"),
];

fn audio_bus_label(bus: AudioBusId) -> &'static str {
    AUDIO_BUS_OPTIONS
        .iter()
        .find(|&&(id, _)| id == bus)
        .map_or("Custom", |&(_, label)| label)
}

fn audio_time_domain_label(domain: AudioTimeDomain) -> &'static str {
    match domain {
        AudioTimeDomain::Scene => "Scene",
        AudioTimeDomain::Unscaled => "Unscaled",
        AudioTimeDomain::Ui => "Ui",
    }
}

fn underrun_policy_label(policy: UnderrunPolicy) -> &'static str {
    match policy {
        UnderrunPolicy::FreezeCursor => "FreezeCursor",
        UnderrunPolicy::AdvanceCursor => "AdvanceCursor",
    }
}

fn spatial_mode_label(mode: SpatialMode) -> &'static str {
    match mode {
        SpatialMode::NonSpatial => "NonSpatial",
        SpatialMode::Spatial2d(_) => "Spatial2d",
        SpatialMode::Spatial3d(_) => "Spatial3d",
    }
}

fn attenuation_model_label(model: AttenuationModel) -> &'static str {
    match model {
        AttenuationModel::InverseDistance => "InverseDistance",
        AttenuationModel::Linear => "Linear",
        AttenuationModel::Exponential => "Exponential",
    }
}

fn beyond_max_label(policy: BeyondMaxDistancePolicy) -> &'static str {
    match policy {
        BeyondMaxDistancePolicy::Mute => "Mute",
        BeyondMaxDistancePolicy::ClampMinGain(_) => "ClampMinGain",
        BeyondMaxDistancePolicy::Virtualize => "Virtualize",
    }
}

fn clamp_audio_volume(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 2.0) } else { 1.0 }
}

fn clamp_audio_pitch(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.05, 8.0) } else { 1.0 }
}

fn clamp_audio_pan(v: f32) -> f32 {
    if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
}

fn clamp_audio_priority(v: f32) -> u8 {
    if v.is_finite() {
        v.round().clamp(0.0, 255.0) as u8
    } else {
        128
    }
}

fn switch_spatial_mode(current: SpatialMode, kind: u8) -> SpatialMode {
    match kind {
        1 => match current {
            SpatialMode::Spatial2d(s) => SpatialMode::Spatial2d(s),
            SpatialMode::Spatial3d(s) => SpatialMode::Spatial2d(Spatial2dSettings {
                ref_distance: s.ref_distance,
                max_distance: s.max_distance,
                rolloff: s.rolloff,
                attenuation: s.attenuation,
                beyond_max: s.beyond_max,
                doppler_enabled: s.doppler_enabled,
                min_doppler_pitch: s.min_doppler_pitch,
                max_doppler_pitch: s.max_doppler_pitch,
                ..Spatial2dSettings::default()
            }),
            SpatialMode::NonSpatial => SpatialMode::Spatial2d(Spatial2dSettings::default()),
        },
        2 => match current {
            SpatialMode::Spatial3d(s) => SpatialMode::Spatial3d(s),
            SpatialMode::Spatial2d(s) => SpatialMode::Spatial3d(Spatial3dSettings {
                ref_distance: s.ref_distance,
                max_distance: s.max_distance,
                rolloff: s.rolloff,
                attenuation: s.attenuation,
                beyond_max: s.beyond_max,
                doppler_enabled: s.doppler_enabled,
                min_doppler_pitch: s.min_doppler_pitch,
                max_doppler_pitch: s.max_doppler_pitch,
                ..Spatial3dSettings::default()
            }),
            SpatialMode::NonSpatial => SpatialMode::Spatial3d(Spatial3dSettings::default()),
        },
        _ => SpatialMode::NonSpatial,
    }
}

fn merge_audio_listener_layer_mask(current: LayerMask, next_low_u32: u32) -> LayerMask {
    if next_low_u32 == u32::MAX {
        LayerMask::ALL
    } else if next_low_u32 == 0 {
        LayerMask::NONE
    } else {
        LayerMask((current.0 & !0xFFFF_FFFF) | u64::from(next_low_u32))
    }
}

fn half_space_normal_edit_2d(col: &Collider2d, normal: Vec2) -> Option<Collider2d> {
    let hs = Shape2d::half_space(normal)?;
    let mut next = col.clone();
    next.shape = ShapeSource2d::Inline(hs);
    Some(next)
}

fn half_space_normal_edit_3d(col: &Collider3d, normal: Vec3) -> Option<Collider3d> {
    let hs = Shape3d::half_space(normal)?;
    let mut next = col.clone();
    next.shape = ShapeSource3d::Inline(hs);
    Some(next)
}

fn flip_half_space_normal_2d(col: &Collider2d) -> Option<Collider2d> {
    let ShapeSource2d::Inline(Shape2d::HalfSpace(hs)) = &col.shape else {
        return None;
    };
    half_space_normal_edit_2d(col, -hs.normal)
}

fn flip_half_space_normal_3d(col: &Collider3d) -> Option<Collider3d> {
    let ShapeSource3d::Inline(Shape3d::HalfSpace(hs)) = &col.shape else {
        return None;
    };
    half_space_normal_edit_3d(col, -hs.normal)
}

fn apply_half_space_preset_2d(col: &Collider2d, normal: Vec2) -> Collider2d {
    let mut next = col.clone();
    next.role = ColliderRole::Sensor;
    next.mobility = ColliderMobility::Static;
    if let Some(hs) = Shape2d::half_space(normal) {
        next.shape = ShapeSource2d::Inline(hs);
    }
    next
}

fn apply_half_space_preset_3d(col: &Collider3d, normal: Vec3) -> Collider3d {
    let mut next = col.clone();
    next.role = ColliderRole::Sensor;
    next.mobility = ColliderMobility::Static;
    if let Some(hs) = Shape3d::half_space(normal) {
        next.shape = ShapeSource3d::Inline(hs);
    }
    next
}

fn active_side_label_2d(normal: Vec2) -> String {
    let inward = -normal;
    format!("Active side: ({:.2}, {:.2})", inward.x, inward.y)
}

fn active_side_label_3d(normal: Vec3) -> String {
    let inward = -normal;
    format!(
        "Active side: ({:.2}, {:.2}, {:.2})",
        inward.x, inward.y, inward.z
    )
}
