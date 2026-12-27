//! Dedicated GPUI center-view editor for Replicant `ActionMap` (`*.rinput.ron`) assets.
//!
//! Supports authoring Actions (digital bindings), 1D Axes (`KeyPair`, `MouseWheelY/X`,
//! `GamepadTrigger`, `GamepadAxis`), and 2D Axes (`WasdKeys`, `RawMouseDelta`,
//! `GamepadLeftStick`, `GamepadRightStick`), interactive "Listen" key/mouse capture,
//! conflict detection, live input testing, and instant sync to PIE.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant};

use gpui::prelude::FluentBuilder;
use gpui::{
    AnyElement, Context, EventEmitter, FocusHandle, FontWeight, InteractiveElement, IntoElement,
    KeyDownEvent, KeyUpEvent, Modifiers, ModifiersChangedEvent, MouseButton as GpuiMouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, NavigationDirection, ParentElement, Pixels,
    Point, Render, ScrollDelta, ScrollHandle, ScrollWheelEvent, StatefulInteractiveElement, Styled,
    Task, Window, div, px, rgb,
};
use replicant::{
    ActionMap, ActionMapDocument, Axis1DSource, Axis2DSource, GamepadAxis, GamepadButton,
    GamepadPoller, InputBinding, InputEvent, InputState, KeyCode, MouseButton, WindowId,
};

use crate::host::EngineHost;
use crate::ui::EditorChanged;
use crate::ui::key_map::{gpui_keystroke_to_key_code, gpui_mouse_button_to_platform};

#[derive(Debug, Clone, PartialEq, Eq)]
enum SelectedEntry {
    Action(String),
    Axis1D(String),
    Axis2D(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Axis2DDir {
    Up,
    Down,
    Left,
    Right,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CaptureTarget {
    ActionBinding { action: String, index: usize },
    Axis1DKey { axis: String, index: usize, positive: bool },
    Axis1DSource { axis: String, index: usize },
    Axis2DKey { axis: String, index: usize, dir: Axis2DDir },
    Axis2DSource { axis: String, index: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum FloatTarget {
    ActionBindingThreshold { action: String, index: usize },
    Axis1DSensitivity { axis: String, index: usize },
    Axis1DScale { axis: String, index: usize },
    Axis2DMouseSensitivity { axis: String, index: usize },
}

/// Dedicated GPUI view for editing `.rinput.ron` ActionMap assets.
pub struct ActionMapEditorPanel {
    host: Rc<RefCell<EngineHost>>,
    focus_handle: FocusHandle,
    file_path: Option<PathBuf>,
    document: ActionMapDocument,
    saved_snapshot: ActionMapDocument,
    selected: Option<SelectedEntry>,
    filter_query: String,
    editing_filter: bool,
    renaming: Option<(SelectedEntry, String)>,
    editing_float: Option<(FloatTarget, String)>,
    capture: Option<CaptureTarget>,
    live_input: InputState,
    gamepad_poller: GamepadPoller,
    gamepad_event_scratch: Vec<InputEvent>,
    last_mouse_pos: Option<Point<Pixels>>,
    last_transient_input: Option<Instant>,
    prev_modifiers: Modifiers,
    capture_mouse_accum: f32,
    _input_poll_task: Task<()>,
    status_message: Option<(bool, String)>,
    list_scroll: ScrollHandle,
    detail_scroll: ScrollHandle,
}

impl EventEmitter<EditorChanged> for ActionMapEditorPanel {}

impl ActionMapEditorPanel {
    pub fn new(host: Rc<RefCell<EngineHost>>, cx: &mut Context<Self>) -> Self {
        let input_poll_task = cx.spawn(async move |weak, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(16))
                    .await;
                let keep_going = weak
                    .update(cx, |this, cx| {
                        this.poll_live_devices(cx);
                    })
                    .is_ok();
                if !keep_going {
                    break;
                }
            }
        });
        let mut panel = Self {
            host,
            focus_handle: cx.focus_handle(),
            file_path: None,
            document: ActionMapDocument::default(),
            saved_snapshot: ActionMapDocument::default(),
            selected: None,
            filter_query: String::new(),
            editing_filter: false,
            renaming: None,
            editing_float: None,
            capture: None,
            live_input: InputState::new(),
            gamepad_poller: GamepadPoller::new(),
            gamepad_event_scratch: Vec::new(),
            last_mouse_pos: None,
            last_transient_input: None,
            prev_modifiers: Modifiers::default(),
            capture_mouse_accum: 0.0,
            _input_poll_task: input_poll_task,
            status_message: None,
            list_scroll: ScrollHandle::new(),
            detail_scroll: ScrollHandle::new(),
        };
        panel.open_project_default_internal();
        panel
    }

    #[must_use]
    pub fn focus_handle(&self) -> FocusHandle {
        self.focus_handle.clone()
    }

    #[must_use]
    pub fn is_text_input_focused(&self, window: &Window) -> bool {
        (self.renaming.is_some()
            || self.editing_float.is_some()
            || self.editing_filter
            || self.capture.is_some())
            && self.focus_handle.is_focused(window)
    }

    #[must_use]
    pub fn file_path(&self) -> Option<&Path> {
        self.file_path.as_deref()
    }

    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.document != self.saved_snapshot
    }

    /// Opens a `.rinput.ron` file from disk into the editor.
    pub fn open_file(&mut self, path: &Path, cx: &mut Context<Self>) -> Result<(), String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
        let doc = ActionMapDocument::from_ron(&raw)?;
        self.file_path = Some(path.to_path_buf());
        self.document = doc.clone();
        self.saved_snapshot = doc;
        self.renaming = None;
        self.editing_float = None;
        self.capture = None;
        self.status_message = None;
        self.select_first_available();
        self.sync_live_action_map();
        cx.notify();
        Ok(())
    }

    /// Loads the active project's default input map (if configured and present on disk).
    pub fn open_project_default(&mut self, cx: &mut Context<Self>) {
        self.open_project_default_internal();
        cx.notify();
    }

    /// Resets editor state when switching or closing projects.
    pub fn reset_for_project(&mut self, cx: &mut Context<Self>) {
        self.file_path = None;
        self.document = ActionMapDocument::default();
        self.saved_snapshot = ActionMapDocument::default();
        self.selected = None;
        self.filter_query.clear();
        self.editing_filter = false;
        self.renaming = None;
        self.editing_float = None;
        self.capture = None;
        self.live_input = InputState::new();
        self.gamepad_poller.request_rescan();
        self.last_mouse_pos = None;
        self.last_transient_input = None;
        self.prev_modifiers = Modifiers::default();
        self.capture_mouse_accum = 0.0;
        self.status_message = None;
        self.open_project_default_internal();
        cx.notify();
    }

    fn poll_live_devices(&mut self, cx: &mut Context<Self>) {
        let mut changed = false;

        self.gamepad_event_scratch.clear();
        self.gamepad_poller.poll(&mut self.gamepad_event_scratch);
        if !self.gamepad_event_scratch.is_empty() {
            let mut captured_button: Option<GamepadButton> = None;
            let mut captured_axis: Option<(GamepadAxis, f32)> = None;
            let capturing_action =
                matches!(self.capture, Some(CaptureTarget::ActionBinding { .. }));
            let capturing_axis_source = matches!(
                self.capture,
                Some(CaptureTarget::Axis1DSource { .. } | CaptureTarget::Axis2DSource { .. })
            );
            for event in self.gamepad_event_scratch.drain(..) {
                if capturing_action
                    && captured_button.is_none()
                    && let InputEvent::GamepadButton {
                        button,
                        pressed: true,
                        ..
                    } = event
                {
                    captured_button = Some(button);
                }
                if (capturing_action || capturing_axis_source)
                    && captured_axis.is_none()
                    && let InputEvent::GamepadAxis { axis, value, .. } = event
                    && value.abs() > 0.5
                {
                    captured_axis = Some((axis, value));
                }
                self.live_input.apply_event(&event);
            }
            if let Some(button) = captured_button {
                self.apply_captured_gamepad_button(button, cx);
            } else if let Some((axis, value)) = captured_axis {
                self.apply_captured_gamepad_axis(axis, value, cx);
            }
            changed = true;
        }

        if let Some(last) = self.last_transient_input
            && last.elapsed() >= Duration::from_millis(120)
        {
            self.last_transient_input = None;
            if self.live_input.raw_mouse_delta() != [0.0, 0.0]
                || self.live_input.scroll_delta() != [0.0, 0.0]
            {
                self.live_input.begin_frame();
                changed = true;
            }
        }

        if changed {
            cx.notify();
        }
    }

    fn open_project_default_internal(&mut self) {
        let default_path = self.host.borrow().default_input_map_abs_path();
        if let Some(path) = default_path
            && path.is_file()
            && let Ok(raw) = std::fs::read_to_string(&path)
            && let Ok(doc) = ActionMapDocument::from_ron(&raw)
        {
            self.file_path = Some(path);
            self.document = doc.clone();
            self.saved_snapshot = doc;
            self.select_first_available();
            self.sync_live_action_map();
        }
    }

    /// Saves the current [`ActionMapDocument`] to disk and syncs it to the live ECS [`ActionMap`].
    pub fn save(&mut self, cx: &mut Context<Self>) -> Result<(), String> {
        let path = match self.file_path.clone() {
            Some(p) => p,
            None => {
                let created = self.host.borrow_mut().create_input_map_file("default")?;
                self.file_path = Some(created.clone());
                created
            }
        };
        let ron = self.document.to_ron_pretty()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create '{}': {e}", parent.display()))?;
        }
        std::fs::write(&path, format!("{ron}\n"))
            .map_err(|e| format!("Failed to write '{}': {e}", path.display()))?;
        self.saved_snapshot = self.document.clone();
        self.sync_live_action_map();
        self.status_message = Some((
            false,
            format!(
                "Saved {}",
                path.file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("input map")
            ),
        ));
        cx.emit(EditorChanged);
        cx.notify();
        Ok(())
    }

    fn revert(&mut self, cx: &mut Context<Self>) {
        self.document = self.saved_snapshot.clone();
        self.renaming = None;
        self.editing_float = None;
        self.capture = None;
        self.ensure_selection_valid();
        self.sync_live_action_map();
        self.status_message = Some((false, "Reverted unsaved changes".to_string()));
        cx.notify();
    }

    fn sync_live_action_map(&self) {
        self.host
            .borrow_mut()
            .apply_action_map_document(&self.document);
    }

    fn select_first_available(&mut self) {
        if let Some(name) = self.document.actions.keys().next() {
            self.selected = Some(SelectedEntry::Action(name.clone()));
        } else if let Some(name) = self.document.axes_1d.keys().next() {
            self.selected = Some(SelectedEntry::Axis1D(name.clone()));
        } else if let Some(name) = self.document.axes_2d.keys().next() {
            self.selected = Some(SelectedEntry::Axis2D(name.clone()));
        } else {
            self.selected = None;
        }
    }

    fn ensure_selection_valid(&mut self) {
        let valid = match &self.selected {
            Some(SelectedEntry::Action(n)) => self.document.actions.contains_key(n),
            Some(SelectedEntry::Axis1D(n)) => self.document.axes_1d.contains_key(n),
            Some(SelectedEntry::Axis2D(n)) => self.document.axes_2d.contains_key(n),
            None => false,
        };
        if !valid {
            self.select_first_available();
        }
    }

    fn unique_name<V>(map: &std::collections::BTreeMap<String, V>, base: &str) -> String {
        if !map.contains_key(base) {
            return base.to_string();
        }
        let mut idx = 2u32;
        loop {
            let candidate = format!("{base}_{idx}");
            if !map.contains_key(&candidate) {
                return candidate;
            }
            idx += 1;
        }
    }

    fn add_action(&mut self, cx: &mut Context<Self>) {
        let name = Self::unique_name(&self.document.actions, "new_action");
        self.document
            .actions
            .insert(name.clone(), vec![InputBinding::Key(KeyCode::Space)]);
        let entry = SelectedEntry::Action(name.clone());
        self.selected = Some(entry.clone());
        self.renaming = Some((entry, name));
        self.editing_filter = false;
        self.capture = None;
        self.sync_live_action_map();
        cx.notify();
    }

    fn add_axis_1d(&mut self, cx: &mut Context<Self>) {
        let name = Self::unique_name(&self.document.axes_1d, "new_axis_1d");
        self.document.axes_1d.insert(
            name.clone(),
            vec![Axis1DSource::KeyPair {
                positive: KeyCode::KeyE,
                negative: KeyCode::KeyQ,
            }],
        );
        let entry = SelectedEntry::Axis1D(name.clone());
        self.selected = Some(entry.clone());
        self.renaming = Some((entry, name));
        self.editing_filter = false;
        self.capture = None;
        self.sync_live_action_map();
        cx.notify();
    }

    fn add_axis_2d(&mut self, cx: &mut Context<Self>) {
        let name = Self::unique_name(&self.document.axes_2d, "new_axis_2d");
        self.document.axes_2d.insert(
            name.clone(),
            vec![Axis2DSource::WasdKeys {
                up: KeyCode::KeyW,
                down: KeyCode::KeyS,
                left: KeyCode::KeyA,
                right: KeyCode::KeyD,
            }],
        );
        let entry = SelectedEntry::Axis2D(name.clone());
        self.selected = Some(entry.clone());
        self.renaming = Some((entry, name));
        self.editing_filter = false;
        self.capture = None;
        self.sync_live_action_map();
        cx.notify();
    }

    fn delete_entry(&mut self, entry: &SelectedEntry, cx: &mut Context<Self>) {
        match entry {
            SelectedEntry::Action(n) => {
                self.document.actions.remove(n);
            }
            SelectedEntry::Axis1D(n) => {
                self.document.axes_1d.remove(n);
            }
            SelectedEntry::Axis2D(n) => {
                self.document.axes_2d.remove(n);
            }
        }
        if self.selected.as_ref() == Some(entry) {
            self.selected = None;
        }
        self.renaming = None;
        self.capture = None;
        self.ensure_selection_valid();
        self.sync_live_action_map();
        cx.notify();
    }

    fn commit_rename(&mut self, cx: &mut Context<Self>) {
        let Some((entry, raw_new)) = self.renaming.take() else {
            return;
        };
        let new_name = raw_new.trim().to_string();
        if new_name.is_empty() {
            cx.notify();
            return;
        }
        match entry {
            SelectedEntry::Action(old) => {
                if old != new_name
                    && !self.document.actions.contains_key(&new_name)
                    && let Some(v) = self.document.actions.remove(&old)
                {
                    self.document.actions.insert(new_name.clone(), v);
                    self.selected = Some(SelectedEntry::Action(new_name));
                    self.sync_live_action_map();
                }
            }
            SelectedEntry::Axis1D(old) => {
                if old != new_name
                    && !self.document.axes_1d.contains_key(&new_name)
                    && let Some(v) = self.document.axes_1d.remove(&old)
                {
                    self.document.axes_1d.insert(new_name.clone(), v);
                    self.selected = Some(SelectedEntry::Axis1D(new_name));
                    self.sync_live_action_map();
                }
            }
            SelectedEntry::Axis2D(old) => {
                if old != new_name
                    && !self.document.axes_2d.contains_key(&new_name)
                    && let Some(v) = self.document.axes_2d.remove(&old)
                {
                    self.document.axes_2d.insert(new_name.clone(), v);
                    self.selected = Some(SelectedEntry::Axis2D(new_name));
                    self.sync_live_action_map();
                }
            }
        }
        cx.notify();
    }

    fn commit_float_edit(&mut self, cx: &mut Context<Self>) {
        let Some((target, buf)) = self.editing_float.take() else {
            return;
        };
        let Ok(val) = buf.trim().parse::<f32>() else {
            cx.notify();
            return;
        };
        if !val.is_finite() {
            cx.notify();
            return;
        }
        match target {
            FloatTarget::ActionBindingThreshold { action, index } => {
                if let Some(list) = self.document.actions.get_mut(&action)
                    && let Some(InputBinding::GamepadAxisThreshold { threshold, .. }) =
                        list.get_mut(index)
                {
                    *threshold = val.clamp(-1.0, 1.0);
                }
            }
            FloatTarget::Axis1DSensitivity { axis, index } => {
                if let Some(list) = self.document.axes_1d.get_mut(&axis)
                    && let Some(src) = list.get_mut(index)
                {
                    match src {
                        Axis1DSource::MouseWheelY { sensitivity }
                        | Axis1DSource::MouseWheelX { sensitivity } => {
                            *sensitivity = val;
                        }
                        _ => {}
                    }
                }
            }
            FloatTarget::Axis1DScale { axis, index } => {
                if let Some(list) = self.document.axes_1d.get_mut(&axis)
                    && let Some(src) = list.get_mut(index)
                {
                    match src {
                        Axis1DSource::GamepadTrigger { scale, .. }
                        | Axis1DSource::GamepadAxis { scale, .. } => {
                            *scale = val;
                        }
                        _ => {}
                    }
                }
            }
            FloatTarget::Axis2DMouseSensitivity { axis, index } => {
                if let Some(list) = self.document.axes_2d.get_mut(&axis)
                    && let Some(Axis2DSource::RawMouseDelta { sensitivity }) = list.get_mut(index)
                {
                    *sensitivity = val;
                }
            }
        }
        self.sync_live_action_map();
        cx.notify();
    }

    fn apply_captured_key(&mut self, key: KeyCode, cx: &mut Context<Self>) {
        let Some(target) = self.capture.take() else {
            return;
        };
        match target {
            CaptureTarget::ActionBinding { action, index } => {
                if let Some(list) = self.document.actions.get_mut(&action)
                    && let Some(slot) = list.get_mut(index)
                {
                    *slot = InputBinding::Key(key);
                }
            }
            CaptureTarget::Axis1DKey {
                axis,
                index,
                positive,
            } => {
                if let Some(list) = self.document.axes_1d.get_mut(&axis)
                    && let Some(Axis1DSource::KeyPair {
                        positive: pos,
                        negative: neg,
                    }) = list.get_mut(index)
                {
                    if positive {
                        *pos = key;
                    } else {
                        *neg = key;
                    }
                }
            }
            CaptureTarget::Axis1DSource { axis, index } => {
                if let Some(list) = self.document.axes_1d.get_mut(&axis)
                    && let Some(slot) = list.get_mut(index)
                {
                    let neg = match *slot {
                        Axis1DSource::KeyPair { negative, .. } => negative,
                        _ => KeyCode::KeyQ,
                    };
                    *slot = Axis1DSource::KeyPair {
                        positive: key,
                        negative: neg,
                    };
                    self.capture = Some(CaptureTarget::Axis1DKey {
                        axis,
                        index,
                        positive: false,
                    });
                }
            }
            CaptureTarget::Axis2DKey { axis, index, dir } => {
                if let Some(list) = self.document.axes_2d.get_mut(&axis)
                    && let Some(Axis2DSource::WasdKeys {
                        up,
                        down,
                        left,
                        right,
                    }) = list.get_mut(index)
                {
                    match dir {
                        Axis2DDir::Up => *up = key,
                        Axis2DDir::Down => *down = key,
                        Axis2DDir::Left => *left = key,
                        Axis2DDir::Right => *right = key,
                    }
                }
            }
            CaptureTarget::Axis2DSource { axis, index } => {
                if let Some(list) = self.document.axes_2d.get_mut(&axis)
                    && let Some(slot) = list.get_mut(index)
                {
                    if matches!(
                        key,
                        KeyCode::ArrowUp
                            | KeyCode::ArrowDown
                            | KeyCode::ArrowLeft
                            | KeyCode::ArrowRight
                    ) {
                        *slot = Axis2DSource::WasdKeys {
                            up: KeyCode::ArrowUp,
                            down: KeyCode::ArrowDown,
                            left: KeyCode::ArrowLeft,
                            right: KeyCode::ArrowRight,
                        };
                    } else if matches!(
                        key,
                        KeyCode::KeyW | KeyCode::KeyA | KeyCode::KeyS | KeyCode::KeyD
                    ) {
                        *slot = Axis2DSource::WasdKeys {
                            up: KeyCode::KeyW,
                            down: KeyCode::KeyS,
                            left: KeyCode::KeyA,
                            right: KeyCode::KeyD,
                        };
                    } else {
                        *slot = Axis2DSource::WasdKeys {
                            up: key,
                            down: KeyCode::KeyS,
                            left: KeyCode::KeyA,
                            right: KeyCode::KeyD,
                        };
                        self.capture = Some(CaptureTarget::Axis2DKey {
                            axis,
                            index,
                            dir: Axis2DDir::Down,
                        });
                    }
                }
            }
        }
        self.sync_live_action_map();
        cx.notify();
    }

    fn apply_captured_mouse(&mut self, btn: MouseButton, cx: &mut Context<Self>) {
        let Some(target) = self.capture.clone() else {
            return;
        };
        if let CaptureTarget::ActionBinding { action, index } = target {
            self.capture = None;
            if let Some(list) = self.document.actions.get_mut(&action)
                && let Some(slot) = list.get_mut(index)
            {
                *slot = InputBinding::MouseButton(btn);
            }
            self.sync_live_action_map();
            cx.notify();
        }
    }

    fn apply_captured_gamepad_button(&mut self, button: GamepadButton, cx: &mut Context<Self>) {
        let Some(target) = self.capture.clone() else {
            return;
        };
        if let CaptureTarget::ActionBinding { action, index } = target {
            self.capture = None;
            if let Some(list) = self.document.actions.get_mut(&action)
                && let Some(slot) = list.get_mut(index)
            {
                let gamepad_id = match *slot {
                    InputBinding::GamepadButton { gamepad_id, .. } => gamepad_id,
                    _ => None,
                };
                *slot = InputBinding::GamepadButton { gamepad_id, button };
            }
            self.sync_live_action_map();
            cx.notify();
        }
    }

    fn apply_captured_gamepad_axis(
        &mut self,
        axis: GamepadAxis,
        value: f32,
        cx: &mut Context<Self>,
    ) {
        let Some(target) = self.capture.clone() else {
            return;
        };
        match target {
            CaptureTarget::ActionBinding { action, index } => {
                if let Some(list) = self.document.actions.get_mut(&action)
                    && let Some(slot) = list.get_mut(index)
                {
                    let gamepad_id = match *slot {
                        InputBinding::GamepadButton { gamepad_id, .. }
                        | InputBinding::GamepadAxisThreshold { gamepad_id, .. } => gamepad_id,
                        _ => None,
                    };
                    let threshold = if value < 0.0 { -0.5 } else { 0.5 };
                    *slot = InputBinding::GamepadAxisThreshold {
                        gamepad_id,
                        axis,
                        threshold,
                    };
                    self.capture = None;
                    self.sync_live_action_map();
                    cx.notify();
                }
            }
            CaptureTarget::Axis1DSource {
                axis: axis_name,
                index,
            } => {
                if let Some(list) = self.document.axes_1d.get_mut(&axis_name)
                    && let Some(slot) = list.get_mut(index)
                {
                    let gamepad_id = match *slot {
                        Axis1DSource::GamepadTrigger { gamepad_id, .. }
                        | Axis1DSource::GamepadAxis { gamepad_id, .. } => gamepad_id,
                        _ => None,
                    };
                    *slot = match axis {
                        GamepadAxis::LeftTrigger => Axis1DSource::GamepadTrigger {
                            gamepad_id,
                            right: false,
                            scale: 1.0,
                        },
                        GamepadAxis::RightTrigger => Axis1DSource::GamepadTrigger {
                            gamepad_id,
                            right: true,
                            scale: 1.0,
                        },
                        other => Axis1DSource::GamepadAxis {
                            gamepad_id,
                            axis: other,
                            scale: 1.0,
                        },
                    };
                    self.capture = None;
                    self.sync_live_action_map();
                    cx.notify();
                }
            }
            CaptureTarget::Axis2DSource {
                axis: axis_name,
                index,
            } => {
                let new_src_is_left = match axis {
                    GamepadAxis::LeftStickX | GamepadAxis::LeftStickY => Some(true),
                    GamepadAxis::RightStickX | GamepadAxis::RightStickY => Some(false),
                    GamepadAxis::LeftTrigger | GamepadAxis::RightTrigger => None,
                };
                let Some(is_left) = new_src_is_left else {
                    return;
                };
                if let Some(list) = self.document.axes_2d.get_mut(&axis_name)
                    && let Some(slot) = list.get_mut(index)
                {
                    let gamepad_id = match *slot {
                        Axis2DSource::GamepadLeftStick { gamepad_id }
                        | Axis2DSource::GamepadRightStick { gamepad_id } => gamepad_id,
                        _ => None,
                    };
                    *slot = if is_left {
                        Axis2DSource::GamepadLeftStick { gamepad_id }
                    } else {
                        Axis2DSource::GamepadRightStick { gamepad_id }
                    };
                    self.capture = None;
                    self.sync_live_action_map();
                    cx.notify();
                }
            }
            _ => {}
        }
    }

    fn apply_captured_mouse_wheel(&mut self, dx: f32, dy: f32, cx: &mut Context<Self>) -> bool {
        let Some(CaptureTarget::Axis1DSource { axis, index }) = self.capture.clone() else {
            return false;
        };
        if let Some(list) = self.document.axes_1d.get_mut(&axis)
            && let Some(slot) = list.get_mut(index)
        {
            *slot = if dy.abs() >= dx.abs() {
                Axis1DSource::MouseWheelY { sensitivity: 1.0 }
            } else {
                Axis1DSource::MouseWheelX { sensitivity: 1.0 }
            };
            self.capture = None;
            self.sync_live_action_map();
            cx.notify();
            return true;
        }
        false
    }

    fn find_binding_conflicts(&self, action_name: &str, binding: InputBinding) -> Vec<String> {
        self.document
            .actions
            .iter()
            .filter(|(other, list)| other.as_str() != action_name && list.contains(&binding))
            .map(|(other, _)| other.clone())
            .collect()
    }

    fn on_key_down(
        &mut self,
        event: &KeyDownEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = event.keystroke.key.as_str();
        let mods = &event.keystroke.modifiers;

        if self.capture.is_some() {
            if key == "escape" {
                self.capture = None;
                cx.notify();
                cx.stop_propagation();
                return;
            }
            if let Some(code) = gpui_keystroke_to_key_code(&event.keystroke) {
                self.apply_captured_key(code, cx);
                cx.stop_propagation();
                return;
            }
        }

        if (mods.control || mods.platform) && key.eq_ignore_ascii_case("s") {
            if let Err(err) = self.save(cx) {
                self.status_message = Some((true, err));
                cx.notify();
            }
            cx.stop_propagation();
            return;
        }

        if let Some((_, ref mut buf)) = self.renaming {
            match key {
                "enter" => self.commit_rename(cx),
                "escape" => {
                    self.renaming = None;
                    cx.notify();
                }
                "backspace" => {
                    buf.pop();
                    cx.notify();
                }
                _ => {
                    if let Some(ch) = event.keystroke.key_char.as_deref()
                        && !mods.control
                        && !mods.alt
                        && !mods.platform
                    {
                        for c in ch.chars() {
                            if !c.is_control() {
                                buf.push(c);
                            }
                        }
                        cx.notify();
                    }
                }
            }
            cx.stop_propagation();
            return;
        }

        if let Some((_, ref mut buf)) = self.editing_float {
            match key {
                "enter" => self.commit_float_edit(cx),
                "escape" => {
                    self.editing_float = None;
                    cx.notify();
                }
                "backspace" => {
                    buf.pop();
                    cx.notify();
                }
                _ => {
                    if let Some(ch) = event.keystroke.key_char.as_deref()
                        && !mods.control
                        && !mods.alt
                        && !mods.platform
                    {
                        for c in ch.chars() {
                            if c.is_ascii_digit() || c == '.' || c == '-' {
                                buf.push(c);
                            }
                        }
                        cx.notify();
                    }
                }
            }
            cx.stop_propagation();
            return;
        }

        if self.editing_filter {
            match key {
                "escape" | "enter" => {
                    self.editing_filter = false;
                    cx.notify();
                }
                "backspace" => {
                    self.filter_query.pop();
                    cx.notify();
                }
                _ => {
                    if let Some(ch) = event.keystroke.key_char.as_deref()
                        && !mods.control
                        && !mods.alt
                        && !mods.platform
                    {
                        for c in ch.chars() {
                            if !c.is_control() {
                                self.filter_query.push(c);
                            }
                        }
                        cx.notify();
                    }
                }
            }
            cx.stop_propagation();
            return;
        }

        if key == "f2"
            && let Some(sel) = self.selected.clone()
        {
            let name = match &sel {
                SelectedEntry::Action(n) | SelectedEntry::Axis1D(n) | SelectedEntry::Axis2D(n) => {
                    n.clone()
                }
            };
            self.renaming = Some((sel, name));
            cx.notify();
            cx.stop_propagation();
            return;
        }

        if !mods.control
            && !mods.platform
            && let Some(physical_key) = gpui_keystroke_to_key_code(&event.keystroke)
        {
            self.live_input.apply_event(&InputEvent::Key {
                window: WindowId::new(0, 0),
                physical_key,
                pressed: true,
                repeat: event.is_held,
            });
            cx.notify();
        }
    }

    fn on_modifiers_changed(
        &mut self,
        event: &ModifiersChangedEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let prev = self.prev_modifiers;
        let next = event.modifiers;
        self.prev_modifiers = next;

        let pairs = [
            (prev.shift, next.shift, KeyCode::ShiftLeft),
            (prev.control, next.control, KeyCode::ControlLeft),
            (prev.alt, next.alt, KeyCode::AltLeft),
            (prev.platform, next.platform, KeyCode::SuperLeft),
        ];

        if self.capture.is_some() {
            for (was_down, is_down, key) in pairs {
                if !was_down && is_down {
                    self.apply_captured_key(key, cx);
                    cx.stop_propagation();
                    return;
                }
            }
            return;
        }

        let mut changed = false;
        for (was_down, is_down, key) in pairs {
            if was_down != is_down {
                self.live_input.apply_event(&InputEvent::Key {
                    window: WindowId::new(0, 0),
                    physical_key: key,
                    pressed: is_down,
                    repeat: false,
                });
                changed = true;
            }
        }
        if changed {
            cx.notify();
        }
    }

    fn on_key_up(
        &mut self,
        event: &KeyUpEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(physical_key) = gpui_keystroke_to_key_code(&event.keystroke) {
            self.live_input.apply_event(&InputEvent::Key {
                window: WindowId::new(0, 0),
                physical_key,
                pressed: false,
                repeat: false,
            });
            cx.notify();
        }
    }

    fn on_mouse_down(
        &mut self,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        window.focus(&self.focus_handle, cx);
        if matches!(self.capture, Some(CaptureTarget::ActionBinding { .. })) {
            let btn = gpui_mouse_button_to_platform(event.button);
            self.apply_captured_mouse(btn, cx);
            return;
        }
        self.live_input.apply_event(&InputEvent::MouseButton {
            window: WindowId::new(0, 0),
            button: gpui_mouse_button_to_platform(event.button),
            pressed: true,
        });
        cx.notify();
    }

    fn on_mouse_up(
        &mut self,
        event: &MouseUpEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.live_input.apply_event(&InputEvent::MouseButton {
            window: WindowId::new(0, 0),
            button: gpui_mouse_button_to_platform(event.button),
            pressed: false,
        });
        cx.notify();
    }

    fn on_mouse_move(
        &mut self,
        event: &MouseMoveEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let prev = self.last_mouse_pos.replace(event.position);
        let Some(prev) = prev else {
            return;
        };
        let dx: f32 = (event.position.x - prev.x).into();
        let dy: f32 = (event.position.y - prev.y).into();
        if dx.abs() <= 1e-4 && dy.abs() <= 1e-4 {
            return;
        }
        if let Some(CaptureTarget::Axis2DSource { axis, index }) = self.capture.clone() {
            self.capture_mouse_accum += dx.hypot(dy);
            if self.capture_mouse_accum >= 40.0 {
                self.capture_mouse_accum = 0.0;
                self.capture = None;
                if let Some(list) = self.document.axes_2d.get_mut(&axis)
                    && let Some(slot) = list.get_mut(index)
                {
                    let sensitivity = match *slot {
                        Axis2DSource::RawMouseDelta { sensitivity } => sensitivity,
                        _ => 0.005,
                    };
                    *slot = Axis2DSource::RawMouseDelta { sensitivity };
                }
                self.sync_live_action_map();
                cx.notify();
            }
            return;
        }
        self.live_input
            .apply_event(&InputEvent::RawMouseMotion { delta: [dx, dy] });
        self.last_transient_input = Some(Instant::now());
        cx.notify();
    }

    fn on_scroll_wheel(
        &mut self,
        event: &ScrollWheelEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let (dx, dy): (f32, f32) = match event.delta {
            ScrollDelta::Lines(pt) => (pt.x, pt.y),
            ScrollDelta::Pages(pt) => (pt.x * 10.0, pt.y * 10.0),
            ScrollDelta::Pixels(pt) => {
                let px_x: f32 = pt.x.into();
                let px_y: f32 = pt.y.into();
                (px_x / 32.0, px_y / 32.0)
            }
        };
        if self.apply_captured_mouse_wheel(dx, dy, cx) {
            cx.stop_propagation();
            return;
        }
        self.live_input.apply_event(&InputEvent::MouseWheel {
            window: WindowId::new(0, 0),
            delta: [dx, dy],
        });
        self.last_transient_input = Some(Instant::now());
        cx.notify();
    }

    fn cycle_key(current: KeyCode, delta: isize) -> KeyCode {
        let list = KeyCode::ALL_NAMED;
        let pos = list.iter().position(|&k| k == current).unwrap_or(0);
        let next = (pos as isize + delta).rem_euclid(list.len() as isize) as usize;
        list[next]
    }

    fn cycle_gamepad_button(current: GamepadButton, delta: isize) -> GamepadButton {
        let list = GamepadButton::ALL;
        let pos = list.iter().position(|&b| b == current).unwrap_or(0);
        let next = (pos as isize + delta).rem_euclid(list.len() as isize) as usize;
        list[next]
    }

    fn cycle_gamepad_axis(current: GamepadAxis, delta: isize) -> GamepadAxis {
        let list = GamepadAxis::ALL;
        let pos = list.iter().position(|&a| a == current).unwrap_or(0);
        let next = (pos as isize + delta).rem_euclid(list.len() as isize) as usize;
        list[next]
    }

    fn cycle_gamepad_id(current: Option<u32>) -> Option<u32> {
        match current {
            None => Some(0),
            Some(0) => Some(1),
            Some(1) => Some(2),
            Some(2) => Some(3),
            Some(_) => None,
        }
    }

    fn gamepad_slot_label(id: Option<u32>) -> String {
        match id {
            None => "Any Pad".to_string(),
            Some(n) => format!("Pad #{n}"),
        }
    }

    // -------------------------------------------------------------------------
    // Modular render helpers (kept separate to avoid oversized debug stack frames)
    // -------------------------------------------------------------------------

    #[inline(never)]
    fn render_top_bar(&self, dirty: bool, cx: &mut Context<Self>) -> AnyElement {
        let default_abs = self.host.borrow().default_input_map_abs_path();
        let is_project_default = self
            .file_path
            .as_ref()
            .zip(default_abs.as_ref())
            .is_some_and(|(a, b)| a == b);

        let file_label = self
            .file_path
            .as_ref()
            .and_then(|p| {
                self.host
                    .borrow()
                    .assets_root()
                    .and_then(|root| p.strip_prefix(root).ok())
                    .map(|rel| format!("assets/{}", rel.to_string_lossy().replace('\\', "/")))
                    .or_else(|| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            })
            .unwrap_or_else(|| "(Unsaved Input Map)".to_string());

        div()
            .px(px(10.0))
            .py(px(6.0))
            .bg(rgb(0x1b1f27))
            .border_b_1()
            .border_color(rgb(0x2a303c))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.0))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .px(px(5.0))
                            .py(px(1.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x0ea5e9))
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xffffff))
                            .child("INP"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xe2e8f0))
                            .child(if dirty {
                                format!("{file_label} *")
                            } else {
                                file_label
                            }),
                    )
                    .when(is_project_default, |el| {
                        el.child(
                            div()
                                .px(px(5.0))
                                .py(px(1.0))
                                .rounded(px(3.0))
                                .bg(rgb(0x166534))
                                .text_xs()
                                .text_color(rgb(0xdcfce7))
                                .child("Project Default"),
                        )
                    }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .when(!is_project_default && self.file_path.is_some(), |el| {
                        el.child(
                            div()
                                .id("inp-set-default")
                                .px(px(8.0))
                                .py(px(3.0))
                                .rounded(px(4.0))
                                .cursor_pointer()
                                .bg(rgb(0x2b303b))
                                .text_xs()
                                .text_color(rgb(0xd8dee9))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    if let Some(path) = this.file_path.clone() {
                                        let res =
                                            this.host.borrow_mut().set_default_input_map_path(&path);
                                        match res {
                                            Ok(()) => {
                                                this.status_message = Some((
                                                    false,
                                                    "Set as project default input map".to_string(),
                                                ));
                                                cx.emit(EditorChanged);
                                            }
                                            Err(err) => {
                                                this.status_message = Some((true, err));
                                            }
                                        }
                                        cx.notify();
                                    }
                                }))
                                .child("Set Default"),
                        )
                    })
                    .child(
                        div()
                            .id("inp-new-file")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .bg(rgb(0x2b303b))
                            .text_xs()
                            .text_color(rgb(0xd8dee9))
                            .on_click(cx.listener(|this, _, _, cx| {
                                let res = this.host.borrow_mut().create_input_map_file("input_map");
                                match res {
                                    Ok(path) => {
                                        if let Err(err) = this.open_file(&path, cx) {
                                            this.status_message = Some((true, err));
                                        } else {
                                            this.status_message = Some((
                                                false,
                                                format!(
                                                    "Created {}",
                                                    path.file_name()
                                                        .and_then(|n| n.to_str())
                                                        .unwrap_or("input_map.rinput.ron")
                                                ),
                                            ));
                                        }
                                        cx.emit(EditorChanged);
                                    }
                                    Err(err) => {
                                        this.status_message = Some((true, err));
                                    }
                                }
                                cx.notify();
                            }))
                            .child("New"),
                    )
                    .child(
                        div()
                            .id("inp-revert")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .bg(if dirty { rgb(0x2b303b) } else { rgb(0x1f242e) })
                            .text_xs()
                            .text_color(if dirty { rgb(0xd8dee9) } else { rgb(0x475569) })
                            .on_click(cx.listener(|this, _, _, cx| {
                                if this.is_dirty() {
                                    this.revert(cx);
                                }
                            }))
                            .child("Revert"),
                    )
                    .child(
                        div()
                            .id("inp-save")
                            .px(px(10.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .bg(if dirty { rgb(0x2563eb) } else { rgb(0x2b303b) })
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xffffff))
                            .on_click(cx.listener(|this, _, _, cx| {
                                if let Err(err) = this.save(cx) {
                                    this.status_message = Some((true, err));
                                    cx.notify();
                                }
                            }))
                            .child("Save"),
                    ),
            )
            .into_any_element()
    }

    #[inline(never)]
    fn render_sub_bar(&self, live_map: &ActionMap, cx: &mut Context<Self>) -> AnyElement {
        let mut live_summary_parts: Vec<String> = Vec::new();
        for name in live_map.action_names() {
            if live_map.is_action_down(name, &self.live_input) {
                live_summary_parts.push(format!("[{name}]"));
            }
        }
        for name in live_map.axis_1d_names() {
            let v = live_map.axis_1d(name, &self.live_input);
            if v.abs() > 1e-4 {
                live_summary_parts.push(format!("{name}: {v:+.2}"));
            }
        }
        for name in live_map.axis_2d_names() {
            let [x, y] = live_map.axis_2d(name, &self.live_input);
            if x.abs() > 1e-4 || y.abs() > 1e-4 {
                live_summary_parts.push(format!("{name}: ({x:+.2}, {y:+.2})"));
            }
        }
        let connected_gamepads = self.live_input.connected_gamepads().count();
        let live_text = if live_summary_parts.is_empty() {
            if connected_gamepads > 0 {
                format!(
                    "Live Test: key / mouse / wheel / gamepad ({connected_gamepads} connected)"
                )
            } else {
                "Live Test: key / mouse / wheel / gamepad".to_string()
            }
        } else {
            format!("Live: {}", live_summary_parts.join("  "))
        };

        let filter_display = if self.filter_query.is_empty() && !self.editing_filter {
            "Filter actions & axes...".to_string()
        } else if self.editing_filter {
            format!("{}|", self.filter_query)
        } else {
            self.filter_query.clone()
        };

        div()
            .px(px(10.0))
            .py(px(5.0))
            .bg(rgb(0x161920))
            .border_b_1()
            .border_color(rgb(0x2a303c))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(10.0))
            .child(
                div()
                    .id("inp-filter-box")
                    .w(px(230.0))
                    .px(px(8.0))
                    .py(px(3.0))
                    .rounded(px(4.0))
                    .cursor_pointer()
                    .bg(rgb(0x202530))
                    .border_1()
                    .border_color(if self.editing_filter {
                        rgb(0x3b82f6)
                    } else {
                        rgb(0x2e3545)
                    })
                    .text_xs()
                    .text_color(if self.filter_query.is_empty() && !self.editing_filter {
                        rgb(0x64748b)
                    } else {
                        rgb(0xe2e8f0)
                    })
                    .on_click(cx.listener(|this, _, window, cx| {
                        window.focus(&this.focus_handle, cx);
                        this.editing_filter = true;
                        this.renaming = None;
                        this.editing_float = None;
                        this.capture = None;
                        cx.notify();
                    }))
                    .child(filter_display),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(if live_summary_parts.is_empty() {
                        rgb(0x64748b)
                    } else {
                        rgb(0x4ade80)
                    })
                    .child(live_text),
            )
            .into_any_element()
    }

    #[inline(never)]
    fn render_list_row(
        &self,
        id_prefix: &'static str,
        idx: usize,
        entry: SelectedEntry,
        label: String,
        count: usize,
        active: bool,
        sel_bg: u32,
        sel_border: u32,
        active_dot: u32,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let is_sel = self.selected.as_ref() == Some(&entry);
        let sel_entry = entry.clone();
        let del_entry = entry;

        div()
            .id((id_prefix, idx * 2))
            .px(px(8.0))
            .py(px(4.0))
            .rounded(px(4.0))
            .cursor_pointer()
            .bg(if is_sel { rgb(sel_bg) } else { rgb(0x1d212b) })
            .border_1()
            .border_color(if is_sel { rgb(sel_border) } else { rgb(0x262b36) })
            .flex()
            .items_center()
            .justify_between()
            .on_click(cx.listener(move |this, _, window, cx| {
                window.focus(&this.focus_handle, cx);
                this.selected = Some(sel_entry.clone());
                this.renaming = None;
                this.editing_float = None;
                this.editing_filter = false;
                this.capture = None;
                cx.notify();
            }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .w(px(7.0))
                            .h(px(7.0))
                            .rounded(px(4.0))
                            .bg(if active { rgb(active_dot) } else { rgb(0x475569) }),
                    )
                    .child(div().text_xs().text_color(rgb(0xe2e8f0)).child(label)),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x64748b))
                            .child(format!("({count})")),
                    )
                    .child(
                        div()
                            .id((id_prefix, idx * 2 + 1))
                            .px(px(4.0))
                            .rounded(px(2.0))
                            .cursor_pointer()
                            .text_xs()
                            .text_color(rgb(0xf87171))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.delete_entry(&del_entry, cx);
                            }))
                            .child("x"),
                    ),
            )
            .into_any_element()
    }

    #[inline(never)]
    fn render_left_list(&self, live_map: &ActionMap, cx: &mut Context<Self>) -> AnyElement {
        let filter_lc = self.filter_query.to_ascii_lowercase();
        let mut left_list = div()
            .id("inp-left-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .track_scroll(&self.list_scroll)
            .p(px(8.0))
            .flex()
            .flex_col()
            .gap(px(4.0));

        // Actions section header.
        left_list = left_list.child(
            div()
                .pb(px(2.0))
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(0x94a3b8))
                        .child("ACTIONS"),
                )
                .child(
                    div()
                        .id("inp-add-action")
                        .px(px(6.0))
                        .py(px(1.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .bg(rgb(0x2563eb))
                        .text_xs()
                        .text_color(rgb(0xffffff))
                        .on_click(cx.listener(|this, _, window, cx| {
                            window.focus(&this.focus_handle, cx);
                            this.add_action(cx);
                        }))
                        .child("+ Action"),
                ),
        );

        for (idx, (name, list)) in self
            .document
            .actions
            .iter()
            .filter(|(n, _)| filter_lc.is_empty() || n.to_ascii_lowercase().contains(&filter_lc))
            .enumerate()
        {
            let active = live_map.is_action_down(name, &self.live_input);
            left_list = left_list.child(self.render_list_row(
                "inp-act",
                idx,
                SelectedEntry::Action(name.clone()),
                name.clone(),
                list.len(),
                active,
                0x26354d,
                0x3b82f6,
                0x4ade80,
                cx,
            ));
        }

        // 1D Axes section header.
        left_list = left_list.child(
            div()
                .pt(px(10.0))
                .pb(px(2.0))
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(0x94a3b8))
                        .child("1D AXES"),
                )
                .child(
                    div()
                        .id("inp-add-axis1d")
                        .px(px(6.0))
                        .py(px(1.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .bg(rgb(0x0d9488))
                        .text_xs()
                        .text_color(rgb(0xffffff))
                        .on_click(cx.listener(|this, _, window, cx| {
                            window.focus(&this.focus_handle, cx);
                            this.add_axis_1d(cx);
                        }))
                        .child("+ 1D Axis"),
                ),
        );

        for (idx, (name, list)) in self
            .document
            .axes_1d
            .iter()
            .filter(|(n, _)| filter_lc.is_empty() || n.to_ascii_lowercase().contains(&filter_lc))
            .enumerate()
        {
            let active = live_map.axis_1d(name, &self.live_input).abs() > 1e-4;
            left_list = left_list.child(self.render_list_row(
                "inp-a1d",
                idx,
                SelectedEntry::Axis1D(name.clone()),
                name.clone(),
                list.len(),
                active,
                0x1f383d,
                0x14b8a6,
                0x2dd4bf,
                cx,
            ));
        }

        // 2D Axes section header.
        left_list = left_list.child(
            div()
                .pt(px(10.0))
                .pb(px(2.0))
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(0x94a3b8))
                        .child("2D AXES"),
                )
                .child(
                    div()
                        .id("inp-add-axis2d")
                        .px(px(6.0))
                        .py(px(1.0))
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .bg(rgb(0x7c3aed))
                        .text_xs()
                        .text_color(rgb(0xffffff))
                        .on_click(cx.listener(|this, _, window, cx| {
                            window.focus(&this.focus_handle, cx);
                            this.add_axis_2d(cx);
                        }))
                        .child("+ 2D Axis"),
                ),
        );

        for (idx, (name, list)) in self
            .document
            .axes_2d
            .iter()
            .filter(|(n, _)| filter_lc.is_empty() || n.to_ascii_lowercase().contains(&filter_lc))
            .enumerate()
        {
            let [x, y] = live_map.axis_2d(name, &self.live_input);
            let active = x.abs() > 1e-4 || y.abs() > 1e-4;
            left_list = left_list.child(self.render_list_row(
                "inp-a2d",
                idx,
                SelectedEntry::Axis2D(name.clone()),
                name.clone(),
                list.len(),
                active,
                0x2e2246,
                0x8b5cf6,
                0xc084fc,
                cx,
            ));
        }

        left_list.into_any_element()
    }

    #[inline(never)]
    fn render_detail_header(&self, sel_entry: &SelectedEntry, cx: &mut Context<Self>) -> AnyElement {
        let (kind_label, entry_name) = match sel_entry {
            SelectedEntry::Action(n) => ("Action", n.clone()),
            SelectedEntry::Axis1D(n) => ("1D Axis", n.clone()),
            SelectedEntry::Axis2D(n) => ("2D Axis", n.clone()),
        };

        let is_renaming = self.renaming.as_ref().is_some_and(|(e, _)| e == sel_entry);
        let rename_buf = self
            .renaming
            .as_ref()
            .map(|(_, s)| s.clone())
            .unwrap_or_default();

        let rename_entry_btn = sel_entry.clone();
        let rename_name_btn = entry_name.clone();
        let del_entry_btn = sel_entry.clone();

        div()
            .pb(px(8.0))
            .border_b_1()
            .border_color(rgb(0x2a303c))
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child(format!("{kind_label}:")),
                    )
                    .child(if is_renaming {
                        div()
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(4.0))
                            .bg(rgb(0x1f2633))
                            .border_1()
                            .border_color(rgb(0x3b82f6))
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xffffff))
                            .child(format!("{rename_buf}|"))
                    } else {
                        div()
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xf1f5f9))
                            .child(entry_name)
                    })
                    .when(!is_renaming, |el| {
                        el.child(
                            div()
                                .id("inp-rename-btn")
                                .px(px(6.0))
                                .py(px(2.0))
                                .rounded(px(3.0))
                                .cursor_pointer()
                                .bg(rgb(0x2b303b))
                                .text_xs()
                                .text_color(rgb(0x94a3b8))
                                .on_click(cx.listener(move |this, _, window, cx| {
                                    window.focus(&this.focus_handle, cx);
                                    this.renaming = Some((
                                        rename_entry_btn.clone(),
                                        rename_name_btn.clone(),
                                    ));
                                    this.editing_filter = false;
                                    this.editing_float = None;
                                    cx.notify();
                                }))
                                .child("Rename"),
                        )
                    }),
            )
            .child(
                div()
                    .id("inp-detail-delete")
                    .px(px(8.0))
                    .py(px(3.0))
                    .rounded(px(4.0))
                    .cursor_pointer()
                    .bg(rgb(0x7f1d1d))
                    .text_xs()
                    .text_color(rgb(0xfecaca))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.delete_entry(&del_entry_btn, cx);
                    }))
                    .child("Delete"),
            )
            .into_any_element()
    }

    #[inline(never)]
    fn render_action_binding_value(
        &self,
        action_name: &str,
        idx: usize,
        binding: InputBinding,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let mut value_area = div().flex().items_center().gap(px(6.0));
        match binding {
            InputBinding::Key(k) => {
                let prev_act = action_name.to_string();
                let next_act = action_name.to_string();
                value_area = value_area
                    .child(
                        div()
                            .id(("inp-key-prev", idx))
                            .px(px(5.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x2b303b))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.actions.get_mut(&prev_act)
                                    && let Some(slot) = list.get_mut(idx)
                                {
                                    *slot = InputBinding::Key(Self::cycle_key(k, -1));
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child("<"),
                    )
                    .child(
                        div()
                            .min_w(px(72.0))
                            .px(px(8.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x141820))
                            .text_xs()
                            .text_color(rgb(0xf8fafc))
                            .child(k.label()),
                    )
                    .child(
                        div()
                            .id(("inp-key-next", idx))
                            .px(px(5.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x2b303b))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.actions.get_mut(&next_act)
                                    && let Some(slot) = list.get_mut(idx)
                                {
                                    *slot = InputBinding::Key(Self::cycle_key(k, 1));
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child(">"),
                    );
            }
            InputBinding::MouseButton(btn) => {
                for (mi, &candidate) in MouseButton::ALL_NAMED.iter().enumerate() {
                    let m_act = action_name.to_string();
                    let active = candidate == btn;
                    value_area = value_area.child(
                        div()
                            .id(("inp-mbtn", idx * 16 + mi))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .text_xs()
                            .bg(if active { rgb(0x0ea5e9) } else { rgb(0x2b303b) })
                            .text_color(rgb(0xffffff))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.actions.get_mut(&m_act)
                                    && let Some(slot) = list.get_mut(idx)
                                {
                                    *slot = InputBinding::MouseButton(candidate);
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child(match candidate {
                                MouseButton::Left => "LMB",
                                MouseButton::Right => "RMB",
                                MouseButton::Middle => "MMB",
                                MouseButton::Back => "Back",
                                MouseButton::Forward => "Fwd",
                                MouseButton::Other(_) => "Other",
                            }),
                    );
                }
            }
            InputBinding::GamepadButton { gamepad_id, button } => {
                let slot_act = action_name.to_string();
                let prev_act = action_name.to_string();
                let next_act = action_name.to_string();
                value_area = value_area
                    .child(
                        div()
                            .id(("inp-pad-slot", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x334155))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.actions.get_mut(&slot_act)
                                    && let Some(InputBinding::GamepadButton {
                                        gamepad_id: gid,
                                        ..
                                    }) = list.get_mut(idx)
                                {
                                    *gid = Self::cycle_gamepad_id(*gid);
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child(Self::gamepad_slot_label(gamepad_id)),
                    )
                    .child(
                        div()
                            .id(("inp-pad-prev", idx))
                            .px(px(5.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x2b303b))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.actions.get_mut(&prev_act)
                                    && let Some(InputBinding::GamepadButton { button: b, .. }) =
                                        list.get_mut(idx)
                                {
                                    *b = Self::cycle_gamepad_button(*b, -1);
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child("<"),
                    )
                    .child(
                        div()
                            .px(px(8.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x141820))
                            .text_xs()
                            .text_color(rgb(0xf8fafc))
                            .child(button.label()),
                    )
                    .child(
                        div()
                            .id(("inp-pad-next", idx))
                            .px(px(5.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x2b303b))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.actions.get_mut(&next_act)
                                    && let Some(InputBinding::GamepadButton { button: b, .. }) =
                                        list.get_mut(idx)
                                {
                                    *b = Self::cycle_gamepad_button(*b, 1);
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child(">"),
                    );
            }
            InputBinding::GamepadAxisThreshold {
                gamepad_id,
                axis,
                threshold,
            } => {
                let slot_act = action_name.to_string();
                let prev_act = action_name.to_string();
                let next_act = action_name.to_string();
                let target = FloatTarget::ActionBindingThreshold {
                    action: action_name.to_string(),
                    index: idx,
                };
                let editing_this = self.editing_float.as_ref().is_some_and(|(t, _)| t == &target);
                let threshold_lbl = if editing_this {
                    format!(
                        "{}|",
                        self.editing_float
                            .as_ref()
                            .map(|(_, s)| s.as_str())
                            .unwrap_or("")
                    )
                } else {
                    format!("{threshold:+.2}")
                };
                let edit_target = target;
                value_area = value_area
                    .child(
                        div()
                            .id(("inp-at-slot", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x334155))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.actions.get_mut(&slot_act)
                                    && let Some(InputBinding::GamepadAxisThreshold {
                                        gamepad_id: gid,
                                        ..
                                    }) = list.get_mut(idx)
                                {
                                    *gid = Self::cycle_gamepad_id(*gid);
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child(Self::gamepad_slot_label(gamepad_id)),
                    )
                    .child(
                        div()
                            .id(("inp-at-prev", idx))
                            .px(px(5.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x2b303b))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.actions.get_mut(&prev_act)
                                    && let Some(InputBinding::GamepadAxisThreshold {
                                        axis: a,
                                        ..
                                    }) = list.get_mut(idx)
                                {
                                    *a = Self::cycle_gamepad_axis(*a, -1);
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child("<"),
                    )
                    .child(
                        div()
                            .px(px(8.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x141820))
                            .text_xs()
                            .text_color(rgb(0xf8fafc))
                            .child(axis.label()),
                    )
                    .child(
                        div()
                            .id(("inp-at-next", idx))
                            .px(px(5.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x2b303b))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.actions.get_mut(&next_act)
                                    && let Some(InputBinding::GamepadAxisThreshold {
                                        axis: a,
                                        ..
                                    }) = list.get_mut(idx)
                                {
                                    *a = Self::cycle_gamepad_axis(*a, 1);
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child(">"),
                    )
                    .child(div().text_xs().text_color(rgb(0x94a3b8)).child("Thresh:"))
                    .child(
                        div()
                            .id(("inp-at-thresh", idx))
                            .px(px(8.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x141820))
                            .border_1()
                            .border_color(if editing_this {
                                rgb(0x3b82f6)
                            } else {
                                rgb(0x2e3545)
                            })
                            .text_xs()
                            .text_color(rgb(0xf8fafc))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                window.focus(&this.focus_handle, cx);
                                this.editing_float =
                                    Some((edit_target.clone(), format!("{threshold:.2}")));
                                this.renaming = None;
                                this.editing_filter = false;
                                cx.notify();
                            }))
                            .child(threshold_lbl),
                    );
            }
        }
        value_area.into_any_element()
    }

    #[inline(never)]
    fn render_action_binding_row(
        &self,
        action_name: &str,
        idx: usize,
        binding: InputBinding,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let is_capturing = self.capture
            == Some(CaptureTarget::ActionBinding {
                action: action_name.to_string(),
                index: idx,
            });
        let conflicts = self.find_binding_conflicts(action_name, binding);

        let kind_key_action = action_name.to_string();
        let kind_mouse_action = action_name.to_string();
        let kind_pad_action = action_name.to_string();
        let kind_axis_action = action_name.to_string();
        let rm_action = action_name.to_string();

        let is_key = matches!(binding, InputBinding::Key(_));
        let is_mouse = matches!(binding, InputBinding::MouseButton(_));
        let is_pad = matches!(binding, InputBinding::GamepadButton { .. });
        let is_axis_thresh = matches!(binding, InputBinding::GamepadAxisThreshold { .. });

        let kind_pills = div()
            .flex()
            .items_center()
            .gap(px(3.0))
            .child(
                div()
                    .id(("inp-bkind-key", idx))
                    .px(px(6.0))
                    .py(px(2.0))
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .text_xs()
                    .bg(if is_key { rgb(0x3b82f6) } else { rgb(0x2b303b) })
                    .text_color(rgb(0xffffff))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if let Some(list) = this.document.actions.get_mut(&kind_key_action)
                            && let Some(slot) = list.get_mut(idx)
                        {
                            *slot = InputBinding::Key(KeyCode::Space);
                            this.sync_live_action_map();
                            cx.notify();
                        }
                    }))
                    .child("Key"),
            )
            .child(
                div()
                    .id(("inp-bkind-mouse", idx))
                    .px(px(6.0))
                    .py(px(2.0))
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .text_xs()
                    .bg(if is_mouse { rgb(0x3b82f6) } else { rgb(0x2b303b) })
                    .text_color(rgb(0xffffff))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if let Some(list) = this.document.actions.get_mut(&kind_mouse_action)
                            && let Some(slot) = list.get_mut(idx)
                        {
                            *slot = InputBinding::MouseButton(MouseButton::Left);
                            this.sync_live_action_map();
                            cx.notify();
                        }
                    }))
                    .child("Mouse"),
            )
            .child(
                div()
                    .id(("inp-bkind-pad", idx))
                    .px(px(6.0))
                    .py(px(2.0))
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .text_xs()
                    .bg(if is_pad { rgb(0x3b82f6) } else { rgb(0x2b303b) })
                    .text_color(rgb(0xffffff))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if let Some(list) = this.document.actions.get_mut(&kind_pad_action)
                            && let Some(slot) = list.get_mut(idx)
                        {
                            *slot = InputBinding::GamepadButton {
                                gamepad_id: None,
                                button: GamepadButton::South,
                            };
                            this.sync_live_action_map();
                            cx.notify();
                        }
                    }))
                    .child("Gamepad"),
            )
            .child(
                div()
                    .id(("inp-bkind-axis", idx))
                    .px(px(6.0))
                    .py(px(2.0))
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .text_xs()
                    .bg(if is_axis_thresh {
                        rgb(0x3b82f6)
                    } else {
                        rgb(0x2b303b)
                    })
                    .text_color(rgb(0xffffff))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if let Some(list) = this.document.actions.get_mut(&kind_axis_action)
                            && let Some(slot) = list.get_mut(idx)
                        {
                            *slot = InputBinding::GamepadAxisThreshold {
                                gamepad_id: None,
                                axis: GamepadAxis::RightTrigger,
                                threshold: 0.5,
                            };
                            this.sync_live_action_map();
                            cx.notify();
                        }
                    }))
                    .child("Axis"),
            );

        let value_el = self.render_action_binding_value(action_name, idx, binding, cx);
        let cap_act = action_name.to_string();
        let listen_btn = div()
            .id(("inp-bind-listen", idx))
            .px(px(8.0))
            .py(px(2.0))
            .rounded(px(3.0))
            .cursor_pointer()
            .bg(if is_capturing {
                rgb(0xd97706)
            } else {
                rgb(0x334155)
            })
            .text_xs()
            .text_color(rgb(0xffffff))
            .on_click(cx.listener(move |this, _, window, cx| {
                window.focus(&this.focus_handle, cx);
                this.capture = Some(CaptureTarget::ActionBinding {
                    action: cap_act.clone(),
                    index: idx,
                });
                cx.notify();
            }))
            .child(if is_capturing {
                "Press any input..."
            } else {
                "Listen"
            });

        let mut row = div()
            .p(px(8.0))
            .rounded(px(5.0))
            .bg(rgb(0x1d212b))
            .border_1()
            .border_color(if is_capturing {
                rgb(0xf59e0b)
            } else {
                rgb(0x2a303c)
            })
            .flex()
            .flex_col()
            .gap(px(6.0))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(10.0))
                            .child(kind_pills)
                            .child(value_el)
                            .child(listen_btn),
                    )
                    .child(
                        div()
                            .id(("inp-bind-rm", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x4c1d24))
                            .text_xs()
                            .text_color(rgb(0xfecaca))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.actions.get_mut(&rm_action)
                                    && idx < list.len()
                                {
                                    list.remove(idx);
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child("x"),
                    ),
            );

        if !conflicts.is_empty() {
            row = row.child(
                div()
                    .text_xs()
                    .text_color(rgb(0xfbbf24))
                    .child(format!("Warning: also bound to {}", conflicts.join(", "))),
            );
        }

        row.into_any_element()
    }

    #[inline(never)]
    fn render_action_detail(&self, action_name: String, cx: &mut Context<Self>) -> AnyElement {
        let bindings = self
            .document
            .actions
            .get(&action_name)
            .cloned()
            .unwrap_or_default();

        let mut col = div().flex().flex_col().gap(px(8.0));
        for (idx, binding) in bindings.into_iter().enumerate() {
            col = col.child(self.render_action_binding_row(&action_name, idx, binding, cx));
        }

        let add_key_act = action_name.clone();
        let add_mouse_act = action_name.clone();
        let add_pad_act = action_name;
        col = col.child(
            div()
                .flex()
                .items_center()
                .gap(px(6.0))
                .child(
                    div()
                        .id("inp-add-bind-key")
                        .px(px(8.0))
                        .py(px(4.0))
                        .rounded(px(4.0))
                        .cursor_pointer()
                        .bg(rgb(0x2563eb))
                        .text_xs()
                        .text_color(rgb(0xffffff))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.document
                                .actions
                                .entry(add_key_act.clone())
                                .or_default()
                                .push(InputBinding::Key(KeyCode::Space));
                            this.sync_live_action_map();
                            cx.notify();
                        }))
                        .child("+ Key Binding"),
                )
                .child(
                    div()
                        .id("inp-add-bind-mouse")
                        .px(px(8.0))
                        .py(px(4.0))
                        .rounded(px(4.0))
                        .cursor_pointer()
                        .bg(rgb(0x2b303b))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.document
                                .actions
                                .entry(add_mouse_act.clone())
                                .or_default()
                                .push(InputBinding::MouseButton(MouseButton::Left));
                            this.sync_live_action_map();
                            cx.notify();
                        }))
                        .child("+ Mouse Binding"),
                )
                .child(
                    div()
                        .id("inp-add-bind-pad")
                        .px(px(8.0))
                        .py(px(4.0))
                        .rounded(px(4.0))
                        .cursor_pointer()
                        .bg(rgb(0x2b303b))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.document
                                .actions
                                .entry(add_pad_act.clone())
                                .or_default()
                                .push(InputBinding::GamepadButton {
                                    gamepad_id: None,
                                    button: GamepadButton::South,
                                });
                            this.sync_live_action_map();
                            cx.notify();
                        }))
                        .child("+ Gamepad Binding"),
                ),
        );

        col.into_any_element()
    }

    #[inline(never)]
    fn render_axis1d_source_row(
        &self,
        axis_name: &str,
        idx: usize,
        src: Axis1DSource,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let rm_axis = axis_name.to_string();
        let mut inner = div().flex().items_center().gap(px(8.0)).flex_wrap();
        match src {
            Axis1DSource::KeyPair { positive, negative } => {
                let cap_neg = axis_name.to_string();
                let cap_pos = axis_name.to_string();
                let neg_cap = self.capture
                    == Some(CaptureTarget::Axis1DKey {
                        axis: axis_name.to_string(),
                        index: idx,
                        positive: false,
                    });
                let pos_cap = self.capture
                    == Some(CaptureTarget::Axis1DKey {
                        axis: axis_name.to_string(),
                        index: idx,
                        positive: true,
                    });
                inner = inner
                    .child(
                        div()
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x0d9488))
                            .text_xs()
                            .text_color(rgb(0xffffff))
                            .child("KeyPair"),
                    )
                    .child(div().text_xs().text_color(rgb(0x94a3b8)).child("Neg (-1):"))
                    .child(
                        div()
                            .id(("inp-a1-neg", idx))
                            .px(px(8.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(if neg_cap { rgb(0xd97706) } else { rgb(0x2b303b) })
                            .text_xs()
                            .text_color(rgb(0xffffff))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                window.focus(&this.focus_handle, cx);
                                this.capture = Some(CaptureTarget::Axis1DKey {
                                    axis: cap_neg.clone(),
                                    index: idx,
                                    positive: false,
                                });
                                cx.notify();
                            }))
                            .child(if neg_cap {
                                "Press key...".to_string()
                            } else {
                                negative.label()
                            }),
                    )
                    .child(div().text_xs().text_color(rgb(0x94a3b8)).child("Pos (+1):"))
                    .child(
                        div()
                            .id(("inp-a1-pos", idx))
                            .px(px(8.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(if pos_cap { rgb(0xd97706) } else { rgb(0x2b303b) })
                            .text_xs()
                            .text_color(rgb(0xffffff))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                window.focus(&this.focus_handle, cx);
                                this.capture = Some(CaptureTarget::Axis1DKey {
                                    axis: cap_pos.clone(),
                                    index: idx,
                                    positive: true,
                                });
                                cx.notify();
                            }))
                            .child(if pos_cap {
                                "Press key...".to_string()
                            } else {
                                positive.label()
                            }),
                    );
            }
            Axis1DSource::MouseWheelY { sensitivity }
            | Axis1DSource::MouseWheelX { sensitivity } => {
                let is_y = matches!(src, Axis1DSource::MouseWheelY { .. });
                let target = FloatTarget::Axis1DSensitivity {
                    axis: axis_name.to_string(),
                    index: idx,
                };
                let editing_this = self.editing_float.as_ref().is_some_and(|(t, _)| t == &target);
                let label = if editing_this {
                    format!(
                        "{}|",
                        self.editing_float
                            .as_ref()
                            .map(|(_, s)| s.as_str())
                            .unwrap_or("")
                    )
                } else {
                    format!("{sensitivity:.2}")
                };
                let edit_target = target;
                inner = inner
                    .child(
                        div()
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x0284c7))
                            .text_xs()
                            .text_color(rgb(0xffffff))
                            .child(if is_y { "MouseWheelY" } else { "MouseWheelX" }),
                    )
                    .child(div().text_xs().text_color(rgb(0x94a3b8)).child("Sensitivity:"))
                    .child(
                        div()
                            .id(("inp-a1-sens", idx))
                            .px(px(8.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x141820))
                            .border_1()
                            .border_color(if editing_this {
                                rgb(0x3b82f6)
                            } else {
                                rgb(0x2e3545)
                            })
                            .text_xs()
                            .text_color(rgb(0xf8fafc))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                window.focus(&this.focus_handle, cx);
                                this.editing_float =
                                    Some((edit_target.clone(), format!("{sensitivity:.2}")));
                                this.renaming = None;
                                this.editing_filter = false;
                                cx.notify();
                            }))
                            .child(label),
                    );
            }
            Axis1DSource::GamepadTrigger {
                gamepad_id,
                right,
                scale,
            } => {
                let slot_ax = axis_name.to_string();
                let side_ax = axis_name.to_string();
                let target = FloatTarget::Axis1DScale {
                    axis: axis_name.to_string(),
                    index: idx,
                };
                let editing_this = self.editing_float.as_ref().is_some_and(|(t, _)| t == &target);
                let scale_lbl = if editing_this {
                    format!(
                        "{}|",
                        self.editing_float
                            .as_ref()
                            .map(|(_, s)| s.as_str())
                            .unwrap_or("")
                    )
                } else {
                    format!("{scale:.2}")
                };
                let edit_target = target;
                inner = inner
                    .child(
                        div()
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x6366f1))
                            .text_xs()
                            .text_color(rgb(0xffffff))
                            .child("GamepadTrigger"),
                    )
                    .child(
                        div()
                            .id(("inp-a1-trig-slot", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x334155))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.axes_1d.get_mut(&slot_ax)
                                    && let Some(Axis1DSource::GamepadTrigger {
                                        gamepad_id: gid,
                                        ..
                                    }) = list.get_mut(idx)
                                {
                                    *gid = Self::cycle_gamepad_id(*gid);
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child(Self::gamepad_slot_label(gamepad_id)),
                    )
                    .child(
                        div()
                            .id(("inp-a1-trig-side", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x2b303b))
                            .text_xs()
                            .text_color(rgb(0xffffff))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.axes_1d.get_mut(&side_ax)
                                    && let Some(Axis1DSource::GamepadTrigger { right: r, .. }) =
                                        list.get_mut(idx)
                                {
                                    *r = !*r;
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child(if right { "Right (RT)" } else { "Left (LT)" }),
                    )
                    .child(div().text_xs().text_color(rgb(0x94a3b8)).child("Scale:"))
                    .child(
                        div()
                            .id(("inp-a1-trig-scale", idx))
                            .px(px(8.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x141820))
                            .border_1()
                            .border_color(if editing_this {
                                rgb(0x3b82f6)
                            } else {
                                rgb(0x2e3545)
                            })
                            .text_xs()
                            .text_color(rgb(0xf8fafc))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                window.focus(&this.focus_handle, cx);
                                this.editing_float =
                                    Some((edit_target.clone(), format!("{scale:.2}")));
                                cx.notify();
                            }))
                            .child(scale_lbl),
                    );
            }
            Axis1DSource::GamepadAxis {
                gamepad_id,
                axis,
                scale,
            } => {
                let slot_ax = axis_name.to_string();
                let prev_ax = axis_name.to_string();
                let next_ax = axis_name.to_string();
                let target = FloatTarget::Axis1DScale {
                    axis: axis_name.to_string(),
                    index: idx,
                };
                let editing_this = self.editing_float.as_ref().is_some_and(|(t, _)| t == &target);
                let scale_lbl = if editing_this {
                    format!(
                        "{}|",
                        self.editing_float
                            .as_ref()
                            .map(|(_, s)| s.as_str())
                            .unwrap_or("")
                    )
                } else {
                    format!("{scale:.2}")
                };
                let edit_target = target;
                inner = inner
                    .child(
                        div()
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x6366f1))
                            .text_xs()
                            .text_color(rgb(0xffffff))
                            .child("GamepadAxis"),
                    )
                    .child(
                        div()
                            .id(("inp-a1-gax-slot", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x334155))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.axes_1d.get_mut(&slot_ax)
                                    && let Some(Axis1DSource::GamepadAxis {
                                        gamepad_id: gid,
                                        ..
                                    }) = list.get_mut(idx)
                                {
                                    *gid = Self::cycle_gamepad_id(*gid);
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child(Self::gamepad_slot_label(gamepad_id)),
                    )
                    .child(
                        div()
                            .id(("inp-a1-gax-prev", idx))
                            .px(px(5.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x2b303b))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.axes_1d.get_mut(&prev_ax)
                                    && let Some(Axis1DSource::GamepadAxis { axis: a, .. }) =
                                        list.get_mut(idx)
                                {
                                    *a = Self::cycle_gamepad_axis(*a, -1);
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child("<"),
                    )
                    .child(
                        div()
                            .px(px(8.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x141820))
                            .text_xs()
                            .text_color(rgb(0xf8fafc))
                            .child(axis.label()),
                    )
                    .child(
                        div()
                            .id(("inp-a1-gax-next", idx))
                            .px(px(5.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x2b303b))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.axes_1d.get_mut(&next_ax)
                                    && let Some(Axis1DSource::GamepadAxis { axis: a, .. }) =
                                        list.get_mut(idx)
                                {
                                    *a = Self::cycle_gamepad_axis(*a, 1);
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child(">"),
                    )
                    .child(div().text_xs().text_color(rgb(0x94a3b8)).child("Scale:"))
                    .child(
                        div()
                            .id(("inp-a1-gax-scale", idx))
                            .px(px(8.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x141820))
                            .border_1()
                            .border_color(if editing_this {
                                rgb(0x3b82f6)
                            } else {
                                rgb(0x2e3545)
                            })
                            .text_xs()
                            .text_color(rgb(0xf8fafc))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                window.focus(&this.focus_handle, cx);
                                this.editing_float =
                                    Some((edit_target.clone(), format!("{scale:.2}")));
                                cx.notify();
                            }))
                            .child(scale_lbl),
                    );
            }
        }

        let is_capturing_src = self.capture
            == Some(CaptureTarget::Axis1DSource {
                axis: axis_name.to_string(),
                index: idx,
            });
        let cap_src_axis = axis_name.to_string();
        let listen_btn = div()
            .id(("inp-a1-listen", idx))
            .px(px(8.0))
            .py(px(2.0))
            .rounded(px(3.0))
            .cursor_pointer()
            .bg(if is_capturing_src {
                rgb(0xd97706)
            } else {
                rgb(0x334155)
            })
            .text_xs()
            .text_color(rgb(0xffffff))
            .on_click(cx.listener(move |this, _, window, cx| {
                window.focus(&this.focus_handle, cx);
                this.capture_mouse_accum = 0.0;
                this.capture = Some(CaptureTarget::Axis1DSource {
                    axis: cap_src_axis.clone(),
                    index: idx,
                });
                cx.notify();
            }))
            .child(if is_capturing_src {
                "Move/press input..."
            } else {
                "Listen"
            });

        div()
            .p(px(8.0))
            .rounded(px(5.0))
            .bg(rgb(0x1d212b))
            .border_1()
            .border_color(if is_capturing_src {
                rgb(0xf59e0b)
            } else {
                rgb(0x2a303c)
            })
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.0))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.0))
                    .child(inner)
                    .child(listen_btn),
            )
            .child(
                div()
                    .id(("inp-a1-rm", idx))
                    .px(px(6.0))
                    .py(px(2.0))
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .bg(rgb(0x4c1d24))
                    .text_xs()
                    .text_color(rgb(0xfecaca))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if let Some(list) = this.document.axes_1d.get_mut(&rm_axis)
                            && idx < list.len()
                        {
                            list.remove(idx);
                            this.sync_live_action_map();
                            cx.notify();
                        }
                    }))
                    .child("x"),
            )
            .into_any_element()
    }

    #[inline(never)]
    fn render_axis1d_detail(
        &self,
        axis_name: String,
        live_val: f32,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let mut col = div().flex().flex_col().gap(px(8.0)).child(
            div()
                .p(px(8.0))
                .rounded(px(4.0))
                .bg(rgb(0x161920))
                .border_1()
                .border_color(rgb(0x2a303c))
                .flex()
                .items_center()
                .justify_between()
                .child(div().text_xs().text_color(rgb(0x94a3b8)).child("Live 1D Output"))
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(if live_val.abs() > 1e-4 {
                            rgb(0x2dd4bf)
                        } else {
                            rgb(0x64748b)
                        })
                        .child(format!("{live_val:+.3}")),
                ),
        );

        let sources = self
            .document
            .axes_1d
            .get(&axis_name)
            .cloned()
            .unwrap_or_default();
        for (idx, src) in sources.into_iter().enumerate() {
            col = col.child(self.render_axis1d_source_row(&axis_name, idx, src, cx));
        }

        let a_kp = axis_name.clone();
        let a_wy = axis_name.clone();
        let a_wx = axis_name.clone();
        let a_tr = axis_name.clone();
        let a_ga = axis_name;
        col = col.child(
            div()
                .flex()
                .items_center()
                .flex_wrap()
                .gap(px(6.0))
                .child(
                    div()
                        .id("inp-a1-add-kp")
                        .px(px(8.0))
                        .py(px(4.0))
                        .rounded(px(4.0))
                        .cursor_pointer()
                        .bg(rgb(0x0d9488))
                        .text_xs()
                        .text_color(rgb(0xffffff))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.document
                                .axes_1d
                                .entry(a_kp.clone())
                                .or_default()
                                .push(Axis1DSource::KeyPair {
                                    positive: KeyCode::KeyE,
                                    negative: KeyCode::KeyQ,
                                });
                            this.sync_live_action_map();
                            cx.notify();
                        }))
                        .child("+ Key Pair"),
                )
                .child(
                    div()
                        .id("inp-a1-add-wy")
                        .px(px(8.0))
                        .py(px(4.0))
                        .rounded(px(4.0))
                        .cursor_pointer()
                        .bg(rgb(0x2b303b))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.document
                                .axes_1d
                                .entry(a_wy.clone())
                                .or_default()
                                .push(Axis1DSource::MouseWheelY { sensitivity: 1.0 });
                            this.sync_live_action_map();
                            cx.notify();
                        }))
                        .child("+ Mouse Wheel Y"),
                )
                .child(
                    div()
                        .id("inp-a1-add-wx")
                        .px(px(8.0))
                        .py(px(4.0))
                        .rounded(px(4.0))
                        .cursor_pointer()
                        .bg(rgb(0x2b303b))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.document
                                .axes_1d
                                .entry(a_wx.clone())
                                .or_default()
                                .push(Axis1DSource::MouseWheelX { sensitivity: 1.0 });
                            this.sync_live_action_map();
                            cx.notify();
                        }))
                        .child("+ Mouse Wheel X"),
                )
                .child(
                    div()
                        .id("inp-a1-add-trig")
                        .px(px(8.0))
                        .py(px(4.0))
                        .rounded(px(4.0))
                        .cursor_pointer()
                        .bg(rgb(0x2b303b))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.document
                                .axes_1d
                                .entry(a_tr.clone())
                                .or_default()
                                .push(Axis1DSource::GamepadTrigger {
                                    gamepad_id: None,
                                    right: true,
                                    scale: 1.0,
                                });
                            this.sync_live_action_map();
                            cx.notify();
                        }))
                        .child("+ Gamepad Trigger"),
                )
                .child(
                    div()
                        .id("inp-a1-add-gax")
                        .px(px(8.0))
                        .py(px(4.0))
                        .rounded(px(4.0))
                        .cursor_pointer()
                        .bg(rgb(0x2b303b))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.document
                                .axes_1d
                                .entry(a_ga.clone())
                                .or_default()
                                .push(Axis1DSource::GamepadAxis {
                                    gamepad_id: None,
                                    axis: GamepadAxis::LeftStickX,
                                    scale: 1.0,
                                });
                            this.sync_live_action_map();
                            cx.notify();
                        }))
                        .child("+ Gamepad Axis"),
                ),
        );

        col.into_any_element()
    }

    #[inline(never)]
    fn render_axis2d_source_row(
        &self,
        axis_name: &str,
        idx: usize,
        src: Axis2DSource,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let rm_axis = axis_name.to_string();
        let mut inner = div().flex().items_center().gap(px(8.0)).flex_wrap();
        match src {
            Axis2DSource::WasdKeys {
                up,
                down,
                left,
                right,
            } => {
                let wasd_ax = axis_name.to_string();
                let arrow_ax = axis_name.to_string();
                inner = inner.child(
                    div()
                        .px(px(6.0))
                        .py(px(2.0))
                        .rounded(px(3.0))
                        .bg(rgb(0x7c3aed))
                        .text_xs()
                        .text_color(rgb(0xffffff))
                        .child("4-Way Keys"),
                );
                for (di, (dir_label, dir, k)) in [
                    ("U", Axis2DDir::Up, up),
                    ("D", Axis2DDir::Down, down),
                    ("L", Axis2DDir::Left, left),
                    ("R", Axis2DDir::Right, right),
                ]
                .into_iter()
                .enumerate()
                {
                    let cap_ax = axis_name.to_string();
                    let is_cap = self.capture
                        == Some(CaptureTarget::Axis2DKey {
                            axis: axis_name.to_string(),
                            index: idx,
                            dir,
                        });
                    inner = inner
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(0x94a3b8))
                                .child(format!("{dir_label}:")),
                        )
                        .child(
                            div()
                                .id(("inp-a2-dir", idx * 8 + di))
                                .px(px(7.0))
                                .py(px(2.0))
                                .rounded(px(3.0))
                                .cursor_pointer()
                                .bg(if is_cap { rgb(0xd97706) } else { rgb(0x2b303b) })
                                .text_xs()
                                .text_color(rgb(0xffffff))
                                .on_click(cx.listener(move |this, _, window, cx| {
                                    window.focus(&this.focus_handle, cx);
                                    this.capture = Some(CaptureTarget::Axis2DKey {
                                        axis: cap_ax.clone(),
                                        index: idx,
                                        dir,
                                    });
                                    cx.notify();
                                }))
                                .child(if is_cap { "...".to_string() } else { k.label() }),
                        );
                }
                inner = inner
                    .child(
                        div()
                            .id(("inp-a2-wasd", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x334155))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.axes_2d.get_mut(&wasd_ax)
                                    && let Some(slot) = list.get_mut(idx)
                                {
                                    *slot = Axis2DSource::WasdKeys {
                                        up: KeyCode::KeyW,
                                        down: KeyCode::KeyS,
                                        left: KeyCode::KeyA,
                                        right: KeyCode::KeyD,
                                    };
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child("WASD"),
                    )
                    .child(
                        div()
                            .id(("inp-a2-arrows", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x334155))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.axes_2d.get_mut(&arrow_ax)
                                    && let Some(slot) = list.get_mut(idx)
                                {
                                    *slot = Axis2DSource::WasdKeys {
                                        up: KeyCode::ArrowUp,
                                        down: KeyCode::ArrowDown,
                                        left: KeyCode::ArrowLeft,
                                        right: KeyCode::ArrowRight,
                                    };
                                    this.sync_live_action_map();
                                    cx.notify();
                                }
                            }))
                            .child("Arrows"),
                    );
            }
            Axis2DSource::RawMouseDelta { sensitivity } => {
                let target = FloatTarget::Axis2DMouseSensitivity {
                    axis: axis_name.to_string(),
                    index: idx,
                };
                let editing_this = self.editing_float.as_ref().is_some_and(|(t, _)| t == &target);
                let label = if editing_this {
                    format!(
                        "{}|",
                        self.editing_float
                            .as_ref()
                            .map(|(_, s)| s.as_str())
                            .unwrap_or("")
                    )
                } else {
                    format!("{sensitivity:.3}")
                };
                let edit_target = target;
                inner = inner
                    .child(
                        div()
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x0284c7))
                            .text_xs()
                            .text_color(rgb(0xffffff))
                            .child("RawMouseDelta"),
                    )
                    .child(div().text_xs().text_color(rgb(0x94a3b8)).child("Sensitivity:"))
                    .child(
                        div()
                            .id(("inp-a2-msens", idx))
                            .px(px(8.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x141820))
                            .border_1()
                            .border_color(if editing_this {
                                rgb(0x3b82f6)
                            } else {
                                rgb(0x2e3545)
                            })
                            .text_xs()
                            .text_color(rgb(0xf8fafc))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                window.focus(&this.focus_handle, cx);
                                this.editing_float =
                                    Some((edit_target.clone(), format!("{sensitivity:.3}")));
                                cx.notify();
                            }))
                            .child(label),
                    );
            }
            Axis2DSource::GamepadLeftStick { gamepad_id }
            | Axis2DSource::GamepadRightStick { gamepad_id } => {
                let is_left = matches!(src, Axis2DSource::GamepadLeftStick { .. });
                let slot_ax = axis_name.to_string();
                inner = inner
                    .child(
                        div()
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x6366f1))
                            .text_xs()
                            .text_color(rgb(0xffffff))
                            .child(if is_left {
                                "Gamepad Left Stick"
                            } else {
                                "Gamepad Right Stick"
                            }),
                    )
                    .child(
                        div()
                            .id(("inp-a2-stick-slot", idx))
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .bg(rgb(0x334155))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(list) = this.document.axes_2d.get_mut(&slot_ax)
                                    && let Some(slot) = list.get_mut(idx)
                                {
                                    match slot {
                                        Axis2DSource::GamepadLeftStick { gamepad_id: gid }
                                        | Axis2DSource::GamepadRightStick { gamepad_id: gid } => {
                                            *gid = Self::cycle_gamepad_id(*gid);
                                            this.sync_live_action_map();
                                            cx.notify();
                                        }
                                        _ => {}
                                    }
                                }
                            }))
                            .child(Self::gamepad_slot_label(gamepad_id)),
                    );
            }
        }

        let is_capturing_src = self.capture
            == Some(CaptureTarget::Axis2DSource {
                axis: axis_name.to_string(),
                index: idx,
            });
        let cap_src_axis = axis_name.to_string();
        let listen_btn = div()
            .id(("inp-a2-listen", idx))
            .px(px(8.0))
            .py(px(2.0))
            .rounded(px(3.0))
            .cursor_pointer()
            .bg(if is_capturing_src {
                rgb(0xd97706)
            } else {
                rgb(0x334155)
            })
            .text_xs()
            .text_color(rgb(0xffffff))
            .on_click(cx.listener(move |this, _, window, cx| {
                window.focus(&this.focus_handle, cx);
                this.capture_mouse_accum = 0.0;
                this.capture = Some(CaptureTarget::Axis2DSource {
                    axis: cap_src_axis.clone(),
                    index: idx,
                });
                cx.notify();
            }))
            .child(if is_capturing_src {
                "Move stick/mouse/key..."
            } else {
                "Listen"
            });

        div()
            .p(px(8.0))
            .rounded(px(5.0))
            .bg(rgb(0x1d212b))
            .border_1()
            .border_color(if is_capturing_src {
                rgb(0xf59e0b)
            } else {
                rgb(0x2a303c)
            })
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.0))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.0))
                    .child(inner)
                    .child(listen_btn),
            )
            .child(
                div()
                    .id(("inp-a2-rm", idx))
                    .px(px(6.0))
                    .py(px(2.0))
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .bg(rgb(0x4c1d24))
                    .text_xs()
                    .text_color(rgb(0xfecaca))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if let Some(list) = this.document.axes_2d.get_mut(&rm_axis)
                            && idx < list.len()
                        {
                            list.remove(idx);
                            this.sync_live_action_map();
                            cx.notify();
                        }
                    }))
                    .child("x"),
            )
            .into_any_element()
    }

    #[inline(never)]
    fn render_axis2d_detail(
        &self,
        axis_name: String,
        [lx, ly]: [f32; 2],
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let active = lx.abs() > 1e-4 || ly.abs() > 1e-4;
        let mut col = div().flex().flex_col().gap(px(8.0)).child(
            div()
                .p(px(8.0))
                .rounded(px(4.0))
                .bg(rgb(0x161920))
                .border_1()
                .border_color(rgb(0x2a303c))
                .flex()
                .items_center()
                .justify_between()
                .child(div().text_xs().text_color(rgb(0x94a3b8)).child("Live 2D Vector"))
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(if active { rgb(0xc084fc) } else { rgb(0x64748b) })
                        .child(format!("X: {lx:+.2}   Y: {ly:+.2}")),
                ),
        );

        let sources = self
            .document
            .axes_2d
            .get(&axis_name)
            .cloned()
            .unwrap_or_default();
        for (idx, src) in sources.into_iter().enumerate() {
            col = col.child(self.render_axis2d_source_row(&axis_name, idx, src, cx));
        }

        let a_wasd = axis_name.clone();
        let a_mouse = axis_name.clone();
        let a_ls = axis_name.clone();
        let a_rs = axis_name;
        col = col.child(
            div()
                .flex()
                .items_center()
                .flex_wrap()
                .gap(px(6.0))
                .child(
                    div()
                        .id("inp-a2-add-wasd")
                        .px(px(8.0))
                        .py(px(4.0))
                        .rounded(px(4.0))
                        .cursor_pointer()
                        .bg(rgb(0x7c3aed))
                        .text_xs()
                        .text_color(rgb(0xffffff))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.document
                                .axes_2d
                                .entry(a_wasd.clone())
                                .or_default()
                                .push(Axis2DSource::WasdKeys {
                                    up: KeyCode::KeyW,
                                    down: KeyCode::KeyS,
                                    left: KeyCode::KeyA,
                                    right: KeyCode::KeyD,
                                });
                            this.sync_live_action_map();
                            cx.notify();
                        }))
                        .child("+ 4-Way Keys"),
                )
                .child(
                    div()
                        .id("inp-a2-add-mouse")
                        .px(px(8.0))
                        .py(px(4.0))
                        .rounded(px(4.0))
                        .cursor_pointer()
                        .bg(rgb(0x2b303b))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.document
                                .axes_2d
                                .entry(a_mouse.clone())
                                .or_default()
                                .push(Axis2DSource::RawMouseDelta { sensitivity: 0.15 });
                            this.sync_live_action_map();
                            cx.notify();
                        }))
                        .child("+ Mouse Delta"),
                )
                .child(
                    div()
                        .id("inp-a2-add-ls")
                        .px(px(8.0))
                        .py(px(4.0))
                        .rounded(px(4.0))
                        .cursor_pointer()
                        .bg(rgb(0x2b303b))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.document
                                .axes_2d
                                .entry(a_ls.clone())
                                .or_default()
                                .push(Axis2DSource::GamepadLeftStick { gamepad_id: None });
                            this.sync_live_action_map();
                            cx.notify();
                        }))
                        .child("+ Left Stick"),
                )
                .child(
                    div()
                        .id("inp-a2-add-rs")
                        .px(px(8.0))
                        .py(px(4.0))
                        .rounded(px(4.0))
                        .cursor_pointer()
                        .bg(rgb(0x2b303b))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.document
                                .axes_2d
                                .entry(a_rs.clone())
                                .or_default()
                                .push(Axis2DSource::GamepadRightStick { gamepad_id: None });
                            this.sync_live_action_map();
                            cx.notify();
                        }))
                        .child("+ Right Stick"),
                ),
        );

        col.into_any_element()
    }

    #[inline(never)]
    fn render_detail_pane(&self, live_map: &ActionMap, cx: &mut Context<Self>) -> AnyElement {
        let mut detail = div()
            .id("inp-detail-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .track_scroll(&self.detail_scroll)
            .p(px(12.0))
            .flex()
            .flex_col()
            .gap(px(10.0));

        match self.selected.clone() {
            None => {
                detail = detail.child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x64748b))
                        .child("Select an Action, 1D Axis, or 2D Axis on the left, or click + Action / + 1D Axis / + 2D Axis to create one."),
                );
            }
            Some(sel_entry) => {
                detail = detail.child(self.render_detail_header(&sel_entry, cx));
                let body = match sel_entry {
                    SelectedEntry::Action(name) => self.render_action_detail(name, cx),
                    SelectedEntry::Axis1D(name) => {
                        let v = live_map.axis_1d(&name, &self.live_input);
                        self.render_axis1d_detail(name, v, cx)
                    }
                    SelectedEntry::Axis2D(name) => {
                        let v = live_map.axis_2d(&name, &self.live_input);
                        self.render_axis2d_detail(name, v, cx)
                    }
                };
                detail = detail.child(body);
            }
        }

        detail.into_any_element()
    }

    #[inline(never)]
    fn render_footer(&self) -> AnyElement {
        div()
            .px(px(10.0))
            .py(px(4.0))
            .bg(rgb(0x161920))
            .border_t_1()
            .border_color(rgb(0x2a303c))
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(0x64748b))
                    .child("Engine defaults: \"quit\" (Esc), \"console_toggle\" (`) remain active unless overridden here."),
            )
            .when_some(self.status_message.clone(), |el, (is_err, msg)| {
                el.child(
                    div()
                        .text_xs()
                        .text_color(if is_err { rgb(0xf87171) } else { rgb(0x4ade80) })
                        .child(msg),
                )
            })
            .into_any_element()
    }
}

impl Render for ActionMapEditorPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let dirty = self.is_dirty();
        let live_map = self.document.to_action_map();

        let top_bar = self.render_top_bar(dirty, cx);
        let sub_bar = self.render_sub_bar(&live_map, cx);
        let left_list = self.render_left_list(&live_map, cx);
        let detail = self.render_detail_pane(&live_map, cx);
        let footer = self.render_footer();

        div()
            .size_full()
            .bg(rgb(0x14171d))
            .flex()
            .flex_col()
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::on_key_down))
            .on_key_up(cx.listener(Self::on_key_up))
            .on_modifiers_changed(cx.listener(Self::on_modifiers_changed))
            .on_mouse_down(GpuiMouseButton::Left, cx.listener(Self::on_mouse_down))
            .on_mouse_down(GpuiMouseButton::Right, cx.listener(Self::on_mouse_down))
            .on_mouse_down(GpuiMouseButton::Middle, cx.listener(Self::on_mouse_down))
            .on_mouse_down(
                GpuiMouseButton::Navigate(NavigationDirection::Back),
                cx.listener(Self::on_mouse_down),
            )
            .on_mouse_down(
                GpuiMouseButton::Navigate(NavigationDirection::Forward),
                cx.listener(Self::on_mouse_down),
            )
            .on_mouse_up(GpuiMouseButton::Left, cx.listener(Self::on_mouse_up))
            .on_mouse_up(GpuiMouseButton::Right, cx.listener(Self::on_mouse_up))
            .on_mouse_up(GpuiMouseButton::Middle, cx.listener(Self::on_mouse_up))
            .on_mouse_up(
                GpuiMouseButton::Navigate(NavigationDirection::Back),
                cx.listener(Self::on_mouse_up),
            )
            .on_mouse_up(
                GpuiMouseButton::Navigate(NavigationDirection::Forward),
                cx.listener(Self::on_mouse_up),
            )
            .on_mouse_move(cx.listener(Self::on_mouse_move))
            .on_scroll_wheel(cx.listener(Self::on_scroll_wheel))
            .child(top_bar)
            .child(sub_bar)
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .child(
                        div()
                            .w(px(230.0))
                            .h_full()
                            .border_r_1()
                            .border_color(rgb(0x2a303c))
                            .flex()
                            .flex_col()
                            .child(left_list),
                    )
                    .child(detail),
            )
            .child(footer)
    }
}
