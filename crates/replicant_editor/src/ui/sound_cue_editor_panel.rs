//! Dedicated GPUI center-view editor for Replicant [`SoundCueFile`] (`*.rcue.ron`) assets.
//!
//! Supports creating, inspecting, and editing variation clips, selection mode, volume/pitch
//! ranges, audio bus routing, retrigger cooldown, and per-cue max polyphony, with live
//! `EditorPreview` auditioning and hot-reload on save.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use gpui::prelude::FluentBuilder;
use gpui::{
    ClipboardItem, ClipboardKind, Context, CursorStyle, EventEmitter, FocusHandle, FontWeight,
    InteractiveElement, IntoElement, KeyDownEvent, MouseButton, MouseDownEvent, ParentElement,
    Render, ScrollHandle, StatefulInteractiveElement, Styled, Window, div, px, rgb, svg,
};
use replicant::audio_core::AudioBusId;
use replicant::{CueSelectionMode, SoundCueFile};

use crate::host::EngineHost;
use crate::ui::assets::{ICON_PLAY, ICON_STOP};
use crate::ui::inline_text_input::{InlineInputAction, InlineTextInput};
use crate::ui::{EditorChanged, SoundCueAssetsSaved};

const SELECTION_MODE_OPTIONS: [(CueSelectionMode, &str, &str); 4] = [
    (
        CueSelectionMode::RandomNoRepeat,
        "Random No Repeat",
        "Randomly picks a clip while avoiding repeating the last played clip.",
    ),
    (
        CueSelectionMode::Random,
        "Random",
        "Uniformly picks any variation clip on every trigger.",
    ),
    (
        CueSelectionMode::RoundRobin,
        "Round Robin",
        "Cycles through clips in order, wrapping around to the start.",
    ),
    (
        CueSelectionMode::Sequential,
        "Sequential",
        "Advances sequentially through the clip list on each trigger.",
    ),
];

const AUDIO_BUS_OPTIONS: [(AudioBusId, &str); 6] = [
    (AudioBusId::MASTER, "Master"),
    (AudioBusId::MUSIC, "Music"),
    (AudioBusId::SFX, "SFX"),
    (AudioBusId::AMBIENCE, "Ambience"),
    (AudioBusId::VOICE, "Voice"),
    (AudioBusId::UI, "UI"),
];

const VOL_MIN_LIMIT: f32 = 0.0;
const VOL_MAX_LIMIT: f32 = 4.0;
const PITCH_MIN_LIMIT: f32 = 0.05;
const PITCH_MAX_LIMIT: f32 = 8.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumericField {
    VolumeMin,
    VolumeMax,
    PitchMin,
    PitchMax,
    CooldownSecs,
    MaxPolyphony,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTextInput {
    AddClip,
    Numeric(NumericField),
}

fn default_sound_cue_file() -> SoundCueFile {
    SoundCueFile {
        clips: Vec::new(),
        selection: CueSelectionMode::RandomNoRepeat,
        volume_range: (1.0, 1.0),
        pitch_range: (1.0, 1.0),
        bus: AudioBusId::SFX,
        cooldown_secs: 0.0,
        max_polyphony: 0,
    }
}

/// Serializes a [`SoundCueFile`] to pretty-printed RON matching the runtime loader format.
fn sound_cue_to_ron(cue: &SoundCueFile) -> Result<String, String> {
    ron::ser::to_string_pretty(cue, ron::ser::PrettyConfig::default())
        .map_err(|e| format!("Failed to serialize SoundCue RON: {e}"))
}

/// Parses a `.rcue.ron` string into a [`SoundCueFile`].
fn sound_cue_from_ron(raw: &str) -> Result<SoundCueFile, String> {
    ron::from_str(raw).map_err(|e| format!("Failed to parse SoundCue RON: {e}"))
}

/// Clamps volume/pitch ranges and cooldown to match `SoundCueAssetLoader::decode`.
fn sanitize_sound_cue(cue: &mut SoundCueFile) {
    let vol_lo = cue.volume_range.0.clamp(VOL_MIN_LIMIT, VOL_MAX_LIMIT);
    let vol_hi = cue.volume_range.1.clamp(vol_lo, VOL_MAX_LIMIT);
    cue.volume_range = (vol_lo, vol_hi);

    let pitch_lo = cue.pitch_range.0.clamp(PITCH_MIN_LIMIT, PITCH_MAX_LIMIT);
    let pitch_hi = cue.pitch_range.1.clamp(pitch_lo, PITCH_MAX_LIMIT);
    cue.pitch_range = (pitch_lo, pitch_hi);

    if !cue.cooldown_secs.is_finite() || cue.cooldown_secs < 0.0 {
        cue.cooldown_secs = 0.0;
    }
}

/// Normalizes a user-entered clip path (forward slashes, trimmed).
fn normalize_clip_path(raw: &str) -> String {
    raw.trim().replace('\\', "/")
}

/// Resolves a clip entry the same way [`replicant::assets::LoadContext::resolve_relative`] does:
/// `assets://...` URIs are kept as-is; relative paths resolve against `cue_dir`.
fn resolve_clip_vfs_path(
    assets_root: Option<&Path>,
    cue_dir: Option<&Path>,
    clip: &str,
) -> String {
    let normalized = normalize_clip_path(clip);
    if normalized.contains("://") {
        return normalized;
    }
    let (Some(root), Some(dir)) = (assets_root, cue_dir) else {
        return normalized;
    };
    let joined = dir.join(&normalized);
    if let Ok(rel) = joined.strip_prefix(root) {
        return rel.to_string_lossy().replace('\\', "/");
    }
    normalized
}

/// Checks whether a clip path resolves to an existing file on disk matching
/// `LoadContext::resolve_relative` semantics.
fn clip_exists_on_disk(assets_root: Option<&Path>, cue_dir: Option<&Path>, clip: &str) -> bool {
    let Some(root) = assets_root else {
        return true;
    };
    let trimmed = clip.trim();
    if trimmed.is_empty() {
        return false;
    }
    if let Some(rel) = trimmed.strip_prefix("assets://") {
        return root.join(rel).is_file();
    }
    if let Some(dir) = cue_dir {
        return dir.join(trimmed).is_file();
    }
    root.join(trimmed).is_file()
}

fn format_float(v: f32) -> String {
    let s = format!("{v:.3}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

fn selection_mode_description(mode: CueSelectionMode) -> &'static str {
    SELECTION_MODE_OPTIONS
        .iter()
        .find(|(m, _, _)| *m == mode)
        .map_or("", |(_, _, desc)| *desc)
}

/// Dedicated GPUI view for creating, inspecting, and editing `.rcue.ron` Sound Cue assets.
pub struct SoundCueEditorPanel {
    host: Rc<RefCell<EngineHost>>,
    focus_handle: FocusHandle,
    text_focus_handle: FocusHandle,
    file_path: Option<PathBuf>,
    document: SoundCueFile,
    saved_snapshot: SoundCueFile,
    available_clips: Vec<String>,
    add_clip_input: InlineTextInput,
    active_input: Option<ActiveTextInput>,
    numeric_input: InlineTextInput,
    previewing_target: Option<String>,
    status_message: Option<(bool, String)>,
    clips_scroll: ScrollHandle,
    picker_scroll: ScrollHandle,
    props_scroll: ScrollHandle,
}

impl EventEmitter<EditorChanged> for SoundCueEditorPanel {}
impl EventEmitter<SoundCueAssetsSaved> for SoundCueEditorPanel {}

impl SoundCueEditorPanel {
    pub fn new(host: Rc<RefCell<EngineHost>>, cx: &mut Context<Self>) -> Self {
        let mut panel = Self {
            host,
            focus_handle: cx.focus_handle(),
            text_focus_handle: cx.focus_handle(),
            file_path: None,
            document: default_sound_cue_file(),
            saved_snapshot: default_sound_cue_file(),
            available_clips: Vec::new(),
            add_clip_input: InlineTextInput::for_filename(String::new()),
            active_input: None,
            numeric_input: InlineTextInput::for_filename(String::new()),
            previewing_target: None,
            status_message: None,
            clips_scroll: ScrollHandle::new(),
            picker_scroll: ScrollHandle::new(),
            props_scroll: ScrollHandle::new(),
        };
        panel.refresh_available_clips();
        panel
    }

    #[must_use]
    pub fn focus_handle(&self) -> FocusHandle {
        self.focus_handle.clone()
    }

    #[must_use]
    pub fn is_text_input_focused(&self, window: &Window) -> bool {
        self.active_input.is_some() && self.text_focus_handle.is_focused(window)
    }

    #[must_use]
    pub fn file_path(&self) -> Option<&Path> {
        self.file_path.as_deref()
    }

    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.document != self.saved_snapshot
    }

    /// Opens a `.rcue.ron` or `.rcue` file from disk into the editor.
    pub fn open_file(&mut self, path: &Path, cx: &mut Context<Self>) -> Result<(), String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
        let mut doc = sound_cue_from_ron(&raw)?;
        sanitize_sound_cue(&mut doc);
        self.file_path = Some(path.to_path_buf());
        self.document = doc.clone();
        self.saved_snapshot = doc;
        self.active_input = None;
        self.status_message = None;
        self.refresh_available_clips();
        cx.notify();
        Ok(())
    }

    /// Resets editor state when switching or closing projects.
    pub fn reset_for_project(&mut self, cx: &mut Context<Self>) {
        self.file_path = None;
        self.document = default_sound_cue_file();
        self.saved_snapshot = default_sound_cue_file();
        self.available_clips.clear();
        self.add_clip_input = InlineTextInput::for_filename(String::new());
        self.active_input = None;
        self.status_message = None;
        if self.previewing_target.take().is_some() {
            self.host.borrow_mut().audio_preview_stop();
        }
        cx.notify();
    }

    /// Refreshes the list of audio clip assets discovered under `assets_root`.
    pub fn refresh_available_clips(&mut self) {
        self.available_clips = self.host.borrow().list_audio_clip_assets();
    }

    fn create_new_cue(&mut self, cx: &mut Context<Self>) {
        let rel_dir = {
            let h = self.host.borrow();
            self.file_path
                .as_deref()
                .and_then(Path::parent)
                .and_then(|parent| h.assets_root().and_then(|r| parent.strip_prefix(r).ok()))
                .map(Path::to_path_buf)
                .unwrap_or_default()
        };
        let create_res = self.host.borrow().create_sound_cue_file(&rel_dir, "new_cue");
        match create_res {
            Ok(path) => {
                if let Err(err) = self.open_file(&path, cx) {
                    self.status_message = Some((true, err));
                } else {
                    self.status_message = Some((
                        false,
                        format!(
                            "Created '{}'",
                            path.file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_default()
                        ),
                    ));
                    cx.emit(SoundCueAssetsSaved(vec![path]));
                    cx.emit(EditorChanged);
                }
            }
            Err(err) => {
                self.status_message = Some((true, err));
            }
        }
        cx.notify();
    }

    fn save_file(&mut self, cx: &mut Context<Self>) -> Result<PathBuf, String> {
        let path = match self.file_path.clone() {
            Some(p) => p,
            None => {
                let p = self
                    .host
                    .borrow()
                    .create_sound_cue_file(Path::new(""), "new_cue")?;
                self.file_path = Some(p.clone());
                p
            }
        };
        sanitize_sound_cue(&mut self.document);
        let text = sound_cue_to_ron(&self.document)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create '{}': {e}", parent.display()))?;
        }
        std::fs::write(&path, text)
            .map_err(|e| format!("Failed to write '{}': {e}", path.display()))?;
        self.saved_snapshot = self.document.clone();
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        self.status_message = Some((false, format!("Saved '{name}'")));
        cx.emit(SoundCueAssetsSaved(vec![path.clone()]));
        cx.emit(EditorChanged);
        cx.notify();
        Ok(path)
    }

    fn reload_file(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.file_path.clone() else {
            return;
        };
        match self.open_file(&path, cx) {
            Ok(()) => {
                self.status_message = Some((false, "Reloaded from disk".to_string()));
            }
            Err(err) => {
                self.status_message = Some((true, err));
            }
        }
        cx.notify();
    }

    fn toggle_preview_path(&mut self, vfs_path: &str, cx: &mut Context<Self>) {
        if self.previewing_target.as_deref() == Some(vfs_path) {
            self.host.borrow_mut().audio_preview_stop();
            self.previewing_target = None;
            cx.notify();
            return;
        }
        match self.host.borrow_mut().audio_preview_play(vfs_path) {
            Ok(()) => {
                self.previewing_target = Some(vfs_path.to_string());
                self.status_message = Some((false, format!("Previewing '{vfs_path}'")));
            }
            Err(err) => {
                self.previewing_target = None;
                self.status_message = Some((true, format!("Preview failed: {err}")));
            }
        }
        cx.notify();
    }

    fn toggle_preview_cue(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.file_path.clone() else {
            self.status_message = Some((true, "Save the cue file before previewing".to_string()));
            cx.notify();
            return;
        };
        let Some(vfs_rel) = self.host.borrow().asset_vfs_rel_path(&path) else {
            self.status_message = Some((
                true,
                "Cue file is outside the project assets directory".to_string(),
            ));
            cx.notify();
            return;
        };
        if self.previewing_target.as_deref() == Some(vfs_rel.as_str()) {
            self.host.borrow_mut().audio_preview_stop();
            self.previewing_target = None;
            cx.notify();
            return;
        }
        if self.is_dirty()
            && let Err(err) = self.save_file(cx)
        {
            self.status_message = Some((true, err));
            cx.notify();
            return;
        }
        self.toggle_preview_path(&vfs_rel, cx);
    }

    fn add_clip(&mut self, raw: &str, cx: &mut Context<Self>) {
        let normalized = normalize_clip_path(raw);
        if normalized.is_empty() {
            return;
        }
        self.document.clips.push(normalized);
        self.status_message = None;
        cx.emit(EditorChanged);
        cx.notify();
    }

    fn remove_clip(&mut self, idx: usize, cx: &mut Context<Self>) {
        if idx < self.document.clips.len() {
            self.document.clips.remove(idx);
            self.status_message = None;
            cx.emit(EditorChanged);
            cx.notify();
        }
    }

    fn move_clip(&mut self, idx: usize, delta: isize, cx: &mut Context<Self>) {
        let target = idx as isize + delta;
        if target < 0 || target as usize >= self.document.clips.len() {
            return;
        }
        self.document.clips.swap(idx, target as usize);
        self.status_message = None;
        cx.emit(EditorChanged);
        cx.notify();
    }

    fn step_numeric(&mut self, field: NumericField, delta: f32, cx: &mut Context<Self>) {
        match field {
            NumericField::VolumeMin => {
                self.document.volume_range.0 =
                    (self.document.volume_range.0 + delta).clamp(VOL_MIN_LIMIT, VOL_MAX_LIMIT);
                if self.document.volume_range.1 < self.document.volume_range.0 {
                    self.document.volume_range.1 = self.document.volume_range.0;
                }
            }
            NumericField::VolumeMax => {
                self.document.volume_range.1 = (self.document.volume_range.1 + delta)
                    .clamp(self.document.volume_range.0, VOL_MAX_LIMIT);
            }
            NumericField::PitchMin => {
                self.document.pitch_range.0 =
                    (self.document.pitch_range.0 + delta).clamp(PITCH_MIN_LIMIT, PITCH_MAX_LIMIT);
                if self.document.pitch_range.1 < self.document.pitch_range.0 {
                    self.document.pitch_range.1 = self.document.pitch_range.0;
                }
            }
            NumericField::PitchMax => {
                self.document.pitch_range.1 = (self.document.pitch_range.1 + delta)
                    .clamp(self.document.pitch_range.0, PITCH_MAX_LIMIT);
            }
            NumericField::CooldownSecs => {
                self.document.cooldown_secs = (self.document.cooldown_secs + delta).max(0.0);
            }
            NumericField::MaxPolyphony => {
                let next = self.document.max_polyphony as i64 + delta as i64;
                self.document.max_polyphony = next.max(0) as u32;
            }
        }
        sanitize_sound_cue(&mut self.document);
        cx.emit(EditorChanged);
        cx.notify();
    }

    fn numeric_field_string(&self, field: NumericField) -> String {
        match field {
            NumericField::VolumeMin => format_float(self.document.volume_range.0),
            NumericField::VolumeMax => format_float(self.document.volume_range.1),
            NumericField::PitchMin => format_float(self.document.pitch_range.0),
            NumericField::PitchMax => format_float(self.document.pitch_range.1),
            NumericField::CooldownSecs => format_float(self.document.cooldown_secs),
            NumericField::MaxPolyphony => self.document.max_polyphony.to_string(),
        }
    }

    fn begin_add_clip_input(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.active_input = Some(ActiveTextInput::AddClip);
        window.focus(&self.text_focus_handle, cx);
        cx.notify();
    }

    fn begin_numeric_input(
        &mut self,
        field: NumericField,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let initial = self.numeric_field_string(field);
        self.numeric_input = InlineTextInput::for_filename(initial);
        self.active_input = Some(ActiveTextInput::Numeric(field));
        window.focus(&self.text_focus_handle, cx);
        cx.notify();
    }

    fn commit_active_input(&mut self, cx: &mut Context<Self>) {
        let Some(active) = self.active_input.take() else {
            return;
        };
        match active {
            ActiveTextInput::AddClip => {
                let text = self.add_clip_input.text().to_owned();
                if !text.trim().is_empty() {
                    self.add_clip(&text, cx);
                    self.add_clip_input = InlineTextInput::for_filename(String::new());
                }
            }
            ActiveTextInput::Numeric(field) => {
                let raw = self.numeric_input.text().trim().to_owned();
                match field {
                    NumericField::MaxPolyphony => {
                        if let Ok(v) = raw.parse::<u32>() {
                            self.document.max_polyphony = v;
                            cx.emit(EditorChanged);
                        } else {
                            self.status_message = Some((true, format!("Invalid integer: '{raw}'")));
                        }
                    }
                    _ => {
                        if let Ok(v) = raw.parse::<f32>()
                            && v.is_finite()
                        {
                            match field {
                                NumericField::VolumeMin => self.document.volume_range.0 = v,
                                NumericField::VolumeMax => self.document.volume_range.1 = v,
                                NumericField::PitchMin => self.document.pitch_range.0 = v,
                                NumericField::PitchMax => self.document.pitch_range.1 = v,
                                NumericField::CooldownSecs => self.document.cooldown_secs = v,
                                NumericField::MaxPolyphony => {}
                            }
                            sanitize_sound_cue(&mut self.document);
                            cx.emit(EditorChanged);
                        } else {
                            self.status_message = Some((true, format!("Invalid number: '{raw}'")));
                        }
                    }
                }
            }
        }
        cx.notify();
    }

    fn cancel_active_input(&mut self, cx: &mut Context<Self>) {
        if self.active_input.take().is_some() {
            cx.notify();
        }
    }

    fn on_text_key_down(
        &mut self,
        event: &KeyDownEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(active) = self.active_input else {
            return;
        };
        cx.stop_propagation();
        let clip_in = if (event.keystroke.modifiers.control || event.keystroke.modifiers.platform)
            && event.keystroke.key.as_str() == "v"
        {
            cx.read_clipboard(ClipboardKind::Standard)
                .and_then(|i| i.text())
        } else {
            None
        };
        let (action, clip_out) = match active {
            ActiveTextInput::AddClip => self.add_clip_input.handle_key_down(event, clip_in),
            ActiveTextInput::Numeric(_) => self.numeric_input.handle_key_down(event, clip_in),
        };
        if let Some(txt) = clip_out {
            cx.write_clipboard(ClipboardKind::Standard, ClipboardItem::new_string(txt));
        }
        match action {
            InlineInputAction::Commit => self.commit_active_input(cx),
            InlineInputAction::Cancel => self.cancel_active_input(cx),
            InlineInputAction::Changed | InlineInputAction::None => cx.notify(),
        }
    }

    fn on_panel_key_down(
        &mut self,
        event: &KeyDownEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if (event.keystroke.modifiers.control || event.keystroke.modifiers.platform)
            && event.keystroke.key.eq_ignore_ascii_case("s")
        {
            cx.stop_propagation();
            if let Err(err) = self.save_file(cx) {
                self.status_message = Some((true, err));
                cx.notify();
            }
        }
    }

    fn render_numeric_row(
        &self,
        id_prefix: &'static str,
        label: &'static str,
        field: NumericField,
        step: f32,
        suffix: &'static str,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let is_editing = self.active_input == Some(ActiveTextInput::Numeric(field));
        let display_val = self.numeric_field_string(field);
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.0))
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(0x94a3b8))
                    .child(label),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .child(
                        div()
                            .id((id_prefix, 1usize))
                            .w(px(20.0))
                            .h(px(22.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .rounded(px(3.0))
                            .bg(rgb(0x2b303c))
                            .hover(|s| s.bg(rgb(0x3b4252)))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .cursor_pointer()
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.step_numeric(field, -step, cx);
                            }))
                            .child("-"),
                    )
                    .child(if is_editing {
                        div()
                            .id((id_prefix, 2usize))
                            .track_focus(&self.text_focus_handle)
                            .cursor(CursorStyle::IBeam)
                            .min_w(px(64.0))
                            .h(px(22.0))
                            .px(px(6.0))
                            .flex()
                            .items_center()
                            .rounded(px(3.0))
                            .bg(rgb(0x14171f))
                            .border_1()
                            .border_color(rgb(0x3b82f6))
                            .text_xs()
                            .text_color(rgb(0xffffff))
                            .on_key_down(cx.listener(Self::on_text_key_down))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, event: &MouseDownEvent, window, cx| {
                                    cx.stop_propagation();
                                    window.focus(&this.text_focus_handle, cx);
                                    this.numeric_input
                                        .set_cursor_from_mouse(event.position, event.modifiers.shift);
                                    cx.notify();
                                }),
                            )
                            .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                                this.commit_active_input(cx);
                            }))
                            .child(self.numeric_input.styled_text())
                            .into_any_element()
                    } else {
                        div()
                            .id((id_prefix, 2usize))
                            .min_w(px(64.0))
                            .h(px(22.0))
                            .px(px(6.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .rounded(px(3.0))
                            .bg(rgb(0x151820))
                            .border_1()
                            .border_color(rgb(0x2e3340))
                            .hover(|s| s.border_color(rgb(0x475569)))
                            .text_xs()
                            .text_color(rgb(0xe5e9f0))
                            .cursor(CursorStyle::IBeam)
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.begin_numeric_input(field, window, cx);
                            }))
                            .child(if suffix.is_empty() {
                                display_val
                            } else {
                                format!("{display_val} {suffix}")
                            })
                            .into_any_element()
                    })
                    .child(
                        div()
                            .id((id_prefix, 3usize))
                            .w(px(20.0))
                            .h(px(22.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .rounded(px(3.0))
                            .bg(rgb(0x2b303c))
                            .hover(|s| s.bg(rgb(0x3b4252)))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .cursor_pointer()
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.step_numeric(field, step, cx);
                            }))
                            .child("+"),
                    ),
            )
    }
}

impl Render for SoundCueEditorPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let preview_active = self.host.borrow().is_audio_preview_active();
        if !preview_active {
            self.previewing_target = None;
        }
        let assets_root = self.host.borrow().assets_root().map(Path::to_path_buf);
        let cue_dir = self
            .file_path
            .as_deref()
            .and_then(Path::parent)
            .map(Path::to_path_buf);
        let cue_vfs_rel = self
            .file_path
            .as_deref()
            .and_then(|p| self.host.borrow().asset_vfs_rel_path(p));
        let is_previewing_cue = preview_active
            && cue_vfs_rel.is_some()
            && self.previewing_target == cue_vfs_rel;

        let is_dirty = self.is_dirty();
        let file_label = self
            .file_path
            .as_deref()
            .and_then(Path::file_name)
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "No cue open".to_string());
        let title_text = if is_dirty {
            format!("{file_label} *")
        } else {
            file_label
        };

        let header = div()
            .w_full()
            .h(px(34.0))
            .px(px(10.0))
            .bg(rgb(0x1f232c))
            .border_b_1()
            .border_color(rgb(0x2e3340))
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
                            .px(px(5.0))
                            .py(px(1.0))
                            .rounded(px(3.0))
                            .bg(rgb(0xc026d3))
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xffffff))
                            .child("CUE"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(rgb(0xe5e9f0))
                            .child(title_text),
                    )
                    .when_some(cue_vfs_rel.clone(), |row, rel| {
                        row.child(
                            div()
                                .text_xs()
                                .text_color(rgb(0x64748b))
                                .child(rel),
                        )
                    }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .id("cue-new-btn")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(3.0))
                            .bg(rgb(0x2b303c))
                            .hover(|s| s.bg(rgb(0x3b4252)))
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.create_new_cue(cx);
                            }))
                            .child("+ New Cue"),
                    )
                    .child(
                        div()
                            .id("cue-preview-btn")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(3.0))
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .bg(if is_previewing_cue {
                                rgb(0xb45309)
                            } else {
                                rgb(0x9a3412)
                            })
                            .hover(|s| {
                                s.bg(if is_previewing_cue {
                                    rgb(0xd97706)
                                } else {
                                    rgb(0xc2410c)
                                })
                            })
                            .text_xs()
                            .text_color(rgb(0xffedd5))
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.toggle_preview_cue(cx);
                            }))
                            .child(
                                svg()
                                    .path(if is_previewing_cue {
                                        ICON_STOP
                                    } else {
                                        ICON_PLAY
                                    })
                                    .size(px(11.0))
                                    .text_color(rgb(0xffedd5)),
                            )
                            .child(if is_previewing_cue {
                                "Stop"
                            } else if is_dirty {
                                "Save & Play"
                            } else {
                                "Preview"
                            }),
                    )
                    .when(self.file_path.is_some(), |row| {
                        row.child(
                            div()
                                .id("cue-reload-btn")
                                .px(px(8.0))
                                .py(px(3.0))
                                .rounded(px(3.0))
                                .bg(rgb(0x2b303c))
                                .hover(|s| s.bg(rgb(0x3b4252)))
                                .text_xs()
                                .text_color(rgb(0xe2e8f0))
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.reload_file(cx);
                                }))
                                .child("Reload"),
                        )
                    })
                    .child(
                        div()
                            .id("cue-save-btn")
                            .px(px(10.0))
                            .py(px(3.0))
                            .rounded(px(3.0))
                            .bg(if is_dirty {
                                rgb(0x2563eb)
                            } else {
                                rgb(0x2b303c)
                            })
                            .hover(|s| s.bg(rgb(0x3b82f6)))
                            .text_xs()
                            .text_color(rgb(0xffffff))
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                if let Err(err) = this.save_file(cx) {
                                    this.status_message = Some((true, err));
                                    cx.notify();
                                }
                            }))
                            .child("Save"),
                    ),
            );

        let status_banner = self.status_message.as_ref().map(|(is_err, msg)| {
            div()
                .w_full()
                .px(px(10.0))
                .py(px(4.0))
                .bg(if *is_err {
                    rgb(0x451a1d)
                } else {
                    rgb(0x162e26)
                })
                .border_b_1()
                .border_color(if *is_err {
                    rgb(0x7f1d1d)
                } else {
                    rgb(0x14532d)
                })
                .text_xs()
                .text_color(if *is_err {
                    rgb(0xfca5a5)
                } else {
                    rgb(0x86efac)
                })
                .child(msg.clone())
        });

        let editing_add_clip = self.active_input == Some(ActiveTextInput::AddClip);
        let clip_count = self.document.clips.len();

        let mut clips_list = div()
            .id("cue-clips-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .track_scroll(&self.clips_scroll)
            .flex()
            .flex_col()
            .gap(px(4.0));

        if self.document.clips.is_empty() {
            clips_list = clips_list.child(
                div()
                    .p(px(10.0))
                    .rounded(px(4.0))
                    .bg(rgb(0x151820))
                    .border_1()
                    .border_color(rgb(0x2e3340))
                    .text_xs()
                    .text_color(rgb(0x64748b))
                    .child("No variation clips yet. Add a clip path below or click + next to a project audio clip."),
            );
        } else {
            for (idx, clip) in self.document.clips.iter().enumerate() {
                let exists =
                    clip_exists_on_disk(assets_root.as_deref(), cue_dir.as_deref(), clip);
                let clip_preview =
                    resolve_clip_vfs_path(assets_root.as_deref(), cue_dir.as_deref(), clip);
                let is_playing_clip = preview_active
                    && self.previewing_target.as_deref() == Some(clip_preview.as_str());
                let can_move_up = idx > 0;
                let can_move_down = idx + 1 < clip_count;

                clips_list = clips_list.child(
                    div()
                        .w_full()
                        .px(px(8.0))
                        .py(px(5.0))
                        .rounded(px(4.0))
                        .bg(rgb(0x20242e))
                        .border_1()
                        .border_color(if exists {
                            rgb(0x2e3340)
                        } else {
                            rgb(0x9a3412)
                        })
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.0))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .items_center()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .w(px(18.0))
                                        .text_xs()
                                        .text_color(rgb(0x64748b))
                                        .child(format!("{}", idx + 1)),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .overflow_hidden()
                                        .text_xs()
                                        .text_color(if exists {
                                            rgb(0xe5e9f0)
                                        } else {
                                            rgb(0xfdba74)
                                        })
                                        .child(clip.clone()),
                                )
                                .when(!exists, |row| {
                                    row.child(
                                        div()
                                            .px(px(4.0))
                                            .py(px(1.0))
                                            .rounded(px(2.0))
                                            .bg(rgb(0x7c2d12))
                                            .text_xs()
                                            .text_color(rgb(0xffedd5))
                                            .child("missing"),
                                    )
                                }),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(4.0))
                                .child(
                                    div()
                                        .id(("cue-clip-play", idx))
                                        .w(px(20.0))
                                        .h(px(20.0))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .rounded(px(2.0))
                                        .cursor_pointer()
                                        .bg(if is_playing_clip {
                                            rgb(0xb45309)
                                        } else {
                                            rgb(0x2b303c)
                                        })
                                        .hover(|s| s.bg(rgb(0xc2410c)))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.toggle_preview_path(&clip_preview, cx);
                                        }))
                                        .child(
                                            svg()
                                                .path(if is_playing_clip {
                                                    ICON_STOP
                                                } else {
                                                    ICON_PLAY
                                                })
                                                .size(px(10.0))
                                                .text_color(rgb(0xffedd5)),
                                        ),
                                )
                                .child(
                                    div()
                                        .id(("cue-clip-up", idx))
                                        .px(px(4.0))
                                        .h(px(20.0))
                                        .flex()
                                        .items_center()
                                        .rounded(px(2.0))
                                        .bg(rgb(0x2b303c))
                                        .text_xs()
                                        .text_color(if can_move_up {
                                            rgb(0xe2e8f0)
                                        } else {
                                            rgb(0x475569)
                                        })
                                        .cursor_pointer()
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.move_clip(idx, -1, cx);
                                        }))
                                        .child("^"),
                                )
                                .child(
                                    div()
                                        .id(("cue-clip-down", idx))
                                        .px(px(4.0))
                                        .h(px(20.0))
                                        .flex()
                                        .items_center()
                                        .rounded(px(2.0))
                                        .bg(rgb(0x2b303c))
                                        .text_xs()
                                        .text_color(if can_move_down {
                                            rgb(0xe2e8f0)
                                        } else {
                                            rgb(0x475569)
                                        })
                                        .cursor_pointer()
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.move_clip(idx, 1, cx);
                                        }))
                                        .child("v"),
                                )
                                .child(
                                    div()
                                        .id(("cue-clip-remove", idx))
                                        .px(px(5.0))
                                        .h(px(20.0))
                                        .flex()
                                        .items_center()
                                        .rounded(px(2.0))
                                        .bg(rgb(0x3f1d22))
                                        .hover(|s| s.bg(rgb(0x7f1d1d)))
                                        .text_xs()
                                        .text_color(rgb(0xfca5a5))
                                        .cursor_pointer()
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.remove_clip(idx, cx);
                                        }))
                                        .child("x"),
                                ),
                        ),
                );
            }
        }

        let mut picker_list = div()
            .id("cue-picker-scroll")
            .h(px(160.0))
            .overflow_y_scroll()
            .track_scroll(&self.picker_scroll)
            .flex()
            .flex_col()
            .gap(px(3.0));

        if self.available_clips.is_empty() {
            picker_list = picker_list.child(
                div()
                    .p(px(8.0))
                    .text_xs()
                    .text_color(rgb(0x64748b))
                    .child("No audio clips (.wav, .ogg, .flac, .mp3) found under assets/."),
            );
        } else {
            for (idx, clip) in self.available_clips.iter().enumerate() {
                let clip_uri = format!("assets://{clip}");
                let clip_add = clip_uri.clone();
                let clip_play = clip.clone();
                let is_playing = preview_active
                    && self.previewing_target.as_deref() == Some(clip.as_str());
                let already_added = self
                    .document
                    .clips
                    .iter()
                    .any(|c| c == clip || c == &clip_uri);
                picker_list = picker_list.child(
                    div()
                        .w_full()
                        .px(px(6.0))
                        .py(px(3.0))
                        .rounded(px(3.0))
                        .bg(rgb(0x1a1e26))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.0))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .text_xs()
                                .text_color(if already_added {
                                    rgb(0x64748b)
                                } else {
                                    rgb(0xcbd5e1)
                                })
                                .child(clip.clone()),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(4.0))
                                .child(
                                    div()
                                        .id(("cue-pick-play", idx))
                                        .w(px(18.0))
                                        .h(px(18.0))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .rounded(px(2.0))
                                        .bg(if is_playing {
                                            rgb(0xb45309)
                                        } else {
                                            rgb(0x2b303c)
                                        })
                                        .cursor_pointer()
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.toggle_preview_path(&clip_play, cx);
                                        }))
                                        .child(
                                            svg()
                                                .path(if is_playing {
                                                    ICON_STOP
                                                } else {
                                                    ICON_PLAY
                                                })
                                                .size(px(10.0))
                                                .text_color(rgb(0xffedd5)),
                                        ),
                                )
                                .child(
                                    div()
                                        .id(("cue-pick-add", idx))
                                        .px(px(6.0))
                                        .h(px(18.0))
                                        .flex()
                                        .items_center()
                                        .rounded(px(2.0))
                                        .bg(rgb(0x0f766e))
                                        .hover(|s| s.bg(rgb(0x14b8a6)))
                                        .text_xs()
                                        .text_color(rgb(0xffffff))
                                        .cursor_pointer()
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.add_clip(&clip_add, cx);
                                        }))
                                        .child("+"),
                                ),
                        ),
                );
            }
        }

        let left_col = div()
            .flex_1()
            .min_w_0()
            .h_full()
            .p(px(12.0))
            .flex()
            .flex_col()
            .gap(px(10.0))
            .border_r_1()
            .border_color(rgb(0x2e3340))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xe5e9f0))
                            .child(format!("Variation Clips ({clip_count})")),
                    ),
            )
            .child(clips_list)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .child(if editing_add_clip {
                        div()
                            .id("cue-add-clip-input")
                            .track_focus(&self.text_focus_handle)
                            .cursor(CursorStyle::IBeam)
                            .flex_1()
                            .min_w_0()
                            .h(px(24.0))
                            .px(px(6.0))
                            .flex()
                            .items_center()
                            .rounded(px(3.0))
                            .bg(rgb(0x14171f))
                            .border_1()
                            .border_color(rgb(0x3b82f6))
                            .text_xs()
                            .text_color(rgb(0xffffff))
                            .on_key_down(cx.listener(Self::on_text_key_down))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, event: &MouseDownEvent, window, cx| {
                                    cx.stop_propagation();
                                    window.focus(&this.text_focus_handle, cx);
                                    this.add_clip_input
                                        .set_cursor_from_mouse(event.position, event.modifiers.shift);
                                    cx.notify();
                                }),
                            )
                            .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                                this.cancel_active_input(cx);
                            }))
                            .child(self.add_clip_input.styled_text())
                            .into_any_element()
                    } else {
                        let placeholder = if self.add_clip_input.text().is_empty() {
                            "Add clip path (e.g. sfx/step_01.wav)...".to_string()
                        } else {
                            self.add_clip_input.text().to_string()
                        };
                        let text_color = if self.add_clip_input.text().is_empty() {
                            rgb(0x64748b)
                        } else {
                            rgb(0xe5e9f0)
                        };
                        div()
                            .id("cue-add-clip-input")
                            .flex_1()
                            .min_w_0()
                            .h(px(24.0))
                            .px(px(6.0))
                            .flex()
                            .items_center()
                            .rounded(px(3.0))
                            .bg(rgb(0x151820))
                            .border_1()
                            .border_color(rgb(0x2e3340))
                            .hover(|s| s.border_color(rgb(0x475569)))
                            .text_xs()
                            .text_color(text_color)
                            .cursor(CursorStyle::IBeam)
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.begin_add_clip_input(window, cx);
                            }))
                            .child(placeholder)
                            .into_any_element()
                    })
                    .child(
                        div()
                            .id("cue-add-clip-btn")
                            .px(px(8.0))
                            .h(px(24.0))
                            .flex()
                            .items_center()
                            .rounded(px(3.0))
                            .bg(rgb(0x0f766e))
                            .hover(|s| s.bg(rgb(0x14b8a6)))
                            .text_xs()
                            .text_color(rgb(0xffffff))
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                let text = this.add_clip_input.text().to_owned();
                                if !text.trim().is_empty() {
                                    this.add_clip(&text, cx);
                                    this.add_clip_input =
                                        InlineTextInput::for_filename(String::new());
                                    this.active_input = None;
                                }
                            }))
                            .child("Add"),
                    ),
            )
            .child(
                div()
                    .pt(px(6.0))
                    .border_t_1()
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
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x94a3b8))
                                    .child(format!(
                                        "Project Audio Clips ({})",
                                        self.available_clips.len()
                                    )),
                            )
                            .child(
                                div()
                                    .id("cue-refresh-clips-btn")
                                    .px(px(6.0))
                                    .py(px(2.0))
                                    .rounded(px(3.0))
                                    .bg(rgb(0x2b303c))
                                    .hover(|s| s.bg(rgb(0x3b4252)))
                                    .text_xs()
                                    .text_color(rgb(0xe2e8f0))
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.refresh_available_clips();
                                        cx.notify();
                                    }))
                                    .child("Refresh"),
                            ),
                    )
                    .child(picker_list),
            );

        let ron_preview = sound_cue_to_ron(&self.document).unwrap_or_else(|e| e);
        let right_col = div()
            .id("cue-props-scroll")
            .w(px(380.0))
            .flex_shrink_0()
            .h_full()
            .p(px(12.0))
            .overflow_y_scroll()
            .track_scroll(&self.props_scroll)
            .flex()
            .flex_col()
            .gap(px(12.0))
            // Selection Mode
            .child(
                div()
                    .p(px(10.0))
                    .rounded(px(4.0))
                    .bg(rgb(0x20242e))
                    .border_1()
                    .border_color(rgb(0x2e3340))
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xe5e9f0))
                            .child("Selection Mode"),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(px(4.0))
                            .children(SELECTION_MODE_OPTIONS.into_iter().enumerate().map(
                                |(idx, (mode, label, _))| {
                                    let active = self.document.selection == mode;
                                    div()
                                        .id(("cue-sel-mode", idx))
                                        .px(px(8.0))
                                        .py(px(4.0))
                                        .rounded(px(3.0))
                                        .cursor_pointer()
                                        .text_xs()
                                        .bg(if active {
                                            rgb(0xc026d3)
                                        } else {
                                            rgb(0x2b303c)
                                        })
                                        .hover(|s| {
                                            s.bg(if active {
                                                rgb(0xd946ef)
                                            } else {
                                                rgb(0x3b4252)
                                            })
                                        })
                                        .text_color(if active {
                                            rgb(0xffffff)
                                        } else {
                                            rgb(0xcbd5e1)
                                        })
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.document.selection = mode;
                                            cx.emit(EditorChanged);
                                            cx.notify();
                                        }))
                                        .child(label)
                                },
                            )),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x64748b))
                            .child(selection_mode_description(self.document.selection)),
                    ),
            )
            // Audio Bus
            .child(
                div()
                    .p(px(10.0))
                    .rounded(px(4.0))
                    .bg(rgb(0x20242e))
                    .border_1()
                    .border_color(rgb(0x2e3340))
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xe5e9f0))
                            .child("Output Bus"),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(px(4.0))
                            .children(AUDIO_BUS_OPTIONS.into_iter().enumerate().map(
                                |(idx, (bus, label))| {
                                    let active = self.document.bus == bus;
                                    div()
                                        .id(("cue-bus", idx))
                                        .px(px(8.0))
                                        .py(px(4.0))
                                        .rounded(px(3.0))
                                        .cursor_pointer()
                                        .text_xs()
                                        .bg(if active {
                                            rgb(0x2563eb)
                                        } else {
                                            rgb(0x2b303c)
                                        })
                                        .hover(|s| {
                                            s.bg(if active {
                                                rgb(0x3b82f6)
                                            } else {
                                                rgb(0x3b4252)
                                            })
                                        })
                                        .text_color(if active {
                                            rgb(0xffffff)
                                        } else {
                                            rgb(0xcbd5e1)
                                        })
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.document.bus = bus;
                                            cx.emit(EditorChanged);
                                            cx.notify();
                                        }))
                                        .child(label)
                                },
                            )),
                    ),
            )
            // Volume & Pitch Ranges
            .child(
                div()
                    .p(px(10.0))
                    .rounded(px(4.0))
                    .bg(rgb(0x20242e))
                    .border_1()
                    .border_color(rgb(0x2e3340))
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xe5e9f0))
                            .child("Randomization Ranges"),
                    )
                    .child(self.render_numeric_row(
                        "cue-vol-min",
                        "Volume Min (0.0–4.0)",
                        NumericField::VolumeMin,
                        0.05,
                        "",
                        cx,
                    ))
                    .child(self.render_numeric_row(
                        "cue-vol-max",
                        "Volume Max (0.0–4.0)",
                        NumericField::VolumeMax,
                        0.05,
                        "",
                        cx,
                    ))
                    .child(self.render_numeric_row(
                        "cue-pitch-min",
                        "Pitch Min (0.05–8.0)",
                        NumericField::PitchMin,
                        0.05,
                        "x",
                        cx,
                    ))
                    .child(self.render_numeric_row(
                        "cue-pitch-max",
                        "Pitch Max (0.05–8.0)",
                        NumericField::PitchMax,
                        0.05,
                        "x",
                        cx,
                    )),
            )
            // Voice Limits & Cooldown
            .child(
                div()
                    .p(px(10.0))
                    .rounded(px(4.0))
                    .bg(rgb(0x20242e))
                    .border_1()
                    .border_color(rgb(0x2e3340))
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xe5e9f0))
                            .child("Cooldown & Polyphony"),
                    )
                    .child(self.render_numeric_row(
                        "cue-cooldown",
                        "Cooldown (0 = none)",
                        NumericField::CooldownSecs,
                        0.05,
                        "s",
                        cx,
                    ))
                    .child(self.render_numeric_row(
                        "cue-polyphony",
                        "Max Polyphony (0 = ∞)",
                        NumericField::MaxPolyphony,
                        1.0,
                        "",
                        cx,
                    )),
            )
            // RON Preview
            .child(
                div()
                    .p(px(10.0))
                    .rounded(px(4.0))
                    .bg(rgb(0x14171f))
                    .border_1()
                    .border_color(rgb(0x2e3340))
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0x94a3b8))
                            .child("RON Preview"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0xcbd5e1))
                            .child(ron_preview),
                    ),
            );

        div()
            .id("sound-cue-editor-panel")
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::on_panel_key_down))
            .size_full()
            .bg(rgb(0x191c23))
            .flex()
            .flex_col()
            .overflow_hidden()
            .child(header)
            .children(status_banner)
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .flex()
                    .flex_row()
                    .overflow_hidden()
                    .child(left_col)
                    .child(right_col),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sound_cue_ron_roundtrip_all_fields() {
        let original = SoundCueFile {
            clips: vec!["sfx/step_01.wav".to_string(), "sfx/step_02.wav".to_string()],
            selection: CueSelectionMode::RoundRobin,
            volume_range: (0.75, 1.15),
            pitch_range: (0.9, 1.1),
            bus: AudioBusId::SFX,
            cooldown_secs: 0.12,
            max_polyphony: 4,
        };
        let ron = sound_cue_to_ron(&original).expect("serialize");
        let parsed = sound_cue_from_ron(&ron).expect("parse");
        assert_eq!(parsed, original);
    }

    #[test]
    fn sound_cue_ron_defaults_minimal_file() {
        let minimal = r#"(clips: ["sfx/hit.wav"])"#;
        let parsed = sound_cue_from_ron(minimal).expect("parse minimal");
        assert_eq!(parsed.clips, vec!["sfx/hit.wav"]);
        assert_eq!(parsed.selection, CueSelectionMode::RandomNoRepeat);
        assert_eq!(parsed.volume_range, (1.0, 1.0));
        assert_eq!(parsed.pitch_range, (1.0, 1.0));
        assert_eq!(parsed.bus, AudioBusId::SFX);
        assert_eq!(parsed.cooldown_secs, 0.0);
        assert_eq!(parsed.max_polyphony, 0);
    }

    #[test]
    fn sanitize_sound_cue_clamps_ranges_and_cooldown() {
        let mut cue = SoundCueFile {
            clips: vec![],
            selection: CueSelectionMode::Random,
            volume_range: (-1.0, 9.0),
            pitch_range: (2.0, 0.5),
            bus: AudioBusId::UI,
            cooldown_secs: -0.5,
            max_polyphony: 2,
        };
        sanitize_sound_cue(&mut cue);
        assert_eq!(cue.volume_range, (0.0, 4.0));
        assert_eq!(cue.pitch_range, (2.0, 2.0));
        assert_eq!(cue.cooldown_secs, 0.0);

        cue.pitch_range = (0.0, 0.01);
        cue.cooldown_secs = f32::NAN;
        sanitize_sound_cue(&mut cue);
        assert_eq!(cue.pitch_range, (0.05, 0.05));
        assert_eq!(cue.cooldown_secs, 0.0);
    }

    #[test]
    fn normalize_clip_path_replaces_backslashes() {
        assert_eq!(
            normalize_clip_path("  audio\\sfx\\jump.wav  "),
            "audio/sfx/jump.wav"
        );
    }

    #[test]
    fn format_float_trims_trailing_zeros() {
        assert_eq!(format_float(1.0), "1");
        assert_eq!(format_float(0.75), "0.75");
        assert_eq!(format_float(0.125), "0.125");
        assert_eq!(format_float(0.0), "0");
    }

    #[test]
    fn resolve_clip_vfs_path_matches_loader_semantics() {
        let root = Path::new("proj/assets");
        let cue_dir = Path::new("proj/assets/cues");
        assert_eq!(
            resolve_clip_vfs_path(Some(root), Some(cue_dir), "step.wav"),
            "cues/step.wav"
        );
        assert_eq!(
            resolve_clip_vfs_path(Some(root), Some(cue_dir), "assets://sfx/step.wav"),
            "assets://sfx/step.wav"
        );
    }
}
