//! Asset Browser GPUI panel over the active project's isolated `assets/` and `scripts/`
//! directories.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

use gpui::prelude::FluentBuilder;
use gpui::{
    ClipboardItem, ClipboardKind, Context, CursorStyle, EventEmitter, FocusHandle,
    InteractiveElement, IntoElement, KeyDownEvent, MouseButton, MouseDownEvent, ParentElement,
    PathPromptOptions, Pixels, Point, Render, ScrollHandle, StatefulInteractiveElement, Styled,
    Window, div, px, rgb, svg,
};

use crate::host::{AssetKind, EngineHost};
use crate::ui::assets::{ICON_PLAY, ICON_STOP};
use crate::ui::inline_text_input::{InlineInputAction, InlineTextInput};
use crate::ui::{
    EditorChanged, OpenInputMapFile, OpenScriptFile, OpenSoundCueFile, OpenSvgAnimFile,
    ScriptFileRenamed,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum BrowseRoot {
    #[default]
    Assets,
    Scripts,
}

struct RenameState {
    rel_path: PathBuf,
    in_scripts_root: bool,
    is_scene: bool,
    input: InlineTextInput,
    error: Option<String>,
}

/// GPUI panel listing project assets and scripts with directory navigation, scene opening,
/// script editing, and click-to-spawn 2D textured sprites.
pub struct AssetBrowserPanel {
    host: Rc<RefCell<EngineHost>>,
    browse_root: BrowseRoot,
    current_dir: PathBuf,
    scroll_handle: ScrollHandle,
    rename_focus_handle: FocusHandle,
    rename_state: Option<RenameState>,
    previewing_path: Option<PathBuf>,
}

/// GPUI event emitted when right-clicking inside the Scripts view of the Asset Browser panel.
#[derive(Debug, Clone, Copy)]
pub struct ScriptsContextMenuRequest {
    pub position: Point<Pixels>,
}

impl EventEmitter<EditorChanged> for AssetBrowserPanel {}
impl EventEmitter<OpenScriptFile> for AssetBrowserPanel {}
impl EventEmitter<OpenInputMapFile> for AssetBrowserPanel {}
impl EventEmitter<OpenSoundCueFile> for AssetBrowserPanel {}
impl EventEmitter<OpenSvgAnimFile> for AssetBrowserPanel {}
impl EventEmitter<ScriptFileRenamed> for AssetBrowserPanel {}
impl EventEmitter<ScriptsContextMenuRequest> for AssetBrowserPanel {}

impl AssetBrowserPanel {
    pub fn new(host: Rc<RefCell<EngineHost>>, cx: &mut Context<Self>) -> Self {
        Self {
            host,
            browse_root: BrowseRoot::Assets,
            current_dir: PathBuf::new(),
            scroll_handle: ScrollHandle::new(),
            rename_focus_handle: cx.focus_handle(),
            rename_state: None,
            previewing_path: None,
        }
    }

    #[must_use]
    pub fn is_text_input_focused(&self, window: &Window) -> bool {
        self.rename_state.is_some() && self.rename_focus_handle.is_focused(window)
    }

    /// Resets navigation state when switching or closing projects.
    pub fn reset_for_project(&mut self, cx: &mut Context<Self>) {
        self.browse_root = BrowseRoot::Assets;
        self.current_dir.clear();
        self.rename_state = None;
        if self.previewing_path.take().is_some() {
            self.host.borrow_mut().audio_preview_stop();
        }
        cx.notify();
    }

    fn begin_rename(
        &mut self,
        rel_path: PathBuf,
        current_name: String,
        in_scripts_root: bool,
        is_scene: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.rename_state = Some(RenameState {
            rel_path,
            in_scripts_root,
            is_scene,
            input: InlineTextInput::for_filename(current_name),
            error: None,
        });
        window.focus(&self.rename_focus_handle, cx);
        cx.notify();
    }

    fn cancel_rename(&mut self, cx: &mut Context<Self>) {
        if self.rename_state.take().is_some() {
            cx.notify();
        }
    }

    fn commit_rename(&mut self, cx: &mut Context<Self>) {
        let Some(state) = self.rename_state.as_ref() else {
            return;
        };
        let rel_path = state.rel_path.clone();
        let in_scripts_root = state.in_scripts_root;
        let is_scene = state.is_scene;
        let new_name = state.input.text().to_owned();

        let old_path = {
            let h = self.host.borrow();
            if in_scripts_root {
                h.resolve_script_path(&rel_path)
            } else {
                h.resolve_asset_path(&rel_path)
            }
        };

        let result = if is_scene {
            self.host.borrow_mut().rename_scene_file(&rel_path, &new_name)
        } else {
            self.host
                .borrow_mut()
                .rename_script_file(&rel_path, in_scripts_root, &new_name)
        };
        match result {
            Ok(new_path) => {
                self.rename_state = None;
                if !is_scene
                    && let Some(old_path) = old_path
                    && old_path != new_path
                {
                    cx.emit(ScriptFileRenamed { old_path, new_path });
                }
                cx.emit(EditorChanged);
            }
            Err(err) => {
                log::error!("Failed to rename file: {err}");
                if let Some(s) = self.rename_state.as_mut() {
                    s.error = Some(err);
                }
            }
        }
        cx.notify();
    }

    fn on_rename_key_down(
        &mut self,
        event: &KeyDownEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.rename_state.is_none() {
            return;
        }
        cx.stop_propagation();
        let clip_in = if (event.keystroke.modifiers.control || event.keystroke.modifiers.platform)
            && event.keystroke.key.as_str() == "v"
        {
            cx.read_clipboard(ClipboardKind::Standard).and_then(|i| i.text())
        } else {
            None
        };
        let (action, clip_out) = {
            let Some(s) = self.rename_state.as_mut() else {
                return;
            };
            s.input.handle_key_down(event, clip_in)
        };
        if let Some(txt) = clip_out {
            cx.write_clipboard(ClipboardKind::Standard, ClipboardItem::new_string(txt));
        }
        match action {
            InlineInputAction::Commit => self.commit_rename(cx),
            InlineInputAction::Cancel => self.cancel_rename(cx),
            InlineInputAction::Changed => {
                if let Some(s) = self.rename_state.as_mut() {
                    s.error = None;
                }
                cx.notify();
            }
            InlineInputAction::None => cx.notify(),
        }
    }
}

impl Render for AssetBrowserPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let in_scripts_root = self.browse_root == BrowseRoot::Scripts;
        let (has_root, root_label, entries, has_selected_entity, preview_active) = {
            let h = self.host.borrow();
            let has_sel = h.selected_entity().is_some();
            let preview_active = h.is_audio_preview_active();
            if in_scripts_root {
                let root = h.scripts_root();
                let label = root
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "scripts".to_string());
                (
                    root.is_some(),
                    label,
                    h.list_scripts_dir(&self.current_dir),
                    has_sel,
                    preview_active,
                )
            } else {
                let root = h.assets_root();
                let label = root
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "assets".to_string());
                (
                    root.is_some(),
                    label,
                    h.list_assets_dir(&self.current_dir),
                    has_sel,
                    preview_active,
                )
            }
        };
        if !preview_active {
            self.previewing_path = None;
        }

        let rel_display = if !has_root {
            "No project open".to_string()
        } else if self.current_dir.as_os_str().is_empty() {
            root_label
        } else {
            format!(
                "{root_label}/{}",
                self.current_dir.to_string_lossy().replace('\\', "/")
            )
        };
        let can_go_up = has_root && !self.current_dir.as_os_str().is_empty();

        let header = div()
            .pb(px(4.0))
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .id("assets-root-assets")
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .text_xs()
                            .cursor_pointer()
                            .bg(if !in_scripts_root {
                                rgb(0x3b82f6)
                            } else {
                                rgb(0x2b303b)
                            })
                            .text_color(if !in_scripts_root {
                                rgb(0xffffff)
                            } else {
                                rgb(0x94a3b8)
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                if this.browse_root != BrowseRoot::Assets {
                                    this.browse_root = BrowseRoot::Assets;
                                    this.current_dir.clear();
                                    this.rename_state = None;
                                    cx.notify();
                                }
                            }))
                            .child("Assets"),
                    )
                    .child(
                        div()
                            .id("assets-root-scripts")
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .text_xs()
                            .cursor_pointer()
                            .bg(if in_scripts_root {
                                rgb(0x3b82f6)
                            } else {
                                rgb(0x2b303b)
                            })
                            .text_color(if in_scripts_root {
                                rgb(0xffffff)
                            } else {
                                rgb(0x94a3b8)
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                if this.browse_root != BrowseRoot::Scripts {
                                    this.browse_root = BrowseRoot::Scripts;
                                    this.current_dir.clear();
                                    this.rename_state = None;
                                    cx.notify();
                                }
                            }))
                            .child("Scripts"),
                    )
                    .child(
                        div()
                            .id("assets-up-btn")
                            .px(px(6.0))
                            .py(px(2.0))
                            .rounded(px(3.0))
                            .text_xs()
                            .bg(if can_go_up {
                                rgb(0x2b303b)
                            } else {
                                rgb(0x1e2129)
                            })
                            .text_color(if can_go_up {
                                rgb(0xe2e8f0)
                            } else {
                                rgb(0x475569)
                            })
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                if this.current_dir.pop() {
                                    this.rename_state = None;
                                    cx.notify();
                                }
                            }))
                            .child(".."),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child(rel_display),
                    )
                    .when(has_root && !in_scripts_root, |row| {
                        row.child(
                            div()
                                .id("assets-import-btn")
                                .px(px(7.0))
                                .py(px(2.0))
                                .rounded(px(3.0))
                                .text_xs()
                                .bg(rgb(0x0f766e))
                                .hover(|s| s.bg(rgb(0x14b8a6)))
                                .text_color(rgb(0xffffff))
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let target_dir = this.current_dir.clone();
                                    let rx = cx.prompt_for_paths(PathPromptOptions {
                                        files: true,
                                        directories: false,
                                        multiple: true,
                                        prompt: Some("Import Asset Files (SVG, PNG, JPG, ...)".into()),
                                    });
                                    cx.spawn(async move |this, cx| {
                                        if let Ok(Ok(Some(paths))) = rx.await {
                                            let _ = this.update(cx, |this, cx| {
                                                if let Err(err) = this
                                                    .host
                                                    .borrow_mut()
                                                    .import_asset_files(&paths, &target_dir)
                                                {
                                                    log::error!("Failed to import assets: {err}");
                                                }
                                                cx.emit(EditorChanged);
                                                cx.notify();
                                            });
                                        }
                                    })
                                    .detach();
                                }))
                                .child("Import..."),
                        )
                        .child(
                            div()
                                .id("assets-new-cue-btn")
                                .px(px(7.0))
                                .py(px(2.0))
                                .rounded(px(3.0))
                                .text_xs()
                                .bg(rgb(0x86198f))
                                .hover(|s| s.bg(rgb(0xc026d3)))
                                .text_color(rgb(0xffffff))
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let target_dir = this.current_dir.clone();
                                    match this
                                        .host
                                        .borrow()
                                        .create_sound_cue_file(&target_dir, "new_cue")
                                    {
                                        Ok(path) => {
                                            cx.emit(OpenSoundCueFile(path));
                                            cx.emit(EditorChanged);
                                        }
                                        Err(err) => {
                                            log::error!("Failed to create sound cue: {err}");
                                        }
                                    }
                                    cx.notify();
                                }))
                                .child("+ Cue"),
                        )
                    }),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(0x64748b))
                    .child("Click DIR to enter | SCN to open | INP to edit | TEX/SVG/AUD/CUE to spawn (Play to audition) | .rs to edit | .wasm to load"),
            );

        let mut grid = div()
            .id("asset-browser-scroll")
            .flex_1()
            .min_h_0()
            .flex()
            .flex_wrap()
            .content_start()
            .gap(px(6.0))
            .pr(px(4.0))
            .overflow_y_scroll()
            .track_scroll(&self.scroll_handle);

        if !has_root {
            grid = grid.child(
                div()
                    .text_xs()
                    .text_color(rgb(0x64748b))
                    .child("Open or create a project to browse assets and scripts."),
            );
        } else if entries.is_empty() {
            grid = grid.child(
                div()
                    .text_xs()
                    .text_color(rgb(0x64748b))
                    .child("Directory is empty."),
            );
        } else {
            for (idx, entry) in entries.into_iter().take(64).enumerate() {
                let badge_bg = match entry.kind {
                    AssetKind::Directory => rgb(0x475569),
                    AssetKind::Scene => rgb(0x2563eb),
                    AssetKind::Prefab => rgb(0x7c3aed),
                    AssetKind::InputMap => rgb(0x0ea5e9),
                    AssetKind::Texture => rgb(0x059669),
                    AssetKind::Svg => rgb(0x14b8a6),
                    AssetKind::Gltf => rgb(0xd97706),
                    AssetKind::Shader => rgb(0xdb2777),
                    AssetKind::Script => rgb(0x0891b2),
                    AssetKind::Audio => rgb(0xea580c),
                    AssetKind::SoundCue => rgb(0xc026d3),
                    AssetKind::Other => rgb(0x334155),
                };
                let rel_path = entry.rel_path.clone();
                let rel_rename_ctx = entry.rel_path.clone();
                let rel_delete = entry.rel_path.clone();
                let rel_edit_prefab = entry.rel_path.clone();
                let entry_name = entry.name.clone();
                let entry_name_ctx = entry.name.clone();
                let kind = entry.kind;
                let can_manage_script = kind == AssetKind::Script
                    && !matches!(entry.name.as_str(), "lib.rs" | "main.rs")
                    && entry
                        .rel_path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| {
                            e.eq_ignore_ascii_case("rs") || e.eq_ignore_ascii_case("wasm")
                        });
                let can_manage_scene = kind == AssetKind::Scene && !in_scripts_root;
                let can_rename = can_manage_script || can_manage_scene;
                let can_delete = can_manage_script || can_manage_scene;
                let is_renaming_this = self.rename_state.as_ref().is_some_and(|s| {
                    s.in_scripts_root == in_scripts_root && s.rel_path == entry.rel_path
                });

                let mut chip = div()
                    .px(px(8.0))
                    .py(px(5.0))
                    .rounded(px(4.0))
                    .bg(rgb(0x232732))
                    .flex()
                    .items_center()
                    .gap(px(6.0));

                if is_renaming_this {
                    let styled = self
                        .rename_state
                        .as_ref()
                        .map(|s| s.input.styled_text());
                    chip = chip
                        .child(
                            div()
                                .px(px(4.0))
                                .py(px(1.0))
                                .rounded(px(3.0))
                                .bg(badge_bg)
                                .text_xs()
                                .text_color(rgb(0xffffff))
                                .child(entry.kind.badge()),
                        )
                        .child(
                            div()
                                .id(("asset-script-rename-input", idx))
                                .track_focus(&self.rename_focus_handle)
                                .cursor(CursorStyle::IBeam)
                                .on_key_down(cx.listener(Self::on_rename_key_down))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, event: &MouseDownEvent, window, cx| {
                                        cx.stop_propagation();
                                        window.focus(&this.rename_focus_handle, cx);
                                        if let Some(s) = this.rename_state.as_mut() {
                                            s.input.set_cursor_from_mouse(
                                                event.position,
                                                event.modifiers.shift,
                                            );
                                            cx.notify();
                                        }
                                    }),
                                )
                                .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                                    this.cancel_rename(cx);
                                }))
                                .px(px(6.0))
                                .py(px(1.0))
                                .min_w(px(120.0))
                                .rounded(px(3.0))
                                .bg(rgb(0x14171f))
                                .border_1()
                                .border_color(rgb(0x3b82f6))
                                .text_xs()
                                .text_color(rgb(0xffffff))
                                .children(styled),
                        );
                } else {
                    let mut item_el = div()
                        .id(("asset-item", idx))
                        .cursor_pointer()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .on_click(cx.listener(move |this, _, _, cx| match kind {
                            AssetKind::Directory => {
                                this.current_dir = rel_path.clone();
                                this.rename_state = None;
                                cx.notify();
                            }
                            AssetKind::Scene => {
                                if let Err(err) =
                                    this.host.borrow_mut().open_asset_scene(&rel_path)
                                {
                                    log::error!("Failed to open scene asset: {err}");
                                }
                                cx.emit(EditorChanged);
                                cx.notify();
                            }
                            AssetKind::Prefab => {
                                if let Err(err) =
                                    this.host.borrow_mut().spawn_prefab_from_asset(&rel_path)
                                {
                                    log::error!("Failed to spawn prefab asset: {err}");
                                }
                                cx.emit(EditorChanged);
                                cx.notify();
                            }
                            AssetKind::InputMap => {
                                if let Some(full_path) =
                                    this.host.borrow().resolve_asset_path(&rel_path)
                                {
                                    cx.emit(OpenInputMapFile(full_path));
                                }
                                cx.notify();
                            }
                            AssetKind::Texture => {
                                if let Err(err) =
                                    this.host.borrow_mut().spawn_sprite_from_asset(&rel_path)
                                {
                                    log::error!("Failed to spawn sprite from asset: {err}");
                                }
                                cx.emit(EditorChanged);
                                cx.notify();
                            }
                            AssetKind::Svg => {
                                if let Err(err) =
                                    this.host.borrow_mut().spawn_svg_from_asset(&rel_path)
                                {
                                    log::error!("Failed to spawn SVG from asset: {err}");
                                }
                                cx.emit(EditorChanged);
                                cx.notify();
                            }
                            AssetKind::Audio | AssetKind::SoundCue => {
                                if let Err(err) = this
                                    .host
                                    .borrow_mut()
                                    .spawn_audio_source_from_asset(&rel_path)
                                {
                                    log::error!("Failed to spawn AudioSource from asset: {err}");
                                }
                                cx.emit(EditorChanged);
                                cx.notify();
                            }
                            AssetKind::Script => {
                                let is_rust_source = rel_path
                                    .extension()
                                    .and_then(|e| e.to_str())
                                    .is_some_and(|e| e.eq_ignore_ascii_case("rs"));
                                if is_rust_source {
                                    let full_path = if in_scripts_root {
                                        this.host.borrow().resolve_script_path(&rel_path)
                                    } else {
                                        this.host.borrow().resolve_asset_path(&rel_path)
                                    };
                                    if let Some(full_path) = full_path {
                                        cx.emit(OpenScriptFile(full_path));
                                    }
                                } else {
                                    if let Err(err) =
                                        this.host.borrow_mut().load_script_asset(&rel_path)
                                    {
                                        log::warn!("Script asset action: {err}");
                                    }
                                    cx.emit(EditorChanged);
                                }
                                cx.notify();
                            }
                            AssetKind::Other => {
                                let is_svg_rig = rel_path
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .is_some_and(|n| n.ends_with(".svgrig.ron"));
                                if is_svg_rig
                                    && let Some(full_path) =
                                        this.host.borrow().resolve_asset_path(&rel_path)
                                {
                                    cx.emit(OpenSvgAnimFile(full_path));
                                    cx.notify();
                                }
                            }
                            _ => {}
                        }));

                    if can_rename {
                        item_el = item_el.on_mouse_down(
                            MouseButton::Right,
                            cx.listener(move |this, _, window, cx| {
                                cx.stop_propagation();
                                this.begin_rename(
                                    rel_rename_ctx.clone(),
                                    entry_name_ctx.clone(),
                                    in_scripts_root,
                                    can_manage_scene,
                                    window,
                                    cx,
                                );
                            }),
                        );
                    }

                    chip = chip.child(
                        item_el
                            .child(
                                div()
                                    .px(px(4.0))
                                    .py(px(1.0))
                                    .rounded(px(3.0))
                                    .bg(badge_bg)
                                    .text_xs()
                                    .text_color(rgb(0xffffff))
                                    .child(entry.kind.badge()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0xd8dee9))
                                    .child(entry_name),
                            ),
                    );

                    if kind == AssetKind::Prefab && !in_scripts_root {
                        chip = chip.child(
                            div()
                                .id(("asset-prefab-edit", idx))
                                .px(px(5.0))
                                .py(px(1.0))
                                .rounded(px(2.0))
                                .cursor_pointer()
                                .text_xs()
                                .bg(rgb(0x4c1d95))
                                .text_color(rgb(0xe9d5ff))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    if let Err(err) = this
                                        .host
                                        .borrow_mut()
                                        .open_asset_prefab(&rel_edit_prefab)
                                    {
                                        log::error!("Failed to open prefab source: {err}");
                                    }
                                    cx.emit(EditorChanged);
                                    cx.notify();
                                }))
                                .child("Edit"),
                        );
                    }

                    if kind == AssetKind::Svg && !in_scripts_root {
                        let rel_svg_anim = entry.rel_path.clone();
                        chip = chip.child(
                            div()
                                .id(("asset-svg-anim", idx))
                                .px(px(5.0))
                                .py(px(1.0))
                                .rounded(px(2.0))
                                .cursor_pointer()
                                .text_xs()
                                .bg(rgb(0x0f766e))
                                .text_color(rgb(0xccfbf1))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    if let Some(full_path) =
                                        this.host.borrow().resolve_asset_path(&rel_svg_anim)
                                    {
                                        cx.emit(OpenSvgAnimFile(full_path));
                                    }
                                    cx.notify();
                                }))
                                .child("Anim"),
                        );
                    }

                    if kind == AssetKind::SoundCue && !in_scripts_root {
                        let rel_edit_cue = entry.rel_path.clone();
                        chip = chip.child(
                            div()
                                .id(("asset-cue-edit", idx))
                                .px(px(5.0))
                                .py(px(1.0))
                                .rounded(px(2.0))
                                .cursor_pointer()
                                .text_xs()
                                .bg(rgb(0x86198f))
                                .hover(|s| s.bg(rgb(0xc026d3)))
                                .text_color(rgb(0xf5d0fe))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    if let Some(full_path) =
                                        this.host.borrow().resolve_asset_path(&rel_edit_cue)
                                    {
                                        cx.emit(OpenSoundCueFile(full_path));
                                    }
                                    cx.notify();
                                }))
                                .child("Edit"),
                        );
                    }

                    if matches!(kind, AssetKind::Audio | AssetKind::SoundCue) && !in_scripts_root {
                        let rel_audio = entry.rel_path.clone();
                        let rel_assign = entry.rel_path.clone();
                        let is_previewing =
                            preview_active && self.previewing_path.as_ref() == Some(&entry.rel_path);
                        chip = chip.child(
                            div()
                                .id(("asset-audio-play", idx))
                                .w(px(18.0))
                                .h(px(18.0))
                                .flex()
                                .items_center()
                                .justify_center()
                                .rounded(px(2.0))
                                .cursor_pointer()
                                .bg(if is_previewing {
                                    rgb(0xb45309)
                                } else {
                                    rgb(0x9a3412)
                                })
                                .hover(|s| {
                                    s.bg(if is_previewing {
                                        rgb(0xd97706)
                                    } else {
                                        rgb(0xc2410c)
                                    })
                                })
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    if this.previewing_path.as_ref() == Some(&rel_audio) {
                                        this.host.borrow_mut().audio_preview_stop();
                                        this.previewing_path = None;
                                    } else {
                                        let vfs_str =
                                            rel_audio.to_string_lossy().replace('\\', "/");
                                        match this.host.borrow_mut().audio_preview_play(&vfs_str) {
                                            Ok(()) => {
                                                this.previewing_path = Some(rel_audio.clone());
                                            }
                                            Err(err) => {
                                                log::error!("Failed to preview audio '{vfs_str}': {err}");
                                                this.previewing_path = None;
                                            }
                                        }
                                    }
                                    cx.notify();
                                }))
                                .child(
                                    svg()
                                        .path(if is_previewing { ICON_STOP } else { ICON_PLAY })
                                        .size(px(11.0))
                                        .text_color(rgb(0xffedd5)),
                                ),
                        );
                        if has_selected_entity {
                            chip = chip.child(
                                div()
                                    .id(("asset-audio-assign", idx))
                                    .px(px(5.0))
                                    .py(px(1.0))
                                    .rounded(px(2.0))
                                    .cursor_pointer()
                                    .text_xs()
                                    .bg(rgb(0x334155))
                                    .text_color(rgb(0xe2e8f0))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        if let Err(err) = this
                                            .host
                                            .borrow_mut()
                                            .assign_audio_source_to_selected(&rel_assign)
                                        {
                                            log::error!("Failed to assign audio asset: {err}");
                                        }
                                        cx.emit(EditorChanged);
                                        cx.notify();
                                    }))
                                    .child("Assign"),
                            );
                        }
                    }

                    if can_delete {
                        chip = chip.child(
                            div()
                                .id(("asset-script-rm", idx))
                                .px(px(4.0))
                                .py(px(1.0))
                                .rounded(px(2.0))
                                .cursor_pointer()
                                .text_xs()
                                .bg(rgb(0x7f1d1d))
                                .text_color(rgb(0xfecaca))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    if can_manage_scene {
                                        if let Err(err) =
                                            this.host.borrow_mut().delete_scene_file(&rel_delete)
                                        {
                                            log::error!("Failed to remove scene: {err}");
                                        }
                                    } else if let Err(err) = this
                                        .host
                                        .borrow_mut()
                                        .delete_script_file(&rel_delete, in_scripts_root)
                                    {
                                        log::error!("Failed to remove script: {err}");
                                    }
                                    cx.emit(EditorChanged);
                                    cx.notify();
                                }))
                                .child("x"),
                        );
                    }
                }

                grid = grid.child(chip);
            }
        }

        let rename_error = self.rename_state.as_ref().and_then(|s| s.error.clone());
        let mut root = div()
            .size_full()
            .p(px(8.0))
            .flex()
            .flex_col()
            .gap(px(4.0))
            .child(header);
        if let Some(err) = rename_error {
            root = root.child(
                div()
                    .px(px(6.0))
                    .py(px(2.0))
                    .rounded(px(3.0))
                    .bg(rgb(0x450a0a))
                    .text_xs()
                    .text_color(rgb(0xfecaca))
                    .child(err),
            );
        }
        if has_root && in_scripts_root {
            root = root.on_mouse_down(
                MouseButton::Right,
                cx.listener(|_this, event: &MouseDownEvent, _window, cx| {
                    cx.stop_propagation();
                    cx.emit(ScriptsContextMenuRequest {
                        position: event.position,
                    });
                }),
            );
        }
        root.child(grid)
    }
}
