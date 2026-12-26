//! Asset Browser GPUI panel over the active project's isolated `assets/` and `scripts/`
//! directories.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

use gpui::{
    Context, EventEmitter, InteractiveElement, IntoElement, ParentElement, Render, ScrollHandle,
    StatefulInteractiveElement, Styled, Window, div, px, rgb,
};

use crate::host::{AssetKind, EngineHost};
use crate::ui::{EditorChanged, OpenInputMapFile, OpenScriptFile};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum BrowseRoot {
    #[default]
    Assets,
    Scripts,
}

/// GPUI panel listing project assets and scripts with directory navigation, scene opening,
/// script editing, and click-to-spawn 2D textured sprites.
pub struct AssetBrowserPanel {
    host: Rc<RefCell<EngineHost>>,
    browse_root: BrowseRoot,
    current_dir: PathBuf,
    scroll_handle: ScrollHandle,
}

impl EventEmitter<EditorChanged> for AssetBrowserPanel {}
impl EventEmitter<OpenScriptFile> for AssetBrowserPanel {}
impl EventEmitter<OpenInputMapFile> for AssetBrowserPanel {}

impl AssetBrowserPanel {
    pub fn new(host: Rc<RefCell<EngineHost>>) -> Self {
        Self {
            host,
            browse_root: BrowseRoot::Assets,
            current_dir: PathBuf::new(),
            scroll_handle: ScrollHandle::new(),
        }
    }

    /// Resets navigation state when switching or closing projects.
    pub fn reset_for_project(&mut self, cx: &mut Context<Self>) {
        self.browse_root = BrowseRoot::Assets;
        self.current_dir.clear();
        cx.notify();
    }
}

impl Render for AssetBrowserPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let in_scripts_root = self.browse_root == BrowseRoot::Scripts;
        let (has_root, root_label, entries) = {
            let h = self.host.borrow();
            if in_scripts_root {
                let root = h.scripts_root();
                let label = root
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "scripts".to_string());
                (root.is_some(), label, h.list_scripts_dir(&self.current_dir))
            } else {
                let root = h.assets_root();
                let label = root
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "assets".to_string());
                (root.is_some(), label, h.list_assets_dir(&self.current_dir))
            }
        };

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
                    ),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(0x64748b))
                    .child("Click DIR to enter | SCN to open | INP to edit | TEX to spawn | .rs to edit | .wasm to load"),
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
                    AssetKind::Gltf => rgb(0xd97706),
                    AssetKind::Shader => rgb(0xdb2777),
                    AssetKind::Script => rgb(0x0891b2),
                    AssetKind::Other => rgb(0x334155),
                };
                let rel_path = entry.rel_path.clone();
                let rel_delete = entry.rel_path.clone();
                let kind = entry.kind;
                let can_delete_script = kind == AssetKind::Script
                    && !matches!(entry.name.as_str(), "lib.rs" | "main.rs")
                    && entry
                        .rel_path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| {
                            e.eq_ignore_ascii_case("rs") || e.eq_ignore_ascii_case("wasm")
                        });

                let mut chip = div()
                    .px(px(8.0))
                    .py(px(5.0))
                    .rounded(px(4.0))
                    .bg(rgb(0x232732))
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .id(("asset-item", idx))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .on_click(cx.listener(move |this, _, _, cx| match kind {
                                AssetKind::Directory => {
                                    this.current_dir = rel_path.clone();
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
                                _ => {}
                            }))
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
                                    .child(entry.name),
                            ),
                    );

                if can_delete_script {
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
                                if let Err(err) = this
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

                grid = grid.child(chip);
            }
        }

        div()
            .size_full()
            .p(px(8.0))
            .flex()
            .flex_col()
            .gap(px(4.0))
            .child(header)
            .child(grid)
    }
}
