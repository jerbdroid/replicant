//! Root GPUI workspace layout: top toolbar (File, Undo/Redo, Gizmo tools, PIE controls,
//! 2D/3D toggle), Hierarchy panel, central ViewportPanel, Inspector panel, and status bar.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Duration;

use gpui::{
    AppContext, Context, CursorStyle, Entity, FocusHandle, InteractiveElement, IntoElement,
    KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, Render,
    StatefulInteractiveElement, Styled, Subscription, Task, Window, div, px, rgb,
};

use crate::host::EngineHost;
use crate::ui::{
    AssetBrowserPanel, ConsolePanel, EditorChanged, HierarchyPanel, InspectorPanel, OpenScriptFile,
    ScriptEditorPanel, TitleBar, ViewportPanel,
};
use crate::viewport::{GizmoTool, ViewportMode};

const DEFAULT_HIERARCHY_WIDTH: f32 = 230.0;
const MIN_HIERARCHY_WIDTH: f32 = 160.0;
const MAX_HIERARCHY_WIDTH: f32 = 520.0;

const DEFAULT_INSPECTOR_WIDTH: f32 = 280.0;
const MIN_INSPECTOR_WIDTH: f32 = 220.0;
const MAX_INSPECTOR_WIDTH: f32 = 640.0;

const DEFAULT_BOTTOM_HEIGHT: f32 = 190.0;
const MIN_BOTTOM_HEIGHT: f32 = 80.0;
const MAX_BOTTOM_HEIGHT: f32 = 560.0;

const MIN_VIEWPORT_WIDTH: f32 = 200.0;
const MIN_VIEWPORT_HEIGHT: f32 = 160.0;
const SPLITTER_THICKNESS: f32 = 5.0;
const DEFAULT_SPLIT_RATIO: f32 = 0.5;
const MIN_SPLIT_RATIO: f32 = 0.2;
const MAX_SPLIT_RATIO: f32 = 0.8;

#[derive(Debug, Clone, Copy)]
struct EditorLayoutPrefs {
    hierarchy_width: f32,
    inspector_width: f32,
    bottom_height: f32,
    split_ratio: f32,
}

impl Default for EditorLayoutPrefs {
    fn default() -> Self {
        Self {
            hierarchy_width: DEFAULT_HIERARCHY_WIDTH,
            inspector_width: DEFAULT_INSPECTOR_WIDTH,
            bottom_height: DEFAULT_BOTTOM_HEIGHT,
            split_ratio: DEFAULT_SPLIT_RATIO,
        }
    }
}

impl EditorLayoutPrefs {
    fn config_path() -> Option<PathBuf> {
        #[cfg(target_os = "windows")]
        {
            std::env::var_os("LOCALAPPDATA")
                .map(|dir| PathBuf::from(dir).join("replicant").join("editor_layout.cfg"))
        }
        #[cfg(not(target_os = "windows"))]
        {
            if let Some(dir) = std::env::var_os("XDG_CONFIG_HOME") {
                return Some(PathBuf::from(dir).join("replicant").join("editor_layout.cfg"));
            }
            std::env::var_os("HOME").map(|home| {
                PathBuf::from(home)
                    .join(".config")
                    .join("replicant")
                    .join("editor_layout.cfg")
            })
        }
    }

    fn parse(contents: &str) -> Self {
        let mut prefs = Self::default();
        for line in contents.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, val)) = line.split_once('=') else {
                continue;
            };
            let Ok(num) = val.trim().parse::<f32>() else {
                continue;
            };
            if !num.is_finite() {
                continue;
            }
            match key.trim() {
                "hierarchy_width" => {
                    prefs.hierarchy_width = num.clamp(MIN_HIERARCHY_WIDTH, MAX_HIERARCHY_WIDTH);
                }
                "inspector_width" => {
                    prefs.inspector_width = num.clamp(MIN_INSPECTOR_WIDTH, MAX_INSPECTOR_WIDTH);
                }
                "bottom_height" => {
                    prefs.bottom_height = num.clamp(MIN_BOTTOM_HEIGHT, MAX_BOTTOM_HEIGHT);
                }
                "split_ratio" => {
                    prefs.split_ratio = num.clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
                }
                _ => {}
            }
        }
        prefs
    }

    fn serialize(&self) -> String {
        format!(
            "hierarchy_width={:.1}\ninspector_width={:.1}\nbottom_height={:.1}\nsplit_ratio={:.3}\n",
            self.hierarchy_width, self.inspector_width, self.bottom_height, self.split_ratio
        )
    }

    fn load() -> Self {
        let Some(path) = Self::config_path() else {
            return Self::default();
        };
        let Ok(contents) = std::fs::read_to_string(&path) else {
            return Self::default();
        };
        Self::parse(&contents)
    }

    fn save(&self) {
        let Some(path) = Self::config_path() else {
            return;
        };
        if let Some(parent) = path.parent()
            && let Err(err) = std::fs::create_dir_all(parent)
        {
            log::warn!(
                "Failed to create editor layout directory ({}): {err}",
                parent.display()
            );
            return;
        }
        if let Err(err) = std::fs::write(&path, self.serialize()) {
            log::warn!(
                "Failed to save editor layout prefs ({}): {err}",
                path.display()
            );
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResizeHandle {
    Hierarchy,
    Inspector,
    Bottom,
    CenterSplit,
}

#[derive(Debug, Clone, Copy)]
struct ResizeDrag {
    handle: ResizeHandle,
    start_pos: f32,
    start_size: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum CenterViewMode {
    #[default]
    Scene,
    Code,
    Split,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum BottomTab {
    #[default]
    Assets,
    Console,
    Hidden,
}

/// Root GPUI view for the Replicant Editor window.
pub struct EditorWorkspace {
    host: Rc<RefCell<EngineHost>>,
    focus_handle: FocusHandle,
    title_bar: Entity<TitleBar>,
    hierarchy: Entity<HierarchyPanel>,
    viewport: Entity<ViewportPanel>,
    script_editor: Entity<ScriptEditorPanel>,
    inspector: Entity<InspectorPanel>,
    asset_browser: Entity<AssetBrowserPanel>,
    console: Entity<ConsolePanel>,
    center_mode: CenterViewMode,
    bottom_tab: BottomTab,
    hierarchy_width: f32,
    inspector_width: f32,
    bottom_height: f32,
    split_ratio: f32,
    active_resize: Option<ResizeDrag>,
    _subscriptions: Vec<Subscription>,
    _build_poll_task: Task<()>,
}

impl EditorWorkspace {
    pub fn new(host: Rc<RefCell<EngineHost>>, cx: &mut Context<Self>) -> Self {
        let focus_handle = cx.focus_handle();
        let title_bar = cx.new(|_cx| TitleBar::new(Rc::clone(&host)));
        let hierarchy = cx.new(|_cx| HierarchyPanel::new(Rc::clone(&host)));
        let viewport = cx.new(|_cx| ViewportPanel::new(Rc::clone(&host)));
        let script_editor = cx.new(|cx| ScriptEditorPanel::new(Rc::clone(&host), cx));
        let inspector = cx.new(|cx| InspectorPanel::new(Rc::clone(&host), cx));
        let asset_browser = cx.new(|_cx| AssetBrowserPanel::new(Rc::clone(&host)));
        let console = cx.new(|cx| ConsolePanel::new(Rc::clone(&host), cx));

        let sub_t = cx.subscribe(&title_bar, |this, _, _: &EditorChanged, cx| {
            this.notify_all(cx);
        });
        let sub_h = cx.subscribe(&hierarchy, |this, _, _: &EditorChanged, cx| {
            this.notify_all(cx);
        });
        let sub_i = cx.subscribe(&inspector, |this, _, _: &EditorChanged, cx| {
            this.open_pending_created_script(cx);
            this.notify_all(cx);
        });
        let sub_v = cx.subscribe(&viewport, |this, _, _: &EditorChanged, cx| {
            this.notify_all(cx);
        });
        let sub_s = cx.subscribe(&script_editor, |this, _, _: &EditorChanged, cx| {
            this.notify_all(cx);
        });
        let sub_a = cx.subscribe(&asset_browser, |this, _, _: &EditorChanged, cx| {
            this.notify_all(cx);
        });
        let sub_open = cx.subscribe(&asset_browser, |this, _, event: &OpenScriptFile, cx| {
            this.open_script_in_editor(event.0.clone(), cx);
        });
        let sub_c = cx.subscribe(&console, |this, _, _: &EditorChanged, cx| {
            this.notify_all(cx);
        });

        let prefs = EditorLayoutPrefs::load();

        // Poll background script builds independently of ViewportPanel::render so
        // Ctrl+S / Build Scripts always completes and hot-reloads in Code-only mode too.
        let build_poll_task = cx.spawn(async move |weak, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(100))
                    .await;
                let keep_going = weak
                    .update(cx, |this, cx| {
                        let mut changed = this.host.borrow_mut().poll_script_build();
                        if this.center_mode == CenterViewMode::Code
                            && this.host.borrow().has_pending_script_reload()
                        {
                            let _ = this.host.borrow_mut().step_frame();
                        }
                        if this.host.borrow_mut().take_ui_dirty() {
                            changed = true;
                        }
                        if changed {
                            this.notify_all(cx);
                        }
                    })
                    .is_ok();
                if !keep_going {
                    break;
                }
            }
        });

        Self {
            host,
            focus_handle,
            title_bar,
            hierarchy,
            viewport,
            script_editor,
            inspector,
            asset_browser,
            console,
            center_mode: CenterViewMode::Scene,
            bottom_tab: BottomTab::Assets,
            hierarchy_width: prefs.hierarchy_width,
            inspector_width: prefs.inspector_width,
            bottom_height: prefs.bottom_height,
            split_ratio: prefs.split_ratio,
            active_resize: None,
            _subscriptions: vec![
                sub_t, sub_h, sub_i, sub_v, sub_s, sub_a, sub_open, sub_c,
            ],
            _build_poll_task: build_poll_task,
        }
    }

    fn open_script_in_editor(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if let Err(err) = cx.update_entity(&self.script_editor, |editor, cx| {
            editor.open_file(path.clone(), None, cx)
        }) {
            log::error!("Failed to open script '{}': {err}", path.display());
            return;
        }
        if self.center_mode == CenterViewMode::Scene {
            self.center_mode = CenterViewMode::Code;
        }
        cx.notify();
    }

    fn open_pending_created_script(&mut self, cx: &mut Context<Self>) {
        let created = self.host.borrow_mut().take_last_created_script_path();
        if let Some(path) = created {
            cx.update_entity(&self.script_editor, |editor, cx| {
                editor.reload_clean_tabs(cx);
            });
            self.open_script_in_editor(path, cx);
        }
    }

    fn begin_resize(
        &mut self,
        handle: ResizeHandle,
        event: &MouseDownEvent,
        cx: &mut Context<Self>,
    ) {
        let (start_pos, start_size) = match handle {
            ResizeHandle::Hierarchy => (f32::from(event.position.x), self.hierarchy_width),
            ResizeHandle::Inspector => (f32::from(event.position.x), self.inspector_width),
            ResizeHandle::Bottom => (f32::from(event.position.y), self.bottom_height),
            ResizeHandle::CenterSplit => (f32::from(event.position.x), self.split_ratio),
        };
        self.active_resize = Some(ResizeDrag {
            handle,
            start_pos,
            start_size,
        });
        cx.stop_propagation();
        cx.notify();
    }

    fn on_resize_move(
        &mut self,
        event: &MouseMoveEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(drag) = self.active_resize else {
            return;
        };
        let win_size = window.viewport_size();
        let win_w: f32 = win_size.width.into();
        let win_h: f32 = win_size.height.into();

        match drag.handle {
            ResizeHandle::Hierarchy => {
                let delta = f32::from(event.position.x) - drag.start_pos;
                let max_w = (win_w - self.inspector_width - MIN_VIEWPORT_WIDTH - SPLITTER_THICKNESS * 2.0)
                    .clamp(MIN_HIERARCHY_WIDTH, MAX_HIERARCHY_WIDTH);
                self.hierarchy_width = (drag.start_size + delta).clamp(MIN_HIERARCHY_WIDTH, max_w);
            }
            ResizeHandle::Inspector => {
                let delta = f32::from(event.position.x) - drag.start_pos;
                let max_w = (win_w - self.hierarchy_width - MIN_VIEWPORT_WIDTH - SPLITTER_THICKNESS * 2.0)
                    .clamp(MIN_INSPECTOR_WIDTH, MAX_INSPECTOR_WIDTH);
                self.inspector_width = (drag.start_size - delta).clamp(MIN_INSPECTOR_WIDTH, max_w);
            }
            ResizeHandle::Bottom => {
                let delta = f32::from(event.position.y) - drag.start_pos;
                // Reserve space for title bar, toolbar, scene tabs, dock header, status bar, and minimum viewport.
                let chrome_h = 34.0 + 28.0 + 26.0 + 24.0 + 32.0 + SPLITTER_THICKNESS;
                let max_h = (win_h - chrome_h - MIN_VIEWPORT_HEIGHT)
                    .clamp(MIN_BOTTOM_HEIGHT, MAX_BOTTOM_HEIGHT);
                self.bottom_height = (drag.start_size - delta).clamp(MIN_BOTTOM_HEIGHT, max_h);
            }
            ResizeHandle::CenterSplit => {
                let center_w = (win_w
                    - self.hierarchy_width
                    - self.inspector_width
                    - SPLITTER_THICKNESS * 3.0)
                    .max(100.0);
                let delta = f32::from(event.position.x) - drag.start_pos;
                self.split_ratio = (drag.start_size + delta / center_w)
                    .clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
            }
        }
        cx.stop_propagation();
        cx.notify();
    }

    fn on_resize_up(&mut self, _event: &MouseUpEvent, _window: &mut Window, cx: &mut Context<Self>) {
        if self.active_resize.take().is_some() {
            EditorLayoutPrefs {
                hierarchy_width: self.hierarchy_width,
                inspector_width: self.inspector_width,
                bottom_height: self.bottom_height,
                split_ratio: self.split_ratio,
            }
            .save();
            cx.stop_propagation();
            cx.notify();
        }
    }

    fn notify_all(&self, cx: &mut Context<Self>) {
        cx.update_entity(&self.title_bar, |_, cx| cx.notify());
        cx.update_entity(&self.hierarchy, |_, cx| cx.notify());
        cx.update_entity(&self.inspector, |_, cx| cx.notify());
        cx.update_entity(&self.asset_browser, |_, cx| cx.notify());
        cx.update_entity(&self.console, |_, cx| cx.notify());
        cx.notify();
    }

    fn do_undo(&mut self, cx: &mut Context<Self>) {
        if let Err(err) = self.host.borrow_mut().undo() {
            log::error!("Undo failed: {err}");
        }
        self.notify_all(cx);
    }

    fn do_redo(&mut self, cx: &mut Context<Self>) {
        if let Err(err) = self.host.borrow_mut().redo() {
            log::error!("Redo failed: {err}");
        }
        self.notify_all(cx);
    }

    fn do_save(&mut self, cx: &mut Context<Self>) {
        let path = self.host.borrow().default_scene_path();
        if let Err(err) = self.host.borrow_mut().save_scene_to_path(&path) {
            log::error!("Save scene failed ({}): {err}", path.display());
        }
        self.notify_all(cx);
    }

    fn do_open(&mut self, cx: &mut Context<Self>) {
        if let Err(err) = self.host.borrow_mut().open_all_scenes() {
            log::error!("Open scenes failed: {err}");
        }
        self.notify_all(cx);
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, _window: &mut Window, cx: &mut Context<Self>) {
        let ks = &event.keystroke;
        let ctrl_or_cmd = ks.modifiers.control || ks.modifiers.platform;
        match ks.key.as_str() {
            "z" if ctrl_or_cmd && ks.modifiers.shift => self.do_redo(cx),
            "z" if ctrl_or_cmd => self.do_undo(cx),
            "y" if ctrl_or_cmd => self.do_redo(cx),
            "s" if ctrl_or_cmd => self.do_save(cx),
            "t" if ctrl_or_cmd => {
                if self.host.borrow().editor_mode().is_edit() {
                    if let Err(err) = self.host.borrow_mut().add_new_scene() {
                        log::error!("Add new scene failed: {err}");
                    }
                    self.notify_all(cx);
                }
            }
            "q" if !ctrl_or_cmd => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Select);
                cx.notify();
            }
            "w" if !ctrl_or_cmd => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Move);
                cx.notify();
            }
            "e" if !ctrl_or_cmd => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Rotate);
                cx.notify();
            }
            "r" if !ctrl_or_cmd => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Scale);
                cx.notify();
            }
            "f" if !ctrl_or_cmd => {
                self.host.borrow_mut().focus_selected();
                cx.notify();
            }
            "delete" | "backspace" => {
                let _ = self.host.borrow_mut().delete_selected();
                self.notify_all(cx);
            }
            _ => {}
        }
    }
}

impl Render for EditorWorkspace {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (
            stats,
            show_grid,
            can_undo,
            can_redo,
            is_dirty,
            status_text,
            gizmo_tool,
            editor_mode,
            scene_tabs,
        ) = {
            let h = self.host.borrow();
            (
                h.stats(),
                h.show_grid(),
                h.can_undo(),
                h.can_redo(),
                h.is_dirty(),
                h.last_status().map(str::to_string),
                h.gizmo_tool(),
                h.editor_mode(),
                h.scene_tabs(),
            )
        };
        let is_2d = stats.mode == ViewportMode::Mode2D;
        let is_edit = editor_mode.is_edit();

        let toolbar = div()
            .h(px(34.0))
            .w_full()
            .px(px(10.0))
            .flex()
            .items_center()
            .justify_between()
            .bg(rgb(0x1b1e25))
            .border_b_1()
            .border_color(rgb(0x2e3340))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .child(toolbar_btn(
                        "file-new",
                        "New",
                        false,
                        is_edit,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().new_scene();
                            this.notify_all(cx);
                        }),
                    ))
                    .child(toolbar_btn(
                        "file-open",
                        "Open",
                        false,
                        is_edit,
                        cx.listener(|this, _, _, cx| this.do_open(cx)),
                    ))
                    .child(toolbar_btn(
                        "file-save",
                        if is_dirty { "Save*" } else { "Save" },
                        is_dirty,
                        is_edit,
                        cx.listener(|this, _, _, cx| this.do_save(cx)),
                    ))
                    .child(div().w(px(1.0)).h(px(16.0)).bg(rgb(0x334155)))
                    .child(toolbar_btn(
                        "edit-undo",
                        "Undo",
                        false,
                        is_edit && can_undo,
                        cx.listener(|this, _, _, cx| this.do_undo(cx)),
                    ))
                    .child(toolbar_btn(
                        "edit-redo",
                        "Redo",
                        false,
                        is_edit && can_redo,
                        cx.listener(|this, _, _, cx| this.do_redo(cx)),
                    ))
                    .child(div().w(px(1.0)).h(px(16.0)).bg(rgb(0x334155)))
                    .child(toolbar_btn(
                        "tool-select",
                        "Q:Sel",
                        gizmo_tool == GizmoTool::Select,
                        is_edit,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().set_gizmo_tool(GizmoTool::Select);
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "tool-move",
                        "W:Mov",
                        gizmo_tool == GizmoTool::Move,
                        is_edit,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().set_gizmo_tool(GizmoTool::Move);
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "tool-rotate",
                        "E:Rot",
                        gizmo_tool == GizmoTool::Rotate,
                        is_edit,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().set_gizmo_tool(GizmoTool::Rotate);
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "tool-scale",
                        "R:Scl",
                        gizmo_tool == GizmoTool::Scale,
                        is_edit,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().set_gizmo_tool(GizmoTool::Scale);
                            cx.notify();
                        }),
                    ))
                    .child(div().w(px(1.0)).h(px(16.0)).bg(rgb(0x334155)))
                    .child(toolbar_btn(
                        "mode-2d-btn",
                        "2D",
                        is_2d,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().set_viewport_mode(ViewportMode::Mode2D);
                            this.notify_all(cx);
                        }),
                    ))
                    .child(toolbar_btn(
                        "mode-3d-btn",
                        "3D",
                        !is_2d,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().set_viewport_mode(ViewportMode::Mode3D);
                            this.notify_all(cx);
                        }),
                    ))
                    .child(toolbar_btn(
                        "grid-toggle-btn",
                        if show_grid { "Grid" } else { "NoGrid" },
                        show_grid,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().toggle_grid();
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "reset-cam-btn",
                        "Reset",
                        false,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().reset_camera();
                            cx.notify();
                        }),
                    ))
                    .child(div().w(px(1.0)).h(px(16.0)).bg(rgb(0x334155)))
                    .child(toolbar_btn(
                        "view-scene-btn",
                        "Scene",
                        self.center_mode == CenterViewMode::Scene,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.center_mode = CenterViewMode::Scene;
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "view-code-btn",
                        "Code",
                        self.center_mode == CenterViewMode::Code,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.center_mode = CenterViewMode::Code;
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "view-split-btn",
                        "Split",
                        self.center_mode == CenterViewMode::Split,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.center_mode = CenterViewMode::Split;
                            cx.notify();
                        }),
                    ))
                    .child(div().w(px(1.0)).h(px(16.0)).bg(rgb(0x334155)))
                    .child(toolbar_btn(
                        "new-ecs-script-btn",
                        "+ ECS Script",
                        false,
                        true,
                        cx.listener(|this, _, _, cx| {
                            if let Err(err) = this.host.borrow_mut().create_ecs_system_script() {
                                log::error!("Failed to create global ECS script: {err}");
                            } else {
                                this.open_pending_created_script(cx);
                            }
                            cx.notify();
                        }),
                    ))
                    .child({
                        let building = self.host.borrow().is_building_scripts();
                        toolbar_btn(
                            "build-scripts-btn",
                            if building {
                                "Building..."
                            } else {
                                "Build Scripts"
                            },
                            building,
                            !building,
                            cx.listener(|this, _, _, cx| {
                                let _ = this.host.borrow_mut().build_scripts();
                                cx.notify();
                            }),
                        )
                    }),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(0x9aa4b2))
                    .child(format!(
                        "{} | {}x{} | ({:.1}, {:.1}) {:.2}x | F{}",
                        stats.mode.label(),
                        stats.viewport_size.0,
                        stats.viewport_size.1,
                        stats.camera_center.x,
                        stats.camera_center.y,
                        stats.camera_zoom,
                        stats.frame_count,
                    )),
            );

        let bottom_dock_header = div()
            .h(px(26.0))
            .w_full()
            .px(px(8.0))
            .bg(rgb(0x1e212a))
            .border_t_1()
            .border_color(rgb(0x2e3340))
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .child(toolbar_btn(
                        "dock-assets",
                        "Assets",
                        self.bottom_tab == BottomTab::Assets,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.bottom_tab = BottomTab::Assets;
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "dock-console",
                        "Console",
                        self.bottom_tab == BottomTab::Console,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.bottom_tab = BottomTab::Console;
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_btn(
                        "dock-hide",
                        if self.bottom_tab == BottomTab::Hidden {
                            "Show"
                        } else {
                            "Hide"
                        },
                        false,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.bottom_tab = if this.bottom_tab == BottomTab::Hidden {
                                BottomTab::Assets
                            } else {
                                BottomTab::Hidden
                            };
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(0x64748b))
                    .child(format!("Sink: {}", stats.sink_name)),
            );

        let mut bottom_section = div()
            .w_full()
            .flex_shrink_0()
            .bg(rgb(0x191c23))
            .flex()
            .flex_col();

        if self.bottom_tab != BottomTab::Hidden {
            let active_bottom = self
                .active_resize
                .is_some_and(|d| d.handle == ResizeHandle::Bottom);
            bottom_section = bottom_section.child(
                div()
                    .id("splitter-bottom")
                    .w_full()
                    .h(px(SPLITTER_THICKNESS))
                    .flex_shrink_0()
                    .cursor(CursorStyle::ResizeUpDown)
                    .bg(if active_bottom {
                        rgb(0x3b82f6)
                    } else {
                        rgb(0x15171c)
                    })
                    .hover(|s| s.bg(rgb(0x3b82f6)))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, event, _, cx| {
                            this.begin_resize(ResizeHandle::Bottom, event, cx);
                        }),
                    ),
            );
        }

        bottom_section = bottom_section.child(bottom_dock_header);

        match self.bottom_tab {
            BottomTab::Assets => {
                bottom_section = bottom_section.child(
                    div()
                        .h(px(self.bottom_height))
                        .w_full()
                        .overflow_hidden()
                        .child(self.asset_browser.clone()),
                );
            }
            BottomTab::Console => {
                bottom_section = bottom_section.child(
                    div()
                        .h(px(self.bottom_height))
                        .w_full()
                        .overflow_hidden()
                        .child(self.console.clone()),
                );
            }
            BottomTab::Hidden => {}
        }

        let status_bar = div()
            .h(px(24.0))
            .w_full()
            .px(px(10.0))
            .flex()
            .items_center()
            .justify_between()
            .bg(rgb(0x181a20))
            .border_t_1()
            .border_color(rgb(0x2e3340))
            .text_xs()
            .text_color(rgb(0x94a3b8))
            .child(
                "LMB: Pick/Gizmo | RMB/MMB: Pan | Scroll: Zoom | Q/W/E/R: Tools | F: Focus | Ctrl+Z/Y/S",
            )
            .child(
                div()
                    .text_color(rgb(0xcbd5e1))
                    .child(status_text.unwrap_or_default()),
            );

        let active_hierarchy = self
            .active_resize
            .is_some_and(|d| d.handle == ResizeHandle::Hierarchy);
        let active_inspector = self
            .active_resize
            .is_some_and(|d| d.handle == ResizeHandle::Inspector);

        let mut root = div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(0x15171c))
            .text_color(rgb(0xe5e9f0))
            .on_mouse_move(cx.listener(Self::on_resize_move))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_resize_up))
            .on_mouse_up_out(MouseButton::Left, cx.listener(Self::on_resize_up));

        if let Some(drag) = self.active_resize {
            root = root.cursor(match drag.handle {
                ResizeHandle::Hierarchy
                | ResizeHandle::Inspector
                | ResizeHandle::CenterSplit => CursorStyle::ResizeLeftRight,
                ResizeHandle::Bottom => CursorStyle::ResizeUpDown,
            });
        }

        let tab_count = scene_tabs.len();
        let mut scene_tab_bar = div()
            .h(px(28.0))
            .w_full()
            .px(px(8.0))
            .flex()
            .items_center()
            .gap(px(4.0))
            .bg(rgb(0x161920))
            .border_b_1()
            .border_color(rgb(0x2e3340));

        for (idx, tab) in scene_tabs.into_iter().enumerate() {
            let scene_id = tab.scene_id;
            let tab_label = if tab.is_dirty {
                format!("{}*", tab.title)
            } else {
                tab.title
            };
            let bg = if tab.is_active {
                rgb(0x252b37)
            } else {
                rgb(0x1b1f28)
            };
            let fg = if tab.is_active {
                rgb(0xffffff)
            } else {
                rgb(0x94a3b8)
            };
            let border = if tab.is_active {
                rgb(0x3b82f6)
            } else {
                rgb(0x2a303d)
            };

            let mut tab_el = div()
                .id(("scene-tab", idx))
                .h(px(22.0))
                .px(px(8.0))
                .rounded(px(4.0))
                .bg(bg)
                .border_1()
                .border_color(border)
                .flex()
                .items_center()
                .gap(px(6.0))
                .text_xs()
                .text_color(fg)
                .child(
                    div()
                        .px(px(4.0))
                        .py(px(1.0))
                        .rounded(px(3.0))
                        .bg(rgb(0x1e293b))
                        .text_color(rgb(0x60a5fa))
                        .child(format!("L{}", tab.layer_slot)),
                )
                .child(tab_label);

            if is_edit {
                tab_el = tab_el
                    .cursor_pointer()
                    .hover(|s| s.bg(rgb(0x2d3545)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if let Err(err) = this.host.borrow_mut().switch_to_scene(scene_id) {
                            log::error!("Switch scene failed: {err}");
                        }
                        this.notify_all(cx);
                    }));
            }

            if tab_count > 1 && is_edit {
                tab_el = tab_el.child(
                    div()
                        .id(("scene-tab-close", idx))
                        .px(px(3.0))
                        .rounded(px(2.0))
                        .cursor_pointer()
                        .text_color(rgb(0x94a3b8))
                        .hover(|s| s.bg(rgb(0x5c242b)).text_color(rgb(0xfecdd3)))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            if let Err(err) = this.host.borrow_mut().close_scene(scene_id) {
                                log::error!("Close scene failed: {err}");
                            }
                            this.notify_all(cx);
                        }))
                        .child("×"),
                );
            }

            scene_tab_bar = scene_tab_bar.child(tab_el);
        }

        scene_tab_bar = scene_tab_bar.child(toolbar_btn(
            "scene-tab-add",
            "+ New Scene",
            false,
            is_edit,
            cx.listener(|this, _, _, cx| {
                if let Err(err) = this.host.borrow_mut().add_new_scene() {
                    log::error!("Add new scene failed: {err}");
                }
                this.notify_all(cx);
            }),
        ));

        root.child(self.title_bar.clone()).child(
            div()
                .track_focus(&self.focus_handle)
                .on_key_down(cx.listener(Self::on_key_down))
                .flex_1()
                .min_h_0()
                .w_full()
                .flex()
                .flex_col()
                .child(toolbar)
                .child(scene_tab_bar)
                .child(
                    div()
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .flex()
                        .flex_row()
                        .overflow_hidden()
                        .child(
                            div()
                                .w(px(self.hierarchy_width))
                                .h_full()
                                .flex_shrink_0()
                                .overflow_hidden()
                                .child(self.hierarchy.clone()),
                        )
                        .child(
                            div()
                                .id("splitter-hierarchy")
                                .w(px(SPLITTER_THICKNESS))
                                .h_full()
                                .flex_shrink_0()
                                .cursor(CursorStyle::ResizeLeftRight)
                                .bg(if active_hierarchy {
                                    rgb(0x3b82f6)
                                } else {
                                    rgb(0x15171c)
                                })
                                .hover(|s| s.bg(rgb(0x3b82f6)))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, event, _, cx| {
                                        this.begin_resize(ResizeHandle::Hierarchy, event, cx);
                                    }),
                                ),
                        )
                        .child({
                            let active_split = self
                                .active_resize
                                .is_some_and(|d| d.handle == ResizeHandle::CenterSplit);
                            match self.center_mode {
                                CenterViewMode::Scene => div()
                                    .flex_1()
                                    .min_w_0()
                                    .h_full()
                                    .overflow_hidden()
                                    .child(self.viewport.clone()),
                                CenterViewMode::Code => div()
                                    .flex_1()
                                    .min_w_0()
                                    .h_full()
                                    .overflow_hidden()
                                    .child(self.script_editor.clone()),
                                CenterViewMode::Split => {
                                    let left_pct = self.split_ratio;
                                    let right_pct = 1.0 - self.split_ratio;
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .h_full()
                                        .flex()
                                        .flex_row()
                                        .overflow_hidden()
                                        .child(
                                            div()
                                                .flex_grow()
                                                .flex_shrink()
                                                .flex_basis(gpui::relative(left_pct))
                                                .min_w_0()
                                                .h_full()
                                                .overflow_hidden()
                                                .child(self.viewport.clone()),
                                        )
                                        .child(
                                            div()
                                                .id("splitter-center-split")
                                                .w(px(SPLITTER_THICKNESS))
                                                .h_full()
                                                .flex_shrink_0()
                                                .cursor(CursorStyle::ResizeLeftRight)
                                                .bg(if active_split {
                                                    rgb(0x3b82f6)
                                                } else {
                                                    rgb(0x15171c)
                                                })
                                                .hover(|s| s.bg(rgb(0x3b82f6)))
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(|this, event, _, cx| {
                                                        this.begin_resize(
                                                            ResizeHandle::CenterSplit,
                                                            event,
                                                            cx,
                                                        );
                                                    }),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .flex_grow()
                                                .flex_shrink()
                                                .flex_basis(gpui::relative(right_pct))
                                                .min_w_0()
                                                .h_full()
                                                .overflow_hidden()
                                                .child(self.script_editor.clone()),
                                        )
                                }
                            }
                        })
                        .child(
                            div()
                                .id("splitter-inspector")
                                .w(px(SPLITTER_THICKNESS))
                                .h_full()
                                .flex_shrink_0()
                                .cursor(CursorStyle::ResizeLeftRight)
                                .bg(if active_inspector {
                                    rgb(0x3b82f6)
                                } else {
                                    rgb(0x15171c)
                                })
                                .hover(|s| s.bg(rgb(0x3b82f6)))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, event, _, cx| {
                                        this.begin_resize(ResizeHandle::Inspector, event, cx);
                                    }),
                                ),
                        )
                        .child(
                            div()
                                .w(px(self.inspector_width))
                                .h_full()
                                .flex_shrink_0()
                                .overflow_hidden()
                                .child(self.inspector.clone()),
                        ),
                )
                .child(bottom_section)
                .child(status_bar),
        )
    }
}

fn toolbar_btn(
    id: &'static str,
    label: &'static str,
    active: bool,
    enabled: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let mut el = div()
        .id(id)
        .px(px(6.0))
        .py(px(3.0))
        .rounded(px(4.0))
        .text_xs()
        .bg(if !enabled {
            rgb(0x1e2129)
        } else if active {
            rgb(0x3b82f6)
        } else {
            rgb(0x2b303b)
        })
        .text_color(if !enabled {
            rgb(0x475569)
        } else if active {
            rgb(0xffffff)
        } else {
            rgb(0xd8dee9)
        });
    if enabled {
        el = el.cursor_pointer().on_click(on_click);
    }
    el.child(label)
}
