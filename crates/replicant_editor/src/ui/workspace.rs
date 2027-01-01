//! Root GPUI workspace layout: top toolbar (File, Undo/Redo, Gizmo tools, PIE controls,
//! 2D/3D toggle), Hierarchy panel, central ViewportPanel, Inspector panel, and status bar.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant};

use gpui::prelude::FluentBuilder;
use gpui::{
    App, AppContext, ClipboardItem, ClipboardKind, Context, CursorStyle, Div, Entity, FocusHandle,
    FontWeight, InteractiveElement, IntoElement, KeyDownEvent, MouseButton, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent, ParentElement, PathPromptOptions, Render,
    StatefulInteractiveElement, Styled, Subscription, Task, Window, div, img, px, relative, rgb,
    rgba, svg,
};

use cerberus::ecs::Entity as EcsEntity;
use replicant::SceneId;
use replicant_project::AssetBundleMode;
use replicant_publish::{PublishOptions, PublishProgress, PublishStage};

use crate::commands::EntityPreset;
use crate::editor::{DocumentSymbolItem, filter_document_symbols, parse_symbol_item_id};
use crate::host::{EditorMode, EngineHost};
use crate::project::{
    DebugGizmoCategory, DebugGizmoMode, EditorLayoutPrefs, EditorSession, LoadedProject,
    MAX_BOTTOM_HEIGHT, MAX_HIERARCHY_WIDTH, MAX_INSPECTOR_WIDTH, MAX_SPLIT_RATIO,
    MIN_BOTTOM_HEIGHT, MIN_HIERARCHY_WIDTH, MIN_INSPECTOR_WIDTH, MIN_SPLIT_RATIO, ProjectSession,
    ProjectTemplate, default_projects_parent_dir, sanitize_project_dir_name,
};
use crate::ui::assets::{
    ICON_ASSETS, ICON_CODE, ICON_CONSOLE, ICON_GIZMOS, ICON_GRID, ICON_HIERARCHY, ICON_INPUT,
    ICON_INSPECTOR, ICON_LOCAL, ICON_MODE_2D, ICON_MODE_3D, ICON_MOVE, ICON_REPLICANT_LOGO,
    ICON_ROTATE, ICON_SCALE, ICON_SCENE, ICON_SELECT, ICON_SIZE, ICON_SLIDERS, ICON_SPLIT,
    ICON_WORLD,
};
use crate::ui::cursor::{CursorBlink, render_block_cursor};
use crate::ui::inline_text_input::{InlineInputAction, InlineTextInput};
use crate::ui::quick_input::command_registry::{CommandContext, filter_commands};
use crate::ui::quick_input::file_index::{
    WorkspaceFileEntry, WorkspaceFileKind, filter_workspace_files, normalize_rel_path,
    parse_file_query, parse_line_col, scan_workspace_files,
};
use crate::ui::window_controls::TITLE_BAR_HEIGHT;
use crate::ui::title_bar::{
    FILE_MENU_WIDTH, MENU_BAR_GAP, REPLICANT_MENU_WIDTH, SCENE_MENU_WIDTH, VIEW_MENU_WIDTH,
};
use crate::ui::{
    ActionMapEditorPanel, AssetBrowserPanel, AudioMixerPanel, ConsolePanel, EditorChanged,
    HierarchyContextMenuRequest, HierarchyPanel, InspectorPanel, OpenInputMapFile, OpenScriptFile,
    OpenSoundCueFile, OpenSvgAnimFile, QuickInputEvent, QuickInputMode, QuickInputPanel,
    QuickPickBadge, QuickPickItem, QuickPickRow, ScriptEditorPanel, ScriptFileRenamed,
    ScriptsContextMenuRequest, SoundCueAssetsSaved, SoundCueEditorPanel, SvgAnimAssetsSaved,
    SvgAnimStudioPanel,
    SvgComponentInspectorPanel, SvgComponentsPanel, SvgDopesheetPanel,
    TitleBar, TitleBarAction, TopMenu, ViewportPanel,
};
use crate::viewport::{GizmoSpace, GizmoTool, ViewportMode};

const MIN_VIEWPORT_WIDTH: f32 = 200.0;
const MIN_VIEWPORT_HEIGHT: f32 = 160.0;
const SPLITTER_THICKNESS: f32 = 5.0;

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
    InputMap,
    SvgAnim,
    SoundCue,
}

impl CenterViewMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Scene => "scene",
            Self::Code => "code",
            Self::Split => "split",
            Self::InputMap => "input_map",
            Self::SvgAnim => "svg_anim",
            Self::SoundCue => "sound_cue",
        }
    }

    fn from_str_lossy(s: &str) -> Self {
        match s {
            "code" => Self::Code,
            "split" => Self::Split,
            "input_map" => Self::InputMap,
            "svg_anim" => Self::SvgAnim,
            "sound_cue" => Self::SoundCue,
            _ => Self::Scene,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeftDockPanel {
    Hierarchy,
    SvgComponents,
}

impl LeftDockPanel {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Hierarchy => "hierarchy",
            Self::SvgComponents => "svg_components",
        }
    }

    fn from_option_str(s: Option<&str>) -> Option<Self> {
        match s {
            Some("hierarchy") => Some(Self::Hierarchy),
            Some("svg_components") => Some(Self::SvgComponents),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BottomDockPanel {
    Assets,
    Console,
    AudioMixer,
    Dopesheet,
}

impl BottomDockPanel {
    const fn option_as_str(panel: Option<Self>) -> &'static str {
        match panel {
            Some(Self::Assets) => "assets",
            Some(Self::Console) => "console",
            Some(Self::AudioMixer) => "audio_mixer",
            Some(Self::Dopesheet) => "dopesheet",
            None => "hidden",
        }
    }

    fn from_str_lossy(s: &str) -> Option<Self> {
        match s {
            "console" => Some(Self::Console),
            "audio_mixer" => Some(Self::AudioMixer),
            "dopesheet" => Some(Self::Dopesheet),
            "hidden" => None,
            _ => Some(Self::Assets),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RightDockPanel {
    Inspector,
    ComponentInspector,
}

impl RightDockPanel {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Inspector => "inspector",
            Self::ComponentInspector => "component_inspector",
        }
    }

    fn from_option_str(s: Option<&str>) -> Option<Self> {
        match s {
            Some("inspector") => Some(Self::Inspector),
            Some("component_inspector") => Some(Self::ComponentInspector),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ActiveMenu {
    #[default]
    None,
    MenuBar(TopMenu),
    ProjectSwitcher,
    PlayConfig,
    DebugGizmos,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum DebugGizmoTab {
    #[default]
    Shared,
    Edit,
    Play,
}

#[derive(Debug, Clone)]
struct PublishModalState {
    output_dir: PathBuf,
    bundle_mode: AssetBundleMode,
    dev_profile: bool,
    macos_app_bundle: bool,
    signed_macos_app: bool,
    error: Option<String>,
}

#[derive(Debug, Clone)]
struct NewProjectModalState {
    name: String,
    parent_dir: PathBuf,
    template: ProjectTemplate,
    error: Option<String>,
}

#[derive(Debug, Clone)]
struct DeleteProjectModalState {
    name: String,
    path: PathBuf,
    error: Option<String>,
}

/// Root GPUI view for the Replicant Editor window.
struct SceneRenameState {
    scene_id: SceneId,
    input: InlineTextInput,
    error: Option<String>,
}

pub struct EditorWorkspace {
    host: Rc<RefCell<EngineHost>>,
    session: EditorSession,
    focus_handle: FocusHandle,
    modal_focus_handle: FocusHandle,
    scene_rename_focus_handle: FocusHandle,
    scene_rename_state: Option<SceneRenameState>,
    title_bar: Entity<TitleBar>,
    hierarchy: Entity<HierarchyPanel>,
    viewport: Entity<ViewportPanel>,
    script_editor: Entity<ScriptEditorPanel>,
    action_map_editor: Entity<ActionMapEditorPanel>,
    sound_cue_editor: Entity<SoundCueEditorPanel>,
    svg_anim_studio: Entity<SvgAnimStudioPanel>,
    svg_components: Entity<SvgComponentsPanel>,
    svg_component_inspector: Entity<SvgComponentInspectorPanel>,
    svg_dopesheet: Entity<SvgDopesheetPanel>,
    inspector: Entity<InspectorPanel>,
    asset_browser: Entity<AssetBrowserPanel>,
    console: Entity<ConsolePanel>,
    audio_mixer: Entity<AudioMixerPanel>,
    quick_input: Entity<QuickInputPanel>,
    quick_input_prev_focus: Option<FocusHandle>,
    pending_restore_focus: Option<FocusHandle>,
    workspace_files: Vec<WorkspaceFileEntry>,
    workspace_files_indexed_at: Option<Instant>,
    workspace_files_scanning: bool,
    recent_files: Vec<String>,
    _file_index_task: Option<Task<()>>,
    active_symbols: Vec<DocumentSymbolItem>,
    active_symbols_path: Option<PathBuf>,
    symbol_preview_origin: Option<(PathBuf, usize)>,
    center_mode: CenterViewMode,
    left_panel: Option<LeftDockPanel>,
    bottom_panel: Option<BottomDockPanel>,
    right_panel: Option<RightDockPanel>,
    saved_non_anim_docks: Option<(
        Option<LeftDockPanel>,
        Option<BottomDockPanel>,
        Option<RightDockPanel>,
    )>,
    hierarchy_width: f32,
    inspector_width: f32,
    bottom_height: f32,
    split_ratio: f32,
    active_resize: Option<ResizeDrag>,
    active_menu: ActiveMenu,
    debug_gizmo_tab: DebugGizmoTab,
    hierarchy_context_menu: Option<HierarchyContextMenuRequest>,
    scripts_context_menu: Option<ScriptsContextMenuRequest>,
    new_project_modal: Option<NewProjectModalState>,
    modal_cursor_blink: CursorBlink,
    delete_project_modal: Option<DeleteProjectModalState>,
    publish_modal: Option<PublishModalState>,
    project_error: Option<String>,
    last_asset_loading: bool,
    last_audio_preview_active: bool,
    last_publish_progress: Option<PublishProgress>,
    _subscriptions: Vec<Subscription>,
    _build_poll_task: Task<()>,
}

impl EditorWorkspace {
    pub fn new(host: Rc<RefCell<EngineHost>>, cx: &mut Context<Self>) -> Self {
        let session = EditorSession::load();
        Self::new_with_session(host, session, None, None, cx)
    }

    pub fn new_with_session(
        host: Rc<RefCell<EngineHost>>,
        session: EditorSession,
        initial_project_session: Option<ProjectSession>,
        startup_error: Option<String>,
        cx: &mut Context<Self>,
    ) -> Self {
        let focus_handle = cx.focus_handle();
        let modal_focus_handle = cx.focus_handle();
        let scene_rename_focus_handle = cx.focus_handle();
        let title_bar = cx.new(|_cx| TitleBar::new(Rc::clone(&host)));
        let hierarchy = cx.new(|_cx| HierarchyPanel::new(Rc::clone(&host)));
        let viewport = cx.new(|cx| ViewportPanel::new(Rc::clone(&host), cx));
        let script_editor = cx.new(|cx| {
            let mut panel = ScriptEditorPanel::new(Rc::clone(&host), cx);
            panel.set_format_on_save(session.format_on_save);
            panel
        });
        let action_map_editor = cx.new(|cx| ActionMapEditorPanel::new(Rc::clone(&host), cx));
        let sound_cue_editor = cx.new(|cx| SoundCueEditorPanel::new(Rc::clone(&host), cx));
        let svg_anim_studio = cx.new(|_| {
            let mut studio = SvgAnimStudioPanel::empty();
            studio.set_embedded_docks(true);
            studio
        });
        let svg_components = cx.new(|cx| SvgComponentsPanel::new(svg_anim_studio.clone(), cx));
        let svg_component_inspector =
            cx.new(|cx| SvgComponentInspectorPanel::new(svg_anim_studio.clone(), cx));
        let svg_dopesheet = cx.new(|cx| SvgDopesheetPanel::new(svg_anim_studio.clone(), cx));
        let inspector = cx.new(|cx| InspectorPanel::new(Rc::clone(&host), cx));
        let asset_browser = cx.new(|cx| AssetBrowserPanel::new(Rc::clone(&host), cx));
        let console = cx.new(|cx| ConsolePanel::new(Rc::clone(&host), cx));
        let audio_mixer = cx.new(|cx| AudioMixerPanel::new(Rc::clone(&host), cx));
        let quick_input = cx.new(QuickInputPanel::new);

        let sub_t = cx.subscribe(&title_bar, |this, _, _: &EditorChanged, cx| {
            this.notify_all(cx);
        });
        let sub_ta = cx.subscribe(&title_bar, |this, _, action: &TitleBarAction, cx| {
            let next = match action {
                TitleBarAction::ToggleMenuBar => {
                    if matches!(this.active_menu, ActiveMenu::MenuBar(_)) {
                        ActiveMenu::None
                    } else {
                        ActiveMenu::MenuBar(TopMenu::Replicant)
                    }
                }
                TitleBarAction::ClickTopMenu(menu) => {
                    if this.active_menu == ActiveMenu::MenuBar(*menu) {
                        ActiveMenu::None
                    } else {
                        ActiveMenu::MenuBar(*menu)
                    }
                }
                TitleBarAction::HoverTopMenu(menu) => {
                    if matches!(this.active_menu, ActiveMenu::MenuBar(_)) {
                        ActiveMenu::MenuBar(*menu)
                    } else {
                        return;
                    }
                }
                TitleBarAction::ToggleProjectSwitcher => {
                    if this.active_menu == ActiveMenu::ProjectSwitcher {
                        ActiveMenu::None
                    } else {
                        ActiveMenu::ProjectSwitcher
                    }
                }
                TitleBarAction::TogglePlayConfig => {
                    if this.active_menu == ActiveMenu::PlayConfig {
                        ActiveMenu::None
                    } else {
                        ActiveMenu::PlayConfig
                    }
                }
            };
            this.set_active_menu(next, cx);
        });
        let sub_h = cx.subscribe(&hierarchy, |this, _, _: &EditorChanged, cx| {
            this.notify_all(cx);
        });
        let sub_h_ctx = cx.subscribe(
            &hierarchy,
            |this, _, req: &HierarchyContextMenuRequest, cx| {
                this.close_menus(cx);
                this.hierarchy_context_menu = Some(req.clone());
                cx.notify();
            },
        );
        let sub_a_ctx = cx.subscribe(
            &asset_browser,
            |this, _, req: &ScriptsContextMenuRequest, cx| {
                this.close_menus(cx);
                this.scripts_context_menu = Some(*req);
                cx.notify();
            },
        );
        let sub_i = cx.subscribe(&inspector, |this, _, _: &EditorChanged, cx| {
            this.open_pending_created_script(cx);
            this.notify_all(cx);
        });
        let sub_v = cx.subscribe(&viewport, |this, _, _: &EditorChanged, cx| {
            this.notify_all(cx);
        });
        let sub_s = cx.subscribe(&script_editor, |this, _, _: &EditorChanged, cx| {
            let format_on_save = this.script_editor.read(cx).format_on_save();
            if this.session.format_on_save != format_on_save {
                this.session.format_on_save = format_on_save;
                this.session.save();
            }
            // If Quick Input is open in Symbols mode and LSP just delivered richer symbols,
            // refresh the list live.
            if this.quick_input.read(cx).is_open() {
                let parsed = this.quick_input.read(cx).parsed();
                if let QuickInputMode::Symbols { group_by_category } = parsed.mode {
                    let query = parsed.query.to_string();
                    if let Some(lsp_syms) =
                        this.script_editor.read(cx).cached_lsp_symbols_for_active()
                    {
                        this.active_symbols = lsp_syms;
                        let rows = filter_document_symbols(
                            &query,
                            group_by_category,
                            &this.active_symbols,
                        );
                        cx.update_entity(&this.quick_input, |qi, cx| {
                            qi.set_rows(rows, Some("No matching symbols".to_string()), cx);
                        });
                    }
                }
            }
            this.save_active_project_session(cx);
            this.notify_all(cx);
        });
        let sub_a = cx.subscribe(&asset_browser, |this, _, _: &EditorChanged, cx| {
            this.save_active_project_session(cx);
            this.notify_all(cx);
        });
        let sub_open = cx.subscribe(&asset_browser, |this, _, event: &OpenScriptFile, cx| {
            this.open_script_in_editor(event.0.clone(), cx);
        });
        let sub_open_inp = cx.subscribe(&asset_browser, |this, _, event: &OpenInputMapFile, cx| {
            let path = event.0.clone();
            let res = cx.update_entity(&this.action_map_editor, |ed, cx| ed.open_file(&path, cx));
            if let Err(err) = res {
                log::error!("Failed to open input map '{}': {err}", path.display());
            } else {
                this.set_center_mode(CenterViewMode::InputMap, cx);
                this.save_active_project_session(cx);
                this.notify_all(cx);
            }
        });
        let sub_open_cue = cx.subscribe(&asset_browser, |this, _, event: &OpenSoundCueFile, cx| {
            let path = event.0.clone();
            let res = cx.update_entity(&this.sound_cue_editor, |ed, cx| ed.open_file(&path, cx));
            if let Err(err) = res {
                log::error!("Failed to open sound cue '{}': {err}", path.display());
            } else {
                this.set_center_mode(CenterViewMode::SoundCue, cx);
                this.save_active_project_session(cx);
                this.notify_all(cx);
            }
        });
        let sub_save_cue =
            cx.subscribe(&sound_cue_editor, |this, _, event: &SoundCueAssetsSaved, cx| {
                let reloaded = this.host.borrow_mut().notify_asset_files_changed(&event.0);
                if reloaded > 0 {
                    log::info!(
                        "Hot-reloaded {reloaded} SoundCue asset(s) after saving in Sound Cue Editor"
                    );
                }
                this.refresh_workspace_files(cx);
                this.notify_all(cx);
            });
        let sub_cue = cx.subscribe(&sound_cue_editor, |this, _, _: &EditorChanged, cx| {
            this.notify_all(cx);
        });
        let sub_open_svg = cx.subscribe(&asset_browser, |this, _, event: &OpenSvgAnimFile, cx| {
            let path = event.0.clone();
            let res = cx.update_entity(&this.svg_anim_studio, |ed, cx| ed.open_file(&path, cx));
            if let Err(err) = res {
                log::error!("Failed to open SVG animation '{}': {err}", path.display());
            } else {
                this.set_center_mode(CenterViewMode::SvgAnim, cx);
                this.save_active_project_session(cx);
                this.notify_all(cx);
            }
        });
        let sub_save_svg =
            cx.subscribe(&svg_anim_studio, |this, _, event: &SvgAnimAssetsSaved, cx| {
                let reloaded = this.host.borrow_mut().notify_asset_files_changed(&event.0);
                if reloaded > 0 {
                    log::info!(
                        "Hot-reloaded {reloaded} SVG animation asset(s) after saving in Animation Studio"
                    );
                }
                this.refresh_workspace_files(cx);
                this.notify_all(cx);
            });
        let sub_ren_a = cx.subscribe(&asset_browser, |this, _, ev: &ScriptFileRenamed, cx| {
            let old_path = ev.old_path.clone();
            let new_path = ev.new_path.clone();
            cx.update_entity(&this.script_editor, |ed, cx| {
                ed.handle_file_renamed(&old_path, &new_path, cx);
            });
            this.refresh_workspace_files(cx);
            this.save_active_project_session(cx);
            this.notify_all(cx);
        });
        let sub_ren_s = cx.subscribe(&script_editor, |this, _, _: &ScriptFileRenamed, cx| {
            this.refresh_workspace_files(cx);
            this.save_active_project_session(cx);
            this.notify_all(cx);
        });
        let sub_inp = cx.subscribe(&action_map_editor, |this, _, _: &EditorChanged, cx| {
            this.refresh_workspace_files(cx);
            this.notify_all(cx);
        });
        let sub_c = cx.subscribe(&console, |this, _, _: &EditorChanged, cx| {
            this.notify_all(cx);
        });
        let sub_qi = cx.subscribe(&quick_input, |this, _, event: &QuickInputEvent, cx| {
            match event {
                QuickInputEvent::QueryChanged { mode, query, .. } => {
                    this.handle_quick_input_query(*mode, query, cx);
                }
                QuickInputEvent::ActiveItemChanged { item_id } => {
                    this.handle_quick_input_active_item_changed(item_id.as_deref(), cx);
                }
                QuickInputEvent::Accepted {
                    mode,
                    query,
                    item_id,
                } => {
                    this.handle_quick_input_accept(*mode, query, item_id.as_deref(), cx);
                }
                QuickInputEvent::Dismissed => {
                    this.restore_symbol_preview_origin(cx);
                    this.active_symbols.clear();
                    this.active_symbols_path = None;
                    this.schedule_restore_focus_after_quick_input(cx);
                }
            }
        });

        let prefs = session.layout.clamped();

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
                        if this.host.borrow_mut().poll_publish_job() {
                            changed = true;
                        }
                        let needs_poll_step = {
                            let h = this.host.borrow();
                            h.is_audio_preview_active()
                                || (!matches!(
                                    this.center_mode,
                                    CenterViewMode::Scene | CenterViewMode::Split
                                ) && (h.has_pending_script_reload() || h.is_assets_loading()))
                        };
                        if needs_poll_step {
                            let _ = this.host.borrow_mut().step_frame();
                        }
                        if this.host.borrow_mut().take_ui_dirty() {
                            changed = true;
                        }
                        let asset_loading = this.host.borrow().is_assets_loading();
                        if asset_loading || this.last_asset_loading {
                            this.last_asset_loading = asset_loading;
                            changed = true;
                        }
                        let audio_preview_active = this.host.borrow().is_audio_preview_active();
                        if audio_preview_active != this.last_audio_preview_active {
                            this.last_audio_preview_active = audio_preview_active;
                            changed = true;
                        }
                        let publish_progress = this.host.borrow().publish_progress();
                        if publish_progress != this.last_publish_progress {
                            this.last_publish_progress = publish_progress;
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

        let mut ws = Self {
            host,
            session,
            focus_handle,
            modal_focus_handle,
            scene_rename_focus_handle,
            scene_rename_state: None,
            title_bar,
            hierarchy,
            viewport,
            script_editor,
            action_map_editor,
            sound_cue_editor,
            svg_anim_studio,
            svg_components,
            svg_component_inspector,
            svg_dopesheet,
            inspector,
            asset_browser,
            console,
            audio_mixer,
            quick_input,
            quick_input_prev_focus: None,
            pending_restore_focus: None,
            workspace_files: Vec::new(),
            workspace_files_indexed_at: None,
            workspace_files_scanning: false,
            recent_files: Vec::new(),
            _file_index_task: None,
            active_symbols: Vec::new(),
            active_symbols_path: None,
            symbol_preview_origin: None,
            center_mode: CenterViewMode::Scene,
            left_panel: Some(LeftDockPanel::Hierarchy),
            bottom_panel: Some(BottomDockPanel::Assets),
            right_panel: Some(RightDockPanel::Inspector),
            saved_non_anim_docks: None,
            hierarchy_width: prefs.hierarchy_width,
            inspector_width: prefs.inspector_width,
            bottom_height: prefs.bottom_height,
            split_ratio: prefs.split_ratio,
            active_resize: None,
            active_menu: ActiveMenu::None,
            debug_gizmo_tab: DebugGizmoTab::Shared,
            hierarchy_context_menu: None,
            scripts_context_menu: None,
            new_project_modal: None,
            modal_cursor_blink: CursorBlink::new(),
            delete_project_modal: None,
            publish_modal: None,
            project_error: startup_error,
            last_asset_loading: false,
            last_audio_preview_active: false,
            last_publish_progress: None,
            _subscriptions: vec![
                sub_t,
                sub_ta,
                sub_h,
                sub_h_ctx,
                sub_i,
                sub_v,
                sub_s,
                sub_a,
                sub_a_ctx,
                sub_open,
                sub_open_inp,
                sub_open_cue,
                sub_save_cue,
                sub_cue,
                sub_open_svg,
                sub_save_svg,
                sub_ren_a,
                sub_ren_s,
                sub_inp,
                sub_c,
                sub_qi,
            ],
            _build_poll_task: build_poll_task,
        };

        if let Some(ps) = initial_project_session {
            ws.apply_project_session(&ps, cx);
        }
        ws.host
            .borrow_mut()
            .set_debug_gizmo_prefs(ws.session.debug_gizmos);
        if ws.host.borrow().has_active_project() {
            ws.refresh_workspace_files(cx);
        }

        ws
    }

    fn prune_missing_recents(&mut self) {
        if self.session.prune_missing_projects() {
            self.session.save();
        }
    }

    fn set_active_menu(&mut self, menu: ActiveMenu, cx: &mut Context<Self>) {
        if menu != ActiveMenu::None {
            self.prune_missing_recents();
            self.hierarchy_context_menu = None;
            self.scripts_context_menu = None;
        }
        self.active_menu = menu;
        let active_top_menu = match menu {
            ActiveMenu::MenuBar(top) => Some(top),
            _ => None,
        };
        let switcher_open = menu == ActiveMenu::ProjectSwitcher;
        let play_config_open = menu == ActiveMenu::PlayConfig;
        cx.update_entity(&self.title_bar, |bar, cx| {
            bar.set_menu_states(active_top_menu, switcher_open, play_config_open, cx);
        });
        cx.notify();
    }

    fn close_menus(&mut self, cx: &mut Context<Self>) {
        let had_ctx = self.hierarchy_context_menu.take().is_some()
            | self.scripts_context_menu.take().is_some();
        if self.active_menu != ActiveMenu::None {
            self.set_active_menu(ActiveMenu::None, cx);
        } else if had_ctx {
            cx.notify();
        }
    }

    fn spawn_entity_from_hierarchy_menu(
        &mut self,
        preset: EntityPreset,
        parent: Option<EcsEntity>,
        cx: &mut Context<Self>,
    ) {
        self.hierarchy_context_menu = None;
        match self.host.borrow_mut().spawn_preset(preset, parent) {
            Ok(_) => {
                if let Some(parent_entity) = parent {
                    cx.update_entity(&self.hierarchy, |panel, cx| {
                        panel.expand_entity(parent_entity, cx);
                    });
                }
            }
            Err(err) => {
                log::error!("Failed to spawn preset {preset:?}: {err}");
            }
        }
        self.notify_all(cx);
    }

    fn sync_debug_gizmos_session(&mut self) {
        let prefs = self.host.borrow().debug_gizmo_prefs();
        self.session.debug_gizmos = prefs;
        self.session.show_colliders_in_play = prefs.resolve(DebugGizmoMode::Play).colliders;
        self.session.save();
    }

    fn toggle_debug_gizmo_in_active_mode(
        &mut self,
        category: DebugGizmoCategory,
        cx: &mut Context<Self>,
    ) {
        {
            let mut h = self.host.borrow_mut();
            let mode = if h.editor_mode().is_playing_or_paused() {
                DebugGizmoMode::Play
            } else {
                DebugGizmoMode::Edit
            };
            let current = h.debug_gizmo_prefs().resolve_raw(mode, category);
            h.set_debug_gizmo_override(mode, category, Some(!current));
        }
        self.sync_debug_gizmos_session();
        self.notify_all(cx);
    }

    fn toggle_play_colliders(&mut self, cx: &mut Context<Self>) {
        self.host.borrow_mut().toggle_show_colliders_in_play();
        self.sync_debug_gizmos_session();
        self.notify_all(cx);
    }

    fn set_center_mode(&mut self, mode: CenterViewMode, _cx: &mut Context<Self>) {
        let was_anim = self.center_mode == CenterViewMode::SvgAnim;
        let is_anim = mode == CenterViewMode::SvgAnim;
        if is_anim && !was_anim {
            self.saved_non_anim_docks = Some((
                self.left_panel.filter(|p| *p != LeftDockPanel::SvgComponents),
                self.bottom_panel.filter(|p| *p != BottomDockPanel::Dopesheet),
                self.right_panel
                    .filter(|p| *p != RightDockPanel::ComponentInspector),
            ));
            self.left_panel = Some(LeftDockPanel::SvgComponents);
            self.bottom_panel = Some(BottomDockPanel::Dopesheet);
            self.right_panel = Some(RightDockPanel::ComponentInspector);
        } else if !is_anim && was_anim {
            if let Some((l, b, r)) = self.saved_non_anim_docks.take() {
                self.left_panel = l;
                self.bottom_panel = b;
                self.right_panel = r;
            } else {
                if self.left_panel == Some(LeftDockPanel::SvgComponents) {
                    self.left_panel = Some(LeftDockPanel::Hierarchy);
                }
                if self.bottom_panel == Some(BottomDockPanel::Dopesheet) {
                    self.bottom_panel = Some(BottomDockPanel::Assets);
                }
                if self.right_panel == Some(RightDockPanel::ComponentInspector) {
                    self.right_panel = Some(RightDockPanel::Inspector);
                }
            }
        }
        self.center_mode = mode;
    }

    fn toggle_left_panel(&mut self, panel: LeftDockPanel, cx: &mut Context<Self>) {
        if panel == LeftDockPanel::SvgComponents && self.center_mode != CenterViewMode::SvgAnim {
            return;
        }
        self.left_panel = if self.left_panel == Some(panel) {
            None
        } else {
            Some(panel)
        };
        self.save_active_project_session(cx);
        cx.notify();
    }

    fn toggle_bottom_panel(&mut self, panel: BottomDockPanel, cx: &mut Context<Self>) {
        if panel == BottomDockPanel::Dopesheet && self.center_mode != CenterViewMode::SvgAnim {
            return;
        }
        self.bottom_panel = if self.bottom_panel == Some(panel) {
            None
        } else {
            Some(panel)
        };
        self.save_active_project_session(cx);
        cx.notify();
    }

    fn toggle_right_panel(&mut self, panel: RightDockPanel, cx: &mut Context<Self>) {
        if panel == RightDockPanel::ComponentInspector
            && self.center_mode != CenterViewMode::SvgAnim
        {
            return;
        }
        self.right_panel = if self.right_panel == Some(panel) {
            None
        } else {
            Some(panel)
        };
        self.save_active_project_session(cx);
        cx.notify();
    }

    fn save_active_project_session(&self, cx: &mut Context<Self>) {
        let (open_scripts, active_script_idx) = cx.update_entity(&self.script_editor, |ed, _| {
            (ed.open_file_paths(), ed.active_tab_index())
        });
        let h = self.host.borrow();
        if let Some(project) = h.active_project()
            && let Some(mut ps) = h.capture_project_session(
                &open_scripts,
                active_script_idx,
                self.center_mode.as_str(),
                BottomDockPanel::option_as_str(self.bottom_panel),
            )
        {
            ps.left_panel = self.left_panel.map(|p| p.as_str().to_string());
            ps.right_panel = self.right_panel.map(|p| p.as_str().to_string());
            ps.recent_files = self.recent_files.clone();
            ps.save(project);
        }
    }

    fn apply_project_session(&mut self, ps: &ProjectSession, cx: &mut Context<Self>) {
        self.center_mode = CenterViewMode::from_str_lossy(&ps.center_mode);
        self.left_panel = LeftDockPanel::from_option_str(ps.left_panel.as_deref());
        self.bottom_panel = BottomDockPanel::from_str_lossy(&ps.bottom_tab);
        self.right_panel = RightDockPanel::from_option_str(ps.right_panel.as_deref());
        if self.center_mode != CenterViewMode::SvgAnim {
            if self.left_panel == Some(LeftDockPanel::SvgComponents) {
                self.left_panel = Some(LeftDockPanel::Hierarchy);
            }
            if self.bottom_panel == Some(BottomDockPanel::Dopesheet) {
                self.bottom_panel = Some(BottomDockPanel::Assets);
            }
            if self.right_panel == Some(RightDockPanel::ComponentInspector) {
                self.right_panel = Some(RightDockPanel::Inspector);
            }
        }
        self.recent_files = ps.recent_files.clone();
        let project_root = self
            .host
            .borrow()
            .active_project()
            .map(|p| p.root().to_path_buf());
        if let Some(root) = project_root {
            for rel in &ps.open_scripts {
                let abs = root.join(rel);
                if abs.is_file() {
                    let _ = cx.update_entity(&self.script_editor, |ed, cx| {
                        ed.open_file(abs, None, cx)
                    });
                }
            }
        }
    }

    fn open_project_at_path(&mut self, path: &Path, cx: &mut Context<Self>) {
        self.close_menus(cx);
        self.save_active_project_session(cx);

        let loaded = match LoadedProject::open(path) {
            Ok(p) => p,
            Err(err) => {
                log::error!("Failed to open project '{}': {err}", path.display());
                if !path.exists() {
                    self.session.remove_project(path);
                    self.session.save();
                }
                self.project_error = Some(err);
                self.notify_all(cx);
                return;
            }
        };

        cx.update_entity(&self.script_editor, |ed, cx| ed.reset_for_project(cx));
        cx.update_entity(&self.asset_browser, |ab, cx| ab.reset_for_project(cx));
        cx.update_entity(&self.action_map_editor, |ed, cx| ed.reset_for_project(cx));
        cx.update_entity(&self.sound_cue_editor, |ed, cx| ed.reset_for_project(cx));
        self.reset_workspace_file_index();
        self.recent_files.clear();

        let open_res = self.host.borrow_mut().open_project(loaded.clone());
        let restored_session = match open_res {
            Ok(session) => session,
            Err(err) => {
                log::error!("EngineHost failed to open project: {err}");
                self.project_error = Some(err);
                cx.notify();
                return;
            }
        };

        self.project_error = None;
        self.new_project_modal = None;
        self.modal_cursor_blink.stop();
        self.session.record_project_opened(&loaded);
        self.session.save();
        cx.update_entity(&self.action_map_editor, |ed, cx| {
            ed.open_project_default(cx);
        });

        if let Some(ps) = restored_session {
            self.apply_project_session(&ps, cx);
        } else {
            self.center_mode = CenterViewMode::Scene;
            self.left_panel = Some(LeftDockPanel::Hierarchy);
            self.bottom_panel = Some(BottomDockPanel::Assets);
            self.right_panel = Some(RightDockPanel::Inspector);
        }
        self.reset_workspace_file_index();
        self.refresh_workspace_files(cx);
        self.save_active_project_session(cx);
        self.notify_all(cx);
    }

    fn create_project_from_modal(&mut self, cx: &mut Context<Self>) {
        let Some(modal) = self.new_project_modal.clone() else {
            return;
        };
        self.save_active_project_session(cx);
        cx.update_entity(&self.script_editor, |ed, cx| ed.reset_for_project(cx));
        cx.update_entity(&self.asset_browser, |ab, cx| ab.reset_for_project(cx));
        cx.update_entity(&self.action_map_editor, |ed, cx| ed.reset_for_project(cx));
        cx.update_entity(&self.sound_cue_editor, |ed, cx| ed.reset_for_project(cx));
        self.reset_workspace_file_index();
        self.recent_files.clear();

        let create_res = self.host.borrow_mut().create_project(
            &modal.parent_dir,
            &modal.name,
            modal.template,
        );
        match create_res {
            Ok(project) => {
                self.new_project_modal = None;
                self.modal_cursor_blink.stop();
                self.project_error = None;
                self.center_mode = CenterViewMode::Scene;
                self.left_panel = Some(LeftDockPanel::Hierarchy);
                self.bottom_panel = Some(BottomDockPanel::Assets);
                self.right_panel = Some(RightDockPanel::Inspector);
                self.session.record_project_opened(&project);
                self.session.save();
                cx.update_entity(&self.action_map_editor, |ed, cx| {
                    ed.open_project_default(cx);
                });
                self.reset_workspace_file_index();
                self.refresh_workspace_files(cx);
                self.save_active_project_session(cx);
                self.notify_all(cx);
            }
            Err(err) => {
                if let Some(m) = self.new_project_modal.as_mut() {
                    m.error = Some(err);
                }
                cx.notify();
            }
        }
    }

    fn close_active_project(&mut self, cx: &mut Context<Self>) {
        self.close_menus(cx);
        self.save_active_project_session(cx);
        cx.update_entity(&self.script_editor, |ed, cx| ed.reset_for_project(cx));
        cx.update_entity(&self.asset_browser, |ab, cx| ab.reset_for_project(cx));
        cx.update_entity(&self.action_map_editor, |ed, cx| ed.reset_for_project(cx));
        cx.update_entity(&self.sound_cue_editor, |ed, cx| ed.reset_for_project(cx));
        self.reset_workspace_file_index();
        self.recent_files.clear();
        let close_res = self.host.borrow_mut().close_project();
        if let Err(err) = close_res {
            log::error!("Failed to close project: {err}");
            self.project_error = Some(err);
        } else {
            self.session.clear_last_project();
            self.session.prune_missing_projects();
            self.session.save();
            self.project_error = None;
        }
        self.notify_all(cx);
    }

    fn request_delete_project(&mut self, name: String, path: PathBuf, cx: &mut Context<Self>) {
        self.close_menus(cx);
        self.new_project_modal = None;
        self.modal_cursor_blink.stop();
        self.delete_project_modal = Some(DeleteProjectModalState {
            name,
            path,
            error: None,
        });
        cx.notify();
    }

    fn confirm_delete_project(&mut self, cx: &mut Context<Self>) {
        let Some(modal) = self.delete_project_modal.clone() else {
            return;
        };

        // If deleting the currently active project, close it first so VFS mounts and
        // rust-analyzer LSP release any OS file handles before deleting the directory.
        let is_active = self
            .host
            .borrow()
            .active_project()
            .is_some_and(|p| p.root() == modal.path);
        if is_active {
            self.close_active_project(cx);
        }

        match LoadedProject::delete_directory(&modal.path) {
            Ok(()) => {
                self.session.remove_project(&modal.path);
                self.session.prune_missing_projects();
                self.session.save();
                self.delete_project_modal = None;
                self.project_error = None;
                self.notify_all(cx);
            }
            Err(err) => {
                log::error!(
                    "Failed to delete project '{}': {err}",
                    modal.path.display()
                );
                if let Some(m) = self.delete_project_modal.as_mut() {
                    m.error = Some(err);
                }
                cx.notify();
            }
        }
    }

    fn open_new_project_modal(&mut self, window: Option<&mut Window>, cx: &mut Context<Self>) {
        self.close_menus(cx);
        let parent_dir = self
            .session
            .recent_projects
            .first()
            .and_then(|r| r.path.parent().map(Path::to_path_buf))
            .unwrap_or_else(default_projects_parent_dir);
        self.new_project_modal = Some(NewProjectModalState {
            name: "MyGame".to_string(),
            parent_dir,
            template: ProjectTemplate::Starter2d,
            error: None,
        });
        if let Some(win) = window {
            win.focus(&self.modal_focus_handle, cx);
        }
        self.modal_cursor_blink
            .reset(cx, |this| &mut this.modal_cursor_blink);
        cx.notify();
    }

    fn prompt_open_project_dialog(&mut self, cx: &mut Context<Self>) {
        self.close_menus(cx);
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Select Replicant Project Folder".into()),
        });
        cx.spawn(async move |weak, cx| {
            if let Ok(Ok(Some(paths))) = rx.await
                && let Some(dir) = paths.into_iter().next()
            {
                let _ = weak.update(cx, |this, cx| {
                    this.open_project_at_path(&dir, cx);
                });
            }
        })
        .detach();
    }

    fn prompt_new_project_parent_dialog(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Select Parent Folder for New Project".into()),
        });
        cx.spawn(async move |weak, cx| {
            if let Ok(Ok(Some(paths))) = rx.await
                && let Some(dir) = paths.into_iter().next()
            {
                let _ = weak.update(cx, |this, cx| {
                    if let Some(m) = this.new_project_modal.as_mut() {
                        m.parent_dir = dir;
                        m.error = None;
                    }
                    cx.notify();
                });
            }
        })
        .detach();
    }

    fn reveal_project_in_explorer(&self) {
        let Some(root) = self
            .host
            .borrow()
            .active_project()
            .map(|p| p.root().to_path_buf())
        else {
            return;
        };
        #[cfg(target_os = "windows")]
        let _ = std::process::Command::new("explorer").arg(&root).spawn();
        #[cfg(target_os = "macos")]
        let _ = std::process::Command::new("open").arg(&root).spawn();
        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        let _ = std::process::Command::new("xdg-open").arg(&root).spawn();
    }

    fn on_modal_key_down(
        &mut self,
        event: &KeyDownEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.new_project_modal.is_none() {
            return;
        }
        cx.stop_propagation();
        let ks = &event.keystroke;
        match ks.key.as_str() {
            "escape" => {
                self.new_project_modal = None;
                self.modal_cursor_blink.stop();
                cx.notify();
            }
            "enter" => {
                self.create_project_from_modal(cx);
            }
            "backspace" => {
                if let Some(m) = self.new_project_modal.as_mut() {
                    m.name.pop();
                    m.error = None;
                }
                self.modal_cursor_blink
                    .reset(cx, |this| &mut this.modal_cursor_blink);
                cx.notify();
            }
            _ => {
                if !ks.modifiers.control
                    && !ks.modifiers.alt
                    && !ks.modifiers.platform
                    && let Some(ref ch_str) = ks.key_char
                    && !ch_str.is_empty()
                    && ch_str.chars().all(|c| !c.is_control())
                    && let Some(m) = self.new_project_modal.as_mut()
                {
                    m.name.push_str(ch_str);
                    m.error = None;
                    self.modal_cursor_blink
                        .reset(cx, |this| &mut this.modal_cursor_blink);
                    cx.notify();
                }
            }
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

        let left_open = self.left_panel.is_some();
        let right_open = self.right_panel.is_some();
        let eff_left_w = if left_open { self.hierarchy_width } else { 0.0 };
        let eff_right_w = if right_open { self.inspector_width } else { 0.0 };
        let side_splitters =
            (if left_open { 1.0 } else { 0.0 }) + (if right_open { 1.0 } else { 0.0 });

        match drag.handle {
            ResizeHandle::Hierarchy => {
                let delta = f32::from(event.position.x) - drag.start_pos;
                let max_w = (win_w
                    - eff_right_w
                    - MIN_VIEWPORT_WIDTH
                    - SPLITTER_THICKNESS * side_splitters)
                    .clamp(MIN_HIERARCHY_WIDTH, MAX_HIERARCHY_WIDTH);
                self.hierarchy_width = (drag.start_size + delta).clamp(MIN_HIERARCHY_WIDTH, max_w);
            }
            ResizeHandle::Inspector => {
                let delta = f32::from(event.position.x) - drag.start_pos;
                let max_w = (win_w
                    - eff_left_w
                    - MIN_VIEWPORT_WIDTH
                    - SPLITTER_THICKNESS * side_splitters)
                    .clamp(MIN_INSPECTOR_WIDTH, MAX_INSPECTOR_WIDTH);
                self.inspector_width = (drag.start_size - delta).clamp(MIN_INSPECTOR_WIDTH, max_w);
            }
            ResizeHandle::Bottom => {
                let delta = f32::from(event.position.y) - drag.start_pos;
                // Reserve space for title bar, toolbar, scene tabs, status bar, and minimum viewport.
                let chrome_h = 34.0 + 28.0 + 26.0 + 32.0 + SPLITTER_THICKNESS;
                let max_h = (win_h - chrome_h - MIN_VIEWPORT_HEIGHT)
                    .clamp(MIN_BOTTOM_HEIGHT, MAX_BOTTOM_HEIGHT);
                self.bottom_height = (drag.start_size - delta).clamp(MIN_BOTTOM_HEIGHT, max_h);
            }
            ResizeHandle::CenterSplit => {
                let center_w = (win_w
                    - eff_left_w
                    - eff_right_w
                    - SPLITTER_THICKNESS * (side_splitters + 1.0))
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
            self.session.layout = EditorLayoutPrefs {
                hierarchy_width: self.hierarchy_width,
                inspector_width: self.inspector_width,
                bottom_height: self.bottom_height,
                split_ratio: self.split_ratio,
            };
            self.session.save();
            cx.stop_propagation();
            cx.notify();
        }
    }

    fn notify_all(&self, cx: &mut Context<Self>) {
        cx.update_entity(&self.title_bar, |_, cx| cx.notify());
        cx.update_entity(&self.hierarchy, |_, cx| cx.notify());
        cx.update_entity(&self.inspector, |_, cx| cx.notify());
        cx.update_entity(&self.asset_browser, |_, cx| cx.notify());
        cx.update_entity(&self.action_map_editor, |_, cx| cx.notify());
        cx.update_entity(&self.sound_cue_editor, |_, cx| cx.notify());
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
        if self.center_mode == CenterViewMode::SvgAnim {
            cx.update_entity(&self.svg_anim_studio, |ed, cx| {
                ed.save_rig_and_clips(cx);
            });
            return;
        }
        let Some(path) = self.host.borrow().default_scene_path() else {
            log::warn!("Cannot save scene: no project is open");
            return;
        };
        let save_res = self.host.borrow_mut().save_scene_to_path(&path);
        if let Err(err) = save_res {
            log::error!("Save scene failed ({}): {err}", path.display());
        } else {
            self.save_active_project_session(cx);
        }
        self.notify_all(cx);
    }

    fn do_open(&mut self, cx: &mut Context<Self>) {
        let open_res = self.host.borrow_mut().open_all_scenes();
        if let Err(err) = open_res {
            log::error!("Open scenes failed: {err}");
        } else {
            self.save_active_project_session(cx);
        }
        self.notify_all(cx);
    }

    fn has_blocking_modal(&self) -> bool {
        self.new_project_modal.is_some()
            || self.delete_project_modal.is_some()
            || self.publish_modal.is_some()
    }

    fn reset_workspace_file_index(&mut self) {
        self.workspace_files.clear();
        self.workspace_files_indexed_at = None;
        self.workspace_files_scanning = false;
        self._file_index_task = None;
    }

    fn record_recent_file(&mut self, rel_path: &str) {
        self.recent_files.retain(|p| p != rel_path);
        self.recent_files.insert(0, rel_path.to_string());
        self.recent_files.truncate(20);
    }

    fn refresh_workspace_files(&mut self, cx: &mut Context<Self>) {
        let Some(root) = self
            .host
            .borrow()
            .active_project()
            .map(|p| p.root().to_path_buf())
        else {
            self.reset_workspace_file_index();
            return;
        };

        self.workspace_files_scanning = true;
        let task = cx.spawn(async move |weak, cx| {
            let entries = cx
                .background_executor()
                .spawn(async move { scan_workspace_files(&root) })
                .await;
            let _ = weak.update(cx, |this, cx| {
                this.workspace_files = entries;
                this.workspace_files_indexed_at = Some(Instant::now());
                this.workspace_files_scanning = false;
                if this.quick_input.read(cx).is_open() {
                    let parsed = this.quick_input.read(cx).parsed();
                    if parsed.mode == QuickInputMode::Files {
                        let query = parsed.query.to_string();
                        this.handle_quick_input_query(QuickInputMode::Files, &query, cx);
                    }
                }
            });
        });
        self._file_index_task = Some(task);
    }

    fn ensure_workspace_files_fresh(&mut self, cx: &mut Context<Self>) {
        if self.workspace_files_scanning || !self.host.borrow().has_active_project() {
            return;
        }
        let stale = self
            .workspace_files_indexed_at
            .is_none_or(|t| t.elapsed() >= Duration::from_secs(3));
        if stale {
            self.refresh_workspace_files(cx);
        }
    }

    fn open_quick_input(&mut self, initial_prefix: &str, window: &mut Window, cx: &mut Context<Self>) {
        self.close_menus(cx);
        if initial_prefix.is_empty() {
            self.ensure_workspace_files_fresh(cx);
        }
        if !self.quick_input.read(cx).is_open() {
            self.quick_input_prev_focus = window.focused(cx);
        }
        cx.update_entity(&self.quick_input, |qi, cx| {
            qi.open(initial_prefix, window, cx);
        });
        cx.notify();
    }

    fn schedule_restore_focus_after_quick_input(&mut self, cx: &mut Context<Self>) {
        self.pending_restore_focus = self
            .quick_input_prev_focus
            .take()
            .or_else(|| Some(self.focus_handle.clone()));
        cx.notify();
    }

    fn restore_symbol_preview_origin(&mut self, cx: &mut Context<Self>) {
        if let Some((origin_path, origin_char)) = self.symbol_preview_origin.take()
            && self.script_editor.read(cx).active_file_path().as_ref() == Some(&origin_path)
        {
            cx.update_entity(&self.script_editor, |ed, cx| {
                ed.restore_cursor_char(origin_char, cx);
            });
        }
    }

    fn handle_quick_input_active_item_changed(
        &mut self,
        item_id: Option<&str>,
        cx: &mut Context<Self>,
    ) {
        let Some(id) = item_id else {
            return;
        };
        let Some(sym_idx) = parse_symbol_item_id(id) else {
            return;
        };
        let Some(sym) = self.active_symbols.get(sym_idx) else {
            return;
        };
        let pos = sym.selection_pos;
        cx.update_entity(&self.script_editor, |ed, cx| {
            ed.preview_position(pos, cx);
        });
    }

    fn handle_quick_input_query(
        &mut self,
        mode: QuickInputMode,
        query: &str,
        cx: &mut Context<Self>,
    ) {
        if !matches!(mode, QuickInputMode::Symbols { .. }) {
            self.restore_symbol_preview_origin(cx);
            self.active_symbols.clear();
            self.active_symbols_path = None;
        }

        let (rows, empty_message) = match mode {
            QuickInputMode::Files => {
                self.ensure_workspace_files_fresh(cx);
                let project_root = self
                    .host
                    .borrow()
                    .active_project()
                    .map(|p| p.root().to_path_buf());
                if let Some(root) = project_root {
                    let open_rel_paths: Vec<String> = self
                        .script_editor
                        .read(cx)
                        .open_file_paths()
                        .into_iter()
                        .filter_map(|p| p.strip_prefix(&root).ok().map(normalize_rel_path))
                        .collect();
                    let rows = filter_workspace_files(
                        query,
                        &self.workspace_files,
                        &open_rel_paths,
                        &self.recent_files,
                    );
                    let empty = if self.workspace_files_scanning {
                        "Indexing workspace files..."
                    } else {
                        "No matching files in workspace"
                    };
                    (rows, Some(empty.to_string()))
                } else {
                    (
                        Vec::new(),
                        Some(
                            "Open a project to search workspace files (type > for commands)"
                                .to_string(),
                        ),
                    )
                }
            }
            QuickInputMode::Commands => {
                let cmd_ctx = self.capture_command_context(cx);
                let rows = filter_commands(query, &cmd_ctx, &self.session.recent_commands);
                (rows, Some("No matching commands".to_string()))
            }
            QuickInputMode::Symbols { group_by_category } => {
                let active_path = self.script_editor.read(cx).active_file_path();
                if let Some(path) = active_path {
                    if self.symbol_preview_origin.is_none()
                        && let Some(cursor) = self.script_editor.read(cx).active_cursor_char()
                    {
                        self.symbol_preview_origin = Some((path.clone(), cursor));
                    }
                    if self.active_symbols_path.as_ref() != Some(&path) {
                        self.active_symbols = cx.update_entity(&self.script_editor, |ed, _| {
                            ed.request_active_document_symbols()
                        });
                        self.active_symbols_path = Some(path);
                    }
                    let rows =
                        filter_document_symbols(query, group_by_category, &self.active_symbols);
                    let empty = if self.active_symbols.is_empty() {
                        "No symbols found in active document"
                    } else {
                        "No matching symbols"
                    };
                    (rows, Some(empty.to_string()))
                } else {
                    (
                        Vec::new(),
                        Some(
                            "No active script tab — open a script first (or press Backspace for files)"
                                .to_string(),
                        ),
                    )
                }
            }
            QuickInputMode::GoToLine => {
                let total_lines = self.script_editor.read(cx).active_line_count();
                match total_lines {
                    None => (
                        Vec::new(),
                        Some("No active script tab — open a script first".to_string()),
                    ),
                    Some(total) => {
                        if let Some((line, col)) = parse_line_col(query) {
                            let clamped_line = line.min(total);
                            let label = match col {
                                Some(c) => format!("Go to Line {clamped_line}, Column {c}"),
                                None => format!("Go to Line {clamped_line}"),
                            };
                            let item = QuickPickItem::new("goto:line", label)
                                .with_badge(QuickPickBadge::new("LN", 0xb45309, 0xffffff))
                                .with_detail(format!("of {total} lines"));
                            (vec![QuickPickRow::Item(item)], None)
                        } else {
                            (
                                Vec::new(),
                                Some(format!("Type a line number between 1 and {total}")),
                            )
                        }
                    }
                }
            }
        };

        cx.update_entity(&self.quick_input, |qi, cx| {
            qi.set_rows(rows, empty_message, cx);
        });
    }

    fn capture_command_context(&self, cx: &Context<Self>) -> CommandContext {
        let h = self.host.borrow();
        let mode = h.editor_mode();
        let has_active_script = self.script_editor.read(cx).has_open_tabs();
        let format_on_save = self.script_editor.read(cx).format_on_save();
        let gizmo_mode = if mode.is_playing_or_paused() {
            DebugGizmoMode::Play
        } else {
            DebugGizmoMode::Edit
        };
        let eff_gizmos = h.effective_debug_gizmos(gizmo_mode);
        CommandContext {
            has_project: h.has_active_project(),
            is_edit_mode: mode.is_edit(),
            is_playing: mode.is_playing_or_paused(),
            is_paused: mode == EditorMode::Paused,
            has_active_script,
            has_selected_entity: h.selected_entity().is_some(),
            is_focused: h.is_in_focus_mode(),
            can_undo: h.can_undo(),
            can_redo: h.can_redo(),
            show_grid: h.show_grid(),
            adaptive_grid: h.adaptive_grid(),
            show_colliders_in_play: h.show_colliders_in_play(),
            debug_gizmos_enabled: eff_gizmos.enabled,
            debug_colliders_enabled: eff_gizmos.colliders,
            debug_occluders_enabled: eff_gizmos.light_occluders,
            debug_lights_enabled: eff_gizmos.lights,
            debug_cameras_enabled: eff_gizmos.cameras,
            debug_audio_enabled: eff_gizmos.audio,
            format_on_save,
            is_3d_viewport: h.viewport_mode() == ViewportMode::Mode3D,
            hierarchy_open: self.left_panel == Some(LeftDockPanel::Hierarchy),
            inspector_open: self.right_panel == Some(RightDockPanel::Inspector),
            assets_open: self.bottom_panel == Some(BottomDockPanel::Assets),
            console_open: self.bottom_panel == Some(BottomDockPanel::Console),
        }
    }

    fn execute_palette_command(&mut self, id: &str, cx: &mut Context<Self>) {
        // Navigation commands keep the Quick Input open and switch prefix directly.
        match id {
            "nav.quick_open" => {
                cx.update_entity(&self.quick_input, |qi, cx| qi.set_input("", cx));
                return;
            }
            "nav.goto_symbol" => {
                cx.update_entity(&self.quick_input, |qi, cx| qi.set_input("@", cx));
                return;
            }
            "nav.goto_symbol_grouped" => {
                cx.update_entity(&self.quick_input, |qi, cx| qi.set_input("@:", cx));
                return;
            }
            "nav.goto_line" => {
                cx.update_entity(&self.quick_input, |qi, cx| qi.set_input(":", cx));
                return;
            }
            _ => {}
        }

        // Close palette before running the action.
        cx.update_entity(&self.quick_input, |qi, cx| qi.close_silently(cx));
        self.session.record_command_executed(id);
        self.session.save();

        let mut custom_focus: Option<FocusHandle> = None;

        match id {
            // Project
            "project.new" => {
                self.open_new_project_modal(None, cx);
                custom_focus = Some(self.modal_focus_handle.clone());
            }
            "project.open" => self.prompt_open_project_dialog(cx),
            "project.publish" => self.open_publish_modal(cx),
            "project.reveal" => self.reveal_project_in_explorer(),
            "project.close" => self.close_active_project(cx),
            "project.delete" => {
                let active = self
                    .host
                    .borrow()
                    .active_project()
                    .map(|p| (p.name().to_owned(), p.root().to_path_buf()));
                if let Some((name, path)) = active {
                    self.request_delete_project(name, path, cx);
                }
            }
            // Scene
            "scene.new" => {
                let add_res = self.host.borrow_mut().add_new_scene();
                if let Err(err) = add_res {
                    log::error!("Add new scene failed: {err}");
                } else {
                    self.save_active_project_session(cx);
                    self.begin_active_scene_rename(None, cx);
                    if self.scene_rename_state.is_some() {
                        custom_focus = Some(self.scene_rename_focus_handle.clone());
                    }
                }
                self.notify_all(cx);
            }
            "scene.rename" => {
                self.begin_active_scene_rename(None, cx);
                if self.scene_rename_state.is_some() {
                    custom_focus = Some(self.scene_rename_focus_handle.clone());
                }
            }
            "scene.save" => self.do_save(cx),
            "scene.open_all" => self.do_open(cx),
            "scene.undo" => self.do_undo(cx),
            "scene.redo" => self.do_redo(cx),
            "scene.focus_selected" => {
                self.host.borrow_mut().focus_selected();
                self.notify_all(cx);
            }
            "scene.delete_selected" => {
                let _ = self.host.borrow_mut().delete_selected();
                self.notify_all(cx);
            }
            // Play-in-Editor
            "play.start" => {
                let mut host = self.host.borrow_mut();
                if let Err(err) = host.build_scripts() {
                    log::error!("Failed to start script build before Play: {err}");
                }
                if let Err(err) = host.enter_play_mode() {
                    log::error!("Enter play mode failed: {err}");
                }
                drop(host);
                self.notify_all(cx);
            }
            "play.toggle_pause" => {
                self.host.borrow_mut().toggle_pause_play_mode();
                self.notify_all(cx);
            }
            "play.step" => {
                if let Err(err) = self.host.borrow_mut().step_play_frame() {
                    log::error!("Step play frame failed: {err}");
                }
                self.notify_all(cx);
            }
            "play.stop" => {
                if let Err(err) = self.host.borrow_mut().stop_play_mode() {
                    log::error!("Stop play mode failed: {err}");
                }
                self.notify_all(cx);
            }
            "play.toggle_collision_debug" => {
                self.toggle_play_colliders(cx);
            }
            // Viewport & Gizmos
            "viewport.toggle_grid" => {
                self.host.borrow_mut().toggle_grid();
                self.notify_all(cx);
            }
            "viewport.toggle_adaptive_grid" => {
                self.host.borrow_mut().toggle_adaptive_grid();
                self.notify_all(cx);
            }
            "viewport.toggle_debug_gizmos" => {
                self.toggle_debug_gizmo_in_active_mode(DebugGizmoCategory::Master, cx);
            }
            "viewport.toggle_collision_debug" => {
                self.toggle_debug_gizmo_in_active_mode(DebugGizmoCategory::Colliders, cx);
            }
            "viewport.toggle_occluder_debug" => {
                self.toggle_debug_gizmo_in_active_mode(DebugGizmoCategory::LightOccluders, cx);
            }
            "viewport.toggle_light_gizmos" => {
                self.toggle_debug_gizmo_in_active_mode(DebugGizmoCategory::Lights, cx);
            }
            "viewport.toggle_camera_gizmos" => {
                self.toggle_debug_gizmo_in_active_mode(DebugGizmoCategory::Cameras, cx);
            }
            "viewport.toggle_audio_gizmos" => {
                self.toggle_debug_gizmo_in_active_mode(DebugGizmoCategory::Audio, cx);
            }
            "viewport.reset_camera" => {
                self.host.borrow_mut().reset_camera();
                self.notify_all(cx);
            }
            "viewport.mode_2d" => {
                self.host.borrow_mut().set_viewport_mode(ViewportMode::Mode2D);
                self.notify_all(cx);
            }
            "viewport.mode_3d" => {
                self.host.borrow_mut().set_viewport_mode(ViewportMode::Mode3D);
                self.notify_all(cx);
            }
            "gizmo.select" => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Select);
                self.notify_all(cx);
            }
            "gizmo.move" => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Move);
                self.notify_all(cx);
            }
            "gizmo.rotate" => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Rotate);
                self.notify_all(cx);
            }
            "gizmo.scale" => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Scale);
                self.notify_all(cx);
            }
            "gizmo.size" => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Size);
                self.notify_all(cx);
            }
            "gizmo.toggle_space" => {
                self.host.borrow_mut().toggle_gizmo_space();
                self.save_active_project_session(cx);
                self.notify_all(cx);
            }
            "scene.focus_entity" => {
                let _ = self.host.borrow_mut().focus_selected_entity();
                self.notify_all(cx);
            }
            "scene.exit_focus" => {
                self.host.borrow_mut().exit_entity_focus();
                self.notify_all(cx);
            }
            "scene.duplicate_entity" => {
                let _ = self.host.borrow_mut().duplicate_selected();
                self.notify_all(cx);
            }
            "scene.recenter_focus_origin" => {
                let _ = self.host.borrow_mut().recenter_focus_origin_to_bounds();
                self.notify_all(cx);
            }
            "scene.play_focused" => {
                let _ = self.host.borrow_mut().enter_play_focused_entity();
                self.notify_all(cx);
            }
            // Scripts
            "scripts.build" => {
                let _ = self.host.borrow_mut().build_scripts();
                self.notify_all(cx);
            }
            "scripts.new_behavior" => {
                let res = self.host.borrow_mut().create_entity_behavior_script();
                match res {
                    Ok(_) => self.open_pending_created_script(cx),
                    Err(err) => log::error!("Create behavior script failed: {err}"),
                }
                self.notify_all(cx);
            }
            "scripts.new_system" => {
                let res = self.host.borrow_mut().create_ecs_system_script();
                match res {
                    Ok(_) => self.open_pending_created_script(cx),
                    Err(err) => log::error!("Create ECS system script failed: {err}"),
                }
                self.notify_all(cx);
            }
            // Editor
            "editor.find" => {
                if self.center_mode == CenterViewMode::Scene {
                    self.center_mode = CenterViewMode::Split;
                }
                cx.update_entity(&self.script_editor, |ed, cx| {
                    ed.open_search(false, None, cx);
                });
                custom_focus = Some(self.script_editor.read(cx).search_focus_handle().clone());
            }
            "editor.replace" => {
                if self.center_mode == CenterViewMode::Scene {
                    self.center_mode = CenterViewMode::Split;
                }
                cx.update_entity(&self.script_editor, |ed, cx| {
                    ed.open_search(true, None, cx);
                });
                custom_focus = Some(self.script_editor.read(cx).search_focus_handle().clone());
            }
            "editor.format" => {
                cx.update_entity(&self.script_editor, |ed, cx| ed.format_active(cx));
                custom_focus = Some(self.script_editor.read(cx).focus_handle().clone());
            }
            "editor.save_and_build" => {
                cx.update_entity(&self.script_editor, |ed, cx| ed.save_active_and_build(cx));
                custom_focus = Some(self.script_editor.read(cx).focus_handle().clone());
            }
            "editor.close_tab" => {
                cx.update_entity(&self.script_editor, |ed, cx| ed.close_active_tab(cx));
                self.save_active_project_session(cx);
            }
            "editor.toggle_format_on_save" => {
                let next = !self.session.format_on_save;
                self.session.format_on_save = next;
                self.session.save();
                cx.update_entity(&self.script_editor, |ed, cx| {
                    ed.set_format_on_save(next);
                    cx.notify();
                });
                self.notify_all(cx);
            }
            // View / Layout
            "view.center_input_map" => {
                self.center_mode = CenterViewMode::InputMap;
                if self.action_map_editor.read(cx).file_path().is_none() {
                    cx.update_entity(&self.action_map_editor, |ed, cx| {
                        ed.open_project_default(cx);
                    });
                }
                custom_focus = Some(self.action_map_editor.read(cx).focus_handle());
                self.save_active_project_session(cx);
                self.notify_all(cx);
            }
            "input.new_map" => {
                let res = self.host.borrow_mut().create_input_map_file("input_map");
                match res {
                    Ok(path) => {
                        let _ = cx.update_entity(&self.action_map_editor, |ed, cx| {
                            ed.open_file(&path, cx)
                        });
                        self.center_mode = CenterViewMode::InputMap;
                        custom_focus = Some(self.action_map_editor.read(cx).focus_handle());
                        self.refresh_workspace_files(cx);
                        self.save_active_project_session(cx);
                        self.notify_all(cx);
                    }
                    Err(err) => {
                        log::error!("Failed to create input map: {err}");
                    }
                }
            }
            "view.center_scene" => {
                self.center_mode = CenterViewMode::Scene;
                self.save_active_project_session(cx);
                self.notify_all(cx);
            }
            "view.center_code" => {
                self.center_mode = CenterViewMode::Code;
                self.save_active_project_session(cx);
                custom_focus = Some(self.script_editor.read(cx).focus_handle().clone());
                self.notify_all(cx);
            }
            "view.center_split" => {
                self.center_mode = CenterViewMode::Split;
                self.save_active_project_session(cx);
                self.notify_all(cx);
            }
            "view.toggle_hierarchy" => {
                self.toggle_left_panel(LeftDockPanel::Hierarchy, cx);
                self.notify_all(cx);
            }
            "view.toggle_inspector" => {
                self.toggle_right_panel(RightDockPanel::Inspector, cx);
                self.notify_all(cx);
            }
            "view.toggle_assets" => {
                self.toggle_bottom_panel(BottomDockPanel::Assets, cx);
                self.notify_all(cx);
            }
            "view.toggle_console" => {
                self.toggle_bottom_panel(BottomDockPanel::Console, cx);
                self.notify_all(cx);
            }
            "view.bottom_assets" => {
                self.bottom_panel = Some(BottomDockPanel::Assets);
                self.save_active_project_session(cx);
                self.notify_all(cx);
            }
            "view.bottom_console" => {
                self.bottom_panel = Some(BottomDockPanel::Console);
                self.save_active_project_session(cx);
                self.notify_all(cx);
            }
            "view.bottom_hide" => {
                self.bottom_panel = None;
                self.save_active_project_session(cx);
                self.notify_all(cx);
            }
            // App
            "app.quit" => {
                self.save_active_project_session(cx);
                cx.quit();
            }
            other => {
                log::warn!("Unknown Command Palette action: {other}");
            }
        }

        if let Some(handle) = custom_focus {
            self.quick_input_prev_focus = None;
            self.pending_restore_focus = Some(handle);
            cx.notify();
        } else {
            self.schedule_restore_focus_after_quick_input(cx);
        }
    }

    fn open_workspace_file_entry(
        &mut self,
        entry: WorkspaceFileEntry,
        line_col: Option<(usize, Option<usize>)>,
        cx: &mut Context<Self>,
    ) {
        self.record_recent_file(&entry.rel_path);
        let mut custom_focus: Option<FocusHandle> = None;

        match entry.kind {
            WorkspaceFileKind::Scene => {
                let assets_root = self.host.borrow().assets_root().map(Path::to_path_buf);
                if let Some(root) = assets_root
                    && let Ok(rel_asset) = entry.abs_path.strip_prefix(&root)
                {
                    if let Err(err) = self.host.borrow_mut().open_asset_scene(rel_asset) {
                        log::error!("Failed to open scene '{}': {err}", entry.rel_path);
                    } else if matches!(
                        self.center_mode,
                        CenterViewMode::Code | CenterViewMode::InputMap
                    ) {
                        self.center_mode = CenterViewMode::Scene;
                    }
                }
            }
            WorkspaceFileKind::InputMap => {
                let res = cx.update_entity(&self.action_map_editor, |ed, cx| {
                    ed.open_file(&entry.abs_path, cx)
                });
                if let Err(err) = res {
                    log::error!("Failed to open input map '{}': {err}", entry.rel_path);
                } else {
                    self.center_mode = CenterViewMode::InputMap;
                    custom_focus = Some(self.action_map_editor.read(cx).focus_handle());
                }
            }
            WorkspaceFileKind::Wasm => {
                let rel_opt = self
                    .host
                    .borrow()
                    .scripts_root()
                    .and_then(|r| entry.abs_path.strip_prefix(&r).ok().map(Path::to_path_buf))
                    .or_else(|| {
                        self.host.borrow().assets_root().and_then(|r| {
                            entry.abs_path.strip_prefix(&r).ok().map(Path::to_path_buf)
                        })
                    });
                if let Some(rel) = rel_opt
                    && let Err(err) = self.host.borrow_mut().load_script_asset(&rel)
                {
                    log::warn!("Failed to load WASM script '{}': {err}", entry.rel_path);
                }
            }
            WorkspaceFileKind::Texture => {
                self.bottom_panel = Some(BottomDockPanel::Assets);
            }
            _ => {
                let open_res = cx.update_entity(&self.script_editor, |editor, cx| {
                    editor.open_file_at(entry.abs_path.clone(), line_col, None, cx)
                });
                if let Err(err) = open_res {
                    log::error!("Failed to open file '{}': {err}", entry.rel_path);
                } else {
                    if matches!(
                        self.center_mode,
                        CenterViewMode::Scene | CenterViewMode::InputMap
                    ) {
                        self.center_mode = CenterViewMode::Code;
                    }
                    custom_focus = Some(self.script_editor.read(cx).focus_handle().clone());
                }
            }
        }

        self.save_active_project_session(cx);
        self.notify_all(cx);

        if let Some(handle) = custom_focus {
            self.quick_input_prev_focus = None;
            self.pending_restore_focus = Some(handle);
            cx.notify();
        } else {
            self.schedule_restore_focus_after_quick_input(cx);
        }
    }

    fn handle_quick_input_accept(
        &mut self,
        mode: QuickInputMode,
        query: &str,
        item_id: Option<&str>,
        cx: &mut Context<Self>,
    ) {
        match mode {
            QuickInputMode::Commands => {
                if let Some(id) = item_id {
                    self.execute_palette_command(id, cx);
                }
            }
            QuickInputMode::Files => {
                let (_, line_col) = parse_file_query(query);
                let entry = item_id.and_then(|id| {
                    self.workspace_files
                        .iter()
                        .find(|e| e.rel_path == id)
                        .cloned()
                });
                cx.update_entity(&self.quick_input, |qi, cx| qi.close_silently(cx));
                if let Some(entry) = entry {
                    self.open_workspace_file_entry(entry, line_col, cx);
                } else {
                    self.schedule_restore_focus_after_quick_input(cx);
                }
            }
            QuickInputMode::GoToLine => {
                cx.update_entity(&self.quick_input, |qi, cx| qi.close_silently(cx));
                if let Some((line, col)) = parse_line_col(query) {
                    let jumped = cx.update_entity(&self.script_editor, |ed, cx| {
                        ed.jump_to_line_col(line, col, None, cx)
                    });
                    if jumped {
                        if self.center_mode == CenterViewMode::Scene {
                            self.center_mode = CenterViewMode::Code;
                        }
                        self.quick_input_prev_focus = None;
                        self.pending_restore_focus =
                            Some(self.script_editor.read(cx).focus_handle().clone());
                        cx.notify();
                        return;
                    }
                }
                self.schedule_restore_focus_after_quick_input(cx);
            }
            QuickInputMode::Symbols { .. } => {
                let target_pos = item_id
                    .and_then(parse_symbol_item_id)
                    .and_then(|idx| self.active_symbols.get(idx))
                    .map(|sym| sym.selection_pos);

                // Commit jump: discard saved preview origin so we don't snap back.
                self.symbol_preview_origin = None;
                self.active_symbols.clear();
                self.active_symbols_path = None;

                cx.update_entity(&self.quick_input, |qi, cx| qi.close_silently(cx));
                if let Some(pos) = target_pos {
                    let jumped = cx.update_entity(&self.script_editor, |ed, cx| {
                        ed.jump_to_position(pos, None, cx)
                    });
                    if jumped {
                        if self.center_mode == CenterViewMode::Scene {
                            self.center_mode = CenterViewMode::Code;
                        }
                        self.quick_input_prev_focus = None;
                        self.pending_restore_focus =
                            Some(self.script_editor.read(cx).focus_handle().clone());
                        cx.notify();
                        return;
                    }
                }
                self.schedule_restore_focus_after_quick_input(cx);
            }
        }
    }

    fn on_capture_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.has_blocking_modal() {
            return;
        }
        let ks = &event.keystroke;
        let ctrl_or_cmd = ks.modifiers.control || ks.modifiers.platform;
        if !ctrl_or_cmd || ks.modifiers.alt {
            return;
        }
        match ks.key.as_str() {
            "p" if ks.modifiers.shift => {
                cx.stop_propagation();
                self.open_quick_input(">", window, cx);
            }
            "p" if !ks.modifiers.shift => {
                cx.stop_propagation();
                self.open_quick_input("", window, cx);
            }
            "o" if ks.modifiers.shift => {
                cx.stop_propagation();
                self.open_quick_input("@", window, cx);
            }
            "h" if ks.modifiers.shift
                && !self.quick_input.read(cx).is_open()
                && self.host.borrow().has_active_project() =>
            {
                cx.stop_propagation();
                self.toggle_left_panel(LeftDockPanel::Hierarchy, cx);
            }
            "i" if ks.modifiers.shift
                && !self.quick_input.read(cx).is_open()
                && self.host.borrow().has_active_project() =>
            {
                cx.stop_propagation();
                self.toggle_right_panel(RightDockPanel::Inspector, cx);
            }
            "j" if !ks.modifiers.shift
                && !self.quick_input.read(cx).is_open()
                && self.host.borrow().has_active_project() =>
            {
                cx.stop_propagation();
                self.toggle_bottom_panel(BottomDockPanel::Assets, cx);
            }
            "`" if !ks.modifiers.shift
                && !self.quick_input.read(cx).is_open()
                && self.host.borrow().has_active_project() =>
            {
                cx.stop_propagation();
                self.toggle_bottom_panel(BottomDockPanel::Console, cx);
            }
            "g" if ks.modifiers.shift
                && !self.quick_input.read(cx).is_open()
                && self.host.borrow().has_active_project() =>
            {
                cx.stop_propagation();
                self.host.borrow_mut().toggle_grid();
                cx.notify();
            }
            "0" if !ks.modifiers.shift
                && !self.quick_input.read(cx).is_open()
                && self.host.borrow().has_active_project() =>
            {
                cx.stop_propagation();
                self.host.borrow_mut().reset_camera();
                cx.notify();
            }
            "1" if !ks.modifiers.shift
                && !self.quick_input.read(cx).is_open()
                && self.host.borrow().has_active_project() =>
            {
                cx.stop_propagation();
                self.set_center_mode(CenterViewMode::Scene, cx);
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            "2" if !ks.modifiers.shift
                && !self.quick_input.read(cx).is_open()
                && self.host.borrow().has_active_project() =>
            {
                cx.stop_propagation();
                self.set_center_mode(CenterViewMode::Code, cx);
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            "3" if !ks.modifiers.shift
                && !self.quick_input.read(cx).is_open()
                && self.host.borrow().has_active_project() =>
            {
                cx.stop_propagation();
                self.set_center_mode(CenterViewMode::Split, cx);
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            "4" if !ks.modifiers.shift
                && !self.quick_input.read(cx).is_open()
                && self.host.borrow().has_active_project() =>
            {
                cx.stop_propagation();
                self.set_center_mode(CenterViewMode::InputMap, cx);
                if self.action_map_editor.read(cx).file_path().is_none() {
                    cx.update_entity(&self.action_map_editor, |ed, cx| {
                        ed.open_project_default(cx);
                    });
                }
                self.pending_restore_focus = Some(self.action_map_editor.read(cx).focus_handle());
                cx.notify();
            }
            "5" if !ks.modifiers.shift
                && !self.quick_input.read(cx).is_open()
                && self.host.borrow().has_active_project() =>
            {
                cx.stop_propagation();
                self.set_center_mode(CenterViewMode::SvgAnim, cx);
                cx.notify();
            }
            _ => {}
        }
    }

    fn begin_active_scene_rename(&mut self, window: Option<&mut Window>, cx: &mut Context<Self>) {
        if !self.host.borrow().editor_mode().is_edit() {
            return;
        }
        let active = self
            .host
            .borrow()
            .scene_tabs()
            .into_iter()
            .find(|t| t.is_active);
        if let Some(tab) = active {
            self.begin_scene_rename(tab.scene_id, tab.title, window, cx);
        }
    }

    fn begin_scene_rename(
        &mut self,
        scene_id: SceneId,
        current_title: String,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        if !self.host.borrow().editor_mode().is_edit() {
            return;
        }
        let mut input = InlineTextInput::new(current_title);
        input.set_cursor(0, false);
        input.set_cursor(input.len_chars(), true);
        self.scene_rename_state = Some(SceneRenameState {
            scene_id,
            input,
            error: None,
        });
        if let Some(window) = window {
            window.focus(&self.scene_rename_focus_handle, cx);
        }
        cx.notify();
    }

    fn cancel_scene_rename(&mut self, cx: &mut Context<Self>) {
        if self.scene_rename_state.take().is_some() {
            cx.notify();
        }
    }

    fn commit_scene_rename(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(state) = self.scene_rename_state.as_ref() else {
            return;
        };
        let scene_id = state.scene_id;
        let new_name = state.input.text().to_owned();
        let result = self.host.borrow_mut().rename_scene(scene_id, &new_name);
        match result {
            Ok(_) => {
                self.scene_rename_state = None;
                self.save_active_project_session(cx);
                window.focus(&self.focus_handle, cx);
                self.notify_all(cx);
            }
            Err(err) => {
                log::error!("Failed to rename scene: {err}");
                if let Some(s) = self.scene_rename_state.as_mut() {
                    s.error = Some(err);
                }
                cx.notify();
            }
        }
    }

    fn on_scene_rename_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.scene_rename_state.is_none() {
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
            let Some(s) = self.scene_rename_state.as_mut() else {
                return;
            };
            s.input.handle_key_down(event, clip_in)
        };
        if let Some(txt) = clip_out {
            cx.write_clipboard(ClipboardKind::Standard, ClipboardItem::new_string(txt));
        }
        match action {
            InlineInputAction::Commit => self.commit_scene_rename(window, cx),
            InlineInputAction::Cancel => {
                self.cancel_scene_rename(cx);
                window.focus(&self.focus_handle, cx);
            }
            InlineInputAction::Changed => {
                if let Some(s) = self.scene_rename_state.as_mut() {
                    s.error = None;
                }
                cx.notify();
            }
            InlineInputAction::None => cx.notify(),
        }
    }

    fn is_text_input_focused(&self, window: &Window, cx: &Context<Self>) -> bool {
        self.has_blocking_modal()
            || self.scene_rename_state.is_some()
            || self.quick_input.read(cx).is_open()
            || self.console.read(cx).is_text_input_focused(window)
            || self.inspector.read(cx).is_text_input_focused(window)
            || self.script_editor.read(cx).is_text_input_focused(window)
            || self.asset_browser.read(cx).is_text_input_focused(window)
            || self.action_map_editor.read(cx).is_text_input_focused(window)
            || self.sound_cue_editor.read(cx).is_text_input_focused(window)
            || self.svg_anim_studio.read(cx).is_text_input_focused(window)
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let ks = &event.keystroke;
        let ctrl_or_cmd = ks.modifiers.control || ks.modifiers.platform;
        if ks.key == "escape" {
            if self.publish_modal.take().is_some() {
                cx.notify();
                return;
            }
            if self.delete_project_modal.take().is_some() {
                cx.notify();
                return;
            }
            if self.new_project_modal.take().is_some() {
                cx.notify();
                return;
            }
            if self.active_menu != ActiveMenu::None
                || self.hierarchy_context_menu.is_some()
                || self.scripts_context_menu.is_some()
            {
                self.close_menus(cx);
                return;
            }
        }
        if self.has_blocking_modal() {
            return;
        }
        if ctrl_or_cmd && ks.modifiers.shift && ks.key == "n" {
            self.open_new_project_modal(Some(window), cx);
            return;
        }
        if ctrl_or_cmd && ks.modifiers.alt && !ks.modifiers.shift && ks.key == "o" {
            self.prompt_open_project_dialog(cx);
            return;
        }
        if !self.host.borrow().has_active_project() {
            return;
        }
        let text_input_focused = self.is_text_input_focused(window, cx);
        let allow_single_key = !text_input_focused && !ctrl_or_cmd && !ks.modifiers.alt;
        match ks.key.as_str() {
            "escape" if !text_input_focused => {
                if self.host.borrow_mut().exit_entity_focus() {
                    self.notify_all(cx);
                }
            }
            "e" if ctrl_or_cmd && !ks.modifiers.alt && !ks.modifiers.shift && !text_input_focused => {
                if self.host.borrow_mut().focus_selected_entity().is_ok() {
                    self.notify_all(cx);
                }
            }
            "d" if ctrl_or_cmd && !ks.modifiers.alt && !ks.modifiers.shift && !text_input_focused => {
                if self.host.borrow_mut().duplicate_selected().is_ok() {
                    self.notify_all(cx);
                }
            }
            "z" if ctrl_or_cmd && ks.modifiers.shift => self.do_redo(cx),
            "z" if ctrl_or_cmd => self.do_undo(cx),
            "y" if ctrl_or_cmd => self.do_redo(cx),
            "s" if ctrl_or_cmd => self.do_save(cx),
            "f" if ctrl_or_cmd
                && !ks.modifiers.alt
                && !ks.modifiers.shift
                && matches!(self.center_mode, CenterViewMode::Code | CenterViewMode::Split)
                && self.script_editor.read(cx).has_open_tabs() =>
            {
                cx.update_entity(&self.script_editor, |ed, cx| {
                    ed.open_search(false, Some(window), cx);
                });
            }
            "h" if ctrl_or_cmd
                && !ks.modifiers.alt
                && !ks.modifiers.shift
                && matches!(self.center_mode, CenterViewMode::Code | CenterViewMode::Split)
                && self.script_editor.read(cx).has_open_tabs() =>
            {
                cx.update_entity(&self.script_editor, |ed, cx| {
                    ed.open_search(true, Some(window), cx);
                });
            }
            "b" if ctrl_or_cmd => {
                let _ = self.host.borrow_mut().build_scripts();
                cx.notify();
            }
            "p" if ctrl_or_cmd && ks.modifiers.alt && !ks.modifiers.shift => {
                self.open_publish_modal(cx);
            }
            "t" if ctrl_or_cmd => {
                let is_edit = self.host.borrow().editor_mode().is_edit();
                if is_edit {
                    let add_res = self.host.borrow_mut().add_new_scene();
                    if let Err(err) = add_res {
                        log::error!("Add new scene failed: {err}");
                    } else {
                        self.save_active_project_session(cx);
                        self.begin_active_scene_rename(Some(window), cx);
                    }
                    self.notify_all(cx);
                }
            }
            "q" if allow_single_key => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Select);
                cx.notify();
            }
            "w" if allow_single_key => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Move);
                cx.notify();
            }
            "e" if allow_single_key => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Rotate);
                cx.notify();
            }
            "r" if allow_single_key => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Scale);
                cx.notify();
            }
            "t" if allow_single_key => {
                self.host.borrow_mut().set_gizmo_tool(GizmoTool::Size);
                cx.notify();
            }
            "x" if allow_single_key => {
                self.host.borrow_mut().toggle_gizmo_space();
                self.save_active_project_session(cx);
                cx.notify();
            }
            "f" if allow_single_key => {
                self.host.borrow_mut().focus_selected();
                cx.notify();
            }
            "delete" | "backspace" if allow_single_key => {
                let _ = self.host.borrow_mut().delete_selected();
                self.notify_all(cx);
            }
            _ => {}
        }
    }
}

impl Render for EditorWorkspace {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(handle) = self.pending_restore_focus.take() {
            window.focus(&handle, cx);
        }
        let (
            stats,
            show_grid,
            status_text,
            gizmo_tool,
            gizmo_space,
            editor_mode,
            scene_tabs,
        ) = {
            let h = self.host.borrow();
            (
                h.stats(),
                h.show_grid(),
                h.last_status().map(str::to_string),
                h.gizmo_tool(),
                h.gizmo_space(),
                h.editor_mode(),
                h.scene_tabs(),
            )
        };
        let is_2d = stats.mode == ViewportMode::Mode2D;
        let is_edit = editor_mode.is_edit();
        let show_gizmo_tools =
            matches!(self.center_mode, CenterViewMode::Scene | CenterViewMode::Split);
        let show_scene_tabs = show_gizmo_tools;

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
                    .when(show_gizmo_tools, |el| {
                        let (space_icon, space_label) = match gizmo_space {
                            GizmoSpace::World => (ICON_WORLD, "World Space"),
                            GizmoSpace::Local => (ICON_LOCAL, "Local Space"),
                        };
                        el.child(toolbar_icon_btn(
                            "tool-select",
                            ICON_SELECT,
                            "Select",
                            "Q",
                            gizmo_tool == GizmoTool::Select,
                            is_edit,
                            cx.listener(|this, _, _, cx| {
                                this.host.borrow_mut().set_gizmo_tool(GizmoTool::Select);
                                cx.notify();
                            }),
                        ))
                        .child(toolbar_icon_btn(
                            "tool-move",
                            ICON_MOVE,
                            "Move",
                            "W",
                            gizmo_tool == GizmoTool::Move,
                            is_edit,
                            cx.listener(|this, _, _, cx| {
                                this.host.borrow_mut().set_gizmo_tool(GizmoTool::Move);
                                cx.notify();
                            }),
                        ))
                        .child(toolbar_icon_btn(
                            "tool-rotate",
                            ICON_ROTATE,
                            "Rotate",
                            "E",
                            gizmo_tool == GizmoTool::Rotate,
                            is_edit,
                            cx.listener(|this, _, _, cx| {
                                this.host.borrow_mut().set_gizmo_tool(GizmoTool::Rotate);
                                cx.notify();
                            }),
                        ))
                        .child(toolbar_icon_btn(
                            "tool-scale",
                            ICON_SCALE,
                            "Scale",
                            "R",
                            gizmo_tool == GizmoTool::Scale,
                            is_edit,
                            cx.listener(|this, _, _, cx| {
                                this.host.borrow_mut().set_gizmo_tool(GizmoTool::Scale);
                                cx.notify();
                            }),
                        ))
                        .child(toolbar_icon_btn(
                            "tool-size",
                            ICON_SIZE,
                            "Size",
                            "T",
                            gizmo_tool == GizmoTool::Size,
                            is_edit,
                            cx.listener(|this, _, _, cx| {
                                this.host.borrow_mut().set_gizmo_tool(GizmoTool::Size);
                                cx.notify();
                            }),
                        ))
                        .child(toolbar_icon_btn(
                            "gizmo-space-toggle",
                            space_icon,
                            space_label,
                            "X",
                            gizmo_space == GizmoSpace::Local,
                            is_edit,
                            cx.listener(|this, _, _, cx| {
                                this.host.borrow_mut().toggle_gizmo_space();
                                this.save_active_project_session(cx);
                                cx.notify();
                            }),
                        ))
                        .child(div().w(px(1.0)).h(px(16.0)).bg(rgb(0x334155)))
                    })
                    .child(toolbar_icon_btn(
                        "grid-toggle-btn",
                        ICON_GRID,
                        if show_grid { "Hide Grid" } else { "Show Grid" },
                        "Ctrl+Shift+G",
                        show_grid,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().toggle_grid();
                            cx.notify();
                        }),
                    ))
                    .child({
                        let gizmo_mode = if is_edit {
                            DebugGizmoMode::Edit
                        } else {
                            DebugGizmoMode::Play
                        };
                        let (gizmos_active, has_mode_overrides) = {
                            let h = self.host.borrow();
                            let prefs = h.debug_gizmo_prefs();
                            (
                                prefs.resolve(gizmo_mode).enabled,
                                prefs.has_overrides(gizmo_mode),
                            )
                        };
                        let menu_open = self.active_menu == ActiveMenu::DebugGizmos;
                        let active = menu_open || gizmos_active;
                        let icon_color = if active { rgb(0xffffff) } else { rgb(0xd8dee9) };
                        div()
                            .id("gizmos-menu-btn")
                            .relative()
                            .h(px(22.0))
                            .px(px(6.0))
                            .rounded(px(4.0))
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(3.0))
                            .cursor_pointer()
                            .bg(if active {
                                rgb(0x3b82f6)
                            } else {
                                rgb(0x2b303b)
                            })
                            .hover(move |s| {
                                s.bg(if active {
                                    rgb(0x2563eb)
                                } else {
                                    rgb(0x363d4a)
                                })
                            })
                            .tooltip(|_window, cx| {
                                cx.new(|_| DockTooltip {
                                    label: "Debug Gizmos",
                                    shortcut: "",
                                })
                                .into()
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                let next = if this.active_menu == ActiveMenu::DebugGizmos {
                                    ActiveMenu::None
                                } else {
                                    ActiveMenu::DebugGizmos
                                };
                                this.set_active_menu(next, cx);
                            }))
                            .child(svg().path(ICON_GIZMOS).size(px(14.0)).text_color(icon_color))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(icon_color)
                                    .child("▾"),
                            )
                            .when(has_mode_overrides, |el| {
                                el.child(
                                    div()
                                        .w(px(5.0))
                                        .h(px(5.0))
                                        .rounded_full()
                                        .bg(rgb(0xfbbf24))
                                        .absolute()
                                        .top(px(2.0))
                                        .right(px(2.0)),
                                )
                            })
                    })
                    .child(div().w(px(1.0)).h(px(16.0)).bg(rgb(0x334155)))
                    .child(toolbar_icon_btn(
                        "view-scene-btn",
                        ICON_SCENE,
                        "Scene",
                        "Ctrl+1",
                        self.center_mode == CenterViewMode::Scene,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.set_center_mode(CenterViewMode::Scene, cx);
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_icon_btn(
                        "view-code-btn",
                        ICON_CODE,
                        "Code",
                        "Ctrl+2",
                        self.center_mode == CenterViewMode::Code,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.set_center_mode(CenterViewMode::Code, cx);
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_icon_btn(
                        "view-split-btn",
                        ICON_SPLIT,
                        "Split",
                        "Ctrl+3",
                        self.center_mode == CenterViewMode::Split,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.set_center_mode(CenterViewMode::Split, cx);
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_icon_btn(
                        "view-input-map-btn",
                        ICON_INPUT,
                        "Input",
                        "Ctrl+4",
                        self.center_mode == CenterViewMode::InputMap,
                        true,
                        cx.listener(|this, _, window, cx| {
                            this.set_center_mode(CenterViewMode::InputMap, cx);
                            if this.action_map_editor.read(cx).file_path().is_none() {
                                cx.update_entity(&this.action_map_editor, |ed, cx| {
                                    ed.open_project_default(cx);
                                });
                            }
                            let fh = this.action_map_editor.read(cx).focus_handle();
                            window.focus(&fh, cx);
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_icon_btn(
                        "view-svg-anim-btn",
                        ICON_MODE_2D,
                        "Animation",
                        "Ctrl+5",
                        self.center_mode == CenterViewMode::SvgAnim,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.set_center_mode(CenterViewMode::SvgAnim, cx);
                            cx.notify();
                        }),
                    ))
                    .child(toolbar_icon_btn(
                        "view-sound-cue-btn",
                        ICON_SLIDERS,
                        "Cue",
                        "Sound Cue Editor",
                        self.center_mode == CenterViewMode::SoundCue,
                        true,
                        cx.listener(|this, _, window, cx| {
                            this.set_center_mode(CenterViewMode::SoundCue, cx);
                            cx.update_entity(&this.sound_cue_editor, |ed, _| {
                                ed.refresh_available_clips();
                            });
                            let fh = this.sound_cue_editor.read(cx).focus_handle();
                            window.focus(&fh, cx);
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .child(toolbar_icon_btn(
                        "mode-2d-btn",
                        ICON_MODE_2D,
                        "2D Mode",
                        "",
                        is_2d,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().set_viewport_mode(ViewportMode::Mode2D);
                            this.notify_all(cx);
                        }),
                    ))
                    .child(toolbar_icon_btn(
                        "mode-3d-btn",
                        ICON_MODE_3D,
                        "3D Mode",
                        "",
                        !is_2d,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.host.borrow_mut().set_viewport_mode(ViewportMode::Mode3D);
                            this.notify_all(cx);
                        }),
                    )),
            );

        let is_anim_mode = self.center_mode == CenterViewMode::SvgAnim;
        let hierarchy_open = self.left_panel == Some(LeftDockPanel::Hierarchy);
        let svg_components_open =
            is_anim_mode && self.left_panel == Some(LeftDockPanel::SvgComponents);
        let assets_open = self.bottom_panel == Some(BottomDockPanel::Assets);
        let console_open = self.bottom_panel == Some(BottomDockPanel::Console);
        let audio_mixer_open = self.bottom_panel == Some(BottomDockPanel::AudioMixer);
        let dopesheet_open = is_anim_mode && self.bottom_panel == Some(BottomDockPanel::Dopesheet);
        let inspector_open = self.right_panel == Some(RightDockPanel::Inspector);
        let comp_inspector_open =
            is_anim_mode && self.right_panel == Some(RightDockPanel::ComponentInspector);

        let status_bar = div()
            .h(px(26.0))
            .w_full()
            .px(px(6.0))
            .flex()
            .items_center()
            .justify_between()
            .bg(rgb(0x181a20))
            .border_t_1()
            .border_color(rgb(0x2e3340))
            .text_xs()
            .text_color(rgb(0x94a3b8))
            // Left cluster: left-pane dock selector + status text
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .child(dock_icon_btn(
                        "dock-left-hierarchy",
                        ICON_HIERARCHY,
                        "Hierarchy",
                        "Ctrl+Shift+H",
                        hierarchy_open,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.toggle_left_panel(LeftDockPanel::Hierarchy, cx);
                        }),
                    ))
                    .child(dock_icon_btn(
                        "dock-left-svg-components",
                        ICON_MODE_2D,
                        "SVG Components & Slots",
                        "",
                        svg_components_open,
                        is_anim_mode,
                        cx.listener(|this, _, _, cx| {
                            this.toggle_left_panel(LeftDockPanel::SvgComponents, cx);
                        }),
                    ))
                    .child(status_bar_divider())
                    .child(
                        div()
                            .min_w_0()
                            .text_color(if status_text.is_some() {
                                rgb(0xcbd5e1)
                            } else {
                                rgb(0x64748b)
                            })
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .child(status_text.unwrap_or_else(|| {
                                "LMB: Pick/Gizmo | RMB/MMB: Pan | Scroll: Zoom | Q/W/E/R: Tools | F: Focus"
                                    .to_string()
                            })),
                    ),
            )
            // Center cluster: viewport statistics
            .child(
                div()
                    .flex_shrink_0()
                    .px(px(8.0))
                    .text_color(rgb(0x9aa4b2))
                    .whitespace_nowrap()
                    .child(format!(
                        "{} | {}x{} | ({:.1}, {:.1}) {:.2}x | Grid: {}u ({:.0}px) | F{}",
                        stats.mode.label(),
                        stats.viewport_size.0,
                        stats.viewport_size.1,
                        stats.camera_center.x,
                        stats.camera_center.y,
                        stats.camera_zoom,
                        format_grid_step(stats.grid_step),
                        stats.grid_game_px,
                        stats.frame_count,
                    )),
            )
            // Right cluster: publish progress + asset loading status + sink info + center-bottom dock icons + right dock icons
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .items_center()
                    .justify_end()
                    .gap(px(4.0))
                    .when_some(stats.publish_progress, |el, progress| {
                        let pct = (progress.fraction() * 100.0).round() as u32;
                        el.child(
                            div()
                                .id("status-publish-progress")
                                .flex_shrink_0()
                                .flex()
                                .items_center()
                                .gap(px(6.0))
                                .px(px(6.0))
                                .rounded(px(3.0))
                                .cursor_pointer()
                                .hover(|s| s.bg(rgb(0x262b36)))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    if this.publish_modal.is_none() {
                                        this.open_publish_modal(cx);
                                    }
                                }))
                                .child(
                                    div()
                                        .text_color(rgb(0x93c5fd))
                                        .whitespace_nowrap()
                                        .child(format!(
                                            "Publishing: {} ({pct}%)",
                                            progress.stage.label()
                                        )),
                                )
                                .child(status_progress_bar(64.0, progress.fraction())),
                        )
                        .child(status_bar_divider())
                    })
                    .when(stats.asset_progress.is_loading(), |el| {
                        let progress = stats.asset_progress;
                        el.child(
                            div()
                                .id("status-asset-loading")
                                .flex_shrink_0()
                                .flex()
                                .items_center()
                                .gap(px(6.0))
                                .px(px(6.0))
                                .child(
                                    div()
                                        .text_color(rgb(0x93c5fd))
                                        .whitespace_nowrap()
                                        .child(format!(
                                            "Loading {}/{}",
                                            progress.completed, progress.total
                                        )),
                                )
                                .child(status_progress_bar(64.0, progress.fraction())),
                        )
                        .child(status_bar_divider())
                    })
                    .child(
                        div()
                            .px(px(4.0))
                            .text_color(rgb(0x64748b))
                            .child(format!("Sink: {}", stats.sink_name)),
                    )
                    .child(status_bar_divider())
                    .child(dock_icon_btn(
                        "dock-bottom-assets",
                        ICON_ASSETS,
                        "Assets",
                        "Ctrl+J",
                        assets_open,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.toggle_bottom_panel(BottomDockPanel::Assets, cx);
                        }),
                    ))
                    .child(dock_icon_btn(
                        "dock-bottom-console",
                        ICON_CONSOLE,
                        "Console",
                        "Ctrl+`",
                        console_open,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.toggle_bottom_panel(BottomDockPanel::Console, cx);
                        }),
                    ))
                    .child(dock_icon_btn(
                        "dock-bottom-audio-mixer",
                        ICON_GIZMOS,
                        "Audio Mixer",
                        "",
                        audio_mixer_open,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.toggle_bottom_panel(BottomDockPanel::AudioMixer, cx);
                        }),
                    ))
                    .child(dock_icon_btn(
                        "dock-bottom-dopesheet",
                        ICON_GRID,
                        "Dopesheet",
                        "",
                        dopesheet_open,
                        is_anim_mode,
                        cx.listener(|this, _, _, cx| {
                            this.toggle_bottom_panel(BottomDockPanel::Dopesheet, cx);
                        }),
                    ))
                    .child(status_bar_divider())
                    .child(dock_icon_btn(
                        "dock-right-inspector",
                        ICON_INSPECTOR,
                        "Inspector",
                        "Ctrl+Shift+I",
                        inspector_open,
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.toggle_right_panel(RightDockPanel::Inspector, cx);
                        }),
                    ))
                    .child(dock_icon_btn(
                        "dock-right-comp-inspector",
                        ICON_SIZE,
                        "Component Inspector",
                        "",
                        comp_inspector_open,
                        is_anim_mode,
                        cx.listener(|this, _, _, cx| {
                            this.toggle_right_panel(RightDockPanel::ComponentInspector, cx);
                        }),
                    )),
            );

        let active_hierarchy = self
            .active_resize
            .is_some_and(|d| d.handle == ResizeHandle::Hierarchy);
        let active_inspector = self
            .active_resize
            .is_some_and(|d| d.handle == ResizeHandle::Inspector);

        let mut root = div()
            .relative()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(0x15171c))
            .text_color(rgb(0xe5e9f0))
            .capture_key_down(cx.listener(Self::on_capture_key_down))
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
        let renaming_scene_id = self.scene_rename_state.as_ref().map(|s| s.scene_id);
        let scene_rename_error = self
            .scene_rename_state
            .as_ref()
            .and_then(|s| s.error.clone());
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
            let raw_title = tab.title;
            let tab_label = if tab.is_dirty {
                format!("{raw_title}*")
            } else {
                raw_title.clone()
            };
            let is_renaming_this = renaming_scene_id == Some(scene_id);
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
            let border = if is_renaming_this || tab.is_active {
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
                );

            if is_renaming_this {
                let styled = self
                    .scene_rename_state
                    .as_ref()
                    .map(|s| s.input.styled_text());
                tab_el = tab_el.child(
                    div()
                        .id(("scene-tab-rename-input", idx))
                        .track_focus(&self.scene_rename_focus_handle)
                        .cursor(CursorStyle::IBeam)
                        .on_key_down(cx.listener(Self::on_scene_rename_key_down))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, event: &MouseDownEvent, window, cx| {
                                cx.stop_propagation();
                                window.focus(&this.scene_rename_focus_handle, cx);
                                if let Some(s) = this.scene_rename_state.as_mut() {
                                    s.input.set_cursor_from_mouse(
                                        event.position,
                                        event.modifiers.shift,
                                    );
                                    cx.notify();
                                }
                            }),
                        )
                        .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                            this.cancel_scene_rename(cx);
                        }))
                        .px(px(6.0))
                        .py(px(1.0))
                        .min_w(px(110.0))
                        .rounded(px(3.0))
                        .bg(rgb(0x14171f))
                        .border_1()
                        .border_color(rgb(0x3b82f6))
                        .text_xs()
                        .text_color(rgb(0xffffff))
                        .children(styled),
                );
            } else {
                tab_el = tab_el.child(tab_label);
                if is_edit {
                    let rename_title = raw_title.clone();
                    let rename_title_ctx = raw_title;
                    tab_el = tab_el
                        .cursor_pointer()
                        .hover(|s| s.bg(rgb(0x2d3545)))
                        .on_click(cx.listener(move |this, event: &gpui::ClickEvent, window, cx| {
                            if event.click_count() >= 2 {
                                this.begin_scene_rename(
                                    scene_id,
                                    rename_title.clone(),
                                    Some(window),
                                    cx,
                                );
                            } else if let Err(err) =
                                this.host.borrow_mut().switch_to_scene(scene_id)
                            {
                                log::error!("Switch scene failed: {err}");
                            }
                            this.notify_all(cx);
                        }))
                        .on_mouse_down(
                            MouseButton::Right,
                            cx.listener(move |this, _, window, cx| {
                                cx.stop_propagation();
                                this.begin_scene_rename(
                                    scene_id,
                                    rename_title_ctx.clone(),
                                    Some(window),
                                    cx,
                                );
                            }),
                        );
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
            }

            scene_tab_bar = scene_tab_bar.child(tab_el);
        }

        scene_tab_bar = scene_tab_bar.child(toolbar_btn(
            "scene-tab-add",
            "+ New Scene",
            false,
            is_edit,
            cx.listener(|this, _, window, cx| {
                let add_res = this.host.borrow_mut().add_new_scene();
                if let Err(err) = add_res {
                    log::error!("Add new scene failed: {err}");
                } else {
                    this.save_active_project_session(cx);
                    this.begin_active_scene_rename(Some(window), cx);
                }
                this.notify_all(cx);
            }),
        ));

        let has_project = self.host.borrow().has_active_project();
        let active_project_root = self
            .host
            .borrow()
            .active_project()
            .map(|p| p.root().to_path_buf());

        let workspace_body = if has_project {
            div()
                .track_focus(&self.focus_handle)
                .on_key_down(cx.listener(Self::on_key_down))
                .flex_1()
                .min_h_0()
                .w_full()
                .flex()
                .flex_col()
                .child(toolbar)
                .when(show_scene_tabs, |el| {
                    el.child(scene_tab_bar)
                        .when_some(scene_rename_error, |el, err| {
                            el.child(
                                div()
                                    .px(px(10.0))
                                    .py(px(3.0))
                                    .bg(rgb(0x450a0a))
                                    .border_b_1()
                                    .border_color(rgb(0x7f1d1d))
                                    .text_xs()
                                    .text_color(rgb(0xfecaca))
                                    .child(err),
                            )
                        })
                })
                .child(
                    div()
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .flex()
                        .flex_row()
                        .overflow_hidden()
                        // Left Dock (full height between top bar and status bar)
                        .when_some(self.left_panel, |el, panel| {
                            el.child(
                                div()
                                    .w(px(self.hierarchy_width))
                                    .h_full()
                                    .flex_shrink_0()
                                    .overflow_hidden()
                                    .child(match panel {
                                        LeftDockPanel::Hierarchy => {
                                            self.hierarchy.clone().into_any_element()
                                        }
                                        LeftDockPanel::SvgComponents => {
                                            self.svg_components.clone().into_any_element()
                                        }
                                    }),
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
                        })
                        // Center column: primary view + nested center-bottom dock
                        .child({
                            let active_split = self
                                .active_resize
                                .is_some_and(|d| d.handle == ResizeHandle::CenterSplit);
                            let active_bottom = self
                                .active_resize
                                .is_some_and(|d| d.handle == ResizeHandle::Bottom);
                            let center_view = match self.center_mode {
                                CenterViewMode::Scene => div()
                                    .flex_1()
                                    .min_h_0()
                                    .w_full()
                                    .overflow_hidden()
                                    .child(self.viewport.clone()),
                                CenterViewMode::Code => div()
                                    .flex_1()
                                    .min_h_0()
                                    .w_full()
                                    .overflow_hidden()
                                    .child(self.script_editor.clone()),
                                CenterViewMode::InputMap => div()
                                    .flex_1()
                                    .min_h_0()
                                    .w_full()
                                    .overflow_hidden()
                                    .child(self.action_map_editor.clone()),
                                CenterViewMode::SvgAnim => div()
                                    .flex_1()
                                    .min_h_0()
                                    .w_full()
                                    .overflow_hidden()
                                    .child(self.svg_anim_studio.clone()),
                                CenterViewMode::SoundCue => div()
                                    .flex_1()
                                    .min_h_0()
                                    .w_full()
                                    .overflow_hidden()
                                    .child(self.sound_cue_editor.clone()),
                                CenterViewMode::Split => {
                                    let left_pct = self.split_ratio;
                                    let right_pct = 1.0 - self.split_ratio;
                                    div()
                                        .flex_1()
                                        .min_h_0()
                                        .w_full()
                                        .flex()
                                        .flex_row()
                                        .overflow_hidden()
                                        .child(
                                            div()
                                                .flex_grow(1.0)
                                                .flex_shrink(1.0)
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
                                                .flex_grow(1.0)
                                                .flex_shrink(1.0)
                                                .flex_basis(gpui::relative(right_pct))
                                                .min_w_0()
                                                .h_full()
                                                .overflow_hidden()
                                                .child(self.script_editor.clone()),
                                        )
                                }
                            };

                            div()
                                .flex_1()
                                .min_w_0()
                                .h_full()
                                .flex()
                                .flex_col()
                                .overflow_hidden()
                                .child(center_view)
                                .when_some(self.bottom_panel, |el, panel| {
                                    let panel_body = match panel {
                                        BottomDockPanel::Assets => div()
                                            .h(px(self.bottom_height))
                                            .w_full()
                                            .flex_shrink_0()
                                            .bg(rgb(0x191c23))
                                            .border_t_1()
                                            .border_color(rgb(0x2e3340))
                                            .overflow_hidden()
                                            .child(self.asset_browser.clone()),
                                        BottomDockPanel::Console => div()
                                            .h(px(self.bottom_height))
                                            .w_full()
                                            .flex_shrink_0()
                                            .bg(rgb(0x191c23))
                                            .border_t_1()
                                            .border_color(rgb(0x2e3340))
                                            .overflow_hidden()
                                            .child(self.console.clone()),
                                        BottomDockPanel::AudioMixer => div()
                                            .h(px(self.bottom_height))
                                            .w_full()
                                            .flex_shrink_0()
                                            .bg(rgb(0x191c23))
                                            .border_t_1()
                                            .border_color(rgb(0x2e3340))
                                            .overflow_hidden()
                                            .child(self.audio_mixer.clone()),
                                        BottomDockPanel::Dopesheet => div()
                                            .h(px(self.bottom_height))
                                            .w_full()
                                            .flex_shrink_0()
                                            .bg(rgb(0x14151a))
                                            .border_t_1()
                                            .border_color(rgb(0x2e3340))
                                            .overflow_hidden()
                                            .child(self.svg_dopesheet.clone()),
                                    };
                                    el.child(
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
                                                    this.begin_resize(
                                                        ResizeHandle::Bottom,
                                                        event,
                                                        cx,
                                                    );
                                                }),
                                            ),
                                    )
                                    .child(panel_body)
                                })
                        })
                        // Right Dock (full height between top bar and status bar)
                        .when_some(self.right_panel, |el, panel| {
                            el.child(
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
                                    .child(match panel {
                                        RightDockPanel::Inspector => {
                                            self.inspector.clone().into_any_element()
                                        }
                                        RightDockPanel::ComponentInspector => {
                                            self.svg_component_inspector.clone().into_any_element()
                                        }
                                    }),
                            )
                        }),
                )
                .child(status_bar)
        } else {
            self.render_welcome_hub(cx)
        };

        root = root.child(self.title_bar.clone()).child(workspace_body);

        if let ActiveMenu::MenuBar(top_menu) = self.active_menu {
            root = root.child(self.render_menu_bar_dropdown(top_menu, has_project, is_edit, cx));
        } else if self.active_menu == ActiveMenu::ProjectSwitcher {
            root = root.child(self.render_project_switcher(active_project_root.as_deref(), cx));
        } else if self.active_menu == ActiveMenu::PlayConfig {
            root = root.child(self.render_play_config_menu(cx));
        } else if self.active_menu == ActiveMenu::DebugGizmos {
            root = root.child(self.render_debug_gizmos_menu(cx));
        } else if let Some(req) = self.hierarchy_context_menu.clone() {
            let viewport_mode = self.host.borrow().viewport_mode();
            root = root.child(self.render_hierarchy_context_menu(
                &req,
                viewport_mode,
                is_edit,
                window,
                cx,
            ));
        } else if let Some(req) = self.scripts_context_menu {
            root = root.child(self.render_scripts_context_menu(
                &req,
                has_project,
                window,
                cx,
            ));
        }

        if self.quick_input.read(cx).is_open() {
            root = root.child(self.quick_input.clone());
        }

        if self.new_project_modal.is_some() {
            root = root.child(self.render_new_project_modal(cx));
        }
        if self.delete_project_modal.is_some() {
            root = root.child(self.render_delete_project_modal(cx));
        }
        if self.publish_modal.is_some() {
            root = root.child(self.render_publish_modal(cx));
        }

        root
    }
}

impl EditorWorkspace {
    fn render_welcome_hub(&mut self, cx: &mut Context<Self>) -> gpui::Div {
        self.prune_missing_recents();
        let recents = self.session.recent_projects.clone();
        let err_msg = self.project_error.clone();

        let mut recent_list = div().flex().flex_col().gap(px(4.0)).w_full();
        if recents.is_empty() {
            recent_list = recent_list.child(
                div()
                    .py(px(12.0))
                    .text_xs()
                    .text_color(rgb(0x64748b))
                    .child("No recent projects yet. Create a new project or open an existing folder."),
            );
        } else {
            for (idx, entry) in recents.into_iter().enumerate() {
                let open_path = entry.path.clone();
                let delete_path = entry.path.clone();
                let delete_name = entry.name.clone();
                let remove_path = entry.path.clone();
                let path_display = entry.path.to_string_lossy().into_owned();
                recent_list = recent_list.child(
                    div()
                        .w_full()
                        .px(px(10.0))
                        .py(px(7.0))
                        .rounded(px(5.0))
                        .bg(rgb(0x1f232d))
                        .hover(|s| s.bg(rgb(0x282e3b)))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(8.0))
                        .child(
                            div()
                                .id(("hub-recent-open", idx))
                                .flex_1()
                                .min_w_0()
                                .cursor_pointer()
                                .flex()
                                .flex_col()
                                .gap(px(2.0))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.open_project_at_path(&open_path, cx);
                                }))
                                .child(
                                    div()
                                        .text_sm()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgb(0xe5e9f0))
                                        .child(entry.name),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(0x64748b))
                                        .child(path_display),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(4.0))
                                .child(
                                    div()
                                        .id(("hub-recent-delete", idx))
                                        .px(px(6.0))
                                        .py(px(2.0))
                                        .rounded(px(3.0))
                                        .cursor_pointer()
                                        .text_xs()
                                        .text_color(rgb(0x94a3b8))
                                        .hover(|s| s.bg(rgb(0x7f1d1d)).text_color(rgb(0xfecaca)))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.request_delete_project(
                                                delete_name.clone(),
                                                delete_path.clone(),
                                                cx,
                                            );
                                        }))
                                        .child("Delete"),
                                )
                                .child(
                                    div()
                                        .id(("hub-recent-rm", idx))
                                        .px(px(6.0))
                                        .py(px(2.0))
                                        .rounded(px(3.0))
                                        .cursor_pointer()
                                        .text_xs()
                                        .text_color(rgb(0x64748b))
                                        .hover(|s| s.bg(rgb(0x334155)).text_color(rgb(0xe2e8f0)))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.session.remove_project(&remove_path);
                                            this.session.save();
                                            cx.notify();
                                        }))
                                        .child("×"),
                                ),
                        ),
                );
            }
        }

        div()
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::on_key_down))
            .flex_1()
            .min_h_0()
            .w_full()
            .bg(rgb(0x15171c))
            .flex()
            .items_center()
            .justify_center()
            .p(px(24.0))
            .child(
                div()
                    .w(px(560.0))
                    .p(px(24.0))
                    .rounded(px(8.0))
                    .bg(rgb(0x1b1e26))
                    .border_1()
                    .border_color(rgb(0x2e3340))
                    .flex()
                    .flex_col()
                    .gap(px(16.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(10.0))
                            .child(
                                img(gpui::ImageSource::Resource(gpui::Resource::Embedded(
                                    ICON_REPLICANT_LOGO.into(),
                                )))
                                    .w(px(32.0))
                                    .h(px(32.0))
                                    .flex_shrink_0(),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .text_base()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(rgb(0xf1f5f9))
                                            .child("Replicant Project Hub"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(0x94a3b8))
                                            .child("Each project has its own isolated assets, scenes, and Rust scripts directory."),
                                    ),
                            ),
                    )
                    .when_some(err_msg, |el, msg| {
                        el.child(
                            div()
                                .px(px(10.0))
                                .py(px(8.0))
                                .rounded(px(4.0))
                                .bg(rgb(0x451a1a))
                                .border_1()
                                .border_color(rgb(0x991b1b))
                                .text_xs()
                                .text_color(rgb(0xfecaca))
                                .child(msg),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .id("hub-new-project-btn")
                                    .px(px(14.0))
                                    .py(px(7.0))
                                    .rounded(px(5.0))
                                    .bg(rgb(0x3b82f6))
                                    .hover(|s| s.bg(rgb(0x2563eb)))
                                    .cursor_pointer()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xffffff))
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.open_new_project_modal(Some(window), cx);
                                    }))
                                    .child("+ New Project"),
                            )
                            .child(
                                div()
                                    .id("hub-open-project-btn")
                                    .px(px(14.0))
                                    .py(px(7.0))
                                    .rounded(px(5.0))
                                    .bg(rgb(0x2b303b))
                                    .hover(|s| s.bg(rgb(0x363d4a)))
                                    .cursor_pointer()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xe5e9f0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.prompt_open_project_dialog(cx);
                                    }))
                                    .child("Open Project..."),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x94a3b8))
                                    .child("RECENT PROJECTS"),
                            )
                            .child(recent_list),
                    ),
            )
    }

    fn render_debug_gizmos_menu(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let prefs = self.host.borrow().debug_gizmo_prefs();
        let tab = self.debug_gizmo_tab;
        let active_mode = match tab {
            DebugGizmoTab::Shared => None,
            DebugGizmoTab::Edit => Some(DebugGizmoMode::Edit),
            DebugGizmoTab::Play => Some(DebugGizmoMode::Play),
        };

        let is_checked = |cat: DebugGizmoCategory| -> bool {
            match active_mode {
                None => prefs.shared(cat),
                Some(m) => prefs.resolve_raw(m, cat),
            }
        };
        let is_overridden = |cat: DebugGizmoCategory| -> bool {
            active_mode.is_some_and(|m| prefs.overrides(m).get(cat).is_some())
        };
        let has_tab_overrides = active_mode.is_some_and(|m| prefs.has_overrides(m));

        let render_tab = |id: &'static str, label: &'static str, target: DebugGizmoTab, cx: &mut Context<Self>| {
            let active = tab == target;
            div()
                .id(id)
                .flex_1()
                .py(px(4.0))
                .rounded(px(4.0))
                .cursor_pointer()
                .flex()
                .items_center()
                .justify_center()
                .text_xs()
                .font_weight(if active { FontWeight::SEMIBOLD } else { FontWeight::NORMAL })
                .bg(if active { rgb(0x2d3544) } else { rgba(0x00000000) })
                .text_color(if active { rgb(0xf1f5f9) } else { rgb(0x94a3b8) })
                .hover(|s| s.bg(rgb(0x28303e)))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.debug_gizmo_tab = target;
                    cx.notify();
                }))
                .child(label)
        };

        let render_row = |id: &'static str,
                          reset_id: &'static str,
                          label: &'static str,
                          swatch: Option<u32>,
                          cat: DebugGizmoCategory,
                          cx: &mut Context<Self>| {
            let checked = is_checked(cat);
            let overridden = is_overridden(cat);
            div()
                .id(id)
                .mx(px(4.0))
                .px(px(8.0))
                .py(px(5.0))
                .rounded(px(4.0))
                .cursor_pointer()
                .hover(|s| s.bg(rgb(0x2d3544)))
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .on_click(cx.listener(move |this, _, _, cx| {
                    let next = !checked;
                    {
                        let mut h = this.host.borrow_mut();
                        match active_mode {
                            None => h.set_debug_gizmo_shared(cat, next),
                            Some(m) => h.set_debug_gizmo_override(m, cat, Some(next)),
                        }
                    }
                    this.sync_debug_gizmos_session();
                    this.notify_all(cx);
                }))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.0))
                        .child(
                            div()
                                .w(px(14.0))
                                .h(px(14.0))
                                .rounded(px(3.0))
                                .border_1()
                                .border_color(if checked {
                                    rgb(0x3b82f6)
                                } else {
                                    rgb(0x475569)
                                })
                                .bg(if checked {
                                    rgb(0x3b82f6)
                                } else {
                                    rgb(0x161922)
                                })
                                .flex()
                                .items_center()
                                .justify_center()
                                .text_xs()
                                .text_color(rgb(0xffffff))
                                .child(if checked { "✓" } else { "" }),
                        )
                        .when_some(swatch, |el, color| {
                            el.child(
                                div()
                                    .w(px(8.0))
                                    .h(px(8.0))
                                    .rounded_full()
                                    .bg(rgb(color)),
                            )
                        })
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(0xe5e9f0))
                                .child(label),
                        ),
                )
                .when(overridden, |el| {
                    el.child(
                        div()
                            .id(reset_id)
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(4.0))
                            .px(px(4.0))
                            .rounded(px(3.0))
                            .hover(|s| s.bg(rgb(0x3b4252)))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                if let Some(m) = active_mode {
                                    this.host
                                        .borrow_mut()
                                        .set_debug_gizmo_override(m, cat, None);
                                    this.sync_debug_gizmos_session();
                                    this.notify_all(cx);
                                }
                            }))
                            .child(
                                div()
                                    .w(px(5.0))
                                    .h(px(5.0))
                                    .rounded_full()
                                    .bg(rgb(0x3b82f6)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x94a3b8))
                                    .child("×"),
                            ),
                    )
                })
        };

        let show_cameras_row = tab != DebugGizmoTab::Play;
        let cameras_label = if tab == DebugGizmoTab::Shared {
            "Cameras (Edit only)"
        } else {
            "Cameras"
        };

        div()
            .id("debug-gizmos-popover")
            .absolute()
            .top(px(TITLE_BAR_HEIGHT + 34.0 + 2.0))
            .left(px(195.0))
            .w(px(248.0))
            .py(px(6.0))
            .rounded(px(6.0))
            .bg(rgb(0x20242e))
            .border_1()
            .border_color(rgb(0x333b4a))
            .flex()
            .flex_col()
            .gap(px(2.0))
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(menu_section_label("Debug Gizmos"))
            .child(
                div()
                    .mx(px(6.0))
                    .mb(px(4.0))
                    .p(px(2.0))
                    .rounded(px(5.0))
                    .bg(rgb(0x161922))
                    .flex()
                    .flex_row()
                    .gap(px(2.0))
                    .child(render_tab("gizmos-tab-shared", "Shared", DebugGizmoTab::Shared, cx))
                    .child(render_tab("gizmos-tab-edit", "Edit", DebugGizmoTab::Edit, cx))
                    .child(render_tab("gizmos-tab-play", "Play", DebugGizmoTab::Play, cx)),
            )
            .child(render_row(
                "gizmo-row-master",
                "gizmo-reset-master",
                "Enable Debug Gizmos",
                None,
                DebugGizmoCategory::Master,
                cx,
            ))
            .child(div().mx(px(8.0)).my(px(2.0)).h(px(1.0)).bg(rgb(0x2e3340)))
            .child(render_row(
                "gizmo-row-colliders",
                "gizmo-reset-colliders",
                "Colliders",
                Some(0x34e65a),
                DebugGizmoCategory::Colliders,
                cx,
            ))
            .child(render_row(
                "gizmo-row-occluders",
                "gizmo-reset-occluders",
                "Light Occluders",
                Some(0x38bdf8),
                DebugGizmoCategory::LightOccluders,
                cx,
            ))
            .child(render_row(
                "gizmo-row-lights",
                "gizmo-reset-lights",
                "Lights",
                Some(0xfbbf24),
                DebugGizmoCategory::Lights,
                cx,
            ))
            .child(render_row(
                "gizmo-row-audio",
                "gizmo-reset-audio",
                "Audio",
                Some(0xff9919),
                DebugGizmoCategory::Audio,
                cx,
            ))
            .when(show_cameras_row, |el| {
                el.child(render_row(
                    "gizmo-row-cameras",
                    "gizmo-reset-cameras",
                    cameras_label,
                    Some(0x5ad2f0),
                    DebugGizmoCategory::Cameras,
                    cx,
                ))
            })
            .when(has_tab_overrides, |el| {
                el.child(div().mx(px(8.0)).my(px(2.0)).h(px(1.0)).bg(rgb(0x2e3340)))
                    .child(
                        div()
                            .id("gizmos-reset-all-overrides")
                            .mx(px(6.0))
                            .px(px(8.0))
                            .py(px(4.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .hover(|s| s.bg(rgb(0x2d3544)))
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .flex()
                            .items_center()
                            .justify_center()
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(m) = active_mode {
                                    this.host.borrow_mut().clear_debug_gizmo_overrides(m);
                                    this.sync_debug_gizmos_session();
                                    this.notify_all(cx);
                                }
                            }))
                            .child("Reset Overrides to Shared"),
                    )
            })
    }

    fn render_play_config_menu(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let (
            show_colliders_in_play,
            show_light_occluders_in_play,
            show_lights_in_play,
            show_audio_in_play,
        ) = {
            let h = self.host.borrow();
            let resolved = h.debug_gizmo_prefs().resolve(DebugGizmoMode::Play);
            (
                resolved.colliders,
                resolved.light_occluders,
                resolved.lights,
                resolved.audio,
            )
        };
        let right_offset = if cfg!(target_os = "windows") || cfg!(target_os = "linux") {
            px(144.0)
        } else {
            px(10.0)
        };

        let render_toggle_row = |id: &'static str,
                                 label: &'static str,
                                 checked: bool,
                                 on_toggle: Box<dyn Fn(&mut Self, &mut Context<Self>)>,
                                 cx: &mut Context<Self>| {
            div()
                .id(id)
                .mx(px(4.0))
                .px(px(8.0))
                .py(px(5.0))
                .rounded(px(4.0))
                .cursor_pointer()
                .hover(|s| s.bg(rgb(0x2d3544)))
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .on_click(cx.listener(move |this, _, _, cx| {
                    on_toggle(this, cx);
                }))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.0))
                        .child(
                            div()
                                .w(px(14.0))
                                .h(px(14.0))
                                .rounded(px(3.0))
                                .border_1()
                                .border_color(if checked {
                                    rgb(0x3b82f6)
                                } else {
                                    rgb(0x475569)
                                })
                                .bg(if checked {
                                    rgb(0x3b82f6)
                                } else {
                                    rgb(0x161922)
                                })
                                .flex()
                                .items_center()
                                .justify_center()
                                .text_xs()
                                .text_color(rgb(0xffffff))
                                .child(if checked { "✓" } else { "" }),
                        )
                        .child(div().text_xs().text_color(rgb(0xe5e9f0)).child(label)),
                )
        };

        div()
            .id("play-config-popover")
            .absolute()
            .top(px(TITLE_BAR_HEIGHT + 2.0))
            .right(right_offset)
            .w(px(230.0))
            .py(px(4.0))
            .rounded(px(6.0))
            .bg(rgb(0x20242e))
            .border_1()
            .border_color(rgb(0x333b4a))
            .flex()
            .flex_col()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(menu_section_label("Play Configuration"))
            .child(render_toggle_row(
                "play-config-show-collision-debug",
                "Show Collision Debug",
                show_colliders_in_play,
                Box::new(|this, cx| {
                    this.toggle_play_colliders(cx);
                }),
                cx,
            ))
            .child(render_toggle_row(
                "play-config-show-light-occluders",
                "Show Light Occluders",
                show_light_occluders_in_play,
                Box::new(|this, cx| {
                    let current = this
                        .host
                        .borrow()
                        .debug_gizmo_prefs()
                        .resolve_raw(DebugGizmoMode::Play, DebugGizmoCategory::LightOccluders);
                    this.host.borrow_mut().set_debug_gizmo_override(
                        DebugGizmoMode::Play,
                        DebugGizmoCategory::LightOccluders,
                        Some(!current),
                    );
                    this.sync_debug_gizmos_session();
                    this.notify_all(cx);
                }),
                cx,
            ))
            .child(render_toggle_row(
                "play-config-show-lights",
                "Show Lights",
                show_lights_in_play,
                Box::new(|this, cx| {
                    let current = this
                        .host
                        .borrow()
                        .debug_gizmo_prefs()
                        .resolve_raw(DebugGizmoMode::Play, DebugGizmoCategory::Lights);
                    this.host.borrow_mut().set_debug_gizmo_override(
                        DebugGizmoMode::Play,
                        DebugGizmoCategory::Lights,
                        Some(!current),
                    );
                    this.sync_debug_gizmos_session();
                    this.notify_all(cx);
                }),
                cx,
            ))
            .child(render_toggle_row(
                "play-config-show-audio",
                "Show Audio Debug",
                show_audio_in_play,
                Box::new(|this, cx| {
                    let current = this
                        .host
                        .borrow()
                        .debug_gizmo_prefs()
                        .resolve_raw(DebugGizmoMode::Play, DebugGizmoCategory::Audio);
                    this.host.borrow_mut().set_debug_gizmo_override(
                        DebugGizmoMode::Play,
                        DebugGizmoCategory::Audio,
                        Some(!current),
                    );
                    this.sync_debug_gizmos_session();
                    this.notify_all(cx);
                }),
                cx,
            ))
    }

    fn render_hierarchy_context_menu(
        &self,
        req: &HierarchyContextMenuRequest,
        viewport_mode: ViewportMode,
        is_edit: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        const MENU_WIDTH: f32 = 220.0;
        const MARGIN: f32 = 8.0;

        let estimated_height = match viewport_mode {
            ViewportMode::Mode2D => {
                if req.parent.is_some() {
                    390.0
                } else {
                    315.0
                }
            }
            ViewportMode::Mode3D => {
                if req.parent.is_some() {
                    290.0
                } else {
                    215.0
                }
            }
        };

        let win_size = window.viewport_size();
        let win_w = f32::from(win_size.width);
        let win_h = f32::from(win_size.height);
        let raw_x = f32::from(req.position.x);
        let raw_y = f32::from(req.position.y);
        let left = raw_x.clamp(MARGIN, (win_w - MENU_WIDTH - MARGIN).max(MARGIN));
        let top = raw_y.clamp(
            TITLE_BAR_HEIGHT + 2.0,
            (win_h - estimated_height - MARGIN).max(TITLE_BAR_HEIGHT + 2.0),
        );

        let parent = req.parent;
        let header_label = match (&req.parent, &req.parent_name) {
            (Some(_), Some(name)) if !name.is_empty() => format!("Add Child to \"{name}\""),
            (Some(_), _) => "Add Child to Entity".to_string(),
            (None, _) => "Add Entity to Root".to_string(),
        };

        let mut menu = div()
            .id("hierarchy-context-menu")
            .absolute()
            .top(px(top))
            .left(px(left))
            .w(px(MENU_WIDTH))
            .py(px(4.0))
            .rounded(px(6.0))
            .bg(rgb(0x20242e))
            .border_1()
            .border_color(rgb(0x333b4a))
            .flex()
            .flex_col()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
            .child(
                div()
                    .px(px(12.0))
                    .pt(px(4.0))
                    .pb(px(3.0))
                    .text_xs()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(rgb(0x93c5fd))
                    .overflow_hidden()
                    .whitespace_nowrap()
                    .child(header_label),
            )
            .child(menu_divider())
            .child(menu_section_label("General"))
            .child(menu_item(
                "hier-ctx-empty",
                "Empty Entity",
                None,
                is_edit,
                cx.listener(move |this, _, _, cx| {
                    this.spawn_entity_from_hierarchy_menu(EntityPreset::Empty, parent, cx);
                }),
            ));

        match viewport_mode {
            ViewportMode::Mode2D => {
                menu = menu
                    .child(menu_divider())
                    .child(menu_section_label("Shapes"))
                    .child(menu_item(
                        "hier-ctx-sprite",
                        "Sprite",
                        None,
                        is_edit,
                        cx.listener(move |this, _, _, cx| {
                            this.spawn_entity_from_hierarchy_menu(
                                EntityPreset::Sprite2d,
                                parent,
                                cx,
                            );
                        }),
                    ))
                    .child(menu_item(
                        "hier-ctx-circle",
                        "Circle",
                        None,
                        is_edit,
                        cx.listener(move |this, _, _, cx| {
                            this.spawn_entity_from_hierarchy_menu(
                                EntityPreset::Circle2d,
                                parent,
                                cx,
                            );
                        }),
                    ))
                    .child(menu_item(
                        "hier-ctx-triangle",
                        "Triangle",
                        None,
                        is_edit,
                        cx.listener(move |this, _, _, cx| {
                            this.spawn_entity_from_hierarchy_menu(
                                EntityPreset::Triangle2d,
                                parent,
                                cx,
                            );
                        }),
                    ))
                    .child(menu_item(
                        "hier-ctx-hexagon",
                        "Hexagon",
                        None,
                        is_edit,
                        cx.listener(move |this, _, _, cx| {
                            this.spawn_entity_from_hierarchy_menu(
                                EntityPreset::Hexagon2d,
                                parent,
                                cx,
                            );
                        }),
                    ))
                    .child(menu_divider())
                    .child(menu_section_label("Lighting"))
                    .child(menu_item(
                        "hier-ctx-point-light-2d",
                        "Point Light",
                        None,
                        is_edit,
                        cx.listener(move |this, _, _, cx| {
                            this.spawn_entity_from_hierarchy_menu(
                                EntityPreset::PointLight2d,
                                parent,
                                cx,
                            );
                        }),
                    ))
                    .child(menu_item(
                        "hier-ctx-spot-light-2d",
                        "Spot Light",
                        None,
                        is_edit,
                        cx.listener(move |this, _, _, cx| {
                            this.spawn_entity_from_hierarchy_menu(
                                EntityPreset::SpotLight2d,
                                parent,
                                cx,
                            );
                        }),
                    ))
                    .child(menu_item(
                        "hier-ctx-frustum-light-2d",
                        "Frustum Light",
                        None,
                        is_edit,
                        cx.listener(move |this, _, _, cx| {
                            this.spawn_entity_from_hierarchy_menu(
                                EntityPreset::FrustumLight2d,
                                parent,
                                cx,
                            );
                        }),
                    ))
                    .child(menu_divider())
                    .child(menu_section_label("Camera"))
                    .child(menu_item(
                        "hier-ctx-camera-2d",
                        "Camera 2D",
                        None,
                        is_edit,
                        cx.listener(move |this, _, _, cx| {
                            this.spawn_entity_from_hierarchy_menu(
                                EntityPreset::Camera2d,
                                parent,
                                cx,
                            );
                        }),
                    ));
            }
            ViewportMode::Mode3D => {
                menu = menu
                    .child(menu_divider())
                    .child(menu_section_label("Lighting"))
                    .child(menu_item(
                        "hier-ctx-directional-light",
                        "Directional Light",
                        None,
                        is_edit,
                        cx.listener(move |this, _, _, cx| {
                            this.spawn_entity_from_hierarchy_menu(
                                EntityPreset::DirectionalLight,
                                parent,
                                cx,
                            );
                        }),
                    ))
                    .child(menu_item(
                        "hier-ctx-point-light-3d",
                        "Point Light",
                        None,
                        is_edit,
                        cx.listener(move |this, _, _, cx| {
                            this.spawn_entity_from_hierarchy_menu(
                                EntityPreset::PointLight3d,
                                parent,
                                cx,
                            );
                        }),
                    ))
                    .child(menu_item(
                        "hier-ctx-spot-light-3d",
                        "Spot Light",
                        None,
                        is_edit,
                        cx.listener(move |this, _, _, cx| {
                            this.spawn_entity_from_hierarchy_menu(
                                EntityPreset::SpotLight3d,
                                parent,
                                cx,
                            );
                        }),
                    ))
                    .child(menu_divider())
                    .child(menu_section_label("Camera"))
                    .child(menu_item(
                        "hier-ctx-camera-3d",
                        "Camera 3D",
                        None,
                        is_edit,
                        cx.listener(move |this, _, _, cx| {
                            this.spawn_entity_from_hierarchy_menu(
                                EntityPreset::Camera3d,
                                parent,
                                cx,
                            );
                        }),
                    ));
            }
        }

        if let Some(target_entity) = req.parent {
            let focus_item = if req.parent_is_focus_root {
                menu_item(
                    "hier-ctx-exit-focus",
                    "Exit Focus Mode",
                    Some("Esc"),
                    is_edit,
                    cx.listener(|this, _, _, cx| {
                        this.hierarchy_context_menu = None;
                        this.host.borrow_mut().exit_entity_focus();
                        this.notify_all(cx);
                    }),
                )
                .into_any_element()
            } else {
                menu_item(
                    "hier-ctx-focus-entity",
                    "Focus Entity",
                    Some("Ctrl+E"),
                    is_edit,
                    cx.listener(move |this, _, _, cx| {
                        this.hierarchy_context_menu = None;
                        let _ = this.host.borrow_mut().enter_entity_focus(target_entity);
                        this.notify_all(cx);
                    }),
                )
                .into_any_element()
            };
            menu = menu
                .child(menu_divider())
                .child(menu_section_label("Entity"))
                .child(focus_item)
                .child(menu_item(
                    "hier-ctx-duplicate",
                    "Duplicate Subtree",
                    Some("Ctrl+D"),
                    is_edit && !req.parent_is_focus_root,
                    cx.listener(move |this, _, _, cx| {
                        this.hierarchy_context_menu = None;
                        let _ = this
                            .host
                            .borrow_mut()
                            .duplicate_entity(target_entity, Default::default());
                        this.notify_all(cx);
                    }),
                ))
                .child(menu_item(
                    "hier-ctx-unparent",
                    "Unparent",
                    None,
                    is_edit && req.parent_has_parent && !req.parent_is_focus_root,
                    cx.listener(move |this, _, _, cx| {
                        this.hierarchy_context_menu = None;
                        let _ = this.host.borrow_mut().reparent_entity(target_entity, None);
                        this.notify_all(cx);
                    }),
                ))
                .child(menu_item(
                    "hier-ctx-delete",
                    "Delete Entity",
                    Some("Del"),
                    is_edit && !req.parent_is_focus_root,
                    cx.listener(move |this, _, _, cx| {
                        this.hierarchy_context_menu = None;
                        let mut host = this.host.borrow_mut();
                        host.select_entity(Some(target_entity));
                        let _ = host.delete_selected();
                        drop(host);
                        this.notify_all(cx);
                    }),
                ))
                .child(menu_divider())
                .child(menu_section_label("Prefab"));

            if req.parent_is_prefab_instance {
                menu = menu
                    .child(menu_item(
                        "hier-ctx-open-prefab-src",
                        "Open Prefab Source",
                        None,
                        is_edit,
                        cx.listener(move |this, _, _, cx| {
                            this.hierarchy_context_menu = None;
                            let _ = this
                                .host
                                .borrow_mut()
                                .open_prefab_source_for_entity(target_entity);
                            this.notify_all(cx);
                        }),
                    ))
                    .child(menu_item(
                        "hier-ctx-apply-prefab",
                        "Apply Overrides",
                        None,
                        is_edit,
                        cx.listener(move |this, _, _, cx| {
                            this.hierarchy_context_menu = None;
                            let _ = this
                                .host
                                .borrow_mut()
                                .apply_prefab_overrides(target_entity);
                            this.notify_all(cx);
                        }),
                    ))
                    .child(menu_item(
                        "hier-ctx-revert-prefab",
                        "Revert Overrides",
                        None,
                        is_edit,
                        cx.listener(move |this, _, _, cx| {
                            this.hierarchy_context_menu = None;
                            let _ = this
                                .host
                                .borrow_mut()
                                .revert_prefab_overrides(target_entity);
                            this.notify_all(cx);
                        }),
                    ))
                    .child(menu_item(
                        "hier-ctx-make-independent",
                        "Make Independent",
                        None,
                        is_edit,
                        cx.listener(move |this, _, _, cx| {
                            this.hierarchy_context_menu = None;
                            let _ = this
                                .host
                                .borrow_mut()
                                .make_prefab_independent(target_entity);
                            this.notify_all(cx);
                        }),
                    ));
            } else {
                let default_rel = format!(
                    "prefabs/{}.rprefab.ron",
                    req.parent_name
                        .as_deref()
                        .unwrap_or("Entity")
                        .trim()
                        .replace(' ', "_")
                );
                menu = menu.child(menu_item(
                    "hier-ctx-create-prefab",
                    "Create Prefab From Subtree",
                    None,
                    is_edit,
                    cx.listener(move |this, _, _, cx| {
                        this.hierarchy_context_menu = None;
                        let _ = this
                            .host
                            .borrow_mut()
                            .create_prefab_from_entity(target_entity, &default_rel);
                        this.notify_all(cx);
                    }),
                ));
            }
        }

        div()
            .id("hierarchy-context-menu-backdrop")
            .absolute()
            .inset_0()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                }),
            )
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                }),
            )
            .child(menu)
    }

    fn render_scripts_context_menu(
        &self,
        req: &ScriptsContextMenuRequest,
        has_project: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        const MENU_WIDTH: f32 = 220.0;
        const ESTIMATED_HEIGHT: f32 = 100.0;
        const MARGIN: f32 = 8.0;

        let win_size = window.viewport_size();
        let win_w = f32::from(win_size.width);
        let win_h = f32::from(win_size.height);
        let left = f32::from(req.position.x).clamp(MARGIN, (win_w - MENU_WIDTH - MARGIN).max(MARGIN));
        let top = f32::from(req.position.y).clamp(
            TITLE_BAR_HEIGHT + 2.0,
            (win_h - ESTIMATED_HEIGHT - MARGIN).max(TITLE_BAR_HEIGHT + 2.0),
        );

        let menu = div()
            .id("scripts-context-menu")
            .absolute()
            .top(px(top))
            .left(px(left))
            .w(px(MENU_WIDTH))
            .py(px(4.0))
            .rounded(px(6.0))
            .bg(rgb(0x20242e))
            .border_1()
            .border_color(rgb(0x333b4a))
            .flex()
            .flex_col()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
            .child(menu_section_label("Scripts"))
            .child(menu_item(
                "scripts-ctx-new-ecs",
                "New ECS Script",
                None,
                has_project,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    let res = this.host.borrow_mut().create_ecs_system_script();
                    match res {
                        Ok(_) => this.open_pending_created_script(cx),
                        Err(err) => log::error!("Failed to create global ECS script: {err}"),
                    }
                    this.notify_all(cx);
                }),
            ))
            .child(menu_item(
                "scripts-ctx-new-behavior",
                "New Behavior Script",
                None,
                has_project,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    let res = this.host.borrow_mut().create_entity_behavior_script();
                    match res {
                        Ok(_) => this.open_pending_created_script(cx),
                        Err(err) => log::error!("Create behavior script failed: {err}"),
                    }
                    this.notify_all(cx);
                }),
            ));

        div()
            .id("scripts-context-menu-backdrop")
            .absolute()
            .inset_0()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                }),
            )
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                }),
            )
            .child(menu)
    }

    fn render_menu_bar_dropdown(
        &self,
        top_menu: TopMenu,
        has_project: bool,
        is_edit: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let base_left = if cfg!(target_os = "macos") {
            76.0
        } else {
            8.0
        };

        let menu = match top_menu {
            TopMenu::Replicant => self
                .render_replicant_menu(px(base_left), cx)
                .into_any_element(),
            TopMenu::File => self
                .render_file_menu(
                    px(base_left + REPLICANT_MENU_WIDTH + MENU_BAR_GAP),
                    has_project,
                    is_edit,
                    cx,
                )
                .into_any_element(),
            TopMenu::View => self
                .render_view_menu(
                    px(base_left
                        + REPLICANT_MENU_WIDTH
                        + MENU_BAR_GAP
                        + FILE_MENU_WIDTH
                        + MENU_BAR_GAP),
                    cx,
                )
                .into_any_element(),
            TopMenu::Scene => self
                .render_scene_menu(
                    px(base_left
                        + REPLICANT_MENU_WIDTH
                        + MENU_BAR_GAP
                        + FILE_MENU_WIDTH
                        + MENU_BAR_GAP
                        + VIEW_MENU_WIDTH
                        + MENU_BAR_GAP),
                    has_project,
                    is_edit,
                    cx,
                )
                .into_any_element(),
            TopMenu::Editor => self
                .render_editor_menu(
                    px(base_left
                        + REPLICANT_MENU_WIDTH
                        + MENU_BAR_GAP
                        + FILE_MENU_WIDTH
                        + MENU_BAR_GAP
                        + VIEW_MENU_WIDTH
                        + MENU_BAR_GAP
                        + SCENE_MENU_WIDTH
                        + MENU_BAR_GAP),
                    cx,
                )
                .into_any_element(),
        };

        div()
            .id("menu-bar-backdrop")
            .absolute()
            .top(px(TITLE_BAR_HEIGHT))
            .left_0()
            .right_0()
            .bottom_0()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                }),
            )
            .child(menu)
    }

    fn render_replicant_menu(
        &self,
        left_offset: gpui::Pixels,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .id("replicant-menu-popover")
            .absolute()
            .top(px(2.0))
            .left(left_offset)
            .w(px(220.0))
            .py(px(4.0))
            .rounded(px(6.0))
            .bg(rgb(0x20242e))
            .border_1()
            .border_color(rgb(0x333b4a))
            .flex()
            .flex_col()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(menu_item(
                "menu-quit",
                "Quit Replicant",
                None,
                true,
                cx.listener(|this, _, _, cx| {
                    this.save_active_project_session(cx);
                    this.session.save();
                    cx.quit();
                }),
            ))
    }

    fn render_view_menu(
        &self,
        left_offset: gpui::Pixels,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let (is_2d, show_grid, adaptive_grid, grid_spacing, active_cam_ppu, has_active_cam) = {
            let h = self.host.borrow();
            let (ppu, has_cam) = h.active_camera_ppu();
            (
                h.viewport_mode() == ViewportMode::Mode2D,
                h.show_grid(),
                h.adaptive_grid(),
                h.grid_spacing(),
                ppu,
                has_cam,
            )
        };

        div()
            .id("view-menu-popover")
            .absolute()
            .top(px(2.0))
            .left(left_offset)
            .w(px(230.0))
            .py(px(4.0))
            .rounded(px(6.0))
            .bg(rgb(0x20242e))
            .border_1()
            .border_color(rgb(0x333b4a))
            .flex()
            .flex_col()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(menu_section_label("Viewport Mode"))
            .child(menu_item(
                "menu-view-mode-2d",
                if is_2d { "2D Mode  •" } else { "2D Mode" },
                None,
                true,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.host.borrow_mut().set_viewport_mode(ViewportMode::Mode2D);
                    this.notify_all(cx);
                }),
            ))
            .child(menu_item(
                "menu-view-mode-3d",
                if !is_2d { "3D Mode  •" } else { "3D Mode" },
                None,
                true,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.host.borrow_mut().set_viewport_mode(ViewportMode::Mode3D);
                    this.notify_all(cx);
                }),
            ))
            .child(menu_divider())
            .child(menu_section_label("Viewport"))
            .child(menu_item(
                "menu-view-grid",
                if show_grid { "Grid  •" } else { "Grid" },
                Some("Ctrl+Shift+G"),
                true,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.host.borrow_mut().toggle_grid();
                    cx.notify();
                }),
            ))
            .child(menu_item(
                "menu-view-adaptive-grid",
                if adaptive_grid {
                    "Adaptive Grid  •"
                } else {
                    "Adaptive Grid"
                },
                None,
                true,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.host.borrow_mut().toggle_adaptive_grid();
                    cx.notify();
                }),
            ))
            .when(!adaptive_grid, |el| {
                let presets = [0.25_f32, 0.5, 1.0, 2.0, 4.0];
                let px_presets = [8.0_f32, 16.0, 32.0, 64.0];
                let cam_label = if has_active_cam {
                    format!("Active Cam: {:.0} px/u", active_cam_ppu)
                } else {
                    format!("Default Cam: {:.0} px/u", active_cam_ppu)
                };
                el.child(
                    div()
                        .px(px(10.0))
                        .pt(px(2.0))
                        .text_size(px(10.0))
                        .text_color(rgb(0x6b7280))
                        .child(cam_label),
                )
                .child(
                    div()
                        .px(px(10.0))
                        .py(px(3.0))
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .child(
                            div()
                                .text_size(px(10.0))
                                .text_color(rgb(0x8b95a5))
                                .mr(px(2.0))
                                .child("Unit:"),
                        )
                        .children(presets.into_iter().map(|preset| {
                            let active = (grid_spacing - preset).abs() < 1e-4;
                            let id = format!("menu-grid-unit-{}", (preset * 100.0) as u32);
                            let label = format_grid_step(preset);
                            div()
                                .id(gpui::SharedString::from(id))
                                .px(px(5.0))
                                .py(px(2.0))
                                .rounded(px(3.0))
                                .text_size(px(10.0))
                                .cursor_pointer()
                                .bg(if active { rgb(0x3b82f6) } else { rgb(0x2a303d) })
                                .text_color(if active { rgb(0xffffff) } else { rgb(0xc9d1d9) })
                                .hover(|s| s.bg(if active { rgb(0x3b82f6) } else { rgb(0x374151) }))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.host.borrow_mut().set_grid_spacing(preset);
                                        cx.notify();
                                    }),
                                )
                                .child(label)
                        })),
                )
                .child(
                    div()
                        .px(px(10.0))
                        .py(px(3.0))
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .child(
                            div()
                                .text_size(px(10.0))
                                .text_color(rgb(0x8b95a5))
                                .mr(px(2.0))
                                .child("Px:"),
                        )
                        .children(px_presets.into_iter().map(|px_val| {
                            let target_spacing = (px_val / active_cam_ppu).max(0.0625);
                            let active = (grid_spacing - target_spacing).abs() < 1e-3;
                            let id = format!("menu-grid-px-{}", px_val as u32);
                            let label = format!("{:.0}", px_val);
                            div()
                                .id(gpui::SharedString::from(id))
                                .px(px(5.0))
                                .py(px(2.0))
                                .rounded(px(3.0))
                                .text_size(px(10.0))
                                .cursor_pointer()
                                .bg(if active { rgb(0x3b82f6) } else { rgb(0x2a303d) })
                                .text_color(if active { rgb(0xffffff) } else { rgb(0xc9d1d9) })
                                .hover(|s| s.bg(if active { rgb(0x3b82f6) } else { rgb(0x374151) }))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.host.borrow_mut().set_grid_spacing_pixels(px_val);
                                        cx.notify();
                                    }),
                                )
                                .child(label)
                        })),
                )
            })
            .child(menu_item(
                "menu-view-reset-camera",
                "Reset Camera",
                Some("Ctrl+0"),
                true,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.host.borrow_mut().reset_camera();
                    cx.notify();
                }),
            ))
            .child(menu_divider())
            .child(menu_section_label("Center View"))
            .child(menu_item(
                "menu-view-scene",
                if self.center_mode == CenterViewMode::Scene {
                    "Scene  •"
                } else {
                    "Scene"
                },
                Some("Ctrl+1"),
                true,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.set_center_mode(CenterViewMode::Scene, cx);
                    cx.notify();
                }),
            ))
            .child(menu_item(
                "menu-view-code",
                if self.center_mode == CenterViewMode::Code {
                    "Code  •"
                } else {
                    "Code"
                },
                Some("Ctrl+2"),
                true,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.set_center_mode(CenterViewMode::Code, cx);
                    cx.notify();
                }),
            ))
            .child(menu_item(
                "menu-view-split",
                if self.center_mode == CenterViewMode::Split {
                    "Split  •"
                } else {
                    "Split"
                },
                Some("Ctrl+3"),
                true,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.set_center_mode(CenterViewMode::Split, cx);
                    cx.notify();
                }),
            ))
            .child(menu_item(
                "menu-view-input",
                if self.center_mode == CenterViewMode::InputMap {
                    "Input  •"
                } else {
                    "Input"
                },
                Some("Ctrl+4"),
                true,
                cx.listener(|this, _, window, cx| {
                    this.close_menus(cx);
                    this.set_center_mode(CenterViewMode::InputMap, cx);
                    if this.action_map_editor.read(cx).file_path().is_none() {
                        cx.update_entity(&this.action_map_editor, |ed, cx| {
                            ed.open_project_default(cx);
                        });
                    }
                    let fh = this.action_map_editor.read(cx).focus_handle();
                    window.focus(&fh, cx);
                    cx.notify();
                }),
            ))
            .child(menu_item(
                "menu-view-svg-anim",
                if self.center_mode == CenterViewMode::SvgAnim {
                    "Animation  •"
                } else {
                    "Animation"
                },
                Some("Ctrl+5"),
                true,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.set_center_mode(CenterViewMode::SvgAnim, cx);
                    cx.notify();
                }),
            ))
    }

    fn render_scene_menu(
        &self,
        left_offset: gpui::Pixels,
        has_project: bool,
        is_edit: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let enabled = has_project && is_edit;
        let (gizmo_tool, gizmo_space, is_focused) = {
            let h = self.host.borrow();
            (h.gizmo_tool(), h.gizmo_space(), h.is_in_focus_mode())
        };
        let space_label = match (gizmo_space, is_focused) {
            (GizmoSpace::World, true) => "Focus Space (Switch to Local)",
            (GizmoSpace::Local, true) => "Local Space (Switch to Focus)",
            (GizmoSpace::World, false) => "World Space (Switch to Local)",
            (GizmoSpace::Local, false) => "Local Space (Switch to World)",
        };

        div()
            .id("scene-menu-popover")
            .absolute()
            .top(px(2.0))
            .left(left_offset)
            .w(px(240.0))
            .py(px(4.0))
            .rounded(px(6.0))
            .bg(rgb(0x20242e))
            .border_1()
            .border_color(rgb(0x333b4a))
            .flex()
            .flex_col()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(menu_section_label("Transform"))
            .child(menu_item(
                "menu-gizmo-select",
                if gizmo_tool == GizmoTool::Select {
                    "Select Tool  •"
                } else {
                    "Select Tool"
                },
                Some("Q"),
                enabled,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.host.borrow_mut().set_gizmo_tool(GizmoTool::Select);
                    this.notify_all(cx);
                }),
            ))
            .child(menu_item(
                "menu-gizmo-move",
                if gizmo_tool == GizmoTool::Move {
                    "Move Tool  •"
                } else {
                    "Move Tool"
                },
                Some("W"),
                enabled,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.host.borrow_mut().set_gizmo_tool(GizmoTool::Move);
                    this.notify_all(cx);
                }),
            ))
            .child(menu_item(
                "menu-gizmo-rotate",
                if gizmo_tool == GizmoTool::Rotate {
                    "Rotate Tool  •"
                } else {
                    "Rotate Tool"
                },
                Some("E"),
                enabled,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.host.borrow_mut().set_gizmo_tool(GizmoTool::Rotate);
                    this.notify_all(cx);
                }),
            ))
            .child(menu_item(
                "menu-gizmo-scale",
                if gizmo_tool == GizmoTool::Scale {
                    "Scale Tool  •"
                } else {
                    "Scale Tool"
                },
                Some("R"),
                enabled,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.host.borrow_mut().set_gizmo_tool(GizmoTool::Scale);
                    this.notify_all(cx);
                }),
            ))
            .child(menu_item(
                "menu-gizmo-size",
                if gizmo_tool == GizmoTool::Size {
                    "Size Tool  •"
                } else {
                    "Size Tool"
                },
                Some("T"),
                enabled,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.host.borrow_mut().set_gizmo_tool(GizmoTool::Size);
                    this.notify_all(cx);
                }),
            ))
            .child(menu_divider())
            .child(menu_section_label("Coordinate Space"))
            .child(menu_item(
                "menu-gizmo-space",
                space_label,
                Some("X"),
                enabled,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.host.borrow_mut().toggle_gizmo_space();
                    this.save_active_project_session(cx);
                    this.notify_all(cx);
                }),
            ))
    }

    fn render_editor_menu(
        &self,
        left_offset: gpui::Pixels,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let (has_active_script, is_formatting, format_on_save) = {
            let ed = self.script_editor.read(cx);
            (
                ed.has_open_tabs(),
                ed.is_formatting(),
                ed.format_on_save(),
            )
        };

        div()
            .id("editor-menu-popover")
            .absolute()
            .top(px(2.0))
            .left(left_offset)
            .w(px(260.0))
            .py(px(4.0))
            .rounded(px(6.0))
            .bg(rgb(0x20242e))
            .border_1()
            .border_color(rgb(0x333b4a))
            .flex()
            .flex_col()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(menu_section_label("Navigation"))
            .child(menu_item(
                "menu-editor-find",
                "Find in Script",
                Some("Ctrl+F"),
                has_active_script,
                cx.listener(|this, _, window, cx| {
                    this.close_menus(cx);
                    let search_open = this.script_editor.read(cx).is_search_open();
                    if search_open {
                        cx.update_entity(&this.script_editor, |ed, cx| {
                            ed.close_search(Some(window), cx);
                        });
                    } else {
                        if this.center_mode == CenterViewMode::Scene {
                            this.center_mode = CenterViewMode::Split;
                        }
                        cx.update_entity(&this.script_editor, |ed, cx| {
                            ed.open_search(false, Some(window), cx);
                        });
                        let focus = this.script_editor.read(cx).search_focus_handle().clone();
                        window.focus(&focus, cx);
                    }
                    this.notify_all(cx);
                }),
            ))
            .child(menu_item(
                "menu-editor-hover",
                "Show Hover Information",
                Some("Ctrl+K"),
                has_active_script,
                cx.listener(|this, _, window, cx| {
                    this.close_menus(cx);
                    if this.center_mode == CenterViewMode::Scene {
                        this.center_mode = CenterViewMode::Split;
                    }
                    cx.update_entity(&this.script_editor, |ed, cx| {
                        ed.trigger_hover();
                        cx.notify();
                    });
                    let focus = this.script_editor.read(cx).focus_handle().clone();
                    window.focus(&focus, cx);
                    this.notify_all(cx);
                }),
            ))
            .child(menu_item(
                "menu-editor-definition",
                "Go to Definition",
                Some("F12"),
                has_active_script,
                cx.listener(|this, _, window, cx| {
                    this.close_menus(cx);
                    if this.center_mode == CenterViewMode::Scene {
                        this.center_mode = CenterViewMode::Split;
                    }
                    cx.update_entity(&this.script_editor, |ed, cx| {
                        ed.trigger_definition();
                        cx.notify();
                    });
                    let focus = this.script_editor.read(cx).focus_handle().clone();
                    window.focus(&focus, cx);
                    this.notify_all(cx);
                }),
            ))
            .child(menu_divider())
            .child(menu_section_label("Formatting & Build"))
            .child(menu_item(
                "menu-editor-format",
                if is_formatting {
                    "Formatting Document..."
                } else {
                    "Format Document"
                },
                Some("Shift+Alt+F"),
                has_active_script && !is_formatting,
                cx.listener(|this, _, window, cx| {
                    this.close_menus(cx);
                    cx.update_entity(&this.script_editor, |ed, cx| {
                        ed.format_active(cx);
                    });
                    let focus = this.script_editor.read(cx).focus_handle().clone();
                    window.focus(&focus, cx);
                    this.notify_all(cx);
                }),
            ))
            .child(menu_item(
                "menu-editor-format-on-save",
                "Format on Save",
                Some(if format_on_save {
                    "Enabled"
                } else {
                    "Disabled"
                }),
                true,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    let next = !this.session.format_on_save;
                    this.session.format_on_save = next;
                    this.session.save();
                    cx.update_entity(&this.script_editor, |ed, cx| {
                        ed.set_format_on_save(next);
                        cx.notify();
                    });
                    this.notify_all(cx);
                }),
            ))
            .child(menu_item(
                "menu-editor-save-and-build",
                "Save and Build Script",
                Some("Ctrl+S"),
                has_active_script,
                cx.listener(|this, _, window, cx| {
                    this.close_menus(cx);
                    cx.update_entity(&this.script_editor, |ed, cx| {
                        ed.save_active_and_build(cx);
                    });
                    let focus = this.script_editor.read(cx).focus_handle().clone();
                    window.focus(&focus, cx);
                    this.notify_all(cx);
                }),
            ))
    }

    fn render_file_menu(
        &self,
        left_offset: gpui::Pixels,
        has_project: bool,
        is_edit: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let recents: Vec<_> = self.session.recent_projects.iter().take(5).cloned().collect();

        let mut menu = div()
            .id("file-menu-popover")
            .absolute()
            .top(px(2.0))
            .left(left_offset)
            .w(px(250.0))
            .py(px(4.0))
            .rounded(px(6.0))
            .bg(rgb(0x20242e))
            .border_1()
            .border_color(rgb(0x333b4a))
            .flex()
            .flex_col()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(menu_section_label("Project"))
            .child(menu_item(
                "menu-new-project",
                "New Project...",
                Some("Ctrl+Shift+N"),
                true,
                cx.listener(|this, _, window, cx| {
                    this.open_new_project_modal(Some(window), cx);
                }),
            ))
            .child(menu_item(
                "menu-open-project",
                "Open Project...",
                Some("Ctrl+Alt+O"),
                true,
                cx.listener(|this, _, _, cx| {
                    this.prompt_open_project_dialog(cx);
                }),
            ))
            .child(menu_item(
                "menu-publish-game",
                "Publish Game...",
                Some("Ctrl+Alt+P"),
                has_project,
                cx.listener(|this, _, _, cx| {
                    this.open_publish_modal(cx);
                }),
            ))
            .child(menu_item(
                "menu-close-project",
                "Close Project",
                None,
                has_project,
                cx.listener(|this, _, _, cx| {
                    this.close_active_project(cx);
                }),
            ))
            .child(menu_item(
                "menu-delete-project",
                "Delete Project...",
                None,
                has_project,
                cx.listener(|this, _, _, cx| {
                    let active = this
                        .host
                        .borrow()
                        .active_project()
                        .map(|p| (p.name().to_owned(), p.root().to_path_buf()));
                    if let Some((name, path)) = active {
                        this.request_delete_project(name, path, cx);
                    }
                }),
            ));

        if !recents.is_empty() {
            menu = menu
                .child(menu_divider())
                .child(menu_section_label("Recent Projects"));
            for (idx, r) in recents.into_iter().enumerate() {
                let path = r.path.clone();
                menu = menu.child(menu_item_indexed(
                    ("menu-recent-proj", idx),
                    r.name,
                    None,
                    true,
                    cx.listener(move |this, _, _, cx| {
                        this.open_project_at_path(&path, cx);
                    }),
                ));
            }
        }

        menu = menu
            .child(menu_divider())
            .child(menu_section_label("Scene & Scripts"))
            .child(menu_item(
                "menu-new-scene",
                "New Scene",
                Some("Ctrl+T"),
                has_project && is_edit,
                cx.listener(|this, _, window, cx| {
                    this.close_menus(cx);
                    let add_res = this.host.borrow_mut().add_new_scene();
                    if let Err(err) = add_res {
                        log::error!("Add new scene failed: {err}");
                    } else {
                        this.save_active_project_session(cx);
                        this.begin_active_scene_rename(Some(window), cx);
                    }
                    this.notify_all(cx);
                }),
            ))
            .child(menu_item(
                "menu-save-scene",
                "Save Scene",
                Some("Ctrl+S"),
                has_project && is_edit,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.do_save(cx);
                }),
            ))
            .child(menu_item(
                "menu-open-all-scenes",
                "Open All Project Scenes",
                None,
                has_project && is_edit,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.do_open(cx);
                }),
            ))
            .child(menu_item(
                "menu-new-ecs-script",
                "New ECS Script",
                None,
                has_project,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    let res = this.host.borrow_mut().create_ecs_system_script();
                    match res {
                        Ok(_) => this.open_pending_created_script(cx),
                        Err(err) => log::error!("Failed to create global ECS script: {err}"),
                    }
                    this.notify_all(cx);
                }),
            ))
            .child(menu_item(
                "menu-new-behavior-script",
                "New Behavior Script",
                None,
                has_project,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    let res = this.host.borrow_mut().create_entity_behavior_script();
                    match res {
                        Ok(_) => this.open_pending_created_script(cx),
                        Err(err) => log::error!("Create behavior script failed: {err}"),
                    }
                    this.notify_all(cx);
                }),
            ))
            .child(menu_item(
                "menu-build-scripts",
                "Build Scripts",
                Some("Ctrl+B"),
                has_project,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    let _ = this.host.borrow_mut().build_scripts();
                    this.notify_all(cx);
                }),
            ))
            .child(menu_item(
                "menu-reveal-project",
                "Reveal Project Folder",
                None,
                has_project,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                    this.reveal_project_in_explorer();
                }),
            ));

        menu
    }

    fn render_project_switcher(
        &self,
        active_root: Option<&Path>,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let recents = self.session.recent_projects.clone();
        let left_offset = if cfg!(target_os = "macos") {
            px(124.0)
        } else {
            px(56.0)
        };

        let mut popover = div()
            .id("project-switcher-popover")
            .absolute()
            .top(px(TITLE_BAR_HEIGHT + 2.0))
            .left(left_offset)
            .w(px(300.0))
            .py(px(4.0))
            .rounded(px(6.0))
            .bg(rgb(0x20242e))
            .border_1()
            .border_color(rgb(0x333b4a))
            .flex()
            .flex_col()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(menu_section_label("Switch Project"));

        if recents.is_empty() {
            popover = popover.child(
                div()
                    .px(px(12.0))
                    .py(px(6.0))
                    .text_xs()
                    .text_color(rgb(0x64748b))
                    .child("No recent projects"),
            );
        } else {
            for (idx, r) in recents.into_iter().enumerate() {
                let is_current = active_root.is_some_and(|cur| cur == r.path);
                let path = r.path.clone();
                let path_str = r.path.to_string_lossy().into_owned();
                popover = popover.child(
                    div()
                        .id(("switcher-recent", idx))
                        .px(px(12.0))
                        .py(px(5.0))
                        .cursor_pointer()
                        .bg(if is_current {
                            rgb(0x293245)
                        } else {
                            rgb(0x20242e)
                        })
                        .hover(|s| s.bg(rgb(0x2d3546)))
                        .flex()
                        .flex_col()
                        .gap(px(1.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.open_project_at_path(&path, cx);
                        }))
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
                                        .child(r.name),
                                )
                                .when(is_current, |el| {
                                    el.child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(0x60a5fa))
                                            .child("Active"),
                                    )
                                }),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(0x64748b))
                                .child(path_str),
                        ),
                );
            }
        }

        popover = popover
            .child(menu_divider())
            .child(menu_item(
                "switcher-new-project",
                "+ New Project...",
                None,
                true,
                cx.listener(|this, _, window, cx| {
                    this.open_new_project_modal(Some(window), cx);
                }),
            ))
            .child(menu_item(
                "switcher-open-project",
                "Open Project...",
                None,
                true,
                cx.listener(|this, _, _, cx| {
                    this.prompt_open_project_dialog(cx);
                }),
            ));

        div()
            .id("project-switcher-backdrop")
            .absolute()
            .inset_0()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.close_menus(cx);
                }),
            )
            .child(popover)
    }

    fn render_new_project_modal(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let modal = self.new_project_modal.clone().unwrap_or_else(|| NewProjectModalState {
            name: String::new(),
            parent_dir: default_projects_parent_dir(),
            template: ProjectTemplate::Starter2d,
            error: None,
        });
        let slug = sanitize_project_dir_name(&modal.name);
        let preview_path = if slug.is_empty() {
            modal.parent_dir.display().to_string()
        } else {
            modal.parent_dir.join(&slug).display().to_string()
        };
        let is_starter = modal.template == ProjectTemplate::Starter2d;

        div()
            .id("new-project-modal-backdrop")
            .track_focus(&self.modal_focus_handle)
            .on_key_down(cx.listener(Self::on_modal_key_down))
            .absolute()
            .inset_0()
            .bg(rgba(0x0b0d12b8))
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.new_project_modal = None;
                    this.modal_cursor_blink.stop();
                    cx.notify();
                }),
            )
            .child(
                div()
                    .id("new-project-modal-card")
                    .w(px(460.0))
                    .p(px(20.0))
                    .rounded(px(8.0))
                    .bg(rgb(0x1d212a))
                    .border_1()
                    .border_color(rgb(0x333b4a))
                    .flex()
                    .flex_col()
                    .gap(px(14.0))
                    .on_mouse_down(MouseButton::Left, |_, window, cx| {
                        cx.stop_propagation();
                        let _ = window;
                    })
                    .child(
                        div()
                            .text_base()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xf1f5f9))
                            .child("New Replicant Project"),
                    )
                    // Name input
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x94a3b8))
                                    .child("Project Name (type to edit)"),
                            )
                            .child(
                                div()
                                    .id("modal-project-name-input")
                                    .px(px(10.0))
                                    .py(px(7.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(0x14171e))
                                    .border_1()
                                    .border_color(rgb(0x3b82f6))
                                    .text_sm()
                                    .text_color(rgb(0xe5e9f0))
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        window.focus(&this.modal_focus_handle, cx);
                                        this.modal_cursor_blink
                                            .reset(cx, |this| &mut this.modal_cursor_blink);
                                        cx.notify();
                                    }))
                                    .child(if modal.name.is_empty() {
                                        div()
                                            .flex()
                                            .items_center()
                                            .child(render_block_cursor(
                                                self.modal_cursor_blink.is_visible(),
                                                rgb(0xe5e9f0).into(),
                                            ))
                                            .child(
                                                div()
                                                    .text_color(rgb(0x64748b))
                                                    .child("Enter project name..."),
                                            )
                                    } else {
                                        div()
                                            .flex()
                                            .items_center()
                                            .child(modal.name)
                                            .child(render_block_cursor(
                                                self.modal_cursor_blink.is_visible(),
                                                rgb(0xe5e9f0).into(),
                                            ))
                                    }),
                            ),
                    )
                    // Location picker
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x94a3b8))
                                    .child("Parent Location"),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .px(px(10.0))
                                            .py(px(6.0))
                                            .rounded(px(4.0))
                                            .bg(rgb(0x14171e))
                                            .border_1()
                                            .border_color(rgb(0x2e3340))
                                            .text_xs()
                                            .text_color(rgb(0xcbd5e1))
                                            .child(modal.parent_dir.display().to_string()),
                                    )
                                    .child(
                                        div()
                                            .id("modal-browse-parent-btn")
                                            .px(px(10.0))
                                            .py(px(6.0))
                                            .rounded(px(4.0))
                                            .bg(rgb(0x2b303b))
                                            .hover(|s| s.bg(rgb(0x363d4a)))
                                            .cursor_pointer()
                                            .text_xs()
                                            .text_color(rgb(0xe5e9f0))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.prompt_new_project_parent_dialog(cx);
                                            }))
                                            .child("Browse..."),
                                    ),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x64748b))
                                    .child(format!("Project folder: {preview_path}")),
                            ),
                    )
                    // Template selector
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(div().text_xs().text_color(rgb(0x94a3b8)).child("Template"))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .child(
                                        div()
                                            .id("modal-template-starter")
                                            .px(px(10.0))
                                            .py(px(5.0))
                                            .rounded(px(4.0))
                                            .cursor_pointer()
                                            .text_xs()
                                            .bg(if is_starter {
                                                rgb(0x3b82f6)
                                            } else {
                                                rgb(0x2b303b)
                                            })
                                            .text_color(rgb(0xffffff))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                if let Some(m) = this.new_project_modal.as_mut() {
                                                    m.template = ProjectTemplate::Starter2d;
                                                }
                                                cx.notify();
                                            }))
                                            .child(ProjectTemplate::Starter2d.label()),
                                    )
                                    .child(
                                        div()
                                            .id("modal-template-empty")
                                            .px(px(10.0))
                                            .py(px(5.0))
                                            .rounded(px(4.0))
                                            .cursor_pointer()
                                            .text_xs()
                                            .bg(if !is_starter {
                                                rgb(0x3b82f6)
                                            } else {
                                                rgb(0x2b303b)
                                            })
                                            .text_color(rgb(0xffffff))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                if let Some(m) = this.new_project_modal.as_mut() {
                                                    m.template = ProjectTemplate::Empty;
                                                }
                                                cx.notify();
                                            }))
                                            .child(ProjectTemplate::Empty.label()),
                                    ),
                            ),
                    )
                    .when_some(modal.error, |el, err| {
                        el.child(
                            div()
                                .px(px(10.0))
                                .py(px(6.0))
                                .rounded(px(4.0))
                                .bg(rgb(0x451a1a))
                                .border_1()
                                .border_color(rgb(0x991b1b))
                                .text_xs()
                                .text_color(rgb(0xfecaca))
                                .child(err),
                        )
                    })
                    // Footer buttons
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_end()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .id("modal-cancel-btn")
                                    .px(px(12.0))
                                    .py(px(6.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(0x2b303b))
                                    .hover(|s| s.bg(rgb(0x363d4a)))
                                    .cursor_pointer()
                                    .text_xs()
                                    .text_color(rgb(0xe5e9f0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.new_project_modal = None;
                                        this.modal_cursor_blink.stop();
                                        cx.notify();
                                    }))
                                    .child("Cancel"),
                            )
                            .child(
                                div()
                                    .id("modal-create-btn")
                                    .px(px(12.0))
                                    .py(px(6.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(0x3b82f6))
                                    .hover(|s| s.bg(rgb(0x2563eb)))
                                    .cursor_pointer()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xffffff))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.create_project_from_modal(cx);
                                    }))
                                    .child("Create Project"),
                            ),
                    ),
            )
    }

    fn open_publish_modal(&mut self, cx: &mut Context<Self>) {
        self.close_menus(cx);
        let host = self.host.borrow();
        let Some(project) = host.active_project() else {
            return;
        };
        let pub_cfg = &project.manifest().publish;
        self.publish_modal = Some(PublishModalState {
            output_dir: project.default_dist_dir(),
            bundle_mode: pub_cfg.bundle_mode,
            dev_profile: false,
            macos_app_bundle: cfg!(target_os = "macos"),
            signed_macos_app: false,
            error: None,
        });
        cx.notify();
    }

    fn prompt_publish_output_dir_dialog(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Select Publish Output Folder".into()),
        });
        cx.spawn(async move |weak, cx| {
            if let Ok(Ok(Some(paths))) = rx.await
                && let Some(dir) = paths.into_iter().next()
            {
                let _ = weak.update(cx, |this, cx| {
                    if let Some(m) = this.publish_modal.as_mut() {
                        m.output_dir = dir;
                        m.error = None;
                    }
                    cx.notify();
                });
            }
        })
        .detach();
    }

    fn submit_publish_modal(&mut self, cx: &mut Context<Self>) {
        let Some(modal) = self.publish_modal.clone() else {
            return;
        };
        // Save the active scene before packing assets so published output includes latest edits.
        self.do_save(cx);
        if let Err(err) = self.host.borrow_mut().build_scripts() {
            log::error!("Failed to start script build before Publish: {err}");
        }
        let options = PublishOptions {
            output_dir: Some(modal.output_dir),
            bundle_mode_override: Some(modal.bundle_mode),
            dev_profile: modal.dev_profile,
            target_dir_override: None,
            macos_app_bundle: modal.macos_app_bundle,
            signed_macos_app: modal.signed_macos_app,
            size_threshold_override: None,
        };
        let result = self.host.borrow_mut().start_publish_game(options);
        match result {
            Ok(()) => {
                if let Some(m) = self.publish_modal.as_mut() {
                    m.error = None;
                }
                self.bottom_panel = Some(BottomDockPanel::Console);
                self.save_active_project_session(cx);
                self.notify_all(cx);
            }
            Err(err) => {
                if let Some(m) = self.publish_modal.as_mut() {
                    m.error = Some(err);
                }
                cx.notify();
            }
        }
    }

    fn render_publish_modal(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let Some(modal) = self.publish_modal.clone() else {
            return div().id("publish-modal-empty");
        };
        let host = self.host.borrow();
        let is_publishing = host.is_publishing();
        let publish_progress = host.publish_progress();
        let last_result = host.last_publish_result().cloned();
        let project_name = host
            .active_project()
            .map(|p| p.name().to_owned())
            .unwrap_or_else(|| "Game".to_string());
        drop(host);

        let is_single = modal.bundle_mode == AssetBundleMode::SingleBinary;
        let is_release = !modal.dev_profile;

        div()
            .id("publish-modal-backdrop")
            .absolute()
            .inset_0()
            .bg(rgba(0x0b0d12b8))
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.publish_modal = None;
                    cx.notify();
                }),
            )
            .child(
                div()
                    .id("publish-modal-card")
                    .w(px(500.0))
                    .p(px(20.0))
                    .rounded(px(8.0))
                    .bg(rgb(0x1d212a))
                    .border_1()
                    .border_color(rgb(0x333b4a))
                    .flex()
                    .flex_col()
                    .gap(px(14.0))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        div()
                            .text_base()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xf1f5f9))
                            .child(format!("Publish Game — {project_name}")),
                    )
                    // Bundle mode toggle
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x94a3b8))
                                    .child("Asset Packaging"),
                            )
                            .child(
                                div()
                                    .flex()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .id("publish-mode-single")
                                            .flex_1()
                                            .px(px(10.0))
                                            .py(px(6.0))
                                            .rounded(px(4.0))
                                            .bg(if is_single { rgb(0x2563eb) } else { rgb(0x252a35) })
                                            .cursor_pointer()
                                            .text_xs()
                                            .text_color(rgb(0xf1f5f9))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                if let Some(m) = this.publish_modal.as_mut() {
                                                    m.bundle_mode = AssetBundleMode::SingleBinary;
                                                }
                                                cx.notify();
                                            }))
                                            .child("Single Binary (Default)"),
                                    )
                                    .child(
                                        div()
                                            .id("publish-mode-sidecar")
                                            .flex_1()
                                            .px(px(10.0))
                                            .py(px(6.0))
                                            .rounded(px(4.0))
                                            .bg(if !is_single { rgb(0x2563eb) } else { rgb(0x252a35) })
                                            .cursor_pointer()
                                            .text_xs()
                                            .text_color(rgb(0xf1f5f9))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                if let Some(m) = this.publish_modal.as_mut() {
                                                    m.bundle_mode = AssetBundleMode::SidecarPak;
                                                }
                                                cx.notify();
                                            }))
                                            .child("Sidecar data.rpak"),
                                    ),
                            ),
                    )
                    // Build profile toggle
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x94a3b8))
                                    .child("Build Profile (Static Native AOT)"),
                            )
                            .child(
                                div()
                                    .flex()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .id("publish-profile-release")
                                            .flex_1()
                                            .px(px(10.0))
                                            .py(px(6.0))
                                            .rounded(px(4.0))
                                            .bg(if is_release { rgb(0x2563eb) } else { rgb(0x252a35) })
                                            .cursor_pointer()
                                            .text_xs()
                                            .text_color(rgb(0xf1f5f9))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                if let Some(m) = this.publish_modal.as_mut() {
                                                    m.dev_profile = false;
                                                }
                                                cx.notify();
                                            }))
                                            .child("Release (Optimized / LTO)"),
                                    )
                                    .child(
                                        div()
                                            .id("publish-profile-dev")
                                            .flex_1()
                                            .px(px(10.0))
                                            .py(px(6.0))
                                            .rounded(px(4.0))
                                            .bg(if !is_release { rgb(0x2563eb) } else { rgb(0x252a35) })
                                            .cursor_pointer()
                                            .text_xs()
                                            .text_color(rgb(0xf1f5f9))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                if let Some(m) = this.publish_modal.as_mut() {
                                                    m.dev_profile = true;
                                                }
                                                cx.notify();
                                            }))
                                            .child("Dev (Fast Build)"),
                                    ),
                            ),
                    )
                    // Output directory picker
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x94a3b8))
                                    .child("Output Directory"),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .px(px(10.0))
                                            .py(px(6.0))
                                            .rounded(px(4.0))
                                            .bg(rgb(0x14171e))
                                            .border_1()
                                            .border_color(rgb(0x2e3340))
                                            .text_xs()
                                            .text_color(rgb(0xcbd5e1))
                                            .child(modal.output_dir.display().to_string()),
                                    )
                                    .child(
                                        div()
                                            .id("publish-browse-out-btn")
                                            .px(px(10.0))
                                            .py(px(6.0))
                                            .rounded(px(4.0))
                                            .bg(rgb(0x2b303b))
                                            .hover(|s| s.bg(rgb(0x363d4a)))
                                            .cursor_pointer()
                                            .text_xs()
                                            .text_color(rgb(0xe5e9f0))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.prompt_publish_output_dir_dialog(cx);
                                            }))
                                            .child("Browse..."),
                                    ),
                            ),
                    )
                    // Status / Result banner
                    .when(is_publishing, |el| {
                        let progress = publish_progress.unwrap_or_default();
                        let pct = (progress.fraction() * 100.0).round() as u32;
                        let stage_label = progress.stage.label();
                        let step_idx = progress.stage.step_index();
                        let total_steps = PublishStage::TOTAL_STEPS;
                        el.child(
                            div()
                                .px(px(10.0))
                                .py(px(8.0))
                                .rounded(px(4.0))
                                .bg(rgb(0x1e293b))
                                .flex()
                                .flex_col()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .text_xs()
                                        .text_color(rgb(0x93c5fd))
                                        .child(format!(
                                            "Step {step_idx}/{total_steps}: {stage_label}..."
                                        ))
                                        .child(format!("{pct}%")),
                                )
                                .child(
                                    div()
                                        .w_full()
                                        .h(px(4.0))
                                        .bg(rgb(0x2e3340))
                                        .rounded_full()
                                        .overflow_hidden()
                                        .child(
                                            div()
                                                .h_full()
                                                .w(relative(progress.fraction().clamp(0.03, 1.0)))
                                                .bg(rgb(0x38bdf8))
                                                .rounded_full(),
                                        ),
                                ),
                        )
                    })
                    .when_some(modal.error.clone(), |el, err| {
                        el.child(
                            div()
                                .px(px(10.0))
                                .py(px(8.0))
                                .rounded(px(4.0))
                                .bg(rgb(0x3b1d24))
                                .text_xs()
                                .text_color(rgb(0xfca5a5))
                                .child(err),
                        )
                    })
                    .when(!is_publishing, |el| {
                        match last_result {
                            Some(Ok(res)) => {
                                let open_dir = res
                                    .executable_path
                                    .parent()
                                    .map(Path::to_path_buf)
                                    .unwrap_or_else(|| modal.output_dir.clone());
                                el.child(
                                    div()
                                        .px(px(10.0))
                                        .py(px(8.0))
                                        .rounded(px(4.0))
                                        .bg(rgb(0x172b20))
                                        .flex()
                                        .flex_col()
                                        .items_start()
                                        .gap(px(6.0))
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(rgb(0x86efac))
                                                .child(format!(
                                                    "Published in {:.2}s ({:?}, {} assets): {}",
                                                    res.duration.as_secs_f32(),
                                                    res.effective_bundle_mode,
                                                    res.pak_stats.file_count,
                                                    res.executable_path.display()
                                                )),
                                        )
                                        .child(
                                            div()
                                                .id("publish-open-folder-btn")
                                                .px(px(10.0))
                                                .py(px(4.0))
                                                .rounded(px(4.0))
                                                .bg(rgb(0x22543d))
                                                .hover(|s| s.bg(rgb(0x2f855a)))
                                                .cursor_pointer()
                                                .text_xs()
                                                .text_color(rgb(0xf0fdf4))
                                                .on_click(move |_, _, _| {
                                                    open_folder_in_os(&open_dir);
                                                })
                                                .child("Open Output Folder"),
                                        ),
                                )
                            }
                            Some(Err(err)) => el.child(
                                div()
                                    .px(px(10.0))
                                    .py(px(8.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(0x3b1d24))
                                    .text_xs()
                                    .text_color(rgb(0xfca5a5))
                                    .child(format!("Publish failed: {err} (see Console)")),
                            ),
                            None => el,
                        }
                    })
                    // Footer buttons
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_end()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .id("publish-close-btn")
                                    .px(px(12.0))
                                    .py(px(6.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(0x2b303b))
                                    .hover(|s| s.bg(rgb(0x363d4a)))
                                    .cursor_pointer()
                                    .text_xs()
                                    .text_color(rgb(0xe5e9f0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.publish_modal = None;
                                        cx.notify();
                                    }))
                                    .child(if is_publishing {
                                        "Run in Background"
                                    } else {
                                        "Close"
                                    }),
                            )
                            .child(
                                div()
                                    .id("publish-start-btn")
                                    .px(px(12.0))
                                    .py(px(6.0))
                                    .rounded(px(4.0))
                                    .bg(if is_publishing { rgb(0x334155) } else { rgb(0x3b82f6) })
                                    .when(!is_publishing, |d| {
                                        d.hover(|s| s.bg(rgb(0x2563eb))).cursor_pointer()
                                    })
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xffffff))
                                    .when(!is_publishing, |d| {
                                        d.on_click(cx.listener(|this, _, _, cx| {
                                            this.submit_publish_modal(cx);
                                        }))
                                    })
                                    .child(if is_publishing { "Publishing..." } else { "Publish" }),
                            ),
                    ),
            )
    }

    fn render_delete_project_modal(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let Some(modal) = self.delete_project_modal.clone() else {
            return div().id("delete-project-modal-empty");
        };
        let path_display = modal.path.display().to_string();
        let remove_only_path = modal.path.clone();

        div()
            .id("delete-project-modal-backdrop")
            .absolute()
            .inset_0()
            .bg(rgba(0x0b0d12b8))
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.delete_project_modal = None;
                    cx.notify();
                }),
            )
            .child(
                div()
                    .id("delete-project-modal-card")
                    .w(px(460.0))
                    .p(px(20.0))
                    .rounded(px(8.0))
                    .bg(rgb(0x1d212a))
                    .border_1()
                    .border_color(rgb(0x7f1d1d))
                    .flex()
                    .flex_col()
                    .gap(px(12.0))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        div()
                            .text_base()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xfecaca))
                            .child(format!("Delete Project \"{}\"?", modal.name)),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0xcbd5e1))
                            .child("This will permanently delete the project folder and all of its assets, scenes, and scripts from disk. This action cannot be undone."),
                    )
                    .child(
                        div()
                            .px(px(10.0))
                            .py(px(6.0))
                            .rounded(px(4.0))
                            .bg(rgb(0x14171e))
                            .border_1()
                            .border_color(rgb(0x2e3340))
                            .text_xs()
                            .text_color(rgb(0x94a3b8))
                            .child(path_display),
                    )
                    .when_some(modal.error, |el, err| {
                        el.child(
                            div()
                                .px(px(10.0))
                                .py(px(6.0))
                                .rounded(px(4.0))
                                .bg(rgb(0x451a1a))
                                .border_1()
                                .border_color(rgb(0x991b1b))
                                .text_xs()
                                .text_color(rgb(0xfecaca))
                                .child(err),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_end()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .id("delete-modal-cancel-btn")
                                    .px(px(12.0))
                                    .py(px(6.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(0x2b303b))
                                    .hover(|s| s.bg(rgb(0x363d4a)))
                                    .cursor_pointer()
                                    .text_xs()
                                    .text_color(rgb(0xe5e9f0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.delete_project_modal = None;
                                        cx.notify();
                                    }))
                                    .child("Cancel"),
                            )
                            .child(
                                div()
                                    .id("delete-modal-remove-list-btn")
                                    .px(px(12.0))
                                    .py(px(6.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(0x334155))
                                    .hover(|s| s.bg(rgb(0x475569)))
                                    .cursor_pointer()
                                    .text_xs()
                                    .text_color(rgb(0xe2e8f0))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.session.remove_project(&remove_only_path);
                                        this.session.save();
                                        this.delete_project_modal = None;
                                        cx.notify();
                                    }))
                                    .child("Remove from List"),
                            )
                            .child(
                                div()
                                    .id("delete-modal-confirm-btn")
                                    .px(px(12.0))
                                    .py(px(6.0))
                                    .rounded(px(4.0))
                                    .bg(rgb(0xb91c1c))
                                    .hover(|s| s.bg(rgb(0xdc2626)))
                                    .cursor_pointer()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xffffff))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.confirm_delete_project(cx);
                                    }))
                                    .child("Delete Permanently"),
                            ),
                    ),
            )
    }
}

fn menu_section_label(label: &'static str) -> impl IntoElement {
    div()
        .px(px(12.0))
        .pt(px(5.0))
        .pb(px(2.0))
        .text_xs()
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(rgb(0x64748b))
        .child(label)
}

fn menu_divider() -> impl IntoElement {
    div().my(px(4.0)).h(px(1.0)).w_full().bg(rgb(0x2e3340))
}

fn menu_item(
    id: &'static str,
    label: &'static str,
    shortcut: Option<&'static str>,
    enabled: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let mut el = div()
        .id(id)
        .px(px(12.0))
        .py(px(5.0))
        .flex()
        .items_center()
        .justify_between()
        .text_xs()
        .text_color(if enabled {
            rgb(0xe5e9f0)
        } else {
            rgb(0x475569)
        });
    if enabled {
        el = el
            .cursor_pointer()
            .hover(|s| s.bg(rgb(0x2d3546)))
            .on_click(on_click);
    }
    el.child(label).when_some(shortcut, |d, sc| {
        d.child(div().text_xs().text_color(rgb(0x64748b)).child(sc))
    })
}

fn menu_item_indexed(
    id: (&'static str, usize),
    label: String,
    shortcut: Option<&'static str>,
    enabled: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let mut el = div()
        .id(id)
        .px(px(12.0))
        .py(px(5.0))
        .flex()
        .items_center()
        .justify_between()
        .text_xs()
        .text_color(if enabled {
            rgb(0xe5e9f0)
        } else {
            rgb(0x475569)
        });
    if enabled {
        el = el
            .cursor_pointer()
            .hover(|s| s.bg(rgb(0x2d3546)))
            .on_click(on_click);
    }
    el.child(label).when_some(shortcut, |d, sc| {
        d.child(div().text_xs().text_color(rgb(0x64748b)).child(sc))
    })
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

fn toolbar_icon_btn(
    id: &'static str,
    icon_path: &'static str,
    label: &'static str,
    shortcut: &'static str,
    active: bool,
    enabled: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let icon_color = if !enabled {
        rgb(0x475569)
    } else if active {
        rgb(0xffffff)
    } else {
        rgb(0xd8dee9)
    };
    let mut el = div()
        .id(id)
        .w(px(24.0))
        .h(px(22.0))
        .rounded(px(4.0))
        .flex()
        .items_center()
        .justify_center()
        .bg(if !enabled {
            rgb(0x1e2129)
        } else if active {
            rgb(0x3b82f6)
        } else {
            rgb(0x2b303b)
        });
    if enabled {
        el = el
            .cursor_pointer()
            .hover(move |s| {
                s.bg(if active {
                    rgb(0x2563eb)
                } else {
                    rgb(0x363d4a)
                })
            })
            .on_click(on_click);
    }
    el.tooltip(move |_window, cx| cx.new(|_| DockTooltip { label, shortcut }).into())
        .child(svg().path(icon_path).size(px(14.0)).text_color(icon_color))
}

struct DockTooltip {
    label: &'static str,
    shortcut: &'static str,
}

impl Render for DockTooltip {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .px(px(8.0))
            .py(px(4.0))
            .rounded(px(4.0))
            .bg(rgb(0x20242e))
            .border_1()
            .border_color(rgb(0x333b4a))
            .flex()
            .items_center()
            .gap(px(6.0))
            .text_xs()
            .child(div().text_color(rgb(0xe5e9f0)).child(self.label))
            .when(!self.shortcut.is_empty(), |d| {
                d.child(div().text_color(rgb(0x7a8494)).child(self.shortcut))
            })
    }
}

fn format_grid_step(step: f32) -> String {
    if (step - step.round()).abs() < 1e-4 {
        format!("{:.0}", step)
    } else if (step * 10.0 - (step * 10.0).round()).abs() < 1e-4 {
        format!("{:.1}", step)
    } else {
        format!("{:.2}", step)
    }
}

fn status_bar_divider() -> impl IntoElement {
    div()
        .w(px(1.0))
        .h(px(14.0))
        .mx(px(2.0))
        .bg(rgb(0x2e3340))
}

fn status_progress_bar(bar_width: f32, fraction: f32) -> Div {
    let fill_width = (bar_width * fraction.clamp(0.0, 1.0)).max(6.0);
    div()
        .w(px(bar_width))
        .h(px(4.0))
        .bg(rgb(0x2e3340))
        .rounded_full()
        .overflow_hidden()
        .child(
            div()
                .h_full()
                .w(px(fill_width))
                .bg(rgb(0x38bdf8))
                .rounded_full(),
        )
}

fn dock_icon_btn(
    id: &'static str,
    icon_path: &'static str,
    label: &'static str,
    shortcut: &'static str,
    active: bool,
    enabled: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    let icon_color = if !enabled {
        rgb(0x475569)
    } else if active {
        rgb(0x60a5fa)
    } else {
        rgb(0x8892a4)
    };
    div()
        .id(id)
        .w(px(24.0))
        .h(px(20.0))
        .rounded(px(4.0))
        .flex()
        .items_center()
        .justify_center()
        .bg(if enabled && active {
            rgb(0x2b3240)
        } else {
            rgb(0x181a20)
        })
        .when(!enabled, |d| d.opacity(0.45))
        .when(enabled, |d| {
            d.cursor_pointer()
                .hover(move |s| {
                    s.bg(if active {
                        rgb(0x343d4f)
                    } else {
                        rgb(0x252a35)
                    })
                })
                .on_click(on_click)
        })
        .tooltip(move |_window, cx| cx.new(|_| DockTooltip { label, shortcut }).into())
        .child(svg().path(icon_path).size(px(14.0)).text_color(icon_color))
}

fn open_folder_in_os(dir: &Path) {
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("explorer").arg(dir).spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(dir).spawn();
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(dir).spawn();
}
