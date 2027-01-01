pub mod action_map_editor_panel;
pub mod asset_browser;
pub mod assets;
pub mod audio_mixer_panel;
pub mod color_util;
pub mod console_panel;
pub mod cursor;
pub mod hierarchy_panel;
pub mod inline_text_input;
pub mod inspector_panel;
pub mod key_map;
pub mod quick_input;
pub mod script_editor_panel;
pub mod sound_cue_editor_panel;
pub mod svg_anim_panel;
pub mod title_bar;
pub mod viewport_panel;
pub mod window_controls;
pub mod workspace;

use std::path::PathBuf;

/// Lightweight GPUI event emitted by child panels when scene state or selection changes.
#[derive(Debug, Clone, Copy)]
pub struct EditorChanged;

/// GPUI event emitted when a panel requests opening a `.rs` script file in the code editor.
#[derive(Debug, Clone)]
pub struct OpenScriptFile(pub PathBuf);

/// GPUI event emitted when a panel requests opening a `.rinput.ron` file in the Input Map editor.
#[derive(Debug, Clone)]
pub struct OpenInputMapFile(pub PathBuf);

/// GPUI event emitted when a panel requests opening an `.svg` or `.svgrig.ron` file in the SVG Animation Studio.
#[derive(Debug, Clone)]
pub struct OpenSvgAnimFile(pub PathBuf);

/// GPUI event emitted when SVG Animation Studio saves `.svgrig.ron` / `.svganim.ron` files to disk.
#[derive(Debug, Clone)]
pub struct SvgAnimAssetsSaved(pub Vec<PathBuf>);

/// GPUI event emitted when a panel requests opening a `.rcue.ron` or `.rcue` file in the Sound Cue editor.
#[derive(Debug, Clone)]
pub struct OpenSoundCueFile(pub PathBuf);

/// GPUI event emitted when the Sound Cue editor creates or saves `.rcue.ron` files to disk.
#[derive(Debug, Clone)]
pub struct SoundCueAssetsSaved(pub Vec<PathBuf>);

/// GPUI event emitted when a script file is renamed on disk.
#[derive(Debug, Clone)]
pub struct ScriptFileRenamed {
    pub old_path: PathBuf,
    pub new_path: PathBuf,
}

pub use action_map_editor_panel::ActionMapEditorPanel;
pub use asset_browser::{AssetBrowserPanel, ScriptsContextMenuRequest};
pub use audio_mixer_panel::AudioMixerPanel;
pub use console_panel::ConsolePanel;
pub use hierarchy_panel::{HierarchyContextMenuRequest, HierarchyPanel};
pub use inspector_panel::InspectorPanel;
pub use quick_input::{
    QuickInputEvent, QuickInputMode, QuickInputPanel, QuickPickBadge, QuickPickItem, QuickPickRow,
};
pub use script_editor_panel::ScriptEditorPanel;
pub use sound_cue_editor_panel::SoundCueEditorPanel;
pub use svg_anim_panel::{
    SvgAnimStudioPanel, SvgComponentInspectorPanel, SvgComponentsPanel, SvgDopesheetPanel,
};
pub use title_bar::{TitleBar, TitleBarAction, TopMenu};
pub use viewport_panel::ViewportPanel;
pub use workspace::EditorWorkspace;
