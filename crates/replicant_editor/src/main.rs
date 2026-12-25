use std::path::PathBuf;

use replicant_editor::EditorApp;

fn main() {
    let cli_project = std::env::args_os().nth(1).map(PathBuf::from);
    let mut app = EditorApp::new();
    if let Some(path) = cli_project {
        app = app.with_startup_project_path(path);
    }
    app.run();
}
