//! Declarative Command Palette registry, contextual enablement predicates,
//! and MRU-boosted fuzzy filtering for `Ctrl+Shift+P` (`>`).

use crate::ui::quick_input::fuzzy::fuzzy_match;
use crate::ui::quick_input::{QuickPickBadge, QuickPickItem, QuickPickRow};

/// Snapshot of current workspace state used to determine which commands are active
/// and to annotate toggle commands with their live state.
#[derive(Debug, Clone, Copy, Default)]
pub struct CommandContext {
    pub has_project: bool,
    pub is_edit_mode: bool,
    pub is_playing: bool,
    pub is_paused: bool,
    pub has_active_script: bool,
    pub has_selected_entity: bool,
    pub is_focused: bool,
    pub can_undo: bool,
    pub can_redo: bool,
    pub show_grid: bool,
    pub adaptive_grid: bool,
    pub show_colliders_in_play: bool,
    pub debug_gizmos_enabled: bool,
    pub debug_colliders_enabled: bool,
    pub debug_occluders_enabled: bool,
    pub debug_lights_enabled: bool,
    pub debug_cameras_enabled: bool,
    pub debug_audio_enabled: bool,
    pub format_on_save: bool,
    pub is_3d_viewport: bool,
    pub hierarchy_open: bool,
    pub inspector_open: bool,
    pub assets_open: bool,
    pub console_open: bool,
}

/// Contextual availability predicate for a [`PaletteCommand`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandWhen {
    Always,
    HasProject,
    ProjectEditMode,
    ProjectPlayMode,
    HasActiveScript,
    HasSelectedEntity,
    InFocusMode,
    CanUndo,
    CanRedo,
}

impl CommandWhen {
    #[must_use]
    pub const fn is_enabled(self, ctx: &CommandContext) -> bool {
        match self {
            Self::Always => true,
            Self::HasProject => ctx.has_project,
            Self::ProjectEditMode => ctx.has_project && ctx.is_edit_mode,
            Self::ProjectPlayMode => ctx.has_project && ctx.is_playing,
            Self::HasActiveScript => ctx.has_project && ctx.has_active_script,
            Self::HasSelectedEntity => ctx.has_project && ctx.is_edit_mode && ctx.has_selected_entity,
            Self::InFocusMode => ctx.has_project && ctx.is_edit_mode && ctx.is_focused,
            Self::CanUndo => ctx.has_project && ctx.is_edit_mode && ctx.can_undo,
            Self::CanRedo => ctx.has_project && ctx.is_edit_mode && ctx.can_redo,
        }
    }
}

/// Static descriptor for a single Command Palette action.
#[derive(Debug, Clone, Copy)]
pub struct PaletteCommand {
    pub id: &'static str,
    pub category: &'static str,
    pub label: &'static str,
    pub shortcut: Option<&'static str>,
    pub when: CommandWhen,
}

const COMMANDS: &[PaletteCommand] = &[
    // Project
    PaletteCommand {
        id: "project.new",
        category: "Project",
        label: "New Project...",
        shortcut: Some("Ctrl+Shift+N"),
        when: CommandWhen::Always,
    },
    PaletteCommand {
        id: "project.open",
        category: "Project",
        label: "Open Project...",
        shortcut: Some("Ctrl+Alt+O"),
        when: CommandWhen::Always,
    },
    PaletteCommand {
        id: "project.publish",
        category: "Project",
        label: "Publish Game...",
        shortcut: Some("Ctrl+Alt+P"),
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "project.reveal",
        category: "Project",
        label: "Reveal Project Folder",
        shortcut: None,
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "project.close",
        category: "Project",
        label: "Close Project",
        shortcut: None,
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "project.delete",
        category: "Project",
        label: "Delete Project...",
        shortcut: None,
        when: CommandWhen::HasProject,
    },
    // Scene
    PaletteCommand {
        id: "scene.new",
        category: "Scene",
        label: "New Scene",
        shortcut: Some("Ctrl+T"),
        when: CommandWhen::ProjectEditMode,
    },
    PaletteCommand {
        id: "scene.focus_entity",
        category: "Scene",
        label: "Focus Selected Entity",
        shortcut: Some("Ctrl+E"),
        when: CommandWhen::HasSelectedEntity,
    },
    PaletteCommand {
        id: "scene.exit_focus",
        category: "Scene",
        label: "Exit Entity Focus Mode",
        shortcut: Some("Esc"),
        when: CommandWhen::InFocusMode,
    },
    PaletteCommand {
        id: "scene.duplicate_entity",
        category: "Scene",
        label: "Duplicate Selected Subtree",
        shortcut: Some("Ctrl+D"),
        when: CommandWhen::HasSelectedEntity,
    },
    PaletteCommand {
        id: "scene.recenter_focus_origin",
        category: "Scene",
        label: "Recenter Focused Entity Origin",
        shortcut: None,
        when: CommandWhen::InFocusMode,
    },
    PaletteCommand {
        id: "scene.play_focused",
        category: "Scene",
        label: "Play Focused Entity",
        shortcut: None,
        when: CommandWhen::InFocusMode,
    },
    PaletteCommand {
        id: "scene.rename",
        category: "Scene",
        label: "Rename Active Scene",
        shortcut: None,
        when: CommandWhen::ProjectEditMode,
    },
    PaletteCommand {
        id: "scene.save",
        category: "Scene",
        label: "Save Scene",
        shortcut: Some("Ctrl+S"),
        when: CommandWhen::ProjectEditMode,
    },
    PaletteCommand {
        id: "scene.open_all",
        category: "Scene",
        label: "Open All Project Scenes",
        shortcut: None,
        when: CommandWhen::ProjectEditMode,
    },
    PaletteCommand {
        id: "scene.undo",
        category: "Scene",
        label: "Undo",
        shortcut: Some("Ctrl+Z"),
        when: CommandWhen::CanUndo,
    },
    PaletteCommand {
        id: "scene.redo",
        category: "Scene",
        label: "Redo",
        shortcut: Some("Ctrl+Y"),
        when: CommandWhen::CanRedo,
    },
    PaletteCommand {
        id: "scene.focus_selected",
        category: "Scene",
        label: "Focus Selected Entity",
        shortcut: Some("F"),
        when: CommandWhen::HasSelectedEntity,
    },
    PaletteCommand {
        id: "scene.delete_selected",
        category: "Scene",
        label: "Delete Selected Entity",
        shortcut: Some("Del"),
        when: CommandWhen::HasSelectedEntity,
    },
    // Play-in-Editor
    PaletteCommand {
        id: "play.start",
        category: "Play",
        label: "Enter Play Mode",
        shortcut: None,
        when: CommandWhen::ProjectEditMode,
    },
    PaletteCommand {
        id: "play.toggle_pause",
        category: "Play",
        label: "Toggle Pause Play Mode",
        shortcut: None,
        when: CommandWhen::ProjectPlayMode,
    },
    PaletteCommand {
        id: "play.step",
        category: "Play",
        label: "Step Play Frame",
        shortcut: None,
        when: CommandWhen::ProjectPlayMode,
    },
    PaletteCommand {
        id: "play.stop",
        category: "Play",
        label: "Stop Play Mode",
        shortcut: None,
        when: CommandWhen::ProjectPlayMode,
    },
    PaletteCommand {
        id: "play.toggle_collision_debug",
        category: "Play",
        label: "Toggle Collision Boxes in Play Mode",
        shortcut: None,
        when: CommandWhen::HasProject,
    },
    // Viewport & Gizmos
    PaletteCommand {
        id: "viewport.toggle_grid",
        category: "Viewport",
        label: "Toggle Grid",
        shortcut: Some("Ctrl+Shift+G"),
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "viewport.toggle_adaptive_grid",
        category: "Viewport",
        label: "Toggle Adaptive Grid",
        shortcut: None,
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "viewport.toggle_debug_gizmos",
        category: "Viewport",
        label: "Toggle Debug Gizmos",
        shortcut: None,
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "viewport.toggle_collision_debug",
        category: "Viewport",
        label: "Toggle Collision Debug Gizmos",
        shortcut: None,
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "viewport.toggle_occluder_debug",
        category: "Viewport",
        label: "Toggle Light Occluder Debug Gizmos",
        shortcut: None,
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "viewport.toggle_light_gizmos",
        category: "Viewport",
        label: "Toggle Light Debug Gizmos",
        shortcut: None,
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "viewport.toggle_camera_gizmos",
        category: "Viewport",
        label: "Toggle Camera Frame Gizmos",
        shortcut: None,
        when: CommandWhen::ProjectEditMode,
    },
    PaletteCommand {
        id: "viewport.toggle_audio_gizmos",
        category: "Viewport",
        label: "Toggle Audio Debug Gizmos",
        shortcut: None,
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "viewport.reset_camera",
        category: "Viewport",
        label: "Reset Camera",
        shortcut: Some("Ctrl+0"),
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "viewport.mode_2d",
        category: "Viewport",
        label: "Switch to 2D Viewport",
        shortcut: None,
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "viewport.mode_3d",
        category: "Viewport",
        label: "Switch to 3D Viewport",
        shortcut: None,
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "gizmo.select",
        category: "Gizmo",
        label: "Select Tool",
        shortcut: Some("Q"),
        when: CommandWhen::ProjectEditMode,
    },
    PaletteCommand {
        id: "gizmo.move",
        category: "Gizmo",
        label: "Move Tool",
        shortcut: Some("W"),
        when: CommandWhen::ProjectEditMode,
    },
    PaletteCommand {
        id: "gizmo.rotate",
        category: "Gizmo",
        label: "Rotate Tool",
        shortcut: Some("E"),
        when: CommandWhen::ProjectEditMode,
    },
    PaletteCommand {
        id: "gizmo.scale",
        category: "Gizmo",
        label: "Scale Tool",
        shortcut: Some("R"),
        when: CommandWhen::ProjectEditMode,
    },
    PaletteCommand {
        id: "gizmo.size",
        category: "Gizmo",
        label: "Size Tool",
        shortcut: Some("T"),
        when: CommandWhen::ProjectEditMode,
    },
    PaletteCommand {
        id: "gizmo.toggle_space",
        category: "Gizmo",
        label: "Toggle Local / World Space",
        shortcut: Some("X"),
        when: CommandWhen::ProjectEditMode,
    },
    // Scripts
    PaletteCommand {
        id: "scripts.build",
        category: "Scripts",
        label: "Build Scripts",
        shortcut: Some("Ctrl+B"),
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "scripts.new_behavior",
        category: "Scripts",
        label: "New Entity Behavior Script",
        shortcut: None,
        when: CommandWhen::ProjectEditMode,
    },
    PaletteCommand {
        id: "scripts.new_system",
        category: "Scripts",
        label: "New ECS System Script",
        shortcut: None,
        when: CommandWhen::ProjectEditMode,
    },
    // Script Editor
    PaletteCommand {
        id: "editor.find",
        category: "Editor",
        label: "Find in Active Script",
        shortcut: Some("Ctrl+F"),
        when: CommandWhen::HasActiveScript,
    },
    PaletteCommand {
        id: "editor.replace",
        category: "Editor",
        label: "Find and Replace in Active Script",
        shortcut: Some("Ctrl+H"),
        when: CommandWhen::HasActiveScript,
    },
    PaletteCommand {
        id: "editor.format",
        category: "Editor",
        label: "Format Active Document",
        shortcut: None,
        when: CommandWhen::HasActiveScript,
    },
    PaletteCommand {
        id: "editor.save_and_build",
        category: "Editor",
        label: "Save Active Script & Build",
        shortcut: Some("Ctrl+S"),
        when: CommandWhen::HasActiveScript,
    },
    PaletteCommand {
        id: "editor.close_tab",
        category: "Editor",
        label: "Close Active Script Tab",
        shortcut: Some("Ctrl+W"),
        when: CommandWhen::HasActiveScript,
    },
    PaletteCommand {
        id: "editor.toggle_format_on_save",
        category: "Editor",
        label: "Toggle Format on Save",
        shortcut: None,
        when: CommandWhen::Always,
    },
    // View / Layout
    PaletteCommand {
        id: "view.center_input_map",
        category: "View",
        label: "Open Input Map Editor",
        shortcut: Some("Ctrl+4"),
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "input.new_map",
        category: "Input",
        label: "New Input Map Asset",
        shortcut: None,
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "view.center_scene",
        category: "View",
        label: "Show Scene View",
        shortcut: Some("Ctrl+1"),
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "view.center_code",
        category: "View",
        label: "Show Code View",
        shortcut: Some("Ctrl+2"),
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "view.center_split",
        category: "View",
        label: "Show Split View (Scene + Code)",
        shortcut: Some("Ctrl+3"),
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "view.toggle_hierarchy",
        category: "View",
        label: "Toggle Hierarchy Panel",
        shortcut: Some("Ctrl+Shift+H"),
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "view.toggle_inspector",
        category: "View",
        label: "Toggle Inspector Panel",
        shortcut: Some("Ctrl+Shift+I"),
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "view.toggle_assets",
        category: "View",
        label: "Toggle Assets Panel",
        shortcut: Some("Ctrl+J"),
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "view.toggle_console",
        category: "View",
        label: "Toggle Console Panel",
        shortcut: Some("Ctrl+`"),
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "view.bottom_assets",
        category: "View",
        label: "Show Assets Panel",
        shortcut: None,
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "view.bottom_console",
        category: "View",
        label: "Show Console Panel",
        shortcut: None,
        when: CommandWhen::HasProject,
    },
    PaletteCommand {
        id: "view.bottom_hide",
        category: "View",
        label: "Hide Bottom Panel",
        shortcut: None,
        when: CommandWhen::HasProject,
    },
    // Navigation
    PaletteCommand {
        id: "nav.quick_open",
        category: "Navigation",
        label: "Go to File...",
        shortcut: Some("Ctrl+P"),
        when: CommandWhen::Always,
    },
    PaletteCommand {
        id: "nav.goto_symbol",
        category: "Navigation",
        label: "Go to Symbol in Editor...",
        shortcut: Some("Ctrl+Shift+O"),
        when: CommandWhen::Always,
    },
    PaletteCommand {
        id: "nav.goto_symbol_grouped",
        category: "Navigation",
        label: "Go to Symbol in Editor (Grouped)...",
        shortcut: None,
        when: CommandWhen::Always,
    },
    PaletteCommand {
        id: "nav.goto_line",
        category: "Navigation",
        label: "Go to Line...",
        shortcut: None,
        when: CommandWhen::Always,
    },
    // App
    PaletteCommand {
        id: "app.quit",
        category: "Application",
        label: "Quit Replicant Editor",
        shortcut: None,
        when: CommandWhen::Always,
    },
];

/// Returns the full static catalog of Command Palette actions.
#[must_use]
pub const fn all_commands() -> &'static [PaletteCommand] {
    COMMANDS
}

fn category_badge(category: &str) -> QuickPickBadge {
    let (short, bg) = match category {
        "Project" => ("PRJ", 0x2563eb),
        "Scene" => ("SCN", 0x059669),
        "Play" => ("PLY", 0x16a34a),
        "Viewport" | "Gizmo" => ("VPT", 0x0284c7),
        "Scripts" => ("SCR", 0xd97706),
        "Editor" => ("EDT", 0x7c3aed),
        "View" => ("UI", 0x475569),
        "Navigation" => ("NAV", 0x0f766e),
        _ => ("APP", 0x64748b),
    };
    QuickPickBadge::new(short, bg, 0xffffff)
}

fn command_detail(cmd: &PaletteCommand, ctx: &CommandContext) -> Option<String> {
    match cmd.id {
        "viewport.toggle_grid" => Some(if ctx.show_grid {
            "Currently: On".to_string()
        } else {
            "Currently: Off".to_string()
        }),
        "viewport.toggle_adaptive_grid" => Some(if ctx.adaptive_grid {
            "Currently: Adaptive".to_string()
        } else {
            "Currently: Fixed".to_string()
        }),
        "editor.toggle_format_on_save" => Some(if ctx.format_on_save {
            "Currently: On".to_string()
        } else {
            "Currently: Off".to_string()
        }),
        "play.toggle_pause" => Some(if ctx.is_paused {
            "Currently: Paused".to_string()
        } else {
            "Currently: Running".to_string()
        }),
        "play.toggle_collision_debug" => Some(if ctx.show_colliders_in_play {
            "Currently: Shown".to_string()
        } else {
            "Currently: Hidden".to_string()
        }),
        "viewport.toggle_debug_gizmos" => Some(if ctx.debug_gizmos_enabled {
            "Currently: Shown".to_string()
        } else {
            "Currently: Hidden".to_string()
        }),
        "viewport.toggle_collision_debug" => Some(if ctx.debug_colliders_enabled {
            "Currently: Shown".to_string()
        } else {
            "Currently: Hidden".to_string()
        }),
        "viewport.toggle_occluder_debug" => Some(if ctx.debug_occluders_enabled {
            "Currently: Shown".to_string()
        } else {
            "Currently: Hidden".to_string()
        }),
        "viewport.toggle_light_gizmos" => Some(if ctx.debug_lights_enabled {
            "Currently: Shown".to_string()
        } else {
            "Currently: Hidden".to_string()
        }),
        "viewport.toggle_camera_gizmos" => Some(if ctx.debug_cameras_enabled {
            "Currently: Shown".to_string()
        } else {
            "Currently: Hidden".to_string()
        }),
        "viewport.toggle_audio_gizmos" => Some(if ctx.debug_audio_enabled {
            "Currently: Shown".to_string()
        } else {
            "Currently: Hidden".to_string()
        }),
        "viewport.mode_2d" if !ctx.is_3d_viewport => Some("Active".to_string()),
        "viewport.mode_3d" if ctx.is_3d_viewport => Some("Active".to_string()),
        "view.toggle_hierarchy" => Some(if ctx.hierarchy_open {
            "Currently: Open".to_string()
        } else {
            "Currently: Hidden".to_string()
        }),
        "view.toggle_inspector" => Some(if ctx.inspector_open {
            "Currently: Open".to_string()
        } else {
            "Currently: Hidden".to_string()
        }),
        "view.toggle_assets" => Some(if ctx.assets_open {
            "Currently: Open".to_string()
        } else {
            "Currently: Hidden".to_string()
        }),
        "view.toggle_console" => Some(if ctx.console_open {
            "Currently: Open".to_string()
        } else {
            "Currently: Hidden".to_string()
        }),
        _ => None,
    }
}

fn build_item(
    cmd: &PaletteCommand,
    ctx: &CommandContext,
    match_indices: Vec<usize>,
) -> QuickPickItem {
    let full_label = format!("{}: {}", cmd.category, cmd.label);
    let mut item = QuickPickItem::new(cmd.id, full_label)
        .with_badge(category_badge(cmd.category))
        .with_match_indices(match_indices);
    if let Some(detail) = command_detail(cmd, ctx) {
        item = item.with_detail(detail);
    }
    if let Some(sc) = cmd.shortcut {
        item = item.with_shortcut(sc);
    }
    item
}

/// Filters and ranks available Command Palette actions for `query`, taking into
/// account the active [`CommandContext`] and MRU `recent_commands`.
#[must_use]
pub fn filter_commands(
    query: &str,
    ctx: &CommandContext,
    recent_commands: &[String],
) -> Vec<QuickPickRow> {
    let available: Vec<&PaletteCommand> = COMMANDS
        .iter()
        .filter(|cmd| cmd.when.is_enabled(ctx))
        .collect();

    if query.is_empty() {
        let mut rows = Vec::with_capacity(available.len() + 2);
        let mut recent_items = Vec::new();
        for recent_id in recent_commands {
            if let Some(cmd) = available.iter().find(|c| c.id == recent_id.as_str()) {
                recent_items.push(QuickPickRow::Item(build_item(cmd, ctx, Vec::new())));
            }
        }
        let mut other_items = Vec::new();
        for cmd in &available {
            if !recent_commands.iter().any(|r| r == cmd.id) {
                other_items.push(QuickPickRow::Item(build_item(cmd, ctx, Vec::new())));
            }
        }
        if !recent_items.is_empty() {
            rows.push(QuickPickRow::Header {
                title: "Recently Used".to_string(),
                count: recent_items.len(),
            });
            rows.extend(recent_items);
            if !other_items.is_empty() {
                rows.push(QuickPickRow::Header {
                    title: "All Commands".to_string(),
                    count: other_items.len(),
                });
            }
        }
        rows.extend(other_items);
        return rows;
    }

    let mut scored: Vec<(i32, usize, QuickPickRow)> = Vec::new();
    for (idx, cmd) in available.iter().enumerate() {
        let full_label = format!("{}: {}", cmd.category, cmd.label);
        if let Some(m) = fuzzy_match(query, &full_label) {
            let mru_boost = recent_commands
                .iter()
                .position(|r| r == cmd.id)
                .map(|pos| (12i32 - pos as i32).max(2))
                .unwrap_or(0);
            let item = build_item(cmd, ctx, m.indices);
            scored.push((m.score + mru_boost, idx, QuickPickRow::Item(item)));
        }
    }

    scored.sort_by(|(sa, ia, _), (sb, ib, _)| sb.cmp(sa).then_with(|| ia.cmp(ib)));
    scored.into_iter().map(|(_, _, row)| row).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_out_project_commands_when_no_project_is_open() {
        let ctx = CommandContext::default();
        let rows = filter_commands("", &ctx, &[]);
        let ids: Vec<&str> = rows
            .iter()
            .filter_map(|r| r.item().map(|i| i.id.as_str()))
            .collect();
        assert!(ids.contains(&"project.new"));
        assert!(ids.contains(&"project.open"));
        assert!(!ids.contains(&"scene.save"));
        assert!(!ids.contains(&"scripts.build"));
    }

    #[test]
    fn empty_query_groups_recently_used_commands_first() {
        let ctx = CommandContext {
            has_project: true,
            is_edit_mode: true,
            ..Default::default()
        };
        let recent = vec!["scripts.build".to_string(), "viewport.toggle_grid".to_string()];
        let rows = filter_commands("", &ctx, &recent);
        assert!(matches!(
            rows.first(),
            Some(QuickPickRow::Header { title, count: 2 }) if title == "Recently Used"
        ));
        assert_eq!(rows[1].item().map(|i| i.id.as_str()), Some("scripts.build"));
        assert_eq!(
            rows[2].item().map(|i| i.id.as_str()),
            Some("viewport.toggle_grid")
        );
    }

    #[test]
    fn fuzzy_query_matches_category_and_label_with_highlights() {
        let ctx = CommandContext {
            has_project: true,
            is_edit_mode: true,
            ..Default::default()
        };
        let rows = filter_commands("build", &ctx, &[]);
        let first = rows.first().and_then(QuickPickRow::item).expect("match");
        assert_eq!(first.id, "scripts.build");
        assert!(!first.match_indices.is_empty());
    }

    #[test]
    fn command_ids_are_unique() {
        let mut seen = std::collections::HashSet::new();
        for cmd in all_commands() {
            assert!(seen.insert(cmd.id), "duplicate command id: {}", cmd.id);
        }
    }
}
