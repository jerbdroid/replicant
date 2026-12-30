//! Embedded SVG icon assets and GPUI [`AssetSource`] for the Replicant Editor.

use std::borrow::Cow;

use gpui::{AssetSource, Result, SharedString};

pub const ICON_HIERARCHY: &str = "icons/hierarchy.svg";
pub const ICON_ASSETS: &str = "icons/assets.svg";
pub const ICON_CONSOLE: &str = "icons/console.svg";
pub const ICON_INSPECTOR: &str = "icons/inspector.svg";
pub const ICON_PLAY: &str = "icons/play.svg";
pub const ICON_STOP: &str = "icons/stop.svg";
pub const ICON_PAUSE: &str = "icons/pause.svg";
pub const ICON_CONTINUE: &str = "icons/continue.svg";
pub const ICON_STEP_OVER: &str = "icons/step-over.svg";
pub const ICON_SLIDERS: &str = "icons/sliders.svg";
pub const ICON_SELECT: &str = "icons/select.svg";
pub const ICON_MOVE: &str = "icons/move.svg";
pub const ICON_ROTATE: &str = "icons/rotate.svg";
pub const ICON_SCALE: &str = "icons/scale.svg";
pub const ICON_SIZE: &str = "icons/size.svg";
pub const ICON_WORLD: &str = "icons/world.svg";
pub const ICON_LOCAL: &str = "icons/local.svg";
pub const ICON_MODE_2D: &str = "icons/mode-2d.svg";
pub const ICON_MODE_3D: &str = "icons/mode-3d.svg";
pub const ICON_GRID: &str = "icons/grid.svg";
pub const ICON_GIZMOS: &str = "icons/gizmos.svg";
pub const ICON_SCENE: &str = "icons/scene.svg";
pub const ICON_CODE: &str = "icons/code.svg";
pub const ICON_SPLIT: &str = "icons/split.svg";
pub const ICON_INPUT: &str = "icons/input.svg";
pub const ICON_EYE: &str = "icons/eye.svg";
pub const ICON_EYE_OFF: &str = "icons/eye-off.svg";
pub const ICON_SOLO: &str = "icons/solo.svg";
pub const ICON_LOCK: &str = "icons/lock.svg";
pub const ICON_UNLOCK: &str = "icons/unlock.svg";
pub const ICON_PIVOT: &str = "icons/pivot.svg";
pub const ICON_REPLICANT_LOGO: &str = "replicant_logo.png";

const HIERARCHY_SVG: &[u8] = include_bytes!("../../assets/icons/hierarchy.svg");
const ASSETS_SVG: &[u8] = include_bytes!("../../assets/icons/assets.svg");
const CONSOLE_SVG: &[u8] = include_bytes!("../../assets/icons/console.svg");
const INSPECTOR_SVG: &[u8] = include_bytes!("../../assets/icons/inspector.svg");
const PLAY_SVG: &[u8] = include_bytes!("../../assets/icons/play.svg");
const STOP_SVG: &[u8] = include_bytes!("../../assets/icons/stop.svg");
const PAUSE_SVG: &[u8] = include_bytes!("../../assets/icons/pause.svg");
const CONTINUE_SVG: &[u8] = include_bytes!("../../assets/icons/continue.svg");
const STEP_OVER_SVG: &[u8] = include_bytes!("../../assets/icons/step-over.svg");
const SLIDERS_SVG: &[u8] = include_bytes!("../../assets/icons/sliders.svg");
const SELECT_SVG: &[u8] = include_bytes!("../../assets/icons/select.svg");
const MOVE_SVG: &[u8] = include_bytes!("../../assets/icons/move.svg");
const ROTATE_SVG: &[u8] = include_bytes!("../../assets/icons/rotate.svg");
const SCALE_SVG: &[u8] = include_bytes!("../../assets/icons/scale.svg");
const SIZE_SVG: &[u8] = include_bytes!("../../assets/icons/size.svg");
const WORLD_SVG: &[u8] = include_bytes!("../../assets/icons/world.svg");
const LOCAL_SVG: &[u8] = include_bytes!("../../assets/icons/local.svg");
const MODE_2D_SVG: &[u8] = include_bytes!("../../assets/icons/mode-2d.svg");
const MODE_3D_SVG: &[u8] = include_bytes!("../../assets/icons/mode-3d.svg");
const GRID_SVG: &[u8] = include_bytes!("../../assets/icons/grid.svg");
const GIZMOS_SVG: &[u8] = include_bytes!("../../assets/icons/gizmos.svg");
const SCENE_SVG: &[u8] = include_bytes!("../../assets/icons/scene.svg");
const CODE_SVG: &[u8] = include_bytes!("../../assets/icons/code.svg");
const SPLIT_SVG: &[u8] = include_bytes!("../../assets/icons/split.svg");
const INPUT_SVG: &[u8] = include_bytes!("../../assets/icons/input.svg");
const EYE_SVG: &[u8] = include_bytes!("../../assets/icons/eye.svg");
const EYE_OFF_SVG: &[u8] = include_bytes!("../../assets/icons/eye-off.svg");
const SOLO_SVG: &[u8] = include_bytes!("../../assets/icons/solo.svg");
const LOCK_SVG: &[u8] = include_bytes!("../../assets/icons/lock.svg");
const UNLOCK_SVG: &[u8] = include_bytes!("../../assets/icons/unlock.svg");
const PIVOT_SVG: &[u8] = include_bytes!("../../assets/icons/pivot.svg");
const REPLICANT_LOGO_PNG: &[u8] = include_bytes!("../../assets/replicant_logo.png");

const ALL_ICONS: &[(&str, &[u8])] = &[
    (ICON_HIERARCHY, HIERARCHY_SVG),
    (ICON_ASSETS, ASSETS_SVG),
    (ICON_CONSOLE, CONSOLE_SVG),
    (ICON_INSPECTOR, INSPECTOR_SVG),
    (ICON_PLAY, PLAY_SVG),
    (ICON_STOP, STOP_SVG),
    (ICON_PAUSE, PAUSE_SVG),
    (ICON_CONTINUE, CONTINUE_SVG),
    (ICON_STEP_OVER, STEP_OVER_SVG),
    (ICON_SLIDERS, SLIDERS_SVG),
    (ICON_SELECT, SELECT_SVG),
    (ICON_MOVE, MOVE_SVG),
    (ICON_ROTATE, ROTATE_SVG),
    (ICON_SCALE, SCALE_SVG),
    (ICON_SIZE, SIZE_SVG),
    (ICON_WORLD, WORLD_SVG),
    (ICON_LOCAL, LOCAL_SVG),
    (ICON_MODE_2D, MODE_2D_SVG),
    (ICON_MODE_3D, MODE_3D_SVG),
    (ICON_GRID, GRID_SVG),
    (ICON_GIZMOS, GIZMOS_SVG),
    (ICON_SCENE, SCENE_SVG),
    (ICON_CODE, CODE_SVG),
    (ICON_SPLIT, SPLIT_SVG),
    (ICON_INPUT, INPUT_SVG),
    (ICON_EYE, EYE_SVG),
    (ICON_EYE_OFF, EYE_OFF_SVG),
    (ICON_SOLO, SOLO_SVG),
    (ICON_LOCK, LOCK_SVG),
    (ICON_UNLOCK, UNLOCK_SVG),
    (ICON_PIVOT, PIVOT_SVG),
];

/// In-memory [`AssetSource`] serving compile-time embedded editor SVG icons.
pub struct EditorAssets;

impl AssetSource for EditorAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        if path == ICON_REPLICANT_LOGO {
            return Ok(Some(Cow::Borrowed(REPLICANT_LOGO_PNG)));
        }
        Ok(ALL_ICONS
            .iter()
            .find(|(p, _)| *p == path)
            .map(|(_, bytes)| Cow::Borrowed(*bytes)))
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        Ok(ALL_ICONS
            .iter()
            .filter(|(p, _)| path.is_empty() || p.starts_with(path))
            .map(|(p, _)| SharedString::from(*p))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_all_dock_icons() {
        let assets = EditorAssets;
        for (path, _) in ALL_ICONS {
            let bytes = assets
                .load(path)
                .expect("asset load should not error")
                .expect("icon should exist");
            assert!(bytes.starts_with(b"<svg"), "icon {path} should be SVG");
        }
        assert!(assets.load("icons/nonexistent.svg").unwrap().is_none());
        assert_eq!(assets.list("icons/").unwrap().len(), ALL_ICONS.len());
    }
}
