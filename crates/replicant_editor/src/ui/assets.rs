//! Embedded SVG icon assets and GPUI [`AssetSource`] for the Replicant Editor.

use std::borrow::Cow;

use gpui::{AssetSource, Result, SharedString};

pub const ICON_HIERARCHY: &str = "icons/hierarchy.svg";
pub const ICON_ASSETS: &str = "icons/assets.svg";
pub const ICON_CONSOLE: &str = "icons/console.svg";
pub const ICON_INSPECTOR: &str = "icons/inspector.svg";

const HIERARCHY_SVG: &[u8] = include_bytes!("../../assets/icons/hierarchy.svg");
const ASSETS_SVG: &[u8] = include_bytes!("../../assets/icons/assets.svg");
const CONSOLE_SVG: &[u8] = include_bytes!("../../assets/icons/console.svg");
const INSPECTOR_SVG: &[u8] = include_bytes!("../../assets/icons/inspector.svg");

const ALL_ICONS: &[(&str, &[u8])] = &[
    (ICON_HIERARCHY, HIERARCHY_SVG),
    (ICON_ASSETS, ASSETS_SVG),
    (ICON_CONSOLE, CONSOLE_SVG),
    (ICON_INSPECTOR, INSPECTOR_SVG),
];

/// In-memory [`AssetSource`] serving compile-time embedded editor SVG icons.
pub struct EditorAssets;

impl AssetSource for EditorAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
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
