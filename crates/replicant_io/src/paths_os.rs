use std::env;
use std::path::PathBuf;

use crate::error::{IoError, IoResult};

/// Resolved OS-native root directories for each [`crate::StorageDomain`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DesktopStoragePaths {
    pub assets: PathBuf,
    pub save_data: PathBuf,
    pub config: PathBuf,
    pub cache: PathBuf,
}

impl DesktopStoragePaths {
    /// Resolves standard per-OS user directories for `app_name` alongside an explicit `assets_dir`.
    ///
    /// - **Windows**: `%APPDATA%\<app>\saves`, `%APPDATA%\<app>\config`, `%LOCALAPPDATA%\<app>\cache`
    /// - **macOS**: `~/Library/Application Support/<app>/saves`, `.../config`, `~/Library/Caches/<app>`
    /// - **Linux / Unix**: `$XDG_DATA_HOME/<app>/saves`, `$XDG_CONFIG_HOME/<app>`, `$XDG_CACHE_HOME/<app>`
    pub fn for_app(app_name: &str, assets_dir: impl Into<PathBuf>) -> IoResult<Self> {
        validate_app_name(app_name)?;
        let assets = assets_dir.into();

        #[cfg(target_os = "windows")]
        let (save_data, config, cache) = {
            let roaming = env::var_os("APPDATA")
                .map(PathBuf::from)
                .or_else(|| env::var_os("USERPROFILE").map(|h| PathBuf::from(h).join("AppData").join("Roaming")))
                .unwrap_or_else(env::temp_dir);
            let local = env::var_os("LOCALAPPDATA")
                .map(PathBuf::from)
                .or_else(|| env::var_os("USERPROFILE").map(|h| PathBuf::from(h).join("AppData").join("Local")))
                .unwrap_or_else(|| roaming.clone());

            (
                roaming.join(app_name).join("saves"),
                roaming.join(app_name).join("config"),
                local.join(app_name).join("cache"),
            )
        };

        #[cfg(target_os = "macos")]
        let (save_data, config, cache) = {
            let home = env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(env::temp_dir);
            let app_support = home
                .join("Library")
                .join("Application Support")
                .join(app_name);
            let caches = home.join("Library").join("Caches").join(app_name);
            (
                app_support.join("saves"),
                app_support.join("config"),
                caches,
            )
        };

        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        let (save_data, config, cache) = {
            let home = env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(env::temp_dir);
            let data_base = env::var_os("XDG_DATA_HOME")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| home.join(".local").join("share"));
            let config_base = env::var_os("XDG_CONFIG_HOME")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| home.join(".config"));
            let cache_base = env::var_os("XDG_CACHE_HOME")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| home.join(".cache"));

            (
                data_base.join(app_name).join("saves"),
                config_base.join(app_name),
                cache_base.join(app_name),
            )
        };

        Ok(Self {
            assets,
            save_data,
            config,
            cache,
        })
    }

    /// Creates a self-contained directory layout under `base_dir` (ideal for portable builds and tests).
    pub fn under_dir(base_dir: impl Into<PathBuf>) -> Self {
        let base = base_dir.into();
        Self {
            assets: base.join("assets"),
            save_data: base.join("saves"),
            config: base.join("config"),
            cache: base.join("cache"),
        }
    }
}

fn validate_app_name(app_name: &str) -> IoResult<()> {
    if app_name.is_empty()
        || app_name == "."
        || app_name == ".."
        || app_name
            .chars()
            .any(|c| c == '/' || c == '\\' || c == ':' || c == '\0' || c.is_control())
    {
        return Err(IoError::InvalidPath {
            path: app_name.to_string(),
            reason: "app_name must be a non-empty single directory name",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_os_paths_and_rejects_invalid_app_names() {
        let paths = DesktopStoragePaths::for_app("replicant_game", "assets").unwrap();
        assert_eq!(paths.assets, PathBuf::from("assets"));
        assert!(paths.save_data.to_string_lossy().contains("replicant_game"));
        assert!(paths.config.to_string_lossy().contains("replicant_game"));
        assert!(paths.cache.to_string_lossy().contains("replicant_game"));

        assert!(DesktopStoragePaths::for_app("", "assets").is_err());
        assert!(DesktopStoragePaths::for_app("../escape", "assets").is_err());
        assert!(DesktopStoragePaths::for_app("bad/name", "assets").is_err());
    }

    #[test]
    fn under_dir_builds_portable_layout() {
        let paths = DesktopStoragePaths::under_dir("portable_root");
        assert_eq!(paths.assets, PathBuf::from("portable_root").join("assets"));
        assert_eq!(paths.save_data, PathBuf::from("portable_root").join("saves"));
        assert_eq!(paths.config, PathBuf::from("portable_root").join("config"));
        assert_eq!(paths.cache, PathBuf::from("portable_root").join("cache"));
    }
}
