use std::fmt;

use crate::error::{IoError, IoResult};

/// Logical storage domain separating read-only game assets from writable user data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StorageDomain {
    /// Cooked game content (shaders, textures, levels). Read-only by VFS policy.
    Assets,
    /// Player progress and profiles (written atomically).
    SaveData,
    /// User preferences and keybindings.
    Config,
    /// Regenerable caches (e.g. pipeline state caches). May be evicted by the OS.
    Cache,
}

impl StorageDomain {
    pub const fn scheme(self) -> &'static str {
        match self {
            Self::Assets => "assets",
            Self::SaveData => "save",
            Self::Config => "config",
            Self::Cache => "cache",
        }
    }

    pub fn from_scheme(scheme: &str) -> Option<Self> {
        if scheme.eq_ignore_ascii_case("assets") {
            Some(Self::Assets)
        } else if scheme.eq_ignore_ascii_case("save") {
            Some(Self::SaveData)
        } else if scheme.eq_ignore_ascii_case("config") {
            Some(Self::Config)
        } else if scheme.eq_ignore_ascii_case("cache") {
            Some(Self::Cache)
        } else {
            None
        }
    }

    pub const fn is_read_only(self) -> bool {
        matches!(self, Self::Assets)
    }
}

impl fmt::Display for StorageDomain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.scheme())
    }
}

/// Validated, canonicalized virtual filesystem path.
///
/// Invariants:
/// - UTF-8, forward-slash (`/`) separated, lowercased for cross-platform case consistency.
/// - No leading or trailing `/`, no empty segments (`a//b`), no `.` or `..` traversal segments.
/// - No backslashes (`\`), colons (`:`), NUL bytes, or control characters.
/// - An empty `VfsPath` can only be constructed via [`VfsPath::root`] to represent a domain root.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VfsPath(String);

impl VfsPath {
    /// Represents the root directory of a [`StorageDomain`] (e.g. for `ListDir`).
    pub const fn root() -> Self {
        Self(String::new())
    }

    /// Validates and canonicalizes a non-empty virtual path.
    pub fn new(raw: impl AsRef<str>) -> IoResult<Self> {
        let s = raw.as_ref();
        if s.is_empty() {
            return Err(IoError::InvalidPath {
                path: s.to_string(),
                reason: "path cannot be empty (use VfsPath::root() for domain root)",
            });
        }
        if s.starts_with('/') || s.ends_with('/') {
            return Err(IoError::InvalidPath {
                path: s.to_string(),
                reason: "path must not start or end with '/'",
            });
        }
        for ch in s.chars() {
            if ch == '\0' {
                return Err(IoError::InvalidPath {
                    path: s.to_string(),
                    reason: "path must not contain NUL bytes",
                });
            }
            if ch == '\\' {
                return Err(IoError::InvalidPath {
                    path: s.to_string(),
                    reason: "path must use '/' separators instead of '\\'",
                });
            }
            if ch == ':' {
                return Err(IoError::InvalidPath {
                    path: s.to_string(),
                    reason: "path must not contain ':' (use VfsUri for scheme prefixes)",
                });
            }
            if ch.is_control() {
                return Err(IoError::InvalidPath {
                    path: s.to_string(),
                    reason: "path must not contain control characters",
                });
            }
        }

        for segment in s.split('/') {
            if segment.is_empty() {
                return Err(IoError::InvalidPath {
                    path: s.to_string(),
                    reason: "path must not contain empty segments ('//')",
                });
            }
            if segment == "." || segment == ".." {
                return Err(IoError::InvalidPath {
                    path: s.to_string(),
                    reason: "path must not contain '.' or '..' traversal segments",
                });
            }
        }

        Ok(Self(s.to_lowercase()))
    }

    pub fn is_root(&self) -> bool {
        self.0.is_empty()
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn segments(&self) -> impl Iterator<Item = &str> {
        let s = self.0.as_str();
        s.split('/').filter(|seg| !seg.is_empty())
    }

    pub fn file_name(&self) -> Option<&str> {
        if self.is_root() {
            None
        } else {
            self.0.rsplit('/').next()
        }
    }

    pub fn parent(&self) -> Option<Self> {
        if self.is_root() {
            return None;
        }
        match self.0.rfind('/') {
            Some(idx) => Some(Self(self.0[..idx].to_string())),
            None => Some(Self::root()),
        }
    }

    pub fn join(&self, relative: impl AsRef<str>) -> IoResult<Self> {
        let child = Self::new(relative)?;
        if self.is_root() {
            Ok(child)
        } else {
            Ok(Self(format!("{}/{}", self.0, child.0)))
        }
    }
}

impl AsRef<str> for VfsPath {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for VfsPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl TryFrom<&str> for VfsPath {
    type Error = IoError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl TryFrom<String> for VfsPath {
    type Error = IoError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

/// Combined [`StorageDomain`] and [`VfsPath`] parsed from `"<domain>://<path>"`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VfsUri {
    pub domain: StorageDomain,
    pub path: VfsPath,
}

impl VfsUri {
    pub fn new(domain: StorageDomain, path: VfsPath) -> Self {
        Self { domain, path }
    }

    /// Parses a logical URI such as `"assets://textures/hero.ktx2"` or `"save://"`.
    pub fn parse(raw: &str) -> IoResult<Self> {
        let Some((scheme, rest)) = raw.split_once("://") else {
            return Err(IoError::InvalidPath {
                path: raw.to_string(),
                reason: "URI must be formatted as '<domain>://<path>'",
            });
        };

        let domain = StorageDomain::from_scheme(scheme).ok_or_else(|| IoError::InvalidPath {
            path: raw.to_string(),
            reason: "unknown storage domain scheme (expected assets, save, config, or cache)",
        })?;

        let path = if rest.is_empty() {
            VfsPath::root()
        } else {
            VfsPath::new(rest)?
        };

        Ok(Self { domain, path })
    }
}

impl fmt::Display for VfsUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}://{}", self.domain.scheme(), self.path.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vfs_path_normalizes_case_and_supports_navigation() {
        let p = VfsPath::new("Textures/Characters/Hero_Diffuse.KTX2").unwrap();
        assert_eq!(p.as_str(), "textures/characters/hero_diffuse.ktx2");
        assert_eq!(p.file_name(), Some("hero_diffuse.ktx2"));
        assert_eq!(
            p.segments().collect::<Vec<_>>(),
            vec!["textures", "characters", "hero_diffuse.ktx2"]
        );

        let parent = p.parent().unwrap();
        assert_eq!(parent.as_str(), "textures/characters");
        assert_eq!(parent.parent().unwrap().as_str(), "textures");
        assert!(parent.parent().unwrap().parent().unwrap().is_root());
        assert_eq!(VfsPath::root().parent(), None);
        assert_eq!(VfsPath::root().file_name(), None);

        let joined = VfsPath::root().join("Shaders/PBR.spv").unwrap();
        assert_eq!(joined.as_str(), "shaders/pbr.spv");
        let nested = joined.parent().unwrap().join("sky.spv").unwrap();
        assert_eq!(nested.as_str(), "shaders/sky.spv");
    }

    #[test]
    fn vfs_path_rejects_invalid_and_traversal_inputs() {
        let invalid_cases = [
            "",
            "/",
            "/textures/hero.png",
            "textures/hero.png/",
            "textures//hero.png",
            "textures\\hero.png",
            "C:/textures/hero.png",
            "assets:textures/hero.png",
            ".",
            "..",
            "textures/./hero.png",
            "textures/../secret.txt",
            "textures/hero\0.png",
            "textures/hero\n.png",
        ];

        for bad in invalid_cases {
            assert!(
                VfsPath::new(bad).is_err(),
                "expected VfsPath::new({bad:?}) to fail"
            );
        }
    }

    #[test]
    fn vfs_uri_parses_domains_and_root() {
        let uri = VfsUri::parse("Assets://Textures/Hero.ktx2").unwrap();
        assert_eq!(uri.domain, StorageDomain::Assets);
        assert_eq!(uri.path.as_str(), "textures/hero.ktx2");
        assert_eq!(uri.to_string(), "assets://textures/hero.ktx2");

        let root_uri = VfsUri::parse("save://").unwrap();
        assert_eq!(root_uri.domain, StorageDomain::SaveData);
        assert!(root_uri.path.is_root());
        assert_eq!(root_uri.to_string(), "save://");

        assert!(VfsUri::parse("textures/hero.ktx2").is_err());
        assert!(VfsUri::parse("unknown://foo.bin").is_err());
        assert!(VfsUri::parse("save://../escape.bin").is_err());
    }

    #[test]
    fn storage_domain_read_only_policy() {
        assert!(StorageDomain::Assets.is_read_only());
        assert!(!StorageDomain::SaveData.is_read_only());
        assert!(!StorageDomain::Config.is_read_only());
        assert!(!StorageDomain::Cache.is_read_only());
    }
}
