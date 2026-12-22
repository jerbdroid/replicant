use std::any::TypeId;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Weak};

use replicant_io::{StorageDomain, VfsPath, VfsUri};

use crate::asset::Asset;
use crate::error::AssetError;

/// Canonical logical identifier for an asset, optionally addressing a labeled sub-asset
/// within a container (e.g. `"assets://models/helmet.glb#mesh/0"`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AssetPath {
    uri: VfsUri,
    label: Option<String>,
}

impl AssetPath {
    /// Creates an [`AssetPath`] from a [`VfsUri`] with no sub-asset label.
    #[must_use]
    pub fn from_uri(uri: VfsUri) -> Self {
        Self { uri, label: None }
    }

    /// Creates an [`AssetPath`] in [`StorageDomain::Assets`] from a relative path string.
    pub fn assets(path: impl AsRef<str>) -> Result<Self, AssetError> {
        let vfs_path = VfsPath::new(path).map_err(AssetError::from)?;
        Ok(Self::from_uri(VfsUri::new(StorageDomain::Assets, vfs_path)))
    }

    /// Parses `"<domain>://<path>"` or `"<domain>://<path>#<label>"`.
    ///
    /// If no scheme is present (e.g. `"textures/albedo.ktx2"`), defaults to `assets://`.
    pub fn parse(raw: &str) -> Result<Self, AssetError> {
        let (uri_part, label) = match raw.split_once('#') {
            Some((u, l)) => {
                if l.is_empty() {
                    return Err(AssetError::InvalidUri(format!(
                        "empty sub-asset label after '#' in '{raw}'"
                    )));
                }
                (u, Some(l.to_string()))
            }
            None => (raw, None),
        };

        let uri = if uri_part.contains("://") {
            VfsUri::parse(uri_part).map_err(|e| AssetError::InvalidUri(e.to_string()))?
        } else {
            let vfs_path =
                VfsPath::new(uri_part).map_err(|e| AssetError::InvalidUri(e.to_string()))?;
            VfsUri::new(StorageDomain::Assets, vfs_path)
        };

        Ok(Self { uri, label })
    }

    /// Returns a copy of this path with the given sub-asset `#label`.
    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    #[inline]
    #[must_use]
    pub fn uri(&self) -> &VfsUri {
        &self.uri
    }

    #[inline]
    #[must_use]
    pub const fn domain(&self) -> StorageDomain {
        self.uri.domain
    }

    #[inline]
    #[must_use]
    pub fn path(&self) -> &VfsPath {
        &self.uri.path
    }

    #[inline]
    #[must_use]
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    /// Returns the lowercased file extension without leading `.`, if present.
    #[must_use]
    pub fn extension(&self) -> Option<&str> {
        let file = self.uri.path.file_name()?;
        let (_, ext) = file.rsplit_once('.')?;
        if ext.is_empty() { None } else { Some(ext) }
    }
}

impl fmt::Display for AssetPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.label {
            Some(label) => write!(f, "{}#{label}", self.uri),
            None => fmt::Display::fmt(&self.uri, f),
        }
    }
}

impl From<VfsUri> for AssetPath {
    fn from(uri: VfsUri) -> Self {
        Self::from_uri(uri)
    }
}

/// Type-erased generational asset identifier used internally by [`crate::AssetServer`]
/// and [`crate::AssetGraph`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct UntypedAssetId {
    pub type_id: TypeId,
    pub index: u32,
    pub generation: u32,
}

impl UntypedAssetId {
    #[inline]
    #[must_use]
    pub const fn new(type_id: TypeId, index: u32, generation: u32) -> Self {
        Self {
            type_id,
            index,
            generation,
        }
    }
}

impl fmt::Debug for UntypedAssetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "UntypedAssetId({:?}:{}:v{})",
            self.type_id, self.index, self.generation
        )
    }
}

/// Lightweight, `Copy` generational handle identifying an asset of type `T`.
///
/// Suitable for hot render loops and ECS components; does not participate in ref-counting.
pub struct AssetId<T: Asset> {
    index: u32,
    generation: u32,
    _marker: PhantomData<fn() -> T>,
}

impl<T: Asset> AssetId<T> {
    #[inline]
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self {
            index,
            generation,
            _marker: PhantomData,
        }
    }

    #[inline]
    #[must_use]
    pub const fn index(self) -> u32 {
        self.index
    }

    #[inline]
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }

    #[inline]
    #[must_use]
    pub fn untyped(self) -> UntypedAssetId {
        UntypedAssetId::new(TypeId::of::<T>(), self.index, self.generation)
    }

    #[inline]
    #[must_use]
    pub fn try_from_untyped(id: UntypedAssetId) -> Option<Self> {
        if id.type_id == TypeId::of::<T>() {
            Some(Self::new(id.index, id.generation))
        } else {
            None
        }
    }
}

impl<T: Asset> Clone for AssetId<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Asset> Copy for AssetId<T> {}

impl<T: Asset> PartialEq for AssetId<T> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}

impl<T: Asset> Eq for AssetId<T> {}

impl<T: Asset> Hash for AssetId<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.generation.hash(state);
    }
}

impl<T: Asset> fmt::Debug for AssetId<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AssetId({}:v{})", self.index, self.generation)
    }
}

/// Internal ref-count sentinel that notifies [`crate::AssetServer`] when the last strong
/// handle to an asset is dropped.
pub(crate) struct DropNotifier {
    id: UntypedAssetId,
    drop_tx: Sender<UntypedAssetId>,
}

impl DropNotifier {
    pub(crate) fn new(id: UntypedAssetId, drop_tx: Sender<UntypedAssetId>) -> Self {
        Self { id, drop_tx }
    }

    #[inline]
    pub(crate) const fn id(&self) -> UntypedAssetId {
        self.id
    }
}

impl Drop for DropNotifier {
    fn drop(&mut self) {
        let _ = self.drop_tx.send(self.id);
    }
}

/// Strong reference-counted handle to a managed asset of type `T`.
///
/// Cloning increments an atomic reference count. When the last strong [`Handle<T>`]
/// (or [`UntypedHandle`]) is dropped, the asset is queued for garbage collection and
/// deferred GPU retirement on the next main-thread commit pass.
pub struct Handle<T: Asset> {
    id: AssetId<T>,
    notifier: Arc<DropNotifier>,
}

impl<T: Asset> Handle<T> {
    pub(crate) fn new(id: AssetId<T>, notifier: Arc<DropNotifier>) -> Self {
        Self { id, notifier }
    }

    #[inline]
    #[must_use]
    pub const fn id(&self) -> AssetId<T> {
        self.id
    }

    #[inline]
    #[must_use]
    pub fn untyped_id(&self) -> UntypedAssetId {
        self.id.untyped()
    }

    #[inline]
    #[must_use]
    pub fn strong_count(&self) -> usize {
        Arc::strong_count(&self.notifier)
    }

    /// Creates a non-owning [`WeakHandle<T>`] that does not keep the asset resident.
    #[inline]
    #[must_use]
    pub fn downgrade(&self) -> WeakHandle<T> {
        WeakHandle {
            id: self.id,
            weak: Arc::downgrade(&self.notifier),
        }
    }

    /// Converts this typed handle into a type-erased strong [`UntypedHandle`].
    #[inline]
    #[must_use]
    pub fn untyped(self) -> UntypedHandle {
        UntypedHandle {
            notifier: self.notifier,
        }
    }

    /// Clones this handle as a type-erased strong [`UntypedHandle`].
    #[inline]
    #[must_use]
    pub fn clone_untyped(&self) -> UntypedHandle {
        UntypedHandle {
            notifier: Arc::clone(&self.notifier),
        }
    }
}

impl<T: Asset> Clone for Handle<T> {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            notifier: Arc::clone(&self.notifier),
        }
    }
}

impl<T: Asset> PartialEq for Handle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl<T: Asset> Eq for Handle<T> {}

impl<T: Asset> Hash for Handle<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl<T: Asset> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Handle({}:v{}, refs={})",
            self.id.index,
            self.id.generation,
            self.strong_count()
        )
    }
}

/// Non-owning handle to a managed asset of type `T`.
pub struct WeakHandle<T: Asset> {
    id: AssetId<T>,
    weak: Weak<DropNotifier>,
}

impl<T: Asset> WeakHandle<T> {
    #[inline]
    #[must_use]
    pub const fn id(&self) -> AssetId<T> {
        self.id
    }

    #[inline]
    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.weak.strong_count() > 0
    }

    /// Attempts to upgrade to a strong [`Handle<T>`] if the asset still has live strong refs.
    #[inline]
    #[must_use]
    pub fn upgrade(&self) -> Option<Handle<T>> {
        self.weak.upgrade().map(|notifier| Handle {
            id: self.id,
            notifier,
        })
    }
}

impl<T: Asset> Clone for WeakHandle<T> {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            weak: Weak::clone(&self.weak),
        }
    }
}

impl<T: Asset> PartialEq for WeakHandle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl<T: Asset> Eq for WeakHandle<T> {}

impl<T: Asset> fmt::Debug for WeakHandle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "WeakHandle({}:v{}, alive={})",
            self.id.index,
            self.id.generation,
            self.is_alive()
        )
    }
}

/// Type-erased strong reference-counted asset handle.
#[derive(Clone)]
pub struct UntypedHandle {
    notifier: Arc<DropNotifier>,
}

impl UntypedHandle {
    pub(crate) fn new(notifier: Arc<DropNotifier>) -> Self {
        Self { notifier }
    }

    #[inline]
    #[must_use]
    pub fn id(&self) -> UntypedAssetId {
        self.notifier.id()
    }

    #[inline]
    #[must_use]
    pub fn strong_count(&self) -> usize {
        Arc::strong_count(&self.notifier)
    }

    /// Attempts to downcast back to a strongly typed [`Handle<T>`].
    pub fn try_typed<T: Asset>(self) -> Result<Handle<T>, Self> {
        if let Some(id) = AssetId::<T>::try_from_untyped(self.notifier.id()) {
            Ok(Handle {
                id,
                notifier: self.notifier,
            })
        } else {
            Err(self)
        }
    }

    /// Clones and downcasts to a typed [`Handle<T>`] if the underlying type matches `T`.
    #[must_use]
    pub fn clone_typed<T: Asset>(&self) -> Option<Handle<T>> {
        let id = AssetId::<T>::try_from_untyped(self.notifier.id())?;
        Some(Handle {
            id,
            notifier: Arc::clone(&self.notifier),
        })
    }
}

impl PartialEq for UntypedHandle {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}

impl Eq for UntypedHandle {}

impl Hash for UntypedHandle {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id().hash(state);
    }
}

impl fmt::Debug for UntypedHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "UntypedHandle({:?}, refs={})",
            self.id(),
            self.strong_count()
        )
    }
}
