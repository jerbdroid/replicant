//! Typed ECS query API for [`ScriptWorld`] (`world.query::<Q>()` and `world.query_mut::<Q>()`).
//!
//! Supports arbitrary combinations of:
//! - [`ScriptEntity`] (entity handle)
//! - `&C` / `&mut C` (user [`ScriptComponent`]s)
//! - `&ScriptTransform` / `&mut ScriptTransform` (yielding [`Mut<'_, ScriptTransform>`] with O(1) dirty tracking)
//! - `&str` (mirrored entity `Name`)
//! - `Option<T>` (optional components)
//! - [`With<C>`] / [`Without<C>`] (existence filters)
//! - Tuples up to 8 elements
//!
//! Queries automatically drive iteration from the **smallest required dense column** and join
//! all other components in O(1) via [`EntitySlot`] indexing.

use std::any::TypeId;
use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::schema::ScriptComponent;
use crate::storage::{EntitySlot, SPARSE_NONE, SparseSet, TransformStorage};
use crate::types::{ScriptEntity, ScriptTransform};
use crate::world::{ComponentColumn, DynComponentColumn, ScriptWorld};

/// Smart mutable reference returned by mutable [`ScriptTransform`] queries.
///
/// Reading via [`Deref`] does not mark the transform dirty. Calling [`DerefMut`] flips the
/// entity's per-element dirty flag in O(1) so host Sync-Out only transmits modified transforms.
pub struct Mut<'w, T> {
    value: &'w mut T,
    dirty: &'w mut bool,
    any_dirty: &'w AtomicBool,
}

impl<'w, T> Mut<'w, T> {
    #[inline]
    pub(crate) fn new(value: &'w mut T, dirty: &'w mut bool, any_dirty: &'w AtomicBool) -> Self {
        Self {
            value,
            dirty,
            any_dirty,
        }
    }

    /// Returns `true` if this value has been marked dirty since the last Sync-Out.
    #[inline]
    #[must_use]
    pub fn is_changed(&self) -> bool {
        *self.dirty
    }

    /// Returns a mutable reference without marking the value dirty.
    #[inline]
    pub fn bypass_change_detection(&mut self) -> &mut T {
        self.value
    }
}

impl<T> Deref for Mut<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.value
    }
}

impl<T> DerefMut for Mut<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        *self.dirty = true;
        self.any_dirty.store(true, Ordering::Relaxed);
        self.value
    }
}

impl<T: fmt::Debug> fmt::Debug for Mut<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.value.fmt(f)
    }
}

impl<T: PartialEq> PartialEq<T> for Mut<'_, T> {
    #[inline]
    fn eq(&self, other: &T) -> bool {
        *self.value == *other
    }
}

/// Query filter requiring that matched entities have component `C`, without fetching `&C`.
#[derive(Debug, Clone, Copy, Default)]
pub struct With<C: ScriptComponent>(PhantomData<fn() -> C>);

/// Query filter requiring that matched entities do **not** have component `C`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Without<C: ScriptComponent>(PhantomData<fn() -> C>);

/// Identifies a distinct storage inside [`ScriptWorld`] for runtime alias checking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)]
pub enum StorageKey {
    Transform,
    Name,
    Component(TypeId),
}

/// Access descriptor emitted by each query term before iteration starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)]
pub struct StorageAccess {
    pub key: StorageKey,
    pub mutable: bool,
}

/// Candidate dense slot slice offered by a query term to drive iteration.
#[doc(hidden)]
pub enum DriverHint<'w> {
    /// Term does not constrain the entity set (e.g. `ScriptEntity`, `Option<T>`, `Without<C>`).
    None,
    /// Term requires a column that does not exist or is empty; the query yields 0 items.
    Empty,
    /// Term requires membership in this packed `EntitySlot` slice.
    Slots(&'w [EntitySlot]),
}

impl<'w> DriverHint<'w> {
    #[inline]
    fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Empty, _) | (_, Self::Empty) => Self::Empty,
            (Self::None, x) | (x, Self::None) => x,
            (Self::Slots(a), Self::Slots(b)) => {
                if a.len() <= b.len() {
                    Self::Slots(a)
                } else {
                    Self::Slots(b)
                }
            }
        }
    }
}

/// Disjoint raw pointers to [`ScriptWorld`] storages constructed once per `query_mut` call.
///
/// Avoids re-borrowing `&mut ScriptWorld` across tuple elements, keeping mutable queries
/// strictly aliasing-free under Stacked/Tree Borrows once `validate_access` succeeds.
#[doc(hidden)]
pub struct QueryWorldPtr<'w> {
    pub(crate) slot_to_entity: &'w [ScriptEntity],
    pub(crate) transforms: *mut TransformStorage,
    pub(crate) names: *const SparseSet<String>,
    pub(crate) columns_ptr: *mut Box<dyn DynComponentColumn>,
    pub(crate) type_id_to_col: &'w HashMap<TypeId, usize>,
}

impl<'w> QueryWorldPtr<'w> {
    #[inline]
    pub(crate) fn from_world_mut(world: &'w mut ScriptWorld) -> Self {
        world.as_query_world_ptr()
    }

    #[inline]
    pub(crate) fn from_world_ref(world: &'w ScriptWorld) -> Self {
        world.as_query_world_ptr_ref()
    }

    #[inline]
    unsafe fn column_ref<C: ScriptComponent>(&self) -> Option<&'w SparseSet<C>> {
        let &col_idx = self.type_id_to_col.get(&TypeId::of::<C>())?;
        let col: &'w dyn DynComponentColumn = unsafe { &**self.columns_ptr.add(col_idx) };
        col.as_any()
            .downcast_ref::<ComponentColumn<C>>()
            .map(|c| c.values())
    }

    #[inline]
    unsafe fn column_mut<C: ScriptComponent>(&self) -> Option<&'w mut SparseSet<C>> {
        let &col_idx = self.type_id_to_col.get(&TypeId::of::<C>())?;
        let col_box: &'w mut Box<dyn DynComponentColumn> =
            unsafe { &mut *self.columns_ptr.add(col_idx) };
        col_box
            .as_any_mut()
            .downcast_mut::<ComponentColumn<C>>()
            .map(|c| c.values_mut())
    }
}

/// Validates that no two terms in a mutable query alias the same storage with a write.
pub(crate) fn validate_access<Q: WorldQuery>() {
    let mut accesses = Vec::with_capacity(8);
    Q::collect_access(&mut accesses);
    for i in 0..accesses.len() {
        for j in (i + 1)..accesses.len() {
            if accesses[i].key == accesses[j].key && (accesses[i].mutable || accesses[j].mutable) {
                panic!(
                    "ScriptWorld::query_mut conflict: multiple terms access {:?} with at least one mutable borrow",
                    accesses[i].key
                );
            }
        }
    }
}

#[inline]
fn dense_index_from_sparse(sparse: &[u32], slot: EntitySlot) -> Option<usize> {
    let dense = *sparse.get(slot.index())?;
    if dense == SPARSE_NONE {
        None
    } else {
        Some(dense as usize)
    }
}

/// Trait implemented by all types that can be queried from [`ScriptWorld`].
///
/// # Safety
/// Implementors must accurately report all accessed storages in `collect_access` and must only
/// dereference the storage element corresponding to the `slot` passed to `fetch`.
pub unsafe trait WorldQuery {
    /// The item yielded for each matching entity.
    type Item<'w>;

    #[doc(hidden)]
    type Fetch<'w>;

    #[doc(hidden)]
    fn collect_access(out: &mut Vec<StorageAccess>);

    #[doc(hidden)]
    unsafe fn init_fetch<'w>(world: &QueryWorldPtr<'w>) -> Self::Fetch<'w>;

    #[doc(hidden)]
    fn driver_hint<'w>(fetch: &Self::Fetch<'w>) -> DriverHint<'w>;

    #[doc(hidden)]
    unsafe fn fetch<'w>(fetch: &Self::Fetch<'w>, slot: EntitySlot) -> Option<Self::Item<'w>>;
}

/// Marker trait for [`WorldQuery`] types that only perform shared (read-only) access.
///
/// Enables calling [`ScriptWorld::query`] with `&ScriptWorld`.
///
/// # Safety
/// Implementors must never mutate any component storage during `init_fetch` or `fetch`.
pub unsafe trait ReadOnlyWorldQuery: WorldQuery {}

// -----------------------------------------------------------------------------
// Unit ()
// -----------------------------------------------------------------------------

unsafe impl WorldQuery for () {
    type Item<'w> = ();
    type Fetch<'w> = ();

    fn collect_access(_out: &mut Vec<StorageAccess>) {}

    unsafe fn init_fetch<'w>(_world: &QueryWorldPtr<'w>) -> Self::Fetch<'w> {}

    fn driver_hint<'w>(_fetch: &Self::Fetch<'w>) -> DriverHint<'w> {
        DriverHint::None
    }

    unsafe fn fetch<'w>(_fetch: &Self::Fetch<'w>, _slot: EntitySlot) -> Option<Self::Item<'w>> {
        Some(())
    }
}

unsafe impl ReadOnlyWorldQuery for () {}

// -----------------------------------------------------------------------------
// ScriptEntity
// -----------------------------------------------------------------------------

unsafe impl WorldQuery for ScriptEntity {
    type Item<'w> = ScriptEntity;
    type Fetch<'w> = &'w [ScriptEntity];

    fn collect_access(_out: &mut Vec<StorageAccess>) {}

    unsafe fn init_fetch<'w>(world: &QueryWorldPtr<'w>) -> Self::Fetch<'w> {
        world.slot_to_entity
    }

    fn driver_hint<'w>(_fetch: &Self::Fetch<'w>) -> DriverHint<'w> {
        DriverHint::None
    }

    unsafe fn fetch<'w>(fetch: &Self::Fetch<'w>, slot: EntitySlot) -> Option<Self::Item<'w>> {
        let entity = *fetch.get(slot.index())?;
        entity.is_valid().then_some(entity)
    }
}

unsafe impl ReadOnlyWorldQuery for ScriptEntity {}

// -----------------------------------------------------------------------------
// &C (user ScriptComponent)
// -----------------------------------------------------------------------------

#[doc(hidden)]
pub struct RefComponentFetch<'w, C> {
    sparse: &'w [u32],
    slots: &'w [EntitySlot],
    values: &'w [C],
}

unsafe impl<C: ScriptComponent> WorldQuery for &C {
    type Item<'w> = &'w C;
    type Fetch<'w> = Option<RefComponentFetch<'w, C>>;

    fn collect_access(out: &mut Vec<StorageAccess>) {
        out.push(StorageAccess {
            key: StorageKey::Component(TypeId::of::<C>()),
            mutable: false,
        });
    }

    unsafe fn init_fetch<'w>(world: &QueryWorldPtr<'w>) -> Self::Fetch<'w> {
        let set = unsafe { world.column_ref::<C>() }?;
        Some(RefComponentFetch {
            sparse: set.sparse(),
            slots: set.slots(),
            values: set.values(),
        })
    }

    fn driver_hint<'w>(fetch: &Self::Fetch<'w>) -> DriverHint<'w> {
        match fetch {
            Some(f) if !f.slots.is_empty() => DriverHint::Slots(f.slots),
            _ => DriverHint::Empty,
        }
    }

    unsafe fn fetch<'w>(fetch: &Self::Fetch<'w>, slot: EntitySlot) -> Option<Self::Item<'w>> {
        let f = fetch.as_ref()?;
        let idx = dense_index_from_sparse(f.sparse, slot)?;
        f.values.get(idx)
    }
}

unsafe impl<C: ScriptComponent> ReadOnlyWorldQuery for &C {}

// -----------------------------------------------------------------------------
// &mut C (user ScriptComponent)
// -----------------------------------------------------------------------------

#[doc(hidden)]
pub struct MutComponentFetch<'w, C> {
    sparse: &'w [u32],
    slots: &'w [EntitySlot],
    values_ptr: *mut C,
}

unsafe impl<C: ScriptComponent> WorldQuery for &mut C {
    type Item<'w> = &'w mut C;
    type Fetch<'w> = Option<MutComponentFetch<'w, C>>;

    fn collect_access(out: &mut Vec<StorageAccess>) {
        out.push(StorageAccess {
            key: StorageKey::Component(TypeId::of::<C>()),
            mutable: true,
        });
    }

    unsafe fn init_fetch<'w>(world: &QueryWorldPtr<'w>) -> Self::Fetch<'w> {
        let set = unsafe { world.column_mut::<C>() }?;
        let (sparse, slots, values_ptr) = set.raw_parts_mut();
        Some(MutComponentFetch {
            sparse,
            slots,
            values_ptr,
        })
    }

    fn driver_hint<'w>(fetch: &Self::Fetch<'w>) -> DriverHint<'w> {
        match fetch {
            Some(f) if !f.slots.is_empty() => DriverHint::Slots(f.slots),
            _ => DriverHint::Empty,
        }
    }

    unsafe fn fetch<'w>(fetch: &Self::Fetch<'w>, slot: EntitySlot) -> Option<Self::Item<'w>> {
        let f = fetch.as_ref()?;
        let idx = dense_index_from_sparse(f.sparse, slot)?;
        // SAFETY: `driver` yields unique EntitySlots, so `idx` is unique per yielded item,
        // and `validate_access` ensured no other term aliases this column.
        Some(unsafe { &mut *f.values_ptr.add(idx) })
    }
}

// -----------------------------------------------------------------------------
// &ScriptTransform
// -----------------------------------------------------------------------------

#[doc(hidden)]
pub struct RefTransformFetch<'w> {
    sparse: &'w [u32],
    slots: &'w [EntitySlot],
    values: &'w [ScriptTransform],
}

unsafe impl WorldQuery for &ScriptTransform {
    type Item<'w> = &'w ScriptTransform;
    type Fetch<'w> = RefTransformFetch<'w>;

    fn collect_access(out: &mut Vec<StorageAccess>) {
        out.push(StorageAccess {
            key: StorageKey::Transform,
            mutable: false,
        });
    }

    unsafe fn init_fetch<'w>(world: &QueryWorldPtr<'w>) -> Self::Fetch<'w> {
        let tf = unsafe { &*world.transforms };
        RefTransformFetch {
            sparse: tf.sparse(),
            slots: tf.slots(),
            values: tf.values(),
        }
    }

    fn driver_hint<'w>(fetch: &Self::Fetch<'w>) -> DriverHint<'w> {
        if fetch.slots.is_empty() {
            DriverHint::Empty
        } else {
            DriverHint::Slots(fetch.slots)
        }
    }

    unsafe fn fetch<'w>(fetch: &Self::Fetch<'w>, slot: EntitySlot) -> Option<Self::Item<'w>> {
        let idx = dense_index_from_sparse(fetch.sparse, slot)?;
        fetch.values.get(idx)
    }
}

unsafe impl ReadOnlyWorldQuery for &ScriptTransform {}

// -----------------------------------------------------------------------------
// &mut ScriptTransform -> Mut<'w, ScriptTransform>
// -----------------------------------------------------------------------------

#[doc(hidden)]
pub struct MutTransformFetch<'w> {
    sparse: &'w [u32],
    slots: &'w [EntitySlot],
    values_ptr: *mut ScriptTransform,
    dirty_ptr: *mut bool,
    any_dirty: &'w AtomicBool,
}

unsafe impl WorldQuery for &mut ScriptTransform {
    type Item<'w> = Mut<'w, ScriptTransform>;
    type Fetch<'w> = MutTransformFetch<'w>;

    fn collect_access(out: &mut Vec<StorageAccess>) {
        out.push(StorageAccess {
            key: StorageKey::Transform,
            mutable: true,
        });
    }

    unsafe fn init_fetch<'w>(world: &QueryWorldPtr<'w>) -> Self::Fetch<'w> {
        let tf = unsafe { &mut *world.transforms };
        let (sparse, slots, values_ptr, dirty_ptr, any_dirty) = tf.raw_parts_mut();
        MutTransformFetch {
            sparse,
            slots,
            values_ptr,
            dirty_ptr,
            any_dirty,
        }
    }

    fn driver_hint<'w>(fetch: &Self::Fetch<'w>) -> DriverHint<'w> {
        if fetch.slots.is_empty() {
            DriverHint::Empty
        } else {
            DriverHint::Slots(fetch.slots)
        }
    }

    unsafe fn fetch<'w>(fetch: &Self::Fetch<'w>, slot: EntitySlot) -> Option<Self::Item<'w>> {
        let idx = dense_index_from_sparse(fetch.sparse, slot)?;
        // SAFETY: `driver` yields unique EntitySlots, so `idx` is unique per yielded item,
        // giving disjoint `&mut ScriptTransform` and `&mut bool` references.
        let value = unsafe { &mut *fetch.values_ptr.add(idx) };
        let dirty = unsafe { &mut *fetch.dirty_ptr.add(idx) };
        Some(Mut::new(value, dirty, fetch.any_dirty))
    }
}

// -----------------------------------------------------------------------------
// &str (mirrored entity Name)
// -----------------------------------------------------------------------------

#[doc(hidden)]
pub struct RefNameFetch<'w> {
    sparse: &'w [u32],
    slots: &'w [EntitySlot],
    values: &'w [String],
}

unsafe impl WorldQuery for &str {
    type Item<'w> = &'w str;
    type Fetch<'w> = RefNameFetch<'w>;

    fn collect_access(out: &mut Vec<StorageAccess>) {
        out.push(StorageAccess {
            key: StorageKey::Name,
            mutable: false,
        });
    }

    unsafe fn init_fetch<'w>(world: &QueryWorldPtr<'w>) -> Self::Fetch<'w> {
        let names = unsafe { &*world.names };
        RefNameFetch {
            sparse: names.sparse(),
            slots: names.slots(),
            values: names.values(),
        }
    }

    fn driver_hint<'w>(fetch: &Self::Fetch<'w>) -> DriverHint<'w> {
        if fetch.slots.is_empty() {
            DriverHint::Empty
        } else {
            DriverHint::Slots(fetch.slots)
        }
    }

    unsafe fn fetch<'w>(fetch: &Self::Fetch<'w>, slot: EntitySlot) -> Option<Self::Item<'w>> {
        let idx = dense_index_from_sparse(fetch.sparse, slot)?;
        fetch.values.get(idx).map(String::as_str)
    }
}

unsafe impl ReadOnlyWorldQuery for &str {}

// -----------------------------------------------------------------------------
// Option<T>
// -----------------------------------------------------------------------------

unsafe impl<T: WorldQuery> WorldQuery for Option<T> {
    type Item<'w> = Option<T::Item<'w>>;
    type Fetch<'w> = T::Fetch<'w>;

    fn collect_access(out: &mut Vec<StorageAccess>) {
        T::collect_access(out);
    }

    unsafe fn init_fetch<'w>(world: &QueryWorldPtr<'w>) -> Self::Fetch<'w> {
        unsafe { T::init_fetch(world) }
    }

    fn driver_hint<'w>(_fetch: &Self::Fetch<'w>) -> DriverHint<'w> {
        DriverHint::None
    }

    unsafe fn fetch<'w>(fetch: &Self::Fetch<'w>, slot: EntitySlot) -> Option<Self::Item<'w>> {
        Some(unsafe { T::fetch(fetch, slot) })
    }
}

unsafe impl<T: ReadOnlyWorldQuery> ReadOnlyWorldQuery for Option<T> {}

// -----------------------------------------------------------------------------
// With<C> and Without<C>
// -----------------------------------------------------------------------------

#[doc(hidden)]
pub struct PresenceFetch<'w> {
    sparse: &'w [u32],
    slots: &'w [EntitySlot],
}

unsafe impl<C: ScriptComponent> WorldQuery for With<C> {
    type Item<'w> = ();
    type Fetch<'w> = Option<PresenceFetch<'w>>;

    fn collect_access(out: &mut Vec<StorageAccess>) {
        out.push(StorageAccess {
            key: StorageKey::Component(TypeId::of::<C>()),
            mutable: false,
        });
    }

    unsafe fn init_fetch<'w>(world: &QueryWorldPtr<'w>) -> Self::Fetch<'w> {
        let set = unsafe { world.column_ref::<C>() }?;
        Some(PresenceFetch {
            sparse: set.sparse(),
            slots: set.slots(),
        })
    }

    fn driver_hint<'w>(fetch: &Self::Fetch<'w>) -> DriverHint<'w> {
        match fetch {
            Some(f) if !f.slots.is_empty() => DriverHint::Slots(f.slots),
            _ => DriverHint::Empty,
        }
    }

    unsafe fn fetch<'w>(fetch: &Self::Fetch<'w>, slot: EntitySlot) -> Option<Self::Item<'w>> {
        let f = fetch.as_ref()?;
        dense_index_from_sparse(f.sparse, slot).map(|_| ())
    }
}

unsafe impl<C: ScriptComponent> ReadOnlyWorldQuery for With<C> {}

unsafe impl<C: ScriptComponent> WorldQuery for Without<C> {
    type Item<'w> = ();
    type Fetch<'w> = Option<&'w [u32]>;

    fn collect_access(out: &mut Vec<StorageAccess>) {
        out.push(StorageAccess {
            key: StorageKey::Component(TypeId::of::<C>()),
            mutable: false,
        });
    }

    unsafe fn init_fetch<'w>(world: &QueryWorldPtr<'w>) -> Self::Fetch<'w> {
        let set = unsafe { world.column_ref::<C>() }?;
        Some(set.sparse())
    }

    fn driver_hint<'w>(_fetch: &Self::Fetch<'w>) -> DriverHint<'w> {
        DriverHint::None
    }

    unsafe fn fetch<'w>(fetch: &Self::Fetch<'w>, slot: EntitySlot) -> Option<Self::Item<'w>> {
        match fetch {
            None => Some(()),
            Some(sparse) => dense_index_from_sparse(sparse, slot).is_none().then_some(()),
        }
    }
}

unsafe impl<C: ScriptComponent> ReadOnlyWorldQuery for Without<C> {}

// -----------------------------------------------------------------------------
// Tuples (1..=8)
// -----------------------------------------------------------------------------

macro_rules! impl_world_query_tuple {
    ($(($name:ident, $idx:tt)),+) => {
        unsafe impl<$($name: WorldQuery),+> WorldQuery for ($($name,)+) {
            type Item<'w> = ($($name::Item<'w>,)+);
            type Fetch<'w> = ($($name::Fetch<'w>,)+);

            fn collect_access(out: &mut Vec<StorageAccess>) {
                $($name::collect_access(out);)+
            }

            unsafe fn init_fetch<'w>(world: &QueryWorldPtr<'w>) -> Self::Fetch<'w> {
                ($(unsafe { $name::init_fetch(world) },)+)
            }

            fn driver_hint<'w>(fetch: &Self::Fetch<'w>) -> DriverHint<'w> {
                let mut hint = DriverHint::None;
                $(
                    hint = hint.combine($name::driver_hint(&fetch.$idx));
                )+
                hint
            }

            unsafe fn fetch<'w>(fetch: &Self::Fetch<'w>, slot: EntitySlot) -> Option<Self::Item<'w>> {
                Some(($(unsafe { $name::fetch(&fetch.$idx, slot) }?,)+))
            }
        }

        unsafe impl<$($name: ReadOnlyWorldQuery),+> ReadOnlyWorldQuery for ($($name,)+) {}
    };
}

impl_world_query_tuple!((A, 0));
impl_world_query_tuple!((A, 0), (B, 1));
impl_world_query_tuple!((A, 0), (B, 1), (C, 2));
impl_world_query_tuple!((A, 0), (B, 1), (C, 2), (D, 3));
impl_world_query_tuple!((A, 0), (B, 1), (C, 2), (D, 3), (E, 4));
impl_world_query_tuple!((A, 0), (B, 1), (C, 2), (D, 3), (E, 4), (F, 5));
impl_world_query_tuple!((A, 0), (B, 1), (C, 2), (D, 3), (E, 4), (F, 5), (G, 6));
impl_world_query_tuple!(
    (A, 0),
    (B, 1),
    (C, 2),
    (D, 3),
    (E, 4),
    (F, 5),
    (G, 6),
    (H, 7)
);

// -----------------------------------------------------------------------------
// QueryIter
// -----------------------------------------------------------------------------

enum QueryDriver<'w> {
    Empty,
    Dense(&'w [EntitySlot]),
    AllEntities(&'w [ScriptEntity]),
}

/// Iterator returned by [`ScriptWorld::query`] and [`ScriptWorld::query_mut`].
pub struct QueryIter<'w, Q: WorldQuery> {
    driver: QueryDriver<'w>,
    cursor: usize,
    fetch: Q::Fetch<'w>,
}

impl<'w, Q: WorldQuery> QueryIter<'w, Q> {
    pub(crate) unsafe fn new(world: QueryWorldPtr<'w>) -> Self {
        let fetch = unsafe { Q::init_fetch(&world) };
        let driver = match Q::driver_hint(&fetch) {
            DriverHint::Empty => QueryDriver::Empty,
            DriverHint::Slots(slots) => QueryDriver::Dense(slots),
            DriverHint::None => QueryDriver::AllEntities(world.slot_to_entity),
        };
        Self {
            driver,
            cursor: 0,
            fetch,
        }
    }
}

impl<'w, Q: WorldQuery> Iterator for QueryIter<'w, Q> {
    type Item = Q::Item<'w>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self.driver {
            QueryDriver::Empty => None,
            QueryDriver::Dense(slots) => {
                while self.cursor < slots.len() {
                    let slot = slots[self.cursor];
                    self.cursor += 1;
                    if let Some(item) = unsafe { Q::fetch(&self.fetch, slot) } {
                        return Some(item);
                    }
                }
                None
            }
            QueryDriver::AllEntities(slot_to_entity) => {
                while self.cursor < slot_to_entity.len() {
                    let idx = self.cursor;
                    self.cursor += 1;
                    if slot_to_entity[idx].is_valid() {
                        let slot = EntitySlot(idx as u32);
                        if let Some(item) = unsafe { Q::fetch(&self.fetch, slot) } {
                            return Some(item);
                        }
                    }
                }
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HasPropertySchema, PropertySchema};

    #[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
    struct Velocity {
        x: f32,
        y: f32,
    }

    impl HasPropertySchema for Velocity {
        fn property_schema() -> PropertySchema {
            PropertySchema::default()
        }
    }

    impl ScriptComponent for Velocity {}

    #[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
    struct Boost(f32);

    impl HasPropertySchema for Boost {
        fn property_schema() -> PropertySchema {
            PropertySchema::default()
        }
    }

    impl ScriptComponent for Boost {}

    #[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
    struct Frozen;

    impl HasPropertySchema for Frozen {
        fn property_schema() -> PropertySchema {
            PropertySchema::default()
        }
    }

    impl ScriptComponent for Frozen {}

    #[test]
    fn query_mut_transform_marks_dirty_only_on_deref_mut() {
        let mut world = ScriptWorld::new();
        let e1 = ScriptEntity(1);
        let e2 = ScriptEntity(2);
        let e3 = ScriptEntity(3);

        world.sync_entity_header(e1, Some("mover".into()), Some(ScriptTransform::IDENTITY));
        world.sync_entity_header(e2, Some("idle".into()), Some(ScriptTransform::IDENTITY));
        world.sync_entity_header(e3, Some("frozen".into()), Some(ScriptTransform::IDENTITY));

        world.insert(e1, Velocity { x: 4.0, y: 0.0 });
        world.insert(e2, Velocity { x: 0.0, y: 0.0 });
        world.insert(e3, Velocity { x: 9.0, y: 0.0 });
        world.insert(e3, Frozen);

        for (mut tf, vel) in
            world.query_filtered_mut::<(&mut ScriptTransform, &Velocity), Without<Frozen>>()
        {
            // Reading `tf.translation` via Deref does not mark dirty.
            let _ = tf.translation;
            if vel.x != 0.0 {
                tf.translation.x += vel.x;
                assert!(tf.is_changed());
            } else {
                assert!(!tf.is_changed());
            }
        }

        let dirty = world.drain_dirty_transforms();
        assert_eq!(dirty.len(), 1);
        assert_eq!(dirty[0].0, e1);
        assert_eq!(dirty[0].1.translation.x, 4.0);
        assert!(world.drain_dirty_transforms().is_empty());
    }

    #[test]
    fn query_supports_option_names_with_and_entity_only() {
        let mut world = ScriptWorld::new();
        let e1 = ScriptEntity(10);
        let e2 = ScriptEntity(20);

        world.sync_entity_header(e1, Some("alpha".into()), Some(ScriptTransform::IDENTITY));
        world.sync_entity_header(e2, Some("beta".into()), Some(ScriptTransform::IDENTITY));
        world.insert(e1, Velocity { x: 2.0, y: 0.0 });
        world.insert(e1, Boost(3.0));
        world.insert(e2, Velocity { x: 5.0, y: 0.0 });

        let rows: Vec<(ScriptEntity, &str, f32, Option<f32>)> = world
            .query::<(ScriptEntity, &str, &Velocity, Option<&Boost>)>()
            .map(|(e, name, vel, boost)| (e, name, vel.x, boost.map(|b| b.0)))
            .collect();
        assert_eq!(rows.len(), 2);
        assert!(rows.contains(&(e1, "alpha", 2.0, Some(3.0))));
        assert!(rows.contains(&(e2, "beta", 5.0, None)));

        let boosted: Vec<ScriptEntity> = world
            .query_filtered::<ScriptEntity, With<Boost>>()
            .collect();
        assert_eq!(boosted, vec![e1]);

        let all_entities: Vec<ScriptEntity> = world.query::<ScriptEntity>().collect();
        assert_eq!(all_entities.len(), 2);
        assert!(all_entities.contains(&e1));
        assert!(all_entities.contains(&e2));
    }

    #[test]
    fn query_mut_collect_yields_disjoint_mutable_references() {
        let mut world = ScriptWorld::new();
        for i in 1..=5 {
            let e = ScriptEntity(i);
            world.sync_entity_header(e, None, Some(ScriptTransform::from_xyz(i as f32, 0.0, 0.0)));
            world.insert(e, Velocity { x: i as f32, y: 0.0 });
        }

        let mut collected: Vec<_> = world
            .query_mut::<(&mut ScriptTransform, &mut Velocity)>()
            .collect();
        for (tf, vel) in &mut collected {
            tf.translation.x += vel.x;
            vel.y = 1.0;
        }
        drop(collected);

        assert_eq!(world.drain_dirty_transforms().len(), 5);
        for i in 1..=5 {
            let e = ScriptEntity(i);
            assert_eq!(world.transform(e).unwrap().translation.x, (i * 2) as f32);
            assert_eq!(world.get::<Velocity>(e).unwrap().y, 1.0);
        }
    }

    #[test]
    #[should_panic(expected = "ScriptWorld::query_mut conflict")]
    fn query_mut_panics_on_conflicting_component_access() {
        let mut world = ScriptWorld::new();
        world.insert(ScriptEntity(1), Velocity::default());
        let _ = world.query_mut::<(&mut Velocity, &Velocity)>();
    }

    #[test]
    #[should_panic(expected = "ScriptWorld::query_mut conflict")]
    fn query_mut_panics_on_conflicting_transform_access() {
        let mut world = ScriptWorld::new();
        let _ = world.query_mut::<(&mut ScriptTransform, &mut ScriptTransform)>();
    }

    #[test]
    #[should_panic(expected = "ScriptWorld::query_mut conflict")]
    fn query_mut_panics_on_mut_component_with_same_filter() {
        let mut world = ScriptWorld::new();
        world.insert(ScriptEntity(1), Velocity::default());
        let _ = world.query_filtered_mut::<&mut Velocity, Without<Velocity>>();
    }
}
