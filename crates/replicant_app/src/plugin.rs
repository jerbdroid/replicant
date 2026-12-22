//! Composable [`Plugin`] and [`PluginGroup`] abstractions for [`App`](crate::App).

use std::any::{Any, TypeId};

use cerberus::ecs::World;

use crate::app::App;
use crate::error::AppError;

/// A self-contained module of engine or game functionality that registers
/// resources, events, systems, and lifecycle hooks on an [`App`].
pub trait Plugin: Any + Send + Sync + 'static {
    /// Registers resources, events, systems, and set orderings on `app`.
    fn build(&self, app: &mut App);

    /// Runs after all plugins' [`build`](Self::build) methods have completed.
    ///
    /// Use this when initialization depends on resources inserted by earlier
    /// plugins (for example, creating GPU pipelines after `GraphicsEngine` and
    /// `ViewportSurface` are initialized).
    fn finish(&self, _app: &mut App) -> Result<(), AppError> {
        Ok(())
    }

    /// Runs during [`BuiltApp::shutdown`](crate::BuiltApp::shutdown) in
    /// **reverse plugin registration order**, after the [`Shutdown`](crate::ScheduleLabel::Shutdown)
    /// schedule completes.
    fn cleanup(&self, _world: &mut World) -> Result<(), AppError> {
        Ok(())
    }

    /// Human-readable plugin name for diagnostics.
    fn name(&self) -> &str {
        std::any::type_name::<Self>()
    }

    /// When `true` (the default), registering two instances of this plugin type
    /// on the same [`App`] produces [`AppError::DuplicatePlugin`].
    fn is_unique(&self) -> bool {
        true
    }
}

/// A named bundle of [`Plugin`]s (such as `DefaultPlugins` or `MinimalPlugins`)
/// that can be customized via [`PluginGroupBuilder::set`] and
/// [`PluginGroupBuilder::disable`].
pub trait PluginGroup: Sized {
    /// Builds the ordered list of plugins in this group.
    fn build(self) -> PluginGroupBuilder;

    /// Replaces the plugin of type `P` in this group (or appends it if absent).
    #[must_use]
    fn set<P: Plugin>(self, plugin: P) -> PluginGroupBuilder {
        self.build().set(plugin)
    }

    /// Disables the plugin of type `P` in this group.
    #[must_use]
    fn disable<P: Plugin>(self) -> PluginGroupBuilder {
        self.build().disable::<P>()
    }

    /// Appends an additional plugin `P` to this group.
    #[must_use]
    fn add<P: Plugin>(self, plugin: P) -> PluginGroupBuilder {
        self.build().add(plugin)
    }
}

struct PluginEntry {
    type_id: TypeId,
    plugin: Box<dyn Plugin>,
    enabled: bool,
}

/// Ordered, customizable collection of plugins produced by a [`PluginGroup`].
#[derive(Default)]
pub struct PluginGroupBuilder {
    entries: Vec<PluginEntry>,
}

impl PluginGroupBuilder {
    /// Creates an empty `PluginGroupBuilder`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends `plugin` to the group.
    #[allow(clippy::should_implement_trait)]
    #[must_use]
    pub fn add<P: Plugin>(mut self, plugin: P) -> Self {
        self.entries.push(PluginEntry {
            type_id: TypeId::of::<P>(),
            plugin: Box::new(plugin),
            enabled: true,
        });
        self
    }

    /// Appends all enabled plugins from another [`PluginGroup`].
    #[must_use]
    pub fn add_group<G: PluginGroup>(mut self, group: G) -> Self {
        let other = group.build();
        self.entries.extend(other.entries);
        self
    }

    /// Replaces an existing plugin of type `P` in-place (preserving registration
    /// order and re-enabling it), or appends `plugin` if `P` is not yet present.
    #[must_use]
    pub fn set<P: Plugin>(mut self, plugin: P) -> Self {
        let tid = TypeId::of::<P>();
        if let Some(entry) = self.entries.iter_mut().find(|e| e.type_id == tid) {
            entry.plugin = Box::new(plugin);
            entry.enabled = true;
        } else {
            self.entries.push(PluginEntry {
                type_id: tid,
                plugin: Box::new(plugin),
                enabled: true,
            });
        }
        self
    }

    /// Disables all entries of plugin type `P` in this group.
    #[must_use]
    pub fn disable<P: Plugin>(mut self) -> Self {
        let tid = TypeId::of::<P>();
        for entry in &mut self.entries {
            if entry.type_id == tid {
                entry.enabled = false;
            }
        }
        self
    }

    /// Consumes this builder and registers all enabled plugins onto `app`.
    pub(crate) fn finish_into(self, app: &mut App) {
        for entry in self.entries {
            if entry.enabled {
                app.add_boxed_plugin(entry.type_id, entry.plugin);
            }
        }
    }
}

/// Trait implemented for single [`Plugin`]s, [`PluginGroup`]s,
/// [`PluginGroupBuilder`], and tuples of plugins so [`App::add_plugins`] accepts
/// all of them uniformly.
pub trait Plugins<Marker> {
    /// Registers all contained plugins onto `app`.
    fn add_to_app(self, app: &mut App);
}

/// Marker for single [`Plugin`] impls of [`Plugins`].
pub struct PluginMarker;
/// Marker for [`PluginGroup`] impls of [`Plugins`].
pub struct PluginGroupMarker;
/// Marker for [`PluginGroupBuilder`] impl of [`Plugins`].
pub struct PluginGroupBuilderMarker;
/// Marker for tuple impls of [`Plugins`].
pub struct PluginTupleMarker;

impl<P: Plugin> Plugins<PluginMarker> for P {
    fn add_to_app(self, app: &mut App) {
        app.add_boxed_plugin(TypeId::of::<P>(), Box::new(self));
    }
}

impl<G: PluginGroup> Plugins<PluginGroupMarker> for G {
    fn add_to_app(self, app: &mut App) {
        self.build().finish_into(app);
    }
}

impl Plugins<PluginGroupBuilderMarker> for PluginGroupBuilder {
    fn add_to_app(self, app: &mut App) {
        self.finish_into(app);
    }
}

macro_rules! impl_plugins_tuple {
    ($(($P:ident, $M:ident, $idx:tt)),+) => {
        impl<$($P, $M),+> Plugins<(PluginTupleMarker, ($($M,)+))> for ($($P,)+)
        where
            $($P: Plugins<$M>,)+
        {
            fn add_to_app(self, app: &mut App) {
                $(
                    self.$idx.add_to_app(app);
                )+
            }
        }
    };
}

impl_plugins_tuple!((P0, M0, 0));
impl_plugins_tuple!((P0, M0, 0), (P1, M1, 1));
impl_plugins_tuple!((P0, M0, 0), (P1, M1, 1), (P2, M2, 2));
impl_plugins_tuple!((P0, M0, 0), (P1, M1, 1), (P2, M2, 2), (P3, M3, 3));
impl_plugins_tuple!((P0, M0, 0), (P1, M1, 1), (P2, M2, 2), (P3, M3, 3), (P4, M4, 4));
impl_plugins_tuple!((P0, M0, 0), (P1, M1, 1), (P2, M2, 2), (P3, M3, 3), (P4, M4, 4), (P5, M5, 5));
impl_plugins_tuple!((P0, M0, 0), (P1, M1, 1), (P2, M2, 2), (P3, M3, 3), (P4, M4, 4), (P5, M5, 5), (P6, M6, 6));
impl_plugins_tuple!((P0, M0, 0), (P1, M1, 1), (P2, M2, 2), (P3, M3, 3), (P4, M4, 4), (P5, M5, 5), (P6, M6, 6), (P7, M7, 7));
impl_plugins_tuple!((P0, M0, 0), (P1, M1, 1), (P2, M2, 2), (P3, M3, 3), (P4, M4, 4), (P5, M5, 5), (P6, M6, 6), (P7, M7, 7), (P8, M8, 8));
impl_plugins_tuple!((P0, M0, 0), (P1, M1, 1), (P2, M2, 2), (P3, M3, 3), (P4, M4, 4), (P5, M5, 5), (P6, M6, 6), (P7, M7, 7), (P8, M8, 8), (P9, M9, 9));
impl_plugins_tuple!((P0, M0, 0), (P1, M1, 1), (P2, M2, 2), (P3, M3, 3), (P4, M4, 4), (P5, M5, 5), (P6, M6, 6), (P7, M7, 7), (P8, M8, 8), (P9, M9, 9), (P10, M10, 10));
impl_plugins_tuple!((P0, M0, 0), (P1, M1, 1), (P2, M2, 2), (P3, M3, 3), (P4, M4, 4), (P5, M5, 5), (P6, M6, 6), (P7, M7, 7), (P8, M8, 8), (P9, M9, 9), (P10, M10, 10), (P11, M11, 11));
