//! Managed [`ActionMapAsset`] (`*.rinput.ron`), [`ActionMapAssetLoader`], [`ActiveActionMap`]
//! resource, and hot-reload sync system.

use std::collections::HashSet;

use cerberus::ecs::World;
use replicant_assets::{
    Asset, AssetError, AssetEvent, AssetId, AssetLoader, AssetPath, AssetServer, GpuUploadContext,
    Handle, LoadContext, LoadedDependencies,
};
use replicant_platform::{ActionMap, ActionMapDocument, InputBinding};

/// Managed CPU-only input map asset loaded asynchronously via [`AssetServer`] from `*.rinput.ron`.
#[derive(Debug, Clone)]
pub struct ActionMapAsset {
    pub path: AssetPath,
    pub document: ActionMapDocument,
}

impl Asset for ActionMapAsset {
    type Decoded = Self;

    fn upload_gpu(
        decoded: Self::Decoded,
        _existing: Option<&mut Self>,
        _ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError> {
        Ok(decoded)
    }
}

/// [`AssetLoader`] for `.rinput.ron` (and `.rinput`) action map assets on [`AssetServer`].
#[derive(Debug, Default, Clone, Copy)]
pub struct ActionMapAssetLoader;

impl ActionMapAssetLoader {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl AssetLoader for ActionMapAssetLoader {
    type Asset = ActionMapAsset;

    fn extensions(&self) -> &[&str] {
        &["rinput", "ron"]
    }

    fn decode(
        &self,
        bytes: &[u8],
        _deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<ActionMapAsset, AssetError> {
        let text = std::str::from_utf8(bytes).map_err(|e| AssetError::Decode(e.to_string()))?;
        let document =
            ActionMapDocument::from_ron(text).map_err(AssetError::Decode)?;
        Ok(ActionMapAsset {
            path: ctx.path().clone(),
            document,
        })
    }
}

/// ECS resource tracking the currently active [`ActionMapAsset`] handle alongside
/// engine-managed default bindings (such as `"quit"` and `"console_toggle"`).
///
/// Engine defaults remain active unless explicitly overridden by a matching key in the
/// loaded `.rinput.ron` asset.
#[derive(Debug, Clone, Default)]
pub struct ActiveActionMap {
    handle: Option<Handle<ActionMapAsset>>,
    engine_defaults: ActionMap,
    applied_once: bool,
}

impl ActiveActionMap {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub fn handle(&self) -> Option<&Handle<ActionMapAsset>> {
        self.handle.as_ref()
    }

    /// Sets the active [`ActionMapAsset`] handle and marks it pending application.
    pub fn set_handle(&mut self, handle: Handle<ActionMapAsset>) {
        self.handle = Some(handle);
        self.applied_once = false;
    }

    /// Clears the active [`ActionMapAsset`] handle.
    pub fn clear_handle(&mut self) {
        self.handle = None;
        self.applied_once = false;
    }

    /// Registers an engine-managed default action binding (e.g. `"quit"` -> `Escape`).
    pub fn bind_engine_default_action(
        &mut self,
        action: impl Into<String>,
        binding: InputBinding,
    ) -> &mut Self {
        self.engine_defaults.bind_action(action, binding);
        self
    }

    #[inline]
    #[must_use]
    pub fn engine_defaults(&self) -> &ActionMap {
        &self.engine_defaults
    }

    /// Composes `self.engine_defaults` with `asset_map` overrides.
    #[must_use]
    pub fn compose(&self, asset_map: &ActionMap) -> ActionMap {
        self.engine_defaults.with_overrides(asset_map)
    }
}

/// Loads an [`ActionMapAsset`] through [`AssetServer`] and sets it as the world's
/// [`ActiveActionMap`].
pub fn load_action_map_asset(
    world: &mut World,
    path: impl Into<AssetPath>,
) -> Option<Handle<ActionMapAsset>> {
    let handle = {
        let server = world.resource_mut::<AssetServer>()?;
        server.load::<ActionMapAsset>(path.into())
    };
    if let Some(active) = world.resource_mut::<ActiveActionMap>() {
        active.set_handle(handle.clone());
    } else {
        let mut active = ActiveActionMap::new();
        active.set_handle(handle.clone());
        world.insert_resource(active);
    }
    Some(handle)
}

/// Exclusive system that applies the active [`ActionMapAsset`] into the world's [`ActionMap`]
/// resource on initial load and on [`AssetEvent::Modified`] hot-reloads, preserving
/// [`ActiveActionMap::engine_defaults`] unless explicitly overridden.
pub fn sync_action_map_asset_system(world: &mut World) {
    let Some(mut server) = world.remove_resource::<AssetServer>() else {
        return;
    };

    let modified_ids: HashSet<AssetId<ActionMapAsset>> = server
        .drain_events::<ActionMapAsset>()
        .into_iter()
        .filter_map(|ev| match ev {
            AssetEvent::Modified { id, .. } => Some(id),
            _ => None,
        })
        .collect();

    let Some(mut active) = world.remove_resource::<ActiveActionMap>() else {
        world.insert_resource(server);
        return;
    };

    if let Some(handle) = active.handle.as_ref() {
        let id = handle.id();
        let needs_apply = !active.applied_once || modified_ids.contains(&id);
        if needs_apply && let Some(asset) = server.get(id) {
            let combined = active.compose(&asset.document.to_action_map());
            if let Some(actions) = world.resource_mut::<ActionMap>() {
                *actions = combined;
            } else {
                world.insert_resource(combined);
            }
            active.applied_once = true;
        }
    }

    world.insert_resource(active);
    world.insert_resource(server);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use replicant_app::{App, PluginGroup};
    use replicant_io::{FileSystem, MemoryBackend, StorageDomain};
    use replicant_platform::{
        ActionMap, ActionMapDocument, Axis1DSource, InputBinding, InputEvent, InputState, KeyCode,
        WindowId,
    };

    use super::*;
    use crate::plugins::{AssetPlugin, MinimalPlugins, TaskPoolPlugin};

    #[test]
    fn loads_action_map_asset_and_preserves_engine_defaults_unless_overridden() {
        let mut doc = ActionMapDocument::starter_2d_default();
        doc.axes_1d.insert(
            "lean".to_string(),
            vec![Axis1DSource::KeyPair {
                positive: KeyCode::KeyE,
                negative: KeyCode::KeyQ,
            }],
        );
        let ron = doc.to_ron_pretty().unwrap();

        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("input/default.rinput.ron", ron.into_bytes())
                .unwrap(),
        );

        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(1)))
                .set(AssetPlugin::inline()),
        );
        app.world()
            .resource::<FileSystem>()
            .unwrap()
            .mount(StorageDomain::Assets, 0, mem);

        // Register engine-managed default "quit" -> Escape.
        app.init_resource::<ActionMap>();
        app.world_mut()
            .resource_mut::<ActiveActionMap>()
            .unwrap()
            .bind_engine_default_action("quit", InputBinding::Key(KeyCode::Escape));

        load_action_map_asset(app.world_mut(), AssetPath::parse("input/default.rinput.ron").unwrap())
            .expect("load_action_map_asset should queue handle");

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();
        for _ in 0..3 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
        }

        let actions = built.world().resource::<ActionMap>().unwrap();
        let mut input = InputState::new();
        let win = WindowId::new(0, 1);
        input.begin_frame();
        input.apply_event(&InputEvent::Key {
            window: win,
            physical_key: KeyCode::Escape,
            pressed: true,
            repeat: false,
        });
        input.apply_event(&InputEvent::Key {
            window: win,
            physical_key: KeyCode::Space,
            pressed: true,
            repeat: false,
        });
        input.apply_event(&InputEvent::Key {
            window: win,
            physical_key: KeyCode::KeyE,
            pressed: true,
            repeat: false,
        });

        // Engine default preserved, game actions + 1D axis loaded.
        assert!(actions.is_action_down("quit", &input));
        assert!(actions.is_action_down("jump", &input));
        assert_eq!(actions.axis_1d("lean", &input), 1.0);

        built.shutdown().unwrap();
    }
}
