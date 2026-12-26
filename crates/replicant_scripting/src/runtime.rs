//! Backend-agnostic [`ScriptRuntime`] trait and in-process [`StaticRuntime`] backend.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use replicant_script_sdk::{
    ScriptApp, ScriptCollisionHost, ScriptEntity, ScriptEntitySnapshot, ScriptError,
    ScriptFrameInput, ScriptFrameOutput, ScriptModuleInstance, ScriptModuleManifest,
};

/// Backend-agnostic interface implemented by [`StaticRuntime`] (Phase 1) and
/// `WasmRuntime` (`wasmtime`, Phase 2).
pub trait ScriptRuntime: Send + Sync + 'static {
    /// Logical module name (e.g. `"game"` or `"scripts/game.wasm"`).
    fn name(&self) -> &str;

    /// Exported manifest describing registered script components and behaviors.
    fn manifest(&self) -> &ScriptModuleManifest;

    /// Applies host Sync-In (time, input, events, mirrored transforms, entity hydration/despawn).
    fn sync_in(&mut self, frame: &ScriptFrameInput) -> Result<(), ScriptError>;

    /// Executes one fixed-timestep tick (`PreBehavior` -> `on_fixed_update` -> `PostBehavior`).
    fn step_fixed(&mut self, dt: f32) -> Result<(), ScriptError>;

    /// Executes one variable-timestep tick (`PreBehavior` -> `on_update` -> `PostBehavior`).
    fn step_update(&mut self, dt: f32) -> Result<(), ScriptError>;

    /// Drains dirty transforms and deferred commands produced during the last step.
    fn sync_out(&mut self) -> ScriptFrameOutput;

    /// Captures live guest state for hot-reload migration.
    fn snapshot_state(
        &mut self,
    ) -> Result<BTreeMap<ScriptEntity, ScriptEntitySnapshot>, ScriptError>;

    /// Restores serialized state into this runtime instance.
    fn restore_state(
        &mut self,
        snapshot: &BTreeMap<ScriptEntity, ScriptEntitySnapshot>,
    ) -> Result<(), ScriptError>;

    /// Installs (or clears) the host-backed collision/kinematic query backend for this runtime.
    fn set_collision_host(&mut self, _host: Option<Arc<dyn ScriptCollisionHost>>) {}
}

/// Zero-FFI in-process runtime for Static Native script modules (shipping builds and tests).
///
/// Wraps guest callbacks in [`std::panic::catch_unwind`] so script panics convert cleanly
/// into [`ScriptError::Panic`] rather than aborting the host loop.
pub struct StaticRuntime {
    name: String,
    instance: ScriptModuleInstance,
}

impl StaticRuntime {
    /// Builds a [`StaticRuntime`] by invoking a module's `register(&mut ScriptApp)` function.
    #[must_use]
    pub fn new(name: impl Into<String>, register: impl FnOnce(&mut ScriptApp)) -> Self {
        let mut app = ScriptApp::new();
        register(&mut app);
        Self {
            name: name.into(),
            instance: app.build(),
        }
    }

    /// Direct read-only access to the underlying [`ScriptModuleInstance`] (useful for tests).
    #[inline]
    #[must_use]
    pub fn instance(&self) -> &ScriptModuleInstance {
        &self.instance
    }
}

fn format_panic(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_owned()
    }
}

impl ScriptRuntime for StaticRuntime {
    fn name(&self) -> &str {
        &self.name
    }

    fn manifest(&self) -> &ScriptModuleManifest {
        self.instance.manifest()
    }

    fn sync_in(&mut self, frame: &ScriptFrameInput) -> Result<(), ScriptError> {
        match catch_unwind(AssertUnwindSafe(|| self.instance.sync_in(frame))) {
            Ok(res) => res,
            Err(payload) => Err(ScriptError::Panic(format_panic(payload))),
        }
    }

    fn step_fixed(&mut self, dt: f32) -> Result<(), ScriptError> {
        match catch_unwind(AssertUnwindSafe(|| self.instance.step_fixed(dt))) {
            Ok(()) => Ok(()),
            Err(payload) => Err(ScriptError::Panic(format_panic(payload))),
        }
    }

    fn step_update(&mut self, dt: f32) -> Result<(), ScriptError> {
        match catch_unwind(AssertUnwindSafe(|| self.instance.step_update(dt))) {
            Ok(()) => Ok(()),
            Err(payload) => Err(ScriptError::Panic(format_panic(payload))),
        }
    }

    fn sync_out(&mut self) -> ScriptFrameOutput {
        self.instance.sync_out()
    }

    fn snapshot_state(
        &mut self,
    ) -> Result<BTreeMap<ScriptEntity, ScriptEntitySnapshot>, ScriptError> {
        Ok(self.instance.snapshot_state())
    }

    fn restore_state(
        &mut self,
        snapshot: &BTreeMap<ScriptEntity, ScriptEntitySnapshot>,
    ) -> Result<(), ScriptError> {
        self.instance.restore_state(snapshot)
    }

    fn set_collision_host(&mut self, host: Option<Arc<dyn ScriptCollisionHost>>) {
        self.instance.set_collision_host(host);
    }
}
