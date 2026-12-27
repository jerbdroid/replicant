//! `wasmtime`-backed [`WasmRuntime`] implementing [`crate::ScriptRuntime`] over the
//! `replicant_script_sdk::wasm_abi` linear-memory protocol.

use std::collections::BTreeMap;
use std::sync::Arc;

use replicant_script_sdk::wasm_abi::{pack_ptr_len, unpack_ptr_len};
use replicant_script_sdk::{
    SCRIPT_PROTOCOL_VERSION, ScriptCollisionHost, ScriptCollisionRequest, ScriptCollisionResponse,
    ScriptEntity, ScriptEntitySnapshot, ScriptError, ScriptFrameInput, ScriptFrameOutput,
    ScriptModuleManifest,
};
use wasmtime::{Caller, Engine, Linker, Memory, Module, Store, Trap, TypedFunc};

use crate::runtime::ScriptRuntime;

#[derive(Default)]
struct WasmHostState {
    collision_host: Option<Arc<dyn ScriptCollisionHost>>,
}

/// Sandboxed WebAssembly script runtime powered by `wasmtime` (Cranelift JIT).
///
/// Executes standard Rust crates compiled to `wasm32-unknown-unknown` using
/// `replicant_script_sdk::export_script_module!`. Traps/panics inside the guest
/// are isolated and converted into [`ScriptError::Panic`] without affecting the host.
pub struct WasmRuntime {
    name: String,
    manifest: ScriptModuleManifest,
    store: Store<WasmHostState>,
    memory: Memory,
    fn_alloc: TypedFunc<u32, u32>,
    fn_dealloc: TypedFunc<(u32, u32), ()>,
    fn_sync_in: TypedFunc<(u32, u32), i32>,
    fn_step_fixed: TypedFunc<f32, i32>,
    fn_step_update: TypedFunc<f32, i32>,
    fn_sync_out: TypedFunc<(), u64>,
    fn_snapshot_state: TypedFunc<(), u64>,
    fn_restore_state: TypedFunc<(u32, u32), i32>,
    fn_last_error: TypedFunc<(), u64>,
}

fn map_wasm_error(err: wasmtime::Error) -> ScriptError {
    if let Some(trap) = err.downcast_ref::<Trap>() {
        ScriptError::Panic(format!("wasm trap: {trap}"))
    } else {
        ScriptError::Runtime(err.to_string())
    }
}

/// Compiles a `wasmtime::Module` on a dedicated 8 MiB stack thread to avoid overflowing
/// Windows' default 1 MiB main-thread stack in unoptimized debug builds.
pub(crate) fn compile_module_large_stack(
    engine: &Engine,
    wasm_bytes: &[u8],
) -> Result<Module, ScriptError> {
    let engine = engine.clone();
    let bytes = wasm_bytes.to_vec();
    let handle = std::thread::Builder::new()
        .name("replicant-wasm-compile".into())
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            Module::new(&engine, &bytes)
                .map_err(|e| ScriptError::Runtime(format!("failed to compile wasm module: {e}")))
        })
        .map_err(|e| ScriptError::Runtime(format!("failed to spawn wasm compile thread: {e}")))?;

    handle.join().unwrap_or_else(|_| {
        Err(ScriptError::Panic(
            "wasm compilation thread panicked".into(),
        ))
    })
}

impl WasmRuntime {
    /// Parses WebAssembly Text (`.wat`) into binary `.wasm` bytes (useful for tests).
    pub fn parse_wat(wat: &str) -> Result<Vec<u8>, ScriptError> {
        wat::parse_str(wat)
            .map_err(|e| ScriptError::Runtime(format!("failed to parse wat: {e}")))
    }

    /// Compiles and instantiates a `.wasm` (or `.wat`) module using a fresh `wasmtime::Engine`.
    pub fn from_bytes(
        name: impl Into<String>,
        wasm_bytes: &[u8],
    ) -> Result<Self, ScriptError> {
        let engine = Engine::default();
        Self::from_engine_and_bytes(name, &engine, wasm_bytes)
    }

    /// Compiles and instantiates a `.wasm` (or `.wat`) module using a shared `wasmtime::Engine`.
    ///
    /// Runs Cranelift compilation on a dedicated thread with an 8 MiB stack so large debug
    /// `.wasm` binaries never overflow Windows' 1 MiB main-thread stack.
    pub fn from_engine_and_bytes(
        name: impl Into<String>,
        engine: &Engine,
        wasm_bytes: &[u8],
    ) -> Result<Self, ScriptError> {
        let module = compile_module_large_stack(engine, wasm_bytes)?;
        Self::from_module(name, engine, &module)
    }

    /// Instantiates a pre-compiled `wasmtime::Module`.
    pub fn from_module(
        name: impl Into<String>,
        engine: &Engine,
        module: &Module,
    ) -> Result<Self, ScriptError> {
        let mut store = Store::new(engine, WasmHostState::default());
        let mut linker: Linker<WasmHostState> = Linker::new(engine);
        linker
            .func_wrap(
                "env",
                "replicant_collision_call",
                |mut caller: Caller<'_, WasmHostState>, req_ptr: u32, req_len: u32| -> u64 {
                    let Some(host) = caller.data().collision_host.clone() else {
                        log::warn!("[wasm] replicant_collision_call: collision_host is None");
                        return 0;
                    };
                    let Some(wasmtime::Extern::Memory(mem)) = caller.get_export("memory") else {
                        log::warn!("[wasm] replicant_collision_call: missing exported `memory`");
                        return 0;
                    };
                    let Some(wasmtime::Extern::Func(alloc_fn)) =
                        caller.get_export("replicant_alloc")
                    else {
                        log::warn!(
                            "[wasm] replicant_collision_call: missing exported `replicant_alloc`"
                        );
                        return 0;
                    };
                    let alloc = match alloc_fn.typed::<u32, u32>(&caller) {
                        Ok(f) => f,
                        Err(err) => {
                            log::warn!(
                                "[wasm] replicant_collision_call: `replicant_alloc` signature mismatch: {err}"
                            );
                            return 0;
                        }
                    };

                    let mut req_bytes = vec![0u8; req_len as usize];
                    if let Err(err) = mem.read(&caller, req_ptr as usize, &mut req_bytes) {
                        log::warn!(
                            "[wasm] replicant_collision_call: mem.read({req_ptr}, {req_len}) failed: {err}"
                        );
                        return 0;
                    }
                    let req = match postcard::from_bytes::<ScriptCollisionRequest>(&req_bytes) {
                        Ok(r) => r,
                        Err(err) => {
                            log::warn!(
                                "[wasm] replicant_collision_call: postcard decode request ({req_len} bytes) failed: {err}"
                            );
                            return 0;
                        }
                    };
                    let resp: ScriptCollisionResponse = host.handle_request(req);
                    let resp_bytes = match postcard::to_stdvec(&resp) {
                        Ok(b) => b,
                        Err(err) => {
                            log::warn!(
                                "[wasm] replicant_collision_call: postcard encode response failed: {err}"
                            );
                            return 0;
                        }
                    };
                    if resp_bytes.is_empty() {
                        log::warn!(
                            "[wasm] replicant_collision_call: encoded response is empty"
                        );
                        return 0;
                    }
                    let out_ptr = match alloc.call(&mut caller, resp_bytes.len() as u32) {
                        Ok(p) => p,
                        Err(err) => {
                            log::warn!(
                                "[wasm] replicant_collision_call: `replicant_alloc({})` failed: {err}",
                                resp_bytes.len()
                            );
                            return 0;
                        }
                    };
                    if out_ptr == 0 {
                        log::warn!(
                            "[wasm] replicant_collision_call: `replicant_alloc({})` returned 0",
                            resp_bytes.len()
                        );
                        return 0;
                    }
                    if let Err(err) = mem.write(&mut caller, out_ptr as usize, &resp_bytes) {
                        log::warn!(
                            "[wasm] replicant_collision_call: mem.write({out_ptr}, {}) failed: {err}",
                            resp_bytes.len()
                        );
                        return 0;
                    }
                    pack_ptr_len(out_ptr, resp_bytes.len() as u32)
                },
            )
            .map_err(|e| ScriptError::Runtime(format!("failed to register collision host import: {e}")))?;

        let instance = linker
            .instantiate(&mut store, module)
            .map_err(|e| ScriptError::Runtime(format!("failed to instantiate wasm module: {e}")))?;

        // Negotiate wire protocol version before invoking any postcard-serialized exports.
        // Modules compiled before v2 do not export `replicant_protocol_version` (treated as v1).
        let guest_protocol = match instance.get_typed_func::<(), u32>(&mut store, "replicant_protocol_version") {
            Ok(fn_ver) => fn_ver.call(&mut store, ()).map_err(map_wasm_error)?,
            Err(_) => 1,
        };
        if guest_protocol != SCRIPT_PROTOCOL_VERSION {
            return Err(ScriptError::ProtocolMismatch {
                host: SCRIPT_PROTOCOL_VERSION,
                guest: guest_protocol,
            });
        }

        let memory = instance
            .get_memory(&mut store, "memory")
            .ok_or_else(|| ScriptError::Runtime("wasm module missing exported `memory`".into()))?;

        let fn_alloc = instance
            .get_typed_func::<u32, u32>(&mut store, "replicant_alloc")
            .map_err(|e| ScriptError::Runtime(format!("missing `replicant_alloc`: {e}")))?;
        let fn_dealloc = instance
            .get_typed_func::<(u32, u32), ()>(&mut store, "replicant_dealloc")
            .map_err(|e| ScriptError::Runtime(format!("missing `replicant_dealloc`: {e}")))?;
        let fn_init = instance
            .get_typed_func::<(), i32>(&mut store, "replicant_init")
            .map_err(|e| ScriptError::Runtime(format!("missing `replicant_init`: {e}")))?;
        let fn_manifest = instance
            .get_typed_func::<(), u64>(&mut store, "replicant_manifest")
            .map_err(|e| ScriptError::Runtime(format!("missing `replicant_manifest`: {e}")))?;
        let fn_sync_in = instance
            .get_typed_func::<(u32, u32), i32>(&mut store, "replicant_sync_in")
            .map_err(|e| ScriptError::Runtime(format!("missing `replicant_sync_in`: {e}")))?;
        let fn_step_fixed = instance
            .get_typed_func::<f32, i32>(&mut store, "replicant_step_fixed")
            .map_err(|e| ScriptError::Runtime(format!("missing `replicant_step_fixed`: {e}")))?;
        let fn_step_update = instance
            .get_typed_func::<f32, i32>(&mut store, "replicant_step_update")
            .map_err(|e| ScriptError::Runtime(format!("missing `replicant_step_update`: {e}")))?;
        let fn_sync_out = instance
            .get_typed_func::<(), u64>(&mut store, "replicant_sync_out")
            .map_err(|e| ScriptError::Runtime(format!("missing `replicant_sync_out`: {e}")))?;
        let fn_snapshot_state = instance
            .get_typed_func::<(), u64>(&mut store, "replicant_snapshot_state")
            .map_err(|e| ScriptError::Runtime(format!("missing `replicant_snapshot_state`: {e}")))?;
        let fn_restore_state = instance
            .get_typed_func::<(u32, u32), i32>(&mut store, "replicant_restore_state")
            .map_err(|e| ScriptError::Runtime(format!("missing `replicant_restore_state`: {e}")))?;
        let fn_last_error = instance
            .get_typed_func::<(), u64>(&mut store, "replicant_last_error")
            .map_err(|e| ScriptError::Runtime(format!("missing `replicant_last_error`: {e}")))?;

        let mut rt = Self {
            name: name.into(),
            manifest: ScriptModuleManifest::default(),
            store,
            memory,
            fn_alloc,
            fn_dealloc,
            fn_sync_in,
            fn_step_fixed,
            fn_step_update,
            fn_sync_out,
            fn_snapshot_state,
            fn_restore_state,
            fn_last_error,
        };

        let init_rc = fn_init.call(&mut rt.store, ()).map_err(map_wasm_error)?;
        if init_rc != 0 {
            let msg = rt.fetch_last_error();
            return Err(ScriptError::Runtime(format!(
                "replicant_init failed (code {init_rc}): {msg}"
            )));
        }

        let packed_manifest = fn_manifest.call(&mut rt.store, ()).map_err(map_wasm_error)?;
        let manifest_bytes = rt.read_and_free_guest_bytes(packed_manifest)?;
        rt.manifest = postcard::from_bytes(&manifest_bytes).map_err(|e| {
            ScriptError::Serialization(format!("failed to decode ScriptModuleManifest: {e}"))
        })?;

        Ok(rt)
    }

    fn write_guest_bytes(&mut self, bytes: &[u8]) -> Result<(u32, u32), ScriptError> {
        let len = u32::try_from(bytes.len())
            .map_err(|_| ScriptError::Runtime("payload exceeds u32 length".into()))?;
        if len == 0 {
            return Ok((0, 0));
        }
        let ptr = self
            .fn_alloc
            .call(&mut self.store, len)
            .map_err(map_wasm_error)?;
        self.memory
            .write(&mut self.store, ptr as usize, bytes)
            .map_err(|e| ScriptError::Runtime(format!("wasm memory write failed: {e}")))?;
        Ok((ptr, len))
    }

    fn free_guest_bytes(&mut self, ptr: u32, len: u32) {
        if ptr != 0 && len != 0 {
            let _ = self.fn_dealloc.call(&mut self.store, (ptr, len));
        }
    }

    fn read_and_free_guest_bytes(&mut self, packed: u64) -> Result<Vec<u8>, ScriptError> {
        let (ptr, len) = unpack_ptr_len(packed);
        if ptr == 0 || len == 0 {
            return Ok(Vec::new());
        }
        let mut buf = vec![0u8; len as usize];
        let read_res = self
            .memory
            .read(&self.store, ptr as usize, &mut buf)
            .map_err(|e| ScriptError::Runtime(format!("wasm memory read failed: {e}")));
        self.free_guest_bytes(ptr, len);
        read_res?;
        Ok(buf)
    }

    fn fetch_last_error(&mut self) -> String {
        let Ok(packed) = self.fn_last_error.call(&mut self.store, ()) else {
            return "unknown guest error".into();
        };
        let Ok(bytes) = self.read_and_free_guest_bytes(packed) else {
            return "unknown guest error".into();
        };
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

impl ScriptRuntime for WasmRuntime {
    fn name(&self) -> &str {
        &self.name
    }

    fn manifest(&self) -> &ScriptModuleManifest {
        &self.manifest
    }

    fn sync_in(&mut self, frame: &ScriptFrameInput) -> Result<(), ScriptError> {
        let bytes = postcard::to_stdvec(frame)
            .map_err(|e| ScriptError::Serialization(format!("encode ScriptFrameInput: {e}")))?;
        let (ptr, len) = self.write_guest_bytes(&bytes)?;
        let rc = self
            .fn_sync_in
            .call(&mut self.store, (ptr, len))
            .map_err(map_wasm_error);
        self.free_guest_bytes(ptr, len);
        let code = rc?;
        if code != 0 {
            return Err(ScriptError::Runtime(self.fetch_last_error()));
        }
        Ok(())
    }

    fn step_fixed(&mut self, dt: f32) -> Result<(), ScriptError> {
        let code = self
            .fn_step_fixed
            .call(&mut self.store, dt)
            .map_err(map_wasm_error)?;
        if code != 0 {
            return Err(ScriptError::Runtime(self.fetch_last_error()));
        }
        Ok(())
    }

    fn step_update(&mut self, dt: f32) -> Result<(), ScriptError> {
        let code = self
            .fn_step_update
            .call(&mut self.store, dt)
            .map_err(map_wasm_error)?;
        if code != 0 {
            return Err(ScriptError::Runtime(self.fetch_last_error()));
        }
        Ok(())
    }

    fn sync_out(&mut self) -> ScriptFrameOutput {
        let Ok(packed) = self.fn_sync_out.call(&mut self.store, ()) else {
            return ScriptFrameOutput::default();
        };
        let Ok(bytes) = self.read_and_free_guest_bytes(packed) else {
            return ScriptFrameOutput::default();
        };
        if bytes.is_empty() {
            return ScriptFrameOutput::default();
        }
        postcard::from_bytes(&bytes).unwrap_or_default()
    }

    fn snapshot_state(
        &mut self,
    ) -> Result<BTreeMap<ScriptEntity, ScriptEntitySnapshot>, ScriptError> {
        let packed = self
            .fn_snapshot_state
            .call(&mut self.store, ())
            .map_err(map_wasm_error)?;
        let bytes = self.read_and_free_guest_bytes(packed)?;
        if bytes.is_empty() {
            return Ok(BTreeMap::new());
        }
        postcard::from_bytes(&bytes)
            .map_err(|e| ScriptError::Serialization(format!("decode snapshot: {e}")))
    }

    fn restore_state(
        &mut self,
        snapshot: &BTreeMap<ScriptEntity, ScriptEntitySnapshot>,
    ) -> Result<(), ScriptError> {
        let bytes = postcard::to_stdvec(snapshot)
            .map_err(|e| ScriptError::Serialization(format!("encode snapshot: {e}")))?;
        let (ptr, len) = self.write_guest_bytes(&bytes)?;
        let rc = self
            .fn_restore_state
            .call(&mut self.store, (ptr, len))
            .map_err(map_wasm_error);
        self.free_guest_bytes(ptr, len);
        let code = rc?;
        if code != 0 {
            return Err(ScriptError::Runtime(self.fetch_last_error()));
        }
        Ok(())
    }

    fn set_collision_host(&mut self, host: Option<Arc<dyn ScriptCollisionHost>>) {
        self.store.data_mut().collision_host = host;
    }
}
