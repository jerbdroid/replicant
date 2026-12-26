//! Guest-side WASM linear-memory ABI helpers used by [`crate::export_script_module!`].
//!
//! Uses `postcard` over `(ptr: u32, len: u32)` buffers with packed `u64` return values
//! `((ptr as u64) << 32) | (len as u64)` so guest modules require zero WASI/host imports
//! and compile cleanly for `wasm32-unknown-unknown`.

use std::collections::BTreeMap;
use std::sync::Mutex;

use serde::Serialize;

use crate::app::{ScriptApp, ScriptModuleInstance};
use crate::types::{
    SCRIPT_PROTOCOL_VERSION, ScriptEntity, ScriptEntitySnapshot, ScriptFrameInput,
};

static INSTANCE: Mutex<Option<ScriptModuleInstance>> = Mutex::new(None);
static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

/// Packs a `(ptr, len)` pair into a single `u64` for WASM return values.
#[inline]
#[must_use]
pub const fn pack_ptr_len(ptr: u32, len: u32) -> u64 {
    ((ptr as u64) << 32) | (len as u64)
}

/// Unpacks a `u64` returned by a WASM ABI export into `(ptr, len)`.
#[inline]
#[must_use]
pub const fn unpack_ptr_len(packed: u64) -> (u32, u32) {
    ((packed >> 32) as u32, (packed & 0xFFFF_FFFF) as u32)
}

fn set_last_error(msg: impl Into<String>) {
    if let Ok(mut guard) = LAST_ERROR.lock() {
        *guard = msg.into();
    }
}

/// Allocates a buffer of `len` bytes in guest linear memory and returns its raw pointer.
///
/// The caller (host) must later release it with [`guest_dealloc`].
#[must_use]
pub fn guest_alloc(len: u32) -> u32 {
    if len == 0 {
        return 0;
    }
    let mut buf = Vec::<u8>::with_capacity(len as usize);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr as usize as u32
}

/// Releases a buffer previously allocated with [`guest_alloc`] or returned by a guest export.
///
/// # Safety
/// `ptr` and `len` must match an active allocation created by [`guest_alloc`] or
/// [`into_guest_buffer`].
pub unsafe fn guest_dealloc(ptr: u32, len: u32) {
    if ptr == 0 || len == 0 {
        return;
    }
    let _ = unsafe { Vec::from_raw_parts(ptr as usize as *mut u8, len as usize, len as usize) };
}

fn into_guest_buffer(mut bytes: Vec<u8>) -> u64 {
    if bytes.is_empty() {
        return 0;
    }
    bytes.shrink_to_fit();
    let ptr = bytes.as_mut_ptr() as usize as u32;
    let len = bytes.len() as u32;
    std::mem::forget(bytes);
    pack_ptr_len(ptr, len)
}

fn encode_postcard<T: Serialize>(value: &T) -> u64 {
    match postcard::to_stdvec(value) {
        Ok(bytes) => into_guest_buffer(bytes),
        Err(err) => {
            set_last_error(format!("postcard encode error: {err}"));
            0
        }
    }
}

/// # Safety
/// `ptr..ptr+len` must point to a valid initialized byte slice in guest linear memory.
unsafe fn read_guest_slice<'a>(ptr: u32, len: u32) -> &'a [u8] {
    if ptr == 0 || len == 0 {
        return &[];
    }
    unsafe { std::slice::from_raw_parts(ptr as usize as *const u8, len as usize) }
}

/// Returns the wire protocol version compiled into this guest script module.
#[inline]
#[must_use]
pub const fn guest_protocol_version() -> u32 {
    SCRIPT_PROTOCOL_VERSION
}

/// Initializes the guest module singleton using `register`. Returns `0` on success.
pub fn guest_init(register: fn(&mut ScriptApp)) -> i32 {
    let mut app = ScriptApp::new();
    register(&mut app);
    let instance = app.build();
    match INSTANCE.lock() {
        Ok(mut guard) => {
            *guard = Some(instance);
            0
        }
        Err(_) => {
            set_last_error("script module instance mutex poisoned");
            -1
        }
    }
}

/// Serializes the guest module's [`crate::ScriptModuleManifest`] into a newly allocated buffer.
#[must_use]
pub fn guest_manifest() -> u64 {
    let Ok(guard) = INSTANCE.lock() else {
        set_last_error("script module instance mutex poisoned");
        return 0;
    };
    let Some(ref inst) = *guard else {
        set_last_error("script module not initialized");
        return 0;
    };
    encode_postcard(inst.manifest())
}

/// Decodes a `postcard`-encoded [`ScriptFrameInput`] and applies `sync_in`. Returns `0` on success.
///
/// # Safety
/// `ptr..ptr+len` must be a valid byte buffer in guest linear memory.
pub unsafe fn guest_sync_in(ptr: u32, len: u32) -> i32 {
    let bytes = unsafe { read_guest_slice(ptr, len) };
    let frame: ScriptFrameInput = match postcard::from_bytes(bytes) {
        Ok(f) => f,
        Err(err) => {
            set_last_error(format!("postcard decode ScriptFrameInput error: {err}"));
            return -1;
        }
    };
    let Ok(mut guard) = INSTANCE.lock() else {
        set_last_error("script module instance mutex poisoned");
        return -1;
    };
    let Some(ref mut inst) = *guard else {
        set_last_error("script module not initialized");
        return -1;
    };
    match inst.sync_in(&frame) {
        Ok(()) => 0,
        Err(err) => {
            set_last_error(err.to_string());
            -1
        }
    }
}

/// Steps fixed-timestep systems and behaviors. Returns `0` on success.
pub fn guest_step_fixed(dt: f32) -> i32 {
    let Ok(mut guard) = INSTANCE.lock() else {
        set_last_error("script module instance mutex poisoned");
        return -1;
    };
    let Some(ref mut inst) = *guard else {
        set_last_error("script module not initialized");
        return -1;
    };
    inst.step_fixed(dt);
    0
}

/// Steps variable-timestep systems and behaviors. Returns `0` on success.
pub fn guest_step_update(dt: f32) -> i32 {
    let Ok(mut guard) = INSTANCE.lock() else {
        set_last_error("script module instance mutex poisoned");
        return -1;
    };
    let Some(ref mut inst) = *guard else {
        set_last_error("script module not initialized");
        return -1;
    };
    inst.step_update(dt);
    0
}

/// Drains dirty transforms and commands and encodes [`crate::ScriptFrameOutput`].
#[must_use]
pub fn guest_sync_out() -> u64 {
    let Ok(mut guard) = INSTANCE.lock() else {
        set_last_error("script module instance mutex poisoned");
        return 0;
    };
    let Some(ref mut inst) = *guard else {
        set_last_error("script module not initialized");
        return 0;
    };
    let out = inst.sync_out();
    encode_postcard(&out)
}

/// Captures live guest state for hot-reload migration and encodes it via `postcard`.
#[must_use]
pub fn guest_snapshot_state() -> u64 {
    let Ok(guard) = INSTANCE.lock() else {
        set_last_error("script module instance mutex poisoned");
        return 0;
    };
    let Some(ref inst) = *guard else {
        set_last_error("script module not initialized");
        return 0;
    };
    let snap = inst.snapshot_state();
    encode_postcard(&snap)
}

/// Restores serialized guest state encoded via `postcard`. Returns `0` on success.
///
/// # Safety
/// `ptr..ptr+len` must be a valid byte buffer in guest linear memory.
pub unsafe fn guest_restore_state(ptr: u32, len: u32) -> i32 {
    let bytes = unsafe { read_guest_slice(ptr, len) };
    let snap: BTreeMap<ScriptEntity, ScriptEntitySnapshot> = match postcard::from_bytes(bytes) {
        Ok(s) => s,
        Err(err) => {
            set_last_error(format!("postcard decode snapshot error: {err}"));
            return -1;
        }
    };
    let Ok(mut guard) = INSTANCE.lock() else {
        set_last_error("script module instance mutex poisoned");
        return -1;
    };
    let Some(ref mut inst) = *guard else {
        set_last_error("script module not initialized");
        return -1;
    };
    match inst.restore_state(&snap) {
        Ok(()) => 0,
        Err(err) => {
            set_last_error(err.to_string());
            -1
        }
    }
}

/// Returns the last UTF-8 error string stored by the guest runtime.
#[must_use]
pub fn guest_last_error() -> u64 {
    let Ok(guard) = LAST_ERROR.lock() else {
        return 0;
    };
    into_guest_buffer(guard.as_bytes().to_vec())
}
