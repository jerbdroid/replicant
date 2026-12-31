//! Guest-facing Wasm/Native scripting bindings for Replicant's 2D SVG Animation Engine.

use glam::Vec2;
use serde::{Deserialize, Serialize};

use crate::types::ScriptEntity;
use crate::value::{ScriptValue, to_script_value};
use crate::world::ScriptWorld;

/// Event channel carrying [`ScriptSvgAnimEvent`] payloads from Host -> Scripts.
pub const SVG_ANIM_EVENT_CHANNEL: &str = "replicant::svg_anim::event";

/// Command channel carrying [`ScriptSvgAnimCommand`] payloads from Scripts -> Host.
pub const SVG_ANIM_COMMAND_CHANNEL: &str = "replicant::svg_anim::command";

/// Gameplay animation event delivered from an SVG clip to scripts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScriptSvgAnimEvent {
    pub entity: ScriptEntity,
    pub clip_id: u32,
    pub time: f32,
    pub name: String,
    pub payload: Option<String>,
    pub layer_index: u16,
}

/// Deferred SVG animation command emitted by scripts and applied on Host sync-out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ScriptSvgAnimCommand {
    Play {
        entity: ScriptEntity,
        layer: u16,
        clip_id: u32,
        looping: bool,
    },
    CrossFade {
        entity: ScriptEntity,
        layer: u16,
        clip_id: u32,
        looping: bool,
        duration: f32,
    },
    ApplySkin {
        entity: ScriptEntity,
        skin_id: Option<u32>,
        clear_overrides: bool,
    },
    SetSlot {
        entity: ScriptEntity,
        slot_id: u32,
        /// `None` clears the runtime override; `Some(None)` hides the entire slot;
        /// `Some(Some(vid))` activates variant `vid`.
        selection: Option<Option<u32>>,
    },
    SetComponentVisible {
        entity: ScriptEntity,
        component_id: u32,
        /// `None` clears the runtime override; `Some(b)` forces visibility to `b`.
        visible: Option<bool>,
    },
    SetPaused {
        entity: ScriptEntity,
        paused: bool,
    },
    SetSpeed {
        entity: ScriptEntity,
        speed: f32,
    },
    /// Sets a gameplay runtime transform override for `component_id` in node-local space.
    ///
    /// Takes precedence over animation-evaluated transforms until cleared via
    /// [`Self::ClearComponentTransform`].
    SetComponentTransform {
        entity: ScriptEntity,
        component_id: u32,
        /// Node-local translation in SVG document units.
        translation: Vec2,
        /// Node-local rotation in radians around the component's pivot.
        rotation: f32,
        /// Node-local scale factor (use `Vec2::ONE` for unscaled).
        scale: Vec2,
    },
    /// Clears a gameplay runtime transform override for `component_id`, returning control
    /// to animation evaluation (or the rest pose).
    ClearComponentTransform {
        entity: ScriptEntity,
        component_id: u32,
    },
}

impl ScriptSvgAnimCommand {
    /// Serializes and emits this command on [`SVG_ANIM_COMMAND_CHANNEL`].
    pub fn emit(self, world: &mut ScriptWorld) {
        world.emit_event(SVG_ANIM_COMMAND_CHANNEL, &self);
    }

    /// Encodes this command into a [`ScriptValue`].
    pub fn to_value(&self) -> Result<ScriptValue, String> {
        to_script_value(self).map_err(|e| e.to_string())
    }
}
