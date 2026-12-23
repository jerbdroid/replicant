//! Runtime configuration variables (CVars) with typed parsing and change hooks.

use std::collections::BTreeMap;
use std::fmt;

use cerberus::ecs::World;

/// Dynamically typed value stored by a [`CVarEntry`].
#[derive(Debug, Clone, PartialEq)]
pub enum CVarValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

impl CVarValue {
    /// Parses `raw` into the same variant type as `self`.
    pub fn parse_matching(&self, raw: &str) -> Result<Self, String> {
        match self {
            Self::Bool(_) => match raw.to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => Ok(Self::Bool(true)),
                "0" | "false" | "off" | "no" => Ok(Self::Bool(false)),
                _ => Err(format!("expected bool (true/false/1/0), got '{raw}'")),
            },
            Self::Int(_) => raw
                .parse::<i64>()
                .map(Self::Int)
                .map_err(|_| format!("expected integer, got '{raw}'")),
            Self::Float(_) => raw
                .parse::<f64>()
                .map(Self::Float)
                .map_err(|_| format!("expected float, got '{raw}'")),
            Self::Str(_) => Ok(Self::Str(raw.to_string())),
        }
    }

    #[must_use]
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Float(_) => "float",
            Self::Str(_) => "string",
        }
    }

    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_int(&self) -> Option<i64> {
        match *self {
            Self::Int(v) => Some(v),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_float(&self) -> Option<f64> {
        match *self {
            Self::Float(v) => Some(v),
            Self::Int(v) => Some(v as f64),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

impl fmt::Display for CVarValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool(v) => write!(f, "{v}"),
            Self::Int(v) => write!(f, "{v}"),
            Self::Float(v) => write!(f, "{v}"),
            Self::Str(v) => write!(f, "{v}"),
        }
    }
}

/// Conversion trait allowing `register_cvar` to accept native Rust primitives.
pub trait IntoCVarValue {
    fn into_cvar_value(self) -> CVarValue;
}

impl IntoCVarValue for CVarValue {
    fn into_cvar_value(self) -> CVarValue {
        self
    }
}
impl IntoCVarValue for bool {
    fn into_cvar_value(self) -> CVarValue {
        CVarValue::Bool(self)
    }
}
impl IntoCVarValue for i64 {
    fn into_cvar_value(self) -> CVarValue {
        CVarValue::Int(self)
    }
}
impl IntoCVarValue for i32 {
    fn into_cvar_value(self) -> CVarValue {
        CVarValue::Int(i64::from(self))
    }
}
impl IntoCVarValue for f64 {
    fn into_cvar_value(self) -> CVarValue {
        CVarValue::Float(self)
    }
}
impl IntoCVarValue for f32 {
    fn into_cvar_value(self) -> CVarValue {
        CVarValue::Float(f64::from(self))
    }
}
impl IntoCVarValue for String {
    fn into_cvar_value(self) -> CVarValue {
        CVarValue::Str(self)
    }
}
impl IntoCVarValue for &str {
    fn into_cvar_value(self) -> CVarValue {
        CVarValue::Str(self.to_string())
    }
}

/// Callback invoked with exclusive `&mut World` access whenever a CVar changes.
pub type CVarChangeHook = Box<dyn Fn(&mut World, &CVarValue) + Send + Sync>;

/// Metadata and current value of a registered CVar.
pub struct CVarEntry {
    pub name: String,
    pub value: CVarValue,
    pub default: CVarValue,
    pub help: String,
    pub on_change: Option<CVarChangeHook>,
}

/// Resource storing all registered runtime CVars.
#[derive(Default)]
pub struct CVarRegistry {
    vars: BTreeMap<String, CVarEntry>,
}

impl CVarRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a CVar without a change hook.
    pub fn register(
        &mut self,
        name: impl Into<String>,
        default: impl IntoCVarValue,
        help: impl Into<String>,
    ) {
        self.register_with_hook(name, default, help, None);
    }

    /// Registers a CVar with an optional `on_change` hook invoked when modified via the console.
    pub fn register_with_hook(
        &mut self,
        name: impl Into<String>,
        default: impl IntoCVarValue,
        help: impl Into<String>,
        on_change: Option<CVarChangeHook>,
    ) {
        let name = name.into();
        let val = default.into_cvar_value();
        self.vars.insert(
            name.clone(),
            CVarEntry {
                name,
                value: val.clone(),
                default: val,
                help: help.into(),
                on_change,
            },
        );
    }

    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.vars.contains_key(name)
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&CVarValue> {
        self.vars.get(name).map(|e| &e.value)
    }

    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&CVarEntry> {
        self.vars.get(name)
    }

    #[must_use]
    pub fn get_bool(&self, name: &str) -> Option<bool> {
        self.get(name).and_then(CVarValue::as_bool)
    }

    #[must_use]
    pub fn get_f64(&self, name: &str) -> Option<f64> {
        self.get(name).and_then(CVarValue::as_float)
    }

    #[must_use]
    pub fn get_f32(&self, name: &str) -> Option<f32> {
        self.get_f64(name).map(|v| v as f32)
    }

    #[must_use]
    pub fn get_i64(&self, name: &str) -> Option<i64> {
        self.get(name).and_then(CVarValue::as_int)
    }

    pub fn iter(&self) -> impl Iterator<Item = &CVarEntry> {
        self.vars.values()
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.vars.keys().map(String::as_str)
    }

    /// Parses `raw` matching the CVar's type, updates the stored value, and returns
    /// the new value together with the entry's change hook (if any) so the caller can
    /// invoke it with `&mut World`.
    pub fn set_from_str(
        &mut self,
        name: &str,
        raw: &str,
    ) -> Result<(CVarValue, Option<*const CVarChangeHook>), String> {
        let Some(entry) = self.vars.get_mut(name) else {
            return Err(format!("unknown cvar '{name}'"));
        };
        let parsed = entry.value.parse_matching(raw)?;
        entry.value = parsed.clone();
        Ok((parsed, None))
    }

    /// Resets `name` to its default value.
    pub fn reset(&mut self, name: &str) -> Result<CVarValue, String> {
        let Some(entry) = self.vars.get_mut(name) else {
            return Err(format!("unknown cvar '{name}'"));
        };
        entry.value = entry.default.clone();
        Ok(entry.value.clone())
    }

    /// Removes the hook temporarily so the caller can invoke it with `&mut World`
    /// while `CVarRegistry` is still accessible inside `World`.
    pub(crate) fn take_hook(&mut self, name: &str) -> Option<CVarChangeHook> {
        self.vars.get_mut(name).and_then(|e| e.on_change.take())
    }

    pub(crate) fn restore_hook(&mut self, name: &str, hook: CVarChangeHook) {
        if let Some(entry) = self.vars.get_mut(name) {
            entry.on_change = Some(hook);
        }
    }
}

/// Sets a CVar by string on `world` and fires its `on_change` hook if registered.
pub fn set_cvar_in_world(world: &mut World, name: &str, raw: &str) -> Result<CVarValue, String> {
    let (new_val, hook) = {
        let Some(reg) = world.resource_mut::<CVarRegistry>() else {
            return Err("CVarRegistry resource missing".to_string());
        };
        let (val, _) = reg.set_from_str(name, raw)?;
        let hook = reg.take_hook(name);
        (val, hook)
    };
    if let Some(hook) = hook {
        hook(world, &new_val);
        if let Some(reg) = world.resource_mut::<CVarRegistry>() {
            reg.restore_hook(name, hook);
        }
    }
    Ok(new_val)
}

/// Resets a CVar to its default value on `world` and fires its `on_change` hook.
pub fn reset_cvar_in_world(world: &mut World, name: &str) -> Result<CVarValue, String> {
    let (new_val, hook) = {
        let Some(reg) = world.resource_mut::<CVarRegistry>() else {
            return Err("CVarRegistry resource missing".to_string());
        };
        let val = reg.reset(name)?;
        let hook = reg.take_hook(name);
        (val, hook)
    };
    if let Some(hook) = hook {
        hook(world, &new_val);
        if let Some(reg) = world.resource_mut::<CVarRegistry>() {
            reg.restore_hook(name, hook);
        }
    }
    Ok(new_val)
}

/// Registers the engine's built-in CVars (`time.scale`, `hud.fps`, `r.exposure`,
/// `r.bloom`, `con.alpha`, `con.height`, `con.font_size`).
pub fn register_builtin_cvars(reg: &mut CVarRegistry) {
    reg.register_with_hook(
        "time.scale",
        1.0f64,
        "Simulation time scale (0 = paused, 1 = normal).",
        Some(Box::new(|world, val| {
            if let (Some(scale), Some(time)) = (
                val.as_float(),
                world.resource_mut::<replicant_app::Time>(),
            ) {
                time.set_scale(scale.max(0.0));
            }
        })),
    );
    reg.register("hud.fps", false, "Show FPS and frame-time overlay.");
    reg.register_with_hook(
        "r.exposure",
        1.0f64,
        "HDR tonemap exposure multiplier.",
        Some(Box::new(|world, val| {
            if let (Some(exp), Some(hdr)) = (
                val.as_float(),
                world.non_send_resource_mut::<replicant_gfx::HdrForwardPipeline>(),
            ) {
                hdr.config_mut().exposure = (exp as f32).max(0.01);
            }
        })),
    );
    reg.register_with_hook(
        "r.bloom",
        0.04f64,
        "HDR bloom composite strength (0 = disabled).",
        Some(Box::new(|world, val| {
            if let (Some(strength), Some(hdr)) = (
                val.as_float(),
                world.non_send_resource_mut::<replicant_gfx::HdrForwardPipeline>(),
            ) {
                hdr.config_mut().bloom_strength = (strength as f32).max(0.0);
            }
        })),
    );
    reg.register("con.alpha", 0.86f64, "Console background opacity (0..1).");
    reg.register(
        "con.height",
        0.45f64,
        "Console height as fraction of viewport (0.15..0.95).",
    );
    reg.register("con.font_size", 16.0f64, "Console logical font size in px.");
}
