//! Format-agnostic intermediate value representation ([`ScriptValue`]) for script
//! component properties, behavior state, and event payloads.
//!
//! Mirrors `replicant::SceneValue` 1-to-1 so script data round-trips losslessly through
//! `.rscene.ron`, `.rprefab.ron` (`merge_patch`), and the editor Inspector.

use std::collections::BTreeMap;
use std::fmt;

use serde::de::{
    self, DeserializeOwned, DeserializeSeed, Deserializer, EnumAccess, IntoDeserializer, MapAccess,
    SeqAccess, VariantAccess, Visitor,
};
use serde::ser::{
    SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
    SerializeTupleStruct, SerializeTupleVariant, Serializer,
};
use serde::{Deserialize, Serialize};

use crate::types::ScriptError;

/// Format-agnostic value tree for script properties, state snapshots, and event payloads.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum ScriptValue {
    #[default]
    Unit,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    Char(char),
    String(String),
    Bytes(Vec<u8>),
    Option(Option<Box<ScriptValue>>),
    Seq(Vec<ScriptValue>),
    Map(BTreeMap<String, ScriptValue>),
    Enum {
        variant: String,
        value: Box<ScriptValue>,
    },
}

impl ScriptValue {
    /// Recursively merges `patch` onto `self` (used for prefab overrides and hot-reload
    /// schema migration where defaults are patched with preserved fields).
    pub fn merge_patch(&mut self, patch: &ScriptValue) {
        match (self, patch) {
            (ScriptValue::Map(base_map), ScriptValue::Map(patch_map)) => {
                for (k, v) in patch_map {
                    match base_map.get_mut(k) {
                        Some(existing) => existing.merge_patch(v),
                        None => {
                            base_map.insert(k.clone(), v.clone());
                        }
                    }
                }
            }
            (
                ScriptValue::Enum {
                    variant: base_var,
                    value: base_val,
                },
                ScriptValue::Enum {
                    variant: patch_var,
                    value: patch_val,
                },
            ) if base_var == patch_var => {
                base_val.merge_patch(patch_val);
            }
            (target, replacement) => {
                *target = replacement.clone();
            }
        }
    }

    /// Reconciles `self` (the authoritative schema default value) with `existing` persisted
    /// user values during script hot-reload:
    /// - Preserves user values for fields that still exist with a compatible type.
    /// - Keeps schema defaults for newly added fields or fields whose type changed.
    /// - Drops fields that were removed from the schema.
    pub fn reconcile_schema(&mut self, existing: &ScriptValue) {
        match (self, existing) {
            (ScriptValue::Map(schema_map), ScriptValue::Map(existing_map)) => {
                for (k, schema_val) in schema_map.iter_mut() {
                    if let Some(existing_val) = existing_map.get(k) {
                        schema_val.reconcile_schema(existing_val);
                    }
                }
            }
            (
                ScriptValue::Enum {
                    variant: schema_var,
                    value: schema_val,
                },
                ScriptValue::Enum {
                    variant: existing_var,
                    value: existing_val,
                },
            ) => {
                if schema_var == existing_var {
                    schema_val.reconcile_schema(existing_val);
                } else {
                    *schema_var = existing_var.clone();
                    *schema_val = existing_val.clone();
                }
            }
            (ScriptValue::Option(schema_opt), ScriptValue::Option(existing_opt)) => {
                match (schema_opt.as_deref_mut(), existing_opt.as_deref()) {
                    (Some(s_inner), Some(e_inner)) => s_inner.reconcile_schema(e_inner),
                    _ => *schema_opt = existing_opt.clone(),
                }
            }
            (ScriptValue::Unit, ScriptValue::Unit) => {}
            (ScriptValue::Bool(s), ScriptValue::Bool(e)) => *s = *e,
            (ScriptValue::I64(s), ScriptValue::I64(e)) => *s = *e,
            (ScriptValue::U64(s), ScriptValue::U64(e)) => *s = *e,
            (ScriptValue::F64(s), ScriptValue::F64(e)) => *s = *e,
            (ScriptValue::Char(s), ScriptValue::Char(e)) => *s = *e,
            (ScriptValue::String(s), ScriptValue::String(e)) => *s = e.clone(),
            (ScriptValue::Bytes(s), ScriptValue::Bytes(e)) => *s = e.clone(),
            (ScriptValue::Seq(s), ScriptValue::Seq(e)) => *s = e.clone(),
            // Type mismatch (e.g. struct changed to unit, or f32 changed to bool):
            // keep `self` (the new schema default).
            _ => {}
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_unit(&self) -> bool {
        matches!(self, Self::Unit)
    }

    #[inline]
    #[must_use]
    pub fn as_map(&self) -> Option<&BTreeMap<String, ScriptValue>> {
        match self {
            Self::Map(m) => Some(m),
            _ => None,
        }
    }
}

/// Converts any `Serialize` value into a [`ScriptValue`].
pub fn to_script_value<T: Serialize + ?Sized>(value: &T) -> Result<ScriptValue, ScriptError> {
    value.serialize(ScriptValueSerializer)
}

/// Deserializes any `DeserializeOwned` value from a [`ScriptValue`].
pub fn from_script_value<T: DeserializeOwned>(value: &ScriptValue) -> Result<T, ScriptError> {
    T::deserialize(ScriptValueDeserializer { value })
}

// ---------------------------------------------------------------------------
// Wire-format Serialize / Deserialize for ScriptValue
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize)]
enum WireScriptValue<'a> {
    Unit,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    Char(char),
    String(std::borrow::Cow<'a, str>),
    Bytes(std::borrow::Cow<'a, [u8]>),
    Option(Option<Box<WireScriptValue<'a>>>),
    Seq(Vec<WireScriptValue<'a>>),
    Map(BTreeMap<std::borrow::Cow<'a, str>, WireScriptValue<'a>>),
    Enum {
        variant: std::borrow::Cow<'a, str>,
        value: Box<WireScriptValue<'a>>,
    },
}

impl<'a> WireScriptValue<'a> {
    fn from_ref(v: &'a ScriptValue) -> Self {
        match v {
            ScriptValue::Unit => Self::Unit,
            ScriptValue::Bool(b) => Self::Bool(*b),
            ScriptValue::I64(n) => Self::I64(*n),
            ScriptValue::U64(n) => Self::U64(*n),
            ScriptValue::F64(n) => Self::F64(*n),
            ScriptValue::Char(c) => Self::Char(*c),
            ScriptValue::String(s) => Self::String(std::borrow::Cow::Borrowed(s)),
            ScriptValue::Bytes(b) => Self::Bytes(std::borrow::Cow::Borrowed(b)),
            ScriptValue::Option(opt) => {
                Self::Option(opt.as_deref().map(|inner| Box::new(Self::from_ref(inner))))
            }
            ScriptValue::Seq(seq) => Self::Seq(seq.iter().map(Self::from_ref).collect()),
            ScriptValue::Map(map) => Self::Map(
                map.iter()
                    .map(|(k, v)| (std::borrow::Cow::Borrowed(k.as_str()), Self::from_ref(v)))
                    .collect(),
            ),
            ScriptValue::Enum { variant, value } => Self::Enum {
                variant: std::borrow::Cow::Borrowed(variant.as_str()),
                value: Box::new(Self::from_ref(value)),
            },
        }
    }

    fn into_owned(self) -> ScriptValue {
        match self {
            Self::Unit => ScriptValue::Unit,
            Self::Bool(b) => ScriptValue::Bool(b),
            Self::I64(n) => ScriptValue::I64(n),
            Self::U64(n) => ScriptValue::U64(n),
            Self::F64(n) => ScriptValue::F64(n),
            Self::Char(c) => ScriptValue::Char(c),
            Self::String(s) => ScriptValue::String(s.into_owned()),
            Self::Bytes(b) => ScriptValue::Bytes(b.into_owned()),
            Self::Option(opt) => {
                ScriptValue::Option(opt.map(|inner| Box::new(inner.into_owned())))
            }
            Self::Seq(seq) => ScriptValue::Seq(seq.into_iter().map(Self::into_owned).collect()),
            Self::Map(map) => ScriptValue::Map(
                map.into_iter()
                    .map(|(k, v)| (k.into_owned(), v.into_owned()))
                    .collect(),
            ),
            Self::Enum { variant, value } => ScriptValue::Enum {
                variant: variant.into_owned(),
                value: Box::new(value.into_owned()),
            },
        }
    }
}

impl Serialize for ScriptValue {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if !serializer.is_human_readable() {
            return WireScriptValue::from_ref(self).serialize(serializer);
        }

        match self {
            Self::Unit => serializer.serialize_unit(),
            Self::Bool(b) => serializer.serialize_bool(*b),
            Self::I64(n) => serializer.serialize_i64(*n),
            Self::U64(n) => serializer.serialize_u64(*n),
            Self::F64(n) => serializer.serialize_f64(*n),
            Self::Char(c) => serializer.serialize_char(*c),
            Self::String(s) => serializer.serialize_str(s),
            Self::Bytes(b) => serializer.serialize_bytes(b),
            Self::Option(None) => serializer.serialize_none(),
            Self::Option(Some(inner)) => serializer.serialize_some(inner.as_ref()),
            Self::Seq(items) => {
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    seq.serialize_element(item)?;
                }
                seq.end()
            }
            Self::Map(entries) => {
                let mut map = serializer.serialize_map(Some(entries.len()))?;
                for (k, v) in entries {
                    map.serialize_entry(k, v)?;
                }
                map.end()
            }
            Self::Enum { variant, value } => {
                if value.is_unit() {
                    serializer.serialize_str(variant)
                } else {
                    let mut map = serializer.serialize_map(Some(1))?;
                    map.serialize_entry(variant, value.as_ref())?;
                    map.end()
                }
            }
        }
    }
}

impl<'de> Deserialize<'de> for ScriptValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if !deserializer.is_human_readable() {
            return WireScriptValue::deserialize(deserializer).map(WireScriptValue::into_owned);
        }

        struct ScriptValueVisitor;

        impl<'de> Visitor<'de> for ScriptValueVisitor {
            type Value = ScriptValue;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any valid script value")
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(ScriptValue::Unit)
            }

            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(ScriptValue::Bool(v))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(ScriptValue::I64(v))
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(ScriptValue::U64(v))
            }

            fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E> {
                Ok(ScriptValue::F64(v))
            }

            fn visit_char<E>(self, v: char) -> Result<Self::Value, E> {
                Ok(ScriptValue::Char(v))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(ScriptValue::String(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(ScriptValue::String(v))
            }

            fn visit_bytes<E>(self, v: &[u8]) -> Result<Self::Value, E> {
                Ok(ScriptValue::Bytes(v.to_vec()))
            }

            fn visit_byte_buf<E>(self, v: Vec<u8>) -> Result<Self::Value, E> {
                Ok(ScriptValue::Bytes(v))
            }

            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(ScriptValue::Option(None))
            }

            fn visit_some<D: Deserializer<'de>>(
                self,
                deserializer: D,
            ) -> Result<Self::Value, D::Error> {
                let inner = ScriptValue::deserialize(deserializer)?;
                Ok(ScriptValue::Option(Some(Box::new(inner))))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(ScriptValue::Seq(items))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut entries = BTreeMap::new();
                while let Some((k, v)) = map.next_entry::<String, ScriptValue>()? {
                    entries.insert(k, v);
                }
                Ok(ScriptValue::Map(entries))
            }
        }

        deserializer.deserialize_any(ScriptValueVisitor)
    }
}

// ---------------------------------------------------------------------------
// Serializer -> ScriptValue
// ---------------------------------------------------------------------------

struct ScriptValueSerializer;

impl Serializer for ScriptValueSerializer {
    type Ok = ScriptValue;
    type Error = ScriptError;
    type SerializeSeq = SeqCollector;
    type SerializeTuple = SeqCollector;
    type SerializeTupleStruct = SeqCollector;
    type SerializeTupleVariant = TupleVariantCollector;
    type SerializeMap = MapCollector;
    type SerializeStruct = StructCollector;
    type SerializeStructVariant = StructVariantCollector;

    fn serialize_bool(self, v: bool) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::Bool(v))
    }

    fn serialize_i8(self, v: i8) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::I64(i64::from(v)))
    }

    fn serialize_i16(self, v: i16) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::I64(i64::from(v)))
    }

    fn serialize_i32(self, v: i32) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::I64(i64::from(v)))
    }

    fn serialize_i64(self, v: i64) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::I64(v))
    }

    fn serialize_u8(self, v: u8) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::U64(u64::from(v)))
    }

    fn serialize_u16(self, v: u16) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::U64(u64::from(v)))
    }

    fn serialize_u32(self, v: u32) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::U64(u64::from(v)))
    }

    fn serialize_u64(self, v: u64) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::U64(v))
    }

    fn serialize_f32(self, v: f32) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::F64(f64::from(v)))
    }

    fn serialize_f64(self, v: f64) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::F64(v))
    }

    fn serialize_char(self, v: char) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::Char(v))
    }

    fn serialize_str(self, v: &str) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::String(v.to_owned()))
    }

    fn serialize_bytes(self, v: &[u8]) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::Bytes(v.to_vec()))
    }

    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::Option(None))
    }

    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::Option(Some(Box::new(value.serialize(self)?))))
    }

    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::Unit)
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::Unit)
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::Enum {
            variant: variant.to_owned(),
            value: Box::new(ScriptValue::Unit),
        })
    }

    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::Enum {
            variant: variant.to_owned(),
            value: Box::new(value.serialize(self)?),
        })
    }

    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Ok(SeqCollector(Vec::with_capacity(len.unwrap_or(0))))
    }

    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Ok(SeqCollector(Vec::with_capacity(len)))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Ok(SeqCollector(Vec::with_capacity(len)))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Ok(TupleVariantCollector {
            variant: variant.to_owned(),
            items: Vec::with_capacity(len),
        })
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Ok(MapCollector {
            entries: BTreeMap::new(),
            next_key: None,
        })
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Ok(StructCollector(BTreeMap::new()))
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Ok(StructVariantCollector {
            variant: variant.to_owned(),
            fields: BTreeMap::new(),
        })
    }
}

struct SeqCollector(Vec<ScriptValue>);

impl SerializeSeq for SeqCollector {
    type Ok = ScriptValue;
    type Error = ScriptError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.0.push(value.serialize(ScriptValueSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::Seq(self.0))
    }
}

impl SerializeTuple for SeqCollector {
    type Ok = ScriptValue;
    type Error = ScriptError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.0.push(value.serialize(ScriptValueSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::Seq(self.0))
    }
}

impl SerializeTupleStruct for SeqCollector {
    type Ok = ScriptValue;
    type Error = ScriptError;

    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.0.push(value.serialize(ScriptValueSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::Seq(self.0))
    }
}

struct TupleVariantCollector {
    variant: String,
    items: Vec<ScriptValue>,
}

impl SerializeTupleVariant for TupleVariantCollector {
    type Ok = ScriptValue;
    type Error = ScriptError;

    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.items.push(value.serialize(ScriptValueSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::Enum {
            variant: self.variant,
            value: Box::new(ScriptValue::Seq(self.items)),
        })
    }
}

struct MapCollector {
    entries: BTreeMap<String, ScriptValue>,
    next_key: Option<String>,
}

impl SerializeMap for MapCollector {
    type Ok = ScriptValue;
    type Error = ScriptError;

    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
        let key_val = key.serialize(ScriptValueSerializer)?;
        let key_str = match key_val {
            ScriptValue::String(s) => s,
            ScriptValue::I64(n) => n.to_string(),
            ScriptValue::U64(n) => n.to_string(),
            ScriptValue::Char(c) => c.to_string(),
            other => {
                return Err(ScriptError::Serialization(format!(
                    "unsupported map key type: {other:?}"
                )));
            }
        };
        self.next_key = Some(key_str);
        Ok(())
    }

    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        let key = self
            .next_key
            .take()
            .ok_or_else(|| ScriptError::Serialization("serialize_value called without key".into()))?;
        self.entries
            .insert(key, value.serialize(ScriptValueSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::Map(self.entries))
    }
}

struct StructCollector(BTreeMap<String, ScriptValue>);

impl SerializeStruct for StructCollector {
    type Ok = ScriptValue;
    type Error = ScriptError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.0
            .insert(key.to_owned(), value.serialize(ScriptValueSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::Map(self.0))
    }
}

struct StructVariantCollector {
    variant: String,
    fields: BTreeMap<String, ScriptValue>,
}

impl SerializeStructVariant for StructVariantCollector {
    type Ok = ScriptValue;
    type Error = ScriptError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.fields
            .insert(key.to_owned(), value.serialize(ScriptValueSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(ScriptValue::Enum {
            variant: self.variant,
            value: Box::new(ScriptValue::Map(self.fields)),
        })
    }
}

// ---------------------------------------------------------------------------
// Deserializer <- &ScriptValue
// ---------------------------------------------------------------------------

struct ScriptValueDeserializer<'a> {
    value: &'a ScriptValue,
}

impl<'de, 'a> Deserializer<'de> for ScriptValueDeserializer<'a> {
    type Error = ScriptError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            ScriptValue::Unit => visitor.visit_unit(),
            ScriptValue::Bool(b) => visitor.visit_bool(*b),
            ScriptValue::I64(n) => visitor.visit_i64(*n),
            ScriptValue::U64(n) => visitor.visit_u64(*n),
            ScriptValue::F64(n) => visitor.visit_f64(*n),
            ScriptValue::Char(c) => visitor.visit_char(*c),
            ScriptValue::String(s) => visitor.visit_str(s),
            ScriptValue::Bytes(b) => visitor.visit_bytes(b),
            ScriptValue::Option(None) => visitor.visit_none(),
            ScriptValue::Option(Some(inner)) => {
                visitor.visit_some(ScriptValueDeserializer { value: inner })
            }
            ScriptValue::Seq(items) => visitor.visit_seq(SeqDeserializer {
                iter: items.iter(),
            }),
            ScriptValue::Map(entries) => visitor.visit_map(MapDeserializer {
                iter: entries.iter(),
                pending_val: None,
            }),
            ScriptValue::Enum { variant, value } => visitor.visit_enum(EnumDeserializer {
                variant: variant.as_str(),
                value: value.as_ref(),
            }),
        }
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            ScriptValue::Option(None) | ScriptValue::Unit => visitor.visit_none(),
            ScriptValue::Option(Some(inner)) => {
                visitor.visit_some(ScriptValueDeserializer { value: inner })
            }
            other => visitor.visit_some(ScriptValueDeserializer { value: other }),
        }
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        match self.value {
            ScriptValue::Enum { variant, value } => visitor.visit_enum(EnumDeserializer {
                variant: variant.as_str(),
                value: value.as_ref(),
            }),
            ScriptValue::String(s) => visitor.visit_enum(EnumDeserializer {
                variant: s.as_str(),
                value: &ScriptValue::Unit,
            }),
            ScriptValue::Map(map) if map.len() == 1 => {
                let (k, v) = map.iter().next().unwrap();
                visitor.visit_enum(EnumDeserializer {
                    variant: k.as_str(),
                    value: v,
                })
            }
            other => Err(ScriptError::Serialization(format!(
                "expected enum, found {other:?}"
            ))),
        }
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf unit unit_struct seq tuple tuple_struct map struct identifier ignored_any
    }
}

struct SeqDeserializer<'a> {
    iter: std::slice::Iter<'a, ScriptValue>,
}

impl<'de, 'a> SeqAccess<'de> for SeqDeserializer<'a> {
    type Error = ScriptError;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, Self::Error> {
        match self.iter.next() {
            Some(val) => seed.deserialize(ScriptValueDeserializer { value: val }).map(Some),
            None => Ok(None),
        }
    }
}

struct MapDeserializer<'a> {
    iter: std::collections::btree_map::Iter<'a, String, ScriptValue>,
    pending_val: Option<&'a ScriptValue>,
}

impl<'de, 'a> MapAccess<'de> for MapDeserializer<'a> {
    type Error = ScriptError;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Self::Error> {
        match self.iter.next() {
            Some((k, v)) => {
                self.pending_val = Some(v);
                seed.deserialize(k.as_str().into_deserializer()).map(Some)
            }
            None => Ok(None),
        }
    }

    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, Self::Error> {
        let val = self
            .pending_val
            .take()
            .ok_or_else(|| ScriptError::Serialization("next_value called without key".into()))?;
        seed.deserialize(ScriptValueDeserializer { value: val })
    }
}

struct EnumDeserializer<'a> {
    variant: &'a str,
    value: &'a ScriptValue,
}

impl<'de, 'a> EnumAccess<'de> for EnumDeserializer<'a> {
    type Error = ScriptError;
    type Variant = VariantDeserializer<'a>;

    fn variant_seed<V: DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> Result<(V::Value, Self::Variant), Self::Error> {
        let v = seed.deserialize(self.variant.into_deserializer())?;
        Ok((v, VariantDeserializer { value: self.value }))
    }
}

struct VariantDeserializer<'a> {
    value: &'a ScriptValue,
}

impl<'de, 'a> VariantAccess<'de> for VariantDeserializer<'a> {
    type Error = ScriptError;

    fn unit_variant(self) -> Result<(), Self::Error> {
        match self.value {
            ScriptValue::Unit => Ok(()),
            other => Err(ScriptError::Serialization(format!(
                "expected unit variant, found {other:?}"
            ))),
        }
    }

    fn newtype_variant_seed<T: DeserializeSeed<'de>>(
        self,
        seed: T,
    ) -> Result<T::Value, Self::Error> {
        seed.deserialize(ScriptValueDeserializer { value: self.value })
    }

    fn tuple_variant<V: Visitor<'de>>(
        self,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        ScriptValueDeserializer { value: self.value }.deserialize_seq(visitor)
    }

    fn struct_variant<V: Visitor<'de>>(
        self,
        _fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        ScriptValueDeserializer { value: self.value }.deserialize_map(visitor)
    }
}

impl de::Error for ScriptError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self::Serialization(msg.to_string())
    }
}

impl serde::ser::Error for ScriptError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self::Serialization(msg.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reconcile_schema_adds_removes_preserves_and_resets_type_changes() {
        let mut existing = BTreeMap::new();
        existing.insert("speed".to_string(), ScriptValue::F64(12.5));
        existing.insert("removed_field".to_string(), ScriptValue::I64(99));
        existing.insert("changed_type".to_string(), ScriptValue::F64(3.5));

        let mut nested_existing = BTreeMap::new();
        nested_existing.insert("x".to_string(), ScriptValue::F64(4.0));
        nested_existing.insert("obsolete".to_string(), ScriptValue::Bool(true));
        existing.insert("nested".to_string(), ScriptValue::Map(nested_existing));

        let mut schema = BTreeMap::new();
        schema.insert("speed".to_string(), ScriptValue::F64(1.0));
        schema.insert("weight".to_string(), ScriptValue::F64(2.0));
        schema.insert("changed_type".to_string(), ScriptValue::Bool(false));

        let mut nested_schema = BTreeMap::new();
        nested_schema.insert("x".to_string(), ScriptValue::F64(0.0));
        nested_schema.insert("y".to_string(), ScriptValue::F64(1.0));
        schema.insert("nested".to_string(), ScriptValue::Map(nested_schema));

        let mut reconciled = ScriptValue::Map(schema);
        reconciled.reconcile_schema(&ScriptValue::Map(existing));

        let map = reconciled.as_map().expect("expected map");
        assert_eq!(map.get("speed"), Some(&ScriptValue::F64(12.5)));
        assert_eq!(map.get("weight"), Some(&ScriptValue::F64(2.0)));
        assert_eq!(map.get("changed_type"), Some(&ScriptValue::Bool(false)));
        assert!(!map.contains_key("removed_field"));

        let nested = map.get("nested").and_then(ScriptValue::as_map).unwrap();
        assert_eq!(nested.get("x"), Some(&ScriptValue::F64(4.0)));
        assert_eq!(nested.get("y"), Some(&ScriptValue::F64(1.0)));
        assert!(!nested.contains_key("obsolete"));
    }

    #[test]
    fn reconcile_schema_clears_removed_fields_when_struct_becomes_unit() {
        let mut existing = BTreeMap::new();
        existing.insert("speed".to_string(), ScriptValue::F64(5.0));

        let mut unit_schema = ScriptValue::Unit;
        unit_schema.reconcile_schema(&ScriptValue::Map(existing));
        assert_eq!(unit_schema, ScriptValue::Unit);
    }
}
