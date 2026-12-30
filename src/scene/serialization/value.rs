//! Format-agnostic intermediate value representation ([`SceneValue`]) for ECS components,
//! resources, and field-level prefab overrides.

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

use super::error::SceneError;

/// Format-agnostic intermediate representation of any `serde`-compatible component or resource.
///
/// Decouples scene/prefab documents from any single wire codec (RON, binary) and enables
/// partial field-level patching for prefab overrides via [`SceneValue::merge_patch`].
#[derive(Debug, Clone, PartialEq)]
pub enum SceneValue {
    Unit,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    Char(char),
    String(String),
    Bytes(Vec<u8>),
    Option(Option<Box<SceneValue>>),
    Seq(Vec<SceneValue>),
    Map(BTreeMap<String, SceneValue>),
    Enum {
        variant: String,
        value: Box<SceneValue>,
    },
}

impl SceneValue {
    /// Recursively merges `patch` onto `self` for field-level prefab overrides.
    ///
    /// - `Map` + `Map`: merges each key in `patch` recursively into `self`, preserving untouched keys.
    /// - `Enum` + `Enum` (same variant): recursively merges the variant payloads.
    /// - Any other combination: replaces `self` with a clone of `patch`.
    pub fn merge_patch(&mut self, patch: &SceneValue) {
        match (self, patch) {
            (SceneValue::Map(base_map), SceneValue::Map(patch_map)) => {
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
                SceneValue::Enum {
                    variant: base_var,
                    value: base_val,
                },
                SceneValue::Enum {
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

    /// Computes a compact field-level patch transforming `self` (base) into `live`, returning
    /// `None` when both values are equal.
    #[must_use]
    pub fn diff(&self, live: &SceneValue) -> Option<SceneValue> {
        if self == live {
            return None;
        }
        match (self, live) {
            (SceneValue::Map(base_map), SceneValue::Map(live_map)) => {
                // `merge_patch` cannot delete keys, so emit the full live map if a key vanished.
                if base_map.keys().any(|k| !live_map.contains_key(k)) {
                    return Some(live.clone());
                }
                let mut patch = BTreeMap::new();
                for (k, live_v) in live_map {
                    match base_map.get(k) {
                        Some(base_v) => {
                            if let Some(sub_diff) = base_v.diff(live_v) {
                                patch.insert(k.clone(), sub_diff);
                            }
                        }
                        None => {
                            patch.insert(k.clone(), live_v.clone());
                        }
                    }
                }
                if patch.is_empty() {
                    None
                } else {
                    Some(SceneValue::Map(patch))
                }
            }
            (
                SceneValue::Enum {
                    variant: base_var,
                    value: base_val,
                },
                SceneValue::Enum {
                    variant: live_var,
                    value: live_val,
                },
            ) if base_var == live_var => base_val.diff(live_val).map(|value| SceneValue::Enum {
                variant: live_var.clone(),
                value: Box::new(value),
            }),
            _ => Some(live.clone()),
        }
    }

    /// Returns `true` if this value is [`SceneValue::Unit`].
    #[inline]
    #[must_use]
    pub const fn is_unit(&self) -> bool {
        matches!(self, Self::Unit)
    }

    /// Returns a reference to the inner map if this value is [`SceneValue::Map`].
    #[inline]
    #[must_use]
    pub fn as_map(&self) -> Option<&BTreeMap<String, SceneValue>> {
        match self {
            Self::Map(m) => Some(m),
            _ => None,
        }
    }

    /// Returns a mutable reference to the inner map if this value is [`SceneValue::Map`].
    #[inline]
    #[must_use]
    pub fn as_map_mut(&mut self) -> Option<&mut BTreeMap<String, SceneValue>> {
        match self {
            Self::Map(m) => Some(m),
            _ => None,
        }
    }
}

/// Converts any `Serialize` value into a [`SceneValue`].
pub fn to_scene_value<T: Serialize + ?Sized>(value: &T) -> Result<SceneValue, SceneError> {
    value.serialize(SceneValueSerializer)
}

/// Deserializes any `DeserializeOwned` value from a [`SceneValue`].
pub fn from_scene_value<T: DeserializeOwned>(value: &SceneValue) -> Result<T, SceneError> {
    T::deserialize(SceneValueDeserializer { value })
}

// ---------------------------------------------------------------------------
// Wire-format Serialize / Deserialize for SceneValue itself
// ---------------------------------------------------------------------------

/// Tagged wire representation used for non-self-describing binary formats (e.g., `postcard`).
#[derive(Serialize, Deserialize)]
enum WireSceneValue<'a> {
    Unit,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    Char(char),
    String(std::borrow::Cow<'a, str>),
    Bytes(std::borrow::Cow<'a, [u8]>),
    Option(Option<Box<WireSceneValue<'a>>>),
    Seq(Vec<WireSceneValue<'a>>),
    Map(BTreeMap<std::borrow::Cow<'a, str>, WireSceneValue<'a>>),
    Enum {
        variant: std::borrow::Cow<'a, str>,
        value: Box<WireSceneValue<'a>>,
    },
}

impl<'a> WireSceneValue<'a> {
    fn from_ref(v: &'a SceneValue) -> Self {
        match v {
            SceneValue::Unit => Self::Unit,
            SceneValue::Bool(b) => Self::Bool(*b),
            SceneValue::I64(n) => Self::I64(*n),
            SceneValue::U64(n) => Self::U64(*n),
            SceneValue::F64(n) => Self::F64(*n),
            SceneValue::Char(c) => Self::Char(*c),
            SceneValue::String(s) => Self::String(std::borrow::Cow::Borrowed(s)),
            SceneValue::Bytes(b) => Self::Bytes(std::borrow::Cow::Borrowed(b)),
            SceneValue::Option(opt) => {
                Self::Option(opt.as_deref().map(|inner| Box::new(Self::from_ref(inner))))
            }
            SceneValue::Seq(seq) => Self::Seq(seq.iter().map(Self::from_ref).collect()),
            SceneValue::Map(map) => Self::Map(
                map.iter()
                    .map(|(k, v)| (std::borrow::Cow::Borrowed(k.as_str()), Self::from_ref(v)))
                    .collect(),
            ),
            SceneValue::Enum { variant, value } => Self::Enum {
                variant: std::borrow::Cow::Borrowed(variant.as_str()),
                value: Box::new(Self::from_ref(value)),
            },
        }
    }

    fn into_owned(self) -> SceneValue {
        match self {
            Self::Unit => SceneValue::Unit,
            Self::Bool(b) => SceneValue::Bool(b),
            Self::I64(n) => SceneValue::I64(n),
            Self::U64(n) => SceneValue::U64(n),
            Self::F64(n) => SceneValue::F64(n),
            Self::Char(c) => SceneValue::Char(c),
            Self::String(s) => SceneValue::String(s.into_owned()),
            Self::Bytes(b) => SceneValue::Bytes(b.into_owned()),
            Self::Option(opt) => {
                SceneValue::Option(opt.map(|inner| Box::new(inner.into_owned())))
            }
            Self::Seq(seq) => SceneValue::Seq(seq.into_iter().map(Self::into_owned).collect()),
            Self::Map(map) => SceneValue::Map(
                map.into_iter()
                    .map(|(k, v)| (k.into_owned(), v.into_owned()))
                    .collect(),
            ),
            Self::Enum { variant, value } => SceneValue::Enum {
                variant: variant.into_owned(),
                value: Box::new(value.into_owned()),
            },
        }
    }
}

impl Serialize for SceneValue {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if !serializer.is_human_readable() {
            return WireSceneValue::from_ref(self).serialize(serializer);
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

impl<'de> Deserialize<'de> for SceneValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if !deserializer.is_human_readable() {
            return WireSceneValue::deserialize(deserializer).map(WireSceneValue::into_owned);
        }

        struct SceneValueVisitor;

        impl<'de> Visitor<'de> for SceneValueVisitor {
            type Value = SceneValue;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any valid scene value")
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(SceneValue::Unit)
            }

            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(SceneValue::Bool(v))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(SceneValue::I64(v))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(SceneValue::U64(v))
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                Ok(SceneValue::F64(v))
            }

            fn visit_char<E: de::Error>(self, v: char) -> Result<Self::Value, E> {
                Ok(SceneValue::Char(v))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(SceneValue::String(v.to_string()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(SceneValue::String(v))
            }

            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                Ok(SceneValue::Bytes(v.to_vec()))
            }

            fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
                Ok(SceneValue::Bytes(v))
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(SceneValue::Option(None))
            }

            fn visit_some<D2: Deserializer<'de>>(self, d: D2) -> Result<Self::Value, D2::Error> {
                Ok(SceneValue::Option(Some(Box::new(SceneValue::deserialize(
                    d,
                )?))))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(elem) = seq.next_element()? {
                    out.push(elem);
                }
                Ok(SceneValue::Seq(out))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = BTreeMap::new();
                while let Some((k, v)) = map.next_entry::<String, SceneValue>()? {
                    out.insert(k, v);
                }
                Ok(SceneValue::Map(out))
            }
        }

        deserializer.deserialize_any(SceneValueVisitor)
    }
}

// ---------------------------------------------------------------------------
// Serializer: T -> SceneValue
// ---------------------------------------------------------------------------

struct SceneValueSerializer;

impl Serializer for SceneValueSerializer {
    type Ok = SceneValue;
    type Error = SceneError;

    type SerializeSeq = SeqBuilder;
    type SerializeTuple = SeqBuilder;
    type SerializeTupleStruct = SeqBuilder;
    type SerializeTupleVariant = TupleVariantBuilder;
    type SerializeMap = MapBuilder;
    type SerializeStruct = StructBuilder;
    type SerializeStructVariant = StructVariantBuilder;

    fn serialize_bool(self, v: bool) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::Bool(v))
    }

    fn serialize_i8(self, v: i8) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::I64(i64::from(v)))
    }

    fn serialize_i16(self, v: i16) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::I64(i64::from(v)))
    }

    fn serialize_i32(self, v: i32) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::I64(i64::from(v)))
    }

    fn serialize_i64(self, v: i64) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::I64(v))
    }

    fn serialize_u8(self, v: u8) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::U64(u64::from(v)))
    }

    fn serialize_u16(self, v: u16) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::U64(u64::from(v)))
    }

    fn serialize_u32(self, v: u32) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::U64(u64::from(v)))
    }

    fn serialize_u64(self, v: u64) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::U64(v))
    }

    fn serialize_f32(self, v: f32) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::F64(f64::from(v)))
    }

    fn serialize_f64(self, v: f64) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::F64(v))
    }

    fn serialize_char(self, v: char) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::Char(v))
    }

    fn serialize_str(self, v: &str) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::String(v.to_string()))
    }

    fn serialize_bytes(self, v: &[u8]) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::Bytes(v.to_vec()))
    }

    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::Option(None))
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::Option(Some(Box::new(
            value.serialize(SceneValueSerializer)?,
        ))))
    }

    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::Unit)
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::Unit)
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::Enum {
            variant: variant.to_string(),
            value: Box::new(SceneValue::Unit),
        })
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::Enum {
            variant: variant.to_string(),
            value: Box::new(value.serialize(SceneValueSerializer)?),
        })
    }

    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Ok(SeqBuilder {
            items: Vec::with_capacity(len.unwrap_or(0)),
        })
    }

    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Ok(SeqBuilder {
            items: Vec::with_capacity(len),
        })
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Ok(SeqBuilder {
            items: Vec::with_capacity(len),
        })
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Ok(TupleVariantBuilder {
            variant: variant.to_string(),
            items: Vec::with_capacity(len),
        })
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Ok(MapBuilder {
            entries: BTreeMap::new(),
            next_key: None,
        })
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Ok(StructBuilder {
            entries: BTreeMap::new(),
        })
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Ok(StructVariantBuilder {
            variant: variant.to_string(),
            entries: BTreeMap::new(),
        })
    }
}

struct SeqBuilder {
    items: Vec<SceneValue>,
}

impl SerializeSeq for SeqBuilder {
    type Ok = SceneValue;
    type Error = SceneError;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.items.push(value.serialize(SceneValueSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::Seq(self.items))
    }
}

impl SerializeTuple for SeqBuilder {
    type Ok = SceneValue;
    type Error = SceneError;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.items.push(value.serialize(SceneValueSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::Seq(self.items))
    }
}

impl SerializeTupleStruct for SeqBuilder {
    type Ok = SceneValue;
    type Error = SceneError;

    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.items.push(value.serialize(SceneValueSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::Seq(self.items))
    }
}

struct TupleVariantBuilder {
    variant: String,
    items: Vec<SceneValue>,
}

impl SerializeTupleVariant for TupleVariantBuilder {
    type Ok = SceneValue;
    type Error = SceneError;

    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.items.push(value.serialize(SceneValueSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::Enum {
            variant: self.variant,
            value: Box::new(SceneValue::Seq(self.items)),
        })
    }
}

struct MapBuilder {
    entries: BTreeMap<String, SceneValue>,
    next_key: Option<String>,
}

impl SerializeMap for MapBuilder {
    type Ok = SceneValue;
    type Error = SceneError;

    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), Self::Error> {
        let key_val = key.serialize(SceneValueSerializer)?;
        let key_str = match key_val {
            SceneValue::String(s) => s,
            SceneValue::I64(n) => n.to_string(),
            SceneValue::U64(n) => n.to_string(),
            SceneValue::Bool(b) => b.to_string(),
            SceneValue::Char(c) => c.to_string(),
            other => {
                return Err(SceneError::Serialization(format!(
                    "SceneValue map keys must be string-like, got {other:?}"
                )));
            }
        };
        self.next_key = Some(key_str);
        Ok(())
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        let key = self.next_key.take().ok_or_else(|| {
            SceneError::Serialization("serialize_value called before serialize_key".to_string())
        })?;
        self.entries
            .insert(key, value.serialize(SceneValueSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::Map(self.entries))
    }
}

struct StructBuilder {
    entries: BTreeMap<String, SceneValue>,
}

impl SerializeStruct for StructBuilder {
    type Ok = SceneValue;
    type Error = SceneError;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.entries
            .insert(key.to_string(), value.serialize(SceneValueSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::Map(self.entries))
    }
}

struct StructVariantBuilder {
    variant: String,
    entries: BTreeMap<String, SceneValue>,
}

impl SerializeStructVariant for StructVariantBuilder {
    type Ok = SceneValue;
    type Error = SceneError;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.entries
            .insert(key.to_string(), value.serialize(SceneValueSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(SceneValue::Enum {
            variant: self.variant,
            value: Box::new(SceneValue::Map(self.entries)),
        })
    }
}

// ---------------------------------------------------------------------------
// Deserializer: &SceneValue -> T
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SceneValueDeserializer<'a> {
    value: &'a SceneValue,
}

impl<'de> SceneValueDeserializer<'de> {
    fn as_i64(self) -> Result<i64, SceneError> {
        match *self.value {
            SceneValue::I64(n) => Ok(n),
            SceneValue::U64(n) => i64::try_from(n).map_err(|_| {
                SceneError::Deserialization(format!("u64 {n} out of range for i64"))
            }),
            ref other => Err(SceneError::Deserialization(format!(
                "expected signed integer, got {other:?}"
            ))),
        }
    }

    fn as_u64(self) -> Result<u64, SceneError> {
        match *self.value {
            SceneValue::U64(n) => Ok(n),
            SceneValue::I64(n) => u64::try_from(n).map_err(|_| {
                SceneError::Deserialization(format!("negative integer {n} out of range for u64"))
            }),
            ref other => Err(SceneError::Deserialization(format!(
                "expected unsigned integer, got {other:?}"
            ))),
        }
    }

    fn as_f64(self) -> Result<f64, SceneError> {
        match *self.value {
            SceneValue::F64(n) => Ok(n),
            SceneValue::I64(n) => Ok(n as f64),
            SceneValue::U64(n) => Ok(n as f64),
            ref other => Err(SceneError::Deserialization(format!(
                "expected floating-point number, got {other:?}"
            ))),
        }
    }
}

impl<'de> Deserializer<'de> for SceneValueDeserializer<'de> {
    type Error = SceneError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            SceneValue::Unit => visitor.visit_unit(),
            SceneValue::Bool(b) => visitor.visit_bool(*b),
            SceneValue::I64(n) => visitor.visit_i64(*n),
            SceneValue::U64(n) => visitor.visit_u64(*n),
            SceneValue::F64(n) => visitor.visit_f64(*n),
            SceneValue::Char(c) => visitor.visit_char(*c),
            SceneValue::String(s) => visitor.visit_str(s),
            SceneValue::Bytes(b) => visitor.visit_bytes(b),
            SceneValue::Option(None) => visitor.visit_none(),
            SceneValue::Option(Some(inner)) => {
                visitor.visit_some(SceneValueDeserializer { value: inner })
            }
            SceneValue::Seq(items) => visitor.visit_seq(SceneSeqAccess {
                iter: items.iter(),
            }),
            SceneValue::Map(entries) => visitor.visit_map(SceneMapAccess {
                iter: entries.iter(),
                pending_value: None,
            }),
            SceneValue::Enum { variant, value } => visitor.visit_enum(SceneEnumAccess {
                variant: variant.as_str(),
                value: value.as_ref(),
            }),
        }
    }

    fn deserialize_bool<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match *self.value {
            SceneValue::Bool(b) => visitor.visit_bool(b),
            ref other => Err(de::Error::custom(format!("expected bool, got {other:?}"))),
        }
    }

    fn deserialize_i8<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let n = self.as_i64()?;
        let v = i8::try_from(n)
            .map_err(|_| SceneError::Deserialization(format!("{n} out of range for i8")))?;
        visitor.visit_i8(v)
    }

    fn deserialize_i16<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let n = self.as_i64()?;
        let v = i16::try_from(n)
            .map_err(|_| SceneError::Deserialization(format!("{n} out of range for i16")))?;
        visitor.visit_i16(v)
    }

    fn deserialize_i32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let n = self.as_i64()?;
        let v = i32::try_from(n)
            .map_err(|_| SceneError::Deserialization(format!("{n} out of range for i32")))?;
        visitor.visit_i32(v)
    }

    fn deserialize_i64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_i64(self.as_i64()?)
    }

    fn deserialize_u8<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let n = self.as_u64()?;
        let v = u8::try_from(n)
            .map_err(|_| SceneError::Deserialization(format!("{n} out of range for u8")))?;
        visitor.visit_u8(v)
    }

    fn deserialize_u16<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let n = self.as_u64()?;
        let v = u16::try_from(n)
            .map_err(|_| SceneError::Deserialization(format!("{n} out of range for u16")))?;
        visitor.visit_u16(v)
    }

    fn deserialize_u32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let n = self.as_u64()?;
        let v = u32::try_from(n)
            .map_err(|_| SceneError::Deserialization(format!("{n} out of range for u32")))?;
        visitor.visit_u32(v)
    }

    fn deserialize_u64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_u64(self.as_u64()?)
    }

    fn deserialize_f32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_f32(self.as_f64()? as f32)
    }

    fn deserialize_f64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_f64(self.as_f64()?)
    }

    fn deserialize_char<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            SceneValue::Char(c) => visitor.visit_char(*c),
            SceneValue::String(s) if s.chars().count() == 1 => {
                visitor.visit_char(s.chars().next().unwrap())
            }
            other => Err(de::Error::custom(format!("expected char, got {other:?}"))),
        }
    }

    fn deserialize_str<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            SceneValue::String(s) => visitor.visit_str(s),
            other => Err(de::Error::custom(format!("expected string, got {other:?}"))),
        }
    }

    fn deserialize_string<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        self.deserialize_str(visitor)
    }

    fn deserialize_bytes<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            SceneValue::Bytes(b) => visitor.visit_bytes(b),
            SceneValue::Seq(items) => visitor.visit_seq(SceneSeqAccess {
                iter: items.iter(),
            }),
            other => Err(de::Error::custom(format!("expected bytes, got {other:?}"))),
        }
    }

    fn deserialize_byte_buf<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        self.deserialize_bytes(visitor)
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            SceneValue::Option(None) | SceneValue::Unit => visitor.visit_none(),
            SceneValue::Option(Some(inner)) => {
                visitor.visit_some(SceneValueDeserializer { value: inner })
            }
            // Ergonomic support for hand-authored RON where `Some(...)` is omitted.
            _ => visitor.visit_some(self),
        }
    }

    fn deserialize_unit<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            SceneValue::Unit => visitor.visit_unit(),
            other => Err(de::Error::custom(format!("expected unit, got {other:?}"))),
        }
    }

    fn deserialize_unit_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.deserialize_unit(visitor)
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            SceneValue::Seq(items) => visitor.visit_seq(SceneSeqAccess {
                iter: items.iter(),
            }),
            other => Err(de::Error::custom(format!("expected seq, got {other:?}"))),
        }
    }

    fn deserialize_tuple<V: Visitor<'de>>(
        self,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.deserialize_seq(visitor)
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.deserialize_seq(visitor)
    }

    fn deserialize_map<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            SceneValue::Map(entries) => visitor.visit_map(SceneMapAccess {
                iter: entries.iter(),
                pending_value: None,
            }),
            other => Err(de::Error::custom(format!("expected map, got {other:?}"))),
        }
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        match self.value {
            SceneValue::Map(entries) => visitor.visit_map(SceneMapAccess {
                iter: entries.iter(),
                pending_value: None,
            }),
            SceneValue::Seq(items) => visitor.visit_seq(SceneSeqAccess {
                iter: items.iter(),
            }),
            other => Err(de::Error::custom(format!("expected struct, got {other:?}"))),
        }
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        match self.value {
            SceneValue::Enum { variant, value } => visitor.visit_enum(SceneEnumAccess {
                variant: variant.as_str(),
                value: value.as_ref(),
            }),
            // Human-readable RON round-trip: unit variants deserialize from String.
            SceneValue::String(variant) => visitor.visit_enum(SceneEnumAccess {
                variant: variant.as_str(),
                value: &SceneValue::Unit,
            }),
            // Human-readable RON round-trip: non-unit variants deserialize from a 1-entry Map.
            SceneValue::Map(entries) if entries.len() == 1 => {
                let (variant, value) = entries.iter().next().unwrap();
                visitor.visit_enum(SceneEnumAccess {
                    variant: variant.as_str(),
                    value,
                })
            }
            other => Err(de::Error::custom(format!("expected enum, got {other:?}"))),
        }
    }

    fn deserialize_identifier<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        self.deserialize_str(visitor)
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_unit()
    }
}

struct SceneSeqAccess<'a> {
    iter: std::slice::Iter<'a, SceneValue>,
}

impl<'de> SeqAccess<'de> for SceneSeqAccess<'de> {
    type Error = SceneError;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, Self::Error> {
        match self.iter.next() {
            Some(value) => seed.deserialize(SceneValueDeserializer { value }).map(Some),
            None => Ok(None),
        }
    }
}

struct SceneMapAccess<'a> {
    iter: std::collections::btree_map::Iter<'a, String, SceneValue>,
    pending_value: Option<&'a SceneValue>,
}

impl<'de> MapAccess<'de> for SceneMapAccess<'de> {
    type Error = SceneError;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Self::Error> {
        match self.iter.next() {
            Some((k, v)) => {
                self.pending_value = Some(v);
                seed.deserialize(IntoDeserializer::<SceneError>::into_deserializer(k.as_str()))
                    .map(Some)
            }
            None => Ok(None),
        }
    }

    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, Self::Error> {
        let value = self.pending_value.take().ok_or_else(|| {
            SceneError::Deserialization(
                "next_value_seed called before next_key_seed".to_string(),
            )
        })?;
        seed.deserialize(SceneValueDeserializer { value })
    }
}

struct SceneEnumAccess<'a> {
    variant: &'a str,
    value: &'a SceneValue,
}

impl<'de> EnumAccess<'de> for SceneEnumAccess<'de> {
    type Error = SceneError;
    type Variant = SceneVariantAccess<'de>;

    fn variant_seed<V: DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> Result<(V::Value, Self::Variant), Self::Error> {
        let variant =
            seed.deserialize(IntoDeserializer::<SceneError>::into_deserializer(self.variant))?;
        Ok((variant, SceneVariantAccess { value: self.value }))
    }
}

struct SceneVariantAccess<'a> {
    value: &'a SceneValue,
}

impl<'de> VariantAccess<'de> for SceneVariantAccess<'de> {
    type Error = SceneError;

    fn unit_variant(self) -> Result<(), Self::Error> {
        match self.value {
            SceneValue::Unit => Ok(()),
            other => Err(de::Error::custom(format!(
                "expected unit variant payload, got {other:?}"
            ))),
        }
    }

    fn newtype_variant_seed<T: DeserializeSeed<'de>>(
        self,
        seed: T,
    ) -> Result<T::Value, Self::Error> {
        seed.deserialize(SceneValueDeserializer { value: self.value })
    }

    fn tuple_variant<V: Visitor<'de>>(
        self,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        SceneValueDeserializer { value: self.value }.deserialize_seq(visitor)
    }

    fn struct_variant<V: Visitor<'de>>(
        self,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        SceneValueDeserializer { value: self.value }.deserialize_struct("", fields, visitor)
    }
}
