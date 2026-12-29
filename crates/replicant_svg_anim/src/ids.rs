//! Stable, strongly-typed rig and animation identifiers.
//!
//! All authored animation clips, slots, skins, and sockets reference these
//! rig-level IDs rather than display labels or ephemeral SVG `node_index` values.

use std::fmt;

use serde::{Deserialize, Serialize};

macro_rules! define_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        pub struct $name(pub u32);

        impl $name {
            #[inline]
            #[must_use]
            pub const fn new(raw: u32) -> Self {
                Self(raw)
            }

            #[inline]
            #[must_use]
            pub const fn raw(self) -> u32 {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}({})", stringify!($name), self.0)
            }
        }
    };
}

define_id!(
    /// Permanent rig-level identifier for a labeled SVG component.
    ComponentId
);

define_id!(
    /// Permanent rig-level identifier for a mutually exclusive visibility slot.
    SlotId
);

define_id!(
    /// Permanent identifier for a variant within an [`crate::SvgSlot`].
    VariantId
);

define_id!(
    /// Permanent rig-level identifier for a deterministic [`crate::SvgSkin`] preset.
    SkinId
);

define_id!(
    /// Permanent rig-level identifier for an attachment [`crate::SvgSocket`].
    SocketId
);

define_id!(
    /// Permanent identifier for an external modular SVG attachment.
    AttachmentId
);

define_id!(
    /// Permanent identifier for an animation clip.
    ClipId
);

define_id!(
    /// Permanent identifier for a state inside an [`crate::SvgAnimGraph`].
    GraphStateId
);
