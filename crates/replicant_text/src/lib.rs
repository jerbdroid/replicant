//! CPU-only font rasterization, glyph atlas packing, and screen-space text layout
//! for the Replicant engine.
//!
//! Produces [`replicant_gfx::ScreenQuad`] batches with zero GPU dependencies so
//! layout, wrapping, clipping, and atlas packing are 100% unit-testable headlessly.

pub mod atlas;
pub mod font;
mod font8x8_data;
pub mod layout;

pub use atlas::{DirtyRect, GlyphAtlas, GlyphEntry};
pub use font::{BitmapFont8x8, FontId, FontRegistry, FontSource, LineMetrics, RasterGlyph};
pub use layout::{Rect, TextBatch, TextLayoutOptions, TextQuadGroup, TextStyle, Wrap};
