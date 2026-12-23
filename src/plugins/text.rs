//! Screen-space text rendering plugin (`TextPlugin`) and immediate-mode [`DebugText`] API.
//!
//! Opt-in plugin that layers on top of [`RenderCorePlugin`](crate::plugins::RenderCorePlugin)
//! via [`FrameOverlay`](replicant_gfx::FrameOverlay). Works with both
//! [`ViewportRenderPlugin`](crate::plugins::ViewportRenderPlugin) and
//! [`HdrForwardPlugin`](crate::plugins::HdrForwardPlugin), as well as CPU-only headless
//! apps (where `DebugText` layout still runs without creating GPU resources).

use cerberus::ecs::World;
use cerberus::events::EventReader;
use cerberus::scheduler::{NonSendMut, Res, ResMut};
use glam::Vec2;
use replicant_app::{App, AppError, IntoSystemConfigs, Plugin, PreUpdateSet, RenderSet, ScheduleLabel};
use replicant_gfx::{
    BindlessTextureIndex, BufferTextureCopy, FrameOverlay, GraphicsEngine, QuadBatch,
    ResourceState, RhiError, ScreenQuadRenderer, TextureDesc, TextureDimension, TextureFormat,
    TextureId, TextureUsage, ViewportSurface,
};
use replicant_platform::WindowEvent;
use replicant_text::{
    FontRegistry, GlyphAtlas, Rect, TextBatch, TextLayoutOptions, TextStyle,
};

/// Tracks the primary window's physical extent and DPI scale factor for screen-space text.
#[derive(Debug, Clone, Copy)]
pub struct TextScale {
    pub scale_factor: f32,
    pub viewport_physical: (u32, u32),
}

impl Default for TextScale {
    fn default() -> Self {
        Self {
            scale_factor: 1.0,
            viewport_physical: (1280, 720),
        }
    }
}

impl TextScale {
    #[inline]
    #[must_use]
    pub fn viewport_logical(&self) -> Vec2 {
        let s = self.scale_factor.max(0.25);
        Vec2::new(
            self.viewport_physical.0 as f32 / s,
            self.viewport_physical.1 as f32 / s,
        )
    }
}

/// Immediate-mode screen-space text and rectangle builder resource.
///
/// Any system can call `debug_text.print((x, y), "...")` during `Update` or
/// `PostUpdate`. Batches are uploaded to GPU during `RenderSet::Upload` and
/// cleared automatically after submission each frame.
pub struct DebugText {
    fonts: FontRegistry,
    atlas: GlyphAtlas,
    batch: TextBatch,
    pub default_style: TextStyle,
    scale_factor: f32,
}

impl Default for DebugText {
    fn default() -> Self {
        Self::new(16.0, 512, 2048)
    }
}

impl DebugText {
    #[must_use]
    pub fn new(default_size: f32, initial_atlas_size: u32, max_atlas_size: u32) -> Self {
        Self {
            fonts: FontRegistry::new(),
            atlas: GlyphAtlas::new(initial_atlas_size, max_atlas_size),
            batch: TextBatch::new(),
            default_style: TextStyle {
                size_px: default_size,
                ..TextStyle::default()
            },
            scale_factor: 1.0,
        }
    }

    /// Prints `text` at logical pixel position `pos` using [`Self::default_style`].
    pub fn print(&mut self, pos: impl Into<Vec2>, text: impl AsRef<str>) -> Rect {
        let style = self.default_style;
        self.print_styled(pos, text, &style)
    }

    /// Prints `text` at logical pixel position `pos` with an override sRGB RGBA8 `color`.
    pub fn print_colored(
        &mut self,
        pos: impl Into<Vec2>,
        text: impl AsRef<str>,
        color: [u8; 4],
    ) -> Rect {
        let mut style = self.default_style;
        style.color = color;
        self.print_styled(pos, text, &style)
    }

    /// Prints `text` at logical pixel position `pos` with an explicit [`TextStyle`].
    pub fn print_styled(
        &mut self,
        pos: impl Into<Vec2>,
        text: impl AsRef<str>,
        style: &TextStyle,
    ) -> Rect {
        self.print_with_options(pos, text, style, &TextLayoutOptions::default())
    }

    /// Prints `text` with full layout/wrapping/clipping options.
    pub fn print_with_options(
        &mut self,
        pos: impl Into<Vec2>,
        text: impl AsRef<str>,
        style: &TextStyle,
        opts: &TextLayoutOptions,
    ) -> Rect {
        self.batch.text(
            &self.fonts,
            &mut self.atlas,
            pos.into(),
            text.as_ref(),
            style,
            opts,
            self.scale_factor,
        )
    }

    /// Draws a solid-color rectangle in logical pixel coordinates.
    pub fn rect(&mut self, rect: Rect, color: [u8; 4]) {
        self.batch.rect(rect, color, self.scale_factor);
    }

    /// Measures `text` in logical pixels without mutating the atlas.
    #[must_use]
    pub fn measure(&self, text: &str, style: &TextStyle, opts: &TextLayoutOptions) -> Vec2 {
        TextBatch::measure(&self.fonts, text, style, opts)
    }

    pub fn push_layer(&mut self, layer: u32) {
        self.batch.push_layer(layer);
    }

    pub fn pop_layer(&mut self) {
        self.batch.pop_layer();
    }

    pub fn push_clip(&mut self, rect: Rect) {
        self.batch.push_clip(rect);
    }

    pub fn pop_clip(&mut self) {
        self.batch.pop_clip();
    }

    #[inline]
    #[must_use]
    pub fn fonts(&self) -> &FontRegistry {
        &self.fonts
    }

    #[inline]
    pub fn fonts_mut(&mut self) -> &mut FontRegistry {
        &mut self.fonts
    }

    #[inline]
    #[must_use]
    pub fn atlas(&self) -> &GlyphAtlas {
        &self.atlas
    }

    #[inline]
    #[must_use]
    pub fn batch(&self) -> &TextBatch {
        &self.batch
    }

    #[inline]
    #[must_use]
    pub fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    pub fn clear(&mut self) {
        self.batch.clear();
    }
}

/// Non-send GPU state owned by [`TextPlugin`] when a [`GraphicsEngine`] is present.
pub struct TextGpuState {
    renderer: ScreenQuadRenderer,
    atlas_texture: TextureId,
    atlas_bindless: BindlessTextureIndex,
    atlas_generation: u64,
    upload_scratch: Vec<u8>,
}

impl TextGpuState {
    fn create_atlas_texture(
        engine: &mut GraphicsEngine,
        atlas: &GlyphAtlas,
    ) -> Result<(TextureId, BindlessTextureIndex), RhiError> {
        let (w, h) = atlas.dimensions();
        let tex = engine.create_texture_with_data(
            TextureDesc {
                label: Some("replicant_text_glyph_atlas".to_string()),
                width: w,
                height: h,
                depth_or_array_layers: 1,
                mip_levels: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                dimension: TextureDimension::D2,
            },
            atlas.rgba_pixels(),
            false,
        )?;
        let bindless = engine
            .texture_bindless_index(tex)?
            .unwrap_or(BindlessTextureIndex::INVALID);
        Ok((tex, bindless))
    }

    fn new(
        engine: &mut GraphicsEngine,
        target_format: TextureFormat,
        atlas: &mut GlyphAtlas,
    ) -> Result<Self, RhiError> {
        let renderer = ScreenQuadRenderer::new(engine, target_format)?;
        let (atlas_texture, atlas_bindless) = Self::create_atlas_texture(engine, atlas)?;
        let atlas_generation = atlas.generation();
        atlas.mark_clean();
        Ok(Self {
            renderer,
            atlas_texture,
            atlas_bindless,
            atlas_generation,
            upload_scratch: Vec::new(),
        })
    }

    fn sync_atlas(
        &mut self,
        engine: &mut GraphicsEngine,
        atlas: &mut GlyphAtlas,
    ) -> Result<(), RhiError> {
        if atlas.generation() != self.atlas_generation {
            let (new_tex, new_bindless) = Self::create_atlas_texture(engine, atlas)?;
            let old_tex = std::mem::replace(&mut self.atlas_texture, new_tex);
            self.atlas_bindless = new_bindless;
            self.atlas_generation = atlas.generation();
            engine.retire_texture(old_tex)?;
            atlas.mark_clean();
            return Ok(());
        }

        if atlas.needs_full_upload() {
            let (w, h) = atlas.dimensions();
            let region = BufferTextureCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
                texture_offset: [0, 0, 0],
                texture_extent: [w, h, 1],
            };
            engine.upload_texture_region(
                self.atlas_texture,
                region,
                atlas.rgba_pixels(),
                ResourceState::ShaderRead,
                ResourceState::ShaderRead,
            )?;
            atlas.mark_clean();
            return Ok(());
        }

        if !atlas.dirty_rects().is_empty() {
            let rects: Vec<_> = atlas.dirty_rects().to_vec();
            for rect in rects {
                if rect.width == 0 || rect.height == 0 {
                    continue;
                }
                atlas.extract_rgba_region(rect, &mut self.upload_scratch);
                let region = BufferTextureCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                    texture_offset: [rect.x, rect.y, 0],
                    texture_extent: [rect.width, rect.height, 1],
                };
                engine.upload_texture_region(
                    self.atlas_texture,
                    region,
                    &self.upload_scratch,
                    ResourceState::ShaderRead,
                    ResourceState::ShaderRead,
                )?;
            }
            atlas.mark_clean();
        }

        Ok(())
    }

    fn retire(self, engine: &mut GraphicsEngine) -> Result<(), RhiError> {
        engine.retire_texture(self.atlas_texture)?;
        self.renderer.retire(engine)
    }
}

/// Updates [`TextScale`] and [`DebugText::scale_factor`] from window lifecycle events.
pub fn track_text_viewport_system(
    mut events: EventReader<WindowEvent>,
    mut scale: ResMut<TextScale>,
    mut debug_text: ResMut<DebugText>,
) {
    for ev in events.read() {
        match *ev {
            WindowEvent::Created {
                physical_extent,
                scale_factor,
                ..
            } => {
                scale.viewport_physical = (
                    physical_extent.width.max(1),
                    physical_extent.height.max(1),
                );
                scale.scale_factor = (scale_factor as f32).max(0.25);
            }
            WindowEvent::Resized {
                physical_extent, ..
            } => {
                if physical_extent.width > 0 && physical_extent.height > 0 {
                    scale.viewport_physical = (physical_extent.width, physical_extent.height);
                }
            }
            WindowEvent::ScaleFactorChanged {
                scale_factor,
                physical_extent,
                ..
            } => {
                scale.scale_factor = (scale_factor as f32).max(0.25);
                if physical_extent.width > 0 && physical_extent.height > 0 {
                    scale.viewport_physical = (physical_extent.width, physical_extent.height);
                }
            }
            _ => {}
        }
    }
    debug_text.scale_factor = scale.scale_factor;
}

/// Synchronizes dirty glyph atlas rectangles and uploads [`DebugText`] quads into
/// [`FrameOverlay`] during `RenderSet::Upload`.
pub fn text_upload_system(
    mut engine: NonSendMut<GraphicsEngine>,
    mut gpu: NonSendMut<TextGpuState>,
    mut debug_text: ResMut<DebugText>,
    scale: Res<TextScale>,
    mut overlay: ResMut<FrameOverlay>,
) -> Result<(), RhiError> {
    if debug_text.batch.is_empty() {
        return Ok(());
    }

    gpu.sync_atlas(&mut engine, &mut debug_text.atlas)?;

    let atlas_idx = gpu.atlas_bindless;
    let batches: Vec<QuadBatch<'_>> = debug_text
        .batch
        .groups()
        .iter()
        .map(|g| QuadBatch {
            quads: &g.quads,
            atlas_texture: g.uses_atlas.then_some(atlas_idx),
            filter: g.filter,
            scissor: g.scissor,
            sort_key: g.sort_key,
        })
        .collect();

    gpu.renderer
        .upload_and_emit(&mut engine, scale.viewport_physical, &batches, &mut overlay)
}

/// Clears [`DebugText`] after upload each frame while preserving allocated capacity.
pub fn clear_debug_text_system(mut debug_text: ResMut<DebugText>) {
    debug_text.clear();
}

/// Opt-in plugin providing immediate-mode screen-space text and rectangle rendering.
#[derive(Debug, Clone)]
pub struct TextPlugin {
    /// Default logical font size in pixels for [`DebugText::print`].
    pub default_size: f32,
    /// Initial square glyph atlas resolution in texels (power of two).
    pub initial_atlas_size: u32,
    /// Maximum square glyph atlas resolution in texels (power of two).
    pub max_atlas_size: u32,
    /// Target color format used when running headless with a GPU but no [`ViewportSurface`].
    pub headless_target_format: TextureFormat,
}

impl Default for TextPlugin {
    fn default() -> Self {
        Self {
            default_size: 16.0,
            initial_atlas_size: 512,
            max_atlas_size: 2048,
            headless_target_format: TextureFormat::Rgba8Unorm,
        }
    }
}

impl Plugin for TextPlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<TextScale>() {
            app.init_resource::<TextScale>();
        }
        if !app.world().contains_resource::<DebugText>() {
            app.insert_resource(DebugText::new(
                self.default_size,
                self.initial_atlas_size,
                self.max_atlas_size,
            ));
        }
        if !app.world().contains_resource::<FrameOverlay>() {
            app.init_resource::<FrameOverlay>();
        }
    }

    fn finish(&self, app: &mut App) -> Result<(), AppError> {
        if app.world().contains_resource::<cerberus::events::Events<WindowEvent>>() {
            app.add_systems(
                ScheduleLabel::PreUpdate,
                track_text_viewport_system.in_set(PreUpdateSet::WindowEvents),
            );
        }

        // Seed initial viewport dimensions from ViewportSurface if already created.
        let surface_info = app
            .world()
            .non_send_resource::<ViewportSurface>()
            .map(|vp| (vp.format(), vp.dimensions()));

        if let Some((_, dims)) = surface_info
            && let Some(scale) = app.world_mut().resource_mut::<TextScale>()
            && dims.0 > 0
            && dims.1 > 0
        {
            scale.viewport_physical = dims;
        }

        let has_engine = app
            .world()
            .non_send_resource::<GraphicsEngine>()
            .is_some();

        if has_engine {
            let target_format = surface_info
                .map(|(fmt, _)| fmt)
                .unwrap_or(self.headless_target_format);

            let gpu_state = {
                let mut debug_text = app
                    .world_mut()
                    .remove_resource::<DebugText>()
                    .expect("inserted in TextPlugin::build");
                let res = {
                    let engine = app
                        .world_mut()
                        .non_send_resource_mut::<GraphicsEngine>()
                        .expect("checked above");
                    TextGpuState::new(engine, target_format, &mut debug_text.atlas)
                };
                app.insert_resource(debug_text);
                res.map_err(|e| AppError::custom(e.to_string()))?
            };

            app.insert_non_send_resource(gpu_state).add_systems(
                ScheduleLabel::Render,
                text_upload_system.in_set(RenderSet::Upload),
            );
        }

        app.add_systems(
            ScheduleLabel::Render,
            clear_debug_text_system.in_set(RenderSet::Submit),
        );

        Ok(())
    }

    fn cleanup(&self, world: &mut World) -> Result<(), AppError> {
        let gpu = world.remove_non_send_resource::<TextGpuState>();
        if let (Some(state), Some(engine)) =
            (gpu, world.non_send_resource_mut::<GraphicsEngine>())
        {
            let _ = state.retire(engine);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use replicant_app::{App, PluginGroup, ScheduleLabel};
    use replicant_gfx::{GraphicsConfig, GraphicsEngine};

    use super::*;
    use crate::plugins::{DefaultPlugins, GraphicsPlugin, TaskPoolPlugin, WindowPlugin};

    #[test]
    fn text_plugin_boots_uploads_and_retires_cleanly_on_headless_gpu() {
        if GraphicsEngine::new(GraphicsConfig {
            application_name: "probe".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        })
        .is_err()
        {
            return;
        }

        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(WindowPlugin::disabled())
                .set(GraphicsPlugin::headless(GraphicsConfig {
                    application_name: "replicant_text_plugin_test".to_string(),
                    enable_validation: false,
                    ..GraphicsConfig::default()
                }))
                .add(TextPlugin::default()),
        );

        app.add_systems(ScheduleLabel::Update, |mut text: ResMut<DebugText>| {
            text.rect(Rect::new(4.0, 4.0, 200.0, 32.0), [0, 0, 0, 180]);
            text.print((8.0, 8.0), "Hello Replicant!");
        });

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        assert!(
            !built.world().resource::<FrameOverlay>().unwrap().is_empty(),
            "text_upload_system should emit overlay packets"
        );
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        built.shutdown().unwrap();
    }
}
