//! GPU device, viewport swapchain, and GPU asset registry lifecycle plugin.

use cerberus::ecs::World;
use cerberus::scheduler::TaskPool;
use replicant_app::{App, AppError, IntoSystemConfigs, Plugin, PreUpdateSet, ScheduleLabel};
use replicant_gfx::{
    GraphicsConfig, GraphicsEngine, MaterialRegistry, MeshRegistry, PipelineRegistry, SamplerCache,
    ShaderLibrary, TextureRegistry, VertexLayoutRegistry, ViewportSurface,
};
use replicant_platform::{Platform, PlatformBackendKind};

use crate::runtime::{FrameControl, handle_window_events_system};

/// Initializes [`GraphicsEngine`], optional [`ViewportSurface`], and the core GPU
/// registries (`ShaderLibrary`, `PipelineRegistry`, `VertexLayoutRegistry`,
/// `MaterialRegistry`, `MeshRegistry`, `TextureRegistry`, `SamplerCache`).
///
/// On shutdown (`cleanup`), retires all registries, destroys `ViewportSurface`,
/// waits for GPU idle, and drops `GraphicsEngine` **before**
/// [`WindowPlugin`](crate::plugins::WindowPlugin) destroys the OS window.
#[derive(Debug, Clone, Default)]
pub struct GraphicsPlugin {
    pub config: GraphicsConfig,
    /// Force headless offscreen GPU initialization even if a window is present.
    pub headless: bool,
}

impl GraphicsPlugin {
    /// Creates a headless `GraphicsPlugin` with the given `GraphicsConfig`.
    #[must_use]
    pub fn headless(config: GraphicsConfig) -> Self {
        Self {
            config,
            headless: true,
        }
    }
}

impl Plugin for GraphicsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ShaderLibrary>()
            .init_resource::<PipelineRegistry>()
            .init_resource::<VertexLayoutRegistry>()
            .init_resource::<MaterialRegistry>()
            .init_resource::<MeshRegistry>()
            .init_resource::<TextureRegistry>()
            .init_resource::<SamplerCache>();
    }

    fn finish(&self, app: &mut App) -> Result<(), AppError> {
        let pool = app
            .world()
            .resource::<TaskPool>()
            .cloned()
            .ok_or_else(|| AppError::custom("TaskPool resource missing during GraphicsPlugin::finish"))?;

        let primary_window = app
            .world()
            .resource::<FrameControl>()
            .and_then(|c| c.primary_window);

        let wants_surface = !self.headless
            && primary_window.is_some()
            && app
                .world()
                .non_send_resource::<Platform>()
                .is_some_and(|p| p.backend_kind() != PlatformBackendKind::Headless);

        if wants_surface {
            let win_id = primary_window.expect("checked above");
            let surface_target = app
                .world()
                .non_send_resource::<Platform>()
                .expect("checked above")
                .surface_target(win_id)
                .map_err(|e| AppError::custom(e.to_string()))?;
            let extent = surface_target.physical_extent;

            let (mut engine, viewport) = GraphicsEngine::new_with_surface(
                self.config.clone(),
                &surface_target,
                extent.width,
                extent.height,
            )
            .map_err(|e| AppError::custom(e.to_string()))?;

            engine.set_task_pool(pool);
            app.insert_non_send_resource(engine)
                .insert_non_send_resource(viewport)
                .add_systems(
                    ScheduleLabel::PreUpdate,
                    handle_window_events_system.in_set(PreUpdateSet::WindowEvents),
                );
        } else {
            let mut engine =
                GraphicsEngine::new(self.config.clone()).map_err(|e| AppError::custom(e.to_string()))?;
            engine.set_task_pool(pool);
            app.insert_non_send_resource(engine);
        }

        Ok(())
    }

    fn cleanup(&self, world: &mut World) -> Result<(), AppError> {
        let mut meshes = world.remove_resource::<MeshRegistry>();
        let mut textures = world.remove_resource::<TextureRegistry>();
        let mut samplers = world.remove_resource::<SamplerCache>();
        let mut pipelines = world.remove_resource::<PipelineRegistry>();
        let mut shaders = world.remove_resource::<ShaderLibrary>();
        let viewport = world.remove_non_send_resource::<ViewportSurface>();
        let mut engine = world.remove_non_send_resource::<GraphicsEngine>();

        if let Some(eng) = engine.as_mut() {
            if let Some(m) = meshes.as_mut() {
                let _ = m.retire_all(eng);
            }
            if let Some(t) = textures.as_mut() {
                let _ = t.retire_all(eng);
            }
            if let Some(s) = samplers.as_mut() {
                let _ = s.retire_all(eng);
            }
            if let Some(p) = pipelines.as_mut() {
                let _ = p.invalidate_all(eng);
            }
            if let Some(sh) = shaders.as_mut() {
                let _ = sh.retire_all(eng);
            }
            if let Some(vp) = viewport {
                eng.destroy_viewport_surface(vp)
                    .map_err(|e| AppError::custom(e.to_string()))?;
            }
            eng.wait_idle()
                .map_err(|e| AppError::custom(e.to_string()))?;
        }
        // Drop GraphicsEngine explicitly before WindowPlugin destroys the OS window.
        drop(engine);
        Ok(())
    }
}
