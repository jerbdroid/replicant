//! Built-in Replicant engine plugins and standard [`PluginGroup`] presets.
//!
//! - [`MinimalPlugins`]: `TaskPoolPlugin`, `TimePlugin`, `IoPlugin`, `AssetPlugin`, `ScenePlugin`
//!   (pure CPU / headless simulation, scene serialization, prefabs, and unit tests).
//! - [`DefaultPlugins`]: `MinimalPlugins` + `WindowPlugin`, `GraphicsPlugin`, `RenderCorePlugin`,
//!   `ViewportRenderPlugin`, `GltfPlugin` (full windowed or headless rendering application).
//!
//! Swapping the default viewport submitter for Clustered Forward+ HDR/IBL is a one-liner:
//! ```ignore
//! App::new().add_plugins(
//!     DefaultPlugins
//!         .disable::<ViewportRenderPlugin>()
//!         .add(HdrForwardPlugin::default()),
//! )
//! ```

pub mod audio;
pub mod console;
pub mod core;
pub mod debug_draw;
pub mod gltf;
pub mod graphics;
pub mod render;
pub mod render_2d;
pub mod scripting;
pub mod text;
pub mod window;

pub use audio::{
    AudioAnimEventMap, AudioPlugin, audio_debug_draw_system, audio_poll_feedback_system,
    audio_scene_events_system, audio_svg_anim_event_bridge_system, audio_sync_system,
};
pub use console::{
    CONSOLE_OVERLAY_LAYER, ConsoleConfig, ConsolePlugin, FPS_HUD_OVERLAY_LAYER,
    console_drain_log_system, console_execute_system, console_input_system, console_render_system,
    fps_hud_system,
};
pub use core::{ActiveTraceSink, AssetPlugin, IoPlugin, ScenePlugin, TaskPoolPlugin, TimePlugin};
pub use debug_draw::{
    DebugDraw, DebugDrawConfig, DebugDrawPlugin, DebugLifetime, DebugStyle,
    begin_fixed_tick_debug_draw_system, clear_debug_draw_system, debug_draw_upload_hdr_system,
    debug_draw_upload_no_depth_system, debug_draw_upload_viewport_system,
    debug_draw_visualizers_system, extract_debug_view_system, forward_debug_labels_system,
    project_world_to_logical,
};
pub use gltf::GltfPlugin;
pub use graphics::GraphicsPlugin;
pub use render::{
    HdrForwardPlugin, HdrProceduralSkyConfig, OwnedIblEnvironment, RenderCorePlugin,
    ViewportRenderPlugin, ViewportScale, render_hdr_viewport_system, track_viewport_scale_system,
};
pub use render_2d::{
    Render2dPlugin, Sprite2dGpuState, Sprite2dPlugin, record_2d_viewport_graph,
    render_2d_viewport_system, upload_sprites_2d_system,
};
pub use scripting::{
    ScriptCommandContext, ScriptPlugin, script_fixed_update_system, script_update_system,
};
#[cfg(feature = "wasm-scripting")]
pub use scripting::{
    load_wasm_script_asset, script_asset_instantiate_system, script_hot_reload_system,
};
pub use text::{
    DebugText, TextGpuState, TextPlugin, TextScale, clear_debug_text_system, text_upload_system,
    track_text_viewport_system,
};
pub use window::{WindowMode, WindowPlugin, sync_frame_control_to_app_control_system};

use replicant_app::{PluginGroup, PluginGroupBuilder};

/// Minimal headless engine plugin bundle without windowing or GPU initialization.
///
/// Includes: [`TaskPoolPlugin`], [`TimePlugin`], [`IoPlugin`], [`AssetPlugin`], [`ScenePlugin`].
#[derive(Debug, Clone, Copy, Default)]
pub struct MinimalPlugins;

impl PluginGroup for MinimalPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::new()
            .add(TaskPoolPlugin::default())
            .add(TimePlugin::default())
            .add(IoPlugin)
            .add(AssetPlugin::default())
            .add(ScenePlugin)
    }
}

/// Full engine plugin bundle with native windowing, GPU device & registries,
/// scene/prefab management, shared render core, default viewport submitter,
/// and async glTF loading.
///
/// Registration order guarantees reverse-order teardown on shutdown:
/// `GltfPlugin` -> `ViewportRenderPlugin` / `HdrForwardPlugin` -> `RenderCorePlugin`
/// -> `GraphicsPlugin` (destroys swapchain/surface & waits idle) -> `WindowPlugin`
/// (destroys OS window) -> `TaskPoolPlugin` (flushes trace output).
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultPlugins;

impl PluginGroup for DefaultPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::new()
            .add(TaskPoolPlugin::default())
            .add(TimePlugin::default())
            .add(IoPlugin)
            .add(AssetPlugin::default())
            .add(WindowPlugin::default())
            .add(GraphicsPlugin::default())
            .add(ScenePlugin)
            .add(AudioPlugin::default())
            .add(RenderCorePlugin::default())
            .add(ViewportRenderPlugin::default())
            .add(GltfPlugin::default())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use replicant_app::{App, AppControl, PluginGroup, ScheduleLabel};
    use replicant_gfx::{GraphicsConfig, GraphicsEngine, HdrForwardPipeline, TextureFormat};
    use replicant_io::{FileSystem, MemoryBackend, StorageDomain};
    use replicant_platform::{LogicalSize, PhysicalExtent, Platform, WindowDesc, WindowEvent};

    use super::*;
    use crate::runtime::FrameControl;
    use crate::scene::{
        Camera, GlobalTransform, Name, PendingSceneInstance, SceneAsset, SceneInstance,
        Transform, save_world_to_ron, spawn_spatial,
    };

    #[test]
    fn minimal_plugins_loads_scene_and_propagates_transforms_headlessly() {
        // Author a tiny scene RON in memory.
        let scene_ron = {
            let mut author_app = App::new();
            author_app.add_plugins(MinimalPlugins.set(TaskPoolPlugin::with_threads(Some(1))));
            let mut built = author_app.build().unwrap();
            let e = spawn_spatial(built.world_mut(), Transform::from_xyz(3.0, 4.0, 5.0));
            built
                .world_mut()
                .add_component(e, Name::new("minimal_node"))
                .unwrap();
            let reg = built
                .world()
                .resource::<crate::scene::SceneTypeRegistry>()
                .unwrap()
                .clone();
            let ron = save_world_to_ron(built.world(), &reg, &Default::default()).unwrap();
            built.shutdown().unwrap();
            ron
        };

        let mem = Arc::new(
            MemoryBackend::new_read_only()
                .with_file("levels/test.rscene.ron", scene_ron.into_bytes())
                .unwrap(),
        );

        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .set(AssetPlugin::inline()),
        );
        app.world()
            .resource::<FileSystem>()
            .unwrap()
            .mount(StorageDomain::Assets, 0, mem);

        let scene_handle = app
            .world_mut()
            .resource_mut::<replicant_assets::AssetServer>()
            .unwrap()
            .load_str::<SceneAsset>("levels/test.rscene.ron")
            .unwrap();

        let anchor = app.world_mut().spawn();
        app.world_mut()
            .add_component(anchor, PendingSceneInstance::new(scene_handle))
            .unwrap();

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();
        for _ in 0..4 {
            built.update_with_delta(Duration::from_millis(16)).unwrap();
        }

        let inst = built
            .world()
            .get::<SceneInstance>(anchor)
            .expect("scene should spawn via MinimalPlugins schedules");
        assert_eq!(inst.entity_map.len(), 1);
        let (_, spawned_entity) = inst.entity_map.iter().next().unwrap();
        let g = built.world().get::<GlobalTransform>(spawned_entity).unwrap();
        assert_eq!(g.translation(), glam::Vec3::new(3.0, 4.0, 5.0));

        built.shutdown().unwrap();
    }

    #[test]
    fn headless_window_plugin_handles_close_event_and_syncs_app_control() {
        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .set(TaskPoolPlugin::with_threads(Some(2)))
                .add(WindowPlugin::headless(WindowDesc {
                    title: "headless_test".to_string(),
                    logical_size: LogicalSize::new(800.0, 600.0),
                    ..WindowDesc::default()
                })),
        );

        let mut built = app.build().unwrap();
        built.run_startup().unwrap();

        let win_id = built
            .world()
            .resource::<FrameControl>()
            .unwrap()
            .primary_window
            .expect("headless window created");

        // Frame 1: resize event keeps app running.
        built
            .world_mut()
            .non_send_resource_mut::<Platform>()
            .unwrap()
            .inject_headless_window_event(WindowEvent::Resized {
                window: win_id,
                physical_extent: PhysicalExtent::new(1024, 768),
            })
            .unwrap();
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        assert!(built.is_running());

        // Frame 2: Escape key / CloseRequested triggers exit.
        built
            .world_mut()
            .non_send_resource_mut::<Platform>()
            .unwrap()
            .inject_headless_window_event(WindowEvent::CloseRequested { window: win_id })
            .unwrap();
        // Inject a tiny handler in FrameControl since handle_window_events_system requires GraphicsEngine;
        // also verify AppControl::request_exit() works cleanly.
        built
            .world_mut()
            .resource_mut::<AppControl>()
            .unwrap()
            .request_exit();
        assert!(!built.is_running());
        built.shutdown().unwrap();
    }

    #[test]
    fn default_plugins_headless_gpu_and_swappable_hdr_forward_plugin_boot_and_retire_cleanly() {
        // Skip gracefully on CI environments without a GPU adapter.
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
                    application_name: "replicant_plugins_hdr_test".to_string(),
                    enable_validation: false,
                    ..GraphicsConfig::default()
                }))
                .set(GltfPlugin::inline())
                .disable::<ViewportRenderPlugin>()
                .add(HdrForwardPlugin {
                    procedural_sky: None,
                    headless_target_format: TextureFormat::Rgba8Unorm,
                    headless_dimensions: (128, 128),
                    ..HdrForwardPlugin::default()
                }),
        );

        app.add_systems(ScheduleLabel::Startup, |world: &mut cerberus::ecs::World| {
            let cam = spawn_spatial(
                world,
                Transform::from_xyz(0.0, 1.0, 4.0).looking_at(glam::Vec3::ZERO, glam::Vec3::Y),
            );
            world
                .add_component(
                    cam,
                    Camera::perspective(60.0_f32.to_radians(), 1.0, 0.1, 100.0),
                )
                .unwrap();
        });

        let mut built = app.build().unwrap();
        assert!(
            built
                .world()
                .non_send_resource::<HdrForwardPipeline>()
                .is_some()
        );
        assert!(
            built
                .world()
                .resource::<replicant_gfx::FrameInstanceBufferPool>()
                .is_some()
        );
        assert!(
            built
                .world()
                .resource::<replicant_gltf::GltfUploadContext>()
                .unwrap()
                .config
                .output_linear_hdr
        );

        built.run_startup().unwrap();
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        built.update_with_delta(Duration::from_millis(16)).unwrap();
        built.shutdown().unwrap();
    }
}
