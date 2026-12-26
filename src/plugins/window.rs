//! Native/headless windowing, input state, and event pumping plugin.

use cerberus::ecs::World;
use cerberus::scheduler::{Res, ResMut};
use replicant_app::{
    App, AppControl, AppError, IntoSystemConfigs, Plugin, PreUpdateSet, RenderSet, ScheduleLabel,
};
use replicant_platform::{
    ActionMap, InputBinding, InputEvent, InputState, KeyCode, LogicalSize, Platform,
    PlatformEvents, WindowDesc, WindowEvent,
};

use crate::input_map::ActiveActionMap;
use crate::runtime::{
    FrameControl, check_quit_action_system, pump_platform_events_system,
};

/// Platform backend mode for [`WindowPlugin`].
#[derive(Debug, Clone)]
pub enum WindowMode {
    /// Open a native OS window (`Win32` / `AppKit` / `Wayland`).
    Native(WindowDesc),
    /// Use the deterministic in-memory headless platform backend (ideal for tests).
    Headless(WindowDesc),
    /// Do not create a platform or window (input/action resources remain available).
    Disabled,
}

impl Default for WindowMode {
    fn default() -> Self {
        Self::Native(WindowDesc {
            title: "Replicant Engine".to_string(),
            logical_size: LogicalSize::new(1280.0, 720.0),
            resizable: true,
            decorated: true,
            visible: true,
            ..WindowDesc::default()
        })
    }
}

/// Manages OS window creation, input/action maps, event pumping, and ordered
/// window teardown (guaranteed to run *after* [`GraphicsPlugin`](crate::plugins::GraphicsPlugin)
/// destroys swapchain/surface resources).
#[derive(Debug, Clone)]
pub struct WindowPlugin {
    pub mode: WindowMode,
    /// Optional presented-frame limit (mirrors into both `FrameControl` and `AppControl`).
    pub max_frames: Option<u64>,
    /// Bind `Escape` to the `"quit"` action automatically (default: `true`).
    pub bind_escape_quit: bool,
}

impl Default for WindowPlugin {
    fn default() -> Self {
        Self {
            mode: WindowMode::default(),
            max_frames: None,
            bind_escape_quit: true,
        }
    }
}

impl WindowPlugin {
    /// Creates a native `WindowPlugin` with the given window title.
    #[must_use]
    pub fn with_title(title: impl Into<String>) -> Self {
        let mut plugin = Self::default();
        if let WindowMode::Native(desc) = &mut plugin.mode {
            desc.title = title.into();
        }
        plugin
    }

    /// Creates a deterministic headless-platform `WindowPlugin` for testing.
    #[must_use]
    pub fn headless(desc: WindowDesc) -> Self {
        Self {
            mode: WindowMode::Headless(desc),
            max_frames: None,
            bind_escape_quit: true,
        }
    }

    /// Creates a disabled `WindowPlugin` (no OS window or platform handle).
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            mode: WindowMode::Disabled,
            max_frames: None,
            bind_escape_quit: false,
        }
    }
}

/// Synchronizes [`FrameControl`] exit/limit flags into [`AppControl`] so
/// `pump_platform_events_system`, `handle_window_events_system`,
/// `check_quit_action_system`, and viewport presentation cleanly drive `App`'s loop.
pub fn sync_frame_control_to_app_control_system(
    frame: Res<FrameControl>,
    mut control: ResMut<AppControl>,
) {
    if !frame.should_continue() {
        control.request_exit();
    }
}

impl Plugin for WindowPlugin {
    fn build(&self, app: &mut App) {
        app.add_event::<WindowEvent>()
            .add_event::<InputEvent>()
            .init_resource::<InputState>()
            .init_resource::<ActionMap>()
            .init_resource::<PlatformEvents>()
            .init_resource::<FrameControl>();

        if let Some(limit) = self.max_frames {
            if let Some(frame) = app.world_mut().resource_mut::<FrameControl>() {
                frame.max_frames = Some(limit);
            }
            if let Some(control) = app.world_mut().resource_mut::<AppControl>() {
                control.max_frames = Some(limit);
            }
        }

        app.init_resource::<ActiveActionMap>();

        if self.bind_escape_quit {
            if let Some(actions) = app.world_mut().resource_mut::<ActionMap>() {
                actions.bind_action("quit", InputBinding::Key(KeyCode::Escape));
            }
            if let Some(active) = app.world_mut().resource_mut::<ActiveActionMap>() {
                active.bind_engine_default_action("quit", InputBinding::Key(KeyCode::Escape));
            }
        }
    }

    fn finish(&self, app: &mut App) -> Result<(), AppError> {
        let (mut platform, desc) = match &self.mode {
            WindowMode::Native(desc) => (
                Platform::new_native().map_err(|e| AppError::custom(e.to_string()))?,
                desc,
            ),
            WindowMode::Headless(desc) => (Platform::new_headless(), desc),
            WindowMode::Disabled => return Ok(()),
        };

        let window_id = platform
            .create_window(desc)
            .map_err(|e| AppError::custom(e.to_string()))?;

        app.insert_non_send_resource(platform);
        if let Some(frame) = app.world_mut().resource_mut::<FrameControl>() {
            frame.primary_window = Some(window_id);
            frame.running = true;
        }

        app.add_systems(
            ScheduleLabel::PreUpdate,
            (
                pump_platform_events_system.in_set(PreUpdateSet::PlatformPump),
                check_quit_action_system.in_set(PreUpdateSet::Input),
                sync_frame_control_to_app_control_system.after(PreUpdateSet::Input),
            ),
        )
        .add_systems(
            ScheduleLabel::Render,
            sync_frame_control_to_app_control_system.after(RenderSet::Submit),
        );

        Ok(())
    }

    fn cleanup(&self, world: &mut World) -> Result<(), AppError> {
        let primary_window = world
            .resource::<FrameControl>()
            .and_then(|c| c.primary_window);
        let mut platform = world.remove_non_send_resource::<Platform>();
        if let (Some(plat), Some(win_id)) = (platform.as_mut(), primary_window) {
            plat.destroy_window(win_id)
                .map_err(|e| AppError::custom(e.to_string()))?;
        }
        Ok(())
    }
}
