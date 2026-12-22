use crate::PlatformBackendKind;
use crate::error::{PlatformError, PlatformResult};
use crate::event::{InputEvent, PlatformEvents, PumpStatus, WindowEvent};
use crate::window::{CursorMode, PhysicalExtent, SurfaceTarget, WindowDesc, WindowId};

struct HeadlessSlot {
    generation: u32,
    open: bool,
    title: String,
    extent: PhysicalExtent,
    scale_factor: f64,
    cursor_mode: CursorMode,
}

/// Deterministic offscreen platform backend for CI, headless servers, and unit testing.
#[derive(Default)]
pub struct HeadlessPlatform {
    windows: Vec<HeadlessSlot>,
    free_slots: Vec<u32>,
    queued_window_events: Vec<WindowEvent>,
    queued_input_events: Vec<InputEvent>,
    exit_requested: Option<i32>,
}

impl HeadlessPlatform {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn create_window(&mut self, desc: &WindowDesc) -> PlatformResult<WindowId> {
        let scale_factor = 1.0;
        let extent = desc.logical_size.to_physical(scale_factor);
        let id = if let Some(index) = self.free_slots.pop() {
            let slot = &mut self.windows[index as usize];
            slot.open = true;
            slot.title = desc.title.clone();
            slot.extent = extent;
            slot.scale_factor = scale_factor;
            slot.cursor_mode = CursorMode::Normal;
            WindowId::new(index, slot.generation)
        } else {
            let index = self.windows.len() as u32;
            let generation = 1;
            self.windows.push(HeadlessSlot {
                generation,
                open: true,
                title: desc.title.clone(),
                extent,
                scale_factor,
                cursor_mode: CursorMode::Normal,
            });
            WindowId::new(index, generation)
        };

        self.queued_window_events.push(WindowEvent::Created {
            window: id,
            physical_extent: extent,
            scale_factor,
        });
        Ok(id)
    }

    fn slot(&self, id: WindowId) -> PlatformResult<&HeadlessSlot> {
        let slot = self
            .windows
            .get(id.index() as usize)
            .ok_or(PlatformError::InvalidWindowId)?;
        if slot.generation != id.generation() {
            return Err(PlatformError::InvalidWindowId);
        }
        if !slot.open {
            return Err(PlatformError::WindowAlreadyClosed);
        }
        Ok(slot)
    }

    fn slot_mut(&mut self, id: WindowId) -> PlatformResult<&mut HeadlessSlot> {
        let slot = self
            .windows
            .get_mut(id.index() as usize)
            .ok_or(PlatformError::InvalidWindowId)?;
        if slot.generation != id.generation() {
            return Err(PlatformError::InvalidWindowId);
        }
        if !slot.open {
            return Err(PlatformError::WindowAlreadyClosed);
        }
        Ok(slot)
    }

    pub fn destroy_window(&mut self, id: WindowId) -> PlatformResult<()> {
        let slot = self
            .windows
            .get_mut(id.index() as usize)
            .ok_or(PlatformError::InvalidWindowId)?;
        if slot.generation != id.generation() {
            return Err(PlatformError::InvalidWindowId);
        }
        if !slot.open {
            return Err(PlatformError::WindowAlreadyClosed);
        }
        slot.open = false;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free_slots.push(id.index());
        self.queued_window_events
            .push(WindowEvent::Destroyed { window: id });
        Ok(())
    }

    pub fn active_window_count(&self) -> usize {
        self.windows.iter().filter(|s| s.open).count()
    }

    pub fn set_window_title(&mut self, id: WindowId, title: &str) -> PlatformResult<()> {
        self.slot_mut(id)?.title = title.to_string();
        Ok(())
    }

    pub fn set_cursor_mode(&mut self, id: WindowId, mode: CursorMode) -> PlatformResult<()> {
        self.slot_mut(id)?.cursor_mode = mode;
        Ok(())
    }

    pub fn window_extent(&self, id: WindowId) -> PlatformResult<PhysicalExtent> {
        Ok(self.slot(id)?.extent)
    }

    pub fn window_scale_factor(&self, id: WindowId) -> PlatformResult<f64> {
        Ok(self.slot(id)?.scale_factor)
    }

    pub fn surface_target(&self, _id: WindowId) -> PlatformResult<SurfaceTarget<'_>> {
        Err(PlatformError::BackendNotImplemented {
            backend: PlatformBackendKind::Headless,
            detail: "headless windows do not own an OS presentation surface",
        })
    }

    pub fn inject_window_resize(
        &mut self,
        id: WindowId,
        new_extent: PhysicalExtent,
    ) -> PlatformResult<()> {
        self.slot_mut(id)?.extent = new_extent;
        self.queued_window_events.push(WindowEvent::Resized {
            window: id,
            physical_extent: new_extent,
        });
        Ok(())
    }

    pub fn inject_window_event(&mut self, event: WindowEvent) {
        self.queued_window_events.push(event);
    }

    pub fn inject_input_event(&mut self, event: InputEvent) {
        self.queued_input_events.push(event);
    }

    pub fn request_exit(&mut self, exit_code: i32) {
        self.exit_requested = Some(exit_code);
    }

    pub fn set_gamepad_rumble(
        &mut self,
        _gamepad_id: u32,
        _low_frequency: f32,
        _high_frequency: f32,
    ) -> PlatformResult<()> {
        Ok(())
    }

    pub fn pump_events(&mut self, out_events: &mut PlatformEvents) -> PumpStatus {
        if let Some(exit_code) = self.exit_requested {
            return PumpStatus::ExitRequested { exit_code };
        }
        let count = self.queued_window_events.len() + self.queued_input_events.len();
        out_events
            .window_events
            .append(&mut self.queued_window_events);
        out_events
            .input_events
            .append(&mut self.queued_input_events);
        PumpStatus::Running {
            events_dispatched: count,
        }
    }
}
