//! Undo/Redo command pattern for editor scene mutations.

pub mod duplicate;
pub mod scene_ops;

use std::any::Any;

use cerberus::ecs::World;

pub use duplicate::{
    DuplicateOptions, DuplicateSubtreeCommand, ExternalEntityRefPolicy, PrefabDuplicatePolicy,
};
pub use scene_ops::{
    DeleteEntityCommand, EntityPreset, RecenterOriginCommand, ReparentEntityCommand,
    ResizeSpriteCommand, SetAmbientLight2dCommand, SetCamera2dCommand, SetComponentCommand,
    SetComponentValueCommand, SetNameCommand, SetPointLight2dCommand, SetSortOrder2dCommand,
    SetSpriteCommand, SetTransformCommand, SpawnEntityCommand, SpawnPrefabCommand,
};

/// Reversible mutation applied to the editor's ECS [`World`].
pub trait EditorCommand: Send {
    /// Human-readable label shown in toolbar/menu undo/redo tooltips.
    fn description(&self) -> &str;

    /// Applies (or re-applies) the command to `world`.
    fn apply(&mut self, world: &mut World) -> Result<(), String>;

    /// Reverts the command on `world`.
    fn undo(&mut self, world: &mut World) -> Result<(), String>;

    /// Downcast helper used by [`Self::try_merge`].
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// Optionally absorbs a consecutive command of the same kind (e.g. repeated transform nudges
    /// on the same entity) so they collapse into a single undo entry.
    fn try_merge(&mut self, _newer: &mut dyn EditorCommand) -> bool {
        false
    }
}

/// Bounded Undo/Redo history stack tracking unsaved scene dirty state.
pub struct UndoStack {
    undo_stack: Vec<Box<dyn EditorCommand>>,
    redo_stack: Vec<Box<dyn EditorCommand>>,
    max_depth: usize,
    dirty: bool,
    merging_enabled: bool,
}

impl Default for UndoStack {
    fn default() -> Self {
        Self::new(200)
    }
}

impl UndoStack {
    #[must_use]
    pub fn new(max_depth: usize) -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            max_depth: max_depth.max(1),
            dirty: false,
            merging_enabled: true,
        }
    }

    /// Applies `cmd` to `world` and records it on the undo stack.
    pub fn execute(
        &mut self,
        mut cmd: Box<dyn EditorCommand>,
        world: &mut World,
    ) -> Result<(), String> {
        cmd.apply(world)?;
        self.redo_stack.clear();
        self.dirty = true;

        if self.merging_enabled
            && let Some(top) = self.undo_stack.last_mut()
            && top.try_merge(cmd.as_mut())
        {
            return Ok(());
        }

        if self.undo_stack.len() >= self.max_depth {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(cmd);
        Ok(())
    }

    /// Records a command that has already been applied to `world` onto the undo stack.
    pub fn push_applied(&mut self, cmd: Box<dyn EditorCommand>) {
        self.redo_stack.clear();
        self.dirty = true;
        if self.undo_stack.len() >= self.max_depth {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(cmd);
    }

    /// Reverts the most recent command, moving it onto the redo stack.
    pub fn undo(&mut self, world: &mut World) -> Result<Option<String>, String> {
        let Some(mut cmd) = self.undo_stack.pop() else {
            return Ok(None);
        };
        let label = cmd.description().to_string();
        if let Err(err) = cmd.undo(world) {
            self.undo_stack.push(cmd);
            return Err(err);
        }
        self.redo_stack.push(cmd);
        self.dirty = true;
        Ok(Some(label))
    }

    /// Re-applies the most recently undone command.
    pub fn redo(&mut self, world: &mut World) -> Result<Option<String>, String> {
        let Some(mut cmd) = self.redo_stack.pop() else {
            return Ok(None);
        };
        let label = cmd.description().to_string();
        if let Err(err) = cmd.apply(world) {
            self.redo_stack.push(cmd);
            return Err(err);
        }
        self.undo_stack.push(cmd);
        self.dirty = true;
        Ok(Some(label))
    }

    /// Breaks command coalescing so the next edit starts a fresh undo entry.
    pub fn break_merge(&mut self) {
        self.merging_enabled = false;
        self.merging_enabled = true;
    }

    #[inline]
    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    #[must_use]
    pub fn undo_description(&self) -> Option<&str> {
        self.undo_stack.last().map(|c| c.description())
    }

    #[must_use]
    pub fn redo_description(&self) -> Option<&str> {
        self.redo_stack.last().map(|c| c.description())
    }

    #[inline]
    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn mark_saved(&mut self) {
        self.dirty = false;
    }

    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.dirty = false;
    }
}
