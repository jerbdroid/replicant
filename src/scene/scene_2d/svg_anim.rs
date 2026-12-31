//! ECS integration for Replicant's 2D SVG Animation Engine (Phase 3).
//!
//! Provides:
//! - Pure-CPU [`Asset`] / [`AssetLoader`] wrappers for `.svgrig.ron` ([`SvgRig`]) and
//!   `.svganim.ron` ([`SvgClip`]).
//! - ECS components: [`SvgRigInstance`], [`SvgAnimator`], [`SvgAnimClock`], and
//!   [`SvgSocketAttachment`].
//! - Cerberus [`SvgAnimSet`] systems scheduled in `ScheduleLabel::PostUpdate` after
//!   `PostUpdateSet::AssetCommit` / `PostUpdateSet::SceneSpawn` and before
//!   `PostUpdateSet::TransformPropagate`:
//!   1. `resolve_svg_rig_bindings_system` (generation-keyed hot-reload rebinding)
//!   2. `advance_and_evaluate_svg_anim_system` (shared clocks, multi-layer pose evaluation)
//!   3. `dispatch_svg_anim_events_system` (publishes deterministic [`SvgAnimEventQueue`])
//!   4. `resolve_svg_sockets_and_sync_system` (dirty-tracked `SvgNodeOverrides` sync +
//!      parent-local socket `Transform` updates before `TransformPropagate`)
//! - Host-side command applier [`apply_script_svg_anim_command`] for `replicant_script_sdk`.

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};

use cerberus::ecs::{Entity, QueryView, StaleEntityError, World};
use cerberus::scheduler::{Res, ResMut};
use glam::{Affine2, Mat2, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use replicant_app::{
    App, IntoSystemConfigs, IntoSystemSetConfigs, Plugin, PostUpdateSet, ScheduleLabel, SystemSet,
    Time,
};
use replicant_assets::{
    Asset, AssetError, AssetId, AssetLoader, AssetServer, GpuUploadContext, Handle, LoadContext,
    LoadedDependencies, SvgAsset,
};
use replicant_gfx::{AssetEpoch, Color};
use replicant_script_sdk::{ScriptSvgAnimCommand, ScriptSvgAnimEvent};
use replicant_svg::SvgRect;
use replicant_svg_anim::{
    AttachmentVisibilityPolicy, COMPILED_MAGIC, ClipId, ComponentId, DiscreteSwitchPolicy,
    EventFilter, FiredAnimEvent, LayerBlendMode, RgbaColor, SkinId, SlotId, SocketId, SvgAnimClip,
    SvgAnimGraph, SvgAnimLayer, SvgGraphController, SvgPoseEvaluator, SvgRigAsset,
    SvgRigRuntimeState, Transform2D, VariantId, apply_pose_to_runtime_state,
    compose_local_animation_transform, decode_compiled_clip, decode_compiled_graph,
    decode_compiled_rig, validate_rig,
};

use crate::collision::Collider2d;
use crate::scene::hierarchy::{Parent, set_parent, spawn_spatial};
use crate::scene::manager::{SceneMember, entity_is_simulating};
use crate::scene::transform::Transform;
use super::lighting_2d::LightOccluder2d;
use super::sprite::Sprite;
use super::svg::{Svg2d, SvgAspectMode, SvgBoundsMode, SvgNodeOverride, SvgNodeOverrides};

// ---------------------------------------------------------------------------
// Managed Pure-CPU Assets (.svgrig.ron & .svganim.ron)
// ---------------------------------------------------------------------------

/// Managed [`Asset`] wrapper for an immutable authored [`SvgRigAsset`].
#[derive(Debug, Clone, PartialEq)]
pub struct SvgRig(pub SvgRigAsset);

impl Deref for SvgRig {
    type Target = SvgRigAsset;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for SvgRig {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Asset for SvgRig {
    type Decoded = Self;

    fn upload_gpu(
        decoded: Self::Decoded,
        _existing: Option<&mut Self>,
        _ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError> {
        Ok(decoded)
    }
}

/// Async off-main-thread `.svgrig.ron` / `.svgrig.postcard` [`AssetLoader`].
#[derive(Debug, Clone, Default)]
pub struct SvgRigLoader;

impl AssetLoader for SvgRigLoader {
    type Asset = SvgRig;

    fn extensions(&self) -> &[&str] {
        &["svgrig.ron", "svgrig.postcard"]
    }

    fn decode(
        &self,
        bytes: &[u8],
        _deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<SvgRig, AssetError> {
        let is_compiled = bytes.starts_with(&COMPILED_MAGIC)
            || ctx
                .uri()
                .path
                .as_str()
                .to_ascii_lowercase()
                .ends_with(".svgrig.postcard");
        let rig = if is_compiled {
            decode_compiled_rig(bytes)
                .map_err(|err| AssetError::Decode(format!("{}: {err}", ctx.uri())))?
                .rig
        } else {
            let text = std::str::from_utf8(bytes).map_err(|err| {
                AssetError::Decode(format!("invalid UTF-8 in {}: {err}", ctx.uri()))
            })?;
            SvgRigAsset::from_ron_str(text)
                .map_err(|err| AssetError::Decode(format!("{}: {err}", ctx.uri())))?
        };
        let diags = validate_rig(&rig);
        for d in &diags {
            log::warn!("SvgRig validation diagnostic in {}: {d:?}", ctx.uri());
        }
        Ok(SvgRig(rig))
    }
}

/// Managed [`Asset`] wrapper for an immutable authored [`SvgAnimClip`].
#[derive(Debug, Clone, PartialEq)]
pub struct SvgClip(pub SvgAnimClip);

impl Deref for SvgClip {
    type Target = SvgAnimClip;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for SvgClip {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Asset for SvgClip {
    type Decoded = Self;

    fn upload_gpu(
        decoded: Self::Decoded,
        _existing: Option<&mut Self>,
        _ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError> {
        Ok(decoded)
    }
}

/// Async off-main-thread `.svganim.ron` / `.svganim.postcard` [`AssetLoader`].
#[derive(Debug, Clone, Default)]
pub struct SvgClipLoader;

impl AssetLoader for SvgClipLoader {
    type Asset = SvgClip;

    fn extensions(&self) -> &[&str] {
        &["svganim.ron", "svganim.postcard"]
    }

    fn decode(
        &self,
        bytes: &[u8],
        _deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<SvgClip, AssetError> {
        let is_compiled = bytes.starts_with(&COMPILED_MAGIC)
            || ctx
                .uri()
                .path
                .as_str()
                .to_ascii_lowercase()
                .ends_with(".svganim.postcard");
        let clip = if is_compiled {
            decode_compiled_clip(bytes)
                .map_err(|err| AssetError::Decode(format!("{}: {err}", ctx.uri())))?
                .clip
        } else {
            let text = std::str::from_utf8(bytes).map_err(|err| {
                AssetError::Decode(format!("invalid UTF-8 in {}: {err}", ctx.uri()))
            })?;
            SvgAnimClip::from_ron_str(text)
                .map_err(|err| AssetError::Decode(format!("{}: {err}", ctx.uri())))?
        };
        Ok(SvgClip(clip))
    }
}

/// Managed [`Asset`] wrapper for an immutable authored [`SvgAnimGraph`].
#[derive(Debug, Clone, PartialEq)]
pub struct SvgGraph(pub SvgAnimGraph);

impl Deref for SvgGraph {
    type Target = SvgAnimGraph;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for SvgGraph {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Asset for SvgGraph {
    type Decoded = Self;

    fn upload_gpu(
        decoded: Self::Decoded,
        _existing: Option<&mut Self>,
        _ctx: &mut GpuUploadContext<'_>,
    ) -> Result<Self, AssetError> {
        Ok(decoded)
    }
}

/// Async off-main-thread `.svggraph.ron` / `.svggraph.postcard` [`AssetLoader`].
#[derive(Debug, Clone, Default)]
pub struct SvgGraphLoader;

impl AssetLoader for SvgGraphLoader {
    type Asset = SvgGraph;

    fn extensions(&self) -> &[&str] {
        &["svggraph.ron", "svggraph.postcard"]
    }

    fn decode(
        &self,
        bytes: &[u8],
        _deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<SvgGraph, AssetError> {
        let is_compiled = bytes.starts_with(&COMPILED_MAGIC)
            || ctx
                .uri()
                .path
                .as_str()
                .to_ascii_lowercase()
                .ends_with(".svggraph.postcard");
        let graph = if is_compiled {
            decode_compiled_graph(bytes)
                .map_err(|err| AssetError::Decode(format!("{}: {err}", ctx.uri())))?
                .graph
        } else {
            let text = std::str::from_utf8(bytes).map_err(|err| {
                AssetError::Decode(format!("invalid UTF-8 in {}: {err}", ctx.uri()))
            })?;
            SvgAnimGraph::from_ron_str(text)
                .map_err(|err| AssetError::Decode(format!("{}: {err}", ctx.uri())))?
        };
        Ok(SvgGraph(graph))
    }
}

// ---------------------------------------------------------------------------
// Cerberus SystemSet & Telemetry Resources
// ---------------------------------------------------------------------------

/// Cerberus system sets for 2D SVG animation inside `ScheduleLabel::PostUpdate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SvgAnimSet {
    /// Rebuilds per-entity `ResolvedRigCache` when `SvgAsset::generation()` or handle changes.
    ResolveBindings,
    /// Advances animation clocks, samples clips, blends layers, and evaluates `SvgPose`.
    AdvanceAndEvaluate,
    /// Publishes deterministic gameplay events into [`SvgAnimEventQueue`].
    DispatchEvents,
    /// Writes parent-local socket `Transform`s (before `TransformPropagate`) and dirty-tracked
    /// `SvgNodeOverrides`.
    ResolveSocketsAndSync,
}

impl SystemSet for SvgAnimSet {}

/// Dispatched gameplay event tagged with the originating ECS [`Entity`].
#[derive(Debug, Clone, PartialEq)]
pub struct DispatchedSvgAnimEvent {
    pub entity: Entity,
    pub event: FiredAnimEvent,
}

impl DispatchedSvgAnimEvent {
    /// Converts into a guest-facing [`ScriptSvgAnimEvent`] for Wasm/native scripts.
    #[must_use]
    pub fn to_script_event(&self) -> ScriptSvgAnimEvent {
        let packed = ((self.entity.generation() as u64) << 32) | (self.entity.index() as u64);
        ScriptSvgAnimEvent {
            entity: replicant_script_sdk::ScriptEntity(packed),
            clip_id: self.event.clip.raw(),
            time: self.event.time,
            name: self.event.name.clone(),
            payload: self.event.payload.clone(),
            layer_index: self.event.layer_index,
        }
    }
}

/// Per-frame queue of deterministic gameplay animation events produced by [`SvgAnimSet::DispatchEvents`].
#[derive(Debug, Default)]
pub struct SvgAnimEventQueue {
    pub events: Vec<DispatchedSvgAnimEvent>,
}

impl SvgAnimEventQueue {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.events.clear();
    }
}

/// Per-frame pre-allocated cache of resolved parent-local socket transforms populated by
/// [`sync_svg_node_overrides_system`] and consumed by [`apply_svg_socket_attachments_system`].
#[derive(Debug, Default)]
pub struct SvgSocketTransformCache {
    pub entries: HashMap<(Entity, SocketId), (Affine2, bool, bool)>,
}

/// Per-frame telemetry for 2D SVG animation systems.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SvgAnimStats {
    pub active_rigs: u32,
    pub binding_rebuilds: u32,
    pub evaluated_animators: u32,
    pub dispatched_events: u32,
    pub synced_overrides: u32,
    pub synced_sockets: u32,
}

// ---------------------------------------------------------------------------
// ECS Components
// ---------------------------------------------------------------------------

/// Optional shared animation clock component so multiple attached rigs (e.g. body, weapon, face)
/// can advance in lockstep without sharing the same clip or animation graph.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SvgAnimClock {
    pub speed: f32,
    pub paused: bool,
}

impl Default for SvgAnimClock {
    fn default() -> Self {
        Self {
            speed: 1.0,
            paused: false,
        }
    }
}

/// Per-entity runtime rig instance bound to an [`SvgRig`] asset (or inline [`SvgRigAsset`]).
#[derive(Debug, Clone)]
pub struct SvgRigInstance {
    /// Handle to a managed [`SvgRig`] asset, if loaded via `AssetServer`.
    pub rig: Option<Handle<SvgRig>>,
    /// Optional inline [`SvgRigAsset`] (useful for procedural rigs and headless tests).
    pub inline_rig: Option<SvgRigAsset>,
    /// Default skin applied when the rig initializes (persisted in scenes).
    pub default_skin: Option<SkinId>,
    /// Default slot variant overrides applied when the rig initializes (persisted in scenes).
    pub default_slot_overrides: Vec<(SlotId, Option<VariantId>)>,
    /// Pre-allocated per-entity runtime state (skins, slots, visibility, binding cache).
    pub state: SvgRigRuntimeState,
    initialized: bool,
    last_svg_id: Option<AssetId<SvgAsset>>,
    last_rig_id: Option<AssetId<SvgRig>>,
    last_rig_epoch: Option<AssetEpoch>,
}

impl Default for SvgRigInstance {
    fn default() -> Self {
        Self {
            rig: None,
            inline_rig: None,
            default_skin: None,
            default_slot_overrides: Vec::new(),
            state: SvgRigRuntimeState::new(&SvgRigAsset::new("", "")),
            initialized: false,
            last_svg_id: None,
            last_rig_id: None,
            last_rig_epoch: None,
        }
    }
}

impl SvgRigInstance {
    /// Creates an instance backed by a managed [`Handle<SvgRig>`].
    #[must_use]
    pub fn from_handle(rig: Handle<SvgRig>) -> Self {
        let rig_id = rig.id();
        Self {
            rig: Some(rig),
            inline_rig: None,
            default_skin: None,
            default_slot_overrides: Vec::new(),
            state: SvgRigRuntimeState::new(&SvgRigAsset::new("", "")),
            initialized: false,
            last_svg_id: None,
            last_rig_id: Some(rig_id),
            last_rig_epoch: None,
        }
    }

    /// Creates an instance backed by an inline [`SvgRigAsset`], pre-allocating buffers immediately.
    #[must_use]
    pub fn from_inline(rig: SvgRigAsset) -> Self {
        let state = SvgRigRuntimeState::new(&rig);
        Self {
            rig: None,
            inline_rig: Some(rig),
            default_skin: None,
            default_slot_overrides: Vec::new(),
            state,
            initialized: true,
            last_svg_id: None,
            last_rig_id: None,
            last_rig_epoch: None,
        }
    }

    /// Applies [`Self::default_skin`] and [`Self::default_slot_overrides`] to [`Self::state`].
    pub fn apply_defaults(&mut self, rig: &SvgRigAsset) {
        self.state.apply_skin_and_clear_overrides(rig, self.default_skin);
        for &(slot_id, variant) in &self.default_slot_overrides {
            self.state
                .set_slot_runtime_override(rig, slot_id, Some(variant));
        }
    }

    /// Marks the runtime state as needing re-initialization on the next sync tick.
    pub fn reset_initialization(&mut self) {
        self.initialized = false;
        self.state.invalidate_bindings();
    }

    pub(crate) fn ensure_initialized(&mut self, rig: &SvgRigAsset) {
        if !self.initialized {
            self.state = SvgRigRuntimeState::new(rig);
            self.apply_defaults(rig);
            self.initialized = true;
        }
    }
}

/// Per-entity multi-layer SVG animation player & evaluator.
#[derive(Debug, Clone)]
pub struct SvgAnimator {
    /// Managed clip handles keyed by [`ClipId`].
    pub clip_handles: HashMap<ClipId, Handle<SvgClip>>,
    /// Inline clips keyed by [`ClipId`] (for procedural clips or headless tests).
    pub inline_clips: HashMap<ClipId, SvgAnimClip>,
    /// Optional managed state-machine graph asset (`.svggraph.ron` / `.svggraph.postcard`).
    pub graph: Option<Handle<SvgGraph>>,
    /// Optional inline state-machine graph.
    pub inline_graph: Option<SvgAnimGraph>,
    /// Runtime state-machine controller instantiated lazily from `graph` or `inline_graph`.
    pub graph_controller: Option<SvgGraphController>,
    /// Priority-ordered animation layers (higher index = higher priority).
    pub layers: Vec<SvgAnimLayer>,
    /// Pre-allocated steady-state zero-allocation pose evaluator.
    pub evaluator: SvgPoseEvaluator,
    /// Optional entity carrying an [`SvgAnimClock`] to synchronize playback speed/pause.
    pub clock_source: Option<Entity>,
    pub speed: f32,
    pub paused: bool,
    /// When `true`, advances playback even in non-simulating scenes (for Editor Inspector preview).
    pub preview_playing: bool,
    last_graph_id: Option<AssetId<SvgGraph>>,
    last_graph_epoch: Option<AssetEpoch>,
    last_rig_epoch: Option<AssetEpoch>,
    last_clip_epochs: HashMap<ClipId, AssetEpoch>,
}

impl Default for SvgAnimator {
    fn default() -> Self {
        Self::new()
    }
}

impl SvgAnimator {
    #[must_use]
    pub fn new() -> Self {
        Self {
            clip_handles: HashMap::new(),
            inline_clips: HashMap::new(),
            graph: None,
            inline_graph: None,
            graph_controller: None,
            layers: vec![SvgAnimLayer::new("Base", LayerBlendMode::Override)],
            evaluator: SvgPoseEvaluator::default(),
            clock_source: None,
            speed: 1.0,
            paused: false,
            preview_playing: false,
            last_graph_id: None,
            last_graph_epoch: None,
            last_rig_epoch: None,
            last_clip_epochs: HashMap::new(),
        }
    }

    pub fn register_clip_handle(&mut self, id: ClipId, handle: Handle<SvgClip>) {
        self.clip_handles.insert(id, handle);
        self.last_clip_epochs.remove(&id);
    }

    pub fn register_inline_clip(&mut self, clip: SvgAnimClip) {
        self.inline_clips.insert(clip.id, clip);
    }

    /// Assigns or clears the managed [`SvgGraph`] asset, resetting the runtime controller.
    pub fn set_graph(&mut self, handle: Option<Handle<SvgGraph>>) {
        self.last_graph_id = handle.as_ref().map(Handle::id);
        self.last_graph_epoch = None;
        self.graph = handle;
        self.graph_controller = None;
    }

    /// Assigns or clears an inline [`SvgAnimGraph`], updating the runtime controller.
    pub fn set_inline_graph(&mut self, graph: Option<SvgAnimGraph>) {
        self.graph_controller = graph.as_ref().map(SvgGraphController::new);
        self.inline_graph = graph;
    }

    /// Resets playback time to 0 on all layers (and resets graph controller state).
    pub fn reset_playback(&mut self) {
        for layer in &mut self.layers {
            if let Some(ref mut pb) = layer.playback {
                pb.time = 0.0;
                pb.completed = false;
            }
            layer.transition = None;
        }
        self.graph_controller = self.inline_graph.as_ref().map(SvgGraphController::new);
    }

    /// Seeks the base layer (or graph base layer) to `time` seconds.
    pub fn seek_base_layer(&mut self, time: f32) {
        let clamped = time.max(0.0);
        if let Some(ref mut ctrl) = self.graph_controller {
            if let Some(layer) = ctrl.layers.first_mut()
                && let Some(ref mut pb) = layer.playback
            {
                pb.time = clamped;
                pb.completed = false;
            }
        } else if let Some(layer) = self.layers.first_mut()
            && let Some(ref mut pb) = layer.playback
        {
            pb.time = clamped;
            pb.completed = false;
        }
    }

    /// Starts playing `clip` on `layer_idx` (creating intermediate override layers if needed).
    pub fn play_on_layer(&mut self, layer_idx: usize, clip: ClipId, looping: bool) {
        while self.layers.len() <= layer_idx {
            let idx = self.layers.len();
            self.layers
                .push(SvgAnimLayer::new(format!("Layer{idx}"), LayerBlendMode::Override));
        }
        self.layers[layer_idx].play(clip, looping);
    }

    /// Starts playing `clip` on the base layer (index 0).
    pub fn play(&mut self, clip: ClipId, looping: bool) {
        self.play_on_layer(0, clip, looping);
    }

    /// Smoothly cross-fades `layer_idx` from the current evaluated pose into `clip`.
    pub fn cross_fade_on_layer(
        &mut self,
        layer_idx: usize,
        clip: ClipId,
        looping: bool,
        duration: f32,
    ) {
        while self.layers.len() <= layer_idx {
            let idx = self.layers.len();
            self.layers
                .push(SvgAnimLayer::new(format!("Layer{idx}"), LayerBlendMode::Override));
        }
        let snapshot = self.evaluator.final_pose().clone();
        self.layers[layer_idx].cross_fade_from_pose(
            &snapshot,
            clip,
            looping,
            duration,
            DiscreteSwitchPolicy::AtMidpoint,
            EventFilter::DominantOnly,
        );
    }

    #[must_use]
    pub fn with_clock_source(mut self, clock_entity: Entity) -> Self {
        self.clock_source = Some(clock_entity);
        self
    }
}

/// Attaches a child entity (with its own independent [`Svg2d`] / [`SvgRigInstance`] / [`SvgAnimator`])
/// to a named [`SocketId`] on its [`Parent`] entity's SVG rig.
///
/// Socket transforms are written to this entity's **local** [`Transform`] before
/// `PostUpdateSet::TransformPropagate` so Replicant's standard hierarchy propagation computes
/// `GlobalTransform` once without world-to-local roundtrips.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SvgSocketAttachment {
    pub socket_id: SocketId,
    #[serde(default)]
    pub local_offset: Transform2D,
    #[serde(default)]
    pub visibility_policy: AttachmentVisibilityPolicy,
}

impl SvgSocketAttachment {
    #[must_use]
    pub const fn new(socket_id: SocketId) -> Self {
        Self {
            socket_id,
            local_offset: Transform2D::IDENTITY,
            visibility_policy: AttachmentVisibilityPolicy::FollowSocket,
        }
    }

    #[must_use]
    pub const fn with_local_offset(mut self, offset: Transform2D) -> Self {
        self.local_offset = offset;
        self
    }

    #[must_use]
    pub const fn with_visibility_policy(mut self, policy: AttachmentVisibilityPolicy) -> Self {
        self.visibility_policy = policy;
        self
    }
}

// ---------------------------------------------------------------------------
// Helper Math: SVG-to-Parent-Local Affine & Affine2 -> 3D Transform
// ---------------------------------------------------------------------------

#[inline]
fn rgba_to_gfx_color(c: RgbaColor) -> Color {
    Color::from_rgba_f32(c.to_array())
}

/// Computes the 2D affine mapping from SVG document coordinates (Y-down) to the entity's
/// **local** 2D space (Y-up), matching `compute_svg_to_world_affine` without `entity_world`.
#[must_use]
pub fn compute_svg_to_local_affine(svg: &Svg2d, asset: &SvgAsset) -> Affine2 {
    let src: SvgRect = match svg.bounds_mode {
        SvgBoundsMode::ViewBox => {
            if !asset.view_box.is_empty() {
                asset.view_box
            } else {
                asset.content_bounds
            }
        }
        SvgBoundsMode::Content => {
            if !asset.content_bounds.is_empty() {
                asset.content_bounds
            } else {
                asset.view_box
            }
        }
    };

    let src_size = src.size().max(Vec2::splat(1e-5));
    let (scale, extra_offset) = if let Some(req) = svg.size {
        let req = req.max(Vec2::splat(1e-5));
        match svg.aspect_mode {
            SvgAspectMode::Stretch => (req / src_size, Vec2::ZERO),
            SvgAspectMode::Preserve => {
                let s = (req.x / src_size.x).min(req.y / src_size.y);
                let fitted = src_size * s;
                let center_pad = (req - fitted) * 0.5;
                (Vec2::splat(s), center_pad)
            }
        }
    } else {
        let s = svg.units_per_svg_unit.max(1e-6);
        (Vec2::splat(s), Vec2::ZERO)
    };

    let dst_box = svg.size.unwrap_or(src_size * scale);

    let (sx, tx) = if svg.flip_x {
        (
            -scale.x,
            extra_offset.x + src.max.x * scale.x - svg.anchor.x * dst_box.x,
        )
    } else {
        (
            scale.x,
            extra_offset.x - src.min.x * scale.x - svg.anchor.x * dst_box.x,
        )
    };

    let (sy, ty) = if svg.flip_y {
        (
            scale.y,
            extra_offset.y - src.min.y * scale.y - svg.anchor.y * dst_box.y,
        )
    } else {
        (
            -scale.y,
            extra_offset.y + src.max.y * scale.y - svg.anchor.y * dst_box.y,
        )
    };

    Affine2::from_mat2_translation(
        Mat2::from_cols(Vec2::new(sx, 0.0), Vec2::new(0.0, sy)),
        Vec2::new(tx, ty),
    )
}

/// Decomposes a 2D affine transform into a 3D [`Transform`] (preserving existing Z translation).
fn affine2_to_local_transform(a: Affine2, preserve_z: f32) -> Transform {
    let x_axis = a.matrix2.x_axis;
    let y_axis = a.matrix2.y_axis;
    let sx = x_axis.length();
    let det = a.matrix2.determinant();
    let sy = if det < 0.0 {
        -y_axis.length()
    } else {
        y_axis.length()
    };
    let angle = if sx > 1e-6 {
        x_axis.y.atan2(x_axis.x)
    } else {
        0.0
    };
    Transform {
        translation: Vec3::new(a.translation.x, a.translation.y, preserve_z),
        rotation: Quat::from_rotation_z(angle),
        scale: Vec3::new(sx, sy, 1.0),
    }
}

/// Evaluates the accumulated document-space transform and visibility of `target_node_index`
/// by walking its ancestor chain in `SvgDocument::nodes`.
fn resolve_node_doc_transform_and_visibility(
    asset: &SvgAsset,
    overrides: Option<&SvgNodeOverrides>,
    target_node_index: u32,
) -> (Affine2, bool) {
    let nodes = &asset.document.nodes;
    let mut chain = Vec::with_capacity(8);
    let mut cur = Some(target_node_index);
    while let Some(idx) = cur {
        chain.push(idx);
        cur = nodes.get(idx as usize).and_then(|n| n.parent);
    }
    chain.reverse();

    let mut eff_tf = Affine2::IDENTITY;
    let mut eff_vis = true;
    for idx in chain {
        let node = &nodes[idx as usize];
        let ov = overrides
            .and_then(|o| o.overrides.iter().find(|e| e.node_index == idx));
        let local_delta = ov.map_or(Affine2::IDENTITY, |o| o.transform);
        eff_tf *= local_delta;
        eff_vis = eff_vis && node.visible && ov.map_or(true, |o| o.visible);
    }
    (eff_tf, eff_vis)
}

// ---------------------------------------------------------------------------
// Cerberus Schedule Systems
// ---------------------------------------------------------------------------

fn apply_rig_defaults(
    rig: &SvgRigAsset,
    default_skin: Option<SkinId>,
    default_slot_overrides: &[(SlotId, Option<VariantId>)],
    state: &mut SvgRigRuntimeState,
) {
    state.apply_skin_and_clear_overrides(rig, default_skin);
    for &(slot_id, variant) in default_slot_overrides {
        state.set_slot_runtime_override(rig, slot_id, Some(variant));
    }
}

fn svg_view_from_sprite(sprite: &Sprite) -> Svg2d {
    Svg2d {
        asset: sprite.svg.clone(),
        size: sprite.custom_size,
        units_per_svg_unit: sprite.svg_units_per_svg_unit,
        aspect_mode: sprite.svg_aspect_mode,
        bounds_mode: sprite.svg_bounds_mode,
        anchor: sprite.anchor,
        color: sprite.color,
        flip_x: sprite.flip_x,
        flip_y: sprite.flip_y,
        blend: sprite.blend,
        hard_edges: sprite.hard_edges,
        aa_fringe_px: sprite.svg_aa_fringe_px,
        light_layers: sprite.light_layers,
        unlit: sprite.light_layers == 0,
        visible: sprite.visible,
    }
}

/// Step 1 (`SvgAnimSet::ResolveBindings`): rebuilds each [`SvgRigInstance`]'s
/// `ResolvedRigCache` whenever its [`SvgAsset::generation()`] or handle changes,
/// preserving playback state, skins, and runtime overrides across hot reloads.
pub fn resolve_svg_rig_bindings_system(
    mut rigs: QueryView<(Option<&Svg2d>, Option<&Sprite>, &mut SvgRigInstance)>,
    assets: Res<AssetServer>,
    mut stats: ResMut<SvgAnimStats>,
) {
    *stats = SvgAnimStats::default();

    for (_, (svgs, sprites, instances)) in rigs.iter_slices_mut() {
        for i in 0..instances.len() {
            let inst = &mut instances[i];

            let current_rig_id = inst.rig.as_ref().map(Handle::id);
            let current_rig_epoch = current_rig_id.and_then(|id| assets.epoch::<SvgRig>(id));
            if inst.last_rig_id != current_rig_id || inst.last_rig_epoch != current_rig_epoch {
                inst.last_rig_id = current_rig_id;
                inst.last_rig_epoch = current_rig_epoch;
                inst.initialized = false;
                inst.state.invalidate_bindings();
            }

            let svg_handle = svgs
                .as_ref()
                .and_then(|s| s[i].asset.as_ref())
                .or_else(|| sprites.as_ref().and_then(|sp| sp[i].svg.as_ref()));
            let Some(svg_handle) = svg_handle else {
                continue;
            };
            let svg_id = svg_handle.id();
            if inst.last_svg_id != Some(svg_id) {
                inst.last_svg_id = Some(svg_id);
                inst.state.invalidate_bindings();
            }

            let Some(svg_asset) = assets.get::<SvgAsset>(svg_id) else {
                continue;
            };

            // Borrow rig definition cleanly (inline or from AssetServer).
            let rig_ref: Option<&SvgRigAsset> = if let Some(ref inline) = inst.inline_rig {
                Some(inline)
            } else if let Some(ref h) = inst.rig {
                assets.get::<SvgRig>(h.id()).map(|r| &r.0)
            } else {
                None
            };
            let Some(rig_asset) = rig_ref else {
                continue;
            };

            if !inst.initialized {
                inst.state = SvgRigRuntimeState::new(rig_asset);
                apply_rig_defaults(
                    rig_asset,
                    inst.default_skin,
                    &inst.default_slot_overrides,
                    &mut inst.state,
                );
                inst.initialized = true;
            }

            stats.active_rigs += 1;
            if inst.state.sync_svg_generation(
                rig_asset,
                &svg_asset.document,
                svg_asset.generation(),
            ) {
                stats.binding_rebuilds += 1;
            }
        }
    }
}

/// Step 2 (`SvgAnimSet::AdvanceAndEvaluate`): advances animation clocks (honoring optional
/// shared [`SvgAnimClock`] entities), evaluates multi-layer [`SvgPose`]s or [`SvgAnimGraph`]s,
/// and applies them onto [`SvgRigRuntimeState`].
pub fn advance_and_evaluate_svg_anim_system(
    clocks: QueryView<&SvgAnimClock>,
    mut animators: QueryView<(&mut SvgRigInstance, &mut SvgAnimator, Option<&SceneMember>)>,
    assets: Res<AssetServer>,
    time: Res<Time>,
    mut stats: ResMut<SvgAnimStats>,
) {
    let base_dt = time.delta_secs();
    let raw_dt = time.raw_delta_secs();

    // Snapshot shared clocks for O(1) lookup without aliasing.
    let mut clock_map: HashMap<Entity, SvgAnimClock> = HashMap::new();
    for (entities, clk_slice) in clocks.iter_slices() {
        for i in 0..entities.len() {
            clock_map.insert(entities[i], clk_slice[i]);
        }
    }

    for (_, (instances, anim_slice, members)) in animators.iter_slices_mut() {
        for i in 0..instances.len() {
            let inst = &mut instances[i];
            let anim = &mut anim_slice[i];
            let simulating = entity_is_simulating(members.as_ref().map(|m| &m[i]));

            let rig_ref: Option<&SvgRigAsset> = if let Some(ref inline) = inst.inline_rig {
                Some(inline)
            } else if let Some(ref h) = inst.rig {
                assets.get::<SvgRig>(h.id()).map(|r| &r.0)
            } else {
                None
            };
            let Some(rig_asset) = rig_ref else {
                continue;
            };
            if !inst.initialized {
                inst.state = SvgRigRuntimeState::new(rig_asset);
                apply_rig_defaults(
                    rig_asset,
                    inst.default_skin,
                    &inst.default_slot_overrides,
                    &mut inst.state,
                );
                inst.initialized = true;
            }

            let (clock_paused, clock_speed) = anim
                .clock_source
                .and_then(|e| clock_map.get(&e).copied())
                .map_or((false, 1.0), |c| (c.paused, c.speed));

            let effective_dt = if anim.preview_playing {
                raw_dt * anim.speed * clock_speed
            } else if simulating && !anim.paused && !clock_paused {
                base_dt * anim.speed * clock_speed
            } else {
                0.0
            };

            let current_rig_epoch = inst
                .rig
                .as_ref()
                .and_then(|h| assets.epoch::<SvgRig>(h.id()));
            if anim.last_rig_epoch != current_rig_epoch {
                anim.last_rig_epoch = current_rig_epoch;
                for layer in &mut anim.layers {
                    layer.rebuild_mask(rig_asset);
                }
                if let Some(ref mut ctrl) = anim.graph_controller {
                    for layer in &mut ctrl.layers {
                        layer.rebuild_mask(rig_asset);
                    }
                }
            }

            let current_graph_id = anim.graph.as_ref().map(Handle::id);
            let current_graph_epoch = current_graph_id.and_then(|id| assets.epoch::<SvgGraph>(id));
            if anim.last_graph_id != current_graph_id
                || anim.last_graph_epoch != current_graph_epoch
            {
                anim.last_graph_id = current_graph_id;
                anim.last_graph_epoch = current_graph_epoch;
                anim.graph_controller = None;
            }

            // Detect in-place hot-reloads of managed SvgClip assets so finished non-looping
            // playbacks can re-evaluate against updated clip durations/tracks cleanly.
            for (&clip_id, handle) in &anim.clip_handles {
                if let Some(epoch) = assets.epoch::<SvgClip>(handle.id()) {
                    let changed = anim
                        .last_clip_epochs
                        .insert(clip_id, epoch)
                        .is_some_and(|prev| prev != epoch);
                    if changed {
                        for layer in &mut anim.layers {
                            if let Some(ref mut pb) = layer.playback
                                && pb.clip == clip_id
                            {
                                pb.completed = false;
                            }
                        }
                        if let Some(ref mut ctrl) = anim.graph_controller {
                            for layer in &mut ctrl.layers {
                                if let Some(ref mut pb) = layer.playback
                                    && pb.clip == clip_id
                                {
                                    pb.completed = false;
                                }
                            }
                        }
                    }
                }
            }

            let graph_ref: Option<&SvgAnimGraph> = if let Some(ref inline_g) = anim.inline_graph {
                Some(inline_g)
            } else if let Some(ref h) = anim.graph {
                assets.get::<SvgGraph>(h.id()).map(|g| &g.0)
            } else {
                None
            };

            let clip_handles = &anim.clip_handles;
            let inline_clips = &anim.inline_clips;
            let assets_ref = &*assets;
            let resolve_clip = |clip_id| {
                if let Some(inline) = inline_clips.get(&clip_id) {
                    return Some(inline);
                }
                let h = clip_handles.get(&clip_id)?;
                assets_ref.get::<SvgClip>(h.id()).map(|c| &c.0)
            };

            let pose = if let Some(graph_asset) = graph_ref {
                let controller = anim
                    .graph_controller
                    .get_or_insert_with(|| SvgGraphController::new(graph_asset));
                controller.step(
                    graph_asset,
                    rig_asset,
                    resolve_clip,
                    &mut anim.evaluator,
                    effective_dt,
                    simulating,
                    &[],
                )
            } else {
                anim.evaluator.evaluate(
                    rig_asset,
                    &mut anim.layers,
                    resolve_clip,
                    effective_dt,
                    simulating,
                    &[],
                )
            };

            apply_pose_to_runtime_state(rig_asset, pose, &mut inst.state);
            stats.evaluated_animators += 1;
        }
    }
}

/// Step 3 (`SvgAnimSet::DispatchEvents`): drains deterministic [`FiredAnimEvent`]s from all
/// [`SvgAnimator`]s into the [`SvgAnimEventQueue`] resource.
pub fn dispatch_svg_anim_events_system(
    animators: QueryView<&SvgAnimator>,
    mut queue: ResMut<SvgAnimEventQueue>,
    mut stats: ResMut<SvgAnimStats>,
) {
    queue.clear();
    for (entities, anim_slice) in animators.iter_slices() {
        for i in 0..entities.len() {
            let entity = entities[i];
            for ev in anim_slice[i].evaluator.fired_events() {
                queue.events.push(DispatchedSvgAnimEvent {
                    entity,
                    event: ev.clone(),
                });
                stats.dispatched_events += 1;
            }
        }
    }
}

/// Step 4a (`SvgAnimSet::ResolveSocketsAndSync`): synchronizes dirty [`SvgRigRuntimeState`]s
/// into each entity's [`SvgNodeOverrides`] and populates [`SvgSocketTransformCache`] in
/// parent-local 2D space.
pub fn sync_svg_node_overrides_system(
    mut rigs: QueryView<(
        Option<&Svg2d>,
        Option<&Sprite>,
        &mut SvgRigInstance,
        &mut SvgNodeOverrides,
    )>,
    assets: Res<AssetServer>,
    mut socket_cache: ResMut<SvgSocketTransformCache>,
    mut stats: ResMut<SvgAnimStats>,
) {
    socket_cache.entries.clear();

    for (entities, (svgs, sprites, instances, overrides_slice)) in rigs.iter_slices_mut() {
        for i in 0..entities.len() {
            let entity = entities[i];
            let inst = &mut instances[i];
            let overrides = &mut overrides_slice[i];

            let rig_ref: Option<&SvgRigAsset> = if let Some(ref inline) = inst.inline_rig {
                Some(inline)
            } else if let Some(ref h) = inst.rig {
                assets.get::<SvgRig>(h.id()).map(|r| &r.0)
            } else {
                None
            };
            let Some(rig_asset) = rig_ref else {
                continue;
            };
            if !inst.initialized {
                continue;
            }

            if inst.state.is_dirty() {
                let outputs = inst.state.resolve_to_outputs(rig_asset);
                overrides.overrides.clear();
                overrides.overrides.reserve(outputs.len());
                for out in outputs {
                    overrides.overrides.push(SvgNodeOverride {
                        node_index: out.node_index,
                        transform: out.transform,
                        tint: rgba_to_gfx_color(out.tint),
                        opacity: out.opacity,
                        visible: out.visible,
                    });
                }
                stats.synced_overrides += 1;
            }

            // Compute socket transforms in parent-local 2D space if this rig defines sockets.
            if !rig_asset.sockets.is_empty() {
                let svg_owned;
                let svg_ref: Option<&Svg2d> = if let Some(ref s) = svgs {
                    Some(&s[i])
                } else if let Some(ref sp) = sprites
                    && sp[i].svg.is_some()
                {
                    svg_owned = svg_view_from_sprite(&sp[i]);
                    Some(&svg_owned)
                } else {
                    None
                };
                if let Some(svg) = svg_ref
                    && let Some(ref svg_handle) = svg.asset
                    && let Some(svg_asset) = assets.get::<SvgAsset>(svg_handle.id())
                {
                    let svg_to_local = compute_svg_to_local_affine(svg, svg_asset);
                    // Convert socket basis from SVG Y-down document units into parent-local Y-up
                    // world units so attached children (including `Collider2d`, `LightOccluder2d`,
                    // and `Sprite`) inherit `(1, 1)` rest scale without a spurious Y reflection.
                    let sx = svg_to_local.matrix2.x_axis.length().max(1e-6);
                    let sy = svg_to_local.matrix2.y_axis.length().max(1e-6);
                    let svg_to_yup_unit = Affine2::from_mat2(Mat2::from_cols(
                        Vec2::new(1.0 / sx, 0.0),
                        Vec2::new(0.0, -1.0 / sy),
                    ));
                    let rest_world = svg_asset.document.compute_rest_world_transforms();

                    for socket in &rig_asset.sockets {
                        let resolved_binding = rig_asset
                            .component_index(socket.component)
                            .and_then(|c_idx| inst.state.binding_cache().bindings.get(c_idx))
                            .copied();

                        if let Some(binding) = resolved_binding
                            && let Some(node_idx) = binding.node_index
                        {
                            let (eff_doc_delta, eff_vis) = resolve_node_doc_transform_and_visibility(
                                svg_asset,
                                Some(overrides),
                                node_idx,
                            );
                            let socket_offset =
                                compose_local_animation_transform(Vec2::ZERO, socket.local_offset);
                            let doc_tf =
                                eff_doc_delta * rest_world[node_idx as usize] * socket_offset;
                            let local_tf = svg_to_local * doc_tf * svg_to_yup_unit;
                            socket_cache
                                .entries
                                .insert((entity, socket.id), (local_tf, eff_vis, true));
                        } else {
                            socket_cache
                                .entries
                                .insert((entity, socket.id), (Affine2::IDENTITY, false, false));
                        }
                    }
                }
            }
        }
    }
}

/// Step 4b (`SvgAnimSet::ResolveSocketsAndSync`): writes parent-local socket transforms and
/// visibility policies onto [`SvgSocketAttachment`] child entities **before**
/// `PostUpdateSet::TransformPropagate`.
pub fn apply_svg_socket_attachments_system(
    mut visual_attachments: QueryView<(
        &Parent,
        &SvgSocketAttachment,
        &mut Transform,
        Option<&mut Svg2d>,
        Option<&mut Sprite>,
    )>,
    mut physics_attachments: QueryView<(
        &Parent,
        &SvgSocketAttachment,
        Option<&mut Collider2d>,
        Option<&mut LightOccluder2d>,
    )>,
    socket_cache: Res<SvgSocketTransformCache>,
    mut stats: ResMut<SvgAnimStats>,
) {
    if socket_cache.entries.is_empty() {
        return;
    }

    for (_, (parents, attach_slice, transforms, mut child_svgs, mut child_sprites)) in
        visual_attachments.iter_slices_mut()
    {
        for i in 0..parents.len() {
            let parent_entity = parents[i].entity();
            let attach = &attach_slice[i];
            let Some(&(socket_local_tf, socket_vis, is_resolved)) =
                socket_cache.entries.get(&(parent_entity, attach.socket_id))
            else {
                continue;
            };

            let extra = compose_local_animation_transform(Vec2::ZERO, attach.local_offset);
            let final_local = socket_local_tf * extra;
            let preserve_z = transforms[i].translation.z;
            transforms[i] = affine2_to_local_transform(final_local, preserve_z);

            let desired_active = match attach.visibility_policy {
                AttachmentVisibilityPolicy::FollowSocket => Some(is_resolved && socket_vis),
                AttachmentVisibilityPolicy::HideOnUnresolved => Some(is_resolved),
                AttachmentVisibilityPolicy::Independent => None,
            };

            if let Some(active) = desired_active {
                if let Some(ref mut svgs) = child_svgs {
                    svgs[i].visible = active;
                }
                if let Some(ref mut sprites) = child_sprites {
                    sprites[i].visible = active;
                }
            }

            stats.synced_sockets += 1;
        }
    }

    for (_, (parents, attach_slice, mut child_colliders, mut child_occluders)) in
        physics_attachments.iter_slices_mut()
    {
        for i in 0..parents.len() {
            let parent_entity = parents[i].entity();
            let attach = &attach_slice[i];
            let Some(&(_, socket_vis, is_resolved)) =
                socket_cache.entries.get(&(parent_entity, attach.socket_id))
            else {
                continue;
            };

            let desired_active = match attach.visibility_policy {
                AttachmentVisibilityPolicy::FollowSocket => Some(is_resolved && socket_vis),
                AttachmentVisibilityPolicy::HideOnUnresolved => Some(is_resolved),
                AttachmentVisibilityPolicy::Independent => None,
            };

            if let Some(active) = desired_active {
                if let Some(ref mut colliders) = child_colliders {
                    colliders[i].enabled = active;
                }
                if let Some(ref mut occluders) = child_occluders {
                    occluders[i].enabled = active;
                }
            }
        }
    }
}

/// Spawns a child entity parented to `parent` that tracks `socket_id` via [`SvgSocketAttachment`]
/// and carries a dynamic [`Collider2d`] (e.g., an animated weapon hitbox or character hurtbox).
pub fn spawn_svg_socket_collider(
    world: &mut World,
    parent: Entity,
    attachment: SvgSocketAttachment,
    collider: Collider2d,
) -> Result<Entity, StaleEntityError> {
    let child = spawn_spatial(world, Transform::IDENTITY);
    set_parent(world, child, parent)?;
    world.add_component(child, attachment)?;
    world.add_component(child, collider)?;
    Ok(child)
}

// ---------------------------------------------------------------------------
// Host-Side Script Command Applier (replicant_script_sdk bridge)
// ---------------------------------------------------------------------------

/// Applies a [`ScriptSvgAnimCommand`] emitted by a Wasm/native script to `world`.
///
/// Returns `true` if the target entity had the required component(s) and the command was applied.
pub fn apply_script_svg_anim_command(
    world: &mut World,
    target: Entity,
    cmd: &ScriptSvgAnimCommand,
) -> bool {
    match *cmd {
        ScriptSvgAnimCommand::Play {
            layer,
            clip_id,
            looping,
            ..
        } => {
            if let Some(anim) = world.get_mut::<SvgAnimator>(target) {
                anim.play_on_layer(layer as usize, ClipId::new(clip_id), looping);
                true
            } else {
                false
            }
        }
        ScriptSvgAnimCommand::CrossFade {
            layer,
            clip_id,
            looping,
            duration,
            ..
        } => {
            if let Some(anim) = world.get_mut::<SvgAnimator>(target) {
                anim.cross_fade_on_layer(layer as usize, ClipId::new(clip_id), looping, duration);
                true
            } else {
                false
            }
        }
        ScriptSvgAnimCommand::SetPaused { paused, .. } => {
            if let Some(anim) = world.get_mut::<SvgAnimator>(target) {
                anim.paused = paused;
                true
            } else {
                false
            }
        }
        ScriptSvgAnimCommand::SetSpeed { speed, .. } => {
            if let Some(anim) = world.get_mut::<SvgAnimator>(target) {
                anim.speed = speed;
                true
            } else {
                false
            }
        }
        ScriptSvgAnimCommand::ApplySkin {
            skin_id,
            clear_overrides,
            ..
        } => {
            let rig_clone = extract_rig_clone(world, target);
            let Some(rig) = rig_clone else {
                return false;
            };
            if let Some(inst) = world.get_mut::<SvgRigInstance>(target) {
                inst.ensure_initialized(&rig);
                let sid = skin_id.map(SkinId::new);
                if clear_overrides {
                    inst.state.apply_skin_and_clear_overrides(&rig, sid);
                } else {
                    inst.state.apply_skin(&rig, sid);
                }
                true
            } else {
                false
            }
        }
        ScriptSvgAnimCommand::SetSlot {
            slot_id, selection, ..
        } => {
            let rig_clone = extract_rig_clone(world, target);
            let Some(rig) = rig_clone else {
                return false;
            };
            if let Some(inst) = world.get_mut::<SvgRigInstance>(target) {
                inst.ensure_initialized(&rig);
                let mapped = selection.map(|inner| inner.map(VariantId::new));
                inst.state
                    .set_slot_runtime_override(&rig, SlotId::new(slot_id), mapped)
            } else {
                false
            }
        }
        ScriptSvgAnimCommand::SetComponentVisible {
            component_id,
            visible,
            ..
        } => {
            let rig_clone = extract_rig_clone(world, target);
            let Some(rig) = rig_clone else {
                return false;
            };
            if let Some(inst) = world.get_mut::<SvgRigInstance>(target) {
                inst.ensure_initialized(&rig);
                inst.state
                    .set_component_visible_runtime(&rig, ComponentId::new(component_id), visible)
            } else {
                false
            }
        }
        ScriptSvgAnimCommand::SetComponentTransform {
            component_id,
            translation,
            rotation,
            scale,
            ..
        } => {
            let rig_clone = extract_rig_clone(world, target);
            let Some(rig) = rig_clone else {
                return false;
            };
            if let Some(inst) = world.get_mut::<SvgRigInstance>(target) {
                inst.ensure_initialized(&rig);
                inst.state.set_component_transform_runtime(
                    &rig,
                    ComponentId::new(component_id),
                    Some(Transform2D::new(translation, rotation, scale)),
                )
            } else {
                false
            }
        }
        ScriptSvgAnimCommand::ClearComponentTransform { component_id, .. } => {
            let rig_clone = extract_rig_clone(world, target);
            let Some(rig) = rig_clone else {
                return false;
            };
            if let Some(inst) = world.get_mut::<SvgRigInstance>(target) {
                inst.ensure_initialized(&rig);
                inst.state.set_component_transform_runtime(
                    &rig,
                    ComponentId::new(component_id),
                    None,
                )
            } else {
                false
            }
        }
    }
}

fn extract_rig_clone(world: &World, target: Entity) -> Option<SvgRigAsset> {
    let inst = world.get::<SvgRigInstance>(target)?;
    if let Some(ref inline) = inst.inline_rig {
        return Some(inline.clone());
    }
    let handle = inst.rig.as_ref()?;
    let assets = world.resource::<AssetServer>()?;
    assets.get::<SvgRig>(handle.id()).map(|r| r.0.clone())
}

// ---------------------------------------------------------------------------
// Composable Plugin (`SvgAnim2dPlugin`)
// ---------------------------------------------------------------------------

/// Registers `.svgrig.ron` / `.svganim.ron` loaders, [`SvgAnimEventQueue`], [`SvgAnimStats`],
/// and the ordered [`SvgAnimSet`] systems in `ScheduleLabel::PostUpdate`.
#[derive(Debug, Clone, Default)]
pub struct SvgAnim2dPlugin;

impl Plugin for SvgAnim2dPlugin {
    fn build(&self, app: &mut App) {
        if let Some(server) = app.world_mut().resource_mut::<AssetServer>() {
            server.register_loader(SvgRigLoader);
            server.register_loader(SvgClipLoader);
            server.register_loader(SvgGraphLoader);
        }

        if !app.world().contains_resource::<SvgAnimEventQueue>() {
            app.init_resource::<SvgAnimEventQueue>();
        }
        if !app.world().contains_resource::<SvgAnimStats>() {
            app.init_resource::<SvgAnimStats>();
        }
        if !app.world().contains_resource::<SvgSocketTransformCache>() {
            app.init_resource::<SvgSocketTransformCache>();
        }

        app.configure_sets(
            ScheduleLabel::PostUpdate,
            (
                SvgAnimSet::ResolveBindings,
                SvgAnimSet::AdvanceAndEvaluate,
                SvgAnimSet::DispatchEvents,
                SvgAnimSet::ResolveSocketsAndSync,
            )
                .chain()
                .after(PostUpdateSet::AssetCommit)
                .after(PostUpdateSet::SceneSpawn)
                .before(PostUpdateSet::TransformPropagate),
        )
        .add_systems(
            ScheduleLabel::PostUpdate,
            resolve_svg_rig_bindings_system.in_set(SvgAnimSet::ResolveBindings),
        )
        .add_systems(
            ScheduleLabel::PostUpdate,
            advance_and_evaluate_svg_anim_system.in_set(SvgAnimSet::AdvanceAndEvaluate),
        )
        .add_systems(
            ScheduleLabel::PostUpdate,
            dispatch_svg_anim_events_system.in_set(SvgAnimSet::DispatchEvents),
        )
        .add_systems(
            ScheduleLabel::PostUpdate,
            (
                sync_svg_node_overrides_system,
                apply_svg_socket_attachments_system,
            )
                .chain()
                .in_set(SvgAnimSet::ResolveSocketsAndSync),
        );
    }
}
