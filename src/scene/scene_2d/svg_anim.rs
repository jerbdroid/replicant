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

use cerberus::ecs::{Entity, QueryView, World};
use cerberus::scheduler::{Res, ResMut};
use glam::{Affine2, Mat2, Quat, Vec2, Vec3};
use replicant_app::{
    App, IntoSystemConfigs, IntoSystemSetConfigs, Plugin, PostUpdateSet, ScheduleLabel, SystemSet,
    Time,
};
use replicant_assets::{
    Asset, AssetError, AssetId, AssetLoader, AssetServer, GpuUploadContext, Handle, LoadContext,
    LoadedDependencies, SvgAsset,
};
use replicant_gfx::Color;
use replicant_script_sdk::{ScriptSvgAnimCommand, ScriptSvgAnimEvent};
use replicant_svg::SvgRect;
use replicant_svg_anim::{
    AttachmentVisibilityPolicy, ClipId, ComponentId, DiscreteSwitchPolicy, EventFilter,
    FiredAnimEvent, LayerBlendMode, RgbaColor, SkinId, SlotId, SocketId, SvgAnimClip, SvgAnimLayer,
    SvgPoseEvaluator, SvgRigAsset, SvgRigRuntimeState, Transform2D, VariantId,
    apply_pose_to_runtime_state, compose_local_animation_transform, validate_rig,
};

use crate::scene::hierarchy::Parent;
use crate::scene::transform::Transform;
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

/// Async off-main-thread `.svgrig.ron` [`AssetLoader`].
#[derive(Debug, Clone, Default)]
pub struct SvgRigLoader;

impl AssetLoader for SvgRigLoader {
    type Asset = SvgRig;

    fn extensions(&self) -> &[&str] {
        &["svgrig.ron"]
    }

    fn decode(
        &self,
        bytes: &[u8],
        _deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<SvgRig, AssetError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|err| AssetError::Decode(format!("invalid UTF-8 in {}: {err}", ctx.uri())))?;
        let rig = SvgRigAsset::from_ron_str(text)
            .map_err(|err| AssetError::Decode(format!("{}: {err}", ctx.uri())))?;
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

/// Async off-main-thread `.svganim.ron` [`AssetLoader`].
#[derive(Debug, Clone, Default)]
pub struct SvgClipLoader;

impl AssetLoader for SvgClipLoader {
    type Asset = SvgClip;

    fn extensions(&self) -> &[&str] {
        &["svganim.ron"]
    }

    fn decode(
        &self,
        bytes: &[u8],
        _deps: &LoadedDependencies,
        ctx: &LoadContext,
    ) -> Result<SvgClip, AssetError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|err| AssetError::Decode(format!("invalid UTF-8 in {}: {err}", ctx.uri())))?;
        let clip = SvgAnimClip::from_ron_str(text)
            .map_err(|err| AssetError::Decode(format!("{}: {err}", ctx.uri())))?;
        Ok(SvgClip(clip))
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
    /// Pre-allocated per-entity runtime state (skins, slots, visibility, binding cache).
    pub state: SvgRigRuntimeState,
    initialized: bool,
    last_svg_id: Option<AssetId<SvgAsset>>,
}

impl SvgRigInstance {
    /// Creates an instance backed by a managed [`Handle<SvgRig>`].
    #[must_use]
    pub fn from_handle(rig: Handle<SvgRig>) -> Self {
        Self {
            rig: Some(rig),
            inline_rig: None,
            state: SvgRigRuntimeState::new(&SvgRigAsset::new("", "")),
            initialized: false,
            last_svg_id: None,
        }
    }

    /// Creates an instance backed by an inline [`SvgRigAsset`], pre-allocating buffers immediately.
    #[must_use]
    pub fn from_inline(rig: SvgRigAsset) -> Self {
        let state = SvgRigRuntimeState::new(&rig);
        Self {
            rig: None,
            inline_rig: Some(rig),
            state,
            initialized: true,
            last_svg_id: None,
        }
    }

    pub(crate) fn ensure_initialized(&mut self, rig: &SvgRigAsset) {
        if !self.initialized {
            self.state = SvgRigRuntimeState::new(rig);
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
    /// Priority-ordered animation layers (higher index = higher priority).
    pub layers: Vec<SvgAnimLayer>,
    /// Pre-allocated steady-state zero-allocation pose evaluator.
    pub evaluator: SvgPoseEvaluator,
    /// Optional entity carrying an [`SvgAnimClock`] to synchronize playback speed/pause.
    pub clock_source: Option<Entity>,
    pub speed: f32,
    pub paused: bool,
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
            layers: vec![SvgAnimLayer::new("Base", LayerBlendMode::Override)],
            evaluator: SvgPoseEvaluator::default(),
            clock_source: None,
            speed: 1.0,
            paused: false,
        }
    }

    pub fn register_clip_handle(&mut self, id: ClipId, handle: Handle<SvgClip>) {
        self.clip_handles.insert(id, handle);
    }

    pub fn register_inline_clip(&mut self, clip: SvgAnimClip) {
        self.inline_clips.insert(clip.id, clip);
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
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SvgSocketAttachment {
    pub socket_id: SocketId,
    pub local_offset: Transform2D,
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

/// Step 1 (`SvgAnimSet::ResolveBindings`): rebuilds each [`SvgRigInstance`]'s
/// `ResolvedRigCache` whenever its [`SvgAsset::generation()`] or handle changes,
/// preserving playback state, skins, and runtime overrides across hot reloads.
pub fn resolve_svg_rig_bindings_system(
    mut rigs: QueryView<(&Svg2d, &mut SvgRigInstance)>,
    assets: Res<AssetServer>,
    mut stats: ResMut<SvgAnimStats>,
) {
    *stats = SvgAnimStats::default();

    for (_, (svgs, instances)) in rigs.iter_slices_mut() {
        for i in 0..svgs.len() {
            let svg = &svgs[i];
            let inst = &mut instances[i];

            let Some(svg_handle) = svg.asset.as_ref() else {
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
/// shared [`SvgAnimClock`] entities), evaluates multi-layer [`SvgPose`]s, and applies them
/// onto [`SvgRigRuntimeState`].
pub fn advance_and_evaluate_svg_anim_system(
    clocks: QueryView<&SvgAnimClock>,
    mut animators: QueryView<(&mut SvgRigInstance, &mut SvgAnimator)>,
    assets: Res<AssetServer>,
    time: Res<Time>,
    mut stats: ResMut<SvgAnimStats>,
) {
    let base_dt = time.delta_secs();

    // Snapshot shared clocks for O(1) lookup without aliasing.
    let mut clock_map: HashMap<Entity, SvgAnimClock> = HashMap::new();
    for (entities, clk_slice) in clocks.iter_slices() {
        for i in 0..entities.len() {
            clock_map.insert(entities[i], clk_slice[i]);
        }
    }

    for (_, (instances, anim_slice)) in animators.iter_slices_mut() {
        for i in 0..instances.len() {
            let inst = &mut instances[i];
            let anim = &mut anim_slice[i];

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
                inst.initialized = true;
            }

            let (clock_paused, clock_speed) = anim
                .clock_source
                .and_then(|e| clock_map.get(&e).copied())
                .map_or((false, 1.0), |c| (c.paused, c.speed));

            let effective_dt = if anim.paused || clock_paused {
                0.0
            } else {
                base_dt * anim.speed * clock_speed
            };

            let clip_handles = &anim.clip_handles;
            let inline_clips = &anim.inline_clips;
            let assets_ref = &*assets;
            let pose = anim.evaluator.evaluate(
                rig_asset,
                &mut anim.layers,
                |clip_id| {
                    if let Some(inline) = inline_clips.get(&clip_id) {
                        return Some(inline);
                    }
                    let h = clip_handles.get(&clip_id)?;
                    assets_ref.get::<SvgClip>(h.id()).map(|c| &c.0)
                },
                effective_dt,
                true,
                &[],
            );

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
    mut rigs: QueryView<(&Svg2d, &mut SvgRigInstance, &mut SvgNodeOverrides)>,
    assets: Res<AssetServer>,
    mut socket_cache: ResMut<SvgSocketTransformCache>,
    mut stats: ResMut<SvgAnimStats>,
) {
    socket_cache.entries.clear();

    for (entities, (svgs, instances, overrides_slice)) in rigs.iter_slices_mut() {
        for i in 0..entities.len() {
            let entity = entities[i];
            let svg = &svgs[i];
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
            if !rig_asset.sockets.is_empty()
                && let Some(ref svg_handle) = svg.asset
                && let Some(svg_asset) = assets.get::<SvgAsset>(svg_handle.id())
            {
                let svg_to_local = compute_svg_to_local_affine(svg, svg_asset);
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
                        let doc_tf = eff_doc_delta * rest_world[node_idx as usize] * socket_offset;
                        let local_tf = svg_to_local * doc_tf;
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

/// Step 4b (`SvgAnimSet::ResolveSocketsAndSync`): writes parent-local socket transforms and
/// visibility policies onto [`SvgSocketAttachment`] child entities **before**
/// `PostUpdateSet::TransformPropagate`.
pub fn apply_svg_socket_attachments_system(
    mut attachments: QueryView<(
        &Parent,
        &SvgSocketAttachment,
        &mut Transform,
        Option<&mut Svg2d>,
    )>,
    socket_cache: Res<SvgSocketTransformCache>,
    mut stats: ResMut<SvgAnimStats>,
) {
    if socket_cache.entries.is_empty() {
        return;
    }

    for (_, (parents, attach_slice, transforms, mut child_svgs)) in attachments.iter_slices_mut() {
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

            if let Some(ref mut svgs) = child_svgs {
                match attach.visibility_policy {
                    AttachmentVisibilityPolicy::FollowSocket => {
                        svgs[i].visible = is_resolved && socket_vis;
                    }
                    AttachmentVisibilityPolicy::HideOnUnresolved => {
                        svgs[i].visible = is_resolved;
                    }
                    AttachmentVisibilityPolicy::Independent => {}
                }
            }

            stats.synced_sockets += 1;
        }
    }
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
