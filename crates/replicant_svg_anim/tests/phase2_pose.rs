use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

use glam::{Affine2, Vec2};
use replicant_svg::{SvgDocument, SvgNode, SvgNodeKind, SvgPathGeometry, SvgRect};
use replicant_svg_anim::{
    CLIP_SCHEMA_VERSION, ClipId, ClipIoError, ComponentId, DiscreteSwitchPolicy, EventFilter,
    EventKind, Interpolation, LayerBlendMode, RgbaColor, RotationMode, SeekMode, SkinId, SlotId,
    SvgAnimClip, SvgAnimEvent, SvgAnimLayer, SvgAnimTrack, SvgKeyframe, SvgNodeBinding,
    SvgPlaybackState, SvgPose, SvgPoseConstraint, SvgPoseEvaluator, SvgRigAsset, SvgRigComponent,
    SvgRigRuntimeState, SvgSkin, SvgSlot, SvgSlotVariant, SvgTrackData, SvgTrackTarget,
    Transform2D, VariantId, advance_playback, apply_pose_to_runtime_state,
    evaluate_cubic_bezier_easing, evaluate_preview, sample_color, sample_f32, sample_rotation,
    sample_vec2, seek_playback,
};

fn assert_approx(actual: f32, expected: f32, eps: f32) {
    assert!(
        (actual - expected).abs() <= eps,
        "expected {expected}, got {actual} (diff={})",
        (actual - expected).abs()
    );
}

fn assert_vec2_approx(actual: Vec2, expected: Vec2, eps: f32) {
    assert!(
        (actual - expected).length() <= eps,
        "expected {expected:?}, got {actual:?} (diff={})",
        (actual - expected).length()
    );
}

fn dummy_path_kind() -> SvgNodeKind {
    SvgNodeKind::Path(SvgPathGeometry {
        contours: Vec::new(),
        fill_rule: replicant_svg::SvgFillRule::NonZero,
        paint_order: replicant_svg::SvgPaintOrder::FillAndStroke,
        fill: None,
        stroke: None,
    })
}

fn make_test_rig_and_doc() -> (SvgRigAsset, SvgDocument) {
    let nodes = vec![
        SvgNode {
            id: Some("torso".into()),
            label: None,
            parent: None,
            rest_transform: Affine2::IDENTITY,
            local_bounds: SvgRect::from_xywh(0.0, 0.0, 20.0, 30.0),
            opacity: 1.0,
            visible: true,
            kind: SvgNodeKind::Group {
                has_isolation: false,
                clip_path: None,
            },
        },
        SvgNode {
            id: Some("arm_r".into()),
            label: None,
            parent: Some(0),
            rest_transform: Affine2::from_translation(Vec2::new(10.0, 5.0)),
            local_bounds: SvgRect::from_xywh(0.0, 0.0, 10.0, 20.0),
            opacity: 1.0,
            visible: true,
            kind: dummy_path_kind(),
        },
        SvgNode {
            id: Some("mouth_idle".into()),
            label: None,
            parent: Some(0),
            rest_transform: Affine2::IDENTITY,
            local_bounds: SvgRect::from_xywh(0.0, 0.0, 5.0, 5.0),
            opacity: 1.0,
            visible: true,
            kind: dummy_path_kind(),
        },
        SvgNode {
            id: Some("mouth_shout".into()),
            label: None,
            parent: Some(0),
            rest_transform: Affine2::IDENTITY,
            local_bounds: SvgRect::from_xywh(0.0, 0.0, 5.0, 5.0),
            opacity: 1.0,
            visible: true,
            kind: dummy_path_kind(),
        },
    ];
    let mut node_id_map = HashMap::new();
    for (i, n) in nodes.iter().enumerate() {
        if let Some(ref id) = n.id {
            node_id_map.insert(id.clone(), i as u32);
        }
    }
    let doc = SvgDocument {
        view_box: SvgRect::from_xywh(0.0, 0.0, 100.0, 100.0),
        content_bounds: SvgRect::from_xywh(0.0, 0.0, 100.0, 100.0),
        nodes,
        node_id_map,
        paints: Vec::new(),
        diagnostics: Vec::new(),
    };

    let mut rig = SvgRigAsset::new("Hero", "hero.svg");
    rig.components = vec![
        SvgRigComponent {
            id: ComponentId::new(1),
            label: "Torso".into(),
            binding: SvgNodeBinding::BySvgId("torso".into()),
            parent: None,
            pivot: Vec2::new(10.0, 15.0),
            default_visible: true,
            tags: vec!["lower_body".into()],
        },
        SvgRigComponent {
            id: ComponentId::new(2),
            label: "ArmR".into(),
            binding: SvgNodeBinding::BySvgId("arm_r".into()),
            parent: Some(ComponentId::new(1)),
            pivot: Vec2::new(0.0, 0.0),
            default_visible: true,
            tags: vec!["upper_body".into()],
        },
        SvgRigComponent {
            id: ComponentId::new(3),
            label: "MouthIdle".into(),
            binding: SvgNodeBinding::BySvgId("mouth_idle".into()),
            parent: Some(ComponentId::new(1)),
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: vec!["face".into()],
        },
        SvgRigComponent {
            id: ComponentId::new(4),
            label: "MouthShout".into(),
            binding: SvgNodeBinding::BySvgId("mouth_shout".into()),
            parent: Some(ComponentId::new(1)),
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: vec!["face".into()],
        },
    ];
    rig.slots.push(SvgSlot {
        id: SlotId::new(1),
        name: "Mouth".into(),
        variants: vec![
            SvgSlotVariant {
                id: VariantId::new(1),
                name: "Idle".into(),
                components: vec![ComponentId::new(3)],
            },
            SvgSlotVariant {
                id: VariantId::new(2),
                name: "Shout".into(),
                components: vec![ComponentId::new(4)],
            },
        ],
        default_variant: Some(VariantId::new(1)),
    });
    rig.skins.push(SvgSkin {
        id: SkinId::new(1),
        name: "Default".into(),
        slot_selections: vec![(SlotId::new(1), Some(VariantId::new(1)))],
        component_visibility: Vec::new(),
        component_tints: Vec::new(),
    });

    (rig, doc)
}

#[test]
fn clip_ron_roundtrip_and_schema_validation() {
    let mut clip = SvgAnimClip::new(ClipId::new(1), "Walk", 1.0, 24);
    clip.tracks.push(SvgAnimTrack {
        target: SvgTrackTarget::Component(ComponentId::new(1)),
        data: SvgTrackData::Translation(vec![
            SvgKeyframe::linear(0.0, Vec2::ZERO),
            SvgKeyframe::new(
                1.0,
                Vec2::new(10.0, 0.0),
                Interpolation::Bezier {
                    out_tangent: Vec2::new(0.42, 0.0),
                    in_tangent: Vec2::new(0.58, 1.0),
                },
            ),
        ]),
    });
    clip.events.push(SvgAnimEvent {
        time: 0.5,
        name: "footstep".into(),
        kind: EventKind::Gameplay,
        payload: Some("left".into()),
    });

    let ron_str = clip.to_ron_string().expect("serialize clip");
    let decoded = SvgAnimClip::from_ron_str(&ron_str).expect("deserialize clip");
    assert_eq!(decoded, clip);

    let bad = ron_str.replace(
        &format!("schema_version: {CLIP_SCHEMA_VERSION}"),
        "schema_version: 77",
    );
    assert_eq!(
        SvgAnimClip::from_ron_str(&bad),
        Err(ClipIoError::UnsupportedSchemaVersion {
            actual: 77,
            max_supported: CLIP_SCHEMA_VERSION,
        })
    );
}

#[test]
fn interpolation_curves_rotation_modes_and_linear_color() {
    // Bezier ease-in-out is symmetric at x = 0.5 -> y = 0.5 and monotonic.
    let mid = evaluate_cubic_bezier_easing(0.5, Vec2::new(0.42, 0.0), Vec2::new(0.58, 1.0));
    assert_approx(mid, 0.5, 1e-4);
    let q1 = evaluate_cubic_bezier_easing(0.25, Vec2::new(0.42, 0.0), Vec2::new(0.58, 1.0));
    assert!(q1 < 0.25, "ease-in-out should be slower early: {q1}");

    // Step vs Linear sampling.
    let step_keys = vec![
        SvgKeyframe::stepped(0.0, 1.0),
        SvgKeyframe::linear(1.0, 5.0),
    ];
    assert_approx(sample_f32(&step_keys, 0.99).unwrap(), 1.0, 1e-5);
    assert_approx(sample_f32(&step_keys, 1.0).unwrap(), 5.0, 1e-5);

    // Shortest-arc rotation across +/-PI wrap vs Continuous multi-turn spin.
    let rot_keys = vec![
        SvgKeyframe::linear(0.0, PI - 0.1),
        SvgKeyframe::linear(1.0, -PI + 0.1),
    ];
    let shortest = sample_rotation(&rot_keys, RotationMode::ShortestArc, 0.5).unwrap();
    // Shortest path goes through PI (delta = +0.2 rad -> midpoint = PI).
    assert_approx(shortest, PI, 1e-4);

    let spin_keys = vec![
        SvgKeyframe::linear(0.0, 0.0),
        SvgKeyframe::linear(1.0, 2.0 * TAU),
    ];
    let continuous = sample_rotation(&spin_keys, RotationMode::Continuous, 0.5).unwrap();
    assert_approx(continuous, TAU, 1e-4);

    // Linear RGBA color interpolation.
    let color_keys = vec![
        SvgKeyframe::linear(0.0, RgbaColor::new(0.0, 0.5, 1.0, 1.0)),
        SvgKeyframe::linear(1.0, RgbaColor::new(1.0, 0.5, 0.0, 0.0)),
    ];
    let c = sample_color(&color_keys, 0.5).unwrap();
    assert_approx(c.r, 0.5, 1e-5);
    assert_approx(c.g, 0.5, 1e-5);
    assert_approx(c.b, 0.5, 1e-5);
    assert_approx(c.a, 0.5, 1e-5);

    // Vec2 sampling.
    let v_keys = vec![
        SvgKeyframe::linear(0.0, Vec2::new(0.0, 2.0)),
        SvgKeyframe::linear(2.0, Vec2::new(4.0, 6.0)),
    ];
    assert_vec2_approx(sample_vec2(&v_keys, 1.0).unwrap(), Vec2::new(2.0, 4.0), 1e-5);
}

#[test]
fn playback_time_model_multiloop_reverse_seek_and_events() {
    let mut clip = SvgAnimClip::new(ClipId::new(1), "LoopTest", 1.0, 24);
    clip.events = vec![
        SvgAnimEvent {
            time: 0.25,
            name: "step_a".into(),
            kind: EventKind::Gameplay,
            payload: None,
        },
        SvgAnimEvent {
            time: 0.5,
            name: "editor_note".into(),
            kind: EventKind::EditorMarker,
            payload: None,
        },
        SvgAnimEvent {
            time: 0.75,
            name: "step_b".into(),
            kind: EventKind::Gameplay,
            payload: None,
        },
    ];
    clip.sort_all();

    // Multi-loop forward step (dt = 2.3s crosses 2 full loops + 0.3s -> 5 gameplay events).
    let mut pb = SvgPlaybackState::new(clip.id, true);
    let mut events = Vec::new();
    advance_playback(&mut pb, &clip, 2.3, 0, true, &mut events);
    assert_approx(pb.time, 0.3, 1e-5);
    let names: Vec<&str> = events.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, vec!["step_a", "step_b", "step_a", "step_b", "step_a"]);

    // Reverse playback (speed = -1.0) crosses step_a then wraps to step_b.
    events.clear();
    pb.speed = -1.0;
    advance_playback(&mut pb, &clip, 0.6, 0, true, &mut events);
    assert_approx(pb.time, 0.7, 1e-5);
    let rev_names: Vec<&str> = events.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(rev_names, vec!["step_a", "step_b"]);

    // Seeking silently emits zero events; SeekMode::EmitEvents emits crossed events.
    events.clear();
    seek_playback(&mut pb, &clip, 0.1, SeekMode::Silent, 0, &mut events);
    assert!(events.is_empty());
    seek_playback(&mut pb, &clip, 0.8, SeekMode::EmitEvents, 0, &mut events);
    assert_eq!(events.len(), 2);

    // Zero-duration single-pose clip completes cleanly without NaN.
    let zero_clip = SvgAnimClip::new(ClipId::new(2), "Pose", 0.0, 24);
    let mut zpb = SvgPlaybackState::new(zero_clip.id, false);
    events.clear();
    advance_playback(&mut zpb, &zero_clip, 0.1, 0, true, &mut events);
    assert_approx(zpb.time, 0.0, 1e-6);
    assert!(zpb.completed);
    assert!(!zpb.playing);
}

#[test]
fn layered_override_additive_and_discrete_priority_blending() {
    let (rig, _doc) = make_test_rig_and_doc();

    // Base clip: moves torso (10, 0), rotates arm to 0.5, sets Mouth -> Idle.
    let mut base_clip = SvgAnimClip::new(ClipId::new(1), "Run", 1.0, 24);
    base_clip.tracks = vec![
        SvgAnimTrack {
            target: SvgTrackTarget::Component(ComponentId::new(1)),
            data: SvgTrackData::Translation(vec![SvgKeyframe::linear(0.0, Vec2::new(10.0, 0.0))]),
        },
        SvgAnimTrack {
            target: SvgTrackTarget::Component(ComponentId::new(2)),
            data: SvgTrackData::Rotation {
                mode: RotationMode::ShortestArc,
                keys: vec![SvgKeyframe::linear(0.0, 0.5)],
            },
        },
        SvgAnimTrack {
            target: SvgTrackTarget::Slot(SlotId::new(1)),
            data: SvgTrackData::SlotVariant(vec![SvgKeyframe::stepped(0.0, Some(VariantId::new(1)))]),
        },
    ];

    // Upper-body override clip: rotates arm to 1.5, sets Mouth -> Shout.
    let mut upper_clip = SvgAnimClip::new(ClipId::new(2), "Attack", 1.0, 24);
    upper_clip.tracks = vec![
        SvgAnimTrack {
            target: SvgTrackTarget::Component(ComponentId::new(2)),
            data: SvgTrackData::Rotation {
                mode: RotationMode::ShortestArc,
                keys: vec![SvgKeyframe::linear(0.0, 1.5)],
            },
        },
        SvgAnimTrack {
            target: SvgTrackTarget::Slot(SlotId::new(1)),
            data: SvgTrackData::SlotVariant(vec![SvgKeyframe::stepped(0.0, Some(VariantId::new(2)))]),
        },
    ];

    // Additive clip: adds +2.0 Y translation and 2.0x scale on Torso.
    let mut add_clip = SvgAnimClip::new(ClipId::new(3), "Breathe", 1.0, 24);
    add_clip.tracks = vec![
        SvgAnimTrack {
            target: SvgTrackTarget::Component(ComponentId::new(1)),
            data: SvgTrackData::Translation(vec![SvgKeyframe::linear(0.0, Vec2::new(0.0, 4.0))]),
        },
        SvgAnimTrack {
            target: SvgTrackTarget::Component(ComponentId::new(1)),
            data: SvgTrackData::Scale(vec![SvgKeyframe::linear(0.0, Vec2::new(4.0, 1.0))]),
        },
    ];

    let mut clips = HashMap::new();
    clips.insert(base_clip.id, base_clip);
    clips.insert(upper_clip.id, upper_clip);
    clips.insert(add_clip.id, add_clip);

    let mut base_layer = SvgAnimLayer::new("Base", LayerBlendMode::Override);
    base_layer.play(ClipId::new(1), true);

    let mut upper_layer = SvgAnimLayer::new("Upper", LayerBlendMode::Override)
        .with_mask_tags(vec!["upper_body".into(), "face".into()]);
    upper_layer.play(ClipId::new(2), true);

    let mut add_layer = SvgAnimLayer::new("Breathe", LayerBlendMode::Additive).with_weight(0.5);
    add_layer.play(ClipId::new(3), true);

    let mut layers = vec![base_layer, upper_layer, add_layer];
    let mut evaluator = SvgPoseEvaluator::new(&rig);
    let pose = evaluator.evaluate(&rig, &mut layers, |id| clips.get(&id), 0.1, true, &[]);

    // Torso: base (10, 0) + 0.5 * (0, 4) = (10, 2); scale = 1.0 * (4.0 / 1.0)^0.5 = 2.0.
    assert_vec2_approx(pose.components[0].transform.translation, Vec2::new(10.0, 2.0), 1e-4);
    assert_vec2_approx(pose.components[0].transform.scale, Vec2::new(2.0, 1.0), 1e-4);
    // ArmR: upper-body override wins (1.5 rad).
    assert_approx(pose.components[1].transform.rotation, 1.5, 1e-4);
    // Mouth slot: higher-priority Upper layer owns discrete slot -> Shout (VariantId(2)).
    assert_eq!(pose.slots[0], Some(Some(VariantId::new(2))));
}

#[test]
fn cross_fade_interrupted_transition_and_constraint_hook() {
    let (rig, _doc) = make_test_rig_and_doc();

    let mut clip_a = SvgAnimClip::new(ClipId::new(1), "A", 1.0, 24);
    clip_a.tracks = vec![
        SvgAnimTrack {
            target: SvgTrackTarget::Component(ComponentId::new(2)),
            data: SvgTrackData::Rotation {
                mode: RotationMode::ShortestArc,
                keys: vec![SvgKeyframe::linear(0.0, 0.0)],
            },
        },
        SvgAnimTrack {
            target: SvgTrackTarget::Slot(SlotId::new(1)),
            data: SvgTrackData::SlotVariant(vec![SvgKeyframe::stepped(0.0, Some(VariantId::new(1)))]),
        },
    ];

    let mut clip_b = SvgAnimClip::new(ClipId::new(2), "B", 1.0, 24);
    clip_b.tracks = vec![
        SvgAnimTrack {
            target: SvgTrackTarget::Component(ComponentId::new(2)),
            data: SvgTrackData::Rotation {
                mode: RotationMode::ShortestArc,
                keys: vec![SvgKeyframe::linear(0.0, 1.0)],
            },
        },
        SvgAnimTrack {
            target: SvgTrackTarget::Slot(SlotId::new(1)),
            data: SvgTrackData::SlotVariant(vec![SvgKeyframe::stepped(0.0, Some(VariantId::new(2)))]),
        },
    ];

    let mut clip_c = SvgAnimClip::new(ClipId::new(3), "C", 1.0, 24);
    clip_c.tracks = vec![SvgAnimTrack {
        target: SvgTrackTarget::Component(ComponentId::new(2)),
        data: SvgTrackData::Rotation {
            mode: RotationMode::ShortestArc,
            keys: vec![SvgKeyframe::linear(0.0, 2.0)],
        },
    }];

    let mut clips = HashMap::new();
    clips.insert(clip_a.id, clip_a);
    clips.insert(clip_b.id, clip_b);
    clips.insert(clip_c.id, clip_c);

    let mut layer = SvgAnimLayer::new("Base", LayerBlendMode::Override);
    layer.play(ClipId::new(1), true);
    let mut layers = vec![layer];
    let mut evaluator = SvgPoseEvaluator::new(&rig);

    // Evaluate A at t=0 -> rot=0.0, Mouth=Idle.
    let pose_a = evaluator
        .evaluate(&rig, &mut layers, |id| clips.get(&id), 0.0, false, &[])
        .clone();
    assert_approx(pose_a.components[1].transform.rotation, 0.0, 1e-5);
    assert_eq!(pose_a.slots[0], Some(Some(VariantId::new(1))));

    // Cross-fade A -> B over 1.0s; advance 0.25s -> rot=0.25, discrete still Idle (< 0.5).
    layers[0].cross_fade_from_pose(
        &pose_a,
        ClipId::new(2),
        true,
        1.0,
        DiscreteSwitchPolicy::AtMidpoint,
        EventFilter::DominantOnly,
    );
    let pose_mid1 = evaluator
        .evaluate(&rig, &mut layers, |id| clips.get(&id), 0.25, false, &[])
        .clone();
    assert_approx(pose_mid1.components[1].transform.rotation, 0.25, 1e-4);
    assert_eq!(pose_mid1.slots[0], Some(Some(VariantId::new(1))));

    // Interrupt transition mid-fade to C over 1.0s; advance 0.5s -> lerps from 0.25 to 2.0 = 1.125.
    layers[0].cross_fade_from_pose(
        &pose_mid1,
        ClipId::new(3),
        true,
        1.0,
        DiscreteSwitchPolicy::AtMidpoint,
        EventFilter::DominantOnly,
    );
    let pose_int = evaluator
        .evaluate(&rig, &mut layers, |id| clips.get(&id), 0.5, false, &[])
        .clone();
    assert_approx(pose_int.components[1].transform.rotation, 1.125, 1e-4);

    // Post-blend constraint hook clamps arm rotation to <= FRAC_PI_2 without mutating clips.
    struct MaxArmRotation(f32);
    impl SvgPoseConstraint for MaxArmRotation {
        fn apply(&self, _rig: &SvgRigAsset, pose: &mut SvgPose) {
            pose.components[1].transform.rotation =
                pose.components[1].transform.rotation.min(self.0);
        }
    }
    let clamp = MaxArmRotation(FRAC_PI_2);
    let pose_clamped = evaluator.evaluate(
        &rig,
        &mut layers,
        |id| clips.get(&id),
        0.5,
        false,
        &[&clamp],
    );
    assert_approx(pose_clamped.components[1].transform.rotation, FRAC_PI_2, 1e-4);
}

#[test]
fn golden_pose_and_headless_preview_parity() {
    let (rig, doc) = make_test_rig_and_doc();

    let mut clip = SvgAnimClip::new(ClipId::new(10), "Golden", 2.0, 24);
    clip.tracks = vec![
        SvgAnimTrack {
            target: SvgTrackTarget::Component(ComponentId::new(1)),
            data: SvgTrackData::Translation(vec![
                SvgKeyframe::linear(0.0, Vec2::ZERO),
                SvgKeyframe::linear(2.0, Vec2::new(20.0, -10.0)),
            ]),
        },
        SvgAnimTrack {
            target: SvgTrackTarget::Component(ComponentId::new(2)),
            data: SvgTrackData::Tint(vec![
                SvgKeyframe::linear(0.0, RgbaColor::WHITE),
                SvgKeyframe::linear(2.0, RgbaColor::new(1.0, 0.0, 0.0, 1.0)),
            ]),
        },
        SvgAnimTrack {
            target: SvgTrackTarget::Slot(SlotId::new(1)),
            data: SvgTrackData::SlotVariant(vec![
                SvgKeyframe::stepped(0.0, Some(VariantId::new(1))),
                SvgKeyframe::stepped(0.8, Some(VariantId::new(2))),
            ]),
        },
    ];
    clip.events.push(SvgAnimEvent {
        time: 0.5,
        name: "whoosh".into(),
        kind: EventKind::Gameplay,
        payload: None,
    });
    clip.sort_all();

    let mut clips = HashMap::new();
    clips.insert(clip.id, clip);

    // 1. Evaluate via headless preview API (suppresses gameplay events).
    let mut preview_layers = vec![SvgAnimLayer::new("Base", LayerBlendMode::Override)];
    preview_layers[0].play(ClipId::new(10), false);
    let preview = evaluate_preview(
        &rig,
        &doc,
        1,
        &clips,
        &mut preview_layers,
        1.0,
        Some(SkinId::new(1)),
        None,
        &[],
    );
    assert!(preview.events.is_empty());
    assert!(preview.diagnostics.is_empty());

    // 2. Evaluate via runtime evaluator + SvgRigRuntimeState.
    let mut runtime_layers = vec![SvgAnimLayer::new("Base", LayerBlendMode::Override)];
    runtime_layers[0].play(ClipId::new(10), false);
    let mut evaluator = SvgPoseEvaluator::new(&rig);
    let runtime_pose = evaluator
        .evaluate(&rig, &mut runtime_layers, |id| clips.get(&id), 1.0, true, &[])
        .clone();
    assert_eq!(evaluator.fired_events().len(), 1);
    assert_eq!(evaluator.fired_events()[0].name, "whoosh");

    let mut state = SvgRigRuntimeState::new(&rig);
    state.sync_svg_generation(&rig, &doc, 1);
    state.apply_skin(&rig, Some(SkinId::new(1)));
    apply_pose_to_runtime_state(&rig, &runtime_pose, &mut state);
    let runtime_outputs = state.resolve_to_outputs(&rig).to_vec();

    // 3. Golden-pose assertions & exact parity between preview and runtime.
    assert_eq!(preview.pose, runtime_pose);
    assert_eq!(preview.outputs, runtime_outputs);

    // At t = 1.0s (midpoint): Torso translated (10, -5), ArmR tint (1, 0.5, 0.5, 1), Mouth = Shout.
    assert_vec2_approx(
        preview.pose.components[0].transform.translation,
        Vec2::new(10.0, -5.0),
        1e-4,
    );
    assert_approx(preview.outputs[1].tint.g, 0.5, 1e-4);
    assert!(!preview.outputs[2].visible); // mouth_idle hidden
    assert!(preview.outputs[3].visible); // mouth_shout visible
    let _ = Transform2D::IDENTITY;
}
