use std::collections::HashMap;
use std::f32::consts::FRAC_PI_4;

use glam::{Affine2, Vec2};
use replicant_svg::{SvgDocument, SvgNode, SvgNodeKind, SvgPathGeometry, SvgRect};
use replicant_svg_anim::{
    AimConstraint, AnimCondition, AnimParamValue, ClipId, ComponentId, DiscreteSwitchPolicy,
    EventFilter, GRAPH_SCHEMA_VERSION, GraphIoError, GraphStateId, LayerBlendMode, OnionSkinConfig,
    OnionSkinEvaluator, RotationMode, SvgAnimClip, SvgAnimGraph, SvgAnimTrack, SvgGraphController,
    SvgGraphLayer, SvgGraphState, SvgGraphTransition, SvgKeyframe, SvgNodeBinding,
    SvgPoseEvaluator, SvgRigAsset, SvgRigComponent, SvgTrackData, SvgTrackTarget,
    TwoBoneIkConstraint, compile_clip_to_postcard, compile_graph_to_postcard,
    compile_rig_to_postcard, decode_compiled_clip, decode_compiled_graph, decode_compiled_rig,
    solve_two_bone_ik_2d,
};

fn dummy_path() -> SvgNodeKind {
    SvgNodeKind::Path(SvgPathGeometry {
        contours: Vec::new(),
        fill_rule: replicant_svg::SvgFillRule::NonZero,
        paint_order: replicant_svg::SvgPaintOrder::FillAndStroke,
        fill: None,
        stroke: None,
    })
}

fn make_limb_rig_and_doc() -> (SvgRigAsset, SvgDocument) {
    let nodes = vec![
        SvgNode {
            id: Some("upper_arm".into()),
            label: None,
            parent: None,
            rest_transform: Affine2::IDENTITY,
            local_bounds: SvgRect::from_xywh(0.0, 0.0, 10.0, 2.0),
            opacity: 1.0,
            visible: true,
            kind: dummy_path(),
        },
        SvgNode {
            id: Some("lower_arm".into()),
            label: None,
            parent: Some(0),
            rest_transform: Affine2::from_translation(Vec2::new(10.0, 0.0)),
            local_bounds: SvgRect::from_xywh(0.0, 0.0, 10.0, 2.0),
            opacity: 1.0,
            visible: true,
            kind: dummy_path(),
        },
        SvgNode {
            id: Some("head".into()),
            label: None,
            parent: None,
            rest_transform: Affine2::IDENTITY,
            local_bounds: SvgRect::from_xywh(0.0, 0.0, 8.0, 8.0),
            opacity: 1.0,
            visible: true,
            kind: dummy_path(),
        },
    ];
    let mut map = HashMap::new();
    for (i, n) in nodes.iter().enumerate() {
        if let Some(ref id) = n.id {
            map.insert(id.clone(), i as u32);
        }
    }
    let doc = SvgDocument {
        view_box: SvgRect::from_xywh(0.0, 0.0, 100.0, 100.0),
        content_bounds: SvgRect::from_xywh(0.0, 0.0, 100.0, 100.0),
        nodes,
        node_id_map: map,
        paints: Vec::new(),
        diagnostics: Vec::new(),
    };

    let mut rig = SvgRigAsset::new("LimbRig", "limb.svg");
    rig.components = vec![
        SvgRigComponent {
            id: ComponentId::new(1),
            label: "UpperArm".into(),
            binding: SvgNodeBinding::BySvgId("upper_arm".into()),
            parent: None,
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        },
        SvgRigComponent {
            id: ComponentId::new(2),
            label: "LowerArm".into(),
            binding: SvgNodeBinding::BySvgId("lower_arm".into()),
            parent: Some(ComponentId::new(1)),
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        },
        SvgRigComponent {
            id: ComponentId::new(3),
            label: "Head".into(),
            binding: SvgNodeBinding::BySvgId("head".into()),
            parent: None,
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        },
    ];
    (rig, doc)
}

#[test]
fn anim_graph_ron_roundtrip_transitions_triggers_and_clip_completed() {
    let (rig, _doc) = make_limb_rig_and_doc();

    let s_idle = GraphStateId::new(1);
    let s_run = GraphStateId::new(2);
    let s_attack = GraphStateId::new(3);

    let mut graph = SvgAnimGraph::new("CharacterGraph");
    graph.parameters = vec![
        ("speed".into(), AnimParamValue::Float(0.0)),
        ("attack".into(), AnimParamValue::Trigger(false)),
    ];
    graph.layers.push(SvgGraphLayer {
        name: "Base".into(),
        blend_mode: LayerBlendMode::Override,
        weight: 1.0,
        mask_tags: Vec::new(),
        entry_state: s_idle,
        states: vec![
            SvgGraphState {
                id: s_idle,
                name: "Idle".into(),
                clip: ClipId::new(1),
                looping: true,
                speed: 1.0,
            },
            SvgGraphState {
                id: s_run,
                name: "Run".into(),
                clip: ClipId::new(2),
                looping: true,
                speed: 1.0,
            },
            SvgGraphState {
                id: s_attack,
                name: "Attack".into(),
                clip: ClipId::new(3),
                looping: false,
                speed: 1.0,
            },
        ],
        transitions: vec![
            SvgGraphTransition {
                from: Some(s_idle),
                to: s_run,
                conditions: vec![AnimCondition::FloatGreater {
                    param: "speed".into(),
                    threshold: 0.5,
                }],
                duration: 0.2,
                discrete_policy: DiscreteSwitchPolicy::AtMidpoint,
                event_filter: EventFilter::DominantOnly,
                priority: 1,
            },
            // AnyState -> Attack on trigger (higher priority).
            SvgGraphTransition {
                from: None,
                to: s_attack,
                conditions: vec![AnimCondition::Trigger {
                    param: "attack".into(),
                }],
                duration: 0.1,
                discrete_policy: DiscreteSwitchPolicy::AtStart,
                event_filter: EventFilter::TargetOnly,
                priority: 10,
            },
            // Attack -> Idle when non-looping clip completes.
            SvgGraphTransition {
                from: Some(s_attack),
                to: s_idle,
                conditions: vec![AnimCondition::ClipCompleted],
                duration: 0.1,
                discrete_policy: DiscreteSwitchPolicy::AtMidpoint,
                event_filter: EventFilter::DominantOnly,
                priority: 5,
            },
        ],
    });

    // RON roundtrip & schema check.
    let ron = graph.to_ron_string().expect("serialize graph");
    let decoded = SvgAnimGraph::from_ron_str(&ron).expect("deserialize graph");
    assert_eq!(decoded, graph);
    let bad = ron.replace(
        &format!("schema_version: {GRAPH_SCHEMA_VERSION}"),
        "schema_version: 55",
    );
    assert_eq!(
        SvgAnimGraph::from_ron_str(&bad),
        Err(GraphIoError::UnsupportedSchemaVersion {
            actual: 55,
            max_supported: GRAPH_SCHEMA_VERSION,
        })
    );

    let mut clips = HashMap::new();
    clips.insert(ClipId::new(1), SvgAnimClip::new(ClipId::new(1), "Idle", 1.0, 24));
    clips.insert(ClipId::new(2), SvgAnimClip::new(ClipId::new(2), "Run", 1.0, 24));
    clips.insert(
        ClipId::new(3),
        SvgAnimClip::new(ClipId::new(3), "Attack", 0.3, 24),
    );

    let mut ctrl = SvgGraphController::new(&graph);
    let mut eval = SvgPoseEvaluator::new(&rig);
    assert_eq!(ctrl.active_state(0), Some(s_idle));

    // Set speed = 1.0 -> transitions Idle -> Run.
    ctrl.set_float("speed", 1.0);
    ctrl.step(&graph, &rig, |id| clips.get(&id), &mut eval, 0.05, true, &[]);
    assert_eq!(ctrl.active_state(0), Some(s_run));

    // Fire AnyState trigger -> transitions Run -> Attack and consumes trigger.
    ctrl.fire_trigger("attack");
    ctrl.step(&graph, &rig, |id| clips.get(&id), &mut eval, 0.05, true, &[]);
    assert_eq!(ctrl.active_state(0), Some(s_attack));
    assert_eq!(ctrl.param("attack"), Some(AnimParamValue::Trigger(false)));

    // Advance past 0.3s attack duration -> completes, then next step returns to Idle.
    ctrl.step(&graph, &rig, |id| clips.get(&id), &mut eval, 0.35, true, &[]);
    ctrl.step(&graph, &rig, |id| clips.get(&id), &mut eval, 0.05, true, &[]);
    assert_eq!(ctrl.active_state(0), Some(s_idle));
}

#[test]
fn two_bone_ik_and_aim_constraints_plug_into_evaluator() {
    // Analytic 2-bone IK reaches exact target (10, 10) with L1=10, L2=10.
    let sol = solve_two_bone_ik_2d(Vec2::ZERO, Vec2::new(10.0, 10.0), 10.0, 10.0, true);
    assert!((sol.end_pos - Vec2::new(10.0, 10.0)).length() < 1e-3);

    // Hyper-extended target clamps safely without NaN.
    let stretched = solve_two_bone_ik_2d(Vec2::ZERO, Vec2::new(100.0, 0.0), 10.0, 10.0, true);
    assert!(stretched.end_pos.is_finite());
    assert!((stretched.end_pos.x - 20.0).abs() < 1e-2);

    // Plug TwoBoneIkConstraint + AimConstraint into SvgPoseEvaluator.
    let (rig, _doc) = make_limb_rig_and_doc();
    let clip = SvgAnimClip::new(ClipId::new(1), "Idle", 1.0, 24);
    let mut clips = HashMap::new();
    clips.insert(clip.id, clip);

    let mut layers = vec![replicant_svg_anim::SvgAnimLayer::new(
        "Base",
        LayerBlendMode::Override,
    )];
    layers[0].play(ClipId::new(1), true);

    let ik = TwoBoneIkConstraint {
        upper_component: ComponentId::new(1),
        lower_component: ComponentId::new(2),
        upper_length: 10.0,
        lower_length: 10.0,
        root_position: Vec2::ZERO,
        target_position: Vec2::new(10.0, 10.0),
        bend_positive: true,
        weight: 1.0,
    };
    let aim = AimConstraint {
        component: ComponentId::new(3),
        origin: Vec2::ZERO,
        target: Vec2::new(10.0, 10.0), // 45 deg = FRAC_PI_4
        aim_axis_offset: 0.0,
        min_angle: Some(-0.5),
        max_angle: Some(0.5), // clamps FRAC_PI_4 (~0.785) -> 0.5
        weight: 1.0,
    };

    let mut eval = SvgPoseEvaluator::new(&rig);
    let pose = eval.evaluate(&rig, &mut layers, |id| clips.get(&id), 0.1, false, &[&ik, &aim]);
    assert!((pose.components[0].transform.rotation - sol.upper_angle).abs() < 1e-4);
    assert!((pose.components[1].transform.rotation - sol.lower_local_angle).abs() < 1e-4);
    assert!((pose.components[2].transform.rotation - 0.5).abs() < 1e-4);
    let _ = FRAC_PI_4;
}

#[test]
fn non_mutating_onion_skinning_emits_tinted_past_and_future_passes() {
    let (rig, doc) = make_limb_rig_and_doc();
    let mut clip = SvgAnimClip::new(ClipId::new(1), "Swing", 1.0, 10);
    clip.tracks.push(SvgAnimTrack {
        target: SvgTrackTarget::Component(ComponentId::new(1)),
        data: SvgTrackData::Rotation {
            mode: RotationMode::ShortestArc,
            keys: vec![
                SvgKeyframe::linear(0.0, 0.0),
                SvgKeyframe::linear(1.0, 1.0),
            ],
        },
    });

    let cfg = OnionSkinConfig {
        enabled: true,
        prev_frames: 2,
        next_frames: 2,
        frame_step: 1,
        ..OnionSkinConfig::default()
    };

    let mut onion = OnionSkinEvaluator::new();
    let passes = onion.evaluate(&rig, &doc, 1, &clip, 0.5, false, None, &cfg, &[]);
    assert_eq!(passes.len(), 4);
    assert_eq!(passes[0].frame_offset, -2);
    assert_eq!(passes[1].frame_offset, -1);
    assert_eq!(passes[2].frame_offset, 1);
    assert_eq!(passes[3].frame_offset, 2);

    // Nearest ghost (-1) is more opaque than furthest ghost (-2).
    assert!(passes[1].opacity > passes[0].opacity);
    assert!(passes[2].opacity > passes[3].opacity);
    // Past frames use cool blue tint, future frames use warm green tint.
    assert_eq!(passes[0].tint, cfg.prev_tint);
    assert_eq!(passes[2].tint, cfg.next_tint);
}

#[test]
fn compiled_postcard_roundtrips_and_verifies_svg_source_hash() {
    let (rig, _doc) = make_limb_rig_and_doc();
    let svg_v1 = b"<svg id='v1'/>";
    let svg_v2 = b"<svg id='v2'/>";

    let rig_bytes = compile_rig_to_postcard(&rig, Some(svg_v1)).expect("compile rig");
    let decoded_rig = decode_compiled_rig(&rig_bytes).expect("decode rig");
    assert_eq!(decoded_rig.rig, rig);
    assert!(decoded_rig.matches_svg_bytes(svg_v1));
    assert!(!decoded_rig.matches_svg_bytes(svg_v2));

    let clip = SvgAnimClip::new(ClipId::new(7), "Jump", 0.5, 24);
    let clip_bytes = compile_clip_to_postcard(&clip).expect("compile clip");
    assert_eq!(decode_compiled_clip(&clip_bytes).unwrap().clip, clip);

    let graph = SvgAnimGraph::new("HeroGraph");
    let graph_bytes = compile_graph_to_postcard(&graph).expect("compile graph");
    assert_eq!(decode_compiled_graph(&graph_bytes).unwrap().graph, graph);
}
