use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, FRAC_PI_6};

use glam::{Affine2, Vec2};
use replicant_svg::{
    SvgDocument, SvgLoadLimits, SvgNode, SvgNodeKind, SvgPathGeometry, SvgRect, parse_svg,
};
use replicant_svg_anim::{
    ComponentId, RIG_SCHEMA_VERSION, RgbaColor, RigBindingDiagnostic, RigIoError,
    RigValidationDiagnostic, SkinId, SlotId, SocketId, SvgComponentVisibility, SvgNodeBinding,
    SvgRigAsset, SvgRigComponent, SvgRigRuntimeState, SvgSkin, SvgSlot, SvgSlotVariant, SvgSocket,
    Transform2D, VariantId, compose_local_animation_transform, conjugate_to_document_delta,
    invert_affine2_checked, validate_rig, validate_rig_with_document,
};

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

fn dummy_group_kind() -> SvgNodeKind {
    SvgNodeKind::Group {
        has_isolation: false,
        clip_path: None,
    }
}

fn make_doc(nodes: Vec<SvgNode>) -> SvgDocument {
    let mut node_id_map = HashMap::new();
    for (idx, n) in nodes.iter().enumerate() {
        if let Some(ref id) = n.id
            && !id.is_empty()
        {
            node_id_map.entry(id.clone()).or_insert(idx as u32);
        }
    }
    SvgDocument {
        view_box: SvgRect::from_xywh(0.0, 0.0, 100.0, 100.0),
        content_bounds: SvgRect::from_xywh(0.0, 0.0, 100.0, 100.0),
        nodes,
        node_id_map,
        paints: Vec::new(),
        diagnostics: Vec::new(),
    }
}

fn make_node(
    id: Option<&str>,
    parent: Option<u32>,
    rest_transform: Affine2,
    kind: SvgNodeKind,
) -> SvgNode {
    SvgNode {
        id: id.map(str::to_string),
        label: None,
        parent,
        rest_transform,
        local_bounds: SvgRect::from_xywh(0.0, 0.0, 10.0, 10.0),
        opacity: 1.0,
        visible: true,
        kind,
    }
}

#[test]
fn ron_roundtrip_and_schema_version_check() {
    let mut rig = SvgRigAsset::new("Hero", "assets/hero.svg");
    rig.components.push(SvgRigComponent {
        id: ComponentId::new(1),
        label: "Torso".into(),
        binding: SvgNodeBinding::BySvgId("g_torso".into()),
        parent: None,
        pivot: Vec2::new(5.0, 10.0),
        default_visible: true,
        tags: vec!["body".into()],
    });
    rig.components.push(SvgRigComponent {
        id: ComponentId::new(2),
        label: "Sword".into(),
        binding: SvgNodeBinding::BySvgId("g_sword".into()),
        parent: Some(ComponentId::new(1)),
        pivot: Vec2::new(0.0, 2.0),
        default_visible: true,
        tags: vec!["weapon".into()],
    });
    rig.slots.push(SvgSlot {
        id: SlotId::new(1),
        name: "Weapon".into(),
        variants: vec![SvgSlotVariant {
            id: VariantId::new(1),
            name: "Sword".into(),
            components: vec![ComponentId::new(2)],
        }],
        default_variant: Some(VariantId::new(1)),
    });
    rig.skins.push(SvgSkin {
        id: SkinId::new(1),
        name: "Default".into(),
        slot_selections: vec![(SlotId::new(1), Some(VariantId::new(1)))],
        component_visibility: vec![(ComponentId::new(1), true)],
        component_tints: vec![(ComponentId::new(1), RgbaColor::new(1.0, 0.9, 0.9, 1.0))],
    });
    rig.sockets.push(SvgSocket {
        id: SocketId::new(1),
        name: "HandSocket".into(),
        component: ComponentId::new(1),
        local_offset: Transform2D::from_translation(Vec2::new(4.0, 6.0)),
    });

    assert!(validate_rig(&rig).is_empty());

    let ron_str = rig.to_ron_string().expect("serialize rig");
    let decoded = SvgRigAsset::from_ron_str(&ron_str).expect("deserialize rig");
    assert_eq!(decoded, rig);

    // Future schema version must be rejected.
    let bad_version = ron_str.replace(
        &format!("schema_version: {RIG_SCHEMA_VERSION}"),
        "schema_version: 99",
    );
    assert_eq!(
        SvgRigAsset::from_ron_str(&bad_version),
        Err(RigIoError::UnsupportedSchemaVersion {
            actual: 99,
            max_supported: RIG_SCHEMA_VERSION,
        })
    );
}

#[test]
fn auto_discovery_from_real_svg_conventions() {
    let svg_src = br##"
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
      <g id="torso" transform="translate(10, 20)">
        <rect x="0" y="0" width="20" height="30" fill="#cccccc" />
        <g id="arm_l" transform="translate(20, 5)">
          <rect x="0" y="0" width="10" height="20" fill="#888888" />
        </g>
        <circle id="pivot:arm_l" cx="20" cy="5" r="1" fill="#ff0000" />
        <g id="slot:weapon/sword">
          <rect x="0" y="0" width="4" height="25" fill="#00ff00" />
        </g>
        <g id="slot:weapon/bow">
          <rect x="0" y="0" width="8" height="25" fill="#0000ff" />
        </g>
      </g>
    </svg>
    "##;

    let doc = parse_svg(svg_src, &SvgLoadLimits::default()).expect("parse svg");
    let rig = SvgRigAsset::from_svg_document("Character", "character.svg", &doc);

    assert!(validate_rig_with_document(&rig, &doc).is_empty());

    // `pivot:arm_l` is at (20, 5) in torso space, which is (0, 0) in arm_l local space.
    let arm = rig.component_by_label("arm_l").expect("arm_l component");
    assert_vec2_approx(arm.pivot, Vec2::new(0.0, 0.0), 1e-3);

    // Helper pivot node is hidden by default.
    let helper = rig
        .component_by_label("pivot:arm_l")
        .expect("pivot helper component");
    assert!(!helper.default_visible);

    // `slot:weapon/sword` and `slot:weapon/bow` auto-grouped into a mutually exclusive slot.
    let weapon_slot = rig.slot_by_name("weapon").expect("weapon slot");
    assert_eq!(weapon_slot.variants.len(), 2);
    assert_eq!(weapon_slot.variants[0].name, "sword");
    assert_eq!(weapon_slot.variants[1].name, "bow");
    assert_eq!(weapon_slot.default_variant, Some(weapon_slot.variants[0].id));
}

#[test]
fn nested_pivot_transforms_preserve_authored_and_avoid_double_parent() {
    // Parent node: translated (10, 20), rotated 30 deg, scaled (2, 1.5).
    let w_parent = Affine2::from_scale_angle_translation(
        Vec2::new(2.0, 1.5),
        FRAC_PI_6, // 30 deg
        Vec2::new(10.0, 20.0),
    );
    // Child node local rest transform relative to parent.
    let l_child = Affine2::from_scale_angle_translation(
        Vec2::new(0.8, 1.2),
        -0.35,
        Vec2::new(5.0, -3.0),
    );
    let w_child = w_parent * l_child;

    let pivot_p = Vec2::new(3.0, 4.0);
    let pivot_c = Vec2::new(1.0, 2.0);

    let anim_p = Transform2D::new(Vec2::new(2.0, -1.0), FRAC_PI_2, Vec2::new(-1.0, 2.0));
    let anim_c = Transform2D::new(Vec2::new(-0.5, 3.0), 0.75, Vec2::new(1.5, 0.5));

    let m_p = compose_local_animation_transform(pivot_p, anim_p);
    let m_c = compose_local_animation_transform(pivot_c, anim_c);

    // Pivot invariance check when translation is zero: pivot stays fixed.
    let m_rot_only = compose_local_animation_transform(
        pivot_p,
        Transform2D::new(Vec2::ZERO, FRAC_PI_2, Vec2::new(2.0, -1.0)),
    );
    assert_vec2_approx(m_rot_only.transform_point2(pivot_p), pivot_p, 1e-5);

    let delta_p = conjugate_to_document_delta(w_parent, invert_affine2_checked(w_parent), m_p);
    let delta_c = conjugate_to_document_delta(w_child, invert_affine2_checked(w_child), m_c);

    // Simulate `eval_node_hierarchy_and_bounds`: tf[child] = tf[parent] * local_delta[child].
    let tf_child = delta_p * delta_c;

    // Arbitrary vertex in child-local space, baked into document space as `w_child * p_local`.
    let p_local = Vec2::new(7.0, -4.0);
    let p_doc_baked = w_child.transform_point2(p_local);

    let actual_world = tf_child.transform_point2(p_doc_baked);
    let expected_world = (w_parent * m_p * l_child * m_c).transform_point2(p_local);

    assert_vec2_approx(actual_world, expected_world, 1e-4);
}

#[test]
fn hot_reload_rebinds_indices_preserves_state_and_reports_diagnostics() {
    let doc_gen1 = make_doc(vec![
        make_node(Some("root"), None, Affine2::IDENTITY, dummy_group_kind()),
        make_node(
            Some("arm"),
            Some(0),
            Affine2::from_translation(Vec2::new(10.0, 0.0)),
            dummy_group_kind(),
        ),
        make_node(
            Some("sword"),
            Some(1),
            Affine2::IDENTITY,
            dummy_path_kind(),
        ),
    ]);

    let mut rig = SvgRigAsset::new("Knight", "knight.svg");
    rig.components = vec![
        SvgRigComponent {
            id: ComponentId::new(1),
            label: "Root".into(),
            binding: SvgNodeBinding::BySvgId("root".into()),
            parent: None,
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        },
        SvgRigComponent {
            id: ComponentId::new(2),
            label: "Arm".into(),
            binding: SvgNodeBinding::BySvgId("arm".into()),
            parent: Some(ComponentId::new(1)),
            pivot: Vec2::new(2.0, 3.0),
            default_visible: true,
            tags: Vec::new(),
        },
        SvgRigComponent {
            id: ComponentId::new(3),
            label: "Sword".into(),
            binding: SvgNodeBinding::BySvgId("sword".into()),
            parent: Some(ComponentId::new(2)),
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        },
    ];

    let mut state = SvgRigRuntimeState::new(&rig);
    assert!(state.sync_svg_generation(&rig, &doc_gen1, 1));
    assert!(!state.sync_svg_generation(&rig, &doc_gen1, 1));
    assert!(state.binding_cache().is_healthy());
    assert_eq!(state.binding_cache().node_index(1), Some(1));
    assert_eq!(state.binding_cache().node_index(2), Some(2));

    // Apply runtime transform and visibility override before hot reload.
    state.set_component_transform(&rig, ComponentId::new(2), Transform2D::from_rotation(0.5));
    state.set_component_visible_runtime(&rig, ComponentId::new(3), Some(false));

    // Gen 2: reorder nodes, turn `arm` into a leaf path (with child Sword), duplicate `sword`,
    // and make `root` have a singular rest transform.
    let doc_gen2 = make_doc(vec![
        make_node(Some("extra"), None, Affine2::IDENTITY, dummy_path_kind()),
        make_node(
            Some("sword"),
            None,
            Affine2::IDENTITY,
            dummy_path_kind(),
        ),
        make_node(
            Some("sword"),
            None,
            Affine2::IDENTITY,
            dummy_path_kind(),
        ),
        make_node(
            Some("root"),
            None,
            Affine2::from_scale(Vec2::ZERO),
            dummy_group_kind(),
        ),
        make_node(
            Some("arm"),
            Some(3),
            Affine2::IDENTITY,
            dummy_path_kind(),
        ),
    ]);

    assert!(state.sync_svg_generation(&rig, &doc_gen2, 2));
    // `arm` moved from index 1 -> 4, `root` moved from 0 -> 3, `sword` failed closed due to duplicate ID.
    assert_eq!(state.binding_cache().node_index(0), Some(3));
    assert_eq!(state.binding_cache().node_index(1), Some(4));
    assert_eq!(state.binding_cache().node_index(2), None);

    let diags = state.binding_diagnostics();
    assert!(diags.contains(&RigBindingDiagnostic::SingularRestTransform {
        component: ComponentId::new(1),
        node_index: 3,
    }));
    assert!(diags.contains(&RigBindingDiagnostic::GroupBecameLeafPath {
        component: ComponentId::new(2),
        node_index: 4,
    }));
    assert!(diags.contains(&RigBindingDiagnostic::DuplicateSvgId {
        component: ComponentId::new(3),
        svg_id: "sword".into(),
        occurrences: 2,
    }));

    // Singular root falls back to Affine2::IDENTITY cleanly.
    let outputs = state.resolve_to_outputs(&rig);
    assert_eq!(outputs.len(), 2); // `sword` is unbound so omitted.
    assert_eq!(outputs[0].node_index, 3);
    assert_eq!(outputs[0].transform, Affine2::IDENTITY);
    // Steady-state dirty check: immediately clean after resolve.
    assert!(!state.is_dirty());
}

#[test]
fn multi_source_visibility_slots_and_deterministic_skins() {
    // Direct multi-source precedence unit check.
    let mut v = SvgComponentVisibility::new(false);
    assert!(!v.resolve());
    v.skin_visible = Some(true);
    assert!(v.resolve());
    v.runtime_override = Some(false);
    assert!(!v.resolve());
    v.animation_override = Some(true);
    assert!(v.resolve());
    v.editor_override = Some(false);
    assert!(!v.resolve());
    assert!(v.resolve_runtime()); // Editor override never mutates runtime resolution.

    // Full rig with 2-component variant + 1-component variant + independent cape + 2 skins.
    let doc = make_doc(vec![
        make_node(Some("sword_blade"), None, Affine2::IDENTITY, dummy_path_kind()),
        make_node(Some("sword_hilt"), None, Affine2::IDENTITY, dummy_path_kind()),
        make_node(Some("bow"), None, Affine2::IDENTITY, dummy_path_kind()),
        make_node(Some("cape"), None, Affine2::IDENTITY, dummy_path_kind()),
    ]);

    let c_blade = ComponentId::new(1);
    let c_hilt = ComponentId::new(2);
    let c_bow = ComponentId::new(3);
    let c_cape = ComponentId::new(4);

    let s_weapon = SlotId::new(1);
    let v_sword = VariantId::new(1);
    let v_bow = VariantId::new(2);

    let skin_archer = SkinId::new(1);
    let skin_tinted = SkinId::new(2);

    let mut rig = SvgRigAsset::new("Fighter", "fighter.svg");
    rig.components = vec![
        SvgRigComponent {
            id: c_blade,
            label: "SwordBlade".into(),
            binding: SvgNodeBinding::BySvgId("sword_blade".into()),
            parent: None,
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        },
        SvgRigComponent {
            id: c_hilt,
            label: "SwordHilt".into(),
            binding: SvgNodeBinding::BySvgId("sword_hilt".into()),
            parent: None,
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        },
        SvgRigComponent {
            id: c_bow,
            label: "Bow".into(),
            binding: SvgNodeBinding::BySvgId("bow".into()),
            parent: None,
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        },
        SvgRigComponent {
            id: c_cape,
            label: "Cape".into(),
            binding: SvgNodeBinding::BySvgId("cape".into()),
            parent: None,
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        },
    ];
    rig.slots.push(SvgSlot {
        id: s_weapon,
        name: "Weapon".into(),
        variants: vec![
            SvgSlotVariant {
                id: v_sword,
                name: "Sword".into(),
                components: vec![c_blade, c_hilt],
            },
            SvgSlotVariant {
                id: v_bow,
                name: "Bow".into(),
                components: vec![c_bow],
            },
        ],
        default_variant: Some(v_sword),
    });
    rig.skins.push(SvgSkin {
        id: skin_archer,
        name: "Archer".into(),
        slot_selections: vec![(s_weapon, Some(v_bow))],
        component_visibility: vec![(c_cape, false)],
        component_tints: Vec::new(),
    });
    rig.skins.push(SvgSkin {
        id: skin_tinted,
        name: "TintedDefault".into(),
        slot_selections: Vec::new(), // Unspecified -> must reset to rig default (v_sword)!
        component_visibility: Vec::new(), // Unspecified -> cape must reset to true!
        component_tints: vec![(c_cape, RgbaColor::new(1.0, 0.2, 0.2, 1.0))],
    });

    assert!(validate_rig_with_document(&rig, &doc).is_empty());

    let mut state = SvgRigRuntimeState::new(&rig);
    state.sync_svg_generation(&rig, &doc, 1);

    // Default state: Sword (blade + hilt) visible, Bow hidden, Cape visible.
    let vis_map = |s: &mut SvgRigRuntimeState| -> [bool; 4] {
        let out = s.resolve_to_outputs(&rig);
        [out[0].visible, out[1].visible, out[2].visible, out[3].visible]
    };
    assert_eq!(vis_map(&mut state), [true, true, false, true]);

    // Apply Archer skin: Bow visible, Sword hidden, Cape hidden.
    state.apply_skin(&rig, Some(skin_archer));
    assert_eq!(vis_map(&mut state), [false, false, true, false]);

    // Switch to TintedDefault skin: MUST deterministically reset slot & cape to rig defaults!
    state.apply_skin(&rig, Some(skin_tinted));
    assert_eq!(vis_map(&mut state), [true, true, false, true]);
    assert_eq!(
        state.cached_outputs()[3].tint,
        RgbaColor::new(1.0, 0.2, 0.2, 1.0)
    );

    // Runtime override: explicitly hide entire Weapon slot (`Some(None)`).
    state.set_slot_runtime_override(&rig, s_weapon, Some(None));
    assert_eq!(vis_map(&mut state), [false, false, false, true]);

    // Editor Solo on Cape: non-destructive; clearing restores exact runtime state.
    state.set_slot_runtime_override(&rig, s_weapon, Some(Some(v_bow)));
    assert_eq!(vis_map(&mut state), [false, false, true, true]);
    state.set_editor_solo(&rig, &[c_cape]);
    assert_eq!(vis_map(&mut state), [false, false, false, true]);
    state.clear_editor_overrides();
    assert_eq!(vis_map(&mut state), [false, false, true, true]);
}

#[test]
fn rig_validation_catches_slot_skin_and_hierarchy_errors() {
    let doc = make_doc(vec![
        make_node(Some("outer"), None, Affine2::IDENTITY, dummy_group_kind()),
        make_node(Some("inner"), Some(0), Affine2::IDENTITY, dummy_path_kind()),
    ]);

    let c1 = ComponentId::new(1);
    let c2 = ComponentId::new(2);
    let c_missing = ComponentId::new(99);

    let mut rig = SvgRigAsset::new("Broken", "broken.svg");
    rig.components = vec![
        SvgRigComponent {
            id: c1,
            label: "Outer".into(),
            binding: SvgNodeBinding::BySvgId("outer".into()),
            parent: Some(c2), // Cycle with c2!
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        },
        SvgRigComponent {
            id: c2,
            label: "Inner".into(),
            binding: SvgNodeBinding::BySvgId("inner".into()),
            parent: Some(c1),
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        },
    ];
    rig.slots = vec![
        SvgSlot {
            id: SlotId::new(1),
            name: "OuterSlot".into(),
            variants: vec![SvgSlotVariant {
                id: VariantId::new(1),
                name: "A".into(),
                components: vec![c1],
            }],
            default_variant: Some(VariantId::new(42)), // Invalid default
        },
        SvgSlot {
            id: SlotId::new(2),
            name: "InnerSlot".into(),
            variants: vec![SvgSlotVariant {
                id: VariantId::new(1),
                name: "B".into(),
                components: vec![c2, c1, c_missing], // c1 in multiple slots + missing c99 + nested under c1
            }],
            default_variant: None,
        },
    ];
    rig.sockets.push(SvgSocket {
        id: SocketId::new(1),
        name: "BadSocket".into(),
        component: c_missing,
        local_offset: Transform2D::IDENTITY,
    });

    let diags = validate_rig_with_document(&rig, &doc);
    assert!(diags.contains(&RigValidationDiagnostic::ComponentParentCycle { component: c1 }));
    assert!(diags.contains(&RigValidationDiagnostic::InvalidDefaultVariant {
        slot: SlotId::new(1),
        variant: VariantId::new(42),
    }));
    assert!(diags.contains(&RigValidationDiagnostic::ComponentInMultipleSlots {
        component: c1,
        first_slot: SlotId::new(1),
        second_slot: SlotId::new(2),
    }));
    assert!(diags.contains(&RigValidationDiagnostic::MissingSlotVariantComponent {
        slot: SlotId::new(2),
        variant: VariantId::new(1),
        component: c_missing,
    }));
    assert!(diags.contains(&RigValidationDiagnostic::NestedSlotConflict {
        outer_slot: SlotId::new(1),
        inner_slot: SlotId::new(2),
        outer_component: c1,
        inner_component: c2,
    }));
    assert!(diags.contains(&RigValidationDiagnostic::SocketMissingComponent {
        socket: SocketId::new(1),
        component: c_missing,
    }));
}

#[test]
fn editor_solo_keeps_ancestors_and_descendants_visible() {
    let doc = make_doc(vec![
        make_node(Some("layer1"), None, Affine2::IDENTITY, dummy_group_kind()),
        make_node(Some("g_arm"), Some(0), Affine2::IDENTITY, dummy_group_kind()),
        make_node(Some("path_hand"), Some(1), Affine2::IDENTITY, dummy_path_kind()),
        make_node(Some("path_other"), Some(0), Affine2::IDENTITY, dummy_path_kind()),
    ]);

    let c_layer = ComponentId::new(1);
    let c_arm = ComponentId::new(2);
    let c_hand = ComponentId::new(3);
    let c_other = ComponentId::new(4);

    let mut rig = SvgRigAsset::new("Nested", "nested.svg");
    rig.components = vec![
        SvgRigComponent {
            id: c_layer,
            label: "layer1".into(),
            binding: SvgNodeBinding::BySvgId("layer1".into()),
            parent: None,
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        },
        SvgRigComponent {
            id: c_arm,
            label: "g_arm".into(),
            binding: SvgNodeBinding::BySvgId("g_arm".into()),
            parent: Some(c_layer),
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        },
        SvgRigComponent {
            id: c_hand,
            label: "path_hand".into(),
            binding: SvgNodeBinding::BySvgId("path_hand".into()),
            parent: Some(c_arm),
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        },
        SvgRigComponent {
            id: c_other,
            label: "path_other".into(),
            binding: SvgNodeBinding::BySvgId("path_other".into()),
            parent: Some(c_layer),
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: Vec::new(),
        },
    ];

    let mut state = SvgRigRuntimeState::new(&rig);
    state.sync_svg_generation(&rig, &doc, 1);

    // Soloing leaf `path_hand` keeps ancestors (`layer1`, `g_arm`) visible and hides `path_other`.
    state.set_editor_solo(&rig, &[c_hand]);
    let out = state.resolve_to_outputs(&rig);
    assert!(out[0].visible); // layer1 (ancestor)
    assert!(out[1].visible); // g_arm (ancestor)
    assert!(out[2].visible); // path_hand (soloed)
    assert!(!out[3].visible); // path_other (hidden)

    // Soloing group `g_arm` keeps ancestor `layer1` AND descendant `path_hand` visible, hides `path_other`.
    state.set_editor_solo(&rig, &[c_arm]);
    let out = state.resolve_to_outputs(&rig);
    assert!(out[0].visible); // layer1 (ancestor)
    assert!(out[1].visible); // g_arm (soloed)
    assert!(out[2].visible); // path_hand (descendant)
    assert!(!out[3].visible); // path_other (hidden)
}

#[test]
fn from_svg_document_uses_original_labels_while_preserving_bindings_and_conventions() {
    let svg = r##"
        <svg xmlns="http://www.w3.org/2000/svg"
             xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
             viewBox="0 0 100 100">
            <g id="g_body" inkscape:label="Hero Torso">
                <rect id="rect_arm" data-name="Right Arm" x="10" y="10" width="20" height="20" fill="#ff0000"/>
                <circle id="pivot:rect_arm" cx="12" cy="12" r="1" fill="#00ff00"/>
                <rect id="slot:mouth/happy" inkscape:label="Happy Smile" x="20" y="20" width="5" height="5" fill="#0000ff"/>
                <rect id="slot:mouth/sad" x="20" y="20" width="5" height="5" fill="#0000ff"/>
            </g>
        </svg>
    "##;
    let doc = replicant_svg::parse_svg(svg.as_bytes(), &replicant_svg::SvgLoadLimits::default())
        .expect("parse svg");
    let rig = SvgRigAsset::from_svg_document("Hero", "hero.svg", &doc);

    let body = rig
        .components
        .iter()
        .find(|c| c.binding == SvgNodeBinding::BySvgId("g_body".into()))
        .expect("g_body");
    assert_eq!(body.label, "Hero Torso");

    let arm = rig
        .components
        .iter()
        .find(|c| c.binding == SvgNodeBinding::BySvgId("rect_arm".into()))
        .expect("rect_arm");
    assert_eq!(arm.label, "Right Arm");
    assert!((arm.pivot - Vec2::new(12.0, 12.0)).length() < 1e-2);

    let mouth_happy = rig
        .components
        .iter()
        .find(|c| c.binding == SvgNodeBinding::BySvgId("slot:mouth/happy".into()))
        .expect("slot:mouth/happy");
    assert_eq!(mouth_happy.label, "Happy Smile");

    let mouth_sad = rig
        .components
        .iter()
        .find(|c| c.binding == SvgNodeBinding::BySvgId("slot:mouth/sad".into()))
        .expect("slot:mouth/sad");
    assert_eq!(mouth_sad.label, "mouth/sad");

    let slot = rig.slot_by_name("mouth").expect("mouth slot");
    assert_eq!(slot.variants.len(), 2);
}

#[test]
fn reparented_rig_hierarchy_inherits_transforms_with_zero_rest_jump() {
    // SVG XML: `torso` (idx 0) and `arm` (idx 1) are siblings; `group_a` (idx 2) contains `hat` (idx 3).
    let doc = make_doc(vec![
        make_node(
            Some("torso"),
            None,
            Affine2::from_translation(Vec2::new(10.0, 20.0)),
            dummy_path_kind(),
        ),
        make_node(
            Some("arm"),
            None,
            Affine2::from_translation(Vec2::new(30.0, 20.0)),
            dummy_path_kind(),
        ),
        make_node(
            Some("group_a"),
            None,
            Affine2::IDENTITY,
            SvgNodeKind::Group {
                has_isolation: false,
                clip_path: None,
            },
        ),
        make_node(
            Some("hat"),
            Some(2),
            Affine2::from_translation(Vec2::new(10.0, 5.0)),
            dummy_path_kind(),
        ),
    ]);

    let mut rig = SvgRigAsset::from_svg_document("Hero", "hero.svg", &doc);
    let c_torso = rig.components[0].id;
    let c_arm = rig.components[1].id;
    let c_group_a = rig.components[2].id;
    let c_hat = rig.components[3].id;

    // Reparent sibling `arm` under `torso`, and unparent `hat` from `group_a` to root.
    rig.components[1].parent = Some(c_torso);
    rig.components[3].parent = None;

    // Round-trip through RON to verify persistence.
    let ron = rig.to_ron_string().expect("serialize");
    let rig = SvgRigAsset::from_ron_str(&ron).expect("deserialize");
    assert_eq!(rig.component(c_arm).unwrap().parent, Some(c_torso));
    assert_eq!(rig.component(c_hat).unwrap().parent, None);

    let mut state = SvgRigRuntimeState::new(&rig);
    state.sync_svg_generation(&rig, &doc, 1);
    assert!(state.binding_cache().is_healthy());

    // 1. Rest pose: zero visual jump (all emitted deltas are Identity).
    let rest_out = state.resolve_to_outputs(&rig);
    for out in rest_out {
        assert!((out.transform.translation - Vec2::ZERO).length() < 1e-5);
        assert!((out.transform.matrix2.x_axis - Vec2::X).length() < 1e-5);
        assert!((out.transform.matrix2.y_axis - Vec2::Y).length() < 1e-5);
    }

    // 2. Translate `torso` by (+15, -5) and `group_a` by (+100, +50).
    state.set_component_transform(&rig, c_torso, Transform2D::from_translation(Vec2::new(15.0, -5.0)));
    state.set_component_transform(
        &rig,
        c_group_a,
        Transform2D::from_translation(Vec2::new(100.0, 50.0)),
    );
    let outputs = state.resolve_to_outputs(&rig);

    // Helper: simulate renderer's SVG-tree accumulation `E_svg(n) = E_svg(svg_parent) * O(n)`.
    let eval_svg_eff = |node_idx: u32| -> Affine2 {
        let mut chain = Vec::new();
        let mut cur = Some(node_idx);
        while let Some(i) = cur {
            chain.push(i);
            cur = doc.nodes[i as usize].parent;
        }
        chain.reverse();
        let mut acc = Affine2::IDENTITY;
        for i in chain {
            if let Some(o) = outputs.iter().find(|o| o.node_index == i) {
                acc *= o.transform;
            }
        }
        acc
    };

    // `arm` (reparented under `torso`) inherits `torso`'s (+15, -5) delta!
    let arm_eff = eval_svg_eff(1);
    assert!((arm_eff.translation - Vec2::new(15.0, -5.0)).length() < 1e-4);

    // `hat` (unparented from `group_a`) stays at (0, 0) despite `group_a` moving (+100, +50)!
    let hat_eff = eval_svg_eff(3);
    assert!((hat_eff.translation - Vec2::ZERO).length() < 1e-4);

    // 3. Singular SVG parent (`group_a` scaled to 0) does not produce NaN/Inf on unparented `hat`.
    state.set_component_transform(&rig, c_group_a, Transform2D::from_scale(Vec2::ZERO));
    let singular_out = state.resolve_to_outputs(&rig);
    let hat_out = singular_out.iter().find(|o| o.node_index == 3).unwrap();
    assert!(hat_out.transform.translation.is_finite());
    assert!(hat_out.transform.matrix2.x_axis.is_finite());
    assert!(hat_out.transform.matrix2.y_axis.is_finite());
}

#[test]
fn sync_from_svg_document_updates_raw_id_labels_and_adds_new_layers() {
    let svg_v1 = r##"
        <svg xmlns="http://www.w3.org/2000/svg"
             xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
             viewBox="0 0 100 100">
            <g id="layer1">
                <g id="g30">
                    <rect id="path1" x="10" y="10" width="10" height="10" fill="#ff0000"/>
                </g>
            </g>
        </svg>
    "##;
    let doc_v1 =
        replicant_svg::parse_svg(svg_v1.as_bytes(), &replicant_svg::SvgLoadLimits::default())
            .expect("parse v1");
    let mut rig = SvgRigAsset::from_svg_document("Froind", "Froind.svg", &doc_v1);
    // Simulate a user renaming `path1` manually in the editor.
    rig.components
        .iter_mut()
        .find(|c| c.binding == SvgNodeBinding::BySvgId("path1".into()))
        .unwrap()
        .label = "Custom Hand".into();

    // User labels `layer1` & `g30` in Inkscape and adds a new `layer2` (`RightEye`).
    let svg_v2 = r##"
        <svg xmlns="http://www.w3.org/2000/svg"
             xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
             viewBox="0 0 100 100">
            <g id="layer1" inkscape:label="Layer 1">
                <g id="g30" inkscape:label="LeftArm">
                    <rect id="path1" inkscape:label="IgnoredOverCustom" x="10" y="10" width="10" height="10" fill="#ff0000"/>
                </g>
            </g>
            <g id="layer2" inkscape:label="RightEye">
                <rect id="path2" x="40" y="10" width="8" height="8" fill="#00ff00"/>
            </g>
        </svg>
    "##;
    let doc_v2 =
        replicant_svg::parse_svg(svg_v2.as_bytes(), &replicant_svg::SvgLoadLimits::default())
            .expect("parse v2");

    let (updated, added) = rig.sync_from_svg_document(&doc_v2);
    assert_eq!(updated, 2); // `layer1` -> "Layer 1", `g30` -> "LeftArm"
    assert_eq!(added, 2); // `layer2` ("RightEye") and `path2`

    assert_eq!(
        rig.components
            .iter()
            .find(|c| c.binding == SvgNodeBinding::BySvgId("layer1".into()))
            .unwrap()
            .label,
        "Layer 1"
    );
    assert_eq!(
        rig.components
            .iter()
            .find(|c| c.binding == SvgNodeBinding::BySvgId("g30".into()))
            .unwrap()
            .label,
        "LeftArm"
    );
    // User-customized label is preserved.
    assert_eq!(
        rig.components
            .iter()
            .find(|c| c.binding == SvgNodeBinding::BySvgId("path1".into()))
            .unwrap()
            .label,
        "Custom Hand"
    );
    let right_eye = rig
        .components
        .iter()
        .find(|c| c.binding == SvgNodeBinding::BySvgId("layer2".into()))
        .unwrap();
    assert_eq!(right_eye.label, "RightEye");
    let path2 = rig
        .components
        .iter()
        .find(|c| c.binding == SvgNodeBinding::BySvgId("path2".into()))
        .unwrap();
    assert_eq!(path2.parent, Some(right_eye.id));
}
