use glam::Vec2;
use replicant_editor::svg_anim::{
    SvgAnimEditorMode, SvgAnimEditorSession, SvgAnimTool, compute_component_gizmo_frame,
    drag_pivot_in_local_space, pick_svg_components_at_doc_point,
};
use replicant_svg::{SvgLoadLimits, parse_svg};
use replicant_svg_anim::{ClipId, ResolvedRigCache, SvgAnimClip, Transform2D};

const SAMPLE_SVG: &[u8] = br##"
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <g id="torso">
    <rect x="10" y="10" width="30" height="40" fill="#cccccc" />
    <g id="arm_l" transform="translate(40, 15)">
      <rect x="0" y="0" width="20" height="10" fill="#888888" />
    </g>
    <g id="slot:weapon/sword">
      <rect x="55" y="10" width="10" height="30" fill="#00ff00" />
    </g>
    <g id="slot:weapon/bow">
      <rect x="55" y="10" width="15" height="30" fill="#0000ff" />
    </g>
  </g>
</svg>
"##;

#[test]
fn setup_vs_animate_isolation_autokey_and_undo_redo() {
    let doc = parse_svg(SAMPLE_SVG, &SvgLoadLimits::default()).expect("parse svg");
    let mut session = SvgAnimEditorSession::from_svg_document("Hero", "hero.svg", doc);
    let clip = SvgAnimClip::new(ClipId::new(1), "Attack", 1.0, 24);
    session.add_clip(clip);

    let arm_id = session.rig.component_by_label("arm_l").unwrap().id;
    session.selected_component = Some(arm_id);

    // Setup Mode: moving pivot works and is undoable; transform keying is rejected.
    session.set_mode(SvgAnimEditorMode::Setup);
    session.tool = SvgAnimTool::Pivot;
    let orig_pivot = session.rig.component(arm_id).unwrap().pivot;
    assert!(session.set_component_pivot(arm_id, Vec2::new(2.0, 5.0)));
    assert_eq!(session.rig.component(arm_id).unwrap().pivot, Vec2::new(2.0, 5.0));
    assert!(!session.edit_component_transform(arm_id, Transform2D::from_rotation(1.0)));

    session.undo();
    assert_eq!(session.rig.component(arm_id).unwrap().pivot, orig_pivot);
    session.redo();
    assert_eq!(session.rig.component(arm_id).unwrap().pivot, Vec2::new(2.0, 5.0));

    // Animate Mode: pivot edits rejected; Auto-Key ON writes undoable keyframes.
    session.set_mode(SvgAnimEditorMode::Animate);
    assert!(!session.set_component_pivot(arm_id, Vec2::ZERO));
    session.scrub(0.5);
    session.auto_key = true;
    assert!(session.edit_component_transform(arm_id, Transform2D::from_rotation(0.75)));
    let preview = session.evaluate_preview().unwrap();
    let arm_idx = session.rig.component_index(arm_id).unwrap();
    assert!((preview.pose.components[arm_idx].transform.rotation - 0.75).abs() < 1e-4);

    // Auto-Key OFF writes transient unkeyed preview cleared on scrub.
    session.auto_key = false;
    assert!(session.edit_component_transform(arm_id, Transform2D::from_rotation(1.25)));
    assert_eq!(session.unkeyed_transforms.len(), 1);
    session.scrub(0.5);
    assert!(session.unkeyed_transforms.is_empty());

    // Visual variant bars for weapon slot.
    let weapon_slot_id = session.rig.slot_by_name("weapon").unwrap().id;
    let bow_vid = session
        .rig
        .slot_by_name("weapon")
        .unwrap()
        .variant_by_name("bow")
        .unwrap()
        .id;
    session.scrub(0.0);
    session.set_slot_variant(
        weapon_slot_id,
        session.rig.slot_by_name("weapon").unwrap().default_variant,
    );
    session.scrub(0.4);
    session.set_slot_variant(weapon_slot_id, Some(bow_vid));
    let bars = session.compute_slot_variant_bars(weapon_slot_id);
    assert_eq!(bars.len(), 2);
    assert_eq!(bars[0].label, "sword");
    assert_eq!(bars[1].label, "bow");
    assert!((bars[1].start_time - 0.4).abs() < 1e-4);

    // Script ID constant generation.
    let code = session.generate_script_constants_rust();
    assert!(code.contains("pub const SLOT_WEAPON: u32 ="));
    assert!(code.contains("pub const CLIP_ATTACK: u32 ="));
}

#[test]
fn hot_reload_binding_health_and_one_click_rebind_preserves_clips() {
    let doc_v1 = parse_svg(SAMPLE_SVG, &SvgLoadLimits::default()).expect("parse svg v1");
    let mut session = SvgAnimEditorSession::from_svg_document("Hero", "hero.svg", doc_v1);
    session.add_clip(SvgAnimClip::new(ClipId::new(1), "Wave", 1.0, 24));
    let arm_id = session.rig.component_by_label("arm_l").unwrap().id;

    session.set_mode(SvgAnimEditorMode::Animate);
    session.scrub(0.5);
    assert!(session.edit_component_transform(arm_id, Transform2D::from_rotation(1.0)));
    assert!(session.binding_health().is_healthy());

    // Simulate artist renaming `arm_l` -> `left_arm` in Inkscape and saving.
    let renamed_svg = std::str::from_utf8(SAMPLE_SVG)
        .unwrap()
        .replace(r#"id="arm_l""#, r#"id="left_arm""#);
    let doc_v2 = parse_svg(renamed_svg.as_bytes(), &SvgLoadLimits::default()).expect("parse v2");
    session.hot_reload_document(doc_v2, 2);

    let health = session.binding_health();
    assert!(!health.is_healthy());
    assert_eq!(health.diagnostics.len(), 1);

    // One-click rebind updates ONLY the rig binding; clip tracks on `arm_id` still work!
    assert!(session.rebind_component(arm_id, "left_arm"));
    assert!(session.binding_health().is_healthy());
    let preview = session.evaluate_preview().unwrap();
    let arm_idx = session.rig.component_index(arm_id).unwrap();
    assert!((preview.pose.components[arm_idx].transform.rotation - 1.0).abs() < 1e-4);
}

#[test]
fn geometry_aware_picking_respects_shapes_draw_order_and_locks() {
    let doc = parse_svg(SAMPLE_SVG, &SvgLoadLimits::default()).expect("parse svg");
    let session = SvgAnimEditorSession::from_svg_document("Hero", "hero.svg", doc.clone());
    let preview = session.evaluate_preview().unwrap();
    let mut cache = ResolvedRigCache::new();
    cache.rebuild(&session.rig, &doc, 1);

    let torso_id = session.rig.component_by_label("torso").unwrap().id;
    let arm_id = session.rig.component_by_label("arm_l").unwrap().id;
    let sword_id = session
        .rig
        .component_by_label("weapon/sword")
        .unwrap()
        .id;

    // Point (20, 20) hits torso rect [10..40, 10..50].
    let hits_torso = pick_svg_components_at_doc_point(
        &session.rig,
        &doc,
        &cache,
        &preview.outputs,
        &[],
        Vec2::new(20.0, 20.0),
    );
    assert_eq!(hits_torso[0].component_id, torso_id);

    // Point (58, 20) overlaps BOTH arm_l ([40..60, 15..25]) and sword ([55..65, 10..40]);
    // sword is drawn later so it must rank first!
    let hits_overlap = pick_svg_components_at_doc_point(
        &session.rig,
        &doc,
        &cache,
        &preview.outputs,
        &[],
        Vec2::new(58.0, 20.0),
    );
    assert_eq!(hits_overlap[0].component_id, sword_id);
    assert_eq!(hits_overlap[1].component_id, arm_id);

    // Locking sword skips it and picks arm_l directly.
    let hits_locked = pick_svg_components_at_doc_point(
        &session.rig,
        &doc,
        &cache,
        &preview.outputs,
        &[sword_id],
        Vec2::new(58.0, 20.0),
    );
    assert_eq!(hits_locked[0].component_id, arm_id);

    // Empty space (5, 5) hits nothing (not even torso group bounds).
    let hits_empty = pick_svg_components_at_doc_point(
        &session.rig,
        &doc,
        &cache,
        &preview.outputs,
        &[],
        Vec2::new(5.0, 5.0),
    );
    assert!(hits_empty.is_empty());

    // Gizmo frame and node-local pivot drag.
    let gizmo = compute_component_gizmo_frame(&session.rig, &doc, &cache, &preview.outputs, arm_id)
        .expect("gizmo frame");
    // arm_l is translated (40, 15) with local rect 20x10 -> default local pivot (10, 5) -> doc (50, 20).
    assert!((gizmo.pivot_doc - Vec2::new(50.0, 20.0)).length() < 1e-3);

    let arm_idx = session.rig.component_index(arm_id).unwrap();
    let new_local_pivot = drag_pivot_in_local_space(
        cache.bindings[arm_idx].rest_world_inv,
        Vec2::new(10.0, 5.0),
        Vec2::new(-5.0, 2.0),
    );
    assert!((new_local_pivot - Vec2::new(5.0, 7.0)).length() < 1e-4);
}
