use glam::Vec2;
use replicant_editor::svg_anim::{
    SvgAnimEditorMode, SvgAnimEditorSession, SvgAnimTool, compute_component_gizmo_frame,
    drag_pivot_in_local_space, pick_svg_components_at_doc_point,
};
use replicant_svg::{SvgLoadLimits, parse_svg};
use replicant_svg_anim::{ClipId, ResolvedRigCache, SvgAnimClip, SvgNodeBinding, Transform2D};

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

#[test]
fn remove_component_tracks_keeps_component_in_rig_and_is_undoable() {
    let doc = parse_svg(SAMPLE_SVG, &SvgLoadLimits::default()).expect("parse svg");
    let mut session = SvgAnimEditorSession::from_svg_document("Hero", "hero.svg", doc);
    let clip_id = ClipId::new(1);
    session.add_clip(SvgAnimClip::new(clip_id, "Idle", 1.0, 24));

    let arm_id = session.rig.component_by_label("arm_l").unwrap().id;
    let torso_id = session.rig.component_by_label("torso").unwrap().id;

    session.set_mode(SvgAnimEditorMode::Animate);
    session.scrub(0.0);
    assert!(session.edit_component_transform(arm_id, Transform2D::from_rotation(0.25)));
    assert!(session.edit_component_transform(torso_id, Transform2D::from_rotation(0.1)));
    assert!(!session.clips[&clip_id].tracks.is_empty());

    // Remove arm_l swimlane -> tracks gone, component still exists in rig!
    assert!(session.remove_component_tracks(arm_id));
    assert!(session.rig.component(arm_id).is_some());
    assert!(
        session.clips[&clip_id]
            .tracks
            .iter()
            .all(|t| t.target != replicant_svg_anim::SvgTrackTarget::Component(arm_id))
    );
    assert!(
        session.clips[&clip_id]
            .tracks
            .iter()
            .any(|t| t.target == replicant_svg_anim::SvgTrackTarget::Component(torso_id))
    );

    // Undo restores arm_l tracks.
    assert!(session.undo().is_some());
    assert!(
        session.clips[&clip_id]
            .tracks
            .iter()
            .any(|t| t.target == replicant_svg_anim::SvgTrackTarget::Component(arm_id))
    );
}

#[test]
fn clip_rename_frame_count_and_keyframe_move_are_undoable() {
    let doc = parse_svg(SAMPLE_SVG, &SvgLoadLimits::default()).expect("parse svg");
    let mut session = SvgAnimEditorSession::from_svg_document("Hero", "hero.svg", doc);
    let clip_id = ClipId::new(1);
    session.add_clip(SvgAnimClip::new(clip_id, "Default", 1.0, 24));
    let arm_id = session.rig.component_by_label("arm_l").unwrap().id;

    // Rename clip + undo/redo.
    assert!(session.rename_clip(clip_id, "  RunCycle  "));
    assert_eq!(session.clips[&clip_id].name, "RunCycle");
    assert!(!session.rename_clip(clip_id, "   "));
    assert!(session.undo().is_some());
    assert_eq!(session.clips[&clip_id].name, "Default");
    assert!(session.redo().is_some());
    assert_eq!(session.clips[&clip_id].name, "RunCycle");

    // Set clip frame count + playhead clamping + undo.
    session.set_mode(SvgAnimEditorMode::Animate);
    session.scrub(0.9);
    assert!(session.set_clip_frame_count(clip_id, 12));
    assert!((session.clips[&clip_id].duration - 0.5).abs() < 1e-4);
    assert!((session.playhead - 0.5).abs() < 1e-4);
    assert!(session.undo().is_some());
    assert!((session.clips[&clip_id].duration - 1.0).abs() < 1e-4);

    // Move component keyframe from frame 0 -> frame 6 (0.25s).
    session.scrub(0.0);
    assert!(session.edit_component_transform(arm_id, Transform2D::from_rotation(0.5)));
    let before = session.clips[&clip_id].clone();
    let clip = session.clips.get_mut(&clip_id).unwrap();
    assert!(SvgAnimEditorSession::move_component_keyframes_in_clip(
        clip, arm_id, 0.0, 0.25
    ));
    clip.sort_all();
    assert!(session.commit_clip_snapshot(clip_id, "Move Keyframe", before));

    session.scrub(0.25);
    let preview = session.evaluate_preview().unwrap();
    let arm_idx = session.rig.component_index(arm_id).unwrap();
    assert!((preview.pose.components[arm_idx].transform.rotation - 0.5).abs() < 1e-4);
}

#[test]
fn collapse_skins_multiclip_and_event_keyframe_editing() {
    use replicant_svg_anim::{EventKind, Interpolation, SvgAnimEvent};

    let doc = parse_svg(SAMPLE_SVG, &SvgLoadLimits::default()).expect("parse svg");
    let mut session = SvgAnimEditorSession::from_svg_document("Hero", "hero.svg", doc);

    let torso_id = session.rig.component_by_label("torso").unwrap().id;
    let arm_id = session.rig.component_by_label("arm_l").unwrap().id;

    // 1. Collapsing torso hides its child arm_l in the outliner.
    assert!(session.component_has_children(torso_id));
    assert!(!session.is_hidden_by_collapsed_ancestor(arm_id));
    session.toggle_collapsed(torso_id);
    assert!(session.is_hidden_by_collapsed_ancestor(arm_id));
    session.toggle_collapsed(torso_id);
    assert!(!session.is_hidden_by_collapsed_ancestor(arm_id));

    // 2. Creating and deleting skins (with Undo).
    let s1 = session.create_skin(Some("Knight".into()));
    assert_eq!(session.rig.skins.len(), 1);
    assert_eq!(session.active_skin, Some(s1));
    assert!(session.delete_skin(s1));
    assert!(session.rig.skins.is_empty());
    session.undo();
    assert_eq!(session.rig.skins.len(), 1);

    // 3. Multiple clips: create, switch, delete.
    let c1 = session.create_new_clip(Some("Idle".into()), 1.0, 24);
    let c2 = session.create_new_clip(Some("Run".into()), 0.8, 24);
    assert_eq!(session.clips.len(), 2);
    assert_eq!(session.active_clip, Some(c2));
    assert!(session.select_clip(c1));
    assert_eq!(session.active_clip, Some(c1));
    assert!(session.delete_clip(c2));
    assert_eq!(session.clips.len(), 1);

    // 4. Keyframes: add, cycle interpolation (Linear -> Bezier -> Step), delete.
    session.set_mode(SvgAnimEditorMode::Animate);
    session.scrub(0.5);
    assert!(session.edit_component_transform(arm_id, Transform2D::from_rotation(0.5)));
    assert_eq!(
        session.keyframe_interpolation_at_playhead(arm_id),
        Some(Interpolation::Linear)
    );
    assert!(matches!(
        session.cycle_keyframe_interpolation_at_playhead(arm_id),
        Some(Interpolation::Bezier { .. })
    ));
    assert_eq!(
        session.cycle_keyframe_interpolation_at_playhead(arm_id),
        Some(Interpolation::Step)
    );
    assert!(session.delete_keyframe_at_playhead(arm_id));
    assert_eq!(session.keyframe_interpolation_at_playhead(arm_id), None);

    // 5. Events: add, rename, toggle kind (Gameplay <-> EditorMarker), delete.
    assert!(session.add_event_marker(SvgAnimEvent {
        time: 0.25,
        name: "step".into(),
        kind: EventKind::Gameplay,
        payload: None,
    }));
    assert!(session.rename_event(0, "footstep_l"));
    assert_eq!(session.clips[&c1].events[0].name, "footstep_l");
    assert!(session.toggle_event_kind(0));
    assert_eq!(session.clips[&c1].events[0].kind, EventKind::EditorMarker);
    assert!(session.delete_event(0));
    assert!(session.clips[&c1].events.is_empty());
}

#[test]
fn rename_component_label_and_reparent_undo_redo_and_cycle_prevention() {
    let svg = r##"
        <svg xmlns="http://www.w3.org/2000/svg"
             xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
             viewBox="0 0 100 100">
            <g id="g_body" inkscape:label="Body">
                <rect id="rect_arm" data-name="Arm" x="10" y="10" width="15" height="15" fill="#ff0000"/>
            </g>
            <rect id="rect_sword" inkscape:label="Sword" x="30" y="10" width="10" height="20" fill="#00ff00"/>
        </svg>
    "##;
    let doc = parse_svg(svg.as_bytes(), &SvgLoadLimits::default()).expect("parse svg");
    let mut session = SvgAnimEditorSession::from_svg_document("Knight", "knight.svg", doc);

    let body_id = session.rig.component_by_label("Body").unwrap().id;
    let arm_id = session.rig.component_by_label("Arm").unwrap().id;
    let sword_id = session.rig.component_by_label("Sword").unwrap().id;

    // Rename label: preserves ComponentId and BySvgId binding, supports undo/redo.
    assert!(!session.rename_component_label(sword_id, "   "));
    assert!(session.rename_component_label(sword_id, "Broadsword"));
    assert_eq!(session.rig.component(sword_id).unwrap().label, "Broadsword");
    assert_eq!(
        session.rig.component(sword_id).unwrap().binding,
        SvgNodeBinding::BySvgId("rect_sword".into())
    );
    assert!(session.undo().is_some());
    assert_eq!(session.rig.component(sword_id).unwrap().label, "Sword");
    assert!(session.redo().is_some());
    assert_eq!(session.rig.component(sword_id).unwrap().label, "Broadsword");

    // Reparent in Setup Mode: sword -> arm -> body.
    assert_eq!(session.mode, SvgAnimEditorMode::Setup);
    assert!(session.can_reparent_component(sword_id, Some(arm_id)));
    assert!(session.reparent_component(sword_id, Some(arm_id)));
    assert_eq!(session.rig.component(sword_id).unwrap().parent, Some(arm_id));

    // Cycle prevention: cannot parent to self, direct child, or deep descendant.
    assert!(!session.can_reparent_component(arm_id, Some(arm_id)));
    assert!(!session.can_reparent_component(body_id, Some(arm_id)));
    assert!(!session.can_reparent_component(body_id, Some(sword_id)));
    assert!(!session.reparent_component(body_id, Some(sword_id)));

    // Unparent to root, then undo/redo.
    assert!(session.reparent_component(sword_id, None));
    assert_eq!(session.rig.component(sword_id).unwrap().parent, None);
    assert!(session.undo().is_some());
    assert_eq!(session.rig.component(sword_id).unwrap().parent, Some(arm_id));
    assert!(session.redo().is_some());
    assert_eq!(session.rig.component(sword_id).unwrap().parent, None);

    // Animate Mode rejects reparenting (Setup Mode only).
    session.set_mode(SvgAnimEditorMode::Animate);
    assert!(!session.can_reparent_component(sword_id, Some(arm_id)));
    assert!(!session.reparent_component(sword_id, Some(arm_id)));
}

#[test]
fn hot_reload_layer_removal_reorder_prune_and_reimport() {
    let svg_v1 = r##"
        <svg xmlns="http://www.w3.org/2000/svg"
             xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
             viewBox="0 0 100 100">
            <g id="layer1" inkscape:label="Layer 1">
                <rect id="rect_a" x="0" y="0" width="10" height="10" fill="#ff0000"/>
            </g>
            <g id="layer3" inkscape:label="Layer 3">
                <rect id="rect_b" x="20" y="0" width="10" height="10" fill="#00ff00"/>
            </g>
        </svg>
    "##;
    let doc_v1 = parse_svg(svg_v1.as_bytes(), &SvgLoadLimits::default()).expect("v1");
    let mut session = SvgAnimEditorSession::from_svg_document("Char", "char.svg", doc_v1);
    let layer1_id = session.rig.component_by_label("Layer 1").unwrap().id;
    let layer3_id = session.rig.component_by_label("Layer 3").unwrap().id;
    let rect_b_id = session
        .rig
        .components
        .iter()
        .find(|c| c.binding == SvgNodeBinding::BySvgId("rect_b".into()))
        .unwrap()
        .id;
    assert_eq!(session.rig.component(rect_b_id).unwrap().parent, Some(layer3_id));

    // In v2, Inkscape removes `layer3`, moves `rect_b` to root BEFORE `layer1` (reordered!).
    let svg_v2 = r##"
        <svg xmlns="http://www.w3.org/2000/svg"
             xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
             viewBox="0 0 100 100">
            <rect id="rect_b" inkscape:label="Moved B" x="20" y="0" width="10" height="10" fill="#00ff00"/>
            <g id="layer1" inkscape:label="Layer 1">
                <rect id="rect_a" x="0" y="0" width="10" height="10" fill="#ff0000"/>
            </g>
        </svg>
    "##;
    let doc_v2 = parse_svg(svg_v2.as_bytes(), &SvgLoadLimits::default()).expect("v2");
    session.hot_reload_document(doc_v2, 2);

    // `layer3` is reported missing; bound components are reordered to live SVG painter's order (`rect_b` before `layer1`).
    let missing = session.missing_component_ids();
    assert!(missing.contains(&layer3_id));
    let pos_b = session.rig.component_index(rect_b_id).unwrap();
    let pos_l1 = session.rig.component_index(layer1_id).unwrap();
    assert!(pos_b < pos_l1);
    assert_eq!(session.rig.component(rect_b_id).unwrap().label, "Moved B");

    // Prune missing removes `layer3` and reparents `rect_b` to `layer3`'s old parent (None), with undo.
    assert_eq!(session.prune_missing_components(), 1);
    assert!(session.rig.component(layer3_id).is_none());
    assert_eq!(session.rig.component(rect_b_id).unwrap().parent, None);
    assert!(session.missing_component_ids().is_empty());
    assert!(session.undo().is_some());
    assert!(session.rig.component(layer3_id).is_some());
    assert!(session.redo().is_some());
    assert!(session.rig.component(layer3_id).is_none());

    // Reimport rig from SVG is Setup Mode only and undoable.
    session.set_mode(SvgAnimEditorMode::Animate);
    assert!(!session.reimport_rig_from_svg());
    session.set_mode(SvgAnimEditorMode::Setup);
    assert!(session.reimport_rig_from_svg());
    assert_eq!(session.rig.components.len(), 3);
    assert!(session.undo().is_some());
}
