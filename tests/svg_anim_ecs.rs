use std::sync::Arc;
use std::time::Duration;

use glam::Vec2;
use replicant::plugins::{AssetPlugin, DefaultPlugins, TaskPoolPlugin, ViewportRenderPlugin, WindowPlugin};
use replicant::scene::{
    GlobalTransform, Svg2d, SvgAnim2dPlugin, SvgAnimClock, SvgAnimEventQueue, SvgAnimStats,
    SvgAnimator, SvgClip, SvgClipLoader, SvgNodeOverrides, SvgRig, SvgRigInstance, SvgRigLoader,
    SvgSocketAttachment, Transform, apply_script_svg_anim_command, set_parent, spawn_spatial,
};
use replicant_app::{App, PluginGroup};
use replicant_assets::{AssetLoader, AssetPath, AssetServer, LoadContext, LoadedDependencies};
use replicant_io::{FileSystem, MemoryBackend, StorageDomain};
use replicant_script_sdk::{ScriptEntity, ScriptSvgAnimCommand};
use replicant_svg_anim::{
    AttachmentVisibilityPolicy, ClipId, ComponentId, EventKind, RgbaColor, RotationMode, SkinId,
    SlotId, SocketId, SvgAnimClip, SvgAnimEvent, SvgAnimTrack, SvgKeyframe, SvgNodeBinding,
    SvgRigAsset, SvgRigComponent, SvgSkin, SvgSlot, SvgSlotVariant, SvgSocket, SvgTrackData,
    SvgTrackTarget, Transform2D, VariantId,
};

fn build_sample_rig_and_clip() -> (SvgRigAsset, SvgAnimClip) {
    let mut rig = SvgRigAsset::new("Hero", "hero.svg");
    rig.components = vec![
        SvgRigComponent {
            id: ComponentId::new(1),
            label: "Torso".into(),
            binding: SvgNodeBinding::BySvgId("torso".into()),
            parent: None,
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: vec!["body".into()],
        },
        SvgRigComponent {
            id: ComponentId::new(2),
            label: "Sword".into(),
            binding: SvgNodeBinding::BySvgId("sword".into()),
            parent: Some(ComponentId::new(1)),
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: vec!["weapon".into()],
        },
        SvgRigComponent {
            id: ComponentId::new(3),
            label: "Bow".into(),
            binding: SvgNodeBinding::BySvgId("bow".into()),
            parent: Some(ComponentId::new(1)),
            pivot: Vec2::ZERO,
            default_visible: true,
            tags: vec!["weapon".into()],
        },
    ];
    rig.slots.push(SvgSlot {
        id: SlotId::new(1),
        name: "Weapon".into(),
        variants: vec![
            SvgSlotVariant {
                id: VariantId::new(1),
                name: "Sword".into(),
                components: vec![ComponentId::new(2)],
            },
            SvgSlotVariant {
                id: VariantId::new(2),
                name: "Bow".into(),
                components: vec![ComponentId::new(3)],
            },
        ],
        default_variant: Some(VariantId::new(1)),
    });
    rig.skins.push(SvgSkin {
        id: SkinId::new(1),
        name: "Archer".into(),
        slot_selections: vec![(SlotId::new(1), Some(VariantId::new(2)))],
        component_visibility: Vec::new(),
        component_tints: vec![(ComponentId::new(1), RgbaColor::new(0.8, 0.9, 1.0, 1.0))],
    });
    rig.sockets.push(SvgSocket {
        id: SocketId::new(1),
        name: "HandSocket".into(),
        component: ComponentId::new(1),
        local_offset: Transform2D::from_translation(Vec2::new(10.0, 0.0)),
    });

    let mut clip = SvgAnimClip::new(ClipId::new(1), "Walk", 1.0, 24);
    clip.tracks = vec![SvgAnimTrack {
        target: SvgTrackTarget::Component(ComponentId::new(1)),
        data: SvgTrackData::Rotation {
            mode: RotationMode::ShortestArc,
            keys: vec![
                SvgKeyframe::linear(0.0, 0.0),
                SvgKeyframe::linear(1.0, 1.0),
            ],
        },
    }];
    clip.events.push(SvgAnimEvent {
        time: 0.25,
        name: "footstep".into(),
        kind: EventKind::Gameplay,
        payload: Some("left".into()),
    });
    clip.sort_all();

    (rig, clip)
}

#[test]
fn svg_rig_and_clip_asset_loaders_decode_ron() {
    let (rig, clip) = build_sample_rig_and_clip();
    let rig_ron = rig.to_ron_string().unwrap();
    let clip_ron = clip.to_ron_string().unwrap();

    let rig_ctx = LoadContext::new(AssetPath::assets("hero.svgrig.ron").unwrap());
    let loaded_rig = SvgRigLoader
        .decode(rig_ron.as_bytes(), &LoadedDependencies::default(), &rig_ctx)
        .expect("decode svgrig.ron");
    assert_eq!(loaded_rig.0, rig);

    let clip_ctx = LoadContext::new(AssetPath::assets("walk.svganim.ron").unwrap());
    let loaded_clip = SvgClipLoader
        .decode(
            clip_ron.as_bytes(),
            &LoadedDependencies::default(),
            &clip_ctx,
        )
        .expect("decode svganim.ron");
    assert_eq!(loaded_clip.0, clip);
}

#[test]
fn ecs_svg_anim_plugin_advances_dispatches_events_and_applies_script_commands() {
    let (rig, clip) = build_sample_rig_and_clip();
    let rig_ron = rig.to_ron_string().unwrap();
    let clip_ron = clip.to_ron_string().unwrap();

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(TaskPoolPlugin::with_threads(Some(2)))
            .set(AssetPlugin::inline())
            .set(WindowPlugin::disabled())
            .disable::<ViewportRenderPlugin>()
            .add(SvgAnim2dPlugin),
    );

    let mut built = app.build().unwrap();
    let backend = Arc::new(
        MemoryBackend::new_read_only()
            .with_file("hero.svgrig.ron", rig_ron.into_bytes())
            .unwrap()
            .with_file("walk.svganim.ron", clip_ron.into_bytes())
            .unwrap(),
    );
    built
        .world()
        .resource::<FileSystem>()
        .unwrap()
        .mount(StorageDomain::Assets, 0, backend);

    let (rig_handle, clip_handle) = {
        let server = built.world().resource::<AssetServer>().unwrap();
        (
            server.load_str::<SvgRig>("hero.svgrig.ron").unwrap(),
            server.load_str::<SvgClip>("walk.svganim.ron").unwrap(),
        )
    };

    // Shared clock entity (starts at speed 1.0, unpaused).
    let clock_entity = built.world_mut().spawn();
    built
        .world_mut()
        .add_component(clock_entity, SvgAnimClock::default())
        .unwrap();

    // Two independent animated entities sharing the clock.
    let e1 = spawn_spatial(built.world_mut(), Transform::from_xyz(1.0, 2.0, 0.0));
    let mut anim1 = SvgAnimator::new().with_clock_source(clock_entity);
    anim1.register_clip_handle(ClipId::new(1), clip_handle.clone());
    anim1.play(ClipId::new(1), true);
    built
        .world_mut()
        .add_component(e1, Svg2d::default())
        .unwrap();
    built
        .world_mut()
        .add_component(e1, SvgRigInstance::from_handle(rig_handle.clone()))
        .unwrap();
    built.world_mut().add_component(e1, anim1).unwrap();
    built
        .world_mut()
        .add_component(e1, SvgNodeOverrides::new())
        .unwrap();

    let e2 = spawn_spatial(built.world_mut(), Transform::from_xyz(5.0, 0.0, 0.0));
    let mut anim2 = SvgAnimator::new().with_clock_source(clock_entity);
    anim2.register_clip_handle(ClipId::new(1), clip_handle.clone());
    anim2.play(ClipId::new(1), true);
    built
        .world_mut()
        .add_component(e2, Svg2d::default())
        .unwrap();
    built
        .world_mut()
        .add_component(e2, SvgRigInstance::from_handle(rig_handle.clone()))
        .unwrap();
    built.world_mut().add_component(e2, anim2).unwrap();
    built
        .world_mut()
        .add_component(e2, SvgNodeOverrides::new())
        .unwrap();

    // Child socket attachment entity under e1.
    let child = spawn_spatial(built.world_mut(), Transform::IDENTITY);
    set_parent(built.world_mut(), child, e1).unwrap();
    built
        .world_mut()
        .add_component(
            child,
            SvgSocketAttachment::new(SocketId::new(1))
                .with_visibility_policy(AttachmentVisibilityPolicy::FollowSocket),
        )
        .unwrap();

    built.run_startup().unwrap();

    // Wait for async VFS asset loads (hero.svgrig.ron + walk.svganim.ron) to commit.
    let mut loaded = false;
    for _ in 0..20 {
        built.update_with_delta(Duration::from_millis(1)).unwrap();
        let server = built.world().resource::<AssetServer>().unwrap();
        if server.get(rig_handle.id()).is_some() && server.get(clip_handle.id()).is_some() {
            loaded = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(loaded, "rig and clip assets should load");

    // Step 6 frames of 50ms (0.3s total) -> crosses t = 0.25s `footstep` event on BOTH entities!
    let mut total_footsteps = 0usize;
    let mut sample_script_ev = None;
    for _ in 0..6 {
        built.update_with_delta(Duration::from_millis(50)).unwrap();
        let queue = built.world().resource::<SvgAnimEventQueue>().unwrap();
        for ev in &queue.events {
            if ev.event.name == "footstep" {
                total_footsteps += 1;
                sample_script_ev = Some(ev.to_script_event());
            }
        }
    }

    let stats = *built.world().resource::<SvgAnimStats>().unwrap();
    assert_eq!(stats.evaluated_animators, 2);
    assert_eq!(total_footsteps, 2);

    let script_ev = sample_script_ev.expect("footstep event");
    assert_eq!(script_ev.name, "footstep");
    assert_eq!(script_ev.payload.as_deref(), Some("left"));

    // Pause the shared clock -> neither animator advances on the next step.
    built
        .world_mut()
        .get_mut::<SvgAnimClock>(clock_entity)
        .unwrap()
        .paused = true;
    let time_before = built
        .world()
        .get::<SvgAnimator>(e1)
        .unwrap()
        .layers[0]
        .playback
        .unwrap()
        .time;
    built.update_with_delta(Duration::from_millis(300)).unwrap();
    let time_after = built
        .world()
        .get::<SvgAnimator>(e1)
        .unwrap()
        .layers[0]
        .playback
        .unwrap()
        .time;
    assert!((time_after - time_before).abs() < 1e-6);

    // Script command bridge: ApplySkin(Archer) + SetSlot + SetComponentVisible + SetSpeed.
    assert!(apply_script_svg_anim_command(
        built.world_mut(),
        e1,
        &ScriptSvgAnimCommand::ApplySkin {
            entity: ScriptEntity(((e1.generation() as u64) << 32) | (e1.index() as u64)),
            skin_id: Some(1),
            clear_overrides: false,
        }
    ));
    assert_eq!(
        built
            .world()
            .get::<SvgRigInstance>(e1)
            .unwrap()
            .state
            .active_skin(),
        Some(SkinId::new(1))
    );

    assert!(apply_script_svg_anim_command(
        built.world_mut(),
        e1,
        &ScriptSvgAnimCommand::SetSpeed {
            entity: ScriptEntity(((e1.generation() as u64) << 32) | (e1.index() as u64)),
            speed: 2.0,
        }
    ));
    assert!(
        (built.world().get::<SvgAnimator>(e1).unwrap().speed - 2.0).abs() < 1e-6
    );

    // Parent transform propagation still ran cleanly after SvgAnimSet.
    let child_global = built.world().get::<GlobalTransform>(child).unwrap();
    assert!((child_global.translation().x - 1.0).abs() < 1e-4);

    built.shutdown().unwrap();
}

#[test]
fn compiled_postcard_loaders_and_svg_graph_loader_roundtrip() {
    use replicant::scene::{SvgGraph, SvgGraphLoader};
    use replicant_svg_anim::{
        GraphStateId, SvgAnimGraph, SvgGraphLayer, SvgGraphState, compile_clip_to_postcard,
        compile_graph_to_postcard, compile_rig_to_postcard,
    };

    let (rig, clip) = build_sample_rig_and_clip();
    let rig_bytes = compile_rig_to_postcard(&rig, None).unwrap();
    let clip_bytes = compile_clip_to_postcard(&clip).unwrap();

    let mut graph = SvgAnimGraph::new("HeroGraph");
    graph.layers.push(SvgGraphLayer {
        name: "Base".into(),
        blend_mode: replicant_svg_anim::LayerBlendMode::Override,
        weight: 1.0,
        mask_tags: Vec::new(),
        entry_state: GraphStateId::new(1),
        states: vec![SvgGraphState {
            id: GraphStateId::new(1),
            name: "Walk".into(),
            clip: ClipId::new(1),
            looping: true,
            speed: 1.0,
        }],
        transitions: Vec::new(),
    });
    let graph_ron = graph.to_ron_string().unwrap();
    let graph_bytes = compile_graph_to_postcard(&graph).unwrap();

    let rig_ctx = LoadContext::new(AssetPath::assets("hero.svgrig.postcard").unwrap());
    let decoded_rig = SvgRigLoader
        .decode(&rig_bytes, &LoadedDependencies::default(), &rig_ctx)
        .expect("decode compiled svgrig.postcard");
    assert_eq!(decoded_rig.0, rig);

    let clip_ctx = LoadContext::new(AssetPath::assets("walk.svganim.postcard").unwrap());
    let decoded_clip = SvgClipLoader
        .decode(&clip_bytes, &LoadedDependencies::default(), &clip_ctx)
        .expect("decode compiled svganim.postcard");
    assert_eq!(decoded_clip.0, clip);

    let graph_ron_ctx = LoadContext::new(AssetPath::assets("hero.svggraph.ron").unwrap());
    let decoded_graph_ron: SvgGraph = SvgGraphLoader
        .decode(graph_ron.as_bytes(), &LoadedDependencies::default(), &graph_ron_ctx)
        .expect("decode svggraph.ron");
    assert_eq!(decoded_graph_ron.0, graph);

    let graph_bin_ctx = LoadContext::new(AssetPath::assets("hero.svggraph.postcard").unwrap());
    let decoded_graph_bin: SvgGraph = SvgGraphLoader
        .decode(&graph_bytes, &LoadedDependencies::default(), &graph_bin_ctx)
        .expect("decode svggraph.postcard");
    assert_eq!(decoded_graph_bin.0, graph);
}

#[test]
fn svg_anim_components_roundtrip_through_scene_serialization() {
    use replicant::scene::{
        SaveOptions, SceneDocument, SceneTypeRegistry, SpawnOptions, SvgGraph, SvgNodeOverride,
        TYPE_NAME_SVG_ANIMATOR, TYPE_NAME_SVG_NODE_OVERRIDES, TYPE_NAME_SVG_RIG_INSTANCE,
        register_builtin_scene_types, save_world_to_ron, spawn_scene_with_assets,
    };
    use replicant_svg_anim::{GraphStateId, SvgAnimGraph, SvgGraphLayer, SvgGraphState};

    let (rig, clip) = build_sample_rig_and_clip();
    let rig_ron = rig.to_ron_string().unwrap();
    let clip_ron = clip.to_ron_string().unwrap();
    let mut graph = SvgAnimGraph::new("HeroGraph");
    graph.layers.push(SvgGraphLayer {
        name: "Base".into(),
        blend_mode: replicant_svg_anim::LayerBlendMode::Override,
        weight: 1.0,
        mask_tags: Vec::new(),
        entry_state: GraphStateId::new(1),
        states: vec![SvgGraphState {
            id: GraphStateId::new(1),
            name: "Walk".into(),
            clip: ClipId::new(1),
            looping: true,
            speed: 1.0,
        }],
        transitions: Vec::new(),
    });
    let graph_ron = graph.to_ron_string().unwrap();

    let mut reg = SceneTypeRegistry::new();
    register_builtin_scene_types(&mut reg).unwrap();

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(TaskPoolPlugin::with_threads(Some(2)))
            .set(AssetPlugin::inline())
            .set(WindowPlugin::disabled())
            .disable::<ViewportRenderPlugin>()
            .add(SvgAnim2dPlugin),
    );
    let mut built = app.build().unwrap();
    let backend = Arc::new(
        MemoryBackend::new_read_only()
            .with_file("hero.svgrig.ron", rig_ron.into_bytes())
            .unwrap()
            .with_file("walk.svganim.ron", clip_ron.into_bytes())
            .unwrap()
            .with_file("hero.svggraph.ron", graph_ron.into_bytes())
            .unwrap(),
    );
    built
        .world()
        .resource::<FileSystem>()
        .unwrap()
        .mount(StorageDomain::Assets, 0, backend);

    let (rig_h, clip_h, graph_h) = {
        let server = built.world().resource::<AssetServer>().unwrap();
        (
            server.load_str::<SvgRig>("hero.svgrig.ron").unwrap(),
            server.load_str::<SvgClip>("walk.svganim.ron").unwrap(),
            server.load_str::<SvgGraph>("hero.svggraph.ron").unwrap(),
        )
    };

    let e = spawn_spatial(built.world_mut(), Transform::from_xyz(2.0, 3.0, 0.0));
    let mut rig_inst = SvgRigInstance::from_handle(rig_h);
    rig_inst.default_skin = Some(SkinId::new(1));
    rig_inst.default_slot_overrides = vec![(SlotId::new(1), Some(VariantId::new(2)))];
    built.world_mut().add_component(e, rig_inst).unwrap();

    let mut anim = SvgAnimator::new();
    anim.register_clip_handle(ClipId::new(1), clip_h);
    anim.set_graph(Some(graph_h));
    anim.play(ClipId::new(1), true);
    anim.speed = 1.5;
    anim.paused = true;
    built.world_mut().add_component(e, anim).unwrap();

    let mut ovs = SvgNodeOverrides::new();
    ovs.set(SvgNodeOverride::new(4).with_opacity(0.5).with_visible(false));
    built.world_mut().add_component(e, ovs).unwrap();

    let ron = save_world_to_ron(built.world(), &reg, &SaveOptions::default()).unwrap();
    assert!(ron.contains(TYPE_NAME_SVG_RIG_INSTANCE));
    assert!(ron.contains(TYPE_NAME_SVG_ANIMATOR));
    assert!(ron.contains(TYPE_NAME_SVG_NODE_OVERRIDES));

    // Destroy original and respawn from RON with AssetServer so asset handles re-resolve.
    built.world_mut().destroy(e);
    let doc = SceneDocument::from_ron(&ron).unwrap();
    let server = built.world_mut().remove_resource::<AssetServer>().unwrap();
    let spawned = spawn_scene_with_assets(
        built.world_mut(),
        &reg,
        &doc,
        &SpawnOptions::default(),
        &server,
        None,
        None,
    )
    .unwrap();
    built.world_mut().insert_resource(server);
    assert_eq!(spawned.roots.len(), 1);
    let loaded_e = spawned.roots[0];

    let loaded_rig = built.world().get::<SvgRigInstance>(loaded_e).unwrap();
    assert!(loaded_rig.rig.is_some());
    assert_eq!(loaded_rig.default_skin, Some(SkinId::new(1)));
    assert_eq!(
        loaded_rig.default_slot_overrides,
        vec![(SlotId::new(1), Some(VariantId::new(2)))]
    );

    let loaded_anim = built.world().get::<SvgAnimator>(loaded_e).unwrap();
    assert!(loaded_anim.clip_handles.contains_key(&ClipId::new(1)));
    assert!(loaded_anim.graph.is_some());
    assert!((loaded_anim.speed - 1.5).abs() < 1e-6);
    assert!(loaded_anim.paused);
    assert_eq!(loaded_anim.layers[0].playback.unwrap().clip, ClipId::new(1));

    let loaded_ovs = built.world().get::<SvgNodeOverrides>(loaded_e).unwrap();
    assert_eq!(loaded_ovs.overrides.len(), 1);
    assert_eq!(loaded_ovs.overrides[0].node_index, 4);
    assert!((loaded_ovs.overrides[0].opacity - 0.5).abs() < 1e-6);
    assert!(!loaded_ovs.overrides[0].visible);

    built.shutdown().unwrap();
}

#[test]
fn script_sync_out_automatically_routes_svg_anim_commands() {
    use replicant::plugins::ScriptPlugin;
    use replicant::ScriptData;
    use replicant_script_sdk::prelude::*;

    #[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptProperties)]
    struct TriggerSvgAnim {
        fired: bool,
    }

    impl ScriptBehavior for TriggerSvgAnim {
        fn on_update(&mut self, ctx: &mut ScriptContext<'_>, _dt: f32) {
            if !self.fired {
                self.fired = true;
                let me = ctx.entity();
                ctx.emit_event(
                    SVG_ANIM_COMMAND_CHANNEL,
                    &ScriptSvgAnimCommand::CrossFade {
                        entity: me,
                        layer: 0,
                        clip_id: 1,
                        looping: true,
                        duration: 0.2,
                    },
                );
                ctx.emit_event(
                    SVG_ANIM_COMMAND_CHANNEL,
                    &ScriptSvgAnimCommand::ApplySkin {
                        entity: me,
                        skin_id: Some(1),
                        clear_overrides: false,
                    },
                );
                ctx.emit_event(
                    SVG_ANIM_COMMAND_CHANNEL,
                    &ScriptSvgAnimCommand::SetSpeed {
                        entity: me,
                        speed: 2.5,
                    },
                );
            }
        }
    }

    let (rig, clip) = build_sample_rig_and_clip();

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(TaskPoolPlugin::with_threads(Some(2)))
            .set(AssetPlugin::inline())
            .set(WindowPlugin::disabled())
            .disable::<ViewportRenderPlugin>()
            .add(SvgAnim2dPlugin)
            .add(ScriptPlugin::new().with_static_module("svg_test", |s| {
                s.register_behavior::<TriggerSvgAnim>("test::TriggerSvgAnim");
            })),
    );
    let mut built = app.build().unwrap();

    let e = spawn_spatial(built.world_mut(), Transform::IDENTITY);
    built
        .world_mut()
        .add_component(e, SvgRigInstance::from_inline(rig))
        .unwrap();
    let mut anim = SvgAnimator::new();
    anim.register_inline_clip(clip);
    built.world_mut().add_component(e, anim).unwrap();
    built
        .world_mut()
        .add_component(e, SvgNodeOverrides::new())
        .unwrap();
    let sd = ScriptData::new()
        .with_behavior("test::TriggerSvgAnim", &TriggerSvgAnim::default())
        .unwrap();
    built.world_mut().add_component(e, sd).unwrap();

    built.run_startup().unwrap();
    built.update_with_delta(Duration::from_millis(16)).unwrap();

    let anim_after = built.world().get::<SvgAnimator>(e).unwrap();
    assert!((anim_after.speed - 2.5).abs() < 1e-6);
    assert_eq!(anim_after.layers[0].playback.unwrap().clip, ClipId::new(1));
    assert!(anim_after.layers[0].transition.is_some());

    let rig_after = built.world().get::<SvgRigInstance>(e).unwrap();
    assert_eq!(rig_after.state.active_skin(), Some(SkinId::new(1)));

    built.shutdown().unwrap();
}

#[test]
fn inline_preview_advances_while_simulation_time_is_paused_in_edit_mode() {
    use replicant::scene::{IsolationLayer, SceneId, SceneMember, Sprite};

    let (rig, clip) = build_sample_rig_and_clip();

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(TaskPoolPlugin::with_threads(Some(2)))
            .set(AssetPlugin::inline())
            .set(WindowPlugin::disabled())
            .disable::<ViewportRenderPlugin>()
            .add(SvgAnim2dPlugin),
    );
    let mut built = app.build().unwrap();

    // Simulate Editor Edit mode: Time is paused while edit_scene is Active (simulating: true)
    // and animator has Start Paused (`paused: true`), yet user clicks Inline Preview Play.
    built
        .world_mut()
        .resource_mut::<replicant::Time>()
        .unwrap()
        .pause();

    let e = spawn_spatial(built.world_mut(), Transform::IDENTITY);
    built
        .world_mut()
        .add_component(
            e,
            SceneMember {
                scene: SceneId::new(1, 0),
                layer: IsolationLayer::DEFAULT,
                visible: true,
                simulating: true,
            },
        )
        .unwrap();
    built
        .world_mut()
        .add_component(e, Sprite::default())
        .unwrap();
    built
        .world_mut()
        .add_component(e, SvgRigInstance::from_inline(rig))
        .unwrap();
    let mut anim = SvgAnimator::new();
    anim.register_inline_clip(clip);
    anim.play(ClipId::new(1), true);
    anim.paused = true;
    anim.preview_playing = true;
    built.world_mut().add_component(e, anim).unwrap();
    built
        .world_mut()
        .add_component(e, SvgNodeOverrides::new())
        .unwrap();

    built.run_startup().unwrap();
    for _ in 0..5 {
        built.update_with_delta(Duration::from_millis(20)).unwrap();
    }

    let pb = built
        .world()
        .get::<SvgAnimator>(e)
        .unwrap()
        .layers[0]
        .playback
        .unwrap();
    assert!(
        pb.time > 0.05,
        "inline preview should advance via raw_delta_secs even when Time is paused (got {})",
        pb.time
    );

    built.shutdown().unwrap();
}

#[test]
fn hot_reloading_svg_clip_and_rig_reflects_immediately_in_pose_and_overrides() {
    use replicant::{VfsPath, VfsUri};

    let (rig_v1, clip_v1) = build_sample_rig_and_clip();
    let rig_v1_ron = rig_v1.to_ron_string().unwrap();
    let clip_v1_ron = clip_v1.to_ron_string().unwrap();

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(TaskPoolPlugin::with_threads(Some(2)))
            .set(AssetPlugin::inline())
            .set(WindowPlugin::disabled())
            .disable::<ViewportRenderPlugin>()
            .add(SvgAnim2dPlugin),
    );
    let mut built = app.build().unwrap();

    let backend = Arc::new(
        MemoryBackend::new()
            .with_file("textures/froind.svgrig.ron", rig_v1_ron.into_bytes())
            .unwrap()
            .with_file("textures/froind.wave.svganim.ron", clip_v1_ron.into_bytes())
            .unwrap(),
    );
    built
        .world()
        .resource::<FileSystem>()
        .unwrap()
        .mount(StorageDomain::Assets, 0, backend.clone());

    let (rig_h, clip_h) = {
        let server = built.world().resource::<AssetServer>().unwrap();
        (
            server
                .load_str::<SvgRig>("textures/froind.svgrig.ron")
                .unwrap(),
            server
                .load_str::<SvgClip>("textures/froind.wave.svganim.ron")
                .unwrap(),
        )
    };

    let e = spawn_spatial(built.world_mut(), Transform::IDENTITY);
    built
        .world_mut()
        .add_component(e, SvgRigInstance::from_handle(rig_h.clone()))
        .unwrap();
    let mut anim = SvgAnimator::new();
    anim.register_clip_handle(ClipId::new(1), clip_h.clone());
    anim.play(ClipId::new(1), true);
    anim.paused = true;
    anim.seek_base_layer(0.5);
    built.world_mut().add_component(e, anim).unwrap();
    built
        .world_mut()
        .add_component(e, SvgNodeOverrides::new())
        .unwrap();

    built.run_startup().unwrap();
    for _ in 0..3 {
        built.update_with_delta(Duration::from_millis(16)).unwrap();
    }

    // Initial pose at t=0.5: component 1 (index 0) is rotated, component 2 (index 1) has rotation 0.0.
    let initial_comp1_rot = {
        let a = built.world().get::<SvgAnimator>(e).unwrap();
        let pose = a.evaluator.final_pose();
        assert_eq!(pose.components.len(), 3);
        assert!((pose.components[1].transform.rotation - 0.0).abs() < 1e-3);
        pose.components[0].transform.rotation
    };

    // Modify clip: change component 1 rotation 0.0->2.0 (at t=0.5 -> 1.0) and add component 2 movement 0.0->1.0 (at t=0.5 -> 0.5).
    let mut clip_v2 = clip_v1.clone();
    clip_v2.tracks.clear();
    clip_v2.tracks.push(SvgAnimTrack {
        target: SvgTrackTarget::Component(ComponentId::new(1)),
        data: SvgTrackData::Rotation {
            mode: RotationMode::ShortestArc,
            keys: vec![
                SvgKeyframe::linear(0.0, 0.0),
                SvgKeyframe::linear(1.0, 2.0),
            ],
        },
    });
    clip_v2.tracks.push(SvgAnimTrack {
        target: SvgTrackTarget::Component(ComponentId::new(2)),
        data: SvgTrackData::Rotation {
            mode: RotationMode::ShortestArc,
            keys: vec![
                SvgKeyframe::linear(0.0, 0.0),
                SvgKeyframe::linear(1.0, 1.0),
            ],
        },
    });
    let clip_v2_ron = clip_v2.to_ron_string().unwrap();

    // Also modify rig: add a fourth component to ensure in-place SvgRig reload re-initializes SvgRigInstance.
    let mut rig_v2 = rig_v1.clone();
    rig_v2.components.push(SvgRigComponent {
        id: ComponentId::new(4),
        label: "Head".into(),
        binding: SvgNodeBinding::BySvgId("head".into()),
        parent: None,
        pivot: Vec2::ZERO,
        default_visible: true,
        tags: Vec::new(),
    });
    let rig_v2_ron = rig_v2.to_ron_string().unwrap();

    backend.insert_file(
        VfsPath::new("textures/froind.wave.svganim.ron").unwrap(),
        clip_v2_ron.into_bytes(),
    );
    backend.insert_file(
        VfsPath::new("textures/froind.svgrig.ron").unwrap(),
        rig_v2_ron.into_bytes(),
    );

    {
        let server = built.world().resource::<AssetServer>().unwrap();
        let reloaded_clip = server.notify_file_changed(&VfsUri::new(
            StorageDomain::Assets,
            VfsPath::new("textures/froind.wave.svganim.ron").unwrap(),
        ));
        let reloaded_rig = server.notify_file_changed(&VfsUri::new(
            StorageDomain::Assets,
            VfsPath::new("textures/froind.svgrig.ron").unwrap(),
        ));
        assert_eq!(reloaded_clip.len(), 1);
        assert_eq!(reloaded_rig.len(), 1);
    }

    for _ in 0..3 {
        built.update_with_delta(Duration::from_millis(16)).unwrap();
    }

    // Updated pose must immediately reflect modified comp 1 (1.0 rad), added comp 2 (0.5 rad), and 4th rig component.
    let a = built.world().get::<SvgAnimator>(e).unwrap();
    let pose = a.evaluator.final_pose();
    assert_eq!(pose.components.len(), 4);
    assert!(
        (pose.components[0].transform.rotation - 1.0).abs() < 1e-3,
        "expected modified comp 1 rotation ~1.0 (was {initial_comp1_rot}), got {}",
        pose.components[0].transform.rotation
    );
    assert!(
        (pose.components[1].transform.rotation - 0.5).abs() < 1e-3,
        "expected added comp 2 rotation ~0.5, got {}",
        pose.components[1].transform.rotation
    );

    built.shutdown().unwrap();
}

#[test]
fn svg_socket_collider_tracks_world_pose_visibility_and_serializes() {
    use replicant::collision::{Collider2d, CollisionBridge2d, CollisionPlugin};
    use replicant::scene::{
        LightOccluder2d, SaveOptions, SceneTypeRegistry, SpawnOptions, register_builtin_scene_types,
        save_world_to_ron, spawn_scene_from_ron, spawn_svg_socket_collider,
    };
    use replicant_assets::SvgAsset;
    use replicant_collision::Shape2d;
    use replicant_rhi::{BindlessStorageBufferIndex, BufferId};
    use replicant_svg::{
        LoopBlinnQuadraticBackend, SvgFallbackPolicy, SvgGeometryBackend, SvgLoadLimits, parse_svg,
    };

    let svg_src = r##"
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
            <rect id="arm" x="40" y="40" width="20" height="20" fill="#ff0000"/>
        </svg>
    "##;
    let limits = SvgLoadLimits::default();
    let doc = parse_svg(svg_src.as_bytes(), &limits).unwrap();
    let decoded = LoopBlinnQuadraticBackend::default()
        .build(&doc, &limits, SvgFallbackPolicy::FirstStop)
        .unwrap();
    let svg_asset = SvgAsset {
        document: doc,
        gpu: replicant_gfx::SvgAssetGpu {
            generation: 1,
            vertex_buffer: BufferId::new(0, 1),
            vertex_buf_bindless: BindlessStorageBufferIndex::INVALID,
            index_buffer: BufferId::new(0, 1),
            index_buf_bindless: BindlessStorageBufferIndex::INVALID,
            paint_buffer: BufferId::new(0, 1),
            paint_buf_bindless: BindlessStorageBufferIndex::INVALID,
            gradient_stop_buffer: None,
            gradient_stop_buf_bindless: None,
            gradient_xform_buffer: None,
            gradient_xform_buf_bindless: None,
            index_count: decoded.indices.len() as u32,
            vertex_count: decoded.vertices.len() as u32,
        },
        view_box: decoded.view_box,
        content_bounds: decoded.content_bounds,
        geometry_bounds: decoded.geometry_bounds,
        occluder_data: decoded.occluder_data,
        isolation_groups: decoded.isolation_groups,
        diagnostics: decoded.diagnostics,
        stats: decoded.stats,
    };

    let mut rig = SvgRigAsset::new("Fighter", "fighter.svg");
    rig.components.push(SvgRigComponent {
        id: ComponentId::new(1),
        label: "Arm".into(),
        binding: SvgNodeBinding::BySvgId("arm".into()),
        parent: None,
        pivot: Vec2::new(50.0, 50.0),
        default_visible: true,
        tags: Vec::new(),
    });
    rig.sockets.push(SvgSocket {
        id: SocketId::new(7),
        name: "WeaponTip".into(),
        component: ComponentId::new(1),
        local_offset: Transform2D::from_translation(Vec2::new(60.0, 50.0)),
    });

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(TaskPoolPlugin::with_threads(Some(2)))
            .set(AssetPlugin::inline())
            .set(WindowPlugin::disabled())
            .disable::<ViewportRenderPlugin>()
            .add(SvgAnim2dPlugin)
            .add(CollisionPlugin),
    );
    let mut built = app.build().unwrap();

    let svg_handle = {
        let server = built.world_mut().resource_mut::<AssetServer>().unwrap();
        server.add(svg_asset)
    };

    // Spawn animated SVG parent at world (2.0, 3.0).
    // With default units_per_svg_unit = 0.01 and anchor = (0.5, 0.5) on 100x100 viewBox:
    // SVG (50, 50) maps to local (0, 0), and SVG (60, 50) maps to local (+0.1, 0.0).
    let parent = spawn_spatial(built.world_mut(), Transform::from_xyz(2.0, 3.0, 0.0));
    built
        .world_mut()
        .add_component(parent, Svg2d::from_handle(svg_handle))
        .unwrap();
    built
        .world_mut()
        .add_component(parent, SvgRigInstance::from_inline(rig.clone()))
        .unwrap();
    built
        .world_mut()
        .add_component(parent, SvgNodeOverrides::new())
        .unwrap();

    let child = spawn_svg_socket_collider(
        built.world_mut(),
        parent,
        SvgSocketAttachment::new(SocketId::new(7))
            .with_visibility_policy(AttachmentVisibilityPolicy::FollowSocket),
        Collider2d::kinematic(Shape2d::box_half_extents(Vec2::new(0.25, 0.1))),
    )
    .unwrap();
    built
        .world_mut()
        .add_component(child, LightOccluder2d::rect(Vec2::new(0.5, 0.2)))
        .unwrap();

    built.run_startup().unwrap();
    // Run two frames so PostUpdate resolves sockets and FixedUpdate syncs CollisionBridge2d.
    built.update_with_delta(Duration::from_millis(20)).unwrap();
    built.update_with_delta(Duration::from_millis(20)).unwrap();

    // Child local Transform should be in parent Y-up world units with (1, 1) scale (no 0.01 / -Y leak).
    let child_tf = *built.world().get::<Transform>(child).unwrap();
    assert!(
        (child_tf.translation.x - 0.1).abs() < 1e-3 && child_tf.translation.y.abs() < 1e-3,
        "expected socket local translation (~0.1, 0.0), got {:?}",
        child_tf.translation
    );
    assert!(
        (child_tf.scale.x - 1.0).abs() < 1e-3 && (child_tf.scale.y - 1.0).abs() < 1e-3,
        "expected unit positive socket scale (1, 1), got {:?}",
        child_tf.scale
    );

    // Synced Collider2d in CollisionBridge2d should be at world (2.1, 3.0) with rotation ~0 (not flipped by PI).
    {
        let bridge = built.world().resource::<CollisionBridge2d>().unwrap();
        let handle = bridge
            .primary_handle(child)
            .expect("socket child collider registered");
        let rec = bridge.world.get(handle).expect("collider record");
        assert!(rec.enabled);
        assert!(
            (rec.world_pose.translation - Vec2::new(2.1, 3.0)).length() < 1e-3,
            "expected world_pose ~(2.1, 3.0), got {:?}",
            rec.world_pose.translation
        );
        assert!(
            rec.world_pose.rotation.abs() < 1e-3,
            "expected world_pose rotation ~0 (no PI reflection flip), got {}",
            rec.world_pose.rotation
        );
    }

    // Hiding the Arm component must disable both Collider2d and LightOccluder2d on the socket child.
    {
        let inst = built.world_mut().get_mut::<SvgRigInstance>(parent).unwrap();
        inst.state
            .set_component_visible_runtime(&rig, ComponentId::new(1), Some(false));
    }
    built.update_with_delta(Duration::from_millis(20)).unwrap();
    built.update_with_delta(Duration::from_millis(20)).unwrap();

    assert!(
        !built.world().get::<Collider2d>(child).unwrap().enabled,
        "Collider2d should be disabled when socket component is hidden"
    );
    assert!(
        !built.world().get::<LightOccluder2d>(child).unwrap().enabled,
        "LightOccluder2d should be disabled when socket component is hidden"
    );

    // SvgSocketAttachment must round-trip through SceneTypeRegistry RON serialization.
    let mut registry = SceneTypeRegistry::new();
    register_builtin_scene_types(&mut registry).unwrap();
    let ron_str = save_world_to_ron(built.world(), &registry, &SaveOptions::default()).unwrap();
    let mut dst_world = cerberus::ecs::World::new();
    let spawned =
        spawn_scene_from_ron(&mut dst_world, &registry, &ron_str, &SpawnOptions::default())
            .unwrap();
    let found_attach = spawned.entity_map.iter().find_map(|(_, e)| {
        dst_world
            .get::<SvgSocketAttachment>(e)
            .copied()
    });
    assert_eq!(
        found_attach,
        Some(
            SvgSocketAttachment::new(SocketId::new(7))
                .with_visibility_policy(AttachmentVisibilityPolicy::FollowSocket)
        )
    );

    built.shutdown().unwrap();
}

#[test]
fn socketed_colliders_inherit_parent_owner_id_and_ignore_self_collisions_only() {
    use replicant::collision::{
        Collider2d, CollisionBridge2d, CollisionPlugin, entity_owner_id,
    };
    use replicant::scene::spawn_svg_socket_collider;
    use replicant_collision::{QueryFilter, Shape2d};

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(TaskPoolPlugin::with_threads(Some(2)))
            .set(AssetPlugin::inline())
            .set(WindowPlugin::disabled())
            .disable::<ViewportRenderPlugin>()
            .add(SvgAnim2dPlugin)
            .add(CollisionPlugin),
    );
    let mut built = app.build().unwrap();

    // Character A: parent body collider + two overlapping socketed children (arm sensor & shield solid).
    let char_a = spawn_spatial(built.world_mut(), Transform::from_xyz(0.0, 0.0, 0.0));
    built
        .world_mut()
        .add_component(char_a, Collider2d::kinematic(Shape2d::circle(1.0)))
        .unwrap();

    let a_arm = spawn_svg_socket_collider(
        built.world_mut(),
        char_a,
        SvgSocketAttachment::new(SocketId::new(1)),
        Collider2d::sensor(Shape2d::circle(0.5)),
    )
    .unwrap();
    let a_shield = spawn_svg_socket_collider(
        built.world_mut(),
        char_a,
        SvgSocketAttachment::new(SocketId::new(2)),
        Collider2d::kinematic(Shape2d::circle(0.5)),
    )
    .unwrap();

    // Character B: identical setup, positioned at the exact same spot so A and B overlap.
    let char_b = spawn_spatial(built.world_mut(), Transform::from_xyz(0.0, 0.0, 0.0));
    built
        .world_mut()
        .add_component(char_b, Collider2d::kinematic(Shape2d::circle(1.0)))
        .unwrap();
    let b_arm = spawn_svg_socket_collider(
        built.world_mut(),
        char_b,
        SvgSocketAttachment::new(SocketId::new(1)),
        Collider2d::sensor(Shape2d::circle(0.5)),
    )
    .unwrap();

    built.run_startup().unwrap();
    built.update_with_delta(Duration::from_millis(20)).unwrap();
    built.update_with_delta(Duration::from_millis(20)).unwrap();

    let bridge = built.world().resource::<CollisionBridge2d>().unwrap();
    let h_char_a = bridge.primary_handle(char_a).unwrap();
    let h_a_arm = bridge.primary_handle(a_arm).unwrap();
    let h_a_shield = bridge.primary_handle(a_shield).unwrap();
    let h_char_b = bridge.primary_handle(char_b).unwrap();
    let h_b_arm = bridge.primary_handle(b_arm).unwrap();

    // 1. Socketed children inherit their parent's owner_id.
    let owner_a = entity_owner_id(char_a);
    let owner_b = entity_owner_id(char_b);
    assert_eq!(bridge.world.get(h_char_a).unwrap().owner_id, owner_a);
    assert_eq!(bridge.world.get(h_a_arm).unwrap().owner_id, owner_a);
    assert_eq!(bridge.world.get(h_a_shield).unwrap().owner_id, owner_a);
    assert_eq!(bridge.world.get(h_char_b).unwrap().owner_id, owner_b);
    assert_eq!(bridge.world.get(h_b_arm).unwrap().owner_id, owner_b);
    assert_ne!(owner_a, owner_b);

    // 2. Character A's arm sensor must NOT overlap Character A's body or shield,
    //    but MUST overlap Character B's body and arm.
    let mut hits = Vec::new();
    bridge.world.overlap_shape(
        &Shape2d::circle(0.5),
        replicant_collision::Pose2d::IDENTITY,
        QueryFilter::ALL.excluding_owner(owner_a),
        &mut hits,
    );
    assert!(!hits.contains(&h_char_a), "must ignore own parent collider");
    assert!(!hits.contains(&h_a_arm), "must ignore self");
    assert!(!hits.contains(&h_a_shield), "must ignore sibling socket collider");
    assert!(hits.contains(&h_char_b), "must collide with other character's body");
    assert!(hits.contains(&h_b_arm), "must collide with other character's socketed arm");

    built.shutdown().unwrap();
}

#[test]
fn script_component_transform_override_and_clear() {
    use replicant::plugins::ScriptPlugin;
    use replicant::ScriptData;
    use replicant_assets::SvgAsset;
    use replicant_script_sdk::prelude::*;

    #[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptProperties)]
    struct ProceduralArmDriver {
        step: u32,
    }

    impl ScriptBehavior for ProceduralArmDriver {
        fn on_update(&mut self, ctx: &mut ScriptContext<'_>, _dt: f32) {
            self.step += 1;
            let me = ctx.entity();
            match self.step {
                1 => {
                    ctx.emit_event(
                        SVG_ANIM_COMMAND_CHANNEL,
                        &ScriptSvgAnimCommand::SetComponentTransform {
                            entity: me,
                            component_id: 1,
                            translation: Vec2::new(12.0, -4.0),
                            rotation: 0.75,
                            scale: Vec2::new(1.5, 2.0),
                        },
                    );
                }
                2 => {
                    ctx.emit_event(
                        SVG_ANIM_COMMAND_CHANNEL,
                        &ScriptSvgAnimCommand::SetComponentTransform {
                            entity: me,
                            component_id: 1,
                            translation: Vec2::new(20.0, 5.0),
                            rotation: 0.0,
                            scale: Vec2::ONE,
                        },
                    );
                }
                3 => {
                    ctx.emit_event(
                        SVG_ANIM_COMMAND_CHANNEL,
                        &ScriptSvgAnimCommand::ClearComponentTransform {
                            entity: me,
                            component_id: 1,
                        },
                    );
                }
                _ => {}
            }
        }
    }

    let (rig, clip) = build_sample_rig_and_clip();

    // Verify ScriptValue roundtrip for both commands.
    let set_cmd = ScriptSvgAnimCommand::SetComponentTransform {
        entity: ScriptEntity(42),
        component_id: 1,
        translation: Vec2::new(3.0, -7.0),
        rotation: 0.5,
        scale: Vec2::new(2.0, 0.5),
    };
    let encoded = set_cmd.to_value().expect("encode SetComponentTransform");
    let decoded: ScriptSvgAnimCommand =
        from_script_value(&encoded).expect("decode SetComponentTransform");
    assert_eq!(decoded, set_cmd);

    let clear_cmd = ScriptSvgAnimCommand::ClearComponentTransform {
        entity: ScriptEntity(42),
        component_id: 1,
    };
    let encoded_clear = clear_cmd.to_value().expect("encode ClearComponentTransform");
    let decoded_clear: ScriptSvgAnimCommand =
        from_script_value(&encoded_clear).expect("decode ClearComponentTransform");
    assert_eq!(decoded_clear, clear_cmd);

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(TaskPoolPlugin::with_threads(Some(2)))
            .set(AssetPlugin::inline())
            .set(WindowPlugin::disabled())
            .disable::<ViewportRenderPlugin>()
            .add(SvgAnim2dPlugin)
            .add(ScriptPlugin::new().with_static_module("svg_tf_test", |s| {
                s.register_behavior::<ProceduralArmDriver>("test::ProceduralArmDriver");
            })),
    );
    let mut built = app.build().unwrap();

    let svg_xml = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
        <g id="torso"><rect width="10" height="10" fill="#ff0000"/></g>
        <g id="sword"><rect width="4" height="20" fill="#00ff00"/></g>
        <g id="bow"><rect width="4" height="20" fill="#0000ff"/></g>
    </svg>"##;
    let svg_handle = {
        use replicant_rhi::{BindlessStorageBufferIndex, BufferId};
        use replicant_svg::{
            LoopBlinnQuadraticBackend, SvgFallbackPolicy, SvgGeometryBackend, SvgLoadLimits,
            parse_svg,
        };
        let limits = SvgLoadLimits::default();
        let doc = parse_svg(svg_xml, &limits).unwrap();
        let decoded = LoopBlinnQuadraticBackend::default()
            .build(&doc, &limits, SvgFallbackPolicy::FirstStop)
            .unwrap();
        let svg_asset = SvgAsset {
            document: doc,
            gpu: replicant_gfx::SvgAssetGpu {
                generation: 1,
                vertex_buffer: BufferId::new(0, 1),
                vertex_buf_bindless: BindlessStorageBufferIndex::INVALID,
                index_buffer: BufferId::new(0, 1),
                index_buf_bindless: BindlessStorageBufferIndex::INVALID,
                paint_buffer: BufferId::new(0, 1),
                paint_buf_bindless: BindlessStorageBufferIndex::INVALID,
                gradient_stop_buffer: None,
                gradient_stop_buf_bindless: None,
                gradient_xform_buffer: None,
                gradient_xform_buf_bindless: None,
                index_count: decoded.indices.len() as u32,
                vertex_count: decoded.vertices.len() as u32,
            },
            view_box: decoded.view_box,
            content_bounds: decoded.content_bounds,
            geometry_bounds: decoded.geometry_bounds,
            occluder_data: decoded.occluder_data,
            isolation_groups: decoded.isolation_groups,
            diagnostics: decoded.diagnostics,
            stats: decoded.stats,
        };
        let server = built.world_mut().resource_mut::<AssetServer>().unwrap();
        server.add(svg_asset)
    };

    let e = spawn_spatial(built.world_mut(), Transform::IDENTITY);
    built
        .world_mut()
        .add_component(e, Svg2d::from_handle(svg_handle))
        .unwrap();
    built
        .world_mut()
        .add_component(e, SvgNodeOverrides::new())
        .unwrap();
    built
        .world_mut()
        .add_component(e, SvgRigInstance::from_inline(rig.clone()))
        .unwrap();
    let mut anim = SvgAnimator::new();
    anim.register_inline_clip(clip);
    anim.play(ClipId::new(1), true);
    built.world_mut().add_component(e, anim).unwrap();

    let sd = ScriptData::new()
        .with_behavior("test::ProceduralArmDriver", &ProceduralArmDriver::default())
        .unwrap();
    built.world_mut().add_component(e, sd).unwrap();

    built.run_startup().unwrap();

    // Step 1: script sets runtime transform override; must win over playing clip.
    built.update_with_delta(Duration::from_millis(100)).unwrap();
    {
        let inst = built.world().get::<SvgRigInstance>(e).unwrap();
        let resolved = inst
            .state
            .resolved_component_transform(&rig, ComponentId::new(1))
            .unwrap();
        assert_eq!(
            resolved,
            Transform2D::new(Vec2::new(12.0, -4.0), 0.75, Vec2::new(1.5, 2.0))
        );
        let ovs = built.world().get::<SvgNodeOverrides>(e).unwrap();
        assert!(!ovs.overrides.is_empty());
        assert!((ovs.overrides[0].transform.translation - Vec2::new(12.0, -4.0)).length() < 1e-4);
    }

    // Step 2: script animates component transform to a new value.
    built.update_with_delta(Duration::from_millis(100)).unwrap();
    {
        let inst = built.world().get::<SvgRigInstance>(e).unwrap();
        let resolved = inst
            .state
            .resolved_component_transform(&rig, ComponentId::new(1))
            .unwrap();
        assert_eq!(
            resolved,
            Transform2D::new(Vec2::new(20.0, 5.0), 0.0, Vec2::ONE)
        );
        let ovs = built.world().get::<SvgNodeOverrides>(e).unwrap();
        assert!((ovs.overrides[0].transform.translation - Vec2::new(20.0, 5.0)).length() < 1e-4);
    }

    // Step 3: script clears override; playing clip's rotation resumes (translation back to 0).
    built.update_with_delta(Duration::from_millis(100)).unwrap();
    {
        let inst = built.world().get::<SvgRigInstance>(e).unwrap();
        let resolved = inst
            .state
            .resolved_component_transform(&rig, ComponentId::new(1))
            .unwrap();
        assert!(resolved.translation.length() < 1e-5);
        assert!(resolved.rotation > 0.1, "clip rotation should resume after clear");
        assert!((resolved.scale - Vec2::ONE).length() < 1e-5);
    }

    // Unknown component ID returns false cleanly.
    let raw_e = ScriptEntity(((e.generation() as u64) << 32) | (e.index() as u64));
    assert!(!apply_script_svg_anim_command(
        built.world_mut(),
        e,
        &ScriptSvgAnimCommand::SetComponentTransform {
            entity: raw_e,
            component_id: 999,
            translation: Vec2::ZERO,
            rotation: 0.0,
            scale: Vec2::ONE,
        }
    ));

    built.shutdown().unwrap();
}
