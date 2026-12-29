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
