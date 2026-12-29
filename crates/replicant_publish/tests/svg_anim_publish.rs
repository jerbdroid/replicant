use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use replicant_publish::compile_svg_anim_assets_dir;
use replicant_svg_anim::{
    ClipId, ComponentId, SvgAnimClip, SvgAnimGraph, SvgNodeBinding, SvgRigAsset, SvgRigComponent,
    decode_compiled_clip, decode_compiled_graph, decode_compiled_rig,
};

#[test]
fn publish_compiles_svg_anim_ron_directory_to_postcard() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!("replicant_svg_publish_test_{stamp}"));
    let src_dir = root.join("src_assets");
    let dst_dir = root.join("dst_compiled");
    fs::create_dir_all(src_dir.join("chars")).unwrap();

    let svg_bytes = b"<svg xmlns='http://www.w3.org/2000/svg'><g id='body'/></svg>";
    fs::write(src_dir.join("chars/hero.svg"), svg_bytes).unwrap();

    let mut rig = SvgRigAsset::new("Hero", "chars/hero.svg");
    rig.components.push(SvgRigComponent {
        id: ComponentId::new(1),
        label: "Body".into(),
        binding: SvgNodeBinding::BySvgId("body".into()),
        parent: None,
        pivot: Default::default(),
        default_visible: true,
        tags: Vec::new(),
    });
    fs::write(
        src_dir.join("chars/hero.svgrig.ron"),
        rig.to_ron_string().unwrap(),
    )
    .unwrap();

    let clip = SvgAnimClip::new(ClipId::new(1), "Idle", 1.0, 24);
    fs::write(
        src_dir.join("chars/idle.svganim.ron"),
        clip.to_ron_string().unwrap(),
    )
    .unwrap();

    let graph = SvgAnimGraph::new("HeroGraph");
    fs::write(
        src_dir.join("chars/hero.svggraph.ron"),
        graph.to_ron_string().unwrap(),
    )
    .unwrap();

    let stats = compile_svg_anim_assets_dir(&src_dir, &dst_dir).expect("compile dir");
    assert_eq!(stats.compiled_rigs, 1);
    assert_eq!(stats.compiled_clips, 1);
    assert_eq!(stats.compiled_graphs, 1);

    let compiled_rig =
        decode_compiled_rig(&fs::read(dst_dir.join("chars/hero.svgrig.postcard")).unwrap())
            .unwrap();
    assert_eq!(compiled_rig.rig, rig);
    assert!(compiled_rig.matches_svg_bytes(svg_bytes));

    let compiled_clip =
        decode_compiled_clip(&fs::read(dst_dir.join("chars/idle.svganim.postcard")).unwrap())
            .unwrap();
    assert_eq!(compiled_clip.clip, clip);

    let compiled_graph =
        decode_compiled_graph(&fs::read(dst_dir.join("chars/hero.svggraph.postcard")).unwrap())
            .unwrap();
    assert_eq!(compiled_graph.graph, graph);

    let _ = fs::remove_dir_all(&root);
}
