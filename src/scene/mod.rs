//! 3D Scene & Camera ECS components and extraction systems for Replicant.
//!
//! - [`Transform`], [`GlobalTransform`], [`Name`]: right-handed Y-up local TRS & propagated
//!   world-space matrix components.
//! - [`Parent`], [`Children`], [`propagate_transforms_system`], [`set_parent`], [`remove_parent`],
//!   [`spawn_spatial`]: ECS parent-child transform hierarchy.
//! - [`Camera`] & [`Projection`]: perspective/orthographic view + `[0, 1]` depth projection.
//! - [`MeshRenderer`]: renderable mesh/material component.
//! - [`FrameInstanceStaging`], [`extract_scene_system`], [`upload_frame_instances_system`],
//!   [`compile_scene_draw_lists_system`], and [`sync_camera_aspect_system`]: split-thread
//!   scene extraction -> GPU instance upload -> parallel draw-list compilation pipeline.

pub mod camera;
pub mod extract;
pub mod hierarchy;
pub mod mesh_renderer;
pub mod transform;

pub use camera::{Camera, Projection};
pub use extract::{
    FrameInstanceStaging, compile_scene_draw_lists_system, extract_scene_system,
    sync_camera_aspect_system, upload_frame_instances_system,
};
pub use hierarchy::{
    Children, Parent, propagate_transforms_system, remove_parent, set_parent, spawn_spatial,
};
pub use mesh_renderer::MeshRenderer;
pub use transform::{GlobalTransform, Name, Transform};

#[cfg(test)]
mod tests {
    use glam::{Mat4, Quat, Vec3, Vec4};
    use replicant_gfx::{
        CompiledFrameDrawLists, DrawPhase, DrawPhaseMask, FrameInstanceBufferPool, GraphicsConfig,
        GraphicsEngine, MaterialDesc, MaterialPushConstants, MaterialRegistry, MeshRegistry,
        PhaseTargetTable, PipelineRegistry, ShaderLibrary, TextureFormat, VertexLayoutRegistry,
        ViewId, ViewportDrawConfig, primitives, record_viewport_draw_lists_pass,
    };

    use super::*;
    use crate::runtime::{EngineRuntime, clear_draw_lists_system};

    #[test]
    fn transform_and_camera_matrices_follow_right_handed_zero_to_one_depth() {
        let cam_tf = Transform::from_xyz(0.0, 0.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y);
        assert!((cam_tf.forward() - Vec3::NEG_Z).length() < 1e-5);
        assert!((cam_tf.right() - Vec3::X).length() < 1e-5);
        assert!((cam_tf.up() - Vec3::Y).length() < 1e-5);

        let cam_global = GlobalTransform::from(cam_tf);
        let cam = Camera::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let vp = cam.view_projection(&cam_global);

        // Origin at z = 0 (distance 5.0 from camera) must map inside NDC x=0, y=0, z in (0, 1).
        let clip_origin = vp * Vec4::new(0.0, 0.0, 0.0, 1.0);
        let ndc_origin = clip_origin.truncate() / clip_origin.w;
        assert!(ndc_origin.x.abs() < 1e-5);
        assert!(ndc_origin.y.abs() < 1e-5);
        assert!(ndc_origin.z > 0.0 && ndc_origin.z < 1.0);

        // With flip_y = true (Vulkan default), +Y in world maps to negative NDC Y (top of screen).
        let clip_up = vp * Vec4::new(0.0, 1.0, 0.0, 1.0);
        let ndc_up = clip_up.truncate() / clip_up.w;
        assert!(ndc_up.y < 0.0);

        // Near plane (z = 4.9) maps to NDC z ~= 0.0; far plane (z = -95.0) maps to NDC z ~= 1.0.
        let clip_near = vp * Vec4::new(0.0, 0.0, 4.9, 1.0);
        let clip_far = vp * Vec4::new(0.0, 0.0, -95.0, 1.0);
        assert!((clip_near.z / clip_near.w).abs() < 1e-4);
        assert!((clip_far.z / clip_far.w - 1.0).abs() < 1e-4);

        // Normalized depth ordering: closer object has smaller sort_depth than farther object.
        let d_near = cam.normalized_depth(&cam_global, Vec3::new(0.0, 0.0, 2.0));
        let d_far = cam.normalized_depth(&cam_global, Vec3::new(0.0, 0.0, -10.0));
        assert!(d_near < d_far);

        let rot_tf = Transform::from_xyz(1.0, 2.0, 3.0)
            .with_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2))
            .with_scale(Vec3::splat(2.0));
        assert_ne!(rot_tf.to_mat4(), Mat4::IDENTITY);
    }

    #[test]
    fn propagate_transforms_computes_nested_hierarchy_reparenting_and_cycle_safety() {
        let mut runtime = EngineRuntime::new(Some(2));
        let world = runtime.world_mut();

        // Root at (10, 0, 0) rotated 90 degrees around +Y, scaled by 2.
        let root = spawn_spatial(
            world,
            Transform::from_xyz(10.0, 0.0, 0.0)
                .with_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2))
                .with_scale(Vec3::splat(2.0)),
        );
        // Child at local (1, 0, 0) -> rotated +90 deg around Y maps +X to -Z, scaled by 2 -> (10, 0, -2).
        let child = spawn_spatial(world, Transform::from_xyz(1.0, 0.0, 0.0));
        // Grandchild at local (0, 3, 0) -> scaled by 2 -> (10, 6, -2).
        let grandchild = spawn_spatial(world, Transform::from_xyz(0.0, 3.0, 0.0));

        set_parent(world, child, root).unwrap();
        set_parent(world, grandchild, child).unwrap();

        let mut builder = runtime.schedule_builder("hierarchy_test");
        builder.add_system(propagate_transforms_system);
        let mut schedule = builder.build().unwrap();
        assert_eq!(schedule.main_thread_system_count(), 0);

        runtime.step(&mut schedule).unwrap();

        let g_root = runtime.world().get::<GlobalTransform>(root).unwrap();
        let g_child = runtime.world().get::<GlobalTransform>(child).unwrap();
        let g_grand = runtime.world().get::<GlobalTransform>(grandchild).unwrap();
        assert!((g_root.translation() - Vec3::new(10.0, 0.0, 0.0)).length() < 1e-4);
        assert!((g_child.translation() - Vec3::new(10.0, 0.0, -2.0)).length() < 1e-4);
        assert!((g_grand.translation() - Vec3::new(10.0, 6.0, -2.0)).length() < 1e-4);

        // Detach child -> child becomes root at (1, 0, 0), grandchild moves to (1, 3, 0).
        assert!(remove_parent(runtime.world_mut(), child));
        assert!(!remove_parent(runtime.world_mut(), child));
        assert!(runtime.world().get::<Children>(root).unwrap().is_empty());

        runtime.step(&mut schedule).unwrap();
        let g_child2 = runtime.world().get::<GlobalTransform>(child).unwrap();
        let g_grand2 = runtime.world().get::<GlobalTransform>(grandchild).unwrap();
        assert!((g_child2.translation() - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-4);
        assert!((g_grand2.translation() - Vec3::new(1.0, 3.0, 0.0)).length() < 1e-4);

        // Non-spatial intermediate node passes parent transform through to spatial descendant.
        let group = runtime.world_mut().spawn();
        set_parent(runtime.world_mut(), group, root).unwrap();
        set_parent(runtime.world_mut(), child, group).unwrap();
        runtime.step(&mut schedule).unwrap();
        let g_child3 = runtime.world().get::<GlobalTransform>(child).unwrap();
        assert!((g_child3.translation() - Vec3::new(10.0, 0.0, -2.0)).length() < 1e-4);

        // Accidental cycle between root and child does not infinite-loop.
        runtime
            .world_mut()
            .get_mut::<Children>(child)
            .unwrap()
            .0
            .push(root);
        runtime.step(&mut schedule).unwrap();
    }

    #[test]
    fn headless_ecs_scene_extracts_compiles_and_renders_offscreen() {
        let config = GraphicsConfig {
            application_name: "replicant_scene_e2e_test".to_string(),
            enable_validation: false,
            ..GraphicsConfig::default()
        };
        let Ok(mut engine) = GraphicsEngine::new(config) else {
            return;
        };

        let mut shaders = ShaderLibrary::new();
        let mut pipelines = PipelineRegistry::new();
        let mut layouts = VertexLayoutRegistry::new();
        let mut materials = MaterialRegistry::new();
        let mut meshes = MeshRegistry::new();

        let program = pipelines.register_builtin_mesh_unlit_program(&mut shaders);
        let layout_hash = layouts.register_instanced_mesh_default();
        let targets = PhaseTargetTable::for_viewport(
            TextureFormat::Rgba8Unorm,
            Some(TextureFormat::Depth32Float),
        );

        let mat_id = materials.create_material(
            MaterialDesc::new(program)
                .with_label("scene_cube_mat")
                .with_phases(DrawPhaseMask::OPAQUE)
                .with_material_push_constants(MaterialPushConstants::default()),
        );
        materials
            .prepare_material_for_layout(
                mat_id,
                layout_hash,
                &mut engine,
                &mut pipelines,
                &mut shaders,
                &layouts,
                &targets,
            )
            .expect("prepare material");

        let cube_id = meshes
            .upload_mesh(&mut engine, &primitives::unit_cube(), layout_hash)
            .expect("upload cube");
        let inst_pool =
            FrameInstanceBufferPool::new(&mut engine, 1, 16, Some("scene_test_instances"))
                .expect("create instance pool");

        let mut runtime = EngineRuntime::new(Some(2));
        runtime.attach_headless(engine);
        runtime.world_mut().insert_resource(meshes);
        runtime.world_mut().insert_resource(materials);
        runtime.world_mut().insert_resource(inst_pool);

        // Spawn camera entity.
        let cam_entity = spawn_spatial(
            runtime.world_mut(),
            Transform::from_xyz(0.0, 1.5, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
        );
        runtime
            .world_mut()
            .add_component(
                cam_entity,
                Camera::perspective(60.0_f32.to_radians(), 1.0, 0.1, 100.0),
            )
            .unwrap();

        // Spawn two visible cubes (one parented under a root) and one hidden cube.
        let root_e = spawn_spatial(runtime.world_mut(), Transform::from_xyz(0.0, 0.0, 0.0));
        for (x, visible) in [(-1.0, true), (1.0, true), (3.0, false)] {
            let e = spawn_spatial(runtime.world_mut(), Transform::from_xyz(x, 0.0, 0.0));
            set_parent(runtime.world_mut(), e, root_e).unwrap();
            runtime
                .world_mut()
                .add_component(e, MeshRenderer::new(cube_id, mat_id).with_visible(visible))
                .unwrap();
        }

        let mut builder = runtime.schedule_builder("scene_e2e_frame");
        let clear = builder.add_system(clear_draw_lists_system);
        let propagate = builder.add_system(propagate_transforms_system);
        let extract = builder.add_system(extract_scene_system);
        let upload = builder.add_system(upload_frame_instances_system);
        let compile = builder.add_system(compile_scene_draw_lists_system);

        builder
            .before(clear, extract)
            .before(propagate, extract)
            .before(extract, upload)
            .before(upload, compile);

        let mut schedule = builder.build().unwrap();
        runtime.step(&mut schedule).unwrap();

        let staging = runtime.world().resource::<FrameInstanceStaging>().unwrap();
        assert_eq!(staging.len(), 2);

        let compiled = runtime
            .world()
            .resource::<CompiledFrameDrawLists>()
            .unwrap();
        let opaque = compiled.get(ViewId(0), DrawPhase::Opaque).unwrap();
        assert_eq!(opaque.stats().input_draws, 2);
        // Contiguous instances sharing identical cube mesh + material merge into 1 instanced draw!
        assert_eq!(opaque.stats().emitted_draws, 1);

        // Execute offscreen render pass using the compiled draw list.
        let draw_cfg = ViewportDrawConfig {
            view: ViewId(0),
            clear_color: [0.05, 0.05, 0.08, 1.0],
            phases: &[DrawPhase::Opaque],
            depth_format: Some(TextureFormat::Depth32Float),
        };
        let compiled_ref = compiled.get(ViewId(0), DrawPhase::Opaque).unwrap();
        assert_eq!(compiled_ref.len(), 1);
        drop(compiled_ref);

        let mut engine = runtime
            .world_mut()
            .remove_non_send_resource::<GraphicsEngine>()
            .unwrap();
        {
            let compiled = runtime
                .world()
                .resource::<CompiledFrameDrawLists>()
                .unwrap();
            engine
                .execute_frame(|graph| {
                    let color = graph.create_color_target(
                        "scene_offscreen",
                        256,
                        256,
                        TextureFormat::Rgba8Unorm,
                    );
                    record_viewport_draw_lists_pass(graph, color, (256, 256), compiled, &draw_cfg);
                })
                .expect("execute scene render pass");
        }

        let mut meshes = runtime.world_mut().remove_resource::<MeshRegistry>().unwrap();
        let inst_pool = runtime
            .world_mut()
            .remove_resource::<FrameInstanceBufferPool>()
            .unwrap();
        meshes.retire_all(&mut engine).unwrap();
        inst_pool.retire(&mut engine).unwrap();
        pipelines.invalidate_all(&mut engine).unwrap();
        shaders.retire_all(&mut engine).unwrap();
        engine.wait_idle().unwrap();
    }
}
