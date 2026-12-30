//! Runtime 2D lighting debug wireframe visualization (`LightOccluder2d` segments/normals
//! and `PointLight2d` radius rings / spotlight cones) layered on [`DebugDraw`] and [`CVarRegistry`].

use std::f32::consts::{PI, TAU};

use cerberus::ecs::{Entity, QueryView};
use cerberus::scheduler::{Res, ResMut};
use glam::{Mat4, Vec2, Vec3};
use replicant_app::{App, IntoSystemConfigs, Plugin, PostUpdateSet, ScheduleLabel};
use replicant_assets::AssetServer;
use replicant_gfx::Color;

use super::camera_2d::{Camera2d, prefer_active_camera_2d};
use super::lighting_2d::{
    FRUSTUM_MAX_OUTER_ANGLE_RAD, FRUSTUM_MIN_OUTER_ANGLE_RAD, LightOccluder2d, PointLight2d,
    ShadowCullMode2d,
};
use super::sprite::Sprite;
use super::svg::{Svg2d, SvgNodeOverrides};
use crate::console::CVarRegistry;
use crate::plugins::{DebugDraw, ViewportScale};
use crate::scene::{
    EditorVisibilityFilter, GlobalTransform, OptRes, SceneMember, camera_is_visible,
    entity_visible_to_view,
};

/// Runtime configuration for `LightOccluder2d` wireframe rendering
/// (togglable via the `lighting.occluder_debug_draw` CVar).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightOccluderDebugConfig {
    pub enabled: bool,
    pub show_normals: bool,
    pub color: Color,
    pub normal_color: Color,
    pub disabled_color: Color,
    pub disabled_normal_color: Color,
}

impl Default for LightOccluderDebugConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            show_normals: true,
            color: Color::rgba(56, 189, 248, 150),
            normal_color: Color::rgba(125, 211, 252, 160),
            disabled_color: Color::rgba(148, 163, 184, 90),
            disabled_normal_color: Color::rgba(148, 163, 184, 70),
        }
    }
}

/// Runtime configuration for `PointLight2d` radius ring and spotlight cone rendering
/// (togglable via the `lighting.light_debug_draw` CVar).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointLightDebugConfig {
    pub enabled: bool,
    pub alpha: u8,
    pub inner_alpha: u8,
    pub disabled_color: Color,
    pub disabled_inner_alpha: u8,
}

impl Default for PointLightDebugConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            alpha: 110,
            inner_alpha: 70,
            disabled_color: Color::rgba(148, 163, 184, 80),
            disabled_inner_alpha: 70,
        }
    }
}

/// Optional debug wireframe plugin for [`LightOccluder2d`] and [`PointLight2d`]
/// layered on [`DebugDraw`] and [`CVarRegistry`].
#[derive(Debug, Default, Clone, Copy)]
pub struct Lighting2dDebugDrawPlugin {
    pub initial_occluder_config: LightOccluderDebugConfig,
    pub initial_light_config: PointLightDebugConfig,
}

impl Lighting2dDebugDrawPlugin {
    /// Creates a plugin instance with both occluder and light debug wireframes enabled.
    #[must_use]
    pub fn enabled() -> Self {
        Self {
            initial_occluder_config: LightOccluderDebugConfig {
                enabled: true,
                ..Default::default()
            },
            initial_light_config: PointLightDebugConfig {
                enabled: true,
                ..Default::default()
            },
        }
    }
}

impl Plugin for Lighting2dDebugDrawPlugin {
    fn build(&self, app: &mut App) {
        let initial_occ = self.initial_occluder_config;
        let initial_light = self.initial_light_config;

        if !app.world().contains_resource::<LightOccluderDebugConfig>() {
            app.insert_resource(initial_occ);
        }
        if !app.world().contains_resource::<PointLightDebugConfig>() {
            app.insert_resource(initial_light);
        }

        if let Some(cvars) = app.world_mut().resource_mut::<CVarRegistry>() {
            cvars.register_with_hook(
                "lighting.occluder_debug_draw",
                initial_occ.enabled,
                "Enable or disable LightOccluder2d wireframe debug rendering",
                Some(Box::new(|world, val| {
                    if let Some(v) = val.as_bool()
                        && let Some(cfg) = world.resource_mut::<LightOccluderDebugConfig>()
                    {
                        cfg.enabled = v;
                    }
                })),
            );
            cvars.register_with_hook(
                "lighting.light_debug_draw",
                initial_light.enabled,
                "Enable or disable PointLight2d radius/cone wireframe debug rendering",
                Some(Box::new(|world, val| {
                    if let Some(v) = val.as_bool()
                        && let Some(cfg) = world.resource_mut::<PointLightDebugConfig>()
                    {
                        cfg.enabled = v;
                    }
                })),
            );
        }

        app.add_systems(
            ScheduleLabel::PostUpdate,
            (
                draw_light_occluder_debug_system.in_set(PostUpdateSet::BoundsAndSpatial),
                draw_point_light_debug_system.in_set(PostUpdateSet::BoundsAndSpatial),
            ),
        );
    }
}

fn find_active_camera_2d(
    cameras_2d: &mut QueryView<(&Camera2d, &GlobalTransform, Option<&SceneMember>)>,
) -> Option<(Entity, Camera2d, GlobalTransform)> {
    let mut active_cam: Option<(Entity, Camera2d, GlobalTransform)> = None;
    cameras_2d.for_each_slices(|entities, (cams, gts, members)| {
        for i in 0..entities.len() {
            let cam = &cams[i];
            let member = members.and_then(|ms| ms.get(i));
            if !cam.active || !camera_is_visible(member) {
                continue;
            }
            let current = active_cam.as_ref().map(|(e, c, _)| (*e, c));
            if prefer_active_camera_2d(current, (entities[i], cam)) {
                active_cam = Some((entities[i], cam.clone(), gts[i]));
            }
        }
    });
    active_cam
}

/// Renders all [`LightOccluder2d`] segment wireframes (including outward normal ticks when
/// `cull_mode != ShadowCullMode2d::Both`) into [`DebugDraw`] when
/// [`LightOccluderDebugConfig::enabled`] is true.
#[allow(clippy::type_complexity)]
pub fn draw_light_occluder_debug_system(
    (cfg, scale, assets, visibility_filter): (
        Res<LightOccluderDebugConfig>,
        Res<ViewportScale>,
        OptRes<AssetServer>,
        OptRes<EditorVisibilityFilter>,
    ),
    mut cameras_2d: QueryView<(&Camera2d, &GlobalTransform, Option<&SceneMember>)>,
    occluders: QueryView<(
        Entity,
        &GlobalTransform,
        &LightOccluder2d,
        Option<&Svg2d>,
        Option<&SvgNodeOverrides>,
        Option<&SceneMember>,
    )>,
    mut sprites: QueryView<&Sprite>,
    mut debug_draw: ResMut<DebugDraw>,
) {
    if !cfg.enabled {
        return;
    }

    let Some((_, cam, cam_tf)) = find_active_camera_2d(&mut cameras_2d) else {
        return;
    };

    let inv_dpi = 1.0 / scale.scale_factor.max(0.001);
    let logical_ppu = (cam.effective_ppu() * inv_dpi).max(1e-3);
    let project = |world_pt: Vec2| -> Vec2 { cam.world_to_screen(&cam_tf, world_pt) * inv_dpi };
    let vis_filter = visibility_filter.get();
    let asset_server = assets.get();
    let mut resolved_segments = Vec::new();

    for (entity, gtf, occluder, svg, overrides, member) in occluders.iter() {
        if !entity_visible_to_view(entity, member, cam.render_layers, vis_filter) {
            continue;
        }
        let sprite = sprites.get(entity);
        occluder.resolve_segments_with_assets_and_overrides(
            sprite,
            svg,
            overrides,
            asset_server,
            &mut resolved_segments,
        );
        if resolved_segments.is_empty() {
            continue;
        }
        let (color, normal_color) = if occluder.enabled {
            (cfg.color, cfg.normal_color)
        } else {
            (cfg.disabled_color, cfg.disabled_normal_color)
        };
        let show_normals = cfg.show_normals && occluder.cull_mode != ShadowCullMode2d::Both;
        draw_occluder_segments_2d(
            &mut debug_draw,
            &gtf.to_mat4(),
            &resolved_segments,
            color,
            normal_color,
            show_normals,
            logical_ppu,
            &project,
        );
    }
}

/// Renders all [`PointLight2d`] radius rings and spotlight/frustum cone wedges into [`DebugDraw`]
/// when [`PointLightDebugConfig::enabled`] is true.
pub fn draw_point_light_debug_system(
    (cfg, scale, visibility_filter): (
        Res<PointLightDebugConfig>,
        Res<ViewportScale>,
        OptRes<EditorVisibilityFilter>,
    ),
    mut cameras_2d: QueryView<(&Camera2d, &GlobalTransform, Option<&SceneMember>)>,
    lights: QueryView<(Entity, &GlobalTransform, &PointLight2d, Option<&SceneMember>)>,
    mut debug_draw: ResMut<DebugDraw>,
) {
    if !cfg.enabled {
        return;
    }

    let Some((_, cam, cam_tf)) = find_active_camera_2d(&mut cameras_2d) else {
        return;
    };

    let inv_dpi = 1.0 / scale.scale_factor.max(0.001);
    let logical_ppu = cam.effective_ppu() * inv_dpi;
    let project = |world_pt: Vec2| -> Vec2 { cam.world_to_screen(&cam_tf, world_pt) * inv_dpi };
    let vis_filter = visibility_filter.get();

    for (entity, gtf, light, member) in lights.iter() {
        if !entity_visible_to_view(entity, member, cam.render_layers, vis_filter) {
            continue;
        }
        let color = if !light.enabled {
            cfg.disabled_color
        } else {
            light_gizmo_color_2d(light.color, cfg.alpha)
        };
        let origin_world = gtf.translation().truncate();
        if light.is_spot() {
            let inner_color = if !light.enabled {
                Color::rgba(
                    cfg.disabled_color.0[0],
                    cfg.disabled_color.0[1],
                    cfg.disabled_color.0[2],
                    cfg.disabled_inner_alpha,
                )
            } else {
                light_gizmo_color_2d(light.color, cfg.inner_alpha)
            };
            let dir = gtf.right().truncate().normalize_or(Vec2::X);
            draw_spot_cone_2d(
                &mut debug_draw,
                origin_world,
                dir,
                light.radius,
                light.inner_angle_rad,
                light.outer_angle_rad,
                light.aperture_width,
                color,
                inner_color,
                &project,
            );
        } else {
            let center_px = project(origin_world);
            let radius_px = light.radius * logical_ppu;
            draw_screen_circle_2d(&mut debug_draw, center_px, radius_px, 32, color);
        }
    }
}

/// Draws resolved local-space [`LightOccluder2d`] segments (with winding flip for mirrored
/// transforms) and optional outward normal ticks via `project` into logical screen space.
#[allow(clippy::too_many_arguments)]
pub fn draw_occluder_segments_2d(
    debug_draw: &mut DebugDraw,
    world_mat: &Mat4,
    local_segments: &[[Vec2; 2]],
    color: Color,
    normal_color: Color,
    show_normals: bool,
    logical_ppu: f32,
    project: &impl Fn(Vec2) -> Vec2,
) {
    let flipped =
        (world_mat.x_axis.x * world_mat.y_axis.y - world_mat.x_axis.y * world_mat.y_axis.x) < 0.0;
    let tick_len_world = 7.0 / logical_ppu.max(1e-3);
    for &[la, lb] in local_segments {
        let mut wa = world_mat
            .transform_point3(Vec3::new(la.x, la.y, 0.0))
            .truncate();
        let mut wb = world_mat
            .transform_point3(Vec3::new(lb.x, lb.y, 0.0))
            .truncate();
        if flipped {
            std::mem::swap(&mut wa, &mut wb);
        }
        let pa = project(wa);
        let pb = project(wb);
        debug_draw.line_2d(pa, pb, color);
        if show_normals && (pb - pa).length_squared() >= 16.0 {
            let ws = wb - wa;
            let outward_n = Vec2::new(ws.y, -ws.x).normalize_or_zero();
            if outward_n != Vec2::ZERO {
                let mid_w = (wa + wb) * 0.5;
                let tip_w = mid_w + outward_n * tick_len_world;
                debug_draw.line_2d(project(mid_w), project(tip_w), normal_color);
            }
        }
    }
}

/// Draws a 2D spotlight or frustum aperture cone wedge plus center aim arrow in screen space.
#[allow(clippy::too_many_arguments)]
pub fn draw_spot_cone_2d(
    debug_draw: &mut DebugDraw,
    origin: Vec2,
    dir: Vec2,
    radius: f32,
    inner_angle_rad: f32,
    outer_angle_rad: f32,
    aperture_width: f32,
    outer_color: Color,
    inner_color: Color,
    project: &impl Fn(Vec2) -> Vec2,
) {
    if radius <= 1e-4 || outer_angle_rad <= 1e-4 {
        return;
    }
    let is_frustum = aperture_width > 1e-4;
    let outer = if is_frustum {
        outer_angle_rad.clamp(FRUSTUM_MIN_OUTER_ANGLE_RAD, FRUSTUM_MAX_OUTER_ANGLE_RAD)
    } else {
        outer_angle_rad.clamp(1e-4, PI)
    };
    let inner = inner_angle_rad.clamp(0.0, outer);
    let base_angle = dir.y.atan2(dir.x);
    let a_min = base_angle - outer;
    let a_max = base_angle + outer;

    let (apex, far_radius, apex_offset) = if is_frustum {
        let offset = (0.5 * aperture_width) / outer.tan();
        (origin - dir * offset, radius + offset, offset)
    } else {
        (origin, radius, 0.0)
    };

    let origin_px = project(origin);
    let p_min_px = project(apex + Vec2::new(a_min.cos(), a_min.sin()) * far_radius);
    let p_max_px = project(apex + Vec2::new(a_max.cos(), a_max.sin()) * far_radius);

    let right = Vec2::new(-dir.y, dir.x);
    if is_frustum {
        let half_w = 0.5 * aperture_width;
        let n_min_px = project(origin - right * half_w);
        let n_max_px = project(origin + right * half_w);
        // Flat near emitter aperture edge + outer frustum side rays.
        debug_draw.line_2d(n_min_px, n_max_px, outer_color);
        debug_draw.line_2d(n_min_px, p_min_px, outer_color);
        debug_draw.line_2d(n_max_px, p_max_px, outer_color);
    } else {
        // Outer cone boundary rays from apex.
        debug_draw.line_2d(origin_px, p_min_px, outer_color);
        debug_draw.line_2d(origin_px, p_max_px, outer_color);
    }

    // Outer circular arc.
    let segments = ((outer / PI) * 32.0).ceil().clamp(6.0, 32.0) as usize;
    let mut prev = p_min_px;
    for i in 1..=segments {
        let t = i as f32 / segments as f32;
        let angle = a_min + t * (a_max - a_min);
        let next = project(apex + Vec2::new(angle.cos(), angle.sin()) * far_radius);
        debug_draw.line_2d(prev, next, outer_color);
        prev = next;
    }

    // Inner cone boundary rays when distinct from outer cone.
    if inner > 1e-3 && inner < outer - 1e-3 {
        let ia_min = base_angle - inner;
        let ia_max = base_angle + inner;
        let ip_min_px = project(apex + Vec2::new(ia_min.cos(), ia_min.sin()) * far_radius);
        let ip_max_px = project(apex + Vec2::new(ia_max.cos(), ia_max.sin()) * far_radius);
        if is_frustum {
            let inner_half_w = apex_offset * inner.tan();
            let in_min_px = project(origin - right * inner_half_w);
            let in_max_px = project(origin + right * inner_half_w);
            debug_draw.line_2d(in_min_px, ip_min_px, inner_color);
            debug_draw.line_2d(in_max_px, ip_max_px, inner_color);
        } else {
            debug_draw.line_2d(origin_px, ip_min_px, inner_color);
            debug_draw.line_2d(origin_px, ip_max_px, inner_color);
        }
    }

    // Center aim direction arrow along local +X.
    let tip_world = origin + dir * (radius * 0.35).min(2.0);
    let tip_px = project(tip_world);
    debug_draw.line_2d(origin_px, tip_px, outer_color);
    let seg = tip_px - origin_px;
    let seg_len = seg.length();
    if seg_len > 6.0 {
        let fwd = seg / seg_len;
        let perp = Vec2::new(-fwd.y, fwd.x);
        debug_draw.line_2d(tip_px, tip_px - fwd * 7.0 + perp * 4.0, outer_color);
        debug_draw.line_2d(tip_px, tip_px - fwd * 7.0 - perp * 4.0, outer_color);
    }
}

/// Draws a circle in logical screen pixels using `segments` line segments.
pub fn draw_screen_circle_2d(
    debug_draw: &mut DebugDraw,
    center: Vec2,
    radius: f32,
    segments: usize,
    color: Color,
) {
    if radius <= 1.0 || segments < 3 {
        return;
    }
    let mut prev = center + Vec2::new(radius, 0.0);
    for i in 1..=segments {
        let angle = (i as f32 / segments as f32) * TAU;
        let next = center + Vec2::new(angle.cos() * radius, angle.sin() * radius);
        debug_draw.line_2d(prev, next, color);
        prev = next;
    }
}

#[inline]
fn linear_to_srgb_ch(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Computes a visible sRGB gizmo [`Color`] from a [`PointLight2d`]'s linear RGB color,
/// applying a minimum brightness floor so very dark lights remain legible.
#[must_use]
pub fn light_gizmo_color_2d(linear_rgb: [f32; 3], alpha: u8) -> Color {
    let srgb = [
        linear_to_srgb_ch(linear_rgb[0]),
        linear_to_srgb_ch(linear_rgb[1]),
        linear_to_srgb_ch(linear_rgb[2]),
    ];
    let max_c = srgb[0].max(srgb[1]).max(srgb[2]);
    let visible = if max_c < 0.35 {
        if max_c <= 1e-4 {
            [0.45, 0.45, 0.45]
        } else {
            let scale = 0.35 / max_c;
            [
                (srgb[0] * scale).min(1.0),
                (srgb[1] * scale).min(1.0),
                (srgb[2] * scale).min(1.0),
            ]
        }
    } else {
        srgb
    };
    Color::rgba(
        (visible[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (visible[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (visible[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        alpha,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MinimalPlugins;
    use crate::plugins::{ConsolePlugin, DebugDrawPlugin};
    use crate::scene::{IsolationLayer, SceneId, Transform, spawn_spatial};
    use replicant_app::PluginGroup;
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex};

    fn make_test_app(enabled: bool) -> (replicant_app::BuiltApp, Arc<Mutex<usize>>) {
        let observed = Arc::new(Mutex::new(0usize));
        let obs_clone = Arc::clone(&observed);
        let mut app = App::new();
        app.add_plugins(
            MinimalPlugins
                .add(ConsolePlugin {
                    install_logger: false,
                    ..ConsolePlugin::default()
                })
                .add(DebugDrawPlugin::default())
                .add(if enabled {
                    Lighting2dDebugDrawPlugin::enabled()
                } else {
                    Lighting2dDebugDrawPlugin::default()
                }),
        )
        .add_systems(
            ScheduleLabel::PostUpdate,
            (move |dd: Res<DebugDraw>| {
                *obs_clone.lock().unwrap() = dd.segment_count();
            })
            .after(PostUpdateSet::BoundsAndSpatial),
        );
        app.world_mut().insert_resource(ViewportScale {
            scale_factor: 1.0,
            viewport_physical: (640, 360),
        });
        let mut built = app.build().expect("build test app");

        // Spawn an active 2D camera at the origin.
        let cam_entity = spawn_spatial(built.world_mut(), Transform::IDENTITY);
        built
            .world_mut()
            .add_component(
                cam_entity,
                Camera2d::pixel_perfect(32.0, 1.0).with_viewport(640, 360),
            )
            .unwrap();
        (built, observed)
    }

    #[test]
    fn lighting_2d_debug_plugin_cvars_toggle_occluder_and_light_draw() {
        let (mut built, observed) = make_test_app(false);

        let occ_e = spawn_spatial(built.world_mut(), Transform::IDENTITY);
        built
            .world_mut()
            .add_component(occ_e, LightOccluder2d::rect(Vec2::new(2.0, 1.0)))
            .unwrap();

        let light_e = spawn_spatial(built.world_mut(), Transform::IDENTITY);
        built
            .world_mut()
            .add_component(light_e, PointLight2d::new([1.0, 1.0, 1.0], 1.0, 3.0))
            .unwrap();

        // Both disabled by default.
        built.update().unwrap();
        assert_eq!(*observed.lock().unwrap(), 0);

        // Enable occluder debug via CVar.
        crate::console::set_cvar_in_world(built.world_mut(), "lighting.occluder_debug_draw", "true")
            .unwrap();
        built.update().unwrap();
        assert!(
            built
                .world()
                .resource::<LightOccluderDebugConfig>()
                .unwrap()
                .enabled
        );
        assert_eq!(
            *observed.lock().unwrap(),
            8,
            "rect occluder should emit 4 edge segments + 4 normal ticks"
        );

        // Enable light debug via CVar too.
        crate::console::set_cvar_in_world(built.world_mut(), "lighting.light_debug_draw", "true")
            .unwrap();
        built.update().unwrap();
        assert_eq!(
            *observed.lock().unwrap(),
            8 + 32,
            "expected 8 occluder segments + 32 omni circle segments"
        );

        // Disable occluders; only light circle remains.
        crate::console::set_cvar_in_world(
            built.world_mut(),
            "lighting.occluder_debug_draw",
            "false",
        )
        .unwrap();
        built.update().unwrap();
        assert_eq!(*observed.lock().unwrap(), 32);
    }

    #[test]
    fn occluder_debug_respects_visibility_filter_and_cull_mode() {
        let (mut built, observed) = make_test_app(true);
        // Turn off light debug so we only count occluder segments.
        crate::console::set_cvar_in_world(built.world_mut(), "lighting.light_debug_draw", "false")
            .unwrap();

        let occ_two_sided = spawn_spatial(built.world_mut(), Transform::IDENTITY);
        let mut occ = LightOccluder2d::rect(Vec2::new(2.0, 2.0));
        occ.cull_mode = ShadowCullMode2d::Both;
        built.world_mut().add_component(occ_two_sided, occ).unwrap();

        // Both-sided occluder emits only 4 segments (no normal ticks).
        built.update().unwrap();
        assert_eq!(*observed.lock().unwrap(), 4);

        // Filter that excludes `occ_two_sided` emits 0 segments.
        let mut filter = EditorVisibilityFilter::default();
        filter.set_allowed(HashSet::new());
        built.world_mut().insert_resource(filter);
        built.update().unwrap();
        assert_eq!(*observed.lock().unwrap(), 0);

        // Entity on a different isolation layer is skipped.
        built
            .world_mut()
            .insert_resource(EditorVisibilityFilter::default());
        let occ_other = spawn_spatial(built.world_mut(), Transform::IDENTITY);
        built
            .world_mut()
            .add_component(occ_other, LightOccluder2d::segment(Vec2::ZERO, Vec2::X))
            .unwrap();
        built
            .world_mut()
            .add_component(
                occ_other,
                SceneMember::new(SceneId { index: 1, generation: 0 }, IsolationLayer(3)),
            )
            .unwrap();
        built.update().unwrap();
        assert_eq!(*observed.lock().unwrap(), 4);
    }

    #[test]
    fn occluder_debug_swaps_winding_for_mirrored_transform() {
        let mut dd_normal = DebugDraw::default();
        let mut dd_flipped = DebugDraw::default();
        let segs = [[Vec2::new(-1.0, 0.0), Vec2::new(1.0, 0.0)]];
        let identity = |p: Vec2| p * 32.0;

        draw_occluder_segments_2d(
            &mut dd_normal,
            &Mat4::IDENTITY,
            &segs,
            Color::WHITE,
            Color::WHITE,
            true,
            32.0,
            &identity,
        );
        let mirror = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        draw_occluder_segments_2d(
            &mut dd_flipped,
            &mirror,
            &segs,
            Color::WHITE,
            Color::WHITE,
            true,
            32.0,
            &identity,
        );

        assert_eq!(dd_normal.segment_count(), 2);
        assert_eq!(dd_flipped.segment_count(), 2);
        assert!(dd_normal.segment_count() == dd_flipped.segment_count());
    }

    #[test]
    fn point_light_debug_draws_spot_cone_and_frustum_aperture() {
        let mut dd_spot = DebugDraw::default();
        let identity = |p: Vec2| p * 32.0;
        draw_spot_cone_2d(
            &mut dd_spot,
            Vec2::ZERO,
            Vec2::X,
            4.0,
            0.3,
            0.6,
            0.0,
            Color::WHITE,
            Color::WHITE,
            &identity,
        );
        assert!(dd_spot.segment_count() >= 10);

        let mut dd_frustum = DebugDraw::default();
        draw_spot_cone_2d(
            &mut dd_frustum,
            Vec2::ZERO,
            Vec2::X,
            4.0,
            0.2,
            0.5,
            1.0,
            Color::WHITE,
            Color::WHITE,
            &identity,
        );
        // Frustum adds the near aperture edge segment relative to a point-apex cone.
        assert!(dd_frustum.segment_count() >= 11);
    }

    #[test]
    fn light_gizmo_color_2d_has_visibility_floor() {
        let black = light_gizmo_color_2d([0.0, 0.0, 0.0], 200);
        assert_eq!(black.0[3], 200);
        assert!(black.0[0] >= 100 && black.0[1] >= 100 && black.0[2] >= 100);

        let cyan = light_gizmo_color_2d([0.0, 1.0, 1.0], 230);
        assert_eq!(cyan, Color::rgba(0, 255, 255, 230));
    }
}
