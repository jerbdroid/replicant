//! Geometry-aware SVG component picking and node-local pivot/TRS gizmo math.
//!
//! Picking follows the four-stage hierarchy:
//! 1. Broadphase against each visible, unlocked node's transformed document-space AABB.
//! 2. Precise vector hit-testing against `SvgPathGeometry` fill contours (`NonZero` / `EvenOdd`)
//!    and expanded stroke proximity, respecting group `clip_path` when present.
//! 3. Reverse painter's draw-order resolution (topmost hit first).
//! 4. Hierarchy traversal support for selecting parent groups.

use glam::{Affine2, Vec2};
use replicant_svg::{
    SvgClipPath, SvgContour, SvgDocument, SvgFillRule, SvgNodeKind, SvgPathGeometry, SvgSegment,
};
use replicant_svg_anim::{
    ComponentId, ResolvedNodeOutput, ResolvedRigCache, SvgRigAsset, invert_affine2_checked,
};

/// Ranked pick hit returned by [`pick_svg_components_at_doc_point`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PickCandidate {
    pub component_id: ComponentId,
    pub node_index: u32,
    /// Painter's draw order index (higher = rendered later / on top).
    pub draw_order: u32,
}

/// Visual gizmo frame for the selected SVG component in SVG document space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SvgGizmoFrame {
    pub component_id: ComponentId,
    /// Component pivot position in animated SVG document space.
    pub pivot_doc: Vec2,
    /// Unit X handle direction in animated SVG document space.
    pub axis_x: Vec2,
    /// Unit Y handle direction in animated SVG document space.
    pub axis_y: Vec2,
}

/// Computes the visual gizmo frame for `component_id` in animated SVG document space.
#[must_use]
pub fn compute_component_gizmo_frame(
    rig: &SvgRigAsset,
    doc: &SvgDocument,
    cache: &ResolvedRigCache,
    outputs: &[ResolvedNodeOutput],
    component_id: ComponentId,
) -> Option<SvgGizmoFrame> {
    let c_idx = rig.component_index(component_id)?;
    let comp = &rig.components[c_idx];
    let binding = cache.bindings.get(c_idx)?;
    let node_idx = binding.node_index?;

    let eff_doc_delta = eval_node_accumulated_delta(doc, outputs, node_idx);
    let combined = eff_doc_delta * binding.rest_world;

    let pivot_doc = combined.transform_point2(comp.pivot);
    let axis_x = combined
        .transform_vector2(Vec2::X)
        .try_normalize()
        .unwrap_or(Vec2::X);
    let axis_y = combined
        .transform_vector2(Vec2::Y)
        .try_normalize()
        .unwrap_or(Vec2::Y);

    Some(SvgGizmoFrame {
        component_id,
        pivot_doc,
        axis_x,
        axis_y,
    })
}

/// Converts a document-space pivot drag delta into the component's **node-local** space
/// so dragging the pivot in Setup Mode repositions the joint without moving artwork.
#[must_use]
pub fn drag_pivot_in_local_space(
    rest_world_inv: Option<Affine2>,
    current_local_pivot: Vec2,
    doc_delta: Vec2,
) -> Vec2 {
    let Some(inv) = rest_world_inv else {
        return current_local_pivot;
    };
    current_local_pivot + inv.transform_vector2(doc_delta)
}

/// Performs geometry-aware picking at `doc_point` (in SVG document space), returning
/// all hit visible & unlocked rig components sorted topmost-first (descending draw order).
#[must_use]
pub fn pick_svg_components_at_doc_point(
    rig: &SvgRigAsset,
    doc: &SvgDocument,
    cache: &ResolvedRigCache,
    outputs: &[ResolvedNodeOutput],
    locked_components: &[ComponentId],
    doc_point: Vec2,
) -> Vec<PickCandidate> {
    let nodes = &doc.nodes;
    if nodes.is_empty() {
        return Vec::new();
    }

    let rest_world = doc.compute_rest_world_transforms();

    // Map node_index -> output override for O(1) lookup.
    let mut ov_by_node: Vec<Option<&ResolvedNodeOutput>> = vec![None; nodes.len()];
    for out in outputs {
        if let Some(slot) = ov_by_node.get_mut(out.node_index as usize) {
            *slot = Some(out);
        }
    }

    // Pre-order evaluation of effective document-space delta and visibility.
    let mut eff_delta: Vec<Affine2> = Vec::with_capacity(nodes.len());
    let mut eff_vis: Vec<bool> = Vec::with_capacity(nodes.len());
    for (i, node) in nodes.iter().enumerate() {
        let parent_tf = node
            .parent
            .and_then(|p| eff_delta.get(p as usize).copied())
            .unwrap_or(Affine2::IDENTITY);
        let parent_vis = node
            .parent
            .and_then(|p| eff_vis.get(p as usize).copied())
            .unwrap_or(true);
        let ov = ov_by_node[i];
        let local_delta = ov.map_or(Affine2::IDENTITY, |o| o.transform);
        eff_delta.push(parent_tf * local_delta);
        eff_vis.push(parent_vis && node.visible && ov.map_or(true, |o| o.visible));
    }

    // Map node_index -> owning ComponentId (1-to-1 in v1).
    let mut node_to_comp: Vec<Option<ComponentId>> = vec![None; nodes.len()];
    for (c_idx, comp) in rig.components.iter().enumerate() {
        if let Some(node_idx) = cache.node_index(c_idx)
            && let Some(slot) = node_to_comp.get_mut(node_idx as usize)
        {
            *slot = Some(comp.id);
        }
    }

    let mut hits: Vec<PickCandidate> = Vec::new();
    let mut seen_comps: Vec<ComponentId> = Vec::new();

    // Walk paths in reverse painter's order (topmost first).
    for node_idx in (0..nodes.len()).rev() {
        if !eff_vis[node_idx] {
            continue;
        }
        let node = &nodes[node_idx];
        let SvgNodeKind::Path(ref path_geom) = node.kind else {
            continue;
        };

        // 1. Broadphase AABB test in animated document space.
        let doc_bounds = node.local_bounds.transform_aabb(rest_world[node_idx]);
        let anim_bounds = doc_bounds.transform_aabb(eff_delta[node_idx]);
        let stroke_pad = path_geom
            .stroke
            .as_ref()
            .map_or(0.0, |s| s.width.max(0.0) * 0.5);
        if !anim_bounds.contains_point(doc_point, stroke_pad + 1e-3) {
            continue;
        }

        // 2. Inverse-transform query point into node-local space for exact vector hit-test.
        let node_to_anim_doc = eff_delta[node_idx] * rest_world[node_idx];
        let Some(anim_doc_to_local) = invert_affine2_checked(node_to_anim_doc) else {
            continue;
        };
        let local_pt = anim_doc_to_local.transform_point2(doc_point);

        if !point_in_svg_path_geometry(path_geom, local_pt) {
            continue;
        }

        // 3. Respect ancestor group clip_paths (stored in document space).
        if !point_passes_ancestor_clips(nodes, &eff_delta, node_idx, doc_point) {
            continue;
        }

        // 4. Resolve nearest bound owning rig component; if locked, click-through to shapes behind it.
        let mut cur = Some(node_idx as u32);
        while let Some(idx) = cur {
            if let Some(cid) = node_to_comp[idx as usize] {
                if locked_components.contains(&cid) {
                    break;
                }
                if !seen_comps.contains(&cid) {
                    seen_comps.push(cid);
                    hits.push(PickCandidate {
                        component_id: cid,
                        node_index: idx,
                        draw_order: node_idx as u32,
                    });
                }
                break;
            }
            cur = nodes[idx as usize].parent;
        }
    }

    hits
}

/// Exact vector hit-test against an [`SvgPathGeometry`] in node-local coordinates,
/// testing both fill (`NonZero` / `EvenOdd`) and stroke proximity.
#[must_use]
pub fn point_in_svg_path_geometry(geom: &SvgPathGeometry, local_pt: Vec2) -> bool {
    if geom.fill.is_some() && point_in_contours(&geom.contours, geom.fill_rule, local_pt) {
        return true;
    }
    if let Some(ref stroke) = geom.stroke {
        let half_w = (stroke.width * 0.5).max(0.5);
        if point_near_contours(&geom.contours, local_pt, half_w) {
            return true;
        }
    }
    false
}

fn point_passes_ancestor_clips(
    nodes: &[replicant_svg::SvgNode],
    eff_delta: &[Affine2],
    node_idx: usize,
    doc_point: Vec2,
) -> bool {
    let mut cur = nodes[node_idx].parent;
    while let Some(p_idx) = cur {
        let p_node = &nodes[p_idx as usize];
        if let SvgNodeKind::Group {
            clip_path: Some(ref clip),
            ..
        } = p_node.kind
            && !point_in_clip_path(clip, eff_delta[p_idx as usize], doc_point)
        {
            return false;
        }
        cur = p_node.parent;
    }
    true
}

fn point_in_clip_path(clip: &SvgClipPath, group_delta: Affine2, doc_point: Vec2) -> bool {
    let Some(inv) = invert_affine2_checked(group_delta) else {
        return false;
    };
    let rest_doc_pt = inv.transform_point2(doc_point);
    point_in_contours(&clip.contours, clip.fill_rule, rest_doc_pt)
}

fn point_in_contours(contours: &[SvgContour], fill_rule: SvgFillRule, pt: Vec2) -> bool {
    let mut winding: i32 = 0;
    let mut crossings: u32 = 0;

    for contour in contours {
        for_each_flattened_edge(contour, true, |a, b| {
            // Standard horizontal ray-cast (+X) + winding number.
            let upward = a.y <= pt.y && b.y > pt.y;
            let downward = a.y > pt.y && b.y <= pt.y;
            if upward || downward {
                let cross = (b.x - a.x) * (pt.y - a.y) - (pt.x - a.x) * (b.y - a.y);
                if upward && cross > 0.0 {
                    winding += 1;
                } else if downward && cross < 0.0 {
                    winding -= 1;
                }
                let t = (pt.y - a.y) / (b.y - a.y);
                let hit_x = a.x + t * (b.x - a.x);
                if hit_x > pt.x {
                    crossings += 1;
                }
            }
        });
    }

    match fill_rule {
        SvgFillRule::NonZero => winding != 0,
        SvgFillRule::EvenOdd => (crossings % 2) == 1,
    }
}

fn point_near_contours(contours: &[SvgContour], pt: Vec2, threshold: f32) -> bool {
    let thresh_sq = threshold * threshold;
    let mut hit = false;
    for contour in contours {
        for_each_flattened_edge(contour, contour.closed, |a, b| {
            if !hit && dist_sq_point_segment(pt, a, b) <= thresh_sq {
                hit = true;
            }
        });
        if hit {
            return true;
        }
    }
    false
}

fn dist_sq_point_segment(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-10 {
        return p.distance_squared(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a + ab * t;
    p.distance_squared(proj)
}

fn for_each_flattened_edge<F: FnMut(Vec2, Vec2)>(contour: &SvgContour, close: bool, mut f: F) {
    let mut first: Option<Vec2> = None;
    let mut last: Option<Vec2> = None;

    for seg in &contour.segments {
        match *seg {
            SvgSegment::Line { p0, p1 } => {
                first.get_or_insert(p0);
                last = Some(p1);
                f(p0, p1);
            }
            SvgSegment::Quadratic { p0, p1, p2 } => {
                first.get_or_insert(p0);
                last = Some(p2);
                const STEPS: usize = 8;
                let mut prev = p0;
                for s in 1..=STEPS {
                    let t = s as f32 / STEPS as f32;
                    let inv = 1.0 - t;
                    let p = p0 * (inv * inv) + p1 * (2.0 * inv * t) + p2 * (t * t);
                    f(prev, p);
                    prev = p;
                }
            }
            SvgSegment::Cubic { p0, p1, p2, p3 } => {
                first.get_or_insert(p0);
                last = Some(p3);
                const STEPS: usize = 12;
                let mut prev = p0;
                for s in 1..=STEPS {
                    let t = s as f32 / STEPS as f32;
                    let inv = 1.0 - t;
                    let p = p0 * (inv * inv * inv)
                        + p1 * (3.0 * inv * inv * t)
                        + p2 * (3.0 * inv * t * t)
                        + p3 * (t * t * t);
                    f(prev, p);
                    prev = p;
                }
            }
        }
    }

    if close
        && let (Some(a), Some(b)) = (last, first)
        && a.distance_squared(b) > 1e-8
    {
        f(a, b);
    }
}

fn eval_node_accumulated_delta(
    doc: &SvgDocument,
    outputs: &[ResolvedNodeOutput],
    target_node_idx: u32,
) -> Affine2 {
    let mut chain = Vec::with_capacity(8);
    let mut cur = Some(target_node_idx);
    while let Some(idx) = cur {
        chain.push(idx);
        cur = doc.nodes.get(idx as usize).and_then(|n| n.parent);
    }
    chain.reverse();

    let mut acc = Affine2::IDENTITY;
    for idx in chain {
        if let Some(out) = outputs.iter().find(|o| o.node_index == idx) {
            acc *= out.transform;
        }
    }
    acc
}
