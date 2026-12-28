//! CPU-side geometry validator enforcing all GPU/shader invariants on [`DecodedSvgGeometry`].

use glam::Vec2;

use crate::backend::{
    DecodedSvgGeometry, PRIM_AA_FRINGE, PRIM_CURVE_CONCAVE, PRIM_CURVE_CONVEX, PRIM_INTERIOR,
    PRIM_KIND_MASK, VERTEX_FLAG_FRINGE_OUTER, VERTEX_FLAG_IS_STROKE,
};
use crate::ir::SvgError;

/// Validates all structural, numerical, and flat-interpolation invariants on `geom`:
/// - `indices.len()` is a multiple of 3 and every index is in bounds.
/// - Every vertex has finite `position`, `curve_uv`, and `edge_tangent`, and valid `paint_index`.
/// - Every triangle's 3 vertices share identical `node_and_paint` and `PrimKind` bits
///   (ensuring provoking-vertex independence for `nointerpolation` attributes across VK/DX12/Metal).
/// - Loop-Blinn curve triangles carry canonical `curve_uv` coordinates `(0,0), (0.5,0), (1,1)`.
/// - `AA_FRINGE` outer vertices have non-zero finite `edge_tangent`; non-fringe vertices do not set `FRINGE_OUTER`.
/// - `geometry_bounds` is finite and encloses all vertices when non-empty.
pub fn validate_decoded_geometry(geom: &DecodedSvgGeometry) -> Result<(), SvgError> {
    if !geom.indices.len().is_multiple_of(3) {
        return Err(SvgError::Validation(format!(
            "index count {} is not a multiple of 3",
            geom.indices.len()
        )));
    }

    if !geom.view_box.is_empty() && !geom.view_box.is_finite() {
        return Err(SvgError::Validation("view_box is not finite".to_string()));
    }
    if !geom.content_bounds.is_empty() && !geom.content_bounds.is_finite() {
        return Err(SvgError::Validation(
            "content_bounds is not finite".to_string(),
        ));
    }

    let valid_flag_mask = PRIM_KIND_MASK | VERTEX_FLAG_FRINGE_OUTER | VERTEX_FLAG_IS_STROKE;
    let paint_count = geom.paints.len();

    for (vi, v) in geom.vertices.iter().enumerate() {
        let p = Vec2::from_array(v.position);
        let uv = Vec2::from_array(v.curve_uv);
        let tan = Vec2::from_array(v.edge_tangent);
        if !p.is_finite() || !uv.is_finite() || !tan.is_finite() {
            return Err(SvgError::Validation(format!(
                "vertex {vi} contains non-finite attribute"
            )));
        }
        if (v.flags & !valid_flag_mask) != 0 {
            return Err(SvgError::Validation(format!(
                "vertex {vi} has unknown flag bits: {:#x}",
                v.flags
            )));
        }
        if (v.paint_index() as usize) >= paint_count {
            return Err(SvgError::Validation(format!(
                "vertex {vi} paint_index {} out of bounds (paints.len() = {paint_count})",
                v.paint_index()
            )));
        }
        let kind = v.prim_kind();
        if kind != PRIM_AA_FRINGE && v.is_fringe_outer() {
            return Err(SvgError::Validation(format!(
                "vertex {vi} sets FRINGE_OUTER on non-fringe prim_kind {kind}"
            )));
        }
        if kind == PRIM_AA_FRINGE && v.is_fringe_outer() && tan.length_squared() <= 1e-10 {
            return Err(SvgError::Validation(format!(
                "vertex {vi} is AA_FRINGE outer vertex with zero edge_tangent"
            )));
        }
        if !geom.geometry_bounds.contains_point(p, 1e-4) {
            return Err(SvgError::Validation(format!(
                "vertex {vi} position {p:?} lies outside geometry_bounds {:?}",
                geom.geometry_bounds
            )));
        }
    }

    let vcount = geom.vertices.len();
    for (ti, tri) in geom.indices.as_chunks::<3>().0.iter().enumerate() {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vcount || i1 >= vcount || i2 >= vcount {
            return Err(SvgError::Validation(format!(
                "triangle {ti} index ({i0}, {i1}, {i2}) out of bounds (vertices.len() = {vcount})"
            )));
        }
        let v0 = geom.vertices[i0];
        let v1 = geom.vertices[i1];
        let v2 = geom.vertices[i2];

        if v0.node_and_paint != v1.node_and_paint || v0.node_and_paint != v2.node_and_paint {
            return Err(SvgError::Validation(format!(
                "triangle {ti} has mismatched flat node_and_paint across vertices"
            )));
        }
        let k0 = v0.prim_kind();
        if k0 != v1.prim_kind() || k0 != v2.prim_kind() {
            return Err(SvgError::Validation(format!(
                "triangle {ti} has mismatched flat prim_kind across vertices"
            )));
        }
        if v0.is_stroke() != v1.is_stroke() || v0.is_stroke() != v2.is_stroke() {
            return Err(SvgError::Validation(format!(
                "triangle {ti} has mismatched IS_STROKE bit across vertices"
            )));
        }

        match k0 {
            PRIM_CURVE_CONVEX | PRIM_CURVE_CONCAVE => {
                if v0.curve_uv != [0.0, 0.0]
                    || v1.curve_uv != [0.5, 0.0]
                    || v2.curve_uv != [1.0, 1.0]
                {
                    return Err(SvgError::Validation(format!(
                        "curve triangle {ti} has non-canonical Loop-Blinn UVs: {:?}, {:?}, {:?}",
                        v0.curve_uv, v1.curve_uv, v2.curve_uv
                    )));
                }
            }
            PRIM_INTERIOR | PRIM_AA_FRINGE => {}
            other => {
                return Err(SvgError::Validation(format!(
                    "triangle {ti} has invalid prim_kind {other}"
                )));
            }
        }
    }

    Ok(())
}
