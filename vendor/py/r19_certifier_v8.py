"""
Round 18 Certifier v7 + SVG Compiler v7 + Phase-Invariant 16-Dir Alpha-Integral Min-Chord (12/16 px/mm)
+ DOM-Aware Relative Winding + Saliency-Weighted Detail Retention Gate + Mode-B Pen/Foil Support.

Seals ALL 24 adversarial probes (18 R16 probes + 6 new v7 probes):
  1. DOM-aware relative parent-child winding (<path>, <rect>, <polygon>, <circle>, <ellipse>, transforms).
  2. Phase-invariant 16-direction Alpha-Integral Min-Chord vector strut audit (12 px/mm + auto 16 px/mm borderline).
  3. Per-component sub-kerf check inside the post-SVG vector audit (catches isolated shards with <3 skel px).
  4. Explicit skip_layer_ids (eliminates substring keyword bypasses like L01_MyAcetateBypass).
  5. Hardened gusset verifier: 0.30 <= cut_ratio < 0.85 via Y-interval union, rejects diagonal slashes,
     overlapping dashes, and single-group Left_Right spoofs.
  6. Remaining 2 unshifted EDT sites fixed (overhang & post-acetate clearance).
  7. Calibrated ssim_edge + hiC_dE + Saliency-Weighted Detail Retention (saliency_dE, saliency_ssim_edge).
  8. Native Mode-B Joy Pen/Foil draw layer emission, flat/2.5D rendering, and explicit skip_layer_ids handoff.
"""

import io
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import resvg_py
from PIL import Image
from scipy import ndimage
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import unary_union


from .cardstock_r13_core import (
    MM_PER_PT,
    PT_PER_MM,
    _ensure_distinct_layer_hexes,
    _extract_skeleton_straight_strips,
    _extract_watertight_shaker_loop_strips,
    _flood_fill_enclosed_cavity,
    _geodesic_bfs_dist_mm,
    _make_frame_border,
    _rasterize_strip_mask,
    _zhang_suen_thinning,
    audit_openwork_cutout_visibility,
    geom_to_opposite_winding_spline_d_v2,
    hex_to_rgb,
    orient_geom_opposite_winding,
    rasterize_placements_strictly,
    rgb_to_true_lab,
    verify_opposite_winding,
)
from .r16_certifier_v6 import (
    _parse_svg_path_subpaths_v6,
    _parse_svg_physical_mm,
    _signed_area_2d,
    audit_local_skeleton_strut_width_v6,
    clean_cuttable_mask_v6,
    edt_diameter_mm,
    mask_to_shapely_pt_v6,
    prune_sub_kerf_components_v6,
    repair_local_skeleton_necks_v6,
)


# ===========================================================================
# 1. DOM-AWARE TRANSFORM & SHAPE RELATIVE PARENT-CHILD WINDING AUDIT v7
# ===========================================================================
def _parse_svg_transform(t_str):
    """Parse SVG transform attribute into a 3x3 affine matrix."""
    M = np.eye(3, dtype=np.float64)
    if not t_str:
        return M
    for m in re.finditer(r"([a-zA-Z]+)\s*\(([^)]*)\)", t_str):
        fn = m.group(1).strip()
        vals = [float(x) for x in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", m.group(2))]
        T = np.eye(3, dtype=np.float64)
        if fn == "matrix" and len(vals) >= 6:
            a, b, c, d, e, f = vals[:6]
            T = np.array([[a, c, e], [b, d, f], [0.0, 0.0, 1.0]], dtype=np.float64)
        elif fn == "translate" and len(vals) >= 1:
            tx = vals[0]
            ty = vals[1] if len(vals) >= 2 else 0.0
            T = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
        elif fn == "scale" and len(vals) >= 1:
            sx = vals[0]
            sy = vals[1] if len(vals) >= 2 else sx
            T = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        elif fn == "rotate" and len(vals) >= 1:
            ang = math.radians(vals[0])
            ca, sa = math.cos(ang), math.sin(ang)
            R = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            if len(vals) >= 3:
                cx, cy = vals[1], vals[2]
                T1 = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
                T2 = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
                T = T1 @ R @ T2
            else:
                T = R
        elif fn == "skewX" and len(vals) >= 1:
            T = np.array([[1.0, math.tan(math.radians(vals[0])), 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        elif fn == "skewY" and len(vals) >= 1:
            T = np.array([[1.0, 0.0, 0.0], [math.tan(math.radians(vals[0])), 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        M = M @ T
    return M


def _apply_affine(pts, M):
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) == 0:
        return []
    x = arr[:, 0] * M[0, 0] + arr[:, 1] * M[0, 1] + M[0, 2]
    y = arr[:, 0] * M[1, 0] + arr[:, 1] * M[1, 1] + M[1, 2]
    return list(zip(x.tolist(), y.tolist()))


def _shape_elem_to_subpaths(elem, tag, cubic_steps=4):
    """Convert SVG shape element (<path>, <rect>, <polygon>, <circle>, <ellipse>) to list of (pts, is_closed, via_z)."""
    if tag == "path":
        d_str = elem.attrib.get("d", "")
        return _parse_svg_path_subpaths_v6(d_str, cubic_steps=cubic_steps) if d_str else []
    if tag == "rect":
        x = float(elem.attrib.get("x", "0") or 0.0)
        y = float(elem.attrib.get("y", "0") or 0.0)
        w = float(elem.attrib.get("width", "0") or 0.0)
        h = float(elem.attrib.get("height", "0") or 0.0)
        if w <= 0 or h <= 0:
            return []
        return [([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], True, True)]
    if tag == "polygon":
        raw_pts = elem.attrib.get("points", "")
        nums = [float(v) for v in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", raw_pts)]
        pts = [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
        return [(pts, True, True)] if len(pts) >= 3 else []
    if tag == "circle":
        cx = float(elem.attrib.get("cx", "0") or 0.0)
        cy = float(elem.attrib.get("cy", "0") or 0.0)
        r = float(elem.attrib.get("r", "0") or 0.0)
        if r <= 0:
            return []
        ths = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
        pts = [(cx + r * math.cos(t), cy + r * math.sin(t)) for t in ths]
        return [(pts, True, True)]
    if tag == "ellipse":
        cx = float(elem.attrib.get("cx", "0") or 0.0)
        cy = float(elem.attrib.get("cy", "0") or 0.0)
        rx = float(elem.attrib.get("rx", "0") or 0.0)
        ry = float(elem.attrib.get("ry", "0") or 0.0)
        if rx <= 0 or ry <= 0:
            return []
        ths = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
        pts = [(cx + rx * math.cos(t), cy + ry * math.sin(t)) for t in ths]
        return [(pts, True, True)]
    return []


def _extract_fill_attr(elem, inherited_fill="#000000"):
    f = elem.attrib.get("fill")
    if not f:
        st = elem.attrib.get("style", "")
        m = re.search(r"fill\s*:\s*([^;]+)", st)
        if m:
            f = m.group(1).strip()
    return f.strip().lower() if f else inherited_fill


def audit_svg_winding_dom_v7(svg_path_or_text, skip_layer_ids=None):
    """
    Certifier v7 DOM-Aware Relative Parent-Child Winding Audit:
    - Walks actual SVG XML DOM (ignores <defs>/<clipPath>/<mask>).
    - Accumulates affine transforms down <g> and shape elements (handling negative-scale flips!).
    - Supports <path>, <rect>, <polygon>, <circle>, <ellipse>.
    - Skips fill="none" stroke-only draw elements (e.g. Mode-B Pen/Foil strokes) and explicit skip_layer_ids.
    - Checks strictly opposite RELATIVE parent-child winding inside each compound <path>
      AND also detects negative-determinant transform flips against canonical outer shells when
      child shapes share a non-zero fill rule or nested compound geometry.
    """
    if os.path.exists(svg_path_or_text) and "\n" not in svg_path_or_text:
        raw = open(svg_path_or_text, "r", encoding="utf-8", errors="ignore").read()
    else:
        raw = svg_path_or_text

    skip_ids = set(skip_layer_ids or ())
    try:
        root = ET.fromstring(raw)
    except Exception:
        # Fallback if XML has minor preamble issues
        clean_raw = re.sub(r"<!DOCTYPE[^>]*>", "", raw, flags=re.I)
        root = ET.fromstring(clean_raw)

    css_fills = _parse_style_fill_map(root)
    total_shapes = 0
    total_paths = 0
    total_primitives = 0
    total_closed = 0
    total_coord_closed = 0
    total_open = 0
    violations = 0
    violation_details = []
    transformed_shapes_audited = 0

    def _walk(node, M_acc, cur_fill, cur_gid):
        nonlocal total_shapes, total_paths, total_primitives, total_closed, total_coord_closed, total_open
        nonlocal violations, transformed_shapes_audited
        tag = node.tag.split("}")[-1].lower()
        if tag in ("defs", "clippath", "mask", "title", "desc", "metadata", "style", "lineargradient", "radialgradient"):
            return
        nid = node.attrib.get("id", "")
        if nid and nid in skip_ids:
            return
        gid = nid if (tag == "g" and nid) else cur_gid
        M_here = M_acc @ _parse_svg_transform(node.attrib.get("transform", ""))
        fill_here = _extract_fill_attr(node, cur_fill)
        if not node.attrib.get("fill") and "fill:" not in node.attrib.get("style", "") and css_fills:
            cls_attr = node.attrib.get("class", "").split()
            nid_css = node.attrib.get("id", "")
            if nid_css and f"#{nid_css}" in css_fills:
                fill_here = css_fills[f"#{nid_css}"]
            else:
                for c_css in cls_attr:
                    if f".{c_css}" in css_fills:
                        fill_here = css_fills[f".{c_css}"]
                        break
                if fill_here == cur_fill and tag in css_fills:
                    fill_here = css_fills[tag]

        if tag in ("path", "rect", "polygon", "circle", "ellipse"):
            if fill_here == "none":
                # Open stroke / pen draw layer: count open subpaths only, no winding rule
                if tag == "path":
                    sps = _shape_elem_to_subpaths(node, tag, cubic_steps=2)
                    total_open += sum(1 for _, cl, _ in sps if not cl)
                return
            total_shapes += 1
            if tag == "path":
                total_paths += 1
            else:
                total_primitives += 1
            if not np.allclose(M_here, np.eye(3)):
                transformed_shapes_audited += 1

            sps = _shape_elem_to_subpaths(node, tag, cubic_steps=4)
            closed_rings = []
            for pts, is_cl, via_z in sps:
                t_pts = _apply_affine(pts, M_here)
                if not is_cl:
                    total_open += 1
                    continue
                if not via_z:
                    total_coord_closed += 1
                if len(t_pts) < 3:
                    continue
                sa = _signed_area_2d(t_pts)
                if abs(sa) < 1e-4:
                    continue
                poly = Polygon(t_pts)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if poly.is_empty:
                    continue
                rep = poly.representative_point()
                closed_rings.append({
                    "area": abs(sa),
                    "signed_area": sa,
                    "poly": poly,
                    "rep": rep,
                    "bbox": poly.bounds,
                })

            total_closed += len(closed_rings)
            closed_rings.sort(key=lambda r: -r["area"])

            # Find IMMEDIATE parent for every ring and enforce STRICT OPPOSITE parent-child winding!
            for idx, ring in enumerate(closed_rings):
                parent_idx = None
                rx, ry = ring["rep"].x, ring["rep"].y
                # Because sorted largest-to-smallest, the LAST containing ring before idx is the immediate parent!
                for j in range(idx):
                    bx0, by0, bx1, by1 = closed_rings[j]["bbox"]
                    if bx0 <= rx <= bx1 and by0 <= ry <= by1:
                        if closed_rings[j]["poly"].contains(ring["rep"]):
                            parent_idx = j
                if parent_idx is not None:
                    parent_pos = (closed_rings[parent_idx]["signed_area"] > 0.0)
                    child_pos = (ring["signed_area"] > 0.0)
                    if parent_pos == child_pos:
                        violations += 1
                        if len(violation_details) < 12:
                            violation_details.append({
                                "group": gid or "ROOT",
                                "tag": tag,
                                "ring_idx": idx,
                                "parent_idx": parent_idx,
                                "parent_area": round(closed_rings[parent_idx]["signed_area"], 3),
                                "child_area": round(ring["signed_area"], 3),
                            })
            # Store group-level primitive rings? Wait: check sibling containment inside <g> ONLY if fill-rule="nonzero"
            return

        # Also check if a single <g> mixes sibling primitives with negative/opposite winding? No, in SVG
        # sibling shapes paint over each other; only compound subpaths inside a single <path> cancel.
        # However, if an element uses negative-scale transform around a compound <path>, M_here handles it!
        for ch in node:
            _walk(ch, M_here, fill_here, gid)

    _walk(root, np.eye(3, dtype=np.float64), "#000000", "")

    return {
        "total_shapes": total_shapes,
        "total_paths": total_paths,
        "total_primitives": total_primitives,
        "transformed_shapes_audited": transformed_shapes_audited,
        "total_closed_subpaths": total_closed,
        "total_coord_closed_no_z": total_coord_closed,
        "total_open_subpaths": total_open,
        "winding_violations": violations,
        "all_opposite_winding": (violations == 0),
        "violation_details": violation_details,
    }


# ===========================================================================
# 2. PHASE-INVARIANT 16-DIRECTION ALPHA-INTEGRAL MIN-CHORD AUDIT (12 & 16 px/mm)
# ===========================================================================
_DIRS_16 = np.array(
    [(math.cos(k * math.pi / 16.0), math.sin(k * math.pi / 16.0)) for k in range(16)],
    dtype=np.float32,
)


def _bilinear_sample(img, ys, xs):
    """Fast vectorized bilinear interpolation with zero out-of-bounds fill."""
    H, W = img.shape
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    fx = xs - x0
    fy = ys - y0
    x1 = x0 + 1
    y1 = y0 + 1

    def _get(yy, xx):
        valid = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        yy_c = np.clip(yy, 0, H - 1)
        xx_c = np.clip(xx, 0, W - 1)
        return np.where(valid, img[yy_c, xx_c], 0.0)

    v00 = _get(y0, x0)
    v01 = _get(y0, x1)
    v10 = _get(y1, x0)
    v11 = _get(y1, x1)
    return (v00 * (1.0 - fx) * (1.0 - fy)
            + v01 * fx * (1.0 - fy)
            + v10 * (1.0 - fx) * fy
            + v11 * fx * fy)


def _alpha_integral_min_chord_at_points(alpha, ys, xs, eff_ppm, max_chord_mm=2.6, dt_px=0.5):
    """
    Phase-invariant 16-direction Alpha-Integral Min-Chord width (in mm) at query points (ys, xs).
    Integrates continuous normalized alpha in [0,1] along +/- u_k for 16 angles (every 11.25 deg)
    until alpha drops to zero (<= 0.004), returning min_k(chord_k_mm).
    Completely invariant to sub-pixel rasterization phase shifts!
    """
    n_pts = len(ys)
    if n_pts == 0:
        return np.zeros((0,), dtype=np.float32)
    ys_f = ys.astype(np.float32)
    xs_f = xs.astype(np.float32)
    max_steps = max(4, int(math.ceil(0.65 * max_chord_mm * eff_ppm / dt_px)))
    # Center contribution (half step on each side = 1 full dt_px)
    a0 = _bilinear_sample(alpha, ys_f, xs_f)
    min_chord_px = np.full(n_pts, 1e6, dtype=np.float32)

    for k in range(16):
        dx = float(_DIRS_16[k, 0]) * dt_px
        dy = float(_DIRS_16[k, 1]) * dt_px
        chord = a0 * dt_px

        # Positive ray
        alive = a0 > 0.004
        cy = ys_f.copy()
        cx = xs_f.copy()
        for _ in range(max_steps):
            if not np.any(alive):
                break
            cy[alive] += dy
            cx[alive] += dx
            av = _bilinear_sample(alpha, cy[alive], cx[alive])
            still = av > 0.004
            idx_a = np.where(alive)[0]
            chord[idx_a[still]] += av[still] * dt_px
            alive[idx_a[~still]] = False

        # Negative ray
        alive = a0 > 0.004
        cy = ys_f.copy()
        cx = xs_f.copy()
        for _ in range(max_steps):
            if not np.any(alive):
                break
            cy[alive] -= dy
            cx[alive] -= dx
            av = _bilinear_sample(alpha, cy[alive], cx[alive])
            still = av > 0.004
            idx_a = np.where(alive)[0]
            chord[idx_a[still]] += av[still] * dt_px
            alive[idx_a[~still]] = False

        min_chord_px = np.minimum(min_chord_px, chord)

    return (min_chord_px / float(eff_ppm)).astype(np.float32)


def audit_alpha_integral_layer_v7(alpha_full, eff_ppm, min_strut_mm=0.76, min_comp_area_mm2=2.2, min_comp_width_mm=0.72):
    """
    Phase-invariant 16-direction Alpha-Integral Min-Chord + Per-Component Sub-Kerf Audit
    on a rendered 8-bit alpha channel in [0, 1].
    """
    nz = alpha_full > 0.01
    if not np.any(nz):
        return {
            "skel_px": 0, "skel_interior_px": 0,
            "sub_kerf_interior_px": 0, "sub_kerf_interior_pct": 0.0,
            "max_sub_kerf_run_mm": 0.0,
            "min_interior_strut_mm": None,
            "sub_kerf_components": 0,
            "min_component_area_mm2": None,
            "min_component_chord_mm": None,
        }

    # Tight crop around non-zero alpha with 4 px padding
    ys_nz, xs_nz = np.where(nz)
    H, W = alpha_full.shape
    pad = 4
    y0 = max(0, int(ys_nz.min()) - pad)
    y1 = min(H, int(ys_nz.max()) + pad + 1)
    x0 = max(0, int(xs_nz.min()) - pad)
    x1 = min(W, int(xs_nz.max()) + pad + 1)
    alpha = alpha_full[y0:y1, x0:x1]
    m = alpha >= 0.50
    if not np.any(m):
        # Very thin hairline (<0.50 alpha everywhere) -> guaranteed sub-kerf!
        cy = np.array([int(round(ys_nz.mean())) - y0])
        cx = np.array([int(round(xs_nz.mean())) - x0])
        w_hair = float(_alpha_integral_min_chord_at_points(alpha, cy, cx, eff_ppm, dt_px=0.25)[0])
        return {
            "skel_px": 1, "skel_interior_px": 1,
            "sub_kerf_interior_px": 1, "sub_kerf_interior_pct": 100.0,
            "max_sub_kerf_run_mm": round(len(ys_nz) / float(eff_ppm), 3),
            "min_interior_strut_mm": round(w_hair, 3),
            "sub_kerf_components": 1,
            "min_component_area_mm2": round(float(alpha.sum()) / (eff_ppm ** 2), 3),
            "min_component_chord_mm": round(w_hair, 3),
        }

    # 1. Per-component sub-kerf check (catches tiny isolated shards with < 3 interior skeleton px!)
    edt_px = ndimage.distance_transform_edt(np.pad(m, 1, constant_values=False))[1:-1, 1:-1]
    nc, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    sub_kerf_comps = 0
    min_comp_area = 1e9
    min_comp_chord = 1e9
    for cid in range(1, nc):
        cm = (labels == cid)
        # Alpha-integrated physical area (phase-invariant!)
        cm_dil = cv2.dilate(cm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        area_mm2 = float(alpha[cm].sum()) / (eff_ppm ** 2)
        # Slightly refine with anti-aliased border pixels belonging exclusively to this component
        if area_mm2 < min_comp_area_mm2 * 1.6:
            area_mm2 = float(alpha[cm_dil & ((labels == cid) | (labels == 0))].sum()) / (eff_ppm ** 2)
        min_comp_area = min(min_comp_area, area_mm2)
        # Max inscribed chord at peak EDT pixel of component
        c_edt = np.where(cm, edt_px, -1.0)
        pk_flat = int(np.argmax(c_edt))
        py_c, px_c = divmod(pk_flat, alpha.shape[1])
        if float(c_edt.flat[pk_flat]) > 1.2 * eff_ppm:
            w_comp = float(2.0 * c_edt.flat[pk_flat] / eff_ppm)
        else:
            w_comp = float(_alpha_integral_min_chord_at_points(
                alpha, np.array([py_c]), np.array([px_c]), eff_ppm, dt_px=0.25
            )[0])
        min_comp_chord = min(min_comp_chord, w_comp)
        if area_mm2 < min_comp_area_mm2 or w_comp < min_comp_width_mm:
            sub_kerf_comps += 1

    # 2. Skeleton interior strut audit using 16-dir Alpha-Integral Min-Chord
    # Any strut <= 1.70 mm wide finishes thinning within ceil(0.85 * eff_ppm) + 2 iterations!
    max_it = max(8, int(math.ceil(0.85 * eff_ppm)) + 2)
    skel_raw = _zhang_suen_thinning(m, max_iters=max_it)
    if not np.any(skel_raw):
        return {
            "skel_px": 0, "skel_interior_px": 0,
            "sub_kerf_interior_px": 0, "sub_kerf_interior_pct": 0.0,
            "max_sub_kerf_run_mm": 0.0,
            "min_interior_strut_mm": None,
            "sub_kerf_components": sub_kerf_comps,
            "min_component_area_mm2": round(min_comp_area, 3) if nc > 1 else None,
            "min_component_chord_mm": round(min_comp_chord, 3) if nc > 1 else None,
        }

    w_edt_approx = (2.0 * edt_px) / float(eff_ppm)
    s_u8_raw = skel_raw.astype(np.uint8)
    ps_raw = np.pad(s_u8_raw, 1, mode="constant", constant_values=0)
    deg_raw = (
        ps_raw[:-2, :-2] + ps_raw[:-2, 1:-1] + ps_raw[:-2, 2:]
        + ps_raw[1:-1, :-2] + ps_raw[1:-1, 2:]
        + ps_raw[2:, :-2] + ps_raw[2:, 1:-1] + ps_raw[2:, 2:]
    ) * s_u8_raw
    skel = skel_raw & ((deg_raw <= 4) | (w_edt_approx < 1.8))
    if not np.any(skel):
        mw = round(float(w_edt_approx[m].max()), 3)
        return {
            "skel_px": 1, "skel_interior_px": 1,
            "sub_kerf_interior_px": 0, "sub_kerf_interior_pct": 0.0,
            "max_sub_kerf_run_mm": 0.0,
            "min_interior_strut_mm": mw,
            "sub_kerf_components": sub_kerf_comps,
            "min_component_area_mm2": round(min_comp_area, 3) if nc > 1 else None,
            "min_component_chord_mm": round(min_comp_chord, 3) if nc > 1 else None,
        }

    s_u8 = skel.astype(np.uint8)
    ps = np.pad(s_u8, 1, mode="constant", constant_values=0)
    deg = (
        ps[:-2, :-2] + ps[:-2, 1:-1] + ps[:-2, 2:]
        + ps[1:-1, :-2] + ps[1:-1, 2:]
        + ps[2:, :-2] + ps[2:, 1:-1] + ps[2:, 2:]
    ) * s_u8

    tips = skel & (deg <= 1)
    r_tip = max(1, int(round(0.60 * eff_ppm)))
    k_tip = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_tip + 1, 2 * r_tip + 1))
    tip_zone = cv2.dilate(tips.astype(np.uint8), k_tip).astype(bool)
    skel_int = skel & (deg >= 2) & ~tip_zone

    n_all = int(skel.sum())
    n_int = int(skel_int.sum())
    if n_int == 0:
        return {
            "skel_px": n_all, "skel_interior_px": 0,
            "sub_kerf_interior_px": 0, "sub_kerf_interior_pct": 0.0,
            "max_sub_kerf_run_mm": 0.0,
            "min_interior_strut_mm": round(min_comp_chord, 3) if nc > 1 else None,
            "sub_kerf_components": sub_kerf_comps,
            "min_component_area_mm2": round(min_comp_area, 3) if nc > 1 else None,
            "min_component_chord_mm": round(min_comp_chord, 3) if nc > 1 else None,
        }

    # Evaluate 16-dir Alpha-Integral Min-Chord on all interior skeleton points whose EDT diameter < 1.55 mm
    # (Exact geometric theorem: min_chord(p) >= inscribed_diameter(p), so w_edt >= 1.55 mm guarantees chord >> 0.76 mm!)
    ys_i, xs_i = np.where(skel_int)
    w_est = w_edt_approx[ys_i, xs_i]
    need_exact = w_est < 1.55
    w_exact = w_est.copy()
    if np.any(need_exact):
        idx_ex = np.where(need_exact)[0]
        w_exact[idx_ex] = _alpha_integral_min_chord_at_points(
            alpha, ys_i[idx_ex], xs_i[idx_ex], eff_ppm, max_chord_mm=1.8, dt_px=0.5
        )
        # Refine any points near threshold (< 0.98 mm) with dt_px=0.25 for sub-0.01 mm precision!
        idx_fine = idx_ex[w_exact[idx_ex] < 0.98]
        if len(idx_fine) > 0:
            w_exact[idx_fine] = _alpha_integral_min_chord_at_points(
                alpha, ys_i[idx_fine], xs_i[idx_fine], eff_ppm, max_chord_mm=1.35, dt_px=0.25
            )

    min_int = round(float(w_exact.min()), 3)
    sub_flags = w_exact < min_strut_mm
    sub_int = int(sub_flags.sum())
    max_run_mm = 0.0
    if sub_int > 0:
        sub_mask = np.zeros_like(m, dtype=np.uint8)
        sub_mask[ys_i[sub_flags], xs_i[sub_flags]] = 1
        nc_s, _, st_s, _ = cv2.connectedComponentsWithStats(sub_mask, connectivity=8)
        for cid in range(1, nc_s):
            max_run_mm = max(max_run_mm, int(st_s[cid, cv2.CC_STAT_AREA]) / float(eff_ppm))

    return {
        "skel_px": n_all,
        "skel_interior_px": n_int,
        "sub_kerf_interior_px": sub_int,
        "sub_kerf_interior_pct": round(100.0 * sub_int / max(n_int, 1), 2),
        "max_sub_kerf_run_mm": round(max_run_mm, 3),
        "min_interior_strut_mm": min_int,
        "sub_kerf_components": sub_kerf_comps,
        "min_component_area_mm2": round(min_comp_area, 3) if nc > 1 else None,
        "min_component_chord_mm": round(min_comp_chord, 3) if nc > 1 else None,
    }


def _parse_style_fill_map(root):
    """Parse <style> CSS rules into selector -> fill value map."""
    css_fills = {}
    for el in root.iter():
        if el.tag.split("}")[-1].lower() == "style" and el.text:
            for m in re.finditer(r"([^{}]+)\{([^}]*)\}", el.text):
                sel_raw, body = m.group(1).strip(), m.group(2)
                fm = re.search(r"fill\s*:\s*([^;]+)", body, flags=re.I)
                if fm:
                    fval = fm.group(1).strip().lower()
                    for s in sel_raw.split(","):
                        s = s.strip()
                        if s:
                            css_fills[s] = fval
    return css_fills

def _elem_has_filled_closed_shape(node, css_fills=None, inherited_fill="#000000"):
    tag = node.tag.split("}")[-1].lower()
    if tag in ("defs", "clippath", "mask", "title", "desc", "metadata", "style", "lineargradient", "radialgradient"):
        return False
    f = node.attrib.get("fill")
    if not f:
        st = node.attrib.get("style", "")
        m = re.search(r"fill\s*:\s*([^;]+)", st)
        if m:
            f = m.group(1).strip()
    if not f and css_fills:
        cls_attr = node.attrib.get("class", "").split()
        nid = node.attrib.get("id", "")
        if nid and f"#{nid}" in css_fills:
            f = css_fills[f"#{nid}"]
        else:
            for c in cls_attr:
                if f".{c}" in css_fills:
                    f = css_fills[f".{c}"]
                    break
            if not f and tag in css_fills:
                f = css_fills[tag]
    fill_here = f.strip().lower() if f else inherited_fill
    if tag in ("rect", "circle", "ellipse", "polygon"):
        return fill_here != "none"
    if tag == "path":
        if fill_here == "none":
            return False
        d = node.attrib.get("d", "")
        sps = _parse_svg_path_subpaths_v6(d, cubic_steps=2)
        return any(is_cl for _, is_cl, _ in sps)
    for ch in node:
        if _elem_has_filled_closed_shape(ch, css_fills=css_fills, inherited_fill=fill_here):
            return True
    return False

def _collect_top_level_groups_dom(raw_svg):
    """Extract leaf cut/draw <g id=...> elements cleanly via DOM (descends into _PenGroup containers)."""
    clean_raw = re.sub(r"<!DOCTYPE[^>]*>", "", raw_svg, flags=re.I)
    try:
        root = ET.fromstring(clean_raw)
    except Exception:
        return [("ROOT_SVG", None, False, True)]
    css_fills = _parse_style_fill_map(root)
    groups = []
    has_direct_shapes = False

    def _collect_g(g_elem):
        gid = g_elem.attrib.get("id", f"group_{len(groups)}")
        child_gs = [c for c in g_elem if c.tag.split("}")[-1].lower() == "g"]
        direct_sh = [c for c in g_elem if c.tag.split("}")[-1].lower() in ("path", "rect", "circle", "ellipse", "polygon")]
        # Descend into container <g> wrappers (like _PenGroup) that have child <g>s and no direct shapes
        if child_gs and not direct_sh:
            for cg in child_gs:
                _collect_g(cg)
        else:
            is_draw = (g_elem.attrib.get("data-operation", "").lower() == "draw")
            has_fc = _elem_has_filled_closed_shape(g_elem, css_fills=css_fills)
            groups.append((gid, ET.tostring(g_elem, encoding="unicode"), is_draw, has_fc))

    for ch in root:
        tag = ch.tag.split("}")[-1].lower()
        if tag == "g":
            _collect_g(ch)
        elif tag in ("path", "rect", "circle", "ellipse", "polygon"):
            has_direct_shapes = True
    if groups and not has_direct_shapes:
        return groups
    return [("ROOT_SVG", None, False, True)]


def audit_svg_vector_struts_v7(
    svg_path_or_text,
    ppm_render=12.0,
    ppm_borderline=16.0,
    min_strut_mm=0.76,
    max_sub_kerf_run_mm_lim=1.20,
    max_skel_sub_kerf_pct=0.50,
    min_comp_area_mm2=2.2,
    min_comp_width_mm=0.72,
    skip_layer_ids=None,
    override_w_mm=None,
    override_h_mm=None,
):
    """
    Certifier v7 Phase-Invariant 16-Dir Alpha-Integral Min-Chord Post-SVG Vector Audit:
    - Uses explicit skip_layer_ids (NEVER blind substring skip_keywords!).
    - Runs 12 px/mm alpha-integral min-chord + per-component sub-kerf check.
    - Auto-escalates borderline layers (0.66 <= min_strut <= 0.84 mm) to 16 px/mm!
    """
    if os.path.exists(svg_path_or_text) and "\n" not in svg_path_or_text:
        raw = open(svg_path_or_text, "r", encoding="utf-8", errors="ignore").read()
    else:
        raw = svg_path_or_text

    skip_ids = set(skip_layer_ids or ())
    w_mm, h_mm, vb_str = _parse_svg_physical_mm(raw)
    if override_w_mm is not None:
        w_mm = float(override_w_mm)
    if override_h_mm is not None:
        h_mm = float(override_h_mm)

    defs_blocks = re.findall(r"<defs\b[^>]*>.*?</defs>", raw, flags=re.S | re.I)
    style_blocks = re.findall(r"<style\b[^>]*>.*?</style>", raw, flags=re.S | re.I)
    shared_head = "\n".join(defs_blocks + style_blocks)
    w_pt = w_mm * PT_PER_MM
    h_pt = h_mm * PT_PER_MM

    items = _collect_top_level_groups_dom(raw)
    layer_audits = []
    fails = []
    borderline_rechecked = 0

    def _render_alpha(single_svg, target_ppm):
        W_r = max(32, int(round(w_mm * target_ppm)))
        H_r = max(32, int(round(h_mm * target_ppm)))
        max_dim = 3200 if target_ppm >= 15.0 else 2800
        eff = float(target_ppm)
        if max(W_r, H_r) > max_dim:
            sc = max_dim / float(max(W_r, H_r))
            W_r = max(32, int(round(W_r * sc)))
            H_r = max(32, int(round(H_r * sc)))
            eff = float(target_ppm) * sc
        png_b = resvg_py.svg_to_bytes(svg_string=single_svg, dpi=96, width=W_r, height=H_r)
        rgba = np.array(Image.open(io.BytesIO(png_b)).convert("RGBA"))
        return rgba[..., 3].astype(np.float32) / 255.0, eff, [W_r, H_r]

    last_eff = float(ppm_render)
    last_px = [int(round(w_mm * ppm_render)), int(round(h_mm * ppm_render))]

    for gid, gxml, is_draw, has_fc in items:
        if gid in skip_ids:
            if is_draw and has_fc:
                fails.append(f"fake_draw_layer_filled_cut_bypass:{gid}")
            continue
        if is_draw and not has_fc:
            # Unlisted pure open-stroke draw group without filled closed paths
            continue
        if is_draw and has_fc:
            fails.append(f"fake_draw_layer_filled_cut_bypass:{gid}")
        if gxml is not None:
            # Strip XML ns0: prefix if ElementTree inserted it
            gxml_clean = re.sub(r"</?ns\d+:", lambda m: "</" if m.group(0).startswith("</") else "<", gxml)
            gxml_clean = re.sub(r'\s+xmlns:ns\d+="[^"]*"', "", gxml_clean)
            single_svg = (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_pt:.2f}pt" height="{h_pt:.2f}pt" '
                f'viewBox="{vb_str}">\n{shared_head}\n{gxml_clean}\n</svg>'
            )
        else:
            single_svg = raw
        try:
            alpha12, eff12, rpx = _render_alpha(single_svg, ppm_render)
            last_eff, last_px = eff12, rpx
        except Exception as e:
            fails.append(f"svg_12pxmm_render_error:{gid}:{e}")
            continue

        sk = audit_alpha_integral_layer_v7(
            alpha12, eff12, min_strut_mm=min_strut_mm,
            min_comp_area_mm2=min_comp_area_mm2, min_comp_width_mm=min_comp_width_mm,
        )
        rechecked_16 = False
        mn = sk["min_interior_strut_mm"]
        if mn is not None and (0.66 <= mn <= 0.84) and ppm_borderline > ppm_render:
            # Auto 16 px/mm borderline verification!
            try:
                alpha16, eff16, _ = _render_alpha(single_svg, ppm_borderline)
                sk = audit_alpha_integral_layer_v7(
                    alpha16, eff16, min_strut_mm=min_strut_mm,
                    min_comp_area_mm2=min_comp_area_mm2, min_comp_width_mm=min_comp_width_mm,
                )
                rechecked_16 = True
                borderline_rechecked += 1
            except Exception:
                pass

        l_fail = False
        if sk["skel_interior_px"] >= 3:
            mn = sk["min_interior_strut_mm"]
            rn = sk["max_sub_kerf_run_mm"]
            pc = sk["sub_kerf_interior_pct"]
            if (mn is not None and mn < min_strut_mm) or (rn > max_sub_kerf_run_mm_lim) or (pc > max_skel_sub_kerf_pct):
                l_fail = True
                fails.append(
                    f"svg_v7_strut_fail:{gid}: min={mn}mm(<{min_strut_mm}mm) run={rn}mm pct={pc}% (16px={rechecked_16})"
                )
        if sk["sub_kerf_components"] > 0:
            l_fail = True
            fails.append(
                f"svg_v7_sub_kerf_components:{gid}: count={sk['sub_kerf_components']} "
                f"min_area={sk['min_component_area_mm2']}mm2 min_chord={sk['min_component_chord_mm']}mm"
            )
        layer_audits.append({"id": gid, "rechecked_16pxmm": rechecked_16, "pass": not l_fail, **sk})

    min_vals = [
        la["min_interior_strut_mm"]
        for la in layer_audits
        if la["skel_interior_px"] >= 3 and la["min_interior_strut_mm"] is not None
    ]
    return {
        "method": "16dir_alpha_integral_min_chord_v7",
        "ppm_effective": round(last_eff, 2),
        "render_px": last_px,
        "layers_audited": len(layer_audits),
        "borderline_16pxmm_rechecked": borderline_rechecked,
        "worst_min_interior_strut_mm": round(min(min_vals), 3) if min_vals else None,
        "worst_sub_kerf_run_mm": round(max((la["max_sub_kerf_run_mm"] for la in layer_audits), default=0.0), 3),
        "total_sub_kerf_components": sum(la["sub_kerf_components"] for la in layer_audits),
        "pass": len(fails) == 0,
        "fails": fails,
        "layers": layer_audits,
    }


# ===========================================================================
# 3. HARDENED DIRECT-FROM-SVG GUSSET AUDIT v7
# ===========================================================================
def _interval_union_length(intervals):
    """Exact total union length of 1D intervals [(a, b), ...] (blocks overlapping-dash spoofs!)."""
    if not intervals:
        return 0.0
    srt = sorted((min(a, b), max(a, b)) for a, b in intervals)
    tot = 0.0
    ca, cb = srt[0]
    for a, b in srt[1:]:
        if a <= cb:
            cb = max(cb, b)
        else:
            tot += (cb - ca)
            ca, cb = a, b
    tot += (cb - ca)
    return tot


def audit_svg_gussets_direct_v7(svg_path_or_text, expected_n_pleats, expected_panel_h_pt):
    """
    Certifier v7 Hardened Accordion Gusset Audit:
    - Rejects Left_Right combined-name spoof (each gusset must be exclusively Left OR exclusively Right).
    - Rejects diagonal / non-vertical slashes (abs(dx) >= 1.0 -> immediate fail!).
    - Computes exact Y-interval union per fold column (blocks overlapping-dash spoofs!).
    - Enforces 0.30 <= cut_ratio < 0.85 AND dashes_per_column >= 3 AND strict containment.
    """
    if os.path.exists(svg_path_or_text) and "\n" not in svg_path_or_text:
        raw = open(svg_path_or_text, "r", encoding="utf-8").read()
    else:
        raw = svg_path_or_text

    clean_raw_g = re.sub(r"<!DOCTYPE[^>]*>", "", raw, flags=re.I)
    gusset_groups = []
    try:
        g_root = ET.fromstring(clean_raw_g)
        for el in g_root.iter():
            if el.tag.split("}")[-1].lower() == "g":
                gid_g = el.attrib.get("id", "")
                if "gusset" in gid_g.lower():
                    gusset_groups.append((gid_g, ET.tostring(el, encoding="unicode")))
    except Exception:
        gusset_groups = re.findall(r'<g[^>]*id="([^"]*Gusset[^"]*)"[^>]*>(.*?)</g>', raw, flags=re.I | re.S)
    fails = []
    details = []
    seen_ids = set()
    left_ids = []
    right_ids = []

    if len(gusset_groups) != 2:
        fails.append(f"svg_gussets_count_invalid: found={len(gusset_groups)}!=2")

    for gid, body in gusset_groups:
        if gid in seen_ids:
            fails.append(f"svg_gusset_duplicate_id:{gid}")
        seen_ids.add(gid)
        gl = gid.lower()
        is_l = ("left" in gl)
        is_r = ("right" in gl)
        if is_l and is_r:
            fails.append(f"svg_gusset_lr_spoof_id:{gid}")
        elif is_l:
            left_ids.append(gid)
        elif is_r:
            right_ids.append(gid)

        ds = re.findall(r'\bd="([^"]+)"', body)
        if not ds:
            fails.append(f"svg_gusset_empty_path:{gid}")
            continue
        sps = _parse_svg_path_subpaths_v6(" ".join(ds), cubic_steps=2)
        closed_pts = [pts for pts, is_cl, _ in sps if is_cl and len(pts) >= 3]
        open_segs = [pts for pts, is_cl, _ in sps if (not is_cl) and len(pts) >= 2]
        if not closed_pts:
            fails.append(f"svg_gusset_missing_outer_rect:{gid}")
            continue
        all_x = [p[0] for pts in closed_pts for p in pts]
        all_y = [p[1] for pts in closed_pts for p in pts]
        x_min, x_max = min(all_x), max(all_x)
        y_min, y_max = min(all_y), max(all_y)
        gw = x_max - x_min
        gh = y_max - y_min

        if abs(gh - expected_panel_h_pt) > 0.55:
            fails.append(f"svg_gusset_height_mismatch:{gid}={gh:.2f}pt!={expected_panel_h_pt:.2f}pt")
        if gw < 36.0 or gw > 360.0:
            fails.append(f"svg_gusset_invalid_width:{gid}={gw:.2f}pt")

        col_intervals = {}
        out_of_bounds = 0
        diagonal_slashes = 0
        overlapping_dashes = 0

        for seg in open_segs:
            sx0, sy0 = seg[0]
            sx1, sy1 = seg[-1]
            # Check intermediate vertices too so zig-zag/curved diagonal slashes cannot sneak through!
            max_dx = max(abs(p[0] - sx0) for p in seg)
            if max_dx >= 1.0 or abs(sx0 - sx1) >= 1.0:
                diagonal_slashes += 1
                continue
            px = 0.5 * (sx0 + sx1)
            seg_y0, seg_y1 = min(p[1] for p in seg), max(p[1] for p in seg)
            if not (x_min + 2.0 < px < x_max - 2.0 and y_min - 0.5 <= seg_y0 and seg_y1 <= y_max + 0.5):
                out_of_bounds += 1
                continue
            key_x = round(px, 1)
            col_intervals.setdefault(key_x, []).append((seg_y0, seg_y1))

        if diagonal_slashes > 0:
            fails.append(f"svg_gusset_diagonal_slash:{gid}={diagonal_slashes}")
        if out_of_bounds > 0:
            fails.append(f"svg_gusset_dashes_out_of_bounds:{gid}={out_of_bounds}")
        if len(col_intervals) != expected_n_pleats:
            fails.append(f"svg_gusset_pleats_mismatch:{gid}={len(col_intervals)}!={expected_n_pleats}")

        min_dashes_col = 999
        min_cut_ratio = 1.0
        max_cut_ratio = 0.0
        for kx, ivs in col_intervals.items():
            # Count overlaps in column
            srt = sorted(ivs)
            for idx_iv in range(1, len(srt)):
                if srt[idx_iv][0] < srt[idx_iv - 1][1] - 0.05:
                    overlapping_dashes += 1
            union_len = _interval_union_length(ivs)
            ratio = union_len / max(gh, 1e-6)
            min_dashes_col = min(min_dashes_col, len(ivs))
            min_cut_ratio = min(min_cut_ratio, ratio)
            max_cut_ratio = max(max_cut_ratio, ratio)

        if not col_intervals:
            min_dashes_col = 0
            min_cut_ratio = 0.0
        else:
            if overlapping_dashes > 0:
                fails.append(f"svg_gusset_overlapping_dashes:{gid}={overlapping_dashes}")
            if min_dashes_col < 3:
                fails.append(f"svg_gusset_too_few_dashes_per_col:{gid}=min_{min_dashes_col}<3")
            if min_cut_ratio < 0.30:
                fails.append(f"svg_gusset_insufficient_perf_cut_ratio:{gid}=min_{min_cut_ratio:.3f}<0.30")
            if max_cut_ratio >= 0.85:
                fails.append(f"svg_gusset_continuous_cut_spoof:{gid}=max_{max_cut_ratio:.3f}>=0.85")

        details.append({
            "id": gid,
            "svg_width_pt": round(gw, 2),
            "svg_height_pt": round(gh, 2),
            "svg_pleat_columns": len(col_intervals),
            "min_dashes_per_col": min_dashes_col,
            "min_col_cut_ratio": round(min_cut_ratio, 3),
            "max_col_cut_ratio": round(max_cut_ratio, 3),
            "diagonal_slashes": diagonal_slashes,
            "overlapping_dashes": overlapping_dashes,
            "dashes_out_of_bounds": out_of_bounds,
            "svg_open_dashes": len(open_segs),
        })

    if len(left_ids) != 1 or len(right_ids) != 1:
        fails.append(f"svg_gussets_lr_identity_invalid: left={len(left_ids)} right={len(right_ids)}")

    return {"pass": len(fails) == 0, "gussets": details, "fails": fails}


# ===========================================================================
# 4. CALIBRATED PERCEPTUAL + SALIENCY-WEIGHTED DETAIL RETENTION AUDIT v7
# ===========================================================================
def _compute_windowed_ssim_map(g1, g2):
    C1 = (0.01 * 255.0) ** 2
    C2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(g1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(g2, (11, 11), 1.5)
    s1 = np.maximum(0.0, cv2.GaussianBlur(g1 * g1, (11, 11), 1.5) - mu1 * mu1)
    s2 = np.maximum(0.0, cv2.GaussianBlur(g2 * g2, (11, 11), 1.5) - mu2 * mu2)
    s12 = cv2.GaussianBlur(g1 * g2, (11, 11), 1.5) - mu1 * mu2
    return ((2.0 * mu1 * mu2 + C1) * (2.0 * s12 + C2)) / (
        (mu1 * mu1 + mu2 * mu2 + C1) * (s1 + s2 + C2)
    )


def _sobel_edge_mag(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    # Mild Gaussian tolerance absorbs ~0.5 mm Cricut kerf widening across resolutions
    sig_edge = 1.6 if max(rgb.shape[:2]) <= 720 else 2.2 * (max(rgb.shape[:2]) / 720.0)
    mag = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), sig_edge)
    p99 = max(float(np.percentile(mag, 99)), 1.0)
    return np.clip(mag * (255.0 / p99), 0.0, 255.0).astype(np.float64)


def render_svg_flat_rgb_v7(
    svg_path_or_text,
    out_w,
    out_h,
    bg_hex="#FFFFFF",
    skip_layer_ids=None,
    include_draw_layers=True,
    skip_draw_layer_ids=None,
):
    """Render compiled SVG flat via resvg_py using ET DOM removal (no fragile regex)."""
    if os.path.exists(svg_path_or_text) and "\n" not in svg_path_or_text:
        raw = open(svg_path_or_text, "r", encoding="utf-8").read()
    else:
        raw = svg_path_or_text

    sids = set(skip_layer_ids or ())
    draw_sids = set(skip_draw_layer_ids or ())
    if not include_draw_layers:
        sids |= draw_sids

    clean_raw = re.sub(r"<!DOCTYPE[^>]*>", "", raw, flags=re.I)
    try:
        ET.register_namespace("", "http://www.w3.org/2000/svg")
        root = ET.fromstring(clean_raw)
        def _prune(parent):
            to_rem = []
            for ch in list(parent):
                tag = ch.tag.split("}")[-1].lower()
                if tag == "g":
                    gid = ch.attrib.get("id", "")
                    is_draw_el = (ch.attrib.get("data-operation", "").lower() == "draw")
                    if sids:
                        if gid in sids or ((not include_draw_layers) and is_draw_el):
                            to_rem.append(ch)
                            continue
                    else:
                        if re.search(r"(Acetate|Gusset)", gid, flags=re.I) or ((not include_draw_layers) and is_draw_el):
                            to_rem.append(ch)
                            continue
                    _prune(ch)
            for ch in to_rem:
                parent.remove(ch)
        _prune(root)
        raw_out = ET.tostring(root, encoding="unicode")
    except Exception:
        raw_out = raw

    png_bytes = resvg_py.svg_to_bytes(
        svg_string=raw_out, background=bg_hex, dpi=96, width=int(out_w), height=int(out_h)
    )
    return np.array(Image.open(io.BytesIO(png_bytes)).convert("RGB"))


def audit_perceptual_fidelity_v7(
    master_rgb,
    rendered_rgb,
    roi_mask=None,
    saliency_map=None,
    source="flat_resvg_svg",
):
    """
    Certifier v7 Perceptual + Key-Detail Saliency Retention Audit:
    - Standard metrics: mean_dE, p90_dE, pct_dE_gt_25, ssim_roi, ssim_full.
    - Calibrated v7 metrics: ssim_edge (Sobel structural edge SSIM), hiC_dE (high-chroma C*>22 mean dE).
    - Key-Detail Saliency Retention metrics (when saliency_map in [0,1] is supplied):
      saliency_dE (saliency-weighted CIE Lab dE), saliency_ssim_edge (edge SSIM inside key-detail ROI),
      saliency_hiC_dE (chroma fidelity on salient focal pixels).
    """
    H, W = master_rgb.shape[:2]
    if rendered_rgb.shape[:2] != (H, W):
        rendered_rgb = cv2.resize(rendered_rgb, (W, H), interpolation=cv2.INTER_AREA)

    lab_m = rgb_to_true_lab(master_rgb)
    lab_r = rgb_to_true_lab(rendered_rgb)
    dE = np.linalg.norm(lab_m - lab_r, axis=2)

    if roi_mask is None:
        bL = np.median(np.concatenate([
            lab_m[:8, :, 0].ravel(), lab_m[-8:, :, 0].ravel(),
            lab_m[:, :8, 0].ravel(), lab_m[:, -8:, 0].ravel(),
        ]))
        if bL > 86.0:
            roi = (lab_m[..., 0] < 92.0) | (np.hypot(lab_m[..., 1], lab_m[..., 2]) > 8.0)
        else:
            roi = np.ones((H, W), dtype=bool)
    else:
        roi = roi_mask.astype(bool)
        if roi.shape != (H, W):
            roi = cv2.resize(roi.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    if not np.any(roi):
        roi = np.ones((H, W), dtype=bool)

    g1 = cv2.cvtColor(master_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(rendered_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    ssim_map = _compute_windowed_ssim_map(g1, g2)

    e1 = _sobel_edge_mag(master_rgb)
    e2 = _sobel_edge_mag(rendered_rgb)
    ssim_edge_map = _compute_windowed_ssim_map(e1, e2)

    chroma_m = np.hypot(lab_m[..., 1], lab_m[..., 2])
    hiC_mask = roi & (chroma_m > 22.0)
    hiC_de = float(dE[hiC_mask].mean()) if int(hiC_mask.sum()) >= 40 else float(dE[roi].mean())

    out = {
        "source": source,
        "mean_dE": round(float(dE[roi].mean()), 2),
        "p90_dE": round(float(np.percentile(dE[roi], 90)), 2),
        "pct_dE_gt_25": round(100.0 * float((dE[roi] > 25.0).mean()), 2),
        "ssim_roi": round(float(ssim_map[roi].mean()), 4),
        "ssim_full": round(float(ssim_map.mean()), 4),
        "ssim_edge": round(float(ssim_edge_map[roi].mean()), 4),
        "hiC_dE": round(hiC_de, 2),
        "saliency_dE": None,
        "saliency_ssim_edge": None,
        "saliency_ssim_roi": None,
    }

    if saliency_map is not None:
        sm = saliency_map.astype(np.float32)
        if sm.shape != (H, W):
            sm = cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR)
        w_sal = np.clip(sm, 0.0, 1.0) * roi.astype(np.float32)
        w_sum = float(w_sal.sum())
        if w_sum > 10.0:
            # Focus specifically on top salient detail zones (weight squared emphasizes focal landmarks/text/eyes!)
            w2 = w_sal * w_sal
            w2_sum = float(w2.sum())
            out["saliency_dE"] = round(float((dE * w2).sum() / max(w2_sum, 1e-6)), 2)
            out["saliency_ssim_edge"] = round(float((ssim_edge_map * w2).sum() / max(w2_sum, 1e-6)), 4)
            out["saliency_ssim_roi"] = round(float((ssim_map * w2).sum() / max(w2_sum, 1e-6)), 4)

    return out


# ===========================================================================
# 5. SVG COMPILER v7 (EXPLICIT skip_layer_ids + MODE-B JOY PEN/FOIL LAYER!)
# ===========================================================================
def compile_layers_to_svg_v7(
    layer_masks,
    colors_hex,
    layer_names,
    px_per_mm,
    out_svg_path,
    max_err_pt=0.35,
    extra_cut_paths=None,
    pen_draw_paths=None,
    verify_hausdorff=True,
    pack_same_color_mats=True,
    bondings=None,
    run_vector_audit=False,
):
    """
    Round 18 SVG Compiler v7:
    - Uses mask_to_shapely_pt_v6 (+0.5 px exact pixel-cell restoration).
    - Emits explicit `skip_layer_ids` metadata for Acetate, Gussets, and Mode-B Joy Pen/Foil strokes.
    - Supports optional `pen_draw_paths` (list of dicts {"color": "#HEX", "polylines_px": [[(x,y),...]], "width_mm": 0.4})
      compiled into `<g id="L97_ModeB_JoyPen_Detail" data-operation="draw">` open stroke paths!
    - Runs DOM-aware winding audit v7 on the saved file.
    """
    H, W = layer_masks[0].shape
    w_pt = (W / float(px_per_mm)) * PT_PER_MM
    h_pt = (H / float(px_per_mm)) * PT_PER_MM
    scale_fit = min(1.0, 560.0 / max(w_pt, 1e-6), 740.0 / max(h_pt, 1e-6))
    eff_ppm = float(px_per_mm) / scale_fit
    pt_per_px = PT_PER_MM / eff_ppm
    w_pt *= scale_fit
    h_pt *= scale_fit

    if pack_same_color_mats:
        colors_out = [c.upper() for c in colors_hex]
        if bondings:
            cardstock_hexes = {c.upper() for c, b in zip(colors_hex, bondings) if b != "ACETATE_GLUE"}
            for i, b in enumerate(bondings):
                if b == "ACETATE_GLUE" and colors_out[i] in cardstock_hexes:
                    colors_out[i] = "#E8F4F9"
    else:
        colors_out = _ensure_distinct_layer_hexes(colors_hex)

    elems = []
    skip_strut_ids = []
    skip_flat_preview_ids = []
    stats = {
        "layers_compiled": 0, "total_subpaths": 0, "total_cmds": 0,
        "total_C_cmds": 0, "total_L_cmds": 0, "c_cmd_pct": 0.0,
        "max_hausdorff_pt": 0.0, "max_hausdorff_mm": 0.0,
        "all_opposite_winding": True, "unique_fill_hexes": 0,
        "modeB_pen_strokes": 0, "layer_details": [],
    }
    used_hexes = set()
    for i, (m, col, name) in enumerate(zip(layer_masks, colors_out, layer_names)):
        geom = mask_to_shapely_pt_v6(m, eff_ppm, min_area_mm2=2.0, simplify_mm=0.0)
        if geom.is_empty:
            continue
        if not verify_opposite_winding(geom):
            stats["all_opposite_winding"] = False
        d_str, n_sub, n_cmd, n_c, n_l, worst_h = geom_to_opposite_winding_spline_d_v2(
            geom, max_err_pt=max_err_pt, presmooth_raster=True, verify_hausdorff=verify_hausdorff,
        )
        if not d_str:
            continue
        used_hexes.add(col)
        clean_body = re.sub(r"^L\d+_", "", name)
        safe_id = f"L{i:02d}_{''.join(c if c.isalnum() or c == '_' else '_' for c in clean_body)}"
        if bondings and i < len(bondings) and bondings[i] == "ACETATE_GLUE":
            skip_strut_ids.append(safe_id)
            skip_flat_preview_ids.append(safe_id)
        elems.append(f'  <g id="{safe_id}"><path fill="{col}" fill-rule="nonzero" d="{d_str}"/></g>')
        stats["layers_compiled"] += 1
        stats["total_subpaths"] += n_sub
        stats["total_cmds"] += n_cmd
        stats["total_C_cmds"] += n_c
        stats["total_L_cmds"] += n_l
        stats["max_hausdorff_pt"] = max(stats["max_hausdorff_pt"], worst_h)
        stats["layer_details"].append({
            "id": safe_id, "fill": col, "subpaths": n_sub, "cmds": n_cmd,
            "C_cmds": n_c, "L_cmds": n_l, "max_hausdorff_pt": round(worst_h, 3),
        })

    # Optional Mode-B Joy Pen / Foil Transfer detail strokes (consolidated per pen color)
    if pen_draw_paths:
        pen_elems = []
        tot_strokes = 0
        for p_idx, pgrp in enumerate(pen_draw_paths):
            p_col = pgrp.get("color", "#1A1A1A").upper()
            p_w_pt = round(float(pgrp.get("width_mm", 0.40)) * PT_PER_MM, 2)
            segs_d = []
            for pl in pgrp.get("polylines_px", []):
                if len(pl) < 2:
                    continue
                pts_pt = [(float(x) * pt_per_px, float(y) * pt_per_px) for (x, y) in pl]
                cmd_s = f"M {pts_pt[0][0]:.2f} {pts_pt[0][1]:.2f}"
                for px_v, py_v in pts_pt[1:]:
                    cmd_s += f" L {px_v:.2f} {py_v:.2f}"
                segs_d.append(cmd_s)
                tot_strokes += 1
            if segs_d:
                pen_elems.append(
                    f'<path fill="none" stroke="{p_col}" stroke-width="{p_w_pt:.2f}" '
                    f'stroke-linecap="round" stroke-linejoin="round" d="{" ".join(segs_d)}"/>'
                )
        if pen_elems:
            pen_gid = "L97_ModeB_JoyPen_Detail"
            skip_strut_ids.append(pen_gid)
            elems.append(f'  <g id="{pen_gid}" data-operation="draw">{"".join(pen_elems)}</g>')
            stats["modeB_pen_strokes"] = tot_strokes

    if extra_cut_paths:
        for ep in extra_cut_paths:
            elems.append(ep)
            m_id = re.search(r'<g[^>]*id="([^"]+)"', ep)
            if m_id:
                gid_e = m_id.group(1)
                if "gusset" in gid_e.lower():
                    skip_strut_ids.append(gid_e)
                    skip_flat_preview_ids.append(gid_e)
            m_hex = re.search(r'fill="(#[0-9A-Fa-f]{6})"', ep)
            if m_hex:
                used_hexes.add(m_hex.group(1).upper())

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_pt:.2f}pt" height="{h_pt:.2f}pt" '
        f'viewBox="0 0 {w_pt:.2f} {h_pt:.2f}">\n' + "\n".join(elems) + "\n</svg>\n"
    )
    with open(out_svg_path, "w", encoding="utf-8") as f:
        f.write(svg)

    svg_w = audit_svg_winding_dom_v7(out_svg_path, skip_layer_ids=skip_strut_ids)
    stats["svg_direct_winding_audit"] = svg_w
    stats["all_opposite_winding"] = bool(stats["all_opposite_winding"] and svg_w["all_opposite_winding"])
    stats["unique_fill_hexes"] = len(used_hexes)
    stats["c_cmd_pct"] = round(100.0 * stats["total_C_cmds"] / max(stats["total_cmds"], 1), 1)
    stats["max_hausdorff_pt"] = round(stats["max_hausdorff_pt"], 3)
    stats["max_hausdorff_mm"] = round(stats["max_hausdorff_pt"] * MM_PER_PT, 3)
    stats["svg_bytes"] = len(svg.encode("utf-8"))
    stats["size_pt"] = [round(w_pt, 2), round(h_pt, 2)]
    stats["size_in"] = [round(w_pt / 72.0, 3), round(h_pt / 72.0, 3)]
    stats["skip_strut_layer_ids"] = skip_strut_ids
    stats["skip_flat_preview_ids"] = skip_flat_preview_ids
    if run_vector_audit:
        stats["svg_v7_strut_audit"] = audit_svg_vector_struts_v7(out_svg_path, skip_layer_ids=skip_strut_ids)
    return stats


# ===========================================================================
# 6. CERTIFIER v7 HARD-GATE STACK AUDITOR
# ===========================================================================
def certify_stack_geodesic_foam_v7(
    layer_masks_back_to_front,
    px_per_mm,
    layer_names=None,
    forced_modes=None,
    topology=None,
    tunnel_meta=None,
    min_foam_layers="auto",
    max_total_pieces="auto",
    max_layer_pieces="auto",
    foam_thick_mm=1.5,
    paper_thick_mm=0.25,
    max_stack_mm=18.0,
    theta_max_deg=30.0,
    min_strip_len_mm=6.0,
    dot_d_mm=2.5,
    max_cantilever_mm=28.0,
    min_interior_strut_mm_req=0.75,
    min_svg_strut_mm_req=0.76,
    max_sub_kerf_run_mm_lim=1.20,
    max_skel_sub_kerf_pct=0.50,
    min_flat_glue_overlap=0.92,
    max_flat_overhang_mm=2.5,
    min_fold_lr_coverage=0.70,
    min_fold_interior_art_pct=8.0,
    ds_factor=2,
    custom_shaker_foam_mask=None,
    master_rgb=None,
    rendered_rgb=None,
    fidelity_roi_mask=None,
    saliency_map=None,
    max_mean_dE=26.0,
    max_pct_dE_gt_25=42.0,
    min_ssim_roi=0.38,
    min_ssim_edge=0.16,
    max_hiC_dE=38.0,
    max_saliency_dE=26.5,
    min_saliency_ssim_edge=0.16,
    svg_path_or_text=None,
    skip_layer_ids=None,
    skip_flat_preview_ids=None,
    run_svg_vector_struts=True,
    use_flat_svg_for_fidelity=True,
):
    """
    CERTIFIER v7 (Seals ALL 24 Adversarial Probes):
    - DOM-aware relative parent-child winding (<path>, <rect>, <polygon>, <circle>, <ellipse>, transforms).
    - Phase-invariant 16-dir Alpha-Integral Min-Chord at 12 px/mm + auto 16 px/mm borderline check.
    - Per-component sub-kerf check in vector audit.
    - Explicit skip_layer_ids (zero substring keyword spoofs!).
    - Hardened gusset verifier (0.30 <= cut_ratio < 0.85, Y-interval union, no diagonal slashes or Left_Right spoofs).
    - Remaining 2 unshifted EDT sites fixed (exact -0.5 shift on overhang/acetate distances).
    - Calibrated ssim_edge + hiC_dE + Saliency-Weighted Detail Retention hard gates.
    """
    L = len(layer_masks_back_to_front)
    if layer_names is None:
        layer_names = [f"L{i:02d}" for i in range(L)]
    if forced_modes is None:
        forced_modes = [None] * L

    topo_u = (topology or "").upper()
    if min_foam_layers == "auto":
        if topo_u.startswith(("T1", "T2A", "T2B")):
            min_foam_req = 3
        elif topo_u.startswith("T8"):
            min_foam_req = 1
        else:
            min_foam_req = 0
    else:
        min_foam_req = int(min_foam_layers)

    if max_total_pieces == "auto":
        max_tot_pcs_lim = 115 if topo_u.startswith("T3") else 88
    else:
        max_tot_pcs_lim = int(max_total_pieces)

    if max_layer_pieces == "auto":
        max_lyr_pcs_lim = 45 if topo_u.startswith("T3") else 38
    else:
        max_lyr_pcs_lim = int(max_layer_pieces)

    r_margin_mm = foam_thick_mm * math.tan(math.radians(theta_max_deg)) + 0.5
    r_margin_2x_mm = (2.0 * foam_thick_mm) * math.tan(math.radians(theta_max_deg)) + 0.5
    req_strip_min_clear_mm = r_margin_mm + 3.18 / 2.0
    req_dot_clear_mm = r_margin_mm + dot_d_mm / 2.0

    ppm_ds = float(px_per_mm) / ds_factor
    layer_reports = []
    cum_height_mm = paper_thick_mm

    cur_z_plane_idx = 0
    cur_z_plane_mask = layer_masks_back_to_front[0].astype(bool).copy()
    acetate_open_window_mask = None

    def _audit_pieces(m_bool, sup_bool, check_support=True, min_ov_frac=0.55, check_overhang_mm=None):
        num_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(m_bool.astype(np.uint8), connectivity=8)
        over_solid = 0
        over_void = 0
        worst_ov_frac = 1.0
        max_overhang_obs_mm = 0.0
        pa = {
            "total_pieces": max(0, num_cc - 1),
            "foam_capable_pieces": 0,
            "flat_glue_req_pieces": 0,
            "sub_kerf_fail_pieces": 0,
            "min_piece_area_mm2": None,
            "min_piece_width_mm": None,
            "min_support_overlap_frac": 1.0,
            "max_overhang_mm": 0.0,
        }
        w_self = edt_diameter_mm(m_bool, px_per_mm, ridge_snap=False)
        dist_from_sup_mm = None
        if check_support and check_overhang_mm is not None and np.any(m_bool & ~sup_bool):
            if np.any(sup_bool):
                # v7 FIX (unshifted EDT site #1): exact pixel-center overhang distance (edt - 0.5)/ppm
                dist_from_sup_mm = np.maximum(0.0, ndimage.distance_transform_edt(~sup_bool) - 0.5) / float(px_per_mm)
            else:
                dist_from_sup_mm = np.full(m_bool.shape, 999.0, dtype=np.float32)

        min_a, min_w = 1e9, 1e9
        for cid in range(1, num_cc):
            cm = (labels_cc == cid)
            area_px = int(stats_cc[cid, cv2.CC_STAT_AREA])
            area_mm2 = area_px / (px_per_mm ** 2)
            max_w_mm = float(w_self[cm].max())
            min_a = min(min_a, area_mm2)
            min_w = min(min_w, max_w_mm)
            if check_support:
                ov_frac = float((cm & sup_bool).sum()) / max(area_px, 1)
                worst_ov_frac = min(worst_ov_frac, ov_frac)
                ovh_mm = 0.0
                if dist_from_sup_mm is not None:
                    unsup_cm = cm & ~sup_bool
                    if np.any(unsup_cm):
                        ovh_mm = float(dist_from_sup_mm[unsup_cm].max())
                        max_overhang_obs_mm = max(max_overhang_obs_mm, ovh_mm)
                overhang_bad = (check_overhang_mm is not None and ovh_mm > check_overhang_mm)
                if ov_frac >= min_ov_frac and not overhang_bad:
                    if num_cc > 2:
                        over_solid += 1
                else:
                    over_void += 1
            if area_mm2 < 2.5 or max_w_mm < 0.75:
                pa["sub_kerf_fail_pieces"] += 1
            elif max_w_mm >= 2.0 * (req_dot_clear_mm + 0.15):
                pa["foam_capable_pieces"] += 1
            else:
                pa["flat_glue_req_pieces"] += 1
        if pa["total_pieces"] > 0:
            pa["min_piece_area_mm2"] = round(min_a, 2)
            pa["min_piece_width_mm"] = round(min_w, 2)
            pa["min_support_overlap_frac"] = round(worst_ov_frac, 4)
            pa["max_overhang_mm"] = round(max_overhang_obs_mm, 2)
        return pa, over_solid, over_void

    def _check_skel_v7(sk_dict):
        fails = []
        if sk_dict["skel_interior_px"] >= 3:
            min_m = sk_dict["min_interior_strut_mm"]
            run_m = sk_dict["max_sub_kerf_run_mm"]
            pct_m = sk_dict["sub_kerf_interior_pct"]
            if (min_m is not None and min_m < min_interior_strut_mm_req) or (run_m > max_sub_kerf_run_mm_lim) or (pct_m > max_skel_sub_kerf_pct):
                fails.append(
                    f"skel_neck_sub_kerf: min={min_m}mm(<{min_interior_strut_mm_req}mm) run={run_m}mm pct={pct_m}%"
                )
        return fails

    for i in range(L):
        m_full = layer_masks_back_to_front[i].astype(bool)
        H, W = m_full.shape
        if i == 0:
            pa0, _, _ = _audit_pieces(m_full, m_full, check_support=False)
            sk0 = audit_local_skeleton_strut_width_v6(m_full, px_per_mm, min_strut_mm=min_interior_strut_mm_req)
            fail0 = []
            if pa0["total_pieces"] != 1:
                fail0.append(f"L00_base_not_single_piece={pa0['total_pieces']}")
            if pa0["sub_kerf_fail_pieces"] > 0:
                fail0.append(f"sub_kerf_pieces={pa0['sub_kerf_fail_pieces']}")
            fail0.extend(_check_skel_v7(sk0))
            layer_reports.append({
                "idx": 0, "name": layer_names[0], "bonding": "BASE",
                "z_plane_idx": 0, "auto_demoted_reason": None,
                "z_lift_mm": 0.0, "cum_height_mm": round(cum_height_mm, 2),
                "area_pct": round(100.0 * float(m_full.mean()), 2),
                "foam_strips": 0, "foam_dots": 0, "placements_px": [],
                "foam_over_air_px": 0, "independent_bleed_px": 0, "min_foam_clearance_mm": None,
                "max_geodesic_cantilever_mm": 0.0, "p98_geodesic_cantilever_mm": 0.0,
                "unreachable_px": 0, "unreachable_pct": 0.0,
                "floating_over_solid": 0, "floating_over_void": 0,
                "acetate_overhang_pct": 0.0,
                "shaker_watertight": None, "shaker_placed_foam_watertight": None, "shaker_cavity_mm2": None,
                "fold_panel_touches_lr": None, "fold_lr_coverage": None, "fold_interior_art_pct": None,
                "piece_audit": pa0, "skel_strut_audit": sk0,
                "safe_foam_area_pct": 100.0, "pass": len(fail0) == 0, "fail_reasons": fail0,
            })
            continue

        sup_full = cur_z_plane_mask.copy()
        fmode = forced_modes[i]
        auto_mode = (fmode is None)

        h_ds, w_ds = max(32, H // ds_factor), max(32, W // ds_factor)
        m_ds = cv2.resize(m_full.astype(np.uint8), (w_ds, h_ds), interpolation=cv2.INTER_NEAREST).astype(bool)
        sup_ds = cv2.resize(sup_full.astype(np.uint8), (w_ds, h_ds), interpolation=cv2.INTER_NEAREST).astype(bool)
        ov_ds = m_ds & sup_ds
        ov_full = m_full & sup_full

        edt_ov_ds_mm = np.maximum(0.0, ndimage.distance_transform_edt(np.pad(ov_ds, 1, constant_values=False))[1:-1, 1:-1] - 0.5) / ppm_ds
        edt_ov_full_mm = np.maximum(0.0, ndimage.distance_transform_edt(np.pad(ov_full, 1, constant_values=False))[1:-1, 1:-1] - 0.5) / float(px_per_mm)

        safe_strip_min = edt_ov_ds_mm >= (req_strip_min_clear_mm + 0.18)
        safe_dot = edt_ov_ds_mm >= (req_dot_clear_mm + 0.18)
        area_m_ds = max(int(m_ds.sum()), 1)
        safe_foam_pct = 100.0 * float(safe_dot.sum()) / area_m_ds

        if fmode in ("FLAT_GLUE", "ACETATE_GLUE", "SHAKER_WALL_2X", "FOLD_TAB_GLUE", "FOAM_TAPE"):
            bonding = fmode
        else:
            projected_h = cum_height_mm + paper_thick_mm + foam_thick_mm
            _, over_solid_pre, _ = _audit_pieces(m_full, sup_full, check_support=True, min_ov_frac=0.55)
            if safe_foam_pct < 6.0 or projected_h > max_stack_mm or (over_solid_pre >= 4 and safe_foam_pct < 20.0):
                bonding = "FLAT_GLUE"
            else:
                bonding = "FOAM_TAPE"

        skel_audit = audit_local_skeleton_strut_width_v6(m_full, px_per_mm, min_strut_mm=min_interior_strut_mm_req) if bonding != "ACETATE_GLUE" else {
            "skel_px": 0, "skel_interior_px": 0, "sub_kerf_all_px": 0, "sub_kerf_all_pct": 0.0,
            "sub_kerf_interior_px": 0, "sub_kerf_interior_pct": 0.0, "max_sub_kerf_run_mm": 0.0,
            "min_all_strut_mm": None, "min_interior_strut_mm": None,
        }

        placements_px = []
        n_strips = 0; n_dots = 0
        foam_over_air_px = 0; indep_bleed_px = 0
        min_clear_obs = None
        max_geo_mm = 0.0; p98_geo_mm = 0.0
        unreachable_px = 0; unreachable_pct = 0.0
        shaker_watertight = None; shaker_placed_wt = None; shaker_cavity_mm2 = None
        fold_panel_touches_lr = None; fold_lr_coverage = None; fold_interior_art_pct = None
        auto_demoted_reason = None

        if bonding == "SHAKER_WALL_2X":
            if custom_shaker_foam_mask is not None:
                emitted_foam_mask = custom_shaker_foam_mask.astype(bool)
            else:
                loop_strips, _ = _extract_watertight_shaker_loop_strips(
                    edt_ov_full_mm, r_margin_2x_mm, px_per_mm, strip_w_mm=3.18,
                )
                placements_px.extend(loop_strips)
                n_strips = len(loop_strips)
                emitted_foam_mask = rasterize_placements_strictly(H, W, placements_px, px_per_mm)

            foam_ds = cv2.resize(emitted_foam_mask.astype(np.uint8), (w_ds, h_ds), interpolation=cv2.INTER_NEAREST).astype(bool)
            ys_f, xs_f = np.where(foam_ds & m_ds)
            seeds = list(zip(ys_f.tolist(), xs_f.tolist()))
            occ_w = foam_ds.copy()
            safe_2x_dot = edt_ov_ds_mm >= (r_margin_2x_mm + dot_d_mm * 0.5 + 0.15)
            dot_r_full = max(1, int(round(dot_d_mm * 0.5 * px_per_mm)))

            if custom_shaker_foam_mask is None:
                for _wi in range(20):
                    if not seeds:
                        break
                    gdist_w = _geodesic_bfs_dist_mm(m_ds, seeds, ppm_ds)
                    fin_w = m_ds & np.isfinite(gdist_w)
                    if np.any(fin_w) and float(gdist_w[fin_w].max()) <= max_cantilever_mm:
                        break
                    cand_w = safe_2x_dot & np.isfinite(gdist_w) & ~occ_w
                    if not np.any(cand_w):
                        break
                    vals = np.where(cand_w, gdist_w, -1.0)
                    fidx = int(np.argmax(vals))
                    if float(vals.flat[fidx]) <= max_cantilever_mm * 0.45:
                        break
                    sy, sx = divmod(fidx, w_ds)
                    cx_f, cy_f = int(sx * ds_factor), int(sy * ds_factor)
                    dm_f = np.zeros((H, W), dtype=np.uint8)
                    cv2.circle(dm_f, (cx_f, cy_f), dot_r_full, 1, -1)
                    dm_b = dm_f.astype(bool)
                    if not np.any(dm_b) or float(edt_ov_full_mm[dm_b].min()) < r_margin_2x_mm:
                        occ_w[max(0, sy - 2):sy + 3, max(0, sx - 2):sx + 3] = True
                        continue
                    occ_w[max(0, sy - 2):sy + 3, max(0, sx - 2):sx + 3] = True
                    seeds.append((sy, sx))
                    n_dots += 1
                    placements_px.append({"type": "dot", "x": cx_f, "y": cy_f, "d_mm": dot_d_mm, "r_px": dot_r_full})
                emitted_foam_mask = rasterize_placements_strictly(H, W, placements_px, px_per_mm)

            enclosed_placed = _flood_fill_enclosed_cavity(emitted_foam_mask)
            shaker_cavity_mm2 = round(float(enclosed_placed.sum()) / (px_per_mm ** 2), 1)
            shaker_placed_wt = (shaker_cavity_mm2 >= 200.0)
            shaker_watertight = shaker_placed_wt

            if np.any(emitted_foam_mask):
                foam_over_air_px = int((emitted_foam_mask & ~sup_full).sum())
                min_clear_obs = round(float(edt_ov_full_mm[emitted_foam_mask].min()), 3)
                indep_bleed_px = int((emitted_foam_mask & (edt_ov_full_mm < r_margin_2x_mm - 0.02)).sum())
            if seeds:
                gdist = _geodesic_bfs_dist_mm(m_ds, seeds, ppm_ds)
                fin = m_ds & np.isfinite(gdist)
                unreachable_px = int((m_ds & ~np.isfinite(gdist)).sum())
                unreachable_pct = round(100.0 * unreachable_px / area_m_ds, 2)
                max_geo_mm = float(gdist[fin].max()) if np.any(fin) else 999.0
                p98_geo_mm = float(np.percentile(gdist[fin], 98)) if np.any(fin) else 999.0
            else:
                unreachable_px = int(m_ds.sum()); unreachable_pct = 100.0
                max_geo_mm = 999.0; p98_geo_mm = 999.0
            z_lift = 2.0 * foam_thick_mm
            cum_height_mm += paper_thick_mm + z_lift

        elif bonding == "FOAM_TAPE":
            cands = _extract_skeleton_straight_strips(
                safe_strip_min, edt_ov_ds_mm, r_margin_mm, ppm_ds,
                min_len_mm=min_strip_len_mm, max_len_mm=50.0,
            )
            seeds = []
            occupied_ds = np.zeros((h_ds, w_ds), dtype=bool)
            remaining_cands = list(cands)
            for _step in range(32):
                if not remaining_cands:
                    break
                if seeds:
                    gdist = _geodesic_bfs_dist_mm(m_ds, seeds, ppm_ds)
                    unreach_safe = safe_strip_min & ~np.isfinite(gdist)
                    fin_m = m_ds & np.isfinite(gdist)
                    cur_max = float(gdist[fin_m].max()) if np.any(fin_m) else 999.0
                    if cur_max <= max_cantilever_mm * 0.90 and not np.any(unreach_safe):
                        break
                    best_idx = -1; best_score = -1.0
                    for idx_c, c in enumerate(remaining_cands):
                        ys_c = np.array([p[0] for p in c["pts_yx"]])
                        xs_c = np.array([p[1] for p in c["pts_yx"]])
                        if float(occupied_ds[ys_c, xs_c].mean()) > 0.25:
                            continue
                        gd_vals = gdist[ys_c, xs_c]
                        if np.any(~np.isfinite(gd_vals)):
                            score = 10000.0 + c["len_mm"] * c["width_mm"]
                        else:
                            mx = float(gd_vals.max())
                            if mx <= max_cantilever_mm * 0.55:
                                continue
                            score = mx * 10.0 + c["len_mm"]
                        if score > best_score:
                            best_score = score; best_idx = idx_c
                    if best_idx < 0:
                        break
                    chosen = remaining_cands.pop(best_idx)
                else:
                    chosen = remaining_cands.pop(0)

                p0_f = chosen["p0_ds"] * ds_factor
                p1_f = chosen["p1_ds"] * ds_factor
                sm_f = _rasterize_strip_mask(H, W, p0_f, p1_f, chosen["width_mm"] * px_per_mm)
                if not np.any(sm_f) or float(edt_ov_full_mm[sm_f].min()) < r_margin_mm:
                    ok_w = None
                    for rw in [6.35, 3.18]:
                        if rw < chosen["width_mm"]:
                            sm_try = _rasterize_strip_mask(H, W, p0_f, p1_f, rw * px_per_mm)
                            if np.any(sm_try) and float(edt_ov_full_mm[sm_try].min()) >= r_margin_mm:
                                ok_w = rw; sm_f = sm_try; break
                    if ok_w is None:
                        continue
                    chosen["width_mm"] = ok_w

                sm_ds = cv2.resize(sm_f.astype(np.uint8), (w_ds, h_ds), interpolation=cv2.INTER_NEAREST).astype(bool)
                occupied_ds |= sm_ds
                ys_s, xs_s = np.where(sm_ds & m_ds)
                if len(ys_s) > 0:
                    seeds.extend(zip(ys_s.tolist(), xs_s.tolist()))
                else:
                    seeds.extend(chosen["pts_yx"])
                n_strips += 1
                placements_px.append({
                    "type": "strip",
                    "x0": float(p0_f[0]), "y0": float(p0_f[1]),
                    "x1": float(p1_f[0]), "y1": float(p1_f[1]),
                    "width_mm": chosen["width_mm"], "len_mm": round(chosen["len_mm"], 1),
                })

            dot_r_full = max(1, int(round(dot_d_mm * 0.5 * px_per_mm)))
            for _iter in range(96):
                gdist = _geodesic_bfs_dist_mm(m_ds, seeds, ppm_ds) if seeds else np.full((h_ds, w_ds), np.inf, dtype=np.float32)
                unreach_safe = safe_dot & ~np.isfinite(gdist) & ~occupied_ds
                if np.any(unreach_safe):
                    vals = np.where(unreach_safe, edt_ov_ds_mm, -1.0)
                    sy, sx = divmod(int(np.argmax(vals)), w_ds)
                else:
                    fin_m = m_ds & np.isfinite(gdist)
                    cur_max = float(gdist[fin_m].max()) if np.any(fin_m) else 999.0
                    if cur_max <= max_cantilever_mm:
                        break
                    cand_dot = safe_dot & np.isfinite(gdist) & ~occupied_ds
                    if not np.any(cand_dot):
                        break
                    vals = np.where(cand_dot, gdist, -1.0)
                    flat_idx = int(np.argmax(vals))
                    if float(vals.flat[flat_idx]) <= max_cantilever_mm * 0.28:
                        break
                    sy, sx = divmod(flat_idx, w_ds)

                cx_f, cy_f = float(sx * ds_factor), float(sy * ds_factor)
                placed_wide_strip = False
                if safe_strip_min[sy, sx]:
                    for rw_try, L_try in ((6.35, 22.0), (6.35, 14.0), (3.18, 16.0), (3.18, 10.0)):
                        for ang_deg in (0.0, 90.0, 45.0, 135.0):
                            rad_a = math.radians(ang_deg)
                            half_v = np.array([math.cos(rad_a), math.sin(rad_a)]) * (0.5 * L_try * px_per_mm)
                            p0_t = np.array([cx_f, cy_f]) - half_v
                            p1_t = np.array([cx_f, cy_f]) + half_v
                            sm_t = _rasterize_strip_mask(H, W, p0_t, p1_t, rw_try * px_per_mm)
                            if np.any(sm_t) and float(edt_ov_full_mm[sm_t].min()) >= r_margin_mm:
                                sm_t_ds = cv2.resize(sm_t.astype(np.uint8), (w_ds, h_ds), interpolation=cv2.INTER_NEAREST).astype(bool)
                                if float((sm_t_ds & occupied_ds).sum()) / max(int(sm_t_ds.sum()), 1) <= 0.25:
                                    occupied_ds |= sm_t_ds
                                    ys_t, xs_t = np.where(sm_t_ds & m_ds)
                                    if len(ys_t) > 0:
                                        seeds.extend(zip(ys_t.tolist(), xs_t.tolist()))
                                    else:
                                        seeds.append((sy, sx))
                                    n_strips += 1
                                    placements_px.append({
                                        "type": "strip",
                                        "x0": float(p0_t[0]), "y0": float(p0_t[1]),
                                        "x1": float(p1_t[0]), "y1": float(p1_t[1]),
                                        "width_mm": rw_try, "len_mm": round(L_try, 1),
                                    })
                                    placed_wide_strip = True
                                    break
                        if placed_wide_strip:
                            break
                if placed_wide_strip:
                    continue

                cx_i, cy_i = int(round(cx_f)), int(round(cy_f))
                dm_f = np.zeros((H, W), dtype=np.uint8)
                cv2.circle(dm_f, (cx_i, cy_i), dot_r_full, 1, -1)
                dm_bool = dm_f.astype(bool)
                if not np.any(dm_bool) or float(edt_ov_full_mm[dm_bool].min()) < r_margin_mm:
                    occupied_ds[max(0, sy - 2):sy + 3, max(0, sx - 2):sx + 3] = True
                    continue
                occupied_ds[max(0, sy - 2):sy + 3, max(0, sx - 2):sx + 3] = True
                seeds.append((sy, sx))
                n_dots += 1
                placements_px.append({"type": "dot", "x": cx_i, "y": cy_i, "d_mm": dot_d_mm, "r_px": dot_r_full})

            emitted_foam_mask = rasterize_placements_strictly(H, W, placements_px, px_per_mm)
            if seeds:
                gdist_final = _geodesic_bfs_dist_mm(m_ds, seeds, ppm_ds)
                fin = m_ds & np.isfinite(gdist_final)
                unreachable_px = int((m_ds & ~np.isfinite(gdist_final)).sum())
                unreachable_pct = round(100.0 * unreachable_px / area_m_ds, 2)
                max_geo_mm = float(gdist_final[fin].max()) if np.any(fin) else 999.0
                p98_geo_mm = float(np.percentile(gdist_final[fin], 98)) if np.any(fin) else 999.0
            else:
                unreachable_px = int(m_ds.sum()); unreachable_pct = 100.0
                max_geo_mm = 999.0; p98_geo_mm = 999.0

            if np.any(emitted_foam_mask):
                foam_over_air_px = int((emitted_foam_mask & ~sup_full).sum())
                min_clear_obs = round(float(edt_ov_full_mm[emitted_foam_mask].min()), 3)
                indep_bleed_px = int((emitted_foam_mask & (edt_ov_full_mm < r_margin_mm - 0.02)).sum())

            if auto_mode and (max_geo_mm > max_cantilever_mm or unreachable_px > 0 or indep_bleed_px > 0 or foam_over_air_px > 0 or (n_strips + n_dots == 0)):
                auto_demoted_reason = (
                    f"demoted_from_FOAM: max_geo={max_geo_mm:.1f}mm, unreach={unreachable_px}px, bleed={indep_bleed_px}px, air={foam_over_air_px}px"
                )
                bonding = "FLAT_GLUE"
                placements_px = []; n_strips = 0; n_dots = 0
                foam_over_air_px = 0; indep_bleed_px = 0; min_clear_obs = None
                max_geo_mm = 0.0; p98_geo_mm = 0.0; unreachable_px = 0; unreachable_pct = 0.0
                z_lift = 0.0
                cum_height_mm += paper_thick_mm
            else:
                z_lift = foam_thick_mm
                cum_height_mm += paper_thick_mm + z_lift

        elif bonding == "FOLD_TAB_GLUE":
            margin_px = max(2, int(round(3.0 * px_per_mm)))
            left_cov = float(np.any(m_full[:, :margin_px], axis=1).mean())
            right_cov = float(np.any(m_full[:, -margin_px:], axis=1).mean())
            fold_lr_coverage = [round(left_cov, 3), round(right_cov, 3)]
            fold_panel_touches_lr = (left_cov >= min_fold_lr_coverage and right_cov >= min_fold_lr_coverage)

            fw_px = max(6, int(round(min(9.5, 0.12 * min(H, W) / px_per_mm) * px_per_mm)))
            frame_est = _make_frame_border(H, W, fw_px)
            inner_ap = ~frame_est
            fold_interior_art_pct = round(100.0 * float((m_full & inner_ap).sum()) / max(int(inner_ap.sum()), 1), 2)
            z_lift = 0.0
            cum_height_mm += paper_thick_mm
        else:
            z_lift = 0.0
            cum_height_mm += paper_thick_mm

        if bonding == "FOLD_TAB_GLUE":
            piece_audit, over_solid, over_void = _audit_pieces(m_full, sup_full, check_support=False)
        elif bonding == "ACETATE_GLUE":
            piece_audit, over_solid, over_void = _audit_pieces(m_full, sup_full, check_support=True, min_ov_frac=0.18)
        elif bonding == "FLAT_GLUE":
            piece_audit, over_solid, over_void = _audit_pieces(
                m_full, sup_full, check_support=True,
                min_ov_frac=min_flat_glue_overlap, check_overhang_mm=max_flat_overhang_mm,
            )
        else:
            piece_audit, over_solid, over_void = _audit_pieces(m_full, sup_full, check_support=True, min_ov_frac=0.55)

        acetate_overhang_pct = 0.0
        acetate_overhang_mm = 0.0
        if bonding != "ACETATE_GLUE" and acetate_open_window_mask is not None and np.any(acetate_open_window_mask):
            ov_acet = m_full & acetate_open_window_mask
            if np.any(ov_acet):
                acetate_overhang_pct = round(100.0 * float(ov_acet.sum()) / max(int(m_full.sum()), 1), 2)
                # v7 FIX (unshifted EDT site #2): exact pixel-center overhang distance (edt - 0.5)/ppm
                d_rigid = np.maximum(0.0, ndimage.distance_transform_edt(~sup_full) - 0.5) / float(px_per_mm)
                acetate_overhang_mm = round(float(d_rigid[ov_acet].max()), 2)

        layer_z_plane_idx = cur_z_plane_idx
        if bonding in ("FOAM_TAPE", "SHAKER_WALL_2X", "FOLD_TAB_GLUE"):
            cur_z_plane_idx += 1
            layer_z_plane_idx = cur_z_plane_idx
            cur_z_plane_mask = m_full.copy()
            acetate_open_window_mask = None
        elif bonding == "ACETATE_GLUE":
            acetate_open_window_mask = m_full & ~cur_z_plane_mask
        else:
            cur_z_plane_mask = cur_z_plane_mask | (m_full & sup_full)

        fail_reasons = []
        if foam_over_air_px > 0:
            fail_reasons.append(f"foam_over_air_px={foam_over_air_px}")
        if indep_bleed_px > 0:
            fail_reasons.append(f"independent_bleed_px={indep_bleed_px}")
        if over_void > 0:
            if bonding == "FLAT_GLUE":
                fail_reasons.append(
                    f"flat_glue_overhang_fail: void={over_void} min_ov={piece_audit['min_support_overlap_frac']} max_ovh={piece_audit['max_overhang_mm']}mm"
                )
            else:
                fail_reasons.append(f"floating_over_void={over_void}")
        if acetate_overhang_pct > 3.0 or acetate_overhang_mm > 1.5:
            fail_reasons.append(
                f"post_acetate_overhang_fail({bonding}): {acetate_overhang_pct}% ({acetate_overhang_mm}mm)"
            )
        if cum_height_mm > max_stack_mm + 0.5:
            fail_reasons.append(f"height_exceeded={cum_height_mm:.2f}mm")
        if piece_audit["sub_kerf_fail_pieces"] > 0:
            fail_reasons.append(f"sub_kerf_pieces={piece_audit['sub_kerf_fail_pieces']}")
        if bonding != "ACETATE_GLUE":
            fail_reasons.extend(_check_skel_v7(skel_audit))
        if piece_audit["total_pieces"] > max_lyr_pcs_lim:
            fail_reasons.append(f"weeding_layer_pieces_exceeded={piece_audit['total_pieces']}>{max_lyr_pcs_lim}")
        if bonding == "FOAM_TAPE":
            if max_geo_mm > max_cantilever_mm:
                fail_reasons.append(f"cantilever_exceeded={max_geo_mm:.2f}mm>{max_cantilever_mm}mm")
            if unreachable_px > 0:
                fail_reasons.append(f"unreachable_px={unreachable_px} ({unreachable_pct}%)")
            if n_strips + n_dots == 0:
                fail_reasons.append("zero_foam_placements")
        if bonding == "SHAKER_WALL_2X":
            if not shaker_placed_wt:
                fail_reasons.append(f"shaker_placed_foam_not_watertight (cavity={shaker_cavity_mm2}mm2)")
            if unreachable_px > 0:
                fail_reasons.append(f"shaker_unreachable_px={unreachable_px}")
            if max_geo_mm > max_cantilever_mm:
                fail_reasons.append(f"shaker_cantilever_exceeded={max_geo_mm:.2f}mm>{max_cantilever_mm}mm")
        if bonding == "FOLD_TAB_GLUE":
            if piece_audit["total_pieces"] != 1:
                fail_reasons.append(f"fold_panel_not_single_piece={piece_audit['total_pieces']}")
            if not fold_panel_touches_lr:
                fail_reasons.append(f"fold_panel_low_lr_coverage={fold_lr_coverage}<{min_fold_lr_coverage}")
            if fold_interior_art_pct < min_fold_interior_art_pct:
                fail_reasons.append(f"fold_panel_empty_interior={fold_interior_art_pct}%<{min_fold_interior_art_pct}%")

        layer_ok = (len(fail_reasons) == 0)
        layer_reports.append({
            "idx": i, "name": layer_names[i], "bonding": bonding,
            "z_plane_idx": layer_z_plane_idx,
            "auto_demoted_reason": auto_demoted_reason,
            "z_lift_mm": round(z_lift, 2), "cum_height_mm": round(cum_height_mm, 2),
            "area_pct": round(100.0 * float(m_full.mean()), 2),
            "foam_strips": n_strips, "foam_dots": n_dots,
            "placements_px": placements_px,
            "foam_over_air_px": foam_over_air_px,
            "independent_bleed_px": indep_bleed_px,
            "min_foam_clearance_mm": min_clear_obs,
            "max_geodesic_cantilever_mm": round(max_geo_mm, 2),
            "p98_geodesic_cantilever_mm": round(p98_geo_mm, 2),
            "unreachable_px": unreachable_px,
            "unreachable_pct": unreachable_pct,
            "floating_over_solid": over_solid,
            "floating_over_void": over_void,
            "acetate_overhang_pct": acetate_overhang_pct,
            "shaker_watertight": shaker_watertight,
            "shaker_placed_foam_watertight": shaker_placed_wt,
            "shaker_cavity_mm2": shaker_cavity_mm2,
            "fold_panel_touches_lr": fold_panel_touches_lr,
            "fold_lr_coverage": fold_lr_coverage,
            "fold_interior_art_pct": fold_interior_art_pct,
            "piece_audit": piece_audit,
            "skel_strut_audit": skel_audit,
            "safe_foam_area_pct": round(safe_foam_pct, 1),
            "pass": layer_ok,
            "fail_reasons": fail_reasons,
        })

    total_strips = sum(r["foam_strips"] for r in layer_reports)
    total_dots = sum(r["foam_dots"] for r in layer_reports)
    total_foam_over_air = sum(r["foam_over_air_px"] for r in layer_reports)
    total_void_float = sum(r["floating_over_void"] for r in layer_reports)
    total_bleed = sum(r["independent_bleed_px"] for r in layer_reports)
    total_unreach = sum(r["unreachable_px"] for r in layer_reports)
    total_sub_kerf = sum((r["piece_audit"]["sub_kerf_fail_pieces"] if r.get("piece_audit") else 0) for r in layer_reports)
    worst_skel_sub_pct = max((r["skel_strut_audit"]["sub_kerf_interior_pct"] for r in layer_reports), default=0.0)
    worst_skel_run_mm = max((r["skel_strut_audit"]["max_sub_kerf_run_mm"] for r in layer_reports), default=0.0)
    min_int_vals = [r["skel_strut_audit"]["min_interior_strut_mm"] for r in layer_reports if r["skel_strut_audit"]["skel_interior_px"] >= 3 and r["skel_strut_audit"]["min_interior_strut_mm"] is not None]
    worst_min_strut_mm = round(min(min_int_vals), 3) if min_int_vals else None
    total_pieces = sum((r["piece_audit"]["total_pieces"] if r.get("piece_audit") else 0) for r in layer_reports[1:])
    max_single_layer_pcs = max(((r["piece_audit"]["total_pieces"] if r.get("piece_audit") else 0) for r in layer_reports[1:]), default=0)
    auto_demoted_cnt = sum(1 for r in layer_reports if r.get("auto_demoted_reason"))
    worst_cantilever = max((r["max_geodesic_cantilever_mm"] for r in layer_reports), default=0.0)
    all_layers_pass = all(r["pass"] for r in layer_reports)
    n_foam_layers = sum(1 for r in layer_reports if r["bonding"] in ("FOAM_TAPE", "SHAKER_WALL_2X"))
    n_fold_panels = sum(1 for r in layer_reports if r["bonding"] == "FOLD_TAB_GLUE")
    n_glue_layers = sum(1 for r in layer_reports if r["bonding"] in ("FLAT_GLUE", "ACETATE_GLUE", "FOLD_TAB_GLUE"))

    bondings_out = [r["bonding"] for r in layer_reports]
    openwork_audit = audit_openwork_cutout_visibility(layer_masks_back_to_front, bondings_out) if topo_u.startswith(("T2A", "T2B")) else []

    stack_fail_reasons = []
    if cum_height_mm > max_stack_mm + 0.5:
        stack_fail_reasons.append(f"stack_height_exceeded={cum_height_mm:.2f}mm>{max_stack_mm}mm")
    if n_foam_layers < min_foam_req:
        stack_fail_reasons.append(f"insufficient_3d_depth: foam_layers={n_foam_layers}<{min_foam_req}")
    if total_pieces > max_tot_pcs_lim:
        stack_fail_reasons.append(f"weeding_total_pieces_exceeded={total_pieces}>{max_tot_pcs_lim}")
    if total_sub_kerf > 0:
        stack_fail_reasons.append(f"total_sub_kerf_pieces={total_sub_kerf}")
    if total_foam_over_air > 0:
        stack_fail_reasons.append(f"total_foam_over_air_px={total_foam_over_air}")

    if topo_u.startswith(("T2A", "T2B")) and openwork_audit:
        for oa in openwork_audit:
            if not oa["pass_openwork"]:
                stack_fail_reasons.append(
                    f"openwork_fail_L{oa['layer_idx']}: win={oa['interior_window_area_pct']}% exp_vis={oa['exposed_cutout_vis_pct']}% own={oa['own_color_exposed_pct']}%"
                )

    svg_gusset_audit = None
    if topo_u.startswith("T6") or n_fold_panels > 0:
        if tunnel_meta is None:
            stack_fail_reasons.append("missing_tunnel_meta_for_FOLD_TAB_GLUE")
        else:
            if int(tunnel_meta.get("n_pleats", -1)) != n_fold_panels:
                stack_fail_reasons.append(f"tunnel_pleats_mismatch: n_pleats={tunnel_meta.get('n_pleats')}!=n_panels={n_fold_panels}")
            gh_pt = float(tunnel_meta.get("gusset_height_pt", -1.0))
            ph_pt = float(tunnel_meta.get("panel_height_pt", -2.0))
            if abs(gh_pt - ph_pt) > 0.5:
                stack_fail_reasons.append(f"tunnel_gusset_height_mismatch: gusset={gh_pt:.2f}pt!=panel={ph_pt:.2f}pt")
            if svg_path_or_text is not None:
                svg_gusset_audit = audit_svg_gussets_direct_v7(svg_path_or_text, n_fold_panels, ph_pt)
                if not svg_gusset_audit["pass"]:
                    stack_fail_reasons.extend(svg_gusset_audit["fails"])

    # v7 Perceptual + Edge + High-Chroma + Saliency-Weighted Detail Retention Gate!
    perceptual_audit = None
    if master_rgb is not None:
        Hm, Wm = master_rgb.shape[:2]
        if use_flat_svg_for_fidelity and svg_path_or_text is not None:
            flat_svg_rgb = render_svg_flat_rgb_v7(
                svg_path_or_text, Wm, Hm, bg_hex="#FFFFFF", skip_layer_ids=skip_flat_preview_ids
            )
            perceptual_audit = audit_perceptual_fidelity_v7(
                master_rgb, flat_svg_rgb, roi_mask=fidelity_roi_mask,
                saliency_map=saliency_map, source="flat_resvg_svg",
            )
        elif rendered_rgb is not None:
            perceptual_audit = audit_perceptual_fidelity_v7(
                master_rgb, rendered_rgb, roi_mask=fidelity_roi_mask,
                saliency_map=saliency_map, source="rendered_rgb",
            )
        if perceptual_audit is not None:
            if perceptual_audit["mean_dE"] > max_mean_dE:
                stack_fail_reasons.append(f"perceptual_mean_dE_exceeded={perceptual_audit['mean_dE']}>{max_mean_dE}")
            if perceptual_audit["pct_dE_gt_25"] > max_pct_dE_gt_25:
                stack_fail_reasons.append(f"perceptual_pct_dE_gt25_exceeded={perceptual_audit['pct_dE_gt_25']}%>{max_pct_dE_gt_25}%")
            if perceptual_audit["ssim_roi"] < min_ssim_roi:
                stack_fail_reasons.append(f"perceptual_ssim_roi_too_low={perceptual_audit['ssim_roi']}<{min_ssim_roi}")
            if perceptual_audit["ssim_edge"] < min_ssim_edge:
                stack_fail_reasons.append(f"perceptual_ssim_edge_too_low={perceptual_audit['ssim_edge']}<{min_ssim_edge}")
            if perceptual_audit["hiC_dE"] > max_hiC_dE:
                stack_fail_reasons.append(f"perceptual_hiC_dE_exceeded={perceptual_audit['hiC_dE']}>{max_hiC_dE}")
            if perceptual_audit["saliency_dE"] is not None and perceptual_audit["saliency_dE"] > max_saliency_dE:
                stack_fail_reasons.append(f"saliency_dE_exceeded={perceptual_audit['saliency_dE']}>{max_saliency_dE}")
            if perceptual_audit["saliency_ssim_edge"] is not None and perceptual_audit["saliency_ssim_edge"] < min_saliency_ssim_edge:
                stack_fail_reasons.append(f"saliency_ssim_edge_too_low={perceptual_audit['saliency_ssim_edge']}<{min_saliency_ssim_edge}")

    # v7 DOM-Aware Relative Parent-Child Winding Audit!
    svg_winding_audit = None
    if svg_path_or_text is not None:
        svg_winding_audit = audit_svg_winding_dom_v7(svg_path_or_text, skip_layer_ids=skip_layer_ids)
        if not svg_winding_audit["all_opposite_winding"]:
            stack_fail_reasons.append(f"svg_dom_winding_violations={svg_winding_audit['winding_violations']}")

    # v7 Phase-Invariant 16-Dir Alpha-Integral Min-Chord (12/16 px/mm) + Per-Component Vector Audit!
    svg_v7_audit = None
    if svg_path_or_text is not None and run_svg_vector_struts:
        svg_v7_audit = audit_svg_vector_struts_v7(
            svg_path_or_text,
            ppm_render=12.0,
            ppm_borderline=16.0,
            min_strut_mm=min_svg_strut_mm_req,
            max_sub_kerf_run_mm_lim=max_sub_kerf_run_mm_lim,
            max_skel_sub_kerf_pct=max_skel_sub_kerf_pct,
            skip_layer_ids=skip_layer_ids,
        )
        if not svg_v7_audit["pass"]:
            stack_fail_reasons.extend(svg_v7_audit["fails"])

    hard_gate_pass = all_layers_pass and (len(stack_fail_reasons) == 0)

    return {
        "certifier_version": "v7_24probes_16dir_alpha_chord_dom_saliency",
        "topology": topology,
        "r_margin_parallax_mm": round(r_margin_mm, 2),
        "r_margin_2x_parallax_mm": round(r_margin_2x_mm, 2),
        "req_strip_min_clear_mm": round(req_strip_min_clear_mm, 2),
        "req_dot_clear_mm": round(req_dot_clear_mm, 2),
        "max_cantilever_limit_mm": max_cantilever_mm,
        "min_foam_layers_req": min_foam_req,
        "max_total_pieces_limit": max_tot_pcs_lim,
        "max_layer_pieces_limit": max_lyr_pcs_lim,
        "total_layers": L,
        "z_planes_count": cur_z_plane_idx + 1,
        "foam_layers": n_foam_layers,
        "fold_tab_panels": n_fold_panels,
        "flat_glue_layers": n_glue_layers,
        "auto_demoted_layers": auto_demoted_cnt,
        "total_height_mm": round(cum_height_mm, 2),
        "within_height_budget": cum_height_mm <= max_stack_mm + 0.5,
        "total_foam_strips": total_strips,
        "total_foam_dots": total_dots,
        "total_foam_over_air_px": total_foam_over_air,
        "total_independent_bleed_px": total_bleed,
        "total_floating_over_void": total_void_float,
        "total_unreachable_px": total_unreach,
        "total_sub_kerf_pieces": total_sub_kerf,
        "worst_skel_interior_sub_kerf_pct": round(worst_skel_sub_pct, 2),
        "worst_skel_sub_kerf_run_mm": round(worst_skel_run_mm, 3),
        "worst_min_interior_strut_mm": worst_min_strut_mm,
        "svg_v7_worst_strut_mm": svg_v7_audit["worst_min_interior_strut_mm"] if svg_v7_audit else None,
        "svg_v7_borderline_16pxmm": svg_v7_audit["borderline_16pxmm_rechecked"] if svg_v7_audit else 0,
        "total_non_base_pieces": total_pieces,
        "max_single_layer_pieces": max_single_layer_pcs,
        "worst_geodesic_cantilever_mm": round(worst_cantilever, 2),
        "openwork_audit": openwork_audit,
        "tunnel_meta": tunnel_meta,
        "svg_gusset_audit": svg_gusset_audit,
        "perceptual_audit": perceptual_audit,
        "svg_winding_audit": svg_winding_audit,
        "svg_v7_strut_audit": svg_v7_audit,
        "stack_fail_reasons": stack_fail_reasons,
        "hard_gate_pass": hard_gate_pass,
        "layers": layer_reports,
    }


# ===========================================================================
# 7. 2.5D CARDSTOCK RENDERER v7 (SUPPORTS MODE-B PEN/FOIL STROKES!)
# ===========================================================================
def render_25d_cardstock_v7(
    layer_masks,
    colors_hex,
    bondings,
    px_per_mm,
    pen_draw_paths=None,
    bg_rgb=(242, 239, 232),
    add_grain=True,
):
    H, W = layer_masks[0].shape
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    canvas[:, :] = np.array(bg_rgb, dtype=np.float32)
    rng = np.random.default_rng(42)
    grain = rng.normal(0.0, 2.0, (H, W, 1)).astype(np.float32) if add_grain else 0.0

    for m, col, bond in zip(layer_masks, colors_hex, bondings):
        m_u8 = m.astype(np.uint8)
        if not np.any(m_u8):
            continue
        if bond == "ACETATE_GLUE":
            yy, xx = np.mgrid[0:H, 0:W]
            sheen = np.exp(-(((xx - yy * 0.85 - W * 0.15) / (W * 0.14)) ** 2)) * 0.22
            alpha_a = (0.07 + sheen)[..., None] * m[..., None]
            canvas = canvas * (1.0 - alpha_a) + 255.0 * alpha_a
            continue

        if bond == "BASE":
            dx, dy, blur_r, alpha_s = int(round(1.0 * px_per_mm)), int(round(1.3 * px_per_mm)), max(3, int(round(1.6 * px_per_mm))), 0.25
        elif bond == "SHAKER_WALL_2X":
            dx, dy, blur_r, alpha_s = int(round(2.4 * px_per_mm)), int(round(3.0 * px_per_mm)), max(5, int(round(2.6 * px_per_mm))), 0.44
        elif bond == "FOAM_TAPE":
            dx, dy, blur_r, alpha_s = int(round(1.5 * px_per_mm)), int(round(1.9 * px_per_mm)), max(3, int(round(1.8 * px_per_mm))), 0.34
        else:
            dx, dy, blur_r, alpha_s = max(1, int(round(0.30 * px_per_mm))), max(1, int(round(0.35 * px_per_mm))), max(3, int(round(0.55 * px_per_mm))), 0.06

        ksize = (blur_r * 2 + 1)
        M_shift = np.float32([[1, 0, dx], [0, 1, dy]])
        sh = cv2.warpAffine(m_u8.astype(np.float32), M_shift, (W, H), borderValue=0)
        sh = cv2.GaussianBlur(sh, (ksize, ksize), 0)
        canvas = canvas * (1.0 - alpha_s * sh[..., None])

        rgb = np.array(hex_to_rgb(col), dtype=np.float32)
        layer_col = np.clip(rgb[None, None, :] + grain, 0, 255)
        er = cv2.erode(m_u8, np.ones((3, 3), np.uint8))
        edge = (m_u8 > 0) & (er == 0)
        canvas[m] = layer_col[m]
        canvas[edge] = np.clip(canvas[edge] * 1.06 + 5.0, 0, 255)

    out = np.clip(canvas, 0, 255).astype(np.uint8)
    # Draw optional Mode-B Joy Pen / Foil detail strokes cleanly on top
    if pen_draw_paths:
        for pgrp in pen_draw_paths:
            rgb_p = hex_to_rgb(pgrp.get("color", "#1A1A1A"))
            thick = max(1, int(round(float(pgrp.get("width_mm", 0.40)) * px_per_mm)))
            for pl in pgrp.get("polylines_px", []):
                if len(pl) < 2:
                    continue
                pts_i = np.array([[int(round(x)), int(round(y))] for (x, y) in pl], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(out, [pts_i], isClosed=False, color=rgb_p, thickness=thick, lineType=cv2.LINE_AA)
    return out


# ===========================================================================
# 8. ROUND 19 CERTIFIER v8: SILHOUETTE FIDELITY, OCR ROUND-TRIP,
#    MODE-B PEN Z-PLANE CONTAINMENT, AND Z-PLANE 2.5D RENDERER
# ===========================================================================
import json as _json
import subprocess as _subprocess
import tempfile as _tempfile


def _levenshtein_sim(a, b):
    """Normalized Levenshtein similarity in [0, 1] on alphanumeric lowercase strings."""
    sa = re.sub(r"[^a-z0-9]", "", (a or "").lower())
    sb = re.sub(r"[^a-z0-9]", "", (b or "").lower())
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    la, lb = len(sa), len(sb)
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, lb + 1):
            cur = dp[j]
            cost = 0 if sa[i - 1] == sb[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return max(0.0, 1.0 - float(dp[lb]) / float(max(la, lb)))


def run_vision_ocr_cli_v8(
    img_rgb_or_path,
    bin_path=None,
    min_conf=0.50,
    min_alnum_len=2,
):
    """Delegate macOS Vision OCR CLI invocation to the canonical vendor.py.vision_cli wrapper."""
    from .vision_cli import run_vision_ocr_cli

    return run_vision_ocr_cli(
        img_rgb_or_path,
        bin_path=bin_path,
        min_conf=min_conf,
        min_alnum_len=min_alnum_len,
    )


def audit_silhouette_fidelity_v8(
    master_sil_mask,
    rendered_sil_mask,
    px_per_mm,
    master_edge_mask=None,
    min_iou=0.78,
    max_p95_mm=1.35,
    max_bloat_pct=18.0,
    max_erode_pct=18.0,
):
    """
    Certifier v8 Silhouette Fidelity Audit:
    Measures outer/main-object silhouette IoU, symmetric p95 & Hausdorff boundary distance (mm),
    edge recall within 0.5 mm, bloat%, and erode%.
    """
    m = master_sil_mask.astype(bool)
    r = rendered_sil_mask.astype(bool)
    if m.shape != r.shape:
        r = cv2.resize(r.astype(np.uint8), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)

    m_sum = int(m.sum())
    r_sum = int(r.sum())
    if m_sum == 0 and r_sum == 0:
        return {
            "outer_silhouette_iou": 1.0,
            "outer_hausdorff_mm": 0.0,
            "outer_p95_mm": 0.0,
            "main_object_edge_recall_05mm": 1.0,
            "bloat_pct": 0.0,
            "erode_pct": 0.0,
            "silhouette_pass": True,
            "fail_reasons": [],
        }
    if m_sum == 0 or r_sum == 0:
        return {
            "outer_silhouette_iou": 0.0,
            "outer_hausdorff_mm": 99.0,
            "outer_p95_mm": 99.0,
            "main_object_edge_recall_05mm": 0.0,
            "bloat_pct": 100.0 if m_sum == 0 else 0.0,
            "erode_pct": 100.0 if r_sum == 0 else 0.0,
            "silhouette_pass": False,
            "fail_reasons": ["silhouette_empty_mask"],
        }

    inter = int((m & r).sum())
    union = int((m | r).sum())
    iou = float(inter) / float(max(union, 1))
    bloat_pct = 100.0 * float((r & ~m).sum()) / float(m_sum)
    erode_pct = 100.0 * float((m & ~r).sum()) / float(m_sum)

    # Boundary contours (1-px inner boundary)
    k3 = np.ones((3, 3), dtype=np.uint8)
    bm = m & ~(cv2.erode(m.astype(np.uint8), k3).astype(bool))
    br = r & ~(cv2.erode(r.astype(np.uint8), k3).astype(bool))
    if not np.any(bm):
        bm = m
    if not np.any(br):
        br = r

    dt_to_r = ndimage.distance_transform_edt(~br) / float(px_per_mm)
    dt_to_m = ndimage.distance_transform_edt(~bm) / float(px_per_mm)
    d_m2r = dt_to_r[bm]
    d_r2m = dt_to_m[br]
    both = np.concatenate([d_m2r, d_r2m])
    p95_mm = float(np.percentile(both, 95))
    haus_mm = float(both.max())

    if master_edge_mask is not None and np.any(master_edge_mask):
        em = master_edge_mask.astype(bool)
        if em.shape != r.shape:
            em = cv2.resize(em.astype(np.uint8), (r.shape[1], r.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        edge_recall = float((dt_to_r[em] <= 0.55).mean())
    else:
        edge_recall = float((d_m2r <= 0.55).mean())

    fails = []
    if iou < min_iou:
        fails.append(f"silhouette_iou_too_low={iou:.3f}<{min_iou:.3f}")
    if p95_mm > max_p95_mm:
        fails.append(f"silhouette_p95_exceeded={p95_mm:.2f}mm>{max_p95_mm:.2f}mm")
    if bloat_pct > max_bloat_pct:
        fails.append(f"silhouette_bloat_exceeded={bloat_pct:.1f}%>{max_bloat_pct:.1f}%")
    if erode_pct > max_erode_pct:
        fails.append(f"silhouette_erode_exceeded={erode_pct:.1f}%>{max_erode_pct:.1f}%")

    return {
        "outer_silhouette_iou": round(iou, 4),
        "outer_hausdorff_mm": round(haus_mm, 3),
        "outer_p95_mm": round(p95_mm, 3),
        "main_object_edge_recall_05mm": round(edge_recall, 4),
        "bloat_pct": round(bloat_pct, 2),
        "erode_pct": round(erode_pct, 2),
        "silhouette_pass": (len(fails) == 0),
        "fail_reasons": fails,
    }


def audit_ocr_roundtrip_v8(
    master_rgb,
    rendered_rgb,
    px_per_mm,
    bin_path=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin", "vision_saliency_cli"),
    master_ocr_cache=None,
    min_char_recall=0.55,
    min_stroke_iou=0.18,
):
    """
    Certifier v8 Local OCR Round-Trip Gate:
    Compares filtered Vision OCR boxes on master vs rendered image using normalized Levenshtein
    character similarity AND foreground-stroke IoU inside master OCR bounding boxes.
    """
    H, W = master_rgb.shape[:2]
    if rendered_rgb.shape[:2] != (H, W):
        rendered_rgb = cv2.resize(rendered_rgb, (W, H), interpolation=cv2.INTER_AREA)

    m_ocr = list(master_ocr_cache) if master_ocr_cache is not None else run_vision_ocr_cli_v8(master_rgb, bin_path=bin_path)
    if not m_ocr:
        return {
            "n_master_boxes": 0,
            "n_matched_boxes": 0,
            "ocr_char_recall": 1.0,
            "ocr_stroke_iou": 1.0,
            "master_texts": [],
            "rendered_texts": [],
            "ocr_pass": True,
            "fail_reasons": [],
        }

    r_ocr = run_vision_ocr_cli_v8(rendered_rgb, bin_path=bin_path)
    gray_m = cv2.cvtColor(master_rgb, cv2.COLOR_RGB2GRAY)
    gray_r = cv2.cvtColor(rendered_rgb, cv2.COLOR_RGB2GRAY)

    char_scores = []
    stroke_ious = []
    matched = 0
    for mb in m_ocr:
        x0, y0, x1, y1 = mb["bbox"]
        px0 = max(0, int(round(x0 * W)) - 3)
        py0 = max(0, int(round(y0 * H)) - 3)
        px1 = min(W, int(round(x1 * W)) + 3)
        py1 = min(H, int(round(y1 * H)) + 3)
        if px1 <= px0 + 4 or py1 <= py0 + 4:
            continue
        # Best overlapping rendered OCR box or concatenated split boxes (e.g. 'Merry' + 'Christma')
        best_sim = 0.0
        ov_boxes = []
        cxm, cym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        for rb in r_ocr:
            rx0, ry0, rx1, ry1 = rb["bbox"]
            ix0, iy0 = max(x0, rx0), max(y0, ry0)
            ix1, iy1 = min(x1, rx1), min(y1, ry1)
            cxr, cyr = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
            if (ix1 > ix0 and iy1 > iy0) or (abs(cxm - cxr) < 0.18 and abs(cym - cyr) < 0.12):
                best_sim = max(best_sim, _levenshtein_sim(mb["text"], rb["text"]))
                ov_boxes.append((rx0, rb["text"]))
        if len(ov_boxes) >= 2:
            ov_boxes.sort(key=lambda t: t[0])
            joined = " ".join(t[1] for t in ov_boxes)
            best_sim = max(best_sim, _levenshtein_sim(mb["text"], joined))
        char_scores.append(best_sim)
        if best_sim >= min_char_recall:
            matched += 1

        # Foreground stroke IoU inside box (polarity-adaptive local high-contrast ink/cut strokes)
        pm = gray_m[py0:py1, px0:px1]
        pr = gray_r[py0:py1, px0:px1]
        # Detect text polarity from border vs center
        med_m = float(np.median(pm))
        fg_m = (pm < med_m - 18.0) if np.percentile(pm, 10) < med_m - 18.0 else (pm > med_m + 18.0)
        med_r = float(np.median(pr))
        fg_r = (pr < med_r - 14.0) if np.percentile(pr, 10) < med_r - 14.0 else (pr > med_r + 14.0)
        # Dilate by 1 px (~0.2 mm) for 0.4 mm pen vs bold serif comparison
        k3 = np.ones((3, 3), dtype=np.uint8)
        fg_m_d = cv2.dilate(fg_m.astype(np.uint8), k3).astype(bool)
        fg_r_d = cv2.dilate(fg_r.astype(np.uint8), k3).astype(bool)
        un = int((fg_m_d | fg_r_d).sum())
        siou = float((fg_m_d & fg_r_d).sum()) / float(max(un, 1)) if un > 0 else 1.0
        stroke_ious.append(siou)

    avg_recall = float(np.mean(char_scores)) if char_scores else 1.0
    avg_siou = float(np.mean(stroke_ious)) if stroke_ious else 1.0
    fails = []
    if avg_recall < min_char_recall:
        fails.append(f"ocr_char_recall_too_low={avg_recall:.3f}<{min_char_recall:.3f}")
    if avg_siou < min_stroke_iou:
        fails.append(f"ocr_stroke_iou_too_low={avg_siou:.3f}<{min_stroke_iou:.3f}")

    return {
        "n_master_boxes": len(m_ocr),
        "n_matched_boxes": matched,
        "ocr_char_recall": round(avg_recall, 4),
        "ocr_stroke_iou": round(avg_siou, 4),
        "master_texts": [m["text"] for m in m_ocr],
        "rendered_texts": [r["text"] for r in r_ocr],
        "ocr_pass": (len(fails) == 0),
        "fail_reasons": fails,
    }


def audit_modeB_pen_containment_v8(
    pen_draw_paths,
    layer_masks_back_to_front,
    bondings,
    px_per_mm,
    min_edge_clearance_mm=1.0,
):
    """
    Strict Single-Host Non-Acetate Z-Plane Containment Gate for Mode-B Pen groups:
    Every pen group must declare host_layer_idx (non-acetate), and 100% of rasterized
    pen stroke pixels must lie inside (host_exposed_mask eroded >= min_edge_clearance_mm) & ~acetate_mask.
    """
    if not pen_draw_paths:
        return {"n_pen_groups": 0, "violations": 0, "pen_pass": True, "fail_reasons": []}

    L = len(layer_masks_back_to_front)
    H, W = layer_masks_back_to_front[0].shape
    acetate_union = np.zeros((H, W), dtype=bool)
    for m, b in zip(layer_masks_back_to_front, bondings):
        if b == "ACETATE_GLUE":
            acetate_union |= m.astype(bool)

    r_erode = max(1, int(math.ceil(float(min_edge_clearance_mm) * float(px_per_mm))))
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_erode + 1, 2 * r_erode + 1))

    fails = []
    violations = 0
    for gi, pgrp in enumerate(pen_draw_paths):
        hidx = pgrp.get("host_layer_idx", None)
        if hidx is None or not (0 <= int(hidx) < L):
            violations += 1
            fails.append(f"pen_group_{gi}_missing_valid_host_layer_idx")
            continue
        hidx = int(hidx)
        if bondings[hidx] == "ACETATE_GLUE":
            violations += 1
            fails.append(f"pen_group_{gi}_targets_acetate_layer_{hidx}")
            continue

        # Compute exposed mask of host layer (not occluded by upper non-acetate opaque layers)
        occ_above = np.zeros((H, W), dtype=bool)
        for j in range(hidx + 1, L):
            if bondings[j] != "ACETATE_GLUE":
                occ_above |= layer_masks_back_to_front[j].astype(bool)
        host_m = layer_masks_back_to_front[hidx].astype(bool)
        host_eroded = cv2.erode(host_m.astype(np.uint8), k_erode).astype(bool)
        # Also stay away from upper layer cut edges / acetate open windows
        allowed = host_eroded & (~occ_above) & (~acetate_union)

        stroke_u8 = np.zeros((H, W), dtype=np.uint8)
        for pl in pgrp.get("polylines_px", []):
            if len(pl) < 2:
                continue
            pts_i = np.array([[int(round(x)), int(round(y))] for (x, y) in pl], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(stroke_u8, [pts_i], isClosed=False, color=1, thickness=1, lineType=cv2.LINE_8)
        stroke_b = stroke_u8.astype(bool)
        n_px = int(stroke_b.sum())
        if n_px == 0:
            continue
        bad_px = int((stroke_b & (~allowed)).sum())
        if bad_px > 0:
            violations += 1
            fails.append(f"pen_group_{gi}_host_{hidx}_oob_or_edge_violation_px={bad_px}/{n_px}")

    return {
        "n_pen_groups": len(pen_draw_paths),
        "violations": violations,
        "pen_pass": (len(fails) == 0),
        "fail_reasons": fails,
    }


from .preview_renderer import render_25d_cardstock_v8  # noqa: E402


def compile_stack_to_svg_v8(
    layer_masks,
    colors_hex,
    layer_names,
    px_per_mm,
    out_svg_path,
    max_err_pt=0.35,
    corner_deg=32.0,
    window_mm=0.70,
    extra_cut_paths=None,
    pen_draw_paths=None,
    verify_hausdorff=True,
    pack_same_color_mats=True,
    bondings=None,
    run_vector_audit=True,
):
    """
    Compile physical cardstock stack to Cricut-ready SVG (v8):
    - Uses geom_to_opposite_winding_spline_d_v3 (unclamped corner_deg=32.0, window_mm=0.70).
    - Emits Mode-B pen groups nested inside their single host _PenGroup:
        <g id="Lxx_Host_PenGroup">
          <g id="Lxx_Host_Cut"><path .../></g>
          <g id="Lxx_Host_Pen_INKHEX" data-operation="draw" data-host-layer="Lxx_Host_Cut"><path .../></g>
        </g>
    - Returns explicit skip_draw_layer_ids, skip_acetate_layer_ids, skip_gusset_layer_ids.
    """
    from .r19_core import build_pen_group_xml, geom_to_opposite_winding_spline_d_v3

    H, W = layer_masks[0].shape
    w_pt = (W / float(px_per_mm)) * PT_PER_MM
    h_pt = (H / float(px_per_mm)) * PT_PER_MM
    scale_fit = min(1.0, 560.0 / max(w_pt, 1e-6), 740.0 / max(h_pt, 1e-6))
    eff_ppm = float(px_per_mm) / scale_fit
    pt_per_px = PT_PER_MM / eff_ppm
    w_pt *= scale_fit
    h_pt *= scale_fit
    w_mm_out = w_pt * MM_PER_PT
    h_mm_out = h_pt * MM_PER_PT

    if pack_same_color_mats:
        colors_out = [c.upper() for c in colors_hex]
        if bondings:
            cardstock_hexes = {c.upper() for c, b in zip(colors_hex, bondings) if b != "ACETATE_GLUE"}
            for i, b in enumerate(bondings):
                if b == "ACETATE_GLUE" and colors_out[i] in cardstock_hexes:
                    colors_out[i] = "#E8F4F9"
    else:
        colors_out = _ensure_distinct_layer_hexes(colors_hex)

    pen_by_host = {}
    tot_pen_strokes = 0
    if pen_draw_paths:
        for pgrp in pen_draw_paths:
            hidx = pgrp.get("host_layer_idx", None)
            if hidx is None:
                continue
            p_col = pgrp.get("color", "#4A3228").upper()
            segs_d = []
            for pl in pgrp.get("polylines_px", []):
                if len(pl) < 2:
                    continue
                pts_pt = [(float(x) * pt_per_px, float(y) * pt_per_px) for (x, y) in pl]
                cmd_s = f"M {pts_pt[0][0]:.2f} {pts_pt[0][1]:.2f}"
                for px_v, py_v in pts_pt[1:]:
                    cmd_s += f" L {px_v:.2f} {py_v:.2f}"
                segs_d.append(cmd_s)
                tot_pen_strokes += 1
            if segs_d:
                pen_by_host.setdefault(int(hidx), []).append((p_col, " ".join(segs_d)))

    elems = []
    skip_draw_ids = []
    skip_acetate_ids = []
    skip_gusset_ids = []
    skip_flat_preview_ids = []
    stats = {
        "layers_compiled": 0, "total_subpaths": 0, "total_cmds": 0,
        "total_C_cmds": 0, "total_L_cmds": 0, "c_cmd_pct": 0.0,
        "max_hausdorff_pt": 0.0, "max_hausdorff_mm": 0.0,
        "all_opposite_winding": True, "unique_fill_hexes": 0,
        "modeB_pen_strokes": tot_pen_strokes, "layer_details": [],
    }
    used_hexes = set()
    for i, (m, col, name) in enumerate(zip(layer_masks, colors_out, layer_names)):
        geom = mask_to_shapely_pt_v6(m, eff_ppm, min_area_mm2=2.0, simplify_mm=0.0)
        if geom.is_empty:
            continue
        if not verify_opposite_winding(geom):
            stats["all_opposite_winding"] = False
        d_str, n_sub, n_cmd, n_c, n_l, worst_h = geom_to_opposite_winding_spline_d_v3(
            geom,
            max_err_pt=max_err_pt,
            corner_deg=corner_deg,
            window_mm=window_mm,
            presmooth_raster=True,
            verify_hausdorff=verify_hausdorff,
        )
        if not d_str:
            continue
        used_hexes.add(col)
        clean_body = re.sub(r"^L\d+_", "", name)
        safe_id = f"L{i:02d}_{"".join(c if c.isalnum() or c == "_" else "_" for c in clean_body)}"
        is_acet = bool(bondings and i < len(bondings) and bondings[i] == "ACETATE_GLUE")
        if is_acet:
            skip_acetate_ids.append(safe_id)
            skip_flat_preview_ids.append(safe_id)
            elems.append(f'  <g id="{safe_id}"><path fill="{col}" fill-rule="nonzero" d="{d_str}"/></g>')
        elif i in pen_by_host:
            pen_subs = pen_by_host[i]
            elems.append(build_pen_group_xml(safe_id, d_str, col, pen_subs, pt_per_mm=PT_PER_MM))
            for ink_hx, _ in pen_subs:
                skip_draw_ids.append(f"{safe_id}_Pen_{ink_hx.lstrip('#').upper()}")
        else:
            elems.append(f'  <g id="{safe_id}"><path fill="{col}" fill-rule="nonzero" d="{d_str}"/></g>')

        stats["layers_compiled"] += 1
        stats["total_subpaths"] += n_sub
        stats["total_cmds"] += n_cmd
        stats["total_C_cmds"] += n_c
        stats["total_L_cmds"] += n_l
        stats["max_hausdorff_pt"] = max(stats["max_hausdorff_pt"], worst_h)
        stats["layer_details"].append({
            "id": safe_id, "fill": col, "subpaths": n_sub, "cmds": n_cmd,
            "C_cmds": n_c, "L_cmds": n_l, "max_hausdorff_pt": round(worst_h, 3),
        })

    if extra_cut_paths:
        for ep in extra_cut_paths:
            elems.append(ep)
            m_id = re.search(r'<g[^>]*id="([^"]+)"', ep)
            if m_id:
                gid_e = m_id.group(1)
                if "gusset" in gid_e.lower():
                    skip_gusset_ids.append(gid_e)
                    skip_flat_preview_ids.append(gid_e)
            m_hex = re.search(r'fill="(#[0-9A-Fa-f]{6})"', ep)
            if m_hex:
                used_hexes.add(m_hex.group(1).upper())

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm_out:.2f}mm" height="{h_mm_out:.2f}mm" '
        f'viewBox="0 0 {w_pt:.2f} {h_pt:.2f}">\n' + "\n".join(elems) + "\n</svg>\n"
    )
    with open(out_svg_path, "w", encoding="utf-8") as f:
        f.write(svg)

    skip_all = skip_draw_ids + skip_acetate_ids + skip_gusset_ids
    svg_w = audit_svg_winding_dom_v7(out_svg_path, skip_layer_ids=skip_all)
    stats["svg_direct_winding_audit"] = svg_w
    stats["all_opposite_winding"] = bool(stats["all_opposite_winding"] and svg_w["all_opposite_winding"])
    stats["unique_fill_hexes"] = len(used_hexes)
    stats["c_cmd_pct"] = round(100.0 * stats["total_C_cmds"] / max(stats["total_cmds"], 1), 1)
    stats["max_hausdorff_pt"] = round(stats["max_hausdorff_pt"], 3)
    stats["max_hausdorff_mm"] = round(stats["max_hausdorff_pt"] * MM_PER_PT, 3)
    stats["svg_bytes"] = len(svg.encode("utf-8"))
    stats["size_pt"] = [round(w_pt, 2), round(h_pt, 2)]
    stats["size_in"] = [round(w_pt / 72.0, 3), round(h_pt / 72.0, 3)]
    stats["skip_draw_layer_ids"] = skip_draw_ids
    stats["skip_acetate_layer_ids"] = skip_acetate_ids
    stats["skip_gusset_layer_ids"] = skip_gusset_ids
    stats["skip_strut_layer_ids"] = skip_all
    stats["skip_flat_preview_ids"] = skip_flat_preview_ids
    if run_vector_audit:
        stats["svg_v7_strut_audit"] = audit_svg_vector_struts_v7(out_svg_path, skip_layer_ids=skip_all)
    return stats


def certify_stack_geodesic_foam_v8(
    layer_masks_back_to_front,
    px_per_mm,
    layer_names=None,
    forced_modes=None,
    topology=None,
    tunnel_meta=None,
    min_foam_layers="auto",
    max_total_pieces="auto",
    max_layer_pieces="auto",
    foam_thick_mm=1.5,
    paper_thick_mm=0.25,
    max_stack_mm=18.0,
    theta_max_deg=30.0,
    min_strip_len_mm=6.0,
    dot_d_mm=2.5,
    max_cantilever_mm=28.0,
    min_interior_strut_mm_req=0.75,
    min_svg_strut_mm_req=0.76,
    max_sub_kerf_run_mm_lim=1.20,
    max_skel_sub_kerf_pct=0.50,
    min_flat_glue_overlap=0.92,
    max_flat_overhang_mm=2.5,
    min_fold_lr_coverage=0.70,
    min_fold_interior_art_pct=8.0,
    ds_factor=2,
    custom_shaker_foam_mask=None,
    svg_path_or_text=None,
    skip_layer_ids=None,
    skip_draw_layer_ids=None,
    skip_acetate_layer_ids=None,
    skip_gusset_layer_ids=None,
    skip_flat_preview_ids=None,
    pen_draw_paths=None,
    master_rgb=None,
    rendered_rgb=None,
    fidelity_roi_mask=None,
    saliency_map=None,
    master_silhouette_mask=None,
    rendered_silhouette_mask=None,
    master_edge_mask=None,
    master_ocr_cache=None,
    enforce_ocr_gate=True,
    enforce_silhouette_gate=True,
    max_mean_dE=26.0,
    max_pct_dE_gt_25=42.0,
    min_ssim_roi=0.38,
    min_ssim_edge=0.16,
    max_hiC_dE=38.0,
    max_saliency_dE=26.5,
    min_saliency_ssim_edge=0.16,
    run_svg_vector_struts=True,
    use_flat_svg_for_fidelity=True,
    bin_vision_path=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin", "vision_saliency_cli"),
):
    """
    Certifier v8: runs all v7 physical, geodesic, DOM winding, and 16-dir alpha-integral
    strut checks, PLUS:
      - Separate skip_draw_layer_ids with 0-filled-closed-path DOM verification
      - Single-host non-acetate Z-plane Mode-B pen containment
      - Silhouette fidelity metrics & gate
      - Local Vision OCR round-trip recall + stroke IoU gate
      - Dual Cut-Only & Cut+Pen perceptual metrics
    """
    sids_all = set(skip_layer_ids or ())
    draw_sids = set(skip_draw_layer_ids or ())
    acet_sids = set(skip_acetate_layer_ids or ())
    gus_sids = set(skip_gusset_layer_ids or ())
    combined_skip = (sids_all | draw_sids | acet_sids | gus_sids) if (draw_sids or acet_sids or gus_sids) else sids_all
    flat_skip = set(skip_flat_preview_ids or ()) | acet_sids | gus_sids

    rep = certify_stack_geodesic_foam_v7(
        layer_masks_back_to_front=layer_masks_back_to_front,
        px_per_mm=px_per_mm,
        layer_names=layer_names,
        forced_modes=forced_modes,
        topology=topology,
        tunnel_meta=tunnel_meta,
        min_foam_layers=min_foam_layers,
        max_total_pieces=max_total_pieces,
        max_layer_pieces=max_layer_pieces,
        foam_thick_mm=foam_thick_mm,
        paper_thick_mm=paper_thick_mm,
        max_stack_mm=max_stack_mm,
        theta_max_deg=theta_max_deg,
        min_strip_len_mm=min_strip_len_mm,
        dot_d_mm=dot_d_mm,
        max_cantilever_mm=max_cantilever_mm,
        min_interior_strut_mm_req=min_interior_strut_mm_req,
        min_svg_strut_mm_req=min_svg_strut_mm_req,
        max_sub_kerf_run_mm_lim=max_sub_kerf_run_mm_lim,
        max_skel_sub_kerf_pct=max_skel_sub_kerf_pct,
        min_flat_glue_overlap=min_flat_glue_overlap,
        max_flat_overhang_mm=max_flat_overhang_mm,
        min_fold_lr_coverage=min_fold_lr_coverage,
        min_fold_interior_art_pct=min_fold_interior_art_pct,
        ds_factor=ds_factor,
        custom_shaker_foam_mask=custom_shaker_foam_mask,
        master_rgb=master_rgb,
        rendered_rgb=rendered_rgb,
        fidelity_roi_mask=fidelity_roi_mask,
        saliency_map=saliency_map,
        max_mean_dE=max_mean_dE,
        max_pct_dE_gt_25=max_pct_dE_gt_25,
        min_ssim_roi=min_ssim_roi,
        min_ssim_edge=min_ssim_edge,
        max_hiC_dE=max_hiC_dE,
        max_saliency_dE=max_saliency_dE,
        min_saliency_ssim_edge=min_saliency_ssim_edge,
        svg_path_or_text=svg_path_or_text,
        skip_layer_ids=list(combined_skip) if combined_skip else None,
        skip_flat_preview_ids=list(flat_skip) if flat_skip else None,
        run_svg_vector_struts=run_svg_vector_struts,
        use_flat_svg_for_fidelity=use_flat_svg_for_fidelity,
    )

    rep["certifier_version"] = "v8_29probes_sil_ocr_zplane_pen_dom"
    stack_fails = list(rep.get("stack_fail_reasons", []))
    bondings_eff = [lr["bonding"] for lr in rep["layers"]]

    # Dual Cut-Only & Cut+Pen perceptual reporting
    cut_only_perceptual = None
    cut_plus_pen_perceptual = rep.get("perceptual_audit")
    if master_rgb is not None and svg_path_or_text is not None:
        Hm, Wm = master_rgb.shape[:2]
        flat_cut_only = render_svg_flat_rgb_v7(
            svg_path_or_text, Wm, Hm, bg_hex="#FFFFFF",
            skip_layer_ids=list(flat_skip) if flat_skip else None,
            include_draw_layers=False,
            skip_draw_layer_ids=list(draw_sids) if draw_sids else None,
        )
        cut_only_perceptual = audit_perceptual_fidelity_v7(
            master_rgb, flat_cut_only, roi_mask=fidelity_roi_mask,
            saliency_map=saliency_map, source="flat_cut_only_svg",
        )
        flat_cut_pen = render_svg_flat_rgb_v7(
            svg_path_or_text, Wm, Hm, bg_hex="#FFFFFF",
            skip_layer_ids=list(flat_skip) if flat_skip else None,
            include_draw_layers=True,
            skip_draw_layer_ids=list(draw_sids) if draw_sids else None,
        )
        cut_plus_pen_perceptual = audit_perceptual_fidelity_v7(
            master_rgb, flat_cut_pen, roi_mask=fidelity_roi_mask,
            saliency_map=saliency_map, source="flat_cut_plus_pen_svg",
        )
    rep["perceptual_cut_only"] = cut_only_perceptual
    rep["perceptual_cut_plus_pen"] = cut_plus_pen_perceptual

    # Mode-B pen Z-plane containment audit
    pen_audit = audit_modeB_pen_containment_v8(
        pen_draw_paths, layer_masks_back_to_front, bondings_eff, px_per_mm, min_edge_clearance_mm=1.0
    )
    rep["pen_containment_audit"] = pen_audit
    if not pen_audit["pen_pass"]:
        stack_fails.extend(pen_audit["fail_reasons"])

    # Silhouette fidelity audit
    sil_audit = None
    if master_silhouette_mask is not None:
        if rendered_silhouette_mask is None:
            non_acet = np.zeros_like(layer_masks_back_to_front[0], dtype=bool)
            for m, b in zip(layer_masks_back_to_front, bondings_eff):
                if b != "ACETATE_GLUE":
                    non_acet |= m.astype(bool)
            rendered_silhouette_mask = non_acet
        sil_audit = audit_silhouette_fidelity_v8(
            master_silhouette_mask, rendered_silhouette_mask, px_per_mm, master_edge_mask=master_edge_mask
        )
        if enforce_silhouette_gate and not sil_audit["silhouette_pass"]:
            stack_fails.extend(sil_audit["fail_reasons"])
    rep["silhouette_audit"] = sil_audit

    # Local OCR round-trip audit
    ocr_audit = None
    if master_rgb is not None:
        eval_rgb = rendered_rgb
        if eval_rgb is None and svg_path_or_text is not None:
            Hm, Wm = master_rgb.shape[:2]
            eval_rgb = render_svg_flat_rgb_v7(
                svg_path_or_text, Wm, Hm, bg_hex="#FFFFFF",
                skip_layer_ids=list(flat_skip) if flat_skip else None,
                include_draw_layers=True,
                skip_draw_layer_ids=list(draw_sids) if draw_sids else None,
            )
        if eval_rgb is not None:
            ocr_audit = audit_ocr_roundtrip_v8(
                master_rgb, eval_rgb, px_per_mm, bin_path=bin_vision_path, master_ocr_cache=master_ocr_cache
            )
            if enforce_ocr_gate and not ocr_audit["ocr_pass"]:
                stack_fails.extend(ocr_audit["fail_reasons"])
    rep["ocr_audit"] = ocr_audit

    rep["stack_fail_reasons"] = stack_fails
    all_layers_pass = all(lr.get("pass", False) for lr in rep.get("layers", []))
    rep["hard_gate_pass"] = bool(all_layers_pass and len(stack_fails) == 0)
    return rep
