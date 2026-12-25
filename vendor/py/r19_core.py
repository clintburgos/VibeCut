import os
"""
Round 19 Core Geometry, Silhouette-Locked Conditioning, Tip-Excluded Neck Repair,
and Embedded Pure-Python Hershey Roman Simplex Single-Line Vector Glyphs.
"""

import math
import sys
import cv2
import numpy as np
from scipy import ndimage
from shapely.geometry import MultiPolygon, Polygon

from contracts import JOY_XTRA_FINE_PEN_WIDTH_PT
from .cardstock_r13_core import (
    MM_PER_PT,
    PT_PER_MM,
    _bounded_smooth_chain,
    _chain_to_lines,
    _detect_macro_corners_arclength,
    _endpoint_tangent,
    _fit_cubic_recursive_v2,
    _sample_fitted_segs_dense,
    _zhang_suen_thinning,
    compute_bidirectional_hausdorff_pt,
    orient_geom_opposite_winding,
)
from .geom_ops import (
    edt_diameter_mm,
    prune_sub_kerf_components_v6,
)


# ===========================================================================
# 1. UNCLAMPED CUBIC BEZIER SPLINE FITTER v3 (corner_deg=32.0, window_mm=0.70)
#    + MID-EDGE SEAM RELOCATION + PINHOLE-EXEMPT CONFETTI PRUNING
# ===========================================================================
_CONFETTI_MIN_HOLE_AREA_MM2 = 3.0
_CONFETTI_MIN_INSCRIBED_MM = 0.80
_PINHOLE_MIN_AREA_MM2 = 1.80
_PINHOLE_MAX_AREA_MM2 = 3.80
_PINHOLE_MIN_DIAM_MM = 1.50
_PINHOLE_MAX_DIAM_MM = 2.15
_PINHOLE_MIN_CIRC = 0.80
_PINHOLE_MAX_CORNER_DIST_MM = 8.5


def _unit2_r19(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-12 else np.array([1.0, 0.0], dtype=float)


def _de_casteljau_half_r19(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray):
    """Exact de Casteljau subdivision of cubic Bezier (p0,p1,p2,p3) at t=0.5."""
    q0 = 0.5 * (p0 + p1)
    q1 = 0.5 * (p1 + p2)
    q2 = 0.5 * (p2 + p3)
    r0 = 0.5 * (q0 + q1)
    r1 = 0.5 * (q1 + q2)
    s = 0.5 * (r0 + r1)
    return (q0, r0, s), (r1, q2)


def _eval_cubic_pt_r19(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, t: float) -> np.ndarray:
    mt = 1.0 - t
    return (mt ** 3) * p0 + 3.0 * (mt ** 2) * t * p1 + 3.0 * mt * (t ** 2) * p2 + (t ** 3) * p3


def _seg_arc_len_r19(p0: np.ndarray, seg) -> float:
    if seg[0] == "L":
        return float(np.linalg.norm(seg[1] - p0))
    _, p1, p2, p3 = seg
    pts = [_eval_cubic_pt_r19(p0, p1, p2, p3, k / 8.0) for k in range(9)]
    return float(sum(np.linalg.norm(pts[k + 1] - pts[k]) for k in range(8)))


def _seg_end_r19(seg) -> np.ndarray:
    return seg[1] if seg[0] == "L" else seg[3]


def _seg_tans_r19(p0: np.ndarray, seg):
    """Return (t_fwd_at_start, t_back_at_end) unit vectors pointing into the segment from its endpoints."""
    if seg[0] == "L":
        u = _unit2_r19(seg[1] - p0)
        return u, -u
    _, p1, p2, p3 = seg
    t_s = _unit2_r19(p1 - p0) if float(np.linalg.norm(p1 - p0)) > 1e-4 else _unit2_r19(p3 - p0)
    t_b = _unit2_r19(p2 - p3) if float(np.linalg.norm(p2 - p3)) > 1e-4 else _unit2_r19(p0 - p3)
    return t_s, t_b


def _point_at_arc_dist_r19(p0: np.ndarray, seg, dist_pt: float, from_start: bool) -> np.ndarray:
    """Sample point at arc distance dist_pt from start (or end) of an L/C segment."""
    if seg[0] == "L":
        p1 = seg[1]
        v = p1 - p0
        L = float(np.linalg.norm(v))
        if L <= 1e-9:
            return p0.copy()
        alpha = min(1.0, max(0.0, dist_pt / L))
        return (p0 + alpha * v) if from_start else (p1 - alpha * v)
    _, p1, p2, p3 = seg
    steps = 16
    pts = [_eval_cubic_pt_r19(p0, p1, p2, p3, k / float(steps)) for k in range(steps + 1)]
    if not from_start:
        pts.reverse()
    acc = 0.0
    for k in range(steps):
        d = float(np.linalg.norm(pts[k + 1] - pts[k]))
        if acc + d >= dist_pt and d > 1e-9:
            a = (dist_pt - acc) / d
            return pts[k] + a * (pts[k + 1] - pts[k])
        acc += d
    return pts[-1]


def _relocate_closed_ring_seam_pt(start_pt: np.ndarray, segs: list):
    """Rotate/split closed ring start so M..Z sits on midpoint of longest flat/low-curvature segment (>= 150 deg, never < 90 deg)."""
    n = len(segs)
    if n == 0:
        return start_pt, segs
    starts = [start_pt.copy()]
    for seg in segs[:-1]:
        starts.append(_seg_end_r19(seg).copy())
    lens = [_seg_arc_len_r19(starts[i], segs[i]) for i in range(n)]

    min_split_pt = 0.80 * PT_PER_MM
    min_half_pt = 0.38 * PT_PER_MM
    min_handle_pt = 0.08 * PT_PER_MM
    lever_pt = 0.25 * PT_PER_MM

    # 1) Prefer midpoint of the longest straight L segment >= 0.80 mm (exact 180.0 deg plunge/closure seam!)
    best_l_idx = -1
    best_l_len = 0.0
    for i in range(n):
        if segs[i][0] == "L" and lens[i] >= min_split_pt and lens[i] > best_l_len:
            best_l_len = lens[i]
            best_l_idx = i
    if best_l_idx >= 0:
        p0 = starts[best_l_idx]
        p1 = segs[best_l_idx][1]
        mid = 0.5 * (p0 + p1)
        rotated = [("L", p1)] + segs[best_l_idx + 1 :] + segs[:best_l_idx] + [("L", mid)]
        return mid, rotated

    # Measure existing junction interior angles (both analytical tangent and 0.25 mm lever-arm chordal)
    junc_angles = []
    for i in range(n):
        prev_i = (i - 1) % n
        _, tb_p = _seg_tans_r19(starts[prev_i], segs[prev_i])
        ts_c, _ = _seg_tans_r19(starts[i], segs[i])
        ang_ana = math.degrees(math.acos(float(np.clip(np.dot(tb_p, ts_c), -1.0, 1.0))))
        p_back = _point_at_arc_dist_r19(starts[prev_i], segs[prev_i], lever_pt, from_start=False)
        p_fwd = _point_at_arc_dist_r19(starts[i], segs[i], lever_pt, from_start=True)
        v_b = _unit2_r19(p_back - starts[i])
        v_f = _unit2_r19(p_fwd - starts[i])
        ang_ch = math.degrees(math.acos(float(np.clip(np.dot(v_b, v_f), -1.0, 1.0))))
        junc_angles.append((min(ang_ana, ang_ch), ang_ana, ang_ch, i))

    # 2) On pure smooth curved loops (e.g. circles/ovals/pinholes) where an existing G1 junction is already >= 175 deg
    #    analytical and >= 160 deg chordal, rotate there cleanly without adding extra segments.
    best_j = max(junc_angles, key=lambda t: (t[0], t[1]))
    if best_j[1] >= 175.0 and best_j[2] >= 160.0:
        ji = best_j[3]
        return starts[ji].copy(), segs[ji:] + segs[:ji]

    # 3) Otherwise split the longest straight/low-curvature cubic C segment >= 0.80 mm at t=0.5 (exact 180.0 deg C-inf seam!)
    best_c_idx = -1
    best_c_score = -1.0
    best_c_split = None
    for i in range(n):
        if segs[i][0] != "C" or lens[i] < min_split_pt:
            continue
        p0 = starts[i]
        _, p1, p2, p3 = segs[i]
        (q0, r0, s), (r1, q2) = _de_casteljau_half_r19(p0, p1, p2, p3)
        if float(np.linalg.norm(s - r0)) < min_handle_pt or float(np.linalg.norm(r1 - s)) < min_handle_pt:
            continue
        l1 = _seg_arc_len_r19(p0, ("C", q0, r0, s))
        l2 = _seg_arc_len_r19(s, ("C", r1, q2, p3))
        if l1 < min_half_pt or l2 < min_half_pt:
            continue
        chord = float(np.linalg.norm(p3 - p0))
        straightness = chord / max(lens[i], 1e-6)
        score = lens[i] * (straightness * straightness)
        if score > best_c_score:
            best_c_score = score
            best_c_idx = i
            best_c_split = (q0, r0, s, r1, q2, p3)
    if best_c_idx >= 0 and best_c_split is not None:
        q0, r0, s, r1, q2, p3 = best_c_split
        rotated = [("C", r1, q2, p3)] + segs[best_c_idx + 1 :] + segs[:best_c_idx] + [("C", q0, r0, s)]
        return s, rotated

    # 4) Fallback for compact rings: existing >= 150 deg junction, else split any >= 0.52 mm segment, else max-angle vertex
    if best_j[0] >= 150.0:
        ji = best_j[3]
        return starts[ji].copy(), segs[ji:] + segs[:ji]
    min_fb_pt = 0.52 * PT_PER_MM
    best_fb_l = max(
        ((lens[i], i) for i in range(n) if segs[i][0] == "L" and lens[i] >= min_fb_pt),
        default=(0.0, -1),
    )
    if best_fb_l[1] >= 0:
        i = best_fb_l[1]
        mid = 0.5 * (starts[i] + segs[i][1])
        return mid, [("L", segs[i][1])] + segs[i + 1 :] + segs[:i] + [("L", mid)]
    best_fb_c = max(
        ((lens[i], i) for i in range(n) if segs[i][0] == "C" and lens[i] >= min_fb_pt),
        default=(0.0, -1),
    )
    if best_fb_c[1] >= 0:
        i = best_fb_c[1]
        p0 = starts[i]
        _, p1, p2, p3 = segs[i]
        (q0, r0, s), (r1, q2) = _de_casteljau_half_r19(p0, p1, p2, p3)
        if (
            float(np.linalg.norm(s - r0)) > 1e-3
            and float(np.linalg.norm(r1 - s)) > 1e-3
            and _seg_arc_len_r19(p0, ("C", q0, r0, s)) >= 0.26 * PT_PER_MM
            and _seg_arc_len_r19(s, ("C", r1, q2, p3)) >= 0.26 * PT_PER_MM
        ):
            return s, [("C", r1, q2, p3)] + segs[i + 1 :] + segs[:i] + [("C", q0, r0, s)]
    ji = best_j[3]
    return starts[ji].copy(), segs[ji:] + segs[:ji]


def _is_exempt_registration_pinhole_pt(hole_poly_pt: Polygon, outer_bounds_pt) -> bool:
    """Return True if a pt-space interior hole matches an intentional circular registration pinhole near a frame corner."""
    area_mm2 = float(hole_poly_pt.area) * (MM_PER_PT * MM_PER_PT)
    if not (_PINHOLE_MIN_AREA_MM2 <= area_mm2 <= _PINHOLE_MAX_AREA_MM2):
        return False
    perim_pt = float(hole_poly_pt.length)
    if perim_pt <= 1e-6:
        return False
    circ = (4.0 * math.pi * float(hole_poly_pt.area)) / (perim_pt * perim_pt)
    if circ < _PINHOLE_MIN_CIRC:
        return False
    hx0, hy0, hx1, hy1 = hole_poly_pt.bounds
    bw_mm = (hx1 - hx0) * MM_PER_PT
    bh_mm = (hy1 - hy0) * MM_PER_PT
    if min(bw_mm, bh_mm) < _PINHOLE_MIN_DIAM_MM or max(bw_mm, bh_mm) > _PINHOLE_MAX_DIAM_MM:
        return False
    cx_mm = float(hole_poly_pt.centroid.x) * MM_PER_PT
    cy_mm = float(hole_poly_pt.centroid.y) * MM_PER_PT
    minx, miny, maxx, maxy = (v * MM_PER_PT for v in outer_bounds_pt)
    d_corner_mm = min(
        math.hypot(cx_mm - kx, cy_mm - ky)
        for kx, ky in ((minx, miny), (maxx, miny), (minx, maxy), (maxx, maxy))
    )
    if d_corner_mm > _PINHOLE_MAX_CORNER_DIST_MM:
        return False
    return not hole_poly_pt.buffer(-0.5 * _CONFETTI_MIN_INSCRIBED_MM * PT_PER_MM).is_empty


def _classify_interior_hole_pt(hole_poly_pt: Polygon, outer_bounds_pt):
    """Return (keep: bool, is_pinhole: bool, is_borderline: bool) for a pt-space interior hole polygon."""
    if hole_poly_pt.is_empty:
        return False, False, False
    if _is_exempt_registration_pinhole_pt(hole_poly_pt, outer_bounds_pt):
        return True, True, False
    area_mm2 = float(hole_poly_pt.area) * (MM_PER_PT * MM_PER_PT)
    if area_mm2 < _CONFETTI_MIN_HOLE_AREA_MM2:
        return False, False, False
    if hole_poly_pt.buffer(-0.5 * _CONFETTI_MIN_INSCRIBED_MM * PT_PER_MM).is_empty:
        return False, False, False
    is_borderline = (area_mm2 < 3.80) or hole_poly_pt.buffer(-0.50 * PT_PER_MM).is_empty
    return True, False, is_borderline


def _fitted_ring_passes_confetti_gate_pt(p_start_r: np.ndarray, fitted_segs_rounded: list) -> bool:
    """Verify a borderline post-fit non-pinhole interior ring still satisfies area >= 3.0 mm^2 and width >= 0.80 mm."""
    if not fitted_segs_rounded:
        return False
    dense = _sample_fitted_segs_dense(p_start_r, fitted_segs_rounded, step_pt=0.60)
    if len(dense) < 3:
        return False
    try:
        hp = Polygon(dense * MM_PER_PT)
        if not hp.is_valid:
            hp = hp.buffer(0)
        if hp.is_empty:
            return False
        if float(hp.area) < _CONFETTI_MIN_HOLE_AREA_MM2:
            return False
        return not hp.buffer(-0.5 * _CONFETTI_MIN_INSCRIBED_MM).is_empty
    except Exception:
        return False


def fit_ring_to_spline_d_v3(
    coords,
    max_err_pt=0.35,
    corner_deg=32.0,
    window_mm=0.70,
    presmooth_raster=True,
    verify_hausdorff=False,
    return_sampled_check=False,
    clamp_bounds_pt=None,
):
    """Fit polygon ring to cubic Beziers with sharp corner preservation and flat mid-edge M..Z seam relocation."""
    pts = np.asarray(coords, dtype=float)
    if len(pts) >= 2 and np.linalg.norm(pts[0] - pts[-1]) < 1e-6:
        pts = pts[:-1]
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > 0.02:
            keep.append(i)
    pts = pts[keep]
    n = len(pts)
    if n < 3:
        return ("", 0, 0, 0, 0.0, False) if return_sampled_check else ("", 0, 0, 0, 0.0)

    # Fix v2 silent clamp; avoid false 32-deg pixel-staircase corner pinning on dense raster rings
    window_pt = max(1.5, float(window_mm) * PT_PER_MM)
    smooth_budget = min(0.18, max_err_pt * 0.45) if presmooth_raster else 0.0
    detect_pts = pts
    eff_corner_deg = float(corner_deg)
    eff_window_pt = window_pt
    if presmooth_raster and n >= 8:
        ring_steps = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
        if float(np.median(ring_steps)) <= 1.4:
            # Cyclic bounded smoothing removes 1px staircase jitter before macro-corner detection
            pad_k = min(6, n // 2)
            ext = np.vstack([pts[-pad_k:], pts, pts[:pad_k]])
            ext_sm = _bounded_smooth_chain(ext, max_disp_pt=smooth_budget, n_iters=3)
            detect_pts = ext_sm[pad_k : pad_k + n]
            eff_corner_deg = max(eff_corner_deg, 42.0)
            eff_window_pt = max(window_pt, 2.8)
    corners = _detect_macro_corners_arclength(detect_pts, corner_deg=eff_corner_deg, window_pt=eff_window_pt)
    c0 = corners[0]
    raw_start = pts[c0].copy()
    raw_segs = []

    for ci in range(len(corners)):
        a = corners[ci]
        b = corners[(ci + 1) % len(corners)]
        if b > a:
            raw_chain = pts[a : b + 1]
        elif b < a:
            raw_chain = np.vstack([pts[a:], pts[: b + 1]])
        else:
            raw_chain = np.vstack([pts[a:], pts[: a + 1]])

        chain = raw_chain
        eff_tol = max_err_pt

        if len(chain) <= 2:
            segs = _chain_to_lines(chain)
        else:
            t_left = _endpoint_tangent(chain, from_start=True, window_pt=min(2.0, window_pt * 0.6))
            t_right = _endpoint_tangent(chain, from_start=False, window_pt=min(2.0, window_pt * 0.6))
            segs = _fit_cubic_recursive_v2(chain, t_left, t_right, eff_tol, depth=0, max_depth=10)

        for seg in segs:
            if seg[0] == "L":
                if float(np.linalg.norm(seg[2] - seg[1])) > 1e-4:
                    raw_segs.append(("L", np.asarray(seg[2], dtype=float)))
            else:
                raw_segs.append((
                    "C",
                    np.asarray(seg[2], dtype=float),
                    np.asarray(seg[3], dtype=float),
                    np.asarray(seg[4], dtype=float),
                ))

    if not raw_segs:
        return ("", 0, 0, 0, 0.0, False) if return_sampled_check else ("", 0, 0, 0, 0.0)

    # Keep outer-shell coordinates non-negative (prevents negative-coordinate viewBox violations without flattening curves)
    if clamp_bounds_pt is not None:
        raw_start = np.array([max(0.0, float(raw_start[0])), max(0.0, float(raw_start[1]))], dtype=float)
        clamped_r = []
        for seg in raw_segs:
            if seg[0] == "L":
                p1 = seg[1]
                clamped_r.append(("L", np.array([max(0.0, float(p1[0])), max(0.0, float(p1[1]))], dtype=float)))
            else:
                _, p1, p2, p3 = seg
                clamped_r.append((
                    "C",
                    np.array([max(0.0, float(p1[0])), max(0.0, float(p1[1]))], dtype=float),
                    np.array([max(0.0, float(p2[0])), max(0.0, float(p2[1]))], dtype=float),
                    np.array([max(0.0, float(p3[0])), max(0.0, float(p3[1]))], dtype=float),
                ))
        raw_segs = clamped_r

    # Relocate closed ring M..Z seam to midpoint of longest straight/low-curvature segment (never < 90 deg corner!)
    reloc_start, reloc_segs = _relocate_closed_ring_seam_pt(raw_start, raw_segs)
    p_start = np.round(reloc_start, 2)
    out = [f"M {p_start[0]:.2f} {p_start[1]:.2f}"]
    n_c = 0
    n_l = 0
    all_fitted_segs_rounded = []
    cur_pt = p_start.copy()
    need_rounded_segs = bool(verify_hausdorff or return_sampled_check)
    last_idx = len(reloc_segs) - 1

    for si, seg in enumerate(reloc_segs):
        if seg[0] == "L":
            p_end = p_start.copy() if si == last_idx else np.round(seg[1], 2)
            out.append(f"L {p_end[0]:.2f} {p_end[1]:.2f}")
            n_l += 1
            if need_rounded_segs:
                all_fitted_segs_rounded.append(("L", cur_pt.copy(), p_end.copy()))
            cur_pt = p_end
        else:
            p1r = np.round(seg[1], 2)
            p2r = np.round(seg[2], 2)
            p3r = p_start.copy() if si == last_idx else np.round(seg[3], 2)
            out.append(
                f"C {p1r[0]:.2f} {p1r[1]:.2f} {p2r[0]:.2f} {p2r[1]:.2f} {p3r[0]:.2f} {p3r[1]:.2f}"
            )
            n_c += 1
            if need_rounded_segs:
                all_fitted_segs_rounded.append(("C", cur_pt.copy(), p1r.copy(), p2r.copy(), p3r.copy()))
            cur_pt = p3r

    out.append("Z")
    max_h = 0.0
    if verify_hausdorff and all_fitted_segs_rounded:
        raw_closed = np.vstack([pts[c0:], pts[: c0 + 1]])
        p_fit_dense = _sample_fitted_segs_dense(p_start, all_fitted_segs_rounded, step_pt=0.45)
        max_h = compute_bidirectional_hausdorff_pt(raw_closed, p_fit_dense)
    d_out = " ".join(out)
    if return_sampled_check:
        passes_confetti = _fitted_ring_passes_confetti_gate_pt(p_start, all_fitted_segs_rounded)
        return d_out, n_c + n_l, n_c, n_l, max_h, passes_confetti
    return d_out, n_c + n_l, n_c, n_l, max_h


def geom_to_opposite_winding_spline_d_v3(
    geom,
    max_err_pt=0.35,
    corner_deg=32.0,
    window_mm=0.70,
    presmooth_raster=True,
    verify_hausdorff=True,
):
    """Convert Shapely Polygon/MultiPolygon to opposite-winding SVG path string (inner holes first, outer shell last)."""
    if geom is None or geom.is_empty:
        return "", 0, 0, 0, 0, 0.0
    geom_o = orient_geom_opposite_winding(geom)
    polys = [geom_o] if isinstance(geom_o, Polygon) else [g for g in geom_o.geoms if isinstance(g, Polygon)]
    # Emit smaller/nested island polygons before larger enclosing polygons
    polys = sorted((p for p in polys if not p.is_empty and p.area >= 0.25), key=lambda p: float(p.area))
    parts = []
    n_sub = n_cmds = n_c_tot = n_l_tot = 0
    worst_h = 0.0
    for p in polys:
        outer_bounds_pt = p.bounds
        valid_interiors = []
        for interior in p.interiors:
            try:
                hp = Polygon(interior)
                if not hp.is_valid:
                    hp = hp.buffer(0)
                if hp.is_empty:
                    continue
                if hp.geom_type != "Polygon":
                    hp_parts = [g for g in getattr(hp, "geoms", ()) if g.geom_type == "Polygon" and not g.is_empty]
                    if not hp_parts:
                        continue
                    hp = max(hp_parts, key=lambda g: g.area)
            except Exception:
                continue
            keep_h, is_pin, is_borderline = _classify_interior_hole_pt(hp, outer_bounds_pt)
            if not keep_h:
                continue
            c = hp.centroid
            valid_interiors.append((float(hp.area), float(c.x), float(c.y), interior, is_pin, is_borderline))

        # 1) Emit EVERY surviving interior hole FIRST (sorted smallest-to-largest) while sheet has full mat grip
        valid_interiors.sort(key=lambda item: (item[0], item[1], item[2]))
        for _area, _cx, _cy, interior, is_pin, is_borderline in valid_interiors:
            if is_borderline and not is_pin:
                d_int, ci_tot, nci, nli, h_i, post_ok = fit_ring_to_spline_d_v3(
                    list(interior.coords),
                    max_err_pt=max_err_pt,
                    corner_deg=corner_deg,
                    window_mm=window_mm,
                    presmooth_raster=presmooth_raster,
                    verify_hausdorff=verify_hausdorff,
                    return_sampled_check=True,
                )
                if not post_ok:
                    continue
            else:
                d_int, ci_tot, nci, nli, h_i = fit_ring_to_spline_d_v3(
                    list(interior.coords),
                    max_err_pt=max_err_pt,
                    corner_deg=corner_deg,
                    window_mm=window_mm,
                    presmooth_raster=presmooth_raster,
                    verify_hausdorff=verify_hausdorff,
                )
            if d_int:
                parts.append(d_int)
                n_sub += 1
                n_cmds += ci_tot
                n_c_tot += nci
                n_l_tot += nli
                worst_h = max(worst_h, h_i)

        # 2) Emit enclosing outer perimeter LAST (preserving exact opposite winding for fill-rule="nonzero")
        d_ext, c_tot, nc, nl, h_e = fit_ring_to_spline_d_v3(
            list(p.exterior.coords),
            max_err_pt=max_err_pt,
            corner_deg=corner_deg,
            window_mm=window_mm,
            presmooth_raster=presmooth_raster,
            verify_hausdorff=verify_hausdorff,
            clamp_bounds_pt=outer_bounds_pt,
        )
        if d_ext:
            parts.append(d_ext)
            n_sub += 1
            n_cmds += c_tot
            n_c_tot += nc
            n_l_tot += nl
            worst_h = max(worst_h, h_e)
    return " ".join(parts), n_sub, n_cmds, n_c_tot, n_l_tot, worst_h


# ===========================================================================
# 2. TIP-EXCLUDED INTERIOR-ONLY NECK REPAIR & SILHOUETTE-LOCKED CONDITIONING
# ===========================================================================
def repair_interior_necks_v8(
    mask_bool,
    px_per_mm,
    target_min_mm=0.98,
    clip_mask=None,
    max_iters=6,
    tip_radius_mm=0.45,
):
    """
    Repair ONLY interior skeleton necks (deg >= 2, excluding tip endpoints and a tip_radius_mm
    zone around every deg <= 1 endpoint) so sharp tips, serifs, petals, and spires stay crisp.
    """
    m = mask_bool.astype(bool).copy()
    if not np.any(m):
        return m
    r_fix = max(1, int(math.ceil(0.54 * target_min_mm * px_per_mm)))
    k_fix = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_fix + 1, 2 * r_fix + 1))
    r_tip = max(2, int(round(tip_radius_mm * px_per_mm)))
    k_tip = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_tip + 1, 2 * r_tip + 1))
    max_it = max(10, int(math.ceil(1.6 * px_per_mm)) + 2)

    for _ in range(max_iters):
        w_map = edt_diameter_mm(m, px_per_mm, ridge_snap=False)
        skel = _zhang_suen_thinning(m, max_iters=max_it)
        if not np.any(skel):
            break
        deg = ndimage.convolve(skel.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), mode="constant") - 1
        endpoints = skel & (deg <= 1)
        tip_zone = cv2.dilate(endpoints.astype(np.uint8), k_tip).astype(bool) if np.any(endpoints) else np.zeros_like(skel)
        thin_skel = skel & (deg >= 2) & (~tip_zone) & (w_map < target_min_mm)
        if not np.any(thin_skel):
            break
        patch = cv2.dilate(thin_skel.astype(np.uint8), k_fix).astype(bool)
        if clip_mask is not None:
            patch &= clip_mask
        nxt = m | patch
        if np.array_equal(nxt, m):
            break
        m = nxt
    return m


def silhouette_locked_cuttable_mask(
    mask_bool,
    px_per_mm,
    min_feature_mm=1.00,
    min_area_mm2=2.8,
    text_mask=None,
    pinhole_mm2=1.50,
    text_pinhole_mm2=0.50,
):
    """
    Silhouette-locked conditioning:
      - ZERO global MORPH_OPEN or MORPH_CLOSE (preserves exact outer/object silhouettes).
      - Micro-pinhole fill ONLY (<= text_pinhole_mm2 inside OCR text zones so 'e'/'a' counters
        survive; <= pinhole_mm2 outside so Tiger 10 mm leaf pockets survive).
      - Prune sub-kerf detached crumbs via prune_sub_kerf_components_v6.
    """
    m = mask_bool.astype(bool).copy()
    if not np.any(m):
        return m

    # Fill ONLY enclosed background holes <= pinhole threshold (never touching border-connected bg)
    inv = (~m).astype(np.uint8)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if n_lbl > 1:
        H, W = m.shape
        border_labels = set(np.unique(lbl[0, :])) | set(np.unique(lbl[H - 1, :])) | set(np.unique(lbl[:, 0])) | set(np.unique(lbl[:, W - 1]))
        px_per_mm2 = float(px_per_mm) ** 2
        for lid in range(1, n_lbl):
            if lid in border_labels:
                continue
            area_mm2 = float(stats[lid, cv2.CC_STAT_AREA]) / max(px_per_mm2, 1e-6)
            hole_m = (lbl == lid)
            limit = text_pinhole_mm2 if (text_mask is not None and np.any(hole_m & text_mask)) else pinhole_mm2
            if area_mm2 <= limit:
                m[hole_m] = True

    return prune_sub_kerf_components_v6(
        m,
        px_per_mm,
        min_area_mm2=max(2.0, float(min_area_mm2)),
        min_width_mm=max(0.84, float(min_feature_mm) * 0.72),
    )


# ===========================================================================
# 3. EMBEDDED HERSHEY ROMAN SIMPLEX SINGLE-LINE VECTOR FONT (ASCII 32..126)
# ===========================================================================
# Standard Hershey Roman Simplex coordinates normalized to cap-height=21 (y: -9..12, baseline at y=0, cap top y=12)
# Format: (advance_width, [polyline_1, polyline_2, ...]) where each polyline is [(x, y), ...]
_HERSHEY_SIMPLEX = {
    " ": (16, []),
    "!": (10, [[(5, 12), (5, -2)], [(5, -7), (4, -8), (5, -9), (6, -8), (5, -7)]]),
    '"': (16, [[(4, 12), (4, 5)], [(10, 12), (10, 5)]]),
    "#": (21, [[(11, 16), (4, -16)], [(17, 16), (10, -16)], [(4, 3), (18, 3)], [(3, -3), (17, -3)]]),
    "$": (20, [[(8, 16), (8, -13)], [(12, 16), (12, -13)], [(17, 9), (15, 11), (12, 12), (8, 12), (5, 11), (3, 9), (3, 7), (4, 5), (5, 4), (7, 3), (13, 1), (15, 0), (16, -1), (17, -3), (17, -6), (15, -8), (12, -9), (8, -9), (5, -8), (3, -6)]]),
    "%": (24, [[(21, 12), (3, -9)], [(8, 12), (10, 10), (10, 8), (9, 6), (7, 5), (5, 5), (3, 7), (3, 9), (4, 11), (6, 12), (8, 12), (10, 11), (13, 10), (16, 10), (19, 11), (21, 12)], [(17, -2), (15, -3), (14, -5), (14, -7), (16, -9), (18, -9), (20, -8), (21, -6), (21, -4), (19, -2), (17, -2)]]),
    "&": (26, [[(23, 3), (23, 4), (22, 5), (21, 5), (20, 4), (19, 2), (17, -3), (15, -6), (13, -8), (11, -9), (7, -9), (5, -8), (4, -7), (3, -5), (3, -3), (4, -1), (5, 0), (12, 4), (13, 5), (14, 7), (14, 9), (13, 11), (11, 12), (9, 11), (8, 9), (8, 7), (9, 4), (11, 1), (16, -6), (18, -8), (20, -9), (22, -9), (23, -8), (23, -7)]]),
    "'": (10, [[(5, 12), (4, 11), (5, 10), (6, 11), (6, 13), (4, 15)]]),
    "(": (14, [[(11, 16), (9, 14), (7, 11), (5, 7), (4, 2), (4, -2), (5, -7), (7, -11), (9, -14), (11, -16)]]),
    ")": (14, [[(3, 16), (5, 14), (7, 11), (9, 7), (10, 2), (10, -2), (9, -7), (7, -11), (5, -14), (3, -16)]]),
    "*": (16, [[(8, 12), (8, 0)], [(3, 9), (13, 3)], [(13, 9), (3, 3)]]),
    "+": (26, [[(13, 9), (13, -9)], [(4, 0), (22, 0)]]),
    ",": (10, [[(6, -8), (5, -7), (4, -8), (5, -9), (6, -8), (6, -6), (4, -4)]]),
    "-": (26, [[(4, 0), (22, 0)]]),
    ".": (10, [[(5, -7), (4, -8), (5, -9), (6, -8), (5, -7)]]),
    "/": (22, [[(20, 16), (2, -16)]]),
    "0": (20, [[(9, 12), (6, 11), (4, 8), (3, 3), (3, 0), (4, -5), (6, -8), (9, -9), (11, -9), (14, -8), (16, -5), (17, 0), (17, 3), (16, 8), (14, 11), (11, 12), (9, 12)]]),
    "1": (20, [[(6, 8), (8, 9), (11, 12), (11, -9)]]),
    "2": (20, [[(4, 7), (4, 8), (5, 10), (6, 11), (8, 12), (12, 12), (14, 11), (15, 10), (16, 8), (16, 6), (15, 4), (13, 1), (3, -9), (17, -9)]]),
    "3": (20, [[(5, 12), (16, 12), (10, 4), (13, 4), (15, 3), (16, 2), (17, -1), (17, -3), (16, -6), (14, -8), (11, -9), (8, -9), (5, -8), (4, -7), (3, -5)]]),
    "4": (20, [[(13, 12), (3, -2), (18, -2)], [(13, 12), (13, -9)]]),
    "5": (20, [[(15, 12), (5, 12), (4, 3), (5, 4), (8, 5), (11, 5), (14, 4), (16, 2), (17, -1), (17, -3), (16, -6), (14, -8), (11, -9), (8, -9), (5, -8), (4, -7), (3, -5)]]),
    "6": (20, [[(16, 9), (15, 11), (12, 12), (10, 12), (7, 11), (5, 8), (4, 3), (4, -2), (5, -6), (7, -8), (10, -9), (11, -9), (14, -8), (16, -6), (17, -3), (17, -2), (16, 1), (14, 3), (11, 4), (10, 4), (7, 3), (5, 1), (4, -2)]]),
    "7": (20, [[(17, 12), (7, -9)], [(3, 12), (17, 12)]]),
    "8": (20, [[(8, 12), (5, 11), (4, 9), (4, 7), (5, 5), (7, 4), (11, 3), (14, 2), (16, 0), (17, -2), (17, -5), (16, -7), (15, -8), (12, -9), (8, -9), (5, -8), (4, -7), (3, -5), (3, -2), (4, 0), (6, 2), (9, 3), (13, 4), (15, 5), (16, 7), (16, 9), (15, 11), (12, 12), (8, 12)]]),
    "9": (20, [[(16, 5), (15, 2), (13, 0), (10, -1), (9, -1), (6, 0), (4, 2), (3, 5), (3, 6), (4, 9), (6, 11), (9, 12), (10, 12), (13, 11), (15, 9), (16, 5), (16, 0), (15, -5), (13, -8), (10, -9), (8, -9), (5, -8), (4, -6)]]),
    ":": (10, [[(5, 5), (4, 4), (5, 3), (6, 4), (5, 5)], [(5, -7), (4, -8), (5, -9), (6, -8), (5, -7)]]),
    ";": (10, [[(5, 5), (4, 4), (5, 3), (6, 4), (5, 5)], [(6, -8), (5, -7), (4, -8), (5, -9), (6, -8), (6, -6), (4, -4)]]),
    "<": (24, [[(20, 9), (4, 0), (20, -9)]]),
    "=": (26, [[(4, 3), (22, 3)], [(4, -3), (22, -3)]]),
    ">": (24, [[(4, 9), (20, 0), (4, -9)]]),
    "?": (18, [[(3, 7), (3, 8), (4, 10), (5, 11), (7, 12), (11, 12), (13, 11), (14, 10), (15, 8), (15, 6), (14, 4), (13, 3), (9, 1), (9, -2)], [(9, -7), (8, -8), (9, -9), (10, -8), (9, -7)]]),
    "@": (27, [[(18, 4), (17, 6), (15, 7), (12, 7), (10, 6), (9, 5), (8, 2), (8, -1), (9, -3), (11, -4), (14, -4), (16, -3), (17, -1)], [(12, 7), (10, 5), (9, 2), (9, -1), (10, -3), (11, -4)], [(18, 7), (17, -1), (17, -3), (19, -4), (21, -4), (23, -2), (24, 1), (24, 3), (23, 6), (22, 8), (20, 10), (18, 11), (15, 12), (12, 12), (9, 11), (7, 10), (5, 8), (4, 6), (3, 3), (3, 0), (4, -3), (5, -5), (7, -7), (9, -8), (12, -9), (15, -9), (18, -8), (20, -7), (21, -6)]]),
    "A": (18, [[(9, 12), (1, -9)], [(9, 12), (17, -9)], [(4, -2), (14, -2)]]),
    "B": (21, [[(4, 12), (4, -9)], [(4, 12), (13, 12), (16, 11), (17, 10), (18, 8), (18, 6), (17, 4), (16, 3), (13, 2), (4, 2)], [(13, 2), (16, 1), (17, 0), (18, -2), (18, -5), (17, -7), (16, -8), (13, -9), (4, -9)]]),
    "C": (21, [[(18, 7), (17, 9), (15, 11), (13, 12), (9, 12), (7, 11), (5, 9), (4, 7), (3, 4), (3, -1), (4, -4), (5, -6), (7, -8), (9, -9), (13, -9), (15, -8), (17, -6), (18, -4)]]),
    "D": (21, [[(4, 12), (4, -9)], [(4, 12), (11, 12), (14, 11), (16, 9), (17, 7), (18, 4), (18, -1), (17, -4), (16, -6), (14, -8), (11, -9), (4, -9)]]),
    "E": (19, [[(4, 12), (4, -9)], [(4, 12), (17, 12)], [(4, 2), (12, 2)], [(4, -9), (17, -9)]]),
    "F": (18, [[(4, 12), (4, -9)], [(4, 12), (17, 12)], [(4, 2), (12, 2)]]),
    "G": (21, [[(18, 7), (17, 9), (15, 11), (13, 12), (9, 12), (7, 11), (5, 9), (4, 7), (3, 4), (3, -1), (4, -4), (5, -6), (7, -8), (9, -9), (13, -9), (15, -8), (17, -6), (18, -4), (18, -1)], [(13, -1), (18, -1)]]),
    "H": (22, [[(4, 12), (4, -9)], [(18, 12), (18, -9)], [(4, 2), (18, 2)]]),
    "I": (8, [[(4, 12), (4, -9)]]),
    "J": (16, [[(12, 12), (12, -4), (11, -7), (10, -8), (8, -9), (6, -9), (4, -8), (3, -7), (2, -4), (2, -2)]]),
    "K": (21, [[(4, 12), (4, -9)], [(18, 12), (4, -2)], [(9, 3), (18, -9)]]),
    "L": (17, [[(4, 12), (4, -9)], [(4, -9), (16, -9)]]),
    "M": (24, [[(4, 12), (4, -9)], [(4, 12), (12, -9)], [(20, 12), (12, -9)], [(20, 12), (20, -9)]]),
    "N": (22, [[(4, 12), (4, -9)], [(4, 12), (18, -9)], [(18, 12), (18, -9)]]),
    "O": (22, [[(9, 12), (7, 11), (5, 9), (4, 7), (3, 4), (3, -1), (4, -4), (5, -6), (7, -8), (9, -9), (13, -9), (15, -8), (17, -6), (18, -4), (19, -1), (19, 4), (18, 7), (17, 9), (15, 11), (13, 12), (9, 12)]]),
    "P": (21, [[(4, 12), (4, -9)], [(4, 12), (13, 12), (16, 11), (17, 10), (18, 8), (18, 5), (17, 3), (16, 2), (13, 1), (4, 1)]]),
    "Q": (22, [[(9, 12), (7, 11), (5, 9), (4, 7), (3, 4), (3, -1), (4, -4), (5, -6), (7, -8), (9, -9), (13, -9), (15, -8), (17, -6), (18, -4), (19, -1), (19, 4), (18, 7), (17, 9), (15, 11), (13, 12), (9, 12)], [(12, -5), (18, -11)]]),
    "R": (21, [[(4, 12), (4, -9)], [(4, 12), (13, 12), (16, 11), (17, 10), (18, 8), (18, 6), (17, 4), (16, 3), (13, 2), (4, 2)], [(11, 2), (18, -9)]]),
    "S": (20, [[(17, 9), (15, 11), (12, 12), (8, 12), (5, 11), (3, 9), (3, 7), (4, 5), (5, 4), (7, 3), (13, 1), (15, 0), (16, -1), (17, -3), (17, -6), (15, -8), (12, -9), (8, -9), (5, -8), (3, -6)]]),
    "T": (16, [[(8, 12), (8, -9)], [(1, 12), (15, 12)]]),
    "U": (22, [[(4, 12), (4, -3), (5, -6), (7, -8), (10, -9), (12, -9), (15, -8), (17, -6), (18, -3), (18, 12)]]),
    "V": (18, [[(1, 12), (9, -9)], [(17, 12), (9, -9)]]),
    "W": (24, [[(2, 12), (7, -9)], [(12, 12), (7, -9)], [(12, 12), (17, -9)], [(22, 12), (17, -9)]]),
    "X": (20, [[(3, 12), (17, -9)], [(17, 12), (3, -9)]]),
    "Y": (18, [[(1, 12), (9, 2), (9, -9)], [(17, 12), (9, 2)]]),
    "Z": (20, [[(17, 12), (3, -9)], [(3, 12), (17, 12)], [(3, -9), (17, -9)]]),
    "[": (14, [[(4, 16), (4, -16)], [(5, 16), (5, -16)], [(4, 16), (11, 16)], [(4, -16), (11, -16)]]),
    "\\": (14, [[(2, 16), (12, -16)]]),
    "]": (14, [[(9, 16), (9, -16)], [(10, 16), (10, -16)], [(3, 16), (10, 16)], [(3, -16), (10, -16)]]),
    "^": (16, [[(8, 14), (3, 6)], [(8, 14), (13, 6)]]),
    "_": (16, [[(0, -14), (16, -14)]]),
    "`": (10, [[(6, 12), (5, 11), (4, 12), (5, 13), (6, 12), (6, 10), (4, 8)]]),
    "a": (19, [[(15, 5), (15, -9)], [(15, 2), (13, 4), (11, 5), (8, 5), (6, 4), (4, 2), (3, -1), (3, -3), (4, -6), (6, -8), (8, -9), (11, -9), (13, -8), (15, -6)]]),
    "b": (19, [[(4, 12), (4, -9)], [(4, 2), (6, 4), (8, 5), (11, 5), (13, 4), (15, 2), (16, -1), (16, -3), (15, -6), (13, -8), (11, -9), (8, -9), (6, -8), (4, -6)]]),
    "c": (18, [[(15, 2), (13, 4), (11, 5), (8, 5), (6, 4), (4, 2), (3, -1), (3, -3), (4, -6), (6, -8), (8, -9), (11, -9), (13, -8), (15, -6)]]),
    "d": (19, [[(15, 12), (15, -9)], [(15, 2), (13, 4), (11, 5), (8, 5), (6, 4), (4, 2), (3, -1), (3, -3), (4, -6), (6, -8), (8, -9), (11, -9), (13, -8), (15, -6)]]),
    "e": (18, [[(3, -1), (15, -1), (15, 1), (14, 3), (13, 4), (11, 5), (8, 5), (6, 4), (4, 2), (3, -1), (3, -3), (4, -6), (6, -8), (8, -9), (11, -9), (13, -8), (15, -6)]]),
    "f": (12, [[(10, 12), (8, 12), (6, 11), (5, 8), (5, -9)], [(2, 5), (9, 5)]]),
    "g": (19, [[(15, 5), (15, -11), (14, -14), (13, -15), (11, -16), (8, -16), (6, -15)], [(15, 2), (13, 4), (11, 5), (8, 5), (6, 4), (4, 2), (3, -1), (3, -3), (4, -6), (6, -8), (8, -9), (11, -9), (13, -8), (15, -6)]]),
    "h": (19, [[(4, 12), (4, -9)], [(4, 1), (7, 4), (9, 5), (12, 5), (14, 4), (15, 1), (15, -9)]]),
    "i": (8, [[(3, 12), (4, 11), (5, 12), (4, 13), (3, 12)], [(4, 5), (4, -9)]]),
    "j": (10, [[(5, 12), (6, 11), (7, 12), (6, 13), (5, 12)], [(6, 5), (6, -12), (5, -15), (3, -16), (1, -16)]]),
    "k": (17, [[(4, 12), (4, -9)], [(14, 5), (4, -5)], [(8, -1), (15, -9)]]),
    "l": (8, [[(4, 12), (4, -9)]]),
    "m": (30, [[(4, 5), (4, -9)], [(4, 1), (7, 4), (9, 5), (12, 5), (14, 4), (15, 1), (15, -9)], [(15, 1), (18, 4), (20, 5), (23, 5), (25, 4), (26, 1), (26, -9)]]),
    "n": (19, [[(4, 5), (4, -9)], [(4, 1), (7, 4), (9, 5), (12, 5), (14, 4), (15, 1), (15, -9)]]),
    "o": (19, [[(8, 5), (6, 4), (4, 2), (3, -1), (3, -3), (4, -6), (6, -8), (8, -9), (11, -9), (13, -8), (15, -6), (16, -3), (16, -1), (15, 2), (13, 4), (11, 5), (8, 5)]]),
    "p": (19, [[(4, 5), (4, -16)], [(4, 2), (6, 4), (8, 5), (11, 5), (13, 4), (15, 2), (16, -1), (16, -3), (15, -6), (13, -8), (11, -9), (8, -9), (6, -8), (4, -6)]]),
    "q": (19, [[(15, 5), (15, -16)], [(15, 2), (13, 4), (11, 5), (8, 5), (6, 4), (4, 2), (3, -1), (3, -3), (4, -6), (6, -8), (8, -9), (11, -9), (13, -8), (15, -6)]]),
    "r": (13, [[(4, 5), (4, -9)], [(4, -1), (5, 2), (7, 4), (9, 5), (12, 5)]]),
    "s": (17, [[(14, 2), (13, 4), (10, 5), (7, 5), (4, 4), (3, 2), (4, 0), (6, -1), (11, -2), (13, -3), (14, -5), (14, -6), (13, -8), (10, -9), (7, -9), (4, -8), (3, -6)]]),
    "t": (12, [[(5, 12), (5, -5), (6, -8), (8, -9), (10, -9)], [(2, 5), (9, 5)]]),
    "u": (19, [[(4, 5), (4, -5), (5, -8), (7, -9), (10, -9), (12, -8), (15, -5)], [(15, 5), (15, -9)]]),
    "v": (16, [[(2, 5), (8, -9)], [(14, 5), (8, -9)]]),
    "w": (22, [[(3, 5), (7, -9)], [(11, 5), (7, -9)], [(11, 5), (15, -9)], [(19, 5), (15, -9)]]),
    "x": (17, [[(3, 5), (14, -9)], [(14, 5), (3, -9)]]),
    "y": (16, [[(2, 5), (8, -9)], [(14, 5), (8, -9), (6, -13), (4, -15), (2, -16), (1, -16)]]),
    "z": (17, [[(14, 5), (3, -9)], [(3, 5), (14, 5)], [(3, -9), (14, -9)]]),
    "{": (14, [[(9, 16), (7, 15), (6, 14), (5, 12), (5, 10), (6, 8), (7, 7), (8, 5), (8, 3), (6, 1)], [(7, 15), (6, 13), (6, 11), (7, 9), (8, 8), (9, 6), (9, 4), (8, 2), (4, 0), (8, -2), (9, -4), (9, -6), (8, -8), (7, -9), (6, -11), (6, -13), (7, -15)], [(6, -1), (8, -3), (8, -5), (7, -7), (6, -8), (5, -10), (5, -12), (6, -14), (7, -15), (9, -16)]]),
    "|": (8, [[(4, 16), (4, -16)]]),
    "}": (14, [[(5, 16), (7, 15), (8, 14), (9, 12), (9, 10), (8, 8), (7, 7), (6, 5), (6, 3), (8, 1)], [(7, 15), (8, 13), (8, 11), (7, 9), (6, 8), (5, 6), (5, 4), (6, 2), (10, 0), (6, -2), (5, -4), (5, -6), (6, -8), (7, -9), (8, -11), (8, -13), (7, -15)], [(8, -1), (6, -3), (6, -5), (7, -7), (8, -8), (9, -10), (9, -12), (8, -14), (7, -15), (5, -16)]]),
    "~": (24, [[(3, 1), (3, 3), (4, 6), (6, 7), (8, 7), (10, 6), (14, 3), (16, 2), (18, 2), (20, 3), (21, 5)], [(3, 3), (4, 5), (6, 6), (8, 6), (10, 5), (14, 2), (16, 1), (18, 1), (20, 2), (21, 5), (21, 7)]]),
}


def hershey_text_to_polylines(
    text,
    x0_mm,
    y0_mm,
    box_w_mm,
    box_h_mm,
    arc_coeffs=None,
    kerning_scale=1.10,
    min_cap_h_mm=1.6,
):
    """
    Render text string into Hershey Roman Simplex single-stroke polylines in mm coordinates.
    arc_coeffs: optional (a, b, c) quadratic baseline dy(u) = a*u^2 + b*u + c where u in [0, 1]
                across [x0_mm, x0_mm + box_w_mm] and dy is in mm (relative to box center y).
    Returns list of Nx2 float32 arrays in mm.
    """
    s = str(text or "").strip()
    if not s:
        return []
    glyphs = [_HERSHEY_SIMPLEX.get(ch, _HERSHEY_SIMPLEX[" "]) for ch in s]
    raw_adv = sum(g[0] * kerning_scale for g in glyphs)
    if raw_adv <= 1e-3:
        return []

    # Hershey cap height is 21 units (y in [-9, +12]); scale to fit box_w_mm and box_h_mm cleanly
    cap_h_mm = max(min_cap_h_mm, box_h_mm * 0.72)
    scale_h = cap_h_mm / 21.0
    scale_w = (box_w_mm * 0.90) / raw_adv
    scale = min(scale_h, scale_w)
    if scale <= 1e-4:
        return []

    total_w_mm = raw_adv * scale
    cur_x = float(x0_mm) + 0.5 * (float(box_w_mm) - total_w_mm)
    base_y_center = float(y0_mm) + 0.5 * float(box_h_mm)
    # Center cap+descender vertically: mid of [-9, 12] is +1.5 in hershey Y (upwards),
    # so SVG baseline y = base_y_center + 1.5 * scale
    base_y = base_y_center + 1.5 * scale

    polylines = []
    for g_adv, g_strokes in glyphs:
        for stroke in g_strokes:
            pts = []
            for hx, hy in stroke:
                px = cur_x + hx * scale
                # Hershey Y is upward; SVG Y is downward
                py = base_y - hy * scale
                if arc_coeffs is not None and box_w_mm > 1e-3:
                    u = np.clip((px - x0_mm) / box_w_mm, 0.0, 1.0)
                    a, b, c = arc_coeffs
                    py += float(a * u * u + b * u + c)
                pts.append([px, py])
            if len(pts) >= 2:
                polylines.append(np.asarray(pts, dtype=np.float32))
        cur_x += g_adv * kerning_scale * scale
    return polylines


# ===========================================================================
# 4. NESTED _PenGroup SVG HELPER
# ===========================================================================
def build_pen_group_xml(
    base_id,
    cut_path_d,
    cut_hex,
    pen_subgroups,
    pt_per_mm=PT_PER_MM,
):
    """
    Emit nested leaf group structure:
      <g id="{base_id}_PenGroup">
        <g id="{base_id}_Cut"><path fill="{cut_hex}" fill-rule="nonzero" d="{cut_path_d}"/></g>
        <g id="{base_id}_Pen_{INK}" data-operation="draw" data-host-layer="{base_id}_Cut">...</g>
      </g>
    """
    cut_id = f"{base_id}_Cut"
    lines = [
        f'  <g id="{base_id}_PenGroup">',
        f'    <g id="{cut_id}">',
        f'      <path fill="{cut_hex}" fill-rule="nonzero" d="{cut_path_d}"/>',
        f'    </g>',
    ]
    merged_by_ink = {}
    for ink_hex, d_str in pen_subgroups:
        ink_clean = ink_hex.lstrip("#").upper()
        if d_str and d_str.strip():
            merged_by_ink.setdefault(ink_clean, []).append(d_str.strip())
    for ink_clean, d_parts in merged_by_ink.items():
        pen_id = f"{base_id}_Pen_{ink_clean}"
        d_merged = " ".join(d_parts)
        lines.append(
            f'    <g id="{pen_id}" data-operation="draw" data-host-layer="{cut_id}">'
        )
        lines.append(
            f'      <path fill="none" stroke="#{ink_clean}" stroke-width="{JOY_XTRA_FINE_PEN_WIDTH_PT}" '
            f'stroke-linecap="round" stroke-linejoin="round" d="{d_merged}"/>'
        )
        lines.append("    </g>")
    lines.append("  </g>")
    return "\n".join(lines)
