"""
Round 16 Certifier v6 + SVG Compiler v6 + 12 px/mm Vector Audit + Direct Flat SVG Fidelity.
Seals ALL 18 adversarial probes (12 R14 + 5 R15 v5 bypasses + continuous-cut gusset spoof):
  1. Exact (2.0 * edt_px - 1.0) / px_per_mm across ALL Certifier & Extractor sites (fixes +1 px overestimate).
  2. Physical tip_zone radius = 0.60 * px_per_mm (scales cleanly from 4 px/mm to 12 px/mm).
  3. mask_to_shapely_pt_v6: (cnt - 0.5) * pt_per_px + .buffer(+0.5 * pt_per_px, join_style=2) cell restoration.
  4. 12 px/mm resvg_py post-SVG vector strut audit on actual emitted SVG layers.
  5. Direct flat resvg_py SVG perceptual fidelity gate (gates directly on ssim_roi, zero hidden ssim_ms).
  6. Full W3C SVG path parser: M/m, L/l, H/h, V/v, C/c, S/s, Q/q, T/t, A/a (compact single-digit [01] flags)
     + coordinate-closed subpath detection (omitting Z cannot bypass winding audit).
  7. Hardened audit_svg_gussets_direct_v6: Left/Right distinct identity, width/height bounds, strict dash
     containment inside outer rect, dashes_per_column >= 3, and column cut length < 0.85 * gh.
  8. L00 single-piece hard gate (total_pieces == 1).
  9. All-bonding-mode post-acetate overhang check (catches FLAT_GLUE, FOAM_TAPE, etc.).
 10. Lxx_Lxx_ double-prefix fix in SVG compiler v6.
 11. FLAT_GLUE shadow alpha = 0.06 in render_25d_cardstock_v6 (removes 0.20 dark shadow bias).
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


# ===========================================================================
# 1. EXACT PHYSICAL EDT DIAMETER & SKELETON STRUT AUDIT v6
# ===========================================================================
def edt_diameter_mm(mask_bool, px_per_mm, ridge_snap=False):
    """
    Exact conservative physical inscribed diameter in mm:
        w_mm = max(0.0, 2.0 * edt_px - 1.0) / px_per_mm
    Eliminates the +1 px overestimate of 2.0 * edt_px / px_per_mm.
    When ridge_snap=True (used at >= 8 px/mm supersampling), applies a 3x3 max filter
    to edt_px to correct Zhang-Suen's 0.5 px asymmetry off the medial ridge on curved strokes.
    """
    m = mask_bool.astype(bool)
    if not np.any(m):
        return np.zeros(m.shape, dtype=np.float32)
    edt_px = ndimage.distance_transform_edt(np.pad(m, 1, constant_values=False))[1:-1, 1:-1]
    if ridge_snap and px_per_mm >= 8.0:
        edt_eff = ndimage.maximum_filter(edt_px, size=3)
    else:
        edt_eff = edt_px
    return (np.maximum(0.0, 2.0 * edt_eff - 1.0) / float(px_per_mm)).astype(np.float32)


def audit_local_skeleton_strut_width_v6(mask_bool, px_per_mm, min_strut_mm=0.76):
    """
    Certifier v6 Local Skeleton Minimum Strut-Width DRC:
    - Uses exact (2.0 * edt_px - 1.0) / px_per_mm (with 3x3 ridge snap at >= 8 px/mm).
    - Physical tip_zone radius = 0.60 * px_per_mm (elliptical kernel).
    - Tight bbox cropping for fast exact execution at 12 px/mm.
    """
    m_full = mask_bool.astype(bool)
    if not np.any(m_full):
        return {
            "skel_px": 0, "skel_interior_px": 0,
            "sub_kerf_all_px": 0, "sub_kerf_all_pct": 0.0,
            "sub_kerf_interior_px": 0, "sub_kerf_interior_pct": 0.0,
            "max_sub_kerf_run_mm": 0.0,
            "min_all_strut_mm": None, "min_interior_strut_mm": None,
        }

    # Tight non-zero bbox crop (with 4 px border padding) for exact identical EDT & thinning
    ys, xs = np.where(m_full)
    H, W = m_full.shape
    pad_b = 4
    y0 = max(0, int(ys.min()) - pad_b)
    y1 = min(H, int(ys.max()) + pad_b + 1)
    x0 = max(0, int(xs.min()) - pad_b)
    x1 = min(W, int(xs.max()) + pad_b + 1)
    m = m_full[y0:y1, x0:x1]

    edt_px = ndimage.distance_transform_edt(np.pad(m, 1, constant_values=False))[1:-1, 1:-1]
    w_raw = np.maximum(0.0, 2.0 * edt_px - 1.0) / float(px_per_mm)
    if px_per_mm >= 8.0:
        edt_eff = ndimage.maximum_filter(edt_px, size=3)
        w_map = np.maximum(0.0, 2.0 * edt_eff - 1.0) / float(px_per_mm)
    else:
        w_map = w_raw

    # Any strut up to ~2.8 mm wide finishes thinning within ceil(1.4 * px_per_mm) + 2 iterations
    max_it = max(10, int(math.ceil(1.4 * px_per_mm)) + 2)
    skel_raw = _zhang_suen_thinning(m, max_iters=max_it)
    if not np.any(skel_raw):
        return {
            "skel_px": 0, "skel_interior_px": 0,
            "sub_kerf_all_px": 0, "sub_kerf_all_pct": 0.0,
            "sub_kerf_interior_px": 0, "sub_kerf_interior_pct": 0.0,
            "max_sub_kerf_run_mm": 0.0,
            "min_all_strut_mm": None, "min_interior_strut_mm": None,
        }

    s_u8_raw = skel_raw.astype(np.uint8)
    ps_raw = np.pad(s_u8_raw, 1, mode="constant", constant_values=0)
    deg_raw = (
        ps_raw[:-2, :-2] + ps_raw[:-2, 1:-1] + ps_raw[:-2, 2:]
        + ps_raw[1:-1, :-2] + ps_raw[1:-1, 2:]
        + ps_raw[2:, :-2] + ps_raw[2:, 1:-1] + ps_raw[2:, 2:]
    ) * s_u8_raw
    skel = skel_raw & ((deg_raw <= 4) | (w_raw < 1.5))
    if not np.any(skel):
        mw = round(float(w_raw[m].max()), 3)
        return {
            "skel_px": 1, "skel_interior_px": 1,
            "sub_kerf_all_px": 0, "sub_kerf_all_pct": 0.0,
            "sub_kerf_interior_px": 0, "sub_kerf_interior_pct": 0.0,
            "max_sub_kerf_run_mm": 0.0,
            "min_all_strut_mm": mw, "min_interior_strut_mm": mw,
        }

    s_u8 = skel.astype(np.uint8)
    ps = np.pad(s_u8, 1, mode="constant", constant_values=0)
    deg = (
        ps[:-2, :-2] + ps[:-2, 1:-1] + ps[:-2, 2:]
        + ps[1:-1, :-2] + ps[1:-1, 2:]
        + ps[2:, :-2] + ps[2:, 1:-1] + ps[2:, 2:]
    ) * s_u8

    # Physical 0.60 mm tip-zone exclusion (scales identically across 4 px/mm and 12 px/mm!)
    tips = skel & (deg <= 1)
    r_tip = max(1, int(round(0.60 * px_per_mm)))
    k_tip = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_tip + 1, 2 * r_tip + 1))
    tip_zone = cv2.dilate(tips.astype(np.uint8), k_tip).astype(bool)
    skel_int = skel & (deg >= 2) & ~tip_zone

    w_all = w_map[skel]
    sub_all = int((w_all < min_strut_mm).sum())
    n_all = int(skel.sum())

    max_run_mm = 0.0
    if np.any(skel_int):
        w_int = w_map[skel_int]
        sub_int_mask = skel_int & (w_map < min_strut_mm)
        sub_int = int(sub_int_mask.sum())
        n_int = int(skel_int.sum())
        min_int = round(float(w_int.min()), 3)
        if sub_int > 0:
            nc_s, _, st_s, _ = cv2.connectedComponentsWithStats(sub_int_mask.astype(np.uint8), connectivity=8)
            for cid in range(1, nc_s):
                c_px = int(st_s[cid, cv2.CC_STAT_AREA])
                max_run_mm = max(max_run_mm, c_px / float(px_per_mm))
    else:
        sub_int = 0
        n_int = 0
        min_int = round(float(w_all.min()), 3)

    return {
        "skel_px": n_all,
        "skel_interior_px": n_int,
        "sub_kerf_all_px": sub_all,
        "sub_kerf_all_pct": round(100.0 * sub_all / max(n_all, 1), 2),
        "sub_kerf_interior_px": sub_int,
        "sub_kerf_interior_pct": round(100.0 * sub_int / max(n_int, 1), 2) if n_int > 0 else 0.0,
        "max_sub_kerf_run_mm": round(max_run_mm, 3),
        "min_all_strut_mm": round(float(w_all.min()), 3),
        "min_interior_strut_mm": min_int,
    }


def prune_sub_kerf_components_v6(mask_bool, px_per_mm, min_area_mm2=2.8, min_width_mm=0.88):
    m = mask_bool.astype(bool)
    if not np.any(m):
        return m
    w_map = edt_diameter_mm(m, px_per_mm, ridge_snap=False)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    min_px = int(math.ceil(min_area_mm2 * (px_per_mm ** 2)))
    out = np.zeros_like(m, dtype=bool)
    for lid in range(1, num_l):
        if int(stats[lid, cv2.CC_STAT_AREA]) < min_px:
            continue
        cm = (labels == lid)
        if float(w_map[cm].max()) >= min_width_mm:
            out |= cm
    return out


def clean_cuttable_mask_v6(mask_bool, px_per_mm, min_feature_mm=1.2, min_area_mm2=6.0, close_first=True):
    m = mask_bool.astype(np.uint8)
    r_open = max(1, int(round(0.45 * min_feature_mm * px_per_mm)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_open + 1, 2 * r_open + 1))
    if close_first:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return prune_sub_kerf_components_v6(
        m.astype(bool), px_per_mm,
        min_area_mm2=max(2.8, min_area_mm2),
        min_width_mm=max(0.88, min_feature_mm * 0.72),
    )


def repair_local_skeleton_necks_v6(mask_bool, px_per_mm, target_min_mm=0.98, clip_mask=None, max_iters=4):
    """
    Targeted local neck thickening using exact (2.0 * edt_px - 1.0) / px_per_mm
    so repaired necks cleanly survive BOTH 4 px/mm AND 12 px/mm post-SVG audits.
    """
    m = mask_bool.astype(bool).copy()
    if not np.any(m):
        return m
    r_fix = max(1, int(round(0.48 * target_min_mm * px_per_mm)))
    k_fix = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_fix + 1, 2 * r_fix + 1))
    max_it = max(10, int(math.ceil(1.6 * px_per_mm)) + 2)
    for _ in range(max_iters):
        w_map = edt_diameter_mm(m, px_per_mm, ridge_snap=False)
        skel = _zhang_suen_thinning(m, max_iters=max_it)
        if not np.any(skel):
            break
        thin_skel = skel & (w_map < target_min_mm)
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


# ===========================================================================
# 2. MASK-TO-SHAPELY v6 (+0.5 px CELL RESTORATION) & SVG COMPILER v6
# ===========================================================================
def mask_to_shapely_pt_v6(mask_bool, px_per_mm, min_area_mm2=2.0, simplify_mm=0.0):
    """
    Exact pixel-cell geometry restoration:
    In 1-px padded cv2.findContours(RETR_CCOMP), pixel (r, c) maps to (c+1, r+1).
    Subtracting 0.5 shifts every contour vertex to exact pixel centers (c+0.5, r+0.5).
    Buffering Polygon(outer, holes) by +0.5 * pt_per_px (join_style=2 miter) simultaneously
    restores exact outer bar widths (+0.5 each side) AND exact interior hole dimensions (-0.5 each side)!
    """
    u8 = (mask_bool.astype(np.uint8) * 255)
    pad = np.pad(u8, 1, mode="constant", constant_values=0)
    contours, hierarchy = cv2.findContours(pad, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return MultiPolygon([])
    hier = hierarchy[0]
    pt_per_px = PT_PER_MM / float(px_per_mm)
    half_px_pt = 0.5 * pt_per_px
    min_area_pt2 = min_area_mm2 * (PT_PER_MM ** 2)
    polys = []
    for idx, cnt in enumerate(contours):
        if hier[idx][3] != -1:
            continue
        pts = (cnt[:, 0, :].astype(float) - 0.5) * pt_per_px
        if len(pts) < 2:
            continue
        holes = []
        child = hier[idx][2]
        while child != -1:
            hpts = (contours[child][:, 0, :].astype(float) - 0.5) * pt_per_px
            if len(hpts) >= 3:
                try:
                    hp = Polygon(hpts)
                    if not hp.is_valid:
                        hp = hp.buffer(0)
                    # Hole shrinks by -0.5 px when parent is buffered by +0.5 px, so keep holes > min_area_pt2*0.25
                    if not hp.is_empty and hp.area >= min_area_pt2 * 0.25:
                        holes.append(hpts)
                except Exception:
                    pass
            child = hier[child][0]
        try:
            if len(pts) >= 3:
                p = Polygon(pts, holes)
                if not p.is_valid:
                    p = p.buffer(0)
                if p.is_empty or p.area < 1e-6:
                    # Degenerate 1-px wide strut: restore via LineString buffer
                    p = LineString(pts).buffer(half_px_pt, cap_style=3, join_style=2, mitre_limit=1.8)
                else:
                    p = p.buffer(half_px_pt, join_style=2, mitre_limit=1.8)
            else:
                p = LineString(pts).buffer(half_px_pt, cap_style=3, join_style=2, mitre_limit=1.8)
            if p.is_empty or p.area < min_area_pt2:
                continue
            if simplify_mm > 0:
                p = p.simplify(simplify_mm * PT_PER_MM, preserve_topology=True)
            polys.append(p)
        except Exception:
            continue
    if not polys:
        return MultiPolygon([])
    geom = unary_union(polys)
    if geom.is_empty:
        return MultiPolygon([])
    return orient_geom_opposite_winding(geom)


# ===========================================================================
# 3. FULL W3C SVG PATH PARSER v6 (S/s, T/t, COMPACT A/a FLAGS, COORD-CLOSED)
# ===========================================================================
def _sample_svg_arc(cx, cy, rx, ry, xrot_deg, large_arc, sweep, x, y, steps=16):
    if abs(cx - x) < 1e-9 and abs(cy - y) < 1e-9:
        return []
    rx, ry = abs(rx), abs(ry)
    if rx < 1e-9 or ry < 1e-9:
        return [(x, y)]
    phi = math.radians(xrot_deg % 360.0)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    dx2, dy2 = (cx - x) * 0.5, (cy - y) * 0.5
    x1p = cos_p * dx2 + sin_p * dy2
    y1p = -sin_p * dx2 + cos_p * dy2
    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s
    num = max(0.0, rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p)
    den = max(1e-12, rx * rx * y1p * y1p + ry * ry * x1p * x1p)
    coef = math.sqrt(num / den) * (-1.0 if large_arc == sweep else 1.0)
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)
    mx = cos_p * cxp - sin_p * cyp + (cx + x) * 0.5
    my = sin_p * cxp + cos_p * cyp + (cy + y) * 0.5

    def _ang(ux, uy, vx, vy):
        dot = ux * vx + uy * vy
        nrm = max(1e-12, math.hypot(ux, uy) * math.hypot(vx, vy))
        a = math.acos(max(-1.0, min(1.0, dot / nrm)))
        return -a if (ux * vy - uy * vx) < 0 else a

    ux, uy = (x1p - cxp) / rx, (y1p - cyp) / ry
    vx, vy = (-x1p - cxp) / rx, (-y1p - cyp) / ry
    th1 = _ang(1.0, 0.0, ux, uy)
    dth = _ang(ux, uy, vx, vy)
    if not sweep and dth > 0:
        dth -= 2.0 * math.pi
    elif sweep and dth < 0:
        dth += 2.0 * math.pi

    pts = []
    for k in range(1, steps + 1):
        t = th1 + dth * (k / steps)
        ct, st = math.cos(t), math.sin(t)
        px = cos_p * (rx * ct) - sin_p * (ry * st) + mx
        py = sin_p * (rx * ct) + cos_p * (ry * st) + my
        pts.append((px, py))
    return pts


_RE_CMD = re.compile(r"\s*([MmLlHhVvCcSsQqTtAaZz])")
_RE_NUM = re.compile(r"[\s,]*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")
_RE_FLAG = re.compile(r"[\s,]*([01])")


def _parse_svg_path_subpaths_v6(d_str, cubic_steps=8):
    """
    Full W3C SVG path d-string parser supporting:
    - M/m, L/l, H/h, V/v, C/c, S/s (reflected cubic), Q/q, T/t (reflected quad),
      A/a with W3C compact single-digit [01] arc flags (e.g. A10 10 0 0120 30), Z/z.
    - Coordinate-closed subpath detection: marks is_closed=True when end point returns
      to start point within 1e-2 units even if Z/z is omitted!
    Returns list of (pts, is_closed, closed_via_z).
    """
    pos = 0
    n = len(d_str)
    cx = cy = sx0 = sy0 = 0.0
    prev_cp2 = None  # for S/s
    prev_qcp = None  # for T/t
    prev_cmd = None
    cmd = None
    subpaths = []
    cur = []

    def _skip_ws_comma():
        nonlocal pos
        while pos < n and d_str[pos] in " \t\r\n,":
            pos += 1

    def _read_num():
        nonlocal pos
        m = _RE_NUM.match(d_str, pos)
        if not m:
            return None
        pos = m.end()
        return float(m.group(1))

    def _read_flag():
        nonlocal pos
        m = _RE_FLAG.match(d_str, pos)
        if not m:
            return None
        pos = m.end()
        return int(m.group(1))

    def _finalize_subpath(via_z):
        nonlocal cur
        if len(cur) >= 2:
            if via_z:
                subpaths.append((cur, True, True))
            else:
                coord_cl = (len(cur) >= 4 and math.hypot(cur[0][0] - cur[-1][0], cur[0][1] - cur[-1][1]) <= 1e-2)
                subpaths.append((cur, coord_cl, False))
        cur = []

    while pos < n:
        _skip_ws_comma()
        if pos >= n:
            break
        mc = _RE_CMD.match(d_str, pos)
        if mc:
            cmd = mc.group(1)
            pos = mc.end()
            if cmd in ("Z", "z"):
                _finalize_subpath(via_z=True)
                cx, cy = sx0, sy0
                prev_cp2 = None
                prev_qcp = None
                prev_cmd = cmd
                cmd = None
                continue
        elif cmd is None:
            pos += 1
            continue

        if cmd in ("M", "m"):
            _finalize_subpath(via_z=False)
            x, y = _read_num(), _read_num()
            if x is None or y is None:
                break
            if cmd == "m":
                x += cx; y += cy
            cx, cy = sx0, sy0 = x, y
            cur = [(cx, cy)]
            prev_cp2 = None; prev_qcp = None
            prev_cmd = cmd
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = _read_num(), _read_num()
            if x is None or y is None:
                break
            if cmd == "l":
                x += cx; y += cy
            cx, cy = x, y
            cur.append((cx, cy))
            prev_cp2 = None; prev_qcp = None; prev_cmd = cmd
        elif cmd in ("H", "h"):
            x = _read_num()
            if x is None:
                break
            cx = (cx + x) if cmd == "h" else x
            cur.append((cx, cy))
            prev_cp2 = None; prev_qcp = None; prev_cmd = cmd
        elif cmd in ("V", "v"):
            y = _read_num()
            if y is None:
                break
            cy = (cy + y) if cmd == "v" else y
            cur.append((cx, cy))
            prev_cp2 = None; prev_qcp = None; prev_cmd = cmd
        elif cmd in ("C", "c"):
            vals = [_read_num() for _ in range(6)]
            if any(v is None for v in vals):
                break
            x1, y1, x2, y2, x3, y3 = vals
            if cmd == "c":
                x1 += cx; y1 += cy; x2 += cx; y2 += cy; x3 += cx; y3 += cy
            p0 = np.array([cx, cy]); p1 = np.array([x1, y1]); p2 = np.array([x2, y2]); p3 = np.array([x3, y3])
            for s in range(1, cubic_steps + 1):
                u = s / cubic_steps
                pt = ((1 - u) ** 3) * p0 + 3 * u * ((1 - u) ** 2) * p1 + 3 * (u ** 2) * (1 - u) * p2 + (u ** 3) * p3
                cur.append((float(pt[0]), float(pt[1])))
            prev_cp2 = (x2, y2); prev_qcp = None; prev_cmd = cmd
            cx, cy = x3, y3
        elif cmd in ("S", "s"):
            vals = [_read_num() for _ in range(4)]
            if any(v is None for v in vals):
                break
            x2, y2, x3, y3 = vals
            if cmd == "s":
                x2 += cx; y2 += cy; x3 += cx; y3 += cy
            if prev_cmd in ("C", "c", "S", "s") and prev_cp2 is not None:
                x1, y1 = 2.0 * cx - prev_cp2[0], 2.0 * cy - prev_cp2[1]
            else:
                x1, y1 = cx, cy
            p0 = np.array([cx, cy]); p1 = np.array([x1, y1]); p2 = np.array([x2, y2]); p3 = np.array([x3, y3])
            for s in range(1, cubic_steps + 1):
                u = s / cubic_steps
                pt = ((1 - u) ** 3) * p0 + 3 * u * ((1 - u) ** 2) * p1 + 3 * (u ** 2) * (1 - u) * p2 + (u ** 3) * p3
                cur.append((float(pt[0]), float(pt[1])))
            prev_cp2 = (x2, y2); prev_qcp = None; prev_cmd = cmd
            cx, cy = x3, y3
        elif cmd in ("Q", "q"):
            vals = [_read_num() for _ in range(4)]
            if any(v is None for v in vals):
                break
            x1, y1, x2, y2 = vals
            if cmd == "q":
                x1 += cx; y1 += cy; x2 += cx; y2 += cy
            p0 = np.array([cx, cy]); p1 = np.array([x1, y1]); p2 = np.array([x2, y2])
            for s in range(1, 7):
                u = s / 6.0
                pt = ((1 - u) ** 2) * p0 + 2 * u * (1 - u) * p1 + (u ** 2) * p2
                cur.append((float(pt[0]), float(pt[1])))
            prev_qcp = (x1, y1); prev_cp2 = None; prev_cmd = cmd
            cx, cy = x2, y2
        elif cmd in ("T", "t"):
            x2, y2 = _read_num(), _read_num()
            if x2 is None or y2 is None:
                break
            if cmd == "t":
                x2 += cx; y2 += cy
            if prev_cmd in ("Q", "q", "T", "t") and prev_qcp is not None:
                x1, y1 = 2.0 * cx - prev_qcp[0], 2.0 * cy - prev_qcp[1]
            else:
                x1, y1 = cx, cy
            p0 = np.array([cx, cy]); p1 = np.array([x1, y1]); p2 = np.array([x2, y2])
            for s in range(1, 7):
                u = s / 6.0
                pt = ((1 - u) ** 2) * p0 + 2 * u * (1 - u) * p1 + (u ** 2) * p2
                cur.append((float(pt[0]), float(pt[1])))
            prev_qcp = (x1, y1); prev_cp2 = None; prev_cmd = cmd
            cx, cy = x2, y2
        elif cmd in ("A", "a"):
            rx, ry, xrot = _read_num(), _read_num(), _read_num()
            la, sw = _read_flag(), _read_flag()
            x, y = _read_num(), _read_num()
            if any(v is None for v in (rx, ry, xrot, la, sw, x, y)):
                break
            if cmd == "a":
                x += cx; y += cy
            cur.extend(_sample_svg_arc(cx, cy, rx, ry, xrot, la, sw, x, y, steps=16))
            prev_cp2 = None; prev_qcp = None; prev_cmd = cmd
            cx, cy = x, y
        else:
            pos += 1

    _finalize_subpath(via_z=False)
    return subpaths


def _signed_area_2d(pts):
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) < 3:
        return 0.0
    x = arr[:, 0]
    y = arr[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def audit_svg_bezier_winding_direct_v6(svg_path_or_text):
    """
    Certifier v6 Direct-from-SVG Bezier/Arc/Smooth-Spline Winding Audit:
    - Uses full W3C parser (_parse_svg_path_subpaths_v6) including S/s, T/t, compact A/a flags,
      and coordinate-closed subpaths (omitting Z cannot bypass!).
    - Checks strictly opposite winding between even-depth shells (area > 0) and odd-depth holes (area < 0).
    """
    if os.path.exists(svg_path_or_text) and "\n" not in svg_path_or_text:
        raw = open(svg_path_or_text, "r", encoding="utf-8").read()
    else:
        raw = svg_path_or_text

    path_ds = re.findall(r'\bd="([^"]+)"', raw)
    total_closed = 0
    total_coord_closed = 0
    total_open = 0
    violations = 0
    violation_details = []

    for p_idx, d_str in enumerate(path_ds):
        sps = _parse_svg_path_subpaths_v6(d_str, cubic_steps=4)
        closed_rings = []
        for pts, is_cl, via_z in sps:
            if not is_cl:
                total_open += 1
                continue
            if not via_z:
                total_coord_closed += 1
            if len(pts) < 3:
                continue
            sa = _signed_area_2d(pts)
            if abs(sa) < 1e-4:
                continue
            poly = Polygon(pts)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty:
                continue
            rep = poly.representative_point()
            closed_rings.append({"area": abs(sa), "signed_area": sa, "poly": poly, "rep": rep, "bbox": poly.bounds})

        total_closed += len(closed_rings)
        closed_rings.sort(key=lambda r: -r["area"])
        for idx, ring in enumerate(closed_rings):
            depth = 0
            rx, ry = ring["rep"].x, ring["rep"].y
            for j in range(idx):
                bx0, by0, bx1, by1 = closed_rings[j]["bbox"]
                if bx0 <= rx <= bx1 and by0 <= ry <= by1:
                    if closed_rings[j]["poly"].contains(ring["rep"]):
                        depth += 1
            expected_pos = (depth % 2 == 0)
            actual_pos = (ring["signed_area"] > 0.0)
            if expected_pos != actual_pos:
                violations += 1
                if len(violation_details) < 10:
                    violation_details.append({
                        "path_idx": p_idx, "ring_idx": idx, "depth": depth,
                        "signed_area": round(ring["signed_area"], 3),
                    })

    return {
        "total_paths": len(path_ds),
        "total_closed_subpaths": total_closed,
        "total_coord_closed_no_z": total_coord_closed,
        "total_open_subpaths": total_open,
        "winding_violations": violations,
        "all_opposite_winding": (violations == 0),
        "violation_details": violation_details,
    }


# ===========================================================================
# 4. HARDENED DIRECT-FROM-SVG GUSSET AUDIT v6
# ===========================================================================
def audit_svg_gussets_direct_v6(svg_path_or_text, expected_n_pleats, expected_panel_h_pt):
    """
    Certifier v6 Hardened Accordion Gusset Audit:
    - Both distinct Left and Right gussets present (L-R identity verified!).
    - Outer rectangle height matches expected_panel_h_pt (+/- 0.55 pt) and valid width (36..360 pt).
    - Exact fold column count == expected_n_pleats.
    - Every open perforation dash strictly contained inside the outer gusset rect.
    - Every fold column has dashes_per_column >= 3 AND total cut length < 0.85 * gh
      (rejects continuous-cut gusset spoofs that slice the gusset in half!).
    """
    if os.path.exists(svg_path_or_text) and "\n" not in svg_path_or_text:
        raw = open(svg_path_or_text, "r", encoding="utf-8").read()
    else:
        raw = svg_path_or_text

    gusset_groups = re.findall(r'<g[^>]*id="([^"]*Gusset[^"]*)"[^>]*>(.*?)</g>', raw, flags=re.I | re.S)
    fails = []
    details = []
    seen_ids = set()
    has_left = False
    has_right = False

    if len(gusset_groups) < 2:
        fails.append(f"svg_gussets_missing: found={len(gusset_groups)}<2")

    for gid, body in gusset_groups:
        if gid in seen_ids:
            fails.append(f"svg_gusset_duplicate_id:{gid}")
        seen_ids.add(gid)
        gl = gid.lower()
        if "left" in gl:
            has_left = True
        if "right" in gl:
            has_right = True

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

        # Group vertical dashes by fold column X and verify containment + count + cut length ratio
        col_map = {}
        out_of_bounds = 0
        for seg in open_segs:
            sx0, sy0 = seg[0]
            sx1, sy1 = seg[-1]
            if abs(sx0 - sx1) >= 1.0:
                continue
            px = 0.5 * (sx0 + sx1)
            seg_y0, seg_y1 = min(sy0, sy1), max(sy0, sy1)
            if not (x_min + 2.0 < px < x_max - 2.0 and y_min - 0.5 <= seg_y0 and seg_y1 <= y_max + 0.5):
                out_of_bounds += 1
                continue
            key_x = round(px, 1)
            col_map.setdefault(key_x, []).append(seg_y1 - seg_y0)

        if out_of_bounds > 0:
            fails.append(f"svg_gusset_dashes_out_of_bounds:{gid}={out_of_bounds}")
        if len(col_map) != expected_n_pleats:
            fails.append(f"svg_gusset_pleats_mismatch:{gid}={len(col_map)}!={expected_n_pleats}")

        min_dashes_col = min((len(v) for v in col_map.values()), default=0)
        max_cut_ratio = max((sum(v) / max(gh, 1e-6) for v in col_map.values()), default=0.0)
        if col_map:
            if min_dashes_col < 3:
                fails.append(f"svg_gusset_too_few_dashes_per_col:{gid}=min_{min_dashes_col}<3")
            if max_cut_ratio >= 0.85:
                fails.append(f"svg_gusset_continuous_cut_spoof:{gid}=cut_ratio_{max_cut_ratio:.3f}>=0.85")

        details.append({
            "id": gid,
            "svg_width_pt": round(gw, 2),
            "svg_height_pt": round(gh, 2),
            "svg_pleat_columns": len(col_map),
            "min_dashes_per_col": min_dashes_col,
            "max_col_cut_ratio": round(max_cut_ratio, 3),
            "dashes_out_of_bounds": out_of_bounds,
            "svg_open_dashes": len(open_segs),
        })

    if not (has_left and has_right):
        fails.append(f"svg_gussets_lr_identity_missing: left={has_left} right={has_right}")

    return {"pass": len(fails) == 0, "gussets": details, "fails": fails}


# ===========================================================================
# 5. 12 px/mm POST-SVG VECTOR STRUT AUDIT & DIRECT FLAT SVG FIDELITY (resvg_py)
# ===========================================================================
def _parse_svg_physical_mm(raw_svg):
    """Extract physical (w_mm, h_mm, viewbox_str) from SVG width/height/viewBox."""
    vb_m = re.search(r'viewBox="([^"]+)"', raw_svg)
    vb_str = vb_m.group(1).strip() if vb_m else None
    w_m = re.search(r'<svg[^>]*\bwidth="([0-9.]+)([a-z%]*)"', raw_svg)
    h_m = re.search(r'<svg[^>]*\bheight="([0-9.]+)([a-z%]*)"', raw_svg)

    def _to_mm(val_s, unit):
        v = float(val_s)
        u = (unit or "").lower()
        if u == "mm":
            return v
        if u == "cm":
            return v * 10.0
        if u == "in":
            return v * 25.4
        if u == "pt":
            return v * MM_PER_PT
        if u == "px" or u == "":
            return v * (25.4 / 96.0)
        return v * MM_PER_PT

    if w_m and h_m and w_m.group(2) != "%" and h_m.group(2) != "%":
        w_mm = _to_mm(w_m.group(1), w_m.group(2))
        h_mm = _to_mm(h_m.group(1), h_m.group(2))
    elif vb_str:
        parts = [float(x) for x in re.split(r"[\s,]+", vb_str)[:4]]
        w_mm = parts[2] * MM_PER_PT
        h_mm = parts[3] * MM_PER_PT
    else:
        w_mm, h_mm = 100.0, 100.0
    if not vb_str:
        vb_str = f"0 0 {w_mm * PT_PER_MM:.2f} {h_mm * PT_PER_MM:.2f}"
    return w_mm, h_mm, vb_str


def render_svg_flat_rgb(svg_path_or_text, out_w, out_h, bg_hex="#FFFFFF", skip_acetate=True):
    """
    Render the ACTUAL compiled SVG file flat via resvg_py (no synthetic 2.5D shadow inflation!).
    Excludes ClearAcetate layers so clear acetate doesn't paint opaque pale blue over shaker interiors.
    """
    if os.path.exists(svg_path_or_text) and "\n" not in svg_path_or_text:
        raw = open(svg_path_or_text, "r", encoding="utf-8").read()
    else:
        raw = svg_path_or_text

    if skip_acetate:
        # Remove ClearAcetate and Accordion Gusset groups from the flat assembled card preview
        raw = re.sub(r'<g[^>]*id="[^"]*(?:Acetate|Gusset)[^"]*"[^>]*>.*?</g>', "", raw, flags=re.I | re.S)

    png_bytes = resvg_py.svg_to_bytes(
        svg_string=raw, background=bg_hex, dpi=96, width=int(out_w), height=int(out_h)
    )
    return np.array(Image.open(io.BytesIO(png_bytes)).convert("RGB"))


def audit_svg_vector_struts_12pxmm(
    svg_path_or_text,
    ppm_render=12.0,
    min_strut_mm=0.76,
    max_sub_kerf_run_mm_lim=1.20,
    max_skel_sub_kerf_pct=0.50,
    skip_keywords=("Acetate", "Gusset"),
    override_w_mm=None,
    override_h_mm=None,
):
    """
    Certifier v6 12 px/mm Post-SVG Vector Strut Audit:
    Renders EACH <g> layer (or root SVG if ungrouped) of the ACTUAL saved SVG via resvg_py
    at 12 px/mm and runs exact (2*edt - 1)/12 skeleton strut-width DRC with 0.60 mm physical tip_zone!
    """
    if os.path.exists(svg_path_or_text) and "\n" not in svg_path_or_text:
        raw = open(svg_path_or_text, "r", encoding="utf-8").read()
    else:
        raw = svg_path_or_text

    w_mm, h_mm, vb_str = _parse_svg_physical_mm(raw)
    if override_w_mm is not None:
        w_mm = float(override_w_mm)
    if override_h_mm is not None:
        h_mm = float(override_h_mm)
    W_r = max(32, int(round(w_mm * ppm_render)))
    H_r = max(32, int(round(h_mm * ppm_render)))
    # Cap extreme aspect ratios safely while reporting effective ppm
    max_dim = 2800
    eff_ppm = float(ppm_render)
    if max(W_r, H_r) > max_dim:
        sc = max_dim / float(max(W_r, H_r))
        W_r = max(32, int(round(W_r * sc)))
        H_r = max(32, int(round(H_r * sc)))
        eff_ppm = float(ppm_render) * sc

    # Preserve any <defs> / <style> blocks when rendering individual top-level <g> layers
    defs_blocks = re.findall(r"<defs\b[^>]*>.*?</defs>", raw, flags=re.S | re.I)
    style_blocks = re.findall(r"<style\b[^>]*>.*?</style>", raw, flags=re.S | re.I)
    shared_head = "\n".join(defs_blocks + style_blocks)

    groups = re.findall(r'(<g[^>]*id="([^"]+)"[^>]*>.*?</g>)', raw, flags=re.S)
    layer_audits = []
    fails = []
    w_pt = w_mm * PT_PER_MM
    h_pt = h_mm * PT_PER_MM

    # Only split into per-<g> renders when groups are flat non-nested layers (no nested <g inside gxml)
    if groups and all("<g" not in gxml[3:] for gxml, _ in groups):
        items = [(gid, gxml) for gxml, gid in groups]
    else:
        items = [("ROOT_SVG", None)]

    for gid, gxml in items:
        if any(kw.lower() in gid.lower() for kw in skip_keywords):
            continue
        if gxml is not None:
            single_svg = (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_pt:.2f}pt" height="{h_pt:.2f}pt" '
                f'viewBox="{vb_str}">\n{shared_head}\n{gxml}\n</svg>'
            )
        else:
            single_svg = raw
        try:
            png_b = resvg_py.svg_to_bytes(svg_string=single_svg, dpi=96, width=W_r, height=H_r)
        except Exception as e:
            fails.append(f"svg_12pxmm_render_error:{gid}:{e}")
            continue
        rgba = np.array(Image.open(io.BytesIO(png_b)).convert("RGBA"))
        mask = rgba[..., 3] >= 128
        sk = audit_local_skeleton_strut_width_v6(mask, eff_ppm, min_strut_mm=min_strut_mm)
        l_fail = False
        if sk["skel_interior_px"] >= 3:
            mn = sk["min_interior_strut_mm"]
            rn = sk["max_sub_kerf_run_mm"]
            pc = sk["sub_kerf_interior_pct"]
            if (mn is not None and mn < min_strut_mm) or (rn > max_sub_kerf_run_mm_lim) or (pc > max_skel_sub_kerf_pct):
                l_fail = True
                fails.append(
                    f"svg_12pxmm_strut_fail:{gid}: min={mn}mm(<{min_strut_mm}mm) run={rn}mm pct={pc}%"
                )
        layer_audits.append({"id": gid, "pass": not l_fail, **sk})

    min_vals = [
        la["min_interior_strut_mm"]
        for la in layer_audits
        if la["skel_interior_px"] >= 3 and la["min_interior_strut_mm"] is not None
    ]
    return {
        "ppm_effective": round(eff_ppm, 2),
        "render_px": [W_r, H_r],
        "layers_audited": len(layer_audits),
        "worst_min_interior_strut_mm": round(min(min_vals), 3) if min_vals else None,
        "worst_sub_kerf_run_mm": round(max((la["max_sub_kerf_run_mm"] for la in layer_audits), default=0.0), 3),
        "pass": len(fails) == 0,
        "fails": fails,
        "layers": layer_audits,
    }


def _compute_windowed_ssim_gray(im1_rgb, im2_rgb, roi_mask=None):
    g1 = cv2.cvtColor(im1_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(im2_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    C1 = (0.01 * 255.0) ** 2
    C2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(g1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(g2, (11, 11), 1.5)
    s1 = np.maximum(0.0, cv2.GaussianBlur(g1 * g1, (11, 11), 1.5) - mu1 * mu1)
    s2 = np.maximum(0.0, cv2.GaussianBlur(g2 * g2, (11, 11), 1.5) - mu2 * mu2)
    s12 = cv2.GaussianBlur(g1 * g2, (11, 11), 1.5) - mu1 * mu2
    ssim_map = ((2.0 * mu1 * mu2 + C1) * (2.0 * s12 + C2)) / (
        (mu1 * mu1 + mu2 * mu2 + C1) * (s1 + s2 + C2)
    )
    if roi_mask is not None and np.any(roi_mask):
        return float(ssim_map[roi_mask].mean())
    return float(ssim_map.mean())


def audit_perceptual_fidelity_v6(master_rgb, rendered_rgb, roi_mask=None, source="flat_resvg_svg"):
    """
    Certifier v6 Direct Perceptual Fidelity Audit:
    Gates DIRECTLY on ssim_roi (no hidden ssim_ms multi-scale averaging!)
    alongside true CIE Lab mean_dE and pct_dE_gt_25.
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

    mean_de = float(dE[roi].mean())
    p90_de = float(np.percentile(dE[roi], 90))
    pct_gt25 = 100.0 * float((dE[roi] > 25.0).mean())
    ssim_roi = _compute_windowed_ssim_gray(master_rgb, rendered_rgb, roi_mask=roi)
    ssim_full = _compute_windowed_ssim_gray(master_rgb, rendered_rgb, roi_mask=None)
    return {
        "source": source,
        "mean_dE": round(mean_de, 2),
        "p90_dE": round(p90_de, 2),
        "pct_dE_gt_25": round(pct_gt25, 2),
        "ssim_roi": round(ssim_roi, 4),
        "ssim_full": round(ssim_full, 4),
    }


# ===========================================================================
# 6. SVG COMPILER v6 (mask_to_shapely_pt_v6 + Lxx_Lxx_ FIX + DIRECT AUDITS)
# ===========================================================================
def compile_layers_to_svg_v6(
    layer_masks,
    colors_hex,
    layer_names,
    px_per_mm,
    out_svg_path,
    max_err_pt=0.35,
    extra_cut_paths=None,
    verify_hausdorff=True,
    pack_same_color_mats=True,
    bondings=None,
    run_12pxmm_audit=False,
):
    """
    Round 16 SVG Compiler v6:
    - Uses mask_to_shapely_pt_v6 (+0.5 px exact pixel-cell restoration).
    - Eliminates Lxx_Lxx_ double-prefixing in SVG group IDs.
    - Runs full W3C direct-from-SVG winding audit v6 on the saved file.
    """
    H, W = layer_masks[0].shape
    w_pt = (W / float(px_per_mm)) * PT_PER_MM
    h_pt = (H / float(px_per_mm)) * PT_PER_MM
    scale_fit = min(1.0, 560.0 / max(w_pt, 1e-6), 740.0 / max(h_pt, 1e-6))
    eff_ppm = float(px_per_mm) / scale_fit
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
    stats = {
        "layers_compiled": 0, "total_subpaths": 0, "total_cmds": 0,
        "total_C_cmds": 0, "total_L_cmds": 0, "c_cmd_pct": 0.0,
        "max_hausdorff_pt": 0.0, "max_hausdorff_mm": 0.0,
        "all_opposite_winding": True, "unique_fill_hexes": 0, "layer_details": [],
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
        # Lxx_Lxx_ double-prefix FIX: strip any existing leading L\d+_ before prefixing!
        clean_body = re.sub(r"^L\d+_", "", name)
        safe_id = f"L{i:02d}_{''.join(c if c.isalnum() or c == '_' else '_' for c in clean_body)}"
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
            m_hex = re.search(r'fill="(#[0-9A-Fa-f]{6})"', ep)
            if m_hex:
                used_hexes.add(m_hex.group(1).upper())

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_pt:.2f}pt" height="{h_pt:.2f}pt" '
        f'viewBox="0 0 {w_pt:.2f} {h_pt:.2f}">\n' + "\n".join(elems) + "\n</svg>\n"
    )
    with open(out_svg_path, "w", encoding="utf-8") as f:
        f.write(svg)

    svg_w = audit_svg_bezier_winding_direct_v6(out_svg_path)
    stats["svg_direct_winding_audit"] = svg_w
    stats["all_opposite_winding"] = bool(stats["all_opposite_winding"] and svg_w["all_opposite_winding"])
    stats["unique_fill_hexes"] = len(used_hexes)
    stats["c_cmd_pct"] = round(100.0 * stats["total_C_cmds"] / max(stats["total_cmds"], 1), 1)
    stats["max_hausdorff_pt"] = round(stats["max_hausdorff_pt"], 3)
    stats["max_hausdorff_mm"] = round(stats["max_hausdorff_pt"] * MM_PER_PT, 3)
    stats["svg_bytes"] = len(svg.encode("utf-8"))
    stats["size_pt"] = [round(w_pt, 2), round(h_pt, 2)]
    stats["size_in"] = [round(w_pt / 72.0, 3), round(h_pt / 72.0, 3)]
    if run_12pxmm_audit:
        stats["svg_12pxmm_strut_audit"] = audit_svg_vector_struts_12pxmm(out_svg_path)
    return stats


# ===========================================================================
# 7. CERTIFIER v6 HARD-GATE STACK AUDITOR
# ===========================================================================
def certify_stack_geodesic_foam_v6(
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
    min_svg_12pxmm_strut_mm_req=0.76,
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
    max_mean_dE=26.0,
    max_pct_dE_gt_25=42.0,
    min_ssim_roi=0.38,
    svg_path_or_text=None,
    run_svg_12pxmm_struts=True,
    use_flat_svg_for_fidelity=True,
):
    """
    CERTIFIER v6 (Seals ALL 18 Adversarial Probes):
    - Exact (2*edt - 1)/px_per_mm across all strut & piece audits.
    - L00 strictly single-piece (total_pieces == 1).
    - Post-acetate overhang checked for ALL bonding modes (FLAT_GLUE, FOAM_TAPE, etc.).
    - 12 px/mm post-SVG resvg_py vector strut audit on actual emitted SVG layers.
    - Direct flat resvg_py SVG perceptual fidelity gate (ssim_roi directly, zero hidden ssim_ms!).
    - Full W3C S/s, T/t, compact A/a + coord-closed winding audit.
    - Hardened gusset audit (L/R identity, containment, dashes_per_col >= 3, cut < 0.85*gh).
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
        # Exact (2*edt - 1)/px_per_mm width map!
        w_self = edt_diameter_mm(m_bool, px_per_mm, ridge_snap=False)
        dist_from_sup_mm = None
        if check_support and check_overhang_mm is not None and np.any(m_bool & ~sup_bool):
            if np.any(sup_bool):
                dist_from_sup_mm = ndimage.distance_transform_edt(~sup_bool) / float(px_per_mm)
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

    def _check_skel_v6(sk_dict):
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
            # v6 NEW: L00 strictly single-piece gate!
            if pa0["total_pieces"] != 1:
                fail0.append(f"L00_base_not_single_piece={pa0['total_pieces']}")
            if pa0["sub_kerf_fail_pieces"] > 0:
                fail0.append(f"sub_kerf_pieces={pa0['sub_kerf_fail_pieces']}")
            fail0.extend(_check_skel_v6(sk0))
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

        # Exact boundary clearance = (edt_px - 0.5) / ppm!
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

        # v6 SEALED: Check post-acetate overhang for ALL non-acetate bonding modes (not only FLAT_GLUE!)
        acetate_overhang_pct = 0.0
        acetate_overhang_mm = 0.0
        if bonding != "ACETATE_GLUE" and acetate_open_window_mask is not None and np.any(acetate_open_window_mask):
            ov_acet = m_full & acetate_open_window_mask
            if np.any(ov_acet):
                acetate_overhang_pct = round(100.0 * float(ov_acet.sum()) / max(int(m_full.sum()), 1), 2)
                d_rigid = ndimage.distance_transform_edt(~sup_full) / float(px_per_mm)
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
            fail_reasons.extend(_check_skel_v6(skel_audit))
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
                svg_gusset_audit = audit_svg_gussets_direct_v6(svg_path_or_text, n_fold_panels, ph_pt)
                if not svg_gusset_audit["pass"]:
                    stack_fail_reasons.extend(svg_gusset_audit["fails"])

    # v6 Direct Flat resvg_py SVG Perceptual Fidelity Gate (gates directly on ssim_roi, NO ssim_ms!)
    perceptual_audit = None
    if master_rgb is not None:
        Hm, Wm = master_rgb.shape[:2]
        if use_flat_svg_for_fidelity and svg_path_or_text is not None:
            flat_svg_rgb = render_svg_flat_rgb(svg_path_or_text, Wm, Hm, bg_hex="#FFFFFF", skip_acetate=True)
            perceptual_audit = audit_perceptual_fidelity_v6(master_rgb, flat_svg_rgb, roi_mask=fidelity_roi_mask, source="flat_resvg_svg")
        elif rendered_rgb is not None:
            perceptual_audit = audit_perceptual_fidelity_v6(master_rgb, rendered_rgb, roi_mask=fidelity_roi_mask, source="rendered_rgb")
        if perceptual_audit is not None:
            if perceptual_audit["mean_dE"] > max_mean_dE:
                stack_fail_reasons.append(f"perceptual_mean_dE_exceeded={perceptual_audit['mean_dE']}>{max_mean_dE}")
            if perceptual_audit["pct_dE_gt_25"] > max_pct_dE_gt_25:
                stack_fail_reasons.append(f"perceptual_pct_dE_gt25_exceeded={perceptual_audit['pct_dE_gt_25']}%>{max_pct_dE_gt_25}%")
            if perceptual_audit["ssim_roi"] < min_ssim_roi:
                stack_fail_reasons.append(f"perceptual_ssim_roi_too_low={perceptual_audit['ssim_roi']}<{min_ssim_roi}")

    # v6 Full W3C Direct-from-SVG Bezier/Arc Winding Audit!
    svg_winding_audit = None
    if svg_path_or_text is not None:
        svg_winding_audit = audit_svg_bezier_winding_direct_v6(svg_path_or_text)
        if not svg_winding_audit["all_opposite_winding"]:
            stack_fail_reasons.append(f"svg_direct_winding_violations={svg_winding_audit['winding_violations']}")

    # v6 12 px/mm Post-SVG Vector Strut Audit!
    svg_12pxmm_audit = None
    if svg_path_or_text is not None and run_svg_12pxmm_struts:
        svg_12pxmm_audit = audit_svg_vector_struts_12pxmm(
            svg_path_or_text,
            ppm_render=12.0,
            min_strut_mm=min_svg_12pxmm_strut_mm_req,
            max_sub_kerf_run_mm_lim=max_sub_kerf_run_mm_lim,
            max_skel_sub_kerf_pct=max_skel_sub_kerf_pct,
        )
        if not svg_12pxmm_audit["pass"]:
            stack_fail_reasons.extend(svg_12pxmm_audit["fails"])

    hard_gate_pass = all_layers_pass and (len(stack_fail_reasons) == 0)

    return {
        "certifier_version": "v6_18probes_12pxmm_flat_svg_w3c",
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
        "svg_12pxmm_worst_strut_mm": svg_12pxmm_audit["worst_min_interior_strut_mm"] if svg_12pxmm_audit else None,
        "total_non_base_pieces": total_pieces,
        "max_single_layer_pieces": max_single_layer_pcs,
        "worst_geodesic_cantilever_mm": round(worst_cantilever, 2),
        "openwork_audit": openwork_audit,
        "tunnel_meta": tunnel_meta,
        "svg_gusset_audit": svg_gusset_audit,
        "perceptual_audit": perceptual_audit,
        "svg_winding_audit": svg_winding_audit,
        "svg_12pxmm_strut_audit": svg_12pxmm_audit,
        "stack_fail_reasons": stack_fail_reasons,
        "hard_gate_pass": hard_gate_pass,
        "layers": layer_reports,
    }


# ===========================================================================
# 8. 2.5D RENDERER v6 (FLAT_GLUE SHADOW ALPHA = 0.06, ZERO DARK BIAS)
# ===========================================================================
def render_25d_cardstock_v6(layer_masks, colors_hex, bondings, px_per_mm, bg_rgb=(242, 239, 232), add_grain=True):
    """
    Round 16 2.5D Cardstock Renderer:
    - FLAT_GLUE shadow alpha reduced from 0.20 -> 0.06 (paper-thickness 0.25mm subtle seam,
      eliminating the dark halo shadow bias on multi-inlay T2/T7/T3 cards!).
    """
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
            # FLAT_GLUE / FOLD_TAB_GLUE: 0.25 mm paper edge shadow (alpha 0.06, NOT 0.20!)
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

    return np.clip(canvas, 0, 255).astype(np.uint8)
